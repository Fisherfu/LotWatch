"""An LLM investigation agent: a hand-written tool-calling loop around a chat model.

The model reads the alert, calls tools from `tools.py`, then gives a cause with evidence. The
final answer is forced into a JSON schema, so it is always one of `cases.ANSWERS`. Before the
cause, the schema makes the model fill in a check form: for each candidate cause, what it read
off the tools. Those readings are compared with what the tools showed (`misread_checks`), which
catches a model that ignores or misreads its own evidence. The chosen cause is then checked
against the prompt's rules on those same readings (`tools.assess`), which catches a model that
reads the numbers right but judges them wrong. On either problem the model is told what is
wrong and answers again, up to `MAX_RETRIES` times; every answer is kept. Every run keeps a record (steps, tool
errors, misreadings, tokens, time) so the agent can be scored, not just tried.

Version 5 (`Agent(model, version=5)`) may answer "can't tell" (`material|parameter`) when a
parameter and a material lot both fit and started equally close to the metric; otherwise the
closer one wins, as in `tools.decide`. Its rule check also sends back a single cause that leaves
out an equally close one, and an answer still breaking the rules after every retry is settled
(`settle`): causes its checks rule out are dropped, and a tie is answered as one.

Version 6 states the machine rule as the code applies it (a gap over +1 sigma, not "well over"),
and its rule check also sends back an answer of none when the model's own readings show a cause
that fits. The model keeps the last word there: a none still given after the retries stays none.

Models plug in through `ChatModel`: `OllamaChat` for a local open model, and a scripted fake
in the tests, so CI never needs a model.
"""

import json
import re
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

import pandas as pd

from .cases import ANSWERS, Case, is_answer
from .config import LineConfig
from .source import LineData
from .tools import GAP, NEAR, OFF, Toolbox, ToolError, _num, assess, decide, start_gaps

MAX_TOOL_CALLS = 8
MAX_RETRIES = 2  # answers sent back: misread checks, or a cause its own checks rule out

SYSTEM = """You investigate SPC alerts on a manufacturing line. Find what caused the alert.

Possible causes:
- material: a material lot with an unusual property shifted the metric.
- parameter: a process parameter at the station changed and shifted the metric.
- machine: one machine drifts or runs off from the other machines.
- none: the evidence supports no cause; the alert may be noise.

How to investigate:
- Check every candidate with its tool: metric_history, parameter_history for each parameter,
  material_lots if it is offered, and machine_comparison. Do not guess values you have not seen.
- Each tool result starts with a Summary line. Rely on it; the table below it is the detail.
- A parameter or a material lot fits only if both hold:
  1. It is unusual at the asked lot: beyond +-3 sigma.
  2. It started at about the same lot as the metric moved, a few lots apart at most. A change
     that started many lots before the metric moved, while the metric stayed normal, is a
     coincidence and not the cause.
- A machine fits if its gap from the other machines is well over +1 sigma. Machine wear grows
  slowly, so it has no start lot: do not apply the timing rule to a machine.
- If several fit, pick the one with the clearest evidence. If none fits, answer none.
- When you have checked every candidate, stop calling tools and say what you found."""

V4_PICK = "- If several fit, pick the one with the clearest evidence. If none fits, answer none."
V5_PICK = """- If several fit, a parameter or material lot beats a machine. If a parameter and the
  material lot both fit, pick the one that started closer to when the metric moved. If they
  started equally close, the data cannot tell them apart: answer material|parameter.
- If none fits, answer none."""
assert V4_PICK in SYSTEM
SYSTEM_V5 = SYSTEM.replace(V4_PICK, V5_PICK)
V4_MACHINE = "- A machine fits if its gap from the other machines is well over +1 sigma."
V6_MACHINE = "- A machine fits if its gap from the other machines is over +1 sigma."
V6_NO_START = "do not apply the timing rule to a machine."
assert V4_MACHINE in SYSTEM and V6_NO_START in SYSTEM
SYSTEM_V6 = SYSTEM_V5.replace(V4_MACHINE, V6_MACHINE).replace(
    V6_NO_START, V6_NO_START + "\n  Its gap alone decides.")
PROMPTS = {4: SYSTEM, 5: SYSTEM_V5, 6: SYSTEM_V6}
TIE = "material|parameter"

FINAL = """Give your conclusion as JSON. First fill in "checks", copying each value from the
Summary line of the tool that showed it; use null for anything no tool showed. Then pick the
cause by the rules above. Cite only lots and numbers that appear in the tool results, and in
each evidence item name the tool that showed it."""


def answer_schema(box: Toolbox, version: int = 4) -> dict:
    """The final answer. `checks` comes first, so the model reads before it decides."""
    def maybe(schema: dict) -> dict:
        return {"anyOf": [schema, {"type": "null"}]}

    def obj(props: dict) -> dict:
        return {"type": "object", "properties": props, "required": list(props)}

    number, count = maybe({"type": "number"}), maybe({"type": "integer"})
    checks = {
        "metric_started_lots_ago": count,
        "parameters": obj({p: obj({"asked_lot_z": number, "started_lots_ago": count})
                           for p in box.station.params}),
        "machine": obj({"asked_lot_machine": maybe({"type": "string",
                                                    "enum": list(box.cfg.machines)}),
                        "gap": number}),
    }
    causes = list(ANSWERS)
    if box.station.uses_material:
        checks["material"] = obj({"asked_lot_property_z": number, "started_lots_ago": count})
        if version >= 5:
            causes.append(TIE)
    else:
        causes.remove("material")  # this station uses no material: not a possible answer
    return obj({
        "checks": obj(checks),
        "cause": {"type": "string", "enum": causes},
        "evidence": {"type": "array", "items": obj({"tool": {"type": "string"},
                                                    "claim": {"type": "string"}})},
        "summary": {"type": "string"},
    })


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             schema: dict | None = None) -> dict:
        """Return {"message": {...}, "prompt_tokens": int, "output_tokens": int} and, if
        the model's context window filled up, "context_full": True."""


class OllamaChat:
    """A model served by a local Ollama (https://ollama.com), through its /api/chat endpoint."""

    def __init__(self, model: str, host: str = "http://127.0.0.1:11434", think: bool = False,
                 num_ctx: int = 8192, temperature: float = 0.0, timeout: float = 900):
        self.name, self.host, self.think = model, host.rstrip("/"), think
        self.num_ctx, self.temperature, self.timeout = num_ctx, temperature, timeout
        # A cap per reply, so a model that rambles cannot stall a run. Reasoning needs more.
        self.num_predict = 4096 if think else 1024

    def chat(self, messages, tools=None, schema=None):
        body = {"model": self.name, "messages": messages, "stream": False, "think": self.think,
                "options": {"temperature": self.temperature, "seed": 0, "num_ctx": self.num_ctx,
                            "num_predict": self.num_predict}}
        if tools:
            body["tools"] = tools
        if schema:
            body["format"] = schema
        request = urllib.request.Request(f"{self.host}/api/chat", json.dumps(body).encode(),
                                         {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            reply = json.load(response)
        used = reply.get("prompt_eval_count", 0) + reply.get("eval_count", 0)
        return {"message": reply["message"], "prompt_tokens": reply.get("prompt_eval_count", 0),
                "output_tokens": reply.get("eval_count", 0),
                # Ollama drops the oldest messages when the window fills; flag it, never hide it.
                "context_full": used >= self.num_ctx - 64}


@dataclass
class Record:
    case_id: str
    model: str
    cause: str = "none"
    model_cause: str = ""         # version 5: the model's last answer, before `settle`
    evidence: list[dict] = field(default_factory=list)
    summary: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # name, args, result or error
    tool_errors: int = 0
    text_tool_calls: int = 0      # calls written as text instead of a proper tool call
    bad_final: bool = False       # final answer did not parse; scored as "none"
    unsupported: list[str] = field(default_factory=list)
    checks: dict = field(default_factory=dict)
    misreads: list[str] = field(default_factory=list)  # check-form values the tools contradict
    violations: list[str] = field(default_factory=list)  # rules the final cause breaks
    retries: list[dict] = field(default_factory=list)  # answers sent back: cause and reasons
    prompt_tokens: int = 0
    output_tokens: int = 0
    context_full: bool = False    # some earlier messages may have been dropped
    seconds: float = 0.0


def _text_tool_call(content: str, names) -> dict | None:
    """Small models sometimes write {"name": ..., "arguments": ...} as text. Accept it, count it."""
    match = re.search(r"\{.*\}", content or "", re.DOTALL)
    if not match:
        return None
    try:
        call = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(call, dict) and isinstance(call.get("name"), str) and (
            call["name"] in names or "arguments" in call):
        return {"function": {"name": call["name"], "arguments": call.get("arguments") or {}}}
    return None


LOT = re.compile(r"\b[A-Z][A-Z0-9]*-[A-Z0-9]+-\d{3,}\b|\bR\d{3}\b")
DECIMAL = re.compile(r"\d+\.\d+")


def unsupported_claims(evidence: list[dict], results: list[str]) -> list[str]:
    """Evidence that cites a lot or a decimal number seen in no tool result.

    A number counts as seen if it appears in a result as written, or rounded to one place
    ("5.64" in a table supports "5.6"). A claim with nothing checkable is not counted here.
    """
    seen = "\n".join(results)
    numbers = {n for x in DECIMAL.findall(seen) for n in (x, f"{float(x):.1f}")}
    bad = []
    for item in evidence:
        claim = str(item.get("claim", ""))
        lots_ok = all(lot in seen for lot in LOT.findall(claim))
        nums_ok = all(n in numbers for n in DECIMAL.findall(claim))
        if not (lots_ok and nums_ok):
            bad.append(claim)
    return bad


def _readings(checks: dict) -> list[tuple[str, object]]:
    """(fact key, value) for every reading in a check form, keyed as `Toolbox.facts` is."""
    out = [("metric.started_lots_ago", checks.get("metric_started_lots_ago"))]
    params = checks.get("parameters")
    for name, p in (params.items() if isinstance(params, dict) else ()):
        if isinstance(p, dict):
            out += [(f"parameter.{name}.{k}", p.get(k))
                    for k in ("asked_lot_z", "started_lots_ago")]
    for group, keys in (("material", ("asked_lot_property_z", "started_lots_ago")),
                        ("machine", ("asked_lot_machine", "gap"))):
        if isinstance(checks.get(group), dict):
            out += [(f"{group}.{k}", checks[group].get(k)) for k in keys]
    return out


def _same(shown, value) -> bool:
    if isinstance(shown, str):
        return shown == value
    try:
        return abs(float(shown) - float(value)) <= 0.051
    except (TypeError, ValueError):
        return False


def misread_checks(checks: dict, facts: dict[str, set]) -> list[str]:
    """Readings that disagree with what the tools showed.

    A value no tool showed, a value that differs from every value shown (numbers may be rounded
    to one place), and a blank where a tool did show a value all count. A tool the model never
    called shows nothing, so leaving its reading blank is fine.
    """
    bad = []
    for key, value in _readings(checks):
        shown = facts.get(key, set())
        if value is None:
            if shown:
                bad.append(f"{key}: left blank, tools showed {sorted(shown, key=str)}")
        elif not shown:
            bad.append(f"{key}: {value!r}, but no tool showed it")
        elif not any(_same(v, value) for v in shown):
            bad.append(f"{key}: {value!r}, tools showed {sorted(shown, key=str)}")
    return bad


RETRY_MISREAD = """Some of your checks disagree with the Summary lines of the tools. Copy the
values from the Summary lines, then decide the cause again by the rules. The disagreements:
"""

RETRY_RULES = """Your checks rule out the cause you chose, by the rules in your instructions:
{why}. Decide the cause again by the rules. If no candidate fits, the answer is none."""

RETRY_MISSED = """You answered none, but by the rules in your instructions your own checks show a
cause that fits: {why}. Decide the cause again by the rules."""


def rule_violations(cause: str, checks: dict, version: int = 4) -> list[str]:
    """Why the chosen cause breaks the rules, judged on the model's own readings. Up to version
    5, "none" is never ruled out: the check stops unsupported causes, it does not pick one.

    Version 5 also checks the choice between a parameter and a material lot that both fit: the
    one that started closer to the metric wins, and equally close ones are answered together.
    Version 6 also sends back "none" when the readings show a cause that fits (`missed`)."""
    if version < 5:
        why = assess(checks).get(cause) if cause != "none" else None
        return [why] if why else []
    if cause == "none":
        return missed(checks) if version >= 6 else []
    verdict, parts = assess(checks), cause.split("|")
    out = [verdict[c] for c in parts if verdict.get(c)]
    gaps = start_gaps(checks)
    if out or not set(parts) & set(gaps):
        return out
    best = min(gaps.values())
    closest = sorted(c for c, gap in gaps.items() if gap == best)
    if any(gaps.get(c, best) > best for c in parts):
        out.append(f"{' and '.join(closest)} started closer to when the metric moved")
    elif missing := [c for c in closest if c not in parts]:
        out.append(f"{' and '.join(missing)} also fits and started as close: the data cannot "
                   f"tell them apart, so the answer is {'|'.join(closest)}")
    return out


def missed(checks: dict) -> list[str]:
    """For an answer of none: the causes the model's own readings show to fit, by the rules."""
    fits = decide(checks)
    if fits == "none":
        return []
    if fits == "machine":
        gap = float(checks["machine"]["gap"])
        return [f"the machine gap {gap:g} is over +{GAP:g} sigma, so machine fits"]
    return [f"{c} is beyond +-{OFF:g} sigma and started within {NEAR} lots of the metric, "
            f"so {c} fits" for c in fits.split("|")]


def settle(cause: str, checks: dict, doubtful: frozenset = frozenset()) -> str:
    """The last word on an answer that still breaks the rules after every retry, judged on the
    model's own readings: causes they rule out are dropped, a parameter or material lot that
    started farther from the metric gives way to the closer one, and equally close ones are
    answered together. It names a cause the model did not name only in place of, or beside, one
    it did; an answer of none stays none.

    `doubtful` are the fact keys of readings the tools contradict (`misread_checks`). Version 5
    settles nothing while any reading is doubtful. Version 6 still drops a cause whose own
    size, read right, is within the limits (a parameter or material lot within +-3 sigma, a
    machine gap not over +1 sigma), since no doubtful reading can change that; the rest is
    settled only when no reading is doubtful."""
    if cause == "none":
        return cause
    verdict = assess(checks)

    def sizes(c: str) -> list[tuple[str, object, float]]:
        if c == "machine":
            return [("machine.gap", (checks.get("machine") or {}).get("gap"), GAP)]
        if c == "material":
            return [("material.asked_lot_property_z",
                     (checks.get("material") or {}).get("asked_lot_property_z"), OFF)]
        params = checks.get("parameters") if isinstance(checks.get("parameters"), dict) else {}
        return [(f"parameter.{n}.asked_lot_z", p.get("asked_lot_z"), OFF)
                for n, p in params.items() if isinstance(p, dict)]

    def too_small(c: str) -> bool:
        read = sizes(c)
        return bool(read) and all(
            k not in doubtful and _num(v) is not None
            and (_num(v) <= limit if c == "machine" else abs(_num(v)) <= limit)
            for k, v, limit in read)

    if doubtful:
        kept = [c for c in cause.split("|") if not too_small(c)]
        return "|".join(kept) or "none"
    kept = [c for c in cause.split("|") if verdict.get(c) is None]
    gaps = start_gaps(checks)
    if set(kept) & set(gaps):
        best = min(gaps.values())
        kept = [c for c in kept if c not in gaps] + [c for c, g in gaps.items() if g == best]
    return "|".join(sorted(set(kept))) or "none"


class Agent:
    """An investigator for `evaluate.evaluate_cases`. Keeps one `Record` per case."""

    def __init__(self, model: ChatModel, max_tool_calls: int = MAX_TOOL_CALLS, version: int = 4):
        if version not in PROMPTS:
            raise ValueError(f"no agent version {version}")
        self.model, self.max_tool_calls, self.version = model, max_tool_calls, version
        self.records: list[Record] = []

    def __call__(self, cfg: LineConfig, case: Case, data: LineData,
                 series: pd.DataFrame) -> str:
        return self.investigate(cfg, case, data, series).cause

    def _chat(self, record: Record, messages, **kw) -> dict:
        reply = self.model.chat(messages, **kw)
        record.prompt_tokens += reply.get("prompt_tokens", 0)
        record.output_tokens += reply.get("output_tokens", 0)
        record.context_full |= bool(reply.get("context_full"))
        return reply["message"]

    def _read_final(self, record: Record, content: str, box: Toolbox) -> None:
        # Start clean: an answer that does not parse must not inherit the one sent back.
        record.bad_final, record.misreads, record.violations = False, [], []
        record.cause, record.evidence, record.summary, record.checks = "none", [], "", {}
        try:
            answer = json.loads(content)
            cause = answer.get("cause")
            if not (cause in ANSWERS or self.version >= 5 and cause == TIE and is_answer(cause)):
                raise ValueError(cause)
            record.cause = answer["cause"]
            record.evidence = [e for e in answer.get("evidence", []) if isinstance(e, dict)]
            record.summary = str(answer.get("summary", ""))
            if isinstance(answer.get("checks"), dict):
                record.checks = answer["checks"]
                record.misreads = misread_checks(record.checks, box.facts)
            record.violations = rule_violations(record.cause, record.checks, self.version)
        except (ValueError, AttributeError):
            record.bad_final = True

    def investigate(self, cfg: LineConfig, case: Case, data: LineData,
                    series: pd.DataFrame) -> Record:
        start = time.perf_counter()
        box = Toolbox(cfg, case, data, series)
        record = Record(case.case_id, self.model.name)
        messages = [{"role": "system", "content": PROMPTS[self.version]},
                    {"role": "user", "content": box.describe()}]
        results = []
        while len(record.tool_calls) < self.max_tool_calls:
            message = self._chat(record, messages, tools=box.schemas())
            calls = message.get("tool_calls") or []
            if not calls:
                text_call = _text_tool_call(message.get("content", ""), box.tools)
                if text_call is None:
                    messages.append({"role": "assistant", "content": message.get("content", "")})
                    break
                record.text_tool_calls += 1
                calls = [text_call]
                message = {"role": "assistant", "content": "", "tool_calls": calls}
            messages.append({k: message[k] for k in ("role", "content", "tool_calls")
                             if k in message})
            for call in calls[: self.max_tool_calls - len(record.tool_calls)]:
                name = call.get("function", {}).get("name", "")
                args = call.get("function", {}).get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = None
                try:
                    result = box.call(name, args)
                    results.append(result)
                    record.tool_calls.append({"name": name, "args": args, "result": result})
                except ToolError as e:
                    result = f"Error: {e}"
                    record.tool_errors += 1
                    record.tool_calls.append({"name": name, "args": args, "error": str(e)})
                messages.append({"role": "tool", "tool_name": name, "content": result})
        messages.append({"role": "user", "content": FINAL})
        for attempt in range(MAX_RETRIES + 1):
            final = self._chat(record, messages, schema=answer_schema(box, self.version))
            self._read_final(record, final.get("content", ""), box)
            problems = record.misreads or record.violations
            if record.bad_final or not problems or attempt == MAX_RETRIES:
                break
            # Checked against the tools' own numbers and the stated rules, never the truth:
            # the same review a colleague could make.
            record.retries.append({"cause": record.cause, "misreads": record.misreads,
                                   "violations": record.violations})
            retry = RETRY_MISSED if record.cause == "none" else RETRY_RULES
            text = (RETRY_MISREAD + "\n".join(f"- {m}" for m in record.misreads)
                    if record.misreads else retry.format(why="; ".join(record.violations)))
            messages += [{"role": "assistant", "content": final.get("content", "")},
                         {"role": "user", "content": text}]
        if self.version >= 5:
            record.model_cause = record.cause
            if record.violations and not record.misreads:
                record.cause = settle(record.cause, record.checks)
            elif record.violations and self.version >= 6:
                doubtful = frozenset(m.split(":")[0] for m in record.misreads)
                record.cause = settle(record.cause, record.checks, doubtful)
        record.unsupported = unsupported_claims(record.evidence, results)
        record.seconds = time.perf_counter() - start
        self.records.append(record)
        return record
