"""An LLM investigation agent: a hand-written tool-calling loop around a chat model.

The model reads the alert, calls tools from `tools.py`, then gives a cause with evidence. The
final answer is forced into a JSON schema, so it is always one of `cases.ANSWERS`. Every run
keeps a record (steps, tool errors, tokens, time) so the agent can be scored, not just tried.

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

from .cases import ANSWERS, Case
from .config import LineConfig
from .source import LineData
from .tools import Toolbox, ToolError

MAX_TOOL_CALLS = 8

SYSTEM = """You investigate SPC alerts on a manufacturing line. Find what caused the alert.

Possible causes:
- material: a material lot with an unusual property shifted the metric.
- parameter: a process parameter at the station changed and shifted the metric.
- machine: one machine drifts or runs off from the other machines.
- none: the evidence supports no cause; the alert may be noise.

How to investigate:
- Use the tools. Do not guess values you have not seen in a tool result.
- A cause must line up with the metric in time: it changes when the metric moves, and the lots
  it touches are the lots that are off. A change that started earlier while the metric stayed
  normal did not cause the shift.
- One extreme lot is weak evidence. Prefer "none" to a cause the data does not support.
- When you have enough evidence, stop calling tools and say what you found."""

FINAL = """Give your conclusion as JSON. Cite only lots and numbers that appear in the tool
results above. In each evidence item, name the tool that showed it."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "cause": {"type": "string", "enum": list(ANSWERS)},
        "evidence": {"type": "array", "items": {
            "type": "object",
            "properties": {"tool": {"type": "string"}, "claim": {"type": "string"}},
            "required": ["tool", "claim"]}},
        "summary": {"type": "string"},
    },
    "required": ["cause", "evidence", "summary"],
}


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
    evidence: list[dict] = field(default_factory=list)
    summary: str = ""
    tool_calls: list[dict] = field(default_factory=list)  # name, args, result or error
    tool_errors: int = 0
    text_tool_calls: int = 0      # calls written as text instead of a proper tool call
    bad_final: bool = False       # final answer did not parse; scored as "none"
    unsupported: list[str] = field(default_factory=list)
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


class Agent:
    """An investigator for `evaluate.evaluate_cases`. Keeps one `Record` per case."""

    def __init__(self, model: ChatModel, max_tool_calls: int = MAX_TOOL_CALLS):
        self.model, self.max_tool_calls = model, max_tool_calls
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

    def investigate(self, cfg: LineConfig, case: Case, data: LineData,
                    series: pd.DataFrame) -> Record:
        start = time.perf_counter()
        box = Toolbox(cfg, case, data, series)
        record = Record(case.case_id, self.model.name)
        messages = [{"role": "system", "content": SYSTEM},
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
        final = self._chat(record, messages, schema=ANSWER_SCHEMA)
        try:
            answer = json.loads(final.get("content", ""))
            if answer.get("cause") not in ANSWERS:
                raise ValueError(answer.get("cause"))
            record.cause = answer["cause"]
            record.evidence = [e for e in answer.get("evidence", []) if isinstance(e, dict)]
            record.summary = str(answer.get("summary", ""))
        except (ValueError, AttributeError):
            record.bad_final = True
        record.unsupported = unsupported_claims(record.evidence, results)
        record.seconds = time.perf_counter() - start
        self.records.append(record)
        return record
