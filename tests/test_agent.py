import json

import pytest

from lotwatch.agent import MAX_TOOL_CALLS, Agent, unsupported_claims
from lotwatch.cases import FIRST_SEED, SCENARIOS, build, find
from lotwatch.config import load_lines
from lotwatch.evaluate import evaluate_cases
from lotwatch.tools import Toolbox, ToolError


@pytest.fixture(scope="module")
def lines():
    return load_lines("configs")


@pytest.fixture(scope="module")
def decoy(lines):
    return find(lines, "parameter_with_decoy-01")


class Scripted:
    """A fake chat model: replies in order, and remembers every message it was sent."""

    name = "scripted"

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def chat(self, messages, tools=None, schema=None):
        self.sent.append([dict(m) for m in messages])
        reply = self.replies.pop(0) if self.replies else self.replies_default(schema)
        return {"message": {"role": "assistant", **reply}, "prompt_tokens": 10,
                "output_tokens": 2}

    @staticmethod
    def replies_default(schema):
        return {"content": "{\"name\": \"metric_history\", \"arguments\": {}}"} if not schema \
            else {"content": json.dumps({"cause": "none", "evidence": [], "summary": ""})}


def call(name, **args):
    return {"content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}


def final(cause, *claims):
    return {"content": json.dumps({"cause": cause, "summary": "s", "evidence": [
        {"tool": "parameter_history", "claim": c} for c in claims]})}


def test_find_matches_the_full_case_list(lines):
    index = 2
    seed = FIRST_SEED + SCENARIOS["material"][0] + index
    assert find(lines, "parameter-02")[0] == build(lines, "parameter", index, seed)[0]
    with pytest.raises(KeyError):
        find(lines, "parameter-99")


def test_tools_end_at_the_asked_lot(lines, decoy):
    case, _, seen, series = decoy
    box = Toolbox(lines[case.line], case, seen, series)
    for name, args in (("metric_history", {}), ("parameter_history", {"param": "mold_temp_c"})):
        assert box.call(name, args).strip().splitlines()[-1].startswith(case.lot_id)
    with pytest.raises(ToolError):
        box.call("parameter_history", {"param": "operator_mood"})
    with pytest.raises(ToolError):
        box.call("defect_rates", {})


def test_agent_answers_with_checked_evidence(lines, decoy):
    case, _, seen, series = decoy
    box = Toolbox(lines[case.line], case, seen, series)
    last = box.call("parameter_history", {"param": "mold_temp_c", "lots": 1}).splitlines()[-1]
    z = float(last.split(",")[-1])
    model = Scripted(call("parameter_history", param="mold_temp_c", lots=5),
                     {"content": "Mould temperature jumped at the alert lot."},
                     final("parameter", f"mold_temp_c at {case.lot_id} is {z:.1f} sigma",
                           "R999 is 9.99 sigma off"))
    record = Agent(model).investigate(lines[case.line], case, seen, series)
    assert record.cause == "parameter"
    assert [c["name"] for c in record.tool_calls] == ["parameter_history"]
    assert record.unsupported == ["R999 is 9.99 sigma off"]
    assert record.prompt_tokens == 30 and record.output_tokens == 6
    assert model.sent[1][-1]["role"] == "tool"


def test_mistakes_go_back_to_the_model_and_are_counted(lines, decoy):
    case, _, seen, series = decoy
    model = Scripted(call("defect_rates"),
                     {"content": '{"name": "machine_comparison", "arguments": {"lots": 20}}'},
                     {"content": "done"},
                     {"content": "not json"})
    record = Agent(model).investigate(lines[case.line], case, seen, series)
    assert record.tool_errors == 1 and record.text_tool_calls == 1
    assert model.sent[1][-1]["content"].startswith("Error: unknown tool")
    assert record.bad_final and record.cause == "none"


def test_tool_calls_are_capped(lines, decoy):
    case, _, seen, series = decoy
    record = Agent(Scripted()).investigate(lines[case.line], case, seen, series)
    assert len(record.tool_calls) == MAX_TOOL_CALLS and not record.bad_final


def test_unsupported_claims():
    results = ["lot_id,z\nDEMO-A-00612,5.64\nDEMO-A-00611,0.12"]
    evidence = [{"claim": "DEMO-A-00612 is 5.6 sigma off"},      # rounded: fine
                {"claim": "DEMO-A-00612 is 5.64 sigma off"},     # as written: fine
                {"claim": "the metric moved"},                   # nothing to check
                {"claim": "DEMO-A-00700 is 5.64 sigma off"},     # lot never seen
                {"claim": "DEMO-A-00611 is 3.20 sigma off"}]     # number never seen
    assert unsupported_claims(evidence, results) == [e["claim"] for e in evidence[3:]]


def test_model_never_sees_the_truth(lines, decoy):
    model = Scripted(call("material_lots"), {"content": "done"}, final("material"))
    case, truth, _, _ = decoy
    built = [build(lines, truth.scenario, 1, truth.seed)]
    _, _, answers = evaluate_cases(lines, {"agent": Agent(model)}, built)
    sent = json.dumps(model.sent)
    for secret in (truth.scenario, case.case_id, "decoy"):
        assert secret not in sent
    assert answers["answer"].tolist() == ["material"]
