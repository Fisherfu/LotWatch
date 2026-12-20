import json

import pytest

from lotwatch.agent import (
    MAX_RETRIES,
    MAX_TOOL_CALLS,
    Agent,
    answer_schema,
    misread_checks,
    rule_violations,
    unsupported_claims,
)
from lotwatch.cases import FIRST_SEED, SCENARIOS, build, find
from lotwatch.config import load_lines
from lotwatch.evaluate import evaluate_cases
from lotwatch.tools import NEAR, Toolbox, ToolError, assess, tool_rules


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


def final(cause, *claims, checks=None):
    return {"content": json.dumps({"checks": checks or {}, "cause": cause, "summary": "s",
                                   "evidence": [{"tool": "parameter_history", "claim": c}
                                                for c in claims]})}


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
    ago = next(iter(box.facts["parameter.mold_temp_c.started_lots_ago"]))
    checks = {"parameters": {"mold_temp_c": {"asked_lot_z": z, "started_lots_ago": ago}}}
    model = Scripted(call("parameter_history", param="mold_temp_c", lots=5),
                     {"content": "Mould temperature jumped at the alert lot."},
                     final("parameter", f"mold_temp_c at {case.lot_id} is {z:.1f} sigma",
                           "R999 is 9.99 sigma off", checks=checks))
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


def test_summaries_do_the_arithmetic(lines, decoy):
    case, _, seen, series = decoy
    box = Toolbox(lines[case.line], case, seen, series)
    first = box.call("parameter_history", {"param": "mold_temp_c"}).splitlines()
    z = float(first[-1].split(",")[-1])
    assert first[0].startswith(f"Summary: at the asked lot mold_temp_c is {z:+.2f} sigma")
    assert box.facts["parameter.mold_temp_c.asked_lot_z"] == {round(z, 2)}
    material = box.call("material_lots", {}).splitlines()
    assert "melt_index_z" in material[1] and "mean_z" not in material[1].replace(
        "wall_mm_mean_z", "")
    ago = box.facts["material.started_lots_ago"]
    assert f"{next(iter(ago))} lots before the asked lot" in material[0]


def test_misread_checks():
    facts = {"parameter.mold_temp_c.asked_lot_z": {7.21},
             "parameter.mold_temp_c.started_lots_ago": {0},
             "machine.asked_lot_machine": {"M1"}, "machine.gap": {0.86}}
    good = {"parameters": {"mold_temp_c": {"asked_lot_z": 7.2, "started_lots_ago": 0}},
            "machine": {"asked_lot_machine": "M1", "gap": 0.86},
            "material": {"asked_lot_property_z": None, "started_lots_ago": None}}
    assert misread_checks(good, facts) == []
    bad = {"parameters": {"mold_temp_c": {"asked_lot_z": 0.0, "started_lots_ago": None}},
           "machine": {"asked_lot_machine": "M3", "gap": "big"},
           "material": {"asked_lot_property_z": 8.18, "started_lots_ago": None}}
    found = misread_checks(bad, facts)
    assert [m.split(":")[0] for m in found] == [
        "parameter.mold_temp_c.asked_lot_z", "parameter.mold_temp_c.started_lots_ago",
        "material.asked_lot_property_z", "machine.asked_lot_machine", "machine.gap"]


def test_misreads_are_sent_back_once_and_recorded(lines, decoy):
    case, _, seen, series = decoy
    box = Toolbox(lines[case.line], case, seen, series)
    box.call("parameter_history", {"param": "mold_temp_c"})
    z = next(iter(box.facts["parameter.mold_temp_c.asked_lot_z"]))
    ago = next(iter(box.facts["parameter.mold_temp_c.started_lots_ago"]))
    wrong = {"parameters": {"mold_temp_c": {"asked_lot_z": 0.0, "started_lots_ago": None}}}
    right = {"parameters": {"mold_temp_c": {"asked_lot_z": z, "started_lots_ago": ago}}}
    model = Scripted(call("parameter_history", param="mold_temp_c"), {"content": "done"},
                     final("none", checks=wrong), final("parameter", checks=right))
    record = Agent(model).investigate(lines[case.line], case, seen, series)
    [retry] = record.retries
    assert retry["cause"] == "none" and record.cause == "parameter"
    assert retry["misreads"][0].startswith("parameter.mold_temp_c.asked_lot_z: 0.0")
    assert record.misreads == [] and record.violations == [] and record.checks == right
    assert "parameter.mold_temp_c.asked_lot_z: 0.0" in model.sent[-1][-1]["content"]
    # Still wrong after every retry: kept as it is.
    model = Scripted(call("parameter_history", param="mold_temp_c"), {"content": "done"},
                     *[final("none", checks=wrong)] * (MAX_RETRIES + 1))
    record = Agent(model).investigate(lines[case.line], case, seen, series)
    assert len(record.retries) == MAX_RETRIES and record.misreads
    assert len(model.sent) == 2 + MAX_RETRIES + 1
    # A retry that does not parse is scored as none, not as the answer sent back.
    model = Scripted(call("parameter_history", param="mold_temp_c"), {"content": "done"},
                     final("material", checks=wrong), {"content": "{\"cause\": \"mat"})
    record = Agent(model).investigate(lines[case.line], case, seen, series)
    assert record.bad_final and record.cause == "none" and record.checks == {}


def test_a_cause_its_own_checks_rule_out_is_sent_back(lines, decoy):
    case, _, seen, series = decoy
    box = Toolbox(lines[case.line], case, seen, series)
    box.call("material_lots", {})
    material = {k: next(iter(box.facts[f"material.{k}"]))
                for k in ("asked_lot_property_z", "started_lots_ago")}
    checks = {"metric_started_lots_ago": None, "material": material}
    # In this case the decoy material lot started well before the metric moved.
    assert material["started_lots_ago"] > NEAR
    model = Scripted(call("material_lots"), {"content": "done"},
                     final("material", checks=checks), final("none", checks=checks))
    record = Agent(model).investigate(lines[case.line], case, seen, series)
    assert record.retries[0]["violations"][0].startswith("the material lot started")
    assert "Your checks rule out" in model.sent[-1][-1]["content"]
    assert record.cause == "none" and record.violations == []


def test_assess_and_rules_on_the_agent_tools(lines, decoy):
    ok = {"metric_started_lots_ago": 1,
          "parameters": {"p": {"asked_lot_z": 6.0, "started_lots_ago": 0}},
          "material": {"asked_lot_property_z": -1.3, "started_lots_ago": 1},
          "machine": {"gap": 0.57}}
    verdict = assess(ok)
    assert verdict["parameter"] is None
    assert "not beyond" in verdict["material"] and "not over" in verdict["machine"]
    late = {**ok, "parameters": {"p": {"asked_lot_z": 6.0, "started_lots_ago": 13}}}
    assert "more than" in assess(late)["parameter"]
    assert rule_violations("none", late) == []
    case, truth, seen, series = decoy
    assert tool_rules(lines[case.line], case, seen, series) == truth.cause


def test_material_is_no_answer_at_a_station_without_material(lines):
    coat = find(lines, "machine_early-00")
    box = Toolbox(lines[coat[0].line], coat[0], coat[2], coat[3])
    schema = answer_schema(box)
    assert "material" not in schema["properties"]["cause"]["enum"]
    assert "material" not in schema["properties"]["checks"]["properties"]
    assert next(iter(schema["properties"])) == "checks"
