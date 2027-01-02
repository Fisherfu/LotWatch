"""Agent version 5: "can't tell" answers, the tie check, and settling a rule-breaking answer."""

import pytest
from test_agent import Scripted, call, final

from lotwatch.agent import MAX_RETRIES, TIE, Agent, answer_schema, rule_violations, settle
from lotwatch.cases import find
from lotwatch.config import load_lines
from lotwatch.tools import Toolbox, decide, tool_rules


@pytest.fixture(scope="module")
def lines():
    return load_lines("configs")


def form(param_z, param_ago, material_z, material_ago, gap=0.2, metric_ago=0):
    return {"metric_started_lots_ago": metric_ago,
            "parameters": {"mold_temp_c": {"asked_lot_z": param_z, "started_lots_ago": param_ago}},
            "material": {"asked_lot_property_z": material_z, "started_lots_ago": material_ago},
            "machine": {"asked_lot_machine": "M1", "gap": gap}}


def test_v5_rules_on_two_causes_that_fit():
    tie, closer = form(6.0, 0, 5.0, 0), form(6.0, 3, 5.0, 0)
    assert decide(tie) == TIE and decide(closer) == "material"
    assert rule_violations("material", tie) == []  # version 4 lets either through
    [why] = rule_violations("material", tie, version=5)
    assert "cannot tell them apart" in why and why.endswith(TIE)
    assert rule_violations(TIE, tie, version=5) == []
    assert rule_violations("material", closer, version=5) == []
    assert "closer" in rule_violations("parameter", closer, version=5)[0]
    assert "closer" in rule_violations(TIE, closer, version=5)[0]
    assert "not beyond" in rule_violations(TIE, form(6.0, 0, 2.0, 0), version=5)[0]
    assert rule_violations("none", tie, version=5) == []


def test_settle_drops_what_the_rules_rule_out_and_completes_a_tie():
    noise = form(0.1, None, 2.04, 24)                 # the material lot is not unusual
    assert settle("material", noise) == "none"
    assert settle("material", form(6.0, 0, 5.0, 0)) == TIE
    assert settle("parameter", form(6.0, 3, 5.0, 0)) == "material"
    assert settle("machine", form(0.1, None, 0.3, 9, gap=1.6)) == "machine"
    assert settle("none", form(6.0, 0, 5.0, 0)) == "none"  # never names a cause on its own


def test_v5_schema_offers_cant_tell_only_with_material(lines):
    case, _, seen, series = find(lines, "parameter_with_decoy-01")
    box = Toolbox(lines[case.line], case, seen, series)
    assert TIE not in answer_schema(box)["properties"]["cause"]["enum"]
    assert TIE in answer_schema(box, version=5)["properties"]["cause"]["enum"]
    coat = find(lines, "machine_early-00")
    box = Toolbox(lines[coat[0].line], coat[0], coat[2], coat[3])
    assert TIE not in answer_schema(box, version=5)["properties"]["cause"]["enum"]


def test_v5_sends_a_broken_tie_back_then_settles_it(lines):
    case, _, seen, series = find(lines, "hard/parameter_with_simultaneous_decoy-00")
    cfg = lines[case.line]
    assert tool_rules(cfg, case, seen, series) == TIE
    box = Toolbox(cfg, case, seen, series)
    for name, args in (("metric_history", {}), ("parameter_history", {"param": "mold_temp_c"}),
                       ("material_lots", {}), ("machine_comparison", {})):
        box.call(name, args)

    def fact(key):
        return next(iter(box.facts[key]))

    checks = {"metric_started_lots_ago": fact("metric.started_lots_ago"),
              "parameters": {"mold_temp_c": {
                  k: fact(f"parameter.mold_temp_c.{k}") for k in ("asked_lot_z", "started_lots_ago")}},
              "material": {k: fact(f"material.{k}")
                           for k in ("asked_lot_property_z", "started_lots_ago")},
              "machine": {k: fact(f"machine.{k}") for k in ("asked_lot_machine", "gap")}}
    tools = [call("metric_history"), call("parameter_history", param="mold_temp_c"),
             call("material_lots"), call("machine_comparison"), {"content": "done"}]
    model = Scripted(*tools, *[final("material", checks=checks)] * (MAX_RETRIES + 1))
    record = Agent(model, version=5).investigate(cfg, case, seen, series)
    assert record.misreads == [] and len(record.retries) == MAX_RETRIES
    assert "cannot tell them apart" in model.sent[-1][-1]["content"]
    assert record.model_cause == "material" and record.cause == TIE
    # Answered as a tie, it is accepted at once.
    model = Scripted(*tools, final(TIE, checks=checks))
    record = Agent(model, version=5).investigate(cfg, case, seen, series)
    assert record.retries == [] and record.cause == record.model_cause == TIE
    # Version 4 cannot give that answer: it does not parse, so it is scored as none.
    model = Scripted(*tools, final(TIE, checks=checks))
    record = Agent(model).investigate(cfg, case, seen, series)
    assert record.bad_final and record.cause == "none"


def test_v6_sends_back_a_none_its_checks_contradict(lines):
    from lotwatch.agent import SYSTEM_V6, missed
    worn = form(0.1, None, 0.3, 9, gap=2.06)
    assert rule_violations("none", worn, version=5) == []
    [why] = rule_violations("none", worn, version=6)
    assert why == missed(worn)[0] and "2.06 is over +1 sigma" in why
    assert missed(form(6.0, 0, 5.0, 0)) and len(missed(form(6.0, 0, 5.0, 0))) == 2
    assert missed(form(0.1, None, 0.3, 9, gap=0.4)) == []
    assert "well over" not in SYSTEM_V6 and "Its gap alone decides." in SYSTEM_V6
    with pytest.raises(ValueError):
        Agent(Scripted(), version=7)

    case, _, seen, series = find(lines, "machine_early-00")
    cfg = lines[case.line]
    box = Toolbox(cfg, case, seen, series)
    box.call("machine_comparison", {})
    gap, machine = (next(iter(box.facts[f"machine.{k}"])) for k in ("gap", "asked_lot_machine"))
    assert gap > 1
    checks = {"machine": {"asked_lot_machine": machine, "gap": gap}}
    tools = [call("machine_comparison"), {"content": "done"}]
    model = Scripted(*tools, final("none", checks=checks), final("machine", checks=checks))
    record = Agent(model, version=6).investigate(cfg, case, seen, series)
    assert record.retries[0]["cause"] == "none" and record.cause == "machine"
    assert model.sent[-1][-1]["content"].startswith("You answered none")
    # A none kept through every retry stays none: the model has the last word.
    model = Scripted(*tools, *[final("none", checks=checks)] * (MAX_RETRIES + 1))
    record = Agent(model, version=6).investigate(cfg, case, seen, series)
    assert len(record.retries) == MAX_RETRIES and record.cause == "none"


def test_v6_settles_on_the_readings_the_tools_agree_with():
    noise = form(-0.69, None, -1.31, 4)
    metric_misread = frozenset({"metric.started_lots_ago"})
    assert settle("material", noise, metric_misread) == "none"        # its size alone rules it out
    assert settle("material", noise, frozenset({"material.asked_lot_property_z"})) == "material"
    assert settle("machine|material", form(0.1, None, 0.2, 4, gap=0.15), metric_misread) == "none"
    late = form(6.0, 20, 0.2, 4)                                      # a big step, read late
    assert settle("parameter", late, metric_misread) == "parameter"   # timing in doubt: kept
    assert settle("parameter", late) == "none"
