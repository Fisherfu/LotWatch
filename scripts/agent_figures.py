"""Draw the README figures for the LLM investigation agent, from its run logs.

    pip install -e ".[plots]"
    python scripts/agent_figures.py

The logs in results/agent/ are what `lotwatch agent-evaluate --out` wrote. The truth comes from
the case scenarios, for scoring only. The case data is regenerated from its seed, and the tools
are rerun with the arguments the model used, so every number on the figures is computed here.
The sentences on the trace describe the default case, a material lot with a decoy temperature
step; check them if you draw another case.
"""

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from tep_figures import AXIS, GRID, INK, INK_2, SERIES_1, tidy

from lotwatch.cases import SCENARIOS, find
from lotwatch.config import load_lines
from lotwatch.evaluate import evaluate_cases
from lotwatch.tools import GAP, NEAR, OFF, Toolbox, assess

BASELINE = "#b4b4b4"  # neutral: methods compared against, not a series of their own
LOGS = "qwen3-4b-instruct-{split}-{version}.jsonl"


def read_log(folder: Path, split: str, version: str) -> dict[str, dict]:
    path = folder / LOGS.format(split=split, version=version)
    return {r["case_id"]: r for r in map(json.loads, path.read_text("utf-8").splitlines())}


def accuracy(records: dict[str, dict]) -> float:
    right = [r["cause"] == SCENARIOS[case.rsplit("-", 1)[0]][1] for case, r in records.items()]
    return 100 * sum(right) / len(right)


def versions(folder: Path, out: Path) -> None:
    """Build-case accuracy per version, and the one final score on held-out cases."""
    lines = load_lines("configs")
    baselines = {}
    for split in ("dev", "test"):
        _, by_split, _ = evaluate_cases(lines, split=split)
        row = by_split.iloc[0]
        baselines[split] = {"rule-based triage": 100 * row["triage (asked lot)"],
                            "rules on the agent's tools": 100 * row["rules on agent tools"]}
    dev = {v: accuracy(read_log(folder, "dev", v)) for v in ("v1", "v2", "v3", "v4")}
    test = accuracy(read_log(folder, "test", "v4"))
    n_dev = len(read_log(folder, "dev", "v1"))
    n_test = len(read_log(folder, "test", "v4"))

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True,
                                      gridspec_kw={"width_ratios": [4, 3]})
    bars = left.bar(list(dev), list(dev.values()), width=0.55, color=SERIES_1)
    # Inside the bar tops: the reference lines cross the space above the bars.
    left.bar_label(bars, fmt="%.1f%%", padding=-14, color="white", fontsize=8,
                   fontweight="semibold")
    for name, value in baselines["dev"].items():
        left.axhline(value, color=INK_2, linewidth=1.1, linestyle=(0, (6, 4)), zorder=0.5)
        left.text(3.42, value, f"{name} {value:.1f}%", va="center", ha="left",
                  color=INK_2, fontsize=8)
    left.set_xlim(-0.5, 3.4)
    left.set_title(f"Build cases ({n_dev}): each version fixed what the last got wrong",
                   color=INK)
    names = [*baselines["test"], "agent v4"]
    values = [*baselines["test"].values(), test]
    bars = right.bar(["rule-based\ntriage", "rules on the\nagent's tools", "agent v4"], values,
                     width=0.55, color=[BASELINE, BASELINE, SERIES_1])
    right.bar_label(bars, fmt="%.1f%%", padding=3, color=INK, fontsize=8)
    right.set_title(f"Held-out cases ({n_test}), scored once", color=INK)
    for ax in (left, right):
        tidy(ax)
        ax.set_ylim(0, 105)
        ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0f}%")
    left.set_ylabel("cases answered correctly")
    fig.suptitle("Tools and stated rules did most of the work: code applying the same rules "
                 "scores close to the agent", x=0.01, ha="left", y=1.02, fontsize=11,
                 fontweight="semibold")
    fig.tight_layout(w_pad=6)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out} ({dict(zip(names, values))})")


def _card(ax, x, y, w, h, title, body, accent=False, width=46):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                facecolor="#f4f8fd" if accent else "#f6f6f6",
                                edgecolor=SERIES_1 if accent else GRID, linewidth=1.0))
    ax.text(x + 0.012, y + h - 0.018, title, va="top", ha="left", fontsize=8.5,
            fontweight="semibold", color=INK)
    ax.text(x + 0.012, y + h - 0.058, textwrap.fill(body, width), va="top", ha="left",
            fontsize=8, color=INK_2, linespacing=1.35)


def _sigma(z) -> str:
    return f"{z:+.2f}σ".replace("-", "−")


def trace(folder: Path, out: Path, case_id: str) -> None:
    """One held-out case: tools called, the check form, the answer sent back, the answer."""
    record = read_log(folder, "test", "v4")[case_id]
    lines = load_lines("configs")
    case, truth, seen, series = find(lines, case_id)
    box = Toolbox(lines[case.line], case, seen, series)
    for call in record["tool_calls"]:
        box.call(call["name"], call["args"])

    def fact(key):
        values = box.facts.get(key)
        return next(iter(values)) if values else None

    param = box.station.params[0]
    metric_ago = fact("metric.started_lots_ago")
    material = seen.lots.set_index("lot_id").loc[case.lot_id, "material_lot"]
    machine = fact("machine.asked_lot_machine")
    tools = {
        "metric_history": f"{case.metric} first beyond ±{OFF:g}σ {metric_ago} lots before "
                          "the asked lot",
        "parameter_history": f"{param} {_sigma(fact(f'parameter.{param}.asked_lot_z'))} at "
                             f"the asked lot, beyond ±{OFF:g}σ since "
                             f"{fact(f'parameter.{param}.started_lots_ago')} lots before",
        "machine_comparison": f"{machine} differs from the other machines by "
                              f"{_sigma(fact('machine.gap'))}",
        "material_lots": f"{material} {box.cfg.material_property} "
                         f"{_sigma(fact('material.asked_lot_property_z'))}, first used "
                         f"{fact('material.started_lots_ago')} lots before the asked lot",
    }

    checks = record["checks"]
    verdict = assess(checks)
    began_metric = checks["metric_started_lots_ago"] or 0

    def reason(cause: str, began) -> str:
        """Why the rules rule a cause out, from the same numbers `assess` used."""
        if cause == "machine":
            return f"gap not over +{GAP:g}σ"
        if "not beyond" in verdict[cause]:
            return f"not beyond ±{OFF:g}σ"
        return f"began {began - began_metric} lots before the metric (rule: within {NEAR})"

    param_check, material_check = checks["parameters"][param], checks["material"]
    rows = [
        ("parameter", param, _sigma(param_check["asked_lot_z"]),
         param_check["started_lots_ago"]),
        ("material", material, _sigma(material_check["asked_lot_property_z"]),
         material_check["started_lots_ago"]),
        ("machine", checks["machine"]["asked_lot_machine"],
         f"gap {_sigma(checks['machine']['gap'])}", None),
    ]

    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.text(0.02, 0.975, "One alert, investigated by the agent", fontsize=12,
            fontweight="semibold", color=INK, va="top")
    ax.text(0.02, 0.915, f"Held-out case {case_id}: {case.metric} on part {case.part} alarmed "
            f"at lot {case.lot_id}. A mould temperature step and a new material lot both "
            "look off; only one moved the metric.", fontsize=8.5, color=INK_2, va="top")
    ax.text(0.02, 0.835, "1  Tools it called, with each tool's summary line", fontsize=9,
            fontweight="semibold", color=INK)
    calls = [c["name"] for c in record["tool_calls"]]
    for i, name in enumerate(calls):
        _card(ax, 0.02, 0.655 - i * 0.205, 0.30, 0.16, name, tools[name], width=50)

    x0, cols = 0.35, (0.36, 0.52, 0.62, 0.72)
    ax.text(x0, 0.835, "2  Check form it filled before naming a cause", fontsize=9,
            fontweight="semibold", color=INK)
    y = 0.77
    for col, x in zip(("cause", "at asked lot", "change began", "by the rules"), cols):
        ax.text(x, y, col, fontsize=8, color=INK_2, fontweight="semibold")
    ax.plot([x0, 0.97], [y - 0.02, y - 0.02], color=AXIS, linewidth=0.8)
    yy = y - 0.075
    ax.text(cols[0], yy, f"metric: {case.metric}", fontsize=8, color=INK)
    ax.text(cols[1], yy, "alarmed", fontsize=8, color=INK)
    ax.text(cols[2], yy, f"{began_metric} lots ago", fontsize=8, color=INK)
    for i, (cause, what, level, began) in enumerate(rows):
        yy = y - 0.145 - i * 0.07
        fits = verdict.get(cause) is None
        weight = "semibold" if fits else "normal"
        ax.text(cols[0], yy, f"{cause}: {what}", fontsize=8, color=INK, fontweight=weight)
        ax.text(cols[1], yy, level, fontsize=8, color=INK)
        ax.text(cols[2], yy, "–" if began is None else f"{began} lots ago", fontsize=8,
                color=INK)
        ax.text(cols[3], yy, "fits" if fits else "ruled out: " + reason(cause, began),
                fontsize=8, color=SERIES_1 if fits else INK_2, fontweight=weight)

    retry = record["retries"][0] if record["retries"] else None
    if retry:
        named = {"metric.started_lots_ago": "metric start", "machine.gap": "machine gap"}
        sent = []
        for m in retry["misreads"]:
            key, _, rest = m.partition(": ")
            wrote, _, shown = rest.partition(", tools showed ")
            shown = shown.strip("[]").replace("-", "−")
            wrote = "left blank" if wrote == "left blank" else f"wrote {wrote}"
            sent.append(f"{named.get(key, key)}: {wrote}, tools showed {shown}")
        _card(ax, x0, 0.04, 0.29, 0.34, "3  First answer sent back",
              f"Its check form disagreed with the tools ({'; '.join(sent)}). It was told "
              "which values, copied them again and decided again. The check uses the tools' "
              "numbers and the stated rules, never the truth.", width=46)

    right = truth.cause == record["cause"]
    cited = ("The unsupported-claim check found no invented lot or number." if not
             record["unsupported"] else f"{len(record['unsupported'])} claims cite values no "
             "tool showed.")
    _card(ax, 0.68, 0.04, 0.29, 0.34,
          f"4  Answer: {record['cause']} ({'correct' if right else 'wrong'})",
          f"The material lot is beyond ±{OFF:g}σ and began within {NEAR} lots of the metric; "
          f"the temperature step began {param_check['started_lots_ago'] - began_metric} lots "
          f"before the metric, so the rules mark it a decoy. {cited} Local {record['model']}, "
          f"{record['seconds']:.0f} s, {record['prompt_tokens']:,} prompt and "
          f"{record['output_tokens']:,} output tokens.", accent=True, width=46)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", type=Path, default=Path("results/agent"))
    parser.add_argument("--out", type=Path, default=Path("docs"))
    parser.add_argument("--case", default="material_with_decoy-02")
    args = parser.parse_args()
    versions(args.logs, args.out / "agent_versions.png")
    trace(args.logs, args.out / "agent_trace.png", args.case)
