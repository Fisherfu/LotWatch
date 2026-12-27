"""Score the LLM agent's run on the hard case set against the other investigators.

    python scripts/agent_hard.py

The log in results/agent/ is what `lotwatch agent-evaluate --set hard --out` wrote. Its answers
are replayed; the other investigators are rerun on the same cases.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from lotwatch.config import load_lines
from lotwatch.evaluate import INVESTIGATORS, blame_stats, evaluate_cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log", default="results/agent/qwen3-4b-instruct-hard-v4.jsonl")
    parser.add_argument("--set", default="hard")
    parser.add_argument("--name", default="agent v4", help="label for the logged agent")
    args = parser.parse_args()
    lines = Path(args.log).read_text("utf-8").splitlines()
    answers = {r["case_id"]: r["cause"] for r in map(json.loads, lines)}

    def agent(cfg, case, data, series):
        return answers[case.case_id]

    by_scenario, _, scored = evaluate_cases(load_lines("configs"),
                                            {**INVESTIGATORS, args.name: agent},
                                            split=None, case_set=args.set)
    pd.set_option("display.width", 250)
    print(by_scenario.round(3).to_string(index=False), end="\n\n")
    print(blame_stats(scored).round(3).to_string(index=False), end="\n\n")
    mine = scored[scored["investigator"] == args.name]
    print(pd.crosstab(mine["scenario"], mine["answer"]).to_string())


if __name__ == "__main__":
    main()
