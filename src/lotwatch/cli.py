import argparse
import json
import logging

from .config import load_lines


def _stay_awake() -> None:
    """Ask Windows not to sleep while this process runs; ends with the process. No-op elsewhere.

    Long agent runs died when the computer slept. Power settings are left untouched.
    """
    import sys
    if sys.platform == "win32":
        import ctypes
        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def main() -> None:
    parser = argparse.ArgumentParser(prog="lotwatch")
    parser.add_argument("--configs", default="configs")
    sub = parser.add_subparsers(dest="command", required=True)
    p_run = sub.add_parser("run", help="run one monitoring cycle for every line")
    p_run.add_argument("--data", default="var")
    p_run.add_argument("--notify", action="store_true", help="write messages to the outbox")
    p_eval = sub.add_parser("evaluate", help="score the engine against injected faults")
    p_eval.add_argument("--line", default="DEMO-A")
    p_eval.add_argument("--seeds", type=int, default=30)
    p_hard = sub.add_parser("harder-evaluate",
                            help="score per-part limits and triage on smaller faults, apart "
                                 "or starting together")
    p_hard.add_argument("--line", default="DEMO-A")
    p_hard.add_argument("--seeds", type=int, default=30)
    p_rules = sub.add_parser("rules-evaluate",
                             help="score the rule gates on candidates with a known answer")
    p_rules.add_argument("--seeds", type=int, default=30)
    p_cases = sub.add_parser("cases-evaluate",
                             help="score triage and the rules baseline on investigation cases with a known cause")
    p_cases.add_argument("--answers", help="also write every answer to this CSV file")
    p_cases.add_argument("--set", default="original", choices=["original", "fresh", "final", "hard", "hard2", "final2", "hard3"],
                         help="case set; fresh, final and hard come from seeds nothing was "
                              "tuned on, and hard has smaller faults and simultaneous decoys")
    p_later = sub.add_parser("cases-later",
                             help="ask fault cases again at their 1st, 3rd, 5th and 8th "
                                  "flagged lot, and score triage, rules and causal triage")
    p_later.add_argument("--answers", help="also write every answer to this CSV file")
    p_later.add_argument("--sets", default="original,fresh",
                         help="case sets, comma-separated (original, fresh, final, hard, hard2, "
                              "final2, hard3)")
    p_agent = sub.add_parser("agent-evaluate",
                             help="score the LLM agent and triage on investigation cases")
    p_agent.add_argument("--model", default="qwen3:4b-instruct", help="Ollama model name")
    p_agent.add_argument("--host", default="http://127.0.0.1:11434")
    p_agent.add_argument("--think", action="store_true", help="let the model reason first")
    p_agent.add_argument("--ctx", type=int, default=8192, help="context window, tokens")
    p_agent.add_argument("--temperature", type=float, default=0.0)
    p_agent.add_argument("--split", choices=["dev", "test"], default="dev")
    p_agent.add_argument("--set", help="score every case of this case set instead of a split "
                                       "of the original set (e.g. hard)")
    p_agent.add_argument("--out", help="write every run (JSON lines) to this file")
    p_agent.add_argument("--scenarios", help="only these scenarios, comma-separated")
    p_agent.add_argument("--v5", action="store_const", const=5, dest="version", default=4,
                         help="agent version 5: may say can't tell")
    p_agent.add_argument("--v6", action="store_const", const=6, dest="version",
                         help="agent version 6: also sends back a none its checks contradict")
    p_inv = sub.add_parser("investigate", help="run the LLM agent on one case and show it")
    p_inv.add_argument("case", help="case id, e.g. parameter_with_decoy-01")
    p_inv.add_argument("--model", default="qwen3:4b-instruct")
    p_inv.add_argument("--host", default="http://127.0.0.1:11434")
    p_inv.add_argument("--think", action="store_true")
    p_inv.add_argument("--ctx", type=int, default=8192, help="context window, tokens")
    p_inv.add_argument("--temperature", type=float, default=0.0)
    p_inv.add_argument("--v5", action="store_const", const=5, dest="version", default=4)
    p_inv.add_argument("--v6", action="store_const", const=6, dest="version")
    p_tep = sub.add_parser("tep-evaluate", help="score the SPC rules on Tennessee Eastman data")
    p_tep.add_argument("--data", default="data/tep")
    p_tep.add_argument("--runs", type=int, default=None, help="first N runs per fault (all)")
    p_tep.add_argument("--rules", default="1,2,5", help="Nelson rules, comma-separated")
    p_cmp = sub.add_parser("tep-compare", help="compare detectors at one false alarm rate")
    p_cmp.add_argument("--data", default="data/tep")
    p_cmp.add_argument("--runs", type=int, default=None, help="first N runs per fault (all)")
    p_cmp.add_argument("--far", type=float, default=0.01, help="false alarm rate per sample")
    p_cmp.add_argument("--lam", type=float, default=0.2, help="EWMA smoothing weight")
    p_cmp.add_argument("--explained", type=float, default=0.9, help="PCA variance kept")
    p_dl = sub.add_parser("tep-download", help="download and check the Tennessee Eastman data")
    p_dl.add_argument("--data", default="data/tep")
    p_dl.add_argument("--all", action="store_true", help="include faulty training (~0.5 GB)")
    p_serve = sub.add_parser("serve", help="start the dashboard")
    p_serve.add_argument("--data", default="var")
    p_serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    if args.command == "run":
        from .pipeline import run_all
        reports = run_all(load_lines(args.configs), args.data, dry_run=not args.notify)
        print(json.dumps(reports, indent=2))
        if any("error" in r for r in reports):
            raise SystemExit(1)
    elif args.command == "evaluate":
        from .evaluate import evaluate, evaluate_alerts
        cfg = load_lines(args.configs)[args.line]
        tables = evaluate(cfg, args.seeds) if "spc" in cfg.alert_kinds \
            else evaluate_alerts(cfg, args.seeds)
        for table in tables:
            print(table.round(4).to_string(index=False), end="\n\n")
    elif args.command == "harder-evaluate":
        from .evaluate import evaluate_harder
        table = evaluate_harder(load_lines(args.configs)[args.line], seeds=args.seeds)
        print(table.round(3).to_string(index=False))
    elif args.command == "rules-evaluate":
        from .evaluate import evaluate_rules
        for table in evaluate_rules(args.seeds):
            print(table.round(3).to_string(index=False), end="\n\n")
    elif args.command == "cases-evaluate":
        from .evaluate import blame_stats, evaluate_cases
        by_scenario, by_split, answers = evaluate_cases(load_lines(args.configs),
                                                        case_set=args.set)
        print(by_scenario.round(3).to_string(index=False), end="\n\n")
        print(by_split.round(3).to_string(index=False), end="\n\n")
        print(blame_stats(answers).round(3).to_string(index=False))
        if args.answers:
            answers.to_csv(args.answers, index=False)
    elif args.command == "cases-later":
        from .evaluate import blame_stats, evaluate_later
        table, answers = evaluate_later(load_lines(args.configs),
                                        case_sets=tuple(args.sets.split(",")))
        wide = table.pivot_table(index=["scenario", "ask"], columns="investigator",
                                 values="correct", sort=False)
        print(wide.round(3).to_string(), end="\n\n")
        for ask, a in answers.groupby("ask"):
            lots = a["lots_since_first_flag"].median()
            print(f"asked at flagged lot {ask} (the fault's last if it has fewer), median "
                  f"{lots:g} lots after the first:")
            print(blame_stats(a).drop(columns="blames something on a false alarm")
                  .round(3).to_string(index=False), end="\n\n")
        if args.answers:
            answers.to_csv(args.answers, index=False)
    elif args.command == "agent-evaluate":
        import dataclasses

        from .agent import Agent, OllamaChat
        from .evaluate import INVESTIGATORS, agent_stats, evaluate_cases
        _stay_awake()
        agent = Agent(OllamaChat(args.model, args.host, args.think, args.ctx, args.temperature),
                      version=args.version)
        if args.out:
            open(args.out, "w").close()

        def logged(cfg, case, data, series):  # write each run as it ends: long runs can die
            record = agent.investigate(cfg, case, data, series)
            print(f"{len(agent.records):>3} {case.case_id}: {record.cause} "
                  f"({record.seconds:.0f} s)", flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(dataclasses.asdict(record), ensure_ascii=False) + "\n")
            return record.cause

        lines = load_lines(args.configs)
        case_set = args.set or "original"
        cases = None
        if args.scenarios:
            from .cases import all_cases
            wanted = set(args.scenarios.split(","))
            cases = [c for c in all_cases(lines, case_set) if c[1].scenario in wanted]
        by_scenario, by_split, _ = evaluate_cases(
            lines, {**INVESTIGATORS, f"agent v{args.version} {args.model}": logged}, cases,
            split=None if args.set else args.split, case_set=case_set)
        print(by_scenario.round(3).to_string(index=False), end="\n\n")
        print(by_split.round(3).to_string(index=False), end="\n\n")
        print(agent_stats(agent.records).round(3).T.to_string(header=False))
    elif args.command == "investigate":
        from .agent import Agent, OllamaChat
        from .cases import find
        lines = load_lines(args.configs)
        case, truth, seen, series = find(lines, args.case)
        model = OllamaChat(args.model, args.host, args.think, args.ctx, args.temperature)
        record = Agent(model, version=args.version).investigate(lines[case.line], case, seen, series)
        for call in record.tool_calls:
            print(f"> {call['name']}({json.dumps(call['args'])})")
            print(call.get("result") or f"Error: {call['error']}", end="\n\n")
        print("Checks:", json.dumps(record.checks))
        settled = (f", settled from {record.model_cause}"
                   if record.model_cause and record.model_cause != record.cause else "")
        print(f"Answer: {record.cause}{settled} (truth: {truth.cause}, {truth.split} case)")
        for item in record.evidence:
            print(f"- [{item.get('tool')}] {item.get('claim')}")
        print(record.summary)
        if record.unsupported:
            print("Unsupported:", *record.unsupported, sep="\n- ")
        for retry in record.retries:
            print(f"Sent back: {retry['cause']}, for:",
                  *retry["misreads"], *retry["violations"], sep="\n- ")
        if record.violations:
            print("Breaks the rules:", *record.violations, sep="\n- ")
        if record.misreads:
            print("Misread:", *record.misreads, sep="\n- ")
        if record.context_full:
            print("Warning: the context window filled up; early messages may have been dropped")
        print(f"{record.seconds:.0f} s, {record.prompt_tokens} prompt and "
              f"{record.output_tokens} output tokens")
    elif args.command == "tep-download":
        from .tep import FILES, download
        names = [n for n in FILES if args.all or n != "faulty_training"]
        download(args.data, names)
    elif args.command == "tep-evaluate":
        from .tep_evaluate import evaluate as tep_evaluate
        rules = tuple(int(r) for r in args.rules.split(","))
        for table in tep_evaluate(args.data, args.runs, rules):
            print(table.round(4).to_string(index=False), end="\n\n")
    elif args.command == "tep-compare":
        from .tep_evaluate import compare
        overall, detection, delay = compare(args.data, args.far, args.runs, args.lam,
                                            args.explained)
        print(overall.round(4).to_string(index=False), end="\n\n")
        print("Detection rate (share of samples alarmed after onset)")
        print(detection.round(3).to_string(index=False), end="\n\n")
        print("Median delay to first alarm after onset (minutes)")
        print(delay.to_string(index=False))
    else:
        import uvicorn

        from .api import create_app
        uvicorn.run(create_app(args.configs, args.data), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
