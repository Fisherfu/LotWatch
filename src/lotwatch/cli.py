import argparse
import json
import logging

from .config import load_lines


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
    p_rules = sub.add_parser("rules-evaluate",
                             help="score the rule gates on candidates with a known answer")
    p_rules.add_argument("--seeds", type=int, default=30)
    p_cases = sub.add_parser("cases-evaluate",
                             help="score triage on investigation cases with a known cause")
    p_cases.add_argument("--answers", help="also write every answer to this CSV file")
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
    elif args.command == "rules-evaluate":
        from .evaluate import evaluate_rules
        for table in evaluate_rules(args.seeds):
            print(table.round(3).to_string(index=False), end="\n\n")
    elif args.command == "cases-evaluate":
        from .evaluate import evaluate_cases
        by_scenario, by_split, answers = evaluate_cases(load_lines(args.configs))
        print(by_scenario.round(3).to_string(index=False), end="\n\n")
        print(by_split.round(3).to_string(index=False))
        if args.answers:
            answers.to_csv(args.answers, index=False)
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
