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
        from .evaluate import evaluate
        for table in evaluate(load_lines(args.configs)[args.line], args.seeds):
            print(table.round(4).to_string(index=False), end="\n\n")
    else:
        import uvicorn

        from .api import create_app
        uvicorn.run(create_app(args.configs, args.data), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
