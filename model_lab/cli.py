import argparse
import json
from pathlib import Path
from .data import load_jsonl
from .experiment import SUPPORTED_MODELS, run_experiment

def build_parser():
    parser = argparse.ArgumentParser(prog="model-lab", description="Run reproducible local model experiments.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run models against a JSONL text-classification dataset")
    run.add_argument("dataset", type=Path)
    run.add_argument("--text-field", default="text")
    run.add_argument("--label-field", default="label")
    run.add_argument("--models", nargs="+", choices=SUPPORTED_MODELS, default=list(SUPPORTED_MODELS))
    run.add_argument("--seed", type=int, default=17)
    run.add_argument("--test-fraction", type=float, default=0.25)
    run.add_argument("--output", type=Path, default=Path("model-lab-report.json"))
    run.add_argument("--fail-under", type=float, default=None)
    run.add_argument("--demo", action="store_true", help="Use the bundled demonstration dataset")
    return parser

def main(argv=None):
    args = build_parser().parse_args(argv)
    dataset = Path(__file__).resolve().parent.parent / "data" / "demo.jsonl" if args.demo else args.dataset
    try:
        rows = load_jsonl(dataset, args.text_field, args.label_field)
        report = run_experiment(rows, tuple(args.models), args.seed, args.test_fraction)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    print(f"Dataset SHA-256: {report['experiment']['dataset_sha256']}")
    print(f"Train/test: {report['experiment']['train_rows']}/{report['experiment']['test_rows']}")
    for name, metrics in report["results"].items():
        print(f"{name}: accuracy={metrics['accuracy']:.3f} macro_f1={metrics['macro_f1']:.3f} log_loss={metrics['log_loss']:.3f}")
    print(f"Report: {args.output}")
    if args.fail_under is not None and max(m["accuracy"] for m in report["results"].values()) < args.fail_under:
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
