import argparse
import json
from . import __version__
from pathlib import Path
from .data import load_jsonl
from .experiment import SUPPORTED_MODELS, run_experiment
from .registry import ExperimentRegistry
from .suite import run_suite
from .tuning import tune_and_evaluate
from .artifacts import save_artifact,predict_texts
from .features import TfidfVectorizer
from .models import build_model

def build_parser():
    parser=argparse.ArgumentParser(prog="model-lab",description="Run reproducible local model research experiments.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub=parser.add_subparsers(dest="command",required=True)
    for command in ("run","suite"):
        p=sub.add_parser(command,help="Run one split" if command=="run" else "Run repeated seeded experiments")
        p.add_argument("dataset",type=Path)
        p.add_argument("--text-field",default="text")
        p.add_argument("--label-field",default="label")
        p.add_argument("--models",nargs="+",choices=SUPPORTED_MODELS,default=list(SUPPORTED_MODELS))
        p.add_argument("--test-fraction",type=float,default=0.25)
        p.add_argument("--output",type=Path,default=Path("model-lab-report.json"))
        p.add_argument("--registry",type=Path,default=Path("~/.model-lab/experiments.sqlite3"))
        if command=="run":
            p.add_argument("--seed",type=int,default=17)
        else:
            p.add_argument("--seeds",nargs="+",type=int,default=[11,17,23,31,47])
            p.add_argument("--bootstrap-samples",type=int,default=4000)
    train=sub.add_parser("train",help="Fit one model on all supplied training data and save a portable artifact")
    train.add_argument("dataset",type=Path)
    train.add_argument("--model",choices=SUPPORTED_MODELS,default="mlp_classifier")
    train.add_argument("--text-field",default="text")
    train.add_argument("--label-field",default="label")
    train.add_argument("--seed",type=int,default=17)
    train.add_argument("--artifact",type=Path,default=Path("model-lab-model.json"))
    predict=sub.add_parser("predict",help="Run local inference from a saved MODEL-LAB artifact")
    predict.add_argument("artifact",type=Path)
    predict.add_argument("input",type=Path,help="UTF-8 text file, one example per line")
    predict.add_argument("--output",type=Path,default=Path("predictions.json"))
    tune=sub.add_parser("tune",help="Select parameters on validation data and evaluate once on a held-out test set")
    tune.add_argument("dataset",type=Path)
    tune.add_argument("--model",choices=("logistic_regression","mlp_classifier"),default="logistic_regression")
    tune.add_argument("--text-field",default="text")
    tune.add_argument("--label-field",default="label")
    tune.add_argument("--seed",type=int,default=17)
    tune.add_argument("--test-fraction",type=float,default=0.25)
    tune.add_argument("--validation-fraction",type=float,default=0.25)
    tune.add_argument("--output",type=Path,default=Path("model-lab-tuning.json"))
    tune.add_argument("--registry",type=Path,default=Path("~/.model-lab/experiments.sqlite3"))
    history=sub.add_parser("history",help="List locally registered experiments")
    history.add_argument("--registry",type=Path,default=Path("~/.model-lab/experiments.sqlite3"))
    history.add_argument("--limit",type=int,default=20)
    history.add_argument("--dataset-sha256",default=None)
    show=sub.add_parser("show",help="Show one registered experiment by run ID")
    show.add_argument("run_id")
    show.add_argument("--registry",type=Path,default=Path("~/.model-lab/experiments.sqlite3"))
    return parser

def main(argv=None):
    args=build_parser().parse_args(argv)
    try:
        registry=ExperimentRegistry(args.registry) if args.command in ("run","suite","tune","history","show") else None
        if args.command=="train":
            rows=load_jsonl(args.dataset,args.text_field,args.label_field)
            vectorizer=TfidfVectorizer().fit(r["text"] for r in rows)
            model=build_model(args.model,seed=args.seed).fit(vectorizer.transform(r["text"] for r in rows),[r["label"] for r in rows])
            save_artifact(args.artifact,args.model,vectorizer,model)
            print(f"Trained {args.model} on {len(rows)} rows; artifact: {args.artifact}")
            return 0
        if args.command=="predict":
            texts=[line.strip() for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not texts: raise ValueError("Prediction input contains no non-empty lines")
            predictions=predict_texts(args.artifact,texts)
            args.output.parent.mkdir(parents=True,exist_ok=True)
            args.output.write_text(json.dumps(predictions,indent=2,sort_keys=True)+"\n",encoding="utf-8")
            print(f"Predicted {len(predictions)} rows; output: {args.output}")
            return 0
        if args.command=="history":
            print(json.dumps(registry.list(args.limit,args.dataset_sha256),indent=2))
            return 0
        if args.command=="show":
            report=registry.get(args.run_id)
            if report is None:
                print("error: run ID not found")
                return 2
            print(json.dumps(report,indent=2,sort_keys=True))
            return 0
        rows=load_jsonl(args.dataset,args.text_field,args.label_field)
        if args.command=="tune":
            report=tune_and_evaluate(rows,model_name=args.model,seed=args.seed,test_fraction=args.test_fraction,validation_fraction=args.validation_fraction)
            run_id=registry.save(report)
            report["registry_run_id"]=run_id
            print(f"Selected parameters: {report['selected_parameters']}")
        elif args.command=="run":
            report=run_experiment(rows,tuple(args.models),args.seed,args.test_fraction)
            run_id=registry.save(report)
            report["registry_run_id"]=run_id
            print(f"Seed: {args.seed}")
        else:
            report=run_suite(rows,tuple(args.models),tuple(args.seeds),args.test_fraction,args.bootstrap_samples)
            run_id=registry.save(report)
            report["registry_run_id"]=run_id
            print(f"Seeds: {', '.join(map(str,args.seeds))}")
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
        if args.command=="tune":
            metrics=report["final_test"]["metrics"]
            print(f"Final held-out accuracy={metrics['accuracy']:.3f} macro-F1={metrics['macro_f1']:.3f}")
        elif args.command=="run":
            print(f"Dataset SHA-256: {report['experiment']['dataset_sha256']}")
            for name,m in report["results"].items():
                print(f"{name}: accuracy={m['accuracy']:.3f} macro_f1={m['macro_f1']:.3f} ECE={m['ece']:.3f}")
        else:
            print(f"Dataset SHA-256: {report['dataset_sha256']}")
            for name,metrics in report["aggregate"].items():
                print(f"{name}: accuracy={metrics['accuracy']['mean']:.3f} ± {metrics['accuracy']['std']:.3f}; macro-F1={metrics['macro_f1']['mean']:.3f}; ECE={metrics['ece']['mean']:.3f}")
        print(f"Registry run ID: {run_id}")
        print(f"Report: {args.output}")
        return 0
    except (OSError,ValueError) as exc:
        print(f"error: {exc}")
        return 2

if __name__=="__main__":
    raise SystemExit(main())
