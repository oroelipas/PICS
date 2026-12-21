"""Optimize ICD contexts with percentage or per-class budgets."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold

from tfm_cc.supervised_context_selection.evaluators import positive_prediction_batch_size
from tfm_cc.supervised_context_selection.benchmark_data import (
    UnsupportedTaskError,
    load_openml_benchmark,
    prepare_benchmark,
    resolve_tasks,
)
from tfm_cc.supervised_context_selection.campaign import atomic_json, environment_manifest
from tfm_cc.supervised_context_selection.icd_campaign import (
    ICDCampaignConfig,
    run_icd_campaign_split,
)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    parser.add_argument("--suite")
    parser.add_argument("--tasks", nargs="+", type=int)
    parser.add_argument("--dataset", choices=("iris", "wine", "breast_cancer"))
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--repeats", nargs="+", type=int, default=[0])
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--budget-denominator", choices=("outer_train", "inner_train"), default="outer_train")
    parser.add_argument("--percentages", nargs="+", type=float, default=[1, 2, 4, 8, 16])
    parser.add_argument("--class-multipliers", nargs="+", type=int, default=[])
    parser.add_argument(
        "--gradient-backend", choices=("tabpfn", "tabdpt", "tabfm"), default="tabdpt"
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--validation-batch-size", type=int, default=4096,
                        help="Validation inference batch, independent of gradient training batch.")
    parser.add_argument("--learning-rate", type=float, default=1.0e-2)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--validation-kv-cache", action=argparse.BooleanOptionalAction, default=True,
                        help="Build one detached TabPFNv3 context KV cache per validation pass.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-weight-path")
    parser.add_argument(
        "--evaluators",
        nargs="+",
        choices=("tabpfn", "tabfm", "tabdpt"),
        default=["tabdpt"],
    )
    parser.add_argument("--evaluation-n-ensembles", type=int, default=8)
    parser.add_argument("--evaluation-batch-size", type=int, default=4096)
    parser.add_argument("--tabpfn-n-estimators", type=int, default=8)
    parser.add_argument("--gradient-tabpfn-n-estimators", type=int, default=1)
    parser.add_argument("--tabpfn-exact-estimators", action="store_true",
                        help="Disable automatic estimator scaling for gradient and test models.")
    parser.add_argument("--tabfm-prediction-batch-size", type=positive_prediction_batch_size,
                        help="Maximum test rows per TabFM prediction call; default is unbatched.")
    parser.add_argument("--tabfm-n-estimators", type=int, default=8)
    parser.add_argument("--no-initial-control", action="store_true")
    parser.add_argument("--no-full-control", action="store_true")
    parser.add_argument("--output", default="artifacts/experiments/icd_context_optimization/data")
    parser.add_argument("--resume", action="store_true")
    return parser


def _parse_args(argv=None):
    parser = _parser()
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        from omegaconf import OmegaConf

        defaults = OmegaConf.to_container(OmegaConf.load(preliminary.config), resolve=True)
        unknown = set(defaults) - {action.dest for action in parser._actions}
        if unknown:
            parser.error(f"Unknown configuration fields: {sorted(unknown)}")
        parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    if bool(args.dataset) == bool(args.suite or args.tasks):
        parser.error("Choose an offline dataset OR OpenML suite/tasks.")
    if any(value < 0 for value in args.folds + args.repeats + [args.sample]):
        parser.error("Split coordinates cannot be negative.")
    if not 0 < args.validation_size < 1:
        parser.error("validation-size must lie in (0, 1).")
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0 or args.validation_batch_size < 1 or args.evaluation_batch_size < 1:
        parser.error("epochs, all batch sizes and learning-rate must be positive.")
    if args.gradient_tabpfn_n_estimators < 1 or args.tabpfn_n_estimators < 1:
        parser.error("TabPFN estimator counts must be positive.")
    if args.patience is not None and args.patience < 1:
        parser.error("patience must be positive.")
    if args.class_multipliers:
        args.percentages = []
    return args


def _prepared_data(args, task_id, repeat, fold, seed):
    if not args.dataset:
        return load_openml_benchmark(
            task_id,
            repeat=repeat,
            fold=fold,
            sample=args.sample,
            seed=seed,
            validation_size=args.validation_size,
        )
    loaders = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}
    X, y = loaders[args.dataset](return_X_y=True)
    pool, test = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))[fold]
    return prepare_benchmark(
        X,
        y,
        pool,
        test,
        seed=seed,
        validation_size=args.validation_size,
        metadata={
            "dataset_name": args.dataset,
            "repeat": repeat,
            "fold": fold,
            "sample": 0,
            "split_source": "sklearn five-fold seed=0",
        },
    )


def _configuration(args, seed):
    common_tabdpt = {
        "device": args.device,
        "n_ensembles": args.evaluation_n_ensembles,
        "batch_size": args.evaluation_batch_size,
        "context_size": None,
        "context_reduction": "subsample",
        "use_flash": False,
        "compile": False,
        "random_state": seed,
    }
    config = ICDCampaignConfig(
        percentages=tuple(args.percentages),
        budget_denominator=args.budget_denominator,
        class_multipliers=tuple(args.class_multipliers),
        seed=seed,
        gradient_backend=args.gradient_backend,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_batch_size=args.validation_batch_size,
        learning_rate=args.learning_rate,
        patience=args.patience,
        gradient_model={
            "device": args.device,
            "model_weight_path": args.model_weight_path,
            "random_state": seed,
        },
        evaluators=tuple(args.evaluators),
        evaluation_models={
            "tabpfn": {
                "device": args.device,
                "n_estimators": args.tabpfn_n_estimators,
                "model_version": "3",
                "prediction_batch_size": args.evaluation_batch_size,
            },
            "tabfm": {
                "device": args.device,
                "n_estimators": args.tabfm_n_estimators,
                "random_state": seed,
                "backend": "pytorch",
                "prediction_batch_size": args.evaluation_batch_size,
            },
            "tabdpt": common_tabdpt,
        },
        evaluate_initial=not args.no_initial_control,
        evaluate_full=not args.no_full_control,
    )

    if args.gradient_backend == "tabpfn":
        config.gradient_model["validation_kv_cache"] = args.validation_kv_cache
        config.gradient_model["n_estimators"] = args.gradient_tabpfn_n_estimators
        config.gradient_model["auto_scale_n_estimators"] = not args.tabpfn_exact_estimators
    if args.tabpfn_exact_estimators:
        config.evaluation_models["tabpfn"]["auto_scale_n_estimators"] = False
    if args.tabfm_prediction_batch_size is not None:
        config.evaluation_models["tabfm"]["prediction_batch_size"] = args.tabfm_prediction_batch_size
    return config


def _write_csv(path, records):
    if not records:
        return
    fields = sorted({key for record in records for key in record})
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    temporary.replace(path)


def main(argv=None):
    args = _parse_args(argv)
    environment = environment_manifest()
    tasks = [None] if args.dataset else resolve_tasks(args.suite, args.tasks)
    identity = {
        **{key: value for key, value in vars(args).items() if key not in {"resume", "output", "config", "tabfm_prediction_batch_size"}},
        "resolved_tasks": tasks,
        "protocol_version": 1,
    }
    campaign_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output = Path(args.output) / campaign_id
    output.mkdir(parents=True, exist_ok=True)
    campaign_path = output / "campaign.json"
    if campaign_path.exists() and json.loads(campaign_path.read_text()) != identity:
        raise ValueError(f"campaign identity collision at {output}")
    if not campaign_path.exists():
        atomic_json(campaign_path, identity)
    print(f"Campaign artifacts: {output.resolve()}", flush=True)

    completed, failures, skipped = [], [], []
    for task_id in tasks:
        for repeat in args.repeats:
            for fold in args.folds:
                for seed in args.seeds:
                    coordinate = {"task_id": task_id, "repeat": repeat, "fold": fold, "seed": seed}
                    try:
                        data = _prepared_data(args, task_id, repeat, fold, seed)
                        result = run_icd_campaign_split(
                            data,
                            _configuration(args, seed),
                            output / "runs",
                            resume=args.resume,
                            environment=environment,
                        )
                        completed.append(result)
                        print(f"Completed {coordinate}: {result['run_id']}", flush=True)
                    except UnsupportedTaskError as error:
                        skipped.append({**coordinate, "reason": str(error)})
                    except Exception as error:
                        failures.append({**coordinate, "type": type(error).__name__, "message": str(error)})
                        print(f"FAILED {coordinate}: {type(error).__name__}: {error}", flush=True)

    optimization, evaluations = [], []
    for result in completed:
        common = {
            "run_id": result["run_id"],
            "dataset": result["dataset"]["dataset_name"],
            "task_id": result["dataset"].get("task_id"),
            "fold": result["dataset"]["fold"],
            "repeat": result["dataset"]["repeat"],
            "seed": result["config"]["seed"],
        }
        optimization.extend({**common, **row} for row in result["optimization_rows"])
        evaluations.extend({**common, **row} for row in result["evaluation_rows"])
    _write_csv(output / "optimization_results.csv", optimization)
    _write_csv(output / "evaluation_results.csv", evaluations)
    atomic_json(output / "summary.json", {
        "completed": [result["run_id"] for result in completed],
        "failed": failures,
        "skipped": skipped,
    })
    if failures or not completed:
        raise SystemExit(1)
    return completed


if __name__ == "__main__":
    main()
