"""Shared SFLSDE argument definitions, model settings and tabular output."""

import argparse
import csv

from tfm_cc.models.evaluators import positive_prediction_batch_size
from tfm_cc.supervised_context_selection.synthetic_campaign import SyntheticCampaignConfig


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML configuration under config/ or an explicit path")
    parser.add_argument("--suite", help="openml-cc18, tabarena, or an OpenML suite ID")
    parser.add_argument("--tasks", nargs="+", type=int, help="OpenML task IDs")
    parser.add_argument(
        "--dataset",
        choices=("iris", "wine", "breast_cancer"),
        help="Offline smoke-test dataset",
    )
    parser.add_argument("--folds", nargs="+", type=int, default=[0])
    parser.add_argument("--repeats", nargs="+", type=int, default=[0])
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--max-classes", type=int, default=10,
                        help="Maximum class count in the legacy TabArena cohort.")
    parser.add_argument("--validation-seed", type=int, default=42,
                        help="Seed for the inner train/validation split.")
    parser.add_argument("--preprocessing", choices=("legacy", "modern"), default="legacy",
                        help="Transformation style; fitted on inner train by default.")
    parser.add_argument("--preprocessing-fit", choices=("inner_train", "outer_train"),
                        default="inner_train", help="outer_train is historical compatibility only.")
    parser.add_argument("--budget-denominator", choices=("outer_train", "inner_train"),
                        default="outer_train")
    parser.add_argument(
        "--percentages",
        nargs="*",
        type=float,
        default=None,
        help="Context budgets as percentages of --budget-denominator (outer train by default). If neither "
             "--percentages nor --budgets is given, the default 1/2/4/8/16 is used.",
    )
    parser.add_argument(
        "--budgets",
        nargs="*",
        type=int,
        default=None,
        help="Context budgets as multiples of the class count (iC), e.g. 1 2 4 8. "
             "May be combined with --percentages.",
    )
    parser.add_argument("--population-size", type=int, default=20)
    parser.add_argument("--max-iterations", type=int, default=150)
    parser.add_argument("--initialization", choices=("balanced", "proportional"),
                        default="balanced")
    parser.add_argument("--infeasible-budget", choices=("skip", "clip"), default="skip",
                        help="Legacy runner skips iC budgets larger than the inner train.")
    parser.add_argument("--sflsde-rng", choices=("legacy", "modern"), default="legacy",
                        help="Legacy initializes SFLSDE scale factors from U(0,1).")
    parser.add_argument("--lambda-ce", type=float, default=0.1,
                        help="Class-balanced CE weight added to teacher/student KL.")
    parser.add_argument(
        "--search-metric",
        choices=("kl", "logloss", "balanced_logloss"),
        default=None,
        help="Defaults to kl for KD (plus --lambda-ce CE) and logloss for label search.",
    )
    parser.add_argument(
        "--search-backend",
        choices=("tabdpt", "tabpfn-v2.5", "tabpfn-v3", "tabpfn"),
        default="tabpfn-v3",
        help="SFLSDE search model; tabpfn is a legacy alias whose version is "
             "selected by --search-tabpfn-version (default: 3)",
    )
    parser.add_argument(
        "--search-objective",
        choices=("labels", "kd_kl"),
        default="kd_kl",
        help="Use validation labels directly or distil a configurable full-train teacher with KL",
    )
    parser.add_argument(
        "--teacher-backend",
        choices=("tabdpt", "tabpfn"),
        default="tabpfn",
        help="Full-inner-train model that provides soft KD targets",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--search-n-ensembles", type=int, default=1)
    parser.add_argument("--search-batch-size", type=int, default=4096,
                        help="Validation query batch for TabPFN and TabDPT; all validation rows are scored.")
    parser.add_argument("--search-tabpfn-version", choices=("2.5", "3"), default=None,
                        help="Legacy TabPFN search version selector; defaults to 3. "
                             "Do not combine with a conflicting versioned --search-backend.")
    parser.add_argument(
        "--tabpfn-reuse-model", action=argparse.BooleanOptionalAction, default=True,
        help="Reuse pretrained weights (tabpfn 8.0.7); --no-tabpfn-reuse-model restores stock fits.",
    )
    parser.add_argument(
        "--tabpfn-cache-validation", action=argparse.BooleanOptionalAction, default=True,
        help="Cache validation cleaning (tabpfn 8.0.7), keyed by input and fitted encoder.",
    )
    parser.add_argument("--search-tabpfn-n-estimators", type=int, default=2)
    parser.add_argument("--teacher-tabpfn-version", choices=("2.5", "3"), default="3")
    parser.add_argument("--teacher-tabpfn-n-estimators", type=int, default=8)
    parser.add_argument("--teacher-n-ensembles", type=int, default=8)
    parser.add_argument("--teacher-batch-size", type=int, default=4096)
    parser.add_argument("--evaluation-n-ensembles", type=int, default=8)
    parser.add_argument("--evaluation-batch-size", type=int, default=4096,
                        help="Final test query batch for TabPFN and TabDPT; all test rows are scored.")
    parser.add_argument("--context-size", type=int, default=None)
    parser.add_argument(
        "--context-reduction",
        choices=("subsample", "subsample-balanced", "retrieval"),
        default="subsample",
    )
    parser.add_argument("--model-weight-path")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--use-flash", action="store_true")
    parser.add_argument(
        "--evaluators",
        nargs="+",
        choices=("tabpfn", "tabfm", "tabdpt"),
        default=["tabpfn"],
    )
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--tabpfn-version", choices=("2.5", "3"), default="3")
    parser.add_argument("--tabpfn-n-estimators", type=_tabpfn_estimator_count, default="auto",
                        help="Final TabPFN ensemble: auto (default) or a positive fixed count.")
    parser.add_argument("--tabfm-prediction-batch-size", type=positive_prediction_batch_size,
                        help="Maximum test rows per TabFM prediction call; default is unbatched.")
    parser.add_argument("--tabfm-n-estimators", type=int, default=8)
    parser.add_argument("--tabfm-backend", choices=("pytorch", "jax"), default="pytorch")
    parser.add_argument("--no-initial-control", action="store_true")
    parser.add_argument("--no-full-control", action="store_true")
    parser.add_argument("--initial-control", action="store_true",
                        help="Also score the initial context on test.")
    parser.add_argument("--full-control", action="store_true",
                        help="Also score the full training context on test.")
    parser.add_argument("--initial-context-from",
                        help="Completed exp8 source run or campaign directory for each matching split/budget.")
    parser.add_argument("--output", default="artifacts/experiments/synthetic_context_transfer_tabarena/data")
    parser.add_argument("--resource-sample-interval", type=float, default=2.0,
                        help="Seconds between CPU, RAM, GPU and VRAM samples per dataset.")
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"),
                        default="online", help="W&B dashboard; offline never uploads; disabled skips W&B.")
    parser.add_argument("--wandb-project", default="exp8-resource-monitoring")
    parser.add_argument("--resume", action="store_true")
    return parser


def _tabpfn_estimator_count(value):
    """Accept TabPFN's automatic ensemble or a positive fixed count."""
    if value == "auto":
        return value
    try:
        count = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("Use 'auto' or a positive integer.") from exc
    if count < 1:
        raise argparse.ArgumentTypeError("Use 'auto' or a positive integer.")
    return count


def _configuration(args, seed):
    common_tabdpt = {
        "device": args.device,
        "context_size": args.context_size,
        "context_reduction": args.context_reduction,
        "model_weight_path": args.model_weight_path,
        "compile": args.compile,
        "use_flash": args.use_flash,
        "random_state": seed,
    }
    evaluation_models = {
        "tabpfn": {
            "device": args.device,
            "n_estimators": args.tabpfn_n_estimators,
            "model_version": args.tabpfn_version,
            "reuse_model": args.tabpfn_reuse_model,
            "cache_validation": args.tabpfn_cache_validation,
            "prediction_batch_size": args.evaluation_batch_size,
        },
        "tabfm": {
            "device": args.device,
            "n_estimators": args.tabfm_n_estimators,
            "random_state": seed,
            "backend": args.tabfm_backend,
        },
        "tabdpt": {
            **common_tabdpt,
            "n_ensembles": args.evaluation_n_ensembles,
            "batch_size": args.evaluation_batch_size,
        },
    }
    if args.tabfm_prediction_batch_size is not None:
        evaluation_models["tabfm"]["prediction_batch_size"] = args.tabfm_prediction_batch_size
    if args.search_backend == "tabdpt":
        search_model = {
            **common_tabdpt,
            "n_ensembles": args.search_n_ensembles,
            "batch_size": args.search_batch_size,
        }
    else:
        search_model = {
            "device": args.device,
            "n_estimators": args.search_tabpfn_n_estimators,
            "model_version": args.search_tabpfn_version,
            "reuse_model": args.tabpfn_reuse_model,
            "cache_validation": args.tabpfn_cache_validation,
            "prediction_batch_size": args.search_batch_size,
        }
    teacher_model = (
        {
            **common_tabdpt,
            "n_ensembles": args.teacher_n_ensembles,
            "batch_size": args.teacher_batch_size,
        }
        if args.teacher_backend == "tabdpt"
        else {
            "device": args.device,
            "n_estimators": args.teacher_tabpfn_n_estimators,
            "model_version": args.teacher_tabpfn_version,
            "reuse_model": args.tabpfn_reuse_model,
            "cache_validation": args.tabpfn_cache_validation,
        }
    )
    return SyntheticCampaignConfig(
        percentages=tuple(args.percentages),
        budget_denominator=args.budget_denominator,
        budgets=tuple(args.budgets),
        seed=seed,
        population_size=args.population_size,
        max_iterations=args.max_iterations,
        search_metric=args.search_metric,
        initialization=args.initialization,
        infeasible_budget=args.infeasible_budget,
        sflsde_rng=args.sflsde_rng,
        lambda_ce=args.lambda_ce,
        search_backend=args.search_backend,
        search_objective=args.search_objective,
        teacher_backend=args.teacher_backend,
        search_model=search_model,
        teacher_model=teacher_model,
        evaluators=() if args.search_only else tuple(args.evaluators),
        evaluation_models=evaluation_models,
        evaluate_initial=args.initial_control and not args.no_initial_control,
        evaluate_full=args.full_control and not args.no_full_control,
    )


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
