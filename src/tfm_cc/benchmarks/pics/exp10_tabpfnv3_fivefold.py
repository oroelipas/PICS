"""Five-fold out-of-fold TabPFNv3 targets and full-train SFLSDE optimization."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold

from tfm_cc.data.benchmark import prepare_benchmark, resolve_tasks, UnsupportedTaskError
from tfm_cc.supervised_context_selection.campaign import atomic_json, environment_manifest, file_sha256
from tfm_cc.models.evaluators import TabPFNEvaluator
from tfm_cc.models import stage_timing
from tfm_cc.supervised_context_selection.resource_monitor import ResourceMonitor
from tfm_cc.supervised_context_selection.synthetic_campaign import run_synthetic_campaign_split, _atomic_npz
from tfm_cc.pics.teacher import (
    TABPFN_TEACHER_ESTIMATORS, five_fold_targets, validate_tabpfn_teacher_estimators,
)
from tfm_cc.benchmarks import sflsde_cli as exp8


def _parse_args(argv=None):
    parser = exp8._parser()
    parser.description = __doc__
    # Remove options that have no meaning in this independent protocol.
    removed = {"validation_size", "validation_seed", "preprocessing_fit", "budget_denominator",
               "search_objective", "search_metric",
               "initialization", "initial_context_from", "budgets"}
    for action in list(parser._actions):
        if action.dest in removed:
            parser._remove_action(action)
            for group in parser._action_groups:
                if action in group._group_actions:
                    group._group_actions.remove(action)
            for option in action.option_strings:
                parser._option_string_actions.pop(option, None)
    parser.add_argument("--teacher-folds", type=int, default=5)
    parser.set_defaults(validation_size=0.0, validation_seed=42, preprocessing_fit="outer_train",
                        budget_denominator="outer_train", search_objective="kd_kl",
                        search_backend="tabpfn", teacher_backend="tabpfn", search_metric="kl",
                        initialization="balanced", initial_context_from=None, budgets=[],
                        percentages=[1, 2], population_size=20, max_iterations=150,
                        search_tabpfn_version="3", search_tabpfn_n_estimators=2,
                        teacher_tabpfn_version="3", teacher_tabpfn_n_estimators=TABPFN_TEACHER_ESTIMATORS,
                        tabpfn_version="3", tabpfn_n_estimators=8, lambda_ce=0.1,
                        wandb_mode="disabled", output="artifacts/experiments/pics/data")
    parser.set_defaults(tabpfn_cache_validation=False, tabpfn_reuse_model=True, evaluators=["tabpfn"], teacher_n_ensembles=1, evaluation_n_ensembles=1, search_batch_size=4096, teacher_batch_size=4096, evaluation_batch_size=4096)
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        from omegaconf import OmegaConf
        values = OmegaConf.to_container(OmegaConf.load(preliminary.config), resolve=True)
        allowed = {action.dest for action in parser._actions}
        if set(values) - allowed:
            parser.error(f"Unsupported exp10 configuration fields: {sorted(set(values) - allowed)}")
        parser.set_defaults(**values)
    args = parser.parse_args(argv)
    if args.teacher_folds != 5 or args.teacher_backend != "tabpfn" or args.search_backend != "tabpfn":
        parser.error("This protocol requires five folds and TabPFNv3 teacher/student.")
    try:
        validate_tabpfn_teacher_estimators(args.teacher_tabpfn_n_estimators)
    except ValueError as error:
        parser.error(str(error))
    if args.wandb_mode != "disabled":
        parser.error("Exp10 currently records local artifacts; use --wandb-mode disabled.")
    if (not args.percentages or any(not 0 < x <= 100 for x in args.percentages)
            or len(set(args.percentages)) != len(args.percentages)
            or args.population_size < 6 or args.max_iterations < 0
            or not np.isfinite(args.lambda_ce) or args.lambda_ce < 0
            or not args.seeds or not args.folds or not args.repeats
            or any(x < 0 for x in args.folds + args.repeats)
            or args.sample < 0
            or min(args.search_tabpfn_n_estimators, args.teacher_tabpfn_n_estimators,
                   args.search_batch_size, args.evaluation_batch_size) < 1):
        parser.error("Invalid budgets, search settings or estimator/batch counts.")
    if not args.dataset and not (args.suite or args.tasks):
        parser.error("Provide --suite, --tasks or --dataset.")
    return args


def _load_data(args, task_id, repeat, fold, seed):
    if args.dataset:
        loaders = {"iris": load_iris, "wine": load_wine, "breast_cancer": load_breast_cancer}
        X, y = loaders[args.dataset](return_X_y=True)
        X = pd.DataFrame(X)
        train, test = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))[fold]
        if repeat != 0 or args.sample != 0:
            raise ValueError("Offline datasets support repeat/sample zero only.")
        categorical = []
        metadata = dict(dataset_name=args.dataset, repeat=repeat, fold=fold, sample=0,
                        split_source="sklearn five-fold seed=0")
    else:
        import openml
        task = openml.tasks.get_task(int(task_id))
        if int(getattr(task.task_type_id, "value", task.task_type_id)) != 1:
            raise UnsupportedTaskError("Exp10 requires classification.")
        dataset = task.get_dataset()
        X, y, indicators, _ = dataset.get_data(dataset_format="dataframe", target=task.target_name)
        train, test = task.get_train_test_split_indices(repeat=repeat, fold=fold, sample=args.sample)
        categorical = np.flatnonzero(indicators).tolist()
        metadata = dict(task_id=int(task_id), dataset_id=int(dataset.dataset_id),
                        dataset_name=dataset.name, dataset_version=dataset.version,
                        repeat=repeat, fold=fold, sample=args.sample, split_source="OpenML official task")
    # Preserve original values, missingness, column types and categories for TabPFN.
    raw = pd.DataFrame(X).iloc[train].copy()
    data = prepare_benchmark(X, y, train, test, seed=seed, validation_size=0,
                             preprocessing=args.preprocessing, preprocessing_fit="outer_train",
                             categorical_indices=categorical, metadata=metadata)
    data.metadata.pop("n_inner_train", None)
    data.metadata["n_train"] = len(train)
    data.metadata.update(experiment="exp10", teacher_protocol="stratified five-fold out-of-fold raw TabPFNv3",
                         optimization_pool="full_train", student_self_inclusion=True,
                         full_train_search_protocol="exp10 stratified five-fold OOF TabPFNv3; full-train SFLSDE")
    return data, raw



def main(argv=None):
    args = _parse_args(argv)
    os.environ.setdefault("LUCOS_STAGE_TIMING", "1")
    tasks = [None] if args.dataset else resolve_tasks(args.suite, args.tasks)
    environment = environment_manifest()
    identity = dict(experiment="exp10_tabpfnv3_fivefold", protocol_version=1,
                    configuration={k: v for k, v in vars(args).items() if k not in {"resume", "output", "config"}},
                    resolved_tasks=tasks)
    output = Path(args.output) / hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "campaign.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("Campaign identity collision.")
    atomic_json(manifest, identity)
    atomic_json(output / "invocation.json", dict(arguments=vars(args), environment=environment))
    completed, failed, skipped = [], [], []
    for task_id in tasks:
        for repeat in args.repeats:
            for fold in args.folds:
                for seed in args.seeds:
                    coordinate = dict(task_id=task_id, repeat=repeat, fold=fold, seed=seed)
                    coordinate_id = hashlib.sha256(json.dumps(coordinate, sort_keys=True).encode()).hexdigest()[:16]
                    monitor = ResourceMonitor(output / "resources" / coordinate_id, coordinate,
                                              interval_seconds=args.resource_sample_interval).start()
                    outcome, observed_error = "failed", None
                    try:
                        monitor.set_phase("data_preparation")
                        data, raw = _load_data(args, task_id, repeat, fold, seed)
                        if len(np.unique(data.y[data.train_indices])) > args.max_classes:
                            raise UnsupportedTaskError("Class count exceeds cohort limit.")
                        config = exp8._configuration(args, seed)
                        for settings in [config.teacher_model, config.search_model, config.evaluation_models["tabpfn"]]:
                            settings.update(fit_mode="fit_with_cache", auto_scale_n_estimators=False,
                                            cache_validation=False, reuse_model=True, first_batch_policy=True)
                        config.teacher_model["prediction_batch_size"] = args.teacher_batch_size
                        model = dict(config.teacher_model)
                        monitor.set_phase("teacher_five_fold_oof")
                        targets, evidence = five_fold_targets(raw, data.y[data.train_indices], data.train_indices,
                                                                  model, output / "teacher", seed=seed,
                                                                  resume=args.resume, environment=environment,
                                                                  categorical_indices=data.metadata["categorical_indices"], preprocessing=args.preprocessing)
                        teacher_timing = evidence.pop("timing")
                        data.metadata["teacher_evidence"] = evidence
                        result = run_synthetic_campaign_split(data, config, output / "runs", resume=args.resume,
                                                             environment=environment, full_train_teacher_probabilities=targets,
                                                             resource_monitor=monitor,
                                                             full_train_teacher_timing=teacher_timing)
                        completed.append(result)
                        outcome = "complete"
                        print(f"Completed {coordinate}: {result['run_id']}", flush=True)
                    except UnsupportedTaskError as error:
                        outcome, observed_error = "skipped", error
                        skipped.append(dict(coordinate, reason=str(error)))
                    except Exception as error:
                        observed_error = error
                        failed.append(dict(coordinate, type=type(error).__name__, message=str(error)))
                        print(f"FAILED {coordinate}: {type(error).__name__}: {error}", flush=True)
                    finally:
                        monitor.finish(status=outcome, error=observed_error)
    for filename, key in (("search_results.csv", "search_rows"), ("evaluation_results.csv", "evaluation_rows"),
                          ("train_results.csv", "training_rows")):
        exp8._write_csv(output / filename, [dict(run_id=r["run_id"], dataset=r["dataset"]["dataset_name"], **row)
                                          for r in completed for row in r[key]])
    exp8._write_csv(output / "teacher_results.csv",
                    [dict(run_id=r["run_id"], dataset=r["dataset"]["dataset_name"],
                          task_id=r["dataset"].get("task_id"), repeat=r["dataset"]["repeat"],
                          fold=r["dataset"]["fold"], seed=r["config"]["seed"],
                          **r["teacher_timing"]) for r in completed])
    atomic_json(output / "summary.json", dict(completed=[r["run_id"] for r in completed], failed=failed, skipped=skipped))
    if failed or not completed:
        raise SystemExit(1)
    return completed


if __name__ == "__main__":
    main()
