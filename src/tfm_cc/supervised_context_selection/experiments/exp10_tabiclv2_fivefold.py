"""Five-fold out-of-fold TabICLv2 targets and full-train SFLSDE optimization."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer, load_iris, load_wine
from sklearn.model_selection import StratifiedKFold

from tfm_cc.supervised_context_selection.benchmark_data import prepare_benchmark, resolve_tasks, UnsupportedTaskError
from tfm_cc.supervised_context_selection.campaign import atomic_json, environment_manifest, file_sha256
from tfm_cc.supervised_context_selection.evaluators import TabPFNEvaluator
from tfm_cc.supervised_context_selection.resource_monitor import ResourceMonitor
from tfm_cc.supervised_context_selection.synthetic_campaign import run_synthetic_campaign_split, _atomic_npz
from tfm_cc.benchmarks import sflsde_cli as exp8


def _parse_args(argv=None):
    parser = exp8._parser()
    parser.description = __doc__
    for action in parser._actions:
        if action.dest in {"search_backend", "teacher_backend", "evaluators"}:
            action.choices = tuple(action.choices) + ("tabicl",)
    parser.add_argument("--tabicl-checkpoint", required=True)
    parser.add_argument("--tabicl-checkpoint-sha256", required=True)
    parser.add_argument("--teacher-tabicl-n-estimators", type=int, default=8)
    parser.add_argument("--search-tabicl-n-estimators", type=int, default=2)
    parser.add_argument("--tabicl-n-estimators", type=int, default=8)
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
    parser.add_argument("--teacher-source-root", default=None, help="Verify/reuse completed source OOF targets after an execution-only upgrade")
    parser.set_defaults(validation_size=0.0, validation_seed=42, preprocessing_fit="outer_train",
                        budget_denominator="outer_train", search_objective="kd_kl",
                        search_backend="tabicl", teacher_backend="tabicl", search_metric="kl",
                        initialization="balanced", initial_context_from=None, budgets=[],
                        percentages=[1, 2, 4, 8], population_size=20, max_iterations=150,
                        search_tabpfn_version="3", search_tabpfn_n_estimators=2,
                        teacher_tabpfn_version="3", teacher_tabpfn_n_estimators=8,
                        tabpfn_version="3", tabpfn_n_estimators=8, lambda_ce=0.1,
                        wandb_mode="disabled", output="artifacts/experiments/exp10_full_train_optimization/data")
    parser.set_defaults(evaluators=["tabicl"], teacher_n_ensembles=1, evaluation_n_ensembles=1, search_batch_size=4096, teacher_batch_size=4096, evaluation_batch_size=4096)
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        from omegaconf import OmegaConf
        values = OmegaConf.to_container(OmegaConf.load(preliminary.config), resolve=True)
        allowed = {action.dest for action in parser._actions}
        if set(values) - allowed:
            parser.error(f"Unsupported exp10 configuration fields: {sorted(set(values) - allowed)}")
        parser.set_defaults(**values)
    args = parser.parse_args(argv)
    if args.teacher_folds != 5 or args.teacher_backend != "tabicl" or args.search_backend != "tabicl":
        parser.error("This protocol requires five folds and TabICLv2 teacher/student.")
    if args.evaluators != ["tabicl"] or min(args.teacher_tabicl_n_estimators, args.search_tabicl_n_estimators, args.tabicl_n_estimators, args.teacher_batch_size) < 1:
        parser.error("This protocol requires TabICLv2 evaluation and positive model counts/batches.")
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
    data.metadata.update(experiment="exp10", teacher_protocol="stratified five-fold out-of-fold TabICLv2",
                         optimization_pool="full_train", student_self_inclusion=True,
                         full_train_search_protocol="exp10 stratified five-fold OOF TabICLv2; full-train SFLSDE")
    return data, raw


def five_fold_targets(raw, y, indices, model, output, *, seed=0, resume=False,
                      categorical_indices=(), preprocessing="legacy", environment=None,
                      classifier_factory=None):
    """Generate exactly one out-of-fold target per training row, without test access."""
    from tfm_cc.supervised_context_selection.tabicl_evaluator import TabICLClassifierAdapter
    from tfm_cc.supervised_context_selection.campaign import resolve_checkpoint
    started = time.perf_counter()
    raw = pd.DataFrame(raw).reset_index(drop=True)
    y, indices = np.asarray(y), np.asarray(indices)
    classes, counts = np.unique(y, return_counts=True)
    if len(raw) != len(y) or len(indices) != len(y) or len(np.unique(indices)) != len(y):
        raise ValueError("Training rows, labels and unique indices must align.")
    if len(classes) < 2 or counts.min() < 5:
        raise UnsupportedTaskError("Five-fold stratification requires five rows per class.")
    checkpoint = None if classifier_factory else {"path": model["checkpoint_path"], "sha256": model["checkpoint_sha256"]}
    if checkpoint and file_sha256(checkpoint["path"]) != checkpoint["sha256"]:
        raise ValueError("TabICLv2 checkpoint hash mismatch")
    identity = dict(protocol="stratified five-fold TabICLv2 OOF v1", seed=seed,
                    raw_sha256=hashlib.sha256(pd.util.hash_pandas_object(raw, index=True).values.tobytes()).hexdigest(),
                    columns=list(map(str, raw.columns)), dtypes=list(map(str, raw.dtypes)),
                    labels=y.tolist(), train_indices=indices.tolist(), model=model,
                    checkpoint=checkpoint, preprocessing=preprocessing,
                    categorical_indices=list(categorical_indices), environment=environment or {})
    cache=Path(output)/hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    manifest, state=cache/"manifest.json", cache/"state.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError("Teacher cache identity collision.")
        if not resume:
            raise FileExistsError("Teacher cache exists; use --resume.")
    else:
        atomic_json(manifest,identity)
    probabilities=np.zeros((len(y),len(classes)),dtype=float)
    assignments=np.full(len(y),-1,dtype=int)
    completed=0; previous_seconds=0.0
    if state.exists():
        saved=json.loads(state.read_text())
        if file_sha256(cache/saved["file"]) != saved["sha256"]:
            raise ValueError("Corrupt teacher cache.")
        with np.load(cache/saved["file"],allow_pickle=False) as arrays:
            probabilities=arrays["probabilities"]; assignments=arrays["fold_assignments"]
            if not np.array_equal(arrays["train_indices"],indices):
                raise ValueError("Teacher row order mismatch.")
        completed=saved["completed_folds"]; previous_seconds=saved["compute_seconds"]
        if probabilities.shape != (len(y),len(classes)) or assignments.shape != (len(y),) or not 0 <= completed <= 5:
            raise ValueError("Invalid cache dimensions.")
        mask=assignments>=0
        if not np.isfinite(probabilities).all() or (probabilities<0).any() or not np.allclose(probabilities[mask].sum(axis=1),1):
            raise ValueError("Invalid cached probabilities.")
    lock=cache/"teacher.running"
    with lock.open("x"):
        pass
    compute_started=time.perf_counter()
    classifier=None
    try:
        for fold,(train,query) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(raw,y)):
            if fold < completed:
                if not np.all(assignments[query]==fold):
                    raise ValueError("Cached fold assignment mismatch.")
                continue
            # Fit all data-dependent transforms using only the four teacher training folds.
            data=prepare_benchmark(raw,y,train,query,seed=seed,validation_size=0,
                                   categorical_indices=categorical_indices, preprocessing=preprocessing,
                                   preprocessing_fit="outer_train")
            if classifier is None:
                classifier=classifier_factory() if classifier_factory else TabICLClassifierAdapter(**model)
            if hasattr(classifier, 'set_prediction_rows'):
                classifier.set_prediction_rows(len(query))
            classifier.fit(data.X[train],y[train])
            predicted=np.asarray(classifier.predict_proba(data.X[query]),dtype=float)
            fitted=np.asarray(classifier.classes_)
            if not np.array_equal(np.sort(fitted),classes):
                raise ValueError("Teacher lost a class.")
            positions=[int(np.flatnonzero(fitted==c)[0]) for c in classes]
            if predicted.shape != (len(query),len(classes)) or not np.isfinite(predicted).all() or (predicted<0).any() or (predicted.sum(axis=1)<=0).any():
                raise ValueError("Invalid teacher probabilities.")
            probabilities[query]=predicted[:,positions]/predicted.sum(axis=1,keepdims=True)
            assignments[query]=fold
            filename=f"probabilities_{fold%2}.npz"
            _atomic_npz(cache/filename,probabilities=probabilities,train_indices=indices,
                        classes=classes,fold_assignments=assignments)
            atomic_json(state,dict(completed_folds=fold+1,file=filename,sha256=file_sha256(cache/filename),
                                   compute_seconds=previous_seconds+time.perf_counter()-compute_started,
                                   status="complete" if fold==4 else "partial"))
            print(f"Teacher OOF: {fold+1}/5 folds; {len(query)} queries",flush=True)
    finally:
        lock.unlink(missing_ok=True)
    saved=json.loads(state.read_text())
    if (assignments<0).any():
        raise ValueError("Missing out-of-fold targets.")
    timing=dict(teacher_seconds=saved["compute_seconds"],
                teacher_compute_seconds=time.perf_counter()-compute_started,
                teacher_invocation_seconds=time.perf_counter()-started, teacher_reused=completed==5,
                teacher_timed_rows=len(y),teacher_total_rows=len(y),
                teacher_completed_rows_before=len(y) if completed==5 else 0,
                teacher_protocol="stratified_5fold_oof_tabicl")
    return probabilities,dict(directory=str(cache.resolve()),identity=identity,
                             probabilities_file=saved["file"],probabilities_sha256=saved["sha256"],timing=timing)


def _configuration(args, seed):
    from tfm_cc.supervised_context_selection.synthetic_campaign import SyntheticCampaignConfig
    def model(count, batch):
        return dict(device=args.device, random_state=seed, n_estimators=count,
                    checkpoint_path=args.tabicl_checkpoint,
                    checkpoint_sha256=args.tabicl_checkpoint_sha256,
                    prediction_batch_size=batch, preprocessing_jobs=2,
                    prediction_policy='direct_single_fused_multi_v1')
    return SyntheticCampaignConfig(
        percentages=tuple(args.percentages), budget_denominator="outer_train", budgets=(),
        seed=seed, population_size=args.population_size, max_iterations=args.max_iterations,
        search_metric="kl", initialization="balanced", infeasible_budget=args.infeasible_budget,
        sflsde_rng=args.sflsde_rng, lambda_ce=args.lambda_ce,
        search_backend="tabicl", search_objective="kd_kl", teacher_backend="tabicl",
        search_model=model(args.search_tabicl_n_estimators,args.search_batch_size),
        teacher_model=model(args.teacher_tabicl_n_estimators,args.teacher_batch_size),
        evaluators=() if args.search_only else ("tabicl",),
        evaluation_models={"tabicl": model(args.tabicl_n_estimators,args.evaluation_batch_size)},
        evaluate_initial=args.initial_control and not args.no_initial_control,
        evaluate_full=args.full_control and not args.no_full_control)


def main(argv=None):
    args = _parse_args(argv)
    tasks = [None] if args.dataset else resolve_tasks(args.suite, args.tasks)
    environment = environment_manifest()
    identity = dict(experiment="exp10_tabicl_fivefold", protocol_version=1,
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
                        config = _configuration(args, seed)
                        model = dict(config.teacher_model)
                        monitor.set_phase("teacher_five_fold_oof")
                        recovered = None
                        if args.teacher_source_root:
                            from tfm_cc.supervised_context_selection.tabicl_teacher_recovery import load_verified_teacher
                            recovered = load_verified_teacher(args.teacher_source_root, raw, data, model, environment)
                        if recovered is not None:
                            targets, evidence = recovered
                            print(f"Verified and reused five-fold teacher for task {task_id}", flush=True)
                        else:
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
