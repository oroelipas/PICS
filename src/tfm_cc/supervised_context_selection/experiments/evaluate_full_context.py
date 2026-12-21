#!/usr/bin/env python3
"""Evaluate an independent, uncapped full-outer-training baseline with TabPFN, TabDPT, TabICL or TabFM."""
import argparse
from pathlib import Path
from tfm_cc.supervised_context_selection.full_context_baseline import evaluate, SUPPORTED_MODELS
from tfm_cc.supervised_context_selection.resource_monitor import ResourceMonitor


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--sample", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preprocessing", choices=("legacy", "modern"), default="legacy")
    parser.add_argument("--model", type=str.lower, choices=SUPPORTED_MODELS, default="tabpfn",
                        help="Classifier backend (default: TabPFN v3)")
    parser.add_argument("--optimize-inference", action="store_true",
                        help="Reuse validated TabFM FP32 K/V streaming and faster TabICL/DPT batching")
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="float32",
                        help="TabFM compute/weight dtype; BF16 requires optimized inference and CUDA support (native or emulated)")
    parser.add_argument("--no-context-cache", action="store_true",
                        help="TabFM: recompute train per query block instead of retaining K/V")
    parser.add_argument("--ensemble-batch-size", type=int, default=None,
                        help="Concurrent members, keeping total estimators; optimized defaults TabICL4/TabFM2")
    parser.add_argument("--preprocessing-jobs", type=int, default=4,
                        help="Optimized CPU preprocessing workers (default4)")
    parser.add_argument("--checkpoint-path", default=None,
                        help="Optional local TabDPT, TabICL or TabFM checkpoint; otherwise use model defaults")
    parser.add_argument("--tabpfn-version", choices=("2.5", "3"), default="3")
    parser.add_argument("--n-estimators", "--tabpfn-n-estimators", dest="n_estimators",
                        type=int, default=8, help="Ensemble count for the selected model (default: 8)")
    parser.add_argument("--prediction-batch-size", type=int, default=4096,
                        help="Batch test queries; never truncate the training context")
    parser.add_argument("--fit-mode", choices=("fit_with_cache", "fit_preprocessors"),
                        default="fit_with_cache",
                        help="TabPFN only: cache transformer KV during fit by default; fit_preprocessors caches only preprocessing")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.n_estimators < 1 or args.prediction_batch_size < 1:
        parser.error("Estimator count and prediction batch size must be positive")
    if args.preprocessing_jobs < 1 or (args.ensemble_batch_size is not None and args.ensemble_batch_size < 1):
        parser.error("Preprocessing jobs and ensemble batch size must be positive")
    if args.model == "tabpfn" and args.checkpoint_path is not None:
        parser.error("--checkpoint-path is supported for TabDPT, TabICL and TabFM only")
    resource_name = f"task_{args.task_id}_seed_{args.seed}"
    if args.model != "tabpfn":
        resource_name += f"_{args.model}"
    monitor = ResourceMonitor(Path(args.root) / "resources" / resource_name,
                              {"task_id": args.task_id, "method": "full", "context_source_pool": "outer_train",
                               "seed": args.seed, "fold": args.fold, "evaluator": args.model}, interval_seconds=2.)
    monitor.start()
    try:
        result = evaluate(args.root, args.task_id, repeat=args.repeat, fold=args.fold,
                          sample=args.sample, seed=args.seed, preprocessing=args.preprocessing,
                          model_version=args.tabpfn_version, n_estimators=args.n_estimators,
                          backend=args.model, checkpoint_path=args.checkpoint_path,
                          optimize_inference=args.optimize_inference,
                          ensemble_batch_size=args.ensemble_batch_size,
                          cache_context=not args.no_context_cache, precision=args.precision,
                          preprocessing_jobs=args.preprocessing_jobs,
                          device=args.device, prediction_batch_size=args.prediction_batch_size,
                          fit_mode=args.fit_mode,
                          resume=args.resume, resource_monitor=monitor)
    except BaseException as error:
        monitor.finish(status="failed", error=error)
        raise
    monitor.finish(status="complete")
    return result


if __name__ == "__main__":
    main()
