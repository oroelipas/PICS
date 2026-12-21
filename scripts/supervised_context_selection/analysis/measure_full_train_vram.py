#!/usr/bin/env python3
"""Measure resident weights and full-train caches, in isolated Slurm tasks."""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import types

MODELS = ("tabpfn", "tabdpt", "tabicl", "tabfm")


def storages(value):
    """Unique tensor storages, including cache objects; do not count views twice."""
    import torch
    seen, found = set(), {}
    def visit(obj):
        if id(obj) in seen:
            return
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            if obj.device.type == "meta":
                return
            storage = obj.untyped_storage()
            key = (str(obj.device), storage.data_ptr())
            found[key] = {"bytes": storage.nbytes(), "device": str(obj.device), "dtype": str(obj.dtype)}
        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                visit(item)
        elif hasattr(obj, "__dict__") and not isinstance(obj, (type, types.ModuleType)):
            for item in vars(obj).values():
                if not callable(item):
                    visit(item)
    visit(value)
    return found


def cache_prefill(classifier, backend, X, y):
    """Explicitly retain every ensemble member's complete train cache on CUDA."""
    import numpy as np
    import torch
    if backend == "tabpfn":
        engine = classifier.executor_
        if not hasattr(engine, "kv_caches"):
            raise RuntimeError("Expected TabPFNv3 explicit KV engine")
        engine.kv_caches = [cache.to("cuda") for cache in engine.kv_caches]
        engine.keep_cache_on_device = True
        return engine.kv_caches
    if backend == "tabicl":
        caches = classifier.model_kv_cache_
        if not caches:
            raise RuntimeError("TabICL fit did not produce a KV cache")
        for key in caches:
            caches[key] = caches[key].to("cuda")
        return caches
    if backend == "tabfm":
        from tfm_cc.supervised_context_selection.inference_acceleration import prefill, configure_memory_chunks
        generator = classifier.ensemble_generator_
        # One train row is used only to drive native ensemble preprocessing.
        # No query embedding, decoding, or held-out evaluation is performed.
        arrays = generator.prepare_ensemble_tensors(generator.transform(X[:1]))
        xs, ys, masks, dims, _ = arrays
        if ys.shape[1] != len(y) or xs.shape[1] != len(y) + 1:
            raise RuntimeError("TabFM internally reduced the training context")
        retained = []
        with torch.inference_mode():
            for member in range(len(xs)):
                x = torch.as_tensor(xs[member:member+1, :len(y)], dtype=torch.float32, device="cuda")
                labels = torch.as_tensor(ys[member:member+1], device="cuda")
                mask = torch.as_tensor(masks[member:member+1], device="cuda")
                d = torch.as_tensor(dims[member:member+1], device="cuda")
                configure_memory_chunks(classifier.model, x)
                retained.append(prefill(classifier.model, x, labels, mask, d))
        return retained
    from tabdpt_train_prefill import prefill
    native = classifier.model
    original = native.model.forward
    retained = []
    @torch.inference_mode()
    def capture(model, x_src, y_src, num_features):
        if y_src.shape[1] != len(y):
            raise RuntimeError("TabDPT internally reduced the training context")
        retained.append(prefill(model, x_src[:, :len(y)], y_src))
        # Dummy logits let the native ensemble iterator advance without decode.
        # These are never exported as predictions or used for scientific scores.
        return torch.zeros((x_src.shape[1]-len(y), len(x_src), native.max_num_classes), device=x_src.device)
    native.model.forward = types.MethodType(capture, native.model)
    try:
        classifier.predict_proba(X[:1])
    finally:
        native.model.forward = original
    if not retained:
        raise RuntimeError("No TabDPT cache was built")
    return retained


def measure(root, index):
    import numpy as np
    import torch
    from tfm_cc.supervised_context_selection.benchmark_data import load_openml_benchmark
    from tfm_cc.supervised_context_selection.campaign import atomic_json, file_sha256
    from tfm_cc.supervised_context_selection.full_context_baseline import _classifier
    root = Path(root).resolve()
    campaign = json.loads((root / "campaign.json").read_text())
    task = campaign["tasks"][index]
    output = root / "units" / f"{index:03d}.json"
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for filename, digest in campaign["source_hashes"].items():
        if file_sha256(filename) != digest:
            raise RuntimeError(f"Frozen source changed: {filename}")
    backend = task["backend"]
    row = {**task, "code_commit": campaign["code_commit"], "checkout_commit": commit, "n_estimators": campaign["n_estimators"],
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "status": "started",
           "started_unix": time.time(), "units": "decimal GB (10^9 bytes)",
           "cache_policy": "all ensemble caches simultaneously resident on CUDA; full outer train"}
    atomic_json(output, row)
    phase = "prepare_data"
    try:
        data = load_openml_benchmark(task["task_id"], repeat=0, fold=0, sample=0,
            seed=0, validation_size=0., preprocessing="legacy", preprocessing_fit="outer_train")
        X, y = data.subset(data.outer_train_indices)
        if len(data.validation_indices) or len(y) != data.metadata["n_outer_train"]:
            raise RuntimeError("Invalid full outer train")
        row.update(dataset_name=data.metadata["dataset_name"], n_train=len(y), n_features=X.shape[1],
            dataset_metadata=data.metadata, train_indices_sha256=hashlib.sha256(np.asarray(data.outer_train_indices, dtype=np.int64).tobytes()).hexdigest())
        settings = dict(campaign["models"][backend])
        if settings.get("checkpoint_path"):
            if file_sha256(settings["checkpoint_path"]) != settings["checkpoint_sha256"]:
                raise RuntimeError("Checkpoint changed")
        settings.update(backend=backend, n_estimators=campaign["n_estimators"], random_state=0,
            device="cuda", fit_mode="fit_with_cache", model_version="3", prediction_batch_size=1,
            preprocessing_jobs=1, ensemble_batch_size=1)
        row["model_settings"] = settings
        torch.cuda.init()
        row.update(gpu=torch.cuda.get_device_name(), gpu_capacity_bytes=torch.cuda.get_device_properties(0).total_memory,
                   torch_version=torch.__version__)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        phase = "load_and_fit"
        if backend == "tabfm":
            from tfm_cc.supervised_context_selection.inference_acceleration import make_classifier
            classifier = make_classifier(backend, settings, ensemble_batch_size=1, cache_context=False)
        else:
            classifier = _classifier(settings)
        classifier.fit(X, y)
        torch.cuda.synchronize()
        row["after_native_fit_allocated_bytes"] = torch.cuda.memory_allocated()
        phase = "retain_full_train_cache"
        cache = cache_prefill(classifier, backend, X, y)
        gc.collect()
        torch.cuda.synchronize()
        cached = storages(cache)
        if not cached or any(v["device"].split(":")[0] != "cuda" for v in cached.values()):
            raise RuntimeError("Cache missing or not entirely CUDA-resident")
        weights = {}
        # Count only registered model parameters/buffers as weights, not input tensors.
        modules, seen = [], set()
        def collect(obj):
            if id(obj) in seen:
                return
            seen.add(id(obj))
            if isinstance(obj, torch.nn.Module):
                modules.append(obj)
            elif isinstance(obj, dict):
                for v in obj.values(): collect(v)
            elif isinstance(obj, (list, tuple)):
                for v in obj: collect(v)
            elif hasattr(obj, "__dict__") and not isinstance(obj, (type, types.ModuleType)):
                for v in vars(obj).values():
                    if isinstance(v, torch.nn.Module) or not callable(v): collect(v)
        collect(classifier)
        for module in modules:
            weights.update(storages(list(module.parameters()) + list(module.buffers())))
        cuda_weights = {k: v for k, v in weights.items() if v["device"].startswith("cuda")}
        total = {**cuda_weights, **cached}
        if not cuda_weights:
            raise RuntimeError("No CUDA model weights found")
        row.update(status="complete", weights_bytes=sum(v["bytes"] for v in cuda_weights.values()),
            cache_bytes=sum(v["bytes"] for v in cached.values()),
            weights_plus_cache_bytes=sum(v["bytes"] for v in total.values()),
            resident_allocated_bytes=torch.cuda.memory_allocated(), resident_reserved_bytes=torch.cuda.memory_reserved(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            cache_storage_count=len(cached), cache_dtypes=sorted({v["dtype"] for v in cached.values()}))
    except Exception as error:
        import traceback
        row.update(status="oom" if isinstance(error, torch.cuda.OutOfMemoryError) else "failed",
                   error_type=type(error).__name__, error=str(error), failure_phase=phase, traceback=traceback.format_exc())
        if torch.cuda.is_initialized():
            row.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved())
    row.update(ended_unix=time.time(), elapsed_seconds=time.time()-row["started_unix"])
    atomic_json(output, row)
    print(json.dumps(row, default=str), flush=True)
    if row["status"] == "failed":
        raise RuntimeError(row["error"])
    return row


def plot(root):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(root)
    campaign = json.loads((root / "campaign.json").read_text())
    rows = [json.loads(p.read_text()) for p in sorted((root / "units").glob("*.json"))]
    if len({r["index"] for r in rows}) != len(rows):
        raise RuntimeError("Duplicate measurement")
    fields = ["index", "backend", "task_id", "dataset_name", "n_train", "n_features", "status", "weights_bytes", "cache_bytes", "weights_plus_cache_bytes", "resident_allocated_bytes", "peak_allocated_bytes", "gpu", "gpu_capacity_bytes", "failure_phase", "error"]
    with (root / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)
    selected = campaign.get("selected_models", list(MODELS))
    if len(selected) == 1:
        fig, single = plt.subplots(figsize=(9, 6))
        axes = [single]
    else:
        fig, grid = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
        axes = list(grid.flat)
        for unused in axes[len(selected):]: unused.set_visible(False)
    trends = {}
    for backend, ax in zip(selected, axes):
        units = [r for r in rows if r["backend"] == backend]
        good = [r for r in units if r["status"] == "complete"]
        x = np.asarray([r["n_train"] for r in good], dtype=float)
        y = np.asarray([r["weights_plus_cache_bytes"]/1e9 for r in good], dtype=float)
        ax.scatter(x, y, color="#2563eb", label="Weights + full-train cache")
        r2_title = "R² unavailable"
        if len(x) >= 2 and np.ptp(x) > 0:
            # Fit the original instance counts, not log(x): log scale is visual only.
            slope, intercept = np.polyfit(x, y, 1)
            fitted = slope*x + intercept
            total_ss = np.sum((y-y.mean())**2)
            r2 = float(1-np.sum((y-fitted)**2)/total_ss) if total_ss > 0 else None
            grid_x = np.geomspace(x.min(), x.max(), 300)
            ax.plot(grid_x, slope*grid_x+intercept, color="#ea580c", label="Linear trend: VRAM = a × instances + b")
            trends[backend] = {"n_datasets": len(x), "slope_gb_per_instance": float(slope),
                               "intercept_gb": float(intercept), "r_squared": r2,
                               "fit_predictor": "n_train (untransformed)", "x_axis_scale": "log", "y_axis_scale": "log"}
            if r2 is not None:
                r2_title = f"R² = {r2:.4f}"
        oom = [r for r in units if r["status"] == "oom" and "n_train" in r]
        if oom:
            ax.scatter([r["n_train"] for r in oom], [r["gpu_capacity_bytes"]/1e9 for r in oom], marker="x", color="#ea580c", label="OOM (marker at GPU capacity)")
        ax.set_title(f"{backend}: {len(good)} measured, {len(oom)} OOM · {r2_title}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=100))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, pos: f"{value:g} GB"))
        ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(3, 4, 6, 7, 8, 9), numticks=100))
        ax.yaxis.set_minor_formatter(NullFormatter())
        # End at the next readable major tick, retaining automatic lower padding.
        lower, upper = ax.get_ylim()
        decade = 10**np.floor(np.log10(upper))
        upper_tick = next(multiplier*decade for multiplier in (1, 2, 5, 10)
                          if multiplier*decade >= upper)
        ax.set_ylim(lower, upper_tick)
        ax.set_xlabel("Training instances (log scale)")
        ax.set_ylabel("VRAM (GB, 10⁹ bytes; log scale)")
        ax.grid(alpha=.2); ax.set_axisbelow(True); ax.legend(fontsize=8)
    fig.suptitle(f"Resident model weights + full-train cache · {campaign['n_estimators']} estimators · fold 0\nEach point is one dataset; OOM marks are not measured memory values", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, .93))
    fig.savefig(root / "vram_vs_train_instances.png", dpi=180)
    fig.savefig(root / "vram_vs_train_instances.pdf")
    plt.close(fig)
    summary = {"expected": len(campaign["tasks"]), "recorded": len(rows),
               "counts": {s: sum(r["status"] == s for r in rows) for s in ("complete", "oom", "failed", "started")},
               "missing_indices": sorted(set(range(len(campaign["tasks"]))) - {r["index"] for r in rows}),
               "linear_trends": trends}
    (root / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root")
    parser.add_argument("--index", type=int)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.plot:
        plot(args.root)
    elif args.index is not None:
        measure(args.root, args.index)
    else:
        parser.error("Choose --index or --plot")
