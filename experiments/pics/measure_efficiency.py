"""Repeat PICS warm-cache/k-NN timing or paired resident-memory measurements."""

import argparse
import gc
import json
from pathlib import Path
from statistics import median, fmean
import time

import numpy as np

from tfm_cc.data.artifacts import file_sha256
from tfm_cc.models.evaluators import TabPFNEvaluator
from tfm_cc.supervised_context_selection.experiments.evaluate_context_transfer import load_source


ROOT = Path(__file__).resolve().parents[2]
SIZES = (1, 32, 128, 512, 1024, 2048, 4096, 6144, 8191, 8192,
         8193, 16384, 32768, 65536, 100000)


def load_run(filename):
    result = json.loads(filename.read_text())
    task = dict(task_id=result["dataset"]["task_id"], source_result=str(filename.resolve()),
                source_result_sha256=file_sha256(filename),
                source_manifest_sha256=file_sha256(filename.parent / "manifest.json"))
    _, result, data = load_source(task)
    row, = [r for r in result["search_rows"] if float(r["percentage"]) == 1]
    with np.load(filename.parent / row["context_file"], allow_pickle=False) as context:
        X, y = context["X_context"], context["y_context"]
    assert len(y) == row["budget"]
    return result, data, row, X, y


def timed(call):
    import torch
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = call()
    torch.cuda.synchronize()
    return value, time.perf_counter() - start


def classifier(data, *, warm_cache):
    X, y = data.subset(data.test_indices)
    return TabPFNEvaluator(
        X, y, device="cuda", model_version="3", n_estimators=8,
        auto_scale_n_estimators=False, reuse_model=True, cache_validation=False,
        fit_mode="fit_with_cache" if warm_cache else "fit_preprocessors",
        first_batch_policy=warm_cache, prediction_batch_size=8192 if warm_cache else 4096,
        categorical_features=data.metadata.get("categorical_indices", ()),
    ).classifier


def warm_timing(data, X, y):
    clf = classifier(data, warm_cache=True)
    clf.set_prediction_rows(8193)
    _, fit = timed(lambda: clf.fit(X, y))
    test, _ = data.subset(data.test_indices)
    rng = np.random.default_rng(0)
    pool = test[rng.permutation(len(test))]
    queries = {n: pool[np.arange(n) % len(pool)] for n in SIZES}
    _, first = timed(lambda: clf.predict_proba(queries[8192]))
    engine = clf.executor_

    def cache_storage():
        return [(entry.key.data_ptr(), entry.value.data_ptr()) for cache in engine.kv_caches
                for _, entry in sorted(cache.icl_cache.kv.items())]

    storage = cache_storage()
    assert engine.fused_builds == 8 and len(engine.kv_caches) == 8 and storage

    def workload(n):
        import torch
        batches = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for offset in range(0, n, 8192):
            probs, elapsed = timed(lambda: clf.predict_proba(queries[n][offset:offset + 8192]))
            assert len(probs) == min(8192, n - offset) and np.isfinite(probs).all()
            batches.append(dict(rows=len(probs), seconds=elapsed))
        elapsed = time.perf_counter() - start
        assert engine.fused_builds == 8 and cache_storage() == storage
        return dict(seconds=elapsed, batches=batches)

    for n in SIZES:
        workload(n)
    repeats = []
    for repeat in range(5):
        for n in rng.permutation(SIZES).tolist():
            repeats.append(dict(repeat=repeat, queries=n, **workload(n)))
    # The paper's latency model used the first three repetitions and a median
    # full-batch cost from multi-batch workloads.
    points = []
    for n in SIZES:
        if n > 8192:
            break
        samples = [r["seconds"] for r in repeats if r["queries"] == n and r["repeat"] < 3]
        points.append([n, median(samples)])
    full_batch = median(b["seconds"] for r in repeats
                        if r["repeat"] < 3 and r["queries"] in (16384, 32768)
                        for b in r["batches"] if b["rows"] == 8192)
    for i in range(1, len(points)):
        points[i][1] = max(points[i - 1][1], points[i][1])
    points[-1][1] = max(points[-1][1], full_batch)
    return fit, first, points, repeats


def knn_timing(data, k):
    from scipy.stats import t
    from sklearn.neighbors import NearestNeighbors
    X, y = data.subset(data.train_indices)
    test, _ = data.subset(data.test_indices)
    clf = classifier(data, warm_cache=False)
    neighbors = NearestNeighbors(n_neighbors=k, metric="euclidean", n_jobs=4).fit(X)
    selected = [int(np.flatnonzero(y == label)[0]) for label in np.unique(y)]
    selected += [i for i in range(len(y)) if i not in selected][:k - len(selected)]
    clf.fit(X[selected], y[selected])
    clf.predict_proba(test[:1])

    def query(index):
        def run():
            ids = neighbors.kneighbors(test[index:index + 1], return_distance=False)[0]
            cx, cy = X[ids], y[ids]
            if len(np.unique(cy)) == 1:
                return "single_class"
            if np.all(cx == cx[0]):
                return "constant_features"
            clf.fit(cx, cy)
            probabilities = clf.predict_proba(test[index:index + 1])
            assert np.isfinite(probabilities).all()
            return "model"
        branch, seconds = timed(run)
        return dict(query_index=int(index), branch=branch, seconds=seconds)

    order = np.random.default_rng(0).permutation(len(test))
    for index in order[-5:]:
        query(index)
    records = []
    for checkpoint in sorted({min(n, len(test)) for n in (128, 256, 512)}):
        records.extend(query(index) for index in order[len(records):checkpoint])
        samples = np.array([r["seconds"] for r in records if r["branch"] == "model"])
        if len(samples) >= 32:
            n = len(samples)
            mean = samples.mean()
            half = t.ppf(1 - .05 / 6, n - 1) * samples.std(ddof=1) / np.sqrt(n)
            blocks = [samples[i:i + 32].mean() for i in range(0, n - 31, 32)]
            if len(blocks) > 1:
                half = max(half, t.ppf(1 - .05 / 6, len(blocks) - 1)
                           * np.std(blocks, ddof=1) / np.sqrt(len(blocks)))
            drift = abs(samples[:n // 2].mean() - samples[n // 2:].mean()) / mean
            if half / mean <= .10 and drift <= .10:
                break
    eligible = [r["seconds"] for r in records if r["branch"] == "model"]
    if not eligible:
        raise ValueError("No sampled model-executing retrieval queries")
    return fmean(eligible), records


def memory(X, y):
    import runpy
    import torch
    from tfm_cc.supervised_context_selection.full_context_baseline import _classifier
    helpers = runpy.run_path(str(ROOT / "scripts/supervised_context_selection/analysis/measure_full_train_vram.py"))
    clf = _classifier(dict(backend="tabpfn", device="cuda", model_version="3",
                           n_estimators=8, random_state=0, fit_mode="fit_with_cache"))
    clf.fit(X, y)
    cache = helpers["cache_prefill"](clf, "tabpfn", X, y)
    storages = helpers["storages"]
    cached = storages(cache)
    weights = {}
    for model in clf.models_:
        weights.update(storages(list(model.parameters()) + list(model.buffers())))
    weights = {key: value for key, value in weights.items() if value["device"].startswith("cuda")}
    assert weights and cached and all(v["device"].startswith("cuda") for v in cached.values())
    torch.cuda.synchronize()
    output = dict(weights_bytes=sum(v["bytes"] for v in weights.values()),
                  cache_bytes=sum(v["bytes"] for v in cached.values()),
                  weights_plus_cache_bytes=sum(v["bytes"] for v in (weights | cached).values()))
    del clf, cache
    gc.collect()
    torch.cuda.empty_cache()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_result", type=Path)
    parser.add_argument("--kind", choices=("runtime", "memory"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import torch
    assert torch.cuda.device_count() == 1, "Use an isolated GPU allocation"
    torch.set_num_threads(4)
    result, data, row, X, y = load_run(args.source_result)
    output = dict(task_id=result["dataset"]["task_id"], context_sha256=row["context_sha256"],
                  gpu=torch.cuda.get_device_name(0), estimators=8)
    if args.kind == "runtime":
        fit, first, batches, records = warm_timing(data, X, y)
        gc.collect()
        torch.cuda.empty_cache()
        rate, retrieval = knn_timing(data, len(y))
        output.update(search_seconds=row["search_seconds"], teacher_seconds=result["teacher_timing"]["teacher_seconds"],
                      fit_seconds=fit, first_batch_seconds=first, warm_batches=batches,
                      knn_query_seconds=rate, warm_records=records, knn_records=retrieval)
    else:
        full_X, full_y = data.subset(data.outer_train_indices)
        output.update(full=memory(full_X, full_y), pics=memory(X, y),
                      full_rows=len(full_y), pics_rows=len(y))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
