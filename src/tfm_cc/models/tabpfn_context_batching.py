"""Independent TabPFNv3 contexts on the native transformer batch axis.

Pinned to TabPFN 8.0.7. CPU/GPU preprocessing and probability postprocessing
remain upstream. Only compatible preprocessed ensemble members are stacked.
There is one weight set, a fresh KV per context batch, and no threaded refits.
"""
from collections import defaultdict
from copy import copy
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
import tabpfn.base
import tabpfn.inference as upstream
from joblib import hash as parameter_hash
from tabpfn.preprocessing.clean import fix_dtypes, process_text_na_dataframe
from tabpfn.validation import ensure_compatible_predict_input_sklearn

from .context_model import isolated_model_randomness
from .context_batch_memory import MemoryProfile, cuda_memory, is_cuda_oom


class _DeferredCacheEngine(upstream.InferenceEngineExplicitKVCache):
    def _build_cache(self, **kwargs):
        # Fit each member's preprocessors now; build its model KV in a batch later.
        return None


class _ReplayOutputs:
    """Feed batched raw logits through unchanged upstream class/ensemble handling."""
    def __init__(self, outputs):
        self.outputs = outputs

    def iter_outputs(self, X, **kwargs):
        yield from self.outputs


def _tensor(array, engine, device):
    return torch.as_tensor(array, dtype=engine.force_inference_dtype or torch.float32,
                           device=device)


def _prepare_train(classifier, member, member_index):
    engine = classifier.executor_
    devices = engine.get_devices()
    if len(devices) != 1:
        raise ValueError("Batched contexts currently require one allocated device")
    device = devices[0]
    model = engine.model_caches[member.config._model_index].get(device)
    if engine.force_inference_dtype is not None:
        model.type(engine.force_inference_dtype)
    X, schema = upstream._maybe_run_gpu_preprocessing(
        _tensor(member.X_train, engine, device).unsqueeze(1),
        member.gpu_preprocessor, member.feature_schema)
    X = X.to(dtype=engine.force_inference_dtype or torch.float32)
    y = _tensor(member.y_train, engine, device).reshape(-1, 1)
    # Match native memory policy for each context. Only equally shaped members
    # with the same model, precision and class count may share a forward.
    options = replace(model.get_default_performance_options(),
        save_peak_memory_factor=(upstream.DEFAULT_SAVE_PEAK_MEMORY_FACTOR
                                if engine.save_peak_mem else None))
    return dict(classifier=classifier, engine=engine, member=member, index=member_index,
                device=device, model=model, X=X, y=y, schema=schema, options=options)


def _compatible(item):
    return (id(item["model"]), tuple(item["X"].shape), item["X"].dtype,
            len(item["classifier"].classes_), item["classifier"].use_autocast_,
            item["options"])


def _build_group(items, stats):
    first = items[0]
    categories = [item["schema"].indices_for(upstream.FeatureModality.CATEGORICAL)
                  for item in items]
    X = torch.cat([item["X"] for item in items], dim=1)
    y = torch.cat([item["y"] for item in items], dim=1)
    with upstream.get_autocast_context(first["device"], enabled=first["classifier"].use_autocast_), torch.inference_mode():
        _, cache = first["model"](
            X, y, categorical_inds=categories, performance_options=first["options"],
            only_return_standard_out=True, return_kv_cache=True)
    if cache is None:
        raise RuntimeError("TabPFNv3 did not return an independent-context KV cache")
    stats["cache_build_forwards"] += 1
    stats["max_forward_contexts"] = max(stats["max_forward_contexts"], len(items))
    return items, y, cache


def _predict_group(group, queries, start, stop, stats):
    items, y, cache = group
    first = items[0]
    Xs, categories = [], []
    for item in items:
        raw = queries[start:stop, item["coalition"]]
        classifier = item["classifier"]
        raw = ensure_compatible_predict_input_sklearn(raw, classifier)
        raw = fix_dtypes(raw, cat_indices=classifier.inferred_feature_schema_.indices_for(
            upstream.FeatureModality.CATEGORICAL))
        raw = process_text_na_dataframe(raw, ord_encoder=getattr(classifier, "ordinal_encoder_", None))
        test = item["member"].transform_X_test(raw)
        X, schema = upstream._maybe_run_gpu_preprocessing(
            _tensor(test, item["engine"], item["device"]).unsqueeze(1),
            item["member"].gpu_preprocessor, item["member"].feature_schema,
            num_train_rows=0, use_fitted_cache=True)
        Xs.append(X.to(dtype=item["engine"].force_inference_dtype or torch.float32))
        categories.append(schema.indices_for(upstream.FeatureModality.CATEGORICAL))
    save_peak = upstream.should_save_peak_mem(
        memory_saving_mode=first["engine"].save_peak_mem, X_train_shape=(0, queries.shape[2]),
        X_test_shape=(stop - start, queries.shape[2]), devices=[first["device"]],
        dtype_byte_size=first["engine"].dtype_byte_size)
    options = replace(first["options"], save_peak_memory_factor=(
        upstream.DEFAULT_SAVE_PEAK_MEMORY_FACTOR if save_peak else None))
    with upstream.get_autocast_context(first["device"], enabled=first["classifier"].use_autocast_), torch.inference_mode():
        logits = first["model"](
            torch.cat(Xs, dim=1), y, categorical_inds=categories,
            performance_options=options, only_return_standard_out=True,
            kv_cache=cache, x_is_test_only=True)
    if not torch.is_tensor(logits) or logits.shape[:2] != (stop - start, len(items)):
        raise RuntimeError("Unexpected batched TabPFNv3 logits shape")
    stats["query_forwards"] += 1
    stats["cache_reuses"] += 1
    return [(item, logits[:, i]) for i, item in enumerate(items)]


class BatchedContextsMixin:
    @property
    def supports_context_batching(self):
        # Mixed-precision GPU batching failed the strict serial parity gate on
        # V100. Do not silently loosen tolerance or change an explicit precision.
        return (getattr(self, "tuning_config", None) is None and
                not getattr(self, "differentiable_input", False) and
                (str(self.device).startswith("cpu") or
                 self.inference_precision in (torch.float32, torch.float64)))

    def predict_contexts_proba(self, X, y, queries, *, batch_size=4096, context_batch_size="auto"):
        """Return [(classes, probabilities)] preserving independent fitted contexts.

        Only coalition concurrency changes on OOM. Query coverage, query block
        size, ensemble size and context rows are never reduced. Fits and all RNG
        scoping are serial; transformer inference is batched, like upstream VIP.
        """
        if self.fit_mode != "fit_with_cache":
            raise ValueError("Batched contexts require native explicit KV mode")
        if not self.supports_context_batching:
            raise ValueError("Batched contexts require frozen inference without holdout tuning; GPU precision must be explicit float32 or float64")
        automatic = context_batch_size == "auto"
        for size in ((batch_size,) if automatic else (batch_size, context_batch_size)):
            if isinstance(size, bool) or int(size) != size or size < 1:
                raise ValueError("Batch sizes must be positive integers")
        batch_size = int(batch_size)
        if not automatic:
            context_batch_size = int(context_batch_size)
        if (X.ndim != 3 or y.shape != X.shape[:2] or queries.ndim != 3 or
                queries.shape[1:] != X.shape[1:] or min(X.shape) < 1 or len(queries) < 1):
            raise ValueError("Invalid independent-context tensor shapes")
        stats = dict(cache_build_forwards=0, query_forwards=0, cache_reuses=0,
                     max_forward_contexts=0, oom_retries=0, contexts=X.shape[1], fit_calls=0,
                     requested_context_batch_size=context_batch_size,
                     prediction_batch_size=batch_size, batch_sizes=[], memory_measurements=[],
                     peak_allocated_bytes=None)
        results = []
        resolved_devices = getattr(self, "devices_", None)
        memory_device = resolved_devices[0] if resolved_devices and len(resolved_devices) == 1 else self.device
        memory = cuda_memory(memory_device) if automatic else None
        profiles = self.__dict__.setdefault("_context_memory_profiles", {})
        configuration = parameter_hash(self.get_params(deep=False)) if hasattr(self, "get_params") else type(self).__name__
        signature = (configuration, X.shape[0], X.shape[2], len(queries), batch_size,
                     len(np.unique(y)))
        profile = profiles.setdefault(signature, MemoryProfile())
        stats["sizing_policy"] = "measured_vram" if memory else ("cpu_cap_32" if automatic else "explicit_limit")
        stats["memory_profile_reused"] = bool(profile.observations)
        stats["workload"] = dict(context_rows=X.shape[0], features=X.shape[2], query_rows=len(queries),
            n_classes=len(np.unique(y)), query_batch_size=batch_size, n_estimators=getattr(self, "n_estimators", "native"),
            precision=str(getattr(self, "inference_precision", "default")))
        start = 0
        width = min(32, X.shape[1]) if automatic else context_batch_size
        try:
            while start < X.shape[1]:
                plan, before = {}, None
                if memory:
                    width, plan = profile.choose(X.shape[1] - start, memory.snapshot())
                    before = memory.begin()
                stop = min(start + width, X.shape[1])
                failed = False
                try:
                    block = self._predict_context_block(X[:, start:stop], y[:, start:stop],
                        queries[:, start:stop], batch_size, stats)
                except RuntimeError as error:
                    if not is_cuda_oom(error):
                        raise
                    if stop - start == 1:
                        raise
                    stats["oom_retries"] += 1
                    failed = True
                # Drop fitted/context buffers while retaining immutable model weights.
                self.__dict__.pop("executor_", None)
                self.__dict__.pop("ensemble_preprocessor_", None)
                if failed:
                    if memory:
                        profile.oom(stop - start, plan["usable_bytes"])
                        memory.recover()
                        stats["memory_measurements"].append(dict(contexts=stop-start, status="oom", **plan))
                    else:
                        width = max(1, (stop - start) // 2)
                        torch.cuda.empty_cache()
                    continue
                if memory:
                    transient, peak, after = memory.finish(before)
                    profile.observe(stop - start, transient)
                    stats["peak_allocated_bytes"] = max(stats["peak_allocated_bytes"] or 0, peak)
                    stats["memory_measurements"].append(dict(contexts=stop-start, status="success",
                        transient_peak_bytes=transient, peak_allocated_bytes=peak,
                        allocated_after_bytes=after["allocated_bytes"], **plan))
                stats["batch_sizes"].append(stop - start)
                results.extend(block)
                start = stop
            stats["effective_context_batch_size"] = max(stats["batch_sizes"])
            if len(results) != X.shape[1] or sum(stats["batch_sizes"]) != X.shape[1]:
                raise RuntimeError("Dynamic batching did not return every requested coalition")
            if memory:
                stats["estimated_fixed_bytes"], stats["estimated_bytes_per_coalition"] = profile.estimate()
            else:
                stats["estimated_fixed_bytes"] = stats["estimated_bytes_per_coalition"] = None
            self.context_batching_stats_ = stats
            return results
        finally:
            # Deferred/snapshot contexts are private to this call, including
            # after failure. An ordinary subsequent fit builds fresh native KV.
            self.__dict__.pop("executor_", None)
            self.__dict__.pop("ensemble_preprocessor_", None)

    def _predict_context_block(self, X, y, queries, batch_size, stats):
        snapshots = []
        groups = defaultdict(list)
        for coalition in range(X.shape[1]):
            with isolated_model_randomness(self.device), patch.object(
                    tabpfn.base, "InferenceEngineExplicitKVCache", _DeferredCacheEngine):
                self.fit(X[:, coalition], y[:, coalition])
                stats["fit_calls"] += 1
                snapshot = copy(self)
                snapshots.append(snapshot)
                for i, member in enumerate(snapshot.executor_.ensemble_members):
                    item = _prepare_train(snapshot, member, i)
                    item["coalition"] = coalition
                    groups[_compatible(item)].append(item)
        built = [_build_group(items, stats) for items in groups.values()]
        outputs = [[] for _ in snapshots]
        for start in range(0, len(queries), batch_size):
            stop = min(start + batch_size, len(queries))
            raw = [[] for _ in snapshots]
            for group in built:
                for item, logits in _predict_group(group, queries, start, stop, stats):
                    raw[item["coalition"]].append((item["index"], logits, item["member"].config))
            for i, snapshot in enumerate(snapshots):
                engine = snapshot.executor_
                snapshot.executor_ = _ReplayOutputs([(logits, config) for _, logits, config in sorted(raw[i], key=lambda t: t[0])])
                try:
                    outputs[i].append(snapshot.predict_proba(queries[start:stop, i]))
                finally:
                    snapshot.executor_ = engine
        return [(snapshot.classes_.copy(), np.concatenate(parts))
                for snapshot, parts in zip(snapshots, outputs)]
