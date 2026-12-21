"""Memory-safe query batching ported from validated transfer commit72a8896.

All estimator members and context rows are retained. Only execution batching,
or training cache residency, can be reduced after an actual CUDA OOM.
"""
from contextlib import nullcontext
import json
import time
import numpy as np

def tabfm_ensemble_batch(context_rows, features, query_rows, available_bytes, maximum=8):
    """Conservative FP32 workspace/cache bound for the pinned 256/2048-dim model."""
    h = min(features, 500)
    summaries = (h + h + 8) * 3 * 256 * 256 * 4
    kv = 2 * 24 * context_rows * 2048 * 4
    train_embedding = 4 * context_rows * (h + 8) * 256 * 4
    train_workspace = 3 * context_rows * 2048 * 4
    query_embedding = 4 * query_rows * (h + 8) * 256 * 4
    query_workspace = 4 * query_rows * 2048 * 4
    per_member = max(train_embedding, summaries + kv + train_embedding / 4 + train_workspace,
                     summaries + kv + query_embedding + query_workspace)
    return next((size for size in (8, 4, 2, 1)
                 if size <= maximum and size * per_member <= 0.7 * available_bytes), 1)


class PredictionBlocks:
    """Fit once and retain row order while bounding prediction memory."""
    def __init__(self, classifier, batch_size, *, adaptive=False):
        if batch_size < 1:
            raise ValueError("Prediction batch size must be positive")
        self.classifier, self.batch_size = classifier, batch_size
        self.adaptive = adaptive
        self.fallbacks = []
        self.safe_tabicl_auto_amp = False
        self.safe_tabfm_memory = False
        self.max_test_rows = None
        self.preferred_prediction_batch_size = batch_size
        self.preferred_ensemble_batch_size = getattr(classifier, "batch_size", 1)

    def fit(self, X, y):
        self.fallbacks = []
        if self.safe_tabicl_auto_amp:
            # Match the pinned package's automatic AMP threshold. Only the
            # demonstrated FP32 regime receives larger batches.
            small_fp32 = len(y) < 1024 and np.asarray(X).shape[1] < 60
            self.classifier.batch_size = self.preferred_ensemble_batch_size if small_fp32 else 1
            self.batch_size = self.preferred_prediction_batch_size if small_fp32 else 512
        if self.safe_tabfm_memory:
            import torch
            free, _ = torch.cuda.mem_get_info()
            available = free + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
            self.classifier.batch_size = tabfm_ensemble_batch(len(y), np.asarray(X).shape[1],
                min(self.preferred_prediction_batch_size, self.max_test_rows or self.preferred_prediction_batch_size),
                available, self.preferred_ensemble_batch_size)
            self.batch_size = self.preferred_prediction_batch_size
        started = time.perf_counter()
        while True:
            try:
                self.classifier.fit(X, y)
                break
            except Exception as exc:
                if not self.adaptive:
                    raise
                import torch
                if not isinstance(exc, torch.cuda.OutOfMemoryError) or getattr(self.classifier, "batch_size", 1) <= 1:
                    raise
                self.classifier.batch_size = max(1, self.classifier.batch_size // 2)
                self.fallbacks.append({"stage": "fit", **self.execution_settings()})
                print(json.dumps({"event": "cuda_oom_retry", **self.fallbacks[-1]}), flush=True)
                exc.__traceback__ = None
                import gc
                gc.collect(); torch.cuda.empty_cache()
        self.classes_ = self.classifier.classes_
        if self.adaptive:
            import torch
            if torch.cuda.is_initialized():
                torch.cuda.synchronize()
        self.fit_seconds = time.perf_counter() - started
        return self

    def predict_proba(self, X):
        session = (self.classifier.prediction_session()
                   if len(X) > self.batch_size and hasattr(self.classifier, "prediction_session")
                   else nullcontext())
        with session:
            return self._predict_blocks(X)

    def _predict_blocks(self, X):
        started = time.perf_counter()
        blocks, start = [], 0
        while start < len(X):
            try:
                internal = (getattr(self.classifier, "_stream_test", False)
                            and not getattr(self.classifier, "_disable_context_cache", False))
                if internal:
                    self.classifier.internal_prediction_batch_size = self.batch_size
                block = self.classifier.predict_proba(X[start:] if internal else X[start:start + self.batch_size])
            except Exception as exc:
                if not self.adaptive:
                    raise
                import torch
                if not isinstance(exc, torch.cuda.OutOfMemoryError):
                    raise
                # Retry the same rows; reduce execution batching, never estimators.
                batch = getattr(self.classifier, "batch_size", 1)
                if batch > 1:
                    self.classifier.batch_size = max(1, batch // 2)
                elif self.batch_size > 32:
                    self.batch_size = max(32, self.batch_size // 2)
                elif hasattr(self.classifier, "_context_cache") and not getattr(self.classifier, "_disable_context_cache", False):
                    self.classifier._disable_context_cache = True
                    self.classifier.model.col_embedder.col_chunk_size = 8
                    self.classifier.model.col_embedder_2.col_chunk_size = 8
                else:
                    raise
                if hasattr(self.classifier, "_context_cache"):
                    self.classifier._context_cache.clear()
                self.fallbacks.append({"row_start": start, **self.execution_settings()})
                print(json.dumps({"event": "cuda_oom_retry", **self.fallbacks[-1]}), flush=True)
                # Release traceback-held intermediate tensors before retrying.
                exc.__traceback__ = None
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                continue
            blocks.append(block)
            start += len(block)
        self.predict_seconds = time.perf_counter() - started
        return np.concatenate(blocks, axis=0)

    def execution_settings(self):
        return {"prediction_batch_size": self.batch_size,
                "ensemble_batch_size": getattr(self.classifier, "batch_size", None),
                "context_cache": (not getattr(self.classifier, "_disable_context_cache", False)
                                  if hasattr(self.classifier, "_context_cache") else bool(getattr(self.classifier, "kv_cache", False))),
                "stream_test": bool(getattr(self.classifier, "_stream_test", False)),
                "precision": getattr(self.classifier, "precision", "float32"),
                "amp": "disabled" if hasattr(self.classifier, "_context_cache") else getattr(self.classifier, "use_amp", None)}
