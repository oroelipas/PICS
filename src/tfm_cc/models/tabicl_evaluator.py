"""Pinned TabICLv2 weights retained across context refits, with fresh native KV."""
from pathlib import Path
import hashlib
import os
from tabicl import TabICLClassifier
from .evaluators import ClassifierEvaluator
from .adaptive_inference import PredictionBlocks


class PersistentTabICLClassifier(TabICLClassifier):
    """Reuse immutable weights only; native fit rebuilds context-dependent state."""

    def _load_model(self):
        path = Path(self.model_path).resolve()
        stat = path.stat()
        key = (str(path), stat.st_size, stat.st_mtime_ns,
               self.checkpoint_version, str(self.device_))
        if getattr(self, "_loaded_weight_key", None) == key and hasattr(self, "model_"):
            self.model_.clear_cache()
            return
        super()._load_model()
        self._loaded_weight_key = key


class TabICLClassifierAdapter(PredictionBlocks):
    def __init__(self, *, checkpoint_path, checkpoint_sha256, n_estimators=8,
                 device="cuda", random_state=0, prediction_batch_size=4096,
                 preprocessing_jobs=2, prediction_policy='direct_single_fused_multi_v1'):
        if prediction_policy != 'direct_single_fused_multi_v1':
            raise ValueError('Unsupported prediction policy')
        import torch
        if hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest() != checkpoint_sha256:
            raise ValueError("TabICLv2 checkpoint hash mismatch")
        available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
        if preprocessing_jobs < 1 or preprocessing_jobs > available:
            raise ValueError("TabICLv2 CPU threads must fit the process allocation")
        torch.set_num_threads(preprocessing_jobs)
        # Native 2.1.1 positive n_jobs uses max(node_cpus, n_jobs). None preserves
        # the explicit per-worker thread limit without its 80-thread excursion.
        from .tabicl_first_batch_experimental import FusedFirstBatchTabICL
        native = FusedFirstBatchTabICL(n_estimators=n_estimators, random_state=random_state,
            device=device, model_path=checkpoint_path, allow_auto_download=False,
            checkpoint_version="tabicl-classifier-v2-20260212.ckpt", kv_cache=True,
            batch_size=1, n_jobs=None, use_amp="auto")
        super().__init__(native, prediction_batch_size, adaptive=False)
        self.requested_cpu_threads = preprocessing_jobs

    def set_prediction_rows(self, rows):
        self.classifier.set_prediction_rows(rows, self.batch_size)


class TabICLEvaluator(ClassifierEvaluator):
    def __init__(self, X_eval, y_eval, *, metric="auc", strict=True, **model):
        super().__init__(X_eval, y_eval, lambda: TabICLClassifierAdapter(**model),
                         metric=metric, name="TabICLv2", strict=strict)
