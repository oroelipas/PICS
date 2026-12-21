"""Native v3 KV caches without int8 quantization; serial ordinary inference fits.

The upstream engine is selected unchanged except its optional cache quantization.
The scoped constructor override is restored on failure. Do not use concurrent fits
in one process. Every upstream fit constructs a new engine and per-estimator KV.
"""
from functools import lru_cache, partial
from unittest.mock import patch
from importlib.metadata import version

class NativeKVMixin:
    def fit(self, X, y):
        if self.fit_mode != "fit_with_cache":
            return super().fit(X, y)
        import tabpfn.base
        engine = tabpfn.base.InferenceEngineExplicitKVCache
        from .stage_timing import _FIT_TIMING, native_engine
        if _FIT_TIMING.get():
            engine = native_engine(engine)
        with patch.object(tabpfn.base, "InferenceEngineExplicitKVCache",
                          partial(engine, maybe_quantize_kv_cache=False)):
            fitted = super().fit(X, y)
        if not hasattr(self.executor_, "kv_caches"):
            raise RuntimeError("Expected native explicit v3 KV engine")
        expected = len(self.ensemble_configs_)
        if len(self.executor_.kv_caches) != expected:
            raise RuntimeError("Actual KV estimator count differs from requested")
        if self.auto_scale_n_estimators is False and isinstance(self.n_estimators, int) and expected != self.n_estimators:
            raise RuntimeError("Native ensemble count differs from fixed requested count")
        return fitted

@lru_cache(maxsize=2)
def native_kv_tabpfn_classifier(reuse_model=False):
    if version("tabpfn") != "8.0.7":
        raise RuntimeError("Native KV adapter validated only with tabpfn 8.0.7")
    from tabpfn import TabPFNClassifier
    from .tabpfn_model_reuse import reusing_tabpfn_classifier
    base = reusing_tabpfn_classifier() if reuse_model else TabPFNClassifier
    from .tabpfn_context_batching import BatchedContextsMixin
    cls = type("NativeKVReusingTabPFNClassifier" if reuse_model else "NativeKVTabPFNClassifier",
               ((BatchedContextsMixin, NativeKVMixin, base) if reuse_model else (NativeKVMixin, base)),
               {"__module__": __name__})
    globals()[cls.__name__] = cls
    return cls
