"""Cache prediction cleaning; keep all context-dependent ensemble work fresh.

The key includes the fitted ordinal encoder: categories can change on each fit.
This adapter mirrors only the cleaning prefix of TabPFN 8.0.7 _raw_predict.
"""
from functools import lru_cache
from importlib.metadata import version
import numpy as np
from joblib import hash as state_hash
from .tabpfn_model_reuse import SUPPORTED_TABPFN_VERSION, reusing_tabpfn_classifier

ADAPTER_VERSION = 1

class ValidationCacheMixin:
    def invalidate_validation_cache(self):
        self._lucos_validation_cache = None

    def _prepare_validation_input(self, X):
        from tabpfn.classifier import (ensure_compatible_predict_input_sklearn,
                                      fix_dtypes, process_text_na_dataframe, FeatureModality)
        categories = self.inferred_feature_schema_.indices_for(FeatureModality.CATEGORICAL)
        encoder = getattr(self, "ordinal_encoder_", None)
        # Value hash catches input mutations; fitted encoder hash catches new vocabularies.
        key = state_hash((X, self.n_features_in_, getattr(self, "feature_names_in_", None),
                          categories, encoder))
        cached = getattr(self, "_lucos_validation_cache", None)
        if cached is not None and cached[0] == key:
            self._lucos_validation_cache_hits = getattr(self, "_lucos_validation_cache_hits", 0) + 1
            return cached[1].copy()
        self.invalidate_validation_cache()
        checked = ensure_compatible_predict_input_sklearn(X, self)
        cleaned = process_text_na_dataframe(X=fix_dtypes(checked, cat_indices=categories),
                                            ord_encoder=encoder)
        self._lucos_validation_cache = (key, cleaned.copy())
        self._lucos_validation_cache_misses = getattr(self, "_lucos_validation_cache_misses", 0) + 1
        return cleaned

    def _raw_predict(self, X, *, return_logits, return_raw_logits=False):
        # Arbitrary DataFrames/object inputs and other inference modes stay upstream.
        if (self.differentiable_input or self.fit_mode != "fit_preprocessors"
                or not isinstance(X, np.ndarray) or X.dtype.kind not in "biuf"):
            self.invalidate_validation_cache()
            return super()._raw_predict(X, return_logits=return_logits,
                                        return_raw_logits=return_raw_logits)
        from tabpfn.classifier import check_is_fitted, handle_oom_errors
        check_is_fitted(self)
        X = self._prepare_validation_input(X)
        with handle_oom_errors(self.devices_, X, model_type="classifier",
                               n_train_samples=getattr(self, "n_train_samples_", None),
                               n_features=getattr(self, "n_features_in_", None)):
            return self.forward(X, use_inference_mode=True, return_logits=return_logits,
                                return_raw_logits=return_raw_logits)

@lru_cache(maxsize=2)
def caching_tabpfn_classifier(reuse_model=False):
    installed = version("tabpfn")
    if installed != SUPPORTED_TABPFN_VERSION:
        raise RuntimeError(f"Validation cache requires tabpfn {SUPPORTED_TABPFN_VERSION}; "
                           f"found {installed}. Disable cache or validate this version first.")
    from tabpfn import TabPFNClassifier
    base = reusing_tabpfn_classifier() if reuse_model else TabPFNClassifier
    name = "CachingReusingTabPFNClassifier" if reuse_model else "CachingTabPFNClassifier"
    classifier = type(name, (ValidationCacheMixin, base), {"__module__": __name__})
    globals()[name] = classifier
    return classifier
