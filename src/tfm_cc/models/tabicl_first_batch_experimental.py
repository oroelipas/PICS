"""Experimental first-query/cache fusion for TabICL 2.1.1; not a production adapter."""
from collections import OrderedDict
from importlib.metadata import version
import numpy as np
import torch
from tabicl._model.kv_cache import TabICLCache
from .tabicl_evaluator import PersistentTabICLClassifier

class FusedFirstBatchTabICL(PersistentTabICLClassifier):
    """Defer context KV until first predict, then capture output and caches together."""
    def set_prediction_rows(self, rows, batch_size=4096):
        """Specify the complete prediction set before each fit."""
        if rows < 1 or batch_size < 1:
            raise ValueError('Prediction row count and batch size must be positive')
        self._prediction_rows = int(rows)
        self._prediction_batch_size = int(batch_size)

    def fit(self, X, y):
        if version('tabicl') != '2.1.1':
            raise RuntimeError('Experimental fusion requires tabicl 2.1.1')
        self.kv_cache = False
        super().fit(X, y)
        self.kv_cache = True
        rows = getattr(self, '_prediction_rows', None)
        self._fused_pending = rows is None or rows > getattr(self, '_prediction_batch_size', 4096)
        self.last_prediction_strategy_ = 'fused_kv' if self._fused_pending else 'direct'
        return self

    def predict_proba(self, X):
        if not self._fused_pending:
            return super().predict_proba(X)
        # The ordinary classifier has special handling for all-NaN features;
        # leave that unvalidated case on its existing, uncached path.
        raw = np.asarray(X)
        if np.issubdtype(raw.dtype, np.number) and np.isnan(raw).all(axis=0).any():
            self.cache_mode_ = "kv"
            self._build_kv_cache()
            self._fused_pending = False
            return super().predict_proba(X)
        encoded = self.X_encoder_.transform(X)
        train = self.ensemble_generator_.transform(X=None, mode='train')
        test = self.ensemble_generator_.transform(encoded, mode='test')
        caches, first = OrderedDict(), []
        for norm_method, (xs, ys) in train.items():
            xt = test[norm_method][0]
            size = self.batch_size or xs.shape[0]
            outputs, partial_caches = [], []
            for start in range(0, len(xs), size):
                x_train = torch.from_numpy(xs[start:start+size]).float().to(self.device_)
                y_train = torch.from_numpy(ys[start:start+size]).float().to(self.device_)
                x_test = torch.from_numpy(xt[start:start+size]).float().to(self.device_)
                with torch.no_grad():
                    out = self.model_.forward_with_cache(X_train=x_train, y_train=y_train, X_test=x_test,
                        use_cache=False, store_cache=True, cache_mode='kv',
                        return_logits=bool(self.average_logits), softmax_temperature=self.softmax_temperature,
                        inference_config=self.inference_config_)
                outputs.append(out.float().cpu().numpy())
                partial_caches.append(self.model_._cache)
                self.model_.clear_cache()
            first.append(np.concatenate(outputs, axis=0))
            caches[norm_method] = TabICLCache.concat(partial_caches)
        self.model_kv_cache_ = caches
        self.cache_mode_ = 'kv'
        # Match native classifier aggregation without re-encoding or re-transforming X.
        outputs = np.concatenate(first, axis=0)
        shuffles = [shuffle for group in self.ensemble_generator_.class_shuffles_.values() for shuffle in group]
        if len(shuffles) != len(outputs) or not shuffles:
            raise RuntimeError('Unexpected ensemble output count')
        average = np.zeros_like(outputs[0])
        for output, shuffle in zip(outputs, shuffles):
            average += output[..., shuffle]
        average /= len(shuffles)
        if self.average_logits:
            average = self.softmax(average, axis=-1, temperature=self.softmax_temperature)
        self._fused_pending = False
        return average / average.sum(axis=1, keepdims=True)
