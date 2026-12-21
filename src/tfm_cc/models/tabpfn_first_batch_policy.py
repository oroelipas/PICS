"""TabPFN v3 direct one-batch and fused-KV multi-batch experimental policy."""
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from .tabpfn_model_reuse import reusing_tabpfn_classifier
from .tabpfn_first_batch_experimental import fused_tabpfn_classifier

class FirstBatchPolicyTabPFN:
    def __init__(self, *, batch_size, reuse_model, classifier_kwargs):
        self.batch_size = int(batch_size)
        if self.batch_size < 1:
            raise ValueError('Prediction batch size must be positive')
        self.reuse_model = bool(reuse_model)
        self.classifier_kwargs = dict(classifier_kwargs)
        self.device = self.classifier_kwargs.get('device', 'cpu')
        self._prediction_rows = None
        self._active = None
        self._strategy = None

    def set_prediction_rows(self, rows):
        if int(rows) < 1: raise ValueError('Prediction row count must be positive')
        self._prediction_rows = int(rows)

    def fit(self, X, y):
        strategy = 'direct' if self._prediction_rows is not None and self._prediction_rows <= self.batch_size else 'fused_kv'
        if strategy != self._strategy:
            if strategy == 'direct':
                cls = reusing_tabpfn_classifier() if self.reuse_model else TabPFNClassifier
                mode = 'fit_preprocessors'
            else:
                cls = fused_tabpfn_classifier(self.reuse_model)
                mode = 'fit_with_cache'
            self._active = cls.create_default_for_version(ModelVersion.V3, fit_mode=mode, **self.classifier_kwargs)
            self._strategy = strategy
        self._active.fit(X,y)
        self.last_prediction_strategy_ = strategy
        return self

    @property
    def classes_(self):
        return self._active.classes_

    @property
    def executor_(self):
        return self._active.executor_

    def predict_proba(self, X):
        return self._active.predict_proba(X)
