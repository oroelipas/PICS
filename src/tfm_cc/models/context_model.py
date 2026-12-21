"""Model-independent lifetime and refit boundary for frozen context predictors."""
from contextlib import contextmanager, nullcontext
import random

import numpy as np
import torch


@contextmanager
def isolated_model_randomness(device="cpu"):
    """Model initialization must not advance a context optimizer's RNG stream.

    Serial use within one worker only: Python/NumPy/Torch global states are scoped.
    Explicit estimator random_state parameters still control model permutations.
    """
    device = torch.device(device)
    devices = ([device.index if device.index is not None else torch.cuda.current_device()]
               if device.type == 'cuda' else [])
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class ContextModelSession:
    """One lazy estimator per run, one fresh fitted context/session per candidate.

    Factories supply reusable estimators: fit must replace context/preprocessing/
    ensemble-dependent state while retaining immutable weights. Native backend
    adapters implement that contract; this owner has no backend-name branches.
    Create a new owner for a new model configuration, device, worker or run.
    """
    def __init__(self, factory):
        self.factory = factory
        self._classifier = None
        self._active = False
        self.closed = False
        self.build_count = 0
        self.fit_count = 0
        self.prediction_session_count = 0
        self.last_batch_stats = None

    def predict_contexts(self, X, y, queries, *, batch_size=4096, context_batch_size="auto",
                         device="cpu", require_batched=False):
        """Optional backend capability; return None when serial inference is needed.

        Inputs have shape (rows, contexts, features), (rows, contexts),
        (queries, contexts, features). The backend returns (classes, probabilities)
        per context. Immutable weights belong to this owner in either mode.
        """
        if self.closed or self._active:
            raise RuntimeError("Context model session is closed or active; concurrent/nested refits unsupported")
        self._active = True
        try:
            with isolated_model_randomness(device):
                if self._classifier is None:
                    self._classifier = self.factory()
                    self.build_count += 1
                predict = getattr(self._classifier, "predict_contexts_proba", None)
                if predict is None or not getattr(self._classifier, "supports_context_batching", True):
                    if require_batched:
                        raise ValueError("This model backend/configuration does not support batched contexts; TabPFNv3 on GPU requires explicit float32 or float64 inference_precision")
                    return None
                result = predict(X, y, queries, batch_size=batch_size,
                                 context_batch_size=context_batch_size)
                self.last_batch_stats = dict(getattr(self._classifier, "context_batching_stats_", {}))
                self.fit_count += self.last_batch_stats.get("fit_calls", X.shape[1])
                return result
        except BaseException:
            self._classifier = None
            raise
        finally:
            self._active = False

    @contextmanager
    def fitted_context(self, X, y, *, prediction_rows, device="cpu"):
        if self.closed:
            raise RuntimeError("Context model session is closed")
        if self._active:
            raise RuntimeError("Concurrent or nested context refits are not supported")
        self._active = True
        try:
            with isolated_model_randomness(device):
                if self._classifier is None:
                    self._classifier = self.factory()
                    self.build_count += 1
                classifier = self._classifier
                if hasattr(classifier, 'set_prediction_rows'):
                    classifier.set_prediction_rows(prediction_rows)
                classifier.fit(X, y)
                self.fit_count += 1
                has_session = hasattr(classifier, 'prediction_session')
                session = classifier.prediction_session() if has_session else nullcontext()
                with session:
                    self.prediction_session_count += int(has_session)
                    yield classifier
        except BaseException:
            # A failed fit/predict must never leave a partially fitted model usable.
            self._classifier = None
            raise
        finally:
            self._active = False

    def close(self):
        if self._active:
            raise RuntimeError("Cannot close an active context session")
        self._classifier = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *error):
        self.close()
