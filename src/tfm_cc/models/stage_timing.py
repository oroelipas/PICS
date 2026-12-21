"""Opt-in synchronized wall timing; inclusive fit contains the KV build span.

Enabled automatically by the current TabPFNv3 OOF runner. Other entry points
can set LUCOS_STAGE_TIMING=1. No model inputs, predictions or RNG are changed.
"""
from contextvars import ContextVar
import os
import time

_FIT_TIMING = ContextVar('lucos_fit_timing', default=False)

def enabled():
    return os.environ.get('LUCOS_STAGE_TIMING') == '1'

def synchronise(classifier=None, *, device=None):
    if device is None:
        device = getattr(classifier, 'device', 'cpu')
    devices = device if isinstance(device, (list, tuple)) else [device]
    cuda = [d for d in devices if str(d).startswith('cuda') or str(d) == 'auto']
    if not cuda:
        return
    import torch
    if torch.cuda.is_available():
        for item in cuda:
            torch.cuda.synchronize(None if str(item) == 'auto' else item)

def _add(classifier, key, seconds, **extra):
    totals = getattr(classifier, '_lucos_stage_totals', None)
    if totals is None:
        totals = classifier._lucos_stage_totals = {}
    totals[key] = totals.get(key, 0.0) + float(seconds)
    for name, value in extra.items():
        totals[name] = totals.get(name, 0) + value

def snapshot(classifier):
    return dict(getattr(classifier, '_lucos_stage_totals', {}))

def difference(classifier, before):
    result = {key: value - before.get(key, 0) for key, value in snapshot(classifier).items()}
    result['prediction_batches'] = list(getattr(classifier, '_lucos_prediction_batches', []))
    if hasattr(classifier, 'last_prediction_strategy_'):
        result['prediction_strategy'] = classifier.last_prediction_strategy_
    return result

def fit(classifier, X, y):
    if not enabled():
        return classifier.fit(X, y)
    synchronise(classifier)
    classifier._lucos_prediction_batches = []
    token = _FIT_TIMING.set(True)
    started = time.perf_counter()
    try:
        result = classifier.fit(X, y)
        synchronise(classifier)
    finally:
        _FIT_TIMING.reset(token)
    elapsed = time.perf_counter() - started
    _add(classifier, 'fit_seconds', elapsed, fit_calls=1)
    kv = getattr(getattr(classifier, 'executor_', None), '_lucos_kv_build_timing', None)
    if kv is not None:
        _add(classifier, 'kv_build_seconds', kv['wall_seconds'],
             kv_build_calls=kv['calls'])
        _add(classifier, 'fit_non_kv_seconds', max(0.0, elapsed - kv['wall_seconds']))
    else:
        strategy = getattr(classifier, 'last_prediction_strategy_', None)
        if strategy in {'direct', 'fused_kv'}:
            _add(classifier, 'fit_non_kv_seconds', elapsed)
            _add(classifier, 'kv_build_calls', 0)
            if strategy == 'direct':
                _add(classifier, 'kv_build_seconds', 0)
        else:
            # Unavailable is not zero; consumers inspect this counter.
            _add(classifier, 'kv_unavailable_fits', 1)
    return result

def predict(classifier, X):
    if not enabled():
        return classifier.predict_proba(X)
    synchronise(classifier)
    executor = getattr(classifier, 'executor_', None)
    builds_before = getattr(executor, 'fused_builds', 0)
    started = time.perf_counter()
    result = classifier.predict_proba(X)
    synchronise(classifier)
    elapsed = time.perf_counter() - started
    _add(classifier, 'predict_seconds', elapsed, predict_calls=1, predicted_rows=len(X))
    builds_after = getattr(executor, 'fused_builds', 0)
    if builds_after > builds_before:
        _add(classifier, 'kv_build_calls', builds_after-builds_before)
        # This interval overlaps predict_seconds and cannot be split reliably.
        _add(classifier, 'fused_kv_first_batch_seconds', elapsed, fused_kv_first_batch_calls=1)
    # One row per public prediction batch; includes the first batch after fit.
    classifier._lucos_last_predict_timing = dict(seconds=elapsed, rows=len(X))
    batches = getattr(classifier, '_lucos_prediction_batches', None)
    if batches is None:
        batches = classifier._lucos_prediction_batches = []
    batches.append(dict(seconds=elapsed, rows=len(X), first_after_fit=not batches))
    return result

def native_engine(engine):
    """Instrument actual cache builds, not the constructor's CPU preprocessing.

    The span covers all per-estimator builds, including dispatch gaps. Their
    individual durations may overlap and must not be summed as wall time.
    A local subclass avoids mutating the installed dependency or its methods.
    """
    class TimedEngine(engine):
        def __init__(self, *args, **kwargs):
            self._lucos_build_spans = []
            super().__init__(*args, **kwargs)
            spans = self._lucos_build_spans
            self._lucos_kv_build_timing = dict(
                wall_seconds=max(s[1] for s in spans)-min(s[0] for s in spans) if spans else 0.0,
                calls=len(spans), estimator_seconds=[end-start for start, end in spans])

        def _build_cache(self, *args, **kwargs):
            synchronise(device=kwargs['device'])
            start = time.perf_counter()
            value = super()._build_cache(*args, **kwargs)
            synchronise(device=kwargs['device'])
            self._lucos_build_spans.append((start, time.perf_counter()))
            return value
    return TimedEngine
