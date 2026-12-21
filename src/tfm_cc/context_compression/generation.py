"""Opaque method execution: raw data and configuration in, portable contexts out."""
from dataclasses import replace
from pathlib import Path
import time
import numpy as np
from .api import CompressionResult, make_compressor
from .artifacts import ContextSource, save_context, input_fingerprint, _name, _context_training_features
from tfm_cc.supervised_context_selection.campaign import atomic_json


def create_contexts(request, methods, *, output=None, provenance=None):
    """Run producers once, without test data; accept built-ins or compressor objects.

    Mapping values are built-in options or objects implementing compress(request).
    Names identify experimental variants, not just algorithm families.
    """
    if not methods:
        raise ValueError("Select at least one context producer")
    producers = []
    for name, specification in methods.items():
        _name(name)
        producer = (make_compressor(specification["method"], **specification.get("options", {}))
                    if isinstance(specification, dict) and "method" in specification else
                    make_compressor(name, **specification) if isinstance(specification, dict) else specification)
        if not callable(getattr(producer, "compress", None)):
            raise TypeError(f"Producer {name!r} must implement compress(request)")
        producers.append((name, specification, producer))
    directory = Path(output) if output is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=False)
    split_hash = input_fingerprint(X_train=request.X_train, y_train=request.y_train,
        X_validation=request.X_validation, y_validation=request.y_validation)
    sources = []
    for name, specification, producer in producers:
        started = time.perf_counter()
        context = producer.compress(replace(request))
        if not isinstance(context, CompressionResult):
            raise TypeError("compress must return CompressionResult")
        if context.X_context.shape[1] != request.X_train.shape[1] or context.requested_rows != request.budget:
            raise ValueError("Producer changed feature space or requested budget")
        if context.source_indices is not None:
            indices = context.source_indices
            if (np.any(indices >= len(request.y_train))
                    or not np.array_equal(context.X_context, _context_training_features(request, context)[indices])
                    or not np.array_equal(context.y_context, request.y_train[indices])):
                raise ValueError("Source indices do not identify the returned training rows")
        source = ContextSource(name, context, np.unique(request.y_train), dict(
            protocol=provenance or {}, split_sha256=split_hash, seed=request.seed,
            data_metadata=getattr(request, "data_metadata", {}),
            options=specification if isinstance(specification, dict) else None,
            compression_seconds=time.perf_counter() - started))
        sources.append(source)
        if directory is not None:
            save_context(source, directory / name)
    if directory is not None:
        atomic_json(directory / "sources.json", [source.name for source in sources])
    return sources
