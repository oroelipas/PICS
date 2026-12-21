"""Dataset-level meta-feature extraction and cross-dataset partitions."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from tfm_cc.supervised_context_selection.heuristics import allocate_class_budget


DEFAULT_META_FEATURE_GROUPS = (
    "general",
    "statistical",
    "info-theory",
    "landmarking",
    "model-based",
)


def _validate_dataset(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError("X and y must be non-empty arrays with compatible shapes")
    if not np.all(np.isfinite(X)):
        raise ValueError("X must contain only finite values")
    return X, y


def stratified_meta_subsample(X, y, max_samples=2000, *, random_state=0):
    """Return an exact, class-covering subsample for meta-feature extraction."""
    X, y = _validate_dataset(X, y)
    max_samples = int(max_samples)
    classes = np.unique(y)
    if max_samples < len(classes):
        raise ValueError("max_samples must represent every class")
    size = min(max_samples, len(y))
    if size == len(y):
        indices = np.arange(len(y))
    else:
        allocation = allocate_class_budget(y, size)
        rng = np.random.default_rng(random_state)
        indices = np.concatenate(
            [
                rng.choice(np.flatnonzero(y == label), allocation[label], replace=False)
                for label in classes
            ]
        ).astype(int)
        indices.sort()
    return X[indices].copy(), y[indices].copy(), indices


def extract_dataset_meta_features(
    X,
    y,
    *,
    max_samples=2000,
    random_state=0,
    groups=DEFAULT_META_FEATURE_GROUPS,
    summaries=("mean", "sd"),
    mfe_factory=None,
):
    """Extract PyMFE-compatible features with optional dependency injection."""
    X_sample, y_sample, _ = stratified_meta_subsample(
        X, y, max_samples=max_samples, random_state=random_state
    )
    if mfe_factory is None:
        from pymfe.mfe import MFE

        mfe_factory = MFE
    extractor = mfe_factory(
        groups=list(groups),
        summary=list(summaries),
        suppress_warnings=True,
    )
    extractor.fit(X_sample.astype(float), y_sample)
    names, values = extractor.extract()
    names = list(names)
    values = list(values)
    if len(names) != len(values) or len(set(names)) != len(names):
        raise ValueError("meta-feature extractor returned inconsistent names and values")
    return {str(name): float(value) for name, value in zip(names, values)}


def dataset_summary(X, y):
    """Return the stable structural fields used to partition datasets."""
    X, y = _validate_dataset(X, y)
    return {
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(np.unique(y))),
    }


def balanced_dataset_partitions(dataset_summaries: Mapping, n_splits=5):
    """Assign datasets round-robin after sorting by class count and sample size."""
    n_splits = int(n_splits)
    if n_splits < 2:
        raise ValueError("n_splits must be at least two")
    if not dataset_summaries:
        raise ValueError("dataset_summaries cannot be empty")
    normalized = []
    for name, summary in dataset_summaries.items():
        try:
            n_classes = int(summary["n_classes"])
            n_samples = int(summary["n_samples"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("every summary needs integer n_classes and n_samples") from error
        if n_classes < 1 or n_samples < n_classes:
            raise ValueError("dataset summary counts are infeasible")
        normalized.append((str(name), n_classes, n_samples))
    normalized.sort(key=lambda row: (row[1], row[2], row[0]))
    return {name: index % n_splits for index, (name, _, _) in enumerate(normalized)}
