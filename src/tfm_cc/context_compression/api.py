"""Common data boundary for real-row selection and synthetic compression."""
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


def portable_labels(values):
    labels = np.array(values, copy=True)
    if labels.dtype.hasobject:
        flat = labels.ravel().tolist()
        if all(isinstance(value, str) for value in flat):
            return labels.astype(str)
        if all(isinstance(value, (int, float, bool)) for value in flat):
            return np.asarray(flat).reshape(labels.shape)
        raise ValueError("Class labels must be portable numeric or string scalars")
    return labels


@dataclass(frozen=True)
class CompressionRequest:
    X_train: np.ndarray
    y_train: np.ndarray
    budget: int
    X_validation: np.ndarray
    y_validation: np.ndarray
    seed: int = 0
    objective: object = None
    classifier_factory: object = None
    gradient_model_factory: object = None
    X_initial: object = None
    y_initial: object = None

    def __post_init__(self):
        for split in ("train", "validation"):
            X = np.array(getattr(self, f"X_{split}"), dtype=float, copy=True)
            y = portable_labels(getattr(self, f"y_{split}"))
            if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or not len(y):
                raise ValueError(f"Invalid {split} shapes or empty split")
            if not X.shape[1] or not np.isfinite(X).all():
                raise ValueError("Features must be nonempty and finite")
            X.setflags(write=False)
            y.setflags(write=False)
            object.__setattr__(self, f"X_{split}", X)
            object.__setattr__(self, f"y_{split}", y)
        if self.X_train.shape[1] != self.X_validation.shape[1]:
            raise ValueError("Feature counts differ")
        if not np.isin(self.y_validation, np.unique(self.y_train)).all():
            raise ValueError("Validation labels absent from training")
        if isinstance(self.budget, bool) or int(self.budget) != self.budget or not 1 <= self.budget <= len(self.y_train):
            raise ValueError("budget must be an integer in [1, training rows]")
        if (self.X_initial is None) != (self.y_initial is None):
            raise ValueError("Supply both initial features and labels")
        if self.X_initial is not None:
            X, y = np.array(self.X_initial, dtype=float, copy=True), np.array(self.y_initial, copy=True)
            if X.shape != (self.budget, self.X_train.shape[1]) or y.shape != (self.budget,) or not np.isfinite(X).all():
                raise ValueError("Initial context must match budget and features")
            if not np.isin(y, np.unique(self.y_train)).all():
                raise ValueError("Initial labels absent from training")
            X.setflags(write=False)
            y.setflags(write=False)
            object.__setattr__(self, "X_initial", X)
            object.__setattr__(self, "y_initial", y)


@dataclass(frozen=True)
class CompressionResult:
    X_context: np.ndarray
    y_context: np.ndarray
    method: str
    requested_rows: int
    source_indices: object = None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        X, y = np.array(self.X_context, dtype=float, copy=True), portable_labels(self.y_context)
        if X.ndim != 2 or y.ndim != 1 or not 0 < len(y) <= self.requested_rows or len(X) != len(y) or not np.isfinite(X).all():
            raise ValueError("Invalid compressed context")
        X.setflags(write=False)
        y.setflags(write=False)
        object.__setattr__(self, "X_context", X)
        object.__setattr__(self, "y_context", y)
        if self.source_indices is not None:
            indices = np.array(self.source_indices, dtype=int, copy=True)
            if indices.shape != y.shape or len(np.unique(indices)) != len(indices) or np.any(indices < 0):
                raise ValueError("Invalid source indices")
            indices.setflags(write=False)
            object.__setattr__(self, "source_indices", indices)


@runtime_checkable
class ContextCompressor(Protocol):
    def compress(self, request) -> CompressionResult: ...


def make_compressor(method, **options):
    """Load only the selected method; each implementation owns its internals."""
    from importlib import import_module
    name = method.lower().replace("-", "")
    registry = {"full": ("adapters", "FullContextCompressor"), "random": ("adapters", "RandomCompressor"), "pics": ("pics", "PICSCompressor"),
                "icd": ("adapters", "ICDCompressor"), "vipcop": ("vipcop", "VIPCOPCompressor")}
    if name not in registry:
        raise ValueError(f"Unknown compressor {method!r}; choose full, random, pics, icd, vipcop")
    module, factory = registry[name]
    return getattr(import_module(f".{module}", __package__), factory)(**options)


@dataclass(frozen=True)
class GenerationRequest:
    """Raw training data and experimental coordinates; algorithms own preparation.

    Optional validation data is available to methods that use it. This boundary
    deliberately contains no teacher, objective, initialization or model factory.
    """
    X_train: object
    y_train: np.ndarray
    budget: int
    seed: int = 0
    X_validation: object = None
    y_validation: object = None
    data_metadata: dict = field(default_factory=dict)
    train_indices: object = None

    def __post_init__(self):
        import pandas as pd
        import json
        metadata = json.loads(json.dumps(self.data_metadata, allow_nan=False))
        if not isinstance(metadata, dict):
            raise ValueError("data_metadata must be a JSON object")
        object.__setattr__(self, "data_metadata", metadata)
        X, y = pd.DataFrame(self.X_train).copy(deep=True), portable_labels(self.y_train)
        if y.ndim != 1 or len(X) != len(y) or not len(y) or not X.shape[1] or pd.isna(y).any():
            raise ValueError("Invalid raw training data")
        if isinstance(self.budget, bool) or int(self.budget) != self.budget or not 1 <= self.budget <= len(y):
            raise ValueError("Invalid row budget")
        if (self.X_validation is None) != (self.y_validation is None):
            raise ValueError("Supply both validation arrays or neither")
        y.setflags(write=False)
        object.__setattr__(self, "X_train", X)
        object.__setattr__(self, "y_train", y)
        if self.X_validation is not None:
            Xv, yv = pd.DataFrame(self.X_validation).copy(deep=True), portable_labels(self.y_validation)
            if Xv.shape[1] != X.shape[1] or yv.shape != (len(Xv),) or not len(yv) or not np.isin(yv, np.unique(y)).all():
                raise ValueError("Invalid validation data")
            yv.setflags(write=False)
            object.__setattr__(self, "X_validation", Xv)
            object.__setattr__(self, "y_validation", yv)
        if self.train_indices is not None:
            indices = np.array(self.train_indices, copy=True)
            if (indices.shape != (len(y),) or not np.issubdtype(indices.dtype, np.integer)
                    or np.any(indices < 0) or len(np.unique(indices)) != len(indices)):
                raise ValueError("Original train_indices must be unique nonnegative integers aligned with training rows")
            indices.setflags(write=False)
            object.__setattr__(self, "train_indices", indices)
