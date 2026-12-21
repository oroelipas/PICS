"""Portable context artifacts and atomic publication; no algorithm orchestration."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import re
import numpy as np
from .api import CompressionResult
from .preprocessing import FeaturePreparation
from tfm_cc.data.artifacts import atomic_json, file_sha256


def _name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Unsafe or empty identifier: {value!r}")
    return value


def array_fingerprint(**arrays):
    """Include dtype, shape, order and values; reject nonportable object arrays."""
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        value = np.asarray(value)
        if value.dtype.hasobject:
            raise ValueError("Object arrays are not portable context artifacts")
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    return digest.hexdigest()


def input_fingerprint(**arrays):
    """Hash raw numeric/mixed inputs and missingness without fitting any transform."""
    import pandas as pd
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        digest.update(name.encode())
        if value is None:
            digest.update(b"none")
            continue
        frame = pd.DataFrame(value)
        digest.update(json.dumps([frame.shape, [str(t) for t in frame.dtypes], [str(c) for c in frame.columns]]).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def _context_training_features(request, context):
    state = context.metadata.get("query_transform")
    if state:
        return FeaturePreparation.from_state(state).transform(request.X_train)
    return np.asarray(request.X_train)


@dataclass(frozen=True)
class ContextSource:
    """A context plus producer identity; no optimizer or source model is required."""
    name: str
    context: CompressionResult
    classes: np.ndarray
    provenance: dict

    def __post_init__(self):
        _name(self.name)
        classes = np.array(self.classes, copy=True)
        if classes.ndim != 1 or len(classes) < 2 or not np.array_equal(classes, np.unique(classes)):
            raise ValueError("classes must be sorted unique training labels")
        if not np.isin(self.context.y_context, classes).all():
            raise ValueError("Context labels absent from training classes")
        classes.setflags(write=False)
        object.__setattr__(self, "classes", classes)


def save_context(source, directory):
    """Export any real/synthetic producer into the same hash-verified bundle."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    context = source.context
    path = directory / "context.npz"
    np.savez_compressed(path, X_context=context.X_context, y_context=context.y_context,
                        classes=source.classes,
                        source_indices=np.asarray([] if context.source_indices is None else context.source_indices, dtype=int))
    atomic_json(directory / "context.json", dict(schema_version=1, name=source.name,
        method=context.method, requested_rows=context.requested_rows,
        has_source_indices=context.source_indices is not None, metadata=context.metadata,
        provenance=source.provenance, context_sha256=file_sha256(path)))
    return directory


def load_context(directory):
    directory = Path(directory)
    record = json.loads((directory / "context.json").read_text())
    if record["schema_version"] != 1:
        raise ValueError("Unsupported context schema")
    path = directory / "context.npz"
    if file_sha256(path) != record["context_sha256"]:
        raise ValueError("Context SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as data:
        context = CompressionResult(data["X_context"], data["y_context"], record["method"],
            record["requested_rows"], data["source_indices"] if record["has_source_indices"] else None,
            record["metadata"])
        return ContextSource(record["name"], context, data["classes"], record["provenance"])


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)
