import os
import random
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np


GLOBAL_SEED = 42


@dataclass(frozen=True)
class ArrayFingerprint:
    """Portable summary used to compare processed arrays across environments."""

    shape: tuple[int, ...]
    mean: float
    std: float
    digest: str
    algorithm: str
    decimals: int

    def to_dict(self):
        return asdict(self)


def seed_everything(seed: int = GLOBAL_SEED) -> None:
    import torch

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def _canonical_rounded_array(array, decimals):
    decimals = int(decimals)
    if decimals < 0:
        raise ValueError("decimals cannot be negative")
    canonical = np.asarray(array, dtype="<f8")
    if canonical.size == 0 or not np.all(np.isfinite(canonical)):
        raise ValueError("array must be non-empty and contain only finite values")
    canonical = np.ascontiguousarray(np.round(canonical, decimals=decimals))
    canonical[canonical == 0.0] = 0.0
    return canonical


def fingerprint(array, decimals=4):
    """Return the historical rounded-float64 MD5 fingerprint."""
    canonical = _canonical_rounded_array(array, decimals)
    return hashlib.md5(canonical.tobytes()).hexdigest()


def array_fingerprint(array, *, decimals=4, algorithm="sha256"):
    """Build a shape-aware, portable fingerprint for a numeric array."""
    canonical = _canonical_rounded_array(array, decimals)
    try:
        digest = hashlib.new(algorithm)
    except ValueError as error:
        raise ValueError(f"unsupported hash algorithm: {algorithm!r}") from error
    header = json.dumps(
        {"shape": canonical.shape, "dtype": "float64-le", "decimals": int(decimals)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    digest.update(header)
    digest.update(b"\0")
    digest.update(canonical.tobytes(order="C"))
    return ArrayFingerprint(
        shape=tuple(int(value) for value in canonical.shape),
        mean=float(canonical.mean()),
        std=float(canonical.std()),
        digest=digest.hexdigest(),
        algorithm=str(algorithm),
        decimals=int(decimals),
    )


def compare_array_fingerprints(expected, actual):
    """Return differing fingerprint fields; an empty mapping means equality."""
    if not isinstance(expected, ArrayFingerprint) or not isinstance(actual, ArrayFingerprint):
        raise TypeError("expected and actual must be ArrayFingerprint instances")
    return {
        field: (getattr(expected, field), getattr(actual, field))
        for field in ArrayFingerprint.__dataclass_fields__
        if getattr(expected, field) != getattr(actual, field)
    }
