"""PICS-owned persistent OOF artifacts and process-safe single-writer publication."""
from contextlib import contextmanager
from functools import partial
import hashlib
import inspect
from importlib.metadata import version, PackageNotFoundError
import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from tfm_cc.context_compression.api import portable_labels
from tfm_cc.context_compression.artifacts import input_fingerprint
from tfm_cc.data.artifacts import file_sha256


def default_cache_root():
    override = os.environ.get("LUCOS_TEACHER_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    try:
        base = Path(__file__).resolve().parent
        common = subprocess.check_output(["git", "-C", str(base),
            "rev-parse", "--git-common-dir"], text=True, stderr=subprocess.DEVNULL).strip()
        common_path = Path(common)
        if not common_path.is_absolute():
            common_path = base / common_path
        return common_path.resolve().parent / "artifacts/cache/pics/teacher_probabilities"
    except (OSError, subprocess.CalledProcessError):
        return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "lucos/pics/teacher_probabilities"


def _canonical(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value.resolve())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _canonical(item) for key, item in value.items()}
    if callable(value):
        return callable_identity(value)
    raise ValueError("Custom teacher captures unsupported state; provide an explicit teacher_cache_identity")


def callable_identity(factory):
    if isinstance(factory, partial):
        return dict(callable=callable_identity(factory.func), args=_canonical(factory.args), kwargs=_canonical(factory.keywords))
    try:
        source = inspect.getsource(factory)
    except (OSError, TypeError):
        raise ValueError("Cannot fingerprint teacher factory; provide teacher_cache_identity") from None
    identity = dict(module=factory.__module__, name=factory.__qualname__,
                    source_sha256=hashlib.sha256(source.encode()).hexdigest())
    if inspect.isfunction(factory):
        identity["defaults"] = _canonical(factory.__defaults__)
        identity["kwdefaults"] = _canonical(factory.__kwdefaults__)
        identity["closure"] = {name: _canonical(cell.cell_contents) for name, cell in
                               zip(factory.__code__.co_freevars, factory.__closure__ or ())}
    return identity


def teacher_identity(backend, model, *, factory=None, preprocessing="native", explicit=None):
    packages = {}
    for package in ("numpy", "pandas", "scikit-learn", "torch", "tabpfn-client" if backend.startswith("tabpfn-api-") else backend):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    identity_model = {k: v for k, v in model.items() if k != "token_file"} if backend.startswith("tabpfn-api-") else model
    result = dict(backend=backend, model=_canonical(identity_model), preprocessing=preprocessing, packages=packages,
                  implementation_version="pics-oof-cache-v2")
    if explicit is not None:
        result["custom_teacher"] = _canonical(explicit)
    elif factory is not None:
        result["factory"] = callable_identity(factory)
    elif backend.startswith("tabpfn-api-"):
        from tfm_cc.context_compression.prior_labs import teacher_settings
        teacher_settings(backend, model)
        result["remote_model"] = dict(provider="Prior Labs", model_path=model["model_path"],
            checkpoint_verification="server-managed alias; exact checkpoint not exposed")
    else:
        if backend == "tabpfn":
            from tabpfn.model_loading import resolve_model_path, download_model
            from tabpfn.constants import ModelVersion
            version_name = "v" + str(model.get("model_version", "3"))
            paths, _, _, _ = resolve_model_path(None, "classifier", version=version_name)
            for path in paths:
                if not path.is_file():
                    status = download_model(path, version=ModelVersion(version_name), which="classifier", model_name=path.name)
                    if status != "ok":
                        raise RuntimeError("Cannot resolve teacher checkpoint for persistent probability identity")
        elif backend == "tabdpt":
            from tabdpt.estimator import TabDPTEstimator
            paths = [model.get("model_weight_path") or TabDPTEstimator.download_weights()]
        else:
            paths = [model.get("checkpoint_path")]
        if not paths or any(path is None or not Path(path).is_file() for path in paths):
            raise FileNotFoundError("Resolve and retain the teacher's local checkpoint before persistent inference")
        result["checkpoints"] = [dict(name=Path(path).name, sha256=file_sha256(path)) for path in paths]
    return result


@contextmanager
def cache_lock(directory):
    # POSIX advisory locks are released by the OS after crashes/Slurm termination.
    # Keep the lock inode: unlinking it could let a third writer bypass a waiter.
    import fcntl
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "teacher.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def cached_targets(compute, raw, y, indices, model, output=None, *, seed=0,
                   categorical_indices=(), preprocessing="legacy", environment=None,
                   classifier_factory=None, backend="tabpfn", descriptor=None, provenance=None):
    raw = pd.DataFrame(raw).reset_index(drop=True)
    y, indices = portable_labels(y), np.asarray(indices)
    descriptor = descriptor or teacher_identity(backend, model, factory=classifier_factory, preprocessing=preprocessing)
    identity = dict(protocol="pics_five_fold_oof_v2", seed=seed,
        training_sha256=input_fingerprint(X=raw, y=y, indices=indices),
        teacher=descriptor, categorical_indices=list(categorical_indices))
    # Environment, student settings, context budgets and search initialization are
    # provenance, not cache keys. Actual teacher dependencies are pinned above.
    key = hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    root = Path(output).expanduser().resolve() if output is not None else default_cache_root()
    with cache_lock(root / key):
        probabilities, evidence = compute(raw, y, indices, model, root, seed=seed, resume=True,
            categorical_indices=categorical_indices, preprocessing=preprocessing,
            environment=environment, classifier_factory=classifier_factory, _identity=identity)
        reference = register_source(root / key, provenance or {}, len(y))
        evidence["source_reference"] = reference
    evidence["cache_key"] = key
    evidence["persistent"] = True
    return probabilities, evidence


def register_source(directory, provenance, n_rows):
    """Append readable dataset/split provenance under the computation's lock.

    Separate references allow identical computations from several named datasets
    or official splits to share probabilities without losing any source identity.
    """
    from tfm_cc.context_compression.artifacts import atomic_npz, array_fingerprint
    from tfm_cc.data.artifacts import atomic_json
    metadata = json.loads(json.dumps(provenance.get("data_metadata", {}), allow_nan=False))
    original = provenance.get("original_train_indices")
    indices = np.arange(n_rows, dtype=np.int64) if original is None else np.asarray(original)
    if (indices.shape != (n_rows,) or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or len(np.unique(indices)) != len(indices)):
        raise ValueError("Invalid source row identity")
    indices = indices.astype(np.int64, copy=False)
    identity = dict(data_metadata=metadata, index_scope="local_training_order" if original is None else "original_dataset",
                    n_train_rows=n_rows, row_mapping_sha256=array_fingerprint(original_train_indices=indices))
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    refs = directory / "provenance"
    refs.mkdir(exist_ok=True)
    record_path, mapping_path = refs / f"{key}.json", refs / f"{key}.npz"
    if record_path.exists():
        record = json.loads(record_path.read_text())
        if record["identity"] != identity or record["mapping_sha256"] != file_sha256(mapping_path):
            raise ValueError("Corrupt teacher source provenance")
        with np.load(mapping_path, allow_pickle=False) as data:
            if not np.array_equal(data["original_train_indices"], indices):
                raise ValueError("Teacher source row mapping mismatch")
    else:
        atomic_npz(mapping_path, original_train_indices=indices, local_train_indices=np.arange(n_rows))
        record = dict(identity=identity, mapping_file=str(mapping_path.relative_to(directory)),
                      mapping_sha256=file_sha256(mapping_path))
        atomic_json(record_path, record)
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    reference = dict(file=str(record_path.relative_to(directory)), sha256=file_sha256(record_path),
                     data_metadata=metadata, index_scope=identity["index_scope"])
    references = manifest.setdefault("source_references", [])
    if reference not in references:
        references.append(reference)
        atomic_json(manifest_path, manifest)
    return reference
