"""Reusable budget campaigns with auditable, atomic per-split artifacts."""

from dataclasses import asdict, dataclass, field, replace
from importlib.metadata import distributions, version
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
from tfm_cc.data.artifacts import atomic_json, file_sha256

from tfm_cc.SSMA.prototype_selection import budget_select
from .baselines import stratified_random_context
from .heuristics import ratio_stratified_context
from .evaluators import OneNNEvaluator, TabDPTEvaluator, TabPFNEvaluator, context_classification_metrics


@dataclass(frozen=True)
class CampaignConfig:
    backend: str = "tabdpt"
    selection_backend: str = "tabdpt"
    metric: str = "auc"
    budgets: tuple = (16, 32)
    seed: int = 0
    steps: int = 100
    population_size: int = 20
    local_search_attempts: int = 8
    patience: int = 60
    model: dict = field(default_factory=lambda: {"device": "cuda", "n_ensembles": 1,
                                               "context_size": None, "batch_size": 256})

    def __post_init__(self):
        if self.backend not in {"tabdpt", "tabpfn", "onenn"} or self.selection_backend not in {"tabdpt", "tabpfn", "onenn"}:
            raise ValueError("Unknown backend.")
        if self.metric not in {"acc", "auc"}:
            raise ValueError("Campaign metric must be acc or auc.")
        if (self.steps < 0 or self.population_size < 2 or self.local_search_attempts < 0
                or self.patience < 1 or not self.budgets
                or any(int(b) != b or b < 1 for b in self.budgets)
                or len(set(self.budgets)) != len(self.budgets)):
            raise ValueError("Invalid or duplicate budgets/search settings.")


def evaluator(backend, X, y, config):
    if backend == "onenn":
        return OneNNEvaluator(X, y, metric=config.metric)
    if backend == "tabdpt":
        return TabDPTEvaluator(X, y, metric=config.metric, **config.model)
    return TabPFNEvaluator(X, y, metric=config.metric, device=config.model.get("device", "cuda"))


def resolve_checkpoint(model):
    """Resolve weights without allocating a GPU model; pin their content identity."""
    if version("tabdpt") != "1.2.0":
        raise RuntimeError("This adapter requires tabdpt==1.2.0 (TabDPT-Turbo). Run uv sync --frozen.")
    from tabdpt.estimator import TabDPTEstimator
    path = Path(model.get("model_weight_path") or TabDPTEstimator.download_weights()).resolve()
    return {"path": str(path), "sha256": file_sha256(path), "package_version": "1.2.0"}


def environment_manifest():
    root = Path(__file__).resolve().parents[3]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()
    try:
        if not (root / ".git").exists():
            raise FileNotFoundError("Standalone source")
        commit = git("rev-parse", "HEAD")
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
        manifest_path = root / "MANIFEST.json"
        if manifest_path.is_file():
            commit = json.loads(manifest_path.read_text()).get("commit")
    source = hashlib.sha256()
    for path in sorted((root / "src/tfm_cc").rglob("*.py")):
        source.update(str(path.relative_to(root)).encode())
        source.update(path.read_bytes())
    manifest = dict(python=platform.python_version(), platform=platform.platform(),
                    git_commit=commit, git_dirty=dirty, source_sha256=source.hexdigest(),
                    packages={d.metadata["Name"]: d.version for d in distributions() if d.metadata["Name"]})
    import torch
    manifest["torch_cuda"] = torch.version.cuda
    manifest["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return manifest


def run_campaign_split(data, config, output, *, resume=False, environment=None):
    """Run fixed-budget Isaac/Oroel memetic selection and matched controls.

    All contexts come from inner train, including the full-context control.
    Validation is used only for selection. Test is scored after selection ends.
    Completion is committed by result.json after context/split arrays are saved.
    """
    environment = environment or environment_manifest()
    checkpoint = None
    if "tabdpt" in {config.backend, config.selection_backend}:
        checkpoint = resolve_checkpoint(config.model)
        config = replace(config, model={**config.model, "model_weight_path": checkpoint["path"]})
    n_train = len(data.train_indices)
    n_classes = len(np.unique(data.y[data.train_indices]))
    if any(not n_classes <= b <= n_train for b in config.budgets):
        raise ValueError(f"Budgets must be between class count {n_classes} and train size {n_train}.")
    identity = dict(config=asdict(config), dataset=data.metadata, environment=environment,
                    train=data.train_indices.tolist(), validation=data.validation_indices.tolist(),
                    test=data.test_indices.tolist(), checkpoint=checkpoint, protocol_version=1)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    directory = Path(output) / key
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if not resume:
            raise FileExistsError(f"Completed result exists: {directory}; use --resume.")
        if file_sha256(directory / "contexts.npz") != existing["contexts_sha256"]:
            raise ValueError("Saved contexts failed integrity verification.")
        return existing
    lock = directory / "running.lock"
    with lock.open("x") as stream:
        stream.write(str(time.time()))
    try:
        atomic_json(directory / "manifest.json", identity)
        X_train, y_train = data.subset(data.train_indices)
        search = evaluator(config.selection_backend, *data.subset(data.validation_indices), config)
        test = evaluator(config.backend, *data.subset(data.test_indices), config)
        arrays = dict(train_indices=data.train_indices, validation_indices=data.validation_indices,
                      test_indices=data.test_indices)
        rows = []
        contexts = []
        for budget in config.budgets:
            started = time.perf_counter()
            X, y, indices = budget_select(
                X_train, y_train, search, budget, pop_size=config.population_size,
                steps=config.steps, patience=config.patience,
                ls_attempts=config.local_search_attempts, random_state=config.seed,
            )
            contexts.append(("ssma", budget, X, y, indices, time.perf_counter() - started))
            started = time.perf_counter()
            X, y, indices = stratified_random_context(X_train, y_train, budget, random_state=config.seed)
            contexts.append(("random_class_covering", budget, X, y, indices, time.perf_counter() - started))
            started = time.perf_counter()
            labels, counts = np.unique(y_train, return_counts=True)
            ratios = dict(zip(labels, counts / counts.sum()))
            X, y, indices = ratio_stratified_context(X_train, y_train, budget, ratios, random_state=config.seed)
            contexts.append(("stratified", budget, X, y, indices, time.perf_counter() - started))
        contexts.append(("full", n_train, X_train, y_train, np.arange(n_train), 0.0))
        # No test queries occur until all selection is complete.
        for method, budget, X, y, indices, selection_seconds in contexts:
            started = time.perf_counter()
            metrics, probabilities = context_classification_metrics(test, X, y)
            score = metrics["accuracy" if config.metric == "acc" else "auc"]
            if not np.isfinite(score):
                raise ValueError("Nonfinite held-out score.")
            label = f"{method}_{budget}"
            arrays[label + "_indices"] = data.train_indices[indices]
            arrays[label + "_X"] = X
            arrays[label + "_y"] = y
            arrays[label + "_test_probabilities"] = probabilities
            cap = config.model.get("context_size") if config.backend == "tabdpt" else None
            rows.append(dict(method=method, budget=int(budget), n_selected=len(y),
                             effective_context_size=min(len(y), cap) if cap else len(y),
                             metric=config.metric, test_score=score, **metrics,
                             selection_seconds=selection_seconds,
                             evaluation_seconds=time.perf_counter() - started))

        with (directory / "contexts.npz.tmp").open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        (directory / "contexts.npz.tmp").replace(directory / "contexts.npz")
        result = dict(run_id=key, status="complete", dataset=data.metadata, config=asdict(config),
                      rows=rows, checkpoint=checkpoint,
                      contexts_sha256=file_sha256(directory / "contexts.npz"))
        atomic_json(result_path, result)
        return result
    except Exception as error:
        atomic_json(directory / "failure.json", {"status": "failed", "type": type(error).__name__,
                                               "message": str(error)})
        raise
    finally:
        lock.unlink()
