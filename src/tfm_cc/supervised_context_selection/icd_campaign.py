"""Resumable percentage and per-class budget ICD campaigns."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from tfm_cc.synthetic_context_generation.differentiable_models import (
    build_differentiable_context_model,
)
from tfm_cc.synthetic_context_generation.icd import (
    ICDContextOptimizer,
    balanced_random_initialization,
)
from tfm_cc.supervised_context_selection.campaign import (
    atomic_json,
    environment_manifest,
    file_sha256,
    resolve_checkpoint,
)
from tfm_cc.supervised_context_selection.evaluators import (
    context_classification_metrics, evaluation_execution_metadata,
)
from tfm_cc.supervised_context_selection.synthetic_campaign import (
    DEFAULT_PERCENTAGES,
    SUPPORTED_EVALUATORS,
    _atomic_npz,
    _final_evaluator,
    _same_json,
    _write_csv,
    synthetic_feature_constraints,
)


SUPPORTED_GRADIENT_BACKENDS = ("tabpfn", "tabdpt", "tabfm")


@dataclass(frozen=True)
class ICDBudget:
    requested_percentage: float | None
    rows_per_class: int
    rows: int
    effective_percentage: float
    class_multiplier: int | None = None

    @property
    def label(self):
        if self.class_multiplier is not None:
            return f"{self.class_multiplier}C"
        return f"pct_{f'{self.requested_percentage:g}'.replace('.', 'p')}"


def resolve_icd_budgets(n_train, n_classes, percentages=DEFAULT_PERCENTAGES, class_multipliers=()):
    """Resolve one budget mode to equal-per-class ICD context sizes."""
    n_train, n_classes = int(n_train), int(n_classes)
    if not 1 < n_classes <= n_train:
        raise ValueError("training must contain at least two classes.")
    if bool(percentages) == bool(class_multipliers):
        raise ValueError("Specify exactly one of percentages or class_multipliers.")
    budgets = []
    for multiplier in class_multipliers:
        if isinstance(multiplier, bool) or int(multiplier) != multiplier or multiplier < 1:
            raise ValueError("class_multipliers must be positive integers.")
        rows_per_class = int(multiplier)
        rows = rows_per_class * n_classes
        budgets.append(ICDBudget(None, rows_per_class, rows, 100 * rows / n_train, rows_per_class))
    for percentage in percentages:
        percentage = float(percentage)
        if not math.isfinite(percentage) or not 0 < percentage <= 100:
            raise ValueError("percentages must lie in (0, 100].")
        target = max(n_classes, math.ceil(n_train * percentage / 100.0))
        rows_per_class = math.ceil(target / n_classes)
        rows = rows_per_class * n_classes
        budgets.append(ICDBudget(percentage, rows_per_class, rows, 100 * rows / n_train))
    return tuple(budgets)


@dataclass(frozen=True)
class ICDCampaignConfig:
    percentages: tuple = DEFAULT_PERCENTAGES
    budget_denominator: str = "outer_train"
    class_multipliers: tuple = ()
    seed: int = 0
    gradient_backend: str = "tabdpt"
    epochs: int = 100
    batch_size: int = 128
    validation_batch_size: int = 4096
    learning_rate: float = 1.0e-2
    patience: int | None = None
    gradient_model: dict = field(
        default_factory=lambda: {"device": "cuda", "model_weight_path": None}
    )
    evaluators: tuple = ("tabdpt",)
    evaluation_models: dict = field(
        default_factory=lambda: {
            "tabpfn": {"device": "cuda", "n_estimators": 8, "model_version": "3",
                       "prediction_batch_size": 4096},
            "tabfm": {
                "device": "cuda",
                "n_estimators": 8,
                "backend": "pytorch",
                "model_use_cache": True,
                "prediction_batch_size": 4096,
            },
            "tabdpt": {
                "device": "cuda",
                "n_ensembles": 8,
                "context_size": None,
                "batch_size": 4096,
                "context_reduction": "subsample",
                "use_flash": False,
                "compile": False,
            },
        }
    )
    evaluate_initial: bool = True
    evaluate_full: bool = True

    def __post_init__(self):
        if self.budget_denominator not in {"outer_train", "inner_train"}:
            raise ValueError("budget_denominator must be outer_train or inner_train.")
        backend = str(self.gradient_backend).lower()
        percentages = tuple(float(value) for value in self.percentages)
        class_multipliers = tuple(self.class_multipliers)
        evaluators = tuple(str(value).lower() for value in self.evaluators)
        if backend not in SUPPORTED_GRADIENT_BACKENDS:
            raise ValueError(f"gradient_backend must be one of {SUPPORTED_GRADIENT_BACKENDS}.")
        if self.epochs < 1 or self.batch_size < 1 or self.validation_batch_size < 1:
            raise ValueError("epochs, batch_size and validation_batch_size must be positive.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if len(set(evaluators)) != len(evaluators) or any(
            value not in SUPPORTED_EVALUATORS for value in evaluators
        ):
            raise ValueError(f"evaluators must be unique values from {SUPPORTED_EVALUATORS}.")
        if len(set(percentages)) != len(percentages) or len(set(class_multipliers)) != len(class_multipliers):
            raise ValueError("Budgets must be unique.")
        resolve_icd_budgets(2, 2, percentages, class_multipliers)
        object.__setattr__(self, "gradient_backend", backend)
        object.__setattr__(self, "percentages", percentages)
        object.__setattr__(self, "class_multipliers", tuple(int(value) for value in class_multipliers))
        object.__setattr__(self, "evaluators", evaluators)


def _identity(data, config, environment, checkpoint):
    return {
        "protocol_version": 1,
        "protocol": "ICD: frozen model CE training, validation-AUC checkpointing",
        "paper": "Ma et al. (2024), arXiv:2402.06971",
        "config": asdict(config),
        "budget_denominator": config.budget_denominator,
        "budget_reference_rows": (len(data.train_indices) + len(data.validation_indices)
                                  if config.budget_denominator == "outer_train" else len(data.train_indices)),
        "context_source_pool": "inner_train",
        "dataset": data.metadata,
        "train_indices": data.train_indices.tolist(),
        "validation_indices": data.validation_indices.tolist(),
        "test_indices": data.test_indices.tolist(),
        "environment": environment,
        "gradient_checkpoint": checkpoint,
    }


def run_icd_campaign_split(
    data,
    config,
    output,
    *,
    resume=False,
    environment=None,
    checkpoint=None,
    gradient_model_factory=None,
    final_evaluator_factory=None,
):
    """Optimize ICD contexts, then evaluate them once on untouched test rows."""
    if not isinstance(config, ICDCampaignConfig):
        raise TypeError("config must be ICDCampaignConfig.")
    environment = environment or environment_manifest()
    model_config = dict(config.gradient_model)
    if config.gradient_backend == "tabdpt" and checkpoint is None and gradient_model_factory is None:
        checkpoint = resolve_checkpoint(model_config)
    if checkpoint is not None:
        model_config["model_weight_path"] = checkpoint["path"]

    identity = _identity(data, config, environment, checkpoint)
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    directory = Path(output) / run_id
    context_dir = directory / "contexts"
    search_dir = directory / "optimization"
    evaluation_dir = directory / "evaluations"
    for path in (context_dir, search_dir, evaluation_dir):
        path.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        if not _same_json(json.loads(manifest_path.read_text()), identity):
            raise ValueError(f"run identity collision at {directory}.")
    else:
        atomic_json(manifest_path, identity)

    X_train, y_train = data.subset(data.train_indices)
    X_validation, y_validation = data.subset(data.validation_indices)
    classes = np.unique(y_train)
    n_reference = (len(y_train) + len(y_validation)
                   if config.budget_denominator == "outer_train" else len(y_train))
    budgets = resolve_icd_budgets(n_reference, len(classes), config.percentages, config.class_multipliers)
    low, high, grid = synthetic_feature_constraints(data.metadata, X_train.shape[1])
    categorical_mask = grid > 0
    optimization_rows = []

    for budget in budgets:
        unit_path = search_dir / f"{budget.label}.json"
        context_path = context_dir / f"{budget.label}.npz"
        if unit_path.exists() and context_path.exists():
            unit = json.loads(unit_path.read_text())
            if unit.get("status") != "complete" or file_sha256(context_path) != unit.get("context_sha256"):
                raise ValueError(f"incomplete or corrupt optimization unit: {unit_path}")
            if not resume:
                raise FileExistsError(f"completed optimization exists: {unit_path}; use resume.")
            optimization_rows.append(unit)
            continue
        lock = search_dir / f"{budget.label}.running"
        with lock.open("x") as stream:
            stream.write(str(time.time()))
        try:
            X_initial, y_context, initial_indices = balanced_random_initialization(
                X_train,
                y_train,
                budget.rows_per_class,
                random_state=config.seed,
            )
            factory = gradient_model_factory or build_differentiable_context_model

            def build_model():
                return factory(
                    config.gradient_backend,
                    categorical_indices=data.metadata.get("categorical_indices", ()),
                    **model_config,
                )

            optimizer = ICDContextOptimizer(
                build_model,
                epochs=config.epochs,
                batch_size=config.batch_size,
                validation_batch_size=config.validation_batch_size,
                learning_rate=config.learning_rate,
                bounds=(low, high),
                categorical_mask=categorical_mask,
                device=model_config.get("device", "cuda"),
                random_state=config.seed,
                patience=config.patience,
            )
            started = time.perf_counter()
            result = optimizer.optimize(
                X_initial,
                y_context,
                X_train,
                y_train,
                X_validation,
                y_validation,
            )
            elapsed = time.perf_counter() - started
            _atomic_npz(
                context_path,
                X_initial=X_initial,
                y_context=y_context,
                initial_train_indices=data.train_indices[initial_indices],
                X_context=result.X_context,
                training_loss=np.asarray(result.metadata["training_loss"]),
                validation_auc=np.asarray(result.metadata["validation_auc"]),
                gradient_norms=np.asarray(result.metadata["gradient_norms"]),
            )
            unit = {
                "status": "complete",
                "requested_percentage": budget.requested_percentage,
                "class_multiplier": budget.class_multiplier,
                "effective_percentage": budget.effective_percentage,
                "rows_per_class": budget.rows_per_class,
                "budget": budget.rows,
                "gradient_backend": config.gradient_backend,
                "best_epoch": result.metadata["best_epoch"],
                "best_validation_auc": result.metadata["best_validation_auc"],
                "epochs_completed": result.metadata["epochs_completed"],
                **{key: result.metadata[key] for key in (
                    "validation_kv_cache", "validation_cache_builds", "validation_cache_batches",
                    "objective", "selection_metric", "epoch_limit", "patience", "stop_reason",
                    "stale_epochs", "actual_gradient_n_estimators", "nonfinite_gradient_elements",
                    "restored_feature_elements")},
                "optimization_seconds": elapsed,
                "context_file": str(context_path.relative_to(directory)),
                "context_sha256": file_sha256(context_path),
            }
            atomic_json(unit_path, unit)
            optimization_rows.append(unit)
        except Exception as error:
            atomic_json(
                search_dir / f"{budget.label}.failure.json",
                {"status": "failed", "type": type(error).__name__, "message": str(error)},
            )
            raise
        finally:
            lock.unlink(missing_ok=True)
    _write_csv(directory / "optimization_results.csv", optimization_rows)

    X_test, y_test = data.subset(data.test_indices)
    contexts = []
    for budget in budgets:
        arrays = np.load(context_dir / f"{budget.label}.npz", allow_pickle=False)
        contexts.append((budget, "icd", arrays["X_context"], arrays["y_context"]))
        if config.evaluate_initial:
            contexts.append((budget, "initial", arrays["X_initial"], arrays["y_context"]))
    if config.evaluate_full:
        contexts.append((None, "full", X_train, y_train))

    evaluation_rows = []
    for backend in config.evaluators:
        model = dict(config.evaluation_models.get(backend, {}))
        evaluation_checkpoint = checkpoint if backend == "tabdpt" else None
        if backend == "tabdpt" and evaluation_checkpoint is None and final_evaluator_factory is None:
            evaluation_checkpoint = resolve_checkpoint(model)
        if evaluation_checkpoint is not None:
            model.setdefault("model_weight_path", evaluation_checkpoint["path"])
        backend_dir = evaluation_dir / backend
        backend_dir.mkdir(exist_ok=True)
        factory = final_evaluator_factory or _final_evaluator
        evaluator = factory(backend, X_test, y_test, model, data.metadata)
        for budget, method, X_context, y_context in contexts:
            label = "full" if budget is None else budget.label
            unit_path = backend_dir / f"{label}_{method}.json"
            probability_path = backend_dir / f"{label}_{method}_probabilities.npz"
            if unit_path.exists() and probability_path.exists() and resume:
                unit = json.loads(unit_path.read_text())
                if file_sha256(probability_path) != unit.get("probabilities_sha256"):
                    raise ValueError(f"corrupt evaluation unit: {unit_path}")
                evaluation_rows.append(unit)
                continue
            started = time.perf_counter()
            metrics, probabilities = context_classification_metrics(
                evaluator, X_context, y_context
            )
            elapsed = time.perf_counter() - started
            _atomic_npz(probability_path, probabilities=probabilities, y_test=y_test)
            unit = {
                "status": "complete",
                "evaluator": backend,
                "method": method,
                "requested_percentage": None if budget is None else budget.requested_percentage,
                "class_multiplier": None if budget is None else budget.class_multiplier,
                "effective_percentage": None if budget is None else budget.effective_percentage,
                "budget": len(y_context),
                **evaluation_execution_metadata(backend, model),
                **metrics,
                "evaluation_seconds": elapsed,
                "actual_test_n_estimators": getattr(getattr(evaluator, "_classifier", None), "n_estimators_", None),
                "probabilities_sha256": file_sha256(probability_path),
            }
            atomic_json(unit_path, unit)
            evaluation_rows.append(unit)
    _write_csv(directory / "evaluation_results.csv", evaluation_rows)
    result = {
        "run_id": run_id,
        "status": "complete",
        "directory": str(directory),
        "dataset": data.metadata,
        "config": asdict(config),
        "optimization_rows": optimization_rows,
        "evaluation_rows": evaluation_rows,
    }
    atomic_json(directory / "result.json", result)
    return result
