"""Resumable percentage- or class-budget SFLSDE campaigns and cross-model evaluation."""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from tfm_cc.pics.search import search_context
from tfm_cc.supervised_context_selection.campaign import (
    atomic_json,
    environment_manifest,
    file_sha256,
    resolve_checkpoint,
)
from tfm_cc.supervised_context_selection.evaluators import (
    TabDPTEvaluator,
    TabFMEvaluator,
    TabPFNEvaluator,
    context_classification_metrics,
    evaluation_model_identity,
    evaluation_execution_metadata,
)
from tfm_cc.supervised_context_selection.heuristics import (
    balanced_random_context, ratio_stratified_context,
)
from tfm_cc.supervised_context_selection.resource_monitor import classify_resource_failure
from tfm_cc.supervised_context_selection.warm_start import load_warm_start


from tfm_cc.context_compression.models import make_search_evaluator as _search_evaluator, make_evaluator as _final_evaluator


DEFAULT_PERCENTAGES = (1.0, 2.0, 4.0, 8.0, 16.0)
SUPPORTED_EVALUATORS = ("tabpfn", "tabfm", "tabdpt", "tabicl")
SUPPORTED_SEARCH_BACKENDS = ("tabdpt", "tabpfn", "tabicl")
SEARCH_BACKEND_LABELS = {
    "tabicl": "TabICLv2",
    "tabdpt": "TabDPT-Turbo",
    "tabpfn": "TabPFN",
}


@dataclass(frozen=True)
class PercentageBudget:
    percentage: float
    rows: int
    effective_percentage: float

    @property
    def label(self) -> str:
        value = f"{self.percentage:g}".replace(".", "p")
        return f"pct_{value}"


@dataclass(frozen=True)
class ClassBudget:
    """Context budget expressed as a multiple of the class count (iC)."""

    budget_ic: int
    rows: int
    effective_percentage: float

    @property
    def label(self) -> str:
        return f"{self.budget_ic}C"


@dataclass(frozen=True)
class SyntheticCampaignConfig:
    """Configuration whose search identity is independent of final evaluators."""

    percentages: tuple = DEFAULT_PERCENTAGES
    budget_denominator: str = "outer_train"
    budgets: tuple = ()
    seed: int = 0
    population_size: int = 30
    max_iterations: int = 100
    search_metric: str | None = None
    initialization: str = "proportional"
    infeasible_budget: str = "clip"
    sflsde_rng: str = "modern"
    lambda_ce: float = 0.0
    search_backend: str = "tabdpt"
    search_objective: str = "labels"
    teacher_backend: str = "tabdpt"
    search_model: dict = field(default_factory=lambda: {
        "device": "cuda",
        "n_ensembles": 1,
        "context_size": None,
        "batch_size": 4096,
        "context_reduction": "subsample",
        "use_flash": False,
        "compile": False,
    })
    teacher_model: dict = field(default_factory=lambda: {
        "device": "cuda",
        "n_ensembles": 8,
        "context_size": None,
        "batch_size": 4096,
        "context_reduction": "subsample",
        "use_flash": False,
        "compile": False,
    })
    evaluators: tuple = SUPPORTED_EVALUATORS
    evaluation_models: dict = field(default_factory=lambda: {
        "tabpfn": {"device": "cuda", "n_estimators": "auto", "model_version": "3",
                   "prediction_batch_size": 4096},
        "tabfm": {"device": "cuda", "n_estimators": 8, "backend": "pytorch",
                  "model_use_cache": True},
        "tabdpt": {"device": "cuda", "n_ensembles": 8, "context_size": None,
                   "batch_size": 4096, "context_reduction": "subsample",
                   "use_flash": False, "compile": False},
    })
    evaluate_initial: bool = True
    evaluate_full: bool = True

    def __post_init__(self):
        if self.budget_denominator not in {"inner_train", "outer_train"}:
            raise ValueError("budget_denominator must be inner_train or outer_train.")
        percentages = tuple(float(value) for value in self.percentages)
        budgets = tuple(int(value) for value in self.budgets)
        evaluators = tuple(str(value).lower() for value in self.evaluators)
        search_backend = str(self.search_backend).lower()
        teacher_backend = str(self.teacher_backend).lower()
        if (
            any(not math.isfinite(value) or not 0 < value <= 100 for value in percentages)
            or len(set(percentages)) != len(percentages)
        ):
            raise ValueError("Percentages must be unique finite values in (0, 100].")
        if not percentages and not budgets:
            raise ValueError("Provide at least one percentage or class (iC) budget.")
        if any(value < 1 for value in budgets) or len(set(budgets)) != len(budgets):
            raise ValueError("Class (iC) budgets must be unique integers >= 1.")
        if self.population_size < 6 or self.max_iterations < 0:
            raise ValueError("SFLSDE requires population_size >= 6 and max_iterations >= 0.")
        metric = self.search_metric
        if metric is None:
            metric = "kl" if self.search_objective == "kd_kl" else "logloss"
        if metric not in {"kl", "logloss", "balanced_logloss"}:
            raise ValueError("Search metric must be kl, logloss, or balanced_logloss.")
        if self.search_objective == "labels" and metric == "kl":
            raise ValueError("Search metric kl requires the kd_kl objective.")
        object.__setattr__(self, "search_metric", metric)
        if self.initialization not in {"balanced", "proportional"}:
            raise ValueError("Initialization must be balanced or proportional.")
        if self.infeasible_budget not in {"skip", "clip"}:
            raise ValueError("Infeasible budget policy must be skip or clip.")
        if self.sflsde_rng not in {"legacy", "modern"}:
            raise ValueError("SFLSDE RNG policy must be legacy or modern.")
        if not math.isfinite(self.lambda_ce) or self.lambda_ce < 0:
            raise ValueError("lambda_ce must be finite and non-negative.")
        if self.search_objective not in {"labels", "kd_kl"}:
            raise ValueError("Search objective must be labels or kd_kl.")
        if search_backend not in SUPPORTED_SEARCH_BACKENDS:
            raise ValueError(
                f"Search backend must be one of {SUPPORTED_SEARCH_BACKENDS}."
            )
        if teacher_backend not in SUPPORTED_SEARCH_BACKENDS:
            raise ValueError(
                f"Teacher backend must be one of {SUPPORTED_SEARCH_BACKENDS}."
            )
        if len(set(evaluators)) != len(evaluators) or any(
            value not in SUPPORTED_EVALUATORS for value in evaluators
        ):
            raise ValueError(f"Evaluators must be unique values from {SUPPORTED_EVALUATORS}.")
        object.__setattr__(self, "percentages", percentages)
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "evaluators", evaluators)
        object.__setattr__(self, "search_backend", search_backend)
        object.__setattr__(self, "teacher_backend", teacher_backend)


def resolve_percentage_budgets(n_train, n_classes, percentages=DEFAULT_PERCENTAGES,
                               *, n_available=None):
    """Resolve K from the explicit reference size; never silently change its denominator.

    n_available is the eligible source pool for sampling/compression. Requests
    exceeding it fail rather than clipping K and breaking matched-size comparisons.
    """
    n_train, n_classes = int(n_train), int(n_classes)
    n_available = n_train if n_available is None else int(n_available)
    if not 1 < n_classes <= n_train:
        raise ValueError("Training data must contain at least two classes and one row per class.")
    result = []
    for percentage in percentages:
        percentage = float(percentage)
        if not math.isfinite(percentage) or not 0 < percentage <= 100:
            raise ValueError("Percentages must lie in (0, 100].")
        rows = max(n_classes, int(math.ceil(n_train * percentage / 100.0)))
        if rows > n_available:
            raise ValueError(f"Budget K={rows} exceeds eligible source pool {n_available}; "
                             "use a feasible percentage, not a different denominator.")
        result.append(PercentageBudget(percentage, rows, 100.0 * rows / n_train))
    return tuple(result)


def resolve_class_budgets(n_train, n_classes, budgets, *, overflow="clip"):
    """Convert class-count (iC) multipliers into exact row budgets.

    ``budgets`` are multiples of the class count (K = iC * n_classes), clipped to
    the available inner-training rows and never below one instance per class.
    """
    n_train, n_classes = int(n_train), int(n_classes)
    if not 1 < n_classes <= n_train:
        raise ValueError("Training data must contain at least two classes and one row per class.")
    result = []
    for budget in budgets:
        budget = int(budget)
        if budget < 1:
            raise ValueError("Class (iC) budgets must be positive integers.")
        rows = budget * n_classes
        if rows > n_train:
            if overflow == "skip":
                continue
            if overflow != "clip":
                raise ValueError("overflow must be skip or clip.")
            rows = n_train
        result.append(ClassBudget(budget, rows, 100.0 * rows / n_train))
    return tuple(result)


def synthetic_feature_constraints(metadata, n_features):
    """Build train-derived numeric bounds and integer grids for categorical columns."""
    preprocessing = list(metadata.get("preprocessing", ()))
    if len(preprocessing) != int(n_features):
        raise ValueError("Dataset metadata must contain preprocessing for every feature.")
    low = np.zeros(n_features, dtype=float)
    high = np.ones(n_features, dtype=float)
    grid = np.zeros(n_features, dtype=float)
    for index, parameters in enumerate(preprocessing):
        if parameters.get("type") == "categorical":
            intervals = max(0, len(parameters.get("vocabulary", ())) - 1)
            high[index] = 1.0 if parameters.get("scaled") else float(intervals)
            grid[index] = float(intervals)
        elif parameters.get("type") == "numeric":
            grid[index] = float(parameters.get("grid", 0))
        else:
            raise ValueError(f"Unknown preprocessing type at feature {index}.")
    return low, high, grid


def _atomic_npz(path, **arrays):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temporary.replace(path)


def _same_json(left, right):
    """Compare JSON-compatible values after tuple/list normalization."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def _search_identity(data, config, environment, checkpoint, teacher_checkpoint, warm_start=None):
    search_config = {
        "percentages": config.percentages,
        "budget_denominator": config.budget_denominator,
        "seed": config.seed,
        "population_size": config.population_size,
        "max_iterations": config.max_iterations,
        "search_metric": config.search_metric,
        "search_model": config.search_model,
    }
    if config.initialization != "proportional":
        search_config["initialization"] = config.initialization
    if config.infeasible_budget != "clip":
        search_config["infeasible_budget"] = config.infeasible_budget
    if config.sflsde_rng != "modern":
        search_config["sflsde_rng"] = config.sflsde_rng
    if config.lambda_ce:
        search_config["lambda_ce"] = config.lambda_ce
    if config.budgets:
        search_config["budgets"] = config.budgets
    if config.search_objective != "labels":
        search_config.update(
            search_objective=config.search_objective,
            teacher_backend=config.teacher_backend,
            teacher_model=config.teacher_model,
        )
    # Preserve the identity of completed legacy TabDPT runs. TabPFN runs carry
    # an explicit discriminator and therefore cannot collide with them.
    if config.search_backend != "tabdpt":
        search_config["search_backend"] = config.search_backend
    if config.budgets and config.percentages:
        budget_kind = "percentage-and-class-budget"
    elif config.budgets:
        budget_kind = "class-budget"
    else:
        budget_kind = "percentage-budget"
    identity = {
        "protocol_version": 2,
        "protocol": (
            f"{budget_kind} SFLSDE with true validation labels"
            if config.search_objective == "labels"
            else (
                f"{budget_kind} SFLSDE with full-train "
                f"{SEARCH_BACKEND_LABELS[config.teacher_backend]} teacher KL"
            )
        ),
        "search_config": search_config,
        "dataset": data.metadata,
        "train_indices": data.train_indices.tolist(),
        "validation_indices": data.validation_indices.tolist(),
        "test_indices": data.test_indices.tolist(),
        "environment": environment,
        "tabdpt_checkpoint": checkpoint,
    }
    if config.search_objective != "labels":
        identity["teacher_checkpoint"] = teacher_checkpoint
    if warm_start is not None:
        identity["warm_start"] = warm_start
    return identity


def _load_completed_search(unit_path, context_path):
    if not unit_path.exists() or not context_path.exists():
        return None
    unit = json.loads(unit_path.read_text())
    if unit.get("status") != "complete" or file_sha256(context_path) != unit.get("context_sha256"):
        raise ValueError(f"Incomplete or corrupt search unit: {unit_path}")
    return unit


def _write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    temporary = Path(path).with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _run_budget_search(payload, *, profile=False):
    """One isolated budget; teacher preparation and final aggregation stay in parent."""
    budget = payload['budget']
    (config, search_model, data_metadata, train_indices, X_train, y_train,
     X_validation, y_validation, low, high, grid, class_ratios,
     warm_start, warm_contexts, teacher_probabilities, full_train, resume,
     directory, search_dir, context_dir, metadata_by_label, search_evaluator_factory) = (
        payload[key] for key in (
            'config', 'search_model', 'data_metadata', 'train_indices', 'X_train', 'y_train',
            'X_validation', 'y_validation', 'low', 'high', 'grid', 'class_ratios',
            'warm_start', 'warm_contexts', 'teacher_probabilities', 'full_train', 'resume',
            'directory', 'search_dir', 'context_dir', 'metadata_by_label', 'search_evaluator_factory'))
    unit_path = search_dir / f"{budget.label}.json"
    context_path = context_dir / f"{budget.label}.npz"
    existing = None if profile else _load_completed_search(unit_path, context_path)
    if existing is not None:
        if not resume:
            raise FileExistsError(f"Completed search exists: {unit_path}; use resume.")
        return existing
    lock = search_dir / f"{budget.label}.running"
    if not profile:
        with lock.open("x") as stream:
            stream.write(json.dumps(dict(pid=os.getpid(), started=time.time(), owner_token=os.environ.get("SFLSDE_BUDGET_OWNER_TOKEN"))))
    try:
        initial_indices = None
        if warm_start is not None:
            X_initial, y_initial = warm_contexts[budget.label]
        else:
            initializer = (balanced_random_context if config.initialization == "balanced"
                           else ratio_stratified_context)
            if config.initialization == "balanced":
                X_initial, y_initial, initial_indices = initializer(
                    X_train, y_train, budget.rows, random_state=config.seed,
                    preserve_draw_order=True,
                )
            else:
                X_initial, y_initial, initial_indices = initializer(
                    X_train, y_train, budget.rows, class_ratios, random_state=config.seed
                )
        model = {**search_model, "metric": config.search_metric}
        factory = search_evaluator_factory or _search_evaluator
        student = factory(
            config.search_backend,
            X_validation,
            y_validation,
            model,
            data_metadata,
        )
        generation_starts = []

        def record_generation(generation, evaluations):
            # Iteration zero represents the evaluated initial population.
            generation_starts.append((evaluations, generation + 1))
            print(f"SFLSDE {budget.label}: generation {generation + 1}/{config.max_iterations} starting; evaluations completed: {evaluations}", flush=True)

        result, recorder, elapsed = search_context(
            (X_initial, y_initial),
            (X_train, y_train),
            student,
            teacher_probabilities=None if config.search_objective == "labels" else teacher_probabilities,
            lambda_ce=config.lambda_ce,
            bounds=(low, high),
            column_grid=grid,
            seed=config.seed,
            optimizer_options=dict(
                population_size=config.population_size,
                max_iterations=0 if profile else config.max_iterations,
                legacy_initial_scale_factors=config.sflsde_rng == "legacy",
            ),
            on_generation=record_generation,
        )
        if profile:
            return dict(n_evaluations=result.n_evaluations)
        history_generation = np.zeros(recorder.n_evaluations, dtype=int)
        for evaluation_offset, generation in generation_starts:
            history_generation[evaluation_offset:] = generation
        context_arrays = {
            "X_initial": X_initial,
            "y_initial": y_initial,
            "X_context": result.X_context,
            "y_context": result.y_context,
            "history_evaluation": np.asarray([item.evaluation for item in recorder.history]),
            "history_generation": history_generation,
            "history_seconds": np.asarray([item.elapsed_seconds for item in recorder.history]),
            "history_score": np.asarray([item.score for item in recorder.history]),
        }
        if initial_indices is not None:
            context_arrays["initial_train_indices"] = train_indices[initial_indices]
        _atomic_npz(context_path, **context_arrays)
        unit = {
            "status": "complete",
            **metadata_by_label[budget.label],
            "percentage": getattr(budget, "percentage", None),
            "budget_ic": getattr(budget, "budget_ic", None),
            "effective_percentage": budget.effective_percentage,
            "budget": budget.rows,
            "search_backend": config.search_backend,
            "search_model": SEARCH_BACKEND_LABELS[config.search_backend],
            "objective": (
                config.search_metric if config.search_objective == "labels"
                else ("kd_kl_balanced_ce" if config.lambda_ce else "kl_divergence")
            ),
            "lambda_ce": config.lambda_ce,
            "objective_labels": (
                "true validation labels"
                if config.search_objective == "labels"
                else (
                    ("exact raw-train leave-one-out " if full_train else "full-inner-train ")
                    + f"{SEARCH_BACKEND_LABELS[config.teacher_backend]} teacher probabilities"
                )
            ),
            "teacher_backend": (
                None if config.search_objective == "labels" else config.teacher_backend
            ),
            "teacher_model": (
                None if config.search_objective == "labels" else config.teacher_model
            ),
            "fitness": result.fitness,
            "n_evaluations": result.n_evaluations,
            "n_generations": result.n_generations,
            "search_seconds": elapsed,
            "context_file": str(context_path.relative_to(directory)),
            "context_sha256": file_sha256(context_path),
        }
        from . import stage_timing
        if stage_timing.enabled():
            unit["stage_timing"] = stage_timing.snapshot(getattr(student, "_classifier", None))
            unit["stage_timing"]["search_seconds"] = elapsed
            unit["stage_timing"]["n_evaluations"] = result.n_evaluations
            unit["stage_timing"]["prediction_strategy"] = getattr(getattr(student, "_classifier", None), "last_prediction_strategy_", None)
        if warm_start is not None:
            unit["initial_context_source"] = {
                **{key: value for key, value in warm_start.items() if key != "budgets"},
                **warm_start["budgets"][budget.label],
                "budget_label": budget.label,
            }
            unit["initial_context_fitness"] = float(recorder.history[0].score)
        unit[
            "train_kd_loss" if full_train else
            "validation_log_loss"
            if config.search_objective == "labels"
            else ("validation_kd_loss" if config.lambda_ce else "validation_kl_divergence")
        ] = -result.fitness
        atomic_json(unit_path, unit)
        return unit
    except Exception as error:
        atomic_json(search_dir / f"{budget.label}.profile.failure.json" if profile else search_dir / f"{budget.label}.failure.json", {
            "status": "failed", "type": type(error).__name__, "message": str(error),
            "resource_failure": classify_resource_failure(error),
        })
        raise
    finally:
        if not profile:
            lock.unlink(missing_ok=True)



def run_synthetic_campaign_split(
    data,
    config,
    output,
    *,
    resume=False,
    environment=None,
    checkpoint=None,
    teacher_checkpoint=None,
    search_evaluator_factory=None,
    teacher_evaluator_factory=None,
    final_evaluator_factory=None,
    resource_monitor=None,
    initial_context_from=None,
    full_train_teacher_probabilities=None,
    full_train_teacher_timing=None,
):
    """Search percentage- or class-budget contexts and evaluate them on untouched test rows.

    With explicit full_train_teacher_probabilities, no holdout is permitted and
    all training rows are scored against supplied exp10 LOO targets. Otherwise,
    search uses either true-label log loss or KL divergence from a configurable teacher
    fitted on the complete inner-training split. Final evaluators never run
    until every SFLSDE search for the split has completed. Every final evaluator
    then scores each selected context on both the untouched test rows and the
    validation (search) split, so validation-versus-test overfitting is recorded
    directly in ``validation_rows``. An optional completed exp8 context can
    replace the first population member; its fitness is recomputed here.
    """
    if not isinstance(config, SyntheticCampaignConfig):
        raise TypeError("config must be SyntheticCampaignConfig")
    environment = environment or environment_manifest()
    if (
        checkpoint is None
        and search_evaluator_factory is None
        and config.search_backend == "tabdpt"
    ):
        checkpoint = resolve_checkpoint(config.search_model)
    search_model = dict(config.search_model)
    if checkpoint is not None and config.search_backend == "tabdpt":
        search_model["model_weight_path"] = checkpoint["path"]
    teacher_model = dict(config.teacher_model)
    if config.search_objective == "kd_kl" and config.teacher_backend == "tabdpt":
        if teacher_checkpoint is None and teacher_evaluator_factory is None:
            teacher_checkpoint = (
                checkpoint
                if config.search_backend == "tabdpt" and checkpoint is not None
                else resolve_checkpoint(teacher_model)
            )
        if teacher_checkpoint is not None:
            teacher_model["model_weight_path"] = teacher_checkpoint["path"]
    search_config = SyntheticCampaignConfig(
        **{
            **asdict(config),
            "search_model": search_model,
            "teacher_model": teacher_model,
        }
    )
    X_train, y_train = data.subset(data.train_indices)
    full_train = full_train_teacher_probabilities is not None
    if full_train:
        if len(data.validation_indices) or config.search_objective != "kd_kl":
            raise ValueError("Full-train targets require no holdout and a KD objective.")
        if config.budget_denominator != "outer_train" or initial_context_from is not None:
            raise ValueError("Full-train search requires full-train budgets and fresh initialization.")
        X_validation, y_validation = X_train, y_train
        full_train_teacher_probabilities = np.asarray(full_train_teacher_probabilities, dtype=float)
        if (full_train_teacher_probabilities.shape != (len(y_train), len(np.unique(y_train)))
                or not np.isfinite(full_train_teacher_probabilities).all()
                or (full_train_teacher_probabilities < 0).any()
                or not np.allclose(full_train_teacher_probabilities.sum(axis=1), 1)):
            raise ValueError("Invalid full-train teacher probabilities.")
    else:
        X_validation, y_validation = data.subset(data.validation_indices)
    n_classes = len(np.unique(y_train))
    n_outer_train = len(data.train_indices) + len(data.validation_indices)
    n_reference = (n_outer_train if config.budget_denominator == "outer_train"
                   else len(y_train))
    budget_metadata = {
        "budget_denominator": config.budget_denominator,
        "budget_reference_rows": n_reference,
        "n_outer_train": n_outer_train,
        "n_inner_train": len(y_train),
        "context_source_pool": "inner_train",
        "preprocessing_fit": data.metadata.get("preprocessing_fit"),
    }

    def unit_budget_metadata(budget):
        metadata = dict(budget_metadata)
        metadata["effective_percentage_denominator"] = "full_train" if full_train else config.budget_denominator
        if budget is not None and getattr(budget, "percentage", None) is None:
            metadata.update(budget_denominator="class_count", budget_reference_rows=n_classes,
                            effective_percentage_denominator="inner_train")
        return metadata
    budgets = resolve_percentage_budgets(
        n_reference, n_classes, config.percentages, n_available=len(y_train)
    ) + resolve_class_budgets(
        len(y_train), n_classes, config.budgets, overflow=config.infeasible_budget
    )
    low, high, grid = synthetic_feature_constraints(data.metadata, X_train.shape[1])
    warm_start, warm_contexts = (None, {})
    if initial_context_from is not None:
        warm_start, warm_contexts = load_warm_start(
            initial_context_from, data, budgets, low, high, grid, seed=config.seed
        )
    identity = _search_identity(
        data, search_config, environment, checkpoint, teacher_checkpoint, warm_start
    )
    identity.update(budget_metadata)
    if full_train:
        budget_metadata.update(context_source_pool="full_train", budget_denominator="full_train",
                               effective_percentage_denominator="full_train", n_train=len(y_train))
        budget_metadata.pop("n_inner_train", None)
        identity.update(budget_metadata)
        identity.pop("n_inner_train", None)
        identity.update(protocol_version=3, protocol=data.metadata.get("full_train_search_protocol", "exp10 exact raw-train LOO teacher; full-train SFLSDE"),
                        optimization_indices=data.train_indices.tolist(),
                        teacher_probabilities_sha256=hashlib.sha256(full_train_teacher_probabilities.tobytes()).hexdigest())
    run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    directory = Path(output) / run_id
    search_dir, context_dir, evaluation_dir = (
        directory / "search",
        directory / "contexts",
        directory / "evaluations",
    )
    for path in (search_dir, context_dir, evaluation_dir):
        path.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        if not _same_json(json.loads(manifest_path.read_text()), identity):
            raise ValueError(f"Run identity collision at {directory}")
    else:
        atomic_json(manifest_path, identity)

    class_labels, class_counts = np.unique(y_train, return_counts=True)
    class_ratios = dict(zip(class_labels, class_counts / class_counts.sum()))
    search_rows = []

    # Runtime telemetry stays outside the scientific run/cache identity.
    teacher_timing = dict(full_train_teacher_timing) if full_train_teacher_timing is not None else None
    teacher_probabilities = full_train_teacher_probabilities
    if config.search_objective == "kd_kl" and not full_train:
        if resource_monitor is not None:
            resource_monitor.set_phase("teacher")
        teacher_started = time.perf_counter()
        teacher_factory = teacher_evaluator_factory or _final_evaluator
        teacher = teacher_factory(
            config.teacher_backend,
            X_validation,
            y_validation,
            teacher_model,
            data.metadata,
        )
        _, teacher_probabilities = context_classification_metrics(
            teacher, X_train, y_train
        )
        teacher_seconds = time.perf_counter() - teacher_started
        teacher_timing = dict(teacher_seconds=teacher_seconds,
                              teacher_compute_seconds=teacher_seconds,
                              teacher_invocation_seconds=teacher_seconds, teacher_reused=False,
                              teacher_timed_rows=len(y_validation), teacher_total_rows=len(y_validation),
                              teacher_completed_rows_before=0, teacher_protocol="inner_train_validation")
    if teacher_timing is not None:
        atomic_json(directory / "teacher_timing.json", teacher_timing)
        _write_csv(directory / "teacher_results.csv", [dict(run_id=run_id, **teacher_timing)])

    from .parallel_budgets import run_budget_searches, release_cuda_cache
    # Discard the teacher estimator before spawning search workers. Targets are
    # immutable CPU arrays and are prepared only once per dataset/split.
    if config.search_objective == "kd_kl" and not full_train:
        del teacher
    release_cuda_cache()
    shared = dict(config=config, search_model=search_model, data_metadata=data.metadata,
                  train_indices=data.train_indices, X_train=X_train, y_train=y_train,
                  X_validation=X_validation, y_validation=y_validation, low=low, high=high,
                  grid=grid, class_ratios=class_ratios, warm_start=warm_start,
                  warm_contexts=warm_contexts, teacher_probabilities=teacher_probabilities,
                  full_train=full_train, resume=resume, directory=directory,
                  search_dir=search_dir, context_dir=context_dir,
                  metadata_by_label={b.label: unit_budget_metadata(b) for b in budgets},
                  search_evaluator_factory=search_evaluator_factory)
    search_rows = run_budget_searches(shared, budgets, resource_monitor=resource_monitor)

    _write_csv(directory / "search_results.csv", search_rows)

    # Test is deliberately unavailable to every search objective above this line.
    X_test, y_test = data.subset(data.test_indices)
    contexts = []
    for budget in budgets:
        arrays = np.load(context_dir / f"{budget.label}.npz", allow_pickle=False)
        contexts.append((budget, "sflsde", arrays["X_context"], arrays["y_context"]))
        if config.evaluate_initial:
            contexts.append((budget, "initial", arrays["X_initial"], arrays["y_initial"]))
    if config.evaluate_full:
        contexts.append((None, "full", X_train, y_train))

    evaluation_rows = []
    validation_rows = []
    for backend in config.evaluators:
        if resource_monitor is not None:
            resource_monitor.set_phase(f"evaluation:{backend}")
        model = dict(config.evaluation_models.get(backend, {}))
        evaluation_checkpoint = checkpoint if backend == "tabdpt" else None
        if (
            backend == "tabdpt"
            and evaluation_checkpoint is None
            and final_evaluator_factory is None
        ):
            evaluation_checkpoint = resolve_checkpoint(model)
        if evaluation_checkpoint is not None:
            model.setdefault("model_weight_path", evaluation_checkpoint["path"])
        backend_dir = evaluation_dir / backend
        backend_dir.mkdir(exist_ok=True)
        evaluation_identity = {
            "evaluator": backend,
            "model": evaluation_model_identity(backend, model),
            "environment": environment,
            "tabdpt_checkpoint": evaluation_checkpoint,
        }
        evaluator_manifest = backend_dir / "manifest.json"
        if evaluator_manifest.exists():
            existing = json.loads(evaluator_manifest.read_text())
            existing["model"] = evaluation_model_identity(backend, existing["model"])
            if not _same_json(existing, evaluation_identity):
                raise ValueError(
                    f"Evaluator configuration collision at {backend_dir}"
                )
        else:
            atomic_json(evaluator_manifest, evaluation_identity)
        factory = final_evaluator_factory or _final_evaluator
        evaluator = factory(backend, X_test, y_test, model, data.metadata)
        for budget, method, X_context, y_context in contexts:
            budget_label = "full" if budget is None else budget.label
            unit_path = backend_dir / f"{budget_label}_{method}.json"
            probability_path = backend_dir / f"{budget_label}_{method}_probabilities.npz"
            if unit_path.exists() and probability_path.exists():
                unit = json.loads(unit_path.read_text())
                if unit.get("status") != "complete" or file_sha256(probability_path) != unit.get("probabilities_sha256"):
                    raise ValueError(f"Incomplete or corrupt evaluation unit: {unit_path}")
                if not resume:
                    raise FileExistsError(f"Completed evaluation exists: {unit_path}; use resume.")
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
                **unit_budget_metadata(budget),
                "method": method,
                "percentage": None if budget is None else getattr(budget, "percentage", None),
                "budget_ic": None if budget is None else getattr(budget, "budget_ic", None),
                "effective_percentage": None if budget is None else budget.effective_percentage,
                "budget": len(y_context),
                **evaluation_execution_metadata(backend, model),
                **metrics,
                "evaluation_seconds": elapsed,
                "probabilities_file": str(probability_path.relative_to(directory)),
                "probabilities_sha256": file_sha256(probability_path),
            }
            atomic_json(unit_path, unit)
            evaluation_rows.append(unit)

        # Validation-side evaluation reuses the same fitted evaluator/model and
        # stores the search-split AUC for every context, so the validation-versus-
        # test overfitting figure needs no post-hoc recomputation.
        validation_evaluator = evaluator
        validation_evaluator.X_eval = X_validation
        validation_evaluator.y_eval = y_validation
        for budget, method, X_context, y_context in contexts:
            budget_label = "full" if budget is None else budget.label
            unit_path = backend_dir / f"{budget_label}_{method}_{'train' if full_train else 'validation'}.json"
            if unit_path.exists():
                unit = json.loads(unit_path.read_text())
                if unit.get("status") != "complete":
                    raise ValueError(f"Incomplete validation evaluation unit: {unit_path}")
                if not resume:
                    raise FileExistsError(
                        f"Completed validation evaluation exists: {unit_path}; use resume."
                    )
                validation_rows.append(unit)
                continue
            started = time.perf_counter()
            metrics, _ = context_classification_metrics(
                validation_evaluator, X_context, y_context
            )
            elapsed = time.perf_counter() - started
            unit = {
                "status": "complete",
                "split": "train" if full_train else "validation",
                **unit_budget_metadata(budget),
                "evaluator": backend,
                "method": method,
                "percentage": None if budget is None else getattr(budget, "percentage", None),
                "budget_ic": None if budget is None else getattr(budget, "budget_ic", None),
                "effective_percentage": None if budget is None else budget.effective_percentage,
                "budget": len(y_context),
                **evaluation_execution_metadata(backend, model),
                **metrics,
                "evaluation_seconds": elapsed,
            }
            atomic_json(unit_path, unit)
            validation_rows.append(unit)

    _write_csv(directory / "evaluation_results.csv", evaluation_rows)
    _write_csv(directory / ("train_results.csv" if full_train else "validation_results.csv"), validation_rows)
    result = {
        "run_id": run_id,
        "status": "complete",
        "directory": str(directory),
        "dataset": data.metadata,
        "config": asdict(config),
        "teacher_timing": teacher_timing,
        **budget_metadata,
        "search_rows": search_rows,
        "evaluation_rows": evaluation_rows,
        ("training_rows" if full_train else "validation_rows"): validation_rows,
    }
    atomic_json(directory / "result.json", result)
    return result
