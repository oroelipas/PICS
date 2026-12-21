"""First-order optimization of synthetic context positions for distillation."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from tfm_cc.synthetic_context_generation.contracts import SyntheticContextResult
from tfm_cc.synthetic_context_generation.probability_utils import align_probability_columns


def straight_through_snap(values, column_grid=None):
    """Snap discrete columns in the forward pass while preserving identity gradients."""
    if column_grid is None:
        return values
    grid = torch.as_tensor(column_grid, dtype=values.dtype, device=values.device)
    if grid.ndim != 1 or len(grid) != values.shape[1]:
        raise ValueError("column_grid must contain one value per feature")
    if not torch.isfinite(grid).all() or torch.any(grid < 0):
        raise ValueError("column_grid must contain finite non-negative values")
    discrete = grid > 0
    safe_grid = grid.clamp_min(1.0)
    hard = torch.round(values * safe_grid) / safe_grid
    snapped = values + (hard - values).detach()
    return torch.where(discrete.unsqueeze(0), snapped, values)


def tabpfn_differentiable_factory(*, device="cuda"):
    """Build a lazy factory for the TabPFN-v3 differentiable-input student."""

    def build():
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        return TabPFNClassifier.create_default_for_version(
            ModelVersion.V3,
            device=device,
            n_estimators=1,
            ignore_pretraining_limits=True,
            differentiable_input=True,
            fit_mode="fit_preprocessors",
        )

    return build


class GradientContextDistiller:
    """Optimize fixed-label context positions against teacher probabilities."""

    def __init__(
        self,
        student_factory: Callable,
        *,
        steps=200,
        learning_rate=0.05,
        cross_entropy_weight=0.1,
        bounds=(0.0, 1.0),
        column_grid=None,
        device="cpu",
    ):
        self.student_factory = student_factory
        self.steps = int(steps)
        self.learning_rate = float(learning_rate)
        self.cross_entropy_weight = float(cross_entropy_weight)
        self.bounds = bounds
        self.column_grid = column_grid
        self.device = str(device)
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not np.isfinite(self.cross_entropy_weight) or self.cross_entropy_weight < 0:
            raise ValueError("cross_entropy_weight must be finite and non-negative")

    def distill(
        self,
        X_initial,
        y_context,
        X_evaluation,
        y_evaluation,
        teacher_probabilities,
        *,
        teacher_classes=None,
        on_step=None,
    ):
        X_initial = np.asarray(X_initial, dtype=float)
        y_context = np.asarray(y_context)
        X_evaluation = np.asarray(X_evaluation, dtype=float)
        y_evaluation = np.asarray(y_evaluation)
        if X_initial.ndim != 2 or X_evaluation.ndim != 2:
            raise ValueError("context and evaluation features must be two-dimensional")
        if y_context.ndim != 1 or y_evaluation.ndim != 1:
            raise ValueError("context and evaluation labels must be one-dimensional")
        if len(X_initial) != len(y_context) or len(X_evaluation) != len(y_evaluation):
            raise ValueError("feature matrices must match their labels")
        if len(X_initial) == 0 or len(X_evaluation) == 0:
            raise ValueError("context and evaluation sets cannot be empty")
        if X_initial.shape[1] != X_evaluation.shape[1]:
            raise ValueError("context and evaluation sets must have equal feature counts")
        if not np.all(np.isfinite(X_initial)) or not np.all(np.isfinite(X_evaluation)):
            raise ValueError("features must contain only finite values")
        classes = np.unique(y_evaluation)
        if not np.array_equal(np.unique(y_context), classes):
            raise ValueError("context and evaluation labels must represent equal classes")
        source_classes = classes if teacher_classes is None else np.asarray(teacher_classes)
        teacher_probabilities = align_probability_columns(
            teacher_probabilities, source_classes, classes
        )

        n_features = X_initial.shape[1]
        low = np.broadcast_to(np.asarray(self.bounds[0], dtype=float), (n_features,))
        high = np.broadcast_to(np.asarray(self.bounds[1], dtype=float), (n_features,))
        if not np.all(np.isfinite(low)) or not np.all(np.isfinite(high)) or np.any(low > high):
            raise ValueError("bounds must be finite and ordered per feature")
        X_initial = np.clip(X_initial, low, high)

        class_positions = {label: index for index, label in enumerate(classes.tolist())}
        encoded_context = np.asarray([class_positions[label] for label in y_context.tolist()])
        encoded_evaluation = np.asarray(
            [class_positions[label] for label in y_evaluation.tolist()]
        )
        counts = np.bincount(encoded_evaluation, minlength=len(classes)).astype(float)
        weights = counts.sum() / (len(classes) * counts)

        X_context = torch.tensor(
            X_initial, dtype=torch.float32, device=self.device, requires_grad=True
        )
        context_labels = torch.tensor(encoded_context, dtype=torch.long, device=self.device)
        evaluation = torch.tensor(
            X_evaluation, dtype=torch.float32, device=self.device
        )
        evaluation_labels = torch.tensor(
            encoded_evaluation, dtype=torch.long, device=self.device
        )
        teacher = torch.tensor(
            teacher_probabilities, dtype=torch.float32, device=self.device
        )
        class_weights = torch.tensor(weights, dtype=torch.float32, device=self.device)
        low_tensor = torch.tensor(low, dtype=torch.float32, device=self.device)
        high_tensor = torch.tensor(high, dtype=torch.float32, device=self.device)
        grid = (
            None
            if self.column_grid is None
            else torch.tensor(self.column_grid, dtype=torch.float32, device=self.device)
        )
        student = self.student_factory()
        optimizer = torch.optim.Adam([X_context], lr=self.learning_rate)
        best_loss = float("inf")
        best_context = None

        for step in range(self.steps):
            if on_step is not None:
                on_step(step)
            optimizer.zero_grad()
            formatted = straight_through_snap(X_context, grid)
            student.fit_with_differentiable_input(formatted, context_labels)
            logits = student.forward(
                evaluation, use_inference_mode=True, return_logits=True
            )
            if logits.ndim != 2 or logits.shape != teacher.shape:
                raise ValueError("student logits must match teacher probability shape")
            log_probabilities = torch.log_softmax(logits.float(), dim=1)
            kl_loss = (
                teacher
                * (torch.log(teacher.clamp_min(1e-12)) - log_probabilities)
            ).sum(dim=1).mean()
            cross_entropy = torch.nn.functional.nll_loss(
                log_probabilities, evaluation_labels, weight=class_weights
            )
            loss = kl_loss + self.cross_entropy_weight * cross_entropy
            if not torch.isfinite(loss):
                raise ValueError("distillation loss became non-finite")
            loss_value = float(loss.detach())
            if loss_value < best_loss:
                best_loss = loss_value
                best_context = formatted.detach().cpu().numpy().copy()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                X_context.clamp_(low_tensor, high_tensor)

        return SyntheticContextResult(
            X_context=best_context,
            y_context=y_context,
            fitness=float(1.0 / (1.0 + best_loss)),
            n_evaluations=self.steps,
            n_generations=self.steps,
            metadata={
                "algorithm": self.__class__.__name__,
                "loss": best_loss,
                "learning_rate": self.learning_rate,
                "cross_entropy_weight": self.cross_entropy_weight,
                "device": self.device,
            },
        )
