"""In-Context Data Distillation (ICD) for frozen tabular foundation models."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from tfm_cc.optimizers.contracts import SyntheticContextResult


def balanced_random_initialization(X, y, rows_per_class, *, random_state=0):
    """Draw an equal number of real initialization rows for every class."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
        raise ValueError("X and y must be non-empty compatible arrays.")
    rows_per_class = int(rows_per_class)
    if rows_per_class < 1:
        raise ValueError("rows_per_class must be positive.")
    rng = np.random.default_rng(random_state)
    selected = []
    for label in np.unique(y):
        candidates = np.flatnonzero(y == label)
        selected.extend(
            rng.choice(
                candidates,
                rows_per_class,
                replace=rows_per_class > len(candidates),
            ).tolist()
        )
    indices = np.asarray(selected, dtype=int)
    return X[indices].copy(), y[indices].copy(), indices


def _straight_through_format(values, categorical_mask):
    if categorical_mask is None:
        return values
    mask = torch.as_tensor(
        categorical_mask, dtype=torch.bool, device=values.device
    )
    if mask.ndim != 1 or len(mask) != values.shape[1]:
        raise ValueError("categorical_mask must contain one value per feature.")
    rounded = values + (torch.round(values) - values).detach()
    return torch.where(mask.unsqueeze(0), rounded, values)


def _auc(y_true, probabilities, n_classes):
    try:
        if n_classes == 2:
            return float(roc_auc_score(y_true, probabilities[:, 1]))
        return float(
            roc_auc_score(
                y_true,
                probabilities,
                labels=np.arange(n_classes),
                multi_class="ovr",
            )
        )
    except ValueError:
        return 0.0


class ICDContextOptimizer:
    """Optimize context features with the paper's frozen-model CE objective.

    Labels remain fixed. The best feature matrix is selected exclusively by
    validation AUC; test data is never accepted by this class.
    """

    def __init__(
        self,
        model_factory: Callable,
        *,
        epochs=100,
        batch_size=128,
        validation_batch_size=4096,
        learning_rate=1.0e-2,
        bounds=(0.0, 1.0),
        categorical_mask=None,
        device="cpu",
        random_state=0,
        patience=None,
        gradient_clip_norm=10.0,
    ):
        self.model_factory = model_factory
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.validation_batch_size = int(validation_batch_size)
        self.learning_rate = float(learning_rate)
        self.bounds = bounds
        self.categorical_mask = categorical_mask
        self.device = str(device)
        self.random_state = int(random_state)
        self.patience = None if patience is None else int(patience)
        self.gradient_clip_norm = float(gradient_clip_norm)
        if self.epochs < 1 or self.batch_size < 1 or self.validation_batch_size < 1:
            raise ValueError("epochs, batch_size and validation_batch_size must be positive.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if self.patience is not None and self.patience < 1:
            raise ValueError("patience must be positive when provided.")
        if not np.isfinite(self.gradient_clip_norm) or self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be finite and positive.")

    def optimize(
        self,
        X_initial,
        y_context,
        X_train,
        y_train,
        X_validation,
        y_validation,
        *,
        on_epoch=None,
    ):
        arrays = [
            np.asarray(X_initial, dtype=float),
            np.asarray(X_train, dtype=float),
            np.asarray(X_validation, dtype=float),
        ]
        labels = [np.asarray(y_context), np.asarray(y_train), np.asarray(y_validation)]
        if any(X.ndim != 2 for X in arrays) or any(y.ndim != 1 for y in labels):
            raise ValueError("features must be 2D and labels must be 1D.")
        if any(len(X) != len(y) or len(y) == 0 for X, y in zip(arrays, labels)):
            raise ValueError("every feature matrix must match non-empty labels.")
        if len({X.shape[1] for X in arrays}) != 1:
            raise ValueError("all feature matrices must have equal feature counts.")
        if any(not np.isfinite(X).all() for X in arrays):
            raise ValueError("features must contain only finite values.")

        classes = np.unique(y_train)
        if not np.array_equal(np.unique(y_context), classes):
            raise ValueError("the context must represent every training class.")
        class_position = {label: index for index, label in enumerate(classes.tolist())}
        try:
            encoded = [
                np.asarray([class_position[value] for value in y.tolist()], dtype=int)
                for y in labels
            ]
        except KeyError as error:
            raise ValueError("validation contains a class absent from training.") from error

        n_features = arrays[0].shape[1]
        low = np.broadcast_to(np.asarray(self.bounds[0], dtype=float), (n_features,))
        high = np.broadcast_to(np.asarray(self.bounds[1], dtype=float), (n_features,))
        if not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(low > high):
            raise ValueError("bounds must be finite and ordered per feature.")

        X_context = torch.tensor(
            np.clip(arrays[0], low, high),
            dtype=torch.float32,
            device=self.device,
            requires_grad=True,
        )
        y_context_tensor = torch.tensor(encoded[0], dtype=torch.long, device=self.device)
        X_train_tensor = torch.tensor(arrays[1], dtype=torch.float32, device=self.device)
        y_train_tensor = torch.tensor(encoded[1], dtype=torch.long, device=self.device)
        X_validation_tensor = torch.tensor(
            arrays[2], dtype=torch.float32, device=self.device
        )
        low_tensor = torch.tensor(low, dtype=torch.float32, device=self.device)
        high_tensor = torch.tensor(high, dtype=torch.float32, device=self.device)
        model = self.model_factory()
        optimizer = torch.optim.Adam([X_context], lr=self.learning_rate)
        generator = torch.Generator(device="cpu").manual_seed(self.random_state)
        training_losses = []
        gradient_norms = []
        validation_aucs = []
        best_auc = -float("inf")
        best_context = None
        best_epoch = -1
        stale_epochs = 0
        nonfinite_gradient_elements = 0
        restored_feature_elements = 0

        def validate(epoch):
            # Validation selects checkpoints; it needs no gradient graph.
            with torch.no_grad():
                formatted = _straight_through_format(X_context, self.categorical_mask)
                chunks = []
                validation_session = getattr(model, "validation_session", None)
                session = (validation_session(formatted, y_context_tensor)
                           if validation_session else nullcontext(None))
                with session as cached_predict:
                    for start in range(0, len(X_validation_tensor), self.validation_batch_size):
                        queries = X_validation_tensor[start:start + self.validation_batch_size]
                        logits = (cached_predict(queries, len(classes)) if cached_predict is not None
                                  else model.logits(formatted, y_context_tensor, queries, len(classes)))
                        chunks.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
                    probabilities = np.concatenate(chunks, axis=0)
            score = _auc(encoded[2], probabilities, len(classes))
            validation_aucs.append(score)
            return score, formatted.detach().cpu().numpy().copy(), epoch

        score, candidate, epoch = validate(-1)
        best_auc, best_context, best_epoch = score, candidate, epoch

        completed_epochs = 0
        for epoch in range(self.epochs):
            if on_epoch is not None:
                on_epoch(epoch)
            permutation = torch.randperm(len(X_train_tensor), generator=generator)
            losses = []
            for start in range(0, len(permutation), self.batch_size):
                indices = permutation[start : start + self.batch_size].to(self.device)
                optimizer.zero_grad()
                formatted = _straight_through_format(
                    X_context, self.categorical_mask
                )
                logits = model.logits(
                    formatted,
                    y_context_tensor,
                    X_train_tensor[indices],
                    len(classes),
                )
                loss = torch.nn.functional.cross_entropy(logits.float(), y_train_tensor[indices])
                if not torch.isfinite(loss):
                    raise ValueError("ICD loss became non-finite.")
                previous_context = X_context.detach().clone()
                loss.backward()
                invalid_gradient = ~torch.isfinite(X_context.grad)
                nonfinite_gradient_elements += int(invalid_gradient.sum().item())
                if invalid_gradient.any():
                    X_context.grad[invalid_gradient] = 0.0
                gradient_norms.append(float(torch.linalg.vector_norm(X_context.grad).detach()))
                torch.nn.utils.clip_grad_norm_([X_context], self.gradient_clip_norm)
                optimizer.step()
                with torch.no_grad():
                    invalid_features = ~torch.isfinite(X_context)
                    restored_feature_elements += int(invalid_features.sum().item())
                    if invalid_features.any():
                        X_context[invalid_features] = previous_context[invalid_features]
                    X_context.clamp_(low_tensor, high_tensor)
                losses.append(float(loss.detach()))
            training_losses.append(float(np.mean(losses)))
            completed_epochs += 1
            score, candidate, _ = validate(epoch)
            if score > best_auc:
                best_auc, best_context, best_epoch = score, candidate, epoch
                stale_epochs = 0
            else:
                stale_epochs += 1
            if self.patience is not None and stale_epochs >= self.patience:
                break

        return SyntheticContextResult(
            X_context=best_context,
            y_context=labels[0],
            fitness=best_auc,
            n_evaluations=completed_epochs + 1,
            n_generations=completed_epochs,
            metadata={
                "algorithm": "ICD",
                "validation_kv_cache": bool(getattr(model, "validation_kv_cache", False)),
                "validation_cache_builds": getattr(model, "validation_cache_builds", 0),
                "validation_cache_batches": getattr(model, "validation_cache_batches", 0),
                "objective": "cross_entropy_on_real_training_rows",
                "selection_metric": "validation_auc",
                "best_epoch": best_epoch,
                "best_validation_auc": best_auc,
                "epochs_completed": completed_epochs,
                "epoch_limit": self.epochs,
                "patience": self.patience,
                "stop_reason": "patience" if self.patience is not None and stale_epochs >= self.patience else "epoch_limit",
                "stale_epochs": stale_epochs,
                "gradient_norms": gradient_norms,
                "actual_gradient_n_estimators": getattr(getattr(model, "classifier", None), "n_estimators_", None),
                "batch_size": self.batch_size,
                "validation_batch_size": self.validation_batch_size,
                "learning_rate": self.learning_rate,
                "training_loss": training_losses,
                "validation_auc": validation_aucs,
                "random_state": self.random_state,
                "gradient_clip_norm": self.gradient_clip_norm,
                "nonfinite_gradient_elements": nonfinite_gradient_elements,
                "restored_feature_elements": restored_feature_elements,
            },
        )
