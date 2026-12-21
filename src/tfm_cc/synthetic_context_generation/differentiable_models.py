"""Differentiable adapters for frozen in-context tabular foundation models."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager
from copy import copy
from importlib.metadata import version
from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class DifferentiableContextModel(Protocol):
    """A frozen model whose query logits remain differentiable w.r.t. context rows."""

    def logits(self, X_context, y_context, X_query, n_classes: int):
        """Return a ``(n_query, n_classes)`` tensor of unnormalised logits."""


def _freeze(module):
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


def _install_tabdpt_autograd_safe_clipping():
    """Replace TabDPT's inference-safe in-place mask update for autograd use."""
    import tabdpt.model as tabdpt_model
    from tabdpt.utils import maskmean, maskstd

    if getattr(tabdpt_model.clip_outliers, "_lucos_autograd_safe", False):
        return

    def clip_outliers(data, eval_pos=-1, n_sigma=4, dim=0):
        observed = data[:eval_pos] if eval_pos > 0 else data
        mask = ~torch.isnan(observed)
        mean = maskmean(observed, mask, dim=dim)
        cutoff = n_sigma * maskstd(observed, mask, dim=dim)
        refined_mask = mask & (cutoff >= torch.abs(observed - mean))
        cutoff = n_sigma * maskstd(observed, refined_mask, dim=dim)
        return torch.clip(data, mean - cutoff, mean + cutoff)

    clip_outliers._lucos_autograd_safe = True
    tabdpt_model.clip_outliers = clip_outliers


class TabPFNDifferentiableContextModel:
    """Adapter around TabPFN's supported differentiable-input interface."""

    def __init__(self, classifier, *, validation_kv_cache=True):
        self.classifier = classifier
        self.validation_kv_cache = bool(validation_kv_cache)
        self.validation_cache_builds = 0
        self.validation_cache_batches = 0
        self._validation_active = False

    @contextmanager
    def validation_session(self, X_context, y_context):
        """One detached, unquantized KV cache per estimator for this validation pass."""
        if not self.validation_kv_cache:
            yield None
            return
        if torch.is_grad_enabled():
            raise RuntimeError("Validation KV cache requires torch.no_grad().")
        if self._validation_active:
            raise RuntimeError("Nested validation sessions are not supported.")
        installed = version("tabpfn")
        if installed != "8.0.7":
            raise RuntimeError(f"ICD validation KV adapter supports TabPFN8.0.7; found {installed}.")
        from tabpfn.inference import InferenceEngineExplicitKVCache

        classifier = self.classifier
        context = X_context.detach().clone()
        labels = y_context.detach().clone()
        # Retain the differentiation-mode preprocessing and existing permutations.
        classifier.fit_with_differentiable_input(context, labels)
        for module in classifier.models_:
            _freeze(module)
        previous_executor = classifier.executor_
        previous_fit_mode = classifier.fit_mode
        self._validation_active = True
        cache = None
        cache_preprocessor = copy(classifier.ensemble_preprocessor_)
        cache_preprocessor.keep_fitted_cache = True
        try:
            cache = InferenceEngineExplicitKVCache(
                X_train=context, y_train=labels,
                ensemble_preprocessor=cache_preprocessor,
                models=classifier.models_, devices=classifier.devices_,
                dtype_byte_size=previous_executor.dtype_byte_size,
                force_inference_dtype=classifier.forced_inference_dtype_,
                save_peak_mem=classifier.memory_saving_mode,
                autocast=classifier.use_autocast_,
                keep_cache_on_device=True,
                maybe_quantize_kv_cache=False,
            )
            if len(cache.kv_caches) != classifier.n_estimators_:
                raise RuntimeError("Validation cache estimator count differs.")
            classifier.executor_ = cache
            classifier.fit_mode = "fit_with_cache"
            self.validation_cache_builds += 1

            def predict(queries, n_classes):
                if not self._validation_active or classifier.executor_ is not cache:
                    raise RuntimeError("Validation cache is no longer active.")
                self.validation_cache_batches += 1
                return classifier.forward(
                    queries, use_inference_mode=True, return_logits=True
                )[:, :n_classes]

            yield predict
        finally:
            # Restore gradient-capable execution even after OOM/prediction errors.
            classifier.executor_ = previous_executor
            classifier.fit_mode = previous_fit_mode
            self._validation_active = False
            cache = None

    def logits(self, X_context, y_context, X_query, n_classes: int):
        if self._validation_active:
            raise RuntimeError("Gradient/context refits cannot run inside validation.")
        self.classifier.fit_with_differentiable_input(X_context, y_context)
        for module in self.classifier.models_:
            _freeze(module)
        if not self.classifier.auto_scale_n_estimators and self.classifier.n_estimators_ != self.classifier.n_estimators:
            raise ValueError("Differentiable estimator count changed.")
        logits = self.classifier.forward(
            X_query, use_inference_mode=True, return_logits=True
        )
        return logits[:, :n_classes]


class TabDPTDifferentiableContextModel:
    """Direct differentiable adapter for the frozen TabDPT-Turbo network."""

    def __init__(self, model, *, pad_x: Callable, random_state=0):
        self.model = _freeze(model)
        self.pad_x = pad_x
        self.random_state = int(random_state)
        self._feature_indices = {}

    def _reduce_features(self, values):
        """Apply a deterministic, differentiable subset above TabDPT's feature cap."""
        n_features = values.shape[-1]
        limit = int(self.model.num_features)
        if n_features <= limit:
            return values
        indices = self._feature_indices.get(n_features)
        if indices is None:
            generator = torch.Generator(device="cpu").manual_seed(self.random_state)
            indices = torch.randperm(n_features, generator=generator)[:limit].sort().values
            self._feature_indices[n_features] = indices
        return values.index_select(-1, indices.to(values.device))

    def logits(self, X_context, y_context, X_query, n_classes: int):
        n_context = len(X_context)
        combined = torch.cat((X_context, X_query), dim=0).unsqueeze(0)
        combined = self._reduce_features(combined)
        n_features = combined.shape[-1]
        combined = self.pad_x(combined, self.model.num_features)
        labels = y_context.to(dtype=torch.float32).unsqueeze(0)
        feature_count = torch.tensor(
            [n_features], dtype=torch.long, device=combined.device
        )
        output = self.model(combined, labels, feature_count)
        logits = output[:, 0, :n_classes]
        if logits.shape != (len(X_query), n_classes):
            raise ValueError("TabDPT returned logits with an unexpected shape.")
        return logits


class TabFMDifferentiableContextModel:
    """Direct differentiable adapter for TabFM's frozen PyTorch network."""

    def __init__(self, model, *, categorical_indices=()):
        self.model = _freeze(model)
        self.categorical_indices = tuple(int(value) for value in categorical_indices)

    def logits(self, X_context, y_context, X_query, n_classes: int):
        n_context, n_features = X_context.shape
        combined = torch.cat((X_context, X_query), dim=0).unsqueeze(0)
        labels = torch.full(
            (1, len(combined[0])), -100, dtype=torch.long, device=combined.device
        )
        labels[:, :n_context] = y_context
        train_size = torch.tensor([n_context], device=combined.device)
        feature_count = torch.tensor([n_features], device=combined.device)
        categorical_mask = torch.zeros(
            (1, n_features), dtype=torch.bool, device=combined.device
        )
        if self.categorical_indices:
            categorical_mask[:, list(self.categorical_indices)] = True
        output = self.model(
            combined,
            labels,
            train_size=train_size,
            cat_mask=categorical_mask,
            d=feature_count,
        )
        logits = output[0, n_context:, :n_classes]
        if logits.shape != (len(X_query), n_classes):
            raise ValueError("TabFM returned logits with an unexpected shape.")
        return logits


def build_differentiable_context_model(
    backend,
    *,
    device="cuda",
    model_weight_path=None,
    categorical_indices=(),
    model_use_cache=True,
    random_state=0,
    n_estimators=1,
    auto_scale_n_estimators=True,
    validation_kv_cache=True,
):
    """Build a lazy-imported differentiable backend by its public name."""
    backend = str(backend).lower()
    if backend == "tabpfn":
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion

        classifier = TabPFNClassifier.create_default_for_version(
            ModelVersion.V3,
            device=device,
            n_estimators=n_estimators,
            auto_scale_n_estimators=auto_scale_n_estimators,
            **({"random_state": random_state} if not auto_scale_n_estimators else {}),
            ignore_pretraining_limits=True,
            differentiable_input=True,
            fit_mode="fit_preprocessors",
        )
        return TabPFNDifferentiableContextModel(classifier, validation_kv_cache=validation_kv_cache)
    if backend == "tabdpt":
        from tabdpt import TabDPTClassifier
        from tabdpt.utils import pad_x

        _install_tabdpt_autograd_safe_clipping()
        classifier = TabDPTClassifier(
            device=device,
            model_weight_path=model_weight_path,
            normalizer=None,
            use_flash=False,
            compile=False,
            verbose=False,
        )
        return TabDPTDifferentiableContextModel(
            classifier.model, pad_x=pad_x, random_state=random_state
        )
    if backend == "tabfm":
        from tabfm import tabfm_v1_0_0_pytorch as tabfm_model
        from tfm_cc.models.tabfm import load_tabfm_pytorch

        model = load_tabfm_pytorch(
            tabfm_model, model_weight_path, device, model_use_cache
        )
        return TabFMDifferentiableContextModel(
            model, categorical_indices=categorical_indices
        )
    raise ValueError("backend must be one of: tabpfn, tabdpt, tabfm")
