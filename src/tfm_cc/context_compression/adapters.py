"""Method-owned Random and ICD preparation and optimization."""
from .api import CompressionResult
from .preprocessing import prepare_for_method, with_preparation
from tfm_cc.supervised_context_selection.baselines import stratified_random_context


def initial_context(request):
    if request.X_initial is not None:
        return request.X_initial, request.y_initial
    X, y, _ = stratified_random_context(request.X_train, request.y_train, request.budget, random_state=request.seed)
    return X, y


class RandomCompressor:
    def __init__(self, *, preprocessing="modern"):
        self.preprocessing = preprocessing

    def compress(self, request):
        prepared, transform = prepare_for_method(request, policy=self.preprocessing)
        X, y, indices = stratified_random_context(prepared.X_train, prepared.y_train, prepared.budget, random_state=prepared.seed)
        return with_preparation(CompressionResult(X, y, "random", request.budget, indices), transform)


class ICDCompressor:
    def __init__(self, *, backend="tabdpt", model=None, gradient_model_factory=None,
                 preprocessing="modern", validation_fraction=.2, **options):
        self.backend, self.model = backend, model or {}
        self.gradient_model_factory = gradient_model_factory
        self.preprocessing, self.validation_fraction = preprocessing, validation_fraction
        self.options = options

    def compress(self, request):
        from tfm_cc.synthetic_context_generation.icd import ICDContextOptimizer
        from functools import partial
        from tfm_cc.synthetic_context_generation.differentiable_models import build_differentiable_context_model
        prepared, transform = prepare_for_method(request, policy=self.preprocessing,
            validation_fraction=self.validation_fraction, require_validation=True)
        if transform is None and self.gradient_model_factory is None and getattr(request, "gradient_model_factory", None) is None:
            raise ValueError("ICD requires a differentiable model factory for a low-level request")
        factory = (self.gradient_model_factory or getattr(request, "gradient_model_factory", None)
                   or partial(build_differentiable_context_model, self.backend, **self.model))
        X, y = initial_context(prepared)
        options = dict(random_state=request.seed, **self.options)
        if transform is not None:
            low, high, _ = transform.constraints()
            options.setdefault("bounds", (low, high))
            options.setdefault("categorical_mask", [spec["type"] == "categorical" for spec in transform.state["columns"]])
        result = ICDContextOptimizer(factory, **options).optimize(
            X, y, prepared.X_train, prepared.y_train, prepared.X_validation, prepared.y_validation)
        return with_preparation(CompressionResult(result.X_context, result.y_context, "icd", request.budget,
            metadata=dict(result.metadata, fitness=result.fitness, objective="cross_entropy", selection_metric="validation_auc")), transform)


class FullContextCompressor:
    """Keep every training row; preprocessing is fitted only on this full train."""
    def __init__(self,preprocessing='legacy'):
        self.preprocessing=preprocessing

    def compress(self,request):
        from .preprocessing import prepare_for_method,with_preparation
        from .api import CompressionResult
        import numpy as np
        if request.budget!=len(request.y_train):
            raise ValueError('Full context requires a budget equal to all training rows')
        prepared,transform=prepare_for_method(request,policy=self.preprocessing)
        return with_preparation(CompressionResult(prepared.X_train,prepared.y_train,'full',request.budget,
            source_indices=np.arange(len(prepared.y_train)),metadata=dict(percentage=100.,context_source_pool='outer_train',context_cap=None)),transform)
