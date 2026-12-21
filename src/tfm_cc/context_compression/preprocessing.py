"""Reusable train-fitted transforms; each context method chooses its policy."""
from dataclasses import replace
import numpy as np
from sklearn.model_selection import train_test_split

from tfm_cc.data.features import FeaturePreparation as FeaturePreparation
from tfm_cc.data.features import FoldPreparedClassifier as FoldPreparedClassifier


def prepare_for_method(request, *, policy="modern", validation_fraction=.2, require_validation=False):
    """Called by a method, never by generic orchestration; no test inputs."""
    from .api import GenerationRequest, CompressionRequest
    if not isinstance(request, GenerationRequest):
        # Low-level numeric optimizer requests are already explicitly prepared.
        return request, None
    X, y = request.X_train, request.y_train
    train = np.arange(len(y))
    Xv, yv = request.X_validation, request.y_validation
    if require_validation and Xv is None:
        train, validation = train_test_split(np.arange(len(y)), test_size=validation_fraction,
                                            stratify=y, random_state=request.seed)
        Xv, yv = X.iloc[validation], y[validation]
        X, y = X.iloc[train], y[train]
    # PICS uses full training data for its internal OOF/student objective.
    if not require_validation:
        Xv, yv = X, y
    transform = FeaturePreparation(policy).fit(X)
    transform.training_positions = train
    prepared = CompressionRequest(transform.transform(X), y, request.budget,
        transform.transform(Xv), yv, seed=request.seed)
    return prepared, transform


def with_preparation(result, transform):
    if transform is None:
        return result
    indices = None if result.source_indices is None else transform.training_positions[result.source_indices]
    return replace(result, source_indices=indices, metadata={**result.metadata, "query_transform": transform.state})
