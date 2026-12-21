"""Run a short PICS search on CPU with GaussianNB as teacher and student."""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB

from tfm_cc.pics import GenerationRequest, PICSCompressor


def main():
    X, y = load_iris(return_X_y=True)
    split = StratifiedKFold(5, shuffle=True, random_state=0)
    train, test = next(split.split(X, y))
    request = GenerationRequest(X[train], y[train], budget=12, seed=4)
    compressor = PICSCompressor(
        teacher_factory=GaussianNB,
        classifier_factory=GaussianNB,
        population_size=6,
        max_iterations=1,
    )
    result = compressor.compress(request)
    assert result.X_context.shape == (12, 4)
    assert result.y_context.shape == (12,)
    assert np.isfinite(result.X_context).all()
    print(f"PICS: {len(train)} training rows -> {len(result.y_context)} prototypes")
    print(f"Held out: {len(test)} rows")


if __name__ == "__main__":
    main()
