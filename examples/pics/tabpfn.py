"""Check the real TabPFNv3 teacher and student on a small CPU input."""

from tempfile import TemporaryDirectory

import numpy as np
from sklearn.datasets import load_iris

from tfm_cc.pics import GenerationRequest, PICSCompressor


def main():
    X, y = load_iris(return_X_y=True)
    # Ten training examples per class, with no external data download.
    rows = np.concatenate([np.flatnonzero(y == label)[:10] for label in np.unique(y)])
    request = GenerationRequest(X[rows], y[rows], budget=6, seed=4)
    with TemporaryDirectory() as cache:
        compressor = PICSCompressor(
            teacher_model={"device": "cpu"},
            student_model={"device": "cpu"},
            cache_directory=cache,
            population_size=6,
            max_iterations=1,
        )
        result = compressor.compress(request)
    assert result.X_context.shape == (6, 4)
    assert result.y_context.shape == (6,)
    assert np.isfinite(result.X_context).all()
    assert np.isfinite(result.metadata["fitness"])
    assert result.metadata["teacher_model"]["n_estimators"] == 8
    assert result.metadata["student_model"]["n_estimators"] == 2
    print("PICS with TabPFNv3: 30 rows -> 6 prototypes")


if __name__ == "__main__":
    main()
