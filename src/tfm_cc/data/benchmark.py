"""Official OpenML task splits and training-only mixed-feature preparation."""

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

SUITES = {"openml-cc18": 99, "tabarena": 457}


class UnsupportedTaskError(ValueError):
    """A requested benchmark task is outside the classification protocol."""


@dataclass
class PreparedBenchmark:
    X: np.ndarray
    y: np.ndarray
    train_indices: np.ndarray
    validation_indices: np.ndarray
    test_indices: np.ndarray
    metadata: dict

    def subset(self, indices):
        return self.X[indices], self.y[indices]

    @property
    def outer_train_indices(self):
        return np.concatenate((self.train_indices, self.validation_indices))


def prepare_benchmark(X, y, pool_indices, test_indices, *, seed=0,
                      validation_size=0.2, categorical_indices=(), metadata=None,
                      validation_seed=None, preprocessing="modern",
                      preprocessing_fit="inner_train"):
    """Fit imputation, category vocabulary and min-max scaling on train only.

    Preserve column positions. Missing/unknown categories map to -1. Constant
    and entirely missing numeric columns remain present. Out-of-range held-out
    numeric values are intentionally not clipped.
    """
    X = pd.DataFrame(X).copy()
    y = np.asarray(y)
    pool = np.asarray(pool_indices, dtype=int)
    test = np.asarray(test_indices, dtype=int)
    if preprocessing not in {"modern", "legacy"}:
        raise ValueError("preprocessing must be modern or legacy.")
    if len(X) != len(y) or pd.isna(y).any():
        raise ValueError("Features/labels must align and labels cannot be missing.")
    for indices in (pool, test):
        if (indices.ndim != 1 or len(indices) == 0 or len(np.unique(indices)) != len(indices)
                or indices.min() < 0 or indices.max() >= len(X)):
            raise ValueError("Invalid or duplicate row indices.")
    if np.intersect1d(pool, test).size:
        raise ValueError("Outer train/test indices overlap.")
    if not 0 <= validation_size < 1:
        raise ValueError("validation_size must lie in [0, 1).")
    if preprocessing_fit not in {"inner_train", "outer_train"}:
        raise ValueError("preprocessing_fit must be inner_train or outer_train.")
    if validation_size == 0:
        train, validation = pool.copy(), np.array([], dtype=int)
    else:
        train, validation = train_test_split(
            pool, test_size=validation_size, stratify=y[pool],
            random_state=seed if validation_seed is None else validation_seed,
        )
    fit_indices = pool if preprocessing_fit == "outer_train" else train
    encoder = LabelEncoder().fit(y[train])
    if len(encoder.classes_) < 2:
        raise ValueError("Classification requires at least two classes.")
    encoded = encoder.transform(y)
    for indices in (validation, test):
        if len(indices) == 0:
            continue
        if not np.array_equal(np.unique(encoded[indices]), np.arange(len(encoder.classes_))):
            raise ValueError("Every split must contain every training class for AUC.")
    categorical = sorted(
        set(int(i) for i in categorical_indices)
        | {j for j in range(X.shape[1])
           if not pd.api.types.is_numeric_dtype(X.iloc[:, j])}
    )
    if any(i < 0 or i >= X.shape[1] for i in categorical):
        raise ValueError("Categorical column index out of bounds.")
    result = np.empty(X.shape, dtype=float)
    parameters = []
    for j in range(X.shape[1]):
        column = X.iloc[:, j]
        if j in categorical:
            values = column.astype("string")
            vocabulary = sorted(values.iloc[fit_indices].dropna().unique().tolist())
            mapping = {value: i for i, value in enumerate(vocabulary)}
            encoded_values = values.map(mapping).fillna(-1).to_numpy(dtype=float)
            intervals = max(0, len(vocabulary) - 1)
            if preprocessing == "legacy":
                result[:, j] = encoded_values / (intervals or 1)
            else:
                result[:, j] = encoded_values
            parameters.append({"type": "categorical", "vocabulary": vocabulary,
                               "unknown": -1, "scaled": preprocessing == "legacy"})
        else:
            values = pd.to_numeric(column, errors="raise").to_numpy(
                dtype=float, na_value=np.nan, copy=True
            )
            values[~np.isfinite(values)] = np.nan
            observed = values[fit_indices]
            fill = (float(np.nanmean(observed)) if preprocessing == "legacy"
                    else float(np.nanmedian(observed))) if np.isfinite(observed).any() else 0.0
            values = np.where(np.isnan(values), fill, values)
            minimum, maximum = float(values[fit_indices].min()), float(values[fit_indices].max())
            scale = maximum - minimum or 1.0
            result[:, j] = (values - minimum) / scale
            parameters.append({
                "type": "numeric",
                ("mean" if preprocessing == "legacy" else "median"): fill,
                "min": minimum, "scale": scale,
                "grid": (float(round(maximum - minimum))
                         if preprocessing == "legacy" and maximum > minimum
                         and np.allclose(values[fit_indices],
                                         np.round(values[fit_indices])) else 0.0),
            })
    digest = hashlib.sha256(pd.util.hash_pandas_object(X, index=True).values.tobytes()
                            + pd.util.hash_pandas_object(pd.Series(y), index=True).values.tobytes()).hexdigest()
    info = dict(metadata or {})
    info.update(data_sha256=digest, categorical_indices=categorical,
                feature_names=[str(c) for c in X.columns], preprocessing=parameters,
                classes=encoder.classes_.tolist(),
                preprocessing_fit=("outer_train" if preprocessing_fit == "outer_train"
                                   or validation_size == 0 else "inner_train_only"),
                n_outer_train=len(pool), n_inner_train=len(train),
                n_validation=len(validation),
                validation_size=float(validation_size),
                preprocessing_mode=preprocessing,
                validation_seed=seed if validation_seed is None else validation_seed)
    return PreparedBenchmark(result, encoded, train, validation, test, info)


def resolve_tasks(suite=None, task_ids=None):
    import openml
    if suite is None:
        if not task_ids:
            raise ValueError("Provide a suite or explicit OpenML task IDs.")
        return list(dict.fromkeys(map(int, task_ids)))
    suite_id = SUITES.get(str(suite), suite)
    if isinstance(suite_id, str) and suite_id.isdigit():
        suite_id = int(suite_id)
    # A pinned TabArena manifest avoids a live suite query for explicitly
    # selected tasks. Task data and official splits still come from OpenML.
    task_file = os.environ.get("TABARENA_TASK_FILE") if suite_id == 457 and task_ids else None
    if task_file:
        available = [
            int(line.split("#", 1)[0].strip())
            for line in Path(task_file).read_text().splitlines()
            if line.split("#", 1)[0].strip()
        ]
    else:
        available = list(map(int, openml.study.get_suite(suite_id).tasks))
    if task_ids:
        missing = set(task_ids) - set(available)
        if missing:
            raise ValueError(f"Tasks are outside the requested suite: {sorted(missing)}")
        return list(dict.fromkeys(map(int, task_ids)))
    return available


def load_openml_benchmark(task_id, *, repeat=0, fold=0, sample=0, seed=0,
                          validation_size=0.2, validation_seed=None,
                          preprocessing="modern", preprocessing_fit="inner_train"):
    import openml
    task = openml.tasks.get_task(int(task_id))
    if int(getattr(task.task_type_id, "value", task.task_type_id)) != 1:
        raise UnsupportedTaskError(f"Task {task_id} is not supervised classification.")
    dataset = task.get_dataset()
    X, y, categorical, _ = dataset.get_data(dataset_format="dataframe", target=task.target_name)
    pool, test = task.get_train_test_split_indices(repeat=repeat, fold=fold, sample=sample)
    return prepare_benchmark(
        X, y, pool, test, seed=seed, validation_size=validation_size,
        validation_seed=validation_seed, preprocessing=preprocessing,
        preprocessing_fit=preprocessing_fit,
        categorical_indices=np.flatnonzero(categorical),
        metadata={"task_id": int(task_id), "dataset_id": int(dataset.dataset_id),
                  "dataset_name": dataset.name, "dataset_version": dataset.version,
                  "repeat": repeat, "fold": fold, "sample": sample, "split_source": "OpenML official task"},
    )
