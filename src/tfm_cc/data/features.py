"""Train-fitted mixed-feature transformations."""

import numpy as np
import pandas as pd


class FeaturePreparation:
    def __init__(self, policy="modern", state=None):
        if policy not in {"modern", "legacy", "identity"}:
            raise ValueError("Unknown preprocessing policy")
        self.policy, self.state = policy, state

    def fit(self, X):
        frame = pd.DataFrame(X)
        columns = []
        for _, column in frame.items():
            if pd.api.types.is_numeric_dtype(column):
                values = column.to_numpy(dtype=float, na_value=np.nan)
                finite = values[np.isfinite(values)]
                fill = float((np.mean if self.policy == "legacy" else np.median)(finite)) if len(finite) else 0.
                filled = np.where(np.isfinite(values), values, fill)
                low, high = float(filled.min()), float(filled.max())
                columns.append(dict(type="numeric", fill=fill, minimum=low, scale=high-low or 1.,
                                    grid=float(round(high-low)) if self.policy == "legacy" and high > low and np.allclose(filled, np.round(filled)) else 0.))
            else:
                if self.policy == "identity":
                    raise ValueError("Identity preprocessing requires finite numeric features")
                columns.append(dict(type="categorical", vocabulary=sorted(column.astype("string").dropna().unique().tolist())))
        self.state = dict(schema_version=1, policy=self.policy, columns=columns,
                          names=[str(name) for name in frame.columns])
        return self

    def transform(self, X):
        frame = pd.DataFrame(X)
        if [str(name) for name in frame.columns] != self.state["names"]:
            raise ValueError("Preprocessing column order mismatch")
        if frame.shape[1] != len(self.state["columns"]):
            raise ValueError("Preprocessing feature count mismatch")
        result = np.empty(frame.shape, dtype=float)
        for index, spec in enumerate(self.state["columns"]):
            column = frame.iloc[:, index]
            if spec["type"] == "numeric":
                values = pd.to_numeric(column, errors="raise").to_numpy(dtype=float, na_value=np.nan)
                if self.policy == "identity" and not np.isfinite(values).all():
                    raise ValueError("Identity preprocessing requires finite numeric features")
                values = np.where(np.isfinite(values), values, spec["fill"])
                result[:, index] = values if self.policy == "identity" else (values-spec["minimum"])/spec["scale"]
            else:
                values = column.astype("string").map({v: i for i, v in enumerate(spec["vocabulary"])}).fillna(-1).to_numpy(dtype=float)
                result[:, index] = values / (max(1, len(spec["vocabulary"])-1) if self.policy == "legacy" else 1)
        return result

    @classmethod
    def from_state(cls, state):
        if state.get("schema_version") != 1:
            raise ValueError("Unsupported preprocessing schema")
        return cls(state["policy"], state)

    def constraints(self):
        low, high, grid = [], [], []
        for spec in self.state["columns"]:
            low.append(0.)
            if spec["type"] == "categorical":
                count = max(0, len(spec["vocabulary"])-1)
                high.append(1. if self.policy == "legacy" else float(count))
                grid.append(float(count) if self.policy == "legacy" else (1. if count else 0.))
            else:
                high.append(1.)
                grid.append(spec["grid"])
        return np.array(low), np.array(high), np.array(grid)


class FoldPreparedClassifier:
    """Fit a chosen reusable preprocessing policy inside each teacher training fold."""
    def __init__(self, factory, policy="modern"):
        self.native = factory()
        self.policy = policy

    def __getattr__(self, name):
        return getattr(self.native, name)

    def fit(self, X, y):
        self.transformer = FeaturePreparation(self.policy).fit(X)
        self.native.fit(self.transformer.transform(X), y)
        self.classes_ = self.native.classes_
        return self

    def predict_proba(self, X):
        return self.native.predict_proba(self.transformer.transform(X))
