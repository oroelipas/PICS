import numpy as np
import pandas as pd
from tfm_cc.models.tabclust import tabclust_module


def select_X_y_with_indexes(x_train, y_train, selected_indices):
    """
    Samplers operate on encoded numpy arrays and return row indices that map back
    to the original benchmark DataFrames used by downstream evaluators.
    """
    if isinstance(x_train, pd.DataFrame):
        x_sel = x_train.iloc[selected_indices]
    else:
        x_sel = x_train[selected_indices]

    if isinstance(y_train, pd.Series):
        y_sel = y_train.iloc[selected_indices]
    else:
        y_sel = y_train[selected_indices]

    return x_sel, y_sel


class TabClustPFNPreprocesor:
    """Apply the same input preprocessing used by TabClustPFNEncoder.

    This adapter makes TabClustPFN's local DataPreprocessor compatible with the
    LUCoS encoder and selector interfaces.
    """

    def __init__(
        self,
        dataset=None,
        categorical_encoding="label",
        nan_strategy="zero",
        normalization="z-norm",
        remove_zero_variance=True,
    ):
        self.dataset = dataset
        self.categorical_encoding = categorical_encoding
        self.nan_strategy = nan_strategy
        self.normalization = normalization
        self.remove_zero_variance = bool(remove_zero_variance)

    @staticmethod
    def _data_preprocessor_class():
        return tabclust_module("utils.preprocess").DataPreprocessor

    def _new_preprocessor(self):
        return self._data_preprocessor_class()(
            categorical_encoding=self.categorical_encoding,
            nan_strategy=self.nan_strategy,
            normalization=self.normalization,
            remove_zero_variance=self.remove_zero_variance,
        )

    @staticmethod
    def _to_dataframe(X):
        if isinstance(X, pd.DataFrame):
            return X.copy()
        array = np.asarray(X)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2:
            raise ValueError("TabClustPFNPreprocesor expects a two-dimensional table.")
        return pd.DataFrame(array, columns=[f"f{i}" for i in range(array.shape[1])])

    def fit(self, X, y=None):
        del y
        self._to_dataframe(X)
        return self

    def transform(self, X):
        raise NotImplementedError(
            "TabClustPFNPreprocesor is fit-per-table and only supports fit_transform."
        )

    def fit_transform(self, X, y=None):
        self.fit(X, y)
        transformed = self._new_preprocessor().fit_transform(self._to_dataframe(X))
        return np.asarray(transformed, dtype=np.float32)


class BasicPreprocessor:
    """Pass features through without encoding, scaling, or imputing values.

    The only transformation is to guarantee a two-dimensional representation:
    one-dimensional arrays become column vectors and tensors with more than two
    dimensions are flattened after the sample axis. DataFrames retain their
    columns and dtypes. This is the default for evaluators that accept the input
    representation as-is.
    """

    def __init__(self, reference_X=None, categorical_features_indices=None):
        # Common evaluator-preprocessor constructor. The pass-through
        # implementation does not need schema or categorical metadata.
        del reference_X, categorical_features_indices

    def fit(self, X, y=None):
        self.n_features_in_ = self._ensure_2d(X).shape[1]
        return self

    def transform(self, X):
        return self._ensure_2d(X)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    @staticmethod
    def _ensure_2d(values):
        if isinstance(values, pd.DataFrame):
            return values.copy()

        array = np.asarray(values)
        if array.ndim == 1:
            return array.reshape(-1, 1)
        if array.ndim > 2:
            return array.reshape(array.shape[0], -1)
        return array


class ConstantFeatureDropper(BasicPreprocessor):
    """Drop features with at most one distinct value in the fitted context.

    This preprocessor runs before each evaluator-specific preprocessor. It avoids
    fitting models on features that contain no information in the selected
    context and records the retained indices so categorical feature indices can
    be remapped to the reduced schema.

    Missing values count as a value of their own, so a feature containing one
    observed value plus missing values is retained. Numeric infinities are
    treated as missing values because downstream models may normalize them to
    NaN.
    """

    def fit(self, X, y=None):
        del y
        X = self._ensure_2d(X)
        self.n_features_in_ = X.shape[1]
        self.columns_ = tuple(X.columns) if isinstance(X, pd.DataFrame) else None

        constant_mask = np.asarray(
            [
                self._is_constant(self._column(X, index))
                for index in range(self.n_features_in_)
            ],
            dtype=bool,
        )
        self.retained_feature_indices_ = np.flatnonzero(~constant_mask)
        self.dropped_feature_indices_ = np.flatnonzero(constant_mask)
        if len(self.retained_feature_indices_) == 0:
            raise ValueError(
                "Every feature is constant in the selected training context; "
                "an evaluator cannot be fitted without features."
            )

        if self.columns_ is None:
            self.dropped_feature_names_ = tuple(
                int(index) for index in self.dropped_feature_indices_
            )
        else:
            self.dropped_feature_names_ = tuple(
                self.columns_[index] for index in self.dropped_feature_indices_
            )
        return self

    def transform(self, X):
        X = self._ensure_2d(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                "Feature count does not match the schema fitted by ConstantFeatureDropper."
            )
        if isinstance(X, pd.DataFrame):
            if self.columns_ is None or tuple(X.columns) != self.columns_:
                raise ValueError(
                    "DataFrame columns do not match the schema fitted by "
                    "ConstantFeatureDropper."
                )
            return X.iloc[:, self.retained_feature_indices_]
        return np.asarray(X)[:, self.retained_feature_indices_]

    def remap_feature_indices(self, feature_indices):
        """Map indices from the input schema to the retained output schema."""
        requested_indices = {int(index) for index in feature_indices}
        return tuple(
            new_index
            for new_index, original_index in enumerate(self.retained_feature_indices_)
            if int(original_index) in requested_indices
        )

    @staticmethod
    def _column(X, index):
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, index]
        return pd.Series(np.asarray(X)[:, index]).infer_objects()

    @staticmethod
    def _is_constant(series):
        if pd.api.types.is_numeric_dtype(series):
            series = series.replace([np.inf, -np.inf], np.nan)
        return series.nunique(dropna=False) <= 1


class OneHotEncodingPreprocessor(BasicPreprocessor):
    """One-hot encode DataFrame columns without scaling or imputing values.

    The dummy-column schema is learned from the data passed to ``fit``. During
    ``transform``, missing dummy columns are filled with zero and columns not
    observed during fitting are discarded, keeping train and test shapes aligned.
    Numeric columns keep their original scale. This lightweight transformation is
    used by models such as logistic regression when separate normalization is not
    required.
    """

    def fit(self, X, y=None):
        X = self._ensure_2d(X)
        if isinstance(X, pd.DataFrame):
            X_encoded = pd.get_dummies(X, drop_first=True).astype("float32")
            self.columns_ = X_encoded.columns
            self.n_features_in_ = len(self.columns_)
        else:
            self.columns_ = None
            self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = self._ensure_2d(X)
        if isinstance(X, pd.DataFrame):
            X_encoded = pd.get_dummies(X, drop_first=True)
            X_encoded = X_encoded.reindex(columns=self.columns_, fill_value=0).astype("float32")
            return X_encoded.values
        return X

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)


class CategoricalDtypePreprocessor(BasicPreprocessor):
    """Prepare native categorical DataFrames for XGBoost.

    Category vocabularies are learned from ``reference_X``, normally the complete
    training fold, so every selected context and test set uses the same mapping.
    String, boolean, and other category labels are replaced with stable integer
    codes while their pandas ``category`` dtype is preserved. Consequently,
    XGBoost with ``enable_categorical=True`` treats them as categories rather than
    ordered numeric features. Numeric columns are left unchanged and are not
    scaled or imputed because tree models and XGBoost handle them directly.
    """

    def __init__(self, reference_X, categorical_features_indices):
        reference_X = self._ensure_2d(reference_X)
        if not isinstance(reference_X, pd.DataFrame):
            raise TypeError("CategoricalDtypePreprocessor requires a pandas DataFrame reference.")

        self.columns_ = tuple(reference_X.columns)
        self.categorical_features_indices = tuple(
            int(index) for index in categorical_features_indices
        )
        self.categories_ = {}
        for index in self.categorical_features_indices:
            series = reference_X.iloc[:, index]
            # Learn category values from the full training fold only. A pandas
            # Categorical may retain categories that occur exclusively in test.
            categories = pd.Index(pd.unique(series.dropna().astype(object)))
            self.categories_[index] = categories
        self.n_features_in_ = len(self.columns_)

    def fit(self, X, y=None):
        X = self._ensure_2d(X)
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CategoricalDtypePreprocessor only accepts pandas DataFrames.")
        if tuple(X.columns) != self.columns_:
            raise ValueError("Categorical columns do not match the reference feature schema.")
        return self

    def transform(self, X):
        X = self._ensure_2d(X)
        if not isinstance(X, pd.DataFrame):
            raise TypeError("CategoricalDtypePreprocessor only accepts pandas DataFrames.")
        if tuple(X.columns) != self.columns_:
            raise ValueError("Categorical columns do not match the reference feature schema.")

        X = X.copy()
        for index, categories in self.categories_.items():
            column = X.columns[index]
            categorical = pd.Categorical(X[column], categories=categories)
            X[column] = pd.Categorical.from_codes(
                categorical.codes,
                categories=range(len(categories)),
            )
        return X


class OrdinalEncodingPreprocessor(BasicPreprocessor):
    """Prepare an entirely numeric DataFrame for TabPFN evaluators.

    Category vocabularies are learned from ``reference_X`` (normally the full
    training fold), while ``fit`` may receive only a selected few-shot context.
    Categorical values are replaced with stable float32 ordinal codes and numeric
    columns are coerced to float32 without scaling. Unknown and missing categories
    are represented as NaN, keeping them distinct from every observed category.
    The evaluator still passes ``categorical_features_indices`` to TabPFN, so the
    codes are treated as categorical values rather than ordered measurements.
    """

    def __init__(self, reference_X, categorical_features_indices):
        reference_X = self._ensure_2d(reference_X)
        if not isinstance(reference_X, pd.DataFrame):
            raise TypeError("OrdinalEncodingPreprocessor requires a pandas DataFrame reference.")

        self.columns_ = tuple(reference_X.columns)
        self.categorical_features_indices = tuple(
            int(index) for index in categorical_features_indices
        )
        invalid_indices = [
            index
            for index in self.categorical_features_indices
            if index < 0 or index >= len(self.columns_)
        ]
        if invalid_indices:
            raise ValueError(f"Categorical feature indices are out of bounds: {invalid_indices}")

        self.categories_ = {}
        for index in self.categorical_features_indices:
            series = reference_X.iloc[:, index]
            self.categories_[index] = pd.Index(
                pd.unique(series.dropna().astype(object))
            )
        self.n_features_in_ = len(self.columns_)

    def fit(self, X, y=None):
        del y
        self._validate_schema(X)
        return self

    def transform(self, X):
        X = self._validate_schema(X).copy()
        categorical_indices = set(self.categorical_features_indices)

        for index, column in enumerate(self.columns_):
            if index in categorical_indices:
                encoded = pd.Categorical(
                    X[column].astype(object),
                    categories=self.categories_[index],
                ).codes.astype(np.float32)
                encoded[encoded < 0] = np.nan
                X[column] = encoded
            else:
                X[column] = pd.to_numeric(X[column], errors="coerce").astype(np.float32)

        return X

    def _validate_schema(self, X):
        X = self._ensure_2d(X)
        if not isinstance(X, pd.DataFrame):
            raise TypeError("OrdinalEncodingPreprocessor only accepts pandas DataFrames.")
        if tuple(X.columns) != self.columns_:
            raise ValueError("Evaluator features do not match the reference feature schema.")
        return X


class TabularDistancePreprocessor:
    """Build a scaled, fully numeric matrix for distance-based tabular methods.

    Numeric columns are coerced to numbers, mean-imputed, and optionally
    standardized using statistics learned during ``fit``. Categorical columns are mode-imputed and
    one-hot encoded with a fixed training schema. The result is a float32 NumPy
    array suitable for KNN and for instance-selection algorithms whose distances
    would otherwise be dominated by features with large numeric scales.

    Column roles can come from explicit column lists, dataset metadata, or the
    evaluator interface (``reference_X`` plus ``categorical_features_indices``).
    The reference identifies column roles only; imputation statistics, scaling
    parameters, and category values are learned from the data passed to ``fit``.
    """

    def __init__(
        self,
        dataset=None,
        num_cols=None,
        categorical_cols=None,
        reference_X=None,
        categorical_features_indices=None,
        standardize_numeric=True,
    ):
        self.dataset = dataset
        self.num_cols = list(num_cols) if num_cols is not None else None
        self.categorical_cols = (
            list(categorical_cols) if categorical_cols is not None else None
        )
        self.standardize_numeric = bool(standardize_numeric)
        if reference_X is not None and self.num_cols is None and self.categorical_cols is None:
            reference_X = self._validate_dataframe(reference_X)
            categorical_features_indices = tuple(
                int(index) for index in (categorical_features_indices or ())
            )
            invalid_indices = [
                index
                for index in categorical_features_indices
                if index < 0 or index >= reference_X.shape[1]
            ]
            if invalid_indices:
                raise ValueError(f"Categorical feature indices are out of bounds: {invalid_indices}")

            categorical_index_set = set(categorical_features_indices)
            self.categorical_cols = [
                column
                for index, column in enumerate(reference_X.columns)
                if index in categorical_index_set
            ]
            self.num_cols = [
                column
                for index, column in enumerate(reference_X.columns)
                if index not in categorical_index_set
            ]

    def fit(self, X, y=None):
        X = self._validate_dataframe(X)
        self.input_columns_ = list(X.columns)
        self._resolve_columns(X)

        numeric = self._numeric_frame(X)
        self.numeric_means_ = numeric.mean(axis=0).fillna(0.0)
        self.numeric_stds_ = numeric.std(axis=0, ddof=0).replace(0.0, 1.0).fillna(1.0)

        self.category_fill_values_ = {}
        self.categories_ = {}
        for col in self.categorical_columns_:
            series = X[col].astype(object)
            mode = series.dropna().mode()
            fill_value = mode.iloc[0] if len(mode) else "__missing__"
            self.category_fill_values_[col] = fill_value
            filled = self._fill_categorical_missing(series, fill_value)
            self.categories_[col] = pd.Index(pd.unique(filled))

        self.output_columns_ = list(self.numeric_columns_)
        for col in self.categorical_columns_:
            self.output_columns_.extend([f"{col}_{category}" for category in self.categories_[col]])
        self.n_features_in_ = len(self.input_columns_)
        self.n_features_out_ = len(self.output_columns_)
        return self

    def transform(self, X):
        X = self._validate_dataframe(X)
        missing_columns = [col for col in self.input_columns_ if col not in X.columns]
        if missing_columns:
            raise ValueError(
                f"TabularDistancePreprocessor received a DataFrame missing columns: {missing_columns}"
            )

        parts = []
        if self.numeric_columns_:
            numeric = self._numeric_frame(X)
            numeric = numeric.fillna(self.numeric_means_)
            if self.standardize_numeric:
                numeric = (numeric - self.numeric_means_) / self.numeric_stds_
            parts.append(numeric.to_numpy(dtype=np.float32))

        for col in self.categorical_columns_:
            filled = self._fill_categorical_missing(
                X[col],
                self.category_fill_values_[col],
            )
            categorical = pd.Categorical(filled, categories=self.categories_[col])
            encoded = pd.get_dummies(categorical, dtype=np.float32)
            parts.append(encoded.to_numpy(dtype=np.float32))

        if not parts:
            return np.empty((len(X), 0), dtype=np.float32)
        return np.concatenate(parts, axis=1).astype(np.float32, copy=False)

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)

    @staticmethod
    def _validate_dataframe(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("TabularDistancePreprocessor only accepts pandas DataFrame inputs.")
        return X

    def _resolve_columns(self, X):
        if self.num_cols is not None or self.categorical_cols is not None:
            num_cols = self.num_cols or []
            categorical_cols = self.categorical_cols or []
        elif self.dataset is not None:
            num_cols = getattr(self.dataset, "num_cols", [])
            categorical_cols = getattr(self.dataset, "categorical_cols", [])
        else:
            num_cols = [col for col in X.columns if pd.api.types.is_numeric_dtype(X[col])]
            categorical_cols = [col for col in X.columns if col not in num_cols]

        self.numeric_columns_ = [col for col in num_cols if col in X.columns]
        self.categorical_columns_ = [
            col for col in categorical_cols if col in X.columns
        ]

        assigned_columns = set(self.numeric_columns_) | set(self.categorical_columns_)
        for col in X.columns:
            if col in assigned_columns:
                continue
            if pd.api.types.is_numeric_dtype(X[col]):
                self.numeric_columns_.append(col)
            else:
                self.categorical_columns_.append(col)
            assigned_columns.add(col)

    def _numeric_frame(self, X):
        if not self.numeric_columns_:
            return pd.DataFrame(index=X.index)
        return X[self.numeric_columns_].apply(pd.to_numeric, errors="coerce")

    @staticmethod
    def _fill_categorical_missing(series, fill_value):
        values = series.to_numpy(dtype=object, copy=True)
        values[pd.isna(values)] = fill_value
        return pd.Series(values, index=series.index, dtype=object)
