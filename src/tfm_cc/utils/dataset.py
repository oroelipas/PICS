import os
from tfm_cc.utils.paths import datasets_folder
os.environ["OPENML_CACHE_DIR"] = str(datasets_folder / "openml")
import logging
import numpy as np
import pandas as pd
from tfm_cc.utils.evaluation import imbalance_ratio

logger = logging.getLogger("tfm_cc")


def _import_openml():
    import openml

    return openml


def _save_datasets_info_excel(path, datasets_info: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    datasets_info.to_excel(path, index=False)


DATASET_DISTRIBUTION_COLUMNS = [
    "kurtosis",
    "skewness",
    "tail_ratio",
    "MeanTailRat99_01",
]

SUITE_INFO_COLUMNS = [
    'task_id',
    'dataset_id',
    'dataset_name',
    'task_type',
    'n_samples',
    'n_features',
    'size',
    'dist_matrix_size',
    'cols_num',
    'cols_cat',
    'cols_bin',
    'prop_cat',
    'n_classes',
    'imbalance_ratio',
    'nan_ratio',
    *DATASET_DISTRIBUTION_COLUMNS,
    'split_repeats',
    'split_folds',
    'split_samples',
]


def _safe_nanmean(values) -> float:
    values = pd.to_numeric(pd.Series(values), errors="coerce").replace([np.inf, -np.inf], np.nan)
    if values.dropna().empty:
        return np.nan
    return float(values.mean(skipna=True))


def _dataset_distribution_stats(X: pd.DataFrame, num_cols) -> dict[str, float]:
    numeric = X[list(num_cols)].apply(pd.to_numeric, errors="coerce") if len(num_cols) else pd.DataFrame()
    if numeric.empty:
        return {column: np.nan for column in DATASET_DISTRIBUTION_COLUMNS}

    # pandas considers bool columns numeric, but NumPy cannot interpolate their
    # quantiles because boolean subtraction is undefined. Treat 0/1 values as
    # floats for these descriptive statistics.
    bool_cols = numeric.select_dtypes(include=["bool"]).columns
    if len(bool_cols):
        numeric[bool_cols] = numeric[bool_cols].astype("float64")

    quantiles = numeric.quantile([0.01, 0.05, 0.25, 0.75, 0.95, 0.99], numeric_only=True)
    iqr = (quantiles.loc[0.75] - quantiles.loc[0.25]).replace(0, np.nan)
    tail_ratio = (quantiles.loc[0.95] - quantiles.loc[0.05]) / iqr
    mean_tail_rat_99_01 = (quantiles.loc[0.99] - quantiles.loc[0.01]) / iqr

    return {
        "kurtosis": _safe_nanmean(numeric.kurtosis().abs()),
        "skewness": _safe_nanmean(numeric.skew().abs()),
        "tail_ratio": _safe_nanmean(tail_ratio),
        "MeanTailRat99_01": _safe_nanmean(mean_tail_rat_99_01),
    }


def _dist_matrix_size_GB(n_train) -> float:
    n_train = int(n_train)
    return (n_train * n_train * np.dtype(np.float32).itemsize) / (2**30) # size in GB


def Benchmark(suitename, **kwargs):
    """
    Backward-compatible benchmark factory.
    """
    if str(suitename) == "toybenchmark":
        return ToyBenchmark(**kwargs)
    return OpenMLBenchmark(suitename, **kwargs)


class BaseBenchmark:
    def _set_filter_attrs(
        self,
        *,
        only_classification=True,
        min_samples=None,
        max_samples=None,
        min_features=None,
        max_features=None,
        min_size=None,
        max_size=None,
        max_classes=None,
        min_ir=None,
        max_ir=None,
        dataset_names=None,
        lite=False,
        sort_by="size",
        ascending=True,
        verbose=True,
    ):
        self.only_classification = only_classification
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.min_features = min_features
        self.max_features = max_features
        self.min_size = min_size
        self.max_size = max_size
        self.max_classes = max_classes
        self.min_ir = min_ir
        self.max_ir = max_ir
        if dataset_names is None:
            self.dataset_names = None
        elif isinstance(dataset_names, str):
            self.dataset_names = [dataset_names]
        else:
            self.dataset_names = [str(dataset_name) for dataset_name in dataset_names]
        self.lite = lite
        if sort_by is None:
            sort_by = "size"
        self.sort_by = [sort_by] if isinstance(sort_by, str) else list(sort_by)
        self.verbose = verbose
        self.ascending = ascending

    def filter_datasets_info(self):
        """
        Get datasets from the metadata table with the specified conditions.
        """
        self.datasets_info_filtered = self.datasets_info.copy()
        num_total_datasets = len(self.datasets_info_filtered)

        if self.only_classification:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['task_type'] == 'classification']
        if self.min_samples is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['n_samples'] >= self.min_samples]
        if self.max_samples is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['n_samples'] < self.max_samples]
        if self.min_features is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['n_features'] >= self.min_features]
        if self.max_features is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['n_features'] <= self.max_features]
        if self.min_size is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['size'] >= self.min_size]
        if self.max_size is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['size'] <= self.max_size]
        if self.max_classes is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['n_classes'] <= self.max_classes]
        if self.min_ir is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['imbalance_ratio'] >= self.min_ir]
        if self.max_ir is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[self.datasets_info_filtered['imbalance_ratio'] <= self.max_ir]
        if self.dataset_names is not None:
            self.datasets_info_filtered = self.datasets_info_filtered[
                self.datasets_info_filtered['dataset_name'].astype(str).isin(self.dataset_names)
            ]
            if self.datasets_info_filtered.empty:
                logger.warning(
                    "Dataset name filtering left benchmark '%s' with 0 datasets.",
                    self.suitename,
                )

        missing_sort_columns = [
            column for column in self.sort_by if column not in self.datasets_info_filtered.columns
        ]
        if missing_sort_columns:
            raise ValueError(
                f"Cannot sort benchmark datasets by missing column(s): {missing_sort_columns}. "
                f"Available columns: {list(self.datasets_info_filtered.columns)}"
            )

        self.datasets_info_filtered = self.datasets_info_filtered.sort_values(
            by=self.sort_by,
            ascending=self.ascending,
        ).reset_index(drop=True)
        self.num_of_filtered_datasets = len(self.datasets_info_filtered)

        if self.verbose:
            logger.info(f"Number of datasets: {len(self.datasets_info_filtered)}/{num_total_datasets}")
            logger.info("DATASETS: %s", self.datasets_info_filtered["dataset_name"].values)


class OpenMLBenchmark(BaseBenchmark):
    """
    OpenML-CC18 or tabarena-v0.1
    """
    def __init__(self, suitename, only_classification=True, min_samples=None, max_samples=None, min_features=None, max_features=None, min_size=None, max_size=None, max_classes=None, min_ir=None, max_ir=None, dataset_names=None, lite=False, sort_by="size", ascending=True, verbose=True, **kwargs):
        self.suitename = suitename
        # In the future we could also allow regression.
        # We would need to rename the AUC column and add a 'metric' column indicating which metric was used (AUC or RMSE?, R2?)
        # but the number of instances would no longer be chosen based on the number of classes.
        self._set_filter_attrs(
            only_classification=only_classification,
            min_samples=min_samples,
            max_samples=max_samples,
            min_features=min_features,
            max_features=max_features,
            min_size=min_size,
            max_size=max_size,
            max_classes=max_classes,
            min_ir=min_ir,
            max_ir=max_ir,
            dataset_names=dataset_names,
            lite=lite,
            sort_by=sort_by,
            ascending=ascending,
            verbose=verbose,
        )
        self.excel_path = datasets_folder / f'{self.suitename}.xlsx'
        self.suite = None
        self.tasks = []

        if suitename == "OpenML-CC18":
            self.n_folds = 10
        elif suitename == "tabarena-v0.1":
            self.n_folds = 3
        else:
            self.n_folds = None

        suite_info_found = self.load_suite_info()
        if suite_info_found:
            self.tasks = self.datasets_info["task_id"].dropna().astype(int).tolist()
            if self.verbose:
                logger.info(f"Loaded suite info from {self.excel_path}. Skipping OpenML suite metadata request.")
        else:
            # only once
            if self.verbose:
                logger.info(f"Suite info not found in {self.excel_path}. Downloading suite and saving info in excel file.")
            self._load_suite_from_openml()
            self.download_suite()
        
        self.filter_datasets_info()

    def _load_suite_from_openml(self):
        openml = _import_openml()
        try:
            self.suite = openml.study.get_suite(self.suitename)
            self.tasks = self.suite.tasks
        except Exception as exc:
            logger.warning(
                "Could not load OpenML suite metadata for %s. If %s exists, it will be used to run offline; "
                "otherwise the benchmark cannot be initialized. Original error: %s",
                self.suitename,
                self.excel_path,
                exc,
            )
            raise

    def download_suite(self):
        #Download the suite of datasets in the OpenML cache folder and save the datasets info in an excel file.

        rows = []
        if self.verbose:
            logger.info(f"Downloading suite {self.suitename} and saving info in excel file.")
        for task_id in self.tasks:    
            dataset = Dataset(self.suitename, task_id, self.lite)

            rows.append([
                task_id,
                dataset.id,
                dataset.name,
                dataset.task_type,
                dataset.X.shape[0],
                dataset.X.shape[1],
                dataset.X.shape[0] * dataset.X.shape[1],
                dataset.dist_matrix_size,
                len(dataset.num_cols),
                len(dataset.cat_cols),
                len(dataset.bin_cols),
                dataset.prop_cat,
                dataset.num_classes,
                dataset.imbalance_ratio,
                dataset.nan_ratio,
                dataset.kurtosis,
                dataset.skewness,
                dataset.tail_ratio,
                dataset.MeanTailRat99_01,
                dataset.n_repeats,
                dataset.full_folds,
                dataset.split_samples,
            ])

        self.datasets_info = pd.DataFrame(rows, columns=SUITE_INFO_COLUMNS)

        _save_datasets_info_excel(self.excel_path, self.datasets_info)
        if self.verbose:
            logger.info(f"Suite {self.suitename} downloaded and info saved in {self.excel_path}.")


    def load_suite_info(self):
        try:
            self.datasets_info = pd.read_excel(self.excel_path)
            missing_columns = [
                column for column in SUITE_INFO_COLUMNS if column not in self.datasets_info.columns
            ]
            if missing_columns:
                logger.warning(
                    "Suite info in %s is missing expected column(s) %s. "
                    "Downloading the benchmark again to regenerate the Excel file.",
                    self.excel_path,
                    missing_columns,
                )
                return False
            return True
        except FileNotFoundError:
            return False


    def get_datasets(self):
        for task_id in self.datasets_info_filtered['task_id'].values:
            dataset = Dataset(self.suitename, int(task_id), self.lite)
            yield dataset



class Dataset:

    def __init__(self, suitename, task_id, lite=False):
        openml = _import_openml()
        self.suitename = suitename
        self.task = openml.tasks.get_task(task_id)
        self.task_type = Dataset._resolve_task_type(self.task)
        self.dataset = openml.datasets.get_dataset(self.task.dataset_id)
        self.id = self.dataset.dataset_id
        self.name = self.dataset.name
        self.fold = None
        self.repeat = None
        self.lite = lite
        self.n_repeats, self.full_folds, self.split_samples  = self.task.get_split_dimensions()
        self.n_folds = self.full_folds
        if lite:
            logger.info(f"Using lite version of dataset {self.name} with only 1 fold and 1 repeat. Original was {self.n_folds} folds, {self.n_repeats} repeats and {self.split_samples} samples.")
            self.n_folds = 1
            self.n_repeats = 1
            self.split_samples = 1

        self.dataset_split_name = f"{self.name}_repX_foldX"

        self.X, self.y, categorical_indicator, attribute_names = self.dataset.get_data(dataset_format='dataframe', target=self.dataset.default_target_attribute)
        
        self.x_train_size = int(np.ceil(self.X.shape[0] / self.n_folds * (self.n_folds-1))) # training size for one fold
        self.dist_matrix_size = _dist_matrix_size_GB(self.x_train_size)
        self.nan_ratio = self.X.isnull().mean().mean()   

        if self.task_type == "classification":
            self.num_classes = len(self.y.unique())
            self.imbalance_ratio = imbalance_ratio(self.y)
        else: 
            self.num_classes = None
            self.imbalance_ratio = None

        all_cols = np.array(attribute_names)
        categorical_indicator = np.array(categorical_indicator)
        
        cat_cols = [col for col in all_cols[categorical_indicator] ]
        num_cols = [col for col in all_cols[~categorical_indicator] ]

        # CAUTION: Marketing_Campaign has 1 non-numeric columns marked as numeric by OpenML: ['Dt_Customer']. Treating them as categorical.
        # Casting column Dt_Customer: num of distinct values: 663!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        # OpenML sometimes flags date/text columns as numeric. Keep only real numeric columns here
        # so later mean-based imputation is applied exclusively to numeric data.
        non_numeric_num_cols = [c for c in num_cols if not pd.api.types.is_numeric_dtype(self.X[c])]
        if non_numeric_num_cols:
            logger.info(f"dataset {self.name} has {len(non_numeric_num_cols)} non-numeric columns marked as numeric by OpenML: {non_numeric_num_cols}. Treating them as categorical.")
            cat_cols.extend(non_numeric_num_cols)
            num_cols = [c for c in num_cols if c not in non_numeric_num_cols]
            for new_cat_col in non_numeric_num_cols:
                logger.info(f"Casting column {new_cat_col}: num of distinct values: {self.X[new_cat_col].nunique()}")

        bin_cols = [c for c in cat_cols if (self.X[c].dropna().nunique() <= 2) and (self.X[c].dropna().astype(str).str.lower().isin(['yes', 'no', 'true', 'false', 't', 'f', '1', '0'])).all()]
        cat_cols = [c for c in cat_cols if c not in bin_cols]

        # We assume there are no classes in test that are absent from train
        from sklearn.preprocessing import LabelEncoder

        self.y = LabelEncoder().fit_transform(self.y.values)
        self.y = pd.Series(self.y, index=self.X.index)

        self.cat_cols = [str(c) for c in cat_cols] # np.str_ to str
        self.num_cols = [str(c) for c in num_cols]
        self.bin_cols = [str(c) for c in bin_cols]
        total_features = self.X.shape[1]
        self.prop_cat = (
            min(1.0, max(0.0, (len(self.cat_cols) + len(self.bin_cols)) / total_features))
            if total_features
            else 0.0
        )
        categorical_columns = set(self.cat_cols) | set(self.bin_cols)
        self.categorical_cols = [
            str(column)
            for column in self.X.columns
            if str(column) in categorical_columns
        ]
        self.categorical_features_indices = tuple(
            index
            for index, column in enumerate(self.X.columns)
            if str(column) in categorical_columns
        )

        distribution_stats = _dataset_distribution_stats(self.X, self.num_cols)
        self.kurtosis = distribution_stats["kurtosis"]
        self.skewness = distribution_stats["skewness"]
        self.tail_ratio = distribution_stats["tail_ratio"]
        self.MeanTailRat99_01 = distribution_stats["MeanTailRat99_01"]
    
    @staticmethod
    def _resolve_task_type(task):
        """
        return "classification", "regression", or "unknown_{id}" based on the task's type information.
        """
        raw_task_type = getattr(task, "task_type_id", None)
        if raw_task_type is None:
            raw_task_type = getattr(task, "task_type", None)

        task_type_id = -1

        # OpenML can expose task type as an int, a string, or a TaskType enum/object.
        try:
            task_type_id = int(raw_task_type)
        except (TypeError, ValueError):
            for attr in ("value", "id", "task_type_id"):
                attr_value = getattr(raw_task_type, attr, None)
                if attr_value is None:
                    continue
                try:
                    task_type_id = int(attr_value)
                    break
                except (TypeError, ValueError):
                    continue

        if task_type_id == -1 and raw_task_type is not None:
            task_type_name = str(getattr(raw_task_type, "name", raw_task_type)).lower()
            if "classification" in task_type_name:
                task_type_id = 1
            elif "regression" in task_type_name:
                task_type_id = 2

        if task_type_id == 1:
            return "classification"
        if task_type_id == 2:
            return "regression"
        return f"unknown_{task_type_id}"

    def get_data_of_split(self, fold, repeat, numpy_arrays=False, subsample_to=None, subsample_random_state=42):
        self.fold = fold
        self.repeat = repeat
        self.dataset_split_name = f"{self.name}_rep{repeat}_fold{fold}"
        train_indices, test_indices = self.task.get_train_test_split_indices(fold=fold, repeat=repeat)
        x_train, y_train = (self.X.iloc[train_indices].copy(), self.y.iloc[train_indices].copy())
        x_test, y_test = (self.X.iloc[test_indices].copy(), self.y.iloc[test_indices].copy())
        
        # Subsample the training data if specified
        if subsample_to is not None and subsample_to < len(x_train):
            sampled_indices = x_train.sample(n=subsample_to, random_state=subsample_random_state).index
            x_train = x_train.loc[sampled_indices].reset_index(drop=True)
            y_train = y_train.loc[sampled_indices].reset_index(drop=True)
            self.dataset_split_name += f"_subsample{subsample_to}_seed{subsample_random_state}"
            self.name += f"_subsample{subsample_to}_seed{subsample_random_state}"

        if numpy_arrays:
            x_train = x_train.values
            y_train = y_train.values
            x_test = x_test.values
            y_test = y_test.values
            
        return x_train, y_train, x_test, y_test



###############################################
#              TOY BENCHMARK                  #
###############################################



class ToyBenchmark(BaseBenchmark):
    def __init__(
        self,
        only_classification=True,
        min_samples=None,
        max_samples=None,
        min_features=None,
        max_features=None,
        min_size=None,
        max_size=None,
        max_classes=None,
        min_ir=None,
        max_ir=None,
        dataset_names=None,
        lite=False,
        sort_by="size",
        ascending=True,
        verbose=True,
        **kwargs,
    ):
        self.suitename = "toybenchmark"
        self._set_filter_attrs(
            only_classification=only_classification,
            min_samples=min_samples,
            max_samples=max_samples,
            min_features=min_features,
            max_features=max_features,
            min_size=min_size,
            max_size=max_size,
            max_classes=max_classes,
            min_ir=min_ir,
            max_ir=max_ir,
            dataset_names=dataset_names,
            lite=lite,
            sort_by=sort_by,
            ascending=ascending,
            verbose=verbose,
        )
        self.n_folds = 1
        self.excel_path = datasets_folder / "toybenchmark.xlsx"
        self.datasets = [
            MoonsDataset(task_id=0, lite=lite, verbose=verbose),
            BananaDataset(task_id=1, lite=lite, verbose=verbose),
            #XORDataset(task_id=2, lite=lite, verbose=verbose), # XOR no es muy interesante porque no tiene estructura de clusters
            #SpiralsDataset(task_id=3, lite=lite, verbose=verbose),
            RingVsCenterDataset(task_id=4, lite=lite, verbose=verbose),
            NestedMoonsDataset(task_id=5, lite=lite, verbose=verbose),
            #TwoRingsDataset(task_id=6, lite=lite, verbose=verbose),
            #DiagonalStripesDataset(task_id=7, lite=lite, verbose=verbose),
            ClassIslandsDataset(task_id=8, lite=lite, verbose=verbose),
            ImbalancedBlobsDataset(task_id=9, lite=lite, verbose=verbose),
            FourRingsDataset(task_id=10, lite=lite, verbose=verbose),
            #SixRingsDataset(task_id=11, lite=lite, verbose=verbose),
            IrisDataset(task_id=14, lite=lite, verbose=verbose),
        ]
        self.tasks = [dataset.task_id for dataset in self.datasets]
        self.datasets_info = pd.DataFrame([dataset.to_info_row() for dataset in self.datasets])
        _save_datasets_info_excel(self.excel_path, self.datasets_info)
        self.filter_datasets_info()

    def get_datasets(self):
        selected_names = set(self.datasets_info_filtered["dataset_name"].values)
        for dataset in self.datasets:
            if dataset.name in selected_names:
                yield dataset



class ToyDataset:
    name = None
    expected_task_id = None
    expected_n_features = None
    feature_names = None

    def __init__(self, task_id=None, lite=False, verbose=True):
        task_id = self.expected_task_id if task_id is None else task_id
        if int(task_id) != int(self.expected_task_id):
            raise ValueError(
                f"Unknown task_id={task_id} for {self.__class__.__name__}. "
                f"Expected task_id={self.expected_task_id}."
            )
        self.suitename = "toybenchmark"
        self.task_id = int(task_id)
        self.id = int(task_id)
        self.task_type = "classification"
        self.fold = None
        self.repeat = None
        self.lite = lite
        self.n_repeats = 1
        self.full_folds = 1
        self.n_folds = 1
        self.split_samples = 1
        self.dataset_split_name = f"{self.name}_repX_foldX"
        self.verbose = verbose
        self.folder = datasets_folder / "toybenchmark"
        self.dataset_path = self.folder / f"{self.name}.csv"
        self.split_path = self.folder / f"{self.name}_splits.npz"

        if self._needs_build():
            self._build()

        df = pd.read_csv(self.dataset_path)
        self.num_cols = [col for col in df.columns if col != "target"]
        self.X = df[self.num_cols].astype(np.float32)
        self.y = pd.Series(df["target"].astype(int).values, index=self.X.index)
        self.cat_cols = []
        self.bin_cols = []
        self.prop_cat = 0.0
        self.categorical_cols = []
        self.categorical_features_indices = ()
        self.num_classes = int(self.y.nunique())
        self.imbalance_ratio = imbalance_ratio(self.y)
        self.nan_ratio = float(self.X.isnull().mean().mean())
        distribution_stats = _dataset_distribution_stats(self.X, self.num_cols)
        self.kurtosis = distribution_stats["kurtosis"]
        self.skewness = distribution_stats["skewness"]
        self.tail_ratio = distribution_stats["tail_ratio"]
        self.MeanTailRat99_01 = distribution_stats["MeanTailRat99_01"]

        splits = np.load(self.split_path)
        self.train_indices = splits["train_indices"].astype(int)
        self.test_indices = splits["test_indices"].astype(int)
        self.x_train_size = len(self.train_indices)
        self.dist_matrix_size = _dist_matrix_size_GB(self.x_train_size)

    def _make_data(self, n_samples, random_state):
        raise NotImplementedError

    def _needs_build(self):
        if not self.dataset_path.exists() or not self.split_path.exists():
            return True
        if self.expected_n_features is None:
            return False

        existing_columns = pd.read_csv(self.dataset_path, nrows=0).columns
        existing_features = [col for col in existing_columns if col != "target"]
        return len(existing_features) != self.expected_n_features

    def _build(self, n_samples=600, random_state=42, test_size=0.2):
        from sklearn.model_selection import train_test_split

        self.folder.mkdir(parents=True, exist_ok=True)
        X, y = self._make_data(n_samples=n_samples, random_state=random_state)
        X = X.astype(np.float32)
        y = y.astype(int)
        feature_names = self.feature_names
        if feature_names is None:
            feature_names = [f"x{idx + 1}" for idx in range(X.shape[1])]
        df = pd.DataFrame(X, columns=feature_names)
        df["target"] = y
        df.to_csv(self.dataset_path, index=False)

        train_idx, test_idx = train_test_split(
            np.arange(len(df)),
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )
        np.savez(self.split_path, train_indices=train_idx, test_indices=test_idx)
        if self.verbose:
            logger.info("Saved toybenchmark dataset to %s and split to %s", self.dataset_path, self.split_path)

    def to_info_row(self):
        return {
            "task_id": self.task_id,
            "dataset_id": self.id,
            "dataset_name": self.name,
            "task_type": self.task_type,
            "n_samples": self.X.shape[0],
            "n_features": self.X.shape[1],
            "size": self.X.shape[0] * self.X.shape[1],
            "dist_matrix_size": self.dist_matrix_size,
            "cols_num": len(self.num_cols),
            "cols_cat": len(self.cat_cols),
            "cols_bin": len(self.bin_cols),
            "prop_cat": self.prop_cat,
            "n_classes": self.num_classes,
            "imbalance_ratio": self.imbalance_ratio,
            "nan_ratio": self.nan_ratio,
            "kurtosis": self.kurtosis,
            "skewness": self.skewness,
            "tail_ratio": self.tail_ratio,
            "MeanTailRat99_01": self.MeanTailRat99_01,
            "split_repeats": self.n_repeats,
            "split_folds": self.full_folds,
            "split_samples": self.split_samples,
        }

    def get_data_of_split(self, fold, repeat=0, numpy_arrays=False, subsample_to=None, subsample_random_state=42):
        if int(fold) != 0 or int(repeat) != 0:
            raise ValueError("toybenchmark only provides repeat=0 and fold=0.")

        self.fold = int(fold)
        self.repeat = int(repeat)
        self.dataset_split_name = f"{self.name}_rep{repeat}_fold{fold}"
        x_train = self.X.iloc[self.train_indices].copy()
        y_train = self.y.iloc[self.train_indices].copy()
        x_test = self.X.iloc[self.test_indices].copy()
        y_test = self.y.iloc[self.test_indices].copy()

        if subsample_to is not None and subsample_to < len(x_train):
            sampled_indices = x_train.sample(n=subsample_to, random_state=subsample_random_state).index
            x_train = x_train.loc[sampled_indices].reset_index(drop=True)
            y_train = y_train.loc[sampled_indices].reset_index(drop=True)
            self.dataset_split_name += f"_subsample{subsample_to}_seed{subsample_random_state}"

        if numpy_arrays:
            x_train = x_train.values.astype(np.float32)
            y_train = y_train.values.astype(int)
            x_test = x_test.values.astype(np.float32)
            y_test = y_test.values.astype(int)

        return x_train, y_train, x_test, y_test


class MoonsDataset(ToyDataset):
    name = "moons"
    expected_task_id = 0

    def _make_data(self, n_samples, random_state):
        from sklearn.datasets import make_moons

        return make_moons(n_samples=n_samples, noise=0.18, random_state=random_state)


class XORDataset(ToyDataset):
    name = "xor"
    expected_task_id = 2

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
        y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
        X += rng.normal(0.0, 0.08, size=X.shape)
        return X, y


class BananaDataset(ToyDataset):
    name = "banana"
    expected_task_id = 1

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        n0 = n_samples // 2
        n1 = n_samples - n0

        def make_arc(theta_min, theta_max, count, offset):
            theta = rng.uniform(theta_min, theta_max, size=count)
            radius = rng.normal(0.78, 0.075, size=count)
            X = np.column_stack([radius * np.cos(theta), 0.55 * radius * np.sin(theta)])
            X += np.asarray(offset)
            X += rng.normal(0.0, 0.035, size=X.shape)
            return X

        X0 = make_arc(0.15 * np.pi, 1.25 * np.pi, n0, [-0.08, 0.12])
        X1 = make_arc(1.15 * np.pi, 2.25 * np.pi, n1, [0.08, -0.12])
        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
        order = rng.permutation(n_samples)
        return X[order], y[order]


class SpiralsDataset(ToyDataset):
    name = "spirals"
    expected_task_id = 3

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        n0 = n_samples // 2
        n1 = n_samples - n0
        theta0 = np.linspace(0.65, 4.15 * np.pi, n0)
        theta1 = np.linspace(0.65, 4.15 * np.pi, n1)
        radius0 = theta0 / (4.15 * np.pi)
        radius1 = theta1 / (4.15 * np.pi)
        X0 = np.column_stack([radius0 * np.cos(theta0), radius0 * np.sin(theta0)])
        X1 = np.column_stack([radius1 * np.cos(theta1 + np.pi), radius1 * np.sin(theta1 + np.pi)])
        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
        X += rng.normal(0.0, 0.055, size=X.shape)
        order = rng.permutation(n_samples)
        return X[order], y[order]


class RingVsCenterDataset(ToyDataset):
    name = "ring_vs_center"
    expected_task_id = 4

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        n0 = n_samples // 2
        n1 = n_samples - n0

        center_radius = 0.34 * np.sqrt(rng.uniform(0.0, 1.0, size=n0))
        center_theta = rng.uniform(0.0, 2.0 * np.pi, size=n0)
        X0 = np.column_stack([center_radius * np.cos(center_theta), center_radius * np.sin(center_theta)])

        ring_radius = rng.normal(0.86, 0.055, size=n1)
        ring_theta = rng.uniform(0.0, 2.0 * np.pi, size=n1)
        X1 = np.column_stack([ring_radius * np.cos(ring_theta), ring_radius * np.sin(ring_theta)])

        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
        X += rng.normal(0.0, 0.025, size=X.shape)
        order = rng.permutation(n_samples)
        return X[order], y[order]


class NestedMoonsDataset(ToyDataset):
    name = "nested_moons"
    expected_task_id = 5

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        n0 = n_samples // 2
        n1 = n_samples - n0

        theta0 = rng.uniform(0.0, np.pi, size=n0)
        theta1 = rng.uniform(0.0, np.pi, size=n1)
        outer = np.column_stack([np.cos(theta0), np.sin(theta0)])
        inner = 0.58 * np.column_stack([np.cos(theta1), np.sin(theta1)]) + np.array([0.22, 0.12])

        X = np.vstack([outer, inner])
        y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
        X += rng.normal(0.0, 0.045, size=X.shape)
        X[:, 1] -= 0.35
        order = rng.permutation(n_samples)
        return X[order], y[order]


class TwoRingsDataset(ToyDataset):
    name = "two_rings"
    expected_task_id = 6

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        n0 = n_samples // 2
        n1 = n_samples - n0

        theta0 = rng.uniform(0.0, 2.0 * np.pi, size=n0)
        theta1 = rng.uniform(0.0, 2.0 * np.pi, size=n1)
        r0 = rng.normal(0.43, 0.035, size=n0)
        r1 = rng.normal(0.88, 0.045, size=n1)
        X0 = np.column_stack([r0 * np.cos(theta0), r0 * np.sin(theta0)])
        X1 = np.column_stack([r1 * np.cos(theta1), r1 * np.sin(theta1)])

        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
        X += rng.normal(0.0, 0.015, size=X.shape)
        order = rng.permutation(n_samples)
        return X[order], y[order]


class AlternatingRingsDataset(ToyDataset):
    n_rings = None
    inner_radius = 0.22
    outer_radius = 1.0
    ring_noise = 0.018
    xy_noise = 0.008

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        ring_counts = np.full(self.n_rings, n_samples // self.n_rings, dtype=int)
        ring_counts[: n_samples - ring_counts.sum()] += 1
        ring_radii = np.linspace(self.inner_radius, self.outer_radius, self.n_rings)

        rings = []
        labels = []
        for ring_idx, (radius, count) in enumerate(zip(ring_radii, ring_counts)):
            theta = rng.uniform(0.0, 2.0 * np.pi, size=count)
            noisy_radius = rng.normal(radius, self.ring_noise, size=count)
            ring = np.column_stack([noisy_radius * np.cos(theta), noisy_radius * np.sin(theta)])
            rings.append(ring)
            labels.append(np.full(count, ring_idx % 2, dtype=int))

        X = np.vstack(rings)
        y = np.concatenate(labels)
        X += rng.normal(0.0, self.xy_noise, size=X.shape)
        order = rng.permutation(n_samples)
        return X[order], y[order]


class FourRingsDataset(AlternatingRingsDataset):
    name = "four_rings"
    expected_task_id = 10
    n_rings = 4


class SixRingsDataset(AlternatingRingsDataset):
    name = "six_rings"
    expected_task_id = 11
    n_rings = 6


class DiagonalStripesDataset(ToyDataset):
    name = "diagonal_stripes"
    expected_task_id = 7

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        X = rng.uniform(-1.0, 1.0, size=(n_samples, 2))
        stripe_width = 0.42
        stripe_index = np.floor((X[:, 0] + X[:, 1] + 2.0) / stripe_width).astype(int)
        y = (stripe_index % 2).astype(int)
        X += rng.normal(0.0, 0.02, size=X.shape)
        return X, y


class ClassIslandsDataset(ToyDataset):
    name = "class_islands"
    expected_task_id = 8

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        n1 = n_samples // 3
        n0 = n_samples - n1

        X0 = rng.uniform(-1.05, 1.05, size=(n0, 2))
        centers = np.array([[-0.58, -0.46], [0.52, -0.38], [-0.08, 0.58]])
        island_counts = np.full(len(centers), n1 // len(centers), dtype=int)
        island_counts[: n1 - island_counts.sum()] += 1
        islands = []
        for center, count in zip(centers, island_counts):
            islands.append(rng.normal(center, 0.115, size=(count, 2)))
        X1 = np.vstack(islands)

        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(n0, dtype=int), np.ones(len(X1), dtype=int)])
        order = rng.permutation(len(y))
        return X[order], y[order]


class ImbalancedBlobsDataset(ToyDataset):
    name = "imbalanced_blobs"
    expected_task_id = 9

    def _make_data(self, n_samples, random_state):
        rng = np.random.default_rng(random_state)
        n1 = max(10, int(0.12 * n_samples))
        n0 = n_samples - n1

        cov0 = np.array([[0.18, 0.08], [0.08, 0.12]])
        cov1 = np.array([[0.055, -0.018], [-0.018, 0.045]])
        X0 = rng.multivariate_normal(mean=[-0.18, 0.02], cov=cov0, size=n0)
        X1 = rng.multivariate_normal(mean=[0.58, 0.34], cov=cov1, size=n1)
        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(n0, dtype=int), np.ones(n1, dtype=int)])
        order = rng.permutation(n_samples)
        return X[order], y[order]


class IrisDataset(ToyDataset):
    name = "iris"
    expected_task_id = 14
    expected_n_features = 4
    feature_names = [
        "sepal_length",
        "sepal_width",
        "petal_length",
        "petal_width",
    ]

    def _make_data(self, n_samples, random_state):
        from sklearn.datasets import load_iris

        iris = load_iris()
        X = iris.data
        y = iris.target
        return X, y


# Run this script to download all datasets from the benchmarks and save them locally.

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    for suitename in ("OpenML-CC18", "tabarena-v0.1", "toybenchmark"):
        logger.info("Downloading datasets from benchmark %s", suitename)
        benchmark = Benchmark(suitename)
        total = benchmark.num_of_filtered_datasets

        for index, dataset in enumerate(benchmark.get_datasets(), start=1):
            logger.info(
                "Downloaded dataset %d/%d from %s: %s",
                index,
                total,
                suitename,
                dataset.name,
            )

    logger.info("All benchmark datasets are available locally")
