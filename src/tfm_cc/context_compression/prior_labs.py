"""Optional Prior Labs classifiers for teachers and independent evaluators."""
import os
from pathlib import Path
import shlex

BACKENDS = {"tabpfn-api-3.5-plus": False, "tabpfn-api-3.5-thinking": True}
ALLOWED = {"model_path", "n_estimators", "random_state", "thinking_effort",
           "thinking_timeout_s", "thinking_metric", "prediction_batch_size", "token_file"}


def teacher_settings(backend, options=None):
    if backend not in BACKENDS:
        raise ValueError("Unknown Prior Labs teacher backend")
    options = dict(options or {})
    if options.keys() - ALLOWED:
        raise ValueError("Unsupported Prior Labs teacher options; use token_file for authentication")
    model = dict(model_path="v3.5_default", prediction_batch_size="api",
                 token_file=".secrets/tabpfn.env", **{k: v for k, v in options.items()
                     if k not in {"model_path", "prediction_batch_size", "token_file"}})
    model.update(options)
    if not isinstance(model["model_path"], str) or not model["model_path"].startswith("v3.5_"):
        raise ValueError("TabPFN3.5 API teachers require an explicit v3.5 model_path")
    if model["prediction_batch_size"] != "api":
        raise ValueError("Prior Labs teachers use prediction_batch_size='api' (server limits)")
    if not BACKENDS[backend] and any(k.startswith("thinking_") for k in options):
        raise ValueError("Thinking options require the Thinking teacher backend")
    return model


def _token(token_file):
    """Read only supported token keys, never execute or expand dotenv contents."""
    if os.environ.get("TABPFN_TOKEN"):
        return os.environ["TABPFN_TOKEN"]
    path = Path(token_file).expanduser()
    if not path.is_file():
        raise RuntimeError("Set TABPFN_TOKEN or provide a readable teacher token_file")
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, value = line.partition("=")
        if sep and key.strip() in {"TABPFN_TOKEN", "TABPFN_API_KEY"}:
            try:
                parsed = shlex.split(value, comments=True)
            except ValueError:
                raise RuntimeError("Invalid token_file syntax") from None
            if len(parsed) == 1 and parsed[0]:
                return parsed[0]
    raise RuntimeError("token_file must define TABPFN_TOKEN (or TABPFN_API_KEY)")


def make_teacher(backend, options=None, categorical_indices=()):
    model = teacher_settings(backend, options)
    try:
        import tabpfn_client
    except ImportError:
        raise ImportError("Install the Prior Labs extra: uv sync --extra prior-labs") from None
    token_file = model.pop("token_file")
    model.pop("prediction_batch_size")
    tabpfn_client.set_access_token(_token(token_file))
    thinking = BACKENDS[backend]
    # Thinking owns its server-side fitted model; the explicit KV fit mode is
    # unsupported there. Plus keeps one KV fit across all query batches.
    model.update(thinking_mode=thinking,
                 fit_mode="fit_preprocessors" if thinking else "fit_with_cache",
                 categorical_features_indices=list(categorical_indices))
    return tabpfn_client.TabPFNClassifier(**model)


def api_query_batch_size(model_path, train_rows, query):
    """Use all queries that fit current server row, cell and row-pair limits.

    Called after fit initialized/authenticated the pinned SDK. Do not guess
    undocumented limits or retry billed predictions with smaller requests.
    """
    from tabpfn_client.client import ServiceClient
    from tabpfn_client.utils import model_limit_from_version, model_version_from_path
    settings = ServiceClient.get_settings()
    if settings is None:
        raise RuntimeError("Prior Labs server limits unavailable; cannot plan query requests")
    limit = model_limit_from_version(model_version_from_path(model_path), settings.model_limits)
    size = min(len(query), limit.test_set_max_rows,
               limit.test_set_max_cells // query.shape[1],
               limit.predict_row_pairs_budget // train_rows)
    if size < 1:
        raise ValueError("The fitted context exceeds Prior Labs prediction limits")
    return int(size)


class PriorLabsClassifier:
    """Independent API evaluator: one fitted server context, server-limited queries."""
    def __init__(self,backend,options=None,categorical_indices=()):
        self.backend=backend
        self.options=teacher_settings(backend,options)
        self.categorical_indices=list(categorical_indices)
        self.classifier=None
        self.query_batches=[]

    def fit(self,X,y):
        import numpy as np
        self.classifier=make_classifier(self.backend,self.options,self.categorical_indices)
        self.classifier.fit(X,y)
        self.classes_=np.asarray(self.classifier.classes_)
        self.train_rows=len(y)
        self.query_batches=[]
        return self

    def predict_proba(self,X):
        import numpy as np
        batch=api_query_batch_size(self.options['model_path'],self.train_rows,X)
        values=[]
        for start in range(0,len(X),batch):
            query=X.iloc[start:start+batch] if hasattr(X,'iloc') else X[start:start+batch]
            values.append(np.asarray(self.classifier.predict_proba(query),dtype=float))
            self.query_batches.append(len(query))
        return np.concatenate(values,axis=0)

    def execution_settings(self):
        return dict(provider='Prior Labs',model_path=self.options['model_path'],
            thinking_mode=BACKENDS[self.backend],fit_mode='fit_preprocessors' if BACKENDS[self.backend] else 'fit_with_cache',
            fitted_training_rows=self.train_rows,requested_query_batch_size='api',actual_query_batches=self.query_batches)


# The same configured classifier supports independent evaluation and OOF teaching.
make_classifier=make_teacher
