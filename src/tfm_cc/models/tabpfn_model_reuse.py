"""Cache pretrained weights only; ordinary fit rebuilds all context state."""
from functools import lru_cache
from importlib.metadata import version
from joblib import hash as parameter_hash

ADAPTER_VERSION = 1
SUPPORTED_TABPFN_VERSION = "8.0.7"

class ModelReuseMixin:
    def _initialize_model_variables(self):
        if self.differentiable_input or self.fit_mode not in {"fit_preprocessors", "fit_with_cache"}:
            raise ValueError("Model reuse supports ordinary fit_preprocessors or fit_with_cache inference only.")
        fingerprint = parameter_hash(self.get_params(deep=False))
        cached = getattr(self, "_lucos_model_reuse", None)
        state = self._lucos_initialization_state()
        if cached is not None and state is not None and cached[0] == fingerprint and cached[2] == state:
            return cached[1]
        # Do not retain a cache entry if initialization fails.
        self._lucos_model_reuse = None
        byte_size = super()._initialize_model_variables()
        self._lucos_model_reuse_builds = getattr(self, "_lucos_model_reuse_builds", 0) + 1
        self._lucos_model_reuse = (
            parameter_hash(self.get_params(deep=False)),
            byte_size, self._lucos_initialization_state(),
        )
        return byte_size

    def _lucos_initialization_state(self):
        names = ("models_", "configs_", "inference_config_", "devices_",
                 "use_autocast_", "forced_inference_dtype_")
        if not all(hasattr(self, name) for name in names):
            return None
        return (tuple(id(m) for m in self.models_), id(self.configs_),
                id(self.inference_config_), tuple(str(d) for d in self.devices_),
                self.use_autocast_, self.forced_inference_dtype_)

    def invalidate_model_reuse(self):
        """Force fresh weights after unsupported direct model mutation."""
        self._lucos_model_reuse = None

@lru_cache(maxsize=1)
def reusing_tabpfn_classifier():
    installed = version("tabpfn")
    if installed != SUPPORTED_TABPFN_VERSION:
        raise RuntimeError(
            f"Model reuse requires tabpfn {SUPPORTED_TABPFN_VERSION}; found {installed}. "
            "Disable reuse or validate this dependency version first."
        )
    from tabpfn import TabPFNClassifier
    classifier = type("ReusingTabPFNClassifier", (ModelReuseMixin, TabPFNClassifier),
                      {"__module__": __name__})
    globals()["ReusingTabPFNClassifier"] = classifier
    return classifier
