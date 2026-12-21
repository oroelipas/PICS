"""Locate the separately distributed TabClustPFN checkout and weights."""

import importlib
import os
from pathlib import Path
import sys

from tfm_cc.utils.paths import project_folder


def tabclust_root():
    default = project_folder / "libs" / "TabClustPFN"
    return Path(os.environ.get("TFM_CC_TABCLUSTPFN_ROOT", default)).expanduser().resolve()


def tabclust_module(name):
    """Load an upstream module, rejecting collisions with generic package names."""
    root = tabclust_root()
    if not (root / "model" / "tabcluster.py").is_file():
        raise FileNotFoundError(
            f"Missing TabClustPFN sources in {root}. Set TFM_CC_TABCLUSTPFN_ROOT "
            "to the pinned checkout described in docs/lucos/README.md."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    module = importlib.import_module(name)
    if not Path(module.__file__).resolve().is_relative_to(root):
        raise ImportError(f"{name} was already loaded from outside {root}. Use a fresh process.")
    return module
