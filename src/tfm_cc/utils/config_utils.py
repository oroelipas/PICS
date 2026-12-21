import os
import logging
import importlib
from pathlib import Path
from tfm_cc.utils.paths import change_permissions_rw

logger = logging.getLogger("tfm_cc")


def get_obj_from_str(string, reload=False):
    module, cls = string.rsplit(".", 1)
    if reload:
        module_imp = importlib.import_module(module)
        importlib.reload(module_imp)
    return getattr(importlib.import_module(module, package=None), cls)


def save_config(config):
    from omegaconf import OmegaConf

    config_folder = Path(config.results_folder) / "yamls"
    os.makedirs(config_folder, exist_ok=True)
    config_path = config_folder / f"{config.results_basename}.yaml"
    with open(config_path, "w") as f:
        OmegaConf.save(config, f)
    change_permissions_rw(config_path)
    logger.info("Configuration saved to %s", config_path)
