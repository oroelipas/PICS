import os
import socket
import logging
import logging.handlers
import getpass
from pathlib import Path
from tfm_cc.utils.paths import log_folder, change_permissions_rw


logger = logging.getLogger("tfm_cc")

hostname = (
    os.environ.get("SLURMD_NODENAME")
    or os.environ.get("HOSTNAME")
    or socket.gethostname()
)

class NamedLoggingMixin:
    """Add the compact instance name to messages emitted through ``tfm_cc``.

    Instances may define ``short_name`` for concise log prefixes. If it is not
    defined or is empty, logging falls back to ``name`` and finally to the class
    name. Persistent identifiers such as result and checkpoint names are not
    affected by this display-only choice.
    """

    def _log(self, level, message, *args, **kwargs):
        name = getattr(self, "short_name", None)
        if not name:
            name = getattr(self, "name", self.__class__.__name__)
        kwargs.setdefault("stacklevel", 3)
        logger.log(level, f"{name}. {message}", *args, **kwargs)

    def loginfo(self, message, *args, **kwargs):
        self._log(logging.INFO, message, *args, **kwargs)

    def logdebug(self, message, *args, **kwargs):
        self._log(logging.DEBUG, message, *args, **kwargs)

    def logwarning(self, message, *args, **kwargs):
        self._log(logging.WARNING, message, *args, **kwargs)

    def logerror(self, message, *args, **kwargs):
        self._log(logging.ERROR, message, *args, **kwargs)


def _add_user_to_filename(log_file: str) -> str:
    log_path = Path(log_file)
    username = getpass.getuser()

    if log_path.suffix:
        return f"{log_path.stem}_{username}{log_path.suffix}"
    return f"{log_path.name}_{username}"


def setup_logging(
    log_file="app.log",
    log_level=logging.INFO,
    dataset_split_name=None,
):
    
    if dataset_split_name is not None:
        format = f"%(asctime)s | %(levelname)s | {dataset_split_name} | %(message)s"
    else:
        format = "%(asctime)s | %(levelname)s | %(message)s"

    filename = log_folder / _add_user_to_filename(log_file)
    filename.parent.mkdir(parents=True, exist_ok=True)

    file_handler = logging.handlers.RotatingFileHandler(
        str(filename), maxBytes=5_000_000, backupCount=5
    )

    formatter = logging.Formatter(format)
    file_handler.setFormatter(formatter)
    file_handler.setLevel(log_level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)
    
    # Set root logger to WARNING to suppress external library logs
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.WARNING)
    
    # Configure tfm_cc logger to DEBUG and add handlers only to it
    logger = logging.getLogger("tfm_cc")
    logger.setLevel(log_level)
    
    # Remove old handlers from tfm_cc logger
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Add handlers only to tfm_cc logger (not to root)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.propagate = False

    change_permissions_rw(filename)


def init_wandb(config, run_name: str, default_project: str):
    if not bool(config.get("wandb", {}).get("enabled", False)):
        return None

    try:
        import wandb
        from omegaconf import OmegaConf
    except Exception as exc:
        logger.warning("wandb is enabled but could not be imported: %s", exc)
        return None

    wandb_cfg = config.wandb
    init_kwargs = {
        "project": wandb_cfg.get("project", default_project),
        "name": run_name,
        "mode": wandb_cfg.get("mode", "online"),
        "tags": list(wandb_cfg.get("tags", [])),
        "config": OmegaConf.to_container(config, resolve=True),
    }
    if wandb_cfg.get("entity", None) is not None:
        init_kwargs["entity"] = wandb_cfg.entity

    try:
        return wandb.init(**init_kwargs)
    except Exception as exc:
        logger.warning("Could not initialize wandb. Continuing without wandb. Error: %s", exc)
        return None
