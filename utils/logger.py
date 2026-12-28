import os
import logging
from pathlib import Path
from typing import Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOG_FILE = PROJECT_ROOT / "logs" / "dubsync.log"

LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s:%(filename)s:%(lineno)d]: %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _normalize_path(path: Union[str, Path]) -> str:
    """Normalizes filesystem paths for duplicate FileHandler comparisons across OS platforms."""
    return os.path.normcase(os.path.abspath(str(path)))


def setup_logger(
    name: str = "dubsync",
    log_level: str = "INFO",
    log_file: Optional[Union[str, Path, bool]] = None
) -> logging.Logger:
    """
    Configures and returns a centralized application logger with both console and file output.
    Safe across repeated Flask create_app() calls: never skips FileHandler attachment when a
    console StreamHandler already exists, and never attaches duplicate handlers.
    """
    target_logger = logging.getLogger(name)

    level = getattr(logging, str(log_level or "INFO").upper(), logging.INFO)
    target_logger.setLevel(level)
    target_logger.propagate = False

    formatter = logging.Formatter(LOG_FORMAT, datefmt=LOG_DATE_FORMAT)

    # Update levels on any previously registered handlers
    for existing in target_logger.handlers:
        existing.setLevel(level)

    # 1. Ensure exactly one console StreamHandler (FileHandler is a subclass of StreamHandler)
    has_console_handler = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in target_logger.handlers
    )
    if not has_console_handler:
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        target_logger.addHandler(console_handler)

    # 2. Ensure FileHandler is attached (defaults to logs/dubsync.log unless explicitly False)
    if log_file is not False:
        resolved_log_file = Path(log_file).resolve() if log_file else DEFAULT_LOG_FILE.resolve()
        resolved_log_file.parent.mkdir(parents=True, exist_ok=True)
        norm_target = _normalize_path(resolved_log_file)

        has_file_handler = any(
            isinstance(h, logging.FileHandler)
            and _normalize_path(getattr(h, "baseFilename", "")) == norm_target
            for h in target_logger.handlers
        )
        if not has_file_handler:
            file_handler = logging.FileHandler(str(resolved_log_file), encoding="utf-8", delay=False)
            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)
            target_logger.addHandler(file_handler)

    return target_logger


# Global default logger (configured immediately with console + logs/dubsync.log)
logger = setup_logger(
    name="dubsync",
    log_level=os.getenv("LOG_LEVEL", "INFO"),
    log_file=DEFAULT_LOG_FILE
)
