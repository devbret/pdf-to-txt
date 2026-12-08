from __future__ import annotations
import logging
import sys
from pathlib import Path
from typing import Optional

LOG_FORMAT = "%(asctime)s [%(processName)s %(levelname)s] %(message)s"

def setup_logging(log_file: Path, verbose: bool) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    handlers = [logging.FileHandler(log_file, encoding="utf-8")]
    if verbose:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, format=LOG_FORMAT, handlers=handlers)
    logging.info("Logging initialized -> %s (verbose=%s)", log_file, verbose)
    def _handle_uncaught(exc_type, exc_value, exc_tb):
        logging.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))
    sys.excepthook = _handle_uncaught

def init_worker(log_path: Optional[Path], verbose: bool) -> None:
    root = logging.getLogger()
    if root.handlers:
        return
    handlers = []
    if log_path is not None:
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    if verbose:
        handlers.append(logging.StreamHandler())
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format=LOG_FORMAT, handlers=handlers or [logging.StreamHandler()])
    logging.debug("Child logging initialized verbose=%s path=%s", verbose, log_path)
