"""Logging for the entry points (pipeline.py, vlm.py, api.py). Modules just do `log = logging.getLogger(__name__)`.

LOG_LEVEL (default INFO; DEBUG adds per-page profiles and cache hits) goes to the console.
The file LOG_FILE (default logs/ingest.log, rotated at 10 MB x 5) always gets DEBUG: the full trail of every run.
"""
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging():
    root = logging.getLogger()
    if any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        return  # already set up (api.py imported twice under uvicorn --reload)
    console = logging.StreamHandler()
    console.setLevel(os.environ.get("LOG_LEVEL", "INFO").upper())
    path = Path(os.environ.get("LOG_FILE", Path(__file__).parent.parent / "logs/ingest.log"))
    path.parent.mkdir(parents=True, exist_ok=True)
    file = RotatingFileHandler(path, maxBytes=10 * 2**20, backupCount=5)
    file.setLevel(logging.DEBUG)
    for h in (console, file):
        h.setFormatter(logging.Formatter(FORMAT))
        root.addHandler(h)
    root.setLevel(logging.DEBUG)
    for noisy in ("httpx", "httpcore", "httpx2", "httpcore2", "urllib3", "PIL", "google_genai", "docling", "transformers", "RapidOCR", "matplotlib"):
        logging.getLogger(noisy).setLevel(logging.WARNING)  # their DEBUG would bury ours
