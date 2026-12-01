"""Global configuration and filesystem paths for Serverise."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("SERVERISE_MODELS_DIR", BASE_DIR / "models"))
DATA_DIR = Path(os.environ.get("SERVERISE_DATA_DIR", BASE_DIR / "data"))
SAMPLES_DIR = DATA_DIR / "samples"
UPLOADS_DIR = DATA_DIR / "uploads"
SHARDS_DIR = DATA_DIR / "shards"
CHECKPOINTS_DIR = DATA_DIR / "checkpoints"
EXPORTS_DIR = DATA_DIR / "exports"
DB_PATH = DATA_DIR / "serverise.db"
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = int(os.environ.get("SERVERISE_PORT", "8420"))


def ensure_directories() -> None:
    """Create all runtime directories if they do not yet exist."""
    for directory in (MODELS_DIR, DATA_DIR, SAMPLES_DIR, UPLOADS_DIR, SHARDS_DIR, CHECKPOINTS_DIR, EXPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
