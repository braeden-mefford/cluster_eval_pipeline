from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

def load_env(dotenv_path: Optional[str] = None) -> None:
    """Load environment variables from .env (if present)."""
    if dotenv_path:
        load_dotenv(dotenv_path)
    else:
        load_dotenv()

def ensure_dir(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return path

def require_env(name: str) -> str:
    val = os.getenv(name)
    if not val:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return val
