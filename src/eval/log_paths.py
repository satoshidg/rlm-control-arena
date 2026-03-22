"""Helpers for resolving per-run log output directories."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4


def resolve_log_path(path_str: str | Path = "logs") -> Path:
    """Resolve a log path relative to the current working directory."""
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path

    return Path.cwd() / path


def create_timestamped_run_dir(log_root: str | Path = "logs") -> Path:
    """Create and return a unique timestamped directory for one evaluation run."""
    root_dir = resolve_log_path(log_root)
    run_name = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{uuid4().hex[:8]}"
    run_dir = root_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir
