"""Minimal .env loader used by the Part I runner.

Kept in its own module so the runner has no other dependencies."""

from __future__ import annotations

from pathlib import Path


def load_env_file(path: Path) -> None:
    """Minimal .env loader (KEY=VALUE lines; no export, no quotes handling
    beyond stripping); never logs values."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        import os

        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
