"""Provenance manifest: what code, libraries, data and settings produced an output.

Written as manifest.json next to every generated dataset and as
<run>.manifest.json next to every evaluation run file. Never contains API keys.
"""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

LIBRARIES = ("numpy", "scipy", "Pillow", "pytest", "hypothesis")
SECRET_SUFFIXES = ("api_key", "_key", "_token", "secret", "password")


def _git(*args):
    try:
        root = Path(__file__).resolve().parents[1]
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None          # no git (e.g. Docker image without .git)


def _versions():
    out = {}
    for lib in LIBRARIES:
        try:
            out[lib] = metadata.version(lib)
        except metadata.PackageNotFoundError:
            out[lib] = None
    return out


def file_sha256(path):
    p = Path(path)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def build_manifest(kind, config, dataset_dir=None):
    config = {k: v for k, v in config.items()
              if not (k.lower() in {"key", "token"} or k.lower().endswith(SECRET_SUFFIXES))}
    status = _git("status", "--porcelain", "--untracked-files=no")
    m = {
        "kind": kind,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "libraries": _versions(),
        "command": ["packcheck" if sys.argv[0].endswith("__main__.py") else Path(sys.argv[0]).name,
                    *sys.argv[1:]],
        "config": config,
    }
    if dataset_dir is not None:
        m["dataset"] = {"path": str(dataset_dir),
                        "tasks_jsonl_sha256": file_sha256(Path(dataset_dir) / "tasks.jsonl")}
    return m


def write(path, kind, config, dataset_dir=None):
    m = build_manifest(kind, config, dataset_dir)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")
    return m
