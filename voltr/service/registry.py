"""Which pipelines the service runs and where their code lives: read from config/service.json.

    "host":      module providing the session config loader and the main dashboard
    "pipelines": {name: {"adapter": "package.module:Class", "lock": path, "status_file": path?,
                         "python": path?}}

Paths are relative to the repository root. Adding a pipeline means adding one
entry here (see docs/ADDING_A_PIPELINE.md); nothing in voltr changes.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]


def service_settings(live_config_path: str | Path) -> dict[str, Any]:
    """The service.json next to the session config, or {} when absent."""
    path = Path(live_config_path).resolve().with_name("service.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def import_object(spec: str) -> Any:
    """Import "package.module:attribute" (or just a module)."""
    module, _, attribute = spec.partition(":")
    loaded = importlib.import_module(module)
    return getattr(loaded, attribute) if attribute else loaded


def repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO / path


def worker_python(entry: dict[str, Any]) -> tuple[str, dict[str, str]] | None:
    """(executable, extra environment) for an entry's own "python", or None.

    "python" names a virtual environment's interpreter, for a pipeline whose frozen
    artifacts need other package versions than the service. A missing one raises:
    falling back to the service's interpreter would load the artifacts wrongly.

    On Windows a venv's python.exe is a launcher whose child is the real process,
    so its pid would never match the pid the worker reports and the supervisor
    would never subscribe it. The base interpreter is started directly instead,
    with the variable the launcher itself sets.
    """
    if not entry.get("python"):
        return None
    executable = repo_path(entry["python"])
    if not executable.is_file():
        raise FileNotFoundError(f"pipeline interpreter not found: {executable}")
    marker = executable.parent.parent / "pyvenv.cfg"
    if os.name != "nt" or not marker.is_file():
        return str(executable), {}
    fields = {}
    for line in marker.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            fields[key.strip()] = value.strip()
    base = Path(fields["home"]) / "python.exe"
    if not base.is_file():
        raise FileNotFoundError(f"base interpreter of {executable} not found: {base}")
    return str(base), {"__PYVENV_LAUNCHER__": str(executable)}


def host(settings: dict[str, Any]) -> Any:
    return import_object(settings["host"])


def pipelines(settings: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return dict(settings.get("pipelines", {}))
