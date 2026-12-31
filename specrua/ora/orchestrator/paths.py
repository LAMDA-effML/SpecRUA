# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Source, episode outputs and per-checkout service state."""

import re
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WORKSPACE_ROOT = PROJECT_ROOT
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"
STATE_ROOT = OUTPUTS_ROOT / ".runtime"


def resolve_workspace_root(project_root=PROJECT_ROOT):
    return project_root.resolve()


def stable_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise RuntimeError(f"{label} must be a stable id")
    return value


def experiment_workspace(experiment: str) -> Path:
    identifier = stable_id(experiment, "experiment")
    return (OUTPUTS_ROOT / identifier).resolve()


def link_logical_workspace(experiment):
    directory = experiment_workspace(experiment)
    if not directory.is_relative_to(OUTPUTS_ROOT.resolve()):
        raise RuntimeError("Experiment path escapes the outputs directory")
    directory.mkdir(parents=True, exist_ok=True)
    return directory
