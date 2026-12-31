# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Local perception service state."""

from pathlib import Path

from specrua.ora.orchestrator import paths


def state_directory(explicit: Path | None) -> Path:
    """The `model-services` workspace under the configured output storage."""
    if explicit is not None:
        return explicit
    return paths.experiment_workspace("model-services")
