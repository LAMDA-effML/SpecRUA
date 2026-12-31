# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Check local disk capacity before contacting the actor."""

from pathlib import Path
import shutil
import tempfile

from .paths import OUTPUTS_ROOT


def storage_checks(plan, *, check):
    checks = []
    for name, path, minimum in (
        ("output_space", OUTPUTS_ROOT, 20),
        ("scratch_space", Path(tempfile.gettempdir()), 2),
    ):
        available = shutil.disk_usage(path).free / (1024**3)
        checks.append(check(name, available >= minimum, {"free_gib": available, "required_gib": minimum}))
    return checks
