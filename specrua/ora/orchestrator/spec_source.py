# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Content identities for the episode source, policy assets and model-visible inputs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Mapping

from .model_visible import model_visible_sha256
from .policy_lock import LOCK_PATH, check_lock, source_files
from .spec_values import RunSpecError, file_sha256, json_sha256

POLICY_IDENTITY_SCHEMA = "ora.run-plan-policy-identity.v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")


def source_sha256(root: Path) -> str:
    """Hash relative source paths and file digests independently of checkout metadata."""
    drift = check_lock(root)
    if not drift.clean:
        raise RunSpecError(f"Policy assets do not match {LOCK_PATH}\n" + "\n".join(drift.lines()))
    files = [root / "run.py", root / "requirements.txt", *source_files(root / "specrua")]
    hashes = {}
    for path in files:
        if path.is_symlink() or not path.is_file():
            raise RunSpecError(f"Expected a regular source file at {path}")
        hashes[path.relative_to(root).as_posix()] = file_sha256(path)
    return json_sha256(hashes)


def bind_policy_identity(portable: Mapping[str, Any], *, root: Path) -> dict[str, Any]:
    return {
        "schema": POLICY_IDENTITY_SCHEMA,
        "policy_lock_sha256": file_sha256(root / LOCK_PATH),
        "model_visible_sha256": model_visible_sha256(portable, root=root),
    }


def valid_plan_identity(plan: Mapping[str, Any]) -> bool:
    source = plan.get("source")
    identity = plan.get("policy_identity")
    return (
        isinstance(source, Mapping)
        and set(source) == {"sha256"}
        and _hex(source["sha256"])
        and isinstance(identity, Mapping)
        and set(identity) == {"schema", "policy_lock_sha256", "model_visible_sha256"}
        and identity["schema"] == POLICY_IDENTITY_SCHEMA
        and _hex(identity["policy_lock_sha256"])
        and _hex(identity["model_visible_sha256"])
    )


def _hex(value: Any) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None
