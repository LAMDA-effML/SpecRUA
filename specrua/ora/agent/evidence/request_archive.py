# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Read episode-local provider requests and verify their digests."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping


class RequestArchiveError(RuntimeError):
    """A request refers to data outside this episode."""


def read_bytes(run_root: Path, relative: str) -> bytes:
    """Read a request only within its episode."""
    run_root = Path(run_root).resolve()
    path = (run_root / relative).resolve()
    if not path.is_relative_to(run_root):
        raise RequestArchiveError(f"artifact path escapes the run: {relative}")
    return path.read_bytes()


def exists(run_root: Path, relative: str) -> bool:
    try:
        read_bytes(run_root, relative)
    except (FileNotFoundError, RequestArchiveError):
        return False
    return True


def verified_bytes(run_root: Path, ref: Mapping[str, Any]) -> bytes | None:
    """Return the referenced bytes only when the digest matches."""
    root = Path(run_root).resolve()
    if not (root / str(ref.get("path"))).resolve().is_relative_to(root):
        return None
    try:
        data = read_bytes(root, str(ref["path"]))
    except (FileNotFoundError, RequestArchiveError, KeyError):
        return None
    return data if hashlib.sha256(data).hexdigest() == ref.get("sha256") else None
