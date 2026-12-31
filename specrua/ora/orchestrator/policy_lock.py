# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Validate policy assets against the sorted sha256sum inventory in policy.lock."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping

# One definition of the file and its line format, shared with the loaders'
# membership check (agent/composition/locked_assets.py).
from specrua.ora.agent.composition.locked_assets import LOCK_LINE as _LINE, LOCK_PATH


class PolicyLockError(RuntimeError):
    """The lock cannot be rendered or read."""


@dataclass(frozen=True)
class LockDrift:
    """Differences between ``policy.lock`` and the policy files.

    ``missing``: covered tree assets the lock does not list (added assets).
    ``extra``: lock entries whose asset is no longer in the tree (deleted).
    ``changed``: assets whose bytes no longer match their lock entry.
    ``errors``: the lock is absent, malformed or not in canonical order.
    """

    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    changed: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def clean(self) -> bool:
        return not (self.missing or self.extra or self.changed or self.errors)

    def lines(self) -> list[str]:
        return [
            *self.errors,
            *(f"changed: {path}" for path in self.changed),
            *(f"missing from {LOCK_PATH}: {path}" for path in self.missing),
            *(f"extra in {LOCK_PATH}: {path}" for path in self.extra),
        ]


def source_files(directory: Path) -> Iterator[Path]:
    """Walk the source tree without following links or including interpreter caches."""
    if directory.is_symlink() or not directory.is_dir():
        raise PolicyLockError(f"Expected a source directory at {directory}")
    for path in directory.iterdir():
        if path.is_symlink():
            raise PolicyLockError(f"Symbolic link in source tree: {path}")
        if path.is_dir():
            if path.name != "__pycache__":
                yield from source_files(path)
        elif path.is_file():
            yield path
        else:
            raise PolicyLockError(f"Non-regular source file: {path}")


def covered_paths(root: Path) -> list[str]:
    """Cover policy data and benchmark manifests independently of the Git index."""
    paths = [path for path in source_files(root / "specrua/ora/policy") if path.suffix != ".py"]
    for path in (root / "specrua/ora/environment/benchmarks").glob("*.json"):
        if path.is_symlink() or not path.is_file():
            raise PolicyLockError(f"Invalid benchmark manifest: {path}")
        paths.append(path)
    return sorted(path.relative_to(root).as_posix() for path in paths)


def tree_digests(root: Path) -> dict[str, str]:
    """The sha256 of each covered asset's working-tree bytes."""

    digests: dict[str, str] = {}
    for path in covered_paths(root):
        if "\n" in path or "\\" in path or path != path.strip():
            raise PolicyLockError(f"asset path cannot be written in sha256sum format: {path!r}")
        digests[path] = hashlib.sha256((Path(root) / path).read_bytes()).hexdigest()
    return digests


def format_lock(digests: Mapping[str, str]) -> str:
    return "".join(f"{digests[path]}  {path}\n" for path in sorted(digests))


def render_lock(root: Path) -> str:
    """The canonical lock text for the policy files at ``root``."""

    return format_lock(tree_digests(root))


def write_lock(root: Path) -> Path:
    path = Path(root) / LOCK_PATH
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(render_lock(root).encode("utf-8"))
    temporary.replace(path)
    return path


def parse_lock(text: str) -> tuple[dict[str, str], list[str]]:
    """Parse lock text into ``{path: sha256}`` plus format errors."""

    errors: list[str] = []
    entries: dict[str, str] = {}
    if "\r" in text:
        errors.append(f"{LOCK_PATH} must use LF line endings")
    for number, line in enumerate(text.split("\n")[:-1], start=1):
        match = _LINE.match(line.rstrip("\r"))
        if match is None:
            errors.append(f"{LOCK_PATH}:{number}: malformed line")
        elif match["path"] in entries:
            errors.append(f"{LOCK_PATH}:{number}: duplicate path {match['path']}")
        else:
            entries[match["path"]] = match["sha256"]
    if text and not text.endswith("\n"):
        errors.append(f"{LOCK_PATH} must end with a newline")
    if not errors and text != format_lock(entries):
        errors.append(f"{LOCK_PATH} is not sorted by path")
    return entries, errors


def check_lock(root: Path) -> LockDrift:
    """Compare the lock with the policy files."""

    path = Path(root) / LOCK_PATH
    if path.is_symlink() or not path.is_file():
        return LockDrift(errors=(f"Expected a regular file at {LOCK_PATH}",))
    try:
        text = path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return LockDrift(errors=(f"{LOCK_PATH} is not UTF-8",))
    locked, errors = parse_lock(text)
    tree = tree_digests(root)
    return LockDrift(
        missing=tuple(sorted(set(tree) - set(locked))),
        extra=tuple(sorted(set(locked) - set(tree))),
        changed=tuple(sorted(item for item in set(tree) & set(locked) if tree[item] != locked[item])),
        errors=tuple(errors),
    )


def lock_sha256(root: Path) -> str | None:
    """The sha256 of the ``policy.lock`` bytes at ``root``, or None when absent."""

    path = Path(root) / LOCK_PATH
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()
