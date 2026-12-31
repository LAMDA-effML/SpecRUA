# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Head-image distance recorded across every executed action boundary."""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


OBSERVATION_DELTA_SCHEMA = "ora.observation-delta.v3"


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(dict(value), indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def _phash(path: Path) -> int:
    """Reduce one image to the 64 lowest-frequency DCT bits.

    The repository's only image comparison across an action boundary. A
    whole-scene camera at working distance does not resolve the gripper jaws,
    and the retained 8x8 block discards everything finer, so equality here
    means the coarse scene layout is unchanged and nothing more.
    """

    import numpy as np
    from PIL import Image

    pixels = np.asarray(
        Image.open(path).convert("L").resize((32, 32)), dtype=np.float64
    )
    indexes = np.arange(32, dtype=np.float64)
    basis = np.cos((2 * indexes[:, None] + 1) * indexes[None, :] * math.pi / 64.0)
    coefficients = basis.T @ pixels @ basis
    low = coefficients[:8, :8]
    median = float(np.median(low[1:]))
    bits = low >= median
    result = 0
    for value in bits.flat:
        result = (result << 1) | int(bool(value))
    return result


def _hamming(left: int, right: int) -> int:
    return (left ^ right).bit_count()


@dataclass
class StagnationGuard:
    """Record the main-image distance across each executed action boundary.

    The name is retained with the artifact and event it writes. Nothing is
    guarded: there is no threshold, no boolean and no advisory, and the
    Supervisor reads no verdict from this class.
    """

    state_path: Path
    records: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.state_path = self.state_path.resolve()
        self._persist()

    def observe(self, *, before_image: Path, after_image: Path) -> dict[str, Any]:
        record = {
            "head_phash_hamming": _hamming(
                _phash(before_image), _phash(after_image)
            ),
        }
        self.records.append(record)
        self._persist()
        return record

    def _persist(self) -> None:
        _atomic_json(self.state_path, {
            "schema": OBSERVATION_DELTA_SCHEMA,
            "records": list(self.records),
        })
