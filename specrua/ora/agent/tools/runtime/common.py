# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Constants and helpers shared by the tool runtime and its mixins."""

from __future__ import annotations

from typing import Any

from specrua.ora.contracts.pose import matrix_quaternion, quaternion_matrix




RETENTION_REVIEW_CAMERA_ORDER = (
    "observer_camera", "head_camera", "front_camera",
    "left_camera", "right_camera",
    "head", "left_wrist", "right_wrist",
)


def _quat_matrix(xyzw: list[float]) -> Any:
    import numpy as np

    return np.asarray(quaternion_matrix(xyzw), dtype=float)


def _matrix_quat(matrix: Any) -> list[float]:
    return matrix_quaternion(matrix.tolist())


def load_policy_state(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Look up ``core.load_policy_state`` at call time."""

    from specrua.ora.agent.tools.runtime import core

    return core.load_policy_state(*args, **kwargs)


def verify_policy_state(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Call ``core.verify_policy_state``, looked up when called."""

    from specrua.ora.agent.tools.runtime import core

    return core.verify_policy_state(*args, **kwargs)
