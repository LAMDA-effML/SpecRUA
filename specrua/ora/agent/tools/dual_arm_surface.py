# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Backend-aware camera/compiler selection and closed result projection."""
from __future__ import annotations
from typing import Any, Mapping

def dual_arm_grasp_scene_cameras(surface: Any, arm: str) -> tuple[str, str]:
    """Head plus the planning arm's wrist under the surface's camera names."""

    return ("head_camera", f"{arm}_camera")


def dual_arm_grasp_compiler_id(surface: Any, arm: str) -> str | None:
    """Select the registered per-arm compiler the surface declares."""

    if surface.supports("contact_graspnet_robotwin_aloha_grip_center_compiler_v3"):
        return f"contact_graspnet_to_robotwin_aloha_{arm}_grip_center_v3"
    if surface.supports("dual_arm_grasp_plan_v1"):
        return f"contact_graspnet_to_robotwin_aloha_{arm}_end_effector_v1"
    return None


#: In-memory per-round registries of the perception/motion surface. They are
#: cleared by ``reset_round`` and audited by ``round_start_isolation``.


PER_ROUND_RUNTIME_REGISTRIES: dict[str, Any] = {
    "_active_mark_point_batch": None,
    "_known_plan_refs": {},
    "_submitted_mutations": [],
}

#: Fields returned by ``grasp.grounding_public_result``.


GROUNDING_RESULT_FIELDS = (
    "success", "status", "observation_id", "camera", "text", "grounding_ref",
    "backend", "candidates", "diagnostics", "candidate_previews", "overlay",
)
