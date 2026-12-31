# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Versioned read-only reach-check envelope shared by Agent and Environment."""

from __future__ import annotations

from .alignment import AlignmentRequestDrift

REQUEST_SCHEMA = "ora.reach-check-request.v1"
RESULT_SCHEMA = "ora.reach-check-result.v1"

#: One call answers at most this many poses. It is a cost bound (one IK solve
#: per pose, two for a staged contact approach), and it is what a grasp_plan
#: annotation needs: three candidates x two jaw-equivalent members x pregrasp
#: and approach = 12.
MAXIMUM_POSES = 16

REQUEST_FIELDS = frozenset({"schema", "arm", "queries"})
QUERY_FIELDS = frozenset({"pose_xyzw", "interaction", "from_index"})
#: The move_pose interactions, whose route a backend may model.
INTERACTIONS = ("free_space", "precision", "contact_approach")

#: Assigned by the policy-side edge before the backend is asked: a pose the
#: action workspace refuses is refused by every motion tool too.
OUTSIDE_WORKSPACE = "outside_workspace"
#: A query chained (``from_index``) onto a pose that was not reachable has no
#: start configuration to solve from.
START_UNREACHABLE = "start_unreachable"
SHARED_REASONS = (OUTSIDE_WORKSPACE, START_UNREACHABLE)

#: RoboTwin damped-least-squares reachability (``controllers/reachability.py``).
ROBOTWIN_REASONS = ("joint_limit", "singular", "not_converged")
#: RoboTwin's other-arm screen (``backends/robotwin/reach_inter_arm.py``), which a
#: surface opts into per capability. ``endpoint`` screens the
#: configuration the descent reached against the other arm held at its measured
#: joints, refuses with its own reason and names its own ``ik_model`` because it
#: is a different answer set from the unscreened one. ``ROBOTWIN_REASONS`` stays
#: the unscreened set, so a surface without the screen publishes the same reason
#: enum as before.
INTER_ARM_COLLISION_ENDPOINT = "inter_arm_collision_endpoint"
INTER_ARM_COLLISION_PATH = "inter_arm_collision_path"
ROBOTWIN_INTER_ARM_REASONS = {
    "endpoint": (*ROBOTWIN_REASONS, INTER_ARM_COLLISION_ENDPOINT),
}
ROBOTWIN_INTER_ARM_IK_MODELS = {
    "endpoint": "robotwin_single_seed_damped_least_squares_inter_arm_endpoint_v1",
}
LIBERO_REASONS = ("ik_failed", "fk_residual_exceeded", "fk_calibration_mismatch")
BACKEND_REASONS = (
    frozenset(ROBOTWIN_REASONS) | frozenset(LIBERO_REASONS)
    | {START_UNREACHABLE}
    | frozenset(reason for reasons in ROBOTWIN_INTER_ARM_REASONS.values() for reason in reasons)
)

ROW_FIELDS = frozenset({
    "reachable", "reason", "route", "position_error_m", "orientation_error_rad",
    "joint_limit_margin_rad", "joint_delta_rad",
})
BATCH_FIELDS = frozenset({
    "ik_model", "matches_move_pose_admission", "claim_boundary", "results",
})
RESULT_FIELDS = frozenset({
    "schema", "arm", "ik_model", "matches_move_pose_admission",
    "motion_planner_called", "claim_boundary", "results",
})


class ReachCheckRequestDrift(AlignmentRequestDrift):
    """The request or backend row shape is not the one both sides agreed on.

    A correctable input is an ``EnvironmentRefusal``; drift means the two sides
    were built from different revisions of this file, which no policy action
    repairs. It subclasses ``AlignmentRequestDrift`` because both travel over
    the one read-only IK bridge, so a backend that already maps alignment drift
    to its live error maps this one the same way.
    """
