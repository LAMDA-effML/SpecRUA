# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Joint-limit comparison constants for candidate grasp poses."""
CAPABILITY = "grasp_plan_jaw_symmetry_headroom_v1"
RULE = "reachable_then_larger_joint6_margin_then_smaller_joint_delta_then_compiled"
VARIANTS = ["exact", "jaw_flip"]
STAGES = ("pregrasp", "approach")
REASONS = [
    "larger_joint6_margin", "larger_joint_limit_margin", "margin_tie_smaller_joint_delta",
    "margin_and_joint_delta_tie", "only_reachable_variant", "no_reachable_variant",
    "ik_reference_unavailable",
]
#: Margins or joint moves this close are one IK answer, not a preference.
MARGIN_TIE_RAD = 0.001
DELTA_TIE_RAD = 0.001
CLAIM_BOUNDARY = (
    "Joint-limit margins of the backend's read-only IK solutions for the published pregrasp "
    "and contact poses at planning time; joint6 is the X5 wrist roll about the approach axis "
    "and is reported only when the measured joints prove it is the binding joint. An IK "
    "reference, not a carry guarantee: execution solves again, and lifting, carrying or "
    "rotating the wrist after the grasp moves every margin."
)
