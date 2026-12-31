# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Fixed prose a tool's description states once (``observation_delivery_trim_v2``)."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

#: Result and effect keys whose fixed text a description can state once.
PROSE_KEYS = frozenset({"claim_boundary", "evidence_scope", "note"})


@dataclass(frozen=True)
class FixedProse:
    """One fixed text, where it appears and which description states it."""

    name: str
    key: str
    tool: str
    backends: tuple[str, ...]
    field: str
    producer: str
    text: str


ENTRIES: tuple[FixedProse, ...] = (
    FixedProse(
        "OBSERVED_CLEARANCE", "claim_boundary", "move_pose", ("robotwin", "libero_pro"),
        "compiled_pose.targets.<arm>.observed_clearance.claim_boundary (move_pose, move_to, rotate_wrist and rotate_pitch)",
        "agent/tools/observed_clearance.py CLAIM_BOUNDARY",
        "From the current depth images and their calibration only; points inside the measured "
        "jaws, the held object and the space above them are excluded as robot, other robot "
        "links are not; occluded surfaces and object undersides are unknown; points up to the "
        "footprint's top within radius_m count; not a collision check or a contact "
        "prediction, and the move is submitted unchanged."),
    FixedProse(
        "ROBOTWIN_REACH", "claim_boundary", "move_pose", ("robotwin",),
        "compiled_pose.targets.<arm>.reach_along_request.claim_boundary of a solved target",
        "environment/backends/robotwin/reach_inter_arm.py CLAIM_BOUNDARIES[ENDPOINT]",
        "One damped-least-squares IK descent from the measured joints (or a chained query's "
        "earlier solution) with joint limits, then the configuration it reached screened "
        "against the other arm held at its measured joints with move_pose's link-sphere "
        "inter-arm clearance, at that configuration only and not along any path to it: no "
        "other collision model, no route model, and not the 128-seed collision-checked CuRobo "
        "IK move_pose plans through, which may reach the pose in another configuration, so "
        "move_pose can still refuse a reachable pose or reach one reported unreachable."),
    FixedProse(
        "ROBOTWIN_REACH_UNSOLVED", "claim_boundary", "move_pose", ("robotwin",),
        "compiled_pose.targets.<arm>.reach_along_request.claim_boundary of an unsolved target",
        "agent/tools/reach_reference.py SAMPLING_CLAIM + ' ' + the RoboTwin claim",
        "Read-only IK at sampled points of the straight interpolation from the measured pose "
        "to the target; reachability is not proven monotone between samples, and no path, "
        "collision, payload or arrival claim. One damped-least-squares IK descent from the "
        "measured joints (or a chained query's earlier solution) with joint limits, then the "
        "configuration it reached screened against the other arm held at its measured joints "
        "with move_pose's link-sphere inter-arm clearance, at that configuration only and not "
        "along any path to it: no other collision model, no route model, and not the 128-seed "
        "collision-checked CuRobo IK move_pose plans through, which may reach the pose in "
        "another configuration, so move_pose can still refuse a reachable pose or reach one "
        "reported unreachable."),
    FixedProse(
        "LIBERO_REACH", "claim_boundary", "move_pose", ("libero_pro",),
        "compiled_pose.targets.<arm>.reach_along_request.claim_boundary of a solved target",
        "environment/backends/libero_pro/reach_check.py CLAIM_BOUNDARY",
        "One CuRobo v0.7.8 IK solve per pose by the IK solver of the planner that move_pose's "
        "global segment uses, seeded from the measured joints or a chained query's solution, "
        "with joint limits and Panda self-collision only: no table, object or scene model. "
        "The solution's grip site is checked against the 0.005 m / 0.05 rad arrival bound. It "
        "plans no trajectory and does not model the bounded OSC route, so move_pose can still "
        "refuse or fail to reach a pose reported reachable, and a pose reported unreachable "
        "may still be reachable: the seed search is finite."),
    FixedProse(
        "LIBERO_REACH_UNSOLVED", "claim_boundary", "move_pose", ("libero_pro",),
        "compiled_pose.targets.<arm>.reach_along_request.claim_boundary of an unsolved target",
        "agent/tools/reach_reference.py SAMPLING_CLAIM + ' ' + the LIBERO claim",
        "Read-only IK at sampled points of the straight interpolation from the measured pose "
        "to the target; reachability is not proven monotone between samples, and no path, "
        "collision, payload or arrival claim. One CuRobo v0.7.8 IK solve per pose by the IK "
        "solver of the planner that move_pose's global segment uses, seeded from the measured "
        "joints or a chained query's solution, with joint limits and Panda self-collision "
        "only: no table, object or scene model. The solution's grip site is checked against "
        "the 0.005 m / 0.05 rad arrival bound. It plans no trajectory and does not model the "
        "bounded OSC route, so move_pose can still refuse or fail to reach a pose reported "
        "reachable, and a pose reported unreachable may still be reachable: the seed search "
        "is finite."),
    FixedProse(
        "NEAREST_ORIENTATION", "claim_boundary", "move_pose", ("robotwin", "libero_pro"),
        "reach_along_request.nearest_reachable_orientation.claim_boundary",
        "agent/composition/reach_reference_schema.py NEAREST_CLAIM",
        "Read-only IK at each candidate endpoint by the same reach check as "
        "reach_along_request (its ik_model, matches_move_pose_admission and "
        "measured_disagreement apply), from the measured joints: the requested orientation "
        "turned about axes perpendicular to its approach axis, holding the jaw centre; no "
        "path, collision, payload or arrival claim, and an orientation outside the sweep may "
        "solve."),
    FixedProse(
        "LIBERO_PLANNING_NOTE", "note", "move_pose", ("libero_pro",),
        "last_action_effect.detail.planning_diagnostics.note",
        "environment/backends/libero_pro/planning_diagnostics.py (inline)",
        "Counts overlap; raw joint bounds do not isolate self-collision or other constraints. "
        "World collision model is absent."),
    FixedProse(
        "SEGMENTATION", "claim_boundary", "vision_segment", ("robotwin", "libero_pro"),
        "the result's claim_boundary",
        "agent/tools/segmentation_batch.py (inline)",
        "independent point-prompt proposals with a per-point mask budget; one point never "
        "consumes another point's masks, an empty point means no mask at that pixel rather "
        "than an exhausted budget, and omitted_over_* counts every mask withheld; inspect the "
        "proposals and choose semantic identity; crops add no sensor detail"),
    FixedProse(
        "GRIPPER_STALL", "claim_boundary", "set_gripper", ("libero_pro",),
        "the action effect's gripper_outcome.claim_boundary",
        "environment/controllers/gripper_stall.py GRIPPER_STALL_CLAIM_BOUNDARY",
        "stalled_before_target means the jaws stopped short of the commanded opening; it is "
        "consistent with an object between the fingers and is not proof of a grasp"),
    FixedProse(
        "GRASP_PLAN_IK_REFERENCE", "claim_boundary", "grasp_plan", ("robotwin", "libero_pro"),
        "ik_reachability.claim_boundary",
        "agent/tools/reach_check.py GRASP_ANNOTATION_CLAIM",
        "IK reference at planning time for the compiled pregrasp (free_space from the "
        "measured joints) and approach (contact_approach from that pregrasp solution), trying "
        "the exact orientation and its 180-degree jaw flip; not a guarantee. Execution runs "
        "its own backend check, and any world action stales this."),
    FixedProse(
        "GRASP_EXECUTE", "claim_boundary", "grasp_execute", ("robotwin",),
        "the result's claim_boundary",
        "agent/tools/skill_driver.py CLAIM_BOUNDARY",
        "one committed sequence of trusted executions and the public measurements taken after "
        "it; motion arrival and jaw separation beside visible extents are evidence, not "
        "grasp, placement, retention or official task success"),
    FixedProse(
        "GRASP_EXECUTE_PRECOMMIT", "claim_boundary", "grasp_execute", ("robotwin",),
        "precommit_motion_check.claim_boundary (also in a grasp_pregrasp_unreachable refusal)",
        "agent/tools/grasp_feasibility.py (inline)",
        "Current-state planning/admission for the probed stages, with the selected backend's "
        "collision coverage. Does not certify contact, lift, retention or task success; "
        "execution revalidates after opening."),
    FixedProse(
        "GRASP_VERIFICATION", "claim_boundary", "grasp_execute", ("robotwin",),
        "last_action_effect.detail.verification.claim_boundary",
        "agent/tools/localization.py (inline)",
        "jaw separation beside visible extents is evidence, not a holding verdict; no value "
        "of this pair establishes contact or retention"),
    FixedProse(
        "GRASP_LIFT_PROBE", "claim_boundary", "grasp_execute", ("robotwin",),
        "last_action_effect.detail.verification.lift_probe.claim_boundary",
        "agent/tools/skill_retention.py (inline)",
        "short_lift_evidence_only;not_attachment_or_stable_transport_or_task_success"),
    FixedProse(
        "WAIT", "claim_boundary", "wait_ticks", ("robotwin", "libero_pro"),
        "last_action_effect.detail.wait.claim_boundary",
        "contracts/wait.py (inline)",
        "time passed with commands held; drift, settling, slip or scripted scene motion are "
        "measured evidence in the fresh observation, not effects of this action"),
    FixedProse(
        "ROBOTWIN_ALIGN", "claim_boundary", "align_plan", ("robotwin",),
        "candidates[].claim_boundary",
        "environment/controllers/reachability.py (inline)",
        "Inverse kinematics for this arm model only: one damped-least-squares descent from "
        "the seed configuration, with no collision model of any kind. A reachable pose is not "
        "a collision-free path and not a successful motion, and this verdict is not the "
        "backend planner's."),
)


def canonical_texts() -> Mapping[str, frozenset[str]]:
    """Every canonical text, by the key it appears under."""
    texts: dict[str, set[str]] = {}
    for entry in ENTRIES:
        texts.setdefault(entry.key, set()).add(entry.text)
    return MappingProxyType({key: frozenset(values) for key, values in texts.items()})


__all__ = ["ENTRIES", "FixedProse", "PROSE_KEYS", "canonical_texts"]
