# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Inert RoboTwin free-space moves from observation-bound public geometry."""
import json
import math

from specrua.ora.agent.composition.schema_validation import validate_schema_instance
from specrua.ora.agent.tools.world_axes import target_axes_world
from specrua.ora.contracts.workspace import workspace_state
from .robotwin_action_workers import ERRORS
from .robotwin_skill_draft import current_plan, grounded_target

REASONS = {"unverified_pregrasp_or_approach_ik", "visible_jaw_span_over_68mm",
           "missing_reference_finger_or_visible_support", "no_candidate_passes_all_geometry_gates",
           "explicit_two_arm_grasp"}


def move_surface(session):
    move = next(t["function"] for t in session.tool_schemas if t["function"]["name"] == "move_pose")
    bounds = getattr(session.gateway.runtime, "workspace_bounds_m", None)
    if not bounds:
        bounds = json.loads(move["description"].partition("Bound action workspace: ")[2])["bounds"]
    return move["parameters"], bounds


def free_move(surface, arm, position_m, **rotation):
    schema, bounds = surface
    if not workspace_state(position_m, bounds)["inside"]:
        raise ValueError("outside_workspace")
    if "orientation_xyzw" in rotation:
        if not .998 <= math.hypot(*rotation["orientation_xyzw"]) <= 1.002:
            raise ValueError("invalid_quaternion")
        rotation["orientation_mode"] = "absolute_quaternion"
    target = dict(position_mode="absolute", interaction="free_space", position_m=position_m, **rotation)
    args = dict(targets={arm: target})
    validate_schema_instance(args, schema, root_path="$input")
    return json.dumps(dict(name="move_pose", arguments=args), allow_nan=False, separators=(",", ":"))


def draft(session, turn, plan):
    body, key, _ = plan
    _, ref, arm = key[:3]
    match = grounded_target(session, turn, body, ref, bounds=True)
    if not match:
        raise ValueError("missing_current_world_target")
    _, target = match
    loc = target["localization"]
    # Background excerpts omit support_z. The lowest visible surface is a conservative upper bound.
    support = loc.get("support_z_m")
    if support is None:
        support = loc["aabb_min_xyz_m"][2]
    if loc.get("status") != "localized" or not math.isfinite(support) or arm not in ("left", "right"):
        raise ValueError("invalid_support_or_arm")
    surface = move_surface(session)
    viable = []
    for c in body["candidates"]:
        ik = c.get("ik_reachability") or {}
        if (ik.get("pregrasp") or {}).get("reachable") is not True:
            continue
        try:
            pose = c["pregrasp_pose"]
            gap = pose["position_m"][2] - support
            if not math.isfinite(gap) or gap < .04:
                continue
            free_move(surface, arm, **pose)
            axes = target_axes_world(pose["orientation_xyzw"], local_axes={"approach": (1,0,0), "closing": (0,1,0)})
            viable.append((c, ik["approach_tilt_from_vertical_deg"], gap, None, axes["approach"], axes["jaw_line"]))
        except ERRORS:
            continue
    if viable:
        viable.sort(key=lambda v: (v[1], -(v[0].get("backend_score") or 0), v[0]["rank"]))
        c = viable[0][0]
        return free_move(surface, arm, **c["pregrasp_pose"]), c["candidate_id"]
    raise ValueError("no_verified_pregrasp_ik")


def offer(owner, session, turn, reason, preview):
    if reason not in REASONS:
        return False
    plan = current_plan(session, turn)
    if not plan:
        return False
    oid, ref, arm = plan[1][:3]
    identity = oid, ref, arm, "pregrasp_fallback"
    if identity in owner.skill_seen:
        return True
    try:
        move, cid = draft(session, turn, plan)
    except ERRORS as exc:
        if not preview:
            owner._event(session, turn, "robotwin_pregrasp_withheld", reason=str(exc)[:120], target_ref=ref)
        return False
    if not preview:
        owner.skill_seen.add(identity)
        text = (f"Optional pregrasp move_pose (free_space only, pregrasp IK only, grasp_execute withheld due to {reason}. "
                f"Verify clearance before descent) {move}")
        event = owner._event(session, turn, "robotwin_pregrasp_delivered", observation_id=oid, target_ref=ref,
                             arm=arm, candidate_id=cid, source_events=plan[2], text=text, physical_actions_executed=0)
        session.messages.append(dict(role="user", content=text, _source_event_ids=[event["event_id"]]))
    return True
