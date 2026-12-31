# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Reuse prepared object roles for fresh geometry after explicit negative closure."""
import copy
import json
import math
import time

from specrua.ora.agent.context.projection import _provider_message
from .action_preparation import arguments
from .placement_binding import data
from .prepared_work import FINISH, require_complete_read

REVIEW = """FIRST completed, but its public closure evidence is strong_negative.
Review the current grounding of the SAME object FIRST attempted to grasp.
Deliver only if this visible candidate is relevant to recovering that grasp
and its visible bounds are usable. Reject wrong objects, clipped/occluded
fragments, or a new strategy unrelated to the selected object.
These measurements do not establish identity, orientation, a physical axis,
a new grasp pose, or attachment. No physical action will execute.
Return finish_after_work(deliver=true/false) without prose.
"""
GUIDANCE = ("Background work reused the object description prepared during the completed grasp. "
            "Its actual receipt reports negative closure evidence. These fresh visible bounds "
            "and arithmetic may support recovery; they are not a new grasp or placement plan. "
            "Visible midpoint/extents do not establish the object's axis, identity or contact pose. "
            "Use the actual scene and your selected strategy; no acknowledgment is needed.")


def applies(source, after, plan):
    before = data(source)
    first = before["FIRST_IS_COMMITTED"]
    effect = after.get("last_action_effect") or {}
    detail = effect.get("detail") or {}
    return (plan["operation"] == "placement_geometry" and first["name"] == "grasp_execute"
            and not after.get("terminal_lifecycle") and effect.get("action") == "grasp_execute"
            and effect.get("status") == "completed"
            and detail.get("candidate_id") == arguments(first).get("candidate_id")
            and after["current_actual"]["observation_step"] == before["before_step"] + 1
            and (detail.get("verification") or {}).get("strength") == "strong_negative")


def complete(adapter, session, turn, attempts, source, after, plan, view, reply, started, overlap, reads):
    query = dict(camera=plan["camera"], text=plan["moving_object"], max_candidates=1)
    read, history = adapter.execute_native(session, turn, attempts, view, reply, "vision_ground", query)
    reads.append(read)
    require_complete_read(read)
    robot = after["current_actual"]["public_robot_facts"]
    if (read.get("observation_id") != robot["observation_id"] or read.get("camera") != query["camera"]
            or read.get("text") != query["text"] or len(read.get("candidates", [])) != 1):
        raise ValueError("unbound_recovery_measurement")
    candidate = read["candidates"][0]
    loc = candidate["localization"]
    lo, hi = loc["aabb_min_xyz_m"], loc["aabb_max_xyz_m"]
    if (loc.get("status") != "localized" or loc.get("frame") != "world" or len(lo) != 3 or len(hi) != 3
            or not all(math.isfinite(v) for v in [*lo, *hi]) or any(a > b for a, b in zip(lo, hi))):
        raise ValueError("invalid_recovery_visible_bounds")
    evidence = read.get("perception_evidence", {}).get("targets", [])
    if any(e["target_ref"] == candidate["target_ref"] and e.get("mask_touches_image_boundary") is True for e in evidence):
        raise ValueError("recovery_mask_clipped_by_frame")
    review = {**source, "messages": copy.deepcopy(source["messages"]), "tools": [FINISH]}
    review["messages"][0]["content"] = REVIEW
    review["messages"].append(dict(role="user", content=json.dumps(dict(
        intended_object=plan["moving_object"], selected_target=candidate["target_ref"], actual_after=after))))
    review["messages"].append(_provider_message(turn.observation))
    review["messages"].extend(history)
    _, _, _, decision = adapter.ask(session, turn, review, "action_work")
    if not decision["deliver"]:
        raise ValueError("worker_rejected_recovery_measurement")
    control = robot["end_effectors"][data(source)["resolved_active_arm"]]["pose_xyz_xyzw"][:3]
    args = dict(bindings=[dict(name=k, value=v) for k, v in dict(lo=lo, hi=hi, control=control).items()],
        expressions="visible_midpoint = (lo + hi) / 2; visible_extents = hi - lo; midpoint_from_tcp = visible_midpoint - control",
        outputs=["visible_midpoint", "visible_extents", "midpoint_from_tcp"])
    result, _ = adapter.execute_native(session, turn, attempts, view, reply, "compute", args)
    packet = dict(kind="NEGATIVE_GRASP_RECOVERY_GEOMETRY", observation_step=turn.step,
        intended_object=plan["moving_object"], reads=[dict(call=dict(name="vision_ground", arguments=query), result=read)],
        computation=dict(call=dict(name="compute", arguments=args), result=result))
    event = adapter._event(session, turn, "prepared_work_delivered", package=packet,
        elapsed_s=time.monotonic()-started, actual_action_overlap=overlap)
    session.messages.append(dict(role="user", content=GUIDANCE + "\n" + json.dumps(packet, ensure_ascii=False),
        _source_event_ids=[event["event_id"]]))
    session.messages.extend(m for m in history if m["role"] == "user")
