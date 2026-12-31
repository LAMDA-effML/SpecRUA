# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Admission of bounded speculative reads on public RoboTwin observations."""
from __future__ import annotations

import math
import re

from specrua.ora.agent.composition.schema_validation import ToolSurfaceError, validate_schema_instance
from specrua.ora.agent.tools.tool_errors import ToolError

from .receipt_projection import ROBOTWIN_SPARSE_MOTION_RECEIPT_SCHEMAS
from .scene_preparation import _instruction_arm, _published_reads, current_arm, grasp_key, observation_objects


def _primary_instruction(text, query):
    """Match the head of a manipulated noun phrase, excluding destinations and arm clauses."""
    if not isinstance(query, str) or not isinstance(text, str):
        return False
    match = re.search(r"\b(?:pick(?:\s+up)?|grasp|grab|lift|move|place|put|set|take|hold)\s+", text.lower())
    if not match:
        return False
    subject = re.split(r"\s+(?:on|in|into|to|from|onto|under|above|beside|near|using|then)\b|[,;.!?]", text.lower()[match.end():], maxsplit=1)[0]
    def head(phrase):
        words = re.findall(r"[a-z0-9]+", re.split(r"\s+(?:with|for|of|that|which|on|in|to|from)\b", phrase, maxsplit=1)[0])
        return words[-1] if words and words[-1] not in {"the", "it", "one", "arm", "arms", "hand", "hands"} else None
    query_head = head(query.lower())
    subjects = re.split(r"\band\s+(?=(?:the|a|an)\s+)", subject)
    return bool(query_head and any(head(item) == query_head for item in subjects))


def _bilateral_grasp(text):
    clause = re.split(r"[,;.!?]|\b(?:then|transfer|pass|hand over)\b", (text or "").lower(), maxsplit=1)[0]
    if re.search(r"\b(?:not|never|avoid|without|either|respectively|each|separate)\b|\band\s+(?:the|a|an)\b", clause):
        return False
    arms = r"(?:both|two)\s+(?:robot\s+)?arms"
    grasp = r"(?:grab|grasp|hold|lift|pick up)"
    return bool(re.search(rf"\b{arms}\s+to\s+{grasp}\b|\b{grasp}\b.+\bwith\s+{arms}\b", clause))


def _overlap(a, b):
    if not all(isinstance(v, list) and len(v) == 4 and all(type(n) in (int, float) and math.isfinite(n) for n in v)
               and v[2] > v[0] and v[3] > v[1] for v in (a, b)):
        return 0.
    area = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    return area / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area)


def _center(candidate):
    loc = candidate.get("localization") or {}
    xyz = loc.get("center_xyz_m")
    return xyz if loc.get("frame") == "world" and isinstance(xyz, list) and len(xyz) == 3 and all(
        type(v) in (int, float) and math.isfinite(v) for v in xyz) else None


def closed_arms(turn):
    arms = set()
    for obj in observation_objects(turn.observation):
        actual = obj.get("current_actual", obj)
        if not isinstance(actual, dict) or actual.get("observation_step", turn.step) != turn.step:
            continue
        hands = actual.get("public_robot_facts", {}).get("end_effectors", {})
        for arm, hand in hands.items():
            if hand.get("gripper_command_target", hand.get("gripper", {}).get("command_target")) == "close":
                arms.add(arm)
    return arms


def select_grasp(targets, planned_arms, completed, turn, surface, instruction, attempted, *,
                 prefetch_filter=False, free_arm_only=False):
    busy = closed_arms(turn) if free_arm_only else set()

    def primary(origin, rank, ref):
        if origin.get("actor_call_id") is not None or origin.get("worker_index") != 0:
            return False
        if origin.get("native_refresh"):
            return ref == origin.get("validated_target_ref")
        return rank == 0
    obj = [t for t in targets if t[2] == "delivered_worker_tool" and primary(t[4], t[0], t[1])]
    options = []
    for rank, ref, source, events, origin, body, candidate, name in targets:
        named_refresh = source == "delivered_worker_tool" and origin.get("native_refresh") and primary(origin, rank, ref)
        if (rank != 0 and not named_refresh) or body.get("camera") not in {"head_camera", "front_camera", "left_camera", "right_camera"}:
            continue
        # Spatial agreement authorizes an independent read. Numeric grasp results still require an exact key.
        center = _center(candidate)
        nearby = {t[1] for t in obj if center is not None and (other := _center(t[6])) is not None
                  and math.dist(center, other) <= .05}
        ambiguous = any(t[1] != ref and t[2] == source and t[5] is body and
                        (other := _center(t[6])) is not None and center is not None and math.dist(center, other) <= .05 for t in targets)
        matches = any(ref == t[1] or (body.get("camera") == t[5].get("camera")
                      and _overlap(candidate.get("bbox_xyxy"), t[6].get("bbox_xyxy")) >= .9) for t in obj)
        matches = matches or (len(nearby) == 1 and not ambiguous)
        if source == "actor_tool" and (matches or _primary_instruction(instruction, body.get("text")) or ref in planned_arms):
            priority = 0
        elif source == "delivered_worker_tool" and primary(origin, rank, ref):
            priority = 1
        else:
            continue
        options.append((priority, ref, source, events, candidate, rank, origin))
    props = surface.get("properties", {})
    for _, ref, source, events, candidate, rank, origin in sorted(options, key=lambda v: v[0]):
        args = {"target_ref": ref}
        if "max_candidates" in props:
            args["max_candidates"] = 3
        arm_sources = []
        if "arm" in surface.get("required", ()):
            arm_schema = props.get("arm", {})
            legal = {arm_schema["const"]} if "const" in arm_schema else set(arm_schema.get("enum", ()))
            signals = {"tool_surface": legal if legal in ({"left"}, {"right"}) else set(),
                       "task_instruction": {_instruction_arm(instruction)} - {None},
                       "current_target_effect": {current_arm(turn.observation, target_ref=ref)} - {None},
                       "target_plan": planned_arms.get(ref, set())}
            arms = set().union(*signals.values())
            if len(arms) > 1:
                continue
            arm_sources = [k for k, values in signals.items() if values]
            if not arms and legal == {"left", "right"} and origin.get("validated_target_ref") == ref and origin.get("native_refresh"):
                prior = set(origin.get("prior_planned_arms", ()))
                failed = current_arm(turn.observation, target_ref=ref, stationary_refresh=True)
                remaining = legal - prior
                if len(prior) == 1 and len(remaining) == 1 and (failed is None or failed in remaining):
                    arms, arm_sources = remaining, ["stationary_unplanned_arm"]
                elif prior:
                    continue
            if not arms and legal == {"left", "right"} and _bilateral_grasp(instruction):
                for arm in ("left", "right"):
                    candidate_key = grasp_key(turn.current_observation_id, dict(args, arm=arm))
                    if arm not in busy and candidate_key not in completed and candidate_key not in attempted:
                        arms, arm_sources = {arm}, ["explicit_bilateral_grasp"]
                        break
                if not arms:
                    continue
            if not arms:
                xyz = _center(candidate)
                if legal != {"left", "right"} or xyz is None or abs(xyz[0]) <= .05:
                    continue
                arms = {"left" if xyz[0] < 0 else "right"}
                arm_sources = ["public_world_x"]
            args["arm"] = next(iter(arms))
        if args.get("arm") in busy or (free_arm_only and turn.step > 0 and "explicit_bilateral_grasp" in arm_sources):
            continue
        if prefetch_filter and ("target_plan" in arm_sources or (turn.step > 0 and source == "delivered_worker_tool")):
            continue
        try:
            validate_schema_instance(args, surface, root_path="$input")
        except ToolSurfaceError:
            continue
        key = grasp_key(turn.current_observation_id, args)
        if key not in completed and key not in attempted:
            return args, dict(target_rank=rank, target_source=source, source_event_ids=events, arm_sources=arm_sources)
    return None


def _fingerprint(state):
    frames = {}
    for name, camera in state.get("cameras", {}).items():
        files = camera.get("files", {})
        hashes = tuple((files.get(k) or {}).get("sha256") for k in
                       ("rgb_lossless_png", "depth_numpy_m_f32", "calibration"))
        if not all(isinstance(v, str) and re.fullmatch("[a-f0-9]{64}", v) for v in hashes):
            return None
        frames[name] = hashes
    return frames if {"head_camera", "front_camera"} <= frames.keys() else None


def recovery_reason(previous, current, localized):
    """Both states are validated public policy snapshots. Inspect only the root command's receipt."""
    prior_action = current.get("previous_public_action") or {}
    wrapped = current.get("previous_execution_receipt") or {}
    receipt = wrapped.get("receipt", wrapped)
    if not isinstance(receipt, dict) or receipt.get("schema") not in ROBOTWIN_SPARSE_MOTION_RECEIPT_SCHEMAS:
        return "missing_primitive_receipt"
    if (not prior_action.get("action_id") or receipt.get("action_id") != prior_action["action_id"]
            or prior_action.get("observation_id") != previous.get("observation", {}).get("id")
            or prior_action.get("action") != "move_pose" or receipt.get("action") != "move_pose"):
        return "unbound_or_composite_action"
    if not (receipt.get("execution_status") in {"planner_failed", "plan_rejected"}
            and receipt.get("failure_stage") in {"planner", "plan_validation"}
            and receipt.get("state_changed") is False and type(receipt.get("steps_used")) is int
            and receipt["steps_used"] == 0):
        return "motion_contact_or_unknown"
    before = _fingerprint(previous)
    if before is None or before != _fingerprint(current) or previous.get("task_instruction") != current.get("task_instruction"):
        return "changed_or_unverified_view"
    proprio = previous.get("proprioception")
    if (not isinstance(proprio, dict) or not proprio.get("end_effectors") or not proprio.get("joints")
            or current.get("proprioception") != proprio):
        return "changed_or_unverified_robot_state"
    if not localized:
        return "no_bound_prior_target"
    return "stationary_localized_target"


def prior_localization(messages, turn, instruction):
    """Only use target measurements which actually entered the immediately preceding Actor context."""
    localized, primary, used = set(), set(), set()
    for name, body, source, _, key, origin in _published_reads(messages, turn):
        if body.get("observation_id") != turn.current_observation_id:
            continue
        if name == "grasp_plan" and key and body.get("success") is True and body.get("candidates"):
            used.add(key[1])
        if name in {"vision_ground", "vision_segment"}:
            rank0 = [c for i, c in enumerate(body.get("candidates") or []) if isinstance(c, dict)
                     and c.get("rank", i) == 0 and c.get("valid") is not False and _center(c) is not None]
            if len(rank0) == 1 and rank0[0].get("target_ref"):
                ref = rank0[0]["target_ref"]
                localized.add(ref)
                if ((source == "delivered_worker_tool" and origin.get("actor_call_id") is None and origin.get("worker_index") == 0)
                        or (source == "actor_tool" and _primary_instruction(instruction, body.get("text")))):
                    primary.add(ref)
    return bool(primary or localized & used)


def observation_recovery(session, turn, *, localized_observation=None):
    from types import SimpleNamespace
    runtime = session.gateway.runtime
    while hasattr(runtime, "base"):
        runtime = runtime.base
    try:
        _, previous, _, _ = runtime._select_observation(turn.step - 1)
        _, current, _, _ = runtime._select_observation(turn.step)
    except (ToolError, OSError, ValueError, KeyError, IndexError):
        return "unavailable_public_state"
    if not current or not previous or current.get("observation", {}).get("id") != turn.current_observation_id:
        return "unavailable_public_state"
    previous_id = previous.get("observation", {}).get("id")
    end = next((i for i in range(len(session.messages)-1, -1, -1) if session.messages[i] is turn.observation or
                (session.messages[i].get("_observation") or {}).get("observation_id") == turn.current_observation_id), 0)
    past = session.messages[:end]
    observation = next((m for m in reversed(past) if (m.get("_observation") or {}).get("observation_id") == previous_id), None)
    known = previous_id == localized_observation or bool(observation and prior_localization(past, SimpleNamespace(step=turn.step-1,
                 observation=observation, current_observation_id=previous_id), session.bound_task_instruction))
    return recovery_reason(previous, current, known)


def mask_source(gateway, ref, observation, camera):
    from specrua.ora.agent.tools.grasp import load_segmented_target
    try:
        manifest, _, _ = load_segmented_target(artifact_root=gateway.runtime.artifact_root, target_ref=ref)
        identity = manifest["identity"]
        files = identity["source"]["files"]
        hashes = tuple(files[k]["sha256"] for k in ("rgb", "depth", "calibration")) + (identity["mask_sha256"],)
        if (identity["observation_id"] == observation and identity["camera"] == camera
                and all(isinstance(h, str) and re.fullmatch("[a-f0-9]{64}", h) for h in hashes)):
            return hashes
    except (OSError, KeyError, TypeError, ValueError, ToolError):
        pass
    return None


def measurement_key(result, gateway, identities):
    """Equivalent measurements may share one prompt entry. Every numeric grasp uses its own native reference."""
    if not isinstance(result, dict) or not result.get("camera") or not result.get("observation_id"):
        return None
    rows = []
    for index, c in enumerate(result.get("candidates") or []):
        if not isinstance(c, dict) or not c.get("target_ref") or _center(c) is None:
            return None
        ref = c["target_ref"]
        if ref not in identities:
            identities[ref] = mask_source(gateway, ref, result["observation_id"], result["camera"]) or ref
        rows.append((c.get("rank", index), identities[ref], tuple(_center(c))))
    return (result["observation_id"], result["camera"], tuple(rows)) if rows else None


def grasp_refresh_hint(messages, turn, gateway):
    """Keep the exact public localization query on which the Actor successfully planned a grasp."""
    from .scene_preparation import qualified_grasp
    reads = []
    planned = {}
    selected = None
    for name, body, source, events, key, origin in _published_reads(messages, turn):
        if body.get("observation_id") != turn.current_observation_id:
            continue
        if name == "grasp_plan" and source == "actor_tool" and qualified_grasp(body, key):
            selected = key[1]
            if key[2] in ("left", "right"):
                planned.setdefault(selected, set()).add(key[2])
        args = origin.get("query_arguments")
        if name not in {"vision_ground", "vision_segment"} or not isinstance(args, dict) or args.get("camera") != body.get("camera"):
            continue
        if args.get("step") not in (None, turn.step):
            continue
        for candidate in body.get("candidates") or []:
            if isinstance(candidate, dict) and candidate.get("target_ref") and _center(candidate) is not None:
                reads.append((candidate["target_ref"], name, {k:v for k,v in args.items() if k!="step"}, events, origin))
    if selected is None:
        return None
    direct = next((r for r in reversed(reads) if r[0] == selected), None)
    hint = {"observation": turn.current_observation_id, "target_ref": selected,
            "prior_planned_arms": sorted(planned.get(selected, ()))}
    if direct is None:
        return hint
    camera = direct[2]["camera"]
    identity = mask_source(gateway, selected, turn.current_observation_id, camera)
    if not identity:
        return hint
    # IOU only selects a public query to execute again. The fresh result must reproduce that query's
    # own source and exact mask; grasp candidates are always computed against its new native reference.
    from specrua.ora.agent.tools.grasp import load_segmented_target
    from specrua.ora.agent.tools.segmentation_batch import MASK_IOU_THRESHOLD
    import numpy as np

    root = gateway.runtime.artifact_root
    try:
        _, selected_path, _ = load_segmented_target(artifact_root=root, target_ref=selected)
        selected_mask = np.load(selected_path, allow_pickle=False).astype(bool)
        matches = {}
        for row in reads:
            ref, _, args, _, origin = row
            index = origin.get("worker_index")
            if (index not in (0, 1) or origin.get("actor_call_id") is not None or args.get("camera") != camera):
                continue
            binding = mask_source(gateway, ref, turn.current_observation_id, camera)
            if not binding or binding[:3] != identity[:3]:
                continue
            _, path, _ = load_segmented_target(artifact_root=root, target_ref=ref)
            mask = np.load(path, allow_pickle=False).astype(bool)
            if mask.shape != selected_mask.shape:
                continue
            union = np.count_nonzero(mask | selected_mask)
            if union and np.count_nonzero(mask & selected_mask) / union >= MASK_IOU_THRESHOLD:
                matches[ref] = row, binding
        if len(matches) == 1:
            direct, identity = next(iter(matches.values()))
    except (OSError, ValueError, KeyError, TypeError, ToolError):
        pass
    return dict(hint, step=turn.step, name=direct[1], arguments=direct[2], source_event_ids=direct[3],
                source_target_ref=direct[0], mask_source=identity)
