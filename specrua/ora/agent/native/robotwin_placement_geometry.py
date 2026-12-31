# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Post-grasp placement evidence from the bound grasp and fresh public RGB-D."""
import json
import math
import re
import time

import numpy as np

from specrua.ora.agent.tools.tool_errors import ToolError
from .placement_binding import validate_measurements
from .placement_transfer import fixed_camera
from .robotwin_measurement import PlacementFrame as Frame
from .robotwin_skill_draft import public_results, robotwin_surface

MEASUREMENT_ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError, ToolError)


def placement_relation(instruction):
    text = (instruction or "").lower().strip().rstrip(".!?")
    if re.search(r"\b(?:hand[ -]?over|transfer|pour|hammer|hit|insert|rotate|turn over)\b",text):
        return None, None
    verb = re.search(r"\b(?:place|put|set|stack|drop|load|move)\b",text)
    if not verb:
        return None, None
    rel = re.search(r"\b(on top of|onto|on|into|inside|in|beside|next to|(?:to (?:the )?)?(?:left|right) of)\s+(?:(?:the|a|an)\s+)?",text[verb.end():])
    if not rel:
        return None, None
    dest = re.split(r"[,;.!?]|\s+and\s+then\b|\s+(?:using|with)\s+(?:the |your )?(?:left|right) (?:arm|hand)\b",text[verb.end()+rel.end():],maxsplit=1)[0].strip()
    if not 0 < len(dest) <= 100 or dest in {"it","there","place","position"}:
        return None, None
    word = rel.group(1)
    relation = "inside" if word in {"into","inside","in"} else "on" if word in {"onto","on","on top of"} else word
    return relation,dest


def needs_old_preparation(owner, session, turn, name):
    return not owner.config.get("robotwin_placement_geometry") or not robotwin_surface(session)


def select_state(runtime, step):
    while hasattr(runtime, "base"):
        runtime = runtime.base
    _, state, root, obs = runtime._select_observation(step)
    return state, ({"observation_id": state["observation"]["id"]}, root, obs), runtime


def appearance(frame, runtime, measurement, candidate):
    return descriptor(*frame.points(runtime, dict(measurement, candidates=[candidate])))


def descriptor(xyz, rgb):
    size = float(np.linalg.norm(np.percentile(xyz, 95, axis=0) - np.percentile(xyz, 5, axis=0)))
    if not math.isfinite(size) or size <= .003:
        raise ValueError("insufficient_visible_scale")
    return np.median(rgb, axis=0), size


def words(text):
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def describes_destination(query, objective):
    """Accept extra descriptive words, but retain the destination restrictions in the objective."""
    q, d = words(query), words(objective)
    generic = {"the", "a", "an"}
    return bool(q and d and q[-1] == d[-1] and set(d) - generic <= set(q))


def prior_destination(reads, destination, moving):
    centers = [c["localization"]["center_xyz_m"] for name, body in reads if name == "vision_ground"
               and describes_destination(body.get("text"), destination) for c in body.get("candidates", ())
               if c.get("rank") == 0 and c.get("target_ref") != moving and
               c.get("localization", {}).get("frame") == "world" and c["localization"].get("status") == "localized"]
    if centers and all(math.dist(other, centers[0]) <= .02 for other in centers):
        return centers[0]
    return None


def original(session, turn, destination, *, prepared, moving, relation):
    state, snapshot, runtime = select_state(session.gateway.runtime, turn.step)
    raw = state.get("previous_execution_receipt") or {}
    receipt = raw.get("receipt", raw)
    action = state.get("previous_public_action") or {}
    if not isinstance(receipt, dict) or receipt.get("skill") != "grasp_execute":
        return None
    old_id = receipt.get("bound_observation_id")
    skill = receipt.get("skill_receipt") or {}
    arguments = action.get("arguments") or {}
    grasp_command = (action.get("action") == "grasp_execute" or
                     (action.get("action") == "execute_skill_sequence" and arguments.get("skill") == "grasp_execute"))
    if (not grasp_command or arguments.get("stop_before_commit") is True or receipt.get("action_id") != action.get("action_id")
            or receipt.get("fresh_observation_id") != turn.current_observation_id or old_id != action.get("observation_id")
            or receipt.get("status") != "completed" or receipt.get("consumed") is not True
            or (skill.get("verification") or {}).get("strength") == "strong_negative"):
        raise ValueError("incomplete_grasp_or_negative_receipt")
    cid = receipt.get("candidate_id")
    if not cid or cid != skill.get("candidate_id") or cid != (action.get("arguments") or {}).get("candidate_id"):
        raise ValueError("unbound_original_candidate")
    reads = [(n, b) for n, b in public_results(session.messages) if b.get("observation_id") == old_id]
    bindings = {(b.get("target_ref"), b.get("arm")) for n, b in reads if n == "grasp_plan"
                and b.get("success") is True and any(c.get("candidate_id") == cid for c in b.get("candidates", ()))}
    if len(bindings) != 1:
        raise ValueError("original_grasp_target_not_uniquely_published")
    ref, arm = bindings.pop()
    tcp = state.get("proprioception", {}).get("end_effectors", {}).get(arm) or {}
    if tcp.get("gripper_command_target") != "close":
        raise ValueError("gripper_not_commanded_closed")
    old, prior, _ = select_state(runtime, turn.step - 1)
    if old["observation"]["id"] != old_id:
        raise ValueError("original_observation_changed")
    entry = next(((b, c) for n, b in reversed(reads) if n in ("vision_ground", "vision_segment")
                  for c in b.get("candidates", ()) if c.get("target_ref") == ref), None)
    if entry is None:
        raise ValueError("original_grounding_not_published")
    body, candidate = entry
    previous_camera = body["camera"]
    if (
            (old_id, action.get("action_id"), cid, ref, arm, previous_camera, state["task_instruction"]) !=
            tuple(prepared[k] for k in ("observation_id", "action_id", "candidate_id", "target_ref", "arm", "camera", "task"))
            or candidate.get("bbox_xyxy") != prepared["bbox_xyxy"]):
        raise ValueError("placement_source_changed")
    frame = Frame.read(runtime, prior, previous_camera, fixed_only=False)
    xyz, rgb = frame.points(runtime, dict(body, candidates=[candidate]))
    color, scale = descriptor(xyz, rgb)
    query = moving
    if not isinstance(query, str) or not query.strip():
        from .robotwin_reads import _overlap
        aliases = {b["text"] for n, b in reads if n == "vision_ground" and b.get("text") and b.get("camera") == previous_camera
                   and any(_overlap(candidate.get("bbox_xyxy"), c.get("bbox_xyxy")) >= .9 for c in b.get("candidates", ()))}
        if len(aliases) != 1:
            raise ValueError("original_object_query_ambiguous")
        query = aliases.pop()
    cameras = snapshot[2]["cameras"]
    camera = next((c for c in (previous_camera, "head_camera", "front_camera") if c in cameras and fixed_camera(c, cameras[c])), None)
    if not camera:
        raise ValueError("no_current_fixed_camera")
    prior_center = candidate["localization"]["center_xyz_m"]
    peers = [c["localization"]["center_xyz_m"] for c in body.get("candidates",()) if c.get("target_ref")!=ref
             and (c.get("localization") or {}).get("frame")=="world" and c["localization"].get("status")=="localized"
             and math.dist(c["localization"]["center_xyz_m"],prior_center)>.035]
    info = dict(original_ref=ref,candidate_id=cid,arm=arm,camera=camera,query=query,destination=destination,
                relation=relation or placement_relation(state["task_instruction"])[0],prior_rgb=color,prior_size=scale,
                prior_center=prior_center,prior_peers=peers,prior_receiver_center=prior_destination(reads,destination,ref),
                tcp=tcp["pose_xyz_xyzw"][:3],observation=turn.current_observation_id,step=turn.step,task=state["task_instruction"])

    info.update(verified_frame=(turn.step, state, *snapshot[1:]), prior_frame=prior,
                source_midpoint=np.percentile(xyz, [2.5, 97.5], axis=0).mean(axis=0),
                rationale=arguments.get("rationale"), lift_probe=(skill.get("verification") or {}).get("lift_probe"))
    return info


def moving_candidate(frame, runtime, read, info):
    from .robotwin_placement_evidence import chroma_match, color_conflict, duplicate
    matches = []
    duplicates = 0
    for candidate in read.get("candidates", ()):
        loc = candidate.get("localization") or {}
        if loc.get("frame") != "world" or loc.get("status") != "localized":
            continue
        lo, hi = loc["aabb_min_xyz_m"], loc["aabb_max_xyz_m"]
        if not all(math.isfinite(x) for x in [*lo, *hi, *info["tcp"]]) or any(a > b for a, b in zip(lo, hi)):
            continue
        gap = math.sqrt(sum(max(a - t, 0, t - b) ** 2 for a, b, t in zip(lo, hi, info["tcp"])))
        if gap > math.dist(lo, hi) or gap > .045:
            continue
        rgb, scale = appearance(frame, runtime, read, candidate)
        color_delta = float(np.max(np.abs(rgb - info["prior_rgb"])))
        scale_ratio = scale / info["prior_size"]
        if (color_conflict(info["query"], rgb)
                or any(math.dist(loc["center_xyz_m"], peer) <= .012 for peer in info["prior_peers"])):
            continue
        if not (.5 <= scale_ratio <= 2 and color_delta <= 45) and not chroma_match(rgb, info, candidate, gap, scale_ratio):
            continue
        if any(duplicate(frame, runtime, read, candidate, c[0]) for c in matches):
            duplicates += 1
            continue
        matches.append((candidate, color_delta, scale_ratio, gap))
    if not matches:
        raise ValueError("moving_rgb_scale_no_match")
    if len(matches)==1:
        reason = "chroma_motion_scale" if matches[0][1] > 45 else "unique_rgb_scale"
        return (*matches[0][:3], reason + ("_deduplicated" if duplicates else ""))
    eligible=[]
    static_peers=set()
    for idx,(candidate,_,_,gap) in enumerate(matches):
        center=candidate["localization"]["center_xyz_m"]
        if any(math.dist(center,peer)<=.012 for peer in info["prior_peers"]):
            static_peers.add(idx)
        elif gap<=.045:
            eligible.append((math.dist(center,info["tcp"]),idx,math.dist(center,info["prior_center"])))
    eligible.sort()
    if eligible:
        distance,idx,moved=eligible[0]
        separated=len(eligible)==1 or eligible[1][0]-distance>.015
        if separated and (moved>=.025 or (moved>=.012 and len(static_peers)==len(matches)-1)):
            return (*matches[idx][:3],"motion_and_tcp" if moved>=.025 else "short_motion_and_stationary_alternatives")
    raise ValueError("moving_rgb_scale_multiple_matches")


def clipped(read, candidate):
    return any(e.get("target_ref")==candidate.get("target_ref") and e.get("mask_touches_image_boundary") is True
               for e in read.get("perception_evidence",{}).get("targets",()))


def gripper_local_candidate(frame, runtime, read, info):
    """Screen a bound AFTER query by TCP locality, never by class confidence alone."""
    from .robotwin_placement_evidence import duplicate
    if not info.get("lift_checked"):
        return None
    nearby = []
    for c in sorted(read.get("candidates", ()), key=lambda c: -c["backend_score"]):
        loc = c.get("localization") or {}
        if loc.get("frame") != "world" or loc.get("status") != "localized":
            continue
        lo, hi, tcp = map(np.asarray, (loc["aabb_min_xyz_m"], loc["aabb_max_xyz_m"], info["tcp"]))
        if not np.isfinite([lo, hi, tcp]).all() or np.any(lo > hi):
            continue
        if np.linalg.norm(np.maximum(0., np.maximum(lo - tcp, tcp - hi))) > .045:
            continue
        if not any(duplicate(frame, runtime, read, c, other) for other in nearby):
            nearby.append(c)
    if len(nearby) != 1:
        return None
    c, = nearby
    loc = c["localization"]
    if (c["backend_score"] >= .50 and loc["inlier_point_count"] >= 24
            and loc["primary_component_fraction"] >= .65):
        # A clipped match can only trigger a second view, never supply the measurement.
        return c


def complete_receiver(read,partial):
    """Require one independently observed mask with appreciable overlap on both world XY axes."""
    base=partial["localization"]
    valid=[]
    for c in read.get("candidates",()):
        loc=c.get("localization") or {}
        if loc.get("frame")!="world" or loc.get("status")!="localized" or clipped(read,c):
            continue
        a,b=np.asarray(base["aabb_min_xyz_m"]),np.asarray(base["aabb_max_xyz_m"])
        x,y=np.asarray(loc["aabb_min_xyz_m"]),np.asarray(loc["aabb_max_xyz_m"])
        common=np.maximum(0.,np.minimum(b,y)-np.maximum(a,x))
        widths=np.minimum(b-a,y-x)
        if (np.all(widths[:2]>.012) and np.all(common[:2]>=.55*widths[:2]) and common[2]>.008
                and abs((a[2]+b[2]-x[2]-y[2])/2)<.04):
            valid.append(c)
    return valid[0] if len(valid)==1 else None


def resolve_receiver(frame, runtime, snapshot, reads, moving, info, other_view):
    from . import robotwin_placement_evidence as checks
    alternatives = [c for c in reads[1].get("candidates", ()) if (not moving or c.get("target_ref") != moving["target_ref"])
                    and c.get("localization", {}).get("frame") == "world" and c["localization"].get("status") == "localized"]
    choices, receiver_rule = checks.select_receiver(frame, runtime, reads, moving, alternatives, info)
    receiver = choices[0]
    receiver_read = reads[1]
    if clipped(receiver_read,receiver):
        if other_view and len(reads) == 2:
            fresh = other_view()
            if (fresh["observation_id"] != info["observation"] or fresh["camera"] == info["camera"]
                    or words(fresh["text"]) != words(info["destination"])):
                raise ValueError("unbound_placement_view")
            reads = [*reads, fresh]
        alternate = complete_receiver(reads[2], receiver) if len(reads)>2 else None
        if alternate is None:
            raise checks.ReceiverUnresolved("receiver_clipped_after_instance_resolution")
        view = Frame.read(runtime, snapshot, reads[2]["camera"])
        rgb, _ = appearance(view, runtime, reads[2], alternate)
        if alternate["backend_score"] < .50 or checks.color_conflict(info["destination"], rgb):
            raise checks.ReceiverUnresolved("receiver_other_view_unconfirmed")
        receiver, receiver_read = alternate, reads[2]
        receiver_rule += "_other_view"
        frame, choices = view, [alternate]
    selected = checks.packet_candidates(frame, runtime, receiver_read, choices, moving, info)
    receiver, receiver_read = selected[0], dict(receiver_read, candidates=selected)
    return receiver, receiver_read, receiver_rule


def receiver_packet(runtime, snapshot, frame, state, info, resolved, held=None, reason=None):
    from specrua.ora.agent.tools.grasp import _render_grounding_overlay
    from .robotwin_measurement import public_receivers
    from .robotwin_skill_draft import world_axes

    _, read, rule = resolved
    if read["camera"] != info["camera"]:
        frame = Frame.read(runtime, snapshot, read["camera"])
    start = time.monotonic()
    overlay = _render_grounding_overlay(rgb_u8=frame.rgb, candidates=read["candidates"])
    render_s = time.monotonic() - start
    public, preview = public_receivers(frame, read, info["receiver_artifacts"], overlay)
    keys = ("center_xyz_m", "aabb_min_xyz_m", "aabb_max_xyz_m", "support_z_m", "extent_xyz_m",
            "principal_axis_world", "smallest_extent_axis_world", "principal_extents_m", "primary_component_fraction")
    candidates = [dict(target_ref=c["target_ref"], camera=read["camera"], text=read["text"],
                       backend_score=c["backend_score"], **{k: c["localization"][k] for k in keys}) for c in public]
    if any(c[k] is None for c in candidates for k in keys):
        raise ValueError("incomplete_receiver_geometry")
    arm = info["arm"]
    pose = state["proprioception"]["end_effectors"][arm]["pose_xyz_xyzw"]
    axes = dict(zip(("approach", "jaw", "third"), world_axes(pose[3:])))
    packet = dict(candidates=candidates, arm=arm, tcp_xyz_m=pose[:3], tcp_axes=axes, held_measured=held is not None)
    if len(candidates) == 1 and held is not None:
        m, d = held["localization"], candidates[0]
        tcp, center = np.asarray(pose[:3]), np.asarray(d["center_xyz_m"])
        delta = (center - m["center_xyz_m"])[:2]
        z = max(tcp[2], d["aabb_max_xyz_m"][2] + max(0., tcp[2] - m["aabb_min_xyz_m"][2]) + .08)
        packet.update(tcp_to_receiver_xy_m=(center - tcp)[:2].tolist(),
                      held_center_xyz_m=m["center_xyz_m"], held_aabb_min_xyz_m=m["aabb_min_xyz_m"],
                      held_aabb_max_xyz_m=m["aabb_max_xyz_m"], tcp_to_held_xy_m=(m["center_xyz_m"] - tcp)[:2].tolist(),
                      delta_xy_m=delta.tolist(), clear_transit_z_m=z, aligned_overhead_tcp_xyz_m=[*(tcp[:2] + delta), z],
                      basis="visible centers, fixed attitude, 80 mm above visible top; path and retention unverified")
        if info.get("complete_packet"):
            bottom, top = m["aabb_min_xyz_m"][2], d["aabb_max_xyz_m"][2]
            contact = [*(tcp[:2] + delta), top + max(0., tcp[2] - bottom)]
            if not all(math.isfinite(x) for x in [*contact, bottom - top, z]):
                raise ValueError("invalid_visible_bounds")
            packet.update(apparent_gap_z_m=bottom - top, apparent_contact_tcp_xyz_m=contact,
                          basis="Visible centers, fixed attitude. Overhead clears visible top by at least 80 mm. "
                                "Apparent contact aligns visible bottom to visible top. Path and retention unverified.")
    text = (f"Background candidate receiver grounding (step {info['step']}); candidate identity is unverified — "
            "inspect the attached overlay image before using any target_ref or bounds. Current arm pose & axes:\n"
            + json.dumps(packet, separators=(",", ":"), allow_nan=False))
    return text, dict(text=text, detail="receiver_packet", destination_target=public[0]["target_ref"],
                      receiver_camera=read["camera"], receiver_score=public[0]["backend_score"], receiver_rule=rule,
                      held_measured=packet["held_measured"], limitation=reason, candidate_count=len(public),
                      preview=preview, overlay_render_s=render_s)


def skip_held_query(info):
    return (info.get("receiver_packet") and info.get("held_unconfirmed")
            and not (info.get("complete_packet") and info["query"]
                     and info.get("held_reason", "manual_target_motion_unconfirmed") == "manual_target_motion_unconfirmed"))


def summarize(runtime, step, info, reads, *, other_view=None, other_held_view=None):
    from . import robotwin_placement_evidence as checks
    state, snapshot, runtime = select_state(runtime, step)
    frame = Frame.read(runtime, snapshot, info["camera"])
    skip_held = skip_held_query(info)
    primary = reads[1:2] if skip_held else reads[:2]
    if (any(r.get("observation_id") != info["observation"] or r.get("camera") != info["camera"] for r in primary)
            or len(reads)>2 and (reads[2].get("observation_id")!=info["observation"] or reads[2].get("camera")==info["camera"])):
        raise ValueError("fresh_placement_measurement_not_bound")
    if (frame.observation_id != info["observation"] or step != info["step"] or len(reads) not in (2, 3)
            or (not skip_held and words(reads[0].get("text")) != words(info["query"]))
            or any(words(r.get("text")) != words(info["destination"]) for r in reads[1:])):
        raise ValueError("placement_query_mismatch")
    def receiver_only(reason):
        resolved = resolve_receiver(frame, runtime, snapshot, reads, None, info, other_view)
        return receiver_packet(runtime, snapshot, frame, state, info, resolved, reason=reason)

    def local_packet(reason, moving=None):
        held_read = reads[0]
        if moving is None:
            moving = gripper_local_candidate(frame, runtime, held_read, info)
        if not moving:
            return receiver_only(reason)
        primary = moving
        if clipped(held_read, moving):
            try:
                fresh = other_held_view() if other_held_view and info.get("lift_checked") else None
                if (not fresh or fresh["observation_id"] != info["observation"]
                        or fresh["camera"] != info["other_camera"] or words(fresh["text"]) != words(info["query"])):
                    moving = None
                else:
                    view = Frame.read(runtime, snapshot, fresh["camera"])
                    moving = gripper_local_candidate(view, runtime, fresh, info)
            except MEASUREMENT_ERRORS:
                moving = None
            if not moving or clipped(fresh, moving):
                return receiver_only("held_mask_clipped")
            held_read = fresh
        # Mask overlap for receiver selection is meaningful only in the primary view.
        resolved = resolve_receiver(frame, runtime, snapshot, reads, primary, info, other_view)
        receiver, receiver_read, _ = resolved
        limitation = checks.partial_reason(info, held_read, moving, receiver, None, state, local=True)
        if not limitation:
            validate_measurements([dict(held_read, candidates=[moving]), dict(receiver_read, candidates=[receiver])])
        text, fields = receiver_packet(runtime, snapshot, frame, state, info, resolved,
                                       None if limitation else moving, limitation)
        fields.update(held_camera=held_read["camera"], held_selection="gripper_local_candidate")
        return text, fields

    if info.get("held_unconfirmed"):
        reason = info.get("held_reason", "manual_target_motion_unconfirmed")
        return receiver_only(reason) if skip_held else local_packet(reason)
    surface = checks.corroborate_surface(runtime, snapshot, frame, reads[0], info)
    try:
        moving, _, _, _ = moving_candidate(frame, runtime, reads[0], info)
    except ValueError as exc:
        if str(exc) != "moving_rgb_scale_no_match" or not surface:
            if str(exc) == "moving_rgb_scale_no_match":
                return local_packet(str(exc))
            if str(exc) == "moving_rgb_scale_multiple_matches":
                return receiver_only(str(exc))
            raise
        moving = surface[0]
    if surface and surface[0]["target_ref"] == moving["target_ref"]:
        moving, witness, _ = surface
    else:
        witness = None
    if clipped(reads[0], moving):
        return local_packet("held_mask_clipped", moving)
    receiver, receiver_read, receiver_rule = resolve_receiver(
        frame, runtime, snapshot, reads, moving, info, other_view)
    m, d = moving["localization"], receiver["localization"]
    if min(m["inlier_point_count"], d["inlier_point_count"]) < 24 or d["primary_component_fraction"] < .65:
        raise ValueError("insufficient_mask_support")
    limitation = checks.partial_reason(info, reads[0], moving, receiver, witness, state)
    if not limitation:
        validate_measurements([dict(reads[0], candidates=[moving]), dict(receiver_read, candidates=[receiver])])
    return receiver_packet(runtime, snapshot, frame, state, info, (receiver, receiver_read, receiver_rule),
                           None if limitation else moving, limitation)


def published_placement_reads(session, info, step):
    def current(read):
        if (not isinstance(read, dict) or read.get("camera") != info["camera"]
                or read.get("observation_id") != info["observation"] or not read.get("candidates") or read.get("error")):
            return False
        # Context projection can retain the positions but omit scores or clipping evidence.
        complete = {e.get("target_ref") for e in read.get("perception_evidence", {}).get("targets", ())
                    if type(e.get("mask_touches_image_boundary")) is bool}
        return all(c.get("target_ref") in complete and type(c.get("backend_score")) in (int, float)
                   and math.isfinite(c["backend_score"]) for c in read["candidates"])

    ready = {}
    for name, b in public_results(session.messages):
        if name not in ("vision_ground", "vision_segment"):
            continue
        if name == "vision_ground" and current(b) and isinstance(b.get("text"), str):
            ready[" ".join(words(b["text"]))] = b
    requested = [" ".join(words(info[k])) for k in ("query", "destination")]
    for message in session.messages:
        content = message.get("content")
        if message.get("role") != "user" or not isinstance(content, str) or not content.startswith("Background work prepared before"):
            continue
        try:
            packet = json.loads(content.partition("\n")[2])
        except ValueError:
            continue
        roles = packet.get("roles") or {}
        if (packet.get("observation_step") != step or roles.get("operation") != "placement_geometry"
                or roles.get("camera") != info["camera"] or not describes_destination(roles.get("destination"), info["destination"])):
            continue
        labels = [words(roles.get(k)) for k in ("moving_object", "destination")]
        if not all(labels) or not requested[0] or labels[0][-1] != requested[0].split()[-1] or labels[0] == labels[1]:
            continue
        rows = [b for item in packet.get("reads", ()) if current(b := item.get("result"))]
        for key, role in zip(requested, labels):
            matched = [b for b in rows if words(b.get("text")) == role]
            if len(matched) == 1:
                ready.setdefault(key, matched[0])
    return [ready.get(key) for key in requested]


def update_placement(owner, session, turn, *, launch_only=False):
    if turn.step == 0 or turn.terminal_lifecycle or session.interrupted:
        return
    from .robotwin_placement_probe import PlacementProbe
    oid = turn.current_observation_id
    if owner.placement_observation != oid:
        # Frozen, uncollected probes cannot publish artifacts into the next observation.
        if owner.placement_probe:
            owner.placement_probe[0].expired.set()
            owner._event(session, turn, "robotwin_placement_geometry_expired",
                         observation_id=owner.placement_observation, next_observation_id=oid,
                         completed=owner.placement_probe[0].future.done())
        owner.placement_observation = oid
        owner.placement_probe = None
        started = time.monotonic()
        try:
            from .robotwin_placement_roles import first_frame
            info = first_frame(owner.robotwin, session, turn)
            if info is None:
                return
            if info.get("geometry_skip"):
                owner._event(session, turn, "robotwin_placement_geometry_withheld", observation_id=oid,
                             reason=info["geometry_skip"])
                return
            destination = info["destination"]
            info["complete_packet"] = True
            other = {"front_camera": "head_camera", "head_camera": "front_camera"}.get(info["camera"])
            frozen = info.get("verified_frame") or select_state(session.gateway.runtime, turn.step)[1]
            cameras = frozen[-1]["cameras"]
            if other in cameras and fixed_camera(other, cameras[other]):
                info["other_camera"] = other
            args = [dict(camera=info["camera"], text=label, max_candidates=3)
                    for label in (info["query"], destination)]
            existing = published_placement_reads(session, info, turn.step)
            if skip_held_query(info):
                # Reserve the source slot without launching an unbound query.
                args[0] = existing[0] = None
            if info.get("other_camera") and not info.get("corrected_relation"):
                args.append(dict(camera=info["other_camera"], text=destination, max_candidates=3))
                existing.append(None)
            job = PlacementProbe(session.gateway, turn.step, args, existing, info, owner.config, started)
            owner.placement_probe = job, args, info, existing
            owner._event(session, turn, "robotwin_placement_geometry_started", observation_id=oid,
                         source_target=info["original_ref"], queries=[a for a in args if a], native_reads_started=job.read_count,
                         conditional_receiver_view=job.conditional)
        except MEASUREMENT_ERRORS as exc:
            owner._event(session, turn, "robotwin_placement_geometry_withheld", observation_id=oid, reason=str(exc)[:140])
    if not owner.placement_probe:
        return
    job, args, info, existing = owner.placement_probe
    if turn.step != info["step"] or session.bound_task_instruction != info["task"]:
        job.expired.set()
        owner.placement_probe = None
        owner._event(session, turn, "robotwin_placement_geometry_expired", observation_id=oid,
                     reason="placement_step_or_task_changed", completed=job.future.done())
        return
    if launch_only:
        return
    first = not job.gated
    if not job.ready(owner, session, turn):
        if first:
            owner._event(session, turn, "robotwin_placement_geometry_withheld", observation_id=oid,
                         reason="not_ready_at_first_projection")
        return
    owner.placement_probe = None
    try:
        text, evidence = job.collect(session.gateway)
        if evidence.get("preview"):
            from specrua.ora.agent.evidence.trajectory import ArtifactStore
            store = getattr(session, "artifacts", None) or ArtifactStore(
                getattr(session, "run_root", None) or session.gateway.runtime.control_root.parent)
            evidence["preview"] = store.reference(job.preview_path, kind="receiver_overlay", media_type="image/png")
        event = owner._event(session, turn, "robotwin_placement_geometry_delivered", observation_id=oid, physical_actions_executed=0,
                             reused_public_reads=sum(bool(r and not r.get("transfer")) for r in existing), **evidence)
        if evidence.get("preview"):
            session.messages.extend([
                dict(role="user", content=text, _source_event_ids=[event["event_id"]]),
                dict(role="user", content=[dict(type="image_url", image_url=dict(url=job.preview_url))],
                     _tool_image_step=turn.step, _source_event_ids=[event["event_id"]]),
            ])
            return
        session.messages.append(dict(role="user", content=text, _source_event_ids=[event["event_id"]]))
    except MEASUREMENT_ERRORS as exc:
        owner._event(session, turn, "robotwin_placement_geometry_withheld", observation_id=oid,
                     reason=str(exc)[:140], **job.timings())
