# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Short, inert skill suggestions computed from the Actor's public RoboTwin evidence."""
import json
import math
import re

from specrua.ora.agent.composition.schema_validation import ToolSurfaceError, validate_schema_instance
from .scene_preparation import _published_reads, qualified_grasp


def robotwin_surface(session):
    return any(function["name"] == "vision_ground" and {"head_camera","front_camera"} <= set(
        function["parameters"]["properties"].get("camera",{}).get("enum",())) for tool in session.tool_schemas
               for function in [tool["function"]])


def finger_extent(messages):
    """Recover the calibrated reference axial interval from the published embodiment manual."""
    pattern = (r"At reference finger qpos (\[[^\]]+\]) m, finger collision extent "
               r"along local approach from the controlled point is (\[[^\]]+\]) mm\.")
    records = set()
    for message in messages[:3]:
        text = message.get("content")
        if isinstance(text, str):
            for qpos, bounds in re.findall(pattern, text):
                records.add((tuple(json.loads(qpos)), tuple(json.loads(bounds))))
    if len(records) != 1:
        return None
    bounds = next(iter(records))[1]
    if len(bounds) != 2 or not all(type(v) in (int, float) and math.isfinite(v) for v in bounds) or bounds[0] >= bounds[1]:
        return None
    return [v / 1000 for v in bounds]


def public_results(messages):
    """Yield only published Actor results and delivered observation-worker results."""
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        if msg.get("role") == "tool":
            name = msg.get("name")
        elif msg.get("role") == "user" and content.startswith("Background read; applies only to observation "):
            _, _, content = content.partition("\n")
            name = None
        else:
            continue
        try:
            value = json.loads(content)
        except ValueError:
            continue
        if not isinstance(value, dict):
            continue
        if name is None:
            name = (value.get("query") or {}).get("name")
            value = value.get("result")
        if (isinstance(value, dict) and name in ("grasp_plan", "vision_ground", "vision_segment")
                and value.get("success") is not False and value.get("ok") is not False and not value.get("error")):
            yield name, value


def jaw_evidence(session, turn, body, target, candidate, arm, *, cache=None):
    """Project the current bound mask using the local axes in the released embodiment."""
    from specrua.ora.agent.tools.grounding_preview import VALID_DEPTH_M, _world_points
    from .placement_transfer import Frame
    from .robotwin_placement_geometry import select_state
    import numpy as np

    key = (arm, body["camera"], candidate["target_ref"]) if cache is not None else None
    if cache is not None and key in cache:
        return cache[key]
    pattern = rf"`{arm}_tcp` local approach (\[[^\]]+\]); jaw-closing line (\[[^\]]+\])"
    axes = {(tuple(json.loads(a)), tuple(json.loads(j))) for m in session.messages[:3]
            if isinstance(m.get("content"), str) for a, j in re.findall(pattern, m["content"])}
    if len(axes) != 1:
        raise ValueError("unknown_public_gripper_axes")
    app, jaw = axes.pop()
    if (app, jaw) != ((1,0,0),(0,1,0)):
        raise ValueError("unsupported_gripper_convention")
    _, snapshot, runtime = select_state(session.gateway.runtime, turn.step)
    frame = Frame.read(runtime, snapshot, body["camera"], fixed_only=False)
    mask = frame.target_mask(runtime, dict(target, candidates=[candidate]))
    rows, cols = np.nonzero(mask & np.isfinite(frame.depth) & (frame.depth > VALID_DEPTH_M[0]) & (frame.depth < VALID_DEPTH_M[1]))
    if len(rows) < 24:
        raise ValueError("insufficient_visible_jaw_surface")
    result = _world_points(frame.depth, rows, cols, frame.intrinsic, frame.camera_to_world), {"approach":app,"closing":jaw}
    if cache is not None:
        cache[key] = result
    return result


def grounded_target(session, turn, body, ref, *, bounds=False):
    return next(((result,c) for name,result in public_results(reversed(session.messages))
                  if name in ("vision_ground","vision_segment") and result.get("observation_id")==turn.current_observation_id
                  and result.get("camera")==body.get("camera") for c in result.get("candidates",()) if c.get("target_ref")==ref
                  and (c.get("localization") or {}).get("frame")=="world" and
                  (c["localization"].get("support_z_m") is not None or
                   (bounds and c["localization"].get("aabb_min_xyz_m")))), None)


def current_plan(session, turn):
    recent = [(body, key, events) for name, body, source, events, key, _ in _published_reads(session.messages, turn)
              if source == "actor_tool" and name == "grasp_plan" and qualified_grasp(body, key)]
    return recent[-1] if recent else None


def world_axes(q):
    import numpy as np
    from specrua.ora.agent.tools.world_axes import target_axes_world

    axes = target_axes_world(q, local_axes={"approach": (1, 0, 0), "closing": (0, 1, 0)})
    app, jaw = axes["approach"], axes["jaw_line"]
    return app, jaw, np.cross(app, jaw).tolist()


def candidate_card(body, loc, extent, xyz):
    import numpy as np

    def vector(v):
        return "[" + ",".join(f"{x:.3f}".replace("0.", ".", 1) if abs(x) < .9995 else f"{x:.3f}" for x in v) + "]"

    def number(value):
        return "-" if value is None else f"{value:.1f}"

    lines = ["Exact axes derived from published grasp_plan quaternions (R[:,0]=approach, R[:,1]=jaw, R[:,2]=third); "
             "no new perception or execution.",
             f"{body['arm']} id/rank ik(pre/app) tilt_deg approach jaw third span_mm support_gap_mm jaw_vs_axis_deg"]
    axis, support = loc.get("principal_axis_world"), loc.get("support_z_m")
    for c in body["candidates"][:3]:
        pose, ik = c["contact_pose"], c.get("ik_reachability") or {}
        app, jaw, third = world_axes(pose["orientation_xyzw"])
        status = "".join({True: "1", False: "0"}.get((ik.get(k) or {}).get("reachable"), "?")
                         for k in ("pregrasp", "approach"))
        span = gap = angle = None
        if xyz is not None:
            lo, hi = np.percentile(xyz @ jaw, [5, 95])
            span = 1000 * (hi - lo)
        if extent and support is not None:
            gap = 1000 * (min(pose["position_m"][2] + app[2]*d for d in extent) - support)
        if axis and math.hypot(*axis[:2]) > 1e-8 and math.hypot(*jaw[:2]) > 1e-8:
            # Both horizontal lines are unoriented.
            a, b = axis[:2], jaw[:2]
            angle = math.degrees(math.atan2(abs(a[0]*b[1] - a[1]*b[0]), abs(np.dot(a, b))))
        tilt = ik.get("approach_tilt_from_vertical_deg")
        lines.append(f"{c['candidate_id'][-6:]}/{c['rank']} {status} {number(tilt)} "
                     f"{vector(app)} {vector(jaw)} {vector(third)} {number(span)} {number(gap)} {number(angle)}")
    text = "\n".join(lines)
    if len(text) > 500:
        text = text.replace(lines[0], "Exact grasp_plan quaternion axes R[:,0:3]; no perception or execution.")
    return text


def publish_axes(owner, session, turn):
    from .robotwin_action_workers import ERRORS

    for name, body, source, events, key, _ in _published_reads(session.messages, turn):
        if name != "grasp_plan" or source != "actor_tool" or not qualified_grasp(body, key):
            continue
        identity = (key[0], "axes", body.get("grasp_query_ref") or tuple(c["candidate_id"] for c in body["candidates"]))
        if identity in owner.skill_seen:
            continue
        match = grounded_target(session, turn, body, key[1], bounds=True)
        loc, xyz = {}, None
        if match:
            loc = match[1]["localization"]
            try:
                xyz, _ = jaw_evidence(session, turn, body, *match, key[2], cache=owner.jaw_cache)
            except ERRORS:
                pass
        try:
            text = candidate_card(body, loc, finger_extent(session.messages), xyz)
        except ERRORS:
            continue
        owner.skill_seen.add(identity)
        event = owner._event(session, turn, "robotwin_grasp_candidate_axes", observation_id=key[0],
                             target_ref=key[1], arm=key[2], source_events=events, text=text, physical_actions_executed=0)
        session.messages.append(dict(role="user", content=text, _source_event_ids=[event["event_id"]]))


def skill_draft(session, turn, *, cache=None):
    import numpy as np
    from specrua.ora.agent.tools.world_axes import target_axes_world
    from specrua.ora.agent.tools.tool_errors import ToolError
    from .robotwin_reads import _bilateral_grasp

    plan = current_plan(session, turn)
    if not plan:
        return None, "no_current_plan"
    body, key, events = plan
    if not qualified_grasp(body, key) or key[0] != turn.current_observation_id:
        return None, "no_current_plan"
    if _bilateral_grasp(session.bound_task_instruction):
        return None, "explicit_two_arm_grasp"
    ref, arm = key[1:3]
    candidates = sorted((c for c in body["candidates"] if isinstance(c,dict) and type(c.get("rank")) is int),
                        key=lambda c:c["rank"])
    def double_ik(row):
        ik = row.get("ik_reachability") or {}
        return (ik.get("reachable") is True and (ik.get("pregrasp") or {}).get("reachable") is True
                and (ik.get("approach") or {}).get("reachable") is True)
    candidates = [c for c in candidates if double_ik(c)]
    if not candidates:
        return None, "unverified_pregrasp_or_approach_ik"
    match = grounded_target(session, turn, body, ref)
    extent = finger_extent(session.messages)
    if not match or not extent or arm not in ("left","right"):
        return None, "missing_reference_finger_or_visible_support"
    measurement, target = match
    support = target["localization"]["support_z_m"]
    if not isinstance(support,(int,float)) or not math.isfinite(support):
        return None, "invalid_visible_support"
    try:
        xyz, local = jaw_evidence(session,turn,body,measurement,target,arm,cache=cache)
    except (ValueError, TypeError, IndexError, KeyError, OSError, ToolError) as exc:
        return None, str(exc)[:100]
    viable = []
    reasons = []
    for c in candidates:
        pose = c.get("contact_pose") or {}
        tilt = c["ik_reachability"].get("approach_tilt_from_vertical_deg")
        try:
            quaternion = pose["orientation_xyzw"]
            if not (.998 <= np.linalg.norm(quaternion) <= 1.002):
                raise ValueError("invalid_quaternion")
            axes = target_axes_world(quaternion, local_axes=local)
            app,jaw = axes["approach"],axes["jaw_line"]
            lo, hi = np.percentile(xyz @ np.asarray(jaw), [5,95])
            span = float(hi-lo)*1000
            z = pose["position_m"][2]
            gap = min(z + app[2]*offset for offset in extent) - support
            if not all(math.isfinite(x) for x in (span,tilt,gap)) or not 0 <= tilt <= 180 or span <= 0:
                raise ValueError("invalid_candidate_geometry")
        except (ValueError,TypeError,IndexError,KeyError,ToolError):
            reasons.append("invalid_candidate_geometry")
            continue
        if gap <= 0:
            reasons.append("reference_finger_axis_below_visible_support")
        elif span > 68:
            reasons.append("visible_jaw_span_over_68mm")
        else:
            viable.append((c,tilt,gap,span,app,jaw))
    if not viable:
        return None, reasons[0] if len(set(reasons))==1 else "no_candidate_passes_all_geometry_gates"
    choice = viable[0]
    if choice[1] > 35:
        choice = next((v for v in viable if v[1] <= 30),choice)
    c,tilt,gap,span,app,jaw = choice
    name = "grasp_execute"
    schema = next((t["function"]["parameters"] for t in session.tool_schemas if t["function"]["name"]==name),None)
    if schema is None:
        return None, "no_public_skill_or_bound_arm"
    args = dict(candidate_id=c.get("candidate_id"), rationale=f"{arm}, dual IK, tilt={tilt:.1f}deg, jaw_xy=[{jaw[0]:+.2f},{jaw[1]:+.2f}], "
                f"visible_jaw_span_mm={span:.1f}, support_gap_mm={1000*gap:.1f} (reference axial)")
    try:
        validate_schema_instance(args,schema,root_path="$input")
    except ToolSurfaceError:
        return None, "incompatible_skill_schema"
    text = "Optional " + json.dumps(dict(name=name,arguments=args),separators=(",",":"))
    if len(text)>280:
        return None, "draft_length"
    return dict(text=text,candidate_id=args["candidate_id"],target_ref=ref,arm=arm,rank=c["rank"],approach_tilt_deg=tilt,
                approach_world=app,jaw_world=jaw,visible_jaw_span_mm=span,jaw_span_policy_limit_mm=68,
                reference_axial_gap_m=gap,source_events=events),None


def offer_grasp_draft(owner, session, turn, *, preview=False):
    if turn.terminal_lifecycle or session.interrupted:
        return False
    if not preview:
        publish_axes(owner, session, turn)
    draft, reason = skill_draft(session, turn, cache=getattr(owner, "jaw_cache", None))
    if draft is None:
        from .robotwin_pregrasp_fallback import offer
        if offer(owner, session, turn, reason, preview):
            return True
    if preview:
        return False
    if draft is None:
        if reason != "no_current_plan" and (turn.current_observation_id,reason) not in owner.skill_seen:
            owner.skill_seen.add((turn.current_observation_id,reason))
            owner._event(session,turn,"robotwin_skill_draft_withheld",reason=reason,observation_id=turn.current_observation_id)
        return False
    key = (turn.current_observation_id,draft["candidate_id"])
    if key not in owner.skill_seen:
        owner.skill_seen.add(key)
        event = owner._event(session,turn,"robotwin_skill_draft_delivered",observation_id=turn.current_observation_id,
                             physical_actions_executed=0,**draft)
        session.messages.append(dict(role="user",content=draft["text"],_source_event_ids=[event["event_id"]]))
    return True
