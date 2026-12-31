# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare one conditional placement for a committed grasp, then rebind it to the next frame."""
import re

import numpy as np

from .robotwin_placement_geometry import (
    MEASUREMENT_ERRORS, clipped, describes_destination, original, placement_relation, select_state, words,
)
from .robotwin_reads import _overlap
from .robotwin_skill_draft import public_results
from .tool_arguments import _arguments

PROMPT = """Identify the immediate placement subtask for the submitted grasp, conditional on success.
Use the target's camera and box, task order and public history. Copy short noun phrases
from the task or published queries. Keep colors and other instance qualifiers. Name the reference
object alone, excluding side words. Resolve pronouns to an explicitly named object. For a stack,
identify the next support for this particular object. If there is no single next placement, only
a region, a handoff, or any uncertainty, use relation 'none' and empty names. No poses or actions."""
PROPERTIES = dict(moving_object=dict(type="string", maxLength=100),
                  destination=dict(type="string", maxLength=100),
                  relation=dict(type="string", enum=["none", "on", "inside", "left of", "right of", "beside"]))


def prepare(workers, session, turn, reply):
    task = session.bound_task_instruction
    if (not reply or len(reply.calls) != 1 or not session.last_action_id
            or not re.search(r"\b(place|put|move|set|setting|drop|load|stack|into|onto|inside)\b", task, re.I)
            or re.search(r"\b(hand[ -]?over|switch to the (left|right) arm|transfer|pour|hammer|hit|insert|rotate|turn over)\b", task, re.I)):
        return None
    name, args = _arguments(reply.calls[0])
    if name != session.last_action_public_name:
        return None
    if name == "set_gripper":
        from .robotwin_manual_placement import prepare_manual
        return prepare_manual(workers, session, turn, args)
    cid = args.get("candidate_id")
    if name != "grasp_execute" or not cid or args.get("stop_before_commit"):
        return None
    oid = turn.current_observation_id
    reads = [(n, b) for n, b in public_results(session.messages) if b.get("observation_id") == oid]
    bindings = {(b["target_ref"], b["arm"], b["camera"]) for n, b in reads if n == "grasp_plan"
                and b.get("success") is True and any(c.get("candidate_id") == cid for c in b["candidates"])}
    if len(bindings) != 1:
        raise ValueError("no_unique_committed_target")
    ref, arm, camera = bindings.pop()
    body, target = next((b, c) for n, b in reversed(reads) if n in ("vision_ground", "vision_segment")
                        and b["camera"] == camera for c in b["candidates"] if c.get("target_ref") == ref)
    return start(workers, session, turn, reads, body, target, arm, cid)


def start(workers, session, turn, reads, body, target, arm, cid, *, manual=None):
    task, oid = session.bound_task_instruction, turn.current_observation_id
    ref, camera = target["target_ref"], body["camera"]
    query = body.get("text")
    if target.get("rank", 0) != 0:
        query = None
    if not query:
        aliases = {b["text"] for n, b in reads if n == "vision_ground" and b.get("text") and b["camera"] == camera
                   and any(c.get("rank") == 0 and _overlap(target.get("bbox_xyxy"), c.get("bbox_xyxy")) >= .9
                           for c in b["candidates"])}
        query = aliases.pop() if len(aliases) == 1 else None
    queries = list(dict.fromkeys(b["text"] for n, b in reads if n == "vision_ground" and b.get("text")))[-10:]
    payload = dict(action_id=session.last_action_id, candidate_id=cid, target_ref=ref, arm=arm, camera=camera,
                   bbox_xyxy=target.get("bbox_xyxy"), query=query, published_queries=queries)
    prompt, trigger = PROMPT, "grasp_committed"
    prompt += " For proximity to a named object, map 'near' and 'close to' to 'beside'."
    if manual:
        trigger = "manual_close_committed"
        prompt += (" A single gripper was commanded closed. The box refers to source_observation_id "
                   "and may be occluded now. Identify the object at the indicated gripper only if clear.")
        payload.update(source_observation_id=body["observation_id"], tcp_xyz_m=manual.pose[:3, 3].tolist())
    rule = placement_relation(task)
    receiver = None
    dest = phrase(rule[1])
    if (dest and phrase(query) and words(dest) != words(query)
            and not any(describes_destination(label, dest) for label in queries)):
        try:
            receiver = prefetch_receiver(session, turn, camera, dest)
        except MEASUREMENT_ERRORS as exc:
            workers._event(session, turn, "robotwin_receiver_skipped", reason=str(exc)[:140])
    job = workers.launch(session, turn, "action_task", "placement_roles", prompt, payload, PROPERTIES, trigger)
    workers._event(session, turn, "robotwin_placement_prepared", observation_id=oid, physical_actions_executed=0,
                   worker_call_id=job["prepared"][3] if job else None,
                   receiver_prefetch=receiver[1] if receiver else None, **payload)
    return dict(**payload, step=turn.step, observation_id=oid, task=task, job=job, rule=rule,
                receiver=receiver, manual=manual)


def phrase(value):
    label = " ".join((value or "").split()).lower()
    label = re.sub(r"^(the|a|an) ", "", label)
    if (not words(label) or len(label) > 100 or re.search(r"[,;.!?\n]|\b(and|then|into|onto|on|from)\b", label)
            or label in {"it", "there", "them", "place", "position", "center", "middle", "table center"}
            or label in {"row", "order", "left", "right", "top", "top of each other", "each other"}
            or label.endswith(("left side", "right side", " center"))):
        return None
    return label


def anchored(tokens, corpus):
    """Match a whole noun phrase within one source, allowing word-boundary and inflection changes."""
    ignore = {"a", "an", "the", "of", "s"}

    def forms(word):
        yield word
        if word.endswith("s") and len(word) > 3:
            yield word[:-1]
        if word.endswith("es") and len(word) > 4:
            yield word[:-2]

    def matches(a, b):
        return any(x == y or min(len(x), len(y)) >= 5 and (x.startswith(y) or y.startswith(x))
                   for x in forms(a) for y in forms(b))

    key = [t for t in tokens if t not in ignore]
    if not key or {"center", "middle"}.intersection(key):
        return False
    label = "".join(key)
    for seq in corpus:
        seq = [t for t in seq if t not in ignore]
        for i in range(len(seq)):
            if len(seq) - i >= len(key) and all(matches(x, y) for x, y in zip(key, seq[i:])):
                return True
            for j in range(i + 1, len(seq) + 1):
                compact = "".join(seq[i:j])
                if label == compact:
                    return True
                if len(compact) >= len(label):
                    break
    return False


def resolve(record, judgment):
    query = phrase(record["query"])
    if judgment:
        if judgment["relation"] == "none":
            return None
        moving, dest = (phrase(judgment[k]) for k in ("moving_object", "destination"))
        relation = judgment["relation"]
        corpus = [words(text) for text in (record["task"], *record["published_queries"])]

        def quoted(label):
            return anchored(words(label), corpus)

        # A published identity can be made more specific, never silently relabelled.
        markers = {"inside": r"\b(in|into|inside)\b", "on": r"\b(on|onto|stack|to)\b",
                   "beside": r"\b(beside|next to|alongside|near|close to)\b", "left of": r"\bleft\s+(of|side)\b",
                   "right of": r"\bright\s+(of|side)\b"}
        # A bound grounding query can contain conjunctions disallowed in generated names.
        bound = (record["query"] or "").strip()
        if (words(bound) and words(bound) != words(dest)
                and words(judgment["moving_object"]) and words(judgment["moving_object"]) != words(dest)
                and (not quoted(moving) or not set(words(bound)) <= set(words(moving)))):
            moving = bound
        if ((quoted(moving) or bound and moving == bound)
                and quoted(dest) and words(moving) != words(dest)
                and (not bound or set(words(bound)) <= set(words(moving)))
                and re.search(markers[relation], record["task"], re.I)):
            return moving, relation, dest, "worker"
    relation, dest = record["rule"]
    dest = phrase(dest)
    if query and dest and words(query) != words(dest) and anchored(words(dest), [words(record["task"])]):
        return query, relation, dest, "rule"
    return None


def prefetch_receiver(session, turn, camera, dest):
    """At most one extra read of the frozen pre-grasp frame, concurrent with the role decision."""
    from .crowd_explore import _ReadOnlyGateway
    from .readonly_prefetch import ReadOnlyPrefetch
    from .placement_transfer import fixed_camera

    _, snapshot, _ = select_state(session.gateway.runtime, turn.step)
    cameras = snapshot[2]["cameras"]
    view = next((c for c in (camera, "head_camera", "front_camera")
                 if c in cameras and fixed_camera(c, cameras[c])), None)
    if not view:
        return None
    args = dict(camera=view, text=dest, max_candidates=2)
    call = dict(id=f"receiver-{turn.step}", function=dict(name="vision_ground", arguments=args))
    gateway = _ReadOnlyGateway(session.gateway, {"vision_ground"})
    return ReadOnlyPrefetch(gateway, [call], turn.step, perception=True, placement=True), args


def receiver_ready(session, job, record):
    from .robotwin_action_workers import in_motion
    if record.get("manual"):
        return job.finished_at <= record["manual"].deadline
    return in_motion(session, job.finished_at)


def receiver_hint(session, info, record):
    """An earlier box alone is insufficient to carry a receiver across an action."""
    old_id = record["observation_id"]
    center = info["prior_receiver_center"]
    reads = public_results(reversed(session.messages))
    if center is None:
        if not record["receiver"]:
            return None
        job, args = record["receiver"]
        if (args["camera"] != info["camera"] or not describes_destination(args["text"], info["destination"])
                or not job.future.done() or job.state() != "completed"
                or not receiver_ready(session, job, record)):
            return None
        body = job.collect(session.gateway).execute("vision_ground", args)
        reads = [("vision_ground", body)]
    for name, body in reads:
        if (name != "vision_ground" or body.get("observation_id") != old_id
                or body.get("camera") != info["camera"] or not body.get("candidates")
                or not describes_destination(body.get("text"), info["destination"])):
            continue
        candidate, *others = body["candidates"]
        score = candidate.get("backend_score", 0.)
        if (candidate["rank"] != 0 or score < .65 or any(score - c["backend_score"] < .30 for c in others)):
            continue
        loc = candidate.get("localization") or {}
        xyz = loc.get("center_xyz_m")
        if (candidate.get("target_ref") == info["original_ref"] or clipped(body, candidate)
                or loc.get("frame") != "world" or loc.get("status") != "localized"
                or not xyz or len(xyz) != 3 or not np.isfinite(xyz).all() or (center is not None and xyz != center)
                or np.linalg.norm(np.subtract(xyz, info["prior_center"])) < .02):
            continue
        # Recheck after dispatching the independent held-object query.
        info["receiver_prior"] = record["step"], body
        return


def first_frame(workers, session, turn):
    record, workers.placement = workers.placement, None
    if not record:
        return None
    if record.get("manual"):
        return record["manual"].advance(workers, session, turn, record)
    if (record["step"] + 1 != turn.step or record["action_id"] != session.last_action_id
            or record["task"] != session.bound_task_instruction or record["observation_id"] == turn.current_observation_id):
        workers.drop(record)
        raise ValueError("stale_placement")
    result = workers.result(session, turn, record["job"], motion=True)
    roles = resolve(record, result)
    if not roles:
        raise ValueError("no_unambiguous_placement")
    moving, relation, dest, _ = roles
    info = original(session, turn, dest, prepared=record, moving=moving, relation=relation)
    if info is None:
        raise ValueError("missing_grasp_receipt")
    return deliver(session, record, info, roles)


def deliver(session, record, info, roles):
    _, relation, dest, _ = roles
    from .robotwin_placement_evidence import phase
    info["receiver_packet"] = True
    # Manual verification is recorded only after the bound close and lift.
    lift = (info.get("lift_probe") or {}).get("measured_tcp_lift_m")
    info["lift_checked"] = bool(record.get("verification", {}).get("lift_m", 0) >= .015
                                or lift is not None and lift >= .015)
    info["geometry_skip"] = phase(info)
    # A loose worker match on "to" must not override an explicit containment relation.
    rule, support = record["rule"]
    if (rule == "inside" and relation == "on" and set(words(dest)) <= set(words(support))):
        info["corrected_relation"] = relation
        info["relation"] = rule
    if record.get("manual"):
        hand = record["manual"]
        center = np.percentile(hand.points, [2.5, 97.5], axis=0).mean(axis=0)
        info["local_offset"] = (center - hand.pose[:3, 3]) @ hand.pose[:3, :3]
    if not info.get("geometry_skip"):
        try:
            receiver_hint(session, info, record)
        except MEASUREMENT_ERRORS:
            pass
    return info
