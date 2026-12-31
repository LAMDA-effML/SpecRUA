# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare native reads from evidence published for the current observation."""

import ast
import json
import re
import time

from specrua.ora.agent.composition.schema_validation import ToolSurfaceError, validate_schema_instance
from specrua.ora.agent.tools.target_refusals import TARGET_REF_PATTERN
from specrua.ora.agent.tools.tool_errors import ToolError

from .routine_measurements import number
from .tool_arguments import _arguments


def scene_inputs(messages):
    first = next((m for m in messages if m.get("role") == "assistant"), {})
    calls = {c["id"]: c["function"] for c in first.get("tool_calls") or []}
    targets, points = set(), {}

    def point(label, xyz):
        if isinstance(xyz, list) and len(xyz) == 3 and all(number(v) for v in xyz):
            label = re.sub(r"[^a-zA-Z0-9_]", "_", str(label))[:40]
            if label and label not in points and xyz not in points.values():
                points[label] = xyz

    for reply in messages:
        call = calls.get(reply.get("tool_call_id"))
        if not call or reply.get("role") != "tool" or reply.get("name") != call["name"]:
            continue
        try:
            body = json.loads(reply["content"])
            args = call.get("arguments", {})
            args = json.loads(args) if isinstance(args, str) else args
        except (TypeError, ValueError):
            continue
        if not isinstance(body, dict) or body.get("success") is False or body.get("ok") is False or "error" in body:
            continue
        name = call["name"]
        if name in ("vision_ground", "vision_segment"):
            candidates = [c for c in body.get("candidates", []) if isinstance(c, dict) and c.get("target_ref")]
            targets.update(c["target_ref"] for c in candidates)
            if len(candidates) == 1:
                c = candidates[0]
                label = args.get("text") or c["target_ref"]
                loc = c.get("localization") or {}
                if loc.get("frame") == "world":
                    point(label, loc.get("center_xyz_m"))
        elif name == "mark_point":
            for mark in body.get("marks", []):
                if mark.get("status") == "solved" and mark.get("point_id"):
                    point(mark["point_id"], mark.get("xyz_m"))
        elif name == "geometry_query":
            for sample in body.get("points", []):
                uv = sample.get("pixel_uv")
                if sample.get("valid") is True and isinstance(uv, list) and len(uv) == 2:
                    point(f"{body.get('camera')}_u{uv[0]}v{uv[1]}", sample.get("world_xyz_m"))
    return sorted(targets), points


def observation_objects(observation):
    content = observation.get("content", [])
    texts = [content] if isinstance(content, str) else [p.get("text") for p in content if p.get("type") == "text"]
    for text in texts:
        try:
            obj = json.loads(text)
        except (ValueError, TypeError):
            continue
        if not isinstance(obj, dict):
            continue
        yield obj


def current_arm(observation, *, target_ref=None, stationary_refresh=False):
    for obj in observation_objects(observation):
        effect = obj.get("last_action_effect")
        if not isinstance(effect, dict):
            continue
        summary = effect.get("action_summary") or {}
        if stationary_refresh:
            detail = effect.get("detail") or {}
            arms = detail.get("target_arms") if isinstance(detail, dict) else None
            if isinstance(arms, list) and len(arms) == 1 and arms[0] in ("left", "right"):
                return arms[0]
        if not isinstance(summary, dict):
            summary = {}
        entries = [v for v in (effect, summary, *(summary.get("targets") or [])) if isinstance(v, dict)]
        if target_ref is not None:
            matched = [v for v in entries if v.get("target_ref") == target_ref]
            if not matched:
                continue  # The previous action's arm alone does not designate the next grasp's arm.
            entries = matched + [v for v in (effect, summary) if not v.get("target_ref")]
        arms = {v["arm"] for v in entries if v.get("arm") in ("left", "right")}
        if len(arms) == 1:
            return arms.pop()
    return None


GRASP_EVIDENCE_TOOLS = {"vision_ground", "vision_segment", "align_plan", "grasp_plan"}


def _published_reads(messages, turn):
    # A restored turn can already contain several completed tool rounds.
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if message is turn.observation or "_observation" in message:
            if message is not turn.observation and message["_observation"].get("observation_id") != turn.current_observation_id:
                return
            break
    else:
        return
    calls = {}
    for message in messages[i + 1:]:
        if message.get("role") == "assistant":
            calls.clear()
            for call in message.get("tool_calls") or ():
                if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                    continue
                function = call.get("function")
                if not isinstance(function, dict) or function.get("name") not in GRASP_EVIDENCE_TOOLS:
                    continue
                try:
                    _, args = _arguments(call)
                except ToolError:
                    continue
                calls[call["id"]] = function["name"], args
            continue
        name = message.get("name")
        content = message.get("content")
        delivered = (message.get("_auto_source") or {}).get("observation_id") == turn.current_observation_id
        if message.get("role") == "tool" and name in GRASP_EVIDENCE_TOOLS:
            source = "actor_tool"
            call = calls.get(message.get("tool_call_id"))
            query_args = call[1] if call and call[0] == name else None
        elif message.get("role") == "user" and delivered and isinstance(content, str):
            header, _, content = content.partition("\n")
            name = next((n for n in ("vision_ground", "vision_segment") if
                         header == f"Background read; applies only to observation {turn.step}. Actual public {n} result:"), None)
            if not name:
                continue
            source = "delivered_worker_tool"
        else:
            continue
        try:
            body = json.loads(content)
        except (TypeError, ValueError):
            continue
        if source == "delivered_worker_tool" and isinstance(body, dict):
            query = body.get("query")
            if not isinstance(query, dict) or query.get("name") != name:
                continue
            query_args = query.get("arguments")
            if isinstance(query_args, str):
                try:
                    query_args = json.loads(query_args)
                except ValueError:
                    query_args = None
            body = body.get("result")
        if (isinstance(body, dict) and body.get("ok") is not False and body.get("success") is not False
                and "error" not in body and body.get("status") not in ("error", "failed", "invalid", "rejected")):
            key = grasp_key(turn.current_observation_id, query_args) if name == "grasp_plan" and isinstance(query_args, dict) else None
            origin = dict(message.get("_auto_source") or {})
            if isinstance(query_args, dict):
                origin["query_arguments"] = query_args
            yield name, body, source, message.get("_source_event_ids", []), key, origin


def _instruction_arm(text):
    text = (text or "").lower()
    if len(set(re.findall(r"\b(left|right) arm\b", text))) != 1:
        return None
    for clause in re.split(r"[,;.!?\n]", text):
        if re.search(r"\b(?:not|never|avoid|without|either|or|both)\b|n't\b", clause):
            continue
        match = re.search(r"\b(?:use|using|with)\s+(?:(?:the|your|its)\s+)?(left|right) arm\b", clause)
        if match:
            return match[1]
    return None


def first_ready_grasp(messages, turn, surface, instruction, *, robotwin=False, attempted=(), prefetch_filter=False, free_arm_only=False):
    """Choose one native-ranked public target and wait for any required arm."""
    observation = turn.current_observation_id
    top = None
    planned_arms = {}
    completed = set()
    targets = []
    for name, body, source, events, key, origin in _published_reads(messages, turn):
        if key is not None and qualified_grasp(body, key):
            completed.add(key)
        if name in ("vision_ground", "vision_segment"):
            if body.get("observation_id") != observation or not isinstance(body.get("candidates"), list):
                continue
            for index, candidate in enumerate(body["candidates"]):
                if not isinstance(candidate, dict) or candidate.get("valid") is False:
                    continue
                ref = candidate.get("target_ref")
                if (not isinstance(ref, str) or not re.fullmatch(TARGET_REF_PATTERN, ref)
                        or candidate.get("observation_id", observation) != observation):
                    continue
                rank = candidate.get("rank", index)
                if type(rank) is not int or rank < 0:
                    continue
                if robotwin:
                    targets.append((rank, ref, source, events, origin, body, candidate, name))
                # Equal ranks across public replies keep publication order.
                if top is None or rank < top[0]:
                    top = rank, ref, source, events
        elif body.get("observation_id", observation) == observation:
            ref = body.get("target_ref")
            arms = {body[k] for k in ("arm", "requested_arm") if body.get(k) in ("left", "right")}
            if isinstance(ref, str) and arms:
                planned_arms.setdefault(ref, set()).update(arms)
    if robotwin:
        from .robotwin_reads import select_grasp
        return select_grasp(targets, planned_arms, completed, turn, surface, instruction, attempted,
                            prefetch_filter=prefetch_filter, free_arm_only=free_arm_only)
    if top is None:
        return None
    rank, ref, source, events = top
    args = {"target_ref": ref}
    properties = surface.get("properties", {})
    if "max_candidates" in properties:
        args["max_candidates"] = 3
    evidence = dict(target_rank=rank, target_source=source, source_event_ids=events)
    if "arm" in surface.get("required", ()):
        arm_schema = properties.get("arm", {})
        allowed = set(arm_schema.get("enum", ()))
        if "const" in arm_schema:
            allowed = {arm_schema["const"]}
        sources = {
            "tool_surface": allowed if allowed in ({"left"}, {"right"}) else set(),
            "task_instruction": {_instruction_arm(instruction)} - {None},
            "current_target_effect": {current_arm(turn.observation, target_ref=ref)} - {None},
            "target_plan": planned_arms.get(ref, set()),
        }
        arms = set().union(*sources.values())
        if len(arms) != 1:
            return None
        args["arm"] = arms.pop()
        evidence["arm_sources"] = [label for label, values in sources.items() if values]
    try:
        validate_schema_instance(args, surface, root_path="$input")
    except ToolSurfaceError:
        return None
    if grasp_key(observation, args) in completed:
        return None
    return args, evidence


def grasp_key(observation, args):
    if (not observation or set(args) - {"target_ref", "max_candidates", "arm"} or
            not isinstance(args.get("target_ref"), str) or not args["target_ref"]):
        return None
    count = args.get("max_candidates", 3)
    if type(count) is not int or not 1 <= count <= 3 or ("arm" in args and args["arm"] not in ("left", "right")):
        return None
    return observation, args["target_ref"], args.get("arm"), count


def qualified_grasp(result, key):
    return (key is not None and isinstance(result, dict) and result.get("success") is True
            and isinstance(result.get("candidates"), list) and bool(result["candidates"])
            and (result.get("observation_id"), result.get("target_ref"), result.get("arm")) == key[:3])


FORMULAS = {"distance": "np.linalg.norm(b-a)", "xy_distance": "np.linalg.norm(b[:2]-a[:2])",
            "dx": "b[0]-a[0]", "dy": "b[1]-a[1]", "dz": "b[2]-a[2]"}


def numeric_task(points):
    return ("Choose a scalar only if the current task needs that specific relation and the values are not already "
            "reported. You may abstain. Use exactly two vector bindings a and b copied from the named WORLD points "
            "below. Pick ONE declared expression and its matching output name, e.g. dz = b[2]-a[2], outputs=[\"dz\"]. "
            "Supported expressions " + json.dumps(FORMULAS) + ". The result is a measured relation in meters, "
            "never an action, pose, orientation or clearance claim. Named measurements " + json.dumps(points))


def bound_scalar(args, points):
    from specrua.ora.agent.tools.compute_arguments import read_bindings
    from specrua.ora.agent.tools.tool_errors import ToolError
    try:
        bindings = read_bindings(args.get("bindings"))
        names = args.get("outputs") or []
        if len(names) != 1 or names[0] not in FORMULAS or set(bindings) != {"a", "b"}:
            return None
        name = names[0]
        expected = ast.dump(ast.parse(f"{name} = {FORMULAS[name]}"))
        if ast.dump(ast.parse(args["expressions"])) != expected:
            return None
        labels = []
        for key in ("a", "b"):
            raw = bindings[key]
            vec = raw.get("value") if isinstance(raw, dict) else raw
            if not isinstance(vec, list) or len(vec) != 3 or not all(number(v) for v in vec):
                return None
            close = [k for k, v in points.items() if max(abs(x-y) for x,y in zip(v,vec)) <= 0.00001]
            if len(close) != 1:
                return None
            labels.append(close[0])
        if labels[0] == labels[1]:
            return None
        output = f"{name}_{labels[0][:16]}_to_{labels[1][:16]}_m"
        return dict(bindings=[{"name":k, "value":points[label], "from":label} for k,label in zip(("a","b"),labels)],
                    expressions=f"{output} = {FORMULAS[name]}", outputs=[output])
    except (KeyError, TypeError, ValueError, SyntaxError, ToolError):
        return None


class GraspRead:
    """Join one exact Actor read and import its native evidence only on demand."""

    def __init__(self, gateway, observation, step, args, *, slot=None):
        from .crowd_explore import _ReadOnlyGateway
        from .readonly_prefetch import ReadOnlyPrefetch
        self.args = args
        self.key = grasp_key(observation, args)
        self.served = False
        self.start = time.monotonic()
        call_id = f"native-grasp-prefetch-{step}" if slot is None else f"native-grasp-prefetch-{step}-{slot}"
        call = {"id": call_id, "function": {"name":"grasp_plan", "arguments":args}}
        self.job = ReadOnlyPrefetch(_ReadOnlyGateway(gateway, {"grasp_plan"}), [call], step, perception=True, grasp=True)

    def consume(self, gateway):
        asked = time.monotonic()
        ready = self.job.future.done()
        evidence = None
        reason = None
        try:
            results = self.job.future.result()[0]
            raw = next(iter(results.values()), None)
            if isinstance(raw, Exception):
                raise raw
            if not qualified_grasp(raw, self.key):
                reason = "no_qualified_native_candidates"
            else:
                evidence = self.job.collect(gateway).execute("grasp_plan", self.args)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {str(exc)[:140]}"
        end = time.monotonic()
        repeat = self.served
        self.served = evidence is not None
        return evidence, dict(ready_on_request=ready, repeat_hit=repeat, actor_wait_s=end - asked,
                              native_elapsed_s=self.job.finished_at - self.start,
                              overlap_s=0. if repeat else max(0., min(asked, self.job.finished_at) - self.start),
                              candidates=len(evidence["candidates"]) if evidence else 0, reason=reason)
