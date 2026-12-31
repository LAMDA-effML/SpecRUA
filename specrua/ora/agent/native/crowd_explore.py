# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Run read-only local workers alongside the Actor."""


import ast
import copy

from specrua.models import worker_provider
import hashlib
import json
import math
import re
import time
from concurrent.futures import FIRST_COMPLETED, wait

from specrua.ora.agent.composition.schema_validation import ToolSurfaceError, validate_schema_instance
from specrua.ora.agent.context.projection import _pressure_estimated_tokens, _provider_message
from specrua.ora.agent.evidence.motion_feedback import _vector3
from specrua.ora.agent.evidence.trajectory import canonical_bytes
from specrua.ora.agent.providers.openai_wire_options import validate_request_options
from specrua.ora.agent.tools.compute_arguments import normalize_block
from specrua.ora.agent.tools.tool_errors import ToolError

from specrua.models import local_messages
from .routine_measurements import CHECK_ASSIGNMENT, admit_one
from .scene_preparation import (
    GRASP_EVIDENCE_TOOLS, GraspRead, bound_scalar, current_arm, first_ready_grasp, grasp_key, numeric_task, scene_inputs,
)
from .contact_detail import _position
from .spec_robotic_action import SpecRoboticAction
from .tool_arguments import _arguments


PLANNER = """You are the main robot planner and sole actor. Keep all your tools:
continue important exploration, calculations, planning and physical execution.
Use crowd_explore to delegate 2-3 complementary information-gathering tasks to
cheap parallel local workers: alternative identifications, geometry, background
lookup or other supporting exploration.
Workers execute real read-only queries without approval; they never choose or
execute physical actions. When several useful lines of inquiry exist, dispatch
them early. Your own read-only queries are OPTIONAL: you may delegate all needed
reads and think ahead about subsequent steps, calculations and conditional plans
while workers gather evidence. Do not invent results or commit an action that
requires missing evidence. You may combine crowd_explore with your own read-only
tool calls in the SAME response when useful. Dispatch returns immediately; keep
progressing independently, without polling or waiting for everyone. Do not make
extra queries or extra model turns just to stay busy. Use crowd_wait only if a necessary fact is still missing and no
useful independent work remains. Do not delegate trivial or duplicate work just
to occupy workers. Results arrive before subsequent requests. Actual tool outputs
are evidence; short worker summaries are fallible interpretations, not facts.
Use relevant findings directly without a separate review call. Ignore irrelevant
findings; do not repeat a query solely to approve it. You alone decide ALL actions
and check official task success. A physical action must be the only tool call in
a response and ends current-state exploration. Keep dispatch and planning brief.
"""

EXPLORER = """You are a read-only information-gathering worker for a robot planner.
Your ONLY assignment is below. Use the real read-only tools to obtain the needed
information. You may chain queries from their actual results. Do not propose,
choose or execute robot actions, predict future observations, or assess task
completion. Do not invent measurements or references. Stop once the assignment
is answered; do not repeat failed queries unchanged. Return a short factual
summary (at most 120 words) with remaining uncertainty; no chain of thought.
Actual public tool results and images are delivered separately to the planner.
Assignment: """

LEAN_PLANNER = """You remain the sole planner and actor. crowd_explore starts 1-3
independent read-only measurements in parallel; crowd_wait waits for needed facts.
Delegate only a specific unresolved identification or measurement that can remove
a later read round. Batch simple reads directly when their arguments are known.
Workers cannot call grasp_plan, align_plan or check_task, choose actions or design
grasp/recovery plans. Give the target, camera and missing fact, without assuming
the object's identity. Do not duplicate a pending query or dispatch filler tasks.
Actual tool results arrive automatically; worker prose is not delivered. Continue
independent work, or wait once if the missing fact blocks your next decision.
Use relevant results directly. Do not add confirmation turns for delegation.
If repeated actions fail to produce observable progress, reconsider identity,
contact and reachability using public evidence instead of repeating the same plan.
"""

INITIAL_READ = """Locate the manipulation target and any destination named in the
user's objective using vision_ground on the current public camera images. Batch
independent queries. Preserve the objective's object names; do not add unobserved
colors or materials. Return candidate measurements, not a choice of robot action.
If the target is ambiguous, preserve alternatives instead of asserting an identity.
"""

ASYNC_PLANNER = """You remain the sole planner and actor. Optional background reads
arrive before later requests as source-bound measurements. Use relevant facts
directly; they are not action proposals or proof of object identity. crowd_explore
can delegate one specific missing measurement while independent work remains.
Never wait, poll, add a review turn, or repeat a query merely for delegation.
If a necessary fact is missing, use your normal tools. Workers cannot move the robot.
"""

ASYNC_INITIAL = """Use one short batch to locate the objective's manipulation
target and destination in the current public images. For opening or pressing,
query the visible interaction part (handle/button/switch), not a whole furniture
piece. Preserve ambiguous candidates; do not invent colors, identity or actions.
Prefer the scene camera; use a wrist query only if the target is visibly present.
"""

OBSERVATION_READ = """Inspect the current observation and recent public tool results.
Obtain at most one missing identification or geometric measurement that can remove
a later read round. Use one short batch on this observation only. Prefer the
interaction region already identified by the planner; preserve ambiguity.
Do not re-query facts already available or infer success, attachment or actions.
Robot pose, gripper state and execution feedback are already supplied; do not
restate them. If no useful supported measurement is missing, stop without tools.
"""


AUTO_WORKER_ROLE = """For this request you are a read-only evidence worker, not the
actor described by the robot policy and conversation history. Historical assistant
messages, plans and tool calls belong to the actor; do not continue its action
sequence. Only the tools advertised in this request are available to you. Never
invent a tool name or arguments outside its schema. Do not move the robot, plan a
grasp, close the episode or report success. If the next needed operation is outside
your available read tools, abstain with no tool calls. The final assignment further
restricts your evidence query; it does not grant additional capabilities.
"""


AUTO_EXPLORER = """You are a read-only worker sharing the actor's current public input.
Make exactly one model reply. You will NOT see results of tools requested in this
reply. Batch only independent queries whose arguments are already known. Use
only vision_ground; no segmentation, geometry or calculation tools are available.
Use real camera names. Preserve ambiguity and object names; never invent precise
3D coordinates, identity, colors or materials. Existing/pending identical queries
need no repetition. Abstain without tools when no useful question remains.
Never choose robot actions, predict a future observation or judge task success.
Only actual tool measurements are delivered; keep prose minimal. Assignment: """


AUTO_BRIEF = """Write at most two short sentences about one unresolved, useful
detail in the INPUT observation or existing evidence. Name the camera or prior
evidence and its uncertainty in the FIRST sentence. This is an interpretation,
not a new measurement. If requesting tools, say results are pending; you have not
seen them. Never claim that a new query confirmed anything. Do not narrate robot
pose, gripper state, past actions, plans, commands or success. Do not repeat an
available measurement. If there is no new input-grounded uncertainty, omit prose.
Useful prose is allowed with or without calls; never output private reasoning.
"""


DELIVERY_CHOICE = """Decide independently whether you have new evidence the actor can use for
its next decision on THIS observation. Silence is a normal outcome. If your role
adds nothing, return exactly {"deliver":null} with no calls or explanation.
If a missing measurement is worth checking, make the native read-only calls
with no prose. You will then see their actual results and choose what to share.
With no calls, you may instead return {"deliver":"one short observation"} only
for a new, decision-relevant interpretation. Name its visible source and
uncertainty. Do not send pending work, repeats, plans or your reasoning."""

DELIVERY_REVIEW = """Review your eligible read results for the original assignment. Select only
results that add evidence the actor needs for its next decision. An informative
negative can help. Omit redundant or inconclusive findings. No prose or tool calls."""


DELIVERY_FOLLOWUP = """Review your first-round reads for the original assignment. Select any
useful results or abstain. Only if the assignment still has a specific evidence gap,
you may instead request one dependent read using the available tools. Use the known
coordinates. Avoid remeasuring a localized center or projecting into the same camera.
You will see the new results before choosing from both rounds. Omit prose."""


def _delivery_menu(values, field):
    if not values:
        return 'No eligible results. To finish this assignment, return {"deliver":null}.'
    entries = [{"delivery_id": i, field: value} for i, value in enumerate(values, start=1)]
    return ('Eligible read results: ' + json.dumps(entries, ensure_ascii=False) +
            '\nTo finish, return exactly {"deliver":null} if none help. Otherwise return a JSON '
            'object with "deliver" set to an array of the distinct integer delivery_id values '
            'of the results you chose. Use only IDs in this list.')


def _worker_brief(content, limit, *, complete=False):
    if isinstance(content, list):
        content = " ".join(b.get("text", "") for b in content if isinstance(b, dict)
                           and b.get("type") == "text")
    if not isinstance(content, str):
        return ""
    text = " ".join(content.split())
    if complete:
        # Do not remove a later uncertainty qualifier or deliver a pseudo-tool payload as prose.
        return text if len(text) <= limit and not text.startswith(("{", "```")) else ""
    sentences = re.split(r"(?<=[。！？])|(?<=[.!?])\s+", text)
    # Keep complete sentences so truncation cannot remove their uncertainty qualifier.
    selected = []
    for sentence in (s.strip() for s in sentences[:3] if s.strip()):
        if len(" ".join([*selected, sentence])) > limit:
            break
        selected.append(sentence)
    return " ".join(selected)


def _tool_summary(message):
    value = json.loads(message["content"])
    result = value["result"]
    if message.get("name") in {"vision_ground", "vision_segment"} and "candidates" in result:
        candidates = result["candidates"]
        # Derived counts are from this returned excerpt, not extra measurements or semantic votes.
        value["fact_summary"] = dict(returned_candidates=len(candidates), localized_candidates=sum(
            c.get("localization", {}).get("center_xyz_m") is not None for c in candidates))
    return {**message, "content": json.dumps(value, ensure_ascii=False, separators=(",", ":"))}


def _auto_instruction(task, tools, rounds=1):
    instruction = AUTO_EXPLORER
    if rounds == 2:
        instruction = instruction.replace(
            "Make exactly one model reply. You will NOT see results of tools requested in this\nreply.",
            "Use at most two replies within the same observation and total deadline. "
            "Your first tool results are published immediately; a second reply may inspect them. "
            "Stop without calls when no useful question remains. In each reply you have NOT yet "
            "seen that reply's new tool results.")
    if set(tools or []) != {"vision_ground"}:
        instruction = instruction.replace(
            "only vision_ground; no segmentation, geometry or calculation tools are available.",
            "only these available tools: " + ", ".join(tools or ["vision_ground"]) + ". "
            "Use vision_segment only for a visible region with known original-image pixels and camera. "
            "geometry_query must select EXACTLY ONE of points, region or world_points_m, using current "
            "public pixels/coordinates. Omit the other two fields entirely; never fill them with empty "
            "or null placeholders. compute requires a nonempty expressions assignment block and complete "
            "explicit bindings from existing evidence, never another worker's variables or new results. "
            "Provide bindings as name/value entries; an optional from names their existing evidence. "
            "Use prebound np, Rotation, math and geom directly; no imports or definitions. "
            "Do not ground an already localized object again, or repeat a pending query with different wording.")
    return instruction + task


def _focused_tasks(count, *, initial):
    cue = ("At episode start, use the task's own names and the current view." if initial else
           "Use the current view and recent public reads. Recheck a known fact only if there is "
           "evidence that it changed or is still ambiguous.")
    target = "Where is the object being manipulated, or the specific visible part the task calls for?"
    reference = ("Where is the named destination or the single landmark needed to distinguish the "
                 "target? Take this question only when the task calls for one.")
    geometry = ("What relative offset, vertical clearance, or axis direction is missing for the task "
                "objects? Use identifiable image points or measured inputs. Include width only to "
                "resolve a specific fit or clearance question.")
    questions = {
        1: [f"{target} {reference} {geometry}"],
        2: [f"{target} {reference}", geometry],
        3: [target, reference, geometry],
    }[count]
    return [f"{cue} {question} Choose at most one missing fact. If the answer is already available "
            "or the subject or inputs would be guesses, abstain. Select evidence only for that fact."
            for question in questions]


def needs_relocalization(effect):
    return bool(effect.get("failure_code") or effect.get("status") in {"not_reached", "planner_failed", "plan_rejected"})


def _bounded_region_tasks(turn):
    target = ("Locate the named object or visible interaction part on one current scene camera. "
              "For an articulated object, prefer the specified handle, button or edge. "
              "Use one vision_ground call with max_candidates=2, or abstain if indistinguishable.")
    if turn.step == 0:
        return [target, "Locate one separately named destination, support or disambiguating landmark. "
                        "Use one vision_ground call with max_candidates=2. Abstain if none is required."]
    content = turn.observation.get("content", [])
    texts = [content] if isinstance(content, str) else [b["text"] for b in content if b.get("type") == "text"]
    for text in texts:
        effect = (SpecRoboticAction._json_text(text) or {}).get("last_action_effect") or {}
        if needs_relocalization(effect):
            return ["The last movement fell short. Locate the currently visible interaction feature or "
                    "displaced object if its location is uncertain. Use one vision_ground call with "
                    "max_candidates=2. Abstain if only the same known object center would be returned."]
    return []


ROUTINE_TOOLS = ("vision_ground", "vision_segment", "geometry_query", "compute")
SCENE_READS = {"vision_ground", "vision_segment", "geometry_query", "mark_point"}
ROUTINE_TASK = ("Measure one currently unresolved fact independently of the Actor's first read. "
    "Use one native read, or abstain. Locate a separately named item, segment an evidenced pixel, "
    "measure known points on a named camera, or compute a scalar distance/height from explicit "
    "measurements and a defined formula. Keep ambiguity. Supply no action, pose, grasp or completion decision.")


def _routine_trigger(messages):
    # This slice begins at the first Actor request and ends before its second reply.
    try:
        first = next((m for m in messages if m.get("role") == "assistant"), {})
        calls = first.get("tool_calls") or []
        results = {m["tool_call_id"]: json.loads(m["content"]) for m in messages if m.get("role") == "tool"}
        names = [c["function"]["name"] for c in calls]
        successful = [(name, results[c["id"]]) for name, c in zip(names, calls)
                      if isinstance(results.get(c["id"]), dict) and results[c["id"]].get("ok") is not False
                      and results[c["id"]].get("success") is not False and "error" not in results[c["id"]]]
    except (KeyError, TypeError, ValueError):
        return None
    if names == ["check_task"] and successful and successful[0][1].get("task_success") is False:
        return "task_incomplete"
    if (set(names) <= SCENE_READS | {"compute", "observe", "grasp_plan", "align_plan"}
            and any(name in SCENE_READS for name, _ in successful)):
        return "scene_read"
    return None



def _completed_preparation_reads(messages):
    """Identify a fully answered public compute/grasp batch, with usable native output."""
    assistant = next((m for m in messages if m.get("role") == "assistant"), {})
    calls = assistant.get("tool_calls") or []
    expected = {"compute": "outputs", "grasp_plan": "candidates"}
    try:
        results = {m["tool_call_id"]: (m.get("name"), json.loads(m["content"]))
                   for m in messages if m.get("role") == "tool"}
        if not calls or set(results) != {c["id"] for c in calls}:
            return []
        names = []
        for call in calls:
            name = call["function"]["name"]
            tool_name, value = results[call["id"]]
            if (name not in expected or tool_name != name or not isinstance(value, dict)
                    or value.get("ok") is False or value.get("success") is False or "error" in value
                    or not isinstance(value.get(expected[name]), list) or not value[expected[name]]):
                return []
            names.append(name)
        return names
    except (TypeError, ValueError, KeyError):
        return []


def _routine_measurement(message):
    if message.get("name") != "compute":
        return message
    value = json.loads(message["content"])
    outputs = value["result"].get("outputs")
    if not isinstance(outputs, list) or not outputs or not all(
            isinstance(o, dict) and o.get("kind") == "scalar"
            and type(o.get("value")) in (int, float) and math.isfinite(o["value"]) for o in outputs):
        return None
    value["result"] = {"outputs": outputs}
    return {**message, "content": json.dumps(value, ensure_ascii=False, separators=(",", ":"))}


def _auto_tasks(count, specialized, tools=None):
    if count == 1 and specialized:
        return ["You are the only read-only evidence worker for this observation. Choose one unresolved "
            "evidence gap most relevant to the current decision: target or interaction part, destination "
            "or reference, or spatial relation. Prefer existing evidence; avoid known or pending queries. "
            "Request only independent queries with complete inputs, never depending on new results from "
            "this reply. You need not cover every aspect; abstain if no useful gap remains. Do not decide "
            "actions, predict post-action state, or judge task success."]
    geometry = ("Check spatial relations against the input images, existing evidence and grounded "
        "positions. If a missing named reference prevents this check, ground that reference; "
        "otherwise abstain. Visual relations are not precise 3D measurements.")
    if set(tools or []) & {"geometry_query", "compute"}:
        geometry = ("Check one unresolved spatial relation or numeric inconsistency in existing measured "
            "evidence; semantic workers cover object lookup. Prefer geometry_query when an existing public "
            "pixel/region needs depth, or compute for a relation between already measured coordinates. "
            "Match exactly one geometry input form and include compute expressions, not bindings alone. "
            "Do not measure a supplied coordinate again merely to restate it. Never infer precise 3D "
            "coordinates from appearance or depend on this reply's unfinished queries. Abstain if no "
            "useful missing relation has complete inputs.")
    semantic = "Locate the target and interaction part, preserving identity ambiguity."
    destination = "Locate the destination and relevant surrounding references, avoiding target queries."
    tasks = ([semantic + " Also locate the destination and relevant references.", geometry]
             if count == 2 else [semantic, destination, geometry])
    return tasks[:count] if specialized else [OBSERVATION_READ] * count


def _brief_result(message, *, scores=True, position_only=False, min_grounding_score=0, region_bounds=False, rich_region_bounds=False):
    value = json.loads(message["content"])
    result = value["result"]
    if result.get("ok") is False or "error" in result:
        return None
    if message.get("name") in {"vision_ground", "vision_segment"}:
        candidates = result.get("candidates", [])
        if min_grounding_score and message.get("name") == "vision_ground":
            # A weak score vetoes a hint; a strong score does not establish identity.
            candidates = [c for c in candidates if type(c.get("backend_score")) in (int, float)
                          and math.isfinite(c["backend_score"]) and c["backend_score"] >= min_grounding_score]
            if not candidates:
                return None
        # Excerpt measured fields verbatim; omit rendered images and suggested poses.
        fields = {"status", "scope", "frame", "method", "center_xyz_m", "extent_xyz_m",
                  "principal_axis_world", "smallest_extent_axis_world", "principal_extents_m", "depth_valid_fraction",
                  "primary_component_fraction", "support_height_basis", "support_z_m"}
        if region_bounds:
            # Keep the visible surface interval bound to its candidate; a box is not a contact point.
            bounds = ("aabb_min_xyz_m", "aabb_max_xyz_m")
            if not 1 <= len(candidates) <= 3 or not all(
                    all(_vector3((c.get("localization") or {}).get(k)) is not None for k in bounds)
                    for c in candidates):
                return None
            fields = (fields - {"method", "scope"} | set(bounds) if rich_region_bounds else
                      {"frame", "center_xyz_m", "status", "depth_valid_fraction", *bounds})
        if position_only:
            fields &= {"status", "scope", "frame", "method", "center_xyz_m", "depth_valid_fraction"}
        value["result"] = {**{k: result[k] for k in ("camera", "observation_id", "text", "status") if k in result},
            "candidates": [{**{k: c[k] for k in ("target_ref", "bbox_xyxy", "rank", "backend_score")
                               if k in c and (scores or k != "backend_score")
                               and (not position_only or k not in {"rank", "backend_score"})},
                "localization": {k: v for k, v in c.get("localization", {}).items() if k in fields}}
                for c in candidates], "excerpt": True,
            "scope": ("visible mask bounds & principal axes; identity and contact unverified"
                      if region_bounds and rich_region_bounds and not position_only else
                      "world bounds of the visible mask surface; feature identity, hidden extent and contact unverified"
                      if region_bounds else "visible-mask centers only; semantic identity, contact geometry and reachability unverified"
                      if position_only else "visible candidates only; semantic identity and reachability unverified")}
    return {**message, "content": json.dumps(value, ensure_ascii=False, separators=(",", ":"))}

MEASUREMENT = """Use the ORIGINAL width and height of the numbered camera image for
pixel coordinates, not a guessed 512/1000-pixel or normalized grid. Keep reasoning
brief: choose one supported query or abstain; do not repeatedly revise the same
pixel guess. Batch independent points in one call. Never add unobserved attributes.
"""


WORKER_CONTEXT = """Gather public evidence for the user's objective and your assigned role.
Use only the advertised read-only tools and their real results. Do not access
hidden state, task source, credentials, expert code or success predicates.
Never choose or execute actions, plan grasps/recovery, or judge task completion.
The current observation and its observation_id define this query's snapshot.
Keep the supplied static facts and apply their stated update/absence rules.
Use exact camera names, original-image pixels, supplied units and coordinate
frames. Do not mix image, camera and world coordinates or invent measurements.
Older measurements are historical: state-dependent facts may have changed.
Tool validity, depth/support limitations and identity ambiguity remain binding;
a visible candidate center is not proof of identity, contact or reachability.
Respect tool preconditions and complete parameter schemas. Existing or pending
queries need no repetition. Distinguish actual measurements from interpretation
and report uncertainty; abstain if no useful query has supported inputs.
"""


def _bounded_context(source, observation, budget, worker_instruction=None, history_tokens=0):
    """Keep current evidence and complete recent tool exchanges within a soft cap."""
    messages = local_messages(source["messages"])
    fixed, groups, exchange = messages[:3], [], None
    for message in messages[3:]:
        content = message.get("content")
        if observation.get("_source_event_ids") and message.get("_source_event_ids") == observation["_source_event_ids"]:
            continue
        texts = [content] if isinstance(content, str) else [
            b.get("text", "") for b in content or [] if isinstance(b, dict)]
        if message["role"] == "user" and any(
                "round_static_facts" in (SpecRoboticAction._json_text(text) or {}) for text in texts):
            fixed.append(message)
            continue
        if message["role"] == "assistant" and message.get("tool_calls"):
            exchange = [message]
            groups.append(exchange)
        elif message["role"] == "tool" and exchange is not None:
            exchange.append(message)
        elif message["role"] == "user" and any(text.startswith(
                ("Explorer assignment:", "READ-ONLY tool feedback:", "Background read;", "Background interpretation;", "Background query status")) for text in texts):
            groups.append([message])
    if worker_instruction is not None:
        fixed = [worker_instruction, *fixed[2:]]
        names = {t["function"]["name"] for t in source["tools"]}
        actor_groups = [g for g in groups if g[0].get("tool_calls") and all(
            c["function"]["name"] not in names for c in g[0]["tool_calls"])]
        # Retain measured read exchanges and the latest actor-only state change.
        groups = [g for g in groups if g not in actor_groups or g is actor_groups[-1]]
        groups = [[{**m, "content": ""} if m["role"] == "assistant" else m for m in g]
                  for g in groups]
    fixed.append(observation)
    # Audit metadata is not sent to the worker and must not evict its evidence.
    size = _pressure_estimated_tokens(dict(messages=fixed, tools=source["tools"]))
    if worker_instruction is not None and history_tokens:
        # Fixed task/static facts/current observation never consume the history allowance.
        budget = min(budget, size + history_tokens)
    recent = []
    for group in reversed(groups):
        calls = {c["id"] for c in group[0].get("tool_calls", [])}
        if calls != {m.get("tool_call_id") for m in group[1:] if m["role"] == "tool"}:
            continue
        cost = _pressure_estimated_tokens(group)
        if size + cost > budget:
            continue  # An oversized image must not evict smaller measured facts.
        recent[:0] = group
        size += cost
    return {**source, "messages": [*fixed[:-1], *recent, fixed[-1]]}

TASKS = {"type": "array", "minItems": 2, "maxItems": 3,
         "items": {"type": "string", "minLength": 1, "maxLength": 1500}}
TOOLS = [{"type": "function", "function": {
    "name": name, "description": description,
    "parameters": {"type": "object", "properties": properties,
                   "required": list(properties), "additionalProperties": False}}}
    for name, description, properties in (
        ("crowd_explore", "Start 2-3 parallel secondary read-only explorations and return immediately.", {"tasks": TASKS}),
        ("crowd_wait", "Wait for new exploration results when planning depends on them.", {}))]




class _ReadOnlyGateway:
    def __init__(self, gateway, names, fixed_arguments=None):
        self.gateway, self.names = gateway, names
        self.fixed_arguments = fixed_arguments or {}

    def __getattr__(self, name):
        return getattr(self.gateway, name)

    def classify_effect(self, name, arguments):
        if name not in self.names or self.gateway.classify_effect(name, arguments) != "read_only":
            raise ToolError("Explorers may only gather information", code="read_only_worker")
        fixed = self.fixed_arguments.get(name, {})
        if name == "compute" and fixed:
            # Ignore formatting only; the original block still passes the compute kernel.
            try:
                actual = ast.dump(ast.parse(normalize_block(arguments.get("expressions"))[0]))
                expected = ast.dump(ast.parse(normalize_block(fixed.get("expressions"))[0]))
                if actual == expected:
                    arguments = {**arguments, "expressions": fixed["expressions"]}
            except (SyntaxError, TypeError, ValueError):
                pass
        if any(arguments.get(k) != v for k, v in fixed.items()):
            raise ToolError("Use the assigned read-only inputs", code="read_only_worker")
        return "read_only"

    def execute(self, name, arguments, **kwargs):
        self.classify_effect(name, arguments)
        return self.gateway.execute(name, arguments, **kwargs)


class _CrowdGateway:
    def __init__(self, gateway, crowd):
        self.gateway, self.crowd = gateway, crowd

    def __getattr__(self, name):
        return getattr(self.gateway, name)

    def classify_effect(self, name, arguments):
        if name in {"crowd_explore", "crowd_wait"}:
            return "read_only"
        return self.gateway.classify_effect(name, arguments)

    def execute(self, name, arguments, **kwargs):
        if name in {"crowd_explore", "crowd_wait"}:
            return self.crowd._dispatch(name, arguments)
        if name in {"vision_ground", "vision_segment"} and self.crowd.config.get("robotwin_initial_dedup"):
            value = self.crowd._initial_completed_read(self.gateway, name, arguments)
            if value is not None:
                return value
        if name == "grasp_plan" and (self.crowd.scene_grasp is not None or self.crowd.grasp_slots):
            result = self.crowd._consume_grasp(self.gateway, arguments)
            if result is not None:
                return result
        return self.gateway.execute(name, arguments, **kwargs)


def wait_for_actor(job, pump, pending):
    from concurrent.futures import FIRST_COMPLETED, wait

    actor = job["future"]
    while not actor.done():
        pump()
        if not actor.done():
            wait([actor, *pending()], timeout=0.1, return_when=FIRST_COMPLETED)


class CrowdExplore(SpecRoboticAction):
    def __init__(self, config):
        super().__init__(config)
        self.workers = []
        self.deliveries = []
        self.limit_sequence = 0
        self.initial_read_started = False
        self.read_steps = set()
        self.delivered_reads = set()
        self.active_actor = None
        self.auto_calls = set()
        self.auto_observations = set()
        self.shared_reads = {}
        self.delivered_briefs = set()
        self.routine_first = None
        self.routine_second = None
        self.scene_grasp = None
        self.grasp_attempted = set()
        self.grasp_slots = {}
        self.initial_facts = set()
        self.initial_identities = {}
        self.localized_observation = None
        self.grasp_refresh_hint = None
        self.recovery_read = None
        self.retiring_grasps = []

    @staticmethod
    def _observation_id(session, step):
        runtime = session.gateway.runtime
        while hasattr(runtime, "base"):
            runtime = runtime.base
        return runtime._select_observation(step)[3]["observation_id"]

    def _worker_options(self, thinking):
        options = {**(self.config["request_options"] or {})}
        if thinking:
            options.update(self.config["thinking_request_options"] or {})
        return {**options, "chat_template_kwargs": {
            **options.get("chat_template_kwargs", {}), "enable_thinking": thinking}}

    def _planner_tools(self):
        if not self.config["efficient_reads"]:
            return TOOLS
        tools = copy.deepcopy(TOOLS)
        tools[0]["function"]["parameters"]["properties"]["tasks"]["minItems"] = 1
        tools[0]["function"]["description"] = "Start 1-3 independent read-only measurements and return immediately."
        return tools[:1] if self.config["async_reads"] else tools

    def _prepare(self, session, turn, projected, role, instruction, call_id=None, **options):
        review = role == "crowd_explorer" and projected.get("delivery_review", False)
        projected = {**projected, "tools": list(projected["tools"])}
        if role == "actor":
            if not turn.terminal_lifecycle and not self.config["transparent_reads"]:
                projected["tools"] += self._planner_tools()
                instruction = (ASYNC_PLANNER if self.config["async_reads"] else
                               LEAN_PLANNER if self.config["efficient_reads"] else PLANNER) + instruction
                if self.config["observation_reads"]:
                    instruction += ("\nGround the user's object names or visible interaction parts before "
                        "adding color/material assumptions. Use one decisive measurement batch; once it "
                        "resolves a question, use that result for the next decision.\n")
        else:
            if call_id is None:
                call_id = f"model-call-{session.call_sequence:06d}"
                session.call_sequence += 1
            session = copy.copy(session)
            session.model = self.config["model"]
            session.context_window_tokens = self.config["context_window_tokens"]
            session.provider = worker_provider(session.provider)
            session.provider.request_options = self.config["request_options"]
            if role == "crowd_explorer":
                # Explorer reasoning is independent of the short local matcher.
                thinking = self.config["explorer_thinking"] and not review and not projected.get("_auto_concise_followup")
                session.provider.request_options = self._worker_options(thinking)
                if projected.get("_routine_single"):
                    session.provider.request_options = {**session.provider.request_options, "parallel_tool_calls": False}
                if self.config["efficient_reads"] and not review and not (
                        self.config["auto_read_trigger"] in {"actor_call", "observation_once"}
                        and self.config["auto_worker_tools"] == ["vision_ground"]):
                    instruction += "\n" + MEASUREMENT
            session.provider.reasoning_field = self.config["reasoning_field"]
            projected["messages"] = local_messages(projected["messages"])
            options.update(max_tokens=self.config["prediction_tokens"],
                           reasoning_effort=self.config["prediction_effort"])
        if review:
            options.update(tool_choice="none", max_tokens=min(128, self.config["prediction_tokens"]))
        return super()._prepare(session, turn, projected, role, instruction, call_id, **options)

    def _launch(self, session, turn, worker, *, projected=None):
        if projected is None:
            projected = worker["projected"]
        tokens = self.config["prediction_tokens"]
        if projected.get("delivery_review"):
            tokens = min(128, tokens)
        if (session.interrupted or session.call_sequence >= self.limit_sequence
                or worker["rounds"] >= worker.get("round_limit", self.config["worker_rounds"])
                or time.monotonic() >= worker["deadline"]
                or _pressure_estimated_tokens(dict(messages=local_messages(projected["messages"]),
                    tools=projected["tools"])) + tokens + 2048
                    >= self.config["context_window_tokens"]):
            worker["done"] = True
            if "worker_index" in worker and not worker["rounds"]:
                self._event(session, turn, "auto_worker_skipped", actor_call_id=worker["actor_call_id"],
                    worker_index=worker["worker_index"], reason=("call_budget" if
                    session.call_sequence >= self.limit_sequence else "lifecycle_deadline_or_context"))
            return
        worker["rounds"] += 1
        local_turn = copy.copy(turn)
        local_turn.request_deadline = worker["deadline"]
        if (worker.get("automatic") and worker["rounds"] == 2
                and self.config["auto_worker_concise_followup"]):
            projected = {**projected, "_auto_concise_followup": True}
        worker["job"] = self._start(session, local_turn, projected,
                                    worker.get("role", "crowd_explorer"),
                                    worker.get("instruction", EXPLORER + worker["task"]))
        if "worker_index" in worker:
            self._event(session, turn, "auto_worker_started", actor_call_id=worker["actor_call_id"],
                worker_index=worker["worker_index"], focus=worker["task"],
                worker_call_id=worker["job"]["prepared"][3], observation_id=worker["observation_id"],
                round_limit=worker["round_limit"], worker_round=worker["rounds"],
                **({"phase": "review"} if projected.get("delivery_review") else {}))


    def _pump(self, session, turn):
        for worker in self.workers:
            if self.config["async_reads"] and self.active_actor and self.active_actor["future"].done():
                return
            if worker["done"] or worker.get("await_observation"):
                continue
            expired = time.monotonic() >= worker["deadline"]
            if self.config["async_reads"] and (expired or
                    (worker.get("role") != "action_branch" and (worker["before_step"] != turn.step
                     or (worker.get("observation_id") is not None and worker["observation_id"] !=
                         self._observation_id(session, turn.step))))):
                worker["done"] = True
                job = worker.pop("job", None)
                if job is not None:
                    self._cancel(job, force=True)
                worker.pop("pending_tools", None)
                worker.pop("prefetch", None)
                worker["evidence"].clear()
                self._event(session, turn, "crowd_read_expired", source_step=worker["before_step"],
                    actor_call_id=worker.get("actor_call_id"), worker_index=worker.get("worker_index"),
                    worker_round=worker["rounds"], observation_id=worker.get("observation_id"),
                    reason="deadline" if expired else "observation_changed")
                self._read_status(session, turn, worker, "expired")
                continue
            pending = worker.get("pending_tools")
            if pending is not None:
                view, reply = pending
            else:
                job = worker.get("job")
                if job is None or not job["future"].done():
                    continue
                reply = self._take(session, job)
                worker.pop("job")
                view = job["prepared"][0]
                view.gateway = _ReadOnlyGateway(session.gateway, worker["names"], worker.get("fixed_arguments"))
            selective = worker.get("automatic") and self.config.get("auto_worker_select_delivery")
            if selective and (reply is None or reply.output_rejection or reply.finish_reason == "length"
                              or not reply.calls or worker.get("review_only")):
                self._decide_delivery(session, turn, worker, reply)
                continue
            if reply is None or reply.output_rejection or reply.finish_reason == "length":
                worker["done"] = True
                self._publish(turn, worker)
                self._read_status(session, turn, worker, "finished_no_new_measurement")
                continue
            if (worker.get("check_single") or worker.get("numeric_points")) and pending is None and reply.calls:
                selected, admission = admit_one(reply, worker["projected"]["tools"], turn.step)
                if selected is not None and worker.get("numeric_points"):
                    call = selected.calls[0]
                    _, args = _arguments(call)
                    scalar = bound_scalar(args, worker["numeric_points"])
                    if scalar is None:
                        selected = None
                        admission.update(selected=None, rejected=["ungrounded_or_unsupported_scalar"])
                    else:
                        call["function"]["arguments"] = json.dumps(scalar)
                        admission.update(output=scalar["outputs"][0], endpoints=[v["from"] for v in scalar["bindings"]])
                self._event(session, turn, "routine_worker_admission", worker_call_id=reply.model_call_id,
                    observation_id=worker["observation_id"], **admission)
                if selected is None:
                    worker["done"] = True
                    continue
                reply = selected
            if worker.get("automatic") and self.config["auto_worker_roles"] == "bounded_regions" and len(reply.calls) > 1:
                self._event(session, turn, "auto_read_batch_rejected", worker_call_id=reply.model_call_id,
                    observation_id=worker["observation_id"], proposed=len(reply.calls), limit=1)
                worker["done"] = True
                continue
            if (worker.get("automatic") and self.config["auto_worker_brief"]
                    and not selective and worker.get("brief_processed_round") != worker["rounds"]):
                worker["brief_processed_round"] = worker["rounds"]
                admitted = all(c.get("function", {}).get("name") in worker["names"] for c in reply.calls)
                concise = self.config["auto_worker_concise_followup"] and worker["rounds"] == 2
                text = (_worker_brief(reply.assistant.get("content"), self.config["auto_worker_brief_chars"],
                                      complete=concise)
                        if admitted else "")
                if not text:
                    # Actor-like responses cannot publish prose, but their independent valid reads still run.
                    self._event(session, turn, "auto_brief_discarded", actor_call_id=worker.get("actor_call_id"),
                        worker_index=worker.get("worker_index"), worker_call_id=reply.model_call_id,
                        observation_id=worker.get("observation_id"),
                        reason=("empty_or_not_short_plain_interpretation" if concise else
                                "empty_or_no_complete_sentence_within_limit") if admitted else "unsupported_tool_response")
                if text:
                    worker["evidence"].append({"role": "user", "_auto_brief": True,
                        "content": json.dumps(dict(interpretation=text, source_model_call_id=reply.model_call_id,
                            basis=("input observation and prior evidence only; new tool results unseen"
                                   if worker["rounds"] == 1 else
                                   "first-round tool results on the frozen observation; second-round tool results unseen"),
                            **(dict(based_on_tool_call_ids=worker.get("previous_tool_call_ids", []))
                               if worker["rounds"] > 1 else {})), ensure_ascii=False),
                        "_source_event_ids": reply.assistant["_source_event_ids"]})
                    self._event(session, turn, "auto_brief_prepared", actor_call_id=worker.get("actor_call_id"),
                        worker_index=worker.get("worker_index"), worker_call_id=reply.model_call_id,
                        observation_id=worker.get("observation_id"), chars=len(text), has_calls=bool(reply.calls))
                    self._publish(turn, worker)
            if reply.calls:
                if not self._worker_tools(view, turn, reply, worker):
                    worker["pending_tools"] = view, reply
                    if worker["done"]:
                        self._read_status(session, turn, worker, "read_failed")
                    continue
                worker.pop("pending_tools", None)
                evidence = [m for m in view.messages if m["role"] != "assistant"]
                # Measurements and calculations need their query inputs, not the worker's CoT.
                evidence = [{**m, "content": json.dumps({
                    "query": next(c.get("function") for c in reply.calls if c["id"] == m["tool_call_id"]),
                    "result": json.loads(m["content"])}, ensure_ascii=False)}
                    if m["role"] == "tool" else m for m in evidence]
                two_rounds = worker.get("automatic") and self.config["auto_worker_rounds"] == 2
                terminal_reads = {"compute", "mark_point"}
                if not two_rounds or self.config["auto_worker_selective_followup"]:
                    terminal_reads.add("geometry_query")
                terminal = self.config["efficient_reads"] and all(m["role"] != "tool" or
                    (m.get("name") in terminal_reads and json.loads(m["content"])["result"].get("ok") is not False)
                    for m in evidence)
                if (terminal and two_rounds and worker["rounds"] == 1 and self.config["auto_worker_selective_followup"]
                        and any(m.get("name") == "geometry_query" for m in evidence)):
                    self._event(session, turn, "auto_followup_skipped", actor_call_id=worker["actor_call_id"],
                        worker_index=worker["worker_index"], observation_id=worker["observation_id"],
                        worker_round=worker["rounds"], reason="completed_geometry_read_policy")
                if selective:
                    self._review_delivery(session, turn, worker, evidence, view.messages,
                                          followup=two_rounds and worker["rounds"] == 1 and not terminal)
                    continue
                worker["evidence"].extend(evidence)
                worker["projected"]["messages"].extend(view.messages)
                if two_rounds:
                    # Publish this round before starting another; a final tool batch must survive its round limit.
                    self._publish(turn, worker)
                    worker["previous_tool_call_ids"] = [m["tool_call_id"] for m in view.messages if m["role"] == "tool"]
                    if worker["rounds"] == 1:
                        worker["instruction"] = ("Second and final reply on the same frozen observation. "
                            "Inspect your actual first-round results above. Briefly explain or correct only "
                            "new useful findings and remaining uncertainty, citing their tool call IDs. "
                            "Do not repeat the first results. You may request one necessary dependent "
                            "read with supported inputs, or stop if the question is answered. Any new "
                            "tools are still pending: your prose cannot summarize their unseen results. "
                            f"Keep prose within {self.config['auto_worker_brief_chars']} characters.")
                        if self.config["auto_worker_concise_followup"]:
                            worker["instruction"] = ("Second and final READ-ONLY reply on the same frozen observation. "
                                "Answer the original evidence gap using your actual first-round results. "
                                "If useful, give at most two short natural-language sentences; put the source "
                                "camera/tool AND its uncertainty in the FIRST sentence. Omit already-known facts. "
                                "Never choose actions, judge grasp/task success, or treat detector scores as identity proof. "
                                "Do not emit JSON, code or pretend tool calls as prose. You may request one needed "
                                "dependent read with supported inputs, or stop. New tools are pending; do not "
                                "summarize their unseen results. "
                                f"The complete prose must fit {self.config['auto_worker_brief_chars']} characters.")
                        if self.config["auto_worker_selective_followup"]:
                            worker["instruction"] += (" Your original evidence assignment remains: " + worker["task"] +
                                " First check whether your real results already answer it; if so, stop without "
                                "calls or prose. Otherwise address one specific remaining gap. Reuse returned "
                                "coordinates: do not reproject them into the same camera or remeasure a localized "
                                "candidate center merely to verify it. A projection, detector score or principal "
                                "axis does not confirm semantic identity or contact. A needed different view or "
                                "interaction-part measurement is allowed. Prose must add a result-grounded "
                                "correction or uncertainty, not a plan or restatement.")
                if terminal:
                    worker["done"] = True
                else:
                    self._launch(session, turn, worker)
            else:
                if not self.config["efficient_reads"]:
                    worker["evidence"].append({
                        "role": "user", "content": "Worker summary (interpretation): " +
                        str(reply.assistant.get("content") or "")[:2000],
                        "_source_event_ids": reply.assistant["_source_event_ids"]})
                worker["done"] = True
            self._publish(turn, worker)
            if worker["done"]:
                self._read_status(session, turn, worker,
                                  "completed" if worker.get("published") else "no_verified_measurement")

    def _review_delivery(self, session, turn, worker, evidence, exchange, *, followup):
        choices = worker.setdefault("choices", [])
        for message in evidence:
            if message["role"] == "tool" and self._measurement(message) is not None:
                choices.append({**message, "_auto_round": worker["rounds"]})

        base = worker["projected"]
        if followup:
            # e3's second read sees its own actual first exchange, including unsuccessful reads.
            sources = [event for m in exchange if m["role"] == "tool" for event in m["_source_event_ids"]]
            prompt = _delivery_menu([m["tool_call_id"] for m in choices], "tool_call_id")
            projected = {**base, "messages": [*base["messages"], *exchange],
                         "manifest": {**base["manifest"], "followup_source_event_ids": sources}}
            worker["instruction"] = DELIVERY_FOLLOWUP + "\nAssignment: " + worker["task"]
        else:
            if not choices:
                self._delivery_decided(session, turn, worker, "no_eligible_results")
                return
            sources = [event for m in choices for event in m["_source_event_ids"]]
            results = [json.loads(self._measurement(m)["content"]) for m in choices]
            prompt = _delivery_menu(results, "result")
            projected = {**base, "messages": list(base["messages"]), "tools": [], "delivery_review": True,
                         "manifest": {**base["manifest"], "review_source_event_ids": sources}}
            worker.update(instruction=DELIVERY_REVIEW + "\nAssignment: " + worker["task"],
                          review_only=True, round_limit=worker["rounds"] + 1)
        projected["messages"].append({"role": "user", "content": prompt, "_source_event_ids": sources})
        self._launch(session, turn, worker, projected=projected)
        if worker["done"]:
            self._delivery_decided(session, turn, worker, "review_unavailable")

    def _decide_delivery(self, session, turn, worker, reply):
        body = None
        if reply and reply.finish_reason == "stop" and not reply.calls and not reply.output_rejection:
            try:
                body = json.loads(reply.assistant.get("content") or "")
            except (ValueError, TypeError):
                pass
        decision = "invalid_reply"
        if isinstance(body, dict) and set(body) == {"deliver"}:
            value = body["deliver"]
            if value is None:
                decision = "abstain"
            elif "choices" in worker:
                choices = worker["choices"]
                if (isinstance(value, list) and value and
                        all(type(i) is int and 1 <= i <= len(choices) for i in value) and len(set(value)) == len(value)):
                    worker["evidence"].extend(choices[i - 1] for i in value)
                    decision = "measurements"
            elif self.config["auto_worker_brief"] and isinstance(value, str):
                brief = _worker_brief(value, self.config["auto_worker_brief_chars"])
                if brief and brief == " ".join(value.split()):
                    worker["evidence"].append({"role": "user", "_auto_brief": True,
                        "content": json.dumps(dict(interpretation=brief, source_model_call_id=reply.model_call_id,
                            basis="input observation and prior evidence only; new tool results unseen"), ensure_ascii=False),
                        "_source_event_ids": reply.assistant["_source_event_ids"]})
                    decision = "interpretation"
        self._delivery_decided(session, turn, worker, decision, reply)

    def _delivery_decided(self, session, turn, worker, decision, reply=None):
        worker["done"] = True
        self._event(session, turn, "auto_worker_delivery_decision", observation_id=worker["observation_id"],
            worker_index=worker["worker_index"], worker_call_id=reply.model_call_id if reply else None,
            worker_round=worker["rounds"], decision=decision, selected=len(worker["evidence"]), available=len(worker.pop("choices", [])),
            selected_source_event_ids=[e for m in worker["evidence"] for e in m["_source_event_ids"]])
        self._publish(turn, worker)

    def _measurement(self, message, *, region_bounds=False):
        return _brief_result(message, scores=self.config["measurement_scores"],
            position_only=self.config["position_only_reads"], min_grounding_score=self.config["min_grounding_score"],
            region_bounds=region_bounds, rich_region_bounds=self.config.get("robotwin_rich_region_bounds", False))

    def _worker_tools(self, view, turn, reply, worker):
        if self.config["async_reads"]:
            return self._prefetch_tools(view, turn, reply, worker, perception=True)
        from .tool_loop import _run_tool_batch

        _run_tool_batch(view, turn, reply, worker["rounds"])
        return True

    def _prefetch_tools(self, view, turn, reply, worker, *, perception=False):
        from .readonly_prefetch import ReadOnlyPrefetch, SharedReadPrefetch
        from .tool_loop import _run_tool_batch

        pending = worker.get("prefetch")
        try:
            if pending is None:
                if worker.get("automatic") and self.config["auto_dedup_execution"]:
                    pending = SharedReadPrefetch(view.gateway, reply.calls, worker["before_step"],
                        self.shared_reads, perception=perception)
                    worker["prefetch"] = pending
                    self._event(view, turn, "auto_read_queries", actor_call_id=worker.get("actor_call_id"),
                        worker_index=worker.get("worker_index"), model_call_id=reply.model_call_id,
                        observation_id=worker.get("observation_id"), queries=pending.records)
                else:
                    worker["prefetch"] = ReadOnlyPrefetch(view.gateway, reply.calls,
                        worker["before_step"], perception=perception)
                self._event(view, turn, "action_lookahead_reads_started", model_call_id=reply.model_call_id)
                return False
            if not pending.future.done():
                return False
            view.gateway = pending.collect(view.gateway)
        except Exception as exc:
            worker["done"] = True
            worker.pop("prefetch", None)
            self._event(view, turn, "action_lookahead_reads_error", reason=str(exc))
            return False
        worker.pop("prefetch")
        self._event(view, turn, "action_lookahead_reads_completed", model_call_id=reply.model_call_id)
        _run_tool_batch(view, turn, reply, worker["rounds"])
        return True

    def _publish(self, turn, worker):
        evidence = worker["evidence"]
        if self.config["async_reads"]:
            bounded = worker.get("automatic") and self.config["auto_worker_roles"] == "bounded_regions"
            evidence = [value for m in evidence if (value := (m if m.get("_auto_brief") else
                self._measurement(m, region_bounds=bounded) if m["role"] == "tool" else None))]
            if worker.get("routine"):
                evidence = [value for m in evidence if (value := _routine_measurement(m))]
            if worker.get("automatic") and self.config["auto_tool_summary"]:
                evidence = [_tool_summary(m) if m["role"] == "tool" else m for m in evidence]
        if "worker_index" in worker:
            evidence = [{**m, "_auto_source": {k: worker[k] for k in
                ("actor_call_id", "worker_index", "observation_id")},
                **({"_auto_round": m.get("_auto_round", worker["rounds"])} if self.config["auto_worker_rounds"] == 2 else {})} for m in evidence]
        self.deliveries.extend((worker["task"], worker.get("before_step", turn.step), m) for m in evidence)
        worker["published"] = worker.get("published", False) or (
            any(m["role"] == "tool" for m in evidence) if worker.get("automatic")
            and self.config["auto_worker_brief"] else bool(evidence))
        worker["brief_published"] = worker.get("brief_published", False) or any(m.get("_auto_brief") for m in evidence)
        worker["evidence"].clear()

    def _read_status(self, session, turn, worker, status):
        if (not self.config["async_reads"] or worker.get("automatic") or worker.get("status_sent")
                or worker.get("role") == "action_branch"):
            return
        worker["status_sent"] = True
        event = self._event(session, turn, "crowd_read_status", status=status, task=worker["task"])
        self.deliveries.append((worker["task"], turn.step, {"role": "user", "_crowd_status": True,
            "content": json.dumps({"task": worker["task"][:120], "status": status,
                "further_results_pending": False}), "_source_event_ids": [event["event_id"]]}))

    def on_observation(self, session, turn):
        if (not self.config.get("auto_worker_observation_start") or turn.terminal_lifecycle or session.interrupted
                or turn.current_observation_id in self.auto_observations):
            return
        self.auto_observations.add(turn.current_observation_id)
        if self.recovery_read and self.recovery_read[0] != turn.current_observation_id:
            self.recovery_read = None
        for key, item in list(self.grasp_slots.items()):
            if key[0] != turn.current_observation_id:
                self.grasp_slots.pop(key)
                if not item.job.future.done():
                    self.retiring_grasps.append(item)
                self._event(session, turn, "routine_grasp_retired", observation_id=key[0],
                            arguments=item.args, consumed=item.served, finished=item.job.future.done())
        if turn.step > 0:
            self.initial_facts.clear()
            self.initial_identities.clear()
        if self.config.get("robotwin_grounded_grasp"):
            self.grasp_attempted = {key for key in self.grasp_attempted if key[0] == turn.current_observation_id}
        if self.scene_grasp is not None and self.scene_grasp.key[0] != turn.current_observation_id:
            self.scene_grasp = None
        if turn.current_observation_id != self._observation_id(session, turn.step):
            self._event(session, turn, "auto_worker_batch_skipped", reason="observation_changed")
            return
        self._bind(session)
        if any(not w["done"] and w.get("observation_id") != turn.current_observation_id for w in self.workers):
            self._stop_workers(session)
        # Only the published transcript and Turn are available here. The actor has no request yet.
        self.current = session, turn, dict(messages=session.messages, tools=session.tool_schemas, manifest={
            "schema": "ora.observation-worker-input.v1", "source_observation_id": turn.current_observation_id,
            "source_observation_event_id": turn.observation_event["event_id"],
            "observation_content_sha256": turn.observation_event["payload"].get("public_content_sha256")
                or hashlib.sha256(canonical_bytes(turn.observation["content"])).hexdigest()})
        self._auto_batch(session, turn, None)

    def _auto_batch(self, session, turn, call_id):
        count = self.config["auto_worker_count"]
        roles = self.config["auto_worker_roles"]
        if roles == "bounded_regions":
            tasks = _bounded_region_tasks(turn)[:count]
            if tasks and turn.step > 0 and self.config.get("robotwin_stationary_recovery"):
                from .robotwin_reads import observation_recovery
                reason = observation_recovery(session, turn, localized_observation=self.localized_observation)
                decision = "skip" if reason == "stationary_localized_target" else "run"
                hint = self.grasp_refresh_hint
                if (decision == "skip" and self.config.get("robotwin_refresh_used_target") and hint
                        and hint.get("observation") == self.localized_observation):
                    if hint.get("step") == turn.step-1 and self._start_recovery_read(session, turn, hint):
                        decision = "refresh"
                    else:
                        decision, reason = "run", "used_target_has_no_verified_query"
                self._event(session, turn, "robotwin_recovery_gate", observation_id=turn.current_observation_id,
                            decision=decision, reason=reason)
                if decision != "run":
                    tasks = []
            if not tasks:
                if self.config.get("routine_read_after_first"):
                    self.routine_first = (turn.current_observation_id, getattr(turn, "first_actor_message_index", None))
                self._event(session, turn, "auto_worker_batch_skipped", observation_id=turn.current_observation_id,
                            reason="routine_observation")
                return
        elif roles == "focused":
            tasks = _focused_tasks(count, initial=turn.step == 0)
        else:
            tasks = _auto_tasks(count, roles == "specialized", self.config["auto_worker_tools"])
        before = session.call_sequence
        result = ({"status": "terminal"} if turn.terminal_lifecycle else
            self._dispatch("crowd_explore", {"tasks": tasks}, automatic=True))
        self._event(session, turn, "auto_worker_batch", actor_call_id=call_id, observation_id=turn.current_observation_id,
            expected=len(tasks), started=session.call_sequence - before, result=result,
            budget_remaining=max(0, self.limit_sequence - session.call_sequence),
            live_workers=sum(not w["done"] for w in self.workers),
            live_batches=len({w.get("actor_call_id") or w.get("observation_id") for w in self.workers if not w["done"]}))

    def before_project(self, session, turn, attempts):
        self.limit_sequence = session.call_sequence + max(0, turn.call_limit - attempts - 1)
        if attempts == 0:
            self.on_observation(session, turn)
            if self.config["grasp_prefetch_first_ready"]:
                self._try_ready_grasp(session, turn, None)
        if self.recovery_read:
            self._poll_recovery_read(session, turn)
        self._pump(session, turn)
        size = 0
        new_mode = self.config["auto_read_trigger"] in {"actor_call", "observation_once"}
        observation_id = self._observation_id(session, turn.step) if new_mode else turn.step
        held_call = None
        if self.routine_second is not None:
            source_observation, offset, source_call = self.routine_second
            self.routine_second = None
            if source_observation == observation_id and not turn.terminal_lifecycle:
                names = _completed_preparation_reads(session.messages[offset:])
                if names:
                    held_call = source_call
                    self._event(session, turn, "routine_delivery_gate", observation_id=observation_id,
                                actor_call_id=source_call, second_read_tools=names, eligible_again_at_round=4)
        if new_mode:
            self.shared_reads = {k: v for k, v in self.shared_reads.items() if k[0] == observation_id}
        answered = set(self.delivered_reads)
        if self.config["async_reads"]:
            from .readonly_prefetch import ReadOnlyPrefetch

            current = []
            for message in session.messages:
                if message.get("_source_event_ids") == turn.observation.get("_source_event_ids"):
                    current = []
                current.append(message)
            complete = {m.get("tool_call_id") for m in current if m["role"] == "tool"
                        and "error" not in (result := json.loads(m["content"])) and result.get("ok") is not False}
            for message in current:
                for call in message.get("tool_calls", []):
                    if call.get("id") in complete:
                        try:
                            name, args = _arguments(call)
                            args = {k: v for k, v in args.items() if k != "step"}
                            if not new_mode or _arguments(call)[1].get("step", turn.step) in {None, turn.step}:
                                answered.add((observation_id, ReadOnlyPrefetch.key(name, args)))
                        except (ValueError, TypeError, ToolError):
                            pass
        # Results enter the next request, never a request already in flight.
        deferred = []
        deliveries = (sorted(self.deliveries, key=lambda entry: bool(entry[2].get("_auto_brief")))
                      if self.config["auto_worker_brief"] else self.deliveries)
        for task, step, message in deliveries:
            source = dict(message.get("_auto_source", {}))
            if source and "_auto_round" in message:
                source["worker_round"] = message["_auto_round"]
            status = message.get("_crowd_status", False)
            evidence_kind = "interpretation" if message.get("_auto_brief") else "measurement"
            if self.config["efficient_reads"] and not status and (step != turn.step or
                    (source and source["observation_id"] != observation_id)):
                if source:
                    self._event(session, turn, "auto_evidence_discarded", **source,
                        evidence_kind=evidence_kind, reason="expired")
                continue
            if self.config["async_reads"]:
                if not isinstance(message["content"], str):
                    continue
                brief_key = (observation_id, " ".join(json.loads(message["content"])["interpretation"].split())) if message.get("_auto_brief") else None
                if brief_key in self.delivered_briefs:
                    self._event(session, turn, "auto_evidence_discarded", **source,
                        evidence_kind="interpretation", reason="duplicate")
                    continue
                if message["role"] == "tool":
                    query = json.loads(message["content"])["query"]
                    args = query["arguments"]
                    args = json.loads(args) if isinstance(args, str) else args
                    key = observation_id, ReadOnlyPrefetch.key(query["name"], {k: v for k, v in args.items() if k != "step"})
                    fact = None
                    if self.config.get("robotwin_initial_dedup") and step == 0 and query["name"] in {"vision_ground", "vision_segment"}:
                        from .robotwin_reads import measurement_key
                        fact = measurement_key(json.loads(message["content"]).get("result"), session.gateway, self.initial_identities)
                        if fact and fact in self.initial_facts and key not in answered:
                            self._event(session, turn, "auto_evidence_discarded", **source,
                                        evidence_kind="measurement", reason="same_initial_measurement")
                            continue
                    if key in answered:
                        if source:
                            self._event(session, turn, "auto_evidence_discarded", **source,
                                evidence_kind="measurement", reason="duplicate")
                        continue
                if held_call is not None and source.get("actor_call_id") == held_call:
                    deferred.append((task, step, message))
                    self._event(session, turn, "auto_evidence_deferred", **source,
                                evidence_kind=evidence_kind, reason="second_read_completed")
                    continue
                if size + len(message["content"]) > self.config["evidence_chars"]:
                    if new_mode and len(message["content"]) <= self.config["evidence_chars"]:
                        deferred.append((task, step, message))
                    if source:
                        self._event(session, turn, "auto_evidence_deferred" if deferred and
                            deferred[-1][2] is message else "auto_evidence_discarded", **source,
                            evidence_kind=evidence_kind, reason="evidence_budget")
                    continue
                if message["role"] == "tool":
                    answered.add(key)
                    self.delivered_reads.add(key)
                    if fact and (source.get("worker_index") == 0 or not source):
                        self.initial_facts.add(fact)
                if brief_key is not None:
                    self.delivered_briefs.add(brief_key)
                size += len(message["content"])
            note = ("Background task ended. " if status else
                    f"Background read; applies only to observation {step}. " if self.config["async_reads"]
                    else f"Explorer assignment: {task}\nObservation step: {step}. ")
            if message.get("_auto_brief"):
                note = ((f"Background interpretation; observation {step}, worker round {message['_auto_round']}. "
                         if "_auto_round" in message else f"Background interpretation; input observation {step} only. ") +
                    "Fallible worker prose, not a new tool measurement. ")
            if step != turn.step and not status:
                note += "Historical evidence; recheck state-dependent facts. "
            content = message["content"]
            if message["role"] == "tool":
                note += f"Actual public {message['name']} result:\n"
            content = note + content if isinstance(content, str) else [{"type": "text", "text": note}, *content]
            session.messages.append({**message, "role": "user", "content": content})
            session.messages[-1].pop("_crowd_status", None)
            session.messages[-1].pop("tool_call_id", None)
            session.messages[-1].pop("name", None)
            if source:
                self._event(session, turn, "auto_evidence_delivered", **source,
                    evidence_kind="interpretation" if message.get("_auto_brief") else "measurement",
                    has_fact_summary=message["role"] == "tool" and "fact_summary" in json.loads(message["content"]),
                    chars=len(message["content"]))
                if message["role"] == "tool":
                    self._remember_primary(session, turn)
                if self.config["grasp_prefetch_first_ready"] and message["role"] == "tool":
                    self._try_ready_grasp(session, turn, f"model-call-{session.call_sequence:06d}")
        self.deliveries = deferred


    def _bind(self, session):
        if not self.bound:
            requested = set(self.config["auto_worker_tools"] or [])
            available = {t["function"]["name"] for t in session.tool_schemas}
            if not requested <= available:
                raise ValueError(f"Automatic tools absent from the active surface: {sorted(requested - available)}")
            super()._bind(session)
            session.gateway = _CrowdGateway(session.gateway, self)

    def observe_effect(self, session, effect):
        pass  # Explorers collect current evidence; they do not predict action outcomes.

    def exchange(self, session, turn, projected, call_id, attempts):
        self._bind(session)
        projected["manifest"]["collaboration_main_call_id"] = call_id
        for job in list(self.jobs):
            if job.get("discarded") and job["future"].done():
                self._take(session, job)
        self.limit_sequence = session.call_sequence + max(0, turn.call_limit - attempts - 1)
        if self.config["auto_read_trigger"] in {"actor_call", "observation_once"}:
            # attempts already includes this actor, so all remaining calls may fund workers.
            self.limit_sequence = session.call_sequence + max(0, turn.call_limit - attempts)
        self.current = session, turn, projected
        if self.config["initial_read_wait_ms"] and not self.initial_read_started and not turn.terminal_lifecycle:
            self.initial_read_started = True
            # A read issued before the Actor request starts a root projection.
            projected["manifest"].pop("collaboration_main_call_id", None)
            began = time.monotonic()
            result = self._dispatch("crowd_explore", {"tasks": [INITIAL_READ]}, automatic=True)
            self._wait_for_evidence(session, turn, timeout=self.config["initial_read_wait_ms"] / 1000)
            self._event(session, turn, "crowd_initial_reads", result=result,
                        evidence_available=bool(self.deliveries), wait_s=time.monotonic() - began)
            # Re-project with the new evidence before starting the first actor request.
            return None
        actor = self._start(session, turn, projected, "actor", "", call_id)
        self.active_actor = actor
        if self.routine_first is not None and self.routine_first[0] == turn.current_observation_id:
            start = self.routine_first[1]
            if start is None:
                self.routine_first = (turn.current_observation_id, len(session.messages))
            else:
                self.routine_first = None
                trigger = _routine_trigger(session.messages[start:])
                if trigger == "task_incomplete" and not self.config["routine_task_incomplete_read"]:
                    trigger = None
                if trigger and not turn.terminal_lifecycle:
                    # Request two is already assembled. Reserve a call for the Actor to receive the result.
                    before = session.call_sequence
                    check_single = trigger == "task_incomplete" and self.config["routine_check_admission"]
                    budget = self.limit_sequence - before
                    if trigger == "scene_read" and self.config["routine_scene_preparation"]:
                        result = self._prepare_scene(session, turn, session.messages[start:], call_id, budget)
                    else:
                        result = (self._dispatch("crowd_explore", {"tasks": [CHECK_ASSIGNMENT if check_single else ROUTINE_TASK]},
                                    automatic=True, routine=True, check_single=check_single)
                                  if budget >= 2 else {"status": "insufficient_actor_budget"})
                    defer_after_preparation = self.config["routine_defer_after_preparation"]
                    defer_worker = defer_after_preparation is True or defer_after_preparation == trigger
                    if defer_worker and session.call_sequence > before:
                        self.routine_second = (turn.current_observation_id, len(session.messages), call_id)
                    self._event(session, turn, "routine_read_dispatch", actor_call_id=call_id,
                        observation_id=turn.current_observation_id, trigger=trigger, started=session.call_sequence - before,
                        first_eligible_actor_round=3, result=result)
        automatic = (turn.step not in self.read_steps and
                     ((self.config["initial_read_async"] and not self.initial_read_started)
                      or self.config["observation_reads"]))
        if self.config["auto_read_trigger"] in {"actor_call", "observation_once"}:
            once = self.config["auto_read_trigger"] == "observation_once"
            observation_id = self._observation_id(session, turn.step) if once and not turn.terminal_lifecycle else None
            if (not self.config.get("auto_worker_observation_start") and call_id not in self.auto_calls and
                    (not once or (not turn.terminal_lifecycle and observation_id not in self.auto_observations))):
                self.auto_calls.add(call_id)
                # Consume the observation even if this batch fails or produces no evidence.
                if once:
                    self.auto_observations.add(observation_id)
                self._auto_batch(session, turn, call_id)
        elif (automatic
                and not turn.terminal_lifecycle and not actor["future"].done()
                and not any(not w["done"] for w in self.workers)):
            task = ASYNC_INITIAL if not self.initial_read_started else OBSERVATION_READ
            self.initial_read_started = True
            self.read_steps.add(turn.step)
            self._dispatch("crowd_explore", {"tasks": [task]}, automatic=True)
        wait_for_actor(
            actor, lambda: self._pump(session, turn),
            lambda: [j["future"] for j in self.jobs if j is not actor and not j["future"].done()],
        )
        self.active_actor = None
        reply = self._return(session, self._take(session, actor))
        if reply is None or not reply.calls:
            return reply
        # Stop state-bound queries before a main-model action changes the observation.
        try:
            if any(session.gateway.classify_effect(*_arguments(c)) != "read_only" for c in reply.calls):
                self._stop_workers(session)
        except (ValueError, TypeError, ToolError):
            self._stop_workers(session)
        return reply

    def _start_recovery_read(self, session, turn, hint):
        from .readonly_prefetch import ReadOnlyPrefetch
        name, args = hint["name"], hint["arguments"]
        call = {"id": f"native-stationary-target-{turn.step}", "function": {"name": name, "arguments": args}}
        try:
            job = ReadOnlyPrefetch(_ReadOnlyGateway(session.gateway, {name}), [call], turn.step, perception=True)
        except (OSError, ValueError, ToolError, RuntimeError):
            return False
        self.recovery_read = turn.current_observation_id, job, hint
        self._event(session, turn, "robotwin_recovery_read_started", observation_id=turn.current_observation_id,
                    previous_observation=hint["observation"], source_event_ids=hint["source_event_ids"], name=name, arguments=args)
        return True

    def _poll_recovery_read(self, session, turn):
        from .robotwin_reads import mask_source
        observation, job, hint = self.recovery_read
        if observation != turn.current_observation_id:
            self.recovery_read = None
            return
        if not job.future.done():
            return
        self.recovery_read = None
        name, args = hint["name"], hint["arguments"]
        try:
            result = job.collect(session.gateway).execute(name, args)
            matches = [c["target_ref"] for c in result.get("candidates", ()) if isinstance(c, dict)
                       and isinstance(c.get("target_ref"), str) and result.get("observation_id") == observation
                       and result.get("camera") == args["camera"]
                       and mask_source(session.gateway, c["target_ref"], observation, args["camera"]) == hint["mask_source"]]
            if len(matches) == 1:
                query = {"name":name, "arguments":args}
                message = {"role":"tool", "name":name, "content":json.dumps({"query":query, "result":result})}
                brief = self._measurement(message, region_bounds=True)
                if brief is not None:
                    event = self._event(session, turn, "robotwin_recovery_read_validated", observation_id=observation,
                                        source_event_ids=hint["source_event_ids"], name=name, target_ref=matches[0])
                    if self.config["auto_tool_summary"]:
                        brief = _tool_summary(brief)
                    brief.update(_source_event_ids=[event["event_id"]], _auto_source={"observation_id":observation,
                                 "worker_index":0, "actor_call_id":None, "native_refresh":True, "validated_target_ref":matches[0],
                                 "prior_planned_arms":hint.get("prior_planned_arms", [])})
                    self.deliveries.append(("Refresh previously used public target", turn.step, brief))
                    return
            reason = "fresh_geometry_unverified"
        except (KeyError, TypeError, OSError, ValueError, RuntimeError, ToolError) as exc:
            reason = type(exc).__name__
        self._event(session, turn, "robotwin_recovery_read_fallback", observation_id=observation, reason=reason)
        self._dispatch("crowd_explore", {"tasks":_bounded_region_tasks(turn)[:1]}, automatic=True)

    def _remember_primary(self, session, turn):
        if self.config.get("robotwin_stationary_recovery") and self.localized_observation != turn.current_observation_id:
            from .robotwin_reads import prior_localization
            if prior_localization(session.messages, turn, session.bound_task_instruction):
                self.localized_observation = turn.current_observation_id

    def _initial_completed_read(self, gateway, name, arguments):
        from .readonly_prefetch import ReadOnlyPrefetch
        if not getattr(self, "current", None):
            return None
        session, turn, _ = self.current
        args = dict(gateway.arguments(name, arguments))
        if turn.step != 0 or args.get("step") not in (None, 0) or turn.terminal_lifecycle:
            return None
        key = turn.current_observation_id, *ReadOnlyPrefetch.key(name, {**args, "step": 0})
        job = self.shared_reads.get(key)
        if job is None or not job.future.done():
            return None
        try:
            gateway.classify_effect(name, args)
            ready = job.future.result()[0]
            result = next(iter(ready.values()))
            if (not isinstance(result, dict) or result.get("error") or result.get("ok") is False
                    or result.get("observation_id") != turn.current_observation_id
                    or result.get("camera") != args.get("camera") or not result.get("candidates")):
                return None
            job.collect(gateway)
        except (ToolError, OSError, ValueError, RuntimeError):
            return None
        self._event(session, turn, "robotwin_initial_read_reused", observation_id=turn.current_observation_id,
                    name=name, arguments=args, source_call_id=job.source_call_id)
        return copy.deepcopy(result)

    def on_public_tool_result(self, session, event):
        if (event["payload"]["name"] == "grasp_plan" and getattr(self, "current", None)
                and self.current[0] is session and self.current[1].step == event["observation_step"]
                and (self.config.get("robotwin_grounded_grasp") or self.config.get("robotwin_refresh_used_target"))):
            from .robotwin_reads import grasp_refresh_hint
            turn = self.current[1]
            hint = grasp_refresh_hint(session.messages, turn, session.gateway)
            if hint:
                self.grasp_refresh_hint = hint
        if (self.config.get("robotwin_initial_dedup") and getattr(self, "current", None)
                and self.current[0] is session and self.current[1].step == event["observation_step"] == 0
                and event["payload"]["name"] in {"vision_ground", "vision_segment"}):
            from .robotwin_reads import measurement_key
            from .scene_preparation import _published_reads
            for _, body, source, _, _, _ in _published_reads(session.messages, self.current[1]):
                if source == "actor_tool" and (fact := measurement_key(body, session.gateway, self.initial_identities)):
                    self.initial_facts.add(fact)
        if (self.config["grasp_prefetch_first_ready"] and getattr(self, "current", None)
                and self.current[0] is session and event["payload"]["name"] in GRASP_EVIDENCE_TOOLS
                and event["observation_step"] == self.current[1].step):
            self._remember_primary(session, self.current[1])
            self._try_ready_grasp(session, self.current[1], event["model_call_id"])

    def _try_ready_grasp(self, session, turn, call_id):
        obs = turn.current_observation_id
        self.retiring_grasps = [item for item in self.retiring_grasps if not item.job.future.done()]
        if (not obs or turn.terminal_lifecycle or session.interrupted or obs in self.grasp_attempted
                or (self.config.get("robotwin_grounded_grasp") and (len(self.grasp_attempted) >= 2 or
                    len(self.retiring_grasps) + len(self.grasp_slots) >= 2))):
            return
        surface = next((t["function"]["parameters"] for t in session.tool_schemas
                        if t["function"]["name"] == "grasp_plan"), None)
        if surface is None:
            return
        filters = dict(prefetch_filter=self.config.get("robotwin_grasp_prefetch_filter", False),
                       free_arm_only=self.config.get("robotwin_grasp_prefetch_free_arm_only", False))
        choice = first_ready_grasp(session.messages, turn, surface, session.bound_task_instruction,
                                   robotwin=self.config.get("robotwin_grounded_grasp", False),
                                   attempted=self.grasp_attempted, **filters)
        if choice is None:
            return
        args, evidence = choice
        bilateral = evidence.get("arm_sources") == ["explicit_bilateral_grasp"]
        if self.config.get("robotwin_grounded_grasp") and self.grasp_attempted and evidence["target_source"] != "actor_tool" and not bilateral:
            return
        requests = [args]
        if bilateral and not self.grasp_attempted and not self.retiring_grasps and not self.grasp_slots:
            other = dict(args, arm="right" if args["arm"] == "left" else "left")
            # Ask the same native admission to reject an arm already planned by the Actor.
            second = first_ready_grasp(session.messages, turn, surface, session.bound_task_instruction,
                                      robotwin=True, attempted={grasp_key(obs, args)}, **filters)
            if second and second[0] == other:
                requests.append(other)
        for arguments in requests:
            self.grasp_attempted.add(grasp_key(obs, arguments) if self.config.get("robotwin_grounded_grasp") else obs)
            try:
                result = self._start_grasp(session, turn, call_id, arguments, **evidence)
            except (OSError, RuntimeError) as exc:
                result = {"status": "unavailable", "reason": str(exc)[:160]}
            self._event(session, turn, "routine_read_dispatch", observation_id=obs, actor_call_id=call_id,
                        trigger="grasp_first_ready", started=0, arguments=arguments, result=result)

    def _start_grasp(self, session, turn, call_id, args, **evidence):
        try:
            if self.config.get("robotwin_grounded_grasp"):
                job = GraspRead(session.gateway, turn.current_observation_id, turn.step, args, slot=len(self.grasp_attempted))
                self.grasp_slots[job.key] = job
            else:
                self.scene_grasp = GraspRead(session.gateway, turn.current_observation_id, turn.step, args)
        except (ValueError, KeyError, ToolError) as exc:
            return {"status":"unavailable", "reason":str(exc)[:160]}
        self._event(session, turn, "routine_grasp_prefetch", actor_call_id=call_id,
                    observation_id=turn.current_observation_id, arguments=args, **evidence)
        return {"status":"grasp_prefetch"}

    def _prepare_scene(self, session, turn, messages, call_id, budget):
        refs, points = scene_inputs(messages)
        definitions = {t["function"]["name"]:t["function"]["parameters"] for t in session.tool_schemas}
        surface = definitions.get("grasp_plan")
        arm_required = surface is not None and "arm" in surface.get("required", [])
        arm = current_arm(turn.observation) if arm_required else None
        if not self.config["grasp_prefetch_first_ready"] and len(refs) == 1 and surface is not None and (not arm_required or arm):
            args = {"target_ref":refs[0], "max_candidates":3}
            if arm is not None:
                args["arm"] = arm
            return self._start_grasp(session, turn, call_id, args)
        if self.config["routine_scene_numeric"] and 2 <= len(points) <= 8 and "compute" in definitions and budget >= 2:
            return self._dispatch("crowd_explore", {"tasks":[numeric_task(points)]},
                                  automatic=True, routine=True, numeric_points=points)
        return {"status":"no_grounded_read", "target_count":len(refs), "measured_points":len(points),
                "arm_required":arm_required}

    def _consume_grasp(self, gateway, arguments):
        session, turn, _ = self.current
        args = gateway.arguments("grasp_plan", arguments)
        job = self.scene_grasp
        key = grasp_key(turn.current_observation_id, args)
        if self.config.get("robotwin_grounded_grasp"):
            job = self.grasp_slots.get(key)
            if job is None:
                self._event(session, turn, "routine_grasp_cache", observation_id=turn.current_observation_id,
                            disposition="miss", arguments=dict(args), eligible_keys=list(self.grasp_slots))
                return None
        if key != job.key:
            self._event(session, turn, "routine_grasp_cache", observation_id=turn.current_observation_id,
                        disposition="miss", arguments=dict(args), expected_arguments=job.args)
            return None
        value, metrics = job.consume(gateway)
        if value is None:
            self.grasp_slots.pop(key, None)
            if job is self.scene_grasp:
                self.scene_grasp = None
        self._event(session, turn, "routine_grasp_cache", observation_id=turn.current_observation_id,
                    disposition="hit" if value is not None else "fallback", arguments=dict(args),
                    expected_arguments=job.args, **metrics)
        return value

    def _dispatch(self, name, args, *, automatic=False, routine=False, check_single=False, numeric_points=None):
        session, turn, projected = self.current
        try:
            schema = next(t["function"]["parameters"] for t in CrowdExplore._planner_tools(self)
                          if t["function"]["name"] == name)
            validate_schema_instance(args, schema, root_path="$input")
            if name == "crowd_explore":
                self.read_steps.add(turn.step)
                multi = automatic and self.config["auto_read_trigger"] in {"actor_call", "observation_once"}
                if not multi and any(not w["done"] for w in self.workers):
                    result = {"status": "already_running", "next": (
                        "Continue independent work; use normal tools for a required missing fact."
                        if self.config["async_reads"] else "Use available results or crowd_wait.")}
                else:
                    names = set()
                    for tool in session.tool_schemas:
                        tool_name = tool["function"]["name"]
                        try:
                            if (session.gateway.classify_effect(tool_name, {}) == "read_only"
                                    and tool_name not in {"grasp_plan", "align_plan", "check_task"}):
                                names.add(tool_name)
                        except ToolError:
                            pass
                    self.workers = [w for w in self.workers if not w["done"]] if multi else []
                    if self.config["async_reads"]:
                        from .readonly_prefetch import EXPLORER_TOOLS
                        names &= EXPLORER_TOOLS
                    worker_tools = ROUTINE_TOOLS if routine else self.config["auto_worker_tools"]
                    if numeric_points:
                        worker_tools = ("compute",)
                    if automatic and worker_tools is not None:
                        requested = set(worker_tools)
                        if not requested <= names:
                            raise ValueError(f"Unavailable automatic tools: {sorted(requested - names)}")
                        names = requested
                    elif automatic and self.config["grounded_auto_reads"]:
                        names &= {"vision_ground"}
                    source = {**projected, "tools": [t for t in session.tool_schemas if t["function"]["name"] in names]}
                    if check_single or numeric_points:
                        source["_routine_single"] = True
                    if routine:
                        # Native messages retain result event IDs which the Actor wire projection strips.
                        public_history = [{k: v for k, v in m.items() if k not in (
                            "reasoning_content", "reasoning", "_provider_continuation_state")} for m in session.messages]
                        source.update(messages=public_history, manifest=dict(source["manifest"]))
                    if self.config["efficient_reads"]:
                        worker_instruction = None
                        if automatic and self.config["auto_worker_compact_input"]:
                            event = self._event(session, turn, "collaboration_instruction",
                                role="crowd_explorer", instruction=WORKER_CONTEXT)
                            worker_instruction = {"role": "system", "content": WORKER_CONTEXT,
                                "_source_event_ids": [event["event_id"]]}
                        source = _bounded_context(source, turn.observation, self.config["worker_context_tokens"],
                                                  worker_instruction, self.config["auto_worker_history_tokens"])
                    if automatic and self.config.get("auto_worker_observation_start"):
                        source["manifest"]["source_event_ids"] = list(dict.fromkeys(
                            e for m in source["messages"] for e in m.get("_source_event_ids", ())))
                        source["manifest"]["observation_message_index"] = len(source["messages"]) - 1
                        source["messages"] = [_provider_message(m) for m in source["messages"]]
                    if multi:
                        # Keep actor history as evidence without inheriting its agent role.
                        event = self._event(session, turn, "collaboration_instruction",
                            role="crowd_explorer", instruction=AUTO_WORKER_ROLE)
                        # Qwen accepts one leading system message; preserve both source bindings.
                        head = source["messages"][0]
                        source["messages"] = [{**head,
                            "content": head["content"] + "\n\n" + AUTO_WORKER_ROLE,
                            "_source_event_ids": [*head.get("_source_event_ids", []), event["event_id"]]},
                            *source["messages"][1:]]
                    if multi and self.shared_reads:
                        states = [{"tool": key[1], "arguments": json.loads(key[2]),
                                   "status": job.state()}
                                  for key, job in self.shared_reads.items()
                                  if key[0] == self._observation_id(session, turn.step)]
                        event = self._event(session, turn, "auto_query_status", queries=states[-6:])
                        source["messages"].append({"role": "user", "content":
                            "Background query status (not measured facts): " + json.dumps(states[-6:]),
                            "_source_event_ids": [event["event_id"]]})
                    for index, task in enumerate(args["tasks"]):
                        if automatic and self.config["grounded_auto_reads"] and not routine:
                            task += "\nUse vision_ground with the task's object/interaction-part names, or abstain. Do not choose pixels."
                        worker = dict(task=task, rounds=0, done=False, names=names, evidence=[], before_step=turn.step,
                            automatic=automatic, routine=routine, check_single=check_single, numeric_points=numeric_points, round_limit=self.config["auto_worker_rounds"] if automatic else self.config["worker_rounds"],
                            deadline=min(turn.request_deadline or float("inf"), time.monotonic() + self.config["prediction_timeout_s"]),
                            projected=copy.deepcopy(source))
                        if multi:
                            worker.update(actor_call_id=projected["manifest"].get("collaboration_main_call_id"),
                                worker_index=index, observation_id=self._observation_id(session, turn.step),
                                instruction=_auto_instruction(task, worker_tools,
                                    1 if self.config["auto_worker_select_delivery"] else self.config["auto_worker_rounds"]))
                            if self.config.get("auto_worker_select_delivery"):
                                worker["instruction"] = worker["instruction"].replace(
                                    "Make exactly one model reply. You will NOT see results of tools requested in this\nreply. ",
                                    "").replace("Only actual tool measurements are delivered; keep prose minimal.", "")
                                worker["instruction"] += "\n" + DELIVERY_CHOICE + (
                                    f" Maximum interpretation length: {self.config['auto_worker_brief_chars']} characters."
                                    if self.config["auto_worker_brief"] else " Without a tool call, return only the null decision.")
                            elif self.config["auto_worker_brief"]:
                                worker["instruction"] = worker["instruction"].replace(
                                    "Only actual tool measurements are delivered; keep prose minimal.",
                                    "Input interpretations and actual tool measurements are delivered separately.")
                                worker["instruction"] += "\n" + AUTO_BRIEF + (
                                    f"Keep the entire prose within {self.config['auto_worker_brief_chars']} characters.")
                        self.workers.append(worker)
                        self._launch(session, turn, worker)
                    result = {"status": "started",
                              "running": sum(not w["done"] for w in self.workers)}
            else:
                self._wait_for_evidence(session, turn)
                result = {"status": "results_available" if self.deliveries else "finished",
                          "running": sum(not w["done"] for w in self.workers)}
        except (ValueError, TypeError, ToolError, ToolSurfaceError) as exc:
            result = {"error": str(exc)}
        return result

    def _wait_for_evidence(self, session, turn, timeout=float("inf")):
        deadline = time.monotonic() + timeout
        while (any(not w["done"] for w in self.workers) and not self.deliveries
               and not session.interrupted and time.monotonic() < deadline):
            self._pump(session, turn)
            wait([j["future"] for j in self.jobs], timeout=.1, return_when=FIRST_COMPLETED)

    def _stop_workers(self, session):
        if self.config["auto_read_trigger"] in {"actor_call", "observation_once"}:
            self.shared_reads.clear()
        for worker in self.workers:
            if not worker["done"] and "worker_index" in worker:
                self._event(session, self.current[1], "auto_worker_cancelled",
                    actor_call_id=worker["actor_call_id"], worker_index=worker["worker_index"],
                    worker_round=worker["rounds"], observation_id=worker.get("observation_id"),
                    reason="observation_boundary")
            if not worker["done"]:
                self._read_status(session, self.current[1], worker, "cancelled_observation_changed")
            worker["done"] = True
            job = worker.pop("job", None)
            if job is not None:
                self._cancel(job, force=True)
        for job in list(self.jobs):
            if job.get("discarded") and job["future"].done():
                self._take(session, job)
