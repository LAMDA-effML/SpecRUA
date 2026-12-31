# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Advisory RoboTwin jobs sharing the native action budget and evidence chain."""
import copy
import json
import time

from specrua.ora.agent.composition.schema_validation import ToolSurfaceError, validate_schema_instance
from specrua.ora.agent.context.projection import _provider_message
from specrua.ora.agent.contracts import PolicySessionError
from specrua.ora.agent.tools.tool_errors import ToolError

from .after_work_live import _placement_window
from .committed_action import CommittedAction
from .prepared_work import tool
from .robotwin_skill_draft import robotwin_surface
from .tool_arguments import _arguments
from .turn_state import worker_budget_available

ERRORS = (ValueError, KeyError, TypeError, IndexError, OSError, RuntimeError,
          StopIteration, ToolError, ToolSurfaceError, PolicySessionError)


def recent_intent(messages):
    """Bound the subtask context to the Actor's public tool arguments."""
    history = []
    for msg in reversed(messages):
        if msg.get("role") != "assistant":
            continue
        for call in reversed(msg.get("tool_calls") or ()):
            try:
                name, args = _arguments(call)
            except ToolError:
                continue
            text = args.get("rationale") or args.get("text")
            if isinstance(text, str) and text.strip():
                history.append([name, text[:200]])
                if len(history) == 5:
                    return history[::-1]
    return history[::-1]


def in_motion(session, finished_at):
    window = _placement_window(session, time.monotonic(), 0.)
    return finished_at <= window["deadline_monotonic_s"]


class RoboTwinActionWorkers(CommittedAction):
    def __init__(self, owner):
        super().__init__(dict(owner.config, committed_native=False, placement_physical_clock=True))
        self.jobs, self.lock = owner.jobs, owner.lock
        self.placement = None
        self.actor_projection = None

    def _action_manifest(self, turn, trigger):
        # Action jobs share the Actor's published projection and never consume an epoch transition.
        if not self.actor_projection or self.actor_projection[0] != turn.current_observation_id:
            raise ValueError("missing_actor_projection_snapshot")
        _, call_id, parent = self.actor_projection
        manifest = copy.deepcopy(parent)
        manifest.update(collaboration_main_call_id=call_id, projection_transitions=[], epoch_transition=None,
                        trigger=trigger, source_observation_id=turn.current_observation_id,
                        source_observation_event_id=turn.observation_event["event_id"])
        manifest.pop("context_condensation", None)
        return manifest

    def launch(self, session, turn, role, name, prompt, payload, props, trigger):
        if (turn.terminal_lifecycle or session.interrupted or not worker_budget_available(session, turn)
                or len(self.jobs) >= 2 or any(not job.get("discarded") for job in self.jobs)):
            self._event(session, turn, "robotwin_worker_skipped", task=name, reason="budget_or_lifecycle")
            return None
        try:
            schema = dict(type="object", properties=props, required=list(props), additionalProperties=False)
            context = dict(task=session.bound_task_instruction, recent_intent=recent_intent(session.messages), **payload)
            source = dict(
                messages=[dict(role="system", content=prompt),
                          dict(role="user", content=json.dumps(context, allow_nan=False)),
                          _provider_message(turn.observation)],
                tools=[tool(name, "Return one advisory judgment or abstain.", schema)],
                manifest=self._action_manifest(turn, trigger))
            job = self._start(session, turn, source, role, "")
        except ERRORS as exc:
            self._event(session, turn, "robotwin_worker_skipped", task=name, reason=str(exc)[:140])
            return None
        self._event(session, turn, "robotwin_worker_started", task=name, trigger=trigger,
                    observation_id=turn.current_observation_id, worker_call_id=job["prepared"][3],
                    target_ref=payload["target_ref"], arm=payload["arm"], action_id=payload.get("action_id"))
        return job

    def result(self, session, turn, job, *, motion=False, deadline=None):
        """Never join a pending future or advance the simulated clock for an advisory result."""
        if not job:
            return None
        call_id = job["prepared"][3]
        try:
            if not job["future"].done() or (motion and not in_motion(session, job["finished_monotonic_s"])):
                raise ValueError("missed_motion_window" if motion else "late")
            if deadline is not None and job["finished_monotonic_s"] > deadline:
                raise ValueError("missed_manual_placement_window")
            reply = self._take(session, job)
            if not reply or reply.output_rejection or reply.finish_reason == "length" or len(reply.calls) != 1:
                raise ValueError("incomplete_worker_reply")
            name, args = _arguments(reply.calls[0])
            expected = job["prepared"][1]["tools"][0]["function"]
            if name != expected["name"]:
                raise ValueError("unexpected_worker_tool")
            validate_schema_instance(args, expected["parameters"], root_path="$input")
            self._event(session, turn, "robotwin_worker_result", worker_call_id=call_id, task=name,
                        judgment=args, physical_actions_executed=0)
            return args
        except ERRORS as exc:
            if job in self.jobs:
                self._cancel(job, force=True)
            self._event(session, turn, "robotwin_worker_withheld", worker_call_id=call_id, reason=str(exc)[:140])
            return None

    def drop(self, record):
        if record and record.get("job"):
            self._cancel(record["job"], force=True)

    def expire(self, session, turn):
        if self.placement:
            manual = self.placement.get("manual")
            expected = manual.next_step if manual else self.placement["step"] + 1
            if expected != turn.step or turn.terminal_lifecycle or session.interrupted:
                self.drop(self.placement)
                self.placement = None

    def committed(self, session, turn, reply):
        previous, self.placement = self.placement, None
        if turn.terminal_lifecycle or session.interrupted or not robotwin_surface(session):
            self.drop(previous)
            return
        from .robotwin_placement_roles import prepare
        try:
            if previous and previous.get("manual") and previous["manual"].follow(session, turn, reply):
                self.placement = previous
                return
            self.drop(previous)
            name = session.last_action_public_name
            if name in ("grasp_execute", "set_gripper"):
                self.placement = prepare(self, session, turn, reply)
        except ERRORS as exc:
            self.drop(previous)
            self._event(session, turn, "robotwin_placement_skipped", reason=str(exc)[:140])
