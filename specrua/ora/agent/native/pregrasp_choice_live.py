# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Offer a native pregrasp choice after its read result, with a bounded wait."""

import copy
import hashlib
import json
import time
from concurrent.futures import TimeoutError

from specrua.ora.agent.composition.schema_validation import ToolSurfaceError
from specrua.ora.agent.context.projection import _provider_message
from specrua.ora.agent.tools.tool_errors import ToolError
from .committed_action import CommittedAction
from .native_pregrasp_draft import bind, prepare, prepare_batch
from .tool_arguments import _arguments
from .turn_state import worker_budget_available

SCOPE = ("Inert exact native pregrasp pose chosen from the current grasp_plan. "
         "No image, path-clearance, semantic-identity, attachment or grasp-success verification. "
         "It moves to pregrasp only; no jaw command or later action executes. "
         "Actor checks current scene and chooses, modifies or ignores through its normal tools.")


def card(source, decision, schemas):
    bound = bind(source, decision, schemas)
    if bound is None:
        return None
    result = {**{key: bound[key] for key in
                 ("kind", "observation_id", "target_ref", "candidate_id", "proposed_call")},
              "scope": SCOPE}
    data = json.loads(source["messages"][1]["content"])
    if "geometry_scope" in data:
        candidate = next(c for c in data["candidates"] if c["candidate_id"] == bound["candidate_id"])
        result.update(derived_geometry=candidate["derived_geometry"], geometry_scope=data["geometry_scope"])
    return result


class NativePregraspChoice(CommittedAction):
    def __init__(self, config):
        super().__init__({**config, "committed_native": False, "drafts": 1})
        self.seen = set()
        self.manifest = None

    def _source(self, session, turn):
        # Worker preparation must not consume the actor's next cache transition.
        public = dict(messages=[_provider_message(m) for m in session.messages],
                      tools=session.tool_schemas)
        wire = copy.copy(session.request_assembler).prepare(public).wire
        manifest = self.manifest
        if manifest is None:
            raise ValueError("missing_actor_projection_snapshot")
        source = (prepare_batch(wire) if self.config.get("native_pregrasp_batch") else
                  prepare(wire, selection_context=self.config.get("native_pregrasp_selection_context", False)))
        proof = None
        if self.config.get("native_pregrasp_geometry"):
            from .pregrasp_geometry import enrich
            started = time.monotonic()
            try:
                source, proof = enrich(source, wire)
            except (ValueError, KeyError, TypeError, ToolError) as exc:
                self._event(session, turn, "native_pregrasp_geometry_discarded", reason=str(exc))
        key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
        if proof is not None:
            event = self._event(session, turn, "native_pregrasp_geometry_derived",
                origin="runtime_programmatic_compute", evidence=proof,
                elapsed_s=time.monotonic() - started, physical_actions_executed=0)
            source["messages"][1]["_source_event_ids"] = [event["event_id"]]
        source["manifest"] = copy.deepcopy(manifest)
        source["manifest"].update(projection_transitions=[], epoch_transition=None)
        source["manifest"].pop("context_condensation", None)
        return source, key

    def exchange(self, session, turn, projected, call_id, attempts):
        from .tool_loop import _exchange
        self._bind(session)
        reply = _exchange(session, turn, projected, call_id)
        self.manifest = copy.deepcopy(projected["manifest"])
        return reply

    def after_tools(self, session, turn, reply):
        names = [c.get("function", {}).get("name") for c in reply.calls] if reply is not None else []
        if self.config.get("native_pregrasp_batch"):
            surface = session.tools.surface
            forbidden = set(surface.mutation_tools) | set(surface.lifecycle_tools)
            known = {t["function"]["name"] for t in session.tool_schemas}
            eligible = "grasp_plan" in names and all(
                isinstance(name, str) and name in known and name not in forbidden for name in names)
        else:
            eligible = names == ["grasp_plan"]
        if eligible:
            self._launch(session, turn, reply.model_call_id)

    def _launch(self, session, turn, actor_call_id=None):
        self._bind(session)
        self._drain(session)
        if (turn.terminal_lifecycle or session.interrupted or self.worker or self.jobs
                or not worker_budget_available(session, turn)):
            return
        try:
            source, key = self._source(session, turn)
            if key in self.seen:
                return
            self.seen.add(key)
            started = time.monotonic()
            job = self._start(session, turn, source, "action_branch", "")
            self.worker = dict(job=job, source=source, key=key, step=turn.step, started=started,
                               actor_call_id=actor_call_id)
            self._event(session, turn, "native_pregrasp_choice_started",
                        worker_call_id=job["prepared"][3], actor_call_id=actor_call_id,
                        actual_action_overlap=False)
        except (ValueError, KeyError, TypeError, StopIteration, ToolSurfaceError) as exc:
            self._event(session, turn, "native_pregrasp_choice_discarded", reason=str(exc))

    def before_project(self, session, turn, attempts):
        self._bind(session)
        self._drain(session)
        worker, self.worker = self.worker, None
        if worker is None:
            return
        job, started = worker["job"], time.monotonic()
        try:
            if turn.terminal_lifecycle or turn.step != worker["step"]:
                raise ValueError("pregrasp_choice_observation_changed")
            _, key = self._source(session, turn)
            if key != worker["key"]:
                raise ValueError("pregrasp_choice_public_input_changed")
            budget = self.config["after_work_wait_ms"] / 1000
            job["future"].result(timeout=budget)
            reply = self._take(session, job)
            if reply is None or reply.output_rejection or reply.finish_reason == "length" or len(reply.calls) != 1:
                raise ValueError("missing_single_complete_pregrasp_choice")
            name, decision = _arguments(reply.calls[0])
            if name != "choose_pregrasp_draft":
                raise ValueError("unexpected_pregrasp_choice_tool")
            choice = card(worker["source"], decision, session.tool_schemas)
            if choice is None:
                raise ValueError("pregrasp_choice_abstained")
            event = self._event(session, turn, "native_pregrasp_choice_delivered",
                               card=choice, worker_call_id=reply.model_call_id,
                               actor_wait_s=time.monotonic() - started,
                               since_dispatch_s=time.monotonic() - worker["started"],
                               actual_action_overlap=False, physical_actions_executed=0)
            session.messages.append(dict(role="user", content=(
                "Optional, unexecuted draft for this observation. Verify against the current "
                "observation and receipts; use, modify or ignore it. No acknowledgement needed.\n"
                + json.dumps(choice, ensure_ascii=False, separators=(",", ":"))),
                _source_event_ids=[event["event_id"], *reply.assistant.get("_source_event_ids", [])]))
        except (TimeoutError, ValueError, KeyError, TypeError, StopIteration, ToolSurfaceError) as exc:
            if job in self.jobs:
                self._cancel(job, force=True)
            self._event(session, turn, "native_pregrasp_choice_discarded", reason=str(exc) or type(exc).__name__,
                        worker_call_id=job["prepared"][3], actor_call_id=worker["actor_call_id"],
                        actor_wait_s=time.monotonic() - started, actual_action_overlap=False)
