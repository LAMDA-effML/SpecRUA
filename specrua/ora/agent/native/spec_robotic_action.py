# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Shared call lifecycle for actor requests and speculative jobs."""

import copy
import json
import time
from concurrent.futures import Future
from dataclasses import replace
from threading import Event, RLock, Thread

from .request_assembly import NativeRequestAssembler


class SpecRoboticAction:
    def __init__(self, config):
        self.config = config
        self.lock = RLock()
        self.jobs = []
        self.bound = False

    def _event(self, session, turn, kind, **payload):
        return session._append(kind, observation_step=turn.step, visibility="derived",
                               payload=payload)

    def _prepare(self, session, turn, projected, role, instruction, call_id=None,
                 *, max_tokens=None, reasoning_effort=None, independent=False,
                 tool_choice="auto", stream=False, stream_observer=None):
        from .tool_loop import _persist_request

        if call_id is None:
            call_id = f"model-call-{session.call_sequence:06d}"
            session.call_sequence += 1
        view = copy.copy(session)
        view.engine = copy.copy(session.engine)
        view.engine.messages = []
        view.provider = copy.copy(session.provider)
        if independent and hasattr(view.provider, "client"):
            view.provider = replace(view.provider, client=None)
        view.auxiliary_call = role != "actor"
        view.collaboration_role = role
        view._write_session_manifest = session._write_session_manifest

        def append(*args, **kwargs):
            # Only transport attempts may write from workers; keep the hash chain atomic.
            with self.lock:
                return session._append(*args, **kwargs)

        view._append = append
        view.provider.stream_observer = stream_observer
        view.request_assembler = NativeRequestAssembler(
            model=view.model, provider=view.provider, stream=stream,
            reasoning_effort=reasoning_effort or session.reasoning_effort,
            max_output_tokens=max_tokens or session.max_output_tokens,
        )
        source = projected
        projected = copy.deepcopy(source)
        if instruction:
            event = self._event(session, turn, "collaboration_instruction", role=role,
                                instruction=instruction)
            projected["messages"].append({"role": "user", "content": instruction,
                                           "_source_event_ids": [event["event_id"]]})
        projected["manifest"]["collaboration_role"] = role
        request = _persist_request(view, turn, projected, call_id, tool_choice=tool_choice)
        # One projection can feed several models, but its transition occurs only once.
        source["manifest"]["projection_transitions"] = []
        source["manifest"]["epoch_transition"] = None
        source["manifest"].pop("context_condensation", None)
        return view, projected, request, call_id

    def _finish(self, session, turn, job, response):
        from .tool_loop import _account_call, _record_reply

        view, projected, request, call_id = job
        if response is None:
            return None
        reply = _record_reply(view, turn, request, response, call_id)
        _account_call(view, projected, request, response, reply)
        return reply

    @staticmethod
    def _json_text(text):
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
        try:
            value = json.loads(text)
            return value if isinstance(value, dict) else None
        except (ValueError, TypeError):
            return None

    def _start(self, session, turn, projected, role, instruction, call_id=None):
        from .tool_loop import _complete

        turn = copy.copy(turn)
        if role != "actor":
            turn.request_deadline = min(turn.request_deadline or float("inf"),
                                                time.monotonic() + self.config["prediction_timeout_s"])
        prepared = self._prepare(
            session, turn, projected, role, instruction, call_id,
            independent=True,
        )
        job = dict(prepared=prepared, turn=turn, role=role, future=Future(), cancel=Event())
        prepared[0].provider.cancellation_event = job["cancel"]
        append = prepared[0]._append

        def trace(kind, **fields):
            event = append(kind, **fields)
            if kind == "provider_error":
                job["error"] = event
            return event

        prepared[0]._append = trace

        def run():
            error = None
            try:
                response = _complete(prepared[0], turn, prepared[2], prepared[3])
            except BaseException as exc:
                error = exc
            session._append("spec_job_finished", observation_step=turn.step,
                            model_call_id=prepared[3], visibility="derived",
                            payload={"role": role})
            if role == "action_task" and self.config.get("placement_physical_clock"):
                job["finished_monotonic_s"] = time.monotonic()
            if error is None:
                job["future"].set_result(response)
            else:
                job["future"].set_exception(error)

        # A cancelled auxiliary request must never occupy the normal target's worker.
        self.jobs.append(job)
        Thread(target=run, daemon=True).start()
        return job

    def _take(self, session, job):
        self.jobs.remove(job)
        try:
            response = job["future"].result()
            return self._finish(session, job["turn"], job["prepared"], response)
        except Exception as exc:
            if job["role"] == "actor" and not job.get("discarded"):
                raise
            self._event(session, job["turn"], "spec_branch_error", role=job["role"],
                        error=type(exc).__name__)
            return None
        finally:
            if "error" in job and (job["role"] != "actor" or job.get("discarded")):
                error = job["error"]
                session._append(
                    "speculative_fallback", causal_parent_id=error["event_id"],
                    observation_step=job["turn"].step, model_call_id=job["prepared"][3],
                    visibility="derived", payload={"reason": error["payload"]["exception_type"],
                                                   "executed": False},
                )
            job["prepared"][0].provider.close()

    def _cancel(self, job, *, force=False):
        if not job.get("discarded"):
            job["prepared"][0]._append(
                "spec_branch_discarded", model_call_id=job["prepared"][3],
                observation_step=job["turn"].step, visibility="derived",
                payload={"role": job["role"], "cancel_transport": force or self.config["cancel_losers"]},
            )
        job["discarded"] = True
        if force or self.config["cancel_losers"]:
            job["prepared"][0].interrupted = True
            job["cancel"].set()
            job["prepared"][0].provider.close()

    def cancel(self):
        for job in self.jobs:
            self._cancel(job, force=True)

    def finish(self, session):
        self.cancel()
        for job in list(self.jobs):
            self._take(session, job)

    def _return(self, session, reply):
        if reply is not None and reply.output_rejection is None:
            session.messages.append(reply.assistant)
        return reply

    def _bind(self, session):
        if not self.bound:
            append = session._append

            def synchronized(*args, **kwargs):
                with self.lock:
                    return append(*args, **kwargs)

            session._append = synchronized
            self.bound = True
