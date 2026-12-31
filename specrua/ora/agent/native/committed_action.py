# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare local worker requests for a committed action."""

import copy

from specrua.models import worker_provider

from .spec_robotic_action import SpecRoboticAction


class CommittedAction(SpecRoboticAction):
    def __init__(self, config):
        super().__init__(config)
        self.worker = None

    def _prepare(self, session, turn, projected, role, instruction, call_id=None, **options):
        if call_id is None:
            call_id = f"model-call-{session.call_sequence:06d}"
            session.call_sequence += 1
        session = copy.copy(session)
        session.model = self.config["model"]
        session.context_window_tokens = self.config["context_window_tokens"]
        session.provider = worker_provider(session.provider)
        session.provider.request_options = self.config["request_options"]
        session.provider.reasoning_field = self.config["reasoning_field"]
        session.provider.max_retries = 0
        # Optional bounded auxiliary transport also releases cancelled preparation jobs.
        session.provider.recovery_policy = ("same_credential_deadline_v1"
            if (role == "action_work" and self.config.get("placement_review_deadline")
                or role == "action_task" and self.config.get("placement_preparation_deadline"))
            else "legacy_v1")
        session.provider.preserve_json_order = True
        options.update(max_tokens=self.config["prediction_tokens"],
            reasoning_effort=self.config["prediction_effort"],
            tool_choice=None if self.config.get("committed_structural_query") else "required" if (self.config.get("after_work_guarded") and
                {t["function"]["name"] for t in projected["tools"]} == {"finish_after_work"}) else
                "auto" if self.config["committed_native"] or self.config.get("committed_compute", False) else "required", stream=True)
        return super()._prepare(session, turn, projected, role, instruction, call_id, **options)

    def _drain(self, session):
        for job in list(self.jobs):
            if job.get("discarded") and job["future"].done():
                self._take(session, job)

    def after_tools(self, session, turn, reply):
        if self.worker and self.worker["actor_call_id"] == reply.model_call_id:
            self.worker["dispatched"] = session.last_action_step == turn.step

    def observe_effect(self, session, effect):
        pass  # Admission reads the exact policy-visible receipt in the next observation.
