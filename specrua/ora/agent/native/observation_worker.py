# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Run local observation reads while the actor streams its decision."""

import time

from specrua.ora.agent.memory.artifacts import decode_recoverable_artifact_marker
from .crowd_explore import CrowdExplore, EXPLORER


class ObservationWorker(CrowdExplore):
    def _prepare(self, session, turn, projected, role, instruction, call_id=None, **options):
        if role == "actor":
            stats = self.stream_stats

            def observe(event):
                for choice in event.get("choices", []):
                    text = choice.get("delta", {}).get(session.provider.reasoning_field)
                    if isinstance(text, str) and text:
                        stats.setdefault("first_reasoning_monotonic_ns", time.monotonic_ns())
                        stats["reasoning_chars"] += len(text)

            options.update(stream=True, stream_observer=observe)
        return super()._prepare(session, turn, projected, role, instruction, call_id, **options)

    def exchange(self, session, turn, projected, call_id, attempts):
        self.stream_stats = {"reasoning_chars": 0}
        try:
            return super().exchange(session, turn, projected, call_id, attempts)
        finally:
            self._event(session, turn, "action_lookahead_stream", actor_call_id=call_id,
                        reasoning_chars=self.stream_stats["reasoning_chars"], checks=0,
                        first_reasoning_monotonic_ns=self.stream_stats.get("first_reasoning_monotonic_ns"))

    def _pump(self, session, turn):
        if self.config["async_reads"] and self.active_actor and self.active_actor["future"].done():
            return
        for job in list(self.jobs):
            if job.get("discarded") and job["future"].done():
                self._take(session, job)
        super()._pump(session, turn)

    def _launch(self, session, turn, worker, *, projected=None):
        # Keep recent visual context locally; older images remain exactly retrievable.
        if projected is None:
            projected = worker["projected"]
        messages = projected["messages"]
        remaining = self.config["local_image_limit"]
        observation_index = projected.get("manifest", {}).get("observation_message_index")
        if projected.get("manifest", {}).get("schema") != "ora.observation-worker-input.v1":
            observation_index = None
        if observation_index is not None:
            # This exact published observation is the root of every early worker request.
            content = messages[observation_index]["content"]
            remaining -= sum(isinstance(b, dict) and b.get("type") == "image_url" for b in content)
            remaining = max(0, remaining)
        removed = 0
        for i in reversed(range(len(messages))):
            if i == observation_index:
                continue
            message = messages[i]
            content = message.get("content")
            if not isinstance(content, list):
                continue
            content = list(content)
            for j in reversed(range(len(content))):
                if content[j].get("type") != "image_url":
                    continue
                if remaining:
                    remaining -= 1
                    continue
                try:
                    decode_recoverable_artifact_marker(content[j - 1].get("text", "") if j else "")
                except ValueError:
                    continue
                content.pop(j)
                removed += 1
            messages[i] = {**message, "content": content}
        if removed:
            self._event(session, turn, "action_lookahead_image_window",
                        role=worker.get("role", "crowd_explorer"), externalized_images=removed)
        # Keep the assignment before its results instead of restarting it each round.
        instruction = worker.get("instruction", EXPLORER + worker["task"])
        if instruction:
            event = self._event(session, turn, "collaboration_instruction",
                                role=worker.get("role", "crowd_explorer"), instruction=instruction)
            messages.append({"role": "user", "content": instruction,
                             "_source_event_ids": [event["event_id"]]})
            worker["instruction"] = ""
        super()._launch(session, turn, worker, projected=projected)
