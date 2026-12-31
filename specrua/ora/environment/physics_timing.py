"""Wall-clock spans of continuous simulator motion, for control-side logs."""

from __future__ import annotations

import json
import logging
import math
import os
import time
import uuid
from functools import wraps


CLOCK_OFFSET_NS = 0


def motion_clock_ns():
    return time.monotonic_ns() + CLOCK_OFFSET_NS


def timing_enabled():
    return os.environ.get("ORA_PHYSICS_STEP_TIMING", "1") != "0"


class StepTimer:
    """Keep the first and last native step edges of each executor phase."""

    def __init__(self, sim_clock, timestep=None):
        self.sim_clock = sim_clock
        self.timestep = timestep
        self.identity = uuid.uuid4().hex
        self.sequence = 0
        self.phase = None
        self.current = None
        self.sim_start = None
        self.segments = []
        self.error = None

    def _sim_time(self):
        try:
            value = float(self.sim_clock())
            if math.isfinite(value):
                return value
        except Exception:
            pass
        self.error = "physics_clock_unavailable"
        return None

    def call(self, step, *args, **kwargs):
        sim_before = self._sim_time()
        start = motion_clock_ns()
        try:
            result = step(*args, **kwargs)
        except BaseException:
            # The raising call can have advanced the world. Preserve the known
            # prefix up to its entry and flag the enclosing action as incomplete.
            self._finish(sim_before)
            self.error = "native_step_raised"
            raise
        end = motion_clock_ns()
        if self.current is None:
            self.sim_start = sim_before
            self.current = dict(phase=self.phase, first_step_start_ns=start,
                                physics_steps=0, delta_sim_time_s=None)
            self.segments.append(self.current)
        self.current["last_step_end_ns"] = end
        self.current["physics_steps"] += 1
        return result

    def _finish(self, sim_end):
        if self.current is None:
            return
        if sim_end is not None and self.sim_start is not None:
            delta = sim_end - self.sim_start
            self.current["delta_sim_time_s"] = delta
            if delta <= 0 or (self.timestep is not None and not math.isclose(
                delta, self.current["physics_steps"] * self.timestep,
                rel_tol=1e-8, abs_tol=1e-9,
            )):
                self.error = "physics_clock_mismatch"
        self.current = None

    def start_phase(self, name):
        if self.current is not None:
            self._finish(self._sim_time())
        self.phase = name

    def checkpoint(self):
        now = self._sim_time()
        self._finish(now)
        self.sequence += 1
        point = dict(identity=self.identity, sequence=self.sequence, sim_time_s=now,
                     segments=self.segments, error=self.error)
        self.phase = None
        self.error = None
        self.segments = []
        return point


def start_motion_phase(owner, name):
    timer = getattr(owner, "__dict__", {}).get("_physics_timer")
    if timer is not None:
        timer.start_phase(name)


def _valid_checkpoint(point):
    """Validate the worker reply before allowing it to participate in action accounting."""
    if not isinstance(point, dict) or not isinstance(point.get("identity"), str) or not point["identity"]:
        return False
    if type(point.get("sequence")) is not int or point["sequence"] < 1 or not isinstance(point.get("segments"), list):
        return False
    error = point["error"]
    if error is not None and not isinstance(error, str):
        return False

    def valid_clock(value):
        if value is None:
            return bool(error)
        return type(value) in (int, float) and math.isfinite(value)

    if not valid_clock(point["sim_time_s"]):
        return False
    for segment in point["segments"]:
        first = segment["first_step_start_ns"]
        last = segment["last_step_end_ns"]
        steps = segment["physics_steps"]
        phase = segment["phase"]
        if (type(first) is not int or type(last) is not int or last < first
                or type(steps) is not int or steps <= 0
                or (phase is not None and not isinstance(phase, str))
                or not valid_clock(segment["delta_sim_time_s"])):
            return False
    return True


def _coverage_error(before, after):
    if after["error"] or before["sim_time_s"] is None:
        return after["error"] or "physics_clock_unavailable"
    covered = sum(segment["delta_sim_time_s"] for segment in after["segments"])
    if not math.isclose(covered, after["sim_time_s"] - before["sim_time_s"],
                        rel_tol=1e-8, abs_tol=1e-9):
        return "physics_clock_mismatch"
    return None


class ActionTimingMixin:
    """Each interval belongs to the innermost action and is included in its ancestors."""

    def _take_motion_checkpoint(self):
        if not timing_enabled():
            return {"error": "disabled"}
        try:
            point = self._physics_snapshot()
            if not _valid_checkpoint(point):
                return {"error": "physics_clock_unavailable"}
            return point
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _cut_timing(self):
        stack = self.__dict__.setdefault("_physics_spans", [])
        after = self._take_motion_checkpoint()
        before = getattr(self, "_last_motion_checkpoint", None)
        self._last_motion_checkpoint = after
        if not stack:
            return

        segments = []
        if "identity" not in before or "identity" not in after:
            error = before.get("error") or after.get("error") or "physics_clock_unavailable"
        elif after["identity"] != before["identity"] or after["sequence"] != before["sequence"] + 1:
            # A lost reply, a replaced simulator or an extra drain breaks ownership.
            error = "physics_checkpoint_discontinuity"
        else:
            error = _coverage_error(before, after)
            owner = stack[-1]
            for item in after["segments"]:
                span_ns = item["last_step_end_ns"] - item["first_step_start_ns"]
                segments.append(dict(item, phase=item["phase"] or owner["action"],
                                     owner_action_id=owner["action_id"], motion_span_wall_s=span_ns / 1e9))
        for action in stack:
            action["segments"].extend(segments)
            if error:
                action.setdefault("reason", error)

    def _begin_timing(self, action, scope):
        self._cut_timing()
        stack = self._physics_spans
        stack.append(dict(action_id=action.get("action_id"), action=action.get("action"),
                          parent_action_id=stack[-1]["action_id"] if stack else None,
                          round_index=self.round_index, scope=scope, segments=[],
                          started_ns=motion_clock_ns()))

    def _end_timing(self):
        ended = motion_clock_ns()
        self._cut_timing()
        row = self._physics_spans.pop()
        segments = row["segments"]
        complete = "reason" not in row
        status = "measured"
        if not complete:
            status = "incomplete" if segments or row["reason"] in {
                "native_step_raised", "physics_clock_mismatch",
            } else "unavailable"
        span_ns = sum(s["last_step_end_ns"] - s["first_step_start_ns"] for s in segments)
        row.update(schema="ora.action-motion-timing.v1", timing_status=status,
                   action_wall_s=(ended - row.pop("started_ns")) / 1e9, action_end_monotonic_ns=ended,
                   first_step_start_ns=segments[0]["first_step_start_ns"] if complete and segments else None,
                   last_step_end_ns=segments[-1]["last_step_end_ns"] if complete and segments else None,
                   physics_steps=sum(s["physics_steps"] for s in segments) if complete else None,
                   delta_sim_time_s=sum((s["delta_sim_time_s"] for s in segments), 0.0) if complete else None,
                   motion_span_wall_s=span_ns / 1e9 if complete else None)
        path = self.output_root / "motion-timing.jsonl"
        try:
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        except OSError:
            logging.getLogger(__name__).exception("Unable to persist action timing to %s", path)

    def begin_action_sequence(self, action):
        self._begin_timing(action, "sequence")

    def end_action_sequence(self, action_id):
        if self._physics_spans[-1]["action_id"] != action_id:
            raise ValueError("motion timing sequence identity changed")
        self._end_timing()


def timed_action(execute):
    @wraps(execute)
    def wrapped(self, payload):
        # LIBERO can re-enter execute to translate an envelope with the same ID.
        stack = getattr(self, "_physics_spans", [])
        if stack and stack[-1]["action_id"] == payload.get("action_id"):
            return execute(self, payload)
        self._begin_timing(payload, "action")
        try:
            return execute(self, payload)
        finally:
            self._end_timing()
    return wrapped
