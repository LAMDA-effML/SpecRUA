# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Prepare during a committed action, then execute reads on its actual new frame."""

import copy
import json
import math
import mmap
import time

from specrua.ora.agent.contracts import PolicySessionError
from specrua.ora.agent.composition.schema_validation import ToolSurfaceError
from specrua.ora.agent.tools.tool_errors import ToolError
from .action_preparation import PHYSICAL, generation_schema, observation
from .placement_work import PlacementWork
from .tool_arguments import _arguments


def _placement_window(session, gate, grace):
    # The backend closes the root row after all of its child actions, before the next turn.
    path = session.run_root / 'native/motion-timing.jsonl'
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as log:
        start = log.rfind(b'\n', 0, len(log) - 1) + 1
        root = json.loads(log[start:])
    if (root['schema'] != 'ora.action-motion-timing.v1' or root['timing_status'] != 'measured'
            or root['parent_action_id'] is not None or root['action_id'] != session.last_action_id):
        raise ValueError('placement_root_motion_timing_unavailable')
    physical, wall = root['delta_sim_time_s'], root['motion_span_wall_s']
    if not all(type(t) in (int, float) and math.isfinite(t) and t >= 0 for t in (physical, wall)):
        raise ValueError('invalid_placement_motion_duration')
    # A new camera frame or same-frame read may arrive well after the final motion step.
    end_ns = root['last_step_end_ns'] if root['physics_steps'] else root['action_end_monotonic_ns']
    if type(end_ns) is not int or not 0 < end_ns / 1e9 <= gate:
        raise ValueError('invalid_placement_motion_end')
    end = end_ns / 1e9
    return dict(action_id=root['action_id'], delta_sim_time_s=physical, motion_span_wall_s=wall,
                motion_end_monotonic_s=end, gate_monotonic_s=gate,
                deadline_monotonic_s=end + (physical - wall) + grace)


def _wait_drafts(jobs, deadline, grace):
    for index, job in enumerate(jobs):
        job["future"].result(timeout=max(0., deadline - time.monotonic()))
        if job.get("finished_monotonic_s", 0.) > deadline:
            raise TimeoutError("placement_physical_deadline")


def _last_finish(jobs, key):
    return max(job[key] for job in jobs) if all(job.get(key) is not None for job in jobs) else None


class CommittedPlacementWork(PlacementWork):
    def exchange(self, session, turn, projected, call_id, attempts):
        from .tool_loop import _exchange

        self._bind(session)
        exchange = getattr(self, "exchange_with_reads", None)
        if exchange is None:
            reply = _exchange(session, turn, projected, call_id)
        else:
            sequence = session.call_sequence
            reply = exchange(session, turn, projected, call_id, attempts)
            attempts += session.call_sequence - sequence
        self._drain(session)
        if (turn.terminal_lifecycle or session.interrupted or attempts >= turn.call_limit
                or self.jobs or reply is None or reply.output_rejection
                or reply.finish_reason == 'length' or len(reply.calls) != 1):
            return reply
        try:
            name, args = _arguments(reply.calls[0])
            if name not in PHYSICAL or session.gateway.classify_effect(name, args) != 'mutation':
                return reply
            if self.config.get("robotwin_placement_geometry"):
                from .robotwin_placement_geometry import needs_old_preparation
                if not needs_old_preparation(self, session, turn, name):
                    return reply
            started = time.monotonic()
            wire = copy.copy(session.request_assembler).prepare(copy.deepcopy(projected)).wire
            first = copy.deepcopy(reply.calls[0]['function'])
            message = reply.assistant
            prior = (wire, first, message.get('reasoning_content') or message.get('reasoning')
                or message.get('content') or '', message.get('content') or '')
            source = self.prepare_work(prior, projected['manifest'])
            if source is None:
                self._event(session, turn, 'prepared_work_discarded',
                    reason='existing_current_pregrasp_continuation', actual_action_overlap=False)
                return reply
            source['manifest']['collaboration_main_call_id'] = call_id
            job = self._start(session, turn, {**source, 'tools': generation_schema(source['tools'])}, 'action_task', '')
            self.worker = dict(job=job, source=source, step=turn.step, actor_call_id=call_id,
                started=started, dispatched=False)
            self._event(session, turn, 'committed_work_started', actor_call_id=call_id,
                worker_call_id=job['prepared'][3], selected_action=first,
                preparation_overhead_s=time.monotonic()-started)
        except (ValueError, KeyError, TypeError, StopIteration, ToolError, ToolSurfaceError, PolicySessionError) as exc:
            self._event(session, turn, 'prepared_work_discarded', reason='preparation_unavailable: '+str(exc))
        return reply

    def parse_work(self, reply, source):
        if reply is None or reply.output_rejection or reply.finish_reason == 'length' or len(reply.calls) != 1:
            raise ValueError('missing_single_complete_worker_call')
        return _arguments(reply.calls[0])

    def before_project(self, session, turn, attempts):
        self._bind(session)
        self._drain(session)
        worker, self.worker = self.worker, None
        if worker is None:
            return
        job = worker['job']
        phase = getattr(self, 'phase_job', None)
        drafts = [job, phase] if phase is not None else [job]
        after = observation(dict(messages=session.messages))
        wait_started = time.monotonic()
        window = {}
        try:
            if (turn.step != worker['step']+1 or not worker['dispatched'] or turn.terminal_lifecycle
                    or after.get('terminal_lifecycle') or not self.matches_outcome(after)):
                raise ValueError('no_matching_incomplete_transition' if self.config.get('after_work_incomplete')
                                 else 'no_successful_matching_transition')
            grace = self.config['after_work_wait_ms'] / 1000
            if self.config.get('placement_physical_clock'):
                window['action_id'] = session.last_action_id
                window = _placement_window(session, wait_started, grace)
                deadline = window['deadline_monotonic_s']
                start = time.monotonic()
                window['future_wait_start_monotonic_s'] = start
                try:
                    _wait_drafts(drafts, deadline, grace)
                finally:
                    window['future_wait_end_monotonic_s'] = time.monotonic()
                    window['worker_finished_monotonic_s'] = _last_finish(drafts, 'finished_monotonic_s')
                # Slow simulation can make even an already-resolved future too late.
                if window['worker_finished_monotonic_s'] > deadline:
                    raise TimeoutError('placement_physical_deadline')
            else:
                edge = wait_started
                _wait_drafts(drafts, edge + grace, grace)
            reply = self._take(session, job)
            name, args = self.parse_work(reply, worker['source'])
        except Exception as exc:
            if job in self.jobs:
                self._cancel(job, force=True)
            self._event(session, turn, 'prepared_work_discarded', reason=type(exc).__name__+': '+str(exc),
                source_step=worker['step'], compilation_wait_s=time.monotonic() - wait_started, **window,
                actual_action_overlap=True)
            return
        self._event(session, turn, 'committed_work_ready', source_step=worker['step'],
            worker_call_id=reply.model_call_id, compilation_wait_s=time.monotonic() - wait_started,
            since_dispatch_s=time.monotonic() - worker['started'], **window)
        view = job['prepared'][0]
        view.last_action_step = session.last_action_step
        view.last_action_event_id = session.last_action_event_id
        view.last_actual_snapshot = session.last_actual_snapshot
        # The actor owns projection/cache transitions. Auxiliary work must not consume them.
        worker['source']['manifest']['collaboration_actual_observation_step'] = turn.step
        self.complete_work(session, turn, attempts, worker['source'], worker['started'],
            compiled=(view, reply, name, args), overlap=True)
