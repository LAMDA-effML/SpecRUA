# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""One post-observation placement deadline, including the private reads and verification."""
import copy
import time
from concurrent.futures import Future, wait
from threading import Event, Thread

from .crowd_explore import _ReadOnlyGateway
from .gateway import NativeToolGateway
from .readonly_prefetch import ReadOnlyPrefetch
from .robotwin_measurement import PlacementFrame, transfer_receiver


def placement_call(step, index, arg):
    return dict(id=f"placement-{step}-{index}", function=dict(name="vision_ground", arguments=arg))


def recheck_receiver(runtime, frozen, info):
    from .robotwin_placement_geometry import MEASUREMENT_ERRORS, select_state

    step, body = info["receiver_prior"]
    try:
        prior = info.get("prior_frame") or select_state(runtime, step)[1]
        current = ({"observation_id": info["observation"]}, *frozen[2:])
        before = PlacementFrame.read(runtime, prior, info["camera"])
        after = PlacementFrame.read(runtime, current, info["camera"])
        fresh = transfer_receiver(runtime, before, after, body, info["destination"])
    except MEASUREMENT_ERRORS:
        return None
    if fresh:
        info["prior_receiver_center"] = body["candidates"][0]["localization"]["center_xyz_m"]
    return fresh


class PlacementProbe:
    def __init__(self, gateway, step, args, existing, info, config, start):
        self.start = start
        self.receiver_artifacts = {}
        info["receiver_artifacts"] = self.receiver_artifacts
        self.budget = config.get("robotwin_placement_wait_ms", 2000) / 1000
        self.gated = False
        self.first_projection = False
        self.future = Future()
        self.jobs = []
        self.expired = Event()
        self.supplements = []
        self.supplement_s = 0.
        runtime = gateway.runtime
        while hasattr(runtime, "base"):
            runtime = runtime.base
        original = runtime
        runtime = copy.copy(original)
        frozen = info.get("verified_frame") or runtime._select_observation(step)
        runtime._select_observation = lambda _: frozen
        if step != info["step"] or frozen[3]["observation_id"] != info["observation"]:
            raise ValueError("stale_placement_snapshot")
        reader = _ReadOnlyGateway(NativeToolGateway(runtime), {"vision_ground"})
        self.read_count = 0

        def submit(indices):
            calls = [placement_call(step, i, args[i]) for i in indices]
            if calls:
                self.jobs.append(ReadOnlyPrefetch(reader, calls, step, perception=True, placement=True))
                self.read_count += len(calls)

        pending = [i for i, value in enumerate(existing) if value is None and args[i] is not None]
        if info.get("receiver_prior") and 1 in pending:
            if 0 in pending:
                submit([0])
                pending.remove(0)
            fresh = recheck_receiver(original, frozen, info)
            if fresh:
                # The transferred mask is complete. A second receiver view is unnecessary.
                existing[1:] = [fresh]
                del args[2:]
                pending = [i for i in pending if i == 0]
        # The other fixed view is relevant only if a selected receiver touches an edge.
        # Its cost, when necessary, is part of the original deadline.
        self.conditional = 2 in pending
        if self.conditional:
            pending.remove(2)
        for index in pending:
            submit([index])

        def join(job):
            return job.future.result()[0]

        def value(results, arg):
            result = results[ReadOnlyPrefetch.key("vision_ground", arg)]
            if isinstance(result, Exception):
                raise ValueError("placement_measurement_failed") from result
            return result

        def supplement(index, arg):
            if self.expired.is_set():
                raise ValueError("expired_placement_query")
            started = time.monotonic()
            try:
                call = placement_call(step, index, arg)
                job = ReadOnlyPrefetch(reader, [call], step, perception=True, placement=True)
                self.supplements.append(job)
                return value(join(job), arg)
            finally:
                self.supplement_s += time.monotonic() - started

        def other_view():
            return supplement(2, args[2])

        def other_held_view():
            if self.expired.is_set() or time.monotonic() >= self.start + self.budget:
                return None
            return supplement(3, dict(args[0], camera=info["other_camera"]))

        def verify():
            from .robotwin_placement_geometry import summarize

            results = {}
            for job in self.jobs:
                results.update(join(job))
            length = 2 if self.conditional else len(args)
            reads = [existing[i] or (args[i] and value(results, args[i])) for i in range(length)]
            self.verify_start = time.monotonic()
            return summarize(runtime, step, info, reads,
                             other_view=other_view if self.conditional else None,
                             other_held_view=other_held_view if info.get("other_camera") and args[0] else None)

        def run():
            if not self.future.set_running_or_notify_cancel():
                return
            try:
                result = verify()
            except BaseException as exc:
                self.finished = time.monotonic()
                self.future.set_exception(exc)
            else:
                self.finished = time.monotonic()
                self.future.set_result(result)

        Thread(target=run, name="placement-verify", daemon=True).start()

    def ready(self, owner, session, turn):
        """Wait at most once, within the observation budget and the Actor deadline."""
        if self.expired.is_set() or session.interrupted or self.future.cancelled():
            return False
        if self.gated:
            return self.future.done()
        self.gated = True
        entered = time.monotonic()
        already = self.future.done()
        cutoff = self.start + self.budget
        if getattr(turn, "request_deadline", None) is not None:
            cutoff = min(cutoff, turn.request_deadline)
        while not self.future.done() and not session.interrupted and not self.expired.is_set():
            left = cutoff - time.monotonic()
            if left <= 0:
                break
            wait([self.future], timeout=min(.05, left))
        done = self.future.done() and not self.future.cancelled()
        # Unrelated foreground work can leave a completed result ready without an extra wait.
        ready = (done and not session.interrupted and not self.expired.is_set()
                 and self.finished <= (entered if already else cutoff))
        self.first_projection = ready
        owner._event(session, turn, "robotwin_placement_geometry_gate", observation_id=turn.current_observation_id,
                     budget_s=self.budget, launched_s=self.start, entered_s=entered, cutoff_s=cutoff,
                     finished_s=self.finished if done else None, ready=ready, ready_at_entry=already,
                     wait_s=time.monotonic() - entered)
        return ready

    def timings(self):
        return dict(verify_s=self.finished - self.verify_start - self.supplement_s if hasattr(self, "verify_start") else None,
                    supplementary_reads=len(self.supplements), supplementary_read_s=self.supplement_s,
                    elapsed_s=self.finished - self.start, first_projection=self.first_projection)

    def collect(self, gateway):
        for job in self.jobs:
            job.collect(gateway)
        for job in self.supplements:
            job.collect(gateway)
        text, evidence = self.future.result()
        if self.receiver_artifacts:
            runtime = gateway.runtime
            while hasattr(runtime, "base"):
                runtime = runtime.base
            from specrua.ora.agent.evidence.trajectory import image_data_url
            from specrua.ora.agent.tools.grasp import _verify_artifact
            ReadOnlyPrefetch.import_artifacts(runtime.artifact_root, self.receiver_artifacts)
            self.preview_path = _verify_artifact(runtime.artifact_root, evidence["preview"])
            self.preview_url = image_data_url(self.preview_path)
        evidence.update(self.timings())
        return text, evidence
