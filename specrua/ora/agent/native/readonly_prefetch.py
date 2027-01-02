# Modified by the SpecRUA contributors for the LIBERO-Pro and RoboTwin release.
"""Background reads of one immutable public observation; no live runtime writes."""


import copy
import json
import shutil
import tempfile
import time
from concurrent.futures import Future
from pathlib import Path
from threading import Lock, Thread

from specrua.ora.agent.tools.compute import RestrictedComputeRuntime
from specrua.ora.agent.tools.tool_errors import ToolError

from .crowd_explore import _ReadOnlyGateway
from .gateway import NativeToolGateway
from .tool_arguments import _arguments


TOOLS = {"compute", "geometry_query"}
EXPLORER_TOOLS = TOOLS | {"vision_ground", "vision_segment"}


class ReadOnlyPrefetch:
    def __init__(self, gateway, calls, step, *, perception=False, after=None, grasp=False, placement=False):
        runtime = gateway.runtime
        while hasattr(runtime, "base"):
            runtime = runtime.base
        self.event_path = runtime.event_path
        self.artifact_root = runtime.artifact_root if perception else None
        runtime = copy.copy(runtime)
        snapshot = runtime._select_observation(step)
        control = dict(policy_state={"step": step}, observation_id=snapshot[3]["observation_id"])
        # Even route_current() must resolve to the frozen BEFORE observation.
        runtime._select_observation = lambda _: snapshot
        runtime._current = lambda: (control, snapshot[2], snapshot[3])
        allowed = {"grasp_plan"} if grasp else (EXPLORER_TOOLS if perception else TOOLS)
        runtime.allowed_tools = tuple(gateway.names & allowed)
        isolated = _ReadOnlyGateway(NativeToolGateway(runtime), set(runtime.allowed_tools),
                                    gateway.fixed_arguments)
        self.future = Future()
        self.imported = False

        def capture(results):
            events = runtime.event_path.read_text() if runtime.event_path.exists() else ""
            files = list(runtime.artifact_root.rglob("*")) if perception else []
            files = [p for p in files if p.is_file()]
            if sum(p.stat().st_size for p in files) > 32 * 1024 * 1024:
                raise ToolError("Speculative artifact budget exceeded", code="read_only_worker")
            artifacts = {p.relative_to(runtime.artifact_root): p.read_bytes() for p in files}
            return results, events, artifacts


        def run():
            try:
                if after is not None:
                    try:
                        after.result()
                    except Exception:
                        pass  # A failed predecessor must not drop this independent query.
                with tempfile.TemporaryDirectory(prefix="ora-action-read-") as directory:
                    runtime.event_path = Path(directory) / "events.jsonl"
                    if perception:
                        runtime.artifact_root = Path(directory) / "artifacts"
                        if grasp:
                            runtime.artifact_root = Path(directory) / self.artifact_root.relative_to(runtime.control_root.parent)
                            runtime.control_root = Path(directory) / "control"
                    runtime._compute_runtime = RestrictedComputeRuntime()
                    results = {}
                    try:
                        for call in calls:
                            try:
                                name, args = _arguments(call)
                            except (ValueError, TypeError, ToolError):
                                continue  # The normal dispatcher records malformed calls.
                            try:
                                if args.get("step", step) not in {None, step}:
                                    raise ToolError("Read belongs to another observation", code="read_only_worker")
                                if grasp and name == "grasp_plan":
                                    self._copy_target(runtime.artifact_root, args.get("target_ref"))
                                if placement and name == "vision_ground":
                                    from .robotwin_measurement import measurement
                                    isolated.classify_effect(name, args)
                                    results[self.key(name, args)] = measurement(runtime, args)
                                else:
                                    results[self.key(name, args)] = dict(isolated.execute(name, args))
                            except Exception as exc:
                                results[self.key(name, args)] = exc
                        results, events, artifacts = capture(results)
                    finally:
                        runtime._compute_runtime.close()
                self.finished_at = time.monotonic()
                self.future.set_result((results, events, artifacts))
            except BaseException as exc:
                self.finished_at = time.monotonic()
                self.future.set_exception(exc)

        Thread(target=run, name="action-read-prefetch", daemon=True).start()

    def _copy_target(self, destination, target_ref):
        from specrua.ora.agent.tools.grasp import (
            _resolve_segmented_target_root, _target_index_path, load_segmented_target,
        )

        try:
            _, mask, overlay = load_segmented_target(artifact_root=self.artifact_root, target_ref=target_ref)
            source = _resolve_segmented_target_root(artifact_root=self.artifact_root, target_ref=target_ref)
        except (TypeError, ValueError):
            return  # Let the native tool produce its structured invalid-reference refusal.
        paths = {source / "manifest.json", mask, overlay}
        index = _target_index_path(self.artifact_root, target_ref)
        if index.exists():
            paths.add(index)
        for path in paths:
            target = destination / path.relative_to(self.artifact_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)

    @staticmethod
    def key(name, arguments):
        return name, json.dumps(arguments, sort_keys=True, separators=(",", ":"))

    def state(self):
        if not self.future.done():
            return "pending"
        try:
            values = self.future.result()[0].values()
            failed = getattr(self, "import_error", None) or any(
                isinstance(v, Exception) or v.get("ok") is False or "error" in v for v in values)
            return "failed" if failed else "completed"
        except Exception:
            return "failed"

    def collect(self, gateway):
        # Only the main thread imports completed evidence; discarded jobs cannot alter a seal.
        results, events, artifacts = self.future.result()
        if self.imported:
            return _CompletedReads(gateway, results)
        self.import_artifacts(self.artifact_root, artifacts)
        if events:
            with self.event_path.open("a") as stream:
                stream.write(events)
        self.imported = True
        return _CompletedReads(gateway, results)

    @staticmethod
    def import_artifacts(root, artifacts):
        # Import only completed evidence, without replacing another query's artifacts.
        for relative, data in artifacts.items():
            target = root / relative
            if target.exists() and target.read_bytes() != data:
                raise ToolError("Speculative artifact collision", code="read_only_worker")
        for relative, data in artifacts.items():
            target = root / relative
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)


class SharedReadPrefetch:
    """Subscribe per query; main-thread collection imports each owner's artifacts once."""

    @staticmethod
    def key(observation, name, args, step):
        # Only saved-step tools accept these aliases. For grounding and compute,
        # even a current step is an extra argument that the runtime must reject.
        selected = args.get("step")
        if name in {"geometry_query", "vision_segment"} and (
                selected is None or (type(selected) is int and selected == step)):
            args = {**args, "step": step}
        return observation, *ReadOnlyPrefetch.key(name, args)

    def __init__(self, gateway, calls, step, registry, *, perception=False):
        runtime = gateway.runtime
        while hasattr(runtime, "base"):
            runtime = runtime.base
        observation = runtime._select_observation(step)[3]["observation_id"]
        self.entries, self.records = [], []
        for call in calls:
            try:
                name, args = _arguments(call)
            except (ValueError, TypeError, ToolError):
                continue  # The ordinary tool dispatcher pairs malformed calls with errors.
            key = self.key(observation, name, args, step)
            job = registry.get(key)
            if job is not None and job.state() == "failed":
                job = None
            reuse = job is not None
            if job is None:
                job = ReadOnlyPrefetch(gateway, [call], step, perception=perception,
                    after=self.entries[-1][1].future if self.entries else None)
                job.source_call_id = call["id"]
                registry[key] = job
            self.entries.append((ReadOnlyPrefetch.key(name, args), job))
            self.records.append(dict(call_id=call["id"], tool=name, arguments=args,
                observation_id=observation, execution_source_call_id=job.source_call_id, execution="reused" if reuse else "started",
                state=job.state()))
        self.future, self.lock = Future(), Lock()
        def ready(_=None):
            with self.lock:
                if not self.future.done() and all(j.future.done() for _, j in self.entries):
                    self.future.set_result(None)
        for _, job in self.entries:
            job.future.add_done_callback(ready)
        ready()

    def collect(self, gateway):
        results = {}
        for key, job in self.entries:
            try:
                completed = job.collect(gateway)
                results[key] = next(iter(completed.results.values()))
            except Exception as exc:
                # A failed shared query cannot discard this subscriber's other independent reads.
                job.import_error = exc
                results[key] = exc
        return _CompletedReads(gateway, results)


class _CompletedReads:
    def __init__(self, gateway, results):
        self.gateway, self.results = gateway, results

    def __getattr__(self, name):
        return getattr(self.gateway, name)

    def execute(self, name, arguments, **kwargs):
        self.gateway.classify_effect(name, arguments)
        result = self.results.get(ReadOnlyPrefetch.key(name, arguments))
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise ToolError("No completed speculative read", code="read_only_worker")
        return copy.deepcopy(result)
