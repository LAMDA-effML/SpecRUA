import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

from specrua.ora.agent.native.readonly_prefetch import ReadOnlyPrefetch, SharedReadPrefetch


class SharedReadsTest(unittest.TestCase):
    def subscribe(self, name, *queries):
        runtime = SimpleNamespace(_select_observation=lambda step: (step, {}, None, {"observation_id": "obs"}))
        gateway = SimpleNamespace(runtime=runtime)
        registry = {}

        def pending(job, *args, **kwargs):
            job.future = Future()

        # Keep the first job pending so a fast refusal cannot mask an incorrect cache hit.
        with patch.object(ReadOnlyPrefetch, "__init__", pending):
            for i, arguments in enumerate(queries):
                call = {"id": str(i), "function": {"name": name, "arguments": arguments}}
                sub = SharedReadPrefetch(gateway, [call], 0, registry, perception=True)
                yield sub.records[0]["execution_source_call_id"]

    def test_grounding_does_not_accept_a_step(self):
        cup = {"camera": "agentview", "text": "cup"}
        with_step = dict(cup, step=0)
        for a, b in ((cup, with_step), (with_step, cup)):
            with self.subTest(first=a):
                self.assertEqual(list(self.subscribe("vision_ground", a, b, a)), ["0", "1", "0"])

    def test_compute_does_not_accept_a_step(self):
        args = {"expressions": "x = 1", "outputs": ["x"]}
        self.assertEqual(list(self.subscribe("compute", args, dict(args, step=None))), ["0", "1"])

    def test_saved_step_aliases_still_share_the_current_observation(self):
        for name in ("geometry_query", "vision_segment"):
            with self.subTest(name=name):
                owners = self.subscribe(name, {}, {"step": 0}, {"step": None}, {"step": 1})
                self.assertEqual(list(owners), ["0", "0", "0", "3"])
