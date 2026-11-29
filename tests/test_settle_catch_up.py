"""Frames dropped in playback are caught up; a jump still resets and replays (ARCHITECTURE.md §3, Time)."""

import types
import unittest

import fake_bpy
from module_loader import load_module

try:
    import numpy as np
except Exception:
    np = None

try:
    fake_bpy.install()
    runner_mod = load_module("core.engine.frame.runner") if np is not None else None
    base_mod = load_module("core.tasks.base") if np is not None else None
except Exception:
    runner_mod = None

SETTLE = 10  # frames


@unittest.skipIf(runner_mod is None or np is None, "numpy/engine modules unavailable in this environment")
class TestSettleCatchUp(unittest.TestCase):
    def setUp(self):
        class _Counter(base_mod.ACEAudioTask):
            """Sums the frames it was fed: its state shows every frame it computed since a reset."""

            def __init__(self, *args):
                super().__init__(*args)
                self.fed = []
                self.resets = 0
                self.scene_frame_start = 1

            def process(self, inputs):
                self.fed.append(self._current_frame_request)
                return float(len(self.fed))

            def settle_frames(self, fps):
                return SETTLE

            def reset_state(self):
                self.resets += 1
                self.fed = []

        self.task = _Counter("stateful", {}, 256)
        self.graph = types.SimpleNamespace(
            source_context=types.SimpleNamespace(source_type="FILE"),
            tasks={"stateful": self.task},
            execution_order=["stateful"],
        )
        self.engine = types.SimpleNamespace(
            current_frame=1,
            diagnostics=types.SimpleNamespace(_perf_add=lambda *_a: None, _dsp_profile_add=lambda *_a: None),
        )
        self.runner = runner_mod.FrameRunner.__new__(runner_mod.FrameRunner)
        self.runner.engine = self.engine
        self.ctx = types.SimpleNamespace(fps=24.0)

    def _play(self, frames):
        for frame in frames:
            self.engine.current_frame = frame
            self.runner._settle_after_seek(self.graph, self.ctx)
            self.runner._evaluate_graph_plan_iterative(self.graph, frame, ["stateful"])

    def test_dropped_frames_are_caught_up_without_a_reset(self):
        self._play([1, 2, 5, 6])
        self.assertEqual(self.task.resets, 0)
        self.assertEqual(self.task.fed, [1, 2, 3, 4, 5, 6])

    def test_a_jump_resets_and_replays_the_settle(self):
        self._play([1, 2, 40])
        self.assertEqual(self.task.resets, 1)
        self.assertEqual(self.task.fed, list(range(40 - SETTLE, 41)))

    def test_a_gap_longer_than_the_settle_is_a_seek(self):
        self._play([1, 2, 2 + SETTLE + 2])
        self.assertEqual(self.task.resets, 1)

    def test_a_rewind_is_a_seek(self):
        self._play([1, 2, 3, 4, 2])
        self.assertEqual(self.task.resets, 1)
        self.assertEqual(self.task.fed, [1, 2])


if __name__ == "__main__":
    unittest.main()
