"""The Engine Status latency is the mean main-thread time of the recent frames."""

import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from module_loader import load_module  # noqa: E402

import fake_bpy  # noqa: E402


class FrameTimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fake_bpy.install()
        cls.diag_mod = load_module("core.engine.diagnostics")

    def _frame(self, diag, now, total_s, source_s, write_s):
        diag._perf_add("source_read", source_s)
        diag._perf_add("proxy_write", write_s)
        with mock.patch.object(self.diag_mod.time, "perf_counter", return_value=now):
            diag._perf_finalize_frame(total_s)

    def test_every_frame_of_the_window_counts_and_older_ones_do_not(self):
        diag = self.diag_mod.EngineDiagnostics(types.SimpleNamespace())
        window = diag._FRAME_TIME_WINDOW_S
        with mock.patch.object(diag, "_perf_enabled", return_value=True):
            self._frame(diag, 100.0, 0.500, 0.100, 0.100)  # ages out
            self._frame(diag, 100.0 + window, 0.004, 0.001, 0.001)
            self._frame(diag, 100.5 + window, 0.008, 0.0, 0.003)
        with mock.patch.object(self.diag_mod.time, "perf_counter", return_value=101.0 + window):
            times = diag.get_frame_time_average()
        self.assertAlmostEqual(times["total_ms"], 6.0)
        self.assertAlmostEqual(times["source_ms"], 0.5)
        self.assertAlmostEqual(times["write_ms"], 2.0)
        with mock.patch.object(self.diag_mod.time, "perf_counter", return_value=200.0):
            self.assertIsNone(diag.get_frame_time_average())


if __name__ == "__main__":
    unittest.main()
