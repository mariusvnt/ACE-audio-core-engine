"""A preview fed by a splitter band plays that band, not the first one (FUTURE 1.2)."""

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
    router_mod = load_module("core.engine.preview.router") if np is not None else None
    base_mod = load_module("core.tasks.base") if np is not None else None
    delta_mod = load_module("core.tasks.delta") if np is not None else None
    preview_mod = load_module("core.tasks.preview") if np is not None else None
    chunk_mod = load_module("core.tasks.chunk") if np is not None else None
except Exception:
    runner_mod = None

FRAME = 7
MIDDLE_BAND = (200.0, 2000.0)


@unittest.skipIf(runner_mod is None or np is None, "numpy/engine modules unavailable in this environment")
class TestPreviewBand(unittest.TestCase):
    def _graph(self, preview_list):
        mono = (0.5 * np.sin(2.0 * np.pi * 440.0 * np.arange(2000) / 48000.0)).astype(np.float32)
        chunk = chunk_mod.AudioChunk(mono, np.stack([mono, mono]), 48000, lineage=("src",))

        class _Source(base_mod.ACEAudioTask):
            def process(self, inputs):
                return chunk

        source = _Source("src", {}, 2000)
        splitter = delta_mod.FrequencySplitterTask("split", {"in_1": MIDDLE_BAND[0], "in_2": MIDDLE_BAND[1]}, 2000)
        splitter.connect_input(0, source, 0)
        preview = preview_mod.PreviewSinkTask("prev", {"preview_enabled": True}, 256)
        preview.connect_input(0, splitter, 1)
        splitter.get_output(FRAME, 0)  # the frame's main evaluation ran the splitter
        graph = types.SimpleNamespace(
            manual_preview_task_ids=[],
            auto_preview_task_ids=[],
            auto_preview_passthrough_specs=[],
            preview_task_ids=[],
            tasks={"src": source, "split": splitter, "prev": preview},
        )
        setattr(graph, preview_list, ["prev"])
        return graph

    def _submitted(self, graph):
        submitted = []
        engine = types.SimpleNamespace(
            current_frame=FRAME,
            diagnostics=types.SimpleNamespace(_perf_add=lambda *_args: None),
            preview=types.SimpleNamespace(
                _start_preview_worker=lambda: None,
                _chunk_is_unmasked_audio=router_mod.PreviewRouter._chunk_is_unmasked_audio,
                _submit_preview_work=lambda task, chunk: submitted.append(chunk) or True,
            ),
        )
        runner = runner_mod.FrameRunner.__new__(runner_mod.FrameRunner)
        runner.engine = engine
        ctx = types.SimpleNamespace(preview_block_size=256, preview_chunks=[], preview_pushed=False)
        runner._collect_graph_preview(graph, ctx)
        self.assertTrue(ctx.preview_pushed)
        return submitted

    def test_audio_preview_node_plays_the_middle_band(self):
        submitted = self._submitted(self._graph("manual_preview_task_ids"))
        self.assertEqual(len(submitted), 1)
        self.assertEqual(tuple(submitted[0].band_hz_bounds), MIDDLE_BAND)

    def test_group_output_tap_plays_the_middle_band(self):
        submitted = self._submitted(self._graph("auto_preview_task_ids"))
        self.assertEqual(len(submitted), 1)
        self.assertEqual(tuple(submitted[0].band_hz_bounds), MIDDLE_BAND)


if __name__ == "__main__":
    unittest.main()
