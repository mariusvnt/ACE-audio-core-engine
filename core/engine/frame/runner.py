"""FrameRunner: evaluates every source graph for the current frame and commits the results."""

from dataclasses import dataclass, field
import time
from typing import Any, Dict, Optional
from .... import utils
from ...clock import Clock, Method, current_clock, method_for
from ...live import MAX_FRAME as LIVE_LAST_FRAME
from ...tasks.chunk import AudioChunk, SAMPLE_RATE
from ...tasks.preview import PreviewSinkTask
from ...tasks.source import SourceTask
from .block_size import BlockSizing
from .evaluation import GraphEvaluation
from ....vars import PREVIEW_KIND, writes_values


@dataclass
class _FrameContext:
    """Per-frame values shared by the FrameRunner steps."""

    fps: float
    delta_frames: float
    scheduler_mode: str
    timeslice_mode: str
    parallel_mode: str
    parallel_pool_ready: bool
    preview_allowed: bool
    preview_eval_due: bool
    preview_block_size: int
    preview_chunks: list = field(default_factory=list)
    geometry_proxy_names: set = field(default_factory=set)
    preview_pushed: bool = False
    clock: Clock = Clock.TIMELINE


class FrameRunner(BlockSizing, GraphEvaluation):
    """Per-frame execution: block sizing, graph evaluation, preview and sink writes."""

    # Attribute schema is synced via a dirty flag set on compile, not by frame polling.
    # The fallback interval applies only when the dirty set is missing (defensive).
    _ATTR_RESYNC_INTERVAL_FRAMES = 120
    _BLOCK_SIZE_HYSTERESIS_FRAMES = 2
    _BLOCK_SIZE_IMMEDIATE_DELTA = 1024

    def __init__(self, engine):
        self.engine = engine
        self._block_size_state: Dict[str, Dict[str, int]] = {}
        self._preview_last_chunk: Optional[AudioChunk] = None
        self._preview_last_eval_frame: int = -1
        self._preview_next_eval_ts: float = 0.0

    def execute_next_frame(self, scene, force: bool = False):
        """Evaluate all graphs for the current scene frame and write results to their sinks."""
        utils.assert_main_thread("execute_next_frame", job_thread_ok=True)
        started = time.perf_counter()
        clock = self._start_frame(scene, force)
        if clock is None:
            return
        fps, delta_frames = clock
        if self._sync_runtime_inputs(scene) and current_clock(self.engine) is not Clock.RENDER:
            # Freshly compiled this frame: give Geometry Nodes one clean cycle
            # with the new graph before values are pushed into it. A rendered frame
            # gets its values anyway: it is evaluated once.
            return
        ctx = self._frame_context(scene, fps, delta_frames)
        if ctx is None:
            return
        try:
            for _, graph in self.engine.graphs.items():
                self._run_graph(scene, graph, ctx)
            self._finish_preview(ctx)
        finally:
            if ctx.geometry_proxy_names:
                self.engine.diagnostics._mark_geometry_eval_pending(scene, proxy_names=ctx.geometry_proxy_names)
            self.engine.diagnostics._perf_finalize_frame(time.perf_counter() - started)

    def _start_frame(self, scene, force):
        """Apply the frame guards and advance the clock; None means skip this frame."""
        self.engine.scene_key = self.engine._scene_key(scene)
        if scene is not None:
            self.engine.scene_name = self.engine._scene_name(scene)
        if self.engine._undo_recovery_active():
            return
        if self.engine._unsafe_for_handler_writes(scene):
            utils.log_throttled(
                "render_lock_interface_execute",
                "Skipping ACE frame writes during render. Enable Render > Lock Interface for safe handler updates.",
                "WARNING",
                min_interval=5.0,
            )
            return
        # Flush async bake progress and completions. A bake runs on its own copy of the
        # tasks, so playback goes on meanwhile. A finished bake lays its store out and bakes
        # the controllers: main thread only, never on a job's.
        if utils.is_main_thread():
            self.engine.bake.flush_bake_results()
        scene_frame = getattr(scene, "frame_current", None)
        if scene_frame is None:
            scene_frame = self.engine.current_frame + 1
        frame_clock = current_clock(self.engine)
        if frame_clock is Clock.RENDER:
            # render_pre, frame_change_pre and frame_change_post all ask for the rendered
            # frame: it is computed once, so stateful nodes step once per frame.
            if int(scene_frame) in self.engine.render_frames_done:
                return
            self.engine.render_frames_done.add(int(scene_frame))
        elif frame_clock is Clock.LIVE and int(scene_frame) != int(self.engine.last_scene_frame):
            session = self.engine.live_session
            session.on_frame(int(scene_frame))
            if int(scene_frame) >= LIVE_LAST_FRAME:
                from ...live import stop as stop_live

                stop_live(self.engine, scene)  # the end of the longest range: stop cleanly

        prev_scene_frame = int(self.engine.last_scene_frame)
        if (
            (not force)
            and scene_frame == prev_scene_frame
            and not self.engine.frontends._pending_tree_ptr
            and not self.engine.frontends._pending_scene_rebuild
            and not self.engine.frontends._dirty_frontend_uids
        ):
            return

        try:
            delta_frames = float(int(scene_frame) - int(prev_scene_frame)) if prev_scene_frame >= 0 else 1.0
        except Exception as exc:
            utils.note_swallowed("runner.FrameRunner._start_frame", exc)
            delta_frames = 1.0
        if abs(delta_frames) <= 1e-9:
            delta_frames = 1.0
        self.engine._current_delta_frames = float(delta_frames)

        self.engine.current_frame = int(scene_frame)
        self.engine.last_scene_frame = int(scene_frame)

        fps = 24.0
        try:
            raw_fps = float(getattr(getattr(scene, "render", None), "fps", 24.0) or 24.0)
            fps_base = float(getattr(getattr(scene, "render", None), "fps_base", 1.0) or 1.0)
            if fps_base > 0.0:
                fps = raw_fps / fps_base
        except Exception as exc:
            utils.note_swallowed("runner.FrameRunner._start_frame#2", exc)
            fps = 24.0
        self.engine._current_scene_fps = max(float(fps), 1.0)
        return float(fps), float(delta_frames)

    def _sync_runtime_inputs(self, scene) -> bool:
        """Refresh driven split frequencies, flush probe results, run a pending compile."""
        with utils.logged_errors("runner.FrameRunner._sync_runtime_inputs#driven"):
            from ....nodes.split_freqs import refresh_driven_splits
            refresh_driven_splits(self.engine.graphs.values(), scene)
        if not utils.is_main_thread():
            # A job's thread (a render, a native bake) writes values only: the probes write the
            # sources, and a compile builds proxies and node groups, so they wait for the main thread.
            return False

        # Flush background probe results before the compile so native_sample_rate
        # is populated for any sources whose probe thread has just completed.
        with utils.logged_errors("runner.FrameRunner._sync_runtime_inputs#2"):
            ace = getattr(scene, "audiocore", None)
            sources = list(getattr(ace, "audio_sources", []) or []) if ace else []
            if self.engine.probes._flush_probe_updates(
                sources,
                scene=scene,
                preferred_tree_ptr=int(getattr(self.engine.compiler, "_compiled_tree_ptr", 0) or 0),
            ):
                pass  # recompile already requested inside _flush_probe_updates
            self.engine.probes.flush_source_tempo_detection_updates(sources)

        if self.engine.frontends._maybe_compile_dirty(scene):
            # Skip writes on the compile frame so Geometry Nodes evaluates the new graph once first.
            return True
        return False

    def _frame_context(self, scene, fps, delta_frames):
        """Modes, worker pool, preview timing and monitor state for this frame; None without a writer."""
        if not self.engine.writer:
            return
        scheduler_mode = self._scheduler_mode(scene)
        timeslice_mode = self._timeslice_mode(scene)
        parallel_mode = self.engine.parallel.mode(scene)
        parallel_pool_ready = False
        if parallel_mode == "processes_dsp":
            parallel_pool_ready = self.engine.parallel.ensure_pool(scene)
        elif self.engine.parallel.pool.executor is not None:
            self.engine.parallel.shutdown_pool()
        frame_clock = current_clock(self.engine)
        if frame_clock is Clock.RENDER or not self.engine._is_timeline_moving():
            # A rendered frame, or one set on its own (a jump, a script's frame_set, a native
            # bake stepping its frames), is computed here and now: worker values come a frame
            # or more late. Workers serve playback and scrubbing.
            parallel_mode = "off"
            parallel_pool_ready = False

        # Keep the preview feeder's drift-correction in sync with the scene fps.
        with utils.logged_errors("runner.FrameRunner._frame_context"):
            self.engine.preview._preview_monitor.update_scene_fps(fps)

        # A jump or a step back invalidates buffered monitor audio.
        with utils.logged_errors("runner.FrameRunner._frame_context#2"):
            if abs(delta_frames) > 2 or delta_frames < -0.5:
                self.engine.preview._preview_monitor.clear()

        self.engine.parallel.poll(scene, current_frame=int(self.engine.current_frame))
        preview_allowed = self.engine._is_animation_playing()
        preview_block_size = int(self.engine.preview._preview_block_size(scene))
        preview_sample_rate = int(max(self.engine.effective_sample_rate, SAMPLE_RATE, 1))
        _min_analysis_bs = 0
        for graph in self.engine.graphs.values():
            source_ctx = getattr(graph, "source_context", None)
            source_sr = int(getattr(source_ctx, "sample_rate", 0) or 0)
            if source_sr > 0:
                preview_sample_rate = max(preview_sample_rate, source_sr)
            _gbs = int(getattr(graph, "block_size", 0) or 0)
            if _gbs >= 64:
                _min_analysis_bs = _gbs if _min_analysis_bs == 0 else min(_min_analysis_bs, _gbs)
        with utils.logged_errors("runner.FrameRunner._frame_context#3"):
            self.engine.preview._preview_monitor.hint_block_size(_min_analysis_bs)
        preview_interval_s = max(
            float(preview_block_size) / float(max(preview_sample_rate, 1)),
            float(self.engine.preview._PREVIEW_MIN_INTERVAL_S),
        )
        now_ts = time.perf_counter()
        preview_eval_due = bool(
            preview_allowed
            and (
                self._preview_last_eval_frame < 0
                or now_ts >= float(self._preview_next_eval_ts)
            )
        )
        if preview_eval_due:
            self._preview_next_eval_ts = float(now_ts + preview_interval_s)
        preview_chunks: list[AudioChunk] = []
        geometry_proxy_names: set[str] = set()
        return _FrameContext(
            fps=fps,
            delta_frames=delta_frames,
            scheduler_mode=scheduler_mode,
            timeslice_mode=timeslice_mode,
            parallel_mode=parallel_mode,
            parallel_pool_ready=parallel_pool_ready,
            preview_allowed=preview_allowed,
            preview_eval_due=preview_eval_due,
            preview_block_size=preview_block_size,
            preview_chunks=preview_chunks,
            geometry_proxy_names=geometry_proxy_names,
            clock=frame_clock,
        )

    def _run_graph(self, scene, graph, ctx):
        """Size, evaluate and commit one source graph for this frame."""
        graph_key, source_tasks = self._prepare_graph(scene, graph, ctx)
        if not self._ensure_graph_outputs(graph, graph_key, ctx):
            return
        self._sync_graph_schema(graph, graph_key, ctx)
        if self._write_baked_results(graph, graph_key, ctx):
            if ctx.preview_eval_due and self._graph_previews(graph):
                # Every value is baked, but the preview is audio: its branch runs on its own.
                self._collect_graph_preview(graph, ctx)
            return
        source_type = str(getattr(getattr(graph, "source_context", None), "source_type", "") or "")
        if method_for(source_type, ctx.clock, baked=False) is Method.HOLD:
            # Nothing to compute a value from (a live input in a render): hold the outputs at 0.
            held = {key: self._zero_value_for_attr(key) for key in graph.output_attr_keys}
            self._commit_graph_results(graph, graph_key, held, ctx)
            return
        if not self._graph_sources_ready(graph, graph_key):
            return
        self._settle_after_seek(graph, ctx)
        results = self._compute_graph_results(scene, graph, graph_key, source_tasks, ctx)
        if ctx.preview_eval_due:
            # After the main evaluation, so FILE-source prefetch has the full
            # frame interval to fill.
            self._collect_graph_preview(graph, ctx)
        self._commit_graph_results(graph, graph_key, results, ctx)
        recorder = getattr(getattr(self.engine, "live_session", None), "recorder", None)
        if recorder is not None and ctx.clock is Clock.LIVE and source_type.upper() == "LIVE":
            recorder.on_frame(str(getattr(graph, "source_uid", "") or graph_key), int(self.engine.current_frame), results)

    def _prepare_graph(self, scene, graph, ctx):
        """Set the graph's modes, pick its source tasks and adjust its block size."""
        fps = ctx.fps
        delta_frames = ctx.delta_frames
        scheduler_mode = ctx.scheduler_mode
        timeslice_mode = ctx.timeslice_mode
        parallel_mode = ctx.parallel_mode
        if parallel_mode == "processes_dsp":
            self.engine.parallel.poll(scene, current_frame=int(self.engine.current_frame))
        graph.scheduler_mode = scheduler_mode
        graph.timeslice_mode = timeslice_mode
        graph_key = (
            getattr(graph, "source_uid", "")
            or getattr(getattr(graph, "source_context", None), "stable_id", "")
            or getattr(graph, "proxy_name", "")
        )
        if not graph_key:
            graph_key = f"graph:{id(graph)}"

        source_task_ids = list(getattr(graph, "source_task_ids", []) or [])
        if not source_task_ids:
            source_task_ids = [node_id for node_id, t in graph.tasks.items() if isinstance(t, SourceTask)]
            graph.source_task_ids = source_task_ids
        source_tasks = [
            graph.tasks.get(task_id)
            for task_id in source_task_ids
            if isinstance(graph.tasks.get(task_id), SourceTask)
        ]

        if source_tasks:
            graph_source = getattr(graph, "source_context", None)
            graph_source_uid = str(getattr(graph_source, "stable_id", "") or "")
            size_task = next(
                (
                    t
                    for t in source_tasks
                    if str(getattr(getattr(t, "source_context", None), "stable_id", "") or "") == graph_source_uid
                ),
                source_tasks[0],
            )
            source_ctx = graph_source or getattr(size_task, "source_context", None)
            source_type = str(getattr(source_ctx, "source_type", "") or "").upper()
            source_sr = int(
                getattr(source_ctx, "sample_rate", 0)
                or getattr(size_task, "sample_rate", 0)
                or self.engine.effective_sample_rate
                or SAMPLE_RATE
            )
            proposed_block_size = self._resolve_block_size(
                source_sr,
                fps,
                source_type=source_type,
                timeslice_mode=timeslice_mode,
                delta_frames=delta_frames,
            )
            new_block_size = self._stabilize_graph_block_size(
                graph_key=graph_key,
                current_size=int(getattr(graph, "block_size", 0) or 0),
                proposed_size=int(proposed_block_size),
                mode=timeslice_mode,
            )
            self.adjust_graph_block_size_for_task(size_task, new_block_size)

        # Legacy scheduler keeps source nodes hot even when disconnected.
        if scheduler_mode == "legacy":
            for source_task in source_tasks:
                try:
                    source_task.get_output(self.engine.current_frame, 0)
                except Exception as exc:
                    utils.note_swallowed("runner.FrameRunner._prepare_graph", exc)
                    continue
        return graph_key, source_tasks

    # Longest replay after a seek: a node that needs more is close, not exact, until baked.
    _SETTLE_CAP_S = 4.0

    def _settle_after_seek(self, graph, ctx):
        """After a seek, reset the stateful tasks and replay the frames before this one (ARCHITECTURE.md §3, Time).

        A task "seeks" when the last frame it computed is not the previous one: a jump, a
        rewind, or a new task started mid-timeline. The replay runs only the stateful tasks and
        what feeds them, writes nothing, and starts no earlier than the scene's first frame,
        where playback starts from fresh state too. A live input can't be replayed, and a task
        that never forgets (a running sum) is left as it is.

        A few frames skipped going forward (playback dropping frames under Sync to Audio) are
        caught up instead: when every such task last computed the same frame, and the gap is no
        longer than its settle, only the skipped frames run and nothing is reset. That is what
        playing every frame computes, for less than a settle.
        """
        source_ctx = getattr(graph, "source_context", None)
        if str(getattr(source_ctx, "source_type", "") or "").upper() == "LIVE":
            return
        frame = int(self.engine.current_frame)
        fps = float(ctx.fps)
        cap = int(self._SETTLE_CAP_S * max(fps, 1.0) + 0.999)
        frame_start = frame
        need = []
        lasts = set()
        longest = 0
        catch_up = True
        for node_id, task in graph.tasks.items():
            settle = task.settle_frames(fps)
            if settle is None or settle <= 0:
                continue
            last = int(getattr(task, "last_frame_processed", -1))
            frame_start = int(getattr(task, "scene_frame_start", frame) or frame)
            if last in (frame, frame - 1) or (last < 0 and frame <= frame_start):
                continue
            need.append(node_id)
            lasts.add(last)
            longest = max(longest, int(settle))
            catch_up = catch_up and 0 <= last < frame - 1 and frame - 1 - last <= min(int(settle), cap)
        if not need:
            return
        if catch_up and len(lasts) == 1:
            first = next(iter(lasts)) + 1
        else:
            first = max(frame_start, frame - min(longest, cap))
            for node_id in need:
                graph.tasks[node_id].reset_state()
        plan = self._graph_eval_plan_for_targets(graph, need)
        sources = [graph.tasks[node_id] for node_id in plan if isinstance(graph.tasks.get(node_id), SourceTask)]
        t0 = time.perf_counter()
        for source in sources:
            source.replaying = True
        try:
            for replay_frame in range(first, frame):
                self._evaluate_graph_plan_iterative(graph, replay_frame, plan)
        finally:
            for source in sources:
                source.replaying = False
        self.engine.diagnostics._perf_add("dsp", time.perf_counter() - t0)

    def _ensure_graph_outputs(self, graph, graph_key, ctx):
        """Resolve the proxy and output keys, recovering them when missing; False skips the graph."""
        geometry_proxy_names = ctx.geometry_proxy_names
        proxy = graph.get_proxy_object()
        if not proxy:
            source_proxy = getattr(getattr(graph, "source_context", None), "proxy_object_name", "")
            if source_proxy and source_proxy != getattr(graph, "proxy_name", ""):
                graph.proxy_name = source_proxy
                proxy = graph.get_proxy_object()
        if not graph.output_attr_keys:
            recovered: list[str] = []
            if self.engine.writer and self.engine.abstract_tree_ref:
                for node_id in graph.tasks.keys():
                    node = self.engine.abstract_tree_ref.nodes.get(node_id)
                    if not node:
                        continue
                    is_output_node = writes_values(node.category, node.type) or (node.category, node.type) == PREVIEW_KIND
                    if not is_output_node:
                        continue
                    for out in getattr(node, "outputs", []) or []:
                        if getattr(out, "data_type", "") in ("NodeSocketBundle", "BUNDLE", "BUNDLE_SOCKET"):
                            continue
                        key = f"{node_id}:{int(getattr(out, 'socket_idx', 0))}"
                        if key in self.engine.writer.output_defs:
                            recovered.append(key)
            if recovered:
                graph.output_attr_keys = sorted(set(recovered))
                graph.sink_bindings_by_attr = self.engine.sinks._resolve_sink_bindings_for_graph(
                    graph,
                    self.engine.abstract_tree_ref,
                    source_uid=str(getattr(graph, "source_uid", "") or ""),
                    proxy_name=str(getattr(graph, "proxy_name", "") or ""),
                    single_source_mode=bool(len(self.engine.graphs) <= 1),
                )
                self.engine.compiler._rebuild_graph_output_slot_specs(graph)
                if self.engine.abstract_tree_ref is not None:
                    self.engine.parallel.prepare_graph_ir(graph, self.engine.abstract_tree_ref)
                try:
                    t0 = time.perf_counter()
                    touched = self.engine.writer.ensure_sink_layout(graph, active_keys=set(graph.output_attr_keys))
                    self.engine.diagnostics._perf_add("proxy_write", time.perf_counter() - t0)
                    if isinstance(touched, set):
                        geometry_proxy_names.update({str(v) for v in touched if str(v)})
                except Exception as e:
                    utils.log_throttled(f"attr_ensure_recover:{graph_key}", f"Attribute ensure after recovery failed for '{graph_key}': {e}", "ERROR", min_interval=2.0)
                utils.log_throttled(
                    f"recover_keys:{graph_key}",
                    f"Recovered {len(graph.output_attr_keys)} output keys for source '{getattr(graph, 'source_uid', '')}'.",
                    "WARNING",
                    min_interval=1.5,
                )
            else:
                if graph.preview_task_ids or getattr(graph, "auto_preview_passthrough_specs", None):
                    return True  # only previews: nothing to write, but the audio still plays
                utils.log_throttled(
                    f"missing_keys:{graph_key}",
                    f"No output keys for source '{getattr(graph, 'source_uid', '')}'. Skipping write this frame.",
                    "WARNING",
                    min_interval=2.0,
                )
                return False
        return True

    def _sync_graph_schema(self, graph, graph_key, ctx):
        """Sync the sink layout after a compile (or on the fallback interval)."""
        geometry_proxy_names = ctx.geometry_proxy_names
        # Dirty-flag resync: sync immediately after compile, then fall back to
        # the interval only if the dirty set is somehow absent (defensive).
        schema_dirty = graph_key in self.engine._attr_schema_dirty
        if not schema_dirty:
            last_sync = self.engine._last_attr_sync_frame.get(graph_key, -10_000_000)
            schema_dirty = (self.engine.current_frame - last_sync) >= self._ATTR_RESYNC_INTERVAL_FRAMES
        if schema_dirty:
            try:
                t0 = time.perf_counter()
                touched = self.engine.writer.ensure_sink_layout(graph, active_keys=set(graph.output_attr_keys))
                self.engine.diagnostics._perf_add("proxy_write", time.perf_counter() - t0)
                if isinstance(touched, set):
                    geometry_proxy_names.update({str(v) for v in touched if str(v)})
            except Exception as e:
                utils.log_throttled(f"attr_ensure:{graph_key}", f"Attribute ensure failed for '{graph_key}': {e}", "ERROR", min_interval=2.0)
            self.engine._attr_schema_dirty.discard(graph_key)
            self.engine._last_attr_sync_frame[graph_key] = int(self.engine.current_frame)

    def _write_baked_results(self, graph, graph_key, ctx):
        """Baked outputs are in Blender data already: note their values; True when every output is.

        Blender reads them with no Python (core/bake_store.py), so nothing is written. The
        outputs not baked are computed and written as usual.
        """
        baked = getattr(graph, "baked_attr_keys", None)
        if not baked:
            return False
        values = self.engine.bake._get_baked_frame_results(graph, self.engine.current_frame)
        if values:
            self.engine.latest_values.update(values)
        return set(graph.output_attr_keys) <= set(baked)

    def _graph_sources_ready(self, graph, graph_key):
        """False while a live source is not ready or a file source failed."""
        live_source_task_ids = list(getattr(graph, "live_source_task_ids", []) or [])
        if not live_source_task_ids:
            live_source_task_ids = [
                node_id
                for node_id, t in graph.tasks.items()
                if isinstance(t, SourceTask) and str(getattr(getattr(t, "source_context", None), "source_type", "") or "").upper() == "LIVE"
            ]
            graph.live_source_task_ids = live_source_task_ids
        if any(
            not getattr(graph.tasks.get(task_id), "live_ready", True)
            for task_id in live_source_task_ids
            if isinstance(graph.tasks.get(task_id), SourceTask)
        ):
            return False
        file_source_task_ids = list(getattr(graph, "file_source_task_ids", []) or [])
        if not file_source_task_ids:
            file_source_task_ids = [
                node_id
                for node_id, t in graph.tasks.items()
                if isinstance(t, SourceTask) and str(getattr(getattr(t, "source_context", None), "source_type", "") or "").upper() == "FILE"
            ]
            graph.file_source_task_ids = file_source_task_ids
        file_tasks = [
            graph.tasks.get(task_id)
            for task_id in file_source_task_ids
            if isinstance(graph.tasks.get(task_id), SourceTask)
        ]
        if any(not getattr(t, "source_ready", True) for t in file_tasks):
            msg = next((getattr(t, "last_error", "") for t in file_tasks if getattr(t, "last_error", "")), "File source unavailable")
            utils.log_throttled(f"source_unready:{graph_key}", f"Skipping source '{graph_key}': {msg}", "ERROR", min_interval=2.0)
            return False
        return True

    def _compute_graph_results(self, scene, graph, graph_key, source_tasks, ctx):
        """Submit worker jobs and collect values: worker results where usable, local DSP otherwise."""
        parallel_mode = ctx.parallel_mode
        parallel_pool_ready = ctx.parallel_pool_ready
        parallel_graph_key = str(getattr(graph, "parallel_graph_uid", "") or graph_key)
        parallel_offload_graph = (
            parallel_mode == "processes_dsp"
            and bool(getattr(graph, "parallel_ir", {}))
            and bool(getattr(graph, "parallel_offload_attr_keys", []))
        )
        parallel_submit_enabled = (
            parallel_offload_graph
            and parallel_pool_ready
            and parallel_graph_key not in self.engine.parallel.disabled_sources
        )

        if parallel_submit_enabled and source_tasks:
            source_node_ids = list(
                dict(getattr(graph, "parallel_ir", {}) or {}).get("source_node_ids", ())
                or getattr(graph, "source_task_ids", ())
            )
            source_chunks_for_worker: Dict[str, Any] = {}
            for src_node_id in source_node_ids:
                source_task = graph.tasks.get(str(src_node_id))
                if not isinstance(source_task, SourceTask):
                    continue
                try:
                    src_chunk = source_task.get_output(self.engine.current_frame, 0)
                except Exception as exc:
                    utils.note_swallowed("runner.FrameRunner._compute_graph_results", exc)
                    src_chunk = None
                if hasattr(src_chunk, "mono") and hasattr(src_chunk, "sample_rate"):
                    source_chunks_for_worker[str(src_node_id)] = src_chunk
            if source_chunks_for_worker:
                shard_specs = list(getattr(graph, "parallel_output_shards", []) or [])
                if not shard_specs:
                    shard_specs = self.engine.parallel.shard_attr_keys(
                        list(getattr(graph, "parallel_offload_attr_keys", []) or [])
                    )
                    graph.parallel_output_shards = list(shard_specs)
                if not shard_specs:
                    parallel_submit_enabled = False
                else:
                    for shard_idx, shard_keys in enumerate(shard_specs):
                        if not shard_keys:
                            continue
                        self.engine.parallel.submit_graph_job(
                            scene=scene,
                            graph=graph,
                            graph_key=parallel_graph_key,
                            queue_key=f"{parallel_graph_key}:shard{int(shard_idx)}",
                            owner_graph_key=parallel_graph_key,
                            frame_index=int(self.engine.current_frame),
                            source_chunks=source_chunks_for_worker,
                            output_keys=list(shard_keys),
                            include_graph_ir=bool(parallel_graph_key in self.engine.parallel.ir_required),
                        )
            else:
                parallel_submit_enabled = False

        if parallel_offload_graph:
            # Stage B: asynchronous numeric DSP worker path (fresh -> stale -> zero).
            local_keys = list(getattr(graph, "parallel_local_attr_keys", []) or [])
            has_parallel_values = self.engine.parallel.has_usable_values(
                parallel_graph_key,
                int(self.engine.current_frame),
            )
            if not has_parallel_values or not parallel_submit_enabled:
                # Without usable worker values, offloaded outputs are computed locally.
                local_keys = list(
                    dict.fromkeys(
                        local_keys + list(getattr(graph, "parallel_offload_attr_keys", []) or [])
                    )
                )
            results = self._collect_graph_results_for_frame(graph, self.engine.current_frame, attr_keys=local_keys)
            if has_parallel_values and parallel_submit_enabled:
                parallel_values = self.engine.parallel.values_for_frame(
                    graph=graph,
                    graph_key=parallel_graph_key,
                    frame_index=int(self.engine.current_frame),
                )
                results.update(parallel_values)
        else:
            results = self._collect_graph_results_for_frame(graph, self.engine.current_frame)
        return results

    def _collect_graph_preview(self, graph, ctx):
        """Gather this graph's preview audio (passthrough chunks or preview sinks)."""
        preview_chunks = ctx.preview_chunks
        # Collect preview after the main graph/source evaluation so
        # FILE-source prefetch has the full frame interval to fill.
        self.engine.preview._start_preview_worker()  # idempotent
        manual_ids = getattr(graph, "manual_preview_task_ids", []) or []
        passthrough_specs = getattr(graph, "auto_preview_passthrough_specs", []) or []
        auto_ids = getattr(graph, "auto_preview_task_ids", []) or []
        preview_ids = manual_ids if manual_ids else (
            auto_ids or (getattr(graph, "preview_task_ids", []) or [])
        )
        if (not manual_ids) and passthrough_specs:
            # Each tap reads the socket it is linked to: a task that ran this frame returns its
            # cached output for it, and evaluating late gives the prefetcher time to fill.
            for src_task_id, src_sock_idx in passthrough_specs:
                src_task = graph.tasks.get(str(src_task_id))
                if not isinstance(src_task, SourceTask):
                    continue
                raw_chunk = self._preview_input(src_task, int(src_sock_idx), "runner.FrameRunner._collect_graph_preview")
                if raw_chunk is not None and self.engine.preview._chunk_is_unmasked_audio(raw_chunk):
                    # The whole frame of audio is pushed; the monitor's feeder paces it.
                    preview_chunks.append(raw_chunk)
        else:
            # Preview sink chains run on the preview thread.
            for task_id in preview_ids:
                preview_task = graph.tasks.get(task_id)
                if not isinstance(preview_task, PreviewSinkTask):
                    continue
                is_enabled_fn = getattr(preview_task, "is_enabled", None)
                if callable(is_enabled_fn) and not is_enabled_fn():
                    continue
                conn = getattr(preview_task, "inputs", {}).get(0)
                upstream_task = getattr(conn, "task", None) if conn is not None else None
                if upstream_task is None:
                    continue
                sock_idx = int(getattr(conn, "socket_index", 0) or 0)
                # The linked socket: a splitter's band, not the first chunk of its outputs.
                upstream_chunk = self._preview_input(upstream_task, sock_idx, "runner.FrameRunner._collect_graph_preview#2")
                if upstream_chunk is not None:
                    if self.engine.preview._submit_preview_work(preview_task, upstream_chunk):
                        # Worker owns the push; mark preview as active so
                        # the monitor is not cleared this frame.
                        ctx.preview_pushed = True

    @staticmethod
    def _graph_previews(graph) -> bool:
        """True when the graph has a preview sink or a passthrough tap."""
        return bool(
            getattr(graph, "preview_task_ids", None)
            or getattr(graph, "manual_preview_task_ids", None)
            or getattr(graph, "auto_preview_passthrough_specs", None)
        )

    def _preview_input(self, task, socket_idx: int, where: str):
        """The output of *task* on *socket_idx* for this frame; None when it fails."""
        try:
            t0 = time.perf_counter()
            value = task.get_output(self.engine.current_frame, int(socket_idx))
            self.engine.diagnostics._perf_add("preview", time.perf_counter() - t0)
            return value
        except Exception as exc:
            utils.note_swallowed(where, exc)
            return None

    def _commit_graph_results(self, graph, graph_key, results, ctx):
        geometry_proxy_names = ctx.geometry_proxy_names
        try:
            # Stage C (main thread only): commit numeric results into resolved sinks.
            t0 = time.perf_counter()
            baked = getattr(graph, "baked_attr_keys", None)
            if baked:
                results = {k: v for k, v in results.items() if k not in baked}
            self.engine.latest_values.update(results)
            touched = self.engine.writer.commit_results(graph, results, active_keys=set(graph.output_attr_keys))
            self.engine.diagnostics._perf_add("proxy_write", time.perf_counter() - t0)
            if isinstance(touched, set):
                geometry_proxy_names.update({str(v) for v in touched if str(v)})
        except Exception as e:
            utils.log_throttled(f"attr_write:{graph_key}", f"Attribute write failed for '{graph_key}': {e}", "ERROR", min_interval=2.0)

    def _finish_preview(self, ctx):
        """Mix and push the frame's preview audio, or clear the monitor."""
        preview_allowed = ctx.preview_allowed
        preview_eval_due = ctx.preview_eval_due
        preview_chunks = ctx.preview_chunks
        if preview_allowed:
            t0 = time.perf_counter()
            if preview_eval_due:
                mixed_preview = self.engine.preview._mix_preview_chunks(preview_chunks)
                self._preview_last_chunk = mixed_preview
                self._preview_last_eval_frame = int(self.engine.current_frame)
            else:
                mixed_preview = self._preview_last_chunk
            if mixed_preview is not None:
                with utils.logged_errors("runner.FrameRunner._finish_preview"):
                    self.engine.preview._preview_monitor.push_chunk(mixed_preview)
                    ctx.preview_pushed = True
            self.engine.diagnostics._perf_add("preview", time.perf_counter() - t0)
        else:
            self._preview_last_chunk = None
            self._preview_last_eval_frame = -1
            self._preview_next_eval_ts = 0.0

        if (not preview_allowed) or (not ctx.preview_pushed):
            with utils.logged_errors("runner.FrameRunner._finish_preview#2"):
                self.engine.preview._preview_monitor.clear()
