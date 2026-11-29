"""Blender handlers and timers that drive the ACE engine."""

import bpy
import numpy as np
import time
from ... import utils
from ..tasks.spectral import clear_spectrum_cache
from ..tasks.tempo import TempoService
from .common import _NUMBA_AVAILABLE, _preview_limiter_block_numba, persistent
from .engine import ACEAudioEngine
from .frontends import FrontendTracker
from .preview.router import PreviewRouter


@persistent
def _load_post_reset_engine(_dummy):
    ACEAudioEngine.shutdown_all_instances()
    _refresh_loaded_node_groups()
    ACEAudioEngine.ensure_instance(getattr(getattr(bpy, "context", None), "scene", None))


def hard_reset_engine(scene):
    """Manual reset: drop every engine, worker and cache, bring the nodes up to date, compile anew."""
    _load_post_reset_engine(None)
    clear_spectrum_cache()
    TempoService.clear_cache()
    engine = ACEAudioEngine.ensure_instance(scene)
    if engine.discover_scene_frontends(scene):
        engine.compile_scene_frontends(scene)
        engine.execute_next_frame(scene, force=True)
    return engine


def _refresh_loaded_node_groups():
    from ...nodes.geometry.factory import ACEDummyNodeFactory
    from ...nodes.shader.factory import ACEShaderNodeFactory

    for factory in (ACEDummyNodeFactory, ACEShaderNodeFactory):
        factory._NODES_CONTENT_HASH = ""
        try:
            factory.ensure_node_groups_exist()
        except Exception as exc:  # noqa: BLE001 boundary: a load must not fail on group refresh
            utils.log(f"ACE node group refresh after load failed ({factory.__name__}): {exc}", "ERROR")


def _build_groups_after_enable():
    """One-shot timer: the template groups, built once Blender data can be written.

    bpy.data is restricted while an add-on registers. Started with Blender, ACE builds them on
    the startup file's load_post; enabled or updated later, it would have none until a file
    loads, and Blender's search and Add > Group would offer no ACE node.
    """
    if utils.interface_locked():
        return 0.25  # a job owns the data
    _refresh_loaded_node_groups()
    return None


@persistent
def _undo_redo_invalidate_engine_caches(_dummy):
    for engine in ACEAudioEngine.iter_instances():
        with utils.logged_errors("handlers._undo_redo_invalidate_engine_caches"):
            engine.begin_undo_recovery(getattr(getattr(bpy, "context", None), "scene", None))


@persistent
def frame_change_handler(scene):
    """bpy.app.handlers.frame_change_pre: run one DSP frame for the current scene."""
    if scene is None:
        scene = getattr(getattr(bpy, "context", None), "scene", None)
    if scene is None:
        return
    engine = ACEAudioEngine.ensure_instance(scene)
    if not engine:
        return
    if engine._undo_recovery_active():
        return
    is_rendering = engine._is_rendering_job() or bool(engine.render_active)
    if engine._unsafe_for_handler_writes(scene):
        utils.log_throttled(
            "render_lock_interface",
            "Skipping ACE frame writes during render. Enable Render > Lock Interface for safe handler updates.",
            "WARNING",
            min_interval=5.0,
        )
        return
    if not engine.graphs and not utils.is_main_thread():
        return  # a job's thread writes values only: the compile waits for the main thread
    if not engine.graphs:
        now = time.time()
        if now < getattr(engine, "_bootstrap_retry_at", 0.0):
            engine.frame.execute_next_frame(scene, force=is_rendering)
            return
        try:
            frontends = engine.frontends.discover_scene_frontends(scene)
            if frontends:
                engine.compiler.compile_scene_frontends(scene)
                engine._bootstrap_fail_count = 0
                engine._bootstrap_retry_at = now + 0.25
            else:
                engine._bootstrap_retry_at = now + 0.25
        except Exception as e:
            fail_count = int(getattr(engine, "_bootstrap_fail_count", 0)) + 1
            engine._bootstrap_fail_count = fail_count
            engine._bootstrap_retry_at = now + min(2.0, 0.2 * (2 ** min(fail_count, 4)))
            utils.log_throttled("bootstrap_compile", f"Frame bootstrap compile failed: {e}", "ERROR", min_interval=2.0)
    engine.frame.execute_next_frame(scene, force=is_rendering)


@persistent
def frame_change_post_handler(scene, depsgraph=None):
    """bpy.app.handlers.frame_change_post: shader controllers read back; secondary frame evaluation during rendering."""
    if scene is None:
        scene = getattr(getattr(bpy, "context", None), "scene", None)
    if scene is None:
        return
    engine = ACEAudioEngine.get_instance(scene)
    if engine is not None and engine._undo_recovery_active():
        return
    if ACEAudioEngine._unsafe_for_handler_writes(scene):
        return  # a render's thread with the interface unlocked: the read-back writes the scene
    with utils.logged_errors("handlers.frame_change_post_handler#mirror"):
        # The depsgraph Blender passes: a render's own one during a render (nodes/shader/mirror.py).
        from ...nodes.shader.mirror import read_back

        read_back(scene, depsgraph)
    is_rendering = ACEAudioEngine._is_rendering_job() or bool(getattr(engine, "render_active", False))
    if not is_rendering:
        if engine is not None and depsgraph is not None and utils.is_main_thread() and getattr(scene, "audiocore", None):
            with utils.logged_errors("handlers.frame_change_post_handler#edits"):
                _note_scene_edits(engine, scene, depsgraph)  # an edit made while the timeline plays
        return
    frame_change_handler(scene)


def _render_notes(engine, scene) -> list:
    """What a render will not show exactly: file sources without a valid bake, live inputs."""
    notes = []
    frame_start = int(getattr(scene, "frame_start", 1) or 1)
    frame_end = int(getattr(scene, "frame_end", frame_start) or frame_start)
    for uid, graph in sorted(engine.graphs.items()):
        if not graph.output_attr_keys:
            continue
        ctx = getattr(graph, "source_context", None)
        name = str(getattr(ctx, "name", "") or uid)
        source_type = str(getattr(ctx, "source_type", "") or "").upper()
        if source_type == "LIVE":
            if not engine.bake.covers(graph, frame_start, frame_end):
                notes.append(f"'{name}' is a live input: its values render as 0. Record a take and use it to render it.")
        elif not engine.bake.covers(graph, frame_start, frame_end):
            notes.append(f"'{name}' is not baked: the render streams it, and may not match playback.")
    with utils.logged_errors("handlers._render_notes#controllers"):
        from ...nodes.geometry.controllers import controller_bakes

        objects = sorted({obj.name for obj, _modifier, _bake in controller_bakes(scene)})
        if objects:
            notes.append(
                f"Controllers on {', '.join(objects[:3])}{' and more' if len(objects) > 3 else ''} render exactly "
                "over a range rendered from its first frame, or on frames playback has cached."
            )
    with utils.logged_errors("handlers._render_notes#sequencer"):
        from .. import sequencer

        notes.extend(sequencer.render_notes(scene))
    return notes


def _apply_strip_mutes(engine, scene) -> None:
    """A render mixes ACE's strips in, so it unmutes those muted for a band preview; after it, they go back."""
    if not (utils.is_main_thread() or utils.on_locked_job_thread()):
        return
    with utils.logged_errors("handlers._apply_strip_mutes"):
        from .. import sequencer

        sequencer.apply_preview_mute(scene, engine)


@persistent
def animation_playback_post_handler(scene, *_args):
    """bpy.app.handlers.animation_playback_post: playback stopped, so a live session ends."""
    engine = ACEAudioEngine.get_instance(scene)
    if engine is not None and engine.live_session is not None:
        from ..live import stop as stop_live

        with utils.logged_errors("handlers.animation_playback_post_handler"):
            stop_live(engine, scene, stop_playback=False)


@persistent
def render_init_handler(scene):
    """bpy.app.handlers.render_init: start a render's bookkeeping, and say what won't render exactly."""
    engine = ACEAudioEngine.get_instance(scene)
    if engine is None:
        return
    engine.render_active = True
    engine.render_frames_done = set()
    _apply_strip_mutes(engine, scene)
    engine.render_notes = []
    with utils.logged_errors("handlers.render_init_handler"):
        engine.render_notes = _render_notes(engine, scene)
    for note in engine.render_notes:
        utils.log(f"Render: {note}", "WARNING", debug_active=True)  # always: no panel shows them


@persistent
def render_complete_handler(scene):
    """bpy.app.handlers.render_complete: the render job is over."""
    engine = ACEAudioEngine.get_instance(scene)
    if engine is not None:
        engine.render_active = False
        engine.render_frames_done = set()
        _apply_strip_mutes(engine, scene)


@persistent
def render_pre_handler(scene):
    """bpy.app.handlers.render_pre: compile and warm the DSP graph before rendering."""
    if scene is None:
        scene = getattr(getattr(bpy, "context", None), "scene", None)
    if scene is None:
        return
    engine = ACEAudioEngine.ensure_instance(scene)
    if engine is None:
        return
    if engine._unsafe_for_handler_writes(scene):
        utils.log_throttled(
            "render_lock_interface_pre",
            "Skipping ACE render bootstrap. Enable Render > Lock Interface for safe handler updates.",
            "WARNING",
            min_interval=5.0,
        )
        engine.diagnostics._mark_render_start(scene)
        return
    if not engine.graphs and utils.is_main_thread():
        try:
            if engine.frontends.discover_scene_frontends(scene):
                engine.compiler.compile_scene_frontends(scene)
        except Exception as e:
            utils.log_throttled("render_pre_compile", f"Render pre compile failed: {e}", "ERROR", min_interval=1.5)
    try:
        engine.frame.execute_next_frame(scene, force=True)
    except Exception as e:
        utils.log_throttled("render_pre_execute", f"Render pre execute failed: {e}", "ERROR", min_interval=1.5)
    with utils.logged_errors("handlers.render_pre_handler#simulations"):
        _step_simulations_to_render_frame(scene)
    engine.diagnostics._mark_render_start(scene)


def _scene_has_simulations(scene) -> bool:
    """True when an object of *scene* runs a Simulation Zone (a controller's or the user's)."""
    for obj in getattr(scene, "objects", []) or []:
        for modifier in getattr(obj, "modifiers", []) or []:
            if getattr(modifier, "type", "") != "NODES":
                continue
            for bake in getattr(modifier, "bakes", []) or []:
                if getattr(getattr(bake, "node", None), "bl_idname", "") == "GeometryNodeSimulationOutput":
                    return True
    return False


def _step_simulations_to_render_frame(scene) -> None:
    """Evaluate the view layer's depsgraph at the frame being rendered, after ACE wrote its values.

    A render simulates nothing: it reads the simulation cache, which only the view layer's
    depsgraph (the viewport's) fills, frame by frame. With the interface unlocked, the viewport
    follows the render's frames itself; locked, or in background mode, nothing does, and an
    uncached simulation would render frozen. Stepping it here gets every simulation, the
    controllers included, exact over a range rendered from its first frame, cached or not
    (probed on 5.2). It runs where writes are safe only: the main thread, or the render's thread
    while the interface is locked, as a Geometry Nodes bake job evaluates that depsgraph.
    """
    context = bpy.context
    if getattr(context, "scene", None) is not scene or not _scene_has_simulations(scene):
        return
    view_layer = getattr(context, "view_layer", None)
    if view_layer is not None:
        view_layer.update()  # the depsgraph sees the frame changed: no time tag, no notifier


@persistent
def render_post_handler(scene):
    """bpy.app.handlers.render_post: finalise engine state after a successful render."""
    engine = ACEAudioEngine.get_instance(scene)
    if engine is None:
        return
    engine.diagnostics._mark_render_complete(scene, cancelled=False)
    with utils.logged_errors("handlers.render_post_handler"):
        PreviewRouter._preview_monitor.clear()


@persistent
def render_cancel_handler(scene):
    """bpy.app.handlers.render_cancel: clean up engine state after a cancelled render."""
    engine = ACEAudioEngine.get_instance(scene)
    if engine is not None:
        engine.diagnostics._mark_render_complete(scene, cancelled=True)
        engine.render_active = False
        engine.render_frames_done = set()
        _apply_strip_mutes(engine, scene)
    render_post_handler(scene)


# ID types whose node tree is embedded: an edit of the tree arrives as an update of its owner too.
_EMBEDDED_TREE_OWNERS = frozenset({"Material", "World"})


def _original_id(update):
    update_id = getattr(update, "id", None)
    return getattr(update_id, "original", None) or update_id


def _id_type_name(id_block) -> str:
    identifier = getattr(getattr(id_block, "bl_rna", None), "identifier", "")
    return str(identifier or getattr(id_block, "bl_idname", "") or "")


def _note_scene_edits(engine, scene, depsgraph) -> None:
    """Mark the node trees *depsgraph* reports as changed, and recompile when the source strips change.

    Edits made while the timeline plays come with the frame change: Blender then evaluates them
    for the new frame and runs no depsgraph_update_post (probed on 5.2), so frame_change_post
    calls this too.
    """
    # Only the trees that changed are marked: a node-tree update, or a material's, a World's or
    # a light's (their embedded tree). Object updates mark nothing. Which trees an object uses
    # (its modifiers, their values, its material slots) is owner membership, compared on every
    # compile poll; and every proxy write re-evaluates the objects that read it, so their
    # updates are mostly ACE's own.
    seen_targets: set[int] = set()
    placed_trees: set[int] = set()
    for update in getattr(depsgraph, "updates", []):
        _id = _original_id(update)
        bl_idname = _id_type_name(_id)
        if bl_idname in {"GeometryNodeTree", "ShaderNodeTree"}:
            tree = _id
        elif bl_idname in _EMBEDDED_TREE_OWNERS or bl_idname.endswith("Light"):
            tree = getattr(_id, "node_tree", None) if _id is not None else None
        else:
            continue
        if tree is None:
            continue
        try:
            key = int(tree.as_pointer())
        except Exception as exc:
            utils.note_swallowed("handlers._note_scene_edits#pointer", exc)
            key = id(tree)
        if key in placed_trees:
            continue
        placed_trees.add(key)
        if not getattr(engine, "render_active", False):
            # A node from Blender's search or Add > Group is placed at once, and a Mode menu's
            # change shows or hides the inputs it uses: in any tree with an ACE node, a tree
            # holding only controllers included. Neither writes when nothing changed.
            with utils.logged_errors("handlers._note_scene_edits#placement"):
                from ...nodes import placement, source_menu

                placement.place_new_nodes(tree, scene)
                placement.sync_tree_mode_sockets(tree)
                source_menu.sync_tree(tree, scene)  # a source picked on a Source node
        if not FrontendTracker._tree_is_ace_managed(tree):
            continue
        seen_targets.add(key)
        engine.frontends.request_recompile(tree, verify_content=True)
    if any(_id_type_name(_original_id(update)) == "Scene" for update in getattr(depsgraph, "updates", [])):
        # A strip added, deleted or copied in the Sequencer: which sources ACE previews raw changes.
        # ACE's own mute writes leave the set as it is.
        with utils.logged_errors("handlers._note_scene_edits#sequencer"):
            from .. import sequencer

            if sequencer.tagged_source_ids(scene) != getattr(engine, "sequencer_source_ids", frozenset()):
                engine.frontends.request_recompile(None)
    ignored_links = getattr(engine, "ignored_links", None)
    if seen_targets and ignored_links:
        # Blender checks links again when a tree changes, which makes the ignored ones valid.
        with utils.logged_errors("handlers._note_scene_edits#ignored"):
            from ...nodes.link_rules import mark_ignored_links

            mark_ignored_links(ignored_links)


@persistent
def depsgraph_update_handler(scene, depsgraph):
    """bpy.app.handlers.depsgraph_update_post: react to node-tree edits in real time."""
    if not utils.is_main_thread():
        return  # edits are made on the main thread; a job's evaluation is not one
    engine = ACEAudioEngine.get_instance(scene)
    ace = getattr(scene, "audiocore", None)

    def _update_touches_ace_tree(update_id) -> bool:
        bl_idname = _id_type_name(update_id)
        if bl_idname in {"GeometryNodeTree", "ShaderNodeTree"}:
            return bool(FrontendTracker._tree_is_ace_managed(update_id))
        if bl_idname in _EMBEDDED_TREE_OWNERS or bl_idname.endswith("Light"):
            tree = getattr(update_id, "node_tree", None) if update_id is not None else None
            return bool(FrontendTracker._tree_is_ace_managed(tree))
        if bl_idname == "Object":
            obj = update_id
            for mod in getattr(obj, "modifiers", []) or []:
                tree_ref = getattr(mod, "node_group", None)
                if getattr(mod, "type", None) == "NODES" and FrontendTracker._tree_is_ace_managed(tree_ref):
                    return True
            for slot in getattr(obj, "material_slots", []) or []:
                material = getattr(slot, "material", None)
                tree = getattr(material, "node_tree", None) if material is not None else None
                if FrontendTracker._tree_is_ace_managed(tree):
                    return True
        return False

    if engine is not None and engine._undo_recovery_active():
        for update in getattr(depsgraph, "updates", []) or []:
            if _update_touches_ace_tree(_original_id(update)):
                with utils.logged_errors("handlers.depsgraph_update_handler"):
                    engine.frontends.request_recompile(None)
                break
        return

    if engine is not None:
        engine.diagnostics._consume_geometry_eval_updates(scene, depsgraph)
        # Probe file metadata early so the next compile has the native sample rate.
        _ace_data = ace
        for _src in getattr(_ace_data, "audio_sources", []):
            if getattr(_src, "source_type", "") == "FILE":
                _fp = getattr(_src, "filepath", "")
                if _fp and (
                    int(getattr(_src, "native_sample_rate", 0) or 0) <= 0
                    or float(getattr(_src, "duration", 0.0) or 0.0) <= 0.0
                ):
                    engine.probes._dispatch_async_probe(_fp)
    if ace is None:
        return

    engine = engine or ACEAudioEngine.ensure_instance(scene)
    if engine is None:
        return

    _note_scene_edits(engine, scene, depsgraph)
    with utils.logged_errors("handlers.depsgraph_update_handler#mirror"):
        from ...nodes.shader.mirror import read_back

        read_back(scene, depsgraph)  # an edit can change a shader controller's value: no write when it doesn't


def auto_compile_timer():
    """bpy.app.timers callback (0.25 s): compile dirty trees."""
    with utils.logged_errors("handlers.auto_compile_timer"):
        if utils.interface_locked():
            return 0.25  # a render or a bake owns the data: a timer must not write to it
        scene = getattr(getattr(bpy, "context", None), "scene", None)
        if scene is None:
            return 0.25
        ace = getattr(scene, "audiocore", None)
        if ace:
            engine = ACEAudioEngine.ensure_instance(scene)
            if engine._undo_recovery_active():
                return 0.25
            if engine._unsafe_for_handler_writes(scene):
                return 0.25
            compiled = engine.frontends._maybe_compile_dirty(scene)
            if compiled:
                engine.frame.execute_next_frame(scene, force=True)
    return 0.25


def _shm_drain_timer():
    """Periodic SHM drain called by bpy.app.timers every 2 seconds."""
    try:
        if utils.interface_locked():
            return 2.0
        scene = getattr(getattr(bpy, "context", None), "scene", None)
        engine = ACEAudioEngine.get_instance(scene) if scene is not None else None
        if engine is not None and engine.parallel.future_meta:
            if engine._undo_recovery_active():
                return 2.0
            # Only drain when the scene is NOT actively playing — during playback
            # execute_next_frame() handles all future draining every frame.
            if not engine._is_animation_playing():
                engine.parallel.poll(scene, current_frame=int(getattr(engine, "current_frame", 0)))
    except Exception as _exc:
        with utils.logged_errors("handlers._shm_drain_timer"):
            utils.log(
                f"[ACE-SHM] Drain timer error — completed futures may not be released "
                f"and shared memory may leak: {_exc!r}",
                "WARNING",
            )
    return 2.0


def _ace_handler_registered(handler_list, func) -> bool:
    target_name = getattr(func, "__qualname__", None)
    if target_name is None:
        return func in handler_list
    return any(getattr(h, "__qualname__", None) == target_name for h in handler_list)


def _ace_handler_remove_all(handler_list, func):
    target_name = getattr(func, "__qualname__", None)
    if target_name is None:
        to_remove = [h for h in handler_list if h is func]
    else:
        to_remove = [h for h in handler_list if getattr(h, "__qualname__", None) == target_name]
    for h in to_remove:
        with utils.logged_errors("handlers._ace_handler_remove_all"):
            handler_list.remove(h)


def register_handlers():
    """Register all ACE ``bpy.app.handlers`` and ``bpy.app.timers``."""
    # Trigger Numba JIT compilation at addon load time so the first preview frame
    # does not pay the cold-start compilation penalty (~50–200 ms).
    if _NUMBA_AVAILABLE:
        with utils.logged_errors("handlers.register_handlers"):
            _dummy = np.zeros((4, 2), dtype=np.float32)
            _preview_limiter_block_numba(_dummy, 0.891, 0.0001, 1.0)

    if not _ace_handler_registered(bpy.app.handlers.load_post, _load_post_reset_engine):
        bpy.app.handlers.load_post.append(_load_post_reset_engine)
    if not _ace_handler_registered(bpy.app.handlers.undo_post, _undo_redo_invalidate_engine_caches):
        bpy.app.handlers.undo_post.append(_undo_redo_invalidate_engine_caches)
    if not _ace_handler_registered(bpy.app.handlers.redo_post, _undo_redo_invalidate_engine_caches):
        bpy.app.handlers.redo_post.append(_undo_redo_invalidate_engine_caches)
    if not _ace_handler_registered(bpy.app.handlers.frame_change_pre, frame_change_handler):
        bpy.app.handlers.frame_change_pre.append(frame_change_handler)
    if not _ace_handler_registered(bpy.app.handlers.frame_change_post, frame_change_post_handler):
        bpy.app.handlers.frame_change_post.append(frame_change_post_handler)
    if not _ace_handler_registered(bpy.app.handlers.animation_playback_post, animation_playback_post_handler):
        bpy.app.handlers.animation_playback_post.append(animation_playback_post_handler)
    if not _ace_handler_registered(bpy.app.handlers.render_init, render_init_handler):
        bpy.app.handlers.render_init.append(render_init_handler)
    if not _ace_handler_registered(bpy.app.handlers.render_complete, render_complete_handler):
        bpy.app.handlers.render_complete.append(render_complete_handler)
    if not _ace_handler_registered(bpy.app.handlers.render_pre, render_pre_handler):
        bpy.app.handlers.render_pre.append(render_pre_handler)
    if not _ace_handler_registered(bpy.app.handlers.render_post, render_post_handler):
        bpy.app.handlers.render_post.append(render_post_handler)
    if not _ace_handler_registered(bpy.app.handlers.render_cancel, render_cancel_handler):
        bpy.app.handlers.render_cancel.append(render_cancel_handler)
    if not _ace_handler_registered(bpy.app.handlers.depsgraph_update_post, depsgraph_update_handler):
        bpy.app.handlers.depsgraph_update_post.append(depsgraph_update_handler)
    if not bpy.app.timers.is_registered(auto_compile_timer):
        bpy.app.timers.register(auto_compile_timer, first_interval=0.25, persistent=True)
    if not bpy.app.timers.is_registered(_shm_drain_timer):
        bpy.app.timers.register(_shm_drain_timer, first_interval=2.0, persistent=True)
    if not bpy.app.timers.is_registered(_build_groups_after_enable):
        bpy.app.timers.register(_build_groups_after_enable, first_interval=0.0, persistent=True)
    ACEAudioEngine.ensure_instance(getattr(getattr(bpy, "context", None), "scene", None))


def unregister_handlers():
    """Unregister all ACE ``bpy.app.handlers`` and ``bpy.app.timers``."""
    _ace_handler_remove_all(bpy.app.handlers.load_post, _load_post_reset_engine)
    _ace_handler_remove_all(bpy.app.handlers.undo_post, _undo_redo_invalidate_engine_caches)
    _ace_handler_remove_all(bpy.app.handlers.redo_post, _undo_redo_invalidate_engine_caches)
    _ace_handler_remove_all(bpy.app.handlers.frame_change_pre, frame_change_handler)
    _ace_handler_remove_all(bpy.app.handlers.frame_change_post, frame_change_post_handler)
    _ace_handler_remove_all(bpy.app.handlers.animation_playback_post, animation_playback_post_handler)
    _ace_handler_remove_all(bpy.app.handlers.render_init, render_init_handler)
    _ace_handler_remove_all(bpy.app.handlers.render_complete, render_complete_handler)
    _ace_handler_remove_all(bpy.app.handlers.render_pre, render_pre_handler)
    _ace_handler_remove_all(bpy.app.handlers.render_post, render_post_handler)
    _ace_handler_remove_all(bpy.app.handlers.render_cancel, render_cancel_handler)
    _ace_handler_remove_all(bpy.app.handlers.depsgraph_update_post, depsgraph_update_handler)
    if bpy.app.timers.is_registered(auto_compile_timer):
        bpy.app.timers.unregister(auto_compile_timer)
    if bpy.app.timers.is_registered(_shm_drain_timer):
        bpy.app.timers.unregister(_shm_drain_timer)
    if bpy.app.timers.is_registered(_build_groups_after_enable):
        bpy.app.timers.unregister(_build_groups_after_enable)

    ACEAudioEngine.shutdown_all_instances()
