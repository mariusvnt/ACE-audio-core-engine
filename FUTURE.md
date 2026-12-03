# ACE: Future Work

Planned changes that aren't built yet, in the order they should be done. Nothing here describes current behaviour; [ARCHITECTURE.md](ARCHITECTURE.md) does.

1. [Live output window](#1-live-output-window)
2. [Presets as assets](#2-presets-as-assets)
3. [Per-instance parameters](#3-per-instance-parameters), only if needed

The extension packaging, the reference-curve tests, the fixes and removals, the instance model (definitions, uses and shared signals), the time model (render, bake, live sessions, takes), the core operator set (node roles, the four menus, 0..1 outputs, the controllers, the Downbeat and the beat-grid fit, ignored links) and the source audio in Blender (the Sequencer strip, band previews, dropped frames caught up) are built ([ARCHITECTURE.md](ARCHITECTURE.md) §13, §10, §8, §1 and §3; the time model in §3 and §8; the core set in §1, §3, §7 and §8; the source audio in §3, §7 and §8). The reference curves of the nodes that remain must stay unchanged through the work below.

Open problems (they need a window, so they are checked by hand):

- **F12 render on an unbaked source.** It ran the frame handlers on the render thread, where ACE's main-thread guard stopped every write: nothing reached the render. ACE now writes there while the interface is locked (ARCHITECTURE.md §3, Jobs). To check: Render › Lock Interface on, render a few frames of a file source that isn't baked; the ACE values change from frame to frame and match playback, and the console shows no `[ACE ERROR]`. With Lock Interface off, ACE still writes nothing during the render.
- **ACE's Bake and the controllers.** The "crash" at the end of ACE's Bake was a freeze: it baked each controller zone in turn, synchronously, and each pass evaluated the whole view layer over the range (27 min for 6 zones over 3000 frames, closed as not responding). Bake now bakes the audio only. A render simulates nothing, it reads the view layer's simulation: with Lock Interface on, ACE now steps the view layer to each rendered frame (off, the viewport follows by itself). To check: Bake a file source in a scene with controllers (it ends in seconds); with nothing cached, F12-render the range from its first frame with Lock Interface on, then off: both match playback.
- **A native bake started from its button** (a Bake node's, or Bake in the Physics properties) runs the frame handlers on the job's thread, with the interface locked: ACE writes there now, and its timers wait. To check: bake from the button a few times; no crash, and the baked frames hold what playback shows.
- **A live session of 30 minutes** with a simulation zone: its memory with the simulation cache on and off, and that no frame is skipped.
- **The Sequencer strip.** Headless runs check the strip, its muting, and an FFmpeg render with its sound. To check in a window:
  - Audio Inputs › Source Settings: Add to Sequencer turns into Remove from Sequencer; slide the strip in the Sequencer and Snap Back appears with the warning.
  - Play with an Audio Preview node on a band: the band is heard alone, and the strip plays again once the preview is removed.
  - The strip plays while the workspace's Sequencer editor shows another scene (the 5.x sequencer scene).
  - Under *Sync to Audio*, a heavy scene dropping frames: Transient and Loudness in LUFS follow playback without the stutter of a replay (background Blender can't play, so dropped frames are only unit-tested).
  - An F12 animation render to FFmpeg with an audio codec, with Lock Interface on and off, while a band preview is compiled in: the video has the sound.

Performance (found 2026-12-03, not fixed):

- **Every frame change hashes every Geometry Nodes tree in the scene, even one without any ACE node.** It cost 15.5 ms per frame change (median, up to 31 ms), half a 30 fps budget, in a scene that doesn't use ACE.
  - **How it was measured:** a scene with one large Geometry Nodes modifier (a particle simulation of 27 trees, about 6 500 nodes and links) and no ACE node, with the modifier disabled. Blender 5.2, ACE 0.5.0. With ACE's handlers detached, a frame change took 0.02 ms. Called again on the same frame, the handler took 0.008 ms: the cost appears only when the frame changes.
  - **Where the time goes:** `frame_change_handler` → `FrameRunner._sync_runtime_inputs` → `FrontendTracker._maybe_compile_dirty`, which runs `discover_scene_frontends` on every frame before it checks whether anything is dirty. For each Geometry Nodes modifier, discovery first calls `_modifier_bindings` → `relevant_inputs` → `definition` → `tree_content_signature`. That walks and hashes every node, socket and link of the tree and of its groups. Only then does `_register` call `tree_uses_ace` and drop the tree. `tree_content_signature` takes 88% of the handler's time, with 27 tree signatures per frame. The 0.25 s bootstrap retry in `frame_change_handler` runs the same discovery when no graph is compiled.
  - **Fixes, cheapest first:**
    1. In `discover_scene_frontends`, call `tree_uses_ace` before `_modifier_bindings`, since bindings matter only for a tree that gets registered. A tree without ACE then costs a walk of its nodes, with no hashing (about 2.4 ms here).
    2. Don't discover on every frame. `_maybe_compile_dirty` needs discovery only when something is dirty or the set of frontends may have changed. Both come from edits, which `depsgraph_update_handler` already sees, so it can set a flag that the frame handler checks first.
    3. `definition()` hashes the whole tree on every call just to check its cache. Instead, it could mark a tree stale only when the depsgraph reports an update to it, and re-hash only stale trees.
  - **To check:** add a headless perf case with a large Geometry Nodes tree and no ACE node: a frame change with ACE's handlers stays within about 0.1 ms of one without them. Then check that a scene with ACE nodes still recompiles after an edit made during playback (commit 9fff188).

Left from the time model:

- **Downstream Bake nodes** record what ACE streams, and ACE bakes nothing for them: Python can't tell whether a native bake holds data. If Blender exposes that one day, ACE could bake its sources when a Bake node is baked, and release them when it is deleted.
- **Takes** record device inputs only: UDP inputs, and MIDI and OSC once ACE reads them, come later.

Left from the core operator set:

- **The meter** finds no bar in a file that starts with silence, or in fewer than 12 beats; the Downbeat is then 0, and the grid isn't fitted.

## 1. Live output window

### Why a live output window

Live visuals go to a projector or to a mixing tool (OBS, Resolume, projection mapping). Making a clean output from Blender by hand takes about ten steps that have to be redone every session: new window, rendered shading, camera view, overlays off, every panel hidden, fullscreen. One button does it.

The window is the output: the program that receives it captures the window. That adds no dependency to ACE, and ACE never copies frames from the GPU. A live session (ARCHITECTURE.md §3, Time) needs a 3D view that keeps redrawing anyway, and this window is that view.

### The window

- **Go Live** opens a new window on a dedicated "ACE Live" workspace that holds a single 3D view. ACE creates that workspace once, so your own workspaces stay untouched.
- **The view:**
  - it looks through the scene camera (or one you choose), fitted to the window, in rendered shading;
  - overlays, gizmos, header, tool header, toolbar, sidebar and asset shelf are all hidden;
  - the area outside the camera frame is black (passepartout fully opaque), so a display with a different shape gets clean letterboxing.
- **Fullscreen** on the monitor where the window opens.
- **Going live:** opening the window starts a live session (`core/live.py`), with the window's own Esc ending it.
- **Leaving:** Esc ends live. A timer notices if the window was closed some other way, and cleans up either way: the live session's `frame_end`, simulation range and caches, and the main window's 3D view shading are restored.
- **The readout** (fps, end-to-end latency, late ticks) is in the main window's side panel, never in the image.

### Getting the image out

- **Directly:** the window is fullscreen on a projector or a second display.
- **Through a capture program on the same machine:** OBS Window Capture or Display Capture. The operating system's compositor captures on the GPU. From OBS the image can go to a projector, a recording, Resolume, or out over NDI through OBS's own plugin.

### Limits

- the output size is the window size: the display resolution, or the scaling done by the capture program;
- no alpha channel, so no keying downstream;
- the window must not be minimized: Windows can capture a window hidden behind others, but not a minimized one;
- the image leaves the machine only through the capture program.

### To verify with a prototype

- **Capture:** OBS captures the fullscreen Blender window reliably, with Window Capture (Windows Graphics Capture method) and with Display Capture.
- **Clean frame:** no interface pixels anywhere, with the camera frame filling the window exactly.
- **Cost:** rendered shading in this window, with the main window's 3D views dropped to solid (the live session's option).

### Code

`ui/live_window.py` holds the operator, the workspace, and window setup and cleanup. The clock itself stays in `core/clock.py`.

## 2. Presets as assets

Ship ready-made setups as an asset library that a user drags in from the Asset Browser:

- Geometry Nodes groups: bass pulse scale, spectrum bars, beat flash, stereo sway, and a **Beat Clock**: it turns Scene Time, BPM and Downbeat (ARCHITECTURE.md §8, Tempo) into the phase and index of the beat, the bar and the phrase (4, 8 or 16 bars), a beat's phase being `(Seconds - Downbeat) * BPM / 60`.
- Materials: emission on level, hue on pitch.

Each preset is an ordinary user tree built from ACE nodes, so presets also exercise the instance model (ARCHITECTURE.md §1: nesting, reuse across objects). The asset library ships inside the extension and is registered when the extension loads.

## 3. Per-instance parameters

Uses of one ACE node share its sink names (ARCHITECTURE.md §1). Uses that compute different values, such as a group used twice with different band frequencies, are reported as conflicts on the node's settings in the Operators panel, and only one use reaches the sink. Different sources through the bundle already work in Geometry Nodes.

- **Geometry Nodes:** the bundle could carry a signal-key string that each ACE node extends with its operation and parameters (Value to String, Join Strings, possibly Hash Value), so Geometry Nodes computes the attribute names itself.
- **Shaders:** there are no string operations, so this would need generated copies of the groups.

Build this only if the conflict reports show a real need.

### Open questions

- Are different **parameters** per object needed (the same tree on several objects with different bands), or are different sources and different trees enough?
- Shaders: is a value per object (OBJECT attributes) ever needed, or is one global value per signal (View Layer, today) enough?
