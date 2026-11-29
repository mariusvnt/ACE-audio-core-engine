# ACE: Future Work

Planned changes that aren't built yet, in the order they should be done. Nothing here describes current behaviour; [ARCHITECTURE.md](ARCHITECTURE.md) does.

1. [Source audio in Blender](#1-source-audio-in-blender): the Sequencer strip and the band preview
2. [Live output window](#2-live-output-window)
3. [Presets as assets](#3-presets-as-assets)
4. [Per-instance parameters](#4-per-instance-parameters), only if needed

The extension packaging, the reference-curve tests, the fixes and removals, the instance model (definitions, uses and shared signals), the time model (render, bake, live sessions, takes) and the core operator set (node roles, the four menus, 0..1 outputs, the controllers, the Downbeat and the beat-grid fit, ignored links) are built ([ARCHITECTURE.md](ARCHITECTURE.md) §13, §10, §8, §1 and §3; the time model in §3 and §8; the core set in §1, §3, §7 and §8). The reference curves of the nodes that remain must stay unchanged through the work below.

Open problems (they need a window, so they are checked by hand):

- **F12 render on an unbaked source.** It ran the frame handlers on the render thread, where ACE's main-thread guard stopped every write: nothing reached the render. ACE now writes there while the interface is locked (ARCHITECTURE.md §3, Jobs). To check: Render › Lock Interface on, render a few frames of a file source that isn't baked; the ACE values change from frame to frame and match playback, and the console shows no `[ACE ERROR]`. With Lock Interface off, ACE still writes nothing during the render.
- **ACE's Bake and the controllers.** The "crash" at the end of ACE's Bake was a freeze: it baked each controller zone in turn, synchronously, and each pass evaluated the whole view layer over the range (27 min for 6 zones over 3000 frames, closed as not responding). Bake now bakes the audio only. A render simulates nothing, it reads the view layer's simulation: with Lock Interface on, ACE now steps the view layer to each rendered frame (off, the viewport follows by itself). To check: Bake a file source in a scene with controllers (it ends in seconds); with nothing cached, F12-render the range from its first frame with Lock Interface on, then off: both match playback.
- **A native bake started from its button** (a Bake node's, or Bake in the Physics properties) runs the frame handlers on the job's thread, with the interface locked: ACE writes there now, and its timers wait. To check: bake from the button a few times; no crash, and the baked frames hold what playback shows.
- **A live session of 30 minutes** with a simulation zone: its memory with the simulation cache on and off, and that no frame is skipped.

Left from the time model:

- **Downstream Bake nodes** record what ACE streams, and ACE bakes nothing for them: Python can't tell whether a native bake holds data. If Blender exposes that one day, ACE could bake its sources when a Bake node is baked, and release them when it is deleted.
- **Takes** record device inputs only: UDP inputs, and MIDI and OSC once ACE reads them, come later.

Left from the core operator set:

- **The meter** finds no bar in a file that starts with silence, or in fewer than 12 beats; the Downbeat is then 0, and the grid isn't fitted.

## 1. Source audio in Blender

Two gaps between what ACE hears and what Blender plays. The preview fix comes first: it is small, and the Sequencer's muting rule (1.1) relies on previews playing the band they are wired to.

### 1.1 The source in the Sequencer

#### Why

ACE reads a file source itself, so Blender doesn't know about it: playback is silent unless an ACE preview plays, and a video rendered with FFmpeg has no soundtrack. Today the user adds the same file to the Video Sequencer by hand and has to line it up with the frame ACE reads it from.

#### The button

- A file source gets an **Add to Sequencer** button in *Audio Inputs*, under the File field. Live inputs get none: Blender can't play a device.
- It adds a sound strip for the source's file to the scene ACE runs on (`scene.sequence_editor_create()`, then `strips.new_sound(name, filepath, channel, frame_start)`), on the lowest channel that is free over the strip's length.
- The strip starts at `scene.frame_start`, where ACE reads sample 0 (`round((f - frame_start) * sr / fps)`, ARCHITECTURE.md §8), so what Blender plays at a frame is what ACE measures there.
- The strip carries `["ace_source_id"]` = the source's `stable_id`; ACE finds it by that tag, never by name or channel.
- While the strip exists, the button reads **Remove from Sequencer** and the panel names the strip and its channel.
- Kept in step by ACE: a new file path replaces the strip's sound; removing the source, or switching it to Live, removes its strip. A strip the user deletes stays deleted (the button comes back). A take's WAV is a file source, so it gets the button too.

#### Playback

- Blender plays the strip with the scene's audio, through its own device. The strip plays whether or not ACE previews anything.
- **Double audio.** A source with a strip is no longer previewed raw by ACE (the Group Output passthrough tap is skipped for it): Blender already plays it. A band preview (an Audio Preview node, or a band linked to the Group Output) still plays through ACE's monitor; while one is compiled in, ACE mutes its own strips (`strip.mute`, set at compile, restored when the preview goes), so the band is heard alone. A setting turns that muting off.
- **Sync.** With *Sync to Audio*, Blender drops frames to keep up with the sound. A dropped frame must count as playback for ACE, not as a seek, or every drop would replay the settle frames of stateful nodes (ARCHITECTURE.md §3, Time).

#### Render

- An FFmpeg video render with an audio codec mixes the scene's sound strips into the file, and *Render › Render Audio* writes the mixdown alone. ACE adds nothing to the render path: the strip is ordinary Blender data, saved in the .blend.
- When a scene has an ACE strip and the output is FFmpeg with no audio codec, the render note (printed before a render) says the video will be silent.

#### Open questions on the strip

- **A moved strip.** If the user slides or trims the strip, ACE still reads the file from `frame_start`, so sound and values part. Either ACE warns ("the strip starts at frame X, ACE reads from Y") with a *Snap Back* button, or ACE reads its start from the strip (`frame_start` and `frame_offset_start`). Reading it from the strip moves the file branch's seek, the bake store's identity and the Downbeat's scene seconds; the first version warns.
- Is muting the strips during a band preview the right default, or should both be heard?

#### To verify before building the strip

- A 5.2 FFmpeg render whose Sequencer holds only sound strips renders the 3D scene (sound strips aren't image strips) and muxes the audio, with *Post Processing › Sequencer* on and off.
- The scene's own strips play when the Sequencer editor of the workspace shows another scene (the 5.x sequencer scene).
- What ACE's runner sees when Blender drops frames under *Sync to Audio*: the frame step, and whether `_settle_after_seek` fires.
- Muting a strip at compile time sends no depsgraph update that triggers another compile.

#### Where the strip code goes

`core/sequencer.py` finds, adds, updates and removes the tagged strips. The operator goes in `ui/n_panel_operators.py`, the button in `ui/panel/panels.py`, the path and type hooks in `properties.py` (`_on_filepath_change`, `_on_source_type_change`), the passthrough skip in `graph_build._add_auto_preview_taps`.

### 1.2 Previewing a Frequency Splitter band

#### The bug

Previewing a splitter band always plays the lowest band, whichever output feeds the Audio Preview node, and the same with a band linked to the Group Output instead. The measurements are right; only the preview audio is wrong.

#### Cause

Read from the code, not reproduced yet. `FrameRunner._collect_graph_preview` (`core/engine/frame/runner.py`) takes the upstream chunk from `PreviewRouter._task_current_chunk_for_frame`, which returns the task's `_current_chunk`. `ACEAudioTask._tag_output_frame` (`core/tasks/base.py`) sets that to the *first* AudioChunk of the task's output tuple: for a splitter, band 0. The link's socket index is only used in the fallback `get_output(frame, sock_idx)`, which never runs once the splitter has run that frame. `PreviewSinkTask` then filters to that chunk's `band_hz_bounds`, so it plays the lowest band, cleanly.

#### Fix

- Ask the upstream task for the linked socket: `upstream_task.get_output(frame, sock_idx)`. Once the task ran this frame it returns that socket's cached output without evaluating again, so the shortcut buys nothing. Drop `_task_current_chunk_for_frame` from the preview path (the Source passthrough too, for one rule).
- **Tests:** a unit test with a three-band splitter whose middle band feeds a `PreviewSinkTask`: the chunk submitted to the preview worker has the middle band's bounds, for the Audio Preview node and for the Group Output tap. A smoke check on `sine_sweep`: the preview of the top band carries no energy below its lower edge.
- The reference curves don't move: the preview writes no values.

## 2. Live output window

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

## 3. Presets as assets

Ship ready-made setups as an asset library that a user drags in from the Asset Browser:

- Geometry Nodes groups: bass pulse scale, spectrum bars, beat flash, stereo sway, and a **Beat Clock**: it turns Scene Time, BPM and Downbeat (ARCHITECTURE.md §8, Tempo) into the phase and index of the beat, the bar and the phrase (4, 8 or 16 bars), a beat's phase being `(Seconds - Downbeat) * BPM / 60`.
- Materials: emission on level, hue on pitch.

Each preset is an ordinary user tree built from ACE nodes, so presets also exercise the instance model (ARCHITECTURE.md §1: nesting, reuse across objects). The asset library ships inside the extension and is registered when the extension loads.

## 4. Per-instance parameters

Uses of one ACE node share its sink names (ARCHITECTURE.md §1). Uses that compute different values, such as a group used twice with different band frequencies, are reported as conflicts on the node's settings in the Operators panel, and only one use reaches the sink. Different sources through the bundle already work in Geometry Nodes.

- **Geometry Nodes:** the bundle could carry a signal-key string that each ACE node extends with its operation and parameters (Value to String, Join Strings, possibly Hash Value), so Geometry Nodes computes the attribute names itself.
- **Shaders:** there are no string operations, so this would need generated copies of the groups.

Build this only if the conflict reports show a real need.

### Open questions

- Are different **parameters** per object needed (the same tree on several objects with different bands), or are different sources and different trees enough?
- Shaders: is a value per object (OBJECT attributes) ever needed, or is one global value per signal (View Layer, today) enough?
