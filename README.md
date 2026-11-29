Audio Core Engine
=================

Audio Core Engine (ACE) is a Blender extension that turns sound into animation.
It listens to an audio file or a live input and translates what it hears into
values that drive geometry, materials, lights and the World, frame by frame,
without keyframes.

Overview
--------

- **Input**: audio files in any format Blender reads, or live sound from a
  device or network stream.
- **Analysis**: loudness, pitch, brightness, transients, stereo image and
  tempo (BPM, meter and the first downbeat), over the full spectrum or within
  chosen frequency bands, every measurement on 0..1.
- **Controllers**: Envelope, Running Total and Gate give values weight and
  turn them into events (hits, counts), fed by any node, in Geometry Nodes
  and in shaders.
- **Integration**: a set of node groups for the Geometry Nodes and shader
  editors, which also work nested inside your own groups. They are in the
  Add menu, in the search when you drag a link out of a socket, and copy and
  paste from one editor to the other.
- **Preview and bake**: listen to any part of the analysis during playback, or
  bake a file over the frame range into the .blend itself. A baked scene
  renders exactly what playback shows, even on a computer without ACE, and a
  Bake node placed after ACE nodes records exactly what playback computes.
- **Sound in Blender**: *Add to Sequencer* puts a file source in the Video
  Sequencer, lined up with what ACE measures, so playback has sound and a
  rendered video carries the soundtrack.
- **Live**: a live session plays every frame, never drops one and never loops,
  and can be recorded as a take to render the show later.

Requirements
------------

Blender 5.2 or later on Windows, macOS (Apple silicon) or Linux. All
dependencies ship with the extension; live input on Linux also needs the
PortAudio system library.

Installation
------------

In Blender, open *Edit > Preferences > Get Extensions*, choose *Install from
Disk* and select the zip for your platform.

Documentation
-------------

`ARCHITECTURE.md` describes the system design, `FUTURE.md` the roadmap.
