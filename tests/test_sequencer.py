"""The source's Sequencer strip: placed by tag, muted only by ACE's own rule (core/sequencer.py)."""

import types
import unittest

import fake_bpy
from module_loader import load_module

fake_bpy.install()
sequencer = load_module("core.sequencer")


class _Strip(dict):
    def __init__(self, name, channel, start, length):
        super().__init__()
        self.name = name
        self.channel = channel
        self.content_start = float(start)
        self._length = length
        self.sound_offset = 0.0
        self.mute = False
        self.sound = types.SimpleNamespace(filepath="", users=1)

    @property
    def left_handle(self):
        return int(self.content_start)

    @property
    def right_handle(self):
        return int(self.content_start) + self._length

    def parent_meta(self):
        return None


class _Strips(list):
    def __init__(self, sound_length):
        super().__init__()
        self.sound_length = sound_length

    def new_sound(self, name, filepath, channel, frame_start):
        strip = _Strip(name, channel, frame_start, self.sound_length)
        strip.sound.filepath = filepath
        self.append(strip)
        return strip


class _Editor:
    def __init__(self, sound_length):
        self.strips = _Strips(sound_length)

    @property
    def strips_all(self):
        return list(self.strips)


def _scene(sound_length=48):
    scene = types.SimpleNamespace(
        frame_start=1,
        sequence_editor=None,
        render=types.SimpleNamespace(
            fps=24, fps_base=1.0, use_sequencer=True,
            image_settings=types.SimpleNamespace(media_type="VIDEO", file_format="FFMPEG"),
            ffmpeg=types.SimpleNamespace(audio_codec="AAC"),
        ),
        audiocore=types.SimpleNamespace(engine_settings=types.SimpleNamespace(ace_mute_strips_during_preview=True)),
    )

    def create():
        scene.sequence_editor = _Editor(sound_length)
        return scene.sequence_editor

    scene.sequence_editor_create = create
    return scene


def _source(uid="src1", duration=2.0, name="Song"):
    return types.SimpleNamespace(stable_id=uid, filepath="C:/a.wav", source_type="FILE", duration=duration, name=name)


def _engine(previewing):
    graph = types.SimpleNamespace(preview_task_ids=["p"] if previewing else [])
    return types.SimpleNamespace(graphs={"g": graph}, render_active=False)


class TestSequencer(unittest.TestCase):
    def test_added_strip_is_tagged_at_the_first_frame_on_a_free_channel(self):
        scene = _scene()
        scene.frame_start = 10
        first = sequencer.add_strip(scene, _source("a"))
        second = sequencer.add_strip(scene, _source("b"))
        self.assertEqual((first["ace_source_id"], first.content_start, first.channel), ("a", 10.0, 1))
        self.assertEqual(second.channel, 2)  # overlaps the first
        self.assertIs(sequencer.strip_for_source(scene, "b"), second)
        self.assertEqual(sequencer.tagged_source_ids(scene), frozenset({"a", "b"}))

    def test_a_live_source_or_no_file_adds_nothing(self):
        scene = _scene()
        live = _source()
        live.source_type = "LIVE"
        self.assertIsNone(sequencer.add_strip(scene, live))
        empty = _source()
        empty.filepath = ""
        self.assertIsNone(sequencer.add_strip(scene, empty))

    def test_strip_is_found_by_tag_not_by_name(self):
        scene = _scene()
        strip = sequencer.add_strip(scene, _source("a"))
        strip.name, strip.channel = "Renamed", 7
        self.assertIs(sequencer.strip_for_source(scene, "a"), strip)
        scene.sequence_editor.strips.new_sound("User's", "C:/b.wav", 1, 1)  # no tag
        self.assertEqual(sequencer.tagged_source_ids(scene), frozenset({"a"}))

    def test_a_longer_file_than_probed_moves_off_a_strip_it_would_cover(self):
        scene = _scene(sound_length=200)
        editor = scene.sequence_editor_create()
        editor.strips.new_sound("Later", "C:/b.wav", 1, 100)
        strip = sequencer.add_strip(scene, _source(duration=1.0))  # 24 frames probed, 200 real
        self.assertEqual(strip.channel, 2)

    def test_replace_keeps_the_channel(self):
        scene = _scene()
        strip = sequencer.add_strip(scene, _source("a"))
        strip.channel = 5
        source = _source("a")
        source.filepath = "C:/new.wav"
        new = sequencer.replace_sound(scene, source)
        self.assertEqual((new.channel, new.sound.filepath), (5, "C:/new.wav"))
        self.assertEqual(len(sequencer.strips_for_source(scene, "a")), 1)

    def test_preview_mutes_and_unmutes_only_what_ace_muted(self):
        scene = _scene()
        ace_strip = sequencer.add_strip(scene, _source("a"))
        user_muted = sequencer.add_strip(scene, _source("b"))
        user_muted.mute = True
        sequencer.apply_preview_mute(scene, _engine(previewing=True))
        self.assertTrue(ace_strip.mute and ace_strip.get("ace_muted"))
        self.assertNotIn("ace_muted", user_muted)
        sequencer.apply_preview_mute(scene, _engine(previewing=False))
        self.assertFalse(ace_strip.mute)
        self.assertNotIn("ace_muted", ace_strip)
        self.assertTrue(user_muted.mute)

    def test_no_mute_in_a_render_or_with_the_setting_off(self):
        scene = _scene()
        strip = sequencer.add_strip(scene, _source("a"))
        sequencer.apply_preview_mute(scene, _engine(previewing=True))
        rendering = _engine(previewing=True)
        rendering.render_active = True
        sequencer.apply_preview_mute(scene, rendering)
        self.assertFalse(strip.mute)
        scene.audiocore.engine_settings.ace_mute_strips_during_preview = False
        sequencer.apply_preview_mute(scene, _engine(previewing=True))
        self.assertFalse(strip.mute)

    def test_misalignment_ignores_trims_and_snap_back_fixes_a_slide(self):
        scene = _scene()
        strip = sequencer.add_strip(scene, _source("a"))
        self.assertIsNone(sequencer.misalignment(strip, scene))
        strip.content_start = 13.0
        self.assertIn("frame 13", sequencer.misalignment(strip, scene))
        sequencer.snap_back(strip, scene)
        self.assertIsNone(sequencer.misalignment(strip, scene))
        strip.sound_offset = 0.5
        self.assertIn("offset", sequencer.misalignment(strip, scene))

    def test_render_notes_say_when_the_video_is_silent(self):
        scene = _scene()
        self.assertEqual(sequencer.render_notes(scene), [])
        sequencer.add_strip(scene, _source("a"))
        self.assertEqual(sequencer.render_notes(scene), [])
        scene.render.ffmpeg.audio_codec = "NONE"
        self.assertIn("silent", sequencer.render_notes(scene)[0])
        scene.render.ffmpeg.audio_codec = "AAC"
        scene.render.use_sequencer = False
        self.assertIn("Sequencer is off", sequencer.render_notes(scene)[0])
        scene.render.image_settings = types.SimpleNamespace(media_type="IMAGE", file_format="PNG")
        self.assertEqual(sequencer.render_notes(scene), [])


if __name__ == "__main__":
    unittest.main()
