"""A file source's sound strip in the Video Sequencer: Blender plays and renders what ACE measures.

The strip starts at the scene's first frame, where ACE reads the file's sample 0
(ARCHITECTURE.md §8), and carries the source's stable id as ``strip["ace_source_id"]``:
ACE finds it by that tag, never by name or channel. A strip the user deletes stays
deleted. While a band preview is compiled in, ACE mutes its strips so the band is heard
alone, and flags each one it muted (``strip["ace_muted"]``): only those are unmuted
again, and none stays muted in a render.
"""

import math

from .. import utils

TAG = "ace_source_id"
MUTED_FLAG = "ace_muted"
_MAX_CHANNEL = 128


def _editor(scene):
    return getattr(scene, "sequence_editor", None) if scene is not None else None


def _tag(strip) -> str:
    try:
        return str(strip.get(TAG, "") or "")
    except Exception as exc:
        utils.note_swallowed("sequencer._tag", exc)
        return ""


def tagged_strips(scene) -> list:
    """Every strip ACE added, inside meta strips too."""
    editor = _editor(scene)
    if editor is None:
        return []
    return [strip for strip in editor.strips_all if _tag(strip)]


def strips_for_source(scene, uid: str) -> list:
    uid = str(uid or "")
    return [strip for strip in tagged_strips(scene) if uid and _tag(strip) == uid]


def strip_for_source(scene, uid: str):
    strips = strips_for_source(scene, uid)
    return strips[0] if strips else None


def tagged_source_ids(scene) -> frozenset:
    """The sources that have a strip: Blender plays them, so ACE previews none of them raw."""
    return frozenset(_tag(strip) for strip in tagged_strips(scene))


def content_start(strip) -> float:
    """The timeline frame where the strip's sound begins (``frame_start`` before Blender 5.x renamed it)."""
    return float(strip.content_start if hasattr(strip, "content_start") else strip.frame_start)


def _set_content_start(strip, frame: int) -> None:
    if hasattr(strip, "content_start"):
        strip.content_start = frame
    else:
        strip.frame_start = frame


def _scene_fps(scene) -> float:
    render = scene.render
    return float(render.fps) / max(float(render.fps_base), 1e-6)


def _span(strip) -> tuple:
    """The frames the strip covers on the timeline, its handles applied: [start, end)."""
    if hasattr(strip, "left_handle"):
        return int(strip.left_handle), int(strip.right_handle)
    return int(strip.frame_final_start), int(strip.frame_final_end)


def _overlaps(strip, start: int, end: int) -> bool:
    left, right = _span(strip)
    return left < end and start < right


def free_channel(strips, start: int, end: int, exclude=None, preferred=None) -> int:
    """The lowest channel with no strip over [start, end), *preferred* first when it is free.

    Blender lets a script put strips on top of each other, so ACE picks the channel itself.
    """
    taken = {int(s.channel) for s in strips if s is not exclude and _overlaps(s, start, end)}
    if preferred is not None and int(preferred) not in taken:
        return int(preferred)
    for channel in range(1, _MAX_CHANNEL + 1):
        if channel not in taken:
            return channel
    return _MAX_CHANNEL


def add_strip(scene, source, channel=None):
    """Add the source's sound strip at the scene's first frame; the strip, or None for no file."""
    filepath = str(getattr(source, "filepath", "") or "").strip()
    uid = str(getattr(source, "stable_id", "") or "")
    if not filepath or not uid or str(getattr(source, "source_type", "") or "").upper() != "FILE":
        return None
    utils.assert_main_thread("sequencer.add_strip")
    editor = _editor(scene) or scene.sequence_editor_create()
    start = int(scene.frame_start)
    duration = float(getattr(source, "duration", 0.0) or 0.0)
    length = max(int(math.ceil(duration * _scene_fps(scene) - 1e-6)), 1)
    top = list(editor.strips)
    strip = editor.strips.new_sound(
        str(getattr(source, "name", "") or "ACE Source"),
        filepath,
        free_channel(top, start, start + length, preferred=channel),
        start,
    )
    strip[TAG] = uid
    # The probed duration can be off by a frame, or unknown: place it again by its real length.
    final = free_channel(top, *_span(strip), exclude=strip, preferred=strip.channel)
    if final != int(strip.channel):
        strip.channel = final
    return strip


def _remove(scene, strip) -> None:
    parent = strip.parent_meta() if hasattr(strip, "parent_meta") else None
    container = parent.strips if parent is not None else _editor(scene).strips
    sound = getattr(strip, "sound", None)
    container.remove(strip)
    with utils.logged_errors("sequencer._remove"):
        if sound is not None and sound.users == 0:
            import bpy

            bpy.data.sounds.remove(sound)


def remove_strips(scene, uid: str) -> int:
    """Remove the source's strips; how many there were."""
    strips = strips_for_source(scene, uid)
    if strips:
        utils.assert_main_thread("sequencer.remove_strips")
    for strip in strips:
        _remove(scene, strip)
    return len(strips)


def replace_sound(scene, source):
    """After a new file path: the strip plays the new file, on its channel while that stays free."""
    uid = str(getattr(source, "stable_id", "") or "")
    strips = strips_for_source(scene, uid)
    if not strips:
        return None
    channel = int(strips[0].channel)
    remove_strips(scene, uid)
    return add_strip(scene, source, channel=channel)


def misalignment(strip, scene):
    """Why the strip's sound and ACE's values are apart, or None when they line up.

    ACE reads the file from the scene's first frame. Trimming either end of the strip keeps its
    sound in place; sliding the strip, or offsetting its sound, moves it.
    """
    expected = int(scene.frame_start)
    start = content_start(strip)
    offset = float(getattr(strip, "sound_offset", 0.0) or 0.0)
    if abs(start - expected) >= 1e-3:
        shown = int(start) if float(start).is_integer() else round(start, 2)
        return f"The strip starts at frame {shown}, ACE reads from frame {expected}"
    if abs(offset) >= 1e-6:
        return f"The strip's sound is offset by {offset:.3f} s, ACE reads from frame {expected}"
    return None


def snap_back(strip, scene) -> None:
    """Put the strip's sound back at the scene's first frame, on a channel free there."""
    utils.assert_main_thread("sequencer.snap_back")
    if hasattr(strip, "sound_offset"):
        strip.sound_offset = 0.0
    _set_content_start(strip, int(scene.frame_start))
    parent = strip.parent_meta() if hasattr(strip, "parent_meta") else None
    siblings = list(parent.strips if parent is not None else _editor(scene).strips)
    channel = free_channel(siblings, *_span(strip), exclude=strip, preferred=strip.channel)
    if channel != int(strip.channel):
        strip.channel = channel


def preview_mutes_strips(scene, engine) -> bool:
    """True while a preview plays through ACE's monitor, and the setting asks for the band alone."""
    if engine is None or bool(getattr(engine, "render_active", False)):
        return False  # a render mixes the strips into the video: never muted there
    settings = getattr(getattr(scene, "audiocore", None), "engine_settings", None)
    if not bool(getattr(settings, "ace_mute_strips_during_preview", True)):
        return False
    return any(getattr(graph, "preview_task_ids", None) for graph in getattr(engine, "graphs", {}).values())


def apply_preview_mute(scene, engine) -> None:
    """Mute ACE's strips while a band preview is compiled in; unmute those ACE muted otherwise."""
    strips = tagged_strips(scene)
    if not strips:
        return
    mute = preview_mutes_strips(scene, engine)
    for strip in strips:
        if mute:
            if not strip.mute:
                strip.mute = True
                strip[MUTED_FLAG] = True
        elif strip.get(MUTED_FLAG):
            strip.mute = False
            del strip[MUTED_FLAG]


def restore_all_mutes() -> None:
    """Unmute every strip ACE muted, in every scene: ACE is being disabled."""
    import bpy

    for scene in getattr(bpy.data, "scenes", []):
        for strip in tagged_strips(scene):
            with utils.logged_errors("sequencer.restore_all_mutes"):
                if strip.get(MUTED_FLAG):
                    strip.mute = False
                    del strip[MUTED_FLAG]


def render_notes(scene) -> list:
    """What a render of the scene's ACE strips will not do: a silent video, a strip out of place."""
    strips = tagged_strips(scene)
    if not strips:
        return []
    notes = []
    render = scene.render
    image = render.image_settings
    is_video = str(getattr(image, "media_type", "") or "") == "VIDEO" or str(getattr(image, "file_format", "") or "") == "FFMPEG"
    if is_video:
        if str(getattr(render.ffmpeg, "audio_codec", "NONE") or "NONE") == "NONE":
            notes.append("The scene has ACE sound strips, but the video has no audio codec: it will be silent. "
                         "Set one in Output > Encoding > Audio.")
        elif not bool(getattr(render, "use_sequencer", True)):
            notes.append("Post Processing > Sequencer is off: the video will be silent.")
    for strip in strips:
        moved = misalignment(strip, scene)
        if moved is not None:
            notes.append(f"Strip '{strip.name}': {moved}, so sound and values are apart. Snap Back fixes it.")
    return notes
