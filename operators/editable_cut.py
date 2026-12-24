"""Assemble already conformed movie shots at exact frame boundaries in Blender VSE."""

from pathlib import Path


def assemble(scene, shots, folder, soundtrack, *, size, fps):
    """Map a consecutive zero-based cut list onto a one-based Blender timeline."""
    root = Path(folder).resolve()
    if scene.sequence_editor is not None and len(scene.sequence_editor.strips):
        raise ValueError("Start with an empty edit")
    if not shots or fps <= 0 or min(size) <= 0:
        raise ValueError("Invalid edit settings")
    total = 0
    for shot in shots:
        if shot["start"] != total or shot["length"] <= 0:
            raise ValueError("Gap or overlap in picture")
        total += shot["length"]
    for name in [soundtrack] + [s["file"] for s in shots]:
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    render = scene.render
    render.resolution_x, render.resolution_y = size
    render.resolution_percentage = 100
    render.fps = fps
    render.fps_base = 1
    render.use_sequencer = True
    scene.view_settings.view_transform = "Standard"
    scene.frame_start = 1
    scene.frame_end = total
    editor = scene.sequence_editor_create()
    for i, item in enumerate(shots):
        start = item["start"] + 1
        name = f"{i + 1:02d}  {item['label']}"
        strip = editor.strips.new_movie(name, str(root / item["file"]), 1, start)
        if strip.frame_final_duration != item["length"]:
            raise ValueError(f"Check input rate {name}")
        strip.select = False
        scene.timeline_markers.new(name, frame=start)
    track = editor.strips.new_sound("Mix", str(root / soundtrack), 2, 1)
    track.select = False
    if abs(track.frame_final_duration - total) > 1:
        raise ValueError("Sound duration mismatch")
    if hasattr(render.image_settings, "media_type"):
        render.image_settings.media_type = "VIDEO"
    render.image_settings.file_format = "FFMPEG"
    render.ffmpeg.format = "MPEG4"
    render.ffmpeg.codec = "H264"
    render.ffmpeg.audio_codec = "AAC"
    render.ffmpeg.audio_bitrate = 256
    render.ffmpeg.constant_rate_factor = "PERC_LOSSLESS"
    return editor
