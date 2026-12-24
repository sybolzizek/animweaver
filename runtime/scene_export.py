"""Render a cutout scene through the bundled browser runtime."""

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from . import render_io


def _target(work, scene, output):
    if scene["kind"] != "cutout_scene":
        raise ValueError("Choose an editable cutout scene")
    path = work.path(output)
    suffix = path.suffix.lower()
    if suffix not in (".png", ".mp4") or path.is_relative_to(work.store):
        raise ValueError(
            "Choose a workspace .png or .mp4 path outside the material store"
        )
    if not path.parent.is_dir():
        raise ValueError("Output directory must exist")
    return path


def render(work, scene, output, time, fps, backend="auto"):
    path = _target(work, scene, output)
    suffix = path.suffix.lower()
    if path.exists():
        raise ValueError("Output directory must exist and output must be a new file")
    if backend not in ("auto", "canvas2d", "three"):
        raise ValueError("Render backend must be auto, canvas2d or three")
    node = shutil.which(os.environ.get("REFERENCE_NODE", "node"))
    if not node:
        raise ValueError("Install Node.js or set REFERENCE_NODE to the Node executable")
    if time is not None and (suffix == ".mp4" or not 0 <= time <= scene["duration"]):
        raise ValueError("time applies only to PNG, and must fit the scene duration")
    ffmpeg = (
        shutil.which(os.environ.get("REFERENCE_FFMPEG", "ffmpeg"))
        if suffix == ".mp4"
        else None
    )
    if suffix == ".mp4" and not ffmpeg:
        raise ValueError(
            "MP4 requires FFmpeg on PATH or via REFERENCE_FFMPEG; PNG does not require it"
        )

    script = Path(__file__).with_name("render-cutout.mjs")
    spec = render_io.scene_path(work, scene)
    with TemporaryDirectory(dir=path.parent, prefix=".cutout-render-") as tmp:
        directory = Path(tmp)
        stats = json.loads(
            render_io.run(
                [
                    node,
                    str(script),
                    str(spec),
                    str(directory),
                    suffix,
                    str(time or 0),
                    str(fps),
                    backend,
                ]
            )
        )
        staged = directory / "frame-000000.png"
        width, height = scene["width"], scene["height"]
        if ffmpeg:
            staged, width, height = render_io.encode(
                ffmpeg,
                directory,
                width=width,
                height=height,
                fps=fps,
                frames=stats["frames"],
            )
        render_io.publish(staged, path)
        files = {"image.png": path.read_bytes()} if suffix == ".png" else {}
    return work.create(
        dict(
            kind="cutout_scene_render",
            origin="rendered",
            parent=scene["id"],
            format=suffix[1:],
            path=work.rel(path),
            sha256=work.digest(path),
            width=width,
            height=height,
            backend=stats.pop("backend", backend),
            **stats,
        ),
        files,
    )


_KIND = "cutout_video_job"


def start(work, scene, output, fps, backend="auto"):
    path = _target(work, scene, output)
    if path.suffix.lower() != ".mp4":
        raise ValueError("Background export requires an MP4 path")
    record = work.create(
        {
            "kind": _KIND,
            "scene": scene["id"],
            "output": work.rel(path),
            "fps": fps,
            "backend": backend,
        }
    )
    return render_io.submit(work, record)


def status(work, id):
    return render_io.status(work, id, _KIND)


def run_job(work, id):
    def export(record):
        return render(
            work,
            work.load(record["scene"]),
            record["output"],
            None,
            record["fps"],
            record.get("backend", "canvas2d"),
        )

    return render_io.execute(work, id, _KIND, export)
