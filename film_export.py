"""Render frame-exact AnimWeaver film projects through the bundled browser runtime."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import render_io


def _target(work, project: dict, output: str):
    if project.get("kind") != "film_project":
        raise ValueError("Choose an editable film project")
    path = work.path(output)
    if path.suffix.lower() != ".mp4" or path.is_relative_to(work.store):
        raise ValueError("Choose a workspace .mp4 path outside the material store")
    if not path.parent.is_dir():
        raise ValueError("The film output directory must exist")
    return path


def render(work, project: dict, output: str) -> dict:
    path = _target(work, project, output)
    if path.exists():
        raise ValueError("Film output must be a new file")
    node = shutil.which(os.environ.get("REFERENCE_NODE", "node"))
    ffmpeg = shutil.which(os.environ.get("REFERENCE_FFMPEG", "ffmpeg"))
    if not node:
        raise ValueError("Install Node.js or set REFERENCE_NODE to the Node executable")
    if not ffmpeg:
        raise ValueError("Film export requires FFmpeg or REFERENCE_FFMPEG")

    film = json.loads(work.path(project["files"]["film.json"]).read_text("utf-8"))
    shots = []
    for shot in film["shots"]:
        scene = work.load(shot["scene"])
        if scene.get("kind") != "cutout_scene":
            raise ValueError(f"Film shot {shot['key']} no longer references a scene")
        shots.append(
            {
                **shot,
                "spec_file": str(work.path(scene["files"]["scene.json"])),
            }
        )
    audio = work.load(film["audio"]) if film.get("audio") else None
    audio_path = work.path(audio["files"]["audio.wav"]) if audio is not None else None

    script = Path(__file__).with_name("render-film.mjs")
    with TemporaryDirectory(dir=path.parent, prefix=".film-render-") as tmp:
        directory = Path(tmp)
        job = {
            "width": film["width"],
            "height": film["height"],
            "fps": film["fps"],
            "frames": film["frames"],
            "shots": shots,
        }
        job_file = directory / "job.json"
        job_file.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
        stats = json.loads(
            render_io.run([node, str(script), str(job_file), str(directory)])
        )
        staged, width, height = render_io.encode(
            ffmpeg,
            directory,
            width=film["width"],
            height=film["height"],
            fps=film["fps"],
            frames=film["frames"],
            audio=audio_path,
            film=True,
        )
        render_io.publish(staged, path)
    return work.create(
        dict(
            kind="film_render",
            origin="rendered",
            parent=project["id"],
            project=project["id"],
            format="mp4",
            path=work.rel(path),
            sha256=work.digest(path),
            width=width,
            height=height,
            audio=film.get("audio"),
            **stats,
        )
    )


_KIND = "film_video_job"


def start(work, project: dict, output: str) -> dict:
    path = _target(work, project, output)
    record = work.create(
        {
            "kind": _KIND,
            "project": project["id"],
            "output": work.rel(path),
        }
    )
    return render_io.submit(work, record)


def status(work, ref_id):
    return render_io.status(work, ref_id, _KIND)


def run_job(work, ref_id):
    def export(record):
        return render(
            work,
            work.load(record["project"]),
            record["output"],
        )

    return render_io.execute(work, ref_id, _KIND, export)
