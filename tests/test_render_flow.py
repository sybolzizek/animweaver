"""Integration through both real render workers, including the packaged server."""

# ruff: noqa: E402  -- select the installed package before importing the server

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
import wave

from PIL import Image

ROOT = Path(os.environ.get("ANIMWEAVER_TEST_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
from runtime import (
    film_export,
    film_project,
    render_io,
    scene_audit,
    scene_export,
    scene_package,
)
from server import Materials


def scene(work, duration=1):
    spec = dict(
        schema=1,
        width=47,
        height=39,
        duration=duration,
        groups=[],
        layers=[],
        background="bg.png",
    )
    return work.create(
        dict(kind="cutout_scene", width=47, height=39, duration=duration),
        {
            "scene.json": json.dumps(spec).encode(),
            "bg.png": Image.new("RGB", (47, 39), "red"),
        },
    )


class RenderTest(unittest.TestCase):
    def test_sample_bounds(self):
        for duration, fps, start, count in (
            (1.1, 24, 0, 27),
            (1.1, 24, 0.1, 24),
            (1.1, 24, 1.09, 1),
            (0.28, 25, 0, 7),  # 0.28 * 25 is 7.000000000000001.
            (1.000000000001, 24, 0, 25),
        ):
            with self.subTest(duration=duration, fps=fps, start=start):
                source = dict(duration=duration)
                shot = film_project.FilmShot(
                    key="A", scene="a" * 24, source_start=start
                )
                self.assertEqual(film_project._frames_for(source, shot, fps), count)
                shot.frames = count
                self.assertEqual(film_project._frames_for(source, shot, fps), count)
                shot.frames += 1
                with self.assertRaisesRegex(ValueError, "beyond scene"):
                    film_project._frames_for(source, shot, fps)
                shot.source_start = duration
                with self.assertRaisesRegex(ValueError, "starts outside"):
                    film_project._frames_for(source, shot, fps)

    def test_export_rejects_inconsistent_timing(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Materials(Path(folder))
            src = scene(work)
            recipe = film_project.FilmRecipe(shots=[dict(key="A", scene=src["id"])])
            film = film_project.build(work, recipe)
            with self.assertRaisesRegex(ValueError, "Film field 'frames' differs"):
                film_export.render(work, film | {"frames": 25}, "mismatch.mp4")
            spec = work.path(src["files"]["scene.json"])
            changed = json.loads(spec.read_text("utf-8")) | {"duration": 2}
            spec.write_text(json.dumps(changed), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Scene duration differs"):
                film_export.render(work, film, "mismatch.mp4")
            with self.assertRaisesRegex(ValueError, "Scene duration differs"):
                scene_export.render(work, src, "mismatch.mp4", None, 24)
            self.assertFalse(work.path("mismatch.mp4").exists())

    def test_partial_last_frame_survives_import_and_render(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Materials(Path(folder))
            src = scene(work, duration=1.1)
            recipe = film_project.FilmRecipe(
                shots=[dict(key="A", scene=src["id"])],
                events=[dict(shot="A", frame=26, kind="last")],
            )
            film = film_project.build(work, recipe)
            self.assertEqual(film["shots"][0]["source_end"], 1.1)
            self.assertEqual(film["events"][0]["global_frame"], 26)
            scene_package.export(work, film, "film.animweaver")
            target = Path(folder, "imported")
            target.mkdir()
            other = Materials(target)
            package = other.path("film.animweaver")
            package.write_bytes(work.path("film.animweaver").read_bytes())
            imported = scene_package.import_package(other, package.name)["project"]
            reused = scene_package.import_package(other, package.name)["receipt"]
            self.assertEqual(reused["imported"], 0)
            revised = film_project.revise(other, imported)
            self.assertEqual(revised["shots"], film["shots"])
            for result in (
                scene_export.render(other, other.load(src["id"]), "one.mp4", None, 24),
                film_export.render(other, revised, "film.mp4"),
            ):
                self.assertEqual((result["frames"], result["duration"]), (27, 27 / 24))
                count = subprocess.check_output(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        "stream=nb_frames",
                        "-of",
                        "csv=p=0",
                        str(other.path(result["path"])),
                    ]
                )
                self.assertEqual(int(count), 27)

    def test_worker_delivery(self):
        with tempfile.TemporaryDirectory() as folder:
            work = Materials(Path(folder))
            src = scene(work)
            with wave.open(str(work.path("tone.wav")), "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(16000))
            audio = film_project.register_audio(work, "tone.wav")
            recipe = film_project.FilmRecipe(
                fps=6,
                audio=audio["id"],
                shots=[
                    dict(key="A", scene=src["id"], frames=3, backend="three"),
                    dict(key="B", scene=src["id"], frames=3),
                ],
            )
            film = film_project.revise(work, film_project.build(work, recipe))
            self.assertEqual(film["shots"][0]["backend"], "three")
            self.assertEqual(
                scene_audit.audit(work, src, 6, 6, 3)["backend"], "canvas2d"
            )
            for module, record, args in [
                (scene_export, src, ("one.mp4", 6)),
                (film_export, film, ("both.mp4",)),
            ]:
                first = module.start(work, record, *args)
                deadline = time.monotonic() + 55
                while time.monotonic() < deadline:
                    state = module.status(work, first["id"])
                    if state["status"] not in ("queued", "running"):
                        break
                    time.sleep(0.15)
                self.assertEqual(state["status"], "completed", str(state))
                pid = int(
                    work.path(
                        f".reference-materials/{first['id']}/worker.pid"
                    ).read_text("ascii")
                )
                while render_io._worker_alive(pid) and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertFalse(render_io._worker_alive(pid))
                rendered = state["render"]
                self.assertEqual(
                    (rendered["width"], rendered["height"], rendered["frames"]),
                    (48, 40, 6),
                )
                self.assertEqual(module.start(work, record, *args)["id"], first["id"])
                output = work.path(args[0])
                streams = json.loads(
                    subprocess.check_output(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_streams",
                            "-of",
                            "json",
                            str(output),
                        ]
                    )
                )["streams"]
                self.assertEqual(int(streams[0]["nb_frames"]), 6)
                if module is film_export:
                    self.assertEqual(streams[1]["codec_name"], "aac")
                    self.assertEqual(
                        [row["backend"] for row in rendered["shots"]],
                        ["three", "canvas2d"],
                    )
                else:
                    self.assertEqual(rendered["backend"], "canvas2d")
