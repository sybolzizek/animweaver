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
import film_project
import film_export
import scene_export
import scene_audit
import render_io
from server import Materials


def scene(work):
    spec = dict(
        schema=1,
        width=47,
        height=39,
        duration=1,
        groups=[],
        layers=[],
        background="bg.png",
    )
    return work.create(
        dict(kind="cutout_scene", width=47, height=39, duration=1),
        {
            "scene.json": json.dumps(spec).encode(),
            "bg.png": Image.new("RGB", (47, 39), "red"),
        },
    )


class RenderTest(unittest.TestCase):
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
