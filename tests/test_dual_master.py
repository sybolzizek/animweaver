"""Round-trip the cut points as well as the master, using small synthetic plates."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import wave

import numpy as np

from operators import dual_master


class MasterTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.args = dict(master=root/"Lossless.mkv", preview=root/"Edit.mp4",
                         mix=root/"Stereo.wav", starts=[0, 3, 7],
                         fps=24, size=(48, 24), count=8)
        self.frames = np.random.default_rng(79).integers(0, 256, (8,24,48,3), dtype=np.uint8)
        self.audio(16000)

    def audio(self, n):
        with wave.open(str(self.args["mix"]), "wb") as f:
            f.setparams((2, 2, 48000, n, "NONE", "not compressed"))
            f.writeframes(np.arange(n*2, dtype="<i2").tobytes())

    def test_preflight(self):
        for marks in ([], [2,3], [0,2,2], [0,1,8], [0,4,3]):
            with self.assertRaises(ValueError):
                dual_master.write(self.frames, **dict(self.args, starts=marks))
        self.audio(15999)
        with self.assertRaises(ValueError):
            dual_master.write(self.frames, **self.args)
        self.assertFalse(self.args["master"].exists())
        self.assertFalse(self.args["preview"].exists())

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "Needs FFmpeg")
    def test_frame_accurate_pair(self):
        digest = dual_master.write(iter(self.frames), **self.args)
        self.assertEqual(digest, hashlib.sha256(self.frames.tobytes()).hexdigest())
        path, mix = self.args["master"], self.args["mix"]
        dual_master.verify(path, mix, digest)
        packet = subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "frame=key_frame", "-of", "json", str(self.args["preview"])])
        frames = json.loads(packet)["frames"]
        self.assertEqual(len(frames), len(self.frames))
        self.assertEqual([i for i, f in enumerate(frames) if f["key_frame"]], [0, 3, 7])
        with self.assertRaises(FileExistsError):
            dual_master.write(self.frames, **self.args)
        self.audio(15999)
        with self.assertRaisesRegex(ValueError, "PCM"):
            dual_master.verify(path, mix, digest)
