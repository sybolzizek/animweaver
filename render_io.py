"""Shared frame encoding, publication and detached workers for shots and films."""

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path
from threading import Thread


def video_frames(duration: float, fps: int, start: float = 0) -> int:
    """Count sample times start + i / fps in [start, duration), as in cutout-host."""
    if type(fps) is not int or not 1 <= fps <= 120:
        raise ValueError("Video fps must be an integer from 1 to 120")
    if not 0 <= start < duration or not math.isfinite(duration):
        raise ValueError("Video start must be within a finite scene duration")
    # The product can round to either side of an integer. Test the candidate
    # sample with the exact expression used by the renderer, without an epsilon.
    span = (duration - start) * fps
    if span > 2**53 - 1:
        raise ValueError("Video frame count exceeds the browser's integer range")
    whole = math.floor(span)
    return whole + int(start + whole / fps < duration)


def scene_path(work, scene):
    """Ensure the browser reads the same source bounds as the film compiler."""
    path = work.path(scene["files"]["scene.json"])
    spec = json.loads(path.read_text("utf-8"))
    for field in ("duration", "width", "height"):
        if field not in scene or spec.get(field) != scene[field]:
            raise ValueError(f"Scene {field} differs between scene.json and its record")
    return path


def run(args):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if result.returncode:
        raise ValueError(result.stderr.strip() or "Rendering failed")
    return result.stdout


def encode(ffmpeg, directory, *, width, height, fps, frames, audio=None, film=False):
    staged = directory / "render.mp4"
    right, bottom = width % 2, height % 2
    video = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(directory / "frame-%06d.png"),
    ]
    if audio is not None:
        video.extend(["-i", str(audio)])
    video.extend(["-map", "0:v:0"])
    if audio is not None:
        video.extend(["-map", "1:a:0", "-af", "apad"])
    if right or bottom:
        video.extend(
            [
                "-vf",
                f"pad=iw+{right}:ih+{bottom},fillborders=right={right}:bottom={bottom}:mode=smear",
            ]
        )
    video.extend(["-frames:v", str(frames), "-c:v", "libx264", "-pix_fmt", "yuv420p"])
    if film:
        video.extend(
            [
                "-preset",
                "slow",
                "-crf",
                "16",
                "-profile:v",
                "high",
                "-color_range",
                "tv",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
            ]
        )
    if audio is not None:
        video.extend(["-c:a", "aac", "-b:a", "320k", "-t", f"{frames / fps:.9f}"])
    else:
        video.append("-an")
    run([*video, "-movflags", "+faststart", str(staged)])
    return staged, width + right, height + bottom


def publish(staged, path):
    """Only remove a partial copy we created ourselves."""
    with staged.open("rb") as source, path.open("xb") as destination:
        try:
            shutil.copyfileobj(source, destination)
        except BaseException:
            destination.close()
            path.unlink(missing_ok=True)
            raise


def _worker_alive(pid):
    if os.name == "nt":
        from ctypes import WinDLL, wintypes

        kernel = WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return False
        try:
            return kernel.WaitForSingleObject(handle, 0) != 0
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _report(work, receipt, status, **result):
    work.put(
        receipt,
        json.dumps({"status": status, **result}, ensure_ascii=False).encode("utf-8"),
    )


_FLAGS = {"cutout_video_job": "--render-job", "film_video_job": "--film-render-job"}


def _job(work, id, kind):
    record = work.load(id)
    if record.get("kind") != kind:
        raise ValueError(f"Expected {kind}")
    return record, work.path(f".reference-materials/{id}/job.json")


def status(work, id, kind):
    record, receipt = _job(work, id, kind)

    def read_state():
        try:
            return json.loads(receipt.read_text("utf-8"))
        except FileNotFoundError:
            return {"status": "queued"}

    state = read_state()
    process = receipt.with_name("worker.pid")
    if state["status"] in ("queued", "running") and process.is_file():
        if not _worker_alive(int(process.read_text("ascii"))):
            state = (
                read_state()
            )  # The worker may have just published its final receipt.
            if state["status"] in ("queued", "running"):
                state = {
                    "status": "interrupted",
                    "error": "Render worker exited without a final receipt",
                }
    return {**record, **state}


def submit(work, record):
    kind = record["kind"]
    _, receipt = _job(work, record["id"], kind)
    try:
        receipt.with_name("submitted").touch(exist_ok=False)
    except FileExistsError:
        return status(work, record["id"], kind)
    options = (
        {
            "creationflags": subprocess.DETACHED_PROCESS
            | subprocess.CREATE_NEW_PROCESS_GROUP
        }
        if os.name == "nt"
        else {"start_new_session": True}
    )
    try:
        process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("server.py").resolve()),
                "--workspace",
                str(work.root),
                _FLAGS[kind],
                record["id"],
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            # Avoid locking the user's workspace on Windows during worker shutdown.
            cwd=Path(__file__).resolve().parent,
            **options,
        )
    except OSError as exc:
        _report(work, receipt, "failed", error=str(exc))
    else:
        work.put(receipt.with_name("worker.pid"), str(process.pid).encode("ascii"))
        Thread(target=process.wait, daemon=True).start()
    return status(work, record["id"], kind)


def execute(work, id, kind, render):
    record, receipt = _job(work, id, kind)
    _report(work, receipt, "running")
    try:
        result = render(record)
    except Exception as exc:
        _report(work, receipt, "failed", error=str(exc)[:4000])
    else:
        _report(work, receipt, "completed", render=result)
