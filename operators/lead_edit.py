"""Replace a contiguous lead-in through the next key frame, without recompressing approved shots."""

from pathlib import Path
import subprocess

from .pose_compare import probe


def _ff(*args):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)], check=True
    )


def boundary(movie, offset):
    info = probe(movie)
    rows = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-skip_frame",
            "nokey",
            "-show_entries",
            "frame=pts_time",
            "-of",
            "csv=p=0",
            str(movie),
        ],
        text=True,
    )
    for row in rows.splitlines():
        timestamp = row.split(",")[0]
        if timestamp and timestamp != "N/A":
            k = round(float(timestamp) * info["rate"])
            if k >= offset:
                return k
    return info["count"]


def assemble(original, pickup, output, *, audio=True):
    """Pickup must start at 0 and end immediately before a random-access point."""
    import cv2 as cv
    from tempfile import TemporaryDirectory

    info = probe(original)
    cut = probe(pickup)
    n = cut["count"]
    if (
        n <= 0
        or n >= info["count"]
        or any(cut[k] != info[k] for k in ("rate", "width", "height"))
        or boundary(original, n) != n
    ):
        raise ValueError("Incompatible pickup or non-key boundary")
    target = Path(output)
    with TemporaryDirectory(dir=target.parent) as d:
        folder = Path(d)
        a = folder / "a.mp4"
        b = folder / "b.mp4"
        txt = folder / "list.txt"
        out = folder / "cut.mp4"
        _ff("-i", pickup, "-map", "0:v:0", "-c:v", "copy", a)
        _ff(
            "-ss",
            f"{float(n / info['rate']):.9f}",
            "-i",
            original,
            "-map",
            "0:v:0",
            "-c:v",
            "copy",
            b,
        )
        if probe(b)["count"] != info["count"] - n:
            raise ValueError("Copy did not land on IDR")
        # MP4 container duration may be rounded to a millisecond. The
        # concat demuxer needs the exact frame boundary at non-integral cuts.
        txt.write_text(
            f"file 'a.mp4'\nduration {float(n / info['rate']):.9f}\nfile 'b.mp4'\n",
            encoding="ascii",
        )
        mix = (
            ["-i", original, "-map", "0:v:0", "-map", "1:a:0"]
            if audio
            else ["-map", "0:v:0"]
        )
        _ff(
            "-f",
            "concat",
            "-safe",
            1,
            "-i",
            txt,
            *mix,
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            out,
        )
        stream = probe(out)
        if (
            stream["count"] != info["count"]
            or abs(stream["duration"] - info["duration"]) > 0.002
        ):
            raise ValueError("Output length changed")
        # Decode both halves. An open GOP, an edit list error or mismatched codec
        # parameter sets must never silently move or corrupt a downstream hit.
        result = cv.VideoCapture(str(out))
        try:
            for clip, lo, hi in ((pickup, 0, n), (original, n, info["count"])):
                src = cv.VideoCapture(str(clip))
                try:
                    for i in range(hi):
                        if i < lo:
                            if not src.grab():
                                raise EOFError(i)
                            continue
                        x = src.read()[1]
                        y = result.read()[1]
                        if x is None or y is None or cv.norm(x, y, cv.NORM_INF) > 0:
                            raise ValueError(f"Decoded image changed at {i}")
                finally:
                    src.release()
        finally:
            result.release()
        out.replace(target)
    return n
