"""Frame-locked review of a native take against a cropped gameplay recording."""

from __future__ import annotations
from collections import Counter
from fractions import Fraction
from numbers import Integral
from pathlib import Path
import subprocess
import json
import math


def probe(path):
    raw = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,duration,nb_frames,avg_frame_rate",
            "-of",
            "json",
            str(path),
        ]
    )
    s = json.loads(raw)["streams"][0]
    return dict(
        rate=Fraction(s["avg_frame_rate"]),
        count=int(s["nb_frames"]),
        width=int(s["width"]),
        height=int(s["height"]),
        duration=float(s["duration"]),
    )


def cadence(path, *, cuts=(), threshold=0.5):
    """Describe a CFR take without passing or failing creative holds.

    Cuts are zero-based starts of new shots. Intervals are [start, stop).
    near_pairs counts consecutive thumbnail luma differences below threshold
    (0..255 units). A held run also stays close to its first exposure so a
    gradual pan won't be mistaken for a long freeze. run_lengths maps frames
    per exposure to occurrences, including single frames.
    """
    import cv2 as cv

    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Expected a positive finite luma threshold")
    info = probe(path)
    fps = float(info["rate"])
    bounds = (0, *cuts, info["count"])
    if not all(isinstance(i, Integral) and not isinstance(i, bool) for i in bounds):
        raise ValueError("Expected integer cut indices")
    bounds = tuple(map(int, bounds))
    if fps <= 0 or any(i >= j for i, j in zip(bounds, bounds[1:])):
        raise ValueError("Expected positive fps and increasing cuts inside the take")
    w, h = info["width"], info["height"]
    scale = min(1, 240 / max(w, h))
    size = (max(1, round(scale * w)), max(1, round(scale * h)))

    def stats(total, pairs, lengths, longest):
        return dict(
            pair_count=total,
            near_pairs=pairs,
            near_ratio=pairs / total if total else None,
            run_lengths=dict(sorted(lengths.items())),
            longest_hold=longest,
        )

    def close(a, b):
        return cv.mean(cv.absdiff(a, b))[0] < threshold

    def read(i):
        ok, frame = clip.read()
        if not ok:
            raise ValueError(f"Missing frame {i} in {path}")
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
        return cv.resize(gray, size, interpolation=cv.INTER_AREA)

    shots = []
    histogram = Counter()
    peak = None
    clip = cv.VideoCapture(str(path))
    try:
        for start, stop in zip(bounds, bounds[1:]):
            pairs = 0
            lengths = Counter()
            previous = anchor = read(start)
            first, best, length = start, start, 1
            for i in range(start + 1, stop):
                image = read(i)
                near = close(previous, image)
                pairs += int(near)
                if not near or not close(anchor, image):
                    lengths[i - first] += 1
                    anchor, first = image, i
                previous = image
                if i - first + 1 > length:
                    best, length = first, i - first + 1
            lengths[stop - first] += 1
            longest = None
            if length > 1:
                longest = dict(
                    start=best, stop=best + length, frames=length, seconds=length / fps
                )
                if peak is None or length > peak["frames"]:
                    peak = longest
            histogram.update(lengths)
            summary = stats(stop - start - 1, pairs, lengths, longest)
            shots.append(dict(start=start, stop=stop, **summary))
        if clip.grab():
            raise ValueError(f"Unexpected frames after {info['count']} in {path}")
    finally:
        clip.release()
    total = sum(s["pair_count"] for s in shots)
    near = sum(s["near_pairs"] for s in shots)
    return dict(
        fps=fps,
        frames=info["count"],
        threshold=threshold,
        shots=shots,
        **stats(total, near, histogram, peak),
    )


def _caption(label, fonts, band, color, first, step):
    """Draw in the gutter only. Reference and render clocks may start differently."""
    if band < 24 or band % 2:
        raise ValueError("Header height must be even and at least 24 pixels")
    if any(c in label for c in "\\%':\n\r"):
        raise ValueError("Use plain labels without drawtext escape characters")
    face, digits = (Path(f).resolve().as_posix().replace(":", r"\:") for f in fonts)
    counter = rf"F%{{eif\:{first}+n*{step}\:d\:4}}"
    size = min(32, int(band * .7))
    return (
        f",pad=iw:ih+{band}:0:{band}:0x121316"
        f",drawbox=x=24:y={(band-size)//2}:w=5:h={size}:color={color}:t=fill"
        f",drawtext=fontfile='{face}':text='{label}':fontsize={size}"
        f":x=44:y={band//2}-text_h/2:fontcolor=0xEBEDF0"
        f",drawtext=fontfile='{digits}':text='{counter}':fontsize={size-3}"
        f":x=w-24-tw:y={band//2}-text_h/2:fontcolor=0xBCC3CC"
    )


def pair(source, take, start, rect, output, slow_output=None, *, width=960, divisor=4,
         passes=(), labels=(), fonts=(), band=64, vertical=False, take_audio=False):
    """Pair a recording and a take, optionally inserting same-clock review passes.

    All panes share a single encoded timeline. Only the main take can supply sound.
    Optional captions use zero-based capture and one-based exposure numbers.
    """
    src, run = probe(source), probe(take)
    stride = src["rate"] / run["rate"]
    if stride.denominator != 1 or stride < 1 or start < 0 or divisor < 1:
        raise ValueError("Expected integer mapping between the two sample clocks")
    n = run["count"]
    end = start + n * int(stride)
    x, y, w, h = rect
    if (
        min(x, y) < 0
        or min(w, h) < 2
        or x + w > src["width"]
        or y + h > src["height"]
        or end > src["count"]
    ):
        raise ValueError("Capture does not cover the requested crop and interval")
    inputs = [source, *passes, take]
    for video in passes:
        info = probe(video)
        if any(info[k] != run[k] for k in ("rate", "count")):
            raise ValueError(f"Review pass has a different clock: {video}")
        if info["width"] * run["height"] != info["height"] * run["width"]:
            raise ValueError(f"Review pass has a different aspect ratio: {video}")
    if labels and (len(labels) != len(inputs) or len(fonts) != 2):
        raise ValueError("Expected a label for every pane and two fonts")
    oh = round(width * run["height"] / run["width"] / 2) * 2
    rate = run["rate"]
    r = rate / divisor
    fit = f"scale={width}:{oh}:flags=lanczos,setsar=1"
    tb = f"settb={1 / rate},setpts=N"
    capture = (f"trim=start_frame={start}:end_frame={end},"
               f"select='not(mod(n,{int(stride)}))',{tb},crop={w}:{h}:{x}:{y}")
    graph, panes = "", ""
    for i in range(len(inputs)):
        label = ""
        if labels:
            color = ("0xB3BDD0" if i == 0 else
                     "0xFFB453" if i == len(inputs)-1 else "0x89C9D6")
            label = _caption(labels[i], fonts, band, color,
                             start if not i else 1, int(stride) if not i else 1)
        graph += f"[{i}:v]{capture if not i else tb},{fit}{label}[p{i}];"
        panes += f"[p{i}]"
    graph += f"{panes}{'v' if vertical else 'h'}stack=inputs={len(inputs)}:shortest=1"
    graphs = [("a", rate, output)]
    if slow_output is not None:
        graph += f",split[a][s];[s]settb={1 / r},setpts=N[b]"
        graphs.append(("b", r, slow_output))
    else:
        graph += "[a]"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        *(arg for path in inputs for arg in ("-threads", "2", "-i", str(path))),
        "-filter_complex_threads",
        "3",
        "-filter_complex",
        graph,
    ]
    finals = []
    for mark, fr, path in graphs:
        p = Path(path)
        tmp = p.with_suffix(".pending.mp4")
        cmd += [
            "-map",
            f"[{mark}]",
            *(["-map", f"{len(inputs)-1}:a:0", "-c:a", "copy"]
              if take_audio and mark == "a" else ["-an"]),
            "-r",
            str(fr),
            "-fps_mode",
            "cfr",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "fast",
            "-g",
            str(max(3, round(fr * 0.5))),
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(tmp),
        ]
        finals.append((tmp, p, fr))
    subprocess.run(cmd, check=True)
    for tmp, p, fr in finals:
        stats = probe(tmp)
        if (
            stats["count"] != n
            or stats["rate"] != fr
            or abs(stats["duration"] - n / fr) > 0.002
        ):
            raise ValueError(f"{p}: unexpected duration or frame count {stats}")
    for tmp, p, fr in finals:
        tmp.replace(p)


def verify(take, normal, slow):
    """Decode every exposure and detect drift, blanks and accidental rate conversion."""
    import cv2 as cv
    import numpy as np

    cv.setNumThreads(2)
    sources = [cv.VideoCapture(str(p)) for p in (take, normal, slow)]
    scores = []
    try:
        while True:
            images = [s.read()[1] for s in sources]
            if all(a is None for a in images):
                break
            if any(a is None for a in images):
                raise ValueError("Streams ended at different exposures")
            a, b, c = images
            grays = [
                cv.cvtColor(
                    cv.resize(k, (320, 90), interpolation=cv.INTER_AREA),
                    cv.COLOR_BGR2GRAY,
                )
                for k in (b, c)
            ]
            film = cv.cvtColor(
                cv.resize(a, (160, 90), interpolation=cv.INTER_AREA), cv.COLOR_BGR2GRAY
            )
            scores.append(
                [
                    film.mean(),
                    film.std(),
                    cv.absdiff(grays[0], grays[1]).mean(),
                    cv.absdiff(film, grays[0][:, 160:]).mean(),
                ]
            )
    finally:
        for s in sources:
            s.release()
    if len(scores) != probe(take)["count"]:
        raise ValueError("Unexpected number of frames")
    data = np.array(scores)
    if data[:, 0].min() < 4 or data[:, 1].min() < 2 or data[:, 2:].max() > 8:
        raise ValueError(
            f"Review timeline failed validation {data.min(0)} {data.max(0)}"
        )
    return dict(
        count=len(scores),
        minimum_luma=float(data[:, 0].min()),
        minimum_std=float(data[:, 1].min()),
        max_pair_mae=float(data[:, 2].max()),
        max_take_mae=float(data[:, 3].max()),
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=cadence.__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--cuts", nargs="+", type=int, default=[])
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    print(
        json.dumps(
            cadence(args.video, cuts=args.cuts, threshold=args.threshold), indent=2
        )
    )
