"""Export a contiguous Blender PNG sequence with thresholded glow."""

import argparse
import subprocess
from pathlib import Path


def export(folder, destination, count, fps, threshold):
    if count < 1 or fps <= 0 or not 0 <= threshold < 255:
        raise ValueError("invalid sequence or threshold")
    for i in range(1, count + 1):
        file = folder / f"{i:04}.png"
        if not file.is_file():
            raise FileNotFoundError(file)
    gate = f"max(val-{threshold},0)*255/{255 - threshold}"
    graph = (
        f"[0:v]format=gbrp,split[base][mask];[mask]lutrgb=r='{gate}':g='{gate}':b='{gate}',split[near][far];"
        "[near]gblur=sigma=4[n];[far]gblur=sigma=21[f];"
        "[base][n]blend=all_mode=screen:all_opacity=0.55[mid];"
        "[mid][f]blend=all_mode=screen:all_opacity=0.85,format=yuv420p"
    )
    subprocess.run(
        [
            "ffmpeg",
            "-n",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-start_number",
            "1",
            "-i",
            str(folder / "%04d.png"),
            "-filter_complex",
            graph,
            "-frames:v",
            str(count),
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("count", type=int)
    parser.add_argument("--fps", type=float, default=24)
    parser.add_argument("--threshold", type=int, default=162)
    export(**vars(parser.parse_args()))
