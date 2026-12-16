"""Plot camera-locked comparison, displacement fields and true triangle sections."""

import json

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import base64
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import LineCollection
from PIL import Image, ImageOps

if __package__:
    from .geometry_audit import local_changes
else:
    from geometry_audit import local_changes


def slider(d):
    info = json.loads((d / "measurements.json").read_text(encoding="utf8"))
    ref = Path(info["sheet"])
    with Image.open(ref) as src:
        w, h = ImageOps.exif_transpose(src).size

    def embed(p):
        with Image.open(p) as img:
            mime = img.get_format_mimetype()
        return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")

    paths = [ref] + [d / f"clay-{i}-{j}.png" for i in range(3) for j in range(3)]
    tpl = Path(__file__).with_name("geometry_compare.html").read_text(encoding="utf8")
    tpl = tpl.replace("<main>", f'<main style="--aspect:{w / (3 * h)}">')
    if info.get("previous"):
        tpl = (
            tpl.replace("初拟合", "上版灰模")
            .replace("最终灰模", "新版灰模")
            .replace("$('b').value=3;", "$('a').value=2;$('b').value=3;")
        )
    (d / "Compare.html").write_text(
        tpl.replace("__FILES__", json.dumps(list(map(embed, paths)))), encoding="utf8"
    )


def section(v, f, axis, level):
    """Return exact line segments, not a slab of nearby vertices."""
    tri = v[f]
    edges = np.roll(tri, -1, axis=1)
    high = tri[:, :, axis] > level
    i, j = np.where(high != np.roll(high, -1, axis=1))
    a = tri[i, j]
    diff = edges[i, j] - a
    return (a + diff * ((level - a[:, axis]) / diff[:, axis])[:, None]).reshape(
        -1, 2, 3
    )


def eye_comparison(d):
    """Same pixel window in all columns. Never realign the two fits locally."""
    z = np.load(d / "geometry.npz")
    info = json.loads((d / "measurements.json").read_text(encoding="utf8"))
    sheet = np.asarray(
        ImageOps.exif_transpose(Image.open(info["sheet"])).convert("RGB")
    )
    sw = sheet.shape[1]
    template = z["stages"][0]
    fig, axes = plt.subplots(2, 3, figsize=(15, 5.65), facecolor="#17191d")
    fig.subplots_adjust(
        left=0.004, right=0.996, bottom=0.012, top=0.90, hspace=0.04, wspace=0.015
    )
    font = next(
        (
            f
            for f in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC")
            if f in {g.name for g in font_manager.fontManager.ttflist}
        ),
        "DejaVu Sans",
    )
    for i, row in enumerate(axes):
        m = z["cameras"][i]
        w, h = z["sizes"][i]
        eye = template[3931:4477].mean(0) if i else template[3931:].mean(0)
        center = m[:, :3] @ (eye + [0.0, 0.0, 13.0]) + m[:, 3]
        span = (60 if i == 0 else 39) * np.linalg.norm(m[0, :3])
        for j, ax in enumerate(row):
            im = (
                sheet[:, round(i * sw / 3) : round((i + 1) * sw / 3)]
                if j == 0
                else plt.imread(d / f"clay-{i}-{j}.png")
            )
            ax.imshow(im, extent=[0, w, h, 0])
            ax.set_xlim(center[0] - span, center[0] + span)
            ax.set_ylim(center[1] + span * 0.5, center[1] - span * 0.5)
            ax.axis("off")
            if not i:
                ax.set_title(
                    ["参考图", "上版灰模", "新版灰模"][j],
                    fontname=font,
                    fontsize=15,
                    pad=9,
                    color="white",
                )
    fig.savefig(d / "Eyes.png", dpi=120)
    plt.close(fig)


def charts(d):
    slider(d)
    z = np.load(d / "geometry.npz")
    stages = z["stages"]
    info = json.loads((d / "measurements.json").read_text(encoding="utf8"))
    if info.get("previous"):
        eye_comparison(d)
    (d / "local-shape.json").write_text(
        json.dumps(local_changes(stages), indent=2), encoding="utf8"
    )
    labels = (
        ["原始底模", "上版灰模", "新版灰模"]
        if info.get("previous")
        else ["原始底模", "初拟合", "最终灰模"]
    )
    fonts = {f.name for f in font_manager.fontManager.ttflist}
    font = next(
        (
            f
            for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "PingFang SC")
            if f in fonts
        ),
        "DejaVu Sans",
    )
    bg = "#16191e"
    ink = "#f4f5f6"
    with plt.rc_context(
        {
            "font.family": font,
            "figure.facecolor": bg,
            "axes.facecolor": "#62656a",
            "text.color": ink,
            "axes.titlecolor": ink,
            "axes.edgecolor": bg,
            "xtick.color": ink,
            "ytick.color": ink,
        }
    ):

        def panel(ax):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)

        sheet = np.asarray(
            ImageOps.exif_transpose(Image.open(info["sheet"])).convert("RGB")
        )
        w = sheet.shape[1]
        ratio = sheet.shape[0] * 3 / w
        fig, axes = plt.subplots(3, 4, figsize=(24, 18 * ratio + 0.85))
        fig.subplots_adjust(
            left=0.004,
            right=0.996,
            top=1 - 0.75 / (18 * ratio + 0.85),
            bottom=0.005,
            wspace=0.009,
            hspace=0.009,
        )
        for i, row in enumerate(axes):
            row[0].imshow(sheet[:, round(i * w / 3) : round((i + 1) * w / 3)])
            for j, ax in enumerate(row):
                panel(ax)
                if j:
                    ax.imshow(plt.imread(d / f"clay-{i}-{j - 1}.png"))
                if i == 0:
                    ax.set_title(
                        ["参考图", *labels][j],
                        fontsize=21,
                        pad=14,
                    )
        fig.savefig(d / "Comparison.png", dpi=122)
        fig.savefig(d / "Overview.png", dpi=62)
        plt.close(fig)
        fig, ax = plt.subplots(2, 3, figsize=(15, 10.7))
        fig.subplots_adjust(
            left=0.012, right=0.988, top=0.935, bottom=0.1, wspace=0.015, hspace=0.016
        )
        for i, row in enumerate(ax):
            for j, a in enumerate(row):
                data = cv2.imread(str(d / f"field-{i}-{j}.png"), cv2.IMREAD_UNCHANGED)
                if data.dtype != np.uint16 or data.shape[2] != 4:
                    raise ValueError("Expected raw RGBA16 field")
                val = np.ma.masked_where(
                    data[:, :, 3] < 32768, data[:, :, 0] * float(z["limit"]) / 65535.0
                )
                panel(a)
                a.set_facecolor("#22262d")
                im = a.imshow(
                    val,
                    cmap="magma",
                    norm=matplotlib.colors.PowerNorm(
                        0.55, vmin=0, vmax=float(z["limit"])
                    ),
                )
                if i == 0:
                    a.set_title(
                        [
                            labels[0] + " → " + labels[1],
                            labels[1] + " → " + labels[2],
                            labels[0] + " → " + labels[2],
                        ][j],
                        fontsize=15,
                        pad=13,
                    )
        ticks = [
            n for n in [0, 0.25, 0.5, 1, 2, 4, 6, 8, 10, 12] if n < float(z["limit"])
        ] + [float(z["limit"])]
        bar = fig.colorbar(
            im,
            cax=fig.add_axes([0.11, 0.052, 0.78, 0.018]),
            orientation="horizontal",
            ticks=ticks,
        )
        bar.set_label(
            "对应顶点的三维位移  /  mm     ·     同一色标，投影到最终曲面",
            color=ink,
            fontsize=11,
        )
        fig.savefig(d / "Displacement.png", dpi=116)
        plt.close(fig)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.subplots_adjust(
            left=0.05, right=0.97, top=0.87, bottom=0.055, wspace=0.13, hspace=0.22
        )
        colors = ["#9dabc0", "#ffb85d", "#5de6da"]
        for ax, (title, k, t, dim, xlim, ylim) in zip(
            axes.flat,
            [
                (
                    "正中矢状面    /    鼻尖、嘴唇与下颌",
                    0,
                    0,
                    [2, 1],
                    (0, 90),
                    (-106, 42),
                ),
                ("水平截面    /    眼球与眼睑", 1, 22, [0, 2], (-56, 56), (2, 57)),
                ("水平截面    /    颧部与鼻翼", 1, -15, [0, 2], (-72, 72), (0, 88)),
                ("水平截面    /    下颌", 1, -64, [0, 2], (-70, 70), (-13, 75)),
            ],
        ):
            for i, v in enumerate(stages):
                seg = section(v, z["faces"], k, t)[:, :, dim]
                ax.add_collection(
                    LineCollection(
                        seg,
                        colors=colors[i],
                        linewidths=[1.8, 1.9, 1.25][i],
                        linestyles=["solid", "dashed", "solid"][i],
                    )
                )
            ax.set(xlim=xlim, ylim=ylim, aspect="equal", facecolor="#20252c")
            ax.set_title(title, fontsize=13, pad=10)
            ax.grid(color="#495563", alpha=0.42, linewidth=0.6)
            ax.tick_params(labelsize=8)
        fig.legend(
            [
                plt.Line2D([], [], color=c, lw=2, ls="--" if i == 1 else "-")
                for i, c in enumerate(colors)
            ],
            labels,
            ncol=3,
            loc="upper center",
            frameon=False,
            fontsize=14,
        )
        fig.text(0.97, 0.966, "mm", ha="right", color="#b0bccc")
        fig.savefig(d / "Sections.png", dpi=136)
        plt.close(fig)
