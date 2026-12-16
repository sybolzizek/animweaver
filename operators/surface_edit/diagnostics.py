"""Optional Matplotlib plots with orthographic views and shared metric ranges."""

import numpy as np
from .quality import inspect_surface


def track_figure(images, tables, *, propagated=None):
    """Plot reference matches, or source-grid matches and propagated estimates.

    With propagated provided, images must be the source renders and propagated
    must map each name to visible Nx2 positions in the source camera.
    """
    from matplotlib.figure import Figure
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable

    if not images or images.keys() != tables.keys():
        raise ValueError("expected images and matching named track tables")
    if propagated is not None and images.keys() != propagated.keys():
        raise ValueError("expected matching support views")
    fig = Figure(figsize=(4.5 * len(images), 5.8), facecolor="#14171a")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.935, bottom=0.105, wspace=0.022)
    axes = fig.subplots(1, len(images), squeeze=False)[0]
    palette = LinearSegmentedColormap.from_list(
        "evidence", ["#ff8759", "#ffdf84", "#46efe4"]
    )
    scale = Normalize(0, 1)
    for ax, (name, im) in zip(axes, images.items()):
        tab = np.asarray(tables[name])
        if tab.ndim != 2 or tab.shape[1] != 6 or not np.isfinite(tab).all():
            raise ValueError("expected accepted vertex track table")
        ax.imshow(im, cmap="gray")
        ax.set_autoscale_on(False)
        ax.axis("off")
        idx = np.argsort(tab[:, 5])
        col = 3
        if propagated is not None:
            uv = np.asarray(propagated[name])
            if uv.ndim != 2 or uv.shape[1] != 2 or not np.isfinite(uv).all():
                raise ValueError("expected finite source pixels")
            ax.scatter(*uv.T, s=1.4, c="#58aaff", alpha=0.22, linewidths=0)
            col = 1
        ax.scatter(
            tab[idx, col],
            tab[idx, col + 1],
            c=tab[idx, 5],
            cmap=palette,
            norm=scale,
            s=10,
            edgecolors="#14171a",
            linewidths=0.28,
        )
        ax.set_title(f"{name}   /   {len(tab)}", color="white")
    legend = fig.colorbar(
        ScalarMappable(norm=scale, cmap=palette),
        cax=fig.add_axes([0.32, 0.064, 0.42, 0.02]),
        orientation="horizontal",
    )
    legend.ax.tick_params(colors="white")
    fig.text(0.30, 0.068, "Match score", ha="right", color="white")
    if propagated is not None:
        fig.text(0.77, 0.068, "●  Propagated", color="#58aaff")
    return fig


def diagnostic_figure(
    rest, result, triangles, *, views=((0, 0),), factor=2.0, size=3.4
):
    """Positive yaw reveals the +X side. Coordinates X right, Y up, Z towards viewer."""
    from matplotlib.figure import Figure
    from matplotlib.colors import Normalize, LinearSegmentedColormap
    from matplotlib.collections import PolyCollection
    from matplotlib.cm import ScalarMappable

    if not np.isfinite(factor) or factor <= 1 or not len(views):
        raise ValueError("Expected views and a ratio factor >1")
    fields = inspect_surface(rest, result, triangles, strict=False, return_fields=True)[
        "fields"
    ]
    q = np.asarray(result, float)
    t = fields["triangles"]
    fig = Figure(
        figsize=(4 * size, len(views) * size + 0.7),
        layout="constrained",
        facecolor="#10151c",
    )
    axes = fig.subplots(len(views), 4, squeeze=False)
    cmap = LinearSegmentedColormap.from_list(
        "ratio", ["#2266db", "#5bb5db", "#e7e9e6", "#ef9946", "#cd3038"]
    )
    for row, (yaw, pitch) in enumerate(views):
        a, b = np.radians([yaw, pitch])
        x, y, z = q.T
        u = x * np.cos(a) - z * np.sin(a)
        depth = x * np.sin(a) + z * np.cos(a)
        v = y * np.cos(b) - depth * np.sin(b)
        depth = y * np.sin(b) + depth * np.cos(b)
        order = np.argsort(depth[t].mean(1))
        polys = np.stack((u, v), axis=1)[t[order]]
        for col, (key, label) in enumerate(
            [
                ("stretch_min", "Min stretch"),
                ("stretch_max", "Max stretch"),
                ("area_ratio", "Area ratio"),
                ("normal_dot", "Normal turn"),
            ]
        ):
            ax = axes[row, col]
            ax.set_aspect("equal")
            ax.axis("off")
            if key == "normal_dot":
                values = np.degrees(np.arccos(np.clip(fields[key], -1, 1)))
                norm = Normalize(0, 90, clip=True)
                palette = "inferno"
                ticks = [0, 45, 90]
                labels = ["0°", "45°", "90°+"]
            else:
                values = np.log(np.maximum(fields[key], 1e-15)) / np.log(factor)
                norm = Normalize(-1, 1, clip=True)
                palette = cmap
                ticks = [-1, 0, 1]
                labels = [f"{1 / factor:.2g}×", "1×", f"{factor:g}×"]
            sm = ScalarMappable(norm=norm, cmap=palette)
            ax.add_collection(
                PolyCollection(
                    polys,
                    facecolors=sm.to_rgba(values[order]),
                    edgecolors="none",
                    antialiased=False,
                )
            )
            ax.autoscale_view()
            if row == 0:
                ax.set_title(label, color="white", fontsize=12)
            if row == len(views) - 1:
                bar = fig.colorbar(
                    sm,
                    ax=axes[:, col].tolist(),
                    location="bottom",
                    shrink=0.78,
                    aspect=25,
                )
                bar.set_ticks(ticks, labels=labels)
                bar.ax.tick_params(colors="white", labelsize=9)
    return fig
