"""Paired RGB panel observations to welded rings with split texture seams."""

import numpy as np


def rings(rgb, front, back, depth, *, samples=128, rows=260, amplitude=6):
    import cv2
    from scipy.interpolate import PchipInterpolator
    from .worn_surface import relief_hint

    h, w = rgb.shape[:2]

    def field(m):
        a = np.asarray(m, float)
        return PchipInterpolator(a[:, 0], a[:, 1:], axis=0)(
            np.linspace(a[0, 0], a[-1, 0], rows)
        )

    def panel(m):
        a = field(m)
        if np.any(a[:, 1] <= a[:, 0]):
            raise ValueError("Reversed panel")
        t = np.linspace(-np.pi / 2, np.pi / 2, samples + 1)
        x = a.mean(1)[:, None] + np.diff(a) * np.sin(t) / 2
        y = np.broadcast_to(np.linspace(m[0][0], m[-1][0], rows)[:, None], x.shape)
        return x, y

    x, y = panel(front)
    bx, by = panel(back)
    radius = field(depth)
    if np.min(radius) <= 0:
        raise ValueError("Invalid depth")
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype("f") / 255
    trust = (rgb.max(2).astype(float) - rgb.min(2) > 14).astype("f")
    signal = relief_hint(lum, trust, radius=h / 70)

    def side(u, v, sign):
        d = cv2.remap(signal, u.astype("f"), v.astype("f"), 1)
        cross = np.sin(np.linspace(0, np.pi, samples + 1))[None, :]
        return np.stack((x, sign * cross * (radius + amplitude * d), -y), -1), np.stack(
            (u / w, 1 - v / h), -1
        )

    f, uv = side(x, y, -1)
    r, other = side(bx[:, ::-1], by, 1)
    p = np.concatenate((f, r[:, -2:0:-1]), 1)
    grid = np.arange(rows * 2 * samples).reshape(rows, -1)

    def quads(a):
        return np.stack((a[:-1, :-1], a[1:, :-1], a[1:, 1:], a[:-1, 1:]), 2)

    faces = quads(np.c_[grid, grid[:, 0]]).reshape(-1, 4)
    tex = np.concatenate((quads(uv), quads(other[:, ::-1])), 1).reshape(-1, 2)
    return p.reshape(-1, 3), faces, tex


def sample_face_colors(pixels, uv, faces, count):
    """Index loop samples by vertex, including the final ring."""
    h, w = pixels.shape[:2]
    x, y = np.minimum((np.clip(uv, 0, 1) * [w, h]).astype(int), [w - 1, h - 1]).T
    out = np.zeros((count, pixels.shape[2]))
    np.add.at(out, faces.ravel(), pixels[y, x])
    return out / np.maximum(1, np.bincount(faces.ravel(), minlength=count))[:, None]


def project_strip(grid, anchors, width, offset, samples=100):
    """Fit a raised strip to observed front panel pixels in an ordered grid."""
    a, b = np.asarray(anchors, float)
    t = b - a
    n = np.array([-t[1], t[0]]) / np.linalg.norm(t)
    pts = (
        np.linspace(a, b, samples)[:, None, :]
        + np.array([-0.5, 0.5])[None, :, None] * n * width
    )
    ans = []
    for x, y in pts.reshape(-1, 2):
        row = np.interp(y, -grid[:, 0, 2], np.arange(len(grid)))
        i = min(int(row), len(grid) - 2)
        section = grid[i] + (grid[i + 1] - grid[i]) * (row - i)
        ans.append([x, np.interp(x, section[:, 0], section[:, 1]) - offset, -y])
    return np.array(ans)
