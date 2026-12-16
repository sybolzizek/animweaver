"""Observed lid curves and co-moving optical assemblies for FLAME 2023."""

import numpy as np
from operators.surface_edit.component_fit import (
    OpticalAssembly,
    compose_patches,
    fit_components,
)
from operators.surface_edit.projection import project_camera
from scipy.interpolate import PchipInterpolator

if __package__:
    from .articulation import LOWER, UPPER
else:
    from articulation import LOWER, UPPER

# Ordered from the inner to outer canthus. Correspondence is defined on the
# undeformed template, never by nearest neighbour search on an asymmetric face.
CURVES = {
    1: (
        [362, 398, 384, 385, 386, 387, 388, 466, 263],
        [362, 382, 381, 380, 374, 373, 390, 249, 263],
        473,
    ),
    -1: (
        [133, 173, 157, 158, 159, 160, 161, 246, 33],
        [133, 155, 154, 153, 145, 144, 163, 7, 33],
        468,
    ),
}


def lid_ids(template, sign):
    from scipy.optimize import linear_sum_assignment

    ring = np.array(UPPER + LOWER)
    if sign < 0:
        cost = np.linalg.norm(
            template[ring, None] * [-1, 1, 1] - template[None, :3931], axis=2
        )
        _, ring = linear_sum_assignment(cost)
    return ring[: len(UPPER)], ring[len(UPPER) :]


def curve_targets(template, ring, xy):
    # Interpolate in arc length. The FLAME lower ring ends before the canthi.
    sx = template[ring, 0]
    t = (sx - sx[0]) / (sx[-1] - sx[0])
    t = 0.045 + 0.91 * t
    a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    live = np.r_[True, np.diff(a) > 1e-5]
    if a[-1] < 2:
        raise ValueError("Invalid canthus spacing")
    return PchipInterpolator(a[live] / a[-1], xy[live], axis=0)(t)


def lid_modes(p, center, top, bottom):
    from scipy.spatial import cKDTree

    a, b = [cKDTree(p[ids]).query(p)[0] for ids in (top, bottom)]
    upper = 1 / (1 + np.exp(np.clip((a - b) / 1.5, -30, 30)))
    x = (p[:, 0] - center[0]) / 13
    fall = np.exp(-((np.minimum(a, b) / 10) ** 2))
    fall *= np.clip((np.minimum(abs(p[:, 0]), 30) - 1) / 9, 0, 1)
    modes = []
    limits = []

    def add(w, i, lim):
        modes.append((w * fall)[:, None] * np.eye(3)[i])
        limits.append(lim)

    for i in range(3):
        add(1, i, 4.0)
    add(x, 0, 3.0)
    add(x, 1, 2.0)
    for margin in [upper, 1 - upper]:
        for c in [-0.76, 0, 0.76]:
            bell = np.exp(-(((x - c) / 0.62) ** 2))
            add(margin * bell, 1, 3.5)
            add(margin * bell, 2, 3.0)
    return np.stack(modes, -1), np.array(limits)


def optic_markers(center, radius):
    x = 5.9
    return center + np.array(
        [
            [0, 0, radius],
            [-x, 0, np.sqrt(radius**2 - x**2)],
            [x, 0, np.sqrt(radius**2 - x**2)],
        ]
    )


def assembly_fit(
    source,
    f,
    template,
    cameras,
    observations,
    *,
    initial=None,
    confidence=None,
    binocular=False,
):
    skin = source[:3931]
    faces = f[f.max(1) < len(skin)]
    result = source.copy()
    patches = []
    info = {}
    export = {}
    centers = []
    caps = []
    rings = []
    rest_uv = []
    solutions = []
    for sign, start in [(1, 3931), (-1, 4477)]:
        globe = source[start : start + 546]
        center = (globe.max(0) + globe.min(0)) / 2
        radius = float(np.ptp(globe[:, 2]) / 2)
        top, bot = lid_ids(template, sign)
        rings.append(np.r_[top, bot])
        modes, limits = lid_modes(skin, center, top, bot)
        active = (abs(modes).max((1, 2)) > 1e-4) & (sign * skin[:, 0] > 0)
        tri = faces[active[faces].any(1)]
        ix = np.unique(tri)
        u = skin[ix]
        modes[~active] = 0
        local = np.searchsorted(ix, tri)
        # Only exterior lid tissue belongs on the optical shell. Deep socket
        # backing vertices are deliberately inside it on this topology.
        gap = np.linalg.norm(u - center, axis=1) - radius
        margin = np.searchsorted(ix, np.r_[top, bot])
        neighbors = np.flatnonzero(
            (gap > -0.35) & (gap < 1.8) & (u[:, 2] > center[2] + 4)
        )
        near = np.r_[margin, np.setdiff1d(neighbors, margin)]
        assembly = OpticalAssembly(
            center,
            np.array([0.0, 0.0, 1.0]),
            globe,
            optic_markers(center, radius),
            near,
            [4, 4, 4, 0.24, 0.24, 0.09, 0.16],
            radius,
            0.12,
            0.24,
        )
        obs = []
        up, dn, iris = CURVES[sign]
        for j, (m, ref) in enumerate(zip(cameras, observations)):
            cam = np.vstack((m, [0.0, 0.0, 0.0, 1.0]))
            weight = 1 if j == 0 else (0.68 if m[0, 2] * sign < 0 else 0.29)
            trust = np.ones(len(ref)) if confidence is None else confidence[j]
            xy = ref[iris]
            near_iris = ref[iris + 1 : iris + 5]
            left = near_iris[near_iris[:, 0].argmin()]
            right = near_iris[near_iris[:, 0].argmax()]
            obs.append(
                (
                    cam,
                    "optics",
                    np.arange(3),
                    np.stack((xy, left, right)),
                    weight
                    * np.sqrt(trust[iris : iris + 5].mean())
                    * np.array([[1.4, 1.4], [0.7, 0.13], [0.7, 0.13]]),
                )
            )
            for ring, line in [(top, up), (bot, dn)]:
                target = curve_targets(template, ring, ref[line])
                gain = np.sqrt(
                    trust[line][
                        np.linalg.norm(target[:, None] - ref[line], axis=2).argmin(1)
                    ]
                )
                obs.append(
                    (
                        cam,
                        "skin",
                        np.searchsorted(ix, ring),
                        target,
                        weight * gain[:, None] * np.array([0.30, 0.84]),
                    )
                )

        def couple(skin, c, gaps):
            # Stabilize the visible edge in both directions. Allow thicker
            # tissue at the inner corner. Penalize implausible globe dilation.
            target = 1.0 + np.clip(
                (sign * (center[0] - skin[margin, 0]) / radius - 0.55) / 0.4, 0, 1
            )
            return np.r_[
                (gaps[: len(margin)] - target) / 0.66, c[3:5] / 0.085, c[5] / 0.035
            ]

        fit = fit_components(
            u,
            local,
            modes[ix],
            limits,
            obs,
            assembly=assembly,
            prior=1.1,
            coupled=couple,
            quality=dict(min_normal_dot=0.3),
            max_evaluations=24,
            reference=None if initial is None else initial[ix],
        )
        solutions.append((sign, start, assembly, fit, ix, u, obs))
    controls = [item[3]["optical"] for item in solutions]
    if binocular:
        if __package__:
            from .binocular import bundle
        else:
            from binocular import bundle
        controls, export_info = bundle(
            [
                (a, data["positions"], data["optical"])
                for _, _, a, data, *_ in solutions
            ],
            cameras,
            observations,
            CURVES,
            confidence,
        )
        info["binocular"] = export_info
    for (sign, start, assembly, fit, ix, u, obs), c in zip(solutions, controls):
        center, radius, globe = assembly.center, assembly.radius, assembly.shell
        patches.append((ix, fit["positions"]))
        result[start : start + 546] = assembly.transform(globe, c)
        centers.append(center + c[:3])
        # UV coordinates stay attached to the *pre*-transform shell.
        rest_uv.append(globe - center)
        r, t = np.meshgrid(
            np.linspace(0.0001, 6.55, 20), np.arange(64) * 2 * np.pi / 64, indexing="ij"
        )
        cap = np.stack(
            (
                r * np.cos(t),
                r * np.sin(t),
                np.sqrt(radius**2 - r * r) + 0.12 + 0.68 * (1 - (r / 6.55) ** 2) ** 2,
            ),
            -1,
        )
        caps.append(assembly.transform(cap.reshape(-1, 3) + center, c))
        report = fit["report"]
        errors = []
        for cam, kind, indices, target, weight in obs:
            before, after = (
                (u, fit["positions"])
                if kind == "skin"
                else (assembly.markers, assembly.transform(assembly.markers, c))
            )
            errors.append(
                [
                    float(
                        np.linalg.norm(
                            project_camera(v[indices], cam)[0] - target, axis=1
                        ).mean()
                    )
                    for v in (before, after)
                ]
            )
        info[str(sign)] = dict(
            controls=c.tolist(),
            shell=report["shell"],
            attempts=report["attempts"],
            before_after_px=errors,
            radius=radius,
            iterations=int(report["evaluations"]),
        )
    result[:3931], _ = compose_patches(skin, faces, patches, min_normal_dot=0.25)
    export.update(
        eye_centers=np.array(centers),
        eye_caps=np.array(caps),
        eye_coords=np.vstack(rest_uv),
        lid_rings=np.array(rings),
    )
    return result, export, info
