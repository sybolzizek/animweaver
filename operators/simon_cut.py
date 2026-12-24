"""FreeSewing Simon long sleeve adapter. Metres in 3D, mm and degrees in Simon."""

import json
from pathlib import Path
import subprocess
import numpy as np
from . import section_wear, sleeved_cut
from .pattern_cut import matched_edges, panel_grid
from .tailoring import Pattern


def measurements(body, bones, *, waist, hips, armpit, bust):
    """Estimate on an upright symmetric A pose. Heights in metres, wrist at joint."""
    from scipy.spatial import ConvexHull

    p = np.asarray(body)
    a, e, w = np.array(bones["L"])
    z = bones["neck"][2]
    sh = abs(a[0])
    form = section_wear.measure(
        p[abs(p[:, 0]) < sh], dict(chest=bust, waist=waist, hips=hips), band=0.012
    )

    def around(origin, axis, r):
        delta = p - origin
        axis = axis / np.linalg.norm(axis)
        u = np.cross(axis, [0, 1, 0])
        u /= np.linalg.norm(u)
        v = np.cross(axis, u)
        ring = delta[(abs(delta @ axis) < 0.012) & (np.linalg.norm(delta, axis=1) < r)]
        return ConvexHull(ring @ np.stack([u, v], 1)).area

    # Shoulder seam endpoint on top of the deltoid, beyond the joint center.
    biceps = around(0.52 * a + 0.48 * e, e - a, 0.09)
    tip = sh + biceps / (4 * np.pi)
    top = p[(abs(p[:, 0] - tip) < 0.015) & (abs(p[:, 1] - a[1]) < 0.05), 2].max()
    raw = dict(
        biceps=biceps,
        shoulderToShoulder=2 * tip,
        shoulderToWrist=np.linalg.norm(e - [tip, a[1], top]) + np.linalg.norm(w - e),
        wrist=around(w, w - e, 0.055),
        neck=around(
            np.asarray(bones["neck"]) + [0, 0, 0.022], np.array([0, 0, 1]), 0.084
        ),
        hpsToBust=z - bust,
        hpsToWaistBack=z - waist,
        waistToArmpit=armpit - waist,
        waistToHips=waist - hips,
        **{k: v["girth"] for k, v in form.measures.items()},
    )
    return dict(
        {k: round(float(v * 1000), 1) for k, v in raw.items()},
        shoulderSlope=round(
            float(np.degrees(np.arctan2(z - top, tip - raw["neck"] / (2 * np.pi)))), 1
        ),
    )


def draft(measures, options=None, *, svg=False):
    script = Path(__file__).with_name("freesewing") / "draft.mjs"
    proc = subprocess.run(
        ["node", str(script)],
        input=json.dumps(
            dict(measurements=measures, options=options or {}, svg=svg), allow_nan=False
        ),
        capture_output=True,
        encoding="utf8",
        timeout=45,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr[-1500:])
    return json.loads(proc.stdout)


def length(line):
    return np.linalg.norm(np.diff(line, axis=0), axis=1).sum()


def panels(data, split=5):
    """Closed center front. Merge back yoke, extend sleeve through cuff band."""
    if data["unit"] != "mm":
        raise ValueError("expected millimetres")

    def curve(k, name):
        xy = np.asarray(data[k][name], float) * 0.001
        return xy[np.r_[True, np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-10]]

    def sample(line, n):
        return matched_edges(line, line, n)[0]

    out = {}
    cap = curve("sleeve", "cap")
    front, back = [curve(k, "arm") for k in ("front", "back")]
    ratio = length(front) / (length(front) + length(back))
    # Equal numbers of segments on each half, preserve actual front/back lengths.
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cap, axis=0), axis=1))]
    capgrid = np.column_stack(
        [
            np.interp(
                np.r_[np.linspace(0, ratio, 13), np.linspace(ratio, 1, 13)[1:]] * t[-1],
                t,
                y,
            )
            for y in cap.T
        ]
    )
    for key in ["front", "back"]:
        neck = sample(curve(key, "neck"), split + 1)
        arm = sample(curve(key, "arm"), 13)
        line = curve(key, "side")
        # A cropped straight hem can double back from Simon's hip station.
        # Stop at the first crossing, keeping the actual hem endpoint.
        if line[-2, 1] >= line[-1, 1]:
            stop = np.flatnonzero(line[:, 1] >= line[-1, 1])[0]
            if stop < 2:
                raise ValueError("Hem above side seam")
            line = np.vstack([line[:stop], line[-1]])
        side = sample(line, 21)
        hem = sample(curve(key, "hem"), 17)
        top = np.vstack([neck, np.linspace(neck[-1], arm[0], 17 - split)[1:]])
        pit = np.linspace([0, side[0, 1]], side[0], 17)
        upper = panel_grid(top, pit, np.linspace(top[0], pit[0], 13), arm)
        lower = panel_grid(pit, hem, np.linspace(pit[0], hem[0], 21), side)
        out[key] = np.vstack([upper, lower[1:]])
    wrist = sample(curve("sleeve", "wrist"), 25)
    end = wrist + [0, data["sleeve"]["band"] * 0.001]

    def strip(a, b, n):
        return panel_grid(
            a, b, np.linspace(a[0], b[0], n), np.linspace(a[-1], b[-1], n)
        )

    out["sleeve"] = np.vstack([strip(capgrid, wrist, 26), strip(wrist, end, 4)[1:]])
    return out


def block(body, bones, data, *, ease=0.024):
    """Reuse socket topology and placement only. Never rescale seam lengths to fit."""
    length = data["front"]["hem"][0][1] * 0.001
    cuff = (
        data["measurements"]["wrist"]
        * (1 + data["options"].get("cuffEase", 0.2))
        * 0.001
        / (2 * np.pi)
    )
    base, split = sleeved_cut.block(
        body, bones, set_in=True, ease=ease, length=length, drop=0, cuff=cuff
    )
    flat = panels(data, split)
    out = Pattern()
    for key, (ids, _, xyz, faces, _) in base.parts.items():
        out.panel(
            key,
            flat[key[:-1]],
            xyz.reshape(*ids.shape, 3),
            flip=faces[0, 0] != ids[0, 0],
        )
    out.sew(*base.arrays()[3].T)
    return out, sleeved_cut.mounts(out, split)
