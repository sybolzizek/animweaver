"""Bake one camera-independent atlas and record visible evidence for feedback."""

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def support(y, z):
    """Taper the material update in mesh space across chart seams."""

    def smooth(t):
        t = np.clip(t, 0, 1)
        return t * t * (3.0 - 2.0 * t)

    return (
        smooth((z + 28.0) / 55.0)
        * smooth((92.0 - y) / 36.0)
        * smooth((y + 105.0) / 32.0)
    )


def iris_tone(image, landmarks):
    """Estimate diffuse iris pigment from both annuli, excluding glints and lids."""
    patches = []
    for i in (468, 473):
        center = landmarks[i, :2]
        radius = np.median(
            np.linalg.norm(landmarks[i + 1 : i + 5, :2] - center, axis=1)
        )
        if radius < 3:
            continue
        y, x = np.ogrid[: image.shape[0], : image.shape[1]]
        r = np.hypot(x - center[0], y - center[1]) / radius
        pixels = (
            image[(r > 0.49) & (r < 0.81) & (np.abs(y - center[1]) < radius * 0.44)]
            / 255.0
        )
        pixels = pixels[(pixels.max(1) < 0.83) & (pixels.mean(1) > 0.045)]
        if len(pixels) > 9:
            patches.append(np.median(pixels, axis=0))
    if not patches:
        return None
    return np.clip(np.median(patches, axis=0) ** 2.2, 0.009, 0.32).tolist()


def occlusion_support(prob, eye_chin):
    """Feather uncertain hair boundaries in image space before normalising views."""
    occluded = prob[:, :, 13] > 0.26
    if not np.any(occluded):
        return np.ones(occluded.shape, "f")
    distance = cv2.distanceTransform((~occluded).astype("uint8"), cv2.DIST_L2, 5)
    t = np.clip((distance / max(1.0, float(eye_chin)) - 0.022) / 0.105, 0, 1)
    brow = np.clip(prob[:, :, 6:8].sum(2), 0, 1)
    return np.maximum(t * t * (3 - 2 * t), brow * (~occluded))


def project(d, inputs, v, cameras, profile, size=2048, *, parsed=None):
    import atlas
    import xatlas
    from multiview import raw_detect

    f = atlas.F.astype(int)
    skin = atlas.skin
    mapping, triangles, tex = xatlas.parametrize(
        v.astype("f"), f[skin].astype("uint32")
    )
    if not np.array_equal(mapping[triangles], f[skin]):
        raise ValueError("UV indices do not match the fitted topology")
    uv = np.zeros((len(f), 3, 2))
    uv[skin] = tex[triangles]
    np.savez(d / "atlas.npz", uv=uv, **atlas.regions())
    owner, bc = atlas.raster(uv[skin] * [size, -size] + [-0.5, size - 0.5], size, size)
    face = f[skin]
    a, b, c = v[face].transpose(1, 0, 2)
    fn = np.cross(b - a, c - a)
    n = np.zeros_like(v)
    for ix in face.T:
        np.add.at(n, ix, fn)
    n /= np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
    if np.median(n[v[:, 2] > np.percentile(v[:, 2], 98), 2]) < 0:
        n *= -1
    modes = ["front", "oblique", "side"]
    views = [
        atlas.view(inp, v, k, profile.cam if profile else None)
        for k, inp in zip(modes, inputs)
    ]
    tone = views[0][-1]
    if parsed is not None:
        raw = raw_detect(*inputs[0], True)[0]
        good = parsed[0][:, :, 1] > 0.85
        if good.sum() > 100:
            tone = np.median(raw[good], axis=0).astype("f") / 255.0
    pixels = np.zeros((size, size, 3), "f")
    coverage = np.zeros_like(pixels)
    observed = np.zeros((size, size), "f")
    records = []
    for j, (pr, axis, depth, rgb, mask, ref) in enumerate(views):
        raw, lm = raw_detect(*inputs[j], True)
        if j < 2:
            for line in (
                [70, 63, 105, 66, 107, 55, 65, 52, 53, 46],
                [300, 293, 334, 296, 336, 285, 295, 282, 283, 276],
            ):
                brow = cv2.convexHull(lm[line, :2].astype("i"))
                cv2.fillConvexPoly(mask, brow, 0.96)
            for line in [[33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]]:
                cv2.fillConvexPoly(mask, lm[line, :2].astype("i"), 0)
        h, w = mask.shape
        support_map = None
        if parsed is not None:
            prob = parsed[j]
            # A projected fringe or eyeball must not become permanent skin pigment.
            keep = prob[:, :, [1, 2, 6, 7, 8, 9, 10, 11, 12, 17]].sum(2)
            mask *= np.clip((keep - 0.38) / 0.48, 0, 1)
            mask = np.maximum(mask, prob[:, :, [2, 6, 7, 10, 11, 12]].sum(2) * 0.86)
            support_map = occlusion_support(prob, lm[152, 1] - lm[[468, 473], 1].mean())
            if j == 0:
                ref = tone
        mask = cv2.GaussianBlur(mask, (5, 5), 1.4)
        rgb = 0.76 * rgb + 0.24 * (raw.astype("f") / 255)
        rgb += (rgb - cv2.GaussianBlur(rgb, (0, 0), 1.2)) * 0.25
        rgb *= np.clip(tone / (ref + 0.001), 0.87, 1.12)
        # The preview is rendered through the undistorted orthographic camera.
        if j < 2:
            M = cameras[j]
            screen = (v @ M[:, :3].T + M[:, 3]) / np.array([w, h])
        evidence = []
        for row in range(0, size, 48):
            y, x = np.where(owner[row : row + 48] >= 0)
            if not len(x):
                continue
            y += row
            tri = face[owner[y, x]]
            weights = bc[y, x, :, None]

            def interp(values):
                return (values[tri] * weights).sum(axis=1)

            u = interp(pr)
            X, Y, Z = interp(v).T
            X = np.abs(X)
            xx, yy = np.rint(u[:, :2]).astype(int).T
            xx = xx.clip(0, w - 1)
            yy = yy.clip(0, h - 1)

            def sat(t):
                return np.clip(t, 0.0, 1.0)

            vis = sat((interp(n) @ axis - 0.09) / 0.91) ** 3 * sat(
                (u[:, 2] - depth[yy, xx] + 4) / 3
            )
            weight = vis * mask[yy, xx] * [2.3, 1.0, 0.63][j]
            if j == 1:
                weight *= 0.18 + 0.82 * sat((X - 14) / 35)
            if j == 2:
                weight *= sat((X - 34) / 18)
            if support_map is not None:
                trust = support_map[yy, xx]
                # Normalising even a tiny isolated vote would retain a solid
                # strand-shaped shadow. Keep the confidence after division.
                weight *= trust
                observed[y, x] = np.maximum(observed[y, x], trust * sat(weight / 0.08))
            color = np.concatenate(
                [
                    cv2.remap(
                        rgb,
                        chunk.astype("f").reshape(-1, 1, 2),
                        None,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    ).reshape(-1, 3)
                    for chunk in np.array_split(u[:, :2], 1 + len(x) // 30000)
                ]
            )
            pixels[y, x] += weight[:, None] * color
            coverage[y, x, j] = weight
            if j < 2:
                reliability = weight * support(Y, Z)
                good = reliability > 0.0005
                evidence.append(
                    np.c_[
                        x[good],
                        y[good],
                        interp(screen)[good],
                        reliability[good],
                        color[good],
                    ].astype("f")
                )
        if evidence:
            rows = np.concatenate(evidence)
            np.save(d / f"evidence{j}.npy", rows)
            records.append(dict(width=w, height=h, samples=len(rows)))
    valid = owner >= 0
    y, x = np.where(valid)
    p = (v[face[owner[y, x]]] * bc[y, x, :, None]).sum(1)
    alpha = np.clip(coverage[y, x].sum(1) / 0.17, 0, 1)
    if parsed is not None:
        alpha = np.minimum(alpha, observed[y, x])
    alpha *= (
        np.clip((p[:, 1] + 104) / 23, 0, 1)
        * np.clip((91 - p[:, 1]) / 18, 0, 1)
        * np.clip((p[:, 2] + 32) / 32, 0, 1)
    )
    source = pixels[y, x] / np.maximum(coverage[y, x].sum(1, keepdims=True), 1e-6)
    pixels[y, x] = alpha[:, None] * source + (1 - alpha[:, None]) * tone
    nearest = distance_transform_edt(
        ~valid, return_indices=True, return_distances=False
    )
    pixels = pixels[tuple(nearest)]
    Image.fromarray(np.clip(pixels * 255, 0, 255).astype("uint8")).save(
        d / "Diffuse.png"
    )
    np.save(d / "valid.npy", valid)
    return records, coverage.sum((0, 1), dtype=float).tolist()
