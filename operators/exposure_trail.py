"""Discrete afterimages from the actual exposures of a locked camera take."""

import numpy as np


class ExposureTrail:
    """Retain only previous performance mattes. Current opaque pixels occlude echoes.
    Plates use float display intensities 0..255. The supplied channel order is preserved.
    """

    def __init__(self, colors, *, lifetime=18, shimmer=2, intensity=0.85):
        self.palette = np.asarray(colors, dtype=np.float32)
        if (
            self.palette.ndim != 2
            or self.palette.shape[1] != 3
            or len(self.palette) < 2
            or not np.isfinite(self.palette).all()
            or not np.isfinite([lifetime, shimmer, intensity]).all()
            or lifetime <= 0
            or shimmer < 0
            or intensity < 0
        ):
            raise ValueError("Invalid exposure settings")
        self.lifetime = lifetime
        self.shimmer = shimmer
        self.intensity = intensity
        self.layers = []
        self.shape = None

    def expose(self, frame, rgb, matte):
        import cv2 as cv

        if self.layers and self.layers[-1][0] >= frame:
            raise ValueError("Exposures must increase")
        if rgb.shape != (*matte.shape, 3) or matte.ndim != 2 or matte.dtype != np.uint8:
            raise ValueError("Expected a matching 8-bit matte")
        if self.shape is not None and rgb.shape != self.shape:
            raise ValueError("Gate changed")
        self.shape = rgb.shape
        alpha = cv.GaussianBlur(matte, (3, 3), 0.64).astype("f") / 255.0
        self.layers = [t for t in self.layers if t[0] > frame - self.lifetime]
        x, y, w, h = cv.boundingRect(matte)
        if not w:
            raise ValueError("Empty matte")
        roi = np.s_[max(0, y - 11) : y + h + 11, max(0, x - 48) : x + w + 48]
        z = alpha[roi].copy()
        value = rgb[roi].astype("f").mean(2)
        ink = cv.dilate(z, np.ones((3, 3), "uint8")) - cv.erode(
            z, np.ones((3, 3), "uint8")
        )
        halo = cv.GaussianBlur(ink, (13, 13), 3.2)
        pattern = (
            (0.11 + np.minimum(0.59, value / 245.0)) * z
            + ink * 0.70
            + halo * 0.45
            + cv.blur(z, (67, 1)) * 0.065
        )
        self.layers.append((frame, roi, z, pattern))
        self.front = alpha

    def over(self, frame, rgb, fade=1.0):
        if not self.layers or self.shape != rgb.shape or frame < self.layers[-1][0]:
            raise ValueError("Need a current exposure in the same gate")
        if not 0 <= fade <= 1:
            raise ValueError("Invalid fade")
        result = rgb.astype("f", copy=True)
        for stamp, roi, z, pattern in self.layers[:-1]:
            t = (frame - stamp) / self.lifetime
            if t >= 1:
                continue
            p = t * (len(self.palette) - 1)
            i = int(p)
            color = self.palette[i] * (1 - p + i) + self.palette[i + 1] * (p - i)
            gain = fade * self.intensity * (1 - t) ** 1.2
            ripple = np.arange(z.shape[0], dtype="f")
            step = np.rint(
                self.shimmer
                * (1 + t)
                * np.sin(0.8 * stamp + np.floor(ripple / 11.25) * 7.321)
            ).astype("i")
            shifted = np.clip(
                np.arange(z.shape[1])[None, :] + step[:, None], 0, z.shape[1] - 1
            )
            part = pattern[np.arange(len(z))[:, None], shifted]
            mask = (1 - self.front[roi]) * gain
            target = result[roi]
            target *= 1 - (0.56 * z * mask)[:, :, None]
            target += color * (mask * part)[:, :, None]
        return result


class ShutterBank:
    """Depth-ordered photographic afterimages from a locked-off, articulated take.
    Positions are projected feature coordinates in pixels. Tint is in plate order.
    History is sampled by travelled distance, independent of delivery time.
    """

    def __init__(self, palette, spacing, *, retention=4):
        self.palette = np.asarray(palette, dtype="f")
        if (
            self.palette.ndim != 2
            or self.palette.shape[1] != 3
            or len(self.palette) < 2
            or not np.isfinite(self.palette).all()
            or not np.isfinite(spacing)
            or spacing <= 0
            or retention < 1
        ):
            raise ValueError("Invalid shutter response")
        self.spacing = float(spacing)
        self.count = retention
        self.taps = []
        self.plates = {}
        self.shape = None
        self.distance = 0.0
        self.prev = None

    def add(self, frame, plate, matte, point):
        import cv2 as cv

        pt = np.asarray(point, float)
        if (
            pt.shape != (2,)
            or not np.isfinite(pt).all()
            or matte.ndim != 2
            or matte.dtype != np.uint8
            or plate.shape != (*matte.shape, 3)
            or (self.shape and self.shape != matte.shape)
        ):
            raise ValueError("Plate, anchor and matte must share the same gate")
        if self.plates and frame <= max(self.plates):
            raise ValueError("Duplicate or reversed exposure")
        if not matte.any():
            raise ValueError("Empty holdout")
        self.shape = matte.shape
        if self.prev is not None:
            self.distance += float(np.linalg.norm(pt - self.prev))
        self.prev = pt
        if (
            not self.taps
            or self.distance - self.plates[self.taps[-1]][2] >= self.spacing * 0.92
        ):
            self.taps.append(frame)
        alpha = cv.GaussianBlur(matte, (3, 3), 0.52).astype("f") / 255.0
        self.plates[frame] = (
            np.asarray(plate, dtype="f").copy(),
            alpha,
            self.distance,
            pt,
        )

    def composite(self, frame, base, *, gain=1.0, reflection=0.0):
        import cv2 as cv

        if (
            frame not in self.plates
            or base.shape != (*self.shape, 3)
            or gain < 0
            or not 0 <= reflection <= 1
        ):
            raise ValueError("Missing exposure or invalid intensity")
        _, front, odometer, pt = self.plates[frame]
        result = np.asarray(base, dtype="f").copy()
        taps = [k for k in self.taps if k < frame]
        if not taps or gain == 0:
            return result
        h, w = self.shape
        # Work on just the swept area. Keep the live subject, foreground and skyline clean.
        bounds = cv.boundingRect(
            np.maximum.reduce([self.plates[k][1] > 0.015 for k in taps]).astype("uint8")
        )
        x, y, s, t = bounds
        r = np.s_[max(0, y - 28) : h, max(0, x - 72) : min(w, x + s + 82)]
        target = result[r]
        H, W = target.shape[:2]
        Y, X = np.indices((H, W), dtype="f")
        light = np.zeros_like(target)
        density = np.zeros((H, W), "f")
        vx = 1 if pt[0] >= self.plates[taps[0]][3][0] else -1
        # Integrate a second, low-energy shutter across intermediate poses. Only
        # recorded luminance and geometry drive the directional scatter.
        for key, (image, mask, dist, _) in self.plates.items():
            age = (odometer - dist) / self.spacing
            if key >= frame or age > self.count + 1.0:
                continue
            tint = self.palette[min(int(age * 0.78), len(self.palette) - 1)]
            amt = gain * min(1.0, age * 2) * np.exp(-age * 0.52)
            lit = (np.maximum(image[r].max(2) - 36, 0) / 177) ** 1.46 * mask[r]
            light += tint * (lit * amt * 0.14)[:, :, None]
            density += mask[r] * (0.082 * amt)
        fog = cv.GaussianBlur(density, (0, 0), 5.0)
        # Two-dimensional refraction of the background. Nothing is translated to stand in for a pose.
        gx = cv.Sobel(fog, cv.CV_32F, 1, 0)
        gy = cv.Sobel(fog, cv.CV_32F, 0, 1)
        back = cv.remap(
            target,
            X + vx * 13 * fog + gx * 26,
            Y + gy * 9,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        comp = back.copy()
        for key in taps:
            image, mask, dist, _ = self.plates[key]
            age = (odometer - dist) / self.spacing
            if age > self.count + 0.8:
                continue
            fade = np.clip(age * 1.85, 0, 1) * np.clip(
                (self.count + 0.8 - age) / 1.42, 0, 1
            )
            strength = float(fade * gain * np.exp(-0.247 * age))
            if strength <= 0.002:
                continue
            color = np.clip(
                (age - 0.55) * (len(self.palette) - 1) / self.count,
                0,
                len(self.palette) - 1.001,
            )
            i = int(color)
            dye = self.palette[i] * (1.0 - color + i) + self.palette[i + 1] * (
                color - i
            )
            a = mask[r]
            im = image[r]
            diff = im - cv.GaussianBlur(im, (0, 0), 2.4)
            # Preserve detail, metal glints and the practical flame through the film response.
            lum = np.maximum(im.mean(2), 1) / 255.0
            subject = (
                im * 0.6 + diff * 0.6 + dye * (0.19 + 0.89 * lum**0.77)[:, :, None]
            )
            alpha = (0.65 * strength * a)[:, :, None]
            comp += (subject - comp) * alpha
            light += dye * (a * strength * (0.05 + 0.42 * lum**1.85))[:, :, None]
            if reflection:
                floor = np.flatnonzero((a > 0.33).any(axis=1))
                if len(floor) and floor[-1] < H - 2:
                    line = int(floor[-1])
                    sample = 2 * line - Y
                    factor = (Y > line) * np.exp(np.minimum(0, (line - Y) / 35.0))
                    reflected = cv.remap(
                        a * lum**0.56,
                        X + np.sin(2.24 * Y) * 2.4,
                        sample,
                        cv.INTER_LINEAR,
                    )
                    light += (
                        dye * (reflected * factor * strength * reflection)[:, :, None]
                    )
        # Directional, spectrally dispersed shutter flares come from actual highlights.
        light = cv.GaussianBlur(light, (0, 0), 1.05)
        streak = cv.blur(light, (55, 2))
        spread = cv.GaussianBlur(
            cv.resize(light, None, fx=0.25, fy=0.25, interpolation=cv.INTER_AREA),
            (0, 0),
            4.1,
        )
        comp += 0.8 * light + 0.74 * streak + 0.55 * cv.resize(spread, (W, H))
        comp[:, :, 0] += (
            cv.remap(streak[:, :, 0], X + vx * 4.0, Y, cv.INTER_LINEAR) * 0.45
        )
        comp[:, :, 2] += (
            cv.remap(streak[:, :, 2], X - vx * 3.0, Y, cv.INTER_LINEAR) * 0.38
        )
        target += (comp - target) * (1.0 - front[r])[:, :, None]
        return result


def short_shutter(before, plate, after, *, angle=105.0, limit=14.0):
    """Short film exposure approximated from two-sided motion; no adjacent-frame dissolve.
    Reject opposing flows and extreme travel at occlusions. Operates within one take.
    """
    import cv2 as cv

    # A NumPy scalar (e.g. an observed velocity) otherwise promotes the
    # displacement grid to float64, which OpenCV remap cannot consume.
    angle, limit = float(angle), float(limit)
    h, w = plate.shape[:2]
    if (
        any(im.shape != plate.shape for im in (before, after))
        or not 0 <= angle <= 360
        or limit <= 0
    ):
        raise ValueError("Invalid shutter gate")
    if not angle:
        return plate.copy()
    flow = cv.DISOpticalFlow_create(cv.DISOPTICAL_FLOW_PRESET_MEDIUM)

    def luminance(a):
        return cv.resize(
            cv.cvtColor(a, cv.COLOR_BGR2GRAY),
            (w // 2, h // 2),
            interpolation=cv.INTER_AREA,
        )

    mid = luminance(plate)
    v = flow.calc(mid, luminance(after), None)
    u = flow.calc(mid, luminance(before), None)
    # Convert from two half-resolution displacements to one full-resolution velocity.
    power = np.linalg.norm(v - u, axis=2)
    wgt = np.clip(
        1.22 - 1.1 * np.linalg.norm(u + v, axis=2) / (power + 1.0), 0.0, 1.0
    ) * np.clip((power - 1.25) / 3.0, 0.0, 1.0)
    field = (v - u) * (wgt * np.minimum(angle / 720.0, limit / (power + 0.01)))[
        :, :, None
    ]
    if np.max(abs(field)) < 0.1:
        return plate.copy()
    delta = cv.resize(field, (w, h))
    y, x = np.indices((h, w), dtype="f")
    image = plate.astype("f") * 0.28
    for t in (-1.0, -0.59, -0.29, 0.29, 0.59, 1.0):
        m = cv.remap(
            plate,
            x + t * delta[:, :, 0],
            y + t * delta[:, :, 1],
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REFLECT,
        )
        image += m * 0.12
    return (image + 0.5).astype("uint8")


def protect_specular(lit, under, *, threshold=186, strength=0.9):
    """Recover saturated areas using a matching, dimmer reflection exposure."""
    import cv2 as cv

    if lit.shape != under.shape or not 0 <= strength <= 1 or not 0 < threshold < 255:
        raise ValueError("Mismatched bracket")
    a = lit.astype("f")
    b = under.astype("f")
    white = a.min(2)
    delta = np.maximum(white - b.max(2), 0)
    # Only lift the rejection mask in the presence of new neutral highlights.
    window = np.clip(
        (white - threshold) / (245.0 - min(244.0, threshold)), 0.0, 1.0
    ) * np.clip((delta - 38) / 75.0, 0.0, 1.0)
    support = cv.dilate(window, cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9)))
    weight = np.maximum(window, cv.GaussianBlur(support, (9, 9), 1.65) * 0.98)
    return a + (b - a) * (strength * weight)[:, :, None]
