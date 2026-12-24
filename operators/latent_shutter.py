"""Spaced holdout exposures with timed extinction for a locked-off live plate."""

import numpy as np
from .exposure_trail import ShutterBank


class LatentShutter(ShutterBank):
    """Expose only separated silhouettes, preserving shape and practical highlights.

    Spacing is in pixels, lifetime in frames. A held landing still decays.
    The live occluder always wins. Source and output use the same channel order.
    """

    def __init__(self, palette, spacing, *, retention=3, lifetime=14):
        super().__init__(palette, spacing, retention=retention)
        if lifetime <= 0 or not np.isfinite(lifetime) or int(retention) != retention:
            raise ValueError("Invalid shutter duration")
        self.lifetime = float(lifetime)

    def _history(self, frame):
        now = self.plates[frame]
        valid = []
        for k in self.taps:
            if k >= frame or frame - k >= self.lifetime:
                continue
            travel = now[2] - self.plates[k][2]
            motion = np.linalg.norm(now[3] - self.plates[k][3])
            if travel < 0.13 * self.spacing or motion < 0.09 * self.spacing:
                continue
            valid.append(k)
        return valid[-self.count :]

    def composite(self, frame, base, *, gain=1.0, reflection=0.32):
        import cv2 as cv

        if (
            frame not in self.plates
            or base.shape != (*self.shape, 3)
            or not 0 <= reflection <= 1
            or not np.isfinite(gain)
            or gain < 0
        ):
            raise ValueError("Missing exposure, mismatched gate or invalid gain")
        target = np.asarray(base, dtype="f").copy()
        history = self._history(frame)
        if not history or not gain:
            return target
        _, live, dist, at = self.plates[frame]
        h, w = self.shape
        # All rays are accumulated in this pass, divided by optical thickness.
        # Prevent several exposures of a chrome prop from clipping to a blob.
        bounds = cv.boundingRect(
            np.maximum.reduce([self.plates[k][1] > 0.04 for k in history]).astype(
                "uint8"
            )
        )
        x, y, dx, dy = bounds
        pad = max(4, int(0.041 * w))
        r = np.s_[max(0, y - pad) : h, max(0, x - pad) : min(w, x + dx + pad)]
        canvas = target[r]
        length, width = canvas.shape[:2]
        Y, X = np.indices((length, width), dtype="f")
        transmitted = canvas.copy()
        energy = np.zeros_like(canvas)
        fog = np.zeros((length, width), "f")
        scatter = np.zeros_like(canvas)
        for key in history:
            image, mask, d0, pos = self.plates[key]
            a = mask[r]
            t = (frame - key) / self.lifetime
            cells = (dist - d0) / self.spacing
            progress = min(1.0, max(0.0, (cells - 0.13) / 0.64))
            amount = float(
                progress
                * (1.0 - t * t) ** 1.7
                * np.exp(-0.145 * max(0, cells - 1))
                * gain
            )
            spectral = np.clip(0.52 * t + 0.48 * (cells - 0.75) / self.count, 0, 1) * (
                len(self.palette) - 1
            )
            i = min(int(spectral), len(self.palette) - 2)
            dye = (
                self.palette[i] * (1.0 - spectral + i)
                + self.palette[i + 1] * (spectral - i)
            ).astype("f")
            # Relative exposure and wet reflectance come from the historical
            # rendered subject, preserving the dark side and the skin highlight.
            im = image[r]
            y0 = np.minimum(1, im.mean(axis=2) / 223.0)
            peak = (im.max(axis=2) / 255.0) ** 2
            rim = np.maximum(a - cv.GaussianBlur(a, (0, 0), max(0.84, w * 0.0027)), 0)
            body = (
                im * 0.45
                + dye * (0.10 + 0.76 * y0**0.78)[:, :, None]
                + 0.29 * (im - cv.GaussianBlur(im, (0, 0), 1.36))
            )
            edge = rim * 0.57 + peak * 0.21 * a
            delta = at - pos
            speed = max(1.0, float(np.linalg.norm(delta)))
            vx, vy = (delta / speed).astype("f")
            thick = cv.GaussianBlur(a, (0, 0), max(0.76, w * 0.0026))
            # Narrow refraction of the background at the trailing edge only.
            density = thick * (1.0 - thick) * amount
            fog += a * amount
            displaced = cv.remap(
                transmitted,
                X + vx * 21 * density,
                Y + vy * 21 * density,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REFLECT,
            )
            opacity = np.minimum(0.86, 0.78 * amount * a)[:, :, None]
            transmitted = displaced + (body - displaced) * opacity
            energy += dye * (edge * amount)[:, :, None]
            # Integrate only emission through the shutter. No sliding cutout.
            for u in (0.18, 0.37, 0.6, 0.89):
                ray = np.float32(min(speed, 0.064 * w) * u)
                scatter += (
                    dye
                    * (
                        cv.remap(edge, X - ray * vx, Y - ray * vy, cv.INTER_LINEAR)
                        * amount
                        * 0.09
                        * (1.0 - 0.64 * u)
                    )[:, :, None]
                )
            if reflection:
                floor = np.flatnonzero((a > 0.62).any(axis=1))
                if len(floor) and floor[-1] + 1 < length:
                    line = floor[-1]
                    dist_y = (Y - float(line)).astype("f")
                    f = (dist_y > 0) * np.exp(-np.maximum(0, dist_y) / (0.077 * h))
                    shimmer = cv.remap(
                        (a * (0.22 + y0) + rim) * amount,
                        X + np.sin(2.13 * Y + 0.011 * X) * 1.65,
                        Y - 2.0 * dist_y,
                        cv.INTER_LINEAR,
                    )
                    energy += (
                        dye
                        * (cv.GaussianBlur(shimmer, (7, 5), 1.7) * f * reflection)[
                            :, :, None
                        ]
                    )
        light = energy + cv.GaussianBlur(scatter, (7, 3), 1.65)
        light += cv.GaussianBlur(energy, (0, 0), max(1.0, w * 0.006)) * 0.62
        light /= 1.0 + 0.28 * fog[:, :, None]
        transmitted += light / (1.0 + light / 128.0)
        # Preserve sharp speculars and protect the live contact shadow.
        hole = np.maximum(live[r], (live[r] >= 0.985).astype("f"))
        canvas += (transmitted - canvas) * (1.0 - hole)[:, :, None]
        return target
