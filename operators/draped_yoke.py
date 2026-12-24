"""Periodic elliptical garment loft. Radii and height in scene units."""

from math import sin, cos, tau


def draped_yoke(
    inner, outer, *, gather=0.0, folds=16, drop=0.0, bias=0.0, offset=0.0, power=1.0
):
    """Return a UV sampler. Inner/outer are (lateral radius, depth radius, z).
    Positive drop lowers center front. Folds fade at the inner attachment.
    """
    if (
        int(folds) != folds
        or folds < 1
        or power <= 0
        or min(*inner[:2], *outer[:2]) <= abs(gather) * 1.5
    ):
        raise ValueError("Invalid ring dimensions or fold count")

    def sample(u, v):
        a = tau * u
        x, y, z = [p + (q - p) * v for p, q in zip(inner, outer)]
        z = inner[2] + (outer[2] - inner[2]) * v**power
        w = (
            gather
            * v
            * (sin(folds * a + 3 * v) + 0.38 * sin((2 * folds + 1) * a - 2 * v))
        )
        return (
            (x + w) * sin(a),
            offset - (y + w) * cos(a),
            z - drop * cos(a) + bias * sin(3 * a + 4 * v) * v,
        )

    return sample
