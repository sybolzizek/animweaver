from check_detail import grid
from surface_edit import transfer_detail
import numpy as np
from pathlib import Path

out = Path(__file__).resolve().parents[3] / "experiments/surface-diagnostics"
out.mkdir(exist_ok=True)
p, f = grid(181)
x, y, _ = p.T
r = np.hypot(x, y)
a = np.arctan2(y, x)


def ridge(d, w=0.016):
    return np.exp(-((d / w) ** 2))


z = 0.036 * ridge(r - 0.798) + 0.022 * ridge(r - 0.85) + 0.028 * ridge(r - 0.145)
for j in [0, np.pi]:
    z += 0.035 * ridge(r - 0.505 - 0.188 * np.cos(8 * a + j), 0.023)
z += 0.024 * ridge(r - 0.24 - 0.045 * np.cos(8 * a), 0.019) + 0.06 * ridge(r, 0.094)
z += 0.018 * ridge(np.maximum(abs(x), abs(y)) - 0.94)
z += 0.009 * ridge(r - 0.896, 0.02) * (1 + np.sin(70 * a))
high = p.copy()
high[:, 2] = z
theta = x * 1.18
q = np.stack([np.sin(theta) / 1.18, y, (np.cos(theta) - 1) / 1.18], 1)
result = transfer_detail(p, high, q, f, scales=[0.024, 0.11])
np.savez(out / "relief.npz", flat=high, smooth=q, bent=result["positions"], triangles=f)
print(
    result["report"]["reconstruction_error_max"],
    result["report"]["rotation_length_error_max"],
)
