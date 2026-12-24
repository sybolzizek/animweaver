"""Blender regression: clearance projection respects a finite motion budget."""

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.reference_mesh import fitted_clearance

body = np.array([[-1.0, -1.0, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]])
faces = np.array([[0, 1, 2], [0, 2, 3]])
carrier = body * 0.1 + [0, 0, -0.004]
directions = np.tile([0, 0, 1.0], (4, 1))
result, report = fitted_clearance(
    carrier,
    faces,
    directions,
    body,
    faces,
    gap=0.003,
    reach=0.02,
    max_displacement=0.004,
)
assert report["max_displacement"] <= 0.00400001 and report["at_budget"] == 4
assert np.abs(result[:, 2]).max() < 1.0e-7
print("PASS bounded contact")
