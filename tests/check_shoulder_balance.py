"""Numerical regression for a mirrored nonmatching prosthesis and an animated arm."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from operators.shoulder_balance import balance


def fixture():
    joints = np.array([[-1., 0., 0.], [-1., 0., -1.], [-1., -1., -1.]])
    t, a = np.mgrid[-0.2:1.0:31j, 0:2*np.pi:24j]
    radial = np.c_[-np.cos(a.ravel()), np.sin(a.ravel()), np.zeros(a.size)]
    rest = joints[0] + .22 * radial
    rest[:, 2] -= t.ravel()
    w = np.zeros((len(rest), 2))
    w[:, 0] = 1
    raised = radial * np.exp(-((t.ravel() - 0.08) / .18) ** 2)[:, None] * .062
    # One unattached point near the arm must never change on the skin.
    w[-1] = 0
    rest[-1] = rest[0]
    return rest, raised, w, joints


def test_shell_balance():
    p, raised, w, joints = fixture()
    change, shell = balance(p, raised, w, joints, profile_gain=.55, drop=.05)
    mirror = np.array([-1, 1, 1])
    lining = p * mirror
    outer = lining + .01 * raised * mirror
    moved = shell(lining)
    cap = np.argmin(p[:, 0] + p[:, 2]**2)
    assert change[cap, 0] > .025 and moved[cap, 0] > .025
    assert moved[cap, 2] > .03
    assert np.linalg.norm(shell(outer) - moved, axis=1).max() < .001
    assert not change[p[:, 2] < -.82].any()
    assert not change[-1].any()
    assert not shell(joints[1:] * mirror + [0, 0, -2]).any()
    # Unit conversion must affect both skin and secondary layers equally.
    scaled, resized = balance(p*10, raised*10, w, joints*10, profile_gain=.55, drop=.5)
    np.testing.assert_allclose(scaled, change*10, atol=1.e-7)
    np.testing.assert_allclose(resized(lining*10), moved*10, atol=1.e-7)


def test_registration_errors():
    p, relief, w, joints = fixture()
    for invalid in (np.zeros_like(w), w[:-1], w + np.nan):
        with np.testing.assert_raises(ValueError):
            balance(p, relief, invalid, joints, profile_gain=.55, drop=.05)


if __name__ == "__main__":
    test_shell_balance()
    test_registration_errors()
