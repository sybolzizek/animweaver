"""Optional MuJoCo backend for baking a collection of convex rigid bodies.
All geometry in metres, Z up. Inputs and output use world-space transforms.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class ContactBake:
    seconds: np.ndarray
    positions: np.ndarray
    rotations: np.ndarray  # wxyz; quaternion sign unwrapped
    contacts: list  # (second, body A (-1 for ground), body B, xyz, impulse N s)


def rigid_contacts(
    hulls,
    masses,
    positions,
    rotations,
    velocities,
    spins,
    seconds,
    *,
    friction=0.48,
    damping=0.48,
    dt=0.00025,
    gravity=9.81,
):
    """Bake motion at requested nonuniform times. Hulls are body-local vertex clouds.

    velocities are world linear velocity of the body origin and spins world
    angular velocity (rad/s). Supply non-overlapping convex parts. Simulates
    impact and sliding, not material fracture. Requires optional mujoco and scipy.
    """
    import mujoco as mj
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation

    n = len(hulls)
    times = np.asarray(seconds, float)
    if (
        not n
        or times.ndim != 1
        or not times.size
        or not np.isfinite(times).all()
        or times[0] < 0
        or (np.diff(times) <= 0).any()
    ):
        raise ValueError("Expected bodies and strictly increasing nonnegative seconds")

    def array(a, shape):
        v = np.asarray(a, float)
        if v.shape != shape or not np.isfinite(v).all():
            raise ValueError(f"Expected finite array {shape}")
        return v

    m = array(masses, (n,))
    pos = array(positions, (n, 3))
    q = array(rotations, (n, 4))
    vel = array(velocities, (n, 3))
    omega = array(spins, (n, 3))
    if (m <= 0).any() or not (
        0 < dt <= 0.01 and damping > 0 and friction > 0 and gravity > 0
    ):
        raise ValueError("Expected positive masses, timestep and contact parameters")
    r = Rotation.from_quat(q[:, [1, 2, 3, 0]])
    assets, bodies = [], []
    for i, cloud in enumerate(hulls):
        a = array(cloud, (len(cloud), 3))
        verts = a[ConvexHull(a).vertices]
        data = " ".join("%.10g" % v for v in verts.flat)
        assets.append(f'<mesh name="m{i}" inertia="convex" vertex="{data}"/>')
        bodies.append(
            f'<body><freejoint/><geom type="mesh" mesh="m{i}" mass="{m[i]}"/></body>'
        )
    xml = f"""<mujoco>
      <option timestep="{dt}" gravity="0 0 {-gravity}" iterations="60" cone="elliptic"/>
      <default><geom condim="4" friction="{friction} .001 .0001"
        solref="{3.4 * dt} {damping}" solimp=".93 .99 .0002"/></default>
      <asset>{"".join(assets)}</asset>
      <worldbody><geom type="plane" size="0 0 .1"/>{"".join(bodies)}</worldbody>
    </mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    state = mj.MjData(model)
    state.qpos.reshape(n, 7)[:] = np.c_[pos, r.as_quat()[:, [3, 0, 1, 2]]]
    state.qvel.reshape(n, 6)[:] = np.c_[vel, r.inv().apply(omega)]
    result = np.empty((len(times), n, 7))
    contacts = []
    force = np.zeros(6)
    for i, target in enumerate(times):
        while state.time < target - 1e-11:
            model.opt.timestep = min(dt, target - state.time)
            at = state.time
            mj.mj_step(model, state)
            if state.time <= at:
                raise ArithmeticError("Unstable rigid-body simulation")
            for j, c in enumerate(state.contact):
                mj.mj_contactForce(model, state, j, force)
                impulse = force[0] * model.opt.timestep
                if impulse > 0.00002:
                    contacts.append(
                        (at, int(c.geom1) - 1, int(c.geom2) - 1, c.pos.copy(), impulse)
                    )
        result[i] = state.qpos.reshape(n, 7)
        if i:
            flip = (result[i, :, 3:] * result[i - 1, :, 3:]).sum(axis=1) < 0
            result[i, flip, 3:] *= -1
    return ContactBake(times, result[:, :, :3], result[:, :, 3:], contacts)
