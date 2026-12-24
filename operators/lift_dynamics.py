import numpy as np
from scipy.spatial.transform import Rotation
from scipy.interpolate import PchipInterpolator


def simulate(goal, yaw, shoulders, mass, *, limit=40.0, fps=24, steps=32, friction=1.0):
    import mujoco as mj

    if (
        min(limit, mass, steps, friction, fps) <= 0
        or not np.isfinite([limit, mass, steps, friction, fps]).all()
    ):
        raise ValueError("Invalid settings")

    def vec(x):
        return " ".join(map(str, x))

    tables = "".join(
        f'<geom size=".22 .1325 .022" pos="{vec(p - [0, 0, 0.128])}" euler="0 0 {theta}" contype="1" conaffinity="2"/>'
        for p, theta in zip(goal[[0, -1]], yaw[[0, -1]])
    )
    if np.linalg.norm(goal[-1] - goal[0]) < 0.01:
        tables = tables[: tables.index("/>") + 2]
    rails = "".join(
        f'<geom mass=".00001" size=".0065 .106 .0065" pos="{x} 0 .011" contype="4" conaffinity="8"/>'
        for x in [0.143, -0.143]
    )
    pads = "".join(
        f'<geom size=".016 .046 .008" pos="{x} 0 -.0035" contype="8" conaffinity="4"/>'
        for x in [0.143, -0.143]
    )
    dt = 1 / (fps * steps)
    xml = f"""<mujoco><compiler angle="radian"/><option timestep="{dt}" cone="elliptic" iterations="60"/>
    <default><geom type="box" friction="{friction} .001 .0001" condim="4" solref="{3.4 * dt} 1" solimp=".93 .99 .0002"/></default>
    <worldbody>{tables}<geom type="plane" size="0 0 .1" contype="1" conaffinity="2"/>
    <body pos="{vec(goal[0])}"><freejoint/><geom mass="{mass - 0.00002}" size=".108 .109 .106" contype="2" conaffinity="1"/>{rails}</body>
    <body><inertial pos="0 0 0" mass="1" diaginertia=".03 .03 .03"/>
    <joint type="slide" axis="1 0 0"/><joint type="slide" axis="0 1 0"/><joint type="slide" axis="0 0 1"/><joint type="hinge" axis="0 0 1"/>{pads}</body></worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(model)
    n = len(goal)
    path = np.c_[goal, yaw]
    t = np.arange(n) / fps
    path[:, 2] -= 0.025 * (
        1 - np.clip(np.minimum((t - 4.05) / 0.2, (8.06 - t) / 0.18), 0, 1)
    )
    d.qpos[7:] = path[0]
    R = Rotation.from_rotvec(yaw[:, None] * [0, 0, 1]).as_matrix()
    anchors = (
        goal[:, None, :] + R[:, None, :, 0] * np.array([0.143, -0.143])[None, :, None]
    )
    lever = np.linalg.norm((anchors - shoulders)[:, :, :2], axis=2)
    caps = 2 * limit / np.maximum(0.05, lever.max(1))
    u = np.arange((n - 1) * steps + 1) / steps
    curve = PchipInterpolator(np.arange(n), path)
    pos = curve(u)
    vel = curve(u, 1) * fps
    cap = np.interp(u, np.arange(n), caps)
    k = np.array([22000.0, 22000.0, 15500.0, 550.0])
    damping = 1.8 * np.sqrt(k * np.array([1 + mass] * 3 + [0.03 + 0.008 * mass]))
    states = []
    loads = []
    total = np.zeros((2, 3))
    wrench = np.zeros(6)
    for i, (x, v, c) in enumerate(zip(pos, vel, cap)):
        if i % steps == 0:
            states.append(d.qpos.copy())
            loads.append(total.copy() / steps)
            total.fill(0)
        if i == len(u) - 1:
            break
        control = k * (x - d.qpos[7:]) + damping * (v - d.qvel[6:])
        control[2] = min(c, control[2]) + 9.81
        d.qfrc_applied[6:] = control
        mj.mj_step(model, d)
        for j, contact in enumerate(d.contact):
            idx = contact.geom2 - model.ngeom + 2
            if idx in (0, 1):
                mj.mj_contactForce(model, d, j, wrench)
                total[idx] -= contact.frame.reshape(3, 3).T @ wrench[:3]
    states = np.array(states)
    return dict(
        crate=states[:, :3],
        quat=states[:, 3:7],
        carrier=states[:, 7:],
        load=np.array(loads),
        cap=caps,
        lever=lever,
    )


def attempt(solve, mass, limit, *, fps=24, adjustments=(0.0, 0.06)):
    """Offline feasibility search. Roll back before horizontal transfer if the box would fall."""
    trials = []
    for approach in adjustments:
        config = dict(approach=approach)
        a = solve(config)
        path = a["goal"]
        sim = simulate(path, a["yaw"], a["shoulders"], mass, limit=limit, fps=fps)
        xyz = sim["crate"]
        error = np.linalg.norm(xyz[-1] - a["end"])
        success = (
            error < 0.035
            and xyz[int(5.4 * fps) : int(6.8 * fps), 2].min() > path[0, 2] + 0.08
        )
        trials.append([approach, error, float(success)])
        if success:
            break
    if not success:
        # Stop the reach, unload the virtual palm pads, withdraw along the recorded approach.
        t = np.arange(len(path)) / fps
        phase = np.interp(t, [0, 4.25, 5.25, 6.45, 9], [0, 4.25, 4.25, 2.97, 2.97])
        config["abort"] = np.rint(phase * fps).astype(int)
        stop = solve(config)
        path = np.tile(path[0], (len(t), 1))
        path[:, 2] += np.interp(
            t, [4.25, 4.55, 4.86, 5.16, 5.37], [0, 0.035, 0.035, 0, -0.035]
        )
        sim = simulate(path, stop["yaw"], stop["shoulders"], mass, limit=limit, fps=fps)
    take = solve({**config, **sim})
    take["end"] = a["end"]
    take["crate"] = sim["crate"]
    take["quat"] = sim["quat"]
    take["grip_centers"] = sim["carrier"]
    take["pad_loads"] = sim["load"]
    take["caps"] = sim["cap"]
    take["success"] = bool(success)
    take["trials"] = np.array(trials)
    return take


def arm_inverse(bones, take, side, *, fps=24, shares=(0.028, 0.022)):
    """Two-link proxy. Moving shoulder, ball joints, forearm includes hand mass.
    Actual pad reaction is applied at the simulated grip with its wrist moment.
    """
    import mujoco as mj
    from scipy.ndimage import gaussian_filter1d

    j = "LR".index(side)
    arm, fore, wrist = [k + "." + side for k in ("upperarm01", "lowerarm01", "wrist")]
    u, v = np.diff([bones[k][1] for k in (arm, fore, wrist)], axis=0)

    def vec(x):
        return " ".join(map(str, x))

    mass = float(take["body_mass"])
    xml = f"""<mujoco><worldbody><body><freejoint/><inertial pos="0 0 0" mass="1" diaginertia=".1 .1 .1"/>
    <body><joint type="ball"/><geom type="capsule" size=".04" fromto="0 0 0 {vec(u)}" mass="{mass * shares[0]}"/>
    <body pos="{vec(u)}"><joint type="ball"/><geom type="capsule" size=".03" fromto="0 0 0 {vec(v)}" mass="{mass * shares[1]}"/>
    </body></body></body></worldbody></mujoco>"""
    model = mj.MjModel.from_xml_string(xml)
    model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
    state = mj.MjData(model)

    def rotation(key):
        return Rotation.from_quat(take[key][:, [1, 2, 3, 0]])

    world = rotation(arm)
    par = bones[arm][0]
    while par:
        if par in take:
            world = rotation(par) * world
        par = bones[par][0]
    n = len(world)
    q = np.c_[
        take["shoulders"][:, j],
        np.tile([1, 0, 0, 0], (n, 1)),
        world.as_quat()[:, [3, 0, 1, 2]],
        take[fore],
    ]
    vel = np.zeros((n, model.nv))
    for i in range(1, n - 1):
        mj.mj_differentiatePos(model, vel[i], 2 / fps, q[i - 1], q[i + 1])
    vel = gaussian_filter1d(vel, 1, axis=0)
    acc = np.gradient(vel, axis=0) * fps
    pad = take["grip_centers"]
    contact = pad[:, :3] + Rotation.from_rotvec(pad[:, 3, None] * [0, 0, 1]).apply(
        [0.143 * (1 - 2 * j), 0, 0.0045]
    )
    loads = take["pad_loads"][:, j]
    out = []
    for i in range(n):
        state.qpos[:] = q[i]
        state.qvel[:] = vel[i]
        state.qacc[:] = acc[i]
        mj.mj_inverse(model, state)
        external = np.zeros(model.nv)
        mj.mj_applyFT(model, state, loads[i], np.zeros(3), contact[i], 3, external)
        out.append((state.qfrc_inverse + external)[6:].copy())
    return np.array(out).reshape(n, 2, 3)
