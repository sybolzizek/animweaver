"""Face-only actions from a portrait solve. Time is always in source samples.

Prepare once in the portrait lab. Playback uses the packed portrait's existing
shape keys and eye/jaw bones in Blender, including the native eyelash drivers.
"""

from pathlib import Path
from math import radians
import numpy as np


def fit_actions(vertices, field, sample):
    """Resolve local brow pressure and lip rounding in the original expression PCA.

    Targets are fractions of interpupillary span in the lab's Y-up coordinates.
    Preserve the inner lid/lip margins, nasal tip and the opposite action area.
    """
    p = sample(vertices)
    A = sample(field).transpose(1, 2, 0).astype(float)
    ipd = np.linalg.norm(p[[33, 133]].mean(0) - p[[362, 263]].mean(0))
    center = p[168, 0]
    R = np.full((len(p), 1), 0.11)
    R[[1, 168, 33, 133, 362, 263, 159, 145, 386, 374, 152, 234, 454]] = 4
    R[[13, 14, 61, 291, 0, 17, 78, 308, 82, 87, 312, 317]] = 3
    R[[107, 336, 55, 285, 65, 295, 105, 334, 70, 300]] = 3

    def solve(groups):
        goal = np.zeros_like(p)
        w = R.copy()
        for indices, vector in groups:
            goal[indices] = np.array(vector) * ipd
            goal[indices, 0] *= np.sign(p[indices, 0] - center)
            w[indices] = 9
        basis = (A * w[:, :, None]).reshape(-1, A.shape[2])
        target = (goal * w).ravel()
        ridge = np.eye(A.shape[2]) * 4.0
        x = np.linalg.solve(basis.T @ basis + ridge, basis.T @ target)
        return x / max(1.0, abs(x).max() / 2.25)

    return np.stack([
        solve([
            ([55, 285, 107, 336], (-.019, -.043, .012)),
            ([65, 295, 66, 296], (-.013, -.020, .007)),
            ([105, 334, 52, 282], (0, .007, 0)),
        ]),
        solve([
            ([61, 291, 78, 308], (-.056, -.006, .042)),
            ([13, 14, 0, 17], (0, 0, .040)),
        ]),
    ])


def brow_samples(directory, points):
    """Locate small breaks in the pigmented brow band on the fitted UV islands.

    Return sparse texel replacements. No source image is ever overwritten.
    """
    import cv2
    from PIL import Image

    packed = np.load(directory / 'mesh.npz')
    uv = np.load(directory / 'atlas.npz')['uv']
    rgb = np.asarray(Image.open(directory / 'Pigment.png').convert('RGB'))
    h, w = rgb.shape[:2]
    centers = packed['vertices'][packed['faces']].mean(1)
    arc = points[[46, 53, 52, 65, 55, 276, 283, 282, 295, 285]]
    dist = np.linalg.norm(centers[:, None] - arc[None], axis=-1).min(1)
    sel = (dist < np.linalg.norm(points[33] - points[263]) * .136) & (uv.max((1, 2)) > 0)
    mask = np.zeros((h, w), 'u1')
    tris = np.rint(uv[sel] * [w, -h] + [-.5, h-.5]).astype('i')
    for tri in tris:
        cv2.fillConvexPoly(mask, tri, 1)
    red = rgb[..., 0]
    threshold = np.percentile(red[mask != 0], [8, 64])
    if threshold[1] - threshold[0] < 34:
        return np.empty((0, 5), int)
    dark = (red < np.mean(threshold)).astype('u1')
    r = max(2, round(w * .0032))
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1,)*2)
    closure = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, disk)
    support = cv2.blur(dark.astype('f'), (2*r+3,)*2)
    # Reject open skin between pigment bands and the tear-line edge.
    gaps = (mask > 0) & (closure > dark) & (support > .43)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gaps.astype('u1'))
    selected = [i for i in range(1, n) if 2 <= stats[i, 4] <= 3*r*r and
                support[labels == i].max() > .64 and red[labels == i].max() > threshold[1]*.85]
    y, x = np.where(np.isin(labels, selected))
    if not len(x):
        return np.empty((0, 5), int)
    # Interpolate the local dark hairs on either side of the dropout.
    scale = (2*r+1,)*2
    wt = cv2.blur(dark.astype('f'), scale)[y, x, None]
    color = cv2.blur(rgb.astype('f') * dark[..., None], scale)[y, x] / np.maximum(wt, 1e-6)
    return np.c_[x, h-1-y, np.rint(color)].astype(int)


def prepare(directory, output):
    import sys
    import json
    directory = Path(directory)
    cfg = json.loads((directory / 'input.json').read_text(encoding='utf8'))
    sys.path.insert(0, cfg['lab'])
    import fit
    p = np.load(directory / 'mesh.npz')['vertices']
    actions = fit_actions(p, np.load(directory / 'controls.npz')['expression'], fit.sample)
    repairs = brow_samples(directory, fit.sample(p))
    np.savez_compressed(output, actions=actions, repairs=repairs)
    return actions, repairs


def finish(face, repairs):
    """Apply a packed, independent pigment layer and a rougher pore response."""
    mat = face.data.materials[0]
    nodes = mat.node_tree.nodes
    bs = next(n for n in nodes if n.type == 'BSDF_PRINCIPLED')
    image = next(n for n in nodes if n.type == 'TEX_IMAGE')
    if len(repairs) and not mat.get('aw_brow_repair'):
        src = image.image
        if src.is_float or src.colorspace_settings.name != 'sRGB':
            raise ValueError('Expected an sRGB portrait pigment map')
        new = src.copy()
        new.name = 'Portrait | continuous brow pigment'
        new.filepath_raw = '//aw-brow-pigment.png'
        a = np.empty(new.size[0]*new.size[1]*4, 'f')
        src.pixels.foreach_get(a)
        a.reshape(new.size[1], new.size[0], 4)[repairs[:,1], repairs[:,0], :3] = repairs[:,2:] / 255.
        new.pixels.foreach_set(a)
        new.update()
        new.pack()
        image.image = new
        mat['aw_brow_repair'] = len(repairs)
    bs.inputs['Roughness'].default_value = .55
    bs.inputs['Specular IOR Level'].default_value = .25
    tree = mat.node_tree
    rough = bs.inputs['Roughness']
    noise = next((n for n in nodes if n.type == 'TEX_NOISE'), None)
    if noise and not rough.is_linked:
        # Use the same pore field for specular variation and relief.
        remap = nodes.new('ShaderNodeMapRange')
        remap.label = 'Skin | pore roughness'
        remap.location = (bs.location.x-280, bs.location.y-710)
        remap.inputs['To Min'].default_value = .44
        remap.inputs['To Max'].default_value = .67
        tree.links.new(noise.outputs['Fac'], remap.inputs['Value'])
        tree.links.new(remap.outputs['Result'], rough)
    for bump in (n for n in nodes if n.type == 'BUMP' and n.inputs['Height'].is_linked):
        source = bump.inputs['Height'].links[0].from_node
        if source == image:
            bump.inputs['Strength'].default_value = .095
        elif source.type == 'TEX_NOISE':
            bump.inputs['Strength'].default_value = .21


def install(scene, cache):
    face = scene.objects[scene['aw_expression_cage']]
    rig = scene.objects[scene['aw_face_rig']]
    with np.load(cache, allow_pickle=False) as data:
        actions = data['actions']
        finish(face, data['repairs'])
    keys = face.data.shape_keys.key_blocks
    names = [f'Expression_{i:03d}' for i in range(actions.shape[1])]
    if any(k not in keys for k in names):
        raise ValueError('Action basis does not match the mounted portrait')
    # Native fittings share the hinge as their origin. If the mouth opens wide,
    # the pharynx follows partway and the relaxed tongue lags the lower teeth.
    # Otherwise the stationary edge of the throat shows through the aperture.
    for obj in rig.children:
        name = obj.name.split('.')[0]
        if (name, obj.parent_bone) not in (('Tongue', 'Jaw'), ('Cavity', 'Neck')):
            continue
        if (obj.location - rig.data.bones['Jaw'].head_local).length > 1e-4:
            continue
        curve = obj.driver_add('rotation_euler', 0)
        driver = curve.driver
        if len(driver.variables):
            continue
        driver.type = 'SCRIPTED'
        jaw = driver.variables.new()
        jaw.name = 'jaw'
        jaw.type = 'SINGLE_PROP'
        jaw.targets[0].id = rig
        jaw.targets[0].data_path = 'pose.bones["Jaw"].rotation_euler[0]'
        ratio = -.32 if name == 'Tongue' else .42
        driver.expression = f'{ratio} * max(0, jaw - 0.06)'
    return rig, face, actions, names


class Intervals:
    """Evaluate clamped shape-preserving temporal curves without SciPy in Blender."""

    def __init__(self, samples):
        rows = np.array(samples, dtype=float)
        if rows.ndim != 2 or len(rows) < 2 or not np.isfinite(rows).all():
            raise ValueError('Expected at least two finite source samples')
        self.t, self.y = rows[:, 0], rows[:, 1:]
        self.dt = np.diff(self.t)[:, None]
        if (self.dt <= 0).any():
            raise ValueError('Expected strictly increasing source time')
        slope = np.diff(self.y, axis=0) / self.dt
        same = slope[:-1] * slope[1:] > 0
        # Preserve all holds and extrema, avoid rounded-off beats or overshoot.
        self.v = np.zeros_like(self.y)
        self.v[1:-1] = np.divide(
            2*slope[:-1]*slope[1:], slope[:-1]+slope[1:],
            out=np.zeros_like(slope[1:]), where=same,
        )

    def __call__(self, time):
        i = int(np.clip(self.t.searchsorted(time)-1, 0, len(self.t)-2))
        u = np.clip((float(time)-self.t[i])/self.dt[i, 0], 0., 1.)
        w = u*u*(3-2*u)
        return ((1-w)*self.y[i] + w*self.y[i+1] +
                u*(1-u)*self.dt[i, 0]*((1-u)*self.v[i] - u*self.v[i+1]))


def key(state, frame, *, shape, jaw_degrees, press, round_lips, gaze):
    """Key the existing cage and three bones only. Gaze uses head-local degrees."""
    rig, face, actions, names = state
    pose = dict(shape)
    pose.update(zip(names, (press*actions[0]+round_lips*actions[1]).tolist()))
    # performance.apply updates the dependency graph for a single still.
    # During bulk keying, leave evaluation to the outer shot builder.
    jaw = rig.pose.bones['Jaw']
    jaw.rotation_mode = 'XYZ'
    jaw.rotation_euler.x = radians(jaw_degrees)
    jaw.keyframe_insert('rotation_euler', index=0, frame=frame)
    for name, value in pose.items():
        block = face.data.shape_keys.key_blocks[name]
        block.value = value
        block.keyframe_insert('value', frame=frame)
    yaw, elevation, convergence = gaze
    yaw = float(np.clip(yaw, -14., 14.))
    elevation = float(np.clip(elevation, -12., 12.))
    for side, sign in (('L', -1), ('R', 1)):
        eye = rig.pose.bones['Eye.'+side]
        eye.rotation_mode = 'XYZ'
        eye.rotation_euler = (radians(-elevation), 0, radians(yaw + sign*convergence))
        eye.keyframe_insert('rotation_euler', frame=frame)
