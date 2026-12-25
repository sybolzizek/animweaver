"""Optional native bpy production operations. Run inside an external Blender.

No Blender launcher, RPC protocol, simulator or alternate animation format is
implemented here. Caller owns scene design, solver settings and output choices.
"""
from array import array
from contextlib import contextmanager
import hashlib
import math

import bpy

from .shot_clock import set_source_time


def _frames(frames):
    result = tuple(frames)
    if len(result) < 2 or any(not isinstance(f, int) for f in result) or any(a >= b for a, b in zip(result, result[1:])):
        raise ValueError("Motion capture needs at least two increasing integer frames")
    return result


def _linear(action):
    if action:
        for layer in action.layers:
            for strip in layer.strips:
                for channelbag in strip.channelbags:
                    for curve in channelbag.fcurves:
                        for key in curve.keyframe_points:
                            key.interpolation = 'LINEAR'


@contextmanager
def _restore_frame(scene):
    # Blender can return a negative subframe during pre-roll, but clamps it on write.
    time = scene.frame_current + scene.frame_subframe
    camera = scene.camera
    try:
        yield
    finally:
        set_source_time(scene, time)
        if scene.camera != camera:  # A timeline marker may have switched cameras.
            scene.camera = camera


@contextmanager
def _delivery_scope():
    created = []
    try:
        yield created
    except Exception:
        for kind, item in reversed(created):
            if kind == 'object':
                bpy.data.objects.remove(item, do_unlink=True)
            elif item.users == 0:
                {"mesh": bpy.data.meshes, "material": bpy.data.materials, "image": bpy.data.images}[kind].remove(item)
        raise


def bake_point_caches(scene, caches):
    """Bake caller-selected (owner-or-None, native PointCache) values.

    Object caches use disk files. The rigid-body world (owner None) uses its
    native .blend-backed bake; toggling its disk flag is not supported here.
    The .blend must already be saved. Existing bakes are reported, not freed.
    Save the .blend again after baking to persist native baked-state flags.
    """
    if not bpy.data.filepath:
        raise ValueError("Save the source .blend before baking disk caches")
    caches = tuple(caches)
    # Configure every selected object cache before advancing the dependency
    # graph for a world bake, which can evaluate dependent object physics too.
    for owner, cache in caches:
        if owner is not None and not cache.is_baked:
            with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0], object=owner, active_object=owner, point_cache=cache):
                cache.use_disk_cache = True
    result = []
    with _restore_frame(scene):
        for owner, cache in caches:
            rigid = owner is None and scene.rigidbody_world and cache == scene.rigidbody_world.point_cache
            if owner is None and not rigid:
                raise ValueError("A scene-owned cache must be the native rigid-body world cache")
            if cache.is_baked:
                if not rigid and not cache.use_disk_cache:
                    raise ValueError("Existing cache is not a disk bake; free/rebake it explicitly")
            else:
                scene.frame_set(cache.frame_start)
                override = dict(scene=scene, view_layer=scene.view_layers[0], point_cache=cache)
                if owner is not None:
                    override.update(object=owner, active_object=owner)
                with bpy.context.temp_override(**override):
                    if not rigid:
                        cache.use_disk_cache = True
                    status = bpy.ops.ptcache.bake(bake=True)
                if 'FINISHED' not in status or not cache.is_baked:
                    raise RuntimeError("Blender did not finish the requested native cache bake")
            result.append(dict(owner=owner.name if owner else 'scene', start=cache.frame_start,
                               end=cache.frame_end, disk=cache.use_disk_cache, storage='blend' if rigid else 'disk', baked=cache.is_baked, info=cache.info))
    return result


def _mesh_samples(mesh):
    """Read positions and topology in bulk for both the digest and the bake."""
    coordinates = array("f", [0]) * (len(mesh.vertices) * 3)
    counts = array("i", [0]) * len(mesh.polygons)
    indices = array("i", [0]) * len(mesh.loops)
    mesh.vertices.foreach_get("co", coordinates)
    mesh.polygons.foreach_get("loop_total", counts)
    mesh.loops.foreach_get("vertex_index", indices)
    return coordinates, (len(mesh.vertices), counts, indices)


def evaluated_mesh_digest(scene, obj, frame):
    """Fingerprint actual local evaluated positions/index order; report world matrix."""
    with _restore_frame(scene):
        set_source_time(scene, frame)
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            coordinates, (_, _, indices) = _mesh_samples(mesh)
            digest = hashlib.sha256(coordinates.tobytes() + indices.tobytes()).hexdigest()
            return dict(frame=frame, vertices=len(mesh.vertices), polygons=len(mesh.polygons),
                        sha256=digest, world=[list(row) for row in evaluated.matrix_world])
        finally:
            evaluated.to_mesh_clear()


def _object_keys(target, source, frames, matrices, scene):
    """Use one TRS path for rigid accessories, deforming parts and cloth."""
    target.rotation_mode = 'QUATERNION'
    previous = None
    for frame, matrix in zip(frames, matrices, strict=True):
        location, rotation, scale = matrix.decompose()
        rebuilt = type(matrix).LocRotScale(location, rotation, scale)
        if max(abs(matrix[i][j] - rebuilt[i][j]) for i in range(4) for j in range(4)) > 1e-5:
            raise ValueError("Object transform has shear that native TRS tracks cannot preserve")
        if previous is not None and previous.dot(rotation) < 0:
            rotation.negate()
        previous = rotation
        target.location, target.rotation_quaternion, target.scale = location, rotation, scale
        for channel in ('location', 'rotation_quaternion', 'scale'):
            target.keyframe_insert(data_path=channel, frame=frame)
    _linear(target.animation_data.action)
    target['motion_source'] = source.name
    target['aw_fps'] = scene.render.fps / scene.render.fps_base
    target['aw_frames'] = frames[-1] - frames[0] + 1
    # Mesh copies omit OBJECT-linked material overrides.
    for i, slot in enumerate(source.material_slots):
        if slot.link == 'OBJECT' and i < len(target.data.materials):
            target.data.materials[i] = slot.material


def bake_transform_motion(scene, objects, frames, collection):
    """Capture native evaluated rigid/object transforms as ordinary keyframes.

    Mesh geometry is captured at the first frame. For deforming geometry use
    bake_deformation_motion instead. New objects have no parent/physics and
    retain shared source materials. Originals are not rewritten.
    """
    frames = _frames(frames)
    results = []
    with _restore_frame(scene), _delivery_scope() as created:
        for source in objects:
            scene.frame_set(frames[0])
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = source.evaluated_get(depsgraph)
            mesh = bpy.data.meshes.new_from_object(evaluated, preserve_all_data_layers=True, depsgraph=depsgraph)
            created.append(('mesh', mesh))
            target = bpy.data.objects.new(source.name + '_motion', mesh)
            created.append(('object', target))
            collection.objects.link(target)
            matrices = []
            for frame in frames:
                scene.frame_set(frame)
                matrices.append(source.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.copy())
            _object_keys(target, source, frames, matrices, scene)
            results.append(target)
    return results


def _vertex_keys(obj, frames, coordinates, *, label, first_is_basis=False, hold_last=False):
    """Write sampled local vertices, preserving any existing tailoring rest key."""
    frames = tuple(frames)
    if not frames or len(frames) != len(coordinates):
        raise ValueError("Expected one mesh sample per frame")
    if not obj.data.shape_keys:
        obj.shape_key_add(name='Basis')
    for i in range(int(first_is_basis), len(frames)):
        frame = frames[i]
        key = obj.shape_key_add(name=label.format(frame), from_mix=False)
        key.data.foreach_set('co', coordinates[i])
        previous = frames[i - 1] if i else frame - 1
        following = frames[i + 1] if i + 1 < len(frames) else frame + 1
        for at in (previous, frame, following):
            if hold_last and i == len(frames) - 1 and at == following:
                continue
            key.value = float(at == frame)
            key.keyframe_insert(data_path='value', frame=at)
        key.value = 0
    _linear(obj.data.shape_keys.animation_data.action)


def bake_deformation_motion(scene, source, frames, collection, *, progress=None):
    """Sample fixed-topology evaluated geometry into native relative shape keys.

    This is a finite delivery representation, not a general geometry-cache
    codec. Memory grows with vertices × samples. UVs/materials are captured
    from the first evaluated mesh. Subsequent topology changes are rejected.
    """
    frames = _frames(frames)
    coordinates, matrices, base_mesh, topology = [], [], None, None
    with _restore_frame(scene), _delivery_scope() as created:
        for index, frame in enumerate(frames):
            scene.frame_set(frame)
            depsgraph = bpy.context.evaluated_depsgraph_get()
            evaluated = source.evaluated_get(depsgraph)
            mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
            try:
                positions, signature = _mesh_samples(mesh)
                if topology is None:
                    topology = signature
                    base_mesh = mesh.copy()
                    created.append(('mesh', base_mesh))
                elif signature != topology:
                    raise ValueError(f"Evaluated topology changed at frame {frame}")
                if not all(math.isfinite(v) for v in positions):
                    raise ValueError(f"Evaluated mesh has non-finite coordinates at frame {frame}")
                coordinates.append(positions)
                matrices.append(evaluated.matrix_world.copy())
            finally:
                evaluated.to_mesh_clear()
            if progress:
                progress(frame, index + 1, len(frames))
        target = bpy.data.objects.new(source.name + '_deformation', base_mesh)
        created.append(('object', target))
        collection.objects.link(target)
        # Evaluated mesh copies can retain the source Key datablock's animation.
        # Bake only the sampled positions, otherwise every active morph applies twice.
        if base_mesh.shape_keys:
            if base_mesh.shape_keys == getattr(source.data, 'shape_keys', None):
                raise ValueError("Delivery mesh must own its shape keys")
            target.shape_key_clear()
            base_mesh.vertices.foreach_set('co', coordinates[0])
            base_mesh.update()
        _vertex_keys(target, frames, coordinates, label='Cache_{:05d}', first_is_basis=True, hold_last=True)
        _object_keys(target, source, frames, matrices, scene)
        target['cache_sample_count'] = len(frames)
        scene.frame_set(frames[0])
        return target


def bake_armature_motion(scene, source, frames, collection, *, tolerance=1e-5):
    """Capture an evaluated rig with Blender's native visual action baker.

    The new armature retains the native rest hierarchy and has ordinary object
    and pose-bone TRS keys, without the source's constraints, drivers or parent.
    Source controls/actions and mesh skinning remain caller-owned. Point native
    delivery meshes at the returned armature; this operation creates no weights.
    """
    from bpy_extras.anim_utils import BakeOptions, bake_action_objects
    from mathutils import Matrix

    frames = _frames(frames)
    if source.type != 'ARMATURE' or source.mode == 'EDIT':
        raise ValueError('Capture needs a native armature outside Edit mode')
    if not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError('Capture tolerance must be finite and positive')
    target, data, action = None, None, None
    with _restore_frame(scene), bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
        try:
            data = source.data.copy()
            data.animation_data_clear()
            target = source.copy()
            target.data = data
            target.name = source.name + '_motion'
            collection.objects.link(target)
            target.animation_data_clear()
            target.parent = None
            target.matrix_parent_inverse = Matrix.Identity(4)
            target.delta_location = (0, 0, 0)
            target.delta_rotation_euler = (0, 0, 0)
            target.delta_rotation_quaternion = (1, 0, 0, 0)
            target.delta_scale = (1, 1, 1)
            target.rotation_mode = 'QUATERNION'
            target.hide_viewport = False
            target.hide_render = False
            for constraint in tuple(target.constraints):
                target.constraints.remove(constraint)
            follow = target.constraints.new('COPY_TRANSFORMS')
            follow.target = source
            follow.owner_space = follow.target_space = 'WORLD'
            for bone in target.pose.bones:
                bone.rotation_mode = 'QUATERNION'
                bone.matrix_basis = Matrix.Identity(4)
                for constraint in tuple(bone.constraints):
                    bone.constraints.remove(constraint)
                follow = bone.constraints.new('COPY_TRANSFORMS')
                follow.target, follow.subtarget = source, bone.name
                follow.owner_space = follow.target_space = 'POSE'
            bpy.context.view_layer.update()
            options = BakeOptions(only_selected=False, do_pose=True, do_object=True,
                do_visual_keying=True, do_constraint_clear=True, do_parents_clear=True,
                do_clean=False, do_location=True, do_rotation=True, do_scale=True,
                do_bbone=False, do_custom_props=False)
            action, = bake_action_objects([(target, None)], frames=frames, bake_options=options)
            if action is None:
                raise RuntimeError('Blender did not produce a native armature action')
            action.name = source.name + '_evaluated_motion'
            _linear(action)
            # Compare the actual evaluated result. Native TRS baking cannot
            # preserve every constraint-produced affine transform (e.g. shear).
            maximum = 0.0
            for frame in frames:
                scene.frame_set(frame)
                graph = bpy.context.evaluated_depsgraph_get()
                original, captured = source.evaluated_get(graph), target.evaluated_get(graph)
                pairs = [(original.matrix_world, captured.matrix_world)]
                pairs.extend((original.matrix_world @ bone.matrix,
                              captured.matrix_world @ captured.pose.bones[bone.name].matrix)
                             for bone in original.pose.bones)
                for expected, actual in pairs:
                    values = [abs(expected[i][j] - actual[i][j]) for i in range(4) for j in range(4)]
                    if not all(math.isfinite(value) for value in values):
                        raise ValueError('Evaluated armature contains non-finite transforms')
                    maximum = max(maximum, *values)
            if maximum > tolerance:
                raise ValueError(f'Native bone/object TRS capture exceeds tolerance: {maximum:g}')
            target['motion_source'] = source.name
            target['capture_sample_count'] = len(frames)
            target['maximum_bone_matrix_error'] = maximum
            return target
        except Exception:
            if target is not None:
                owned_action = target.animation_data.action if target.animation_data else None
                bpy.data.objects.remove(target, do_unlink=True)
                if owned_action and owned_action.users == 0:
                    bpy.data.actions.remove(owned_action)
            if data is not None and data.users == 0:
                bpy.data.armatures.remove(data)
            raise


@contextmanager
def _mesh_source(scene, obj, sides):
    """Native hair has no glTF primitive. Sweep the evaluated curves in local space."""
    if obj.type != "CURVES":
        yield obj
        return
    mesh = bpy.data.meshes.new("Groom delivery")
    proxy = bpy.data.objects.new(obj.name + " strands", mesh)
    tree = bpy.data.node_groups.new("Strand profile", "GeometryNodeTree")
    try:
        scene.collection.objects.link(proxy)
        proxy.parent = obj
        tree.interface.new_socket(
            name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
        )
        source = tree.nodes.new("GeometryNodeObjectInfo")
        source.transform_space = "ORIGINAL"
        source.inputs["Object"].default_value = obj
        resolution = tree.nodes.new("GeometryNodeSetSplineResolution")
        resolution.inputs["Resolution"].default_value = 1
        profile = tree.nodes.new("GeometryNodeCurvePrimitiveCircle")
        profile.inputs["Resolution"].default_value = sides
        profile.inputs["Radius"].default_value = 1
        sweep = tree.nodes.new("GeometryNodeCurveToMesh")
        out = tree.nodes.new("NodeGroupOutput")
        tree.links.new(source.outputs["Geometry"], resolution.inputs["Curve"])
        tree.links.new(resolution.outputs["Curve"], sweep.inputs["Curve"])
        tree.links.new(profile.outputs["Curve"], sweep.inputs["Profile Curve"])
        tree.links.new(sweep.outputs["Mesh"], out.inputs["Geometry"])
        proxy.modifiers.new("Strands", "NODES").node_group = tree
        bpy.context.view_layer.update()
        yield proxy
    finally:
        bpy.data.objects.remove(proxy, do_unlink=True)
        bpy.data.meshes.remove(mesh)
        bpy.data.node_groups.remove(tree)


def _hair_pbr(material, hair):
    """Approximate a native hair shader for glTF, preserving a mixed PBR branch."""
    copy = material.copy()
    copy.name = material.name + " PBR"
    tree = copy.node_tree
    output = next(
        n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output
    )
    branch = next(
        (
            n
            for n in tree.nodes
            if n.type == "BSDF_PRINCIPLED" and n.outputs[0].is_linked
        ),
        None,
    )
    if branch is None:
        branch = tree.nodes.new("ShaderNodeBsdfPrincipled")
        if getattr(hair, "parametrization", None) == "MELANIN":
            # glTF has no melanin or strand scattering. Use an editable tint.
            base = max(0.008, (1 - hair.inputs["Melanin"].default_value) ** 2)
            red = hair.inputs["Melanin Redness"].default_value
            color = (base, base * (1 - 0.65 * red), base * (1 - red), 1)
        else:
            color = hair.inputs["Color"].default_value
        branch.inputs["Base Color"].default_value = color
        branch.inputs["Roughness"].default_value = hair.inputs[
            "Roughness"
        ].default_value
    tree.links.new(branch.outputs[0], output.inputs["Surface"])
    copy["aw_approximation"] = "hair_to_pbr"
    return copy


def _input(socket):
    return socket.links[0].from_node if socket.is_linked else None


def _portable_material(material, created):
    """Lower known Blender-only branches on a copy. Never edit artist nodes."""
    if not material or not material.node_tree:
        return material
    tree = material.node_tree
    output = next(
        (n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output),
        None,
    )
    shader = _input(output.inputs["Surface"]) if output else None
    if not shader:
        return material
    branches = (
        [_input(s) for s in shader.inputs[1:3]]
        if shader.type == "MIX_SHADER"
        else [shader]
    )
    hair = next(
        (n for n in branches if n and n.type in {"BSDF_HAIR_PRINCIPLED", "BSDF_HAIR"}),
        None,
    )
    if hair:
        result = _hair_pbr(material, hair)
        created.insert(0, ("material", result))
        return result
    if shader.type == "MIX_SHADER" and not shader.inputs[0].is_linked:
        first, second = branches
        if (
            first
            and second
            and {first.type, second.type} == {"BSDF_TRANSPARENT", "BSDF_GLOSSY"}
        ):
            result = material.copy()
            created.insert(0, ("material", result))
            tree = result.node_tree
            bs = tree.nodes.new("ShaderNodeBsdfPrincipled")
            alpha = shader.inputs[0].default_value
            if first.type == "BSDF_GLOSSY":
                alpha, second = 1 - alpha, first
            bs.inputs["Alpha"].default_value = alpha
            bs.inputs["Base Color"].default_value = second.inputs["Color"].default_value
            bs.inputs["Roughness"].default_value = second.inputs[
                "Roughness"
            ].default_value
            tree.links.new(bs.outputs[0], tree.nodes[output.name].inputs["Surface"])
            result.surface_render_method = "BLENDED"
            result["aw_approximation"] = "transparent_gloss_to_alpha"
            return result
    if shader.type != "BSDF_PRINCIPLED":
        return material
    gamma = _input(shader.inputs["Base Color"])
    normal = _input(shader.inputs["Normal"])
    bump = normal and normal.type == "BUMP"
    tex = None
    if gamma and gamma.type == "GAMMA" and not gamma.inputs["Gamma"].is_linked:
        tex = _input(gamma.inputs["Color"])
    # Packed images from an appended library are lazy until size is read.
    convert = tex and tex.type == "TEX_IMAGE" and tex.image and all(tex.image.size)
    if not bump and not convert:
        return material
    result = material.copy()
    created.insert(0, ("material", result))
    tree = result.node_tree
    flags = []
    if bump:
        flags.append("procedural_bump_omitted")
        tree.links.remove(tree.nodes[shader.name].inputs["Normal"].links[0])
    if convert:
        import numpy as np

        w, h = tex.image.size
        pixels = np.empty((w * h, 4), dtype="f")
        tex.image.pixels.foreach_get(pixels.ravel())
        pixels[:, :3] = (
            np.maximum(pixels[:, :3], 0) ** gamma.inputs["Gamma"].default_value
        )
        image = bpy.data.images.new(
            tex.image.name + " PBR", width=w, height=h, alpha=True, float_buffer=True
        )
        created.insert(0, ("image", image))
        image.pixels.foreach_set(pixels.ravel())
        image.update()
        image.pack()
        texture = tree.nodes[tex.name]
        texture.image = image
        tree.links.new(
            texture.outputs["Color"], tree.nodes[shader.name].inputs["Base Color"]
        )
        flags.append("gamma_to_base_color")
    result["aw_approximation"] = "+".join(flags)
    return result


def bake_character(scene, parts, frames, collection, *, materials=None, hair_sides=4):
    """Bake body_bind.assemble output to independent meshes for export_motion_gltf.

    materials maps Blender materials to portable PBR replacements, only on delivery
    copies. The source groom, facial drivers, caches and rig remain editable.
    """
    frames = _frames(frames)
    if not isinstance(hair_sides, int) or hair_sides < 3:
        raise ValueError("Need at least three profile sides")
    objects = [(role, obj) for role, group in parts.items() for obj in group]
    if not objects or len(set(obj for _, obj in objects)) != len(objects):
        raise ValueError("Expected unique character parts")
    materials = dict(materials or {})
    results = []
    with _restore_frame(scene), _delivery_scope() as created:
        for role, obj in objects:
            if obj.type not in {"MESH", "CURVE", "CURVES"}:
                raise ValueError(f"Unsupported character geometry {obj.name}")
            animated = (
                obj.modifiers
                or getattr(obj.data, "shape_keys", None)
                or obj.data.animation_data
            )
            with _mesh_source(scene, obj, hair_sides) as source:
                if animated:
                    target = bake_deformation_motion(scene, source, frames, collection)
                else:
                    (target,) = bake_transform_motion(
                        scene, [source], frames, collection
                    )
            created.extend([("mesh", target.data), ("object", target)])
            if not target.data.polygons:
                raise ValueError(f"No renderable faces for {obj.name}")
            target["aw_part"] = role
            target["aw_source"] = target["motion_source"] = obj.name
            slots = target.data.materials
            if obj.type == "CURVES" and not len(slots) and obj.active_material:
                slots.append(obj.active_material)
            for i, material in enumerate(slots):
                if material not in materials:
                    materials[material] = _portable_material(material, created)
                if materials[material] != material:
                    slots[i] = materials[material]
            results.append(target)
    return results


def export_motion_gltf(scene, objects, filepath, *, first, last):
    """Use Blender's native glTF exporter for selected delivery objects only."""
    objects = tuple(objects)
    if not objects or not isinstance(first, int) or not isinstance(last, int) or last <= first:
        raise ValueError('glTF motion delivery needs objects and an increasing integer frame range')
    previous_selection = tuple(bpy.context.selected_objects)
    previous_active = bpy.context.view_layer.objects.active
    previous_range = scene.frame_start, scene.frame_end
    with _restore_frame(scene):
        try:
            bpy.ops.object.select_all(action='DESELECT')
            for obj in objects:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = objects[0]
            scene.frame_start, scene.frame_end = first, last
            scene.frame_set(first)
            return bpy.ops.export_scene.gltf(filepath=str(filepath), export_format='GLB', use_selection=True,
                export_animations=True, export_animation_mode='SCENE', export_frame_range=True,
                export_anim_scene_split_object=False, export_anim_slide_to_zero=True,
                export_frame_step=1, export_force_sampling=True, export_morph=True,
                export_morph_normal=True, export_cameras=True, export_extras=True)
        finally:
            scene.frame_start, scene.frame_end = previous_range
            bpy.ops.object.select_all(action='DESELECT')
            for obj in previous_selection:
                obj.select_set(True)
            bpy.context.view_layer.objects.active = previous_active


def dolly_lights(scene, lamps):
    """Align a static studio to the dolly azimuth and follow its translation only."""
    from mathutils import Matrix, Vector
    from math import atan2

    camera = scene.camera
    aim = camera.matrix_world.to_3x3() @ Vector((0, 0, -1))
    spin = Matrix.Rotation(atan2(-aim.x, aim.y), 4, "Z")
    for lamp in lamps:
        if lamp.type != "LIGHT" or lamp.parent or lamp.animation_data:
            raise ValueError("Need static unparented studio lamps")
        lamp.matrix_world = spin @ lamp.matrix_world
        follow = lamp.constraints.new("CHILD_OF")
        follow.target = camera
        follow.use_rotation_x = follow.use_rotation_y = follow.use_rotation_z = False
        follow.use_scale_x = follow.use_scale_y = follow.use_scale_z = False
        follow.inverse_matrix = Matrix.Translation(-camera.matrix_world.translation)
