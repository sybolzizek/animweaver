"""Optional native bpy production operations. Run inside an external Blender.

No Blender launcher, RPC protocol, simulator or alternate animation format is
implemented here. Caller owns scene design, solver settings and output choices.
"""
from array import array
from contextlib import contextmanager
import hashlib
import math

import bpy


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
    frame, subframe = scene.frame_current, scene.frame_subframe
    try:
        yield
    finally:
        scene.frame_set(frame, subframe=subframe)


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
                bpy.data.meshes.remove(item)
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


def evaluated_mesh_digest(scene, obj, frame):
    """Fingerprint actual local evaluated positions/index order; report world matrix."""
    with _restore_frame(scene):
        scene.frame_set(frame)
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = evaluated.to_mesh()
        try:
            coordinates = array('f', [0.0]) * (len(mesh.vertices) * 3)
            mesh.vertices.foreach_get('co', coordinates)
            indices = array('I', [loop.vertex_index for loop in mesh.loops])
            digest = hashlib.sha256(coordinates.tobytes() + indices.tobytes()).hexdigest()
            return dict(frame=frame, vertices=len(mesh.vertices), polygons=len(mesh.polygons),
                        sha256=digest, world=[list(row) for row in evaluated.matrix_world])
        finally:
            evaluated.to_mesh_clear()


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
            target.rotation_mode = 'QUATERNION'
            for frame in frames:
                scene.frame_set(frame)
                matrix = source.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world.copy()
                location, rotation, scale = matrix.decompose()
                rebuilt = type(matrix).LocRotScale(location, rotation, scale)
                if max(abs(matrix[i][j] - rebuilt[i][j]) for i in range(4) for j in range(4)) > 1e-5:
                    raise ValueError("Object transform has shear that native TRS tracks cannot preserve")
                target.location, target.rotation_quaternion, target.scale = location, rotation, scale
                for channel in ('location', 'rotation_quaternion', 'scale'):
                    target.keyframe_insert(data_path=channel, frame=frame)
            _linear(target.animation_data.action)
            target['motion_source'] = source.name
            results.append(target)
    return results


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
                signature = (len(mesh.vertices), tuple(len(p.vertices) for p in mesh.polygons),
                             tuple(loop.vertex_index for loop in mesh.loops))
                if topology is None:
                    topology = signature
                    base_mesh = mesh.copy()
                    created.append(('mesh', base_mesh))
                elif signature != topology:
                    raise ValueError(f"Evaluated topology changed at frame {frame}")
                positions = array('f', [0.0]) * (len(mesh.vertices) * 3)
                mesh.vertices.foreach_get('co', positions)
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
        target.shape_key_add(name='Basis')
        for i, frame in enumerate(frames[1:], 1):
            key = target.shape_key_add(name=f'Cache_{frame:05d}')
            key.data.foreach_set('co', coordinates[i])
            for at, value in [(frames[i - 1], 0.0), (frame, 1.0)] + ([(frames[i + 1], 0.0)] if i + 1 < len(frames) else []):
                key.value = value
                key.keyframe_insert(data_path='value', frame=at)
            key.value = 0
        _linear(target.data.shape_keys.animation_data.action)
        target.rotation_mode = 'QUATERNION'
        for frame, matrix in zip(frames, matrices):
            location, rotation, scale = matrix.decompose()
            rebuilt = type(matrix).LocRotScale(location, rotation, scale)
            if max(abs(matrix[i][j] - rebuilt[i][j]) for i in range(4) for j in range(4)) > 1e-5:
                raise ValueError('Animated object shear cannot be preserved by native TRS tracks')
            target.matrix_world = matrix
            for channel in ('location', 'rotation_quaternion', 'scale'):
                target.keyframe_insert(data_path=channel, frame=frame)
        _linear(target.animation_data.action)
        target['motion_source'] = source.name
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
