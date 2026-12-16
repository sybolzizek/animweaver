"""Explicit native sculpt/smooth residual snapshots at viewport/render domains.

The original Multires grids are retained. A native Geometry Nodes modifier
blends toward a topology-matched Subdivision reference of the current pose.
No image inference, nearest-point correspondence, or rest-space detail warp.
"""

import hashlib
import json
import importlib.util
from pathlib import Path
import bpy
import numpy as np

FORMAT = "animweaver.native-multires-detail"
MASK = "aw_multires_detail_mask"
VALID = "aw_multires_detail_count_match"
COARSE = "aw_multires_form_residual"
FINE = "aw_multires_fine_residual"


def _mesh(obj, mask_index=None, *, preserve_index=None, surface=False):
    ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = ev.to_mesh()
    try:
        p = np.empty((len(mesh.vertices), 3))
        mesh.vertices.foreach_get("co", p.ravel())
        sizes = np.empty(len(mesh.polygons), dtype="<i4")
        mesh.polygons.foreach_get("loop_total", sizes)
        loops = np.empty(len(mesh.loops), dtype="<i4")
        mesh.loops.foreach_get("vertex_index", loops)
        digest = hashlib.sha256(
            np.array([len(p), len(sizes), len(loops)], dtype="<i8").tobytes()
            + sizes.tobytes()
            + loops.tobytes()
        ).hexdigest()

        def weights(index, default):
            values = (
                np.full(len(p), default)
                if index is None
                else np.array(
                    [
                        next((g.weight for g in v.groups if g.group == index), 0.0)
                        for v in mesh.vertices
                    ]
                )
            )
            if (
                not np.isfinite(values).all()
                or np.any(values < -1e-7)
                or np.any(values > 1 + 1e-7)
            ):
                raise RuntimeError("Invalid evaluated detail mask")
            return np.clip(values, 0, 1)

        mask = weights(mask_index, 1.0)
        preserve = weights(preserve_index, 0.0)
        if not len(p) or not np.isfinite(p).all():
            raise RuntimeError("Invalid evaluated detail positions")
        result = {
            "positions": p,
            "mask": mask,
            "preserve": preserve,
            "topology": digest,
            "vertices": len(p),
            "polygons": len(sizes),
        }
        if surface:
            mesh.calc_loop_triangles()
            triangles = np.empty((len(mesh.loop_triangles), 3), dtype=np.int32)
            mesh.loop_triangles.foreach_get("vertices", triangles.ravel())
            result["triangles"] = triangles
        return result
    finally:
        ev.to_mesh_clear()


class MultiresDetailLayer:
    def __init__(self, obj):
        if obj.type != "MESH" or obj.mode != "OBJECT":
            raise ValueError("Native detail needs an object-mode mesh")
        self.obj = obj
        self.validate()

    def validate(self):
        obj = self.obj
        multi = [m for m in obj.modifiers if m.type == "MULTIRES"]
        if len(multi) != 1 or not multi[0].show_viewport or not multi[0].show_render:
            raise ValueError(
                "Native detail requires one enabled viewport/render Multires modifier"
            )
        if obj.name not in bpy.context.view_layer.objects:
            raise ValueError("Detail source must belong to the active view layer")
        if "_aw_native_contact" in obj or "_aw_evaluated_constraints" in obj:
            raise ValueError("Legacy contact stacks require the archived integration")
        record = (
            json.loads(obj["_aw_multires_detail"])
            if "_aw_multires_detail" in obj
            else None
        )
        if record:
            if record.get("format") != FORMAT or record.get("version") != 1:
                raise ValueError("Unsupported native detail snapshot")
            modifier = obj.modifiers.get(record["modifier"])
            if (
                modifier is None
                or modifier.type != "NODES"
                or modifier.node_group is None
                or modifier.node_group.name != record["node_group"]
                or modifier.node_group.get("_aw_detail_owner") != obj
            ):
                raise ValueError("Managed native detail modifier changed")
            if modifier != obj.modifiers[-1]:
                raise ValueError("Native detail modifier must remain last")
            for name in record["helpers"].values():
                helper = bpy.data.objects.get(name)
                if (
                    helper is None
                    or helper.type != "MESH"
                    or helper.get("_aw_detail_owner") != obj
                    or helper.data.users != 1
                ):
                    raise ValueError("Managed native detail reference changed")
        self.multires = multi[0]
        self.record = record
        return self

    def _capture(self, mode, mask_index, preserve_index=None, with_triangles=False):
        obj = self.obj
        flags = [
            (m, m.show_viewport, getattr(m, "levels", None)) for m in obj.modifiers
        ]
        clone = None
        try:
            for m, visible, level in flags:
                m.show_viewport = m.show_render if mode == "render" else visible
                if mode == "render" and m.type in ("MULTIRES", "SUBSURF"):
                    m.levels = m.render_levels
            managed = obj.modifiers.get(obj.get("_aw_multires_detail_modifier", ""))
            if managed:
                managed.show_viewport = False
            bpy.context.view_layer.update()
            sculpt = _mesh(obj, mask_index, preserve_index=preserve_index)
            # Shared data is transient and read-only. It carries the exact current
            # shape-key/driver state; no copy of hundreds of target coordinate arrays.
            clone = obj.copy()
            bpy.context.scene.collection.objects.link(clone)
            copied = clone.modifiers.get(obj.get("_aw_multires_detail_modifier", ""))
            if copied:
                clone.modifiers.remove(copied)
            multi = next(m for m in clone.modifiers if m.type == "MULTIRES")
            index = list(clone.modifiers).index(multi)
            options = {
                k: getattr(multi, k)
                for k in (
                    "levels",
                    "render_levels",
                    "subdivision_type",
                    "uv_smooth",
                    "boundary_smooth",
                    "use_creases",
                    "quality",
                )
                if hasattr(multi, k)
            }
            clone.modifiers.remove(multi)
            sub = clone.modifiers.new("AW smooth subdivision reference", "SUBSURF")
            for key, value in options.items():
                if hasattr(sub, key):
                    setattr(sub, key, value)
            with bpy.context.temp_override(object=clone, active_object=clone):
                bpy.ops.object.modifier_move_to_index(modifier=sub.name, index=index)
            bpy.context.view_layer.update()
            smooth = _mesh(clone, surface=with_triangles)
            if sculpt["topology"] != smooth["topology"]:
                raise RuntimeError(
                    "Multires/Subdivision vertex-face identity differs; explicit rebind required"
                )
            delta = sculpt["positions"] - smooth["positions"]
            length = np.linalg.norm(delta, axis=1)
            return {
                "smooth": smooth["positions"],
                "mask": sculpt["mask"],
                "preserve": sculpt["preserve"],
                "triangles": smooth.get("triangles"),
                "sculpt": sculpt["positions"],
                "report": {
                    "vertices": sculpt["vertices"],
                    "polygons": sculpt["polygons"],
                    "topology": sculpt["topology"],
                    "multires_level": self.multires.levels,
                    "residual_max": float(length.max()),
                    "residual_rms": float(np.sqrt(np.mean(length**2))),
                },
            }
        finally:
            if clone is not None:
                bpy.data.objects.remove(clone, do_unlink=True)
            for m, visible, level in flags:
                m.show_viewport = visible
                if level is not None:
                    m.levels = level
            bpy.context.view_layer.update()

    def _helper(self, mode, data):
        name = (self.record or {}).get("helpers", {}).get(mode)
        obj = bpy.data.objects.get(name) if name else None
        mesh = bpy.data.meshes.new(
            self.obj.name + " | " + mode + " smooth detail reference"
        )
        mesh.from_pydata(data["smooth"].tolist(), [], [])
        mask = mesh.attributes.new(MASK, "FLOAT", "POINT")
        mask.data.foreach_set("value", data["mask"])
        for name, key in [(COARSE, "coarse"), (FINE, "fine")]:
            attribute = mesh.attributes.new(name, "FLOAT_VECTOR", "POINT")
            attribute.data.foreach_set("vector", data[key].ravel())
        if obj is None:
            obj = bpy.data.objects.new(mesh.name, mesh)
            bpy.context.scene.collection.objects.link(obj)
            obj["_aw_detail_owner"] = self.obj
        else:
            old = obj.data
            obj.data = mesh
            if old.users == 0:
                bpy.data.meshes.remove(old)
        obj.hide_render = True
        obj.hide_set(True)
        obj.display_type = "WIRE"
        obj["_aw_detail_domain"] = json.dumps(data["report"])
        return obj

    def _nodes(self, helpers):
        obj = self.obj
        old = self.record
        if old and old.get("graph_version") == 2:
            group = bpy.data.node_groups[old["node_group"]]
            modifier = obj.modifiers[old["modifier"]]
            for mode, helper in helpers.items():
                group.nodes["Reference " + mode].inputs["Object"].default_value = helper
            return (
                group,
                modifier,
                {key: old[key + "_node"] for key in ("strength", "coarse", "fine")},
            )
        group = bpy.data.node_groups.new(
            obj.name + " | native sculpt residual", "GeometryNodeTree"
        )
        group["_aw_detail_owner"] = obj
        group.interface.new_socket(
            name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"
        )
        group.interface.new_socket(
            name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry"
        )
        n = group.nodes
        link = group.links.new
        inputs = n.new("NodeGroupInput")
        outputs = n.new("NodeGroupOutput")
        controls = {}
        for key in ("strength", "coarse", "fine"):
            node = n.new("ShaderNodeValue")
            node.name = "Native detail " + key
            node.outputs[0].default_value = 1.0
            controls[key] = node
        index = n.new("GeometryNodeInputIndex")
        size = n.new("GeometryNodeAttributeDomainSize")
        size.component = "MESH"
        link(inputs.outputs["Geometry"], size.inputs["Geometry"])
        refs = {}
        matches = {}
        for mode, helper in helpers.items():
            info = n.new("GeometryNodeObjectInfo")
            info.name = "Reference " + mode
            info.transform_space = "ORIGINAL"
            info.inputs["Object"].default_value = helper
            info.inputs["As Instance"].default_value = False
            refs[mode] = info
            count = n.new("GeometryNodeAttributeDomainSize")
            count.component = "MESH"
            link(info.outputs["Geometry"], count.inputs["Geometry"])
            equal = n.new("ShaderNodeMath")
            equal.operation = "COMPARE"
            equal.inputs[2].default_value = 0.1
            link(size.outputs["Point Count"], equal.inputs[0])
            link(count.outputs["Point Count"], equal.inputs[1])
            matches[mode] = equal
        switch = n.new("GeometryNodeSwitch")
        switch.input_type = "GEOMETRY"
        link(matches["viewport"].outputs[0], switch.inputs["Switch"])
        link(refs["viewport"].outputs["Geometry"], switch.inputs["True"])
        link(refs["render"].outputs["Geometry"], switch.inputs["False"])
        valid = n.new("ShaderNodeMath")
        valid.operation = "MAXIMUM"
        for i, mode in enumerate(("viewport", "render")):
            link(matches[mode].outputs[0], valid.inputs[i])
        attr = n.new("GeometryNodeInputNamedAttribute")
        attr.data_type = "FLOAT"
        attr.inputs["Name"].default_value = MASK
        mask = n.new("GeometryNodeSampleIndex")
        mask.data_type = "FLOAT"
        mask.domain = "POINT"
        mask.clamp = False
        link(switch.outputs[0], mask.inputs["Geometry"])
        link(attr.outputs["Attribute"], mask.inputs["Value"])
        link(index.outputs[0], mask.inputs["Index"])
        offsets = []
        for key, attribute in [("coarse", COARSE), ("fine", FINE)]:
            attr = n.new("GeometryNodeInputNamedAttribute")
            attr.data_type = "FLOAT_VECTOR"
            attr.inputs["Name"].default_value = attribute
            sample = n.new("GeometryNodeSampleIndex")
            sample.data_type = "FLOAT_VECTOR"
            sample.domain = "POINT"
            sample.clamp = False
            link(switch.outputs[0], sample.inputs["Geometry"])
            link(attr.outputs["Attribute"], sample.inputs["Value"])
            link(index.outputs[0], sample.inputs["Index"])
            gain = n.new("ShaderNodeMath")
            gain.operation = "MULTIPLY"
            link(controls["strength"].outputs[0], gain.inputs[0])
            link(controls[key].outputs[0], gain.inputs[1])
            coefficient = n.new("ShaderNodeMath")
            coefficient.operation = "SUBTRACT"
            coefficient.inputs[1].default_value = 1.0
            link(gain.outputs[0], coefficient.inputs[0])
            offset = n.new("ShaderNodeVectorMath")
            offset.operation = "SCALE"
            link(sample.outputs[0], offset.inputs[0])
            link(coefficient.outputs[0], offset.inputs["Scale"])
            offsets.append(offset)
        combined = n.new("ShaderNodeVectorMath")
        combined.operation = "ADD"
        for i, offset in enumerate(offsets):
            link(offset.outputs[0], combined.inputs[i])
        guarded = n.new("ShaderNodeMath")
        guarded.operation = "MULTIPLY"
        link(mask.outputs[0], guarded.inputs[0])
        link(valid.outputs[0], guarded.inputs[1])
        offset = n.new("ShaderNodeVectorMath")
        offset.operation = "SCALE"
        link(combined.outputs[0], offset.inputs[0])
        link(guarded.outputs[0], offset.inputs["Scale"])
        setter = n.new("GeometryNodeSetPosition")
        link(inputs.outputs["Geometry"], setter.inputs["Geometry"])
        link(offset.outputs["Vector"], setter.inputs["Offset"])
        store = n.new("GeometryNodeStoreNamedAttribute")
        store.data_type = "BOOLEAN"
        store.domain = "POINT"
        store.inputs["Name"].default_value = VALID
        link(setter.outputs[0], store.inputs["Geometry"])
        link(valid.outputs[0], store.inputs["Value"])
        link(store.outputs[0], outputs.inputs["Geometry"])
        modifier = (
            obj.modifiers[old["modifier"]]
            if old
            else obj.modifiers.new("AW native Multires detail", "NODES")
        )
        previous = modifier.node_group
        modifier.node_group = group
        if (
            previous is not None
            and previous.users == 0
            and previous.get("_aw_detail_owner") == obj
        ):
            bpy.data.node_groups.remove(previous)
        return group, modifier, {key: node.name for key, node in controls.items()}

    def update(self, strength=1.0, *, mask_group=None, bands=None):
        self.validate()
        obj = self.obj
        if (
            isinstance(strength, (str, bool))
            or not np.isrealobj(strength)
            or not np.isscalar(strength)
            or not np.isfinite(strength)
            or not 0 <= strength <= 1
        ):
            raise ValueError("Native detail strength must be a finite value in [0,1]")
        if mask_group is not None and (
            not isinstance(mask_group, str) or obj.vertex_groups.get(mask_group) is None
        ):
            raise ValueError("Provide an existing native detail mask vertex group")
        mask_index = None if mask_group is None else obj.vertex_groups[mask_group].index
        options = None
        preserve_index = None
        coarse_strength = fine_strength = 1.0
        if bands is not None:
            if (
                not isinstance(bands, dict)
                or set(bands)
                - {"scale", "coarse", "fine", "preserve_group", "rtol", "maxiter"}
                or "scale" not in bands
            ):
                raise ValueError("Invalid native detail band options")
            if (
                isinstance(bands["scale"], (bool, str))
                or not np.isscalar(bands["scale"])
                or not np.isfinite(bands["scale"])
                or bands["scale"] < 0
            ):
                raise ValueError("Band scale must be a nonnegative source-space length")
            coarse_strength = bands.get("coarse", 1.0)
            fine_strength = bands.get("fine", 1.0)
            for value in (coarse_strength, fine_strength):
                if (
                    isinstance(value, (bool, str))
                    or not np.isscalar(value)
                    or not np.isfinite(value)
                    or not 0 <= value <= 2
                ):
                    raise ValueError("Native band strength must be in [0,2]")
            preserve = bands.get("preserve_group")
            if preserve is not None and (
                not isinstance(preserve, str) or obj.vertex_groups.get(preserve) is None
            ):
                raise ValueError("Missing native residual preservation group")
            preserve_index = (
                None if preserve is None else obj.vertex_groups[preserve].index
            )
            options = {
                key: bands[key] for key in ("scale", "rtol", "maxiter") if key in bands
            }
            spec = importlib.util.spec_from_file_location(
                "surface_frequency", Path(__file__).with_name("surface_frequency.py")
            )
            splitter = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(splitter)
        try:
            data = {
                mode: self._capture(
                    mode, mask_index, preserve_index, with_triangles=options is not None
                )
                for mode in ("viewport", "render")
            }
            for item in data.values():
                residual = item["sculpt"] - item["smooth"]
                if options is None:
                    item["coarse"] = residual
                    item["fine"] = np.zeros_like(residual)
                else:
                    split = splitter.split_residual(
                        item["smooth"],
                        item["triangles"],
                        residual,
                        preserve=item["preserve"],
                        **options,
                    )
                    item["coarse"] = split["coarse"]
                    item["fine"] = split["fine"]
                    item["report"]["bands"] = split["report"]
            a, b = data.values()
            if a["report"]["vertices"] == b["report"]["vertices"] and (
                a["report"]["topology"] != b["report"]["topology"]
                or any(
                    not np.allclose(a[key], b[key], atol=1e-7, rtol=0)
                    for key in ("smooth", "mask", "coarse", "fine")
                )
            ):
                raise RuntimeError(
                    "Ambiguous equal-count viewport/render detail domains"
                )
            helpers = {
                mode: self._helper(mode, record) for mode, record in data.items()
            }
            group, modifier, nodes = self._nodes(helpers)
            for key, value in [
                ("strength", strength),
                ("coarse", coarse_strength),
                ("fine", fine_strength),
            ]:
                group.nodes[nodes[key]].outputs[0].default_value = float(value)
            modifier.show_viewport = True
            modifier.show_render = True
            report = {
                "strength": float(strength),
                "mask_group": mask_group,
                "domains": {mode: record["report"] for mode, record in data.items()},
                "bands": None
                if bands is None
                else dict(
                    bands, coarse=float(coarse_strength), fine=float(fine_strength)
                ),
                "scope": "Current-pose native residual with optional spatial bands and explicit preservation. Not automatic anatomical classification, contact or quality certification.",
            }
            record = {
                "format": FORMAT,
                "version": 1,
                "graph_version": 2,
                "modifier": modifier.name,
                "node_group": group.name,
                "helpers": {mode: helper.name for mode, helper in helpers.items()},
                "report": report,
            }
            record.update({key + "_node": value for key, value in nodes.items()})
            obj["_aw_multires_detail"] = json.dumps(record, allow_nan=False)
            obj["_aw_multires_detail_modifier"] = modifier.name
            obj["_aw_multires_detail_valid"] = True
            self.record = record
            obj.update_tag()
            bpy.context.view_layer.update()
            return report
        except Exception:
            self.clear()
            raise

    def clear(self):
        obj = self.obj
        modifier = obj.modifiers.get(obj.get("_aw_multires_detail_modifier", ""))
        if modifier:
            modifier.show_viewport = False
            modifier.show_render = False
        obj["_aw_multires_detail_valid"] = False
        obj.update_tag()
        bpy.context.view_layer.update()
