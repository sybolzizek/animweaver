"""Non-destructive material isolation for still-render comparisons."""

from contextlib import contextmanager


@contextmanager
def isolate_revisions(pairs, rollback):
    """Switch only the implicated pass IDs to their verified carriers.

    Map each positive pass index to (original objects, proposed objects).
    Both sets must include their own dependent trims, fibres and attachments.
    Material-only revisions may instead use isolate_surface_layers.
    """
    rollback = set(rollback)
    if rollback.difference(pairs):
        raise ValueError("Missing original for a blocked layer")
    restore = {}
    try:
        for index, (base, edited) in pairs.items():
            if index <= 0 or not base or not edited:
                raise ValueError("Each pass needs two nonempty revisions")
            for objects, hide in (
                (base, index not in rollback),
                (edited, index in rollback),
            ):
                for obj in objects:
                    if obj.pass_index != index or obj in restore:
                        raise ValueError("Pass index mismatch or duplicate carrier")
                    restore[obj] = obj.hide_render
                    obj.hide_render = hide
        yield
    finally:
        for obj, state in restore.items():
            obj.hide_render = state


@contextmanager
def isolate_surface_layers(objects, classify, active, neutral):
    """Replace inactive slots per object, without editing shared mesh data."""
    restore = []
    try:
        for obj in objects:
            if obj.hide_render:
                continue
            for slot in obj.material_slots:
                material = slot.material
                if material is None:
                    continue
                layer = classify(obj, material)
                if layer is None or layer in active:
                    continue
                restore.append((slot, slot.link, material))
                slot.link = "OBJECT"
                slot.material = neutral
        yield
    finally:
        for slot, link, original in reversed(restore):
            slot.material = original
            slot.link = link
