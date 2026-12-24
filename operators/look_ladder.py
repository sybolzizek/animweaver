"""Non-destructive material isolation for still-render comparisons."""
from contextlib import contextmanager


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

