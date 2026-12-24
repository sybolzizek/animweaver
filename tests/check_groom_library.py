"""Blender -b --factory-startup -P check_groom_library.py -- original.blend Groom.blend"""
import sys
from pathlib import Path
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from operators.asset_guard import snapshot,require_unchanged
from operators.body_bind import append_portrait

base,groom=sys.argv[sys.argv.index('--')+1:]
bpy.ops.wm.open_mainfile(filepath=str(Path(base).resolve()),load_ui=False,use_scripts=False)
initial=snapshot(bpy.context.scene.objects['Portrait'])
bpy.ops.wm.read_factory_settings(use_empty=True)
scene=bpy.context.scene
rig=append_portrait(Path(groom).resolve(),scene.collection)
require_unchanged(initial,scene.objects['Portrait'])
for name in ['Fitted hair','Part growth']:
    obj=scene.objects[name]
    assert obj.parent==rig and not obj.hide_render
    print(name,len(obj.data.curves))
assert 'Source guides' not in scene.objects
print('Portrait and visible hair preserved')
