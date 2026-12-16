import bpy
from pathlib import Path
import runpy

s = bpy.context.scene
for n in ["Skirt", "Sleeve1", "Sleeve-1", "Sash tail"]:
    matches = [o for o in s.objects if o.name.split(".")[0] == n]
    assert len(matches) == 1
    print(matches[0].name, flush=True)
    matches[0].name = n
for script in ["report_gale.py", "check_gale.py"]:
    runpy.run_path(str(Path(__file__).with_name(script)))
