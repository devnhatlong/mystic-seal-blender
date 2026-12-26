"""Nap lai file .glb va kiem tra duong di: blender -b --factory-startup --python blender/check_map.py"""
import bpy, os, sys
from mathutils import Vector
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(root, "public", "models", "gothic_map.glb"))
s = bpy.context.scene
dg = bpy.context.evaluated_depsgraph_get()
bad = 0
for x in (-.5, 0, .5):
    z, y = None, -98.0
    while y <= 57:
        top = 8 if z is None else z + 1.2
        ok, loc, *_ = s.ray_cast(dg, Vector((x, y, top)), Vector((0, 0, -1)))
        if not ok or (z is not None and abs(loc.z - z) > .45):
            print("BAD STEP x=%.1f y=%.1f z=%s -> %s" % (x, y, z, loc.z if ok else None)); bad += 1
        if ok:
            z = loc.z
            up, l2, _, _, o, _ = s.ray_cast(dg, Vector((x, y, z + .3)), Vector((0, 0, 1)), distance=1.7)
            fw, l3, _, _, o3, _ = s.ray_cast(dg, Vector((x, y, z + 1)), Vector((0, 1, 0)), distance=.25)
            if up or fw:
                print("BLOCKED x=%.1f y=%.1f by %s" % (x, y, (o if up else o3).name)); bad += 1
        y += .25
print("GLB meshes=%d objects=%d materials=%d images=%d start=%s" % (len(bpy.data.meshes), len(s.objects), len(bpy.data.materials), len(bpy.data.images), "PlayerStart" in s.objects))
print("PATH", "OK" if not bad else "FAILED %d" % bad)
sys.exit(1 if bad else 0)
