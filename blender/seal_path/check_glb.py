"""Nap lai seal_path.glb va kiem tra lo trinh: blender -b --factory-startup --python blender/seal_path/check_glb.py"""
import bpy, os, sys
sys.dont_write_bytecode = True
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import walk
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=os.path.join(here, "..", "..", "public", "models", sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "seal_path.glb"))
o = bpy.context.scene.objects
print("GLB objects=%d meshes=%d materials=%d images=%d tris=%d" % (len(o), len(bpy.data.meshes), len(bpy.data.materials), len(bpy.data.images), sum(len(x.data.polygons) for x in o if x.type == "MESH")))
print("GLB co cua va diem xuat phat:", all(n in o for n in ("DoorL", "DoorR", "PlayerStart")), "| suong bi xuat nham:", [x.name for x in o if "FogVolume" in x.name])
sys.exit(1 if walk.check() + walk.sealed() else 0)
