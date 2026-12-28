"""blender -b --factory-startup --python blender/seal_path/build.py -- [--zones a,b] [--out file.blend] [--render 4,5] [--pct 50] [--samples 12] [--dir thu_muc] [--glb]
Khong co tham so: dung tat ca, luu blender/seal_path.blend va xuat public/models/seal_path.glb."""
import sys, os
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kit import *
import world, importlib, shutil, argparse
a = argparse.ArgumentParser()
for k in ("zones", "out", "render", "dir"):
    a.add_argument("--" + k)
a.add_argument("--pct", type=int, default=50); a.add_argument("--samples", type=int, default=12); a.add_argument("--glb", action="store_true"); a.add_argument("--check", action="store_true")
a = a.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
ALL = ["chapel", "terrace", "crossing", "garden", "vista"]
full = not a.zones
world.build()
for z in (a.zones.split(",") if a.zones else ALL):
    if os.path.exists(os.path.join(HERE, "zones", z + ".py")):
        random.seed(z)
        n0, t0 = set(scene.objects), time.time()
        importlib.import_module("zones." + z).build()
        new = [o for o in scene.objects if o not in n0 and o.type == "MESH"]
        print("ZONE %s objects=%d tris=%d %.1fs" % (z, len(new), sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in new), time.time() - t0))
import natural
natural.stones()                          # da tang, phien da: mai canh, me goc
plant_prune()
plant_normals()
natural.grass()                           # tam co phang -> khom co nhieu canh cong
if full:
    import wind
    wind.apply()                          # do mem cua co cay, nut gio, nhan vat di thu
natural.danh_dau()
scene["doors_open"] = 1
if a.out or not (a.render or a.check):
    out = os.path.abspath(a.out) if a.out else os.path.join(ROOT, "blender", "seal_path.blend")
    bpy.context.preferences.filepaths.save_version = 0
    for i in range(6):                    # git, trinh diet virus dang doc file thi Windows khong cho ghi de: doi roi thu lai
        try:
            bpy.ops.wm.save_as_mainfile(filepath=out, compress=True); break
        except RuntimeError as e:
            if i == 5: raise
            print("LUU chua duoc, thu lai:", e); time.sleep(5)
if a.glb or (full and not (a.render or a.check or a.out)):
    import leaf_sides
    leaf_sides.two_sided()
    for o in scene.objects:
        o.hide_select = False
        o.select_set(o.type in {"MESH", "EMPTY"} and not any(k in o.name for k in ("FogVolume", "Preview")))
    bpy.ops.export_scene.gltf(filepath=os.path.join(ROOT, "public", "models", "seal_path.glb"), export_format="GLB", use_selection=True, export_image_format="JPEG", export_animations=False)
if a.check:
    import walk
    walk.check(a.zones.split(",") if a.zones else None)
    if not a.zones or "terrace" in a.zones: walk.sealed()
if a.render:  # khoa de moi luc chi mot Blender dung GPU
    import shots, tempfile, atexit
    lock = os.path.join(tempfile.gettempdir(), "seal_gpu.lock")
    while True:
        try:
            os.mkdir(lock); break
        except FileExistsError:
            try:
                if time.time() - os.path.getmtime(lock) > 90: os.rmdir(lock)
            except OSError: pass
            time.sleep(.5)
    atexit.register(lambda: os.path.isdir(lock) and os.rmdir(lock))
    shots.render(a.render, a.pct, a.samples, a.dir or os.path.join(ROOT, "renders", "seal_path"))
shutil.rmtree(TEX, ignore_errors=True)
print("BUILD DONE %.1fs" % (time.time() - T0))
