"""blender -b blender/gothic_map.blend --python blender/render.py -- <phan_tram> <samples> [Cam_Hero ...]"""
import bpy, os, sys, time
a = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
s = bpy.context.scene
s.render.resolution_percentage = int(a[0]) if a else 100
s.eevee.taa_render_samples = int(a[1]) if len(a) > 1 else 48
out = os.path.join(os.path.dirname(bpy.data.filepath), "..", "renders")
for c in [o for o in s.objects if o.type == "CAMERA" and (len(a) < 3 or o.name in a[2:])]:
    t = time.time()
    s.camera = c
    s.render.filepath = os.path.abspath(os.path.join(out, c.name + ".png"))
    bpy.ops.render.render(write_still=True)
    print("RENDERED", c.name, "%.1fs" % (time.time() - t))
