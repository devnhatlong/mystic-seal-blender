"""Render cac camera. Anh 1-2 cua dong, con lai cua mo.
blender -b blender/seal_path.blend --python blender/seal_path/shots.py -- 1-23 100 32 renders/seal_path"""
import bpy, os, sys, math, time


def render(which, pct, samples, out):
    s = bpy.context.scene
    ids = []
    for p in str(which).split(","):
        x = [int(k) for k in p.split("-")]
        ids += range(x[0], x[-1] + 1)
    s.render.resolution_percentage, s.eevee.taa_render_samples = int(pct), int(samples)
    if "PreviewPlayer" in s.objects:                 # anh tinh: an nhan vat di thu, co khong re
        p = s.objects["PreviewPlayer"]
        p.hide_render, s["Gat co"] = True, 0.
        s.update_tag(); s.frame_set(1)
    for i in ids:
        t = time.time()
        for n, d in (("DoorL", 1), ("DoorR", -1)):
            if n in s.objects:
                s.objects[n].rotation_euler.z = math.radians(d * (0 if i < 3 else 54 if i == 3 else 78))
        # phoi sang rieng tung goc (nhu mat thich nghi trong game)
        s.view_settings.exposure = .22 + {4: .2, 6: -.35, 7: -.4, 8: -.15, 9: -.35, 10: -.45, 11: -.3, 13: .4, 15: .1, 16: -.1, 17: -.4, 18: -.35, 19: -.45, 20: -.35, 21: -.2, 22: -.35, 23: -.3}.get(i, 0)
        s.camera = s.objects["Cam_%02d" % i]
        s.render.filepath = os.path.abspath(os.path.join(out, "%02d.png" % i))
        bpy.ops.render.render(write_still=True)
        print("RENDERED %02d %.1fs" % (i, time.time() - t))


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    render(*(a + ["1-23", 100, 32, "renders/seal_path"][len(a):]))
