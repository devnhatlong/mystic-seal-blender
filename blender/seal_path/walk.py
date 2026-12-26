"""Kiem tra nhan vat (cao 1.8 m, ban kinh .35 m) di duoc het lo trinh."""
from mathutils import Vector
import bpy
PATH = {"chapel": [(0, -20), (0, .8)], "terrace": [(0, .8), (0, 8.6), (0, 13.6), (-2.2, 14.8), (-16.5, 14.8)],
        "crossing": [(-16.5, 14.8), (-20, 9.5), (-30, 9.5), (-36, 14), (-36, 41.5)], "garden": [(-36, 41.5), (-36, 93.5)]}


def check(zones=None):
    dg = bpy.context.evaluated_depsgraph_get()
    sc, bad, z = bpy.context.scene, 0, None
    fx = [o for o in sc.objects if o.name.startswith(("FogVolume", "Ember")) or ("Foliage" in o.name and "Turf" not in o.name)]  # co la di xuyen qua duoc
    for o in fx: o.hide_viewport = True
    dg.update()
    for zone, pts in PATH.items():
        if zones and zone not in zones:
            z = None
            continue
        for a, b in zip(pts, pts[1:]):
            a, b = Vector(a), Vector(b)
            n = max(1, int((b - a).length / .2)); d = (b - a).normalized(); s = Vector((-d.y, d.x))
            for i in range(n + 1):
                p = a.lerp(b, i / n); hs = []
                for off in (-.3, 0, .3):
                    q = p + s * off
                    ok, loc, *_ = sc.ray_cast(dg, Vector((*q, (3 if z is None else z + 1.0))), Vector((0, 0, -1)), distance=8)
                    if ok: hs.append(loc.z)
                if not hs:
                    print("WALK %s HOLE at (%.1f, %.1f)" % (zone, *p)); bad += 1; continue
                h = max(hs)
                if z is not None and abs(h - z) > .42:
                    print("WALK %s STEP %.2f at (%.1f, %.1f)" % (zone, h - z, *p)); bad += 1
                z = h
                for off in (-.3, 0, .3):
                    q = p + s * off
                    hit, l, _, _, o, _ = sc.ray_cast(dg, Vector((*q, z + .45)), Vector((0, 0, 1)), distance=1.4)
                    f, l2, _, _, o2, _ = sc.ray_cast(dg, Vector((*q, z + .9)), Vector((*d, 0)), distance=.2)
                    o_ = o if hit else o2 if f else None
                    if o_ and not any(k in o_.name for k in ("Foliage", "Grass", "Leaf")):
                        print("WALK %s BLOCKED at (%.1f, %.1f) by %s" % (zone, *q, o_.name)); bad += 1
    for o in fx: o.hide_viewport = False
    print("WALK RESULT:", "OK" if not bad else "%d problems" % bad)
    return bad
