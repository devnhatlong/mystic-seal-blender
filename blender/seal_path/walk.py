"""Kiem tra nhan vat (cao 1.8 m, ban kinh .35 m) di duoc het lo trinh."""
from collections import deque
from mathutils import Vector
import bpy
PATH = {"chapel": [(0, -20), (0, .8)], "terrace": [(0, .8), (0, 8.6), (0, 13.6), (-2.2, 14.8), (-16.5, 14.8)],
        "crossing": [(-16.5, 14.8), (-20, 9.5), (-30, 9.5), (-36, 14), (-36, 41.5)], "garden": [(-36, 41.5), (-36, 93.5)],
        "portal": [(-36, 83), (-29.3, 84.1), (-24.4, 85.1)]}        # tu san tron sang cong vang (tuong phai da lui, zones/garden.BACK)


def check(zones=None):
    dg = bpy.context.evaluated_depsgraph_get()
    sc, bad, z = bpy.context.scene, 0, None
    fx = [o for o in sc.objects if o.name.startswith(("FogVolume", "Ember", "Preview")) or ("Foliage" in o.name and "Turf" not in o.name)]  # co la di xuyen qua duoc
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


def sealed():
    """San truoc chi duoc noi voi phia tay bang cau go. Loang tu san, nhay cao 1.15 m, leo duoc len moi vat; cau go (y > 12.95) coi nhu bi chan.
    Hai dieu kien: khong luoi nao loang toi x < -11.6, va dinh tuong cao hon cho dung cao nhat gan tuong it nhat mot cu nhay + .2 m
    (dieu kien sau bat ca cu nhay xa ma luoi khong thu)."""
    sc, UP, XW = bpy.context.scene, 1.15, -10.4
    fx = [o for o in sc.objects if o.name.startswith(("FogVolume", "Ember", "Preview")) or ("Foliage" in o.name and "Turf" not in o.name)]
    for o in fx: o.hide_viewport = True
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    ray = lambda p, d, L: sc.ray_cast(dg, Vector(p), Vector(d), distance=L)
    bad, high = 0, (0, 0, 0)
    for G in (.4, .3, .2, .15):
        s = (0, round(5 / G))
        Z, par, st, out = {s: ray((0, 5, 2), (0, 0, -1), 4)[1].z}, {s: None}, deque([s]), None
        while st and not out:
            c = st.popleft(); z = Z[c]; x, y = c[0] * G, c[1] * G
            for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                n = (c[0] + d[0], c[1] + d[1]); a, b = n[0] * G, n[1] * G
                if n in Z or not (-14 < a < 3 and .1 < b < 12.95): continue
                if all(ray((x, y, z + h), (*d, 0), G)[0] for h in (UP + .1, UP + .5)): continue      # vat cao hon tam nhay chan ngang
                ok, p, *_ = ray((a, b, z + UP + .2), (0, 0, -1), UP + 3)
                if not ok or p.z > z + UP: continue
                if any(ray((a, b, p.z + .5), (*k, 0), .09)[0] for k in ((1, 0), (-1, 0), (0, 1), (0, -1))): continue      # go hep hon 9 cm sat tuong: nguoi ban kinh .3 truot xuong
                Z[n], par[n] = p.z, c; st.append(n)
                if a > XW - .5 and a < XW + 4.5: high = max(high, (round(p.z, 2), round(a, 1), round(b, 1)))
                if a < -11.6: out = n; break
        path = []
        while out: path.append((round(out[0] * G, 1), round(out[1] * G, 1), round(Z[out], 1))); out = par[out]
        if path: print("WALK LEFT: HO (luoi %.2f) qua %s" % (G, path[::-3])); bad += 1
    low = min((ray((XW, .2 + .1 * i, 30), (0, 0, -1), 60)[1].z, round(.2 + .1 * i, 1)) for i in range(128))
    if low[0] < high[0] + UP + .2:
        print("WALK LEFT: tuong thap nhat %.2f tai y=%.1f, nhung dung duoc o cao %s" % (*low, high)); bad += 1
    for o in fx: o.hide_viewport = False
    if not bad: print("WALK LEFT: bit kin (tuong thap nhat %.2f, cho dung cao nhat %.2f)" % (low[0], high[0]))
    return bad
