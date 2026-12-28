"""Tao ban nhe cho game tu seal_path.blend:
  public/models/seal_path_web.glb        hinh anh, da giam luoi va nen Draco (trinh duyet can DRACOLoader)
  public/models/seal_path_blockers.glb   tuong VO HINH chan mep vuc (chi dung de va cham, dung hien thi)
blender -b --factory-startup blender/seal_path.blend --python blender/seal_path/export_game.py
Them "-- --tuong" o cuoi de chi xuat tuong chan (ban Unreal dung cach nay)."""
import bpy, bmesh, os, sys, random, time
from collections import deque
from mathutils import Vector
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import walk, leaf_sides
OUT = os.path.join(HERE, "..", "..", "public", "models")
sc, t0 = bpy.context.scene, time.time()
RATIO = {"Terrain": .60, "BridgeRopes": .45, "GardenArenaFloor": .5, "SealWardenPlinth": .5, "GardenArenaRing": .6}  # ti le mat giu lai (tuong SealWarden giu nguyen de khong hong ngon tay)
THIN = .30  # bo bot 30% la/ngon co (manh 1-2 mat)


def tris():
    return sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in sc.objects if o.type == "MESH" and not any(k in o.name for k in ("FogVolume", "Preview")))


# ---------------------------------------------------------------- 1. vat chan: loang tu diem xuat phat
G, UP, DOWN, LOW = .4, 1.15, 1.2, -4.5  # o luoi, treo toi da (nhay), bac xuong toi da, day vuc
SHUT = [(-10.4, -.2, -1), (-10.4, 13.15, -1), (-10.4, 13.15, 14), (-10.4, -.2, 14)]  # mat chan trong long tuong tay (terrace.west_wall): nhay cao may cung khong vuot


def blockers():
    hide = [o for o in sc.objects if any(k in o.name for k in ("FogVolume", "Preview", "Ember", "Foliage", "Rift", "Vista", "Seal Ring", "BridgeRopes"))]  # day thung manh: khong tinh la tuong
    for o in hide: o.hide_viewport = True
    me = bpy.data.meshes.new("Shut"); me.from_pydata(SHUT, [], [(0, 1, 2, 3)])
    shut = bpy.data.objects.new("Shut", me); sc.collection.objects.link(shut)
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    s = sc.objects["PlayerStart"].location

    def ground(i, j, z):
        ok, p, *_ = sc.ray_cast(dg, Vector((i * G, j * G, z + UP + .2)), Vector((0, 0, -1)), distance=UP + DOWN + .4)
        return p.z if ok and p.z > LOW and p.z - z <= UP else None

    def clear(i, j, a, b, z):  # co vat cao chan giua hai o khong (tuong, cot)
        for h in (1.3, 1.7):
            if not sc.ray_cast(dg, Vector((i * G, j * G, z + h)), Vector((a - i, b - j, 0)), distance=G)[0]:
                return True
        return False
    st = (round(s.x / G), round(s.y / G))
    Z, Q, E = {st: s.z}, deque([st]), []
    while Q:
        i, j = Q.popleft(); z = Z[i, j]
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            n = (i + di, j + dj)
            if not clear(i, j, *n, z):
                continue
            h = ground(*n, z)
            if h is None:
                up = sc.ray_cast(dg, Vector((n[0] * G, n[1] * G, z + 6)), Vector((0, 0, -1)), distance=6 - UP)[0]
                if not up:
                    E.append((i, j, di, dj, z))
            elif n not in Z:
                Z[n] = h; Q.append(n)
    E = [e for e in E if (e[0] + e[2], e[1] + e[3]) not in Z]
    # khe van / lo nho (<= 12 o, bi loi di bao quanh): lat san vo hinh thay vi dung tuong giua duong
    miss, v, f, patch = {(e[0] + e[2], e[1] + e[3]): e[4] for e in E}, [], [], set()
    for c in list(miss):
        if c in patch: continue
        comp, st_ = {c}, [c]
        while st_ and len(comp) <= 12:
            i, j = st_.pop()
            for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if n not in Z and n not in comp:
                    comp.add(n); st_.append(n)
        if len(comp) <= 12: patch |= comp
    for i, j in patch:
        zs = [Z[n] for n in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)) if n in Z]
        if not zs: continue
        z, k = min(zs), len(v)
        v += [((i + a) * G, (j + b) * G, z) for a, b in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))]
        f.append((k, k + 1, k + 2, k + 3))
    floor = len(f)
    E = [e for e in E if (e[0] + e[2], e[1] + e[3]) not in patch]
    # tu kiem tra: moi canh tu o di duoc sang vuc phai co tuong chan; canh nao ho thi dung them
    have = {e[:4] for e in E}
    leak = [(i, j, di, dj, z) for (i, j), z in Z.items() for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1))
            if (i + di, j + dj) not in Z and (i + di, j + dj) not in patch and (i, j, di, dj) not in have
            and not any(sc.ray_cast(dg, Vector((i * G, j * G, z + h)), Vector((di, dj, 0)), distance=G * 1.5)[0] for h in (.25, .5, .8, 1.1, 1.3, 1.7))]
    E += leak
    print("BLOCK lat san %d o, va them %d canh ho %s" % (floor, len(leak), [(round(e[0] * G, 1), round(e[1] * G, 1)) for e in leak[:12]]))
    for i, j, di, dj, z in E:
        cx, cy = (i + di * .5) * G, (j + dj * .5) * G
        a, b = (cx - dj * G * .5, cy - di * G * .5), (cx + dj * G * .5, cy + di * G * .5)
        k = len(v)
        v += [(*a, z - 1.5), (*b, z - 1.5), (*b, z + 4), (*a, z + 4)]
        f.append((k, k + 1, k + 2, k + 3))
    bpy.data.objects.remove(shut)
    f.append(tuple(range(len(v), len(v) + 4))); v += SHUT
    me = bpy.data.meshes.new("Blockers")
    me.from_pydata(v, [], f)
    o = bpy.data.objects.new("Blockers", me)
    sc.collection.objects.link(o)
    for x in hide: x.hide_viewport = False
    xs, ys = [k[0] * G for k in Z], [k[1] * G for k in Z]
    print("BLOCK o di duoc=%d, x %.0f..%.0f, y %.0f..%.0f, tuong chan=%d" % (len(Z), min(xs), max(xs), min(ys), max(ys), len(f) - floor))
    return o, Z


def export(objs, name, **kw):
    for o in sc.objects:
        o.hide_select = False
        o.select_set(o in objs)
    p = os.path.abspath(os.path.join(OUT, name))
    bpy.ops.export_scene.gltf(filepath=p, export_format="GLB", use_selection=True, export_animations=False, **kw)
    print("EXPORT %s %.1f MB" % (name, os.path.getsize(p) / 1e6))


# ---------------------------------------------------------------- 2. giam luoi
def thin(me, r):
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.faces.ensure_lookup_table()
    seen, kill = set(), []
    for f in bm.faces:
        if f.index in seen: continue
        isl, st = [f], [f]; seen.add(f.index)
        while st:
            for e in st.pop().edges:
                for g in e.link_faces:
                    if g.index not in seen:
                        seen.add(g.index); isl.append(g); st.append(g)
        if len(isl) <= 2 and r.random() < THIN: kill += isl
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    bm.to_mesh(me); bm.free()


def weld(me):
    bm = bmesh.new(); bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bm.to_mesh(me); bm.free()


for o in bpy.context.view_layer.objects: o.hide_set(False); o.hide_viewport = False   # vat dang an tam (phim H) van la mot phan cua map
block, _ = blockers()
if walk.check() or walk.sealed(): sys.exit("Duong di bi chan, hoac loi trai san truoc bi ho")
export([block], "seal_path_blockers.glb", export_materials="NONE", export_normals=False, export_texcoords=False)
if "--tuong" in sys.argv: sys.exit()
bpy.data.objects.remove(block)
n0, r, done = tris(), random.Random(1), set()
for o in list(sc.objects):
    if o.type != "MESH" or any(k in o.name for k in ("FogVolume", "Preview")) or o.data.name in done: continue
    done.add(o.data.name)
    k = RATIO.get(o.name)
    if any(m and m.name.startswith(("Plant", "Ember")) for m in o.data.materials):
        continue                                 # tam la: da nhe san, giu nguyen phap tuyen rieng
    if "Foliage" in o.data.name or "Foliage" in o.name:
        thin(o.data, r)
    elif k:
        weld(o.data)
        m = o.modifiers.new("Decimate", "DECIMATE"); m.ratio = k
        dg = bpy.context.evaluated_depsgraph_get()
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg))
        o.modifiers.clear(); o.data = me
print("TRIS %d -> %d" % (n0, tris()))
if walk.check(): sys.exit("Giam luoi lam hong duong di")
leaf_sides.two_sided()
print("CHU Y: ban web chua co co tung soi (GrassFieldFoliage), nen dong co trong seal_path_web.glb se trong. Game chay bang Unreal khong dung file nay")
export([o for o in sc.objects if o.type in {"MESH", "EMPTY"} and not any(k in o.name for k in ("FogVolume", "Preview", "GrassField"))], "seal_path_web.glb",
       export_image_format="WEBP", export_image_quality=82, export_draco_mesh_compression_enable=True, export_draco_mesh_compression_level=6,
       export_draco_position_quantization=16, export_draco_normal_quantization=9, export_draco_texcoord_quantization=13)
print("GAME DONE %.1fs" % (time.time() - t0))
