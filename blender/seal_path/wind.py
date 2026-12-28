"""Gio: co, bui, canh cay, day leo, co rach dung dua; co re ra khi nhan vat di qua.
Chuyen dong chay tren GPU bang o Displacement cua vat lieu (nhom nut SealWind), khong tao khung xuong hay shape key.

Moi dinh cua cay co mang lop UV thu hai ten "Wind" = (s, q), xuat kem vao .glb (TEXCOORD_1, nho glTF lat truc: v = 1 - q):
  s        bien do dung dua, met (goc = 0, ngon lon nhat)
  q > 0    do cao co the bi nhan vat gat, met (co, duong xi, bui); q = 0: khong bi gat (day leo, co rach)
  q < 0    cay lon: chuyen dong cham, ca tan di cung nhau
Co va duong xi mang them lop "WindRoot" (TEXCOORD_2, cung bi lat truc) = do lech ngang (x, y) tu goc khom toi dinh
(goc = dinh - do lech), de ca khom re ve mot phia.
Thoi gian va vi tri nhan vat di vao vat lieu qua thuoc tinh cua tung vat (nut Attribute kieu Object). KHONG gan driver vao nut vat lieu va KHONG dung
Attribute kieu View Layer: Blender se dung lai moi vat lieu o tung khung hinh (do duoc: 4 thay vi 23 khung/giay).
Doi suc gio trong Blender: khung Properties, the Scene, muc Custom Properties (Suc gio, Gat co). Xoa nhan vat di thu thi gio van thoi, chi mat phan co re."""
import bpy, math, time
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import blades

LOOP = 960                       # so khung hinh cua mot vong lap (40 giay): moi tan so la boi cua 1 / LOOP nen lap khong giat
DIR = (.96, .28)                 # huong gio (cay trong map nga ve +X)
GUST = 1.0
REACH, TAIL = .75, 1.5          # ban kinh re co, chieu dai vet co con nga phia sau nhan vat
LEAFY = ("Plant",)               # vat lieu la: them rung nhe
GRASSY = ("DryGrass", "OliveLeaf", "GoldenGrass", "StrawGrass", "GrassBlade")
STEMS = ("Bark", "GaleBark")
CLOTH = ("BannerCloth",)
STILL = ("Litter", "Leaves", "Soil", "Turf", "Twigs", "Cobweb", "Papers", "Wisp")   # la rung nam dat, day gai kho...: dung yen
CELLS = 2048


# ------------------------------------------------------------------ do mem cua tung dinh
def _get(c, k, w=1, t=np.float32):
    a = np.empty(len(c) * w, t); c.foreach_get(k, a)
    return a.reshape(-1, w) if w > 1 else a


def _islands(nv, edges):
    """Nhan so dao luoi cho tung dinh (hop cac dinh noi nhau)."""
    p = np.arange(nv)
    a, b = edges[:, 0], edges[:, 1]
    while True:
        m = np.minimum(p[a], p[b])
        q = p.copy()
        np.minimum.at(q, a, m); np.minimum.at(q, b, m)
        q = q[q]
        if (q == p).all(): return p
        p = q


def _clear(me):
    for k in ("WindRoot", "Wind"):
        if me.uv_layers.get(k): me.uv_layers.remove(me.uv_layers[k])


def _write(me, s, q, root=None):
    """Ghi lop UV "Wind" (va "WindRoot" cho co); giu UVMap la lop chinh."""
    _clear(me)
    main = me.uv_layers[0].name
    vi = _get(me.loops, "vertex_index", 1, np.int32)
    for k, a in (("Wind", np.stack((s, q), 1)), ("WindRoot", root)):
        if a is not None: me.uv_layers.new(name=k, do_init=False).data.foreach_set("uv", a[vi].astype(np.float32).ravel())
    me.uv_layers.active = me.uv_layers[main]; me.uv_layers[main].active_render = True


def _ground(objs):
    V, F, n = [], [], 0
    for o in objs:
        me, M = o.data, np.array(o.matrix_world)
        co = _get(me.vertices, "co", 3) @ M[:3, :3].T + M[:3, 3]
        me.calc_loop_triangles()
        V.append(co); F.append(_get(me.loop_triangles, "vertices", 3, np.int32) + n); n += len(co)
    return BVHTree.FromPolygons(np.concatenate(V).tolist(), np.concatenate(F).tolist())


def _names(me, p): return [i for i, m in enumerate(me.materials) if m and m.name.startswith(p)]


def _tree(objs):
    """Than va tan cua mot cay: do dung dua la ham cua vi tri nen la khong roi khoi canh."""
    co = [(_get(o.data.vertices, "co", 3)) for o in objs]
    A = np.concatenate(co)
    k = objs[0].matrix_world.to_scale().z
    top = np.percentile(A[:, 2], 99.5)
    base = co[0][co[0][:, 2] < top * .12][:, :2].mean(0) if (co[0][:, 2] < top * .12).any() else np.zeros(2)
    size = top * k
    amp = .047 * size ** 1.1                               # cay 5 m: .28 m, cay 13 m: .79 m o ngon
    for o, c in zip(objs, co):
        h = np.clip((c[:, 2] - .04 * top) / (.96 * top), 0, 1.3)
        r = np.hypot(c[:, 0] - base[0], c[:, 1] - base[1]) / top
        s = amp * (h ** 1.7 + .30 * np.clip(r, 0, 1) * np.clip(h * 3, 0, 1))
        _write(o.data, s, np.full(len(c), -1.))


def _cloth(o, slot):
    """Co rach: mep tren buoc vao thanh ngang dung yen, cang xuong duoi cang bay."""
    me = o.data
    co = _get(me.vertices, "co", 3)
    M = np.array(o.matrix_world); co = co @ M[:3, :3].T + M[:3, 3]
    mi, st, tot = _get(me.polygons, "material_index", 1, np.int32), _get(me.polygons, "loop_start", 1, np.int32), _get(me.polygons, "loop_total", 1, np.int32)
    vi = _get(me.loops, "vertex_index", 1, np.int32)
    use = np.unique(np.concatenate([vi[a:a + b] for a, b in zip(st[np.isin(mi, slot)], tot[np.isin(mi, slot)])]))
    s, left = np.zeros(len(co)), use
    while len(left):                                       # tach tung la co theo khoang cach
        d = np.hypot(co[left, 0] - co[left[0], 0], co[left, 1] - co[left[0], 1])
        mine = left[d < 3.5]
        s[mine] = np.minimum(.20 * np.clip(co[mine, 2].max() - co[mine, 2] - .05, 0, None) ** 1.15, .5)
        left = left[d >= 3.5]
    _write(me, s, np.zeros(len(co)))


def _plants(o, bvh):
    me = o.data
    co = _get(me.vertices, "co", 3)
    M = np.array(o.matrix_world); co = (co @ M[:3, :3].T + M[:3, 3]).astype(np.float64)
    lab = _islands(len(co), _get(me.edges, "vertices", 2, np.int32))
    # la cung vi tri nhung khac dinh (dai la gom nhieu o roi): hop bang toa do
    key = np.round(co, 4)
    _, inv = np.unique(key, axis=0, return_inverse=True); inv = inv.ravel()
    first = np.full(inv.max() + 1, len(co)); np.minimum.at(first, inv, np.arange(len(co)))
    lab = _islands(len(co), np.concatenate((_get(me.edges, "vertices", 2, np.int32), np.stack((np.arange(len(co)), first[inv]), 1))))
    uv, vi = _get(me.uv_layers[0].data, "uv", 2), _get(me.loops, "vertex_index", 1, np.int32)
    st, tot, mi = _get(me.polygons, "loop_start", 1, np.int32), _get(me.polygons, "loop_total", 1, np.int32), _get(me.polygons, "material_index", 1, np.int32)
    pl = np.repeat(np.arange(len(st)), tot)
    matv, uvv = np.zeros(len(co), np.int32), np.zeros((len(co), 2))
    np.add.at(uvv, vi, uv); cnt = np.bincount(vi, minlength=len(co)); uvv /= np.maximum(cnt, 1)[:, None]
    matv[vi] = mi[pl]
    leafy, grassy = np.isin(matv, _names(me, LEAFY)), np.isin(matv, GR := [i for i, m in enumerate(me.materials) if m and m.name in GRASSY])
    ids, li = np.unique(lab, return_inverse=True); n = len(ids)
    lo, hi = np.full(n, 1e9), np.full(n, -1e9)
    np.minimum.at(lo, li, co[:, 2]); np.maximum.at(hi, li, co[:, 2])
    ctr = np.stack([np.bincount(li, co[:, a], n) for a in range(2)], 1) / np.bincount(li, minlength=n)[:, None]
    low = np.full(n, -1); od = np.argsort(-co[:, 2]); low[li[od]] = od       # dinh thap nhat cua dao
    uvm = np.stack([np.bincount(li, uvv[:, a], n) for a in range(2)], 1) / np.bincount(li, minlength=n)[:, None]
    lf, gr = np.bincount(li, leafy, n) > 0, np.bincount(li, grassy, n) > 0
    px, py = uvm[:, 0] * CELLS, (1 - uvm[:, 1]) * CELLS
    litter = any(m and m.name.startswith("PlantLitter") for m in me.materials)
    blade = gr | lf & (not litter) & ((py < 512) | (py < 1024) & (px < 1024))     # co, co bong, co lun
    fern = lf & (not litter) & (py >= 512) & (py < 1024) & (px >= 1024)
    wall = lf & (not litter) & (py >= 1536) & (px < 1024) | ("Ivy" in o.name)     # thuong xuan, day ru
    gz = np.empty(n)
    for i in range(n):
        p = co[low[i]]
        hit = bvh.ray_cast(Vector((p[0], p[1], p[2] + .22)), Vector((0, 0, -1)), 4)[0]
        gz[i] = hit.z if hit else p[2]
    soft = blade | fern
    gz[soft] = np.maximum(gz, lo)[soft]                                       # khom sat mep san, mep vuc: tia roi xuong tang duoi, goc van phai dung yen
    rest = np.flatnonzero(~soft)
    if len(rest):                                                             # chum la le cua bui dung chung mat dat voi ca bui
        kd = KDTree(len(rest))
        for j, i in enumerate(rest): kd.insert((*ctr[i], 0), j)
        kd.balance(); g0 = gz.copy()
        for i in rest: gz[i] = max(g0[i], min(np.median([g0[rest[j]] for _, j, _ in kd.find_range((*ctr[i], 0), .8)]), lo[i]))
    h = np.clip(co[:, 2] - gz[li], 0, None)
    H = np.maximum(hi - gz, .05)[li]
    t = np.clip(h / H, 0, 1)
    s = .13 * h * np.clip(h / .35, 0, 1)                                      # bui, canh con
    q = .55 * h
    lean = np.full(n, 0.); np.maximum.at(lean, li, np.hypot(co[:, 0] - co[low[li], 0], co[:, 1] - co[low[li], 1]))
    L = np.clip(np.hypot(H, lean[li] * .8), H, 1.45 * H)                      # chieu dai ngon co, co ca phan nga
    b = blade[li]; s[b] = (.46 * L * t ** 1.6)[b]; q[b] = (L * t)[b]
    f = fern[li]; s[f] = (.22 * h)[f]; q[f] = (.8 * h)[f]
    w = wall[li]; s[w] = np.clip(.05 * (hi[li] - co[:, 2]), .012, .07)[w]; q[w] = 0
    s, q = np.minimum(s, .32), np.minimum(q, 1.2)
    if "Chapel" in o.name: s *= .35
    bad = soft[li] & (np.arange(len(co)) == low[li]) & (s > .03)
    if bad.any(): print("WIND CANH BAO %s: %d khom co troi goc" % (o.name, bad.sum()))
    root = None
    if soft.any():
        m = t < .2; m[low] = True                                             # tam cua chan khom
        c = np.stack([np.bincount(li[m], co[m, a], n) for a in range(2)], 1) / np.bincount(li[m], minlength=n)[:, None]
        root = np.where(soft[li][:, None], co[:, :2] - c[li], 0)
    _write(me, s, q, root)
    return n


def weights():
    t0, sc = time.time(), bpy.context.scene
    O = [o for o in sc.objects if o.type == "MESH" and len(o.data.polygons)]
    solid = [o for o in O if not any(k in o.name for k in ("FogVolume", "Ember", "Rift", "Vista", "Rope", "Preview", "Seal Ring", "GardenTree", "BareTree")) and ("Foliage" not in o.name or "Turf" in o.name)]
    bvh, done, rep = _ground(solid), set(), []
    for o in O:
        if o.data.name in done: continue
        nm, me = o.name, o.data
        if nm.startswith(("GardenTree_", "BareTreeTrunk")):
            pair = [o, sc.objects.get(nm.replace("GardenTree_", "GardenTreeFoliage_").replace("BareTreeTrunk", "BareTreeFoliage"))]
            pair = [p for p in pair if p]
            _tree(pair); done |= {p.data.name for p in pair}; rep.append("%s cay" % nm)
        elif nm == "Embers":
            _write(me, np.full(len(me.vertices), .55), np.full(len(me.vertices), -1.)); done.add(me.name)
        elif "Foliage" in nm and "Tree" not in nm and not any(k in nm for k in STILL if not (k == "Litter" and "Grass" in nm)):
            n = _plants(o, bvh); done.add(me.name); rep.append("%s %d" % (nm, n))
        else:
            c = [i for i, m in enumerate(me.materials) if m and m.name in CLOTH]
            if c and "Furniture" not in nm: _cloth(o, c); rep.append("%s co" % nm)      # trong nha nguyen chi la bia sach
            else: _clear(me)
            done.add(me.name)
    print("WIND trong so: %d luoi, %.1fs | %s" % (sum(bool(o.data.uv_layers.get("Wind")) for o in O), time.time() - t0, ", ".join(rep)))


# ------------------------------------------------------------------ nut vat lieu
class S:
    """O nut kem phep tinh, de viet cong thuc nhu binh thuong."""
    nt = None

    def __init__(self, s): self.s = s

    @staticmethod
    def op(kind, *a):
        n = S.nt.nodes.new("ShaderNodeMath"); n.operation = kind; n.hide = True
        for i, x in enumerate(a):
            if isinstance(x, S): S.nt.links.new(x.s, n.inputs[i])
            else: n.inputs[i].default_value = x
        return S(n.outputs[0])

    def __add__(a, b): return S.op("ADD", a, b)
    __radd__ = __add__
    def __sub__(a, b): return S.op("SUBTRACT", a, b)
    def __rsub__(a, b): return S.op("SUBTRACT", b, a)
    def __mul__(a, b): return S.op("MULTIPLY", a, b)
    __rmul__ = __mul__
    def __truediv__(a, b): return S.op("DIVIDE", a, b)


sin = lambda a: S.op("SINE", a)
clamp01 = lambda a: S.op("MINIMUM", S.op("MAXIMUM", a, 0.), 1.)
lerp = lambda a, b, t: (b - a) * t + a


def controls(player, tail):
    """Moi luoi co lop "Wind" mang cac thuoc tinh ma vat lieu doc: thoi gian, suc gio, vi tri nhan vat. Nut dieu khien nam o Scene."""
    sc, n = bpy.context.scene, 0
    for k, hi, tip in (("Suc gio", 2., "0 = lang gio, 1 = mac dinh, 2 = gio lon"), ("Gat co", 1.5, "0 = co khong re khi nhan vat di qua")):
        sc[k] = GUST if k == "Suc gio" else 1.0
        sc.id_properties_ui(k).update(min=0., max=hi, soft_min=0., soft_max=hi, default=sc[k], description=tip)
    sc.update_tag(); bpy.context.view_layer.update()
    for o in list(sc.objects) + blades.mau():
        if o.type != "MESH": continue
        if o.animation_data:
            for f in [f for f in o.animation_data.drivers if "gio_" in f.data_path]: o.driver_remove(f.data_path, f.array_index)
        for k in [k for k in o.keys() if k.startswith("gio_")]: del o[k]
        if not o.data.uv_layers.get("Wind"): continue
        o["gio_t"], o["gio_suc"], o["gio_gat"], o["gio_nv"], o["gio_vet"] = 0., GUST, 1., [0., 0., -99.], [0., 0., -99.]

        def drive(path, i, expr, knob=None, ob=None, ch=None):
            d = (o.driver_add(path) if i is None else o.driver_add(path, i)).driver
            d.type, d.expression = "SCRIPTED", expr
            if knob:
                v = d.variables.new(); v.name, v.type = "a", "SINGLE_PROP"
                v.targets[0].id_type = "SCENE"; v.targets[0].id = sc; v.targets[0].data_path = '["%s"]' % knob
            if ob:
                v = d.variables.new(); v.name, v.type = "b", "TRANSFORMS"
                v.targets[0].id = ob; v.targets[0].transform_type, v.targets[0].transform_space = ch, "WORLD_SPACE"
        drive('["gio_t"]', None, "frame"); drive('["gio_suc"]', None, "a", "Suc gio"); n += 2
        q = np.empty(len(o.data.loops) * 2, np.float32); o.data.uv_layers["Wind"].data.foreach_get("uv", q)
        if q[1::2].max() <= 0: continue                          # cay lon, day leo, co rach: nhan vat khong gat
        drive('["gio_gat"]', None, "a * b", "Gat co", player, "SCALE_X"); n += 7      # xoa nhan vat: driver hong, gia tri ve 0, co thoi re
        for name, ob in (("gio_nv", player), ("gio_vet", tail)):
            for i in range(3): drive('["%s"]' % name, i, "b", None, ob, "LOC_" + "XYZ"[i])
    bpy.context.view_layer.update()
    print("WIND driver:", n)


def group():
    """Nhom nut SealWind: vao = do rung cua la; ra = vector dich chuyen (he toa do the gioi)."""
    g = bpy.data.node_groups.get("SealWind")
    if g: bpy.data.node_groups.remove(g)
    g = bpy.data.node_groups.new("SealWind", "ShaderNodeTree")
    S.nt = g
    g.interface.new_socket("Rung la", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0
    g.interface.new_socket("Che trong nha", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 0
    g.interface.new_socket("Displacement", in_out="OUTPUT", socket_type="NodeSocketVector")
    new = lambda t: g.nodes.new("ShaderNode" + t)
    gi, go = g.nodes.new("NodeGroupInput"), g.nodes.new("NodeGroupOutput")

    def prop(name, vec=False):
        n = new("Attribute"); n.attribute_type, n.attribute_name, n.label = "OBJECT", name, name
        if not vec: return S(n.outputs["Fac"])
        k = new("SeparateXYZ"); g.links.new(n.outputs["Vector"], k.inputs[0])
        return [S(o) for o in k.outputs]
    uv, ur, sr = new("UVMap"), new("UVMap"), new("SeparateXYZ"); uv.uv_map, ur.uv_map = "Wind", "WindRoot"
    g.links.new(ur.outputs[0], sr.inputs[0])
    su, sp = new("SeparateXYZ"), new("SeparateXYZ")
    g.links.new(uv.outputs[0], su.inputs[0]); g.links.new(new("NewGeometry").outputs["Position"], sp.inputs[0])
    s, q, (x, y, z) = S(su.outputs[0]), S(su.outputs[1]), (S(o) for o in sp.outputs)
    T = prop("gio_t") * (math.tau / LOOP)                                        # he so nguyen cua T -> lap khop
    force = prop("gio_suc") * (1. - clamp01(x * .5 + 9.) * clamp01((.3 - y) * .77) * S(gi.outputs[1]) * .65)      # co tung soi trong nha nguyen (y < 0): khuat gio, con 35%. Cay co khac da giam san trong _plants
    big, leaf = clamp01(q * -1.), S(gi.outputs[0])
    u, v = x * DIR[0] + y * DIR[1], y * DIR[0] - x * DIR[1]
    A = sin(u * .16 - T * 8. + sin(v * .13 + T * 4.) * 1.3)                    # luong gio lon chay qua san
    B = sin(u * .43 + v * .21 - T * 18.)
    gust = .5 + A * .35 + B * .15
    C = lerp(sin(u * .9 + v * .7 - T * 26.), sin(u * .20 + v * .16 - T * 14.), big)      # co: nhanh, song ngan; cay: cham, ca tan cung nhau
    D = lerp(sin(u * .6 - v * 1.1 + T * 22.), sin(v * .22 - u * .10 + T * 10.), big)
    e = gust * .8 + .3
    along = s * force * (gust * 1.25 - .45 + C * e * .34)
    across = s * force * D * e * .34
    tw = leaf * force * e * clamp01(s * 30.)
    fx, fz = sin(x * 11. + y * 7. + z * 5. + T * 58.) * tw, sin(x * 5. + y * 9. + z * 13. - T * 46.) * tw
    grass, lim = clamp01(q * 200.), S.op("MAXIMUM", q, .004)                     # co, bui: nga theo cung tron, gio to may ngon cung khong cam xuong dat
    a = (along * along + across * across) / (lim * lim * .72)
    a = lerp(1., S.op("DIVIDE", 1., S.op("SQRT", a + 1.)), grass)
    along, across = along * a, across * a
    dx, dy = along * DIR[0] - across * DIR[1] + fx, along * DIR[1] + across * DIR[0]
    dz = fz * .7 - (lim - S.op("SQRT", S.op("MAXIMUM", lim * lim - along * along - across * across, 0.))) * grass
    P, Q = prop("gio_nv", True), prop("gio_vet", True)                          # co re ra quanh doan thang tu nhan vat toi vet phia sau
    ax, ay = Q[0] - P[0], Q[1] - P[1]
    rx, ry = x - S(sr.outputs[0]) - P[0], y - S(sr.outputs[1]) - P[1]          # tinh tu goc khom: tam co khong bi keo ve hai phia
    k = clamp01((rx * ax + ry * ay) / S.op("MAXIMUM", ax * ax + ay * ay, .01))
    ex, ey = rx - ax * k, ry - ay * k
    d = S.op("SQRT", ex * ex + ey * ey + .04)
    f = clamp01((REACH - d) * (1 / (REACH - .22)))
    f = f * f * (3. - f * 2.) * (1. - k * .75) * prop("gio_gat") * clamp01(2.2 - S.op("ABSOLUTE", z - P[2] - .4) * 1.4)
    r = S.op("MINIMUM", S.op("MAXIMUM", q, 0.), .8) * f * .34                                        # met: ngon co bi gat ra; chi re nhe
    w = f * clamp01(q * 3.)
    dx, dy = dx * (1. - w * .4) + ex / d * r, dy * (1. - w * .4) + ey / d * r
    dz = dz - S.op("MAXIMUM", q, 0.) * f * .07
    cb = new("CombineXYZ")
    for i, a in enumerate((dx, dy, dz)): g.links.new(a.s, cb.inputs[i])
    g.links.new(cb.outputs[0], go.inputs[0])
    for i, n in enumerate(g.nodes): n.location = ((i % 24) * 170, -(i // 24) * 160)
    return g


def attach(g):
    """Noi nhom nut vao vat lieu cua moi luoi co lop "Wind"."""
    mats = {m for o in list(bpy.context.scene.objects) + blades.mau() if o.type == "MESH" and o.data.uv_layers.get("Wind") for m in o.data.materials if m}
    done = []
    for m in mats:
        leaf = m.name.startswith(LEAFY)
        if not (leaf or m.name in GRASSY + STEMS + CLOTH + ("Ember",)): continue
        nt = m.node_tree
        for n in [n for n in nt.nodes if n.type == "GROUP" and n.label == "Gio"]: nt.nodes.remove(n)
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        n = nt.nodes.new("ShaderNodeGroup"); n.node_tree, n.label = g, "Gio"
        n.location = (out.location.x - 220, out.location.y - 260)
        n.inputs[0].default_value = .016 if leaf else .03 if m.name in CLOTH else 0
        n.inputs[1].default_value = float(m.name == "GrassBlade")
        nt.links.new(n.outputs[0], out.inputs["Displacement"])
        m.displacement_method, m.max_vertex_displacement = "DISPLACEMENT", 2.5
        done.append(m.name)
    print("WIND vat lieu:", ", ".join(sorted(done)))


def apply():
    """Goi sau cung, khi moi khu da dung xong."""
    import preview
    weights()
    p, t = preview.player()
    controls(p, t)
    attach(group())
