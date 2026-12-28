"""Co tung soi: moi soi la mot la co that (dai hep vuot nhon), khong con la tam anh.
Ba tang nhu dong co ngoai that:
  Tham  soi ngan 6-20 cm, day, che kin dat          Soi  soi vua cao thap lan nhau 18-60 cm, moc thua thanh khom
  Cao   vai soi cao 50-90 cm uon cong, co bong       Bui  bui nho xoe tu mot goc, moc o ke da, mep co
12 mau khom nam trong bo suu tap "GrassKinds" (moi mau 3 muc chi tiet L0, L1, L2; khong nam trong canh). Doi tuong GrassFieldFoliage chi giu
cac diem moc (mau nao, huong, co) va mot Geometry Nodes ve khom len tung diem, nho vay file nhe. Sang Unreal: xuat_glb.py -> co_soi.py (Foliage).
Moi dinh cua soi co mang: UVMap = (so rieng cua soi 0..1, vi tri doc soi 0 goc..1 ngon), Wind = (s, q) nhu wind.py, WindRoot = nua be rong soi (dx, dy)."""
import bpy, math, time
import numpy as np
from mathutils import Vector, Quaternion, noise
from mathutils.bvhtree import BVHTree

VAT, BO = "GrassFieldFoliage", "GrassKinds"
MAU = [("Tham", 3), ("Soi", 4), ("Cao", 2), ("Bui", 3)]
KE = [(k, i) for k, n in MAU for i in range(n)]                                    # so thu tu mau = vi tri trong danh sach nay
DAU = {k: next(i for i, q in enumerate(KE) if q[0] == k) for k, _ in MAU}
GIU = (1.01, .40, .16)                                                             # L1 giu 40% so soi, L2 giu 16%: trung voi co_soi.py (soi tut dan xuong dat truoc khi doi muc)


# ------------------------------------------------------------------ mau khom
def _soi(rr, kind):
    """Danh sach soi: (x, y, huong nga, nghieng goc, do cong, dai, rong, xoay mat, so doan, co bong)."""
    S, U = [], rr.uniform

    def them(n, r, dai, rong, nghieng, cong, doan, toa=0., bong=False, mu=.5):
        for _ in range(n):
            a, d = U(0, 6.283), r * U(0, 1) ** mu
            h = a + rr.normal(0, .5) if U(0, 1) < toa else U(0, 6.283)              # toa: soi nga ra phia ngoai khom
            L = dai[0] + (dai[1] - dai[0]) * U(0, 1) ** 1.35                        # soi ngan nhieu hon soi dai
            c = U(*cong) * (1.7 if U(0, 1) < .10 else 1)                            # vai soi gap han xuong
            S.append((d * math.cos(a), d * math.sin(a), h, U(*nghieng), c, L, U(*rong) * (.75 + .35 * L / dai[1]), rr.normal(0, .75), doan, bong))
    if kind == "Tham":
        them(46, .33, (.07, .21), (.0038, .0062), (.05, .55), (.2, 1.0), 2)
        them(5, .30, (.18, .30), (.0042, .0066), (.05, .35), (.3, 1.0), 2)
    elif kind == "Soi":
        them(24, .27, (.20, .50), (.0050, .0088), (.02, .28), (.15, .95), 3, .35)
        them(4, .20, (.48, .70), (.0066, .0100), (.02, .20), (.35, 1.15), 4, .4)
        them(9, .28, (.12, .24), (.0048, .0072), (.05, .5), (.2, .9), 2)
    elif kind == "Cao":
        them(9, .13, (.52, .90), (.0062, .0098), (.03, .24), (.45, 1.35), 4, .7)
        them(9, .15, (.24, .46), (.0058, .0090), (.05, .35), (.2, .9), 3, .6)
        them(2, .06, (.66, .88), (.0035, .0045), (.02, .14), (.12, .42), 4, .5, True)
    else:
        them(21, .055, (.16, .40), (.0052, .0088), (.10, .72), (.25, 1.05), 3, 1.)
        them(9, .07, (.08, .20), (.0042, .0066), (.3, .95), (.2, .8), 2, 1.)
    return S


def _luoi(ten, S, so, muc):
    """Dung luoi mot muc chi tiet. so[i]: so rieng cua soi; muc 1, 2 chi giu soi co so nho va bot doan."""
    V, F, N, A, B, C = [], [], [], [], [], []
    for (x, y, h, ng, cg, L, w, xoay, doan, bong), r in zip(S, so):
        if r >= GIU[muc]: continue
        k = max(1, doan - muc)
        T = np.linspace(0, 1, 25); th = ng + cg * T ** 1.4                          # goc nga tang dan len ngon
        ds = np.concatenate(([0], (np.sin(th[1:]) + np.sin(th[:-1])) / 2)) * L / 24; dz = np.concatenate(([0], (np.cos(th[1:]) + np.cos(th[:-1])) / 2)) * L / 24
        R, Z = np.cumsum(ds), np.cumsum(dz)
        o = np.array((math.cos(h), math.sin(h))); b = h + 1.5708 + xoay; sd = np.array((math.cos(b), math.sin(b)))
        n0 = len(V)

        def dinh(t, j, rong):
            rr_, zz = np.interp(t, T, R), np.interp(t, T, Z)
            p = np.array((x, y)) + o * rr_ + sd * (j * rong)
            V.append((p[0], p[1], zz - .035)); q = np.array((*(o * (.30 * t + .05) + sd * j * .38), .88)); N.append(q / np.linalg.norm(q))
            A.append((r, t)); B.append((min(.32, .46 * L * t ** 1.6), min(1.2, L * t))); C.append(sd * (j * rong))
        for i in range(k):
            t = (i / k) ** .85; e = w * (.78 + .5 * t - 1.05 * t ** 3)              # gio nhe o goc, rong nhat gan giua, vuot nhon
            dinh(t, -1, e); dinh(t, 1, e)
        dinh(1, 0, 0)
        for i in range(k - 1): F.append((n0 + 2 * i, n0 + 2 * i + 1, n0 + 2 * i + 3)); F.append((n0 + 2 * i, n0 + 2 * i + 3, n0 + 2 * i + 2))
        F.append((n0 + 2 * k - 2, n0 + 2 * k - 1, n0 + 2 * k))
        if bong:                                                                    # bong co: hat nho xep hai ben doan ngon
            for i in range(9 if muc == 0 else 4):
                t = .70 + .30 * i / (9 if muc == 0 else 4); g = h + 2.4 * i; m = len(V); e = .012 * (1.15 - .5 * (t - .7) / .3)
                c = np.array((*(np.array((x, y)) + o * np.interp(t, T, R)), np.interp(t, T, Z) - .035)); u = np.array((math.cos(g), math.sin(g), 0))
                for p in (c, c + u * e + (0, 0, .012), c + u * e * .55 + (0, 0, .034), c + (0, 0, .020)):
                    V.append(tuple(p)); N.append((u[0] * .4, u[1] * .4, .82)); A.append((r, 1.)); B.append((min(.32, .46 * L * t ** 1.6), min(1.2, L * t))); C.append((0, 0))
                F += [(m, m + 1, m + 2), (m, m + 2, m + 3)]
    me = bpy.data.meshes.new(ten); me.from_pydata(V, [], F); me.update()
    vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi)
    for k, a in (("UVMap", A), ("Wind", B), ("WindRoot", C)): me.uv_layers.new(name=k, do_init=False).data.foreach_set("uv", np.array(a, np.float32)[vi].ravel())
    me.uv_layers.active = me.uv_layers["UVMap"]; me.uv_layers["UVMap"].active_render = True
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool)); me.normals_split_custom_set(np.array(N)[vi].tolist())
    return me


def vat_lieu():
    """Mau vang kho: goc toi, ngon sang; moi soi dam nhat khac nhau; soi thap nam duoi bong soi cao nen toi hon. Cung so voi co_soi.py."""
    m = bpy.data.materials.get("GrassBlade") or bpy.data.materials.new("GrassBlade"); m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear(); L = nt.links.new
    N_ = lambda t, **k: (lambda n: ([setattr(n, a, b) for a, b in k.items()], n)[1])(nt.nodes.new("ShaderNode" + t))
    out, p = N_("OutputMaterial"), N_("BsdfPrincipled"); L(p.outputs[0], out.inputs[0])
    uv, se = N_("UVMap", uv_map="UVMap"), N_("SeparateXYZ"); L(uv.outputs[0], se.inputs[0])
    r1 = N_("ValToRGB"); L(se.outputs[1], r1.inputs[0]); e = r1.color_ramp.elements
    e[0].position, e[0].color, e[1].position, e[1].color = 0, (*GOC, 1), 1, (*NGON, 1); q = e.new(.55); q.color = (*THAN, 1)
    r2 = N_("ValToRGB"); L(se.outputs[0], r2.inputs[0]); e = r2.color_ramp; e.interpolation = "CONSTANT"
    for i, (x, c) in enumerate(((0, (.72, .86, .72)), (.05, (1, 1, 1)), (.30, (.84, .84, .84)), (.42, (.74, .88, .74)), (.52, (1.0, 1.0, 1.0)), (.70, (.80, .80, .80)), (.86, (1.0, .82, .62)), (.93, (1.0, 1.0, 1.0)))):
        q = e.elements[i] if i < 2 else e.elements.new(x); q.position, q.color = x, (*c, 1)
    mx = N_("Mix", data_type="RGBA", blend_type="MULTIPLY"); mx.inputs[0].default_value = 1; L(r1.outputs[0], mx.inputs[6]); L(r2.outputs[0], mx.inputs[7])
    M_ = lambda op, *a: (lambda n: ([L(x, n.inputs[i]) if hasattr(x, "links") else setattr(n.inputs[i], "default_value", x) for i, x in enumerate(a)], n.outputs[0])[1])(N_("Math", operation=op))
    wi, sw = N_("UVMap", uv_map="Wind"), N_("SeparateXYZ"); L(wi.outputs[0], sw.inputs[0])
    cao = M_("MULTIPLY_ADD", M_("MINIMUM", M_("MULTIPLY", sw.outputs[1], 1 / .26), 1.), .5, .5)                   # cach dat duoi 26 cm: toi dan
    rieng = M_("MULTIPLY_ADD", M_("FRACT", M_("MULTIPLY", se.outputs[0], 17.3)), .75, .58)                          # moi soi mot do sang .58-1.33
    vs = N_("VectorMath", operation="SCALE"); L(mx.outputs[2], vs.inputs[0]); L(M_("MULTIPLY", cao, rieng), vs.inputs["Scale"]); L(vs.outputs[0], p.inputs["Base Color"])
    geo, sg, vm = N_("NewGeometry"), N_("Math", operation="MULTIPLY_ADD"), N_("VectorMath", operation="SCALE")
    sg.inputs[1].default_value, sg.inputs[2].default_value = -2, 1                 # mat sau: giu phap tuyen huong len
    L(geo.outputs["Backfacing"], sg.inputs[0]); L(geo.outputs["Normal"], vm.inputs[0]); L(sg.outputs[0], vm.inputs["Scale"]); L(vm.outputs[0], p.inputs["Normal"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = .8, .15
    m.use_backface_culling = False
    return m


GOC, THAN, NGON = (.022, .017, .007), (.215, .152, .045), (.50, .365, .125)         # goc toi, ngon sang; mau vang do tu anh co cu


def mau():
    """Tat ca vat mau (de wind.py gan nut dieu khien gio)."""
    return [o for b in bpy.data.collections if b.name.startswith(BO) for o in b.objects]


def khuon():
    for b in [b for b in bpy.data.collections if b.name.startswith(BO)]:
        for o in list(b.objects): bpy.data.objects.remove(o)
        bpy.data.collections.remove(b)
    m, dem = vat_lieu(), []
    B = [bpy.data.collections.new("%s_L%d" % (BO, k)) for k in range(3)]
    for b in B: b.use_fake_user = True
    for i, (k, j) in enumerate(KE):
        rr = np.random.default_rng(1000 + i); S = _soi(rr, k); so = (rr.permutation(len(S)) + .5) / len(S)
        for c in range(3):
            me = _luoi("GrassKind_%02d_%s_L%d" % (i, k, c), S, so, c); me.materials.append(m)
            o = bpy.data.objects.new(me.name, me); B[c].objects.link(o)
            if j == 0: dem.append("%s L%d %d" % (k, c, len(me.polygons)))
    print("BLADES mau: " + ", ".join(dem))
    return B


# ------------------------------------------------------------------ rai co
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))


class _O:
    """Ban do mat do va chieu cao co, lam mem tu cac khom co cu."""
    O, X0, Y0, NX, NY = .2, -80., -12., 520, 660

    def __init__(self, G):
        g = np.array([(q[0], q[1], q[2], q[3]) for q in G], float)
        i, j = ((g[:, 0] - self.X0) / self.O).astype(int), ((g[:, 1] - self.Y0) / self.O).astype(int)
        ok = (i >= 0) & (i < self.NX) & (j >= 0) & (j < self.NY); g, i, j = g[ok], i[ok], j[ok]
        k = np.exp(-.5 * (np.arange(-5, 6) * self.O / .30) ** 2); W = []
        for w in (np.ones(len(g)), g[:, 3], g[:, 2]):
            m = np.zeros((self.NX, self.NY)); np.add.at(m, (i, j), w)
            m = np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 0, m); W.append(np.apply_along_axis(lambda v: np.convolve(v, k, "same"), 1, m))
        self.D = W[0]; w = np.maximum(W[0], 1e-6); self.H, self.Z = W[1] / w, W[2] / w

    def __call__(self, x, y):
        i, j = np.clip(((np.asarray(x) - self.X0) / self.O).astype(int), 0, self.NX - 1), np.clip(((np.asarray(y) - self.Y0) / self.O).astype(int), 0, self.NY - 1)
        return self.D[i, j], self.H[i, j], self.Z[i, j]


def rai(G, bvh, mem, near):
    """G: khom co cu (x, y, z, cao, loai). Tra ve cac diem moc (mau, vi tri, phap tuyen dat, huong, co)."""
    f, up, down, ra = _O(G), Vector((0, 0, 1)), Vector((0, 0, -1)), []
    nz = lambda x, y, k, s: noise.noise(Vector((x * k, y * k, s)))
    K = lambda a, b, u: a + (b - a) * u

    def dat(x, y, z, cung=False):
        """Mat dat tai (x, y): phai la dat hoac tham co, khong phai da. cung: khom o ke da, moc duoc ca tren da."""
        a = bvh.ray_cast(Vector((x, y, z + .55)), down, 1.0)
        if a[0] is None or a[1].z < .55: return None
        if cung: return (a[0], a[1]) if abs(a[0].z - z) < .16 else None
        b = mem.ray_cast(Vector((x, y, z + .55)), down, 1.0)
        return (b[0], b[1]) if b[0] is not None and a[0].z - b[0].z < .012 else None

    def moc(k, x, y, h, co, dung, u, lun=0.):
        n = up.lerp(h[1], dung).normalized()
        ra.append((DAU[k] + int(u[2] * dict(MAU)[k]), x, y, h[0].z - lun, up.rotation_difference(n) @ Quaternion(up, u[3] * 6.283), co))

    def luoi(lop, buoc):
        """Moi o mang bo so ngau nhien rieng (u): sua mot cho trong map thi co o noi khac van moc y nhu cu."""
        rr = np.random.default_rng([77, lop])
        X, Y = np.meshgrid(np.arange(f.X0, f.X0 + f.NX * f.O, buoc), np.arange(f.Y0, f.Y0 + f.NY * f.O, buoc), indexing="ij")
        u = rr.uniform(0, 1, (X.size, 6)); X, Y = X.ravel() + (u[:, 4] - .5) * .84 * buoc, Y.ravel() + (u[:, 5] - .5) * .84 * buoc; D, H, Z = f(X, Y); k = D > .35
        return zip(X[k], Y[k], D[k], H[k], Z[k], u[k])
    for x, y, D, H, Z, u in luoi(1, .36):                                              # tham ngan
        p = Vector((x, y, 0)); loi = near(p, .42); mep = near(p, .85)
        if u[0] > ss(.45, 1.5, D) * (.28 if loi else .7 if mep else 1): continue
        h = dat(x, y, Z)
        if h: moc("Tham", x, y, h, K(.8, 1.2, u[1]) * min(1.12, max(.62, H / .28)) * (.6 if loi else .8 if mep else 1), .95, u)
    for x, y, D, H, Z, u in luoi(2, .37):                                              # soi vua, moc thanh dam: cho day cho thua
        p = Vector((x, y, 0)); mang = nz(x, y, .55, 3) + .5 * nz(x, y, 1.5, 8)
        if near(p, .50) or u[0] > ss(.55, 1.9, D) * min(1, max(.38, .95 + mang * 1.0)): continue
        h = dat(x, y, Z)
        if h: moc("Soi", x, y, h, K(.82, 1.18, u[1]) * min(1.40, max(.55, H / .33)) * (1 + .42 * mang) * (.68 if near(p, .9) else 1), .6, u)
    da = {}
    for x, y, D, H, Z, u in luoi(3, 1.1):                                              # vai khom cao dung le giua dong co
        if D < 2.2 or near(Vector((x, y, 0)), .8) or u[0] > .30 + .5 * nz(x, y, .4, 21): continue
        h = dat(x, y, Z)
        if h: moc("Cao", x, y, h, K(.72, 1.0, u[1]), .5, u, .01); da.setdefault((int(x // .75), int(y // .75)), []).append(("Cao", x, y))
    for x, y, z, H, kind in G:                                                     # khom cao va bui nho moc dung cho khom cu
        p = Vector((x, y, 0)); D = float(f(x, y)[0]); cao = kind == "seed" or H > .56
        u = np.random.default_rng([77, 4, round(x * 50) + 99999, round(y * 50) + 99999]).uniform(0, 1, 5)
        if near(p, .42) and u[0] < .8: continue
        da_ = not dat(x, y, z)                                                     # tren da, san go: khong co lop tham va soi vua, nen khom cu nao cung thanh bui nho
        if cao: k, d = "Cao", .45 if da_ else .75
        elif da_ or D < 1.5 or u[4] < .10: k, d = "Bui", .20 if da_ or D < 1.5 else .7
        else: continue
        if k == "Cao" and near(p, .6): k = "Bui"
        o = (int(x // .75), int(y // .75))
        if any(q[0] == k and (q[1] - x) ** 2 + (q[2] - y) ** 2 < d * d for a in (-1, 0, 1) for b in (-1, 0, 1) for q in da.get((o[0] + a, o[1] + b), ())): continue
        h = dat(x, y, z, True)
        if not h: continue
        da.setdefault(o, []).append((k, x, y))
        moc(k, x, y, h, K(.88, 1.14, u[1]) * (min(1.15, max(.62, H / .75)) if k == "Cao" else min(1.45, max(.45, H / .30))), .45, u, .01)
    return ra


def _nut(o, B):
    """Geometry Nodes: ve mau khom len tung diem moc. Khung 3D dung muc L1 cho nhe; bat o "Day du" thi hien het soi."""
    g = bpy.data.node_groups.get("GrassField")
    if g: bpy.data.node_groups.remove(g)
    g = bpy.data.node_groups.new("GrassField", "GeometryNodeTree"); g.is_modifier = True
    g.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry"); s = g.interface.new_socket("Day du (nang may)", in_out="INPUT", socket_type="NodeSocketBool"); s.default_value = False
    g.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    n = lambda t, **k: (lambda q: ([setattr(q, a, b) for a, b in k.items()], q)[1])(g.nodes.new(t)); L = g.links.new
    vao, ra, inst, sw = n("NodeGroupInput"), n("NodeGroupOutput"), n("GeometryNodeInstanceOnPoints"), n("GeometryNodeSwitch", input_type="GEOMETRY")
    C = []
    for b in B[:2]:
        c = n("GeometryNodeCollectionInfo"); c.inputs["Collection"].default_value = b; c.inputs["Separate Children"].default_value = True; c.inputs["Reset Children"].default_value = True; C.append(c)
    vp, nt, an = n("GeometryNodeIsViewport"), n("FunctionNodeBooleanMath", operation="NOT"), n("FunctionNodeBooleanMath", operation="AND")
    L(vao.outputs[1], nt.inputs[0]); L(vp.outputs[0], an.inputs[0]); L(nt.outputs[0], an.inputs[1])
    L(an.outputs[0], sw.inputs["Switch"]); L(C[0].outputs[0], sw.inputs["False"]); L(C[1].outputs[0], sw.inputs["True"])
    L(vao.outputs[0], inst.inputs["Points"]); L(sw.outputs[0], inst.inputs["Instance"]); inst.inputs["Pick Instance"].default_value = True
    for ten, kieu, o_ in (("mau", "INT", "Instance Index"), ("huong", "FLOAT_VECTOR", "Rotation"), ("co", "FLOAT", "Scale")):
        a = n("GeometryNodeInputNamedAttribute", data_type=kieu); a.inputs["Name"].default_value = ten; L(a.outputs["Attribute"], inst.inputs[o_])
    L(inst.outputs[0], ra.inputs[0])
    for i, q in enumerate(g.nodes): q.location = ((i % 5) * 220, -(i // 5) * 260)
    o.modifiers.new("Co", "NODES").node_group = g


def dung(G, bvh, mem, near):
    """Goi tu natural.grass(): dung mau khom, rai len map."""
    t0, B = time.time(), khuon()
    R = rai(G, bvh, mem, near); n = len(R)
    me = bpy.data.meshes.new(VAT); me.from_pydata([r[1:4] for r in R], [], [])
    for ten, kieu, k, v in (("mau", "INT", "value", [r[0] for r in R]), ("huong", "FLOAT_VECTOR", "vector", [c for r in R for c in r[4].to_euler()]), ("co", "FLOAT", "value", [r[5] for r in R])):
        me.attributes.new(ten, kieu, "POINT").data.foreach_set(k, v)
    o = bpy.data.objects.new(VAT, me); bpy.context.scene.collection.objects.link(o); _nut(o, B)
    dem = np.bincount([r[0] for r in R], minlength=len(KE)); tg = sum(int(c) * len(B[0].objects[i].data.polygons) for i, c in enumerate(dem))
    print("BLADES %d khom: %s | %d soi, %.2f trieu tam giac neu ve het, %.1fs" % (n, ", ".join("%s %d" % (k, dem[DAU[k]:DAU[k] + c].sum()) for k, c in MAU),
          sum(int(c) * len(_soi(np.random.default_rng(1000 + i), KE[i][0])) for i, c in enumerate(dem)), tg / 1e6, time.time() - t0))


def xuat(thu_muc, cua=None):
    """cua: ma crc cua file seal_path.glb di cung. Cho xuat_glb.py: ghi mau khom ra seal_path_co.glb va diem moc ra seal_path_co.json (toa do Unreal: cm, truc y nguoc)."""
    import json, os
    V, O, p = mau(), [], os.path.join(thu_muc, "seal_path_co.glb"); ten = ["%02d_%s" % (i, k) for i, (k, _) in enumerate(KE)]
    for o in bpy.context.view_layer.objects:
        if "GrassField" in o.name: o.hide_viewport = False                         # vat tat bang bieu tuong man hinh thi Blender khong tinh vi tri
    bpy.context.view_layer.update()
    for o in list(bpy.context.view_layer.objects):                                 # ke ca ban sao (Shift+D) va phan ban tach ra (phim P)
        if "GrassField" not in o.name: continue
        if V and o.type == "MESH" and all(o.data.attributes.get(t) for t in ("mau", "huong", "co")): O.append(o)
        else: print("XUAT BO QUA %s: khong phai co tung soi" % o.name)
    if not O:                                                                      # ban da xoa co trong Blender: bao Unreal go co di
        with open(p[:-4] + ".json", "w") as f: json.dump({"cua": cua, "mau": ten, "diem": []}, f)
        print("XUAT khong co co tung soi trong map: Unreal se go co cu, chi giu co ban tu quet"); return
    bpy.ops.object.select_all(action="DESELECT")
    for q in V: bpy.context.scene.collection.objects.link(q); q.select_set(True)
    bpy.ops.export_scene.gltf(filepath=p, export_format="GLB", use_selection=True, export_animations=False, export_materials="NONE", export_texcoords=True, export_normals=True)
    for q in V: bpy.context.scene.collection.objects.unlink(q)
    from mathutils import Euler
    R = []
    for o in O:
        me, M = o.data, o.matrix_world; n = len(me.vertices); lay = lambda t, k, w: (lambda a: (me.attributes[t].data.foreach_get(k, a), a)[1])(np.empty(n * w, np.float32 if t != "mau" else np.int32))
        m, h, c = lay("mau", "value", 1), lay("huong", "vector", 3).reshape(-1, 3), lay("co", "value", 1); q0, k0 = M.to_quaternion(), M.to_scale().z
        for i, v in enumerate(me.vertices):
            a, q = M @ v.co, q0 @ Euler(h[i]).to_quaternion()
            R.append([int(m[i]), *(round(t, 1) for t in (a.x * 100, -a.y * 100, a.z * 100)), *(round(t, 4) for t in (-q.x, q.y, -q.z, q.w)), round(float(c[i]) * k0, 3)])
    with open(p[:-4] + ".json", "w") as f: json.dump({"cua": cua, "mau": ten, "diem": R}, f, separators=(",", ":"))
    print("XUAT co tung soi: %d khom, %d mau, %.1f MB" % (len(R), len(KE), (os.path.getsize(p) + os.path.getsize(p[:-4] + ".json")) / 1e6))
