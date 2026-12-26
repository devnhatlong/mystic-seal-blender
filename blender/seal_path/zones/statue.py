"""Nguoi Canh An: tuong cao 11 m tren be da, vong An vo sau lung. Goc cuc bo: tam mat tren be (SX, SY, PT), nhin ve -Y, ben trai anh = -X."""
from zones.garden import *
from mathutils.bvhtree import BVHTree
import bmesh

PT, KS = 1.2, 1.11                              # cao do mat tren be; ti le ca tuong
AR, IP = np.array, np.interp
RC = (.0, 6.45)                                 # tam vong lon (x, z) de chia dau An


# ================================================================== vat lieu da rieng, nhan mau dinh (bong ke, vet nuoc)
def stone_mat():
    r = np.random.default_rng(981)
    f = np.fft.fftfreq(N) * N
    fx, fy = np.meshgrid(f, f)

    def ns(beta, lo, k=1.0):
        rr = np.hypot(fx, fy * k)
        n = np.fft.ifft2(np.fft.fft2(r.standard_normal((N, N))) * np.where(rr >= lo, np.maximum(rr, 1) ** -beta, 0)).real
        a, b_ = np.percentile(n, (1, 99))
        return np.clip((n - a) / (b_ - a), 0, 1)
    bg, fn, run, pit, vein = ns(1.6, 2), ns(.9, 10), ns(1.2, 3, 9), ns(1.1, 26), ns(1.5, 3)
    hole = np.clip((pit - .80) / .14, 0, 1) * np.clip(bg * 2 - .5, 0, 1)
    crk = np.clip(1 - np.abs(vein - .5) / .010, 0, 1) * np.clip(ns(1.6, 2) * 3 - 1.7, 0, 1)
    col = ramp(bg * .45 + fn * .30 + run * .25, (.128, .160, .176), (.334, .380, .394))
    lich = np.clip((ns(1.3, 7) - .74) / .10, 0, 1)[..., None] * .30                     # dom dia y nhat
    col = (col * (1 - lich) + AR((.36, .385, .35)) * lich) * (1 - .45 * hole - .55 * crk)[..., None]
    m = material("WardenStone", col, bg * .55 + fn * .36 - hole * .30 - crk * .45, 2.5, .84)
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    tx = p.inputs["Base Color"].links[0].from_node
    vc, mx = nt.nodes.new("ShaderNodeVertexColor"), nt.nodes.new("ShaderNodeMix")
    vc.layer_name = "Col"
    mx.data_type, mx.blend_type, mx.inputs[0].default_value = "RGBA", "MULTIPLY", 1
    nt.links.new(tx.outputs[0], mx.inputs[6]); nt.links.new(vc.outputs[0], mx.inputs[7]); nt.links.new(mx.outputs[2], p.inputs["Base Color"])
    return m


WSTONE = add("WSTONE", stone_mat(), 2.4)
OLDIRON = add("OLDIRON", flat("WardenIron", (.030, .032, .034), 0, .74, .30))
SOCKET = add("SOCKET", flat("SealSocketGold", (.55, .31, .09), .16))


# ================================================================== cong cu luoi (numpy)
def spline(P, n):
    """Catmull-Rom qua cac diem P (k, d) -> n mau deu."""
    P = np.asarray(P, float)
    k = len(P) - 1
    t = np.linspace(0, k, n); i = np.minimum(t.astype(int), k - 1); u = (t - i)[:, None]
    a, b_, c, d = P[np.maximum(i - 1, 0)], P[i], P[i + 1], P[np.minimum(i + 2, k)]
    return .5 * (2 * b_ + (c - a) * u + (2 * a - 5 * b_ + 4 * c - d) * u * u + (3 * b_ - a - 3 * c + d) * u ** 3)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def quads(m, n, wrap, o=0, rev=False):
    i, k = np.mgrid[0:m - 1, 0:n if wrap else n - 1]
    k1 = (k + 1) % n
    q = np.stack([i * n + k, i * n + k1, (i + 1) * n + k1, (i + 1) * n + k], -1).reshape(-1, 4) + o
    return (q[:, ::-1] if rev else q).tolist()


def shell(P, th, wrap=False):
    """Tam vai P (m, n, 3) -> vo kin day 2*th."""
    m, n, _ = P.shape
    du = np.roll(P, -1, 1) - np.roll(P, 1, 1) if wrap else np.gradient(P, axis=1)
    nr = unit(np.cross(du, np.gradient(P, axis=0)))
    V, F, o = np.concatenate([(P + nr * th).reshape(-1, 3), (P - nr * th).reshape(-1, 3)]), quads(m, n, wrap) + quads(m, n, wrap, m * n, True), m * n
    e = [(k, (k + 1) % n) for k in range(n if wrap else n - 1)]
    F += [[b_, a, a + o, b_ + o] for a, b_ in e] + [[a + (m - 1) * n, b_ + (m - 1) * n, b_ + (m - 1) * n + o, a + (m - 1) * n + o] for a, b_ in e]
    if not wrap:
        F += [[i * n, (i + 1) * n, (i + 1) * n + o, i * n + o] for i in range(m - 1)] + [[(i + 1) * n - 1 + n, (i + 1) * n - 1, (i + 1) * n - 1 + o, (i + 1) * n - 1 + n + o] for i in range(m - 1)]
    return V, F


def loft(P):
    """Cac vong kin noi nhau, bit hai dau."""
    P = np.asarray(P, float)
    m, n, _ = P.shape
    k = m * n
    return np.concatenate([P.reshape(-1, 3), P[0].mean(0)[None], P[-1].mean(0)[None]]), quads(m, n, True) + [[(j + 1) % n, j, k] for j in range(n)] + [[k - n + j, k - n + (j + 1) % n, k + 1] for j in range(n)]


def frames(C, up=(0, 1, 0)):
    T = unit(np.gradient(C, axis=0)); s, S = np.cross(T[0], up), []
    for t in T:
        s = s - t * (s @ t); s = s / np.linalg.norm(s); S.append(s)
    S = AR(S)
    return T, S, np.cross(T, S)


def pipe(C, r, n=12, up=(0, 1, 0), flatk=1.0):
    """Ong dac theo duong C, r: ban kinh tung diem (hoac (m, n))."""
    C = np.asarray(C, float); r = np.asarray(r, float)
    _, S, W = frames(C, up)
    a = np.arange(n) * math.tau / n
    r = r[:, None] if r.ndim == 1 else r
    return loft(C[:, None] + S[:, None] * (np.cos(a) * r)[..., None] + W[:, None] * (np.sin(a) * r * flatk)[..., None])


def nz(*a):
    return noise.noise(V3((a + (0, 0))[:3]))


def strip(path, nrm, w, folds=3, amp=.06, th=.035, tear=.16, seed=0, n=24, m=44, curl=0, env=(0, .25), bias=0):
    """Dai vai rach theo duong path; nrm: huong mat vai tai tung diem; nep doc, mep va dau rach."""
    k = len(path)
    D = 160
    C, Nn, q = spline(path, D), spline(np.broadcast_to(np.asarray(nrm, float), (k, 3)), D), np.linspace(0, 1, D)
    W = IP(q, np.linspace(0, 1, len(w)), w) if np.ndim(w) else np.full(D, float(w))
    T = unit(np.gradient(C, axis=0)); S = unit(np.cross(T, Nn)); Nn = np.cross(S, T)
    P = np.empty((m, n, 3))
    for j in range(n):
        a = j / (n - 1) * 2 - 1
        end = 1 - tear * max(0, .5 + .5 * bias * a + 1.0 * nz(a * 1.2, seed * 3.1) + .30 * nz(a * 6, seed * 5.7))
        x = np.linspace(0, 1, m) * end
        f = lambda A: np.stack([IP(x, q, A[:, i]) for i in range(3)], 1)
        wx = IP(x, q, W) * AR([1 + .22 * nz(t * 5, seed + (3 if a > 0 else 9)) * abs(a) for t in x])
        fo = AR([math.cos(math.pi * folds * (a + .16 * nz(t * 2.2, seed * 1.3)) + seed + 1.5 * nz(t * 1.6, seed)) for t in x])
        e_ = np.clip((x - env[0]) / max(1e-6, env[1] - env[0]), .25, 1) * (1 - .55 * np.clip(x * 2.5 - 1.5, 0, 1))
        P[:, j] = f(C) + f(S) * (a * wx / 2)[:, None] + f(Nn) * (amp * fo * e_ + curl * wx * a * a)[:, None]
    return shell(P, th)


def relax(P, X, gather, hit, steps, its, acc):
    """Mo phong vai nho (PBD, vong kin theo cot): P cho chieu dai nghi (ngang nhan gather), X vi tri dau, hang dau ghim."""
    P, X, gather = (np.asarray(a, np.float32) for a in (P, X, gather))
    n = P.shape[1]
    roll = lambda A: np.roll(A, -1, 1)
    ln = lambda A: np.maximum(np.linalg.norm(A, axis=-1, keepdims=True), 1e-7)
    lu, lv = ln(roll(P) - P) * gather, ln(P[1:] - P[:-1])
    lb = .74 * (lu + roll(lu))
    far = np.concatenate([np.zeros((1, n, 1)), np.cumsum(lv, 0)]) * 1.01
    pin, X, Xp = P[0].copy(), X.copy(), X.copy()
    e_, o_ = np.arange(0, n, 2), np.arange(1, n, 2)
    ev, od = slice(0, None, 2), slice(1, None, 2)
    m = P.shape[0]
    for _ in range(steps):
        X, Xp = X + (X - Xp) * .93 + acc(X), X
        for _ in range(its):
            for a in (e_, o_):
                b_ = (a + 1) % n
                d = X[:, b_] - X[:, a]; L = ln(d); c = d * (.5 * (L - lu[:, a]) / L)
                X[:, a] += c; X[:, b_] -= c
            for s in (0, 1):
                a, b_ = np.arange(s, m - 1, 2), np.arange(s, m - 1, 2) + 1
                d = X[b_] - X[a]; L = ln(d); c = d * (.5 * (L - lv[a]) / L)
                X[a] += c; X[b_] -= c
            d = np.roll(X, -2, 1) - X; L = ln(d); c = d * (.16 * np.minimum(0, L - lb) / L)      # chong gap nhon
            X += c; X -= np.roll(c, 2, 1)
            d = X[2:] - X[:-2]; L = ln(d); c = d * (.16 * np.minimum(0, L - .95 * (lv[1:] + lv[:-1])) / L)
            X[:-2] += c; X[2:] -= c
            X[0] = pin
            d = X - pin; L = ln(d); X = pin + d * np.minimum(1, far / L)
            X, touch = hit(X)
        k = touch[..., None] * .75
        X = X * (1 - k) + np.concatenate([Xp[..., :2], X[..., 2:]], -1) * k
    return X


def prune(me):
    """Bo vun nho roi ra khi hop khoi."""
    n = len(me.vertices)
    e_ = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", e_); e_ = e_.reshape(-1, 2)
    lab, old = np.arange(n), None
    while old is None or (lab != old).any():
        old = lab.copy()
        lo = np.minimum(lab[e_[:, 0]], lab[e_[:, 1]])
        np.minimum.at(lab, e_[:, 0], lo); np.minimum.at(lab, e_[:, 1], lo)
        lab = lab[lab]
    bad = np.nonzero(np.bincount(lab, minlength=n)[lab] < n * .004)[0]
    if len(bad):
        bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
        bmesh.ops.delete(bm, geom=[bm.verts[i] for i in bad], context="VERTS")
        bm.to_mesh(me); bm.free()
    return me


def fuse(parts, vox, it, tris, rough=.012):
    """Hop cac khoi kin thanh mot mat lien (voxel), lam muot, chip nhe, giam luoi -> (v, f, phap tuyen min)."""
    V, F, o = [], [], 0
    for v, f in parts:
        V.append(v); F += [[i + o for i in q] for q in f]; o += len(v)
    me = bpy.data.meshes.new("tmp"); me.from_pydata(np.concatenate(V).tolist(), [], F)
    ob = bpy.data.objects.new("tmp", me); scene.collection.objects.link(ob)

    def ev(setup):
        ob.modifiers.clear(); setup()
        dg = bpy.context.evaluated_depsgraph_get(); dg.update()
        r = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        ob.modifiers.clear()
        return r

    def s1():
        a = ob.modifiers.new("r", "REMESH"); a.mode, a.voxel_size = "VOXEL", vox
        a = ob.modifiers.new("s", "SMOOTH"); a.factor, a.iterations = .5, it

    def arrays(me_):
        v, nr = np.empty(len(me_.vertices) * 3, np.float32), np.empty(len(me_.vertices) * 3, np.float32)
        me_.vertices.foreach_get("co", v); me_.vertices.foreach_get("normal", nr)
        return v.reshape(-1, 3), nr.reshape(-1, 3)
    hi = prune(ev(s1))
    v, nr = arrays(hi)
    if rough:
        d = AR([nz(x * 1.9, y * 1.9, z * 1.9) + .5 * nz(x * 5.1, y * 5.1, z * 5.1) for x, y, z in v.tolist()]) * rough
        hi.vertices.foreach_set("co", (v + nr * d[:, None]).astype(np.float32).ravel()); hi.update()
        v, nr = arrays(hi)
    ob.data = hi
    nt = sum(len(p.vertices) - 2 for p in hi.polygons)

    def s2():
        a = ob.modifiers.new("d", "DECIMATE"); a.ratio = min(1, tris / nt)
        ob.modifiers.new("t", "TRIANGULATE")
    lo = ev(s2)
    pol = [tuple(p.vertices) for p in hi.polygons]
    bv = BVHTree.FromPolygons(v.tolist(), pol)
    lv, ln_ = arrays(lo)
    N2 = []
    for p, n0 in zip(lv.tolist(), ln_):
        _, _, i, _ = bv.find_nearest(p)
        a = nr[list(pol[i])].mean(0)
        N2.append(a if a @ n0 > .2 else n0)
    r = lv, [tuple(p.vertices) for p in lo.polygons], unit(AR(N2))
    bpy.data.objects.remove(ob)
    for x in (me, hi, lo): bpy.data.meshes.remove(x)
    print("   fuse %d -> %d tris" % (nt, len(r[1])))
    return r


def in_hood(p):
    """Diem nam trong long mu (toa do da nhan KS)."""
    x, y, z = p[0] / KS / HK, (p[1] / KS + .10) / HK, (p[2] / KS - HCZ) / HK
    return y > -.56 and (x / .48) ** 2 + (y / (.81 if y < 0 else .38)) ** 2 + ((z + .44) / 1.22) ** 2 < 1


class Pile:
    """Gom luoi: giu phap tuyen tung goc mat, to mau dinh = bong ke + vet nuoc + bui am o chan."""

    def __init__(self):
        self.v, self.f, self.m, self.uv, self.n = [], [], [], [], []

    def solid(self, v, f, nr, mat, T=2.4):
        o, u0 = len(self.v), len(self.uv)
        for q in f:
            p = [v[i] for i in q]
            c = np.abs(np.cross(p[1] - p[0], p[2] - p[0]))
            ax = 2 if c[2] > 1.25 * max(c[0], c[1]) else 1 if c[1] >= c[0] else 0
            for i in q:
                x, y, z = v[i]
                self.uv.append(((y, z), (x, z), (x, y))[ax])
                self.n.append(tuple(nr[i]))
        self.uv[u0:] = [(a / T, b_ / T) for a, b_ in self.uv[u0:]]
        self.v += [tuple(p) for p in v.tolist()]
        self.f += [tuple(i + o for i in q) for q in f]
        self.m += [mat] * len(f)

    def builder(self, g, ang=38):
        """Nhan luoi tu G; canh gap hon ang do thi giu sac."""
        me = g.finish("tmp", None, True)
        me.set_sharp_from_angle(angle=math.radians(ang))
        me.update()
        c = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get("vector", c)
        o = len(self.v)
        self.v += g.v; self.f += [tuple(i + o for i in q) for q in g.f]; self.m += g.m; self.uv += list(zip(g.uv[::2], g.uv[1::2])); self.n += [tuple(x) for x in c.reshape(-1, 3).tolist()]
        bpy.data.meshes.remove(me)

    def finish(self, name, bvh, loc, dust=0.0, z0=0.0, hollow=False, tone=1.0):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", [c for u in self.uv for c in u])
        nv = np.zeros((len(self.v), 3)); np.add.at(nv, [i for q in self.f for i in q], AR(self.n)); nv = unit(nv)
        # huong tia deu tren ban cau
        k = 22
        ga = [(math.sqrt(1 - z * z), i * 2.39996, z) for i, z in ((i, math.sqrt((i + .5) / k)) for i in range(k))]
        dirs = [V3((s * math.cos(a), s * math.sin(a), z)) for s, a, z in ga]
        C, dark = np.ones((len(self.v), 4), np.float32), set()
        for i, (p, n) in enumerate(zip(self.v, nv.tolist())):
            n = V3(n); q = n.to_track_quat("Z", "X"); o = V3(p) + n * .02; s = cav = 0
            for d in dirs:
                h = bvh.ray_cast(o, q @ d, 2.4)[3]
                s += 1 if h is None else min(1, h / 2.4) ** .8
                cav += 1 if h is None else min(1, h / .55)
            ao, cav = s / k, cav / k
            run = .5 + nz(p[0] * 2.3, p[1] * 2.3, p[2] * .22) + .5 * nz(p[0] * 6, p[1] * 6, p[2] * .5)
            wear = .5 + 1.2 * nz(p[0] * .7 + 5, p[1] * .7, p[2] * .5)
            v = tone * (.05 + .95 * ao ** 1.5) * (.25 + .75 * cav ** 1.3) * (.62 + .30 * min(1, max(0, run)) + .16 * min(1, max(0, wear)))
            if hollow and in_hood(p): v *= .10; dark.add(i)         # long mu toi den
            v *= (1 + .34 * max(0, n.z)) * (1 + 1.5 * hollow * ss(2.2, .5, p[2]) * max(0, .55 * n.z - .35 * n.y))           # mat ngua: mua rua sang hon; gau vay phia truoc nhat mau
            if hollow: v *= 1 - .30 * ss(8.0, 5.5, p[2]) * ss(1.0, 2.6, p[2])         # than duoi khuat sang duoi vong lon
            w = dust * (1 - ss(z0, z0 + 1.5, p[2])) * (.4 + .6 * max(0, n.z)) * min(1, max(0, .7 + nz(p[0] * 1.3, p[1] * 1.3, 3)))
            C[i, :3] = min(1, v * (1 + .05 * w)), min(1, v * (1 - .03 * w)), min(1, v * (1 - .22 * w))
        if dark: self.m = [VOID if m == WSTONE and all(i in dark for i in f) else m for m, f in zip(self.m, self.f)]
        used = sorted(set(self.m)); lut = {a: i for i, a in enumerate(used)}
        for i in used: me.materials.append(M[i])
        me.polygons.foreach_set("material_index", [lut[i] for i in self.m])
        me.color_attributes.new("Col", "FLOAT_COLOR", "POINT").data.foreach_set("color", C.ravel())
        me.polygons.foreach_set("use_smooth", [True] * len(self.f))
        me.normals_split_custom_set(self.n)
        me.update()
        return place(name, me, "Garden", loc)


def thin(v, f, tris):
    """Giam luoi min da cham, lay lai phap tuyen cua ban min -> (v, f, phap tuyen)."""
    me = bpy.data.meshes.new("tmp"); me.from_pydata(np.asarray(v, float).tolist(), [], f); me.update()
    ob = bpy.data.objects.new("tmp", me); scene.collection.objects.link(ob)
    a = ob.modifiers.new("d", "DECIMATE"); a.ratio = min(1, tris / sum(len(q) - 2 for q in f))
    ob.modifiers.new("t", "TRIANGULATE")
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    lo = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    fn = AR([p.normal[:] for p in me.polygons])
    bv = BVHTree.FromPolygons(np.asarray(v, float).tolist(), f)
    vn = AR([x.normal[:] for x in me.vertices])
    r, ln_ = AR([x.co[:] for x in lo.vertices]), AR([x.normal[:] for x in lo.vertices])
    N2 = []
    for p, n0 in zip(r.tolist(), ln_):
        i = bv.find_nearest(p)[2]
        a = unit(vn[list(f[i])].mean(0) + fn[i])
        N2.append(a if a @ n0 > .3 else n0)
    F = [tuple(p.vertices) for p in lo.polygons]
    bpy.data.objects.remove(ob); bpy.data.meshes.remove(me); bpy.data.meshes.remove(lo)
    return r, F, unit(AR(N2))


# ================================================================== than nguoi
#            z    rx   ry   cx    cy
BODY = AR([(0, .38, .33, .12, .0), (1.6, .39, .34, .13, -.02), (3.3, .47, .40, .12, -.06), (4.6, .59, .47, .09, -.02), (5.5, .66, .50, .08, .02), (6.1, .60, .46, .05, .02), (6.7, .49, .38, .0, -.02),
           (7.4, .55, .41, -.04, -.05), (8.2, .64, .45, -.05, -.05), (8.9, .66, .42, -.03, -.02), (9.3, .52, .34, -.01, 0), (9.6, .33, .28, 0, 0), (10.1, .24, .24, 0, -.04)])
LEGS = [((.22, -.10, 5.4), (.36, -.42, 3.45), .36, .27), ((.36, -.42, 3.45), (.42, -.16, .1), .27, .20),         # goi phai hoi dua ra truoc
        ((-.10, .15, 4.2), (-.50, .25, 2.2), .38, .38), ((-.50, .25, 2.2), (-1.00, .30, .2), .38, .38),            # vai don sang trai
        ((.50, -.25, 1.4), (1.10, -.42, .42), .14, .12), ((1.10, -.42, .42), (2.6, -.80, .05), .13, .08), ((.05, -.40, 1.6), (-.25, -1.65, .02), .22, .10),
        ((-.50, -.20, 1.4), (-1.75, -1.0, .02), .22, .07), ((-.5, .5, 1.3), (-1.3, 1.45, .02), .2, .07)]    # song nep toa quanh chan
STEP = .20 / KS                                 # bac phu tren mat be, tuong dung tren bac nay
EX, EY = 3.80 / KS, 3.15 / KS                   # mep go tren cua be
FX, FY = 3.25 / KS, 2.62 / KS                   # mep bac phu


def body_at(z):
    return [IP(z, BODY[:, 0], BODY[:, i]) for i in range(1, 5)]


def collide(X, t=.05):
    X = X.copy()
    x, y, z = X[..., 0], X[..., 1], X[..., 2]
    rx, ry, cx, cy = body_at(z)
    dx, dy = (x - cx) / (rx + t), (y - cy) / (ry + t)
    r = np.sqrt(dx * dx + dy * dy)
    k = np.where((r < 1) & (z > 0), 1 / np.maximum(r, 1e-3), 1)
    X[..., 0], X[..., 1] = cx + (x - cx) * k, cy + (y - cy) * k
    for a, b_, r0, r1 in LEGS:
        a, b_ = AR(a), AR(b_); d = b_ - a
        u = np.clip(((X - a) @ d) / (d @ d), 0, 1)[..., None]
        w = X - (a + d * u); L = np.maximum(np.linalg.norm(w, axis=-1, keepdims=True), 1e-6)
        X += w * np.maximum(0, (r0 + (r1 - r0) * u + t) / L - 1)
    touch = k > 1
    for top, ex, ey in ((0, FX, FY), (-STEP, EX, EY)):
        x, y, z = X[..., 0].copy(), X[..., 1].copy(), X[..., 2].copy()
        pen = np.stack([top + t - z, ex + t - np.abs(x), ey + t - np.abs(y)], -1)
        ins = (pen > 0).all(-1)
        w = pen.argmin(-1)
        X[..., 2] = np.where(ins & (w == 0), top + t, z)
        X[..., 0] = np.where(ins & (w == 1), np.sign(x) * (ex + t), x)
        X[..., 1] = np.where(ins & (w == 2), np.sign(y) * (ey + t), y)
        touch = touch | ins
    return X, touch


#      goc (0 = phai, -90 = truoc)      ban kinh vat trai tren be     ban kinh cho loe o cao .5
REACH = [(-180, 3.0, 1.30), (-150, 2.8, 1.25), (-125, 2.55, 1.05), (-100, 2.25, .90), (-78, 2.05, .85), (-55, 2.25, .90), (-28, 3.0, 1.05), (0, 2.8, .95), (35, 1.70, .80), (90, 1.65, .85), (140, 2.0, 1.1), (180, 3.0, 1.30)]


def skirt():
    """Vay dai: om sat than den qua goi, chi xoe ra khi cham be; hinh cuoi do relax() quyet dinh."""
    Z0 = 6.70
    RT = AR(REACH)

    def start(m, n):
        P = np.empty((m, n, 3))
        for j in range(n):
            th = -math.pi / 2 + j * math.tau / n
            c, s = math.cos(th), math.sin(th)
            dg = (math.degrees(th) + 180) % 360 - 180
            E, R = IP(dg, RT[:, 0], RT[:, 1]), IP(dg, RT[:, 0], RT[:, 2])
            E *= 1 + .16 * nz(th * 1.9, 4) + .14 * nz(th * 5, 8)
            pts = []
            for z in np.linspace(Z0, .06, 70):
                rx, ry, cx, cy = body_at(z)
                q = ss(1.7, 0, z) ** 2.2 * 1.15
                lean = -.55 * ss(4.4, 1.6, z) * max(0, -c) ** 1.2                    # ve trai: than vay nga theo gio
                pts.append((cx + (rx + .06) * c * (1 + .04 * ss(6.2, 3, z)) + c * R * q + lean, cy + (ry + .06) * s * (1 + .04 * ss(6.2, 3, z)) + s * R * q, z))
            x, y, _ = pts[-1]
            r0 = math.hypot(x, y)
            for r in np.linspace(r0, max(E, r0 + .15), 24)[1:]:
                pts.append((x + c * (r - r0), y + s * (r - r0), .06))
            pts = AR(pts)
            sl = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
            v = np.linspace(0, 1, m) * sl[-1]
            w = j / n * 17 + .50 * nz(th * 1.3, 1) + .32 * nz(th * 3.1, 2)
            dr = AR([(.065 + .12 * ss(2.5, 6.5, a)) * (.75 + .6 * nz(th * 2.2, 5)) * math.cos(math.tau * (w + .35 * nz(a * .35, th * 1.5))) for a in v])
            P[:, j] = np.stack([IP(v, sl, pts[:, i]) for i in range(3)], 1) + np.stack([dr * c, dr * s, np.where(v > 6.6, np.abs(dr) * .8, 0)], 1)
        return P
    X = None
    for (m, n), st, it in (((28, 84), 60, 10), ((56, 168), 40, 7), ((94, 240), 0, 0)):
        P = start(m, n)
        g = np.full((m, 1, 1), 1.55)
        if X is not None:                       # nang do phan giai tu lan truoc
            a, b_ = X.shape[:2]
            i, j = np.linspace(0, a - 1, m), np.arange(n) * b_ / n
            i0, j0 = np.minimum(i.astype(int), a - 2), j.astype(int)
            fi, fj = (i - i0)[:, None, None], (j - j0)[None, :, None]
            J1 = (j0 + 1) % b_
            Y = (X[i0][:, j0] * (1 - fj) + X[i0][:, J1] * fj) * (1 - fi) + (X[i0 + 1][:, j0] * (1 - fj) + X[i0 + 1][:, J1] * fj) * fi
        else: Y = P
        dt2 = .0022 * (28 / m) ** .5

        def acc(X, dt2=dt2):
            z = X[..., 2]
            w = np.clip(1 - np.abs(z - 1.8) / 2.0, 0, 1) * np.clip(.1 - X[..., 0], 0, 1)
            return np.stack([-2.2 * w, 0 * w, np.full_like(w, -9.8)], -1) * dt2
        X = relax(P, Y, g, collide, st, it, acc)
    return X


def skirt_solid(X):
    """Khoi dac: mat ngoai la vai, gau khep vao long be (khong ton mat an ben trong)."""
    nr = unit(np.cross(np.roll(X, -1, 1) - np.roll(X, 1, 1), np.gradient(X, axis=0)))
    if (nr[5] * X[5]).sum() < 0: nr = -nr
    m, n, _ = X.shape                             # them nep nho chay theo soi vai
    X = X + nr * AR([[.045 + .10 * ss(0, 14, i) * (pleat(j / n * 30 + .8 * nz(j * .09, i * .018), .8) - .55) * max(0, min(1, .7 + 1.3 * nz(j * .05, i * .022, 6))) for j in range(n)] for i in range(m)])[..., None]
    lo = X[-1] * (.97, .97, 1); lo[:, 2] -= .07
    v, f = loft(np.concatenate([X, lo[None]]))
    v[-1] = (0, 0, -.35); v[-2] = (0, 0, 6.95)
    return v, f


HK, HCZ = .76, 9.88                              # mu: ti le, cao do tam


def cowl():
    """Mu trum rong: vo day tu gay len dinh ra vanh roi lon vao trong thanh hoc toi."""
    #      y     z tam  rong  dinh  day
    st = [(.52, 9.78, .10, .14, .12), (.47, 9.80, .32, .50, .50), (.32, 9.82, .47, .78, .66), (.08, 9.84, .555, .98, .80), (-.18, 9.86, .565, 1.06, .84), (-.42, 9.88, .55, 1.00, .84), (-.60, 9.89, .525, .90, .82),
          (-.70, 9.89, .50, .82, .80), (-.72, 9.89, .455, .75, .74), (-.66, 9.89, .42, .69, .70), (-.42, 9.88, .40, .66, .66), (-.10, 9.86, .37, .60, .6), (.14, 9.84, .28, .42, .42), (.20, 9.84, .10, .15, .15)]
    st = spline(st, 34)
    n, P = 44, []
    Q = Matrix.Translation((0, 0, 9.4)) @ Matrix.Rotation(math.radians(11), 4, "X") @ Matrix.Rotation(math.radians(4), 4, "Y") @ Matrix.Translation((0, 0, -9.4))
    for i, (y, zc, w, tp, bt) in enumerate(st):
        ring = []
        for k in range(n):
            a = k * math.tau / n
            s, c = math.sin(a), math.cos(a)
            x = w * math.copysign(abs(s) ** .92, s)
            z = c * (tp if c > 0 else bt) + .10 * tp * math.exp(-(s / .30) ** 2) * (c > 0)
            out = 1 if i < 21 else .4
            f = 1 + out * .035 * ss(.45, .1, y) * math.cos(5.2 * a + 2.5 * y + 1.0 * math.sin(2 * a))       # nep keo tu tran ra gay
            p = Q @ V3((x * f, y + (.05 * abs(s) - .06 * max(0, -c)) * ss(0, -.6, y), zc + z * f))
            ring.append((p.x * HK, (p.y + .1) * HK - .10, (p.z - 9.86) * HK + HCZ))
        P.append(ring)
    return loft(P)


def ring_tube(z, rx, ry, r, sag, yc, seed, n=60):
    a = np.linspace(0, math.tau, n, endpoint=False)
    fr = np.maximum(0, -np.sin(a))
    C = np.stack([rx * np.cos(a), ry * np.sin(a) + yc - .10 * fr, z - sag * fr ** 2 + .05 * np.sin(2 * a + seed)], 1)
    k = 14
    P = []
    for i in range(n):
        d = C[(i + 1) % n] - C[i - 1]; d /= np.linalg.norm(d)
        s = np.cross(d, (0, 0, 1)); s /= np.linalg.norm(s); w = np.cross(s, d)
        rr = r * (1 + .22 * nz(math.cos(a[i]) * 1.4 + seed, math.sin(a[i]) * 1.4))
        P.append([C[i] + (s * math.cos(b_) * .8 + w * math.sin(b_) * 1.15) * rr * (1 + .16 * math.cos(3 * b_ + 2.2 * a[i] + seed)) for b_ in (j * math.tau / k for j in range(k))])
    P = AR(P)
    return P.reshape(-1, 3), [[(i * k + (j + 1) % k), i * k + j, ((i + 1) % n) * k + j, ((i + 1) % n) * k + (j + 1) % k] for i in range(n) for j in range(k)]


def arm_path(s):
    """Tay dang gan ngang, cang tay hoi nang, co tay uon nhe ra ngoai."""
    return AR([(s * .26, .02, 9.22), (s * .72, .0, 9.34), (s * 1.45, -.06, 9.28), (s * 2.20, -.14, 9.40), (s * 2.92, -.20, 9.78), (s * 3.50, -.24, 10.16)])


def torso():
    """Than tren: ao bo eo, nep xien tu vai don ve day lung."""
    n, P = 110, []
    for z in np.linspace(6.2, 9.75, 60):
        rx, ry, cx, cy = body_at(z)
        A = .115 * ss(9.6, 8.7, z) + .02
        ring = []
        for k in range(n):
            a = k * math.tau / n
            s, c = math.sin(a), math.cos(a)
            w = 2.6 * c * (1 + .25 * (z - 6.7)) + .30 * (z - 6.7) * (1 if c > 0 else -1) + .5 * nz(c * 1.5, s * 1.5, z * .5)
            f = A * (pleat(w * 1.7, .8) - .5)
            ring.append(((rx + f) * c + cx, (ry + f) * s + cy, z))
        P.append(ring)
    return loft(P)


def sleeve(s):
    """Tay ao thon: om canh tay, mieng ao rach ru ngan duoi cang tay, trong rong."""
    C = spline(arm_path(s)[:5], 90)[:80]
    m, n = len(C), 60
    T, S, W = frames(C, (0, 1, 0))
    if S[0][2] < 0: S, W = -S, -W

    def ringat(i, k, lift=0):
        o = []
        for j in range(n):
            a = j * math.tau / n
            h = .5 - .5 * math.cos(a)                                             # 0 dinh, 1 day
            x = i - (4 + 10 * (1 - h) + 9 * nz(a * 1.1, s * 4) + 9 * nz(a * 3.3, s * 7)) * ss(.5, 1, i / (m - 1))        # mieng ao xien, rach
            x = max(0, min(m - 1, x)); i0 = min(m - 2, int(x)); u = x - i0
            c, S_, W_, T_ = (A[i0] * (1 - u) + A[i0 + 1] * u for A in (C, S, W, T))
            q = x / (m - 1)
            r = .232 - .095 * q + .02 * q * q
            hg = .10 * math.sin(math.pi * q) + (.36 if s < 0 else .28) * ss(.42, 1, q) ** 1.4
            fo = pleat(2.7 * h ** .8 - 2.5 * q + .5 * nz(q * 2.5, h * 2, s) + (.4 if a > math.pi else 0), .85) - .5
            v = S_ * math.cos(a) + W_ * math.sin(a) * (1 - .45 * h * min(1, hg * 1.6))
            r *= 1 - .30 * (1 - h) * ss(.55, 1, q)
            p = c + v * (r * k + (.045 + .045 * q) * fo * (.35 + .65 * h) * min(1, k * k)) + AR((-s * .10, .03, -1)) * hg * h ** 1.4 * (1 - .10 * (1 - k)) + AR((0, 0, lift))
            o.append(p)
        return o
    P = [ringat(i, 1) for i in range(0, m, 2)] + [ringat(m - 1, 1), ringat(m - 1, .88, .015), ringat(m - 1, .70, .03), ringat(m - 7, .62, .04), ringat(m - 18, .45, .04)]
    return loft(P)


def hand(s):
    """Cang tay quan bang va ban tay thon, long ban tay huong ra truoc, ngon buong long."""
    A = arm_path(s)
    C = spline(A, 150)[66:]
    n = len(C)
    q = np.linspace(0, 1, n)
    r = .160 - .072 * q ** .9 + .005 * np.cos(np.linspace(0, 1, n) * 58)
    parts = [pipe(C, r, 18)]
    w0 = AR(A[-1]); d = unit(A[-1] - A[-2]); d = unit(d + AR((s * .55, -.05, -.10)))
    nrm = AR((s * .10, -.86, -.50)); nrm = unit(nrm - d * (nrm @ d))          # phap tuyen long ban tay
    up = np.cross(d, nrm) * (1 if np.cross(d, nrm)[2] > 0 else -1)
    PL = .47
    pm = spline([(-.16, .088, .080, 0), (.0, .094, .070, 0), (.14, .130, .076, .008), (.30, .172, .074, .012), (.42, .182, .066, .004), (PL + .03, .172, .050, -.008)], 18)
    P = []
    for u, a, b_, o in pm:
        P.append([w0 + d * u + up * (a * math.cos(f) + o) + nrm * b_ * math.sin(f) * (1 - .25 * max(0, math.sin(f)) * ss(.05, .3, u)) for f in (k * math.tau / 22 for k in range(22))])
    parts.append(loft(P))
    #        lech  dai  xoe   cong tung dot
    for o, L, fan, cu, r0 in ((.132, .52, .16, (-.10, .10, .12), .046), (.045, .60, .04, (.0, .18, .18), .048), (-.045, .56, -.07, (.12, .28, .24), .046), (-.128, .45, -.20, (.22, .40, .32), .040)):
        p, a = w0 + d * (PL - .07 - abs(o) * .30) + up * o, 0
        pts, rs = [p, p + d * .07], [r0 * 1.12, r0 * 1.10]
        dd = unit(d + up * fan)
        p = pts[-1]
        for i, (seg, c) in enumerate(zip((.46, .31, .23), cu)):
            a += c
            dr = dd * math.cos(a) + nrm * math.sin(a)
            pts += [p + dr * L * seg * .5, p + dr * L * seg]
            rs += [r0 * (.90, .76, .62)[i], r0 * (.98, .82, .40)[i]]
            p = pts[-1]
        parts.append(pipe(spline(pts, 26), IP(np.linspace(0, 1, 26), np.linspace(0, 1, len(rs)), rs), 12))
    t0 = w0 + d * .06 + up * .06 + nrm * .02
    d1, d2, d3 = unit(d * .75 + up * .66 + nrm * .22), unit(d * .88 + up * .46 + nrm * .20), unit(d * .95 + up * .26 + nrm * .22)
    pts = [t0, t0 + d1 * .15, t0 + d1 * .15 + d2 * .16, t0 + d1 * .15 + d2 * .16 + d3 * .15]
    parts.append(pipe(spline(pts, 22), IP(np.linspace(0, 1, 22), (0, .3, .5, .66, .85, 1), (.068, .062, .050, .052, .042, .024)), 12))
    return parts, w0, d


# ================================================================== vong An: loi da cham, khan liem quan xoan quanh
#            x      z     y    ban rong mat, di tu hong trai, vong len vai, xuong hong phai
LOOP = AR([(-.10, 4.05, .55, .36), (-1.25, 4.35, .66, .47), (-2.20, 5.18, .78, .62), (-2.60, 6.35, .84, .74), (-2.40, 7.62, .84, .78), (-1.62, 8.58, .80, .68), (-.50, 8.92, .78, .54),
           (.50, 8.92, .78, .54), (1.60, 8.62, .80, .70), (2.42, 7.74, .84, .80), (2.70, 6.52, .84, .74), (2.44, 5.40, .78, .55), (1.62, 4.62, .68, .42), (.55, 4.10, .55, .34)])
HC, HR, HY, HA = (.0, 9.42), 1.78, .64, .50       # vong sau dau: tam (x, z), ban kinh tim, y, nua ban rong


def loop_at(u):
    """u 0..1 doc vong lon -> tam, huong ra ngoai, nua rong, nua day."""
    D = 400
    A = spline(LOOP, D); q = np.linspace(0, 1, D)
    f = lambda B_: np.stack([IP(u, q, B_[:, i]) for i in range(B_.shape[1])], 1)
    T = np.gradient(A[:, :2], axis=0); T = unit(T)
    S = np.stack([-T[:, 1], 0 * T[:, 0], T[:, 0]], 1)
    c = f(A)
    return np.stack([c[:, 0], c[:, 2], c[:, 1]], 1), unit(f(S)), c[:, 3], c[:, 3] * .30 + .20


def halo_at(u):
    """u = goc (do) quanh vong sau dau."""
    a = np.radians(u)
    S = np.stack([np.cos(a), 0 * a, np.sin(a)], 1)
    return AR((HC[0], HY, HC[1])) + S * HR, S, np.full(len(a), HA), np.full(len(a), .30)


def band(at_, u, n, disp, p=2.4):
    """Luoi (m, n, 3) quanh truc cong: goc 0 = mep ngoai, -90 = mat truoc; disp(i, k, u, c, s, rong, tam) -> do nho."""
    C, S, A, B_ = at_(np.asarray(u, float))
    P = np.empty((len(C), n, 3))
    for i in range(len(C)):
        for k in range(n):
            f = k * math.tau / n
            c, s = math.cos(f), math.sin(f)
            w = (abs(c) ** p + abs(s) ** p) ** (-1 / p)
            c, s = c * w, s * w
            d = disp(i, k, u[i], c, s, A[i], C[i])
            P[i, k] = C[i] + S[i] * c * (A[i] + d[0]) + AR((0, 1, 0)) * s * (B_[i] + d[1])
    return P


def carve(u0, u1, at_, cen, seed, m, big_=True):
    """Doan da cham: hai go vien, ranh, long chia 16 tia, dau An tam canh; mep me, hai dau gay."""
    us = np.linspace(u0, u1, m)
    du = abs(u1 - u0) / m

    def disp(i, k, u, c, s, a, C):
        x, z = C[0] + (c * a) * (C[0] - cen[0]) / math.hypot(C[0] - cen[0], C[2] - cen[1]), C[2] + (c * a) * (C[2] - cen[1]) / math.hypot(C[0] - cen[0], C[2] - cen[1])
        n1 = nz(x * 1.7 + seed, z * 1.7, s * 2) + .5 * nz(x * 5, z * 5, s * 5 + seed)
        chip = max(0, nz(x * 1.5 + seed, z * 1.5, s * 1.5 + 7) - .16) * min(1, abs(c)) ** 4 * min(1, abs(s) + .25)
        d = .010 * n1 - .30 * chip
        v = abs(c)
        g = -.055 * (ss(.045, .02, abs(v - .74)) + ss(.045, .02, abs(v - .54)))
        if v < .52:
            g -= .055
            th = math.degrees(math.atan2(z - cen[1], x - cen[0]))
            q = (th + 11.25) % 22.5 - 11.25
            r = math.hypot(x - cen[0], z - cen[1])
            if round((th - q) / 22.5) % 2 == 0 and big_:                                   # dau An: vong tron va tam canh
                e_ = math.hypot(math.radians(q) * r, c * a); ph = math.atan2(c * a, math.radians(q) * r)
                g += .060 * ss(.045, .025, abs(e_ - .27 * a / .7)) + .060 * ss(.05, .0, e_ / (a / .7) - .19 * (.35 + .65 * abs(math.cos(2 * ph)) ** .6))
            else: g += .055 * ss(.055, .03, math.radians(abs(q)) * r)
        return (-abs(chip) * .45 + .012 * n1, (d + (g if abs(s) > .55 else 0)) * 1.0)
    P = band(at_, us, 104, disp, 5)
    for i, o in ((0, 1), (1, .45), (m - 1, 1), (m - 2, .45)):                               # mat gay lom chom
        sg = 1 if i < 3 else -1
        T = unit(P[min(m - 1, i + 1)].mean(0) - P[max(0, i - 1)].mean(0))
        P[i] += T * AR([sg * o * .26 * nz(k * .13, seed + i // 3 * 9, 1) + sg * o * .07 * nz(k * .9, seed) for k in range(104)])[:, None]
    c0, c1 = P[0].mean(0), P[-1].mean(0)
    return np.concatenate([(P[0] * .6 + c0 * .4)[None], P, (P[-1] * .6 + c1 * .4)[None]])


def shroud(u0, u1, m, seed, pit, amp=.15, ends=(1, 1), st=3):
    """Khan liem quan cheo quanh vong: st dai vai xoan song song, mep dai nay de len dai kia, nep chay doc dai; mep ngoai vi vay luon song."""
    us = np.linspace(u0, u1, m)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(loop_at(us)[0], axis=0), axis=1))])
    N_ = 80

    def disp(i, k, u, c, s, a, C):
        f = k / N_
        ph = f * math.tau
        x, y = math.cos(ph), math.sin(ph)
        w = st * f + pit * L[i] + .34 * nz(L[i] * .6, x * .9 + seed, y * .9)
        b_ = math.floor(w); t = w - b_
        q, h = b_ - st * f, (b_ % st) * 7.3 + seed                                      # q: vi tri doc theo dai
        up = amp * (.55 + 1.5 * abs(nz(q * .33, h)))                                     # do day mep de
        d = .0 + up * t ** .8 * ss(1, .94, t) + .06 * math.sin(math.pi * t) + .125 * (.7 + .8 * nz(q * .5, h, 2)) * (pleat(t * (3.4 + .5 * math.sin(h)) + .5 * nz(q * .45, h, 5) + .12 * nz(q * 2, t * 2, h), .8) - .6)
        # mep vai rach: sut vao trong loi da
        e_ = .030 * nz(x * 1.3, y * 1.3, seed + 3) + .012 * nz(x * 5, y * 5, seed) + .020 * math.sin(ph + seed)
        g = 1
        if ends[0]: g = min(g, ss(u0 + .040 + e_ - .004, u0 + .040 + e_ + .004, u))
        if ends[1]: g = min(g, ss(u1 - .040 + e_ + .004, u1 - .040 + e_ - .004, u))
        d = d * g - .16 * (1 - g)
        return d, d
    return loft(band(loop_at, us, N_, disp, 2.6))


def cord(P, r, twist, seed, n=42, m=120, amp=.22, flat=1.0, folds=4):
    """Dai vai xoan thuon: nep xoan theo chieu dai."""
    C = spline(P, m); q = np.linspace(0, 1, m)
    R = IP(q, np.linspace(0, 1, len(r)), r)
    a = np.arange(n) * math.tau / n
    rr = AR([[R[i] * (1 + amp * 2 * (pleat(folds * k / n + twist * q[i] + .25 * nz(q[i] * 4, math.cos(a[k]), math.sin(a[k]) + seed), .9) - .55) + .16 * nz(q[i] * 6, seed)) for k in range(n)] for i in range(m)])
    return pipe(C, rr, n, flatk=flat)


def wraps():
    """Khan quan vong, hai day vai xoan ben trong khoang trong, duoi vai cuon roi o duoi phai."""
    out = [shroud(-.0, .335, 230, 3, .56, .27), shroud(.72, 1.0, 190, 8, -.60, .26, (1, 0)), shroud(.455, .56, 60, 5, .9, .08)]
    out.append(cord([(-.45, .32, 8.02), (-.95, .40, 7.70), (-1.45, .42, 7.00), (-1.65, .38, 6.06), (-1.33, .34, 5.08), (-.45, .36, 4.25)], (.20, .30, .30, .25, .24, .22), 3.2, 3, amp=.40))
    out.append(cord([(.45, .32, 7.95), (.98, .40, 7.52), (1.50, .42, 6.82), (1.68, .36, 5.95), (1.38, .30, 5.10), (.55, .32, 4.35)], (.20, .32, .30, .22, .19, .18), -3.0, 6, amp=.40))
    # duoi vai: dai lua xoan tuot khoi vong roi cuon, thuon dan; mot manh rach tach ra giua chung
    out.append(strip([(.85, .34, 4.75), (1.45, .20, 4.45), (2.02, .04, 4.04), (2.46, -.04, 3.52), (2.54, -.08, 3.02), (2.34, -.12, 2.58), (2.18, -.14, 2.16), (2.28, -.14, 1.74), (2.56, -.10, 1.48)],
                     [(-.4, -1, .4), (-.1, -1, .7), (.4, -1, .7), (1, -.6, .3), (.9, -.8, -.1), (.1, -1, .5), (-.4, -1, .2), (-.1, -1, -.1), (.2, -1, -.3)], (.50, .54, .50, .42, .36, .36, .32, .24, .05), 2.3, .060, .034, .10, 16, n=34, m=84, env=(0, .02), bias=.6))
    out.append(strip([(1.90, .12, 4.12), (2.34, .08, 3.62), (2.40, .05, 3.10), (2.14, .02, 2.70), (1.88, .0, 2.42), (1.76, .02, 2.06)],
                     [(.4, -1, .7), (.9, -.8, .3), (.7, -1, -.1), (-.1, -1, .5), (-.3, -1, .4), (0, -1, 0)], (.30, .34, .34, .32, .26, .07), 1.6, .045, .032, .12, 18, n=22, m=54, env=(0, .02)))
    return out


def trails():
    """Ta ao rach bi gio keo sang trai thanh ba tang nep, khan vat vai, vat lung, that lung ru."""
    S = strip
    out = [
        S([(.10, .05, 5.6), (-.35, .06, 4.7), (-.66, .02, 3.90), (-1.12, -.04, 3.20), (-1.80, -.10, 2.74), (-2.56, -.12, 2.72)], [(-.4, -1, .1), (-.5, -1, .1), (-.6, -1, .25), (-.4, -1, .5), (-.1, -1, .45), (.15, -1, .25)],
          (.7, 1.0, 1.20, 1.10, .84, .62), 1.8, .10, .055, .07, 11, bias=-.5),
        S([(.05, -.06, 4.2), (-.36, -.10, 3.1), (-.74, -.16, 2.30), (-1.32, -.26, 1.68), (-2.05, -.32, 1.32), (-2.95, -.34, 1.36)], [(-.4, -1, .1), (-.5, -1, .1), (-.6, -1, .3), (-.4, -1, .55), (-.1, -1, .5), (.2, -1, .3)],
          (.8, 1.15, 1.30, 1.15, .78, .20), 1.8, .11, .055, .06, 14, bias=.5),
        S([(.0, -.20, 2.9), (-.45, -.32, 1.9), (-.95, -.46, 1.05), (-1.60, -.60, .52), (-2.35, -.66, .28), (-3.15, -.66, .16)], [(-.4, -1, .1), (-.5, -1, .1), (-.6, -1, .4), (-.35, -1, .7), (-.1, -1, .9), (0, -.8, 1)],
          (.9, 1.25, 1.35, 1.20, 1.10, .80), 2.3, .10, .050, .10, 13, bias=-.4),
        # nep vai chan phai: thang dung toi co chan roi trai thap ra mep be
        S([(.62, -.26, 3.0), (.66, -.32, 2.0), (.80, -.42, 1.15), (1.25, -.56, .50), (2.00, -.74, .20), (2.90, -.92, .10)], [(.6, -1, 0), (.6, -1, .1), (.5, -1, .3), (.3, -1, .8), (.1, -.7, 1), (0, -.4, 1)],
          (.30, .42, .60, .80, .85, .50), 1.9, .070, .045, .15, 23, curl=-.22),
        # nep lon vat cheo tu hong phai qua dui sang trai
        S([(.52, -.30, 6.5), (.50, -.52, 5.7), (.30, -.66, 4.8), (-.08, -.66, 3.9), (-.62, -.50, 3.05), (-1.25, -.30, 2.45), (-1.9, -.22, 2.10)], [(.6, -1, 0), (.5, -1, 0), (.2, -1, .1), (-.1, -1, .2), (-.3, -1, .35), (-.3, -1, .5), (-.1, -1, .5)],
          (.30, .55, .85, 1.05, 1.15, 1.0, .7), 2.4, .085, .045, .1, 19),
        S([(-.10, .50, 4.4), (-.50, .52, 3.2), (-.90, .46, 2.40), (-1.25, .38, 1.60), (-1.50, .32, .80)], [(-.3, -1, .1), (-.4, -1, .2), (-.5, -1, .4), (-.2, -1, .6), (0, -1, .5)], (1.0, 1.4, 1.5, 1.3, 1.0), 3.0, .08, .045, .1, 17),
    ]
    for s, sd in ((-1, 21), (1, 22)):
        out.append(S([(s * .18, -.52, 6.85), (s * .30, -.56, 7.6), (s * .42, -.50, 8.6), (s * .46, -.18, 9.46), (s * .46, .24, 9.40), (s * .44, .54, 8.5), (s * .36, .50, 7.3), (s * .26, .36, 6.6)],
                     [(0, -1, 0), (0, -1, 0), (s * .15, -1, .35), (s * .2, -.2, 1), (s * .2, .7, .8), (0, 1, .1), (0, 1, 0), (0, 1, 0)], (.30, .38, .48, .54, .56, .58, .50, .36), 2.2, .035, .034, .05, sd, env=(0, .02)))
    out.append(S([(0, .34, 9.6), (0, .54, 9.0), (0, .58, 7.8), (.02, .56, 6.4), (-.10, .70, 4.8), (-.40, .90, 3.0), (-.80, 1.10, 1.4)], (0, 1, .05), (.8, 1.20, 1.25, 1.2, 1.3, 1.5, 1.6), 4.2, .06, .04, .16, 26, 34, 60, env=(0, .1)))   # vat lung
    out.append(S([(-.04, -.52, 6.85), (-.04, -.72, 6.4), (.00, -.84, 5.4), (.08, -.90, 4.3), (.14, -.90, 3.3), (.14, -.86, 2.6)], (0, -1, 0), (.16, .22, .28, .32, .36, .38), 2.2, .022, .030, .3, 61, n=16, m=40))        # that lung
    # nep vai hat len o giua phia truoc, chay tu goi xuong mat be
    out.append(S([(.34, -.72, 3.6), (.34, -.74, 2.6), (.26, -.80, 1.6), (.10, -1.05, .72), (-.10, -1.50, .22), (-.30, -1.95, .10)], [(.2, -1, 0), (.2, -1, .1), (.3, -1, .2), (.2, -1, .8), (0, -.4, 1), (0, -.1, 1)], (.30, .44, .56, .70, 1.05, 1.10), 2.6, .060, .040, .2, 74, n=26, curl=-.24))
    return out


def girdle():
    """Day lung day quan hai vong, nut that lech."""
    P = [ring_tube(6.68, .53, .43, .10, .05, -.02, 2), ring_tube(6.86, .51, .41, .085, .02, -.02, 4)]
    P.append(pipe(spline([(-.16, -.52, 6.82), (-.02, -.64, 6.76), (.14, -.54, 6.70)], 12), [.07, .10, .12, .13, .135, .135, .13, .13, .12, .11, .09, .07], 12))
    return P


def cracks(g, P, lst, seed):
    """Vet nut chay ngang than vong: khe toi va loi vang mo, bam theo luoi da cham P (m, n, 3)."""
    r = random.Random(seed)
    m, n, _ = P.shape
    for i0, k0, k1, w in lst:
        N_, pts, i = 18, [], i0
        for j in range(N_ + 1):
            i += r.gauss(0, m * .012); k = k0 + (k1 - k0) * j / N_
            a, b_ = max(1, min(m - 2, int(round(i)))), int(round(k)) % n
            p, q, s = V3(P[a, b_]), V3(P[a + 1, b_]) - V3(P[a - 1, b_]), V3(P[a, (b_ + 1) % n]) - V3(P[a, b_ - 1])
            no = q.cross(s).normalized()
            if no.dot(p - V3(P[a].mean(0))) < 0: no = -no
            pts.append((p, no))
        for j in range(N_):
            (p, a), (q, b_) = pts[j], pts[j + 1]
            if (q - p).length < 1e-4: continue
            d = (q - p).normalized(); o = d.cross((a + b_).normalized()).normalized()
            f = lambda k: w * (1 - .75 * k / N_) * (.7 + .6 * hsh(k, seed))
            for w_, mt, y in ((3.2, VOID, .010), (1, SOCKET, .018))[:1 if hsh(j, seed, 5) < .3 else 2]:            # loi vang dut quang
                g.tri([p - o * f(j) * w_ + a * y, p + o * f(j) * w_ + a * y, q + o * f(j + 1) * w_ + b_ * y, q - o * f(j + 1) * w_ + b_ * y], mt)


def swag(p, q, slack, n=40):
    """Day xich vong tu nhien (catenary) dai hon khoang cach thang ti le slack."""
    p, q = V3(p), V3(q)
    d = V3((q.x - p.x, q.y - p.y, 0)); h, v = d.length, q.z - p.z
    S = math.sqrt(h * h + v * v) * (1 + slack); k = math.sqrt(S * S - v * v)
    lo, hi = h / 60, 1e3
    for _ in range(60):
        a = (lo + hi) / 2
        if 2 * a * math.sinh(min(50, h / (2 * a))) > k: lo = a
        else: hi = a
    x0 = h / 2 - a * math.asinh(v / (2 * a * math.sinh(h / (2 * a))))
    return [p + d * (i / n) + V3((0, 0, a * (math.cosh((h * i / n - x0) / a) - math.cosh(x0 / a)))) for i in range(n + 1)]


def links(g, pts, L=.36, r=.050, mat=None):
    """Xich nang: mat bau duc, xoay xen ke."""
    pts = AR([tuple(p) for p in pts]); s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    n = max(2, round(s[-1] / (L * .74)))
    X = np.stack([IP(np.linspace(0, s[-1], n + 1), s, pts[:, i]) for i in range(3)], 1)
    for k in range(n):
        a, b_ = V3(X[k]), V3(X[k + 1])
        d = (b_ - a).normalized(); e_ = d.cross(V3((0, 1, 0)) if abs(d.y) < .9 else V3((1, 0, 0))).normalized(); w = d.cross(e_)
        f = .6 + .25 * math.sin(k * 1.7)
        e_, w = (e_ * math.cos(f) + w * math.sin(f), w * math.cos(f) - e_ * math.sin(f)) if k % 2 else (w * math.cos(f) - e_ * math.sin(f), -e_ * math.cos(f) - w * math.sin(f))
        P = []
        for i in range(8):
            t = i * math.tau / 7 + .39
            cc = (a + b_) / 2 + d * math.copysign(abs(math.cos(t)) ** .75, math.cos(t)) * (L / 2 - r * .4) + e_ * math.copysign(abs(math.sin(t)) ** .85, math.sin(t)) * L * .27
            nr = (d * math.cos(t) * .8 + e_ * math.sin(t)).normalized()
            P.append([cc + (nr * math.cos(u) + w * math.sin(u)) * r for u in (j * math.tau / 4 + .4 for j in range(4))])
        g.quadmesh(P, OLDIRON if mat is None else mat)


# ================================================================== be da
def lump(g, c, half, rz, seed, box=.0, tiltx=0, tilty=0, mat=None):
    """Tang da: khoi cau bi got boi cac mat phang ngau nhien, canh tu mon. box: 1 = manh khoi xay."""
    r = random.Random(seed)
    pl = [(V3((r.gauss(0, 1), r.gauss(0, 1), r.gauss(0, .8))).normalized(), r.uniform(.50, .90)) for _ in range(13)]
    if box: pl = [(V3(a), .80) for a in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))] + [(V3((r.choice((-1, 1)), r.choice((-1, 1)), r.uniform(.2, 1))).normalized(), r.uniform(1.0, 1.2)) for _ in range(3)]
    Q = tilt(*c, tiltx, tilty, rz)
    n, m, P = 15, 9, []
    for i in range(m):
        ph = -math.pi / 2 + math.pi * (i + (0 if 0 < i < m - 1 else .02 if i == 0 else -.02)) / (m - 1)
        ring = []
        for k in range(n):
            th = k * math.tau / n + .1
            d = V3((math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph)))
            s = sum(max(0, d.dot(a) / h) ** 30 for a, h in pl) + (.92 if not box else .6) ** 30
            q = d * s ** (-1 / 30)
            q *= 1 + .09 * nz(*(q * 2.1 + V3((seed, 0, 0)))) + .05 * nz(*(q * 5))
            ring.append(Q @ V3((q.x * half[0], q.y * half[1], q.z * half[2])))
        P.append(ring)
    g.quadmesh(P, WSTONE if box else ROCK)


DX, DY, GR = 3.50, 2.87, -2.2                   # nua rong, nua sau than be; mat dat


def mould(g, prof, seed, gap=1.25, wear=1.0, DX=DX, DY=DY):
    """Go chay quanh be theo prof (nho ra, cao do), chia vien, mep mon, goc suc."""
    r = random.Random(seed)
    per, cor = [], [r.uniform(.3, 1) for _ in range(4)]
    for i, (L, D) in enumerate(((DX, DY), (DY, DX), (DX, DY), (DY, DX))):
        n = round(2 * L / gap); js = [-1 + 2 * (k + r.uniform(-.2, .2)) / n for k in range(1, n)]
        ts = [(t, 0) for t in np.linspace(-1, 1, round(2 * L / .40) + 1)[:-1] if all(abs(t - j) * L > .09 for j in js)]
        ts += [(j + o / L, 1 if o == 0 else 0) for j in js for o in (-.05, -.016, 0, .016, .05)]
        per += [(i, t, k, L, D) for t, k in sorted(ts)]
    zc = (prof[0][1] + prof[-1][1]) / 2
    om = max(o for o, _ in prof)
    P = []
    for o, z in prof:
        ring = []
        for i, t, k, L, D in per:
            c, s_ = ((1, 0), (0, 1), (-1, 0), (0, -1))[i]
            p = V3((t * (L + o), -(D + o), z)); p = V3((p.x * c - p.y * s_, p.x * s_ + p.y * c, z))
            f = max(0, min(1, (o + .05) / (om + .05))) * wear
            dc = min((1 - t) * L, (1 + t) * L); q = i if t < 0 else (i + 1) % 4
            e_ = .30 * max(0, nz(p.x * 1.5 + seed, p.y * 1.5, z * 2.5) - .20) + .15 * cor[q] * ss(.42, 0, dc) * (.6 + nz(p.x * 4, p.y * 4, z * 6)) + .035 * k + .016 * nz(p.x * 1.1, p.y * 1.1, seed) + .010 * nz(p.x * 5, p.y * 5, z * 5)
            p -= V3((s_, -c, 0)) * e_ * f if o > -.2 or DX < 3.4 else V3()
            p.z += (zc - z) * .22 * e_ * f + (.010 * nz(p.x * .8, p.y * .8, seed + 4))
            ring.append(p)
        P.append(ring)
    g.quadmesh(P, WSTONE, out=None)


def stone(g, O, U, NR, u0, u1, v0, v1, d, seed, wear=1.0, oc=0):
    """Mat mot vien da xay: canh vat mon, mat nhap nho nhe, goc me."""
    r = random.Random(seed)
    ln = lambda a, b_: [a, a + .018, a + .05] + list(np.linspace(a + .05, b_ - .05, max(2, round((b_ - a) / .50) + 1)))[1:-1] + [b_ - .05, b_ - .018, b_]
    us, vs = ln(u0, u1), ln(v0, v1)                       # oc: ben giap goc be (-1 trai, 1 phai), mep khit voi mat ke
    if oc < 0: us = [u0 + .012] + us[2:]
    if oc > 0: us = us[:-2] + [u1 - .012]
    ed = lambda x, a, b_: (lambda m: .075 if m < .001 else .016 if m < .03 else 0)(min(x - a, b_ - x))
    if not oc: d += r.uniform(-.014, .014)
    tu, tv = (0, 0) if oc else (r.gauss(0, .006), r.gauss(0, .006))
    ch = [r.uniform(.05, .22) if r.random() < .45 * wear and (i in (1, 2)) == (oc <= 0) or (not oc and r.random() < .3) else 0 for i in range(4)]
    P = []
    for v in vs:
        row = []
        for u in us:
            k = min(.08, math.hypot(.012 if oc and u in (u0 + .012, u1 - .012) else ed(u, u0 - (oc < 0), u1 + (oc > 0)), ed(v, v0, v1)))
            m = min(9 if oc < 0 else u - u0, 9 if oc > 0 else u1 - u, v - v0, v1 - v)
            p = O + U * u + V3((0, 0, v))
            k += .010 * nz(p.x * 1.3 + seed, p.y * 1.3, v * 1.3) + .006 * nz(p.x * 5, p.y * 5, v * 5) + .16 * wear * max(0, nz(p.x * 2.4, p.y * 2.4 + seed, v * 2.4) - .28) * ss(.20, 0, m)
            for (cu, cv), c in zip(((u0, v0), (u1, v0), (u1, v1), (u0, v1)), ch):
                if c: k += .10 * ss(c, 0, math.hypot(u - cu, v - cv))
            row.append(p + NR * (d - k + tu * (u - u0) + tv * (v - v0)))
        P.append(row)
    g.quadmesh(P, WSTONE, closed=False, out=NR)


def plinth(g):
    """Be chu nhat: bac chan, go chan, than co o lom rong ghep phien lon, go tren nho ra."""
    mould(g, [(.62, -2.75), (.62, -2.10), (.612, -2.04), (.585, -2.005), (.54, -1.99), (.26, -1.98)], 3, 1.5, .8)
    mould(g, [(.27, -2.02), (.27, -1.89), (.262, -1.862), (.235, -1.845), (.19, -1.835), (.15, -1.81), (.11, -1.765), (.06, -1.735), (.03, -1.725), (-.10, -1.72)], 5, 1.5, .7)
    mould(g, [(-.10, -.66), (.03, -.655), (.045, -.64), (.05, -.60), (.062, -.55), (.095, -.485), (.145, -.44), (.195, -.42), (.205, -.40), (.215, -.375), (.262, -.36), (.283, -.335), (.288, -.30), (.288, -.17), (.283, -.155), (.265, -.147), (.265, -.133),
              (.283, -.125), (.288, -.11), (.286, -.05), (.272, -.018), (.24, -.003), (.18, 0), (-.8, .0), (-2.8, .0)], 7, 1.35)
    t = STEP * KS
    mould(g, [(0, -.03), (0, .02), (0, .10), (-.004, .160), (-.018, t - .014), (-.05, t), (-.7, t), (-2.55, t)], 9, 1.6, .8, FX * KS, FY * KS)          # bac phu
    z0, z1, zm, r = -1.74, -.645, -1.18, random.Random(12)
    for i, (L, D) in enumerate(((DX, DY), (DY, DX), (DX, DY), (DY, DX))):
        c, s_ = ((1, 0), (0, 1), (-1, 0), (0, -1))[i]
        U, NR = V3((c, s_, 0)), V3((s_, -c, 0)); O = NR * D - U * L
        w, sd = 2 * L, 100 * i
        g.tri([O + NR * -.24 + V3((0, 0, z0 - .1)), O + U * w + NR * -.24 + V3((0, 0, z0 - .1)), O + U * w + NR * -.24 + V3((0, 0, z1 + .1)), O + NR * -.24 + V3((0, 0, z1 + .1))][::1], WSTONE)
        for a, b_ in ((0, .82), (w - .82, w)):                       # tru goc hai hang
            stone(g, O, U, NR, a, b_, z0, zm, 0, sd + 1 + int(a), 1, 1 if a else -1); stone(g, O, U, NR, a, b_, zm, z1, 0, sd + 2 + int(a), 1, 1 if a else -1)
        n = 3 if w > 6 else 2
        xs = [.82] + [.82 + (w - 1.64) * (k + r.uniform(-.12, .12)) / n for k in range(1, n)] + [w - .82]
        for k, (a, b_) in enumerate(zip(xs, xs[1:])):
            stone(g, O, U, NR, a, b_, z0, z0 + .15, -.012, sd + 20 + k); stone(g, O, U, NR, a, b_, z1 - .14, z1, -.012, sd + 30 + k)
            stone(g, O, U, NR, a, b_, z0 + .15, z1 - .14, -.085, sd + 40 + k, .6)


def rubble(g):
    """Da tang va manh go vo hai ben chan be; chua trong loi di giua."""
    for i, (x, y, a, b_, c, rz, bx, tx, ty) in enumerate((
            (-5.15, -1.5, .90, .70, .42, 20, 0, 5, -8), (-5.9, -.1, 1.1, .85, .72, 60, 0, -8, 6), (-5.0, .7, .74, .62, .92, 35, 0, 9, 14), (-5.7, 1.9, 1.0, .9, .6, 0, 0, 0, 10),
            (-4.75, -2.75, .50, .30, .26, 28, 1, 14, 9), (-5.55, -2.9, .34, .30, .24, 5, 0, 0, 0), (-3.7, -3.61, .19, .14, .11, 40, 1, 10, 5), (-2.75, -3.63, .13, .10, .08, 70, 0, 0, 0),
            (5.05, 1.7, .80, .62, .42, -20, 0, -5, 6), (6.75, .35, .95, .80, .58, 25, 0, 6, -9), (4.70, -2.55, .44, .30, .24, -35, 1, -12, 16), (5.4, -2.7, .30, .24, .20, 12, 0, 0, 0),
            (3.35, -3.63, .17, .13, .10, 15, 1, 8, 0), (-.8, 4.2, 1.1, .8, .6, 10, 0, 0, 0))):
        lump(g, (x, y, H(SX + x, SY + y) - PT + c * (.25 if c > .3 else .55)), (a, b_, c), rz, 70 + i, bx, tx, ty)


def haze():
    """Bui am rat mong, thap, chi truoc chan be; be van doc ro la khoi da toi."""
    m = bpy.data.materials.new("WardenDust")
    m.use_nodes = True
    nt = m.node_tree; nt.nodes.clear()
    N_, L = lambda t: nt.nodes.new("ShaderNode" + t), nt.links.new
    out, mx, em, tr, uv, gr, geo, ns, cam = (N_(t) for t in ("OutputMaterial", "MixShader", "Emission", "BsdfTransparent", "UVMap", "TexGradient", "NewGeometry", "TexNoise", "CameraData"))
    uv.uv_map, gr.gradient_type = "UVMap", "SPHERICAL"
    ns.inputs["Scale"].default_value, ns.inputs["Detail"].default_value = .45, 4
    L(uv.outputs[0], gr.inputs[0]); L(geo.outputs["Position"], ns.inputs["Vector"])
    fac = None
    sp = N_("SeparateXYZ"); L(geo.outputs["Position"], sp.inputs[0])
    for sock, a, b_, lo, hi in ((gr.outputs[1], 0, .8, 0, .20), (ns.outputs[0], .30, .68, .35, 1), (cam.outputs["View Distance"], 5, 14, 0, 1), (sp.outputs["Z"], PT + GR, PT + GR + .9, 0, 1)):
        n = N_("MapRange"); n.interpolation_type = "SMOOTHSTEP"
        L(sock, n.inputs["Value"])
        for k, v in (("From Min", a), ("From Max", b_), ("To Min", lo), ("To Max", hi)): n.inputs[k].default_value = v
        if fac:
            q = N_("Math"); q.operation = "MULTIPLY"; L(fac, q.inputs[0]); L(n.outputs[0], q.inputs[1]); fac = q.outputs[0]
        else: fac = n.outputs[0]
    em.inputs[0].default_value = (.112, .105, .081, 1)
    L(fac, mx.inputs[0]); L(tr.outputs[0], mx.inputs[1]); L(em.outputs[0], mx.inputs[2]); L(mx.outputs[0], out.inputs[0])
    m.surface_render_method = "BLENDED"
    v, f, u = [], [], []
    for x, y, w, z, h, rz in ((.6, -3.70, 5.6, -1.75, 1.25, 0),):
        c, s_ = math.cos(math.radians(rz)) * w, math.sin(math.radians(rz)) * w
        f.append(tuple(range(len(v), len(v) + 4)))
        v += [(SX + x - c, SY + y - s_, PT + z - h), (SX + x + c, SY + y + s_, PT + z - h), (SX + x + c, SY + y + s_, PT + z + h), (SX + x - c, SY + y - s_, PT + z + h)]
        u += [-1, -1, 1, -1, 1, 1, -1, 1]
    me = bpy.data.meshes.new("FogVolumeWardenDust")
    me.from_pydata(v, [], f); me.materials.append(m)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", u); me.update()
    place("FogVolumeWardenDust", me, "FX").visible_shadow = False


def warden():
    keep = random.getstate()
    t0 = time.time()
    lap = lambda s: print("   warden", s, "%.1fs" % (time.time() - t0))
    X = skirt(); lap("skirt")
    parts = [skirt_solid(X), torso(), cowl(), ring_tube(9.46, .42, .36, .14, .22, -.04, 1), ring_tube(9.28, .53, .41, .14, .34, -.05, 5), ring_tube(9.60, .34, .31, .11, .12, -.04, 9)]
    parts += girdle() + [sleeve(-1), sleeve(1)] + wraps() + trails()
    fig = fuse(parts, .034, 2, 41000); lap("figure")
    W = Pile()
    W.solid(*fig, WSTONE)
    g, c_ = G(), G()
    for s in (-1, 1):
        ps, w0, d = hand(s)
        W.solid(*fuse(ps, .017, 4, 2400, .004), WSTONE)
        c = V3(w0) - V3(d) * .10
        c_.tube([c - V3(d) * .09, c - V3(d) * .075, c + V3(d) * .075, c + V3(d) * .09], [.110, .134, .134, .110], 14, OLDIRON, cap0=True)
    lap("hands")
    # loi da cham lo ra giua hai lop khan; ben phai gay mot khuc, manh duoi xe ra ngoai
    A_ = carve(.255, .475, loop_at, RC, 3, 130)
    B1 = carve(.525, .645, loop_at, RC, 6, 74)
    B2 = carve(.658, .790, loop_at, RC, 8, 82)
    cen = B2.reshape(-1, 3).mean(0)
    B2 = (B2 - cen) @ AR(Matrix.Rotation(math.radians(-5), 3, "Y")).T + cen + (.13, -.06, -.05)
    H1 = carve(236, 133, halo_at, HC, 5, 104, False)
    H2 = carve(126, -56, halo_at, HC, 11, 180, False)
    for P, k in ((A_, 3400), (B1, 1700), (B2, 2300), (H1, 2300), (H2, 4000)):
        v, f = loft(P)
        a, b_, e_ = (v[[q[i] for q in f]] for i in range(3))
        if (np.cross(a, b_) * e_).sum() < 0: f = [q[::-1] for q in f]
        W.solid(*thin(v, f, k), WSTONE)
    cracks(g, A_, ((70, 60, 98, .013), (44, 92, 62, .009)), 4)
    cracks(g, B2, ((24, 58, 96, .012),), 6)
    cracks(g, B1, ((60, 60, 96, .010),), 7)
    lap("ring")
    # hai doan xich manh con lai o co tay
    wl, wr_ = V3((-3.41, -.26, 9.93)), V3((3.41, -.26, 9.93))
    links(c_, [wl + V3((-.02 * i + .015 * math.sin(i), .01 * i, -.17 * i)) for i in range(10)], .25, .032)
    links(c_, swag(wr_, (2.95, .22, 7.75), .16), .25, .032)
    W.builder(g); W.builder(c_, 100)
    W.v = [(x * KS, y * KS, z * KS + STEP * KS) for x, y, z in W.v]
    q = G(); plinth(q)
    B_ = Pile(); B_.builder(q, 40)
    q = G(); rubble(q)
    K_ = Pile(); K_.builder(q, 42)
    V, F = [], []
    for o in (W, B_, K_):
        F += [tuple(i + len(V) for i in f) for f in o.f]; V += o.v
    bv = BVHTree.FromPolygons(V, F)
    W.finish("SealWarden", bv, (SX, SY, PT), .5, -.2, hollow=True, tone=.36)
    B_.finish("SealWardenPlinth", bv, (SX, SY, PT), 1, -2.2, tone=.85)
    K_.finish("SealWardenRocks", bv, (SX, SY, PT), 1, -2.2, tone=.7); lap("shade")
    # vien sang lanh: mot den ben phai, mot den yeu phia sau ben trai (cho ca mat lung)
    light("WardenMoon", "SPOT", (SX + 12.5, SY - 3.5, 16.5), 3900, (.62, .85, 1), .4, (SX, SY, 6.5), 50).data.volume_factor = 0
    light("WardenRim", "SPOT", (SX - 9, SY + 10, 15), 5200, (.55, .82, 1), .6, (SX, SY, 6.0), 62).data.volume_factor = 0
    haze()
    random.setstate(keep)
