"""Lam map bot "hinh hoc", chay sau khi moi khu da dung xong (build.py goi):
  stones()  da tang: chia luoi min, mai tron canh, loi lom, van da lien mach; phien da, khoi vo: vat mep, me goc khong deu
  grass()   moi tam co phang thanh mot khom nhieu canh cong xoe ra moi huong, nhin tu goc nao cung co be day
Khong dung bo so ngau nhien chung nen khong lam doi cho dat cua vat nao."""
import bpy, bmesh, math, random, time, zlib
import numpy as np
from mathutils import Vector, noise, kdtree
from wind import _get, _islands, _ground

ROCKY = ("Rock", "CragRock", "BlackRock")                          # da tang
BLOCK = ROCKY + ("Stone", "PlainStone", "CourtSlab", "SpurStone", "SpurPlain", "TerraceSlate", "TerraceDarkSlate", "StoneShade", "PlainShade", "StoneDusk", "PlainDusk", "FlagStone", "FlagStoneB", "FlagStoneC", "TerraceAgedStone", "TerraceOldWood", "TerracePaleWood", "TowerPlain", "TowerStone")
KEEP = ("Terrain", "Vista", "FogVolume", "DarkTower", "SealRift", "ChapelInterior", "ChapelFurniture", "ChapelCarpet", "CourtBanner", "GateWarden", "Preview")
TILE = {"Rock": 7, "CragRock": 7, "BlackRock": 7, "WardenStone": 4}


# ------------------------------------------------------------------ doc va ghi luoi
def _chunks(me):
    """Nhan khoi cho tung mat: cac mat co dinh trung vi tri la mot khoi."""
    co = _get(me.vertices, "co", 3)
    _, inv = np.unique(np.round(co, 4), axis=0, return_inverse=True); inv = inv.ravel()
    lab = _islands(inv.max() + 1, inv[_get(me.edges, "vertices", 2, np.int32)])
    st, vi = _get(me.polygons, "loop_start", 1, np.int32), _get(me.loops, "vertex_index", 1, np.int32)
    return np.unique(lab[inv[vi[st]]], return_inverse=True)[1]


class Parts:
    """Mat moi: moi goc co vi tri, phap tuyen, uv rieng; dinh chung duoc giu lien nhau."""

    def __init__(self): self.v, self.f, self.n, self.uv, self.m, self.k = [], [], [], [], [], 0

    def add(self, v, f, n, uv, m):
        """v: (nv,3); f: danh sach mat (chi so); n, uv: theo tung goc; m: vat lieu tung mat."""
        self.v.append(np.asarray(v, np.float32).reshape(-1, 3))
        self.f += [[i + self.k for i in q] for q in f]
        self.k += len(self.v[-1])
        self.n.append(np.asarray(n, np.float32).reshape(-1, 3)); self.uv.append(np.asarray(uv, np.float32).reshape(-1, 2)); self.m.append(np.asarray(m, np.int32))


    def join(self, o):
        """Gop them mot Parts khac."""
        self.v += o.v; self.f += [[i + self.k for i in q] for q in o.f]; self.k += o.k; self.n += o.n; self.uv += o.uv; self.m += o.m


def _rebuild(me, drop, P):
    """Bo cac mat drop (mang bool), them phan moi P; mat con lai giu nguyen hinh, uv, phap tuyen."""
    vi, co, no = _get(me.loops, "vertex_index", 1, np.int32), _get(me.vertices, "co", 3), _get(me.corner_normals, "vector", 3)
    st, tot, mi, sm = (_get(me.polygons, k, 1, t) for k, t in (("loop_start", np.int32), ("loop_total", np.int32), ("material_index", np.int32), ("use_smooth", bool)))
    lay = me.uv_layers[0].name; uv = _get(me.uv_layers[0].data, "uv", 2)
    keep = np.flatnonzero(~drop); own = np.repeat(~drop, tot)
    used = np.zeros(len(co), bool); used[vi[own]] = True
    new = np.cumsum(used) - 1
    lp = new[vi].tolist()
    F, n0 = [lp[st[i]:st[i] + tot[i]] for i in keep], int(used.sum())
    F += [[i + n0 for i in q] for q in P.f]
    V = np.concatenate([co[used]] + P.v)
    N, U = np.concatenate([no[own]] + P.n), np.concatenate([uv[own]] + P.uv)
    mats = np.concatenate([mi[keep]] + P.m); smo = np.concatenate([sm[keep], np.ones(len(P.f), bool)])
    mau = []                                                                       # mau dinh (vd "Col" lam toi chan tuong): dinh moi lay theo dinh cu gan nhat
    for a in me.color_attributes:
        if a.domain != "POINT": print("  STONES bo mau", a.name, a.domain); continue
        c = np.empty(len(co) * 4, np.float32); a.data.foreach_get("color", c); mau.append((a.name, a.data_type, c.reshape(-1, 4)))
    if mau:
        t = kdtree.KDTree(len(co)); [t.insert(p, i) for i, p in enumerate(co.tolist())]; t.balance()
        src = np.concatenate([np.flatnonzero(used), [t.find(p)[1] for p in V[n0:].tolist()]]).astype(int)
    me.clear_geometry()
    me.from_pydata(V.tolist(), [], F)
    for n, k, c in mau:
        a = me.color_attributes.get(n) or me.color_attributes.new(n, k, "POINT"); a.data.foreach_set("color", c[src].ravel())
    me.polygons.foreach_set("material_index", mats.astype(np.int32)); me.polygons.foreach_set("use_smooth", smo)
    for l in list(me.uv_layers): me.uv_layers.remove(l)
    me.uv_layers.new(name=lay).data.foreach_set("uv", U.astype(np.float32).ravel())
    me.update()
    me.normals_split_custom_set(N.tolist())


# ------------------------------------------------------------------ da tang
def _rock(bm, mat, T, rr, P):
    """Mot tang da: chia min, mai tron canh, loi lom, ve lai uv."""
    bmesh.ops.triangulate(bm, faces=bm.faces)
    co = np.array([v.co for v in bm.verts]); lo, hi = co.min(0), co.max(0)
    ex = hi - lo
    s = float(min(ex[0], ex[1], ex[2] * 1.6))                                      # co cua tang da
    base = min(.36, max(.10, s * .17))
    top = hi[2]
    size = lambda z: min(5, base * (1 + max(0, min(top - 2.5, -1.8) - z) * .7))    # phan sau duoi vuc: luoi thua
    for _ in range(7):
        E = [e for e in bm.edges if (e.verts[0].co - e.verts[1].co).length > 1.45 * size((e.verts[0].co.z + e.verts[1].co.z) / 2)]
        if not E: break
        bmesh.ops.subdivide_edges(bm, edges=E, cuts=1, use_grid_fill=False)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3], quad_method="SHORT_EDGE")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)                              # cot da co dai gap nguoc duoi vanh: cho moi mat cung quay ra ngoai
    m = sum((v.co for v in bm.verts), Vector()) / len(bm.verts)
    if sum(f.calc_area() * f.normal.dot(f.calc_center_median() - m) for f in bm.faces) < 0: bmesh.ops.reverse_faces(bm, faces=bm.faces)
    bm.verts.index_update(); bm.normal_update()
    co = np.array([v.co for v in bm.verts])
    e = np.array([[a.index for a in q.verts] for q in bm.edges]); pin = np.array([v.is_boundary or not v.is_manifold for v in bm.verts])
    deg = np.bincount(e.ravel(), minlength=len(co))[:, None]

    def blur(k, w=.55):
        nonlocal co
        for _ in range(k):
            q = np.zeros_like(co); np.add.at(q, e[:, 0], co[e[:, 1]]); np.add.at(q, e[:, 1], co[e[:, 0]])
            co = np.where(pin[:, None], co, co * (1 - w) + q / np.maximum(deg, 1) * w)
    ref = co.copy(); blur(2, .5)
    r0, r1 = np.ptp(ref, axis=0), np.maximum(np.ptp(co, axis=0), 1e-6); m0, m1 = (ref.min(0) + ref.max(0)) / 2, (co.min(0) + co.max(0)) / 2
    if not pin.any(): co = m0 + (co - m1) * np.minimum(1.12, r0 / r1)               # mai tron lam da co lai: keo ve co cu
    F = np.array([[v.index for v in f.verts] for f in bm.faces])

    def normals():
        fn = np.cross(co[F[:, 1]] - co[F[:, 0]], co[F[:, 2]] - co[F[:, 0]])
        n = np.zeros_like(co)
        for a in range(3): np.add.at(n, F[:, a], fn)
        return n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None], fn
    n, _ = normals()
    o = Vector([rr.uniform(-50, 50) for _ in range(3)])
    a = np.empty(len(co))
    for i, p in enumerate(co):                                                     # loi lom lon, hoc lom nho, khe nut doc
        p = Vector(p); q = Vector((p.x, p.y, p.z * .38))
        d = .06 * noise.noise(q * (1.5 / s) + o) + .055 * noise.noise(q * (3.6 / s) + o) + .026 * noise.noise(p * (9 / s) + o)
        c = noise.voronoi(Vector((p.x, p.y, p.z * .14)) * (1.7 / s) + o)[0]
        a[i] = d - .055 * max(0, 1 - (c[1] - c[0]) / .15)
    co = co + n * (np.where(pin, 0, a) * min(s, 2.6))[:, None]
    blur(1, .35)
    n, fn = normals()
    # uv: mat dung cuon quanh truc dung va soi guong nen khong co duong noi; mat tren chieu thang tu tren xuong
    c = (co.min(0) + co.max(0)) / 2; d = co - c
    if ex[2] > 1.4 * max(ex[0], ex[1]):                                            # cot da nghieng: truc cuon nghieng theo than
        z = co[:, 2] - co[:, 2].mean()
        for a_ in (0, 1): d[:, a_] = co[:, a_] - co[:, a_].mean() - z * (z @ (co[:, a_] - co[:, a_].mean())) / max(1e-6, z @ z)
    ra, rb = (max(.04, float(np.abs(d[:, a_]).max()) * .85) for a_ in (0, 1)); ou, ov = rr.random(), rr.random()
    th = np.linspace(0, math.pi, 49); arc = np.concatenate(([0], np.cumsum(np.hypot(ra * np.diff(np.cos(th)), rb * np.diff(np.sin(th))))))      # do dai cung, de van khong bi keo gian o tang da dai
    side = np.stack((np.interp(np.abs(np.arctan2(d[:, 1] / rb, d[:, 0] / ra)), th, arc) / T + ou, co[:, 2] / T + ov), 1)
    flat = np.stack((d[:, 0] / T + ov, d[:, 1] / T + ou), 1)
    fz = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-9)
    vz = np.zeros(len(co)); cnt = np.zeros(len(co))
    for a_ in range(3): np.add.at(vz, F[:, a_], fz); np.add.at(cnt, F[:, a_], 1)
    up = (vz / np.maximum(cnt, 1))[F].mean(1) > .66
    uv = np.where(up[:, None, None], flat[F], side[F])
    P.add(co, F.tolist(), n[F], uv, np.full(len(F), mat))
    return len(F)


# ------------------------------------------------------------------ phien da, khoi da vo
def _size(bm):
    """(be day, be ngang) cua mot khoi, do theo truc rieng cua no."""
    c = np.array([v.co for v in bm.verts]); c = c - c.mean(0)
    d = np.sort(np.ptp(c @ np.linalg.svd(c, full_matrices=False)[2].T, axis=0))
    return max(.02, float(d[0] if d[0] > .02 else math.sqrt(max(1e-9, min(f.calc_area() for f in bm.faces))))), float(d[1])


def _bevel(bm, E, w):
    return bmesh.ops.bevel(bm, geom=E, offset=w, offset_type="OFFSET", segments=1, profile=.5, affect="EDGES", clamp_overlap=True, loop_slide=True, material=-1)["faces"]


MOP = []                                                                           # phan the tich mat di cua tung khoi, de soat


def _block(bm, close, slab, rr, P, join=False):
    """Vat mep mot khoi, mep mon khong deu, vai cho me; mat phang giu phap tuyen cu nen canh nhin tron ma luoi van nhe.
    Lam tung khoi rieng: Blender bop do vat cua ca me theo canh ngan nhat, gop chung thi mot manh vun lam moi khoi khac het duoc vat."""
    s, wide = _size(bm); kin = all(len(e.link_faces) == 2 for e in bm.edges); v0 = abs(bm.calc_volume()) if kin else 0
    if close and slab and wide > .22:                                                       # goc phien da nhin tu tren xuong: vat rong hon mep, moi goc mot khac
        C = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > .5 and .04 < e.calc_length() < 1.35 * s + .02]
        w = min(.15, max(.03, wide * .13)); rr.shuffle(C)
        for E, k in ((C[::2], rr.uniform(1, 1.45)), (C[1::2], rr.uniform(.45, .8))):
            E = [e for e in E if e.is_valid]
            if E: _bevel(bm, E, w * k)
        bm.normal_update()
    w = min(.07, max(.008, _size(bm)[0] * (.06 if join else .20)))
    E = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > .35]
    if close:                                                                      # canh dai: them dinh de mep mon gon song
        for e in list(E):
            n = min(5, int(e.calc_length() / max(.42, w * 12)))
            for i in range(n): E.append(bmesh.utils.edge_split(e, e.verts[0], min(.9, 1 / (n + 1 - i) * rr.uniform(.8, 1.2)))[0])
    edge = {v for f in _bevel(bm, E, w) for v in f.verts} if E else set()
    L = [e.calc_length() for v in edge for e in v.link_edges]
    if L: w = min(w, max(.004, min(L)) * 1.5)                                      # do vat that su dat duoc
    new = {f for v in edge for f in v.link_faces if all(q in edge for q in f.verts) and f.calc_area() < .75 * max(g.calc_area() for g in v.link_faces)}
    bm.normal_update(); bm.verts.index_update()
    N, mv = [], {}
    for v in bm.verts:
        big = max([f for f in v.link_faces if f not in new] or v.link_faces, key=lambda f: f.calc_area())
        N.append(big.normal.copy())
        if v in edge:                                                              # mep mon: lun vao trong, cho nhieu cho it
            p = v.co; k = noise.noise(p * 3.1 + Vector((7, 3, 1))) + .6 * noise.noise(p * 9.7)
            chip = max(0, noise.noise(p * 2.3 + Vector((31, 5, 9))) - .22) * 5
            q = Vector()
            for f in v.link_faces: q += f.normal * (1 if f in new else .6)
            if q.length > .1: mv[v] = q.normalized() * -min((.03 if join else .12) * s, w * (max(0, k) + min(2.2, chip)))
    for v, d in mv.items(): v.co += d
    if v0 > 1e-6: MOP.append(1 - abs(bm.calc_volume()) / v0)
    uvl = bm.loops.layers.uv[0]
    f_, n_, u_, m_ = [], [], [], []
    for f in bm.faces:
        f_.append([l.vert.index for l in f.loops]); m_.append(f.material_index)
        for l in f.loops: n_.append(N[l.vert.index]); u_.append(l[uvl].uv.copy())
    P.add([v.co.copy() for v in bm.verts], f_, n_, u_, m_)


def _cap(k, F, Q):
    """Canh co tren 2 mat (hai khoi ap sat nhau): ghep tung cap mat cua cung mot khoi, la hai mat ke nhau qua phan dac."""
    if len(F) < 3 or len(k) < 2: return []
    a, b = (Vector(x) for x in sorted(k)); z = (b - a).normalized(); x = z.orthogonal().normalized(); y = z.cross(x); D = {1: [], -1: []}
    ka = tuple(sorted(k)[0]); kb = tuple(sorted(k)[1])
    for i in F:
        K = [q for q, _ in Q[i][0]]; m = sum((Vector(q) for q in K), Vector()) / len(K) - a; m -= z * m.dot(z)
        d = 1 if (ka, kb) in zip(K, K[1:] + K[:1]) else -1
        D[d].append((math.atan2(m.dot(y), m.dot(x)), i))                           # d = 1: phan dac nam phia goc nho hon
    if len(D[1]) != len(D[-1]):                                                    # 3 mat: vach ngan khuat trong ruot, noi hai mat ngoai voi nhau
        return [min(((u - t) % math.tau, i, j) for t, i in D[1] for u, j in D[-1])[1:]] if len(F) == 3 and D[1] and D[-1] else []
    ra = []
    for t, i in sorted(D[1]):
        g, j = min(((t - u - .05) % math.tau, j) for u, j in D[-1] if all(j != q for _, q in ra)); ra.append((i, j))
    return ra


def _solo(me, idx, st, vi, co):
    """bmesh cua tung khoi dac trong mot nhom mat (idx), dinh trung nhau hop lai. Hai khoi chung canh hoac ap sat nhau tach rieng, khoi nao cung kin."""
    uv, Q, E = me.uv_layers[0].data, [], {}
    for i in idx:
        q = me.polygons[i]; L = range(st[i], st[i] + q.loop_total); K = [tuple(np.round(co[vi[l]], 4).tolist()) for l in L]
        V = [(k, l) for j, (k, l) in enumerate(zip(K, L)) if k != K[j - 1]]
        if len(V) > 2: Q.append((V, q.material_index))
    for i, (V, _) in enumerate(Q):
        for j in range(len(V)): E.setdefault(frozenset((V[j][0], V[j - 1][0])), []).append(i)
    ke = {}
    for k, F in E.items():
        for a, b in ([F] if len(F) == 2 else _cap(k, F, Q)): ke.setdefault(a, []).append(b); ke.setdefault(b, []).append(a)
    xong, ra = set(), []
    for i in range(len(Q)):
        if i in xong: continue
        g, st_ = [], [i]; xong.add(i)
        while st_:
            x = st_.pop(); g.append(x)
            for y in ke.get(x, ()):
                if y not in xong: xong.add(y); st_.append(y)
        bm, at = bmesh.new(), {}; uvl = bm.loops.layers.uv.new("u")
        for x in sorted(g):
            V, m = Q[x]
            for k, l in V:
                if k not in at: at[k] = bm.verts.new(co[vi[l]])
            try: f = bm.faces.new([at[k] for k, _ in V])
            except ValueError: continue                                            # mat trung hoac suy bien
            f.material_index = m
            for (_, l), lp in zip(V, f.loops): lp[uvl].uv = uv[l].uv
        bm.normal_update(); ra.append(bm)
    return ra


def _sub(me, keep):
    """bmesh chi gom cac mat keep, dinh trung nhau hop lai."""
    bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.faces[i] for i in np.flatnonzero(~keep)], context="FACES")
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-4)
    return bm


ROUTE = [(0, -20), (0, .8), (0, 8.6), (0, 13.6), (-2.2, 14.8), (-16.5, 14.8), (-20, 9.5), (-30, 9.5), (-36, 14), (-36, 41.5), (-36, 93.5), (-24.4, 85)]


SIDE = [(-48, 90), (-48, 64), (-36, 60), (-24, 66), (-24.4, 85), (-30, 104)]          # nhung cho trong vuon nguoi choi hay di vong qua


JOIN = ("TerraceBalustrade",)                                                      # khoi xep sat thanh vom: khong vat rong o goc keo mach ho


def near(p, far=6.5, high=3, side=False):
    """Gan loi di va khong qua cao: noi nguoi choi nhin can canh."""
    if p.z > high: return False
    for (x0, y0), (x1, y1) in [*zip(ROUTE, ROUTE[1:]), *(zip(SIDE, SIDE[1:]) if side else ())]:
        dx, dy = x1 - x0, y1 - y0; t = max(0, min(1, ((p.x - x0) * dx + (p.y - y0) * dy) / (dx * dx + dy * dy)))
        if (p.x - x0 - dx * t) ** 2 + (p.y - y0 - dy * t) ** 2 < far * far: return True
    return False


def dau(me):
    """Dau rieng cua hinh: neu ban sua luoi bang tay thi dau nay doi, luc xuat game se bo hinh va cham cu."""
    c = zlib.crc32(np.round(_get(me.vertices, "co", 3), 3).astype(np.float32).tobytes())
    for t, k in ((me.loops, "vertex_index"), (me.polygons, "loop_total")): v = np.empty(len(t), np.int32); t.foreach_get(k, v); c = zlib.crc32(v.tobytes(), c)
    return "%d %d %08x" % (len(me.vertices), len(me.polygons), c)


def danh_dau():
    """Goi sau cung khi dung map: nho hinh hien tai cua moi vat co hinh va cham rieng."""
    for o in bpy.context.scene.objects:
        if o.get("va_cham"): o["va_cham_dau"] = dau(o.data)


def stones():
    t0, nr, nb, tr = time.time(), 0, 0, [0, 0]
    tri = lambda me: int((_get(me.polygons, "loop_total", 1, np.int32) - 2).sum())
    for o in list(bpy.context.scene.objects):
        if o.type != "MESH" or not o.data.polygons or o.name.startswith(KEEP) or "Foliage" in o.name or o.data.users > 1: continue
        me = o.data; names = [m.name if m else "" for m in me.materials]
        rocky = [i for i, n in enumerate(names) if n in ROCKY or (n == "WardenStone" and o.name == "SealWardenRocks")]
        block = [i for i, n in enumerate(names) if n in BLOCK]
        if not rocky and not block: continue
        for l in list(me.uv_layers)[1:]: me.uv_layers.remove(l)
        mi = _get(me.polygons, "material_index", 1, np.int32)
        lab = _chunks(me); cnt = np.bincount(lab)
        same = np.ones(len(cnt), bool)                                              # tang da chi co mot vat lieu
        first = np.zeros(len(cnt), np.int32); first[lab] = mi
        np.logical_and.at(same, lab, mi == first[lab])
        big = (cnt[lab] >= 20) & same[lab] & np.isin(mi, rocky)
        pure = np.ones(len(cnt), bool); np.logical_and.at(pure, lab, np.isin(mi, block))      # khoi da: co the hai mau da (mat sang, mat toi)
        small = (cnt[lab] >= 4) & (cnt[lab] <= 18) & pure[lab]
        if small.any():                                                             # khoi o xa hoac tren cao: giu nguyen
            st, vi, co = _get(me.polygons, "loop_start", 1, np.int32), _get(me.loops, "vertex_index", 1, np.int32), _get(me.vertices, "co", 3)
            c = np.stack([np.bincount(lab, co[vi[st], a]) for a in range(3)], 1) / cnt[:, None]
            small &= np.array([near(Vector(q), 13, 6.5, True) for q in c])[lab]
        if not big.any() and not small.any(): continue
        P, R, rr = Parts(), Parts(), random.Random(o.name); tr[0] += tri(me); va = me.copy()
        if small.any():
            for k, idx in zip(*(lambda q: (q[0], np.split(np.flatnonzero(small)[np.argsort(lab[small], kind="stable")], q[1][1:])))(np.unique(np.sort(lab[small]), return_index=True))):
                join = o.name in JOIN
                for bm in _solo(me, idx, st, vi, co): _block(bm, near(Vector(c[k]), side=True), not join and (_size(bm)[0] < .55 * _size(bm)[1] or "Dusk" in names[mi[idx[0]]]), rr, P, join); bm.free(); nb += 1
        for c in np.unique(lab[big]):
            k = lab == c
            bm = _sub(me, k); _rock(bm, int(first[c]), TILE.get(names[first[c]], 4), rr, R); bm.free(); nr += 1
        la = np.isin(mi, [i for i, n in enumerate(names) if n.startswith("Plant")])      # la co lan trong vat da: khong chan nhan vat
        if big.any() or la.any(): _rebuild(va, big | la, R)
        P.join(R)
        _rebuild(me, big | small, P); tr[1] += tri(me)
        for q in (va.uv_layers, va.color_attributes): [q.remove(x) for x in list(q)]
        va.materials.clear(); va.name = "VaCham_" + o.name; o["va_cham"] = va      # khoi da goc phang cho game tinh va cham: mep vat nho lam chan nhan vat vuong
        print("  STONES %-20s khoi %4d mat, tang da %4d mat -> %d tam giac" % (o.name, small.sum(), big.sum(), tri(me)))
    print("STONES %d tang da, %d khoi: %d -> %d tam giac, %.1fs | khoi mat hon 30%% the tich: %d" % (nr, nb, *tr, time.time() - t0, sum(x > .3 for x in MOP)))


# ------------------------------------------------------------------ co
PLANTS = ("Plant", "PlantMid", "PlantDark", "PlantStalk", "PlantStalkDark")
CELLS = {"straw0": (0, 0, 512, 512), "straw1": (512, 0, 512, 512), "straw2": (1024, 0, 512, 512), "green": (1536, 0, 512, 512), "seed": (0, 512, 512, 512), "turf": (512, 512, 512, 256), "turfgreen": (512, 768, 512, 256)}
#        so canh them, vuon ra ngoai, nua be rong o goc, o ngon (theo chieu cao)
SHAPE = {"straw": (4, (.35, 1.0), .34, .58), "green": (4, (.35, 1.0), .34, .58), "seed": (2, (.08, .30), .40, .50), "turf": (2, (.35, 1.05), .30, .62)}


def _cell(u, v):
    x, y = u * 2048, (1 - v) * 2048
    if y < 512: return ("straw0", "straw1", "straw2", "green")[int(min(3, x // 512))]
    if y < 1024 and x < 512: return "seed"
    if y < 1024 and x < 1024: return "turf" if y < 768 else "turfgreen"


def _cards(me, ids):
    """Cac dai la co trong luoi: (mat, goc, ngon, be rong, o anh, vat lieu)."""
    co, uv = _get(me.vertices, "co", 3).astype(np.float64), _get(me.uv_layers[0].data, "uv", 2)
    vi, st, tot, mi = _get(me.loops, "vertex_index", 1, np.int32), *(_get(me.polygons, k, 1, np.int32) for k in ("loop_start", "loop_total", "material_index"))
    out, last = [], None
    for i in np.flatnonzero(np.isin(mi, ids) & (tot == 4)):
        p, t = co[vi[st[i]:st[i] + 4]], uv[st[i]:st[i] + 4]
        if last is not None and out and out[-1][0][-1] == i - 1 and np.abs(p[0] - last[3]).max() < 1e-4 and np.abs(p[1] - last[2]).max() < 1e-4:
            out[-1][0].append(i); out[-1][2] = (p[2] + p[3]) / 2
        else:
            out.append([[i], (p[0] + p[1]) / 2, (p[2] + p[3]) / 2, np.linalg.norm(p[1] - p[0]), _cell(*t.mean(0)), mi[i]])
        last = p
    return [c for c in out if c[4]]


def grass():
    """Thay tung tam co phang bang khom co: canh nao cung cong ra ngoai va uon quanh tam khom nhu mot vat ao."""
    t0, sc, n0, n1, total = time.time(), bpy.context.scene, 0, 0, 0
    solid = [o for o in sc.objects if o.type == "MESH" and o.data.polygons and not any(k in o.name for k in ("FogVolume", "Ember", "Rift", "Vista", "Rope", "Preview", "Seal Ring", "GardenTree", "BareTree")) and ("Foliage" not in o.name or "Turf" in o.name)]
    bvh, down, up = _ground(solid), Vector((0, 0, -1)), Vector((0, 0, 1))
    for o in list(sc.objects):
        if o.type != "MESH" or "Foliage" not in o.name or "Turf" in o.name or o.data.users > 1 or not o.data.polygons: continue
        me = o.data
        ids = [i for i, m in enumerate(me.materials) if m and m.name in PLANTS]
        cards = _cards(me, ids) if ids else []
        if not cards: continue
        rr, G = np.random.default_rng(sum(map(ord, o.name))), []
        for c in cards:                                                            # tam lien tiep, sat nhau: cung mot khom
            g = G[-1] if G else None
            if g and g[0][4] == c[4] and g[0][5] == c[5] and np.hypot(*(g[0][1] - c[1])[:2]) < .42: g.append(c)
            else: G.append([c])
        drop = np.zeros(len(me.polygons), bool); drop[[i for c in cards for i in c[0]]] = True
        grid, few = {}, []                                                         # khom moi day hon nhieu: tia bot khom qua sat nhau, giu khom cao truoc
        for g in sorted(G, key=lambda g: g[0][1][2] - max(q[2][2] for q in g)):
            x, y, z = np.mean([q[1] for q in g], 0); h = max(q[2][2] for q in g) - z
            if g[0][4] != "seed":
                if h < .30 and near(Vector((x, y, 0)), .6) and hash((round(x, 2), round(y, 2))) % 10 < 8: continue     # loi mon: thua
                d = min(.34, max(.13, h * .72)); a, b = int(x // .34), int(y // .34)
                if any((x - u) ** 2 + (y - v) ** 2 < d * d for i in (-1, 0, 1) for j in (-1, 0, 1) for u, v in grid.get((a + i, b + j), ())): continue
                grid.setdefault((a, b), []).append((x, y))
            few.append(g)
        G = few
        R = {2: [], 1: []}
        for g in G:
            kind = g[0][4].rstrip("012").replace("turfgreen", "turf")
            add, reach, wb, wt = SHAPE[kind]
            c = np.mean([q[1] for q in g], 0); H = max(q[2][2] - q[1][2] for q in g); W = max(q[3] for q in g)
            if H < .03: continue
            lean = np.clip(np.mean([(q[2] - q[1])[:2] for q in g], 0) / H, -.6, .6) * .8
            K = len(g) + add
            a0, box = rr.random() * 6.28, CELLS[g[0][4]]
            for i in range(K):
                a = a0 + 6.283 * i / K + rr.normal(0, .28)
                h = H * rr.uniform(.78, 1.14); out = np.array((math.cos(a), math.sin(a)))
                core = i == 0 and kind != "turf"                                   # mot canh gan dung thang giu long khom
                r = rr.uniform(.15, 1) * (.05 + (.14 if kind != "seed" else .03) * W) * (.3 if core else 1)
                p = np.array((*(c[:2] + out * r), c[2]))
                hit = bvh.ray_cast(Vector((p[0], p[1], c[2] + .20)), down, .45)[0]
                if hit and hit.z - c[2] < .13: p[2] = hit.z - .035 * min(1, H * 2)
                else: p = c.copy()                                                 # sat bac da, mep vuc: dung o tam cu
                bx = box
                if kind == "turf":                                                 # co lun: moi canh chi lay mot phan anh, soi co khong bi bop thanh ban la
                    w = box[2] * rr.uniform(.30, .42); bx = (box[0] + rr.uniform(.08, .92 - w / box[2]) * box[2], box[1], w, box[3])
                rc = rr.uniform(*reach) * (.25 if core else 1)
                if i % 3 == 1 and kind != "seed": rc *= .4; p[:2] = c[:2] + (p[:2] - c[:2]) * .4      # canh dung o long khom: nhin tu tren khong thay lo rong
                if h > .28 and c[1] > 41 and not near(Vector((*p[:2], 0)), .45):  # ngon cao khong vuon ra loi di giua vuon
                    tip = lambda: near(Vector((*(p[:2] + out * rc * h + lean * h), 0)), .5)
                    if tip(): out = -out
                    if tip(): h = .27
                R[2 if h > .34 else 1].append((*p, *out, h, rc, *lean, wb * rr.uniform(.85, 1.15), wt * rr.uniform(.85, 1.15), *bx, rr.random() < .5, g[0][5], rr.normal(0, .08)))
        P = Parts()
        for rows, L in R.items():
            if not L: continue
            A = np.array(L, float); n = len(A)
            root, ot, h, rc, ln, wb, wt = A[:, :3], A[:, 3:5], A[:, 5], A[:, 6], A[:, 7:9], A[:, 9], A[:, 10]
            sd = np.stack((-ot[:, 1], ot[:, 0]), 1)
            u0, u1 = (A[:, 11] + 3) / 2048, (A[:, 11] + A[:, 13] - 3) / 2048; u0, u1 = np.where(A[:, 15] > 0, u1, u0), np.where(A[:, 15] > 0, u0, u1)
            v0, v1 = 1 - (A[:, 12] + A[:, 14] - 1) / 2048, 1 - (A[:, 12] + 3) / 2048
            V, N, U = np.empty((n, rows + 1, 3, 3)), np.empty((n, rows + 1, 3, 3)), np.empty((n, rows + 1, 3, 2))
            for i in range(rows + 1):
                t = i / rows
                w = (wb * (1 - t) + wt * t) * h
                for j in range(3):
                    k = j - 1
                    xy = root[:, :2] + ot * ((rc * h * t ** 1.45)[:, None] - (abs(k) * w * (.20 + .06 * t))[:, None]) + ln * (h * t ** 1.5)[:, None] + sd * ((k * w) + A[:, 17] * h * t * t)[:, None]
                    z = root[:, 2] + h * (t - .20 * rc * t * t) - abs(k) * h * .07 * t
                    V[:, i, j] = np.stack((xy[:, 0], xy[:, 1], z), 1)
                    q = np.concatenate((ot * (.42 * t + .10) + sd * (k * .22), np.full((n, 1), .85)), 1)
                    N[:, i, j] = q / np.linalg.norm(q, axis=1)[:, None]
                    U[:, i, j] = np.stack((u0 + (u1 - u0) * j / 2, v0 + (v1 - v0) * t), 1)
            Q = [((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)) for i in range(rows) for j in range(2)]
            one = np.array([[a * 3 + b for a, b in q] for q in Q])
            F = (one[None] + np.arange(n)[:, None, None] * (rows + 1) * 3).reshape(-1, 4)
            pk = lambda X: X.reshape(n, -1, X.shape[-1])[:, one.ravel()].reshape(-1, X.shape[-1])
            P.add(V.reshape(-1, 3), F.tolist(), pk(N), pk(U), np.repeat(A[:, 16].astype(np.int32), len(Q)))
            total += n
        for l in list(me.uv_layers)[1:]: me.uv_layers.remove(l)
        a = len(me.polygons); _rebuild(me, drop, P); n0 += int(drop.sum()); n1 += len(P.f)
        print("  GRASS %-26s tam %5d, khom %5d | mat %d -> %d" % (o.name, len(cards), len(G), a, len(me.polygons)))
    print("GRASS %d canh cong: %d -> %d mat, %.1fs" % (total, n0, n1, time.time() - t0))
