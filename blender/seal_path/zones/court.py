"""San da cu truoc nha nguyen: da vo du hinh lun trong lop dat co rom, khong hang loi, moi vien mot mau ban rieng.
  TerraceFlags      phien da, mat bac thang, da vo nam roi (mep mon, goc me; mau dinh "Col" = tung vien dam nhat + vet ban)
  TerraceSoilTurf   lop dat phu len khe va mep da
Dung bo so ngau nhien rieng R: sua san nay khong lam xe dich phan con lai cua map.
Va cham trong game: mot mat luoi tron (va_cham) phu tren ca san, nen chan nhan vat khong vap mep tung vien."""
from kit import *

R = random.Random("san da cu")
X0, X1, YA, YB = -12.8, 13.3, .30, 11.15         # vung san; YB: chan bac thang
CELL_ = .06                                      # o luoi ghi cao do mat da
NX, NY = int((X1 - X0) / CELL_) + 1, int((YB + 2.2 - YA) / CELL_) + 1
TOPZ = np.full((NX, NY), -9.0)                   # cao do mat da tai tung o
GAP = []                                         # diem tren khe da: noi co moc
U, G = R.uniform, R.gauss


def nz(x, y, z, s=1.0): return noise.noise(Vector((x * s, y * s, z * s)))


def patch(x, y):
    """>0: vat co, <0: mat lat."""
    return nz(x, y, 3, .42) - .10


# ------------------------------------------------------------------ vat lieu
def _maps():
    r = np.random.default_rng(77)
    f = np.fft.fftfreq(N) * N
    fx, fy = np.meshgrid(f, f)

    def ns(beta, lo, k=1.0):
        q = np.hypot(fx, fy * k)
        n = np.fft.ifft2(np.fft.fft2(r.standard_normal((N, N))) * np.where(q >= lo, np.maximum(q, 1) ** -beta, 0)).real
        a, b_ = np.percentile(n, (1, 99))
        return np.clip((n - a) / (b_ - a), 0, 1)

    bg, fn, mid = ns(1.7, 2), ns(.8, 14), ns(1.35, 5)
    lay = ns(1.9, 2) * 6 + mid * .7                                                       # da phien tach lop: bac thap cao thap
    step, fr = np.floor(lay), lay % 1
    lip = np.clip(1 - np.minimum(fr, 1 - fr) / .035, 0, 1)
    pit = np.clip((ns(1.0, 34) - .80) / .10, 0, 1)
    crk = np.clip(1 - np.abs(ns(1.5, 3) - .5) / .009, 0, 1) * np.clip(ns(1.6, 2) * 3 - 1.5, 0, 1)
    tone = np.random.default_rng(5).random(12)[step.astype(int) % 12]
    col = ramp(np.clip(bg * .3 + fn * .35 + tone * .35, 0, 1), (.130, .140, .150), (.365, .374, .380))
    dirt = np.clip(ns(1.5, 3) * 2.4 - 1.05, 0, 1)[..., None] * (.55 + .45 * fn[..., None])
    col = col * (1 - .65 * dirt) + np.array((.19, .16, .115)) * .65 * dirt
    lich = (np.clip((ns(1.2, 9) - .80) / .08, 0, 1) * np.clip(ns(1.7, 2) * 3 - 1.4, 0, 1))[..., None] * .55
    col = col * (1 - lich) + np.array((.33, .34, .285)) * lich
    col = col * (1 - .45 * pit - .6 * crk - .28 * lip)[..., None]
    slate = material("CourtOldSlate", np.clip(col, 0, 1), step / 6 * .55 + mid * .20 + fn * .16 - pit * .22 - crk * .5, 4.2, .80)

    # dat: dat nau, soi nho, rom kho vun
    h, c = bg * .30 + mid * .20 + fn * .16, ramp(fn * .55 + bg * .45, (.100, .088, .068), (.262, .228, .173))
    y, x = np.mgrid[0:N, 0:N]
    for _ in range(900):
        a = min(15, 2.5 / max(.05, r.random()) ** .6); cx, cy = r.integers(0, N, 2); m = int(a * 1.5) + 1
        iy, ix = np.mgrid[-m:m + 1, -m:m + 1]; t = r.random() * 3.1
        d = np.hypot((ix * math.cos(t) + iy * math.sin(t)) / a, (iy * math.cos(t) - ix * math.sin(t)) / (a * r.uniform(.55, .95)))
        k = d < 1; jy, jx = (iy[k] + cy) % N, (ix[k] + cx) % N
        h[jy, jx] += .05 + .30 * np.sqrt(1 - d[k] ** 2) * a / 15
        c[jy, jx] = np.array((.155, .16, .165)) * r.uniform(.6, 1.45) * (.5 + .5 * np.sqrt(1 - d[k] ** 2))[:, None]
    for _ in range(2600):
        L, t, cx, cy, b_ = r.uniform(18, 90), r.random() * 6.3, *r.random(2) * N, r.uniform(-.012, .012)
        s = np.arange(0, L, .5); a = t + b_ * s
        px, py = cx + np.cumsum(np.cos(a)) * .5, cy + np.cumsum(np.sin(a)) * .5
        w = np.array((.36, .295, .165)) * r.uniform(.45, 1.05)
        for o in ((0, 1) if r.random() < .5 else (0,)):
            jy, jx = (py + o).astype(int) % N, px.astype(int) % N
            c[jy, jx] = w; h[jy, jx] += .12
    soil = material("CourtSoil", np.clip(c, 0, 1), h, 4.0, .95)
    bare = slate.copy(); bare.name = "CourtSlateBare"                                     # khong nhan mau dinh: de terrace.py pha mau
    for m in (slate, soil):                                                               # nhan mau dinh "Col"
        nt = m.node_tree
        p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
        src = p.inputs["Base Color"].links[0].from_socket
        vc, mx = nt.nodes.new("ShaderNodeVertexColor"), nt.nodes.new("ShaderNodeMix")
        vc.layer_name = "Col"
        mx.data_type, mx.blend_type, mx.inputs[0].default_value = "RGBA", "MULTIPLY", 1
        nt.links.new(src, mx.inputs[6]); nt.links.new(vc.outputs[0], mx.inputs[7]); nt.links.new(mx.outputs[2], p.inputs["Base Color"])
        p.inputs["Specular IOR Level"].default_value = .35
    return slate, soil, bare


_s = _maps()
CSLATE, CSOIL = add("CSLATE", _s[0], 1.45), add("CSOIL", _s[1], 1.9)
CBARE = add("CBARE", _s[2], 1.6)
CLEAF = add("CLEAF", plant("PlantCourtLeaf", (.72, .70, .66)))      # la nam yen: khong dung chung vat lieu voi cay co gio (xem leaf_sides.py)


class Mesh_:
    """Luoi lien mat (dinh dung chung), uv theo goc, mau theo dinh."""

    def __init__(self): self.v, self.f, self.uv, self.c, self.m = [], [], [], [], []

    def finish(self, name, mats):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        for i in mats: me.materials.append(M[i])
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(self.uv, np.float32).ravel())
        c = np.ones((len(self.v), 4), np.float32); c[:, :3] = np.clip(self.c, 0, 1)
        me.color_attributes.new("Col", "FLOAT_COLOR", "POINT").data.foreach_set("color", c.ravel())
        me.polygons.foreach_set("use_smooth", [True] * len(self.f))
        me.update()
        return place(name, me, "Terrace")


# ------------------------------------------------------------------ lop dat
def base(x, y):
    """Mat nen truoc khi lat: tranh bac hut o mep nguong cua."""
    return H(x, max(y, .45))


def soil(x, y):
    """Do day lop dat so voi nen: cho day cho mong, loi di mon trung, chan bac thang va hai ben don cao."""
    s = .016 + .046 * nz(x, y, 11, .8) * (1 - .55 * math.exp(-(x / 1.5) ** 2)) + .026 * nz(x, y, 4, 2.3) + .030 * ss(-.05, .25, patch(x, y)) - .022 * math.exp(-(x / .9) ** 2) * ss(.6, 2, y)
    s += .06 * ss(10.3, 11.1, y) + .03 * ss(4, 9, abs(x))
    e = min(x - X0, X1 - x, YB - y + 1.1 * (1 - ss(2.5, 3.1, abs(x))))                    # hai ben cau thang: dat vuot xuong het
    return s * ss(.05, 1.1, e) * (.25 + .75 * ss(.3, 1.3, y)) - .06 * (1 - ss(0, .9, e)) - .035 * (1 - ss(.3, .5, y))


def ground(x, y): return base(x, y) + soil(x, y)


# ------------------------------------------------------------------ mot vien da
def tone():
    k = R.random()
    c = (.78, .86, 1.0) if k < .42 else (.92, .94, .95) if k < .72 else (1.0, .90, .74) if k < .90 else (.70, .82, .66)
    b_ = min(1, max(.48, math.exp(G(-.12, .28))))
    return np.array(c) * b_


def outline(P, st, soft):
    """Vien phien da: goc mon tron, canh gon, thinh thoang me mot mieng. P: da giac nguoc chieu kim dong ho."""
    if not st: return [p.copy() for p in P]                                               # manh vun: giu it dinh
    n, A = len(P), []
    for i in range(n):
        a, p, c = P[i - 1], P[i], P[(i + 1) % n]
        la, lc = (a - p).length, (c - p).length
        k = min(U(.05, .13) + (U(.08, .20) if R.random() < .3 else 0), .42 * la, .42 * lc) * soft
        u, w = p + (a - p) * (k / max(la, 1e-6)), p + (c - p) * (k / max(lc, 1e-6))
        A += [u, (u + w) * .28 + p * .44, w] if st < .2 else [u, w]                       # xa loi di: goc hai dinh
    B_ = []
    for i, p in enumerate(A):
        q = A[(i + 1) % len(A)]
        m = max(1, round((q - p).length / st))
        B_ += [p.lerp(q, j / m) for j in range(m)]
    bites = [(R.choice(B_), U(.05, .15), U(.02, .06)) for _ in range(R.choice((0, 0, 1, 1, 2)))]
    s, out = U(0, 99), []
    c = sum(B_, Vector((0, 0))) / len(B_)
    for p in B_:
        d = (c - p); L = max(d.length, 1e-6)
        a = .020 * nz(p.x, p.y, s, 5) + .012 * nz(p.x, p.y, s, 13) + sum(h * math.exp(-((p - q).length / w) ** 2) for q, w, h in bites)
        out.append(p + d * (min(a, .3 * L) / L))
    return out


def flag(q, P, top, tilt_=(0, 0), thick=.13, col=None, st=.13, soft=1.0, wear=1.0, own=None, deep=False):
    """P: da giac (toa do that), top: cao do mat tren tai tam. Mep bo tron bang ba vong dinh, mat trung nhe, bam ban theo cho thap."""
    O = outline(P, st, soft)
    k = [a.x * b_.y - b_.x * a.y for a, b_ in zip(O, O[1:] + O[:1])]
    c = sum(((a + b_) * w_ for a, b_, w_ in zip(O, O[1:] + O[:1], k)), Vector((0, 0))) / (3 * sum(k)) if sum(k) > 1e-5 else sum(P, Vector((0, 0))) / len(P)
    O = [p - c for p in O]
    n, col = len(O), tone() if col is None else col
    size = min(max(p.length for p in O), 1)
    nr = []
    for i in range(n):
        t = O[(i + 1) % n] - O[i - 1]
        nr.append(Vector((t.y, -t.x)).normalized() if t.length > 1e-6 else O[i].normalized())
    w = min(.036, max(.007, size * U(.045, .095))) * wear
    hep = min(abs(a.x * b_.y - b_.x * a.y) / (b_ - a).length for a, b_ in zip(O, O[1:] + O[:1]) if (b_ - a).length > 1e-4)
    E_ = [min(w, .42 * hep)] * n                                                          # vat vao bao nhieu tai tung dinh: cho hep, goc nhon thi it lai
    for _ in range(6):
        Q = [p - d * e for p, d, e in zip(O, nr, E_)]
        lon = [i for i in range(n) if (Q[(i + 1) % n] - Q[i]).dot(O[(i + 1) % n] - O[i]) < .12 * (O[(i + 1) % n] - O[i]).length_squared]
        if not lon: break
        for i in lon: E_[i] *= .5; E_[(i + 1) % n] *= .5
    s, side = U(0, 99), Vector((G(0, 1), G(0, 1))).normalized()
    flake = U(.008, .022) if R.random() < .4 else 0                                       # mot goc mat da bi tach lop
    spots = Matrix.Rotation(tilt_[0], 3, "X") @ Matrix.Rotation(tilt_[1], 3, "Y")
    k0, off, ang = len(q.v), (U(0, 9), U(0, 9)), U(0, math.tau)
    ca, sa, T = math.cos(ang), math.sin(ang), 1.45
    uv, rows = [], []

    def vert(p, z, shade, ext=0.0, d=None):
        w_ = spots @ Vector((p.x, p.y, z))
        x, y, zz = c.x + w_.x, c.y + w_.y, top + w_.z
        a = p + (d * ext if d else Vector((0, 0)))
        uv.append(((a.x * ca - a.y * sa) / T + off[0], (a.x * sa + a.y * ca) / T + off[1]))
        g = own if own is not None else ground(x, y)
        low = 1 - ss(-.01, .055, zz - g)                                                  # sat dat: bam dat nau
        spot = ss(.05, .5, nz(x, y, s, 2.6) + .35 * nz(x, y, s, 8)) * .6
        moss = ss(.18, .55, nz(x, y, 31, 1.1)) * (.35 + .65 * low) * .75
        t = np.array(col) * (.86 + .28 * nz(x, y, s, 4)) * shade
        t = t * (1 - .75 * max(low * .8, spot)) + np.array((.70, .57, .40)) * shade * .75 * max(low * .8, spot) * .72
        t = t * (1 - moss) + np.array((.46, .56, .27)) * shade * moss
        q.v.append((x, y, zz)); q.c.append(tuple(t)); rows[-1].append(len(q.v) - 1)
        return x, y, zz

    def bump(p): return .012 * nz(p.x, p.y, s, 3.2) + .006 * nz(p.x, p.y, s, 9) - flake * ss(.02, .06, p.dot(side) - size * .22) - .010 * size * (1 - min(1, p.length / size) ** 2)
    ring = [(0, -thick, .22, thick), (0, -w * 1.05, .52, w), (.30, -w * .38, .82, .3 * w), (1, 0, .97, 0)]
    if not st or st >= .2: ring.pop(2)
    for e, z, sh, ext in ring:
        rows.append([])
        for p, d, e_ in zip(O, nr, E_):
            a = p - d * (e * e_)
            vert(a, z * (1 + .35 * nz(p.x, p.y, s + 5, 7) if e or ext else 1) + (bump(a) if z > -thick else 0), sh, ext, d)
    big_ = size > .24 and st and st < .2
    if big_:
        rows.append([])
        for p in O: a = p * .52; vert(a, bump(a), 1.0)
    rows.append([]); m = vert(Vector((0, 0)), bump(Vector((0, 0))), 1.0)
    F = []
    for a, b_ in zip(rows, rows[1:]):
        if len(b_) == 1: F += [(a[i], a[(i + 1) % n], b_[0]) for i in range(n)]
        else: F += [(a[i], a[(i + 1) % n], b_[(i + 1) % n], b_[i]) for i in range(n)]
    if deep: F.append(tuple(reversed(rows[0])))
    for f in F: q.f.append(f); q.uv += [uv[i - k0] for i in f]
    # ghi cao do mat da
    pts = np.array([q.v[i][:2] for i in rows[1]])
    lo, hi = pts.min(0), pts.max(0)
    i0, i1 = max(0, int((lo[0] - X0) / CELL_)), min(NX - 1, int((hi[0] - X0) / CELL_) + 1)
    j0, j1 = max(0, int((lo[1] - YA) / CELL_)), min(NY - 1, int((hi[1] - YA) / CELL_) + 1)
    if i1 >= i0 and j1 >= j0:
        gx, gy = np.meshgrid(X0 + np.arange(i0, i1 + 1) * CELL_, YA + np.arange(j0, j1 + 1) * CELL_, indexing="ij")
        ins = np.zeros(gx.shape, bool)
        for (ax, ay), (bx, by) in zip(pts, np.roll(pts, -1, 0)):
            if ay != by: ins ^= ((ay > gy) != (by > gy)) & (gx < (bx - ax) * (gy - ay) / (by - ay) + ax)
        nrm = spots @ Vector((0, 0, 1))
        z = top - (nrm.x * (gx - c.x) + nrm.y * (gy - c.y)) / max(nrm.z, .3)
        t = TOPZ[i0:i1 + 1, j0:j1 + 1]; t[ins] = np.maximum(t[ins], z[ins])
    return m


def cell(x, y): return min(NX - 1, max(0, round((x - X0) / CELL_))), min(NY - 1, max(0, round((y - YA) / CELL_)))


def surf(x, y):
    """Cao do mat san that: da hoac dat, cai nao cao hon."""
    return max(ground(x, y), TOPZ[cell(x, y)])


def on_stone(x, y): return X0 < x < X1 and YA < y < YB and TOPZ[cell(x, y)] > ground(x, y) + .012


def free(x, y):
    """Dua diem nam tren da ra khe gan nhat: co chi moc tu khe."""
    return min(GAP, key=lambda p: (p[0] - x) ** 2 + (p[1] - y) ** 2) if GAP and on_stone(x, y) else (x, y)


def clip(P, p, n):
    """Cat da giac bang nua mat phang (x - p).n <= 0."""
    out = []
    for a, b_ in zip(P, P[1:] + P[:1]):
        da, db = (a - p).dot(n), (b_ - p).dot(n)
        if da <= 0: out.append(a)
        if (da < 0) != (db < 0) and abs(da - db) > 1e-9: out.append(a.lerp(b_, da / (da - db)))
    return out


def area(P): return abs(sum(a.x * b_.y - b_.x * a.y for a, b_ in zip(P, P[1:] + P[:1]))) / 2


def box_poly(x, y, w, L, deg, j=.05):
    a = math.radians(deg); u, v = Vector((math.cos(a), math.sin(a))), Vector((-math.sin(a), math.cos(a)))
    return [Vector((x, y)) + u * (i * w / 2 + G(0, j) * w) + v * (k * L / 2 + G(0, j) * w * 1.6) for i, k in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


# ------------------------------------------------------------------ dung san
def paving(q):
    # tam da rai ngau nhien, khoang cach thay doi: cho da lon, cho vo vun
    S, grid = [], {}
    for _ in range(26000):
        x, y = U(X0 + .5, X1 - .5), U(.42, YB + .1)
        r = .30 + .34 * ss(-.35, .45, nz(x, y, 21, .55)) + .10 * ss(3, 7, abs(x))
        g = (int(x // .8), int(y // .8))
        if any((x - a) ** 2 + (y - b_) ** 2 < (.5 * (r + c)) ** 2 for i in (-1, 0, 1) for j in (-1, 0, 1) for a, b_, c in grid.get((g[0] + i, g[1] + j), ())): continue
        grid.setdefault(g, []).append((x, y, r)); S.append((x, y, r))
    for x, y, r in S:
        p, pt = Vector((x, y)), patch(x, y)
        near_, path = [], abs(x) < 1.25
        keep = .96 if path else .84 - .03 * abs(x)
        if pt > 0 and abs(x) > .9: keep *= .22
        keep *= .30 + .70 * ss(.5, 1.9, y + .5 * nz(x, y, 8, 1.4))                       # sat cua: gan nhu chi con dat
        if R.random() > keep: continue
        g = (int(x // .8), int(y // .8))
        for i in (-2, -1, 0, 1, 2):
            for j in (-2, -1, 0, 1, 2): near_ += [Vector(s[:2]) for s in grid.get((g[0] + i, g[1] + j), ()) if s[:2] != (x, y)]
        P = [p + Vector(a) for a in ((-.7, -.7), (.7, -.7), (.7, .7), (-.7, .7))]
        gap = .010 + .050 * R.random() ** 1.7 + .02 * ss(-.2, .3, nz(x, y, 14, .9))
        for s in sorted(near_, key=lambda s: (s - p).length):
            d = s - p
            P = clip(P, p + d * .5 - d.normalized() * gap, d.normalized())
        if len(P) < 3 or area(P) < .012: continue
        if min(a.y for a in P) < YA + .04 or max(a.y for a in P) > YB: P = clip(clip(P, Vector((0, YA + .04)), Vector((0, -1))), Vector((0, YB)), Vector((0, 1)))
        if len(P) < 3 or area(P) < .012: continue
        for a, b_ in zip(P, P[1:] + P[:1]): GAP.append(tuple((a + b_) / 2 + (((a + b_) / 2 - p).normalized() * gap)))
        rot = G(0, 5 if path else 9)                                                      # xo lech khoi cho cu
        c = sum(P, Vector((0, 0))) / len(P); m = Matrix.Rotation(math.radians(rot), 2)
        P = [c + m @ (a - c) for a in P]
        parts = [P]
        if area(P) > .16 and R.random() < .42:                                            # nut lam doi, lam ba
            for _ in range(R.choice((1, 1, 2))):
                P = parts.pop(max(range(len(parts)), key=lambda i: area(parts[i]))); c = sum(P, Vector((0, 0))) / len(P)
                a = U(0, math.pi); d = Vector((math.cos(a), math.sin(a))); o, e = c + d * G(0, .06), U(.004, .016)
                parts += [k for k in (clip(P, o - d * e, d), clip(P, o + d * e, -d)) if len(k) >= 3 and area(k) > .006]
        z0 = base(x, y) + .052 + .040 * nz(x, y, 17, .5) - .018 * math.exp(-(x / .8) ** 2) + R.triangular(-.036, .046, .010) - .03 * ss(-.05, .2, pt)
        lift = not path and R.random() < .13
        t0 = [math.radians(G(0, 6.5 if lift else 1.5 if path else 2.6)) for _ in (0, 1)]
        col = tone()
        for P in parts:
            t = [a + math.radians(G(0, 1.0 if path else 2.0)) * (len(parts) > 1) for a in t0]
            if path: t = [max(-.055, min(.055, a)) for a in t]
            c = sum(P, Vector((0, 0))) / len(P)
            flag(q, P, z0 + (G(0, .010) if len(parts) > 1 else 0) + (.03 if lift else 0), t, max(U(.10, .16), z0 + .08 - min(ground(k.x, k.y) for k in P) + (.09 if lift else .02)), col * U(.88, 1.08), .17 if abs(x) < 3.6 else .26, U(.5, 1.1), U(.7, 1.25))
    return len(S)


def long_slabs(q):
    """Phien dai do nghieng ben phai (anh 4) va hai dong phien roi ben trai: nam ngon ngang, cai gay doi, cai chong len nhau."""
    for k in range(5):
        y = 3.4 + .55 * k + U(0, .7)
        while y < 10.5 - .35 * k:
            L, x = U(.9, 2.5), 3.15 + .56 * k + .10 * (8 - y) + G(0, .15)
            if R.random() < .86:
                w, d, z = U(.36, .60), G(-5, 8), surf(x, y + L / 2) + U(.03, .09)
                if L > 1.6 and R.random() < .55:                                           # gay doi, hai nua lech nhau
                    f = U(.35, .65)
                    for s, l_, dd in ((-1, L * f, 0), (1, L * (1 - f), G(0, 7))):
                        flag(q, box_poly(x + (0 if s < 0 else G(0, .06)), y + (l_ / 2 if s < 0 else L - l_ / 2 + .03), w, l_, d + dd), z + G(0, .02), (math.radians(G(0, 4)) - s * .05, math.radians(G(0, 4))), U(.09, .15), None, .15, .9, 1.1, deep=True)
                else: flag(q, box_poly(x, y + L / 2, w, L, d), z, (math.radians(G(0, 2.5)), math.radians(G(0, 4))), U(.09, .16), None, .15, .9, 1.1, deep=True)
            y += L * U(.75, 1.15)
    for x, y, dz, w, L, rz, rx, ry in ((3.3, 6.0, .16, .42, 2.3, -24, 4, 8), (4.4, 7.4, .20, .46, 2.6, 15, 6, -9), (5.2, 5.2, .22, .5, 2.1, -33, 8, 7), (2.75, 8.9, .13, .4, 1.7, 21, 4, 6),
                                       (-3.5, 9.0, .13, .5, 1.8, 62, 3, 6), (-4.6, 8.2, .16, .55, 2.0, 84, 5, -5), (-3.1, 7.5, .10, .45, 1.5, 43, 3, 5), (-5.6, 6.4, .15, .5, 2.0, 28, 6, 7), (-2.6, 4.4, .06, .5, .9, 12, 3, -4), (2.5, 4.0, .07, .45, 1.1, -18, -3, 4)):
        flag(q, box_poly(x, y, w, L, rz, .09), surf(x, y) + dz * .8, (math.radians(rx), math.radians(ry)), U(.09, .13), None, .15, 1, 1.1, deep=True)
    for i in range(11):
        x, y = -3.1 - .42 * i + G(0, .16), 9.9 - .15 * i + G(0, .14)
        flag(q, box_poly(x, y, U(.45, .7), U(.7, 1.25), 90 + G(12, 16), .08), surf(x, y) + U(.02, .11), (math.radians(G(0, 4)), math.radians(G(0, 4))), U(.12, .24), None, .15, 1, 1.2, deep=True)


def shards(q):
    """Manh vo nam roi: tum quanh da vo, chan bac thang, mep loi di."""
    n = 0
    while n < 330:
        x, y = (G(0, 3.4), U(.8, 11)) if R.random() < .6 else (R.choice((-1, 1)) * U(1.2, 7), R.choice((U(8.8, 11), U(2, 9))))
        if not X0 + .6 < x < X1 - .6 or nz(x, y, 41, 1.3) < -.05: continue
        s = min(.26, .045 + .05 * R.expovariate(1)) * (.7 if abs(x) < 1.1 else 1.25)
        k = R.choice((4, 5, 5, 6)); a0 = U(0, 6)
        P = [Vector((x, y)) + Vector((math.cos(a0 + i * math.tau / k + G(0, .2)), math.sin(a0 + i * math.tau / k + G(0, .2)) * U(.55, .95))) * s * U(.7, 1.15) for i in range(k)]
        if area(P) < 1e-3 or sum(a.x * b_.y - b_.x * a.y for a, b_ in zip(P, P[1:] + P[:1])) < 0: continue
        th = s * U(.3, .75); z = [surf(a.x, a.y) for a in P] + [surf(x, y)]
        if max(z) - min(z) > th * .6: continue                                            # nua tren da nua ngoai khong: se lo lung
        if on_stone(x, y) and R.random() < .75: continue                                  # it manh nam giua mat da: trong nhu cuc u
        flag(q, P, min(z) + th * U(.55, .95), (math.radians(G(0, 7)), math.radians(G(0, 7))), th * 1.25, None, 0, 1, 1.6, deep=True)
        n += 1


def treads(q, half, y0, tread, deck, n=6):
    """Mat bac thang: tung phien mon trung o giua, mep truoc me, dai ngan khong deu."""
    for i in range(n):
        z1, x, y = deck * (i + 1) / n - (.015 if i == n - 1 else 0), -half - .05 + G(0, .05), y0 + tread * i
        while x < half:
            L = min(U(.45, 1.45), half + .05 - x + .02)
            if L < .22: break
            if not (R.random() < .05 and abs(x + L / 2) > .9):
                P = [Vector((x + L * a + .006 * s, y + b_ + G(0, .012))) for a, b_, s in ((0, -.06 + U(0, .09), 1), (U(.2, .4), -.06 + U(0, .06), 0), (U(.6, .8), -.06 + U(0, .06), 0), (1, -.06 + U(0, .09), -1), (1, .43, -1), (0, .43, 1))]
                flag(q, P, z1 + G(-.004, .008) - .012 * math.exp(-((x + L / 2) / .9) ** 2), (math.radians(G(0, .9)), math.radians(G(0, .8))), .105, None, .13, .45, .42, own=z1 - .16)
            x += L


def soil_mesh():
    q, st = Mesh_(), .27
    xs, ys = np.arange(X0, X1 + st / 2, st), np.append(np.arange(YA, YB, st), YB)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            x_, y_ = float(x) + (nz(x, y, 1, 3) * .06 if 0 < i < len(xs) - 1 else 0), float(y) + (nz(x, y, 2, 3) * .06 if 0 < j < len(ys) - 1 else 0)
            rim = i in (0, len(xs) - 1) or j == 0 or (j == len(ys) - 1 and abs(x_) > 2.72)
            q.v.append((x_, y_, ground(x_, y_) - (.25 if rim else 0)))
            t = .80 + .30 * nz(x_, y_, 6, .9) + .16 * nz(x_, y_, 9, 3)
            g = ss(.1, .5, nz(x_, y_, 31, 1.1)) * .5
            q.c.append(tuple(np.array((1, .96, .88)) * t * (1 - g) + np.array((.62, .74, .38)) * t * g))
    n = len(ys)
    A = [(0, len(xs), n)]
    k0, xs, ys = len(q.v), np.linspace(-1.92, 1.92, 25), np.linspace(-.95, 1.05, 16)       # dat vuong len nguong cua, mep lom chom
    for x in xs:
        for y in ys:
            x, y = float(x), float(y); e = min(1.92 - abs(x), y + .95, (1.05 - y) * .8)
            z = .010 + .022 * nz(x, y, 61, 1.7) + .012 * nz(x, y, 62, 5) - .034 * ss(.25, -.75, y) + .014 * ss(.6, 1.7, abs(x))
            t = ss(.20, .55, y); z = z * (1 - t) + (ground(x, y) + .014 + .016 * nz(x, y, 62, 4)) * t - .06 * (1 - ss(0, .32, e))
            q.v.append((x, y, z)); q.c.append(tuple(np.array((1, .95, .86)) * (.72 + .3 * nz(x, y, 6, 2))))
    A.append((k0, len(xs), len(ys)))
    for k0, m, n in A:
      for i in range(m - 1):
        for j in range(n - 1):
            f = tuple(k0 + k for k in (i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1))
            q.f.append(f); q.uv += [(q.v[k][0] / 1.9, q.v[k][1] / 1.9) for k in f]
    return q.finish("TerraceSoilTurf", [CSOIL])


def walk_mesh(name, half, y0, tread, deck):
    """Mat luoi tron cho nhan vat dung len: cao do da va dat, lam muot; bac thang la khoi phang."""
    st = .24
    xs, ys = np.arange(X0, X1 + st / 2, st), np.append(np.arange(YA, YB, st), YB)
    Z = np.array([[max(ground(x, y), float(np.max(TOPZ[max(0, cell(x, y)[0] - 1):cell(x, y)[0] + 2, max(0, cell(x, y)[1] - 1):cell(x, y)[1] + 2]))) for y in ys] for x in xs])
    for _ in range(2):
        for a in (0, 1):
            E_ = np.concatenate([np.take(Z, [0], a), Z, np.take(Z, [-1], a)], a); n = Z.shape[a]
            Z = (np.take(E_, range(n), a) + 2 * Z + np.take(E_, range(2, n + 2), a)) / 4
    V = [(float(x), float(y), float(Z[i, j])) for i, x in enumerate(xs) for j, y in enumerate(ys)]
    n = len(ys); F = [(i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1) for i in range(len(xs) - 1) for j in range(n - 1)]
    for i in range(6):
        k, z1, a, b_ = len(V), deck * (i + 1) / 6 - (.015 if i == 5 else 0), y0 + tread * i - .04, y0 + 6 * tread
        V += [(x, y, z) for z in (z1 - .3, z1) for x, y in ((-half - .05, a), (half + .05, a), (half + .05, b_), (-half - .05, b_))]
        F += [tuple(k + e for e in f) for f in ((4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (3, 2, 1, 0))]
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F); me.update()
    return me


def leaves():
    """La kho nam bet trong khe, chan bac thang, nguong cua."""
    q = B()
    for _ in range(420):
        x, y = (G(0, 4.2), U(.5, 11.0)) if R.random() < .7 else (U(-3, 3), U(10.3, 11.05))
        if not X0 + 1 < x < X1 - 1 or nz(x, y, 51, .9) < -.12: continue
        if R.random() < .7: x, y = free(x, y)
        a = U(0, math.tau)
        leaf(q, (x, y, surf(x, y) + U(.012, .030)), (math.cos(a), math.sin(a), G(.02, .10)), U(.05, .10), .05, R.choice((OCHRE, RUST, RUST, OLIVE)))
    q.m = [CLEAF] * len(q.m)
    return q


def build(half, y0, tread, deck):
    GAP.clear(); TOPZ.fill(-9)
    q = Mesh_()
    paving(q); long_slabs(q); shards(q)
    treads(q, half, y0, tread, deck)
    o = q.finish("TerraceFlags", [CSLATE])
    soil_mesh()
    o["va_cham"] = walk_mesh("VaCham_TerraceFlags", half, y0, tread, deck)
    print("COURT %d mat, %d dinh da" % (len(q.f), len(q.v)))
