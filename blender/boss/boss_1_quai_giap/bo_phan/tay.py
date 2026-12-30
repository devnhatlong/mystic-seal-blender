from bo_dung import *
"""tay: cac canh tay ghep dai (r1, r2 nam dao; l1 cam khien; l2 cam dao gay) va 4 tay nho c1-c4 duoi bung. Tac bang SDF."""
from concurrent.futures import ThreadPoolExecutor
reset()
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
NHANH = "--nhanh" in ARGS                                   # chi dung hinh, khong nuong
CHON = [a for a in ARGS if a in ARM] or ["r1", "r2", "l1", "l2", "c1", "c2", "c3", "c4"]
F = np.float32
nm = lambda v: np.asarray(v, float) / (np.linalg.norm(v) + 1e-12)
vg = lambda v, a: np.asarray(v, float) - np.asarray(a, float) * (np.asarray(v, float) @ np.asarray(a, float))       # bo thanh phan theo a


# ================================================================== may tac SDF
def con(a, b, ra, rb):
    a, b = np.asarray(a, F), np.asarray(b, F); d = b - a; dd = d @ d + 1e-12

    def f(P): q = P - a; h = np.clip(q @ d / dd, 0, 1); q = q - h[:, None] * d; return np.sqrt(np.einsum("ij,ij->i", q, q)) - (ra + (rb - ra) * h)
    return f


def chuoi(C, r, n=None, det=1.):
    """Day hinh non noi tiep qua C, ban kinh r; n, det: det xuong (0..1) theo huong n."""
    C = np.asarray(C, F); r = np.broadcast_to(np.asarray(r, F), len(C)); n = None if n is None else np.asarray(nm(n), F)

    def f(P):
        D = None; X = C
        if n is not None: P = P + (P @ n)[:, None] * n * F(1 / det - 1); X = C + (C @ n)[:, None] * n * F(1 / det - 1)
        for a, b, ra, rb in zip(X, X[1:], r, r[1:]):
            d = b - a; q = P - a; h = np.clip(q @ d / (d @ d + F(1e-12)), 0, 1); q = q - h[:, None] * d; e = np.sqrt(np.einsum("ij,ij->i", q, q)) - (ra + (rb - ra) * h); D = e if D is None else np.minimum(D, e)
        return D * F(det)
    return f


def day(C, r, m=14, **k):
    """chuoi nhung noi muot (spline) thanh m diem."""
    r = np.broadcast_to(np.asarray(r, float), len(C)); return chuoi(spline(C, m), np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(r)), r), **k)


def bau(c, r, R=None):
    """Khoi bau duc; R: 3 cot = 3 truc."""
    c, r = np.asarray(c, F), np.asarray(r, F); R = np.eye(3, dtype=F) if R is None else np.asarray(R, F)

    def f(P):
        q = (P - c) @ R; a = np.sqrt(((q / r) ** 2).sum(1)); b = np.sqrt(((q / r ** 2) ** 2).sum(1)) + F(1e-9); return a * (a - 1) / b
    return f


def truc3(x, y):
    """Ma tran 3 cot truc giao: cot 0 = x, cot 1 gan y nhat."""
    x = nm(x); y = nm(vg(y, x)); return np.stack([x, y, np.cross(x, y)], 1)


class Hinh:
    """Chuong trinh SDF: hop muot / khoet muot theo thu tu."""
    def __init__(s): s.op = []
    def them(s, f, k=.01): s.op.append((f, k, 0)); return s
    def khoet(s, f, k=.004): s.op.append((f, k, 1)); return s

    @staticmethod
    def gop(d, x, k, op):
        if op: h = np.maximum(k - np.abs(d + x), 0) / k; return np.maximum(d, -x) + h * h * k * F(.25)
        h = np.maximum(k - np.abs(d - x), 0) / k; return np.minimum(d, x) - h * h * k * F(.25)

    def __call__(s, P):
        P = np.asarray(P, F); d = np.full(len(P), F(9))
        for f, k, op in s.op: d = s.gop(d, f(P), k(P) if callable(k) else F(k), op)
        return d

    def khoi(s, P, M):
        """P (nb, m, 3), M[j]: khoi nao can tinh phep j."""
        nb, m = P.shape[:2]; d = np.full((nb, m), F(9))
        for (f, k, op), i in zip(s.op, M):
            if i.any(): Q = P[i].reshape(-1, 3); kk = k(Q).reshape(-1, m) if callable(k) else F(k); d[i] = s.gop(d[i], f(Q).reshape(-1, m), kk, op)
        return d


_CB = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])


def boc(H, lo, hi, vox, ten, vung=None):
    """Boc luoi be mat (surface nets) cua H trong hop lo..hi. vung(P) >= 0: giu lai."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); bs = 8 * vox; n = np.ceil((hi - lo) / bs).astype(int) + 1; h = .87 * bs
    I = np.stack(np.meshgrid(*[np.arange(x) for x in n], indexing="ij"), -1).reshape(-1, 3); C = (lo + (I + .5) * bs).astype(F)
    if vung is not None: q = vung(C) > -h; I, C = I[q], C[q]
    # tam khoi: loc hai buoc cho nhanh
    X = np.stack(list(EX.map(lambda o: o[0](C), H.op))); d = np.full(len(C), F(9)); KM = np.array([.02 if callable(k) else k for _, k, _ in H.op], F)
    for x, (f, k, op) in zip(X, H.op): d = Hinh.gop(d, x, F(.02) if callable(k) else F(k), op)
    q = np.abs(d) < h * 2.; I, C, X = I[q], C[q], X[:, q]; M = X < (h * 1.6 + KM * 1.5 + .004)[:, None]
    g = np.arange(9); L = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    lam = lambda a: H.khoi((lo + (I[a, None] * 8 + L[None]) * vox).astype(F), M[:, a]); D = np.concatenate(list(EX.map(lam, [slice(a, a + 120) for a in range(0, len(I), 120)]))).reshape(-1, 9, 9, 9)
    D = np.where(np.abs(D) < 1e-7, F(1e-7), D); s = D < 0; cnt = sum(s[:, a:8 + a, b:8 + b, c:8 + c].astype(np.int8) for a, b, c in _CB); w = np.nonzero((cnt > 0) & (cnt < 8)); w = np.stack(w, 1)
    dim = n * 8 + 2; gid = lambda G: (G[..., 0] * dim[1] + G[..., 1]) * dim[2] + G[..., 2]
    V = np.zeros((len(w), 3)); c = np.zeros(len(w)); at = lambda o: D[w[:, 0], w[:, 1] + o[0], w[:, 2] + o[1], w[:, 3] + o[2]]
    for a in _CB:
        for ax in range(3):
            if a[ax]: continue
            b = a.copy(); b[ax] = 1; p, r = at(a), at(b); m = (p < 0) != (r < 0); t = np.where(m, p / np.where(m, p - r, 1), 0); V += np.where(m[:, None], a + t[:, None] * (b - a), 0); c += m
    G = I[w[:, 0]] * 8 + w[:, 1:]; V = lo + (G + V / c[:, None]) * vox; ids = gid(G); o = np.argsort(ids); ids, V = ids[o], V[o]; Q = []
    for ax in range(3):
        u, v = (ax + 1) % 3, (ax + 2) % 3; e = [slice(0, 8)] * 3; e2 = list(e); e2[ax] = slice(1, 9); s0, s1 = s[(slice(None), *e)], s[(slice(None), *e2)]; z = np.stack(np.nonzero(s0 != s1), 1); g0 = I[z[:, 0]] * 8 + z[:, 1:]; ins = s0[tuple(z.T)]
        f = []
        for du, dv in ((-1, -1), (0, -1), (0, 0), (-1, 0)): x = g0.copy(); x[:, u] += du; x[:, v] += dv; f.append(gid(x))
        f = np.stack(f, 1); f = np.where(ins[:, None], f, f[:, ::-1]); j = np.searchsorted(ids, f).clip(0, len(ids) - 1); Q.append(j[(ids[j] == f).all(1)])
    Q = np.concatenate(Q)
    if vung is not None: k = vung(V) >= 0; Q = Q[k[Q].all(1)]
    return luoi(ten, V, Q)


def luoi(ten, V, Q):
    """Luoi tu mang dinh va mat 4 goc (nhanh)."""
    u, j = np.unique(Q, return_inverse=True); V, Q = V[u], j.reshape(Q.shape); me = bpy.data.meshes.new(ten); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.astype(F).ravel()); me.loops.add(Q.size); me.loops.foreach_set("vertex_index", Q.astype(np.int32).ravel())
    me.polygons.add(len(Q)); me.polygons.foreach_set("loop_start", np.arange(0, Q.size, Q.shape[1], dtype=np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(Q), bool)); me.update(calc_edges=True); me.validate()
    o = bpy.data.objects.new(ten, me); bpy.context.scene.collection.objects.link(o); return o


EX = ThreadPoolExecutor(5)


def chia(f):
    """Chay ham nhieu theo tung khuc tren nhieu luong."""
    def g(P, *a, **k):
        P = np.asarray(P, float); q = list(EX.map(lambda x: f(x, *a, **k), np.array_split(P, max(1, len(P) // 6000)))); return np.concatenate(q) if not isinstance(q[0], tuple) else tuple(np.concatenate(x) for x in zip(*q))
    return g


fbm, ridged, cells = chia(fbm), chia(ridged), chia(cells)


def chieu(H, goc, huong, xa=.2, it=14, chim=0.):
    """Ban tia tu ngoai vao: diem tren be mat H nhin tu goc theo huong."""
    goc, huong = np.broadcast_arrays(np.asarray(goc, float), np.asarray(huong, float)); huong = huong / np.linalg.norm(huong, axis=1)[:, None]; P = goc + huong * xa
    for _ in range(it): P = P - huong * H(P)[:, None]
    return P - huong * chim


# ================================================================== ban tay (toa do rieng: x = phia ngon cai, y = phia dau ngon, z = long ban tay; don vi met, co nguoi that)
NGON = {"tro": ((.0258, .088, -.002), (.046, .027, .023), (.0104, .0095, .0084, .0074)), "giua": ((.0060, .092, -.005), (.051, .031, .024), (.0106, .0097, .0086, .0076)),
        "nhan": ((-.0136, .087, -.004), (.047, .029, .023), (.0101, .0092, .0081, .0071)), "ut": ((-.0312, .078, -.0005), (.037, .021, .021), (.0092, .0082, .0072, .0063))}


class BanTay:
    def __init__(s, goc, x, y, z, S, ky=1., kd=1., kg=1.):
        s.goc, s.x, s.y, s.z, s.S, s.ky, s.kd, s.kg = np.asarray(goc, float), nm(x), nm(y), nm(z), S, ky, kd, kg; s.R = np.stack([s.x, s.y, s.z], 1); s.ngon = {}; s.can = None

    def w(s, p): p = np.asarray(p, float) * (1, s.ky, 1); return s.goc + s.S * (p @ s.R.T)
    def h(s, v): return nm(np.asarray(v, float) @ s.R.T)                         # huong
    def rieng(s, P): return (P - s.goc) @ s.R / s.S

    def tha(s, goc_gap, xoe, cai):
        """Ban tay tha long. goc_gap {ngon: 3 goc do}, xoe {ngon: do}, cai: 4 khop ngon cai + huong mong."""
        for k, (m, L, r) in NGON.items():
            a = np.radians(xoe[k]); y = np.array([np.sin(a), np.cos(a), 0]); t = 0; J = [s.w(m)]; D = []
            for g, l in zip(goc_gap[k], L): t += np.radians(g); J.append(J[-1] + s.S * s.kd * l * (np.cos(t) * y + np.sin(t) * np.array([0, 0, 1])) @ s.R.T); D.append((np.sin(t) * y - np.cos(t) * np.array([0, 0, 1])) @ s.R.T)
            s.ngon[k] = (np.array(J), np.array(D), np.array(r) * s.S * s.kg)
        s._cai([s.w(p) for p in cai[:4]], s.h(cai[4]))

    def nam(s, g, truc, rc, mem=.6):
        """Nam quanh thanh tron truc qua g, ban kinh rc."""
        for k, (m, L, r) in NGON.items():
            r = np.array(r) * s.S * s.kg; n = nm(s.x * (1 - mem) + truc * mem); J = [s.w(m)]; D = []; c = g + truc * (((J[0] - g) @ n) / (truc @ n)); p = nm(vg(s.y, n)); q = np.cross(n, p); q = q if q @ s.z > 0 else -q
            for i, l in enumerate(L):
                R = rc + r[i + 1] * (.93, .97, 1.)[i]; a = J[-1] - c; a = np.array([a @ p, a @ q]); ro = np.linalg.norm(a); t = math.atan2(a[1], a[0]) + math.acos(min(1, R / max(ro, R))); d = -math.sin(t) * p + math.cos(t) * q
                if ro < R: J[-1] = c + (J[-1] - c) * R / ro
                J.append(J[-1] + d * l * s.S * s.kd); D.append(math.cos(t) * p + math.sin(t) * q)
            s.ngon[k] = (np.array(J), np.array(D), r)
        p = nm(vg(s.y, truc)); q = nm(vg(s.z, truc)); a1, a2 = ((s.ngon[k][0][1:3].mean(0) - g) @ truc for k in ("tro", "giua")); u = s.S / 2.1
        X = lambda a, P, Q: g + truc * a + p * P * u + q * Q * u
        s.can = (g, truc, rc, p, q)
        s._cai([s.w((.022, .016, .008)), X(a1 + .040 * u, -.052, .004), X(a1 + .024 * u, -.040, .062), X((a1 + a2) / 2 + .004 * u, .016, .079)], q * .9 - p * .3)

    def _cai(s, J, mong):
        J = np.array(J); L = np.array((.046, .036, .030)) * s.S; g, e = J[0].copy(), J[3].copy()                         # keo khop ngon cai ve do dai that (FABRIK)
        for _ in range(30 if s.can else 0):
            J[3] = e
            for i in (2, 1, 0): J[i] = J[i + 1] + nm(J[i] - J[i + 1]) * L[i]
            J[0] = g
            for i in (0, 1, 2): J[i + 1] = J[i] + nm(J[i + 1] - J[i]) * L[i]
        T = [nm(b - a) for a, b in zip(J, J[1:])]; s.ngon["cai"] = (J, np.array([nm(vg(mong, t)) for t in T]), np.array([.0125, .0112, .0102, .0082]) * s.S * s.kg)

    def dung(s, H, vuot=0., mong=1.):
        """Them ban tay vao H. vuot > 0: vuot nhon dai vuot (nguoi that)."""
        S = s.S; w = s.w; g = s.kg; co = {"tro": (.016, .018, -.003), "giua": (.0055, .019, -.005), "nhan": (-.0055, .018, -.005), "ut": (-.0155, .016, -.002)}
        H.them(bau(w((0, .012, -.0005)), np.array([.0265, .024, .0165]) * S * g, s.R), .014 * S)
        for k, c in co.items(): H.them(chuoi([w(c), (w(c) + s.ngon[k][0][0]) / 2 + s.z * .001 * S, s.ngon[k][0][0]], np.array([.0095, .0084, .0092]) * S * g), .009 * S)      # xuong ban
        H.them(bau(w((-.002, .052, .0015)), np.array([.031, .040, .0112]) * S * g, s.R), .010 * S)
        c = s.ngon["cai"][0]; H.them(bau((w((.017, .030, .008)) * .5 + (c[0] * .35 + c[1] * .65) * .5), np.array([.0135, .030, .0130]) * S * g, truc3(s.z, c[1] - c[0])[:, [2, 1, 0]]), .012 * S)      # u ngon cai
        H.them(bau(w((-.0215, .034, .0075)), np.array([.0115, .029, .0118]) * S * g, s.R), .010 * S)                      # u ngon ut
        H.them(bau(w((.024, .052, .0015)), np.array([.0085, .025, .0065]) * S * g, s.R), .009 * S)                         # co ke ngon cai
        K = ["tro", "giua", "nhan", "ut"]; s.gan = []
        for a, b in zip(K, K[1:]):                                                                                        # mang ke ngon
            A, B = s.ngon[a], s.ngon[b]; d = nm(nm(A[0][1] - A[0][0]) + nm(B[0][1] - B[0][0])); m = (A[0][0] + B[0][0]) / 2 + d * .012 * S; H.them(bau(m, np.array([.0095, .013, .0068]) * S * g, truc3(B[0][0] - A[0][0], d)), .007 * S)
        for k in K: x, y, z = NGON[k][0]; H.them(bau(w((x, y - .006, .0062)), np.array([.0095, .0150, .0072]) * S * g, s.R), .010 * S)
        for Q, e in ((((-.034, .062), (-.012, .066), (.008, .074), (.018, .086)), .0005), (((.027, .067), (.010, .061), (-.010, .049), (-.025, .036)), .0004), (((.024, .070), (.008, .056), (.001, .036), (.004, .012)), .0007)):
            C = np.array([w((x, y, 0)) for x, y in spline([(*q, 0) for q in Q], 9)[:, :2]]); G = Hinh(); G.op = list(H.op); H.khoet(chuoi(chieu(G, C, np.repeat(s.z[None], 9, 0), .05 * S), e * S * np.array([.2, .7, 1, 1, 1, 1, 1, .7, .2])), .0026 * S)
        for i, k in enumerate(K):                                                                                         # gan duoi mu tay
            J, D, r = s.ngon[k]; e = J[0] + (D[0] * .5 - s.z * .5) * r[0] * 1.02; C = [w((.003 - .004 * i, .000, -.0158)), w((np.array(co[k]) * .45 + np.array(NGON[k][0]) * .55) * (1, 1, 0) + (0, 0, -.0118)), e]; s.gan.append(spline(C, 8)); H.them(day(C, np.array([.0017, .0017, .0020]) * S, 9), .0060 * S)
        for k, (J, D, r) in s.ngon.items():
            f = Hinh(); L = np.linalg.norm(np.diff(J, axis=0), axis=1); T = np.diff(J, axis=0) / L[:, None]; cai = k == "cai"; O = s.ngon[k]
            for i in range(3):
                a, b = J[i], J[i + 1]; ra, rb = r[i], r[i + 1]
                if cai and i == 0: f.them(con(a, b, ra, rb), .004 * S); continue
                m = min(ra, rb) * .95; f.them(chuoi([a, a * .7 + b * .3, a * .3 + b * .7, b], [ra * (.92 if i or cai else .86), m * 1.01, m, rb * .92]), .004 * S)                # than dot (gay)
                f.them(bau((a + b) / 2 - D[i] * m * .26, (m * .96, L[i] * .38, m * .90), truc3(np.cross(D[i], T[i]), T[i])), .004 * S)                     # dem thit phia long
            for i in (0, 1, 2):                                                                                          # dau xuong khop
                if cai and i == 0: continue
                d = nm(D[i] + D[i - 1]) if i else nm(D[0] - s.z); t = nm(T[i] + T[i - 1]) if i else nm(T[0] + s.y); f.them(bau(J[i] + d * r[i] * (.10 if i else .02), np.array([1.0, 1.35, .93] if i else [.92, 1.5, .90]) * r[i], truc3(np.cross(d, t), t)), .006 * S)
            d, t, x = D[2], T[2], np.cross(D[2], T[2]); f.them(bau(J[3] - t * r[3] * .55 - d * r[3] * .12, np.array([1.02, 1.5, .92]) * r[3], truc3(x, t)), .004 * S)           # bup ngon
            if vuot: q = J[3]; C = [J[2] * .35 + q * .65 + d * r[3] * .35, q + d * r[3] * .3 + t * vuot * S * .35, q + t * vuot * S * .75 - d * vuot * S * .12, q + t * vuot * S - d * vuot * S * .42]; v = day(C, np.array([.85, .72, .42, .06]) * r[3], 10); f.them(v, .0012 * S); s.ngon[k] = (*O, v)
            else:
                R = truc3(x, t); c = J[3] - t * r[3] * .15 + d * r[3] * .60; e = np.array([.80, 1.12 * mong, .42]) * r[3]; f.khoet(bau(c + d * r[3] * .08, e * (1.13, 1.10, 1.02), R), .0010 * S); v = bau(c, e, R); f.them(v, .0005 * S); s.ngon[k] = (*O, v)
            k0, k1, j0, ro = F(.0012 * S), F(.0085 * S), J[0], r[0]
            H.them(f, .005 * S if cai else lambda P, j0=j0, ro=ro: k0 + (k1 - k0) * ss(ro * 2.8, ro * 1.2, np.linalg.norm(P - j0, axis=1)).astype(F))
        return s


# ================================================================== canh tay
KIEU = {  # q: do to ngang, S: co ban tay
    "r1": dict(q=1.46, S=2.50), "r2": dict(q=1.40, S=2.50), "l1": dict(q=1.42, S=2.50), "l2": dict(q=1.50, S=2.44),
    "c1": dict(q=.98, S=1.36), "c2": dict(q=.76, S=1.22), "c3": dict(q=.70, S=1.20), "c4": dict(q=.74, S=1.26)}
_g = lambda *a: dict(zip(("tro", "giua", "nhan", "ut"), a))
CAI_THA = ((.022, .016, .008), (.041, .050, .017), (.049, .083, .024), (.049, .110, .029), (.80, 0, -.60))
THA = {"l2": (_g((10, 24, 14), (17, 30, 18), (24, 35, 20), (30, 34, 18)), _g(8.5, 1.5, -4.5, -11), CAI_THA),
       "c1": (_g((4, 42, 30), (14, 38, 28), (22, 46, 26), (12, 44, 30)), _g(11, 2, -6, -17), ((.022, .016, .008), (.047, .046, .020), (.062, .076, .030), (.062, .102, .042), (.80, 0, -.60))),
       "c2": (_g((0, 40, 34), (12, 52, 36), (24, 50, 32), (30, 40, 28)), _g(9, 1, -5, -13), ((.022, .016, .008), (.044, .046, .024), (.053, .076, .040), (.046, .100, .054), (.80, 0, -.60))),
       "c3": (_g((14, 30, 24), (8, 36, 30), (18, 44, 30), (26, 46, 26)), _g(10, 3, -5, -15), ((.022, .016, .008), (.045, .047, .018), (.058, .078, .026), (.060, .104, .034), (.80, 0, -.60))),
       "c4": (_g((20, 36, 26), (12, 34, 26), (6, 44, 32), (20, 50, 30)), _g(12, 2, -7, -18), ((.022, .016, .008), (.046, .046, .018), (.060, .076, .030), (.058, .100, .044), (.80, 0, -.60)))}
QUAY = {"l2": (-.38, -.92, 0), "c1": (-1, -.25, 0), "c2": (-.75, -.66, 0), "c3": (-.95, -.3, 0), "c4": (.9, -.42, 0)}       # phia ngon cai khi buong
TRUC = {"r1": nm(SWORD["r1"][1]), "r2": nm(SWORD["r2"][1]), "l1": nm((-.035, .049, 1.)), "l2": nm(SWORD["l2"][1])}                                  # truc tay nam, huong ve phia ngon cai
KY, QY, QZ = 1.05, .076 * 1.05, .0225


def dat_nam(k, S):
    """Tim the ban tay nam: truc dung SWORD / tay khien, co tay gan khop co tay nhat ma van tu nhien. Tra ve goc co tay, x, y, z, diem nam."""
    A, E, W, G = (np.array(p) for p in ARM[k]); l = nm(W - E); s = TRUC[k]; sg = 1 if k[0] == "r" else -1; e1 = nm(np.cross(s, (0, 0, 1) if abs(s[2]) < .9 else (1, 0, 0))); e2 = np.cross(s, e1); T = []
    for sh in np.arange(-.05, .001, .01) if k != "l1" else (0.,):
        for be in np.radians(np.arange(0, 52, 3)):
            for ro in np.linspace(0, 2 * np.pi, 181):
                p = np.cos(ro) * e1 + np.sin(ro) * e2; y = np.cos(be) * p + np.sin(be) * s; x = np.cos(be) * s - np.sin(be) * p; z = sg * np.cross(x, y); g = G + s * sh; Wp = g - S * (QY * y + QZ * z); m = nm(Wp - E)
                T.append(((np.linalg.norm(Wp - W) / .042) ** 2 + (np.degrees(be) / 40) ** 2 + (np.degrees(np.arctan2(m @ x, m @ y)) / 30) ** 2 + ((np.degrees(np.arctan2(m @ z, m @ y)) - 12) / 30) ** 2 + (sh / .05) ** 2, len(T), Wp, x, y, z, g, np.degrees(be)))
    t = min(T, key=lambda t: t[:2]); print("  nam %s: lech co tay %.3f, cheo %.0f do" % (k, np.linalg.norm(t[2] - W), t[7])); return t[2:7]


class Tay:
    def __init__(s, k):
        s.k = k; s.lon = k[0] != "c"; q, S = KIEU[k]["q"], KIEU[k]["S"]; s.q, s.S = q, S; A, E, W, G = (np.array(p) for p in ARM[k]); s.sg = sg = 1 if k[0] == "r" or k == "c4" else -1
        if k in TRUC: Wp, x, y, z, g = dat_nam(k, S); s.bt = BanTay(Wp, x, y, z, S, KY); s.bt.nam(g, TRUC[k], .0225)
        else:
            Wp = W; y = nm(G - W); x = nm(vg(QUAY[k], y)); z = sg * np.cross(x, y); s.bt = BanTay(Wp, x, y, z, S, 1.05, 1.03 if s.lon else 1.26, 1. if s.lon else .94); s.bt.tha(*THA[k])
        s.A, s.E, s.W = A, E, Wp; s.u, s.l = nm(E - A), nm(Wp - E); s.Lu, s.Ll = np.linalg.norm(E - A), np.linalg.norm(Wp - E)
        truoc = (0, -1, 0); d = 0. if s.lon else .3; s.f = nm(vg(s.l, s.u) + d * vg(truoc, s.u)); s.lat = sg * np.cross(s.u, s.f)                       # canh tay tren: f = mat truoc (bap tay), lat = mat ngoai
        s.fe = nm(vg(-s.u, s.l) + d * vg(truoc, s.l)); s.le = sg * np.cross(s.l, s.fe); R = nm(vg(x, s.l)); s.tau = math.atan2(R @ s.fe, R @ s.le); s.o = nm(s.u - s.l - (s.f if not s.lon else 0) * .4)
        s.H = Hinh(); s.xay()

    def du(s, t, a, off): a = np.radians(a); return s.A + s.u * s.Lu * t + (np.cos(a) * s.lat + np.sin(a) * s.f) * off * s.q

    def khung(s, t):
        """R (phia quay / ngon cai), P (phia long) tai vi tri t tren cang tay, co xoan."""
        a = s.tau * ss(.05, .95, t); a = np.asarray(a)[..., None]; return np.cos(a) * s.le + np.sin(a) * s.fe, np.cos(a) * s.fe - np.sin(a) * s.le

    def dl(s, t, a, off): R, P = s.khung(t); a = np.radians(a); return s.E + s.l * s.Ll * t + (np.cos(a) * R + np.sin(a) * P) * off * s.q

    def xay(s):
        H, q, D, L = s.H, s.q, s.du, s.dl; kq = q * (1 if s.lon else 1.9); r = lambda *a: np.array(a) * q
        # --- canh tay tren
        H.them(day([D(0, 0, 0), D(.33, 90, .002), D(.66, 90, .004), D(1, 0, 0)], r(.062, .052, .043, .045)), .01)
        H.them(day([D(-.02, 20, .03), D(.14, 10, .040), D(.32, 15, .030), D(.46, 20, .016)], r(.050, .052, .034, .012)), .014 * kq)                       # delta
        H.them(day([D(.16, 95, .012), D(.36, 92, .034), D(.56, 88, .044), D(.74, 86, .036), D(.93, 88, .020)], r(.015, .031, .041, .031, .010)), .011 * q)    # bap tay
        H.them(day([D(.40, 70, .030), D(.58, 62, .044), D(.76, 66, .034)], r(.012, .026, .012)), .010 * kq)
        H.them(day([D(.10, 250, .026), D(.32, 242, .038), D(.52, 246, .040), D(.72, 256, .032), D(.95, 268, .034)], r(.022, .035, .036, .022, .013)), .010 * q)    # tam dau
        H.them(day([D(.16, 305, .026), D(.38, 312, .042), D(.56, 308, .040), D(.76, 290, .032)], r(.016, .032, .029, .010)), .009 * kq)
        H.them(day([D(.50, 20, .024), D(.70, 14, .036), D(.90, 18, .030), D(1.0, 40, .02)], r(.012, .023, .020, .014)), .012 * kq)                                   # co canh tay
        # --- khuyu nhon xuong
        H.them(bau(D(.985, 0, .042), r(.021, .026, .021), truc3(s.lat, s.u)), .014 * kq); H.them(bau(D(.975, 180, .047), r(.022, .024, .020), truc3(s.lat, s.u)), .014 * kq)
        c0 = s.E + s.o * .062 * q; st = L(.985, 205, .040)
        H.them(day([c0 - s.u * .02 * q, c0, s.E - s.fe * .040 * q + s.l * .075 * q, s.E * .66 + st * .34 - s.fe * .026 * q, s.E * .33 + st * .67 - s.fe * .010 * q, st], r(.015, .0175, .0195, .0155, .0125, .0145)), .011 * kq)      # xuong tru
        H.them(chuoi([D(.80, 270, .024), c0 - s.u * .01 * q], r(.020, .013)), .016 * kq)                                                                                  # gan tam dau
        # --- cang tay
        H.them(day([L(0, 0, 0), L(.2, 0, .003), L(.5, 0, .004), L(.8, 0, .002), L(1., 0, 0)], r(.043, .043, .034, .029, .031)), .014 * kq)
        H.them(day([L(.05, 0, .034), L(.3, 0, .024), L(.65, 0, .024), L(.93, 0, .030), L(1.01, 0, .031)], r(.022, .020, .019, .022, .023)), .012 * kq)                      # xuong quay
        H.them(day([D(.84, 16, .030), D(.98, 30, .046), L(.10, 38, .053), L(.24, 28, .048), L(.42, 14, .038), L(.66, 4, .032)], r(.010, .022, .030, .026, .016, .007)), .011 * kq)      # co canh tay quay
        H.them(day([L(.00, 160, .040), L(.12, 138, .046), L(.28, 124, .042), L(.46, 112, .034), L(.62, 104, .030)], r(.018, .034, .033, .021, .009)), .011 * kq)                     # co gap
        H.them(day([L(.02, 215, .034), L(.16, 190, .046), L(.36, 184, .040), L(.60, 182, .034), L(.95, 170, .034)], r(.014, .024, .021, .012, .007)), .009 * kq)
        H.them(day([L(.01, -28, .040), L(.13, -46, .048), L(.28, -62, .044), L(.46, -76, .034), L(.64, -84, .028)], r(.016, .029, .028, .017, .008)), .010 * kq)                     # co duoi
        H.them(day([L(.52, -30, .034), L(.70, -34, .034), L(.86, -14, .036)], r(.007, .013, .006)), .008 * kq)
        for a, a1, r0 in ((74, 66, .0052), (92, 90, .0058), (116, 116, .0048)): H.them(day([L(.52, a, .034), L(.72, a, .0315), L(.90, a1, .0325), L(1.02, a1, .034)], r(.004, r0, r0, .003)), .006 * q)     # gan gap co tay
        H.them(bau(st + s.l * .004 * q, r(.0175, .022, .0165), truc3(s.le, s.l)), .010 * kq); H.them(bau(L(.985, 8, .046), r(.0135, .022, .016), truc3(s.fe, s.l)), .011 * kq)              # mom tram
        s.vuot = .034 if not s.lon else 0.; s.bt.dung(H, s.vuot, 1.05); s.goc = Hinh(); s.goc.op = list(H.op)
        # --- tinh mach noi: ve tren be mat roi nhap vao
        rg = random.Random(sum(map(ord, s.k))); s.mach = []; X = lambda t, a: chieu(s.goc, s.E + s.l * s.Ll * t[:, None], np.cos(a)[:, None] * s.khung(t)[0] + np.sin(a)[:, None] * s.khung(t)[1], .095 * q, chim=.0016 * q)
        for t0, t1, a0, a1, r0 in ((.10, .97, 55, -8, .0042), (.16, .60, 150, 172, .0036), (.42, .96, 20, -60, .0034), (.30, .62, 58, 118, .0030), (.58, .93, 118, 75, .0028), (.24, .52, -20, -70, .0028), (.62, .98, -8, -100, .0030)):
            t = np.linspace(t0, t1, 13); a = np.radians(np.linspace(a0, a1, 13) + np.convolve([rg.uniform(-26, 26) for _ in range(15)], (.25, .5, .25), "valid")); s._mach(X(t, a), r0)
        t = np.linspace(.42, .80, 10); a = np.radians(np.linspace(48, 78, 10) + np.convolve([rg.uniform(-22, 22) for _ in range(12)], (.25, .5, .25), "valid")); s.mach.append((chieu(s.goc, s.A + s.u * s.Lu * t[:, None], np.cos(a)[:, None] * s.lat + np.sin(a)[:, None] * s.f, .095 * q), .0040))
        b = s.bt
        for Q in (((.012, .002), (.016, .030), (.004, .050), (.016, .078)), ((-.016, .004), (-.010, .034), (.004, .050)), ((-.010, .034), (-.020, .055), (-.024, .078)), ((.016, .030), (.026, .046), (.032, .066))):
            C = spline([(x + rg.uniform(-.002, .002), y, 0) for x, y in Q], 9); C = np.array([b.w(p) for p in C]); s.mach.append((chieu(s.goc, C, np.repeat(-b.z[None], 9, 0), .05 * s.S, chim=.0006 * s.S), .00140 * s.S / q))
        for C, r0 in s.mach: n = len(C); H.them(chuoi(C, r0 * q * np.interp(np.linspace(0, 1, n), (0, .15, .8, 1), (.5, 1, .9, .35))), .0035 * q)

    def _mach(s, C, r0):
        """Nhan duong tinh mach cang tay, bo doan bac cau sang bap tay o ne khuyu."""
        k = (seg_dist(C, s.A, s.E) > .090 * s.q) & (np.linalg.norm(C - s.E - s.l * ((C - s.E) @ s.l)[:, None], axis=1) < .078 * s.q); i = np.nonzero(k)[0]
        if len(i) > 5 and i[-1] - i[0] == len(i) - 1: s.mach.append((C[i], r0))

    def hop(s):
        P = [s.A, s.E, s.W] + [j for v in s.bt.ngon.values() for j in v[0]]; return np.min(P, 0) - .125 * max(s.q, .6), np.max(P, 0) + .125 * max(s.q, .6)

    def luoi_cao(s):
        """Hai manh chi tiet cao: canh tay (o to) va ban tay (o nho), chong nhau o co tay."""
        m = .02 * s.S; y = s.bt.y; lo, hi = s.hop(); J = np.concatenate([v[0] for v in s.bt.ngon.values()] + [[s.W - y * m * 2]]); r = .034 * s.S
        a = boc(s.H, lo, hi, (.0045 if s.lon else .0034), "hi_%s_canh" % s.k, lambda P: m - (P - s.W) @ y); b = boc(s.H, J.min(0) - r, J.max(0) + r, (.0024 if s.lon else .00145), "hi_%s_ban" % s.k, lambda P: (P - s.W) @ y + m * .2); return a, b


# ================================================================== chi tiet be mat va mau (tinh theo dinh)
def cong(o, lan=2):
    """Do cong tung dinh (1/m, duong = loi)."""
    P, N = verts(o), normals(o); e = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", e); a, b = e.reshape(-1, 2).T; d = P[b] - P[a]; L2 = (d * d).sum(1); L2 = L2 + np.median(L2) * .25; n = len(P); c = np.bincount(a, minlength=n) + np.bincount(b, minlength=n) + 1e-9
    k = -2 * (np.bincount(a, (N[a] * d).sum(1) / L2, n) - np.bincount(b, (N[b] * d).sum(1) / L2, n)) / c
    k = np.clip(k, *np.percentile(k, (1, 99)) * np.array(1.5))
    for _ in range(lan): k = (k + (np.bincount(a, k[b], n) + np.bincount(b, k[a], n)) / c) / 2
    return k


def mix(a, b, t): return a + (np.asarray(b) - a) * np.clip(t, 0, 1)[:, None]


def toa_do(t, P):
    """Vi tri tren canh tay: doc bap tay (m tu vai), doc cang tay (0..1), dang o cang tay?, goc quanh bap tay, goc quanh cang tay."""
    a, b = (P - t.A) @ t.u, (P - t.E) @ t.l; cang = seg_dist(P, t.E, t.W + t.l * .3) < seg_dist(P, t.A, t.E); tl = b / t.Ll; R, Q = t.khung(tl)
    return a, tl, cang, np.arctan2((P - t.A) @ t.f, (P - t.A) @ t.lat), np.arctan2(((P - t.E) * Q).sum(1), ((P - t.E) * R).sum(1))


def ngon_gan(t, P):
    """Ngon tay gan nhat: (ten so, dot, khoang cach, cac toa do doc theo khop)."""
    best = np.full(len(P), 9.); iN = np.full(len(P), -1); iD = np.zeros(len(P), int)
    for j, (J, D, r, _) in enumerate(t.bt.ngon.values()):
        for i in range(3):
            d = con(J[i], J[i + 1], r[i], r[i + 1])(P.astype(F)); m = d < best; best = np.where(m, d, best); iN[m] = j; iD[m] = i
    return iN, iD, best


def khac(t, o, ban):
    """Day be mat: tho co, seo ghep, nep nhan khuyu va khop ngon. Tra ve cac mat na de to mau."""
    P, N = verts(o), normals(o); q, S = t.q, t.S; a, tl, cang, gu, gl = toa_do(t, P); M = {}; h = fbm(P, 11, 3, seed=3) * .0030 * q; y = (P - t.W) @ t.bt.y / S
    tay_ = ss(.03, -.03, y)                                                                          # 1 o cang tay, 0 o ban tay
    Q = np.where(cang[:, None], np.stack([tl * t.Ll * 1.9, np.cos(gl) * 1.7, np.sin(gl) * 1.7], 1), np.stack([a * 1.9 + 7, np.cos(gu) * 1.7, np.sin(gu) * 1.7], 1))
    h += (ridged(Q, 1.5, 2, .45, seed=5) - .45) * .0034 * q * tay_ * ss(-.35, .35, fbm(P, 5, 2, seed=6)) * np.where(cang, ss(.02, .2, tl), 1)                                   # tho co doc
    c0 = t.E + t.o * .055 * q; k = np.exp(-(np.linalg.norm(P - c0, axis=1) / (.085 * q)) ** 2) * ss(.0, .5, N @ t.o); w = (P - t.E) @ nm(t.u + t.l); h -= k * (.5 + .5 * np.cos(w / (.0115 * q) * 6.28 / 2 + fbm(P, 30, 2, seed=8) * 5)) * .0028 * q; M["khuyu"] = k
    trong = np.exp(-(((P - t.E) @ nm(t.u + t.l) + fbm(P, 20, 2, seed=4) * .02) / (.007 * q)) ** 2) * ss(.1, .6, -N @ t.o); h -= trong * .004 * q
    s = a - t.ts * t.Lu + fbm(np.stack([np.cos(gu), np.sin(gu), gu * 0], 1), 1.6, 3, seed=11) * .022 * q; v = (~cang) * (.75 + .5 * fbm(P, 28, 2, seed=2)); L = .012 * q        # seo ghep
    moi = np.exp(-((s - 1.15 * L) / (.75 * L)) ** 2) + np.exp(-((s + 1.15 * L) / (.75 * L)) ** 2); h += v * (moi * (.0068 + .0020 * np.cos(gu * t.nkhau)) - np.exp(-(s / (.42 * L)) ** 2) * .0062) * q; M["seo"] = (~cang) * np.exp(-(s / (2.6 * L)) ** 2); M["ho"] = (~cang) * np.exp(-(s / (.5 * L)) ** 2); M["trong"] = (~cang) * ss(L, -L * 3, s)
    M["khop"] = np.zeros(len(P)); M["dau"] = M["khop"].copy(); M["mong"] = M["khop"].copy()
    if ban:
        iN, iD, d = ngon_gan(t, P)
        for j, (J, D, r, f) in enumerate(t.bt.ngon.values()):
            if t.vuot: M["mong"] = np.maximum(M["mong"], ss(.0012 * S, .0006 * S, f(P.astype(F))))
            m = np.nonzero((iN == j) & (d < .006 * S))[0]
            if not len(m): continue
            X, n = P[m], N[m]; T = np.diff(J, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; H = np.zeros(len(m)); nz = fbm(X, 90 / S * 2.4, 2, seed=20 + j)
            for i in (1, 2):
                z = nm(T[i] + T[i - 1]); dd = nm(D[i] + D[i - 1]); s_ = (X - J[i]) @ z / r[i]; g = np.exp(-(s_ / .95) ** 2) * (np.linalg.norm(X - J[i], axis=1) < r[i] * 2.4); lu = ss(.15, .7, n @ dd)
                H -= g * lu * (.5 + .5 * np.cos(s_ * 11 + nz * 4)) * .00062 * S; H -= (np.exp(-((s_ + nz * .1) / .10) ** 2) + .5 * np.exp(-((s_ - .35 + nz * .1) / .08) ** 2)) * g * ss(.1, .7, -n @ dd) * .00095 * S; M["khop"][m] = np.maximum(M["khop"][m], g * ss(-.2, .5, n @ dd))
            M["khop"][m] = np.maximum(M["khop"][m], np.exp(-(np.linalg.norm(X - J[0], axis=1) / (r[0] * 1.5)) ** 2) * ss(0, .5, -n @ t.bt.z)); M["dau"][m] = ss(.2, 1.1, ((X - J[1]) * T[1]).sum(1) / np.linalg.norm(J[3] - J[1])) * (iD[m] > 0)
            mo = ss(.0006 * S, .0002 * S, f(X.astype(F))) * (ss(-.1, .25, n @ D[2]) if not t.vuot else 1); M["mong"][m] = np.maximum(M["mong"][m], mo); h[m] = h[m] * (1 - mo) + H * (1 - mo)
    deform(o, lambda P, N: P + N * h[:, None]); return M


MAU = {  # nhat, tim xam
    "r1": ((.340, .294, .274), (.200, .152, .158)), "r2": ((.320, .280, .268), (.188, .146, .156)), "l1": ((.315, .268, .256), (.195, .142, .152)), "l2": ((.390, .336, .314), (.240, .180, .186)),
    "c1": ((.060, .051, .054), (.034, .028, .033)), "c2": ((.170, .128, .152), (.095, .068, .092)), "c3": ((.155, .125, .142), (.085, .066, .084)), "c4": ((.145, .130, .146), (.075, .067, .084))}


def to_mau(t, o, M, ban):
    P, N = verts(o), normals(o); q, S = t.q, t.S; nh, ti = (np.array(x) for x in MAU[t.k]); fb = ss(-.03, .04, (P - t.W) @ t.bt.y / S); K = cong(o, 9 if ban else 4) * (.055 * q * (1 - fb) + .018 * S * fb); a, tl, cang, gu, gl = toa_do(t, P); toi = 1. if t.lon else .18 if t.k == 'c1' else .36
    f1, f2, f3 = fbm(P, 7, 4, seed=31), fbm(P, 22, 4, seed=37), fbm(P, 60, 3, seed=41); c = mix(np.repeat(nh[None], len(P), 0), ti, .42 + f1 * .9 + f2 * .45); c = mix(c, nh * (.72, .82, .95), ss(.1, .6, fbm(P, 10, 3, seed=55)) * .5)          # vang xanh xam
    c = mix(c, ti * (.62, .55, .68), ss(-.1, -.95, N[:, 2]) * .55 * (.7 + f2))                                                          # mau don ve phia duoi
    c = mix(c, ti * (.78, .80, .92), fb * (.34 + f1 * .5) * t.lon)                                                                      # ban tay xam tim hon canh tay
    c = mix(c, nh * 1.18, ss(.5, 1.6, K) * .40); c = mix(c, ti * (.50, .42, .50), ss(-.1, -1.5, K) * .75)
    dm = np.min([chuoi(C, .0)(P.astype(F)) for C, _ in t.mach], 0); c = mix(c, nh * (.36, .37, .58), np.exp(-(dm / (.0062 * q)) ** 2) * (.50 + f2 * .5) * (1 - .75 * fb)); c = mix(c, ti * (.75, .62, .95), np.exp(-(dm / (.019 * q)) ** 2) * .30)
    ph, tm = np.array((.265, .110, .122)) * toi, np.array((.115, .046, .085)) * toi                                                      # hong, tim bam
    k = np.exp(-(np.linalg.norm(P - t.E - t.o * .03 * q, axis=1) / (.115 * q)) ** 2); c = mix(c, tm, ss(.35, .75, k * .75 + f2 * .7) * .62); c = mix(c, ph, ss(.3, .9, k + f3 * .5) * .46 * (N @ t.o > -.2)); c = mix(c, nh * (1.05, .85, .82), M["khuyu"] ** 2 * ss(.3, 1.6, K) * .5)
    for z, r, w in t.vet: d = np.linalg.norm(P - z, axis=1) / r + f3 * .7 + f2 * .5; c = mix(c, tm, ss(1.25, .35, d) * w); c = mix(c, tm * (.35, .3, .35), ss(.45, .1, d) * w)          # vet bam rai rac
    c = mix(c, ph * (1.0, .9, .95), M["khop"] * (.46 + f2 * .6)); c = mix(c, tm * (1.35, 1.35, 1.15), M["dau"] * .55 + M["dau"] * f2 * .4)
    xa = np.abs(cells(P * (1, 1, .35), 16, 7)[2] - .5); c = mix(c, ph * .55, ss(.12, .03, np.abs(ridged(P @ np.array([[.8, .3, .2], [-.3, .9, .1], [.1, .1, .25]]), 13, 1, seed=61) - .97)) * (xa > .40) * .5 * (1 - fb))            # vet xuoc
    c = mix(c, (.17 * toi, .030 * toi, .036 * toi), M["seo"] * (.85 + f2 * .6)); c = mix(c, np.array((.030, .010, .014)), M["ho"] * .95); c = mix(c, tm * (.85 if t.k == "l2" else .55), M["trong"] * .6)
    ban_ = np.array((.050, .042, .040)) * (toi * .7 + .3); c = mix(c, ban_, ss(-.6, -3.2, K) * (.62 - .34 * fb)); c = mix(c, ban_, ss(.12, .55, f1 * .5 + f3 * .7) * .22)
    mg = (.185, .145, .115) if t.lon else (.030, .024, .024); d_ = ss(-.3, .5, fbm(P, 45, 3, seed=71)); c = mix(c, np.array(mg)[None] * (.65 + .6 * d_[:, None]), M["mong"] * .94)
    paint(o, "mau", np.clip(c, .006, .8)); paint(o, "mong", M["mong"]); paint(o, "nham", np.clip(.60 + f2 * .16 - M["mong"] * .08 - M["seo"] * .20 + ss(-.4, -2, K) * .2 + (0 if t.lon else .05), .25, .95)); return o


def vl_da():
    n = Nut("Da"); b = n.attr_color("mau"); c = n.mix(b, n.ramp(n.noise(75, 5, .6), (.3, .62), (.7, 1.)), .55, "MULTIPLY"); c = n.mix(c, n.ramp(n.noise(330, 4, .6), (.35, .72), (.65, 1.)), .30, "MULTIPLY")
    v = n.voro(400, "DISTANCE_TO_EDGE"); h = n.math("ADD", n.math("MULTIPLY", n.math("MINIMUM", v, .22), 1.0), n.math("MULTIPLY", n.noise(170, 6, .62), 1.1)); h = n.mix(h, .5, n.math("MULTIPLY", n.attr("mong"), .93)); return n.xong(c, n.math("ADD", n.attr("nham"), n.math("MULTIPLY_ADD", n.noise(120), .22, -.11)), 0., h, .55, .0016)


# ================================================================== do deo: chi khau, day quan co tay, dai da, long xu
def vong(t, o_dau, s, n, nang, xoan=0.):
    """n diem quanh canh tay, om sat be mat, cach mat nang. o_dau 'u': bap tay tai s (0..1), 'l': cang tay; xoan: lech doc sau mot vong (m)."""
    g = np.linspace(0, 2 * np.pi, n, False); ax, L = ((t.u, t.Lu) if o_dau == "u" else (t.l, t.Ll)); goc = (t.A if o_dau == "u" else t.E) + ax * (s * L + xoan * g[:, None] / 6.2832)
    R, Q = (np.repeat(t.lat[None], n, 0), np.repeat(t.f[None], n, 0)) if o_dau == "u" else t.khung(np.full(n, s)); d = np.cos(g)[:, None] * R + np.sin(g)[:, None] * Q; P = chieu(t.H, goc, d, .17 * t.q); r = np.linalg.norm(P - goc, axis=1); return g, goc, d, r + nang


def khau(t):
    """Mui chi khau vat qua vet ghep."""
    rg = np.random.default_rng(len(t.k) + ord(t.k[1])); n = t.nkhau; g, goc, d, r = vong(t, "u", t.ts, n, 0); O = []; w = -fbm(np.stack([np.cos(g), np.sin(g), g * 0], 1), 1.6, 3, seed=11) * .022 * t.q
    for i in range(n):
        if rg.random() < .12: continue
        x = np.linspace(-1, 1, 9); L = .024 * t.q * rg.uniform(.85, 1.25); e = np.cross(t.u, d[i]) * rg.uniform(-.5, .5); S0 = chieu(t.H, goc[i] + t.u * w[i] + (t.u + e) * (x * L)[:, None], d[i], .095 * t.q)
        O.append(tube("khau", S0 + d[i] * (np.interp(np.abs(x), (0, .6, 1), (.0052, .0046, -.004)) * t.q)[:, None], .0024 * t.q, 7, mat=VLK["chi"]))
    return O


def quan_co_tay(t):
    """Ba vong day vai xanh den quan co tay r2, co nut va hai dau tua."""
    hi, lo = [], []; s0, rd = .845, .0225
    for j in range(3):
        def tam(n, s=s0 + j * .052): g, goc, d, r = vong(t, "l", s, n, 0.); r = (r + np.roll(r, 1) + np.roll(r, -1)) / 3; return goc + d * (r + rd * .62)[:, None] + t.l * (np.sin(g * 2 + j * 2.1) * .004 + np.cos(g + j) * .003)[:, None], g
        C, g = tam(14); C = np.vstack([C, C[:1]]); lo.append(tube("day%d" % j, C, rd * 1.03, 6, up=t.l, caps=False)); C, g = tam(72); C = np.vstack([C, C[:2]]); T, N, B = frames(C, t.l); u = np.arange(len(C)) / 72 * 2 * np.pi
        for m in range(3): p = u * 9 + m * 2.0944; hi.append(tube("soi", C + (np.cos(p)[:, None] * N + np.sin(p)[:, None] * B) * rd * .46, rd * .60, 12, up=t.l, caps=False, mat=VLK["day"]))
    g, goc, d, r = vong(t, "l", s0 + .052, 24, 0.); i = int(np.argmax(d @ np.array([-.55, -.8, 0]))); c = goc[i] + d[i] * (r[i] + rd * 1.5); R = truc3(t.l, np.cross(d[i], t.l)); hi.append(ellipsoid("nut", c, (rd * 1.9, rd * 1.35, rd * 1.05), VLK["day"], R, 32)); lo.append(ellipsoid("nut", c, (rd * 1.9, rd * 1.35, rd * 1.05), None, R, 8))
    for k, (dai, x) in enumerate(((.17, -.018), (.12, .016))):
        C = spline([c, c + d[i] * .022 + (x * .5, 0, -.03), c + d[i] * .018 + (x * 1.1, 0, -dai * .55), c + d[i] * .012 + (x * 1.4, 0, -dai)], 24); T, N, B = frames(C, t.l); u = np.linspace(0, 1, 24); w = np.interp(u, (0, .5, 1), (.7, .95, .55)) * rd * .62
        for m in range(2): p = u * 14 + m * np.pi; hi.append(tube("soi", C + (np.cos(p)[:, None] * N + np.sin(p)[:, None] * B) * (w * .5)[:, None], w * .62, 10, mat=VLK["day"]))
        lo.append(tube("tua", C[::5], np.interp(np.linspace(0, 1, 5), (0, .5, 1), (.7, .95, .62)) * rd * .64, 5))
    return hi, lo


def dai_da(t):
    """Dai da duoi khuyu l1: ban da om cang tay, khoa dong, duoi dai tho."""
    n = 96; s, w, day_ = .235, .040, .010; g, goc, d, r = vong(t, "l", s, n, 0.); r2 = [vong(t, "l", s + x / t.Ll, n, 0.)[3] for x in (-w, w)]; X = []
    muot = lambda r: np.mean([np.roll(r, i) for i in range(-4, 5)], 0)
    for x, e in ((-w, .002), (-w, .82), (-w * .86, 1), (-w * .5, 1.02), (0, 1.0), (w * .5, 1.02), (w * .86, 1), (w, .82), (w, .002)): R = np.maximum(muot(r2[0]) * max(-x / w, 0) + muot(r2[1]) * max(x / w, 0) + muot(r) * (1 - abs(x) / w), 0) + .0015; X.append(goc + t.l * x + d * (R + day_ * e)[:, None] + t.l * (np.sin(g * 2 + 1) * .008)[:, None])
    X = np.array(X); hi = subdiv(grid("da", X, VLK["da"], wrap=True), 2); f = lambda P, N: P + N * (fbm(P, 40, 4, seed=6) * .0022 - ridged(P, 34, 2, seed=9) ** 3 * .0016)[:, None]; deform(hi, f); lo = grid("da", X[[0, 1, 4, 7, 8]][:, ::6], None, wrap=True); HI, LO = [hi], [lo]
    i = int(np.argmax(d @ np.array([.75, -.6, 0]))); c = X[4, i]; T = nm(X[4, (i + 4) % n] - X[4, i - 4]); d = d.copy(); d[i] = nm(np.cross(T, t.l)) * np.sign(np.cross(T, t.l) @ d[i]); k = np.array([c + t.l * a * .046 + T * b * .028 + d[i] * (.0045 - .0015 * abs(b)) for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1), (-1, -1))]); k = np.concatenate([np.linspace(a, b, 6)[:-1] for a, b in zip(k, k[1:])] + [k[:1]])
    HI.append(tube("khoa", k, .0062, 12, up=d[i], caps=False, mat=VLK["dong"])); LO.append(tube("khoa", k[::5], .0068, 5, up=d[i], caps=False)); HI.append(tube("luoi", [c + d[i] * .006 - T * .030, c + d[i] * .009, c + d[i] * .006 + T * .033], .0042, 10, mat=VLK["dong"]))
    for m in range(26):                                                                                                                # duong chi hai mep
        for x in (2, 6): a = m * n // 26; q = X[x, [a, (a + 1) % n, (a + 2) % n]] + d[a] * .0012; HI.append(tube("chi", q, .0017, 6, mat=VLK["chi2"]))
    C = spline([c + T * .03 + d[i] * .004, c + T * .062 + d[i] * .016, c + T * .085 + d[i] * .010 + (0, 0, -.045), c + T * .080 + d[i] * .012 + (0, 0, -.115)], 14); W = np.interp(np.linspace(0, 1, 14), (0, .8, 1), (.026, .024, .010)); u = np.linspace(0, 1, 14)[:, None]; V = nm(t.l) * (1 - u) + np.cross(nm(d[i]), (0, 0, 1)) * u * (1 if np.cross(d[i], (0, 0, 1)) @ t.l >= 0 else -1); V /= np.linalg.norm(V, axis=1)[:, None]
    Y = np.stack([C - V * W[:, None], C + V * W[:, None]], 1); o = grid("duoi", np.stack([C + V * (W * x)[:, None] for x in np.linspace(-1, 1, 7)], 1), VLK["da"], thick=.006); o = subdiv(o, 2); deform(o, f); HI.append(o); LO.append(grid("duoi", Y[[0, 4, 8, 11, 13]], None, thick=.0065)); return HI, LO


def long_xu(t, so):
    """Long / dai da rach xu xi doc cang tay c1."""
    rg = np.random.default_rng(5); hi, lo = [], []
    for i in range(so):
        x = (i + rg.random()) / so; tl = -.45 + 1.36 * x; g = rg.uniform(0, 2 * np.pi)
        if tl < 0: goc = t.E + t.u * t.Lu * tl; d = np.cos(g) * t.lat + np.sin(g) * t.f
        else: R, Q = t.khung(tl); goc = t.E + t.l * t.Ll * tl; d = np.cos(g) * R + np.sin(g) * Q
        p = chieu(t.H, goc[None], d[None], .1)[0] - d * .010; L = rg.uniform(.085, .20) * (1.1 - .4 * max(tl, 0)); e = nm(np.cross(t.l, d)); m = nm(t.l * .55 + np.array((0, 0, -.45)) + d * rg.uniform(.10, .42) + e * rg.uniform(-.22, .22)); w = rg.uniform(.012, .024); ph = rg.uniform(0, 6)
        C = np.array([p, p + (d * .35 + m * .65) * L * .32, p + d * L * .13 + m * L * .62 + e * rg.uniform(-.012, .012), p + d * L * rg.uniform(0, .14) + m * L * .98 + e * rg.uniform(-.03, .03)]); C2 = spline(C, 16); u = np.linspace(0, 1, 16)
        lo.append(tube("long", spline(C, 4), np.stack([np.array([.9, 1, .70, .05]) * w, np.array([1, .8, .5, .08]) * w * .36], 1) * 1.16, 4, up=d, caps=False)); A = np.interp(u, (0, .35, .67, 1), (.9, 1, .70, .05)) * w
        hi.append(tube("long", C2, np.stack([A, A * .38], 1), 30, up=d, mat=VLK["long"], sec=lambda a, s, ph=ph: 1 + .20 * np.cos(a * 7 + ph + s * 3) + .12 * np.cos(a * 15 + s * 8)))
    return hi, lo


# ================================================================== it tam giac + UV theo mang
def nhan_mat(t, o):
    """Nhan mang UV cho tung mat: bap tay, cang tay, mu tay, long tay, moi ngon hai mang."""
    n = len(o.data.polygons); C = np.empty(n * 3, F); o.data.polygons.foreach_get("center", C); C = C.reshape(-1, 3).astype(float); N = np.empty(n * 3, F); o.data.polygons.foreach_get("normal", N); N = N.reshape(-1, 3)
    a, tl, cang, gu, gl = toa_do(t, C); y = (C - t.W) @ t.bt.y / t.S; ban = cang & (y > .004); L = np.where(ban, np.where(N @ t.bt.z < .05, 2, 3), np.where(cang, 1, 0)); iN, iD, d = ngon_gan(t, C); V = list(t.bt.ngon.values())
    for j, (J, D, r, _) in enumerate(V):
        T = nm(J[1] - J[0]); m = ban & (iN == j) & (d < .004 * t.S) & ((iD > 0) | ((C - J[0]) @ T > np.linalg.norm(J[1] - J[0]) * (.42 if j < 4 else .75))); dd = np.where(iD[:, None] == 0, D[0], np.where(iD[:, None] == 1, D[1], D[2])); L[m] = 4 + 2 * j + ((N * dd).sum(1)[m] < -.25)
    me = o.data; bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); ke = [[g.index for e in f.edges for g in e.link_faces if g != f] for f in bm.faces]
    for _ in range(3):                                                                                                                # lam muot ranh gioi
        L2 = L.copy()
        for i, k in enumerate(ke):
            u, c = np.unique(L[k], return_counts=True)
            if c.max() >= 2 and u[c.argmax()] != L[i]: L2[i] = u[c.argmax()]
        L = L2
    for _ in range(8):                                                                                                                # gop manh vun
        seen = np.zeros(n, bool); doi = 0
        for i in range(n):
            if seen[i]: continue
            st, comp = [i], []; seen[i] = True
            while st:
                x = st.pop(); comp.append(x)
                for g in ke[x]:
                    if not seen[g] and L[g] == L[i]: seen[g] = True; st.append(g)
            if len(comp) < 14:
                b = [L[g] for x in comp for g in ke[x] if L[g] != L[i]]
                if b: L[comp] = np.bincount(b).argmax(); doi += 1
        if not doi: break
    cat = np.where(L == 0, np.mod(gu - math.radians(200), 2 * np.pi), np.where(L == 1, np.mod(gl - math.radians(150), 2 * np.pi), 0))
    for e in bm.edges:
        if len(e.link_faces) == 2: i, j = (f.index for f in e.link_faces); e.seam = bool(L[i] != L[j] or abs(cat[i] - cat[j]) > np.pi)
    bm.to_mesh(me); bm.free(); return L


def trai(o, to=None):
    """Trai UV theo duong may (to = None: lay duong may tu UV co san cua ong / luoi) va can bang ti le. Chua xep."""
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    if not o.data.uv_layers: o.data.uv_layers.new(name="UVMap")
    o.data.uv_layers[0].name = "UVMap"; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); to is None and bpy.ops.uv.seams_from_islands(); bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.002)
    bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode="OBJECT"); return o


def chuan_mang(o):
    """Chot UV: mang nao van hong (lat, keo dan) thi trai phang tung mat; moi mang dua ve dung mot mat do diem anh."""
    bm = bmesh.new(); bm.from_mesh(o.data); uv = bm.loops.layers.uv.active; bm.faces.ensure_lookup_table(); seen = np.zeros(len(bm.faces), bool); hong = 0
    dt = lambda P: ((P[1:-1] - P[0])[:, 0] * (P[2:] - P[0])[:, 1] - (P[1:-1] - P[0])[:, 1] * (P[2:] - P[0])[:, 0]).sum() / 2
    for f0 in range(len(seen)):
        if seen[f0]: continue
        st, c = [f0], []; seen[f0] = True
        while st:
            x = st.pop(); c.append(x)
            for e in bm.faces[x].edges:
                for g in (() if e.seam else e.link_faces):
                    if not seen[g.index]: seen[g.index] = True; st.append(g.index)
        A = np.array([bm.faces[x].calc_area() for x in c]) + 1e-12; U = np.array([dt(np.array([l[uv].uv for l in bm.faces[x].loops])) for x in c]); k = np.abs(U) / A; k = k / (np.abs(U).sum() / A.sum() + 1e-30); w = A / A.sum()
        if w[U * np.sign(U.sum()) <= 0].sum() > .03 or (w * np.abs(np.log(np.maximum(k, 1e-4)))).sum() > .6 or k.max() > 40:
            hong += len(c)
            for n, x in enumerate(c):
                f = bm.faces[x]; Q = np.array([v.co for v in f.verts]); a = nm(Q[1] - Q[0]); b = np.cross(np.array(f.normal), a)
                for l, q in zip(f.loops, Q): l[uv].uv = ((q - Q[0]) @ a + n * .5, (q - Q[0]) @ b)                                    # tach roi de xep rieng
        else:
            z = math.sqrt(A.sum() / np.abs(U).sum())
            for x in c:
                for l in bm.faces[x].loops: l[uv].uv = l[uv].uv * z
    bm.to_mesh(o.data); bm.free(); hong and print("    trai tung mat", hong); return o


def sua_mang(o, vong=7):
    """Mang UV nao khong trai phang duoc (bi lat, keo dan qua muc, co lo) thi cat doi theo hai mat xa nhau nhat roi trai lai, lap den khi dat."""
    from collections import deque
    for lan in range(vong):
        bm = bmesh.new(); bm.from_mesh(o.data); uv = bm.loops.layers.uv.active; bm.faces.ensure_lookup_table(); A = np.array([f.calc_area() for f in bm.faces]) + 1e-12; dt = lambda f: (lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))(*(l[uv].uv for l in f.loops[:3])) / 2 * (len(f.verts) - 2); U = np.array([dt(f) for f in bm.faces]); k0 = np.median(np.abs(U) / A)
        ke = [[(e, g.index) for e in f.edges if not e.seam for g in e.link_faces if g != f] for f in bm.faces]; seen = np.zeros(len(A), bool); sua = 0

        def lan_ra(goc):
            """BFS tu mot hay nhieu mat goc: thu tu tham, nguon."""
            ng = {g: n for n, g in enumerate(goc)}; q = deque(goc)
            while q:
                x = q.popleft()
                for _, g in ke[x]:
                    if g not in ng: ng[g] = ng[x]; q.append(g)
            return ng
        for f0 in range(len(A)):
            if seen[f0]: continue
            c = np.array(list(lan_ra([f0]))); seen[c] = True; ra = np.abs(U[c]) / A[c] / k0; w = A[c] / A[c].sum(); lat = w[(U[c] * np.sign(U[c].sum())) < 0].sum()
            if len(c) < 3 or (lat < .015 and (w * np.abs(np.log(np.maximum(ra, 1e-4)))).sum() < .45 and ra.max() < 25): continue
            a = list(lan_ra([f0]))[-1]; b = list(lan_ra([a]))[-1]; ng = lan_ra([a, b]); sua += 1
            for x in c:
                for e, g in ke[x]:
                    if ng[int(x)] != ng[g]: e.seam = True
        bm.to_mesh(o.data); bm.free()
        if not sua: break
        trai(o, 1)
    return chuan_mang(o)


def xep(o, he, margin=.0025):
    """he: he so phong UV tung mat."""
    u = o.data.uv_layers[0].data; X = np.empty(len(u) * 2, F); u.foreach_get("uv", X); ls = np.empty(len(o.data.polygons), np.int32); o.data.polygons.foreach_get("loop_total", ls); X = X.reshape(-1, 2) * np.repeat(he, ls)[:, None]; u.foreach_set("uv", X.astype(F).ravel())
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=margin, rotate=True); bpy.ops.object.mode_set(mode="OBJECT"); return o


def it_tam_giac(t, so, phan_tay=.60):
    """Luoi it tam giac cua ca canh tay: giam rieng phan canh (khoa ban tay) roi rieng ban tay (khoa canh). phan_tay: phan tam giac danh cho ban tay."""
    lo, hi = t.hop(); o = boc(t.goc, lo, hi, .0042 if t.lon else .0026, "low_" + t.k); khac(t, o, False)
    for tay_, dich in ((False, so * (1 - phan_tay)), (True, so * phan_tay)):
        y = (verts(o) - t.W) @ t.bt.y / t.S; k = (y > -.004) == tay_; g = o.vertex_groups.new(name="g"); g.add(np.nonzero(k)[0].tolist(), 1., "REPLACE"); e = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get("vertex_index", e); n = np.empty(len(o.data.polygons), np.int32); o.data.polygons.foreach_get("loop_total", n)
        st = np.r_[0, np.cumsum(n)[:-1]]; khoa = (n - 2)[~np.logical_or.reduceat(k[e], st)].sum(); m = o.modifiers.new("d", "DECIMATE"); m.ratio = (khoa + dich) / tris(o); m.vertex_group = "g"; m.vertex_group_factor = 1.; apply(o); o.vertex_groups.clear()
    o.modifiers.new("t", "TRIANGULATE"); apply(o); bm = bmesh.new(); bm.from_mesh(o.data); ho = lambda: [x for x in bm.edges if len(x.link_faces) < 2]; h = len(ho())
    for _ in range(6):                                                                                                                # vay thua: mat vua ho mep vua dinh vao canh nhieu mat
        v = [f for f in bm.faces if any(len(x.link_faces) == 1 for x in f.edges) and any(len(x.link_faces) > 2 for x in f.edges)]
        if not v: break
        bmesh.ops.delete(bm, geom=v, context="FACES")
    bmesh.ops.delete(bm, geom=[x for x in bm.edges if not x.link_faces], context="EDGES"); bmesh.ops.holes_fill(bm, edges=ho(), sides=0); bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3]); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
    c = ho(); print("    canh ho", h, "->", len(c), "dai nhat %.4f" % max([x.calc_length() for x in c] + [0]), "goc am", sum(1 for x in bm.edges if len(x.link_faces) == 2 and not x.is_contiguous)); bm.to_mesh(o.data); bm.free(); return o


# ================================================================== dung
VLK = dict(chi=Nut("Chi").xong((.022, .015, .013), .8), chi2=Nut("Chi2").xong((.10, .075, .05), .8))
n = Nut("Day"); VLK["day"] = n.xong(n.ramp(n.noise(90, 5, .6), (.3, (.011, .013, .022)), (.7, (.040, .046, .075))), n.ramp(n.noise(60), (.3, .72), (.7, .95)), 0, n.noise(420, 3), .8, .002)
n = Nut("DaThuoc"); VLK["da"] = n.xong(n.mix(n.ramp(n.noise(45, 6, .65), (.3, (.030, .017, .011)), (.55, (.075, .042, .024)), (.75, (.13, .082, .050))), (.16, .115, .08), n.ramp(n.cavity(), (.52, 0), (.60, 1))), n.ramp(n.noise(70), (.3, .50), (.7, .80)), 0, n.noise(260, 6, .6), .5, .002)
n = Nut("Dong"); VLK["dong"] = n.xong(n.ramp(n.noise(120, 6, .6), (.35, (.05, .06, .045)), (.6, (.30, .19, .08))), n.ramp(n.noise(120), (.3, .75), (.7, .40)), .85, n.noise(200), .4, .001)
n = Nut("Long"); VLK["long"] = n.xong(n.ramp(n.noise(60, 5, .6, stretch=(1, 1, .25)), (.3, (.016, .013, .014)), (.7, (.060, .048, .048))), .85, 0, n.noise(300, 4, stretch=(1, 1, .12)), .8, .003); VLK["skin"] = vl_da()
CT = cua_tay(); TAY = {}; HI = {}; LO = {}; print("cua tay", {k: (np.linalg.norm(p - np.array(ARM[k][0])) / np.linalg.norm(np.array(ARM[k][1]) - np.array(ARM[k][0]))).round(2) for k, p in CT.items()})
SO = dict(r1=3950, r2=3950, l1=3950, l2=4050, c1=1330, c2=1380, c3=1230, c4=1230)
for k in CHON:
    t = Tay(k); TAY[k] = t; rg = np.random.default_rng(sum(map(ord, k))); t.nkhau = 15; p = np.array(CT.get(k, np.array(ARM[k][0]) * .62 + np.array(ARM[k][1]) * .38)); t.ts = ((p - t.A) @ t.u + .085) / t.Lu if k in CT else dict(l1=.50, l2=.26).get(k, -9)
    t.vet = [(chieu(t.goc, [t.E + t.l * t.Ll * x], [np.cos(g) * t.khung(x)[0] + np.sin(g) * t.khung(x)[1]], .17 * t.q)[0], rg.uniform(.022, .055) * t.q, rg.uniform(.4, .9)) for x, g in zip(rg.uniform(.12, .92, 7), rg.uniform(0, 6.28, 7))]
    a, b = t.luoi_cao(); HI[k] = [a, b]; LO[k] = []
    for o, ban in ((a, False), (b, True)): to_mau(t, o, khac(t, o, ban), ban); o.data.materials.append(VLK["skin"])
    if t.lon: HI[k] += khau(t)
    if k in ("r2", "l1", "c1"): h, l = quan_co_tay(t) if k == "r2" else dai_da(t) if k == "l1" else long_xu(t, 44); HI[k] += h; LO[k] += l
    print(k, "ghep %.2f" % t.ts, sum(tris(o) for o in HI[k]), "phu", sum(tris(o) for o in LO[k]), "%.1fs" % (time.time() - T0))


def xem(ten, ds):
    """Chup can tung ban tay / canh tay; ds(k): cac vat duoc hien."""
    for k in CHON:
        t = TAY[k]; b = t.bt; c = np.mean([v[0].mean(0) for v in b.ngon.values()], 0); w = .52 * b.S / 2.1; L = ds(k) + [o for o in bpy.context.scene.objects if o.name in ("can_" + k, "chan_" + k)]
        for n, d in (("mu", -b.z + b.x * .25 + b.y * .2), ("long", b.z + b.x * .3), ("cai", b.x - b.z * .2)): shoot("tay_%s_%s_%s" % (ten, k, n), px=700, center=tuple(c), width=w, dir=tuple(d), compare=False, only=L)
        m = (t.A * .3 + t.E * .4 + t.W * .3); nv = np.cross(t.u, t.l); nv = nm(nv) * (1 if nm(nv)[1] < 0 else -1) if t.lon else np.array((0, -1, 0))
        for n, d in (("truoc", nv + (0, -.15, .1)), ("sau", -nv + (0, .15, .2))): shoot("tay_%s_%s_%s" % (ten, k, n), px=900, center=tuple(m), width=1.25 if t.lon else 1.0, dir=tuple(d), compare=False, only=L)


def can():
    g = Nut("Can").xong((.05, .05, .06), .5)
    for k in CHON:
        if k in TRUC: c = np.array(ARM[k][3]); tube("can_" + k, [c - TRUC[k] * .18, c + TRUC[k] * .17], .022, 20, mat=g); k == "l1" or tube("chan_" + k, [c + TRUC[k] * .155, c + TRUC[k] * .165], .11, 24, mat=g)


def toan_canh():
    if len(CHON) == 8: ghost(skip=("arm_r", "arm_l", "arm_c")); [shoot("tay_" + n, v, 1100) for n, v in (("truoc", "front"), ("ben", "side"), ("sau", "rear"))]


if NHANH:
    for k in CHON:
        for o in LO[k]: o.hide_render = True
    can(); xem("thu", lambda k: HI[k]); toan_canh()
else:
    CUOI = []
    for ten, nhom, sz in (("tay", [k for k in CHON if TAY[k].lon], 1024 if "--nhe" in ARGS else 2048), ("tay_nho", [k for k in CHON if not TAY[k].lon], 512 if "--nhe" in ARGS else 1024)):
        if not nhom: continue
        L = []
        for k in nhom:
            t = TAY[k]; X = ["arm_%s_%s" % (k, x) for x in ("upper", "lower", "hand")]; o = it_tam_giac(t, SO[k]); lab = nhan_mat(t, o); sua_mang(trai(o, 1)); print("  low", k, tris(o), "mang", len(np.unique(lab)), "ban tay %.2f" % (lab >= 2).mean(), "%.0fs" % (time.time() - T0)); he = np.where(lab >= 2, 1.32, np.where(lab == 0, .86, 1.)); bo = [(o, he)]
            if LO[k]: q = join(LO[k], "phu_" + k); q.data.materials.clear(); sua_mang(trai(q)); bo.append((q, np.full(len(q.data.polygons), .62 if k == "r2" else .8 if k == "l1" else .7)))
            for q, h in bo: skin(q, X, 7.); a = q.data.attributes.new("he", "FLOAT", "FACE"); a.data.foreach_set("value", h.astype(F)); L.append(q)
        low = join(L, ten + ("_lon" if ten == "tay" else "")); h = np.empty(len(low.data.polygons), F); low.data.attributes["he"].data.foreach_get("value", h); low.data.attributes.remove(low.data.attributes["he"]); xep(low, h); print(ten, tris(low), "%.0fs" % (time.time() - T0))
        cao = join(sum((HI[k] for k in nhom), []), "hi_" + ten); cao.hide_render = False                                                   # mot vat duy nhat: nuong nhanh hon nhieu
        bake(low, [cao], ten, sz, .009 if ten == "tay" else .007, 16); cao.hide_render = True; CUOI.append(low); print("  xong", ten, "%.0fs" % (time.time() - T0))
    if len(CHON) == 8: finish("tay", CUOI, 22000)
    if "--anh" in ARGS: can(); xem("cuoi", lambda k: CUOI); toan_canh()
