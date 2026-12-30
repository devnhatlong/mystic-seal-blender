from bo_dung import *
"""dau (ban 3): dau xac chet gao thet, mu trum vai rach, toc den bet, co + xuong don, ao choang + vay rach, MOT tay nho f1. Vien kim loai chu W nam o mai.py.
Tham so: --nhanh (khong nuong), --chi=mat|tay|mu|ao|toc, --kiem (xem lai file da luu), --rieng (khong nap mai, than, tay, chan that)."""
from bo_dung import _hash
from concurrent.futures import ThreadPoolExecutor
import bo_dung, khung, re
reset(); rng = np.random.default_rng(7); random.seed(7)
NHANH = "--nhanh" in sys.argv; CHI = next((a[6:].split(",") for a in sys.argv if a.startswith("--chi=")), None)
co = lambda k: CHI is None or k in CHI; KT = 1024 if "--nho" in sys.argv else 2048
F = np.float32; _m = lambda *p: np.array(khung._m(*p))
nm = lambda v: np.asarray(v, float) / (np.linalg.norm(v) + 1e-12)
vg = lambda v, a: np.asarray(v, float) - np.asarray(a, float) * (np.asarray(v, float) @ np.asarray(a, float))
g = lambda u, s: np.exp(-(u / s) ** 2)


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
    q = np.abs(d) < h * 3.6; I, C, X = I[q], C[q], X[:, q]; M = X < (h * 3.5 + KM * 4.5 + 1.2)[:, None]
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


# ================================================================== KHUON MAT. Toa do rieng, cm nguoi that: x ngang (+ = ben trai boss), y ra truoc, z tu cam len. Ham da ha xuong het co
S = .0245; CUI = math.radians(8.5); TR = np.array([0, -math.cos(CUI), -math.sin(CUI)]); LE = np.array([0, -math.sin(CUI), math.cos(CUI)]); X0 = np.array([1., 0, 0]); G0 = np.array([0, -1.70, 1.505]); Y0 = 8.4
the_gioi = lambda p: G0 + S * (p[..., :1] * X0 + (p[..., 1:2] - Y0) * TR + p[..., 2:3] * LE)
cuc_bo = lambda P: np.stack([(P - G0) @ X0 / S, (P - G0) @ TR / S + Y0, (P - G0) @ LE / S], -1)
cb = lambda *p: cuc_bo(np.array(p, float))
MAT = {sd: np.array([sd * 3.32, 6.95, 15.25 + .10 * sd]) for sd in (-1, 1)}; RM = 1.42      # nhan cau
KHOP = np.array([-.6, 12.3])                              # khop thai duong ham (y, z)
# duong vien moi (khep kin): tren -> trai boss -> duoi -> phai. Goc trai boss xe xuong thap hon
MOI = np.array([(0, 9.15, 10.40), (1.35, 8.95, 10.28), (2.38, 8.25, 9.60), (2.95, 7.35, 7.7), (3.08, 6.85, 5.7), (2.75, 6.9, 3.75), (1.75, 7.45, 2.35), (.30, 7.75, 2.0), (-1.10, 7.5, 2.3), (-2.05, 6.95, 3.5), (-2.62, 6.75, 5.4), (-2.80, 7.25, 7.5), (-2.38, 8.2, 9.55), (-1.35, 8.95, 10.28)])
MOI_ = spline(np.vstack([MOI[-1:], MOI, MOI[:2]]), 17 * 12 + 1)[12:-24]
CUNG_T = [(-2.45, 4.4, 9.1), (-2.38, 6.7, 9.15), (-1.55, 8.05, 9.25), (0, 8.45, 9.30), (1.55, 8.05, 9.25), (2.38, 6.7, 9.1), (2.45, 4.4, 9.0)]      # cung loi tren
CUNG_D = [(-1.95, 3.2, 4.6), (-1.85, 5.0, 3.75), (-1.15, 6.4, 3.15), (.28, 6.85, 2.95), (1.70, 6.4, 3.05), (2.20, 5.0, 3.55), (2.20, 3.2, 4.4)]      # cung loi duoi, lech ve ben trai boss
HO = {sd: dict(c=np.array([sd * 4.42, 6.0, 8.35 - .35 * sd]), r=(1.30, 1.95 + .15 * sd, 3.1 + .3 * sd)) for sd in (-1, 1)}      # lo rach o ma


def nhieu_nhe(P, k, s): return np.sin(P[:, 0] * k + s) * np.sin(P[:, 1] * k * 1.13 + s * 2.1) * np.sin(P[:, 2] * k * .91 + s * .7) + .5 * np.sin(P[:, 0] * k * 2.1 + s * 3) * np.sin(P[:, 2] * k * 2.3 + s) * np.sin(P[:, 1] * k * 1.9)
def ram(f, a, k, s): return lambda P: f(P) + F(a) * nhieu_nhe(P, k, s).astype(F)


def ho_rach(sd, no=0.):
    q = HO[sd]; n = nm((sd * .72, .69, -.06)); R = truc3(n, (0, 0, 1)); return ram(bau(q["c"], (q["r"][0] + no, q["r"][2] + no, q["r"][1] + no), R), .20, 1.7, 2. + sd)
HOC_M = [bau((0, 5.6, 7.60), (2.64, 7.6, 2.90)), bau((.22, 5.0, 4.65), (2.50, 7.2, 2.55))]
def hoc_mieng(P): return np.minimum(HOC_M[0](P), HOC_M[1](P))
SOI = {}                                                  # soi co cang qua lo rach
for sd in (-1, 1):
    r_ = np.random.default_rng(31 + sd); q = []
    for i, (a, b) in enumerate(((.02, .10), (.20, .16), (.36, .44), (.52, .40), (.66, .74), (.82, .70), (.97, .96))):
        t = lambda u, up: np.array([sd * ((5.45 - 1.80 * u) if up else (4.75 - 1.45 * u)), 3.9 + 3.6 * u, (11.35 - .5 * u) if up else (5.3 - .5 * u)]) + np.array([sd * -.30, 0, 0]); A, B = t(a, 1), t(b, 0); m_ = (A + B) / 2 + np.array([sd * r_.uniform(-.55, -.1), r_.uniform(-.4, .3), r_.uniform(-.6, .6)]); q.append((np.array([A, m_, B]), [r_.uniform(.26, .42), r_.uniform(.10, .20), r_.uniform(.24, .40)]))
    SOI[sd] = q


CO_D = cb(0, -1.40, 1.44)                                 # chan co o ho uc
UC = [cb(sd * .05, -1.452, 1.405) for sd in (-1, 1)]; VAI_ = [cb(sd * .285, -1.300, 1.440) for sd in (-1, 1)]


GAN_CO, HOM_CO = [], []
def khoi_dau():
    H = Hinh(); T = H.them; K = H.khoet
    T(bau((0, -.8, 18.2), (6.35, 9.2, 7.5))); T(bau((0, 3.5, 18.8), (5.85, 5.5, 5.3)), 1.5)                                          # so, tran
    T(bau((0, 3.2, 13.0), (4.9, 5.2, 4.6)), 1.5); T(bau((0, 6.0, 10.9), (3.4, 3.0, 2.3)), 1.4)                                   # giua mat, ham tren
    for sd in (-1, 1):
        s = lambda *q: [(sd * a, b, c) for a, b, c in q]
        T(day(s((.70, 8.75, 16.0), (2.0, 9.0, 16.75), (3.8, 8.10, 17.30), (5.0, 6.3, 17.0)), [.70, .76, .62, .45]), 1.9)               # go may xech vao trong
        T(day(s((2.8, 7.75, 12.7), (4.50, 6.95, 13.0), (5.45, 5.0, 13.15), (5.65, 2.0, 13.3), (5.5, -1.5, 13.2)), [.85, 1.10, .98, .80, .80]), 1.3)      # go ma nho cao
        T(bau((sd * 4.0, -.6, 13.5), (2.45, 4.8, 5.0)), 1.5)
        T(day(s((5.4, -.6, 12.2), (4.75, -1.0, 8.4), (4.25, -.2, 5.5)) + [(sd * 3.30 + .12, 3.2, 2.9), (sd * 1.85 + .25, 5.9, 1.45), (.34, 6.95, 1.0)], [.85, .90, .92, .85, .92, 1.0]), .9)      # xuong ham duoi
        T(bau((sd * 3.35 + .06, 4.2, 8.0), (1.30, 3.3, 4.9)), 1.3)                                                                  # ma
    T(bau((.36, 6.9, 1.0), (1.55, 1.2, 1.25)), .8); T(bau((.1, 2.2, 2.9), (3.4, 4.5, 1.6)), 1.2)                                 # cam, san mieng
    T(chuoi(np.vstack([MOI_, MOI_[:1]]), .34), .75)                                                                                   # vanh moi
    # mui
    T(day([(0, 8.5, 16.5), (0, 9.15, 15.1), (.06, 9.85, 13.8), (.12, 10.35, 13.05)], [.84, .70, .72, .74]), 1.0); T(bau((.12, 10.30, 12.95), (.84, .88, .66)), .65)
    for sd in (-1, 1): T(bau((sd * 1.28 + .06, 9.25, 12.20), (.62, 1.05, .78)), .75)
    T(bau((.06, 8.85, 13.3), (.62, .95, 1.5)), .6)          # lap ham xuyen ngang duoi song mui
    # co: khi quan, gan co, xuong don, nguc
    T(day([(0, -1.6, 7.5), (0, -.8, 2.0), CO_D + (0, -1.2, 0)], [3.6, 3.45, 4.6]), 1.6); T(day([(0, 2.6, 2.2), (0, 2.2, -1.2), CO_D + (0, -.5, .4)], [1.15, .95, .85]), .9)
    T(bau(cb(0, -1.20, 1.350), np.array((.42, .275, .195)) / S), 2.4)
    def ap(Q, ra):                                       # keo cac diem ve cach be mat hien tai mot khoang ra (cm)
        P = np.asarray(Q, F).copy(); e = F(.12); I3 = np.eye(3, dtype=F)
        for _ in range(12): d = H(P); G_ = np.stack([H(P + e * I3[i]) - H(P - e * I3[i]) for i in range(3)], -1); G_ /= np.linalg.norm(G_, axis=1)[:, None] + F(1e-6); P = P - G_ * (d - np.asarray(ra, F))[:, None] * F(.8)
        return P.astype(float)
    GC = []
    for sd in (-1, 1):
        GC += [(ap([(sd * 4.5, .2, 4.2), (sd * 3.9, 1.6, 1.0), (sd * 2.6, 2.2, -2.2), (sd * 1.0, 1.6, -5.4)], [.0, .16, .22, .25]), [.80, .86, .80, .66], .55),       # co uc don chum, dau uc
               (ap([(sd * 4.1, 1.0, .8), (sd * 3.7, 1.6, -1.6), (sd * 3.6, 1.4, -3.6), (sd * 3.9, 1.4, -5.4)], [-.10, .02, .02, .05]), [.45, .52, .50, .55], .70),                                             # dau don
               (ap([(sd * 1.9, 3, 1.6), (sd * 1.5, 3, -1.2), (sd * 1.25, 2, -4.2)], [.05, .10, .05]), [.24, .22, .20], .25),
               (ap([(sd * .85, 2, -5.9), (sd * 3.6, 2, -6.2), (sd * 7.2, 1, -5.5), (sd * 11.4, -2, -4.6)], [.35, .42, .38, .35]), [.92, .72, .66, .75], .45)]                  # xuong don
    HOM = [(ap([(sd * x_, 2, z_)], [.62])[0], r_) for sd in (-1, 1) for x_, z_, r_ in ((2.35, -4.5, (.80, .95, 1.1)), (6.6, -3.7, (2.2, 1.15, 1.0)), (5.2, -8.0, (3.0, .85, .85)))] + [(ap([(0, 2, -5.0)], [.55])[0], (.66, 1.0, .95))]
    VK = [ap([(-.75, 3, .6 - 1.05 * j), (0, 3.4, .45 - 1.05 * j), (.75, 3, .6 - 1.05 * j)], [-.02, .06, -.02]) for j in range(5)]
    for c, r_ in HOM: K(bau(c, r_), .8)
    for C, r_, k in GC: T(day(C, r_), k)
    for C in VK: T(day(C, [.16, .20, .16]), .22)          # vong khi quan
    GAN_CO[:] = [C for C, _, _ in GC]; HOM_CO[:] = [(c, r_[0]) for c, r_ in HOM]
    for sd in (-1, 1): T(bau((sd * 1.30, 8.95, 16.85), (.72, .62, 1.0), truc3((1, 0, -.35 * sd), (0, 1, 0))), .55)          # cuc co nhiu giua hai may
    # hoc mat, thai duong, hom ma, lo mui
    for sd in (-1, 1):
        K(bau((sd * 3.30, 9.55, 15.25), (2.1, 2.3, 1.4)), .75); K(bau((sd * 8.0, 4.6, 18.2), (1.6, 2.8, 2.3)), 1.5); K(bau((sd * 5.6, 7.0, 9.4), (1.5, 2.6, 2.9)), 1.2)
        s = lambda *q: [(sd * a, b, c + .10 * sd) for a, b, c in q]
        T(day(s((1.75, 7.9, 15.15), (2.5, 8.33, 15.82), (3.5, 8.32, 16.02), (4.5, 7.35, 15.70), (5.0, 5.9, 15.2)), [.14, .18, .20, .16, .10]), 1.1)      # mi tren sup
        T(day(s((1.75, 7.9, 15.0), (2.6, 8.28, 14.55), (3.6, 8.18, 14.42), (4.5, 7.35, 14.65), (5.0, 5.9, 15.05)), [.12, .14, .15, .12, .09]), .9)
        T(day(s((1.9, 7.60, 14.60), (2.6, 7.95, 14.12), (3.6, 7.84, 13.96), (4.5, 7.05, 14.22), (5.0, 5.9, 14.7)), [.16, .22, .24, .20, .14]), 1.1)          # bong mi duoi che kin nhan cau
        T(lambda P, c=MAT[sd].astype(F): np.sqrt(((P - c) ** 2).sum(1)) - F(RM - .10), .05)
        K(bau((sd * .76 + .1, 10.35, 12.0), (.46, 1.05, .50), truc3((1, 0, 0), (0, .93, .36))), .22)
    # mieng ho
    for q in HOC_M: K(q, .35)
    T(day([(q[0], q[1] - .38, q[2] + .45) for q in CUNG_T], .80), .40); T(day([(q[0], q[1] - .32, q[2] - .50) for q in CUNG_D], .76), .40)      # loi
    T(day([(.05, -.8, 5.6), (.12, 2.2, 5.9), (.30, 4.7, 5.15), (.42, 5.9, 4.25)], [1.35, 1.60, 1.45, .95], n=(0, .25, 1), det=.62), .35); K(day([(.12, 2.0, 7.0), (.30, 4.7, 6.15), (.42, 6.1, 5.1)], .16), .5)      # luoi co ranh giua
    # ma rach
    for sd in (-1, 1):
        K(ho_rach(sd), .28)
        for C, r in SOI[sd]: T(day(C, r, 10), .30)
    return H


def nep(P, N):
    """nep nhan, gan, da san: do day theo phap tuyen (cm)"""
    x, y, z = P.T; ax = np.abs(x); tr = ss(3.5, 6.2, y) * ss(-.15, .35, N[:, 1]); w1 = fbm(P, .35, 3, seed=61); w2 = fbm(P, .8, 3, seed=62); h = np.zeros(len(P)); ran = lambda d, w: -g(d, w) + .55 * g(np.abs(d) - 2.1 * w, w)
    # nhan tran: cong theo go may, ngat quang
    tm = tr * ss(17.5, 18.4, z) * (1 - ss(2.6, 4.6, ax))
    for i, (z0, a) in enumerate(((18.55, .9), (19.35, 1.), (20.25, 1.), (21.15, .8), (22.1, .55))): h += .115 * a * tm * ran(z - (z0 + .30 * np.cos(ax * (.72 + .05 * i)) + .30 * w1 + .06 * np.sin(x * 1.9 + i * 2)), .095) * (.35 + .65 * ss(-.25, .15, fbm(P * (1, 0, 0) + i * 7, .5, 2, seed=70 + i)))
    # cau may: ranh doc + cuc co nhiu mat + nhan ngang song mui
    for x0, k_, a in ((-.72, .16, 1.), (.60, -.20, .8), (-1.80, .45, .45), (1.75, -.45, .55)): h += .32 * a * tr * ran(x - x0 - k_ * (z - 16.8) - .55 * w1 - .15 * w2, .17) * (.35 + .65 * ss(-.2, .15, fbm(P + x0 * 9, .7, 2, seed=77))) * ss(15.7, 16.4, z) * (1 - ss(17.8, 18.9, z))
    h += .10 * tr * g(ax - 1.55, .75) * g(z - 17.25, .75) - .26 * tr * g(ax, 1.3) * g(z - 15.85, .22)
    for z0, a in ((15.6, .09), (14.95, .045)): h += a * tr * ran(z - z0 + .20 * ax ** 1.4 + .06 * x - .25 * w2, .11) * (1 - ss(.8, 1.35, ax))
    # quanh mat: cac cung dong tam + chan chim
    for sd in (-1, 1):
        c = MAT[sd]; ex, ez = (x - c[0]) * sd, z - c[2] + .15; r_ = np.hypot(ex / 1.55, ez / 1.0); a = np.arctan2(ez, ex); m_ = tr * (x * sd > .4)
        for i, r0 in enumerate((1.42, 1.80, 2.22)): h += (.080 - .032 * i) * m_ * ran((r_ - r0 - .20 * w2) * 1.15, .12) * ss(.15, -.25, ez) * ss(-2.2, -1.0, ex + .4) * ss(2.3, 1.2, ex)
        h += .035 * ss(2.5, 4.5, y) * (x * sd > 3) * np.cos(a * 11 + 9 * w1) * g(r_ - 1.9, .45) * ss(.7, .2, np.abs(a)) - .16 * m_ * g(r_ - 2.0, .4) * ss(-.3, -1.2, ez) * .5
        # ranh mui - mep, may lop da keo cang bao quanh mieng
        X_ = x * sd; ranh = np.array([(1.95, 12.7), (2.45, 11.8), (3.05, 10.6), (3.45, 8.8), (3.55, 6.4), (3.25, 4.2), (2.7, 2.6)]); C = spline(ranh, 60); D = np.full(len(P), 9.); T_ = np.zeros(len(P)); S_ = np.zeros(len(P))
        for i in range(59):
            p, q = C[i], C[i + 1]; d = q - p; t = np.clip(((X_ - p[0]) * d[0] + (z - p[1]) * d[1]) / (d @ d), 0, 1); u, v = X_ - p[0] - t * d[0], z - p[1] - t * d[1]; e = np.hypot(u, v); b = e < D; D = np.where(b, e, D); S_ = np.where(b, np.sign(d[1] * u - d[0] * v), S_); T_ = np.where(b, (i + t) / 59, T_)
        D = D * -S_ + .22 * w1                                   # + ngoai
        mm = ss(2.2, 4.0, y) * (X_ > 0)
        for i, (o_, a_) in enumerate(((0, .08),)): h += a_ * mm * ran(D - o_ * (.6 + .6 * T_) - .20 * w2, .11 + .05 * (o_ == 0)) * ss(0, .10, T_) * (1 - ss(.86, 1., T_)) * (.5 + .5 * ss(-.3, .2, fbm(P, .45, 2, seed=80 + i)))
    # moi nut doc, cam nhan
    a = np.arctan2(z - 5.9, x - .1); dm = kc_moi(P); h += (.020 * np.cos(a * 33 + 16 * w2) + .018 * np.cos(a * 61 + 14 * w1)) * (.3 + .7 * ss(-.2, .2, w2)) * g(dm - .15, .42) * ss(4, 6, y)
    h += .07 * tr * ran(z - 1.55 - .25 * w2 - .10 * (x - .3) ** 2, .13) * ss(2.2, 1.2, np.abs(x - .3))
    # co: tho ngang + gan; lan san chung
    cm = ss(1.2, -.5, z) * ss(-1.5, .5, y); h += .05 * cm * np.cos(z * 4.2 + 3 * w1 + ax) * ss(3.2, 1.5, ax)
    h += .10 * w2 * ss(1, 3, y) + .045 * fbm(P * (1, 1, .55), 1.9, 4, seed=63) + .016 * fbm(P, 7, 3, seed=64); return h


def kc_moi(P):
    C = np.vstack([MOI_, MOI_[:1]]).astype(F); Q = np.asarray(P, F); d = np.full(len(Q), F(99))
    for i in range(0, len(C) - 1, 3): a, b = C[i], C[min(i + 3, len(C) - 1)]; v = b - a; w = Q - a; t = np.clip(w @ v / (v @ v), 0, 1); w = w - t[:, None] * v; d = np.minimum(d, np.sqrt((w * w).sum(1)))
    return d.astype(float)


def kc_duong(P, C, zz=True):
    """khoang cach (trong mat phang x z) toi duong gap khuc C [(x, z)], kem vi tri 0..1"""
    C = np.asarray(C, float); D = np.full(len(P), 99.); T = np.zeros(len(P)); n = len(C) - 1; x, z = P[:, 0], P[:, 2]
    for i in range(n):
        d = C[i + 1] - C[i]; t = np.clip(((x - C[i, 0]) * d[0] + (z - C[i, 1]) * d[1]) / (d @ d + 1e-9), 0, 1); e = np.hypot(x - C[i, 0] - t * d[0], z - C[i, 1] - t * d[1]); b = e < D; D = np.where(b, e, D); T = np.where(b, (i + t) / n, T)
    return D, T


def nhanh_cay(r_, p, huong_, dai, sau, lech=.45, buoc=.32):
    """tia nut / gan phan nhanh: danh sach (duong, do day dau, do day cuoi)"""
    p = np.array(p, float); a = huong_; Q = [p]; n = max(3, int(dai / buoc)); out = []
    for i in range(n):
        a += r_.normal(0, lech); a += (huong_ - a) * .35; p = p + buoc * np.array([math.cos(a), math.sin(a)]); Q.append(p)
        if sau and r_.random() < .30 and i > 0: out += nhanh_cay(r_, p, a + r_.choice([-1, 1]) * r_.uniform(.5, 1.1), dai * r_.uniform(.25, .5), sau - 1, lech, buoc)
    return [(np.array(Q), sau)] + out


r_ = np.random.default_rng(5)
VET = sum([nhanh_cay(r_, p, a, L_, 2, .50, .30) for p, a, L_ in (((2.55, 22.6), -1.5, 4.6), ((2.7, 20.3), -.5, 1.8), ((2.4, 21.0), -2.6, 1.5))], [])                 # vet nut den o tran ben trai boss
LE_DEN = sum([nhanh_cay(r_, p, a, L_, 2, .32, .34) for p, a, L_ in (((-3.0, 14.0), -1.6, 3.4), ((-4.2, 14.1), -1.45, 1.4), ((3.4, 14.0), -1.5, 4.0), ((2.6, 14.2), -1.7, 1.5))], [])      # le den chay xuong ma
GAN_X = sum([nhanh_cay(r_, p, a, L_, 2, .35, .4) for p, a, L_ in (((-5.6, 18.4), 1.3, 3.4), ((-5.2, 19.0), 2.0, 2.4), ((5.4, 17.8), 1.6, 3.4), ((-1.5, 20.0), 1.2, 2.6), ((-4.6, 6.2), -.9, 2.4), ((2.4, 1.6), .5, 2.2), ((-1.6, -.5), -1.4, 4), ((1.4, -.2), -1.7, 4), ((3.0, 1.), -1.5, 4.4), ((-3.0, 1.), -1.6, 4.4))], [])


def net(P, ds, w, m=1.):
    v = np.zeros(len(P))
    for C, s in ds: d, t = kc_duong(P, C); v = np.maximum(v, (1 - ss(.35, 1.0, d / (w * (.45 + .35 * s) * (1.15 - .75 * t)))) * (1 - .3 * t))
    return v * m


def mau_mat(P, N):
    """mau (tuyen tinh) + nham cho tung dinh cua da, mieng, co"""
    x, y, z = P.T; ax = np.abs(x); n1, n2, n3, n4 = fbm(P, .28, 4, seed=1), fbm(P + 9, .62, 4, seed=2), fbm(P, 1.7, 4, seed=3), fbm(P * (1, 1, .4), 3.6, 3, seed=4); tr = ss(2.5, 5.5, y)
    C = np.empty((len(P), 3)); mix = lambda C, c, t: C + (np.asarray(c, float) - C) * np.clip(t, 0, 1)[:, None]; C[:] = (.36, .255, .215)
    C = mix(C, (.60, .50, .435), .85 * ss(-.10, .42, n1 + .4 * n3)); C = mix(C, (.170, .115, .105), .85 * ss(-.02, .42, n2 - .3 * n1)); C = mix(C, (.215, .195, .140), .45 * ss(.1, .5, fbm(P + 30, .45, 3, seed=6)))
    C = mix(C, (.185, .072, .080), .80 * ss(.05, .48, fbm(P + 50, .40, 4, seed=7) + .25 * n3) * (.35 + .65 * ss(16.5, 13, z)))              # mang tim do
    # ma duoi, quanh mieng: do tim, da cang
    dm = kc_moi(P); C = mix(C, (.165, .060, .062), .70 * tr * ss(1.7, .2, dm + .8 * n2) * (.55 + .45 * ss(-.2, .3, n3))); C = mix(C, (.21, .10, .09), .5 * tr * ss(12.5, 9.5, z) * ss(1.5, 4.5, ax))
    C = mix(C, (.185, .110, .105), .75 * ss(4.5, 0, y) * ss(8, 5, z)); C = mix(C, (.060, .028, .032), .70 * ss(3.4, .6, z + .25 * np.maximum(y - 5, 0)) * ss(6.2, 3.6, y) * ss(-3.5, .5, z)); C = mix(C, (.110, .050, .055), .5 * ss(1.5, -1, z) * ss(.0, .4, n2)); C = mix(C, (.34, .245, .205), .8 * ss(1.0, -2.5, z) * ss(-.1, .3, n1))      # co toi tim, nguc
    duoi = ss(3.2, .8, z) * ss(5.5, 3.5, y); dg = np.min([kc3(P, c) for c in GAN_CO], 0); dh = np.min([np.linalg.norm(P - c, axis=1) / r_ for c, r_ in HOM_CO], 0)
    C = mix(C, (.070, .026, .030), .80 * duoi * ss(1.9, .6, dh)); C = mix(C, (.47, .36, .31), .72 * duoi * ss(1.15, .35, dg + .35 * n3))
    # hoc mat
    mi = np.zeros(len(P))
    for sd in (-1, 1):
        c = MAT[sd]; ex, ez = (x - c[0]) * sd, z - c[2]; r = np.hypot(ex / np.where(ex > 0, 1.55, 1.40), ez / np.where(ez > 0, 1.00, 1.18)); q = tr * (x * sd > .3); r = r + .22 * n2 + .10 * n3
        C = mix(C, (.120, .040, .048), .92 * q * ss(2.05, 1.30, r)); C = mix(C, (.045, .015, .021), .90 * q * ss(1.45, .95, r)); C = mix(C, (.006, .003, .004), .97 * q * ss(.85, .60, r))
        C = mix(C, (.055, .022, .028), .8 * q * g(ex + 1.9, .45) * g(ez + .1, .8))
        mi = np.maximum(mi, q * ss(1.7, 1.1, r))
    # nhan sam, song nhan sang se do cavity; mui, nhan trung
    C = mix(C, (.012, .005, .006), .95 * tr * ss(1.0, .5, np.sqrt(((np.abs(x - .1) - .76) / .60) ** 2 + ((y - 9.9) / 1.1) ** 2 + ((z - 11.95) / .62) ** 2)) * (N[:, 2] < .75)); C = mix(C, (.24, .10, .095), .6 * g(np.hypot(x - .1, z - 13.2), .8) * ss(9, 10, y) * ss(-.2, .3, n3))
    C = mix(C, (.050, .014, .020), .9 * net(P, GAN_X, .17) * tr.clip(.35, 1) * .75); C = mix(C, (.05, .02, .028), .85 * net(P, LE_DEN, .19) * tr); v = net(P, VET, .26) * tr; hq = tr * ss(1.9, .2, np.min([kc_duong(P, c)[0] for c, s in VET if s == 2], 0) + .7 * n2); C = mix(C, (.150, .040, .055), .80 * hq); C = mix(C, (.012, .005, .007), .97 * v)
    # moi
    C = mix(C, (.085, .026, .030), .88 * ss(.52, .22, dm + .22 * n2) * ss(4, 6, y)); C = mix(C, (.05, .012, .014), .8 * ss(.42, .1, dm + .3 * n3) * ss(4, 6, y))
    ro = .52 + .10 * n3 - .14 * ss(1.4, .2, dm) + .10 * mi
    # trong mieng
    trong = np.where((hoc_mieng(P) < .42) & (y < noi_moi(x, z)), 1., 0.); gT = kc3(P, CUNG_T); gD = kc3(P, CUNG_D); loi = trong * ss(1.35, .85, np.minimum(gT, gD)); sau = ss(7.0, .8, y)
    C = mix(C, (.070, .014, .016), trong); C = mix(C, (.150, .042, .040), .85 * loi); C = mix(C, (.045, .010, .012), .7 * loi * ss(-.1, .3, n3)); lu = trong * ss(.60, .10, np.abs(LUOI(P))); C = mix(C, (.130, .040, .044), .9 * lu); C = mix(C, (.20, .085, .08), .35 * lu * ss(0, .4, n4)); C = C * (1 - .97 * trong * sau ** .75)[:, None]
    ro = np.where(trong > .5, .30 + .08 * n3 + .7 * ss(.15, .7, sau), ro)
    # lo rach ma: thit do, bo tham
    lo = np.zeros(len(P)); so_ = np.zeros(len(P)); bo_ = np.zeros(len(P))
    for sd in (-1, 1):
        d = ho_rach(sd)(P.astype(F)).astype(float); lo = np.maximum(lo, ss(.30, .06, d)); bo_ = np.maximum(bo_, ss(1.0, .12, d) * (d > -.1))
        for K_, rr in SOI[sd]: so_ = np.maximum(so_, ss(.30, .05, kc3(P, K_) - np.mean(rr)))
    so_ *= ss(1.2, .3, np.minimum.reduce([ho_rach(sd, .0)(P.astype(F)) for sd in (-1, 1)])); n5 = fbm(P * (1.6, 1.6, .28), 2.6, 3, seed=9)
    C = mix(C, (.120, .030, .034), .9 * bo_ * (1 - trong)); thit = mix(np.full_like(C, .0) + (.055, .009, .011), (.165, .038, .034), ss(-.15, .35, n5)); C = C * (1 - lo)[:, None] + thit * lo[:, None]; C = mix(C, (.007, .002, .003), lo * ss(.12, .75, lom_trong(P)) * .95)
    C = mix(C, thit * 0 + (.26, .105, .088), .85 * so_ * ss(-.3, .3, n5)); C = mix(C, (.42, .27, .22), .75 * so_ * ss(-.05, .35, n5)); ro = np.where(lo > .5, .34, ro); ro = ro - .10 * so_
    return C.clip(0, 1), ro.clip(.12, .95)


def kc3(P, C, m=24):
    C = spline(np.asarray(C, float), m).astype(F); Q = np.asarray(P, F); d = np.full(len(Q), F(99))
    for a, b in zip(C, C[1:]): v = b - a; w = Q - a; t = np.clip(w @ v / (v @ v), 0, 1); w = w - t[:, None] * v; d = np.minimum(d, np.sqrt((w * w).sum(1)))
    return d.astype(float)


def lom_trong(P):
    """do sau trong lo rach (cm) tinh theo phap tuyen lo"""
    r = np.zeros(len(P))
    for sd in (-1, 1): n = nm((sd * .72, .69, -.06)); r = np.maximum(r, -((P - HO[sd]["c"]) @ n) * (P[:, 0] * sd > 0) + .25)
    return r


LUOI = lambda P: day([(.05, -.8, 5.6), (.12, 2.2, 5.9), (.30, 4.7, 5.15), (.42, 5.9, 4.25)], [1.35, 1.60, 1.45, .95], n=(0, .25, 1), det=.62)(np.asarray(P, F)).astype(float)
def noi_moi(x, z):
    """y cua mep moi tai goc nhin (x, z): sau mep nay la trong mieng"""
    a = np.arctan2(z - 5.9, x - .1); b = np.arctan2(MOI_[:, 2] - 5.9, MOI_[:, 0] - .1); o = np.argsort(b); return np.interp(a, np.r_[b[o] - 2 * np.pi, b[o], b[o] + 2 * np.pi], np.tile(MOI_[o, 1], 3)) - .05


_mau = mau_mat; _nep = nep
def song_song(f, *A, k=6000):
    n = len(A[0]); q = list(EX2.map(lambda i: f(*[a[i] for a in A]), np.array_split(np.arange(n), max(1, n // 40000)))); return tuple(np.concatenate(x) for x in zip(*q)) if isinstance(q[0], tuple) else np.concatenate(q)
EX2 = ThreadPoolExecutor(5)


def vat_mau(name, cao=.5, lo=420, d=.0010):
    """vat lieu doc thang mau dinh: M = mau tuyen tinh, R = nham; them lo chan long min"""
    n = Nut(name); M = lambda a, b: n.math("MULTIPLY", a, b); c = n.attr_color("M"); sg = n.ramp(M(c, 1.), (.02, 0), (.14, 1)); r = n.mix(c, (0, 0, 0), M(n.ramp(n.noise(210, 4, .6), (.38, .30), (.56, 0)), .7)); r = n.mix(r, n.mix(c, (.8, .75, .68), .35), M(n.ramp(n.noise(150, 4, .6), (.56, 0), (.78, .3)), sg))
    r = n.mix(r, (0, 0, 0), n.ramp(n.cavity(), (.40, .72), (.49, 0))); r = n.mix(r, n.mix(c, (.85, .78, .68), .4), M(n.ramp(n.cavity(), (.52, 0), (.62, .45)), sg))
    return n.xong(r, n.math("ADD", n.attr("R"), n.ramp(n.noise(130, 3), (.3, -.05), (.7, .06))), 0, n.math("ADD", M(n.noise(lo, 3), .45), M(n.voro(lo * 1.3), .30)), cao, d)


def tao_mat():
    t = time.time(); H = khoi_dau(); lo, hi = np.array([-13.5, -7.5, -10.5]), np.array([13.5, 13.0, 25.6]); vx = .125 if NHANH else .085
    o = boc(H, lo, hi, vx, "cao_mat", lambda P: np.minimum.reduce([25.0 - P[:, 2], P[:, 2] + 10., P[:, 1] + 6.4])); P = verts(o)
    for _ in range(2): pass
    N = normals(o); h = song_song(_nep, P, N); tm = hoc_mieng(P) < .4; h *= np.where(tm & (P[:, 1] < noi_moi(P[:, 0], P[:, 2])), .35, 1.); P = P + N * h[:, None]; luoi_dat(o, P); N = normals(o); M, R = song_song(_mau, P, N); o.data.materials.append(vat_mau("Da_mat")); paint(o, "M", M); paint(o, "R", R)
    luoi_dat(o, the_gioi(P)); o.data.flip_normals(); print("mat cao", tris(o), "%.1fs" % (time.time() - t)); return o


# ================================================================== RANG, MAT, NUOC DAI
def rang(name, goc_, xuong, ra, dai, rong, day_, nhon, seg, ring, sd):
    """mot cai rang: goc trong loi, truc xuong, mat ngoai ra; nhon 0 rang cua .. 1 rang nanh"""
    r_ = np.random.default_rng(sd); xuong = nm(xuong); ra = nm(vg(ra, xuong)); ng = np.cross(xuong, ra); t = np.linspace(0, 1, ring + 1); t = t if ring > 9 else 1 - (1 - t) ** 1.8; a = np.linspace(0, 2 * np.pi, seg, False); cong = r_.uniform(-.10, .16) * dai; me = r_.uniform(-.12, .12)
    be = np.interp(t, [0, .25, .55, .82, .95, 1], [.62, .88, 1, .96 - .45 * nhon, .80 - .55 * nhon, .55 - .5 * nhon]); du = np.interp(t, [0, .3, .7, .93, 1], [.95, 1, .72, .36, .16]); T_, A_ = np.meshgrid(t, a, indexing="ij"); se = lambda c, k: np.sign(c) * np.abs(c) ** k
    X = goc_ + xuong * (dai * (T_ + me * .3 * np.cos(A_) * ss(.8, 1, T_)))[..., None] + ng * (rong / 2 * be[:, None] * se(np.cos(A_), .72))[..., None] + ra * (day_ / 2 * du[:, None] * se(np.sin(A_), .8) + cong * 4 * T_ * (1 - T_) * .6)[..., None]
    v = np.vstack([X.reshape(-1, 3), goc_ + xuong * dai * (1.0 + .05 * nhon)]); f = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(ring) for j in range(seg)]; k = len(v) - 1; f += [(k, ring * seg + j, ring * seg + (j + 1) % seg) for j in range(seg)]
    o = mesh(name, the_gioi(v), f); q = lambda i, j: (j / seg * rong * 2.4, i / ring * dai); lv = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get("vertex_index", lv); uv = []
    for fc in f:
        J = [c % seg if c < k else None for c in fc]; I = [c // seg if c < k else ring + .4 for c in fc]; J = [j if j is not None else fc[1] % seg + .5 for j in J]; J = [j + seg if j < seg / 2 and max(J) - j > seg / 2 else j for j in J]; uv += [q(i, j) for i, j in zip(I, J)]
    o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, np.float32).ravel()); return o, np.r_[T_.ravel(), 1.], np.vstack([X.reshape(-1, 3), v[-1:]])


def ham_rang():
    """danh sach rang (goc, truc, ra, dai, rong, day, nhon, hang)"""
    r_ = np.random.default_rng(17); out = []
    for hang, CU, tt in (("t", CUNG_T, [(-.80, 1.1, .85, .3), (-.665, 1.2, .85, .3), (-.53, 1.25, .84, .4), (-.395, 1.75, .86, .85), (-.245, 1.20, .82, .2), (-.085, 1.45, .94, .05), (.080, 1.38, .92, .1), (.240, 1.15, .82, .25), (.395, 2.05, .90, .95), (.535, 1.25, .84, .35), (.67, 1.2, .85, .3), (.80, 1.1, .85, .3)]),
                       ("d", CUNG_D, [(-.84, 1.0, .85, .3), (-.70, 1.15, .80, .4), (-.555, 1.70, .80, .95), (-.415, 1.05, .64, .35), (-.285, 1.20, .66, .3), (-.150, 1.05, .62, .5), (-.015, 1.18, .66, .3), (.120, 1.0, .62, .4), (.265, 1.18, .66, .45), (.420, 1.50, .78, .9), (.575, 1.15, .84, .4), (.725, 1.05, .85, .3), (.86, .9, .85, .3)])):
        C = spline(CU, 400); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; L = L / L[-1] * 2 - 1
        for u, d, w, nh in tt:
            p = np.array([np.interp(u, L, C[:, i]) for i in range(3)]); q = np.array([np.interp(u + .01, L, C[:, i]) for i in range(3)]) - p; ra = nm(np.cross(q, (0, 0, 1))); ra = ra if ra[1] > -.2 and ra @ (p - (0, 3, p[2])) > 0 else -ra; xu = np.array([0, 0, -1.]) if hang == "t" else nm((0, .30, .95)); xu = nm(xu + ra * (.10 if hang == "t" else .06) + q / np.linalg.norm(q) * r_.uniform(-.16, .16) + ra * r_.uniform(-.10, .10))
            out.append((p - xu * .90 + ra * .02, xu, ra, d * 1.0 + 1.0, w, w * .72, nh, hang))
    return out


def mau_rang(t, X, hang, sd):
    n = fbm(X * (1, 1, .5), 2.2, 4, seed=sd); n2 = fbm(X, 6, 3, seed=sd + 3); r_ = np.random.default_rng(sd); k = r_.uniform(.62, 1.05); C = np.empty((len(X), 3)); C[:] = np.array((.50, .355, .195)) * k; mix = lambda C, c, w: C + (np.asarray(c) - C) * np.clip(w, 0, 1)[:, None]
    C = mix(C, np.array((.62, .51, .345)) * k, .7 * ss(.55, .95, t) * ss(-.3, .2, n)); C = mix(C, (.150, .072, .032), .85 * ss(.60, .30, t + .22 * n)); C = mix(C, (.060, .016, .012), .9 * ss(.42, .26, t + .10 * n)); C = mix(C, (.16, .085, .04), .5 * ss(.2, .5, n2 + .3 * n)); return C.clip(0, 1), (.30 + .12 * n2).clip(.15, .7)


def dat_mau(o, M, R): paint(o, "M", M); paint(o, "R", R); return o


def nuoc_dai():
    """soi dai nho keo tu dau rang tren xuong dau rang duoi; hai dau chim trong rang: (duong, ban kinh, theo ham duoi)"""
    R_ = ham_rang(); T_ = [q for q in R_ if q[-1] == "t"]; D_ = [q for q in R_ if q[-1] == "d"]; dau = lambda q, k: q[0] + q[1] * q[3] * k; out = []
    for i, j, ra, vong_ in ((3, 2, .075, .10), (8, 9, .075, .18)):
        a, b = dau(T_[i], .93), dau(D_[j], .90); t = np.linspace(0, 1, 7)[:, None]; C = a + (b - a) * t + np.array([0, .3, -.35]) * (vong_ * np.sin(t * np.pi)); out.append((C, ra * np.array([1.2, 1.0, .9, .9, 1.5, 1.0, 1.2]), False))
    return out



def luoi_nhanh(name, v, f, mat=None):
    """nhu mesh() nhung nap mang truc tiep"""
    me = bpy.data.meshes.new(name); f = np.asarray(f, np.int32); me.vertices.add(len(v)); me.vertices.foreach_set("co", np.asarray(v, np.float32).ravel()); me.loops.add(f.size); me.loops.foreach_set("vertex_index", f.ravel()); me.polygons.add(len(f))
    me.polygons.foreach_set("loop_start", np.arange(0, f.size, f.shape[1], dtype=np.int32)); me.polygons.foreach_set("use_smooth", np.ones(len(f), bool)); me.update(calc_edges=True)
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def tach(n, name): q = n.add("ShaderNodeSeparateColor"); n.t.links.new(n.attr_color(name), q.inputs[0]); return q.outputs


def meo(n, k, scale):
    """toa do bi vo meo bang noise"""
    q = n.add("ShaderNodeTexNoise"); q.inputs["Scale"].default_value = scale; q.inputs["Detail"].default_value = 3; n.t.links.new(n.co, q.inputs["Vector"]); a = n.add("ShaderNodeVectorMath", operation="SUBTRACT"); n.t.links.new(q.outputs["Color"], a.inputs[0]); a.inputs[1].default_value = (.5,) * 3; b = n.add("ShaderNodeVectorMath", operation="SCALE"); n.t.links.new(a.outputs[0], b.inputs[0]); b.inputs["Scale"].default_value = k; c = n.add("ShaderNodeVectorMath", operation="ADD"); n.t.links.new(n.co, c.inputs[0]); n.t.links.new(b.outputs[0], c.inputs[1]); return c.outputs[0]


def vat_da(name="Da", mat=False):
    """da xac: A = (hoc mat, vien mi, moi), B = (hop / bam, long may, cho nut), C = cho co gan"""
    n = Nut(name); (hoc, vien, moi_), (hop, may, nut), M = tach(n, "A"), tach(n, "B"), lambda a, b: n.math("MULTIPLY", a, b); cg = n.attr("C")
    v = n.add("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE"); v.inputs["Scale"].default_value = 24; n.t.links.new(meo(n, .045, 22), v.inputs["Vector"]); vet = M(n.ramp(n.math("DIVIDE", v.outputs["Distance"], n.math("ADD", M(nut, .013 if mat else .028), .004)), (.30, 1), (1, 0)), n.ramp(nut, (.03, 0), (.30, 1)))
    gn = lambda sc, w_: n.ramp(n.math("ABSOLUTE", n.math("SUBTRACT", n.noise(sc, 2, .45, 1.1, (1.5, 1.5, .42)), .5)), (.0, 1), (w_, 0)); gan = M(n.math("MAXIMUM", M(gn(11, .022), n.ramp(n.noise(7, 2), (.42, 0), (.6, 1))), M(gn(26, .030), n.ramp(n.noise(9.3, 2), (.5, 0), (.66, .7)))), cg)
    k_ = 1.25 if mat else 1.; b_ = .85 if mat else 1.; mau_ = lambda *c: tuple(k_ * q for q in c)
    r = n.mix(n.ramp(n.noise(9, 5), (.30, mau_(.205, .186, .176)), (.52, mau_(.30, .280, .260)), (.72, mau_(.37, .347, .320))), (.215, .155, .185), n.ramp(n.noise(5.5, 4, .6, .6), (.46, 0), (.70, .6 * b_))); r = n.mix(r, (.20, .20, .165), n.ramp(n.noise(13, 5, .65), (.5, 0), (.75, .55 * b_)))
    r = n.mix(r, (.115, .085, .145), M(gan, .5 * b_)); r = n.mix(r, (.070, .048, .056), M(hop, .78)); r = n.mix(r, (.014, .010, .012) if mat else (.012, .008, .011), M(hoc, .95)); r = n.mix(r, (.008, .006, .007), M(vien, .9))
    r = n.mix(r, n.ramp(n.noise(38, 3, .5, 0, (1, 1, .5)), (.3, (.130, .082, .083)), (.7, (.180, .122, .118))), M(moi_, .82)); r = n.mix(r, (.028, .022, .018), M(M(may, n.ramp(n.noise(230, 2, .5, 0, (.35, .35, 1)), (.30, 0), (.50, 1))), .9)); r = n.mix(r, (.030, .018, .020), M(vet, .9))
    r = n.mix(r, (.04, .03, .03), n.ramp(n.cavity(), (.40, .85), (.485, 0))); r = n.mix(r, (.52, .49, .45), M(n.ramp(n.cavity(), (.53, 0), (.62, .3)), n.math("SUBTRACT", 1., n.math("MAXIMUM", moi_, hoc))))
    r = n.mix(r, n.mix(r, (.30, .175, .150), .62), .85); r = n.mix(r, (.115, .050, .055), n.ramp(n.noise(6.5, 5, .65), (.44, 0), (.66, .72))); r = n.mix(r, (.060, .042, .030), n.ramp(n.noise(15, 6, .7), (.50, 0), (.72, .70))); r = n.mix(r, (0, 0, 0), .12); ro = n.math("ADD", n.ramp(n.noise(40, 5), (.3, .46), (.7, .68)), M(moi_, -.12)); hb = n.math("ADD", n.math("ADD", M(n.noise(330, 3), .35), M(n.voro(420), .18)), n.math("ADD", M(vet, -1.6), M(gan, .40))); return n.xong(r, ro, 0, hb, .45 if mat else .6, .0014)


# ================================================================== CANH TAY + BAN TAY (cm ban tay nguoi: x ve ngon cai, y ra dau ngon, z mu ban tay)
SC = .0186
def hop_xuong(name, a, b, ra, rb, n=18): return [tube(name, np.linspace(a, b, 6), np.linspace(ra, rb, 6), n), ellipsoid(name, a, (ra,) * 3, seg=n), ellipsoid(name, b, (rb,) * 3, seg=n)]


def tay(k, trai, xoay, cong):
    """tra ve (cao, khung ban tay, ket cau ngon). trai: tay trai; xoay: do ngua ban tay (rad); cong: he so cong ngon"""
    A, B, C, D = (np.array(p) for p in ARM[k]); d = (D - C) / np.linalg.norm(D - C); sg = 1 if trai else -1; x = np.array([sg * np.sin(xoay), -np.cos(xoay), 0]); x -= d * (x @ d); x /= np.linalg.norm(x); z = np.cross(x, d) * sg; R = np.stack([x, d, z]) * SC; W = lambda q: C + np.asarray(q, float) @ R
    M1, M2 = (A + B) / 2 + np.array([-.012 * sg * -1, .012, 0]), B + (C - B) * .35 + np.array([sg * .010, -.008, 0]); path = spline([A + (A - B) * .1, A, M1, B, M2, C, W((0, 2.2, 0))], 60); t = np.linspace(0, 1, 60); rad = np.interp(t, [0, .2, .38, .52, .60, .68, .78, .90, 1], [.057, .054, .048, .040, .039, .043, .036, .026, .016]); G = [tube("t", path, rad, 24)]
    G += [ellipsoid("e", B + np.array([0, .020, .004]), (.030, .030, .036)), *hop_xuong("r", B + (C - B) * .5, W((1.3, 1.2, 0)), .012, .0195), *hop_xuong("u", B + (C - B) * .5, W((-1.3, .8, .12)), .012, .0185)]      # khuyu, xuong quay, xuong tru
    MCP = np.array([(2.35, 8.7, .25), (.5, 9.0, .45), (-1.3, 8.5, .3), (-2.85, 7.6, -.1)]); LEN = [(4.4, 2.7, 2.2), (4.9, 3.1, 2.3), (4.5, 2.9, 2.3), (3.5, 2.2, 2.0)]; DEG = [(24, 24, 12), (32, 34, 18), (38, 42, 22), (42, 46, 24)]; LECH = (.13, .02, -.09, -.20); ngon, mong = [], []
    for i in range(4):
        q = MCP[i]; J = [q]; a = 0
        for L, g_ in zip(LEN[i], DEG[i]): a += math.radians(g_ * cong * (1 + .12 * rng.uniform(-1, 1))); q = q + L * np.array([LECH[i] * math.cos(a), math.cos(a), -math.sin(a)]); J.append(q)
        ngon.append(J); f = (.92, 1, .95, .82)[i]
        for (a_, b_), (ra, rb) in zip(zip(J, J[1:]), ((.80, .70), (.68, .58), (.57, .40))): G += hop_xuong("n", W(a_), W(b_), ra * f * SC, rb * f * SC, 14)
        G += [ellipsoid("k", W(J[0] + (0, -.1, .12)), (.92 * f * SC,) * 3), ellipsoid("k", W(J[1]), (.76 * f * SC,) * 3), ellipsoid("k", W(J[2]), (.63 * f * SC,) * 3)]
        G += hop_xuong("m", W((MCP[i][0] * .42, .8, .05)), W(MCP[i] - (0, .3, .1)), 1.0 * SC, .82 * SC, 14); mong.append((J[3], J[3] - J[2], .47 * f))
    T_ = [np.array(q, float) for q in ((1.5, 1.6, -.5), (3.7, 4.6, -1.7), (4.6, 7.4, -2.5), (4.55, 9.7, -3.4))]; ngon.append(T_)
    for a_, b_, ra, rb in zip(T_, T_[1:], (1.15, .88, .74), (.86, .72, .48)): G += hop_xuong("c", W(a_), W(b_), ra * SC, rb * SC, 14)
    mong.append((T_[3], T_[3] - T_[2], .60)); Rn = R.T / SC * (1, 1, np.sign(np.linalg.det(R)))
    G += [ellipsoid("th", W((2.2, 3.7, -.9)), np.array((1.25, 2.6, 1.0)) * SC, rot=Rn), ellipsoid("hy", W((-1.95, 3.4, -.75)), np.array((.95, 2.8, .95)) * SC, rot=Rn), ellipsoid("lb", W((0, 5, -.05)), np.array((2.9, 4.2, .85)) * SC, rot=Rn)]
    o = fuse(G, .0030 if NHANH else .0024, 5, "cao_tay_" + k); Ri = np.linalg.inv(R); dau_ngon = np.array([m[0] for m in mong]); toi = {}

    def khac(P, N):
        q = (P - C) @ Ri; h = np.zeros(len(P)); nz = N @ z; m = ss(1.5, 3, q[:, 1]) * (1 - ss(8.3, 9.2, q[:, 1])) * ss(.1, .5, nz)
        for M_ in MCP: L = np.abs(q[:, 0] - (M_[0] * .35 + M_[0] * .65 * np.clip(q[:, 1] / 8.5, 0, 1.2))); h += .13 * g(L, .26) * m
        for J in ngon[:4]:
            for j in (1, 2):
                r_ = np.linalg.norm(q - J[j], axis=1); u_ = J[j + 1] - J[j - 1]; u_ /= np.linalg.norm(u_); s_ = (q - J[j]) @ u_; h += (-.045 * np.abs(np.cos(s_ * 9)) ** 6) * (r_ < 1.3) * g(s_, .5)
        ph = np.zeros(len(P)); mg = np.zeros(len(P))
        for (e_, dr, w_) in mong:       # mong tay: tam det, dau nhon
            dr = dr / np.linalg.norm(dr); up = np.array([0, 0, 1.]) - dr * dr[2]; up /= np.linalg.norm(up); sd = np.cross(dr, up); v = q - e_; a_, b_, c_ = v @ dr, v @ sd, v @ up; k_ = (1 - ss(.85, 1.0, np.sqrt((b_ / w_) ** 2 + ((a_ + .18) / .72) ** 2))) * (c_ > .22 * w_) * (np.abs(c_) < 1.2); mg = np.maximum(mg, k_); ph = np.maximum(ph, np.exp(-(np.linalg.norm(v, axis=1) / 2.6) ** 2)); h += .06 * k_ - .05 * g(np.sqrt((b_ / w_) ** 2 + ((a_ + .18) / .72) ** 2) - 1.08, .10) * (c_ > .05) * (np.abs(c_) < 1.2)
        gan = ss(.80, .97, ridged(P + .015 * fbm(P, 25, 2, seed=3)[:, None], 13, 2, .5, 17)) * ss(-.3, .4, nz + N[:, 1] * -.5); t_ = seg_dist(P, B, C) ; h += .10 * gan * (t_ < .2) + .10 * fbm(P, 30, 4, seed=4); toi.update(gan=gan, mg=mg, ph=ph); return P + N * (h * SC * .62)[:, None]
    deform(o, khac); n = len(o.data.vertices); paint(o, "A", np.stack([toi["mg"] * .55, np.zeros(n), np.zeros(n)], -1)); paint(o, "B", np.stack([np.clip(.16 + toi["ph"] * .70 + .55 * ss(-.05, .45, fbm(verts(o) * (1, 1, .45), 9, 4, seed=6)) + .25 * ss(.0, .5, fbm(verts(o) * (1, 1, .3), 30, 3, seed=16)), 0, .9), np.zeros(n), np.zeros(n)], -1)); paint(o, "C", np.ones(n)); o.data.materials.append(vat_da("Da_" + k))
    i = int(np.argmin(np.linalg.norm(path - (C + (B - C) * (.10 if k == "f1" else .14)), axis=1))); return o, path[i], path[i + 1] - path[i - 1], x


def vong(c, tr, x, r, r2, cuon, name, n, m, mat, det=0.):
    """vong co tay quanh truc tr"""
    tr = tr / np.linalg.norm(tr); x = x - tr * (x @ tr); x /= np.linalg.norm(x); y = np.cross(tr, x); a = np.linspace(0, 2 * np.pi * cuon, n * int(np.ceil(cuon)), cuon % 1 != 0); w = (a / (2 * np.pi) - cuon / 2) * r2 * 1.7 * (cuon > 1); C = c + x * (np.cos(a) * r * 1.13)[:, None] + y * (np.sin(a) * r)[:, None] + tr * (w + .003 * np.sin(a * 2 + 1))[:, None]
    if cuon > 1: return tube(name, C, r2, m, up=tr, mat=mat, sec=(lambda A, t: 1 + det * np.cos(A * 3 + t * 260)) if det else None)
    a = np.linspace(0, 2 * np.pi, m, False); X = C[:, None] + ((C - c) / np.linalg.norm(C - c, axis=1)[:, None])[:, None] * (np.cos(a) * r2)[None, :, None] + tr * (np.sin(a) * r2 * (1.25 if det else 1))[None, :, None]; X = np.concatenate([X, X[:1]]); return grid(name, np.concatenate([X, X[:, :1]], 1), mat)


def luoi_dat(o, P): o.data.vertices.foreach_set("co", np.asarray(P, np.float32).ravel()); o.data.update()
def luoi_o(m, n): i, j = np.meshgrid(np.arange(m - 1), np.arange(n - 1), indexing="ij"); i, j = i.ravel(), j.ravel(); return np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], -1)
def do_uv(o, X, k=1.):
    """UV theo kich thuoc that (m) cho luoi (m, n, 3): moi o giu ti le, k = he so do net"""
    X = np.asarray(X); m, n = X.shape[:2]; a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2).mean(0))] * k; b = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=2).mean(1))] * k; lv = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get("vertex_index", lv); u = o.data.uv_layers.active or o.data.uv_layers.new(name="UVMap"); u.data.foreach_set("uv", np.stack([a[lv % n], b[lv // n]], -1).astype(np.float32).ravel())


def vat_vai(name, mau, k=1., soi=58):
    """mau: ba mau RGB. A = (bui / toi o goc, mep soi, vet)"""
    n = Nut(name); (goc, mep, vet) = tach(n, "A"); M = lambda a, b: n.math("MULTIPLY", a, b); r = n.ramp(n.noise(7, 6, .62), (.30, mau[0]), (.5, mau[1]), (.72, mau[2])); r = n.mix(r, tuple(.42 * c for c in mau[0]), n.ramp(n.cavity(), (.42, .85), (.495, 0))); r = n.mix(r, tuple(1.7 * c + .02 for c in mau[2]), n.ramp(n.cavity(), (.51, 0), (.60, .55)))
    r = n.mix(r, tuple(.35 * c for c in mau[0]), M(goc, .85)); r = n.mix(r, (.10, .085, .07), M(mep, .4)); r = n.mix(r, (.040, .017, .014), M(vet, .4)); w = n.add("ShaderNodeTexWave", bands_direction="Z"); w.inputs["Scale"].default_value = soi; w2 = n.add("ShaderNodeTexWave", bands_direction="X"); w2.inputs["Scale"].default_value = soi; [n.t.links.new(n.co, q.inputs["Vector"]) for q in (w, w2)]
    return n.xong(r, n.ramp(n.noise(20, 5), (.3, .74), (.7, .95)), 0, n.math("ADD", n.math("ADD", M(w.outputs[1], .07), M(w2.outputs[1], .07)), M(n.noise(48, 5, .65), 1.5)), .5, .0022)


def ghep_uv(o, margin=.003, kieu="ANY"):
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=margin, rotate=True, rotate_method=kieu, scale=True); bpy.ops.object.mode_set(mode="OBJECT"); return o


def day_xa(o, i): o.data.transform(Matrix.Translation((4. * (i % 6), 4. * (i // 6), 0)))       # tach roi cac manh khi nuong de tia khong trung nham
def keo_ve(o): P = verts(o); P[:, :2] -= 4 * np.round(P[:, :2] / 4); luoi_dat(o, P)


def lay_uv(o): u = np.empty(len(o.data.loops) * 2, np.float32); o.data.uv_layers.active.data.foreach_get("uv", u); return u.reshape(-1, 2)
def dat_uv(o, u): (o.data.uv_layers.active or o.data.uv_layers.new(name="UVMap")).data.foreach_set("uv", np.asarray(u, np.float32).ravel())


def chuan_uv(o, k=1.):
    """doi ti le UV cho 1 don vi UV = 1/k met tren mat"""
    me = o.data; me.calc_loop_triangles(); t = np.array([x.loops for x in me.loop_triangles]); w = np.array([x.vertices for x in me.loop_triangles]); P, u = verts(o), lay_uv(o); a3 = np.linalg.norm(np.cross(P[w[:, 1]] - P[w[:, 0]], P[w[:, 2]] - P[w[:, 0]]), axis=1).sum(); q = u[t]; e, f = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; a2 = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum(); dat_uv(o, u * math.sqrt(a3 / a2) * k); return o


def xoa_dinh(o, m):
    b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.verts[i] for i in np.nonzero(m)[0]], context="VERTS"); b.to_mesh(o.data); b.free(); return o


def cum_lon(o):
    """giu cum dinh lien thong lon nhat"""
    n = len(o.data.vertices); e = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", e); e = e.reshape(-1, 2); c = np.arange(n)
    while True:
        m = np.minimum(c[e[:, 0]], c[e[:, 1]]); d = c.copy(); np.minimum.at(d, e[:, 0], m); np.minimum.at(d, e[:, 1], m); d = d[d]
        if (d == c).all(): break
        c = d
    k, q = np.unique(c, return_counts=True); return xoa_dinh(o, c != k[q.argmax()]) if len(k) > 1 else o


def huong(o, goc_=None, vao=False):
    """lat mat neu phap tuyen khong huong ra xa goc_ (diem, None = tam khoi; z = None: truc dung). vao: mat nhin thay la mat trong"""
    n = len(o.data.polygons); c, m, a = (np.empty(n * k, np.float32) for k in (3, 3, 1)); o.data.polygons.foreach_get("center", c); o.data.polygons.foreach_get("normal", m); o.data.polygons.foreach_get("area", a); c, m = c.reshape(-1, 3), m.reshape(-1, 3); q = (c * a[:, None]).sum(0) / a.sum() if goc_ is None else np.array([0. if x is None else x for x in goc_]); d = c - q
    if goc_ is not None and goc_[2] is None: d[:, 2] = 0
    if ((d * m).sum(1) * a).sum() * (-1 if vao else 1) < 0: o.data.flip_normals()
    return o


def nuong(low, highs, name, size, cage, two_sided=False):
    """nhu bake() cua bo_dung nhung gop nham + kim loai mot luot va AO nuong o nua co anh: nhanh gap 3"""
    s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.use_denoising = False; s.cycles.use_adaptive_sampling = False; s.render.threads_mode = "FIXED"; s.render.threads = 5; t0 = time.time(); mats = {m for h in highs for m in h.data.materials if m}
    B = s.render.bake; B.use_selected_to_active = True; B.cage_extrusion = cage; B.max_ray_distance = cage * 2.5; B.margin = 12; B.margin_type = "EXTEND"; an = [o for o in s.objects if o not in highs and o != low and not o.hide_render]
    for o in an: o.hide_render = True
    low.hide_render = False; tgt = bpy.data.materials.new("_nuong"); tgt.use_nodes = True; low.data.materials.clear(); low.data.materials.append(tgt); low.data.polygons.foreach_set("material_index", [0] * len(low.data.polygons)); nt = tgt.node_tree.nodes.new("ShaderNodeTexImage"); tgt.node_tree.nodes.active = nt
    for o in s.objects: o.select_set(o in highs or o == low)
    bpy.context.view_layer.objects.active = low

    def anh(ten, n, data): i = bpy.data.images.new(ten, n, n, alpha=False); i.colorspace_settings.name = "Non-Color" if data else "sRGB"; return i
    def di(kind, i, spp, m=12): nt.image = i; B.margin = m; s.cycles.samples = spp; bpy.ops.object.bake(type=kind, use_clear=True); return pixels(i).copy()
    keep = []
    for m in mats:
        t = m.node_tree; p = next(x for x in t.nodes if x.type == "BSDF_PRINCIPLED"); o = next(x for x in t.nodes if x.type == "OUTPUT_MATERIAL"); e = t.nodes.new("ShaderNodeEmission"); c = t.nodes.new("ShaderNodeCombineColor"); noi = lambda q, d: t.links.new(q.links[0].from_socket, d) if q.is_linked else setattr(d, "default_value", q.default_value)
        m.cycles.emission_sampling = "NONE"; noi(p.inputs["Base Color"], e.inputs[0]); noi(p.inputs["Roughness"], c.inputs[1]); noi(p.inputs["Metallic"], c.inputs[2]); keep.append((t, p, o, e, c)); t.links.new(e.outputs[0], o.inputs[0])
    print("  bat dau %.0fs" % (time.time() - t0)); bc = anh("bc", size, False); di("EMIT", bc, 2); print("  BC %.0fs" % (time.time() - t0)); save_png(bc, os.path.join(TEX, name + "_BC.png"))
    for t, p, o, e, c in keep: t.links.new(c.outputs[0], e.inputs[0])
    w = anh("w", size, True); rm = di("EMIT", w, 1)
    for t, p, o, e, c in keep: t.links.new(p.outputs[0], o.inputs[0]); t.nodes.remove(e); t.nodes.remove(c)
    nm = anh("nm", size, True); print("  RM %.0fs" % (time.time() - t0)); di("NORMAL", nm, 2); print("  N %.0fs" % (time.time() - t0)); save_png(nm, os.path.join(TEX, name + "_N.png"))
    a = anh("ao", size // 2, True); x = di("AO", a, 12, 8)[..., 0]; x = (x + np.roll(x, 1, 0) + np.roll(x, 1, 1) + np.roll(x, (1, 1), (0, 1))) / 4; x = np.roll(x, (-1, -1), (0, 1)) * .5 + x * .5; k = np.linspace(-.25, size / 2 - .75, size).clip(0, size / 2 - 1.001); i = k.astype(int); f = k - i; x = x[i] * (1 - f)[:, None] + x[i + 1] * f[:, None]; x = x[:, i] * (1 - f) + x[:, i + 1] * f
    q = anh("orm", size, True); q.pixels.foreach_set(np.stack([x, rm[..., 1], rm[..., 2], np.ones_like(x)], -1).astype(np.float32).ravel()); save_png(q, os.path.join(TEX, name + "_ORM.png"))
    for im in (bc, nm, w, a, q): bpy.data.images.remove(im)
    for o in an: o.hide_render = False
    B.use_selected_to_active = False; low.data.materials.clear(); low.data.materials.append(game_material(name, False, two_sided)); low.data.update(); print("NUONG %s %d trong %.0fs" % (name, size, time.time() - t0)); return low


# ================================================================== VAI
DEN = ((.020, .020, .023), (.036, .035, .038), (.062, .060, .062)); NAU = ((.030, .021, .019), (.056, .038, .033), (.095, .068, .058)); DAM = ((.022, .014, .013), (.044, .027, .024), (.078, .050, .043)); HONG = ((.044, .029, .029), (.088, .056, .053), (.150, .098, .090))
KHO = []                                                  # cac manh: (cao, thap)
def manh(name, fn, lo, hi, mat, day=.004, k=1., nhan=.5, toi=None, lat=False):
    """mot manh vai tu ham mat fn(u, v) -> diem: ban thap lo=(nu, nv), ban cao hi. nhan: do nhan; toi(u, v): cho toi / ban"""
    def lay(nu, nv): u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv)); return u, v, fn(u, v)
    u, v, X = lay(*lo); L = grid("thap_" + name, X); do_uv(L, X, k); u, v, Y = lay(*hi); H = luoi_nhanh("cao_" + name, Y.reshape(-1, 3), luoi_o(hi[1], hi[0]), mat); P = verts(H); N = normals(H); deu = name.startswith("mu_"); a_, b_ = (P, P) if deu else (P * (1, 1, .45), P * (1, 1, .4)); h = day * nhan * (1.6 * fbm(a_, 7 if deu else 16, 4, seed=len(KHO)) + .9 * (ridged(b_, 7 if deu else 24, 3, seed=len(KHO) + 9) - .4)) + .0011 * fbm(P, 90, 3, seed=5)
    luoi_dat(H, P + N * h[:, None]); u, v = u.ravel(), v.ravel(); t = toi(u, v) if toi else ss(.12, 0, v); paint(H, "A", np.stack([np.clip(t, 0, 1), ss(.93, 1, v) + .5 * ss(.03, 0, np.minimum(u, 1 - u)), ss(.15, .5, fbm(P, 5, 3, seed=31))], -1).clip(0, 1))
    if lat: L.data.flip_normals(); H.data.flip_normals()
    KHO.append((H, L)); return H, L


def soc(i, goc_, T, L, w, ra, seed):
    """mot soc gie treo tu goc_, rong w, dai L"""
    r_ = np.random.default_rng(seed); ph, am = r_.uniform(0, 6, 4), r_.uniform(.6, 1.3, 4); lech = r_.uniform(-.05, .05); Ty = np.array([T[0], T[1], 0]); Ty /= np.linalg.norm(Ty); nt = np.sin(np.arange(9) * 2.4 + ph[0]) * .16

    def fn(u, v):
        be = (1 - .30 * v - .62 * ss(.62, 1, v)) * (1 + np.interp(v, np.linspace(0, 1, 9), nt)); x = (u - .5) * w * be; da = 1 - .13 * np.abs(np.sin(u * 7 + ph[1])) * (u > .02); z = -L * v * (1 - (1 - da) * ss(.5, 1, v)); o_ = .012 * am[0] * np.sin(u * 5 + ph[2]) * (.3 + v) + .030 * am[1] * np.sin(v * 4 + ph[3]) * v + ra * v
        return goc_ + Ty * (x + lech * v ** 1.5)[..., None] + np.array([0, 0, 1.]) * z[..., None] + np.cross(Ty, (0, 0, 1.)) * o_[..., None]
    return fn


def mep_rach(sd, K, ngan=.80, dai_=1.08, khe=(.10, .34), dai_them=.22, xeo_=.20, rung=.035):
    """mep vai rach khong deu, K cot: tra ve (vi tri cot 0..1, he so dai). Tung manh rong hep khac nhau, giua hai manh la khe rach hep; co manh dai lech han"""
    r_ = np.random.default_rng(sd); L, B = [], []
    while len(L) < K:
        m = int(r_.choice([2, 3, 4, 5], p=[.36, .36, .20, .08])); goc_ = r_.uniform(ngan, dai_) + (dai_them * r_.uniform(.4, 1) if m < 4 and r_.random() < .35 else 0); xeo = r_.uniform(-xeo_, xeo_); L += [goc_ + xeo * (i / (m - 1) - .5) + r_.uniform(-rung, rung) for i in range(m)] + [goc_ - r_.uniform(*khe)]; B += [r_.uniform(.18, .40)] + list(r_.uniform(.45, 1.45, m - 1) * (.5 if m == 2 else 1)) + [r_.uniform(.15, .35)]
    B = np.array(B[:K]); B[0] = 0; p = np.cumsum(B); return p / p[-1], np.array(L[:K])


# ================================================================== MU TRUM VAI, AO CHOANG
# mep truoc mu (toa do mat, cm): tu duoi-phai boss vong qua dinh sang duoi-trai. Nam o v = 0
MEP = np.array([(-11.6, 3.6, -9.6), (-10.2, 5.4, -5.2), (-9.9, 6.4, -1.2), (-9.5, 7.0, 3.2), (-8.6, 7.4, 8.2), (-7.6, 7.7, 13.0), (-6.5, 8.0, 17.4), (-4.7, 8.7, 21.2), (-2.2, 9.6, 23.5), (.2, 9.9, 24.3), (2.6, 9.5, 23.3), (4.9, 8.7, 20.8), (6.7, 8.0, 17.0), (7.9, 7.7, 12.6), (8.9, 7.4, 7.8), (9.8, 7.0, 2.8), (10.1, 6.4, -1.6), (10.4, 5.4, -5.6), (12.0, 3.6, -10.2)])
GIUA = np.array([(-17.6, -.6, -9.2), (-15.4, .5, -5.6), (-13.8, 1.2, -1.6), (-12.6, 1.6, 3.6), (-11.3, 1.8, 9.0), (-10.0, 1.9, 14.0), (-8.4, 2.0, 19.0), (-6.0, 2.2, 23.4), (-3.0, 3.0, 26.0), (.1, 3.2, 27.0), (3.2, 3.0, 25.9), (6.2, 2.2, 23.2), (8.6, 2.0, 18.7), (10.2, 1.9, 13.7), (11.6, 1.8, 8.6), (12.9, 1.6, 3.2), (14.0, 1.2, -2.0), (15.8, .5, -6.0), (18.0, -.6, -9.8)])
SAU = np.array([(-17.0, -7.4, -9.0), (-15.0, -7.5, -5.0), (-13.6, -7.8, -1.0), (-12.0, -8.0, 4.0), (-10.4, -8.2, 9.0), (-8.8, -8.5, 13.6), (-7.0, -8.8, 16.2), (-4.8, -9.0, 18.4), (-2.4, -9.2, 19.8), (.1, -9.3, 20.3), (2.6, -9.2, 19.7), (5.0, -9.0, 18.2), (7.2, -8.8, 15.8), (9.0, -8.5, 13.2), (10.6, -8.2, 8.6), (12.2, -8.0, 3.6), (13.8, -7.8, -1.4), (15.4, -7.5, -5.4), (17.4, -7.4, -9.4)])
TC_ = np.linspace(0, 1, 401); MEP_, GIUA_, SAU_ = (spline(q, 401) for q in (MEP, GIUA, SAU))
def lay_d(A_, u): return np.stack([np.interp(u, TC_, A_[:, i]) for i in range(3)], -1)
KM_ = 96; RACH_MU = mep_rach(21, KM_, -.1, .9, (.1, .8), .9); RACH_G = mep_rach(4, 26, .0, 1.0, (.2, .6), .6)


def mu_vai(u, v):
    """mu trum: v 0 = mep truoc rach, .5 = duong bao ngoai, 1 = sau gay"""
    E_, G_, S_ = lay_d(MEP_, u), lay_d(GIUA_, u), lay_d(SAU_, u); a, b = np.clip(v * 2, 0, 1) * np.pi / 2, np.clip(v * 2 - 1, 0, 1) * np.pi / 2
    C1 = np.stack([E_[..., 0], G_[..., 1], E_[..., 2]], -1); C2 = np.stack([S_[..., 0], G_[..., 1], S_[..., 2]], -1); co_, si, co2, si2 = (x[..., None] for x in (np.cos(a), np.sin(a), np.cos(b), np.sin(b)))
    p = C1 + (E_ - C1) * co_ + (G_ - C1) * si; t = np.clip(v * 2, 0, 1)[..., None]; p = p * .62 + (E_ + (G_ - E_) * t) * .38; p = np.where((v <= .5)[..., None], p, C2 + (G_ - C2) * co2 + (S_ - C2) * si2)
    s = np.abs(u - .5) * 2; ra = nm3((G_ - np.array([0, 0, 9.])) * (1, 0, 1)); f = 1.6 * np.sin(u * 38 + 2.2 * np.sin(u * 13) + 1.6 * v) * ss(.25, .8, s) * ss(0, .25, v) + .35 * np.sin(v * 9 + u * 17) * ss(.1, .5, v) - .30 * g(u - .5, .012) * ss(.02, .1, v)      # nep ru, duong may giua lom
    f += .45 * np.sin(p[..., 2] * .62 + 5 * np.sin(u * 9) + p[..., 1] * .3) * ss(.55, 1, s) * ss(.05, .35, v); p = p + ra * f[..., None]
    u0 = np.linspace(0, 1, KM_); r_ = np.interp(u, u0, RACH_MU[1]) * ss(0, .02, np.minimum(u, 1 - u) + .01); vm = ss(.30, .16, np.abs(u - .5)); r_ = r_ * (1 - .70 * vm) + .12 * vm; w = 1 - ss(0, .16, v); vao = nm3((np.array([.1, 7.5, 8.]) - E_) * (1, .15, 1)); xuong = np.array([0, .1, -1.]); p = p + (vao * .55 + xuong * .45) * (w * (r_ * (1.0 + .5 * np.sin(u * 37 + 1)) - .30))[..., None]      # rang cua chia vao trong va xuong
    gau = ss(.10, 0, u) + ss(.90, 1, u); p = p + (np.array([0, .15, -1.]) * 3.6 + ra * .8) * (gau * (np.interp(v, np.linspace(0, 1, 26), RACH_G[1]) - .4))[..., None]
    return the_gioi(p)
def tranh_da(X, cach, truc=(0, -1.12)):
    """day vai ra ngoai da (nguc, vai) cho khoi lot, theo phuong ngang"""
    P = X.reshape(-1, 3).copy(); n = P * (1, 1, 0) - (truc[0], truc[1], 0); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9
    for _ in range(6): d = HD(cuc_bo(P).astype(F)).astype(float); P += n * (np.clip(cach - d, 0, 3) * S * .9)[:, None]
    return P.reshape(X.shape)
def nm3(v): return v / (np.linalg.norm(v, axis=-1)[..., None] + 1e-9)


RACH_D = mep_rach(15, 22, .0, .8, (.1, .5), .4); RACH_P = mep_rach(38, 17, .0, .8, (.1, .5), .4); KA = 84; RACH_AO = mep_rach(5, KA, .70, 1.05, (.22, .55), .30, .45, .12)
def ao_choang(u, v):
    """ao choang phu vai, ho truoc nguc; gau rach"""
    u0 = np.linspace(0, 1, KA); L = np.interp(u, u0, RACH_AO[1]); w_ = ss(.35, .8, v); u1 = u * (1 - w_) + np.interp(u, u0, RACH_AO[0]) * w_; e1, e2 = ss(.06, 0, u), ss(.94, 1, u); r1, r2 = np.interp(v, RACH_D[0], RACH_D[1]) - .3, np.interp(v, RACH_P[0], RACH_P[1]) - .3; mo_ = 98 - 72 * ss(0, .58, v); a = np.radians(mo_ + (360 - 2 * mo_) * u1) + .12 * (e1 * r1 - e2 * r2); k = v * (1 + (L - 1) * ss(.55, 1, v)) * (1 - .40 * ss(.76, .86, u)); B_ = np.array([(1.478, -1.300, .165, .135), (1.466, -1.285, .27, .19), (1.435, -1.265, .37, .25), (1.36, -1.250, .415, .285), (1.27, -1.235, .425, .295), (1.18, -1.215, .435, .295), (1.08, -1.20, .45, .295)]); q = np.stack([np.interp(k * 6, np.arange(7), B_[:, i]) for i in range(4)], -1); tr = g(np.sin(a / 2), .42)
    f = (.017 * np.sin(a * 11 + 2 * np.sin(a * 3)) + .010 * np.sin(a * 23 + 7 * v)) * ss(.12, .5, v); z = q[..., 0] - .05 * tr * ss(.0, .3, v) - np.maximum(k - 1, 0) * .5 + .010 * np.sin(a * 7) * v - .030 * (e1 * r1 + e2 * r2) * ss(0, .1, v)
    return tranh_da(np.stack([(q[..., 2] + f) * np.sin(a) * (1 + .12 * tr * v), q[..., 1] - (q[..., 3] + f + .015 * tr) * np.cos(a), z], -1), .95)


VOM = np.array([(1.338, 0, -1.200, .420, .300), (1.312, 0, -1.197, .425, .310), (1.275, 0, -1.180, .385, .275), (1.225, 0, -1.155, .335, .212), (1.16, .01, -1.125, .315, .190), (1.09, .01, -1.095, .315, .185), (1.02, .02, -1.065, .325, .19), (.95, .03, -1.04, .34, .20)])
KV = 46; VAY = mep_rach(46, KV, .78, 1.03, (.10, .32), .18)
def vay(u, v):
    """than vay: v doc xuong, gau rach khong deu"""
    u0 = np.linspace(0, 1, KV); L = np.interp(u, u0, VAY[1]); w_ = ss(.35, .75, v); u = u * (1 - w_) + np.interp(u, u0, VAY[0]) * w_; k = v * (1 + (L - 1) * ss(.6, 1, v)) * 7 * (1 - .60 * ss(.22, .29, u) * ss(.50, .43, u)); Q = np.stack([np.interp(k, np.arange(8), VOM[:, i]) for i in range(5)], -1); Q[..., 0] -= .10 * np.maximum(k - 7, 0); a = (u - .5) * math.radians(290); z = Q[..., 0] + (.060 * np.sin(a) ** 2 - .035 * g(a - .1, .35) + .016 * (np.interp(u, np.linspace(0, 1, 60), mep_rach(9, 60)[1]) - .8)) * (1 - ss(0, .30, v))
    f = .012 * np.sin(a * 13 + 2 * np.sin(z * 9)) * ss(.02, .2, v) + .010 * (np.sin(z * 62 + 3.6 * np.sin(a * 1.6 + .6) + 2.2 * a + 1.3 * np.sin(a * 4.1)) - .3) * ss(.15, .3, v) * ss(.85, .6, v) + .020 * np.sin(a * 9 + z * 5) * ss(.4, .9, v)
    return tranh_da(np.stack([Q[..., 1] + (Q[..., 3] + f) * np.sin(a), Q[..., 2] - (Q[..., 4] + f) * np.cos(a), z], -1), .42)


def tay_ao(k):
    """tay ao rach cut"""
    A, B = np.array(ARM[k][0]), np.array(ARM[k][1]); d = (B - A) / np.linalg.norm(B - A); x = np.cross(d, (0, 1, 0)); x /= np.linalg.norm(x); y = np.cross(d, x); rc = mep_rach(3, 25, .72, 1.05, (.12, .35), .25)
    def fn(u, v):
        a = u * 2 * np.pi; r_ = np.interp(v, [0, .3, .6, 1], [.075, .092, .085, .080]) * (1 + .07 * np.sin(a * 5 + v * 3) * v + .05 * np.sin(a * 11 + v * 6) * v); l = .06 + .15 * v * (1 + (np.interp(u, np.linspace(0, 1, 25), rc[1]) - 1) * ss(.5, 1, v)); return A + d * l[..., None] + x * (r_ * np.cos(a))[..., None] + y * (r_ * np.sin(a))[..., None]
    return fn


def vat_mu():
    """vai tho day nau xam: A nhu vat_vai; D = (duong may, lo thung, mui chi)"""
    n = Nut("Vai_mu"); (goc, mep, vet), (may, thung, chi) = tach(n, "A"), tach(n, "D"); M = lambda a, b: n.math("MULTIPLY", a, b); r = n.ramp(n.noise(6, 6, .65), (.28, (.020, .016, .012)), (.48, (.058, .046, .034)), (.70, (.118, .094, .068)))
    r = n.mix(r, (.060, .058, .048), n.ramp(n.noise(3.2, 4), (.45, 0), (.7, .6))); w, w2 = n.add("ShaderNodeTexWave", bands_direction="Z"), n.add("ShaderNodeTexWave", bands_direction="X")
    for q in (w, w2): q.inputs["Scale"].default_value = 100; q.inputs["Distortion"].default_value = 4.6; q.inputs["Detail"].default_value = 2; q.inputs["Detail Scale"].default_value = 1.2; n.t.links.new(n.co, q.inputs["Vector"])
    det = n.math("MULTIPLY", w.outputs[1], w2.outputs[1]); r = n.mix(r, (.012, .010, .008), n.ramp(det, (.0, .20), (.35, 0))); r = n.mix(r, (.17, .14, .10), n.ramp(n.cavity(), (.53, 0), (.66, .10))); r = n.mix(r, (.010, .008, .006), n.ramp(n.cavity(), (.42, .85), (.495, 0)))
    r = n.mix(r, (.012, .009, .007), M(goc, .85)); r = n.mix(r, (.20, .165, .115), M(mep, .5)); r = n.mix(r, (.052, .018, .013), M(vet, .55)); r = n.mix(r, (.010, .008, .006), M(may, .8)); r = n.mix(r, (.26, .21, .14), M(chi, .75)); r = n.mix(r, (.0012, .001, .001), thung)
    return n.xong(r, n.ramp(n.noise(20, 5), (.3, .78), (.7, .96)), 0, n.math("ADD", n.math("ADD", M(det, .13), M(n.noise(48, 5, .65), 1.6)), n.math("ADD", M(chi, .8), M(may, -.8))), .6, .0024)


LO_THUNG = [(.415, .055, .85, .42, .5), (.60, .06, .55, .38, -.4), (.70, .16, .7, .3, .9), (.24, .13, .6, .35, .2), (.86, .10, .8, .45, 1.2), (.33, .30, .5, .3, .4)]      # (u, v, nua dai cm, nua rong cm, goc)
def dung_mu():
    vm_ = vat_mu(); hi = (561, 230) if not NHANH else (420, 170); H, L = manh("mu_vai", mu_vai, (93, 15), hi, vm_, .009, 1., .5, toi=lambda u, v: np.maximum(ss(.62, .95, v), .0))
    u, v = np.meshgrid(np.linspace(0, 1, hi[0]), np.linspace(0, 1, hi[1])); u, v = u.ravel(), v.ravel(); P = verts(H); N = normals(H); p = cuc_bo(P); th = np.zeros(len(P)); G_ = lambda u0, v0: cuc_bo(mu_vai(np.array([[u0]]), np.array([[v0]]))[0, 0])
    for u0, v0, a, b, go in LO_THUNG: c = G_(u0, v0); e1 = nm(G_(u0 + .01, v0) - c); e2 = nm(vg(G_(u0, v0 + .02) - c, e1)); q = p - c; x, y = q @ e1, q @ e2; x, y = x * math.cos(go) + y * math.sin(go), y * math.cos(go) - x * math.sin(go); r_ = np.hypot(x / a, y / b) + .35 * fbm(p, 1.6, 3, seed=5); th = np.maximum(th, 1 - ss(.85, 1.05, r_)); 
    dai = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mu_vai(np.full((1, 200), .5), np.linspace(0, 1, 200)[None])[0], axis=0), axis=1))] / S; may = np.zeros(len(P)); chi = np.zeros(len(P))
    for u0, v1 in ((.5, 1.), (.735, .75), (.19, .6)):
        du = (u - u0 - .006 * np.sin(v * 14 + u0 * 9)) * 75.; s = np.interp(v, np.linspace(0, 1, 200), dai); m_ = ss(v1, v1 - .08, v) * ss(.01, .03, v); may = np.maximum(may, g(du, .10) * m_); k_ = s / .95; f_ = (k_ - np.round(k_)) * .95 + .35 * du; chi = np.maximum(chi, (1 - ss(.07, .13, np.abs(f_))) * (np.abs(du) < .50) * m_ * (_hash(np.stack([np.round(k_).astype(np.int64)] * 3, -1), 3) % 7 > 0))
    sut = ss(.05, .0, v) * (.5 + .5 * np.sin(u * 900 + 5 * np.sin(u * 77))); h = -.010 * th - .0035 * may + .0028 * chi; luoi_dat(H, P + N * h[:, None]); paint(H, "D", np.stack([may, th, chi], -1)); H.data.color_attributes["A"]
    r_ = np.random.default_rng(8)                              # soi chi, manh tua o mep truoc mu
    for j in range(90):
        u0 = np.clip((j + r_.uniform(.1, .9)) / 90, .01, .99); p0 = G_(u0, .012); ngang = nm(G_(min(u0 + .01, 1), .0) - G_(max(u0 - .01, 0), .0)); vao = nm(np.array([.1, 7.8, 8.]) - p0); dau_ = abs(u0 - .5) < .22; dai_ = r_.uniform(.4, 1.4) * (1 if dau_ else 1.3); hg = nm(np.array([0, .15, -1.]) * (1.0 if dau_ else 1.3) + vao * .45 + ngang * r_.uniform(-.3, .3)); w = r_.uniform(.06, .16); cg = r_.uniform(-.5, .5)
        def tua(u, v, p0=p0, ng=ngang, hg=hg, d=dai_, w=w, cg=cg): x = (u - .5) * 2 * w * (1 - .85 * v); return the_gioi(p0 - vao * .15 + ng * (x + cg * v * v)[..., None] + hg * (d * v)[..., None])
        manh("mu_tua%d" % j, tua, (2, 3), (8, 30), vm_, .002, .8, .6, toi=lambda u, v: .15 + 0 * v)
    for H_, _ in KHO:
        if H_.name.startswith("cao_mu_tua"): paint(H_, "D", np.zeros((len(H_.data.vertices), 3)))
    return vm_


# ================================================================== TOC: soi den bet, lon manh
ROI = np.array([0, math.sin(CUI), -math.cos(CUI)])
def lon(sd, s, a, xa, z1, r_, song=1., nho=0.):
    """mot lon toc (toa do mat): s 0..1 vi tri chan toc tu ngoi ra thai duong, a 0 sau .. 1 truoc, xa 0..1 do xoe ngang, z1 cao do ngon"""
    J = lambda k: r_.uniform(-k, k) * .6; Q = [(sd * (.5 + 4.3 * s), 7.0 - 2.6 * s, 24.0 - 2.4 * s * s), (sd * (2.6 + 3.2 * s + .5 * xa), 7.6 - 2.2 * s + nho, 20.8 - .8 * s), (sd * (5.5 + .9 * xa), np.interp(a, [0, 1], [1.2, 6.9]) + nho, 16.2 + J(.6)), (sd * (6.2 + 1.5 * xa), np.interp(a, [0, 1], [.8, 6.7]), 9.5 + J(.8)), (sd * (5.6 + 2.8 * xa), np.interp(a, [0, 1], [1.6, 6.8]), 2.5 + J(.8)), (sd * (5.2 + 4.2 * xa) + J(.6), np.interp(a, [0, 1], [3.6, 7.6]), -4.5)]
    p = np.array(Q[-1]); n = 5; L = (p[2] - z1) / math.cos(CUI)
    if L > 1:
        for t in np.linspace(0, 1, n + 1)[1:]: Q.append(p + ROI * L * t + np.array([sd * (xa - .55) * 3.0 * t + J(.35), J(.35) + .5 * math.sin(t * 3), 0]))
    else: Q = [q for q in Q if q[2] > z1]
    C = spline(np.array(Q), 140); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; ph = r_.uniform(0, 6.28, 4); l1, l2 = r_.uniform(13, 20), r_.uniform(8.5, 11.5); bi = ss(2, 14, L_); C[:, 0] += song * bi * (.80 * np.sin(L_ / l1 * 6.28 + ph[0]) + .30 * np.sin(L_ / l2 * 6.28 + ph[1])); C[:, 1] += song * bi * .45 * np.sin(L_ / l1 * 6.28 + ph[2]); return C


def day_ra(C, cach):
    """day duong ra khoi da mat, co, nguc: xen ke lam muot va day, ket thuc bang day"""
    def day1(C, m):
        for _ in range(m):
            P = C.astype(F); d = HD(P).astype(float); e = F(.15); I3 = np.eye(3, dtype=F); G_ = np.stack([HD(P + e * I3[i]) - HD(P - e * I3[i]) for i in range(3)], -1).astype(float); G_ /= np.linalg.norm(G_, axis=1)[:, None] + 1e-6; C = C + G_ * np.maximum(cach - d, 0)[:, None]
        return C
    for _ in range(5):
        C = day1(C, 2)
        for _ in range(10): C[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
    return day1(C, 2)


def tren_tay(C, i):
    """toc phia tay f1 dut tren z 1.35 de lo canh tay"""
    W = the_gioi(C); z0 = 1.345 + .05 * ((i * .618) % 1); b = np.flatnonzero((W[:, 0] > -.42) & (W[:, 0] < -.08) & (W[:, 2] < z0) & (W[:, 1] < -1.12)); return C[:max(b[0], 24)] if len(b) else C


def the_toc():
    """(duong, be rong cm, lop: 0 man day sau / 1 lon / 2 soi manh)"""
    r_ = np.random.default_rng(29); U_ = r_.uniform; out = []
    for sd in (-1, 1):
        for i in range(13): out.append((day_ra(lon(sd, U_(.55, 1), np.interp(i, [0, 12], [-.25, .55]), U_(.25, .95), U_(-15, -8), r_, .8), .45), U_(1.9, 2.8), 0))
        for i in range(30): out.append((day_ra(lon(sd, U_(.1, .9), U_(.25, 1.0), U_(0, 1.0), U_(-19, -7), r_, 1.2), .45 + U_(0, .4)), U_(.7, 1.35), 1))
        for i in range(34): out.append((day_ra(lon(sd, U_(.05, .9), U_(.4, 1.1), U_(-.15, 1.0), U_(-18, 2), r_, 1.6), .5 + U_(0, .6)), U_(.25, .6), 2))
    # soi vat ngang tran, truoc mat, ma
    for w, Q in ((.62, [(-.6, 7.2, 24.2), (-2.2, 8.6, 21.6), (-3.0, 9.3, 18.6), (-3.2, 9.4, 15.8), (-3.6, 8.9, 12.8), (-4.7, 7.6, 8.5), (-5.6, 6.9, 3), (-5.8, 6.9, -4), (-5.2, 7.6, -11)]), (.42, [(-.9, 7.2, 24.2), (-3.0, 8.2, 21.2), (-4.2, 8.4, 17.6), (-4.6, 8.3, 14), (-5.3, 7.4, 9.5), (-6.4, 6.6, 3)]), (.38, [(-.3, 7.3, 24.2), (-1.4, 9.0, 21.4), (-2.3, 9.6, 18.8), (-3.9, 8.9, 16.6), (-5.2, 7.5, 13.5), (-6.0, 6.9, 8)]), (.5, [(-1.4, 7.0, 24), (-3.9, 7.5, 21), (-5.2, 7.2, 17), (-5.6, 7.0, 12), (-6.0, 6.8, 6), (-6.6, 6.9, -2), (-7.2, 7.4, -9)]),
                 (.50, [(.8, 7.2, 24.2), (2.0, 8.8, 21.8), (2.6, 9.3, 19.4), (3.9, 8.8, 17.4), (5.2, 7.5, 13.8), (5.9, 6.9, 8.8), (6.2, 6.8, 2), (6.0, 7.2, -6)]), (.35, [(1.1, 7.2, 24.1), (3.3, 8.0, 21.2), (4.7, 7.9, 18), (5.3, 7.3, 14), (5.7, 7.0, 9), (6.8, 6.5, 3.5)])):
        C = spline(np.array(Q, float), 140); L_ = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; C[:, 0] += .16 * np.sin(L_ * 1.1 + w * 40); out.append((day_ra(C, .34), w * .62, 3))
        for _ in range(2): C2 = C + np.array([U_(-.55, .55), 0, 0]) * np.linspace(.3, 1, len(C))[:, None] + np.array([.22, 0, 0]) * np.sin(L_ * U_(.35, .6) + U_(0, 6))[:, None]; out.append((day_ra(C2[:int(len(C2) * U_(.55, 1))], .30 + U_(0, .15)), w * U_(.28, .5), 3))
    return [(tren_tay(C, i), w, l) for i, (C, w, l) in enumerate(out)]


SOC = 128; NSEG = 26
def dung_toc():
    """the toc hep; UV vao cac dai cua dau_toc"""
    r_ = np.random.default_rng(5); V_, F_, UV, W8 = [], [], [], []; DL = the_toc()
    for C, w, lop in DL:
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; ns = max(5, int(round((40 if lop == 3 else NSEG) * min(1, L[-1] / 36)))); T0 = np.gradient(C, axis=0); T0 /= np.linalg.norm(T0, axis=1)[:, None] + 1e-9; do_ = np.r_[0, np.cumsum(np.diff(L) / L[-1] + .16 * np.linalg.norm(np.diff(T0, axis=0), axis=1))]; k = np.interp(np.linspace(0, do_[-1], ns + 1), do_, L / L[-1]); C = np.stack([np.interp(k * L[-1], L, C[:, i]) for i in range(3)], -1); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; n = C - np.array([0, 1.0, 0]); n[:, 2] = np.maximum(n[:, 2] - 12, 0); n = n / np.linalg.norm(n, axis=1)[:, None]
        yaw = r_.uniform(-.9, .9) * ss(.2, 1, k) + r_.uniform(-.3, .3); W = np.cross(T, n); W /= np.linalg.norm(W, axis=1)[:, None]; n = np.cross(W, T); W = W * np.cos(yaw)[:, None] + n * np.sin(yaw)[:, None]; n = np.cross(W, T); be = w * np.interp(k, [0, .12, .45, .8, 1], [.7, 1.0, .95, .62, .22]); i0 = len(V_); d = int(r_.integers(0, 3)) if lop == 0 else int(r_.integers(3, 5)) if lop == 1 else 5; lat = r_.random() < .5; cot = ((-.5, 0), (.5, 0)) if lop >= 2 else ((-.5, 0), (0, .30), (.5, 0)); m = len(cot)
        for j in range(ns + 1):
            for c, cong in cot: V_.append(the_gioi(C[j] + W[j] * be[j] * c + n[j] * be[j] * cong)); W8.append(C[j, 2])
        for j in range(ns):
            for c in range(m - 1):
                q = ((j, c), (j, c + 1), (j + 1, c + 1), (j + 1, c)); q = q if np.cross(W[j], T[j]) @ n[j] > 0 else q[::-1]; F_.append([i0 + a * m + b for a, b in q])
                for jj, cc in q: cu = cc / (m - 1); cu = 1 - cu if lat else cu; UV.append(((d + .03 + .94 * cu) * SOC / 768, 1 - .004 - .992 * k[jj]))
    o = mesh("dau_toc", np.array(V_), F_, game_material("dau_toc", True, True), uv=UV); wn = ss(4, -8, np.array(W8)); set_weights(o, ["head", "neck"], np.stack([1 - wn, wn], 1)); print("toc", len(DL), "the", tris(o)); return o


def ve_toc(n=1024):
    """tranh soi toc den uot: 0-2 day, 3-4 lon thua ngon nhon, 5 vai soi"""
    r_ = np.random.default_rng(77); m_ = 768; X = np.arange(m_)[None] + .5; Y = np.linspace(0, 1, n)[:, None]; al = np.zeros((n, m_)); bc = np.zeros((n, m_, 3)); hN = np.zeros((n, m_)); aoo = np.full((n, m_), .5); ro = np.full((n, m_), .5); bc[:] = (.124, .110, .102); GOC_, NGON = np.array([.092, .082, .078]), np.array([.210, .184, .164])
    def soi(x0, x1, N, w0, w1, ngan, cum, song, hop=.0):
        wd = x1 - x0; XX = X[:, x0:x1]; tam = np.sort(r_.uniform(.14, .86, cum)) * wd + x0
        for i in range(N):
            b_ = x0 + (.07 + .86 * r_.random()) * wd; c = tam[np.argmin(np.abs(tam - b_) + r_.uniform(0, 14, cum))]; L = r_.uniform(*ngan); ph = r_.uniform(0, 6, 3); keo = r_.uniform(.6, 1.0); xc = b_ + (c - b_) * keo * ss(.05, .8, Y) + song * (np.sin(Y * 9 + ph[0]) + .6 * np.sin(Y * 19 + ph[1])) * (.25 + Y); xc = np.clip(xc, x0 + 3, x1 - 3); hw = r_.uniform(w0, w1) * (1 - ss(L - .35, L, Y) * .92) * (1 - .25 * np.sin(Y * 11 + ph[2]) ** 2); d = (XX - xc) / hw; q = (np.abs(d) < 1) & (Y < L)
            v = r_.random(); sang = (r_.uniform(.5, 1.2) if v < .82 else r_.uniform(1.5, 2.4)) * (1 - .45 * np.abs(d)) * (1 + .35 * np.sin(Y * 17 + ph[0])); ton = GOC_ + (NGON - GOC_) * ss(.1, 1, Y)[..., None]; s_ = slice(x0, x1); bc[:, s_] = np.where(q[..., None], ton * sang[..., None], bc[:, s_]); al[:, s_] = np.where(q, 1, al[:, s_]); hN[:, s_] = np.where(q, d, hN[:, s_]); aoo[:, s_] = np.where(q, 1 - .4 * np.abs(d), aoo[:, s_]); ro[:, s_] = np.where(q, .55 + .22 * np.abs(d), ro[:, s_])
    for k in range(3): soi(k * SOC, (k + 1) * SOC, 60, 1.4, 3.4, (.60, 1.0), 7, 5.0)
    for k in (3, 4): soi(k * SOC, (k + 1) * SOC, 26, 2.6, 6.5, (.62, 1.0), 2, 10.0)
    soi(5 * SOC, 6 * SOC, 9, 5., 12., (.75, 1.0), 1, 13.0)
    nx = -hN * .62; nz = np.sqrt(1 - nx ** 2); N = np.stack([-nx * .5 + .5, np.full_like(nx, .5), nz * .5 + .5], -1)
    from_ = np.concatenate([bc, al[..., None]], -1); up = lambda A_: np.repeat(A_[::-1], 1, 1)
    def vuong(A_): i = np.linspace(0, m_ - 1, n); a = i.astype(int); return A_[:, a]                 # keo ngang 768 -> 1024 cho anh vuong
    array_png("dau_toc_BC", vuong(up(from_))); array_png("dau_toc_N", vuong(up(N)), True); array_png("dau_toc_ORM", vuong(up(np.stack([aoo, ro, 0 * ro], -1))), True)


def trong_vai(L):
    """trong so theo ten manh"""
    k = L.name[5:]; P = verts(L); z = P[:, 2]
    if k.startswith("man"): return rigid(L, "shell")
    if k.startswith("tay_ao"): a = "arm_%s_upper" % k[-2:]; A, B = BONE[a]; w = ss(.05, .20, (P - A) @ (B - A) / np.linalg.norm(B - A)); return set_weights(L, [a, "neck"], np.stack([w, 1 - w], 1))
    if k.startswith("mu_"): w = ss(8., -3., cuc_bo(P)[:, 2]); return set_weights(L, ["head", "neck"], np.stack([1 - w, w], 1))
    w = ss(1.10, 1.36, z) if k.startswith("vay") else ss(1.05, 1.40, z) * .7 + .3; return set_weights(L, ["neck", "body"], np.stack([w, 1 - w], 1))


def ngoai(o):
    k = o.name.split("_", 1)[1]; tam = the_gioi(np.array([0, -1.5, 9.]))
    return huong(o, tam) if k.startswith(("mu_vai", "mu_tua")) else huong(o) if k.startswith(("tay_ao", "vong", "mat_", "rang", "dai")) else huong(o, (0, -1.1, None)) if k.startswith("vay") else huong(o, (0, -1.25, None)) if k.startswith("ao_") else huong(o, (0, -.3, None))



# ================================================================== DA: mat, rang, mat cau, nuoc dai, tay
def cat_uv_mat(q):
    """UV cho mat thap: mang ngoai trai theo cau, co trai theo tru, phan con lai (mieng, lo rach) smart project"""
    me = q.data; P = cuc_bo(verts(q)); lv = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", lv); fc = lv.reshape(-1, 3); c = P[fc].mean(1); nn = np.cross(P[fc[:, 2]] - P[fc[:, 0]], P[fc[:, 1]] - P[fc[:, 0]]); nn /= np.linalg.norm(nn, axis=1)[:, None] + 1e-9
    O = np.array([0, -1.0, 10.]); d = c - O; d /= np.linalg.norm(d, axis=1)[:, None]; tr = (hoc_mieng(c) < .35) & (c[:, 1] < noi_moi(c[:, 0], c[:, 2]) - .1); lo = np.minimum(ho_rach(-1)(c.astype(F)), ho_rach(1)(c.astype(F))) < .05
    TC = np.array([0, -1.2, 0]); dc = (c - TC) * (1, 1, 0); dc /= np.linalg.norm(dc, axis=1)[:, None]; co_ = (c[:, 2] < 1.6 - .12 * np.maximum(c[:, 1] - 3, 0) * 3) & ((nn * dc).sum(1) > .34) & ~tr; ng = ((nn * d).sum(1) > .10) & ~tr & ~lo & ~co_
    for _ in range(3):                                     # xoa dom le: theo da so mat ke
        k = np.where(co_, 2, np.where(ng, 1, 0)); V = np.zeros((len(P), 3)); np.add.at(V, fc.ravel(), np.eye(3)[np.repeat(k, 3)]); k = (V[fc].sum(1) - np.eye(3)[k] * 2.2).argmax(1); co_, ng = k == 2, k == 1
    if "--cu" not in sys.argv:
        from mathutils.bvhtree import BVHTree
        bv = BVHTree.FromPolygons([tuple(p) for p in P], [tuple(int(i) for i in f) for f in fc]); q_ = np.stack([c] + [c * .15 + P[fc[:, i]] * .85 for i in range(3)], 1)
        for m_, tam_ in ((ng, None), (co_, TC)):
            for i in np.nonzero(m_)[0]:
                for x in q_[i]:
                    h = x - (O if tam_ is None else np.array([tam_[0], tam_[1], x[2]])); h /= np.linalg.norm(h)
                    if (nn[i] @ h) < .06 or bv.ray_cast(Vector(x + h * .03), Vector(h), 30.)[0] is not None: m_[i] = False; break
    uv = np.zeros((len(fc), 3, 2)); X = P[fc] - O; az = np.arctan2(X[..., 0], X[..., 1]); el = np.arctan2(X[..., 2], np.hypot(X[..., 0], X[..., 1])); keo = lambda q, k: q / np.sqrt(1 + (q / k) ** 2); uv[ng] = np.stack([-keo(az, 1.15) * np.cos(keo(el, 1.1) * .6) * 9, keo(el - .05, 1.1) * 9], -1)[ng]; X = P[fc] - TC; az = np.arctan2(X[..., 0], X[..., 1]); uv[co_] = np.stack([-az * 6 + 60, X[..., 2]], -1)[co_]
    dat_uv(q, uv.reshape(-1, 2)); con_ = ~(ng | co_); me.polygons.foreach_set("select", con_)
    for z in bpy.context.view_layer.objects: z.select_set(False)
    q.select_set(True); bpy.context.view_layer.objects.active = q; me.uv_layers.active_index = 0; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_mode(type="FACE"); bpy.ops.object.mode_set(mode="OBJECT"); me.polygons.foreach_set("select", con_); bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(70), island_margin=.002, area_weight=.3); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode="OBJECT"); w = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", w); w = w.reshape(-1, 3, 2); w[ng] *= 1.45; tg = con_ & (tr | lo); nt = con_ & ~tg; w[tg] *= .60; w[nt] *= 1.20; w[co_] *= .85; w[co_] += 40; w[tg] += 80; w[nt] += 160; me.uv_layers.active.data.foreach_set("uv", w.ravel()); print("uv mat: ngoai %d co %d trong %d" % (ng.sum(), co_.sum(), con_.sum())); return q


def chong_uv(o, n=1024):
    """do UV chong nhau: (ti le diem anh bi hon mot tam giac phu, ti le anh da dung, cac mat den sau bi chong)"""
    me = o.data; w = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", w); me.calc_loop_triangles(); lt, pi = np.empty(len(me.loop_triangles) * 3, np.int32), np.empty(len(me.loop_triangles), np.int32); me.loop_triangles.foreach_get("loops", lt); me.loop_triangles.foreach_get("polygon_index", pi); T = w.reshape(-1, 2)[lt.reshape(-1, 3)] * n; D = np.zeros((n + 1, n + 1), np.int16); xau = set()
    for (a, b, c), p in zip(T, pi):
        x0, y0 = np.floor(np.minimum(np.minimum(a, b), c)).astype(int).clip(0, n); x1, y1 = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int).clip(0, n); X, Y = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5); s_ = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        if abs(s_) < 1e-6: continue
        u = ((b[0] - X) * (c[1] - Y) - (b[1] - Y) * (c[0] - X)) / s_; v = ((c[0] - X) * (a[1] - Y) - (c[1] - Y) * (a[0] - X)) / s_; k = (u > .02) & (v > .02) & (1 - u - v > .02); d = D[y0:y1 + 1, x0:x1 + 1]
        if (d[k] > 0).sum() > .06 * k.sum(): xau.add(int(p))
        d += k.astype(np.int16)
    return (D > 1).sum() / max(1, (D > 0).sum()), (D > 0).mean(), sorted(xau)


def xep_uv(L):
    """xep dao UV; mat nao van chong len mat khac thi tach thanh dao rieng roi xep lai"""
    ghep_uv(L)
    for _ in range(3):
        r, phu, xau = chong_uv(L); print("UV chong %.2f%%, phu %.0f%% anh, tach %d mat" % (100 * r, 100 * phu, len(xau)))
        if r < .002: break
        w = np.empty(len(L.data.loops) * 2, np.float32); L.data.uv_layers.active.data.foreach_get("uv", w); w = w.reshape(-1, 2)
        for i, p in enumerate(xau): q = L.data.polygons[p]; w[q.loop_start:q.loop_start + q.loop_total] += (3 + (i % 60) * 1.5, (i // 60) * 1.5)
        L.data.uv_layers.active.data.foreach_set("uv", w.ravel()); ghep_uv(L)
    return L


def trong_ham(P):
    """trong so xuong jaw: goc quanh khop thai duong ham, nhat dan xuong co"""
    y, z = P[:, 1] - KHOP[0], P[:, 2] - KHOP[1]; a = np.degrees(np.arctan2(z, np.maximum(y, .01))); w = ss(-27, -47, a); d = np.minimum(kc3(P, [(5.3, -.6, 8.4), (4.8, -.2, 5.7), (3.8, 3.2, 3.1), (2.2, 6.1, 1.65), (.3, 7.15, 1.25)]), kc3(P, [(-5.3, -.6, 8.4), (-4.8, -.2, 5.7), (-3.7, 3.2, 3.1), (-1.9, 6.1, 1.65), (.3, 7.15, 1.25)])); trong = (hoc_mieng(P) < .5) & (P[:, 1] < noi_moi(P[:, 0], P[:, 2])); return np.where(trong, w * ss(-1.0, 1.5, P[:, 1]), w * ss(4.4, 1.1, d) * ss(-3.5, .5, P[:, 1] + .5 * np.maximum(P[:, 2] - 3, 0)))


def gan_mat(q):
    P = cuc_bo(verts(q)); j = trong_ham(P); W_ = the_gioi(P); c = ss(4.5, -1.5, P[:, 2]) * ss(6.0, 2.5, P[:, 1] - .3 * P[:, 2]); b = ss(1.46, 1.34, W_[:, 2]) * .8; w = np.stack([(1 - j) * (1 - c), j, (1 - j) * c * (1 - b), (1 - j) * c * b], 1); return set_weights(q, ["head", "jaw", "neck", "body"], w / w.sum(1, keepdims=True))


def thap_mat(hm, n):
    q = copy(hm, "thap_mat"); P = cuc_bo(verts(q)); xoa_dinh(q, ((P[:, 1] < -3.2) & (P[:, 2] > 2.5) & (hoc_mieng(P) > .5)) | (P[:, 2] > 24.4) | ((P[:, 2] > 21.0) & (P[:, 1] < 1.5))); cum_lon(q); m = q.modifiers.new("d", "DECIMATE"); m.ratio = n / tris(q); q.modifiers.new("t", "TRIANGULATE"); apply(q); return chuan_uv(gan_mat(cat_uv_mat(q)), 2.3)


def cau_mat(sd, seg, ring, name, mat=None):
    c = MAT[sd]; nh = nm((sd * .12, 1, -.02)); E1 = nm(np.cross(nh, (0, 0, 1))); E2 = np.cross(E1, nh); b, a = np.meshgrid(np.linspace(0, 1, ring + 1)[1:] * np.radians(98), np.linspace(0, 2 * np.pi, seg, False), indexing="ij"); d = np.cos(b)[..., None] * nh + np.sin(b)[..., None] * (np.cos(a)[..., None] * E1 + np.sin(a)[..., None] * E2)
    v = np.vstack([c + RM * d.reshape(-1, 3), c + RM * nh]); f = [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for i in range(ring - 1) for j in range(seg)] + [(len(v) - 1, (j + 1) % seg, j) for j in range(seg)]; uv2 = np.vstack([np.stack([b * np.cos(a), b * np.sin(a)], -1).reshape(-1, 2), [[0, 0]]]); return mesh(name, the_gioi(v), f, mat, uv=[uv2[i] for q in f for i in q])


def da():
    """mat, rang, mat cau, nuoc dai, tay: ban cao + ban thap, nuong chung dau_mat"""
    t = time.time(); C_, L_ = [], []; i = 0
    if co("mat"):
        hm = tao_mat(); C_.append((hm, 0)); L_.append((thap_mat(hm, 10650), 0)) if not NHANH or "--thap" in sys.argv else 0; vr = vat_mau("Rang", .25, 300); n = Nut("Mat_den"); ve = n.xong(n.mix((.0035, .0025, .003), (.030, .006, .007), n.ramp(n.noise(46, 4, .6), (.55, 0), (.75, .6))), .07, 0); n = Nut("Dai"); vd = n.xong((.42, .36, .29), .10, 0)
        for j, (p, xu, ra, d, w, dy, nh, hang) in enumerate(ham_rang()):
            h, T_, X = rang("cao_rang%d" % j, p, xu, ra, d, w, dy, nh, 28, 22, 40 + j); dat_mau(h, *mau_rang(T_, X, hang, 40 + j)); h.data.materials.append(vr); l, _, _ = rang("thap_rang%d" % j, p, xu, ra, d, w * 1.04, dy * 1.04, nh, 8, 5 if nh > .7 else 4, 40 + j); chuan_uv(l, 1.6); rigid(l, "head" if hang == "t" else "jaw"); C_.append((h, 1 + j % 2)); L_.append((l, 1 + j % 2))
        for sd in (-1, 1): h = cau_mat(sd, 64, 32, "cao_mat_%d" % sd, ve); l = cau_mat(sd, 16, 6, "thap_mat_%d" % sd); chuan_uv(l, 1.3); rigid(l, "head"); C_.append((h, 3)); L_.append((l, 3))
        for j, (Q, r_, duoi) in enumerate(nuoc_dai()):
            Q = the_gioi(Q); h = tube("cao_dai%d" % j, spline(Q, 40), np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, 7), r_ * S), 10, mat=vd); l = tube("thap_dai%d" % j, Q, r_ * S * 1.1, 3); chuan_uv(l, 1.2); w = np.full(len(l.data.vertices), 1.) if duoi else np.linalg.norm(verts(l)[:, None] - Q[None], axis=2).argmin(1) / (len(Q) - 1); set_weights(l, ["head", "jaw"], np.stack([1 - w, w], 1)); C_.append((h, 3)); L_.append((l, 3))
    if co("tay"):
        n = Nut("Vang"); vg_ = n.xong(n.ramp(n.noise(40, 5), (.3, (.20, .125, .035)), (.7, (.75, .52, .18))), n.ramp(n.noise(60), (.3, .45), (.7, .6)), .5, n.noise(120), .3, .001); h, c, d, x = tay("f1", False, math.radians(38), 1.); cum_lon(h); C_.append((h, 4)); VONG = [(c + d / np.linalg.norm(d) * e, nm(np.asarray(d) / np.linalg.norm(d) + np.asarray(x) * a)) for e, a in ((-.014, .10), (0, -.07), (.014, .05))]; C_ += [(vong(c_, d_, x, .036, .0070, 1, "cao_vong%d" % i, 90, 12, vg_), 5) for i, (c_, d_) in enumerate(VONG)]
        l = lowpoly(h, 2600, "thap_tay_f1"); unwrap(l, 66); chuan_uv(l, 1.05); skin(l, ["arm_f1_%s" % z for z in ("upper", "lower", "hand")], 7); L_.append((l, 4))
        for i, (c_, d_) in enumerate(VONG): lv = vong(c_, d_, x, .036, .0072, 1, "thap_vong%d" % i, 16, 4, None); chuan_uv(lv, 1.6); rigid(lv, "arm_f1_lower"); L_.append((lv, 5))
    [ngoai(o) for o, _ in C_ + L_ if o.name.startswith(("cao_vong", "thap_vong", "cao_mat_", "thap_mat_", "cao_rang", "thap_rang", "cao_dai", "thap_dai"))]
    for o in [o for o, i in L_ if o.name == "thap_mat"]:      # kiem chieu mat: da ngoai phai quay ra
        c, m = (np.empty(len(o.data.polygons) * 3, np.float32) for _ in "cm"); o.data.polygons.foreach_get("center", c); o.data.polygons.foreach_get("normal", m); c, m = c.reshape(-1, 3), m.reshape(-1, 3); q = cuc_bo(c); d = c - the_gioi(np.array([0, -1., 10.])); r = np.mean((d * m).sum(1)[(q[:, 1] > 7) & (hoc_mieng(q) > .6)] > 0); print("mat quay ra ngoai %.0f%%" % (100 * r)); assert r > .8
    if "--thu-uv" in sys.argv: q = join([o for o, _ in L_], "thu"); xep_uv(q); sys.exit()
    if NHANH: return C_, L_
    for o, i in C_ + L_: day_xa(o, i)
    L = join([o for o, _ in L_], "dau_mat"); xep_uv(L); print("da: tam giac", tris(L), "%.1fs" % (time.time() - t)); nuong(L, [o for o, _ in C_], "dau_mat", KT, .0042); keo_ve(L)
    for o, _ in C_: bpy.data.objects.remove(o)
    return [], L


# ================================================================== CHUP
def so_mat(ten, d=None, ref="v3_mat.png", k=29.5, tam=(462, 862), px=1190, only=None):
    """chup cung khung voi anh ref roi ghep: trai = thiet ke, phai = mo hinh. k: px ref tren 1 cm; tam: px cua cam trong ref"""
    b = bpy.data.images.load(os.path.join(REF, ref)); w, h = b.size; f = px / h; c = the_gioi(np.array([(w / 2 - tam[0]) / k, 5., (tam[1] - h / 2) / k])); W_ = h / k * S / .92; shoot(ten, center=tuple(c), width=W_, dir=tuple(d if d is not None else TR), px=int(round(px / .92)), compare=False, only=only)
    p = os.path.join(bo_dung.ANH, ten + ".png"); a = bpy.data.images.load(p); A_ = pixels(a); m = (A_.shape[1] - int(w * f)) // 2; A_ = A_[:, m:m + int(w * f)]; b.scale(int(w * f), A_.shape[0]); q = np.concatenate([pixels(b), A_], 1); i = bpy.data.images.new("_s", q.shape[1], q.shape[0]); i.pixels.foreach_set(q.ravel().astype(np.float32)); save_png(i, p)
    for x in (a, b, i): bpy.data.images.remove(x)


# ================================================================== DUNG
if "--kiem" in sys.argv:                                  # xem file da luu, khong dung lai gi
    O_ = load_part("dau"); print([(x.name, tris(x), len(x.vertex_groups)) for x in O_]); rig = None
    if "--ham" in sys.argv:                                # thu mo / khep ham: quay dinh theo trong so xuong jaw
        for do in (-12, 8):
            for o in O_:
                q = copy(o, o.name + "_h%d" % do); j = q.vertex_groups.get("jaw"); w = np.array([next((e.weight for e in v.groups if j and e.group == j.index), 0.) for v in q.data.vertices]); P = verts(q); A = BONE["jaw"][0]; c, s_ = math.cos(math.radians(do)), math.sin(math.radians(do)); d_ = P - A; R_ = A + np.stack([d_[:, 0], d_[:, 1] * c - d_[:, 2] * s_, d_[:, 1] * s_ + d_[:, 2] * c], -1); luoi_dat(q, P * (1 - w)[:, None] + R_ * w[:, None])
            q_ = [o for o in bpy.context.scene.objects if o.name.endswith("_h%d" % do)]; shoot("_dau_ham%d" % do, center=tuple(the_gioi(np.array([0, 5, 9.]))), width=.75, dir=(.45, -1, -.05), px=900, only=q_)
    sys.exit()

HD = khoi_dau()
_, DA = da() if co("mat") or co("tay") else (0, None)
if co("mu"):
    t = time.time(); den = vat_vai("Vai_den", DEN); YS = _m(0, -.90, 0)[1]
    def man(u, v):                                        # man vai toi sau vai, kin khoang ho giua mu, ao va bung
        x = (u - .5) * .98; r1 = np.interp(u, np.linspace(0, 1, 15), mep_rach(12, 15, .8, 1.1, (.1, .3), .2)[1]); return np.stack([x * (1 - .10 * v), YS - .17 + .10 * np.abs(x) + 1.5 * np.maximum(np.abs(x) - .26, 0) + .018 * np.sin(u * 36) * v + .05 * v, 1.80 - .28 * np.abs(x) - (.66 * v * (1 + (r1 - 1) * ss(.6, 1, v)))], -1)
    manh("man_sau", man, (19, 5), (211, 190), den, .010, .8, toi=lambda u, v: ss(.9, .3, v))
    dung_mu(); print("mu %.1fs" % (time.time() - t))
if co("ao"):
    t = time.time(); dam, nau = vat_vai("Vai_dam", DAM), vat_vai("Vai_nau", NAU); vao_ = vat_vai("Vai_ao", ((.024, .019, .014), (.050, .040, .029), (.092, .075, .054)), 1., 62); manh("ao_choang", ao_choang, (KA, 9), ((KA - 1) * 8 + 1, 260), vao_, .010, .9, toi=lambda u, v: np.maximum(ss(.20, .0, v), .45 * ss(.75, 1, v)))
    manh("vay", vay, (KV, 9), ((KV - 1) * 8 + 1, 300), dam, .008, .9, toi=lambda u, v: np.maximum(ss(.06, 0, v), .5 * ss(.75, 1, v))); r_ = np.random.default_rng(64)
    for j in range(22):                                    # dai rach va soi chi treo o gau vay, gau ao
        ao = j % 2; f_ = ao_choang if ao else vay; u_ = np.array([[(j + .5 + r_.uniform(-.45, .45)) / 22]]); chi = j % 5 in (1, 3); p, p2 = (f_(u_ + e, np.array([[.72]]))[0, 0] for e in (0, .004)); T_ = p2 - p; n_ = np.array([T_[1], -T_[0], 0]); n_ /= np.linalg.norm(n_) * (1 if n_ @ (p - (0, -1.1, p[2])) > 0 else -1)
        manh("vay_soc%d" % j if not ao else "ao_soc%d" % j, soc(j, p + n_ * r_.uniform(-.012, .006), T_, r_.uniform(.10, .30) if chi else r_.uniform(.16, .32), r_.uniform(.007, .013) if chi else r_.uniform(.028, .065), r_.uniform(-.02, .03), 500 + j), (2, 6) if chi else (3, 6), (14, 90) if chi else (28, 90), vao_ if ao else dam, .003 if chi else .007, .9, toi=lambda u, v: .35 + .3 * v)
    manh("tay_ao_f1", tay_ao("f1"), (15, 6), (300, 170), dam, .009, 1., toi=lambda u, v: ss(.35, 0, v)); print("ao %.1fs" % (time.time() - t))
if co("toc"): ve_toc(); toc = dung_toc()
if KHO:
    def cat_doi(L, nu):                                    # tach UV dai vai lam hai nua o cot giua de xep kin anh hon
        k = (nu - 1) // 2; n = len(L.data.loops); w = np.empty(n * 2, np.float32); L.data.uv_layers.active.data.foreach_get("uv", w); w = w.reshape(-1, 2); lv = np.empty(n, np.int32); L.data.loops.foreach_get("vertex_index", lv); m = len(L.data.polygons); st, to = np.empty(m, np.int32), np.empty(m, np.int32); L.data.polygons.foreach_get("loop_start", st); L.data.polygons.foreach_get("loop_total", to); cot = np.minimum.reduceat(lv % nu, st) >= k; w[np.repeat(cot, to)] += (0, 7); L.data.uv_layers.active.data.foreach_set("uv", w.ravel())
    for _, L in KHO:
        if L.name in ("thap_mu_vai", "thap_ao_choang", "thap_vay"): cat_doi(L, dict(thap_mu_vai=93, thap_ao_choang=KA, thap_vay=KV)[L.name])
    for H, L in KHO: ngoai(H); ngoai(L); chuan_uv(L, dict(vie=1.35, lot=.45, da_=.7, mu_=1.25, ao_=.95, vay=.85, tay=1.).get(L.name[5:8], .75)); trong_vai(L)
    print("mu + vai: tam giac", sum(tris(l) for _, l in KHO), "cao", sum(tris(h) for h, _ in KHO))
    if not NHANH:
        for i, q in enumerate(KHO): [day_xa(o, i) for o in q]
        MU = join([l for _, l in KHO], "dau_mu"); ghep_uv(MU, .002, "AXIS_ALIGNED"); nuong(MU, [h for h, _ in KHO], "dau_mu", KT, .022, True); keo_ve(MU); [bpy.data.objects.remove(h) for h, _ in KHO]
for o in bpy.context.scene.objects:
    if o.name.startswith("thap_"): o.hide_render = True
if not NHANH and CHI is None: finish("dau", [DA, MU, toc], 34000)
THAT = {k: load_part(k) for k in ("mai", "than", "tay", "chan")} if "--rieng" not in sys.argv else {}      # cac bo phan that da xong, de soi va cham va chup
def cay(L):
    V, F_, n = [], [], 0
    for o in L: P = verts(o); V.append(P); F_ += [tuple(n + i for i in p.vertices) for p in o.data.polygons]; n += len(P)
    from mathutils.bvhtree import BVHTree
    return BVHTree.FromPolygons([tuple(p) for p in np.vstack(V)], F_)
def soi_cham():
    """dem mat giao nhau giua tung manh cua dau va tung bo phan that"""
    nha = {k: cay(L) for k, L in THAT.items() if L}; ten = [l for _, l in KHO] if NHANH else []; ten += [o for o in bpy.context.scene.objects if o.name in ("dau_mu", "dau_mat", "dau_toc", "thap_mat", "thap_tay_f1")]; tong = {}
    for o in ten:
        c = cay([o]); nhom = o.name.replace("thap_", ""); nhom = re.sub(r"\d+$", "", nhom)
        for k, b in nha.items():
            v = c.overlap(b)
            if v: P = verts(o); m = np.array([P[list(o.data.polygons[i].vertices)].mean(0) for i in {a for a, _ in v}]); q = tong.setdefault((nhom, k), []); q.append(m)
    for (a, k), q in sorted(tong.items()): q = np.vstack(q); q_ = q[q[:, 1] < -1.10]; print("CHAM %-10s %-5s %4d mat (phia truoc %d), x %.2f..%.2f y %.2f..%.2f z %.2f..%.2f" % (a, k, len(q), len(q_), *np.stack([q.min(0), q.max(0)], 1).ravel()))
def mat_nguoi(ten, xa=4., cao=1.70, lech=.5):
    """nhin bang mat nguoi choi: cao 1.70 m, dung cach dau xa (m)"""
    s = bpy.context.scene; c = the_gioi(np.array([0., 5, 9.])); shoot(ten, center=tuple(c), width=1., dir=(0, -1, 0), px=400); cam = s.camera; cam.data.type = "PERSP"; cam.data.angle = math.radians(38); p = Vector((lech, c[1] - xa, cao)); cam.location = p; cam.rotation_euler = (p - Vector(c)).to_track_quat("Z", "Y").to_euler(); s.render.resolution_x, s.render.resolution_y = 1500, 1000; bpy.ops.render.render(write_still=True)
def chup():
    p = lambda *q: tuple(the_gioi(np.array(q, float))); mat_nguoi("_dau_nguoi"); shoot("_dau_goc", center=p(-1.5, 2, 9.5), width=1.12, dir=(.60, -.80, .03), px=1100); so_mat("_dau_mat"); shoot("_dau_34", center=p(0, 3, 9), width=1.05, dir=(.75, -.8, -.12), px=1100)
    if co("mu") or co("ao"): shoot("_dau_ben", center=p(0, -2, 8), width=1.5, dir=(1, -.05, 0), px=1000); shoot("_dau_xa", center=(0, -1.3, 1.6), width=1.7, dir=(-.35, -1, -.04), px=1100); shoot("_dau_duoi", center=(0, -1.3, 1.6), width=1.3, dir=(.2, -1, -.75), px=900)
soi_cham() if THAT else None
if "--can" in sys.argv: p = lambda *q: tuple(the_gioi(np.array(q, float))); shoot("_dau_c1", center=p(0, 8, 15), width=.36, dir=tuple(TR), px=1000); shoot("_dau_c2", center=p(0, 8, 6.5), width=.36, dir=(.55, -.9, -.05), px=1000); shoot("_dau_c3", center=p(0, 4, -4), width=.6, dir=(0, -1, 0), px=1000); sys.exit()
if "--khong" not in sys.argv: chup()
