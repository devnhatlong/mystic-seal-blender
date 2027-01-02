"""NGUOI MAC DINH: than + mat + long may, long mi + kho vai.   python chay.py than.py [co=2048] [buoc...]
Buoc: da (ND_than), mat (ND_mat, ND_mi, ND_may), kho (ND_kho), chup (bo anh anh/nd_*.png). Khong ghi buoc = lam het va luu parts/than.blend.
CACH LAM: luoi thap = mau_than.npz (bo long mieng, hoc mat). Moi hoa tiet la ham do cao h(P) theo moc giai phau (khac_than), tinh thang TUNG DIEM ANH cua UV (quet), khong ban tia nen ngon tay, moi, mi mat khong bao gio an nham nhau.
  anh phap tuyen = (be mat tron - do doc cua h) doi sang khung tiep tuyen MikkTSpace cua luoi thap; dinh luoi thap cung duoc nhac theo phan hinh lon de bong dang co co bap.
Tam vat lieu MB_da_* (dau, than, canh_tay, cang_tay, hong, dui, cang_chan, ban_chan) dung chung tex/da_*: do mac che vung nao thi an vat lieu vung do."""
import sys; from bo_dung import *
import bo_dung as _bd
A = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []; CO = next((int(a) for a in A if a.isdigit()), 2048); BUOC = [a for a in A if not a.isdigit()] or ["da", "mat", "kho", "luu", "chup"]
G_ = os.path.join(HERE, "nguon"); F4 = np.float32
Z_ = np.load(os.path.join(HERE, "mau_than.npz")); TEN = [str(t) for t in Z_["ten"]]; cot = lambda W, *d: W[:, [i for i, n in enumerate(TEN) if n.startswith(d)]].sum(1)
chuan = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ================================================================== quet tam giac UV thanh diem anh
def quet(UV, S, du=.03):
    """UV (m, 3, 2) -> (diem anh co luoi, chi so tam giac, toa do trong tam). Hang 0 = duoi cung nhu anh cua Blender."""
    p = UV * S - .5; lo = np.ceil(p.min(1) - .05).astype(int); hi = np.floor(p.max(1) + .05).astype(int); k = hi - lo + 1; T = np.full(S * S, -1, np.int32); B = np.zeros((S * S, 3), F4); ok = (k > 0).all(1)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]; D = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1]); ok &= np.abs(D) > 1e-9; ma = k[:, 0] * 4096 + k[:, 1]
    for m in np.unique(ma[ok]):
        I = np.nonzero(ok & (ma == m))[0]; w, h = m // 4096, m % 4096
        for J in np.array_split(I, max(1, len(I) * w * h // 3000000)):
            gx, gy = np.meshgrid(np.arange(w), np.arange(h)); x = (lo[J, 0][:, None] + gx.ravel()); y = (lo[J, 1][:, None] + gy.ravel()); ax, ay = a[J, 0][:, None], a[J, 1][:, None]
            u = ((x - ax) * (c[J, 1] - a[J, 1])[:, None] - (c[J, 0] - a[J, 0])[:, None] * (y - ay)) / D[J][:, None]; v = ((b[J, 0] - a[J, 0])[:, None] * (y - ay) - (x - ax) * (b[J, 1] - a[J, 1])[:, None]) / D[J][:, None]; n = 1 - u - v
            q = (u >= -du) & (v >= -du) & (n >= -du) & (x >= 0) & (x < S) & (y >= 0) & (y < S); r, s = np.nonzero(q); i = y[r, s] * S + x[r, s]; T[i] = J[r]; B[i] = np.stack([n[r, s], u[r, s], v[r, s]], 1)
    i = np.nonzero(T >= 0)[0]; return i, T[i], B[i]


noi = lambda X, F, T, B: np.einsum("ijk,ij->ik", X[F[T]], B) if X.ndim == 2 else np.einsum("ij,ij->i", X[F[T]], B)


def lap(M, co_):
    """Lap moi diem anh ngoai dao UV bang mau gan nhat, lan dan (kim tu thap keo - day): khong vien nen nao ro vao khi thu nho anh. M (S, S, k), co_ (S, S) bool."""
    M = M.astype(F4); M = M[..., None] if M.ndim == 2 else M; w = co_.astype(F4)[..., None]; L = [(M * w, w)]
    while L[-1][0].shape[0] > 2: a, b = L[-1]; f = lambda x: x[::2, ::2] + x[1::2, ::2] + x[::2, 1::2] + x[1::2, 1::2]; L.append((f(a), f(b)))
    r = L[-1][0] / np.maximum(L[-1][1], 1e-6)
    for a, b in L[-2::-1]: r = r.repeat(2, 0).repeat(2, 1); r = np.where(b > 0, a / np.maximum(b, 1e-6), r)
    return r


def bo(M, n):
    """Lam mo hop n diem anh (hai lan) cho mang (S, S[, k]), dung tong tich luy."""
    for _ in range(2):
        for ax in (0, 1):
            q = np.concatenate([np.repeat(np.take(M, [0], ax), n + 1, ax), M, np.repeat(np.take(M, [-1], ax), n, ax)], ax).astype(np.float64); c = np.cumsum(q, ax); s = M.shape[ax]; k = 2 * n + 1; M = ((np.take(c, np.arange(k, k + s), ax) - np.take(c, np.arange(0, s), ax)) / k).astype(F4)
    return M


# ================================================================== moc giai phau: ve trong mat phang (ngang, doc) bang met
def duong(p, Q):
    """khoang cach toi duong gap khuc Q va vi tri 0..1 doc no"""
    Q = np.asarray(Q, F4); L = np.linalg.norm(np.diff(Q, axis=0), axis=1); s0 = np.r_[0, np.cumsum(L)] / L.sum(); d = np.full(len(p), 9., F4); s = np.zeros(len(p), F4)
    for i in range(len(Q) - 1): v = Q[i + 1] - Q[i]; t = np.clip(((p - Q[i]) @ v) / (v @ v), 0, 1); e = np.sqrt(((p - Q[i] - t[:, None] * v) ** 2).sum(1)); m = e < d; d[m] = e[m]; s[m] = s0[i] + t[m] * (s0[i + 1] - s0[i])
    return d, s


def cong(Q, n=24): return spline(Q, n)
def ranh(p, Q, w, h, dau=.18, cuoi=None):
    """ranh (h am) hoac song (h duong) doc duong cong Q, rong w, nhat dan o hai dau"""
    d, s = duong(p, cong(Q)); return h * np.exp(-(d / w) ** 2) * ss(0, max(dau, 1e-3), s) * ss(1, 1 - max(dau if cuoi is None else cuoi, 1e-3), s)
def buou(p, c, r, h, goc=0., mu=1.):
    """go bau duc tam c, ban kinh r = (a, b), xoay goc do; mu > 1: dinh phang hon, mep ro hon"""
    a = math.radians(goc); q = p - np.asarray(c, F4); u = q[:, 0] * math.cos(a) + q[:, 1] * math.sin(a); v = -q[:, 0] * math.sin(a) + q[:, 1] * math.cos(a); return h * np.exp(-((u / r[0]) ** 2 + (v / r[1]) ** 2) ** mu)
def mieng(p, Q, mep, h, kin=True):
    """tam noi co mep mem trong da giac Q"""
    Q = np.asarray(cong(list(Q) + [Q[0]], 40)[:-1], F4); d, _ = duong(p, np.vstack([Q, Q[:1]])); t = np.zeros(len(p), bool); x, y = p[:, 0], p[:, 1]
    for (a, b), (c, e) in zip(Q, np.roll(Q, -1, 0)): k = ((b > y) != (e > y)); k[k] = x[k] < (c - a) * (y[k] - b) / (e - b) + a; t ^= k
    return h * ss(-mep, mep, np.where(t, d, -d))


class Chi:
    """Toa do tru quanh mot doan xuong ben TRAI (+X): s = met doc xuong tu khop tren, c = cung (met) quanh xuong: 0 = mat truoc (gap khuyu, ma goi), + = phia ngoai, +-90 do = hai ben, 180 = sau."""
    def __init__(s, a, b, truoc, ngoai, R, xoan=0.):
        s.a, d = np.asarray(a, float), np.asarray(b, float) - a; s.L = np.linalg.norm(d); s.d = d / s.L; s.e1 = don(truoc - s.d * (s.d @ truoc)); e2 = cheo(s.d, s.e1); s.e2 = e2 if e2 @ ngoai > 0 else -e2; s.R, s.x = R, xoan
    def __call__(s, P): q = P - s.a; t = q @ s.d; g = np.arctan2(q @ s.e2, q @ s.e1) - math.radians(s.x) * ss(.1, 1, t / s.L); s.t = t / s.L; s.g = (np.degrees(g) + 180) % 360 - 180; s.P = np.stack([t, s.g * math.pi / 180 * s.R], 1).astype(F4); return s
    def q(s, *tg): return [(t * s.L, g * math.pi / 180 * s.R) for t, g in tg]          # (t 0..1, goc do) -> met
    def _vong(s, f):          # noi tron qua goc 180
        T = 2 * math.pi * s.R; return f(s.P) + f(s.P + (0, T)) * (s.g < 0) + f(s.P - (0, T)) * (s.g > 0)
    def ranh(s, Q, w, h, **k): Q = s.q(*Q); return s._vong(lambda p: ranh(p.astype(F4), Q, w, h, **k))
    def buou(s, c, r, h, **k): c = s.q(c)[0]; return s._vong(lambda p: buou(p.astype(F4), c, r, h, **k))


_u, _f = don(GOC["lowerarm_l"] - GOC["upperarm_l"]), don(GOC["hand_l"] - GOC["lowerarm_l"]); _ng = V(1, 0, 1)
TAY_T = lambda: Chi(GOC["upperarm_l"], GOC["lowerarm_l"], _f, _ng, .046)
_c = Chi(GOC["lowerarm_l"], GOC["hand_l"], -_u, Chi(GOC["upperarm_l"], GOC["lowerarm_l"], _f, _ng, 1).e2, 1); _q = TAY["l"]["q"]; XOAN = math.degrees(math.atan2(_q @ _c.e2, _q @ _c.e1))
TAY_D = lambda: Chi(GOC["lowerarm_l"], GOC["hand_l"], _c.e1, _c.e2, .038, XOAN)
DUI = lambda: Chi(GOC["thigh_l"], GOC["calf_l"], V(0, -1, 0), V(1, 0, 0), .07)
CANG = lambda: Chi(GOC["calf_l"], GOC["foot_l"], V(0, -1, 0), V(1, 0, 0), .05)


def khac_than(P, N, W):
    """Do cao (met) cua co, gan, xuong, mach mau tai cac diem P (phap tuyen N, trong so W): tra ve (hinh lon - dinh luoi thap cung di theo, hinh nho - chi trong anh phap tuyen)."""
    P0 = P; lech = np.stack([fbm(P, 9., 2, seed=5), fbm(P, 9., 2, seed=6), fbm(P, 9., 2, seed=7)], 1) * .0035; P = P + lech; tr = P[:, 0] > 0; P = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1).astype(F4); z = P[:, 2]; ny = N[:, 1]; sg = np.where(P0[:, 0] < 0, -1, 1); nx = N[:, 0] * sg; Ns = np.stack([nx, ny, N[:, 2]], 1).astype(F4); to, nho = np.zeros(len(P), F4), np.zeros(len(P), F4)
    w_tay, w_ct, w_ban = cot(W, "upperarm"), cot(W, "lowerarm"), cot(W, "hand", "index", "middle", "ring", "pinky", "thumb"); w_dui, w_cang, w_chan = cot(W, "thigh"), cot(W, "calf"), cot(W, "foot", "ball"); w_dau = cot(W, "head"); w_co = cot(W, "neck"); w_vai = cot(W, "clavicle"); than = np.clip(1 - 1.15 * (w_tay + w_ct + w_ban + w_cang + w_chan + w_dau), 0, 1); than_d = than * (1 - ss(.5, 1, w_dui))
    def vung(m, f):          # chi tinh o noi co mat na
        i = np.nonzero(m > .01)[0]; r = np.zeros(len(P), F4)
        if len(i): r[i] = f(i) * m[i]
        return r
    # ------------------------------------------------------------ nguc, bung
    lz = np.where(tr, 0., .004)          # mui bung hai ben lech nhau mot chut
    def truoc(i):
        p = np.stack([P[i, 0], z[i] + lz[i]], 1); h = mieng(p, [(.013, 1.445), (.011, 1.37), (.014, 1.300), (.045, 1.279), (.088, 1.272), (.124, 1.290), (.152, 1.330), (.180, 1.385), (.196, 1.425), (.150, 1.452), (.080, 1.452)], .0085, .0036)          # co nguc lon
        h += ranh(p, [(.018, 1.298), (.055, 1.272), (.100, 1.270), (.130, 1.290), (.150, 1.315)], .0105, -.0016, dau=.3); h += buou(p, (.085, 1.325), (.050, .034), .0012)
        h += ranh(p, [(0, 1.455), (0, 1.40), (0, 1.33), (0, 1.285)], .008, -.0016, dau=.1)          # ranh xuong uc
        h += ranh(p, [(0, 1.285), (0, 1.20), (0, 1.12), (0, 1.03), (0, .96)], .0065, -.0026, dau=.08, cuoi=.5)          # duong trang giua bung
        for c, r, k in (((.034, 1.253), (.027, .0215), .0022), ((.035, 1.201), (.029, .0235), .0024), ((.035, 1.146), (.029, .0240), .0022), ((.033, 1.065), (.029, .047), .0012)): h += buou(p, c, r, k, mu=1.7)          # cac mui bung
        for a, b, k in ((1.2285, 1.223, -.0017), (1.1755, 1.171, -.0018), (1.1185, 1.117, -.0013)): h += ranh(p, [(.004, a), (.020, a + .001), (.038, a - .003), (.064, b + .004)], .0078, k, dau=.2)          # vach gan ngang
        h += ranh(p, [(.070, 1.262), (.0705, 1.20), (.071, 1.14), (.067, 1.07), (.056, 1.01), (.040, .965)], .0095, -.0021, dau=.12, cuoi=.35)          # ria ngoai co thang bung
        h += ranh(p, [(.016, 1.287), (.046, 1.262), (.076, 1.226), (.100, 1.185), (.116, 1.150)], .012, -.0010)          # cung suon
        h += ranh(p, [(.136, 1.062), (.118, 1.030), (.094, .992), (.068, .958), (.046, .925)], .010, -.0024, dau=.15)          # ranh ben hong (day chang ben)
        h += buou(p, (.112, 1.070), (.026, .030), .0020, goc=-35); return h
    to += vung(ss(.02, .40, -ny) * than_d, truoc)
    to += vung(ss(.02, .35, -ny) * than, lambda i: ranh(np.stack([P[i, 0], z[i]], 1), [(.014, 1.474), (.045, 1.474), (.085, 1.471), (.125, 1.479), (.165, 1.492)], .0068, .0036, dau=.10) + ranh(np.stack([P[i, 0], z[i]], 1), [(.030, 1.4905), (.070, 1.492), (.110, 1.497), (.145, 1.506)], .0085, -.0034) + ranh(np.stack([P[i, 0], z[i]], 1), [(.060, 1.455), (.105, 1.455), (.150, 1.465), (.172, 1.455)], .009, -.0017) + buou(np.stack([P[i, 0], z[i]], 1), (0, 1.480), (.010, .011), -.0030))          # xuong don, ho tren don, ho duoi don, hom co
    nho += vung(ss(.2, .5, -ny) * than_d, lambda i: buou(np.stack([P[i, 0], z[i]], 1), (0, 1.0745), (.0045, .0065), -.0022) + ranh(np.stack([P[i, 0], z[i]], 1), [(0, 1.088), (.0078, 1.080), (.0066, 1.068), (0, 1.0635)], .0026, .0007, dau=.02))          # ron
    # ------------------------------------------------------------ suon: co rang cua, mep lung rong
    def suon(i):
        p = np.stack([P[i, 1], z[i]], 1); h = 0
        for k, (y0, z0) in enumerate(((-.052, 1.316), (-.060, 1.284), (-.062, 1.252), (-.060, 1.220))): h += buou(p, (y0 + .012, z0 + .004), (.024, .0095), .0027 - .0003 * k, goc=-28, mu=1.3) + ranh(p, [(y0 - .016, z0 - .004), (y0 + .008, z0 - .014), (y0 + .034, z0 - .027)], .0066, -.0017)
        h += ranh(p, [(.002, 1.36), (-.008, 1.30), (-.002, 1.23), (.014, 1.16)], .010, -.0019) + ranh(p, [(.026, 1.35), (.022, 1.28), (.030, 1.20), (.044, 1.13)], .017, .0024)
        for zz, k in ((1.185, .0011), (1.160, .0009)): h += ranh(p, [(-.075, zz - .012), (-.03, zz), (.02, zz + .018)], .008, k)          # suon duoi
        return h
    to += vung(ss(.35, .8, nx) * than_d * ss(1.08, 1.14, z), suon)
    # ------------------------------------------------------------ lung
    def sau(i):
        p = np.stack([P[i, 0], z[i]], 1); h = ranh(p, [(0, 1.50), (0, 1.40), (0, 1.28), (0, 1.16), (0, 1.06), (0, 1.02)], .0095, -.0034, dau=.08, cuoi=.15)          # ranh song lung
        h += ranh(p, [(.030, 1.30), (.031, 1.22), (.032, 1.13), (.028, 1.055)], .016, .0030, dau=.3) + ranh(p, [(.060, 1.25), (.064, 1.17), (.058, 1.08)], .011, -.0016)          # co dung song lung
        h += ranh(p, [(.060, 1.455), (.066, 1.405), (.074, 1.355), (.090, 1.318)], .0150, -.0017, dau=.35) + ranh(p, [(.076, 1.445), (.081, 1.40), (.092, 1.350), (.104, 1.325)], .0150, .0018, dau=.35)          # bo trong xuong ba vai
        h += ranh(p, [(.072, 1.440), (.110, 1.456), (.150, 1.476), (.178, 1.487)], .0090, .0022) + buou(p, (.122, 1.405), (.030, .030), .0022, goc=30) + ranh(p, [(.094, 1.318), (.128, 1.335), (.158, 1.368)], .0150, -.0013, dau=.35)          # gai vai, co duoi gai, mep duoi ba vai
        h += ranh(p, [(.006, 1.215), (.034, 1.285), (.060, 1.345)], .009, -.0011) + ranh(p, [(.132, 1.28), (.108, 1.20), (.080, 1.125), (.050, 1.060)], .012, -.0015) + ranh(p, [(.118, 1.30), (.092, 1.22), (.062, 1.14)], .020, .0014)          # mep co thang, mep co lung rong
        h += ranh(p, [(.018, 1.50), (.05, 1.515), (.09, 1.515)], .016, .0012) + buou(p, (.042, 1.045), (.008, .009), -.0016)
        for k in range(7): h += buou(p, (0, 1.465 + .0 - .031 * k), (.006, .008), .0008 * (1 - k * .09))          # mau gai dot song
        return h
    to += vung(ss(.02, .40, ny) * than_d, sau)
    # ------------------------------------------------------------ co
    co = np.clip(w_co + .6 * ss(.1, .5, w_vai) + than * (z > 1.44), 0, 1) * ss(1.44, 1.47, z) * (1 - ss(1.60, 1.63, z))
    def co_(i):
        q = P[i]; h = ranh(q, [(.060, .004, 1.612), (.050, -.014, 1.570), (.032, -.036, 1.520), (.013, -.046, 1.480)], .0095, .0036, dau=.12) + ranh(q, [(.066, .004, 1.585), (.060, -.004, 1.545), (.050, -.014, 1.510)], .010, -.0016)
        h += ranh(q, [(.020, -.048, 1.55), (.020, -.050, 1.52), (.010, -.050, 1.49)], .007, -.0018) + np.exp(-((q[:, 0] / .009) ** 2 + ((q[:, 2] - 1.533) / .010) ** 2)) * .0026 * (q[:, 1] < -.02)          # hau
        return h + np.exp(-((q[:, 0] / .013) ** 2 + ((q[:, 2] - 1.513) / .006) ** 2)) * .0009 * (q[:, 1] < -.02)
    to += vung(co, co_)
    # ------------------------------------------------------------ canh tay tren
    def tren(i):
        c = TAY_T()(P[i]); h = c.buou((.20, 95), (.062, .030), .0026, mu=1.2) + c.buou((.17, 42), (.055, .017), .0016) + c.buou((.17, 148), (.055, .017), .0016)          # ba dau co vai
        h += c.ranh([(-.02, 62), (.16, 68), (.36, 80)], .0055, -.0011) + c.ranh([(-.02, 128), (.16, 122), (.36, 104)], .0055, -.0011) + c.ranh([(.10, 12), (.27, 34), (.46, 84)], .0100, -.0019, dau=.35) + c.ranh([(.12, 176), (.28, 152), (.46, 100)], .0100, -.0019, dau=.35)          # mep duoi co vai
        h += c.buou((.60, -4), (.055, .024), .0030, mu=1.25) + c.ranh([(.40, 66), (.60, 60), (.80, 52), (.94, 44)], .0075, -.0022) + c.ranh([(.30, -66), (.55, -62), (.80, -52), (.95, -40)], .0075, -.0022) + c.ranh([(.34, 2), (.5, 0), (.66, -3)], .005, -.0006)          # nhi dau va ranh hai ben
        h += c.buou((.42, 138), (.050, .020), .0026, mu=1.2) + c.buou((.48, 208), (.060, .020), .0024, mu=1.2) + c.ranh([(.44, 172), (.62, 172), (.80, 176), (.92, 180)], .0095, -.0020) + c.buou((.72, 92), (.055, .012), .0012)          # tam dau
        return h + c.buou((.995, 180), (.011, .012), .0022)          # mom khuyu
    to += vung(np.clip(w_tay * 1.1 + w_vai * ss(.15, .175, P[:, 0]) * .9 + .5 * w_ct * (w_tay > .05), 0, 1) * ss(-.9, -.3, nx + .6), tren)
    def duoi(i):
        c = TAY_D()(P[i]); h = c.ranh([(-.12, 70), (.06, 62), (.24, 62), (.42, 74), (.60, 86)], .0135, .0030, dau=.15) + c.ranh([(.02, 88), (.18, 92), (.40, 104), (.62, 118)], .0055, -.0018)          # co canh tay quay
        h += c.ranh([(.05, 112), (.22, 124), (.40, 138), (.60, 152)], .0100, .0024) + c.ranh([(.08, 142), (.26, 154), (.46, 166), (.66, 174)], .0050, -.0015) + c.ranh([(.05, 168), (.24, 180), (.44, 190)], .0095, .0017)          # co duoi ngon
        h += c.ranh([(.04, 212), (.30, 216), (.60, 222), (.90, 228)], .0060, -.0020) + c.buou((.22, -62), (.050, .020), .0024, goc=8) + c.buou((.24, -10), (.045, .018), .0014) + c.ranh([(.05, 18), (.20, 14), (.40, 6)], .007, -.0015)          # bo xuong tru, co gap
        h += c.ranh([(.66, 2), (.82, 3), (.985, 4)], .0030, .0014) + c.ranh([(.70, 26), (.84, 24), (.985, 26)], .0030, .0010) + c.ranh([(.72, 13), (.985, 14)], .0026, -.0006) + c.buou((.955, 205), (.009, .009), .0026)          # gan co tay, mom tru
        return h
    to += vung(np.clip(w_ct * 1.1 + .25 * w_tay * (w_ct > .05), 0, 1), duoi)
    # ------------------------------------------------------------ dui, goi, cang chan
    def dui(i):
        c = DUI()(P[i]); h = c.buou((.42, 4), (.13, .028), .0030, mu=1.2) + c.ranh([(.22, 32), (.45, 30), (.66, 28), (.82, 26)], .0080, -.0017) + c.ranh([(.30, -26), (.50, -24), (.70, -20), (.84, -16)], .0080, -.0017)          # co thang dui
        h += c.buou((.62, 58), (.11, .026), .0030, mu=1.1) + c.buou((.865, -40), (.040, .025), .0040, goc=-10, mu=1.2) + c.buou((.80, 40), (.045, .017), .0016)          # rong ngoai, giot nuoc trong
        h += c.ranh([(.10, 92), (.35, 92), (.60, 96), (.85, 104)], .0165, -.0013, dau=.35) + c.ranh([(.08, -14), (.30, -42), (.60, -72), (.90, -92)], .0160, -.0011, dau=.35)          # dai chau chay, co may
        h += c.ranh([(.30, 180), (.50, 180), (.72, 180), (.92, 180)], .012, -.0022) + c.buou((.50, 150), (.12, .026), .0016) + c.buou((.50, 212), (.12, .026), .0016) + c.ranh([(.80, 142), (.92, 136), (1.03, 130)], .0090, .0022, dau=.45) + c.ranh([(.80, 218), (.92, 226), (1.03, 232)], .0090, .0022, dau=.45)          # dui sau va hai gan khoeo
        return h + c.ranh([(.94, 180), (1.0, 180), (1.05, 180)], .016, -.0014)
    to += vung(np.clip(w_dui * 1.1 + .6 * w_cang * ss(.48, .5, z), 0, 1) * ss(.965, .90, z), dui)
    gx = np.interp(z, [.40, .503, .6], [.1265, .123, .118]).astype(F4)          # truc goi nhin tu truoc
    def goi(i):
        p = np.stack([P[i, 0] - gx[i], z[i]], 1); h = buou(p, (0, .500), (.0215, .0250), .0032, mu=1.6) + ranh(p, [(-.026, .520), (-.029, .498), (-.022, .474), (-.010, .462)], .0095, -.0015, dau=.3) + ranh(p, [(.026, .520), (.029, .498), (.022, .474), (.010, .462)], .0095, -.0015, dau=.3)          # xuong banh che
        h += ranh(p, [(0, .482), (.001, .455), (.002, .428)], .0078, .0025, dau=.38) + buou(p, (.002, .430), (.014, .017), .0013) + buou(p, (-.016, .463), (.008, .008), .0016) + buou(p, (.017, .463), (.008, .008), .0016) + ranh(p, [(0, .565), (0, .545), (0, .520)], .014, .0011, dau=.48)          # gan duoi goi, cu xuong chay
        return h
    to += vung(ss(.05, .45, -ny) * np.clip(w_dui + w_cang, 0, 1) * ss(.40, .42, z) * ss(.60, .57, z), goi)
    def cang(i):
        c = CANG()(P[i]); h = c.ranh([(.16, -8), (.36, -14), (.60, -18), (.84, -28), (.95, -40)], .0100, .0017, dau=.3) + c.ranh([(.14, 14), (.34, 10), (.58, 4), (.80, -4)], .0115, -.0008, dau=.35) + c.ranh([(.18, -32), (.38, -38), (.62, -44), (.82, -56)], .0125, -.0009, dau=.35)          # canh xuong chay
        h += c.buou((.28, 32), (.085, .017), .0022) + c.ranh([(.12, 62), (.34, 58), (.60, 60), (.80, 74)], .0110, -.0011, dau=.35)          # co chay truoc
        h += c.buou((.255, 214), (.075, .030), .0040, goc=4, mu=1.35) + c.buou((.235, 146), (.068, .027), .0034, goc=-4, mu=1.35) + c.ranh([(.08, 181), (.24, 180), (.42, 180)], .0080, -.0026)          # hai dau bap chan
        h += c.ranh([(.36, 246), (.435, 222), (.455, 204), (.50, 186)], .0140, -.0016, dau=.3) + c.ranh([(.31, 110), (.375, 138), (.395, 158), (.46, 176)], .0140, -.0015, dau=.3) + c.ranh([(.18, 102), (.36, 102), (.56, 110)], .0110, -.0010, dau=.3) + c.ranh([(.20, 262), (.38, 258), (.58, 246)], .0115, -.0011, dau=.3)          # mep duoi bap chan, co dep
        h += c.ranh([(.58, 180), (.74, 180), (.90, 180), (1.06, 180)], .0080, .0034, dau=.25, cuoi=.1) + c.ranh([(.70, 142), (.84, 138), (.98, 136)], .0100, -.0026) + c.ranh([(.70, 218), (.84, 222), (.98, 224)], .0100, -.0026)          # gan got
        return h + c.buou((.965, 84), (.013, .012), .0030) + c.buou((.94, -84), (.014, .013), .0030)          # mat ca
    to += vung(np.clip(w_cang * 1.1 + .6 * w_chan * ss(.05, .08, z) + .3 * w_dui * (w_cang > .1), 0, 1) * ss(.47, .44, z), cang)
    # ------------------------------------------------------------ ban tay, ban chan: gan, dot ngon (ben trai lam chuan)
    def ban(i):
        q = P[i].copy(); k = TAY["l"]; n = Ns[i] @ k["q"]; lung = ss(.1, .55, -n); long_ = ss(.1, .55, n); phang = lambda X: X - (X @ k["q"])[..., None] * k["q"]; r = phang(q).astype(F4); h = np.zeros(len(i), F4); w = W[i]; a = phang(GOC["hand_l"] + k["h"] * .004)
        for g in NGON: m = phang(GOC[g + "_01_l"]); h += lung * (ranh(r, [a + (m - a) * .16, a + (m - a) * .55, m], .0026, .0012, dau=.12, cuoi=.05) + .0019 * np.exp(-(((r - m) ** 2).sum(1)) / .0068 ** 2))          # gan duoi va mau xuong ban
        M_ = [phang(GOC[g + "_01_l"]) for g in NGON]
        for x, y in zip(M_, M_[1:]): c = (x + y) / 2; h += lung * ranh(r, [a + (c - a) * .45, a + (c - a) * .75, c], .0042, -.0012)
        for g in NGON + ("thumb",):
            for j in (2, 3):
                o, d = GOC["%s_0%d_l" % (g, j)], don(GOC["%s_0%d_l" % (g, j)] - GOC["%s_0%d_l" % (g, j - 1)]); u = (q - o) @ d; gan = np.exp(-(((q - o) ** 2).sum(1)) / .012 ** 2); h += gan * (.0007 * np.exp(-(u / .006) ** 2) * lung - lung * .00045 * (np.exp(-((u - .0018) / .0007) ** 2) + np.exp(-((u + .0018) / .0007) ** 2) + .7 * np.exp(-(u / .0006) ** 2)) - long_ * .0006 * np.exp(-((u + .001) / .0011) ** 2))
        return h
    nho += vung(w_ban * (w_ct < .6), ban)
    def chan(i):
        q = P[i]; h = np.zeros(len(i), F4); B, K = GOC["ball_l"], GOC["foot_l"]; tr_ = ss(.1, .5, N[i, 2]); p = q[:, :2]; f = don((B - K)[:2]); g = np.array([-f[1], f[0]]); g = g if g[0] > 0 else -g
        for j, x in enumerate((-.030, -.013, .004, .019, .032)): e = B[:2] + g * x + f * (.012 - .010 * j); a = K[:2] + g * (x * .25) + f * .030; h += tr_ * ranh(p.astype(F4), [a, a + (e - a) * .5, e], .0034 if j else .0044, .0015 if j else .0020, dau=.15, cuoi=.1)
        return h
    nho += vung(w_chan, chan)
    nho += mach_mau(P, Ns, W, (w_tay, w_ct, w_ban, w_chan)); nho += khac_mat(P0, N, W)
    return to.astype(F4), nho.astype(F4)


def mach_mau(P, N, W, w):
    """tinh mach noi nhe o cang tay, mu ban tay, bap tay, mu ban chan"""
    w_tay, w_ct, w_ban, w_chan = w; h = np.zeros(len(P), F4); i = np.nonzero(w_ct + w_tay > .02)[0]
    if len(i):
        c = TAY_D()(P[i]); m = np.clip(w_ct[i] * 1.2, 0, 1); k = lambda Q, r, a: c.ranh(Q, r, a, dau=.14)
        h[i] += m * (k([(.10, 30), (.24, 40), (.40, 34), (.58, 52), (.78, 66), (.95, 96)], .0018, .0010) + k([(.24, 40), (.34, 66), (.50, 80), (.60, 74)], .0015, .0008) + k([(.14, -36), (.32, -24), (.48, -34), (.68, -18), (.84, -26)], .0015, .0008) + k([(.50, 150), (.66, 140), (.82, 150), (.97, 158)], .0015, .0007) + k([(.48, -34), (.60, -52), (.74, -60)], .0013, .0006))
        c = TAY_T()(P[i]); h[i] += np.clip(w_tay[i] * 1.2, 0, 1) * (c.ranh([(.34, 50), (.50, 44), (.68, 42), (.84, 34), (.97, 24)], .0024, .0005, dau=.45) + c.ranh([(.52, -44), (.70, -36), (.86, -24)], .0016, .0005, dau=.2))
    i = np.nonzero(w_ban > .3)[0]
    if len(i):
        k = TAY["l"]; ph = lambda X: X - (X @ k["q"])[..., None] * k["q"]; r = ph(P[i]).astype(F4); a = GOC["hand_l"]; h_, t_ = k["h"], k["t"]; d = lambda u, v: ph(a + h_ * u + t_ * v); lung = ss(.0, .5, -(N[i] @ k["q"]))
        for Q in ([(.008, .012), (.028, .020), (.050, .014), (.072, .020)], [(.028, .020), (.044, .030), (.062, .034)], [(.014, -.014), (.036, -.010), (.056, -.018), (.074, -.014)], [(.036, -.010), (.050, .002), (.066, .000)]): h[i] += lung * ranh(r, [d(*q) for q in Q], .0015, .0008, dau=.15)
    i = np.nonzero(w_chan > .3)[0]
    if len(i):
        K = GOC["foot_l"]; B = GOC["ball_l"]; f = don((B - K)[:2]); g = np.array([-f[1], f[0]]); g = g if g[0] > 0 else -g; d = lambda u, v: K[:2] + f * u + g * v; p = P[i, :2].astype(F4); tr_ = ss(.15, .5, N[i, 2])
        for Q in ([(.02, -.018), (.05, -.022), (.085, -.010), (.115, -.016)], [(.05, .018), (.08, .008), (.105, .016), (.128, .010)], [(.085, -.010), (.10, .002), (.105, .016)]): h[i] += tr_ * ranh(p, [d(*q) for q in Q], .0017, .0009, dau=.15)
    return h


def khac_mat(P, N, W):
    """nep mat: mi, quang mat, mui - mep, moi, tran (toa do nhin thang: x, z)"""
    h = np.zeros(len(P), F4); i = np.nonzero((cot(W, "head") > .3) & (P[:, 1] < .0) & (P[:, 2] > 1.54))[0]
    if not len(i): return h
    q = np.stack([P[i, 0] + .0006, P[i, 2]], 1).astype(F4); p = np.stack([np.abs(q[:, 0]), q[:, 1]], 1); m = ss(-.05, .25, -N[i, 1]); tr = (q[:, 0] > 0) * 1.; k = lambda Q, w, a, **t: ranh(p, Q, w, a, **t)
    g = k([(.0165, 1.6255), (.0212, 1.6175), (.0272, 1.6075), (.0312, 1.5975)], .0024, -.0009, dau=.25) * (.9 + .2 * tr) + k([(.0262, 1.5945), (.0285, 1.5910), (.0300, 1.5860)], .0016, -.0006)          # ranh mui - mep, khoe mieng
    g += k([(.0150, 1.6590), (.0210, 1.6530), (.0300, 1.6505), (.0385, 1.6530)], .0025, -.0009, dau=.25) + k([(.0180, 1.6605), (.0260, 1.6580), (.0360, 1.6580), (.0430, 1.6615)], .0009, -.00040)          # quang mat met
    g += k([(.0165, 1.6670), (.0230, 1.6728), (.0320, 1.6748), (.0410, 1.6722), (.0465, 1.6675)], .0008, -.0006)          # nep mi tren
    for Q in ([(.0465, 1.6668), (.0520, 1.6700), (.0570, 1.6722)], [(.0470, 1.6652), (.0530, 1.6650), (.0590, 1.6640)], [(.0460, 1.6632), (.0510, 1.6605), (.0560, 1.6575)]): g += k(Q, .0007, -.00025)          # duoi mat
    g += k([(.0060, 1.6785), (.0068, 1.6850), (.0060, 1.6935)], .0021, -.00034, dau=.48) * (.7 + .6 * tr)          # cau may
    for z0, x1, h0 in ((1.7025, .034, .00022), (1.7125, .038, .00026), (1.7220, .030, .00018)): g += ranh(q, [(-x1, z0 - .0015), (-x1 * .5, z0 + .0012), (0, z0 - .0006), (x1 * .5, z0 + .0014), (x1, z0 - .0012)], .0011, -h0, dau=.25)          # nep tran
    g += k([(0, 1.6004), (.0062, 1.6027), (.0150, 1.6000), (.0252, 1.5950)], .0011, .0004, dau=.02) + k([(0, 1.5812), (.0100, 1.5825), (.0190, 1.5868), (.0250, 1.5932)], .0013, .00025, dau=.02)          # vien moi
    g += k([(.0036, 1.6150), (.0046, 1.6095), (.0060, 1.6035)], .0014, .0004) + k([(.0100, 1.6325), (.0148, 1.6310), (.0174, 1.6250), (.0168, 1.6180)], .0011, -.0007) + k([(0, 1.5752), (.0100, 1.5765), (.0165, 1.5795)], .0026, -.0006, dau=.05)          # nhan trung, canh mui, ranh cam
    moi = mat_moi(P[i], N[i]); g -= moi * .00022 * np.abs(perlin(np.stack([q[:, 0] * 900, q[:, 1] * 120, q[:, 1] * 0], 1), 31)) * 2; h[i] = g * m; return h


HAIR_Z = ([0, 12, 22, 33, 45, 55, 64, 68, 73, 76, 80, 90, 100, 108, 117, 131, 152, 180], [1.7350, 1.7375, 1.7385, 1.7310, 1.7160, 1.7010, 1.6840, 1.6560, 1.6500, 1.6620, 1.6840, 1.6860, 1.6800, 1.6640, 1.6440, 1.6180, 1.6000, 1.5960])          # duong chan toc: goc quanh dau (do, 0 = giua tran) -> cao do
RAU_Z = ([0, 10, 14, 18, 24, 33, 45, 58, 66, 74, 80], [1.6130, 1.6125, 1.6085, 1.6035, 1.6030, 1.6075, 1.6180, 1.6350, 1.6480, 1.6540, 1.6300])          # mep tren cua rau
MOI = [(0, 1.6004), (.0062, 1.6027), (.0150, 1.6000), (.0256, 1.5946), (.0190, 1.5868), (.0100, 1.5825), (0, 1.5812)]
goc_dau = lambda P: np.degrees(np.arctan2(np.abs(P[:, 0]), -(P[:, 1] + .002)))
def mat_moi(P, N, mep=.0011): p = np.stack([np.abs(P[:, 0]), P[:, 2]], 1).astype(F4); return mieng(p, MOI[:-1] + [(0, 1.5812), (-.010, 1.590)], mep, 1.) * (P[:, 1] < -.085) * (P[:, 2] < 1.606) * (P[:, 2] > 1.578)


# ================================================================== luoi than
TEX_DA = os.path.join(G_, "skins", "young_caucasian_male", "young_lightskinned_male_diffuse.png"); VUNG = ("dau", "than", "canh_tay", "cang_tay", "hong", "dui", "cang_chan", "ban_chan")


def luoi_thap():
    """bo cac mat khong bao gio thay (long mieng, phan sau hoc mat): giu 3 vong sat bo moi, 2 vong sat bo mi; vong trong cung cua mieng ep khep lai thanh mot duong nen khong nhin xuyen qua khe moi"""
    V0, F, UV, W = Z_["V"].astype(float).copy(), Z_["F"], Z_["UV"], Z_["W"]; U = UV.reshape(-1, 4, 2); u = U.mean(1); cao = V0[F].mean(1)[:, 2] > 1.4; mi_ = (u[:, 0] > .755) & (u[:, 1] < .14) & cao; hoc = (u[:, 0] < .155) & (u[:, 1] > .54) & (u[:, 1] < .64) & cao; xoa = np.zeros(len(F), bool)
    for dao, vong in ((mi_, 3), (hoc, 2)):
        mo = np.zeros(len(V0), bool); mo[F[~dao].ravel()] = True
        for _ in range(vong): mo[F[dao & mo[F].any(1)].ravel()] = True
        xoa |= dao & ~mo[F].all(1)
    con = F[~xoa & mi_]; e = np.sort(np.concatenate([con[:, [k, (k + 1) % 4]] for k in range(4)]), 1); g, n = np.unique(e, axis=0, return_counts=True); bien = np.setdiff1d(np.unique(g[n == 1]), np.unique(F[~mi_])); V0[bien, 2] = V0[bien, 2].mean(); V0[bien, 1] = V0[bien, 1].mean() * .5 + V0[bien, 1] * .5
    F, U = F[~xoa], U[~xoa]; d = np.unique(F); m = np.full(len(V0), -1); m[d] = np.arange(len(d)); print("bo %d mat khuat" % xoa.sum()); return V0[d], m[F], U, W[d]


def chia(V0, F, U, n=2):
    """luoi chia nho (be mat gioi han tron): dinh, tam giac, UV tam giac, phap tuyen"""
    o = mesh("_chia", V0, F, None, uv=U.reshape(-1, 2)); o = subdiv(o, n); me = o.data; P, N = verts(o), normals(o); k = len(me.polygons); q = np.empty(k * 4, np.int32); me.polygons.foreach_get("vertices", q); q = q.reshape(-1, 4); u = np.empty(k * 8, F4); me.uv_layers[0].data.foreach_get("uv", u); u = u.reshape(-1, 4, 2)
    return o, P, np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), np.concatenate([u[:, [0, 1, 2]], u[:, [0, 2, 3]]]), N


def dung_khung(o):
    """tiep tuyen MikkTSpace theo goc mat cua luoi thap da nhac: (tam giac -> 3 goc): T, dau, N, UV, dinh"""
    me = o.data; me.calc_tangents(uvmap=me.uv_layers[0].name); n = len(me.loops); g = lambda a, k: (lambda x: (me.loops.foreach_get(a, x), x.reshape(-1, k) if k > 1 else x)[1])(np.empty(n * k, F4)); T, N, S = g("tangent", 3), g("normal", 3), g("bitangent_sign", 1); me.calc_loop_triangles(); t = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", t); t = t.reshape(-1, 3); u = np.empty(n * 2, F4); me.uv_layers[0].data.foreach_get("uv", u); v = np.empty(n, np.int32); me.loops.foreach_get("vertex_index", v); me.free_tangents()
    return dict(t=t, T=T, N=N, S=S, uv=u.reshape(-1, 2)[t], v=v[t])


def doc_h(h, idx, i3, uv3, S):
    """do doc be mat (3 chieu) cua anh do cao h (mang theo diem anh idx) ; i3, uv3: dinh 3 chieu va UV cua tam giac chua diem anh"""
    L = np.zeros(S * S, F4); L[idx] = h; C = np.zeros(S * S, bool); C[idx] = True; r = []
    for b in (1, S):
        p, t = np.minimum(idx + b, S * S - 1), np.maximum(idx - b, 0); cp, ct = C[p], C[t]; r.append(((np.where(cp, L[p], h) - np.where(ct, L[t], h)) / np.maximum(cp.astype(F4) + ct, 1)) * S)
    e1, e2, a, b = i3[:, 1] - i3[:, 0], i3[:, 2] - i3[:, 0], uv3[:, 1] - uv3[:, 0], uv3[:, 2] - uv3[:, 0]; D = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]; D = np.where(np.abs(D) < 1e-14, 1e-14, D)[:, None]; Pu, Pv = (e1 * b[:, 1:] - e2 * a[:, 1:]) / D, (e2 * a[:, :1] - e1 * b[:, :1]) / D
    E, F_, G = (Pu * Pu).sum(1), (Pu * Pv).sum(1), (Pv * Pv).sum(1); K = np.maximum(E * G - F_ * F_, 1e-20); x, y = (G * r[0] - F_ * r[1]) / K, (E * r[1] - F_ * r[0]) / K; return (Pu * x[:, None] + Pv * y[:, None]).astype(F4)


def anh_phap(Nc, K, tid, B):
    """phap tuyen the gioi Nc -> mau anh phap tuyen trong khung tiep tuyen K cua luoi thap"""
    t = K["t"][tid]; I = lambda X: np.einsum("ijk,ij->ik", X[t], B); T, N = chuan(I(K["T"])), chuan(I(K["N"])); s = np.sign(np.einsum("ij,ij->i", K["S"][t], B))[:, None]; Bt = np.cross(N, T) * s; T_ = chuan(T - N * (T * N).sum(1, keepdims=True)); n = chuan(Nc); r = np.stack([(n * T_).sum(1), (n * Bt).sum(1), np.maximum((n * N).sum(1), .08)], 1); return chuan(r) * .5 + .5


def dung_than(S):
    V0, F, U, W = luoi_thap(); hi, P2, T2, U2, N2 = chia(V0, F, U); print("tam giac ban cao", len(T2), "%.0fs" % (time.time() - T0))
    i, t, B = quet(U2, S)
    if "chidau" in BUOC: k = P2[T2[t]].mean(1)[:, 2] > 1.50; i, t, B = i[k], t[k], B[k]          # thu nhanh khuon mat
    P, N = noi(P2.astype(F4), T2, t, B), chuan(noi(N2.astype(F4), T2, t, B)); Ft = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]); Ut = np.concatenate([U[:, [0, 1, 2]], U[:, [0, 2, 3]]]); j, tl, Bl = quet(Ut, S); wm = np.zeros((S * S, W.shape[1]), F4)
    for a in np.array_split(np.arange(len(j)), 12): wm[j[a]] = np.einsum("ijk,ij->ik", W[Ft[tl[a]]].astype(F4), Bl[a])
    Wp = wm[i]; Wp /= np.maximum(Wp.sum(1, keepdims=True), 1e-6); del wm; print("diem anh", len(i), "%.0fs" % (time.time() - T0))
    H1, H2 = (np.concatenate(x) for x in zip(*[khac_than(P[a], N[a], Wp[a]) for a in np.array_split(np.arange(len(i)), 1 + len(i) // 900000)])); print("khac %.0fs  lon %.1f..%.1f mm  nho %.1f..%.1f" % (time.time() - T0, H1.min() * 1e3, H1.max() * 1e3, H2.min() * 1e3, H2.max() * 1e3))
    return dict(V0=V0, F=F, U=U, W=W, hi=hi, P2=P2, T2=T2, U2=U2, N2=N2, i=i, t=t, B=B, P=P, N=N, Wp=Wp, H1=H1, H2=H2, S=S)


def nhac_cao(D):
    """ban cao hinh hoc that (de xem dat xam va nuong bong khuat): day dinh luoi chia nho theo anh do cao"""
    S = D["S"]; M = np.zeros((S * S, 1), F4); M[D["i"], 0] = D["H1"] + D["H2"]; C = np.zeros(S * S, bool); C[D["i"]] = True; M = lap(M.reshape(S, S, 1), C.reshape(S, S))[..., 0]; uv = np.zeros((len(D["P2"]), 2)); uv[D["T2"].ravel()] = D["U2"].reshape(-1, 2); x = np.clip((uv * S).astype(int), 0, S - 1); h = M[x[:, 1], x[:, 0]]; P = D["P2"] + D["N2"] * h[:, None]; D["hi"].data.vertices.foreach_set("co", P.astype(F4).ravel()); D["hi"].data.update(); return D["hi"]


# ================================================================== mau da
def nhieu(P, f, o=3, seed=0): return np.concatenate([fbm(x, f, o, seed=seed) for x in np.array_split(P, 1 + len(P) // 400000)]).astype(F4)


class Long:
    """Ve tung soi long ngan len UV: gieo tai diem anh, keo theo huong 3 chieu"""
    def __init__(s, D, seed=3): s.D, s.S = D, D["S"]; s.r = np.random.default_rng(seed); s.J = jac(D)
    def ve(s, mat_do, huong, dai, dam, so, cong_=.0, mem=.5):
        """mat_do (theo diem anh): xac suat; huong(P, N) -> vecto; dai (m), dam 0..1; so: tong so soi -> lop phu 0..1 theo diem anh"""
        D, S, r = s.D, s.S, s.r; dt = np.linalg.norm(np.cross(*s.J), axis=1); q = mat_do * dt; n = int(so); c = np.cumsum(q.astype(np.float64)); k = np.searchsorted(c, r.random(n) * c[-1]); k = np.minimum(k, len(q) - 1); P, N = D["P"][k], D["N"][k]; d = huong(P, N).astype(float); d = d - N * (d * N).sum(1, keepdims=True); d = chuan(d + chuan(np.cross(N, d)) * r.normal(0, .28, (n, 1)))
        Pu, Pv = s.J[0][k], s.J[1][k]; E, F_, G = (Pu * Pu).sum(1), (Pu * Pv).sum(1), (Pv * Pv).sum(1); K = np.maximum(E * G - F_ * F_, 1e-20); a, b = (Pu * d).sum(1), (Pv * d).sum(1); uv = np.stack([(G * a - F_ * b) / K, (E * b - F_ * a) / K], 1) * S; L = dai * r.uniform(.6, 1.25, n); A_ = np.zeros(S * S, F4); i = D["i"][k]; x0 = np.stack([i % S, i // S], 1) + r.random((n, 2)) - .5; buoc = int(max(3, np.ceil(np.percentile(np.linalg.norm(uv, axis=1) * L, 95) * 1.5))); dd = dam * (S / 2048) ** .8 * r.uniform(.6, 1.1, n); ng = np.stack([-uv[:, 1], uv[:, 0]], 1) * r.normal(0, cong_ + 1e-6, (n, 1))
        for t in np.linspace(0, 1, buoc):
            p = x0 + uv * (L * t)[:, None] + ng * (L * t * t)[:, None]; f = np.floor(p).astype(int); w = p - f; al = dd * (1 - mem * t)
            for dx in (0, 1):
                for dy in (0, 1): X, Y = f[:, 0] + dx, f[:, 1] + dy; ok = (X >= 0) & (X < S) & (Y >= 0) & (Y < S); np.maximum.at(A_, (Y * S + X)[ok], (al * (w[:, 0] if dx else 1 - w[:, 0]) * (w[:, 1] if dy else 1 - w[:, 1]) * 1.6)[ok].astype(F4))
        return np.clip(A_[D["i"]], 0, 1)


def jac(D):
    X, u = D["P2"][D["T2"][D["t"]]], D["U2"][D["t"]]; e1, e2, a, b = X[:, 1] - X[:, 0], X[:, 2] - X[:, 0], u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]; K = a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]; K = np.where(np.abs(K) < 1e-14, 1e-14, K)[:, None]; return ((e1 * b[:, 1:] - e2 * a[:, 1:]) / K).astype(F4), ((e2 * a[:, :1] - e1 * b[:, :1]) / K).astype(F4)


SEO = [([(.030, -.103, 1.640), (.040, -.092, 1.632), (.046, -.084, 1.620)], .0009, .0005), ([(-.034, -.104, 1.690), (-.039, -.101, 1.681), (-.041, -.099, 1.675)], .0009, .0004),          # go ma trai, chan may phai
       ([(.060, -.095, 1.405), (.085, -.097, 1.385), (.112, -.088, 1.368), (.130, -.078, 1.360)], .0016, .0008), ([(-.100, -.100, 1.170), (-.085, -.110, 1.150), (-.078, -.112, 1.128)], .0015, .0007), ([(.060, .100, 1.300), (.030, .108, 1.262), (-.008, .104, 1.235)], .0017, .0008), ([(-.262, -.012, 1.405), (-.276, -.006, 1.380), (-.284, .002, 1.352)], .0015, .0007), ([(-.395, -.075, 1.155), (-.410, -.090, 1.135), (-.424, -.108, 1.118)], .0013, .0006), ([(.400, -.030, 1.150), (.410, -.050, 1.128)], .0013, .0006), ([(-.135, -.095, .70), (-.150, -.088, .672)], .0016, .0007)]


def son_da(D, duong_may):
    """-> mau (sRGB 0..1), nham, do cao li ti (lo chan long, soi long) theo diem anh"""
    S, i, P, N, W = D["S"], D["i"], D["P"], D["N"], D["Wp"]; C = np.zeros(S * S, bool); C[i] = True; C = C.reshape(S, S); G3 = lambda *c: np.array(c, F4); am = np.stack([np.abs(P[:, 0]), P[:, 1], P[:, 2]], 1); z = P[:, 2]; fr = np.stack([am[:, 0], z], 1).astype(F4); sg = np.where(P[:, 0] < 0, -1, 1); Ns = N * np.stack([sg, sg * 0 + 1, sg * 0 + 1], 1)
    im = bpy.data.images.load(TEX_DA); im.scale(S, S) if im.size[0] != S else None; T = pixels(im)[..., :3].copy(); bpy.data.images.remove(im)
    dau, co, ban, chan, ct, cang, dui = (cot(W, *d) for d in (("head",), ("neck",), ("hand", "index", "middle", "ring", "pinky", "thumb"), ("foot", "ball"), ("lowerarm",), ("calf",), ("thigh",)))
    hong = ss(1.06, .99, z) * ss(.70, .80, z) * (1 - ct - ban > .5); mat_ = ss(.3, .7, dau)
    # --- anh goc: giu chi tiet, bo cac dom hong va chenh sang o duong noi
    X = T.reshape(-1, 3)[i].copy(); tb = np.median(X, 0); lo = lap(T, C); nen = bo(lo, max(2, S // 40)).reshape(-1, 3)[i]; r = X / np.maximum(nen, .05); gan_vu = np.exp(-((am[:, 0] - .0865) ** 2 + (z - 1.297) ** 2) / .012 ** 2) * (P[:, 1] < -.05); mep = ss(.80, 1., bo(C.astype(F4), max(1, S // 340)).ravel()[i])[:, None]; tu_do = np.clip(mat_ + ban + chan + .25 * gan_vu + np.exp(-(P[:, 0] ** 2 + (z - 1.075) ** 2) / .012 ** 2) * (P[:, 1] < 0), 0, 1)[:, None]
    r = np.clip(r, 1 - (.07 + .5 * tu_do), 1 + (.06 + .3 * tu_do)); r = 1 + (r - 1) * (1 - hong[:, None]) * mep; kl = (.35 + .25 * tu_do[:, 0] * (1 - mat_))[:, None] * (1 - hong[:, None]) * (.4 + .6 * mep); ty = r * (1 + np.clip(nen / tb - 1, -.22, .15) * kl); ty = ty ** np.array([1., .95, .9])
    # --- da ram nang
    da = np.broadcast_to(G3(.690, .480, .352), X.shape).copy(); n1, n2, n3 = nhieu(P, 9, 3, 11), nhieu(P, 38, 3, 12), nhieu(P, 120, 2, 13); than = np.clip(1 - dau - co - ct - ban - cang - chan, 0, 1)
    nang = np.clip(.75 * mat_ + .7 * co + .85 * ct + .9 * ban + .45 * cang + .6 * chan + .35 * ss(1.40, 1.48, z), 0, 1); da *= 1 + than[:, None] * G3(.045, .05, .055); da *= 1 - nang[:, None] * G3(.045, .085, .115); da *= 1 + n1[:, None] * G3(.05, .075, .085) + n2[:, None] * G3(.045, .085, .085) * (1 + .6 * mat_[:, None]); da *= 1 + hong[:, None] * G3(.03, .05, .06)
    do_ = np.zeros(len(P), F4); gan = lambda c, r_: np.exp(-((am - np.asarray(c, F4)) ** 2).sum(1) / r_ ** 2)
    for g in NGON: do_ += .44 * gan(GOC[g + "_01_l"], .014) * (Ns @ TAY["l"]["q"] < .1) + .40 * gan(GOC[g + "_02_l"], .009) + .34 * gan(GOC[g + "_03_l"], .008)
    k_ = GOC["lowerarm_l"]; do_ += .8 * gan(k_ + V(.018, .035, -.005), .030) + .30 * np.exp(-((am[:, 0] - .123) ** 2 + (z - .497) ** 2) / .036 ** 2) * (N[:, 1] < .1) * ss(.40, .43, z); do_ += mat_ * (.55 * np.exp(-((fr - (0, 1.627)) ** 2).sum(1) / .0135 ** 2) * (P[:, 1] < -.095) + .42 * np.exp(-((fr - (.037, 1.638)) ** 2).sum(1) / .017 ** 2) * (P[:, 1] < -.06) + .6 * ss(.0735, .078, am[:, 0]) * ss(1.60, 1.625, z)); do_ += chan * (.35 * ss(.035, .012, z) + .35 * ss(-.15, -.20, P[:, 1])) + .18 * np.exp(-((z - 1.470) / .022) ** 2) * (N[:, 1] < 0) * than + .16 * ban
    da *= 1 - np.clip(do_, 0, 1)[:, None] * (1 + .5 * n2[:, None]) * G3(.02, .19, .20)
    mau = da * ty
    H = D["H1"] + D["H2"]; ve = mach_mau(am, Ns.astype(F4), W, (cot(W, "upperarm"), ct, ban, chan)) / .0010; mau *= 1 - np.clip(ve, 0, 1)[:, None] * G3(.085, .03, .035)
    L = np.zeros((S * S, 1), F4); L[i, 0] = H; L = lap(L.reshape(S, S, 1), C); hom = (bo(L, max(1, S // 512))[..., 0] - L[..., 0]).ravel()[i]; hom2 = (bo(L, max(2, S // 170))[..., 0] - L[..., 0]).ravel()[i]; kh = np.clip(hom / .00030, -1, 1) * .7 + np.clip(hom2 / .0016, -1, 1) * .3; kh *= .30 + .70 * np.clip(mat_ + ban + chan, 0, 1); mau *= 1 - np.clip(kh, -.3, 1)[:, None] * G3(.06, .085, .095)          # ranh sam hon, go sang hon
    # --- mat
    mf = mat_ * (P[:, 1] < -.055); g2 = lambda c, a, b: np.exp(-(((fr[:, 0] - c[0]) / a) ** 2 + ((fr[:, 1] - c[1]) / b) ** 2)) * mf; mau *= 1 - np.clip(.9 * g2((.0285, 1.6550), .014, .0055) + .55 * g2((.019, 1.6600), .006, .006), 0, 1)[:, None] * G3(.13, .17, .13); mau *= 1 - g2((.031, 1.6715), .017, .0055)[:, None] * G3(.13, .19, .18)
    bo_mi = g2((.0305, 1.6655), .0145, .0062) * ss(.0, .0015, np.abs(D["P"][:, 1] + .09) * 0 + .002); mau *= 1 - .25 * bo_mi[:, None] * G3(.3, 1, 1) * .6
    mo = mat_moi(P, N, .0014) * mat_; moi_m = G3(.575, .365, .315) * (1 + n3[:, None] * .16) * (1 - .22 * np.exp(-((z - 1.5945) / .0022) ** 2))[:, None]; mau = mau * (1 - .82 * mo[:, None]) + moi_m * .82 * mo[:, None]; mau *= 1 - .35 * (np.exp(-((z - 1.5944) / .0011) ** 2) * mo)[:, None]
    lo_mui = mat_ * np.exp(-(((am[:, 0] - .0095) / .0042) ** 2 + ((P[:, 1] + .108) / .006) ** 2)) * ss(-.25, -.7, N[:, 2]) * (z > 1.612) * (z < 1.632); mau *= 1 - lo_mui[:, None] * G3(.55, .68, .68)
    # --- not ruoi, seo
    ng = np.random.default_rng(8); k = ng.integers(0, len(P), 70)
    for j in k:
        if mep[j, 0] < .995 or mat_[j] > .3 and ng.random() < .6 or hong[j] > .2: continue          # khong dat sat mep manh UV (bi keo thanh vet dai)
        d = ((P - P[j]) ** 2).sum(1); mau *= 1 - (np.exp(-d / (ng.uniform(.0006, .0015) ** 2)) * ng.uniform(.25, .6))[:, None] * G3(.55, .7, .75)
    cao, seo_n = np.zeros(len(P), F4), np.zeros(len(P), F4)
    for Q, w, h in SEO: e = ranh(P + n3[:, None] * .0012, Q, w * 1.5, 1., dau=.2); e *= ((P - np.mean(Q, 0)) ** 2).sum(1) < .0100; seo_n = np.maximum(seo_n, e); cao += e * h * .5 - ranh(P + n3[:, None] * .0012, Q, w * .5, h * .7, dau=.2) * (e > 0)
    mau = mau * (1 - .6 * seo_n[:, None]) + G3(.80, .585, .505) * .6 * seo_n[:, None]
    # --- ban o ban chan, ban tay
    bn = chan * (.30 * ss(.045, .004, z) + .25 * ss(-.05, -.5, N[:, 2]) + .12) + ban * (.16 + .25 * np.clip(kh, 0, 1)) + .14 * np.exp(-((am[:, 0] - .123) ** 2 + (z - .485) ** 2) / .03 ** 2) * (N[:, 1] < 0) + .10 * cang * ss(.3, .12, z); bn = np.clip(bn * (1 + 2.2 * nhieu(P, 55, 4, 21) + np.clip(kh, 0, 1)), 0, .62); mau = mau * (1 - bn[:, None]) + mau * G3(.55, .49, .43) * bn[:, None]
    # --- toc: chan toc sam, soi ngan; rau lom chom; long may
    go = goc_dau(P); rung = n3 * .0045 + n2 * .004; zt = np.interp(go, *HAIR_Z); tai = ss(.0735, .0755, am[:, 0]) * (P[:, 1] > -.024) * (P[:, 1] < .014) * (z < 1.679); toc = mat_ * ss(-.0035, .0055, z - zt + rung) * (1 - tai); toc = np.maximum(toc, mat_ * (z > 1.70) * (P[:, 1] > .02)); bien_toc = mat_ * ss(-.009, .0, z - zt + rung) * (1 - tai); L_ = Long(D); KT = G3(.085, .062, .050)
    ve_sau = lambda P, N: np.stack([P[:, 0] * 3, np.full(len(P), .35), np.where(P[:, 1] > .0, -.15, .35)], 1); s1 = L_.ve(np.clip(bien_toc, .0, 1) ** 2.5 + 1e-9, ve_sau, .0065, .62, 30000, .10); mau = mau * (1 - .80 * toc[:, None]) + KT * 1.25 * .80 * toc[:, None]; mau = mau * (1 - s1[:, None]) + KT * s1[:, None]
    zr = np.interp(go, *RAU_Z); mep_r = ss(-.0030, .0008, zr - z + rung * .45) * mat_ + np.clip(co, 0, 1) * ss(1.60, 1.57, z) * 0; th_ = np.interp(go, [28, 55], [0, .012]).astype(F4); duoi_cam = ss(-.016, .016, z + .12 * (P[:, 1] + .06) + n1 * .003 - 1.552 - th_) ** 1.2 ; mep_r = np.clip(mat_ + co, 0, 1) * ss(-.0030, .0008, zr - z + rung * .45) * duoi_cam * ss(86, 76, go) * (P[:, 1] < -.010); tr_moi = 1 - mat_moi(P, N, .0006); may_r = np.clip(.72 + .28 * np.exp(-((z - 1.566) / .016) ** 2) * (go < 40) + .25 * ((z > 1.597) & (go < 18)), 0, 1.1); may_r *= 1 - .40 * np.exp(-((am[:, 0] - .0) / .0022) ** 2) * (z > 1.60); may_r *= 1 - .45 * np.exp(-(((am[:, 0] - .020) / .006) ** 2 + ((z - 1.580) / .0045) ** 2)) * (go < 30); may_r *= 1 - .35 * ss(1.600, 1.625, z) * ss(25, 45, go); may_r *= 1 - .45 * ss(1.560, 1.540, z); may_r *= 1 - ss(1.592, 1.566, z) * ss(42, 72, go)
    rau = np.clip(mep_r * tr_moi * may_r * (1 + 1.2 * n2 + .5 * n1), 0, 1); mau *= 1 - rau[:, None] * G3(.255, .205, .165)          # bong rau duoi da
    xuong = lambda P, N: np.stack([P[:, 0] * 1.5, np.full(len(P), .10), np.full(len(P), -1.)], 1); s2 = L_.ve(rau ** 1.3 + 1e-9, xuong, .0018, .46, 11500, .12, .35); mau = mau * (1 - s2[:, None]) + G3(.115, .085, .070) * s2[:, None]
    dm, sm = duong(fr, cong(duong_may[0])); rm = np.interp(sm, [0, .12, .5, .8, 1], duong_may[1]).astype(F4); may_ = np.exp(-(dm / rm) ** 2 * 1.3) * ss(.0, .05, sm + .03) * mat_ * (P[:, 1] < -.06) * (1 + .8 * n2); ra = lambda P, N: np.stack([np.sign(P[:, 0]) * 1., np.full(len(P), .0), np.interp(np.abs(P[:, 0]), [.008, .018, .035, .055], [1.3, .45, .10, -.40])], 1); s3 = L_.ve(may_ ** 1.5 + 1e-9, ra, .0060, .34, 420, .10); mau *= 1 - .10 * may_[:, None]; mau = mau * (1 - s3[:, None]) + KT * 1.15 * s3[:, None]
    # --- nham va do cao li ti
    o1 = nhieu(P, 520, 2, 41); f1, f2, _ = cells(P + .0006 * np.stack([n3, n2, n1], 1), 620, 9); vn = np.clip((f2 - f1) * 2.2, 0, 1).astype(F4); cao += (-.00006 * (1 - vn) + o1 * .00007) * (1 - .35 * mat_ + .5 * ct + .6 * ban) + (r.mean(1) - 1) * .00035 * (1 - mat_ * .5); cao += s2 * .00007 + s1 * .00010 + s3 * .00012 + np.where(toc > .5, n3 * .0001, 0)
    T_ = mf * np.clip(np.exp(-(am[:, 0] / .020) ** 2) * ss(1.63, 1.655, z) + np.exp(-((fr - (0, 1.632)) ** 2).sum(1) / .016 ** 2) + .8 * np.exp(-((fr - (0, 1.566)) ** 2).sum(1) / .014 ** 2) + .7 * ss(1.685, 1.70, z) * (am[:, 0] < .05), 0, 1)
    nh = .665 + n2 * .07 + n1 * .05 - .15 * T_ - .05 * mf + .03 * than + (1 - vn) * .03 + o1 * .05; nh = nh - .10 * np.clip(do_, 0, 1) * mat_; nh = nh * (1 - mo) + (.46 + n3 * .08) * mo; nh += .12 * bn - .09 * seo_n; nh = nh * (1 - .7 * toc) + .62 * .7 * toc; nh += .04 * s2; nh = np.clip(nh, .40, .88)
    return np.clip(mau, .012, .97), nh.astype(F4), cao.astype(F4), toc


def may_duong():
    """duong giua long may (|x|, z) va nua be day, do tu cac tam long may da khop"""
    return [(.0085, 1.6742), (.0200, 1.6772), (.0350, 1.6788), (.0470, 1.6775), (.0580, 1.6722)], [.0022, .0034, .0032, .0022, .0008]


def bong_khuat(D, mau=24):
    """AO chi trong 7 cm, nuong tu ban cao hinh hoc that len UV cua chinh no"""
    S = D["S"]; o = D["hi"]; s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.use_denoising = False; s.render.threads_mode = "FIXED"; s.render.threads = 5; w = s.world or bpy.data.worlds.new("w"); s.world = w; w.light_settings.distance = .07; m = Nut("_ao").xong((.5, .5, .5)); o.data.materials.clear(); o.data.materials.append(m); n = m.node_tree.nodes.new("ShaderNodeTexImage"); q = max(512, S // 2); n.image = _bd._img("_ao", q, True); m.node_tree.nodes.active = n
    for x in s.objects: x.select_set(x == o)
    bpy.context.view_layer.objects.active = o; B = s.render.bake; B.use_selected_to_active = False; B.margin = 4; s.cycles.samples = mau; bpy.ops.object.bake(type="AO", use_clear=True); a = pixels(n.image)[..., 0].copy(); bpy.data.images.remove(n.image); k = S // q; return bo(a, 1).repeat(k, 0).repeat(k, 1).ravel()[D["i"]]


def than_thap(ten, V0, F, U, W):
    """luoi thap da nhac dinh theo cac khoi co lon; da duoi kho thut vao 5 mm"""
    o = mesh(ten, V0, F, None, uv=U.reshape(-1, 2)); h, _ = khac_than(V0, normals(o), W); V1 = V0 + normals(o) * (np.clip(h, -.0040, .0032) - .0050 * duoi_kho(V0))[:, None]; o.data.vertices.foreach_set("co", V1.astype(F4).ravel()); o.data.update(); return o


def khoet_than(o, sau=.022):
    """bo cac mat da nam sau duoi kho hon `sau` met tinh tu mep vai: khong bao gio thay, va nho vay khong tu the nao lam da choc qua vai (kho vai hai mat)"""
    bm = bmesh.new(); bm.from_mesh(o.data); P = np.array([v.co[:] for v in bm.verts]); k = (eo_kho(P) - P[:, 2] > sau) & (P[:, 2] - ong_kho(P) > sau) & (np.abs(P[:, 0]) < .24); L = [f for f in bm.faces if all(k[v.index] for v in f.verts)]; bmesh.ops.delete(bm, geom=L, context="FACES"); bm.to_mesh(o.data); bm.free(); o.data.update(); print("khoet %d mat da duoi kho" % len(L))


def than_da(S):
    D = dung_than(S); nhac_cao(D); ao = bong_khuat(D); print("bong khuat %.0fs" % (time.time() - T0)); mau, nh, cao, toc = son_da(D, may_duong()); print("mau da %.0fs" % (time.time() - T0))
    V0, F, U, W = D["V0"], D["F"], D["U"], D["W"]; o = than_thap("ND_than", V0, F, U, W)
    K = dung_khung(o); j, tl, Bl = quet(K["uv"], S); M = np.zeros((S * S, 3), F4); tri = D["T2"][D["t"]]; g = doc_h(D["H1"] + D["H2"] + cao, D["i"], D["P2"][tri], D["U2"][D["t"]], S); M[D["i"]] = chuan(D["N"] - np.clip(g, -1.6, 1.6)); C = np.zeros(S * S, bool); C[D["i"]] = True; ok = C[j]; n = anh_phap(M[j[ok]], K, tl[ok], Bl[ok]); j = j[ok]
    def ghi(ten, X, idx, data):
        k = X.shape[1]; A_ = np.zeros((S * S, k), F4); A_[idx] = X; c = np.zeros(S * S, bool); c[idx] = True; array_png(ten, lap(A_.reshape(S, S, k), c.reshape(S, S)), data)
    L = np.zeros(S * S, F4); ghi("da_BC", mau, D["i"], False); ghi("da_N", n, j, True); ao = np.clip(ao, 0, 1) ** .9; ghi("da_ORM", np.stack([ao, nh, np.zeros_like(nh)], 1), D["i"], True); bpy.data.objects.remove(D["hi"]); bpy.context.view_layer.update()
    vat = {}; g0 = game_material("da"); g0.name = "MB_da"
    for v in VUNG: m = g0.copy(); m.name = "MB_da_" + v; o.data.materials.append(m)
    bpy.data.materials.remove(g0); o.data.polygons.foreach_set("material_index", vung_mat(V0, F, W)); set_weights(o, TEN, W); print("ND_than: %d tam giac %.0fs" % (tris(o), time.time() - T0)); return o


def vong_kin(F):
    """moi vong canh khep kin cua luoi tu giac (di thang qua dinh bac 4): danh sach mang chi so dinh, va tu dien canh -> cac mat"""
    ef, ve, seen, kq = {}, {}, set(), []
    for i, f in enumerate(F.tolist()):
        for k in range(4): a, b = f[k], f[(k + 1) % 4]; e = (a, b) if a < b else (b, a); ef.setdefault(e, []).append(i); ve.setdefault(a, set()).add(e); ve.setdefault(b, set()).add(e)
    for e in ef:
        if e in seen: continue
        p, c, dung = [e[0], e[1]], e, [e]
        while p and len(p) < 400:
            v = p[-1]; L = [x for x in ve[v] if x != c and not set(ef[x]) & set(ef[c])] if len(ve[v]) == 4 else []
            if len(L) != 1: p = None
            elif L[0] == e: break
            else: c = L[0]; dung.append(c); p.append(c[0] if c[1] == v else c[1])
        if p and len(p) < 400: seen |= set(dung); kq.append((np.array(p[:-1] if p[0] == p[-1] else p), dung))
    return kq, ef


def vung_mat(V, F, W):
    """chi so vung (VUNG) cua tung mat: ranh gioi la cac vong canh khep kin co san cua luoi (co, khuyu, eo, dui tren, goi, mat ca); ranh vai = vong cao nhat cua bap tay noi them 2 vong mat"""
    kq, ef = vong_kin(F); tam = [(L, V[q].mean(0), len(q)) for q, L in kq]; chan = set()
    for sg, x, z in ((0, 0, 1.501), (1, .238, 1.363), (1, .349, 1.203), (0, 0, 1.008), (1, .088, .810), (1, .131, .487), (1, .148, .102)):
        for g in ((1,) if not sg else (1, -1)):
            L, c, n = min(tam, key=lambda t: (t[1][0] - g * x) ** 2 + (t[1][2] - z) ** 2 + (t[2] < 18)); assert abs(c[2] - z) < .006 and abs(c[0] - g * x) < .01, (x, z, c); chan |= set(L)
    ke = [[] for _ in F]
    for e, m in ef.items():
        if e not in chan and len(m) == 2: ke[m[0]].append(m[1]); ke[m[1]].append(m[0])
    mau = np.full(len(F), -1); k = 0
    for i in range(len(F)):
        if mau[i] < 0:
            mau[i] = k; d = [i]
            while d:
                for j in ke[d.pop()]:
                    if mau[j] < 0: mau[j] = k; d.append(j)
            k += 1
    c = V[F].mean(1); r = np.zeros(len(F), int)
    for j in range(k):
        m = mau == j; x, y, z = np.abs(c[m][:, 0]).mean(), c[m][:, 1].mean(), c[m][:, 2].mean(); t = cot(W, "upperarm")[F[m]].mean(); ct = cot(W, "lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb")[F[m]].mean()
        r[m] = 3 if ct > .5 else 2 if t > .5 else 0 if z > 1.50 else 1 if z > 1.02 else 4 if z > .80 else 5 if z > .49 else 6 if z > .09 else 7
    for _ in range(2): v = np.zeros(len(V), bool); v[F[r == 2].ravel()] = True; r[(r == 1) & v[F].any(1)] = 2
    return r


# ================================================================== mat, long mi, long may
def lam_mat():
    """nhan cau (nua truoc, giac mac nho ra), hai mat dung chung mot o UV (doi xung); long mi va long may la the alpha chung atlas tex/may_*"""
    S = 1024; yy, xx = np.mgrid[0:S, 0:S]; u, v = (xx + .5) / S - .5, (yy + .5) / S - .5; th = np.hypot(u, v) / .48 * math.radians(100); a = np.arctan2(v, u); Rm, r_i, r_p = .0157, math.asin(.0060 / .0157), math.asin(.0023 / .0157)          # goc ria long den, dong tu
    im = bpy.data.images.load(os.path.join(G_, "eyes", "materials", "brown_eye.png")); G0 = pixels(im)[..., :3].copy(); bpy.data.images.remove(im); n0 = G0.shape[0]; r0 = th / r_i * 80 / 700; lay = lambda c: G0[np.clip(((1 - c[1] / 700 + r0 * np.sin(a)) * n0).astype(int), 0, n0 - 1), np.clip(((c[0] / 700 + r0 * np.cos(a)) * n0).astype(int), 0, n0 - 1)]; M0 = lay((495, 208))
    Q = np.stack([np.cos(a) * 3, np.sin(a) * 3, th * 2], -1).reshape(-1, 3); soi = fbm(np.stack([np.cos(a) * 14, np.sin(a) * 14, th * 5], -1).reshape(-1, 3), 1., 3, seed=4).reshape(S, S); dom = fbm(Q, 1., 3, seed=6).reshape(S, S); t = np.clip((th - r_p) / (r_i - r_p), 0, 1)
    sac = lambda *c: np.array(c, F4); iris = sac(.285, .190, .125) * (1 - t[..., None]) + sac(.205, .130, .085) * t[..., None]; iris = iris * (1 + soi[..., None] * .9 + dom[..., None] * .35) * (1 + (M0.mean(-1, keepdims=True) - .16) * 1.2); iris += sac(.085, .050, .020) * np.exp(-((t - .18) / .14) ** 2)[..., None] * (.6 + soi[..., None]); iris *= (1 - .78 * ss(.78, 1., t))[..., None] * (1.12 - .55 * ss(-.05, .09, v) + .12 * (v < 0))[..., None]
    trang = sac(.665, .605, .555) * (1 + dom[..., None] * .05); gan_mau = np.clip(M0 - bo(M0, 6), -.2, .1); trang = trang + gan_mau * 1.1; trang *= 1 - sac(.05, .17, .20) * ss(.45, 1.15, th)[..., None]; trang *= 1 - sac(.10, .30, .30) * (ss(-.10, -.26, u) * ss(1.7, .6, th))[..., None]          # goc trong hong
    w = ss(r_i - .030, r_i + .020, th)[..., None]; C = iris * (1 - w) + trang * w; C = C * (1 - .97 * ss(r_p + .018, r_p - .018, th))[..., None]; bong = 1 - .58 * ss(.035, .135, v + .25 * u * u) - .18 * ss(-.085, -.15, v); bong *= 1 - .35 * ss(.17, .27, np.abs(u)); C = C * bong[..., None]
    array_png("mat_BC", C); nrm = np.zeros((S, S, 3), F4) + (.5, .5, 1.); array_png("mat_N", nrm, True); nh = .055 + .07 * w[..., 0] + .03 * np.abs(dom); array_png("mat_ORM", np.stack([bong, nh, nh * 0], -1), True)
    P_, F_, U_ = [], [], []; cung = np.radians([0, 7, 14, 20, 26, 33, 42, 52, 63, 76, 92]); n = 20
    for sg in (1, -1):
        c = A3(sg * .0300, -.0880, 1.6672); k0 = len(P_); nghieng = goc3(x=1.0, z=-sg * 1.2)
        for j, h in enumerate(cung):
            R_ = Rm + .0010 * math.exp(-(h / .40) ** 4)
            for q in ([0.] if j == 0 else np.arange(n) / n * 2 * math.pi): d = nghieng @ A3(sg * math.sin(h) * math.cos(q), -math.cos(h), math.sin(h) * math.sin(q)); P_.append(c + d * R_)
        uv_ = lambda j, q: (.5 + cung[j] / math.radians(100) * .48 * math.cos(q / n * 2 * math.pi), .5 + cung[j] / math.radians(100) * .48 * math.sin(q / n * 2 * math.pi)); I = lambda j, q: k0 + (0 if j == 0 else 1 + (j - 1) * n + q % n)
        for j in range(len(cung) - 1):
            for q in range(n):
                f = [(j, q), (j + 1, q), (j + 1, q + 1), (j, q + 1)] if j else [(0, q), (1, q), (1, q + 1)]; f = f if sg > 0 else f[::-1]; F_.append([I(*x) for x in f]); U_ += [uv_(*x) if x[0] else (.5, .5) for x in f]
    o = mesh("ND_mat", P_, F_, None, uv=U_); N = normals(o); c = verts(o) - A3(0, -.088, 1.6672); c[:, 0] -= np.sign(c[:, 0]) * .03
    if (N * c).sum() < 0: o.data.flip_normals()
    o.data.materials.append(game_material("mat")); rigid(o, "head"); ra = [o]
    # atlas long may (nua trai) + long mi (nua phai), 1024 x 512
    def anh(p): i = bpy.data.images.load(p); i.scale(512, 512); x = pixels(i).copy(); bpy.data.images.remove(i); return x
    m1, m2 = anh(os.path.join(G_, "eyebrows", "eyebrow009", "eyebrow009.png")), anh(os.path.join(G_, "eyelashes", "eyelashes01", "eyelashes01.png")); al = np.concatenate([np.clip(m1[..., 3] * 1.05, 0, 1), np.clip(m2[..., 3] * .95, 0, 1)], 1); sang = np.concatenate([m1[..., :3].mean(-1), m2[..., :3].mean(-1)], 1); hat = np.random.default_rng(2).random((512, 1024)); mau = np.array([.205, .150, .115], F4) * (.75 + 1.3 * np.clip(sang, 0, .6) + .25 * bo(hat.astype(F4), 1))[..., None]; mau[:, 512:] *= .6
    array_png("may_BC", np.concatenate([mau, al[..., None]], -1)); array_png("may_N", np.zeros((512, 1024, 3), F4) + (.5, .5, 1.), True); array_png("may_ORM", np.stack([al * 0 + .9, al * 0 + .62, al * 0], -1), True); vl = game_material("may", alpha=True, two_sided=True)
    for t, x0 in (("may", 0.), ("mi", .5)):
        V0, F = Z_[t + "_V"], Z_[t + "_F"]; U = Z_[t + "_UV"] * (.5, 1.) + (x0, 0.); o = mesh("ND_" + t, V0, F, vl, uv=U); rigid(o, "head"); ra.append(o)
    return ra


# ================================================================== kho vai
def eo_kho(P): return .986 + .07 * P[:, 1]          # mat phang cap vai
def ong_kho(P): return .8170 + .40 * np.abs(P[:, 0])          # mep ong: cao o hong, thap o ben
def duoi_kho(P):
    """1 = nam sau duoi kho vai (da o day thut vao 2 mm de khong bao gio choc ra)"""
    return ss(.003, .026, eo_kho(P) - P[:, 2]) * ss(.003, .026, P[:, 2] - ong_kho(P)) * (np.abs(P[:, 0]) < .24)


class Nguoi:
    """than da nan (vat ND_than): tim diem gan nhat, trong so"""
    def __init__(s, o):
        s.P = verts(o); f = [p.vertices[:] for p in o.data.polygons]; s.T = np.array([t for q in f for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))] if len(f[0]) == 4 else f); s.ten = [g.name for g in o.vertex_groups]; s.W = np.zeros((len(s.P), len(s.ten)))
        for v in o.data.vertices:
            for e in v.groups: s.W[v.index, e.group] = e.weight
        s.B = BVHTree.FromPolygons(s.P.tolist(), s.T.tolist())
    def gan(s, X):
        r = [s.B.find_nearest(Vector(p)) for p in X]; q, n, t = np.array([a[0] for a in r]), np.array([a[1] for a in r]), np.array([a[2] for a in r]); return q, n, t, ((X - q) * n).sum(1)
    def trong_so(s, X):
        q, _, t, _ = s.gan(X); a, b, c = (s.P[s.T[t, k]] for k in range(3)); u, v, w = b - a, c - a, q - a; d00, d01, d11, d20, d21 = (u * u).sum(1), (u * v).sum(1), (v * v).sum(1), (w * u).sum(1), (w * v).sum(1); D = d00 * d11 - d01 * d01 + 1e-20; y = (d11 * d20 - d01 * d21) / D; z = (d00 * d21 - d01 * d20) / D; B = np.clip(np.stack([1 - y - z, y, z], 1), 0, 1); B /= B.sum(1, keepdims=True); return np.einsum("ijk,ij->ik", s.W[s.T[t]], B)


NUT = np.radians(83)          # goc nut buoc (0 = giua bung, + = ben trai)
def goc_hong(P): return np.arctan2(P[:, 0], -(P[:, 1] + .025))


def nep_kho(P, N):
    """do cao nep vai (met): vat quan cheo, nep toa tu nut buoc ben hong trai, nep nhun duoi day, nep cang qua ben"""
    g = goc_hong(P); s_ = g * .145; z = P[:, 2] - eo_kho(P); p = np.stack([s_, z], 1).astype(F4); v = fbm(P, 16, 3, seed=3); sx_, sy_ = np.tanh(P[:, 0] / .025), np.tanh((P[:, 1] + .025) / .025); day_q = ss(.030, .075, np.hypot(P[:, 0], P[:, 1] + .025)); q = P + .006 * np.stack([v, fbm(P, 16, 2, seed=4), v * 0], 1); h = np.zeros(len(P))
    # vat de len: mep tren chay tu nut buoc cheo xuong ben phai
    Q = np.array([(NUT * .145, .000), (.085, -.030), (.030, -.062), (-.030, -.098), (-.075, -.128)]); d, t = duong(p, cong(Q)); tr = np.interp(p[:, 0], cong(Q)[::-1, 0], cong(Q)[::-1, 1]); ben = np.where(p[:, 1] > tr, d, -d) * ((p[:, 0] > -.085) & (p[:, 0] < NUT * .145 + .002)); mep = ss(-.0012, .0012, -ben) ; truoc_ = (P[:, 1] < .0) & (p[:, 0] > -.085) & (p[:, 0] < NUT * .145); h += np.where(truoc_, ss(-.0022, .0022, -ben) * .0012 + .00022 * np.exp(-((ben + .0045) / .0030) ** 2), 0)
    # nep toa tu nut
    for sg, c0, xa in ((1, NUT * .145, .26), (-1, NUT * .145 - 2 * math.pi * .145, .30)):
        dx, dy = (c0 - p[:, 0]), -p[:, 1] + .004; r = np.hypot(dx, dy); a = np.degrees(np.arctan2(dy, np.abs(dx) + 1e-6)); k = ss(.012, .05, r) * ss(xa, .05, r); w = fbm(np.stack([a * .085, r * 5, r * 0 + sg * 3], 1), 1., 2, seed=7 + sg); h += .0032 * k * (np.abs(w) * 2 - .45) * ss(80, 55, a)
    # nhun duoi day
    w = fbm(np.stack([np.cos(g) * 9 + v * .8, np.sin(g) * 9, z * 9], 1), 1., 2, seed=12); h += .0021 * np.exp(-(z / .035) ** 2) * (np.abs(w) * 2 - .45)
    # nep cang ngang qua ben, nep mem chung
    c_ = P[:, 2] - .43 * np.abs(P[:, 0]); w = fbm(np.stack([c_ * 24 + v * .35, np.abs(P[:, 0]) * 4, sy_ * 2 + sx_], 1), 1., 1, seed=15); h += .0030 * ss(.935, .885, c_) * ss(.805, .840, c_) * ss(.008, .060, np.abs(P[:, 0])) * ss(.17, .12, np.abs(P[:, 0])) * (.5 - np.abs(w) * 1.6)          # nep cheo song song mep ong
    w = fbm(np.stack([P[:, 0] * 34 + v, P[:, 2] * 5, sy_ * 3], 1), 1., 2, seed=16); h += .0013 * ss(.075, .02, np.abs(P[:, 0])) * ss(.86, .90, P[:, 2]) * (np.abs(w) * 2 - .45)          # nep doc nhe giua than
    h += .0016 * fbm(q * (1, 1, .6), 22, 3, seed=19) + .0005 * fbm(q, 80, 2, seed=20)
    h *= day_q; ong = P[:, 2] - ong_kho(P); h += .0009 * ss(.0075, .0062, ong) - .0008 * np.exp(-((ong - .0085) / .0011) ** 2)          # gau vien
    return h


def bao_loi(Q):
    """bao loi 2 chieu (nguoc kim dong ho)"""
    Q = sorted(map(tuple, np.round(Q, 6))); r = []
    for D in (Q, Q[::-1]):
        c = []
        for p in D:
            while len(c) > 1 and (c[-1][0] - c[-2][0]) * (p[1] - c[-2][1]) - (c[-1][1] - c[-2][1]) * (p[0] - c[-2][0]) <= 0: c.pop()
            c.append(p)
        r += c[:-1]
    return np.array(r)


def vong_cang(B, tam, mat, ng_, day, n=240):
    """vong vai cang quanh mat cat cua nguoi: mat = (c, k, m): z = c + k|x| + m y; ban tia tu tam ra, lay bao loi, phong `day`; tra ve cac diem theo goc ng_ (0 = -Y, + ve phia +X)"""
    c, k, m = mat; Z = lambda x, y: c + k * abs(x) + m * y; L = []
    for a in np.arange(n) / n * 2 * math.pi:
        d = A3(math.sin(a), -math.cos(a), 0); e = tam + d * .3; o = A3(*tam[:2], Z(*tam[:2])); h = B.ray_cast(Vector(o), Vector(A3(e[0], e[1], Z(e[0], e[1])) - o).normalized(), .3) if tam[0] or abs(d[0]) >= 0 else None
        if h and h[0] is not None: L.append((h[0][0], h[0][1]))
    H = bao_loi(np.array(L)); e = np.roll(H, -1, 0) - H; nn = np.stack([e[:, 1], -e[:, 0]], 1); nn /= np.linalg.norm(nn, axis=1)[:, None]; r = []
    for a in ng_:
        d = np.array([math.sin(a), -math.cos(a)]); t = ((H - tam[:2]) * nn).sum(1) + day; q = nn @ d; r.append(np.min(np.where(q > 1e-6, t / np.maximum(q, 1e-6), 9))); 
    r = np.array(r); x, y = tam[0] + np.sin(ng_) * r, tam[1] - np.cos(ng_) * r; return np.stack([x, y, c + k * np.abs(x) + m * y], 1)


def vai_kho(ng):
    """luoi vai: cac vong cang quanh hong (48 cot), tu day quan tach thanh hai ong ngan; cot 0 = giua bung, 12 = hong trai, 24 = giua lung, 36 = hong phai. Tra ve dinh, mat, UV theo goc mat, so mat vai"""
    n, m_ = 48, 5; than_ = np.array([t.startswith(("pelvis", "spine", "thigh")) for t in ng.ten]); ok = ng.W[:, than_].sum(1) > .9; X = ng.P + ng.N * (.0050 * duoi_kho(ng.P))[:, None]; T = ng.T[ok[ng.T].all(1)]; B = BVHTree.FromPolygons(X.tolist(), T.tolist()); g = np.arange(n) / n * 2 * math.pi; tam = A3(0, -.025, 0); V_, hang = [], []
    cs = np.r_[np.linspace(.986, .853, 9)]; th = lambda P: (V_.extend(P.tolist()), np.arange(len(V_) - len(P), len(V_)))[1]
    for c in cs: u = (.986 - c) / .133; u_ = u * u * (3 - 2 * u); hang.append(th(vong_cang(B, tam, (c, .40 * u_, .07 * (1 - u_)), g, .0038)))
    V_ = [list(p) for p in V_]; f0, b0 = np.array(V_[hang[-1][0]]), np.array(V_[hang[-1][24]]); ys = np.linspace(f0[1], b0[1], m_ + 2)[1:-1]; day = []          # duong day quan o x = 0
    for y in ys: h = B.ray_cast(Vector((0, y, .70)), Vector((0, 0, 1)), .3); day.append([0, y, min((h[0][2] if h[0] is not None else .853) - .0042, .851)])
    d_ = th(np.array(day)); F, loai = [], []          # loai: (kieu, hang, cot) cho UV
    for i in range(len(cs) - 1):
        for j in range(n): F.append((hang[i][j], hang[i + 1][j], hang[i + 1][(j + 1) % n], hang[i][(j + 1) % n])); loai.append(("a", i, j))
    for sg, cot_ in ((1, np.arange(0, 25)), (-1, np.arange(24, 49))):
        kin = np.r_[hang[-1][cot_ % n], d_[::-1] if sg > 0 else d_]; Q = np.array([V_[i] for i in kin]); tc = A3(sg * .088, -.030, 0); gg = np.arctan2(Q[:, 0] - tc[0], -(Q[:, 1] - tc[1])); ben = (X[T].mean(1)[:, 0] * sg > 0); Bc = BVHTree.FromPolygons(X.tolist(), T[ben].tolist()); truoc = kin
        for r, c in enumerate((.843, .830, .817)):
            P = vong_cang(Bc, tc, (c, .40, 0.), gg, .0036); P[:, 0] = sg * np.maximum(P[:, 0] * sg, .0012); P[:, 2] = c + .40 * np.abs(P[:, 0]); moi = th(P); k = len(kin)
            for j in range(k): q = (j + 1) % k; F.append((truoc[j], moi[j], moi[q], truoc[q])); loai.append(("a", len(cs) - 1 + r, int(cot_[j]) % n) if j < 24 else ("b", r, (j - 24, sg)))
            truoc = moi
    # lam tron cho chia hai ong (nep day quan) cho khoi gay thanh goc nhon
    P = np.array([list(p) for p in V_]); E = np.unique(np.sort(np.concatenate([np.array(F)[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0); m = (ss(.040, .012, np.abs(P[:, 0])) * ss(.885, .865, P[:, 2]))[:, None]; e_, c_ = np.unique(np.sort(np.concatenate([np.array(F)[:, [k, (k + 1) % 4]] for k in range(4)]), 1), axis=0, return_counts=True); bi = np.unique(e_[c_ == 1])
    for _ in range(6):
        A_ = np.zeros_like(P); d_ = np.zeros(len(P))
        for a, b in ((0, 1), (1, 0)): np.add.at(A_, E[:, a], P[E[:, b]]); np.add.at(d_, E[:, a], 1)
        M = A_ / d_[:, None] - P; M[bi, 2] = 0; P = P + .45 * m * M
    return P, F, loai, n


def lam_kho(S):
    S = min(S, 2048); L_ = luoi_thap(); than = than_thap("_day", *L_); set_weights(than, TEN, L_[3]); bpy.context.view_layer.update(); ng = Nguoi(than); ng.N = normals(than); bpy.data.objects.remove(than); khoet_than(bpy.data.objects["ND_than"]); P, F, loai, n = vai_kho(ng); bm = bmesh.new(); uvl = bm.loops.layers.uv.new("UVMap"); vs = [bm.verts.new(p) for p in P]; rong = .0199          # 1 cot = .0199 UV
    # UV: nua truoc (cot 36..11) va nua sau (cot 12..35) xep chong, hai manh day quan o duoi
    for f, (kieu, i, j) in zip(F, loai):
        mf = bm.faces.new([vs[k] for k in f])
        if kieu == "a": tr = j >= 36 or j < 12; u0 = (j - 36) % n if tr else j - 12; U = [(u0, i), (u0, i + 1), (u0 + 1, i + 1), (u0 + 1, i)]; U = [(.012 + u * .0405, (.985 if tr else .625) - v * .0300) for u, v in U]
        else: q, sg = j; x0 = .02 if sg > 0 else .36; U = [(x0 + u * .048, .262 - v * .030) for u, v in ((q, i), (q, i + 1), (q + 1, i + 1), (q + 1, i))]
        for l, u in zip(mf.loops, U): l[uvl].uv = u
    bm.normal_update(); bm.verts.index_update(); N = np.array([v.normal[:] for v in bm.verts])
    if (N * (P - (0, -.025, .9)))[:48].sum() < 0: [f.normal_flip() for f in bm.faces]; bm.normal_update(); N = np.array([v.normal[:] for v in bm.verts])
    bien = np.array([v.is_boundary for v in bm.verts]); P = P + N * (np.clip(nep_kho(P, N), -.0003, .0026) * (1 - .6 * bien))[:, None]
    for v, p in zip(bm.verts, P): v.co = p
    # gau: be mep vao sat da
    e0 = [e for e in bm.edges if e.is_boundary]
    for e in e0: e.smooth = False
    bia = {e: [l for l in e.link_loops][0] for e in e0}; r = {v: bm.verts.new(v.co) for v in dict.fromkeys(v for e in e0 for v in e.verts)}; X2 = np.array([v.co[:] for v in r]); q, nq, _, d = ng.gan(X2); X2 = q + nq * .0004
    for v, p in zip(r.values(), X2): v.co = p
    for e, l in bia.items():
        a_, b_ = l.vert, l.link_loop_next.vert; ua, ub = l[uvl].uv.copy(), l.link_loop_next[uvl].uv.copy(); tm = l.face.calc_center_median(); k = sum((x[uvl].uv for x in l.face.loops), Vector((0, 0))) / 4; ra_ = ((ua + ub) / 2 - k).normalized() * .0075; nf = bm.faces.new((b_, a_, r[a_], r[b_])); nf.smooth = True
        for x, u in zip(nf.loops, (ub, ua, ua + ra_, ub + ra_)): x[uvl].uv = u
    for f in bm.faces: f.smooth = True
    mv = bpy.data.meshes.new("vai"); bm.to_mesh(mv); bm.free(); vai = bpy.data.objects.new("vai", mv); bpy.context.scene.collection.objects.link(vai); bpy.context.view_layer.update()
    # day buoc xoan: vong eo, nut, hai dau ngan
    Bv = BVHTree.FromPolygons(verts(vai).tolist(), [p.vertices[:] for p in mv.polygons]); n = 46; vong = []
    for a in NUT + np.arange(n + 1) / n * 2 * math.pi: d = A3(math.sin(a), -math.cos(a), 0); o_ = A3(0, -.025, 0) + d * .4; z = float(eo_kho(o_[None])[0]) - .0055; z = .986 + .07 * (-.025 - math.cos(a) * .13) - .0055; h = Bv.ray_cast(Vector((o_[0], o_[1], z)), Vector(-d), .4); vong.append(A3(*h[0]) + d * .0022 + (0, 0, .0006 * math.sin(a * 5)))
    vong = np.array(vong); K_ = vong[0].copy(); ra = don(A3(math.sin(NUT), -math.cos(NUT), 0)); ng_ = A3(0, 0, 1); ti = cheo(ng_, ra); R_ = .0042; day = [(vong, R_, 7, False)]; nut = K_ + ra * .0035
    day.append((np.array([nut + ti * (math.cos(t) * .0085) + ng_ * (math.sin(t) * .0078) + ra * (.0030 * math.sin(2 * t) + .002) for t in np.linspace(0, 2 * math.pi, 13)]), .0040, 6, False)); day.append((np.array([nut + ti * x + ng_ * y + ra * z for x, y, z in ((-.0095, .004, 0.), (-.003, .0025, .0055), (.004, -.002, .0058), (.0095, -.004, .0005))]), .0040, 6, True))
    for sg, dai_ in ((1, .088), (-1, .070)):
        C = np.array([nut + ti * (sg * (.004 + .020 * t - .006 * t * t) ) + ng_ * (-.004 - dai_ * t) + ra * (.004 + .003 * math.sin(t * 5 + sg)) for t in np.linspace(0, 1, 8)]); q, nq, _, dq = ng.gan(C); C = C + nq * np.maximum(.0088 - dq, 0)[:, None]; day.append((C, np.interp(np.linspace(0, 1, 8), [0, .82, .93, 1], [.0036, .0034, .0044, .0030]), 6, True))
    O, x0, hang, L0 = [vai], .004, .010, []
    for C, r, k, nap in day:
        o = tube("day", C, r, k, up=ng_ if abs((C[1] - C[0]) @ ng_) < .9 * np.linalg.norm(C[1] - C[0]) else ti, caps=nap); u = np.empty(len(o.data.loops) * 2, F4); o.data.uv_layers[0].data.foreach_get("uv", u); u = u.reshape(-1, 2); L = np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); tl = .985 / 1.02
        if x0 + L * tl > .996: x0, hang = .004, hang + .042
        mu_ = np.abs(u - .5).sum(1) < 1e-6; L0.append((u.copy(), mu_)); u = np.stack([x0 + np.where(mu_, .002, u[:, 1]) * tl, hang + u[:, 0] * .034], 1); o.data.uv_layers[0].data.foreach_set("uv", u.astype(F4).ravel()); x0 += L * tl + .008; O.append(o)
    n_vai = len(mv.polygons); dd = np.concatenate([np.zeros((len(mv.loops), 3)) - 1] + [np.column_stack([a, np.full(len(a), i)]) for i, (a, _) in enumerate(L0)]); Bv = None; o = join(O, "ND_kho")
    # ------ anh
    K = dung_khung(o); V1 = verts(o); i, t, B = quet(K["uv"].astype(float), S); tv = K["v"][t]; P = np.einsum("ijk,ij->ik", V1[tv], B); N = chuan(np.einsum("ijk,ij->ik", K["N"][K["t"][t]], B)); th = np.einsum("ijk,ij->ik", dd[K["t"][t]], B); cord = dd[K["t"][t]][:, 0, 2] >= 0
    h = np.zeros(len(P)); a = ~cord; h[a] = nep_kho(P[a], N[a]); lo = np.clip(h, -.0004, .0024); pg = th[:, 0] * 2 * math.pi; xo = pg + th[:, 1] / .0165 * 2 * math.pi; so_ = np.abs(np.cos(xo)) ** .7; h[cord] = (.0019 * so_ + .00022 * np.sin(xo * 9 + th[:, 1] * 500))[cord]
    g = goc_hong(P); sx, sy = g * .145, P[:, 2]; px = 2 * math.pi / .0017; det = np.maximum(np.sin(sx * px), 0) * (np.sin(sy * px) > 0) + np.maximum(np.sin(sy * px), 0) * (np.sin(sx * px) <= 0); xo_ = fbm(P * (1, 1, 1), 300, 2, seed=30); det *= ss(.030, .075, np.hypot(P[:, 0], P[:, 1] + .025)); micro = np.where(cord, 0, det * .00006 + xo_ * .00012)
    G = doc_h((h - lo * 0 + micro).astype(F4), i, V1[tv], K["uv"][t], S); nt = anh_phap(N - np.clip(G, -1.5, 1.5), K, t, B)
    Cv = np.zeros(S * S, bool); Cv[i] = True; Cv = Cv.reshape(S, S); L = np.zeros((S * S, 1), F4); L[i, 0] = h; L = lap(L.reshape(S, S, 1), Cv); lom = (bo(L, max(1, S // 200))[..., 0] - L[..., 0]).ravel()[i]; lom2 = (bo(L, max(1, S // 70))[..., 0] - L[..., 0]).ravel()[i]; ao = np.clip(1 - np.clip(lom / .0011, 0, 1) * .38 - np.clip(lom2 / .0022, 0, 1) * .30, .25, 1); ao = np.where(cord, .62 + .38 * so_, ao); ao *= np.where(cord, 1, 1 - .45 * np.exp(-((P[:, 2] - eo_kho(P) + .0120) / .0045) ** 2))
    f1 = fbm(P, 7, 3, seed=40); f2 = fbm(P, 45, 3, seed=41); ba = np.array([.835, .755, .640], F4) * (1 + f1[:, None] * np.array([.05, .065, .10]) + f2[:, None] * np.array([.03, .04, .06]) + np.where(cord, 0, (det - .35) * .05)[:, None]); ba *= 1 - (1 - ao)[:, None] * np.array([.22, .30, .38]); do = np.clip(ss(.05, .45, f1 + .5 * f2) * .30 + .30 * np.exp(-((P[:, 2] - ong_kho(P)) / .010) ** 2) * ~cord + .22 * cord * (1 - so_), 0, .6); ba = ba * (1 - do[:, None] * np.array([.20, .30, .42])); nh = .88 + f2 * .05
    def ghi(ten, X, data): A_ = np.zeros((S * S, X.shape[1]), F4); A_[i] = X; array_png(ten, lap(A_.reshape(S, S, -1), Cv), data)
    ghi("kho_BC", ba, False); ghi("kho_N", nt, True); ghi("kho_ORM", np.stack([ao, nh, nh * 0], 1), True); o.data.materials.clear(); o.data.materials.append(game_material("kho", two_sided=True)); o.data.polygons.foreach_set("material_index", [0] * len(o.data.polygons))
    W = ng.trong_so(verts(o)); E = np.array([e.vertices[:] for e in o.data.edges]); X_ = verts(o); mem = (.25 + .75 * np.exp(-(X_[:, 0] / .05) ** 2))[:, None]
    for _ in range(8): A_ = np.zeros_like(W); d_ = np.zeros(len(W)); [(np.add.at(A_, E[:, a], W[E[:, b]]), np.add.at(d_, E[:, a], 1)) for a, b in ((0, 1), (1, 0))]; W = W * (1 - .5 * mem) + .5 * mem * A_ / np.maximum(d_, 1)[:, None]
    ghi_trong_so(o, list(ng.ten), W); print("ND_kho: %d tam giac (vai %d mat) %.0fs" % (tris(o), n_vai, time.time() - T0)); return o


THE_SAM = lambda: [THE.setdefault(k, v) for k, v in __import__("runpy").run_path(os.path.join(HERE, "..", "samurai", "khung.py"))["THE"].items()]


def nap_cu(bo_):
    p = os.path.join(PARTS, "than.blend")
    if not os.path.exists(p): return []
    with bpy.data.libraries.load(p) as (a, b): b.objects = [n for n in a.objects if n not in bo_ and n.startswith("ND_")]
    for o in b.objects: bpy.context.scene.collection.objects.link(o)
    bpy.context.view_layer.update(); return list(b.objects)


def luu(moi):
    """kiem tra (nhu finish() nhung ND_than duoc phep co 8 vat lieu) va ghi parts/than.blend"""
    p = os.path.join(PARTS, "than.blend"); O = {o.name: o for o in moi}; n = 0; bpy.context.view_layer.update()
    for t, o in O.items():
        g = {x.index: x.name for x in o.vertex_groups}; assert o.data.uv_layers and set(g.values()) <= set(BONE), t; xau = sum(abs(sum(e.weight for e in v.groups) - 1) > .02 or len(v.groups) > 4 for v in o.data.vertices); assert not xau, "%s: %d dinh sai trong so" % (t, xau); ml = [m.name for m in o.data.materials]; assert all(m.startswith("MB_") for m in ml), ml
        while len(o.data.uv_layers) > 1: o.data.uv_layers.remove(o.data.uv_layers[-1])
        for a in list(o.data.color_attributes): o.data.color_attributes.remove(a)
        k = tris(o); n += k; P = verts(o); print("  %-10s %6d tam giac  %s .. %s  %s" % (t, k, P.min(0).round(2), P.max(0).round(2), " ".join(ml)))
    print("XONG than: %d tam giac (toi da 30000)%s, %.0fs" % (n, "" if n <= 30000 else "  <-- VUOT", time.time() - T0)); bpy.data.libraries.write(p, set(O.values()), path_remap="ABSOLUTE", fake_user=True, compress=True)


def do_kho():
    """do trong tung tu the: diem da con lai duoi kho vai (dinh va tam mat) nho ra ngoai mat vai bao nhieu mm; 0 diem = khong choc"""
    T_, K_ = bpy.data.objects["ND_than"], bpy.data.objects["ND_kho"]; rig = bpy.context.scene.objects.get("root") or khung_xuong(); X0 = verts(T_); F = [list(p.vertices) for p in T_.data.polygons]; C0 = np.array([X0[f].mean(0) for f in F]); a, b = duoi_kho(X0) > .15, duoi_kho(C0) > .15; M = []; Y0 = verts(K_); Q0 = np.concatenate([X0[a], C0[b]])          # 564 mat dau cua ND_kho la vai (sau do la gau va day)
    for o in (T_, K_): x = o.modifiers.new("_the", "ARMATURE"); x.object = rig; M.append((o, x))
    for t in ("goc", "khong", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay"):
        dat_the(rig, giai(THE[t])); bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); dg.update(); r = []
        for o in (T_, K_): e = o.evaluated_get(dg); me = e.to_mesh(); v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); r.append(v.reshape(-1, 3).copy()); e.to_mesh_clear()
        X, Y = r; d = []; fk = [list(p.vertices) for p in K_.data.polygons][:564]; cx = np.array([Y0[f].mean(0)[0] for f in fk]); B = {g: BVHTree.FromPolygons(Y.tolist(), [f for f, x in zip(fk, cx) if x * g > 0]) for g in (1, -1)}          # moi ben chi so voi vai ben do (hai ong sat nhau o giua hai dui)
        for q, q0 in zip(np.concatenate([X[a], np.array([X[f].mean(0) for f, k in zip(F, b) if k])]), Q0): h, n, _, l = B[1 if q0[0] >= 0 else -1].find_nearest(Vector(q)); d.append((Vector(q) - h).dot(n) * 1e3 if l < .03 else -30)
        d = np.array(d); print("  kho %-9s %4d diem da do, %3d diem nho ra > 0.3 mm, khe nho nhat %.1f, giua %.1f mm; cho nho: %s" % (t, len(d), (d > .3).sum(), -d.max(), -np.median(d), (Q0[np.argsort(-d)[:4]][np.sort(-d)[:4] < -.3]).round(3).tolist()))
    for o, x in M: o.modifiers.remove(x)


def chup():
    """anh cuoi (luon mac kho) vao anh/nd_*.png"""
    reset(); load_part("than"); THE_SAM(); _bd.THE.update(THE); do_kho(); bon = ((-.45, -1, .08), (.45, 1, .12))
    shoot("nd_truoc", center=(0, 0, .90), width=1.95, dir=(-.18, -1, .05), px=1400, the="goc", compare=False); shoot("nd_sau", center=(0, 0, .90), width=1.95, dir=(.18, 1, .05), px=1400, the="goc", compare=False); shoot("nd_ben", center=(0, 0, .90), width=1.95, dir=(-1, -.05, .03), px=1400, the="goc", compare=False)
    shoot("nd_mat", center=(0, -.02, 1.645), width=.30, dir=(0, -1, .02), px=1400, the="goc", compare=False); shoot("nd_mat_nghieng", center=(0, -.02, 1.645), width=.30, dir=(-.62, -1, .04), px=1400, the="goc", compare=False); shoot("nd_mat_ben", center=(0, -.02, 1.645), width=.30, dir=(1, -.08, .02), px=1400, the="goc", compare=False)
    shoot("nd_nguc", center=(0, 0, 1.25), width=.80, dir=(-.25, -1, .08), px=1400, the="goc", compare=False); shoot("nd_lung", center=(0, 0, 1.25), width=.80, dir=(.25, 1, .08), px=1400, the="goc", compare=False); shoot("nd_kho_truoc", center=(0, 0, .90), width=.45, dir=(.25, -1, .05), px=1200, the="goc", compare=False); shoot("nd_kho_ben", center=(0, 0, .90), width=.45, dir=(1, -.15, .1), px=1200, the="goc", compare=False)
    shoot("nd_tay", center=(.49, -.20, 1.00), width=.30, dir=(.5, -1, .55), px=1200, the="goc", compare=False); shoot("nd_goi", center=(.1, 0, .40), width=.62, dir=(-.15, -1, .05), px=1200, the="goc", compare=False)
    for t, z, w in (("sam_dung", .90, 1.95), ("sam_thu", .80, 1.95), ("sam_ngoi", .62, 1.55), ("gio_cao", 1.05, 2.15), ("chay", .90, 1.95)):
        for k, d in zip(("truoc", "sau"), bon): shoot("nd_%s_%s" % (t, k), center=(0, 0, z), width=w, dir=d, px=1100, the=t, compare=False)


if __name__ == "__main__":
    reset()
    if "xam" in BUOC:
        _bd.ANH = os.path.join(HERE, "..", "..", "..", "tmp", "nd", "anh"); D = dung_than(CO); o = nhac_cao(D); o.data.materials.append(Nut("x").xong((.30, .25, .22), .55))
        o.vertex_groups.new(name="pelvis").add(list(range(len(o.data.vertices))), 1., "REPLACE")
        for n, d, c, w in (("x_t", (-.25, -1, .1), (0, 0, 1.22), .95), ("x_s", (.3, 1, .1), (0, 0, 1.22), .95), ("x_b", (1, -.25, 0), (0, 0, 1.22), .95), ("x_ct", (-.3, -1, 0), (0, 0, .46), .95), ("x_cs", (.3, 1, 0), (0, 0, .46), .95), ("x_cb", (1, -.2, 0), (0, 0, .46), .95), ("x_ty", (.3, -1, .25), (.42, -.08, 1.12), .42), ("x_ty2", (.9, .5, .4), (.42, -.08, 1.12), .42), ("x_m", (0, -1, 0), (0, 0, 1.64), .17), ("x_mb", (-1, 0, 0), (0, -.045, 1.64), .17)):
            if len(BUOC) < 2 or n in BUOC: shoot(n, center=c, width=w, dir=d, px=1000, the="goc", compare=False)
    else:
        # vat lam lai trong lan chay nay; vat khong lam lai thi lay tu parts/than.blend cu
        lam = {"da": ["ND_than"], "mat": ["ND_mat", "ND_mi", "ND_may"], "kho": ["ND_kho"]}; bo_ = [n for b, L in lam.items() if b in BUOC for n in L]; MOI_ = nap_cu(bo_)
        if "da" in BUOC: MOI_ += [than_da(CO)]; "kho" in BUOC or khoet_than(MOI_[-1])
        if "mat" in BUOC: MOI_ += lam_mat()
        if "kho" in BUOC: MOI_ += [lam_kho(CO)]
        luu(MOI_)
        if "do" in BUOC: THE_SAM(); do_kho()
        if "chup" in BUOC: chup()
