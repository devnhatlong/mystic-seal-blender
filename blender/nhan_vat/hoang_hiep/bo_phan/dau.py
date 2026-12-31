"""dau: mu tru + luoi trai (kinh mu) + mat nguoi + khan quan co, co ao luoi sat + mu trum vai cua Hoang Hiep.
python chay.py bo_phan/dau.py              nuong that, luu parts/dau.blend
   --mat / --mu / --co / --trum            chi dung ban CAO cua phan do roi chup (khong nuong, khong luu)
   --nho                                   nuong 512 de thu
He rieng cua mat (mm): x = x, y = ra truoc, z = len, goc o giua hai con nguoi; TG() dua ve the gioi."""
from vat_lieu import *
from vat_lieu import _o, _dai, _mem, _ct, _xuoc, _gx, _phu, _gon
CO = {a[2:] for a in sys.argv if a.startswith("--")}
XEM = CO & {"mat", "mu", "co", "trum"}; NHO = "nho" in CO
f4 = np.float32
reset()

# ================================================================== 1. mat nguoi
TL, MY0, MZ0 = .00092, -.1165, 1.680          # ti le mm -> met, mat phang giac mac, do cao con nguoi
TG = lambda P: np.stack([P[:, 0] * TL, MY0 - P[:, 1] * TL, MZ0 + P[:, 2] * TL], 1)
FV = lambda P: np.stack([P[:, 0] / TL, (MY0 - P[:, 1]) / TL, (P[:, 2] - MZ0) / TL], 1)

# khoi lon: moi hang z la mot lat cat ngang (x, y) tu giua mat ra sau tai (mui, mi mat, moi lam rieng o duoi)
LAT = {
    92: [(0, -18), (20, -22), (38, -36), (50, -56), (58, -82)],
    75: [(0, -3), (20, -6), (40, -19), (55, -40), (64, -60), (68, -82)],
    60: [(0, 4), (20, 2), (40, -10), (55, -31), (64, -54), (69, -82)],
    45: [(0, 8.5), (15, 7.5), (30, 3), (45, -9), (56, -28), (64, -50), (70, -82)],
    32: [(0, 10.5), (15, 9.8), (30, 5), (44, -6), (55, -24), (63, -46), (70, -82)],
    22: [(0, 12), (8, 12.2), (18, 11.4), (30, 8.8), (42, 1.6), (51, -11), (58, -30), (64, -51), (70, -82)],
    14: [(0, 11), (8, 10.4), (18, 8.8), (30, 6.8), (42, .6), (50, -10), (57, -30), (64, -52), (70, -82)],
    6: [(0, 6.5), (8, 2), (16, -5), (24, -7), (32, -7), (42, -9), (50, -16.5), (57, -31), (65, -54), (71, -82)],
    -2: [(0, 5), (8, .5), (16, -7), (24, -8.5), (32, -8), (42, -10), (50, -16.5), (58, -31), (66, -53), (71.5, -82)],
    -10: [(0, 6), (10, 0), (16, -4), (24, -5.5), (32, -5.5), (42, -8), (50, -13.5), (59, -28), (67, -50), (72, -82)],
    -18: [(0, 7), (10, 3), (18, 0), (26, -1.5), (34, -2), (43, -5), (51, -11), (60, -26), (68, -48), (72.5, -82)],
    -28: [(0, 8), (10, 5), (18, 2.2), (26, 0), (34, -2.5), (43, -7.5), (51, -15), (60, -30), (67, -50), (72, -82)],
    -38: [(0, 10), (10, 8), (18, 4.8), (26, .8), (34, -5), (43, -13.5), (50, -23), (58, -37), (65, -55), (70, -82)],
    -48: [(0, 12), (10, 10.3), (18, 6.6), (26, .2), (34, -8), (42, -18), (48, -28), (55, -41), (62, -58), (67, -82)],
    -58: [(0, 13.5), (10, 11.8), (18, 7.2), (26, -.8), (34, -10.5), (41, -21), (47, -32), (53, -44), (60, -60), (65, -82)],
    -66: [(0, 11.5), (10, 9.8), (18, 5.2), (26, -2.8), (33, -11.5), (40, -23), (46, -34), (52, -47), (58, -62), (63, -82)],
    -76: [(0, 9), (10, 7.5), (18, 3.2), (26, -4.8), (33, -14), (39, -25), (45, -37), (51, -50), (57, -65), (61, -82)],
    -86: [(0, 7.5), (10, 6), (18, 1.5), (26, -7), (32, -16.5), (38, -28), (44, -40), (50, -53), (55, -67), (58, -82)],
    -98: [(0, 10), (10, 8.2), (18, 1.8), (25, -8.5), (31, -20), (37, -32), (43, -44), (48, -56), (53, -69), (55, -82)],
    -108: [(0, 6.5), (10, 4), (17, -3.5), (24, -16), (30, -28), (36, -40), (41, -51), (46, -61), (49, -71), (51, -82)],
    -118: [(0, -7), (10, -10), (17, -17), (23, -28), (28, -38), (33, -48), (38, -57), (42, -66), (45, -74), (46, -82)]}
TR = 75.          # truc dung cua dau nam sau giac mac 75 mm


def spline_tn(x, y, xi):
    """Spline bac ba tu nhien, y (n, k)."""
    x, y = np.asarray(x, float), np.asarray(y, float); n = len(x); h = np.diff(x); A = np.eye(n); b = np.zeros_like(y); s = np.diff(y, axis=0) / h.reshape(-1, *[1] * (y.ndim - 1))
    for i in range(1, n - 1): A[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]; b[i] = 6 * (s[i] - s[i - 1])
    M = np.linalg.solve(A, b); i = np.clip(np.searchsorted(x, xi) - 1, 0, n - 2); t = (xi - x[i]); H = h[i]; e = (slice(None),) + (None,) * (y.ndim - 1); t, H = t[e], H[e]
    return (M[i + 1] * t ** 3 + M[i] * (H - t) ** 3) / (6 * H) + (y[i + 1] / H - M[i + 1] * H / 6) * t + (y[i] / H - M[i] * H / 6) * (H - t)


def _bang():
    a = np.radians(np.arange(0, 100.1, .5)); zs = sorted(LAT); R = []
    for z in zs:
        q = np.array([(-LAT[z][1][0], LAT[z][1][1])] + LAT[z], float); t = np.arctan2(q[:, 0], q[:, 1] + TR); R.append(spline_tn(t, np.hypot(q[:, 0], q[:, 1] + TR), np.minimum(a, t[-1])))
    zi = np.arange(-118, 92.1, .5); R = spline_tn(np.array(zs, float), np.array(R), zi); g = np.gradient(R, zi, a); return R.astype(f4), (1 / np.sqrt(1 + g[0] ** 2 + (g[1] / R) ** 2)).astype(f4)
RHO, RG = _bang()


def nen_mat(x, y, z):
    """Khoang cach toi khoi lon cua mat (tu bang lat cat)."""
    r = np.hypot(x, y + TR); a = np.degrees(np.arctan2(np.abs(x), y + TR)).clip(0, 99.9) * 2; b = ((z + 118) * 2).clip(0, len(RHO) - 1.01); i, j = b.astype(int), a.astype(int); u, v = b - i, a - j
    L = lambda T: (T[i, j] * (1 - v) + T[i, j + 1] * v) * (1 - u) + (T[i + 1, j] * (1 - v) + T[i + 1, j + 1] * v) * u
    return (r - L(RHO)) * L(RG)


def el(p, c, r, R=None):
    q = [p[i] - c[i] for i in range(3)]
    if R is not None: q = [R[0][i] * q[0] + R[1][i] * q[1] + R[2][i] * q[2] for i in range(3)]
    a = np.sqrt(sum((q[i] / r[i]) ** 2 for i in range(3))) + 1e-6; b = np.sqrt(sum((q[i] / r[i] ** 2) ** 2 for i in range(3))) + 1e-6; return a * (a - 1) / b


def ong(p, C, r, n=14, ty=(1, 1, 1)):
    """Chuoi cau quet theo spline C (k, 3), ban kinh r (k)."""
    Q = spline(np.c_[np.asarray(C, float), np.asarray(r, float)], n) if len(C) > 2 else np.c_[np.asarray(C, float), np.asarray(r, float)]; d = np.full(p[0].shape, 1e3, f4); p = [p[i] / ty[i] for i in range(3)]; Q[:, :3] /= ty
    for a, b in zip(Q, Q[1:]):
        e = b[:3] - a[:3]; w = [p[i] - a[i] for i in range(3)]; t = ((w[0] * e[0] + w[1] * e[1] + w[2] * e[2]) / (e @ e)).clip(0, 1); d = np.minimum(d, np.sqrt(sum((w[i] - e[i] * t) ** 2 for i in range(3))) - (a[3] + (b[3] - a[3]) * t))
    return d * min(ty)


def hop_(a, b, k): h = np.maximum(k - np.abs(a - b), 0) / k; return np.minimum(a, b) - h * h * k * .25
def tru_(a, b, k): h = np.maximum(k - np.abs(a + b), 0) / k; return np.maximum(a, -b) + h * h * k * .25          # a tru b


def kc2(x, z, C, n=60):
    """Khoang cach co dau (duong = phia trai khi di doc C) trong mat phang (x, z) va tham so 0..1."""
    Q = spline(np.asarray(C, float), n); best = np.full(x.shape, 1e9); s = np.zeros(x.shape); sg = np.ones(x.shape); m = len(Q) - 1
    for i, (a, b) in enumerate(zip(Q, Q[1:])):
        e = b - a; w0, w1 = x - a[0], z - a[1]; t = ((w0 * e[0] + w1 * e[1]) / (e @ e + 1e-9)).clip(0, 1); d = (w0 - e[0] * t) ** 2 + (w1 - e[1] * t) ** 2; k = d < best; best = np.where(k, d, best); s = np.where(k, (i + t) / m, s); sg = np.where(k, np.sign(e[0] * w1 - e[1] * w0), sg)
    return np.sqrt(best) * sg, s


MATC, RM, RMI = np.array([31., -12.6, 0.]), 12.0, 13.7          # tam nhan cau (|x|), ban kinh nhan cau, ban kinh mat ngoai mi
MI_TREN = [(-14.4, -2.2), (-12, -1.4), (-9, -.35), (-4, .85), (1, 1.25), (6, 1.05), (10, .2), (12.8, -.7)]; MI_DUOI = [(-14.4, -2.2), (-12, -2.7), (-8, -3.3), (-2, -3.7), (4, -3.6), (8.5, -2.7), (11, -1.7), (12.8, -.7)]          # (ra phia thai duong, len)
def mi(q, C): C = np.array(C); xi = np.linspace(-14.4, 12.8, 120); return np.interp(q, xi, spline_tn(C[:, 0], C[:, 1], xi))


def lech_mui(x, z): return x + .8 * ss(-8, -36, z)          # mui hoi veo sang phai, khong doi xung tuyet doi
def lech_mieng(x, z): return z + .022 * x + .5


def sdf_mat(x, y, z):
    """Khoi mat hoan chinh (mm), am = trong."""
    p = (np.abs(x), y, z); d = nen_mat(x, y, z); ax = p[0]
    # hoc mat: mi mat om nhan cau, nep mi tren sup xuong, bong duoi
    d = hop_(d, el(p, MATC, (RMI + .3, RMI, RMI - .2)), 5.)
    d = hop_(d, ong(p, [(17, -1.8, 4.0), (23, .6, 6.9), (31, 1.5, 7.5), (39, -1.7, 5.7), (45.5, -7.8, 1.0)], (1.8, 3.6, 4.4, 4.2, 2.5)), 3.2)
    d = hop_(d, ong(p, [(19, -4.6, -6.4), (26, -2.6, -8.8), (34, -2.8, -9.2), (41, -6.6, -7.0)], (1.0, 1.9, 2.0, 1.2)), 5.)
    q = ax - MATC[0]; mo = np.maximum(z - mi(q, MI_TREN), mi(q, MI_DUOI) - z) * .86; mo = np.maximum(mo, np.abs(q + .8) - 13.6); mo = np.maximum(mo, RM - .5 - np.sqrt(q * q + (y - MATC[1]) ** 2 + z * z)); mo = np.maximum(mo, -11 - y); d = tru_(d, mo, 1.1); d = hop_(d, el(p, (17.9, -6.6, -1.7), (2.4, 3.4, 1.5)), .8)          # tuyen le
    # mui
    xm = lech_mui(x, z); a = np.abs(xm); m = (a, y, z); mx_ = (xm, y, z)
    nm_ = ong(mx_, [(0, -3.4, 9), (0, -1.0, 1), (0, 5.4, -14), (0, 13.0, -29)], (9.0, 7.9, 10.8, 11.0), 10, (.62, 1, 1)); nm_ = hop_(nm_, ong(mx_, [(0, -10, 6), (0, -8, -12), (0, -4, -26), (0, 0, -37)], (11, 14.5, 17.5, 17.5), 8, (.94, 1, 1)), 5.)
    nm_ = hop_(nm_, el(mx_, (0, 19.6, -36.0), (8.4, 9.8, 7.8)), 5.); nm_ = hop_(nm_, el(m, (3.4, 21.6, -36.8), (4.8, 6.8, 5.8)), 3.)          # dau mui, hai thuy
    ca = xoay((0, 0, 1), 15).astype(f4); nm_ = hop_(nm_, el(m, (11.7, 11.8, -42.2), (5.4, 11.6, 6.9), ca), 4.2); nm_ = hop_(nm_, ong(mx_, [(0, 9.0, -48.4), (0, 15.5, -47.8), (0, 22.5, -44.4)], (3.6, 2.9, 3.6)), 2.8)          # canh mui, tru mui
    d = hop_(d, nm_, 3.2); d = tru_(d, el(m, (6.9, 16.6, -47.8), (2.5, 5.4, 4.7), xoay((0, 0, 1), 20).astype(f4) @ xoay((1, 0, 0), -12).astype(f4)), 1.5)
    # moi
    zm = lech_mieng(x, z); b = (ax, y, zm); mt = ong(b, [(0, 9.4, -61.8), (4.6, 9.6, -61.0), (12, 7.2, -62.6), (19, 2.8, -64.8), (25.5, -2.6, -67.2)], (4.1, 4.2, 3.7, 2.6, 1.2)); md = ong(b, [(0, 8.2, -71.0), (7, 7.8, -70.6), (14, 4.8, -69.4), (20, 1.2, -68.4), (25, -2.6, -67.6)], (4.7, 4.7, 3.9, 2.4, 1.1))
    mm = hop_(mt, md, 1.0); d = hop_(d, mm, 3.4); mth = -66.2 + .45 * np.cos(ax * .28) - 1.3 * ss(12, 26, ax); kh = np.abs(zm - mth) - .35 * ss(27, 20, ax); d = tru_(d, np.maximum(kh, np.interp(ax, (0, 8, 16, 22, 26), (9.6, 8.8, 5.2, .6, -3.4)) - y), 1.2)
    return d.astype(f4)


def boc(f, lo, hi, vox, xa=4.):
    """Mat dang tri 0 cua ham f(x, y, z) trong hop lo..hi (mm), o vox: quet tho roi chi tinh ky gan mat. -> (dinh, mat 4 canh)"""
    import openvdb as vdb
    k = 6; n = [int(math.ceil((h - l) / vox / k)) * k + 1 for l, h in zip(lo, hi)]; T = [np.arange(0, m, k) for m in n]; G = np.meshgrid(*T, indexing="ij"); C = f(*[(g.ravel() * vox + l).astype(f4) for g, l in zip(G, lo)]).reshape(G[0].shape)
    A = np.repeat(np.repeat(np.repeat(C, k, 0), k, 1), k, 2)[:n[0], :n[1], :n[2]]; gan = np.abs(C) < vox * k * 1.8 + 1.; e = gan.copy()
    for ax in range(3):
        for s in (1, -1): e |= np.roll(gan, s, ax)
    M = np.repeat(np.repeat(np.repeat(e, k, 0), k, 1), k, 2)[:n[0], :n[1], :n[2]]; I = np.nonzero(M); r = np.empty(len(I[0]), f4)
    for s in range(0, len(r), 400000): t = slice(s, s + 400000); r[t] = f(*[(i[t] * vox + l).astype(f4) for i, l in zip(I, lo)])
    A = A.astype(f4); A[I] = r; g = vdb.FloatGrid(9.); g.copyFromArray(np.ascontiguousarray(A.clip(-xa, xa))); V, Q = g.convertToQuads(0.); return V * vox + np.array(lo, float), Q


def cat_dinh(o, bo):
    """Xoa cac dinh co bo[i] = True."""
    bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(bo)[0]], context="VERTS"); bm.to_mesh(o.data); bm.free(); o.data.update(); return o


def huong_ra(o, c):
    """Lat mat neu phap tuyen quay vao trong tam c."""
    P, N = verts(o), normals(o)
    if ((P - c) * N).sum() < 0: o.data.flip_normals(); o.data.update()
    return o


def mat_na(x, lo, hi, mem): return ss(lo - mem, lo, x) * ss(hi + mem, hi, x)
def G(d, w): return np.exp(-(d / w) ** 2)


def nep_nhan(Q):
    """Nep nhan va nep da nho (mm) tren mat, theo toa do rieng."""
    x, y, z = Q.T; a = np.abs(x); t = np.where(x > 0, 1., .85); w = .5 * fbm(Q * .09, 1, 2, seed=4); h = np.zeros(len(Q))
    d, s = kc2(a + w, z, [(20, -38), (24, -43), (28.5, -53), (31.5, -63), (32.5, -72)]); k = ss(0, .42, s) * ss(1., .75, s); h += k * t * (-1.25 * G(d, 1.35) + 1.5 * np.where(d > 0, G(d - 5.5, 5.0), 0) - .25 * G(d, 5))          # nep mui - mep
    d, s = kc2(a + w, z, [(27, -65.5), (30, -71), (31, -78), (29, -86)]); h += mat_na(s, .05, .75, .25) * t * -.75 * G(d, 1.4)
    d, s = kc2(a + w, z, [(18, -6), (22, -11.5), (29, -15.0), (37, -15.5), (45, -12)]); h += mat_na(s, .08, .80, .22) * (-.95 * G(d, 1.9) + .45 * G(d + 3.6, 2.6))          # ranh le, bong duoi mat met moi
    d, s = kc2(a + w, z, [(20, -8.2), (27, -11.4), (35, -12.0), (43, -8.6)]); h += mat_na(s, .10, .75, .25) * -.38 * G(d, .6)
    d, s = kc2(a + w, z, [(20.5, -5.0), (27, -7.0), (35, -7.1), (43, -4.5)]); h += mat_na(s, .05, .9, .15) * -.50 * G(d, .7)
    for C, g in (([(48.5, .5), (54, 2.5), (60, 6)], .55), ([(48.5, -1.5), (55, -2.2), (62, -1.5)], .6), ([(47.5, -3.8), (53, -6.5), (59, -9.5)], .5), ([(48, 3.2), (52, 6.6), (56, 11)], .4)): d, s = kc2(a, z + w, C); h += -g * ss(1, .15, s) * ss(0, .08, s) * G(d, .65) * t          # vet chan chim
    d, s = kc2(a + w * .6, z, [(5.4, 6), (6.6, 11), (7.8, 16), (8.2, 21)]); h += mat_na(s, .25, .7, .3) * -.75 * G(d, 1.5) * np.where(x > 0, 1, .7); h += .9 * G(a - 12, 6) * G(z - 13, 6)          # nhan giua long may
    h += -.6 * G(z - 5.2 + .02 * x * x, .9) * ss(11, 5, a)
    for z0, g in ((31, .26), (39, .34), (48, .3)): h += -g * G(z - z0 - 2.4 * np.cos(a * .06) + 5 * w + .05 * x, 1.0) * ss(46, 22, a) * (.55 + 1.6 * fbm(np.stack([x * .05, 0 * x + z0, 0 * x], 1), 1, 2, seed=6)).clip(.1, 1)
    h += (-.95 * G(x + .4, 2.1) + .45 * G(a - 4.6, 1.5)) * mat_na(z, -56, -50, 3)          # nhan trung
    h += -.8 * G(np.hypot((a - 27.5) / 1.3, (lech_mieng(x, z) + 66.8) / 2.), 1.6) + .45 * G(np.hypot(a - 31, z + 68), 3.2)          # lun dong tien o mep
    h += -.7 * G(np.hypot(a / 7, (z + 84) / 2.6), 1.) - .35 * G(x, 1.3) * mat_na(z, -103, -93, 5)          # ranh duoi moi, che cam
    b = np.minimum(np.abs(lech_mieng(x, z) + 66.3), 12.); h += .16 * np.sin(x * 2.9 + 2.2 * np.sin(x * .7)) * ss(9, 3, b) * ss(24, 14, a)          # van doc tren moi
    h += .55 * fbm(Q * .035, 1, 3, seed=11) + .16 * fbm(Q * .16, 1, 3, seed=12); return h


MAY = [(8.5, 8.8), (15, 10.7), (25, 12.5), (34, 12.6), (43, 10.2), (51, 5.6)]          # duong long may (|x|, z)
RAU_MAU, TOC_MAU = (srgb("#1A1513"), srgb("#40332B")), (srgb("#1C1613"), srgb("#40332A"))
def bong_mat(Q):
    """0..1: bong do ve san cua vanh mu (tran, long may, hoc mat); song mui va mi duoi van bat sang nhu tranh."""
    x, y, z = Q.T; a = np.abs(x); w = 3. * fbm(Q * .05, 1, 3, seed=61); tran = ss(1., 15., z + w); hoc = .78 * G(np.hypot((a - 29) / 19, (z - 3.5 + .5 * w) / 8.5), 1.) + .55 * G(np.hypot((a - 17) / 6, (z - 2) / 8), 1.)
    return (np.maximum(tran, hoc.clip(0, .9)) * (1 - .75 * G(a, 6.5) * ss(13, 4, z))).clip(0, 1) * ss(-70, -45, y)


def ve_da(Q, N):
    """Mau da (tuyen tinh) va do nham theo tung vung cua mat nguoi dan ong gio suong."""
    x, y, z = Q.T; a = np.abs(x); n1, n2, n3 = fbm(Q * .045, 1, 4, seed=21), fbm(Q * .12, 1, 4, seed=22), fbm(Q * .5, 1, 3, seed=23); M = lambda h: np.array(srgb(h))
    c = _tr(M("#8C7264"), M("#A68C7E"), (.5 + 1.1 * n1 + .5 * n2).clip(0, 1)); T = lambda c, h, t: _tr(c, M(h), np.clip(t, 0, 1))
    c = T(c, "#8A5A4D", (.42 * G(np.hypot(a / 13, (z + 37) / 11), 1.) * ss(4, 12, y) + .34 * G(np.hypot((a - 42) / 15, (z + 21) / 11), 1.) * (.7 + n2)))          # do o mui, go ma
    c = T(c, "#5C4742", .62 * G(np.hypot((a - 30) / 17, (z + 6) / 8.5), 1.) + .45 * G(np.hypot((a - 19) / 6, (z - 2) / 9), 1.)); c = T(c, "#6C564C", .5 * ss(-20, -46, y))          # quang mat trung, hai ben toi
    c = T(c, "#AE9688", .35 * G(a, 6) * mat_na(z, -30, 6, 6) + .25 * mat_na(z, 24, 60, 8) * ss(40, 20, a) + .18 * G(np.hypot((a - 46) / 9, (z + 17) / 6), 1.))
    zm = lech_mieng(x, z); tr = spline_tn(np.array([0, 4.8, 12, 19, 26.]), np.array([-59.4, -58.4, -60.6, -63.4, -66.6]), a.clip(0, 26)); du = spline_tn(np.array([0, 7, 14, 20, 26.]), np.array([-76.2, -75.6, -73.4, -70.4, -66.8]), a.clip(0, 26)); mo = np.minimum(tr - zm, zm - du) + .5 * n3; mo = ss(-.7, .9, mo) * ss(26.5, 24.5, a)
    c = T(c, "#74564C", mo * .75); c = T(c, "#4C302A", mo * ss(-63, -66, zm) * ss(-68, -66.5, zm) * .6); c = T(c, "#1E0F0C", G(zm + 66.2, .75) * ss(27, 23, a) * .92)          # moi, khe mieng
    q = a - 31; u, l = mi(q, MI_TREN), mi(q, MI_DUOI); vm = np.minimum(np.abs(z - u), np.abs(z - l)) + 9 * (np.abs(q + .8) > 14); R2 = np.sqrt(q ** 2 + (y + 12.6) ** 2 + z ** 2)
    trong = ss(13.5, 12.8, R2) * (np.abs(q + .8) < 14.2) * (y > -13); c = T(c, "#8A4A40", trong * .85); c = T(c, "#24140F", G(z - u - .2, .85) * (np.abs(q + .8) < 13.8) * (y > -14) * .85); c = T(c, "#4C2E26", G(z - l, .7) * (np.abs(q + .8) < 13.6) * (y > -14) * .5)          # bo mi hong uot, chan mi toi
    c = T(c, "#1A0B08", ss(.6, 0, sdf_lomui(Q)) * .96)          # trong lo mui
    r = rau(Q); r = r * (.62 + .9 * n2 + .5 * n3).clip(.2, 1.1); cham = ss(.18, .55, perlin(Q * 1.15, 24) + .35 * perlin(Q * 2.1, 25)); c = T(c, "#4A413C", r * .42); c = T(c, "#231D1A", r * cham * .55)          # chan rau lam xam + cham goc rau
    d, s = kc2(a, z + .7 * (x > 0), MAY); w = np.interp(s, (0, .12, .45, .75, 1), (2.6, 3.4, 3.0, 2.1, .7)); c = T(c, "#2A1F19", ss(1.15, .6, np.abs(d) / w) * (y > -30) * ss(0, .08, s) * ss(1., .90, s) * .45); c = c * (1 - bong_mat(Q)[:, None] * np.array([.73, .765, .775]))          # hoc mat, tran nam trong bong vanh mu
    b = ss(.10, .42, fbm(Q * .05, 1, 5, seed=31) - .06) ; c = T(c, "#453529", b * .30 * (1 - .5 * r)); nh = .62 + .10 * n1 + .06 * n3 - .09 * G(a, 9) * ss(0, 10, y) + .08 * r + .12 * b + .10 * bong_mat(Q); nh = nh + (.46 - nh) * mo * .7; nh = np.maximum(nh, .88 * G(zm + 66.2, 2.0) * ss(28, 24, a)); nh = nh + (.22 - nh) * trong
    return c.clip(0, 1), nh.clip(.15, .95)


_tr = lambda A, B, t: A + (np.asarray(B) - A) * np.asarray(t)[..., None]
def sdf_lomui(Q): x, y, z = Q.T; m = (np.abs(lech_mui(x, z)), y, z); return el(m, (6.9, 16.6, -47.8), (2.5, 5.4, 4.7), xoay((0, 0, 1), 20) @ xoay((1, 0, 0), -12))


def rau(Q):
    """Mat na rau quai non: ria tren mep, cam, quai ham; chua khoang trong duoi moi va go ma."""
    x, y, z = Q.T; a = np.abs(x); zm = lech_mieng(x, z); w = 3 * fbm(Q * .10, 1, 3, seed=41)
    ria = ss(-46.5, -51, z + w * .5) * ss(-66, -62, zm) * ss(33, 24, a) * ss(-50.5, -53.5, z + .2 * a - .5 * w); cam = ss(-78, -84, z + w - 2.5 * np.cos(a * .2)) * ss(40, 30, a); duoi = G(np.hypot(a / 5, (z + 81) / 5), 1.) * .9
    mep = ss(-60, -70, z + w) * mat_na(a, 25.5, 34, 4); ma = ss(0, 9, (-33 - .62 * (52 - a)) - z + w) * ss(24, 36, a); return np.maximum.reduce([ria, cam, duoi, mep * .9, ma * .9]).clip(0, 1)


def soi_long(ten, G0, T0, N0, L, r, cong, mau, seed=0, k=4):
    """Long / rau that: moi soi la ong 3 canh nhon dau. G0 goc, T0 huong moc, N0 phap tuyen da (mm); cong: do cup ve huong moc."""
    n = len(G0); R = np.random.default_rng(seed); t = np.linspace(0, 1, k + 1); d = nm(T0 + N0 * .55); C = G0[:, None] + (d[:, None] * t[None, :, None] + (nm(T0) - d)[:, None] * (t ** 2)[None, :, None] * cong[:, None, None]) * L[:, None, None]; s = nm(np.cross(T0, N0)); b = np.cross(nm(T0), s); w = r[:, None] * np.array([1., .95, .8, .55, .12])[None, :k + 1]; a = np.arange(3) * 2.0944 + .5
    X = C[:, :, None] + (s[:, None, None] * np.cos(a)[None, None, :, None] + b[:, None, None] * np.sin(a)[None, None, :, None]) * w[..., None, None]; V = X.reshape(-1, 3); j = np.arange(3); F = np.concatenate([np.stack([i * 3 + j, i * 3 + (j + 1) % 3, i * 3 + 3 + (j + 1) % 3, i * 3 + 3 + j], 1) for i in range(k)]); F = (F[None] + np.arange(n)[:, None, None] * 3 * (k + 1)).reshape(-1, 4)
    o = luoi(ten, TG(V), F[:, ::-1]); c = _tr(np.array(mau[0]), np.array(mau[1]), R.uniform(0, 1, n) ** 1.6); paint(o, "mau_da", np.repeat(c, 3 * (k + 1), 0)); paint(o, "nham_", np.full(len(V), .58)); q = nm(np.repeat(nm(N0), 3 * (k + 1), 0) * 1. + nm((X - C[:, :, None]).reshape(-1, 3)) * .28) * (1, -1, 1); o.data.attributes.new("phap_", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", q.astype(f4).ravel()); return o


def vl_mat():
    """Da nguoi doc mau ve san tren dinh ('mau_da') + lo chan long, van da."""
    n = Nut("DaMat"); c, q = n.attr_color("mau_da"), n.add("ShaderNodeSeparateColor"); n.put(q.inputs[0], n.attr_color("mon")); vua, nho = n.noise(120, 5, .66, .3), n.noise(700, 3, .6); lo = n.ramp(n.voro(1500), (.12, 0), (.42, 1)); van = n.ramp(n.voro(900, "DISTANCE_TO_EDGE"), (0, 0), (.10, 1))
    m = n.mix(c, n.mix(c, (.80, .77, .76), 1., "MULTIPLY"), n.ramp(vua, (.38, 1), (.62, 0))); m = n.mix(m, n.mix(c, (.66, .60, .57), 1., "MULTIPLY"), n.math("MULTIPLY", n.math("SUBTRACT", 1., lo), .30)); m = n.mix(m, n.mix(c, (.44, .36, .33), 1., "MULTIPLY"), n.math("MULTIPLY", q.outputs[1], .75)); m = n.mix(m, n.mix(c, (1.14, 1.12, 1.10), 1., "MULTIPLY"), n.math("MULTIPLY", q.outputs[0], .4))
    r = n.math("ADD", n.attr("nham_"), n.math("MULTIPLY", n.math("SUBTRACT", nho, .5), .20)); h = n.math("ADD", n.math("MULTIPLY", lo, .5), n.math("ADD", n.math("MULTIPLY", van, .25), n.math("MULTIPLY", nho, .35))); return n.xong(m, r, 0., h, .28, .0005)


def vl_mau(ten="MauSan"): n = Nut(ten); return n.xong(n.attr_color("mau_da"), n.attr("nham_"), 0.)


def nhan_cau(s, thap=False):
    """Nhan cau: vom cuc tai con nguoi, giac mac hoi loi, mong mat nau toi co soi, long trang duc co gan."""
    m, n = (7, 14) if thap else (110, 180); g = np.radians(np.r_[0, 14, 29.5, 44, 60, 76, 92][:m] if thap else np.linspace(0, 100, m)); a = np.linspace(0, 2 * np.pi, n, False); g, a = np.meshgrid(g, a, indexing="ij"); rr = RM * np.sin(g); loi = .75 * (1 - (rr / 6.1) ** 2).clip(0) * (g < 1); R = RM - .05 + loi
    P = np.stack([R * np.sin(g) * np.cos(a), R * np.cos(g), R * np.sin(g) * np.sin(a)], -1); nh = xoay((0, 0, 1), -s * 1.2) @ xoay((1, 0, 0), -3.5); X = P @ nh.T + MATC * (s, 1, 1); i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij"); i, j = i.ravel(), j.ravel(); q = (j + 1) % n; F = np.stack([i * n + j, i * n + q, (i + 1) * n + q, (i + 1) * n + j], 1)
    U = np.stack([P[..., 0], P[..., 2]], -1).reshape(-1, 2) / 26 + .5; o = luoi("mat_cau", TG(X.reshape(-1, 3)), F, uv=U[F.ravel()]); huong_ra(o, TG((MATC * (s, 1, 1))[None])[0])
    if thap: bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6); bm.to_mesh(o.data); bm.free(); return o
    r = rr.ravel(); t = a.ravel(); S = lambda k, f, sd: perlin(np.stack([np.cos(t) * k, np.sin(t) * k, r * f + sd], -1), 5); M = lambda h: np.array(srgb(h)); soi = .5 + .9 * S(9, .25, 1) + .6 * S(22, .3, 7); c = _tr(M("#7F7469"), M("#958B80"), (.5 + 1.2 * S(1.2, .3, 3)).clip(0, 1)); gan = ss(.09, .0, np.abs(S(3.2, .10, 11) + .25 * S(9, .5, 5))) * ss(6.6, 11, r); c = _tr(c, M("#7E3F36"), gan * .55); c = _tr(c, M("#6E5348"), ss(8.4, 12, r) * .6)
    ir = _tr(M("#1C120D"), M("#38251A"), soi.clip(0, 1)); ir = _tr(ir, M("#46301F"), G(r - 3.2, .8) * .5 * soi.clip(0, 1)); ir = _tr(ir, M("#0E0806"), ss(4.7, 5.8, r) * .9); c = _tr(c, ir, ss(6.05, 5.6, r + .12 * S(6, 1, 2))); c = _tr(c, M("#040303"), ss(2.25, 1.95, r)); c = _tr(c, M("#3A2A24"), G(r - 6.0, .35) * .5); zz = X[..., 2].ravel(); c = _tr(c, .30 * c, ss(-2.6, 1.6, zz)) * np.array([.62, .58, .56])          # bong mi tren do len nhan cau, mat nam trong bong vanh mu
    paint(o, "mau_da", c); paint(o, "nham_", .20 + .16 * ss(6, 8, r)); return o


def dung_mat(vox=.55):
    """-> (cac vat cao, vat cao cua da de tao ban thap)"""
    lo, hi = (-78, -64, -116), (78, 40, 66); V, Q = boc(lambda x, y, z: np.maximum(np.maximum(sdf_mat(x, y, z), -113 - z), np.maximum(z - 63, -60 - y)), lo, hi, vox); da_ = luoi("DaMat_high", TG(V), Q); huong_ra(da_, np.array([0, MY0 + .07, MZ0 - .02])); q = FV(verts(da_)); cat_dinh(da_, (q[:, 2] < -112.4) | (q[:, 2] > 62.4) | (q[:, 1] < -59.4))
    for _ in range(4): deform(da_, lambda P, N: P + _tb(da_, P))
    deform(da_, lambda P, N: P + N * (nep_nhan(FV(P)) * TL)[:, None]); return da_


def _tb(o, P):
    """Lam mem nhe (Taubin 1 buoc) bo bac thang cua o luoi."""
    E = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", E); a, b = E[::2], E[1::2]; g = np.maximum(np.bincount(a, minlength=len(P)) + np.bincount(b, minlength=len(P)), 1)[:, None].astype(float); L = lambda X: np.stack([np.bincount(a, X[b, i], len(X)) + np.bincount(b, X[a, i], len(X)) for i in range(3)], 1) / g - X
    X = P + .5 * L(P); X = X - .52 * L(X); return X - P


def rai_soi(Q, N, w, n, seed):
    """Chon n goc long tren cac dinh theo trong so w, xe dich nhe."""
    R = np.random.default_rng(seed); i = R.choice(len(Q), n, p=w / w.sum()); return Q[i] + R.normal(size=(n, 3)) * .22 * (1 - N[i] ** 2) - N[i] * .25, N[i], R


def long_mat(o):
    """Long may, ria mep, rau lun phun (chan mi chi ve toi trong ve_da)."""
    P, N = verts(o), normals(o); Q = FV(P); N = N * (1, -1, 1); x, y, z = Q.T; a = np.abs(x); H = []
    d, s = kc2(a, z + .7 * (x > 0), MAY); be = np.interp(s, (0, .12, .45, .75, 1), (2.2, 2.9, 2.6, 1.8, .6)); w = ss(1.3, .35, np.abs(d) / be) * (y > -30) * (.35 + .65 * ss(-.35, .25, fbm(Q * .3, 1, 2, seed=8))) * ss(0, .06, s) * ss(1., .93, s)
    g, m, R = rai_soi(Q, N, w, 1150, 1); sg = np.sign(g[:, 0]); d, s = kc2(np.abs(g[:, 0]), g[:, 2] + .7 * (sg > 0), MAY); f = np.radians(np.interp(s, (0, .15, .5, 1), (68, 38, 10, -22)) - 9 * d + R.normal(size=len(g)) * 11); T = np.stack([np.cos(f) * sg, 0 * f, np.sin(f)], 1); T = nm(T - m * (T * m).sum(1)[:, None]); H.append(soi_long("may", g, T, m, R.uniform(4.2, 7.6, len(g)) * np.interp(s, (0, .1, .8, 1), (.7, 1, 1, .7)), R.uniform(.085, .14, len(g)), R.uniform(.7, 1.1, len(g)), TOC_MAU, 2))
    r = rau(Q); zm = lech_mieng(x, z); ria = r * (z > -66) * (a < 31) * (z < -47) * ss(-66.5, -61, zm) * (y > -9)
    g, m, R = rai_soi(Q, N, ria ** 1.3 + 1e-9, 2300, 3); sg = np.sign(g[:, 0]); f = np.radians(-90 + np.interp(np.abs(g[:, 0]), (0, 6, 16, 30), (6, 24, 42, 36)) + R.normal(size=len(g)) * 13); T = np.stack([np.cos(f) * sg, 0 * f, np.sin(f)], 1); T = nm(T - m * (T * m).sum(1)[:, None]); H.append(soi_long("ria", g, T, m, R.uniform(2.6, 5.6, len(g)) * (.35 + .65 * ss(-66, -59, lech_mieng(g[:, 0], g[:, 2]))), R.uniform(.09, .15, len(g)), R.uniform(.7, 1.2, len(g)), RAU_MAU, 4))
    lp = np.maximum(r * (1 - (ria > .2)), 0); g, m, R = rai_soi(Q, N, lp ** 1.2 + 1e-9, 5200, 5); T = np.stack([.35 * np.sign(g[:, 0]), 0 * g[:, 0], -np.ones(len(g))], 1) + R.normal(size=(len(g), 3)) * .28; T = nm(T - m * (T * m).sum(1)[:, None]); H.append(soi_long("rau", g, T, m, R.uniform(1.0, 2.7, len(g)), R.uniform(.075, .12, len(g)), R.uniform(.2, .8, len(g)), RAU_MAU, 6))
    o = join(H, "Long_high"); v = np.empty(len(o.data.vertices) * 3, f4); o.data.attributes["phap_"].data.foreach_get("vector", v); o.data.normals_split_custom_set_from_vertices(v.reshape(-1, 3).tolist()); return o          # soi long mang phap tuyen gan nhu cua da: khong thanh nhieu hat trong anh _N


def xem_mat(vat, ten):
    """Bon anh can canh mat."""
    for t, c, w, d in (("e", (0, -.13, 1.632), .075, (0, -1, 0)), ("f", (0, -.13, 1.640), .075, (-.3, -1, -.75)), ("a", (0, -.12, 1.655), .20, (0, -1, 0)), ("b", (0, -.115, 1.655), .20, (-.75, -1, .05)), ("c", (0, -.10, 1.655), .20, (-1, 0, 0)), ("d", (.01, -.12, 1.66), .13, (.35, -1, -.12))): shoot("_dau_%s_%s" % (ten, t), center=c, width=w, dir=d, the="goc", px=700, only=vat)


def cao_mat(vox=.55):
    da_ = dung_mat(vox); P, N = verts(da_), normals(da_); c, nh = ve_da(FV(P), N); paint(da_, "mau_da", c); paint(da_, "nham_", nh); mon(da_, 2.2, 8., .7, 1.); da_.data.materials.append(vl_mat()); L = long_mat(da_); v2 = vl_mau(); L.data.materials.append(v2); E = [nhan_cau(s) for s in (1, -1)]
    for e in E: e.data.materials.append(v2)
    return da_, L, E




# ================================================================== 2. mu tru (met, the goc)
def bang(D, mem=3., tu=0., den_=180., buoc=.25):
    """Bang noi suy doi xung quanh 0, da lam mem (do rong mem): bang([(goc, tri), ...]) -> ham(|x|)."""
    D = np.array(D, float); xi = np.arange(-den_ - 12 * mem, den_ + 12 * mem, buoc); y = np.interp(np.abs(xi), D[:, 0], D[:, 1]); k = int(3 * mem / buoc); g = np.exp(-(np.arange(-k, k + 1) * buoc / mem) ** 2); y = np.convolve(np.pad(y, k, mode="edge"), g / g.sum(), "valid"); return lambda x: np.interp(np.abs(x), xi, y)


YC, RX, RYT, RYS, Z0, HC, NHON = -.028, .0985, .106, .110, 1.715, .118, .029          # tam va ban kinh vom so; NHON: do nhon len giua dinh
def vom_mu(a, s, no=0.):
    """Diem tren vom so: a goc quanh (do, 0 = truoc, 90 = ben trai +X), s 0 dinh .. 1 ngang thai duong .. > 1 vach dung xuong gay. no: no ra ngoai (met)."""
    a = np.radians(a); g = np.minimum(s, 1.) * np.pi / 2; ro, ze = np.sin(g), np.cos(g); ro = ro ** .94; x = (RX + no) * ro * np.sin(a); c = np.cos(a); ry = np.where(c > 0, RYT, RYS) + no; y = YC - ry * ro * c; xx = np.sqrt(x * x + .0035 ** 2) - .0035
    z = Z0 + (HC + no) * ze + NHON * (1 - xx / RX).clip(0) ** 1.35 * ss(0, .62, ze) - np.maximum(s - 1, 0) * np.pi / 2 * HC; return np.stack([x, y, z], -1)


def song_mu(P, N=None):
    """Song noi giua mu tu tran ra gay: go tron hep, hai ranh hai ben (met)."""
    x = np.abs(P[:, 0]); k = ss(1.655, 1.70, P[:, 2]); return (.0032 * np.exp(-(x / .0052) ** 4) - .0009 * np.exp(-((x - .0098) / .0022) ** 2)) * k


SM = bang([(0, .80), (40, .86), (75, 1.08), (100, 1.16), (130, 1.30), (180, 1.34)], 8)          # mep duoi vom so theo goc
def luoi_vom(m, n, tham=None):
    a = np.linspace(0, 1, n, False) if tham is None else tham; a = a * 360; t = np.linspace(.0, 1, m)[:, None]; t = t if tham is None else t; return vom_mu(a[None], .0006 + (SM(np.where(a > 180, 360 - a, a))[None] - .0006) * t)


def day_a(n, k=.55):
    """n goc quanh mu 0..1, day hon o truoc va sau (cho song giua)."""
    t = np.linspace(0, 1, n, False); return t - k * np.sin(4 * np.pi * t) / (4 * np.pi)


# tam gay, tam tran, giap cam: luoi X (hang = tren xuong duoi, cot = goc a)
def han_dinh(o, n):
    """Han vong dinh dau tien (cuc cua luoi vom) thanh mot dinh nam dung tren song."""
    P = verts(o); r1 = P[n:2 * n]; P[:n] = [0, r1[:, 1].mean(), r1[r1[:, 2].argmax(), 2] + .0002]; o.data.vertices.foreach_set("co", P.astype(f4).ravel()); o.data.update(); bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); bmesh.ops.remove_doubles(bm, verts=bm.verts[:n], dist=1e-6); bm.to_mesh(o.data); bm.free(); o.data.update(); return o


def luoi_gay(m, n, v=None, u=None):
    a = np.linspace(97, 263, n) if u is None else 97 + 166 * u; v = np.linspace(0, 1, m) if v is None else v; b = np.abs(a - 180); zt = np.interp(b, (0, 83), (1.678, 1.690)); zd = 1.606 + .010 * (b / 83) ** 2; e = -.0030 + .0045 * v + .0165 * v ** 2.4 * 1.; e = e[:, None] * np.interp(b, (0, 50, 83), (1., .85, .45))[None] - .001 * ss(35, 80, b)[None]
    r = np.radians(a); X = (RX + e) * np.sin(r); Y = YC - (RYS + e) * np.cos(r); return np.stack([X, Y, zt + (zd - zt) * v[:, None]], -1)


ZT_T, ZT_D = bang([(0, 1.780), (40, 1.768), (90, 1.728)], 8), bang([(0, 1.6965), (30, 1.6975), (60, 1.699), (92, 1.696)], 6)
def luoi_tran(m, n, v=None, u=None):
    a = np.linspace(-90, 90, n) if u is None else -90 + 180 * u; v = np.linspace(0, 1, m) if v is None else v; zt, zd = ZT_T(a), ZT_D(a); z = zt + (zd - zt) * v[:, None]; r = np.radians(a); w = np.cos(r).clip(0) ** 1.2; k = v[:, None]
    ry = .1115 + .013 * k + .0062 * ss(.70, 1., k) ** 1.5 - .010 * (1 - k) ** 2 * w; rx = RX - .0008 + .0022 * k; gn = .0035 * np.exp(-(np.degrees(np.abs(r)) / 10.) ** 2) * ss(.05, .5, k); return np.stack([rx * np.sin(r), YC - (ry * np.cos(r) + gn), z], -1)


ZC_T = bang([(0, 1.6095), (14, 1.6100), (27, 1.6120), (39, 1.6160), (48, 1.6218), (55, 1.6310), (61, 1.6430), (66, 1.6565), (70.5, 1.6720), (75, 1.6890), (79.5, 1.7050), (85, 1.7110), (115, 1.7140)], 3.2); ZC_D = bang([(0, 1.5625), (25, 1.5640), (50, 1.5740), (75, 1.5890), (112, 1.6040)], 6)
_zc = np.array([1.555, 1.563, 1.572, 1.585, 1.600, 1.612, 1.635, 1.660, 1.690, 1.72]); _rx = np.array([.0420, .0500, .0585, .0670, .0735, .0775, .0845, .0905, .0950, .0958]); _ry = np.array([.0940, .1050, .1115, .1135, .1125, .1085, .1060, .1050, .1050, .105])
_mt = lambda z, y: (lambda xi: (xi, np.convolve(np.pad(spline_tn(z, y, xi), 12, mode="edge"), np.hanning(25) / np.hanning(25).sum(), "valid")))(np.linspace(z[0], z[-1], 300)); _RXC, _RYC = _mt(_zc, _rx), _mt(_zc, _ry)
OM_C = bang([(0, 0), (12, 0), (30, .10), (45, .17), (55, .165), (64, .13), (72, .115), (84, .07), (102, 0), (115, 0)], 5)          # phan bop vao om sat ma theo goc: nep ham mong, nhin ngang thay ca mat ma nhin thang mieng mu khong toac ra
_ag = np.linspace(0, 108, 2000); _sg = np.r_[0, np.cumsum(np.hypot(np.diff(_ag) * .0017, np.diff(ZC_T(_ag))))]; _sg /= _sg[-1]
def luoi_cam(m, n, v=None, u=None):
    """Cot chia deu theo do dai mep mieng, nga ra sau khi di xuong (gan vuong goc voi mep o doan doc hai ben)."""
    u = np.linspace(0, 1, n) if u is None else u; v = np.linspace(0, 1, m) if v is None else v; q = 2 * u - 1; at = np.interp(np.abs(q), _sg, _ag); b = at + 13 * np.sin(np.pi * (at / 108) ** 1.6) * (1 - (1 - v[:, None]) ** 1.6); a = b * np.sign(q); zt, zd = ZC_T(a), ZC_D(a); z = zt + (zd - zt) * v[:, None]; r = np.radians(a)
    rx, ry = np.interp(z, *_RXC), np.interp(z, *_RYC); ks = ss(56, 98, b); rx = rx + (np.maximum(rx, .0935 - .019 * v[:, None]) - rx) * ks - .0040 * ss(92, 104, b); c = np.cos(r); s_ = np.sin(r); e = 1 - .10 * ss(1.63, 1.585, z) * (1 - ks); return np.stack([rx * np.sign(s_) * np.abs(s_) ** e * (1 - OM_C(a) * ss(1.580, 1.622, z)), YC - ry * np.sign(c) * np.abs(c) ** e, z], -1)


# ------------------------------------------------------------------ kinh mu (visor): bang co hai canh gap song o giua, nam trong he rieng (x, f = ra truoc, h = len) nghieng NG do quanh ban le
NG = math.radians(33.); BL = np.array([0, -.004, 1.690]); _F, _H = np.array([0, -math.cos(NG), math.sin(NG)]), np.array([0, math.sin(NG), math.cos(NG)])
_K = np.array([(.1035, -.030), (.1048, -.012), (.1048, .012), (.1032, .040), (.0985, .070), (.0890, .100), (.0755, .126), (.0580, .150), (.0385, .1705), (.0190, .1865), (.0, .1975)]); _K = _K * (1, 1); _k = spline(_K, 400); _k = np.concatenate([_k, _k[-2::-1] * (-1, 1)]); _S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(_k, axis=0), axis=1))]; LV = _S[-1]; _k = np.stack([np.interp(np.linspace(0, LV, 801), _S, _k[:, i]) for i in (0, 1)], 1)
_g = np.exp(-(np.arange(-8, 9) / 2.8) ** 2); _km = np.stack([np.convolve(np.pad(_k[:, i], 8, mode="reflect", reflect_type="odd"), _g / _g.sum(), "valid") for i in (0, 1)], 1); _t = np.gradient(_km, axis=0); _n = np.stack([_t[:, 1], -_t[:, 0]], 1); _n /= np.linalg.norm(_n, axis=1)[:, None]; _n = _n * np.sign((_n * (_km - (0, .05))).sum(1).mean()); _sv = np.linspace(-LV / 2, LV / 2, 801)          # u = do dai cung, 0 = song giua
KE = [.0135, .0315, .0490, .0660, .0825]; KE_R, KE_H, KE_C = .0033, .0215, -.0115; KE_HH = [KE_H - .0022 * abs(i - 1) for i in range(5)]; KE_CC = [KE_C - .10 * (k - .03) for k in KE]          # khe nhin: vi tri theo cung, nua rong, nua cao, tam
def bv_hai_mep(u):
    f = np.interp(u, _sv, _k[:, 1]); lo = np.interp(f, (-.03, .06, .12, .165, .1975), (-.040, -.044, -.0465, -.0515, -.0555)); hi = np.interp(f, (-.03, .0, .10, .1975), (.018, .023, .027, .031)); e = LV / 2 - np.abs(u); r = .017; k = np.sqrt((1 - (1 - (e / r).clip(0, 1)) ** 2).clip(0)); mid = -.010; w = .45 + .55 * k; return mid + (lo - mid) * w, mid + (hi - mid) * w, f


def diem_kinh(u, h, day=0.):
    """(u, h) met tren kinh mu -> diem the gioi. h > hi: canh tren gap vao trong thanh nep mai. day: lui vao trong theo phap tuyen."""
    lo, hi, f = bv_hai_mep(u); K = np.stack([np.interp(u, _sv, _km[:, i]) for i in (0, 1)], -1); us = np.where(u < 0, -1, 1) * np.maximum(np.abs(u), .009); n = np.stack([np.interp(us, _sv, _n[:, i]) for i in (0, 1)], -1); n = n / np.linalg.norm(n, axis=-1, keepdims=True); tr = ss(.02, .17, f)
    nx_ = n[..., 0] * ss(.004, .060, np.abs(u)); n = np.stack([nx_, (1 - nx_ * n[..., 0]) / n[..., 1].clip(.3)], -1) if np.ndim(u) else n          # gan song giua chi day theo truc f: hai canh lui vao trong ma khong cat cheo nhau o song (truoc day thanh khe den o dinh song)
    q = ((h - lo) / (hi - lo)).clip(0, 1); ra = -.0115 * tr * q + .0030 * np.exp(-((h - lo).clip(0) / .007) ** 1.5) * (.35 + .65 * tr); v = np.maximum(h - hi, 0); R = .0035; g = np.minimum(v / R, 1.22); ra_ = -R * (1 - np.cos(g)) - np.maximum(v - 1.22 * R, 0) * math.sin(1.22); hh = np.minimum(h, hi) + R * np.sin(g) + np.maximum(v - 1.22 * R, 0) * math.cos(1.22)
    e = 2e-4; dr = -(.0115 * tr / (hi - lo)) * (v <= 0); nx = np.where(v > 0, np.cos(g), 1.); nh = np.where(v > 0, np.sin(g), -dr); ra = ra + ra_ - day * nx; hh = hh - day * nh; rd = K - (0, -.01); rd = rd / np.linalg.norm(rd, axis=-1, keepdims=True); P = K + n * (ra - ra_)[..., None] + rd * ra_[..., None]; return BL + np.stack([P[..., 0], 0 * u, 0 * u], -1) + P[..., 1:2] * _F + hh[..., None] * _H
GAP = lambda u: .0045 + .0195 * ss(.03, .17, bv_hai_mep(u)[2]) + .0085 * G(u, .035)          # be rong nep mai o mep tren


def kc_khe(u, h):
    """Khoang cach co dau toi khe nhin gan nhat (am = trong khe)."""
    d = np.full(np.broadcast(u, h).shape, 9.); b = np.abs(u)
    for k, H, c in zip(KE, KE_HH, KE_CC): x, y = np.abs(b - k) - KE_R + .0012, np.abs(h - c) - H + .0012; d = np.minimum(d, np.hypot(np.maximum(x, 0), np.maximum(y, 0)) + np.minimum(np.maximum(x, y), 0) - .0012)
    return d


def kinh_mu(thap=False):
    if thap:
        cu = [0, .0018]; [cu.extend([k - KE_R, k + KE_R]) for k in KE]; b = np.r_[cu, .093, .106, .120, .134, .149, .164, .180, .196, .208, LV / 2 - .009, LV / 2 - .003, LV / 2]; u = np.r_[-b[:0:-1], b]; hs = None
    else: u = np.linspace(-LV / 2, LV / 2, 1101)
    lo, hi, f = bv_hai_mep(u); gp = GAP(u)
    if thap: a, b_ = np.array(KE_CC), np.array(KE_HH); tr, du = np.interp(np.abs(u), KE, a + b_), np.interp(np.abs(u), KE, a - b_); V = np.stack([lo, lo + .004, np.minimum(np.maximum(du, lo + .006), hi - .014), np.maximum(np.minimum(tr, hi - .004), lo + .012), hi, hi + .0035, hi + gp], 0)
    else: q = np.linspace(0, 1, 112)[:, None]; w = np.linspace(0, 1, 38)[1:, None]; V = np.concatenate([lo + (hi - lo) * q, hi + gp * w], 0)
    U = np.broadcast_to(u, V.shape).copy(); V = V.copy(); m, n = U.shape; F, i, j = _o(m, n)
    if thap:
        b = np.abs((u[:-1] + u[1:]) / 2)[j]; rong = np.zeros(len(F), bool)
        for k in KE: rong |= (np.abs(b - k) < KE_R * .5) & (i == 2)
    else:
        d = kc_khe(U, V).ravel(); rong = d[F].mean(1) < 0; c = np.zeros(m * n, bool); e = c.copy(); c[F[rong].ravel()] = True; e[F[~rong].ravel()] = True; b = np.nonzero(c & e)[0]; x, y = U.ravel(), V.ravel()
        for _ in range(2): d0 = kc_khe(x[b], y[b]); g = np.stack([kc_khe(x[b] + 1e-5, y[b]) - d0, kc_khe(x[b], y[b] + 1e-5) - d0], 1) / 1e-5; g /= (g ** 2).sum(1)[:, None] + 1e-6; x[b] -= d0 * g[:, 0]; y[b] -= d0 * g[:, 1]
        U, V = x.reshape(m, n), y.reshape(m, n)
    O, I = diem_kinh(U, V), diem_kinh(U, V, .0024); Fo = F[~rong]; q = m * n; E = np.concatenate([Fo[:, [k, (k + 1) % 4]] for k in range(4)]); key = E[:, 0] * (2 * q) + E[:, 1]; bi = E[~np.isin(key, E[:, 1] * (2 * q) + E[:, 0])]; Fw = np.stack([bi[:, 1], bi[:, 0], bi[:, 0] + q, bi[:, 1] + q], 1)          # thanh day: moi canh bien
    c = O.reshape(-1, 3)[Fo]; lat = (np.cross(c[:, 1] - c[:, 0], c[:, 3] - c[:, 0]) * (c.mean(1) - BL)).sum() < 0; A = np.concatenate([Fo, Fo[:, ::-1] + q, Fw]); P = np.vstack([O.reshape(-1, 3), I.reshape(-1, 3)]); uu, vv = np.tile(U.ravel(), 2), np.tile(V.ravel(), 2); uv = np.stack([uu, vv], 1)[A]
    if thap: uv[len(Fo):2 * len(Fo), :, 1] += .16; w = len(Fo) * 2; W = np.linalg.norm(P[bi[:, 0]] - P[bi[:, 1]], axis=1); st = np.r_[0, np.cumsum(W + .002)][:-1]; hg = (st // .4) * .006; st = st % .4 - .2; uv[w:] = np.stack([np.stack([st + W, .26 + hg], 1), np.stack([st, .26 + hg], 1), np.stack([st, .2624 + hg], 1), np.stack([st + W, .2624 + hg], 1)], 1)
    if lat: A, uv = A[:, ::-1], uv[:, ::-1]
    k, A2 = np.unique(A, return_inverse=True); o = luoi("Kinh" if thap else "Kinh_high", P[k], A2.reshape(-1, 4), uv=uv.reshape(-1, 2)); paint(o, "mat_", (k < q) * 1.); return o, uu[k], vv[k]


def thep_nhe(ten, cu=.35, gi=.27, ban=.3, xuoc=.45, sang=1., k=.30, xam=0., kl=1., nh=0.):
    """xam: khu anh vang 0..1; kl: do kim loai (nho hon 1 = thep mo, xin, bat sang tan nen khong den khi nam trong bong luoi trai); nh: cong them do nham. Nhu thep() cua thu vien nhung loang nhe hon: thep xin deu, bong mem nhu tranh, mep va khe toi, gi chi o mep / quanh dinh va vai dam."""
    n = Nut(ten); c, q = _ct(n); x = _xuoc(n); x2 = _xuoc(n, 2.3); g_ = _gx(sang); g = lambda h: (lambda c: tuple(v + (.2126 * c[0] + .7152 * c[1] + .0722 * c[2] - v) * xam for v in c))(g_(h)); lon, vua, nho, min_ = n.noise(7, 5, .55, .5), n.noise(30, 6, .62, .5), n.noise(120, 5, .66), n.noise(420, 3, .6); M = lambda a, b: n.math("MULTIPLY", a, b); A_ = lambda a, b: n.math("ADD", a, b)
    d = n.mix(n.mix(lon, vua, .45), nho, .22); m = n.mix(g("#777166"), g("#9A9387"), n.ramp(d, (.28, 0), (.72, 1))); m = n.mix(m, g("#BBB5A8"), M(n.ramp(n.mix(vua, nho, .35), (.50, 0), (.70, 1)), .30)); m = n.mix(m, g("#5A544A"), M(n.ramp(n.mix(n.noise(15, 7, .70, .9), nho, .22), (.50, 0), (.76, 1)), .10 + .34 * cu))
    e = M(c, n.ramp(vua, (.25, .45), (.55, 1.))); m = n.mix(m, g("#ECE8DE"), M(e, .80)); xx = M(n.math("MAXIMUM", x, M(x2, .6)), xuoc); m = n.mix(m, g("#E2DED4"), M(xx, .50)); m = n.mix(m, g("#F0ECE2"), n.attr("sang_"))
    ro = M(n.ramp(n.noise(170, 3, .5), (.27, 1), (.37, 0)), n.ramp(n.noise(13, 4, .6), (.50, 0), (.66, 1))); kk = M(n.ramp(q, (.04, 0), (.65, 1)), .72 + .25 * cu); m = n.mix(m, srgb("#15110D"), n.math("MAXIMUM", kk, M(ro, .40)))
    A = M(n.attr("gi_"), n.ramp(n.mix(vua, nho, .3), (.34, .35), (.62, 1.))); f = A_(A_(n.noise(16, 8, .74, 1.1), M(A, .30)), A_(M(q, .10), .34 * (gi - .3))); loang = n.ramp(f, (.555, 0), (.73, 1)); dam = n.ramp(A_(f, M(n.math("SUBTRACT", nho, .5), .42)), (.665, 0), (.745, 1)); m = n.mix(m, g("#7E5F50"), M(loang, .42)); m = n.mix(m, n.mix(srgb("#60402F"), srgb("#2E1F19"), n.ramp(n.mix(min_, nho, .5), (.40, 0), (.60, 1))), M(dam, .74))
    r = n.mix(n.ramp(n.mix(vua, nho, .4), (.36, .40), (.64, .53)), .80, n.math("MAXIMUM", n.math("MAXIMUM", dam, kk), M(loang, .55))); r = n.mix(r, .30, M(e, .7)); r = A_(r, M(n.math("SUBTRACT", min_, .5), .14)); r = A_(r, nh); mt = n.mix(n.mix(kl, .35 * kl, M(kk, .8)), .12, n.math("MAXIMUM", dam, M(loang, .45)))
    h = A_(M(vua, .60), A_(M(nho, .28), M(dam, .16))); h = n.math("SUBTRACT", h, A_(M(xx, .35), M(ro, .14))); m, r, mt = _phu(n, m, r, mt, q, 0, ban, None); return n.xong(m, r, mt, h, k, .0014)


def xoe(ten, c, truc, R, seg, k=None):
    """Khoi tron xoay quanh `truc` tai c: R = [(ban kinh, cao), ...] tu ngoai vao tam."""
    n = nm(np.asarray(truc, float)); x = nm(np.cross(n, (.1, .2, 1.))); y = np.cross(n, x); a = np.linspace(0, 2 * np.pi, seg, False); d = x * np.cos(a)[:, None] + y * np.sin(a)[:, None]; X = np.stack([c + d * r_ + n * h for r_, h in R]); return vo(ten, X, None, nap=True)


def dem(o, h): """Mang h cua mat ngoai (q,) -> ca vat (mat trong = 0)."""; z = np.zeros(len(o.data.vertices)); z[:len(h)] = h; return z
def cach_mep(X, mep): A, B = _dai(X, 0), _dai(X, 1); D = {"t": A, "d": A[-1:] - A, "l": B, "r": B[:, -1:] - B}; return np.min([D[c] for c in mep], 0).ravel()


Z_DAI = lambda y: np.interp(y, (-.115, -.098, -.065, -.024, .016, .050, .085), (1.831, 1.817, 1.7855, 1.7525, 1.7225, 1.695, 1.670))          # cao do day da theo y (nghieng theo mep tren kinh mu)
def duong_dai(n=180, f=Z_DAI):
    a = np.linspace(0, 360, n); s_ = np.linspace(.05, 1.3, 600); C = []
    for g in a: P = vom_mu(np.full(600, g), s_); q = P[:, 2] - f(P[:, 1]); i = int(np.nonzero((q[:-1] >= 0) & (q[1:] < 0))[0][-1]); t = q[i] / (q[i] - q[i + 1]); C.append(P[i] + (P[i + 1] - P[i]) * t)
    return np.array(C)
def tren_vom(a, z, no=0.):
    """Diem tren vom so tai goc a (do), cao do z."""
    s_ = np.linspace(.05, 1.35, 900); P = vom_mu(np.full(900, a), s_, no); return P[int(np.argmin(np.abs(P[:, 2] - z)))]


DAI2 = [(96, 1.690), (114, 1.678), (134, 1.671), (154, 1.6735)]; G_NUT, Z_NUT = 151., 1.671
def day_mu(thap, S0, Sd=None):
    """Day da quanh so, soi thu hai om nua sau, nut that va hai dau day ngan. -> (danh sach vat, vat day chinh)"""
    md = None if thap else da("DaMu", ("#20160F", "#553F30", "#8A6E57"), mon_=.70, ban=.35, sang=.95, k=.6); k = dict(mat=md, thap=thap); t_ = "" if thap else "_high"
    A = day_da("DayMu" + t_, duong_dai(), .0255, .0031, S=S0, kin=True, doan=56 if thap else None, seed=1, **k); S = Sd or mat_cua(A); K = tren_vom(G_NUT, Z_NUT); n = nm(np.array([K[0] / RX, (K[1] - YC) / RYS, .05])); t = nm(np.cross((0, 0, 1), n)); b = np.cross(n, t); W = lambda *Q: np.array([K + t * x + b * y + n * z for x, y, z in Q])
    B = day_da("DayPhu" + t_, np.array([tren_vom(a, z) for a, z in DAI2]), .0125, .0026, S=S, doan=10 if thap else None, seed=2, **k)
    H = [A, B]; k["ngoai"] = lambda P: nm((P - (K - n * .035)) * (1, 1, 1)); k["treo"] = True
    for i, (C, r_, s_) in enumerate(((W((-.0050, -.0172, .0004), (-.0046, -.0135, .0070), (-.0016, -.0040, .0108), (.0014, .0050, .0108), (.0044, .0130, .0070), (.0050, .0168, .0004)), .0150, 5), (W((-.0145, .0085, .0020), (-.0100, .0050, .0085), (-.0055, .0018, .0115), (.0010, -.0030, .0150), (.0075, -.0065, .0110), (.0125, -.0110, .0030)), .0110, 6))): H.append(day_da("Nut%d%s" % (i, t_), C, r_, .0032, doan=7 if thap else None, seed=s_, **k))
    H.append(day_da("Duoi1" + t_, W((-.004, -.008, .0050), (-.0085, -.018, .0088), (-.0125, -.031, .0100), (-.0140, -.045, .0125), (-.012, -.057, .0180)), .0125, .0027, doan=6 if thap else None, duoi="nhon", seed=7, **k)); H.append(day_da("Duoi2" + t_, W((.005, -.004, .0060), (.0120, -.0110, .0110), (.0210, -.0215, .0150), (.0285, -.034, .0180), (.032, -.045, .0225)), .0110, .0027, doan=5 if thap else None, seed=8, **k)); return H, A


CHOT = [(.0172, -.002), (.0172, .0018), (.0163, .0028), (.0125, .0030), (.0118, .0022), (.0112, .0030), (.0106, .0060), (.0088, .0085), (.0058, .0101), (.0025, .0106)]; CHOT_T = [(.0172, -.001), (.0168, .0028), (.0114, .0030), (.0095, .0080), (.0040, .0106)]
def chot(thap):
    H = []
    for s_ in (1, -1):
        c = BL + (s_ * .1046, 0, 0); o = xoe("Chot", c, (s_, 0, 0), CHOT_T if thap else spline(np.array(CHOT), 40), 14 if thap else 64); H.append(o)
        if not thap: deform(o, lambda P, N: P + N * (.00022 * fbm(P, 160, 3, seed=3) - .0011 * (np.abs((P - c) @ _H) < .0011) * (np.abs(P[:, 0]) > .1100))[:, None])          # ranh vit
    return H


NUM = [(.0086, -.0012), (.0086, .0008), (.0079, .0016), (.0067, .0015), (.0062, .0020), (.0055, .0034), (.0040, .0047), (.0020, .0054), (.0004, .0056)]; NUM_T = [(.0086, -.0010), (.0081, .0015), (.0064, .0018), (.0044, .0044)]
def num_tran(thap, mat=None):
    """Num tron nho giua tam tran (nhu tranh)."""
    v = np.array([.645, .665]); P = luoi_tran(0, 0, v, np.array([.499, .5, .501])); n = nm(np.cross(P[0, 2] - P[0, 0], P[1, 1] - P[0, 1])); n = n * -np.sign(n[1]); o = xoe("Num", P[0, 1], n, NUM_T if thap else spline(np.array(NUM), 40), 12 if thap else 64)
    if not thap: mon(o); paint(o, "sang_", .55 * ss(.0030, .0050, (verts(o) - P[0, 1]) @ n)); o.data.materials.append(mat)
    return o


def lot_trong(thap):
    """Lop lot vai toi ben trong chom mu, mat quay vao trong: mieng mu mo rong hai ben nen nhin tu duoi len khong duoc thay xuyen qua vo thep mot mat."""
    m, n = (6, 28) if thap else (50, 196); a = np.linspace(0, 360, n, False); d = SM(np.where(a > 180, 360 - a, a)) - .03; X = vom_mu(a[None], .30 + (d - .30) * np.linspace(0, 1, m)[:, None], -.0042); o = vo("LotTrong" + ("" if thap else "_high"), X, None, nap=False); P, N = verts(o), normals(o)
    if ((P - (0, YC, Z0)) * N).sum() > 0: o.data.flip_normals(); o.data.update()
    if not thap: mon(o); o.data.materials.append(vai_chan("LotMuTru", xo=.3, sang=.42))
    return o


def dinh_mu(thap):
    C, N = [], []
    for s_ in (1, -1):
        for u, h in ((.143, -.030), (.143, .013)): P = [diem_kinh(np.array([s_ * u + d]), np.array([h + e]))[0] for d, e in ((0, 0), (1e-3, 0), (0, 1e-3))]; n = nm(np.cross(P[1] - P[0], P[2] - P[0])); C.append(P[0]); N.append(n * np.sign(n[0] * s_))
    return dinh_tan("Dinh" if thap else "Dinh_high", np.array(C), np.array(N), .0034, .55, thap=thap, mat=None if thap else thep_nhe("ThepDinhMu", cu=.8, gi=.5, sang=.72))


def _cat_nhau(p, t, L, p2, t2, L2, le=.004):
    """Hai vet (tam, huong, nua dai) co cat cheo nhau khong."""
    d = p2 - p; c = float(t @ t2)
    if abs(c) > .82: return False
    k = 1 - c * c; a = (d @ t - (d @ t2) * c) / k; b = ((d @ t) * c - d @ t2) / k; return abs(a) < L + le and abs(b) < L2 + le and np.linalg.norm(p + t * a - p2 - t2 * b) < .015


def vet_xuoc(P, N, n=8, dai=(.04, .14), rong=.0009, seed=1, nhat=None, tranh=None):
    """tranh: danh sach dung chung [(tam, huong, nua dai)]; vet nao cat ngang mot vet da co (goc > 35 do, thanh hinh dau cong) thi bo. Vet xuoc thang, hoi vong, nhon hai dau (vet_chem() cua thu vien uon song nen nhin gan giong con giun). -> (h -1..+.3, kim loai moi lo 0..1)"""
    R = np.random.default_rng(seed); h, g, K = np.zeros(len(P)), np.zeros(len(P)), nhat or [None] * n
    for k in K:
        if k is None: i = int(R.integers(len(P))); c = P[i]; t = np.cross(N[i], R.normal(size=3)); L = R.uniform(*dai) / 2
        else: a, b = (np.asarray(v, float) for v in k); c = (a + b) / 2; i = int(((P - c) ** 2).sum(1).argmin()); t = b - a; L = np.linalg.norm(t) / 2
        m = N[i]; t = nm(t - m * (t @ m)); b = np.cross(m, t); cong_ = .07 * L * R.uniform(-1, 1); lech = R.uniform(-.5, .5)
        if tranh is not None:
            if any(_cat_nhau(P[i], t, L, *v) for v in tranh): continue
            tranh.append((P[i], t, L))
        q = P - P[i]; x = q @ t / L; y = q @ b + cong_ * (x * x - .3); f = (1 - ((x - lech * (1 - x * x)) ** 2)).clip(0) ** .8 * (np.abs(x) < 1) * (np.abs(q @ m) < .01 + L * .6) * (N @ m > .1); e = np.abs(y) / (rong * (.45 + .55 * f) + 1e-7); h = np.where((e < 1) & (f > 0), np.minimum(h, -(1 - e * e) * f), np.where((e < 2.1) & (f > 0), np.maximum(h, .28 * f * np.sin((e - 1) / 1.1 * np.pi)), h)); g = np.maximum(g, f * (1.25 - e).clip(0, 1))
    return h, g


def chi_tiet(o, X, mep, mo_, seed, chem=(), sau=.0022, gi=.022, r=(.012, .028), n_mop=0, canh=1.):
    """Mop, vet bua, vet chem dat tay va gi set mep cho mot tam giap ban cao (o tu tam_giap luoi X)."""
    P, N = verts(o), normals(o); h = -.00030 * -bua(P, 38, seed) + .0004 * fbm(P, 22, 2, seed=seed)
    if len(mo_): h = h + mop(P, N, tam=mo_, r=r, seed=seed) * sau
    if n_mop: h = h + mop(P, N, n_mop, (.006, .014), seed + 3) * .0009
    if len(chem): v, sg = vet_xuoc(P, N, nhat=chem, rong=.0009, seed=seed); h = h + v * .0005; w, sg2 = vet_xuoc(P, N, 16, (.010, .045), .0006, seed + 20); h = h + w * .0003; paint(o, "sang_", np.maximum(sg * .7, sg2 * .5))
    khac(o, h); ve_gi(o, d=dem(o, cach_mep(X, mep)), rong=.007, manh=gi / .022, seed=seed); mon(o, canh=canh); return o


def cao_mu():
    """-> {ten nhom: ([vat thap], [vat cao])}"""
    T, C = tham_mep, {}; g = thep_nhe("ThepMu", cu=.36, gi=.29, ban=.32, xuoc=.45, sang=.87); g2 = thep_nhe("ThepKinh", cu=.32, gi=.26, ban=.28, xuoc=.55, sang=.94)
    gt, gh = thep_nhe("ThepTran", cu=.10, gi=.12, ban=.10, xuoc=.35, sang=1.50, xam=.35, kl=.35, nh=.16), thep_nhe("ThepHam", cu=.24, gi=.20, ban=.15, xuoc=.45, sang=.99, xam=.5, kl=.70, nh=.08)          # tam tran va giap cam nam trong bong luoi trai: thep xin, xam sang hon chom mu
    X = luoi_vom(300, 760, day_a(760)); hi = tam_giap("So_high", X, cuon=.0042, mep="d", kin=True, trong=.03, mat=g); P = verts(hi); khac(hi, song_mu(P)); chi_tiet(hi, X, "d", [(.074, .030, 1.790), (-.052, .058, 1.770), (-.080, -.03, 1.782), (.030, .070, 1.745)], 3, [((-.02, .078, 1.76), (-.075, .035, 1.795)), ((.05, .02, 1.822), (.082, .035, 1.772)), ((.02, .05, 1.82), (.055, .056, 1.79))], .0024, n_mop=9); han_dinh(hi, 760)
    XL = luoi_vom(18, 76, day_a(76)); lo = tam_giap("So", XL, cuon=.0042, mep="d", kin=True, thap=True, trong=.02); khac(lo, song_mu(verts(lo)) * .95); han_dinh(lo, 76); C["so"] = ([lo], [hi]); C["lot"] = ([lot_trong(True)], [lot_trong(False)])
    X = luoi_gay(150, 460, T(.075, .010, 130), T(.32, .010, 440)); hi = tam_giap("Gay_high", X, cuon=.0046, mep="tdlr", ngoai=(0, 1, 0), trong=.03, mat=g); chi_tiet(hi, X, "d", [(-.05, .078, 1.632), (.078, .035, 1.625)], 5, [((.03, .088, 1.640), (.06, .075, 1.618))], .0018, r=(.010, .020), n_mop=4); lo = tam_giap("Gay", luoi_gay(7, 34, T(.075, .006, 4, 1)), cuon=.0046, mep="tdlr", ngoai=(0, 1, 0), thap=True, trong=.045); C["gay"] = ([lo], [hi])
    X = luoi_tran(150, 460, T(.082, .010, 130), T(.33, .008, 440)); hi = tam_giap("Tran_high", X, cuon=.0036, mep="d", trong=.05, mat=gt); chi_tiet(hi, X, "d", [(.052, -.13, 1.728)], 7, [((-.045, -.135, 1.712), (-.018, -.153, 1.722))], .0016, gi=.014, r=(.010, .018), n_mop=3, canh=.7); lo = tam_giap("Tran", luoi_tran(8, 38, T(.082, .005, 5, 1)), cuon=.0036, mep="d", thap=True, trong=.05); C["tran"] = ([lo], [hi]); C["num"] = ([num_tran(True)], [num_tran(False, gt)])
    X = luoi_cam(170, 640, T(.05, .009, 150), T(.40, .008, 620)); hi = tam_giap("Cam_high", X, cuon=.0044, mep="td", trong=.05, mat=gh); chi_tiet(hi, X, "td", [(.040, -.125, 1.592), (-.066, -.07, 1.632)], 9, [((-.02, -.143, 1.600), (-.045, -.12, 1.583)), ((.055, -.105, 1.625), (.066, -.085, 1.605))], .0017, gi=.022, r=(.010, .020), n_mop=5, canh=.62); lo = tam_giap("Cam", luoi_cam(9, 60, T(.05, .005, 6, 1)), cuon=.0044, mep="td", thap=True, trong=.05); C["cam"] = ([lo], [hi])
    hi, u, v = kinh_mu(); a, b, f = bv_hai_mep(u); P, N = verts(hi), normals(hi); d = kc_khe(u, v); dm = np.minimum(v - a, LV / 2 - np.abs(u)); h = .0007 * np.exp(-((d - .0016) / .0010) ** 2) - .0006 * np.exp(-(d / .0006) ** 2) + vien_cuon(dm, .0044) * .0013 + vanh(dm, .0095, "khac") * .0004 - .00028 * -bua(P, 40, 2) + .0003 * fbm(P, 24, 2, seed=4) + mop(P, N, tam=[(.055, -.13, 1.765), (-.092, -.055, 1.722), (-.030, -.165, 1.762)], r=(.010, .020), seed=6) * .0016
    ch, sg = vet_xuoc(P, N, nhat=[((-.045, -.145, 1.778), (-.012, -.175, 1.795)), ((.085, -.06, 1.735), (.070, -.10, 1.748)), ((.012, -.186, 1.764), (.034, -.165, 1.756)), ((-.099, -.03, 1.70), (-.094, -.055, 1.722))], rong=.0009, seed=3, tranh=(tr_ := [])); h = h + ch * .0005; w, sg2 = vet_xuoc(P, N, 18, (.010, .05), .0006, 24, tranh=tr_); h = h + w * .0003; paint(hi, "sang_", (np.maximum(sg * .7, sg2 * .5) + .25 * G(u, .0022) * (v < b)).clip(0, 1)); khac(hi, h); ve_gi(hi, d=np.minimum(dm.clip(0), d.clip(0) * 1.3), rong=.006, seed=4); mon(hi); hi.data.materials.append(g2)
    lo, *_ = kinh_mu(True); H = chot(False); gc = thep_nhe("ThepChot", cu=.7, gi=.45, sang=.78)
    for o in H: mon(o); ve_gi(o, d=np.abs(np.hypot(*(verts(o)[:, 1:] - BL[1:]).T) - .0115), rong=.0022, seed=2); o.data.materials.append(gc)
    C["kinh"] = ([lo], [hi]); C["chot"] = (chot(True) + [dinh_mu(True)], H + [dinh_mu(False)]); S0 = mat_cua(C["so"][0][0]); L, A = day_mu(True, S0); S1 = mat_cua(C["so"][0][0], A); L2, _ = day_mu(True, S0, S1); [bpy.data.objects.remove(o) for o in L]; H, A = day_mu(False, S0, S1); C["day"] = (L2[:1], H[:1]); C["day2"] = (L2[1:2], H[1:2]); C["nut"] = (L2[2:], H[2:]); return C


def xem_mu(vat, ten, the="goc"):
    k = dict(the=the, px=700, only=vat, theo="head")
    for t, c, w, d in (("a", (0, -.05, 1.700), .36, (0, -1, 0)), ("b", (0, -.05, 1.700), .36, (-1, 0, 0)), ("c", (0, -.0, 1.700), .36, (0, 1, 0)), ("d", (0, -.05, 1.700), .36, (.8, -1, .12)), ("e", (0, -.02, 1.700), .36, (.6, 1, .25)), ("f", (0, -.05, 1.700), .36, (-.62, -1, .16))): shoot("_dau_%s_%s" % (ten, t), center=c, width=w, dir=d, **k)


# ================================================================== 3. mu lot (trong HH_mat), khan quan co va co ao luoi sat (HH_co)
def mep_lot(x, z): t = np.where(z > -31, 2.4, 1.5); return ((np.abs(x) / 65.5) ** t + (np.abs(z + 31) / np.where(z > -31, 72, 77)) ** t + 1e-9) ** (1 / t)          # mieng mu lot: 1 = dung mep, < 1 trong mieng


def sdf_lot(x, y, z):
    """Mu lot vai chan om so va ham, khoet khuon mat; vien mep cuon tron."""
    p = (np.abs(x), y, z); d = -hop_(-(nen_mat(x, y, z) - 5.5), 40 - z, 26.); d = -hop_(-d, z + 117, 10.); d = hop_(d, el(p, (0, -84, 22), (79, 99.5, 98)), 16.); d = hop_(d, ong(p, [(0, -86, -45), (0, -104, -150)], (56, 60)), 22.); d = np.maximum(d, -190 - y)
    e = (mep_lot(x, z) - 1) * 62; mo = np.maximum(e, -52 - y); v = np.where(y > -70, np.sqrt(e ** 2 + (d + .4) ** 2) - 3.1, 99.); return hop_(tru_(d, mo, 1.5), v, 1.6).astype(f4)


def cao_lot(vox=.95):
    V, Q = boc(lambda x, y, z: np.maximum(sdf_lot(x, y, z), -132 - z), (-90, -200, -136), (90, 34, 130), vox); o = luoi("Lot_high", TG(V), Q); huong_ra(o, TG(np.array([[0, -90, 10.]]))[0]); q = FV(verts(o)); cat_dinh(o, (q[:, 2] < -131) | ((mep_lot(q[:, 0], q[:, 2]) < .97) & (q[:, 1] < -50.5) & (q[:, 1] > -56))); deform(o, lambda P, N: P + _tb(o, P)); lo = lowpoly(o, 1500, "Lot")
    P, N = verts(o), normals(o); q = FV(P); x, y, z = q.T; e = (mep_lot(x, z) - 1) * 62; g = np.degrees(np.arctan2(x, z + 20)); b = ss(4, 9, np.where(y > -75, e, 20)); rs = np.hypot(y + 84, z - 10); ga = np.degrees(np.arctan2(x, rs)); f = ga / 9.; k = np.abs(f - np.round(f)) * 9 * np.pi / 180 * np.hypot(x, rs).clip(20); h, c = khau(k / 1000, np.arctan2(y + 84, z - 10) * .098, .0055, .6, .0008); h2, c2 = khau((e - 4.6) / 1000, g / 57.3 * .062, .0052, .6, .0008); w2 = (y > -72) * (e < 9)
    tai = ss(45.5, 47.5, np.abs(ga)) * ss(-175, -150, y); yd = (y + .20 * z + 3 * np.sin(z * .05)) / 13.; k2 = np.abs(yd - np.round(yd)) * 13.; h3, c3 = khau(k2 / 1000, z / 1000, .0055, .6, .0008); k = k + (k2 - k) * (tai > .5); h, c = np.where(tai > .5, h3, h), np.where(tai > .5, c3, c)          # hai tam tai: duong chan doc
    deform(o, lambda P, N: P + N * ((1.7 * ss(0, 5, k) - 1.2 + h * .9) * b + h2 * .8 * w2 + 1.0 * fbm(q * .05, 1, 3, seed=5))[:, None] * TL); paint(o, "chi_", np.maximum(c * b, c2 * w2)); paint(o, "khe_", G(k, 1.1) * b * .7); mon(o); o.data.materials.append(vai_chan("VaiLot", xo=.4, sang=.80)); return o, lo


KH = np.array([(1.606, .058, .058, .058, -.020), (1.592, .070, .078, .068, -.020), (1.574, .079, .091, .075, -.017), (1.552, .084, .097, .080, -.013), (1.530, .087, .098, .084, -.009), (1.513, .089, .097, .086, -.007), (1.504, .083, .090, .080, -.006)])          # khan: z, rx, ry truoc, ry sau, tam y
XI = np.array([(1.548, .076, .084, .073, -.012), (1.524, .083, .092, .081, -.009), (1.505, .096, .106, .094, -.006), (1.488, .113, .121, .109, -.004), (1.473, .1285, .135, .1235, -.003), (1.460, .139, .145, .133, -.002)])
def vong_co(K, m, n):
    T = deu(K[:, [0, 1, 2]], 200); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(spline(K, 200)[:, :2], axis=0), axis=1))]; Q = spline(K, 200); t = np.linspace(0, L[-1], m); Q = np.stack([np.interp(t, L, Q[:, i]) for i in range(5)], 1); a = np.linspace(0, 2 * np.pi, n, False); c = np.cos(a); ry = np.where(c > 0, Q[:, 2:3], Q[:, 3:4]); return np.stack([Q[:, 1:2] * np.sin(a), Q[:, 4:5] - ry * c, np.repeat(Q[:, :1], n, 1)], -1), a, t


def day_khan(a, t):
    """Khan quan 4 lop cheo de len nhau + nep keo doc lop. a goc, t 0..1 tu tren xuong. -> (do cao met, nep, khe)"""
    w = np.stack([np.cos(a) * 1.1, np.sin(a) * 1.1, t * 1.6], -1); f = 4.1 * t + .34 * np.sin(a - .7) + .20 * np.sin(2 * a + 1.1) + .45 * perlin(w * 1.3 + 3); f = f + .4; i = np.floor(f); u = f - i; sm = np.stack([np.cos(a) * 2.2, np.sin(a) * 2.2, i * 5.3], -1); lop = (.25 + .75 * ss(0, .80, u)) * (1 - ss(.90, 1., u)) + .25 * ss(.9, 1, u)
    g = _gon(2 * np.pi * (1.7 * u + .60 * perlin(sm) + .22 * perlin(sm * 2.3 + 7)), .03) * ss(0, .18, u) * ss(1., .75, u) * (.55 + 1.1 * perlin(sm * 1.4 + 11)).clip(.1, 1.2); return .0072 * lop + .0021 * g, (.75 * g + .5 * (lop - .6)), np.exp(-u / .06) + np.exp(-(1 - u) / .04)


def co_xich(a, t): return .0040 * np.sin(5 * a + 1.3 + .8 * np.sin(2 * a)) * ss(.35, 1., t) + .0022 * np.sin(11 * a + 2.2 * np.sin(a)) * ss(.2, .9, t) + .0012 * np.sin(17 * t + 2 * np.sin(a * 2))
def cao_co():
    X, a, t = vong_co(KH, 230, 760); A, Tt = np.meshgrid(a, np.linspace(0, 1, len(t))); h, g, kh = day_khan(A.ravel(), Tt.ravel()); hi = vo("Khan_high", X, None, nap=False); fix = lambda o: huong_ngoai(o); fix(hi); mep = ss(0, .03, Tt.ravel()) * ss(1, .97, Tt.ravel()); deform(hi, lambda P, N: P + N * (h * (.35 + .65 * mep) + .0004 * fbm(P, 60, 3, seed=2))[:, None]); ve_uv(hi, A.ravel() / 6.2832 * .54, -np.repeat(t, len(a)), lap=.54); ve_nep(hi, g); mon(hi, khe=.7, them=(kh * .28).clip(0, .5)); hi.data.materials.append(vai_chan("KhanCo", xo=.5, ban=.25, sang=.86))
    X, a, t = vong_co(KH, 21, 56); A, Tt = np.meshgrid(a, np.linspace(0, 1, len(t))); lo = vo("Khan", X, None, nap=False); huong_ngoai(lo); h, *_ = day_khan(A.ravel(), Tt.ravel()); deform(lo, lambda P, N: P + N * (h * .9)[:, None])
    X, a, t = vong_co(XI, 170, 720); A, Tt = np.meshgrid(a, np.linspace(0, 1, len(t))); h2 = vo("Xich_high", X, None, nap=False); huong_ngoai(h2); hh = co_xich(A.ravel(), Tt.ravel()); deform(h2, lambda P, N: P + N * hh[:, None]); ve_uv(h2, A.ravel() / 6.2832 * .72, -np.repeat(t, len(a)), lap=.72); mon(h2, khe=.7); h2.data.materials.append(xich("XichCo", gi=.30, ban=.25))
    X, a, t = vong_co(XI, 9, 56); A, Tt = np.meshgrid(a, np.linspace(0, 1, len(t))); l2 = vo("Xich", X, None, nap=False); huong_ngoai(l2); hh = co_xich(A.ravel(), Tt.ravel()); deform(l2, lambda P, N: P + N * hh[:, None])
    for o in (hi, lo, h2, l2): trong_so_co(o)
    return {"khan": ([lo], [hi]), "xich": ([l2], [h2])}


def huong_ngoai(o):
    P, N = verts(o), normals(o)
    if ((P[:, :2] - (0, -.01)) * N[:, :2]).sum() < 0: o.data.flip_normals(); o.data.update()
    return o


def trong_so_co(o):
    """Co: spine_05 -> neck_01 -> neck_02 theo do cao, chuyen muot."""
    z = verts(o)[:, 2]; a, b = ss(1.482, 1.538, z), ss(1.530, 1.588, z); return set_weights(o, ["spine_05", "neck_01", "neck_02"], np.stack([1 - a, a * (1 - b), a * b], 1))


# ================================================================== 4. mu trum vai (HH_mu_trum, mac dinh an)
# Don vi mm the gioi: y duong = ra sau, z tinh tu dat. a = goc quanh co (0 = truoc, 90 = ben trai +X), truc co tai y = YT.
YT = -15.
_ZC = np.array([1440, 1460, 1470, 1480, 1490, 1500, 1510, 1520, 1530, 1540, 1552, 1565, 1580, 1595, 1610, 1622, 1640, 1660, 1685, 1705])          # cao do; ban kinh ben, truoc, sau (chua ke nep): vat phu om ngoai khan xanh, cuon vai xoe quanh co o 1540-1590, that lai o gay 1615, phinh rong ngang ham 1640-1690
_RC = np.stack([(190, 184, 182, 176, 171, 169, 168, 167, 166, 165, 162, 156, 146, 132, 118, 111, 113, 114, 102, 80), (171, 157, 153, 146, 140, 136, 132, 130, 131, 135, 140, 142, 139, 132, 125, 121, 118, 112, 100, 80), (180, 173, 170, 168, 166, 165, 163, 161, 158, 154, 147, 137, 124, 112, 104, 101, 104, 102, 90, 70)], 1).astype(float)
_zi = np.arange(1440, 1706.); _rc = np.stack([np.convolve(np.pad(np.interp(_zi, _ZC, _RC[:, i]), 8, mode="edge"), np.hanning(19)[1:-1] / np.hanning(19).sum(), "valid") for i in range(3)], 1)


def goc_co(x, y): return np.arctan2(x, -(y - YT)), np.hypot(x, y - YT)


def nen_trum(x, y, z):
    """Khoi mu trum chua co nep (mm, am = trong): mu rong, vanh truoc vuon qua mat, vai thua ru sau gay ngang ham roi that lai o co, cuon vai xoe len vai."""
    p = (np.abs(x), y, z); d = np.where(y < -34, el(p, (0, -34, 1712), (113, 158, 143)), el(p, (0, -34, 1712), (113, 127, 143))); d = hop_(d, ong(p, [(0, 8, 1782), (0, 38, 1744), (0, 55, 1704), (0, 62, 1666)], (46, 51, 51, 42), 14, (1.25, 1, 1)), 30.)
    a, r = goc_co(x, y); c = np.cos(a); R = [np.interp(z, _zi, _rc[:, i]) for i in range(3)]; E = 1 / np.sqrt((np.sin(a) / R[0]) ** 2 + (c / np.where(c > 0, R[1], R[2])) ** 2); m = ss(1490, 1512, z) * ss(1556, 1544, z) * (c > 0); R = E + (R[1] + (R[0] - R[1]) * ss(45, 90, np.degrees(np.abs(a))) - E) * m - 13 * G(np.degrees(a) - 38, 24.) * mat_na(z, 1536, 1584, 14); return hop_(d, np.maximum((r - R) * .86, z - 1702), 24.)          # lom bot o vai trai truoc cho lot duoi ao choang


# nep ru dai sau dau: (cung ngang quanh sau dau mm, cao do), bien do, be rong song: vai vat tu dinh dau, trung xuong roi hat sang vai phai
NEP_SAU = [([(62, 1802), (55, 1748), (31, 1694), (-8, 1654), (-60, 1636)], 6.5, 14.), ([(10, 1826), (7, 1770), (-14, 1714), (-54, 1677), (-104, 1664)], 5.5, 13.), ([(104, 1764), (97, 1706), (74, 1660), (30, 1628)], 5.5, 12.), ([(-46, 1814), (-57, 1766), (-80, 1726), (-114, 1706)], 4.5, 12.)]
def nep_trum(x, y, z, thap=False):
    """thap: ranh nep tron hon cho ban it tam giac. -> (do nho cua nep mm >= 0, sac nep -1.3..1): cuon vai vong ru quanh co, nep doc hai ben so, nep ru dai tu dinh dau xuong gay."""
    a, r = goc_co(x, y); c, s_ = np.cos(a), np.sin(a); t = ss(-.2, .8, c); w = perlin(np.stack([c * 1.3, s_ * 1.3, z * .010], -1)); w2 = perlin(np.stack([c * 2.4 + 7, s_ * 2.4, z * .016], -1))
    f = (z - 1505 + 12 * c + 46 * ss(-.2, 1., c) + 17 * s_) / (46 - 8 * t) + .75 * w + .30 * w2; i = np.floor(f); u = f - i; am = (.72 + .85 * perlin(np.stack([c * 1.25, s_ * 1.25, i * 5.3], -1))).clip(.30, 1.15); q = np.sin(np.pi * u.clip(1e-4, 1) ** .72).clip(0) ** (1.05 if thap else .72)
    A = np.interp(z - 15 * t, (1430, 1450, 1500, 1540, 1572, 1598, 1618, 1645), (5, 8.5, 10.5, 12, 13, 10, 4.5, 0)); A = A * np.where(y < -30, .25 + .75 * ss(2, 26, mieng_trum(x, z)), 1.); h = A * am * q; g = (q * am * 2 - 1.1) * ss(0, 6, A)
    v = perlin(np.stack([y * .026 + .5 * w, z * .006, np.sign(x) * 3.1 + 0 * x], -1)); k = ss(1606, 1655, z) * ss(1846, 1785, z) * ss(35, 78, np.abs(x)) * ss(58, 24, y) * (.50 + 1.1 * v).clip(.12, 1); g2 = _gon(2 * np.pi * (y + 16 * v + (z - 1700) * .26) / 47., .06); h = h + 3.4 * k * (g2 + 1.1) * .5; g = g + .75 * g2 * k
    sc = 108 * np.arctan2(x, (y + 34).clip(1e-3) + 0 * x); b = ss(-22, 14, y) * ss(1846, 1806, z)
    for C, m_, w_ in NEP_SAU:
        w_ = w_ * (1.15 if thap else 1.); d, s = kc2(sc + 9 * w2, z + 8 * w, C, 30); e = b * ss(0, .30, s) * ss(1., .70, s); h = h + m_ * e * (G(d + .9 * w_, w_) - .45 * G(d - .25 * w_, .55 * w_) + .25); g = g + e * (.75 * G(d + .9 * w_, .8 * w_) - .85 * G(d - .1 * w_, .5 * w_))
    return (h + 1.6 * perlin(np.stack([x, y, z], -1) * .02) + 1.2).clip(0), g


# mieng mu: duong cong kin (x, z) nhin tu truoc, vom nhon mem o dinh, chu V tron o duoi cam
MIENG = [(-2, 1569), (14, 1577), (38, 1597), (61, 1626), (76, 1662), (81, 1700), (76, 1743), (60, 1784), (36, 1812), (14, 1826), (-1, 1829), (-16, 1825), (-38, 1811), (-62, 1783), (-78, 1742), (-83, 1698), (-78, 1660), (-64, 1625), (-42, 1597), (-18, 1577)]
def _vong_mieng(n=720, mem=9.):
    C = np.array(MIENG, float); k = len(C); Q = spline(np.concatenate([C[-3:], C, C[:4]]), 6000); Q = Q[(np.linspace(0, k + 6, 6000) >= 3) & (np.linspace(0, k + 6, 6000) < 3 + k)]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([Q, Q[:1]]), axis=0), axis=1))]; t = np.linspace(0, L[-1], n, False); Q = np.stack([np.interp(t, L, np.r_[Q[:, i], Q[0, i]]) for i in (0, 1)], 1); d = (np.arange(n) + n / 2) % n - n / 2; g = np.exp(-(d * L[-1] / n / mem) ** 2); g = np.fft.rfft(g / g.sum()); Q = np.stack([np.fft.irfft(np.fft.rfft(Q[:, i]) * g, n) for i in (0, 1)], 1); return np.roll(Q, -int(np.argmin(Q[:, 1])), 0)
VM = _vong_mieng()
def _bang_mieng():
    X, Z = np.meshgrid(np.arange(-160, 160.1, 1.6), np.arange(1480, 1900.1, 1.6), indexing="ij"); q = np.stack([X.ravel(), Z.ravel()], 1); D = np.concatenate([np.sqrt(((q[i:i + 4000, None] - VM[None]) ** 2).sum(-1).min(1)) for i in range(0, len(q), 4000)]); A, B = VM, np.roll(VM, -1, 0); tr = np.zeros(len(q), bool)
    for a, b in zip(A, B): k = (a[1] > q[:, 1]) != (b[1] > q[:, 1]); tr ^= k & (q[:, 0] < (b[0] - a[0]) * (q[:, 1] - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
    return np.where(tr, -D, D).reshape(X.shape)
BM = _bang_mieng()
def mieng_trum(x, z):
    """Khoang cach co dau toi mep mieng mu tren hinh chieu truoc (am = trong mieng)."""
    i, j = ((np.asarray(x, float) + 160) / 1.6).clip(0, BM.shape[0] - 1.01), ((np.asarray(z, float) - 1480) / 1.6).clip(0, BM.shape[1] - 1.01); a, b = i.astype(int), j.astype(int); u, v = i - a, j - b; return (BM[a, b] * (1 - v) + BM[a, b + 1] * v) * (1 - u) + (BM[a + 1, b] * (1 - v) + BM[a + 1, b + 1] * v) * u


def gau_trum(a): return 1449 + 4 * np.sin(5 * a + .6) + 3 * np.sin(2 * a) + 23 * G(np.degrees((a + math.radians(52) + np.pi) % (2 * np.pi) - np.pi), 26.)          # gau duoi; vong len o vai phai tren nut khan xanh
DAY_T = 5.2          # do day vai
def mat_trum(x, y, z): return nen_trum(x, y, z) - nep_trum(x, y, z)[0]
def mat_trum_t(x, y, z): return nen_trum(x, y, z) - nep_trum(x, y, z, True)[0]
def cao_trum(vox=1.7):
    def f(x, y, z):
        e = nen_trum(x, y, z); d = e - nep_trum(x, y, z)[0]; m = np.where(y < -30, mieng_trum(x, z), 99.); v = np.maximum(d, -(e + DAY_T)); v = -hop_(-v, z - gau_trum(goc_co(x, y)[0]), 3.); v = tru_(v, np.maximum(m, y + 30), 1.5); return hop_(v, np.where(y < -30, np.sqrt(m ** 2 + (d + 2.2) ** 2) - 3.7, 99.), 2.).astype(f4)
    V, Q = boc(f, (-215, -215, 1435), (215, 185, 1875), vox, 5.); o = luoi("Trum_high", V / 1000, Q); P = verts(o); N = normals(o); x, y, z = (P * 1000).T; ngoai = mat_trum(x, y, z) > -2.
    if ((P - (0, -.02, 1.66)) * N)[ngoai].sum() < 0: o.data.flip_normals(); o.data.update()
    for _ in range(2): deform(o, lambda P, N: P + _tb(o, P))
    P = verts(o); x, y, z = (P * 1000).T; m = np.where(y < -30, mieng_trum(x, z), 99.); d = mat_trum(x, y, z); _, g = nep_trum(x, y, z); trong = ss(-2.2, -3.6, d) * ss(1.5, 5, m); b = m < 40; vm = np.arctan2(x + 1, z - 1690) * 95 / 1000; h, c_ = khau((m - 9.5) / 1000, vm, .0062, .6, .0009)
    deform(o, lambda P, N: P + N * ((h * .0007 - .0006 * G(m - 9.5, 2.2)) * b * (1 - trong) + .0007 * fbm(P, 45, 3, seed=9) * (1 - trong))[:, None]); paint(o, "chi_", c_ * b * (1 - trong)); ve_nep(o, g * (1 - trong) - 1.1 * trong); paint(o, "ban_", trong * .3); ve_uv(o, *soi_trum(P * 1000)); lo = luoi_trum(); mon(o); o.data.materials.append(vl_trum()); paint(o, "trong_", trong); return o, lo


def soi_trum(P):
    """Toa do soi vai (met) cho mu trum tu diem P (mm): moi nua dau trai rieng tu ben tai, hai nua doi xung qua giua sau, nen khong co vach noi nhu khi chieu hop."""
    x, y, z = np.abs(P[:, 0]), P[:, 1] + 28, (P[:, 2] - 1700).clip(0); r = np.sqrt(x * x + y * y + z * z) + 1e-6; h = np.hypot(y, z) + 1e-6; q = np.arccos((x / r).clip(-1, 1)) * .118 / h; return q * y, q * z + (P[:, 2] - 1700).clip(None, 0) / 1000


def _tia_trum(a, ro):
    """Dia (goc a, ban kinh ro) -> goc tia va huong tia ngang / cheo: ro < 90 do la chom so, lon hon la tut doc truc co."""
    q = np.minimum(ro, np.pi / 2); zc = 1700 - np.maximum(ro - np.pi / 2, 0) * 105; k = ss(1700, 1560, zc); c = np.stack([0 * zc, -28 + (YT + 28) * k, zc], -1); return c, np.stack([np.sin(q) * np.sin(a), -np.sin(q) * np.cos(a), np.cos(q)], -1)


def _cham(f, C, D, muc=0., xa=330.):
    """Diem ngoai cung tren tia C + t D ma f = muc."""
    t = np.linspace(xa, 20, 90); F_ = np.stack([f(*(C + D * k).T) for k in t], 1) - muc; i = (F_ <= 0).argmax(1).clip(1); a, b = t[i - 1], t[i]
    for _ in range(14): k = (a + b) / 2; v = f(*(C + D * k[:, None]).T) - muc <= 0; b = np.where(v, k, b); a = np.where(v, a, k)
    return C + D * b[:, None]


def _dia(P):
    """Nguoc cua _tia_trum cho diem P: -> toa do phang (qx, qy) tren dia."""
    z = P[:, 2]; k = ss(1700, 1560, z); yc = -28 + (YT + 28) * k; a = np.arctan2(P[:, 0], -(P[:, 1] - yc)); ro = np.where(z < 1700, np.pi / 2 + (1700 - z) / 105, np.arccos(((z - 1700) / np.sqrt(P[:, 0] ** 2 + (P[:, 1] + 28) ** 2 + (z - 1700) ** 2)).clip(-1, 1))); return np.stack([ro * np.sin(a), -ro * np.cos(a)], 1)


def _ep_trong(V0, I, muc=-.8, lan=24):
    """Vo trong thua hang: day tung dinh vao cho toi khi day cung noi hai hang khong con phinh qua vo ngoai (co mu lom o z 1540-1570)."""
    X = np.concatenate([V0[None], np.stack(I)]); u = np.array([.15, .35, .5, .65, .85])[:, None, None, None]; gr = lambda q: nm(np.stack([nen_trum(*(q + np.eye(3)[i] * 1.5).T) - nen_trum(*(q - np.eye(3)[i] * 1.5).T) for i in range(3)], -1))
    for _ in range(lan):
        G_ = gr(X.reshape(-1, 3)).reshape(X.shape); q = X[:-1] * (1 - u) + X[1:] * u; q2 = (q + np.roll(q, -1, 2)) / 2; e = np.maximum(nen_trum(*np.moveaxis(q, -1, 0)), nen_trum(*np.moveaxis(q2, -1, 0))) - muc; e = np.maximum(e, np.roll(e, 1, 2)).max(0).clip(0); h = np.zeros(X.shape[:2]); h[:-1] = e; h[1:] = np.maximum(h[1:], e); h[0] = 0; X = X - G_ * (h * .55)[..., None]
    return list(X[1:])


def luoi_trum(cot=80, ngoai=27, trong=6):
    """Ban thap: luoi 4 canh chay song song mieng mu, tu gau ngoai -> mep mieng -> gau trong, nen vien mieng va dinh dau tron deu."""
    n = len(VM); L = VM[(np.arange(cot) * n / cot).astype(int)]; T = np.roll(VM, -4, 0) - np.roll(VM, 4, 0); T = nm(T)[(np.arange(cot) * n / cot).astype(int)]; N2 = np.stack([T[:, 1], -T[:, 0]], 1); N2 = N2 * np.sign((N2 * (L - (0, 1690))).sum(1).mean()); mieng = lambda f, m, muc: _cham(f, np.c_[(L + N2 * m)[:, 0], np.zeros(cot), (L + N2 * m)[:, 1]], np.tile((0., -1., 0.), (cot, 1)), muc)
    c0 = np.array([0, -(np.pi / 2 + 10 / 105)])
    def day(m, f, muc, so, bo, co_=.45):          # co_: them hang o co
        P0 = _dia(mieng(f, m, muc)); h = nm(P0 - c0); s = np.linspace(0, 6, 1200)[:, None, None]; Q = c0 + s * h; a = np.arctan2(Q[..., 0], -Q[..., 1]); R = np.pi / 2 + (1700 - gau_trum(a) - bo) / 105; i = (np.hypot(Q[..., 0], Q[..., 1]) > R).argmax(0); P1 = Q[i, np.arange(cot)]
        k = np.linspace(0, 1, 60); X = np.stack([_cham(nen_trum, *_tia_trum(np.arctan2(q[:, 0], -q[:, 1]), np.hypot(q[:, 0], q[:, 1])), muc) for q in (P0 + (P1 - P0) * t for t in k)]); dv = nm(np.diff(X, axis=0)); cong = np.arccos((dv[1:] * dv[:-1]).sum(-1).clip(-1, 1)); cong = np.concatenate([cong[:1], (cong[1:] + cong[:-1]) / 2, cong[-1:]]); d = np.linalg.norm(np.diff(X, axis=0), axis=-1) * (1 + co_ * ss(1625, 1590, (X[1:, :, 2] + X[:-1, :, 2]) / 2)) + 70 * cong; d = np.r_[np.zeros((1, cot)), np.cumsum(d, 0)]; d /= d[-1:]; d = np.stack([np.convolve(np.pad(r, 6, mode="wrap"), np.hanning(15)[1:-1] / np.hanning(15).sum(), "valid") for r in d])
        t = np.linspace(0, 1, so); K = np.stack([np.interp(t, d[:, j], k) for j in range(cot)], 1); return [_cham(f, *_tia_trum(np.arctan2(q[:, 0], -q[:, 1]), np.hypot(q[:, 0], q[:, 1])), muc) for q in (P0 + (P1 - P0) * r[:, None] for r in K)]
    A = day(7., mat_trum_t, 0., ngoai, .3); B = mieng(mat_trum, 0., -2.2); E = nm(mieng(mat_trum, 1.5, -2.2) - mieng(mat_trum, -1.5, -2.2)); e = 1.; Nn = nm(np.stack([mat_trum(*(B + np.eye(3)[i] * e).T) - mat_trum(*(B - np.eye(3)[i] * e).T) for i in range(3)], 1)); Nn = nm(Nn - E * (Nn * E).sum(1)[:, None]); V = [B + 3.75 * (E * math.cos(b) + Nn * math.sin(b)) for b in np.radians((72, 125, 180, 240))]; I = _ep_trong(V[-1], day(8., nen_trum, -DAY_T, trong, .3, 1.5))
    X = np.stack(A[::-1] + V + I); m = len(X); i, j = np.meshgrid(np.arange(m), np.arange(cot), indexing="ij"); i, j = i.ravel(), j.ravel(); p, q = (i + 1) % m, (j + 1) % cot; F = np.stack([i * cot + j, i * cot + q, p * cot + q, p * cot + j], 1); o = luoi("HH_mu_trum", X.reshape(-1, 3) / 1000, F)
    k = i < ngoai - 1; c = X.reshape(-1, 3)[F[k]]; N_ = np.cross(c[:, 1] - c[:, 0], c[:, 3] - c[:, 0])
    if (N_ * (c.mean(1) - (0, -20, 1640))).sum() < 0: o.data.flip_normals(); o.data.update()
    paint(o, "mat_", np.repeat(np.arange(m) < ngoai + 4, cot) * 1.); return o, (m, cot, ngoai)


def uv_trum(o, co):
    """Trai mu trum nhu ban may: cat doc duoi cam, tach long trong."""
    m, cot, ngoai = co; me = o.data; E = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", E); E = np.sort(E.reshape(-1, 2), 1); i, j = E // cot, E % cot; vong = (i[:, 0] == i[:, 1]) & np.isin(i[:, 0], (ngoai + 3, m - 1)); doc = (j == 0).all(1); dinh = (j == cot // 2).all(1) & (i.max(1) <= ngoai - 1) & (i.min(1) >= 0) & False; me.edges.foreach_set("use_seam", vong | doc | dinh); return mo_uv(o)


def trong_so_trum(o):
    """Mu trum: so theo head, co theo neck_02 / neck_01, vat phu vai theo spine_05."""
    P = verts(o); z = P[:, 2] + .5 * (P[:, 1] + .02) * (P[:, 1] < 0); a, b, c = ss(1.500, 1.558, z), ss(1.540, 1.598, z), ss(1.578, 1.645, z); return set_weights(o, ["spine_05", "neck_01", "neck_02", "head"], np.stack([1 - a, a * (1 - b), a * b * (1 - c), a * b * c], 1))


def vl_trum():
    """Vai choang + long mu toi."""
    m = vai_choang("VaiTrum", gau=None, xo=.45, ban=.12); t = m.node_tree; p = next(x for x in t.nodes if x.type == "BSDF_PRINCIPLED"); n = Nut.__new__(Nut); n.m, n.t = m, t; a = n.attr("trong_"); c = p.inputs["Base Color"].links[0].from_socket; n.put(p.inputs["Base Color"], n.mix(c, n.mix(c, (.075, .070, .066), 1., "MULTIPLY"), a)); return m


# ================================================================== 5. nuong va luu
def lay_uv(o): u = np.empty(len(o.data.loops) * 2, f4); o.data.uv_layers.active.data.foreach_get("uv", u); return u.reshape(-1, 2).astype(float)
def dat_uv(o, u): (o.data.uv_layers.active or o.data.uv_layers.new(name="UVMap")).data.foreach_set("uv", np.asarray(u, f4).ravel())
def thuoc(o, ten, kieu="INT"): a = o.data.attributes[ten]; v = np.empty(len(a.data), np.int32 if kieu == "INT" else f4); a.data.foreach_get("value", v); return v


def mo_uv(o, cach="MINIMUM_STRETCH"):
    """Mo UV khong cat them duong nao (mat na co san vien ho)."""
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    try: bpy.ops.uv.unwrap(method=cach, margin=.002)
    except TypeError: bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.002)
    bpy.ops.object.mode_set(mode="OBJECT"); return o


def uv_met(o, k=1., trong=.5):
    """Dua UV ve ti le met * k; mat trong cua tam giap (mat_ = 0) nhan them `trong`."""
    me = o.data; u = lay_uv(o); P = verts(o); st = np.empty(len(me.polygons), np.int32); tt = st.copy(); me.polygons.foreach_get("loop_start", st); me.polygons.foreach_get("loop_total", tt); vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi); a3 = np.empty(len(me.polygons), f4); me.polygons.foreach_get("area", a3)
    f = np.repeat(np.arange(len(st)), tt); nx = np.arange(len(vi)) + 1; nx[st + tt - 1] = st; ua = np.abs(np.bincount(f, u[:, 0] * u[nx, 1] - u[nx, 0] * u[:, 1])) / 2; u = u * math.sqrt(a3.sum() / max(ua.sum(), 1e-12)) * k; a = me.color_attributes.get("mat_")
    if a: c = np.empty(len(P) * 4, f4); a.data.foreach_get("color", c); w = c[::4][vi] < .5; w = np.bincount(f, w) == tt; u[w[f]] *= trong
    dat_uv(o, u); return o


def nuong_nhieu(ten, nhom, size, cage=.005, cach=2.5, margin=.003, ao=48):
    """nhom: [(ten vat cuoi, [thap], [cao], ti le UV)]: moi nhom dat cach xa nhau khi nuong, chung mot tam anh. -> {ten vat cuoi: vat}"""
    L, H, TEN = [], [], []
    for i, (cuoi, lo, hi, k) in enumerate(nhom):
        if cuoi not in TEN: TEN.append(cuoi)
        for o in lo:
            uv_met(o, k); n = len(o.data.vertices); [o.data.attributes.new(a, t, "POINT") for a, t in (("lech_", "FLOAT"), ("phan_", "INT"))]; o.data.attributes["lech_"].data.foreach_set("value", np.full(n, i * cach, f4)); o.data.attributes["phan_"].data.foreach_set("value", np.full(n, TEN.index(cuoi), np.int32)); deform(o, lambda P, N: P + (i * cach, 0, 0)); L.append(o)
        for o in hi: o.location.x += i * cach; H.append(o)
    lo = join(L, ten); bpy.context.view_layer.update(); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=margin, rotate=True); bpy.ops.object.mode_set(mode="OBJECT"); u = lay_uv(lo); print(ten, "UV", u.min(0).round(3), u.max(0).round(3)); bake(lo, H, ten, size, cage, ao=ao)
    x = thuoc(lo, "lech_", "FLOAT"); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); R = {}
    for j, c in enumerate(TEN):
        o = copy(lo, c); o.data.name = c; g = thuoc(o, "phan_"); cat_dinh(o, g != j); [o.data.attributes.remove(o.data.attributes[a]) for a in ("lech_", "phan_")]; [o.vertex_groups.remove(v) for v in list(o.vertex_groups) if not any(e.group == v.index and e.weight > 0 for q in o.data.vertices for e in q.groups)]; R[c] = o
    bpy.data.objects.remove(lo); return R


def nhom_mat(vox=.55):
    """Mat + nhan cau + mu lot, ban cao va ban thap da gan xuong head."""
    da_, L, E = cao_mat(vox); lo = lowpoly(da_, 6200, "Mat"); q = FV(verts(lo)); a = np.abs(q[:, 0]) - MATC[0]; R2 = np.sqrt(a ** 2 + (q[:, 1] - MATC[1]) ** 2 + q[:, 2] ** 2); cat_dinh(lo, (R2 < RM - .22) & (np.abs(a + .8) < 13.2) & (q[:, 1] > -11.5)); mo_uv(lo); K, kl = cao_lot(); unwrap(kl, 66, .003); e = [nhan_cau(s, True) for s in (1, -1)]
    for o in (lo, kl, *e): rigid(o, "head")
    return [("HH_mat", [lo], [da_, L], 1.05), ("HH_mat", e[:1], E[:1], 1.5), ("HH_mat", e[1:], E[1:], 1.5), ("HH_mat", [kl], [K], .30)]


def nhom_mu():
    C = cao_mu(); C.update(cao_co()); TL_ = dict(so=.92, gay=1.0, tran=1.1, cam=1.15, num=1.3, lot=.24, kinh=1.25, chot=1.1, day=1.1, day2=1., nut=1., khan=.78, xich=.85); G_ = []
    for k, (lo, hi) in C.items():
        if k not in ("khan", "xich"): [rigid(o, "visor" if k in ("kinh", "chot") else "head") for o in lo]
        G_.append((("HH_kinh_mu" if k in ("kinh", "chot") else "HH_co" if k in ("khan", "xich") else "HH_mu"), lo, hi, TL_[k]))
    return G_


def xem_cuoi(O):
    """Anh kiem tra ban cuoi (da nuong)."""
    co = [O[k] for k in ("HH_mu", "HH_kinh_mu", "HH_mat", "HH_co")]; kh = dict(the="goc", px=700, theo="head"); xem_mu(co, "c"); shoot("_dau_c_g", center=(0, -.1, 1.655), width=.17, dir=(0, -1, 0), only=co, **kh); shoot("_dau_c_h", center=(.01, -.1, 1.655), width=.17, dir=(.5, -1, 0), only=co, **kh)


if "mat" in XEM and "mu" not in XEM:
    da_, L, E = cao_mat(.7 if NHO else .55); print("dinh da", len(da_.data.vertices), "long", len(L.data.vertices), "%.0fs" % (time.time() - T0)); xem_mat([da_, L, *E], "mat")
if XEM - {"mat"}:
    C, hi, lo, L = {}, [], [], []
    if "mu" in XEM: C.update(cao_mu())
    if "co" in XEM or "trum" in XEM: C.update(cao_co())
    for l, h in C.values(): lo += l; hi += h
    print({k: (sum(tris(o) for o in l), sum(tris(o) for o in h)) for k, (l, h) in C.items()}, "%.0fs" % (time.time() - T0))
    if "mat" in XEM: da_, L, E = cao_mat(.8); K, kl = cao_lot(1.3); hi += [da_, L, *E, K]; lo += [kl]
    if "trum" in XEM: T_, (tl, _) = cao_trum(2.0); hi.append(T_); lo.append(tl); print("trum", tris(T_), tris(tl))
    xem_mu(lo if "thap" in CO else hi, "mu" if "mu" in XEM else "tr")


if not XEM:
    k = 512 if NHO else 2048; O = {}
    if "bomat" not in CO: O.update(nuong_nhieu("mat", nhom_mat(.8 if NHO else .5), k // 2, .004))
    if "bomu" not in CO: O.update(nuong_nhieu("dau", nhom_mu(), k, .005))
    if "botrum" not in CO:
        T_, (tl, co_) = cao_trum(2. if NHO else 1.6); uv_trum(tl, co_); trong_so_trum(tl); O.update(nuong_nhieu("mu_trum", [("HH_mu_trum", [tl], [T_], 1.)], k // 2, .014))
    for o in [o for o in bpy.context.scene.objects if o.type == "MESH" and o not in O.values()]: bpy.data.objects.remove(o)
    print({n: tris(o) for n, o in O.items()}, "%.0fs" % (time.time() - T0))
    if len(O) == 5:
        O["HH_mu_trum"].hide_render = O["HH_mu_trum"].hide_viewport = True; finish("dau", [O[n] for n in ("HH_mu", "HH_kinh_mu", "HH_mat", "HH_co", "HH_mu_trum")], 22000)
