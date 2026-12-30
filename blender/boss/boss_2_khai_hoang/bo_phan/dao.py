from kim_loai import *
import kim_loai as KL
"""Hai dai dao gothic cham vang cua Khai Hoang (ben TRAI = +X; dao phai doi xung nhung me khac, co mot vet khuyet sau).
Luoi dao: ve o toa do (a, b) = doc truc luoi / ngang truc (met, gan nhu khong meo) roi nuong. Chan dao: nan bang Khoi theo net do tren ref/chinh.png. Chuoi va nui: be mat tron xoay.
Tham so: --nhanh (chi dung ban cao, khong nuong), --xem (chup lai file da luu), --nho (nuong thu 512), --anh=ten,ten."""
NHANH, XEM, NHO = ("--" + k in sys.argv for k in ("nhanh", "xem", "nho"))
RES = 1100 if NHANH or NHO else 1900                      # diem anh / met cua tranh luoi dao
lp = lambda a, b, t: np.asarray(a, F4) * (1 - np.asarray(t, F4)[..., None]) + np.asarray(b, F4) * np.asarray(t, F4)[..., None]
pf = lambda q, p=.5: np.clip(1 - q * q, 0, None) ** p


# ================================================================== 1. o ve phang va nhieu (hang 0 = duoi cung)
class Mat:
    """O ve (x0, y0)-(x1, y1), res diem anh / met."""
    def __init__(s, x0, y0, x1, y1, res):
        s.x0, s.y0, s.res = x0, y0, res; s.w, s.h = int(round((x1 - x0) * res)), int(round((y1 - y0) * res)); s.x1, s.y1 = x0 + s.w / res, y0 + s.h / res; s.sh = (s.h, s.w)
        s.x = (x0 + (np.arange(s.w, dtype=F4) + .5) / res)[None]; s.y = (y0 + (np.arange(s.h, dtype=F4) + .5) / res)[:, None]

    def zeros(s, v=0.): return np.full(s.sh, v, F4)

    def win(s, x0, y0, x1, y1):
        a, b = max(int((x0 - s.x0) * s.res) - 1, 0), min(int((x1 - s.x0) * s.res) + 2, s.w); c, d = max(int((y0 - s.y0) * s.res) - 1, 0), min(int((y1 - s.y0) * s.res) + 2, s.h); return (slice(c, max(d, c)), slice(a, max(b, a)))

    def lay(s, A, x, y):
        """Noi suy hai chieu A tai (x, y)."""
        u = np.clip((np.asarray(x) - s.x0) * s.res - .5, 0, s.w - 1.001); v = np.clip((np.asarray(y) - s.y0) * s.res - .5, 0, s.h - 1.001); i, j = v.astype(int), u.astype(int); a, b = v - i, u - j
        return (A[i, j] * (1 - a) + A[i + 1, j] * a) * (1 - b) + (A[i, j + 1] * (1 - a) + A[i + 1, j + 1] * a) * b

    def tho(s, fn, k=5):
        """Tinh fn(P (n, 2)) tren luoi thua k lan roi noi suy ra ca o."""
        h, w = s.h // k + 2, s.w // k + 2; X, Y = np.meshgrid(np.linspace(s.x0, s.x1, w), np.linspace(s.y0, s.y1, h)); A = np.asarray(fn(np.stack([X.ravel(), Y.ravel()], -1)), float).reshape(h, w)
        i, j = np.linspace(0, h - 1.0001, s.h), np.linspace(0, w - 1.0001, s.w); a, b = i.astype(int), j.astype(int); u, v = (i - a)[:, None], (j - b)[None]; B = A[a] * (1 - u) + A[a + 1] * u; return (B[:, b] * (1 - v) + B[:, b + 1] * v).astype(F4)


def mo(A, sig):
    """Lam mo Gauss, sig tinh bang diem anh."""
    A = np.asarray(A, F4)
    for ax in (0, 1):
        r = int(min(3 * sig + 1, A.shape[ax] - 1)); k = np.exp(-.5 * (np.arange(-r, r + 1) / sig) ** 2); k /= k.sum(); n = A.shape[ax] + 2 * r; pad = [(0, 0), (0, 0)]; pad[ax] = (r, r); B = np.pad(A, pad, mode="edge")
        sh = [1, 1]; m = n + 2 * r; sh[ax] = m // 2 + 1; B = np.fft.irfft(np.fft.rfft(B, m, axis=ax) * np.fft.rfft(k, m).reshape(sh), m, axis=ax); sl = [slice(None)] * 2; sl[ax] = slice(2 * r, 2 * r + A.shape[ax]); A = B[tuple(sl)].astype(F4)
    return A


def vn(sh, cx, cy, seed):
    g = np.random.default_rng(seed); a = g.uniform(-1, 1, (int(sh[0] / cy) + 4, int(sh[1] / cx) + 4)).astype(F4)

    def w(n, c): t = np.arange(n) / c; i = t.astype(int); f = (t - i).astype(F4); return i, np.stack([-.5 * f + f * f - .5 * f ** 3, 1 - 2.5 * f * f + 1.5 * f ** 3, .5 * f + 2 * f * f - 1.5 * f ** 3, -.5 * f * f + .5 * f ** 3])
    i, u = w(sh[0], cy); j, v = w(sh[1], cx); b = sum(a[i + k] * u[k][:, None] for k in range(4)); return sum(b[:, j + k] * v[k][None] for k in range(4)) * 1.4


def fb(sh, c, octv=4, gain=.55, seed=0, ty=1.):
    """Nhieu nhieu tang -1..1, o rong c diem anh (cao c * ty)."""
    r, a, s = 0, 1, 0
    for k in range(octv):
        if min(c, c * ty) / 2 ** k < 1.05 and k: break
        r = r + a * vn(sh, max(c / 2 ** k, 1.05), max(c * ty / 2 ** k, 1.05), seed * 31 + k); s += a; a *= gain
    return (r / s).astype(F4)


def quet(M, C, r):
    """Net qua duong gay C (n, 2), ban kinh r (so hoac day theo t). -> cua so, q = khoang cach / ban kinh (>= 0)."""
    C = np.asarray(C, float); n = len(C); r = np.atleast_1d(np.asarray(r, float)); R = np.maximum(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), r) if len(r) > 1 else np.full(n, r[0]), 1e-5); e = R.max() * 1.6; W = M.win(C[:, 0].min() - e, C[:, 1].min() - e, C[:, 0].max() + e, C[:, 1].max() + e); q = np.full((W[0].stop - W[0].start, W[1].stop - W[1].start), 9., F4)
    if not q.size: return W, q
    X, Y = M.x[:, W[1]], M.y[W[0]]
    for i in range(n - 1):
        a, b = C[i], C[i + 1]; d = b - a; g = max(R[i], R[i + 1]) * 1.6; w = M.win(min(a[0], b[0]) - g, min(a[1], b[1]) - g, max(a[0], b[0]) + g, max(a[1], b[1]) + g); w = tuple(slice(max(u.start - v.start, 0), max(u.stop - v.start, 0)) for u, v in zip(w, W))
        x, y = X[:, w[1]] - a[0], Y[w[0]] - a[1]; u = np.clip((x * d[0] + y * d[1]) / (d @ d + 1e-18), 0, 1); q[w] = np.minimum(q[w], np.hypot(x - u * d[0], y - u * d[1]) / (R[i] + (R[i + 1] - R[i]) * u))
    return W, q


def xuoc(M, k, rnd, lo, hi, day, goc=None):
    """k vet xuoc manh ngau nhien -> 0..1."""
    A = M.zeros()
    for _ in range(int(k)):
        c = np.array((rnd.uniform(M.x0, M.x1), rnd.uniform(M.y0, M.y1))); a = rnd.uniform(0, np.pi) if goc is None else rnd.normal(*goc); l = rnd.uniform(lo, hi) / 2; d = np.array((np.cos(a), np.sin(a))) * l; e = np.array((-d[1], d[0])) * rnd.uniform(-.10, .10)
        W, q = quet(M, spline([c - d, c + e, c + d], 9), [day * .3, day * rnd.uniform(.6, 1.2), day * .2]); A[W] = np.maximum(A[W], pf(q, 1.) * rnd.uniform(.35, 1))
    return A


# ================================================================== 2. hinh luoi dao: do tren ref/front.png (trung binh hai dao), (x, z) ben trai boss
SONG_ = [(1.318, 1.950), (1.345, 2.08), (1.395, 2.26), (1.437, 2.355), (1.487, 2.48), (1.535, 2.62), (1.575, 2.76), (1.605, 2.90), (1.628, 3.05), (1.640, 3.22), (1.634, 3.40), (1.607, 3.575), (1.57, 3.72)]
SAC_ = [(1.553, 1.822), (1.576, 1.882), (1.605, 1.955), (1.655, 2.08), (1.715, 2.25), (1.775, 2.40), (1.835, 2.56), (1.885, 2.71), (1.935, 2.885), (1.970, 3.065), (1.982, 3.20), (1.972, 3.32), (1.945, 3.43), (1.918, 3.515), (1.862, 3.592), (1.785, 3.654), (1.69, 3.698), (1.57, 3.72)]
WB, WS = .050, .0125                                      # be rong vat sac, vat song


def deu(C, n):
    C = np.asarray(C, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; q = np.linspace(0, s[-1], n); return np.stack([np.interp(q, s, C[:, i]) for i in range(C.shape[1])], -1)


def kc(P, C, lo=60000):
    """Khoang cach tu P (n, 2) toi duong gay C."""
    P = np.asarray(P, float); A, D = C[:-1], np.diff(C, axis=0); L = (D * D).sum(1) + 1e-18; r = np.empty(len(P))
    for i in range(0, len(P), lo):
        p = P[i:i + lo]; best = np.full(len(p), 9e9)
        for a, d, l in zip(A, D, L): q = p - a; t = np.clip(q @ d / l, 0, 1); q = q - t[:, None] * d; best = np.minimum(best, np.einsum("ij,ij->i", q, q))
        r[i:i + lo] = np.sqrt(best)
    return r


def phap2(C):
    """Phap tuyen ben trai cua duong C (di len) = huong -x cho duong di len."""
    T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12; return np.stack([-T[:, 1], T[:, 0]], -1)


NQ = 1601; S0 = deu(spline(SONG_, 900), NQ); E0 = deu(spline(SAC_, 900), NQ); LS, LE = (np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in (S0, E0))
C2 = E0 + phap2(E0) * WB; C1 = S0 - phap2(S0) * WS          # chan vat sac, chan vat song
_i = int(np.argmax((kc(C2, S0[::8]) < WS * 1.02) & (np.arange(NQ) > NQ // 2))); JP = C2[_i]; QJ = _i / (NQ - 1); Q1J = int(np.argmin(np.linalg.norm(C1 - JP, axis=1))) / (NQ - 1)
QQ = np.linspace(0, 1, NQ); tai = lambda C, q: np.stack([np.interp(q, QQ, C[:, i]) for i in (0, 1)], -1)
# truc luoi: da thuc bac ba x(z) qua giua ban; a = dai cung, b = lech ngang (duong = ve phia luoi sac)
_z = np.array([1.93, 2.26, 2.48, 2.76, 3.05, 3.22, 3.5, 3.75]); _x = np.array([1.455, 1.557, 1.646, 1.737, 1.796, 1.808, 1.782, 1.715]); _c = np.polyfit(_z, _x, 4); _u = np.linspace(1.72, 3.95, 4001); TR = np.stack([np.polyval(_c, _u), _u], -1); TR_A = np.r_[0, np.cumsum(np.linalg.norm(np.diff(TR, axis=0), axis=1))]; TR_N = -phap2(TR)


def ab(P):
    """(x, z) -> (a, b)."""
    P = np.asarray(P, float); sh = P.shape; P = P.reshape(-1, 2); z = P[:, 1].copy()
    for _ in range(12):                                   # tim chan duong vuong goc tren truc bang Newton
        x = np.polyval(_c, z); g = np.polyval(np.polyder(_c), z); z = z + ((P[:, 0] - x) * g + (P[:, 1] - z)) / (1 + g * g)
    x = np.polyval(_c, z); g = np.polyval(np.polyder(_c), z); k = np.sqrt(1 + g * g); return np.stack([np.interp(z, _u, TR_A), ((P[:, 0] - x) - (P[:, 1] - z) * g) / k], -1).reshape(sh)


def xz(Q): Q = np.asarray(Q, float); return np.stack([np.interp(Q[..., 0], TR_A, TR[:, i]) + Q[..., 1] * np.interp(Q[..., 0], TR_A, TR_N[:, i]) for i in (0, 1)], -1)


EA, SA, C2A, C1A = ab(E0), ab(S0), ab(C2), ab(C1); A_MUI = float(EA[-1, 0]); A_TAM = float(ab([(1.689, 2.68)])[0, 0])
_a = np.linspace(TR_A[0], A_MUI, 400); _m = .5 * (np.interp(_a, C2A[:_i, 0], C2A[:_i, 1]) + np.interp(_a, C1A[:, 0], C1A[:, 1])); GIUA = lambda a: np.interp(a, _a, _m)          # duong giua nen den
O_ = dict(x0=float(min(EA[0, 0], SA[0, 0])) - .02, y0=float(min(SA[:, 1].min(), C1A[:, 1].min())) - .02, x1=A_MUI + .02, y1=float(EA[:, 1].max()) + .02)


# me luoi: (cao do z hoac -q, sau, rong ben duoi, rong ben tren)
ME = {"l": [(3.405, .021, .010, .030), (3.355, .015, .016, .012), (3.322, .008, .010, .010), (2.665, .017, .034, .006), (3.02, .005, .008, .010), (2.36, .006, .007, .012), (2.16, .004, .006, .008), (-.915, .008, .010, .012), (-.955, .005, .008, .006)],
      "r": [(2.905, .041, .019, .015), (2.945, .009, .016, .012), (3.345, .017, .024, .010), (3.30, .008, .010, .012), (2.47, .010, .008, .022), (2.21, .005, .008, .008), (3.12, .004, .007, .007), (-.862, .012, .010, .016), (-.930, .006, .008, .010)]}
ME_S = {"l": [(3.235, .009, .030, .010), (2.60, .004, .010, .008)], "r": [(2.98, .007, .012, .024), (3.40, .005, .010, .010)]}


def me(C, L, ds, seed, nho=48):
    """Do sau me tren tung diem cua duong C (NQ), va danh sach q can giu dinh cho ban thap."""
    s = QQ * L; d = np.zeros(NQ); giu = []; g = np.random.default_rng(seed); j = lambda f, k: fbm(np.stack([s, s * 0, s * 0 + seed], -1), f, 3, seed=seed + k)
    for z, sau, wl, wr in ds:
        q = -z if z < 0 else np.interp(z, C[:int(NQ * .80), 1], QQ[:int(NQ * .80)]); u = s - q * L; w = np.where(u < 0, wl, wr); v = np.clip(1 - np.abs(u) / w, 0, 1); d = np.maximum(d, sau * v ** .85 * (1 + .30 * j(160, 1) * (v < .95)) * (v > 0))
        if sau >= .0075: giu += [q - wl / L, q - .45 * wl / L, q, q + .45 * wr / L, q + wr / L] if sau > .014 else [q - wl / L, q, q + wr / L]
    for _ in range(nho): q = g.uniform(.10, .985); w = g.uniform(.0025, .006); d = np.maximum(d, g.uniform(.0008, .0030) * np.clip(1 - np.abs(s - q * L) / w, 0, 1))
    return d + .0006 * (j(45, 2) + 1), giu


def day_dao(P, de0=None, ds0=None, de=None):
    """Nua be day tai (x, z): than, vat sac, vat song (doc theo khoang cach that toi hai mep)."""
    sh = P.shape[:-1]; Q = P.reshape(-1, 2); de0 = kc(Q, E0[::6]) if de0 is None else de0; ds0 = kc(Q, S0[::6]) if ds0 is None else ds0; z = Q[:, 1]; T0 = np.interp(z, (1.8, 2.3, 3.2, 3.72), (.0180, .0178, .0155, .0120)); T1 = T0 * .80; k = np.clip(ds0 / np.maximum(ds0 + de0 - WB, 1e-4), 0, 1); than = T0 + (T1 - T0) * k
    vat = np.where(de0 < .008, .0013 + de0 * .36, .0042 + (T1 - .0011 - .0042) * np.clip((de0 - .008) / (WB - .008), 0, 1) ** .95); vat = np.where(de0 >= WB, 9, vat); song = np.where(ds0 < WS, T0 - .0068 * (1 - ds0 / WS), 9); h = np.minimum(np.minimum(than, vat), song)
    if de is not None: h = h - .45 * np.clip(h - .0013, 0, 1) * np.exp(-de / .0035) * ss(.0015, .006, de0 - de)          # me mieng: mong dan quanh vet khuyet
    return h.reshape(sh)


# ================================================================== 3. hoa van cham vang: tung net to lai theo hai dao trong ref/chinh.png (anh da duoi thang theo truc luoi), moi dao mot ban rieng
A_VE = A_TAM + .070                                       # tam o xoan tren truc luoi
# (net: cac diem (a, b) met tren tranh; be rong nhan). a = doc luoi (duong = ve mui), b = ngang (duong = ve luoi sac)
VE = {
    "l": dict(tam=.145, giua=((-.45, -.095), (-.30, -.093), (.14, -.074), (.50, -.038), (.80, .008), (.95, .035)), net=[
        # vong long nhau, ho o hai dau, chum vao hai nut
        ([(.302, -.034), (.287, .000), (.252, .025), (.212, .034)], 1.05), ([(-.006, -.034), (.018, .010), (.073, .030), (.140, .037), (.178, .034)], .95), ([(.286, -.033), (.264, -.007), (.220, .009), (.150, .016), (.080, .012), (.036, -.005), (.011, -.036), (.004, -.062)], 1.15),
        ([(.278, -.041), (.245, -.017), (.187, -.003), (.123, -.004), (.071, -.012), (.032, -.033), (.017, -.064)], .85), ([(.266, -.050), (.223, -.032), (.165, -.024), (.106, -.028), (.056, -.044), (.030, -.072)], 1.1), ([(.232, -.056), (.186, -.043), (.140, -.042), (.095, -.050), (.062, -.066)], .8),
        ([(-.003, -.112), (.008, -.145), (.038, -.171), (.082, -.186), (.137, -.187), (.195, -.173), (.236, -.149)], 1.0), ([(.002, -.102), (.016, -.131), (.052, -.159), (.103, -.173), (.158, -.169), (.215, -.151), (.247, -.127), (.268, -.094)], 1.2), ([(.010, -.099), (.038, -.124), (.081, -.146), (.138, -.152), (.188, -.143), (.224, -.122), (.246, -.092)], .85),
        ([(.024, -.097), (.052, -.117), (.095, -.132), (.145, -.132), (.188, -.121), (.216, -.099)], 1.0), ([(.206, -.082), (.182, -.105), (.143, -.115), (.100, -.111), (.068, -.096)], .75),
        # la cong canh hai nut
        ([(-.088, .002), (-.090, -.022), (-.070, -.052), (-.032, -.082)], 1.35), ([(-.026, .002), (-.036, -.024), (-.029, -.052), (-.008, -.080)], 1.1), ([(-.098, -.182), (-.088, -.152), (-.056, -.122), (-.024, -.102)], 1.4), ([(-.044, -.178), (-.057, -.156), (-.050, -.128), (-.018, -.104)], 1.15), ([(-.018, -.176), (-.031, -.150), (-.021, -.122), (.000, -.103)], .95),
        ([(.291, -.052), (.313, -.014), (.327, .020), (.322, .054)], 1.9), ([(.296, -.050), (.348, -.018), (.381, .018), (.396, .052)], 1.5), ([(.360, -.012), (.376, .012), (.378, .040)], .9), ([(.294, -.086), (.306, -.118), (.297, -.160)], 1.5), ([(.300, -.082), (.332, -.105), (.346, -.134), (.344, -.166)], 1.8), ([(.306, -.080), (.366, -.104), (.412, -.127), (.441, -.150)], 1.25),
        # quat tren
        ([(.292, -.046), (.350, -.029), (.400, .005), (.462, .061)], 1.05), ([(.292, -.050), (.372, -.031), (.437, -.003), (.500, .030), (.570, .083)], .95), ([(.292, -.054), (.400, -.032), (.500, .005), (.600, .052), (.686, .092), (.738, .104)], 1.05), ([(.290, -.058), (.420, -.043), (.550, -.010), (.700, .021), (.800, .049), (.886, .073)], .9),
        ([(.290, -.063), (.450, -.052), (.600, -.036), (.720, -.021), (.800, -.013), (.842, -.010), (.886, .006)], 1.1), ([(.290, -.068), (.450, -.070), (.600, -.071), (.720, -.068), (.800, -.073), (.866, -.086)], 1.0), ([(.290, -.073), (.420, -.086), (.550, -.101), (.664, -.116)], .85), ([(.290, -.078), (.400, -.101), (.480, -.124), (.566, -.146)], 1.1), ([(.330, -.062), (.430, -.060), (.520, -.052)], .7),
        ([(.462, .061), (.487, .032), (.508, -.014), (.512, -.064), (.498, -.116)], 1.0), ([(.531, .066), (.560, .034), (.581, -.010), (.580, -.062), (.558, -.113)], 1.05), ([(.610, .090), (.661, .049), (.692, .000), (.701, -.050), (.685, -.096), (.650, -.134)], .95), ([(.640, .096), (.692, .050), (.717, .000), (.708, -.060), (.670, -.131)], 1.15), ([(.690, .084), (.712, .076)], .8), ([(.704, .108), (.722, .088)], .8), ([(.812, .062), (.832, .048)], .8), ([(.816, -.003), (.826, -.020)], .8),
        # quat duoi
        ([(-.020, -.090), (-.080, -.075), (-.135, -.046), (-.186, -.006)], .95), ([(-.024, -.092), (-.120, -.082), (-.215, -.068), (-.290, -.040), (-.356, -.005)], 1.05), ([(-.024, -.093), (-.110, -.091), (-.240, -.082), (-.386, -.064)], .85), ([(-.024, -.095), (-.100, -.097), (-.200, -.107), (-.392, -.107)], 1.1), ([(-.022, -.097), (-.080, -.101), (-.185, -.115), (-.280, -.143), (-.350, -.182)], 1.0), ([(-.020, -.099), (-.055, -.105), (-.135, -.128), (-.205, -.153), (-.286, -.183)], .85), ([(-.100, -.087), (-.160, -.064), (-.212, -.044)], .75),
        ([(-.184, -.002), (-.205, -.035), (-.213, -.080), (-.205, -.118)], 1.15), ([(-.238, .008), (-.262, -.035), (-.273, -.085), (-.260, -.135), (-.236, -.159)], 1.0),
        ([(-.356, -.004), (-.382, -.032), (-.393, -.080), (-.383, -.130), (-.343, -.187)], 1.25), ([(-.386, .006), (-.408, -.028), (-.419, -.080), (-.410, -.128), (-.376, -.180)], 1.0), ([(-.400, -.088), (-.440, -.090), (-.462, -.086)], .95)],
        nut=[((.272, -.070), .048, .022, 11, 1.05), ((-.040, -.095), .062, .0090, 6, 1.0)],
        cham=[(-.205, -.112, 1.2), (-.172, -.108, 1.5), (-.186, -.133, 1.1), (-.206, -.156, 1.5), (-.222, -.173, 1.6), (-.165, -.166, 1.5), (-.176, -.146, 1.0)]),
    "r": dict(tam=.250, giua=((-.35, -.102), (-.30, -.100), (.24, -.072), (.60, -.027), (.90, .042), (1.02, .065)), net=[
        ([(.412, -.034), (.395, .000), (.361, .031), (.322, .046)], 1.05), ([(.400, -.040), (.373, -.004), (.323, .021), (.266, .031), (.200, .028), (.144, .013), (.112, -.018), (.105, -.052), (.114, -.077)], 1.1), ([(.387, -.046), (.351, -.018), (.300, .006), (.244, .013), (.187, .004), (.145, -.018), (.127, -.048), (.133, -.073)], .85), ([(.373, -.053), (.330, -.029), (.273, -.012), (.216, -.012), (.171, -.031), (.149, -.058), (.152, -.076)], 1.15), ([(.358, -.059), (.316, -.040), (.258, -.027), (.208, -.036), (.176, -.062)], .8), ([(.090, -.062), (.083, -.035), (.092, -.004), (.110, .011)], .95),
        ([(.083, -.103), (.088, -.137), (.116, -.164), (.173, -.178), (.237, -.174), (.300, -.161), (.350, -.143), (.381, -.121)], 1.15), ([(.110, -.104), (.126, -.124), (.152, -.143), (.194, -.157), (.251, -.158), (.308, -.146), (.355, -.125), (.383, -.096)], .9), ([(.134, -.098), (.151, -.111), (.181, -.131), (.223, -.143), (.280, -.140), (.330, -.121), (.363, -.093)], 1.1), ([(.160, -.092), (.188, -.112), (.223, -.125), (.266, -.125), (.309, -.110), (.340, -.087)], .8),
        ([(.051, .008), (.040, -.014), (.048, -.043), (.076, -.074)], 1.35), ([(.020, -.183), (.026, -.150), (.051, -.119), (.078, -.100)], 1.4), ([(.081, -.180), (.065, -.156), (.070, -.122), (.088, -.100)], 1.1),
        ([(.420, -.047), (.441, -.010), (.441, .034), (.432, .070)], 1.7), ([(.428, -.049), (.473, -.021), (.494, .021), (.508, .073)], 1.35), ([(.416, -.070), (.427, -.107), (.411, -.151)], 1.6), ([(.422, -.068), (.455, -.092), (.469, -.121), (.465, -.152)], 1.8), ([(.430, -.065), (.494, -.086), (.536, -.113), (.551, -.131)], 1.3),
        ([(.410, -.053), (.470, -.010), (.520, .040), (.563, .096)], 1.05), ([(.412, -.055), (.520, -.005), (.600, .058), (.680, .126)], .95), ([(.412, -.056), (.530, -.020), (.650, .050), (.740, .110), (.786, .141)], 1.1), ([(.412, -.058), (.580, -.015), (.700, .038), (.800, .062), (.880, .095), (.958, .141)], .9), ([(.412, -.060), (.650, -.007), (.780, .024), (.870, .040), (.990, .086)], 1.05), ([(.412, -.061), (.600, -.040), (.780, -.027), (.862, -.021), (.932, -.016)], 1.15), ([(.412, -.063), (.600, -.065), (.772, -.077)], .85), ([(.412, -.066), (.550, -.080), (.666, -.112)], 1.1),
        ([(.563, .096), (.595, .051), (.620, .000), (.626, -.050), (.610, -.102)], 1.0), ([(.630, .096), (.665, .050), (.686, -.010), (.681, -.060), (.664, -.104)], 1.1), ([(.690, .136), (.745, .090), (.785, .040), (.796, -.010), (.785, -.050), (.754, -.097)], .95), ([(.732, .146), (.776, .098), (.803, .040), (.800, -.030), (.770, -.092)], 1.15), ([(.752, .134), (.770, .120)], .8), ([(.862, .048), (.880, .032)], .8), ([(.850, -.012), (.862, -.032)], .8), ([(.902, .118), (.922, .108)], .8),
        ([(.096, -.086), (.023, -.068), (-.013, -.043), (-.031, -.026)], 1.1), ([(.090, -.088), (.036, -.088), (-.020, -.069), (-.072, -.049)], .85), ([(.090, -.090), (.010, -.093), (-.084, -.082), (-.163, -.055), (-.214, -.020)], 1.05), ([(.088, -.092), (-.020, -.096), (-.134, -.092), (-.252, -.067)], .9), ([(.088, -.095), (-.034, -.106), (-.140, -.110), (-.260, -.111)], 1.1), ([(.088, -.098), (.044, -.105), (-.050, -.129), (-.150, -.158), (-.240, -.192)], .95), ([(.090, -.100), (.066, -.105), (-.020, -.136), (-.100, -.170), (-.165, -.198)], 1.0), ([(-.080, -.112), (-.120, -.121), (-.206, -.139), (-.302, -.168)], .9),
        ([(-.052, -.004), (-.076, -.036), (-.086, -.086), (-.077, -.130), (-.055, -.171), (-.027, -.196)], 1.1), ([(-.120, -.006), (-.134, -.043), (-.143, -.088), (-.134, -.143), (-.105, -.191)], 1.0),
        ([(-.249, -.010), (-.265, -.043), (-.270, -.087), (-.265, -.143), (-.240, -.193)], 1.2), ([(-.262, -.002), (-.287, -.043), (-.293, -.088), (-.290, -.143), (-.255, -.186)], 1.05), ([(-.288, -.048), (-.314, -.044), (-.332, -.034)], .95)],
        nut=[((.400, -.058), .048, .019, 10, 1.05), ((.075, -.093), .064, .0095, 6, 1.0)],
        cham=[(-.031, -.026, 1.7), (.551, -.133, 1.8), (-.052, -.170, 1.4), (-.158, -.036, .9)])}


def net_cham(ben):
    """[(duong (n, 2), ban kinh (n,))] quanh tam o xoan: net tay to, be rong va luc an moi net mot khac."""
    v = VE[ben]; g = np.random.default_rng({"l": 77, "r": 131}[ben]); gx, gy = np.array(v["giua"]).T; N = []; doi_ = lambda C: np.stack([C[:, 0] - v["tam"], C[:, 1] - np.interp(C[:, 0], gx, gy)], -1)

    def them(C, w, vuot=(.55, .45)):
        C = doi_(deu(spline(np.asarray(C, float), 80), 34)); s = np.linspace(0, 1, 34); k = g.uniform(0, 50); n = lambda f, i: fbm(np.stack([s * f + k, s * 0 + i, s * 0], -1), 1., 2, seed=5); C = C + .0011 * np.stack([n(4., 1), n(4., 7)], -1) * np.sin(np.pi * s)[:, None] ** .5
        r = .00340 * w * (1 + .32 * n(3., 13) + .14 * n(11., 21)) * np.interp(s, (0, .10, .88, 1), (vuot[0], 1, 1, vuot[1])); N.append((C, np.clip(r, .0010, .0080)))
    for C, w in v["net"]: them(C, w)
    cham = lambda a, b, r: N.append((doi_(np.array([(a, b), (a + 1e-3, b + g.uniform(-1, 1) * 1e-3)])), np.array([r, r * .8])))
    for a, b, w in v["cham"]: cham(a, b, .0030 * w)
    # hai nut: bo net chong len nhau thanh mang vang tua rua (tam, nua dai, nua rong, so net, be rong)
    for (a, b), l, h, n_, w in v["nut"]:
        for u in np.linspace(-1, 1, n_): x0, x1 = a - l * g.uniform(.45, 1.0) * (1 - .35 * abs(u)), a + l * g.uniform(.55, 1.0); f = np.sign(a - v["tam"]); them([(x0, b + h * u * (.75 if f > 0 else 1.25)), (a + g.normal(0, .004), b + h * u * .92 + g.normal(0, .0012)), (x1, b + h * u * (1.35 if f > 0 else .85))], w * g.uniform(.7, 1.25), (.30, .30))
    # nu tho giua o xoan: ba vong vo vun, cham va net ngan, khong thanh hinh
    c = np.array((v["tam"] + .004, np.interp(v["tam"], gx, gy) - .003)); b0 = lambda a, r: c + np.array((.060 * r * np.cos(a), .037 * r * np.sin(a)))
    for R, m, w in ((1.0, 4, .62), (.76, 4, .80), (.52, 3, .85), (.27, 2, .75)):
        for i in range(m): a0 = 6.283 * (i + g.uniform(-.2, .2)) / m + R * 5; d = 6.283 / m * g.uniform(.62, 1.05); r0 = R * g.uniform(.93, 1.07); them([b0(a0 + d * t, r0 * (1 + .09 * np.sin(3 * t + R * 9)) * g.uniform(.97, 1.03)) for t in np.linspace(0, 1, 5)], w * g.uniform(.7, 1.25), (.4, .3))
    for i in range(20): a, r = g.uniform(0, 6.283), g.uniform(.15, .95); d = g.uniform(-.22, .22, 2); them([b0(a, r), b0(a + d[0], r + d[1])], g.uniform(.45, .85))
    for i in range(12): cham(*b0(g.uniform(0, 6.283), g.uniform(.1, 1.)), g.uniform(.0013, .0026))
    # dai cuoi: vet cham tho kep giua hai cung long
    e = [np.array(C) for C, _ in v["net"][-3:-1]]
    for t in np.sort(g.uniform(.03, .97, 15)): p, q = (spline(C, 60)[int(t * 59)] for C in e); m = p + (q - p) * g.uniform(.25, .75); d = (q - p) * g.uniform(.10, .30) + g.normal(0, .0022, 2); them([m - d, m + g.normal(0, .001, 2), m + d], g.uniform(.7, 1.35))
    return N


NET = {k: net_cham(k) for k in VE}


def khac_vang(M, ben):
    """q nho nhat cua moi net (0 = giua ranh, 1 = mep)."""
    q = np.full(M.sh, 9., F4)
    for C, r in NET[ben]: a = A_VE + C[:, 0]; W, k = quet(M, np.stack([a, GIUA(a) + C[:, 1]], -1), r); q[W] = np.minimum(q[W], k)
    return q


# ================================================================== 4. ve luoi dao: mau (tuyen tinh), nham, kim loai, do cao
def son_luoi(M, V, Ec, Sc, seed, mau):
    """V: q cua net cham. Ec, Sc: mep da me trong (a, b)."""
    nz = lambda f, o=4, s=0, ty=1.: fb(M.sh, M.res / f, o, seed=seed + s, ty=ty); rnd = np.random.default_rng(seed)
    P = lambda C: lambda Q: kc(Q, C); de0, ds0, de, ds = M.tho(P(EA[::6])), M.tho(P(SA[::6])), M.tho(P(Ec[::2]), 3), M.tho(P(Sc[::4])); gd = M.tho(lambda Q: -bien(xz(Q), GUARD)[0])          # gd: cach vien chan dao (am = duoi chan dao)
    n1, n2, n3, n4 = nz(5, 4, 1), nz(42, 4, 2), nz(240, 3, 3), nz(14, 4, 4); doc = nz(9, 4, 5, .045); soi = nz(22, 3, 6, .02); mai_ = nz(230, 2, 7, 10.); khoi = nz(3.4, 5, 8)
    v = np.clip(de0 / WB, 0, 4); vat = ss(1.012, .985, v) * ss(.0100, .0125, ds0 + .02 * ss(.034, .014, de0)); so = ss(WS + .0007, WS - .0007, ds0) * (1 - vat)
    # nen: thep ren den, thoi doc va khoi loang
    C = lp((.046, .046, .044), (.140, .139, .133), np.clip(.42 + .26 * doc + .12 * soi + .42 * khoi + .16 * n4, 0, 1)); C = lp(C, (.215, .213, .205), ss(.25, .95, doc * .7 + .6 * khoi) * .36); C = lp(C, (.050, .040, .031), ss(.20, .9, n4 + .4 * n2) * .25)
    # vat song va vat sac
    C = lp(C, lp((.080, .081, .080), (.200, .203, .200), np.clip(.5 + .5 * doc + .35 * n4, 0, 1)), so); B = np.clip(.30 + .42 * np.clip(1 - v, 0, 1) ** 1.2 + .30 * khoi + .22 * n4 + .12 * mai_ + .08 * doc, 0, 1); C = lp(C, lp((.135, .138, .140), (.500, .505, .500), B), vat)
    vach = np.exp(-((v - 1) / .022) ** 2) * ss(.010, .016, ds0) * np.clip(.62 + .5 * n2, 0, 1); C = lp(C, (.42, .42, .41), vach); vs = np.exp(-((ds0 - WS) / .0011) ** 2) * (1 - vat) * np.clip(.40 + .6 * n4, 0, 1); C = lp(C, (.26, .26, .25), vs * .8)
    sang = np.maximum(ss(.0085, .0055, de0 + .0010 * n2), ss(.0052, .0014, de + .0010 * n2) * ss(.0015, .004, de0 - de)); C = lp(C, (.74, .75, .74), np.maximum(sang * .85, ss(.0030, .0010, de))); C = lp(C, (.42, .42, .41), ss(.0034, .0012, ds + .0010 * n2) * .75)
    # vet xuoc dai, xuoc nho gan mep, ro
    x1 = xuoc(M, 12, rnd, .08, .30, .0017, (.55, .55)); x2 = xuoc(M, 55, rnd, .015, .07, .0014); x3 = xuoc(M, 150, rnd, .010, .05, .0010, (np.pi / 2, .30)) * ss(.055, .0, de0); X = np.maximum(np.maximum(x1, x2 * .8), x3); C = lp(C, (.33, .33, .32), X * (.36 - .05 * vat)); ro = ss(.42, .72, nz(95, 3, 9)) * ss(-.1, .5, n1 + .25 * n4); C = C * (1 - .55 * ro[..., None])
    # ranh cham va vang la
    r = ss(1.10, .86, V); mon_ = ss(.44, .70, nz(60, 3, 10) * .62 + nz(9, 3, 11) * .62 + .12 * n3) * .92; ruot = ss(1.0, .80, V); vang = ruot * (1 - mon_); C = C * (1 - .62 * np.clip(ss(2.1, 1., V) - ruot, 0, 1)[..., None]); C = lp(C, (.014, .012, .010), r)
    VC = lp(lp((.470, .325, .145), (.790, .605, .315), np.clip(.55 + .45 * n2 + .30 * n4, 0, 1)), (.92, .77, .48), ss(.70, .15, V) * np.clip(.55 + .5 * n3 + .3 * n2, 0, 1) * .75); C = lp(C, VC, vang)
    H = -.00095 * ss(1.05, .55, V) * (1 - .35 * vang) + .00022 * np.exp(-((V - 1.22) / .16) ** 2) - .00030 * X - .00055 * ss(.15, .75, nz(13, 3, 12)) * (1 - .8 * vat) - .00035 * ro + .00010 * doc + .00005 * mai_ * vat + .00006 * n3 + .00016 * n2 * (1 - vat); H = H - .0004 * ss(.3, .8, nz(30, 3, 13)) * ss(.016, .0, de)
    Me = .96 - .30 * ro - .12 * vat - .06 * ruot; Ro = .47 + .10 * n4 + .06 * n2 + .05 * n3 - .06 * doc - .10 * vat - .10 * sang + .18 * ro - .06 * X; Ro = Ro * (1 - vang) + (.36 + .10 * n2 + .08 * n3) * vang; Me = Me * (1 - vang) + .92 * vang
    # ban trong goc chan dao, ri nau thua
    b = ss(.030, .0, gd + .012 * n4) * .80 + .16 * ss(.35, .9, n1 + .5 * n2) * (1 - vat); b = b * (1 - .45 * vang); C = lp(C, (.020, .015, .011), b); Ro = Ro + .28 * b; Me = Me - .4 * b; gi = ss(.50, .95, n1 * .6 + n2 * .55 + .25 * n3) * (1 - .6 * sang) * (1 - .6 * vang); C = lp(C, lp((.022, .014, .009), (.062, .038, .024), np.clip(.5 + .5 * n2, 0, 1)), gi * .38); Ro = Ro + .18 * gi; Me = Me - .35 * gi
    kh = ss(.0105, .0065, gd + .0008 * n2); C = lp(C, (.0060, .0048, .0040), kh * .97); Ro = Ro + (.92 - Ro) * kh; Me = Me * (1 - .85 * kh); H = H - .0032 * ss(.0125, .0070, gd)          # khe toi hinh chu U giua luoi va chan dao
    # mau kho: loang sat luoi, vai tia chay ve phia chan, giot ban
    m = M.zeros()
    for xc, sp, k in mau:
        m = np.maximum(m, ss(.02, .16, k * np.exp(-((M.x - A_TAM - xc) / sp) ** 2) + .46 * n4 + .22 * n2 - .74 - .85 * np.clip(de / .055, 0, 2.5)) * .95); by = np.interp(A_TAM + xc, EA[:, 0], EA[:, 1])
        for i in range(int(11 * k)): a = np.array((rnd.normal(A_TAM + xc, sp * .6), by - abs(rnd.normal(0, .045)))); l = rnd.uniform(.03, .15); w = rnd.uniform(.0007, .0017); W, q = quet(M, spline([a, a + (-l * .5, rnd.normal(0, .004)), a + (-l, rnd.uniform(.0, .02))], 14), [w * .5, w * 1.1, w * .7, w * 1.5]); m[W] = np.maximum(m[W], ss(1., .7, q))
        for i in range(int(46 * k)): a = np.array((rnd.normal(A_TAM + xc, sp * 1.1), by - abs(rnd.normal(0, .075)))); w = rnd.uniform(.0007, .0030); W, q = quet(M, [a, a + (-w * rnd.uniform(.2, 3), 0)], [w, w * .5]); m[W] = np.maximum(m[W], ss(1., .7, q))
    m = np.clip(m * ss(-.85, -.35, n2 + .5 * n3), 0, 1); vi = np.clip(m - mo(m, .0018 * M.res), 0, 1); C = lp(C, lp((.034, .0072, .0056), (.013, .0043, .0037), np.clip(ss(-.3, .5, n2 + .5 * n4) + 1.5 * vi, 0, 1)), m * .90); Me = Me * (1 - .9 * m); Ro = Ro * (1 - m) + (.60 + .12 * n2) * m
    return np.clip(C * (1 + .06 * n3[..., None]), .003, .92).astype(F4), np.clip(Ro, .2, .95).astype(F4), np.clip(Me, .02, 1).astype(F4), H.astype(F4)


def anh(name, A): i = bpy.data.images.new(name, A.shape[1], A.shape[0], alpha=False, float_buffer=True, is_data=True); p = np.ones((*A.shape[:2], 4), F4); p[..., :3] = A; i.pixels.foreach_set(p.ravel()); i.update(); i.pack(); return i


def chat(name, C, Ro, Me, H):
    n = Nut(name); uv = n.add("ShaderNodeTexCoord").outputs["UV"]

    def im(s, A): t = n.add("ShaderNodeTexImage", interpolation="Linear", extension="EXTEND"); t.image = anh(name + s, A); n.t.links.new(uv, t.inputs[0]); return t.outputs[0]
    s = n.add("ShaderNodeSeparateColor"); n.t.links.new(im("_rm", np.stack([Ro, Me, H * 100], -1)), s.inputs[0]); return n.xong(im("_c", C), s.outputs[0], s.outputs[1], s.outputs[2], 1., .01)


# ================================================================== 5. luoi 3D cua luoi dao
def tam_luoi(name, X, uv, mat=None, huong=None):
    """Luoi (m, n, 3) kem UV (m, n, 2); huong: phap tuyen trung binh phai cung phia."""
    X = np.asarray(X, float); uv = np.asarray(uv, float); m, n = X.shape[:2]; i, j = (k.ravel() for k in np.mgrid[0:m - 1, 0:n - 1]); c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]
    if huong is not None: A, B = X[i + 1, j + 1] - X[i, j], X[i + 1, j] - X[i, j + 1]; c = c if np.cross(A, B).sum(0) @ np.asarray(huong, float) > 0 else c[::-1]
    F = np.stack([a * n + b for a, b in c], 1); U_ = np.stack([uv[a, b] for a, b in c], 1); o = luoi(name, X.reshape(-1, 3), F, mat); o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", U_.astype(F4).ravel()); return o


def hang(r, Ec, Sc):
    """Bon duong cua ban dao tai hang r (0..1): song, chan vat song, chan vat sac, luoi."""
    r = np.asarray(r, float); t = np.clip((r - QJ) / (1 - QJ), 0, 1); q1 = np.where(r <= QJ, r / QJ * Q1J, Q1J + t * (1 - Q1J)); mui = E0[-1]; sg = JP + (mui - JP) * t[:, None]; k = (r <= QJ)[:, None]; return tai(Sc, q1), np.where(k, tai(C1, q1), sg), np.where(k, tai(C2, r), sg), tai(Ec, r)


def luoi_dao(ben, seed, mau):
    """-> (cac vat cao, vat thap) trong he ben TRAI; dao phai se lat x sau."""
    ed, giu = me(E0, LE, ME[ben], seed); sd, giu_s = me(S0, LS, ME_S[ben], seed + 1, 10); Ec = E0 + phap2(E0) * ed[:, None]; Sc = S0 - phap2(S0) * sd[:, None]; Ec[-1] = Sc[-1] = E0[-1]; Eca, Sca = ab(Ec), ab(Sc); M = Mat(*(O_[k] for k in ("x0", "y0", "x1", "y1")), RES); V = khac_vang(M, ben); cao = []; nr = 520 if NHANH else 800
    zf = lambda P, H, sg: (lambda q: day_dao(P, de=kc(P.reshape(-1, 2), Ec[::2])) + M.lay(H, q[..., 0], q[..., 1]))(ab(P)); uvc = lambda P: (lambda q: np.stack([(q[..., 0] - M.x0) / (M.x1 - M.x0), (q[..., 1] - M.y0) / (M.y1 - M.y0)], -1))(ab(P)); mep = {}
    for k, sg in ((0, -1), (1, 1)):                       # mat truoc (-Y), mat sau
        C, Ro, Me, H = son_luoi(M, V, Eca, Sca, seed + 40 * k, mau[k]); Hm = mo(H, .0016 * RES); mt = chat("luoi_%s%d" % (ben, k), C, Ro, Me, H - Hm); r = np.linspace(0, 1, nr); rb = np.linspace(0, QJ, int(nr * QJ)); a, b, c, d = hang(r, Ec, Sc); _, b2, c2, _ = hang(rb, Ec, Sc)
        for t, (p, q, n) in dict(song=(a, b, 8), than=(b2, c2, 72), sac=(c, d, 28)).items():
            f = np.linspace(0, 1, n)[None, :, None]; P = p[:, None] * (1 - f) + q[:, None] * f; z = zf(P, Hm, sg); X = np.stack([P[..., 0], DAO_Y + sg * z, P[..., 1]], -1); cao.append(tam_luoi("c_%s_%s%d" % (ben, t, k), X, uvc(P), mt, (0, sg, 0)))
            if t != "than": mep[t, k] = X[:, 0 if t == "song" else -1]
        mt0 = mt if k == 0 else mt0
    for t, u in (("song", uvc(a)), ("sac", uvc(d))):      # hai mep day: gay nham o cho me
        A, B = mep[t, 0], mep[t, 1]; f = np.linspace(0, 1, 6)[None, :, None]; X = A[:, None] * (1 - f) + B[:, None] * f; w = np.linalg.norm(A - B, axis=1); X[..., [0, 2]] += (fbm(X.reshape(-1, 3), 220, 3, seed=seed).reshape(X.shape[:2]) * np.sin(np.pi * f[..., 0]) * np.clip(w * .22, 0, .0018)[:, None])[..., None] * (1, .4); cao.append(tam_luoi("c_%s_m%s" % (ben, t), X, np.repeat(u[:, None], 6, 1), mt0, (-1, 0, 0) if t == "song" else (1, 0, 0)))
    # ban thap: hang deu + dinh tai cac me; UV = (a, b) that tinh bang met
    r = np.unique(np.round(np.r_[np.linspace(0, QJ, 48), np.linspace(QJ, 1, 11), [q for q in giu if 0 < q < 1], [q / Q1J * QJ if q < Q1J else 1 for q in giu_s]], 5)); r = r[np.r_[True, np.diff(r) > .0012]]; r[-1] = 1; r[np.argmin(np.abs(r - QJ))] = QJ; L = hang(r, Ec, Sc); P = np.stack(L, 1); q = ab(P); z = day_dao(P); thap = []
    for k, sg in ((0, -1), (1, 1)): thap.append(tam_luoi("t_%s%d" % (ben, k), np.stack([P[..., 0], DAO_Y + sg * z, P[..., 1]], -1), q + (0, k * 10.), None, (0, sg, 0)))
    X = lambda i: np.stack([np.stack([P[:, i, 0], DAO_Y + s * z[:, i], P[:, i, 1]], -1) for s in (-1, 1)], 1); wb = 2 * z
    loi = Nut("Loi_" + ben).xong((.10, .10, .098), .62, .9); T1 = np.diff(P[:, 3], axis=0, append=P[-1:, 3] * 2 - P[-2:-1, 3]); T1 /= np.linalg.norm(T1, axis=1)[:, None] + 1e-9; ra = P[:, 3] + np.stack([T1[:, 1], -T1[:, 0]], -1) * .0006
    for sg in (-1, 1): X_ = np.stack([P[:, 2], ra], 1); cao.append(tam_luoi("c_%s_loi%d" % (ben, sg > 0), np.stack([X_[..., 0], np.full(X_.shape[:2], DAO_Y + sg * .0003), X_[..., 1]], -1), 0 * X_, loi, (0, sg, 0)))
    ng = np.stack([np.interp(q[:, 3, 0], EA[:-3, 0], phap2(EA)[:-3, i]) for i in (0, 1)], -1); kh = .0045; us = np.stack([q[:, 0] - np.c_[0 * r, 0 * r + kh], q[:, 0] - np.c_[0 * r, wb[:, 0] + kh]], 1); ue = np.stack([q[:, 3] - ng * kh, q[:, 3] - ng * (wb[:, 3:4] + kh)], 1)          # kh: khe UV giua mat va mep day de canh cung khong lem phap tuyen
    thap += [tam_luoi("t_%s_s" % ben, X(0), us, None, (-1, 0, 0)), tam_luoi("t_%s_e" % ben, X(3), ue, None, (1, 0, 0))]          # mep song (quay ve phia dau) va mep luoi: bit kin giua mat truoc va mat sau
    o = join(thap, "thap_" + ben); m = bmesh.new(); m.from_mesh(o.data); bmesh.ops.remove_doubles(m, verts=m.verts, dist=1e-5); bmesh.ops.dissolve_degenerate(m, dist=1e-5, edges=m.edges); bmesh.ops.triangulate(m, faces=m.faces); m.to_mesh(o.data); m.free(); return cao, o


# ================================================================== 6. chan dao: nan theo net do tren anh chinh. Toa do ve = diem anh cua hinh do luoi (hang so ben duoi doi ra met)
def G(x, y):
    """Diem anh trong ban phong to chan dao -> (x, z) met."""
    return 1.4 + (x - 625 - .0094 * y) / 2660, 2.2 - (y - 327 + .0707 * x) / 2830


GUARD = np.array([G(*p) for p in spline([(q[0], q[1]) for q in ((600, 228), (532, 262), (490, 328), (472, 400), (452, 470), (396, 542), (350, 632), (300, 720), (230, 802), (199, 895), (222, 990), (276, 1050), (292, 1120), (358, 1176), (430, 1206), (470, 1290), (516, 1358), (590, 1392), (665, 1394), (740, 1388), (815, 1408), (885, 1448), (945, 1482), (1015, 1490), (1095, 1458), (1156, 1382), (1180, 1290), (1178, 1215), (1214, 1158), (1252, 1095), (1258, 1022), (1220, 952), (1150, 928), (1082, 960), (1046, 1032), (1010, 1086), (955, 1120), (895, 1156), (830, 1180), (768, 1168), (716, 1124), (686, 1066), (672, 1000), (656, 932), (614, 890), (566, 878), (530, 845), (512, 790), (510, 730), (532, 680), (580, 605), (630, 525), (674, 446), (716, 404), (748, 352), (732, 308), (692, 278), (650, 244), (600, 228))], 420)[:-1]])
_noi = lambda C, l, dao=1: (lambda D: (lambda T: D + dao * l * np.stack([-T[:, 1], T[:, 0]], -1) / (np.linalg.norm(T, axis=1)[:, None] + 1e-12))(np.gradient(D, axis=0)))(np.asarray(C, float))          # duong song song trong he met


def nan_chan(v):
    """Khoi chan dao dac, day, cac thuy tron nhu tranh: ca than vom phong, go cuon om hai mep, cuon la noi thap, nu tron. Truc x cua Khoi = be day (doi xung truoc sau), y = x the gioi, z = z the gioi."""
    k = Khoi((0, 1.20, 1.73), (.066, 1.70, 2.32), v); lo, hi = k.lo, k.lo + k.v * k.n; NX = (1, 0, 0); _, P = k.vung(lo, hi); q = P[0, :, :, 1:].reshape(-1, 2); di, s = bien(q, GUARD); di = di.reshape(P.shape[1:3]).astype(F4)
    vom = lambda w: np.sqrt(np.clip(1 - (1 - np.clip(di / w, 0, 1)) ** 2, 0, 1)); T = .0205 + .0060 * vom(.010) + .0075 * vom(.034) - .0026 * np.exp(-((di - .0165) / .0022) ** 2)          # than vom hai cap + ranh khac chay song song voi mep
    d = np.maximum(P[..., 0] - T[None], -di[None]); r = .0045; d = np.minimum(np.maximum(P[..., 0] - T[None] + r, -di[None] + r), 0) + np.sqrt(np.maximum(P[..., 0] - T[None] + r, 0) ** 2 + np.maximum(-di[None] + r, 0) ** 2) - r; k.gop(tuple(slice(0, n) for n in k.n), d.astype(F4), 0.); ix = lambda *p: int(np.argmin(np.linalg.norm(GUARD - np.array(G(*p)), axis=1))); s0_, s1_ = bien(GUARD[[ix(530, 270), ix(1214, 1158)]], GUARD)[1]; k.gop(tuple(slice(0, n) for n in k.n), np.maximum(np.abs(P[..., 0] - .0085) - .0030, (di - .0030)[None] + ((s.reshape(di.shape) < s0_) | (s.reshape(di.shape) > s1_))[None]).astype(F4), .003, True)          # ranh chay giua vach ngoai: nhu hai tam ep vao nhau
    be = lambda y, z: (lambda i, j: T[np.clip(i, 0, T.shape[0] - 1), np.clip(j, 0, T.shape[1] - 1)])(np.round((np.asarray(y) - k.lo[1]) / v).astype(int), np.round((np.asarray(z) - k.lo[2]) / v).astype(int))          # be mat than tai (y, z)

    def L(C, w, hh=None, lun=.25, **kw):
        """Cuon noi nam tren mat vom: tam chim xuong 'lun' lan be cao."""
        c = spline(np.array([G(*p) for p in C]), 40); w = np.interp(np.linspace(0, 1, 40), np.linspace(0, 1, len(C)), np.broadcast_to(np.asarray(w, float), len(C))); hh = w * .85 if hh is None else np.full(40, hh); h = be(c[:, 0], c[:, 1]); h = np.convolve(np.pad(h, 4, "edge"), np.ones(9) / 9, "valid") - lun * hh; k.loc(np.c_[h, c], w, hh, **{**dict(nor=NX, k=.0024, tho=True), **kw})
    # hai go om sat mep: mep trong chu U day va tron, mep ngoai manh hon
    trong_ = GUARD[ix(1082, 960):ix(674, 446) + 1]; ngoai = GUARD[ix(452, 470):ix(1214, 1158) + 1]; sg = 1 if bien(_noi(trong_, .006)[len(trong_) // 2:len(trong_) // 2 + 1], GUARD)[0][0] > 0 else -1
    for C, l, h, w, hh in ((trong_, .0082, .0265, .0086, .0088), (ngoai, .0078, .0250, .0074, .0076)): C = _noi(C, l, sg)[::3]; k.loc([(h, *p) for p in C], np.r_[w * .6, np.full(len(C) - 2, w), w * .6], hh, nor=NX, tho=True, k=.0040)
    # tay dao: xoan oc dau tay voi luoi cuon lon vao trong, song hanh nhan giua tay
    L([(500, 690), (548, 570), (606, 476), (648, 396), (634, 318), (574, 286), (512, 320), (498, 392), (534, 444), (590, 432), (606, 382), (578, 350)], [.0080, .0110, .0130, .0135, .0130, .0122, .0116, .0108, .0096, .0084, .0072, .0056], ranh=2, sau=.18); k.cau((.036, *G(556, 380)), (.0090, .0080, .0080), k=.002)
    L([(606, 262), (668, 280), (718, 322), (722, 374), (686, 414)], [.0070, .0140, .0160, .0140, .0050], lun=.1, ranh=2, sau=.16)
    L([(522, 492), (474, 580), (430, 664), (384, 768)], [.0035, .0120, .0130, .0040], .0072, ranh=1, sau=.16); L([(420, 556), (384, 640), (338, 722)], [.0030, .0078, .0035], .0055); k.cau((0, *G(604, 184)), (.0300, .0200, .0200), k=.003); k.cau((0, *G(590, 236)), (.0265, .0130, .0100), k=.004)
    # khuyu: song chu S om vao nu vong chinh, hai cuon phia ngoai
    L([(238, 912), (246, 846), (312, 798), (400, 810), (472, 876), (530, 954), (586, 1036), (640, 1110)], [.0070, .0125, .0145, .0155, .0150, .0140, .0125, .0090], .0125, ranh=2, sau=.20)
    L([(276, 1000), (244, 930), (274, 872), (338, 868), (372, 916), (342, 962), (296, 944), (302, 908)], [.0080, .0110, .0118, .0112, .0100, .0088, .0074, .0055], .0092, ranh=1, sau=.16); L([(300, 1034), (308, 1096), (362, 1126), (418, 1094), (408, 1038), (356, 1026), (338, 1066)], [.0070, .0100, .0108, .0100, .0088, .0074, .0055], .0088, ranh=1, sau=.16)
    L([(398, 912), (440, 984), (468, 1052), (462, 1120), (478, 1180)], [.0035, .0105, .0120, .0100, .0045], .0085, ranh=1, sau=.16); k.cau((.024, *G(606, 956)), (.0150, .0180, .0205), k=.004)
    # nu tron: vong day, long hep, vom giua lon
    def nu(c, R, w, r, len_=.0):
        y, x = G(*c); h = float(be(y, x)) + len_; t = np.linspace(0, 2 * np.pi, 49); k.cau((h - .012, y, x), (.0165, R + w * .9, R + w * .9), k=.004); k.loc([(h + .0025, y + R * np.cos(a), x + R * np.sin(a)) for a in t], w, w * .85, tho=True, nor=NX, k=.0022); k.cau((h + .0050, y, x), (.0060, R - w * .72, R - w * .72), k=.001, am=True); k.cau((h - .0010, y, x), (.0125, r, r), k=.0008)
    nu((576, 1194), .0300, .0100, .0190, .0010); nu((752, 1272), .0196, .0076, .0112); nu((1012, 1318), .0372, .0105, .0262, -.0010); nu((1144, 1044), .0218, .0092, .0118, .0015)
    y, x = G(1012, 1318); t = np.linspace(0, 2 * np.pi, 37); h = float(be(y, x)); k.loc([(h + .0085, y + .0205 * np.cos(a), x + .0205 * np.sin(a)) for a in t], .0016, .0030, tho=True, nor=NX, k=.0006, am=True); k.cau((h + .0095, y, x), (.0062, .0082, .0082), k=.001); y, x = G(576, 1194); k.cau((float(be(y, x)) + .0145, y + .001, x), (.0050, .0060, .0060), k=.0008, am=True)          # nu goc khac them vong, nu chinh co long nho
    # vai cuon noi nu goc voi nu mep luoi, go chay duoi day
    L([(1172, 1140), (1106, 1122), (1030, 1132), (956, 1178), (902, 1250)], [.0070, .0130, .0155, .0135, .0050], .0110, ranh=2, sau=.20); L([(1126, 1200), (1066, 1180), (1000, 1206)], [.0040, .0092, .0040], .0070)
    L([(650, 1322), (740, 1344), (820, 1354), (880, 1396), (930, 1436)], [.0050, .0090, .0098, .0090, .0050], .0080, ranh=2, sau=.18); L([(842, 1206), (872, 1262), (856, 1326)], [.0040, .0098, .0040], .0072, ranh=1, sau=.16); L([(660, 1236), (690, 1262), (680, 1300)], [.003, .0062, .003], .0056)
    for p, r in (((452, 850), .0056), ((694, 1190), .0052), ((816, 1218), .0046), ((506, 1092), .0052), ((424, 1160), .0050), ((880, 1370), .0040)): y, z = G(*p); k.cau((float(be(y, z)) + .0005, y, z), (r, r, r), k=.0012)          # hat nho lap ke
    for p, r in (((314, 912), .0040), ((376, 978), .0052), ((422, 1036), .0040), ((372, 1072), .0036), ((556, 420 - 6), .0030)): y, z = G(*p); k.cau((float(be(y, z)) + .001, y, z), (.0090, r, r * 1.3), k=.0015, am=True)          # ho sau, day van dac
    k.cat((0, 0, 1.735), (0, 0, -1)); return k


def chan_dao(mat):
    """-> (ban cao, ban thap co hai dao UV truoc / sau) trong he the gioi."""
    k = nan_chan(.0022 if NHANH else .0015); R = lambda v: np.stack([v[:, 1], DAO_Y - v[:, 0], v[:, 2]], -1); v, q = k.mang(); cao = luoi("c_chan", R(v), q, mat); d = bien(v[:, 1:], GUARD)[0]; mon(cao, 2.2, 10., 1., 1.45, .42 * ss(.0040, .0, np.abs(d - .0165)) * ss(.0335, .0310, np.abs(v[:, 0]))); v, q = k.mang(2, 2, None, .0006); lo = luoi("t_chan", v, q)
    b = bmesh.new(); b.from_mesh(lo.data); bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:], dist=1e-5, plane_co=(0, 0, 0), plane_no=(-1, 0, 0), clear_outer=True); b.to_mesh(lo.data); b.free()
    lo = lowpoly(lo, 2050, "t_chan0"); b = bmesh.new(); b.from_mesh(lo.data); con, manh = set(b.verts), []          # bo manh vun, giu khoi lon nhat
    while con:
        q = [con.pop()]; m = set(q)
        while q:
            for e in q.pop().link_edges:
                for w in e.verts:
                    if w in con: con.discard(w); m.add(w); q.append(w)
        manh.append(m)
    bmesh.ops.delete(b, geom=[w for m in sorted(manh, key=len)[:-1] for w in m], context="VERTS")
    for x in b.verts:
        if x.co.x < .0015: x.co.x = 0
    bmesh.ops.dissolve_degenerate(b, dist=1e-4, edges=b.edges); bmesh.ops.triangulate(b, faces=b.faces); b.to_mesh(lo.data); b.free(); lo.data.transform(Matrix(((0, 1, 0, 0), (-1, 0, 0, DAO_Y), (0, 0, 1, 0), (0, 0, 0, 1)))); return cao, lo


# ================================================================== 7. chuoi quan da, vanh vang, nui chuoi hinh thap nhon
TC = spline([DAO["pommel"], DAO["grip"], DAO["guard"]], 200); _t = TC[0] - TC[2]; TC = np.vstack([TC[0] + _t / np.linalg.norm(_t) * .075, TC]); TC = deu(np.vstack([TC[:1], TC[1:]]), 900); TC_S = np.r_[0, np.cumsum(np.linalg.norm(np.diff(TC, axis=0), axis=1))] - .075
HS = [(-.066, .0012), (-.0635, .0060), (-.056, .0095), (-.051, .0085), (-.047, .0150), (-.020, .0440), (-.0045, .0610), (.000, .0655), (.007, .0655), (.010, .0610), (.0135, .0560), (.022, .0475), (.031, .0430), (.0345, .0430), (.037, .0465), (.041, .0465), (.0435, .0420), (.0465, .0420), (.049, .0455), (.053, .0455), (.0555, .0410), (.0585, .0410), (.061, .0445), (.065, .0445), (.0675, .0400), (.074, .0400), (.077, .0500), (.0795, .0520), (.0835, .0520), (.086, .0490), (.0885, .0360), (.0915, .0345), (.0935, .0375), (.0985, .0375), (.1005, .0330), (.1035, .0330), (.1055, .0365), (.1105, .0365), (.1125, .0300),
      (.270, .0290), (.418, .0300), (.4205, .0375), (.4260, .0375), (.4285, .0335), (.4320, .0335), (.4345, .0405), (.4405, .0425), (.4450, .0405), (.4475, .0370), (.4530, .0370), (.4590, .0435), (.4680, .0435), (.4760, .0385), (.4900, .0300)]
DA_ = (.1118, .4185)                                      # doan quan da


def chuoi(md, mv):
    n, m = (420, 144) if NHANH else (900, 256); hs = np.array(HS); s = np.linspace(hs[0, 0], hs[-1, 0], n); a = np.linspace(0, 2 * np.pi, m, False); S, A = np.meshgrid(s, a, indexing="ij"); r = np.interp(s, hs[:, 0], hs[:, 1])[:, None] + 0 * A; da_v = ss(DA_[0], DA_[0] + .003, S) * ss(DA_[1], DA_[1] - .003, S)
    # nui tam canh, moi mat mot o vom nhon
    g = (A / (np.pi / 4)) % 1 - .5; bat = np.cos(np.pi / 8) / np.cos(g * np.pi / 4); f8 = ss(.030, .018, S) * ss(-.0635, -.050, S); r = r * (1 + (bat * 1.045 - 1) * f8); y = (S + .046) / .040; x = g * 2 * r / .062; o_ = np.maximum(np.abs(g) - (.12 + .24 * np.clip(y, 0, 1) ** 1.2), np.maximum(-y + .06, y - .90)); r = r - .0032 * ss(.02, -.03, o_) * (S > -.050) * (S < -.004) + .0012 * np.exp(-((o_ - .015) / .018) ** 2) * (S > -.048) * (S < -.002)
    q = np.hypot(g * r * np.pi / 4 / .0056, (S + .0185) / .0072); r = r + .0042 * pf(q) + .0018 * np.exp(-((np.abs(g) - .5) / .045) ** 2) * f8 * (S < -.004)                      # nu giua mat, song canh
    q = np.hypot(((A * 24 / 2 / np.pi) % 1 - .5) * 2 * np.pi * .0655 / 24 / .0072, (S - .0035) / .0050); r = r + (.0040 * pf(q) - .0018) * (np.abs(S - .0035) < .0042); q = np.hypot(((A * 20 / 2 / np.pi) % 1 - .5) * 2 * np.pi * .052 / 20 / .0070, (S - .0815) / .0048); r = r + .0030 * pf(q)          # hat quanh vanh
    r = r - .0022 * (np.abs((A * 16 / 2 / np.pi) % 1 * 2 - 1) ** 3 < .16) * ss(.0135, .017, S) * ss(.032, .028, S)                                                         # khia loe
    # da quan: dai cheo ba soi, cang o mep
    p = S / .0225 + A / (2 * np.pi) + .05 * np.sin(A * 1 + S * 60); w = p % 1; i = np.floor(p); dai_ = np.sqrt(np.clip(1 - (2 * w - 1) ** 2, 0, 1)) ** .7; soi = np.abs(np.sin(np.pi * 3 * w)) ** .5; r = r + da_v * (.0042 * dai_ + .0011 * soi - .0022 + .0008 * np.sin(i * 12.9) + .0006 * fbm(np.stack([S * 90, np.cos(A) * 2.6, np.sin(A) * 2.6], -1).reshape(-1, 3), 1., 3, seed=4).reshape(S.shape))
    Tt, N, B = (np.stack([np.interp(s, TC_S, K[:, c]) for c in range(3)], -1) for K in frames(TC, up=(0, 1, 0))); Ct = np.stack([np.interp(s, TC_S, TC[:, c]) for c in range(3)], -1); X = Ct[:, None] + (N[:, None] * np.cos(A)[..., None] + B[:, None] * np.sin(A)[..., None]) * r[..., None]
    P = X.reshape(-1, 3); P = P + ((P - np.repeat(Ct, m, 0)) / r.reshape(-1, 1)) * (-.0009 * ss(.25, .7, fbm(P, 40, 3, seed=9)) * (1 - da_v.ravel()))[:, None]; i, j = (k.ravel() for k in np.mgrid[0:n - 1, 0:m]); J = (j + 1) % m; F = np.stack([i * m + j, i * m + J, (i + 1) * m + J, (i + 1) * m + j], 1); F = _xuoi(P, F, Ct.mean(0)); o = luoi("c_chuoi", P, F, md); o.data.materials.append(mv); sm = S[:-1].ravel(); o.data.polygons.foreach_set("material_index", ((sm < DA_[0] + .001) | (sm > DA_[1] - .001)).astype(np.int32)); o.data.update()

    def thap(ten, sk, nc, lech, rf):
        sk = np.array(sk); aa = np.linspace(0, 2 * np.pi, nc + 1) + lech; C, N1, B1 = (np.stack([np.interp(sk, s, K[:, c]) for c in range(3)], -1) for K in (Ct, N, B)); rr = np.interp(sk, hs[:, 0], hs[:, 1]) * rf; X = C[:, None] + (N1[:, None] * np.cos(aa)[None, :, None] + B1[:, None] * np.sin(aa)[None, :, None]) * rr[:, None, None]; L = np.r_[0, np.cumsum(np.hypot(np.diff(sk), np.diff(rr)))]; v = (aa - lech) / (2 * np.pi); return X, L, v, rr
    mg = []                                               # (dinh, UV theo met): nui va chuoi
    X, L, v, rr = thap("nui", [-.066, -.047, -.0045, .000, .0075, .0135], 8, 0, 1.045); mg.append(_ong_thap("t_nui", X, L, v, .056 * 2 * np.pi))
    X, L, v, rr = thap("vanh", [.0120, .031, .0355, .0665, .074, .0775, .0855, .0885, .0925, .1115], 12, 0, 1.03); mg.append(_ong_thap("t_vanh", X, L, v, .044 * 2 * np.pi))
    X, L, v, rr = thap("can", [.1118, .19, .27, .345, .4185, .4205, .4270, .4335, .4400, .4490, .4600, .4900], 12, 0, 1.03); mg.append(_ong_thap("t_can", X, L, v, .0335 * 2 * np.pi)); return o, mg


def _xuoi(P, F, c):
    """Cac mat quay ra ngoai so voi truc chuoi."""
    a, b, d = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]; n = np.cross(b - a, d - a); m = (a + d) / 2; t = TC[np.argmin(((m[::97, None] - TC[None, ::20]) ** 2).sum(-1), 1) * 20]; return F if ((m[::97] - t) * n[::97]).sum() > 0 else F[:, ::-1]


def _ong_thap(ten, X, L, v, chu_vi):
    """Ong thap co duong noi, UV chu nhat (met)."""
    m, n = X.shape[:2]; i, j = (k.ravel() for k in np.mgrid[0:m - 1, 0:n - 1]); c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]; k = n - 1; F = np.stack([a * k + b % k for a, b in c], 1); P = X[:, :-1].reshape(-1, 3); uv = np.stack([np.stack([L[a], v[b] * chu_vi], -1) for a, b in c], 1); G_ = _xuoi(P, F, None)
    if G_ is not F: uv = uv[:, ::-1]
    o = luoi(ten, P, G_); o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.astype(F4).ravel()); return o


# ================================================================== 8. xep UV, nuong, tach
def lay_uv(o): u = np.empty(len(o.data.loops) * 2, F4); o.data.uv_layers[0].data.foreach_get("uv", u); return u.reshape(-1, 2).astype(float)
def ghi_uv(o, u): o.data.uv_layers[0].data.foreach_set("uv", np.asarray(u, F4).ravel()); return o


def trai(o):
    """Trai nua vo chan dao thanh mot dao lien: mat truoc chieu phang, vach canh be ra ngoai theo phap tuyen vien. UV = met."""
    P = verts(o); q = P[:, [0, 2]]; h = DAO_Y - P[:, 1]; e = .0015; f = lambda d: bien(q + d, GUARD)[0]; di = f((0, 0)); n = -np.stack([f((e, 0)) - f((-e, 0)), f((0, e)) - f((0, -e))], -1); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-9; u = q + n * (np.clip(.027 - h, 0, 1) * .80 * ss(.011, .005, di))[:, None]
    best = min(np.linspace(0, np.pi, 90), key=lambda t: np.ptp(u @ np.array((-np.sin(t), np.cos(t))))); R = np.array(((np.cos(best), -np.sin(best)), (np.sin(best), np.cos(best)))); u = u @ R; L = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get("vertex_index", L)
    if not o.data.uv_layers: o.data.uv_layers.new(name="UVMap")
    return ghi_uv(o, u[L])


def don_canh(o, goc=38): o.data.polygons.foreach_set("use_smooth", np.ones(len(o.data.polygons), bool)); o.data.set_sharp_from_angle(angle=math.radians(goc)); return o


def doi(o, d): o.data.transform(Matrix.Translation(d)); o.data.update(); return o


def lat_x(o): o.data.transform(Matrix.Scale(-1, 4, (1, 0, 0))); o.data.flip_normals(); return o


def xoa(L):
    for o in L: bpy.data.objects.remove(o, do_unlink=True)


def hieu(ten, a, b, c, soi):
    """Da quan chuoi: do nau sam."""
    n = Nut(ten); e, k = KL._ct(n); u, w = n.noise(16, 5, .6), n.noise(120, 5, .7); m = n.mix(srgb(a), srgb(b), n.ramp(n.mix(u, w, .45), (.34, 0), (.66, 1))); m = n.mix(m, srgb(c), n.math("MULTIPLY", e, n.ramp(w, (.35, .25), (.6, .85)))); m = n.mix(m, srgb("#070404"), n.math("MULTIPLY", k, .92)); return n.xong(m, n.mix(n.ramp(w, (.3, .52), (.7, .74)), .40, n.math("MULTIPLY", e, .5)), 0., n.math("ADD", n.math("MULTIPLY", w, .7), n.math("MULTIPLY", u, .4)), .5, .0012)


BLOOD = {"l": ([(.10, .20, .95), (.62, .10, .80), (-.42, .07, .55)], [(-.05, .16, .85), (.70, .08, .6)]), "r": ([(.235, .065, .90), (-.25, .08, .70), (.80, .08, .6)], [(.25, .070, .85), (-.35, .08, .6)])}
if XEM: reset(); OB = load_part("dao")
else:
    reset(); vang = dong("DongChan", cu=.66, xanh=.16, ban=.24, sang=.80); dc = hieu("DaChuoi", "#1C0D0B", "#42201C", "#775042", 0); c_ch, t_ch = chan_dao(vang); c_cu, t_cu = chuoi(dc, vang); mon(c_cu, 2.5, 8., 1., .72); cl, tl = luoi_dao("l", 310, BLOOD["l"]); cr, tr = luoi_dao("r", 720, BLOOD["r"]); print("dung xong %.0fs" % (time.time() - T0), "cao", {o.name: tris(o) for o in [c_ch, c_cu]}, sum(tris(o) for o in cl + cr), "thap", tris(tl), tris(tr), tris(t_ch) * 2, [tris(o) for o in t_cu], "O_", O_, "QJ", QJ, Q1J, JP, "LE", LE)
    for o in cr + [tr]: lat_x(o)
if NHANH:
    for o in [tl, tr, t_ch, *t_cu]: o.hide_render = True
    OB = cl + cr + [c_ch, c_cu] + [mirror_x(o) for o in (c_ch, c_cu)]
elif not XEM:
    SZ = 512 if NHO else 2048; T = 2048.; k = (T - 20) / (O_["x1"] - O_["x0"] - .04 + .002); lech = max(np.ptp(np.r_[q[abs(q[:, 0] - a) < .02][:, 1]]) for q in [np.vstack([EA, SA])] for a in np.linspace(O_["x0"] + .06, O_["x1"] - .05, 60)) * k + 50; y = 10 - (O_["y0"] + .02 - .046) * k          # mep day + le
    for i, o in enumerate((tl, tr)):
        u = lay_uv(o); s = np.round(u[:, 1] / 10); u[:, 1] -= s * 10; u = (u - (O_["x0"] + .02, 0)) * k + (10, 0); u[:, 1] += y + (i * 2 + s) * lech; ghi_uv(o, u / T)
    yt = max((lay_uv(o)[:, 1].max() for o in (tl, tr))) * T + 10; trai(t_ch); u = lay_uv(t_ch); u -= u.min(0); kc_ = min((T - 6 - yt) / u[:, 1].max(), 1.2 * k); P = verts(t_ch); P[:, 1] = 2 * DAO_Y - P[:, 1]; t2 = copy(t_ch, "t_chan2"); t2.data.vertices.foreach_set("co", P.astype(F4).ravel()); w2 = u.copy(); ghi_uv(t2, w2); t2.data.flip_normals(); w2 = lay_uv(t2); W = u[:, 0].max() * kc_
    ghi_uv(t_ch, (u * kc_ + (8, yt)) / T); ghi_uv(t2, (w2 * kc_ + (18 + W, yt)) / T); x = 28 + 2 * W; ys = yt; sc = min(1.35, (T - 8 - x - 20) / (k * sum(np.ptp(lay_uv(o)[:, 0]) for o in t_cu)))
    for o in t_cu: u = lay_uv(o); u -= u.min(0); u *= k * min(sc, (T - 6 - yt) / (k * u[:, 1].max())); ghi_uv(o, (u + (x, yt)) / T); print(o.name, "o UV", x, u.max(0)); x += u[:, 0].max() + 10
    print("px/m luoi %.0f chan %.0f | y luoi toi %.0f, x chan toi %.0f, chuoi toi y %.0f" % (k, kc_, yt, x, ys)); t_ch = join([t_ch, t2], "t_ch"); b = bmesh.new(); b.from_mesh(t_ch.data); bmesh.ops.remove_doubles(b, verts=[q for q in b.verts if abs(q.co.y - DAO_Y) < 1e-5], dist=1e-5); b.to_mesh(t_ch.data); b.free(); t_cu = join(t_cu, "t_cu"); nh = [([tl], cl), ([tr], cr), ([t_ch], [c_ch]), ([t_cu], [c_cu])]; low = []
    for i, ((t,), c) in enumerate(nh):
        don_canh(t, 40 if i > 1 else 32); t.vertex_groups.new(name="_%d" % i).add(list(range(len(t.data.vertices))), 1., "REPLACE")
        for o in [t] + c: doi(o, (0, i * 1.5, 0))
        low.append(t)
    lo = join(low, "dao"); hs_ = [o for _, c in nh for o in c]; print("cao tong", sum(tris(o) for o in hs_)); bake(lo, hs_, "dao", SZ, .009, 16 if NHO else 48); xoa(hs_); ph = []
    for i in range(4):
        o = copy(lo, "_p%d" % i); b = bmesh.new(); b.from_mesh(o.data); dl = b.verts.layers.deform.active; g = o.vertex_groups["_%d" % i].index; bmesh.ops.delete(b, geom=[v for v in b.verts if g not in v[dl]], context="VERTS"); b.to_mesh(o.data); b.free(); o.vertex_groups.clear(); ph.append(doi(o, (0, -i * 1.5, 0)))
    xoa([lo]); p2 = [mirror_x(o) for o in ph[2:]]; OB = [rigid(join([ph[0], ph[2], ph[3]], "dao_l"), "weapon_l"), rigid(join([ph[1], *p2], "dao_r"), "weapon_r")]; finish("dao", OB, 12000)

chon = next((a[6:] for a in sys.argv if a.startswith("--anh=")), "the,front,canh_l,chan_l").split(","); GH = ghost(("dao",)) if any(a in VIEW for a in chon) else []
VT = dict(song=dict(center=(1.52, DAO_Y, 2.85), width=1.95, dir=(-1, -.12, .15)), ben=dict(center=(1.52, DAO_Y, 2.6), width=2.5, dir=(1, 0, 0)), canh_l=dict(center=(1.66, DAO_Y, 2.72), width=2.35, dir=(0, -1, 0)), canh_r=dict(center=(-1.66, DAO_Y, 2.72), width=2.35, dir=(0, -1, 0)), sau_l=dict(center=(1.66, DAO_Y, 2.72), width=2.35, dir=(0, 1, 0)), sau_r=dict(center=(-1.66, DAO_Y, 2.72), width=2.35, dir=(0, 1, 0)), chan_l=dict(center=(1.42, DAO_Y, 1.93), width=.80, dir=(0, -1, 0)), chan_n=dict(center=(1.42, DAO_Y, 1.93), width=.80, dir=(-.6, -1, .25)), chan_s=dict(center=(1.42, DAO_Y, 1.93), width=.80, dir=(.5, 1, .2)), nui=dict(center=(1.21, DAO_Y, 1.47), width=.42, dir=(.3, -1, -.1)), van=dict(center=(1.70, DAO_Y, 2.75), width=.75, dir=(0, -1, 0)), mui=dict(center=(1.78, DAO_Y, 3.40), width=.80, dir=(.25, -1, .05)), khuyet=dict(center=(-1.86, DAO_Y, 2.90), width=.42, dir=(-.35, -1, .1)), nghieng=dict(center=(1.64, DAO_Y, 2.6), width=2.5, dir=(.9, -1, .2)), xa=dict(center=(0, 0, 1.9), width=8., dir=(.2, -1, .05)))
for a in chon:
    if a in VIEW: shoot("_dao_" + a, a, 1100)
    elif a in VT: shoot("_dao_" + a, px=1300, only=OB if a != "xa" else None, **VT[a])
