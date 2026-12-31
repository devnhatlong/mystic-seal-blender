"""Hai chan Hoang Hiep tu that lung tro xuong: quan vai xanh xam co nep khoeo, dem da quan cuon mat trong dau goi, giap goi vom co song + la chu V + canh qua tim ben ngoai, ong giap cang chan co song giua, tam bap da phia sau voi hai dai khoa, giay da nhieu lop va de roi.
Dung chan TRAI (+X) o the goc; tam thep (goi, la V, ong truoc) lam rieng tung ben (mop, gi khac nhau), cac mon con lai nuong mot lan roi soi guong sang phai.
Chay:  python chay.py bo_phan/chan.py [nhanh (chup ban cao, khong nuong)] [nuong=512] [chi=ong,goi,...] [chup=front,side,...]"""
from vat_lieu import *
import vat_lieu as VL
reset()
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
arg = lambda k, d=None: next((a.split("=", 1)[1] for a in AR if a.startswith(k + "=")), d)
NHANH, CO, CHI, CHUP = "nhanh" in AR, int(arg("nuong", 2048)), arg("chi"), [c for c in arg("chup", "").split(",") if c]
ST = float(arg("st", 1.9 if NHANH else 1.3))          # he so buoc luoi ban cao
lam = lambda k: not CHI or k in CHI.split(",")
bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)
HONG, GOI, CO_, NGON_ = (GOC[k + "_l"] for k in ("thigh", "calf", "foot", "ball"))
gs = lambda x, w: np.exp(-(np.asarray(x, float) / w) ** 2)
S1 = np.array([-1., 1, 1])


def cg(x, *p):
    """Noi suy cong qua cac diem (x, y) xep tang dan theo x, giu nguyen ngoai bien."""
    X, Y = np.array(sorted(p), float).T; m = np.gradient(Y, X); x = np.clip(x, X[0], X[-1]); i = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2); h = X[i + 1] - X[i]; t = (x - X[i]) / h
    return (2 * t ** 3 - 3 * t * t + 1) * Y[i] + (t ** 3 - 2 * t * t + t) * h * m[i] + (3 * t * t - 2 * t ** 3) * Y[i + 1] + (t ** 3 - t * t) * h * m[i + 1]


def kc(P, E):
    """Khoang cach tu P toi dam diem E."""
    E = np.asarray(E, float).reshape(-1, 3); t = KDTree(len(E))
    for i, e in enumerate(E): t.insert(e, i)
    t.balance(); f = t.find; return np.array([f(p)[2] for p in P])


# ================================================================== 1. hinh chan: truc va ban kinh (goc a do tu mat truoc, + ra phia ngoai)
cx = lambda z: cg(z, (0, .1415), (.082, .141), (.503, .123), (.72, .1115), (.935, .104))
cy = lambda z: cg(z, (0, .0105), (.082, .010), (.30, -.0075), (.42, -.0185), (.503, -.026), (.70, -.0265), (.935, -.025))
RX = lambda z: cg(z, (.05, .0530), (.12, .0512), (.16, .0508), (.20, .0540), (.25, .0620), (.30, .0685), (.35, .0720), (.40, .0710), (.44, .0700))
RF = lambda z: cg(z, (.05, .0560), (.12, .0508), (.16, .0494), (.20, .0517), (.25, .0563), (.30, .0605), (.35, .0640), (.40, .0650), (.44, .0650))
RB = lambda z: cg(z, (.05, .0530), (.12, .0510), (.16, .0510), (.20, .0560), (.25, .0660), (.30, .0750), (.34, .0770), (.38, .0725), (.42, .0680), (.44, .0670))


def quanh(a, z, rx, rf, rb): c = np.cos(a); return np.stack([cx(z) + rx * np.sin(a), cy(z) - np.where(c > 0, rf, rb) * c, z], -1)


ab = lambda a: np.abs(np.degrees(a))
xoan = lambda z: np.radians(7) * (1 - ss(.14, .40, z))          # song ong chan xoay nhe ra ngoai theo ban chan


def X_ong(a, z, d):
    """Mat ngoai ong giap truoc; d: khoang cach toi mep duoi (de loe)."""
    fl = .012 * (1 - ss(-.004, .046, d)) ** 1.3; b = a + xoan(z); rx, rf, rb = RX(z) + .0032 + fl * .8, RF(z) + .0032 + fl * 1.25, RB(z) + .0032 + fl * .5; X = quanh(b, z, rx, rf, rb); X[..., 1] -= .0115 * song_giua(rx * np.sin(a), .050, .0008) * (np.cos(a) > 0) * ss(1.0, .5, np.abs(a)) * (1 - .30 * ss(.370, .390, z)); return X


zb_ong = lambda a: .126 - .007 * np.minimum(ab(a) / 28, 1) - .042 * (1 - np.cos(a))
zt_ong = lambda a: .398 + .030 * ab(a) / 118
def ong(u, v):
    a, v = np.meshgrid(np.radians(-118 + 236 * np.asarray(u)), v); t, b = zt_ong(a), zb_ong(a); z = t + (b - t) * v; return X_ong(a, z, z - b)


def bap(u, v):
    """Tam bap phia sau: chui duoi hai mep ong truoc."""
    a, v = np.meshgrid(np.radians(97 + 166 * np.asarray(u)), v); c = np.cos(a - np.pi); t, b = .414 + .006 * c, .074 + .032 * c ** 2 * (c > 0); z = t + (b - t) * v; fl = .007 * (1 - ss(-.004, .035, z - b)) ** 1.3; k = np.minimum(a - np.radians(97), np.radians(263) - a); fl = fl * ss(np.radians(10), np.radians(38), k) - .0022 * ss(np.radians(26), np.radians(10), k); return quanh(a + xoan(z), z, RX(z) - .0006 + fl, RF(z), RB(z) - .0006 + fl)


zt_goi = lambda a: .556 - .034 * (ab(a) / 100) ** .85
zb_goi = lambda a: .421 + .032 * (ab(a) / 100) ** .9
def vom_goi(rho, chan=.19, p=2.8):
    """Mat cat vom goi: 1 o dinh, 0 tu rho = 1; chan vom loe thoai vao mat tam tren `chan` (nua cao 54 mm: khoang 10 mm) nen khong co ranh quanh vom."""
    b = 1 - chan; K = b ** p + chan * p * b ** (p - 1) / 2; t = np.clip(1 - rho, 0, 1); return np.where(t < chan, p * b ** (p - 1) / K / 2 / chan * t * t, 1 - np.minimum(rho, 1) ** p / K)
def goi(u, v):
    a, v = np.meshgrid(np.radians(-101 + 202 * np.asarray(u)), v); t, b = zt_goi(a), zb_goi(a); z = t + (b - t) * v; w = (z - b - .013) / (t - b - .026) * 2 - 1; goi.rho = ((ab(a) / 76) ** 2.35 + np.abs(w) ** 2.35) ** (1 / 2.35); dm = vom_goi(goi.rho); zc = z + .034 * (ab(a) / 100) ** .85 * v          # vom om theo hai mep chu V
    rx, rf = cg(zc, (.42, .0800), (.45, .0790), (.50, .0780), (.53, .0735), (.56, .0675)), cg(zc, (.42, .0800), (.45, .0770), (.50, .0745), (.53, .0705), (.56, .0650)); X = quanh(a, z, rx + .0125 * dm, rf + .0255 * dm, .074 + 0 * z); X[..., 1] -= (.0042 * song_giua(rx * np.sin(a), .034, .0008) * ss(0, .45, dm) + .0025 * song_giua(rx * np.sin(a), .040, .0010)) * (np.cos(a) > 0); return X


zl_la = lambda a: .361 + .052 * (ab(a) / 100) ** .92
def la(u, v):
    a, v = np.meshgrid(np.radians(-99 + 198 * np.asarray(u)), v); t, b = zb_goi(a) + .016, zl_la(a); z = t + (b - t) * v; X = quanh(a, z, .0728 + .0078 * v, .0722 + .0088 * v, .0728 + .005 * v); X[..., 1] -= (.0040 + .0022 * v) * song_giua(.078 * np.sin(a), .050, .0008) * (np.cos(a) > 0); return X


# canh qua tim: toa do cuc quanh dinh tan O, phi = 0 huong ra sau, 90 len tren
OC = np.array([.0, .004, .492])          # tam: x tinh tu mat goi
R_CANH = lambda f: cg(f, (-180, .014), (-130, .015), (-95, .020), (-80, .033), (-68, .052), (-54, .076), (-41, .092), (-30, .097), (-21, .087), (-14, .067), (-8, .058), (-1, .066), (11, .082), (26, .093), (41, .101), (52, .099), (62, .080), (76, .046), (92, .027), (115, .017), (150, .014), (180, .014))
def _phi(n):
    """n goc chia deu theo do dai vien canh, bat dau va ket thuc o phia truoc (180 do)."""
    f = np.linspace(-180, 180, 2000); r = R_CANH(f); p = np.stack([r * np.cos(np.radians(f)), r * np.sin(np.radians(f))], 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; return np.interp(np.linspace(0, L[-1], n), L, f)
def canh(f, v, r0=.004):
    f, v = np.meshgrid(f, v); R = R_CANH(f); r = r0 + (R - r0) * v; b, z = r * np.cos(np.radians(f)), r * np.sin(np.radians(f)); fn = -8; g = np.where(f > fn, (f - fn) / (85 - fn), (fn - f) / (fn + 85)).clip(0, 1); vom = np.sin(np.pi * g ** .85) * ss(.010, .055, r)
    x = cx(.492) + .0830 + .0060 * ss(.0, .04, b) - .16 * np.maximum(b - .035, 0) + .0068 * vom - .05 * np.maximum(z - .015, 0); return np.stack([x, cy(.492) + OC[1] + b, OC[2] + z], -1)


# dem da quan cuon mat trong goi: 8 cuon, cuon tren de len cuon duoi; tu goc -100 tro ra sau phong to ra ngoai mep giap goi (nhin thay tu truoc), hai cuon cuoi de len mep ong truoc va tam bap
Z_DEM, B_DEM, N_DEM = .662, .0365, 8
def dem_r(a, z):
    """Ban kinh ngoai cua lop vai (khong nep) tai goc a, cao do z."""
    return Q_RX(z), Q_RF(z), Q_RB(z)
def dem(u, v, cao=1.):
    """v tinh bang so cuon 0..N."""
    v0 = v[0]; u, v = np.meshgrid(u, v); i = np.minimum(np.floor(v), N_DEM - 1); f = v - i; z = Z_DEM - v * B_DEM + .009 * (v < v0 + .06) * (v0 >= N_DEM - 2); k = np.sin(i * 5.3 + 1) * .5 + .5; a0 = 111. if v0 >= N_DEM - 2 else 57.; a1 = 142 + 6 * k + (12 + 6 * k) * np.maximum(1 - np.abs(f - .62) / .62, 0); A = a0 + (a1 - a0) * u; a = -np.radians(A)
    h = (.0016 + .0058 * (.45 + .55 * f) * np.sqrt(np.maximum(1 - (np.maximum(f - .84, 0) / .16) ** 2, 0)) + .0030 * np.sin(np.pi * f)) * cao; h = h * (.45 + .55 * ss(0, .25, np.minimum(u * 1.6, 1 - u) + .02)); phong = np.where(i < 5, .0200, np.where(i < 6, .0170, .0110)) * (.86 + .22 * k) * (.72 + .28 * np.sin(np.pi * np.clip(f * .9 + .08, 0, 1)) ** .7); h = h + phong * ss(99 if a0 < 100 else 110, 116 if a0 < 100 else 125, A) * ss(a1 + 2, a1 - 26, A)
    rx, rf, rb = dem_r(a, z); q = ss(.4420, .4310, z) * (v0 >= N_DEM - 2); rx, rb = np.maximum(rx, (RX(z) + .0100 - .0045 * ss(120, 130, A)) * q), np.maximum(rb, (RB(z) + .0100 - .0045 * ss(120, 130, A)) * q); return quanh(a, z, rx + h, rf + h * .5, rb + h), f, i


# ------------------------------------------------------------------ quan
Q_RX = lambda z: cg(z, (.36, .0660), (.385, .0675), (.404, .0688), (.420, .0632), (.45, .0605), (.50, .0625), (.56, .0675), (.62, .0730), (.70, .0800), (.80, .0870), (.87, .0890))
Q_RF = lambda z: cg(z, (.36, .0630), (.385, .0640), (.404, .0650), (.420, .0600), (.45, .0560), (.50, .0580), (.56, .0635), (.62, .0720), (.70, .0820), (.80, .0950), (.87, .1000))
Q_RB = lambda z: cg(z, (.36, .0650), (.385, .0665), (.404, .0668), (.420, .0625), (.45, .0615), (.50, .0630), (.56, .0670), (.62, .0730), (.70, .0830), (.80, .0980), (.87, .1050))
ZH = .872          # day hong


def nep_quan(a, z, s, thap=False):
    """Do cao nep vai (met) theo goc a (rad) va cao do z, hat s."""
    A = np.degrees(a); c, d = np.cos(a), np.sin(a); q = lambda k, m, o: perlin(np.stack([c * k, d * k, z * m + o], -1), 31 + s); w = q(1.4, 9, 0); sau = ss(35, 110, np.abs((A + 180) % 360 - 180)); trong = 1 - .85 * ss(-52, -62, A) * ss(-172, -150, A) - .85 * ss(208, 218, A) * ss(308, 298, A)
    t = ((A - 180 + 180) % 360 - 180) / 75; f1 = 2 * np.pi * (z + .017 * t + .011 * t * t + .018 * q(.9, 5, 3)) / .064 + .9 * w; f2 = 2 * np.pi * (z - .020 * t + .008 * t * t + .016 * q(1.1, 5, 23)) / .052 + .8 * w + 2; b = ss(-.45, .45, t * (.9 if s % 2 else -.9) + 1.1 * q(.5, 6, 7)); k = np.clip(.88 + .8 * q(.7, 12, 13), .45, 1.2); h1 = (VL._gon(f1, .07) * b + VL._gon(f2, .07) * (1 - b)) * k * ss(.418, .458, z) * ss(.668, .585, z) * (.30 + .70 * sau) * .0062          # nep dun khoeo: to, mem, hai ho cheo nhau
    g = 4 * a + 26 * z + 5 * q(.8, 4, 11); h2 = VL._gon(g, .03) * np.clip(.4 + 1.5 * q(1.1, 5, 17), 0, 1.2) * ss(.56, .64, z) * .0050; h = (h1 + h2) * trong; return h * (.72 if thap else 1.)


def quan(no, ni, zp, zl, thap=False):
    """Hai ong quan lien hong. no + 1 cot nua ngoai, ni cot o day dung. Tra ve (V, F, uv goc mat, a, z, ben)."""
    s = np.linspace(0, 1, no + 1); q = np.linspace(0, 1, ni + 2)[1:-1]; n = no + 1 + ni; ao = np.radians(-50 + 280 * s); ai = np.radians(230 + 80 * q); a = np.r_[ao, ai]; b = np.pi * s; VV, FF, UU, AA, SS = [], [], [], [], []; k = 0; e = .92
    hr = lambda z: (cg(z, (.86, .182), (.90, .180), (.95, .176), (1.0, .168)), cg(z, (.86, .138), (.90, .142), (.95, .140), (1.0, .132)))
    Hz = [np.stack([hr(z)[0] * np.sin(b) ** e, -.012 - hr(z)[1] * np.sign(np.cos(b)) * np.abs(np.cos(b)) ** e, 0 * b + z], 1) for z in np.r_[zp, ZH]]; r = Hz[-1]; day_ = np.stack([0 * q, -.012 + hr(ZH)[1] * np.cos(np.pi * q), ZH - .030 * np.sin(np.pi * q) ** .7], 1); C = np.vstack([r, day_]); C[0, 0] = C[no, 0] = 0
    vz = lambda z: np.where(z > .64, .64 + (z - .64) * .30, np.where(z < .425, .425 + (z - .425) * .35, z)); W = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.stack([.070 * np.sin(np.r_[a, a[0] + 2 * np.pi]), .068 * np.cos(np.r_[a, a[0] + 2 * np.pi])], 1), axis=0), axis=1))]
    for t, sd in ((1, 0), (-1, 1)):
        P = np.vstack([np.vstack(Hz[:-1]).reshape(-1, 3)]); m0 = len(zp); V = [P]; L = []
        for z in np.r_[ZH, zl]:
            m = ss(ZH, .745, z); R = quanh(a, 0 * a + z, Q_RX(z), Q_RF(z), Q_RB(z)); X = C * (1 - m) + R * m; X[:, 2] = z + (C[:, 2] - ZH) * (1 - m); h = nep_quan(a, X[:, 2], sd * 9, thap) * ss(.0, .04, X[:, 0]); nr = np.stack([np.sin(a), -np.cos(a), 0 * a], 1); L.append(X + nr * h[:, None])
        V = np.vstack([P, np.vstack(L)]); mL = len(zl) + 1; F, U = [], []
        for i in range(m0):          # hong
            j = np.arange(no); A = i * (no + 1) + j; B = (i + 1) * (no + 1) + j if i < m0 - 1 else m0 * (no + 1) + j; F.append(np.stack([A, A + 1, B + 1, B], 1)); zz = np.r_[zp, ZH]; U.append(np.stack([np.stack([W[j], 0 * j + vz(zz[i])], 1), np.stack([W[j + 1], 0 * j + vz(zz[i])], 1), np.stack([W[j + 1], 0 * j + vz(zz[i + 1])], 1), np.stack([W[j], 0 * j + vz(zz[i + 1])], 1)], 1))
        o0 = m0 * (no + 1); zz = np.r_[ZH, zl]
        for i in range(mL - 1): j = np.arange(n); jj = (j + 1) % n; F.append(np.stack([o0 + i * n + j, o0 + i * n + jj, o0 + (i + 1) * n + jj, o0 + (i + 1) * n + j], 1)); U.append(np.stack([np.stack([W[j], 0 * j + vz(zz[i])], 1), np.stack([W[j + 1], 0 * j + vz(zz[i])], 1), np.stack([W[j + 1], 0 * j + vz(zz[i + 1])], 1), np.stack([W[j], 0 * j + vz(zz[i + 1])], 1)], 1))
        F, U = np.vstack(F), np.vstack(U) + (sd * .6, 0); aa = np.r_[np.tile(a[:no + 1], m0), np.tile(a, mL)]
        if t > 0: F, U = F[:, ::-1], U[:, ::-1]
        VV.append(V * (t, 1, 1)); FF.append(F + k); UU.append(U); AA.append(aa); SS.append(0 * aa + sd); k += len(V)
    return np.vstack(VV), np.vstack(FF), np.vstack(UU), np.concatenate(AA), np.concatenate(SS)


# ------------------------------------------------------------------ giay: vong cat xoe quat tu mui (dung) toi co chan (ngang)
_f2 = don((NGON_ - CO_) * (1, 1, 0)); _s2 = np.array([-_f2[1], _f2[0], 0.]); _g0 = CO_ * (1, 1, 0)
ra = lambda x, p, z: _g0 + _s2 * np.asarray(x)[..., None] + _f2 * np.asarray(p)[..., None] + np.array([0, 0, 1.]) * np.asarray(z)[..., None]          # (ngang +ra ngoai, toi truoc, cao) -> the gioi
VG = np.array([          # t: dinh p, dinh z, day p, day z, nua rong, lech, ha bung
    (.2165, .0215, .2165, .0130, .0060, -.0080, 0), (.2125, .0325, .2130, .0090, .0180, -.0078, .1), (.2030, .0420, .2040, .0070, .0285, -.0065, .2), (.1880, .0495, .1880, .0060, .0378, -.0045, .30), (.1660, .0560, .1600, .0060, .0452, -.0015, .35), (.1430, .0620, .1280, .0060, .0475, .0015, .36), (.1200, .0700, .0930, .0060, .0462, .0028, .36),
    (.0990, .0800, .0560, .0060, .0432, .0030, .36), (.0810, .0915, .0180, .0060, .0405, .0026, .32), (.0670, .1035, -.0200, .0065, .0388, .0015, .24), (.0585, .1140, -.0560, .0105, .0382, .0005, .14), (.0535, .1230, -.0590, .0390, .0386, 0, .06), (.0495, .1310, -.0555, .0700, .0376, 0, 0), (.0470, .1390, -.0480, .1000, .0374, 0, 0), (.0455, .1470, -.0405, .1260, .0385, .0005, 0), (.0470, .1600, -.0380, .1560, .0420, .0005, 0)])
_kt = np.arange(len(VG), dtype=float)
def giay(t, a):
    """t: so thu tu vong (0..15), a: goc quanh vong (0 = tren / truoc, pi = de / got). Tra ve toa do rieng (ngang, toi, cao)."""
    c = [cg(t, *zip(_kt, VG[:, i])) for i in range(7)]; k = np.cos(a); k = k - c[6] * (1 - k * k) * .9; x = c[5] + c[4] * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .86; return x, (c[0] + c[2]) / 2 + (c[0] - c[2]) / 2 * k, (c[1] + c[3]) / 2 + (c[1] - c[3]) / 2 * k


T_MUI, B_LOP, N_LOP = 4.15, 1.32, 4          # mep mui giay, be rong mot lop, so lop vat ngang mu ban chan
def lop_giay(t, a):
    """Cac lop da vat ngang: lop gan co chan de len lop gan mui. Tra ve (h met, khe, khoang cach t toi mep truoc cua lop, ma)."""
    t = t + .10 * np.cos(a) - .16 * np.cos(2 * a) * 0 + .05 * np.sin(a * 2 + 1); b = (t - T_MUI) / B_LOP; i = np.clip(np.floor(b), -1, N_LOP); f = b - i; mep = lambda f, w: np.sqrt(np.maximum(1 - (np.maximum(w - f, 0) / w) ** 2, 0)); h = np.where(i < 0, .0012 + .0010 * ss(-1.2, -2.6, b), np.where(i >= N_LOP, .0024 + .0014 * np.exp(-(b - N_LOP) / .7), .0040 - .0030 * f.clip(0, 1) ** 1.2)); h = np.where(i >= 0, h * mep(f, .11) + .0003, h); gan = np.where(i < N_LOP, 1 - (f if True else f), 9.); gan = np.where(i < 0, -b, gan); return h, np.where(gan < 9, np.exp(-gan / .085), 0), np.where(i >= 0, f * B_LOP, 9.), i


def de(th, hang):
    """De giay: th goc vien, hang [(thut vao, z)]. p = .079 + .1425 cos th."""
    c = np.cos(th); d = np.abs((np.degrees(th) + 180) % 360 - 180); w = cg(d, (0, .052), (23, .0535), (39, .0575), (54, .0565), (67, .0540), (85, .0440), (100, .0395), (114, .0385), (130, .0460), (146.6, .0555), (165, .0585), (180, .0585)); p = .0805 + .1420 * c; x = w * np.sin(th) + cg(p, (-.064, 0), (.06, .003), (.135, .002), (.19, -.0045), (.2225, -.008)); Q = np.stack([x, p], 1); T = np.roll(Q, -1, 0) - np.roll(Q, 1, 0); N = nm(np.stack([T[:, 1], -T[:, 0]], 1)); N = N * (1 if (N * (Q - Q.mean(0))).sum() > 0 else -1); R = []
    for v, z in hang: q = Q - N * v; R.append(ra(q[:, 0], q[:, 1], z + .0075 * ss(.150, .222, q[:, 1]) ** 1.6))
    return np.stack(R)


# ================================================================== 2. trong so
def can(o, loai, s="l"):
    P = verts(o); B = lambda k: k + "_" + s
    if loai in BONE: return rigid(o, loai)
    if loai == "ong": return rigid(o, B("calf"))
    if loai == "goi": w = .36 * ss(-.012, .052, P[:, 2] - GOI[2]); return set_weights(o, [B("calf"), B("thigh")], np.stack([1 - w, w], 1))
    if loai == "vai":          # quan va dem da: cung mot ham nen khong thung nhau
        X, z = np.abs(P[:, 0]), P[:, 2]; y = P[:, 1] - cy(z); hw = .060 - .012 * ss(-.03, .05, y); c = 1 - ss(GOI[2] - hw, GOI[2] + hw * 1.15, z); hg = np.maximum(ss(.835, .985, z), (1 - ss(.0, .055, X)) * ss(.72, .87, z)); L = ss(-.02, .02, P[:, 0]); t = (1 - c) * (1 - hg); return set_weights(o, ["pelvis", "thigh_l", "thigh_r", "calf_l", "calf_r"], np.stack([(1 - c) * hg, t * L, t * (1 - L), c * L, c * (1 - L)], 1))
    if loai == "giay":
        q = P - _g0; p, z = q @ _f2, P[:, 2]; b = ss(.118, .172, p + (z - .03) * .25); c = ss(.098, .152, z) * (1 - b); return set_weights(o, [B("foot"), B("ball"), B("calf")], np.stack([(1 - b) * (1 - c), b, c], 1))


def lat(o, ten):
    """Soi guong mot vat (da co trong so chan trai) sang chan phai."""
    q = mirror_x(o, ten)
    doi = {g.index: g.name[:-1] + {"l": "r", "r": "l"}[g.name[-1]] for g in q.vertex_groups if g.name[-2:] in ("_l", "_r")}
    for i in doi: q.vertex_groups[i].name = "#%d" % i
    for i, t in doi.items(): q.vertex_groups[i].name = t
    return q


# ================================================================== 3. vat lieu
def chinh(m, nhat=1., nhan=(1, 1, 1), nut=1., nham=1., phang=0., nen=(.40, .378, .335), ri=0.):
    """Chinh vat lieu cua thu vien sau khi tao: nhat = do bao hoa, nhan = he so mau, nut = do ro cac vet nut kho cua da(), nham = he so do nham, phang = tron ve mau nen cho bot loang lo, ri = phu gi nau do theo thuoc tinh gi_."""
    t = m.node_tree; p = next(x for x in t.nodes if x.type == "BSDF_PRINCIPLED"); q = p.inputs["Base Color"]; h = t.nodes.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = nhat; ra_ = q.links[0].from_socket
    if phang: y = t.nodes.new("ShaderNodeMix"); y.data_type = "RGBA"; y.inputs[0].default_value = phang; t.links.new(ra_, y.inputs[6]); y.inputs[7].default_value = (*nen, 1); ra_ = y.outputs[2]
    if ri:          # gi nau do: gi_ x nhieu
        a = t.nodes.new("ShaderNodeAttribute"); a.attribute_name = "gi_"; z = t.nodes.new("ShaderNodeTexNoise"); z.inputs["Scale"].default_value = 60; z.inputs["Detail"].default_value = 7; z.inputs["Roughness"].default_value = .68; z.inputs["Distortion"].default_value = .5; c = t.nodes.new("ShaderNodeTexCoord"); t.links.new(c.outputs["Object"], z.inputs["Vector"])
        e = t.nodes.new("ShaderNodeMath"); e.operation = "MULTIPLY_ADD"; t.links.new(z.outputs[0], e.inputs[0]); e.inputs[1].default_value = 1.5; e.inputs[2].default_value = -.80; f = t.nodes.new("ShaderNodeMath"); f.operation = "ADD"; t.links.new(e.outputs[0], f.inputs[0]); t.links.new(a.outputs["Fac"], f.inputs[1])
        g = t.nodes.new("ShaderNodeMapRange"); g.interpolation_type = "SMOOTHSTEP"; t.links.new(f.outputs[0], g.inputs[0]); g.inputs[1].default_value = .24; g.inputs[2].default_value = .95; g.inputs[4].default_value = ri; w = t.nodes.new("ShaderNodeMix"); w.data_type = "RGBA"; t.links.new(g.outputs[0], w.inputs[0]); t.links.new(ra_, w.inputs[6]); w.inputs[7].default_value = (.160, .074, .044, 1); ra_ = w.outputs[2]
    t.links.new(ra_, h.inputs["Color"]); x = t.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; x.blend_type = "MULTIPLY"; x.inputs[0].default_value = 1.; t.links.new(h.outputs[0], x.inputs[6]); x.inputs[7].default_value = (*nhan, 1); t.links.new(x.outputs[2], q)
    if nham != 1: q = p.inputs["Roughness"]; y = t.nodes.new("ShaderNodeMath"); y.operation = "MULTIPLY"; t.links.new(q.links[0].from_socket, y.inputs[0]); y.inputs[1].default_value = nham; t.links.new(y.outputs[0], q)
    if ri: q = p.inputs["Roughness"]; y = t.nodes.new("ShaderNodeMath"); y.operation = "MULTIPLY_ADD"; y.use_clamp = True; t.links.new(g.outputs[0], y.inputs[0]); y.inputs[1].default_value = .45; t.links.new(q.links[0].from_socket, y.inputs[2]); t.links.new(y.outputs[0], q)          # cho gi nham hon
    for v in t.nodes:
        if v.type == "TEX_VORONOI" and abs(v.inputs["Scale"].default_value - 46) < .1:
            for l in v.outputs["Distance"].links: l.to_node.color_ramp.elements[0].color = (nut, nut, nut, 1)
    return m


def thep_mem(ten, sang=1., toi=.30, gi=.8, bun=None, ban=.12, cu=.8):
    """Thep xam am, em nhu tranh phun (cung ho voi giap nguc va mu): loang mo rong, vet toi va gi keo dai theo chieu doc, mep tan mem. Doc 'gi_' (gi ve tay, gi_mem), 'lo_' (mang sang mem quanh song), 'sang_' (net kim loai moi lo). cu: mang gi nau 1-4 cm va do nham loang lo, cung kieu voi giap tay (thep_tay)."""
    n = Nut(ten); c, q = VL._ct(n); g = VL._gx(sang); nh, cg_ = VL._nh, VL._cg; x, x2 = VL._xuoc(n), VL._xuoc(n, 2.3); lon, vua, nho, min_ = n.noise(5, 3, .5, .4), n.noise(22, 5, .6, .4, (1, 1, .45)), n.noise(120, 5, .66), n.noise(420, 3, .6); soc = n.noise(40, 5, .60, .25, (1, 1, .16))
    m = n.mix(g("#7A7570"), g("#ABA59D"), n.ramp(n.mix(n.mix(lon, vua, .45), nho, .18), (.32, 0), (.68, 1))); m = n.mix(m, g("#4E4841"), nh(n, n.ramp(n.mix(n.noise(10, 5, .60, .6, (1, 1, .38)), soc, .30), (.50, 0), (.78, 1)), toi)); m = n.mix(m, g("#C9C4BB"), nh(n, n.ramp(n.mix(n.mix(vua, soc, .3), nho, .25), (.52, 0), (.70, 1)), .34)); m = n.mix(m, g("#D6D2CA"), nh(n, n.attr("lo_"), n.ramp(n.mix(vua, nho, .3), (.30, .45), (.62, 1.))))
    to_, vua_, nho_ = n.noise(17, 5, .58, .7), n.noise(44, 6, .66, .8), n.noise(130, 5, .68); f = n.mix(n.mix(to_, vua_, .45), nho_, .22); P, Q = n.ramp(f, (.46, 0), (.60, 1)), n.ramp(f, (.36, 1), (.47, 0)); m = n.mix(m, n.mix(m, (.62, .575, .525), 1., "MULTIPLY"), nh(n, P, cu)); m = n.mix(m, n.mix(m, (1.20, 1.20, 1.19), 1., "MULTIPLY"), nh(n, Q, cu))          # P: mang nau toi, Q: mang con sang
    a = n.attr("gi_"); f = nh(n, a, n.ramp(n.mix(soc, vua, .45), (.28, .40), (.70, 1.))); f = cg_(n, f, nh(n, nh(n, n.math("SUBTRACT", nho, .5), .45), n.ramp(a, (.05, 0), (.4, 1)))); loang = nh(n, n.ramp(f, (.04, 0), (.80, 1)), gi); dam = nh(n, n.ramp(f, (.58, 0), (1., 1)), gi)          # ramp rong: gi loang mem, khong co mep
    m = n.mix(m, g("#7E5845"), nh(n, loang, .80)); m = n.mix(m, n.mix(srgb("#5C3F30"), srgb("#3A281E"), n.ramp(n.mix(min_, nho, .5), (.40, 0), (.60, 1))), nh(n, dam, .62))
    e = nh(n, c, n.ramp(vua, (.25, .45), (.55, 1.))); m = n.mix(m, g("#E6E2D8"), nh(n, e, .85)); xx = nh(n, n.math("MAXIMUM", x, nh(n, x2, .6)), .34); m = n.mix(m, g("#DAD6CC"), nh(n, xx, .50)); m = n.mix(m, g("#F0ECE2"), n.attr("sang_")); kk = nh(n, n.ramp(q, (.05, 0), (.65, 1)), .78); m = n.mix(m, srgb("#15110D"), kk)
    r = cg_(n, n.ramp(n.mix(vua, nho, .4), (.34, .40), (.66, .60)), cg_(n, nh(n, P, .12 * cu), nh(n, Q, -.05 * cu))); r = n.mix(r, .78, n.math("MAXIMUM", kk, loang)); r = n.mix(r, .33, nh(n, n.math("MAXIMUM", e, n.attr("sang_")), .7)); r = cg_(n, r, nh(n, n.math("SUBTRACT", min_, .5), .10)); mt = n.mix(n.mix(1., .35, nh(n, kk, .8)), .25, n.math("MAXIMUM", dam, nh(n, loang, .55)))
    h = n.math("SUBTRACT", cg_(n, nh(n, vua, .24), cg_(n, nh(n, nho, .16), nh(n, dam, .12))), nh(n, xx, .35)); m, r, mt = VL._phu(n, m, r, mt, q, 0., ban, bun); return n.xong(m, r, mt, h, .28, .0014)


def gi_mem(o, P, C, seed=0, chay=3.2, them=0.):
    """Ve gi mem vao 'gi_': C = [(x, y, z, ban kinh, do dam)], moi dom tan dan va chay xuong duoi dai gap `chay` lan; bo mep bang nhieu keo doc."""
    g = np.zeros(len(P)) + them; w = P + .010 * np.stack([fbm(P * (1, 1, .35), 40, 3, seed=seed + i) for i in (1, 2, 3)], 1)
    for x, y, z, b, k in C: q = w - (x, y, z); q[:, 2] = np.where(q[:, 2] < 0, q[:, 2] / chay, q[:, 2]); g = np.maximum(g, 0) + k * np.exp(-(np.linalg.norm(q, axis=1) / b) ** 1.8)
    return paint(o, "gi_", (g * (1 + .55 * fbm(P * (1, 1, .20), 38, 4, seed=seed + 7))).clip(0, 1))


def bot_khe(o, w):
    """Bot mau toi khe ban trong 'mon' (kenh G) theo w (n,) 0..1."""
    a = o.data.color_attributes["mon"]; n = len(a.data); c = np.empty(n * 4, F4); a.data.foreach_get("color", c); c = c.reshape(-1, 4); c[:, 1] *= 1 - w; a.data.foreach_set("color", c.ravel())


M = {}
def vl(k):
    if k not in M: M[k] = dict(
ong=lambda: thep_mem("ThepOng", .87, toi=.40, gi=.9, bun=.055, cu=.72), la=lambda: thep_mem("ThepLa", .88, toi=.32, cu=.60), goi=lambda: thep_mem("ThepGoiC", .91, toi=.28, cu=.58), canh=lambda: thep_mem("ThepCanh", .89, toi=.32, cu=.60),
        dinh=lambda: thep("ThepDinhC", cu=.8, gi=.5, sang=.8), khoa=lambda: thep("ThepKhoaC", cu=1., gi=.6, ban=.5, sang=.50), bap=lambda: chinh(da("DaBap", ("#2E2018", "#66503F", "#A38B76"), mon_=.40, ban=.18, bun=.075, k=.20), .92, (1., .97, .95), nut=.12, nham=.82), dai=lambda: da("DaDaiC", "do", mon_=.45), dem=lambda: chinh(da("DaDem", ("#1A120E", "#4A372C", "#836853"), mon_=.45, ban=.25), nut=.3),
        giay=lambda: chinh(da("DaGiayC", ("#2A1E17", "#614D3E", "#96806C"), mon_=.55, ban=.22, bun=.028, k=.4), .88, (.68, .64, .61), nut=.10, nham=1.08), de=lambda: da("DaDe", ("#17110D", "#352A22", "#5E5044"), mon_=.5, ban=.6, bun=.022), vai=lambda: chinh(VL._vai("VaiQuan", "#23292A", "#535C5D", "#858A84", 1, .0011, .6, .35, 0., None, .45, sang=1., nhat=.28), .60, (1.16, 1.13, 1.07)))[k]()
    return M[k]


# ================================================================== 4. dung tung mon (cao, thap)
CAO, THAP = {}, {}          # ten -> [(vat, loai trong so, ben)]
def them(k, ten, hi=None, lo=None, loai="ong", s="l", kd=1.):
    """kd: mat do anh cua ban thap."""
    if hi: can(hi, loai, s); CAO.setdefault(k, []).append(hi)
    if lo:
        can(lo, loai, s); u = np.empty(len(lo.data.loops) * 2, F4); d = lo.data.uv_layers.active.data; d.foreach_get("uv", u); d.foreach_set("uv", u * kd); lo["phan"] = k; THAP.setdefault(k, []).append(lo)


def b_(L, w, buoc, k=7): return tham_mep(L, w, max(int(L / (buoc * ST * .001)), 8), k if ST < 1.5 else 5)
def don_vi(U, m): return np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(U)), U)
def tk(*v): return np.array(v, float)          # moc tay cho ban thap


def dinh_ong(ham, u, v, s): X = ham(tk(u), tk(v))[0, 0]; e = 1e-3; a, b = ham(tk(u - e, u + e), tk(v))[0], ham(tk(u), tk(v - e, v + e))[:, 0]; N = nm(np.cross(a[1] - a[0], b[1] - b[0])); X0 = np.array([cx(X[2]), cy(X[2]), X[2]]); N = N * (1 if N @ (X - X0) > 0 else -1); return (X, N) if s == "l" else (X * S1, N * S1)


def thep_tam(k, ten, ham, uh, vh, ul, vl_, s, day, cuon, moi, loai, ngoai=(0, -1, 0), cao=.5, kd=1., canh_=1., mep="tdlr"):
    """Tam thep mot ben: moi(o, P, N, X) khac hoa tiet cho ban cao."""
    g = S1 if s == "r" else 1; X = ham(uh, vh) * g; hi = tam_giap(ten + "_h", X, day, cuon, mep=mep, ngoai=ngoai, trong=.018, cao=cao); w = moi(hi, verts(hi), normals(hi), X, 0 if s == "l" else 1); mon(hi, canh=canh_); w is not None and bot_khe(hi, w); lo = tam_giap(ten, ham(ul, vl_) * g, day, cuon, mep=mep, ngoai=ngoai, trong=.012, thap=True, cao=cao); them(k, ten, hi, lo, loai, s, kd); return hi, lo


def day_min(C, b=.0004): C = np.asarray(C, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; t = np.linspace(0, L[-1], int(L[-1] / b)); return np.stack([np.interp(t, L, C[:, i]) for i in range(3)], 1)
giua = lambda X, a=0, b=None: day_min(X[a:b, X.shape[1] // 2] if X.shape[1] % 2 else .5 * (X[a:b, X.shape[1] // 2] + X[a:b, X.shape[1] // 2 - 1]))
vien4 = lambda X: np.vstack([day_min(c, .0007) for c in (X[0], X[-1], X[:, 0], X[:, -1])])          # diem day dac tren bon mep
nua = lambda *v: tk(*[-x for x in v[::-1] if x], *v) * .5 + .5          # doi xung quanh giua: 0..1 -> u


LOW_ONG = dict(u=nua(0, .09, .19, .30, .42, .54, .66, .78, .89, .968, 1), v=tk(0, .022, .11, .22, .33, .44, .55, .66, .76, .85, .92, .975, 1))
def moi_ong(o, P, N, X, r):
    d = kc(P, vien4(X)); sx = -1 if r else 1; k = kc(P, giua(X)); xa = ss(.006, .024, k); h, sg = vet_chem(P, N, 4, (.03, .08), .0015, seed=11 + r * 5); m = mop(P, N, 5, (.022, .046), seed=21 + r); khac(o, h * .00012 * xa + m * .0011 * xa + bua(P, 30, r) * .00035 * xa + .0007 * fbm(P, 11, 2, seed=r) * xa)
    C = [(.098, -.075, .356, .028, .95), (.158, -.075, .368, .018, .85), (.186, -.032, .356, .028, .90), (.189, .002, .305, .024, .70), (.100, -.058, .235, .016, .45), (.172, -.018, .165, .020, .50), (.080, -.020, .330, .022, .55)] if not r else [(-.090, -.072, .372, .040, 1.0), (-.112, -.082, .335, .026, .70), (-.080, -.045, .300, .034, .80), (-.104, -.062, .240, .026, .75), (-.182, -.046, .362, .028, 1.05), (-.191, -.010, .335, .028, 1.0), (-.180, -.034, .285, .024, .80), (-.170, -.012, .165, .020, .75)]
    gi_mem(o, P, C, seed=r, them=.42 * np.exp(-np.maximum(d, 0) / .006)); a = o.data.color_attributes["gi_"]; c = np.empty(len(P) * 4, F4); a.data.foreach_get("color", c); paint(o, "gi_", c[::4] * (1 - .92 * np.exp(-(k / .007) ** 2)))
    vn = fbm(P * (1, 1, .5), 34, 3, seed=4 + r); paint(o, "sang_", np.maximum(sg * .16, (.80 + .35 * vn).clip(.45, 1) * np.exp(-(k / .0015) ** 2))); paint(o, "lo_", (.62 + .7 * vn).clip(.25, 1) * np.exp(-(k / .0062) ** 1.4))          # song giua: net sang manh suot chieu dai, quang mon mem hai ben
    tren = kc(P, la(np.linspace(0, 1, 60), tk(1.)).reshape(-1, 3) * (sx, 1, 1)); ben = kc(P, np.vstack([day_min(X[:, 0]), day_min(X[:, -1])])); paint(o, "ban_", .60 * np.exp(-tren / .009) + .35 * np.exp(-np.maximum(d, 0) / .003) + .55 * np.exp(-ben / .007)); o.data.materials.append(vl("ong"))


LOW_GOI = dict(u=nua(0, .07, .16, .26, .36, .46, .57, .68, .80, .955, 1), v=tk(0, .045, .105, .16, .24, .34, .45, .56, .67, .77, .85, .90, .955, 1))
def moi_goi(o, P, N, X, r):
    q = X.shape[0] * X.shape[1]; rho = np.r_[goi.rho.ravel(), np.full(len(P) - q, 9.)]; d = kc(P, vien4(X)); td = kc(P, np.vstack([day_min(X[0]), day_min(X[-1])])); k = kc(P, giua(X, len(X) // 7, -len(X) // 7)); xa = ss(.004, .018, k); h, sg = vet_chem(P, N, 4, (.02, .055), .0009, seed=5 + 3 * r); m = mop(P, N, 3, (.018, .034), seed=8 + 5 * r); khac(o, vanh(td, .0125, "vat") * .0014 * (d > .0) + vanh(td, .0140, "khac") * .0010 + h * .00012 + m * .0006 * xa + bua(P, 34, r) * .0003 * xa)
    gi_mem(o, P, [(*X[len(X) // 2, 8], .015, .6), (*X[len(X) // 2, -8], .015, .6), (*X[int(len(X) * .72), int(X.shape[1] * (.74 if r else .30))], .016, .35)], seed=3 + r, chay=2., them=.30 * np.exp(-np.maximum(d, 0) / .004)); vn = fbm(P, 34, 3, seed=9 + r)
    paint(o, "sang_", np.maximum(sg * .3, (.72 + .4 * vn).clip(.3, 1) * np.exp(-(k / .0013) ** 2))); paint(o, "lo_", np.maximum((.55 + .7 * vn).clip(.1, 1) * np.exp(-(k / .0060) ** 1.4), .40 * (1 - ss(.0, .62, rho)) * (.75 + vn).clip(.2, 1.2))); paint(o, "ban_", .55 * gs(td - .0145, .0018) + .4 * np.exp(-d / .003)); o.data.materials.append(vl("goi")); return ss(1.35, 1.15, rho) * ss(.0150, .0185, td) * .85          # chan vom: khong ban toi


LOW_LA = dict(u=nua(0, .10, .27, .45, .63, .81, .955, 1), v=tk(0, .30, .56, .90, 1))
def moi_la(o, P, N, X, r):
    d = kc(P, vien4(X)); td = kc(P, day_min(X[-1])); h, sg = vet_chem(P, N, 3, (.02, .05), .0010, seed=15 + r); khac(o, vanh(td, .0100, "khac") * .0010 + h * .00012 + mop(P, N, 2, (.010, .020), seed=3 + r) * .0016 + bua(P, 36, 5 + r) * .0003); sx = -1 if r else 1; tren = kc(P, goi(np.linspace(0, 1, 60), tk(1.)).reshape(-1, 3) * (sx, 1, 1))
    k = kc(P, giua(X)); gi_mem(o, P, [(*X[len(X) // 2, 9], .018, .6), (*X[len(X) // 2, -9], .018, .6)], seed=6 + r, chay=1.6, them=.34 * np.exp(-np.maximum(d, 0) / .004)); vn = fbm(P, 34, 3, seed=19 + r); paint(o, "sang_", np.maximum(sg * .3, (.60 + .4 * vn).clip(.2, 1) * np.exp(-(k / .0013) ** 2))); paint(o, "lo_", (.45 + .7 * vn).clip(.1, 1) * np.exp(-(k / .0055) ** 1.4)); paint(o, "ban_", .75 * np.exp(-tren / .006) + .45 * np.exp(-d / .003)); o.data.materials.append(vl("la"))


for s in "lr":
    if lam("ong"): thep_tam("ong_" + s, "Ong_" + s, ong, b_(.33, .007, 1.35), b_(.31, .007, 1.35), LOW_ONG["u"], LOW_ONG["v"], s, .0024, .0050, moi_ong, "ong", cao=.55, canh_=.72)
    if lam("goi"): thep_tam("goi_" + s, "Goi_" + s, goi, b_(.27, .006, 1.05), b_(.15, .006, 1.0), LOW_GOI["u"], LOW_GOI["v"], s, .0024, .0046, moi_goi, "goi", cao=.55, kd=1.12, canh_=.8)
    if lam("goi"): thep_tam("la_" + s, "La_" + s, la, b_(.27, .005, 1.05), b_(.085, .005, 1.0), LOW_LA["u"], LOW_LA["v"], s, .0022, .0042, moi_la, "ong", cao=.55, kd=1.12, canh_=.8, mep="dlr")
bao("thep rieng tung ben")
if lam("goi"):          # canh qua tim, dung chung hai ben
    X = canh(_phi(int(420 / ST)), b_(.08, .005, .8)); hi = tam_giap("Canh_h", X, .0024, .0044, mep="d", ngoai=(1, 0, 0), cao=.6, trong=None); P, N = verts(hi), normals(hi); d = kc(P, day_min(X[-1])); q = P - (cx(.492), cy(.492) + OC[1], OC[2]); r = np.hypot(q[:, 1], q[:, 2]); f = np.degrees(np.arctan2(q[:, 2], q[:, 1])); ran = -.0022 * gs((np.radians(f + 8)) * r, .0022) * ss(.012, .025, r)
    h, sg = vet_chem(P, N, 4, (.02, .05), .0014, seed=4); khac(hi, vanh(d, .0095, "khac") * .0011 + ran + h * .0002 + mop(P, N, 2, (.010, .018), seed=5) * .0016 + bua(P, 45) * .0004); gi_mem(hi, P, [(cx(.492) + .085, cy(.492) + OC[1], OC[2], .018, .75)], seed=9, chay=1.6, them=.34 * np.exp(-np.maximum(d, 0) / .004)); paint(hi, "sang_", sg * .2); paint(hi, "ban_", .7 * gs(ran / .0022 + 1, .5) + .7 * gs(d - .0095, .002)); mon(hi); hi.data.materials.append(vl("canh"))
    lo = tam_giap("Canh", canh(_phi(35), tk(0, .30, .62, .92, 1)), .0024, .0044, mep="d", ngoai=(1, 0, 0), trong=None, thap=True, cao=.6); them("canh", "Canh", hi, lo, "ong")
if lam("bap"):
    uh, vh = b_(.19, .006, 1.3), b_(.33, .008, 1.3); X = bap(uh, vh); hi = tam_giap("Bap_h", X, .0034, .0070, mep="td", ngoai=(0, 1, 0), trong=.018, cao=.42); P, N = verts(hi), normals(hi); d = kc(P, vien4(X)); td = kc(P, np.vstack([day_min(X[0]), day_min(X[-1])])); a = np.arctan2(P[:, 0] - cx(P[:, 2]), P[:, 1] - cy(P[:, 2])); kh, ch = khau(td - .0115, a * .07)
    khac(hi, kh * .0009 + nhan_da(P, 42, seed=3) * .0003 + mop(P, N, 5, (.014, .03), seed=6) * .0018 + .0011 * fbm(P, 14, 3) + .0008 * np.minimum(vet_chem(P, N, 5, (.03, .08), .0012, seed=9)[0], 0)); paint(hi, "chi_", ch); paint(hi, "ban_", .6 * np.exp(-d / .004) + .5 * gs(td - .0085, .002)); mon(hi); hi.data.materials.append(vl("bap"))
    lo = tam_giap("Bap", bap(tk(0, .08, .17, .28, .39, .50, .61, .72, .83, .92, 1), tk(0, .028, .11, .22, .34, .46, .58, .70, .82, .91, .97, 1)), .0034, .0070, mep="td", ngoai=(0, 1, 0), trong=.012, thap=True, cao=.42); them("bap", "Bap", hi, lo, "ong")
bao("canh, bap")
if lam("dem"):
    for i0, i1 in ((0, N_DEM - 2), (N_DEM - 2, N_DEM)):
        u, v = b_(.14, .004, 1.1), np.concatenate([i + np.r_[np.linspace(0, .84, int(30 / ST)), np.linspace(.87, .9995, int(14 / ST))] for i in range(i0, i1)]); X, f, i = dem(u, v); hi = tam_giap("Dem_h", X, .0026, .002, mep="", ngoai=(-1, .3, 0), trong=.012); P, N = verts(hi), normals(hi); n = X.shape[0] * X.shape[1]; g = lambda A, b=0.: np.r_[np.broadcast_to(A, X.shape[:2]).ravel(), np.full(len(P) - n, b)]
        kh, ch = khau(g((1 - f) * B_DEM, 9.) - .0058, g(u[None] * .14)); khac(hi, kh * .0010 + nhan_da(P, 60, seed=5, huong=(0, 0, 1)) * .0004 + .0009 * fbm(P * (1, 1, 2.), 40, 2, seed=2) + g(.0005 * VL._gon(np.degrees(np.arctan2(X[..., 0] - .12, X[..., 1])) * .8 + i * 3) * gs(f - .5, .35))); paint(hi, "chi_", ch); mon(hi, them=g(np.exp(-f / .10) * (v[:, None] > i0 + .5) * .9, .5)); hi.data.materials.append(vl("dem"))
        vv = np.concatenate([i + tk(.02, .20, .42, .65, .86, .985) for i in range(i0, i1)]); lo = tam_giap("Dem", dem(tk(0, .20, .40, .51, .62, .73, .84, .93, 1) if i0 == 0 else tk(0, .18, .38, .58, .78, .92, 1), vv)[0], .0026, .002, mep="", ngoai=(-1, .3, 0), trong=.0, thap=True); them("dem", "Dem", hi, lo, "vai")
if lam("dai"):
    t1, t2 = tam_giap("_t1", ong(LOW_ONG["u"], LOW_ONG["v"]), .002, .005, thap=True, trong=0., cao=.55), tam_giap("_t2", bap(np.linspace(0, 1, 13), np.linspace(0, 1, 13)), .002, .007, mep="td", ngoai=(0, 1, 0), thap=True, trong=0., cao=.42); S = mat_cua(t1, t2); [bpy.data.objects.remove(o) for o in (t1, t2)]
    vong = lambda z, a0, a1, ng=.0: np.array([quanh(np.radians(a) + xoan(z), z + ng * np.cos(np.radians(a)), RX(z) + .006, RF(z) + .006, RB(z) + .006) for a in np.linspace(a0, a1, 11)])
    for k, (z, w, ak) in enumerate(((.318, .0265, 127), (.166, .0205, 125))):
        C = vong(z, 82, 262, .003); hd, ld = day_da("Dai%d_h" % k, C, w, .0034, S=S, mat=vl("dai"), duoi="nhon", dau="nhon", seed=k), day_da("Dai%d" % k, C, w, .0034, S=S, thap=True, duoi="nhon", dau="nhon", doan=13); them("dai", "Dai%d" % k, hd, ld, "ong")
        C2 = vong(z + .0015, ak + 3, ak - 26, .003); Q, Nq = S(C2); t_ = np.linspace(0, 1, 11); C2 = Q + Nq * np.interp(t_, [0, .2, .55, 1], [.0046, .0050, .0046, .0062])[:, None]; C3 = np.stack([np.polyval(np.polyfit(t_, C2[:, i], 3), t_) for i in range(3)], 1); C2 = C3 + nm(Nq.mean(0)) * max(0., (.0040 - ((C3 - Q) * Nq).sum(1)).max());          # duong luoi dai lam muot, khong gay o mep ong giap
        hd, ld = (day_da("Luoi%d" % k, C2, w * .92, .0028, ngoai=(1, .35, 0), mat=vl("dai") if not t else None, duoi="nhon", treo=True, thap=t, seed=5 + k, doan=9 if t else None) for t in (False, True)); them("luoi", "Luoi%d" % k, hd, ld, "ong", kd=1.7)
        Q, Nq = S(vong(z, ak, ak - 8, .003)[[0, -1]]); K = (Q[0] + Nq[0] * .0042, Q[1] - Q[0], Nq[0], w); them("khoa", "Khoa%d" % k, khoa("Khoa%d_h" % k, *K, r=.0023, mat=vl("khoa"), mat_da=vl("dai")), khoa("Khoa%d" % k, *K, r=.0023, thap=True), "ong")
bao("dem, dai")
if lam("dinh"):
    D = {"goi": [], "ong": []}
    for u, v, ham, k, r in ((.055, .52, goi, "goi", .0046), (.945, .52, goi, "goi", .0046), (.06, .62, la, "ong", .0040), (.94, .62, la, "ong", .0040), (.045, .075, ong, "ong", .0036), (.955, .075, ong, "ong", .0036)): X, N = dinh_ong(ham, u, v, "l"); D[k].append((X + N * .0006, N, r))
    X = canh(tk(0.), tk(0.))[0, 0]; D["ong"].append((np.array([X[0] + .0006, cy(.492) + OC[1], OC[2]]), np.array([1., 0, 0]), .0076))
    for a in (82, 262):
        for z in (.318, .166): Q, Nq = S(quanh(np.radians(a) + xoan(z), np.array([z + .003 * np.cos(np.radians(a))]), RX(z) + .006, RF(z) + .006, RB(z) + .006)); T = np.array([math.cos(math.radians(a)), math.sin(math.radians(a)), 0]) * (1 if a < 180 else -1); D["ong"].append((Q[0] + Nq[0] * .0036 + T * .010, Nq[0], .0036))
    for k, L in D.items():
        for i, (c, n, r) in enumerate(L): them("dinh", "Dinh", dinh_tan("Dinh_h", c, n, r, mat=vl("dinh")), dinh_tan("Dinh", c, n, r, thap=True), k)
if lam("giay"):
    m, n = int(430 / ST), int(380 / ST); t, a = np.meshgrid(np.r_[np.linspace(0, 1, int(m * .10), False), np.linspace(1, 15, int(m * .9))], np.linspace(0, 2 * np.pi, n, False), indexing="ij"); x, p, z = giay(t, a); X = ra(x, p, z); hi = vo("Giay_h", X); P = verts(hi); k = t.size; g = lambda A, b=0.: np.r_[np.asarray(A).ravel(), np.full(len(P) - k, b)]; h, khe, f, i = lop_giay(t, a); s = _dai(X, 1).ravel() if False else (np.sin(a) * .045 + a * .02).ravel()
    e = np.gradient(X, axis=0); dt = np.linalg.norm(e, axis=-1) / np.gradient(t, axis=0); vong_ = np.concatenate([np.zeros((m // 1 * 0 + len(t), 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=-1), 1)], 1); kh, ch = khau((f * dt).ravel() - .0052, vong_.ravel(), .0058)          # duong chi sau mep tung lop
    got = 1 - np.sqrt(((p + .070) / .062) ** 2 + ((z - .010) / .076) ** 2); dg = got * .055; hg = .0018 * ss(0, .0016, dg); kg, cg_ = khau(dg.ravel() - .0050, (np.arctan2(z - .01, p + .07) * .065).ravel(), .0058); q = p.ravel() * 0 + 1; bep = ((nep_ep((p - .095) / .075, 5, a=a) * .0011) * ss(-.3, .3, np.cos(a))).ravel()
    deform(hi, lambda P, N: P + N * (g(h.ravel() + hg.ravel() + np.where(dg.ravel() > .003, kg, 0) * .0009 + np.where(dg.ravel() < 0, kh, 0) * .0009 + bep) + nhan_da(P, 60, seed=2) * .0004 + .0011 * fbm(P, 24, 3, seed=4) + .0004 * np.minimum(vet_chem(P, N, 6, (.015, .04), .0010, seed=3)[0], 0))[:, None]); paint(hi, "chi_", g(np.where(dg.ravel() > .003, cg_, np.where(dg.ravel() < 0, ch, 0)))); vien_de = np.exp(-np.maximum(P[:, 2] - .0125 - .0075 * ss(.150, .222, (P - _g0) @ _f2) ** 1.6, 0) / .0035)
    paint(hi, "ban_", .75 * vien_de); mon(hi, them=np.maximum(g(np.maximum(khe, np.where(dg < 0, np.exp(dg / .0011), 0)).ravel() * .85), .6 * vien_de)); hi.data.materials.append(vl("giay"))
    NA = 26; e_ = lambda k: (T_MUI + k * B_LOP); hang = np.r_[.55, 1.35, 2.3, 3.3, np.concatenate([(e_(k) - .06, e_(k) + .17) + ((e_(k) + .72,) if k < N_LOP else ()) for k in range(N_LOP + 1)]), 10.3, 10.9, 11.6, 12.3, 13.1, 14, 15]; A = np.linspace(0, 2 * np.pi, NA, False); tt, aa = np.meshgrid(np.r_[0, hang], A, indexing="ij"); x, p, z = giay(tt, aa); X = ra(x, p, z); hl = lop_giay(tt, aa)[0] + .0018 * ss(0, .003, (1 - np.sqrt(((p + .070) / .062) ** 2 + ((z - .010) / .076) ** 2)) * .055)
    lo = vo("Giay", X, nap=False, uvm=False); deform(lo, lambda P, N: P + N * hl.ravel()[:, None]); bm = bmesh.new(); bm.from_mesh(lo.data); bm.verts.ensure_lookup_table(); bm.verts.index_update(); xa = [f for f in bm.faces if all((v.index % NA) in range(10, 17) and v.co.z < .0105 and 3 < v.index // NA < 11 for v in f.verts)]; bmesh.ops.delete(bm, geom=xa, context="FACES"); bm.verts.ensure_lookup_table(); mu = [bm.verts[i] for i in range(NA)]; f = bm.faces.new(mu); f.normal_update(); lay = bm.loops.layers.uv.active; f.smooth = True
    for l in f.loops: an = l.vert.index / NA * 2 * np.pi; l[lay].uv = (-.03 + .006 * math.cos(an), .06 + .006 * math.sin(an))
    if f.normal @ Vector(_f2) < 0: f.normal_flip()
    bmesh.ops.triangulate(bm, faces=[f]); bm.to_mesh(lo.data); bm.free(); them("giay", "Giay", hi, lo, "giay")
    # de
    zz = [(.020, .0128), (.0035, .0132), (.0012, .0128), (.0002, .0112), (0, .0095), (0, .0072), (.0008, .0066), (0, .0060), (0, .0040), (.0006, .0020), (.0020, .0006), (.0040, 0), (.020, 0)]; q = np.array(zz); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; ll = np.unique(np.r_[np.linspace(0, L[-1], int(90 / ST)), L]); q = np.stack([np.interp(ll, L, q[:, i]) for i in (0, 1)], 1); th = np.linspace(0, 2 * np.pi, int(620 / ST), False); X = de(th, q); hi = vo("De_h", X); P = verts(hi); k = X.shape[0] * X.shape[1]; g = lambda A: np.r_[np.broadcast_to(A, X.shape[:2]).ravel(), np.zeros(len(P) - k)]
    kh, ch = khau(g(np.where(ll < L[4], q[:, 0], 9.)[:, None]) - .0040, g(np.cumsum(np.linalg.norm(np.roll(X[5], -1, 0) - X[5], axis=1))[None]), .0062); deform(hi, lambda P, N: P + N * (kh * .0008 + (.0005 * fbm(P, 40, 2) + .0003 * nhan_da(P, 60)) * ss(.0002, .002, P[:, 2]))[:, None]); deform(hi, lambda P, N: P * (1, 1, 0) + np.maximum(P[:, 2:], 0) * (0, 0, 1)); paint(hi, "chi_", ch); mon(hi); hi.data.materials.append(vl("de"))
    lo = vo("De", de(np.radians(np.r_[0, 8, 16, 24, 33, 42, 52, 63, 75, 88, 102, 115, 127, 138, 149, 160, 170, 180, 190, 200, 211, 222, 233, 245, 258, 272, 285, 297, 308, 318, 327, 336, 344, 352]), [(.012, .0126), (.0006, .0128), (0, .0025), (.0034, 0)]), nap=True, uvm=False); bm = bmesh.new(); bm.from_mesh(lo.data); tr = [f for f in bm.faces if all(v.co.z > .0115 for v in f.verts) and f.normal.z > .8 and len({v.index // 34 for v in f.verts}) == 1]; bmesh.ops.delete(bm, geom=tr, context="FACES"); bm.to_mesh(lo.data); bm.free(); them("de", "De", hi, lo, "giay", kd=.85)          # bo nap tren (an duoi mu giay)
bao("dinh, giay")
if lam("quan"):
    zl = np.unique(np.r_[np.arange(.362, .425, .004 * ST), np.arange(.425, .640, .0020 * ST), np.arange(.640, ZH - .003, .0050 * ST)])[::-1]; V, F, U, A, B = quan(int(170 / ST), int(48 / ST), np.linspace(1, ZH + .008, int(18 / ST)), zl); hi = luoi("Quan_h", V, F, uv=U.reshape(-1, 2)); P = verts(hi); z = P[:, 2]; ch_ = np.c_[.070 * np.sin(np.linspace(0, 2 * np.pi, 400)), .068 * np.cos(np.linspace(0, 2 * np.pi, 400))]; lc = float(np.linalg.norm(np.diff(ch_, axis=0), axis=1).sum()); ve_uv(hi, A / 2 / np.pi * lc, z, lap=lc); hn = np.where(B > 0, nep_quan(A, z, 9), nep_quan(A, z, 0)); deform(hi, lambda P, N: P + N * (.0012 * fbm(P * (1, 1, 1.6), 45, 3, seed=5) * ss(0, .02, np.abs(P[:, 0])))[:, None]); ve_nep(hi, (hn / .0066).clip(-1., 1) * .55); mon(hi, to=6.); hi.data.materials.append(vl("vai"))
    zl = tk(.835, .79, .745, .70, .66, .630, .605, .588, .572, .556, .540, .524, .508, .492, .476, .460, .444, .430, .418, .404, .385, .365); V, F, U, A, B = quan(20, 6, tk(1., .935), zl, True); k = len(V); V = np.vstack([V, (0, -.012, 1.0)]); half = k // 2; lo = luoi("Quan", V, F, uv=U.reshape(-1, 2)); bm = bmesh.new(); bm.from_mesh(lo.data); bm.verts.ensure_lookup_table(); lay = bm.loops.layers.uv.active; vt = bm.verts[k]
    for o0, sg in ((0, 1), (half, -1)):
        for j in range(20):
            vs = [bm.verts[o0 + j], bm.verts[o0 + j + 1], vt]; f = bm.faces.new(vs if sg > 0 else vs[::-1]); f.smooth = True
            for l in f.loops: l[lay].uv = (l.vert.co.x * .3 + 1.6, l.vert.co.y * .3)
    bmesh.ops.remove_doubles(bm, verts=[v for v in bm.verts if abs(v.co.x) < 1e-4], dist=1e-4); bm.to_mesh(lo.data); bm.free(); lo.data.update(); them("quan", "Quan", hi, lo, "vai", kd=.92)
bao("quan")
for k, L in THAP.items(): print("  thap %-7s %5d tam giac" % (k, sum(tris(o) for o in L)))
print("  cao: %d nghin tam giac" % (sum(tris(o) for L in CAO.values() for o in L) / 1000))
RIENG = [k for k in CAO if k[-2:] in ("_l", "_r") or k == "quan"]; CHUNG = [k for k in CAO if k not in RIENG]          # mon rieng tung ben / mon soi guong


# ================================================================== 5. nuong, tach thanh vat cuoi
def xep_nhe(o, margin=.0035):
    """Thay xep_uv cua thu vien: giu mat do da dat cho tung mon (khong average_islands_scale)."""
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=margin, rotate=True); bpy.ops.object.mode_set(mode="OBJECT"); return o


KETQUA = []
if not NHANH:
    VL.xep_uv = xep_nhe; TEN = list(THAP)
    for i, k in enumerate(TEN):
        for o in THAP[k]: a = o.data.attributes.new("phan_", "INT", "POINT"); a.data.foreach_set("value", np.full(len(o.data.vertices), i, np.int32))
    NHOM = [["quan"], ["ong_l", "ong_r", "canh"], ["goi_l", "goi_r", "giay"], ["la_l", "la_r", "de"], ["bap"], ["dem"], ["dai"], ["luoi"], ["khoa", "dinh"]]; nh = [([o for k in g for o in THAP.get(k, [])], [o for k in g for o in CAO.get(k, [])]) for g in NHOM]; lo = nuong_tach("chan", [g for g in nh if g[0]], CO, cage=.0055, ao=int(arg("ao", 32)))
    for L in CAO.values():
        for o in L: bpy.data.objects.remove(o)
    x = np.empty(len(lo.data.vertices), np.int32); lo.data.attributes["phan_"].data.foreach_get("value", x)

    def tach(ks, ten):
        ks = [TEN.index(k) for k in ks if k in TEN]
        if not ks: return None
        q = copy(lo, ten); bm = bmesh.new(); bm.from_mesh(q.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(~np.isin(x, ks))[0]], context="VERTS"); bm.to_mesh(q.data); bm.free(); q.data.attributes.remove(q.data.attributes["phan_"])
        for g in list(q.vertex_groups):
            if not any(e.group == g.index and e.weight > 0 for v in q.data.vertices for e in v.groups): q.vertex_groups.remove(g)
        return q
    cg_l = tach(["canh", "bap", "dem", "dai", "luoi", "khoa", "dinh"], "cg_l"); cg_r = lat(cg_l, "cg_r") if cg_l else None; g_l = tach(["giay", "de"], "HH_giay_l"); g_r = lat(g_l, "HH_giay_r") if g_l else None
    KETQUA = [o for o in (tach(["quan"], "HH_quan"), join([tach(["ong_l", "goi_l", "la_l"], "a"), cg_l], "HH_giap_chan_l"), join([tach(["ong_r", "goi_r", "la_r"], "b"), cg_r], "HH_giap_chan_r"), g_l, g_r) if o]; bpy.data.objects.remove(lo); finish("chan", KETQUA, 19000)
else:
    for L in THAP.values():
        for o in L: o.hide_render = True
    for k in CHUNG:
        for o in list(CAO[k]): lat(o, o.name + "_r")
bao("dung xong")

# ================================================================== 6. chup
if CHUP: ghost(skip=("chan", "choang", "vu_khi") + (("vat",) if "bovat" in AR else ()))
THE["gap"] = {**THE["chay"], "hong": (0, 0, -.30), "co_chan": dict(r=(-.110, .330, .230), l=(.110, -.330, .082)), "ban_chan": dict(r=goc3(x=52), l=goc3())}          # quy sau, chi de thu goi gap tren 90 do
CAN = dict(goi_l=dict(center=(.125, -.05, .47), width=.34, dir=(.15, -1, .05), theo="calf_l"), goi_r=dict(center=(-.125, -.05, .47), width=.34, dir=(-.5, -1, .05), theo="calf_r"), ngoai=dict(center=(.12, 0, .46), width=.36, dir=(1, -.15, .05), theo="calf_l"), trong=dict(center=(-.12, 0, .48), width=.42, dir=(1, -.55, .1), theo="calf_r"),
           sau=dict(center=(.12, 0, .42), width=.44, dir=(.1, 1, .05), theo="calf_l"), sau2=dict(center=(-.12, 0, .50), width=.36, dir=(-.6, 1, .05), theo="calf_r"), ong_l=dict(center=(.13, 0, .25), width=.40, dir=(.35, -1, .1), theo="calf_l"), ong_r=dict(center=(-.13, 0, .25), width=.40, dir=(-.4, -1, .1), theo="calf_r"), giay=dict(center=(.145, -.06, .07), width=.36, dir=(.7, -1, .55), theo="foot_l"), giay2=dict(center=(.145, -.03, .09), width=.36, dir=(.9, .75, .35), theo="foot_l"), giay3=dict(center=(-.145, -.06, .07), width=.36, dir=(1, -.5, .3), theo="foot_r"),
           duoi=dict(center=(.145, -.05, .05), width=.36, dir=(.3, -.5, -1), theo="foot_l"), sauduoi=dict(center=(.13, 0, .22), width=.42, dir=(.5, 1, .15), theo="calf_l"), chan=dict(center=(0, 0, .36), width=.82, dir=(0, -1, 0)), chans=dict(center=(0, 0, .36), width=.82, dir=(-1, 0, 0)), chanr=dict(center=(0, 0, .36), width=.82, dir=(0, 1, 0)), chant=dict(center=(0, 0, .36), width=.86, dir=(-.6, -1, .15)), hong=dict(center=(0, 0, .75), width=.8, dir=(.3, -1, -.1)), hongs=dict(center=(0, 0, .75), width=.8, dir=(.8, 1, .1)))
for c in CHUP:
    ten, the = (c.split("@") + [None])[:2]; nho = "_n" if NHANH else ""
    if ten in VIEW: shoot("_chan_%s%s%s" % (ten, "_" + the if the else "", nho), ten, px=int(arg("px", 900)), the=the)
    else: shoot("_chan_%s%s%s" % (ten, "_" + the if the else "", nho), px=int(arg("px", 900)), the=the, **CAN[ten])
bao("XONG HET")
