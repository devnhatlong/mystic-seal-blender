"""Thu vien tam giap la noi day (lamellar) dung chung cho do, sode, kusazuri: moi tam trong cung mot bo.          from bo_phan.lamen import *      (da gom san om_nguoi, vat_lieu, bo_dung, khung)

CACH DUNG NHANH (chep nguyen roi doi so)
  # 1. mat ngoai cua tam: X (hang, cot, 3), hang 0 = mep tren, cot chay TRAI -> PHAI khi dung ngoai nhin vao. Chi can thua (vd 7 x 13 diem), thu vien tu lam min. X la mat LUNG cua cac la (z = 0): la + day noi ra ngoai toi da ~6 mm (day vang xoan cua chop 8 mm), lot lui vao trong 2.2 mm; vay giap nguc thi X = vong_than(z, .016). Giap quanh than: lam hai nua truoc / sau, dung lam mot vong kin
  t = np.linspace(-1, 1, 13); z = np.linspace(1.475, 1.215, 7)
  X = np.stack([np.stack([.30 + .07 * np.cos(t * 1.2), .11 * np.sin(t * 1.2), 0 * t + h], 1) for h in z])          # (7, 13, 3): tay TRAI nhin tu +X thi trai = truoc (-Y), phai = sau (+Y); tay PHAI nguoc lai
  # 2. ban cao (danh sach vat) + ban thap (mot vat kin, co UV theo met)
  hi, lo = tam_la("Sode_l", X, 5)                                                          # sode: 5 la, vien vang hai ben + day, hang dinh la cuoi
  hi, lo = tam_la("Nguc", X, 7, buoc=.024, rong_chi=.0062, chop=.050, cat_tren=lambda s: .11 * ss(.72, 1., abs(2 * s - 1)), vien="t", duoi=None, tam_giac=2600)     # giap nguc: tam tren + day vang, khoet nach
  hi, lo = tam_la("Vat_f", X, 3, treo=.055, cat_duoi=lambda s: .022 * abs(2 * s - 1) ** 2.5, tam_giac=900)     # kusazuri: dai day xanh treo phia tren, la cuoi bo tron
  # 3. trong so (truoc khi nuong; gop va nuong van giu trong so)
  treo_xuong(lo, ["pelvis", "skirt_f_01_l", "skirt_f_02_l"])                                # tam treo theo chuoi xuong, mep tren dinh xuong dau
  an_theo_nguoi(lo, ("spine",), 4)                                                          # giap om than: dung ham cua om_nguoi
  # 4. nuong chung mot bo anh (moi nhom tach xa nhau nen khong an nham), ra MOT vat ten "sode"
  n_hi, n_lo = nut_hoa("No", P, N); theo_tam(n_lo, lo, P)                                   # no day trang treo o diem P, an cung trong so cho gan P nhat cua tam
  o = nuong_bo("sode", [(lo, hi), (n_lo, n_hi, .8)], 512)                                   # thu 512-1024, cuoi cung 2048. So thu ba = ti le mat do anh cua nhom (1 = nhu cu)
  finish("sode", [o], 9000)          # thoi gian do duoc khi 3 Blender cung chay, 1.2 trieu tam giac: 1024 ~ 4 phut, 2048 ~ 10 phut -> ban cuoi PHAI chay nen; thu nhanh: 512, khu_rang=1

MUC LUC
  tam_la(ten, X, hang, ...)        -> (high_objs, low_obj)   tam giap nhieu la
  nut_hoa(ten, p, ngoai, ...)      -> (high_objs, low_obj)   no day trang canh hoa + tua (agemaki), ~470 tam giac
  dai_buoc(ten, C, ...)            -> (high_objs, low_obj)   dai do quan quanh vong kin C (co tay, ong chan...) + nut + hai duoi, ~220 tam giac (co canh no: ~340)
  day_det(ten, P, N, rong, ...)    -> (high_objs, low_obj)   mot dai lua det bat ky doc duong P (quai vai, day treo)
  treo_xuong(o, xuong, ...)        trong so tam treo theo chuoi xuong;   theo_tam(o, tam, p): vat nho theo trong so cua tam tai p
  nuong_bo(ten, nhom, size, ...)   gop + xep UV (giu mat do, mat sau thua hon) + nuong khu rang cua -> mot vat;   goi_uv(o): chi xep UV;   uv_met(o): UV 0..1 -> met
  son(), chi(), vang()             vat lieu: son mai den mon canh lo sat gi, lua ben phai mau, vien vang cu (dung rieng cho mon khac cung duoc);  day_lua(mau): day tron xoan cho soi_ben / nut_thung
  MauXem                           python chay.py bo_phan/lamen.py demo [px anh nuong]   nuong mot tam sode va mot giap nguc, chup anh/lamen_*.png
                                   python chay.py bo_phan/lamen.py cao                   chi ban cao, khong nuong (nhanh)
                                   python chay.py bo_phan/lamen.py the                   sode + kusazuri + no + dai buoc tren nguoi o cac tu the
CAU TAO: la duoi nam NGOAI la tren (dung nhu giap Nhat), mep tren moi la hinh vay tron, mot duong vang mong; cap day lua di tu lo giua la tren, vat qua mep la duoi roi chui vao lo, duoi lo co mot mau nut.
Thuoc tinh tren ban thap: 't_' khoang cach (met) tu mep tren, 's_' 0..1 ngang, 'la_' so thu tu la (treo_xuong doc)."""
import sys; from om_nguoi import *; from vat_lieu import *; from vat_lieu import _ct, _anh, _o_anh, _ve_soi, _xuoc, _phu, _nh, _cg, _gx, _mem, _o
LOT = .0022          # mat lot sau lung tam lui vao sau X bao nhieu met


# ================================================================== vat lieu
def _ve_ben():
    """Dai lua det ben chu V: ngang anh = tron be ngang dai, doc anh = mot buoc. R = do cao soi, G = sac do tung soi."""
    S, n = 256, 5; r = np.random.default_rng(8); y, x = (np.mgrid[0:S, 0:S] + .5) / S; a = np.abs(x - .5) * 2; d = nhieu2(S, S, 30, 30, 2); p, q = (y * 2 * n + a * n * 1.05 + .05 * d), (y * 2 * n - a * n * 1.05 + .05 * d); i, j = np.floor(p).astype(int), np.floor(q).astype(int); T = r.uniform(.2, .8, (2, 2 * n)); f = lambda e: np.sqrt(np.maximum(1 - (2 * (e % 1) - 1) ** 2, 0))
    tren = (i + j) % 4 < 2; h = np.where(tren, f(p) * (.72 + .28 * f(q)), f(q) * (.72 + .28 * f(p))) * ss(1.02, .90, a); t = np.where(tren, T[0][i % (2 * n)], T[1][j % (2 * n)]); return np.stack([h.clip(0, 1), (t + .08 * nhieu2(S, S, 5, 5, 4)).clip(0, 1), 0 * h], -1)


def _vang(n, c, q, sang=1.):
    """(mau, nham, kim loai) cua vien vang cu: dung chung cho vang() va dai vien trong son()."""
    g = _gx(sang); a, b = n.noise(38, 6, .66, .5), n.noise(190, 4, .65); m = n.mix(g("#6E4F24"), g("vang"), n.ramp(n.mix(a, b, .35), (.34, 0), (.52, 1))); m = n.mix(m, g("vang_sang"), n.ramp(n.mix(a, b, .5), (.52, 0), (.68, .8))); m = n.mix(m, g("#EBCF8E"), _nh(n, c, .55))
    cu = n.ramp(n.mix(n.noise(26, 7, .76, .8), b, .25), (.49, 0), (.61, 1)); m = n.mix(m, n.mix(srgb("#54391F"), srgb("#2B1F18"), b), _nh(n, cu, .78)); k = n.ramp(q, (.06, 0), (.7, 1)); m = n.mix(m, srgb("#1C120A"), _nh(n, k, .86)); x = n.math("MAXIMUM", _nh(n, cu, .8), k)
    return m, n.mix(n.ramp(b, (.3, .34), (.7, .50)), .78, x), n.mix(1., .25, x)


def vang(ten="Vang", sang=1., ban=.18, k=.30):
    """Vang la cu tren sat / dong: bong am, khe den nau, cho mon toi.   sang 1.25: dinh vang trang.   Dung:  dinh_tan('D_high', C, N, .004, mat=vang())"""
    n = Nut(ten); c, q = _ct(n); m, r, mt = _vang(n, c, q, sang); h = n.mix(n.noise(60, 5, .6), n.noise(240, 3), .3); m, r, mt = _phu(n, m, r, mt, q, 0., ban, None); return n.xong(m, r, mt, h, k, .0010)


def son(ten="Son", mau="son_den", mon_=.5, ban=.22, sang=1., k=.22):
    """Son mai (urushi) tren la sat: bong mo, canh mon ra lop son nau roi toi sat, cho sut co gi, xuoc manh, ran nhe. mon_ 0..1: do cu. Doc them thuoc tinh 'vang_' (0..1: vien / chi vang ve tren la), 'sut_' (0..1: cho son bong), 'tong_' (sac do tung la).   Dung:  o.data.materials.append(son('SonDen'))     son('SonDo', 'son_do')"""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); h0 = np.array(srgb(mau)); lon, vua, nho = n.noise(11, 5, .6, .5), n.noise(45, 6, .64, .4), n.noise(260, 4, .62); t = n.attr("tong_")
    m = n.mix(tuple(h0 * .62 * sang), tuple((h0 * 1.55 + .004) * sang), n.ramp(n.mix(n.mix(lon, vua, .45), t, .30), (.33, 0), (.67, 1))); m = n.mix(m, tuple((h0 * 2.3 + .016) * sang), _nh(n, n.ramp(n.mix(vua, nho, .3), (.50, 0), (.66, 1)), .40))          # lop bui mo xanh xam tren mat son
    x = n.math("MAXIMUM", _xuoc(n, 1.2), _nh(n, _xuoc(n, 2.6), .7)); m = n.mix(m, tuple((h0 * 2.4 + .05) * sang), _nh(n, x, .30 + .35 * mon_))
    e = _nh(n, c, n.ramp(n.mix(vua, lon, .4), (.40 - .16 * mon_, 0), (.60, 1.))); nau = n.ramp(e, (.06, 0), (.45, 1)); lo = n.ramp(_cg(n, _nh(n, e, 1.), _nh(n, n.math("SUBTRACT", nho, .5), .9)), (.52, 0), (.72, 1)); s = n.ramp(_cg(n, n.attr("sut_"), _nh(n, n.math("SUBTRACT", nho, .5), .35)), (.42, 0), (.56, 1)); lo = n.math("MAXIMUM", _nh(n, lo, .30 + .6 * mon_), s); nau = n.math("MAXIMUM", nau, n.ramp(n.attr("sut_"), (.12, 0), (.42, 1)))
    m = n.mix(m, g("#4A3226"), _nh(n, nau, .62)); sat = n.mix(n.mix(srgb("#5B3A28"), srgb("#33211A"), nho), g("#A39D93"), n.ramp(n.mix(vua, nho, .5), (.42, 0), (.58, 1))); m = n.mix(m, sat, lo)
    kk = n.ramp(q, (.05, 0), (.6, 1)); m = n.mix(m, srgb("#08070A"), _nh(n, kk, .75)); r = n.ramp(n.mix(n.mix(lon, vua, .5), nho, .25), (.34, .27), (.66, .46)); r = n.mix(r, .55, _nh(n, x, .6)); r = n.mix(r, .60, nau); r = n.mix(r, .52, lo); r = n.mix(r, .82, kk); mt = _nh(n, lo, n.ramp(n.mix(vua, nho, .5), (.42, .15), (.58, .9)))
    vm, vr, vt = _vang(n, c, q); v = n.ramp(_cg(n, n.attr("vang_"), _nh(n, n.math("SUBTRACT", n.mix(vua, nho, .45), .5), .55)), (.44, 0), (.56, 1)); m, r, mt = n.mix(m, vm, v), n.mix(r, vr, v), n.mix(mt, vt, v)
    ran = _nh(n, n.ramp(n.voro(95, "DISTANCE_TO_EDGE"), (0, 1), (.045, 0)), n.ramp(lon, (.52, 0), (.66, .55))); h = _cg(n, _nh(n, n.mix(vua, nho, .25), .6), _nh(n, n.math("SUBTRACT", 1., n.math("MAXIMUM", lo, _nh(n, x, .4))), .45)); h = n.math("SUBTRACT", h, _nh(n, ran, .25)); m, r, mt = _phu(n, m, r, mt, q, 0., ban, None); return n.xong(m, r, mt, h, k, .0012)


def chi(ten="Chi", mau="chi_xanh", mau_sang="chi_xanh_sang", phai=.5, ban=.22, sang=1., k=.75):
    """Lua ben det (day xau la giap): soi ben chu V noi that, moi day mot sac do ('tong_'), song day bi nang phai mau. Vat phai co 'uv_m' = (0..1 ngang dai, met doc dai): tam_la, day_det, dai_buoc tu ghi.   Dung:  chi('ChiDo', 'chi_do', '#B04A3C', .2)"""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); T, G = _anh(n, _o_anh("_ben_lua", _ve_ben), 1., 1 / .0105); lon, nho = n.noise(20, 5, .6, .4), n.noise(330, 4, .7); t = n.mix(n.attr("tong_"), n.mix(lon, G, .4), .45); a, b = np.array(srgb(mau)) * sang, np.array(srgb(mau_sang)) * sang
    xam = np.array(srgb("#A9AFA6")) * sang; a, b = a * .80 + xam * .07 * phai, b * (.66 - .2 * phai) + xam * .30 * phai; m = n.mix(tuple(a * .85), tuple(b), n.ramp(t, (.30, 0), (.70, 1))); m = n.mix(m, tuple(b * (.86 - .8 * phai) + xam * .80 * phai), _nh(n, n.ramp(n.mix(n.noise(48, 6, .72), c, .30), (.42, 0), (.68, 1)), .25 + .65 * phai)); m = n.mix(m, tuple(a * .40 + np.array(srgb("#2C2620")) * .5), _nh(n, n.ramp(n.noise(31, 7, .74, .7), (.50, 0), (.70, 1)), .62)); m = n.mix(tuple(a * .22), m, n.ramp(T, (.10, .12), (.62, 1))); m = n.mix(m, srgb("#100D0C"), _nh(n, n.ramp(q, (.15, 0), (.8, 1)), .8))
    m, r, mt = _phu(n, m, n.mix(.62, .86, nho), 0., q, 0., ban, None); return n.xong(m, r, mt, _cg(n, T, _nh(n, nho, .25)), k, .00055)


def day_lua(mau="day_trang", ten=None, sang=1., ban=.20, k=.35):
    """Day lua tron xoan (cho soi_ben, nut_thung, dau_tua, nut_hoa): sang, ranh giua cac tao chi toi vua, ban nhe o cho lom.   Dung:  soi_ben('D_high', C, .003, mat=day_lua('chi_do'))"""
    n = Nut(ten or "DayLua_" + str(mau).strip("#")); c, q = _ct(n); h = np.array(srgb(mau)) * sang; T, G = _anh(n, _o_anh("_soi", _ve_soi), 9., 26.); lon, nho = n.noise(22, 5, .65, .4), n.noise(260, 4, .7); m = n.mix(tuple(h * .62), tuple(h * 1.02), n.ramp(n.mix(n.mix(lon, G, .45), nho, .2), (.30, 0), (.60, 1))); m = n.mix(m, tuple(h * .8 + .16), _nh(n, c, .40)); m = n.mix(m, tuple(h * .16 + np.array(srgb("#2E241A")) * .5), _nh(n, n.ramp(q, (.10, 0), (.85, 1)), .78)); m = n.mix(m, tuple(h * .42 + np.array(srgb("#5A4A36")) * .35), _nh(n, n.ramp(n.noise(28, 7, .74, .6), (.52, 0), (.70, 1)), .5))
    m, r, mt = _phu(n, m, n.mix(.66, .88, nho), 0., q, 0., ban, None); return n.xong(m, r, mt, _cg(n, T, _nh(n, nho, .3)), k, .0006)


# ================================================================== mat cong cua tam
class _Mat:
    """Mat X lam min; toa do s (0..1 ngang), y (met tu mep tren), z (met noi ra ngoai)."""
    def __init__(o, X):
        X = np.asarray(X, float); assert X.ndim == 3 and min(X.shape[:2]) >= 2, "X phai la (hang, cot, 3)"
        for lan in (0, 1):
            m, n = X.shape[:2]; A = spline(X.reshape(m, -1), 30 * m).reshape(-1, n, 3); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=-1).mean(1))]; k = int(np.clip(L[-1] / .002, 20, 900)); f = np.interp(np.linspace(0, L[-1], k), L, np.arange(len(L))); i = np.minimum(f.astype(int), len(L) - 2); f = (f - i)[:, None, None]; X = (A[i] * (1 - f) + A[i + 1] * f).transpose(1, 0, 2)
            if lan == 0: o.H = L[-1]
        o.X = X; o.N = nm(np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1))); o.N = nm(_mem(_mem(o.N, 6).transpose(1, 0, 2), 6).transpose(1, 0, 2)); o.R = np.linalg.norm(np.diff(X, axis=1), axis=-1).sum(1); o.W = float(o.R.mean())

    def rong(o, y): return np.interp(np.asarray(y) / o.H, np.linspace(0, 1, len(o.R)), o.R)

    def __call__(o, s, y, z=0., phap=False):
        s, y, z = np.broadcast_arrays(np.asarray(s, float), np.asarray(y, float), np.asarray(z, float)); m, n = o.X.shape[:2]; a, b = y / o.H * (m - 1), s * (n - 1); i, j = np.clip(a.astype(int), 0, m - 2), np.clip(b.astype(int), 0, n - 2); a, b = (a - i)[..., None], (b - j)[..., None]
        f = lambda M: (M[i, j] * (1 - b) + M[i, j + 1] * b) * (1 - a) + (M[i + 1, j] * (1 - b) + M[i + 1, j + 1] * b) * a; N = nm(f(o.N)); P = f(o.X) + N * z[..., None]; return (P, N) if phap else P


def _ham(f):
    """None | so | mang | ham s -> ham s tra ve met."""
    if f is None: return lambda s: 0 * np.asarray(s, float)
    if callable(f): return lambda s: np.asarray(f(np.asarray(s, float)), float) * np.ones(np.shape(s))
    a = np.atleast_1d(np.asarray(f, float)); return lambda s: np.interp(s, np.linspace(0, 1, len(a)), a) if len(a) > 1 else a[0] + 0 * np.asarray(s, float)


def _gop(ten, ds):
    """ds: [(V (n,3), F (k,4), {thuoc tinh: (n,)}, UV goc (k*4,2) hoac None)] -> mot vat."""
    V = np.concatenate([d[0] for d in ds]); k = np.cumsum([0] + [len(d[0]) for d in ds]); F = np.concatenate([d[1] + a for d, a in zip(ds, k)]); uv = np.concatenate([d[3] for d in ds]) if ds[0][3] is not None else None; o = luoi(ten, V, F, None, uv=uv)
    for t in ds[0][2]: paint(o, t, np.concatenate([d[2][t] for d in ds]).clip(0, 1))
    return o


_LX = np.array([-1, -1, -.93, -.74, -.5, -.25, 0, .25, .5, .74, .93, 1, 1.]); _LH = np.array([-.5, .30, .74, .93, 1, 1, .97, 1, 1, .93, .74, .30, -.5])          # mat cat dai lua


def _luoi_dai(m, K, rong, L):
    """Mat va uv_m cho K dai, moi dai m x 13 diem. L (K, m) met doc dai."""
    n = len(_LX); f, i, j = _o(m, n); F = (f[None] + (np.arange(K) * m * n)[:, None, None]).reshape(-1, 4); u = (_LX + 1) / 2; lech = (np.arange(K) * .00371)[:, None]; A, B = (L + lech)[:, i], (L + lech)[:, i + 1]; U = np.stack([np.stack([np.broadcast_to(u[j], A.shape), A], -1), np.stack([np.broadcast_to(u[j + 1], A.shape), A], -1), np.stack([np.broadcast_to(u[j + 1], A.shape), B], -1), np.stack([np.broadcast_to(u[j], A.shape), B], -1)], 2).reshape(-1, 2); return F[:, ::-1], U.reshape(-1, 4, 2)[:, ::-1].reshape(-1, 2)


# ================================================================== tam giap
class _Tam:
    def __init__(o, X, hang, buoc, rong_chi, doi, vay, chong, bac, day, vien, rong_vien, mep_la, chop, day_chop, treo, cat_tren, cat_duoi, len_chi, seed):
        o.M = M = _Mat(X); o.n, o.ch, o.D, o.day, o.vien, o.wv, o.mep_la, o.C, o.T, o.rc, o.doi, o.seed, o.day_chop = hang, chong, bac, day, vien, rong_vien, mep_la, chop, treo, rong_chi, doi, seed, day_chop and chop > 0
        o.H = M.H; o.y0 = treo + chop; o.E = (o.H - o.y0) / hang; o.ct, cd = _ham(cat_tren), _ham(cat_duoi); o.yb = lambda s: o.H - cd(s); o.R = np.random.default_rng(seed); assert o.E > chong * 1.4, "la qua thap: bot so hang hoac tang chieu cao tam"
        le = (rong_vien if "l" in vien or "r" in vien else .002) + .0015; o.ms = le / M.W; o.nb = max(int(round((M.W - 2 * le) / buoc)), 1); o.vay, o.pha = o.nb * vay, .5 * (vay % 2 == 0); o.sb = o.ms + (1 - 2 * o.ms) * (np.arange(o.nb) + .5) / o.nb; o.buoc = (M.W - 2 * le) / o.nb; o.len = len_chi or min(o.E * .60, .036); o.J = o.R.normal(size=(hang, 4))

    yk = lambda o, k: o.y0 + k * o.E

    def nen(o, k, r):
        """Do noi cua la k tai r met duoi mep tren (chua co vay, vien). k = -1: tam tren (chop)."""
        if k < 0: return .0012 + .0006 * np.sin(np.pi * np.clip(r / max(o.C, 1e-6), 0, 1))
        q = np.clip(np.asarray(r, float) / (o.E + o.ch), 0, 1); return o.D * (1 - q) + .0009 * np.sin(np.pi * np.clip(q * 1.1, 0, 1)) + .00015 * o.J[k, 0]

    def phan_vay(o, s): g = (np.asarray(s, float) - o.ms) / (1 - 2 * o.ms) * o.vay; h = g + o.pha; return g, h - np.floor(h)

    def noi_vay(o, s):
        """Cac vay doc (iyozane) tren mot la: moi vay phong nhe, de len vay ben canh."""
        g, f = o.phan_vay(s); w = o.M.W * (1 - 2 * o.ms) / o.vay; d = np.minimum(f, 1 - f) * w; return (.00050 * (1 - np.abs(2 * f - 1) ** 2.8) + .00038 * f - .00045 * np.exp(-(d / .00070) ** 2)) * ((g > 0) & (g < o.vay))

    def z(o, k, r, s): return o.nen(k, r) + (o.noi_vay(s) if k >= 0 else 0.)

    def mep(o, k, s):
        """Mep tren that cua la k: hinh vay tron, khuyet o giua hai vay."""
        _, f = o.phan_vay(s); return o.yk(k) + .0021 * np.abs(2 * f - 1) ** 3.2 + .0005 * o.J[k, 1] * (2 * s - 1)

    def lo_day(o, k, s, y):
        """Khe xo day tren la k (0..1) va vet toi ban quanh doan day nam tren la."""
        x = (s - o.ms) / (1 - 2 * o.ms) * o.nb; x = np.abs(x - np.floor(x) - .5) * o.buoc; w = o.doi * o.rc * .58; rieng = ss(.64, .44, np.min([np.abs(np.abs(x) - abs((i - (o.doi - 1) / 2) * o.rc * 1.16)) for i in range(o.doi)], 0) / o.rc); L, T = np.zeros(y.shape), np.zeros(y.shape); ngang = rieng
        if k < o.n - 1 and k >= 0: ya = o.yk(k + 1) - o.len; L = .8 * ngang * ss(.0016, .0006, np.abs(y - ya + .0006)); T = ss(w + .0055, w, x) * ss(ya - .0045, ya, y) * ss(o.yk(k + 1) + .002, o.yk(k + 1) - .002, y)
        if k > 0 or (k == 0 and o.T): yb = o.yk(k) + .0078; L = np.maximum(L, .8 * ngang * ss(.0016, .0006, np.abs(y - yb - .0006))); T = np.maximum(T, ss(w + .004, w, x) * ss(yb + .009, yb + .004, y))
        return L, T

    # ---------------------------------------------------------------- ban cao
    def la_cao(o, k, h):
        """Mot la (k = -1: tam tren): mat ngoai + bo mep quay vao trong -> (V, F, thuoc tinh)."""
        M, w = o.M, o.wv; S = tham_mep(M.W, .006, max(int((M.W - .012) / h), 8), 13); cuoi = k == o.n - 1; yk = o.yk(k) if k >= 0 else o.T; cao = (o.E + (0 if cuoi else o.ch)) if k >= 0 else o.C + o.ch * .6; r = tham_mep(cao, .005, max(int((cao - .010) / (h * 1.15)), 5), 10)
        goc = o.mep(k, S) if k > 0 or (k == 0 and not ("t" in o.vien and o.C + o.T == 0)) else 0 * S + yk; cut = o.ct(S); bi = cut > goc; yt = np.where(bi, cut, goc); yb = np.minimum(yk + cao, o.yb(S)); bid = yb < yk + cao - 1e-6 if not cuoi else np.ones(len(S), bool); ok = yb - yt > .0012; yb = np.maximum(yb, yt + 1e-4)
        Y = yt + (yb - yt) * r[:, None]; SS = np.broadcast_to(S, Y.shape); R = Y - yk; W = M.rong(Y); dt, db = ((Y - a) * g for a, g in ((yt, 1 / np.sqrt(1 + (np.gradient(np.where(bi, yt, yk), S) / M.W) ** 2)), (2 * Y - yb - 0 * Y, 1 / np.sqrt(1 + (np.gradient(yb, S) / M.W) ** 2)))); dl, dr = SS * W, (1 - SS) * W
        db = (yb - Y) / np.sqrt(1 + (np.gradient(yb, S) / M.W) ** 2); tv = bi | ((k <= 0) and "t" in o.vien and (k < 0 or o.C + o.T == 0)); V = np.zeros(Y.shape); B = np.zeros(Y.shape); xa = np.full(Y.shape, 9.)
        for d, co in ((dl, "l" in o.vien), (dr, "r" in o.vien), (dt, tv & ("t" in o.vien)), (db, bid & ("d" in o.vien))):
            co = np.broadcast_to(co, Y.shape); xa = np.where(co, np.minimum(xa, d), xa)
        co = xa < w; V = np.where(co, 1., 0.); B = .00125 * np.sqrt(np.maximum(1 - (2 * np.clip(xa / w, 0, 1) - 1) ** 2, 0)) * co - .0004 * np.exp(-((xa - w) / .0006) ** 2)
        P0 = np.stack([SS * M.W, Y, 0 * Y + k * 3.1 + o.seed * 7.7], -1); Z = o.nen(k, R) + (o.noi_vay(S) * ss(w, w + .003, xa) if k >= 0 else 0) + B + .00035 * fbm(P0, 16, 3, seed=o.seed) + .00022 * o.J[max(k, 0), 2] * (2 * SS - 1); d = np.minimum(np.minimum(dt, db), np.minimum(dl, dr)).clip(0); Z = Z - .0009 * (1 - np.sqrt(1 - (1 - np.clip(d / .0009, 0, 1)) ** 2))
        if o.mep_la and k >= 0: V = np.maximum(V, np.where(tv, 0, (.60 + .55 * fbm(P0, 42, 3, seed=o.seed + 8)).clip(0, .9) * ss(.0023, .0014, dt)))
        su = np.maximum(ss(.10, .55, fbm(P0, 34, 4, seed=o.seed + 3) + .55 * np.exp(-d / .004) - .24), ss(.16, .42, fbm(P0, 120, 3, seed=o.seed + 4) + .50 * np.exp(-d / .0022) - .30)) * (V < .5); lo_, toi = o.lo_day(k, SS, Y); Z = Z - .0006 * lo_; bui = .50 * np.exp(-np.maximum(yk + o.E - Y, 0) / .0045) * (.55 + 1.2 * fbm(P0, 30, 3, seed=o.seed + 6)) * (not cuoi) + .10 * toi; Z = Z - .00016 * ss(.3, .6, su); A = dict(vang_=V, sut_=su, khe_=np.maximum(lo_, .18 * toi), ban_=bui.clip(0, 1), tong_=np.full(Y.shape, .5 + .22 * o.J[max(k, 0), 3]) + (.16 * np.sin(np.floor(o.phan_vay(SS)[0]) * 12.9 + k * 4.1) if k >= 0 else 0))
        z1 = np.where(bi | (k <= 0), -LOT, Z[0] - o.day); z2 = np.where(bid, -LOT, np.maximum(Z[-1] - o.day, -LOT + .0005)); z1 = np.maximum(z1, -LOT)          # mep quay vao trong: mep ngoai cung di toi lop lot, mep nam duoi la khac chi day bang be day la sat
        Y = np.concatenate([yt[None] + np.where(bi | (k <= 0), .0001, .004), yt[None] + .0001, Y, yb[None] - .0001, yb[None] - np.where(bid, .0001, .004)]); Z = np.concatenate([z1[None], np.maximum(z1, Z[0] - o.day)[None], Z, np.maximum(z2, Z[-1] - o.day)[None], z2[None]]); A = {t: np.concatenate([a[:1], a[:1], a, a[-1:], a[-1:]]) for t, a in A.items()}
        e = .0001 / M.W; S = np.r_[e, S, 1 - e]; Y, Z = (np.concatenate([a[:, :1], a, a[:, -1:]], 1) for a in (Y, Z)); Z[:, 0] = Z[:, -1] = -LOT; A = {t: np.concatenate([a[:, :1], a, a[:, -1:]], 1) for t, a in A.items()}; ok = np.r_[ok[0], ok, ok[-1]]; K = A["khe_"]; K[[0, -1]] = np.maximum(K[[0, -1]], .55); cot = ([] if "l" in o.vien else [0, 1, 2]) + ([] if "r" in o.vien else [-1, -2, -3]); K[:, cot] = np.maximum(K[:, cot], .8)          # thanh mep quay vao trong: toi, khong mon trang
        m, n = Y.shape; F, i, j = _o(m, n); F = F[ok[j] & ok[j + 1]][:, ::-1]; u, F = np.unique(F, return_inverse=True); return M(S, Y, Z).reshape(-1, 3)[u], F.reshape(-1, 4), {t: a.ravel()[u] for t, a in A.items()}, None

    def duong_chi(o, s, x0, x1, ya, yb, zf, tong, nang=0., lun=.0011, rong=None, day=.0011, m=26, chui=True):
        """K day det: tam s (K,), lech ngang dau / cuoi x0, x1 (met), tu ya toi yb (met), zf(y, s, i) = do cao mat duoi day."""
        K = len(s); rong = rong or o.rc; q = np.linspace(0, 1, m) if not chui else np.r_[0, .03, np.linspace(.07, .93, m - 4), .97, 1]; y = ya[:, None] + (yb - ya)[:, None] * q; x = x0[:, None] + (x1 - x0)[:, None] * q + .0003 * np.sin(q * 5 + s[:, None] * 90); L = np.abs(yb - ya)[:, None] * q; W = o.M.rong(y); e = np.minimum(q, 1 - q) * L[:, -1:]
        z = zf(y, s[:, None] + x / W) + .0002 + lun * np.sin(np.pi * q) ** 1.5 * (.5 + np.broadcast_to(nang, (K, 1))) - (.0026 * ss(.0026, 0., e) if chui else 0)
        g = np.sign(yb - ya)[:, None] * (x1 - x0)[:, None] / np.maximum(np.abs(yb - ya), 1e-6)[:, None]; co = np.sqrt(1 + g * g); XX = x[..., None] + _LX * rong / 2 * co[..., None]; ZZ = z[..., None] + _LH * day; YY = np.broadcast_to(y[..., None], XX.shape); V = o.M(s[:, None, None] + XX / W[..., None], YY, ZZ); F, U = _luoi_dai(m, K, rong, L); return V.reshape(-1, 3), F if (yb > ya).all() else F[:, ::-1], dict(tong_=np.repeat(tong, m * len(_LX))), U

    def xau(o):
        """Moi doan day xau: (V, F, A, U) cho tung khe giua hai la + dai day treo; va tam cac mau nut duoi lo."""
        ds, nut = [], []; M = o.M; off = (np.arange(o.doi) - (o.doi - 1) / 2) * o.rc * 1.16
        for k in range(1 if o.C or not o.T else 0, o.n):
            s = np.repeat(o.sb, o.doi); x = np.tile(off, o.nb); yj = o.yk(k); s0 = s + x / M.W; f = (o.ct(s0) < yj - .004) & (o.yb(s0) > yj + .010); s, x = s[f], x[f]
            if not len(s): continue
            K = len(s); a = np.maximum(yj - o.len * (1 + .018 * o.R.normal(size=K)) if k or not o.T else yj - .012, o.ct(s + x / M.W) + .004); zt = lambda r, q: o.z(k - 1, r, q) if k else 0 * r + .0016
            def zf(y, q): b = ss(yj - .0040, yj - .0002, y); return zt(y - o.yk(k - 1 if k else 0), q) * (1 - b) + (o.z(k, np.maximum(y - yj, 0), q) + .0001) * b
            ds.append(o.duong_chi(s, x + .0004 * o.R.normal(size=K), x + .0004 * o.R.normal(size=K), a, np.full(K, yj + .0078), zf, o.R.uniform(.15, .95, K), o.R.uniform(0, 1, (K, 1)))); nut.append((s + x / M.W, np.full(K, yj + .0122), k))
        if o.T:          # dai day treo: day dung day kin, mac vao la dau
            K = max(int(M.W * (1 - .3 * o.ms) / (o.rc * 1.10)), 2); s = .15 * o.ms + (1 - .3 * o.ms) * (np.arange(K) + .5) / K; yj = o.y0; wv = .0005 * o.R.normal(size=K)
            def zt(y, q): b = ss(yj - .0035, yj - .0002, y); return .0006 * (1 - b) + (o.nen(0, np.maximum(y - yj, 0)) + .0004) * b + .0007 * perlin(np.stack([q * 9, y * 22, 0 * y + o.seed], -1))
            ds.append(o.duong_chi(s, wv, -wv, np.maximum(0 * s + .0001, o.ct(s)), np.full(K, yj + .0070), zt, o.R.uniform(.2, .9, K), .25 * o.R.uniform(0, 1, (K, 1)), rong=M.W / K * .93, day=.0015, m=40))
        return ds, nut

    def nen_cho(o, s, y):
        k = np.clip(((y - o.y0) / o.E + 1e-6).astype(int), 0, o.n - 1); z = np.zeros(len(s))
        for i in np.unique(k): f = k == i; z[f] = o.z(i, y[f] - o.yk(i), s[f])
        return np.where(y < o.y0, o.nen(-1, y - o.T), z)

    # ---------------------------------------------------------------- ban thap
    def thap(o, ten, B, mat_sau):
        M = o.M; r = 2; cot = lambda r: (B - 16 * o.n) / (2. * (o.n * (r + 2) + 2 + 2 * (o.C > 0) + 2 * (o.T > 0))); nc = cot(2)
        if nc < 11: r, nc = 1, cot(1)
        nc = int(np.clip(nc, 4, max(M.W / .009, 4))); S = np.linspace(0, 1, 1201); them = [.0055 / M.W, 1 - .0055 / M.W]; moc = [o.yk(k) for k in range(o.n)] + ([o.T] if o.T and o.C else [])
        for f in (o.ct(S), o.yb(S)):          # cot di dung qua cho duong khoet cat mep tung la
            for y in moc: g = f - y; i = np.nonzero(g[:-1] * g[1:] < 0)[0]; them += list(S[i] + (S[i + 1] - S[i]) * g[i] / (g[i] - g[i + 1]))
        c = list(np.linspace(0, 1, nc + 1)); them = sorted(them); c = [x for x in c if x in (0, 1) or min(abs(x - t) for t in them) > .35 / nc]; s = np.array(sorted(c + them)); s = s[np.r_[True, np.diff(s) > 2e-3]]; s[-1] = 1.
        H = []; hv = .0009 if o.C + o.T == 0 and "t" in o.vien else .0003          # H: cac hang mat ngoai (y, la, khoang cach duoi mep la)
        if o.T: H += [(0., -2), (o.T - .0022, -2)]
        if o.C: H += [(o.T, -1), (o.T + o.C - .0022, -1)]
        for k in range(o.n): e = o.E - (.0022 if k < o.n - 1 else 0); H += [(o.yk(k) + e * q, k) for q in ((0, 1) if r == 1 else (0, .5, 1))]
        ct, yb = o.ct(s), np.minimum(o.yb(s), o.H); zl = lambda k, y: 0 * y + .0014 if k == -2 else o.nen(k, y - (o.yk(k) if k >= 0 else o.T)) + .0005 + .0012 * (o.day_chop and k == 0) * (y - o.yk(0) < .002); day_ = [0.] * (o.T > 0) + [o.T] * (o.C > 0) + [o.yk(k) for k in range(o.n)]; ten_la = [-2] * (o.T > 0) + [-1] * (o.C > 0) + list(range(o.n))
        def tai(y, ben): i = np.clip(np.searchsorted(np.array(day_) - (1e-6 if ben == "right" else -1e-6), y, side=ben) - 1, 0, len(day_) - 1); return np.array([float(zl(ten_la[a], np.array(b))) for a, b in zip(i, y)])
        zt, zb = tai(ct, "right") + .0006 * ("t" in o.vien), tai(yb, "left"); Y = np.empty((len(H), len(s))); Z = Y.copy(); la = np.array([k for _, k in H]); bv = .0007 * ((s < .004 / M.W) * ("l" in o.vien) + (s > 1 - .004 / M.W) * ("r" in o.vien))
        for i, (y, k) in enumerate(H):
            y = np.full(len(s), y)
            if k == o.n - 1 and r == 2 and i == len(H) - 2: y = np.minimum(y, .5 * (o.yk(k) + yb))
            if i == len(H) - 1: y = yb.copy()
            z = zl(k, y) + (hv if i == 0 else 0); a = y <= ct + 1e-7; z = np.where(a, zt, z); y = np.where(a, ct, y); a = y >= yb - 1e-7; z = np.where(a, zb, z); Y[i], Z[i] = np.where(a, yb, y), z + bv
        # mat sau: mot hang o moi mep la
        K = np.array([0.] + [d for d in day_ if d > 1e-6] + [o.H]); YK = np.clip(np.repeat(K[:, None], len(s), 1), ct, yb); YK[-1] = yb; m, n, mk = len(H), len(s), len(K); U = (s - .5) * M.rong(Y); khe = np.cumsum(np.r_[0, [(a != b) * .0022 for a, b in zip(la[1:], la[:-1])]]); VV = -(Y + khe[:, None]); ks = mat_sau; UK = -(s - .5) * M.rong(YK) * ks; VK = -YK * ks - o.H - .05; lo = .0058
        P = np.concatenate([M(s, Y, Z).reshape(-1, 3), M(s, YK, -LOT).reshape(-1, 3)]); f = lambda i, j: i * n + j; g = lambda i, j: m * n + i * n + j; F, uv = [], []; u0 = lambda i, j: (U[i, j], VV[i, j])
        for i in range(m - 1):
            for j in range(n - 1): F.append((f(i, j), f(i + 1, j), f(i + 1, j + 1), f(i, j + 1))); uv += [u0(i, j), u0(i + 1, j), u0(i + 1, j + 1), u0(i, j + 1)]
        for i in range(mk - 1):
            for j in range(n - 1): F.append((g(i, j), g(i, j + 1), g(i + 1, j + 1), g(i + 1, j))); uv += [(UK[a, b], VK[a, b]) for a, b in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))]
        dau = [int(np.nonzero(la == k)[0][0]) for k in ten_la] + [m - 1]
        for i in range(mk - 1):
            t = list(range(dau[i], dau[i + 1] + 1)); a, b = dau[i], dau[i + 1]
            F.append([g(i, 0), g(i + 1, 0)] + [f(q, 0) for q in t[::-1]]); uv += [(U[a, 0] - lo, VV[a, 0]), (U[b, 0] - lo, VV[b, 0])] + [u0(q, 0) for q in t[::-1]]
            F.append([g(i + 1, n - 1), g(i, n - 1)] + [f(q, n - 1) for q in t]); uv += [(U[b, -1] + lo, VV[b, -1]), (U[a, -1] + lo, VV[a, -1])] + [u0(q, n - 1) for q in t]
        for j in range(n - 1):
            F.append((f(0, j), f(0, j + 1), g(0, j + 1), g(0, j))); uv += [u0(0, j), u0(0, j + 1), (U[0, j + 1], VV[0, j + 1] + lo), (U[0, j], VV[0, j] + lo)]
            F.append((f(m - 1, j + 1), f(m - 1, j), g(mk - 1, j), g(mk - 1, j + 1))); uv += [u0(m - 1, j + 1), u0(m - 1, j), (U[-1, j], VV[-1, j] - lo), (U[-1, j + 1], VV[-1, j + 1] - lo)]
        q = mesh(ten, P, F, None, uv=uv)
        for t, a in (("t_", np.r_[Y.ravel(), YK.ravel()]), ("s_", np.r_[np.broadcast_to(s, Y.shape).ravel(), np.broadcast_to(s, YK.shape).ravel()]), ("la_", np.r_[np.repeat(la, n), np.repeat(np.minimum(np.array(ten_la + [o.n - 1]), o.n - 1), n)])): q.data.attributes.new(t, "FLOAT", "POINT").data.foreach_set("value", np.asarray(a, F4))
        b = bmesh.new(); b.from_mesh(q.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=2e-5); bmesh.ops.dissolve_degenerate(b, edges=b.edges, dist=2e-5); bmesh.ops.triangulate(b, faces=[x for x in b.faces if len(x.verts) > 4]); b.to_mesh(q.data); b.free(); q.data.update(); return _phap_deu(q)


def _phap_deu(o):
    """Phap tuyen theo dien tich mat: mat lon phang, goc bac chuyen ngat, anh phap tuyen sach."""
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons)); m = o.modifiers.new("w", "WEIGHTED_NORMAL"); m.mode = "FACE_AREA"; m.weight = 50; m.keep_sharp = False; return apply(o)


_kho = {}


def _vl(ham, *a, **k):
    """Mot vat lieu dung chung cho moi tam cung tham so (dem nut, bo nho)."""
    t = ham.__name__ + "_" + "_".join(str(x).strip("#") for x in (*a, *k.values())); m = bpy.data.materials.get(t); return m or ham(t, *a, **k)


def tam_la(ten, X, hang=5, buoc=.034, rong_chi=.0070, doi=2, vay=2, chong=.010, bac=.0036, day=.0015, len_chi=None, mau_son="son_den", mau_la=None, mau_chi="chi_xanh", mau_chi_sang="chi_xanh_sang", vien="lrd", rong_vien=.0045, mep_la=True, chop=0., day_chop=True, dinh_chop=True, treo=0.,
           dinh_tren=False, duoi="dinh", cat_tren=None, cat_duoi=None, lot="#33251F", mon_=.5, seed=0, o_luoi=.0009, tam_giac=1200, mat_sau=.45, chi_thap=False):
    """Tam giap nhieu la sat son, xau bang cap day lua -> (danh sach vat ban cao, vat ban thap).
    X            (hang, cot, 3): mat cua tam, hang 0 = mep tren, cot trai -> phai NHIN TU NGOAI (sai chieu thi giap quay vao trong). Be ngang duoc phep loe / thu theo chieu cao
    hang         so la (moi la nen cao 3.5-5 cm)
    buoc         khoang cach giua hai cap day (.030-.040 sode, kusazuri; .022-.026 giap nguc); doi: so day moi cum (2 = sugake; dat doi=1, buoc=.0085 thi thanh kebiki kin); rong_chi: be ngang day; len_chi: day leo len la tren bao nhieu met; vay: so vay doc trong mot buoc
    chong, bac, day   la chong nhau, do nho cua bac, do day la sat
    mau_son, mau_la   mau son chung; mau_la = {so thu tu la: mau} cho la khac mau (-1 = tam tren), vd {4: "son_do"}
    mau_chi, mau_chi_sang   hai sac cua day
    vien         canh co vien vang cuon tron: tap con cua "lrtd" (trai, phai, tren, duoi); duong khoet cat_tren theo "t"; rong_vien
    mep_la       duong vang mong o mep tren moi la
    chop         met: tam tren tron khong xau day (kanmuri-ita / munaita); dinh_chop: hang dinh vang tren tam do; day_chop: day vang xoan nam o chan tam tren
    treo         met: dai day xanh dung day kin phia tren la dau (yurugi-ito: cho kusazuri treo duoi giap nguc)
    dinh_tren    hang dinh vang gan mep tren la dau (sode trong anh);   duoi: la cuoi co "dinh" (dinh vang to + hang cham trang nho) | "cheo" (hai hang mui chu X do, hishinui) | None
    cat_tren, cat_duoi   duong vien tuy y: ham s (0..1 ngang) -> khoet vao bao nhieu MET tu mep tren / duoi (khoet nach, bo tron goc); hoac mang so deu theo s. Doc toi da ~70 do
    lot          mau da lot mat sau (None: khong co lot, chi khi mat sau khong bao gio thay)
    mon_ 0..1    do mon cu;   seed: doi cho moi tam de vet mon, sac day khac nhau
    o_luoi       o luoi ban cao (met): .0009 tam nho, .0012-.0014 cho giap nguc ca vong de giu duoi 1.5 trieu tam giac
    tam_giac     ngan sach ban thap;  mat_sau: ti le mat do anh cua mat sau"""
    vay = 1 if buoc < .015 else vay; o = _Tam(X, hang, buoc, rong_chi, doi, vay, chong, bac, day, vien, rong_vien, mep_la, chop, day_chop, treo, cat_tren, cat_duoi, len_chi, seed); M, hi = o.M, []; mau_la = mau_la or {}; nhom = {}
    lo = o.thap(ten, tam_giac, mat_sau)
    for k in range(-1 if chop else 0, hang): nhom.setdefault(mau_la.get(k, mau_son), []).append(o.la_cao(k, o_luoi))
    for c, ds in nhom.items(): q = _gop(ten + "_la_" + str(c).strip("#"), ds); mon(q, nho=2.0, to=6., khe=.7, them=np.concatenate([d[2]['khe_'] for d in ds])); q.data.materials.append(_vl(son, c, mon_)); hi.append(q)
    ds, nut = o.xau(); mc = _vl(chi, mau_chi, mau_chi_sang)
    if nut:          # mau nut duoi moi lo
        R = np.random.default_rng(seed + 5); a = np.linspace(0, 2 * np.pi, 11)[:-1]; V, F, T, U = [], [], [], []; rr = np.array([1.06, .98, .74, .38, .04]); hh = np.array([-.5, .25, .72, .95, 1.]); f, i, j = _o(5, 10, True)
        for s, y, k in nut:
            g = (y < o.yb(s) - .006) & (y > o.ct(s) + .006); s, y = s[g], y[g]; w = M.rong(y)[:, None, None]; x = np.cos(a) * rr[:, None] * rong_chi * .36; z = np.sin(a) * rr[:, None] * .0022; S_, Y_ = s[:, None, None] + x / w, y[:, None, None] + z; P = M(S_, Y_, o.z(k, y - o.yk(k), s)[:, None, None] + hh[:, None] * .0013)
            V.append(P.reshape(-1, 3)); F.append((f[None] + np.arange(len(s))[:, None, None] * 50).reshape(-1, 4)[:, ::-1]); T.append(np.repeat(R.uniform(.45, 1., len(s)), 50)); c = np.stack([.5 + .4 * np.cos(a) * rr[:, None], .003 * np.sin(a) * rr[:, None]], -1).reshape(-1, 2); U.append(np.tile(c[f[:, ::-1]].reshape(-1, 2), (len(s), 1)))
        if sum(len(v) for v in V): ds.append((np.concatenate(V), np.concatenate([b + c for b, c in zip(F, np.cumsum([0] + [len(v) for v in V]))]), dict(tong_=np.concatenate(T)), np.concatenate(U)))
    if ds: q = _gop(ten + "_chi", ds); bom_uv(q); mon(q, nho=1.5, to=4., canh=.7, khe=.5); q.data.materials.append(mc); hi.append(q)
    D1, D2 = [], []          # dinh to, cham nho
    yb = o.yb(o.sb); k = hang - 1; nd = o.nb if o.buoc > .019 else max(int(round(M.W / .034)), 1); td = (np.arange(nd) + .5) / nd; sd = o.ms + (1 - 2 * o.ms) * td
    if duoi:
        y = np.minimum(o.yk(k) + .56 * o.E, yb - .016); xa = np.linspace(rong_vien + .006, M.rong(o.H) - rong_vien - .006, max(int(M.W / .0095), 2)) / M.rong(o.H); ya = o.yb(xa) - rong_vien - .0055
        if duoi == "dinh": D1.append((sd, y, .0042)); D2.append((xa, ya, .0013))
        else:
            K = len(sd) * 2; s2 = o.ms + (1 - 2 * o.ms) * (np.arange(K) + .5) / K; w = o.buoc / 2 * .36; vs = []
            for h in (.0, .0125):
                for c in (1, -1): yy = o.yb(s2) - .0135 - h; vs.append(o.duong_chi(s2, 0 * s2 - c * w, 0 * s2 + c * w, yy - .0042, yy + .0042, lambda y, q: o.z(k, y - o.yk(k), q) + (.0008 if c < 0 else 0), np.random.default_rng(seed + 9).uniform(.2, .9, K), .3, lun=.0008, rong=.0036, day=.0010, m=16))
            q = _gop(ten + "_cheo", vs); bom_uv(q); mon(q, nho=1.5, to=4.); q.data.materials.append(_vl(chi, "chi_do", "#B04A3C", .2)); hi.append(q)
    if dinh_tren and not chop and not treo: D1.append((sd, 0 * sd + .0105 + o.ct(sd), .0036))
    if chop and dinh_chop: K = max(int(M.W / .085), 2); s = (np.arange(K) + .5) / K; D1.append((s, np.maximum(treo + .45 * chop, o.ct(s) + .016), .0042))
    for ds, ma, sg in ((D1, "Dinh", 1.15), (D2, "Cham", 1.35)):
        for s, y, r in ds:
            g = (y > o.ct(s) + r * 1.5 + (rong_vien if "t" in vien else 0)) & (y < o.yb(s) - r * 1.3)
            if chop and ma == "Dinh" and r == .0042 and y[0] < o.y0: g &= y < o.y0 - r * 1.4
            s, y = s[g], y[g]
            if len(s): P, N = M(s, y, o.nen_cho(s, y), True); hi.append(dinh_tan("%s_%s%d" % (ten, ma, len(hi)), P, N, r, .62, mat=_vl(vang, sg)))
    if o.day_chop:          # day vang xoan o chan tam tren
        s = np.linspace(0, 1, 160); y = np.full(160, o.y0 + .0002); g = (o.ct(s) < y - .002); s, y = s[g], y[g]
        if len(s) > 4: hi.append(soi_ben(ten + "_dayvang", M(s, y, o.D + .0011), .0034, 2, .017, mat=_vl(vang, 1.1), up=M(.5, o.y0, 1.) - M(.5, o.y0)))
    if treo:          # vai nen sau dai day treo
        s, y = np.linspace(.0, 1, 90), np.linspace(0, treo + .006, 30); q = grid(ten + "_nen", M(s[None], np.maximum(y[:, None], o.ct(s)), .0003)); bom_uv(q); mon(q); q.data.materials.append(_vl(chi, "#22384E", mau_chi)); hi.append(q)
    if lot:          # lop lot da mat sau
        s, r = np.linspace(0, 1, max(int(M.W / .0016), 8)), np.linspace(0, 1, max(int(o.H / .0016), 8))[:, None]; yt, ybm = np.maximum(o.ct(s), 0), o.yb(s); g = ybm - yt > .0008; Y = yt + np.maximum(ybm - yt, 1e-5) * r; P, N = M(s, Y, -LOT, True); d = np.minimum(np.minimum(Y - yt, ybm - Y), np.minimum(s, 1 - s) * M.W); P = P + N * ((.0005 * fbm(P, 38, 4, seed=seed) + .0006 * ss(0, .003, d) * ss(.012, .006, d)) * -ss(0, .004, d))[..., None]
        m, n = Y.shape; F, i, j = _o(m, n); q = luoi(ten + "_lot", P.reshape(-1, 3), F[g[j] & g[j + 1]]); mon(q); q.data.materials.append(_vl(_lot, lot)); hi.append(q)
    b = bmesh.new(); b.from_mesh(lo.data); ho = sum(len(e.link_faces) != 2 for e in b.edges); b.free()
    print("TAM %-12s %d la cao %.1f cm, %d cum day, rong %.1f cm cao %.1f cm: ban cao %.0fk, ban thap %d tam giac%s" % (ten, hang, o.E * 100, o.nb, M.W * 100, M.H * 100, sum(tris(q) for q in hi) / 1000, tris(lo), "" if not ho else ", %d canh ho" % ho), flush=True); return hi, lo


def _lot(ten, mau):
    """Da lot mat trong: toi, nhan, bong nhe o cho co xat."""
    n = Nut(ten); c, q = _ct(n); a, b = n.noise(35, 6, .65, .4), n.noise(210, 4, .6); h = np.array(srgb(mau)); m = n.mix(tuple(h * .55), tuple(h * 1.6), n.ramp(n.mix(a, b, .35), (.34, 0), (.66, 1))); m = n.mix(m, tuple(h * 2.4 + .01), _nh(n, c, .5)); m, r, mt = _phu(n, m, n.mix(.62, .82, a), 0., q, 0., .25, None); return n.xong(m, r, mt, n.mix(a, b, .4), .5, .0012)


# ================================================================== day det, dai buoc, no
def _det_cao(ten, P, N, rong, day, mat, tong=.5, kin=False, vo_kin=False):
    """Dai lua det doc duong P (m, 3), phap tuyen N. vo_kin: thay ca mat duoi (duoi day, no)."""
    T = nm(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if kin else nm(np.gradient(P, axis=0)); N = nm(N - T * (N * T).sum(1)[:, None]); B = np.cross(N, T); R = np.broadcast_to(rong, len(P))[:, None]; hh = _LH if not vo_kin else np.where(_LH < 0, 0, _LH)
    f = lambda a, b: P[:, None] + B[:, None] * (a * R / 2)[..., None] + N[:, None] * np.broadcast_to(b * day, (len(P), len(a)))[..., None]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))][None]; X = [f(_LX, hh)] + ([f(_LX, -hh)] if vo_kin else []); m = len(P); ds = []
    for i, x in enumerate(X): F, U = _luoi_dai(m, 1, rong, L); ds.append((x.reshape(-1, 3), F if i == 0 else F[:, ::-1], dict(tong_=np.full(m * len(_LX), tong)), U))
    o = _gop(ten, ds); q = o.data.polygons[(m // 4) * (len(_LX) - 1) + len(_LX) // 2]; a = np.array(q.center) - P; i = int((a ** 2).sum(1).argmin())
    if np.array(q.normal) @ N[i] < 0: o.data.flip_normals()
    bom_uv(o); mon(o, nho=1.5, to=4., canh=.7, khe=.5); o.data.materials.append(mat); return o


def _ong_det(ten, P, N, rx, rz, canh=4, kin=False, nap=True):
    """Ong det ban thap: rx nua be ngang, rz nua be day; canh 4 = hop det."""
    T = nm(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if kin else nm(np.gradient(P, axis=0)); N = nm(N - T * (N * T).sum(1)[:, None]); B = np.cross(N, T); a = (np.arange(canh) + .5) / canh * 2 * np.pi; k = 1 / math.cos(math.pi / canh); rx, rz = (np.broadcast_to(r, len(P))[:, None, None] for r in (rx, rz)); X = P[:, None] + B[:, None] * (np.cos(a) * k)[None, :, None] * rx + N[:, None] * (np.sin(a) * k)[None, :, None] * rz
    return vo(ten, np.concatenate([X, X[:1]], 0) if kin else X, None, nap=nap and not kin)


def day_det(ten, P, N, rong=.010, day=.0016, mau="chi_do", mau_sang="#B04A3C", doan=None, kin=False, mat_duoi=True, tong=.5, mat=None, phai=.2):
    """Mot dai lua det doc duong P (k, 3), N phap tuyen (3,) hoac (k, 3) -> ([ban cao], ban thap). mat_duoi: dong ca mat duoi (day tu do, 8 tam giac / doan); False: nam sat mat khac (6 / doan). doan: so doan ban thap (mac dinh 1 / 1.6 cm).   Dung:  hi, lo = day_det('Quai', C, (0, -1, 0), .02, mau='son_den')"""
    P = np.asarray(P, float); N = np.broadcast_to(np.asarray(N, float), P.shape); Q = deu(np.c_[P][:, :3], 400); L = dai_duong(Q); i = ((Q[:, None] - P[None]) ** 2).sum(-1); w = 1 / (i + 1e-7); NN = nm((w[..., None] * N[None]).sum(1)); n = int(np.clip(L / .0006, 40, 900)); k = doan or max(int(L / .016), 2)
    def lay(m): t = np.linspace(0, 399, m + 1); t = t[:-1] if kin else t; return np.stack([np.interp(t, np.arange(400), Q[:, c]) for c in range(3)], 1), nm(np.stack([np.interp(t, np.arange(400), NN[:, c]) for c in range(3)], 1))
    A, B = lay(n), lay(k)
    if kin: A = tuple(np.concatenate([a, a[:1]], 0) for a in A)
    hi = _det_cao(ten + "_high", A[0], A[1], rong, day, mat or _vl(chi, mau, mau_sang, phai), tong, False, mat_duoi)
    if mat_duoi: return [hi], _ong_det(ten, B[0], B[1], rong / 2 * .98, day * .62, 4, kin)
    p, nn = B; T = nm(np.roll(p, -1, 0) - np.roll(p, 1, 0)) if kin else nm(np.gradient(p, axis=0)); nn = nm(nn - T * (nn * T).sum(1)[:, None]); b = np.cross(nn, T); x = np.array([-1.02, -.86, .86, 1.02]) * rong / 2; h = np.array([-.6, .95, .95, -.6]) * day; X = p[:, None] + b[:, None] * x[None, :, None] + nn[:, None] * h[None, :, None]; X = np.concatenate([X, X[:1]], 0) if kin else X; o = vo(ten, X, None, kin=False, nap=False)
    if np.cross(X[0, 2] - X[0, 1], X[1, 1] - X[0, 1]) @ nn[0] < 0: pass
    _quay(o, p, nn); return [hi], o


def _quay(o, p, n):
    """Lat mat neu phan lon quay vao trong (so voi phap tuyen n tai diem p gan nhat)."""
    d = 0.
    for q in o.data.polygons: c = np.array(q.center); i = int(((p - c) ** 2).sum(1).argmin()); d += q.area * float(np.array(q.normal) @ n[i])
    if d < 0: o.data.flip_normals()


def dai_buoc(ten, C, rong=.0070, vong=2, day=.0015, nut=0., ngoai=None, duoi=.045, no=False, mau="chi_do", mau_sang="#B04A3C", xuong_=(0, 0, -1), doan=22, seed=0):
    """Dai lua det quan `vong` vong quanh vong kin C (k, 3) (diem nam TREN mat, vd vong_chi('lowerarm_l', .9, .012)), nut that va hai duoi day -> (ban cao, ban thap).
    nut: vi tri nut 0..1 doc C, hoac diem (3,) (lay diem C gan nhat); ngoai: phap tuyen tung diem C, khong co thi lay huong xa tam vong; duoi: do dai hai dau day; no: them hai canh no; xuong_: huong ru xuong cua dau day; doan: so doan ban thap quanh vong.
    Dung:  hi, lo = dai_buoc('Buoc_l', vong_chi('calf_l', .2, .02), vong=3, nut=(.1, -.1, .4)); rigid(lo, 'calf_l')"""
    C = np.asarray(C, float); R = np.random.default_rng(seed); Q = deu(np.concatenate([C, C[:1]]), 361)[:-1]; Q = _mem(Q, 6, True); c0 = Q.mean(0); tr = nm(np.cross(Q - c0, np.roll(Q, -1, 0) - c0).sum(0)); T = nm(np.roll(Q, -1, 0) - np.roll(Q, 1, 0)); n0 = nm(np.cross(T, tr)) if ngoai is None else np.asarray(ngoai, float)[np.linspace(0, len(C) - 1e-6, 360, False).astype(int)]; n0 = _mem(n0 * np.sign(((Q - c0) * n0).sum(1).mean()), 8, True); n0 = nm(n0)
    i0 = int(nut * 360) % 360 if np.ndim(nut) == 0 else int(((Q - np.asarray(nut, float)) ** 2).sum(1).argmin()); Q, n0, T = (np.roll(a, -i0, 0) for a in (Q, n0, T)); B = nm(np.cross(n0, T)); a = np.arange(361) % 360; g = np.arange(361) / 360 * 2 * np.pi; mt = _vl(chi, mau, mau_sang, .2); hi, cao = [], vong * rong * 1.04
    for v in range(vong): e = (v - (vong - 1) / 2) * rong * 1.04 + .10 * rong * np.sin(g * (2 + v) + v * 1.7); e = e * (1 - .35 * np.exp(-(np.minimum(g, 2 * np.pi - g) / .18) ** 2)); P = Q[a] + B[a] * e[:, None] + n0[a] * (.0001 + .0006 * (.5 + .5 * np.sin(g * 3 + v * 2.1)))[:, None]; hi.append(_det_cao(ten + "_v%d" % v, P, n0[a], rong, day, mt, R.uniform(.3, .8)))
    i = np.linspace(0, 360, doan, False).astype(int); p, n, b = Q[i], n0[i], B[i]; x = np.array([-1.03, -.90, .90, 1.03]) * cao / 2; h = np.array([-.5, 1.2, 1.2, -.5]) * day; X = p[:, None] + b[:, None] * x[None, :, None] + n[:, None] * h[None, :, None]; lo = [vo("b", np.concatenate([X, X[:1]], 0), None, kin=False, nap=False)]; _quay(lo[0], p, n)
    c, n, t, b = Q[0], n0[0], T[0], B[0]; g = np.linspace(0, 2 * np.pi, 49); w = cao * .5 + .0012          # nut: mot vong ngan om ngang cac vong quan
    for lech, k in ((-.20, 0), (.24, 1)): P = c + n * (day * 1.0 + (day * 1.3 + .0008 * k) * np.cos(g))[:, None] + b * (w * np.sin(g))[:, None] + t * (rong * (lech + .22 * np.sin(g) * (1 - 2 * k)))[:, None]; hi.append(_det_cao(ten + "_n%d" % k, P, n * np.cos(g)[:, None] + b * np.sin(g)[:, None], rong * .95, day, mt, R.uniform(.3, .7), True))
    g = np.linspace(0, 2 * np.pi, 8, False); hh = np.array([-1., 1.]) * rong * .66; X = np.stack([c + n * (day * 1.0 + (day * 2.2 + .0006) * np.cos(g))[:, None] + b * ((w + day) * np.sin(g))[:, None] + t * e for e in hh]); lo.append(vo("n", X, None)); d = nm(np.asarray(xuong_, float)); d = nm(d - n * (d @ n) + n * .12); sd = nm(np.cross(n, d))
    for s in (-1, 1):
        L = duoi * R.uniform(.85, 1.1); q = np.linspace(0, 1, 7)[:, None]; P = c + n * (day * 2.2) + d * (L * q) + sd * s * (rong * .35 + L * (.34 * q - .16 * q ** 2)) + n * (.0045 * np.sin(np.pi * q * .9)); N = nm(n + sd * s * .35 * q - d * .2 * np.cos(q * 4)); h_, l_ = day_det("d", P, N, rong * .98, day, mau, mau_sang, doan=3, tong=R.uniform(.3, .8)); hi += h_; lo.append(l_)
        if no: a_ = np.linspace(0, 1, 13)[:, None]; r_ = duoi * .62; P = c + n * (day * 2.4 + .006 * np.sin(np.pi * a_)) + (sd * s * .95 - d * .05) * r_ * np.sin(np.pi * a_) ** .8 + d * (r_ * .34 * np.sin(2 * np.pi * a_) + r_ * .25 * np.sin(np.pi * a_) ** 2); h_, l_ = day_det("c", P, n + d * .5 * np.cos(np.pi * a_), rong * .98, day, mau, mau_sang, doan=7, tong=R.uniform(.3, .8)); hi += h_; lo.append(l_)
    return [join(hi, ten + "_high")], join(lo, ten)


def nut_hoa(ten, p, ngoai, len_=(0, 0, 1), r=.0026, co=.030, treo=.026, duoi=.016, tua=.030, canh_hoa=4, mau="day_trang", canh=4, doan=9, seed=0):
    """No day trang kieu agemaki: hai soi treo tu diem p, nut giua, `canh_hoa` vong day (2 hoac 4) nhu canh hoa, mot tua bong phia duoi -> (ban cao, ban thap ~470 tam giac; doan=6 con ~370, chi dung khi thieu ngan sach).
    p: diem treo (nam tren mat giap), ngoai: phap tuyen ra ngoai, len_: huong len; r ban kinh soi, co do dai canh hoa, treo khoang tu p toi nut, duoi tu nut toi tua, tua do dai chum tua (0 = khong). Tong chieu cao = treo + duoi + tua.
    Dung:  hi, lo = nut_hoa('No_l', (.33, -.09, 1.22), (.8, -.6, 0)); theo_tam(lo, tam_sode, (.33, -.09, 1.22))"""
    p = np.asarray(p, float); n = nm(np.asarray(ngoai, float)); y = np.asarray(len_, float); y = nm(y - n * (n @ y)); x = np.cross(y, n); R = np.random.default_rng(seed); mt = _vl(day_lua_, mau); c = p - y * treo + n * r * 2.4; hi, lo = [], []
    def soi(C, kin=False, ten_="s"): hi.append(soi_ben(ten_, C, r, 3, mat=mt, up=n, seed=seed + len(hi)))
    for s in (-1, 1): soi(np.array([p + n * r * .4 + x * s * r * .5, p + n * r * 1.9 + x * s * r * 1.05 - y * treo * .35, c + y * r * 1.5 + x * s * r * .8]))
    lo.append(_ong_det("t", np.array([p - n * r * .3, p + n * r * 1.7 - y * treo * .35, c]), np.tile(n, (3, 1)), r * 1.85, r * 1.0, canh))
    G = [(0., 1.), (180., 1.), (-52., .78), (232., .78)][:canh_hoa]
    for i, (g, k) in enumerate(G):
        g, k = math.radians(g + R.uniform(-9, 9)), co * k * R.uniform(.92, 1.08); u = x * math.cos(g) + y * math.sin(g); v = -x * math.sin(g) + y * math.cos(g); q = np.linspace(0, 1, 60)[:, None]; a = np.sin(np.pi * q) ** .78 * k; C = c + u * a + v * (-k * .42 * np.sin(2 * np.pi * q)) - y * (.16 * a * a / k) + n * (r * (.7 * (i % 2) - .2) + .10 * k * np.sin(np.pi * q) + r * .8 * np.cos(np.pi * q)); soi(C); j = np.linspace(2, 57, doan + 1).round().astype(int); C2 = C[j]; lo.append(_ong_det("c", C2, np.tile(n, (len(j), 1)), r * 1.05, r * 1.0, canh))
    g = np.linspace(0, 2 * np.pi * 2.6, 90); soi(c + y * (r * 2.3 * np.linspace(1, -1, 90))[:, None] + (x * np.cos(g)[:, None] * 1.35 + n * np.sin(g)[:, None]) * r * 1.75); a = np.linspace(0, 2 * np.pi, 6, False); lo.append(vo("n", np.stack([c + y * r * h + (x * np.cos(a)[:, None] * 1.3 + n * np.sin(a)[:, None]) * r * w for h, w in ((3.1, 1.5), (1.5, 2.55), (-1.5, 2.55), (-3.1, 1.5))]), None))
    e = c - y * (duoi + r * 2) - n * r * 1.2
    for s in (-1, 1): soi(np.array([c - y * r * 1.5 + x * s * r * .8, c - y * (duoi * .5) + x * s * r * 1.3, e + x * s * r * .4]))
    lo.append(_ong_det("d", np.array([c - y * r, c - y * duoi * .55, e]), np.tile(n, (3, 1)), r * 1.9, r, canh))
    if tua: hi.append(_tua(e, -y, r * 2.1, tua, mt, seed)); t = np.array([-.3, .5, 1.5, 2.3, 2.3 + .55 * tua / (r * 2.1), tua / (r * 2.1)]); w = np.array([.8, 1.35, 1.1, 1.25, 1.55, 1.25]); lo.append(vo("u", e - y * (t * r * 2.1)[:, None, None] + ((x * np.cos(a)[:, None] + n * np.sin(a)[:, None])[None] * (w * r * 2.1)[:, None, None]), None))
    return [join(hi, ten + "_high")], join(lo, ten)


def day_lua_(ten, mau): return day_lua(mau, ten)


def _tua(p, h, r, dai, mt, seed):
    """Chum tua bong: nut buoc + ~70 soi day."""
    R = np.random.default_rng(seed + 3); a = nm(np.cross(h, (.3, 1, .2))); b = np.cross(h, a); ds = []; v = np.linspace(0, 2 * np.pi * 2.2, 70); ds.append(soi_ben("n", p + h * (r * np.linspace(.7, 1.9, 70))[:, None] + (a * np.cos(v)[:, None] + b * np.sin(v)[:, None]) * r * .95, r * .30, 2, mat=mt)); e = ellipsoid("e", p + h * r * .6, (r * 1.15,) * 3, seg=24); bom_uv(unwrap(e)) if not e.data.uv_layers else None; mon(e); e.data.materials.append(mt); ds.append(e)
    for i in range(70): g, q = R.uniform(0, 6.28), math.sqrt(R.uniform(.05, 1)); d = a * math.cos(g) + b * math.sin(g); l = dai * R.uniform(.88, 1.05); C = np.array([p + h * r * 1.2 + d * r * .7 * q, p + h * r * 2.6 + d * r * q * 1.05, p + h * l * .65 + d * r * q * 1.45, p + h * l + d * r * q * R.uniform(1.0, 1.35)]); o = tube("s", spline(C, 12), r * .20, 6); bom_uv(o); mon(o, nho=1.2, to=2.); o.data.materials.append(mt); ds.append(o)
    return join(ds, "tua")


# ================================================================== trong so, UV, nuong
def _doc(o, ten): a = o.data.attributes[ten]; v = np.empty(len(a.data), F4); a.data.foreach_get("value", v); return v.astype(float)


def treo_xuong(o, xuong, tren=.02, mem=.05, cung=.5, chuoi2=None, pha=None):
    """Trong so mot tam treo (kusazuri, sode) theo chuoi xuong: xuong = [xuong giu mep tren, doan 1, doan 2, ...]; `tren` met dau dinh han vao xuong dau roi chuyen dan sang doan 1; cac doan sau chia theo cao do khop, chuyen trong khoang +- mem met.
    cung 0..1: moi la giap di thanh mot khoi (1 = ca la cung trong so, bac giua hai la gap lai; 0 = uon deu). chuoi2 + pha: chuoi xuong thu hai va ti le (0..1, ham cua vi tri dinh P (n, 3) hoac mang) de tron ngang, vd tam truoc giua hai chan.
    Dung:  treo_xuong(lo, ['pelvis', 'skirt_s_01_l', 'skirt_s_02_l'])
           treo_xuong(lo, ['pelvis', 'skirt_f_01_l', 'skirt_f_02_l'], chuoi2=['pelvis', 'skirt_f_01_r', 'skirt_f_02_r'], pha=.5)      # tam giua hai chan: trung binh hai ben, tam khong bi van. pha theo ngang (ham cua P) chi khi muon tam uon theo tung chan"""
    P = verts(o); t, la = _doc(o, "t_"), _doc(o, "la_")
    for k in np.unique(la):
        if k >= 0: f = la == k; a, b = t[f].min(), t[f].max(); t[f] = t[f] * (1 - cung) + (a + b) / 2 * cung
    z0, z1 = P[:, 2].max(), P[:, 2].min(); T = _doc(o, "t_"); k = np.polyfit(T, P[:, 2], 1); zt = np.polyval(k, t)          # cao do tuong ung cua t (tam treo gan thang dung)
    def W(ch): w = np.zeros((len(P), len(ch))); con = ss(tren * .5, tren * 1.5 + .02, t); w[:, 0] = 1 - con; kh = [GOC[x][2] for x in ch[2:]]; len_ = np.ones(len(P)); [(w.__setitem__((slice(None), i + 1), con * len_ * (1 - ss(h + mem, h - mem, zt))), len_.__imul__(ss(h + mem, h - mem, zt))) for i, h in enumerate(kh)]; w[:, len(ch) - 1] += con * len_; return w
    A = W(xuong); ten = list(xuong)
    if chuoi2: p = np.broadcast_to(np.asarray(pha(P) if callable(pha) else (.5 if pha is None else pha), float), (len(P),))[:, None]; A = np.concatenate([A * (1 - p), W(chuoi2) * p], 1); ten += list(chuoi2); u = list(dict.fromkeys(ten)); A = np.stack([A[:, [i for i, x in enumerate(ten) if x == y]].sum(1) for y in u], 1); ten = u
    ghi_trong_so(o, ten, A); return o


def theo_tam(o, tam, p=None):
    """Vat nho (no, khoen, dinh) di cung khoi voi cho cua `tam` (da co trong so) gan diem p nhat; p None: tam cua vat.   Dung:  theo_tam(no_lo, sode_lo, P)"""
    p = verts(o).mean(0) if p is None else np.asarray(p, float); i = int(((verts(tam) - p) ** 2).sum(1).argmin()); g = {x.index: x.name for x in tam.vertex_groups}; w = [(g[e.group], e.weight) for e in tam.data.vertices[i].groups if e.weight > 0]; ghi_trong_so(o, [a for a, _ in w], np.tile([b for _, b in w], (len(o.data.vertices), 1))); return o


def goi_uv(o, margin=.004):
    """Xep cac manh UV (dang theo met) vao 0..1, GIU ti le giua cac manh (xep_uv thi keo moi manh ve cung mat do)."""
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=margin, rotate=True); bpy.ops.object.mode_set(mode="OBJECT"); return o


def _nuong(low, highs, ten, size, cage, ao, k, lan=16):
    """Nhu bake() cua bo_dung nhung it luot hon (mau; nham + kim loai chung mot luot; phap tuyen; AO) va nuong lon gap k lan roi lay trung binh: mep day, mep la khong rang cua. Cuoi cung loang mep manh UV `lan` diem anh."""
    s = bpy.context.scene; C = s.cycles; s.render.engine = "CYCLES"; C.device = "CPU"; C.use_denoising = False; C.use_adaptive_sampling = False; s.render.threads_mode = "FIXED"; s.render.threads = 5; t0 = time.time(); B = s.render.bake; B.use_selected_to_active = True; B.cage_extrusion = cage; B.max_ray_distance = cage * 2.5; B.margin = 0
    hidden = [o for o in s.objects if o not in highs and o != low and not o.hide_render]; [setattr(o, "hide_render", True) for o in hidden]; tgt = bpy.data.materials.new("_bake"); tgt.use_nodes = True; low.data.materials.clear(); low.data.materials.append(tgt); low.data.polygons.foreach_set("material_index", [0] * len(low.data.polygons)); [o.select_set(o in highs or o == low) for o in s.objects]; bpy.context.view_layer.objects.active = low
    def go(loai, mau, data=True): i = bpy.data.images.get("_lam") or None; (bpy.data.images.remove(i) if i else None); i = bpy.data.images.new("_lam", size * k, size * k, alpha=False); i.colorspace_settings.name = "Non-Color" if data else "sRGB"; t = tgt.node_tree.nodes.get("_B") or tgt.node_tree.nodes.new("ShaderNodeTexImage"); t.name = "_B"; t.image = i; tgt.node_tree.nodes.active = t; C.samples = mau; bpy.ops.object.bake(type=loai, use_clear=True); a = pixels(i)[..., :3].copy(); bpy.data.images.remove(i); return a
    def phat(ham, data):
        giu = []
        for m in {m for h in highs for m in h.data.materials if m}:
            t = m.node_tree; p = next(x for x in t.nodes if x.type == "BSDF_PRINCIPLED"); o = next(x for x in t.nodes if x.type == "OUTPUT_MATERIAL"); e = t.nodes.new("ShaderNodeEmission"); them = ham(t, p, e.inputs[0]); t.links.new(e.outputs[0], o.inputs[0]); giu.append((t, p, o, [e] + them))
        a = go("EMIT", 1, data)
        for t, p, o, xoa in giu: t.links.new(p.outputs[0], o.inputs[0]); [t.nodes.remove(x) for x in xoa]
        return a
    def noi(t, q, dich):
        if q.is_linked: t.links.new(q.links[0].from_socket, dich)
        else: v = q.default_value; dich.default_value = (tuple(v) if hasattr(v, "__len__") else (v, v, v, 1)) if hasattr(dich.default_value, "__len__") else v
    def rm(t, p, d): c = t.nodes.new("ShaderNodeCombineColor"); noi(t, p.inputs["Roughness"], c.inputs[1]); noi(t, p.inputs["Metallic"], c.inputs[2]); t.links.new(c.outputs[0], d); return [c]
    def bc(t, p, d): noi(t, p.inputs["Base Color"], d); return []
    ORM = phat(rm, True); phu = (ORM[..., 1] > .02).astype(F4); gop = lambda a: a.reshape(size, k, size, k, -1).sum((1, 3)); S = gop(phu)[..., 0]; nho_ = lambda a: gop(a * phu[..., None]) / np.maximum(S, 1)[..., None]; ORM = nho_(ORM); A = {"BC": nho_(phat(bc, False)), "N": nho_(go("NORMAL", 1))}; A["N"] = nm(A["N"] * 2 - 1) * .5 + .5; ORM[..., 0] = nho_(go("AO", ao))[..., 0]; A["ORM"] = ORM
    c, buoc_ = S > 0, []
    for _ in range(lan):          # loang mep
        q = np.zeros(c.shape, F4); g = [(np.roll(c, e, d), e, d) for d, e in ((0, 1), (0, -1), (1, 1), (1, -1))]; [q.__iadd__(x) for x, _, _ in g]; m = ~c & (q > 0)
        for a in A.values(): T = sum(np.roll(a, e, d) * x[..., None] for x, e, d in g); a[m] = T[m] / q[m][:, None]
        c = c | m
    for t, a in A.items(): a[~c] = dict(N=(.5, .5, 1), ORM=(1, .8, 0)).get(t, a[c].mean(0)); array_png("%s_%s" % (ten, t), a, True)
    for o in hidden: o.hide_render = False
    B.use_selected_to_active = False; low.data.materials.clear(); low.data.materials.append(game_material(ten)); low.data.update(); print("NUONG %s %d (x%d) trong %.0fs" % (ten, size, k, time.time() - t0), flush=True)


def uv_met(o):
    """Dua UV cua ban thap (vd vua unwrap(), dang 0..1) ve ti le met, de mat do anh bang cac ban thap khac trong nuong_bo. nuong_bo tu goi khi UV lech xa ti le met."""
    me = o.data; u = np.empty(len(me.loops) * 2, F4); d = me.uv_layers.active.data; d.foreach_get("uv", u); u = u.reshape(-1, 2); a = b = 0.
    for p in me.polygons: q = u[list(p.loop_indices)]; x, y = q.T; a += abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2; b += p.area
    k = math.sqrt(b / max(a, 1e-12))
    if not .5 < k < 2.: d.foreach_set("uv", (u * k).ravel().astype(F4)); print("  UV %s -> met (x %.3f)" % (o.name, k))
    return o


def nuong_bo(ten, nhom, size=2048, cage=.006, cach=2.5, margin=.003, khu_rang=2, ao=24):
    """Nhu nuong_tach nhung giu mat do UV theo met. nhom: [(thap | [thap...], [cao...]) hoac (thap, cao, ti_le)]; ti_le: mat do anh cua nhom (.8 = it hon). khu_rang=2: nuong gap doi roi thu nho, mep day khong rang cua (1 = tat, nhanh gap ba); ao: so mau bong khe moi diem anh. cage .006 hop voi tam_la / nut_hoa / dai_buoc; giu <= .010. Trong so cua tung ban thap duoc giu. -> mot vat ten `ten`, vat lieu MB_<ten>, anh tex/<ten>_BC/N/ORM.png"""
    L, H = [], []
    for i, nh in enumerate(nhom):
        for o in nh[0] if isinstance(nh[0], (list, tuple)) else [nh[0]]:
            a = o.data.attributes.new("lech_", "FLOAT", "POINT"); a.data.foreach_set("value", np.full(len(o.data.vertices), i * cach, F4)); deform(o, lambda P, N: P + (i * cach, 0, 0)); L.append(o)
            uv_met(o)
            if len(nh) > 2: u = np.empty(len(o.data.loops) * 2, F4); d = o.data.uv_layers.active.data; d.foreach_get("uv", u); d.foreach_set("uv", u * nh[2])
        for o in nh[1]: o.location.x += i * cach; H.append(o)
    lo = join(L, ten); bpy.context.view_layer.update(); goi_uv(lo, margin); _nuong(lo, H, ten, size, cage, max(int(ao / khu_rang ** 2), 4), khu_rang); x = np.empty(len(lo.data.vertices), F4); lo.data.attributes["lech_"].data.foreach_get("value", x); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); lo.data.attributes.remove(lo.data.attributes["lech_"])
    for i, nh in enumerate(nhom):
        for o in nh[1]: o.location.x -= i * cach
    bpy.context.view_layer.update(); return lo


# ================================================================== xem thu
def _sode_thu(x=0., z=1.):
    t = np.linspace(-1, 1, 15); h = np.linspace(0, 1, 9); return np.stack([np.stack([x + (.108 + .006 * q) * np.sin(t * 1.12), .05 - (.108 + .006 * q) * np.cos(t * 1.12) - .02 * np.sin(q * 2.2), 0 * t + z + .13 - .26 * q], 1) for q in h])


def _nguc_thu(x=0., z=1.):
    a = np.linspace(-1, 1, 21) * 1.35; h = np.linspace(0, 1, 11); return np.stack([np.stack([x + (.178 - .012 * q) * np.sin(a) * (1 + .05 * np.sin(2 * a) ** 2), .08 - (.145 + .022 * np.sin(q * 2.4)) * np.cos(a), 0 * a + z + .19 - .38 * q], 1) for q in h])


def _demo(che, px):
    reset(); ds = []; cao = che == "cao"
    B = dict(sode=lambda: tam_la("lamen_sode", _sode_thu(), 5, dinh_tren=True, tam_giac=1300, seed=1), nguc=lambda: tam_la("lamen_nguc", _nguc_thu(.55 if cao else .55), 7, buoc=.024, rong_chi=.0060, chop=.055, cat_tren=lambda s: .125 * ss(.60, 1., np.abs(2 * s - 1)), vien="td", duoi="cheo", tam_giac=2600, seed=2, o_luoi=.0012))
    S = []
    for t, f in B.items():
        hi, lo = f(); P = verts(lo)
        if cao: lo.hide_render = True; S.append((t, hi))
        else: o = nuong_bo("lamen_" + t, [(lo, hi)], px); [bpy.data.objects.remove(q) for q in hi]; S.append((t, [o]))
    C = dict(sode=((0, -.05, 1.), .36), nguc=((.55, -.05, 1.), .52)); k = "cao_" if cao else ""
    import bo_dung as BD; BD._light(); key = bpy.context.scene.objects["_key"]; cu = key.rotation_euler.copy()
    for t, v in S:
        c, w = C[t]; shoot("lamen_%s%s_truoc" % (k, t), center=c, width=w, dir=(.15, -1, .12), only=v, px=1100); shoot("lamen_%s%s_cheo" % (k, t), center=c, width=w * .62, dir=(-.75, -1, .45), only=v, px=1100)
        key.rotation_euler = Vector((-1.0, -.12, .25)).to_track_quat("Z", "Y").to_euler(); shoot("lamen_%s%s_xien" % (k, t), center=(c[0], c[1], c[2] - .03), width=w * .42, dir=(-.15, -1, .05), only=v, px=1100); key.rotation_euler = cu
    if not cao: shoot("lamen_xa", center=(.27, 0, 1), width=2.2, dir=(-.2, -1, .1), px=1000); shoot("lamen_sau", center=(.27, 0, 1), width=1.1, dir=(.3, 1, .1), px=1000); [print("  ", v[0].name, tris(v[0]), "tam giac") for _, v in S]


def _the(px):
    """Kiem tra trong so va kich thuoc tren nguoi that: sode phai, kusazuri truoc + hong, no, dai buoc."""
    reset(); ng = nguoi(); nh = []
    for s, f in (("l", 1), ("r", -1)):          # sode: om ngoai bap tay; cot trai -> phai nhin tu ngoai
        a, b = BONE["upperarm_" + s]; t = np.linspace(-1, 1, 13) * 1.15; c0 = a + (b - a) * .05; X = np.stack([np.stack([c0[0] + f * (.045 * h + .062 + .022 * h + .070 * (np.cos(t) - 1) + .020), c0[1] + f * .115 * np.sin(t), 0 * t + 1.485 - .262 * h], 1) for h in np.linspace(0, 1, 7)])
        hi, lo = tam_la("Sode_" + s, X, 5, dinh_tren=True, seed=3 + f); tron_xuong(lo, {"clavicle_" + s: ss(.16, .0, _doc(lo, "t_")) * .5, ("upperarm_l" if s == "l" else "upperarm_twist_01_r"): 1 - ss(.16, .0, _doc(lo, "t_")) * .5}); nh.append((lo, hi))
        p = X[-1, 11] + (0, 0, .018); n = nm(X[-1, 11] - X[-1, 6] + V(f * .05, 0, 0)); h2, l2 = nut_hoa("No_" + s, p + n * .004, n); theo_tam(l2, lo, p); nh.append((l2, h2, .8))
        C = vong_chi("lowerarm_" + s, .86, .0012); h2, l2 = dai_buoc("Buoc_" + s, C, nut=C[0] + V(f * .1, -.1, 0), no=s == "l"); an_theo_nguoi(l2, ("lowerarm", "hand")); nh.append((l2, h2, .8)); NO = (p, n, C[0] + V(f * .01, -.03, 0)) if s == "l" else NO
    R0, R1 = vong_than(1.045, .035, 96), vong_than(.93, .060, 96);
    for ten, g, ch, c2 in (("f", 48, ["pelvis", "skirt_f_01_l", "skirt_f_02_l"], ["pelvis", "skirt_f_01_r", "skirt_f_02_r"]), ("s", 27, ["pelvis", "skirt_s_01_l", "skirt_s_02_l"], None)):
        j = np.linspace(g + 7, g - 7, 11); lay = lambda Q: np.stack([np.interp(j, np.arange(96), Q[:, i]) for i in range(3)], 1); A, B = lay(R0), lay(R1); D = B - A; X = np.stack([A + D * (1.3 * q + 1.9 * q * q * 0) * (1, 1, 0) + (0, 0, -.38 * q) for q in np.linspace(0, 1, 9)]); hi, lo = tam_la("Vat_" + ten, X, 4, treo=.085, cat_duoi=lambda s: .020 * np.abs(2 * s - 1) ** 2.5, tam_giac=1000, seed=7)
        treo_xuong(lo, ch, chuoi2=c2, pha=.5) if c2 else treo_xuong(lo, ch); nh.append((lo, hi))
    o = nuong_bo("lamen_the", nh, px, ao=16); [bpy.data.objects.remove(q) for x in nh for q in x[1]]; print("  tong ban thap", tris(o))
    [shoot("lamen_the_no", center=NO[0] - V(0, 0, .035), width=.16, dir=NO[1] + V(0, 0, .15), the="goc", px=900), shoot("lamen_the_buoc", center=NO[2], width=.17, dir=V(.35, -1, .1), the="goc", px=900), shoot("lamen_the_vat", center=(.06, -.15, .86), width=.48, dir=(.5, -1, .1), the="goc", px=1100)]
    for t in ("goc", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay"): shoot("lamen_the_" + t, "tq2", the=t, compare=False, px=1000, **(dict(center=(0, 0, 1.05), width=1.5)))


if __name__ == "__main__":
    AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []; che = AR[0] if AR else "demo"; px = int(AR[1]) if len(AR) > 1 else 1024
    _the(px) if che == "the" else _demo(che, px)
