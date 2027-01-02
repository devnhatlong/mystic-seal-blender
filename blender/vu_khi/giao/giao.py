"""Giao dai (yari) 2.30 m: can go son den cu, day may va chi do quan phang, khau sat co vien vang, luoi thang hai canh co song giua, chan sat bat canh. Mon roi, nhan vat nao tren bo xuong chung cung cam duoc.
  python chay.py giao.py              dung ban cao + ban thap, nuong tex/giao_{BC,N,ORM}.png, luu parts/giao.blend (the goc, nam trong tay) va giao.blend (dung thang de xem)
  python chay.py giao.py --xuat       fbx/giao.fbx, fbx/vat_lieu.json, fbx/cho_deo.json cho Unreal (doc parts/giao.blend)
  python chay.py giao.py --deo        do khe ho khi deo sau lung voi nguoi mac dinh va samurai (sua DEO roi chay lai)
  python chay.py giao.py --anh        anh thu vao anh/_*.png (them --cao: chup ban cao, khong nuong; --co=1024: nuong nho cho nhanh)
Truc rieng khi dung hinh: z doc can, 0 = chan sat, 2.30 = mui; y = phap tuyen mat luoi, x = phia hai canh luoi. Dat vao tay (xem dat_tay): truc can theo KIEM["huong"], mat luoi theo KIEM["mat"], diem cach chan CAM nam dung KIEM["tam"] (giua long ban tay phai),
roi xuat theo truc xuong sword_r y nhu katana: trong Unreal gan vao sword_r voi bien doi bang khong la nam trong tay. Can tron deu ban kinh R0 tu .125 toi 1.75 m (day quan day duoi 1 mm) de hai tay truot doc can.
Lam vu khi moi: chep thu muc nay, sua cac ham ban_cao() / ban_thap(), giu dat_tay() va xuat()."""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); NV = os.path.normpath(os.path.join(HERE, "..", "..", "nhan_vat")); sys.path.insert(0, os.path.join(NV, "hoang_hiep"))
import bo_dung as BD
from vat_lieu import *
import vat_lieu as VL
HERE = os.path.dirname(os.path.abspath(__file__)); TEX, PARTS, ANH, FBX = (os.path.join(HERE, d) for d in ("tex", "parts", "anh", "fbx")); BD.TEX, BD.PARTS, BD.ANH = TEX, PARTS, ANH; [os.makedirs(d, exist_ok=True) for d in (TEX, PARTS, ANH, FBX)]
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []; CO = int(next((a[5:] for a in AR if a.startswith("--co=")), 2048)); PI = math.pi; H_, C_ = VL._nh, VL._cg

# ================================================================== so do (met, z tinh tu chan sat)
DAI, CAM, R0 = 2.30, 1.05, .0155                                   # tong dai, diem cam giua long ban tay phai, ban kinh can
Z_CHAN, Z_TREN, Z_LUOI = .1243, 1.7520, 1.9735                    # het chan sat, het doan can tron, het khau (luoi lo ra tu day)
CHAN = [(0, 0), (0, .0045), (.0012, .0060), (.010, .0078), (.035, .0108), (.065, .0138), (.092, .0160), (.1005, .0166), (.1020, .0182), (.1045, .0192), (.1075, .0192), (.1100, .0182), (.1112, .0170), (.1215, .0170), (.1235, .0166), (Z_CHAN, R0)]
VONG = [(Z_TREN, R0), (1.7524, .0170), (1.7538, .0178), (1.7588, .0178), (1.7602, .0171)]          # dai sat duoi doan quan thung
THUNG = [(1.7604, .0168), (1.8616, .0168)]                                                         # thung gai quan duoi khau
KHAU = [(1.8620, .0172), (1.8634, .0184), (1.8690, .0184), (1.8705, .0176), (1.8730, .0172), (1.8900, .0168), (1.9200, .0158), (1.9460, .0150), (1.9475, .0158), (1.9500, .0166), (1.9545, .0166), (1.9570, .0158), (1.9585, .0148), (1.9680, .0142), (1.9725, .0132), (Z_LUOI, .0118), (Z_LUOI, .0080), (Z_LUOI, 0)]
DAY_QUAN = [(.168, .012, "may"), (.196, .012, "may"), (.690, .036, "chi"), (1.300, .036, "chi"), (1.436, .010, "may"), (1.492, .012, "may"), (1.548, .014, "may"), (1.602, .016, "may"), (1.654, .018, "may"), (1.704, .022, "may")]          # (z duoi, rong, loai): day tren mat can duoi 1 mm, cang gan luoi cang day
MON_TAY = [(.30, .62, .8), (.84, 1.27, 1.)]                         # hai cho tay hay nam: son mon toi go, bong mo hoi
LUOI_Z = 1.966                                                     # goc luoi an trong khau
W_ = ([LUOI_Z, 1.998, 2.006, 2.022, 2.050, 2.110, 2.190, 2.240, 2.270, 2.290, DAI], [.0090, .0088, .0098, .0192, .0196, .0172, .0188, .0172, .0122, .0054, 0])          # nua ban luoi: co that, vai no, eo nhe, bung, mui
D_ = ([LUOI_Z, 2.000, 2.032, 2.080, 2.200, 2.270, DAI], [.0090, .0088, .0072, .0066, .0056, .0038, 0])                                                                # nua day o song giua
VAT = 3.6e-3                                                       # be rong vat mai hai canh luoi
DEO = dict(xuong="spine_05", nghieng=20., nga=3., chan=.13, qua=V(-.09, .241, 1.22))                  # deo sau lung (the goc): nghieng = do khoi phuong dung (luoi sau vai phai), nga = do nga ra sau o dau luoi, chan = do cao dau chan sat, qua = mot diem truc can di qua; mat luoi ap theo lung


def dat_tay():
    """Ma tran tu truc rieng vao the goc: nam trong long ban tay phai."""
    z, y = KIEM["huong"], KIEM["mat"]; M = np.eye(4); M[:3, :3] = np.stack([cheo(y, z), y, z], 1); M[:3, 3] = KIEM["tam"] - z * CAM; return M


def dat_lung():
    """Ma tran tu truc rieng vao cho deo sau lung (the goc)."""
    a, b = math.radians(DEO["nghieng"]), math.radians(DEO["nga"]); z = don(V(-math.sin(a), math.sin(b), math.cos(a))); y = don(V(0, 1, 0) - z * z[1]); M = np.eye(4); M[:3, :3] = np.stack([cheo(y, z), y, z], 1); M[:3, 3] = DEO["qua"] - z * ((DEO["qua"][2] - DEO["chan"]) / z[2]); return M


# ================================================================== ham hinh
def muot(z, Z, F):
    """Noi suy bac ba khong vot (PCHIP)."""
    Z, F = np.asarray(Z, float), np.asarray(F, float); h = np.diff(Z); d = np.diff(F) / h; m = np.zeros(len(Z)); k = d[:-1] * d[1:] > 0; w1, w2 = 2 * h[1:] + h[:-1], h[1:] + 2 * h[:-1]; m[1:-1][k] = (w1 + w2)[k] / (w1[k] / d[:-1][k] + w2[k] / d[1:][k]); m[0], m[-1] = d[0], d[-1]
    i = np.clip(np.searchsorted(Z, z, "right") - 1, 0, len(h) - 1); t = (z - Z[i]) / h[i]; return F[i] * (1 + 2 * t) * (1 - t) ** 2 + m[i] * h[i] * t * (1 - t) ** 2 + F[i + 1] * t * t * (3 - 2 * t) + m[i + 1] * h[i] * t * t * (t - 1)


def canh8(z, t):
    """Chan sat bat canh: he so ban kinh o goc t (1 o canh), tron dan ve vong khoa."""
    k = ss(.100, .086, z) * ss(.0, .004, z); a = (t % (PI / 4)) - PI / 8; return 1 - k * (1 - math.cos(PI / 8) / np.cos(a)) * 1.0


def xoay_tron(Zr, t):
    """(m, 2) duong sinh (z, r) x goc t (n,) -> luoi (m, n, 3)."""
    Zr = np.asarray(Zr, float); z = Zr[:, :1].repeat(len(t), 1); r = Zr[:, 1:] * canh8(z, t[None]); return np.stack([r * np.cos(t), r * np.sin(t), z], 2)


def luoi_xy(z, a):
    """Mat luoi phia +y: a = -1..1 ngang ban luoi -> (x, y)."""
    w, h = muot(z, *W_), muot(z, *D_); e = np.minimum(VAT, w * .34); yb = np.minimum(.00036 * e / 1e-3, h * .62); d = w * (1 - np.abs(a)); x = w * a; u = np.clip((d - e) / np.maximum(w - e, 1e-9), 0, 1); kim = np.where(d < e, .00008 * ss(0, .004, DAI - z) + (yb - .00008) * np.clip(d / np.maximum(e, 1e-9), 0, 1), yb + (h - yb) * (u - .17 * np.sin(PI * u)))
    tr = ss(2.034, 2.000, z); return x, kim + (h * np.sqrt(np.maximum(1 - a * a, 0)) - kim) * tr


# khan rach buoc duoi khau: vong quan, nut, hai duoi nam doc can (sat can nen xoay giao the nao cung khong vo ly)
KHAN = dict(z=1.843, cao=.0125, goc=math.radians(35), duoi=[dict(dai=.066, rong=.023, goc=-.42, lech=-.25, nang=.0000, hat=3), dict(dai=.050, rong=.020, goc=.48, lech=.42, nang=.0018, hat=8)])
def vong_khan(n, m, sau=0.):
    """Vong vai quan: mat cat khep kin (m diem) chay quanh can (n + 1 cot)."""
    t = np.linspace(0, 2 * PI, n + 1); a = np.linspace(0, 2 * PI, m + 1)[:, None]; c, s = np.cos(a), np.sin(a); e = lambda q, k: np.sign(q) * np.abs(q) ** k; z = KHAN["z"] + KHAN["cao"] * e(s, .7) * (1 + .10 * np.sin(2 * t + 1) + .06 * np.sin(5 * t)) + .0016 * np.sin(t + .6); r = .0180 + .0024 * e(c, .6) + .0007 * np.sin(3 * t + 2 * s)
    if sau: f = np.sin(s * 9 + 1.6 * np.sin(t * 2 + .5) + .8 * np.sin(5 * t)); r = r + np.maximum(c, 0) ** .5 * (sau * f - sau * .5)
    return np.stack([r * np.cos(t), r * np.sin(t), z * np.ones_like(t)], 2), a, t


def nut_khan(n, m, sau=0.):
    """Nut buoc: khoi bau duc ep sat vong vai."""
    u, v = np.linspace(0, 2 * PI, n + 1), np.linspace(0, PI, m + 1)[:, None]; d = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v) * np.ones_like(u)], 2); k = 1 + .10 * np.sin(2 * u + 1.) * np.sin(v) ** 2 - .16 * np.exp(-((u - PI) / .5) ** 2) * np.sin(v)
    if sau: k = k + sau * np.sin(5 * v + 2.2 * np.sin(u + .4)) * np.sin(v)
    g, r, z = KHAN["goc"], .0222, KHAN["z"] - .0005; e, t = V(math.cos(g), math.sin(g), 0), V(-math.sin(g), math.cos(g), 0); q = d * k[..., None] * (.0100, .0066, .0084); return V(0, 0, z) + e * r + q[..., :1] * t + q[..., 1:2] * e + q[..., 2:] * V(.0, 0, 1)


def duoi_khan(D, m, n, sau=0.):
    """Duoi vai: tam mong khep kin (mat ngoai n + 1 cot roi mat trong), m + 1 hang doc theo can ve phia chan; dau duoi rach lom chom."""
    s = np.linspace(0, 1, m + 1)[:, None]; v = np.linspace(-1, 1, n + 1); R = np.random.default_rng(D["hat"]); vv = np.linspace(-1, 1, 9); L = D["dai"] * np.interp(v, vv, 1 - .30 * R.uniform(0, 1, 9) * (np.arange(9) % 2 * .6 + .4)); w = D["rong"] * (.62 + .50 * ss(0, .35, s) - .10 * ss(.7, 1, s)); r0 = .0197 + D["nang"] + .0016 * np.sin(PI * s) + .0010 * s
    g = KHAN["goc"] + D["goc"] + D["lech"] * s; f = (.0011 * np.sin(v * 4.6 + D["hat"] + 1.2 * s) + .0006 * np.sin(v * 9 + 2 * D["hat"])) * (.35 + .65 * s) + .0009 * np.sin(s * 9 + D["hat"] + v)
    if sau: f = f + sau * np.sin(v * 23 + 3 * s + D["hat"])
    day = .00065 * (1 - ss(.97, 1., s)) * ss(0, .03, s) * np.sqrt(np.maximum(1 - v ** 8, 0)); X = []
    for k, q in ((1, slice(None)), (-1, slice(-2, None, -1))): r = r0 + f + k * day; t = g + v * w / 2 / .0205; X.append(np.stack([r * np.cos(t), r * np.sin(t), KHAN["z"] - .002 - s * L], 2)[:, q])
    return np.concatenate(X, 1)


# ================================================================== vat lieu (toa do vat = truc rieng, tho go chay theo z)
def m_son():
    """Son then den nau tren go soi: tray_ 0..1 son mon lo lop lot do nau roi toi go; bong_ cho tay cam lau nam bong mo hoi."""
    n = Nut("SonCan"); c, q = VL._ct(n); S = srgb; lon, vua, nho = n.noise(9, 5, .6, .5, (1, 1, .22)), n.noise(44, 6, .66, .5, (1, 1, .22)), n.noise(170, 5, .7, .2, (1, 1, .5)); doc, tho = n.noise(330, 4, .62, .1, (1, 1, .014)), n.noise(150, 5, .66, .5, (1, 1, .030)); x = n.math("MAXIMUM", VL._xuoc(n, 1.8), VL._xuoc(n, 3.4)); T, B = n.attr("tray_"), n.attr("bong_")
    m = n.mix(S("#15100E"), S("#2C211C"), n.ramp(n.mix(n.mix(lon, vua, .5), doc, .25), (.30, 0), (.70, 1))); m = n.mix(m, S("#4A3B32"), H_(n, n.ramp(n.mix(doc, vua, .35), (.48, 0), (.66, 1)), .55)); m = n.mix(m, S("#5E4E42"), H_(n, x, .38))
    f = C_(n, C_(n, C_(n, H_(n, T, .30), H_(n, n.math("MULTIPLY", T, B), .17)), H_(n, c, .20)), H_(n, n.math("SUBTRACT", n.mix(n.mix(n.noise(64, 7, .74, .8, (1, 1, .20)), tho, .35), nho, .28), .5), 1.9)); lot = n.ramp(f, (.195, 0), (.245, 1)); go_ = n.ramp(f, (.285, 0), (.37, 1)); g = n.mix(S("#38271A"), S("#73573A"), n.ramp(n.mix(tho, doc, .5), (.34, 0), (.66, 1))); g = n.mix(g, S("#8E7048"), H_(n, n.ramp(doc, (.56, 0), (.70, 1)), .35)); g = n.mix(g, n.mix(g, S("#2E2018"), .55), n.ramp(lon, (.45, 0), (.7, 1)))
    m = n.mix(m, S("#42231A"), lot); m = n.mix(m, g, go_); m = n.mix(m, S("#070504"), H_(n, q, .8)); r = n.mix(n.ramp(n.mix(vua, doc, .5), (.3, .30), (.7, .46)), .60, n.math("MAXIMUM", lot, H_(n, x, .6))); r = n.mix(r, n.mix(.80, .42, B), go_); r = n.mix(r, .85, H_(n, q, .7)); m, r, k = VL._phu(n, m, r, 0., q, 0., .30, None)
    return n.xong(m, r, k, n.math("SUBTRACT", C_(n, H_(n, vua, .3), H_(n, doc, .26)), C_(n, C_(n, H_(n, lot, .5), H_(n, go_, .5)), H_(n, x, .25))), .28, .0010)


def m_soi(ten, mau, k=.4):
    """Day quan: may che (vang nau), gai, chi do. mau = (khe toi, than, bac)."""
    n = Nut(ten); c, q = VL._ct(n); S = srgb; lon, vua, nho, min_ = n.noise(22, 5, .6, .4), n.noise(90, 5, .66), n.noise(420, 4, .7), n.noise(1100, 3, .6, 0., (1, 1, 3)); m = n.mix(S(mau[0]), S(mau[1]), n.ramp(n.mix(n.mix(lon, vua, .5), nho, .35), (.28, 0), (.62, 1))); m = n.mix(m, n.mix(m, S(mau[2]), .6), n.attr("sac_")); m = n.mix(m, S(mau[2]), H_(n, c, n.ramp(n.mix(vua, nho, .5), (.34, .2), (.62, .8)))); m = n.mix(m, S("#0D0906"), H_(n, q, .88)); m = n.mix(m, S("#1F1610"), H_(n, n.ramp(n.mix(n.noise(30, 6, .7, .6), nho, .3), (.48, 0), (.66, 1)), .72))
    r = n.mix(n.ramp(nho, (.3, .55), (.7, .80)), .92, H_(n, q, .7)); m, r, kl = VL._phu(n, m, r, 0., q, 0., .25, None); return n.xong(m, r, kl, C_(n, H_(n, min_, .5), H_(n, nho, .5)), k, .0007)


def m_sat(ten="SatDen"):
    """Sat ren phu den: canh mon sang, gi nau trong khe va noi gi_; vang_ = vien ma vang da mon."""
    n = Nut(ten); c, q = VL._ct(n); S = srgb; lon, vua, nho = n.noise(16, 5, .6, .5), n.noise(70, 6, .64, .4), n.noise(260, 5, .66); x = H_(n, n.math("MAXIMUM", VL._xuoc(n, 2.4), VL._xuoc(n, 5.)), .6); V_ = n.attr("vang_")
    m = n.mix(S("#2A2725"), S("#5A5550"), n.ramp(n.mix(n.mix(lon, vua, .5), nho, .3), (.32, 0), (.66, 1))); m = n.mix(m, S("#A8A39A"), H_(n, n.math("MAXIMUM", c, x), n.ramp(vua, (.3, .35), (.6, .95)))); gs = H_(n, n.ramp(C_(n, n.noise(30, 7, .72, .8), n.math("SUBTRACT", H_(n, n.attr("gi_"), .30), .24)), (.40, 0), (.56, 1)), .80); m = n.mix(m, n.mix(S("#6A3C26"), S("#2C1B14"), n.ramp(n.mix(nho, vua, .4), (.4, 0), (.6, 1))), gs)
    g = n.mix(S("#3A2E1C"), S("#7C6740"), n.ramp(n.mix(vua, nho, .4), (.30, 0), (.55, 1))); g = n.mix(g, S("#BBA274"), n.ramp(c, (.1, 0), (.7, 1))); vv = n.ramp(C_(n, V_, n.math("SUBTRACT", n.ramp(C_(n, n.mix(vua, nho, .45), H_(n, c, .12)), (.50, 1), (.62, .10)), 1.)), (.20, 0), (.45, 1)); m = n.mix(m, g, vv); m = n.mix(m, S("#0C0908"), H_(n, q, .85))
    r = n.mix(n.ramp(n.mix(vua, nho, .5), (.3, .38), (.7, .58)), .32, n.math("MAXIMUM", H_(n, c, .6), H_(n, vv, .55))); bu = n.math("MAXIMUM", gs, H_(n, q, .8)); r = n.mix(r, .85, bu); mt = n.mix(1., .12, bu); m, r, mt = VL._phu(n, m, r, mt, q, 0., .25, None); return n.xong(m, r, mt, n.math("SUBTRACT", C_(n, C_(n, H_(n, vua, .5), H_(n, nho, .35)), H_(n, gs, .35)), H_(n, x, .4)), .34, .0008)


def m_thep():
    """Thep luoi: mat toi van mai doc, vat_ = dai mai sang o hai canh, toi_ = xin cu gan khau."""
    n = Nut("ThepGiao"); c, q = VL._ct(n); S = srgb; w, w2, mo = n.noise(900, 3, .6, 0., (1, 1, .006)), n.noise(340, 4, .62, 0., (1, 1, .012)), n.noise(30, 4, .6, .4, (1, 1, .25)); hada = n.noise(95, 6, .68, 1.6, (1, 1, .16)); vat, toi, ha = n.attr("vat_"), n.attr("toi_"), n.attr("ha_"); x = n.math("MAXIMUM", VL._xuoc(n, 2.4), VL._xuoc(n, 5.))
    m = n.mix(S("#73767A"), S("#A0A4A7"), n.ramp(n.mix(n.mix(hada, mo, .45), w2, .30), (.34, 0), (.66, 1))); m = n.mix(m, S("#BFC3C3"), H_(n, ha, n.ramp(n.mix(mo, hada, .5), (.3, .30), (.7, .80)))); m = n.mix(m, n.mix(S("#B4B8BA"), S("#D2D4D2"), n.ramp(n.mix(mo, w2, .5), (.3, 0), (.65, 1))), vat); m = n.mix(m, S("#F2F2EE"), H_(n, c, .75)); m = n.mix(m, S("#4F5050"), H_(n, x, .40))
    f = C_(n, n.mix(n.noise(26, 7, .72, .8, (1, 1, .5)), n.noise(160, 5, .7), .30), H_(n, toi, .30)); ban_ = n.ramp(f, (.57, 0), (.74, 1)); m = n.mix(m, n.mix(S("#5A4636"), S("#2B211B"), n.ramp(f, (.66, 0), (.84, 1))), H_(n, ban_, .78)); m = n.mix(m, S("#1E1915"), H_(n, q, .7))
    r = n.mix(n.ramp(n.mix(w2, mo, .5), (.3, .27), (.7, .40)), n.ramp(n.mix(w2, mo, .5), (.3, .20), (.7, .30)), vat); r = n.mix(r, .66, n.math("MAXIMUM", ban_, H_(n, x, .4))); return n.xong(m, r, n.mix(.95, .35, H_(n, ban_, .8)), n.math("SUBTRACT", C_(n, H_(n, w, .22), H_(n, w2, .30)), C_(n, H_(n, x, .35), H_(n, ban_, .5))), .10, .0008)


# ================================================================== ban cao
def day_du(P, buoc=.0003, tron=3):
    """Chia day duong sinh (z, r), bo tron goc."""
    P = np.asarray(P, float); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.linspace(0, L[-1], int(L[-1] / buoc) + 2); Q = np.stack([np.interp(s, L, P[:, i]) for i in (0, 1)], 1)
    for _ in range(tron): Q[1:-1] = Q[:-2] * .25 + Q[1:-1] * .5 + Q[2:] * .25
    return Q


def tru(ten, Zr, h, mat, n=160, **attr):
    """Vat tron xoay ban cao: h(z, t) do cao them theo phap tuyen ngang; attr: ten -> ham (z, t) -> 0..1."""
    t = np.arange(n) / n * 2 * PI; Zr = np.asarray(Zr, float); X = xoay_tron(Zr, t); z = Zr[:, :1].repeat(n, 1); tt = t[None].repeat(len(z), 0); r = np.hypot(X[..., 0], X[..., 1]); k = (r + h(z, tt)) / np.maximum(r, 1e-6); X[..., :2] *= k[..., None]; o = vo(ten, X, None); mon(o); [paint(o, a + "_", np.clip(f(z, tt), 0, 1).ravel()) for a, f in attr.items()]; o.data.materials.append(mat); return o


def cuon(z, t, z0, p): return ((z - z0) / p + t / (2 * PI))
def ban_cao():
    """Tra ve (than giao, khan): hai nhom vat chi tiet cao."""
    nh = lambda z, t, f, o=4, s=0, kz=1.: fbm(np.stack([np.cos(t) * .016, np.sin(t) * .016, z * kz], -1).reshape(-1, 3), f, o, seed=s).reshape(z.shape); A = []; son, may, chi, gai, sat, thep = m_son(), m_soi("May", ("#2A1D12", "#5C4630", "#8C7150")), m_soi("ChiDo", ("#200A0B", "#4C1716", "#74332B")), m_soi("Gai", ("#2B2115", "#5F4E34", "#91805C")), m_sat(), m_thep()
    # can: go chuot tay nen hoi gon song, vai vet dam; son mon o hai cho tay nam, o sat chan sat va quanh cac nut quan
    R = np.random.default_rng(5); ve = [(R.uniform(.2, 1.72), R.uniform(0, 2 * PI), R.uniform(.004, .016), R.uniform(.0015, .003), R.uniform(.0002, .0005)) for _ in range(44)]; Z = np.arange(Z_CHAN - .004, Z_TREN + .004, .0008)
    def h(z, t):
        k = .00022 * nh(z, t, 55, 3, 2, .12)
        for a, b, l, w, d in ve: i = np.abs(z[:, 0] - a) < l * 2; k[i] -= d * np.exp(-((z[i] - a) / l) ** 2 - (((t[i] - b + PI) % (2 * PI) - PI) * R0 / w) ** 2)
        return k
    def tray(z, t):
        v = .16 + .10 * nh(z, t, 9, 3, 7, .4)
        for a, b, m in MON_TAY: v = np.maximum(v, m * ss(a - .07, a + .05, z) * ss(b + .07, b - .05, z) * (.80 + .5 * nh(z, t, 14, 3, 8, .3)))
        v = np.maximum(v, .9 * np.exp(-np.maximum(z - Z_CHAN, 0) / .018)); v = np.maximum(v, .6 * np.exp(-np.maximum(Z_TREN - z, 0) / .012))
        for a, w, _ in DAY_QUAN: v = v + .30 * np.exp(-np.maximum(np.maximum(a - z, z - a - w), 0) / .004)
        return v
    bong = lambda z, t: np.max([ss(a - .05, a + .05, z) * ss(b + .05, b - .05, z) for a, b, _ in MON_TAY], 0); A.append(tru("h_can", np.stack([Z, Z * 0 + R0], 1), h, son, 128, tray=tray, bong=bong))
    for i, (a, w, loai) in enumerate(DAY_QUAN):          # soi may che det / chi se: xoan oc, hai dau thut xuong duoi mat can
        p = .0026 if loai == "may" else .0013; w = round(w / p) * p; Z = np.arange(a - .0012, a + w + .0012, p / 11)
        def h(z, t, a=a, w=w, p=p, loai=loai, i=i): f = cuon(z, t, a, p) % 1; g = np.abs(2 * f - 1); hh = .00030 + .00042 * ((1 - g ** 4) if loai == "may" else np.sqrt(np.maximum(1 - g * g, 0))) + .00004 * nh(z, t, 260, 2, i); return np.where((z > a) & (z < a + w), hh, -.0008)
        A.append(tru("h_q%d" % i, np.stack([Z, Z * 0 + R0], 1), h, may if loai == "may" else chi, 160, sac=lambda z, t, a=a, p=p: np.modf(np.abs(np.sin(np.floor(cuon(z, t, a, p)) * 78.2) * 437.5))[0] * .8))
    # chan sat: ren bat canh, bua dap, mui mon; vong khoa co vien
    bua_ = lambda z, t, s: -np.abs(nh(z, t, 70, 3, s)) * .00060; Q = day_du(CHAN[:-1] + [(Z_CHAN, .0146)]); A.append(tru("h_chan", Q, lambda z, t: (bua_(z, t, 11) + .00012 * nh(z, t, 300, 3, 12)) * ss(.0, .004, z) * ss(.1025, .098, z), sat, 192, gi=lambda z, t: .25 + .75 * ss(.07, .0, z) + .5 * ss(.108, .1125, z)))
    Q = day_du([(1.7516, .0146)] + VONG[1:] + [(1.7612, .0150)]); A.append(tru("h_vong", Q, lambda z, t: .00010 * nh(z, t, 200, 3, 13), sat, 192, vang=lambda z, t: .85 + 0 * z))
    # thung gai quan: day tron hai soi xoan
    p = .0031; Z = np.arange(1.7600, 1.8626, p / 14)
    def h(z, t): g = cuon(z, t, 1.7606, p); f = 2 * (g % 1) - 1; d = (np.floor(g) + t / (2 * PI)) * 2 * PI * .0168; return -.0011 + .00155 * np.sqrt(np.maximum(1 - f * f, 0)) + .00016 * np.sin(2 * PI * (d / .0021 + f * .55)) * np.sqrt(np.maximum(1 - f * f, 0)) + .00012 * nh(z, t, 40, 2, 14)
    A.append(tru("h_thung", np.stack([Z, Z * 0 + .0168], 1), h, gai, 256, sac=lambda z, t: np.modf(np.abs(np.sin(np.floor(cuon(z, t, 1.7606, p)) * 91.7) * 311.3))[0] * .7))
    # khau: vanh day, than thon, chot dong hai ben (phia mat luoi), vien vang; ranh khac doc hai ben chot
    def h(z, t):
        k = .00010 * nh(z, t, 160, 3, 15) - .00016 * np.abs(nh(z, t, 60, 3, 16)); s = ss(1.876, 1.879, z) * ss(1.944, 1.941, z)
        for g in (PI / 2, -PI / 2): d = np.hypot(((t - g + PI) % (2 * PI) - PI) * .0160, z - 1.9100); k = k + .0011 * np.sqrt(np.maximum(1 - (d / .0036) ** 2, 0)) - .00035 * np.exp(-((d - .0042) / .0005) ** 2)
        return k - s * .00045 * np.exp(-(((t * 4 / PI) % 1 - .5) / .055) ** 2) * (np.abs((t % PI) - PI / 2) > .35)
    vang = lambda z, t: ss(1.8715, 1.8705, z) * .95 + ss(1.9468, 1.9475, z) * ss(1.9588, 1.9580, z) + np.max([ss(.0040, .0036, np.hypot(((t - g + PI) % (2 * PI) - PI) * .0160, z - 1.91)) for g in (PI / 2, -PI / 2)], 0)
    A.append(tru("h_khau", day_du([(1.8612, .0150)] + KHAU), h, sat, 192, vang=vang, gi=lambda z, t: .35 + .3 * ss(1.96, 1.972, z)))
    # luoi: hai mat, song giua, vat mai; canh me nho
    z = np.r_[np.linspace(LUOI_Z, 2.25, 640)[:-1], np.linspace(2.25, DAI, 260)]; a = np.r_[np.linspace(-1, -.72, 26)[:-1], np.linspace(-.72, -.06, 26)[:-1], np.linspace(-.06, .06, 9)[:-1], np.linspace(.06, .72, 26)[:-1], np.linspace(.72, 1, 26)]; Zz = z[:, None].repeat(len(a), 1); x, y = luoi_xy(Zz, a[None].repeat(len(z), 0)); R = np.random.default_rng(9)
    for s in (-1, 1):
        kh = np.zeros_like(z)
        for _ in range(15): z0 = R.uniform(2.04, 2.28); kh = np.maximum(kh, R.uniform(.00012, .00055) * np.clip(1 - np.abs(z - z0) / R.uniform(.0006, .0016), 0, 1))
        g = (muot(z, *W_) - kh)[:, None]; x = np.where(s > 0, np.minimum(x, g), np.maximum(x, -g))
    X = np.concatenate([np.stack([x, y, Zz], 2), np.stack([x, -y, Zz], 2)[:, ::-1][:, 1:-1]], 1); o = vo("h_luoi", X); P = verts(o); w = muot(P[:, 2], *W_); d = w - np.abs(P[:, 0]); e = np.minimum(VAT, w * .34); mon(o, them=.5 * ss(1.990, 1.975, P[:, 2])); N = normals(o); deform(o, lambda P, N: P + N * (.00010 * fbm(P * (1, 1, .35), 55, 3, seed=21) * ss(0, .004, DAI - P[:, 2]))[:, None])
    paint(o, "vat_", ss(1.04, .96, d / e) * ss(2.008, 2.026, P[:, 2])); hb = e + .0022 + .0035 * fbm(np.stack([P[:, 2], np.sign(P[:, 1]) * .1 + np.sign(P[:, 0]) * .2, 0 * d], 1), 95, 4, seed=31); paint(o, "ha_", ss(hb + .0014, hb - .0010, d) * ss(2.02, 2.05, P[:, 2])); paint(o, "toi_", .9 * ss(2.035, 1.985, P[:, 2]) + .35 * ss(2.16, 2.03, P[:, 2]) * (1 - ss(.0, .5, d / np.maximum(w, 1e-6)) * .3)); o.data.materials.append(thep); A.append(o)
    # khan rach
    vai = VL._vai("VaiRach", "#170A09", "#48201C", "#74493D", 0, .00046, .9, .45, 0., None, .42, nhat=.40); B = []
    B.append(kin2("k_vong", vong_khan(320, 96, .00055)[0])); B.append(kin2("k_nut", nut_khan(120, 70, .07))); B += [kin2("k_duoi%d" % i, duoi_khan(D, 160, 60, .00022)) for i, D in enumerate(KHAN["duoi"])]
    for o in B:
        P = verts(o); ve_uv(o, np.arctan2(P[:, 1], P[:, 0]) * .0200, P[:, 2], lap=2 * PI * .02); mon(o); o.data.materials.append(vai)
    return A, B


# ================================================================== ban thap: manh luoi + UV theo met, xep vao o vuong
def kin2(ten, *manh, goc=None):
    """Han cac manh luoi (m, n, 3) thanh mot vat kin: dinh trung thi gop (hai chieu khep vong, cuc thu ve mot diem), mat quay ra ngoai. manh co the la (X, U) de kem UV."""
    v, f, uv, k = [], [], [], 0
    for M in manh:
        X, U = M if isinstance(M, tuple) else (M, None); m, n = X.shape[:2]; q, _, _ = VL._o(m, n); v.append(X.reshape(-1, 3)); f.append(q + k); k += m * n
        if U is not None: uv.append(U.reshape(-1, 2)[q])
    o = luoi(ten, np.concatenate(v), np.concatenate(f), uv=np.concatenate(uv).reshape(-1, 2) if uv else None); b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=2e-6); bmesh.ops.dissolve_degenerate(b, edges=b.edges, dist=1e-7); b.faces.ensure_lookup_table()
    if b.calc_volume(signed=True) < 0: bmesh.ops.reverse_faces(b, faces=b.faces)
    b.to_mesh(o.data); b.free(); o.data.update()
    if goc: o.data.set_sharp_from_angle(angle=math.radians(goc))
    return o


def xep(D, le=6):
    """Xep cac hinh chu nhat UV (danh sach (U, he so net)) vao o vuong 1 x 1, ti le lon nhat; le = khoang ho (diem anh). Tra ve danh sach U moi va so diem anh moi met."""
    K = []; W = [(U.reshape(-1, 2).min(0), np.ptp(U.reshape(-1, 2), axis=0), k) for U, k in D]
    def thu(s):
        R, y = [], 0; cho = [None] * len(W); e = le / CO
        for i in sorted(range(len(W)), key=lambda i: -W[i][1][1] * W[i][2]):
            w, h = W[i][1] * W[i][2] * s + 2 * e
            for r in R:          # r = [y, cao, danh sach (x, y da dung, rong)]
                for c in r[2]:
                    if c[2] >= w and r[1] - c[1] >= h - 1e-9: cho[i] = (c[0], r[0] + c[1]); d = c[2] - w; y1 = c[1]; c[1] += h; c[2] = w; r[2].append([c[0] + w, y1, d]); break
                if cho[i]: break
            if not cho[i]:
                if y + h > 1 or w > 1: return None
                cho[i] = (0, y); R.append([y, h, [[0, h, w], [w, 0, 1 - w]]]); y += h
        return cho
    a, b = .2, 6.
    for _ in range(30): c = (a + b) / 2; a, b = (c, b) if thu(c) else (a, c)
    cho = thu(a); e = le / CO; return [(U - w[0]) * w[2] * a + np.array(q) + e for (U, _), w, q in zip(D, W, cho)], a * CO


def ban_thap():
    N = 40; t = np.linspace(0, 2 * PI, N + 1); D, ten = [], []
    def vong(Zr, k, lat=0.):          # manh tron xoay: u = do dai duong sinh, v = cung tron tinh tu giua
        Zr = np.asarray(Zr, float); X = xoay_tron(Zr, t + lat); X[:, -1] = X[:, 0]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Zr, axis=0), axis=1))]; D.append([X, np.stack([L[:, None].repeat(N + 1, 1), (t - PI) * np.maximum(Zr[:, 1:], .0015)], 2), k])
    vong(CHAN, 1.25); zc = np.linspace(Z_CHAN, Z_TREN, 4)
    for a, b in zip(zc[:-1], zc[1:]): vong([(z, R0) for z in sorted({a, b, *np.linspace(a, b, 3), *[q for q in (Z_CHAN + .0015, Z_CHAN + .006, Z_TREN - .006, Z_TREN - .0015) if a < q < b]})], 1.)          # vong do o hai dau de mat can khong loang sang
    vong(VONG + THUNG, 1.15); vong([THUNG[-1]] + KHAU, 1.35); than = len(D)
    z = np.r_[LUOI_Z, 1.985, 2.000, 2.005, 2.009, 2.013, 2.018, 2.024, 2.032, 2.044, np.linspace(2.06, 2.235, 9), 2.250, 2.262, 2.272, 2.280, 2.287, 2.2925, 2.297, DAI]; w = muot(z, *W_); e = np.minimum(VAT, w * .34) / np.maximum(w, 1e-9); a = np.stack([-1 + 0 * e, -1 + e, -.5 + 0 * e, 0 * e, .5 + 0 * e, 1 - e, 1 + 0 * e], 1); a[-1] = a[-2]; x, y = luoi_xy(z[:, None].repeat(7, 1), a); Zz = z[:, None].repeat(7, 1); y[:, [0, -1]] = 0; x[-1] = y[-1] = 0
    sl = np.sqrt(1 + .25 ** 2); U = np.stack([Zz, x * sl], 2); x[:, 0], x[:, -1] = .00035 * ss(0, .004, w) - w, w - .00035 * ss(0, .004, w);          # mep thap nam trong mep cao mot chut de cho me khong nuong truot
    U = np.concatenate([U[:1] - (.003, 0), U]); dau = lambda X: np.concatenate([X[:1] * 0 + (0, 0, LUOI_Z), X])          # dau: bit goc luoi (an trong khau)
    D.append([dau(np.stack([x, y, Zz], 2)), U, 1.5]); D.append([dau(np.stack([x, -y, Zz], 2))[:, ::-1], U[:, ::-1], 1.5]); lu = len(D)
    Xv, a_, _ = vong_khan(28, 10); D.append([Xv.transpose(1, 0, 2), np.stack(np.meshgrid(t[0] + np.linspace(0, 2 * PI, 29) * .0195, np.linspace(0, .056, 11), indexing="ij"), 2), 1.1]); D.append([nut_khan(16, 10), np.stack(np.broadcast_arrays(np.linspace(0, .050, 17), np.linspace(0, .026, 11)[:, None]), 2), 1.2])
    for d in KHAN["duoi"]: X = duoi_khan(d, 12, 8); n = X.shape[1]; s = np.linspace(0, 1, 13)[:, None]; D.append([X, np.stack([s.repeat(n, 1) * d["dai"], np.linspace(0, 2 * d["rong"] * 1.02, n)[None].repeat(13, 0)], 2), 1.1])
    Q, px = xep([(u, k) for _, u, k in D]); M = [(x[0], q) for x, q in zip(D, Q)]; print("UV: %.0f diem anh / m (can), luoi %.0f" % (px, px * 1.5))
    return [kin2("t_than", *M[:than]), kin2("t_luoi", *M[than:lu], goc=70)], [kin2("t_k%d" % i, m, goc=80) for i, m in enumerate(M[lu:])]


def kiem_luoi(o):
    b = bmesh.new(); b.from_mesh(o.data); r = sum(not e.is_manifold for e in b.edges), sum(len(v.link_edges) == 0 for v in b.verts), b.calc_volume(signed=True); b.free(); return r


# ================================================================== dung, luu, xuat
def nen_xem(w=1.):
    """Den trung tinh va nen xam de xem."""
    s = bpy.context.scene; BD._light(); s.world.node_tree.nodes["Background"].inputs[0].default_value = (.30, .30, .31, 1); s.world.node_tree.nodes["Background"].inputs[1].default_value = w; s.render.engine = "BLENDER_EEVEE"; s.eevee.taa_render_samples = 48; s.view_settings.view_transform = "AgX"; s.view_settings.look = "AgX - Medium High Contrast"; s.view_settings.exposure = .35


def may_anh(c, d, w, px, py):
    s = bpy.context.scene; cam = s.objects.get("may_anh") or bpy.data.objects.new("may_anh", bpy.data.cameras.new("may_anh"))
    if cam.name not in s.collection.objects: s.collection.objects.link(cam)
    d = Vector(d).normalized(); cam.data.type = "ORTHO"; cam.data.ortho_scale = w; cam.location = Vector(c) + d * 5; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); s.camera = cam; s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = px, py, 100; return cam


def chup(tien):
    """Anh thu (giao dung thang, truc rieng)."""
    nen_xem(); s = bpy.context.scene; s.render.image_settings.file_format = "PNG"; I = []
    for t, z, w, d, px, py in (("ca", 1.15, 2.4, (.5, -1, .0), 500, 2000), ("luoi", 2.125, .37, (.42, -1, .12), 560, 1400), ("khau", 1.865, .27, (.75, -.8, .25), 760, 1300), ("khau2", 1.865, .27, (-.3, -1, .1), 760, 1300), ("giua", 1.06, .62, (.5, -1, .1), 420, 1600), ("chan", .085, .20, (.5, -1, .25), 760, 1100), ("quan", .71, .12, (.5, -1, .2), 700, 700)):
        may_anh((0, 0, z), d, w, px, py); s.render.filepath = os.path.join(ANH, "_%s_%s.png" % (tien, t)); bpy.ops.render.render(write_still=True); I.append(s.render.filepath)
    print("ANH", *I, sep="\n  ")


def dung():
    reset(); cao, khan = ban_cao()
    if "--cao" in AR: [o.data.materials[0] for o in cao + khan]; chup("cao"); return
    a, b = ban_thap(); print("BAN THAP", {o.name: (tris(o), *kiem_luoi(o)[:2], round(kiem_luoi(o)[2] * 1e6, 1)) for o in a + b}, "(tam giac, canh ho, dinh le, cm3)"); o = nuong_tach("giao", [(a, cao), (b, khan)], CO, .0045, uv=None, ao=24); [bpy.data.objects.remove(q) for q in cao + khan]; o.name = o.data.name = "SM_GIAO"
    for c in list(o.data.color_attributes): o.data.color_attributes.remove(c)
    P = verts(o); print("XONG: %d tam giac, dai %.4f m, canh ho %d" % (tris(o), np.ptp(P[:, 2]), kiem_luoi(o)[0])); print("  ban kinh .15 - 1.75 m: %.2f .. %.2f mm" % tuple(np.hypot(P[:, 0], P[:, 1])[(P[:, 2] > .15) & (P[:, 2] < 1.75)][[0, -1]] * 1000))
    q = copy(o, "SM_GIAO_tay"); q.data.transform(Matrix(dat_tay().tolist())); rigid(q, "sword_r"); o.name = "x_"; q.name = q.data.name = "SM_GIAO"; bpy.data.libraries.write(os.path.join(PARTS, "giao.blend"), {q}, path_remap="RELATIVE_ALL", fake_user=True, compress=True); bpy.data.objects.remove(q); o.name = o.data.name = "SM_GIAO"
    if "--anh" in AR: chup("thap")
    nen_xem(); may_anh((0, 0, 1.15), (.5, -1, .1), 2.45, 700, 1600); p = os.path.join(HERE, "giao.blend"); [bpy.data.materials.remove(m) for m in list(bpy.data.materials) if not m.users]; bpy.ops.wm.save_as_mainfile(filepath=p, compress=True); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile(compress=True); print("LUU", p, os.path.getsize(p) // 1024, "KB")


def nap(thu_muc, part):
    """Lay cac vat trong <thu muc>/parts/<part>.blend (the goc)."""
    with bpy.data.libraries.load(os.path.join(thu_muc, "parts", part + ".blend")) as (a, b): b.objects = a.objects
    for o in b.objects: bpy.context.scene.collection.objects.link(o)
    return [o for o in b.objects if o.type == "MESH"]


def xuat():
    """Nhu xuat_bo() / cho_deo() trong samurai/lap_do.py: dinh tinh theo truc xuong sword_r (cm); cho_deo.json: cho va ba truc (Unreal) cua giao theo xuong mang no, doc nhu khoa "kiem" = vu khi chinh."""
    reset(); o = nap(HERE, "giao")[0]; rig = khung_xuong(); s = bpy.context.scene; s.unit_settings.scale_length = .01; B = lambda b: np.array(rig.data.bones[b].matrix_local); q = bpy.data.objects.new("giao", o.data.copy()); s.collection.objects.link(q); q.data.transform(Matrix.Scale(100, 4) @ rig.data.bones["sword_r"].matrix_local.inverted()); p = os.path.join(FBX, "giao.fbx")
    for x in s.objects: x.select_set(x == q)
    bpy.context.view_layer.objects.active = q; bpy.ops.export_scene.fbx(filepath=p, use_selection=True, object_types={"MESH"}, mesh_smooth_type="FACE", use_tspace=False, add_leaf_bones=False, bake_anim=False, path_mode="STRIP"); print("FBX", os.path.getsize(p) // 1024, "KB,", tris(q), "tam giac,", [m.name for m in q.data.materials]); P = verts(q); print("  theo sword_r (cm): %s .. %s" % (P.min(0).round(2), P.max(0).round(2)))
    json.dump({"giao": dict(anh="giao", loai="kin")}, open(os.path.join(FBX, "vat_lieu.json"), "w"), indent=1); F = np.diag([1., -1, 1, 1]); M = dat_lung() @ np.linalg.inv(dat_tay()); T = F @ np.linalg.inv(B(DEO["xuong"])) @ M @ B("sword_r") @ F; J = {"kiem": dict(xuong=DEO["xuong"], cho=[round(float(x) * 100, 3) for x in T[:3, 3]], truc=[[round(float(x), 6) for x in T[:3, i]] for i in range(3)])}; json.dump(J, open(os.path.join(FBX, "cho_deo.json"), "w"), indent=1); print("CHO DEO", J)


if __name__ == "__main__":
    if "--xuat" in AR: xuat()
    elif "--deo" in AR: from do_deo import do; do()
    else: dung()
