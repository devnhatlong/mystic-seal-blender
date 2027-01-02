"""Giap nguc (do-maru) cua samurai: tam nguc boc da xanh cham vien vang, duoi la bay la sat son den xau day xanh om ca than, tam lung cao hon mot la, khep ben suon PHAI bang ba day do; quai vai dem vai (watagami) co chot go va day do buoc xuong tam nguc;
ao trong do co cheo lo o co, vai va nach; no trang treo truoc bung; dai obi do quan hai vong co nep that, nut va no lech phai, hai duoi; sau lung no lua do (agemaki) hai tua.
CACH LAM: mat giap = bao loi cua than nguoi + khoang ho (vo cung khong om eo), cac la dung lamen.tam_la. Trong so cua giap chi phu thuoc CAO DO va gan nhu khong doi trong mot la -> la giap khong bi xo; ao trong lay trong so cua than nguoi, phan chui duoi giap doi dan sang trong so cua giap.
Chay:  python chay.py bo_phan/giap.py                 nuong 2048 va luu parts/giap.blend (~15 phut, chay nen)
       python chay.py bo_phan/giap.py thap [the:goc,...]      ban thap to mau phang o cac tu the + do dam xuyen (nhanh)
       python chay.py bo_phan/giap.py cao [nhom,...]           ban cao, khong nuong       nuong=512 nhanh: nuong thu, khong luu
       python chay.py bo_phan/giap.py xem [the:goc,...]       chup lai parts/giap.blend da luu (them: nguoi, bo=khan,tay,..., can=nguc,quai,suon,obi,age,lung,co,nach,la,canh)
CAN CO TRUOC: parts/khan.blend va parts/tay.blend (neu co): co ao, than ao, quai vai do theo mat trong cua khan; mep vai cua ao ha xuong duoi mep tay ao. Khan hoac tay ao doi dang thi nuong lai bo phan nay."""
import sys; sys.argv += [] if "--" in sys.argv else ["--"]
from bo_phan.lamen import *
import bo_phan.lamen as LA, vat_lieu as VL, om_nguoi as ON
from bo_phan.lamen import _ong_det, _vl, _tua, _doc, _phap_deu
from bo_phan.do_cu import *; from bo_phan.do_cu import _vien_cu
AR = sys.argv[sys.argv.index("--") + 1:]; arg = lambda k, d=None: next((a.split("=", 1)[1] for a in AR if a.startswith(k + "=")), d); bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)
PI = np.pi; SG = SAM["giap"]; _T, _W, _TEN = ON._T, ON._W, ON._TEN; _ct, _nh, _cg, _mem = VL._ct, VL._nh, VL._cg, VL._mem
gs = lambda x, w: np.exp(-(np.asarray(x, float) / w) ** 2)
huong = lambda a: np.stack([np.sin(a), -np.cos(a), 0 * np.asarray(a, float)], -1)          # goc a: 0 truoc nguc (-Y), + ve ben TRAI nhan vat (+X), pi giua lung


# ================================================================== 1. mat giap: bao loi cua than, khong om eo
ZG = np.arange(.98, 1.4801, .01); NA = 180; AG = np.arange(NA) / NA * 2 * PI


def _do_than():
    """Ban kinh mat giap (khoang ho 0) theo cao do va goc: (R (z, a), tam y (z))."""
    L = [vong_than(z, 0, 180) for z in ZG]; C = np.array([(p[:, 1].min() + p[:, 1].max()) / 2 for p in L]); C = _mem(C, 12); R = np.empty((len(ZG), NA)); D = huong(AG)[:, :2]; G = D @ D.T
    for i, p in enumerate(L): h = ((p[:, :2] - (0, C[i])) @ D.T).max(0); R[i] = np.where(G > .02, h[:, None] / np.maximum(G, .02), 9).min(0)          # bao loi cua lat cat
    R = np.stack([_mem(r, 6, True) for r in R]); E = R.copy(); k = (ZG > 1.045) & (ZG < 1.345); j = np.nonzero(k)[0]; z = ZG[j]
    for i in j:          # bao loi theo chieu cao: vo cung di thang qua eo
        a, b = j[j <= i], j[j >= i]; t = ((ZG[i] - ZG[a])[:, None] / np.maximum(ZG[b][None] - ZG[a][:, None], 1e-9))[..., None]; E[i] = np.maximum(E[i], (R[a][:, None] * (1 - t) + R[b][None] * t).max((0, 1)))
    R = R + .90 * (E - R); R = np.maximum(_mem(R, 5), R - .002); return R, C


RG, CG = _do_than()


def S(a, z, d=0.):
    """Diem tren mat giap tai goc a, cao z, cach than d."""
    a, z, d = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float), np.asarray(d, float)); u = np.clip((z - ZG[0]) / (ZG[1] - ZG[0]), 0, len(ZG) - 1.001); i = u.astype(int); u = u - i; v = (a % (2 * PI)) / (2 * PI) * NA; j = np.floor(v).astype(int); v = v - j; j0, j1 = j % NA, (j + 1) % NA
    r = (RG[i, j0] * (1 - v) + RG[i, j1] * v) * (1 - u) + (RG[i + 1, j0] * (1 - v) + RG[i + 1, j1] * v) * u + d; P = huong(a) * r[..., None]; P[..., 1] += CG[i] * (1 - u) + CG[i + 1] * u; P[..., 2] = z; return P


def tai(x, z, d=0., sau=False, phap=False):
    """Diem mat giap co hoanh do x, cao z, phia truoc hoac sau lung (+ phap tuyen)."""
    x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float)); g = np.linspace(-1.55, 1.55, 90) * (-1 if sau else 1) + (PI if sau else 0); a = np.empty(x.shape)
    for q in np.ndindex(x.shape): X = S(g, z[q], d)[:, 0]; a[q] = np.interp(x[q], X, g)
    P = S(a, z, d)
    if not phap: return P
    e = .01; N = nm(np.cross(S(a + e, z, d) - S(a - e, z, d), S(a, z + .004, d) - S(a, z - .004, d))); N = N * np.sign((N * huong(a)).sum(-1))[..., None]; return P, N


D0 = .0160          # mat lung cua cac la; la + day noi them ~6 mm
AP, AT = np.radians(-76.), np.radians(97.)          # mep khep ben phai, mep noi ben trai (goc)
Z1F, LAF = 1.364, 7          # mep tren la dau cua nua truoc; lung co them mot la o tren, cac bac hai nua thang hang
EL = (Z1F - SG["duoi"]) / LAF; Z1B = Z1F + EL
ho = lambda a, z: D0 + .0102 * ss(1.342, 1.386, z) * ss(1.3, .8, np.abs((np.asarray(a) + PI) % (2 * PI) - PI))          # tam nguc hoi ho ra phia tren


def _nua(a0, a1, ztr, n=41, m=27, them=None):
    """Mat cua mot nua giap: cot chay deu theo do dai tu goc a0 toi a1."""
    g = np.linspace(a0, a1, 240); X = []
    for z in np.linspace(ztr, SG["duoi"], m): P = S(g, z, ho(g, z) + (them(g) if them else 0)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; X.append(np.stack([np.interp(np.linspace(0, L[-1], n), L, P[:, c]) for c in range(3)], 1))
    X = np.array(X); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=-1).mean(1))]; W = np.linalg.norm(np.diff(X, axis=1), axis=-1).sum(1).mean()
    z = np.linspace(ztr, SG["duoi"], m); cao = lambda q: np.interp(ztr - np.asarray(q, float), ztr - z, L); g0 = 0. if a0 < 0 else PI; s0 = float(np.mean([np.linalg.norm(np.diff(S(np.linspace(a0, g0, 80), q, D0), axis=0), axis=1).sum() / np.linalg.norm(np.diff(S(np.linspace(a0, a1, 160), q, D0), axis=0), axis=1).sum() for q in (1.1, 1.25, 1.4)]))
    return X, W, cao, s0          # cao(z) = met tu mep tren; s0 = vi tri giua nguc / lung theo s


def _khoet(s0, W, cao, chop, wt, wd, zn, trung, mu=.80):
    """Duong khoet nach: nua be rong tam tren wt (mep tren) -> wd (chan tam tren) roi luon xuong nach zn o mep hai ben. trung: mep tren vong xuong o giua."""
    yn = float(cao(zn))
    def f(s):
        x = (np.asarray(s, float) - s0) * W; B = np.where(x > 0, (1 - s0) * W, s0 * W); x = np.abs(x); t = np.clip((x - wd) / (B - wd), 0, 1); return np.where(x < wt, trung * (1 - (x / wt) ** 2), np.where(x < wd, chop * np.clip((x - wt) / (wd - wt), 0, 1), chop + (yn - chop) * np.sin(t * PI / 2) ** mu))
    return f


# ================================================================== 2. trong so
def _ts_than():
    """Trong so cot song theo cao do: trung binh quanh than."""
    Z = np.arange(.96, 1.50, .01); ten = [t for t in _TEN if t.startswith(("pelvis", "spine"))]; j = [_TEN.index(t) for t in ten]; W = []
    for z in Z: k = (np.abs(P_[:, 2] - z) < .014) & (np.abs(P_[:, 0]) < .14) & (ON._nh[:] == 0); w = _W[k][:, j].sum(0); W.append(w / w.sum())
    W = _mem(np.array(W), 40); W = W / W.sum(1, keepdims=True); return Z, ten, W * .82 + W[int(np.argmin(np.abs(Z - 1.22)))] * .18          # khop lung trai deu doc giap, tron nhe ve giua: vo cung, cac la truot deu


ZW, TW, WW = _ts_than()
w_z = lambda z: np.stack([np.interp(z, ZW, WW[:, i]) for i in range(len(TW))], -1)
ZLA = [Z1F - EL * (k + .5) for k in range(-1, LAF)]          # cao do giua tung la (la dau tien chi co o lung)


def cao_cung(z, cung=.40):
    """Cao do lay trong so: ca la di thanh mot khoi, chi doi o khe giua hai la. Tam nguc / tam lung (tren la dau) cung han."""
    z = np.asarray(z, float); k = np.clip(np.floor((Z1F - z) / EL), -1, LAF - 1); q = Z1F - EL * (k + .5); q = np.where(z > Z1B - .002, 1.440, q); return z * (1 - cung) + q * cung


def cung(o, them=None):
    """Gan trong so giap cho vat o; them(P) -> (ten xuong, W them, ti le) de tron."""
    P = verts(o); W = w_z(cao_cung(P[:, 2])); k = .9 * ss(1.098, 1.052, P[:, 2])[:, None]; W = W * (1 - .55 * k); W[:, TW.index("pelvis")] += .55 * k[:, 0]; ghi_trong_so(o, list(TW), W); return o          # la cuoi di cung dai obi


def cung_tai(o, z): W = np.tile(w_z(cao_cung(np.array([z]))), (len(o.data.vertices), 1)); ghi_trong_so(o, list(TW), W); return o


def w_nguoi(P, loc=("spine", "clavicle", "upperarm", "neck", "pelvis")):
    """Trong so cua than nguoi tai diem gan P nhat, theo thu tu _TEN."""
    W = np.empty((len(P), len(_TEN)))
    for i, p in enumerate(P):
        q, _, f, _ = BVH.find_nearest(Vector(p)); a, b, c = P_[_T[f]]; M = np.stack([a - c, b - c], 1); s, t = np.linalg.lstsq(M, np.array(q) - c, rcond=None)[0]; W[i] = np.clip([s, t, 1 - s - t], 0, 1) @ _W[_T[f]]
    W = W * np.array([n.startswith(tuple(loc)) for n in _TEN]); return W / np.maximum(W.sum(1, keepdims=True), 1e-9)


def mem_w(o, W, lan):
    E = np.array([e.vertices[:] for e in o.data.edges])
    for _ in range(lan): A = np.zeros_like(W); n = np.zeros(len(W)); [(np.add.at(A, E[:, a], W[E[:, b]]), np.add.at(n, E[:, a], 1)) for a, b in ((0, 1), (1, 0))]; W = .5 * W + .5 * A / np.maximum(n, 1)[:, None]
    return W


def w_day(P): """w_z doi sang thu tu _TEN"""; W = np.zeros((len(P), len(_TEN))); W[:, [_TEN.index(t) for t in TW]] = w_z(cao_cung(P[:, 2])); return W


def w_quai(P):
    """Trong so quai vai: theo than va xuong don, hai dau theo tam nguc / tam lung."""
    W = w_nguoi(P, ("spine", "clavicle", "neck")); g = np.maximum(ss(.045, .085, P[:, 1]) * ss(1.475, 1.440, P[:, 2]), .75 * ss(-.030, -.060, P[:, 1]))[:, None]; return W * (1 - g) + w_day(np.c_[P[:, :2], np.full(len(P), 1.43)]) * g


# ================================================================== 3. vat lieu rieng
def da_xanh(ten="DaXanh"):
    """Da nhuom cham boc tam nguc: van da nho, hoa in mau nhat da mon ('hoa_'), song canh bac; vien vang cuon ('vang_')."""
    n = Nut(ten); c, q = _ct(n); g = lambda h: srgb(h); lon, vua, nho = n.noise(10, 5, .6, .5), n.noise(42, 6, .66, .4), n.noise(210, 5, .7); v = n.voro(420, "DISTANCE_TO_EDGE"); van = n.ramp(v, (0, 0), (.11, 1)); nut = _nh(n, n.ramp(n.voro(60, "DISTANCE_TO_EDGE"), (0, 1), (.028, 0)), n.ramp(n.noise(15, 4, .6), (.48, 0), (.64, 1)))
    m = n.mix(g("#0B0F17"), g("#151D2B"), n.ramp(n.mix(n.mix(lon, vua, .5), nho, .25), (.32, 0), (.64, 1))); h = _nh(n, n.attr("hoa_"), n.ramp(n.mix(vua, nho, .4), (.36, .25), (.56, 1.))); m = n.mix(m, n.mix(g("#3A4F66"), g("#66808F"), nho), _nh(n, h, .50)); m = n.mix(m, g("#33465E"), _nh(n, n.ramp(n.mix(vua, nho, .35), (.52, 0), (.72, 1)), .28)); m = n.mix(m, g("#62778D"), _nh(n, c, n.ramp(n.mix(vua, nho, .4), (.36, .3), (.60, .95)))); m = n.mix(m, g("#5C7087"), _nh(n, VL._xuoc(n, 1.7), .38)); m = n.mix(m, g("#5A4534"), _nh(n, n.attr("sut_"), .35))
    kk = n.math("MAXIMUM", _nh(n, q, .85), _nh(n, nut, .22)); m = n.mix(m, g("#06080D"), kk); r = n.mix(n.ramp(n.mix(vua, nho, .3), (.32, .44), (.68, .66)), .40, _nh(n, c, .6)); r = n.mix(r, .85, kk); vm, vr, vt = _vien_cu(n, c, q, n.attr("xuong_"), vua, nho); V_ = n.ramp(n.attr("vang_"), (.44, 0), (.56, 1)); m, r, mt = n.mix(m, vm, V_), n.mix(r, vr, V_), n.mix(0., vt, V_); m, r, mt = VL._phu(n, m, r, mt, q, 0., .22, None)
    return n.xong(m, r, mt, n.math("SUBTRACT", _cg(n, _nh(n, _nh(n, van, n.math("SUBTRACT", 1., V_)), .26), _cg(n, _nh(n, vua, .5), _nh(n, nho, .25))), _nh(n, nut, .5)), .5, .0011)


VAT = {}; DO_CU = "#74302B"          # day do phu (agemaki, day buoc, no nguc): do gach bac, nhat hon that lung de that lung la mau do manh duy nhat
def vl(k):
    """Vat lieu dung chung, tao khi can."""
    if k not in VAT:
        VAT[k] = dict(da=da_xanh, ao=lambda: vai_do("AoDo"), co=lambda: vai_do("CoAo", 0, .0010),
            obi=lambda: VL._vai("VaiObi", "#3E1012", "#8E2C29", "#B85F56", 1, .0011, .70, .30, 0., None, .6, nhat=.46, chi=("#4A1416", "#C07466")), quai=lambda: VL._vai("QuaiVai", "#211F25", "#55525A", "#857F87", 0, .0013, .55, .34, 0., None, .6, nhat=.5, chi=("#22364C", "#4F6A82"), vien=("#0C121D", "#1B2940", "#3E5168")),
            sat=lambda: sat_cu("SatGiap"), son=lambda: son_cu("SonGiap", .65), do=lambda: day_lua(DO_CU, "LuaDo", 1., .30), sung=lambda: VL.go("SungChot", (30, 30, 1.5), 1.25, .3))[k]()
    return VAT[k]


# ================================================================== 4. bo la truoc va lung
def hoa_da(x, y, dai):
    """Hoa in tren da (x ngang, y len, goc o giua tam): bong hoa chuong nam canh giua, hai ben day leo cuon xoan va la nhon, 0..1."""
    D = []; t = np.linspace(0, 1, 160); L = dai - .024; la = np.zeros(len(x))
    for s in (-1, 1):
        D.append(np.stack([s * (.024 + L * t), .0062 * np.sin(t * 2 * 2 * PI) * (1 - .25 * t)], 1))          # than day
        for i, u in enumerate((.125, .375, .625, .875)):
            k = 1 if i % 2 == 0 else -1; g = t * 3.1 * PI; r = .0105 * (1 - .80 * t); cx, cy = s * (.024 + L * u), k * -.0062; D.append(np.stack([cx + s * r * np.sin(g) * .95, cy + k * (.0062 * 1.9 - r * np.cos(g) - .0012) * .95], 1))          # vong cuon
            for g0, d in ((.5, .0125), (1.05, .0115)):          # hai la nhon o nach cuon
                q = np.array([s * math.cos(g0), -k * math.sin(g0)]); c0 = np.array([s * (.024 + L * (u - .03)), k * .0060]); p = (np.stack([x, y], 1) - c0); a, b = p @ q / d, np.abs(p @ np.array([-q[1], q[0]])); la = np.maximum(la, ss(.0004, -.0004, b - .0026 * np.sin(PI * np.clip(a, 0, 1)) ** .8) * (a > 0) * (a < 1))
    D = np.concatenate(D); Q = np.stack([x, y], 1); d = np.full(len(Q), 9.)
    for a in range(0, len(Q), 15000): d[a:a + 15000] = np.sqrt(((Q[a:a + 15000, None] - D[None]) ** 2).sum(-1).min(1))
    h = np.maximum(ss(.00115, .00060, d), la); r, g = np.hypot(x, y), np.arctan2(y, x) - PI / 2; rc = .0185 * (.62 + .38 * np.abs(np.cos(2.5 * g)) ** .65); f = ss(.0005, -.0005, r - rc) * ss(.0056, .0064, r) * np.maximum(ss(.0005, .0010, np.abs(np.sin(2.5 * g)) * r), 0) * ss(.00035, .0008, np.abs(r - rc * .80)); v = ss(.0008, .0003, np.abs(r - .0212)); return np.maximum(np.where(r < .0222, 0, h), np.maximum(f, v))


BUOC, RONG_CHI, LEN_CHI = .040, .0095, .0292          # MOI cot mot day dung nhu vat giap hong (vat.py); day phu ~75% chieu cao la de tu 3 m doc thanh cot doc, khong thanh vai ke o
CHEM = (np.array([-.128, 1.352]), np.array([.056, 1.186]), .0078)          # vet chem cu ngang nguc (x, z): dau, cuoi, nua be rong lon nhat
LOANG = dict(Truoc=[((-.085, 1.120), .050), ((.118, 1.255), .034), ((.020, 1.062), .030)], Lung=[((.095, 1.150), .060), ((-.120, 1.300), .036), ((-.055, 1.068), .034)])          # vai mang son bong LON, moi ben mot kieu: (x, z), ban kinh


def _toi_chem(P):
    """(t 0..1 doc vet, khoang cach met co rang cua, nua be rong tai do) cua diem P truoc nguc."""
    A, B, w = CHEM; d = B - A; L = np.linalg.norm(d); d = d / L; q = P[:, [0, 2]] - A; t = (q @ d) / L; y = q @ np.array([-d[1], d[0]]) - .010 * np.sin(PI * np.clip(t, 0, 1)) + .0016 * fbm(P, 55, 3, seed=71); k = np.clip(t, 0, 1); return t, y, w * np.sin(PI * k ** .75) ** .55 * (t > 0) * (t < 1)


def lam_cu(ten, hi, sau):
    """Giap di duong lau ngay: thay son bong bang son cu, mang son bong lon, bui dat day dan xuong duoi, vien xuong ban / sat mon tung doan, va mot vet chem cu cat dut may day xau o nguc."""
    for o in hi:
        P = verts(o); bui = ss(1.24, 1.03, P[:, 2]) * (.42 + .9 * fbm(P, 13, 4, seed=5 + sau)); ngoai = P - np.stack([0 * P[:, 0], np.interp(P[:, 2], ZG, CG), P[:, 2]], 1); ngoai = nm(ngoai); t, y, w = _toi_chem(P) if not sau else (0 * P[:, 0], 0 * P[:, 0] + 9, 0 * P[:, 0]); e = np.abs(y); g = (w > 0) & (P[:, 1] < 0)
        if "_la_" in o.name:
            su = doc_mau(o, "sut_"); v = fbm(P, 30, 5, seed=9 + sau)
            for (x, z), r in LOANG["Lung" if sau else "Truoc"]: d = np.hypot(P[:, 0] - x, (P[:, 2] - z) * 1.25); su = np.maximum(su, .95 * ss(.10, -.10, d / r - 1 + 1.5 * v) * (doc_mau(o, "vang_") < .5))
            if not sau: c = np.maximum(w, 1e-5); rc = fbm(P, 130, 4, seed=77); ht = .72 + .9 * fbm(np.stack([t * 9, 0 * t, 0 * t + 2.], 1), 1., 3, seed=78); su = np.where(g, np.maximum(su, .95 * ss(.015, .002, e + .020 * v + .010 * rc + .003)), su); paint(o, "chem_", np.where(g, (ss(1.35, .55, e / c + 1.3 * rc) * .78 * (.55 + .6 * ht).clip(0, 1)).clip(0, .78) + .22 * ss(.30, .12, e / c + .4 * rc), 0)); h = np.where(g, -.0019 * np.maximum(1 - e / c, 0) * (.7 + .5 * ht) + .0004 * np.exp(-((e - w * 1.15) / .0012) ** 2) * (w > .0015), 0); deform(o, lambda P, N: P + ngoai * h[:, None])
            paint(o, "sut_", su); paint(o, "xuong_", xuong_tung_doan(P, 3 + sau)); paint(o, "ban_", np.maximum(doc_mau(o, "ban_"), bui).clip(0, .8)); mon(o, nho=2.0, to=6., khe=.7, them=doc_mau(o, "khe_"))
            if "xanh" not in o.name: o.data.materials.clear(); o.data.materials.append(vl("son"))
        elif o.name.endswith("_chi"):
            paint(o, "ban_", bui.clip(0, .7))
            if not sau: cat_day(o, P, ngoai, t, y, w, g)
        elif sau and "_dayvang" in o.name: o.data.materials.clear(); o.data.materials.append(vl("sat"))


def khe_ngang(hi, cao, chop, hang):
    """Ghi 'gap_' (0..1) len cac la: dai ngang khong co day giua hai hang day va duong canh sang o mep tren tung la. son_cu lam toi cho nay, de hang ngang chim, cot day dung noi len."""
    for o in hi:
        if "_la_" not in o.name or "xanh" in o.name: continue
        y = cao(verts(o)[:, 2]) - chop; E = (float(cao(SG["duoi"])) - chop) / hang; r = y - np.floor(y / E) * E; paint(o, "gap_", np.maximum(ss(.0055, .0085, r) * ss(E - LEN_CHI + .0030, E - LEN_CHI - .0005, r), np.maximum(ss(.0042, .0026, r), ss(E - .0022, E - .0008, r))) * (y > .0010))


def cat_day(o, P, ngoai, t, y, w, g):
    """Day xau bi vet chem cat: cho bi cat thut xuong duoi mat la, vai day mat han khuc duoi, mep dut xo toi mau."""
    n = 26 * len(LA._LX); K = (len(P) // n); b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); xoa = np.zeros(len(P), bool); R = np.random.default_rng(6); e = np.abs(y); dut = g & (e < w * 1.15 + .0010)
    for k in range(K):
        i = np.arange(k * n, (k + 1) * n); m = dut[i]
        if m.sum() > 30 and np.ptp(P[i, 2]) < .05 and np.ptp(P[i, 0]) < .013:          # dung la mot day (26 vong x 13 diem), khong phai mau nut
            if R.uniform() < .38: xoa[i[P[i, 2] < P[i[m], 2].mean()]] = True
    xoa |= dut; bmesh.ops.delete(b, geom=[f for f in b.faces if all(xoa[v.index] for v in f.verts)], context="FACES"); b.to_mesh(o.data); b.free(); o.data.update(); T_ = doc_mau(o, "tong_"); P = verts(o); t, y, w = _toi_chem(P); paint(o, "tong_", np.where((w > 0) & (P[:, 1] < 0), T_ * ss(.0005, .010, np.abs(y) - w * 1.1), T_)); bao("vet chem: bo", int(xoa.sum()), "dinh day xau")


def bo_la(nhanh=False):
    ra = []
    for ten, a0, a1, ztr, z1, hang, wt, wd, mau_s in (("Truoc", AP, AT, SG["tren_truoc"], Z1F, LAF, .107, .123, 3), ("Lung", AT, 2 * PI + AP + .20, SG["tren_sau"], Z1B, LAF + 1, .108, .122, 11)):
        sau = ten == "Lung"; them = (lambda g: .0080 * ss(2 * PI + AP - .16, 2 * PI + AP - .02, g)) if sau else None          # mep phai cua nua lung de len nua truoc
        X, W, cao, s0 = _nua(a0, a1, ztr, them=them); chop = float(cao(z1)); cut = _khoet(s0, W, cao, chop, wt, wd, SG["nach"] - .004, .0045 if not sau else .002)
        hi, lo = tam_la(ten, X, hang, buoc=BUOC, rong_chi=RONG_CHI, doi=1, len_chi=LEN_CHI, mep_la=False, mau_chi="#2B465F", mau_chi_sang="#4C7088", chop=chop, dinh_chop=False, cat_tren=cut, vien="tr" if sau else "t", duoi=None, mau_la={-1: "son_xanh"}, mon_=.55, seed=mau_s, o_luoi=.0016 if not nhanh else .0022, tam_giac=2780, mat_sau=.22); lam_cu(ten, hi, sau); khe_ngang(hi, cao, chop, hang)
        M = LA._Mat(X); ts = [s0 + k * (.074 if not sau else .078) / W for k in (-1, 0, 1)]; P, N = M(np.array(ts), np.full(3, chop * .50 + .002), .0008, True); hi.append(dinh_tan(ten + "_Dinh", P, N, .0048, .42, mat=vl("sat")))
        for o in hi:
            if o.name.startswith(ten + "_la_son_xanh"):
                subdiv(o, 1 if not nhanh else 2, True); mon(o, nho=2.5, to=9., khe=.7); Q = verts(o); a = np.arctan2(Q[:, 0], -(Q[:, 1] - np.interp(Q[:, 2], ZG, CG))) if not sau else np.arctan2(Q[:, 0], Q[:, 1] - np.interp(Q[:, 2], ZG, CG)); r = np.hypot(Q[:, 0], Q[:, 1] - np.interp(Q[:, 2], ZG, CG)); z0 = (ztr + z1) / 2 - .002; k = 1.06 if not sau else .80; h = hoa_da(a * r.mean() / k, (Q[:, 2] - z0) * 1.06 / k, .098 / k)
                for p in P: h = h * ss(.0060, .0085, np.linalg.norm(Q - p, axis=1))          # chua cho dinh
                paint(o, "hoa_", h); o.data.materials.clear(); o.data.materials.append(vl("da"))
        cung(lo); ra.append((lo, hi))
    return ra


# ================================================================== 5. ao trong: lay tu chinh than nguoi
NACH = {s: V(s * .158, .012, 1.345) for s in (1, -1)}


def _mep_giap(P):
    """Do sau (met) cua diem duoi mep giap nguc: > 0 la da chui vao trong giap."""
    a = np.arctan2(P[:, 0], -(P[:, 1] - np.interp(P[:, 2], ZG, CG))); z = P[:, 2]; r = .155; x = np.abs(a) * r; xs = (PI - np.abs(a)) * r
    f = lambda x, zt, z1, wt, wd: np.where(x < wt, zt, np.where(x < wd, zt + (z1 - zt) * (x - wt) / (wd - wt), z1 + (SG["nach"] - z1) * np.sin(np.clip((x - wd) / (PI / 2 * r - wd), 0, 1) * PI / 2) ** .8))
    return np.where(np.abs(a) < PI / 2, f(x, SG["tren_truoc"], Z1F, .104, .124), f(xs, SG["tren_sau"], Z1B, .108, .122)) - z


def _khan():
    """Mat khan vai da lam (parts/khan.blend): co ao va quai phai nam tren phan khan giat trong ao, khong cat qua no."""
    O = load_part("khan")
    if not O: return None
    V_, F_ = [], []
    for o in O: F_ += [tuple(i + len(V_) for i in p.vertices) for p in o.data.polygons]; V_ += verts(o).tolist(); bpy.data.objects.remove(o)
    return BVHTree.FromPolygons(V_, F_)


def duoi_tay(X):
    """Cho tay ao (parts/tay.blend) trum len than ao: than ao ha xuong duoi mat tay ao de mep noi la mep tay ao, khong phai duong cat nham nho."""
    O = load_part("tay"); d = np.array([(Vector(x) - BVH.find_nearest(Vector(x))[0]).length for x in X]); k = np.abs(X[:, 0]) > .135; gh = np.full(len(X), 9.)
    if O:
        V_, F_ = [], []
        for o in O: F_ += [tuple(i + len(V_) for i in p.vertices) for p in o.data.polygons]; V_ += verts(o).tolist(); bpy.data.objects.remove(o)
        B = BVHTree.FromPolygons(V_, F_)
        for i in np.nonzero(k)[0]:
            q, n, _, _ = BVH.find_nearest(Vector(X[i])); h = B.ray_cast(q - n * .002, n, .03)
            if h[0] is not None: gh[i] = max(h[3] - .002 - .0030, .0012)
    return np.minimum(d, gh), np.minimum(d, gh) < d - 1e-5


KHAN = []
def tren_khan(P, tran=.0200):
    """Khoang cach tu da toi lop khan sat da tai tung diem (0: khong co khan hoac khan phong xa hon `tran`)."""
    if not KHAN: KHAN.append(_khan())
    d = np.zeros(len(P))
    if KHAN[0] is None: return np.where((np.abs(P[:, 0]) < .085) & (P[:, 2] > 1.435), .0115, 0.)
    for i, p in enumerate(P):
        q, n, _, _ = BVH.find_nearest(Vector(p)); h = KHAN[0].ray_cast(q - n * .003, n, .04)
        if h[0] is not None and h[3] - .003 < tran: d[i] = h[3] - .003
    return d


def lop_khan(P, xa=.060):
    """Cac khoang cach (met, tang dan) tu da toi tung lop khan phia tren diem P."""
    if not KHAN: KHAN.append(_khan())
    ra = []
    for p in P:
        q, n, _, _ = BVH.find_nearest(Vector(p)); L, c = [], 0.; a = q - n * .003
        while KHAN[0] is not None and len(L) < 8:
            h = KHAN[0].ray_cast(a + n * c, n, xa - c)
            if h[0] is None: break
            c += h[3] + 1e-4; L.append(c - .003)
        ra.append(L)
    return ra


def dat_cach(P, d):
    """Dat cac diem cach da dung d (met, tung diem)."""
    X = np.array(P, float)
    for i, p in enumerate(X): q, n, _, _ = BVH.find_nearest(Vector(p)); X[i] = np.array(q) + np.array(n) * d[i]
    return X


CO = np.array([(-.004, .078, 1.512), (.040, .068, 1.511), (.072, .030, 1.502), (.074, -.012, 1.484), (.056, -.050, 1.456), (.026, -.082, 1.427), (-.010, -.100, 1.398), (-.034, -.112, 1.374)])          # truc dai co vat TRAI (vat phai la anh guong)
trong_co = lambda P: np.where(P[:, 1] > .045, ss(1.483, 1.494, P[:, 2]), ss(.008, -.008, np.abs(P[:, 0]) - np.interp(P[:, 2], [1.398, 1.427, 1.456, 1.484, 1.502, 1.53], [-.02, .026, .056, .074, .073, .060])))          # 1 = ben trong long co ao


def tran_lung(P):
    """Do phong lon nhat (met, tu da) cua than ao o lung tren: khan doi the nao thi ao cung khong phong qua mep tren tam lung. 9. = khong gioi han."""
    x, z = np.abs(P[:, 0]), P[:, 2]; c = np.interp(z, [1.39, 1.425, 1.448, 1.466, 1.478, 1.488], [.0088, .0088, .0085, .0098, .0116, .0126]) + .0028 * np.exp(-(x / .010) ** 2) - .0018 * ss(.074, .094, x)
    return np.where((P[:, 1] > .060) & (z > 1.385) & (z < 1.505) & (x < .135), c, 9.)


def ao_trong(nhanh=False):
    """Than ao tu vai den nach + ong tay cut chui duoi tay ao (bo phan tay) + hai vat co cheo."""
    k = (ON._top == -1); J = {s: (BONE["upperarm_" + s][0], BONE["upperarm_" + s][1]) for s in "lr"}; P = P_.copy(); giu = np.zeros(len(P), bool); ten = np.array(_TEN)[ON._top]; tay = np.array([t.startswith(("upperarm", "lowerarm", "hand", "thumb", "index", "middle", "ring", "pinky")) for t in ten])
    thanv = np.array([t.startswith(("spine", "clavicle", "neck", "pelvis")) for t in ten]); giu = thanv & (P[:, 2] > 1.20) & (P[:, 2] < 1.60)
    for s in "lr": a, b = J[s]; d = b - a; t = (P - a) @ d / (d @ d); giu |= tay & (np.sign(P[:, 0]) == (1 if s == "l" else -1)) & (t < .34)
    F = np.array([f for f in ON._F if giu[f].all()]); u, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 4); o = mesh("AoTrong", P[u], F.tolist())
    b = bmesh.new(); b.from_mesh(o.data)
    def cat(co, no): bmesh.ops.bisect_plane(b, geom=b.verts[:] + b.edges[:] + b.faces[:], plane_co=co, plane_no=no, clear_outer=True, dist=1e-5)
    b.verts.ensure_lookup_table(); tv = tay[u]; g0 = {s: [f for f in b.faces if any(tv[v.index] and P[u][v.index][0] * (1 if s == "l" else -1) > 0 for v in f.verts)] for s in "lr"}
    for s in "lr":          # cat ong tay vuong goc bap tay, chi dung mat co dinh thuoc canh tay
        g = g0[s]; f = 1 if s == "l" else -1; e = {y for x in g for y in x.edges}; v = {y for x in g for y in x.verts}; bmesh.ops.bisect_plane(b, geom=list(v) + list(e) + g, plane_co=(f * .202, 0, 1.352), plane_no=don((f * .93, 0, -.36)), clear_outer=True, dist=1e-5)
    cat((0, 0, 1.262), (0, 0, -1)); g = [x for x in b.faces if abs(x.calc_center_median().x) < .083]; e = {y for x in g for y in x.edges}; v = {y for x in g for y in x.verts}; bmesh.ops.bisect_plane(b, geom=list(v) + list(e) + g, plane_co=(0, .005, 1.500), plane_no=don((0, -.42, 1)), clear_outer=True, dist=1e-5)          # gau duoi nam sau trong giap; vong co nghieng ve truoc
    b.normal_update(); b.to_mesh(o.data); b.free(); o.data.update(); P = verts(o)
    E = np.array([e.vertices[:] for e in o.data.edges]); 
    bm = bmesh.new(); bm.from_mesh(o.data); bien_ = np.array([v.is_boundary for v in bm.verts]); bm.free(); dg = np.maximum(np.bincount(E.ravel(), minlength=len(P)), 1)[:, None]; X = P.copy()
    for _ in range(5): A = np.zeros_like(X); np.add.at(A, E[:, 0], X[E[:, 1]]); np.add.at(A, E[:, 1], X[E[:, 0]]); X = np.where(bien_[:, None], X, .4 * X + .6 * A / dg)          # vai khong hien bap thit
    X = ra_ngoai(X, .0052); FL = [list(p.vertices) for p in o.data.polygons]
    for _ in range(5):          # giua mat va giua canh cung khong duoc lun vao da
        for L, k in ((FL, None), (E.tolist(), None)):
            c = np.array([X[f].mean(0) for f in L]); Y = ra_ngoai(c, .0046) - c; A = np.zeros_like(X); m = np.zeros(len(X))
            for f, y in zip(L, Y):
                if y @ y > 1e-12: A[f] += y; m[f] += 1
            X = X + A / np.maximum(m, 1)[:, None]
    k_ = tren_khan(X); kf = tren_khan(np.array([X[f].mean(0) for f in FL])); ke = tren_khan(X[E].mean(1)); [np.maximum.at(k_, f, v) for f, v in zip(FL, kf)]; [np.maximum.at(k_, E[:, i], ke) for i in (0, 1)]; tc = trong_co(X); d_ = np.array([(Vector(x) - BVH.find_nearest(Vector(x))[0]).length for x in X]); dn = np.maximum(d_, np.where(k_ > 0, k_ + .0028, 0)); z_ = np.zeros(len(X))
    for _ in range(3): A = np.zeros(len(X)); np.maximum.at(A, E[:, 0], dn[E[:, 1]] - .0016); np.maximum.at(A, E[:, 1], dn[E[:, 0]] - .0016); dn = np.maximum(dn, A)          # thoai dan ra khoi mep khan
    duoi_k = np.array([min([x for x in l if x > .0128] or [9.]) for l in lop_khan(X)]) * 1.; dn = np.minimum(dn, np.where((X[:, 1] < 0) & (X[:, 2] < 1.445), np.maximum(duoi_k - .0050, .0052), 9.)); dn = np.minimum(dn, np.interp(X[:, 2], [1.39, 1.425, 1.45], [.0056, .0125, .0190])); dn = np.minimum(dn, tran_lung(X)) * (1 - tc) + .0040 * tc; X = np.where((np.abs(dn - d_) > 1e-5)[:, None], dat_cach(X, dn), X)
    dt, k = duoi_tay(X); m = k.astype(float); dd = np.array([(Vector(x) - BVH.find_nearest(Vector(x))[0]).length for x in X]); gi = np.where(k, dt, dd)          # ha dan hai vong dinh ke ben
    for _ in range(2): A = np.full(len(X), 9.); np.minimum.at(A, E[:, 0], gi[E[:, 1]] + .0024); np.minimum.at(A, E[:, 1], gi[E[:, 0]] + .0024); gi = np.where(X[:, 2] < 1.46, np.minimum(gi, np.maximum(A, .0030)), np.minimum(gi, A))
    k = (gi < dd - 1e-5) & (np.abs(X[:, 0]) > .112); X = np.where(k[:, None], dat_cach(X, gi), X); bao("ao duoi tay ao:", int(m.sum()), "dinh ha xuong,", int(k.sum()), "ca vung chuyen")
    o.data.vertices.foreach_set("co", X.astype(F4).ravel()); o.data.update(); sau = _mep_giap(X) - np.interp(np.abs(X[:, 0]), [.090, .125], [.018, .050])          # o nach de gau dai hon: tay dua toi thi vai bi keo len
    bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[f for f in bm.faces if min(sau[v.index] for v in f.verts) > 0], context="FACES"); bm.to_mesh(o.data); bm.free(); o.data.update()
    nen = copy(o, "ao_cao"); subdiv(nen, 2); deform(nen, lambda P, N: ra_ngoai(P, .0040)); subdiv(nen, 1 if nhanh else 2); Q, N = verts(nen), normals(nen); h = np.zeros(len(Q)); sd = _mep_giap(Q)
    for s in (1, -1):          # nep keo tu nach len vai, tu quai vai toa ra, hai ben khac nhau
        f = np.sign(Q[:, 0]) * s > 0; M_ = Q[f]; lech = .010 * np.stack([fbm(M_, 9, 3, seed=31 + s), fbm(M_, 9, 3, seed=41 + s), fbm(M_, 9, 3, seed=51 + s)], 1); K = M_ + lech
        a = nep_toa(K, (s * .158, -.046 + .006 * s, 1.318), (s * .35, -1, .25), 13, .17, gan=.05, seed=3 + s) * ss(.03, -.02, M_[:, 1] - .02); b = nep_toa(K, (s * .156, .088, 1.322), (s * .3, 1, .2), 12, .17, gan=.05, seed=8 + s) * ss(.0, .05, M_[:, 1] - .03); c = nep_toa(K, (s * .108, .020, 1.512), (s * .5, 0, 1), 15, .12, gan=.045, seed=14 + s)
        h[f] += (.0036 * a + .0036 * b + .0024 * c) * ss(.0, .035, np.abs(M_[:, 0]))
    h = h + .0012 * fbm(Q, 22, 4, seed=2); h = h * (1 - .8 * ss(-.004, .018, sd)); deform(nen, lambda P, N: P + N * (h.clip(-.004, .0055))[:, None]); ve_nep(nen, (h / .0046).clip(-.9, .9)); mon(nen, nho=2., to=6., them=.55 * ss(-.012, .006, sd)); son_vai(nen); nen.data.materials.append(vl("ao"))
    deform(o, lambda P, N: P + N * .0006); P = verts(o); W = w_nguoi(P); f = (ss(.046, .026, np.abs(np.abs(P[:, 0]) - XQ)) * ss(1.385, 1.405, P[:, 2]))[:, None]; W = mem_w(o, W, 5); W = W * (1 - f) + w_quai(P) * f; W = mem_w(o, W, 1); sm = _mep_giap(P); nx = ss(.110, .140, np.abs(P[:, 0])); g = (ss(-.012, .010, sm) * (1 - nx) + ss(-.040, .002, sm) * nx); cx = np.interp(P[:, 2], ZG, CG); rr = np.hypot(P[:, 0], P[:, 1] - cx); ag = np.arctan2(P[:, 0], -(P[:, 1] - cx)); g = (g * ss(.024, .008, rr - np.linalg.norm(S(ag, P[:, 2]) - np.stack([0 * cx, cx, P[:, 2]], 1), axis=1)))[:, None]; g = mem_w(o, g, 1); ghi_trong_so(o, list(_TEN), W * (1 - g) + w_day(P) * g); trong_so_nach(o, "giap", "ao", .0065); unwrap(o, 75); uv_met(o); return [(o, [nen], .62)] + co_ao() + [co_gay(o)]


def co_ao():
    """Hai dai co ao bat cheo: vat trai de len vat phai."""
    ra = []
    for s, lop, ten in ((-1, .0032, "CoPhai"), (1, .0060, "CoTrai")):
        C = deu(CO * (s, 1, 1), 60)
        def mat(m, n, hi):
            P = deu(C, 150); T = nm(np.gradient(P, axis=0)); Q = np.array([BVH.find_nearest(Vector(p))[:2] for p in P]); N = _mem(Q[:, 1], 110); N = nm(N - T * (N * T).sum(1)[:, None]); B = nm(np.cross(N, T)) * s; u = np.linspace(-.5, .5, 13); X = P[:, None] + B[:, None] * (u * .030)[None, :, None]
            K = tren_khan(X.reshape(-1, 3)).reshape(150, 13); K = np.where(K > 0, K, np.nan); k = np.nanmax(np.c_[K, np.full(150, .0052)], 1); k = np.minimum(np.maximum(_mem(k, 40), _mem(k, 6)), .0145); d = np.repeat(k + lop, 13); d = np.minimum(d, np.interp(X.reshape(-1, 3)[:, 2], [1.37, 1.40, 1.42, 1.435, 1.445], [.0080, .0098, .0135, .0165, .0195]) - .0022 * (s < 0)); Y = X.reshape(-1, 3); LK = lop_khan(Y); sau_ = Y[:, 1] > .03; d = np.where(sau_, d - lop + .0010, d); tr = np.array([(l[-1] - .0055) if b and len(l) > 1 else min([x for x in l if x > .0128] or [9.]) - .0084 if (not b and z < 1.445) else 9. for l, b, z in zip(LK, sau_, Y[:, 2])]); d = np.minimum(d, np.maximum(tr, .0046 + .0022 * (s > 0))); d = _mem(d.reshape(150, 13), 8).ravel(); X = dat_cach(Y, d).reshape(150, 13, 3); X = _mem(X, 40); X = _mem(X.transpose(1, 0, 2), 3).transpose(1, 0, 2)
            g = lambda A, k, t: np.stack([np.interp(np.linspace(0, 1, k), np.linspace(0, 1, len(A)), A[:, i]) for i in range(A.shape[1])], 1); X = g(X.reshape(150, -1), m, 0).reshape(m, 13, 3).transpose(1, 0, 2).reshape(13, -1); X = g(X, n, 0).reshape(n, m, 3).transpose(1, 0, 2); return X, g(N, m, 0), np.linspace(-.5, .5, n)
        X, N, u = mat(150, 24, True); d = .0030; h = d * np.sqrt(np.maximum(1 - np.abs(2 * u) ** 6, 0))[None] + .0005 * fbm(X, 40, 3, seed=5 + s); tr = X + N[:, None] * h[..., None]; duoi_ = X - N[:, None] * .0008; G = np.concatenate([tr, duoi_[:, ::-1]], 1); hi = vo(ten + "_high", G, None); hi = _ngoai(hi, X.mean(1), N); ve_nep(hi, np.zeros(len(hi.data.vertices))); mon(hi); son_vai(hi, .6); hi.data.materials.append(vl("co"))
        X, N, u = mat(17, 3, False); G = np.concatenate([X + N[:, None] * (d * np.array([.55, 1., .55]))[None, :, None], (X - N[:, None] * .0008)[:, ::-1][:, [0, 2]]], 1); lo = vo(ten, G, None); lo = _ngoai(lo, X.mean(1), N); P = verts(lo); W = w_nguoi(P); W = mem_w(lo, W, 3); g = ss(.0, .025, _mep_giap(P))[:, None]; ghi_trong_so(lo, list(_TEN), W * (1 - g) + w_day(P) * g); trong_so_nach(lo, "giap", "co", .0065); ra.append((lo, [hi], .7))
    return ra


def co_gay(ao):
    """Gau co ao dung len sau gay, tu quai vai trai sang quai vai phai: bam mat than ao o duoi, trum NGOAI mep khan o giua gay (khan giat vao trong co ao), luon xuong duoi quai vai o hai dau. Che khe toi giua than ao va dai co khi ngoi cui dau. Toa do tron quanh truc (x, .035, 1.395): goc ph tu lung (0) len dinh vai (90)."""
    tren_khan(np.array([[0., .1, 1.5]])); K = KHAN[0]; P0 = verts(ao); F0 = [tuple(p.vertices) for p in ao.data.polygons]; BA = BVHTree.FromPolygons(P0.tolist(), F0); BQ = {}
    for s in (1, -1): X, _ = _quai_mat(s, 29, 7, .0100); i, j = np.meshgrid(np.arange(28), np.arange(6), indexing="ij"); i, j = i.ravel(), j.ravel(); BQ[s] = BVHTree.FromPolygons(X.reshape(-1, 3).tolist(), np.stack([i * 7 + j, i * 7 + j + 1, (i + 1) * 7 + j + 1, (i + 1) * 7 + j], 1).tolist())
    mx, mp = 57, 61; xs = np.linspace(-.084, .084, mx); ph = np.radians(np.linspace(44, 84, mp)); R, Q = np.empty((mx, mp)), np.full((mx, mp), 9.)
    for i, x in enumerate(xs):
        c = Vector((x, .035, 1.395)); g = float(ss(.067, .050, abs(x)))
        for j, a in enumerate(ph):
            d = Vector((0, math.cos(a), math.sin(a))); f = lambda B: (lambda h: .25 - h[3] if h[0] is not None else np.nan)(B.ray_cast(c + d * .25, -d, .25)); r0 = f(ON._BT); r = np.nanmax([f(BA) + .0012, r0 + .004]); L, t = [], r0 - .002
            while K is not None and len(L) < 4:
                h = K.ray_cast(c + d * t, d, .034 - (t - r0))
                if h[0] is None: break
                t += h[3] + 1e-4; L.append(t)
            if L: r = max(r, min(L[0], r0 + .0135) + .0020)
            n_ = [q for q in L[1:] if q - r0 < .030 and q > L[0] + .002]; r = max(r, g * (n_[0] + .0042)) if n_ and g > .999 else r * (1 - g) + g * max(r, n_[0] + .0042) if n_ else r; R[i, j] = r; h = f(BQ[1 if x > 0 else -1]) if abs(x) > .068 else np.nan; Q[i, j] = h - .0014 if h == h else 9.
    for i in range(mx): k = ~np.isnan(R[i]); R[i] = np.interp(ph, ph[k], R[i][k])          # tia trung co, dau: lay theo diem ke duoi
    R0 = R.copy(); R = np.max([np.roll(np.pad(R, ((0, 0), (2, 2)), "edge"), k, 1)[:, 2:-2] for k in (-2, -1, 0, 1, 2)], 0); R = np.minimum(R, Q)
    for _ in range(3): R = _mem(_mem(R.T, 5).T, 4); R = np.minimum(np.maximum(R, R0), Q)
    R = _mem(_mem(R.T, 3).T, 3); pa, pb = np.radians(50.) + 0 * xs, np.radians(np.interp(np.abs(xs), [0, .05, .065, .084], [65., 69., 73., 76.]))
    def mat(m, n):
        X = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, mx), xs); u = np.linspace(0, 1, n); A, Bb = np.interp(X, xs, pa), np.interp(X, xs, pb); a = A[:, None] + (Bb - A)[:, None] * u; i = np.interp(X, xs, np.arange(mx)); i0 = np.minimum(i.astype(int), mx - 2); f = (i - i0)[:, None]; jj = np.interp(a, ph, np.arange(mp)); j0 = np.minimum(jj.astype(int), mp - 2); g = jj - j0
        r = (R[i0[:, None], j0] * (1 - g) + R[i0[:, None], j0 + 1] * g) * (1 - f) + (R[i0[:, None] + 1, j0] * (1 - g) + R[i0[:, None] + 1, j0 + 1] * g) * f; P = np.stack([np.broadcast_to(X[:, None], a.shape), .035 + np.cos(a) * r, 1.395 + np.sin(a) * r], -1); N = nm(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))); N = N * np.sign((N * (P - np.stack([P[..., 0], 0 * r + .035, 0 * r + 1.395], -1))).sum(-1))[..., None]; return P, N, u
    X, N, u = mat(170, 34); w = np.linalg.norm(X[:, -1] - X[:, 0], axis=1)[:, None]; d = .0024; h = d * np.sqrt(np.maximum(1 - np.abs(2 * u - 1) ** 9, 0))[None]; _, che = khau((1 - u)[None] * w - .0052, np.broadcast_to(X[:, :1, 0] + .1, (170, 34)), .0056, .6, .0008); q = nep_toa(X.reshape(-1, 3), (0, .02, 1.40), (0, .6, 1), 9, .2, gan=.03, seed=6).reshape(170, 34); h = h * (1 + .45 * q) + .0006 * fbm(X, 45, 3, seed=8) - .0005 * np.exp(-(((1 - u)[None] * w - .0052) / .0011) ** 2); tr = X + N * h[..., None]; G = np.concatenate([tr, (X - N * .0008)[:, ::-1]], 1); hi = vo("CoGay_high", G, None); hi = _ngoai(hi, X.mean(1), N)
    ve_nep(hi, np.concatenate([q * .8, 0 * q], 1).ravel()); mon(hi); son_vai(hi, .6); paint(hi, "chi_", np.concatenate([che.astype(float), 0 * q], 1).ravel()); hi.data.materials.append(vl("co"))
    Y, N2, v = mat(9, 4); G = np.concatenate([Y + N2 * (d * np.array([.45, .95, .95, .45]))[None, :, None], (Y - N2 * .0008)[:, [3, 0]]], 1); lo = vo("CoGay", G, None); lo = _ngoai(lo, Y.mean(1), N2); P = verts(lo); g = [x.name for x in ao.vertex_groups]; WA = doc_trong_so(ao, g); W = np.empty((len(P), len(g)))
    for i, p in enumerate(P):          # trong so cua than ao ngay duoi chan co, giu nguyen suot chieu cao: co ao khong tach khoi than ao
        r = .5 * (1 + float(ss(.066, .074, abs(p[0])))); c = Vector((p[0], .035, 1.395)); a = math.radians(53 + 6 * r); dr = Vector((0, math.cos(a), math.sin(a))); h = BA.ray_cast(c + dr * .25, -dr, .25); h = h if h[0] is not None else BA.find_nearest(Vector(p)); k = list(F0[h[2]]); e = 1 / (np.linalg.norm(P0[k] - np.array(h[0]), axis=1) + 1e-4); W[i] = e @ WA[k] / e.sum()
    ghi_trong_so(lo, g, mem_w(lo, W, 1)); bao("co gay: cao %.1f mm, %d tam giac" % (1000 * w.mean(), tris(lo))); return lo, [hi], .8


def _ngoai(o, C, N):
    """Lat mat neu phan lon mat quay nguoc huong roi xa duong giua C."""
    d = 0.
    for p in o.data.polygons: c = np.array(p.center); i = int(((C - c) ** 2).sum(1).argmin()); d += p.area * float(np.array(p.normal) @ (c - C[i]))
    if d < 0: o.data.flip_normals()
    return o


def khuyen_thap(tam, n, u, w, R, r, dinh, rd, doan=7):
    """Ban thap cua khuyen treo: vong vang rong giua (ong ba canh) + dau dinh -> [vat, vat]. tam: tam vong; u, w: hai truc mat phang vong, n: phap tuyen; dinh: diem dat dinh, rd: ban kinh dinh."""
    g = np.linspace(0, 2 * PI, doan, False); C = tam + (np.cos(g)[:, None] * u + np.sin(g)[:, None] * w) * R; k = _ong_det("kh", C, np.tile(n, (doan, 1)), r * 1.06, r * 1.0, 3, True); g6 = np.linspace(0, 2 * PI, 6, False)
    b = bmesh.new(); b.from_mesh(k.data); bmesh.ops.remove_doubles(b, verts=b.verts[:], dist=1e-5); b.to_mesh(k.data); b.free(); k.data.update(); return [k, vo("dd", np.stack([dinh + n * z_ + (np.cos(g6)[:, None] * u + np.sin(g6)[:, None] * w) * q for z_, q in ((-.001, rd * 1.04), (rd * .30, rd * .88), (rd * .60, rd * .36))]), None)]


# ================================================================== 6. quai vai, chot, day do
QH = {}; XQ = .0930          # truc quai vai


def _quai_mat(s, m, n, d):
    """Luoi mat duoi cua quai: doc tu lung (phi nho) len vai ra truoc nguc."""
    ph = np.radians(np.linspace(18, 158, m)); w = np.interp(np.linspace(0, 1, m), [0, .35, .7, 1], [.040, .046, .046, .036]); u = np.linspace(-1, 1, n); X = np.empty((m, n, 3)); R = np.empty((m, n))
    for i in range(m):
        dr = Vector((0, math.cos(ph[i]), math.sin(ph[i])))
        for j in range(n): c = Vector((s * (XQ + u[j] * w[i] / 2), .035, 1.395)); t = ON._BT.ray_cast(c + dr * .25, -dr, .25); R[i, j] = .25 - t[3] if t[0] is not None else np.nan
    for j in range(n): k = ~np.isnan(R[:, j]); R[:, j] = np.interp(ph, ph[k], R[k, j])
    k = max(int(m * m / 500), 1); P = np.stack([np.stack([s * (XQ + u * w[i] / 2), .035 + math.cos(ph[i]) * R[i], 1.395 + math.sin(ph[i]) * R[i]], 1) for i in range(m)]); e = np.zeros(m)
    if m > 30: e = (tren_khan(P[:, ::6].reshape(-1, 3)).reshape(m, -1).max(1) + .0042 - d).clip(0, .006); e = _mem(np.maximum.reduce([np.roll(e, i) for i in range(-9, 10, 3)]), 160); QH[s] = (ph, e)
    elif s in QH: e = np.interp(ph, *QH[s])
    R = _mem(R, k); R = R + e[:, None]; R = R + d - .0065 * ss(37, 23, np.degrees(ph))[:, None]
    for i in range(m): X[i] = np.stack([s * (XQ + u * w[i] / 2), .035 + math.cos(ph[i]) * R[i], 1.395 + math.sin(ph[i]) * R[i]], 1)
    return X, u


def quai_vai():
    ra = []
    for s, t in ((1, "l"), (-1, "r")):
        X, u = _quai_mat(s, 170, 44, .0100); N = nm(np.cross(np.gradient(X, axis=0), np.gradient(X, axis=1))); N = N * np.sign((N * (X - V(s * XQ, .035, 1.395))).sum(-1).mean()); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, 22], axis=0), axis=1))]; w = np.linalg.norm(X[:, -1] - X[:, 0], axis=1)[:, None]
        au = np.abs(u)[None]; day = .0070; dau = ss(L[-1], L[-1] - .010, L)[:, None]; xe = (1 - au) * w / 2; b = np.maximum(1 - (1 - np.clip(xe / .0045, 0, 1)) ** 2, 0) ** .5; ong = np.abs(np.sin(PI * 1.5 * (np.clip(u, -.78, .78)[None] / .78 + 1))) ** .55          # ba ong dem doc
        vien_ = ss(.0050, .0042, np.minimum(xe, (L[-1] - L)[:, None])); chi_, che = khau(np.minimum(xe, (L[-1] - L)[:, None]) - .0062, np.broadcast_to(L[:, None], xe.shape if xe.shape[0] > 1 else (170, 44)), .0060, .62, .0008); G = np.stack([np.broadcast_to(u * 30, (170, 44)), np.broadcast_to(L[:, None], (170, 44)) * 20, np.zeros((170, 44)) + s], -1); h = b * (day * (.52 + .48 * ong * (1 - vien_)) + .0010 * vien_) * (.55 + .45 * dau) + .0006 * fbm(G, 1.2, 4, seed=5) + .0005 * chi_ - .0008 * ss(.5, 1., np.abs(np.sin(L[:, None] * 330 + 3 * perlin(G * .25)))) * (1 - ong) * (1 - vien_)
        tr = X + N * h[..., None]; G = np.concatenate([tr, (X - N * .0006)[:, ::-1]], 1); hi = vo("Quai_%s_high" % t, G, None); _ngoai(hi, X.mean(1), None); f = lambda a: np.concatenate([a, 0 * a], 1).ravel() if a.shape[1] == 44 else a
        paint(hi, "vien_", np.concatenate([np.broadcast_to(vien_, (170, 44)), np.ones((170, 44))], 1).ravel()); paint(hi, "chi_", f(np.broadcast_to(che, (170, 44)).astype(float))); ve_nep(hi, np.concatenate([(ong * 1.6 - 1.0) * (1 - vien_), np.zeros((170, 44))], 1).ravel()); mon(hi); hi.data.materials.append(vl("quai"))
        Y, v = _quai_mat(s, 15, 3, .0100); N2 = nm(np.cross(np.gradient(Y, axis=0), np.gradient(Y, axis=1))); N2 = N2 * np.sign((N2 * (Y - V(s * XQ, .035, 1.395))).sum(-1).mean()); G = np.concatenate([Y + N2 * (day * np.array([.45, .95, .45]))[None, :, None], (Y - N2 * .0006)[:, [2, 0]]], 1); lo = vo("Quai_" + t, G, None); _ngoai(lo, Y.mean(1), None)
        P = verts(lo); ghi_trong_so(lo, list(_TEN), mem_w(lo, w_quai(P), 3)); ra.append((lo, [hi], .9))
        # chot ngang (kohaze) + hai soi do xuyen qua dau quai, buoc vao khuyen tren tam nguc + no do co tua
        e, n_ = X[-1, 22] * .78 + X[-14, 22] * .22, nm(N[-8, 22]); hg = nm(X[-1, 22] - X[-20, 22]); p0 = e - hg * .004 + n_ * (day * .60); kx, kz = s * .083, 1.4070; K, kn = tai(kx, kz, ho(0, kz) + .0035, phap=True); kx_ = nm(np.cross(n_, hg)); hi, lo = [], []
        t_ = np.linspace(-1, 1, 15); cp = p0 - hg * .007 + n_ * .0050; A = [cp + kx_ * (x * .0125) for x in t_]; hi.append(tube("cho", A, .0046 * np.sqrt(np.maximum(1 - np.abs(t_) ** 3.5, .03)) * (1 - .22 * np.cos(t_ * PI / 2) ** 6), 20, mat=vl("sung"))); bom_uv(hi[-1]); mon(hi[-1]); lo.append(vo("cho", np.array([cp + kx_ * x * .0125 + (n_ * np.sin(g) + hg * np.cos(g)) * r for x, r in ((-1, .0028), (-.55, .0044), (.55, .0044), (1, .0028)) for g in np.linspace(0, 2 * PI, 6, False)]).reshape(4, 6, 3), None))
        for q in (-1, 1): C = np.array([cp + kx_ * q * .0028 - hg * .0045 - n_ * .003, cp + kx_ * q * .0030 + n_ * .0055, p0 + kx_ * q * .0034 + hg * .008 + n_ * .0035, (p0 + K) / 2 + kx_ * q * .0044 + nm(n_ + kn) * .0060, K + kx_ * q * .0026 + kn * .0042 + V(0, 0, .003), K + kn * .0025]); hi.append(soi_ben("s", C, .0021, 3, mat=vl("do"), up=n_, seed=3 + q)); D = deu(C, 8); lo.append(vo("s", np.stack([D + (n_ * math.sin(g) + kx_ * math.cos(g)) * .0021 for g in np.linspace(0, 2 * PI, 3, False)], 1), None))
        kv = np.linspace(0, 2 * PI, 41); hi.append(tube("khuyen", K + kn * .0032 + np.cos(kv)[:, None] * kx_ * .0062 + np.sin(kv)[:, None] * nm(np.cross(kn, kx_)) * .0062, .0013, 10, mat=vl("sat"), caps=False)); bom_uv(hi[-1]); mon(hi[-1]); hi.append(dinh_tan("dk", K + V(0, 0, .0062) + kn * .0005, kn, .0036, .6, mat=vl("sat"))); lo += khuyen_thap(K + kn * .0032, kn, kx_, nm(np.cross(kn, kx_)), .0062, .0013, K + V(0, 0, .0062) + kn * .0005, .0036)
        cung_(lo, 1.42); pn = K + kn * .0050 - V(0, 0, .004); h2, l2 = nut_hoa("NoDo_" + t, pn, kn + V(s * .10, 0, 0), r=.0021, co=.0205, treo=.010, duoi=.010, tua=.021, mau=DO_CU, doan=7, seed=5 + s); cung_tai(l2, 1.42); ra += [(lo, hi, .9), (l2, h2, .9)]
    return ra


def bot(o, n):
    """Giam tam giac ban cao ve khoang n (day soi, tua: luoi goc qua min so voi anh 2048)."""
    if tris(o) > n * 1.15: m = o.modifiers.new("d", "DECIMATE"); m.ratio = n / tris(o); apply(o)
    return o


def cung_(L, z): [cung_tai(o, z) for o in L]; return L


# ================================================================== 7. vai deo: obi, no, duoi
def _gap(u, a, n, seed, sac=.30):
    """Nep vai don: u 0..1 ngang dai, a doc dai (met). Moi nep len thoai roi gap xuong gat -> 0..1."""
    w = perlin(np.stack([u * 1.6, a * 7., 0 * u + seed], -1)); w2 = perlin(np.stack([u * 3.1, a * 17., 0 * u + seed + 4.4], -1)); f = u * n + .95 * w + .34 * w2; f = f - np.floor(f); return np.where(f < 1 - sac, (f / (1 - sac)) ** .75, (1 - (f - (1 - sac)) / sac).clip(0) ** 1.2)


def obi():
    """Hai vong dai lung, thu hep ve nut o truoc hoi lech phai."""
    ra = []; an = BEN_NO * .200; zn = Z_NO; O = SAM["obi"]
    for v, (zc, rong, d0, lech) in enumerate(((1.0495, .0400, .0285, 1.3), (1.0725, .0385, .0315, 4.2))):
        def mat(a, u, min_):
            g = (a - an + PI) % (2 * PI) - PI; k = gs(g, .26); k2 = gs(g, .62); z0 = zc + (.0045 * np.sin(a * 2 + lech) + .003 * np.sin(a * 3 + lech * 2)) * (1 - k); z0 = z0 * (1 - k * .80) + zn * k * .80 - .0035 * k2 * (1 - k); w = rong * (1 - .40 * k) * (1 + .07 * np.sin(a * 2.6 + lech * 3)); z = z0 + (u - .5) * w; b = np.sqrt(np.maximum(1 - (2 * u - 1) ** 2, 0)); h = d0 + .0055 * b
            if min_: q = _gap(u, a * .16, 3.4 + 1.2 * k2, 11 + v * 7); m = ss(an + 2 * PI - .55, an + 2 * PI, a); q = q * (1 - m) + _gap(u, (a - 2 * PI) * .16, 3.4 + 1.2 * k2, 11 + v * 7) * m; h = h + (q - .45) * (.0042 + .0012 * k2) * b ** .6 + .0007 * fbm(np.stack([a * .16, z, 0 * z + v], -1), 60, 3, seed=v)
            else: q = None
            return S(a, z, h - .0050 * (1 - b) ** 2), q
        a = an + np.linspace(0, 2 * PI, 901); u = np.linspace(0, 1, 46); X, q = mat(*np.meshgrid(a, u, indexing="ij"), True); tr = S(a, zc + 0 * a, .018)[:, None] * 1.; E0, E1 = X[:, :1].copy(), X[:, -1:].copy(); c0 = S(a, E0[:, 0, 2] + .004, .0195)[:, None]; c1 = S(a, E1[:, 0, 2] - .004, .0195)[:, None]; G = np.concatenate([c0, X, c1], 1); hi = vo("Obi%d_high" % v, G, None, kin=False, nap=False); q = np.concatenate([0 * q[:, :1], q, 0 * q[:, :1]], 1); _xa_truc(hi); ve_nep(hi, (q * 1.9 - 1.05).ravel()); mon(hi, nho=2., to=6., them=.0 + .7 * (q.ravel() < .02)); hi.data.materials.append(vl("obi"))
        k = np.linspace(0, 1, 47); k = k - .030 * np.sin(2 * PI * k) * 1.6; a = an + 2 * PI * k; u = np.array([0., .18, .5, .82, 1.]); X, _ = mat(*np.meshgrid(a, u, indexing="ij"), False); c0 = S(a, X[:, 0, 2] + .004, .0195)[:, None]; c1 = S(a, X[:, -1, 2] - .004, .0195)[:, None]; lo = vo("Obi%d" % v, np.concatenate([c0, X, c1], 1), None, kin=False, nap=False); _xa_truc(lo); w_obi(lo); ra.append((lo, [hi], .85))
    return ra + no_obi(an, zn)


def _xa_truc(o):
    d = sum(p.area * float(np.array(p.normal) @ (p.center[0], p.center[1], 0)) for p in o.data.polygons)
    if d < 0: o.data.flip_normals()
    return o


def w_obi(o):
    """Vong that lung, nut, canh no: theo hong nhieu hon giap (che mep tren kusazuri). Vat.py chep cac so nay (DAI): KHONG doi."""
    W = w_z(np.full(len(o.data.vertices), 1.055)) * .45; W[:, TW.index("pelvis")] += .55; ghi_trong_so(o, list(TW), W); return o


def dai_vai(ten, C, N, W, H, mn, kl, day=.0018, cong=None, don_=1., xo=None):
    """Dai vai mem doc duong C (k, 3), phap tuyen N (k, 3), be rong W (k,): (ban cao, ban thap). H(u, t, s) -> do cao nep (met) va mau nep 0..1; mn = (so vong, so cot) ban cao, kl = (vong, cot) ban thap; cong (k,): vai cong long mang; don_ > 1: vong ban thap don day vao giua dai (cho gap cua canh no). kl[0] la mang 0..1: dat tay vi tri tung vong ban thap. xo: met, do sau rang cua o dau mut (vai xo mep): mang mot so cho moi cot ban thap; ban cao dai hon rang cua de khong nuong hut."""
    C, N, W = np.asarray(C, float), np.asarray(N, float), np.asarray(W, float); cong = np.zeros(len(C)) if cong is None else np.asarray(cong, float)
    def luoi_(m, n, min_):
        k = len(C); Q = spline(np.c_[C, N, W, cong], 600); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:, :3], axis=0), axis=1))]; q_ = np.linspace(-1, 1, m) if np.ndim(m) == 0 else 2 * np.asarray(m, float) - 1; s = L[-1] * (.5 + .5 * np.sign(q_) * np.abs(q_) ** (1. if min_ or np.ndim(m) else don_)); Q = np.stack([np.interp(s, L, Q[:, i]) for i in range(8)], 1); P = Q[:, :3]; T = nm(np.gradient(P, axis=0)); n_ = nm(Q[:, 3:6]); n_ = nm(n_ - T * (n_ * T).sum(1)[:, None]); B = np.cross(T, n_); u = np.linspace(0, 1, n); U, TT = np.meshgrid(u, s / L[-1]); h, q = H(U, TT, TT * L[-1]); h = h if min_ else .35 * h; h = h + Q[:, 7:8] * (2 * U - 1) ** 2; M = P[:, None] + B[:, None] * ((U - .5) * Q[:, 6:7])[..., None] + n_[:, None] * h[..., None]; M = M if xo is None else M + T[:, None] * ((.0035 + .0035 * perlin(np.stack([u * 31, 0 * u, 0 * u + 7.], -1))) * ss(.94, 1, s / L[-1])[:, None] if min_ else -np.asarray(xo, float)[None] * (s / L[-1] > .999)[:, None])[..., None]; d = np.where((u == 0) | (u == 1), .25, 1.)[None, :, None] * day / 2
        NN = nm(np.cross(np.gradient(M, axis=0), np.gradient(M, axis=1))) if min_ else n_[:, None]; NN = NN * np.sign((NN * n_[:, None]).sum(-1))[..., None] if min_ else NN; G = np.concatenate([M + NN * d, (M - NN * d)[:, ::-1]], 1); return G, q, P
    G, q, P = luoi_(*mn, True); hi = vo(ten + "_high", G, None); _ngoai(hi, P, None); x = np.concatenate([q, 1 - q[:, ::-1]], 1).ravel(); v = len(hi.data.vertices); x = np.r_[x, np.full(v - len(x), .5)]; ve_nep(hi, x * 1.9 - 1.05); mon(hi, nho=2., to=6.); hi.data.materials.append(vl("obi")); G, _, P = luoi_(*kl, False); lo = vo(ten, G, None); _cheo_khop(lo, *G.shape[:2]); _ngoai(lo, P, None); return hi, lo


def _cheo_khop(o, m, q):
    """Chia tam giac hai mat cua mot dai mong theo cung duong cheo, de hai mat khong cat nhau khi dai bi van."""
    b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); c = lambda v: (v.index // q, min(v.index % q, q - 1 - v.index % q))
    for f in [f for f in b.faces if len(f.verts) == 4 and max(v.index for v in f.verts) < m * q]:
        k = {c(v): v for v in f.verts}
        if len(k) < 4 or len({x for _, x in k}) < 2: continue
        i, j = min(x for x, _ in k), min(x for _, x in k); bmesh.utils.face_split(f, k[(i, j)], k[(i + 1, j + 1)])
    b.to_mesh(o.data); b.free(); o.data.update(); return o


BEN_NO, AN_NO, Z_NO = -1, .325, 1.0560          # nut that lech 4,4 cm ve mot ben: 1 = ben TRAI nhan vat (+X), -1 = ben phai (theo anh 09, 16, 24). Doi ben thi khop lai trong so hai duoi (LUOI_DUOI) roi nuong lai
T_GOC = np.array([0., .08, .18, .30, .42, .55, .68, .80, .91, 1.])
DUOI = dict(dai=dict(g=.20, L=.372, x0=-.010, dx=-.032, den=.62, w=.050, ra=.0, sd=47, xoan=.43, T=[0., .07, .16, .25, .33, .40, .46, .53, .62, .72, .82, .92, 1.], xo=(.000, .017, .004, .021)), ngan=dict(g=.30, L=.262, x0=.004, dx=.003, den=.75, w=.046, ra=.0045, sd=41, xoan=0., T=[0., .09, .20, .33, .47, .62, .77, .90, 1.], xo=(.014, .001, .018, .005)))          # L dai, dx lech ngang (am = ve giua nguoi), xoan: cho dai lat mot vong nua (0: khong), T: vong ban thap, xo: rang cua dau mut
# Trong so hai duoi: 7 diem dieu khien doc duoi (0 = nut, 1 = dau mut), moi diem phan tram cho XD; noi bang B-spline bac 2. Do bo khop so (anh/gt3/py/khop_duoi.py) tim ra tren khung hinh that
XD = ["pelvis", "spine_01", "spine_02", "thigh_l", "thigh_r", "skirt_f_01_l", "skirt_f_01_r"]
LUOI_DUOI = dict(dai="54 0 0 0 44 2 0 100 0 0 0 0 0 0 24 0 0 0 0 26 50 5 0 0 0 6 29 61 2 0 0 0 3 27 68 6 0 0 0 4 18 73 4 0 0 0 3 18 75", ngan="100 0 0 0 0 0 0 53 0 0 0 23 0 24 52 0 0 0 23 0 25 24 0 0 0 46 0 30 15 0 0 1 54 0 30 9 0 0 0 67 0 25 8 0 0 0 67 0 25")


def khung_no():
    c, n = S(BEN_NO * AN_NO, Z_NO, .0385), nm(huong(BEN_NO * AN_NO)); x = nm(np.cross(V(0, 0, 1), n)); return c, n, (x if x[0] > 0 else -x) * BEN_NO          # x: ngang, ve phia NGOAI (xa giua nguoi)


def duong_duoi(k, m=60, cong=False):
    """Duong giua, phap tuyen, be rong cua duoi that lung k o the goc."""
    D = DUOI[k]; c, n, x = khung_no(); t = np.linspace(0, 1, m); z = c[2] - .010 - D["L"] * t; X = c[0] + BEN_NO * (D["x0"] + D["dx"] * np.sin(PI / 2 * np.clip(t / D["den"], 0, 1)) + .0045 * np.sin(t * 5.2 + D["sd"])); y = np.interp(-z, [-1.06, -1.03, -1.00, -.96, -.88, -.80, -.72, -.66], [c[1] - .002, -.1835, -.1870, -.1910, -.1925, -.1925, -.1935, -.1940]) + .016 * ss(.03, .12, np.abs(X)) * (np.abs(X) / .12) ** 2 - D["ra"]; C = np.stack([X, _mem(y, 6), z], 1)          # y: truoc mat vat giap hong 6-10 mm
    N = nm(np.stack([.22 * X / .1 + .16 * np.sin(t * 4 + D["sd"]), -1 + 0 * t, .10 + 0 * t], 1)); W = D["w"] * (.40 + .60 * ss(0, .26, t)) * (1 + .03 * np.sin(t * 9))
    if D["xoan"]: f = PI * ss(D["xoan"] - .115, D["xoan"] + .115, t)[:, None]; T = nm(np.gradient(C, axis=0)); B = np.cross(T, N); N = N * np.cos(f) + B * np.sin(f); k_ = np.sin(f[:, 0]); W = W * (1 - .52 * k_); C = C + np.array([0, -1, 0]) * (.0085 * k_)[:, None]          # dai lat nguoc mot lan: that hep va nhac ra o cho lat
    if cong: return t, C, N, W, .019 * (k_ if D["xoan"] else 0 * t)          # cho lat: vai cong long mang, nhin ngang van con be rong
    return t, C, N, W


def _bsp(u, n):
    """Co so B-spline bac 2 kep hai dau."""
    k = np.r_[0, 0, np.linspace(0, 1, n - 1), 1, 1]; u = np.clip(u, 0, 1 - 1e-9); B = np.array([(u >= a) & (u < b) for a, b in zip(k, k[1:])], float).T; c = lambda x, a, b: 0 * x if a == b else (x - a) / (b - a)
    for d in (1, 2): B = np.stack([c(u, k[i], k[i + d]) * B[:, i] + c(-u, -k[i + d + 1], -k[i + 1]) * B[:, i + 1] for i in range(len(k) - d - 1)], 1)
    return B


def ty_duoi(P, k):
    """Trong so mot duoi that lung: chi doi DOC duoi (ca be ngang cung mot bo), nen dai khong bi van xeo."""
    t, C, _, _ = duong_duoi(k, 400); u = t[((P[:, None] - C[None]) ** 2).sum(-1).argmin(1)]; A = np.array([float(x) for x in LUOI_DUOI[k].split()]).reshape(-1, len(XD)); A = A / A.sum(1, keepdims=True); W = _bsp(u, len(A)) @ A; g = ss(DUOI[k]["g"], .0, u)[:, None]; B = np.zeros_like(W); B0 = w_z(np.array([1.055]))[0] * .45; B0[TW.index("pelvis")] += .55
    for n, v in zip(TW, B0): B[:, XD.index(n if n in XD else "spine_02")] += v          # sat nut: cung trong so voi vong that lung
    return W * (1 - g) + B * g


def w_duoi(o, k): ghi_trong_so(o, list(XD), ty_duoi(verts(o), k)); return o


def no_obi(an, zn):
    """Nut buoc voi lech mot ben, hai canh ru so le (mot to mot nho), hai duoi dai khong deu tha cheo truoc kusazuri; duoi dai lat mot lan; dau mut xo soi, sam mau."""
    c, n, x = khung_no(); z = V(0, 0, 1); ra = []
    # nut: vai quan ngang, nho va nghieng
    ng = math.radians(-16); xk, zk = x * math.cos(ng) + z * math.sin(ng), z * math.cos(ng) - x * math.sin(ng); t, g = np.meshgrid(np.linspace(-1, 1, 60), np.linspace(0, 2 * PI, 90, False), indexing="ij"); q = _gap((t + 1) / 2, g * .012, 3.2, 31); r = np.sqrt(np.maximum(1 - np.abs(t) ** 3.2, .02)); f = lambda t, g, r, e: c + xk * ((t * .0150 + .0015 * np.sin(g))[..., None]) * 1. + n * ((np.cos(g) * r * (.0120 + e))[..., None]) + zk * ((np.sin(g) * r * (.0165 + e) + .002 * t)[..., None]); hi = vo("Nut_high", f(t, g, r, (q - .45) * .0036), None); v = len(hi.data.vertices); k = np.r_[q.ravel(), np.zeros(v - q.size)][:v]; ve_nep(hi, k * 1.9 - 1.05); mon(hi); hi.data.materials.append(vl("obi"))
    t, g = np.meshgrid(np.array([-1, -.72, 0, .72, 1]), np.linspace(0, 2 * PI, 8, False), indexing="ij"); lo = vo("Nut", f(t, g, np.sqrt(np.maximum(1 - np.abs(t) ** 3.2, .10)), 0.), None); w_obi(lo); ra.append((lo, [hi], .9))
    for s, L, ng, w, sd in ((-1, .098, -33, .050, 21), (1, .070, -64, .041, 27)):          # canh no: bang vai gap doi, ru xuong; canh phia giua nguoi to hon
        g = math.radians(ng); ax = nm(x * s * math.cos(g) + z * math.sin(g)); p = nm(np.cross(n, ax)) * s * BEN_NO; t = np.linspace(0, 1, 15); a = np.sin(PI * t) ** .85; C = c + ax * (s * 0 + .008 + L * a)[:, None] + n * (.0095 * np.cos(PI * t) + .0060 * a + .0015)[:, None] - z * (.020 * a ** 2 + .012 * np.sin(PI * t) * (t > .5) * (t - .5) * 2)[:, None] + p * (.0085 * np.cos(PI * t) * np.sin(PI * t) ** .5)[:, None]; N = n * np.cos(PI * t)[:, None] + ax * np.sin(PI * t)[:, None]; W = w * (.34 + .66 * np.sin(PI * t) ** .7) * (1 - .34 * gs(t - .5, .15))
        H = lambda u, t, s_, sd=sd: (lambda q, m: ((q - .5) * (.0060 - .0030 * m), q))(_gap(u, s_ * .55, 2.6, sd), np.sin(PI * t)); hi, lo = dai_vai("Canh%d" % s, C, N, W, H, (170, 46), (13, 3), don_=1.75); w_obi(lo); ra.append((lo, [hi], .8))
    for k in ("dai", "ngan"):          # hai duoi
        D = DUOI[k]; _, C, N, W, cg = duong_duoi(k, 45, True); H = lambda u, t, s_, sd=D["sd"]: (lambda q, m: ((q - .5) * (.0070 * (1 - ss(0, .55, t)) + .0026), q * (1 - .35 * ss(.3, 1, t)) + .18 * ss(.3, 1, t)))(_gap(u, s_ * .30, 2.4, sd, .36), 0); hi, lo = dai_vai("Duoi_" + k, C, N, W, H, (260, 54), (D["T"], 4), cong=cg, xo=D["xo"]); w_duoi(lo, k); P = verts(hi); t, C2, _, _ = duong_duoi(k, 400); u = t[np.array([((C2 - p) ** 2).sum(1).argmin() for p in P])]; soi = fbm(P * (1, 1, .06), 230, 3, seed=D["sd"]); mau = ss(.70, 1.02, u + .22 * soi); paint(hi, "khe_", (.80 * mau * (.75 + .6 * soi)).clip(0, .9)); paint(hi, "ban_", (.60 * ss(.55, 1., u) * (.6 + 1.2 * fbm(P, 24, 3, seed=5))).clip(0, .7)); ra.append((lo, [hi], .8))
    return ra


# ================================================================== 8. day buoc suon phai, no trang, agemaki
def day_suon():
    """Ba day do bac qua mep khep ben suon phai, moi day mot no nho."""
    ra = []
    for i, z in enumerate((1.285, 1.205, 1.128)):
        hi, lo = [], []; a = np.linspace(AP - .10, AP + .40, 9); P = S(a, z + .004 * np.sin(a * 5 + i), .0262 + .0055 * ss(AP + .26, AP + .14, a) - .0070 * np.abs(np.linspace(-1, 1, 9)) ** 8); N = huong(a)
        for k in (-1, 1): h, l = day_det("d", P + V(0, 0, k * .0042), N, .0070, .0014, DO_CU, "#96564B", doan=5, mat_duoi=False, tong=.4 + .2 * k); hi += h; lo.append(l)
        c, n = S(AP + .135, z, .0345), nm(huong(AP + .135)); t = nm(np.cross(V(0, 0, 1), n)); t = t if t[1] < 0 else -t; zz = V(0, 0, 1)          # t: ve phia truoc nguc
        for s, L in ((-1, .024), (1, .027)): q = np.linspace(0, 1, 11); b = np.sin(PI * q) ** .8; C = c + t * (s * L * b)[:, None] + n * (.0035 * np.cos(PI * q) + .004 * b)[:, None] - zz * (.010 * b ** 2 - .006 * np.sin(2 * PI * q))[:, None]; h, l = day_det("c", C, n * np.cos(PI * q)[:, None] + t * s * np.sin(PI * q)[:, None], .0070, .0013, DO_CU, "#96564B", doan=5, tong=.5 + .2 * s); hi += h; lo.append(l)
        for s, L in ((-1, .040), (1, .034)): q = np.linspace(0, 1, 6); C = c + t * (s * (.004 + .012 * q))[:, None] - zz * (L * q)[:, None] + n * (.0015 - .004 * q)[:, None]; h, l = day_det("e", C, n + t * s * .3, .0070, .0013, DO_CU, "#96564B", doan=2, tong=.6 - .2 * s); hi += h; lo.append(l)
        g = np.linspace(0, 2 * PI, 25); h, l = day_det("n", c + n * (.0050 * np.cos(g))[:, None] + zz * (.0062 * np.sin(g))[:, None], n * np.cos(g)[:, None] + zz * np.sin(g)[:, None], .0085, .0014, DO_CU, "#96564B", doan=6, mat_duoi=False); hi += h; lo.append(l); cung_(lo, z); ra.append((lo, hi, .8))
    return ra


def no_trang():
    ra = []
    for s, z in ((1, 1.212), (-1, 1.205)):
        x = s * .078; P, N = tai(x, z, .0235, phap=True); g = np.linspace(0, 2 * PI, 41); u = nm(np.cross(V(0, 0, 1), N)); w = np.cross(N, u); hk = [tube("k", P + N * .0035 + (u * np.cos(g)[:, None] + w * np.sin(g)[:, None]) * .0062 - w * .004, .0013, 10, mat=vl("sat"), caps=False)]; bom_uv(hk[0]); mon(hk[0]); hk.append(dinh_tan("dt", P + w * .0022, N, .0042, .6, mat=vl("sat"))); h, l = nut_hoa("NoTrang%d" % s, P + N * .004 - w * .006, N + V(s * .1, 0, .12), len_=(s * .10, 0, 1), r=.0027, co=.0265, mau="#9A9280", treo=.030, duoi=.013, tua=.028, seed=11 + s)
        lk = khuyen_thap(P + N * .0035 - w * .004, N, u, w, .0062, .0013, P + w * .0022, .0042); cung_tai(l, z); cung_(lk, z); ra.append(([l] + lk, h + hk, .8))
    return ra


def agemaki():
    """No lua do sau lung: khuyen vang, nut dan vuong, hai cap canh, hai duoi day co mu vang va tua."""
    z0, zk = 1.352, 1.298; r = .0047; mt = vl("do"); T = lambda x, z, h: (lambda P, N: P + N * np.asarray(h)[..., None])(*tai(np.asarray(x, float), np.asarray(z, float), .0235, sau=True, phap=True)); hi, lo = [], []; O, n0 = tai(0., z0, .0235, sau=True, phap=True); u = V(-1, 0, 0); w = V(0, 0, 1)
    def soi(C, k, canh=4, r=r): hi.append(soi_ben("s", C, r, 3, mat=mt, up=(0, 1, 0), seed=len(hi))); D = deu(C, k + 1); lo.append(_ong_det("s", D, np.tile(n0, (k + 1, 1)), r * 1.02, r * .95, canh))
    g = np.linspace(0, 2 * PI, 49); hi.append(tube("k", O + n0 * .0052 + (u * np.cos(g)[:, None] + w * np.sin(g)[:, None]) * .0108 - w * .004, .0019, 12, mat=vl("sat"), caps=False)); bom_uv(hi[-1]); mon(hi[-1]); hi.append(dinh_tan("dt", O + w * .0068, n0, .0062, .6, mat=vl("sat"))); lo += khuyen_thap(O + n0 * .0052 - w * .004, n0, u, w, .0108, .0019, O + w * .0068, .0062, 12)
    for s in (-1, 1): soi(T(s * np.array([.0030, .0038, .0045, .0050]), np.array([z0 - .013, z0 - .024, z0 - .036, zk + .006]), np.array([.0095, .0085, .0085, .0095])), 2)
    for s in (-1, 1):          # hai cap canh ru
        for L, ng, dz, hh, k in ((.080, -26, .0, .0100, 16), (.062, -52, -.004, .0062, 12)):
            t = np.linspace(0, 1, 40); q = math.radians(ng); a = np.sin(PI * t) ** .80 * L; e = -np.sin(2 * PI * t) * L * .24; x = s * (.006 + a * math.cos(q) - e * math.sin(q) * 1.); z = zk + dz + a * math.sin(q) + e * math.cos(q) - .012 * (a / L) ** 2; soi(T(x, z, hh + .0035 * np.cos(PI * t) + .004 * np.sin(PI * t)), k)
    for s in (-1, 1):          # duoi day
        t = np.linspace(0, 1, 9); x = s * (.006 + .020 * t ** .8 + .003 * np.sin(t * 6)); z = zk - .010 - (.112 + .012 * (s > 0)) * t; h = .0090 + .010 * ss(.3, 1., t); C = T(x, z, h); soi(C, 5); e = C[-1]; d = nm(nm(C[-1] - C[-3]) + V(0, 0, -.8)); rt = r * 1.35; hi.append(_tua(e, d, rt * 1.25, .078, mt, 7 + s)); a = np.linspace(0, 2 * PI, 24); b1 = nm(np.cross(d, (.3, 1, .2))); b2 = np.cross(d, b1)
        cap = vo("mu", np.stack([e + d * h_ + (b1 * np.cos(a[:-1])[:, None] + b2 * np.sin(a[:-1])[:, None]) * r_ for h_, r_ in ((-.0060, .0044), (-.0040, .0070), (-.0005, .0098), (.0085, .0106), (.0098, .0116), (.0116, .0116), (.0128, .0100))]), None); mon(cap); cap.data.materials.append(vl("sat")); hi.append(cap); a6 = np.linspace(0, 2 * PI, 6, False); lo.append(vo("u", np.stack([e + d * h_ + (b1 * np.cos(a6)[:, None] + b2 * np.sin(a6)[:, None]) * r_ for h_, r_ in ((-.0062, .0046), (-.0005, .0102), (.0122, .0118), (.0155, .0092), (.050, .0112), (.078, .0102))]), None))
    # nut dan: hai soi doc, hai soi ngang dan len xuong
    b = .0118; q = np.linspace(-1, 1, 30)
    for i, k in enumerate((-1, 1)):
        for doc in (0, 1): A, B = q * b * 1.15, np.full(30, k * r * 1.05); hz = .0125 + .0032 * np.cos(PI * q * 1.02 + (PI if (i + doc) % 2 else 0)) - .006 * np.abs(q) ** 4; x, z = (B, A) if doc else (A, B); hi.append(soi_ben("x", T(x, zk - .002 + z, hz), r * 1.02, 3, mat=mt, up=(0, 1, 0), seed=40 + i + 2 * doc))
    g8 = np.linspace(0, 2 * PI, 8, False) + PI / 8; lo.append(vo("nd", np.stack([T(np.cos(g8) * b * k1, zk - .002 + np.sin(g8) * b * k1, np.full(8, h_)) for h_, k1 in ((.003, 1.15), (.0125, 1.15), (.0178, .78))]), None))
    for o in lo: cung(o)
    return [(lo, hi, .8)]


# ================================================================== 9. gop, do dam xuyen, chup
NHOM = dict(la=bo_la, ao=ao_trong, quai=quai_vai, obi=obi, suon=day_suon, trang=no_trang, age=agemaki)
MAU_X = dict(la=(.10, .13, .22), ao=(.30, .06, .06), quai=(.45, .43, .45), obi=(.55, .09, .07), suon=(.6, .12, .08), trang=(.7, .68, .6), age=(.6, .10, .09))
THE_X = ("goc", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay")


def dat(P, W, ten, G):
    """Diem da gan trong so W (n, k) theo ten xuong o tu the G."""
    R = np.zeros_like(P)
    for j, t in enumerate(ten):
        if W[:, j].any(): A, p = G[t]; R += W[:, j:j + 1] * ((P - GOC[t]) @ A.T + p)
    return R


def kiem(D):
    """Do dam xuyen o tung tu the: than / ao trong loi ra ngoai giap, tay dam vao giap. D: {nhom: [vat thap]}."""
    lop = {k: [] for k in D}
    for k, L in D.items():
        for o in L: g = [x.name for x in o.vertex_groups]; lop[k].append((o.name, verts(o), doc_trong_so(o, g), g, [tuple(p.vertices) for p in o.data.polygons], np.array([p.normal[:] for p in o.data.polygons])))
    ten = np.array(_TEN)[ON._top]; than = np.array([t.startswith(("spine", "pelvis", "clavicle", "neck")) for t in ten]); tayv = np.array([t.startswith(("upperarm", "lowerarm", "hand")) for t in ten]); z = P_[:, 2]
    kh = load_part("khan"); kh = [(verts(o), [x.name for x in o.vertex_groups], o) for o in kh]; kh = [(P, doc_trong_so(o, g), g) for P, g, o in kh]; [bpy.data.objects.remove(o) for o in bpy.data.objects[:] if "khan" in o.name.lower()]
    for t in THE_X:
        G = giai(THE[t]); B = dat(P_, _W, _TEN, G); N = np.zeros_like(B); fn = np.cross(B[_T[:, 1]] - B[_T[:, 0]], B[_T[:, 2]] - B[_T[:, 0]]); [np.add.at(N, _T[:, i], fn) for i in range(3)]; N = nm(N); kq = []
        vs = {k: [(n, dat(P, W, g, G), F, P, N0) for n, P, W, g, F, N0 in lop[k]] for k in lop}
        for n, Q, F, P0, N0 in vs.get("la", []):          # mat ngoai cua giap
            c0 = np.array([P0[list(f)].mean(0) for f in F]); rd = c0 - np.stack([0 * c0[:, 0], np.interp(c0[:, 2], ZG, CG), c0[:, 2]], 1); ng = (nm(rd) * N0).sum(1) > .6; T_ = BVHTree.FromPolygons(Q.tolist(), [f for f, a in zip(F, ng) if a])
            def xet(X, sau_=.05):
                r = np.zeros(len(X))
                for i, p in enumerate(X):
                    q, m, f, d = T_.find_nearest(Vector(p), sau_)
                    if q is not None: r[i] = (p - np.array(q)) @ np.array(m)
                    else: r[i] = np.nan
                return r
            k = np.nonzero(than & (z > 1.03) & (z < 1.47))[0]; sau0 = np.array([0.] * len(k)); a = xet(B[k], .03); trong_ = _mep_giap(P_[k]) > .006; bad = np.nan_to_num(a, nan=-1) > 0; bad &= trong_; kq.append("%s: than loi %d (%.0f mm%s)" % (n, bad.sum(), 1000 * np.nanmax(np.where(bad, a, 0), initial=0), " " + str(P_[k[int(np.nanargmax(np.where(bad, a, -9)))]].round(2)) if bad.any() else ""))
            k = np.nonzero(tayv & (z > 1.0))[0]; a = xet(B[k] + N[k] * .010, .04); bad = np.nan_to_num(a, nan=1) < -.001; kq.append("tay dam %d (%.0f mm%s)" % (bad.sum(), -1000 * np.nanmin(np.where(bad, a, 0), initial=0), " " + str(P_[k[int(np.nanargmin(np.where(bad, a, 9)))]].round(2)) if bad.any() else ""))
            for P2, W2, g2 in kh: a = xet(dat(P2, W2, g2, G), .03); bad = (np.nan_to_num(a, nan=-1) > 0) & (_mep_giap(P2) > .003); kq.append("KHAN loi %d (%.0f mm %s)" % (bad.sum(), 1000 * np.nanmax(np.where(bad, a, 0), initial=0), P2[int(np.nanargmax(np.where(bad, a, -9)))].round(3) if bad.any() else ""))
            for n2, Q2, F2, P2, _ in vs.get("ao", []): a = xet(Q2, .03); s_ = _mep_giap(P2) > .004; bad = (np.nan_to_num(a, nan=-1) > 0) & s_; kq.append("%s loi %d (%.0f mm)" % (n2, bad.sum(), 1000 * np.nanmax(np.where(bad, a, 0), initial=0)))
        print("KIEM %-9s " % t + " | ".join(kq), flush=True)


GOCN = dict(f=(0, -1, .08), q=(-.75, -1, .18), q2=(.75, -1, .18), s=(-1, -.05, .08), s2=(1, -.05, .08), b=(0, 1, .12), bq=(.7, 1, .2), bq2=(-.7, 1, .2), t=(-.2, -.7, 1.1))


def chup(ds, tien="giap_", rong=.95, tam=None, only=None, px=900):
    """ds: ['the:goc', ...] -> anh/<tien><the>_<goc>.png, tam dat theo spine_04."""
    for d in ds: t, g = d.split(":"); G = giai(THE[t]); c = G["spine_03"][1] + V(*[float(x) for x in arg("lech", "0,0,0").split(",")]) if tam is None else np.asarray(tam, float); shoot(tien + t + "_" + g, the=t, center=c, width=rong, dir=GOCN[g], only=only, compare=False, px=px)


def chup_can(ten, the="goc", tien="giap_can_", **k):
    K = dict(nguc=((0, -.11, 1.39), .30, (-.15, -1, .15)), quai=((.09, -.06, 1.445), .17, (.25, -1, .5)), suon=((-.17, -.04, 1.21), .28, (-1, -.45, .1)), obi=((.02, -.16, 1.00), .34, (.1, -1, .05)), age=((0, .12, 1.24), .32, (.25, 1, .1)), canh=((-.005, -.20, .965), .15, (-.4, -1, -.2)), canh2=((.10, -.20, .975), .15, (.5, -1, -.2)), canh3=((.01, -.20, .965), .15, (-1, -.5, -.1)), lung=((0, .1, 1.38), .36, (-.2, 1, .25)), co=((0, -.02, 1.47), .34, (-.3, -1, .9)), nach=((.15, -.02, 1.36), .30, (.8, -1, .1)), la=((.03, -.13, 1.25), .16, (.2, -1, .15)))[ten]
    shoot(tien + ten, center=K[0], width=K[1], dir=K[2], the=the, px=k.pop("px", 1000), **k)


def khac_bo(bo=("khan", "mu", "chan", "vu_khi", "tay", "sode", "vat")): return [o for b in bo for o in load_part(b)]


def nhe(NH):
    """Giam tam giac ban cao: lot trong, day xau, day xoan, tua (cac luoi nay min hon anh 2048 nhieu lan)."""
    for L in NH.values():
        for x in L:
            for o in x[1]:
                t = tris(o); k = .18 if o.name.endswith("_lot") else .45 if o.name.endswith("_chi") else .40 if t > 40000 and not any(a in o.name for a in ("_la_", "ao_cao", "Obi")) else .45 if "Obi" in o.name or "ao_cao" in o.name else 1.
                if k < 1 and t > 8000: bot(o, t * k)


def vien_ao(o, sau=.0035):
    """Gap mep vao trong o vong co va mieng tay cua ao trong (hai cho co the nhin thay mep vai), muon mau cua mep ke ben nen khong can nuong. Gau ao nam sau trong giap, de ho."""
    b = bmesh.new(); b.from_mesh(o.data); b.normal_update(); uv = b.loops.layers.uv.active; dl = b.verts.layers.deform.active; moi, n = {}, 0
    def trong(v):
        if v not in moi: moi[v] = b.verts.new(v.co - v.normal * sau); [moi[v][dl].__setitem__(k, w) for k, w in v[dl].items()]
        return moi[v]
    for e in [e for e in b.edges if e.is_boundary]:
        c = (e.verts[0].co + e.verts[1].co) / 2
        if not ((abs(c.x) < .110 and c.z > 1.44) or (abs(c.x) > .160 and c.z > 1.29)): continue
        f = e.link_faces[0]; l = next(l for l in f.loops if l.edge == e); l2 = l.link_loop_next; A, B, ua, ub = l.vert, l2.vert, l[uv].uv.copy(), l2[uv].uv.copy(); m = sum((x[uv].uv for x in f.loops), Vector((0, 0))) / len(f.loops); q = b.faces.new((B, A, trong(A), trong(B))); q.smooth = True; q.material_index = f.material_index; e.smooth = False; n += 2
        for x, t in zip(q.loops, (ub, ua, ua.lerp(m, .2), ub.lerp(m, .2))): x[uv].uv = t
    b.to_mesh(o.data); b.free(); o.data.update(); bao("gap mep ao:", n, "tam giac"); return o


def sua_trong_so():
    """Sua trong so khong nuong lai (che do 'trongso'), lam thang tren parts/giap.blend: ao trong + co ao lay tu tex/giap_nach.npz, hai duoi that lung tinh lai theo LUOI_DUOI. Vanh that lung giu nguyen."""
    o = load_part("giap")[0]; P = verts(o); cha = list(range(len(P)))
    def g_(x):
        while cha[x] != x: cha[x] = cha[cha[x]]; x = cha[x]
        return x
    for e in o.data.edges: a, b = e.vertices; cha[g_(a)] = g_(b)
    m = np.array([g_(i) for i in range(len(P))]); ao, co, du = np.zeros(len(P), bool), np.zeros(len(P), bool), {}
    for r in np.unique(m):
        k = m == r; p = P[k]; a, b = p.min(0), p.max(0)
        if b[0] > .22 and a[2] > 1.2: ao |= k
        elif b[2] > 1.52 and np.abs(p[:, 0]).min() < .05 and b[2] - a[2] > .12 and k.sum() < 120: co |= k
        elif a[2] < .86 and b[1] < -.15: kc = {t: np.linalg.norm(p[:, None] - duong_duoi(t, 200)[1][None], axis=-1).min(1).mean() for t in DUOI}; du[min(kc, key=kc.get)] = k
    X, D = P.copy(), np.zeros_like(P); c = tran_lung(P) + .0006; cg = [m == r for r in np.unique(m) if P[m == r][:, 1].min() > 0 and P[m == r][:, 2].min() > 1.44 and (m == r).sum() < 80]          # ha lung ao theo tran_lung (bo nuong truoc khi co gioi han nay), chan co ao sau gay ha theo
    for i in np.nonzero(ao & (c < 1.))[0]:
        q, n, _, _ = BVH.find_nearest(Vector(P[i])); q, n = np.array(q), np.array(n); h = (P[i] - q) @ n
        if h > c[i] + 1e-5: X[i] = q + n * c[i]; D[i] = X[i] - P[i]
    ia = np.nonzero(ao)[0]
    for k in cg:
        for i in np.nonzero(k)[0] if np.abs(D).max() > 1e-5 else []: j = ia[np.argsort(((P[ia] - P[i]) ** 2).sum(1))[:4]]; e = 1 / (np.linalg.norm(P[j] - P[i], axis=1) + .002); X[i] = P[i] + (e @ D[j] / e.sum()) * (1 - float(ss(54., 66., math.degrees(math.atan2(P[i][2] - 1.395, P[i][1] - .035)))))
    print("  ha lung ao: %d dinh, toi da %.1f mm; co gay %s" % ((np.abs(D).max(1) > 1e-5).sum(), 1000 * np.linalg.norm(D, axis=1).max(), [int(k.sum()) for k in cg])); o.data.vertices.foreach_set("co", X.astype(F4).ravel()); o.data.update(); P = X
    trong_so_nach(o, "giap", "ao", .0065, ao); trong_so_nach(o, "giap", "co", .0065, co); tt = [x.name for x in o.vertex_groups]; tt += [t for t in XD if t not in tt]; g = [x.name for x in o.vertex_groups]; A = np.c_[doc_trong_so(o, g), np.zeros((len(P), len(tt) - len(g)))]
    for t, k in du.items(): A[k] = 0; A[np.ix_(np.nonzero(k)[0], [tt.index(x) for x in XD])] = ty_duoi(P[k], t)
    c = A.max(0) > 1e-4; o.vertex_groups.clear(); ghi_trong_so(o, [t for t, x in zip(tt, c) if x], A[:, c]); print("  sua trong so: ao %d, co %d, duoi %s dinh" % (ao.sum(), co.sum(), {t: int(k.sum()) for t, k in du.items()})); o.name = o.data.name = "giap"; finish("giap", [o], 13000)


if __name__ == "__main__":
    co = lambda k: k in AR; ds = [a for a in AR if ":" in a]; chon_ = [a for a in AR if all(x in NHOM for x in a.split(","))]; chon_ = chon_[0].split(",") if chon_ else list(NHOM)
    if co("xem"):
        reset(); nguoi() if co("nguoi") else None; khac_bo([b for b in arg("bo", "").split(",") if b]); load_part("giap"); [chup([d], arg("tien", "giap_x_"), float(arg("rong", .95))) for d in ds]; [chup_can(k, the=arg("the", "goc")) for k in arg("can", "").split(",") if k]; sys.exit(0)
    reset(); nhanh = co("nhanh") or co("thap") or co("trongso"); NH = {}
    if co("trongso"): sua_trong_so(); sys.exit(0)
    for k in chon_: NH[k] = NHOM[k](nhanh) if k in ("la", "ao") else NHOM[k](); bao(k, "xong:", sum(sum(tris(o) for o in (x[0] if isinstance(x[0], list) else [x[0]])) for x in NH[k]), "tam giac thap,", sum(tris(o) for x in NH[k] for o in x[1]) // 1000, "k cao")
    nhe(NH) if not nhanh else None; TH = {k: [o for x in L for o in (x[0] if isinstance(x[0], list) else [x[0]])] for k, L in NH.items()}; CAO = [o for L in NH.values() for x in L for o in x[1]]; bao("TONG thap", sum(tris(o) for L in TH.values() for o in L), "cao %.2f trieu" % (sum(tris(o) for o in CAO) / 1e6))
    if co("thap"):
        [bpy.data.objects.remove(o) for o in CAO]; bpy.context.view_layer.update(); [vien_ao(o) for o in TH.get("ao", [])[:1]]; bao("thap sau khi gap mep:", sum(tris(o) for L in TH.values() for o in L)); kiem(TH) if not co("bokiem") else None; nguoi() if not co("khongnguoi") else None; khac_bo([b for b in arg("bo", "").split(",") if b])
        for k, L in TH.items(): mt = Nut("x" + k).xong(MAU_X[k], .55); [(o.data.materials.clear(), o.data.materials.append(mt)) for o in L]
        chup(ds, "giap_t_", float(arg("rong", .95))); [chup_can(k, the=arg("the", "goc"), tien="giap_tc_") for k in arg("can", "").split(",") if k]; sys.exit(0)
    if co("cao"):
        for L in TH.values(): [setattr(o, "hide_render", True) for o in L]
        nguoi(); khac_bo([b for b in arg("bo", "").split(",") if b]); [chup_can(k, tien="giap_c_") for k in arg("can", "nguc,quai,suon,obi,age,lung,co,nach").split(",") if k]; chup(ds, "giap_c_", float(arg("rong", .95))); sys.exit(0)
    px = int(arg("nuong", 2048)); o = nuong_bo("giap", [x for L in NH.values() for x in L], px, khu_rang=1 if co("nhanh") else 2, cage=.007, ao=12 if co("nhanh") else 24); [bpy.data.objects.remove(q) for q in CAO]; bpy.context.view_layer.update(); vien_ao(o)
    if not co("khongluu"): finish("giap", [o], 13000)
    nguoi(); khac_bo([b for b in arg("bo", "").split(",") if b]); [chup_can(k, tien="giap_n_") for k in arg("can", "").split(",") if k]; chup(ds or ["goc:f", "goc:b"], "giap_n_", float(arg("rong", .95)))
