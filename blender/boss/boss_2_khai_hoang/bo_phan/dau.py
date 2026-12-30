"""dau: mu gothic nanh thu + ham treo + mat lua + bom do cua Khai Hoang.   python chay.py bo_phan/dau.py [--nhanh: chi ban cao, khong nuong] [--tho: voxel tho] [--nho: nuong 512] [--giu: dung lai anh da nuong] [--bom: chi thu bom toc, khong luu]
He rieng cua mat na (L): x = x, y = len, z = ra truoc; goc o giua hai mat, W() dua ve the gioi."""
from kim_loai import *
from kim_loai import _vom2
from long_vai import *
from long_vai import _Gom, _tai, _O
reset(); THUBOM = "--bom" in sys.argv; NHANH, NHO = "--nhanh" in sys.argv, "--nho" in sys.argv; VOX = .0020 if "--tho" in sys.argv else .00145
GOC = np.array([0, -.66, HEAD["eye_z"]]); NGHIENG = math.radians(4.)
_R = np.array([[1, 0, 0], [0, -math.sin(NGHIENG), -math.cos(NGHIENG)], [0, math.cos(NGHIENG), -math.sin(NGHIENG)]])          # cot = truc x, y, z cua L trong the gioi
CO = .925          # co ca dau: mat na rong .34, dinh 2.76
W = lambda P: np.asarray(P, float) * CO @ _R.T + GOC
den = lambda o, f=W: deform(o, lambda P, N: f(P))


# ================================================================== 1. mat cong co ban cua mat na: z = F(x, y)
_K = np.array([  # y, nua rong, z giua, z mep sau
    (-.250, .176, .176, .040), (-.215, .162, .177, .037), (-.180, .146, .176, .030), (-.145, .134, .173, .022), (-.090, .129, .176, .010), (-.030, .149, .184, .0), (.020, .163, .192, -.015), (.060, .161, .206, -.010), (.105, .146, .204, .003), (.150, .122, .192, .030), (.200, .083, .172, .066), (.245, .043, .148, .096), (.275, .011, .130, .110)])
_y = np.linspace(-.25, .275, 200); _T = np.stack([np.interp(_y, _K[:, 0], _K[:, i]) for i in (1, 2, 3)], 1); _T = np.stack([np.convolve(np.pad(_T[:, i], 9, mode="reflect", reflect_type="odd"), np.hanning(19) / np.hanning(19).sum(), "valid") for i in range(3)], 1)
be = lambda y: np.interp(y, _y, _T[:, 0]); zg = lambda y: np.interp(y, _y, _T[:, 1]); zs = lambda y: np.interp(y, _y, _T[:, 2]); MU = lambda y: np.interp(y, [-.25, -.06, .03, .12, .27], [2.9, 2.7, 2.2, 1.9, 1.8])          # so mu mat cat: ma phang, tran khum


def F(x, y): u = np.clip(np.abs(x) / be(y), 0, .992); m = MU(y); return zs(y) + (zg(y) - zs(y)) * (1 - u ** m) ** (1 / m)


def B(x, y, n=0.):
    """Diem tren mat na tai (x, y), nang n theo phap tuyen."""
    x = float(np.clip(x, -be(y) * .985, be(y) * .985)); e = 1e-3; g = np.array([-(F(x + e, y) - F(x - e, y)) / 2 / e, -(F(x, y + e) - F(x, y - e)) / 2 / e, 1.]); g /= np.linalg.norm(g); return np.array([x, y, F(x, y)]) + g * n, g


KHE = lambda y: np.interp(y, (-.24, -.17, -.12, -.06, -.025, -.010, .03), (.050, .040, .036, .041, .042, .027, .027))          # nua rong khe toi giua mat na: tu duoi moi thu, giua hai mat, xuong toi cam
DAY = lambda x: np.interp(np.abs(x), (.030, .060, .150, .180), (-.186, -.198, -.200, -.190))          # day khoi mat na, khuat sau hai tam ma
_yx = np.linspace(-.29, .04, 100); _em = lambda y, x: (lambda q: np.convolve(np.pad(q, 6, mode="edge"), np.hanning(13) / np.hanning(13).sum(), "valid"))(np.interp(_yx, y, x))
_xi = _em((-.260, -.232, -.208, -.188, -.166, -.140, -.112, -.085, -.060, -.035), (.080, .066, .047, .031, .028, .036, .046, .045, .034, .030)); _xo = _em((-.262, -.240, -.215, -.185, -.150, -.115, -.070, -.030, .0, .03), (.212, .203, .184, .156, .133, .1235, .133, .152, .160, .164))
# hai tam ma: tam day gap nep nhu mom lon rung nhan, eo o ngang nanh, loe rong xuong duoi. u = 0 mep trong (canh khe toi) .. 1 mep ngoai
XI = lambda y: np.interp(y, _yx, _xi); XO = lambda y: np.interp(y, _yx, _xo)          # khe toi eo lai ngay duoi mat va tren la chan cam, phinh o giua; mep ngoai loe manh xuong duoi
MI = lambda x: np.interp(np.abs(x), (.040, .062, .098, .136, .164), (-.0390, -.0340, -.0230, -.0030, .0220))          # bo duoi mat = mep tren tam ma


def nep(u, y):
    """u ngang tam ma, y -> (so thu tu nep, do cao 0..1): ba nep day khong deu, ranh giua cac nep xoe ra khi xuong duoi; song nep lech ve mep trong, suon ngoai thoai, nep nay de len nep kia"""
    a = np.interp(y, (-.24, -.19, -.13, -.08, -.04), (.25, .28, .40, .56, .62)); b = np.interp(y, (-.24, -.19, -.13, -.085, -.04), (.60, .66, .80, 1.10, 1.25)); m = np.maximum(1 - b, .02); q = np.where(u < a, u / a, np.where(u < b, 1 + (u - a) / (b - a), 2 + (u - b) / m)).clip(0, 2.999); i = q.astype(int); f = q - i; d = np.array((.46, .34, .40))[i]; r = np.where(f < d, f / d, ((1 - f) / (1 - d)) ** .9); r = (np.sqrt(r * r + .012) - .11) / .896; return i, r * (1.30 - .30 * r) * np.where(i == 2, ss(.02, .16, m), 1)


def tam_ma(x, y):
    """-> z mat ngoai tam ma (da co nep), do cao nep 0..1 (1 = song, 0 = khe), khoang cach toi mep tam (duong = trong), u"""
    x = np.abs(x); a, b = XI(y), XO(y); u = (x - a) / (b - a); s_ = np.clip(u, 0, 1); i, r = nep(u + (.050 * np.sin(y * 27 + 2.2 * s_ + .9) + .020 * np.sin(y * 57 + 5 * s_)) * np.sin(np.pi * s_), y); bat = np.array((-.034, -.062, -.040))[i]; A = np.array((.0225, .0275, .0240))[i] * (.25 + .75 * ss(bat, bat - .080, y)) * (1 + .24 * np.sin(y * 41 + 2.4 * i + 1.5 * s_))
    z = .1855 - np.interp(y, (-.24, -.20, -.10), (.030, .034, .060)) * (x / np.maximum(.160, b * .94)) ** 2.6 + .024 * ss(-.12, -.245, y) - .006 * np.exp(-((y + .110) / .030) ** 2) + A * (r - .60); d = np.minimum(np.minimum(x - a, b - x), (y - mep_ma(u, r, i)) * .75); return z, r, np.minimum(d, MI(x) - y), u


def mep_ma(u, r, i): return -.206 - .032 * np.clip(u, 0, 1) - .019 * np.clip(r, 0, 1) ** 1.3 * np.array((.75, 1.15, .9))[i] - .011 * ss(.80, 1., u)


def chuan(g, v):
    """Ham an g tren luoi deu o v -> khoang cach gan dung (chia cho do doc)."""
    a, b, c = np.gradient(g, v); return g / np.maximum(np.sqrt(a * a + b * b + c * c), 1e-3)


TK_L = spline(np.array([(.070, -.130, .045), (.135, -.160, .085), (.230, -.172, .185), (.350, -.130, .330), (.425, -.010, .425), (.415, .130, .475)]), 200)          # duong tam nga trai trong he L (bam TUSK, goc lui sau 4 cm de moc tu ben ma)
TK_R = np.interp(np.linspace(0, 1, 200), [0, .15, .40, .65, .85, .95, 1], [.055, .056, .053, .040, .021, .010, .0006])


TT, TS = np.array([0, .108, .108]), np.array([.52, .42, .47])          # tam va ti le mat thu tren tran
VM = lambda x: np.interp(np.abs(x), (0, .030, .066, .100, .130, .175), (.176, .166, .146, .122, .101, .078))          # mep duoi mai mu (go cung thu hai)
CW = .015                                                              # mai mu day hon mat thu chung nay


def su_tu_tran(k):
    """Nua tren mat thu gam gu lam mai mu (doi theo _mat_thu cua kim_loai): moi tren cua thu la mai che, mat nguoi chay do ngay duoi ham no. He chuan: hoc mat y = 0, chop mui z .25."""
    C, L = k.cau, k.loc
    C((0, .080, .0), (.245, .165, .125), k=.03); C((0, -.02, .05), (.13, .12, .11), k=.03)          # tran, goc mui
    L([(0, .200, .090), (0, .080, .150), (0, -.02, .196), (0, -.080, .216)], [.044, .052, .064, .074], [.04, .044, .046, .040], k=.012)                                 # song mui
    C((.080, -.135, .150), (.088, .056, .082), (0, 16, -10), k=.012); C((.135, -.115, .095), (.075, .062, .070), (0, 25, 0), k=.016)                                    # hai mieng mom
    C((0, -.092, .200), (.080, .040, .040), (-14, 0, 0), k=.014)          # goc mui phang, nhuong cho num hai thuy
    for y, z in ((.086, .152), (.050, .168), (.012, .186), (-.026, .200)): L([(0, y - .024, z + .044), (.032, y - .008, z + .036), (.058, y + .012, z + .012), (.082, y + .040, z - .030)], [.008, .011, .012, .003], k=.003)          # nep nhan khi gam
    L([(.024, -.044, .180), (.060, .006, .182), (.115, .046, .160), (.180, .080, .116), (.250, .116, .050)], [.030, .046, .052, .046, .022], [.034, .046, .048, .042, .02], k=.016)      # go may xech du
    C((.122, -.060, .140), (.050, .050, .050), k=.014); C((.134, -.020, .150), (.058, .024, .044), (0, 0, 26), k=.010, am=True)          # hoc mat thu: hom den
    L([(.064, -.046, .146), (.104, -.050, .140), (.152, -.030, .116), (.206, .018, .074)], [.007, .013, .013, .005], k=.004)          # bong duoi mat
    for D, w in (([(.058, -.066, .200), (.098, -.082, .172), (.150, -.098, .125), (.200, -.120, .075)], .012), ([(.070, -.104, .206), (.112, -.118, .172), (.158, -.130, .122), (.198, -.150, .080)], .012), ([(.066, -.142, .214), (.108, -.156, .182), (.150, -.162, .138)], .010)): L(D, w * np.interp(np.linspace(0, 1, len(D)), (0, .3, .7, 1), (.5, 1, 1, .3)), .018, k=.004, am=True)          # ranh gam tren mom
    for D, w in (([(.196, .020, .070), (.236, .040, .050), (.275, .085, .010), (.300, .150, -.050)], .034), ([(.190, -.030, .078), (.240, -.022, .050), (.284, .020, .000), (.312, .080, -.060)], .036), ([(.182, -.078, .078), (.240, -.084, .046), (.290, -.050, -.010), (.320, .010, -.070)], .036), ([(.180, -.126, .068), (.236, -.140, .036), (.284, -.118, -.020), (.318, -.060, -.080)], .032)): L(D, w, w * .8, nor=(.6, 0, 1), vuot=True, ranh=2, sau=.16, k=.008)          # lon long ma quet ra sau


def nan_mat(v):
    k = Khoi((0, -.278, -.075), (.252, .350, .300), v); lo, hi = k.lo, k.lo + k.v * k.n; C, L3 = k.cau, k.loc

    def L(D, w, h=None, n=0., **kw):
        """duong tren mat na: D = [(x, y[, nang])]"""
        P, N = zip(*[B(d[0], d[1], n + (d[2] if len(d) > 2 else 0)) for d in D]); L3(P, w, h, nor=np.array(N), **{**dict(k=.004), **kw})

    def Q(x, y, r, n=0., kk=.003, am=False): k.cau(B(x, y, n)[0], (r,) * 3 if np.ndim(r) == 0 else r, k=kk, am=am)

    def than(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; w, a, b = be(y), zs(y), zg(y); q = np.maximum(z - a, 0) / (b - a); m = MU(y); g = ((np.abs(x) / w) ** m + q ** m + 1e-9) ** (1 / m) - 1; d = chuan(g * .1, v); return np.maximum(np.maximum(d, a - .012 - z), np.maximum(y - .274, (DAY(x) - y) * .7))
    k.ham(than, lo, hi, 0)
    # khe toi doc giua mat: tu duoi moi thu xuong het cam, day khong xuyen
    k.ham(lambda P: np.maximum(np.maximum(np.abs(P[..., 0]) - KHE(P[..., 1]).astype(F4), P[..., 1] - .026), .050 - P[..., 2]), lo, hi, .004, True)
    # khoang toi sau moi thu: mat chay nam trong nay
    L([(.0, .018), (.060, .014), (.110, .026), (.150, .050)], [.022, .026, .026, .014], .024, n=.0, k=.005, am=True)
    k.goc0 = k.d.copy(); k.c, k.s = TT, TS; su_tu_tran(k); k.khung(); xx = k.v * np.arange(k.n[0]); yy = k.lo[1] + k.v * np.arange(k.n[1]); k.d = np.minimum(k.goc0, np.maximum(k.d, (yy[None] - VM(xx)[:, None] - .008)[..., None].astype(F4)))          # phan tran thu nam khuat duoi mai mu thi bo
    k.ham(lambda P: np.maximum(than(P) - CW * ss(.276, .20, P[..., 1]), (VM(P[..., 0]) - P[..., 1]) * .8), lo, hi, .002)          # mai mu: tam day de len tran thu
    # hoc mat nguoi: khe sau xech len ngoai duoi moi thu
    L([(.024, -.014), (.056, -.009), (.096, .004), (.134, .025), (.163, .047)], [.006, .0150, .0180, .0145, .004], .050, n=-.002, k=.004, am=True)
    # nen lom tren mai mu
    L([(.0, .226), (.040, .211), (.084, .180), (.126, .126), (.150, .092)], [.010, .014, .015, .014, .009], .0060, n=CW + .001, k=.003, am=True)
    k.nen = k.d.copy()          # tu day tro di la hoa tiet noi -> vang
    # ---- moi tren cua thu: thanh cong day, hai ben vat len theo khe mat; rang
    L([(0, .0580, .034), (.030, .0565, .034), (.058, .0510, .030), (.080, .0430, .023), (.094, .0350, .015)], [.0140, .0142, .0138, .0120, .0060], [.0165, .0168, .0160, .0130, .0070], k=.003); L([(.076, .0400, .014), (.105, .0400, .011), (.136, .0540, .006), (.166, .0730, -.003)], [.0070, .0080, .0070, .003], [.0110, .0125, .0110, .005], k=.003)
    # cung thu hai om num hai thuy giua tran, hai canh doc thang nhu mai nha
    L([(0, .1590, .034), (.018, .1530, .034), (.045, .1270, .030), (.075, .1000, .023), (.108, .0790, .014), (.146, .0660, .004)], [.0088, .0092, .0092, .0088, .0078, .003], [.0130, .0135, .0135, .0125, .0100, .005], k=.003, ranh=1, sau=.2)
    L([(0, .1300, .020), (0, .0850, .022)], [.0330, .0420], .016, k=.005, am=True)          # hom toi quanh num
    L([(.0150, .0700, .020), (.0172, .0880, .027), (.0150, .1080, .027), (.0105, .1260, .024), (.0050, .1400, .019)], [.0095, .0150, .0142, .0098, .002], [.0110, .0170, .0165, .0120, .003], k=.0012); L([(.0400, .1080, .020), (.0500, .0880, .019), (.0560, .0720, .016)], [.003, .0070, .003], .0095, k=.002); Q(.0760, .0730, .0072, .016); Q(.0950, .0620, .0055, .010)          # num hai thuy, giot hai ben, hat
    # ---- vanh ngoai cua mai mu
    ys = np.linspace(.268, .070, 12); co = lambda y: CW * float(ss(.276, .20, y)); L([(be(y) - .0040, y, co(y)) for y in ys], np.interp(ys, [.05, .2, .27], [.0105, .0092, .0070]), .013, n=.001, ranh=2, sau=.16)
    # hoa bon la duc thung trong vong tron, giua cac vong la hat
    yr = lambda x: float(np.interp(-x, -be(np.linspace(.10, .27, 60)), np.linspace(.10, .27, 60))); HB = [(x, (float(VM(x)) + .0405 + yr(x) - .004) / 2, r) for x, r in ((.0200, .0118), (.0440, .0104), (.0660, .0082))]; CX = []

    def tiep(x, y, n):          # khung tiep tuyen: tam, ngang, len, phap tuyen
        p, q = B(x, y, n); a = np.cross((0, 1, 0), q); a /= np.linalg.norm(a); return p, a, np.cross(q, a), q
    for i, (x, y, r) in enumerate(HB):
        p, e1, e2, q = tiep(x, y, CW - .0035); CX.append(p); t = np.linspace(0, 2 * np.pi, 25)[:, None]; L3(p + (e1 * np.cos(t) + e2 * np.sin(t)) * (r - .0022) + q * .0030, .0025, .0052, nor=q, k=.0010)
        for j in range(4): t = j * math.pi / 2 + .6; k.cau(p + (e1 * math.cos(t) + e2 * math.sin(t)) * r * .43 + q * .0008, (r * .33,) * 3, k=.0008, am=True)
        k.cau(p, (r * .2,) * 3, k=.001)
    for p0, p1 in zip(CX, CX[1:]): m = (p0 + p1) / 2; u = p1 - p0; u /= np.linalg.norm(u); q = np.cross(u, (0, 0, 1)); q /= np.linalg.norm(q); [k.cau(m + q * f * .0085 + (0, 0, .002), (.0034,) * 3, k=.0015) for f in (1, -1)]
    # ---- song giua, chop thap nhon
    L([(0, .268, .004), (0, .235, .016), (0, .205, .024), (0, .178, .024)], [.0060, .0080, .0100, .0060], [.012, .015, .018, .014], ranh=1, sau=.3, nhon=1.)
    z0 = float(zg(.268)) - .004; C((0, .277, z0), (.0125, .0085, .0120), k=.004); C((0, .287, z0), (.0060, .0070, .0060), k=.003)          # num nho o dinh
    y = .128; p, g = B(be(y) - .004, y, CW); C(p + (.002, .002, 0), (.0115, .0115, .0140), k=.004); C(p + (.007, .004, .004), (.0055,) * 3, k=.002)          # num vai
    # ---- hai go cung tren mai mu, ranh vom nhon o giua
    vm = lambda x, d: (x + d * .30 * min(x / .03, 1), float(VM(x)) + d)
    L([(*vm(x, .0385), CW + n) for x, n in ((0, .008), (.030, .007), (.062, .005), (.088, .003), (.106, -.002))], [.0062, .0064, .0062, .0056, .003], [.010, .0105, .010, .009, .005], ranh=1, sau=.35)
    L([(*vm(x, .0045), CW + n) for x, n in ((0, .008), (.030, .008), (.066, .007), (.100, .005), (.126, .002), (.150, -.002))], [.0098, .0100, .0100, .0096, .0088, .005], [.016, .017, .016, .015, .012, .006], ranh=2, sau=.30)
    for x in np.linspace(.0125, .104, 8): X, Y = vm(x, .0205); p, e1, e2, q = tiep(X, Y, CW + .0005); a = math.radians(np.interp(x, (0, .03, .12), (88, 74, 58))); c = e1 * math.cos(a) + e2 * math.sin(a); L3([p - c * .0085, p - c * .001, p + c * .0100], [.0036, .0040, .0004], .0065, nor=q, k=.001, am=True, n=24)
    Q(0, .185, (.0110, .0135, .010), CW + .014)
    L3([B(.147, float(VM(.147)) + .003, CW)[0], (float(be(.092)) + CW * .9, .0925, .070), (float(be(.092)) + CW, .0925, .030), (float(be(.092)) + CW, .0930, -.004)], [.0080, .0085, .0085, .0080], .0090, nor=(1, 0, 0), k=.003, ranh=2, sau=.3)
    # ---- song mui nguoi: chim sau trong khe toi, chi thoang thay
    L([(0, .012, -.052), (0, -.018, -.040), (0, -.044, -.036), (0, -.060, -.046)], [.0080, .0100, .0125, .0060], [.012, .012, .012, .006], k=.006)
    # ---- giap ma: go go ma duoi mat, bon nep gap day xep canh nhau nhu mom lon rung nhan, loe rong xuong duoi, ngon nhon thap cao khong deu
    L([(.0325, -.0415, .002), (.062, -.0340, .010), (.098, -.0230, .012), (.136, -.0030, .010), (.164, .0220, .003)], [.0055, .0085, .0095, .0085, .004], .0150, k=.004)
    k.ham(lambda P: (lambda z, r, d, u: np.maximum(np.maximum(np.maximum(chuan((P[..., 2] - z) * 1., v), z - .055 - P[..., 2]), -d), (P[..., 0] - XO(P[..., 1]) + .42 * (z - .006 - P[..., 2])) * .92 * (P[..., 1] > -.16) - 1. * (P[..., 1] <= -.16)))(*tam_ma(P[..., 0], P[..., 1])), (.02, -.278, .03), (.248, .03, .252), .004)
    def vien(D, w, h, n=0.):          # duong tren mat tam ma
        D = np.array(D); z = tam_ma(D[:, 0], D[:, 1])[0]; L3(np.c_[D, z + n], w, h, k=.0018)
    yy = np.linspace(-.040, -.206, 20); vien(np.c_[XI(yy) + .0032, yy], np.interp(yy, (-.2, -.15, -.04), (.0062, .0058, .0046)), .0090, .001); yy = np.linspace(-.016, -.240, 16); vien(np.c_[XO(yy) - .0032, yy], np.interp(yy, (-.23, -.12), (.0060, .0046)), .0085, .001)          # vien sang mep trong, mep ngoai
    u = np.linspace(.015, .985, 90); i, r = nep(u, np.full(90, -.225)); yb = mep_ma(u, r, i) + .0038; xb = XI(yb) + u * (XO(yb) - XI(yb)); L3(np.c_[xb, yb, tam_ma(xb, yb + .002)[0] - .001], .0036, .0070, k=.0018, tho=True)          # vien duoi rang cua
    # ---- mat ben: cuon tai, vien sau co dinh tan
    a = np.radians(np.linspace(-150, 330, 26)); r = np.linspace(.030, .008, 26); L3(np.stack([.157 + .008 * np.linspace(0, 1, 26), .022 + r * np.sin(a), .030 + r * np.cos(a)], 1), np.linspace(.0085, .0045, 26), .0095, nor=(1, 0, 0), k=.003, ranh=1, sau=.3); C((.169, .022, .030), (.0085,) * 3, k=.002)
    yb = np.linspace(.235, -.205, 14); L3([(float(be(y)) - .002, y, float(zs(y)) + .006) for y in yb], .0085, .0065, nor=(1, 0, 0), k=.003, ranh=1, sau=.3)
    for y in np.linspace(.200, .070, 6): C((float(be(y)) - .001, y, float(zs(y)) + .026), (.0042, .0050, .0050), k=.002)
    # ---- khau vang om goc nga: hai vong + canh la bau sat than nga
    T = np.gradient(TK_L, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    for i, R_, r in ((33, .0590, .0100), (43, .0590, .0062)):
        c, t = TK_L[i], T[i]
        def vong(P, c=c, t=t, R_=R_, r=r): q = P - c.astype(F4); s = q @ t.astype(F4); e = np.sqrt(np.maximum((q * q).sum(-1) - s * s, 0)); return np.sqrt((e - R_) ** 2 + s * s) - r
        k.ham(vong, c - .085, c + .085, .004)
    c, t = TK_L[33], T[33]; k.ham(lambda P: np.maximum(np.linalg.norm(P - c.astype(F4) - ((P - c.astype(F4)) @ t.astype(F4))[..., None] * t.astype(F4), axis=-1) - .058, np.abs((P - c.astype(F4)) @ t.astype(F4)) - .016), c - .085, c + .085, .003); u = np.cross(t, (0, 1, 0)); u /= np.linalg.norm(u); w = np.cross(t, u)
    for j in range(8):
        a = j * math.pi / 4 + .2; e = lambda f: u * math.cos(f) + w * math.sin(f); L3([TK_L[i] + e(a) * (TK_R[i] + d) for i, d in ((41, .004), (48, .0060), (55, .0055), (63, .0015))], [.0160, .0200, .0135, .0010], [.0060, .0065, .0058, .0025], nor=e(a), k=.002, ranh=2, sau=.22)
        C(TK_L[38] + e(a + .39) * .0610, (.0055,) * 3, k=.002); C(TK_L[38] + e(a) * .0610, (.0035,) * 3, k=.002)
    return k


def lay3(k, A, P):
    """Lay mau tuyen tinh truong A (luoi cua k) tai P (x lay gia tri tuyet doi)."""
    q = np.abs(P) * (1, 0, 0) + P * (0, 1, 1); q = ((q - k.lo) / k.v).clip(0, np.array(A.shape) - 1.001); i = q.astype(int); f = q - i; r = 0
    for c in range(8): o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1]); j = i + o; r = r + A[j[:, 0], j[:, 1], j[:, 2]] * np.prod(np.where(o, f, 1 - f), 1)
    return r


# ================================================================== 2. vet seo chem doc mat trai, rach qua go may va moi thu
SEO = spline(np.array([(.030, .192), (.047, .150), (.066, .100), (.077, .052), (.093, .010), (.101, -.045), (.113, -.105), (.111, -.135)]), 160) + np.stack([.0009 * np.sin(np.arange(160) * .31) + .0006 * np.sin(np.arange(160) * .83), np.zeros(160)], 1)


def seo_do(P):
    """-> khoang cach ngang toi vet seo / be rong, vi tri doc 0..1"""
    d, s = bien(P[:, :2], SEO, kin=False); t = s / np.linalg.norm(np.diff(SEO, axis=0), axis=1).sum(); w = .0074 * np.sqrt(np.clip(1 - (2 * t - 1) ** 2, 0, 1)) * (1 + .13 * np.sin(t * 37) + .07 * np.sin(t * 83)) + 1e-5; return d / w, t


def chem(o, Z):
    """Z: do cao day vet chem doc theo vet (mang), tinh tu ban high"""
    P = verts(o); i = np.nonzero((P[:, 0] > .01) & (np.abs(P[:, 1]) < .22))[0]; r, t = seo_do(P[i]); zc = np.interp(t, np.linspace(0, 1, len(Z)), Z); z = P[i, 2]; m = (r < 1) & (z > zc); h = np.where(m, -(z - zc) * (1 - r ** 1.6), 0); lip = .0022 * np.exp(-((r - 1.35) / .38) ** 2) * (z > zc + .002); P[i, 2] += h + lip; g = np.zeros(len(P)); g[i] = (z > zc - .003) * np.exp(-(r / .72) ** 4); q = np.zeros(len(P)); q[i] = (z > zc) * np.exp(-((r - 1.04) / .17) ** 2) * (np.sin(np.pi * t.clip(0, 1)) ** .4) * ss(-.35, .25, fbm(P[i], 55, 2, seed=61))
    o.data.vertices.foreach_set("co", P.astype(np.float32).ravel()); o.data.update(); return g, q


# ================================================================== 3. ham treo: rieng, theo xuong jaw
def nan_ham(v):
    k = Khoi((0, -.350, -.02), (.090, -.085, .285), v); C, L3 = k.cau, k.loc
    L3([(.066, -.112, .020), (.069, -.165, .070), (.063, -.205, .130), (.043, -.224, .180), (.018, -.231, .198), (0, -.232, .200)], [.0135, .0150, .0165, .0190, .0215, .0225], [.0075, .0075, .0080, .0095, .0110, .0115], nor=[(1, 0, .1), (1, 0, .3), (1, 0, .8), (.6, 0, 1), (.2, 0, 1), (0, 0, 1)], k=.004)          # xuong ham dep hinh chu U
    k.nen = k.d.copy(); N6 = [(1, 0, .1), (1, 0, .3), (1, 0, .8), (.6, 0, 1), (.2, 0, 1), (0, 0, 1)]
    for dy, w in ((.0135, .0046), (-.0150, .0050)): L3([(.072, -.112 + dy * .7, .020), (.076, -.165 + dy * .8, .072), (.071, -.205 + dy, .136), (.049, -.224 + dy, .190), (.020, -.231 + dy, .2095), (0, -.232 + dy, .2115)], w, .0050, nor=N6, k=.002)
    C((0, -.236, .206), (.0230, .0250, .0135), k=.005); L3([(0, -.225, .214), (0, -.245, .216), (0, -.262, .212)], [.0200, .0150, .0050], [.0110, .0100, .005], k=.004, ranh=1, sau=.3, nhon=1., n=40)          # la chan cam nhon
    # hoa huệ (fleur-de-lis) chia len giua mieng: mui giua cao, hai canh cuon
    L3([(0, -.222, .216), (0, -.190, .222), (0, -.160, .220), (0, -.136, .212)], [.0085, .0120, .0082, .0008], [.0085, .0100, .0070, .002], k=.003, ranh=1, sau=.3, nhon=1., n=44)
    L3([(.006, -.224, .216), (.017, -.196, .218), (.031, -.184, .208), (.037, -.166, .202), (.034, -.150, .200)], [.0060, .0080, .0076, .0060, .0010], [.0070, .0080, .0075, .0055, .002], k=.003, ranh=1, sau=.25, n=44)
    a = np.radians(np.linspace(110, -330, 24)); r = np.linspace(.0200, .0060, 24); L3(np.stack([.0430 + r * np.cos(a), -.2290 + r * np.sin(a), .2015 + .010 * np.linspace(0, 1, 24) - .20 * (r * np.cos(a))], 1), np.linspace(.0080, .0042, 24), .0080, k=.002, nor=(.35, 0, 1), ranh=1, sau=.2); C((.0430, -.2290, .2125), (.0068,) * 3, k=.002); L3([(.012, -.236, .214), (.030, -.214, .216), (.052, -.208, .211), (.072, -.222, .200), (.080, -.240, .192)], [.0060, .0092, .0095, .0080, .0012], [.0070, .0090, .0090, .0075, .002], k=.003, ranh=1, sau=.25, nor=(.35, 0, 1))          # cuon xoan hai ben cam
    for x, y, z, l, w in ((.0540, -.206, .168, .034, .0062), (.0655, -.190, .128, .030, .0060), (.0700, -.168, .090, .024, .0054)): L3([(x, y, z), (x - .001, y + l * .55, z + .002), (x - .005, y + l, z)], [w, w * .85, w * .10], w, k=.002, n=30)          # rang duoi
    for x, y, z in ((.0745, -.140, .048), (.0760, -.178, .092)): C((x, y, z), (.0045,) * 3, k=.0015)
    k.ham(lambda P: np.sqrt((np.sqrt((P[..., 1] + .247) ** 2 + (P[..., 2] - .224) ** 2) - .0085) ** 2 + P[..., 0] ** 2) - .0036, k.lo, k.lo + k.v * k.n, .002)          # khuyen giu vong thep
    return k


def vong_thep(n):
    """cum thep dac cu mon treo duoi cam (he L): khoi hop tron canh (cau lap phuong, moi canh n o), hep dan xuong duoi, mat truoc lom nhe"""
    a = np.tan(np.linspace(-1, 1, n + 1) * np.pi / 4); u, w = np.meshgrid(a, a, indexing="ij"); V, F_ = [], []; e = 5.
    for ax in range(3):
        for f in (1, -1): k0 = len(V) * (n + 1) ** 2; q = np.zeros((n + 1, n + 1, 3)); q[..., ax] = f; q[..., (ax + 1) % 3] = u * f; q[..., (ax + 2) % 3] = w; V.append(q.reshape(-1, 3)); F_ += [(k0 + i * (n + 1) + j, k0 + (i + 1) * (n + 1) + j, k0 + (i + 1) * (n + 1) + j + 1, k0 + i * (n + 1) + j + 1) for i in range(n) for j in range(n)]
    P = np.concatenate(V); P = P / (np.abs(P) ** e).sum(1, keepdims=True) ** (1 / e); _, i0, iv = np.unique(P.round(6), axis=0, return_index=True, return_inverse=True); x, y, z = P[i0].T; x = x * (1 + .14 * y) * .0480; k = 1 - .22 * np.exp(-((x / .026) ** 4 + ((y * .030 + .002) / .015) ** 4)) * (z > 0); return np.stack([x, y * .0300 * (1 - .10 * (x / .048) ** 2) - .2790, .224 + z * .0190 * k], 1), np.ravel(iv)[np.array(F_)]


# ================================================================== 4. nga, mat chay, mu trum toi
def nga_cao(mat, m=620, n=240):
    """Nga trai ban high (the gioi): vong lon gan goc, soi doc, nut; thuoc tinh 'nga' = (doc 0..1, nut, vong)"""
    t = np.linspace(0, 1, m); C = np.stack([np.interp(t, np.linspace(0, 1, 200), TK_L[:, i]) for i in range(3)], 1); r = np.interp(t, np.linspace(0, 1, 200), TK_R); C = W(C); T_, N, B_ = frames(C); a = np.linspace(0, 2 * np.pi, n, False); L = t * dai_duong(C); u = np.stack([np.broadcast_to(np.cos(a), (m, n)) * .055, np.broadcast_to(np.sin(a), (m, n)) * .055, np.broadcast_to(L[:, None], (m, n))], -1).reshape(-1, 3)
    vg = ss(.62, .12, u[:, 2] / L[-1]); w1 = fbm(u * (1, 1, 1), 9, 3, seed=2); vong_ = np.sin((u[:, 2] + .012 * w1) * 2 * np.pi / .021 + 1.5 * fbm(u * (1, 1, 3), 14, 2, seed=8)); vong_ = np.abs(vong_) ** .6 * np.sign(vong_); soi = fbm(u * (60, 60, 5.), 1., 4, seed=5); nut = np.zeros(len(u)); al = np.arctan2(u[:, 1], u[:, 0])
    for a0, l0, dl, b_ in ((1.1, .150, .070, .0008), (3.7, .175, .055, .0007), (5.2, .140, .045, .0006)): v_ = (u[:, 2] - l0) / dl; da = (al - a0 - .10 * np.sin(v_ * 5 + a0) - .05 * np.sin(v_ * 13) + np.pi) % (2 * np.pi) - np.pi; nut = np.maximum(nut, np.exp(-(da * .053 / b_) ** 2) * ss(0, .18, v_) * ss(1, .6, v_))          # vet nut manh nhu soi toc, chi o gan goc
    me = (1 - 2 * np.abs(cells(u * (1, 1, .35), 60, 3)[0] - .5)) 
    h = .0004 * vg * vong_ * (.55 + .45 * fbm(u, 13, 2, seed=77)) + .0013 * soi - .0007 * nut + .0022 * fbm(u, 11, 3, seed=21); h *= np.repeat(np.clip(r / .03, .12, 1), n); X = C[:, None] + (N[:, None] * np.cos(a)[None, :, None] + B_[:, None] * np.sin(a)[None, :, None]) * (r[:, None, None] * (1 + .05 * np.cos(2 * a + .5))[None, :, None] + h.reshape(m, n, 1))
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij"); q = (j + 1) % n; f = np.stack([i * n + j, i * n + q, (i + 1) * n + q, (i + 1) * n + j], -1).reshape(-1, 4); o = luoi("nga_high", X.reshape(-1, 3), f, mat); paint(o, "nga", np.stack([u[:, 2] / L[-1], nut, .5 + .5 * vong_ * vg], 1)); paint(o, "soi", (.5 + .75 * fbm(u * (52, 52, 3.2), 1., 5, .6, seed=55)).clip(0, 1)); return mon(o, 2.5, 9, 1., 1.)


def nga_thap(m=22, n=14):
    """ban low co san UV theo mat khai trien (khong gian), hop lai o ngon"""
    s = np.r_[np.linspace(.13, .80, m - 7), np.linspace(.84, 1, 7)]; C = np.stack([np.interp(s, np.linspace(0, 1, 200), TK_L[:, i]) for i in range(3)], 1); r = np.interp(s, np.linspace(0, 1, 200), TK_R); D = np.stack([np.interp(np.linspace(0, 1, 620), np.linspace(0, 1, 200), TK_L[:, i]) for i in range(3)], 1); T_, N, B_ = frames(W(D)); q = np.minimum((s * 619).astype(int), 619); N, B_ = N[q], B_[q]; C = W(C); a = np.linspace(0, 2 * np.pi, n, False); lech = 2.2; a = a + lech
    X = C[:, None] + (N[:, None] * np.cos(a)[None, :, None] + B_[:, None] * np.sin(a)[None, :, None]) * (r[:, None] * (1 + .05 * np.cos(2 * a + .5)))[..., None] * 1.01; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; f, uv = [], []; U_ = lambda i, j: ((j / n - .5) * 2 * np.pi * r[i], L[i])
    for i in range(m - 1):
        for j in range(n): k = (j + 1) % n; f.append((i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j)); uv += [U_(i, j), U_(i, j + 1), U_(i + 1, j + 1), U_(i + 1, j)]
    c = m * n; v = np.vstack([X.reshape(-1, 3), C[-1] + (C[-1] - C[-2]) * .15])
    for j in range(n): f.append(((m - 1) * n + j, (m - 1) * n + (j + 1) % n, c)); uv += [U_(m - 1, j), U_(m - 1, j + 1), (0, L[-1] + .002)]
    return mesh("nga_low", v, f, uv=uv)


MTS = np.array([(.0400, -.0105), (.0600, -.0060), (.0960, .0060), (.1320, .0260), (.1580, .0440)]); MT = np.array([(.0350, -.0118), (.0520, -.0080), (.0740, -.0018), (.0960, .0062), (.1160, .0160)])          # duong giua khe mat; phan co con nguoi chay


def mat_chay(f, m, n):
    """thau kinh hinh hanh nhan chay do, nam lui trong hoc mat"""
    D = spline(MT, m); u = np.linspace(0, 1, m); u = (1 - np.cos(u * np.pi)) / 2 * .6 + u * .4; D = np.stack([np.interp(u, np.linspace(0, 1, m), D[:, i]) for i in (0, 1)], 1); hh = .0145 * np.interp(u, [0, .08, .22, .42, .72, 1], [.02, .42, .82, 1., .62, .03]); g = np.gradient(D, axis=0); g /= np.linalg.norm(g, axis=1)[:, None]; v = np.linspace(-1, 1, n); X = np.zeros((m, n, 3))
    for i in range(m):
        for j in range(n): x, y = D[i] + np.array([-g[i, 1], g[i, 0]]) * hh[i] * v[j]; X[i, j] = (x, y, F(x, y) - .021 + .007 * (1 - v[j] ** 2) * min(hh[i] / .008, 1))
    X = X[:, ::-1] if f < 0 else X; X[..., 0] *= f; e = (1 - (np.linspace(-1, 1, n)[None]) ** 2) ** 1.5 * np.interp(u, [0, .10, .30, .55, .80, 1], [.30, .85, 1., .66, .36, .14])[:, None]; return W(X), e


def thuan(o):
    """mat luoi quay ra truoc (-Y)"""
    if normals(o)[:, 1].mean() > 0: o.data.flip_normals()
    return o


def mu_trum():
    """dau va co toi mau sau mat na: khong bao gio ho nhin xuyen"""
    o = [ellipsoid("m1", (0, -.47, 2.55), (.148, .20, .205), seg=48), tube("m2", spline([(0, -.52, 2.46), (0, -.42, 2.36), (0, -.28, 2.25), (0, -.14, 2.16)], 14), np.stack([np.interp(np.linspace(0, 1, 14), [0, .4, 1], [.105, .120, .190]), np.interp(np.linspace(0, 1, 14), [0, .4, 1], [.085, .110, .160])], 1), 40)]; return o


def fn_mu(P, N): d = np.abs(np.sin((P[:, 1] * 26 + P[:, 2] * 34) + 3 * fbm(P, 5, 2, seed=3))) ** .7; return P + N * (.006 * d + .004 * fbm(P, 24, 3, seed=5))[:, None]


# ================================================================== 5. vat lieu ban cao
def tiep(m):
    """mo lai cay nut cua mot vat lieu da xong de chen them lop"""
    n = Nut.__new__(Nut); n.m = m; n.t = m.node_tree; n.co = next(x for x in n.t.nodes if x.type == "TEX_COORD").outputs["Object"]; n.p = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED"); n.v = lambda s: n.p.inputs[s].links[0].from_socket if n.p.inputs[s].is_linked else n.p.inputs[s].default_value; return n


def them_mat(m):
    """lop rieng cua mat na: 'toi' = hoc mieng va hoc mat den, 'seo' = (day vet chem, mep thep sang), 'lua' = anh do hat ra tu mat, 'nga_' = rang nga, 'sat_' = nen sat"""
    n = tiep(m); c, r, k = n.v("Base Color"), n.v("Roughness"), n.v("Metallic"); s = n.add("ShaderNodeSeparateColor"); n.put(s.inputs[0], n.attr_color("seo")); q = n.add("ShaderNodeSeparateColor"); n.put(q.inputs[0], n.attr_color("phu")); u = n.noise(60, 5, .65)
    g = n.mix(srgb("#8A7452"), srgb("#D9C8A0"), n.ramp(u, (.35, 0), (.62, 1))); c = n.mix(c, srgb("#E6D09A"), n.math("MULTIPLY", s.outputs[2], n.ramp(u, (.30, .30), (.62, .62)))); c = n.mix(c, g, q.outputs[1]); r = n.mix(r, .42, q.outputs[1]); k = n.mix(k, 0., q.outputs[1])
    c = n.mix(c, n.mix(srgb("#5C564C"), srgb("#B5A98F"), u), n.math("MULTIPLY", s.outputs[1], .95)); r = n.mix(r, .48, s.outputs[1]); k = n.mix(k, .95, s.outputs[1]); c = n.mix(c, n.mix(srgb("#0C0706"), srgb("#2A1712"), u), s.outputs[0]); r = n.mix(r, .85, s.outputs[0]); k = n.mix(k, 0., s.outputs[0])
    c = n.mix(c, srgb("#040303"), q.outputs[0]); r = n.mix(r, .95, q.outputs[0]); k = n.mix(k, 0., q.outputs[0]); f = n.math("MULTIPLY", q.outputs[2], n.ramp(n.noise(26, 4, .6), (.25, .45), (.7, 1.)))
    n.put(n.p.inputs["Base Color"], c); n.put(n.p.inputs["Roughness"], r); n.put(n.p.inputs["Metallic"], k); n.put(n.p.inputs["Emission Color"], n.mix((0, 0, 0), (.075, .0022, .0007), f)); return m


def sat_nham(m, r):
    """giu do nham cua vat lieu khong duoi r (thep mon cu, khong bong nhu kinh)"""
    n = tiep(m); n.put(n.p.inputs["Roughness"], n.math("MAXIMUM", n.v("Roughness"), r)); return m


def vl_nga():
    n = Nut("Nga"); s = n.add("ShaderNodeSeparateColor"); n.put(s.inputs[0], n.attr_color("nga")); t, nu, v = s.outputs; q = n.add("ShaderNodeSeparateColor"); n.put(q.inputs[0], n.attr_color("mon")); a, b, d = n.noise(9, 5, .6, .5), n.noise(48, 6, .65, .3), n.attr("soi")
    c = n.mix(srgb("#A8936A"), srgb("#E4D6B0"), n.ramp(n.mix(n.mix(a, b, .4), d, .55), (.30, 0), (.66, 1))); c = n.mix(c, srgb("#6F5836"), n.math("MULTIPLY", n.ramp(n.mix(d, b, .35), (.50, 1), (.36, 0)) if 0 else n.ramp(n.mix(d, b, .35), (.28, 1), (.46, 0)), .60)); k = n.math("ADD", t, n.math("MULTIPLY", n.math("SUBTRACT", n.mix(a, d, .5), .5), .30))
    c = n.mix(c, srgb("#6E5532"), n.ramp(k, (.24, .92), (.52, 0))); c = n.mix(c, srgb("#1E130B"), n.ramp(k, (.14, .85), (.34, 0))); c = n.mix(c, srgb("#6B5433"), n.math("MULTIPLY", n.math("SUBTRACT", 1., v), n.ramp(t, (.2, .09), (.62, 0)))); c = n.mix(c, srgb("#58452F"), n.math("MULTIPLY", n.ramp(t, (.84, 0), (.99, 1)), .65))
    c = n.mix(c, srgb("#EDE2C2"), n.math("MULTIPLY", q.outputs[0], .45)); c = n.mix(c, srgb("#2A1C10"), n.math("MULTIPLY", q.outputs[1], .75)); c = n.mix(c, srgb("#3B2C18"), n.math("MULTIPLY", nu, .80)); r = n.mix(n.ramp(b, (.3, .36), (.7, .55)), .78, n.math("MAXIMUM", nu, n.ramp(k, (.14, 1.), (.40, 0)))); return n.xong(c, r, 0., n.mix(b, n.noise(170, 3), .5), .14, .001)


def vl_mat():
    n = Nut("MatChay"); e = n.attr("chay"); u = n.noise(95, 4, .6, 1.2); e = n.math("ADD", e, n.math("MULTIPLY", n.math("SUBTRACT", u, .5), .75)); m = n.xong((.01, .002, .001), .6, 0.); p = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED"); n.put(p.inputs["Emission Color"], n.ramp(e, (.06, (.04, .0006, .0)), (.30, (.30, .004, .002)), (.58, (.62, .018, .007)), (.84, (.80, .10, .045)), (1., (.95, .36, .23)))); return m


# ================================================================== 6. cong cu luoi, dung ban cao
def bo_mat(o, xoa):
    """xoa cac mat co xoa(tam mat, phap tuyen) = True"""
    b = bmesh.new(); b.from_mesh(o.data); b.faces.ensure_lookup_table(); C = np.array([f.calc_center_median() for f in b.faces]); N = np.array([f.normal for f in b.faces]); m = xoa(C, N); bmesh.ops.delete(b, geom=[b.faces[i] for i in np.nonzero(m)[0]], context="FACES"); b.to_mesh(o.data); b.free(); return o


def bo_vun(o, k=60):
    """bo cac manh roi nho hon k mat"""
    b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); seen = set(); bo = []
    for v in b.verts:
        if v.index in seen: continue
        st, nhom = [v], [v]; seen.add(v.index)
        while st:
            for e in st.pop().link_edges:
                for w in e.verts:
                    if w.index not in seen: seen.add(w.index); st.append(w); nhom.append(w)
        if len(nhom) < k: bo += nhom
    bmesh.ops.delete(b, geom=bo, context="VERTS"); b.to_mesh(o.data); b.free(); return o


def bo_canh(o):
    """bo canh va dinh khong co mat"""
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.delete(b, geom=[e for e in b.edges if not e.link_faces], context="EDGES"); bmesh.ops.delete(b, geom=[v for v in b.verts if not v.link_faces], context="VERTS"); b.to_mesh(o.data); b.free(); return o


def tron_mep(o, lap=10):
    """bo mat treo o mep ho roi lam tron duong mep: het rang cua bac thang"""
    b = bmesh.new(); b.from_mesh(o.data)
    for _ in range(4):
        x = [f for f in b.faces if sum(e.is_boundary for e in f.edges) >= len(f.edges) - 1]
        if not x: break
        bmesh.ops.delete(b, geom=x, context="FACES")
    for _ in range(lap):
        m = {}
        for v in b.verts:
            n = [e.other_vert(v).co for e in v.link_edges if e.is_boundary]
            if len(n) == 2: m[v] = v.co * .4 + (n[0] + n[1]) * .3
        for v, c in m.items(): v.co = c
    bmesh.ops.delete(b, geom=[v for v in b.verts if not v.link_faces], context="VERTS"); b.to_mesh(o.data); b.free(); return o


def tach(o, giu, ten):
    q = copy(o, ten); b = bmesh.new(); b.from_mesh(q.data); l = b.verts.layers.int["phan"]; bmesh.ops.delete(b, geom=[v for v in b.verts if v[l] not in giu], context="VERTS"); b.to_mesh(q.data); b.free(); q.data.attributes.remove(q.data.attributes["phan"]); return q


if THUBOM:          # chi thu bom: nap lai mat na da nuong, bo bom cu
    OB = load_part("dau"); [bpy.data.objects.remove(o) for o in OB if o.name.startswith("dau_bom")]; OB = [o for o in bpy.context.scene.objects if o.name.startswith("dau_")]; [bpy.data.materials.remove(m) for m in list(bpy.data.materials) if m.name.startswith("MB_dau_bom")]
else:
    print("bat dau"); t0 = time.time(); K = nan_mat(VOX); print("nan mat na %.0fs" % (time.time() - t0), K.n); v_, q_ = K.mang(); MH = luoi("mat_high", v_, q_)
    S = SEO[np.linspace(0, 159, 80).astype(int)]; P = verts(MH); Z = np.array([P[(np.abs(P[:, 0] - x) < .004) & (np.abs(P[:, 1] - y) < .004), 2].max() for x, y in S]); Z = np.convolve(np.pad(Z, 12, mode="edge"), np.hanning(25) / np.hanning(25).sum(), "valid") - .0085
    _d0, _d1, _P = K.goc0, K.nen, P; h1 = lay3(K, K.nen, P); h0 = lay3(K, K.goc0, P); g_seo, q_seo = chem(MH, Z); P = verts(MH)
    deform(MH, lambda P, N: P + N * (.0011 * fbm(P, 17, 3, seed=3) + .0010 * bua(P, 46, 4) + .0006 * fbm(P, 90, 2, seed=6))[:, None] + .0022 * np.stack([fbm(P, 5.5, 2, seed=i) for i in (31, 32, 33)], 1) + np.array([.0030, 0, 0]) * (np.exp(-((P[:, 1] - .085) / .035) ** 2) * ss(.17, .22, P[:, 2]) * ss(.06, .03, np.abs(P[:, 0])))[:, None])          # mop meo nhe; song mui bi gay lech
    hv, sg = vet_chem(verts(MH), normals(MH), 34, (.02, .07), .0016, 7); deform(MH, lambda P, N: P + N * (hv * .0022)[:, None])
    x, y, z = np.abs(_P[:, 0]), _P[:, 1], _P[:, 2]; thu = (y < VM(x) + .006) & (y > .028); vang = np.maximum(ss(.0006, .0022, h1), ss(.001, .003, h0) * thu); trong_ = (x < KHE(y) + .004) & (y < .030); sau = F(x, y) - z
    mieng = trong_ * ss(.010, .026, sau); khoang = ss(.007, .017, sau) * ss(.052, .038, y) * ss(-.045, -.030, y) * (h1 < .0008) * (x < be(y) * .97); d_, s_ = bien(np.stack([x, y], 1), MTS, kin=False)
    rang = np.zeros(len(x)); zm, rm, dm, _ = tam_ma(x, y); khe_nep = .90 * ss(.52, .12, rm) * ss(-.036, -.072, y) * ss(.004, .009, dm) * (np.abs(z - zm) < .010)          # long nep gap toi han
    paint(MH, "vang", vang); paint(MH, "phu", np.stack([np.maximum(np.maximum(mieng, khoang), khe_nep).clip(0, 1), rang, (np.exp(-(d_ / .016) ** 2) * (1 - .8 * khoang) + .28 * np.exp(-(d_ / .040) ** 2)) * (z > .05) * ss(.165, .105, x) * ss(.020, .040, x)], 1).clip(0, 1)); noi = ss(.030, .055, y) * ss(.004, .016, h0) * ss(.20, .13, x); num = np.exp(-(((x - .014) / .013) ** 4 + ((y - .104) / .036) ** 4)); paint(MH, "seo", np.stack([g_seo * .92, q_seo, np.maximum(.62 * noi, num)], 1)); mon(MH, them=np.maximum(.55 * (1 - vang) * (h1 < .0005) * (np.abs(sau) < .02) * 0, 0)); den(MH)
    VLM = them_mat(giap("Mu", cu=.36, gi=.25, ban=.16, sang=1.28)); MH.data.materials.append(VLM)
    KJ = nan_ham(VOX * .8); v_, q_ = KJ.mang(); JH = luoi("ham_high", v_, q_, giap("Ham", cu=.40, gi=.3, ban=.18, sang=1.22)); P = verts(JH); paint(JH, "vang", ss(.0004, .0018, lay3(KJ, KJ.nen, P))); deform(JH, lambda P, N: P + N * (.0009 * fbm(P, 24, 3, seed=9) + .0009 * bua(P, 60, 8))[:, None]); mon(JH); den(JH)
    v_, q_ = vong_thep(110); RH = luoi("vong_high", v_, q_, sat_nham(sat("VongThep", cu=.35, gi=.10, ban=.25, sang=1.55), .62)); deform(RH, lambda P, N: P + N * (.0016 * fbm(P, 40, 3, seed=2) + .0008 * bua(P, 70, 3))[:, None]); mon(RH, 2, 5); den(RH)
    NH = nga_cao(vl_nga()); VLE = vl_mat(); EH = []
    for f in (1, -1): X, e = mat_chay(f, 60, 21); o = thuan(grid("mat_do", X, VLE)); paint(o, "chay", (e if f > 0 else e[:, ::-1]).ravel()); EH.append(o)
    UH = subdiv(fuse(mu_trum(), .012, 4, "mu_high"), 1); deform(UH, fn_mu); UH.data.materials.clear(); UH.data.materials.append(da("MuTrum", "den", ban=.35, sang=.8)); mon(UH)
    print("ban cao xong %.0fs, %d tam giac" % (time.time() - t0, sum(map(tris, [MH, JH, RH, NH, UH, *EH]))))
    if NHANH:
        N2 = mirror_x(NH); VLE.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 5; VLM.node_tree.nodes["Principled BSDF"].inputs["Emission Strength"].default_value = 5
        for f, w, n in (((0, -1, 0), .62, "dien"), ((.75, -1, .1), .62, "cheo"), ((1, 0, 0), .62, "ben"), ((0, -1, .0), .95, "rong")): shoot("_dau_nan_" + n, px=1000, center=(0, -.72, 2.48), width=w, dir=f)
        sys.exit(0)


    # ---- ban low, trai UV, nuong
    v_, q_ = K.mang(3, 0); ML_ = bo_vun(luoi("mat_low", v_, q_)); chem(ML_, Z); bo_mat(ML_, lambda C, N: (C[:, 2] < zs(C[:, 1]) - .003) & (N[:, 2] < -.3) | (C[:, 1] < -.10) & (np.abs(C[:, 0]) < .040) & (N[:, 1] < -.7)); tron_mep(ML_); den(ML_); ban_thap(ML_, 9000, False); bo_vun(ML_, 8); b = bmesh.new(); b.from_mesh(ML_.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=2e-5); bmesh.ops.dissolve_degenerate(b, edges=b.edges, dist=2e-5); bmesh.ops.triangulate(b, faces=[f for f in b.faces if len(f.verts) > 4]); b.to_mesh(ML_.data); b.free()          # hai dinh chum mot cho o mep khe
    v_, q_ = KJ.mang(2, 0); JL = bo_vun(luoi("ham_low", v_, q_), 30); den(JL); ban_thap(JL, 1700, False)
    v_, q_ = vong_thep(4); RL = luoi("vong_low", v_, q_); den(RL); NL = nga_thap(); EL = [thuan(grid("mat_do_low", mat_chay(f, 15, 4)[0])) for f in (1, -1)]; UL = lowpoly(UH, 760, "mu_low"); bo_mat(UL, lambda C, N: N[:, 2] < -.93)
    PH = [("mat", ML_, [MH], 1.28, (0, 0, 0)), ("ham", JL, [JH], 1.15, (2, 0, 0)), ("vong", RL, [RH], 1.0, (3, 0, 0)), ("nga", NL, [NH], .82, (4, 0, 0)), ("matdo", EL[0], [EH[0]], 1.2, (6, 0, 0)), ("matdo2", EL[1], [EH[1]], 1.2, (7, 0, 0)), ("mu", UL, [UH], .42, (9, 0, 0))]
    for i, (ten, lo, hs, td, dich) in enumerate(PH):          # tach roi tung manh (ban no) de tia nuong khong trung manh ben canh
        if ten not in ("nga", "matdo", "matdo2"): unwrap(lo, 66 if ten != "mat" else 60, .002)
        for q in bpy.context.view_layer.objects: q.select_set(False)
        A = np.zeros(1); me = lo.data; uv = np.empty(len(me.loops) * 2, F4); me.uv_layers[0].data.foreach_get("uv", uv); uv = uv.reshape(-1, 2).astype(float); P = verts(lo); dt3 = dt2 = 0.          # chuan mat do diem anh theo dien tich that
        me.calc_loop_triangles(); T3 = np.array([t.vertices for t in me.loop_triangles]); TL = np.array([t.loops for t in me.loop_triangles]); a, b, c = P[T3[:, 0]], P[T3[:, 1]], P[T3[:, 2]]; dt3 = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum(); a, b, c = uv[TL[:, 0]], uv[TL[:, 1]], uv[TL[:, 2]]; dt2 = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])).sum()
        uv = uv * math.sqrt(dt3 / dt2) * td + (i * 3, 0); me.uv_layers[0].data.foreach_set("uv", uv.astype(F4).ravel()); me.uv_layers[0].name = "UVMap"; me.attributes.new("phan", "INT", "POINT").data.foreach_set("value", np.full(len(P), i, np.int32)); me.transform(Matrix.Translation(dich))
        for h in hs: h.location = dich
        print("  low %-7s %5d tam giac" % (ten, tris(lo)))
    LOW = bo_canh(join([x[1] for x in PH], "dau_mat")); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=.0022, rotate=True, scale=True); bpy.ops.object.mode_set(mode="OBJECT"); LOW.data.polygons.foreach_set("use_smooth", [True] * len(LOW.data.polygons)); bpy.context.view_layer.update()
    SANG = 4.; TT_ = "dau_mat"; KT = 512 if NHO else 2048
    if "--giu" in sys.argv: LOW.data.materials.clear(); LOW.data.materials.append(game_material(TT_, sang=SANG))          # giu tranh da nuong, chi dung lai luoi
    else: bake(LOW, [h for x in PH for h in x[2]], TT_, KT, cage=.0065, ao=24, sang=SANG)
    for h in [h for x in PH for h in x[2]]: bpy.data.objects.remove(h)
    ph = np.empty(len(LOW.data.vertices), np.int32); LOW.data.attributes["phan"].data.foreach_get("value", ph); P = verts(LOW) - np.array([x[4] for x in PH])[ph]; LOW.data.vertices.foreach_set("co", P.astype(F4).ravel()); LOW.data.update()


    HAM = rigid(tach(LOW, (1, 2), "dau_ham"), "jaw"); N1 = tach(LOW, (3,), "nga_l"); N2 = mirror_x(N1, "nga_r"); MU = tach(LOW, (6,), "mu"); skin(MU, ["head", "neck_01", "spine_03"], 5); M0 = tach(LOW, (0, 4, 5), "mat"); bpy.data.objects.remove(LOW)
    for o in (N1, N2, M0): rigid(o, "head")
    MAT = join([M0, N1, N2, MU], "dau_mat")


# ================================================================== 7. vet lua bay tu khoe mat
def ve_lua():
    """tranh lua 512 x 512, 4 cot: 0, 1 dai lua manh uon, mot phan ba cuoi vo thanh dom; 2, 3 dom roi. Goc do tuoi -> do tham"""
    h, w = 512, 128; O = []
    for c in range(4):
        r = np.random.default_rng(40 + c); t = np.linspace(0, 1, h)[:, None]; x = np.linspace(-1, 1, w)[None]; A = np.zeros((h, w)); H = np.zeros((h, w)); tam0 = .26 * np.sin(t * 7.5 + c * 2.1) * ss(.06, .5, t) + .08 * np.sin(t * 24 + c) * ss(.1, .6, t)
        if c < 2:
            for j in range(4):
                tam = tam0 + (0 if j == 0 else (.10 + .24 * ss(.1, .8, t)) * np.sin(t * r.uniform(9, 17) + r.uniform(0, 6))); b = (.36 if j == 0 else r.uniform(.07, .15)) * np.interp(t, (0, .05, .22, .60, 1), (.55, 1., .84, .60, .30)) * (1 + .30 * np.sin(t * r.uniform(24, 50) + r.uniform(0, 6))); d0, d1 = (0, 1) if j == 0 else (r.uniform(.05, .3), r.uniform(.55, .85)); q = np.exp(-np.abs((x - tam) / (b * .70 + 1e-4)) ** 1.5) * ((t > d0) & (t < d1)) * ss(d1, d1 - .12, t); A = np.maximum(A, q); H = np.maximum(H, q * (1 - .85 * t) * (1 if j == 0 else .8))
        nz = nhieu2(h, w, 14, 20, 7 + c, 1.2); n2 = nhieu2(h, w, 9, 12, 70 + c, 1.3); vo = ss(.52, .80, t); A = A * (1 + .22 * nz) * (1 - vo * ss(.30, -.15, n2 + .35 - .5 * t))
        for j in range(20 if c < 2 else 34):          # dom lua roi: keo dai theo dong, to nho lan lon, cang xa cang toi
            y0 = r.uniform(.45, .97) if c < 2 else r.uniform(.05, .95) ** .8; x0 = np.interp(y0, t[:, 0], tam0[:, 0]) + r.normal() * (.24 if c < 2 else .34); s_ = r.uniform(.03, .11) * (1.15 - .6 * y0); k_ = r.uniform(1.2, 3.4); g_ = r.uniform(-1.2, 1.2); dx, dt = x - x0 - g_ * (t - y0), (t - y0) * 4 / k_; q = np.exp(-(np.sqrt(dx * dx + dt * dt) / s_ * (1 + .25 * nz)) ** 2.4); A = np.maximum(A, q * .95); H = np.maximum(H, q * (.62 - .45 * y0))
        O.append(((A * ss(1., .86, np.abs(x))).clip(0, 1), H.clip(0, 1)))
    A = np.concatenate([a for a, _ in O], 1); H = np.concatenate([b for _, b in O], 1); X = np.array([0, .25, .55, .80, 1.]); Y = np.array([(.10, .008, .007), (.26, .022, .018), (.50, .055, .040), (.74, .13, .085), (.90, .32, .22)]); C = np.stack([np.interp(H, X, Y[:, i]) for i in range(3)], -1); f = lambda a: a[::-1]
    array_png("dau_lua_BC", f(np.concatenate([C * .55, A[..., None]], -1))); array_png("dau_lua_E", f(C)); array_png("dau_lua_N", np.broadcast_to(np.array([.5, .5, 1.]), (512, 512, 3)), True); array_png("dau_lua_ORM", np.broadcast_to(np.array([1., .9, 0.]), (512, 512, 3)), True)


def lua(ten="dau_lua"):
    """moi ben mot dai lua: tu duoi mai may, luon ra ngoai roi cuon len ngang giua tran; mat ngang hep hon cat cheo de nhin ben khong bien mat; vai dom bay kem"""
    g = _Gom(); D = [([(.104, .008, .164), (.138, .020, .150), (.172, .036, .134), (.202, .050, .124), (.226, .076, .116), (.236, .108, .108), (.256, .134, .098), (.262, .172, .086)], .036, (0, 1), (1., .6), 16), ([(.190, .052, .124), (.226, .098, .108), (.262, .140, .094), (.280, .190, .078)], .030, (2,), (1.,), 6)]
    for f in (1, -1):
        for i, (C, b, cot, be_, n) in enumerate(D):
            C = np.array(C) + (0 if f > 0 else np.random.default_rng(i).uniform(-.008, .008, (len(C), 3)) * np.linspace(0, 1, len(C))[:, None]); C = W(deu(C, n) * (f, 1, 1)); T = nm(np.gradient(C, axis=0)); t = np.linspace(0, 1, n); r = b * np.interp(t, (0, .18, .6, 1), (.75, 1, .92, .85))
            for k, c in enumerate(cot):
                Q0 = nm(np.cross(T, (0, -1, .1))); Q1 = np.cross(T, Q0); a = k * math.pi / 2 + .5 * t[:, None]; S = Q0 * np.cos(a) + Q1 * np.sin(a); X = np.stack([C - S * (r * be_[k])[:, None], C + S * (r * be_[k])[:, None]], 1); u0, u1 = c / 4 + .004, (c + 1) / 4 - .004; F_, uv = [], []
                for j in range(n - 1): F_.append((2 * j, 2 * j + 1, 2 * j + 3, 2 * j + 2)); uv += [(u0, 1 - t[j]), (u1, 1 - t[j]), (u1, 1 - t[j + 1]), (u0, 1 - t[j + 1])]
                g.them(X, np.array(F_), uv, np.repeat(np.cross(S, T)[:, None], 2, 1))
    o = g.xong(ten, None); o.data.materials.append(game_material("dau_lua", True, True, .85)); return rigid(o, "head")


# ================================================================== 8. bom do. Tranh rieng 2048 x 1024 (tex/dau_bom_*): 5 tong mau tu toi toi hong x 2 o lon rong, 4 o ngon lua, 3 o soi bay, 1 o nen vo
TOC_W, TOC_H = 2048, 1024
O_LON = [[(k * 320 + i * 160, 160) for i in range(2)] for k in range(5)]; O_NGON = [(1600 + i * 78, 78) for i in range(4)]; O_BAY = [(1912 + i * 28, 28) for i in range(3)]; O_NEN = (1996, 52)
BANG_TOC = [(0., "#2C1514"), (.20, "#452422"), (.42, "#683835"), (.62, "#884E4A"), (.82, "#A56660"), (1., "#B87C74")]


def ve_toc():
    r = np.random.default_rng(23); U = r.uniform; X_ = np.array([a for a, _ in BANG_TOC]); Y_ = np.array([hx(c) for _, c in BANG_TOC]); mau = lambda L: np.stack([np.interp(L, X_, Y_[:, i]) for i in range(3)], -1); G = Y_[1]; BC = np.zeros((TOC_H, TOC_W, 4), F4); N = np.zeros((TOC_H, TOC_W, 3), F4); N[:] = (.5, .5, 1); R = np.zeros((TOC_H, TOC_W, 3), F4); R[:] = (1, .7, 0)

    def lop(o, n, hw, sang, bui, L, chum, w0, z0, tu=.42, song=4., goc=.10):
        """n soi trong mot lon: chia thanh 'bui' mon nho, moi mon mot song sang va hai mep toi; than song song roi tum ve 'chum' ngon"""
        t = np.linspace(0, 1, o.h)[None]; a = np.sort(U(-1, 1, n)); r.shuffle(a); a = a[:, None]; tip = np.sort(U(-.7, .7, chum)) if chum > 1 else np.zeros(1); Lt = U(.80, .95, chum); Lt[r.integers(chum)] = 1; j = np.argmin(np.abs(a - tip[None]) + U(0, .30, (n, chum)), 1); Lk = (L * Lt[j])[:, None]; L_ = Lk * np.where(U(0, 1, (n, 1)) < .18, U(.55, .85, (n, 1)), U(.90, 1., (n, 1))); q = t / L_
        e = ss(tu, 1., t / Lk) ** 1.15; b = a * (1 - .16 * ss(.3, .9, t)); xk = b * (1 - e) + (tip[j][:, None] * .72 + a * .10) * e; m = np.linspace(-1, 1, bui) + U(-.25, .25, bui) / bui; d = (a - m[None]) * bui / 2; c = np.argmin(np.abs(d), 1); d = d[np.arange(n), c][:, None]; lech = U(-.25, .25, bui)[c][:, None]; song_ = np.exp(-((d - lech) / .42) ** 2); cs = U(-.035, .04, bui)[c][:, None]
        x = o.w / 2 + hw * xk + song * (np.sin(t * 6.3 + 1 + c[:, None] * .5) * .8 + .5 * np.sin(t * 13 + 2 + c[:, None])) * (.25 + t) + 1.6 * np.sin(t * U(8, 20, (n, 1)) + U(0, 6, (n, 1))); w = U(*w0, (n, 1)) * np.clip(1 - q, 0, 1) ** .45 * (.85 + .2 * np.sin(t * U(4, 11, (n, 1)) + U(0, 6, (n, 1)))); g_ = U(0, goc, (n, 1)); w = np.where(q < 1, np.maximum(w, .8), 0) * ss(g_, g_ + .03, t)
        hl = np.exp(-((t - .38 - .05 * a) / .21) ** 2); vom = np.cos(np.clip(a * .92 + .12, -1, 1) * np.pi / 2) ** .8; v = sang + cs + .085 * (song_ - .5) + .20 * (vom - .62) + .27 * (hl - .42) - .24 * ss(.20, .0, t) - .10 * ss(.66, 1., t) + U(-.032, .032, (n, 1)) + .015 * np.sin(t * U(15, 40, (n, 1)) + U(0, 6, (n, 1))); v = v - (U(0, 1, (n, 1)) < .07) * U(.05, .12, (n, 1)) + (U(0, 1, (n, 1)) < .12) * hl * .08
        o.soi(x, w, mau(v.clip(0, 1)).astype(F4), np.clip(z0 + .40 * song_[:, 0] + U(-.12, .12, n), 0, 1), vien=.17)

    def dat(x, w, o, tb, phap=.25, tuoi=1.):          # tb: do sang trung binh cua o (giu co dinh de lung.py dung chung khong lech mau)
        b, n_, m = o.xong(.84, phap, (.62, .80)); b = b.copy(); v = b[..., :3].max(-1, keepdims=True); b[..., :3] = v - (v - b[..., :3]) * tuoi; b[..., :3] = (b[..., :3] * tb / b[b[..., 3] > .4][:, :3].mean()).clip(0, 1); s = (slice(None), slice(x, x + w)); BC[s] = b[::-1]; N[s] = n_[::-1]; m = m.copy(); m[..., 0] = .60 + .40 * m[..., 0]; R[s] = m[::-1]
    for k, sg in enumerate((.16, .30, .43, .57, .74)):
        for i, (x, w) in enumerate(O_LON[k]): o = _O(w, TOC_H, G); hw = o.w * .5; lop(o, 150, hw * .90, sg - .07, 3, .94, 3, (4., 8.), .0, .40, 3.); lop(o, 330, hw * .89, sg, 3 + i, 1., (3, 2)[i], (1.1, 2.9), .32, .40 + .06 * i); dat(x, w, o, ((.129, .136), (.172, .172), (.205, .205), (.230, .243), (.286, .296))[k][i], tuoi=(1., 1., 1.02, 1.06, 1.09)[k])
    for i, (x, w) in enumerate(O_NGON): o = _O(w, TOC_H, G); hw = o.w * .5; sg = (.27, .38, .50, .62)[i]; lop(o, 90, hw * .86, sg - .09, 3, .96, 1, (4., 7.), .0, .30, 2.); lop(o, 190, hw * .85, sg, 4, 1., 1, (1.1, 3.), .32, .32, 3.); dat(x, w, o, (.178, .200, .232, .285)[i])
    for i, (x, w) in enumerate(O_BAY): o = _O(w, TOC_H, G); lop(o, (3, 5, 7)[i], o.w * .20, .40 + .08 * i, 2, 1., 1, (3.2, 5.5), .5, .3, 2.); dat(x, w, o, (.24, .245, .264)[i])
    x, w = O_NEN; o = _O(w, TOC_H, G); o.A[:] = 1; lop(o, 150, o.w * .53, .29, 4, 3., 1, (4., 9.), .2, 2., 3.); o.A[:] = 1; dat(x, w, o, .135); BC[:, x:x + w, 3] = 1
    array_png("dau_bom_BC", BC); array_png("dau_bom_N", N, True); array_png("dau_bom_ORM", R, True); print("VE dau_bom %.0fs" % (time.time() - T0))


# ---- khoi bom: ong hinh con sau chay tu vien mat na (s = 0) qua dinh dau roi do xuong lung (s = 10). f: goc quanh truc (0 = ben trai boss, pi/2 = dinh / sau lung). Moi lon toc di doc theo s nen khong roi
_KB = np.array([  # y, z mat ngoai; y, z truc; nua be ngang; lech x
    (-.755, 2.765, -.70, 2.56, .150, .0), (-.720, 2.895, -.60, 2.60, .250, .005), (-.575, 3.000, -.43, 2.63, .325, .015), (-.345, 3.052, -.25, 2.635, .372, .025), (-.105, 3.035, -.08, 2.61, .392, .03), (.110, 2.935, .0, 2.54, .400, .03),
    (.262, 2.765, .05, 2.45, .402, .03), (.345, 2.560, .08, 2.34, .392, .035), (.395, 2.345, .10, 2.21, .350, .05), (.425, 2.120, .12, 2.03, .280, .06), (.450, 1.880, .14, 1.83, .210, .07)])
_KD = spline(_KB, 1001)


def mb(s, f, r=1.):
    """diem tren lop r cua khoi bom"""
    s, f, r = np.broadcast_arrays(*(np.asarray(a, float) for a in (s, f, r))); x = np.clip(s, 0, 10) * 100; K = np.stack([np.interp(x, np.arange(1001), _KD[:, i]) for i in range(6)], -1); c, q = np.cos(f), np.sin(f); m = 2.3; k = (np.abs(c) ** m + np.abs(q) ** m) ** (-1 / m) * r
    return np.stack([K[..., 5] + K[..., 4] * np.where(c > 0, 1.12 + .10 * np.exp(-((s - 2.2) / 1.3) ** 2), .94) * c * k, K[..., 2] + (K[..., 0] - K[..., 2]) * q * k, K[..., 3] + (K[..., 1] - K[..., 3]) * q * k], -1)


def mb_n(s, f):
    """phap tuyen ngoai cua khoi bom"""
    e = 2e-2; s = np.clip(s, e, 10 - e); return nm(np.cross(mb(s + e, f) - mb(s - e, f), mb(s, f + e) - mb(s, f - e)))


# vai trum quanh co va ao choang do tren ban ghep: _VS mat sau y(|x|, z), _VT dinh z(|x|, y)
_VX = np.array([0, .1, .2, .3, .4, .5, .6]); _VZ = np.array([1.75, 1.85, 1.9, 2.0, 2.1, 2.2, 2.3, 2.4, 2.5, 2.55, 2.6, 2.65, 2.7, 2.76]); _VS = np.array([(.55, .55, .54, .54, .53, .57, .60), (.49, .46, .49, .46, .50, .51, .50), (.45, .45, .46, .44, .47, .46, .45), (.41, .41, .42, .41, .42, .42, .32), (.41, .39, .41, .39, .38, .37, .20), (.40, .39, .39, .37, .34, .27, .10), (.38, .37, .37, .35, .31, .22, .0), (.33, .32, .32, .30, .25, .17, -.1), (.27, .28, .31, .30, .23, .13, -.1), (.20, .27, .27, .26, .24, .16, -.05), (.12, .15, .20, .23, .20, .14, -.05), (.0, .06, .12, .16, .17, .05, -.1), (-.2, -.1, .05, .07, .05, -.1, -.2), (-.4, -.4, -.3, -.2, -.2, -.3, -.4)])
_VY = np.array([-.55, -.45, -.35, -.25, -.15, -.05, .05, .15, .25, .35]); _VT = np.array([(2.10, 2.16, 2.22, 2.14, 2.05, 2.0, 2.0), (2.2, 2.2, 2.30, 2.48, 2.36, 2.2, 2.1), (2.2, 2.2, 2.30, 2.60, 2.57, 2.40, 2.2), (2.2, 2.2, 2.36, 2.69, 2.64, 2.58, 2.35), (2.2, 2.2, 2.42, 2.73, 2.70, 2.63, 2.44), (2.2, 2.2, 2.44, 2.75, 2.72, 2.66, 2.55), (2.4, 2.4, 2.68, 2.73, 2.70, 2.66, 2.45), (2.55, 2.58, 2.63, 2.66, 2.66, 2.60, 2.3), (2.55, 2.57, 2.60, 2.58, 2.42, 2.26, 2.1), (2.37, 2.36, 2.35, 2.28, 2.12, 2.1, 2.0)])


def luoi2(A, a, b, x, y):
    i = np.clip(np.searchsorted(a, x) - 1, 0, len(a) - 2); j = np.clip(np.searchsorted(b, y) - 1, 0, len(b) - 2); u = np.clip((x - a[i]) / (a[i + 1] - a[i]), 0, 1); v = np.clip((y - b[j]) / (b[j + 1] - b[j]), 0, 1); return (A[i, j] * (1 - v) + A[i, j + 1] * v) * (1 - u) + (A[i + 1, j] * (1 - v) + A[i + 1, j + 1] * v) * u


def y_sau(x, z, h):
    """toc sau lung phai nam ngoai y nay: ao choang + h; quang giua (x -.1 .. .25) vat RA NGOAI canh cung deo cheo nhu ref/rear.png"""
    y = luoi2(_VS, _VZ, _VX, z, np.abs(x)) + h; d = (z - 2.24 + .86 * x) / 1.319; w = ss(-.22, -.03, x) * ss(.30, .20, x) * ss(.36, .08, d); return np.maximum(y, y + (.628 + h * .6 - y) * w)


def ra_ngoai(C, No, h):
    """day duong toc C ra khoi vai va cung theo loi gan nhat: truoc vai thi nang len nam tren song khan trum, sau vai thi day ra sau; khong bao gio day ngang ra khoi khan"""
    C = C.copy()
    for _ in range(12):
        a = y_sau(C[:, 0], C[:, 2], h) - C[:, 1]; b = luoi2(_VT, _VY, _VX, C[:, 1], np.abs(C[:, 0])) + h - C[:, 2]; len_ = (C[:, 1] < -.05) | ((b < a) & (C[:, 1] < .22) & (np.abs(C[:, 0]) > .28)); k = ss(.15, .45, No[:, 1])[:, None]; D = nm(No * k + np.array([0, 1., 0]) * (1 - k))
        C = C + np.where(len_[:, None], np.outer(np.clip(b, 0, .06) * .6, (0, 0, 1)), D * (np.clip(np.minimum(a, 9) / np.maximum(D[:, 1], .2), 0, .06) * .6 * ((b > 0) | (C[:, 1] > .10)))[:, None]); C = tron(C, 1)
    return C


def tron(C, k):
    C = C.copy()
    for _ in range(k): C[1:-1] = .25 * C[:-2] + .5 * C[1:-1] + .25 * C[2:]
    return C


def dai_toc(g, C, No, b, o, seg, kieu=2, det=.36, ng=0., vo=None, mem=.8, kb=((0, .26), (.14, 1.), (.60, .95), (1., .60)), lat=False, vt=(0., 1.), o2=None):
    """Mot dai toc doc duong C (m, 3), phap tuyen No. kieu 1: vom 3 dinh, 2: vom 5 dinh, 0: than kin hinh hat dau (nhin moi phia deu sang dung). b: nua be rong; o: (x, w) o tranh; ng: goc nghieng quanh than (so hoac mang); vo: phap tuyen khoi de bong do ca mang; mem: do tron vao vo; vt: doan tranh dung doc dai (0 = chan toi, 1 = ngon); o2: o tranh sang hon cho nua than quay ra sau (chi kieu 0)."""
    m = len(C)
    for _ in range(40):          # doan nao gap qua 30 do thi lam tron them
        X = nm(np.diff(_tai(C, np.linspace(0, 1, seg + 1)), axis=0)); x = (X[:-1] * X[1:]).sum(1)
        if x.min() > .866: break
        k = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, seg + 1), np.r_[0, x < .90, 0].astype(float))[:, None]; k = np.maximum(k, tron(k, 20)); C = C + (tron(C, 16) - C) * k.clip(0, 1)
    T = nm(np.gradient(C, axis=0)); cg = np.r_[0, np.cumsum(1 / m + .32 * np.linalg.norm(np.diff(T, axis=0), axis=1))]; t = np.interp(np.linspace(0, cg[-1], seg + 1), cg, np.linspace(0, 1, m)); P = _tai(C, t); T = nm(_tai(T, t)); Nn = _tai(No, t); Nn = nm(Nn - T * (Nn * T).sum(1)[:, None]); W = np.cross(T, Nn); a = np.interp(t, np.linspace(0, 1, np.size(ng)), np.ravel(ng))[:, None]; W, Nn = W * np.cos(a) + Nn * np.sin(a), Nn * np.cos(a) - W * np.sin(a); kb = np.array(kb); w = (b * np.interp(t, kb[:, 0], kb[:, 1]))[:, None]; vo = Nn if vo is None else nm(_tai(vo, t))
    if kieu == 0: a_ = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)], float); us = np.array([0, .5, 1, .5, 0])
    else: u = np.linspace(-1, 1, 5 if kieu == 2 else 3); a_ = np.stack([u, 1 - u * u], 1); us = (u + 1) / 2
    X = np.stack([P + W * w * p + Nn * w * det * q for p, q in a_], 1); Q = np.stack([W * p * (.8 if kieu == 0 else .55) + Nn * (q if kieu == 0 else .75) for p, q in a_], 1); Q = nm(nm(Q) * (1 - mem) + vo[:, None] * mem); us = us[::-1] if lat else us; u0 = (o[0] + 2 + us * (o[1] - 4)) / TOC_W; u2 = u0 if o2 is None else (o2[0] + 2 + us * (o2[1] - 4)) / TOC_W; sau = float((Nn[seg // 3:] @ np.array([0, 1., .15])).mean()); v = 1 - (.004 + .992 * (vt[0] + (vt[1] - vt[0]) * t)); k = X.shape[1]; F_, uv = [], []
    if o2 is not None and abs(sau) > .12: i = 1 if sau > 0 else 3; h_ = .70 * ss(.30, .50, t)[:, None]; Q[:, i] = nm(Q[:, i] * (1 - h_) + np.array([0, .42, .82]) * h_)          # mat sau cua ngon: phap tuyen huong len, khong thanh vien den khi nhin tu lung
    v2 = v if o2 is None else 1 - (1 - v) * (1 - .16 * ss(.5, 1., t))          # va tranh cua no bo khuc ngon toi; goc giu nguyen vi nhin tu truoc thay long goc
    for j in range(seg):
        for i in range(k if kieu == 0 else k - 1): q = (i + 1) % k; F_.append((j * k + i, j * k + q, (j + 1) * k + q, (j + 1) * k + i)); ux, vx = (u2, v2) if (sau if i < 2 else -sau) > .12 and t[j] > .34 else (u0, v); uv += [(ux[i], vx[j]), (ux[i + 1], vx[j]), (ux[i + 1], vx[j + 1]), (ux[i], vx[j + 1])]
    g.them(X, np.array(F_), uv, Q)


def song_song(C, n0):
    """phap tuyen truyen song song doc duong C, bat dau tu huong n0"""
    T = nm(np.gradient(C, axis=0)); N = np.zeros_like(C); n = np.asarray(n0, float)
    for i in range(len(C)): n = n - T[i] * (n @ T[i]); n = n / np.linalg.norm(n); N[i] = n
    return N


# ngon lua lon ve theo tung ngon cua anh chinh: (diem anh, be rong goc px, do lui sau y tu goc toi ngon, tong)
NGON = [([(812, 455), (820, 412), (829, 378), (846, 348), (868, 336), (886, 339), (898, 331), (901, 317), (894, 302)], 25, .34, 2), ([(850, 440), (854, 385), (858, 359), (869, 345), (884, 340)], 15, .24, 1),
        ([(776, 450), (769, 395), (763, 364), (764, 346), (772, 333), (785, 320)], 13, .14, 1), ([(788, 450), (777, 392), (781, 364), (791, 352), (806, 349), (826, 352)], 18, .20, 1), ([(798, 420), (793, 362), (802, 357), (808, 366), (804, 379)], 8, .08, 0),
        ([(900, 470), (921, 414), (929, 386), (938, 370), (951, 364), (973, 366)], 22, .30, 2), ([(862, 440), (885, 398), (900, 384), (919, 381)], 14, .20, 1), ([(910, 460), (939, 416), (955, 410), (970, 425)], 14, .22, 1),
        ([(935, 520), (973, 472), (995, 443), (1020, 433), (1046, 435), (1072, 440), (1106, 444)], 24, .36, 2), ([(950, 500), (990, 460), (1015, 452), (1056, 442)], 11, .26, 1), ([(960, 510), (997, 470), (1012, 467), (1036, 481)], 11, .20, 1), ([(945, 515), (1000, 497), (1034, 499), (1062, 496), (1084, 479)], 15, .26, 1), ([(960, 528), (1030, 514), (1056, 523), (1084, 531)], 14, .20, 1), ([(895, 478), (940, 442), (978, 420), (1008, 408), (1030, 414)], 17, .24, 2), ([(905, 500), (962, 466), (1008, 454), (1036, 460), (1056, 453)], 16, .26, 2), ([(895, 455), (932, 424), (958, 400), (980, 389), (999, 394)], 15, .22, 2), ([(925, 520), (982, 490), (1022, 482), (1046, 492), (1064, 507)], 15, .24, 1), ([(745, 470), (722, 436), (706, 424), (692, 426)], 12, .16, 1),
        ([(708, 530), (684, 494), (664, 468), (642, 446), (630, 420), (634, 399), (652, 388)], 20, .22, 2), ([(706, 490), (682, 462), (662, 446), (655, 427), (662, 412), (676, 410)], 12, .22, 1), ([(748, 455), (728, 424), (712, 408), (696, 402), (680, 407)], 14, .20, 1), ([(690, 535), (656, 494), (646, 470), (650, 456)], 13, .16, 1),
        ([(716, 545), (684, 526), (658, 520), (636, 508), (622, 490), (622, 474), (632, 465)], 20, .30, 2), ([(704, 520), (676, 500), (650, 488), (628, 472), (612, 452), (614, 436)], 18, .27, 1), ([(714, 505), (690, 474), (668, 458), (646, 440), (636, 424), (640, 410)], 15, .24, 1), ([(724, 556), (694, 546), (668, 542), (648, 532), (634, 516), (636, 502)], 15, .24, 1)]
# ngon them cho nhin ben va nhin sau (diem 3D, nua be rong, tong), theo side.png va rear.png
NGON3 = [([(.03, -.745, 2.80), (.045, -.745, 2.89), (.055, -.725, 2.96), (.075, -.675, 3.03)], .014, 1), ([(-.10, -.68, 2.92), (-.11, -.64, 3.02), (-.11, -.585, 3.08), (-.095, -.545, 3.125), (-.065, -.50, 3.165)], .018, 1), ([(.10, -.62, 2.96), (.13, -.55, 3.04), (.17, -.48, 3.08), (.18, -.43, 3.14)], .018, 1),
         ([(.0, -.34, 3.03), (.05, -.245, 3.085), (.10, -.155, 3.13), (.145, -.085, 3.17), (.175, -.035, 3.21)], .022, 2), ([(.16, -.30, 3.0), (.22, -.195, 3.045), (.26, -.105, 3.08), (.29, -.035, 3.12)], .020, 1), ([(.25, -.26, 2.95), (.32, -.12, 2.98), (.355, -.03, 3.0), (.385, .04, 3.03)], .018, 1), ([(-.13, -.34, 3.01), (-.13, -.22, 3.08), (-.11, -.125, 3.125), (-.08, -.05, 3.16)], .018, 1), ([(-.21, -.30, 2.96), (-.235, -.18, 3.04), (-.23, -.095, 3.09), (-.205, -.03, 3.135)], .018, 1), ([(-.28, -.24, 2.88), (-.345, -.12, 2.93), (-.36, -.03, 2.965), (-.345, .05, 3.0)], .016, 1),
         ([(.33, -.10, 2.84), (.41, .01, 2.85), (.465, .10, 2.835), (.50, .19, 2.81)], .018, 1), ([(.36, .0, 2.72), (.43, .10, 2.72), (.47, .19, 2.69), (.49, .28, 2.645)], .017, 1), ([(-.33, -.02, 2.78), (-.40, .08, 2.80), (-.44, .10, 2.83), (-.45, .09, 2.88)], .015, 1)]
BAYM = [([(872, 337), (870, 318), (862, 303), (852, 291)], .10), ([(904, 384), (912, 364), (908, 348), (898, 326)], .06), ([(748, 430), (752, 396), (755, 384), (751, 369)], .10), ([(720, 430), (706, 398), (692, 389), (680, 388)], .15), ([(930, 430), (956, 401), (980, 408), (1016, 402)], .22), ([(960, 460), (1015, 422), (1050, 424)], .20), ([(940, 480), (990, 462), (1030, 468), (1075, 460)], .25)]


def tu_hero(D, dy, n=60, y0=None):
    """diem anh (px, py) tren ref/chinh.png -> duong 3D, nguoc phep chieu cua VIEW 'the' (mat na trong tranh o px 797). Diem dau roi dung len mat khoi bom, ngon lui sau dy"""
    D = deu(np.c_[np.asarray(D, float), np.zeros(len(D))], n)
    def ra(y): y = y + .2; v = (870 - D[:, 1]) * .00254; dz = (v / 10.5 * (10.5 + .99684 * y) - .07975 * y) / (.99684 + v * .07975 / 10.5); return np.stack([(D[:, 0] - 797) * .00254 * (10.5 + .99684 * y - .07975 * dz) / 10.5, y - .2 + 0 * dz, 1.8 + dz], 1)
    if y0 is not None: return D, ra(y0 + dy * np.linspace(0, 1, n))
    ys = np.linspace(-.76, -.10, 60); d = np.array([gan_mb(ra(np.full(n, y))[0])[2] for y in ys]); y0 = ys[int(np.argmax(d < d.min() + .006))]; t = np.linspace(0, 1, n) ** 1.25; h = D[0, 1] - D[:, 1]; q = np.maximum.accumulate(h).clip(0); w = ss(.35, .65, q[-1] / (q[-1] + np.ptp(D[:, 0]) + 1e-6)); q = (q / max(q[-1], 1e-6)) ** 1.15          # ngon dung: do lui sau di theo do cao da len, de nhin ben khong gap khuc
    return D, ra(tron((y0 + dy * (t * (1 - w) + q * w))[:, None], 14)[:, 0])


_GS, _GF = np.meshgrid(np.linspace(0, 7, 71), np.radians(np.linspace(-20, 200, 111)), indexing="ij"); _GP = mb(_GS, _GF)


def gan_mb(p): d = np.linalg.norm(_GP - p, axis=-1); i = np.unravel_index(np.argmin(d), d.shape); return _GS[i], _GF[i], d[i]


def goc_mu(f):
    """goc toc lui vao trong o hai mai doc cua mu chop (f quanh 45 va 135 do) de khong ho nen den giua mu va toc"""
    f = np.degrees(f); return .30 * (np.exp(-((f - 48) / 22) ** 2) + np.exp(-((f - 132) / 22) ** 2))


class _Gom2(_Gom):
    """_Gom co nhan nhom cho tung dai toc (g.nh = nhan dang dung)"""
    def __init__(s): super().__init__(); s.nh, s.L = "vo", []

    def them(s, *a): super().them(*a); s.L.append(s.nh)


def bo_le(g):
    """bo dinh khong thuoc mat nao"""
    k = d = 0
    for i, (V, F) in enumerate(zip(g.V, g.F)): u, q = np.unique(F, return_inverse=True); g.F[i] = q.reshape(F.shape) + k; u = u - d; d += len(V); k += len(u); g.V[i], g.N[i] = V[u], g.N[i][u]          # U theo goc mat nen giu nguyen
    g.n = k


def loc_khuat(g, nguong=.006):
    """bo cac dai toc nam khuat han duoi lop khac (khong tia nao tu dinh cua no ra duoc ngoai), danh tam giac cho cac lon nhin thay"""
    T = BVHTree.FromPolygons([tuple(p) for V in g.V for p in V], [tuple(int(i) for i in f) for F_ in g.F for f in F_]); m = 34; z = 1 - 1.55 * (np.arange(m) + .5) / m; a = np.arange(m) * 2.39996; H = [Vector((math.sqrt(1 - c * c) * math.cos(b), math.sqrt(1 - c * c) * math.sin(b), c)) for c, b in zip(z, a)]; giu, n = [0], 0
    for i in range(1, len(g.V)):
        P = g.V[i] + nm(g.N[i]) * .003; ho = sum(T.ray_cast(Vector(p), h)[0] is None for p in P for h in H) / (len(P) * m); giu += [i] if ho > nguong else []
    k, F2, moi = 0, [], np.cumsum([0] + [len(V) for V in g.V])
    for i in giu: F2.append(g.F[i] - moi[i] + k); k += len(g.V[i])
    print("LOC khuat: bo %d / %d dai" % (len(g.V) - len(giu), len(g.V))); g.V, g.U, g.N, g.L, g.F, g.n = [g.V[i] for i in giu], [g.U[i] for i in giu], [g.N[i] for i in giu], [g.L[i] for i in giu], F2, k


def bom(ten="dau_bom", seed=11):
    r = np.random.default_rng(seed); U = r.uniform; g = _Gom2(); PI = np.pi; RAD = PI / 180
    z_ngon = lambda x: np.interp(x, (-.5, -.38, -.30, -.23, -.13, -.05, .02, .08, .13, .17, .24, .30, .38, .44, .5), (2.66, 2.58, 2.44, 2.35, 2.26, 2.14, 2.00, 1.87, 1.98, 2.06, 2.12, 2.17, 2.27, 2.46, 2.6)); HUT = np.array([-.34, -.21, -.06, .03, .085, .17, .30, .40])          # do cao va cac chop nhon duoi cung, do tren rear.png

    KB_M = ((0, .20), (.14, 1.), (.60, .95), (1., .42)); KB_G = ((0, .02), (.10, .42), (.26, 1.), (.62, .95), (1., .40))          # goc sat vien mu / goc giua khoi bom thi vuot nhon de khong lo mep cat

    def tong(P, nen, lech=.75):
        """tong mau theo cho: vet sang hong rong tren tran va giua lung, toi dan ra hai ben va xuong duoi"""
        x, y, z = P; truoc = ss(-.05, -.35, y); h = truoc * np.exp(-((x - .01) / .15) ** 2) * ss(2.72, 2.84, z) + (1 - truoc) * np.exp(-((x - .04) / .20) ** 2) * np.exp(-((z - 2.76) / .16) ** 2); sg = ss(-.52, -.30, y) * ss(.30, .10, y) * ss(.27, .37, abs(x)) * ss(2.42, 2.56, z); toi = -1. * sg + (1 - .8 * sg) * truoc * (ss(2.74, 2.55, z) + .5 * ss(.26, .42, abs(x))) + (1 - truoc) * (1 - .8 * sg) * (.7 * ss(.26, .42, abs(x)) + .6 * ss(2.42, 2.05, z)); return int(np.clip(round(nen + 1.6 * h - 1.2 * toi + U(-lech, lech)), 0, 4))

    def lon(s0, s1, f0, f1, b, nen, lop_=(.93, 1.0, 1.02), seg=16, kieu=2, bd=.05, h=.035, ngon=0., mo=.0, cat=False, ph=None, det=.40, mem=.62, o=None, cr=1.65, lech=.75, rung=.7, vg=None):
        """mot lon toc nam tren khoi: s0 -> s1, f0 -> f1 (rad); lop_: lop r o goc, giua, ngon; bd: bien do song (rad), cr: buoc song (don vi s ~ .23 m); ngon: ngon venh ra (m); mo: phan duong dau de mo goc (toa tu xoay dinh dau)"""
        n = 90; t = np.linspace(0, 1, n); s = s0 + (s1 - s0) * t; e = ss(0, mo, t) if mo else t ** U(.8, 1.35); ph = U(-rung, rung) * (1.9 if s0 < 1 else 1) if ph is None else ph; fm, sm = np.degrees(f0 + f1) / 2, (s0 + s1) / 2; tm = 0. if vg is not None else ss(66, 44, fm) * ss(1.2, 1.9, sm) * ss(6., 4.6, sm); bd *= 1 - .72 * tm; ngon *= 1 - tm; ph *= 1 - .7 * tm; k1, k2 = U(.6, 1.25), U(.0, .55 * rung); pha = 2 * PI * s / (cr * U(.94, 1.07)) + 1.9 * np.sin(1.3 * f0 + .5) + ph; f = f0 + (f1 - f0) * e + bd * (k1 * np.sin(pha) + k2 * np.sin(1.83 * pha + 2.1)) * ss(0, .25, t) * (1 + .4 * t) * (.15 + .85 * ss(.3, 2.2, s)); rr = np.interp(t, (0, .28, 1), (lop_[0] - (.05 if s0 > .5 and not mo else 0), *lop_[1:])); rr = rr - goc_mu(f0) * max(0, 1 - s0 / .6) * ss(.62, 0, t); C = mb(s, f, tron(rr[:, None], 12)[:, 0]); vo = mb_n(s, f)
        k = ss(2.48, 2.10, C[:, 2]) * ss(.05, .2, C[:, 1])
        if cat: x = HUT[np.argmin(np.abs(C[-1, 0] - HUT + U(-.03, .03)))]; C[:, 0] += (x + U(-.022, .022) + .012 * np.sin(C[:, 2] * 22 + x * 9) - C[:, 0]) * .80 * k
        C = ra_ngoai(C, vo, h)
        if cat:
            c = np.nonzero(C[:, 2] < z_ngon(C[:, 0]) + cat * U(-.02, 1.))[0]
            if len(c): C, vo = C[:c[0]], vo[:c[0]]
            if len(C) < 24: return
        C = tron(C, 26); m = len(C); t = np.linspace(0, 1, m)
        if ngon: C = C + vo * (ngon * ss(.50, 1, t) ** 1.4)[:, None] + np.array([.5, .1, .15]) * (ngon * .8 * ss(.55, 1, t) ** 1.5)[:, None]
        if vg is not None:          # goc lon: tim cho no nhu ra khoi cac lop da dung, lui them vg met cho so le, vuot nhon va dim 1.6 cm xuong duoi lop tren
            m = len(C); d = dai_duong(C) / (m - 1); p = [cay[-1].ray_cast(Vector(c + n * .16), Vector(-n))[3] for c, n in zip(C, vo)]; chim = np.array([.16 - q if q else -.02 for q in p]); h0 = [i for i in range(int(m * .5)) if (chim[i:i + 3] > .002).all()]; v0 = 1. / m; i1 = int(np.clip((h0[-1] + 1 if h0 else 0) + (vg - .05) / d, 0, max(m - 26, 0)))
            a = np.arange(m - i1) * d; v0 *= .8 * i1; C, vo = C[i1:] - vo[i1:] * (np.clip(.016 - chim[i1], -.02, .045) * (1 - ss(0, .085, a)))[:, None], vo[i1:]; C = tron(C, 6)
        C = deu(C, 60); L = dai_duong(C); vo = nm(_tai(vo, np.linspace(0, 1, 60))); o = o or O_LON[tong(C[24], nen, lech)][r.integers(2)]; dai_toc(g, C, vo, b, o, max(int(seg * np.clip(L / .6, .45, 1.22)), 6), kieu, det, np.array([0, U(-.30, .30), U(-.45, .45)]), vo, mem, ((0, .03), (min(.045 / L, .3), .42), (min(.12 / L, .5), 1.), (.66, .95), (1., .42)) if vg is not None else KB_G if s0 > .5 and not mo else KB_M, U() < .5, (v0 if vg is not None else 0., 1.))

    cay = []; le = lambda i, h, d=0.: d + h * ((i * .618034 + .2) % 1)          # cay tia cua cac lop da dung; so le deu khong lap

    def dung_cay(): cay.append(BVHTree.FromPolygons([tuple(p) for V in g.V for p in V], [tuple(int(i) for i in f) for F_ in g.F for f in F_]))
    # ---- vo trong kin, toi mau: khong cho nao nhin xuyen thay mu sat. Mep duoi lui len tren cac ngon toc
    n, m = 28, 18; s = np.linspace(.15, 8.4, m); f = np.linspace(-8, 188, n) * RAD; X = mb(s[:, None], f[None], .90 - goc_mu(f)[None] * ss(.8, .1, s)[:, None]); V_ = mb_n(np.repeat(s[:, None], n, 1), np.repeat(f[None], m, 0)); X = np.stack([ra_ngoai(X[:, j], V_[:, j], .012) for j in range(n)], 1); X[1:-1, 1:-1] = .5 * X[1:-1, 1:-1] + .125 * (X[2:, 1:-1] + X[:-2, 1:-1] + X[1:-1, 2:] + X[1:-1, :-2]); F_, uv = [], []; x0, w = O_LON[0][1]; us = (x0 + 18 + (w - 36) * np.abs((np.arange(n) * .34) % 2 - 1)) / TOC_W; vs = .93 - .40 * np.abs((s / 4.2) % 2 - 1)
    for a in range(m - 1):
        for c in range(n - 1):
            q = X[a:a + 2, c:c + 2].reshape(-1, 3)
            if q[:, 1].min() > .05 and (q[:, 2] < z_ngon(q[:, 0]) + .30).any(): continue
            F_.append((a * n + c, (a + 1) * n + c, (a + 1) * n + c + 1, a * n + c + 1)); uv += [(us[c], vs[a]), (us[c], vs[a + 1]), (us[c + 1], vs[a + 1]), (us[c + 1], vs[a])]
    F_ = np.array(F_); q = X.reshape(-1, 3)[F_[len(F_) // 2]]
    if np.cross(q[1] - q[0], q[3] - q[0]) @ V_.reshape(-1, 3)[F_[len(F_) // 2, 0]] < 0: F_ = F_[:, ::-1]; uv = np.array(uv).reshape(-1, 4, 2)[:, ::-1]
    g.them(X, F_, uv, V_)

    # ---- sau lung: ba lop lon rong phu nhu ngoi, cung mot nhip song
    sl = dict(rung=.42, lech=.45, bd=.066, cr=1.6); g.nh = "sau1"
    for f in np.linspace(8, 172, 24) + U(-2, 2, 24): lon(U(4.4, 5.4), 10, f * RAD, (f + U(-3, 3)) * RAD, U(.036, .046), 1.2, (.93, .96, .98), 18, 1, cat=.05, h=.024, **sl)
    g.nh = "sau2"; dung_cay()
    for i, f in enumerate(np.linspace(10, 170, 34) + U(-2, 2, 34)): lon(U(3.3, 4.3), 10, (92 + (f - 92) * .62) * RAD, (f + U(-3, 3)) * RAD, U(.034, .046), 1.7, (.95, 1.0, 1.0), 18, cat=.13, h=.038, mo=.40, vg=le(i, .06), **sl)
    g.nh = "sau3"; dung_cay()
    for i, f in enumerate(np.linspace(16, 164, 50) + U(-2, 2, 50)): lon(U(3.0, 4.2), U(6.8, 9.4), (94 + (f - 94) * .50) * RAD, (f + U(-3, 3)) * RAD, U(.017, .028), 2.0, (.97, 1.035, 1.035), 18, 1, h=.052, mo=.42, ngon=U(.0, .025), cat=.30, vg=le(i, .10), **sl)
    g.nh = "sau4"; dung_cay()
    for i, f in enumerate(np.linspace(66, 116, 14) + U(-2, 2, 14)): lon(U(5.0, 6.2), 10, f * RAD, (f + U(-3, 3)) * RAD, U(.036, .048) * (.62, .80, .70)[i % 3], 1.95 + (0, -.45, .35)[i % 3], (.95, 1.02, 1.02), 16, cat=.02, h=(.050, .040, .046)[i % 3], vg=le(i, .20), **sl)          # chop nhon giua lung
    g.nh = "sau5"; dung_cay()
    for i, f in enumerate(np.linspace(18, 162, 16) + U(-4, 4, 16)): lon(U(3.0, 4.8), U(6.6, 9.4), (93 + (f - 93) * .60) * RAD, (f + U(-6, 6)) * RAD, U(.010, .017), 2., (.98, 1.05, 1.05), 18, 1, bd=.075, cr=1.6, h=.060, mo=.40, ngon=U(.0, .04), cat=.25, rung=.8, vg=le(i, .10))

    # ---- truoc: tu vien mat na xoe quat len va lat ve ben trai boss (+X), vuot qua dinh; duong dai cong thoai, khong uon deu
    lech = lambda f: -np.interp(f, (-20, 10, 40, 90, 140, 175, 200), (0, 4, 14, 18, 28, 40, 36)); tr = dict(bd=.074, cr=2.0)
    g.nh = "tr1"
    for f in np.linspace(-8, 190, 25) + U(-2, 2, 25): lon(U(.0, .2), U(3.2, 4.2), f * RAD, (f + lech(f)) * RAD, U(.030, .040), .4, (.90, .94, .95), 13, 1, h=.02, lech=.5, **tr)
    g.nh = "tr2"
    for f in np.linspace(-6, 188, 42) + U(-2, 2, 42): lon(U(.0, .25), U(2.6, 4.6), f * RAD, (f + lech(f) + U(-8, 8)) * RAD, U(.022, .034), 1.4, (.92, U(.96, 1.01), 1.0), 16, ngon=U(0, .04), h=.03, **tr)
    g.nh = "tr3"
    for f in np.linspace(0, 180, 34) + U(-3, 3, 34): lon(U(.7, 2.0), U(4.2, 6.0), (f + lech(f) * .3) * RAD, (f + lech(f) + U(-8, 8)) * RAD, U(.020, .032), 1.6, (.94, U(.99, 1.03), 1.03), 16, ngon=U(0, .045), h=.04, **tr)
    g.nh = "tr4"
    for f in np.linspace(-4, 186, 46) + U(-3, 3, 46): lon(U(.0, 1.6), U(2.6, 5.0), (f + lech(f) * .15) * RAD, (f + lech(f) + U(-12, 12)) * RAD, U(.008, .016), 1.9, (.95, U(1.01, 1.045), 1.045), 15, 1, ngon=U(.0, .06), h=.045, bd=.075, cr=2.0)

    for q in (1, -1):
        g.nh = "ben1"
        for i in range(15):
            f = U(-24, 14); f = f if q > 0 else 180 - f; lon(U(.0, 1.0), U(2.4, 4.6) if q > 0 else U(2.0, 3.3), f * RAD, (f - q * U(-14, 10)) * RAD, U(.026, .038), .9, (.94, U(.98, 1.03), 1.03 if q > 0 else .97), 14, h=U(.025, .05), ngon=U(0, .05) if q > 0 else 0, bd=.07, cr=1.9)
        g.nh = "ben2"
        for i in range(12 if q > 0 else 9): f = U(6, 40) if q > 0 else U(16, 44); f = f if q > 0 else 180 - f; lon(U(2.2, 3.8), U(5.6, 7.4), f * RAD, (f - q * U(-6, 14)) * RAD, U(.026, .038), 1.1, (.95, U(.98, 1.02), 1.), 14, h=U(.025, .04), cat=.3 if i % 2 else False, bd=.05)

        g.nh = "ben3"
        for i in range(8): f = U(-6, 22); f = f if q > 0 else 180 - f; lon(U(1.4, 2.4), U(4.4, 5.6), f * RAD, (f - q * U(-8, 8)) * RAD, U(.028, .040), 1.1, (.95, 1.02, 1.0), 14, h=U(.03, .045), bd=.06)
        # toc dai duoi mang tai: ru tu mep duoi khoi bom sau nanh vao trong long khan trum, lap khoang co toi; phia truoc khong ru qua chan nanh
        g.nh = "tai"
        for i in range(5, 12):
            a = (i + U(-.4, .4)) / 11; C0 = mb(.25 + 3.2 * a, (-.02 if q > 0 else PI + .02) + U(-.10, .10), .78); t = np.linspace(0, 1, 60); L = U(.40, .54) - .10 * a; C = C0 + np.outer(q * (.055 + .05 * a) * np.sin(t * 2.1) + q * .022 * np.sin(6.5 * t + i * .9 + U(-.5, .5)) * t, (1, 0, 0)) + np.outer(U(.10, .26) * t ** 1.3 * (1 - a) + .02 * np.sin(6 * t + i) * t, (0, 1, 0)) + np.outer(L * t ** 1.45, (0, 0, -1)); vo = nm(np.tile([q, -.55, .25], (60, 1)).astype(float))
            z1 = np.maximum(luoi2(_VT, _VY, _VX, C[:, 1], np.abs(C[:, 0])) - .03, 2.36 - .16 * ss(-.50, -.25, C[:, 1])); c = np.nonzero(C[:, 2] < z1)[0]; C = C[:c[0]] if len(c) else C
            if len(C) < 30: continue          # cho cham khan trum thi bo, khong de goc cut
            dai_toc(g, C, song_song(C, vo[0]), U(.032, .046), O_LON[0][r.integers(2)], 11, 1, .36, np.array([0, U(-.4, .4)]), vo[:len(C)], .5, ((0, .26), (.14, 1.), (.60, .85), (1., .30)))

    # ---- ngon lua lon chu S theo anh chinh: di sat mat khoi tu vien mat na len roi moi tach ra; than kin de nhin tu sau khong bi den
    def lua_(C, b, k, phu=2, seg=16, noi=1.5, kb=((0, .2), (.22, .50), (.48, 1.), (.70, .80), (.88, .46), (1., .12))):
        s0, f0, _ = gan_mb(C[0]); a = np.linspace(0, 1, 24)[:-1]; sa = max(s0 - noi, .05); f1 = f0 + (.08 + .22 * ss(1.2, 2.6, f0)) * (s0 - sa); C = np.vstack([mb(sa + (s0 - sa) * a, f1 + (f0 - f1) * a ** 1.5 + U(.03, .07) * np.sin(1.5 * PI * a + U(-2.6, 2.6)) * np.sin(PI * a), .97 + .03 * a), C]); C = tron(deu(C, 90), 24); N = song_song(C, mb_n(sa, f1)); t = np.linspace(0, 1, 90); T = nm(np.gradient(C, axis=0)); M_ = np.cross(T, N); vo = nm(C - np.array([.02, -.25, 2.60])); k = int(np.clip(tong(C[30], k * .35 + .75, .3), 0, 3))
        for j in range(phu + 1):
            x = (0, -.62, .58)[j]; D = C + M_ * (b * x * np.interp(t, (0, .5, .85, 1), (1, 1, .5, .1)))[:, None] + N * (b * (.0, .22, .12)[j] * (1 - t))[:, None]; e = 90 if j == 0 else int(90 * U(.76, .95)); dai_toc(g, D[:e], N[:e], b * (1., .62, .55)[j], O_NGON[int(np.clip(k + (0, -1, 1)[j], 0, 3))], int(seg * (1, .85, .8)[j]), 0, .42, np.array([0, U(-.2, .2), U(-.6, .6)]), vo[:e], .30, kb, U() < .5, o2=O_NGON[3])
    KQ = [tu_hero(D, dy) for D, _, dy, _ in NGON]
    for i, ((D, w, dy, k), (_, C)) in enumerate(zip(NGON, KQ)): g.nh = "hero%d" % i; lua_(C, w * .00254 * .52, k, 2 if w > 17 else 1, 18 if w > 17 else 14)
    for i, (D, w, k) in enumerate(NGON3): g.nh = "phu%d" % i; lua_(deu(D, 60), w, k, 1, 14, .9)
    # nhin tu sau: moi moc lua duoc mot hai lon to chay tu dinh dau len om lung no, gop cac moc canh nhau thanh vai ngon rong; xen vao giua la lon vua, ngon lui dan ra sau
    for j, i in enumerate((0, 0, 1, 3, 2, 5, 5, 15, 8, 13, 9, 11, 16, 18, 20, 22, 23)):
        g.nh = "gay%d_%d" % (j, i); C = KQ[i][1][12:]; k = len(C); s0, f0, _ = gan_mb(C[0]); ngang = abs(C[-1, 0] - C[0, 0]) > .20; a = (.12 + U(0, .2) if ngang else (.30, .55)[j % 2]) + U(0, .3); f1 = f0 + (.20 if ngang else .10) * U(-1, 1) + (.14 if j % 2 else -.06); E = C[int(k * U(.90, 1.)) - 1] + (0, .035, -.01)
        while a > -s0 + .1 and mb(s0 + a, f1)[1] > E[1] - .09: a -= .05          # goc phai o truoc ngon: lon nao cung nga ra sau
        P0 = mb(s0 + a, f1); T0 = nm(nm(mb(s0 + a + .1, f1) - mb(s0 + a, f1)) + .7 * mb_n(s0 + a, f1)); T1 = nm(nm(E - C[int(k * .6)]) + np.array([0, .45, .10])); d = np.linalg.norm(E - P0) * .36; q = np.linspace(0, 1, 60)[:, None]; lua_(P0 * (1 - q) ** 3 + (P0 + T0 * d) * 3 * q * (1 - q) ** 2 + (E - T1 * d) * 3 * q * q * (1 - q) + E * q ** 3, U(.026, .036), NGON[i][3] + 2, 1, 12, 1.1)
    g.nh = "moc"
    for i in range(12): f = (20 + 140 * (i + U(.1, .9)) / 12) * RAD; s0 = U(1.6, 3.4); a = np.linspace(0, 1, 40); C = mb(s0 + a * U(.8, 1.2), f - .10 * a ** 2 + .05 * np.sin(5 * a + i) - (.26, -.20, .16)[i % 3] * a ** 4, 1. + U(.20, .32) * a ** 1.7) + np.outer(a ** 3 * U(.03, .07), (0, -.5, 1)); lua_(C, U(.017, .025), 3 + i % 2, 1, 11, 1.1)
    g.nh = "bay"; AP, AY = np.concatenate([p[:, :2] for p, _ in KQ]), np.concatenate([C[:, 1] for _, C in KQ])
    for D, dy in BAYM: d = np.linalg.norm(AP - np.array(D[0]), axis=1); C = tu_hero(D, dy, y0=AY[d.argmin()] if d.min() < 12 else None)[1]; dai_toc(g, C, song_song(C, nm(np.array([0, -.8, .5]))), .0075, O_BAY[0], 14, 1, .2, mem=.0)
    for i in range(16):          # soi bay manh tren vien
        f = U(30, 150) * RAD; s0 = U(2., 5.2); C = mb(s0 + np.linspace(0, 1, 50) * U(.8, 1.5), f - .25 * np.linspace(0, 1, 50) ** 2 + .10 * np.sin(np.linspace(0, 5, 50) + U(0, 6)), 1 + np.linspace(0, 1, 50) ** 1.5 * U(.14, .30)); C = ra_ngoai(C, mb_n(np.full(50, s0), np.full(50, f)), .05); dai_toc(g, tron(C, 6), song_song(C, mb_n(s0, f)), U(.006, .010), O_BAY[r.integers(2)], 12, 1, .2, mem=.0)

    g.nh = "mep"
    # ---- toc toi hai ben mat na: tu vien sau ma lat ra sau, luon vao trong long khan trum; khong ru xuong duoi chan nanh, khong che song khan
    for q in (1, -1):
        for lop_, n in ((0, 7), (1, 6)):
            for i in range(n):
                a = i / (n - 1); y = -.150 + .235 * a; P = W(np.array([[be(y) * (.90 - .08 * lop_) * q, y, zs(y) - .012 + .040 * lop_]]))[0]; z = P[2]; x1 = .245 + .02 * a; C = deu(np.array([P, (q * (.185 + .012 * a), -.565, z + .012 + U(-.006, .006)), (q * (x1 - .012), -.44 + U(-.01, .01), z + .004), (q * x1, -.30, z - .02), (q * (x1 - .02), -.16, max(z - .07, 2.355))]) + np.array([-.018 * q, .015, 0]) * lop_, 60); C[:, 2] += .010 * np.sin(np.linspace(0, 7, 60) + i * 1.3) * np.linspace(0, 1, 60); vo = nm(np.tile([.45 * q, -.25, -.85], (60, 1)))
                dai_toc(g if lop_ or i > 3 else _Gom2(), C, song_song(C, nm(np.array([q, -.2, -.30])) if lop_ else vo[0]), U(.034, .038) * (.70 if i == 0 else 1.) if lop_ else U(.026, .032), O_NEN if lop_ else O_LON[0][r.integers(2)], 9, 1, .30, np.array([0, U(-.2, .2)]), vo, .8, ((0, 1.), (.7, 1.1), (1., .9)) if lop_ else ((0, .5), (.2, 1.), (.7, .95), (1., .5)), vt=(.02, .30) if lop_ else (.075, .20))          # lop trong dung o nen dac de khong ho khe sang
    g.nh = "phai"
    # ben phai, ngay tren song khan trum: ba lon vat ra sau phu cho cac dai toc giao nhau bi cut, ngon vuot nhon
    for D, w, k in (([(-.300, -.30, 2.775), (-.350, -.20, 2.765), (-.392, -.08, 2.790), (-.412, .03, 2.775), (-.440, .10, 2.790), (-.462, .13, 2.835)], .017, 2), ([(-.315, -.27, 2.715), (-.368, -.16, 2.738), (-.398, -.04, 2.728), (-.412, .08, 2.742), (-.420, .19, 2.700), (-.440, .27, 2.690)], .021, 1), ([(-.325, -.22, 2.690), (-.375, -.10, 2.712), (-.402, .02, 2.712), (-.408, .12, 2.680), (-.425, .20, 2.655)], .017, 2), ([(-.290, -.22, 2.840), (-.350, -.10, 2.822), (-.378, .02, 2.835), (-.400, .13, 2.790), (-.420, .23, 2.750), (-.450, .29, 2.760)], .016, 1)): lua_(tron(deu(np.array(D), 60), 8), w, k, 2, 14, 1.3, ((0, .05), (.42, .06), (.56, .50), (.70, 1.), (.82, .78), (.92, .44), (1., .12)))
    # ---- vong sua: lon them rieng, so ngau nhien rieng
    r2 = np.random.default_rng(77); U2 = r2.uniform; NHON = ((0, .06), (.14, .62), (.34, 1.), (.68, .82), (1., .16))
    g.nh = "sau6"
    for i in range(15):
        f0 = (62 + 58 * le(i, 1.) + U2(-3, 3)) * RAD; s0 = 4.3 + le(i * 7, 1.3); t = np.linspace(0, 1, 90); s = s0 + (9.2 + U2(-.5, .8) - s0) * t; f = (92 * RAD + (f0 - 92 * RAD) * (1 - .30 * t)) + (.050 + .02 * (i % 3)) * np.sin(2 * PI * s / 1.7 + 1.9 * np.sin(1.3 * f0) + U2(-.5, .5)) * ss(0, .3, t); vo = mb_n(s, f); C = ra_ngoai(mb(s, f, 1.03), vo, .058 + .006 * (i % 3)); C = tron(C - vo * (.045 * (1 - ss(0, .16, t)))[:, None], 20)
        c = np.nonzero(C[:, 2] < z_ngon(C[:, 0]) + .10 * le(i, 1.))[0]; e = c[0] if len(c) else 90; dai_toc(g, C[:e], vo[:e], U2(.012, .020), O_LON[(2, 4, 3)[i % 3]][i % 2], 15, 1, .34, np.array([0, U2(-.3, .3), U2(-.4, .4)]), vo[:e], .62, ((0, .05), (.12, .7), (.3, 1.), (.66, .9), (1., .36)), i % 2 == 0, (.06, 1.))
    g.nh = "chai"; dung_cay()          # thai duong trai: mot lop chai xuoi ra sau va hoi xuong duoi, phu cac lon dan cheo
    for i in range(16):
        f0 = np.interp(i / 15, (0, 1), (4, 58)) + U2(-2, 2); s0 = 2.05 + le(i, .9); s1 = s0 + U2(2.3, 3.0); t = np.linspace(0, 1, 80); s = s0 + (s1 - s0) * t; f = (f0 - 13 * t ** 1.2) * RAD + .020 * np.sin(5.5 * t + .25 * i) * t; vo = mb_n(s, f); C = ra_ngoai(mb(s, f, 1.045 + .012 * (i % 3)), vo, .035); d = dai_duong(C) / 79
        p = [cay[-1].ray_cast(Vector(c + n * .16), Vector(-n))[3] for c, n in zip(C, vo)]; noi_ = tron(np.array([max(0, .010 + (.16 - q)) if q else 0 for q in p]).clip(0, .035)[:, None], 10)[:, 0]; a = np.arange(80) * d; C = C + vo * (noi_ * ss(0, .10, a) - .02 * (1 - ss(0, .08, a)))[:, None]
        dai_toc(g, tron(C, 10), vo, U2(.024, .034), O_LON[int(np.clip(tong(C[30], 3.0, .5), 1, 4))][i % 2], 11, 1, .34, np.array([0, U2(-.25, .25)]), vo, .62, NHON, i % 2 == 0)
    g.nh = "trai"          # tren vai trai: cac lon ru qua mep khan trum, che khoang ho giua mep bom va khan; phan duoi theo than
    for i in range(7):
        a = i / 6; D = [(.425 + .02 * a, -.40 + .26 * a, 2.80 + .02 * a), (.468 + .01 * a, -.31 + .27 * a, 2.752 + .012 * a), (.497, -.20 + .24 * a, 2.700 + .008 * a), (.505 - .010 * a, -.08 + .21 * a, 2.662 - .012 * a), (.502 - .032 * a, .03 + .18 * a, 2.622 - .044 * a + .014 * (i % 2))]
        C = tron(deu(np.array(D), 60), 8); vo = nm(np.tile([.80, -.05, .55], (60, 1))); dai_toc(g, C, song_song(C, vo[0]), .033 + .004 * (i % 3), O_LON[1 + i % 2][i % 2], 9, 1, .30, np.array([0, U2(-.2, .2)]), vo, .55, NHON, i % 3 == 0)
    g.nh = "co"          # sau goc nga: lon do tham moc tu mep duoi vo bom, ru xuong va ra sau, luon vao trong long khan trum
    for q in (1, -1):
        for i in range(11):
            a = i / 10; y0 = -.668 + .36 * a ** 1.15 + U2(-.006, .006); xs = np.interp(y0, (-.66, -.60, -.54, -.48, -.42, -.30), (.132, .172, .212, .240, .260, .260)); z1 = np.interp(y0, (-.67, -.60, -.52, -.45, -.38, -.30), (2.172, 2.168, 2.185, 2.235, 2.285, 2.315)) + .035 * (i % 2) + U2(-.008, .008); y1 = y0 + np.interp(y0, (-.67, -.55, -.40), (.098, .055, .030)); x1 = min(np.interp(y1, (-.60, -.54, -.48, -.42), (.148, .160, .185, .215)), xs + .012); z0 = 2.500 - .03 * a
            C = np.array([(q * (xs - .008), y0, z0), (q * (xs + .007), y0 + .004, z0 - .055), (q * (.7 * xs + .3 * x1), y0 + .30 * (y1 - y0), z0 * .55 + z1 * .45), (q * (x1 + .006), y0 + .72 * (y1 - y0), z0 * .24 + z1 * .76), (q * (x1 - .004), y1, z1)]); C = tron(deu(C, 60), 6); C[:, 1] += .006 * np.sin(np.linspace(0, 5, 60) + i * 1.7) * np.linspace(0, 1, 60)
            vo = nm(np.tile([q, -.35, (-.10 if q > 0 else -.55)], (60, 1)).astype(float)); dai_toc(g, C, song_song(C, vo[0]), U2(.028, .038), O_LON[1 if q > 0 and i % 3 else 0][i % 2], 8, 1, .34, np.array([0, U2(-.3, .3)]), vo, .5, ((0, .10), (.14, .85), (.34, 1.), (.68, .80), (1., .16)), i % 3 == 0)
    g.nh = "chaiN"; dung_cay(); r3 = np.random.default_rng(78); U3 = r3.uniform          # soi manh phu len lop chai: song nhe, dam nhat xen ke, cho mang thai duong khong phang lang
    for i in range(26):
        f0 = np.interp(i / 25, (0, 1), (3, 60)) + U3(-2, 2); s0 = 2.0 + le(i, 1.5); s1 = s0 + U3(1.7, 2.6); t = np.linspace(0, 1, 70); s = s0 + (s1 - s0) * t; f = (f0 - 12 * t ** 1.2 + U3(-4, 4) * t) * RAD + .040 * np.sin(6 * t + U3(0, 6)) * ss(0, .4, t); vo = mb_n(s, f); C = ra_ngoai(mb(s, f, 1.05), vo, .038); a = np.arange(70) * dai_duong(C) / 69
        p = [cay[-1].ray_cast(Vector(c + n * .16), Vector(-n))[3] for c, n in zip(C, vo)]; noi_ = tron(np.array([max(0, .007 + (.16 - q)) if q else 0 for q in p]).clip(0, .06)[:, None], 16)[:, 0]; C = C + vo * (noi_ * ss(0, .08, a) - .016 * (1 - ss(0, .06, a)))[:, None]
        dai_toc(g, tron(C, 18), vo, U3(.008, .014), O_LON[int(np.clip(tong(C[30], 3.0, .3) + (1, -1.4, 0)[i % 3], 0, 4))][i % 2], 11, 1, .40, np.array([0, U3(-.3, .3), U3(-.4, .4)]), vo, .55, NHON, i % 2 == 0)
    loc_khuat(g); bo_le(g)
    for V in [V for V, l in zip(g.V, g.L) if l not in ("trai", "co")]: V[:, 2] += .045 * ss(.36, .51, V[:, 0]) * ss(2.86, 2.70, V[:, 2]) * ss(-.62, -.45, V[:, 1]) * ss(.26, .12, V[:, 1]) + .055 * ss(.46, .60, V[:, 0]) * ss(2.72, 2.60, V[:, 2]) * ss(-.62, -.45, V[:, 1]) * ss(.26, .12, V[:, 1])          # ngon toc ben trai nam tren dau su tu vai, khong chui vao khi hat dau
    M = bpy.data.materials.get("MB_" + ten) or it_bong(game_material(ten, True, True), .22); o = g.xong(ten, M); P = verts(o)
    if "--dai" in sys.argv: o.data.attributes.new("dai", "INT", "POINT").data.foreach_set("value", np.repeat(np.arange(len(g.V)), [len(V) for V in g.V]).astype(np.int32)); open(next(a[7:] for a in sys.argv if a.startswith("--bang=")), "w").write("\n".join("%d %s %d" % (i, l, len(V)) for i, (l, V) in enumerate(zip(g.L, g.V))))          # chi thu: danh so tung dai
    print("BOM", tris(o), "tam giac", P.min(0).round(2), P.max(0).round(2))
    # trong so: theo dau va cac chuoi mane; phan nam tren ao choang, canh cung va khan thi theo than de khi hat dau khong quet qua day deo
    XB = ["head"] + ["mane_%s_%02d" % (k, i) for k in "mlr" for i in (1, 2, 3)] + ["mane_t_01", "neck_01", "spine_03"]; D = np.stack([seg_dist(P, *BONE[k]) * {"head": .75}.get(k, 1) for k in XB[:-2]], 1) + 1e-4; Q = (D.min(1, keepdims=True) / D) ** 4.; Q /= Q.sum(1, keepdims=True); k = np.maximum(.90 * ss(2.60, 2.12, P[:, 2]) * ss(.18, .34, P[:, 1]), .62 * ss(.24, .46, np.abs(P[:, 0])) * ss(2.94, 2.72, P[:, 2]) * ss(-.62, -.40, P[:, 1]))[:, None]; nh = np.repeat(np.array(g.L), [len(V) for V in g.V]); k[nh == "trai", 0] = .65 * ss(2.77, 2.62, P[nh == "trai", 2]); co = .95 * ss(2.40, 2.17, P[:, 2]) * (nh == "co"); k[nh == "co", 0] = 0          # toc tua tren khan trum hai ben cung theo than mot phan: hat dau khong ho khoang rong
    Q = np.concatenate([Q * (1 - k - co[:, None]), .45 * co[:, None], k + .55 * co[:, None]], 1); np.put_along_axis(Q, np.argsort(-Q, 1)[:, 4:], 0, 1); Q[Q < .02] = 0; return set_weights(o, XB, Q / Q.sum(1, keepdims=True))


def canh():
    """cac bo phan that da luu cua boss (thieu thi dung khoi xam) de xem dau trong tong the"""
    a = [k for k in ("nguc", "choang", "lung", "tay", "chan", "dao") if load_part(k)]; return None if len(a) == 6 else ghost(skip=("dau", *a))


if __name__ == "__main__" and not THUBOM: ve_lua(); LUA = lua(); OB = [MAT, HAM, LUA]
if THUBOM and "--giu" in sys.argv: pass
else: ve_toc()
BOM = bom(); OB = OB + [BOM]
canh(); c_ = (0, -.70, 2.52)
if NHO: print("TONG", sum(map(tris, OB)))
if "--luu" in [a.split("=")[0] for a in sys.argv]: bpy.data.libraries.write(next(a[6:] for a in sys.argv if a.startswith("--luu=")), set(OB), path_remap="ABSOLUTE", fake_user=True); sys.exit(0)          # chi thu: ghi bom ra tep nhap
if THUBOM: shoot("_dau_gan", px=1100, center=c_, width=.80, dir=(-.35, -1, .02)); shoot("_dau_the", "the", px=1665); shoot("_dau_rear", "rear", px=1650); shoot("_dau_side", "side", px=1650); shoot("_dau_sau", px=1100, center=(0, .3, 2.60), width=1.5, dir=(0, 1, 0)); shoot("_dau_tren", px=1100, center=(0, 0, 2.7), width=1.4, dir=(.5, .9, .75)); shoot("_dau_ben2", px=1100, center=(0, -.40, 2.65), width=1.4, dir=(1, -.8, .15)); shoot("_dau_ben3", px=1100, center=(0, -.40, 2.65), width=1.4, dir=(-1, -.8, .15)); sys.exit(0)
shoot("_dau_the", "the", px=1665); shoot("_dau_dien", px=1000, center=(0, -.6, 2.62), width=1.2, dir=(0, -1, .05)); shoot("_dau_gan", px=1100, center=c_, width=.62, dir=(-.35, -1, .02)); shoot("_dau_ben", px=1100, center=(0, -.25, 2.62), width=1.5, dir=(1, 0, 0)); shoot("_dau_gan2", px=1100, center=c_, width=.62, dir=(.55, -1, .12)); shoot("_dau_sau", px=1100, center=(0, .3, 2.60), width=1.5, dir=(0, 1, 0)); shoot("_dau_ben2", px=1100, center=(0, -.40, 2.65), width=1.3, dir=(1, -.8, .15))
if NHO: shoot("_dau_nga1", px=900, center=(.30, -.62, 2.42), width=.62, dir=(.5, 1, .3)); shoot("_dau_nga2", px=900, center=(0, -.70, 2.45), width=1.0, dir=(.05, -.25, 1)); shoot("_dau_tren", px=1100, center=(0, 0, 2.7), width=1.4, dir=(.5, .9, .75)); shoot("_dau_ben3", px=1100, center=(0, -.40, 2.65), width=1.4, dir=(-1, -.8, .15)); shoot("_dau_rear", "rear", px=1650); shoot("_dau_side", "side", px=1650); print("TONG", sum(map(tris, OB))); sys.exit(0)
finish("dau", OB, 68000)
