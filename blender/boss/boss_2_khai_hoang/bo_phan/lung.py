"""Bo phan 'lung' cua Boss 2: cung chien khong lo (hai dau vuot vang), 6 can giao / co gay, 7 mui ten, day cung dut, dai lua, day deo va dum vai buoc sau lung.
python chay.py bo_phan/lung.py            dung het, nuong 2048, luu parts/lung.blend
python chay.py bo_phan/lung.py xep        giu anh da nuong trong tex/, chi dung lai hinh (day, vai, vet dam bam theo parts/choang.blend; can p1 p2 va vai lon toc che goc bam theo parts/dau.blend; ten xuyen ao bam theo parts/nguc.blend) roi luu. Chi dung khi hinh va UV cua ban thap khong doi
python chay.py bo_phan/lung.py can|nuong|nhanh|dau    chi xem thu, khong luu"""
from kim_loai import *
from long_vai import *
from long_vai import _noi, _ts, _tai
THU = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
XEM = THU[0] if THU else ""; CO = int(os.environ.get("CO", 2048))
V3 = lambda *a: np.array(a, float)
ARROW = (*ARROW[:3], (V(.20, .36, 2.25), V(.55, .73, 2.00)), *ARROW[4:])          # ten nay nam cheo tren cung nhu rear.png, khong song song voi than cung
POLE = {**POLE, "p4": (V(.30, .28, 2.19), V(1.08, 1.02, 2.75), *POLE["p4"][2:])}          # p4 nang ngon len de thay sau vai trai khi nhin truoc (front.png: x 1.07, z 2.80; side.png thap hon): lay giua
POLE = {**POLE, "p1": (V(-.20, -.02, 2.42), *POLE["p1"][1:]), "p2": (V(.20, -.04, 2.40), *POLE["p2"][1:])}          # hai can dai: giu ngon va do nghieng nhin truoc, day goc ra phia truoc de than can chui thang vao long bom (rear.png: khuat sau toc tu z ~2.8) thay vi nam doc tren mat toc


# ================================================================== 1. hai dau cung: nan trong mat phang anh (px cua anh cat tu chinh.png), day doi xung hai mat
def _vong(k, c, d, R, r, dep=1.35, kk=.0025):
    """Vanh tron (torus dep) quanh truc d tai c, ban kinh R, day r."""
    c, d = np.array(c, F4), np.array(d, F4); d = d / np.linalg.norm(d); m = R + r + .01
    def f(P): q = P - c; z = q @ d; h = np.linalg.norm(q - z[..., None] * d, axis=-1); return np.hypot(h - R, z / dep) - r
    k.ham(f, c - m, c + m, kk)


def dau_tren(v):
    """Dau tren: sung lua gothic (px cua anh cat 5x tu chinh.png, goc cat 330, 40). He rieng: x = be day (doi xung), y = ngang anh, z = len; goc o = cho noi voi than cung.
    Co thang manh, than nay dan roi xoe thanh mao rong: ngon lua dai vut len, luoi giua ngan om sat no, moc lon quat ra ngoai va cup xuong; ba gai tach roi duoi moc."""
    S = 2480.; k = Khoi((0, -.330, -.052), (.062, .078, .540), v); p = lambda x, y, t=0.: (t, (x - 838) / S, (1360 - y) / S)

    def lon(C, w, h=None, **kw): k.loc([p(*c) for c in C], [a / S for a in w], h, nor=(1, 0, 0), **{**dict(ranh=2, sau=.40, k=.0035), **kw})
    lon([(864, 1470), (846, 1400), (814, 1300), (766, 1190), (712, 1060), (672, 910), (640, 760), (556, 610), (450, 490)], [88, 90, 84, 98, 134, 134, 128, 104, 40], [.034, .034, .032, .035, .038, .035, .029, .019, .008], ranh=0)          # loi
    # ngon lua tren: dai nhat, vut len roi cong nhe nguoc lai
    lon([(782, 960, .006), (748, 790, .012), (668, 610, .012), (556, 440, .009), (456, 290, .005), (402, 184, .001), (394, 122, .0), (412, 70, .0)], [36, 56, 76, 80, 66, 44, 24, 3], [.024, .029, .027, .022, .016, .011, .007, .0015], ranh=2, sau=.30)
    lon([(806, 860), (760, 680), (668, 506), (558, 350), (474, 224), (432, 134), (422, 84)], [16, 26, 28, 27, 21, 11, 3], [.018, .022, .019, .014, .010, .006, .0015], ranh=0)          # song mep phai
    lon([(690, 760, .032), (606, 600, .031), (496, 450, .023), (412, 336, .014), (372, 262, .006)], [10, 16, 18, 14, 3], [.010, .013, .012, .009, .0015], ranh=0)          # soi noi giua hai luoi
    # luoi giua: ngan, chong len ngon tren, dau cuon
    lon([(716, 930, .026), (660, 770, .033), (566, 612, .032), (456, 474, .025), (376, 376, .017), (330, 312, .011), (318, 258, .004)], [24, 44, 54, 52, 42, 27, 5], [.014, .020, .019, .015, .011, .008, .0015], ranh=2, sau=.34)
    lon([(622, 700, .038), (530, 584, .036), (430, 482, .028), (356, 416, .018), (306, 380, .007)], [12, 20, 23, 17, 4], [.010, .013, .012, .009, .0015], ranh=0)
    # moc lon: roi than o nua chieu cao, quat ngang, ngon cup xuong nhu vuot
    lon([(712, 1000, .026), (656, 850, .035), (566, 704, .036), (450, 594, .030), (324, 530, .021), (212, 510, .012), (134, 524, .004), (88, 566, .0)], [20, 42, 56, 58, 48, 34, 18, 3], [.014, .021, .021, .018, .014, .010, .006, .0015], ranh=2, sau=.34)
    lon([(600, 790, .024), (510, 680, .022), (410, 610, .012), (310, 572, .004)], [40, 44, 34, 4], [.022, .019, .013, .002], ranh=0)          # bung moc
    # la toi duoi moc va ba gai tach roi o mep ngoai, xoe nhe sang hai mat
    lon([(640, 960, .012), (560, 850, .016), (500, 760, .014), (470, 680, .006)], [60, 70, 52, 14], [.026, .024, .017, .006], ranh=3, sau=.30)
    lon([(560, 770, .004), (480, 712, .008), (430, 684, .004), (378, 664, .0)], [54, 40, 22, 2], [.020, .015, .009, .0015], ranh=1, sau=.25)
    lon([(580, 880, .014), (504, 812, .020), (446, 784, .020), (388, 772, .017)], [56, 38, 20, 2], [.018, .013, .008, .0015], ranh=1, sau=.25)
    lon([(626, 1110, .010), (556, 1010, .017), (496, 966, .021), (426, 948, .019)], [62, 44, 21, 2], [.016, .013, .008, .0015], ranh=1, sau=.25); lon([(600, 1150, 0), (560, 1080, 0), (536, 1010, 0), (520, 940, 0)], [20, 24, 20, 3], [.0050, .0060, .0050, .0015], ranh=0, k=.0015)
    # khe doc o canh ngoai (thay khi nhin tu +-X)
    for C in ([(470, 560), (560, 640), (596, 700)], [(400, 640), (470, 690), (540, 742)], [(470, 730), (530, 800), (556, 880)]): k.loc([p(x, y + 8, .0085) for x, y in C], [.0008, *[.0024] * (len(C) - 2), .0008], .010, nor=(0, .7, .7), k=.0015, am=True)
    # la cuon om mat bau duc
    lon([(600, 830, .028), (580, 940, .036), (600, 1050, .040), (658, 1140, .040), (742, 1214, .036)], [16, 32, 38, 32, 12], [.013, .017, .018, .015, .008], ranh=2, sau=.34)
    lon([(646, 850, .038), (652, 940, .043), (644, 1010, .046), (662, 1066, .046)], [9, 15, 16, 6], [.009, .012, .012, .007], ranh=0)
    lon([(752, 850, .036), (760, 930, .042), (730, 1000, .046), (672, 1046, .048), (634, 1042, .046)], [13, 17, 17, 13, 4], [.011, .014, .014, .011, .005], ranh=0)
    lon([(806, 890, .020), (846, 1000, .027), (862, 1110, .031), (846, 1220, .032)], [18, 26, 25, 11], [.013, .016, .016, .009], ranh=2, sau=.32)
    k.cau(p(694, 912, .046), (.017, 24 / S, 66 / S), k=.002, am=True)          # hoc toi hinh giot
    a = np.linspace(0, 2 * np.pi, 41); k.cau(p(752, 1122, .052), (.018, 54 / S, 66 / S), k=.002, am=True); el = lambda rx, ry, t: [p(752 + rx * math.cos(b) + .16 * ry * math.sin(b), 1122 - ry * math.sin(b), t) for b in a]
    k.loc(el(68, 84, .042), 17 / S, .009, nor=(1, 0, 0), k=.002, tho=True); k.loc(el(41, 54, .036), 7 / S, .004, nor=(1, 0, 0), k=.0015, tho=True); k.loc([p(738, 1172, .034), p(760, 1130, .038), p(748, 1086, .034)], [3 / S, 14 / S, 3 / S], .007, nor=(1, 0, 0), k=.0015)
    # num cuon ben phai va vau buoc day cung
    b = np.linspace(-1.3, 4.4, 26); lon([(846 + (27 - 3.6 * i) * math.cos(i), 890 - (27 - 3.6 * i) * math.sin(i), .0) for i in b], [13] * 20 + [11, 10, 9, 8, 7, 6], .017, ranh=0, tho=True)
    lon([(716, 668), (764, 628), (802, 598)], [34, 22, 17], [.018, .013, .010], ranh=0); k.cau(p(810, 592), (.0125, .0090, .0090), k=.002)
    # vanh om than cung
    d = np.array(p(786, 1180)) - np.array(p(846, 1400)); c = lambda y: np.array(p(838 + (y - 1360) * .27, y))
    for y, R, r in ((1232, .0365, .0045), (1262, .0350, .0030), (1348, .0360, .0050), (1412, .0375, .0065)): _vong(k, c(y), d, R, r)
    for i in range(9): g = np.pi * i / 8; u = np.array([math.sin(g), 0, 0]) + math.cos(g) * np.array([0, d[2], -d[1]]) / np.linalg.norm(d); k.cau(c(1305) + u * .0352, (.0050, .0050, .0085), k=.0015)          # hat quanh co
    return [*k.mang(), *k.mang(3, 1, None, .0006)]


def dau_duoi(v):
    """Dau duoi cung: dau cham dai ~15 cm noi thang theo than cung (co khia bong, la acanthus om, cuon oc o mep duoi), roi ba lon long co ranh ap sat nhau, cung cuon xuong va cung chum ve MOT ngon (khong xoe thanh ngon tay). px cua anh cat 4x tu chinh.png (goc cat 1010, 780). Goc o cho noi, huong ra = +y -z."""
    S = 1950.; k = Khoi((0, -.045, -.200), (.052, .305, .065), v); p = lambda x, y, t=0.: (t, (x - 745) / S, (440 - y) / S)

    def lon(C, w, h=None, **kw): k.loc([p(*c) for c in C], [a / S for a in w], h, nor=(1, 0, 0), **{**dict(ranh=2, sau=.40, k=.003), **kw})
    lon([(670, 414), (745, 440), (830, 469), (910, 496), (990, 524), (1060, 554)], [68, 66, 74, 73, 58, 44], [.034, .034, .036, .034, .028, .022], ranh=0)          # loi dau cham
    for y0, y1, t in ((-62, -58, .007), (-38, -35, .024), (-10, -9, .034), (21, 18, .031), (50, 44, .015)): lon([(794 - y0 * .3, 455 + y0, t * .85), (850, 474 + (y0 + y1) * .54, t + .003), (906, 494 + y1, t + .001), (956, 512 + y1 * .72, t - .005)], [9, 18, 17, 7], [.010, .014, .013, .007], ranh=0, k=.0018)          # khia bong
    # dai long: mot khoi dai thon dan, vuon tiep theo than cung roi cuon xuong; moi lon di theo cung mot duong giua (a = lech ngang theo phan be rong, > 0 la mep lung) nen ap sat nhau va tu chum ve MOT ngon
    G = ((990, 524), (1066, 550), (1142, 582), (1210, 624), (1256, 680), (1258, 736), (1218, 774), (1156, 794)); m = 41; g = np.linspace(0, 1, m); t_ = np.linspace(0, 1, len(G)); G_ = spline(np.array(G, float), m); W_ = np.interp(g, t_, (56, 56, 55, 54, 48, 35, 18, 3)); H_ = np.interp(g, t_, (.027, .026, .025, .023, .019, .014, .008, .0015)); T_ = np.gradient(G_, axis=0); T_ /= np.linalg.norm(T_, axis=1)[:, None]; n_ = np.stack([T_[:, 1], -T_[:, 0]], 1)

    def long_(a, be, day, cao, u0=0., u1=1., xoan=.16, **kw):
        """mot lon tu u0 toi u1 doc duong giua: be, day = phan be rong va be day cua khoi; cao = lon noi len bao nhieu phan be day"""
        u = np.linspace(u0, u1, 13); q = (u - u0) / (u1 - u0); f = lambda X: np.interp(u, g, X); lech = np.interp(q, np.linspace(0, 1, np.size(a)), np.ravel(a)) + xoan * np.sin(q * 5.2) * (1 - q); c = np.stack([f(G_[:, i]) + f(n_[:, i]) * f(W_) * lech for i in (0, 1)], 1); v = np.interp(q, [0, .12, .75, 1], [.35, 1, .85, 1 if u1 == 1 else .06]); lon([(x, y, z) for (x, y), z in zip(c, f(H_) * cao)], np.maximum(f(W_) * be * v, 2), np.maximum(f(H_) * day * v, .0015), **kw)
    long_(0, 1., 1., 0., xoan=0., ranh=0)
    long_(.64, .38, .80, .46, ranh=2, sau=.55); long_(.02, .36, .66, .80, ranh=2, sau=.55); long_(-.62, .36, .70, .52, ranh=2, sau=.55)          # ba lon chinh
    long_(.32, .16, .30, 1.10, .12, .94, ranh=0, k=.0015); long_(-.30, .15, .30, 1.05, .16, .90, ranh=0, k=.0015)          # soi le trong khe giua cac lon
    long_((.80, 1.02, .72), .26, .46, .16, .22, .84, xoan=0., ranh=1, sau=.3, k=.002); long_((-.80, -1.0, -.70), .24, .44, .20, .24, .78, xoan=0., ranh=1, sau=.3, k=.002)          # hai lon ngan om mep, ngon ap sat khoi: vien so le nhu long that
    # la acanthus om cho dau cham chuyen sang dai long
    lon([(900, 432, .006), (972, 446, .015), (1050, 474, .018), (1126, 522, .012)], [14, 26, 23, 3], [.010, .015, .013, .002], ranh=2, sau=.36); lon([(912, 492, .030), (976, 512, .034), (1040, 540, .033), (1104, 584, .024)], [12, 27, 23, 3], [.012, .015, .012, .002], ranh=2, sau=.36)
    k.loc([p(x, y, .0085) for x, y in ((880, 408), (980, 424), (1084, 466), (1176, 516), (1252, 580), (1306, 666), (1304, 726))], [.0008, .0022, .0024, .0024, .0024, .0022, .0008], .010, nor=(0, .7, .7), k=.0015, am=True)          # khe doc song lung
    for x0, y0, R, t in ((968, 570, 44, .022), (1038, 596, 30, .017)):          # hai cuon oc o mep duoi
        b = np.linspace(-2.8, 5.4, 40); q = (b + 2.8) / 8.2; k.cau(p(x0, y0, t - .014), (.022, R / S, R / S), k=.003); lon([(x0 + R * (1 - .80 * u) * math.cos(i), y0 + R * (1 - .80 * u) * math.sin(i), t + .007 * u) for i, u in zip(b, q)], np.linspace(.40, .24, 40) * R, .013, ranh=0, tho=True); k.cau(p(x0, y0, t + .008), (.010, .24 * R / S, .24 * R / S), k=.0015)
    d = np.array(p(850, 474)) - np.array(p(745, 438)); c = lambda x: np.array(p(x, 440 + (x - 745) * .34))
    for x, R, r in ((722, .0360, .0055), (756, .0365, .0070), (790, .0350, .0042)): _vong(k, c(x), d, R, r)
    return [*k.mang(), *k.mang(3, 1, None, .0005)]


def _mem(o):
    """-> f(X, n): lam mem mang X tren dinh cua o, n lan trung binh canh ke."""
    from kim_loai import _lang
    n = len(o.data.vertices); E = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", E); a, b = E[::2], E[1::2]; d = np.maximum(np.bincount(a, minlength=n) + np.bincount(b, minlength=n), 1).astype(float); return lambda X, k: _lang(X, a, b, d, k)


def dau_cung(ten, fn, mat, v=.0018):
    """-> (ban cao da mon, ban tho). Con trong he rieng."""
    from kim_loai import _nho
    v1, q1, v2, q2 = _nho(ten, fn, v); o = luoi(ten + "_cao", v1, q1, mat); mem = _mem(o); deform(o, lambda P, N: mem(P, 4)); deform(o, lambda P, N: P + N * (.0007 * fbm(P, 70, 3, seed=3) + .0008 * bua(P, 56, 4))[:, None]); mon(o, nho=2.6, to=9.)          # mem: xoa bac o luoi trong ranh hep (truoc day thanh vet dut doan)
    c = np.empty(len(v1) * 4, F4); o.data.color_attributes["mon"].data.foreach_get("color", c); c = c.reshape(-1, 4)[:, :3].astype(float); paint(o, "mon", np.stack([mem(c, 2)[:, 0], mem(c, 7)[:, 1], c[:, 2]], 1)); return o, luoi(ten + "_thap", v2, q2)


# ================================================================== 2. truc can va luoi nhanh
class Truc:
    """Duong giua cua mot can: C, T, N, B day theo chieu dai s (met). cong: do cong tu nhien nho."""
    def __init__(s, P, cong=0., seed=1, up=(0, 0, 1)):
        C = spline(P, 1500) if len(P) > 2 else np.linspace(P[0], P[1], 1500); u = np.linspace(0, 1, 1500); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; s.L = L[-1]; s.s = np.linspace(0, s.L, 700); C = np.stack([np.interp(s.s, L, C[:, i]) for i in range(3)], 1)
        if cong: T, N, B = frames(C, up); r = np.random.default_rng(seed); u = s.s / s.L; f = lambda: cong * (np.sin(u * math.pi * r.uniform(1.2, 2.2) + r.uniform(0, 6)) + .4 * np.sin(u * math.pi * r.uniform(4, 6) + r.uniform(0, 6))); C = C + N * (f() * (.3 + .7 * u))[:, None] + B * (f() * (.3 + .7 * u))[:, None]
        s.C = C; s.T, s.N, s.B = frames(C, up)

    def lay(s, x):
        """C, T, N, B tai s = x (mang tuy y), ngoai khoang thi keo thang."""
        x = np.asarray(x, float); q = np.clip(x, 0, s.L); f = lambda M: np.stack([np.interp(q, s.s, M[:, i]) for i in range(3)], -1); T = f(s.T); return f(s.C) + T * (x - q)[..., None], T, f(s.N), f(s.B)

    def diem(s, x, a, r):
        """Diem o vi tri doc x, goc a (radian), cach truc r (cac mang cung co)."""
        C, T, N, B = s.lay(x); return C + (N * np.cos(a)[..., None] + B * np.sin(a)[..., None]) * np.asarray(r)[..., None]

    def tai_x(s, x): return s.s[np.argmin(np.abs(s.C[:, 0] - x))]


def vo(ten, X, mat=None, kin=True, day=False, uv=None):
    """Luoi nhanh tu mang (m, n, 3); kin: noi vong theo n; day: bit hai dau. uv (m, n + kin, 2)."""
    m, n = X.shape[:2]; w = n if kin else n - 1; i, j = np.meshgrid(np.arange(m - 1), np.arange(w), indexing="ij"); q = (j + 1) % n; F = np.stack([i * n + j, i * n + q, (i + 1) * n + q, (i + 1) * n + j], -1).reshape(-1, 4); V = X.reshape(-1, 3)
    if day: k = len(V); V = np.vstack([V, X[0].mean(0), X[-1].mean(0)]); j = np.arange(n); q = (j + 1) % n; F = np.vstack([F, np.stack([j * 0 + k, j * 0 + k, q, j], 1)[:, [0, 2, 3, 3]] * 0 + np.stack([j * 0 + k, q, j, j], 1), np.stack([j * 0 + k + 1, (m - 1) * n + j, (m - 1) * n + q, (m - 1) * n + q], 1)])
    if day:          # mat tam giac nam rieng
        o = mesh_tron(ten, V, F[:-2 * n], np.vstack([F[-2 * n:-n, :3], F[-n:, :3]]), mat)
    else: o = luoi(ten, V, F, mat)
    if uv is not None: i, j = i.ravel(), j.ravel(); U = np.stack([uv[i, j], uv[i, j + 1], uv[i + 1, j + 1], uv[i + 1, j]], 1).reshape(-1, 2); o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", U.astype(F4).ravel())
    return o


def mesh_tron(ten, V, Q, T, mat=None):
    """Luoi tron mat 4 canh Q va 3 canh T, nhanh."""
    V = np.asarray(V, F4); me = bpy.data.meshes.new(ten); nq, nt = len(Q), len(T); me.vertices.add(len(V)); me.vertices.foreach_set("co", V.ravel()); me.loops.add(nq * 4 + nt * 3); me.loops.foreach_set("vertex_index", np.r_[np.asarray(Q, np.int32).ravel(), np.asarray(T, np.int32).ravel()]); me.polygons.add(nq + nt)
    me.polygons.foreach_set("loop_start", np.r_[np.arange(nq) * 4, nq * 4 + np.arange(nt) * 3].astype(np.int32)); me.polygons.foreach_set("use_smooth", np.ones(nq + nt, bool)); me.update(calc_edges=True)
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(ten, me); bpy.context.scene.collection.objects.link(o); return o


# ================================================================== 3. vat lieu rieng: go cu, da than cung, soi day
def go(ten="Go", toi="#1F1A15", nen="#4F473E", sang="#8A8172"):
    """Go giao cu xam nau, van doc theo can (toa do 'td'), 'tuoi' = tho go moi gay."""
    n = Nut(ten); n.co = n.attr_color("td"); from kim_loai import _ct; c, q = _ct(n); g = lambda h: srgb(h); a, b, d = n.noise(62, 6, .62, .5), n.noise(170, 5, .65), n.noise(16, 4, .6, .6)
    m = n.mix(g(toi), g(nen), n.ramp(n.mix(n.mix(a, b, .45), d, .25), (.36, 0), (.62, 1))); m = n.mix(m, g(sang), n.math("MULTIPLY", n.ramp(b, (.52, 0), (.70, 1)), .55)); m = n.mix(m, g("#4A2F20"), n.math("MULTIPLY", n.ramp(d, (.52, 0), (.70, 1)), .45)); m = n.mix(m, g("#B0A28A"), n.math("MULTIPLY", c, .55))
    t = n.attr("tuoi"); m = n.mix(m, n.mix(g("#3E3024"), g("#93816A"), n.ramp(b, (.35, 0), (.62, 1))), n.math("MULTIPLY", t, .8)); m = n.mix(m, g("#0C0907"), n.math("MULTIPLY", q, .88))
    return n.xong(m, n.mix(.86, .62, c), 0., n.math("ADD", n.math("MULTIPLY", a, .6), n.math("MULTIPLY", b, .5)), .55, .0016)


def son_cung(ten="SonCung", toi="#1C1413", nen="#40302C", sang="#6E564C", do="#4A2A22"):
    """Go son mai than cung: nau den anh tim, bong mo, van tho mo doc than; son mon lo go o canh va vet xuoc. Thuoc tinh 'do_' = doan duoi nau do."""
    n = Nut(ten); from kim_loai import _ct, _xuoc, _phu; c, q = _ct(n); x = _xuoc(n); g = srgb; s = n.attr("do_"); w, u = n.noise(60, 6, .7), n.noise(7, 5, .6, .4); t = n.co; n.co = n.attr_color("td"); v, vm = n.noise(42, 5, .62, .3), n.noise(130, 4, .6); n.co = t
    k = n.ramp(n.mix(n.mix(u, v, .55), vm, .22), (.36, 0), (.64, 1)); m = n.mix(n.mix(g(toi), g(nen), k), n.mix(g("#22110D"), g(do), k), s); m = n.mix(m, g(sang), n.math("MULTIPLY", n.ramp(v, (.60, 0), (.74, 1)), .22))
    mo = n.math("MULTIPLY", c, n.ramp(w, (.38, .0), (.62, 1.))); m = n.mix(m, g("#7D5F47"), n.math("MULTIPLY", mo, .75)); m = n.mix(m, g("#8A776C"), n.math("MULTIPLY", x, .35)); m = n.mix(m, g("#080606"), n.math("MULTIPLY", q, .75))
    r = n.mix(n.ramp(w, (.3, .34), (.7, .50)), .66, mo); r = n.mix(r, .8, q); m, r, mt = _phu(n, m, r, 0., q, 0., .22, None); return n.xong(m, r, mt, n.math("ADD", n.math("MULTIPLY", vm, .25), n.math("SUBTRACT", n.math("MULTIPLY", w, .35), n.math("MULTIPLY", x, .5))), .30, .0010)


def dong_cung(ten="DongCung"):
    """Vang dong cu, mo hon dong() chung: ranh nau dam lien mach, canh chi hoi sang, be mat nham."""
    n = Nut(ten); from kim_loai import _ct, _xuoc, _phu, _dong; c, q = _ct(n); q = n.math("MULTIPLY", q, .48); m, r, mt, h = _dong(n, n.math("MULTIPLY", c, .58), q, n.math("MULTIPLY", _xuoc(n), .5), .42, .10, .86); m = n.mix(m, srgb("#6F5A3B"), n.math("MULTIPLY", n.noise(9, 4, .6), .45)); r = n.math("ADD", n.math("MULTIPLY", r, .78), .17); m, r, mt = _phu(n, m, r, mt, q, 0., .22, None); return n.xong(m, r, mt, h, .26, .0014)


def soi_day(ten="SoiDay", toi="#261F17", nen="#574D3E", sang="#807460"):
    n = Nut(ten); from kim_loai import _ct; c, q = _ct(n); u, w = n.noise(14, 5, .6), n.noise(260, 4, .7); m = n.mix(srgb(toi), srgb(nen), n.ramp(n.mix(u, w, .45), (.34, 0), (.62, 1))); m = n.mix(m, srgb(sang), n.math("MULTIPLY", c, .6)); m = n.mix(m, srgb("#0F0B08"), n.math("MULTIPLY", q, .8)); return n.xong(m, .9, 0., w, .6, .0012)


def vai_quan(ten="VaiQuan", toi="#27221E", nen="#5A524A", sang="#8A8073"):
    """Gie quan can giao, than cung: soi det tho xam nau."""
    n = Nut(ten); from kim_loai import _ct; from long_vai import _soi_det; c, q = _ct(n); d = _soi_det(n, (1, 1)); u, w = n.noise(8, 6, .65, .5), n.noise(120, 5, .7); m = n.mix(srgb(toi), srgb(nen), n.ramp(n.mix(u, w, .35), (.36, 0), (.62, 1))); m = n.mix(m, srgb("#4A2E28"), n.math("MULTIPLY", n.ramp(n.noise(11, 5, .6), (.52, 0), (.66, 1)), .32)); m = n.mix(m, srgb(sang), n.math("MULTIPLY", c, .6)); m = n.mix(m, srgb("#0C0A08"), n.math("MULTIPLY", q, .9)); m = n.mix(m, (0, 0, 0), n.math("MULTIPLY", n.math("SUBTRACT", 1, d), .14)); return n.xong(m, .92, 0., n.math("ADD", n.math("MULTIPLY", d, .45), w), .6, .0012)


VL = {}
def vl(k):
    if k not in VL: VL[k] = dict(go=go, da=son_cung, day=soi_day, cung=lambda: soi_day("DayCung", "#241E17", "#5C5344", "#8F846F"), vai=vai_quan, lua=lambda: vai_quan("LuaQuan", "#2E1F22", "#60494A", "#8E7472"), dong=dong_cung, sat=lambda: sat("SatLg", cu=.5, gi=.45), xuong=lambda: soi_day("Xuong", "#2B2620", "#8C8474", "#C9C0AC"))[k]()
    return VL[k]


# ================================================================== 4. chi tiet cao tren can
def cuon_day(ten, tr, s0, s1, r, rs, seed=0, loi=1.02, mat="day", ps=.30):
    """Day thung quan sat nhau quanh truc tr tu s0 toi s1; r(s) ban kinh can; rs ban kinh soi. Hinh hoc that, co xoan."""
    q = np.random.default_rng(seed); vong = (s1 - s0) / (2 * rs * loi); L = vong * 2 * np.pi * (r((s0 + s1) / 2) + rs); m = int(L / (rs * .55)); k = np.linspace(0, 1, m); a = 2 * np.pi * vong * k + seed; s = s0 + rs + (s1 - s0 - 2 * rs) * k + rs * .35 * np.sin(a * .73 + seed) * perlin(np.stack([k * vong * .8, 0 * k, 0 * k + seed], 1)); n = 10; b = np.linspace(0, 2 * np.pi, n, False)
    C, T, N, B = tr.lay(s); d = N * np.cos(a)[:, None] + B * np.sin(a)[:, None]; rr = rs * (1 + .10 * perlin(np.stack([k * vong * 3, 0 * k + 5, 0 * k + seed], 1))); sk = np.arange(m) * L / m; f = (1 + .24 * np.cos(3 * b[None] - 2 * np.pi * sk[:, None] / (rs * 5.2))) * rr[:, None]
    O = C + d * (r(s) + rs * .72)[:, None]; X = O[:, None] + d[:, None] * (np.cos(b)[None] * f)[..., None] + T[:, None] * (-np.sin(b)[None] * f)[..., None]; o = vo(ten, X, vl(mat)); return mon(o, nho=1.6, to=4., canh=.8, khe=.75)


def soi_thung(ten, C, r, mat="day", n=12, xoan=5.2, buoc=None):
    """Day thung ba tao doc duong C."""
    t = Truc(C); m = int(t.L / (buoc or r * .5)); s = np.linspace(0, t.L, m); b = np.linspace(0, 2 * np.pi, n, False); R = np.interp(s / t.L, np.linspace(0, 1, np.size(r)) if np.ndim(r) else [0, 1], r if np.ndim(r) else [r, r]); f = (1 + .18 * np.cos(3 * b[None] - 2 * np.pi * s[:, None] / (np.mean(R) * xoan))) * R[:, None]
    return mon(vo(ten, t.diem(np.repeat(s[:, None], n, 1), np.repeat(b[None], m, 0), f), vl(mat), day=True), nho=1.6, to=4., khe=.7)


def quan_vai(ten, tr, s0, s1, r, rong=.05, cao=.004, seed=0, mat="vai", nghieng=1.):
    """Gie quan xoan de mep len nhau, nhan nheo, mep xo."""
    vong = max((s1 - s0 - rong) / (rong * .60), 1.); L = vong * 2 * np.pi * r((s0 + s1) / 2); m = int(L / .0035); n = 22; k, e = np.meshgrid(np.linspace(0, 1, m), np.linspace(-1, 1, n), indexing="ij"); a = nghieng * 2 * np.pi * vong * k + seed; P0 = np.stack([k * L, e * rong * .5, 0 * k + seed * 3.1], -1); lec = perlin(np.stack([k * vong * 1.7, 0 * k, 0 * k + seed], -1)); s = s0 + rong / 2 + (s1 - s0 - rong) * k + e * rong * .5 * (1 + .22 * perlin(P0 * (26, 0, 1) + 7)) + rong * .16 * lec
    nh = np.sqrt(np.cos(e * 4.4 + 2.2 * perlin(P0 * (9, 30, 1)) + 1.1 * np.sin(k * vong * 5)) ** 2 + .05); h = cao * (.25 + 1.0 * (.5 + .5 * e)) + .0035 * nh * (1 - np.abs(e) ** 4) + .0012 * perlin(P0 * (70, 130, 1)); C, T, N, B = tr.lay(s); X = C + (N * np.cos(a)[..., None] + B * np.sin(a)[..., None]) * (r(s) + h)[..., None]; uv = np.stack([k * L / .0030, e * rong / .0060], -1)
    o = vo(ten, X[:, ::-1] if nghieng > 0 else X, vl(mat), kin=False, uv=uv[:, ::-1] if nghieng > 0 else uv); return mon(o, nho=2., to=6.)


def vong_kim(ten, tr, s0, r, w=.010, cao=.006, kieu="tron", mat="dong", seed=0):
    """Vanh kim loai quanh can: 'tron', 'doi' (hai go), 'hat' (hang hat giua hai go), 'khia' (vong ranh cheo)."""
    n, m = 120, 30; u, a = np.meshgrid(np.linspace(-1, 1, m), np.linspace(0, 2 * np.pi, n, False), indexing="ij"); g = lambda c, z: np.sqrt(np.maximum(1 - ((u - c) / z) ** 2, 0)); h = dict(tron=g(0, 1.), doi=np.maximum(g(-.55, .45), g(.55, .45)), hat=np.maximum(np.maximum(.75 * g(-.75, .25), .75 * g(.75, .25)), g(0, .5) * np.abs(np.cos(a * 11)) ** .5), khia=np.maximum(np.maximum(.7 * g(-.82, .18), .7 * g(.82, .18)), g(0, .72) * (.55 + .45 * np.abs(np.sin(a * 9 + u * 1.6)) ** .7)))[kieu]
    x = s0 + u * w; h = np.where(np.abs(u) > .985, -.6, h); P = np.stack([np.cos(a), np.sin(a), u * .3], -1); R = r(x) + cao * (.12 + h) + .0008 * perlin(P * 5 + seed) + .0005 * perlin(P * 14 + seed); o = vo(ten, tr.diem(x, a, R), vl(mat)); return mon(o, nho=1.8, to=5.)


# ================================================================== 5. can: than cao + chi tiet + ban thap cung khung
HI, LO = [], []          # [(vat, so nhom)] : moi nhom duoc doi rieng ra khi nuong


def do_go(P2, seed):
    """Do cao van go: song doc, nut ne. P2 = (R cos, R sin, s) met."""
    W = P2 * (1, 1, .055) + seed * 1.7; g = ridged(W, 95, 3, seed=seed); c = np.abs(perlin(W * 52 + 9)); m = ss(.45, .62, fbm(W * (1, 1, 2.), 22, 2, seed=seed + 3) + .5); return .0011 * (g - .4) + .0010 * fbm(W, 40, 3, seed=seed + 1) - .0034 * ss(.07, .0, c) * m


def rang_gay(n, bien, seed):
    """Do nho rang gay o n goc deu."""
    q = np.random.default_rng(seed); h = q.uniform(-.35, .35, n); i = q.permutation(n)[:max(n // 3, 3)]; h[i] = q.uniform(.55, 1., len(i)); return h * bien


def can(ten, nhom, tr, r0, s0, s1, vung=(), canh=10, buoc=.2, than="go", n=72, ds=.0042, gay=0., gay0=0., seed=1, tho=None, noi=(), an=0., uvk=1., nang=0., tiet=None):
    """Dung mot can: ban cao (than + chi tiet) vao HI, ban thap vao LO. vung: [(kieu, s0, s1 | s, tham so)]. gay: bien do rang gay o dau s1 (gay0: o dau s0). an: doan dau bi che, UV nho lai. noi: vi tri cat UV."""
    r = lambda s: np.interp(s, *r0) if isinstance(r0, tuple) else np.full(np.shape(s), float(r0)); H = []; tiet = tiet or (lambda A: 0 * A + 1)          # tiet(goc): he so ban kinh cua mat cat
    s = np.linspace(s0, s1, int((s1 - s0) / ds)); a = np.linspace(0, 2 * np.pi, n, False); S, A = np.meshgrid(s, a, indexing="ij"); R = r(S) * tiet(A); P2 = np.stack([R * np.cos(A), R * np.sin(A), S], -1); tuoi = np.zeros_like(S); do = np.zeros_like(S); h = do_go(P2.reshape(-1, 3), seed).reshape(S.shape) if than == "go" else 0 * S
    if tho: h, do = tho(S, A, R)
    for dau, bd in ((1, gay), (0, gay0)):
        if not bd: continue
        J = rang_gay(canh, bd, seed + 7 * dau); g = np.r_[J, J[:1]]; jf = np.interp(A, np.linspace(0, 2 * np.pi, canh + 1), g) + bd * .16 * perlin(np.stack([np.cos(A) * 6, np.sin(A) * 6, 0 * A + seed], -1)); k = ((S - s1 + .09) / .09 if dau else (s0 + .09 - S) / .09).clip(0, 1); S = S + (1 if dau else -1) * jf * k; tuoi = np.maximum(tuoi, ss(.55, 1., k)); h = h - .0016 * k * np.abs(perlin(P2 * (170, 170, 8) + 3))
    X = tr.diem(S, A, R + h); TD, TU, DO = [np.stack([R * np.cos(A), R * np.sin(A), S * .07], -1)], [tuoi], [do]
    for dau, bd in ((0, gay0), (1, gay)):          # mat dau: lom lom tho go
        i = -1 if dau else 0; ng = 14; ro = np.linspace(1, .04, ng)[1:, None]; Sr = S[i][None]; c0 = (s1 if dau else s0) + (1 if dau else -1) * bd * .25; Sc = Sr * ro + c0 * (1 - ro) + bd * .30 * perlin(np.stack([np.cos(a)[None] * ro * 9, np.sin(a)[None] * ro * 9, 0 * a[None] * ro + seed + 2], -1)) * (1 - ro ** 3); Xc = tr.diem(Sc, a[None] + 0 * Sc, (R + h)[i][None] * ro); td = np.stack([R[i] * np.cos(a) * ro, R[i] * np.sin(a) * ro, Sc * .07], -1); z = lambda M, c: np.concatenate([M, c], 0) if dau else np.concatenate([c[::-1], M], 0); X = z(X, Xc); TD = [z(TD[0], td)]; TU = [z(TU[0], np.ones_like(Sc) * (1. if bd else .0))]; DO = [z(DO[0], 0 * Sc + do[i])]
    o = vo(ten + "_cao", X, vl(than), day=True); f = lambda M: np.concatenate([M.reshape(len(X) * n, -1), M[0].mean(0).reshape(1, -1) if M.ndim == 3 else M[:1].mean().reshape(1, 1), M[-1].mean(0).reshape(1, -1) if M.ndim == 3 else M[-1:].mean().reshape(1, 1)]); paint(o, "td", f(TD[0])); paint(o, "tuoi", f(TU[0])[:, 0]); paint(o, "do_", f(DO[0])[:, 0]); mon(o, nho=2., to=6., canh=.45 if than == "da" else 1.); H.append(o)
    # chi tiet quan quanh + tram ban thap (nang: day chi tiet noi len tren be mat gho ghe cua than)
    rt = lambda s: r(s) + nang * .55; r_ = r; r = lambda s: r_(s) + nang
    st = [(x, rt(x)) for x in np.linspace(s0, s1, max(int(round((s1 - s0) / buoc)), 1) + 1)]; bo = []
    for i, (k, *p) in enumerate(vung):
        t = "%s_%s%d" % (ten, k, i)
        if k == "day" and len(p) == 3: x0, x1, rs = p; H.append(cuon_day(t, tr, x0, x1, r, rs, seed + i)); c = rs * 1.45
        elif k in ("vai", "lua"): x0, x1, w = p[:3]; H.append(quan_vai(t, tr, x0 - w * .15, x1 + w * .15, r, w, .0024 if than == "da" else .004, seed=seed + i, mat=k)); c = .0050
        else: x, w, cao, kieu = p; H.append(vong_kim(t, tr, x, r, w, cao, kieu, k, seed + i)); x0, x1, c = x - w, x + w, cao * .8
        e = min(.004, (x1 - x0) * .2); bo.append((x0 - .012, x1 + .012)); st = [q for q in st if not x0 - .012 < q[0] < x1 + .012 or q[0] in (s0, s1)] + [(x0 - e, rt(x0)), (x0 + e, r(x0) + c), (x1 - e, r(x1) + c), (x1 + e, rt(x1))]
        if x1 - x0 > buoc * 1.3: st += [(x, r(x) + c) for x in np.linspace(x0, x1, int((x1 - x0) / buoc) + 2)[1:-1]]
    st = sorted(set((round(float(x), 5), float(q)) for x, q in st if s0 - 1e-6 <= x <= s1 + 1e-6)); HI.extend((q, nhom) for q in H)
    # ban thap: dai UV theo met, cat o 'noi'
    x = np.array([q[0] for q in st]); rr = np.array([q[1] for q in st]); aa = np.linspace(0, 2 * np.pi, canh, False); Sl, Al = np.meshgrid(x, aa, indexing="ij"); Rl = np.repeat(rr[:, None], canh, 1) * tiet(Al) / math.cos(math.pi / canh) ** .5
    if gay: Sl[-1] += rang_gay(canh, gay, seed + 7)
    if gay0: Sl[0] -= rang_gay(canh, gay0, seed)
    V = tr.diem(Sl, Al, Rl); m = len(x); y = np.where(x < s0 + an, (x - s0 - an) * .3, x - s0 - an); y = y - y[0]; cv = 2 * np.pi * float(np.mean(r(x))); ck = [0] + [int(np.argmin(np.abs(x - z))) for z in noi] + [m - 1]; Q, T, U = [], [], []; dx = 0.
    for i0, i1 in zip(ck, ck[1:]):
        for i in range(i0, i1):
            for j in range(canh): q = (j + 1) % canh; Q.append((i * canh + j, i * canh + q, (i + 1) * canh + q, (i + 1) * canh + j)); U += [(dx + j / canh * cv, y[i]), (dx + (j + 1) / canh * cv, y[i]), (dx + (j + 1) / canh * cv, y[i + 1]), (dx + j / canh * cv, y[i + 1])]
        dx += cv + 5.
    W = [V.reshape(-1, 3)]; nV = m * canh
    for dau, bd in ((0, gay0), (1, gay)):
        c0 = (s1 if dau else s0) + (1 if dau else -1) * bd * .25; W.append(tr.lay(c0)[0][None]); i = (m - 1) * canh if dau else 0; R_ = rr[-1 if dau else 0]
        for j in range(canh): q = (j + 1) % canh; T.append((nV, i + j, i + q) if dau else (nV, i + q, i + j)); g = lambda b: (dx + R_ * math.cos(b), R_ * math.sin(b)); U += [(dx, 0), g(aa[j]), g(aa[j] + 2 * np.pi / canh)] if dau else [(dx, 0), g(aa[j] + 2 * np.pi / canh), g(aa[j])]
        nV += 1; dx += 5.
    lo = mesh_tron(ten, np.vstack(W), Q, T); lo.data.uv_layers.new(name="UVMap").data.foreach_set("uv", (np.array(U, F4) * uvk).ravel()); LO.append((lo, nhom)); return lo


def dam_go(ten, nhom, tr, r, s1, ds, seed=1):
    """Cac dam go nhon dai chia ra o cho gay: ds = [(goc, dai, day)]."""
    for i, (a, L, w) in enumerate(ds):
        k = np.linspace(0, 1, 30); C, T, N, B = tr.lay(np.array([s1 - .05])); d = (N * math.cos(a) + B * math.sin(a))[0]; q = C[0] + d * (r - w * .5) + T[0] * (k * L)[:, None] + d * (.012 * k ** 2 * (1 + i % 2))[:, None]; t = Truc(q[::6]); n = 20; b = np.linspace(0, 2 * np.pi, n, False); s = np.linspace(0, t.L, 60); S, A = np.meshgrid(s, b, indexing="ij"); u = S / t.L; R = w * (1 - u ** 1.4 * .97) * (1 + .35 * np.cos(2 * A + i) + .10 * perlin(np.stack([np.cos(A) * 3, np.sin(A) * 3, u * 4 + i], -1)))
        o = vo("%s_dam%d_cao" % (ten, i), t.diem(S, A, R), vl("go"), day=True); td = np.stack([R * np.cos(A), R * np.sin(A), S * .07 + i], -1).reshape(-1, 3); paint(o, "td", np.vstack([td, td[:1], td[-1:]])); paint(o, "tuoi", np.r_[ss(.1, .5, u).ravel(), 0, 1]); mon(o); HI.append((o, nhom)); V = np.vstack([t.diem(np.full(4, x), np.linspace(0, 2 * np.pi, 4, False), np.full(4, w * f)) for x, f in ((0, 1.1), (t.L * .55, .72))] + [q[-1:]]); F = [(j, (j + 1) % 4, 4 + (j + 1) % 4, 4 + j) for j in range(4)]; G = [(4 + j, 4 + (j + 1) % 4, 8) for j in range(4)]; cv = 6 * w; U = []
        for j in range(4): U += [(j / 4 * cv, 0), ((j + 1) / 4 * cv, 0), ((j + 1) / 4 * cv, L * .55), (j / 4 * cv, L * .55)]
        for j in range(4): U += [(j / 4 * cv, L * .55), ((j + 1) / 4 * cv, L * .55), ((j + .5) / 4 * cv, L)]
        lo = mesh_tron("%s_dam%d" % (ten, i), V, F, G); lo.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(U, F4).ravel()); LO.append((lo, nhom))


# ================================================================== 5b. be mat ao choang sau lung (day, vai, vet dam bam theo)
AO = {}


def doc_ao():
    """Doc mat ngoai ao choang tu parts/choang.blend neu da co; khong co thi dung luoi noi suy tu CAPE."""
    V, F, W_, n = [], [], [], 0; O = sorted(load_part("choang"), key=lambda o: not o.name.startswith("choang_ao")); na = 0
    for o in O:
        if o.name.startswith("choang_ao") or "khan_ngoai" in o.name:
            P = verts(o); g = {x.index: x.name for x in o.vertex_groups}; W_ += [{g[e.group]: e.weight for e in v.groups if g[e.group] in BONE and e.weight > .01} for v in o.data.vertices]; V += [tuple(p) for p in P]; F += [tuple(v + n for v in p.vertices) for p in o.data.polygons]; n += len(P); na = len(F) if o.name.startswith("choang_ao") else na
    for o in O: bpy.data.objects.remove(o, do_unlink=True)
    if not F:
        G = np.stack([spline(CAPE[k], 24) for k in "abcde"], 1); G = np.stack([spline(list(g), 16) for g in G]); m, k = G.shape[:2]; V = [tuple(p) for p in G.reshape(-1, 3)]; F = [(i * k + j, i * k + j + 1, (i + 1) * k + j + 1, (i + 1) * k + j) for i in range(m - 1) for j in range(k - 1)]
    B = load_part("dau"); T = [o for o in B if o.name.startswith("dau_bom")]; AO["bom"] = [BVHTree.FromPolygons([tuple(p) for p in verts(o)], [tuple(p.vertices) for p in o.data.polygons]) for o in T]
    AO["toc"] = T[0] if T else None; G_ = load_part("nguc"); Q_, H_, m_ = [], [], 0
    for o in G_: P = verts(o); Q_ += [tuple(p) for p in P]; H_ += [tuple(v + m_ for v in p.vertices) for p in o.data.polygons]; m_ += len(P)
    AO["nguc"] = BVHTree.FromPolygons(Q_, H_) if Q_ else None
    for o in [*B, *G_]:
        if o is not AO["toc"]: bpy.data.objects.remove(o, do_unlink=True)
    AO["w"] = W_; AO["v"] = np.array(V); AO["b"] = BVHTree.FromPolygons(V, F); AO["ao"] = BVHTree.FromPolygons(V, F[:na or len(F)]); print("AO", "choang.blend" if O else "CAPE", len(F))


def y_ao(x, z, e=.035):
    """y ngoai cung cua ao quanh (x, z); None neu ngoai mep."""
    m = [h[0].y for i in (-e, 0, e) for j in (-e, 0, e) for h in (AO["b"].ray_cast(Vector((x + i, 3, z + j)), Vector((0, -1, 0))),) if h[0]]; return max(m) if m else None


def _cang(l, y):
    """Bao loi tren cua (l, y): day hay vai keo cang qua cho lom."""
    H = []
    for i in range(len(l)):
        while len(H) > 1 and (y[H[-1]] - y[H[-2]]) * (l[i] - l[H[-2]]) <= (y[i] - y[H[-2]]) * (l[H[-1]] - l[H[-2]]): H.pop()
        H.append(i)
    return np.interp(l, l[H], y[H])


def ap(P, cao, cung=True, vong=0.):
    """Trai duong (x, z) len lung: y = mat ao + cao, gac qua than cung, cang thang qua cho lom (vong > 0: chung xuong). Diem 3 so giu nguyen."""
    q = deu([V3(p[0], 0, p[-1]) for p in P], 41); w = np.linspace(0, 1, 41); goc = np.r_[0, np.cumsum([np.hypot(b[0] - a[0], b[-1] - a[-1]) for a, b in zip(P[:-1], P[1:])])]; goc /= goc[-1]; y = np.full(41, np.nan)
    for i, (x, _, z) in enumerate(q):
        h = y_ao(x, z); y[i] = np.nan if h is None else h + cao
        if cung: d = np.hypot(CU.C[:, 0] - x, CU.C[:, 2] - z); j = d.argmin(); r = float(r_cung(CU.s[j])) + .008 + cao; c = CU.C[j, 1] + math.sqrt(max(r * r - d[j] ** 2, 0)) if d[j] < r else -9; y[i] = np.nanmax([y[i], c]) if c > 0 else y[i]
    for g, p in zip(goc, P):
        if len(p) == 3: y[np.abs(w - g) < .012] = p[1]
    ok = ~np.isnan(y); y = np.interp(w, w[ok], y[ok]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q[:, [0, 2]], axis=0), axis=1))]; Y = _cang(l, y); Y = np.maximum(Y - vong, np.maximum(y, Y - vong)); q[:, 1] = np.convolve(np.r_[[Y[0]] * 2, Y, [Y[-1]] * 2], np.ones(5) / 5, "valid"); return [V3(*p) for p in q[::2]]


def theo_ao(o, k):
    """Trong so tron: phan k (0..1 tung dinh) bam theo ao choang o diem gan nhat, con lai theo spine_03. Khong co choang.blend thi de cung."""
    if not AO["w"]: return rigid(o, "spine_03")
    P = verts(o); k = np.broadcast_to(np.asarray(k, float), len(P)); W = [{"spine_03": 1 - a} for a in k]
    for i, p in enumerate(P):
        for j in np.argsort(((AO["v"] - p) ** 2).sum(1))[:3]:
            w = AO["w"][j]; t = sum(w.values()) or 1.
            for b, x in w.items(): W[i][b] = W[i].get(b, 0) + k[i] * x / t / 3
    ten = sorted({b for w in W for b in w}); M = np.array([[w.get(b, 0) for b in ten] for w in W]); q = np.argsort(-M, 1)[:, 4:]; np.put_along_axis(M, q, 0, 1); M[M < .02] = 0; M /= M.sum(1, keepdims=True); return set_weights(o, ten, M)


def cham(a, b, lui=.12, ben=False):
    """Cho mot can (goc a trong lung, ngon b) xuyen qua ao: (diem, phap tuyen). ben: dam vao suon ao (phap tuyen quay ve phia -Y) nen huong ra ngoai lay theo can, khong theo +Y."""
    a, b = Vector(a), Vector(b); d = (a - b).normalized(); h = AO["b"].ray_cast(b, d, (a - b).length + lui)
    if not h[0]: return V3(*(a - d * .03)), V3(0, .92, .38)
    N = Vector((0, .3, .1))
    for i in (-.04, 0, .04):
        for j in (-.04, 0, .04): m = AO["b"].find_nearest(h[0] + Vector((i, 0, j)))[1]; N += m if (m.dot(d) < 0 if ben else m.y > 0) else -m
    N.normalize(); N.z = max(N.z, .20); return V3(*h[0]), V3(*N.normalized())


def vao_bom(a, b):
    """Diem dau tien can (goc a, ngon b) cham mat bom; None neu khong cham."""
    a, b = Vector(a), Vector(b); d = (a - b).normalized(); h = [q for t in AO["bom"] for q in (t.ray_cast(b, d, (a - b).length)[0],) if q]; return V3(*min(h, key=lambda q: (q - b).length)) if h else None


def vao_than(a, b):
    """Diem ten (goc a, ngon b) cham lung giap; None neu khong cham."""
    a, b = Vector(a), Vector(b); h = AO["nguc"].ray_cast(b, (a - b).normalized(), (a - b).length + .12)[0] if AO["nguc"] else None; return V3(*h) if h else None


O_TOC = [(k * 160, 160) for k in range(10)] + [(1600 + k * 78, 78) for k in range(4)]          # o lon rong va o ngon lua trong tranh dau_bom (x, rong) px tren 2048: xem O_LON, O_NGON trong dau.py
LON_TOC = (          # (nua be rong, [(xuoi chieu toc, ngang, cao hon mat bom)]) met, tinh tu cho can chui vao bom. Lon ngan ~12 cm: goc va ngon deu chim duoi mat bom, than vat qua truoc chan can
    (.017, [(-.052, -.050, -.036), (-.022, -.044, .000), (.008, -.027, .009), (.034, -.004, .009), (.064, .010, .003), (.098, .008, -.010)]),
    (.015, [(-.036, .054, -.036), (-.010, .043, .000), (.018, .024, .008), (.048, .006, .008), (.080, -.008, .002), (.112, -.006, -.010)]),
    (.014, [(-.060, -.026, -.034), (-.028, -.034, .000), (.008, -.040, .006), (.046, -.036, .004), (.084, -.044, -.010)]),
    (.013, [(-.062, .024, -.034), (-.030, .033, .000), (.006, .038, .005), (.042, .033, .004), (.078, .040, -.010)]),
    (.006, [(-.030, -.046, -.030), (-.008, -.034, .006), (.010, -.006, .015), (.024, .022, .012), (.050, .040, .004), (.076, .044, -.008)]))


def toc_che(ds):
    """Vai lon toc ngan om chan can cho can trong nhu cam vao bom. Dung chung vat lieu va tranh cua bom (parts/dau.blend): o mau, doan tranh va phap tuyen deu lay tu cac lon bom gan nhat nen khong lech mau. Ngan va chim hai dau nen bam cung theo spine_03 cung voi can: bom lac duoi chung toi 9 cm khi dung tho ma khong lon nao bi keo dan. ds: [(diem vao bom, huong ra, ban kinh can, ti le lon)] -> vat lung_toc hoac None."""
    from long_vai import _Gom, dat_phap
    o = AO.get("toc")
    if not (o and ds): return None
    B = AO["bom"][0]; PB = verts(o); me = o.data; g = _Gom(); L = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", L); UV = np.empty(len(L) * 2, F4); me.uv_layers[0].data.foreach_get("uv", UV); UV = UV.reshape(-1, 2); CN = np.array([tuple(q.vector) for q in me.corner_normals]); NB = np.zeros_like(PB); np.add.at(NB, L, CN); NB = nm(NB); F = [np.array(p.loop_indices) for p in me.polygons]; TF = np.array([PB[L[q]].mean(0) for q in F])
    for c, d, R, ti in ds:
        n = nm(c - V3(0, -.15, 2.45))
        for _ in range(3): e = nm(np.cross(n, (0, 0, 1.))); u = np.cross(e, n); H = [B.ray_cast(Vector(c + u * a + e * b + n * .25), Vector(-n), .5)[0] for a in np.linspace(-.10, .10, 7) for b in np.linspace(-.08, .08, 5)]; H = np.array([tuple(h) for h in H if h]); m = np.linalg.svd(H - H.mean(0))[2][2]; n = m if m @ n > 0 else -m
        gan = [i for i in np.nonzero(np.linalg.norm(TF - c, axis=1) < .075)[0] if (TF[i] - c) @ n > -.022]; u = np.zeros(3); o_, t_ = [], []          # chieu toc chay, o mau va doan tranh cua cac lon nam ngoai cung quanh cho can
        for i in gan:
            P, q = PB[L[F[i]]], UV[F[i]]; w = -((q[:, 1] - q[:, 1].mean())[:, None] * (P - P.mean(0))).sum(0); dt = np.linalg.norm(np.cross(P[1] - P[0], P[-1] - P[0])); x = q[:, 0].mean() * 2048; k = [j for j, (x0, r) in enumerate(O_TOC) if x0 <= x < x0 + r]; u = u + nm(w) * dt * (1 if w[2] < 0 else -1)
            if k: o_.append((k[0], dt)); t_.append((1 - q[:, 1].mean(), dt))
        u = nm(u - n * (u @ n)); e = np.cross(n, u); dem = np.bincount([k for k, _ in o_], [w for _, w in o_], len(O_TOC)); hang = np.argsort(-dem)[:3]; t0 = float(np.clip(np.average([t for t, _ in t_], weights=[w for _, w in t_]), .34, .62)); print("TOC CHE", c.round(3), "xuoi", u.round(2), "o", hang, "t %.2f" % t0)
        for j, (b, D) in enumerate(LON_TOC):
            Q = deu(spline(np.array(D) * (ti, ti if c[0] > 0 else -ti, 1), 60), 13); X = c + u * Q[:, :1] + e * Q[:, 1:2]; y = np.array([(lambda h: np.nan if h is None else (V3(*h) - c) @ n)(B.ray_cast(Vector(x + n * .25), Vector(-n), .5)[0]) for x in X]); k = np.arange(13); ok = ~np.isnan(y); ok &= np.nan_to_num(y, nan=9) < np.nanmedian(y) + .05; y = np.interp(k, k[ok], y[ok])          # bo tia roi trung ngon toc vuon ra ngoai, neu khong lon vat ngang roi thong xuong
            for _ in range(4): y = np.convolve(np.r_[y[:1], y, y[-1:]], (.25, .5, .25), "valid")
            X = X + n * (y + Q[:, 2])[:, None]; T = nm(np.gradient(X, axis=0)); S_ = nm(np.cross(T, n)); N = np.cross(S_, T); v = np.linspace(0, 1, 13); r = b * ti * np.interp(v, [0, .16, .42, .72, .90, 1], [.40, .80, 1, .78, .42, .06]); q = np.linspace(-1, 1, 3); X = X[:, None] + S_[:, None] * (q[None] * r[:, None])[..., None] + N[:, None] * ((1 - q[None] ** 2) * r[:, None] * .36)[..., None]
            for _ in range(3): z = X - c; h = z @ d; z = z - h[..., None] * d; l = np.linalg.norm(z, axis=-1); f = np.maximum(R + .003 - l, 0) * (h > -.05); np_ = nm(n - d * (n @ d)) * .5 + nm(u - d * (u @ d)) * .5; X = X + nm(z + np_ * R * .8) * f[..., None]          # day ra khoi than can, ve phia nguoi nhin
            G = N[:, None] * .75 + S_[:, None] * (q[None] * .55)[..., None]; M = np.stack([(lambda i: NB[i][NB[i] @ n > .1].sum(0) + n * .01)(np.argsort(((PB - p) ** 2).sum(1))[:10]) for p in X.reshape(-1, 3)]).reshape(X.shape); G = nm(nm(M) * .72 + nm(G) * .28)          # phap tuyen: lay cua bom ngay ben duoi, chi giu mot it vom cua lon
            x0, w = O_TOC[int(hang[j % len(hang)])]; uu = (x0 + 6 + (w - 12) * (q + 1) / 2) / 2048; uv = np.stack([np.tile(uu, (13, 1)), np.repeat((1 - (t0 + .30 * (v - .45)))[:, None], 3, 1)], -1); i, k = (a.ravel() for a in np.meshgrid(np.arange(12), np.arange(2), indexing="ij")); q_ = [(i, k), (i, k + 1), (i + 1, k + 1), (i + 1, k)]
            if np.cross(X[1, 0] - X[0, 0], X[0, 1] - X[0, 0]) @ n > 0: q_ = q_[::-1]
            g.them(X, np.stack([a * 3 + b_ for a, b_ in q_], 1), np.stack([uv[a, b_] for a, b_ in q_], 1), G)
    v = g.xong("lung_toc", me.materials[0]); bpy.data.objects.remove(o); AO["toc"] = None; return rigid(v, "spine_03")


def goc_can(o, a, b, sau=.065, c=None):
    """Dua dau goc cua can thap toi ngay duoi mat ao, hoac duoi diem c (cat bot hoac noi dai), UV giu nguyen."""
    a, b = Vector(a), Vector(b); d = (a - b).normalized(); h = AO["ao"].ray_cast(b, d, (a - b).length + .22)[0] if c is None else c; c = V3(*(a if h is None else h)); d = -V3(*d)
    def f(P, N): t = (P - c) @ d; return P + d * np.where(t < t.min() + .004, -sau - t, np.maximum(-sau - t, 0))[:, None]
    return deform(o, f)


# ================================================================== 6. than cung
# giu BOW cua khung.py o khuc giua; hai dau uon nguoc (recurve) nhu chinh.png va rear.png: tren dung dan len toi co vang, duoi thoai ra ngang
CUNG = (V(-.793, .365, 3.095), V(-.764, .370, 2.965), V(-.688, .382, 2.815), V(-.545, .408, 2.668), V(-.30, .452, 2.460), V(0, .495, 2.215), V(.22, .485, 2.035), V(.40, .445, 1.890), V(.62, .375, 1.748), V(.80, .315, 1.668), V(.98, .270, 1.610))          # tu x .4 chui qua khe rach cua ao (KHE trong choang.py) roi nam truoc ao nhu chinh.png
CU = Truc(CUNG); S_TREN = CU.s[np.argmin(np.abs(CU.C[:, 2] - 2.965))]; S_DUOI = CU.tai_x(.795); LC = S_DUOI - S_TREN          # doan than nam giua hai cho noi
_bx = lambda x: CU.tai_x(x)
R_CUNG = (np.array([S_TREN, S_TREN + .15, _bx(-.60), _bx(-.46), _bx(0), _bx(.40), S_DUOI - .16, S_DUOI]), np.array([.0335, .0385, .0450, .0500, .0465, .0415, .0370, .0340]))          # ban kinh: day nhat o vai, thon dan ve hai co vang
r_cung = lambda s: np.interp(s, *R_CUNG)
QUAN = (_bx(-.215), _bx(.115))          # doan quan tay cam (ca day hai dau)


def than_cung(nhom=0):
    s0, s1 = S_TREN + .014, S_DUOI - .012; q = lambda x: S_TREN + x; e = lambda x: S_DUOI - x; r0 = (np.r_[s0, R_CUNG[0][1:-1], s1], np.r_[r_cung(s0), R_CUNG[1][1:-1], r_cung(s1)])

    def tho(S, A, R):
        """Go son mai: tho go mo doc than, vai gan ghep lop, vet lom va nut son nho."""
        d = ss(e(.62), e(.40), S); P2 = np.stack([R * np.cos(A), R * np.sin(A), S], -1); f = lambda *k, o=3, sd=1: fbm(P2.reshape(-1, 3) * k, 1., o, seed=sd).reshape(S.shape); g = ridged(P2.reshape(-1, 3) * (70, 70, 3.2), 1., 2, seed=4).reshape(S.shape); lom = ss(.45, .75, f(26, 26, 15, sd=9) + .12); return .0006 * g + .0014 * f(20, 20, 3.5, sd=8) - .0022 * lom + .0008 * np.cos(6 * A), d
    vung = [("dong", q(.098), .0105, .0068, "doi"), ("day", q(.118), q(.140), .0030),
            ("dong", QUAN[0] - .020, .0085, .0060, "doi"), ("vai", QUAN[0] + .012, QUAN[1] - .012, .050), ("dong", QUAN[1] + .020, .0085, .0060, "doi"),
            ("dong", e(.395), .0095, .0062, "doi"), ("dong", e(.332), .0085, .0058, "tron"), ("xuong", e(.205), .0085, .0058, "tron"), ("dong", e(.110), .0095, .0062, "khia")]
    if XEM: print("CUNG", dict(L=CU.L, tren=S_TREN, duoi=S_DUOI, quan=QUAN, **{str(x): round(float(_bx(x) - S_TREN), 3) for x in (-.62, -.42, -.12, 0, .13, .4)}))
    return can("lg_than", nhom, CU, r0, s0, s1, vung, 16, .085, "da", 128, .0030, seed=3, tho=tho, noi=(_bx(-.05),), nang=.0018, tiet=lambda A: 1 - .045 * np.cos(2 * A))


def dat_dau(goc, T, d_loc, vat, ti=1.):
    """Dat dau cung: huong d_loc (trong mat phang y-z rieng) trung voi T, be day huong ra truoc / sau."""
    T = np.array(T) / np.linalg.norm(T); n = V3(0, -1, 0); n = n - T * (n @ T); n /= np.linalg.norm(n); d = np.array(d_loc, float); d /= np.linalg.norm(d); x = V3(1, 0, 0); W = np.stack([n, T, np.cross(n, T)], 1) @ np.stack([x, d, np.cross(x, d)], 1).T
    for o in vat: deform(o, lambda P, N: P @ (W * ti).T + goc)
    return lambda p: (W * ti) @ np.array(p, float) + goc


DAU = dict(LgTren=((838, 1360, 2480), (0, -60, 220), (846, 1390), .0290, 2500), LgDuoi=((745, 440, 1950), (0, 105, -36), (745, 440), .0170, 1700))          # (goc px + ti le), huong co, mot diem tren truc co, cho cat day, so tam giac


DET = {"LgTren": (.80, .10, .17), "LgDuoi": (.80, .08, .14)}          # lam det be day truoc-sau cua hai dau vang (he so, bat dau, het) tinh tu cho noi, co vang giu tron


def bo_doi(o):
    """Bo cac cap mat trung cung bo dinh (vay day bang 0 do DECIMATE doi xung de lai o mat phang giua): cap nguoc chieu bo ca hai, cung chieu giu mot. Dung lai luoi de canh doi (hai canh cung hai dinh) nhap mot, khong con canh hay dinh le. Goi truoc khi mo UV."""
    P = verts(o); F = [tuple(p.vertices) for p in o.data.polygons]; n = len(F); chieu = lambda f: f.index(min(f)) and f[f.index(min(f)):] + f[:f.index(min(f))] or f
    while True:
        G = {}; [G.setdefault(frozenset(f), []).append(f) for f in F]; M = [f for g in G.values() for f in (g if len(g) == 1 else [] if len({chieu(f) for f in g}) > 1 else g[:1])]
        if len(M) == len(F): break
        F = M
    I = np.unique(np.concatenate([np.array(f) for f in F])); q = np.full(len(P), -1); q[I] = np.arange(len(I)); me = o.data; me.clear_geometry(); me.from_pydata([tuple(p) for p in P[I]], [], [tuple(int(q[i]) for i in f) for f in F]); me.polygons.foreach_set("use_smooth", [True] * len(F)); me.update(); print("BO DOI", o.name, n - len(F), "mat"); return o


def keo_ngon(lo, hi, D, r=.0065):
    """Luoi tho (o 5 mm) lam cut cac ngon nhon: chum cac dinh sat dau mut cua ban thap ve dung dinh ngon cua ban cao. D: cac ngon trong he rieng (truoc khi lam det x)."""
    PH = verts(hi); bm = bmesh.new(); bm.from_mesh(lo.data)
    for q in D:
        q = np.array(q, float); T = PH[((PH - q) ** 2).sum(1).argmin()].copy(); T[0] = 0; P = np.array([tuple(v.co) for v in bm.verts]); a = P[((P - T) ** 2).sum(1).argmin()]; gan = np.nonzero(np.linalg.norm((P - a) * (.5, 1, 1), axis=1) < r)[0]; bm.verts.ensure_lookup_table(); print("KEO NGON", lo.name, "%.1f mm" % (np.linalg.norm(a - T) * 1000), len(gan), "dinh"); bmesh.ops.pointmerge(bm, verts=[bm.verts[int(i)] for i in gan], merge_co=Vector(T))
    bm.to_mesh(lo.data); bm.free(); lo.data.update(); return lo


NGON_ = {"LgTren": ((412, 70), (318, 258), (88, 566)), "LgDuoi": ((1156, 794),)}          # px cac ngon nhon cua hai dau


def hai_dau():
    """Dau tren (nhom 1) va duoi (nhom 2). Tra ve ham doi px cua anh cat (x, y, be day) -> the gioi cua tung dau."""
    ra = []
    for i, (t, f, s, dau) in enumerate((("LgTren", dau_tren, S_TREN, -1), ("LgDuoi", dau_duoi, S_DUOI, 1))):
        (X0, Y0, S), d, co, cat, n = DAU[t]; hi, lo = dau_cung(t, f, vl("dong")); c = V3(*d) / np.linalg.norm(d); [deform(o, lambda P, N, c=c, k=DET[t]: P * np.stack([1 - (1 - k[0]) * ss(k[1], k[2], P @ c), 0 * P[:, 0] + 1, 0 * P[:, 0] + 1], 1)) for o in (hi, lo)]; bm = bmesh.new(); bm.from_mesh(lo.data); bmesh.ops.bisect_plane(bm, geom=[*bm.verts, *bm.edges, *bm.faces], plane_co=c * -cat, plane_no=c, clear_inner=True); bm.to_mesh(lo.data); bm.free(); bo_doi(keo_ngon(ban_thap(lo, n), hi, [(0, (x - X0) / S, (Y0 - y) / S) for x, y in NGON_[t]])); unwrap(lo, 62, .003); ti_uv(lo, 1.35)
        C, T, _, _ = CU.lay(np.array([s])); q = dat_dau(C[0], T[0] * dau, d, (hi, lo)); m = q((0, (co[0] - X0) / S, (Y0 - co[1]) / S)); h = CU.lay(np.array([s + (m - C[0]) @ T[0]]))[0][0] - m; print("LECH TAM", t, h.round(4)); [deform(o, lambda P, N: P + h) for o in (hi, lo)]; HI.append((hi, 1 + i)); LO.append((lo, 1 + i)); ra.append(lambda x, y, z=0., q=q, h=h, X0=X0, Y0=Y0, S=S: q((z, (x - X0) / S, (Y0 - y) / S)) + h)
    return ra


def ti_uv(o, k=1.):
    """Dua UV ve ti le met (nhan k) de xep chung."""
    me = o.data; me.calc_loop_triangles(); n = len(me.loop_triangles); T = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get("loops", T); T = T.reshape(-1, 3); U = np.empty(len(me.loops) * 2, F4); me.uv_layers[0].data.foreach_get("uv", U); U = U.reshape(-1, 2); L = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", L); P = verts(o)[L]; A = np.linalg.norm(np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]), axis=1).sum(); a, b = U[T[:, 1]] - U[T[:, 0]], U[T[:, 2]] - U[T[:, 0]]; B = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(); me.uv_layers[0].data.foreach_set("uv", (U * math.sqrt(A / B) * k).ravel()); return o


# ================================================================== 7. mui giao gothic, can giao, ten
def _mui_giao(v):
    """Mui giao sat: ong tra can, hai ngang cong, luoi la nhon co song giua, lo hoa bon la. z = 0 o goc luoi, mui .235."""
    k = Khoi((-.055, -.032, -.13), (.055, .032, .25), v, False)
    def luoi_(P):
        x, y, z = P[..., 0], P[..., 1], P[..., 2]; me = .0028 * fbm(np.stack([z, x * 0 + (x > 0) * 3.7, 0 * z], -1).reshape(-1, 3), 48, 3, seed=6).reshape(z.shape) + .0032 * ss(.55, .9, perlin(np.stack([z * 34, (x > 0) * 5.3, 0 * z], -1))); w = np.interp(z, [-.01, .012, .045, .075, .12, .18, .222, .236], [.009, .012, .0235, .0275, .0240, .0150, .0055, .0005]) - np.maximum(me, 0) * (z > .03); t = np.interp(z, [-.01, .03, .10, .20, .236], [.0130, .0135, .0115, .0070, .001]); e = np.abs(x) / np.maximum(w, .0004); d = e + np.abs(y) / (t * (.30 + .70 * (1 - np.clip(e, 0, 1)) ** 1.5) + 2e-4) * .999 * 0; return np.maximum(np.abs(x) - w, (np.abs(y) - (t * (.16 + .84 * np.maximum(1 - e, 0) ** 1.35))) * .85)
    k.ham(luoi_, (-.05, -.02, -.012), (.05, .02, .240), .002)
    k.loc([(0, 0, -.125), (0, 0, -.06), (0, 0, .015)], [.0265, .0235, .0165], [.0265, .0235, .0165], nor=(0, 1, 0), k=.004)
    for z, R, r in ((-.115, .0262, .0050), (-.060, .0235, .0036), (-.006, .0180, .0048), (.008, .0165, .0030)): _vong(k, (0, 0, z), (0, 0, 1), R, r)
    for f in (1, -1): k.loc([(f * .010, 0, -.002), (f * .028, 0, .006), (f * .042, 0, -.006), (f * .044, 0, -.026), (f * .036, 0, -.034)], [.007, .0075, .0062, .0045, .0015], [.006, .006, .005, .004, .0015], nor=(0, 1, 0), k=.003)          # ngang cong
    for f in (1, -1):
        for g in (1, -1): k.loc([(f * .0105, g * .0098, .036), (f * .0120, g * .0088, .070), (f * .0100, g * .0078, .110), (f * .0045, g * .0060, .165)], [.0010, .0034, .0030, .0008], .0022, nor=(0, 1, 0), k=.002, am=True)          # ranh nong hai ben song
    k.loc([(0, 0, .0), (0, 0, .08), (0, 0, .222)], [.0036, .0030, .0012], [.0158, .0135, .0036], nor=(0, 1, 0), k=.0015)          # song giua
    for z in (-.088, -.036): k.cau((0, .0245, z), (.005, .004, .005), k=.001); k.cau((0, -.0245, z), (.005, .004, .005), k=.001)
    return [*k.mang(), *k.mang(2, 1, None, .0005)]


def mui_giao(ten, nhom, tr, s_goc, xoay=0., ti=1.):
    """Dat mui giao vao dau can tai s_goc (z = 0 cua mui)."""
    from kim_loai import _nho
    v1, q1, v2, q2 = _nho("LgMui", _mui_giao, .0018); hi = luoi(ten + "_cao", v1, q1, vl("sat")); deform(hi, lambda P, N: P + N * (.0007 * fbm(P, 90, 3, seed=nhom) + .0009 * bua(P, 80, nhom))[:, None]); h, g = vet_chem(verts(hi), normals(hi), 9, (.02, .06), .0012, nhom); deform(hi, lambda P, N: P + N * (h * .0016)[:, None]); mon(hi, nho=2., to=6.); lo = luoi(ten, v2, q2); m = lo.modifiers.new("d", "DECIMATE"); m.ratio = 250 / tris(lo); apply(lo); unwrap(lo, 50, .004); ti_uv(lo, 1.3); C, T, N, B = (x[0] for x in tr.lay(np.array([s_goc]))); X = N * math.cos(xoay) + B * math.sin(xoay); M = np.stack([X, np.cross(T, X), T], 1) * ti
    for o in (hi, lo): deform(o, lambda P, N: P @ M.T + C)
    HI.append((hi, nhom)); LO.append((lo, nhom))


CAN = {}


def can_giao():
    """Sau can giao: vi tri tu POLE. Do doc tinh tu NGON tro xuong: g(x)."""
    R_ = dict(p1=.0225, p2=.0255, p3=.0255, p4=.0230, p5=.0175, p6=.0165); GAY = dict(p1=.035, p2=.030, p5=.055, p6=.060)
    for i, (k, (a, b, kieu, co)) in enumerate(POLE.items()):
        a, b = V3(*a), V3(*b); a = a - (b - a) / np.linalg.norm(b - a) * .15; tr = Truc((a, b), .0055, 11 + i); r = R_[k]; L = tr.L; mui = kieu == "mui"; s1 = L - (.31 if mui else .02); g = lambda x: L - x; CAN[k] = (tr, r); nh = 3 + i
        V_ = dict(p1=[("vai", g(.60), g(.06), .058), ("day", g(.225), g(.195), .0045), ("day", g(.66), g(.615), .0050), ("sat", g(.76), .010, .0042, "tron")],
                  p2=[("day", g(.205), g(.09), .0055), ("vai", g(.40), g(.215), .050), ("sat", g(.425), .013, .0065, "doi"), ("day", g(.52), g(.485), .0045), ("sat", g(.66), .010, .0045, "tron")],
                  p3=[("day", g(.365), g(.312), .0050), ("vai", g(.56), g(.375), .050), ("day", g(.70), g(.60), .0055), ("sat", g(.735), .011, .0050, "doi")],
                  p4=[("day", g(.360), g(.312), .0050), ("vai", g(.62), g(.44), .046), ("sat", g(.655), .010, .0045, "tron")],
                  p5=[("day", g(.21), g(.17), .0042), ("sat", g(.30), .008, .0040, "tron")], p6=[("day", g(.26), g(.19), .0045)])[k]
        can("lg_" + k, nh, tr, (np.array([0, L]), np.array([r * 1.10, r * .94])), 0., s1, V_, 9 if r > .02 else 8, .26, "go", 64, .0042, GAY.get(k, 0.), seed=21 + i, an=.22 * L if k in "p1p2p3p4" else .1)
        if mui: mui_giao("lg_mui_" + k, nh, tr, L - .235 * 1.12, .5 if k == "p3" else 1.2, 1.12)
        else: q = np.random.default_rng(40 + i); dam_go("lg_" + k, nh, tr, r * .94, s1, [(q.uniform(0, 6.3), .05 + q.uniform(.9, 1.7) * GAY[k], r * q.uniform(.22, .34)) for _ in range(3)])


# ================================================================== 8. day cung dut, dai lap (thung, ten, da), nut vai
RT = .0115; LT = RT * 5.2 * 7          # dai mau day thung: 7 buoc xoan, lap lien
DUT = []; LAP = {}                               # ten dai lap -> (UV mau (m), cv)
NHOM_LAP = 12


def day_cung(ft, fd):
    """Day cung dut: quan vao vau o dau tren, vong ve sau lung, chui vao bom; mau dut ngan o dau duoi."""
    tho = lambda S, A, R: (R * .20 * np.cos(3 * A - 2 * np.pi * S / (R * 5.2)) + .0008 * perlin(np.stack([A, S * 60, 0 * S], -1)), 0 * S); K = ft(812, 640); D = V3(-.145, .005, 2.735); C = [ft(770, 640, .016), K, K * .70 + D * .30 + V3(0, .035, -.030), K * .38 + D * .62 + V3(.010, .075, -.020), D]          # di qua sau can p1 (cach ~7 cm) roi chui vao mat sau cua bom
    tr = Truc(C); L = tr.L; q = lambda x: x * L; T = tr.lay(np.array([q(.78)]))[0][0]; m = vao_bom(D, T); print("VAO BOM day", m); CHE.extend([(m + nm(T - m) * .016, nm(T - m), .0110, .85)] if m is not None else [])          # vai lon toc nho che cho day chui vao bom
    can("lg_day", 9, tr, .0085, 0., L, [("day", q(.09), q(.13), .0034), ("day", q(.27), q(.325), .0044), ("day", q(.49), q(.52), .0034), ("day", q(.63), q(.70), .0042), ("day", q(.86), q(.89), .0036)], 6, .10, "cung", 24, .0022, seed=51, tho=tho)
    K2 = fd(884, 548); tr2 = Truc([K2 + V3(0, 0, .012), K2 + V3(-.022, .015, -.06), K2 + V3(-.012, .04, -.13), K2 + V3(-.035, .05, -.20)]); can("lg_day2", 9, tr2, (np.array([0, tr2.L]), np.array([.0075, .0055])), 0., tr2.L, [("day", .02, .05, .0032), ("day", tr2.L - .045, tr2.L - .022, .0028)], 5, .07, "cung", 24, .0022, seed=52, tho=tho); DUT[:] = [tr2.C[-1] + V3(0, 0, .015), [(tr.lay(np.array([q(x)]))[0][0], d) for x, d in ((.13, (.1, 0, -1)), (.30, (-.6, .1, -.7)), (.33, (.6, 0, .6)), (.51, (-.3, 0, -.9)), (.66, (.5, 0, .5)), (.70, (-.4, 0, -.8)))]]; return tr, tr2


def dai_lap():
    """Mau thang se nuong mot lan roi dung lai nhieu cho: day thung, than ten, dai da."""
    z = V3(3., 0, 0); t = Truc((z, z + (0, 0, LT))); s = np.linspace(-.012, LT + .012, int((LT + .024) / .0016)); b = np.linspace(0, 2 * np.pi, 30, False); S, A = np.meshgrid(s, b, indexing="ij"); per = S / LT * 2 * np.pi; f = RT * (1 + .20 * np.cos(3 * A - 2 * np.pi * S / (RT * 5.2)) + .05 * perlin(np.stack([3 * np.cos(A) + 2 * np.cos(per), 3 * np.sin(A) + 2 * np.sin(per), 4 * np.sin(per)], -1)))
    f = f - .0011 * np.abs(np.sin(9 * A + 2 * np.pi * S / (RT * 5.2) * 2.)) ** 3; hi = mon(vo("lap_thung_cao", t.diem(S, A, f), vl("day"), day=True), nho=2., to=5., khe=.7); HI.append((hi, NHOM_LAP)); _mau("thung", t, RT * 1.06, LT, 6, 3.)
    t = Truc((z + (.4, 0, 0), z + (.4, 0, .66))); can("lap_ten", NHOM_LAP, t, .0085, 0., .66, [("day", .395, .425, .0017), ("day", .612, .632, .0017)], 6, .16, "go", 40, .0024, seed=61); lo, _ = LO.pop(); LO.append((lo, NHOM_LAP)); LAP["ten"] = lo


def _mau(ten, t, r, L, canh, lech):
    a = np.linspace(0, 2 * np.pi, canh, False); S, A = np.meshgrid(np.linspace(0, L, 5), a, indexing="ij"); cv = 2 * np.pi * r; uv = np.stack([np.tile(np.arange(canh + 1) / canh * cv, (5, 1)), np.repeat(np.linspace(0, L, 5)[:, None], canh + 1, 1)], -1); lo = vo("lap_" + ten, t.diem(S, A, np.full(S.shape, r / math.cos(math.pi / canh) ** .5)), None, uv=uv); LO.append((lo, NHOM_LAP)); LAP[ten] = lo


def _nut(v):
    """Nut vai buoc: dai ngang that eo, vong that o giua, hai duoi vai xoe xuong. +y = ra ngoai."""
    k = Khoi((-.10, -.05, -.085), (.10, .095, .085), v, False); k.cau((0, .008, 0), (.060, .044, .050)); f = dict(nor=(0, 1, 0), k=.004)
    k.loc([(-.090, -.020, .020), (-.055, .030, .034), (-.010, .056, .024), (.035, .050, -.010), (.072, .012, -.038), (.088, -.020, -.044)], [.026, .030, .031, .030, .028, .024], .014, ranh=3, sau=.30, **f); k.loc([(.088, -.020, .034), (.055, .026, .036), (.022, .044, .026)], [.024, .028, .024], .014, ranh=3, sau=.30, **f); k.loc([(-.020, .044, -.024), (-.052, .028, -.036), (-.086, -.020, -.030)], [.024, .028, .024], .014, ranh=2, sau=.30, **f)
    a = np.linspace(-.6, 3.7, 20); k.loc([(-.004 + .020 * math.sin(i * .8), .010 + .054 * math.sin(i), .058 * math.cos(i)) for i in a], .020, .011, nor=[(0, math.sin(i), math.cos(i)) for i in a], ranh=2, sau=.34, k=.003, tho=True)
    return [*k.mang(), *k.mang(3, 1, None, .0005)]


def nut_vai():
    from kim_loai import _nho
    v1, q1, v2, q2 = _nho("LgNut", _nut, .0022); z = V3(4.4, 0, .2); hi = luoi("lap_nut_cao", v1, q1, vl("vai")); deform(hi, lambda P, N: P + N * (.0022 * fbm(P, 45, 3, seed=2))[:, None] + z); hi.data.uv_layers.new(name="UVMap"); L = np.empty(len(hi.data.loops), np.int32); hi.data.loops.foreach_get("vertex_index", L); hi.data.uv_layers[0].data.foreach_set("uv", (np.stack([v1[:, 0] + v1[:, 1] * .6, v1[:, 2] + v1[:, 1] * .5], 1)[L] / .0042).astype(F4).ravel()); mon(hi, nho=2., to=6.); HI.append((hi, NHOM_LAP))
    lo = luoi("lap_nut", v2 + z, q2); m = lo.modifiers.new("d", "DECIMATE"); m.ratio = 260 / tris(lo); apply(lo); unwrap(lo, 66, .004); ti_uv(lo, 1.1); LO.append((lo, NHOM_LAP)); LAP["nut"] = lo


# ================================================================== 9. manh dung lai dai lap (khong nuong, chi muon UV)
CUOI = []          # (vat, ten dai lap): UV con o he met cua mau


def day_thap(ten, C, r=RT, canh=6, doan=3, xo=(0, 0)):
    """Day thung thap: UV lap lai moi LT * r / RT met; xo: hai dau tum nho."""
    t = Truc(C); lt = LT * r / RT; k = max(int(round(t.L / (lt / doan))), 2); s = np.linspace(0, t.L, k + 1); a = np.linspace(0, 2 * np.pi, canh, False); S, A = np.meshgrid(s, a, indexing="ij"); V = t.diem(S, A, np.full(S.shape, r * 1.06 / math.cos(math.pi / canh) ** .5)); cv = 2 * np.pi * RT * 1.06; Q, U = [], []
    for i in range(k):
        v0 = (i % doan) / doan * LT; v1 = v0 + LT / doan
        for j in range(canh): q = (j + 1) % canh; Q.append((i * canh + j, i * canh + q, (i + 1) * canh + q, (i + 1) * canh + j)); U += [(j / canh * cv, v0), ((j + 1) / canh * cv, v0), ((j + 1) / canh * cv, v1), (j / canh * cv, v1)]
    o = luoi(ten, V.reshape(-1, 3), Q); o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(U, F4).ravel()); CUOI.append((o, "thung")); return o


def mui_ten(i, a, b, gay):
    """Mot mui ten: than (dai lap 'ten'), duoi khop dau mau hoac gay ngang."""
    q = np.random.default_rng(70 + i); a, b = V3(*a), V3(*b); d = (b - a) / np.linalg.norm(b - a); a = a - d * .12; L = np.linalg.norm(b - a) - (.10 if gay else 0); t = Truc((a, a + d * L), .004, 80 + i); s = np.array([0, L - .66, L - .27, L - .265, L - .235, L - .23, L - .02, L]) if not gay else np.array([0, L - .37, L * .75, L - .03, L]); s = np.unique(s[s >= 0]); y = np.abs((.37 if gay else .66) - (L - s)).clip(0, .66); a_ = np.linspace(0, 2 * np.pi, 6, False); S, A = np.meshgrid(s, a_, indexing="ij"); R = np.full(S.shape, .0088 / math.cos(math.pi / 6) ** .5)
    if gay: R = R * 1.25; S[-1] += q.uniform(-.012, .034, 6)
    V = t.diem(S, A, R); cv = 2 * np.pi * .0085; F, T, U = [], [], []; m = len(s)
    for k in range(m - 1):
        for j in range(6): p = (j + 1) % 6; F.append((k * 6 + j, k * 6 + p, (k + 1) * 6 + p, (k + 1) * 6 + j)); U += [(j / 6 * cv, y[k]), ((j + 1) / 6 * cv, y[k]), ((j + 1) / 6 * cv, y[k + 1]), (j / 6 * cv, y[k + 1])]
    C = V[-1].mean(0) - d * .01; W = np.vstack([V.reshape(-1, 3), C])
    for j in range(6): T.append((m * 6, (m - 1) * 6 + j, (m - 1) * 6 + (j + 1) % 6)); U += [(cv * (j + .5) / 6, y[-1] - .01), (j / 6 * cv, y[-1] - .001), ((j + 1) / 6 * cv, y[-1] - .001)]
    o = mesh_tron("lg_ten%d" % i, W, F, T); o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(U, F4).ravel()); CUOI.append((o, "ten")); return t, L


# ================================================================== 10. vai: tranh lung_vai (co, dai lua, khan buoc, soi, long vu)
O_KHAN, O_LUA, O_DUOI = (0, 0, .22, 1), (.22, .30, .11, .70), (.33, .30, .11, .70); O_CO = ((.44, 0, .15, 1), (.59, 0, .15, 1), (.74, 0, .14, 1)); O_TO = ((.88, .36, .06, .64), (.94, .36, .06, .64)); O_CHUM = (.88, .19, .12, .16); O_LO = (.88, 0, .12, .18); O_VU = [(.22 + i * .055, 0, .055, .29) for i in range(4)]


def ve_co(w, h, W, H, seed, luoi, mau, ys=.35, ria=.004, lo=2, nep=.030, dam=1., duoi=.45):
    """Vai mong cu, mep mem, luoi dai vuot nhon nhu co trong anh chinh. luoi: [(tam goc 0..1, nua rong 0..1, y ngon 0..1, lech ngon ngang, y tach 0..1)]. Hang 0 = mep buoc."""
    r = np.random.default_rng(seed); U = r.uniform; sx, sy = w / W, h / H; k_ = [seed * 50]
    def n(lx, ly, p=1.3): k_[0] += 1; return nhieu2(h, w, max(lx * sx, .7), max(ly * sy, .7), k_[0], p)
    y, x = np.mgrid[0:h, 0:w].astype(F4); u = (x + .5) / w; v = (y + .5) / h; song = .030 * n(.30, .16) * ss(.1, .6, v); D = np.full((h, w), -9., F4); e = ria * (.55 * n(.02, .05) + .30 * n(.004, .012)) * ss(.0, .12, v)
    for c, b, ye, le, yt in luoi:
        t = np.clip((v - yt) / (ye - yt), 0, 1.3); cx = c + le * t ** 1.5 + song * (.6 + .8 * c); hw = b * np.where(t < 1, np.maximum(1 - t, 0) ** .78 * (1 + .10 * np.sin(t * 9 + c * 20)), 0); D = np.maximum(D, np.where(t < 1, (hw - np.abs(u - cx)) * W + e * np.minimum(hw / b * 2.5, 1), -9.))
    D = np.minimum(D, np.minimum(u, 1 - u) * W + .8 * e - .001)
    for _ in range(lo): cx, cy, a = U(.2, .8), U(.16, .62), U(.003, .007); D = np.minimum(D, np.hypot((u - cx + .4 * (v - cy)) * W, (v - cy) * H * U(.10, .22)) - a + .0008 * n(.004, .010))
    px = 1 / min(sx, sy); s1 = n(.0010, .07, 1.); tu = np.where(s1 > 1.3, .006, 0) + np.where(s1 > 2.0, .009, 0); A = np.maximum(np.clip(D / px + .5, 0, 1), .8 * np.clip((D + tu) / px, 0, 1) * ss(.10, .3, v)); A = A * ((x > 1) & (x < w - 2) & (y < h - 2)); A = np.where((A > .4) & ~_noi(A > .4), 0, A)
    G = .8 * n(nep, .55, 1.7) + .35 * n(nep * .45, .30, 1.5); f1, f2 = n(.0013, .16, 1.), n(.0022, .0022); nen, toi, sang = map(hx, mau); C = np.tile(nen, (h, w, 1)); C = _ts(C, toi, ss(.1, -1.5, G) * .85 * dam); C = _ts(C, sang, ss(.2, 1.6, G) * .70 * dam); C = _ts(C, toi, ss(.35, 1.0, v + .06 * n(.08, .15)) * duoi); C = _ts(C, hx("#2A1614"), ss(1.0, 1.7, n(.05, .12, 1.5)) * .45); C = _ts(C, hx("#A89C8C"), ss(1.1, 2., n(.06, .20, 1.5)) * .30)
    C = C * (1 + .055 * f1 + .03 * f2)[..., None].clip(.7, 1.35); C = _ts(C, C * 1.25 + .03, ss(.0028, .0006, np.abs(D - .0006)) * .5); C = C * (1 - .22 * ss(.018, .003, D))[..., None]; Hh = G * .0032 + f1 * .00022 + f2 * .00015; gx = (np.roll(Hh, -1, 1) - np.roll(Hh, 1, 1)) * .5 * sx; gy = (np.roll(Hh, 1, 0) - np.roll(Hh, -1, 0)) * .5 * sy; N = nm(np.stack([-gx.clip(-1.2, 1.2), -gy.clip(-1.2, 1.2), np.ones_like(gx)], -1)) * .5 + .5
    return np.concatenate([C.clip(0, 1), A[..., None]], -1).astype(F4), N.astype(F4), np.stack([np.clip(.82 + .16 * G, .4, 1), np.clip(.9 + .02 * f2, .7, 1), 0 * G], -1).astype(F4)


def ve_chum(w, h, seed):
    """Chum soi xo o dau day dut."""
    r = np.random.default_rng(seed); y, x = np.mgrid[0:h, 0:w].astype(float); v = y / h; A = np.zeros((h, w)); C = np.tile(hx("#5C5344"), (h, w, 1))
    for i in range(26): c = .5 + r.uniform(-.10, .10); d = r.uniform(-.38, .38); L = r.uniform(.35, .98); q = (c + d * (v / L) ** 1.3 + .03 * np.sin(v * r.uniform(6, 16) + i)) * w; m = (np.abs(x - q) < r.uniform(.8, 1.7) * (1 - .4 * v / L)) & (v < L); A[m] = 1; C[m] = hx("#6E6450") * r.uniform(.5, 1.25)
    A *= (x > 1) & (x < w - 2); N = np.tile((.5, .5, 1.), (h, w, 1)); return np.concatenate([C.clip(0, 1), A[..., None]], -1), N, np.tile((.9, .9, 0.), (h, w, 1))


def ve_vu(w, h, seed):
    """Mat phien long vu cu, nau xam: hang 0 = phia truoc, cot 0 = sat ong long. To kin o; hinh vien va khe tach nam o luoi (phien_vu), nen khong co rang cua cua alpha."""
    n = lambda lx, ly, k: nhieu2(h, w, lx, ly, seed * 7 + k); y, x = np.mgrid[0:h, 0:w].astype(float); y /= h; x /= w; soi, chum, lon = n(w * 1.2, 1.1, 0), n(w * .9, 5., 1), n(w * .7, 42., 2); vach = ss(.35, .85, .5 + .5 * np.sin(2 * np.pi * (y * 5.2 + .22 * x + .10 * lon) + seed))
    C = _ts(np.tile(hx("#564E47"), (h, w, 1)), hx("#322C28"), ss(-.2, 1.8, chum) * .60); C = _ts(C, hx("#827A6F"), ss(.3, 2.2, soi) * .42); C = _ts(C, hx("#3C322B"), vach * .42); C = _ts(C, hx("#4E3B34"), ss(.6, 1.8, lon) * .25); C = _ts(C, hx("#2C2521"), ss(.55, 1., x) * .30); C = _ts(C, hx("#A59A88"), ss(.09, .02, x) * .65)
    H = .55 * soi + .8 * chum; g = (np.roll(H, 1, 0) - np.roll(H, -1, 0)) * .11; N = nm(np.stack([0 * g, -g.clip(-.6, .6), 0 * g + 1], -1)) * .5 + .5; A = 0 * x + 1; return np.concatenate([C.clip(0, 1), A[..., None]], -1), N, np.stack([.62 + .38 * ss(.0, .5, x), .86 + .04 * soi.clip(-1, 1), 0 * x], -1)


def phien_vu(ten, t, tr, L, goc, dai, cao, o, seed):
    """Mot phien long vu bang luoi that: vien cong thon ve phia truoc, soi nga ve duoi ten, vai khe tach tu nhien xoe dan ra mep, co the co mot thuy gay cut."""
    q = np.random.default_rng(seed); U = q.uniform; e = 2.5 / t.S; k = int(q.integers(2, 4)); c = np.sort(np.linspace(.10, .92, k + 2)[1:-1] + U(-.075, .075, k)); E = np.r_[0, c, 1]; cut = int(q.integers(1, k + 1)) if U() < .6 else -1; s0 = L - .036 - dai - .5 * cao
    ho = lambda u: cao * np.interp(u, [0, .05, .16, .35, .60, .84, 1], [.07, .26, .52, .80, .97, 1., .86]); vr = np.array([0, .45, .82, 1.])
    for i, (a, b) in enumerate(zip(E[:-1], E[1:])):
        m = 6 if b - a > .30 else 5; w = .5 - .5 * np.cos(np.linspace(.16, math.pi - .16, m)); w = (w - w[0]) / (w[-1] - w[0]); K = U(.45, .62) if i == cut else 1.; tr_, ph = (U(.05, .13) if i else 0.), (U(.05, .13) if i < k else .04); y0 = U(.10, .45); nga = U(-.16, .16); dinh = 1 - np.where(w < .5, .20, .13) * np.abs(2 * w - 1) ** 3 * (1 + (i == cut) * .6) + U(-.02, .02, m) * (1 + (i == cut) * 3); X, UV = [], []
        for v in vr:
            g = ss(y0, 1.15, v); x = a + tr_ * g * .5 * (b - a) * 1.6 + (b - a) * w * (1 - (tr_ + ph) * .8 * g); r = ho(a + (b - a) * w) * v * K * (dinh if v == 1 else 1); X.append(tr.diem(s0 + x * dai + .62 * r, goc + .30 * (x - .5) + .16 * v ** 2 + nga * v ** 1.5, .0074 + r)); UV.append(np.stack([o[0] + e + (o[2] - 2 * e) * (r / cao).clip(0, 1), o[1] + o[3] - e - (o[3] - 2 * e) * (a + (b - a) * w)], -1))
        ob = vo("%s_%d" % (ten, i), np.stack(X, 1), None, kin=False, uv=np.stack(UV, 1)); rigid(ob, "spine_03"); t.vat.append(ob)


def manh(ten, t, C, W, o, ngoai, n=5, seg=10, nep=1.5, sau=.018, xoay=(0., 0.), xuong="spine_03", seed=1, goc=None):
    """Manh vai thon doc duong C, be rong W (tung diem), quay dan xoay (radian), nep doc; UV phu kin o tranh o."""
    P = deu(C, seg + 1); v = np.linspace(0, 1, seg + 1); T = nm(np.gradient(P, axis=0)); w = np.interp(v, np.linspace(0, 1, len(W)), W); F = nm(np.asarray(ngoai, float) - T * (T @ np.asarray(ngoai, float))[:, None]); E = np.cross(T, F); k0 = ss(.0, .30, v)[:, None]; G0 = None if goc is None else np.asarray(goc, float) * (1 if E[0] @ np.asarray(goc, float) >= 0 else -1); g = np.interp(v, np.linspace(0, 1, len(xoay)), xoay)[:, None]; E, F = E * np.cos(g) + F * np.sin(g), F * np.cos(g) - E * np.sin(g); E = E if G0 is None else nm(G0 * (1 - k0) + E * k0); u = np.linspace(0, 1, n); q = perlin(np.stack([v * 3.1, 0 * v + seed, 0 * v], -1))[:, None]
    h = np.cos(2 * np.pi * nep * u[None] + 3 * q + seed) * sau * np.minimum(w / w.max() * 1.6, 1)[:, None]; X = P[:, None] + E[:, None] * ((u - .5)[None] * w[:, None])[..., None] + F[:, None] * h[..., None]; if_ = np.cross(X[0, 1] - X[0, 0], X[1, 0] - X[0, 0]) @ F[0] < 0; px = np.array(o); e = 3 / t.S; us = px[0] + e + (px[2] - 2 * e) * u; vs = px[1] + px[3] - e - (px[3] - 2 * e) * v; uv = np.stack([np.tile(us, (seg + 1, 1)), np.repeat(vs[:, None], n, 1)], -1)
    if if_: X, uv = X[:, ::-1], uv[:, ::-1]
    ob = vo(ten, X, None, kin=False, uv=uv); t.vat.append(ob)
    if xuong == "spine_03": rigid(ob, xuong)
    else: k = np.repeat(ss(.02, .62, v)[:, None], n, 1).ravel(); set_weights(ob, ["spine_03", xuong], np.stack([1 - k, k], 1))
    return ob


def ve_lo(w, h, seed):
    """Lo thung toi tren ao quanh cho can dam vao: long den, mep xo toe soi do tham."""
    y, x = np.mgrid[0:h, 0:w].astype(float); u, v = (x + .5) / w * 2 - 1, (y + .5) / h * 2 - 1; a = np.arctan2(v, u); d = np.hypot(u, v); P = np.stack([np.cos(a), np.sin(a), 0 * a + seed], -1); m = .44 + .20 * perlin(P * 1.6) + .08 * perlin(P * 5); soi = ss(.35, .75, perlin(P * 19)) * .34 * (.5 + 1. * perlin(P * 3 + 5)).clip(0, 1); A = (d < m + soi) & (np.maximum(np.abs(u), np.abs(v)) < .97); k = ss(m - .34, m + .04, d)
    C = _ts(np.tile(hx("#080506"), (h, w, 1)), hx("#4A2122"), k); C = _ts(C, hx("#7A4A45"), ss(m + .02, m + .10, d) * .8); q = np.stack([-u * k * .5, v * k * .5, 0 * u + 1], -1); return np.concatenate([C, A[..., None] * 1.], -1), nm(q) * .5 + .5, np.stack([.4 + .5 * k, 0 * u + .95, 0 * u], -1)


def lo_thung(ten, t, c, n, d, r, R, seed):
    """Tam nho om sat ao quanh cho can dam vao (thay cho manh vai hinh sao), di theo ao."""
    e1 = nm(np.cross(n, (.1, .2, 1.))); e2 = np.cross(n, e1); g = np.random.default_rng(seed).uniform(0, 6.3); u = np.linspace(-1, 1, 4); a, b = np.meshgrid(u, u, indexing="ij"); a, b = a * math.cos(g) - b * math.sin(g), a * math.sin(g) + b * math.cos(g); X = c + (e1 * a[..., None] + e2 * b[..., None]) * R; X = X - (d - n * (d @ n)) * (.30 * R)
    for i in np.ndindex(4, 4): h = AO["b"].find_nearest(Vector(X[i])); m = V3(*h[1]); X[i] = V3(*h[0]) + m * (1 if m @ n > 0 else -1) * .0045
    o = O_LO; e = 2 / t.S; f = (u + 1) / 2; uv = np.stack(np.meshgrid(o[0] + e + (o[2] - 2 * e) * f, o[1] + e + (o[3] - 2 * e) * f, indexing="ij"), -1)
    if np.cross(X[1, 0] - X[0, 0], X[0, 1] - X[0, 0]) @ n > 0: X, uv = X[:, ::-1], uv[:, ::-1]
    ob = vo(ten, X, None, kin=False, uv=uv); t.vat.append(ob); return theo_ao(ob, 1.)


def khan_cung(ten, t, x0, x1, tren, roi, nu=18, nv=10, seed=1):
    """Tam gie rach vat doc mep duoi than cung tu x0 toi x1, vong xuong tren ao. tren: om nguoc len than cung (x ban kinh), roi: do ru xuong (m), ca hai theo tung diem doc cung."""
    g = np.linspace(0, 1, nu); f = lambda q: np.interp(g, np.linspace(0, 1, len(q)), q); s = np.linspace(_bx(x0), _bx(x1), nu); C, T, _, _ = CU.lay(s); T2 = T[:, [0, 2]] / np.linalg.norm(T[:, [0, 2]], axis=1)[:, None]; E = np.stack([T2[:, 1], 0 * g, -T2[:, 0]], 1); Rr = r_cung(s) + np.interp(s, [QUAN[0] + .050, QUAN[0] + .070, QUAN[1] - .066, QUAN[1] - .050, QUAN[1] - .004, QUAN[1] + .006, QUAN[1] + .060, QUAN[1] + .090], [.0050, .0135, .0135, .0050, .0050, .0160, .0160, .0050]); a, b = -f(tren) * Rr, f(roi); X = np.empty((nu, nv, 3)); W = np.empty((nu, nv))
    for i in range(nu):
        w = np.r_[np.linspace(a[i], .95 * Rr[i], 5)[:-1], np.linspace(.95 * Rr[i], b[i], nv - 4)]; h = E[i] * .35 + V3(.10, 0, -.80); X[i] = C[i] + E[i] * np.minimum(w, Rr[i] * .9)[:, None] + h * np.maximum(w - Rr[i] * .9, 0)[:, None]; y = np.full(nv, np.nan); W[i] = w
        for j in range(nv):
            q = y_ao(X[i, j, 0], X[i, j, 2], .02); y[j] = np.nanmax([-9 if q is None else q + .014, C[i, 1] + math.sqrt(max(Rr[i] ** 2 - w[j] ** 2, 0)) if abs(w[j]) < Rr[i] else -9])
        l = w - w[0]; ok = y > -5; y = np.interp(l, l[ok], y[ok]); X[i, :, 1] = .45 * y + .55 * np.maximum(_cang(l, y), y)
    X[1:-1, 1:, 1] = np.maximum(.5 * X[1:-1, 1:, 1] + .25 * (X[:-2, 1:, 1] + X[2:, 1:, 1]), X[1:-1, 1:, 1] - .01); r = np.random.default_rng(seed); k = ss(.4, 1.8, W / Rr[:, None]); z = 0 * g
    for c, d, m in zip(np.sort(r.uniform(.08, .95, 5)), r.uniform(.035, .085, 5), r.uniform(.016, .040, 5)): z = z + m * np.exp(-((g - c) / d) ** 2)
    z = z + .010 * np.sin(g * 21 + seed); X[..., 1] += np.maximum(z, 0)[:, None] * k; X[..., 0] += (.016 * np.sin(g * 13 + seed))[:, None] * k; o = O_KHAN; e = 3 / t.S; uv = np.stack([o[0] + e + (o[2] - 2 * e) * (W - W[:, :1]) / (W[:, -1:] - W[:, :1]), np.repeat((o[1] + o[3] - e - (o[3] - 2 * e) * g)[:, None], nv, 1)], -1)
    if np.cross(X[1, 0] - X[0, 0], X[0, 1] - X[0, 0])[1] > 0: X, uv = X[:, ::-1], uv[:, ::-1]; k = k[:, ::-1]
    ob = vo(ten, X, None, kin=False, uv=uv); t.vat.append(ob); return theo_ao(ob, (.8 * k ** 2).ravel())


def it_soc(B, seed):
    """Bot soc doc deu cua ve_tam_vai: lam nhoe mau theo chieu ngang roi them mang loang."""
    h, w = B.shape[:2]; C = B[..., :3]; M = np.stack([mo2(C[..., i], max(w // 40, 2)) for i in range(3)], -1); C = .45 * C + .55 * M; g = nhieu2(h, w, w * .30, w * .55, seed) + .5 * nhieu2(h, w, w * .08, w * .12, seed + 1); C = C * (1 + .15 * g)[..., None].clip(.55, 1.5); C = _ts(C, hx("#39241F"), ss(.9, 1.9, nhieu2(h, w, w * .22, w * .18, seed + 2)) * .55); return np.concatenate([C.clip(0, 1), B[..., 3:]], -1).astype(F4)


def vai(ft):
    t = TamVai("lung_vai", CO // 2); S = t.S; ve = lambda o, W, H, sd, l, m, **k: t.dat(o, ve_co(*t.o_px(o)[2:], W, H, sd, l, m, **k)); xam, nau, tim = ("#5A534C", "#2B2725", "#837A6E"), ("#574D47", "#292324", "#7E7267"), ("#5E4C4A", "#352A2B", "#8C7872")
    p = t.o_px(O_KHAN); B, N, M = ve_tam_vai(p[3], p[2], .66, .30, 505, lai=5, dai=.09, khe=.55, ben=.03, lo=9, lo_r=(.004, .015), nghieng=.10, mau=("#4C443D", "#25201D", "#75695C"), ban=.55, bui=.35, det=.0032, tua=.016); q = lambda A: A.transpose(1, 0, 2); B = it_soc(B, 21); N = q(N); t.dat(O_KHAN, (q(B), np.stack([1 - N[..., 1], 1 - N[..., 0], N[..., 2]], -1), q(M)))          # xoay tranh: mep tren cua vai = cot 0
    ve(O_LUA, .11, .56, 502, [(.36, .33, .99, .14, .46), (.70, .26, .80, .16, .40)], tim, nep=.024, duoi=.35, lo=2); D_ = ve_tam_vai(*t.o_px(O_DUOI)[2:], .14, .50, 506, lai=2, dai=.17, khe=.75, so_khe=2, ben=.018, lo=6, lo_r=(.003, .009), nghieng=.12, mau=("#4C443D", "#25201D", "#75695C"), ban=.55, bui=.35, det=.0032, tua=.014, thu=.8); t.dat(O_DUOI, (it_soc(D_[0], 22), D_[1], D_[2]))
    ve(O_CO[0], .09, .46, 510, [(.40, .38, .985, .24, .04), (.80, .16, .56, .06, .03)], xam, lo=3, nep=.018); ve(O_CO[1], .12, .76, 511, [(.40, .38, .99, .10, .03), (.76, .18, .66, .06, .02), (.95, .05, .34, .0, .0)], nau, lo=6, nep=.020); ve(O_CO[2], .13, .46, 512, [(.18, .17, .74, -.04, .10), (.48, .19, .985, .06, .12), (.80, .17, .62, .04, .08)], nau, lo=4, nep=.022)
    for i, o in enumerate(O_TO): ve(o, .040, .42, 514 + i, [(.45, .42, .985, (.18, -.15)[i], .06)] + ([(.75, .20, .55, .1, .05)] if i else []), (xam, nau)[i], lo=1, nep=.012, ria=.003)
    p = t.o_px(O_CHUM); t.dat(O_CHUM, ve_chum(p[2], p[3], 9)); p = t.o_px(O_LO); t.dat(O_LO, ve_lo(p[2], p[3], 3))
    for i, o in enumerate(O_VU): p = t.o_px(o); t.dat(o, ve_vu(p[2], p[3], 520 + i))
    # dai lua tim: mot dai thon hinh chu S buoc duoi hai vong vang, bay ra sau than cung va xuong, ngon che doi
    g = CU.lay(np.array([S_TREN + .130]))[0][0]; T0 = CU.lay(np.array([S_TREN + .130]))[1][0]
    manh("lg_lua1", t, [g + V3(.012, .036, -.008), g + V3(-.030, .060, -.050), g + V3(-.085, .066, -.125), g + V3(-.150, .045, -.200), g + V3(-.185, .025, -.285), g + V3(-.215, .035, -.365), g + V3(-.262, .050, -.430), g + V3(-.275, .050, -.500)], [.040, .078, .100, .104, .096, .086, .070, .045], O_LUA, (.25, -1, .25), 5, 18, 1.35, .012, (0, .35, -.30, -.10, .45, .8), seed=2, goc=T0)
    # co: goc mep nam doc can, cach ngon a met
    def co(k, a, dx, W, o, xo, sd, nn=(.25, -1, .1), seg=8, n=4, nep=1.5):
        tr, r = CAN[k]; q, T = (z[0] for z in tr.lay(np.array([tr.L - a]))[:2]); dx = [V3(*d) for d in dx]; e = dx[0] * 0 + dx[1] / np.linalg.norm(dx[1]); e = e - T * (e @ T); e /= np.linalg.norm(e) + 1e-6; dx[0] = e * r * .9; manh("lg_co_%s_%d" % (k, sd), t, [q + d for d in dx], W, o, nn, n, seg, nep, .30 * max(W) ** 1.0 * .32, xo, "flag_" + k if POLE[k][3] else "spine_03", sd, T)
    co("p2", .30, [(0, 0, 0), (.055, .035, -.09), (.125, .06, -.25), (.185, .085, -.44), (.265, .11, -.70)], [.125, .115, .10, .085, .055], O_CO[1], (.1, -.25, .25, -.2, .5), 5, seg=14, n=5, nep=1.6); co("p2", .215, [(0, 0, 0), (.080, .035, -.06), (.170, .065, -.15), (.215, .08, -.27), (.285, .10, -.40)], [.075, .078, .07, .058, .035], O_CO[0], (0, .3, -.3, .5, .9), 4, seg=11, n=4, nep=1.2)
    J = np.random.default_rng(77); U = J.uniform
    def to(k, a, d, W, o=None, seg=6, nn=None):          # manh nho: d = diem cuoi so voi can
        d = V3(*d); L = np.linalg.norm(d); b = V3(d[0] * .55, d[1] * .6, d[2] * .28) + U(-.10, .10, 3) * L * .5; c = V3(d[0] * .9, d[1] * .9, d[2] * .64) + U(-.10, .10, 3) * L * .6; o = o or O_TO[J.integers(2)]; co(k, a, [(0, 0, 0), b, c, d], [W * .9, W, W * .85, W * .5], o, (U(-.4, .4), U(-.6, .6), U(-.9, .9), U(-1.4, 1.4)), 20 + int(a * 100), nn or (U(-.6, .6), -1, U(-.2, .3)), seg, 4 if W > .08 else 3, 1.4 if W > .08 else .8)
    for a, d, W in ((.045, (-.075, .02, -.15), .026), (.075, (-.050, .03, -.20), .030), (.215, (.18, .04, -.16), .030), (.245, (.17, .06, -.29), .036), (.29, (.07, .05, -.15), .024), (.46, (-.12, .03, -.33), .036), (.49, (-.15, .04, -.21), .028), (.53, (.17, .05, -.17), .040), (.60, (.05, .08, -.14), .026)): to("p1", a, d, W)
    for a, d, W in ((.17, (-.05, .04, -.17), .024), (.37, (.05, .05, -.20), .028), (.46, (.09, .06, -.30), .030), (.50, (.02, .05, -.24), .024)): to("p2", a, d, W)
    for a, d, W, o in ((.355, (.04, .03, -.13), .035, None), (.42, (.03, .05, -.21), .040, None), (.475, (.02, .03, -.15), .030, None), (.55, (.08, .07, -.36), .105, O_CO[2]), (.63, (.03, .05, -.24), .060, O_CO[0]), (.70, (.0, .04, -.15), .030, None), (.765, (.02, .05, -.12), .026, None)): to("p3", a, d, W, o)
    for a, d, W, o in ((.355, (.03, .04, -.13), .032, None), (.43, (.05, .05, -.20), .045, O_CO[0]), (.50, (.02, .06, -.16), .030, None), (.575, (.05, .09, -.40), .110, O_CO[2]), (.66, (.02, .05, -.22), .050, O_CO[0])): to("p4", a, d, W, o, 8, (.8, -.5, .1))
    to("p5", .20, (.05, .05, -.13), .035); to("p6", .23, (-.05, .05, -.13), .035)
    # gie rach vat doc mep duoi than cung, nut buoc o cuoi, hai duoi dai ngan khac nhau
    khan_cung("lg_khan", t, -.19, .30, (.15, .30, .10, .45, .95), (.11, .22, .33, .31, .25, .12), seed=4); q = NUT_[0]; duoi = lambda i, P, W, x, sd, sau=.016: theo_ao(manh("lg_duoi%d" % i, t, ap(P, .026, False), W, O_DUOI, (0, 1, .15), 4, 9, 1.4, sau, x, seed=sd), np.repeat(ss(.25, .8, np.linspace(0, 1, 10))[:, None] * .85, 4, 1).ravel())
    duoi(0, [(q[0] + .005, q[1] - .005, q[2] - .02), (q[0] + .045, q[2] - .13), (q[0] + .050, q[2] - .27), (q[0] + .085, q[2] - .40), (q[0] + .075, q[2] - .53)], [.05, .10, .13, .12, .09], (0, .4, -.25, .3, -.4), 12); duoi(1, [(q[0] - .010, q[1] - .005, q[2] - .02), (q[0] - .040, q[2] - .12), (q[0] - .035, q[2] - .24), (q[0] - .070, q[2] - .37)], [.04, .08, .10, .07], (.2, -.3, .3, -.5), 13)
    for i, (k, v) in enumerate(VAO.items()): lo_thung("lg_lo_" + k, t, *v, 60 + i)
    chum = lambda ten, p, d, L, W, x=0: manh(ten, t, [p, p + V3(*d) * L * .5, p + V3(*d) * L + V3(0, 0, -L * .15)], [W * .5, W, W], O_CHUM, (0, 1, .1) if x else (0, -1, .1), 2, 3, .5, .0, (x * 1.57, x * 1.57), seed=1)
    for i, x in enumerate((0, 1)): chum("lg_xo_b%d" % i, DUT[0], (0, 0, -1), .10, .040, x)
    for i, (q, d) in enumerate(DUT[2:]): chum("lg_xo_a%d" % i, q, d, .075, .034, i % 2)
    for i, (q, d) in enumerate(DUT[1]): chum("lg_xo_c%d" % i, q, d, .085, .030)
    # long vu
    for i, (tr, L, sd) in enumerate(TEN):
        q = np.random.default_rng(sd); dai, cao, g = q.uniform(.175, .205), q.uniform(.036, .042), q.uniform(0, 2.1)
        for j in range(3): phien_vu("lg_vu%d_%d" % (i, j), t, tr, L, g + 2 * np.pi * j / 3, dai * q.uniform(.95, 1.03), cao * q.uniform(.92, 1.05), O_VU[(i + j) % 4], sd * 10 + j)
    return t.xong()


# ================================================================== 11. day deo, tua, xep dat
TEN = []; VAO = {}; CHE = []


def thap_cuoi(ft, fd):
    """Cac manh thap dung dai lap: day deo cheo lung, day quan dau cung, dai da, ten."""
    for i, (a, b) in enumerate(ARROW):
        gay = i in (2, 3, 6); t, L = mui_ten(i, a, b, gay)
        if not gay: TEN.append((t, L, 90 + i))
    # quan tay cam: hai doan day thung that quan quanh than, vong khong deu, mot dau tut ra
    def quan(ten, s0, s1, r, vong, seed, dau=0):
        q = np.random.default_rng(seed); k = np.linspace(0, 1, int(vong * 11) + 1); a = 2 * np.pi * vong * k + seed; s = s0 + (s1 - s0) * np.interp(k * vong, np.arange(int(vong) + 2), np.cumsum(np.r_[0, q.uniform(.75, 1.25, int(vong) + 1)]) / vong).clip(0, 1); P = CU.diem(s, a, (r_cung(s) + .0035 + r * .95 + .0012 * np.sin(a * .7 + seed)) * (1 - .045 * np.cos(2 * a)))
        if dau: d = V3(*CU.lay(np.array([s[-1]]))[1][0]) * .3 + V3(0, .5, -1); e = P[-1]; P = np.vstack([P, *[[e + V3(d[0] * x, .030 * math.sin(x * 2.4), -x) * dau] for x in (.15, .35, .6, .85, 1.)]]); DUT.append((P[-1] + V3(0, 0, .010), (.1, .2, -1)))
        day_thap(ten, P, r, 4, 6)
    quan("lg_q0", QUAN[0] + .004, QUAN[0] + .054, .0050, 4.6, 1); quan("lg_q1", QUAN[1] - .050, QUAN[1] - .004, .0050, 4.2, 5, .15)
    # nut vai nho tren than cung, day ngan buoc quanh va hai dau xo
    s0 = _bx(.285); C0 = CU.lay(np.array([s0]))[0][0]; NUT_[0] = q = C0 + V3(-.012, r_cung(s0) + .022, -.022); quan("lg_q2", s0 - .020, s0 + .016, .0052, 2.7, 3)
    for i, (P, r) in enumerate((([(q[0] + .02, q[1] + .010, q[2] - .01), (q[0] + .065, q[2] - .06), (q[0] + .080, q[2] - .15), (q[0] + .110, q[2] - .23)], .0058), ([(q[0] - .015, q[1] + .012, q[2] - .02), (q[0] - .005, q[2] - .09), (q[0] - .020, q[2] - .18)], .0052))): C = ap(P, .020, False); day_thap("lg_r%d" % i, C, r, 5, 4); DUT.append((C[-1] + V3(0, 0, .010), (.1, .1, -1)))
    # cho dam vao lung: day buoc xoan quanh goc can
    for k, (tr, r) in CAN.items():
        m = vao_bom(*POLE[k][:2]) if k in ("p1", "p2") else None
        if m is not None: print("VAO BOM", k, m.round(3)); [goc_can(o, *POLE[k][:2], .20, m) for o, _ in LO if o.name == "lg_" + k]; CHE.append((m, V3(*tr.T[350]), r * 1.06, 1.)); continue          # can cam vao bom: khong day buoc, khong lo thung, toc tu che goc
        c, n = cham(*POLE[k][:2]); d = tr.T[350]; e1 = nm(np.cross(d, (0, 0, 1.))); e2 = np.cross(d, e1); w = np.linspace(0, 2.9 if r > .02 else 2.2, 40); VAO[k] = (c, n, d, r, .070 if r > .02 else .056)
        print("CHAM", k, c.round(3), n.round(2)); [goc_can(o, *POLE[k][:2]) for o, _ in LO if o.name == "lg_" + k]
        q = tr.C[np.argmin(np.linalg.norm(tr.C - c, axis=1))]; day_thap("lg_b" + k, [q + d * (.040 + .0138 * u + .0025 * math.sin(4.2 * u)) + (e1 * math.cos(6.283 * u) + e2 * math.sin(6.283 * u)) * (r + .0052) for u in w], .0068, 5, 14)
    for i, (a, b) in enumerate(ARROW): c, n = cham(a, b, ben=i == 5); c = c + n * (.012 if i == 5 else 0); h = vao_than(a, b) if i in (0, 5) else None; [goc_can(o, a, b, .05 if h is None else .03, h) for o, _ in CUOI if o.name == "lg_ten%d" % i]; VAO["t%d" % i] = (c, n, nm(V3(*b) - V3(*a)), .009, .032)
    # day cung quan nhieu vong quanh vau o dau tren
    a, b = ft(750, 640), ft(803, 597); d = nm(b - a); e1 = nm(np.cross(d, (0, 1, 0))); e2 = np.cross(d, e1); k = np.linspace(0, 1, 40); w = 2 * np.pi * 3.2 * k; day_thap("lg_v0", a + (b - a) * (k + .10 * np.sin(w * .5))[:, None] * .92 + (e1 * np.cos(w)[:, None] + e2 * np.sin(w)[:, None] * 1.22) * (.0165 - .0020 * k + .0012 * np.sin(w * .6))[:, None], .0052, 5, 13)


def dung():
    doc_ao(); than_cung(); ft, fd = hai_dau(); can_giao(); day_cung(ft, fd); dai_lap(); nut_vai(); thap_cuoi(ft, fd); return ft, fd


def ban_sao_nut(M, ti, goc):
    """Ban sao nut vai (sau khi nuong): M = (ngang, ra ngoai, len)."""
    return (np.stack([nm(np.asarray(v, float)) for v in M], 1) * ti, np.asarray(goc, float))


def rap(size):
    """Gop ban thap, xep UV, nuong MB_lung, tra UV dai lap cho cac manh dung lai. Tra ve vat lung_go."""
    for i, (o, nh) in enumerate(LO):
        d = V3(0, 3. * nh, 0); deform(o, lambda P, N: P + d); a = o.data.attributes.new("doi", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", np.tile(d, (len(o.data.vertices), 1)).astype(F4).ravel()); a = o.data.attributes.new("so", "INT", "FACE"); a.data.foreach_set("value", np.full(len(o.data.polygons), i, np.int32))
    for o, nh in HI: deform(o, lambda P, N: P + V3(0, 3. * nh, 0))
    uvs = lambda o: (lambda q: (o.data.uv_layers[0].data.foreach_get("uv", q), q.reshape(-1, 2).astype(float))[1])(np.empty(len(o.data.loops) * 2, F4)); so = {k: i for i, (o, _) in enumerate(LO) for k, l in LAP.items() if l is o}; goc = {k: uvs(LAP[k]) for k in LAP}; bon = {k: 4 * sum(len(p.vertices) == 4 for p in LAP[k].data.polygons) for k in LAP}; nut = (verts(LAP["nut"]), [tuple(p.vertices) for p in LAP["nut"].data.polygons]); nut_v0 = nut[0] - V3(4.4, 3. * NHOM_LAP, .2)
    lo = join([o for o, _ in LO], "lung_go")
    for q in bpy.context.view_layer.objects: q.select_set(False)
    lo.select_set(True); bpy.context.view_layer.objects.active = lo; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=.0022, rotate=True, scale=True, shape_method="CONCAVE"); bpy.ops.object.mode_set(mode="OBJECT")
    U = uvs(lo); f = np.empty(len(lo.data.polygons), np.int32); lo.data.attributes["so"].data.foreach_get("value", f); st, tt = np.empty(len(f), np.int32), np.empty(len(f), np.int32); lo.data.polygons.foreach_get("loop_start", st); lo.data.polygons.foreach_get("loop_total", tt); goc_f = np.repeat(f, tt); print("UV %.3f..%.3f" % (U.min(), U.max()))
    AF = {}
    for k in LAP:
        m = U[goc_f == so[k]]; g = goc[k]
        if k == "nut": AF[k] = m; continue
        w = np.arange(len(g)) < bon[k]; X = np.c_[g[w], np.ones(w.sum())]; AF[k] = np.linalg.lstsq(X, m[w], rcond=None)[0]; e = np.abs(X @ AF[k] - m[w]).max(); assert e < 2e-3, (k, e)
    bake(lo, [o for o, _ in HI], "lung", size, cage=.011, ao=24) if XEM not in ("nhanh", "xep") else lo.data.materials.append(game_material("lung")); mt = lo.data.materials[0]
    d = np.empty(len(lo.data.vertices) * 3, F4); lo.data.attributes["doi"].data.foreach_get("vector", d); deform(lo, lambda P, N: P - d.reshape(-1, 3))
    bm = bmesh.new(); bm.from_mesh(lo.data); l = bm.faces.layers.int["so"]; bmesh.ops.delete(bm, geom=[q for q in bm.faces if q[l] in so.values()], context="FACES"); bm.to_mesh(lo.data); bm.free()
    for a in ("so", "doi"): lo.data.attributes.remove(lo.data.attributes[a])
    ra = [lo]
    for o, k in CUOI: u = uvs(o); o.data.uv_layers[0].data.foreach_set("uv", (np.c_[u, np.ones(len(u))] @ AF[k]).astype(F4).ravel()); o.data.materials.append(mt); ra.append(o)
    for i, (M, g) in enumerate(NUT): ra.append(mesh("lg_nut%d" % i, nut_v0 @ M.T + g, nut[1], mt, uv=AF["nut"]))
    o = join(ra, "lung_go"); rigid(o, "spine_03"); return o


NUT = []; NUT_ = [None]


if XEM == "can":
    reset(); ft, fd = dung(); vai(ft); H = [o for o, _ in HI]; Lo = [o for o, _ in LO]
    for o in Lo: o.hide_render = True
    print("CAO", sum(map(tris, H)), "THAP", sum(map(tris, Lo)), [(o.name, tris(o)) for o in Lo]); ghost(("lung",))
    if len(THU) > 1: [bpy.data.objects.remove(o) for o in list(bpy.context.scene.objects) if o.name.startswith("g_")]; [load_part(p) for p in ("nguc", "choang")]; shoot("_lung_can_h1", center=(.0, .5, 2.12), width=.75, dir=(.1, 1, .2)); shoot("_lung_can_h2", center=(-.70, .3, 3.22), width=.30, dir=(.2, -1, 0)); shoot("_lung_can_h3", center=(.45, .5, 1.9), width=.8, dir=(.3, 1, .15)); sys.exit()
    shoot("_lung_can_the", "the"); shoot("_lung_can_rear", "rear"); shoot("_lung_can_side", "side"); shoot("_lung_can_g1", center=(-.80, 0, 3.0), width=1.15); shoot("_lung_can_g3", center=(.5, 0, 3.2), width=1.3, dir=(0, 1, .1)); shoot("_lung_can_g4", center=(-.35, 0, 2.5), width=1.2, dir=(0, 1, .2)); shoot("_lung_can_g5", center=(.8, 0, 3.0), width=1.3)


if XEM in ("", "nuong", "nhanh", "xep"):
    reset(); ft, fd = dung(); n = lambda *a: NUT.append(ban_sao_nut(*a)); q = V3(*NUT_[0]); n(((1, 0, -.45), (0, 1, .15), (.45, -.1, 1)), .74, q)
    o = rap(CO); vt = vai(ft); v = join(vt, "lung_vai"); tc = toc_che(CHE); RA = [x for x in (o, v, tc) if x]
    for h, _ in HI: h.hide_render = True
    print("TAM GIAC", [(x.name, tris(x)) for x in RA]); co_ = [p for p in ("dau", "nguc", "tay", "chan", "dao", "choang") if load_part(p)]; ghost(("lung", *co_, *(("hong",) if "choang" in co_ else ()))); m = "_lung_nuong_"
    shoot(m + "the", "the"); shoot(m + "rear", "rear"); shoot(m + "side", "side"); shoot(m + "front", "front"); shoot(m + "g1", center=(-.80, 0, 3.0), width=1.15); shoot(m + "g2", center=(.65, 0, 1.75), width=1.0); shoot(m + "g3", center=(.5, 0, 3.2), width=1.3, dir=(0, 1, .1)); shoot(m + "g4", center=(-.10, 0, 2.2), width=1.5, dir=(0, 1, .15)); shoot(m + "g5", center=(.8, 0, 3.0), width=1.3); shoot(m + "g6", center=(0, .6, 2.7), width=1.9, dir=(1, 0, .1)); shoot(m + "g7", center=(.55, 0, 1.75), width=1.0, dir=(-.15, -1, 0)); shoot(m + "g8", center=(-.80, 0, 3.22), width=.62); shoot(m + "g9", center=(.15, .5, 1.95), width=.85, dir=(.25, 1, .15)); shoot(m + "g10", center=(.9, .2, 1.6), width=.7, dir=(1, .2, .1)); shoot(m + "g11", center=(-.80, .4, 3.0), width=1.0, dir=(-1, -.1, 0)); shoot(m + "g12", center=(.35, .3, 2.4), width=.8, dir=(.3, 1, .5))
    if XEM in ("", "xep"): finish("lung", RA, 16000)


if XEM == "dau":
    reset()
    for i, (t, f) in enumerate((("LgTren", dau_tren), ("LgDuoi", dau_duoi))):
        if len(THU) > 1 and THU[1] != str(i): continue
        hi, lo = dau_cung(t, f, dong_cung()); print(t, tris(hi), tris(lo), verts(hi).min(0).round(3), verts(hi).max(0).round(3)); hi.matrix_world = lo.matrix_world = Matrix(((0, 1, 0, 0), (-1, 0, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)))
        c = [(-.13, 0, .22), (.13, 0, -.11)][i]; w = [.62, .46][i]
        for a, d in (("a", (0, -1, 0)), ("b", (-.8, -.6, .1)), ("c", (-1, 0, 0) if i == 0 else (1, 0, 0))): shoot("_lung_%s_%s" % (t, a), center=c, width=w, dir=d, only=[hi], px=800)
