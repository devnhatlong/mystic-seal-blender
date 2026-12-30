from kim_loai import *
from kim_loai import _ve_la, _ct, _nho, _mat_thu, _vom_goi
import kim_loai as KL
from long_vai import vanh_long, guong_x, dat_phap, mat_long, _the, _Gom, LONG_RAM, LONG_NHON
"""Hong va hai chan Khai Hoang: quan dem da toi co nep, vong dai da nau do co khoa giua dui, tam che dui hinh khien cham vang om ra sau hong (ben trong lot dem da chan bong), giap goi mat su tu nam canh co canh ben (hai goi khac nhau: goi phai mon nua ngoai, me vien), vanh long duoi goi, long hong nam hang chum ngan ben hang, giap ong gothic, giay sat mui tron.
Dung chan TRAI (+X) theo dung khop LEG['l'], nuong mot lan (cac manh tach xa nhau cho tia khoi trung nhau), roi soi guong va xoay tung xuong sang dang chan PHAI. Hai chan dung chung UV, tru giap goi: moi ben mot manh rieng.
Chay:  python chay.py bo_phan/chan.py [--nhanh: luoi tho, chup ban cao, khong nuong] [--nuong=512] [--chi=dui,ong,giay...] [--chup=the,front,...] [--canh: kem cac bo phan khac] [--thu: ghi ra tex/chan_*_thu, parts/chan_thu.blend]"""
reset()
arg = lambda k, d=None: next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--%s=" % k)), d)
THU_, NHANH, CO, CHI, CHUP = "_thu" if "--thu" in sys.argv else "", "--nhanh" in sys.argv, int(arg("nuong", 2048)), arg("chi"), [c for c in arg("chup", "").split(",") if c]
ST = float(arg("st", .0032 if NHANH else .0020))          # buoc luoi ban cao (m)
lam = lambda k: not CHI or k in CHI.split(",")
R_, nm = np.radians, lambda v: np.asarray(v, float) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
gs = lambda x, w: np.exp(-(np.asarray(x) / w) ** 2)
VANG.update(sang="#B0A081", vua="#7F7056", toi="#45392B", canh="#D8CBAC", ri="#38291D")          # tram va it bao hoa hon mac dinh: goi, tam dui trong anh chinh do sang giua ~.30-.35, dinh ~.60
L_ = {k: [A3(*p) for p in LEG[k]] for k in LEG}; HONG, GOI, CO_, NGON, MUI = L_["l"]


def cg(x, *p):
    """Noi suy cong qua cac diem (x, y), giu nguyen ngoai bien."""
    X, Y = np.array(p, float).T; m = np.gradient(Y, X); x = np.clip(x, X[0], X[-1]); i = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2); h = X[i + 1] - X[i]; t = (x - X[i]) / h
    return (2 * t ** 3 - 3 * t * t + 1) * Y[i] + (t ** 3 - 2 * t * t + t) * h * m[i] + (3 * t * t - 2 * t ** 3) * Y[i + 1] + (t ** 3 - t * t) * h * m[i + 1]


# ================================================================== 1. dung tam tu mat tham so
def dan(name, X, uv, N, mat=None, wrap=False, r0=None, uv2=None, nhom=None, att=None):
    """Luoi (m, n, 3) -> vat; uv (m, n, 2) met; N: phap tuyen mong muon; tu hang r0 dung uv2 (mat lung); nhom (m-1, n-1): tach dao UV."""
    m, n = X.shape[:2]; i, j = np.meshgrid(np.arange(m - 1), np.arange(n if wrap else n - 1), indexing="ij"); q = (j + 1) % n; F = np.stack([i * n + j, i * n + q, (i + 1) * n + q, (i + 1) * n + j], -1).reshape(-1, 4); V = X.reshape(-1, 3)
    fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); lat = (fn * N.reshape(-1, 3)[F[:, 0]])[: len(F) // 2].sum() < 0; Fv = F[:, ::-1] if lat else F; U = uv.reshape(-1, 2)[Fv]
    if r0 is not None: k = i.ravel() >= r0; U[k] = uv2.reshape(-1, 2)[Fv[k]]
    if nhom is not None: U = U + np.asarray(nhom, float).reshape(-1)[:, None, None] * (7.3, 0)
    o = luoi(name, V, Fv, mat); o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(U, F4).ravel())
    for k, v in (att or {}).items(): paint(o, k, v.reshape(-1))
    return o


def gon(o):
    """Gop dinh trung nhau (tam da giac, chop) cua ban thap."""
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=2e-5); bmesh.ops.dissolve_degenerate(b, edges=b.edges, dist=1e-6); b.to_mesh(o.data); b.free(); return o


def phapS(S, a, b, tam, e=1e-3):
    u = S(a + e, b) - S(a - e, b); v = S(a, b + e) - S(a, b - e); n = nm(np.cross(u, v)); return n * (1 if (n * (S(a, b) - tam)).sum() > 0 else -1)


def mem_h(H, a, b, r):
    """H trung binh quanh diem: cho ban thap."""
    s = 0; k = 0
    for x in (-1, -.5, 0, .5, 1):
        for y in (-1, -.5, 0, .5, 1): s = s + H(a + x * r[0], b + y * r[1])[0]; k += 1
    return s / k


class Tam:
    """Cap ban cao / ban thap cua mot tam giap. S(a, b) -> diem; H(a, b) -> (h met, vang 0..1, toi 0..1[, he so sang canh mon]). tam: diem ben trong de biet phia ngoai."""
    def __init__(s, ten, S, H, tam, mat, day=.008): s.ten, s.S, s.H, s.tam, s.mat, s.day = ten, S, H, A3(*tam), mat, day

    def _dung(s, a, b, roi, wrap, uv, thap, r0=None, uv2=None, nhom=None, r=(.005, .005)):
        N = phapS(s.S, a, b, s.tam); B = s.S(a, b)
        if thap: h = mem_h(s.H, a, b, r); X = B + N * (np.where(roi > 0, 0, h) - roi)[..., None]; return gon(dan(s.ten, X, uv, N, None, wrap, r0, uv2, nhom))
        h, g, t, *c = s.H(a, b); g, t = np.broadcast_to(g, h.shape), np.broadcast_to(t, h.shape); c = np.broadcast_to(c[0], h.shape).ravel() if c else 1.; X = B + N * (np.where(roi > 0, 0, h) - roi)[..., None]; o = dan(s.ten + "_high", X, uv, N, s.mat, wrap, att={"vang": g}); mon(o, canh=c, them=(t * (roi == 0)).ravel()); return o

    def vien(s, D, C, nt, k, lung=.05):
        """Mien da giac: D danh sach doan cong (k_i, 2) noi tiep kin vong; C tam; nt so doan luoi thap cua tung doan cong; k cac vong thap 0..1."""
        C = A3(*C); D = [spline(d, 200) if len(d) > 2 else np.linspace(d[0], d[1], 200) for d in D]; P = np.vstack(D)
        def vong(n): return np.vstack([np.stack([np.interp(np.linspace(0, 1, m, False), l / l[-1], d[:, i]) for i in (0, 1)], 1) for d, m in zip(D, n) for l in [np.r_[0, np.cumsum(np.linalg.norm(np.diff(d, axis=0), axis=1))]]])
        def ve(n, k, e, thap):
            Q = vong(n); d = Q - C; r = np.linalg.norm(d, axis=1)[:, None]; hang = [C + d * x for x in k] + [Q - d / r * np.minimum(np.maximum(x - s.day, 0), r * .98) for x in e]; roi = np.r_[np.zeros(len(k)), np.minimum(e, s.day)]; A = np.stack(hang); u = np.stack([C + d * x for x in k] + [Q + d / r * min(x, s.day + .02) for x in e])
            return s._dung(A[..., 0], A[..., 1], np.repeat(roi[:, None], len(Q), 1), True, u, thap, len(k) + 1, A * .4 + 50)
        e0 = [s.day, s.day + .02] + ([9.] if lung else []); hi = ve([max(int(np.linalg.norm(np.diff(d, axis=0), axis=1).sum() / ST), 4) for d in D], np.linspace(0, 1, int(np.linalg.norm(P - C, axis=1).max() / ST)), np.r_[s.day * .35, s.day * .7, s.day, s.day + np.r_[.004, .012, .025, .05, .09, .15, .25, .6]], False)
        return hi, ve(nt, k, e0, True)

    def o(s, a, b, ms, na, nb, mep="lrbt", gap=.025, uv=None, nhom=None, r=None):
        """Mien chu nhat a (cot), b (hang): cac moc cua ban thap. ms = (met / don vi a, met / don vi b). mep: canh nao gap day vao trong. na, nb: so doan ban cao."""
        def truc(v, m, l, h, e): x = np.concatenate([[v[0] + max(q - s.day, 0) / m for q in e[::-1]] if l else [], v, [v[-1] - max(q - s.day, 0) / m for q in e] if h else []]); d = np.concatenate([np.minimum(e[::-1], s.day) if l else [], np.zeros(len(v)), np.minimum(e, s.day) if h else []]); u = np.concatenate([v[0] * m - np.array(e[::-1]) if l else [], np.array(v) * m, v[-1] * m + np.array(e) if h else []]); return np.array(x, float), d, u
        def ve(a, b, e, thap):
            A, da, ua = truc(a, ms[0], "l" in mep, "r" in mep, e); B, db, ub = truc(b, ms[1], "b" in mep, "t" in mep, e); A, B = np.meshgrid(A, B); d = np.maximum(*np.meshgrid(da, db)); u = np.stack(np.meshgrid(ua, ub), -1); g = None
            if thap and nhom is not None: g = np.array([[nhom(.5 * (A[i, j] + A[i, j + 1])) for j in range(A.shape[1] - 1)] for i in range(A.shape[0] - 1)])
            return s._dung(A, B, d, False, u, thap, nhom=g, r=r or (.005 / ms[0], .005 / ms[1]))
        e = [s.day * .4, s.day, *(s.day + np.linspace(.004, gap, 6))]
        return ve(np.linspace(a[0], a[-1], na), np.linspace(b[0], b[-1], nb), e, False), ve(list(a), list(b), [s.day, s.day + gap], True)


def ong_kin(ten, P, N, r, k, mat=None, uvn=1):
    """Ong khep vong qua cac diem P (m, 3), phap tuyen N, tiet dien r = (ngang, day), k canh."""
    P, N = np.asarray(P, float), np.asarray(N, float); T = nm(np.roll(P, -1, 0) - np.roll(P, 1, 0)); B = nm(np.cross(T, N)); a = (np.arange(k) + .5) / k * 2 * np.pi; X = P[:, None] + B[:, None] * (np.cos(a) * r[0])[None, :, None] + N[:, None] * (np.sin(a) * r[1])[None, :, None]; X = np.concatenate([X, X[:1]]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X[:, 0], axis=0), axis=1))]
    X = np.concatenate([X, X[:, :1]], 1); w = np.linspace(0, 2 * np.pi * max(r) * .8, k + 1); uv = np.stack(np.meshgrid(w, L), -1); return dan(ten, X, uv, X - np.concatenate([P, P[:1]])[:, None], mat)


# ================================================================== 2. trong so va dang chan phai
def nang_do(o, W):
    """W: {xuong: so hoac mang (n,)}"""
    n = len(o.data.vertices); w = np.stack([np.broadcast_to(np.asarray(v, float), n) for v in W.values()], 1).clip(0, 1); w[w < .02] = 0; return set_weights(o, list(W), w / w.sum(1, keepdims=True))


def _ma_tran():
    """Xuong trai soi guong -> xuong phai: xoay it nhat; dui va ong co gian theo do dai; ban chan chi xoay ngang (nam phang tren dat)."""
    M = {"pelvis": (np.eye(3), np.zeros(3), np.zeros(3))}; g = np.array([-1, 1, 1.])
    for n in ("thigh", "calf", "foot", "ball", "tasset"):
        a, b = (q * g for q in BONE[n + "_l"]); c, d = BONE[n + "_r"]; u, v = b - a, d - c
        if n in ("foot", "ball"): u, v = A3(*(MUI - CO_)[:2] * g[:2], 0), A3(*(L_["r"][4] - L_["r"][2])[:2], 0); k = 1.
        else: k = np.linalg.norm(v) / np.linalg.norm(u) if n in ("thigh", "calf") else 1.
        R = np.array(Vector(u).rotation_difference(Vector(v)).to_matrix()); t = nm(u); R = R @ (np.eye(3) + (k - 1) * np.outer(t, t)); M[n + "_r"] = (R, a, c)
    R, a, c = M["tasset_r"]; Q = np.array(Matrix.Rotation(np.linalg.norm(TAM_P[0]), 3, Vector(TAM_P[0]).normalized())); G = np.diag(g); p0 = A3(*TAM_P[1]); M["tasset_r"] = (R @ G @ Q @ G, p0 * g, R @ ((p0 + A3(*TAM_P[2])) * g - a) + c)          # chan phai buoc lui: xoay them quanh mep tren de tam van om deu quanh dui
    R, a, c = M["foot_r"]; a, c = a * (1, 1, 0), c * (1, 1, 0); M["foot_r"] = (R, a, c); M["ball_r"] = (R, a, c); return M


def sang_phai(o, long_=False):
    """Ban soi guong cua o, uon theo dang chan phai."""
    q = guong_x(o, o.name[:-2] + "_r") if long_ else mirror_x(o, o.name[:-2] + "_r")
    if not long_:
        for g in q.vertex_groups: g.name = "~" + g.name
        for g in q.vertex_groups: g.name = g.name[1:-2] + "_r" if g.name.endswith("_l") else g.name[1:]
    M = _ma_tran(); P = verts(q); X = np.zeros_like(P); n = len(P); A = np.zeros((n, 3, 3)); ten = {g.index: g.name for g in q.vertex_groups}
    for v in q.data.vertices:
        for e in v.groups: R, a, c = M[ten[e.group]]; X[v.index] += e.weight * (R @ (P[v.index] - a) + c); A[v.index] += e.weight * R
    if long_: k = len(q.data.loops); Nc = np.empty(k * 3, F4); q.data.corner_normals.foreach_get("vector", Nc); vi = np.empty(k, int); q.data.loops.foreach_get("vertex_index", vi)
    q.data.vertices.foreach_set("co", X.astype(F4).ravel()); q.data.update()
    if long_: dat_phap(q, goc=np.einsum("nij,nj->ni", A[vi], Nc.reshape(-1, 3)))
    return q


def nep_giay_phai(o):
    """Chan phai: ban chan xoay khac ong chan nen la giay tren cung dam qua vanh truoc ngoai cua giap ong. Lun la giay do vao toi da 16.5 mm (tat dan trong 6 cm, song giua va de giay dung yen) va loe doan vanh ay ra toi da 6.5 mm, de vanh nam truoc giay nhu chan trai. Chi doi dinh luoi thap sau khi nuong."""
    P = verts(o); ten = {g.index: g.name for g in o.vertex_groups}; ban = np.array([any(ten[e.group] in ("foot_r", "ball_r") for e in v.groups) for v in o.data.vertices])
    n = nm(A3(-.80, -.03, .59)); t = A3(-.063, .087, -.055); t = nm(t - n * (t @ n)); b = np.cross(n, t); b = b * -np.sign(b[1]); q = P - A3(-.891, .035, .247); x = q @ b          # n: ra ngoai mat giay, t: doc vanh, b: ve phia mui giay
    lun = .0165 * gs(q @ t, .058) * np.where(x > 0, gs(x, .060), gs(x, .10)) * ss(.06, .14, P[:, 2]) * ss(-.10, -.05, q @ n)
    k, c = L_["r"][1:3]; f = nm((k - c) * (1, 1, 0)); r = (P - k - (c - k) * ((k[2] - P[:, 2:]) / (k[2] - c[2]))) * (1, 1, 0); r = nm(r); a = np.arctan2(r @ A3(f[1], -f[0], 0), r @ f); loe = .0065 * gs(a - R_(47), R_(17)) * (1 - ss(.235, .310, P[:, 2]))
    P = np.where(ban[:, None], P - n * lun[:, None], P + r * loe[:, None]); o.data.vertices.foreach_set("co", P.astype(F4).ravel()); o.data.update()


# ================================================================== 3. tam che dui
def _ve_tam(v):
    """Hoa van day cua tam che dui. O giua x -.5..+.45: day cuon chu S khong doi xung, cuc noi giua, la dai xuoi ve mui; canh om sau x +.45..+1.0: ba cuon noi nhau. y -.88..+.56."""
    k = Khoi((-.5, -.88, -.03), (1.05, .58, .10), v, False); X = k.xoan
    k.loc([(.03, -.80, .006), (.035, -.62, .016), (-.03, -.46, .020), (-.10, -.33, .020), (-.17, -.18, .018)], [.012, .022, .027, .029, .024], .034, ranh=3, sau=.42)
    X((-.02, -.05), .185, .045, 210, -1.45, .032, ranh=3, duoi=((-.13, -.30),), nang=(.016, .034), la=(40, 105, 170, 250, 330), h=.034); X((.17, .29), .135, .032, 250, 1.35, .026, ranh=3, duoi=((.10, .02), (.125, .12)), nang=(.014, .028), la=(70, 150, 235, 320), h=.028); X((-.18, .30), .115, .028, -40, -1.35, .024, ranh=3, duoi=((.04, .13), (-.05, .19)), nang=(.014, .026), la=(80, 165, 250, 330), h=.026)
    X((.245, -.15), .100, .025, 150, -1.3, .025, duoi=((.06, -.40), (.14, -.27)), nang=(.012, .024), la=(60, 150, 240, 320), h=.024); X((-.27, -.13), .080, .022, 60, 1.25, .022, duoi=((-.17, -.30), (-.22, -.24)), nang=(.012, .022), la=(120, 220), h=.022); X((.115, -.47), .070, .020, 200, -1.2, .020, duoi=((.02, -.62), (.03, -.54)), nang=(.012, .020), la=(120, 220), h=.020)
    X((.080, -.305), .072, .020, 215, -1.25, .019, duoi=((-.01, -.50), (.015, -.40)), nang=(.012, .022), la=(70, 160, 250), h=.022); X((-.035, .44), .060, .018, 230, 1.2, .018, duoi=((-.06, .26), (-.09, .36)), nang=(.012, .018), la=(140, 230), h=.018)
    for p, g, d, w, c, n in (((.30, .08), 78, .24, .044, .5, 2), ((.33, -.30), -72, .22, .036, -.4, 2), ((-.31, .06), 100, .22, .040, -.5, 2), ((-.23, -.38), -62, .26, .038, .4, 2), ((.21, -.36), -80, .28, .038, -.3, 2), ((-.10, -.50), -75, .24, .032, .3, 2), ((.02, .26), 95, .16, .030, .3, 1), ((.34, .40), 95, .16, .034, .6, 1), ((-.34, .42), 85, .14, .030, -.6, 1), ((-.37, -.02), -95, .18, .030, .3, 1), ((.40, .02), -85, .22, .032, .2, 1)): _ve_la(k, p, g, d, w, c, h=.024, n=n)
    for p, g, d, w, c, n in (((.10, .13), 60, .20, .036, .5, 2), ((-.12, .13), 150, .18, .034, .5, 1), ((.12, -.17), -30, .16, .032, -.5, 1), ((-.14, -.22), 170, .16, .032, -.4, 1), ((.05, -.36), 20, .15, .028, .5, 1), ((-.13, -.42), 200, .12, .026, -.5, 1), ((.06, -.52), 10, .11, .024, .5, 1), ((-.02, -.64), 215, .10, .022, -.4, 1), ((.05, .42), 60, .14, .030, -.5, 1), ((-.13, .40), 120, .14, .028, .5, 1), ((.30, .18), 30, .12, .030, .4, 1), ((-.30, .20), 160, .12, .030, -.4, 1), ((.28, -.02), 40, .13, .028, .4, 1)): _ve_la(k, p, g, d, w, c, h=.020, n=n)
    # canh om sau hong
    X((.72, .30), .135, .034, 250, -1.40, .028, ranh=3, duoi=((.56, .02), (.60, .16)), nang=(.014, .028), la=(60, 140, 220, 310), h=.030); X((.70, -.03), .120, .030, 60, 1.35, .026, ranh=3, duoi=((.60, .22), (.66, .13)), nang=(.014, .026), la=(70, 150, 240, 320), h=.028); X((.60, -.34), .095, .025, 80, -1.3, .023, ranh=2, duoi=((.72, -.14), (.68, -.22)), nang=(.012, .024), la=(80, 170, 260), h=.024); X((.42, -.56), .060, .018, 70, 1.2, .018, duoi=((.56, -.44), (.50, -.48)), nang=(.012, .018), la=(120, 230), h=.018)
    for p, g, d, w, c, n in (((.58, .34), 100, .22, .040, .4, 2), ((.88, .20), 80, .22, .040, -.4, 2), ((.86, -.08), -75, .24, .040, .5, 2), ((.52, -.10), -100, .24, .036, -.3, 2), ((.74, -.34), -60, .20, .036, .4, 2), ((.50, -.42), 215, .18, .032, .4, 1), ((.84, .06), 30, .14, .032, .5, 1), ((.80, -.22), -20, .15, .032, .4, 1), ((.56, .12), 100, .16, .032, -.4, 1), ((.90, .40), 60, .14, .030, .4, 1)): _ve_la(k, p, g, d, w, c, h=.022, n=n)
    for x, y in ((.05, .20), (-.08, .22), (.20, .06), (-.24, .02), (.13, -.27), (-.02, -.28), (.02, .36), (.27, .42), (-.27, .44), (.21, -.24), (-.20, -.27), (.10, -.60), (.33, -.16), (-.06, -.56), (.62, .10), (.84, .12), (.54, -.24), (.80, -.12), (.66, .46), (.48, .28)): k.cau((x, y, .008), (.015, .015, .018), k=.003)
    k.cau((-.02, -.05, .020), (.070, .070, .062), k=.006); k.cau((-.02, -.05, .062), (.040, .040, .036), k=.004)
    for a in range(8): b = a * math.pi / 4; k.cau((-.02 + .083 * math.cos(b), -.05 + .083 * math.sin(b), .034), (.013, .013, .013), k=.002)
    return k


HOA["tam"] = (_ve_tam, .0032, 1.)
# Tam nam tren mot mat tru om quanh DUI (truc TS_C + TS_A s, ban kinh theo s), do bang bao cua quan qua ca dong tac dung tho: khong cham quan, mep tren nam ngoai dai lung da. u = cung quanh dui (ban kinh TS_R), s = doc dui.
TS_C = A3(.215, .075, 1.300); TS_A = nm(A3(.385, -.325, -.306)); TS_N = nm((lambda n: n - TS_A * (n @ TS_A))(A3(.10, -.62, .78))); TS_B = np.cross(TS_N, TS_A); TS_R = .27; TS_G = A3(.085, .175)
_t = lambda *p: [A3(u - TS_G[0], TS_G[1] - s) for u, s in p]          # (u, s) tren mat tru -> toa do tam (x, y): goc giua mep tren, y am = xuoi ve mui
TS_D = [_t((-.112, .335), (-.116, .295), (-.100, .260), (-.058, .232), (.010, .208), (.085, .190), (.17, .180), (.28, .176), (.385, .198), (.440, .245)), _t((.440, .245), (.460, .312), (.454, .392), (.340, .534), (.215, .646), (.095, .738)), _t((.095, .738), (.006, .670), (-.058, .578), (-.095, .470), (-.110, .388), (-.112, .335))]          # mep tren tu goc trong ra sau hong | mep sau ve mui | mep duoi ve goc trong
TS_S = _t((.258, .177), (.276, .245), (.272, .350), (.228, .500), (.095, .738))          # song ngan o chinh voi canh om sau
TS_V = np.vstack([spline(q, 40)[:-1] for q in TS_D]); TS_L = spline(TS_S, 60)          # vien ngoai, song
TS_M = (lambda T: np.vstack([T[T[:, 0] < TS_S[0][0] - .004], TS_L[:-1], spline(TS_D[2], 40)[:-1]]))(spline(TS_D[0], 60)); TS_K = [float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()) for q in (np.vstack([spline(TS_D[0], 60)[spline(TS_D[0], 60)[:, 0] < TS_S[0][0] - .004], TS_L[:1]]), TS_L, spline(TS_D[2], 40))]          # vien o chinh va do dai ba doan cua no
TAM_P = ((.068, -.004, .006), (.42, -.17, 1.46), (.008, .008, -.019))          # chinh them cho tam ben phai: vec xoay (rad), tam xoay, dich (trong he chan trai)


def bk_tam(u, s): return cg(s, (.05, .350), (.12, .338), (.20, .318), (.28, .296), (.36, .280), (.45, .265), (.55, .253), (.65, .246), (.78, .241)) + .046 * ss(.16, -.08, u) * ss(.38, .17, s) + .024 * np.exp(-((u - .20) / .12) ** 2 - ((s - .38) / .17) ** 2) - .033 * ss(.24, .45, u) * ss(.60, .30, s)
bk_quan = lambda s: cg(s, (.05, .243), (.15, .240), (.25, .247), (.30, .238), (.40, .226), (.50, .210), (.60, .207), (.75, .205))          # bao ngoai cua quan
S_tru = lambda u, s, r: TS_C + TS_A * s[..., None] + (TS_N * np.cos(u / TS_R)[..., None] + TS_B * np.sin(u / TS_R)[..., None]) * r[..., None]


def S_tam(x, y, dy=0.):
    """x ngang (duong = phia ngoai sau), y am = xuoi xuong mui."""
    u, s = np.asarray(x, float) + TS_G[0], TS_G[1] - np.asarray(y, float); return S_tru(u, s, bk_tam(u, s) + dy)


def S_dem(x, y):
    """Mat trong cua dem lot: lap khe toi cach quan 1 cm, day 1.4 .. 4.6 cm."""
    u, s = np.asarray(x, float) + TS_G[0], TS_G[1] - np.asarray(y, float); r = bk_tam(u, s); return S_tru(u, s, np.maximum(np.minimum(r - .014, bk_quan(s) + .010), r - .046))


def H_tam(u, v):
    sh = np.shape(u); P = np.stack([np.ravel(u), np.ravel(v)], 1); d, s = bien(P, TS_M); do, so = bien(P, TS_V); do = do.clip(0); trong = d > 0; canh = (~trong) & (do > 0); l1, l2, l3 = TS_K; u_, v_ = P.T; P3 = np.stack([u_, v_, 0 * u_], 1)
    rong = np.where(s < l1, 1 - ss(.03, .17, s), np.where(s < l1 + l2, 0, ss(.03, .16, s - l1 - l2))); w = .026 + .036 * rong; b = (d - .014) / (w - .014 - .010)          # vien o vuong rong doc mep duoi va goc trong, hep dan len mep tren va ra mui
    rim = np.where(trong, vanh(d, .014, "tron"), 0) * (do < .05) + np.sqrt(np.maximum(1 - (d / .0085) ** 2, 0)) * (do >= .012) * (s > l1 - .01) * (s < l1 + l2 + .01); rim = np.maximum(rim, vanh(do, .014, "tron")).clip(0, 1); o = khac(s / .042, b.clip(0, 1), "o") * (b > 0) * (b < 1) * ss(.032, .042, w) * trong; e = vanh(d - w + .010, .010, "tron") * trong; h_ = vanh(d - w - .0015, .0085, "hat", s, .0095) * trong
    vc = vanh(do - .018, .006, "tron") * canh * (d < -.016) + vanh(-d - .014, .006, "tron") * canh * (do > .022)          # chi noi quanh canh om sau
    mo = np.where(trong, ss(w + .007, w + .015, d), ss(.026, .034, do) * ss(.022, .030, -d)); hv = khac((u_ - .004) / .40, (v_ + .235) / .40, "tam") * mo; nho = khac(u_ / .105 + .3, (v_ / .105) % .5, "day") * mo * (1 - ss(.02, .10, hv)); cham = cells(P3, 150, 3)[0]; cham = (1 - ss(.15, .5, cham)) * (hv < .05) * (nho < .1) * mo
    h = .0075 * rim + .0062 * o + .0065 * e + .0038 * h_ + .0035 * vc + .0120 * hv + .0034 * nho - .0012 * cham + .008 * ss(w, w + .10, d) + .004 * canh * ss(.02, .07, np.minimum(do, -d)) - .0022 * ss(0, .003, d - w) * trong; h = h + .0010 * bua(P3, 30, 2) * (1 - hv); L = vet_chem(P3, np.tile((0, 0, 1.), (len(P3), 1)), 7, (.05, .15), .0030, 5); h = h + .0038 * L[0]
    g = np.maximum.reduce([rim > .05, ss(.05, .2, o), e > .05, h_ > .2, vc > .1, ss(.05, .20, hv), .40 + .42 * ss(.1, .5, nho)]); t = np.maximum(.50 * (1 - ss(.02, .16, hv)) * (1 - .7 * ss(.05, .4, nho)) * mo, .72 * (b > -.15) * (b < 1.1) * (1 - ss(.05, .3, o)) * (w > .036) * trong); return h.reshape(sh), g.astype(float).reshape(sh), t.reshape(sh)


def dem_tam(mat, n, k, f):
    """Dem da chan bong lot trong tam che dui: mat trong (tam -> mep) roi thanh ben cuon tron len sat mat sau tam. n: diem quanh, k: vong mat trong, f: hang thanh ben. mat=None: ban thap."""
    Q = np.vstack([TS_V, TS_V[:1]]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; Q = np.stack([np.interp(np.linspace(0, L[-1], n, False), L, Q[:, i]) for i in (0, 1)], 1); T = nm(np.roll(Q, -1, 0) - np.roll(Q, 1, 0)); nr = np.stack([T[:, 1], -T[:, 0]], 1); C = A3(.035, -.195); nr = nr * np.sign((nr * (Q - C)).sum()); Q = Q - nr * .007; hang, uv, N = [], [], []; to = mat is not None
    for x in k:
        q = C + (Q - C) * x; P = S_dem(q[:, 0], q[:, 1]); V = nm(S_tam(q[:, 0], q[:, 1]) - P); a = np.minimum(*(np.abs(((q @ A3(math.cos(b), math.sin(b))) / .046) % 1 - .5) for b in (.9, 2.35))); h = .0055 * ss(0, .22, a) - .0014 * (a < .035) * (np.abs((q.sum(1) / .007) % 1 - .5) > .22) if to else .0035 + 0 * a
        hang.append(P - V * (h * (1 - ss(.90, 1., x)))[:, None]); uv.append(q); N.append(-V)
    for i, x in enumerate(f): b = .0085 * math.sin(math.pi * min(.12 + x * .95, 1)); q = Q + nr * b; hang.append(S_dem(q[:, 0], q[:, 1]) * (1 - x) + S_tam(q[:, 0], q[:, 1], -.0085) * x); uv.append(Q + nr * (.003 + .040 * x)); N.append(np.zeros((n, 3)))
    o = dan("Dem_l" + ("_high" if to else ""), np.stack(hang), np.stack(uv), np.stack(N), mat, True)
    if to: deform(o, lambda P, N: P + N * (.0016 * fbm(P, 22, 4, seed=6))[:, None]); mon(o)
    return o if to else gon(o)


# ================================================================== 4. giap ong chan: goc a (0 = truoc, duong = phia ngoai), z cao do
GOC = 17.; MF = A3(math.sin(R_(GOC)), -math.cos(R_(GOC)), 0); MO = A3(math.cos(R_(GOC)), math.sin(R_(GOC)), 0)
truc_z = lambda z: GOI + (CO_ - GOI) * ((GOI[2] - np.asarray(z, float)) / (GOI[2] - CO_[2]))[..., None]


def R_ong(a, z):
    rx = cg(z, (.17, .166), (.23, .150), (.30, .137), (.38, .137), (.48, .150), (.58, .164), (.66, .170), (.74, .166)); rf = cg(z, (.17, .190), (.23, .166), (.30, .148), (.38, .146), (.48, .154), (.58, .162), (.66, .164), (.74, .158)); rb = cg(z, (.17, .168), (.23, .150), (.30, .142), (.38, .152), (.48, .174), (.58, .188), (.66, .184), (.74, .172))
    c, s = np.cos(a), np.sin(a); r = np.where(c > 0, rf, rb); return 1.055 / np.sqrt((c / r) ** 2 + (s / rx) ** 2)


def P_ong(a, z, dr=0.): a = np.asarray(a, float); r = R_ong(a, z) + dr; return truc_z(z) + (MF * (np.cos(a) * r)[..., None] + MO * (np.sin(a) * r)[..., None])


A1 = R_(104.); zb1 = lambda a: .188 + .108 * gs(a, R_(36)) - .012 * gs(np.abs(a) - R_(66), R_(20)); ZT = .735
SO_Z = lambda a: .400 + .150 * (np.abs(a) / R_(80)) ** .9          # duong gan cheo chu V tren mat ong
S_ong = lambda a, q: P_ong(a, zb1(a) + q * (ZT - zb1(a)), .014 * np.clip(1 - np.abs(a) / R_(30), 0, 1) ** 1.3 * (1 - .3 * q))


def _la_nhon(x, y, w, y0, y1, bung=.40):
    """Khoang cach (m, duong = trong) toi hinh la gothic: rong w, tu dinh y1 (rong) xuong mui y0."""
    D = np.array([(0, y0), (w * .34, y0 + (y1 - y0) * .22), (w * .5, y0 + (y1 - y0) * bung), (w * .46, y0 + (y1 - y0) * .72), (w * .26, y0 + (y1 - y0) * .92), (0, y1)]); D = spline(D, 50); D = np.vstack([D, D[-2:0:-1] * (-1, 1)]); d, s = bien(np.stack([np.ravel(x), np.ravel(y)], 1), D); return d.reshape(np.shape(x)), s.reshape(np.shape(x))


def H_ong(a, q):
    a = np.clip(a, -A1, A1); q = np.clip(q, 0, 1); z = zb1(a) + q * (ZT - zb1(a)); x = a * .150; ax = np.abs(x); db = (z - zb1(a)) / np.sqrt(1 + ((zb1(a + .01) - zb1(a - .01)) / .02 / .15) ** 2); ds = (A1 - np.abs(a)) * .152; P = np.stack([x, z, 0 * x], -1).reshape(-1, 3)
    r1 = vanh(db, .015, "tron"); r2 = vanh(db - .022, .006, "tron"); hs = vanh(ds, .012, "tron"); hs2 = vanh(ds - .020, .005, "tron") * (db > .03); song = np.sqrt(np.maximum(1 - (x / .0055) ** 2, 0)) * (db > .02); so = (z - SO_Z(a)) / 1.12; ch = np.sqrt(np.maximum(1 - (so / .0060) ** 2, 0)) * (ds > .02) * (ax > .003); tren = ss(-.002, .002, so)
    # o duoi: cua so vom nhon gothic, da cham noi tren nen lom; chan cua so nam tren vanh duoi
    wx, wz = (ax - .098) / .092 + .5, (z - .308) / .092; cs = (wx > 0) & (wx < 1); vg = vom_gothic(wx, wz, .062, 1.62) * cs; xg = np.abs(wx - .5); mm = ss(-.42, .22, fbm(np.stack([np.cos(a) * .15, np.sin(a) * .15, z], -1).reshape(-1, 3), 21, 3, seed=14)).reshape(np.shape(x)); v1m = vg * (.25 + .75 * mm); d1 = np.where(wz > .76, 1. - np.hypot(xg + .5, wz - .76), np.minimum(.5 - xg, wz)) * .092; trong = ss(0, .002, d1)
    # o tren: la vang cham noi, mui nhon xuong duong chu V
    d2, s2 = _la_nhon(ax - .094, z, .150, .490, .760, .62); v2 = vanh(d2, .008, "tron"); hat = vanh(d2 - .010, .0065, "hat", s2, .0075); tr_ = 1 - ss(.655, .680, z); v2, hat = v2 * tr_, hat * tr_; hv = khac((ax - .094) / .165, (z - .605) / .165, "dui") * ss(.018, .024, d2) * tr_; r3 = gs(np.abs(so + .0165), .0021) * (ds > .024) * (db > .034) * (1 - ss(-.004, .002, d1))          # ranh khac song song duoi duong chu V
    lk = lambda x0, x1, z0, z1, c: (lambda t: gs(ax - x0 - (x1 - x0) * t ** c, .0027) * ss(0, .10, t) * ss(1., .86, t))(((z - z0) / (z1 - z0)).clip(0, 1)) * (z > z0) * (z < z1); r4 = np.maximum.reduce([lk(.010, .064, .432, .640, 1.6), lk(.010, .036, .452, .660, 1.5), lk(.118, .038, .330, .392, .8) * (1 - trong), lk(.012, .040, .300, .388, .6)]) * (1 - ss(-.006, 0, d2))          # duong la khac chim
    # nu giua song, dinh, vet lom
    thoi = .017 - ax - .60 * np.abs(z - .362); nu = np.sqrt(thoi.clip(0) / .017) * (.55 + .45 * (thoi > .0055)); dt = dinh(np.stack([np.ravel(ds), np.ravel(z)], 1), [(.034, y) for y in (.30, .36, .42, .60, .66)], .0062).reshape(np.shape(x)); lom = sum(gs(np.hypot((a - R_(p)) * .15, z - q), r) for p, q, r in ((-33, .505, .030), (48, .535, .026), (-62, .365, .024), (24, .44, .020), (76, .42, .028)))
    n = np.clip(np.stack([np.cos(a), np.sin(a), 0 * a], -1).reshape(-1, 3), -1, 1); C3 = np.stack([np.cos(a) * .15, np.sin(a) * .15, z], -1).reshape(-1, 3); vc, vs = vet_chem(C3, n, 9, (.05, .14), .0024, 21); vc, vs = vc.reshape(np.shape(x)), vs.reshape(np.shape(x)); tr = 1 - np.maximum.reduce([v2, hv > .1, hat > .1, nu > 0, .7 * trong, d2 > 0])
    h = .0078 * r1 + .003 * r2 + .006 * hs + .0025 * hs2 + .0035 * song + .0042 * ch + .0030 * tren + .0031 * v1m * trong - .0024 * trong * ss(0, .006, d1) + .0042 * v2 + .0026 * hat + .0062 * hv + .0025 * ss(0, .01, d2) - .0024 * r3 - .0036 * r4 - .0045 * lom * tr + .0042 * dt + .0066 * nu + .0034 * vc * tr + .0014 * bua(C3, 28, 6).reshape(np.shape(x)) * (1 - np.maximum(hv, .6 * trong))
    g = np.maximum.reduce([r1 > .05, r2 > .2, hs > .05, .8 * (hs2 > .2), song > .1, ch > .1, .44 * trong * (v1m > .35), v2 > .05, hat > .2, ss(.05, .25, hv), dt > .2, nu > .05]); g = np.maximum(g, .30 * (d2 > 0)); t = np.maximum.reduce([.7 * (1 - tr_), .85 * (d2 > .018) * (1 - ss(.02, .2, hv)), .50 * trong * (1 - ss(.10, .5, v1m)) * (.45 + .55 * mm), .75 * r3, .95 * r4, .40 * gs(so + .009, .006) * (ds > .02)]); return h, g, t, 1 - .55 * trong


A2 = (R_(82), R_(278)); zb2 = lambda a: .186 + .022 * gs(np.abs(a - np.pi), R_(26)); S_bap = lambda a, q: P_ong(a, zb2(a) + q * (ZT - .01 - zb2(a)), -.0095)


def H_bap(a, q):
    a = np.clip(a, *A2); q = np.clip(q, 0, 1); z = zb2(a) + q * (ZT - .01 - zb2(a)); x = (a - np.pi) * .160; ds = np.minimum(a - A2[0], A2[1] - a) * .16; db = z - zb2(a); C3 = np.stack([np.cos(a) * .16, np.sin(a) * .16, z], -1).reshape(-1, 3); sh = np.shape(x)
    r1 = vanh(db, .014, "tron"); r2 = vanh(db - .021, .006, "tron"); m = ss(.29, .31, z - .5 * np.abs(x)) * (np.abs(x) < .125); kh = khia_vom(x, z, 7, (0., -.55), tren=lambda x: .655 - 1.1 * np.abs(x) ** 1.4, day=.262, xoe=.262, sac=1.8, nhon=.9); son = np.sqrt(np.maximum(1 - (x / .005) ** 2, 0)) * (db > .03) * 0; dai = vanh(db - .044, .010, "day", x, .012)
    n = np.stack([np.cos(a), np.sin(a), 0 * a], -1).reshape(-1, 3); vc, _ = vet_chem(C3, n, 8, (.05, .15), .0026, 12); h = .0070 * r1 + .0028 * r2 + .0035 * dai - .0065 * (1 - kh) + .0028 * vc.reshape(sh) + .0014 * bua(C3, 26, 9).reshape(sh); return h, np.maximum.reduce([r1 > .05, r2 > .2, dai > .2]).astype(float), .55 * (1 - kh)


# ================================================================== 5. giay sat: he ban chan x_f toi truoc, y_f ra ngoai, goc o duoi co chan
CF = nm(A3(*(MUI - CO_)[:2], 0)); CN = A3(-CF[1], CF[0], 0) * (1 if -CF[1] > 0 else -1); GOC_C = CO_ * (1, 1, 0); DE = .004
B_giay = np.array([(.556, .026, .556, .000), (.550, .058, .548, .032), (.532, .089, .525, .060), (.502, .118, .478, .086), (.458, .145, .408, .108), (.404, .172, .332, .122), (.345, .196, .252, .130), (.285, .221, .174, .131), (.228, .248, .102, .127), (.178, .278, .044, .122), (.138, .312, -.006, .116), (.104, .344, -.058, .112)])          # hang (s = 0, .1 .. 1.1): x song tren, cao, x mep duoi, nua be rong. Mui tron va cao; hang cuoi luon vao trong chup got
MEP_L = (.480, .600, .715, .830)          # mep cac la (s: 0 = mui, 1 = co chan)
the_c = lambda x, y, z: GOC_C + CF * np.asarray(x, float)[..., None] + CN * np.asarray(y, float)[..., None] + A3(0, 0, 1) * (np.asarray(z, float) + DE)[..., None]


def S_giay(f, s):
    """f goc 0 (mep ngoai) .. pi (mep trong), s 0 mui .. 1 co chan."""
    s = np.asarray(s, float); x = s.clip(0, 1.1) * 10; T = [cg(x, *zip(range(12), B_giay[:, i])) for i in range(4)]; c, e = np.cos(f), np.sin(f).clip(0, 1); k = .050 * gs(np.asarray(f) - np.pi / 2, .20) * ss(.04, .2, s); t = e ** .80 * (1 - .050) + k; y = T[3] * np.sign(c) * np.abs(c) ** .80
    return the_c(T[2] + (T[0] - T[2]) * t, y, T[1] * t)


def H_giay(f, s):
    """Mui tron co song giua, bon mep la sam mau; canh mon chi sang nhe tren song mui, mep la khong sang hon mat tam."""
    s = np.clip(s, 0, 1.1); f = np.clip(f, 0, np.pi); sh = np.shape(s); P = S_giay(f, s).reshape(-1, 3); h = np.zeros(sh); tt = np.zeros(sh); dai = .60; g_ = np.abs(f - np.pi / 2)
    for a, b in zip((-.05, *MEP_L), (*MEP_L, 1.2)): h = np.where((s >= a) & (s < b), .0064 * ((s - a) / (b - a)).clip(0, 1) ** 1.6, h)          # moi la day dan ve phia co chan roi tut xuong la sau: nhin tu truoc mep la la mot duong toi
    for m in MEP_L: d = (s - m) * dai; h = h - .0022 * gs(d - .0022, .0030); tt = np.maximum(tt, .97 * ss(-.0045, -.0010, d) * (1 - ss(.0075, .0125, d)))
    song = gs(g_ * .10, .0050) * ss(.02, .10, s); mep = vanh(np.minimum(f, np.pi - f) * .105, .009, "tron"); n = nm(P - the_c(np.full(sh, .15), 0 * s, 0 * s).reshape(-1, 3)); vc, _ = vet_chem(P, n, 6, (.05, .12), .0024, 24)
    h = h + .0030 * song + .0014 * mep + .0026 * vc.reshape(sh) * ss(.42, .50, s) + .0015 * bua(P, 30, 11).reshape(sh); return h, 0 * h, np.maximum(tt, .55 * ss(.030, .004, P[:, 2].reshape(sh))), .20 + (.75 - .35 * (s > MEP_L[0])) * song


A3G = R_(142.); zg = lambda a: .232 + .006 * np.cos(a) - .030 * ss(R_(70), R_(142), np.abs(a))


def S_got(a, q):
    """Chup got: a = 0 phia sau, q 0..1 tu dat len."""
    a = np.asarray(a, float); z = q * zg(a); w = 1 + .05 * (1 - ss(0, .05, z)) - .25 * ss(.06, .23, z) * (.45 + .55 * np.cos(a).clip(0, 1)); c, s = np.cos(a), np.sin(a); r = 1 / np.sqrt((c / np.where(c > 0, .134, .122)) ** 2 + (s / .1250) ** 2) * w + .006 * np.clip(1 - np.abs(a) / R_(16), 0, 1) ** 1.2; return the_c(-.026 - c * r, s * r, z)


def H_got(a, q):
    a = np.clip(a, -A3G, A3G); q = np.clip(q, 0, 1); z = q * zg(a); sh = np.shape(a); ds = (A3G - np.abs(a)) * .12; dt_ = zg(a) - z; P = S_got(a, q).reshape(-1, 3); e = np.maximum(vanh(ds, .011, "tron"), vanh(dt_, .011, "tron")); b = vanh(z, .010, "tron"); l = vanh(np.minimum(ds, dt_) - .019, .005, "tron") * (z > .02); d = dinh(np.stack([np.ravel(ds), np.ravel(z)], 1), [(.034, .05), (.034, .12)], .0065).reshape(sh); n = np.stack([-np.cos(a), np.sin(a), 0 * a], -1).reshape(-1, 3); vc, _ = vet_chem(P, n, 4, (.04, .1), .0026, 31)
    return .0040 * e + .0014 * b + .0018 * l + .0030 * d + .0026 * vc.reshape(sh) + .0014 * bua(P, 28, 13).reshape(sh), 0 * z, np.maximum(.55 * ss(.030, .004, z), .85 * ss(.015, .021, ds) * (1 - ss(.021, .027, ds)) * (z > .02)), .30 + 0 * z


# ================================================================== 6. canh ben goi
CA_D = [A3((-.100, .0), (-.088, .060), (-.045, .112), (.015, .142), (.068, .150)), A3((.068, .150), (.092, .112), (.084, .060), (.040, .010)), A3((.040, .010), (.074, -.036), (.096, -.092), (.070, -.142)), A3((.070, -.142), (.010, -.132), (-.050, -.098), (-.090, -.052), (-.100, 0))]
CA_C = GOI + MO * .015 - MF * .06 + A3(0, 0, -.035)


def S_canh(u, v):
    """u ve phia sau, v len; canh om quanh suon goi."""
    t = u / .20 + 1.57; v = np.asarray(v, float); r = .194 + .010 * np.cos(v / .16 * 1.4) + .02 * ss(.02, .1, u); return CA_C + MF * (np.cos(t) * r)[..., None] + MO * (np.sin(t) * r)[..., None] + A3(0, 0, 1) * v[..., None] - A3(0, 0, .0)


def H_canh(u, v):
    sh = np.shape(u); P = np.stack([np.ravel(u), np.ravel(v)], 1); d, s = bien(P, np.vstack([spline(q, 30)[:-1] for q in CA_D])); d = d.clip(0); x, y = P.T; rim = vanh(d, .010, "tron"); a = np.arctan2(y, x + .085); r = np.hypot(x + .085, y); kh = khia(a / R_(17) + .5, 1, 1.6); m = ss(.012, .020, d) * ss(.045, .06, r); nu = dinh(P, [(-.052, 0)], .021); hat = dinh(P, [(-.052 + .031 * math.cos(b), .031 * math.sin(b)) for b in np.arange(8) * math.pi / 4], .0050)
    P3 = np.stack([x, y, 0 * x], 1); h = .0055 * rim - .0055 * m * (1 - kh) + .0085 * nu.clip(-.2) + .004 * hat + .0012 * bua(P3, 30, 15); return h.reshape(sh), np.maximum.reduce([.9 * (rim > .05), nu > .1, hat > .2]).astype(float).reshape(sh), (.55 * m * (1 - kh)).reshape(sh)


def _nam_goi():
    """Nua phai bien dang giap goi: dinh vom, gai nho o vai, suon gan thang, goc duoi ro, hai canh thang gap nhau o mui (khien nam canh)."""
    return [(0, .56), (.13, .548), (.26, .50), (.375, .41), (.445, .28), (.475, .14), (.484, .070), (.566, .058), (.512, -.045), (.490, -.14), (.480, -.24), (.468, -.335), (.31, -.455), (.155, -.560), (0, -.655)]


KL._nam_goi = _nam_goi


def _khac_goi(v):
    """Nan giap goi: nhu kim_loai nhung vien nam canh va NEN kin hoa van thap (hai tang cuon, song uon) thay cho nen den trong."""
    k = Khoi((0, -.69, -.14), (.60, .60, .50), v); lo, hi = k.lo, k.lo + k.v * k.n; q = np.array(_nam_goi()); Q = np.vstack([spline(q[:7], 40), q[7:8], spline(q[8:12], 20), spline(q[11:], 20)[1:]]); V2 = np.vstack([Q, Q[-2:0:-1] * (-1, 1)]); zz = _vom_goi
    sl, P = k.vung(lo, hi); D = np.repeat(-bien(P[:, :, :1, :2].reshape(-1, 2), V2)[0].reshape(P.shape[0], P.shape[1], 1).astype(F4), P.shape[2], 2); h = P[..., 2] - zz(P[..., 0], P[..., 1]); q = np.maximum(D, -(h + .055)); g = np.maximum(.022 - np.abs(D + h + .055), 0) / .022; d = np.maximum(h, q + g * g * .0055); k.gop(sl, d, 0); del P, q, g
    T = np.sqrt((D + .026) ** 2 + (h - .002) ** 2) - .030; k.gop(sl, T, .010); T = np.sqrt((D + .096) ** 2 + (h - .000) ** 2) - .008; k.gop(sl, T, .004); del D, h, T, d            # vanh cuon ngoai va chi noi ben trong
    def B(x, y, n=0.): g = np.array([1.24 * x, .60 * (y - .02), 1.]); g /= np.linalg.norm(g); return np.array([x, y, zz(x, y)]) + g * n, g
    def lon(D, w, **kw): P, N = zip(*D); k.loc(P, w, nor=np.array(N), **{**dict(ranh=3, sau=.28, vuot=True, k=.006), **kw})
    c = np.array([0, .035])
    for i, f in enumerate(np.linspace(90, 8, 9)):          # nan quat bom toa tron nhu vo so
        a = math.radians(f); e = np.array([math.cos(a), math.sin(a)]); n = np.array([-e[1], e[0]]); R = .405 if f > 40 else .405 - (40 - f) * .0012; g = lambda r, s: B(*(c + e * r + n * s), .012 + .02 * (r < R))
        lon([g(.20, 0), g(.29, .004), g(R - .035, .0), g(R, -.0)], [.020, .030, .036, .024], vuot=None, ranh=1 if i % 2 else 2, sau=.16, h=[.020, .026, .026, .016]); k.cau(B(*(c + e * (R - .02)), .026)[0], (.022, .022, .016), k=.006)
    for i, f in enumerate(np.linspace(85, 13, 8)): a = math.radians(f); e = np.array([math.cos(a), math.sin(a)]); lon([B(*(c + e * .22), .008), B(*(c + e * .33), .016), B(*(c + e * .388), .006)], .010, ranh=0)
    def xo(x0, y0, r0, r1, a0, vong, w, duoi, nang=.018): a = np.radians(np.linspace(a0, a0 + 360 * vong, 20)); r = np.linspace(r0, r1, 20); lon([B(x, y, nang if i else -.010) for i, (x, y) in enumerate(duoi)] + [B(x0 + q * math.cos(b), y0 + q * math.sin(b), nang + .010 * i / 19) for i, (q, b) in enumerate(zip(r, a))], np.r_[np.linspace(w * .62, w, len(duoi) + 5), np.linspace(w, w * .55, 15)], vuot=None, ranh=2, sau=.3); k.cau(B(x0, y0, nang + .008)[0], (r1 * .8,) * 3, k=.004)
    xo(.345, -.140, .074, .020, 95, -1.30, .022, ((.19, -.06), (.25, -.055))); xo(.285, -.330, .070, .018, 120, -1.30, .021, ((.015, -.345), (.10, -.335), (.17, -.285), (.215, -.255)))          # cuon ro hai ben ham
    # tang thap: song uon tu mom ra hai goc, cuon nho lap khe
    for q, w in ((((.06, -.36), (.14, -.42), (.24, -.43), (.34, -.40), (.41, -.33), (.43, -.25)), .018), (((.05, -.42), (.12, -.49), (.20, -.485), (.29, -.455), (.36, -.40)), .016), (((.03, -.47), (.08, -.555), (.15, -.535), (.22, -.505)), .014), (((.20, .02), (.29, .055), (.36, .03), (.42, .055)), .014), (((.21, -.18), (.27, -.235), (.36, -.235), (.42, -.20)), .015), (((.40, -.03), (.425, -.09), (.42, -.15), (.43, -.20)), .013)): lon([B(x, y, .002 + .009 * math.sin(math.pi * i / (len(q) - 1))) for i, (x, y) in enumerate(q)], w, ranh=2)
    for x, y, r, t in ((.415, .100, .034, 200), (.395, -.055, .030, 60), (.215, -.215, .028, 150), (.405, -.290, .032, 100), (.170, -.450, .028, 200), (.100, -.535, .026, 100), (.255, -.480, .024, 30), (.300, -.045, .024, 120), (.345, .150, .026, 240)): xo(x, y, r, r * .34, t, 1.2, r * .34, ((x + r * 1.9 * math.cos(math.radians(t - 40)), y + r * 1.9 * math.sin(math.radians(t - 40))),), nang=.004)
    lon([B(.05, -.33, .010), B(.10, -.36, .024), B(.13, -.42, .024), B(.09, -.49, .018), B(.12, -.53, .006)], .030, ranh=3); lon([B(0, -.34, .012), B(0, -.41, .030), B(0, -.50, .024), B(0, -.59, .008)], .038, ranh=3); lon([B(.17, -.33, .008), B(.20, -.40, .018), B(.18, -.45, .016), B(.22, -.47, .006)], .022, ranh=2)
    k.khung((0, .030, .125), .98, .92); _mat_thu(k, "gam"); k.khung(); k.cau((0, -.27, .09), (.18, .13, .055), k=.01)          # day hong
    e = Q[1:] - Q[:-1]; l = np.r_[0, np.cumsum(np.linalg.norm(e, axis=1))]
    for t in np.arange(.02, l[-1], .036):          # hat tron chay trong vanh
        i = max(min(np.searchsorted(l, t) - 1, len(e) - 1), 0); u = e[i] / np.linalg.norm(e[i]); p = Q[i] + u * (t - l[i]) + np.array([u[1], -u[0]]) * .074
        if bien(p[None], V2)[0][0] > .066: k.cau(B(p[0], p[1], .006)[0], (.0130,) * 3, k=.002)
    k.cat((0, 0, -.12), (0, 0, -1)); a = k.mang(); return [*a, *a]


def bien_goi(P, phai):
    """Lam hai goi khac nhau va mat doi xung: dau su tu quay ra ngoai (+x), goi phai quay nhieu hon, mon mat nua ngoai, vet mop."""
    x, y, z = P.T.copy(); w = 1 - ss(.62, 1.05, np.hypot(x / .34, (y + .02) / .40)); t = R_(17 if phai else 9) * w; n = R_(5 if phai else -3) * w; z0 = .10; x, z = x * np.cos(t) + (z - z0) * np.sin(t), z0 + (z - z0) * np.cos(t) - x * np.sin(t); y, z = y - (z - z0) * np.sin(n), z + (y + .02) * np.sin(n); P = np.stack([x, y, z], 1); nen = _vom_goi(x, y); cao = z - nen
    if phai: k = ss(.02, .20, x + .25 * perlin(np.stack([x * 5, y * 5, 0 * x], 1), 4)) * ss(-.42, -.18, y) * ss(.30, .10, y) * .62; P[:, 2] -= k * np.maximum(cao - .020, 0) * (cao < .5)
    for a, b, r, s in ((.27, .27, .11, .030), (-.33, -.22, .08, .022), (.10, -.50, .09, .024)) if phai else ((-.26, .30, .09, .024), (.36, -.12, .08, .026)): P[:, 2] -= s * gs(np.hypot(x - a, y - b), r)
    return P


def me_vien(P, phai):
    """Vien goi phai sut me o canh ngoai."""
    if not phai: return P
    x, y, z = P.T; q = np.array(_nam_goi()); xe = np.interp(y, q[::-1, 1], q[::-1, 0]); n = np.maximum(perlin(np.stack([0 * y, y * 9, 0 * y], 1), 8) + .15, 0) * ss(-.34, -.22, y) * ss(.34, .20, y); k = ss(.10, .0, xe - x) * (x > 0); P = P.copy(); P[:, 0] -= .075 * n * k; P[:, 2] -= .03 * n * k; return P


def dem_goi(mat, n, hang):
    """Dem da nhoi sau giap goi: hai mui cuon tu mat sau giap toi sat ong quan, lap khoang trong sau vien."""
    q = np.array(_nam_goi()); q = np.delete(q, 7, 0); q = np.vstack([q, q[-2:0:-1] * (-1, 1)]); Q = np.vstack([q, q[:1]]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = np.linspace(0, L[-1], n, False); Q = np.stack([np.interp(t, L, Q[:, i]) for i in (0, 1)], 1); C = np.array([0, -.03]); to = mat is not None; X = []
    for i in range(5): Q = .25 * np.roll(Q, 1, 0) + .5 * Q + .25 * np.roll(Q, -1, 0) if n > 60 else Q
    for u in hang:          # u 0..1: tu sat giap ra sau
        mui = abs(math.sin(math.pi * (u * 2.0))) ** .6; r = .925 - .25 * max(u - .45, 0) ** 1.2 + .040 * mui - .05 * (u < .02); sau = .070 + .300 * u; v = np.abs((t / .085) % 1 - .5); g = (.020 * ss(.0, .20, v) - .020) * mui if to else 0 * t - .006; p = C + (Q - C) * r; e = nm(Q - C); p = p + e * g[:, None]; X.append(np.stack([p[:, 0], p[:, 1], _vom_goi(p[:, 0], p[:, 1]) - sau], 1))
    X = np.stack(X); X = np.concatenate([X, X[:, :1]], 1); N = X * (1, 1, 0); uv = np.stack(np.broadcast_arrays(np.r_[t, L[-1]][None], (np.array(hang) * .30)[:, None]), -1) * .365; return dan("DemGoi_l" + ("_high" if to else ""), X, uv, N, mat)


def goi_thap(hi, m=200, no=.022):
    """Ban thap giap goi: vong dong tam theo vien khien, do cao lay tu ban cao sau khi lap cac ke rang (phep dong), khong co ho mieng nen nuong sach."""
    Q = np.array(_nam_goi()); Q = np.vstack([Q, Q[-2:0:-1] * (-1, 1)]); T = cay(hi); X, Y = np.linspace(-.6, .6, m), np.linspace(-.69, .6, m); Z = np.full((m, m), np.nan)
    for i, x in enumerate(X):
        for j, y in enumerate(Y):
            h = T.ray_cast(Vector((x, y, 1.)), Vector((0, 0, -1)))
            if h[0]: Z[i, j] = h[0][2]
    nen = _vom_goi(X[:, None], Y[None]) - .02; Z = np.where(np.isnan(Z), nen, np.maximum(Z, nen)); Zr = Z.copy(); k = int(no / (X[1] - X[0]) + .5); O = [(a, b) for a in range(-k, k + 1) for b in range(-k, k + 1) if a * a + b * b <= k * k + 1]; dich = lambda A, a, b: np.pad(A, k, mode="edge")[k + a:k + a + m, k + b:k + b + m]
    D = np.max([dich(Z, a, b) for a, b in O], 0); D = np.min([dich(D, a, b) for a, b in O], 0)
    for _ in range(2): q = np.pad(D, 1, mode="edge"); D = (q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] + 2 * D) / 6

    def cao(p): x, y = (p[..., 0] - X[0]) / (X[1] - X[0]), (p[..., 1] - Y[0]) / (Y[1] - Y[0]); x, y = x.clip(0, m - 1.001), y.clip(0, m - 1.001); i, j = x.astype(int), y.astype(int); a, b = x - i, y - j; return (D[i, j] * (1 - a) + D[i + 1, j] * a) * (1 - b) + (D[i, j + 1] * (1 - a) + D[i + 1, j + 1] * a) * b
    k = D - Zr > .042; k = k | np.roll(k, 1, 0) | np.roll(k, -1, 0) | np.roll(k, 1, 1) | np.roll(k, -1, 1); g = np.arange(m * m).reshape(m, m); c = k[:-1, :-1] & k[1:, :-1] & k[1:, 1:] & k[:-1, 1:]; f = np.stack([g[:-1, :-1][c], g[1:, :-1][c], g[1:, 1:][c], g[:-1, 1:][c]], 1); ii, ff = np.unique(f, return_inverse=True)
    den = luoi("den", np.stack([np.repeat(X[:, None], m, 1), np.repeat(Y[None], m, 0), D - .042], -1).reshape(-1, 3)[ii], ff.reshape(-1, 4), Nut("DenMieng").xong(srgb("#0B0806"), .92))
    M = np.empty(len(hi.data.vertices) * 4, F4); at = hi.data.attributes["mon"].data; at.foreach_get("color", M); M = M.reshape(-1, 4); Ph = verts(hi); M[:, 1] = np.maximum(M[:, 1], ss(.025, .075, cao(Ph) - Ph[:, 2])); M[:, 0] *= 1 - ss(.025, .075, cao(Ph) - Ph[:, 2]); at.foreach_set("color", M.ravel()); hi = join([hi, den], hi.name)
    q = np.array(_nam_goi()); q[6, 1] = .070; q[7, 1] = .058; ry = np.unique(np.r_[np.linspace(-.655, .56, 140), q[:, 1]]); w = np.interp(ry, q[::-1, 1], q[::-1, 0]); t = np.linspace(-1, 1, 111); wb = np.interp(ry, *np.array([(y, x) for x, y in q[::-1] if not -.09 < y < .13]).T); wb = np.minimum(wb, w); u_ = np.clip((np.abs(t) - .88) / .12, 0, 1); P = np.stack([np.sign(t) * (np.minimum(np.abs(t), .88) * wb[:, None] + (w - .88 * wb)[:, None] * u_), np.repeat(ry[:, None], len(t), 1)], -1); a, b = P.shape[:2]          # luoi day theo hang, roi giam dan
    tr = P * .985; X3 = np.concatenate([P, np.maximum(cao(tr), _vom_goi(P[..., 0], P[..., 1]) - .004)[..., None]], -1); S = np.concatenate([P * .985, (_vom_goi(P[..., 0], P[..., 1]) - .060)[..., None]], -1); V = np.vstack([X3.reshape(-1, 3), S.reshape(-1, 3)]); g = np.arange(a * b).reshape(a, b); f = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4)
    v = np.r_[g[0, :], g[1:, -1], g[-1, -2::-1], g[-2:0:-1, 0]]; v2 = np.roll(v, -1); F = np.vstack([f, f[:, ::-1] + a * b, np.stack([v2, v, v + a * b, v2 + a * b], 1)]); o = gon(luoi(hi.name.replace("_high", ""), V, F)); ban_thap(o, 3500); F_ = np.array([q.normal.z > .04 for q in o.data.polygons]); mep = {}
    for q in o.data.polygons:          # mat truoc la MOT manh UV lien (khong duong noi tren mat su tu), mat lung khuat thu nho
        for e in q.edge_keys: mep.setdefault(e, []).append(F_[q.index])
    for e in o.data.edges: e.use_seam = len(set(mep[tuple(sorted(e.vertices))])) > 1
    mo_uv(o); U = np.empty(len(o.data.loops) * 2, F4); d = o.data.uv_layers[0].data; d.foreach_get("uv", U); U = U.reshape(-1, 2) * .365; ti = []
    for q in o.data.polygons:
        u = U[q.loop_start:q.loop_start + q.loop_total]; ti.append(abs(((u[1] - u[0])[0] * (u[2] - u[0])[1] - (u[1] - u[0])[1] * (u[2] - u[0])[0])) / 2 / max(q.area * .365 ** 2, 1e-9)); u *= 1 if F_[q.index] else .35
    print("  UV goi: ti le dien tich 5/50/95%%: %s, mat lung %d/%d" % (np.round(np.percentile(np.array(ti)[F_], (5, 50, 95)), 2), (~F_).sum(), len(F_))); d.foreach_set("uv", U.ravel()); return o


# ================================================================== 7. quan: khoi kin co nep, ban thap theo vong
TR = A3((.215, .075, 1.300), (.300, .000, 1.212), (.400, -.085, 1.128), (.500, -.170, 1.058), (.600, -.250, .994), (.676, -.312, .940), (.716, -.334, .880), (.735, -.322, .805), (.744, -.283, .720), (.750, -.243, .640), (.756, -.203, .560)); RR = np.array([.238, .242, .236, .220, .200, .180, .168, .160, .150, .142, .134])
TD = spline(TR, 400); TL = np.r_[0, np.cumsum(np.linalg.norm(np.diff(TD, axis=0), axis=1))]; TDD = np.stack([np.interp(np.linspace(0, TL[-1], 400), TL, TD[:, i]) for i in range(3)], 1); TT, TN, TB = frames(TDD, up=(0, 0, 1)); TL = np.linspace(0, TL[-1], 400)
_u = np.array([0, 0, 1.]); _e1 = nm(_u - TT * (TT @ _u)[:, None]); _q = np.arctan2((_e1[0] * TB[0]).sum(), (_e1[0] * TN[0]).sum()); E1 = TN * np.cos(_q) + TB * np.sin(_q); E2 = np.cross(TT, E1)          # E1: phia tren dui -> truoc ong; E2: phia truoc trong


def tai(M, t): return np.stack([np.interp(t, TL, M[:, i]) for i in range(3)], -1)
def huong_q(t, g): return tai(E1, t) * np.cos(g)[..., None] + tai(E2, t) * np.sin(g)[..., None]


T_DAI = (.495,)          # vi tri vong dai da giua dui (m doc theo truc)
_r = np.random.RandomState(5)
NEP = [  # (t0, goc0, t1, goc1, cao, rong, cong): nep vai, goc do: 0 tren, 90 truoc trong, 180 duoi, 270 sau ngoai
    # tu ben toa xuong dui
    (.02, 118, .22, 70, .015, .017, .10), (.03, 135, .24, 104, .017, .018, .06), (.05, 152, .23, 138, .015, .016, -.05), (.06, 170, .24, 172, .014, .017, .06), (.03, 100, .14, 40, .012, .015, .15), (.04, 200, .23, 215, .015, .018, .05), (.03, 232, .23, 250, .014, .018, -.08), (.02, 262, .20, 290, .013, .018, .08),
    # tren mat dui duoi tam che: nong, khong nhon
    (.270, 62, .345, 92, .007, .018, .2), (.265, 128, .350, 118, .010, .015, -.2), (.265, 172, .352, 188, .012, .014, .1), (.275, 236, .350, 214, .011, .014, .1), (.27, 300, .34, 276, .008, .014, .1),
    # don ve hong goi phia duoi: vong cung lon nho, so le
    (.400, 112, .418, 226, .013, .016, .12), (.548, 66, .566, 262, .026, .018, .08), (.602, 96, .592, 282, .020, .014, -.10), (.640, 72, .652, 250, .022, .016, .10), (.695, 100, .688, 262, .015, .015, .0),
    # nep cheo canh trong tren goi, nep keo tren mat dui
    (.36, 74, .445, 100, .008, .018, .15), (.375, 236, .450, 214, .010, .016, -.1), (.38, 34, .445, 56, .006, .016, .1), (.38, 300, .45, 280, .008, .015, .1),
    (.545, 62, .610, 108, .011, .015, .15), (.550, 40, .615, 78, .010, .014, .15), (.545, 298, .605, 252, .013, .015, -.1), (.548, 326, .610, 288, .010, .014, -.1), (.55, 18, .61, 44, .008, .012, .2)]


def quan_cao():
    """Khoi quan ben trai va hong, nep day ra theo duong cong 3D."""
    V = .0085 if NHANH else .0053; A = [tube("q", TDD[::6], np.interp(TL[::6], np.linspace(0, TL[-1], len(RR)), RR), 40, up=(0, 0, 1))]
    for f in (1, -1): A.append(ellipsoid("h", (.19 * f, .09, 1.30), (.205, .235, .21)))
    A.append(tube("p", [(0, .05, 1.540), (0, .05, 1.46), (0, .06, 1.38), (0, .075, 1.29), (0, .085, 1.20), (0, .085, 1.13), (0, .085, 1.075)], np.array([(.36, .435), (.365, .435), (.36, .425), (.335, .39), (.28, .32), (.20, .22), (.09, .10)]), 48, up=(0, 1, 0))); o = fuse(A, V, 6, "Quan_high"); P0 = verts(o); T = BVHTree.FromPolygons([tuple(p) for p in P0], [tuple(p.vertices) for p in o.data.polygons]); P = P0.copy(); N = normals(o)

    def be_mat(t, g):
        c, d = tai(TDD, np.array([t]))[0], huong_q(np.array([t]), np.array([g]))[0]; h = T.ray_cast(Vector(c), Vector(d)); return np.array(h[0]) if h[0] else c + d * .17
    h = np.zeros(len(P))
    for i, (t0, g0, t1, g1, cao, rong, cong) in enumerate(NEP):
        n = 26; u = np.linspace(0, 1, n); dg = np.sin(u * np.pi) * cong * 60 + 5 * np.sin(u * 5 + i); t = t0 + (t1 - t0) * u + (.012 * np.sin(u * 7 + i * 2) if abs(g1 - g0) > 90 else 0); C = np.array([be_mat(a, R_(b)) for a, b in zip(t, g0 + (g1 - g0) * u + dg)]); d = np.full(len(P), 9.); k = np.zeros(len(P)); ben = np.zeros(len(P)); gan = np.linalg.norm(P - C.mean(0), axis=1) < np.linalg.norm(C - C.mean(0), axis=1).max() + .1; Q = P[gan]; dd = np.full(len(Q), 9.); kk = np.zeros(len(Q)); bb = kk.copy(); Tn = nm(np.gradient(C, axis=0))
        for j in range(n - 1): e = C[j + 1] - C[j]; w = ((Q - C[j]) @ e / (e @ e)).clip(0, 1); q = Q - C[j] - w[:, None] * e; r = np.linalg.norm(q, axis=1); m = r < dd; dd[m] = r[m]; kk[m] = (j + w[m]) / (n - 1); bb[m] = np.sign((np.cross(Tn[j], N[gan][m]) * q[m]).sum(1))
        d[gan], k[gan], ben[gan] = dd, kk, bb; f = np.sin(np.clip(k, 0, 1) ** (.75 + .5 * _r.rand()) * np.pi) ** .75; w = rong * (.50 + .55 * f); x = d * np.where(ben == 0, 1, ben) / w; h += cao * f * (np.exp(-np.abs(np.where(x > 0, x / .62, x / 1.25)) ** 1.45) - .42 * np.exp(-((x - 1.55) / .8) ** 2) - .30 * np.exp(-((x + 2.1) / 1.0) ** 2))
    i = np.array([np.argmin(((TDD - p) ** 2).sum(1)) for p in P[::1]]) if len(P) < 60000 else np.concatenate([((P[a:a + 20000, None] - TDD[None, ::2]) ** 2).sum(-1).argmin(1) * 2 for a in range(0, len(P), 20000)]); t = TL[np.minimum(i, 399)]; q = P - TDD[i]; g = np.arctan2((q * E2[i]).sum(1), (q * E1[i]).sum(1)); chan = (P[:, 0] > .12) * ss(.02, .08, t)
    for j, s in enumerate(T_DAI): x = t - s; h += chan * (-.007 * gs(x, .027) + .0045 * gs(np.abs(x) - .056, .022) + .0040 * (perlin(np.stack([np.cos(g) * 3.1, np.sin(g) * 3.1, x * 6 + j * 5], 1), 4) + .2) * gs(np.abs(x) - .050, .020))
    h *= .25 + .75 * ss(.02, .13, np.abs(P[:, 0])); h += .0050 * fbm(P, 5.5, 3, seed=3) + .0024 * ridged(P * (1, 1, 1.4), 9, 3, seed=8); o.data.vertices.foreach_set("co", (P + N * h[:, None]).astype(F4).ravel()); o.data.update()
    m = o.modifiers.new("s", "SMOOTH"); m.iterations = 1; m.factor = .4; apply(o)
    P, N = verts(o), normals(o); i = np.concatenate([((P[a:a + 20000, None] - TDD[None, ::2]) ** 2).sum(-1).argmin(1) * 2 for a in range(0, len(P), 20000)]); q = P - TDD[i]; g = np.arctan2((q * E2[i]).sum(1), (q * E1[i]).sum(1)); t = TL[i]          # duong may ben ngoai va ben trong
    for g0 in (R_(-52), R_(168)): x = np.angle(np.exp(1j * (g - g0))) * .19; k = (P[:, 0] > .10) * ss(.0, .03, t); P = P + N * (k * (-.0035 * gs(x, .0035) + .0016 * gs(x - .010, .0022) * (np.sin(t * 2 * np.pi / .011) > -.2)))[:, None]
    o.data.vertices.foreach_set("co", P.astype(F4).ravel()); o.data.update(); o.data.materials.clear(); o.data.materials.append(vl_quan()); mon(o, nho=3., to=9., them=.60 * ss(1.34, 1.46, P[:, 2])); return o          # hong duoi dai lung chim trong bong


def vl_quan():
    """Quan dem da toi xanh den: hat da min, song nep mon sang, khe toi, bui."""
    n = Nut("DaQuan"); e, q = _ct(n); u, w, f, v = n.noise(7, 5, .6, .4), n.noise(46, 6, .66, .3), n.noise(170, 4, .62), n.voro(260, "DISTANCE_TO_EDGE"); m = n.mix(srgb("#1B1A1B"), srgb("#4B4847"), n.ramp(n.mix(u, w, .42), (.36, 0), (.66, 1))); m = n.mix(m, srgb("#2A2521"), n.math("MULTIPLY", n.ramp(n.noise(4.5, 5, .65, .6), (.50, 0), (.64, 1)), .55))
    m = n.mix(m, srgb("#827D79"), n.math("MULTIPLY", e, n.ramp(w, (.32, .22), (.62, .75)))); m = n.mix(m, srgb("#060606"), n.math("MULTIPLY", q, .80)); b = n.math("MULTIPLY", n.ramp(n.noise(10, 7, .7, .6), (.47, 0), (.68, 1)), .34); m = n.mix(m, srgb("#4C4439"), b)
    r = n.mix(n.mix(n.ramp(w, (.3, .52), (.7, .70)), .44, n.math("MULTIPLY", e, .7)), .9, n.math("MAXIMUM", b, n.math("MULTIPLY", q, .6))); return n.xong(m, r, 0., n.math("ADD", n.math("MULTIPLY", n.ramp(v, (0, 0), (.10, 1)), .13), n.math("ADD", n.math("MULTIPLY", w, .5), n.math("MULTIPLY", f, .35))), .55, .0014)


def vl_da(ten, a, b, e, k=.5, nham=(.50, .74), cu=.5):
    """Da thuoc mau tuy chon: a toi, b chinh, e canh soc."""
    n = Nut(ten); c, q = _ct(n); u, w = n.noise(12, 6, .62, .4), n.noise(75, 6, .7); v = n.voro(230, "DISTANCE_TO_EDGE"); m = n.mix(srgb(a), srgb(b), n.ramp(n.mix(u, w, .4), (.34, 0), (.60, 1))); m = n.mix(m, srgb(e), n.math("MULTIPLY", c, n.ramp(w, (.35, .1 + .3 * cu), (.6, .5 + .4 * cu)))); m = n.mix(m, srgb("#0C0705"), n.math("MULTIPLY", q, .60))
    d = n.math("MULTIPLY", n.ramp(n.noise(10, 7, .7, .6), (.50, 0), (.70, 1)), .28); m = n.mix(m, srgb("#4C4439"), d); r = n.mix(n.ramp(w, (.3, nham[0]), (.7, nham[1])), .42, n.math("MULTIPLY", c, .6)); return n.xong(m, r, 0., n.math("ADD", n.math("MULTIPLY", n.ramp(v, (0, 0), (.12, 1)), .45), n.math("MULTIPLY", w, .6)), k, .0013)


def cay(o): return BVHTree.FromPolygons([tuple(p) for p in verts(o)], [tuple(p.vertices) for p in o.data.polygons])


def chieu(T, c, d, du=.15, dai=1.):
    """Ban tia tu ben trong ra: diem cham NGOAI CUNG."""
    r = None; c, d = np.asarray(c, float), nm(d); a = 0.
    for _ in range(6):
        h = T.ray_cast(Vector(c + d * a), Vector(d), dai - a)
        if h[0] is None: break
        r = np.array(h[0]); a = np.linalg.norm(r - c) + .002
    return r if r is not None else c + d * du


NN, NB = 24, 11          # so doan nua vong ngoai, duong day


def quan_thap(hi):
    """Luoi thap: vong hong (nua trai) -> vong dui co duong day o giua -> goi -> ong. Dinh giua nam dung x = 0."""
    T = cay(hi); g_ = np.concatenate([np.linspace(232, 470, NN + 1), np.linspace(470, 592, NB + 1)[1:-1]]); n = len(g_); ts = np.r_[np.linspace(.060, .235, 8), np.linspace(.26, .455, 8), .475, .495, .515, .535, np.linspace(.552, .70, 11), np.linspace(.735, TL[-1] - .01, 4)]; V = []
    k = np.linspace(0, 1, NN + 1); R0 = spline([(0, .395, 1.165), (.13, .385, 1.215), (.30, .27, 1.32), (.385, .07, 1.37), (.33, -.10, 1.335), (.15, -.215, 1.225), (0, -.245, 1.165)], NN + 1); q = np.linspace(0, 1, NB + 1)[1:-1]; day_ = np.stack([0 * q, -.245 + .64 * q, 1.165 - .115 * np.sin(q * np.pi)], 1); v0 = np.vstack([R0, day_])

    def bam(p, x0):
        h = T.find_nearest(Vector(p)); r = np.array(h[0]); r[0] = 0. if x0 else r[0]; return r
    x0 = np.zeros(n, bool); x0[[0, NN]] = True; x0[NN + 1:] = True; giua = []
    for p, z in zip(R0, x0):       # chieu ngang tu truc hong ra
        c = A3(0, .08, p[2]); d = (p - c) * (1, 1, 0); r = chieu(T, c + nm(d) * .01, d); giua.append(A3(0 if z else r[0], r[1], r[2]))
    v0 = np.vstack([giua, [A3(0, *chieu(T, A3(0, .08, 1.25), A3(0, p[1] - .08, p[2] - 1.25))[1:]) for p in day_]]); vong = []
    for t in ts: c = tai(TDD, np.array([t]))[0]; vong.append(np.array([chieu(T, c, huong_q(np.array([t]), R_(np.array([g])))[0]) for g in g_]))
    KH = 9; G = HG = np.stack([v0 * (1 - f) + vong[KH] * f for f in np.linspace(0, 1, KH + 2)])          # KH + 1 vong giua: noi thang roi ap vao mat, lam deu nhieu lan
    for lan in range(14):
        if lan: G[1:-1] = .25 * (G[:-2] + G[2:]) + .25 * (np.roll(G[1:-1], 1, 1) + np.roll(G[1:-1], -1, 1))
        for q in G[1:-1]: q[:] = [bam(p, False) for p in q]; q[:, 0] = np.maximum(q[:, 0], .006)
    G = np.stack(vong[KH + 9:])
    for lan in range(4):          # goi: bot nhan
        G[1:-1] = .25 * (G[:-2] + G[2:]) + .5 * G[1:-1]
        for q in G[1:-1]: q[:] = [bam(p, False) for p in q]
    vong = [*vong[:KH + 9], *G]
    vong = [v0, *HG[1:], *vong[KH + 1:]]; V = np.vstack(vong); m = len(vong); F = [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 1) for j in range(n)]; base = len(V); tren = []
    for a in (.33, .66, 1.):       # than hong len toi trong dai lung
        w = []
        for j in range(NN + 1): p = v0[j]; z = p[2] + (1.505 - p[2]) * a; e = np.arctan2(p[0], p[1] - .06); e2 = np.pi * (1 - j / NN) * -1 + np.pi if 0 else np.pi * j / NN; e = e * (1 - a) + e2 * a; c = A3(0, .06, z); r = chieu(T, c + A3(0, 0, 0), A3(math.sin(e), math.cos(e), 0)); w.append(A3(0 if j in (0, NN) else r[0], r[1], z))
        tren.append(np.array(w))
    V = np.vstack([V, *tren, [(0, .06, 1.505)]]); b0 = list(range(NN + 1))
    for i in range(3): b1 = [base + i * (NN + 1) + j for j in range(NN + 1)]; F += [(b0[j + 1], b0[j], b1[j], b1[j + 1]) for j in range(NN)]; b0 = b1
    tam = len(V) - 1; F += [(b0[j + 1], b0[j], tam) for j in range(NN)]; o = mesh("Quan_l", V, F); nn = normals(o); P = verts(o); c = np.array([TDD[np.argmin(((TDD - p) ** 2).sum(1))] for p in P])
    if ((P - c) * nn).sum() < 0: o.data.flip_normals()
    # duong cat UV: doc mep trong (cot NN + NB//2) va vong day
    cot = NN + 1 + (NB - 1) // 2; E = {tuple(sorted(e.vertices)): e for e in o.data.edges}
    for i in range(m - 1): E[tuple(sorted((i * n + cot, (i + 1) * n + cot)))].use_seam = True
    for j in range(NN): E[tuple(sorted((b0[j], b0[j + 1])))].use_seam = True
    return o


def mo_uv(o, goc=None):
    """Trai UV (theo duong cat da danh dau, hoac smart project neu co goc) roi quy ve ti le met."""
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    if goc: unwrap(o, goc)
    else:
        if not o.data.uv_layers: o.data.uv_layers.new(name="UVMap")
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.002); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode="OBJECT")
    k = len(o.data.loops); U = np.empty(k * 2, F4); o.data.uv_layers[0].data.foreach_get("uv", U); U = U.reshape(-1, 2); a = 0.
    for p in o.data.polygons: q = U[list(p.loop_indices)]; a += abs((q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)).sum()) / 2
    U = U * math.sqrt(sum(p.area for p in o.data.polygons) / max(a, 1e-12)); o.data.uv_layers[0].data.foreach_set("uv", U.astype(F4).ravel()); o.data.uv_layers[0].name = "UVMap"; return o


def gian_uv(o, k):
    U = np.empty(len(o.data.loops) * 2, F4); d = o.data.uv_layers[0].data; d.foreach_get("uv", U); d.foreach_set("uv", U * k); return o


# ================================================================== 8. dai da, khoa
def dai_da(ten, vong, W, w, day, mat, n=30, song=.0, k=3, chi=True):
    """Dai da kin vong: vong(g) -> (diem, phap tuyen) mang; W huong be rong; w be rong. k: so dao UV."""
    def ve(m, ngang, cao, tr, thap):
        g = np.linspace(0, 2 * np.pi, m + 1); P, N = vong(g); Bn = nm(np.cross(N, nm(np.gradient(P, axis=0)))) if W is None else np.broadcast_to(W, P.shape); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; x = np.array(ngang) * w / 2; h = np.array(cao) * day
        hh = np.broadcast_to(h, (m + 1, len(h))).copy()
        if not thap: y = np.array(ngang); hh += (.0009 * np.sin(L * 2 * np.pi / .008)[:, None].clip(-.2) * gs(np.abs(y) - .74, .06) - .0011 * gs(np.abs(y) - .74, .10)) * chi + .0012 * fbm(np.stack([np.repeat(L[:, None], len(y), 1), np.tile(x, (m + 1, 1)), 0 * hh], -1).reshape(-1, 3) * (1, .3, 1), 40, 3, seed=2).reshape(hh.shape) * (h > day * .5)
        X = P[:, None] + Bn[:, None] * x[None, :, None] + N[:, None] * hh[..., None]; uv = np.stack(np.broadcast_arrays(L[:, None], np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(h)))][None]), -1); nh = np.repeat((np.arange(m) * k // m)[:, None], len(x) - 1, 1) if thap else None; return dan(ten + ("" if thap else "_high"), X, uv, np.repeat(N[:, None], len(x), 1), None if thap else mat, nhom=nh)
    c = np.linspace(-1, 1, 15); a = ve(300 if not NHANH else 140, np.r_[-1, c * .97, 1], np.r_[-.3, 1 - .55 * np.abs(c) ** 6, -.3], 0, False); mon(a); return a, ve(n, (-1, -.90, .90, 1), (-.3, .9, .9, -.3), 0, True)


def khoa(ten, c, t, b, n, rong, cao, mat, r=.0052):
    """Khoa dai vuong bo goc: c tam, t doc dai, b ngang dai, n ra ngoai."""
    def ve(m, k, thap):
        a = np.linspace(0, 2 * np.pi, m, False) + (np.pi / m if thap else 0); e = 2 / 5.; x = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e * cao / 2; y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e * rong / 2; P = c + t * x[:, None] + b * y[:, None]; o = ong_kin(ten, P, np.tile(n, (m, 1)), (r * 1.15, r), k, None if thap else mat)
        q = np.linspace(-1, 1, 3 if thap else 20); C = c + t * (q * cao * .52)[:, None] + n * (.0035 + .003 * (1 - q * q))[:, None]; kk = 4 if thap else 12; p = tube(ten + "_k", C, r * .62, kk, up=n, mat=None if thap else mat); U = np.empty(len(p.data.loops) * 2, F4); p.data.uv_layers[0].data.foreach_get("uv", U); U = U.reshape(-1, 2) * (.02, 1) + (3.7, 0); p.data.uv_layers[0].data.foreach_set("uv", U.ravel()); return join([o, p], ten + ("" if thap else "_high"))
    a, l = ve(72, 14, False), ve(8, 4, True); mon(a); return a, l


# ================================================================== 8b. chup
CANH = {"goir": dict(center=(-.80, -.25, .86), width=.60, dir=(-.29, -1, .08)), "duir": dict(center=(-.52, -.20, 1.28), width=.80, dir=(-.35, -1, .25)), "duisau": dict(center=(-.62, .02, 1.12), width=.95, dir=(-.35, 1, .0)), "duisaul": dict(center=(.66, -.05, 1.12), width=.95, dir=(.55, 1, .0)), "giaysau": dict(center=(-.86, .1, .16), width=.80, dir=(-.35, 1, .08)), "giaysaul": dict(center=(.86, -.1, .16), width=.80, dir=(.1, 1, .05)), "hong": dict(center=(0, -.2, 1.25), width=1.45, dir=(0, -1, .03)),
        "dui": dict(center=(.52, -.25, 1.33), width=.80, dir=(.45, -1, .35)), "dui2": dict(center=(.52, -.15, 1.30), width=.85, dir=(1, -.35, .15)), "ong": dict(center=(.76, -.2, .45), width=.80, dir=(.28, -1, .08)), "ong2": dict(center=(.76, -.2, .45), width=.85, dir=(-.8, -.6, .1)), "bap": dict(center=(.76, -.15, .45), width=.80, dir=(-.1, 1, .1)), "giay": dict(center=(.86, -.22, .14), width=.75, dir=(.3, -1, .45)), "giay2": dict(center=(.86, -.22, .14), width=.75, dir=(1, .25, .25)), "giay3": dict(center=(.86, -.22, .14), width=.75, dir=(-1, -.3, .35)),
        "goi": dict(center=(.76, -.35, .86), width=.60, dir=(.29, -1, .08)), "goi2": dict(center=(.80, -.25, .86), width=.65, dir=(1, -.25, .1)), "quan": dict(center=(.45, -.1, 1.05), width=1.15, dir=(0, -1, .05)), "quan2": dict(center=(.45, -.1, 1.05), width=1.15, dir=(.3, 1, .1)), "quan3": dict(center=(.45, -.1, 1.05), width=1.15, dir=(-1, -.25, -.1)), "quan4": dict(center=(.45, -.1, 1.05), width=1.15, dir=(1, .1, .1)), "chan": dict(center=(.55, -.1, .78), width=1.75, dir=(.2, -1, .06)), "chanr": dict(center=(-.55, 0, .78), width=1.75, dir=(-.2, -1, .06)), "sau": dict(center=(0, 0, .80), width=2.3, dir=(.25, 1, .1)), "duoi": dict(center=(0, 0, .8), width=2.3, dir=(.3, -1, -.35)), "tren": dict(center=(.1, -.1, 1.2), width=1.7, dir=(.2, -.7, .8))}


def chup():
    """Can canh truoc (khong khoi xam), anh toan than co khoi xam sau."""
    for c in sorted(CHUP, key=lambda c: c in VIEW):
        if "--canh" in sys.argv and not bpy.data.objects.get("nguc_giap_l"): [load_part(q) for q in ("dau", "nguc", "tay", "choang", "dao", "lung")]
        if c in VIEW and "--canh" not in sys.argv and not bpy.data.objects.get("g_waist"): ghost(skip=("chan", "hong"))
        shoot("_chan_" + c, c if c in VIEW else "front", int(arg("px", 850)), **CANH.get(c, {}))


if "--xem" in sys.argv: load_part("chan" + THU_); chup(); sys.exit()


# ================================================================== 9. long hong: nam hang chum ngan goi mai nhu long goi, xoe ra ngoai doc dui
def long_hong(T, seed=9):
    """T: BVH cua quan. u 0..1 tu mep vay ra mep tam che dui, v 0..1 tu dai lung xuong. Chan long bam mat quan, hang tren giau duoi dai lung va mep tam; chan toi vi phap tuyen phan tren cung quay xuong duoi, than long huong ra truoc nen mem va sang deu."""
    def mat(x, z):
        h = T.ray_cast(Vector((x, -1.5, z)), Vector((0, 1, 0))); return A3(x, min(h[0][1], -.20) if h[0] else -.20, z)
    r = np.random.default_rng(seed); U = r.uniform; g = _Gom(); e = .035
    for i, (v, n, sg) in enumerate(((0, 14, 2), (.25, 28, 2), (.48, 42, 3), (.72, 44, 3), (.95, 32, 3))):
        u = (np.arange(n) + .5 + U(-.45, .45, n)) / n; w = np.clip(v + U(-.17, .17, n), -.02, 1.10); nh = r.random(n) < (.12 if i < 4 else .30); x = .196 + .055 * w + (.150 - .018 * w) * u; z = 1.505 - w * (.310 - .075 * u); P = np.array([mat(a, b) for a, b in zip(x, z)])
        N = nm(np.array([np.cross(mat(a + e, b) - mat(a - e, b), mat(a, b + e) - mat(a, b - e)) for a, b in zip(x, z)])); N = nm(N * np.sign(-N[:, 1])[:, None] + (0, -1., 0)); q = R_(8 + 30 * u + 8 * v + 7 * np.sin(x * 60 + z * 35 + 1) + U(-8, 8, n)); H = np.stack([np.sin(q), 0 * q, -np.cos(q)], 1); H = nm(H - N * (H * N).sum(1)[:, None]); lo = (.16 + .20 * u - .10 * w + U(-.06, .10, n))[:, None]
        c = np.array([LONG_NHON[a] if b else LONG_RAM[a % 5] for a, b in zip(r.integers(8, size=n), nh)], float); dl = (.126 + .024 * ss(0, .7, w)) * U(.88, 1.08, n) * np.where(nh, .97, 1); rg = np.where(nh, .030, .064) * U(.85, 1.15, n)
        _the(g, P + N * (.004 + .014 * (1 - w))[:, None], nm(H * (1 - lo) + N * lo), N, dl, rg, np.tile((0, 0, -.10), (n, 1)), np.cross(H, N) * U(-.10, .10, n)[:, None], c, sg, U(-.35, .35, n), r, cong=np.full(n, .45), mem=.35)
    o = g.xong("chan_hong_l", mat_long()); k = len(o.data.loops); N = np.empty(k * 3, F4); o.data.corner_normals.foreach_get("vector", N); vi = np.empty(k, int); o.data.loops.foreach_get("vertex_index", vi); w = ss(1.39, 1.485, verts(o)[vi, 2])[:, None]
    return skin(dat_phap(o, goc=nm(nm(N.reshape(-1, 3) + (0, -1., .8)) * (1 - w) + A3(0, .2, -1) * w)), ["pelvis", "thigh_l"])


# ================================================================== 10. dung tung manh: BO[ten] = (nhom, cao, thap, trong so)
BO, ST0 = {}, ST          # ST0: buoc luoi goc; manh it hoa tiet dung luoi thua hon (tong ban cao ~1.5 trieu tam giac)


def ghi(ten, nhom, hl, W): BO[ten] = (nhom, *hl, W); print("  %-10s cao %7d  thap %5d  %.0fs" % (ten, tris(hl[0]), tris(hl[1]), time.time() - T0))


VG = giap("GiapChan", cu=.50, gi=.09, xanh=.08, mau=.12, ban=.20, nen="#B3A48D", bun=.08, sang=1.28); SATD = giap("SatChan", cu=.45, gi=.24, xanh=.2, mau=.15, ban=.32, nen=None, bun=.055, sang=1.32); SATG = giap("SatGiay", cu=.50, gi=.16, xanh=.0, mau=.12, ban=.24, nen=None, sang=1.10); DO = dong("DongGoi", cu=.54, xanh=.25, mau=.12, ban=.30, sang=.78); DA_N = vl_da("DaDo", "#26130F", "#4E2A25", "#85584F"); DA_L = vl_da("DaLot", "#2A1E16", "#57412F", "#8A6E54", nham=(.62, .82)); DA_D = vl_da("DaDe", "#0C0A09", "#171311", "#241E1A", nham=(.80, .95))

if lam("dui"):
    C0 = tuple(TS_C + TS_A * .40); _v = dict(VANG); VANG.update(sang="#B7A377", vua="#826F4E", toi="#473925", canh="#DAC7A0", ri="#382917"); GD = giap("GiapDui", cu=.62, gi=.10, xanh=.16, mau=.12, ban=.30, nen="#665239", sang=.47); VANG.update(_v)          # vang co am nhu dai lung, tram hon goi mot chut
    ghi("tam", "giap", Tam("Tam_l", S_tam, H_tam, C0, GD, .007).vien(TS_D, (.035, -.195), (26, 20, 20), (0, .20, .38, .55, .70, .81, .89, .95, 1.)), {"tasset_l": 1})
    ghi("dem", "vai", (dem_tam(DA_L, 700 if NHANH else 900, np.linspace(0, 1, 130 if NHANH else 170), np.linspace(.04, 1, 16)), dem_tam(None, 48, (0, .45, .75, .93, 1.), (.30, .70, 1.))), {"tasset_l": 1})
if lam("ong"):
    a = np.r_[-104, -98, -90, -80, -69, -58, -47, -37, -28, -19, -11, -5, 0]; a = np.r_[a, -a[-2::-1]]; b = (0, .013, .030, .055, .11, .18, .26, .34, .42, .50, .58, .68, .82, 1.)
    ST = ST0 * 1.12; ghi("ong", "giap", Tam("Ong_l", S_ong, H_ong, truc_z(.45), VG, .006).o(R_(a), b, (.150, .50), int(.55 / ST), int(.50 / ST), "lrb", .03), {"calf_l": 1}); a = np.linspace(82, 278, 21)
    ST = ST0 * 1.5; ghi("bap", "giap", Tam("Bap_l", S_bap, H_bap, truc_z(.45), SATD, .005).o(R_(a), (0, .013, .03, .09, .18, .30, .45, .60, .75, .88, 1.), (.160, .54), int(.55 / ST), int(.50 / ST), "b", .03), {"calf_l": 1})
if lam("giay"):
    f = np.linspace(0, 180, 21); s = [0, .035, .09, .17, .27, .37, .445]
    for i, m in enumerate(MEP_L): s += [m - .004, m + .008, m + (.055 if i < 3 else .08)]
    ST = ST0 * 1.25; hl = Tam("Giay_l", S_giay, H_giay, the_c(.2, 0, 0), SATG, .005).o(R_(f), [*s, 1., 1.1], (.115, .62), int(.36 / ST), int(.66 / ST), ""); mo_uv(hl[1]); P = verts(hl[1]); x = (P - GOC_C) @ CF; w = ss(.235, .345, x); ghi("giay", "giap", hl, {"foot_l": 1 - w, "ball_l": w})
    a = np.linspace(-142, 142, 23); ST = ST0 * 1.5; hl = Tam("Got_l", S_got, H_got, the_c(0, 0, .1), SATG, .005).o(R_(a), (0, .05, .25, .5, .75, .95, 1.), (.12, .23), int(.60 / ST), int(.23 / ST), "lrt", .02); ghi("got", "giap", hl, {"foot_l": 1})
if lam("giay"):
    def de_giay(n, mat):
        """De giay: MOT duong vien lien om ngoai ca mui giay lan chup got, lui vao trong vo giay 5 mm nen khong thay go de, day phang dung z = 0."""
        q = np.linspace(.0, 1.0, 120); x = q * 10; X, W = (cg(x, *zip(range(12), B_giay[:, i])) for i in (2, 3)); a = R_(np.linspace(-142, 142, 200)); G = S_got(a, np.zeros(200)) - GOC_C; D = np.vstack([np.stack([X, W], 1), np.stack([X, -W], 1), np.stack([G @ CF, G @ CN], 1)]); C = np.array([.18, 0]); d = D - C; g = np.arctan2(d[:, 1], d[:, 0]); r = np.linalg.norm(d, axis=1); m = 360; i = np.round((g + np.pi) / (2 * np.pi) * m).astype(int) % m; R = np.zeros(m); np.maximum.at(R, i, r); co = np.flatnonzero(R > 0); R = np.interp(np.arange(m), np.r_[co - m, co, co + m], np.tile(R[co], 3))
        for _ in range(3): R = np.maximum(R, .25 * np.roll(R, 1) + .5 * R + .25 * np.roll(R, -1))
        g = np.arange(m) / m * 2 * np.pi - np.pi; D = C + np.stack([np.cos(g), np.sin(g)], 1) * R[:, None]; D = np.vstack([D, D[:1]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]; t = np.linspace(0, l[-1], n, False); D = np.stack([np.interp(t, l, D[:, i]) for i in (0, 1)], 1); T = nm(np.roll(D, -1, 0) - np.roll(D, 1, 0)); d = np.stack([T[:, 1], -T[:, 0]], 1); d = d * np.sign((d * (D - C)).sum())
        H = [(-.030, .0200), (-.0070, .0190), (-.0050, .0120), (-.0052, .0016), (-.0070, 0.), (-9., 0.)]; H = H if not mat else [(np.interp(u, range(6), [h[0] if h[0] > -1 else -.10 for h in H]), np.interp(u, range(6), [h[1] for h in H])) for u in np.linspace(0, 5, 40)]; P = [np.where(e < -1, C, D + d * e) for e, z in H]; P = P if not mat else [p if u <= 4 else D * (5 - u) + C * (u - 4) for p, u in zip(P, np.linspace(0, 5, 40))]
        X = np.stack([np.concatenate([p, np.full((n, 1), z - DE)], 1) for p, (e, z) in zip(P, H)]); X = the_c(X[..., 0], X[..., 1], X[..., 2]); tam = the_c(.18, 0, .0); N = nm(X - tam); u = np.array([0, .023, .031, .042, .045, .18]) if not mat else np.linspace(0, .18, 40); dd = np.stack([(D - C) * (1 + 0 * k) + d * k for k in u]); o = dan("De_l" + ("_high" if mat else ""), X, dd, N, mat, True, att={"vang": np.zeros(X.shape[:2])} if mat else None)
        if mat: deform(o, lambda P, N: P + N * (.0006 * fbm(P, 30, 3, seed=5))[:, None] * (P[:, 2:] > .002)); mon(o)
        return o if mat else gon(o)
    lo = de_giay(40, None); P = verts(lo); w = ss(.235, .345, (P - GOC_C) @ CF); ghi("de", "giap", (de_giay(500 if NHANH else 600, DA_D), lo), {"foot_l": 1 - w, "ball_l": w})
if lam("goi"):
    def om(P, N):          # uon om quanh goi theo ngang (R .66) va doc (R 1.3)
        a, b = P[:, 0] / .66, P[:, 1] / 1.3; q = P[:, 2] + .10; x = (.66 + q) * np.sin(a); z = (.66 + q) * np.cos(a) - .66; return np.stack([x, (1.3 + z) * np.sin(b), (1.3 + z) * np.cos(b) - 1.3 - .10], 1)
    GG = giap("GiapGoi", cu=.56, gi=.10, xanh=.24, mau=.12, ban=.30, nen="#66563C", sang=.84); W_G = {"calf_l": .75, "thigh_l": .25}; vg, qg = _nho("goi", _khac_goi, .0060 if NHANH else .0053)[:2]
    for ten, phai in (("goi", False), ("goi_r", True)):          # goi_r: dung o cho chan trai roi soi guong, chi chan phai dung
        hi = luoi("Goi%s_l_high" % ("R" if phai else ""), vg, qg, GG); P = verts(hi); nen = _vom_goi(P[:, 0], P[:, 1]); cao = P[:, 2] - nen; V2 = np.array(_nam_goi()); V2 = np.vstack([V2, V2[-2:0:-1] * (-1, 1)]); dv = bien(P[:, :2], V2)[0]; trong = dv > .07; m_ = (1 - ss(.006, .016, cao)) * trong * (cao > -.02); hd = khac(np.abs(P[:, 0]) / .27 + .2, (P[:, 1] / .27) % .5, "day") * m_
        deform(hi, lambda P, N: P + (0, 0, 1) * (hd * .011)[:, None]); deform(hi, lambda P, N: bien_goi(P, phai)); deform(hi, lambda P, N: P + .003 * np.stack([fbm(P, 3.1, 2, seed=q) for q in (13, 15, 17)], 1) + N * (.0013 * fbm(P, 38, 3, seed=9) + .0045 * vet_chem(P * .365, np.tile((0, 0, 1.), (len(P), 1)), 7, (.04, .12), .0028, 9 if phai else 4)[0])[:, None])
        paint(hi, "vang", np.where(trong, np.maximum(ss(.006, .015, cao), .30 + .45 * ss(.1, .5, hd)), 1.)); mon(hi, them=.42 * m_ * (1 - ss(.05, .35, hd))); M = np.empty(len(P) * 4, F4); at = hi.data.attributes["mon"].data; at.foreach_get("color", M); M = M.reshape(-1, 4); Pm = verts(hi)
        sang = np.maximum.reduce([1 - ss(.01, .05, dv), 1 - ss(.10, .24, np.hypot(Pm[:, 0] - (.07 if phai else .04), (Pm[:, 1] - .04) * .8)), .35 + 0 * dv]); M[:, 0] *= sang; at.foreach_set("color", M.ravel()); lo = goi_thap(hi); hi = bpy.data.objects["Goi%s_l_high" % ("R" if phai else "")]          # mon sang chi con o vanh, tran, mui
        for o in (hi, lo): deform(o, lambda P, N: me_vien(P, phai)); deform(o, om); dat(o, GOI + (.028, -.130, -.022), (.29, -1, .10), rong=.365)
        ghi(ten, "giap", (hi, lo), W_G)
    d = [dem_goi(m, n, h) for m, n, h in ((DA_L, 500, np.linspace(0, 1, 90)), (None, 32, (0, .14, .36, .5, .64, .86, 1.)))]
    for o in d: deform(o, om); dat(o, GOI + (.028, -.130, -.022), (.29, -1, .10), rong=.365)
    mon(d[0]); gon(d[1]); ghi("demgoi", "vai", d, W_G)
    ST = ST0 * 1.35; ghi("canh", "giap", Tam("Canh_l", S_canh, H_canh, CA_C, SATD, .006).vien(CA_D, (-.01, 0), (7, 6, 6, 7), (0, .40, .70, .86, .95, 1.)), W_G)
if lam("quan"):
    hq = quan_cao(); lq = quan_thap(hq); mo_uv(lq); P = verts(lq); i = np.array([np.argmin(((TDD - p) ** 2).sum(1)) for p in P]); t = TL[i]; dt = nm(GOI - HONG); dc = nm(CO_ - GOI); w_c = ss(-.075, .075, (P - GOI) @ nm(dt + dc)) * (P[:, 0] > .3); w_h = 1 - ss(-.02, .20, (P - HONG) @ nm(dt + A3(.35, 0, -.1))) * ss(.0, .11, P[:, 0]); w_h[P[:, 0] < 1e-6] = 1
    ghi("quan", "vai", (hq, lq), {"pelvis": w_h, "thigh_l": (1 - w_h) * (1 - w_c), "calf_l": (1 - w_h) * w_c}); TQ = cay(hq)
    def dai_quanh(ten, c, T_, e1, rg, day, g0, W, mat=DA_N, kh=True, seg=36, noi=.0055, loi_=5):
        """Dai da om quanh quan (ban tia tu truc ra), kem khoa o goc g0."""
        T_ = nm(T_); e1 = nm(e1 - T_ * (e1 @ T_)); e2 = np.cross(T_, e1); m = 240; g = np.linspace(0, 2 * np.pi, m, False); d = e1 * np.cos(g)[:, None] + e2 * np.sin(g)[:, None]; r = np.array([np.linalg.norm(chieu(TQ, c, x) - c) for x in d])
        for _ in range(loi_): r = np.maximum(r, .25 * np.roll(r, 1) + .5 * r + .25 * np.roll(r, -1))
        for _ in range(6): r = .25 * np.roll(r, 1) + .5 * r + .25 * np.roll(r, -1)
        A = c + d * (r + noi)[:, None]; t = nm(np.roll(A, -1, 0) - np.roll(A, 1, 0)); B = nm(np.cross(t, T_)); B = B * np.sign((B * d).sum())

        def vong(g): x = (np.asarray(g) / (2 * np.pi) * m) % m; i = x.astype(int) % m; f = (x - x.astype(int))[:, None]; q = (i + 1) % m; return A[i] * (1 - f) + A[q] * f, nm(B[i] * (1 - f) + B[q] * f)
        ghi("dai" + ten, "vai", dai_da("Dai%s_l" % ten, lambda g: vong(g + g0 + np.pi), T_, rg, day, mat, seg), W)
        if kh: P, N = vong(np.linspace(g0 - .1, g0 + .1, 9)); ghi("khoa" + ten, "giap", khoa("Khoa%s_l" % ten, P[4] + N[4] * .0095, nm(P[-1] - P[0]), T_, N[4], rg + .020, .042, DO), W)
    q = np.array([T_DAI[0]]); e1 = tai(E1, q)[0]; dai_quanh("1", tai(TDD, q)[0], tai(TT, q)[0] + e1 * math.sin(R_(-6)), e1, .052, .0070, 1.02, {"thigh_l": 1}, seg=40, noi=.0085, loi_=8)
    dai_quanh("2", GOI + A3(.004, .035, -.055), A3(.42, -.30, -1.), MF, .044, .0062, R_(-118), {"calf_l": .7, "thigh_l": .3}, loi_=2, noi=.0065)
    # day da noi tam che dui len dai lung
    a = S_tam(np.array([-.150, -.166]), np.array([-.075, -.066])); n0 = phapS(S_tam, np.array([-.150]), np.array([-.075]), TS_C)[0]; C = spline([a[0] + n0 * .012, a[1] + n0 * .013, A3(.268, -.352, 1.432), A3(.250, -.360, 1.480), A3(.246, -.352, 1.530)], 60); Nn = nm(np.cross(np.gradient(C, axis=0), nm(np.cross(A3(.35, -1, .25), C[-1] - C[0])))); Nn = Nn * np.sign((Nn @ A3(.2, -1, .3)).sum())
    lay_ = lambda g: (np.stack([np.interp(np.asarray(g) / 2 / np.pi, np.linspace(0, 1, 60), C[:, i]) for i in range(3)], 1), nm(np.stack([np.interp(np.asarray(g) / 2 / np.pi, np.linspace(0, 1, 60), Nn[:, i]) for i in range(3)], 1)))
    ghi("day3", "vai", dai_da("Day3_l", lay_, None, .026, .0055, DA_N, 6, k=1), {"tasset_l": .5, "pelvis": .5}); ghi("khoa3", "giap", khoa("Khoa3_l", C[24] + Nn[24] * .008, nm(C[27] - C[21]), nm(np.cross(Nn[24], C[27] - C[21])), Nn[24], .040, .030, DO, .0042), {"tasset_l": .5, "pelvis": .5})
    # ong ung da lot trong: tu de giay len trong giap ong, chan moi khe nhin xuyen
    z = np.array([.014, .10, .185, .27, .50]); tx = lambda q: truc_z(np.full(13, max(q, .22))) * (1, 1, 0) + A3(0, 0, q) + CF * .012 * float(1 - ss(.20, .30, q)); a = np.linspace(0, 2 * np.pi, 13); X = np.stack([tx(q) + CF * (np.cos(a) * w * (1.12 if q < .2 else 1.))[:, None] + CN * (np.sin(a) * w)[:, None] for q, w in zip(z, (.098, .098, .088, .096, .122))]); N = X - np.stack([tx(q) for q in z]); uv = np.stack(np.meshgrid(a * .10, z), -1); ghi("lot", "vai", (dan("Lot_l_high", X, uv, N, bpy.data.materials["DaQuan"]), dan("Lot_l", X, uv, N)), {"foot_l": np.repeat((1, 1, 1, .5, 0), 13), "calf_l": np.repeat((0, 0, 0, .5, 1), 13)})

# ================================================================== 11. long thu: vong duoi goi, mang ben hang
LONG = []
if lam("long"):
    a = np.linspace(0, 2 * np.pi, 49)[:-1]; z = .748 - .022 * np.cos(a) + .010 * np.sin(a * 2 + 1); C = truc_z(z) + MF * (np.cos(a) * (R_ong(a, np.minimum(z, .73)) + .014))[:, None] + MO * (np.sin(a) * (R_ong(a, np.minimum(z, .73)) + .014))[:, None]
    t_ = .5 + .5 * np.cos(a - R_(4)); t_ = ss(.74, .99, t_); C = C - MF * (.040 * t_)[:, None] - A3(0, 0, 1) * (.035 * t_)[:, None]; hg = nm(A3(0, .04, -1) + A3(.02, .55, 0) * t_[:, None])
    C = C + A3(0, 0, .018) * gs(a - R_(58), R_(42))[:, None]; LONG.append(vanh_long("chan_long_l", C, hg, dai=.195 - .045 * t_, rong=.058, lop=6, bang=.075, loe=.58, ru=.52, day=1.35, xu=.70, kin=True, seed=7, xuong="calf_l"))
    if "TQ" not in globals(): _q = quan_cao(); TQ = cay(_q); bpy.data.objects.remove(_q)
    LONG.append(long_hong(TQ))

if NHANH:
    for n, (nh, hi, lo, W) in BO.items():
        x = lo if "--thap" in sys.argv else hi; (hi if x is lo else lo).hide_render = True
        if x is lo: lo.data.materials.append(bpy.data.materials.get("Xam") or Nut("Xam").xong((.4, .39, .37), .55))
    for o in BO.get("goi" if "--phai" in sys.argv else "goi_r", ())[1:3]: o.hide_render = True          # hai goi dung cung mot cho
    chup(); sys.exit()


# ================================================================== 12. nuong, ghep, dang phai
def xep_uv(o, le=.003):
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(rotate=True, rotate_method="ANY", scale=True, margin_method="FRACTION", margin=le, shape_method="CONCAVE"); bpy.ops.object.mode_set(mode="OBJECT")
    k = len(o.data.loops); U = np.empty(k * 2, F4); o.data.uv_layers[0].data.foreach_get("uv", U); U = U.reshape(-1, 2); a = sum(abs((q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1)).sum()) / 2 for q in (U[p.loop_start:p.loop_start + p.loop_total] for p in o.data.polygons)); print("UV %s: day %.0f%%, %.0f px/m, %s..%s" % (o.name, a * 100, CO * math.sqrt(a / sum(p.area for p in o.data.polygons)), U.min(0), U.max(0))); return o


def va_uv(o):
    """Mat nao co dien tich UV gan 0 (vien day, chop tam giac hep) thi trai phang rieng theo mat phang cua no."""
    m = o.data; P = verts(o); k = len(m.loops); U = np.empty(k * 2, F4); m.uv_layers[0].data.foreach_get("uv", U); U = U.reshape(-1, 2).astype(float); d = 0
    for q in m.polygons:
        r = range(q.loop_start, q.loop_start + q.loop_total); u = U[r]; X = P[list(q.vertices)]; c = lambda v: min(abs((v[i] - v[0])[0] * (v[i + 1] - v[0])[1] - (v[i] - v[0])[1] * (v[i + 1] - v[0])[0]) for i in range(1, len(v) - 1)) / 2
        n = np.array(q.normal); e = nm(np.cross(n, A3(.31, .22, .93))); L2 = np.stack([(X - X[0]) @ e, (X - X[0]) @ np.cross(n, e)], 1)
        if c(u) < .02 * c(L2) or c(u) < 1e-9: U[r] = L2 + (40 + 1.7 * d, 90); d += 1
    m.uv_layers[0].data.foreach_set("uv", U.astype(F4).ravel()); return d


def kiem_uv(o):
    m = o.data; m.calc_loop_triangles(); U = np.empty(len(m.loops) * 2, F4); m.uv_layers[0].data.foreach_get("uv", U); t = np.empty(len(m.loop_triangles) * 3, np.int32); m.loop_triangles.foreach_get("loops", t); T = U.reshape(-1, 2)[t.reshape(-1, 3)].astype(float); a = np.abs(np.cross(np.pad(T[:, 1] - T[:, 0], ((0, 0), (0, 1))), np.pad(T[:, 2] - T[:, 0], ((0, 0), (0, 1))))[:, 2]) / 2; print("KIEM UV %s: %d / %d tam giac co dien tich UV < 1e-9, nho nhat %.2e" % (o.name, (a < 1e-9).sum(), len(a), a.min()))


def bo_manh(o, ten, bo):
    """Ban sao cua o, bo cac manh trong bo."""
    q = copy(o, ten); k = np.empty(len(q.data.vertices), np.int32); q.data.attributes["manh"].data.foreach_get("value", k); x = [list(BO).index(n) for n in bo if n in BO]; b = bmesh.new(); b.from_mesh(q.data); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[b.verts[i] for i in np.flatnonzero(np.isin(k, x))], context="VERTS"); b.to_mesh(q.data); b.free(); q.data.attributes.remove(q.data.attributes["manh"]); q.data.update(); return q


UVK = dict(de=.45, lot=.35, dem=.62, demgoi=.55, bap=.85, got=.9, quan=.95)          # manh khuat: it cho hon


def nuong(nhom, ten, co, cage):
    """Tach cac manh cach nhau 3 m theo x, nuong chung mot bo anh, roi dua ve cho."""
    L, H = [], []
    for n, (nh, hi, lo, W) in ((k, v) for k, v in BO.items() if v[0] == nhom):
        i = list(BO).index(n); hi.location.x = 3. * i; nang_do(lo, W); d = va_uv(lo); gian_uv(lo, UVK.get(n, 1.)); print("  UV %s: %d mat trai phang rieng" % (n, d)) if d else None; P = verts(lo); lo.data.vertices.foreach_set("co", (P + (3. * i, 0, 0)).astype(F4).ravel()); a = lo.data.attributes.new("manh", "INT", "POINT"); a.data.foreach_set("value", np.full(len(P), i, np.int32)); lo.data.polygons.foreach_set("use_smooth", [True] * len(lo.data.polygons)); L.append(lo); H.append(hi)
    bpy.context.view_layer.update(); o = join(L, ten + "_l"); xep_uv(o); kiem_uv(o); bake(o, H, ten + THU_, co, cage=cage, ao=24); k = np.empty(len(o.data.vertices), np.int32); o.data.attributes["manh"].data.foreach_get("value", k); o.data.vertices.foreach_set("co", (verts(o) - np.stack([3. * k, 0 * k, 0 * k], 1)).astype(F4).ravel()); o.data.update()
    for h in H: bpy.data.objects.remove(h)
    bpy.ops.outliner.orphans_purge(do_recursive=True); return o


def bong_lop(L, ten, co, xa=.22, san=.0):
    """AO giua cac lop da ghep vao cho (tam che dui len quan, long len ong...): nhan vao kenh AO va lam toi nhe mau. L: cac ban cua cung mot bo UV (khac nhau vai manh), lay phan sang hon. san: AO toi thieu."""
    s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.samples = 24; s.world = s.world or bpy.data.worlds.new("w"); s.world.light_settings.distance = xa; m = L[0].data.materials[0]; A = 0
    for o in L:
        i = bpy.data.images.new("_lap", co, co); i.colorspace_settings.name = "Non-Color"; t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = i; m.node_tree.nodes.active = t
        for q in s.objects: q.select_set(q == o)
        for q in L: q.hide_render = q != o
        bpy.context.view_layer.objects.active = o; B = s.render.bake; B.use_selected_to_active = False; B.margin = 12; bpy.ops.object.bake(type="AO", use_clear=True); A = np.maximum(A, pixels(i)[..., :1]); m.node_tree.nodes.remove(t); bpy.data.images.remove(i)
    for q in L: q.hide_render = False
    ten += THU_; A = np.clip(A * 1.12, 0, 1); K = np.clip(pixels(next(n.image for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image.filepath.endswith(ten + "_ORM.png")))[..., :1] * 1.15, 0, 1)
    for d, f in (("_ORM", lambda p: np.concatenate([np.maximum(p[..., :1] * (.25 + .75 * A), san), p[..., 1:3]], -1)), ("_BC", lambda p: p[..., :3] * (.70 + .30 * A) * (.60 + .40 * K))): j = next(n.image for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image.filepath.endswith(ten + d + ".png")); p = pixels(j); array_png(ten + d, f(p), d != "_BC"); j.reload()


print("TONG BAN CAO: %d tam giac" % sum(tris(v[1]) for v in BO.values())); g0 = nuong("giap", "chan_giap", CO, .013); vai_l = nuong("vai", "chan_vai", CO // 2, .014)
giap_l, giap_r = bo_manh(g0, "chan_giap_l", ["goi_r"]), bo_manh(g0, "_phai_l", ["goi"]); bpy.data.objects.remove(g0); giap_l.name = giap_l.data.name = "chan_giap_l"; vai_l.data.attributes.remove(vai_l.data.attributes["manh"])
bong_lop([giap_l, giap_r], "chan_giap", CO); giap_r.hide_render = True; bong_lop([vai_l], "chan_vai", CO // 2, san=.34); giap_r.hide_render = False
q = sang_phai(giap_r); bpy.data.objects.remove(giap_r); giap_r = q; giap_r.name = giap_r.data.name = "chan_giap_r"; nep_giay_phai(giap_r); vai_r = sang_phai(vai_l); vai = join([vai_l, vai_r], "chan_vai"); b = bmesh.new(); b.from_mesh(vai.data); b.verts.ensure_lookup_table(); bmesh.ops.remove_doubles(b, verts=[v for v in b.verts if abs(v.co.x) < 2e-4], dist=8e-4); b.to_mesh(vai.data); b.free()
LONG += [sang_phai(o, True) for o in list(LONG)]
finish("chan" + THU_, [giap_l, giap_r, vai, *LONG], 38000); chup()
