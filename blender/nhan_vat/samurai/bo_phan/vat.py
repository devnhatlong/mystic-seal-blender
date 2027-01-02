"""Moi thu treo quanh hong samurai: sau tam kusazuri (giap la noi day) om ngoai quan + hai tam GIUA f_c, b_c (truoc, sau) nam duoi mep trong hai tam ke de khe chu V khong ho quan, vai do lot sau cac khe, tam da thu lon NGOAI cac tam ben hong TRAI (trong bao kiem), bau nuoc hun khoi deo day do ben hong PHAI truoc, tui gai ban va tui da nho sau hong PHAI, chan da cuon buoc cheo ngang lung duoi.
Dang ve: samurai phieu bat. Son den mon toi sat toi, bong mo; day dan xanh thua (.040 m) va to (.0095 m) tach roi nhau; vien tam la day bo mau xuong ban, doan da bong thi la sat toi (_ria thay cho vien vang cua lamen, chi trong lan chay cua tep nay); bui bun day len ve phia gau. Tam sau phai me goc ngoai, tam truoc phai mat dau la cuoi (khuyet_tam).
Khuon: bao loi cua quan (parts/chan.blend) + nguoi o tung cao do (ham tua h(z, goc)), cang xuong thi chi duoc loe ra, nen cac tam treo thong, khong om vao khe chan. Khuon giu cho cac dinh nhin dung o the dung; phan con lai do gan_het lam SAU khi nuong: uon nhe tung tam ve phia dui cua no (NAN), chui mep tren vao duoi that lung (vao_dai), roi gan trong so theo luoi LUOI.
Trong so: skirt_f_01 quay QUA dui (dui 57 do -> xuong 109 do o TN_DoKhien) vi no duoc lam cho vat ao dai, nen tam cung ma bam nhieu vao no thi dung len nhu canh. LUOI (tam tam) va LUOI_LONG (da thu) la ket qua khop so tren 183 khung hinh that cua 35 dong tac (TN_LanNe thay LanNe): phat dam vao quan, dung xa dui, dam giap / vo kiem, la bi meo, ho giua hai la; hang dau cua luoi khoa vao pelvis (mep tren nam duoi that lung). Da thu khop SAU, nam ngoai cac tam da khop. Chan cuon la khoi cung: mot bo trong so XG_CUON cho ca cuon.
Bo khop (ban nhap) nam o _nhap/samurai/anh/vat4/py: dump.py -> luoi.npz + dong.npz, train2.py -> canh_train2.npz; lay_thap.py (luoi thap + trong so tu file nay), khop.py + t1.py (sau tam), t2.py (hai tam giua), t3.py (da thu, them ong giap chan trai vao vat can), luoi.py + luoi_vao.py (ghi vao day), kt.py / cuon5.py / saya7.py (do giao that), phim5.py (chup nhanh). Doi quan hoac dong tac thi khop lai roi chay 'trongso'.
Vat: SAM_vat va SAM_cuon_chan (chung anh vat_BC/N/ORM, 2048), SAM_long_thu (anh vat_long_*, co alpha: soi long ve bang numpy, lop nen + 3 lop vo long chong len nhau + mat trai da).
Chay:  python chay.py bo_phan/vat.py            dung het, nuong 2048 (gap doi roi thu nho, ~10 phut), ghi parts/vat.blend va tex/vat_*
       ... trongso [luoi=<npz>] [luoi_long=<npz>] [ra=<thu muc>]   chi uon lai va thay trong so tren parts/vat.blend da nuong (~2 giay, khong dung vao tex); chay lai bao nhieu lan cung duoc
       ... longmoi                 giu SAM_vat va SAM_cuon_chan da nuong, chi dung lai tam long thu + tex/vat_long_* (~15 giay)
Thu:   ... nuong=1024 rang=1 o=.0014            nuong nhanh ~3 phut (o: o luoi ban cao cua tam)
       ... nhanh [chi=tam,vai,long,bau,tui,cuon] [mot=f_l] [thap] [do]   khong nuong, khong luu .blend; do: in so mm dam vao quan va khoang cach toi truc bao kiem o 6 tu the
       ... [nguoi] [them=giap,vu_khi] [chup=goc@the,...] [px=900]   chup vao anh/vat_*
CHU Y: co nhom 'long' thi LUON ghi de tex/vat_long_* theo co long=... (mac dinh 2048), ke ca khi 'nhanh'; 've' chi ve lai bo anh do."""
import sys; sys.argv += [] if "--" in sys.argv else ["--"]
from bo_phan.lamen import *
import vat_lieu as VL, om_nguoi as ON
from bo_phan import lamen as LM; _vl, _ct, _mem, _phu = LM._vl, VL._ct, VL._mem, VL._phu
from mathutils.kdtree import KDTree
AR = sys.argv[sys.argv.index("--") + 1:]; arg = lambda k, d=None: next((a.split("=", 1)[1] for a in AR if a.startswith(k + "=")), d); bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)
NHANH, CO, RANG, CHI, PI = "nhanh" in AR, int(arg("nuong", 2048)), int(arg("rang", 2)), arg("chi") or ("long" if "longmoi" in AR else None), math.pi; lam = lambda k: not CHI or k in CHI.split(",")
CO_LONG = int(arg("long", 2048)); gs = lambda x, w: np.exp(-(np.asarray(x, float) / w) ** 2)
reset()


# ================================================================== 1. khuon: bao loi quanh hong va dui o tung cao do.   goc 0 = truoc mat (-Y), tang ve ben TRAI nhan vat (+X)
ZR = 1.045 - (.545 / 54) * np.arange(61); GO = np.radians(np.arange(0, 360, 2.)); _n2, _t2 = np.stack([np.sin(GO), -np.cos(GO)], 1), np.stack([np.cos(GO), np.sin(GO)], 1); _do = np.degrees(GO); _do = np.where(_do > 180, _do - 360, _do)
def _rai(V, T):
    a, b, c = (V[T[:, i]] for i in range(3)); return np.concatenate([V] + [a + (b - a) * s + (c - a) * t for s, t in ((1 / 3, 1 / 3), (.5, .5), (.5, 0), (0, .5), (.25, .25), (.5, .25), (.25, .5))])


QUAN = {o.name.split(".")[0]: o for o in load_part("chan")}          # quan that neu da co; chua co thi nguoi + 4.5 cm
def _bao_loi():
    N_L = [(_rai(P_, ON._T), None)] + [(_rai(verts(QUAN[t]), np.array([[p.vertices[0], p.vertices[i], p.vertices[i + 1]] for p in QUAN[t].data.polygons for i in range(1, len(p.vertices) - 1)])), 0.) for t in ("SAM_quan", "SAM_che_dui") if t in QUAN]; H = []
    for z in ZR:
        h = np.full(len(GO), -9.)
        for P, d in N_L:
            q = P[(np.abs(P[:, 2] - z) < .011) & (np.abs(P[:, 0]) < (.21 if d is None else .27))]
            if len(q): h = np.maximum(h, (q[:, :2] @ _n2.T).max(0) + (d if d is not None else .013 if "SAM_quan" in QUAN else .013 + .030 * ss(.95, .75, z)))
        H.append(h)
    return np.array(H)
def _gau(A, sg, ax, kin):
    k = int(sg * 3) + 1; w = np.exp(-.5 * (np.arange(-k, k + 1) / sg) ** 2); w /= w.sum(); A = np.moveaxis(A, ax, 0); B = np.pad(A, [(k, k)] + [(0, 0)] * (A.ndim - 1), "wrap" if kin else "edge"); return np.moveaxis(sum(w[i] * B[i:i + len(A)] for i in range(2 * k + 1)), 0, ax)
H0 = _bao_loi()
class Khuon:
    """Mat quanh hong cach bao loi cua quan `xa` met (mang (cao do, goc) hoac so). diem(m, z): diem cach giua truoc mat m met doc vong (duong = sang TRAI nhan vat), phap tuyen; vong(z) chu vi."""
    def __init__(s, xa):
        h = np.maximum.accumulate(H0 + xa, 0); g = h.copy()
        for _ in range(4): g = np.maximum(_gau(_gau(g, 2.5, 0, False), 6, 1, True), h - .0005); g = _gau(_gau(g, 1.2, 0, False), 3, 1, True)
        d = (np.roll(g, -1, 1) - np.roll(g, 1, 1)) / (2 * (GO[1] - GO[0])); C = g[..., None] * _n2 + d[..., None] * _t2; s.C = np.concatenate([C, C[:, :1]], 1); L = np.linalg.norm(np.diff(s.C, axis=1), axis=-1); s.L = np.concatenate([0 * L[:, :1], np.cumsum(L, 1)], 1)
    def vong(s, z): return np.interp(z, ZR[::-1], s.L[::-1, -1])
    def diem(s, m, z, ra=0.):
        m, z, ra = (np.asarray(a, float) for a in np.broadcast_arrays(m, z, ra)); f = np.interp(z, ZR[::-1], np.arange(len(ZR))[::-1]); i = np.minimum(f.astype(int), len(ZR) - 2); f = f - i; M, I, F = m.ravel(), i.ravel(), f.ravel(); ra = ra.ravel()
        def lay(M): P = np.zeros((len(M), 2)); [P.__setitem__(I == k, sum((w * np.stack([np.interp(M[I == k] % s.L[k + e, -1], s.L[k + e], s.C[k + e, :, c]) for c in (0, 1)], 1)) for e, w in ((0, 1 - F[I == k, None]), (1, F[I == k, None])))) for k in np.unique(I)]; return P
        P = lay(M); t = nm(lay(M + .004) - lay(M - .004)); n = np.stack([t[:, 1], -t[:, 0]], 1); return np.concatenate([P + n * ra[:, None], z.ravel()[:, None]], 1).reshape(m.shape + (3,)), np.concatenate([n, 0 * n[:, :1]], 1).reshape(m.shape + (3,))


_loe = ss(1.0, .66, ZR)[:, None]; _hong = gs(np.abs(_do) - 90, 38); doc_vong = lambda m, z0, z: m * K_TAM.vong(z) / K_TAM.vong(z0); K_TAM = Khuon(.008 + _loe * (.020 * _hong + .013 * gs(_do, 45) + .017 * gs(np.abs(_do) - 180, 45)) + .003 * ss(1.0, .90, ZR)[:, None] * gs(_do - 55, 30) + .013 * ss(1.015, .965, ZR)[:, None] * gs(_do + 80, 30)); K_VAI = Khuon(.0025)


# ================================================================== 2. kusazuri
TREN, DUOI = SAM["vat"]["tren"], SAM["vat"]["duoi"]; TREO = .074
VT = dict(f_l=(.005, .146, .005, .149), s_l=(.177, .324, .206, .326), b_l=(.338, .494, .338, .493), b_r=(.506, .662, .507, .662), s_r=(.676, .833, .676, .834), f_r=(.845, .995, .846, .995),
          f_c=(-.079, .079, -.078, .078), b_c=(.421, .579, .426, .574))          # (trai, phai) o mep tren roi mep duoi, tinh bang phan cua ca vong; khe rong giua f_l va s_l la cho tam long thu lo ra. f_c, b_c: tam GIUA truoc / sau, nam duoi mep trong hai tam ke ben
SAU = list(VT)[:6]; GIUA = ("f_c", "b_c"); NGAN = dict(f_c=.034)          # NGAN: tam ngan hon bao nhieu met; duoi_tam: cao do mep duoi
duoi_tam = lambda k: DUOI + NGAN.get(k, 0.)
def mat_tam(k, m=14, n=15):
    a, b, c, d = VT[k]; q = np.linspace(0, 1, m)[:, None]; z = TREN + (duoi_tam(k) - TREN) * q; u = np.linspace(0, 1, n); f = (a + (c - a) * q) * (1 - u) + (b + (d - b) * q) * u
    ra = np.interp(z, [.86, .935, .985, 1.02], [-.0080, -.0078, -.0045, -.0035]) + .0035 * (1 - (2 * u - 1) ** 2) * ss(.97, .90, z) if k in GIUA else 0.; return K_TAM.diem(f * K_TAM.vong(z), np.broadcast_to(z, f.shape), ra)[0]


# Trong so: moi tam mot luoi 7 (doc, t = 0 mep tren .. HT met) x 3 (ngang, s) diem dieu khien, moi diem bon so phan tram cho XG[tam]; giua cac diem noi bang B-spline bac 2 nen luon muot va tong bang 1. Cac so nay do bo khop so tim ra (xem docstring dau tep)
HT = .385
XG = {k: ["pelvis", "thigh_" + k[2]] + ["skirt_%s_%s" % (b, k[2]) for b in dict(f=("f_01", "s_01"), s=("s_01", "b_01" if k[2] == "l" else "f_01"), b=("b_01", "b_02"))[k[0]]] for k in SAU}
XG.update({k: ["pelvis", "skirt_%s_01_l" % k[0], "skirt_%s_01_r" % k[0], "thigh_l", "thigh_r"] for k in GIUA})
LUOI = dict(
    f_l="100 0 0 0 100 0 0 0 100 0 0 0 100 0 0 0 65 19 17 0 21 35 31 14 33 31 17 19 2 64 34 0 0 76 21 3 13 62 13 12 0 77 16 7 0 80 10 10 5 73 12 10 2 79 10 10 1 78 8 13 5 77 7 11 4 79 6 11 5 79 4 12 1 78 9 12 0 80 8 12 1 78 7 14",
    s_l="100 0 0 0 100 0 0 0 100 0 0 0 31 25 44 0 43 32 20 5 55 35 0 10 0 58 42 0 10 56 30 5 30 43 5 23 1 74 20 5 0 78 15 7 5 73 11 12 0 88 9 3 1 88 7 4 2 88 5 5 2 92 6 0 4 90 6 0 5 89 6 0 7 79 14 0 4 87 9 0 3 94 2 0",
    b_l="100 0 0 0 100 0 0 0 100 0 0 0 65 0 35 0 58 7 35 0 55 9 36 0 32 22 46 0 30 25 46 0 34 22 44 0 12 49 35 4 23 44 28 5 36 42 20 2 8 71 3 17 14 63 9 14 24 59 12 5 6 78 0 16 9 65 1 25 10 64 2 24 0 83 0 17 0 89 0 11 0 82 0 18",
    b_r="100 0 0 0 100 0 0 0 100 0 0 0 76 6 19 0 75 5 21 0 75 0 25 0 48 21 31 0 45 21 34 0 39 20 41 0 30 42 21 7 24 42 25 8 11 52 32 6 22 60 4 15 20 63 4 12 11 67 5 18 10 62 1 27 10 70 0 20 6 75 0 19 0 90 0 10 2 81 0 17 1 87 0 12",
    s_r="100 0 0 0 100 0 0 0 100 0 0 0 57 43 0 0 41 43 16 0 20 39 41 0 32 56 12 0 21 52 27 0 5 56 39 0 16 76 5 4 15 66 8 11 6 79 7 8 8 86 1 5 7 84 4 5 3 92 5 0 2 91 3 4 1 91 3 4 1 92 3 5 4 90 2 4 3 90 3 4 2 91 3 4",
    f_r="100 0 0 0 100 0 0 0 100 0 0 0 8 60 30 2 68 9 23 0 93 0 0 7 0 66 21 13 6 48 46 0 52 25 12 11 4 62 14 19 0 71 29 0 24 52 18 6 5 65 23 7 4 71 24 1 8 69 22 1 4 74 18 3 4 76 18 2 4 78 16 2 3 70 22 5 4 72 21 4 4 74 19 3",
    f_c="100 0 0 0 0 100 0 0 0 0 100 0 0 0 0 74 4 7 2 14 93 0 0 1 6 83 6 6 5 0 36 2 25 14 24 87 0 0 5 7 37 11 16 24 12 13 1 30 17 39 56 0 20 18 6 20 21 11 19 29 13 10 22 10 45 28 14 24 7 27 21 23 13 10 33 15 5 25 9 46 9 17 27 5 42 21 24 14 12 30 25 1 23 1 50 14 9 28 3 47 11 30 16 4 39",
    b_c="100 0 0 0 0 100 0 0 0 0 100 0 0 0 0 42 47 0 9 1 52 29 9 6 3 67 8 21 1 3 29 43 7 21 1 33 38 15 12 1 47 6 28 1 19 25 27 3 44 0 46 24 6 3 21 45 2 7 1 45 1 17 29 48 5 23 19 20 1 37 22 13 3 3 58 0 25 16 34 24 0 32 11 13 44 1 24 3 4 68 0 55 1 4 40 0 39 7 10 43 1 26 9 16 49")
if arg("luoi"): _z = np.load(arg("luoi")); LUOI = {k: _z[k] for k in VT}; XG.update({k: [str(x) for x in _z["x_" + k]] for k in VT if "x_" + k in _z})
# Uon tam sau khi nuong (phap tuyen nuong theo tiep tuyen nen anh van dung): tung tam thut ve dui cua no, met, tu mep ngoai toi mep trong (tam hong: truoc toi sau), tang dan tu .04 toi .34 m duoi mep tren
NAN = dict(f=(.001, .007, .015, .024, .032), b=(.006, .013, .021, .029, .033), fc=(.001, .008, .019, .030, .038), bc=(.006, .014, .025, .034, .039), sl=(.001, .004, .006, .007, .007), sr=(.014, .016, .017, .016, .014))


XG_LONG = ["pelvis", "thigh_l", "skirt_s_01_l", "calf_l"]; LUOI_LONG = "100 0 0 0 100 0 0 0 100 0 0 0 100 0 0 0 1 70 30 0 1 80 19 0 55 10 35 0 95 0 5 0 1 47 52 0 1 53 46 0 40 25 35 0 85 5 10 0 2 78 20 0 2 95 3 0 30 45 25 0 65 20 15 0 4 90 6 0 20 65 15 0 28 47 25 0 55 28 17 0 5 91 3 0 15 68 17 0 28 47 25 0 50 33 17 0 11 77 1 11 17 66 17 0 30 45 25 0 50 33 17 0"          # tam long thu: luoi 7 (doc) x 4 (ngang) diem dieu khien
if arg("luoi_long"): _z = np.load(arg("luoi_long")); XG_LONG, LUOI_LONG = [str(x) for x in _z["xuong"]], _z["C"]
def trong_long(yl, sl):
    """Trong so tam long tai (yl 0..1 doc, sl 0..1 ngang)."""
    C = (np.tile([.4, .4, .2, 0.], 28) if LUOI_LONG is None else np.array([int(x) for x in LUOI_LONG.split()], float) if isinstance(LUOI_LONG, str) else np.asarray(LUOI_LONG, float)).reshape(7, 4, -1); C = C / C.sum(-1, keepdims=True); w = np.einsum("vi,vj,ijb->vb", _bspl(yl, 7), _bspl(sl, 4), C); W = np.zeros((len(w), len(BONE))); W[:, [list(BONE).index(x) for x in XG_LONG]] = w; return W


def _bspl(u, n):
    """Co so B-spline bac 2 kep hai dau, n diem dieu khien, u 0..1 -> (len(u), n)."""
    k = np.r_[0, 0, np.linspace(0, 1, n - 1), 1, 1]; u = np.clip(u, 0, 1 - 1e-9); B = np.array([(u >= a) & (u < b) for a, b in zip(k, k[1:])], float).T; c = lambda x, a, b: 0 * x if a == b else (x - a) / (b - a)
    for d in (1, 2): B = np.stack([c(u, k[i], k[i + d]) * B[:, i] + (c(-u, -k[i + d + 1], -k[i + 1])) * B[:, i + 1] for i in range(len(k) - d - 1)], 1)
    return B


def trong_luoi(k, t, s, la=None, cung=.4):
    """Ma tran trong so (n, len(BONE)) cua tam k tai (t, s). la: so thu tu la cua tung dinh: cung = phan keo ve tam la (1: moi la mot khoi cung nhung vien vang hai ben gay bac; 0: gap deu nhu vai)."""
    t, s = np.array(t, float), np.asarray(s, float)
    if la is not None:
        E = (TREN - TREO - duoi_tam(k)) / 4
        for i in range(4): f = la == i; t[f] = (1 - cung) * t[f] + cung * (TREO + E * (i + .5))
    C = np.array([int(x) for x in LUOI[k].split()] if isinstance(LUOI[k], str) else LUOI[k], float).reshape(7, 3, -1); C = C / C.sum(-1, keepdims=True); w = np.einsum("vi,vj,ijb->vb", _bspl(t / HT, 7), _bspl(s, 3), C); W = np.zeros((len(t), len(BONE))); W[:, [list(BONE).index(x) for x in XG[k]]] = w; return W


def trong_quanh(V, K):
    """Trong so cho vai, long nam SAU cac tam (mat K, theo cho dung cua tung dinh quanh hong): dung y trong so cua tam che no, trong khe thi tron tu tam nay sang tam kia, nen vai khong chui ra truoc tam. Tra ve them: do lo ra khoi cac tam (1 trong khe, 0 khi nam sau tam qua 1.5 cm); vec to ngang tu mat K toi dinh."""
    z = V[:, 2]; t, q = TREN - z, ((TREN - z) / (TREN - DUOI)).clip(0, 1); g = np.interp(z, ZR[::-1], np.arange(len(ZR))[::-1]); i = np.minimum(g.astype(int), len(ZR) - 2); g = (g - i)[:, None]; C = K.C[i] * (1 - g[..., None]) + K.C[i + 1] * g[..., None]; L = K.L[i] * (1 - g) + K.L[i + 1] * g
    a, b = C[:, :-1], C[:, 1:] - C[:, :-1]; u = ((V[:, None, :2] - a) * b).sum(-1) / np.maximum((b * b).sum(-1), 1e-12); u = u.clip(0, 1); d = np.linalg.norm(V[:, None, :2] - a - u[..., None] * b, axis=-1).argmin(1); r = np.arange(len(V)); f = (L[r, d] + u[r, d] * (L[r, d + 1] - L[r, d])) / L[:, -1]; ra = V[:, :2] - a[r, d] - u[r, d, None] * b[r, d]
    ks = SAU; W = np.zeros((len(V), len(BONE))); e = [[VT[k][0] * (1 - q) + VT[k][2] * q, VT[k][1] * (1 - q) + VT[k][3] * q] for k in ks]; H = [trong_luoi(k, t.clip(0, HT), ((f - a0) / (b0 - a0)).clip(0, 1)) for k, (a0, b0) in zip(ks, e)]
    H0_, H5 = trong_luoi("f_l", t.clip(0, HT), 0 * f), trong_luoi("f_r", t.clip(0, HT), 0 * f + 1)
    for n in range(6): m = (f >= e[n][0]) & (f < e[n][1]); W[m] = H[n][m]
    for n in range(5): m = (f >= e[n][1]) & (f < e[n + 1][0]); u = ss(0, 1, (f - e[n][1]) / (e[n + 1][0] - e[n][1]))[:, None]; W[m] = (H[n] * (1 - u) + H[n + 1] * u)[m]
    x = f + (f < .5); m = (f < e[0][0]) | (f >= e[5][1]); u = ss(0, 1, (x - e[5][1]) / (1 + e[0][0] - e[5][1]))[:, None]; W[m] = (H5 * (1 - u) + H0_ * u)[m]; return W, ss(.014, 0, np.max([np.minimum(f - a, b - f) for a, b in e], 0)), ra


_dc = lambda o, x: LM._doc(o, x) if x in o.data.attributes else np.zeros(len(o.data.vertices))
def trong_quan(V, n=10):
    """Trong so cua ong quan ngay ben duoi tung dinh (trung binh n diem gan nhat)."""
    o = QUAN["SAM_quan"]; P, W = verts(o), doc_trong_so(o, list(BONE)); F = np.array([[p.vertices[0], p.vertices[i], p.vertices[i + 1]] for p in o.data.polygons for i in range(1, len(p.vertices) - 1)]); P, W = np.concatenate([P, P[F].mean(1)]), np.concatenate([W, W[F].mean(1)]); k = KDTree(len(P)); [k.insert(p, i) for i, p in enumerate(P)]; k.balance(); return np.array([W[[x[1] for x in k.find_n(v, n)]].mean(0) for v in V])


def phan_cua(o):
    """Nhan phan cua tung dinh SAM_vat (theo manh roi): ten tam trong VT, 'vai', 'bau', 'tuivai', 'tuida'."""
    V, la = verts(o), _dc(o, "la_"); E = np.array([e.vertices[:] for e in o.data.edges]); h = np.arange(len(V))
    while True:
        m = h.copy(); np.minimum.at(m, E[:, 0], h[E[:, 1]]); np.minimum.at(m, E[:, 1], h[E[:, 0]]); m = m[m]
        if (m == h).all(): break
        h = m
    N = np.empty(len(V), object)
    for i in np.unique(h):
        f = h == i; c = V[f].mean(0); g = math.degrees(math.atan2(c[0], -c[1])); tam = la[f].max() > 2.5
        N[f] = min(dict(f_l=26, s_l=79, b_l=135, b_r=-133, s_r=-73, f_r=-25, f_c=0, b_c=180).items(), key=lambda x: abs((x[1] - g + 180) % 360 - 180))[0] if tam else "vai" if np.ptp(V[f][:, :2], 0).max() > .15 else "bau" if g > -60 else "tuivai" if g > -115 else "tuida"
    return N


def uon_tam(V, N, t, s):
    """Vi tri moi cua cac dinh sau khi uon tung tam ve phia dui cua no (NAN)."""
    V = V.copy()
    for k in VT:
        f = N == k; d = {"l": 1., "r": -1., "c": 0.}[k[2]]; q = 1 - .52 * np.abs(2 * s[f] - 1) if k in GIUA else s[f] if k in ("s_l", "b_l", "f_r") else 1 - s[f]; m = ss(.04, .34, t[f]) * np.interp(q, np.linspace(0, 1, 5), NAN[k[0] if k[0] != "s" and k[2] != "c" else k[0] + k[2]]); h = np.stack(dict(f=(d * .25 * q, 0 * q + 1), b=(d * .25 * q, 0 * q - 1), s=(0 * q - d, 0 * q))[k[0]], 1); V[f, :2] += nm(h) * m[:, None]
    return V


# Mep tren chui duoi that lung (giap.obi: hai vong z 1.023-1.098, ca hai cung mot bo trong so). R_MEP: ban kinh ngoai moi cua mep tren, moi 15 do tu -180 (0 = truoc mat, + = ben trai), = mat ngoai that lung tru 8 mm nhung khong vao quan.
DAI = dict(pelvis=.605, spine_01=.167, spine_02=.158, spine_03=.07); R_MEP = (.096, .099, .106, .127, .139, .154, .159, .165, .167, .162, .151, .143, .139, .144, .152, .161, .167, .166, .162, .154, .141, .119, .109, .101); LEN_MEP = .014; DAY_TREO = .0012          # DAY_TREO: mat ngoai doan day treo cao hon mat khuon
def vao_dai(V, V0):
    """Nghieng doan day treo (z .971 -> mep tren 1.045) vao duoi that lung va keo mep tren len LEN_MEP; vai lot, quai tui di cung. -> (V moi, m: 0 chan day treo .. 1 mep tren)."""
    V = V.copy(); c = np.array([0, -.02]); g = lambda P: np.degrees(np.arctan2(P[:, 0], -(P[:, 1] - c[1]))); q = K_TAM.diem(np.linspace(0, 1, 721) * K_TAM.vong(TREN), np.full(721, TREN), np.full(721, DAY_TREO))[0]; gq, rq = g(q), np.linalg.norm(q[:, :2] - c, axis=1); A = np.arange(-180, 181, 15.); nay = np.array([rq[np.abs((gq - a + 180) % 360 - 180) < 7].max() for a in A])
    m = np.clip((V0[:, 2] - (TREN - TREO)) / TREO, 0, 1); d = np.interp(g(V0), A, np.minimum(np.r_[R_MEP, R_MEP[0]] - nay, 0)) * m; h = V0[:, :2] - c; V[:, :2] += h / np.linalg.norm(h, axis=1)[:, None] * d[:, None]; V[:, 2] += LEN_MEP * m; return V, m
def _theo_dai(W, m):
    """Tron sang trong so cua that lung o sat mep tren, de lung cui / vuon thi khong ho khe giua that lung va tam."""
    u = ss(.55, .95, m)[:, None]; D = np.zeros((1, W.shape[1]))
    for b, w in DAI.items(): D[0, list(BONE).index(b)] = w
    return W * (1 - u) + D * u


def _goc(o):
    """Vi tri dinh truoc khi uon (ghi lai lan dau vao thuoc tinh goc_)."""
    if "goc_" not in o.data.attributes: V = verts(o); o.data.attributes.new("goc_", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", V.astype(F4).ravel()); return V
    a = np.empty(len(o.data.vertices) * 3, F4); o.data.attributes["goc_"].data.foreach_get("vector", a); return a.reshape(-1, 3).astype(float)
def _dat(o, V): o.data.vertices.foreach_set("co", V.astype(F4).ravel()); o.data.update()


def lot_theo_ngoai(o, N, W):
    """Tam giua phia truoc: moi dinh lop lot (mat quay vao trong) lay dung trong so cua diem gan nhat tren lop ngoai. Lop ngoai cung theo tung la con lop lot gap deu, nen de rieng thi luc thu, ngoi lot chui ra truoc la toi 15 mm."""
    V = verts(o); T = np.array([[p.vertices[0], p.vertices[i], p.vertices[i + 1]] for p in o.data.polygons for i in range(1, len(p.vertices) - 1)]); n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    for k in ("f_c",):          # tam sau de nguyen: gap it hon, lam kieu nay lai ho them
        h = -1. if k[0] == "f" else 1.; f = (N[T] == k).all(1); ng, tr = f & (n[:, 1] * h > .3), f & (n[:, 1] * h < -.3); A = T[ng]; lot = np.setdiff1d(T[tr], A); c = V[A]
        for i in lot:          # diem gan nhat theo hinh chieu truoc sau: toa do trong tam giac (x, z)
            p = V[i]; a, b, d = c[:, 0][:, [0, 2]], c[:, 1][:, [0, 2]], c[:, 2][:, [0, 2]]; q = p[[0, 2]]; D = (b[:, 0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (d[:, 0] - a[:, 0]); D = np.where(np.abs(D) < 1e-12, 1e-12, D)
            u = ((q[0] - a[:, 0]) * (d[:, 1] - a[:, 1]) - (q[1] - a[:, 1]) * (d[:, 0] - a[:, 0])) / D; v = ((b[:, 0] - a[:, 0]) * (q[1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[0] - a[:, 0])) / D; w = np.stack([1 - u - v, u, v], 1).clip(0, 1); w /= w.sum(1)[:, None]; r = np.linalg.norm((w[..., None] * c).sum(1) - p, axis=1); j = r.argmin(); W[i] = w[j] @ W[A[j]]
        print("lot %s: %d dinh theo lop ngoai" % (k, len(lot)), flush=True)
    return W


def gan_het(o, long=None):
    """Uon tam va gan trong so cho SAM_vat (da nuong) va tam long. Goi lai tren ban da luu cung duoc: vi tri truoc khi uon giu trong thuoc tinh 'goc_'."""
    ten = list(BONE); ix = ten.index
    V0 = _goc(o); _dat(o, V0)
    N = phan_cua(o); t, s, la = (_dc(o, x) for x in ("t_", "s_", "la_")); V, m = vao_dai(uon_tam(V0, N, t, s), V0); _dat(o, V); W = np.zeros((len(V), len(ten))); z = V0[:, 2]
    for k in VT: f = N == k; W[f] = trong_luoi(k, t[f], s[f], la[f])
    W = lot_theo_ngoai(o, N, W)
    f = N == "vai"; W[f] = trong_quanh(V0[f], K_VAI)[0]
    f = N == "bau"; b, p = ss(.990, 1.006, z[f]), ss(1.022, 1.042, z[f]); W[f] = .80 * (1 - p)[:, None] * trong_luoi("f_r", [.145], [(1 - .118 / K_TAM.vong(.93) - VT["f_r"][0]) / (VT["f_r"][1] - VT["f_r"][0])]); W[f, ix("rope_02")] = (1 - b) * .20; W[f, ix("rope_01")] = b * (1 - p) * .20; W[f, ix("pelvis")] += p          # bau nam tren tam truoc phai: di theo tam (80 %), dua them theo day (20 %)
    for n, w in (("tuivai", (trong_luoi("s_r", [.080], [.06]) + trong_luoi("b_r", [.080], [.94])) / 2), ("tuida", trong_luoi("b_r", [.080], [.49]))): f = N == n; p = ss(1.004, 1.040, z[f])[:, None]; W[f] = (1 - p) * w; W[f, ix("pelvis")] += p[:, 0]          # tui nam tren tam nao thi di theo mep tren cua tam do
    ghi_trong_so(o, ten, _theo_dai(W, m))
    if long: V = verts(long); ghi_trong_so(long, ten, _theo_dai(trong_long(_dc(long, "yl_"), _dc(long, "sl_")), np.clip(1 - (1.055 - V[:, 2]) / TREO, 0, 1)))


def trang_xanh(ten="DinhTrang", sang=1.):
    """Dinh trang thiec cu anh xanh nhat: diem sang tren cac la duoi."""
    n = Nut(ten); c, q = _ct(n); g = VL._gx(sang); a, b = n.noise(45, 5, .65, .4), n.noise(260, 4, .65); m = n.mix(g("#7F959C"), g("#C9D6D6"), n.ramp(n.mix(a, b, .4), (.34, 0), (.62, 1))); m = n.mix(m, g("#F0F3EC"), VL._nh(n, c, .7)); m = n.mix(m, srgb("#3A3A34"), VL._nh(n, n.ramp(n.noise(70, 6, .74, .7), (.54, 0), (.70, 1)), .55)); m = n.mix(m, srgb("#0E1013"), VL._nh(n, n.ramp(q, (.06, 0), (.7, 1)), .85))
    return n.xong(m, n.mix(.34, .62, b), n.mix(.75, .2, n.ramp(q, (.1, 0), (.7, 1))), b, .2, .0008)


def sung(ten="Sung", a="#2C1E14", b="#7C5C3C", c="#C7A878"):
    """Sung / xuong mai bong: then cai day da, hat chan day."""
    n = Nut(ten); e, q = _ct(n); w = n.noise(40, 5, .6, .8, (1, 1, .2)); m = n.mix(srgb(a), srgb(b), n.ramp(w, (.34, 0), (.66, 1))); m = n.mix(m, srgb(c), VL._nh(n, n.ramp(w, (.52, 0), (.75, 1)), .6)); m = n.mix(m, srgb(c), VL._nh(n, e, .5)); m = n.mix(m, srgb("#0D0805"), VL._nh(n, q, .8)); return n.xong(m, n.mix(.28, .5, w), 0., w, .15, .0006)


def da_tron(ten="DaTron", a="#2A1A11", b="#5C3E28"):
    """Day da mem nho: khong van nut to nhu da(), chi loang mau va mon mep."""
    n = Nut(ten); e, q = _ct(n); w, f = n.noise(60, 5, .6, .5), n.noise(420, 4, .7); m = n.mix(srgb(a), srgb(b), n.ramp(n.mix(w, f, .35), (.32, 0), (.66, 1))); m = n.mix(m, srgb("#93704C"), VL._nh(n, e, .55)); m = n.mix(m, srgb("#0E0805"), VL._nh(n, q, .8)); return n.xong(m, n.mix(.55, .80, f), 0., n.mix(w, f, .5), .30, .0005)


def _ria(n, c, q, sang=1.):
    """Vien tam thay cho vang cua lamen: tung doan dai la day bo mau xuong ban, doan con lai da bong ra, chi con sat mon toi."""
    a, b = n.noise(30, 6, .68, .5), n.noise(190, 4, .65); g = n.ramp(n.mix(n.noise(6.5, 2, .5, .3), a, .22), (.475, 0), (.515, 1)); x = n.mix(srgb("#5F5745"), srgb("#8C8370"), n.ramp(a, (.34, 0), (.58, 1))); x = n.mix(x, srgb("#A79E88"), VL._nh(n, c, .45)); x = n.mix(x, srgb("#3B3226"), VL._nh(n, n.ramp(n.mix(a, b, .4), (.54, 0), (.68, 1)), .75)); t = n.mix(srgb("#242324"), srgb("#4A4744"), n.ramp(n.mix(a, b, .5), (.38, 0), (.62, 1))); t = n.mix(t, srgb("#6E6A64"), VL._nh(n, c, .55)); m = n.mix(x, t, g)
    k = n.ramp(q, (.06, 0), (.7, 1)); return n.mix(m, srgb("#0E0B09"), VL._nh(n, k, .85)), n.mix(n.ramp(b, (.3, .66), (.7, .88)), n.ramp(b, (.3, .42), (.7, .62)), g), n.mix(0., .55, g)


def son_vat(ten, mau, mon_):
    """son() cua lamen nhung cho son bong tro ra sat SAM (khong phai sat trang)."""
    m = son(ten, mau, mon_); dich = {"#A39D93": "#5C5954", "#5B3A28": "#42301F", "#33211A": "#241A14", "#4A3226": "#33271F"}
    for x in m.node_tree.nodes:
        if x.type == "VALTORGB":          # son cu, phu bui: bot bong (.27..46 -> .42..62), khong loe trang duoi den
            for e in x.color_ramp.elements:
                for a, b in ((.27, .42), (.46, .62)):
                    if np.allclose(e.color[:3], a, atol=1e-4): e.color = (b, b, b, 1)
        for i in x.inputs:
            if i.type == "RGBA" and not i.is_linked:
                for a, b in dich.items():
                    if np.allclose(np.array(i.default_value)[:3], srgb(a), atol=2e-3): i.default_value = (*srgb(b), 1)
    return m
LM._vang = _ria          # son() doc ham nay cho thuoc tinh 'vang_': chi doi trong lan chay cua vat.py
def khuyet_tam(k, s):
    """Duong khuyet mep duoi cua tung tam (met): bo tron deu, them hai cho vo lon: goc ngoai tam sau phai bi me, dau la cuoi tam truoc phai (phia ngoai) da gay mat."""
    s = np.asarray(s, float); c = .024 * np.abs(2 * s - 1) ** 2.6 if k[0] == "f" else .010 * np.abs(2 * s - 1) ** 4
    if k == "b_r": c = np.maximum(c, .047 * ss(.715, .955, s + .016 * np.sin(s * 47) + .008 * np.sin(s * 121 + 1)))
    if k == "f_r": c = np.maximum(c, .061 * ss(.315, .150, s + .012 * np.sin(s * 53 + 1) + .006 * np.sin(s * 140)))
    return c
VO = dict(b_r=(.715, 1.0), f_r=(.0, .33))          # khoang s cua cho vo
MON_LON = dict(f_l=((.30, .205, .026), (.9, .33, .018)), s_l=((.75, .15, .022),), b_l=((.22, .27, .030), (.80, .12, .016)), b_r=((.35, .18, .022), (.86, .30, .030)), s_r=((.25, .30, .028), (.7, .13, .016)), f_r=((.62, .28, .030), (.15, .24, .022)), f_c=((.70, .21, .024),), b_c=((.28, .30, .028),))          # vet mon lon cua tung tam: (s, met duoi mep tren, ban kinh)


RV = __import__("inspect").signature(tam_la).parameters["rong_vien"].default          # be rong vien vang cua thu vien: de tinh dung cho cac cap day
TG = dict(f_c=600, b_c=620)          # ngan sach ban thap cua tam giua; sau tam kia 705
def tam_kusazuri(k, i):
    """Mot tam: la son den mon ra sat, cap day xanh bac thua va to, vien xuong ban / sat mon, dinh thiec xin tren la cuoi, ba day da treo cai then sung phia tren."""
    X = mat_tam(k); ten = "Vat_" + k; M = LM._Mat(X); cut = lambda s: khuyet_tam(k, s); hi, lo = tam_la(ten, X, 4, buoc=.040, rong_chi=.0095, doi=1, treo=TREO, len_chi=.037, cat_duoi=cut, mau_son="#15161A", mau_chi="#2C4A69", mau_chi_sang="#587F98", mep_la=False, mon_=.62, seed=11 + 7 * i, tam_giac=TG.get(k, 705), o_luoi=float(arg("o", .0011)))
    T, SON = _vl(trang_xanh, sang=.45), _vl(son_vat, "#15161A", .62); s = np.linspace(0, 1, 400); f = (s >= VO[k][0]) & (s <= VO[k][1]) if k in VO else s < -1; gay = M(s[f], M.H - cut(s[f]), .002) if f.any() else None; R = np.random.default_rng(i + 40)
    for q in hi:
        V = verts(q); dat = ss(.86, .665, V[:, 2] + .10 * fbm(V, 9, 3, seed=i)) * (.35 + .9 * ss(-.15, .25, fbm(V, 26, 4, seed=i + 3)))          # bun dat day dan xuong mep duoi
        if "_Dinh" in q.name or "_Cham" in q.name: q.data.materials.clear(); q.data.materials.append(T)
        if q.name.startswith(ten + "_la_"):
            doc = lambda t: (lambda c: (q.data.color_attributes[t].data.foreach_get("color", c), c.reshape(-1, 4)[:, 0].astype(float))[1])(np.empty(len(V) * 4, F4)); vg, su = doc("vang_"), doc("sut_") * .55; paint(q, "ban_", np.maximum(doc("ban_"), .62 * dat).clip(0, 1))
            for s0, y0, r in MON_LON[k]: d = np.linalg.norm(V - M(np.array([s0]), np.array([y0]), .002)[0], axis=1) / r + 1.5 * fbm(V, 46, 4, seed=i + 9); su = np.maximum(su, .80 * ss(1.15, .45, d))
            if gay is not None: kd = KDTree(len(gay)); [kd.insert(p, j) for j, p in enumerate(gay)]; kd.balance(); d = np.array([kd.find(p)[2] for p in V]) + .004 * fbm(V, 60, 3, seed=5); vg = vg * ss(.010, .013, d); su = np.maximum(su, .9 * ss(.016, .005, d))          # mep gay: mat vien, tro sat
            paint(q, "vang_", vg); paint(q, "sut_", su); q.data.materials.clear(); q.data.materials.append(SON)
        if q.name.startswith(ten + "_chi"):          # sac day: moi cap mot sac xanh bac, vai cap phai gan trang hoac toi; day treo sat that lung toi
            a = q.data.color_attributes["tong_"]; c = np.empty(len(a.data) * 4, F4); a.data.foreach_get("color", c); c = c.reshape(-1, 4); F = np.empty(len(q.data.loops), np.int32); q.data.loops.foreach_get("vertex_index", F); F = F.reshape(len(q.data.polygons), -1); k_ = np.zeros(len(c) + 1, int); np.add.at(k_, F.min(1) + 1, 1); np.add.at(k_, F.max(1) + 1, -1); dau = np.r_[np.nonzero(np.cumsum(k_)[:-1] == 0)[0], len(c)]; z = V[:, 2]; treo = np.zeros(len(c), bool)          # dau: dinh dau cua tung soi day
            for u, v in zip(dau[:-1], dau[1:]):
                if z[u:v].max() > TREN - TREO + .025: c[u:v, :3] = R.choice([.05, .2, .35, .6]); treo[u:v] = True
                else: c[u:v, :3] = R.choice([.34, .46, .56, .70]) + R.uniform(-.05, .05)
            a.data.foreach_set("color", c.ravel()); paint(q, "ban_", .75 * dat.clip(0, 1)); q.data.materials.append(_vl(LM.chi, "#121B27", "#26394E", .15)); q.data.polygons.foreach_set("material_index", treo[F[:, 0]].astype(np.int32))
        elif q.name.startswith(ten + "_nen"): q.data.materials.clear(); q.data.materials.append(_vl(LM.chi, "#0F161F", "#1A2838", .1))
    D, S_ = _vl(da_tron, "#1E140D", "#43301F"), _vl(sung, "#1A130D", "#463625", "#6B5C47")
    for j, s0 in enumerate((.17, .5, .83)):          # day da treo: hai soi chum, chui vao la dau, mot then sung cai ngang
        for e in (-1, 1): q = np.linspace(0, 1, 40); s = s0 + e * (.0042 + .0016 * np.sin(q * PI)) / M.W; y = q * (TREO + .0165); z = .0026 + .0012 * np.sin(PI * q) + .0016 * ss(TREO - .004, TREO, y) - .0022 * ss(.96, 1., q); P, N = M(s, y, z, True); hi.append(LM._det_cao(ten + "_da%d%d" % (j, e), P, N, .0062, .0019, D, .5))
        C, N = M(np.array([s0]), np.array([TREO - .016]), np.array([.0050]), True); t = nm(M(s0 + .01, TREO) - M(s0 - .01, TREO)); R = np.stack([t, np.cross(N[0], t), N[0]], 1); o = ellipsoid(ten + "_then%d" % j, C[0], (.0100, .0031, .0030), rot=R, seg=40); bom_uv(unwrap(o)); mon(o, nho=1.5, to=4.); o.data.materials.append(S_); hi.append(o)
        for e in (-.0035, .0035): a = np.linspace(-.6, PI + .6, 16); P = C[0] + t * e + R[:, 1] * (.0039 * np.cos(a))[:, None] + R[:, 2] * (.0036 * np.sin(a))[:, None]; hi.append(tube(ten + "_v", P, .0009, 8)); bom_uv(hi[-1]); mon(hi[-1]); hi[-1].data.materials.append(D)
    return hi, rigid(lo, "pelvis")


# ================================================================== 3. vai do lot sau khe
def vai_lot():
    Z0, Z1 = 1.036, .935; m, n = 120, 1500; z = np.linspace(Z0, Z1, m)[:, None]; u = np.linspace(0, 1, n, False)[None]; q = (Z0 - z) / (Z0 - Z1); g = u * 2 * PI; nep = .0012 * np.sin(g * 46 + 1.3 * np.sin(g * 5) + .8 * np.sin(q * 3)) * (.35 + .65 * q) + .0006 * np.sin(g * 17 + 2)
    P, N = K_VAI.diem(u * K_VAI.vong(z), np.broadcast_to(z, (m, n)), .0012 + nep); P = P + N * (.0009 * ss(.90, .915, q) * ss(1., .985, q))[..., None]; X = np.concatenate([P, P[:, :1]], 1); hi = grid("VaiLot_high", X); hi.data.flip_normals() if (np.array(hi.data.polygons[0].normal) @ N[0, 0]) < 0 else None
    V = verts(hi); gg = np.linspace(0, 1, n + 1); ve_uv(hi, np.tile(gg * K_VAI.vong(1.0), m), V[:, 2]); ve_nep(hi, (np.concatenate([nep, nep[:, :1]], 1) / .0015).ravel()); d = np.repeat((Z0 - z[:, 0]) * 1., n + 1) - (Z0 - Z1) * .905; _, c = khau(d, np.tile(gg * K_VAI.vong(1.0), m), .006, .6, .0009); paint(hi, "chi_", c); mon(hi); hi.data.materials.append(VL._vai("VaiDoLot", "#240C0D", "#571B1D", "#84403A", 0, .0010, .5, .22, 0., None, .55, nhat=.35, chi=("#3A1414", "#8C4438")))
    k = 60; u = np.linspace(0, 1, k + 1)[None]; z = np.array([Z0, .985, Z1 + .0005, Z1, .950])[:, None]; r = np.array([.0014, .0016, .0022, -.0002, -.0012])[:, None]; P = K_VAI.diem(u * K_VAI.vong(z), np.broadcast_to(z, (5, k + 1)), np.broadcast_to(r, (5, k + 1)))[0]; P[:, -1] = P[:, 0]; lo = vo("VaiLot", P, None, kin=False, nap=False); LM._quay(lo, P[:3].reshape(-1, 3), K_VAI.diem(u * K_VAI.vong(z), np.broadcast_to(z, (5, k + 1)))[1][:3].reshape(-1, 3)); b = bmesh.new(); b.from_mesh(lo.data); b.verts.ensure_lookup_table(); cot = [i for i in range(k + 1) if min(abs((i / k + .5) % 1 - .5), abs(i / k - .5)) < .060]; bmesh.ops.delete(b, geom=[b.verts[h * (k + 1) + i] for h in range(5) for i in cot], context="VERTS"); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-5); b.to_mesh(lo.data); b.free(); return [hi], rigid(lo, "pelvis")          # doan sau hai tam giua khong ai thay, lai hay choc qua tam: bo


# ================================================================== 4. long thu: hinh tam, anh soi long, cac lop vo
L_LONG, M_LONG, RONG_LONG = .590, .050, .540          # dai tam long, le trong suot quanh mep, be ngang o anh (met)
RA_LONG = lambda q: .030 * ss(.06, .30, q)          # mep truoc lan them 6 cm len mat truoc dui trai (truc lui 3, nua be ngang them 3), mep sau giu cho
def mep_long(y):
    """Mep trai (truoc), phai (sau) (met, so voi truc tam) cua tam long o cach mep tren y met: hep trong dai lung, xoe ra nhu da chan thu, mep luon khong deu."""
    q = np.asarray(y, float) / L_LONG; w = np.interp(q, [-.1, 0, .12, .28, .46, .66, .84, 1., 1.1], [.050, .052, .066, .106, .144, .168, .172, .160, .150]); d = RA_LONG(q); return -(w + d) * (1 + .07 * np.sin(q * 7 + 1) + .035 * np.sin(q * 23) + .020 * np.sin(q * 51)) + .006, (w + d) * (1 + .05 * np.sin(q * 6 + 3.) + .04 * np.sin(q * 19 + 2) + .020 * np.sin(q * 57 + 1)) + .004
def day_long(a):
    """Mep duoi lom chom: vat nhon DAI o phia TRUOC NGOAI dui, mot cho khuyet, vat sau ngan, ket thuc tren kheo goi (khong vuong ong giap khi gap goi), hai goc vat len."""
    a = np.asarray(a, float); return L_LONG - .066 + .066 * gs(a + .088, .046) + .030 * gs(a - .012, .030) - .016 * gs(a + .030, .022) - .046 * ss(.030, .130, a) + .018 * gs(a - .118, .026) - .060 * ss(.150, .215, np.abs(a)) + .006 * np.sin(a * 92 + 2) + .005 * np.sin(a * 211) + .004 * np.sin(a * 330 + 1)
def truc_long(y): return .238 + .152 * ss(-.02, L_LONG * 1.02, np.asarray(y, float)) - RA_LONG(np.asarray(y, float) / L_LONG)          # truc tam cach giua truoc mat bao nhieu met doc vong: hong trai, chech dan ra sau
def nep_long(a, y):
    """Ba nep ro dai chay doc, sau dan ve phia gau: -1 (day nep) .. 1 (song nep), song nhon day rong nhu da treo."""
    f = np.cos(2 * PI * (np.asarray(a, float) + .012 * np.sin(y * 6 + 1) + .035 * (y - .3)) / .138); return f + .22 * (2 * f * f - 1) - .1
HT_LONG = L_LONG * .965 + .02; z_long = lambda y: 1.042 - np.asarray(y, float) * .965


def mat_long(a, y, ra=0.):
    """Diem cua tam long o NGOAI cac tam kusazuri, TRONG vo kiem: cach mat khuon tam 1.45 cm (la giap day ~6 mm), ep mong lai duoi that lung, ne truc bao kiem it nhat 2.05 cm, duoi co vai nep doc. ra: cao hon mat da bao nhieu."""
    a, y, ra = (np.array(q, float) for q in np.broadcast_arrays(a, y, ra)); z = z_long(y); m_ = truc_long(y) + a; P, N = K_TAM.diem(m_, z); c = np.array([0, -.02]); h = P[..., :2] - c; r = np.linalg.norm(h, axis=-1); g = np.degrees(np.arctan2(h[..., 0], -h[..., 1])); A = np.arange(-180, 181, 15.)
    q = K_TAM.diem(np.linspace(0, 1, 721) * K_TAM.vong(TREN), np.full(721, TREN), np.full(721, DAY_TREO))[0]; gq, rq = np.degrees(np.arctan2(q[:, 0], -(q[:, 1] - c[1]))), np.linalg.norm(q[:, :2] - c, axis=1); nay = np.array([rq[np.abs((gq - e + 180) % 360 - 180) < 7].max() for e in A]); m = np.clip((z - (TREN - TREO)) / TREO, 0, 1); d = np.interp(g, A, np.minimum(np.r_[R_MEP, R_MEP[0]] - nay, 0)) * m
    nen = np.interp(z, [.90, .965, .985, 1.012, 1.045], [.0145, .0145, .0125, .0070, .0030]) + (.0035 * ss(.10, .25, y) + .0075 * ss(.37, .47, y)) * nep_long(a, y) + .003 * ss(.35, .6, y); day = ra * np.interp(z, [.90, .97, 1.01, 1.03], [1., .75, .50, .28]); X = P + N * (nen + day)[..., None]; X[..., :2] += h / r[..., None] * d[..., None]; X[..., 2] += LEN_MEP * m * .6
    a0 = .02; P0, N0 = K_TAM.diem(truc_long(y) + a0, z); bet = ss(.10, .42, y) * np.where(a > a0, .34, .16); X[..., :2] += (N0 * ((N0 * (P0 - P)).sum(-1))[..., None])[..., :2] * bet[..., None]          # bet: keo ve mat phang tiep xuc, tam da bet chu khong om tron dui nhu bao nhoi
    S = SAM["saya"]; q = X - S["mieng"]; l = np.clip(q @ S["huong"], 0, S["dai"]); e = np.linalg.norm(q - l[..., None] * S["huong"], axis=-1); lun = np.maximum(.0205 + .25 * ra - e, 0); X = X - N * np.minimum(lun, .022)[..., None]; return X, N


def _dom(a, y, R):
    """Vet dom (rosette) cua long: (do vang 0..1, do toi 0..1) tai diem (a, y) met."""
    G = []
    for j in range(-1, 14):
        for i in range(-6, 7): G.append(((i + .5 * (j % 2) + R.uniform(-.38, .38)) * .047, (j + R.uniform(-.36, .36)) * .049, R.choice([.0095, .0140, .0185, .0225]) * R.uniform(.9, 1.15), R.uniform(0, 6.28), R.uniform(.15, .60), R.uniform(-.45, .45), R.uniform(.62, 1.15)))
    v, t = np.zeros(len(a)), np.zeros(len(a)); q = np.stack([a, y, 0 * a], 1); lx, ly = .011 * fbm(q, 50, 2, seed=3), .011 * fbm(q, 50, 2, seed=4)
    for x0, y0, r, g, m, xi, det in G:
        x, z = a + lx - x0, y + ly - y0; x, z = (x * math.cos(xi) + z * math.sin(xi)) / det, (z * math.cos(xi) - x * math.sin(xi)) * .86; d = np.hypot(x, z) / r; f = np.nonzero(d < 1.9)[0]
        if len(f): th = np.arctan2(z[f], x[f]); ho = ss(-.55, -.15, np.cos(th - g) + .35 * np.cos(3 * th + g)); v[f] = np.maximum(v[f], m * ss(.92, .55, d[f])); t[f] = np.maximum(t[f], (.35 + .65 * ho) * gs(d[f] - 1.02, .30) + .35 * gs(d[f], .22))
    return v, t


def ve_long():
    """Ve bo anh vat_long_BC (co alpha), _N, _ORM: bon o (long nen + ba lop vo long thua dan) va mat trai da thuoc. Moi soi long la mot net cong, soi phia tren de len soi phia duoi, chum lai o dau. Tra ve vi tri cac o: {ten: (u0, v0, met -> uv, xoay)}."""
    S = CO_LONG; k2 = 2; sc = S / (3 * RONG_LONG + .004); lon = (int(RONG_LONG * sc), int((L_LONG + 2 * M_LONG) * sc)); R = np.random.default_rng(21); BC, CA, NN, OR = np.zeros((S, S, 3), F4), np.zeros((S, S), F4), np.zeros((S, S, 3), F4), np.zeros((S, S, 3), F4); NN[:] = (.5, .5, 1); OR[:] = (1, .8, 0); O_ = {}
    nau, toi, dom, kem = (hx(c) for c in ("#5E3521", "#241710", "#855335", "#B8A98A")); W, H = lon[0] * k2, lon[1] * k2; s2 = sc * k2; a0, y0 = -RONG_LONG / 2, -M_LONG
    def soi(so, t0, dai, be, hat, lot, xoan=.02):
        """Mot o: so soi, chi ve doan t0..1 cua soi, dai (met), be (diem anh), xoan: phan soi dai uon cong."""
        C, A, Z, T_ = np.zeros((H, W, 3), F4), np.zeros((H, W), bool), np.zeros((H, W), F4), np.zeros((H, W), F4); r = np.random.default_rng(hat); a, y = r.uniform(a0, -a0, so * 2), r.uniform(-M_LONG, L_LONG, so * 2); l, p = mep_long(y); g = (a > l) & (a < p) & (y < day_long(a)); a, y = a[g][:so], y[g][:so]; i = np.argsort(-y); a, y = a[i], y[i]; n = len(a); l, p = mep_long(y); q = np.stack([a, y, 0 * a], 1)
        o = .0085; cx, cy = np.round(a / o + .3 * r.normal(size=n)) * o, np.round(y / o + .3 * r.normal(size=n)) * o; h1 = np.sin(cx * 9137 + cy * 5231) * 437.5; h1 -= np.floor(h1); h2 = np.sin(cx * 3931 + cy * 7919) * 917.3; h2 -= np.floor(h2)          # chum long
        g = .55 * fbm(q, 9, 3, seed=5) + .75 * (h1 - .5) + .22 * r.normal(size=n) + .55 * ss(.030, 0, a - l) * 1. - .55 * ss(.030, 0, p - a); mep = np.minimum(day_long(a) - y, np.minimum(a - l, p - a) + .008 + .034 * ss(.46, .24, y + .03 * np.sin(a * 60 + y * 31))); xa = ss(.060, 0., mep); xe = ss(.024, .006, mep + .014 * (h2 - .5)) * (h1 > .15); w_ = r.uniform(size=n) < xoan * (1 + 2.5 * xa); d = dai * r.uniform(.72, 1.15, n) * (1 + .55 * xa) * (.8 + .4 * h2) * np.where(w_, 1.55, 1.) * (1 + .95 * ss(.050, .006, day_long(a) - y) * ss(.25, .95, h2)); quan = (h1 - .5) * 1.0 + .62 * r.normal(size=n) + xa * np.sign(h2 - .5) * .6 + w_ * np.sign(h2 - .45) * r.uniform(1.8, 3.6, n); keo = np.where(w_, .1, .32)          # w_: soi dai uon thanh moc cau; xa: gan mep; xe: dien xo bac 2-3 cm, lo cho tung chum
        u = np.linspace(0, 1, 40); hg = g[:, None] + quan[:, None] * u ** 1.4; DX, DY = ((np.cumsum(f(hg), 1) - f(hg[:, :1])) / 39 * d[:, None] + (keo * e_)[:, None] * u for f, e_ in ((lambda h: -np.sin(h), cx - a), (np.cos, cy - y))); v, t = _dom(a + DX[:, 27], y + DY[:, 27], np.random.default_rng(77)); den = np.clip(.30 + .34 * ss(.1, -.8, nep_long(a, y)) * ss(.08, .30, y) + .30 * ss(.060, .02, mep) + .55 * ss(-.05, .25, fbm(q, 7, 3, seed=9)) + .45 * ss(.16, .0, y), 0, 1); c = nau[None] * (1 - den[:, None] * .80) + toi[None] * den[:, None] * .80; c = c * (1 - .84 * v[:, None]) + dom * 1.05 * v[:, None] * .84; c = c * (1 - .94 * t[:, None]) + toi * .55 * t[:, None] * .94; m_ = r.normal(size=n); c = c * (1 + .13 * m_)[:, None]; vg = w_ * (1 - .5 * t); c = c * (1 - .55 * vg[:, None]) + dom * 1.1 * .55 * vg[:, None]; c = c * (1 - .62 * xe[:, None]) + kem * .80 * .62 * xe[:, None]; kk = np.maximum(.08 + .30 * xa + .30 * vg, .96 * xe)[:, None].clip(0, .96); kx = np.maximum(xa * .35, xe)[:, None]; ct = c * (1 - kk) + (dom * (1 - kx) + kem * (1 + .08 * r.normal(size=n))[:, None] * kx) * kk          # mau than soi, mau dau soi
        buoc = max(int(dai * 1.5 * s2 * 1.25), 24); tt = np.linspace(t0, 1, buoc)[None]; nb = np.arange(-be, be + 1)
        for b in range(0, n, 4000):
            s = slice(b, b + 4000); N1 = len(a[s]); t = np.broadcast_to(tt, (N1, buoc)); X, Y = (o_[s, None] + np.stack([np.interp(tt[0], u, z) for z in D_[s]]) for o_, D_ in ((a, DX), (y, DY))); r_ = (be + .4) * (1 - .88 * t ** 1.6) + .30; dx, dy = np.gradient(X, axis=1), np.gradient(Y, axis=1); e = np.hypot(dx, dy) + 1e-12; nx, ny = -dy / e, dx / e
            px, py = (X - a0) * s2, (Y - y0) * s2; w = nb[None, None]; QX, QY = np.round(px[..., None] + nx[..., None] * w).astype(int), np.round(py[..., None] + ny[..., None] * w).astype(int); ok = (np.abs(w) <= r_[..., None]) & (QX >= 0) & (QX < W) & (QY >= 0) & (QY < H); sg = np.clip(.42 + .75 * t ** .7, 0, 1.08)[..., None] * (1 - .30 * (w / (r_[..., None] + .6)) ** 2); co = (c[s, None] * (1 - t[..., None] ** 1.6) + ct[s, None] * t[..., None] ** 1.6); I, J = QY[ok], QX[ok]
            C[I, J] = (co[:, :, None] * sg[..., None])[ok]; A[I, J] = True; Z[I, J] = (np.broadcast_to(t[..., None], ok.shape) * .7 + .5 * np.sqrt(np.maximum(1 - (w / (r_[..., None] + .6)) ** 2, 0)))[ok]; T_[I, J] = np.broadcast_to(t[..., None], ok.shape)[ok]
        if lot: gy, gx = (np.mgrid[0:H, 0:W] + .5) / s2; ga, gy = gx + a0, gy + y0; l, p = mep_long(gy); tr = (ga > l + .002) & (ga < p - .002) & (gy < day_long(ga) - .002) & ~A; C[tr] = toi * .45; A |= tr
        nho = lambda M: M.reshape(H // k2, k2, W // k2, k2, -1).mean((1, 3)); al = nho(A.astype(F4))[..., 0]; cc = nho(C * A[..., None]) / np.maximum(al, 1e-3)[..., None]; z = nho(Z)[..., 0]; t = nho(T_)[..., 0]; z = _gau(_gau(z, .7, 0, False), .7, 1, False); gy, gx = np.gradient(z); nn = nm(np.stack([-gx * 1.5, gy * 1.5, 1 + 0 * z], -1)) * .5 + .5; return cc, al, nn, np.stack([(.45 + .6 * t).clip(0, 1), (.80 - .16 * t).clip(0, 1), 0 * t], -1)
    def dat(ten, o, x, y, xoay=False, tl=1.):
        """Dat o (hang 0 = mep tren tam long) vao anh tai goc (x, y) diem anh tinh tu TREN."""
        if xoay: o = [np.rot90(a, 1).copy() for a in o]; o[2] = np.stack([1 - o[2][..., 1], o[2][..., 0], o[2][..., 2]], -1)          # quay nguoc kim dong ho: phap tuyen quay theo
        h, w = o[1].shape; i = slice(y, y + h), slice(x, x + w); BC[i], CA[i], NN[i], OR[i] = o; O_[ten] = (x, y, w, h, xoay, tl)
    so = float(arg("day", 1.)); be = 2
    dat("nen", soi(int(92000 * so), 0., .0205, be, 1, True), 0, 0); dat("v1", soi(int(40000 * so), .20, .0225, be, 2, False, .03), lon[0] + 2, 0); dat("v2", soi(int(21000 * so), .38, .0240, be, 3, False, .06), 2 * lon[0] + 4, 0); y1 = lon[1] + 4; dat("v3", soi(int(10000 * so), .45, .0260, be, 4, False, .12), 0, y1, True)
    h_, w_ = int(lon[1] * .78), int(lon[0] * .78); gy, gx = np.mgrid[0:h_, 0:w_] + .5; ga, gy = gx / (sc * .78) + a0, gy / (sc * .78) + y0; l, p = mep_long(gy); q = np.stack([ga, gy, 0 * ga], -1); f = .5 + .5 * fbm(q, 30, 5, seed=8); f2 = fbm(q, 160, 4, seed=18); c = hx("#4A3A2A") * (1 - f[..., None]) + hx("#8A7355") * f[..., None]; c = c * (1 + .22 * f2)[..., None]; z = f2 * .5 + f; dy, dx = np.gradient(z); al = ((ga > l + .003) & (ga < p - .003) & (gy < day_long(ga) - .004)) * 1.
    dat("da", (c, al.astype(F4), nm(np.stack([-dx * 3, dy * 3, 1 + 0 * z], -1)) * .5 + .5, np.stack([0 * z + .75, .84 + .08 * f2, 0 * z], -1)), lon[1] + 4, y1, True, .78)
    # loang mau ra ngoai mep soi de mip khong bi vien den
    M = BC * CA[..., None]; wg = CA.copy(); c = CA > .02
    for s in (1.2, 3, 8, 24): m1 = np.stack([_gau(_gau(M[..., i], s, 0, False), s, 1, False) for i in range(3)], -1); w1 = _gau(_gau(wg, s, 0, False), s, 1, False); f = ~c & (w1 > 1e-3); BC[f] = (m1[f] / w1[f][:, None]); c |= f
    BC[~c] = nau * .6; array_png("vat_long_BC", np.concatenate([BC, CA[..., None]], -1)[::-1]); array_png("vat_long_N", NN[::-1], True); array_png("vat_long_ORM", OR[::-1], True); bao("ve long %d" % S, {k: v[:4] for k, v in O_.items()}); return O_, sc


def uv_long(O, sc, ten, a, y):
    x0, y0, w, h, xoay, tl = O[ten]; S = CO_LONG; p, q = (np.asarray(a) + RONG_LONG / 2) * sc * tl, (np.asarray(y) + M_LONG) * sc * tl; (X, Y) = (x0 + p, y0 + q) if not xoay else (x0 + q, y0 + h - p); return np.stack([X / S, 1 - Y / S], -1)


def long_thu():
    """Cac tam: nen + 3 lop vo + mat trai -> mot vat SAM_long_thu treo ngoai cac tam ben trai; thuoc tinh yl_ (0..1 doc), sl_ (0..1 ngang) de gan trong so."""
    O, sc = ve_long(); ds = []; m, n = 18, 15
    for ten, ra, (mm, nn_) in (("da", -.0006, (10, 9)), ("nen", .0012, (m, n)), ("v1", .0042, (m, n)), ("v2", .0074, (m, n)), ("v3", .0108, (m, n))):
        q = np.linspace(0, 1, mm)[:, None]; y = -.003 + (L_LONG + .043) * q; l, p = mep_long(y); u = np.linspace(0, 1, nn_)[None]; u = u + .5 * (u - .5) * (1 - 4 * (u - .5) ** 2) * .35; a = (l - .026) * (1 - u) + (p + .026) * u; y = np.broadcast_to(y, a.shape); d = np.minimum(a - l, p - a); dy = day_long(a) - y; r = ra * (.35 + .65 * ss(-.015, .024, np.minimum(d, dy))) if ra > 0 else ra; P, N = mat_long(a, y, r); U = uv_long(O, sc, ten, a, y); F, i, j = VL._o(mm, nn_); uv = np.stack([U[i, j], U[i, j + 1], U[i + 1, j + 1], U[i + 1, j]], 1); F = F[:, ::-1]; uv = uv[:, ::-1]; co = ((day_long(a) + .062 - y > 0) & (np.abs(a - .004) < 9)).ravel()[F].any(1); F, uv = F[co], uv[co]          # bo o luoi nam han ngoai tua long
        if ten == "da": F, uv = F[:, ::-1], uv[:, ::-1]
        o = luoi("l_" + ten, P.reshape(-1, 3), F, None, uv=uv.reshape(-1, 2)); k = (mm // 2) * (nn_ - 1) + nn_ // 2; f = o.data.polygons[min(k, len(o.data.polygons) - 1)]; g = np.array(f.normal) @ N.reshape(-1, 3)[o.data.loops[f.loop_start].vertex_index]
        if (g < 0) == (ten != "da"): o.data.flip_normals()
        for t, v in (("yl_", y / L_LONG), ("sl_", (a - l) / (p - l))): o.data.attributes.new(t, "FLOAT", "POINT").data.foreach_set("value", np.broadcast_to(v, a.shape).astype(F4).ravel())
        rigid(o, "pelvis"); ds.append(o)
    o = join(ds, "SAM_long_thu"); o.data.materials.clear(); o.data.materials.append(game_material("vat_long", alpha=True)); o.data.polygons.foreach_set("material_index", [0] * len(o.data.polygons)); return o


# ================================================================== 5. bau nuoc
def khung_tai(m, z, ra): P, N = K_TAM.diem(np.array([m]), np.array([z]), np.array([ra])); N = nm(N[0]); return P[0], np.cross((0, 0, 1.), N), N          # (goc, ngang: sang phai khi nhin tu ngoai, ngoai)


def xoay_tron(ten, C, T, r, n, mem_=0, meo=None):
    """Mat tron xoay quanh duong C (m, 3), huong doc T, ban kinh r (m,); meo(a, t) he so ban kinh."""
    a = np.linspace(0, 2 * PI, n, False); x = nm(np.cross(T, (.02, 1, .05))); y = np.cross(T, x); k = meo(a[None], np.linspace(0, 1, len(C))[:, None]) if meo else 1.; rr = np.asarray(r)[:, None] * k * np.ones((1, n)); return vo(ten, C[:, None] + (rr * np.cos(a))[..., None] * x + (rr * np.sin(a))[..., None] * y, None)


def vat_bau(ten="BauNau"):
    n = Nut(ten); c, q = _ct(n); a, b, d = n.noise(26, 6, .66, .7), n.noise(130, 5, .7), n.noise(70, 6, .7, 1.1, (1, 1, .35)); m = n.mix(srgb("#24160D"), srgb("#4E321D"), n.ramp(n.mix(a, d, .4), (.32, 0), (.66, 1))); m = n.mix(m, srgb("#5E4229"), VL._nh(n, n.ramp(n.mix(a, b, .4), (.52, 0), (.70, 1)), .50)); m = n.mix(m, srgb("#2A180D"), VL._nh(n, n.ramp(n.noise(48, 7, .76, 1.), (.55, 0), (.68, 1)), .75)); m = n.mix(m, srgb("#75593C"), VL._nh(n, c, .4)); m = n.mix(m, srgb("#7A654B"), VL._nh(n, VL._xuoc(n, 1.6), .55)); m = n.mix(m, srgb("#120B06"), VL._nh(n, n.ramp(q, (.10, 0), (.8, 1)), .85))
    m, r, mt = _phu(n, m, n.mix(n.ramp(b, (.3, .64), (.7, .82)), .92, q), 0., q, 0., .36, None); return n.xong(m, r, mt, n.mix(d, b, .35), .22, .0012)


def bau_nuoc():
    """Ho lo kho: than duoi to, than tren nho, nut go; day do quan eo ba vong, hai soi len that lung, nut va tua nho."""
    zt, zd = .992, .850; c0, t, no = khung_tai(-.118, .93, 0.); C = np.linspace(0, 1, 90); h = zt - zd; r = np.interp(C, np.linspace(0, 1, 15), [0, .0262, .0338, .0372, .0380, .0366, .0326, .0260, .0192, .0168, .0198, .0222, .0200, .0125, .0072]); r = np.where(C < .10, np.sqrt(np.maximum(2 * .036 * C * h - (C * h) ** 2, 0)), r); r = np.where(C > .05, _mem(r, 6), r); r[0] = .0012; rr = lambda z: np.interp(z, zd + h * C, r)
    P = lambda z, th=0.: (lambda p, n: p + n * (.0450 + np.asarray(th))[..., None] + np.array([.0015, 0, 0]))(*K_TAM.diem(np.full(np.shape(z), -.118), np.asarray(z, float))) ; X = P(zd + h * C); X[:, :2] = X[:, :2].mean(0) + (np.array([0, -.006])[None] * (1 - C)[:, None]); T = nm(X[-1] - X[0]); hi = [xoay_tron("Bau_high", deu(X, 260), T, np.interp(np.linspace(0, 1, 260), C, r), 220, meo=lambda a, s: 1 + .020 * np.sin(a + 2 * s) + .012 * np.sin(2 * a + 1 + 3 * s))]
    deform(hi[0], lambda V, N: V + N * (.0006 * fbm(V, 60, 4, seed=2) + .0011 * fbm(V, 16, 2, seed=5))[:, None]); mon(hi[0]); hi[0].data.materials.append(vat_bau()); j = np.round(np.array([0, .014, .045, .095, .16, .25, .38, .49, .58, .64, .72, .80, .87, .94, 1.]) * 89).astype(int); lo = [xoay_tron("Bau", X[j], T, r[j] * 1.008, 24)]; tam = lambda z: np.array([np.interp(z, X[:, 2], X[:, i]) for i in (0, 1)] + [z])
    q = tam(zt); G = xoay_tron("Nut_high", q + T * np.linspace(-.006, .018, 60)[:, None], T, np.interp(np.linspace(0, 1, 60), [0, .24, .25, .30, .8, .95, 1.], [.0055, .0055, .0070, .0076, .0092, .0084, .002]), 60); deform(G, lambda V, N: V + N * (.0004 * fbm(V, 120, 3))[:, None]); mon(G); G.data.materials.append(go("NutGo", van=(40, 40, 6), sang=.95)); hi.append(G); lo.append(xoay_tron("Nut", q + T * np.array([-.002, .001, .0135, .018])[:, None], T, [.0070, .0078, .0094, .0070], 8))
    do = LM._vl(LM.day_lua_, "chi_do"); ze = zd + h * .628; ce, x = tam(ze), nm(np.cross(T, no)); a = np.linspace(0, 2 * PI * 3.15, 420); K = ce + T * (np.linspace(-.0040, .0040, 420))[:, None] + (x * np.cos(a)[:, None] + no * np.sin(a)[:, None]) * (rr(ze) + .0022); hi.append(soi_ben("v", K, .0021, 3, mat=do)); a = np.linspace(0, 2 * PI, 12, False); lo.append(vo("v", np.stack([ce + T * e + (x * np.cos(a)[:, None] + no * np.sin(a)[:, None]) * (rr(ze) + w) for e, w in ((-.0072, .0010), (-.0050, .0046), (.0050, .0046), (.0072, .0010))]), None))
    dinh = ce + no * (rr(ze) + .0062); hi.append(soi_ben("n", dinh + T * (.0052 * np.linspace(1, -1, 90))[:, None] + (x * np.cos(np.linspace(0, 15, 90))[:, None] * 1.3 + no * np.sin(np.linspace(0, 15, 90))[:, None]) * .0034, .0019, 2, mat=do)); g = np.linspace(0, 2 * PI, 6, False); lo.append(vo("n", np.stack([dinh + T * e + (x * np.cos(g)[:, None] * 1.3 + no * np.sin(g)[:, None]) * w for e, w in ((-.0068, .003), (-.0035, .0056), (.0035, .0056), (.0068, .003))]), None))
    for s in (-1, 1):          # hai soi treo: tu eo bau vong hai ben than tren len that lung
        D = np.array([ce + x * s * (rr(ze) + .003) + T * .004, tam(ze + .022) + x * s * (.0240 + .001) + no * .004, tam(zt - .004) + x * s * .0150 + no * .003, K_TAM.diem(np.array([doc_vong(-.118, .93, 1.018) + s * .0045]), np.array([1.018]), np.array([.014]))[0][0], K_TAM.diem(np.array([doc_vong(-.118, .93, 1.046) + s * .0045]), np.array([1.046]), np.array([.0035]))[0][0]]); hi.append(soi_ben("d", D, .0019, 3, mat=do, seed=s + 2)); E = spline(D, 7); lo.append(LM._ong_det("d", E, np.tile(no, (7, 1)), .0019, .0018, 4))
    e = dinh - T * .008 + no * .0005; U = nm(-T * 1. + x * .25 + no * .10)
    for s, l in ((-1, .020), (1, .030)): u = nm(-T + x * s * .28 + no * .06); D = np.array([e, e + u * l * .5 + no * .002, e + u * l]); hi += [soi_ben("t", D, .0017, 2, mat=do), LM._tua(D[-1] - u * .002, u, .0034, .022, do, s + 5)]; lo += [LM._ong_det("t", D, np.tile(no, (3, 1)), .0017, .0016, 4), vo("u", D[-1] + u * np.array([-.001, .002, .0065, .016, .0225])[:, None, None] + ((x * np.cos(g[:5] * 1.2)[:, None] + no * np.sin(g[:5] * 1.2)[:, None])[None] * np.array([.0026, .0046, .0036, .0052, .0044])[:, None, None]), None)]
    return hi, rigid(join(lo, "Bau"), "pelvis")


# ================================================================== 6. tui vai kem va tui da
def tui_vai():
    """Tui rut (kinchaku) vai kem ngam ban: mieng tum thanh mui hoa, day nau luon qua, hat chan day sam, no trang nho."""
    V_ = K_TAM.vong(.97); g, x, n = khung_tai(-.318 * V_, .965, .0095); u = V(0, 0, 1.); th = .010; a = np.linspace(0, 2 * PI, 260, False); v = np.linspace(0, 1, 240); z = np.interp(v, [0, .06, .30, .55, .70, .78, .86, 1.], [-.052, -.050, -.026, .004, .024, .0320, .0385, .0525]); w = np.interp(v, [0, .05, .16, .34, .52, .66, .75, .80, .88, 1.], [.002, .020, .0385, .0450, .0400, .0265, .0145, .0125, .0185, .0250]); d = np.interp(v, [0, .05, .16, .34, .52, .66, .75, .80, .88, 1.], [.002, .013, .0235, .0275, .0250, .0180, .0120, .0110, .0150, .0190]); w, d, z = (_mem(q, 26) for q in (w, d, z))
    def X(a, v): W, D, Z = (np.interp(v, np.linspace(0, 1, 240), q) for q in (w, d, z)); f = ss(.30, .76, v) * .16 + ss(.80, 1., v) * .12; k = 1 + f * np.sin(13 * a + .8 * np.sin(3 * a) + 2 * v) * (.7 + .3 * np.sin(2 * a + 1)); cx, cy = np.cos(a) * W * k, np.sin(a) * D * k; cy = np.where(cy < 0, cy * .55, cy) + .55 * np.interp(v, [0, .34, .8, 1], [.018, .0275, .016, .018]) + .0045 * np.sin(a) * ss(.6, .2, v); Z = Z + .0035 * np.cos(a * 2 + 1) * ss(.2, 0, v) - .004 * ss(.9, 1, v) * np.sin(13 * a + 1); return g + x * cx[..., None] + n * cy[..., None] + u * Z[..., None]
    A, B = np.meshgrid(a, v); hi = [vo("TuiVai_high", X(A, B), None, nap=True)]; P = verts(hi[0])
    deform(hi[0], lambda V, N: V + N * (.0013 * fbm(V, 34, 3, seed=6) + .0016 * ridged(V * (1, 1, .5), 26, 2, seed=8) * ss(.0, .03, V[:, 2] - g[2] + .05))[:, None]); mm = len(P); nep = np.zeros(mm); nep[:len(a) * len(v)] = (np.sin(13 * A + .8 * np.sin(3 * A) + 2 * B) * ss(.35, .76, B)).ravel(); ve_nep(hi[0], nep); uu = np.zeros(mm); vv = uu.copy(); uu[:A.size] = (A / 2 / PI * .22).ravel(); l_ = np.r_[0, np.cumsum(np.hypot(np.diff(w), np.diff(z)))]; vv[:A.size] = np.interp(B, np.linspace(0, 1, 240), l_).ravel(); ve_uv(hi[0], uu, vv, lap=.22); mon(hi[0], them=(np.r_[(gs(B - .785, .012) * .6).ravel(), np.zeros(mm - A.size)])); hi[0].data.materials.append(VL._vai("VaiTui", "#2F281E", "#655D4E", "#7D7463", 0, .0017, .85, .40, 0., None, .6, nhat=.4, gau=(.905, .972, "#3A2E20")))
    a8 = np.linspace(0, 2 * PI, 24, False); A, B = np.meshgrid(a8, np.array([0, .03, .075, .14, .22, .33, .44, .55, .66, .73, .785, .84, .91, 1.])); lo = [vo("TuiVai", X(A, B) + 0, None)]
    nau, tr = LM._vl(LM.day_lua_, "#4A3222"), None; zc = float(np.interp(.785, v, z)); K = [X(np.array(q), np.array(.785)) for q in np.linspace(0, 2 * PI, 60)]; K = np.array(K); c = K.mean(0); K = c + (K - c) * 1.10; hi.append(soi_ben("r", np.concatenate([K, K[1:4]]), .0019, 3, mat=nau)); K8 = c + (np.array([X(np.array(q), np.array(.785)) for q in np.linspace(0, 2 * PI, 10, False)]) - c) * 1.06; lo.append(vo("r", np.stack([c + (K8 - c) * s + u * e for e, s in ((-.0032, 1.0), (-.0016, 1.22), (.0016, 1.22), (.0032, 1.0))]), None, nap=False))
    f = c + n * .0135; hat = f + n * .0035 - u * .001; o = ellipsoid("h", hat, (.0074, .0074, .0066), seg=48); bom_uv(unwrap(o)); mon(o); o.data.materials.append(sung("HatSam", "#0E1210", "#23332C", "#4E6A5C")); hi.append(o); q = ellipsoid("hl", hat, (.0076, .0076, .0068), seg=8); lo.append(unwrap(q)); uv_met(q)
    for s in (-1, 1):          # day treo len that lung
        D = np.array([c + x * s * .0125 + n * .002, c + x * s * .015 + u * .020 + n * .004, K_TAM.diem(np.array([doc_vong(-.318 * V_, .965, 1.022) + s * .011]), np.array([1.022]), np.array([.012]))[0][0], K_TAM.diem(np.array([doc_vong(-.318 * V_, .965, 1.047) + s * .010]), np.array([1.047]), np.array([.0035]))[0][0]]); hi.append(soi_ben("d", D, .0019, 3, mat=nau, seed=s + 3)); E = spline(D, 5); lo.append(LM._ong_det("d", E, np.tile(n, (5, 1)), .0020, .0018, 4))
    return hi, lo, (hat + n * .004 - u * .001, n)


def tui_da():
    """Tui da nho co nap: than hop bo goc, nap da day may hai duong chi, then sung cai day, hai quai da len that lung."""
    V_ = K_TAM.vong(.97); m0 = -.418 * V_; g, x, n = khung_tai(m0, .962, .0085); u = V(0, 0, 1.); D_ = _vl(da, "do", .8); W, H_, S_ = .0415, .0375, .0290
    def than(a, v):
        s = lambda c, e: np.sign(c) * np.abs(c) ** e; w = W * np.interp(v, [0, .04, .12, .5, .9, 1], [.70, .88, .965, 1., .97, .93]); d = S_ * np.interp(v, [0, .04, .12, .45, .9, 1], [.50, .74, .92, 1., .88, .78]); return g + x * (w * s(np.cos(a), .42))[..., None] + n * (d / 2 + d / 2 * s(np.sin(a), .55))[..., None] + u * (-H_ + 2 * H_ * v)[..., None]
    A, B = np.meshgrid(np.linspace(0, 2 * PI, 420, False), tham_mep(1, .05, 150)); o = vo("TuiDa_high", than(A, B), None); deform(o, lambda V, N: V + N * (.0011 * fbm(V, 30, 3, seed=3) + .0003 * fbm(V, 150, 3, seed=4))[:, None]); q = np.zeros(len(o.data.vertices)); d = np.abs(np.abs((A + PI / 2) % PI - PI / 2) - .50); h, c = khau((d * .028).ravel(), (B * .075).ravel(), .0060, .62, .0008); q[:A.size] = h * .0008; deform(o, lambda V, N: V + N * q[:, None]); r = 0 * q; r[:A.size] = c; paint(o, "chi_", r); mon(o); o.data.materials.append(D_); hi = [o]; A, B = np.meshgrid(np.linspace(0, 2 * PI, 12, False) + PI / 12, np.array([0, .06, .5, .93, 1.])); lo = [vo("TuiDa", than(A, B), None)]
    prof = spline(np.array([(.0005, .026), (.0015, .0375), (.0120, .0425), (.0245, .0395), (.0315, .0290), (.0325, .0080), (.0318, -.0130)]), 200)
    def nap(t, s): p = np.stack([np.interp(t, np.linspace(0, 1, 200), prof[:, i]) for i in (0, 1)], -1); e = np.clip((t - .62) / .38, 0, 1); w = (W + .0028) * np.sqrt(np.maximum(1 - (e * .93) ** 3.2, 0)); return g + x * (w * s)[..., None] + n * (p[..., 0] + .0022 - .0024 * np.abs(s) ** 6)[..., None] + u * (p[..., 1] - .004 * (1 - s * s) * e ** 2)[..., None]
    T, S = np.meshgrid(tham_mep(1, .04, 150, 12), 2 * tham_mep(1, .05, 130, 12) - 1, indexing="ij"); Xn = nap(T, S); o = tam_giap("Nap_high", Xn, day=.0024, cuon=.0016, mep="dlr", ngoai=n + u * .6); k = T.size; e = np.clip((T - .62) / .38, 0, 1); w = (W + .0028) * np.sqrt(np.maximum(1 - (e * .93) ** 3.2, 0)); d = np.minimum((1 - np.abs(S)) * w, (1 - T) * .085); hh, cc = khau((d - .0042).ravel(), ((T * .105 + np.abs(S) * .03 * (T > .8))).ravel(), .0058, .62, .0008); q = np.zeros(len(o.data.vertices)); q2 = q.copy(); q[:k] = hh * .0008; q2[:k] = cc; khac(o, q + .0006 * fbm(verts(o), 45, 3, seed=9)); paint(o, "chi_", q2); mon(o); o.data.materials.append(D_); hi.append(o); T, S = np.meshgrid(np.array([0, .16, .30, .45, .66, .84, .95, 1.]), np.linspace(-1, 1, 5), indexing="ij"); lo.append(tam_giap("Nap", nap(T, S), day=.0024, cuon=.0016, mep="dlr", ngoai=n + u * .6, thap=True))
    c = g + n * .0372 - u * .0040; R = np.stack([x, u, n], 1); o = ellipsoid("t", c, (.0125, .0036, .0036), rot=R, seg=48); bom_uv(unwrap(o)); mon(o); o.data.materials.append(_vl(sung)); hi.append(o); q = ellipsoid("tl", c, (.0127, .0038, .0038), rot=R, seg=8); lo.append(unwrap(q)); uv_met(q); nau = LM._vl(LM.day_lua_, "#4A3222"); a = np.linspace(-.3, PI + .3, 30)
    for s in (-.0042, .0042): hi.append(soi_ben("b", c + x * s + u * (.0052 * np.cos(a))[:, None] + n * (.0050 * np.sin(a) - .0012)[:, None], .0011, 2, mat=nau))
    for s in (-1, 1):          # quai da luon len that lung
        D = np.array([g + x * s * .024 + n * .0035 + u * .020, g + x * s * .024 + n * .0055 + u * .044, K_TAM.diem(np.array([doc_vong(m0, .962, 1.046) + s * .022]), np.array([1.046]), np.array([.0040]))[0][0]]); E = spline(D, 30); hi.append(LM._det_cao("q", E, np.tile(n, (30, 1)), .0115, .0022, D_, .5, False, True)); E = spline(D, 4); lo.append(LM._ong_det("q", E, np.tile(n, (4, 1)), .0057, .0013, 4))
    return hi, lo


# ================================================================== 7. chan da cuon sau lung (SAM_cuon_chan): khoi sam cheo ngang lung duoi, ngay tren that lung
CUON = dict(tam=(.068, .151, 1.138), doc=34., dai=.425, r=.0445, ot=.030, op=.020, dai_buoc=.118)          # tam, do doc (dau thap ben TRAI), dai, ban kinh, hai dau uon vao phia than (trai, phai), cho hai day buoc cach giua
XG_CUON = dict(spine_01=.5, spine_03=.5)          # ca cuon mot bo trong so. Do tren 203 khung: nua spine_01 nua spine_03 thi luon ap lung giap (lech 0..24 mm); pelvis / spine_01 thi ho 30 mm hoac chui vao giap 45 mm khi van minh
def truc_cuon(l):
    """Truc cuon chan tai l (met, tu giua; duong = dau thap ben trai): diem, tiep tuyen, ra ngoai, len."""
    f = lambda l: np.stack([CUON["tam"][0] + l * math.cos(a), CUON["tam"][1] - np.where(l > 0, CUON["ot"], CUON["op"]) * (2 * l / CUON["dai"]) ** 2, CUON["tam"][2] - l * math.sin(a) - .010 * (2 * l / CUON["dai"]) ** 2], -1); a, l = math.radians(CUON["doc"]), np.asarray(l, float); T = nm(f(l + .002) - f(l - .002)); N = nm(np.array([0, 1., 0]) - T * T[..., 1:2]); return f(l), T, N, np.cross(T, N)
def r_cuon(th, l, ph=None):
    """Ban kinh mat ngoai: bep phia ap lung, that o hai day buoc, phong hai ben; ph 0..1: vi tri tren vong cuon ngoai cung (mep chan de len nhau)."""
    a = np.abs(l); b = CUON["dai_buoc"]; r = CUON["r"] * (1 - .10 * ss(.1, -1., np.cos(th))) - .0085 * gs(a - b, .013) + .0030 * gs(a - b - .034, .022) + .0032 * gs(a - b + .040, .030) - .0035 * ss(.012, .0, CUON["dai"] / 2 - a); r = r + .0012 * np.sin(th * 8 + 3 * np.sin(l * 31)) * gs(a - b, .045); return r if ph is None else r + .0046 * (ph - .5)
def cuon_chan():
    """Chan len sam cuon tron (khong phai ong ten): mep chan chay doc, hai dau lo vong cuon xo soi, hai vach det bac mau moi dau, hai day buoc sam co nut, mot day thong that nut nho."""
    D, B = CUON["dai"], CUON["dai_buoc"]; m, n = 420, 560; v, ph = np.meshgrid(np.linspace(-1, 1, m), np.linspace(0, 1, n), indexing="ij"); th0 = lambda l: .62 + .10 * np.sin(l * 17 + 1) + .05 * np.sin(l * 53); dau = lambda g, s: D / 2 - .004 + .0052 * fbm(np.stack([np.cos(g) * 1.3, np.sin(g) * 1.3, 0 * g + 5 * s], -1), 1.6, 3, seed=3); l0 = v * D / 2; th = th0(l0) + 2 * PI * ph; l = v * np.where(v > 0, dau(th, 1), dau(th, -1))
    def dat(l, th, r): C, T, N, U = truc_cuon(l); return C + (N * np.cos(th)[..., None] + U * np.sin(th)[..., None]) * np.asarray(r)[..., None]
    q = np.stack([l * 1., np.cos(th) * .05, np.sin(th) * .05], -1); r = r_cuon(th, l, ph) + .0016 * fbm(q, 22, 4, seed=7) + .0009 * ridged(q * (.5, 1, 1), 30, 2, seed=9); X = dat(l, th, r); E = [dat(l[:, -1], th[:, -1], r[:, -1] - e) for e in (.0012, .0026, .0040, .0052)]; X = np.concatenate([X] + [e[:, None] for e in E], 1); L_ = np.concatenate([l] + [l[:, -1:]] * 4, 1); W_ = np.concatenate([ph * 2 * PI * .045] + [2 * PI * .045 + e + 0 * l[:, :1] for e in (.001, .003, .004, .005)], 1)
    o = grid("Cuon_high", X); f = o.data.polygons[(m // 2) * (n + 3) + n // 2]; c, _, _, _ = truc_cuon(0.)
    if np.array(f.normal) @ (np.array(f.center) - c) < 0: o.data.flip_normals()
    vach = lambda a: np.maximum(ss(.0015, .0, np.abs(a - .176) - .0030), ss(.0015, .0, np.abs(a - .193) - .0075)); khe = np.concatenate([.9 * np.maximum(ss(.030, .0, ph), 0)] + [0 * l[:, :1] + e for e in (.1, .4, .7, .9)], 1); ve_uv(o, W_.ravel(), L_.ravel()); paint(o, "vien_", vach(np.abs(L_)).ravel()); paint(o, "khe_", khe.ravel()); mon(o, them=.8 * khe.ravel()); vai = VL._vai("VaiChan", "#0C0B0B", "#1E1B1A", "#332E2B", 1, .0019, .9, .50, 0., None, .9, nhat=.35, vien=("#241B12", "#54432D", "#6E5A40")); o.data.materials.append(vai); hi = [o]; R = np.random.default_rng(5)
    for s in (-1, 1):          # mat cat hai dau: cac vong cuon
        rh, g = np.meshgrid(np.linspace(0, 1, 120), np.linspace(0, 2 * PI, 420), indexing="ij"); le = s * dau(g, s); r1 = r_cuon(g, le) - .0006; rr = .0015 + (r1 - .0015) * rh; psi = rr / .0062 - s * (g - .62) / (2 * PI); k = np.floor(psi); f = psi - k; h = .0034 * (1 - np.abs(2 * f - 1) ** 3.) + .0038 * np.sin(k * 12.9 + .8 * np.sin(g * 2 + k)) - .0045 * (1 - rh) + .0007 * fbm(np.stack([rr * np.cos(g), rr * np.sin(g), 0 * g + s], -1), 210, 3, seed=2); h = (h - .0035) * ss(1.0, .93, rh) - .0008; C, T, N, U = truc_cuon(le); P = C + (N * np.cos(g)[..., None] + U * np.sin(g)[..., None]) * rr[..., None] + T * (s * h)[..., None]; e = grid("CuonDau_high", P)
        if (np.array(e.data.polygons[len(e.data.polygons) // 2].normal) @ T[0, 0]) * s < 0: e.data.flip_normals()
        kh = np.maximum(ss(.16, .0, np.minimum(f, 1 - f)), .0); ve_uv(e, (k * .3 + g * .03).ravel(), (rr * 1.).ravel()); paint(e, "khe_", (.85 * kh).ravel()); paint(e, "vien_", (.35 * (np.sin(k * 7.3) > 0)).ravel()); mon(e, them=(.6 * kh).ravel()); e.data.materials.append(vai); hi.append(e)
    xuong_ = LM._vl(LM.day_lua_, "#A89C83"); k = 0; LS = np.arange(-.158, .158, .0118)          # duong khau chu chi doc mep chan: chi gai mau xuong, mui cheo noi nhau, mep duoi vai
    for j, l1 in enumerate(LS):
        l2 = l1 + .0118
        if min(abs(abs(x) - B) for x in (l1, l2)) < .0105: continue
        g1, g2 = (th0(np.array(x)) + e for x, e in ((l1, -.20 if j % 2 else .17), (l2, .17 if j % 2 else -.20))); q = np.linspace(0, 1, 14); lq = l1 + (l2 - l1) * q; gq = g1 + (g2 - g1) * q; rq = r_cuon(gq, lq, np.where(gq > th0(lq), 0., 1.)) + .0016 * np.sin(PI * q) ** .5 - .0008; hi.append(soi_ben("ck", dat(lq, gq, rq), .00125, 2, mat=xuong_, seed=j))
    # cuon chieu rom (goza) long trong chan, tho ra dau phai tren: cong rom doc, dau lo vong cuon, day gai that mot vong
    LR, RR = .266, .0300; rom = VL._vai("ChieuRom", "#1F1A12", "#463B2A", "#655840", 0, .0016, .55, .35, 0., None, .8, nhat=.45, vien=("#1E1A16", "#2E2822", "#443C32")); g, l = np.meshgrid(np.linspace(0, 2 * PI, 620), -np.linspace(.188, LR, 210), indexing="ij"); mat_ = lambda g, l: RR * (1 + .045 * np.sin(2 * g + 1)) + .0011 * np.abs(np.sin(31 * g + .5 * np.sin(l * 40))) ** .7 - .0024 * gs(np.abs(l) - .244, .0045) + .0016 * ss(.25, .0, (g / 2 / PI - .08 - .3 * (np.abs(l) - .2)) % 1); dau_r = lambda g: .0035 * fbm(np.stack([np.cos(g) * 1.5, np.sin(g) * 1.5, 0 * g + 9], -1), 2., 3, seed=4); l = l + dau_r(g) * ss(.25, LR, -l); q = grid("Rom_high", dat(l, g, mat_(g, l)).transpose(1, 0, 2)); f = q.data.polygons[len(q.data.polygons) // 2]; c = truc_cuon(-.24)[0]
    if np.array(f.normal) @ (np.array(f.center) - c) < 0: q.data.flip_normals()
    ve_uv(q, (g * RR).T.ravel(), l.T.ravel()); paint(q, "khe_", (.55 * np.abs(np.cos(31 * g + .5 * np.sin(l * 40))) ** 5 + .8 * ss(.222, .206, -l)).clip(0, 1).T.ravel()); paint(q, "sac_", (.15 + .8 * np.abs(np.sin(np.floor(31 * g / PI) * 12.9))).T.ravel()); mon(q); q.data.materials.append(rom); hi.append(q)
    rh, g = np.meshgrid(np.linspace(0, 1, 90), np.linspace(0, 2 * PI, 360), indexing="ij"); le = -LR + dau_r(g); rr = .001 + (mat_(g, le) - .0012) * rh; psi = rr / .0050 + g / (2 * PI); k = np.floor(psi); f = psi - k; h = .0030 * (1 - np.abs(2 * f - 1) ** 3) + .0030 * np.sin(k * 12.9 + g) - .0035; h = h * ss(1., .93, rh); C, T, N, U = truc_cuon(le); e = grid("RomDau_high", C + (N * np.cos(g)[..., None] + U * np.sin(g)[..., None]) * rr[..., None] - T * h[..., None])
    if np.array(e.data.polygons[len(e.data.polygons) // 2].normal) @ T[0, 0] > 0: e.data.flip_normals()
    ve_uv(e, (k * .3 + g * .03).ravel(), rr.ravel()); paint(e, "khe_", (.9 * ss(.20, .0, np.minimum(f, 1 - f))).ravel()); mon(e); e.data.materials.append(rom); hi.append(e); w = np.linspace(0, 1, 300); g = .9 + 4.3 * PI * w; lc = -.244 + .0052 * (w - .5); hi.append(soi_ben("rb", dat(lc, g, mat_(g, lc) + .0022), .0019, 2, mat=LM._vl(LM.day_lua_, "#33271C"), seed=31))
    g = np.linspace(0, 2 * PI, 11, False); lo_rom = vo("Rom", np.stack([dat(0 * g - x, g, 0 * g + r) for x, r in ((.196, RR + .0012), (.236, RR + .0012), (.245, RR + .0022), (.254, RR + .0012), (LR, RR + .0004))]), None)
    a = np.linspace(0, 2 * PI, 14, False); lv = np.array([-.5, -.475, -.39, -.305, -.2776, -.25, -.13, 0, .13, .25, .2776, .305, .39, .475, .5]) * D; A, Lv = np.meshgrid(a, lv); lo = [vo("Cuon", dat(Lv, A, r_cuon(A, Lv) * 1.012), None)]; day = LM._vl(LM.day_lua_, "#33271C"); so_i = LM._vl(LM.day_lua_, "#3E3529"); treo = [0.]
    for s in (-1, 1):          # day buoc hai vong + nut + hai duoi ngan
        w = np.linspace(0, 1, 520); g = .55 + 4 * PI * w; lc = s * B + .0072 * (w - .5) + .0006 * np.sin(g * 1.7); hi.append(soi_ben("b", dat(lc, g, r_cuon(g, lc) + .0026), .0034, 3, mat=day, seed=s + 3)); g, e = np.meshgrid(a, np.array([-.0078, -.0042, .0042, .0078])); lo.append(vo("b", dat(s * B + e, g, r_cuon(g, s * B + e) + np.array([.0002, .0056, .0056, .0002])[:, None]), None, nap=False))
        C, T, N, U = truc_cuon(s * B); g0 = .55; no = N * math.cos(g0) + U * math.sin(g0); u = np.cross(no, T); K = C + no * (float(r_cuon(np.array(g0), np.array(s * B))) + .0085); w = np.linspace(0, 2 * PI * 1.96, 160); hi.append(soi_ben("n", K + T * (.0068 * np.sin(w))[:, None] + u * (.0060 * np.sin(1.5 * w + .6))[:, None] + no * (.0030 * np.cos(2.5 * w))[:, None], .0033, 2, mat=day)); g = np.linspace(0, 2 * PI, 7, False); lo.append(vo("n", np.stack([K + no * e + (T * np.cos(g)[:, None] * 1.08 + u * np.sin(g)[:, None]) * q for e, q in ((-.0072, .0088), (.0006, .0104), (.0060, .0062))]), None))
        xuong = np.array([0, 0, -1.])
        for j, (k, dl) in enumerate(((.9, .030), (-.7, .022))): Q = np.array([K + T * .004 * k, K + T * .012 * k + no * .005 + xuong * dl * .35, K + T * .016 * k + no * .003 + xuong * dl]); hi += [soi_ben("d", Q, .0028, 3, mat=day, seed=j), LM._tua(Q[-1], nm(Q[2] - Q[1]), .0026, .010, day, j + 7)]; lo.append(LM._ong_det("d", np.concatenate([Q[[0, 1]], Q[2:] + xuong * .009]), np.tile(no, (3, 1)), .0031, .0028, 3))
        if s < 0:          # day thong co nut nho; mot doan day tu cuon chan xuong that lung
            Q = np.array([K + u * -.004, K + xuong * .030 + no * .007 - T * .003, np.array([K[0] - .004, .168, K[2] - .066]), np.array([K[0] - .002, .140, K[2] - .100])]); hi.append(soi_ben("t", Q, .0027, 3, mat=day, seed=11)); E = spline(Q, 5); q = LM._ong_det("t", E, np.tile(no, (5, 1)), .0029, .0028, 4); lo.append(q); w = np.linspace(0, 2 * PI * 2.2, 90); ke = Q[-1]; hi.append(soi_ben("tn", ke + np.stack([.0042 * np.cos(w), .0042 * np.sin(w), np.linspace(.0045, -.0045, 90)], 1), .0026, 2, mat=day)); g = np.linspace(0, 2 * PI, 6, False); lo.append(vo("tn", np.stack([ke + np.array([0, 0, e]) + np.stack([np.cos(g), np.sin(g), 0 * g], 1) * q_ for e, q_ in ((.0078, .0030), (.0035, .0070), (-.0035, .0070), (-.0078, .0032))]), None)); hi.append(LM._tua(ke + xuong * .005, xuong, .0036, .020, day, 3)); lo.append(vo("tu", np.stack([ke + np.array([0, 0, e]) + np.stack([np.cos(g), np.sin(g), 0 * g], 1) * q_ for e, q_ in ((-.0065, .0040), (-.016, .0062), (-.026, .0050))]), None))
            b0 = dat(np.array(s * B), np.array(-1.75), np.array(float(r_cuon(np.array(-1.75), np.array(s * B))) + .001)); Q = np.array([b0 + (0, 0, .006), b0 + (.001, -.012, -.022), (b0[0] + .002, .080, 1.078)]); [hi.append(soi_ben("q", Q + (e, 0, 0), .0031, 3, mat=day, seed=20 + int(e * 1e4))) for e in (-.0036, .0036)]; lo.append(LM._ong_det("q", spline(Q, 4), np.tile((0, 1., 0), (4, 1)), .0068, .0031, 4))
    lo.append(lo_rom)
    for s in (1,):          # soi xo o dau trai (dau phai da co cuon chieu)
        for j in range(13): g = .2 + j * .483 + R.uniform(-.24, .24); k = R.uniform(.50, .98); le = s * (D / 2 - .006); C, T, N, U = truc_cuon(le); ra = N * math.cos(g) + U * math.sin(g); be = np.cross(ra, T); p0 = C + ra * k * .0425; dl = R.uniform(.008, .030); h = nm(T * s * .8 + ra * R.uniform(-.1, .5) + be * R.uniform(-.5, .5) + np.array([0, 0, -.35])); Q = np.array([p0, p0 + h * dl * .55 + np.array([0, 0, -.10 * dl]), p0 + h * dl + np.array([0, 0, -.55 * dl])]); soi = [tube("x", spline(Q * 1. + (ra * math.cos(i * 2.1) + be * math.sin(i * 2.1)) * np.array([.0010, .0008, .0003 + .0009 * (i > 2)])[:, None], 12), np.linspace(1., .35, 12) * .00075, 6) for i in range(4)]; [(bom_uv(z), mon(z, nho=1.2, to=2.), z.data.materials.append(so_i)) for z in soi]; hi += soi; lo.append(LM._ong_det("x", Q, np.stack([ra] * 3), np.array([.0017, .0013, .0003]), np.array([.0016, .0012, .0003]), 3))
    for q in lo:
        z = np.zeros(len(q.data.vertices)); V = verts(q)
        if q.name.split(".")[0] in ("t", "tn", "tu", "q"): z = ss(1.155, 1.090, V[:, 2])
        for t, x in (("cuon_", 0 * z + 1), ("thong_", z)): q.data.attributes.new(t, "FLOAT", "POINT").data.foreach_set("value", x.astype(F4))
    return hi, rigid(join(lo, "Cuon"), "pelvis")


def gan_cuon(o):
    """Trong so cuon chan: mot bo cho ca cuon; rieng day thong thi dau duoi ve theo hong de khong vung ra khi cui nguoi."""
    u = _dc(o, "thong_")[:, None]; W = np.zeros((1, len(BONE)))
    for b, w in XG_CUON.items(): W[0, list(BONE).index(b)] = w
    P = np.zeros_like(W); P[0, list(BONE).index("pelvis")] = 1; ghi_trong_so(o, list(BONE), W * (1 - u) + P * u)


def tach_cuon(o):
    """Tach cuon chan (thuoc tinh cuon_) ra khoi SAM_vat da nuong thanh vat rieng, chung vat lieu va anh."""
    q = copy(o, "SAM_cuon_chan"); q.data.name = "SAM_cuon_chan"
    for x, giu in ((o, False), (q, True)): b = bmesh.new(); b.from_mesh(x.data); y = b.verts.layers.float["cuon_"]; bmesh.ops.delete(b, geom=[v for v in b.verts if (v[y] > .5) != giu], context="VERTS"); b.to_mesh(x.data); b.free(); x.data.update()
    gan_cuon(q); return q


# ================================================================== 8. dung
NHOM, LONG = [], None
if arg("ra"): import bo_dung; bo_dung.PARTS = arg("ra"); os.makedirs(arg("ra"), exist_ok=True)          # thu: ghi phan da dung vao thu muc khac
if "trongso" in AR:          # chi uon lai tam va thay trong so tren ban da nuong
    KQ = [o for o in load_part("vat") if o.type == "MESH"] if not arg("ra") else None
    if KQ is None: bo_dung.PARTS = os.path.join(HERE, "parts"); KQ = [o for o in load_part("vat")]; bo_dung.PARTS = arg("ra")
    O_ = {o.name.split(".")[0]: o for o in KQ}; gan_het(O_["SAM_vat"], O_["SAM_long_thu"]); gan_cuon(O_["SAM_cuon_chan"]); [bpy.data.objects.remove(o) for o in QUAN.values()]; finish("vat", KQ, 12000); bao("xong trongso"); sys.exit(0)
if "ve" in AR: ve_long(); sys.exit(0)
GIU = {}
if "longmoi" in AR:          # giu nguyen SAM_vat, SAM_cuon_chan da nuong, chi dung lai tam long thu va ve lai anh cua no
    GIU = {o.name.split(".")[0]: o for o in load_part("vat")}; o = GIU.pop("SAM_long_thu"); m = list(o.data.materials); bpy.data.objects.remove(o); [bpy.data.materials.remove(x) for x in m]; [bpy.data.images.remove(x) for x in list(bpy.data.images) if "long" in x.name]
def nhom(ten, hi, lo, td):
    """Gop ban cao moi nhom thanh MOT vat: bo nuong ban tia vao tung vat cho moi diem anh, de roi hang tram vat thi cham gap hang chuc lan."""
    hi = [join(hi, ten + "_high")] if len(hi) > 1 else hi; NHOM.append([lo, hi, td]); bao("%-8s ban cao %dk, ban thap %d" % (ten, sum(tris(o) for o in hi) / 1000, tris(lo)))
def cung(lo, ten): lo = join(lo, ten) if isinstance(lo, list) else lo; rigid(lo, "pelvis"); return lo
def lam_tam():
    for i, k in enumerate(VT):
        if not arg("mot") or k in arg("mot").split(","): nhom(k, *tam_kusazuri(k, i), 1.)
def lam_long(): global LONG; LONG = long_thu(); bao("long thu", tris(LONG))
def lam_tui(): hi, lo, (p, n) = tui_vai(); nhom("tui vai", hi, cung(lo, "TuiVai"), .95); hi, lo = nut_hoa("NoTui", p, n, r=.0018, co=.0165, treo=.012, duoi=.010, tua=.020, doan=6, seed=4, mau="#6B6252"); nhom("no", hi, cung(lo, "NoTui"), .9); hi, lo = tui_da(); nhom("tui da", hi, cung(lo, "TuiDa"), .95)
for k, f in dict(tam=lam_tam, vai=lambda: nhom("vai lot", *vai_lot(), .62), long=lam_long, bau=lambda: nhom("bau", *bau_nuoc(), 1.1), tui=lam_tui, cuon=lambda: nhom("cuon", *cuon_chan(), .74)).items():
    if not lam(k): continue
    try: f()
    except Exception:
        if not NHANH: raise
        import traceback; traceback.print_exc()
bao("ban cao %.0fk tam giac, ban thap %d" % (sum(tris(o) for _, h, _ in NHOM for o in h) / 1000, sum(tris(l) for l, _, _ in NHOM)))


# ================================================================== 9. nuong, luu
if not NHANH:
    KQ = []
    if NHOM: o = nuong_bo("vat", [tuple(x) for x in NHOM], CO, khu_rang=RANG, ao=int(arg("ao", 24))); [bpy.data.objects.remove(q) for _, h, _ in NHOM for q in h]; o.name = o.data.name = "SAM_vat"; KQ += [tach_cuon(o)] if "cuon_" in o.data.attributes else []; KQ.append(o); gan_het(o, LONG)
    if LONG: KQ.append(LONG)
    if GIU: gan_het(GIU["SAM_vat"], LONG); KQ = [GIU["SAM_cuon_chan"], GIU["SAM_vat"], LONG]
    if GIU or (not CHI and not arg("mot")): [bpy.data.objects.remove(o) for o in QUAN.values()]; QUAN = {}; finish("vat", KQ, 12000)
else:
    for lo, hi, _ in NHOM:
        gan_cuon(lo) if "cuon_" in lo.data.attributes else gan_het(lo)
        if "thap" in AR: lo.data.materials.clear(); lo.data.materials.append(_vl(lambda ten: Nut(ten).xong((.25, .27, .30), .6))) if False else lo.data.materials.append(Nut("x").xong((.25, .27, .30), .6)); [setattr(o, "hide_render", True) for o in hi]
        else: lo.hide_render = True
def do_xuyen():
    """So do: o moi tu the, dinh ban thap chim vao quan / giay bao nhieu (mm), cach truc bao kiem bao nhieu (mm, than bao day khoang 19)."""
    from mathutils.bvhtree import BVHTree
    QU = [o for o in (QUAN or {o.name: o for o in load_part("chan")}).values() if o.name.split(".")[0] in ("SAM_quan", "SAM_che_dui", "SAM_giay", "SAM_ong_chan")]; ten, S = list(BONE), SAM["saya"]
    def the_cua(o, G): W = doc_trong_so(o, ten); R = np.stack([np.asarray(G[b][0]) for b in ten]); T = np.stack([np.asarray(G[b][1]) - np.asarray(G[b][0]) @ np.asarray(GOC[b]) for b in ten]); return np.einsum("vb,bij,vj->vi", W, R, verts(o)) + W @ T
    DS = [(l.name, l) for l, _, _ in NHOM] + ([("long", LONG)] if LONG else [])
    for t in ("goc", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay"):
        G = giai(THE[t]); cay = [(o.name, BVHTree.FromPolygons([tuple(p) for p in the_cua(o, G)], [tuple(p.vertices) for p in o.data.polygons])) for o in QU]; Rp, Pp = (np.asarray(x) for x in G["pelvis"]); m0, h0 = Rp @ (S["mieng"] - GOC["pelvis"]) + Pp, Rp @ S["huong"]; kq = []
        for k, o in DS:
            P = the_cua(o, G); x = {}
            for n, c in cay:
                d = np.array([((Vector(p) - q[0]).dot(q[1]) if (q := c.find_nearest(Vector(p), .12))[0] is not None else .12) for p in P]); b = d < -.004
                if b.any(): x[n[4:]] = "%d(%d%%)" % (-1000 * d.min(), 100 * b.mean())
            q = P - m0; l = np.clip(q @ h0, 0, S["dai"]); x["saya"] = "%.0f" % (1000 * np.linalg.norm(q - l[:, None] * h0, axis=1).min()); kq.append(k.replace("Vat_", "") + " " + " ".join("%s:%s" % z for z in x.items()))
        bao("  DO %-9s" % t, " | ".join(kq))
if "do" in AR and NHANH: do_xuyen()
bao("xong dung")


# ================================================================== 10. kiem va chup
if "nguoi" in AR: nguoi()
if arg("them"): [load_part(b) for b in arg("them").split(",")]
CAN = dict(tr=dict(center=(0, -.1, .80), width=.72, dir=(0, -1, .08)), trai=dict(center=(.08, -.05, .78), width=.70, dir=(.9, -1, .12)), hong=dict(center=(.10, 0, .78), width=.70, dir=(1, .12, .1)), phai=dict(center=(-.08, -.03, .82), width=.66, dir=(-1, -.9, .12)), sau=dict(center=(0, .05, .82), width=.66, dir=(-.35, 1, .1)), sau2=dict(center=(.05, .05, .80), width=.66, dir=(.8, 1, .1)),
           c_cuon=dict(center=(.03, .15, 1.13), width=.56, dir=(-.1, 1, .25)), c_cuon2=dict(center=(.03, .12, 1.12), width=.56, dir=(.9, 1, .35)), c_cuon3=dict(center=(.03, .12, 1.12), width=.56, dir=(-.9, .8, .1)), c_tam=dict(center=(-.06, -.2, .86), width=.24, dir=(-.2, -1, .12)), c_long=dict(center=(.17, -.14, .72), width=.34, dir=(.8, -1, .15)), c_longd=dict(center=(.20, -.12, .58), width=.16, dir=(.8, -1, .15)), c_bau=dict(center=(-.115, -.24, .94), width=.24, dir=(-.5, -1, .1)), c_tui=dict(center=(-.16, .09, .965), width=.26, dir=(-.9, .75, .15)), c_tren=dict(center=(.08, -.18, .99), width=.20, dir=(.35, -1, .1)))
for c in [c for c in arg("chup", "").split(",") if c]:
    ten, the = (c.split("@") + ["goc"])[:2]; shoot("vat_%s_%s%s" % (ten, the, "_n" if NHANH else ""), ten if ten in VIEW else "front", px=int(arg("px", 900)), the=the, compare=False, **({} if ten in VIEW else {**CAN[ten], **({} if the == "goc" else dict(theo="pelvis"))}))
bao("XONG HET")
