"""Leo thang, phan dung chung cho ThangLen, ThangXuong, ThangDung (hai file kia nap file nay).
Thang dung: thanh ngang tron ban kinh 2 cm, cach nhau 30 cm, trong mat phang y = -.45; nhan vat nhin ve -Y, goc o do cao cua thanh duoi ban chan thap.
Tu the "pha 0": chan trai thanh 0, chan phai thanh 1, tay phai thanh 4, tay trai thanh 5. "pha 1" = soi guong trai phai, cao hon 30 cm.
Mot `tu the` o day = dict(hong, pelvis, spine_01, spine_03, spine_05 = gia tri TONG (khong phai cong them), nhin = (quay trai +, ngua len +, nghieng), tay_l/r = (co tay, huong ban tay, long ban tay, do nam, huong khuyu), ban_l/r = (co chan, got, goc mui chan, dau goi, nen))."""
import math, numpy as np, don_danh as DD
from khung import *
GHI = "Leo thang len, lap: moi vong len hai bac (60 cm). Chan day nguoi len, tay giu nguoi sat thang; tay nay va chan kia di gan cung luc, tay roi truoc va toi truoc. Khung 0 = pha 0, khung 16 = pha 1. File do may sinh, muon chinh thi sua don/thang_len_tk.py roi chay: python chay.py thiet_ke_don.py thang_len"
CACH, BAC, BK = .45, .30, .020          # mat phang thang, khoang cach hai thanh, ban kinh thanh
X_TAY, X_CHAN, LUI = .152, .130, .110          # tam ban tay, co chan cach giua thang; thanh nam duoi long ban chan, truoc co chan LUI met
CUI = (.50, .30, -1.)          # huong khuyu (truc nguc, tay trai): xuong duoi, hoi ra ngoai
NAM = dict(h=.0665, q=.0350, a=.42, b=.11, do=.60)          # truc thanh trong ban tay (giai bang luoi ban tay that, don6/kq/tl_nam2.py): cach co tay h met doc ban tay, q met ra phia long ban tay, vat cheo a rad trong long ban tay; do = do nam ngon


def em(K):
    """Duong cong tron bac hai (spline) qua cac khoa [(khung, gia tri)], hai dau dung im."""
    t = np.array([k for k, _ in K], float); y = np.array([np.atleast_1d(np.asarray(v, float)) for _, v in K]); n = len(t); h = np.diff(t); A = np.zeros((n, n)); B = np.zeros_like(y); A[0, 0] = A[-1, -1] = 1.
    for i in range(1, n - 1): A[i, i - 1], A[i, i], A[i, i + 1] = h[i], 2 * (h[i - 1] + h[i]), h[i - 1]; B[i] = 3 * (h[i] * (y[i] - y[i - 1]) / h[i - 1] + h[i - 1] * (y[i + 1] - y[i]) / h[i])
    m = np.linalg.solve(A, B)
    def f(x):
        if x <= t[0]: return y[0].copy()
        if x >= t[-1]: return y[-1].copy()
        i = int(np.searchsorted(t, x, side="right") - 1); u = (x - t[i]) / h[i]; return (2 * u ** 3 - 3 * u ** 2 + 1) * y[i] + (u ** 3 - 2 * u ** 2 + u) * h[i] * m[i] + (3 * u ** 2 - 2 * u ** 3) * y[i + 1] + (u ** 3 - u ** 2) * h[i] * m[i + 1]
    return f


def em_vong(K, n):
    """Nhu em() nhung lap vong n khung (khoa dau khong can nhac lai o cuoi)."""
    f = em([(a - n, v) for a, v in K] + list(K) + [(a + n, v) for a, v in K]); return lambda x: f(x % n)


song1 = lambda f, n, a, dinh: a * math.cos(2 * math.pi * (f - dinh) / n)


# ------------------------------------------------------------------ ban tay nam thanh ngang
def nam(x, z, e, xa=0., len_=0.):
    """TAY TRAI nam thanh co tam (x, -CACH, z); e = ban tay ngua len bao nhieu do so voi mat ngang (90 = dung dung) -> (co tay, huong ban tay h, long ban tay q). xa, len_ = tach khoi thanh ve phia nguoi, len tren (m)."""
    a, b = NAM["a"], NAM["b"]; u = V(math.sin(a) * math.cos(b), math.cos(a) * math.cos(b), math.sin(b)); v = don(V(1, 0, 0) - u * u[0]); L_ = np.stack([u, v, cheo(u, v)], 1); e = math.radians(e); uw = V(-1, 0, 0); vw = V(0, -math.cos(e), math.sin(e)); W = np.stack([uw, vw, cheo(uw, vw)], 1)
    B = W @ L_.T; return V(x, -CACH + xa, z + len_) - B @ V(NAM["h"], 0, NAM["q"]), B[:, 0], B[:, 2]          # cot cua B: h, t, q (h x t = q o tay trai)


# ------------------------------------------------------------------ ban chan dat tren thanh ngang
def de_chan(x, z, got, yaw, lui=LUI):
    """CHAN TRAI dat long ban chan len thanh co tam (x + ..., -CACH, z), got nhac `got` do (am = got ha thap hon mui) -> khop co chan."""
    a = GOC["foot_l"]; R = goc3(z=yaw) @ goc3(x=got); return V(x, -CACH, z) + BK * (R @ V(0, 0, 1)) * (0, 1, 1) + (R @ V(0, lui, a[2])) * (0, 1, 1)


def khoa_chan(s, co, got, yaw):
    """vi tri that cua co chan + goc got + goc mui chan -> gia tri khoa chan_s (nguoc lai cua DD.ban_chan)"""
    a, b = GOC["foot_" + s], GOC["ball_" + s]; N = goc3(z=yaw); R = N @ goc3(x=got); tru = (b if got >= 0 else V(a[0], a[1] + .055, 0)) * (1, 1, 0) + (0, 0, b[2] if got >= 0 else 0); p = co - N @ (tru - a) - R @ (a - tru); return (p[0], p[1], p[2] - a[2], yaw)


# ------------------------------------------------------------------ tu the <-> khoa cua may
_lat = V(-1, 1, 1)
def guong(P, cao=0.):
    """Soi guong trai phai mot tu the, nang len `cao` met."""
    d = V(0, 0, cao); r = dict(hong=P["hong"] * _lat + d, nhin=(-P["nhin"][0], P["nhin"][1], -P["nhin"][2]))
    for b in ("pelvis", "spine_01", "spine_03", "spine_05"): r[b] = np.asarray(P[b], float) * (1, -1, -1)
    for s, t in ("lr", "rl"):
        p, h, q, c, k = P["tay_" + t]; r["tay_" + s] = (p * _lat + d, h * _lat, q * _lat, c, np.asarray(k, float) * _lat); p, g, y, k, z = P["ban_" + t]; r["ban_" + s] = (p * _lat + d, g, -y, np.asarray(k, float) * _lat, z + cao)
    return r


Q_ = DD.goc_the("khong")
def goc_kenh(b, v):
    """goc tong (x, y, z) do cua xuong b -> gia tri kenh cong them vao the goc"""
    M = Q_["T"]["xoay"].get(b, np.eye(3)).T @ goc3(*v); return (math.degrees(math.atan2(M[2, 1], M[2, 2])), -math.degrees(math.asin(max(-1., min(1., M[2, 0])))), math.degrees(math.atan2(M[1, 0], M[0, 0])))


def dung(ten, n, dich, the_, **them):
    """the_(f) -> tu the o khung f (-1 .. n + 1) -> THAN day du: mot khoa moi khung, co va dau giai theo huong nhin, goc van cang tay giai theo ban tay that."""
    F = list(range(-1, n + 2)); D = dict(ten=ten, n=n, the="khong", lap=True, dich=dich, pha={}, **them); K = {k: [] for k in ("hong", "pelvis", "spine_01", "spine_03", "spine_05", "neck_01", "head") + tuple(k + s for k in ("bam_", "diem_", "long_", "cui_", "ngon_", "ban_", "canh_", "chan_", "got_", "goi_", "nen_") for s in "lr")}
    g = lambda v, k=5: tuple(round(float(x), k) for x in np.atleast_1d(v)); g1 = lambda v: round(float(v), 4)
    for f in F:
        P = the_(f); K["hong"].append((f, g(P["hong"] - V(*Q_["T"]["hong"]))))
        for b in ("pelvis", "spine_01", "spine_03", "spine_05"): K[b].append((f, g(goc_kenh(b, P[b]), 4)))
        for s in "lr":
            p, h, q, c, k = P["tay_" + s]; K["diem_" + s].append((f, g(p))); K["long_" + s].append((f, g((*h, *q)))); K["cui_" + s].append((f, g(k, 4))); K["ngon_" + s].append((f, g1(c))); K["bam_" + s].append((f, 1.)); K["canh_" + s].append((f, (40., 20., 0., 70.)))
            p, got, y, k, z = P["ban_" + s]; K["chan_" + s].append((f, g(khoa_chan(s, p, got, y)))); K["got_" + s].append((f, g1(got))); K["goi_" + s].append((f, g(k, 4))); K["nen_" + s].append((f, g1(z)))
        E = {k: [(f, v[-1][1])] for k, v in K.items() if v and k not in ("neck_01", "head", "ban_l", "ban_r")}; yw, pt, rl = P["nhin"]; H = goc3(x=-pt, y=rl, z=yw); w = {"neck_01": np.zeros(3), "head": np.zeros(3)}          # mat nhin: chia cho co va dau
        for _ in range(9):
            G = DD.the_o(Q_, {**E, **{b: [(f, goc_kenh(b, w[b]))] for b in w}}, f)[1]; M = G["head"][0].T @ H; e = np.degrees([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / 2; w["neck_01"] += .42 * e; w["head"] += .58 * e
        for b in w: K[b].append((f, g(goc_kenh(b, w[b]), 4)))
        for s in "lr": K["ban_" + s].append((f, g((max(-88., min(84., DD.goc_ban(s, G)[0])), 0., 0.), 3)))
    return {**D, **K}


# ------------------------------------------------------------------ nhip leo len. Chan trai va tay phai di trong nua vong dau; nua sau la ban soi guong
N_LEN = 32
HONG = V(0, .050, -.103)          # hong o pha 0, so voi khi dung: lui khoi thang, thap xuong vi ban chan o truoc hong
def _than(f):
    """Hong va than, f tinh tu pha 0 (co the le, am): phan lap lai moi nua vong + phan doi ben."""
    c1 = lambda a, d: song1(f, 32, a, d); c2 = lambda a, d: song1(f, 16, a, d)
    z = BAC * f / 16 - .0285 * (math.sin(2 * math.pi * (f - .6) / 16) + math.sin(2 * math.pi * .6 / 16)) + .004 * (math.sin(4 * math.pi * (f - 1.5) / 16) + math.sin(4 * math.pi * 1.5 / 16))          # nhanh nhat khi chan tru dang duoi, cham lai (khong dung) luc doi chan
    return dict(hong=HONG + V(c1(-.041, 8.4), .008 + c2(.018, 8.5), z), pelvis=(-1.5 + c2(2.5, 1), c1(-6.2, 10.2), c1(-5.5, 8.6)), spine_01=(0 + c2(-1, 2), c1(3.6, 10.4), c1(3.2, 9)), spine_03=(0 + c2(-1, 2.5), c1(3.8, 10.8), c1(4.4, 9.4)), spine_05=(0 + c2(-.8, 3), c1(2.4, 11.2), c1(4.4, 9.8)), nhin=(c1(-4.5, 7.5), 23 + c2(2.5, 12), c1(1.5, 11)))


NGUA = lambda dz: 46 + 92 * dz          # ban tay nam thanh cao hon vai dz met thi ngua len bao nhieu do
def _cao_vai(f): return 1.335 + _than(f)["hong"][2] - HONG[2]


# tay (viet cho tay TRAI, thoi gian u = 0 o pha ma tay do sap roi thanh): roi o 1, toi o 11, nam chat o 12.5; vi tri tuong doi so voi thanh cu: xa = ra khoi mat phang thang, cao = len
T_TAY = em([(.6, (0, 0, 0)), (1.3, (.010, -.002, .001)), (2.2, (.036, .014, .004)), (3.4, (.064, .070, .010)), (5.8, (.118, .290, .022)), (8.3, (.102, .530, .014)), (10.0, (.042, .590, .003)), (11.3, (.003, .592, 0)), (12.8, (0, .600, 0))]); T_NGON = em([(-1.5, NAM["do"]), (0, NAM["do"]), (.9, .32), (2.1, -.08), (5.5, .15), (8.3, -.05), (10.2, -.12), (11.3, .02), (12.3, .46), (13.3, .62), (15, NAM["do"])])
T_NGUA = em([(1.4, 0), (4.0, .8), (6, 1), (8.3, .9), (11.3, 0)]); T_VAY = em([(1, 42), (4, 52), (6.2, 65), (8.4, 79), (11, 75)])          # ban tay tre sau co tay luc nhac len, roi ngua ra don thanh tren
def _tay(u, ben=0.):
    """u trong [0, 32): tay trai, khung thu u cua vong rieng; thanh dang nam o z = 4 bac luc u = 0 -> (co tay, h, q, do nam, khuyu). ben = +1 tay phai, -1 tay trai: hai tay khong di giong het nhau"""
    u = u % 32; gi = math.sin(math.pi * min(1, max(0, (u - 1) / 11))) ** 2; u = u + .35 * ben * gi; xa, cao, ra = T_TAY(u) * (1 + .09 * ben * gi, 1, 1 + .5 * ben * gi); k = 0 if u < 6 else 1; e0, e1 = NGUA(4 * BAC - _cao_vai(min(u, 2.))), NGUA(6 * BAC - _cao_vai(max(u, 10.5))); w = DD.muot((u - 1.5) / 9); e = e0 * (1 - w) + e1 * w; t = float(T_NGUA(u)[0]); e = e * (1 - t) + float(T_VAY(u)[0]) * t; n = float(T_NGON(u)[0]); p, h, q = nam(X_TAY + ra, 4 * BAC, e, xa, cao); return p, h, q, n, (CUI[0] + .22 * gi, *CUI[1:])


# ban chan TRAI: roi thanh o 3, toi o 13; cot: y, z cua co chan so voi luc dat, lech ra ngoai
T_CHAN = em([(3.0, (0, 0, 0)), (4.8, (.090, .105, .004)), (7.3, (.170, .340, .006)), (9.8, (.135, .580, .002)), (11.6, (.050, .635, 0)), (13.0, (0, .600, 0))])
T_GOT = em_vong([(0, 5), (3, 21), (5, 35), (7.3, 25), (9.6, 4), (11.6, -7), (13.0, -4), (15, -9), (19, -8), (25, -5), (29, -1)], 32)
T_GOI = em_vong([(0, .32), (3, .48), (6.5, .84), (10, .82), (14, .83), (20, .80), (26, .48)], 32)
def _chan(u, ben=0.):
    """u = khung trong vong rieng cua chan trai, u = 0: dang o thanh 0"""
    u = u % 32; gi = math.sin(math.pi * min(1, max(0, (u - 3) / 10.5))) ** 2; u = u - .3 * ben * gi; y, z, ra = T_CHAN(u) * (1 + .05 * ben * gi, 1, 1); g = float(T_GOT(u)[0]); yaw = 12 - 5 * math.sin(math.pi * min(1, max(0, (u - 3) / 10))); gs = g
    p = de_chan(X_CHAN, 0, g, yaw) + V(ra, y, z); return p, g, yaw, (float(T_GOI(u)[0]), -1, .12), BK if u < 8 else 2 * BAC + BK


def _mot_ben(f):
    """Tu the o khung f bat ky cua vong leo len (f = 0: pha 0)."""
    v = math.floor(f / 32); u = f - 32 * v; d = V(0, 0, 2 * BAC * v); P = _than(f); nang = lambda b, k: (b[0] + V(0, 0, k), *b[1:])
    P["tay_r"] = guong_tay(nang(_tay(u, 1.), d[2])); w = u + 16; P["tay_l"] = nang(_tay(w, -1.), d[2] + (2 * BAC if w >= 32 else 0) - BAC)          # tay trai = tay phai cham nua vong
    l = nang(_chan(u, -1.), d[2]); P["ban_l"] = (*l[:4], l[4] + d[2]); k = d[2] + (2 * BAC if w >= 32 else 0) - BAC; r = nang(_chan(w, 1.), k); P["ban_r"] = (r[0] * _lat, r[1], -r[2], V(*r[3]) * _lat, r[4] + k); return P


def guong_tay(b): return (b[0] * _lat, b[1] * _lat, b[2] * _lat, b[3], V(*b[4]) * _lat)


pha0 = lambda: _mot_ben(0.)
if __name__ != "thang":
    THAN = dung("Thang_Len", N_LEN, (0, 0, 2 * BAC), _mot_ben, thang=dict(cach=CACH, tu=-2, z0=0, lo=True))
