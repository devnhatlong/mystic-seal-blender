"""Bo dong tac TN_ ("tu nhien"), dung chung cho moi nhan vat tren bo xuong Manny.
  - Dung moi theo anh chup nguoi that: dung, di, thu, ngoi rinh, nhay, ca luc cam kiem khien lan tay khong.
  - Muon chan va than cua dong tac goc, chi doi cach cam (mang): chay, cau thang, lan, moi don danh, do, trung don. Khien nam tay cam o giua; luc chi mang kiem thi mui kiem chi ra truoc.

  python chay.py bo_tn.py                 -> sinh lai moi file don/tn_*.py
  python chay.py bo_tn.py TN_Di TN_Ngoi   -> chi sinh lai may dong tac nay, kem bang so do (khop qua tam, tay lun vao than, chan truot)

Muon chinh: tu the dung / thu / ngoi nam trong khung.py (THE["tn_dung"], ["tn_thu"], ["tn_ngoi"], ["khong_tn"], ["khong_ngoi"]); nhip va do manh cua tung dong tac nam trong cac ham ben duoi. KHONG sua tay cac file don/tn_*.py.
Nhan vat nhin ve -Y, ben trai la +X, 30 khung / giay. Kenh (hong, pelvis, tay_r, canh_l...) xem dau file don_danh.py."""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import don_danh as DD
from khung import *
from buoc_di import buoc_chan, chan_goc, dat_co_chan, LD, LC
GOC_THE = {False: "tn_dung", True: "khong_tn"}          # tay khong? -> the goc cua moi dong tac trong bo
TAY_KIEM, TAY_KHONG = ("tay_l", "khuyu_l", "tay_r", "khuyu_r", "luoi", "khien", "cuon"), ("canh_l", "canh_r", "ban_l", "ban_r", "ngon_l", "ngon_r")
CHAN = ("chan_l", "chan_r", "got_l", "got_r", "goi_l", "goi_r")
v_ = lambda *a: np.array(a, float)
tr = lambda a: tuple(round(float(x), 5) for x in np.atleast_1d(a))


# ================================================================== gia tri kenh cua mot tu the
def eu(R):
    """Nguoc cua goc3."""
    return np.degrees(v_(math.atan2(R[2, 1], R[2, 2]), math.asin(max(-1, min(1, -R[2, 0]))), math.atan2(R[1, 0], R[0, 0])))


_KT = {}
def kenh_the(ten):
    """Tu the trong THE -> gia tri tung kenh, tinh so voi the goc cua bo (GOC_THE)."""
    if ten in _KT: return dict(_KT[ten])
    kh = DD.la_khong(ten); A, B = DD.goc_the(GOC_THE[kh]), DD.goc_the(ten); a, b = A["T"], B["T"]; I = np.eye(3); K = dict(hong=V(*b["hong"]) - V(*a["hong"]))
    for x in DD.THAN: K[x] = eu(a["xoay"].get(x, I).T @ b["xoay"].get(x, I))
    for s in "lr":
        F = b["ban_chan"][s]; yaw = math.degrees(math.atan2(F[1, 0], F[0, 0])); h = math.degrees(math.atan2(F[2, 1], F[2, 2])); K["chan_" + s] = v_(*dat_co_chan(s, b["co_chan"][s], h, yaw)); K["got_" + s] = v_(h); K["goi_" + s] = don(b["goi"][s])
    if kh:
        for x in TAY_KHONG: K[x] = B[x]
    else:
        for x in ("tay_l", "tay_r", "khuyu_l", "khuyu_r", "luoi"): K[x] = B[x]
        K["khien"] = eu(khung3(B["khien_u"], B["khien"]) @ khung3(A["khien_u"], A["khien"]).T); K["cuon"] = v_(UP_CHIEN if ten == "chien" else b["cuon"])
    _KT[ten] = K; return dict(K)


UP_CHIEN = up_cang(30)          # the chien dau khi khien co tay cam o giua: cang tay trai up 30 do, nam dam dua ra truoc, khien dung ngay truoc nam tay
def huong_kiem(D, lech, ngua):
    """Dat huong mui kiem theo huong NGUOI DI chu khong theo nguc: lech(f) do (+ ra ngoai, - vao trong), ngua(f) do (+ len, - chuc xuong). Nguc co lac thi mui kiem van chi ra truoc."""
    Q = DD.goc_the(D["the"]); n = D["n"]; E = {k: v for k, v in D.items() if k != "luoi"}; K = []
    for f in (range(-1, n + 2) if D["lap"] else range(n + 1)):
        g = f % n if D["lap"] else f; a, b = math.radians(lech(g)), math.radians(ngua(g)); K.append((f, tr(DD.the_o(Q, E, g)[1]["spine_05"][0].T @ v_(-math.sin(a) * math.cos(b), -math.cos(a) * math.cos(b), math.sin(b)))))
    return {**D, "luoi": K}


def do_kiem(D, f):
    """(lech, ngua) do cua mui kiem so voi huong nguoi di, o khung f."""
    d = DD.the_o(DD.goc_the(D.get("the", "chien")), D, f)[1]["hand_r"][0] @ KIEM["huong"]; return math.degrees(math.atan2(-d[0], -d[1])), math.degrees(math.asin(max(-1, min(1, d[2]))))


LECH_KIEM = -5.          # do: mui kiem chi ra truoc, chech vao trong mot chut, o moi dong tac chi cam kiem ma khong chem
def khep_kiem(D, giu=.2, ngua=(0., 1.), muc=None, them=None):
    """Keo mui kiem dang xoe ra ngoai hoac vat ngang vao trong ve huong LECH_KIEM: chi giu lai `giu` phan do lech (cho con nhip tay); ngua = (cong them, he so) cho do ngua; them = [(khung, do)] nang mui kiem them o vai khung; muc(f) 0..1 = keo bao nhieu (bo trong = luon luon)."""
    n = D["n"]; K = []; E = {k: v for k, v in D.items() if k != "chi_kiem"}
    for f in range(-1, n + 2) if D.get("lap") else range(n + 1):
        y, p = do_kiem(E, f % n if D.get("lap") else f); y2 = LECH_KIEM + (y - LECH_KIEM) * giu; K.append((f, (round(y2, 2), round(ngua[0] + ngua[1] * p + (float(DD.cong(them, f)[0]) if them else 0.), 2), round(muc(f), 3) if muc else 1.)))
    return vua_co_tay({**D, "chi_kiem": K})


TAM_TAY = ((-78., 80.), (-60., 68.), (-34., 24.))          # co tay phai duoc phep: up / ngua, gap, nghieng (do), chua mot chut truoc nguong canh bao
def vua_co_tay(D):
    """Khung nao keo kiem ve phia truoc lam co tay qua tam nguoi that (lan, nga, giat nguoi): truoc het nang / ha mui kiem mot chut cho co tay de chiu, van khong du thi keo it lai. Ca hai duoc lam muot quanh khung do cho khoi giat."""
    Q = DD.goc_the(D.get("the", "chien")); K = D["chi_kiem"]; n = D["n"]; lap = D.get("lap"); E = {k: v for k, v in D.items() if k != "chi_kiem"}; kep = lambda p: max(-85., min(85., p))
    def qua(f, k, w, d=0.): G = DD.the_o(Q, {**E, "chi_kiem": [(f, (k[0], kep(k[1] + d), w))]}, f)[1]; return sum(max(0., a - x, x - b) for x, (a, b) in zip(DD.goc_ban("r", G), TAM_TAY) if x == x)
    M, N = [], []
    for f, k in K:
        g = f % n if lap else f; w, d = 1., 0.
        if qua(g, k, k[2]) > .5:
            lech = abs(do_kiem(E, g)[0] - k[0]); _, w, d = min((max(0., qua(g, k, k[2] * u, x) - .5) * 12 + (1 - u) * lech + abs(x) * .15, u, x) for u in np.linspace(0, 1, 11) for x in range(-24, 25, 6))
        M.append(w); N.append(d)
    r = 4; dem = lambda x: np.concatenate([x[1:n + 1][-r - 1:], x[1:n + 1], x[1:n + 1][:r + 2]]) if lap else np.pad(x, r, "edge")          # dong tac lap: khoa chay tu khung -1 toi n + 1, chu ky n
    M, N = np.array(M), np.array(N, float); g = np.exp(-np.linspace(-2, 2, 2 * r + 1) ** 2); g /= g.sum(); P = dem(M); H = np.array([P[i:i + 2 * r + 1].min() for i in range(len(M))]); H = np.convolve(dem(H), g, "valid"); N = np.convolve(dem(N), g, "valid")
    return {**D, "chi_kiem": [(f, (k[0], round(float(kep(k[1] + d)), 2), round(float(k[2] * min(w, h)), 3))) for (f, k), h, w, d in zip(K, H, M, N)]}


def luc(D, f):
    """Gia tri moi kenh cua dong tac D o khung f."""
    K = kenh_the(D["the"]); return {**K, **{k: DD.cong(D[k], f) for k in K if k in D}}


def dong(ten, n, gt, lap=False, **them):
    """gt(f) -> dict kenh: ghi day tung khung."""
    F = range(-1, n + 2) if lap else range(n + 1); K = {}
    for f in F:
        for k, x in gt(f).items(): K.setdefault(k, []).append((f, tr(x)))
    return dict(ten=ten, n=n, the=GOC_THE["TayKhong" in ten], lap=lap, pha=them.pop("pha", {}), **{k: v if max(np.abs(np.subtract(a[1], v[0][1])).max() for a in v) > 1e-5 else [v[0], v[-1]] for k, v in K.items()}, **them)


def cong_vao(K, **them):
    K = dict(K)
    for k, x in them.items():
        if k in K: K[k] = K[k] + np.asarray(x, float)
    return K


C = lambda f, n, lan=1, dinh=0.: math.cos(2 * math.pi * lan * (f - dinh) / n)          # song lap: `lan` nhip moi vong, cao nhat o khung `dinh`


# ================================================================== dung tho, ngoi, thu: tu the dung yen co nhip tho
def nhip_tho(K, f, n, lan, tho=1., dua=1., kh=False, nhin=0.):
    """Tho: nguc no ra, vai nhac nhe, tay theo sau mot chut; nguoi dua cham tu chan nay sang chan kia, hai ban chan dung yen."""
    t = lambda tre=0: C(f, n, lan, n / lan * .42 + tre); d = lambda tre=0: dua * C(f, n, 1, n * .30 + tre)
    K = cong_vao(K, hong=(.011 * d(), .003 * C(f, n, 1, n * .1) * dua, .0022 * t()), pelvis=(.3 * tho * t(2), -1.0 * d(3), .9 * d(6)), spine_01=(-.3 * tho * t(1), .8 * d(5), 0), spine_03=(-.9 * tho * t(2), .5 * d(7), .5 * d(9)), spine_05=(-1.1 * tho * t(4), 0, .4 * d(11)),
        neck_01=(.8 * tho * t(7), -.3 * d(9), -.6 * d(8) + .35 * nhin), head=(1.1 * tho * t(9) + .6 * d(20), .3 * d(14), -.9 * d(10) + .65 * nhin), clavicle_l=(0, -1.5 * tho * t(3), 0), clavicle_r=(0, 1.5 * tho * t(4), 0))
    if kh: return cong_vao(K, canh_l=(-1.2 * tho * t(5) + .8 * d(8), 1.0 * tho * t(6), .8 * d(10), 1.2 * t(8)), canh_r=(-1.2 * tho * t(6) - .8 * d(8), 1.0 * tho * t(7), -.8 * d(10), 1.2 * t(9)), ban_l=(1. * d(12), 1. * t(12), 0), ban_r=(-1. * d(12), 1. * t(13), 0), ngon_l=.02 * t(10), ngon_r=.02 * t(12))
    return cong_vao(K, tay_r=(.002 * d(8), .004 * d(9) + .003 * tho * t(7), .004 * tho * t(6)), tay_l=(.002 * d(8), -.003 * d(9) + .003 * tho * t(6), .004 * tho * t(5)), luoi=(.008 * d(12), 0, -.020 * tho * t(6) + .006 * d(14)), khien=(.8 * t(9), 0, 1.0 * d(11)))


NHIN_QUANH = [(0, 0), (30, 0), (48, 9), (76, 8), (96, 0), (122, 0), (136, -6), (152, -5), (168, 0), (180, 0)]          # dung: lau lau liec sang trai, sang phai
def dung_tho(kh): K = kenh_the(GOC_THE[kh]); return dong(("TN_TayKhong_" if kh else "TN_") + "DungTho", 180, lambda f: nhip_tho(K, f, 180, 2, 1., 1., kh, float(DD.cong(NHIN_QUANH, f % 180)[0])), True, dich=(0, 0))
def ngoi(kh): K = kenh_the("khong_ngoi" if kh else "tn_ngoi"); return dong(("TN_TayKhong_" if kh else "TN_") + "Ngoi", 120, lambda f: nhip_tho(K, f, 120, 2, .9, .55, kh), True, dich=(0, 0))
def do_khien(): K = kenh_the("tn_thu"); return dong("TN_DoKhien", 120, lambda f: nhip_tho(K, f, 120, 2, .8, .5), True, dich=(0, 0))


# ================================================================== chuyen tu the: gio khien, ha khien, ngoi xuong, dung day
NHOM = {**{k: "than" for k in DD.THAN[:4]}, "neck_01": "dau", "head": "dau", "clavicle_l": "tay_l", "clavicle_r": "tay_r", "hong": "hong"}
def nhom(k): return NHOM.get(k) or ("luoi" if k == "luoi" else "tay_" + ("r" if k.endswith("_r") else "l"))


def chuyen(ten, A, B, n, nhip, buoc, them=None, **kw):
    """Tu kenh A sang kenh B trong n khung. nhip[nhom] = [(khung, phan da di)] cho hong, than, dau, tay_l, tay_r, luoi; buoc[chan] = (khung nhac, khung dat, do cao, got luc nhac). them(f) -> dict cong them."""
    def gt(f):
        K = {}
        for k in A:
            if k in CHAN: continue
            w = float(DD.cong(nhip[nhom(k)], f)[0]); x = A[k] + (B[k] - A[k]) * w; K[k] = don(x) if k in ("khuyu_l", "khuyu_r", "luoi") else x
        for s in "lr":
            a, b, cao, got = buoc[s]; u = min(1., max(0., (f - a) / (b - a))); w = DD.muot(u); p = A["chan_" + s] + (B["chan_" + s] - A["chan_" + s]) * w; p[2] += cao * math.sin(math.pi * u ** .9) if 0 < u < 1 else 0.; g0, g1 = float(A["got_" + s][0]), float(B["got_" + s][0])
            K["chan_" + s] = p; K["got_" + s] = v_(float(DD.cong([(max(0, a - 3), g0), (a + .22 * (b - a), max(g0, got)), (a + .75 * (b - a), g1 * .8 - 4 * (got > 0)), (b, g1)], f)[0])); K["goi_" + s] = don(A["goi_" + s] + (B["goi_" + s] - A["goi_" + s]) * DD.muot((f - a + 2) / (b - a + 2)))
        return cong_vao(K, **(them(f) if them else {}))
    return dong(ten, n, gt, **kw)


nua = lambda f, a, b: math.sin(math.pi * min(1., max(0., (f - a) / (b - a)))) ** 2          # mot nhip len roi xuong trong khoang a..b
def gio_khien(don_):
    return chuyen("TN_GioKhien", luc(don_["TN_DungTho"], 0), luc(don_["TN_DoKhien"], 0), 15, dict(hong=[(0, 0), (2, .04), (9, 1.04), (15, 1)], than=[(0, 0), (1, .03), (9, 1.02), (15, 1)], dau=[(0, 0), (10, 1)], tay_l=[(0, 0), (2, .07), (8.5, 1.02), (13, 1)], tay_r=[(0, 0), (2, .03), (11, 1)], luoi=[(0, 0), (3, .05), (12, 1)]),
        dict(l=(0, 7, .045, 14), r=(5, 13, .035, 22)), lambda f: dict(tay_l=(.13 * nua(f, 0, 8), -.12 * nua(f, 0, 9), 0)), ket_thuc=("TN_DoKhien", 0))          # khien vong ra ngoai roi moi vao truoc mat, khong cat ngang dui


def ha_khien(don_):
    return chuyen("TN_HaKhien", luc(don_["TN_DoKhien"], 0), luc(don_["TN_DungTho"], 0), 22, dict(hong=[(0, 0), (3, .08), (14, .98), (22, 1)], than=[(0, 0), (3, .08), (15, 1)], dau=[(0, 0), (13, 1)], tay_l=[(0, 0), (4, .08), (16, 1.01), (22, 1)], tay_r=[(0, 0), (4, .08), (17, 1)], luoi=[(0, 0), (5, .08), (18, 1)]),
        dict(r=(2, 11, .040, 24), l=(9, 18, .040, 18)), lambda f: dict(tay_l=(.10 * nua(f, 6, 16), -.10 * nua(f, 5, 15), 0)), bat_dau=("TN_DoKhien", 0), ket_thuc=("TN_DungTho", 0))


def ve_dung_tho(don_):
    """Het danh: tu the chien dau (THE["chien"]) tha long ve dung tho, moi chan nhac mot lan."""
    return chuyen("TN_VeDungTho", kenh_the("chien"), luc(don_["TN_DungTho"], 0), 36, dict(hong=[(0, 0), (5, .06), (26, .98), (36, 1)], than=[(0, 0), (4, .05), (24, 1)], dau=[(0, 0), (4, .08), (20, 1)], tay_l=[(0, 0), (5, .05), (24, 1)], tay_r=[(0, 0), (4, .04), (25, 1)], luoi=[(0, 0), (4, .04), (26, 1)]),
        dict(l=(3, 15, .050, 18), r=(17, 29, .050, 26)), ket_thuc=("TN_DungTho", 0), hoa_dau=("TN_ChienDau", 0, 8))          # hoa_dau: mat khien cua TN_ChienDau lech the goc vai do


def ngoi_xuong(kh, don_):
    p = "TN_TayKhong_" if kh else "TN_"; d = lambda f: dict(hong=(0, 0, -.030 * nua(f, 9, 18)), spine_03=(4 * nua(f, 2, 11), 0, 0), pelvis=(5 * nua(f, 1, 11), 0, 0), **({} if kh else dict(tay_l=(.14 * nua(f, 0, 14), 0, 0), tay_r=(-.055 * nua(f, 1, 13), 0, 0))), **(dict(canh_r=(0, 7 * nua(f, 4, 19), 0, 0), canh_l=(0, 4 * nua(f, 4, 19), 0, 0), ban_r=(-5 * nua(f, 4, 19), 0, 0)) if kh else {}))
    D = chuyen(p + "NgoiXuong", luc(don_[p + "DungTho"], 0), luc(don_[p + "Ngoi"], 0), 19, dict(hong=[(0, 0), (2, .05), (12, 1), (19, 1)], than=[(0, 0), (1.5, .08), (10, 1.0), (19, 1)], dau=[(0, 0), (2, .05), (12, 1)], tay_l=[(0, 0), (1.5, .09), (9.5, 1)] if kh else [(0, 0), (3, .06), (14, 1)], tay_r=[(0, 0), (2, .09), (10, 1)] if kh else [(0, 0), (4, .06), (15, 1)], luoi=[(0, 0), (1.5, .08), (11.5, 1)]),          # mui kiem nhac truoc khi nguoi ha xuong, khoi quet san
        dict(l=(1, 9, .050, 16), r=(3, 12, .030, 40)), d, ket_thuc=(p + "Ngoi", 0))
    if kh: return D
    a, b = do_kiem(D, 0), do_kiem(D, 19); return huong_kiem(D, lambda f: a[0] + (b[0] - a[0]) * DD.muot(f / 15) + 3 * nua(f, 1, 13), lambda f: float(DD.cong([(0, a[1]), (4, -22), (7.5, -23), (11, -9), (15, b[1]), (19, b[1])], f)[0]))          # luoi chuc xuong lau hon mot chut roi moi ngang lai: co tay khong be len


def dung_day(kh, don_):
    p = "TN_TayKhong_" if kh else "TN_"; d = lambda f: dict(hong=(0, -.035 * nua(f, 0, 12), 0), spine_03=(3 * nua(f, 0, 10), 0, 0), pelvis=(5 * nua(f, 0, 12), 0, 0), **({} if kh else dict(tay_l=(.06 * nua(f, 1, 14), 0, 0))), **(dict(canh_r=(0, 5 * nua(f, 0, 16), 0, 0), canh_l=(0, 3 * nua(f, 0, 16), 0, 0), ban_r=(-5 * nua(f, 0, 16), 0, 0)) if kh else {}))
    return chuyen(p + "DungDay", luc(don_[p + "Ngoi"], 0), luc(don_[p + "DungTho"], 0), 24, dict(hong=[(0, 0), (3, .08), (15, .97), (24, 1)], than=[(0, 0), (4, .05), (17, .98), (24, 1)], dau=[(0, 0), (4, .08), (16, 1)], tay_l=[(0, 0), (4, .06), (17, 1)], tay_r=[(0, 0), (5, .06), (18, 1)], luoi=[(0, 0), (5, .06), (19, 1)]),
        dict(r=(4, 14, .045, 58), l=(12, 20, .040, 18)), d, bat_dau=(p + "Ngoi", 0), ket_thuc=(p + "DungTho", 0))


# ================================================================== di bo: dang nguoi khoe, chan dang, tay de xa nguoi, danh it
def _song(n, K, **truc):
    """truc[kenh] = ((bien do 1 nhip, khung dinh, bien do 2 nhip, khung dinh), ...) tung truc, cong vao K[kenh]."""
    def gt(f):
        R = dict(K)
        for k, T in truc.items(): R[k] = R[k] + v_(*[sum(t[i] * C(f, n, i // 2 + 1, t[i + 1]) for i in range(0, len(t), 2)) for t in T])
        return R
    return gt


def nhin_cua(D, f):
    """(ngang, len) do: huong mat cua dong tac D o khung f, de dong tac noi tiep giu dung mat nhin do."""
    w = DD.the_o(DD.goc_the(D["the"]), D, f)[1]["head"][0] @ V(0, -1, 0); return math.degrees(math.atan2(w[0], -w[1])), math.degrees(math.asin(w[2]))


def mat_nhin(D, ngang=0., len_=0.):
    """Co va dau bu lai than lac: mat nhin thang toi truoc (do: sang trai +, ngua len +)."""
    Q = DD.goc_the(D["the"]); N, H = [], []; n = D["n"]; ng = ngang if callable(ngang) else lambda f: ngang; le = len_ if callable(len_) else lambda f: len_; F = range(-1, n + 2) if D["lap"] else range(n + 1); E = {k: v for k, v in D.items() if k not in ("_ban_tay", "luoi", "cam")}
    for f in F:
        a, h = np.array(DD.cong(D["neck_01"], f), float), np.array(DD.cong(D["head"], f), float); g = f % n if D["lap"] else f
        for _ in range(6): R = DD.the_o(Q, {**E, "neck_01": [(f, a)], "head": [(f, h)]}, g)[1]["head"][0]; fw = R @ V(0, -1, 0); e = (ng(g) - math.degrees(math.atan2(fw[0], -fw[1])), le(g) - math.degrees(math.asin(fw[2])), math.degrees(math.asin(max(-1, min(1, (R @ V(1, 0, 0))[2]))))); a = a + v_(-.4 * e[1], .3 * e[2], .4 * e[0]); h = h + v_(-.6 * e[1], .5 * e[2], .6 * e[0])
        N.append((f, tr(a))); H.append((f, tr(h)))
    return {**D, "neck_01": N, "head": H}


DUI = [(0, 27), (.1, 23.5), (.2, 14), (.3, 4), (.4, -6.5), (.5, -14.5), (.56, -15.5), (.62, -11), (.7, 4), (.8, 21), (.88, 29), (.95, 28.5)]
GOI = [(0, 9), (.08, 19), (.15, 23.5), (.25, 18), (.4, 11), (.5, 16), (.62, 41), (.72, 62), (.8, 53), (.9, 22), (.96, 10)]
BAN = [(0, -17), (.05, -7), (.09, 0), (.28, 0), (.40, 6), (.5, 20), (.61, 61), (.7, 54), (.78, 28), (.88, -2), (.95, -16)]
def di(kh):
    """Di bo 1.4 m/giay, 2 buoc moi vong: chan trai cham dat o khung 0, chan phai o khung 16. Cung nhip voi bo di, chay cu nen hoa duoc vao nhau."""
    n = 32; K = kenh_the(GOC_THE[kh]); K = {k: v for k, v in K.items() if k not in CHAN}; d = -1.50
    K.update(hong=v_(0, -.03, 0), pelvis=v_(2.0, 0, 2), spine_01=v_(.5, 0, 0), spine_03=v_(0, 0, 0), spine_05=v_(0, 0, 0), neck_01=v_(0, 0, 0), head=v_(0, 0, 0))
    T = dict(hong=((.026, 8), (0, 0, .010, 4), (0, 0)), pelvis=((0, 0, .9, 2), (3.0, 24), (-5.5, 0)), spine_01=((0, 0, .6, 3), (-1.6, 24), (3.2, 0)), spine_03=((0, 0, .7, 4), (-1.8, 25), (4.2, 1)), spine_05=((0, 0, .5, 5), (-.8, 26), (2.6, 1.5)), clavicle_l=((0, 0), (0, 0, -1.3, 7), (0, 0)), clavicle_r=((0, 0), (0, 0, 1.3, 7), (0, 0)))
    if kh: T.update(canh_l=((-9, 1.5), (0, 0, 1.6, 9.5), (-1.5, 1), (-3, 3)), canh_r=((9, 1.5), (0, 0, 1.6, 9.5), (1.5, 1), (3, 3)), ban_l=((-2, 4), (2, 5), (0, 0)), ban_r=((2, 4), (-2, 5), (0, 0)), ngon_l=((0, 0),), ngon_r=((0, 0),)); K["canh_l"] = v_(-12.5, 23, 10, 48); K["canh_r"] = v_(-12.7, 23.6, 11.8, 48); K["ban_l"], K["ban_r"] = K["ban_l"] + v_(-3, 0, 0), K["ban_r"] + v_(-6, 0, 0)          # khuyu luon gap tren 40 do va nam sau lung: tay dua ra sau van khong duoi thang
    else:          # kiem nang: tay phai danh it hon va tre hon than; khien giu ben hong
        K["tay_r"] = K["tay_r"] + v_(.012, -.020, .006); K["tay_l"] = K["tay_l"] + v_(-.012, -.020, .006); T.update(tay_r=((.004, 3), (-.046, 2.5, .006, 9), (.012, 3, .005, 8.5)), tay_l=((-.004, 3), (.034, 2.5, .005, 8), (-.010, 3, .005, 8)), khien=((-3, 5, 1.2, 4), (0, 0), (2.5, 4)))
    D = dong(("TN_TayKhong_" if kh else "TN_") + "Di", n, _song(n, K, **T), True, dich=(0, d), pha=dict(trai_cham=(0, 1), phai_cham=(16, 17))); D["hong"] = [(f, (h[0], round(h[1] + d * f / n, 5), h[2])) for f, h in [(f, DD.cong(D["hong"], f)) for f in range(-1, n + 2)]]
    cu = DD.goc_the; DD.goc_the = lambda the="chien": cu(D["the"]) if the == "khong" else cu(the)          # buoc_chan tinh theo the goc cua dong tac nay
    try: buoc_chan(D, DUI, GOI, BAN, .590, ngang=dict(l=.120, r=-.120), yaw=dict(l=13, r=-15), nhin=dict(l=(.20, -1, 0), r=(-.24, -1, 0)), nhac=.022, hong_z=lambda f: .018 - .019 * math.cos(4 * math.pi * (f - 1) / n), in_=False)
    finally: DD.goc_the = cu
    if not kh: D = huong_kiem(D, lambda f: LECH_KIEM + 2. * C(f, n, 1, 5), lambda f: -15 + 3. * C(f, n, 1, 5) + 1.2 * C(f, n, 2, 9))
    return mat_nhin(D, 0., 0.)


# ================================================================== buoc lap dat tay: di rinh (ngoi), di trong the thu
def buoc_lap(n, d, nhac, dat, xy, yaw, cao, got):
    """Ban chan dung im tai xy tu khung `dat` (vong truoc) toi khung `nhac`, roi vung toi xy + d, cham dat o khung `dat`. got = [(khung tinh tu luc cham dat, do)]. -> (khoa chan, khoa got)."""
    A, B = [], []; w = dat - nhac; g = [(f + k * n, h) for k in (-1, 0, 1) for f, h in got]
    for i in range(-2, 2 * n + 3):
        f = i / 2; k = math.floor((f - dat) / n) + 1; u = min(1., max(0., (f - (dat + k * n - w)) / w)); v = DD.muot(u) + k; h = cao * math.sin(math.pi * u ** .85) ** (1 + .4 * u) if 0 < u < 1 else 0.; f = int(f) if f == int(f) else f
        A.append((f, (round(xy[0] + d[0] * v, 4), round(xy[1] + d[1] * v, 4), round(h, 4), yaw))); B.append((f, round(float(DD.cong(g, (f - dat) % n)[0]), 2)))
    return A, B


def di_ngoi(kh):
    """Di rinh 1.5 m/giay: nguoi giu thap, got chan tru nhac som vi goi gap sau. Trai cham dat khung 0, phai khung 14."""
    n, d = 28, -1.40; K = {k: v for k, v in kenh_the("khong_ngoi" if kh else "tn_ngoi").items() if k not in CHAN}; K["hong"] = K["hong"] + v_(0, -.115, .085); K["pelvis"] = v_(K["pelvis"][0], 0, 2); K["spine_05"] = K["spine_05"] * (1, 1, 0)
    if kh: K["canh_r"], K["canh_l"] = K["canh_r"] + v_(0, 1, 0, 0), K["canh_l"] + v_(0, 2, 0, 0); K["ban_r"] = K["ban_r"] + v_(-9, 0, 0)          # chan buoc len ngang ban tay: tay de rong hon ra ngoai
    else: K["tay_r"], K["khuyu_r"] = K["tay_r"] + v_(-.080, .050, .045), don(K["khuyu_r"] + v_(-.05, 0, 0))
    T = dict(hong=((.030, 7), (0, 0, .008, 4), (0, 0, .014, 8)), pelvis=((0, 0, 1.2, 2), (3.5, 21), (-6, 0)), spine_01=((0, 0), (-1.6, 21), (2.8, 0)), spine_03=((0, 0, 1.0, 4), (-1.6, 22), (4.0, 1)), spine_05=((0, 0, .8, 5), (-.5, 23), (2.6, 1.5)), clavicle_l=((0, 0), (0, 0, -1.2, 6), (0, 0)), clavicle_r=((0, 0), (0, 0, 1.2, 6), (0, 0)))
    if kh: T.update(canh_l=((-11, 1.5), (0, 0, 2, 8), (0, 0), (-5, 3)), canh_r=((11, 1.5), (0, 0, 2, 8), (0, 0), (5, 3)))
    else: T.update(tay_r=((.004, 3), (-.030, 2.5, .005, 8), (.010, 3, .006, 7)), luoi=((.03, 4), (0, 0), (.045, 4, .020, 8)), tay_l=((-.004, 3), (.026, 2.5, .005, 7), (-.008, 3, .005, 7)), khien=((-2, 5, 1.2, 3), (0, 0), (2, 4)))
    D = dong(("TN_TayKhong_" if kh else "TN_") + "NgoiDi", n, _song(n, K, **T), True, dich=(0, d), pha=dict(trai_cham=(0, 1), phai_cham=(14, 15))); D["hong"] = [(f, (h[0], round(h[1] + d * f / n, 5), h[2])) for f, h in [(f, DD.cong(D["hong"], f)) for f in range(-1, n + 2)]]
    G = [(0, -9), (1.5, -3), (3, 0), (4, 1), (7, 17), (10, 33), (13.5, 48), (16.5, 60), (18.5, 60), (21.5, 36), (24.5, 6), (27, -9)]
    D["chan_l"], D["got_l"] = buoc_lap(n, (0, d), 16.2, 28, (.135, -.385), 9, .075, G); D["chan_r"], D["got_r"] = buoc_lap(n, (0, d), 2.2, 14, (-.135, -.385 - d / 2), -11, .075, G)
    D["goi_l"] = [(0, (.34, -1, .1)), (n, (.34, -1, .1))]; D["goi_r"] = [(0, (-.38, -1, .1)), (n, (-.38, -1, .1))]
    return mat_nhin(D, 0., -3.)


def di_thu(ten, d, n, nhip, xy, cao, got, hong, than):
    """Di trong the thu sau khien. nhip[chan] = (khung nhac, khung dat); xy[chan] = cho chan dung luc dau vong; hong, than = bien do lac."""
    K = {k: v for k, v in kenh_the("tn_thu").items() if k not in ("chan_l", "chan_r", "got_l", "got_r")}; K["hong"] = K["hong"] + v_(*hong[3:])
    T = dict(hong=(hong[0], hong[1], hong[2]), pelvis=than[0], spine_01=than[1], spine_03=than[2], clavicle_l=((0, 0), (0, 0, -1.0, 4), (0, 0)), clavicle_r=((0, 0), (0, 0, 1.2, 4), (0, 0)), tay_r=((.004, 22), (.010, 22), (0, 0, .008, 11)), tay_l=((.004, 22), (-.006, 22), (0, 0, .007, 11)), khien=((0, 0, 1.4, 7), (1, 26), (1.2, 24)))
    D = dong(ten, n, _song(n, K, **T), True, dich=d, pha={("trai" if s == "l" else "phai"): nhip[s] for s in "lr"}); D["hong"] = [(f, (round(h[0] + d[0] * f / n, 5), round(h[1] + d[1] * f / n, 5), h[2])) for f, h in [(f, DD.cong(D["hong"], f)) for f in range(-1, n + 2)]]
    for s, yaw in (("l", 6), ("r", -46)): D["chan_" + s], D["got_" + s] = buoc_lap(n, d, *nhip[s], xy[s], yaw, cao, got[s])
    return mat_nhin(huong_kiem(D, lambda f: LECH_KIEM + 1.5 * C(f, n, 1, 24), lambda f: -18 + 1.5 * C(f, n, 1, 24) + 1. * C(f, n, 2, 6)), 0., -2.)


GT = [(0, -11), (1.5, -6), (3.5, 0), (13, 0), (16.5, 8), (19.5, 24), (21.5, 34), (24, 22), (28, 1), (31, -10)]
GL = [(0, 10), (1.8, 5), (4, 0), (15, 0), (17, -6), (19, -9), (22, 2), (27, 15), (31, 14)]          # lui: mui chan cham truoc, got ha sau
GN = [(0, 3), (2, 0), (12, 0), (14.5, 9), (17, 15), (20, 9), (23, 4)]          # buoc ngang: nhac ban chan gan nhu phang
def di_toi(): return di_thu("TN_DiToi", (0, -1.05), 34, dict(r=(2, 15), l=(19, 32)), dict(l=(.165, -.250), r=(-.185, .300)), .050, dict(l=GT, r=GT), ((.030, 9), (0, 0, .006, 1), (0, 0, .013, 9), 0, 0, .012), (((0, 0, .9, 2), (2.7, 26), (5.0, 17)), ((0, 0), (-1.5, 26), (-2.8, 18)), ((0, 0, .8, 3), (-1, 27), (-2.4, 19))))
def di_lui(): return di_thu("TN_DiLui", (0, .97), 34, dict(l=(2, 15), r=(19, 32)), dict(l=(.165, -.335), r=(-.185, .215)), .046, dict(l=GL, r=GL), ((-.030, 9), (0, 0, .006, 1), (0, 0, .013, 9), 0, 0, .012), (((0, 0, .9, 2), (-2.7, 26), (4.0, 17)), ((0, 0), (1.5, 26), (-2.2, 18)), ((0, 0, .8, 3), (1, 27), (-1.9, 19))))
def di_trai(): return di_thu("TN_DiTrai", (.70, 0), 26, dict(l=(1, 12), r=(13, 24)), dict(l=(.155, -.290), r=(-.190, .330)), .045, dict(l=GN, r=GN), ((-.030, 7), (.008, 7), (0, 0, .012, 6), 0, 0, .006), (((0, 0, .6, 2), (-2.6, 7), (1.6, 7)), ((0, 0), (1.5, 8), (-1, 8)), ((0, 0, .6, 3), (1, 9), (-.7, 9))))
def di_phai(): return di_thu("TN_DiPhai", (-.70, 0), 26, dict(r=(1, 12), l=(13, 24)), dict(l=(.190, -.290), r=(-.155, .330)), .045, dict(l=GN, r=GN), ((.030, 7), (.008, 7), (0, 0, .012, 6), 0, 0, .006), (((0, 0, .6, 2), (2.6, 7), (-1.6, 7)), ((0, 0), (-1.5, 8), (1, 8)), ((0, 0, .6, 3), (-1, 9), (.7, 9))))


# ================================================================== nhay
def kiem(canh, goc, van):
    """Goc khop tay phai (dua, dang, xoay, khuyu), goc luoi voi cang tay, van cang tay (+ ngua) -> tay_r, khuyu_r, luoi (truc nguc)."""
    c, k, u = canh_fk("r", canh); f = don(c - u * LU); e = don(-u + f * (u @ f)); g, v = math.radians(goc), math.radians(van); return dict(tay_r=c, khuyu_r=k, luoi=f * math.cos(g) + (e * math.cos(v) + cheo(f, e) * math.sin(v)) * math.sin(g))


def khien_tay(canh, xoay_, cuon): c, k, _ = canh_fk("l", canh); return dict(tay_l=c, khuyu_l=k, khien=v_(*xoay_), cuon=v_(cuon))
def tron_khoa(M, f):
    """M = [(khung, dict kenh)] -> gia tri kenh o khung f, moi kenh mot duong cong."""
    K = {}
    for k in {x for _, d in M for x in d}: K[k] = DD.cong([(a, tr(d[k])) for a, d in M if k in d], f)
    return K


BAT = 8          # khung roi dat cua TN_NhayLen: trong game dong tac dien tu khung nay
def _roi(f, n=30):
    """Dang roi: hai chan duoi xuong tim dat, tay kiem dang ngang, khien mo ra giu thang bang."""
    c = lambda b, d, l=1: b * C(f, n, l, d); K = dict(hong=v_(0, -.015, .070 + c(.006, 8)), pelvis=v_(5 + c(1.2, 6), c(1.4, 12), -2 + c(1.5, 20)), spine_01=v_(3 + c(1, 10), c(-.8, 14), 1), spine_03=v_(4 + c(1.2, 12), c(-.6, 16), 1 + c(-1, 20)), spine_05=v_(2 + c(1, 14), 0, 1), neck_01=v_(1, 0, 0), head=v_(2, 0, 0), clavicle_l=v_(0, -9 + c(-1.5, 9), 0), clavicle_r=v_(0, 13 + c(1.5, 7), 0))
    K.update(kiem((-4 + c(5, 19), 36 + c(4, 24), 0, 42 + c(6, 28)), 50, 30)); K.update(khien_tay((12 + c(5, 4), 50 + c(5, 10), -8, 62 + c(6, 14)), (-8 + c(3, 6), -20 + c(3, 12), 12), -34.)); return K
def _chan_roi(D, f, n=30):
    c = lambda b, d: b * C(f, n, 1, d); r = {}
    for s, K in (("l", (22 + c(4, 10), 30 + c(6, 12), 24 + c(4, 14), 13, 16)), ("r", (4 + c(4, 25), 36 + c(6, 27), 34 + c(4, 29), 14, -28))): p, g = chan_goc(D, s, f, *K); r["chan_" + s], r["got_" + s] = v_(*p), v_(g)
    return r


def tren_khong():
    n = 30; D = dong("TN_TrenKhong", n, _roi, True, dich=(0, 0), roi=7.); F = [(f, _chan_roi(D, f % n)) for f in range(-1, n + 2)]
    for k in ("chan_l", "chan_r", "got_l", "got_r"): D[k] = [(f, tr(x[k])) for f, x in F]
    for s in "lr": D["goi_" + s] = [(0, tr(don(THE["tn_dung"]["goi"][s]))), (n, tr(don(THE["tn_dung"]["goi"][s])))]
    return mat_nhin(huong_kiem(D, lambda f: LECH_KIEM + 2. * C(f, n, 1, 24), lambda f: -6 + 3. * C(f, n, 1, 20)), 0., -12.)


def nhay_len(don_):
    """Nhun, bat len (khung 8), co hai goi: goi trai cao hon; tay kiem vung ngang ra, khien mo; duoi chan dan cho tiep dat."""
    n = 38; A = luc(don_["TN_DungTho"], 0); E = luc(don_["TN_TrenKhong"], 0); tay = lambda K: {k: K[k] for k in TAY_KIEM}; than = lambda h, p, a, b, c, cl=0., cr=0.: dict(hong=v_(*h), pelvis=v_(*p), spine_01=v_(*a), spine_03=v_(*b), spine_05=v_(*c), clavicle_l=v_(0, -cl, 0), clavicle_r=v_(0, cr, 0))
    M = [(0, {k: A[k] for k in (*DD.THAN[:4], "hong", "clavicle_l", "clavicle_r")} | tay(A)), (4, than((0, .025, -.170), (14, 0, -2), (8, 0, 0), (8, 0, 0), (4, 0, 0)) | kiem((-10, 30, 2, 52), 58, 46) | khien_tay((-12, 30, 0, 44), (0, 0, 0), -14.)), (BAT, than((0, -.030, .075), (3, 0, 0), (-1, 0, 0), (-1, 0, 0), (-1, 0, 0), 5, 6) | kiem((6, 30, 0, 50), 52, 32) | khien_tay((18, 38, -6, 66), (-6, -8, 4), -24.)),
         (15, than((0, -.045, .165), (-4, 1, 4), (1, 0, 0), (1, 0, 1), (0, 0, 1), 8, 13) | kiem((2, 37, 0, 48), 54, 26) | khien_tay((24, 46, -8, 78), (-10, -16, 8), -32.)), (22, than((0, -.040, .150), (-1, 1, 3), (3, 0, 0), (4, 0, 0), (2, 0, 1), 9, 14) | kiem((-2, 39, 0, 44), 52, 28) | khien_tay((20, 49, -8, 74), (-9, -19, 10), -34.)), (n, {k: E[k] for k in (*DD.THAN[:4], "hong", "clavicle_l", "clavicle_r")} | tay(E))]
    D = dong("TN_NhayLen", n, lambda f: tron_khoa(M, f) | dict(neck_01=v_(0, 0, 0), head=v_(0, 0, 0)), ket_thuc=("TN_TrenKhong", 0), cao=DD.cao_nhay(BAT, n, 4.9), pha=dict(lay_da=(0, BAT), bay=(BAT, n)))
    K = {s: [(0, (tr(A["chan_" + s]), float(A["got_" + s][0]))), (BAT - 3.5, (tr(A["chan_" + s]), 10.)), (BAT, (tr(A["chan_" + s]), 52.))] for s in "lr"}
    for s, H in (("l", [(10.5, 30, 34, 60, 12, 18), (13.5, 58, 74, 52, 10, 16), (17.5, 72, 92, 42, 8, 15), (22, 64, 80, 34, 9, 15), (28, 40, 50, 28, 12, 16)]), ("r", [(10.5, -6, 26, 68, 14, -28), (13.5, 16, 62, 68, 12, -24), (17.5, 40, 92, 62, 10, -20), (22, 38, 88, 54, 11, -22), (28, 18, 58, 42, 13, -26)])): K[s] += [(f, chan_goc(D, s, f, *g)) for f, *g in H] + [(n, (tr(E["chan_" + s]), float(E["got_" + s][0])))]
    for s in "lr": D["chan_" + s] = [(f, tr(v[0])) for f, v in K[s]]; D["got_" + s] = [(f, round(float(v[1]), 3)) for f, v in K[s]]; D["goi_" + s] = [(0, tr(A["goi_" + s])), (n, tr(A["goi_" + s]))]
    D = huong_kiem(D, lambda f: LECH_KIEM + 3 * nua(f, 0, n), lambda f: float(DD.cong([(0, -15.2), (4, -7), (BAT, -12), (16, -2), (n, -6 + 3 * C(0, 30, 1, 20))], f)[0]))
    return mat_nhin(D, 0., lambda f: float(DD.cong([(0, 0), (4, -4), (BAT, 2), (18, -6), (n, -12)], f)[0]))


def tiep_dat(don_):
    """Cham dat bang uc ban chan, nhun sau xuong (nhu dang ngoi), hai tay mo ra giu thang bang roi dung len ve tha long."""
    n = 30; A = luc(don_["TN_TrenKhong"], 0); B = luc(don_["TN_DungTho"], 0); tay = lambda K: {k: K[k] for k in TAY_KIEM}; than = lambda h, p, a, b, c, cl=0., cr=0.: dict(hong=v_(*h), pelvis=v_(*p), spine_01=v_(*a), spine_03=v_(*b), spine_05=v_(*c), clavicle_l=v_(0, -cl, 0), clavicle_r=v_(0, cr, 0)); G = (*DD.THAN[:4], "hong", "clavicle_l", "clavicle_r")
    M = [(0, {k: A[k] for k in G} | tay(A)), (2.5, than((0, .030, -.110), (11, 0, -2), (7, 0, 0), (7, 0, 0), (4, 0, 0), 9, 13) | kiem((4, 36, 0, 44), 52, 32) | khien_tay((16, 50, -6, 58), (-8, -16, 10), -32.)), (6.5, than((0, .085, -.325), (17, 0, -3), (10, 0, 1), (12, 0, 1), (7, 0, 0), 4, 5) | kiem((12, 33, 2, 44), 60, 34) | khien_tay((30, 44, 2, 34), (-4, -8, 6), -28.)),
         (9.5, than((0, .085, -.320), (17, 0, -3), (10, 0, 1), (12, 0, 1), (7, 0, 0), 2, 3) | kiem((12, 31, 2, 44), 60, 34) | khien_tay((32, 38, 6, 34), (-2, -4, 4), -24.)), (18, than((0, .030, -.090), (8, 0, -1), (5, 0, 0), (5, 0, 0), (2, 0, 0)) | kiem((0, 27, 2, 43), 48, 36) | khien_tay((12, 30, 4, 32), (0, 0, 0), -14.)), (26, {k: B[k] for k in G} | tay(B)), (n, {k: B[k] for k in G} | tay(B))]
    D = dong("TN_TiepDat", n, lambda f: tron_khoa(M, f) | dict(neck_01=v_(0, 0, 0), head=v_(0, 0, 0)), bat_dau=("TN_TrenKhong", 0), ket_thuc=("TN_DungTho", 0), bot=12, pha=dict(cham=(0, 1), nhun=(1, 8), dung=(8, n)))
    for s, c in (("l", 1.1), ("r", .8)):          # voi ban chan ra cho dat ngay tren khong, khong quet san
        a, b = A["chan_" + s], B["chan_" + s]; u = .75; g = a * (1 - u) + b * u; g[2] = a[2] * (1 - u) + .016; D["chan_" + s] = [(0, tr(a)), (round(c * .55, 3), tr(g)), (c, tr(b)), (n, tr(b))]; D["got_" + s] = [(0, tr(A["got_" + s])), (c, 20.), (c + 2, 3.), (c + 3.2, 0.), (n, 0.)]; D["goi_" + s] = [(0, tr(A["goi_" + s])), (n, tr(B["goi_" + s]))]
    D = huong_kiem(D, lambda f: LECH_KIEM + 2 * C(0, 30, 1, 24) * (1 - DD.muot(f / 8)), lambda f: float(DD.cong([(0, -6 + 3 * C(0, 30, 1, 20)), (3, -2), (8, -3), (18, -11), (26, -15.2), (n, -15.2)], f)[0]))
    a, b = nhin_cua(don_["TN_DungTho"], 0); return mat_nhin(D, lambda f: a * DD.muot((f - 8) / 20), lambda f: float(DD.cong([(0, -12), (6, -8), (16, -5), (26, b), (n, b)], f)[0]))


def lan(kh):
    """Lan ne dung chung, rieng vo kiem tinh theo vo dai (khung.VO_DAI) de khong cam xuong dat; ban co kiem nhac tay kiem len mot chut vi luoi dai hon."""
    a = "TayKhong_LanNe" if kh else "LanNe"; D = dict(DD.DON[a]); D.update(ten="TN_" + a, vo_dai=True)
    if not kh:
        Q = DD.goc_the(); K = []
        for f, p in D["tay_r"]:
            w = DD.muot((f - 5) / 3.5) * (1 - DD.muot((f - 12) / 4)) if p is not None else 0; K.append((f, p if w < 1e-4 else tuple(round(float(x), 5) for x in np.asarray(p) + DD.the_o(Q, DD.DON[a], f)[1]["spine_05"][0].T @ v_(0, 0, NHAC_LAN * w))))
        D["tay_r"] = K; D = mang(D, "LanNe")
    return D
NHAC_LAN = .080          # m


def chem_lan():
    """Chem ngay khi lan xong, nhu ChemLan nhung vo kiem tinh theo vo dai va noi tu khung 21 cua TN_LanNe, de vo khong giat khi noi don."""
    D = dict(DD.DON["ChemLan"]); D.update(ten="TN_ChemLan", vo_dai=True, bat_dau=("TN_LanNe", D["bat_dau"][1])); D = mang(D, "ChemLan")
    k = tr(DD.cong(DD.DON["TN_LanNe"]["chi_kiem"], D["bat_dau"][1])); D["chi_kiem"] = [(0, k), (6, (*k[:2], 0.)), (D["n"], (*k[:2], 0.))]; return D          # bat dau dung huong kiem cua TN_LanNe roi moi vung


def tay_dam(D, xoay_co=True):
    """Tay khong di, chay, len xuong bac: than va canh tay giu nhip cu, hai ban tay thanh nam dam chuan (NAM_DAM). xoay_co: quay co tay de nam dam chi ra truoc nhu dang cam kiem (di cham); chay thi giu huong co tay cu."""
    D = dict(D); Q = DD.goc_the(D["the"]); n = D["n"]
    for s in "lr":
        D["ngon_" + s] = [(0, NAM), (n, NAM)]
        if not xoay_co: continue
        k = 1 if s == "l" else -1; B = [(f, v_(DD.cong(D["ban_" + s], f)[0], -4 + .4 * (DD.cong(D["ban_" + s], f)[1] - 3), 0)) for f in range(-1, n + 2)]; d = 0.
        for _ in range(5):
            D["ban_" + s] = [(f, tr(b + v_(d, 0, 0))) for f, b in B]; T = [DD.the_o(Q, D, f)[1]["hand_" + s][0] @ TAY[s]["t"] for f in range(0, n, 3)]; d -= np.mean([math.degrees(math.atan2(-k * t[0], -t[1])) for t in T]) - 5
    return D
NAM = 10.97          # xem khung.ngon_tk


# ================================================================== dong tac cam kiem muon cua bo chung: chan, than, duong chem giu nguyen; doi cach cam khien va huong kiem
ngat = lambda a, b, c, d: lambda f: 1 - DD.muot((f - a) / (b - a)) + DD.muot((f - c) / (d - c))          # 1, ve 0 trong khung a..b, tro lai 1 trong khung c..d: lon nguoc hoac nam ngua thi kiem phai vat sang ben, co tay khong be ve truoc duoc
KHEP = dict(Chay=dict(giu=.05), ChayNhanh=dict(giu=.05), LenBac=dict(giu=.05), ChayLenBac=dict(giu=.05), XuongBac=dict(giu=.05), ChayXuongBac=dict(giu=.05), NhayLui=dict(giu=.05), TiepDatManh=dict(giu=.03), LanNe=dict(giu=.05, muc=ngat(4, 9, 15, 20)), TrungNhe=dict(giu=.05), VoTheDo=dict(giu=.05), TrungNang=dict(giu=.05, them=[(2, 0), (5, -1), (8, 33), (11, 45), (14, 16), (17, 0), (25, 0), (30, 3), (35, 0)]), NgaDay=dict(giu=.05, muc=ngat(6, 13, 47, 58), them=[(50, 0), (53, -9), (56, -16), (60, -15), (63, -12), (66, -14), (70, -17), (72, -12), (74, -5), (78, 0)]), HucKhien=dict(giu=.05), PhanDon=dict(giu=.05, muc=lambda f: 1 - DD.muot((f - 3) / 4)), DamChiMang=dict(giu=.05, muc=lambda f: DD.muot((f - 50) / 5)), DamLen=dict(giu=.05, muc=lambda f: DD.muot((f - 50) / 5)))          # dong tac nao luoi kiem chi duoc mang theo chu khong chem: giu lai bao nhieu phan do lech ra ngoai
def mang(D, a):
    """D = dong tac chung `a` da doi ten TN_: khien tay cam o giua, mui kiem khong xoe ra ngoai (KHEP). Cac don chem giu nguyen duong kiem."""
    D = dict(D); n = D["n"]; D["khien_giua"] = True
    if not D.get("cam"):
        D["cuon"] = [(0, (UP_CHIEN,)), (n, (UP_CHIEN,))]
        if a != "ChienDau" and not D.get("ket_thuc") and not D.get("lap"): D["ket_thuc"] = ("TN_ChienDau", 0)
    if a in NE_KHIEN:          # khien nam truoc nam tay nen ro rang rong hon ban cu: dua tay trai ra xa nguoi trong vai khung de mep khien khong cat vao dui, vat, mu
        q0 = DD.goc_the(D.get("the", "chien"))["tay_l"]; K = [(f, q0 if v is None else v) for f, v in D["tay_l"]]; D["tay_l"] = [(f, tr(np.asarray(DD.cong(K, f), float) + DD.cong(NE_KHIEN[a], f))) for f in range(n + 1)]
    for k, X in KHEP_TAY.get(a, {}).items():
        q0 = DD.goc_the(D.get("the", "chien"))[k]; K = [(f, q0 if v is None else v) for f, v in D[k]] if k in D else [(0, q0), (n, q0)]; c = (lambda v: DD.don(np.asarray(v, float))) if k == "khuyu_r" else (lambda v: np.asarray(v, float)); D[k] = [(f, tr(c(DD.cong(K, f)) + DD.cong(X, f))) for f in range(n + 1)]
    return khep_kiem(D, **KHEP[a]) if a in KHEP else D
KHEP_TAY = dict(TiepDatManh=dict(tay_r=[(0, (.04, -.02, 0)), (4, (.13, -.06, 0)), (7, (.108, -.058, .008)), (10, (.122, -.06, .003)), (14, (.13, -.06, 0)), (22, (.13, -.06, 0)), (38, (0, 0, 0))]),          # doi cho dat tay phai (truc nguc, met) va huong khuyu cho co tay du tam keo kiem ve truoc
    TrungNang=dict(tay_r=[(2, (0, 0, 0)), (5, (.006, .01, -.067)), (8, (.03, -.062, -.053)), (11, (.05, -.061, -.018)), (14, (-.002, -.007, .002)), (17, (0, 0, 0))], khuyu_r=[(2, (0, 0, 0)), (5, (-.04, 0, -.157)), (8, (-1.057, 0, .362)), (11, (-.779, 0, .218)), (14, (-.1, 0, -.093)), (17, (0, 0, 0))]))
NE_KHIEN = dict(LanNe=[(7, (0, 0, 0)), (10.5, (.09, -.05, .06)), (14, (.07, -.04, .05)), (20, (0, 0, 0))], TrungNhe=[(6, (0, 0, 0)), (10, (.07, -.12, 0)), (12, (.07, -.12, 0)), (17, (0, 0, 0))], HucKhien=[(8, (0, 0, 0)), (13, (.045, 0, .01)), (19, (.045, 0, .01)), (25, (0, 0, 0))], NhayChem=[(48, (0, 0, 0)), (54, (.04, 0, 0)), (58, (.04, 0, 0)), (64, (0, 0, 0))], VoTheDo=[(18, (0, 0, 0)), (24, (.08, -.02, .05)), (28, (.08, -.02, .05)), (50, (.09, -.03, .05)), (57, (0, 0, 0))], DamChiMang=[(33, (0, 0, 0)), (40, (0, -.02, .05)), (45, (0, -.02, .05)), (52, (0, 0, 0))])          # (khung, doi co tay trai theo truc nguc, met)


HOA = dict(PhanDon=(7, "", {"l": (0, 5), "r": (6.5, 14)}), VoTheDo=(10, "", {"l": (0, 3.6), "r": (3.4, 9.6)}), TiepDatManh=(5, "than"))          # the thu va the roi cua bo TN_ khac bo cu: may khung dau chuyen dan tu the moi
def muon(a):
    D = dict(DD.DON[a]); D["ten"] = "TN_" + a; b = D.get("bat_dau")
    if b and "TN_" + b[0] in dict(BO): D["bat_dau"] = ("TN_" + b[0], b[1])          # noi tiep don cung bo
    if a in HOA: D["hoa_dau"] = (*D["bat_dau"], *HOA[a])
    return mang(D, a)


def chien_dau():
    """Dung trong the chien dau giua hai don (lap 4 giay), nhu ChienDau; khung 0 trung khop dau va cuoi moi don."""
    S = lambda f, l, p=0.: math.sin(2 * math.pi * (l * f / 120 + p)) - math.sin(2 * math.pi * p); F = range(-1, 122); g = lambda h: [(f, tr(h(f))) for f in F]
    return mang(dict(ten="TN_ChienDau", n=120, the="chien", lap=True, dich=(0, 0), pha={}, hong=g(lambda f: (.012 * S(f, 1), .008 * S(f, 1, .25), .012 * S(f, 2))), pelvis=g(lambda f: (.5 * S(f, 2, .05), .6 * S(f, 1), 1.2 * S(f, 1))), spine_01=g(lambda f: (.6 * S(f, 2), 0, 0)), spine_03=g(lambda f: (-1.2 * S(f, 2, -.03), 0, .8 * S(f, 1, -.04))), spine_05=g(lambda f: (-1.4 * S(f, 2, -.06), 0, 0)),
        neck_01=g(lambda f: (.8 * S(f, 2, -.1), 0, -1. * S(f, 1, -.02))), head=g(lambda f: (1.2 * S(f, 2, -.14), .6 * S(f, 1, .4), -1.6 * S(f, 1, -.05))), tay_r=g(lambda f: Q_("tay_r") + (.006 * S(f, 1, .1), .010 * S(f, 2, -.1), .010 * S(f, 2, -.08))), tay_l=g(lambda f: Q_("tay_l") + (.004 * S(f, 1), .005 * S(f, 2, -.1), .008 * S(f, 2, -.06))), luoi=g(lambda f: Q_("luoi") + v_(0, .05 * S(f, 1, .1), .05 * S(f, 2, -.12)))), "ChienDau")
Q_ = lambda k: DD.goc_the("chien")[k]


def do_trung(don_):
    """Khien do mot don: giat lui roi ve the thu. Lay do giat cua DoTrung dat len the thu TN_DoKhien."""
    A = DD.DON["DoTrung"]; n = A["n"]; K = luc(don_["TN_DoKhien"], 0); d = (0, .24); X = ("hong", *DD.THAN, "tay_l", "tay_r"); g0 = {k: DD.cong(A[k], 0) for k in X}
    def gt(f):
        R = {k: v for k, v in K.items() if k not in CHAN}
        for k in X: R[k] = R[k] + (DD.cong(A[k], f) - g0[k]) * (.45 if k in DD.THAN else 0. if k == "tay_l" else .6 if k == "tay_r" else 1.)
        for s in "lr":
            a, b = DD.cong(A["chan_" + s], f), DD.cong(A["chan_" + s], 0); R["chan_" + s] = K["chan_" + s] + v_(*(a[:3] - b[:3]), 0); R["got_" + s] = K["got_" + s] + DD.cong(A["got_" + s], f) * (1 if s == "l" else .5); R["goi_" + s] = K["goi_" + s]
        return R
    D = dong("TN_DoTrung", n, gt, dich=d, pha=A["pha"], bat_dau=("TN_DoKhien", 0), ket_thuc=("TN_DoKhien", 0)); D = khep_kiem(D, giu=.1); M = mat_nhin(D, *nhin_cua(don_["TN_DoKhien"], 0)); w = lambda f: DD.muot(f / 4) * DD.muot((n - f) / 8)
    return {**M, **{k: [(f, tr(np.asarray(DD.cong(D[k], f), float) * (1 - w(f)) + np.asarray(b, float) * w(f))) for f, b in M[k]] for k in ("neck_01", "head")}}          # hai dau giu dung co, dau cua the thu


NANG_VO = {"XuongBac": 27, "ChayXuongBac": 23, "TayKhong_XuongBac": 27, "TayKhong_ChayXuongBac": 23}          # do
def xuong_bac(a):
    """Xuong cau thang nhu dong tac goc, chi nhac dau sau vo kiem dai len de khong cam vao bac thang phia sau."""
    D = dict(DD.DON[a]); D.update(ten="TN_" + a, vo_nang=NANG_VO[a]); return tay_dam(D, "Chay" not in a) if "TayKhong" in a else mang(D, a)


def chay_dam(a):
    """Chay, len cau thang tay khong: nhu dong tac goc, chi thay hai ban tay bang nam dam chuan."""
    return tay_dam({**DD.DON[a], "ten": "TN_" + a}, "Chay" not in a)


MUON = ("Chay", "ChayNhanh", "LenBac", "ChayLenBac", "DanhNhe1", "DanhNhe2", "DanhNhe3", "DanhNhe4", "DanhManh", "DanhTuLuc", "ChemChay", "NhayChem", "NhayLui", "DamLen", "DamChiMang", "GatDon", "HucKhien", "PhanDon", "TiepDatManh", "TrungNang", "TrungNhe", "VoTheDo", "NgaDay")


# ================================================================== danh sach, theo thu tu phai dung (cai sau can cai truoc)
BO = [("TN_ChienDau", lambda X: chien_dau()), ("TN_DungTho", lambda X: dung_tho(False)), ("TN_TayKhong_DungTho", lambda X: dung_tho(True)), ("TN_DoKhien", lambda X: do_khien()), ("TN_Ngoi", lambda X: ngoi(False)), ("TN_TayKhong_Ngoi", lambda X: ngoi(True)),
      ("TN_GioKhien", gio_khien), ("TN_HaKhien", ha_khien), ("TN_VeDungTho", ve_dung_tho), ("TN_NgoiXuong", lambda X: ngoi_xuong(False, X)), ("TN_DungDay", lambda X: dung_day(False, X)), ("TN_TayKhong_NgoiXuong", lambda X: ngoi_xuong(True, X)), ("TN_TayKhong_DungDay", lambda X: dung_day(True, X)),
      ("TN_Di", lambda X: di(False)), ("TN_TayKhong_Di", lambda X: di(True)), ("TN_NgoiDi", lambda X: di_ngoi(False)), ("TN_TayKhong_NgoiDi", lambda X: di_ngoi(True)), ("TN_DiToi", lambda X: di_toi()), ("TN_DiLui", lambda X: di_lui()), ("TN_DiTrai", lambda X: di_trai()), ("TN_DiPhai", lambda X: di_phai()),
      ("TN_TrenKhong", lambda X: tren_khong()), ("TN_NhayLen", nhay_len), ("TN_TiepDat", tiep_dat), ("TN_LanNe", lambda X: lan(False)), ("TN_TayKhong_LanNe", lambda X: lan(True)), ("TN_ChemLan", lambda X: chem_lan())] + [("TN_" + a, lambda X, a=a: xuong_bac(a)) for a in ("XuongBac", "ChayXuongBac", "TayKhong_XuongBac", "TayKhong_ChayXuongBac")] + [("TN_TayKhong_" + a, lambda X, a=a: chay_dam("TayKhong_" + a)) for a in ("LenBac", "ChayLenBac", "Chay", "ChayNhanh")] + [("TN_DoTrung", do_trung)] + [("TN_" + a, lambda X, a=a: muon(a)) for a in MUON]


class Kho(dict):
    def __missing__(s, t): s[t] = dict(BO)[t](s); return s[t]


def tap_tin(ten):
    import re
    return re.sub(r"(?<=[a-z])(?=[A-Z])", "_", ten).lower()


if __name__ == "__main__":
    import thiet_ke_don as TK, runpy
    A = [a for a in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]) if a[:3] == "TN_"]; X = Kho(); d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "don")
    for t in A or [t for t, _ in BO]: p = os.path.join(d, tap_tin(t) + ".py"); TK.ghi(X[t], p, "May sinh tu bo_tn.py, khong sua tay. Muon chinh: sua bo_tn.py roi chay: python chay.py bo_tn.py " + t); DD.DON.f[t] = p; DD.DON.pop(t, None)          # dong tac sau co the doc ngay ban vua ghi
    DD.DON.__init__(); [DD.DON.pop(t, None) for t in list(DD.DON.keys())]
    for t in A: print("=====", t); D = DD.DON[t]; G = DD.rieng(D); DD.kiem(D, G); (None if DD.la_khong(D.get("the")) else DD.canh_bao(D, G, DD.goc_the(D.get("the", "chien"))))          # chua tinh vai cho nhanh
