"""Bo don dam tay khong TN_TayKhong_*, dung chung cho moi nhan vat tren bo xuong Manny.

  python chay.py bo_dam.py                      -> sinh lai moi don trong bo nay (don/tn_tay_khong_*.py)
  python chay.py bo_dam.py TN_TayKhong_Dam1     -> chi sinh lai may don nay, kem bang so do va canh bao

Muon chinh: the thu nam trong THU, tung don nam trong ham cung ten. KHONG sua tay cac file don/tn_tay_khong_*.py.
Nhan vat nhin ve -Y, ben trai la +X, z len tren, 30 khung / giay. Moi don viet bang may khoa:
  hong  : (khung, (trai +X, lui +Y, len +Z)) met, so voi the dung tha long.
  chau, nguc : (khung, (cui + / ngua -, nghieng, xoay trai + / phai -)) do. `nguc` tu chia cho ba dot song lung, dot tren theo sau dot duoi mot chut.
  vai_l, vai_r : (khung, (nhac, dua toi)) do, cong them cho xuong don.
  tay_l, tay_r : (khung, moc, (x, y, z), huong khuyu, up, gap). moc = vi tri co tay tinh tu dau: "C" = khop dau (di theo dau), "N" = khop nguc theo truc nguc, "Y" = khop nguc nhung chi xoay ngang theo nguc (z van thang dung), "S" = mat dat, tinh tu cho nhan vat dung luc dau, "T" = duoi tay ve phia doi thu: (x, phan sai tay dung toi, cao), "G" = nhu dang dung tha long.
          Huong khuyu: (x, y, z) theo truc the gioi, hoac ("N" / "Y", (x, y, z)) theo truc nguc. up: so do (0 = ngon cai huong len, + = long ban tay up xuong, - = ngua len), hoac mot huong nhu tren = long ban tay quay ve do. gap: + = gap ve long ban tay; co tay thang hang cang tay khi gap = 0.
  chan_l, chan_r : (khung, (x, y) UC BAN CHAN, cao, goc mui chan, nhac got). Uc ban chan dung yen = chan khong truot, xoay got tren uc ban chan chi can doi goc.
  nhin  : (khung, (trai +, len +)) do, huong mat; bo trong = nhin thang doi thu."""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import don_danh as DD
from khung import *
from bo_tn import mat_nhin, kenh_the, tap_tin, tr, v_, eu
from buoc_di import chan_goc, dat_co_chan
GOC_ = "khong_tn"; NGUC = (("spine_01", .28, 0.), ("spine_03", .36, .35), ("spine_05", .36, .7))          # phan xoay cua tung dot song lung, tre bao nhieu khung
NAM = 11.          # nam kin
GIU = "TN_TayKhong_ChienDau"          # dong tac dung thu: don nao cung bat dau tu day va ve lai day


# ================================================================== the thu: chan trai truoc, hai nam tay che cam
THU = dict(hong=(.0, .020, -.072), chau=(3, 0, -27), nguc=(10, 0, -9), vai_l=(3, 3), vai_r=(3, 0),
           tay_l=("C", (.105, -.335, -.070), (.50, .10, -1), 20, 0), tay_r=("C", (-.125, -.185, -.105), (-.42, .25, -1), 14, 0),
           chan_l=((.165, -.365), 0, -8, 0), chan_r=((-.215, .165), 0, -44, 16))


def _khoa(K, f):
    """Noi suy khong vot lo qua cac khoa [(khung, gia tri)], khong nho lai (gia tri doi theo tung khung)."""
    if f <= K[0][0]: return np.atleast_1d(np.asarray(K[0][1], float))
    if f >= K[-1][0]: return np.atleast_1d(np.asarray(K[-1][1], float))
    t, y, h, m = DD._he_so(K); i = int(np.searchsorted(t, f, side="right") - 1); u = (f - t[i]) / h[i]
    return (2 * u ** 3 - 3 * u ** 2 + 1) * y[i] + (u ** 3 - 2 * u ** 2 + u) * h[i] * m[i] + (3 * u ** 2 - 2 * u ** 3) * y[i + 1] + (u ** 3 - u ** 2) * h[i] * m[i + 1]


def co_chan(s, uc, yaw):
    """Uc ban chan dat o `uc`, mui chan quay `yaw` -> (x, y) khop co chan khi ban chan phang."""
    d = goc3(z=yaw) @ ((GOC["ball_" + s] - GOC["foot_" + s]) * (1, 1, 0)); return uc[0] - d[0], uc[1] - d[1]


def goc_up(s, G, q):
    """Goc `up` cua ban tay s de long ban tay huong theo `q` nhat co the (q vuong goc voi cang tay)."""
    u, f = (don(G[b][1] - G[a][1]) for a, b in (("upperarm_" + s, "lowerarm_" + s), ("lowerarm_" + s, "hand_" + s))); k = 1 if s == "l" else -1; n = cheo(u, f) * k; n = don(n - f * (n @ f)); p = don(q - f * (q @ f))
    return math.degrees(math.atan2(cheo(n, p) @ f, n @ p)) * k


def the_cua(ten, f, moc=None):
    """Tu the cua dong tac bat ky (ca bo cu) o khung f, tinh tu cho nhan vat dung o khung `moc` (bo trong = chinh khung f) -> gia tri kenh cua bo dam."""
    E = DD.DON[ten]; Q = DD.goc_the(E["the"]); B = DD.goc_the(GOC_)["T"]; T, G = DD.the_o(Q, E, f); g = DD.v3(DD.duong_goc(E, DD.rieng(E))[f if moc is None else moc]); I = np.eye(3); K = dict(hong=np.asarray(T["hong"], float) - g - B["hong"])
    for b in ("pelvis", "spine_01", "spine_03", "spine_05"): K[b] = eu(B["xoay"].get(b, I).T @ T["xoay"].get(b, I))
    for s in "lr":
        c = "clavicle_" + s; K[c] = np.asarray(DD.cong(E[c], f), float) if c in E else np.zeros(3); F = T["ban_chan"][s]; yaw = math.degrees(math.atan2(F[1, 0], F[0, 0])); h = math.degrees(math.atan2(F[2, 1], F[2, 2])); x = np.array(dat_co_chan(s, T["co_chan"][s], h, yaw), float); x[:2] -= g[:2]; K["chan_" + s] = x; K["got_" + s] = v_(h)
        K["diem_" + s] = G["hand_" + s][1] - g; K["cui_" + s] = np.asarray(T["khuyu"][s], float); K["ban_" + s] = np.asarray(T["ban"][s], float); K["ngon_" + s] = np.atleast_1d(np.asarray(DD.cong([(a, Q["ngon_" + s] if v is None else v) for a, v in E["ngon_" + s]], f), float)) if "ngon_" + s in E else np.atleast_1d(np.asarray(Q["ngon_" + s], float))
    return K


def dam(ten, n, tien, K, pha=None, lap=False, dau=None, cuoi=None, hoa=None, nang=None, **them):
    """K = cac khoa viet tay; khoa nao trong thi dung yen o the thu. None trong khoa = gia tri cua the thu (chan, hong: cong them `tien` o nua sau).
    dau = (ten don, khung): noi tiep tu tu the do. hoa = (ten dong tac, khung, so khung): pha dan tu tu the cua dong tac bat ky (lan, chay nhanh). cuoi = "tha": ket thuc o dang dung tha long. nang = ham (khung) -> ca nguoi dang bay cao bao nhieu (m)."""
    the = DD.goc_the(GOC_); D = dict(ten=ten, n=n, the=GOC_, lap=lap, pha=pha or {}); F = range(-1, n + 2) if lap else range(n + 1); cuoi_ = lambda f: -tien if f > n / 2 else 0.; cao_ = nang or (lambda f: 0.)
    L = {}          # kenh -> khoa day du
    for k in ("hong", "chau", "nguc", "vai_l", "vai_r"): L[k] = [(f, v_(*(THU[k] if v is None else v)) + (v_(0, cuoi_(f), 0) if k == "hong" and v is None else 0)) for f, v in K.get(k, [(0, None), (n, None)])]
    for k in ("chan_l", "chan_r"):
        R = []
        for f, *v in K.get(k, [(0, None), (n, None)]):
            if v[0] is None: (x, y), c, z, g = THU[k]; v = ((x, y + cuoi_(f)), c, z, g)
            elif isinstance(v[0], str): x, y, c, z = kenh_the(GOC_)[k]; d = goc3(z=z) @ ((GOC["ball_" + k[-1]] - GOC["foot_" + k[-1]]) * (1, 1, 0)); v = ((x + d[0], y + d[1]), c, z, 0)          # "tha": cho dat chan cua dang dung tha long
            R.append((f, v_(*v[0], *v[1:])))
        L[k] = R
    TAY_ = {s: [(f, *(THU["tay_" + s] if v[0] is None else v)) for f, *v in K.get("tay_" + s, [(0, None), (n, None)])] for s in "lr"}
    if dau: noi_dau(L, TAY_, dau)
    KHOA[ten] = L; g = lambda k, f: _khoa(L[k], f)
    def than(f):
        r = dict(hong=g("hong", f) + v_(0, 0, cao_(f)), pelvis=g("chau", f)); [r.__setitem__(b, _khoa(L["nguc"], f - tre) * (phan, phan, phan)) for b, phan, tre in NGUC]
        for s in "lr": a, b = g("vai_" + s, f); e = 1 if s == "l" else -1; r["clavicle_" + s] = v_(0, -e * a, -e * b)
        for s in "lr": x, y, cao, yaw, got = g("chan_" + s, f); p = co_chan(s, (x, y), yaw); r["chan_" + s] = v_(*p, max(0., cao) + cao_(f), yaw); r["got_" + s] = v_(got)
        return r
    M_ = {f: the_cua(hoa[0], hoa[1] + f, hoa[1]) for f in range(hoa[2])} if hoa else {}; M0 = M_.get(0); w_ = lambda f: DD.muot(min(1., max(0., f / hoa[2]))) if hoa else 1.
    def pha_(k, x, f):
        if not hoa or f >= hoa[2]: return x
        return M_[int(f)][k] * (1 - w_(f)) + x * w_(f)
    if hoa:          # goc quay cua hong co the da di tron mot vong (vua lan xong): giu nguyen vong do
        v = 360 * round((float(M0["pelvis"][0]) - float(L["chau"][0][1][0])) / 360); L["chau"] = [(f, x + v_(v, 0, 0)) for f, x in L["chau"]]
        for m in M_.values(): m["pelvis"] = m["pelvis"] + v_(360 * round((float(L["chau"][0][1][0]) - float(m["pelvis"][0])) / 360), 0, 0)
    for f in F:
        for k, x in than(f).items(): D.setdefault(k, []).append((f, tr(pha_(k, x, f))))
    D["neck_01"] = D["head"] = [(0, (0., 0., 0.)), (n, (0., 0., 0.))]; nh = K.get("nhin")
    D = mat_nhin(D, (lambda f: float(_khoa(nh, f)[0])) if nh else 0., (lambda f: float(_khoa(nh, f)[1])) if nh else -2.)
    g0 = {}; R0, p0 = the["G"]["spine_05"]; KH0 = DD.the_o(the, dict(ten=ten, n=n, the=GOC_), 0)[0]["khuyu"]
    gtri = lambda f: DD.the_o(the, {k: v for k, v in D.items() if k not in ("bam_l", "bam_r")} if not g0 else D, f % n if lap else f)[1]
    def truc(G, v):
        """(moc, (x, y, z)) hoac (x, y, z) -> huong theo truc the gioi; "N" = truc nguc, "Y" = truc nguc nhung dung thang."""
        return (ngang_(G) if v[0] == "Y" else G["spine_05"][0]) @ v_(*v[1]) if isinstance(v[0], str) else v_(*v)
    def diem(G, s, m, p, f):
        R5, p5 = G["spine_05"]
        if m == "C": return G["head"][1] + v_(*p)
        if m == "N": return p5 + R5 @ v_(*p)
        if m == "Y": return p5 + ngang_(G) @ v_(*p)
        if m == "S": return v_(*p)
        if m == "G": return p5 + R5 @ R0.T @ (the["G"]["hand_" + s][1] - p0)          # nhu dang dung tha long
        if m == "T":          # duoi tay: x, z the gioi; e = phan sai tay dung toi (1 = thang do)
            x, e, z = p; o = G["upperarm_" + s][1]; d = (e * (LU + LF)) ** 2 - (x - o[0]) ** 2 - (z + cao_(f) - o[2]) ** 2; return v_(x, o[1] - math.sqrt(max(.01, d)), z + cao_(f))
        raise KeyError(m)
    for lan in range(4):          # vai nang theo huong canh tay, ma dich duoi tay lai tinh tu vai: lap vai lan cho hoi tu
        KQ = {}
        for f in F:
            G = gtri(f); R5 = G["spine_05"][0]
            for s in "lr":
                T = TAY_[s]; d = _khoa([(a, diem(G, s, m, p, f)) for a, m, p, *_ in T], f); c = don(_khoa([(a, don(R5 @ R0.T @ np.asarray(KH0[s], float)) if m == "G" else don(truc(G, c))) for a, m, _, c, *_ in T], f))
                if hoa and f < hoa[2]: d, c = pha_("diem_" + s, d, f), don(pha_("cui_" + s, c, f))
                KQ.setdefault("diem_" + s, []).append((f, tr(d))); KQ.setdefault("cui_" + s, []).append((f, tr(R5.T @ c)))
        D.update(KQ); D["bam_l"] = D["bam_r"] = [(0, 1.), (n, 1.)]; g0[0] = 1
        for s in "lr":          # huong long ban tay -> goc up
            U = []
            for a, m, _, _, u, w in TAY_[s]:
                if m == "G": U.append((a, tuple(the["ban_" + s]))); continue
                if isinstance(u, tuple): G = gtri(min(max(a, 0), n)); u = goc_up(s, G, truc(G, u)); u = min(86., max(-88., u))
                U.append((a, (u, w, 0.)))
            D["ban_" + s] = [(f, tr(pha_("ban_" + s, _khoa(U, f), f))) for f in F]; D["ngon_" + s] = [(f, tr(pha_("ngon_" + s, v_(NAM), f))) for f in ((*range(hoa[2] + 1), n) if hoa else (0, n))]
    if not lap:
        D["bat_dau"] = dau or (hoa[:2] if hoa else (GIU, 0))
        if cuoi != "tha": D["ket_thuc"] = (GIU, 0)
    D.setdefault("dich", (0, -tien)); D.update(them); return D


def ngang_(G):
    """Huong nguc dang quay toi, bo phan cui / nghieng."""
    w = G["spine_05"][0] @ V(0, -1, 0); return goc3(z=math.degrees(math.atan2(w[0], -w[1])))


KHOA = {}          # ten don -> khoa day du cua than va chan, de don sau noi vao


def noi_dau(L, TAY_, dau):
    """Khung 0 = dung tu the cua don truoc o khung noi (tinh theo cho nhan vat dang dung luc do)."""
    ten, f = dau; E = KHO[ten]; M = KHOA[ten]; g = DD.v3(DD.duong_goc(E, DD.tho(E))[f]); T, G = DD.the_o(DD.goc_the(GOC_), E, f)
    for k in L:
        v = _khoa(M[k], f).copy()
        if k == "hong" or k[:4] == "chan": v[:2] -= g[:2]
        L[k] = [(0, v)] + [x for x in L[k] if x[0] > 0]
    for s in "lr": b = DD.cong(E["ban_" + s], f); TAY_[s] = [(0, "S", tuple(G["hand_" + s][1] - g), tuple(float(x) for x in T["khuyu"][s]), float(b[0]), float(b[1]))] + [x for x in TAY_[s] if x[0] > 0]


class Kho(dict):
    def __missing__(s, t): s[t] = dict(BO)[t](); return s[t]


KHO = Kho()


# ================================================================== the thu va ha tay
def chien_dau():
    """Dung thu: nhun nhe tren hai chan, hai nam tay nhip theo. Khung 0 dung bang the thu THU, de don danh noi vao va ve lai khong lech."""
    n = 60; C = lambda f, lan=1, d=0.: math.cos(2 * math.pi * lan * (f - d) / n) - math.cos(2 * math.pi * lan * d / n); F = range(-1, n + 2); H, c, g = THU["hong"], THU["chau"], THU["nguc"]; t = lambda k, f, x, z: (THU[k][0], tuple(v_(*THU[k][1]) + (x, 0, z)), *THU[k][2:])
    K = dict(hong=[(f, (H[0] + .010 * C(f, 1, 8), H[1] + .006 * C(f, 1, 20), H[2] + .008 * C(f, 2, 3))) for f in F], chau=[(f, (c[0], c[1] - .8 * C(f, 1, 11), c[2] + 1.2 * C(f, 1, 14))) for f in F], nguc=[(f, (g[0] + .8 * C(f, 2, 8), 0, g[2] + 1. * C(f, 1, 19))) for f in F],
             tay_l=[(f, *t("tay_l", f, .004 * C(f, 1, 22), .008 * C(f, 2, 9))) for f in F], tay_r=[(f, *t("tay_r", f, .004 * C(f, 1, 26), .007 * C(f, 2, 11))) for f in F])
    return dam("TN_TayKhong_ChienDau", n, 0., K, lap=True, dich=(0, 0))


def ve_dung_tho():
    """Het danh: hai tay ha xuong, hai chan buoc ve dang dung tha long."""
    n = 32
    K = dict(hong=[(0, None), (6, (-.010, .010, -.066)), (14, (.006, .0, -.040)), (24, (0, 0, -.004)), (n, (0, 0, 0))], chau=[(0, None), (8, (3, 0, -16)), (20, (.5, 0, -1)), (n, (0, 0, 0))], nguc=[(0, None), (9, (7, 0, -4)), (22, (.5, 0, 0)), (n, (0, 0, 0))],
        vai_l=[(0, None), (12, (0, 0)), (n, (0, 0))], vai_r=[(0, None), (12, (0, 0)), (n, (0, 0))], nhin=[(0, (0, -2)), (n, (0, -2))],
        tay_l=[(0, None), (7, "N", (.215, -.285, -.115), (.55, .30, -1), 14, 0), (20, "G", None, None, None, 0), (n, "G", None, None, None, 0)], tay_r=[(0, None), (8, "N", (-.235, -.235, -.150), (-.55, .35, -1), 10, 0), (22, "G", None, None, None, 0), (n, "G", None, None, None, 0)],
        chan_l=[(0, None), (3, None), (7, (.265, -.330), .028, 8, 10), (11.5, "tha"), (n, "tha")], chan_r=[(0, None), (11.5, None), (15, (-.290, .070), .030, -34, 18), (20, "tha"), (n, "tha")])
    return dam("TN_TayKhong_VeDungTho", n, 0., K, cuoi="tha")


# ================================================================== chuoi dam nhe
SAP = (0, 0, -1)          # long ban tay up xuong dat
TU = ("Y", (0, 1, .1))          # long ban tay quay ve phia minh


def dam1():
    """Dam thang trai: chan sau dap, chan truoc truot toi, vai trai dua toi che cam, nam tay di thang vao mat doi thu roi rut ve ngay."""
    n, T = 30, .20
    K = dict(hong=[(0, None), (3, (-.012, .036, -.084)), (5.5, (.004, -.060, -.082)), (8, (.016, -.205, -.084)), (10, (.018, -.226, -.088)), (15, (.006, -.190, -.078)), (n, None)],
        chau=[(0, None), (3, (3, 0, -23)), (7.6, (6, 1, -42)), (10, (6, 1, -44)), (15, (4, 0, -30)), (n, None)], nguc=[(0, None), (3.2, (10, 0, -2)), (7.8, (12, 2, -26)), (10, (12, 2, -28)), (15, (11, 0, -12)), (n, None)],
        vai_l=[(0, None), (4, (2, -3)), (8, (8, 14)), (10, (8, 14)), (15, None), (n, None)],
        tay_l=[(0, None), (3, "C", (.092, -.310, -.085), (.55, .12, -1), 18, 0), (5.4, "C", (.065, -.440, -.045), (.66, .10, -.85), 36, 0), (8, "T", (-.005, .982, 1.455), (.85, .10, -.52), SAP, 0), (9.2, "T", (-.006, .984, 1.453), (.85, .10, -.52), SAP, 0), (12, "C", (.045, -.480, -.040), (.66, .10, -.85), 46, 0), (15.5, None), (n, None)],
        tay_r=[(0, None), (8, "C", (-.085, -.185, -.085), (-.50, .15, -1), 18, 0), (15, None), (n, None)],
        chan_l=[(0, None), (2.6, None), (4.6, (.165, -.440), .030, -8, 4), (7.4, (.165, -.565), .004, -8, -4), (8.2, (.165, -.565), 0, -8, 0), (n, None)],
        chan_r=[(0, None), (3, (-.215, .165), 0, -44, 16), (8, (-.215, .165), 0, -42, 34), (10.5, (-.215, .165), 0, -42, 36), (12.5, (-.215, .080), .022, -43, 26), (15.5, (-.215, -.035), 0, -44, 16), (n, None)])
    return dam("TN_TayKhong_Dam1", n, T, K, pha=dict(lay_da=(0, 5), chem=(5, 10), theo=(10, 14), thu=(14, n)))


def dam2():
    """Dam thang phai noi sau dam1: got phai xoay, hong roi nguc roi vai roi nam tay; tay trai rut ve che cam."""
    n, T = 34, .22
    K = dict(hong=[(3, (-.030, .052, -.104)), (6, (.004, -.095, -.096)), (9, (.030, -.235, -.098)), (11, (.034, -.252, -.104)), (17, (.014, -.222, -.084)), (n, None)],
        chau=[(3, (4, 0, -46)), (8.2, (7, 2, 24)), (11, (7, 2, 30)), (17, (5, 1, 2)), (26, None), (n, None)], nguc=[(3.4, (9, -2, -27)), (8.8, (13, 4, 24)), (11, (13, 4, 28)), (17, (12, 1, 4)), (26, None), (n, None)],
        vai_l=[(4, (3, -2)), (9, (3, -6)), (17, None), (n, None)], vai_r=[(3.8, (4, -9)), (9, (8, 15)), (11, (8, 15)), (17, None), (n, None)],
        tay_r=[(3.4, "C", (-.175, -.085, -.100), (-.85, .40, -.60), 22, 0), (6, "C", (-.120, -.285, -.055), (-.80, .20, -.60), 40, 0), (9, "T", (.000, .982, 1.440), (-.85, .15, -.52), SAP, 0), (10.4, "T", (.006, .984, 1.434), (-.85, .15, -.52), SAP, 0), (14, "C", (-.060, -.430, -.055), (-.70, .15, -.85), 42, 0), (18.5, None), (n, None)],
        tay_l=[(4, "C", (.090, -.270, -.085), (.55, .12, -1), 20, 0), (9, "C", (.095, -.190, -.085), (.60, .25, -1), 16, 0), (12, "C", (.095, -.195, -.085), (.60, .25, -1), 16, 0), (19, None), (n, None)],
        chan_l=[(2.4, (.165, -.365), 0, -8, 0), (4.6, (.165, -.455), .028, -6, 4), (7.6, (.170, -.580), .004, -4, -4), (8.4, (.170, -.585), 0, -4, 0), (22, (.170, -.585), 0, -4, 0), (n, None)],
        chan_r=[(3, (-.215, .165), 0, -44, 20), (8.6, (-.215, .165), 0, 2, 50), (12, (-.215, .165), 0, 8, 54), (17, (-.215, .165), 0, -6, 44), (20.5, (-.215, .060), .030, -28, 24), (25, (-.215, -.055), 0, -44, 16), (n, None)])
    return dam("TN_TayKhong_Dam2", n, T, K, pha=dict(lay_da=(0, 6), chem=(6, 11), theo=(11, 16), thu=(16, n)), dau=("TN_TayKhong_Dam1", 14))


def dam3():
    """Moc ngang trai noi sau dam2: than dang van sang trai san, khuyu nang ngang vai, chan truoc xoay tren uc, ca than keo nam tay quet ngang qua cam doi thu."""
    n, T = 36, .10
    K = dict(hong=[(3.4, (.040, .020, -.108)), (7.6, (.012, -.085, -.096)), (11, (-.010, -.112, -.092)), (18, (-.004, -.100, -.082)), (28, None), (n, None)],
        chau=[(3.4, (5, 1, 14)), (7.4, (5, 1, -16)), (11, (4, 1, -46)), (18, (4, 0, -40)), (28, None), (n, None)], nguc=[(3.6, (10, 1, 16)), (7.8, (10, 0, -8)), (11.5, (10, 0, -24)), (18.5, (10, 0, -14)), (28, None), (n, None)],
        vai_l=[(3.6, (4, -6)), (7.8, (8, 8)), (11.5, (7, 10)), (19, None), (n, None)],
        tay_l=[(4.3, "Y", (.300, -.225, .105), ("Y", (.90, .25, -.35)), ("Y", (-.9, .4, 0)), 0), (6.2, "Y", (.300, -.355, .125), ("Y", (.96, .05, -.02)), ("Y", (-.8, .6, -.1)), 0), (8.1, "Y", (.105, -.435, .130), ("Y", (.97, -.05, .02)), ("Y", (-.6, .8, -.15)), 0), (11, "Y", (.015, -.430, .120), ("Y", (.97, -.05, -.05)), ("Y", (-.5, .85, -.15)), 0), (15.4, "Y", (.205, -.385, .060), ("Y", (.72, .10, -.75)), 20, 0), (22, None), (n, None)],
        tay_r=[(4, "C", (-.120, -.185, -.100), (-.50, .20, -1), 16, 0), (8, "Y", (-.165, -.200, .075), ("Y", (-.60, .45, -1)), 12, 0), (16, "Y", (-.165, -.200, .070), ("Y", (-.60, .45, -1)), 12, 0), (23, None), (n, None)],
        chan_l=[(.3, (.170, -.365), 0, -4, 0), (1.5, (.172, -.415), .020, -3, 4), (2.8, (.172, -.465), 0, -3, 2), (4.6, (.172, -.465), 0, -5, 3), (7.8, (.172, -.465), 0, -30, 18), (11, (.172, -.465), 0, -54, 28), (17, (.172, -.465), 0, -46, 22), (24, (.168, -.465), 0, -10, 0), (n, None)],
        chan_r=[(2.8, (-.215, .370), 0, -14, 46), (4.6, (-.215, .230), .024, -24, 34), (6.6, (-.215, .065), 0, -38, 22), (11, (-.215, .065), 0, -46, 8), (24, (-.215, .065), 0, -44, 16), (n, None)])
    return dam("TN_TayKhong_Dam3", n, T, K, pha=dict(lay_da=(0, 5), chem=(5, 10), theo=(10, 16), thu=(16, n)), dau=("TN_TayKhong_Dam2", 16))


def moc_len(f, tre=0, dinh=(-.010, -.345, .060), khuyu=(-.60, -.20, -1)):
    """Duong tay phai cua cu moc len, cham dich o khung f: khuyu thuc toi truoc roi nam tay di len thang giua mat."""
    return [(f - 2.3, "Y", (-.215, -.300, -.170), ("Y", (-.45, .60, -.70)), ("Y", (.3, .6, .8)), 0), (f, "C", (-.015, -.440, -.150), (-.50, .20, -1), (0, 1, .15), 0), (f + 2.5, "C", dinh, khuyu, (0, 1, .1), 0), (f + 6.4 + tre, "C", (-.105, -.265, -.035), (-.48, .10, -1), 4, 0)]


def dam4():
    """Moc len phai noi sau dam3: ha goi, nam tay phai tut xuong canh suon roi hai chan dap len, hong day nam tay di len duoi cam doi thu."""
    n, T = 38, .12
    K = dict(hong=[(4.8, (-.036, .015, -.165)), (9.2, (.012, -.125, -.080)), (11.7, (.018, -.150, -.046)), (18, (.006, -.134, -.066)), (28, None), (n, None)],
        chau=[(4.8, (8, -3, -48)), (9, (1, 1, 0)), (11.8, (-3, 2, 16)), (18, (2, 1, -2)), (28, None), (n, None)], nguc=[(5, (16, -8, -22)), (9.3, (6, 4, 8)), (12.2, (-1, 6, 18)), (18.5, (8, 2, 4)), (28, None), (n, None)],
        vai_l=[(4, None), (11, (3, -6)), (18, None), (n, None)], vai_r=[(4.8, (-3, -8)), (9.2, (4, 12)), (12, (10, 13)), (19, None), (n, None)],
        tay_r=[(2.2, "Y", (-.275, -.270, -.085), ("Y", (-.70, .60, -.60)), 10, 0), (4.9, "Y", (-.265, -.145, -.235), ("Y", (-.45, .90, -.20)), ("Y", (.8, .3, .6)), 0)] + moc_len(9.3) + [(21, None), (n, None)],
        tay_l=[(5.4, "C", (.125, -.290, -.060), (.52, .15, -1), 20, 0), (11, "C", (.120, -.205, -.085), (.55, .25, -1), 16, 0), (19, None), (n, None)],
        chan_l=[(1, (.172, -.365), 0, -44, 18), (3, (.170, -.430), .022, -24, 6), (5.2, (.165, -.485), 0, -8, 0), (n, None)],
        chan_r=[(5, (-.215, .165), 0, -44, 22), (9, (-.215, .165), 0, -12, 46), (12, (-.215, .165), 0, 0, 54), (17, (-.215, .165), 0, -8, 42), (20.5, (-.215, .100), .028, -28, 26), (24.5, (-.215, .045), 0, -44, 16), (n, None)])
    return dam("TN_TayKhong_Dam4", n, T, K, pha=dict(lay_da=(0, 6), chem=(6, 12), theo=(12, 17), thu=(17, n)), dau=("TN_TayKhong_Dam3", 16))


# khung, dui, goi, ban chan, dang, goc mui chan (do): duong chan phai cua cu dap
DAP = [(8.4, 20, 84, 62, 7, -17), (9.9, 40, 105, 46, 6, -13), (11.5, 68, 118, 28, 5, -10), (13, 92, 122, 12, 4, -8), (14.2, 102, 112, -2, 3, -7), (15.2, 103, 82, -22, 2, -6), (16.1, 100, 44, -50, 1, -5), (17, 95, 13, -76, 0, -4), (19.5, 93, 12, -75, 0, -4), (21.2, 90, 44, -50, 2, -5), (23.2, 78, 82, -18, 4, -8), (25.6, 54, 90, 4, 9, -16), (28.2, 30, 76, 16, 14, -30)]


def da():
    """Dap ngang that lung, don ket chuoi, noi sau dam4: chan trai buoc len lam tru, goi phai co cao roi dap long ban chan, nguoi nga sau giu thang bang, thu chan ve the thu."""
    n, T = 46, .30
    K = dict(hong=[(2.8, (.006, -.010, -.090)), (7.5, (.072, -.265, -.082)), (12.5, (.096, -.425, -.040)), (17, (.092, -.560, -.044)), (19.5, (.092, -.578, -.052)), (25, (.078, -.495, -.072)), (31.5, (.032, -.365, -.104)), (40, None), (n, None)],
        chau=[(3, (4, 0, 4)), (8, (2, 2, 0)), (13, (-6, 5, 8)), (17, (-9, 4, 24)), (19.5, (-9, 4, 25)), (25, (-3, 3, 6)), (31.5, (4, 0, -18)), (40, None), (n, None)], nguc=[(3.5, (9, 0, 2)), (12.5, (12, -4, -8)), (17, (5, -5, -24)), (20, (5, -5, -24)), (26, (10, -2, -16)), (33, (11, 0, -10)), (41, None), (n, None)],
        tay_r=[(6, "Y", (-.255, -.290, .030), ("Y", (-.60, .30, -.90)), 16, 0), (12, "Y", (-.310, -.200, -.060), ("Y", (-.70, .45, -.80)), 24, 0), (17, "Y", (-.330, -.060, -.290), ("Y", (-.42, .75, -.60)), 34, 0), (20.5, "Y", (-.330, -.055, -.295), ("Y", (-.42, .75, -.60)), 34, 0), (26, "Y", (-.300, -.190, -.080), ("Y", (-.65, .45, -.80)), 24, 0), (34, None), (n, None)],
        tay_l=[(6, "Y", (.215, -.310, .075), ("Y", (.55, .15, -1)), 20, 0), (12.5, "Y", (.195, -.325, .115), ("Y", (.60, .10, -.9)), 24, 0), (17, "Y", (.190, -.325, .140), ("Y", (.62, .10, -.9)), 26, 0), (21, "Y", (.190, -.325, .140), ("Y", (.62, .10, -.9)), 26, 0), (30, "Y", (.215, -.330, .080), ("Y", (.55, .15, -1)), 22, 0), (37, None), (n, None)],
        chan_l=[(1.8, (.165, -.365), 0, -8, 0), (3.6, (.165, -.440), .032, 0, 12), (5.8, (.165, -.600), .020, 14, 2), (7.6, (.165, -.665), 0, 24, -5), (9, (.165, -.665), 0, 26, 0), (33, (.165, -.665), 0, 26, 0), (35.5, (.165, -.665), 0, 12, 5), (39, (.165, -.665), 0, -8, 0), (n, None)],
        chan_r=[(5, (-.215, .285), 0, -8, 44), (6.6, (-.212, .285), .004, -12, 52), (31.5, (-.215, -.135), 0, -40, 12), (35, (-.215, -.135), 0, -44, 16), (n, None)])
    D = dam("TN_TayKhong_Da", n, T, K, pha=dict(lay_da=(0, 16), chem=(16, 20), theo=(20, 25), thu=(25, n)), dau=("TN_TayKhong_Dam4", 16)); Q = DD.goc_the(GOC_); z0 = kenh_the(GOC_)["chan_r"][3]
    V_ = [(f, *chan_goc(D, "r", f, a, b, c, d, z)) for f, a, b, c, d, z in DAP]; ngoai = lambda f: f < 6.7 or f > 31.4
    D["chan_r"] = [x for x in D["chan_r"] if ngoai(x[0])] + [(f, v) for f, v, _ in V_]; D["got_r"] = [x for x in D["got_r"] if ngoai(x[0])] + [(f, g) for f, _, g in V_]; [D[k].sort(key=lambda x: x[0]) for k in ("chan_r", "got_r")]
    g0 = lambda z: tr(goc3(z=z - z0) @ don(v_(*Q["T"]["goi"]["r"]))); D["goi_r"] = [(0, g0(-8)), (5, g0(-8))] + [(f, tr(goc3(y=d) @ V(0, -math.sin(math.radians(a - b / 2 + 90)), -math.cos(math.radians(a - b / 2 + 90))))) for f, a, b, c, d, z in DAP[1:]] + [(31.5, g0(-40)), (35, g0(-44)), (n, g0(-44))]
    return D


# ================================================================== dam manh
LAY_DA = dict(hong=[(0, None), (5, (-.026, .058, -.094)), (12.5, (-.046, .094, -.112))], chau=[(0, None), (5, (2, -1, -44)), (12.5, (-3, -3, -55))], nguc=[(0, None), (5.5, (9, -2, -18)), (13, (0, -7, -28))], vai_l=[(0, None), (12, (3, 8))], vai_r=[(0, None), (6, (4, -6)), (13, (12, -12))],
    tay_r=[(0, None), (5, "Y", (-.300, -.215, .020), ("Y", (-.85, .35, -.45)), ("Y", (.9, -.2, -.3)), 0), (9, "Y", (-.378, -.145, .150), ("Y", (-.92, .33, .0)), ("Y", (.8, -.5, -.3)), 0), (13, "Y", (-.378, -.100, .235), ("Y", (-.92, .26, .18)), ("Y", (.7, -.65, -.25)), 0)],
    tay_l=[(0, None), (6, "C", (.095, -.370, -.060), (.55, .10, -1), 26, 0), (13, "C", (.100, -.430, -.040), (.60, .05, -1), 34, 0)])


def dam_manh():
    """Trong kich tay khong: don nguoi len chan sau, khuyu phai nang ngang vai keo ra sau, chan trai buoc toi roi ca than quat nam tay bo cheo tu tren xuong."""
    n, T = 56, .42; L = LAY_DA
    K = dict(hong=L["hong"] + [(15.8, (-.008, -.150, -.110)), (19.4, (.040, -.395, -.128)), (23, (.050, -.470, -.176)), (29, (.040, -.462, -.160)), (41, (.006, -.408, -.080)), (n, None)],
        chau=L["chau"] + [(16, (3, -1, -24)), (19.6, (11, 3, 30)), (23.5, (13, 3, 44)), (30, (11, 2, 36)), (42, None), (n, None)], nguc=L["nguc"] + [(16.6, (7, -3, -16)), (20, (19, 5, 24)), (24, (24, 5, 34)), (31, (19, 3, 26)), (43, None), (n, None)],
        vai_l=L["vai_l"] + [(20, (2, -8)), (32, None), (n, None)], vai_r=L["vai_r"] + [(16.4, (13, -2)), (19.6, (11, 16)), (25, (4, 16)), (36, None), (n, None)],
        tay_r=L["tay_r"] + [(15.8, "Y", (-.345, -.235, .285), ("Y", (-.90, .10, .30)), ("Y", (.5, -.5, -.7)), 0), (17.6, "Y", (-.190, -.440, .215), ("Y", (-.92, -.05, .25)), ("Y", (.1, -.1, -1)), 0), (19.4, "T", (.000, .965, 1.395), (-.95, .10, .12), (-.2, .25, -1), 0), (23, "T", (.190, .930, 1.060), (-.92, .05, .05), (-.4, .5, -.8), 0), (28.5, "Y", (.040, -.420, -.110), ("Y", (-.90, .10, -.45)), 50, 0), (33.5, "Y", (-.130, -.390, -.060), ("Y", (-.75, .15, -.80)), 30, 0), (40, None), (n, None)],
        tay_l=L["tay_l"] + [(16, "C", (.110, -.390, -.070), (.60, .10, -1), 30, 0), (20, "C", (.120, -.165, -.100), (.50, .10, -1), 14, 0), (26, "C", (.120, -.165, -.100), (.50, .10, -1), 14, 0), (33, "C", (.125, -.190, -.095), (.52, .12, -1), 16, 0), (42, None), (n, None)],
        chan_l=[(0, None), (7.4, None), (9.6, (.166, -.480), .055, -8, 12), (13.4, (.168, -.720), .024, -6, -10), (15.8, (.168, -.785), 0, -4, -6), (17, (.168, -.785), 0, -4, 0), (n, None)],
        chan_r=[(0, None), (12, (-.215, .165), 0, -52, 4), (15.6, (-.215, .165), 0, -36, 24), (18.4, (-.215, .165), 0, -8, 46), (20, (-.215, .130), .004, 4, 58), (23.5, (-.215, -.010), 0, 12, 62), (30, (-.215, -.010), 0, 8, 58), (34.5, (-.215, -.130), .032, -18, 30), (40, (-.215, -.255), 0, -44, 16), (n, None)], nhin=[(0, (0, -2)), (19, (0, -2)), (24, (3, -9)), (30, (3, -8)), (42, (0, -2)), (n, (0, -2))])
    return dam("TN_TayKhong_DamManh", n, T, K, pha=dict(lay_da=(0, 15), chem=(15, 21), theo=(21, 30), thu=(30, n)))


def rung(K, bien, f0=20, f1=46, cach=2):
    """Run nhe vi gong suc trong luc giu don: bien do tang dan, moi `cach` khung doi chieu."""
    G = [(float(f), tuple(_khoa([(a, v) for a, v in K if v is not None], f) + (-1) ** i * v_(*bien) * (.3 + .7 * (f - f0) / (f1 - f0)))) for i, f in enumerate(np.arange(f0, f1 + .01, cach))]; return [k for k in K if k[0] < f0] + G + [k for k in K if k[0] > f1]


def dam_tu_luc():
    """Dam tu luc: lay da nhu DamManh nhung sau hon, gong nguoi giu don (khung 19..47), roi bo nhao ca nguoi toi truoc."""
    n, T = 100, .95; L = LAY_DA
    K = dict(hong=rung(L["hong"] + [(19, (-.056, .110, -.140)), (47, (-.070, .122, -.172)), (51, (-.030, -.030, -.130)), (55, (.020, -.490, -.066)), (58, (.042, -.845, -.118)), (61.5, (.052, -.985, -.190)), (68, (.044, -.995, -.182)), (82, (.006, -.938, -.084)), (n, None)], (.0012, .0015, .0015)),
        chau=rung(L["chau"] + [(19, (-4, -3, -56)), (47, (-5, -4, -60)), (51.5, (0, -2, -46)), (57.8, (11, 3, 30)), (62, (14, 3, 48)), (69, (12, 2, 40)), (83, None), (n, None)], (.0, .2, .4)), nguc=rung(L["nguc"] + [(19, (-3, -8, -29)), (47, (-6, -9, -32)), (52.5, (2, -5, -34)), (58.3, (19, 5, 24)), (62.5, (26, 5, 36)), (70, (20, 3, 28)), (84, None), (n, None)], (.5, .2, .6)),
        vai_l=L["vai_l"] + [(47, (4, 10)), (58.4, (2, -8)), (71, None), (n, None)], vai_r=L["vai_r"] + [(19, (13, -14)), (47, (15, -16)), (54, (14, -6)), (58.2, (11, 16)), (64, (4, 17)), (76, None), (n, None)],
        tay_r=L["tay_r"] + [(19, "Y", (-.380, -.085, .245), ("Y", (-.92, .24, .20)), ("Y", (.7, -.65, -.25)), 0), (47, "Y", (-.382, -.068, .250), ("Y", (-.90, .30, .22)), ("Y", (.7, -.65, -.25)), 0), (54, "Y", (-.350, -.220, .290), ("Y", (-.90, .12, .30)), ("Y", (.5, -.5, -.7)), 0), (56.3, "Y", (-.190, -.440, .215), ("Y", (-.92, -.05, .25)), ("Y", (.1, -.1, -1)), 0), (58, "T", (.000, .970, 1.380), (-.95, .10, .12), (-.2, .25, -1), 0), (61.5, "T", (.200, .930, 1.000), (-.92, .05, .05), (-.4, .5, -.8), 0), (68.5, "Y", (.040, -.420, -.120), ("Y", (-.90, .10, -.45)), 50, 0), (74, "Y", (-.130, -.390, -.060), ("Y", (-.75, .15, -.80)), 30, 0), (81, None), (n, None)],
        tay_l=L["tay_l"] + [(19, "C", (.100, -.420, -.045), (.60, .05, -1), 34, 0), (47, "C", (.095, -.405, -.050), (.60, .05, -1), 34, 0), (53, "C", (.110, -.400, -.070), (.60, .10, -1), 30, 0), (58.6, "C", (.120, -.165, -.100), (.50, .10, -1), 14, 0), (66, "C", (.120, -.165, -.100), (.50, .10, -1), 14, 0), (74, "C", (.125, -.190, -.095), (.52, .12, -1), 16, 0), (83, None), (n, None)],
        chan_l=[(0, None), (48.6, None), (50.6, (.166, -.480), .070, -8, 14), (55, (.168, -1.235), .030, -6, -12), (56.8, (.168, -1.315), 0, -4, -6), (58.4, (.168, -1.315), 0, -4, 0), (n, None)],
        chan_r=[(0, None), (12, (-.215, .165), 0, -52, 4), (47, (-.215, .165), 0, -54, 2), (51, (-.215, .165), 0, -42, 32), (53.6, (-.215, .165), 0, -24, 58), (55.4, (-.215, .060), .034, -14, 64), (59, (-.215, -.330), .020, 2, 62), (62, (-.215, -.470), 0, 8, 60), (70, (-.215, -.470), 0, 8, 56), (75, (-.215, -.640), .036, -18, 30), (81, (-.215, -.785), 0, -44, 16), (n, None)], nhin=[(0, (0, -2)), (57, (0, -2)), (63, (3, -11)), (70, (3, -9)), (83, (0, -2)), (n, (0, -2))])
    return dam("TN_TayKhong_DamTuLuc", n, T, K, pha=dict(lay_da=(0, 19), giu=(19, 47), chem=(47, 60), theo=(60, 70), thu=(70, n)))


# ================================================================== don theo tinh huong: dang chay nhanh, vua lan xong, dang o tren khong
def dam_chay():
    """Dang chay nhanh: dap chan trai bat toi, nam tay phai keo ra sau tai roi dam thang dung luc chan trai cham dat, chan phai buoc theo ham lai."""
    n, T = 46, 2.72
    K = dict(hong=[(0, (.0, -.050, -.022)), (2, (.0, -.470, -.046)), (4.6, (.002, -1.010, .010)), (8, (.0, -1.560, .078)), (11, (.010, -1.960, .020)), (13, (.030, -2.170, -.080)), (16, (.040, -2.350, -.128)), (21, (.020, -2.475, -.104)), (29, (.004, -2.640, -.084)), (39, None), (n, None)],
        chau=[(0, (12, 0, 0)), (4.6, (6, 0, -18)), (9, (0, -3, -46)), (11, (5, -1, -20)), (13.2, (12, 3, 22)), (16.5, (14, 3, 34)), (24, (10, 1, 12)), (36, None), (n, None)], nguc=[(0, (10, 0, 0)), (5, (8, 0, -12)), (9.4, (3, -6, -30)), (11.4, (8, -3, -14)), (13.6, (18, 5, 24)), (17, (20, 5, 30)), (25, (14, 1, 4)), (37, None), (n, None)],
        vai_r=[(0, None), (5, (4, -6)), (8.8, (10, -12)), (13, (9, 16)), (17, (7, 16)), (26, None), (n, None)], vai_l=[(0, None), (9, (3, 8)), (13.5, (2, -8)), (24, None), (n, None)],
        tay_r=[(0, "Y", (-.300, -.120, -.200), ("Y", (-.5, .9, -.3)), 20, 0), (5, "Y", (-.345, -.170, .010), ("Y", (-.80, .45, -.40)), ("Y", (.8, -.2, -.4)), 0), (8.6, "Y", (-.370, -.085, .190), ("Y", (-.85, .45, .10)), ("Y", (.7, -.6, -.3)), 0), (11.1, "Y", (-.290, -.330, .185), ("Y", (-.95, .10, -.10)), ("Y", (.2, -.1, -1)), 0), (13, "T", (.000, .982, 1.420), (-.90, .15, -.35), SAP, 0), (14.6, "T", (.010, .980, 1.400), (-.90, .15, -.35), SAP, 0), (17.8, "C", (-.055, -.470, -.050), (-.75, .15, -.80), 46, 0), (21.5, "C", (-.120, -.270, -.095), (-.60, .15, -1), 20, 0), (28, None), (n, None)],
        tay_l=[(0, "Y", (.215, -.330, -.080), ("Y", (.6, .6, -.8)), 16, 0), (6, "C", (.115, -.370, -.080), (.55, .10, -1), 24, 0), (9.6, "C", (.100, -.440, -.045), (.60, .05, -1), 34, 0), (13.6, "C", (.120, -.165, -.100), (.50, .10, -1), 14, 0), (18.5, "C", (.125, -.190, -.095), (.52, .12, -1), 16, 0), (26, None), (n, None)],
        chan_l=[(0, (.080, -.520), 0, 4, 0), (3, (.080, -.520), 0, 4, 22), (4, (.080, -.525), .003, 4, 60), (5.4, (.085, -.690), .110, 3, 72), (6.6, (.092, -.920), .200, 2, 68), (8.6, (.120, -1.560), .300, 0, 44), (11, (.155, -2.380), .150, -4, -6), (12.8, (.165, -2.600), .006, -6, -10), (14, (.165, -2.600), 0, -6, 0), (23, (.165, -2.600), 0, -8, 0), (26.5, (.165, -2.850), .040, -8, 6), (30.5, (.165, -3.085), 0, -8, -2), (32, (.165, -3.085), 0, -8, 0), (n, None)],
        chan_r=[(0, (-.060, .420), .430, -6, 64), (2, (-.060, -.350), .280, -6, 40), (4.6, (-.090, -1.220), .330, -8, 24), (7, (-.125, -1.500), .400, -10, 50), (10, (-.160, -1.530), .350, -12, 80), (13, (-.190, -1.615), .205, -14, 82), (16.6, (-.205, -1.985), .110, -26, 46), (19.6, (-.215, -2.270), .006, -38, 14), (20.6, (-.215, -2.270), 0, -40, 14), (30.5, (-.215, -2.270), 0, -44, 20), (33, (-.215, -2.420), .032, -44, 24), (36, (-.215, -2.555), 0, -44, 16), (n, None)], nhin=[(0, (0, -2)), (n, (0, -2))])
    return dam("TN_TayKhong_DamChay", n, T, K, pha=dict(lay_da=(0, 10), chem=(10, 15), theo=(15, 21), thu=(21, n)), hoa=("TN_TayKhong_ChayNhanh", 0, 6))


def dam_lan():
    """Ngay khi lan xong: dang ngoi xom thi dap hai chan bat len, moc len bang tay phai."""
    n, T = 40, .50
    K = dict(hong=[(0, (0, -.010, -.550)), (3, (-.012, -.150, -.480)), (6, (-.012, -.330, -.315)), (9.6, (.014, -.560, -.086)), (12, (.018, -.600, -.048)), (19, (.006, -.545, -.068)), (30, None), (n, None)],
        chau=[(0, (20, 0, -10)), (4, (18, -2, -34)), (9.2, (2, 1, 0)), (12, (-3, 2, 18)), (19, (2, 1, 0)), (30, None), (n, None)], nguc=[(0, (40, 0, 0)), (4.6, (26, -7, -24)), (9.6, (7, 4, 8)), (12.5, (-7, 7, 20)), (19.5, (8, 2, 4)), (30, None), (n, None)],
        vai_r=[(0, None), (5, (-3, -8)), (9.6, (5, 12)), (12.2, (15, 12)), (20, None), (n, None)], vai_l=[(0, None), (11, (3, -6)), (20, None), (n, None)],
        tay_r=[(0, "Y", (-.300, -.200, -.300), ("Y", (-.5, .9, -.2)), 20, 0), (4.8, "Y", (-.290, -.110, -.255), ("Y", (-.45, .90, -.20)), ("Y", (.8, .3, .6)), 0)] + moc_len(9.8, 1, (-.045, -.370, .155), (-.62, -.40, -1)) + [(23, None), (n, None)],
        tay_l=[(0, "Y", (.300, -.300, -.100), ("Y", (.7, .5, -.6)), 20, 0), (7.4, "C", (.130, -.300, -.065), (.55, .15, -1), 20, 0), (12, "C", (.135, -.165, -.095), (.55, .25, -1), 14, 0), (20, None), (n, None)],
        chan_l=[(0, (.200, -.560), .060, 6, -10), (2.4, (.180, -.740), .040, 0, -12), (4.6, (.165, -.865), 0, -6, -8), (6.2, (.165, -.865), 0, -8, 0), (n, None)],
        chan_r=[(0, (-.225, -.180), 0, -30, 20), (5, (-.225, -.180), 0, -30, 34), (9.6, (-.225, -.180), 0, -10, 52), (12.5, (-.225, -.180), 0, 0, 58), (17, (-.225, -.180), 0, -8, 46), (20.5, (-.220, -.260), .028, -28, 26), (24.5, (-.215, -.335), 0, -44, 16), (n, None)], nhin=[(0, (0, -6)), (8, (0, -2)), (n, (0, -2))])
    return dam("TN_TayKhong_DamLan", n, T, K, pha=dict(lay_da=(0, 7), chem=(7, 13), theo=(13, 18), thu=(18, n)), hoa=("TN_TayKhong_LanNe", 21, 6))


def nhay_dam(khong=False):
    """Nhay len roi nen nam tay tu tren cao xuong dung luc cham dat. Cung moc khung voi NhayChem: 20 dang bay, 33 giu don, 36 cham dat. khong=True: ban danh trong game khi DANG o tren khong, bo do cao bay vi game tu lo."""
    n, T = 66, 1.45; A, B = 17.5, 36; cao = lambda f: .46 * 4 * (f - A) / (B - A) * (1 - (f - A) / (B - A)) if A < f < B else 0.
    K = dict(hong=[(0, None), (5, (-.004, .040, -.120)), (9.5, (-.004, .000, -.205)), (13.5, (.0, -.150, -.120)), (A, (.0, -.420, .010)), (26, (.0, -.835, -.010)), (33, (.008, -1.165, -.030)), (B, (.014, -1.305, -.110)), (40, (.030, -1.440, -.330)), (46, (.028, -1.450, -.340)), (53, (.010, -1.435, -.190)), (61, None), (n, None)],
        chau=[(0, None), (9, (10, 0, -34)), (A, (-2, -2, -44)), (26, (-8, -3, -50)), (33, (-5, -2, -42)), (35, (0, -1, -28)), (37.8, (12, 2, 14)), (41, (20, 3, 26)), (46.5, (20, 3, 26)), (60, None), (n, None)], nguc=[(0, None), (9.5, (16, 0, -14)), (18, (-4, -5, -26)), (26.5, (-12, -6, -30)), (33.5, (-10, -5, -26)), (35.4, (-4, -3, -18)), (38.4, (28, 5, 20)), (41.6, (38, 5, 28)), (47, (36, 5, 26)), (61, None), (n, None)],
        vai_r=[(0, None), (10, (3, -8)), (19, (16, -10)), (34.5, (18, -10)), (38, (8, 14)), (42, (2, 16)), (47, (2, 15)), (59, None), (n, None)], vai_l=[(0, None), (19, (5, 8)), (34, (5, 8)), (38.5, (0, -8)), (47, (0, -6)), (60, None), (n, None)],
        tay_r=[(0, None), (6, "Y", (-.290, -.240, .020), ("Y", (-.80, .35, -.50)), 20, 0), (12, "Y", (-.365, -.110, .110), ("Y", (-.90, .40, .00)), ("Y", (.8, -.5, -.3)), 0), (19, "Y", (-.330, .020, .360), ("Y", (-.90, -.10, .35)), ("Y", (.5, -.8, .1)), 0), (26, "Y", (-.265, .055, .430), ("Y", (-.90, -.40, .30)), ("Y", (.3, -.9, .1)), 0), (33, "Y", (-.262, .050, .435), ("Y", (-.90, -.40, .30)), ("Y", (.3, -.9, .1)), 0), (35.3, "Y", (-.262, -.090, .445), ("Y", (-.92, -.35, .30)), ("Y", (.2, -.8, -.3)), 0), (36.8, "Y", (-.215, -.370, .330), ("Y", (-.95, -.15, .30)), ("Y", (.1, -.5, -.9)), 0), (38.4, "T", (-.010, .965, .960), (-.95, .10, .25), (-.15, .6, -.8), 0), (41.2, "T", (.050, .950, .630), (-.95, .10, .25), (-.2, .9, -.4), 0), (46, "T", (.050, .930, .630), (-.95, .10, .20), (-.2, .9, -.4), 0), (53, "Y", (-.120, -.400, -.060), ("Y", (-.80, .25, -.70)), 34, 0), (60.5, None), (n, None)],
        tay_l=[(0, None), (9, "C", (.115, -.370, -.090), (.55, .10, -1), 24, 0), (19, "C", (.075, -.440, -.085), (.60, .05, -1), 32, 0), (33, "C", (.070, -.450, -.090), (.60, .05, -1), 34, 0), (38.8, "C", (.120, -.165, -.100), (.50, .10, -1), 14, 0), (47, "C", (.125, -.190, -.095), (.52, .12, -1), 16, 0), (60.5, None), (n, None)],
        chan_l=[(0, None), (12.5, (.165, -.365), 0, -8, 10), (A, (.165, -.365), 0, -8, 60), (20, (.160, -.480), .060, -6, 72), (26, (.150, -.960), .200, -6, 52), (32, (.158, -1.560), .170, -8, 4), (35.2, (.165, -1.800), .020, -8, -8), (B, (.165, -1.815), 0, -8, -6), (37.4, (.165, -1.815), 0, -8, 0), (n, None)],
        chan_r=[(0, None), (12, (-.215, .165), 0, -40, 44), (14.2, (-.212, .140), .030, -34, 60), (17.5, (-.190, -.330), .280, -22, 46), (21, (-.180, -.720), .360, -18, 34), (26, (-.185, -.860), .320, -22, 52), (32, (-.205, -.960), .160, -30, 60), (36.4, (-.215, -1.020), .0, -30, 56), (41, (-.215, -1.020), 0, -24, 66), (48, (-.215, -1.020), 0, -26, 62), (52, (-.215, -1.130), .034, -36, 32), (57, (-.215, -1.285), 0, -44, 16), (n, None)], nhin=[(0, (0, -2)), (20, (0, -8)), (36, (0, -12)), (41, (3, -24)), (47, (3, -22)), (59, (0, -2)), (n, (0, -2))])
    return dam("TN_TayKhong_NhayDam" + ("Khong" if khong else ""), n, T, K, pha=dict(lay_da=(0, 17), bay=(17, 33), chem=(35, 40), theo=(40, 48), thu=(48, n)), nang=None if khong else cao)


BO = [("TN_TayKhong_ChienDau", chien_dau), ("TN_TayKhong_VeDungTho", ve_dung_tho), ("TN_TayKhong_Dam1", dam1), ("TN_TayKhong_Dam2", dam2), ("TN_TayKhong_Dam3", dam3), ("TN_TayKhong_Dam4", dam4), ("TN_TayKhong_Da", da), ("TN_TayKhong_DamManh", dam_manh), ("TN_TayKhong_DamTuLuc", dam_tu_luc),
      ("TN_TayKhong_DamChay", dam_chay), ("TN_TayKhong_DamLan", dam_lan), ("TN_TayKhong_NhayDam", nhay_dam), ("TN_TayKhong_NhayDamKhong", lambda: nhay_dam(True))]


if __name__ == "__main__":
    import thiet_ke_don as TK
    A = [a for a in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]) if a[:3] == "TN_"]; d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "don")
    for t in A or [t for t, _ in BO]: TK.ghi(KHO[t], os.path.join(d, tap_tin(t) + ".py"), "May sinh tu bo_dam.py, khong sua tay. Muon chinh: sua bo_dam.py roi chay: python chay.py bo_dam.py " + t)
    DD.DON.__init__(); [DD.DON.pop(t, None) for t in list(DD.DON.keys())]
    for t in A: print("=====", t); D = DD.DON[t]; DD.kiem(D, DD.rieng(D))
