"""Don danh cua Hoang Hiep. Moi don = cac duong khoa (khung, gia tri) cho hong, than, tay, luoi kiem, khien, chan; may tinh ra tu the tung khung.
Quy uoc: 30 khung / giay, bat dau va ket thuc o the chien dau (khung 0 cua ChienDau). None = gia tri cua the chien dau.
  hong      : (sang trai +X, lui +Y, len +Z) met, cong them vao the chien dau. Tien len truoc = Y am.
  pelvis, spine_01, spine_03, spine_05, neck_01, head, clavicle_l/r : (cui +/ngua -, nghieng, xoay trai + / phai -) do, cong them.
  tay_r, tay_l     : vi tri co tay tinh tu khop vai, theo truc cua NGUC (x+ = ben trai nhan vat, y- = phia truoc nguc, z+ = len), met; tay dai toi da .55.
  khuyu_r, khuyu_l : huong cui cho, truc cua nguc.   luoi : huong mui kiem, truc cua nguc.   xoan : xoay them quanh luoi kiem (do) de canh luoi di dau.
  khien     : (x, y, z) do, xoay them tam khien theo truc cua nguc.
  canh      : 0..1, muc tu xoay luoi cho canh luoi di dung huong chem (1 = khop han). Chi bat trong luc chem.
  got_l, got_r     : nhac got (do), xoay quanh uc ban chan.
  buoc      : [(chan, khung nhac, khung dat, (x, y) dat, goc mui chan z, do cao nhac)], toa do san tinh tu goc cua the chien dau.
  tien      : quang duong nhan vat tien len sau ca don (met) = dich chuyen goc (root motion).
Cac khoa tuy chon (dong tac di chuyen, khien, lan, nga):
  dich      : (x, y) met, dich chuyen goc theo hai chieu, thay cho `tien`.   goc : [(khung, (x, y))] duong di cua goc dat tay, thay cho duong tu tinh theo hong.
              Len xuong bac thang, leo thang: `dich` va `goc` co them so thu ba = goc len cao bao nhieu (met); khi do phai khai `goc` (tru dong tac lap), san khong tinh cho vai. Moi do cao (hong, chan, diem_*) van theo san luc dau.
  nen_l, nen_r     : [(khung, met)] do cao mat bac ma ban chan dang dung, de biet ban chan co cham dat khong khi no o tren bac.
  guong     : "TenKhac" = soi guong trai phai dong tac do (chi cho dong tac tay khong lap tai cho), khong can khoa nao khac ngoai ten, n, the, lap, pha.
  lap       : True = dong tac lap (di bo): khung cuoi trung khung dau sau khi tru dich chuyen goc, vai chay san vai vong.
  bat_dau   : (ten don, khung) = bat dau dung o tu the cua don khac tai khung do (chuoi chem); chan0 = {chan: (x, y, goc z)} cho dat chan luc dau; gio0 = pha gio luc dau. thiet_ke_don.py tu dien.
  chan_l, chan_r   : [(khung, (x, y, cao, goc mui chan z))] duong di dat tay cua ca ban chan, thay cho `buoc` cua chan do; hai khoa bang nhau = chan dung im. got_l, got_r van dung chung.
  theo_hong : [(khung, (trai, phai))] 0..1, muc ban chan di theo hong thay vi mat dat; chan_h_l, chan_h_r : [(khung, (x, y, z, gap mui chan))] vi tri co chan tinh tu khop hong theo truc hong.
  goi_l, goi_r     : [(khung, (x, y, z))] huong dau goi, truc the gioi (truc hong khi theo_hong = 1).
  tua_san   : [(khung, 0..1)] 1 = may tu dat do cao hong sao cho phan thap nhat cua than (dau, vai, lung, hong, goi, ban chan) vua cham san (lan, nga, nam); dung kem theo_hong va dat = True.
  cuon      : [(khung, do)] goc ngua cang tay trai om quai khien (khong khai = cua the goc).
  khien_giua: True = khien tron co tay cam o giua (khung.QUAI): tam khien nam ngay truoc nam tay trai, xoay theo ban tay. Ba the goc tn_* luon nhu vay.
  chi_kiem  : [(khung, (lech, ngua, muc))] huong mui kiem so voi huong nguoi di (do): lech + ra ngoai / - vao trong, ngua + len / - chuc xuong; muc 0..1 = keo kiem ve huong do bao nhieu. Tinh sau cung, de len `luoi`.
  hoa_dau   : (ten dong tac, khung, n, kieu, {chan: (tu, toi)}) = n khung dau chuyen dan tu tu the cua dong tac kia sang dong tac nay. kieu: "" = ca nguoi, hai chan buoc lan luot trong khoang khung ghi o cuoi (bo trong: moi chan nua doan); "than" = goc than va tay, hong va chan giu nguyen (chan dang cham dat); "tay" = chi hai tay. Dung cung bat_dau khi khung 0 khong trung tu the truoc do.
  khien_tay : [(khung, 0..1)] 1 = khien gan cung cang tay nhu that (dung khi tay khien di chuyen nhieu), 0 = khien giu huong theo nguc + `khien`.
  cao       : [(khung, met)] do cao ca nguoi bay len (nhay, roi). Chi dung de vai bay dung va de xem thu; KHONG ghi vao dong tac, vi trong Unreal nhan vat tu bay len theo luc nhay. roi = so met roi trong mot vong lap.
  the       : the goc cua dong tac, ten trong THE: "chien" (mac dinh), "tn_dung", "tn_thu", "tn_ngoi", hoac tay khong "khong", "khong_tn", "khong_ngoi". Bo dong tac TN_* sinh tu bo_tn.py.
  khong_ve  : True = dong tac ket thuc o tu the khac (vd nam chet), khong tro ve the goc; dat bot=0.
Dong tac TAY KHONG (the="khong", dung chung cho moi nhan vat): bat dau va ket thuc o THE["khong"]; khong dung tay_*, khuyu_*, luoi, khien, xoan, canh. Thay vao do:
  canh_l, canh_r   : (dua ra truoc + / ra sau -, dang ngang, xoay cang tay vao trong, gap khuyu) do theo truc nguc: canh tay nhu nguoi that, xuong vai tu nhac theo.
  ban_l, ban_r     : (up + / ngua -, gap ve long ban tay + / ngua ra mu -, nghieng ve ngon cai) do; 0 = ngon cai huong len. Gioi han that: up 80, ngua 85, gap 75, ngua ra mu 65, nghieng 20 / -30.
  ngon_l, ngon_r   : 0 = xoe thang, .35 = buong long, 1 = nam dam.
  bam_l, bam_r     : [(khung, 0..1)] 1 = co tay dat dung diem_l / diem_r, 0 = theo canh_*.   diem_* : [(khung, (x, y, z))] co tay trong toa do san, hoac theo truc dau goi / hong neu dat `neo_*`.
  cui_*            : [(khung, (x, y, z))] huong khuyu (truc nguc) khi bam.   long_* : [(khung, (hx, hy, hz, qx, qy, qz))] huong ban tay va huong long ban tay (truc the gioi) khi bam.
  neo_*            : ten xuong: diem_* tinh tu khop xuong do theo truc cua no (vd tay dat tren goi: "calf_l").
  cam              : True = than, chan, canh tay theo cach TAY KHONG nhung hai tay CAM kiem va khien nhu the chien dau (khong giau kiem khien): Di, Chay, ChayNhanh. Khong dung ngon_*; ban_l chi dung so dau (up / ngua ca cang tay, khien gan cung cang tay);
                     khien = xoay them tam khien quanh tay nam (truc nguc, do).
  giao             : [(khung, (cho nam, lan))] tay phai cam GIAO DAI, nam o cho cach chuoi bao nhieu met; lan = can giao lan quanh truc cua no (do). Tay trai cung nam can khi bam_l = 1. Cac dong tac TN_Giao_* deu sinh tu bo_giao.py."""
from mathutils import Quaternion
from khung import *
import lap_rap as L

NUA = 4          # so buoc nho moi khung khi tinh vai


# ================================================================== duong cong qua cac khoa: khong vot lo, dung lai o cuc tri
_CONG = {}          # he so da tinh cua tung bo khoa
def _he_so(K):
    t = np.array([k for k, _ in K], float); y = np.array([np.atleast_1d(np.asarray(v, float)) for _, v in K]); h = np.diff(t); d = np.diff(y, axis=0) / h[:, None]; m = np.zeros_like(y)
    for i in range(1, len(t) - 1):
        a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]; o = d[i - 1] * d[i] > 0
        m[i][o] = (a + b) / (a / d[i - 1][o] + b / d[i][o])
    return t, y, h, m


_DU = {}
def _du(K, v0):
    """Bo khoa K voi None = gia tri cua the chien dau (nho lai, khong dung lai moi lan goi)."""
    c = _DU.get(id(K))
    if c is None or c[0] is not K: c = _DU[id(K)] = (K, [(a, v0 if v is None else v) for a, v in K])
    return c[1]


def cong(K, f):
    """K = [(khung, vecto)], noi suy bac ba khong vot lo (kieu Auto Clamped cua Blender)."""
    c = _CONG.get(id(K))
    if c is None or c[0] is not K:
        c = (K, *_he_so(K))
        if len(K) > 2: _CONG[id(K)] = c
    _, t, y, h, m = c
    if len(t) == 1 or f <= t[0]: return y[0].copy()
    if f >= t[-1]: return y[-1].copy()
    i = int(np.searchsorted(t, f, side="right") - 1); u = (f - t[i]) / h[i]
    return (2 * u ** 3 - 3 * u ** 2 + 1) * y[i] + (u ** 3 - 2 * u ** 2 + u) * h[i] * m[i] + (3 * u ** 2 - 2 * u ** 3) * y[i + 1] + (u ** 3 - u ** 2) * h[i] * m[i + 1]


muot = lambda u: (lambda u: u * u * (3 - 2 * u))(min(1., max(0., u)))
THAN = ("pelvis", "spine_01", "spine_03", "spine_05", "neck_01", "head", "clavicle_l", "clavicle_r")
_c = L.day_du("chien")
la_khong = lambda the: (the or "chien")[:5] == "khong"          # the tay khong: "khong" (TayKhong_*), "khong_tn", "khong_ngoi" (TN_TayKhong_*)


def goc_khong(the="khong"):
    """The dung tay khong: goc cua moi dong tac TayKhong_*."""
    T = {"vat": 1., "cuon": 0., **THE[the]}; Q = dict(the=the, T=T)
    for s in "lr": Q["canh_" + s], Q["ban_" + s], Q["ngon_" + s] = (np.atleast_1d(np.array(T[k][s], float)) for k in ("canh", "ban", "ngon"))
    Q["G"] = the_o(Q, {}, 0.)[1]; Q["R"] = Q["G"]["spine_05"][0]; return Q


def goc_the(the="chien"):
    """The chien dau o khung 0 va cac so do cua no theo truc nguc. the = "khong...": the dung tay khong; ten khac trong THE (tn_dung, tn_thu, tn_ngoi): lay dung tu the do."""
    if la_khong(the): return goc_khong(the)
    T = L.chien(_c, 0.) if the == "chien" else L.day_du(the); G = giai(T); R = G["spine_05"][0]; Q = dict(T=T, G=G, R=R)
    for s in "lr": Q["tay_" + s] = R.T @ (G["hand_" + s][1] - G["upperarm_" + s][1]); Q["khuyu_" + s] = R.T @ don(T["khuyu"][s])
    Q["luoi"] = R.T @ don(T["luoi"]); Q["khien"], Q["khien_u"] = R.T @ don(T["khien"]), R.T @ don(T["khien_u"]); Q["xoan0"] = xoan_tay(G)[0]; Q["khien_ct"] = G["lowerarm_l"][0].T @ G["shield_l"][0]; return Q


def xoan_tay(G):
    """(goc van cang tay phai, goc gap co tay) do, so voi the goc."""
    a = don(GOC["hand_r"] - GOC["lowerarm_r"]); M = G["lowerarm_r"][0].T @ G["hand_r"][0]; b = M @ a; g = math.degrees(math.acos(max(-1, min(1, a @ b)))); k = cheo(b, a)
    X = (xoay(k, g) if np.linalg.norm(k) > 1e-6 else np.eye(3)) @ M; return math.degrees(math.atan2((X[2, 1] - X[1, 2]) * a[0] + (X[0, 2] - X[2, 0]) * a[1] + (X[1, 0] - X[0, 1]) * a[2], np.trace(X) - 1)), g


# ================================================================== ban chan
def ban_chan(Q, D, s, f):
    """-> (khop co chan, R ban chan, goc nhac got, lech goc z so voi the goc, muc cham dat 0..1): theo D["chan_s"] neu co, khong thi theo D["buoc"]; nhac got theo D["got_s"], dat got truoc khi buoc toi."""
    p = np.array(Q["T"]["co_chan"][s], float); F = Q["T"]["ban_chan"][s]; z = z0 = math.degrees(math.atan2(F[1, 0], F[0, 0])); nh = 0.; h = float(cong(D["got_" + s], f)[0]) if "got_" + s in D else 0.; cham = 1.
    if s in D.get("chan0", {}): x, y, z = D["chan0"][s]; p[:2] = x, y
    if "chan_" + s in D: x, y, nh, z = cong(D["chan_" + s], f); p[:2] = x, y; cham = 1 - muot(max(0., nh - (float(cong(D["nen_" + s], f)[0]) if "nen_" + s in D else 0.)) / .10)
    else:
        for c, a, b, q, g, cao in D.get("buoc", []):
            if c != s or f <= a: continue
            u = (f - a) / (b - a); v = muot(u); p[:2] = p[:2] * (1 - v) + np.array(q, float) * v; z = z * (1 - v) + g * v
            if u < 1: nh = cao * math.sin(math.pi * min(1, u) ** .85); h += 16 * math.sin(math.pi * min(1, u / .55)) - 11 * muot((u - .5) / .4)
            elif f < b + 3: h += -11 * (1 - muot((f - b) / 3))
    N = goc3(z=z); R = N @ goc3(x=h); ank, bal = GOC["foot_" + s], GOC["ball_" + s]; got = V(ank[0], ank[1] + .055, 0); tru = (bal if h >= 0 else got) * (1, 1, 0) + (0, 0, bal[2] if h >= 0 else 0)
    w = p + N @ (tru - ank) + R @ (ank - tru); w[2] += nh; return w, R, h, z - z0, cham


THAN_TRON = [("head", V(0, .01, .10), .125), ("upperarm_l", V(0, 0, 0), .115), ("upperarm_r", V(0, 0, 0), .115), ("spine_05", V(0, .03, .05), .165), ("spine_03", V(0, .02, 0), .16), ("spine_01", V(0, .02, 0), .16), ("pelvis", V(0, .02, -.03), .17), ("calf_l", V(0, -.01, 0), .065), ("calf_r", V(0, -.01, 0), .065), ("foot_l", V(0, 0, 0), .082), ("foot_r", V(0, 0, 0), .082), ("ball_l", V(0, -.04, 0), .025), ("ball_r", V(0, -.04, 0), .025)]          # than nguoi mac giap = cac qua cau (xuong, lech, ban kinh)


def _lan_quay(A, B, w):
    """Noi suy hai huong xoay theo duong ngan nhat."""
    if w <= 0: return A
    if w >= 1: return B
    a, b = _ra_q(A), _ra_q(B); b = -b if a @ b < 0 else b; return _tu_q(a * (1 - w) + b * w)


def _ra_q(R): return np.array(L._q(R))


def _tu_q(q): return np.array(Quaternion(don(q)).to_matrix())


def khoa_ban_tay(Q, D):
    """Huong ban tay phai (theo truc nguc) tai cac khoa `luoi`, roi noi suy lien tuc: co tay lat mem qua nhieu khung thay vi lat dot ngot luc luoi thang hang cang tay."""
    D = {k: v for k, v in D.items() if k not in ("chi_kiem", "hoa_dau")}; K = []; truoc = None; e = .25
    for f, _ in D["luoi"]:
        G3 = [the_o(Q, D, min(D["n"], max(0, f + d)))[1] for d in (-e, 0, e)]; R = G3[1]["hand_r"][0] @ xoay(KIEM["huong"], canh_theo(D, G3, f)); q = _ra_q(G3[1]["spine_05"][0].T @ R)
        if truoc is not None and q @ truoc < 0: q = -q
        K.append((f, q)); truoc = q
    return K


# ================================================================== tu the o khung f
_CAM = {}
def cam_kiem_khien(D, f, T, R5):
    """Dong tac cam=True: ngon tay nam can kiem, quai khien va cho gan khien vao cang tay deu lay dung cua the chien dau."""
    if not _CAM: _CAM.update(ct=goc_the()["khien_ct"], nam=THE["chien"]["nam"], cai=THE["chien"]["xoay"]["thumb_01_l"])
    k = TK["l"]; T["cuon"] = k["g0"] + k["dau"] * float(T["ban"].pop("l")[0]); T["nam"] = _CAM["nam"]; T["xoay"]["thumb_01_l"] = _CAM["cai"]; S = giai(T)["lowerarm_l"][0] @ _CAM["ct"]
    if "khien" in D: S = R5 @ goc3(*cong(D["khien"], f)) @ R5.T @ S
    T["khien_u"], T["khien"] = S @ KHIEN["u"], S @ KHIEN["n"]


def tay_khong(Q, D, f, T, A):
    """Dien hai tay cho dong tac tay khong vao T; A = tham so than va chan (chua co tay)."""
    X = T["xoay"]; gt = lambda k: cong(_du(D[k], Q[k]), f) if k in D else Q[k]; W = {s: float(cong(D["bam_" + s], f)[0]) if "bam_" + s in D else 0. for s in "lr"}; g = giai(A); R5 = g["spine_05"][0]; C = {}; H = {}
    for s in "lr":
        C[s] = canh_fk(s, gt("canh_" + s)); d = C[s][2]
        if W[s] > 0:
            p = V(*cong(D["diem_" + s], f)); n = D.get("neo_" + s)
            if n: p = g[n][1] + g[n][0] @ p
            H[s] = p; e = don(R5.T @ (p - g["upperarm_" + s][1])); d = don(d * (1 - W[s]) + e * W[s] * .9)
        X["clavicle_" + s] = X.get("clavicle_" + s, np.eye(3)) @ goc3(*vai_len(s, d))
    g = giai(A); R5 = g["spine_05"][0]; T["co_tay"], T["khuyu"], T["ban"], T["nam"], T["ban_the_gioi"] = {}, {}, {}, {}, {}
    for s in "lr":
        p = g["upperarm_" + s][1] + R5 @ C[s][0]; k = C[s][1]; w = W[s]
        if w > 0: p = p * (1 - w) + H[s] * w; k = don(k) * (1 - w) + don(cong(D["cui_" + s], f) if "cui_" + s in D else k) * w
        T["co_tay"][s] = p; T["khuyu"][s] = R5 @ don(k); T["ban"][s] = gt("ban_" + s); T["nam"][s] = ngon_tk(s, gt("ngon_" + s)[0])
    if D.get("cam"): cam_kiem_khien(D, f, T, R5)
    if "giao" in D: v = cong(D["giao"], f); T["truot"], T["lan"] = GIAO["tam"] - v[0], v[1]; T["nam"] = dict(r=NAM_GIAO["r"], l=pha_nam(T["nam"]["l"], NAM_GIAO["l"], W["l"]))          # cam giao: xem bo_giao.py
    if D.get("katana"): T["katana"] = True; T["nam"] = dict(r=NAM_KATANA["r"], l=pha_nam(T["nam"]["l"], NAM_KATANA["l"], W["l"]))          # katana hai tay: xem bo_katana.py
    if any(W[s] > 0 and "long_" + s in D for s in "lr"):
        G = giai(T)
        for s in "lr":
            if W[s] > 0 and "long_" + s in D: v = cong(D["long_" + s], f); T["ban_the_gioi"][s] = _lan_quay(G["hand_" + s][0], khung3(v[:3], v[3:]) @ khung3(TAY[s]["h"], TAY[s]["q"]).T, W[s])
    return T, giai(T)


def _hoa(D, T, G, f):
    """Dong tac khai `hoa_dau`: may khung dau pha dan tu tu the cua dong tac truoc. Tay, kiem tinh theo truc nguc; khien theo truc the gioi; hai chan buoc lan luot, khong nhac cung luc. Vat ao, ao choang (skirt_*, cape_*) do phan mo phong lo, khong pha."""
    ten, f0, n, kieu, buoc = (*D["hoa_dau"], "", None)[:5] if len(D["hoa_dau"]) < 5 else D["hoa_dau"]; buoc = {} if kieu else buoc or {"l": (0, n / 2), "r": (n / 2, n)}
    if f >= max([n, *(b for _, b in buoc.values())]): return T, G
    w = muot(f / n); E = DON[ten]; T0, G0 = the_o(goc_the(E.get("the", "chien")), E, f0); T = dict(T); a, b = G0["spine_05"][0], G["spine_05"][0]; L_ = lambda x, y, w=w: np.asarray(x, float) * (1 - w) + np.asarray(y, float) * w; H = lambda x, y, w=w: don(L_(don(x), don(y), w))
    if kieu != "tay":
        X0, X1 = T0["xoay"], T["xoay"]; I = np.eye(3); T["hong"] = T["hong"] if kieu == "than" else L_(T0["hong"], T["hong"]); T["xoay"] = {k: X1[k] if k[:5] in ("cape_", "skirt") else _lan_quay(X0.get(k, I), X1.get(k, I), w) for k in {**X0, **X1} if k in X1 or k[:5] not in ("cape_", "skirt")}
    if buoc:
        C, B, K = dict(T["co_chan"]), dict(T["ban_chan"]), dict(T["goi"])
        for s, (c, d) in buoc.items():
            u = min(1., max(0., (f - c) / (d - c))); v = muot(u); p, q = np.asarray(T0["co_chan"][s], float), np.asarray(C[s], float); nh = min(.045, float(np.linalg.norm((q - p)[:2])) * .3) * math.sin(math.pi * u)
            C[s] = L_(p, q, v) + V(0, 0, max(0., nh - max(0., q[2] - p[2]) * v * .3)); B[s] = _lan_quay(T0["ban_chan"][s], B[s], v); K[s] = H(T0["goi"][s], K[s], v)
        T["co_chan"], T["ban_chan"], T["goi"] = C, B, K
    g = giai({k: v for k, v in T.items() if k not in ("co_tay", "luoi", "khien", "khien_u", "cuon", "canh", "ban", "ngon", "nam", "ban_tay_r", "tay")}); R = g["spine_05"][0]
    T["co_tay"] = {s: g["upperarm_" + s][1] + R @ L_(a.T @ (G0["hand_" + s][1] - G0["upperarm_" + s][1]), b.T @ (G["hand_" + s][1] - G["upperarm_" + s][1])) for s in "lr"}
    T["khuyu"] = {s: R @ H(a.T @ don(T0["khuyu"][s]), b.T @ don(T["khuyu"][s])) for s in "lr"}; T["ban_tay_r"] = R @ _lan_quay(a.T @ G0["hand_r"][0], b.T @ G["hand_r"][0], w); T.pop("tay", None)
    T["khien"], T["khien_u"] = H(T0["khien"], T["khien"]), H(T0["khien_u"], T["khien_u"]); T["cuon"] = float(L_(T0["cuon"], T["cuon"])); T["cuon_r"] = float(L_(T0.get("cuon_r", 0.), T.get("cuon_r", 0.))); return T, giai(T)


def _chia_van(Q, T):
    """Sau khi doi huong ban tay phai: cang tay van theo mot nua, khong don het vao co tay."""
    r0 = Q["xoan0"] if "xoan0" in Q else None; van = lambda G, x: (xoan_tay(G)[0] - x + 180) % 360 - 180; T = {k: v for k, v in T.items() if k != "cuon_r"}; G = giai(T)
    if r0 is None: r0 = xoan_tay(giai({k: v for k, v in T.items() if k != "ban_tay_r"}))[0]          # dong tac cam = True: cang tay da van theo ban tay cu, chi chia phan moi them
    T["cuon_r"] = float(np.clip(.5 * van(G, r0), -45, 45)); return T, giai(T)


def the_o(Q, D, f, them_xoan=0.):
    T, G = _the_o(Q, D, f, them_xoan)
    if "hoa_dau" in D: T, G = _hoa(D, T, G, f)
    if "chi_kiem" in D:
        y, p, w = (float(x) for x in cong(D["chi_kiem"], f))
        if w > 1e-4:
            y, p = math.radians(y), math.radians(p); d, e = G["hand_r"][0] @ KIEM["huong"], V(-math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p)); k = cheo(d, e); l = np.linalg.norm(k)
            if l > 1e-6: T["ban_tay_r"] = xoay(k, math.degrees(math.atan2(l, d @ e)) * w) @ G["hand_r"][0]; T, G = _chia_van(Q, T)
    return T, G


def _the_o(Q, D, f, them_xoan=0.):
    T = {**Q["T"]}; T["hong"] = np.asarray(T["hong"], float) + (cong(D["hong"], f) if "hong" in D else 0); X = dict(T["xoay"]); T["xoay"] = X
    if D.get("khien_giua"): T["khien_giua"] = True
    for b in THAN:
        if b in D: X[b] = X.get(b, np.eye(3)) @ goc3(*cong(D[b], f))
    T["co_chan"], T["ban_chan"], T["goi"] = {}, {}, {}
    for s in "lr":
        p, R, h, dz, cham = ban_chan(Q, D, s, f); g = goc3(z=dz) @ V(*Q["T"]["goi"][s]); h = h * cham
        if "theo_hong" in D:          # lan, nga: ban chan di theo hong
            w = float(cong(D["theo_hong"], f)["lr".index(s)])
            if w > 0: Rp = X.get("pelvis", np.eye(3)); k = cong(D["chan_h_" + s], f); p = p * (1 - w) + (GOC["pelvis"] + T["hong"] + Rp @ k[:3]) * w; R = _lan_quay(R, Rp @ goc3(x=k[3]), w); g = don(g) * (1 - w) + Rp @ don((.15 if s == "l" else -.15, -1, 0)) * w; h *= 1 - w
        if "goi_" + s in D: v = cong(D["goi_" + s], f); g = v if "theo_hong" not in D else v * (1 - w) + X.get("pelvis", np.eye(3)) @ v * w
        T["co_chan"][s], T["ban_chan"][s], T["goi"][s] = p, R, g
        if h > 0: X["ball_" + s] = goc3(x=-h)
    A = {k: v for k, v in T.items() if k not in ("co_tay", "luoi", "khien", "khien_u", "cuon", "canh", "ban", "ngon", "nam")}; g = giai(A)
    if "tua_san" in D and (w := float(cong(D["tua_san"], f)[0])) > 0:
        z = -min((g[b][1] + g[b][0] @ d)[2] - r for b, d, r in THAN_TRON) * w; T["hong"] = T["hong"] + (0, 0, z); k = cong(D["theo_hong"], f) if "theo_hong" in D else (0, 0)
        for i, s in enumerate("lr"): T["co_chan"][s] = T["co_chan"][s] + V(0, 0, z * k[i])
        A["hong"] = T["hong"]; g = giai(A)
    if la_khong(Q.get("the")): return tay_khong(Q, D, f, T, A)
    R5 = g["spine_05"][0]
    gt = lambda k: cong(_du(D[k], Q[k]), f) if k in D else Q[k]
    T["co_tay"] = {s: g["upperarm_" + s][1] + R5 @ gt("tay_" + s) for s in "lr"}; T["khuyu"] = {s: R5 @ don(gt("khuyu_" + s)) for s in "lr"}; T["luoi"] = R5 @ don(gt("luoi"))
    if "cuon" in D: T["cuon"] = float(cong(D["cuon"], f)[0])
    K = R5 @ goc3(*cong(D["khien"], f)) if "khien" in D else R5; T["khien"], T["khien_u"] = K @ Q["khien"], K @ Q["khien_u"]
    if "_ban_tay" in D: q = cong(D["_ban_tay"], f); T["ban_tay_r"] = R5 @ _tu_q(q) @ xoay(KIEM["huong"], them_xoan)
    elif "xoan" in D: T["tay"] = dict(r=xoay(KIEM["huong"], float(cong(D["xoan"], f)[0])))
    if "khien_tay" in D and (w := float(cong(D["khien_tay"], f)[0])) > 0:          # khien buoc cung vao cang tay nhu o the chien dau
        ct = Q["khien_ct"]
        if D.get("khien_giua"):          # khien tay cam o giua: cang tay lat khac the goc cu, do lai cho khien gan vao cang tay
            k = round(float(np.ravel(cong(D["cuon"], f))[0]), 2) if "cuon" in D else None; C_ = Q.setdefault("_ct_giua", {})
            if k not in C_: C_[k] = giai({**Q["T"], "khien_giua": True, **({} if k is None else {"cuon": k})})["lowerarm_l"][0].T @ khung3(Q["T"]["khien"], Q["T"]["khien_u"]) @ khung3(KHIEN["n"], KHIEN["u"]).T
            H = khung3(KHIEN["n"], KHIEN["u"]); S = _lan_quay(khung3(T["khien"], T["khien_u"]) @ H.T, giai(T)["lowerarm_l"][0] @ C_[k], w) @ H; T["khien"], T["khien_u"] = S[:, 0], S[:, 1]; G = giai(T); T["cuon_r"] = float(np.clip(.5 * ((xoan_tay(G)[0] - Q["xoan0"] + 180) % 360 - 180), -45, 45)); return T, giai(T)          # giu dung huong mat khien (khong phai huong mui khien), de khi khien_tay ve 0 khong nhay
        H = khung3(KHIEN["u"], KHIEN["n"]); S = _lan_quay(khung3(T["khien_u"], T["khien"]) @ H.T, giai(T)["lowerarm_l"][0] @ ct, w) @ H; T["khien_u"], T["khien"] = S[:, 0], S[:, 1]
    G = giai(T); T["cuon_r"] = float(np.clip(.5 * ((xoan_tay(G)[0] - Q["xoan0"] + 180) % 360 - 180), -45, 45)); return T, giai(T)


# ================================================================== vai: ao choang, vat ao, day thung, khan theo quan tinh
DAY = [("cape_" + c, 4) for c in "abcde"] + [("skirt_%s_%%02d_%s" % (a, s), 2) for a in "fsb" for s in "lr"] + [("rope", 2), ("scarf", 2)]
CUOI = {n: b for n, _, a, b in THEM}; MANNY_TEN = {b["ten"] for b in MANNY}
CUNG = dict(cape=(260, 160, 105, 80), skirt=(420, 300), rope=(160, 110), scarf=(200, 140))          # do cung keo ve dang goc, dot tren cung hon
CAN = dict(cape=(24, 19, 15, 13), skirt=(28, 24), rope=(14, 12), scarf=(16, 13))                      # luc can
LECH = dict(cape=(14, 26, 38, 48), skirt=(16, 22), rope=(35, 45), scarf=(30, 40))                     # goc lech toi da (do) so voi dang goc


def _ten(d, n): return [(d % (i + 1)) if "%" in d else "%s_%02d" % (d, i + 1) for i in range(n)]


def _day(G, xs): return [G[xs[0]][1]] + [G[b][1] + G[b][0] @ (CUOI[b] - GOC[b]) for b in xs]


def _day_ra(p, a, b, r):
    """Day diem p ra khoi hinh vien nhong a-b ban kinh r."""
    d = b - a; t = min(1., max(0., (p - a) @ d / (d @ d))); q = a + d * t; e = p - q; l = np.linalg.norm(e); return p if l >= r or l < 1e-6 else q + e * (r / l)


def _theo_dui(G, y, k, b):
    """Dui co cao qua 60 do (ngoi, lan, nga): tam vat truoc nam tren dui va gap theo dui, tam hong gap theo mot nua, thay vi tuot xuong duoi dui."""
    if k == "b": return
    R = G["pelvis"][0]; u = R.T @ (G["calf_" + b][1] - G["thigh_" + b][1]); g = math.degrees(math.atan2(-u[1], -u[2])); w = muot((g - 60) / 35) * (1. if k == "f" else .5)
    if w <= 0: return
    D = [R.T @ (y[j + 1] - y[j]) for j in range(len(y) - 1)]
    for j, d in enumerate(D):
        a = (g - math.degrees(math.atan2(-d[1], -d[2]))) * w; y[j + 1] = y[j] + R @ (xoay(V(1, 0, 0), -a) @ d if a > 0 else d)


def _muot_day(Gs, Y, dai, r=12, sg=4.):
    """Lam muot theo thoi gian duong di cua day vai (toa do trong khung hong) de khong co buoc nhay khi vai doi ben; giu nguyen chieu dai."""
    R = np.array([G["pelvis"][0] for G in Gs]); n = len(Y); D = np.einsum("nji,ncmj->ncmi", R, Y[:, :, 1:] - Y[:, :, :-1]); g = np.exp(-.5 * (np.arange(-r, r + 1) / sg) ** 2); g /= g.sum(); E = np.pad(D, ((r, r), (0, 0), (0, 0), (0, 0)), "edge"); D = sum(E[x:n + x] * g[x] for x in range(2 * r + 1)); D *= (dai / np.maximum(np.linalg.norm(D, axis=-1), 1e-6))[..., None]; D = np.einsum("nij,ncmj->ncmi", R, D)
    for m in range(D.shape[2]): Y[:, :, m + 1] = Y[:, :, m] + D[:, :, m]


def _ham_xoay(Gs, Y, dai, toi_da):
    """Tung dot vat ao xoay (so voi hong) khong qua `toi_da` do moi khung: cho doi ben dot ngot duoc trai deu ra hai phia."""
    R = np.array([G["pelvis"][0] for G in Gs]); D = np.einsum("nji,ncmj->ncmi", R, Y[:, :, 1:] - Y[:, :, :-1]); D /= np.maximum(np.linalg.norm(D, axis=-1, keepdims=True), 1e-9); g0 = math.radians(toi_da / NUA)
    for c in range(D.shape[1]):
        for m in range(D.shape[2]):
            u = D[:, c, m]
            for lan in range(400):
                c_ = np.clip((u[1:] * u[:-1]).sum(1), -1, 1); g = np.arccos(c_); x = np.nonzero(g > g0 * 1.02)[0]
                if not len(x): break
                for i in x[::1 if lan % 2 else -1]:
                    a, b = u[i], u[i + 1]; w = math.acos(max(-1, min(1, float(a @ b))))
                    if w <= g0: continue
                    k = (w - g0) / 2 / w; s = math.sin(w)
                    if s < 1e-4: continue
                    u[i], u[i + 1] = (math.sin((1 - k) * w) * a + math.sin(k * w) * b) / s, (math.sin(k * w) * a + math.sin((1 - k) * w) * b) / s
            D[:, c, m] = u
    D = np.einsum("nij,ncmj->ncmi", R, D) * dai[None, :, :, None]
    for m in range(D.shape[2]): Y[:, :, m + 1] = Y[:, :, m] + D[:, :, m]


def _gioi_han(p, a, huong, dai, goc):
    """Dat p cach a dung `dai`, lech khong qua `goc` do so voi `huong`, khong vuot qua mat ngang."""
    e = don(p - a); h = don(huong); g = math.degrees(math.acos(max(-1, min(1, e @ h)))); k = cheo(e, h)
    if g > goc and np.linalg.norm(k) > 1e-6: e = xoay(k, g - goc) @ e
    tran = max(-.15, h[2] + .12)
    if e[2] > tran: n = np.linalg.norm(e[:2]); e = np.array([*(e[:2] / max(n, 1e-6) * math.sqrt(1 - tran * tran)), tran])
    return a + e * dai


# ------------------------------------------------------------------ ao choang: tam vai 5 day x 4 dot, va cham voi than, chan, vo kiem va mat san
LUOI_AO = np.array([[np.kron(np.interp(x, range(5), np.eye(5)[i]), np.interp(y, range(5), np.eye(5)[j])) for i in range(5) for j in range(5)] for x in np.arange(0, 4.1, .5) for y in np.arange(.5, 4.1, .5)])          # diem mau (9 x 8) = to hop cua 25 nut
TAN = np.array([20., 38., 58., 72.])          # goc lech toi da (do) cua tung dot so voi dang goc
NAM = 20          # lan, nga: than nga ngua ra sau qua chung nay do thi ao nam doc theo lung (nguoi de len ao) chu khong buong thang theo trong luc
NHANH_AO = 9.          # mep ao khong chay nhanh hon chung nay (m/s) so voi vai
CAO_AO, DAY_AO = .030, .080          # tam xuong cach san it nhat (m); luoi ao nam phia ngoai tam xuong bay nhieu: mat ngoai quay xuong san thi phai cao them
def _nghieng(R, R0, ngua=None):
    """Phan xoay dua than tren ve do nghieng cua the chien dau (giu huong quay): vai ru theo trong luc chu khong vuong theo lung. Nguoi nam ngang thi thoi."""
    g = math.degrees(math.acos(max(-1, min(1, R[2, 2])))); tu = 60 if ngua is None else 60 + (ngua - 60) * muot(-(R @ R0.T)[2, 1] / .35); w = 1 - muot((g - tu) / 35)
    if w <= 0: return None
    y = lambda A: 2 * math.degrees(math.atan2(A[1, 0] - A[0, 1], 1 + np.trace(A))); M = goc3(z=y(R) - y(R0)) @ R0 @ R.T; t = V(M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]); n = np.linalg.norm(t); x = math.degrees(math.atan2(n, np.trace(M) - 1)); return [np.eye(3) if n < 1e-6 or x * w * k < 1e-4 else xoay(t, x * w * k) for k in (.35, .8, 1., 1.)]


def _vat_can_ao(G):
    """Cac khoi (dau, cuoi, ban kinh, do lun toi da con day ra) day ao choang ra ngoai."""
    p = lambda b, x: G[b][1] + G[b][0] @ (x - GOC[b]); C = [(G["pelvis"][1], G["spine_05"][1], .215, .30), (p("pelvis", TUI), p("pelvis", TUI + V(.05, 0, -.05)), .085, .2), (G["scabbard"][1], p("scabbard", VO_KIEM[1]), .040, .12)]
    for s in "lr":
        k = -1 if s == "r" else 1; C += [(G["thigh_" + s][1], G["calf_" + s][1], .118, .30), (G["calf_" + s][1], G["foot_" + s][1], .092, .30), (G["foot_" + s][1], G["ball_" + s][1], .075, .30), (G["upperarm_" + s][1] * .5 + G["lowerarm_" + s][1] * .5, G["lowerarm_" + s][1], .070, .14)]
        for x in ("b", "s"): b1, b2 = "skirt_%s_01_%s" % (x, s), "skirt_%s_02_%s" % (x, s); C += [(G[b1][1], G[b2][1], .035, .2), (G[b2][1], p(b2, CUOI[b2]), .035, .2)]
    return np.array([c[0] for c in C]), np.array([c[1] for c in C]), np.array([c[2] for c in C]), np.array([c[3] for c in C])


def _phap(P):
    """Phap tuyen phia ngoai (lung) cua tam vai tai 25 nut; P (5, 5, 3)."""
    n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def _khung_dot(P):
    """Khung (5 day, 4 dot, 3, 3) cua tung dot vai: truc doc theo dot, phap tuyen tam vai."""
    y = P[:, 1:] - P[:, :-1]; y = y / np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-9); M = (P[:, 1:] + P[:, :-1]) / 2; n = np.cross(np.gradient(M, axis=0), y); n = n - y * (n * y).sum(-1, keepdims=True); n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); return np.stack([y, n, np.cross(y, n)], -1)


def _gap_ao(S, N, C, R):
    """Do day (diem mau, 3) dua tam vai ra khoi cac khoi; S diem mau, N phap tuyen ngoai, R ban kinh rieng tung cap (mau, khoi)."""
    A, B, _, sau = C; d = B - A; t = np.clip(((S[:, None] - A) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0, 1); e = S[:, None] - (A + t[..., None] * d); s = (e * N[:, None]).sum(-1); lp2 = (e * e).sum(-1) - s * s; h = np.sqrt(np.maximum(R * R - lp2, 0)); w = np.where((lp2 < R * R) & (s > -sau) & (s < h), h - s, 0); return N * w.max(1)[:, None]


def _phu_nguoi(q, h, C, dai):
    """Huong tung dot khi ao phu len nguoi nam sap: di ngang doc theo than, cao do bam mat tren cua cac khoi co the, ra ngoai than thi ru xuong san."""
    A, B, R, _ = C; d = B - A; r = np.zeros_like(h); than = (B[0] - A[0]) * (-1, -1, 0); than = don(than)          # khoi dau: hong -> nguc
    for c in range(5):
        x = q[c, 0].copy()
        for j in range(4):
            n = don(h[c, j] * (1, 1, 0) * .35 + than); y = x + n * dai[c, j]; t = np.clip(((y - A) * d)[:, :2].sum(-1) / np.maximum((d * d)[:, :2].sum(-1), 1e-9), 0, 1); m = A + t[:, None] * d; l = np.linalg.norm((y - m)[:, :2], axis=1); k = l < R; z = max([CAO_AO + .02] + [float(v) for v in (m[:, 2] + np.sqrt(np.maximum(R * R - l * l, 0)) + .012)[k]])
            dz = min(.5, max(-.75, (z - x[2]) / dai[c, j])); e = n * math.sqrt(1 - dz * dz) + V(0, 0, dz); r[c, j] = e; x = x + e * dai[c, j]
    return r


def mat_doc(D):
    """Dong tac lap tren cau thang (khoa bac): mat phang tua tren mep cac bac, dang (phap tuyen, c): diem p o tren khi p @ n >= c. Vai va vo kiem nam tren mat nay."""
    if "bac" not in D: return None
    B = D["bac"]; k = B["cao"] * B["len"] / B["sau"]; n = V(0, k, 1); c = B["z0"] - k * B["moc"] + B["cao"] / 2 + TREN; l = math.hypot(k, 1); return n / l, c / l, "di" if abs(float(v3(dich_goc(D))[1])) / D["n"] * 30 < 1.5 else "chay"


def _tren_doc(p, a, l, n, c, keo=0.):
    """Nhu _tren_san nhung san la mat phang nghieng p @ n = c; keo = vai cham doc bi keo le nguoc len phia sau lung bao nhieu, de khong gap vao chan."""
    h = p @ n
    if h >= c: return p
    b = a @ n; z = min(.98 * l, max(-.98 * l, c - b)); t = p - a; t = t - n * (t @ n); t = t + V(0, n[2], -n[1]) * l * keo * min(1, (c - h) / .15); return a + n * z + t / max(1e-9, np.linalg.norm(t)) * math.sqrt(l * l - z * z)


# ao choang tren cau thang: (mat cham ha xuong bao nhieu met so voi mep bac, cho ao cham cao hon mat do bao nhieu, phan goc ngua them cua tung dot ao cong don). Chay thi ao bay ra sau; di cham thi ao ru theo lung, vat duoi nam len bac
AO_BAC = {"chay": (0., -.03, np.radians(np.cumsum((.10, .25, .35, .30)))), "di": (.28, .08, np.radians(np.cumsum((.08, .20, .34, .38))))}
def _nam_doc(h, dau, dai, doc, ho, ngua):
    """Dang nghi cua ao tren cau thang: ca day ao ngua dan ra sau vua du cho moi khop nam tren mat doc, do gap chia deu cho bon dot nen duoi ao khong vent len."""
    h = h.copy(); c0 = doc[1] + CAO_AO + ho
    def quay(k, a): cs, sn = np.cos(ngua * a), np.sin(ngua * a); return np.stack([k[:, 0], k[:, 1] * cs - k[:, 2] * sn, k[:, 1] * sn + k[:, 2] * cs], 1)
    for c in range(5):
        thap = lambda k: float((dau[c] + np.cumsum(k * dai[c][:, None], 0)).dot(doc[0]).min() - c0)
        if thap(h[c]) >= 0: continue
        a, b = 0., 110.
        for _ in range(12):
            m = (a + b) / 2
            if thap(quay(h[c], m)) < 0: a = m
            else: b = m
        h[c] = quay(h[c], b)
    return h


def ao_choang(Gs, ra, bot, dat=False, the="chien", doc=None):
    """Mo phong ao choang qua cac buoc nho; ra = tu the da co vat ao. Ghi huong tung dot vao ra."""
    if doc: ha, ho, ngua = AO_BAC[doc[2]]; doc = (doc[0], doc[1] - ha)
    G0 = goc_the(the)["G"]; XS = [_ten("cape_" + c, 4) for c in "abcde"]; hinh = lambda G: np.array([_day(G, xs) for xs in XS]); q0 = hinh(G0); dt = 1 / (30 * NUA); n = len(Gs); dai = np.linalg.norm(q0[:, 1:] - q0[:, :-1], axis=-1); ks, cs = np.array(CUNG["cape"], float), np.array(CAN["cape"], float); cg, sg = np.cos(np.radians(TAN)), np.sin(np.radians(TAN)); W = LUOI_AO.copy(); W[:, ::5] = 0; N0 = _phap(q0).reshape(25, 3)
    mau = lambda P: LUOI_AO @ P.reshape(25, 3); C0 = _vat_can_ao(G0); S0 = mau(q0); d = C0[1] - C0[0]; t = np.clip(((S0[:, None] - C0[0]) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-9), 0, 1); R_ = np.minimum(C0[2], .97 * np.linalg.norm(S0[:, None] - (C0[0] + t[..., None] * d), axis=-1)); ngang = np.linalg.norm(q0[1:] - q0[:-1], axis=-1); Q_ = []; M_ = []
    for G in Gs:
        q = hinh(G); M = _nghieng(G["spine_05"][0], G0["spine_05"][0], NAM if dat else None); M_.append(M)
        if M is not None:
            e = q[:, 1:] - q[:, :-1]; q = q.copy()
            for j in range(4): q[:, j + 1] = q[:, j] + e[:, j] @ M[j].T
        Q_.append(q)
    P = Q_[0].copy(); v = np.zeros_like(P); KQ = [P.copy()]; ru = [muot((G["spine_05"][0][2, 1] - .30) / .45) for G in Gs] if dat == 2 else [0.] * n          # ru: 0..1, nguoi nam sap thi ao ru xuong, phu len lung va chan, khong giu dang xoe luc dung
    def day(P, C):
        n_ = LUOI_AO @ _phap(P).reshape(25, 3); n_ /= np.maximum(np.linalg.norm(n_, axis=1, keepdims=True), 1e-9); S = mau(P); D = _gap_ao(S, n_, C, R_); D[:, 2] = np.maximum(D[:, 2], CAO_AO + DAY_AO * np.maximum(0, -n_[:, 2]) - S[:, 2])
        if doc: e_ = np.maximum(0, doc[1] + CAO_AO + DAY_AO * .4 * np.maximum(0, -(n_ @ doc[0])) - S @ doc[0]); D[:, 2] += e_ / doc[0][2]
        a = np.linalg.norm(D, axis=1) > 1e-6
        if a.any(): w = W[a]; m = np.maximum(w.sum(0), 1e-9); P += (np.where(w.max(0) > 0, 1, 0)[:, None] * (w.T @ D[a]) / m[:, None] * np.minimum(1.25, m[:, None] * 2)).reshape(5, 5, 3)
        return P
    for i in range(1, n):
        q = Q_[i]; C = _vat_can_ao(ra[i]); cu = P.copy(); P[:, 0] = q[:, 0]; h = (q[:, 1:] - q[:, :-1]) / dai[..., None]
        if ru[i] > 0: h = h * (1 - ru[i]) + _phu_nguoi(q, h, C, dai) * ru[i]; h = h / np.linalg.norm(h, axis=-1, keepdims=True)
        if doc:          # dang nghi cua ao: cham mat cau thang thi nam xuoi theo doc len phia sau lung
            h = _nam_doc(h, P[:, 0], dai, doc, ho, ngua)
        for j in range(4): goc = P[:, j] + h[:, j] * dai[:, j, None]; v[:, j + 1] += (ks[j] * (goc - P[:, j + 1]) - cs[j] * v[:, j + 1]) * dt; P[:, j + 1] += v[:, j + 1] * dt
        for lan in range(4):
            for j in range(4):          # do dai, goc lech toi da
                e = P[:, j + 1] - P[:, j]; e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-9); c = (e * h[:, j]).sum(1, keepdims=True); x = e - h[:, j] * c; x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9); e = np.where(c < cg[j], h[:, j] * cg[j] + x * sg[j], e); P[:, j + 1] = P[:, j] + e * dai[:, j, None]
            for k in ((0, 2), (1, 3)):          # khoang cach giua cac day
                k = np.array(k); e = P[k + 1, 1:] - P[k, 1:]; l = np.linalg.norm(e, axis=-1); r = ngang[k, 1:]; w = e * ((l - np.clip(l, .5 * r, 1.15 * r)) / np.maximum(l, 1e-6) / 2)[..., None]; P[k, 1:] += w; P[k + 1, 1:] -= w
            P = day(P, C)
        if dat:          # rang buoc va mat san co the hat vai di xa trong mot buoc: gioi han quang duong so voi goc day
            d = P - cu - (P[:, :1] - cu[:, :1]); l = np.linalg.norm(d, axis=-1, keepdims=True); P -= d * (1 - np.minimum(1, NHANH_AO * dt / np.maximum(l, 1e-9)))
        zs = CAO_AO + DAY_AO * np.maximum(0, -_phap(P)[..., 2])
        for j in range(4):          # chot do dai tung dot (xuong khong co gian) ma van nam tren san
            e = P[:, j + 1] - P[:, j]; P[:, j + 1] = P[:, j] + e * (dai[:, j] / np.maximum(np.linalg.norm(e, axis=1), 1e-9))[:, None]
            for c in np.nonzero(P[:, j + 1, 2] < zs[:, j + 1])[0]: P[c, j + 1] = _tren_san(P[c, j + 1], P[c, j], dai[c, j], zs[c, j + 1])
            if doc:
                for c in range(5): P[c, j + 1] = _tren_doc(P[c, j + 1], P[c, j], dai[c, j], doc[0], doc[1] + CAO_AO)
        v = (P - cu) / dt; u = np.linalg.norm(v, axis=-1, keepdims=True); v *= np.minimum(1, 9 / np.maximum(u, 1e-6)); cham = P[..., 2] < zs + .01; v[cham] *= (.8, .8, .5)
        if doc: v[P @ doc[0] < doc[1] + CAO_AO + .01] *= .85
        if ru[i] > 0: w = muot((i / n - .74) / .16); P[:, 1:] = P[:, 1:] * (1 - w) + cu[:, 1:] * w; v *= 1 - w          # nam yen: vai lang dan roi dung han
        KQ.append(P.copy())
    for i in range(n):
        q = Q_[i]; k = 1 - muot((i - (n - 1 - bot * NUA)) / (bot * NUA)) if bot else 1.; PP = q + (KQ[i] - q) * k; F = _khung_dot(PP) @ np.swapaxes(_khung_dot(q), -1, -2)
        for c, xs in enumerate(XS):
            dau = q[c, 0]
            for j, b in enumerate(xs): R = F[c, j] @ (Gs[i][b][0] if M_[i] is None else M_[i][j] @ Gs[i][b][0]); ra[i][b] = (R, dau); dau = dau + R @ (CUOI[b] - GOC[b])


# ------------------------------------------------------------------ vat ao: day ra ngoai dui, quan va giap goi (do tren diem mau lay tu luoi that)
_MAU = {}
def mau_vat():
    """Diem mau cua vat ao va cua hai chan (vai_mau.npz, lap_rap.py ghi lai moi lan ghep). Chua co file thi bo qua buoc nay."""
    if not _MAU:
        f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vai_mau.npz"); _MAU["co"] = os.path.exists(f)
        if _MAU["co"]:
            d = np.load(f); X = [str(b) for b in d["xuong"]]; D_ = [_ten(a, m) for a, m in DAY if a[:5] == "skirt"]; J = np.zeros((len(d["S"]), len(D_), 2))
            for c, (b1, b2) in enumerate(D_):
                w1, w2 = d["WS"][:, X.index(b1)], d["WS"][:, X.index(b2)]; u = [np.clip(((d["S"] - GOC[b]) @ (CUOI[b] - GOC[b])) / ((CUOI[b] - GOC[b]) @ (CUOI[b] - GOC[b])), 0, 1.2) for b in (b1, b2)]; J[:, c, 0] = w1 * u[0] + w2 * np.maximum(0, 1 - u[1]); J[:, c, 1] = w2 * u[1]
            cs, ct = (np.argsort(d[k][:, 0] < 0, kind="stable") for k in "ST"); _MAU["chia"] = (int((d["S"][:, 0] >= 0).sum()), int((d["T"][:, 0] >= 0).sum()))          # xep ben trai truoc, ben phai sau: ben nao chi xet chan ben do
            _MAU.update(X=X, S=d["S"][cs], N=d["N"][cs], WS=d["WS"][cs], T=d["T"][ct], WT=d["WT"][ct], J=J.reshape(len(J), -1)[cs], day=D_, goc=np.array([GOC[b] for b in X])); _MAU["ho"] = None; G = goc_the()["G"]; D = _lun_vat(G); _MAU["ho"] = np.clip(-D, -.05, .012)          # khe ho san co o the chien dau thi giu nguyen, khong doi hinh dang do
    return _MAU if _MAU["co"] else None


def _dat_luoi(X, W, G, M, huong=None):
    R = np.array([G[b][0] for b in M["X"]]); p = np.array([G[b][1] for b in M["X"]]); A = np.einsum("kb,bij->kij", W, R); Y = np.einsum("kij,kj->ki", A, X) + W @ (p - np.einsum("bij,bj->bi", R, M["goc"])); return Y if huong is None else (Y, np.einsum("kij,kj->ki", A, huong))


def _lun(S, N, T):
    """Tung diem vai: chan nho ra ngoai mat vai bao nhieu (m, am = con cach). N da chuan hoa."""
    D = N @ T.T; D -= (S * N).sum(1)[:, None]; L = (S * S).sum(1)[:, None] + (T * T).sum(1) - 2 * S @ T.T; L -= D * D; D[(L >= .036 ** 2) | (D >= SAU_VAT)] = -1.; return D.max(1)


def _lun_vat(G):
    """Do loi chan cua tung diem mau vat ao o mot tu the."""
    M = _MAU; S, N = _dat_luoi(M["S"], M["WS"], G, M, M["N"]); T = _dat_luoi(M["T"], M["WT"], G, M); N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); a, b = M["chia"]; return np.concatenate([_lun(S[:a], N[:a], T[:b]), _lun(S[a:], N[a:], T[b:])])


SAU_VAT = .075          # chan nho qua vat ao toi muc nay thi day vai ra; hon nua la chan tho qua khe truoc hay gau ao, khong phai loi
def vat_ngoai_dui(ra, luot=2, dat=False):
    """Day cac chuoi vat ao ra cho toi khi khong con cho nao cua chan loi qua vai; phan day duoc lam muot theo thoi gian."""
    M = mau_vat()
    if not M or not luot: return
    n = len(ra); F = sorted({*range(0, n, 2), n - 1}); K = np.zeros((len(F), len(M["day"]) * 2, 3)); J = M["J"]; q = np.maximum((J * J).sum(1), .06); a, b = M["chia"]; ns = len(J); nt = len(M["T"])
    for k, G in zip(K, (ra[i] for i in F)):          # cach mot buoc nho tinh mot lan, giua hai lan thi noi suy: phan day con duoc lam muot +-3 khung
        S, N = _dat_luoi(M["S"], M["WS"], G, M, M["N"]); T = _dat_luoi(M["T"], M["WT"], G, M); N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9); gan = [np.arange(a), np.arange(a, ns)]; ben = (T[:b], T[b:])
        for lan in range(5):
            X = S + J @ k; D = np.full(ns, -1.)
            for c in (0, 1):
                if len(gan[c]): D[gan[c]] = _lun(X[gan[c]], N[gan[c]], ben[c])
            D += M["ho"]
            if not lan: gan = [g[D[g] > -.045] for g in gan]          # diem con xa chan thi cac vong sau khoi tinh
            o = D > 5e-4
            if not o.any(): break
            w = J[o]; k += (w.T @ (N[o] * (D[o] / q[o])[:, None])) / np.maximum(w.sum(0) / np.maximum(w.max(0), 1e-6), 1.)[:, None] * 1.3; l = np.linalg.norm(k, axis=1, keepdims=True); k *= np.minimum(1, .16 / np.maximum(l, 1e-9))
    if K.any(): x = np.arange(n); i = np.clip(np.searchsorted(F, x, side="right") - 1, 0, len(F) - 2); f0 = np.array(F); u = ((x - f0[i]) / (f0[i + 1] - f0[i]))[:, None, None]; K = K[i] * (1 - u) + K[i + 1] * u
    if not K.any(): return
    r = 4; E = np.pad(K, ((r, r), (0, 0), (0, 0)), "edge"); l = np.linalg.norm(E, axis=2); j = np.argmax(np.stack([l[x:n + x] for x in range(2 * r + 1)]), 0); K = np.take_along_axis(np.stack([E[x:n + x] for x in range(2 * r + 1)]), j[None, :, :, None], 0)[0]          # giu muc day lon nhat trong +-1 khung roi lam muot +-3 khung
    r = 12; g = np.exp(-.5 * (np.arange(-r, r + 1) / 4.5) ** 2); g /= g.sum(); E = np.pad(K, ((r, r), (0, 0), (0, 0)), "edge"); K = sum(E[x:n + x] * g[x] for x in range(2 * r + 1))
    for i, G in enumerate(ra):
        for c, xs in enumerate(M["day"]):
            k = K[i, 2 * c:2 * c + 2]
            if np.abs(k).max() < 1e-5: continue
            y = _day(G, xs); q = [y[0], y[1] + k[0], y[2] + k[1]]; dau = y[0]
            if dat:
                for j in (1, 2): l = np.linalg.norm(y[j] - y[j - 1]); q[j] = _tren_san(q[j - 1] + don(q[j] - q[j - 1]) * l, q[j - 1], l, SAN["skirt"])
            for j, b in enumerate(xs): u, w = don(y[j + 1] - y[j]), don(q[j + 1] - q[j]); t = cheo(u, w); g_ = math.degrees(math.atan2(np.linalg.norm(t), u @ w)); R = (xoay(t, g_) if g_ > .005 else np.eye(3)) @ G[b][0]; G[b] = (R, dau); dau = dau + R @ (CUOI[b] - GOC[b])
    vat_ngoai_dui(ra, luot - 1, dat)


def _tren_san(p, a, l, z):
    """Dua p len khoi san, giu do dai l tinh tu a."""
    if p[2] >= z: return p
    e = p - a; dz = max(-l, min(l, z - a[2])); r = math.sqrt(max(0., l * l - dz * dz)); n = np.linalg.norm(e[:2]); h = e[:2] / n if n > 1e-5 else np.array([0., 1.]); return a + np.array([h[0] * r, h[1] * r, dz])


NGUC = (.215, .21)          # nua be ngang va do nho ra truoc cua giap nguc: khan nam ngoai mat cong nay
KHE_KHAN = .008          # khan lech ngang thi cach mat giap them chung nay (m)
cong_nguc = lambda u: NGUC[1] * math.sqrt(max(.05, 1 - (u / NGUC[0]) ** 2))


SAN = dict(skirt=.03, rope=.02, scarf=.02)          # vai cach san it nhat (m)


def vo_kiem(ra, the="chien", dat=True, doc=None, mui=None, dau=None):
    """Vo kiem treo o day lung: khi nguoi lan, nga, ngoi thi mui vo nam tren san, tua ngoai dui va ru theo trong luc; lech toi da 55 do so voi cho treo, tru khi san day len. dat = False: chi nang mui vo khoi san, con lai giu nguyen. mui = mui vo o tu the goc, khi nhan vat deo vo khac Hoang Hiep; dau = huong vo o khung 0 khi noi tiep don truoc."""
    u0 = (CUOI["scabbard"] if mui is None else mui) - GOC["scabbard"]; L_ = np.linalg.norm(u0); u0 = u0 / L_; O = np.array([G["scabbard"][1] for G in ra]); W = np.array([G["scabbard"][0] @ u0 for G in ra]); U = W.copy(); DOT = [(a, b, t) for a, b in (("thigh_l", "calf_l"), ("calf_l", "foot_l")) for t in (.45, .7, 1.)]
    gan = lambda G, u, a, b, t: (lambda x, a, d: x - (a + d * min(1, max(0, (x - a) @ d / (d @ d)))))(G["scabbard"][1] + u * L_ * t, G[a][1], G[b][1] - G[a][1])
    Q = goc_the(the)["G"]; HO = [min(.135, .97 * np.linalg.norm(gan(Q, Q["scabbard"][0] @ u0, *q))) for q in DOT]          # khe ho toi chan: khong lon hon luc dung thu the
    def ep(i, u):
        o = O[i]; G = ra[i]
        for _ in range(4):
            for q, r in zip(DOT, HO) if dat else ():          # khong xuyen dui, cang chan trai
                e = gan(G, u, *q); l = np.linalg.norm(e)
                if 1e-6 < l < r: u = don(u * L_ * q[2] + e / l * (r - l))
            c = u @ W[i]
            if c < math.cos(math.radians(55)): x = don(u - W[i] * c); u = W[i] * math.cos(math.radians(55)) + x * math.sin(math.radians(55))
            z = (.035 if dat else .02) - o[2]
            if u[2] * L_ < z: c = min(.999, max(-.999, z / L_)); k = V(u[0], u[1], 0); u = V(*(don(k) * math.sqrt(1 - c * c))[:2], c)
            if doc: u = don(_tren_doc(o + u * L_, o, L_, doc[0], doc[1] + .02) - o)
        return u
    if not dat and (O[:, 2] + W[:, 2] * L_).min() > .02 and not (doc and ((O + W * L_) @ doc[0]).min() < doc[1] + .02): return
    for i in range(len(ra)): w = muot((.80 + W[i][2]) / .7) if dat else 0; U[i] = ep(i, don(W[i] + V(0, 0, -1) * 1.1 * w))          # dang treo xuoi thi giu nguyen
    k = np.hanning(2 * 3 * NUA + 3)[1:-1]; k /= k.sum(); m = len(k) // 2; U = W + np.stack([np.convolve(np.pad(U[:, j] - W[:, j], m, "edge"), k, "valid") for j in range(3)], 1)
    if mui is not None:          # vo dai: luc lung cham san no quet ngang dan tu truoc ra sau, khong lat ben trong mot khung hinh
        san = .035; TR = np.array([G["pelvis"][0] @ V(1, 0, 0) for G in ra]); t0, t1 = U[0].copy() if dau is None else dau, U[-1].copy(); z = (san - O[:, 2]) / L_
        def ngoai(U):          # luon o ben ngoai dui trai, khong vat ngang qua nguoi, khong duoi san
            U = U + TR * np.maximum(0, .22 - (U * TR).sum(1))[:, None]; U /= np.linalg.norm(U, axis=1)[:, None]; c = np.clip(np.maximum(U[:, 2], z), -.999, .999); h = U[:, :2] / np.maximum(1e-6, np.linalg.norm(U[:, :2], axis=1))[:, None]; return np.concatenate([h * np.sqrt(1 - c * c)[:, None], c[:, None]], 1)
        for _ in range(4): U = ngoai(U)
        D0 = U.copy()
        for _ in range(600):
            V2 = U.copy(); V2[1:-1] = .5 * (U[:-2] + U[2:]); U = ngoai(.9975 * V2 + .0025 * D0); U[0], U[-1] = t0, t1
    for i, G in enumerate(ra):
        u = ep(i, don(U[i])) if mui is None else don(U[i]); t = cheo(W[i], u); g = math.degrees(math.atan2(np.linalg.norm(t), W[i] @ u))
        if g > .01: G["scabbard"] = (xoay(t, g) @ G["scabbard"][0], G["scabbard"][1])


def vai(Gs, bot=14, dat=False, the="chien", doc=None):
    """Gs = tu the moi buoc nho (NUA moi khung) -> cung danh sach voi xuong vai da dung dua theo quan tinh; `bot` khung cuoi tra ve dang goc; dat = True khi nguoi cham san (lan, nga): moi lop vai khong lun duoi san."""
    dt = 1 / (30 * NUA); n = len(Gs); ra = [dict(G) for G in Gs]
    for nhom in [[d] for d in DAY if d[0][:4] != "cape"]:
        loai = nhom[0][0].split("_")[0]; m = nhom[0][1]; ks, cs, gh = CUNG[loai], CAN[loai], LECH[loai]; XS = [_ten(d, m) for d, _ in nhom]; Y = np.array([[_day(G, xs) for xs in XS] for G in Gs]); P = Y[0].copy(); v = np.zeros_like(P); dai = np.linalg.norm(Y[0][:, 1:] - Y[0][:, :-1], axis=-1)
        gan = lambda y, a, b: np.linalg.norm(y - (a + (b - a) * min(1, max(0, (y - a) @ (b - a) / ((b - a) @ (b - a))))))
        if loai == "skirt":          # dui nhac cao hon the chien dau: vat ao phai nam ngoai dui, giu dung khe ho nhu luc dung thu the
            dui = lambda G: [(G["thigh_" + s][1], G["calf_" + s][1] + .10 * don(G["calf_" + s][1] - G["thigh_" + s][1])) for s in "lr"]; r0 = [[min(.21, gan(y, a, b)) for a, b in dui(Gs[0])] for y in Y[0][0]]
            k_, b_ = XS[0][0].split("_")[1], XS[0][0][-1]
            for i in range(n):
                C = dui(Gs[i]); _theo_dui(Gs[i], Y[i][0], k_, b_)
                for j in range(1, m + 1):
                    x = Y[i][0, j]
                    for (A, B), r in zip(C, r0[j]): x = _day_ra(x, A, B, r)
                    e = x - Y[i][0, j - 1]; x = Y[i][0, j - 1] + e * (dai[0, j - 1] / np.linalg.norm(e)); Y[i][0, j:] += x - Y[i][0, j]
            if dat: _muot_day(Gs, Y, dai)
        for i in range(n):
            G, q = Gs[i], Y[i]
            if i:
                cu = P.copy(); P[:, 0] = q[:, 0]
                for j in range(1, m + 1):
                    goc = P[:, j - 1] + (q[:, j] - q[:, j - 1]); v[:, j] += (ks[j - 1] * (goc - P[:, j]) - cs[j - 1] * v[:, j]) * dt; P[:, j] += v[:, j] * dt
                    for c in range(len(nhom)):
                        x = P[c, j]
                        if loai == "skirt": o = q[c, j] - G["pelvis"][1]; o = don(o * (1, 1, 0)); x = x + o * max(0, -.004 - (x - q[c, j]) @ o)          # khong lun vao dui, chi tre ra ngoai hoac dung dua ngang
                        elif loai == "scarf":          # giap nguc cong: khan dat ngang van phai nam tren mat giap
                            R5, p5 = G["spine_05"]; a, b = R5.T @ (x - p5), R5.T @ (q[c, j] - p5); x = x + R5 @ V(0, -1, 0) * max(0, a[1] - b[1] + KHE_KHAN * min(1, abs(a[0] - b[0]) / .05) - .004 + max(0, cong_nguc(a[0]) - cong_nguc(b[0])))
                        else: o = G["pelvis"][0] @ V(0, -1, 0); x = x + o * max(0, -.004 - (x - q[c, j]) @ o)
                        P[c, j] = _gioi_han(x, P[c, j - 1], q[c, j] - q[c, j - 1], dai[c, j - 1], gh[j - 1])
                        if dat: P[c, j] = _tren_san(P[c, j], P[c, j - 1], dai[c, j - 1], SAN[loai])
                v = (P - cu) / dt
            k = 1 - muot((i - (n - 1 - bot * NUA)) / (bot * NUA)) if bot else 1.
            PP = q + (P - q) * k
            if dat:
                for c in range(len(nhom)):
                    for j in range(1, m + 1): PP[c, j] = _tren_san(PP[c, j], PP[c, j - 1], dai[c, j - 1], SAN[loai])
            for c, xs in enumerate(XS):
                dau = q[c, 0]
                for j, b in enumerate(xs):
                    x, y = don(CUOI[b] - GOC[b]), don(PP[c, j + 1] - PP[c, j]); x = G[b][0] @ x; t = cheo(x, y); g = math.degrees(math.atan2(np.linalg.norm(t), x @ y)); R = (xoay(t, g) if g > .01 else np.eye(3)) @ G[b][0]; ra[i][b] = (R, dau); dau = dau + R @ (CUOI[b] - GOC[b])
    vat_ngoai_dui(ra, 2, dat)
    if dat:          # nguoi lan, ngoi day: vat ao doi ben rat nhanh, lam muot lan cuoi roi giu tren san
        XS = [_ten(d, m) for d, m in DAY if d[:5] == "skirt"]; Y = np.array([[_day(G, xs) for xs in XS] for G in ra]); d_ = np.linalg.norm(Y[0][:, 1:] - Y[0][:, :-1], axis=-1); _muot_day(ra, Y, d_, 9, 3.); _ham_xoay(ra, Y, d_, 22.)
        for G, q in zip(ra, Y):
            for xs, y in zip(XS, q):
                dau = y[0]
                for j, b in enumerate(xs): l = np.linalg.norm(CUOI[b] - GOC[b]); w = _tren_san(y[j + 1] - y[j] + dau, dau, l, SAN["skirt"]) - dau; u = G[b][0] @ don(CUOI[b] - GOC[b]); w = don(w); t = cheo(u, w); g = math.degrees(math.atan2(np.linalg.norm(t), u @ w)); R = (xoay(t, g) if g > .005 else np.eye(3)) @ G[b][0]; G[b] = (R, dau); dau = dau + R @ (CUOI[b] - GOC[b])
        vo_kiem(ra, the)
    if not dat: vo_kiem(ra, the, False, doc)
    ao_choang(Gs, ra, bot, dat, the, doc); return ra


GIUA = KIEM["chan_kiem"] + KIEM["huong"] * .50; CANH = cheo(KIEM["mat"], KIEM["huong"])          # diem chem giua luoi, huong canh luoi that (phia dot ngon tay)
tren_kiem = lambda G, x: G["hand_r"][1] + G["hand_r"][0] @ (x - GOC["hand_r"])


def canh_theo(D, G3, f):
    """Goc xoay them quanh luoi (do) de canh luoi huong dung chieu dang chem; G3 = tu the ngay truoc, dung luc, ngay sau."""
    if "canh" not in D: return 0.
    w = float(cong(D["canh"], f)[0]); R = G3[1]["hand_r"][0]; l = R @ KIEM["huong"]; u = tren_kiem(G3[2], GIUA) - tren_kiem(G3[0], GIUA); u = u - l * (u @ l)
    if w < 1e-3 or np.linalg.norm(u) < .01: return 0.
    a = R @ CANH; return w * math.degrees(math.atan2(cheo(a, u) @ l, a @ u))


def pha_gio(D, f):
    """Pha cua gio (0..1) o khung f; don noi tiep don khac bat dau dung pha cua don truoc."""
    a = D.get("gio0", 0.); n = D["n"]
    if D.get("khong_ve"): u = min(1., max(0., (f / n - .5) / .3)); f = min(f, .5 * n) + .3 * n * (1 - (1 - u) ** 3) / 3          # nam yen: gio tat dan o giua doan
    return a + (1 - a) * f / n


def dich_goc(D):
    a = D.get("dich"); return np.array(a, float) if a is not None else np.array([0., -float(D.get("tien", 0))])


len_cao = lambda D: len(D.get("dich") or ()) > 2          # dong tac doi do cao cua goc: bac thang, leo thang
def v3(d): return V(d[0], d[1], d[2] if len(d) > 2 else 0.)


def duong_goc(D, Gs):
    """Duong di cua goc (x, y) tung khung: theo hong, khong bao gio lui; hoac dat tay bang D["goc"]."""
    n = D["n"]; d = dich_goc(D); t = np.linalg.norm(d)
    if "goc" in D: return np.array([cong(D["goc"], f)[:len(d)] for f in range(n + 1)])
    if len_cao(D) and not D.get("lap"): raise ValueError("%s: dich co do cao thi phai khai `goc`" % D["ten"])
    if D.get("lap") or t < 1e-6: return np.arange(n + 1)[:, None] / n * d
    p0 = Gs[0]["pelvis"][1][:2]; m = np.clip(np.maximum.accumulate([(Gs[i * NUA]["pelvis"][1][:2] - p0) @ d / t for i in range(n + 1)]), 0, t); return m[:, None] / max(m[-1], 1e-6) * d


def do_cao(D, f):
    """Ca nguoi dang cach mat dat bao nhieu (m) o khung f."""
    return float(cong(D["cao"], f)[0]) if "cao" in D else 0.


def cao_nhay(f0, f1, v=5., g=9.8, b=2):
    """Khoa `cao`: roi dat o khung f0 voi van toc v (m/s), toi khung f1 (co the am = roi thap hon cho nhay)."""
    return [(0, 0.), (f0, 0.)] + [(f, round(v * (f - f0) / 30 - g / 2 * ((f - f0) / 30) ** 2, 4)) for f in [f0 + b * i for i in range(1, int((f1 - f0) / b - 1e-6) + 1)] + [f1]]


_X = np.diag([-1., 1, 1]); _doi_ben = lambda b: b[:-2] + ("_r" if b[-2:] == "_l" else "_l") if b[-2:] in ("_l", "_r") else b
def soi_guong(G):
    """Tu the doi xung qua mat phang doc x = 0. Xuong vai va vu khi giu cach gan vao xuong cha (ao choang, vo kiem khong doi ben)."""
    r = {}
    for b in THU_TU:
        c = CHA[b]; a = _doi_ben(b)
        if b in CUOI or b in PHU or b in ("sword_r", "shield_l", "scabbard") or b not in MANNY_TEN: r[b] = (r[c][0] @ G[c][0].T @ G[b][0], r[c][1] + r[c][0] @ G[c][0].T @ (G[b][1] - G[c][1])) if c in r else G[b]
        else: r[b] = (_X @ G[a][0] @ _X, _X @ G[a][1])
    for i, x in IK.items(): r[i] = (G[i][0] @ G[x][0].T @ r[x][0], r[x][1]) if i not in PHU else r[i]
    return r


def tho(D):
    """Tu the moi buoc nho, chua tinh vai."""
    if "guong" in D: return [soi_guong(G) for G in rieng(DON[D["guong"]])]
    Q = goc_the(D.get("the", "chien")); n = D["n"]; F = [i / NUA for i in range(n * NUA + 1)]; W0 = {b: goc3(*a) for b, a in L.bay(0, 2.0).items()}; Gs = []; xo = np.zeros(len(F))
    if "luoi" in D: D = {**D, "_ban_tay": khoa_ban_tay(Q, D)}
    if "canh" in D:
        A = [the_o(Q, D, f)[1] for f in F]; xo = np.array([canh_theo(D, (A[max(0, i - 1)], A[i], A[min(len(F) - 1, i + 1)]), f) for i, f in enumerate(F)]); xo = np.convolve(np.pad(xo, 3, "edge"), np.array([1, 3, 6, 7, 6, 3, 1]) / 27, "valid")
    for f, x in zip(F, xo):
        T, G = the_o(Q, D, f, float(x)); W = {b: goc3(*a) for b, a in L.bay(pha_gio(D, f) % 1, 2.0).items()}; Gs.append(giai({**T, "xoay": {**T["xoay"], **{b: T["xoay"].get(b, np.eye(3)) @ W0[b].T @ W[b] for b in W}}}))
    return Gs


def _doi2(G, d): d = V(d[0], d[1], d[2] if len(d) > 2 else 0); return {b: (R, p if b in PHU else p + d) for b, (R, p) in G.items()}


def hoa(A, B, w):
    """Tu the giua A va B (w = 0..1), noi suy goc khop so voi xuong cha nen tay chan khong bi co ngan."""
    r = {}
    for b in THU_TU:
        c = CHA[b]; (Ra, pa), (Rb, pb) = A[b], B[b]
        (Rc, pc), (Sa, qa), (Sb, qb) = (r[c], A[c], B[c]) if c in r else [(np.eye(3), V(0, 0, 0))] * 3; X = Sa.T @ Ra; Y = X.T @ (Sb.T @ Rb); t = V(Y[2, 1] - Y[1, 2], Y[0, 2] - Y[2, 0], Y[1, 0] - Y[0, 1]); g = math.degrees(math.atan2(np.linalg.norm(t), np.trace(Y) - 1))
        r[b] = (Rc @ X @ (xoay(don(t), g * w) if g > 1e-4 else np.eye(3)), pa + (pb - pa) * w if b in PHU else pc + Rc @ ((Sa.T @ (pa - qa)) * (1 - w) + (Sb.T @ (pb - qb)) * w))
    return r


_NHO = {}
def rieng(D):
    """Nhu tho(D), nho ket qua."""
    if _NHO.get(D["ten"], (None,))[0] is not D: _NHO[D["ten"]] = (D, tho(D))
    return _NHO[D["ten"]][1]


def _chuoi(D):
    """(cac buoc nho cua don truoc cho toi luc noi, buoc nho cua don nay), deu theo goc toa do cua don nay."""
    Gs = rieng(D); tr = []
    if D.get("bat_dau"):
        E = DON[D["bat_dau"][0]]; f = D["bat_dau"][1]; a, b = _chuoi(E); g = v3(duong_goc(E, b)[f]); z = do_cao(E, f) + g[2]; tr = [_doi2(G, (-g[0], -g[1], h - z)) for G, h in [(G, 0.) for G in a] + [(G, do_cao(E, i / NUA)) for i, G in enumerate(b[:f * NUA])]]
        if E.get("lap") and f == 0: m = min(90, E["n"]) * NUA; d = dich_goc(E); tr = [_doi2(G, -v3(d)) for G in b[-1 - m:-1]]          # noi tu mot vong lap: chay truoc doan cuoi cua vong cho vai da nam yen dung cho
    return tr, Gs


TREN = 60.          # roi lien tuc: dat ca doan o tren cao cho vai khong cham san


def _mem(b): return b[:5] in ("skirt", "scarf") or b[:4] == "cape"
def noi_vai(ra, dich, dau, khung, day=False):
    """Dua xuong vai cua `ra` ve dung tu the `dich` o khung dau (dau=True) hoac khung cuoi, phan lech tan dan trong `khung` khung: ghep hai dong tac lien nhau khong giat vai."""
    n = len(ra) - 1; i0 = 0 if dau else n; G0 = ra[i0]; X = [b for b in THU_TU if (_mem(b) or day and b[:4] == "rope") and b in G0 and b in dich]; m = khung * NUA; V_ = {}
    for b in X:
        c = CHA[b]; u = (dich[c][0].T @ dich[b][0]) @ (G0[c][0].T @ G0[b][0]).T; g = math.degrees(math.acos(max(-1, min(1, (np.trace(u) - 1) / 2))))
        if g > .005: V_[b] = (don(V(u[2, 1] - u[1, 2], u[0, 2] - u[2, 0], u[1, 0] - u[0, 1])), g)
    if not V_: return
    for q in range(min(m, n) + 1):
        i = q if dau else n - q; w = 1 - muot(q / m); G = ra[i]
        if w <= 0: continue
        goc = {b: G[CHA[b]][0].T @ G[b][0] for b in X}
        for b in X:
            c = CHA[b]; R = goc[b]
            if b in V_: R = xoay(V_[b][0], V_[b][1] * w) @ R
            G[b] = (G[c][0] @ R, G[c][1] + G[c][0] @ (GOC[b] - GOC[c]))


_KQ = {}
def tinh(D):
    """Nhu _tinh nhung nho ket qua va noi vai khit voi dong tac truoc / sau."""
    c = _KQ.get(D["ten"])
    if c is not None and c[0] is D: return c[1]
    r = _tinh(D); Gs = r[1]
    if not D.get("lap"):
        bd, kt = D.get("bat_dau"), D.get("ket_thuc"); Q0 = goc_the(D.get("the", "chien"))["G"]; T = tinh(DON[bd[0]])[1][bd[1] * NUA] if bd else Q0; lech = max(np.abs(T[b][0] - Gs[0][b][0]).max() for b in ("calf_l", "calf_r", "spine_05"))
        if lech < .02: noi_vai(Gs, T, True, 4)          # don bat dau giua luc dang chay khong noi vao the chien dau
        if not D.get("khong_ve"): noi_vai(Gs, tinh(DON[kt[0]])[1][kt[1] * NUA] if kt else Q0, False, 14 if "cao" in D else 4)
        r = ([Gs[i * NUA] for i in range(D["n"] + 1)], Gs, r[2])
    _KQ[D["ten"]] = (D, r); return r


def _tinh(D):
    """-> (danh sach G moi khung 0..n, danh sach G moi buoc nho, dich chuyen goc (x, y) moi khung)."""
    n = D["n"]; tr, Gs = _chuoi(D); m = duong_goc(D, Gs); dat = bool(D.get("dat")) * (2 if D.get("khong_ve") else 1); d = dich_goc(D)
    the = D.get("the", "chien"); nhac = lambda G, z: _doi2(G, (0, 0, z))
    if D.get("lap"):
        r = D.get("roi", 0.) / (n * NUA); z0 = TREN if r or len_cao(D) else 0.; c = v3(d); L = 7 if len_cao(D) else 4          # so vong chay thu cho vai on dinh; lay vong ap chot
        V3 = [_doi2(G, c * k + (0, 0, z0 - r * (k * n * NUA + i))) for k in range(L) for i, G in enumerate(Gs[:-1])]; Gs = [_doi2(G, -(L - 2) * c + (0, 0, r * ((L - 2) * n * NUA + i) - z0)) for i, G in enumerate(vai(V3, 0, dat, the, mat_doc(D))[(L - 2) * n * NUA:(L - 1) * n * NUA + 1])]
        if r or len_cao(D): noi_vai(Gs, {b: (R, p + c) for b, (R, p) in Gs[0].items()}, False, min(12, n // 2), len_cao(D))
    else:
        z0 = do_cao(D, 0.); Z = [do_cao(D, i / NUA) for i in range(len(Gs))]; roi = D.get("bat_dau") and DON[D["bat_dau"][0]].get("roi"); v = 0.
        if len_cao(D): z0 += TREN; Z = [z + TREN for z in Z]          # leo tren cao: khong co san cho vai cham
        if roi: E = DON[D["bat_dau"][0]]; v = roi / (E["n"] * NUA); tr = [nhac(G, v * (len(tr) - i)) for i, G in enumerate(tr)]          # dang roi thi cham dat: doan truoc o tren cao dan xuong
        tho_ = Gs; Gs = [nhac(G, -z) for G, z in zip(vai([nhac(G, z0) for G in tr] + [nhac(G, z) for G, z in zip(Gs, Z)], D.get("bot", 14), dat, the)[len(tr):], Z)]
        if D.get("vo_dai"):          # bo TN_: tinh lai vo kiem theo vo dai cua samurai
            for G, H in zip(Gs, tho_): G["scabbard"] = H["scabbard"]
            b = D.get("bat_dau"); b = don_da_tinh(b[0])["G"][b[1]]["scabbard"][0] @ don(VO_DAI[1] - GOC["scabbard"]) if b and DON[b[0]].get("vo_dai") else None; vo_kiem(Gs, the, True, None, VO_DAI[1], b)
    if D.get("vo_nang"):          # nhac dau sau cua vo kiem len mot goc co dinh (do) suot dong tac: vo dai xuong cau thang khong cam vao bac phia sau
        k = VO_DAI[1] - GOC["scabbard"]
        for G in Gs: R, o = G["scabbard"]; u = don(R @ k); G["scabbard"] = (xoay(don(cheo(u, V(0, 0, 1))), D["vo_nang"]) @ R, o)
    return [Gs[i * NUA] for i in range(n + 1)], Gs, m


# ================================================================== so do de soat
def kiem(D, Gs=None):
    """In tung khung: toc do mui kiem, lech canh luoi, goc luoi - cang tay, gap khuyu, van co tay, chan truot, goi duoi."""
    Gs = Gs or tinh(D)[1]; Q = goc_the(D.get("the", "chien"))
    if "guong" in D: return khop_cuoi(D, Gs, Q)
    if la_khong(D.get("the")): kiem_khong(D, Gs, Q); canh_bao(D, Gs, Q); return khop_cuoi(D, Gs, Q)
    W, giua, canh = tren_kiem, GIUA, CANH; N = lambda a, b: math.degrees(math.acos(max(-1, min(1, don(a) @ don(b)))))
    print("khung | mui kiem m/s | lech canh | luoi-cang tay | khuyu | van cang tay | gap co tay | long ban tay (x y z) | nguc xoay | lat co tay do/khung | chan truot mm l r | goi l r | mui kiem (x y z)")
    ra = []; H = lambda G: G["lowerarm_r"][0].T @ G["hand_r"][0]
    for f in range(D["n"] + 1):
        i = f * NUA; G = Gs[i]; a, b = Gs[max(0, i - 1)], Gs[min(len(Gs) - 1, i + 1)]; dt = (min(len(Gs) - 1, i + 1) - max(0, i - 1)) / (30 * NUA); v = np.linalg.norm(W(b, KIEM["mui"]) - W(a, KIEM["mui"])) / dt; u = (W(b, giua) - W(a, giua)) / dt; R = G["hand_r"][0]; l = R @ KIEM["huong"]; u = u - l * (u @ l)
        lech = N(u, R @ canh) if v > 4 else None; ct = G["hand_r"][1] - G["lowerarm_r"][1]; x, w = xoan_tay(G); r5 = G["spine_05"][0]; tr = []
        for s in "lr": tr.append(np.linalg.norm(G["foot_" + s][1] - the_o(Q, D, f)[0]["co_chan"][s]) * 1000)
        goi = [180 - N(G["calf_" + s][1] - G["thigh_" + s][1], G["foot_" + s][1] - G["calf_" + s][1]) for s in "lr"]; m = W(G, KIEM["mui"])
        print("%3d | %5.1f | %s | %3.0f | %3.0f | %4.0f | %3.0f | %4.1f %4.1f %4.1f | %4.0f | %3.0f | %3.0f %3.0f | %3.0f %3.0f | %5.2f %5.2f %5.2f" % (f, v, "%4.0f" % lech if lech is not None else "   -", N(ct, l), 180 - N(G["lowerarm_r"][1] - G["upperarm_r"][1], ct), (x - Q["xoan0"] + 180) % 360 - 180, w, *(R @ TAY["r"]["q"]), math.degrees(math.atan2(r5[1, 0], r5[0, 0])), math.degrees(math.acos(max(-1, min(1, (np.trace(H(a).T @ H(b)) - 1) / 2)))) / (dt * 30), *tr, *goi, *m)); ra.append((v, lech))
    khop_cuoi(D, Gs, Q); return ra


def kiem_khong(D, Gs, Q):
    """Bang so do cua dong tac tay khong, moi khung mot dong."""
    N = lambda a, b: math.degrees(math.acos(max(-1, min(1, don(a) @ don(b))))); print("khung | canh tay cach phuong xuoi l r | khuyu gap l r | ban tay up, gap, nghieng l | r | goi gap l r | chan truot mm l r | ban chan thap nhat z mm l r | hong z | dau z | nguc ngua/cui, xoay | tay nhanh m/s l r | tay cach than mm l r")
    for f in range(D["n"] + 1):
        i = f * NUA; G = Gs[i]; a, b = Gs[max(0, i - 1)], Gs[min(len(Gs) - 1, i + 1)]; dt = (min(len(Gs) - 1, i + 1) - max(0, i - 1)) / (30 * NUA); r5 = G["spine_05"][0]; T = the_o(Q, D, f)[0]; o = []
        for s in "lr":
            u, w = G["lowerarm_" + s][1] - G["upperarm_" + s][1], G["hand_" + s][1] - G["lowerarm_" + s][1]; ck, c, fo = G["thigh_" + s][1], G["calf_" + s][1], G["foot_" + s][1]; z = min((G["ball_" + s][1] + G["ball_" + s][0] @ V(0, -.075, -.002))[2], (G["ball_" + s][1] + G["ball_" + s][0] @ V(0, 0, -.008))[2], (fo + G["foot_" + s][0] @ V(0, .055, -.082))[2])
            o.append((N(r5.T @ u, (0, 0, -1)), N(u, w), goc_ban(s, G), N(c - ck, fo - c), np.linalg.norm(fo - T["co_chan"][s]) * 1000, z * 1000, np.linalg.norm(b["hand_" + s][1] - a["hand_" + s][1]) / dt))
        fw = r5 @ V(0, -1, 0); print("%3d | %3.0f %3.0f | %3.0f %3.0f | %3.0f %3.0f %3.0f | %3.0f %3.0f %3.0f | %3.0f %3.0f | %3.0f %3.0f | %4.0f %4.0f | %.3f | %.3f | %3.0f %4.0f | %4.1f %4.1f | %4.0f %4.0f" % (f, o[0][0], o[1][0], o[0][1], o[1][1], *o[0][2], *o[1][2], o[0][3], o[1][3], o[0][4], o[1][4], o[0][5], o[1][5], G["pelvis"][1][2], G["head"][1][2], -math.degrees(math.asin(max(-1, min(1, fw[2])))), math.degrees(math.atan2(fw[0], -fw[1])), o[0][6], o[1][6], *(cham_than(s, G)[0] * 1000 for s in "lr")))


def cham_than(s, G):
    """Ban tay, cang tay cua ben s cach mat giap bao nhieu (m, am = lun vao) -> (khoang cach nho nhat, ten phan bi cham). Giap nguc, hong, dui cua Hoang Hiep day hon nguoi thuong: qua duoc day thi nhan vat khac cung qua."""
    A, B, C = G["lowerarm_" + s][1], G["hand_" + s][1], G["middle_01_" + s][1]; D_ = C + (C - B) * .8; P = [(A + (B - A) * t, .045) for t in (.35, .65, 1.)] + [(C, .035), (D_, .025)]; m = (9., "-")
    for p, r in P:
        for a, b, ra, rb, ten in (("spine_01", "spine_05", .165, .150, "bung nguc"), ("pelvis", "spine_01", .175, .155, "hong")):
            R, o = G[a]; L = G[b][1] - o; l = np.linalg.norm(L); q = p - o; h = q @ L / l
            if -.06 < h < l + .03: x = R.T @ (q - L * h / l); k = math.hypot(x[0] / ra, x[1] / rb); m = min(m, ((k - 1) * min(ra, rb) - r, ten))
        for t in "lr":
            a, b = G["thigh_" + t][1], G["calf_" + t][1]; d = b - a; u = (p - a) @ d / (d @ d)
            if .05 < u < 1: m = min(m, (np.linalg.norm(p - a - d * u) - .085 - r, "dui " + t))
        R, o = G["head"]; m = min(m, (np.linalg.norm(p - o - R @ V(0, -.02, .09)) - .125 - r, "dau"))
    return m


def canh_bao(D, Gs, Q):
    """In cac cho vuot tam khop nguoi that, tay lun vao than, chan truot, giat; khong in gi = sach."""
    N = lambda a, b: math.degrees(math.acos(max(-1, min(1, don(a) @ don(b))))); W = {}; C = ("clavicle", "upperarm", "lowerarm", "hand", "thigh", "calf", "foot"); T = ["pelvis", "spine_03", "spine_05", "head"] + [c + "_" + s for c in C for s in "lr"]; n = len(Gs)
    def ghi(k, f, v): W.setdefault(k, []).append((f, v))
    for i in range(0, n, 2):
        G = Gs[i]; f = i / NUA; R5 = G["spine_05"][0]
        for s in "lr":
            u, w = G["lowerarm_" + s][1] - G["upperarm_" + s][1], G["hand_" + s][1] - G["lowerarm_" + s][1]; up, gap, ng = goc_ban(s, G); kh = N(u, w); d = R5.T @ don(u)
            if kh > 148: ghi("khuyu %s gap qua 148" % s, f, kh)
            if kh > 12 and not -92 < up < 88: ghi("ban tay %s xoay up/ngua qua tam (-92..88)" % s, f, up)
            if not -68 < gap < 78: ghi("co tay %s gap qua tam (-68..78)" % s, f, gap)
            if not -36 < ng < 26: ghi("co tay %s nghieng qua tam (-36..26)" % s, f, ng)
            if d[1] > .72: ghi("canh tay %s dua ra sau qua 46 do" % s, f, math.degrees(math.asin(d[1])))
            if d[0] * (1 if s == "l" else -1) < -.62: ghi("canh tay %s vat cheo qua nguc" % s, f, math.degrees(math.asin(-d[0] * (1 if s == "l" else -1))))
            m, ten = cham_than(s, G)
            if m < -.012: ghi("tay %s lun vao %s (mm)" % (s, ten), f, m * 1000)
            g = N(G["calf_" + s][1] - G["thigh_" + s][1], G["foot_" + s][1] - G["calf_" + s][1])
            if g > 152: ghi("goi %s gap qua 152" % s, f, g)
            t, R, _, _, cham = ban_chan(Q, D, s, f); hg = float(cong(D["theo_hong"], f)["lr".index(s)]) if "theo_hong" in D else 0
            if cham > .99 and hg < .01 and (e := np.linalg.norm(G["foot_" + s][1] - the_o(Q, D, f)[0]["co_chan"][s]) * 1000) > 4: ghi("chan %s khong voi toi cho dat (mm)" % s, f, e)
            z = min((G["ball_" + s][1] + G["ball_" + s][0] @ V(0, -.075, -.002))[2], (G["ball_" + s][1] + G["ball_" + s][0] @ V(0, 0, -.008))[2], (G["foot_" + s][1] + G["foot_" + s][0] @ V(0, .055, -.082))[2])
            if z < -.008 and not ("cao" in D or D.get("roi") or len_cao(D)): ghi("ban chan %s duoi san (mm)" % s, f, z * 1000)
    for b in T:          # giat: toc do goc doi bao nhieu do / khung trong mot khung
        g = [Gs[min(n - 1, i)][b][0] for i in range(0, n, NUA)]; w = [cheo_q(x, y) for x, y in zip(g, g[1:])]
        for k in range(1, len(w)):
            a = np.linalg.norm(w[k] - w[k - 1])
            if a > (22 if b[:4] in ("hand", "foot", "lowe", "calf") else 15): ghi("giat o %s (do/khung^2)" % b, k, a)
    for k, v in W.items(): x = max(v, key=lambda q: abs(q[1])); print("CANH BAO %-48s khung %s..%s, nang nhat %.0f o khung %g" % (k, v[0][0], v[-1][0], x[1], x[0]))
    print("CANH BAO: khong co" if not W else "CANH BAO: %d loai" % len(W))


def cheo_q(A, B):
    """Goc xoay (do, theo 3 truc) tu A toi B."""
    M = B @ A.T; t = V(M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]); n = np.linalg.norm(t); return V(0, 0, 0) if n < 1e-9 else t / n * math.degrees(math.atan2(n, np.trace(M) - 1))


def goc_ban(s, G):
    """(up, gap, nghieng) do that cua ban tay so voi cang tay."""
    u, f = (don(G[b][1] - G[a][1]) for a, b in (("upperarm_" + s, "lowerarm_" + s), ("lowerarm_" + s, "hand_" + s))); k = 1 if s == "l" else -1; R = G["hand_" + s][0]; h, q, t = (R @ TAY[s][x] for x in "hqt"); n = cheo(u, f) * k; n = don(n - f * (n @ f)) if np.linalg.norm(n) > .05 else None; p = don(cheo(f, t)) * k
    up = math.degrees(math.atan2(cheo(n, p) @ f, n @ p)) * k if n is not None else float("nan"); return up, math.degrees(math.asin(max(-1, min(1, h @ p)))), math.degrees(math.asin(max(-1, min(1, h @ don(cheo(f, p)) * -k))))


def khop_cuoi(D, Gs, Q):
    """In do lech giua tu the cuoi va tu the can ve (the goc, hoac khung cua dong tac noi tiep)."""
    A, B = (Gs[0] if D.get("lap") else Q["G"]), Gs[-1]; d = v3(dich_goc(D))
    if D.get("ket_thuc"): E = DON[D["ket_thuc"][0]]; q = _chuoi(E)[1]; k = D["ket_thuc"][1]; A = _doi2(q[k * NUA], -duong_goc(E, q)[k])
    e = {b: (np.linalg.norm(B[b][1] - A[b][1] - d) * 1000, math.degrees(math.acos(max(-1, min(1, (np.trace(A[b][0].T @ B[b][0]) - 1) / 2))))) for b in A if b not in PHU}; x = max(e, key=lambda b: e[b][0] + e[b][1] * 3)
    print("KHOP CUOI voi tu the can ve (phai gan 0): lech nhat o %s, %.1f mm, %.1f do" % (x, *e[x]))


# ================================================================== dua vao file .blend
PHU = {"ik_foot_root", "ik_hand_root", "interaction", "center_of_mass"}          # xuong phu cua Manny, luon dung yen theo goc
def doi(G, g):
    """Dich ca tu the nguoc voi quang duong goc g = (x, y[, z]) da di, de tu the tinh tu goc."""
    d = v3(g); return {b: (R, p if b in PHU else p - d) for b, (R, p) in G.items()}


_XONG = {}
def don_da_tinh(ten):
    """Don da tinh, dung cho lap_rap: n, G tung khung (toa do san), goc = (x, y) goc da di tung khung."""
    if ten not in _XONG: D = DON[ten]; G, _, m = tinh(D); _XONG[ten] = dict(n=D["n"], G=G, goc=m, pha=D["pha"], lap=bool(D.get("lap")))
    return _XONG[ten]


# ================================================================== cac don
# moi don mot cap file trong don/: <ten>_tk.py la ban thiet ke de sua, <ten>.py la khoa day do thiet_ke_don.py sinh ra
import glob as _g, os as _o, re as _re, runpy as _r


class _Don(dict):
    """Nap tung don khi can: mot file dang sua do khong lam hong cac don khac."""
    def __init__(s): s.f = {_re.search(r"ten=['\"](\w+)", open(f, encoding="utf8").read()).group(1): f for f in sorted(_g.glob(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "don", "*.py"))) if not f.endswith("_tk.py")}
    def __missing__(s, t): s[t] = _r.run_path(s.f[t])["DON"]; return s[t]
    def __iter__(s): return iter(s.f)


DON = _Don()
