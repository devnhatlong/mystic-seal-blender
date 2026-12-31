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
  tien      : quang duong nhan vat tien len sau ca don (met) = dich chuyen goc (root motion)."""
from mathutils import Quaternion
from khung import *
import lap_rap as L

NUA = 4          # so buoc nho moi khung khi tinh vai


# ================================================================== duong cong qua cac khoa: khong vot lo, dung lai o cuc tri
def cong(K, f):
    """K = [(khung, vecto)], noi suy bac ba khong vot lo (kieu Auto Clamped cua Blender)."""
    t = np.array([k for k, _ in K], float); y = np.array([np.atleast_1d(np.asarray(v, float)) for _, v in K])
    if len(t) == 1 or f <= t[0]: return y[0]
    if f >= t[-1]: return y[-1]
    h = np.diff(t); d = np.diff(y, axis=0) / h[:, None]; m = np.zeros_like(y)
    for i in range(1, len(t) - 1):
        a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]; o = d[i - 1] * d[i] > 0
        m[i][o] = (a + b) / (a / d[i - 1][o] + b / d[i][o])
    i = int(np.searchsorted(t, f, side="right") - 1); u = (f - t[i]) / h[i]
    return (2 * u ** 3 - 3 * u ** 2 + 1) * y[i] + (u ** 3 - 2 * u ** 2 + u) * h[i] * m[i] + (3 * u ** 2 - 2 * u ** 3) * y[i + 1] + (u ** 3 - u ** 2) * h[i] * m[i + 1]


muot = lambda u: (lambda u: u * u * (3 - 2 * u))(min(1., max(0., u)))
THAN = ("pelvis", "spine_01", "spine_03", "spine_05", "neck_01", "head", "clavicle_l", "clavicle_r")
_c = L.day_du("chien")


def goc_the():
    """The chien dau o khung 0 va cac so do cua no theo truc nguc."""
    T = L.chien(_c, 0.); G = giai(T); R = G["spine_05"][0]; Q = dict(T=T, G=G, R=R)
    for s in "lr": Q["tay_" + s] = R.T @ (G["hand_" + s][1] - G["upperarm_" + s][1]); Q["khuyu_" + s] = R.T @ don(T["khuyu"][s])
    Q["luoi"] = R.T @ don(T["luoi"]); Q["khien"], Q["khien_u"] = R.T @ don(T["khien"]), R.T @ don(T["khien_u"]); Q["xoan0"] = xoan_tay(G)[0]; return Q


def xoan_tay(G):
    """(goc van cang tay phai, goc gap co tay) do, so voi the goc."""
    a = don(GOC["hand_r"] - GOC["lowerarm_r"]); M = G["lowerarm_r"][0].T @ G["hand_r"][0]; b = M @ a; g = math.degrees(math.acos(max(-1, min(1, a @ b)))); k = np.cross(b, a)
    X = (xoay(k, g) if np.linalg.norm(k) > 1e-6 else np.eye(3)) @ M; return math.degrees(math.atan2((X[2, 1] - X[1, 2]) * a[0] + (X[0, 2] - X[2, 0]) * a[1] + (X[1, 0] - X[0, 1]) * a[2], np.trace(X) - 1)), g


# ================================================================== ban chan
def ban_chan(Q, D, s, f):
    """-> (khop co chan, R ban chan, goc nhac got): buoc theo D["buoc"], nhac got theo D["got_s"], dat got truoc khi buoc toi."""
    p = np.array(Q["T"]["co_chan"][s], float); F = Q["T"]["ban_chan"][s]; z = math.degrees(math.atan2(F[1, 0], F[0, 0])); z0 = z; nh = 0.; h = float(cong(D["got_" + s], f)[0]) if "got_" + s in D else 0.
    for c, a, b, q, g, cao in D.get("buoc", []):
        if c != s or f <= a: continue
        u = (f - a) / (b - a); v = muot(u); p[:2] = p[:2] * (1 - v) + np.array(q, float) * v; z = z * (1 - v) + g * v
        if u < 1: nh = cao * math.sin(math.pi * min(1, u) ** .85); h += 16 * math.sin(math.pi * min(1, u / .55)) - 11 * muot((u - .5) / .4)
        elif f < b + 3: h += -11 * (1 - muot((f - b) / 3))
    N = goc3(z=z); R = N @ goc3(x=h); ank, bal = GOC["foot_" + s], GOC["ball_" + s]; got = V(ank[0], ank[1] + .055, 0); tru = (bal if h >= 0 else got) * (1, 1, 0) + (0, 0, bal[2] if h >= 0 else 0)
    w = p + N @ (tru - ank) + R @ (ank - tru); w[2] += nh; return w, R, h, z - z0


def _ra_q(R): return np.array(L._q(R))


def _tu_q(q): return np.array(Quaternion(don(q)).to_matrix())


def khoa_ban_tay(Q, D):
    """Huong ban tay phai (theo truc nguc) tai cac khoa `luoi`, roi noi suy lien tuc: co tay lat mem qua nhieu khung thay vi lat dot ngot luc luoi thang hang cang tay."""
    K = []; truoc = None; e = .25
    for f, _ in D["luoi"]:
        G3 = [the_o(Q, D, min(D["n"], max(0, f + d)))[1] for d in (-e, 0, e)]; R = G3[1]["hand_r"][0] @ xoay(KIEM["huong"], canh_theo(D, G3, f)); q = _ra_q(G3[1]["spine_05"][0].T @ R)
        if truoc is not None and q @ truoc < 0: q = -q
        K.append((f, q)); truoc = q
    return K


# ================================================================== tu the o khung f
def the_o(Q, D, f, them_xoan=0.):
    T = {**Q["T"]}; T["hong"] = np.asarray(T["hong"], float) + (cong(D["hong"], f) if "hong" in D else 0); X = dict(T["xoay"]); T["xoay"] = X
    for b in THAN:
        if b in D: X[b] = X.get(b, np.eye(3)) @ goc3(*cong(D[b], f))
    T["co_chan"], T["ban_chan"], T["goi"] = {}, {}, {}
    for s in "lr":
        p, R, h, dz = ban_chan(Q, D, s, f); T["co_chan"][s], T["ban_chan"][s] = p, R; T["goi"][s] = goc3(z=dz) @ V(*Q["T"]["goi"][s])
        if h > 0: X["ball_" + s] = goc3(x=-h)
    A = {k: v for k, v in T.items() if k not in ("co_tay", "luoi", "khien", "khien_u", "cuon")}; g = giai(A); R5 = g["spine_05"][0]
    gt = lambda k: cong([(a, Q[k] if v is None else v) for a, v in D[k]], f) if k in D else Q[k]
    T["co_tay"] = {s: g["upperarm_" + s][1] + R5 @ gt("tay_" + s) for s in "lr"}; T["khuyu"] = {s: R5 @ don(gt("khuyu_" + s)) for s in "lr"}; T["luoi"] = R5 @ don(gt("luoi"))
    K = R5 @ goc3(*cong(D["khien"], f)) if "khien" in D else R5; T["khien"], T["khien_u"] = K @ Q["khien"], K @ Q["khien_u"]
    if "_ban_tay" in D: q = cong(D["_ban_tay"], f); T["ban_tay_r"] = R5 @ _tu_q(q) @ xoay(KIEM["huong"], them_xoan)
    elif "xoan" in D: T["tay"] = dict(r=xoay(KIEM["huong"], float(cong(D["xoan"], f)[0])))
    G = giai(T); T["cuon_r"] = float(np.clip(.5 * ((xoan_tay(G)[0] - Q["xoan0"] + 180) % 360 - 180), -45, 45)); return T, giai(T)


# ================================================================== vai: ao choang, vat ao, day thung, khan theo quan tinh
DAY = [("cape_" + c, 4) for c in "abcde"] + [("skirt_%s_%%02d_%s" % (a, s), 2) for a in "fsb" for s in "lr"] + [("rope", 2), ("scarf", 2)]
CUOI = {n: b for n, _, a, b in THEM}
CUNG = dict(cape=(260, 160, 105, 80), skirt=(420, 300), rope=(160, 110), scarf=(200, 140))          # do cung keo ve dang goc, dot tren cung hon
CAN = dict(cape=(24, 19, 15, 13), skirt=(28, 24), rope=(14, 12), scarf=(16, 13))                      # luc can
LECH = dict(cape=(14, 26, 38, 48), skirt=(16, 22), rope=(35, 45), scarf=(30, 40))                     # goc lech toi da (do) so voi dang goc


def _ten(d, n): return [(d % (i + 1)) if "%" in d else "%s_%02d" % (d, i + 1) for i in range(n)]


def _day(G, xs): return [G[xs[0]][1]] + [G[b][1] + G[b][0] @ (CUOI[b] - GOC[b]) for b in xs]


def _day_ra(p, a, b, r):
    """Day diem p ra khoi hinh vien nhong a-b ban kinh r."""
    d = b - a; t = min(1., max(0., (p - a) @ d / (d @ d))); q = a + d * t; e = p - q; l = np.linalg.norm(e); return p if l >= r or l < 1e-6 else q + e * (r / l)


def _gioi_han(p, a, huong, dai, goc):
    """Dat p cach a dung `dai`, lech khong qua `goc` do so voi `huong`, khong vuot qua mat ngang."""
    e = don(p - a); h = don(huong); g = math.degrees(math.acos(max(-1, min(1, e @ h)))); k = np.cross(e, h)
    if g > goc and np.linalg.norm(k) > 1e-6: e = xoay(k, g - goc) @ e
    tran = max(-.15, h[2] + .12)
    if e[2] > tran: n = np.linalg.norm(e[:2]); e = np.array([*(e[:2] / max(n, 1e-6) * math.sqrt(1 - tran * tran)), tran])
    return a + e * dai


NGUC = (.215, .21)          # nua be ngang va do nho ra truoc cua giap nguc: khan nam ngoai mat cong nay
KHE_KHAN = .008          # khan lech ngang thi cach mat giap them chung nay (m)
cong_nguc = lambda u: NGUC[1] * math.sqrt(max(.05, 1 - (u / NGUC[0]) ** 2))


def vai(Gs, bot=14):
    """Gs = tu the moi buoc nho (NUA moi khung) -> cung danh sach voi xuong vai da dung dua theo quan tinh; `bot` khung cuoi tra ve dang goc."""
    dt = 1 / (30 * NUA); n = len(Gs); ra = [dict(G) for G in Gs]; vat_can = lambda G: [(G["thigh_" + s][1], G["calf_" + s][1], .098) for s in "lr"] + [(G["calf_" + s][1], G["foot_" + s][1], .085) for s in "lr"] + [(G["scabbard"][1], G["scabbard"][1] + G["scabbard"][0] @ (VO_KIEM[1] - VO_KIEM[0]), .035)]
    for nhom in ([d for d in DAY if d[0][:4] == "cape"], *([d] for d in DAY if d[0][:4] != "cape")):
        loai = nhom[0][0].split("_")[0]; m = nhom[0][1]; ks, cs, gh = CUNG[loai], CAN[loai], LECH[loai]; XS = [_ten(d, m) for d, _ in nhom]; Y = np.array([[_day(G, xs) for xs in XS] for G in Gs]); P = Y[0].copy(); v = np.zeros_like(P); dai = np.linalg.norm(Y[0][:, 1:] - Y[0][:, :-1], axis=-1)
        gan = lambda y, a, b: np.linalg.norm(y - (a + (b - a) * min(1, max(0, (y - a) @ (b - a) / ((b - a) @ (b - a)))))); ho = [[[min(r, .97 * gan(y, a, b)) for a, b, r in vat_can(Gs[0])] for y in q] for q in Y[0]]; VC = [vat_can(G) for G in Gs] if loai == "cape" else None
        if loai == "skirt":          # dui nhac cao hon the chien dau: vat ao phai nam ngoai dui, giu dung khe ho nhu luc dung thu the
            dui = lambda G: [(G["thigh_" + s][1], G["calf_" + s][1] + .10 * don(G["calf_" + s][1] - G["thigh_" + s][1])) for s in "lr"]; r0 = [[min(.21, gan(y, a, b)) for a, b in dui(Gs[0])] for y in Y[0][0]]
            for i in range(n):
                C = dui(Gs[i])
                for j in range(1, m + 1):
                    x = Y[i][0, j]
                    for (A, B), r in zip(C, r0[j]): x = _day_ra(x, A, B, r)
                    e = x - Y[i][0, j - 1]; x = Y[i][0, j - 1] + e * (dai[0, j - 1] / np.linalg.norm(e)); Y[i][0, j:] += x - Y[i][0, j]
        for i in range(n):
            G, q = Gs[i], Y[i]
            if i:
                cu = P.copy(); P[:, 0] = q[:, 0]
                for j in range(1, m + 1):
                    goc = P[:, j - 1] + (q[:, j] - q[:, j - 1]); v[:, j] += (ks[j - 1] * (goc - P[:, j]) - cs[j - 1] * v[:, j]) * dt; P[:, j] += v[:, j] * dt
                    if loai == "cape":          # giu khoang cach giua cac day: tam vai khong bi xe hay chum lai
                        for c in (0, 1, 2, 3, 2, 1, 0): e = P[c + 1, j] - P[c, j]; l = np.linalg.norm(e); r = np.linalg.norm(q[c + 1, j] - q[c, j]); k = min(max(l, .6 * r), 1.12 * r); w = e * ((l - k) / max(l, 1e-6) / 2); P[c, j] += w; P[c + 1, j] -= w
                    for c in range(len(nhom)):
                        x = P[c, j]
                        if loai == "cape":
                            for (A, B, _), r in zip(VC[i], ho[c][j]): x = _day_ra(x, A, B, r)
                            x[2] = max(x[2], .05)
                        elif loai == "skirt": o = q[c, j] - G["pelvis"][1]; o = don(o * (1, 1, 0)); x = x + o * max(0, -.004 - (x - q[c, j]) @ o)          # khong lun vao dui, chi tre ra ngoai hoac dung dua ngang
                        elif loai == "scarf":          # giap nguc cong: khan dat ngang van phai nam tren mat giap
                            R5, p5 = G["spine_05"]; a, b = R5.T @ (x - p5), R5.T @ (q[c, j] - p5); x = x + R5 @ V(0, -1, 0) * max(0, a[1] - b[1] + KHE_KHAN * min(1, abs(a[0] - b[0]) / .05) - .004 + max(0, cong_nguc(a[0]) - cong_nguc(b[0])))
                        else: o = G["pelvis"][0] @ V(0, -1, 0); x = x + o * max(0, -.004 - (x - q[c, j]) @ o)
                        P[c, j] = _gioi_han(x, P[c, j - 1], q[c, j] - q[c, j - 1], dai[c, j - 1], gh[j - 1])
                v = (P - cu) / dt
            k = 1 - muot((i - (n - 1 - bot * NUA)) / (bot * NUA))
            PP = q + (P - q) * k
            for c, xs in enumerate(XS):
                dau = q[c, 0]
                for j, b in enumerate(xs):
                    x, y = don(CUOI[b] - GOC[b]), don(PP[c, j + 1] - PP[c, j]); x = G[b][0] @ x; t = np.cross(x, y); g = math.degrees(math.atan2(np.linalg.norm(t), x @ y)); R = (xoay(t, g) if g > .01 else np.eye(3)) @ G[b][0]; ra[i][b] = (R, dau); dau = dau + R @ (CUOI[b] - GOC[b])
    return ra


GIUA = KIEM["chan_kiem"] + KIEM["huong"] * .50; CANH = np.cross(KIEM["mat"], KIEM["huong"])          # diem chem giua luoi, huong canh luoi that (phia dot ngon tay)
tren_kiem = lambda G, x: G["hand_r"][1] + G["hand_r"][0] @ (x - GOC["hand_r"])


def canh_theo(D, G3, f):
    """Goc xoay them quanh luoi (do) de canh luoi huong dung chieu dang chem; G3 = tu the ngay truoc, dung luc, ngay sau."""
    if "canh" not in D: return 0.
    w = float(cong(D["canh"], f)[0]); R = G3[1]["hand_r"][0]; l = R @ KIEM["huong"]; u = tren_kiem(G3[2], GIUA) - tren_kiem(G3[0], GIUA); u = u - l * (u @ l)
    if w < 1e-3 or np.linalg.norm(u) < .01: return 0.
    a = R @ CANH; return w * math.degrees(math.atan2(np.cross(a, u) @ l, a @ u))


def tinh(D):
    """-> (danh sach G moi khung 0..n, danh sach G moi buoc nho, dich chuyen goc moi khung)."""
    Q = goc_the(); n = D["n"]; F = [i / NUA for i in range(n * NUA + 1)]; W0 = {b: goc3(*a) for b, a in L.bay(0, 2.0).items()}; Gs = []; xo = np.zeros(len(F))
    if "luoi" in D: D = {**D, "_ban_tay": khoa_ban_tay(Q, D)}
    if "canh" in D:
        A = [the_o(Q, D, f)[1] for f in F]; xo = np.array([canh_theo(D, (A[max(0, i - 1)], A[i], A[min(len(F) - 1, i + 1)]), f) for i, f in enumerate(F)]); xo = np.convolve(np.pad(xo, 3, "edge"), np.array([1, 3, 6, 7, 6, 3, 1]) / 27, "valid")
    for f, x in zip(F, xo):
        T, G = the_o(Q, D, f, float(x)); W = {b: goc3(*a) for b, a in L.bay((f / n) % 1, 2.0).items()}; Gs.append(giai({**T, "xoay": {**T["xoay"], **{b: T["xoay"].get(b, np.eye(3)) @ W0[b].T @ W[b] for b in W}}}))
    Gs = vai(Gs, D.get("bot", 14)); t = float(D.get("tien", 0)); y0 = Gs[0]["pelvis"][1][1]; g = [y0 - Gs[i * NUA]["pelvis"][1][1] for i in range(n + 1)]; m = np.clip(np.maximum.accumulate(g), 0, t); m = m / max(m[-1], 1e-6) * t if t else np.zeros(n + 1)
    return [Gs[i * NUA] for i in range(n + 1)], Gs, m


# ================================================================== so do de soat
def kiem(D, Gs=None):
    """In tung khung: toc do mui kiem, lech canh luoi, goc luoi - cang tay, gap khuyu, van co tay, chan truot, goi duoi."""
    Gs = Gs or tinh(D)[1]; Q = goc_the(); W, giua, canh = tren_kiem, GIUA, CANH; N = lambda a, b: math.degrees(math.acos(max(-1, min(1, don(a) @ don(b)))))
    print("khung | mui kiem m/s | lech canh | luoi-cang tay | khuyu | van cang tay | gap co tay | long ban tay (x y z) | nguc xoay | lat co tay do/khung | chan truot mm l r | goi l r | mui kiem (x y z)")
    ra = []; H = lambda G: G["lowerarm_r"][0].T @ G["hand_r"][0]
    for f in range(D["n"] + 1):
        i = f * NUA; G = Gs[i]; a, b = Gs[max(0, i - 1)], Gs[min(len(Gs) - 1, i + 1)]; dt = (min(len(Gs) - 1, i + 1) - max(0, i - 1)) / (30 * NUA); v = np.linalg.norm(W(b, KIEM["mui"]) - W(a, KIEM["mui"])) / dt; u = (W(b, giua) - W(a, giua)) / dt; R = G["hand_r"][0]; l = R @ KIEM["huong"]; u = u - l * (u @ l)
        lech = N(u, R @ canh) if v > 4 else None; ct = G["hand_r"][1] - G["lowerarm_r"][1]; x, w = xoan_tay(G); r5 = G["spine_05"][0]; tr = []
        for s in "lr": tr.append(np.linalg.norm(G["foot_" + s][1] - ban_chan(Q, D, s, f)[0]) * 1000)
        goi = [180 - N(G["calf_" + s][1] - G["thigh_" + s][1], G["foot_" + s][1] - G["calf_" + s][1]) for s in "lr"]; m = W(G, KIEM["mui"])
        print("%3d | %5.1f | %s | %3.0f | %3.0f | %4.0f | %3.0f | %4.1f %4.1f %4.1f | %4.0f | %3.0f | %3.0f %3.0f | %3.0f %3.0f | %5.2f %5.2f %5.2f" % (f, v, "%4.0f" % lech if lech is not None else "   -", N(ct, l), 180 - N(G["lowerarm_r"][1] - G["upperarm_r"][1], ct), (x - Q["xoan0"] + 180) % 360 - 180, w, *(R @ TAY["r"]["q"]), math.degrees(math.atan2(r5[1, 0], r5[0, 0])), math.degrees(math.acos(max(-1, min(1, (np.trace(H(a).T @ H(b)) - 1) / 2)))) / (dt * 30), *tr, *goi, *m)); ra.append((v, lech))
    A, B = Gs[0], Gs[-1]; d = V(0, -float(D.get("tien", 0)), 0); e = {b: (np.linalg.norm(B[b][1] - A[b][1] - d) * 1000, math.degrees(math.acos(max(-1, min(1, (np.trace(A[b][0].T @ B[b][0]) - 1) / 2))))) for b in A if b not in PHU}; x = max(e, key=lambda b: e[b][0] + e[b][1] * 3)
    print("KHOP CUOI voi the chien dau (phai gan 0): lech nhat o %s, %.1f mm, %.1f do" % (x, *e[x])); return ra


# ================================================================== dua vao file .blend
PHU = {b for b in THU_TU if b[:3] == "ik_" or b in ("interaction", "center_of_mass")}          # xuong phu cua Manny, luon dung yen theo goc
def doi(G, y):
    """Dich ca tu the theo truc truoc sau (y am = tien len)."""
    return {b: (R, p if b in PHU else p + V(0, y, 0)) for b, (R, p) in G.items()}


def don_da_tinh(ten):
    """Don da tinh, dung cho lap_rap: n, G tung khung (toa do san), goc = quang duong goc da tien tung khung."""
    D = DON[ten]; G, _, m = tinh(D); return dict(n=D["n"], G=G, goc=m, tien=float(D["tien"]), pha=D["pha"])


# ================================================================== cac don
# moi don mot cap file trong don/: <ten>_tk.py la ban thiet ke de sua, <ten>.py la khoa day do thiet_ke_don.py sinh ra
import glob as _g, os as _o, runpy as _r
DON = {D["ten"]: D for D in (_r.run_path(f)["DON"] for f in sorted(_g.glob(_o.path.join(_o.path.dirname(_o.path.abspath(__file__)), "don", "*.py"))) if not f.endswith("_tk.py"))}
