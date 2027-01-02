"""Mu samurai (suji-bachi kabuto): bat sat 30 mui go song noi chum ve vong tehen, dai chan bat va tam tran dong dinh, luoi trai cup xuong tran, chom vang hinh trang khuyet om vong an (rieng cua game), hai tai lat (fukigaeshi), che gay bon la (shikoro) son den buoc day xanh bac mau, lot vai cu trong long che gay, quai mu ben nau that nut nam tren khan, lot da toi trong long mu.
Vang chi con o chom truoc; cac mep khac la sat cu va vien xuong ban.
Trong so: bat, luoi trai, tai lat, la che gay tren cung = head. Ba la duoi: MOI LA MOT GIA TRI theo cot (khong pha theo chieu cao) nen chuyen dong nhu tam cung long tren day; cot giua gay theo mot phan spine_05 (ngua dau thi la don len, khong dam vao lung giap), cot sat mat theo mot phan xuong don. Quai mu an y trong so mat khan ngay duoi no nen luon nam sat khan.   Can parts/khan.blend co truoc.
Sua thang file nay (khong con sinh ra tu cc/mk_sua_mu.py nua).
Chay:  python chay.py bo_phan/mu.py [cao (chup ban cao, khong nuong)] [thap (luu nhanh ban thap chua nuong de do)] [trongso (chi tinh lai trong so)] [nuong=1024] [chi=bat,tran,...]"""
import sys; sys.argv += [] if "--" in sys.argv else ["--"]
from om_nguoi import *; from vat_lieu import *; import om_nguoi as ON, vat_lieu as VL
AR = sys.argv[sys.argv.index("--") + 1:]; arg = lambda k, d=None: next((a.split("=", 1)[1] for a in AR if a.startswith(k + "=")), d); bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)
reset(); CAO, CO, CHI = "cao" in AR, int(arg("nuong", 2048)), arg("chi"); ST = float(arg("st", 1.6 if CAO else 1.))          # ST: he so buoc luoi ban cao
lam = lambda k: not CHI or k in CHI.split(",")
PI = np.pi; rd = np.radians; gs = lambda x, w: np.exp(-(np.asarray(x, float) / w) ** 2); M_ = SAM["mu"]; YC = M_["tam"][1]; RX, RF, RB, Z0, ZD = M_["rx"], M_["ry_truoc"], M_["ry_sau"], M_["vanh"], M_["dinh"]
RTB = (RX + (RF + RB) / 2) / 2          # ban kinh trung binh chan bat
ngoai_ = lambda X: np.asarray(X) - V(0, YC, 1.66)


def quay_mat(o, h):
    """Lat mat neu phap tuyen khong thuan huong h(P)."""
    P, N = verts(o), normals(o)
    if (N * h(P)).sum() < 0: o.data.flip_normals(); o.data.update()
    return o


# ================================================================== vat lieu
def kim(ten="SatMu", gi=.30, sang=1., k=.34, ban=.28):
    """Sat ren toi anh tim cu, gi nhe; thuoc tinh 'vang_' = 1: ma vang mon, 'son_' = 1: son den xanh mon canh (lo sat)."""
    n = Nut(ten); c, q = VL._ct(n); x = VL._xuoc(n); x2 = VL._xuoc(n, 2.2); g = VL._gx(sang); nh, cg, mx = (lambda a, b: n.math("MULTIPLY", a, b)), (lambda a, b: n.math("ADD", a, b)), (lambda a, b: n.math("MAXIMUM", a, b)); lon, vua, nho, min_ = n.noise(9, 5, .56, .6), n.noise(30, 6, .62, .5), n.noise(125, 5, .66), n.noise(430, 3, .6); va, so = n.attr("vang_"), n.attr("son_")
    d = n.mix(n.mix(lon, vua, .55), nho, .25); sat = n.mix(g("#34323A"), g("#5B5862"), n.ramp(d, (.34, 0), (.66, 1))); sat = n.mix(sat, g("#7D7984"), nh(n.ramp(n.mix(lon, vua, .25), (.52, 0), (.72, 1)), .38)); sat = n.mix(sat, g("#232127"), nh(n.ramp(n.mix(n.noise(17, 7, .7, .9), nho, .2), (.50, 0), (.74, 1)), .42))
    e = nh(c, n.ramp(vua, (.28, .40), (.58, 1.))); xx = nh(mx(x, nh(x2, .6)), .55); sat = n.mix(sat, g("#C9C6CB"), nh(e, .78)); sat = n.mix(sat, g("#B9B6BC"), nh(xx, .55))
    vang = n.mix(g("#695432"), g("#A38754"), n.ramp(d, (.32, 0), (.64, 1))); vang = n.mix(vang, g("#CFBB8C"), nh(e, .75)); lo_ = nh(n.ramp(cg(nh(n.noise(40, 7, .72, .6), .8), nh(c, .22)), (.46, 0), (.60, 1)), .72); vang = n.mix(vang, g("#4A3B2C"), lo_)          # cho mon lo nen dong toi
    son = n.mix(g("#101015"), g("#1E1F26"), n.ramp(d, (.34, 0), (.66, 1))); son = n.mix(son, g("#33343D"), nh(n.ramp(n.mix(lon, vua, .5), (.52, 0), (.72, 1)), .30)); tr = n.ramp(cg(nh(c, .85), nh(n.math("SUBTRACT", n.mix(vua, nho, .45), .5), 1.5)), (.30, 0), (.55, 1)); tr = mx(mx(tr, nh(xx, .7)), n.ramp(cg(n.attr("sang_"), nh(n.math("SUBTRACT", vua, .5), .7)), (.38, 0), (.55, 1))); son = n.mix(son, sat, tr)
    xg = n.mix(g("#4A4744"), g("#8C8370"), n.ramp(cg(n.attr("xuong_"), nh(n.math("SUBTRACT", n.mix(lon, vua, .5), .5), .9)), (.42, 0), (.60, 1))); xg = n.mix(xg, g("#B4AB96"), nh(e, .35)); xg = n.mix(xg, g("#3A352F"), nh(n.ramp(nho, (.50, 0), (.72, 1)), .45)); vx = n.attr("vien_"); m = n.mix(n.mix(n.mix(sat, son, so), vang, va), xg, vx); kk = n.ramp(q, (.05, 0), (.68, 1)); m = n.mix(m, srgb("#0E0B0B"), nh(kk, .88))
    f = cg(cg(n.noise(15, 8, .74, 1.1), nh(nh(n.attr("gi_"), n.ramp(vua, (.34, .35), (.62, 1.))), .28)), cg(nh(q, .10), .34 * (gi - .3))); f = n.math("SUBTRACT", f, nh(va, .07)); loang = n.ramp(f, (.55, 0), (.72, 1)); dam = n.ramp(cg(f, nh(n.math("SUBTRACT", nho, .5), .42)), (.665, 0), (.74, 1)); m = n.mix(m, g("#7A5540"), nh(loang, .46)); m = n.mix(m, n.mix(srgb("#5C3A28"), srgb("#2C1B15"), n.ramp(min_, (.40, 0), (.60, 1))), nh(dam, .78))
    r = n.ramp(n.mix(vua, nho, .4), (.36, .44), (.64, .62)); r = n.mix(r, n.mix(n.ramp(nho, (.3, .38), (.7, .54)), .68, lo_), va); r = n.mix(r, n.mix(n.ramp(n.mix(vua, nho, .5), (.3, .38), (.7, .56)), r, tr), so); r = n.mix(r, .34, nh(e, .65)); r = n.mix(r, .84, mx(mx(dam, nh(kk, .9)), nh(loang, .5))); r = cg(r, nh(n.math("SUBTRACT", min_, .5), .14))
    mt = n.mix(1., n.mix(.15, 1., tr), nh(so, n.math("SUBTRACT", 1., va))); mt = n.mix(mt, .15, vx); r = n.mix(r, .72, vx); mt = n.mix(mt, .12, mx(mx(dam, nh(kk, .7)), nh(loang, .4))); h = n.math("SUBTRACT", cg(nh(vua, .75), cg(nh(nho, .28), nh(dam, .2))), nh(xx, .3)); m, r, mt = VL._phu(n, m, r, mt, q, 0., ban, None); return n.xong(m, r, mt, h, k, .0015)


SAT, DA_LOT, LUA, QUAI = kim(), da("DaLot", ("#0B0807", "#2A201B", "#4B3A30"), mon_=.4, ban=.35), [day_thung("LuaXanh%d" % i, ban=.45, tam=q, k=.6) for i, q in enumerate((("#121A25", "#35526E", "#6C8CA3"), ("#151C26", "#445F77", "#8AA0AE"), ("#0F161F", "#2C455F", "#5C7E97")))], day_thung("QuaiMu", ban=.4, tam=("#150D0A", "#40291F", "#77573F"), k=.6)
LOTG = da("DaLotGay", ("#33241C", "#705541", "#A78B6D"), mon_=.55, ban=.45)          # lot trong che gay: vai da nau cu, con nhin thay khi o trong toi
KHOI = {}          # ten nhom -> (ban thap, ban cao, ti le UV, mat trong)
def ghi(k, lo, hi, uv=1., trong=.5):
    a = KHOI.setdefault(k, ([], [], [], [])); lo = lo if isinstance(lo, list) else [lo]; hi = hi if isinstance(hi, list) else [hi]; a[0].extend(lo); a[1].extend(hi); a[2].extend([uv] * len(lo)); a[3].extend([trong] * len(lo))


def xong_cao(o, mat=SAT, them=None, nho=2.2, to=7.): mon(o, nho=nho, to=to, them=them); o.data.materials.clear(); o.data.materials.append(mat); return o


# ================================================================== 1. bat mu.   goc th: 0 truoc mat, + ben TRAI nhan vat
def elip(th, kx=0., kf=0., kb=None, s=1.): c, r = np.cos(th), np.where(np.cos(th) > 0, RF + kf, RB + (kf if kb is None else kb)) * s; return (RX + kx) * s * np.sin(th), YC - r * c
T_TEH = .983
def f_mu(z): t = np.clip((np.asarray(z, float) - Z0) / (ZD - Z0), 0, T_TEH); return (1 - t ** 2.05) ** .581
def z_hang(n, z0=Z0 - .002, z1=Z0 + T_TEH * (ZD - Z0)):
    """Hang cao do chia deu theo do dai duong sinh."""
    z = np.linspace(z0, z1, 3000); L = np.r_[0, np.cumsum(np.hypot(np.diff(z), np.diff(f_mu(z)) * RF))]; return np.interp(np.linspace(0, L[-1], n), L, z)
def mat_bat(th, z, d=0.):
    """Mat bat mu cong them d met theo phap tuyen gan dung."""
    f = f_mu(z); e = .0006; g = (f_mu(z + e) - f_mu(z - e)) / (2 * e) * RTB; w = 1 / np.sqrt(1 + g * g); x, y = elip(th, s=f); nx, ny = elip(th); ny = ny - YC; l = np.hypot(nx, ny); return np.stack([x + d * w * nx / l, y + d * w * ny / l, z - d * w * g], -1)


SO_MUI = 30
def lom_bat(P, N):
    """Hai cho mop cu (ap ca len ban cao va ban thap): sau ben phai va truoc ben trai."""
    q, q2 = (np.linalg.norm((P - c) * (1, 1, .8), axis=1) for c in ((-.062, .075, 1.782), (.070, -.085, 1.800))); return P - nm(P - V(0, YC, 1.70)) * (.0026 * np.maximum(1 - (q / .038) ** 2, 0) ** 1.5 + .0016 * np.maximum(1 - (q2 / .026) ** 2, 0) ** 1.5)[:, None]          # day theo tia tu tam mu: mui go cua hai ban khong lech nhau
def bat():
    sh = np.sinh; u = np.linspace(-.5, .5, int(30 / ST) + 1)[:-1]; p = .5 * sh(6.2 * u) / sh(3.1); th = ((np.arange(SO_MUI)[:, None] + .5 + p[None]) / SO_MUI * 2 * PI).ravel(); z = z_hang(int(250 / ST)); T, Z = np.meshgrid(th, z); pw = 2 * PI * RTB * f_mu(z)[:, None] / SO_MUI; d = np.tile(p, SO_MUI)[None] * pw; w = np.minimum(.0011, .11 * pw); cao = np.minimum(.0042, .24 * pw + .0003)
    go = cao * (1 - ss(.55, 1.75, np.abs(d) / w)) + .0007 * ss(0, .25, d / pw) * ss(.5, .25, d / pw) * 2 * ss(.006, .016, pw) + .0009 * np.sin(np.clip(np.abs(d) / pw, 0, .5) * PI) * ss(.004, .02, pw); hi = vo("Bat_h", mat_bat(T, Z, go), None, nap=False); quay_mat(hi, ngoai_); P, N = verts(hi), normals(hi)
    h = bua(P, 42, 3) * .00042 + mop(P, N, 7, (.014, .030), seed=5) * .0017 + .0006 * fbm(P, 24, 3, seed=2); c, sg = vet_chem(P, N, 5, (.03, .075), .0013, seed=8); deform(hi, lambda P, N: P + N * (h + c * .0009)[:, None]); deform(hi, lom_bat); ve_gi(hi, d=P[:, 2] - Z0 - .010, rong=.014, diem=[(.075, .060, 1.765), (-.02, -.12, 1.80)], r=.030, seed=4); paint(hi, "sang_", sg * .8); xong_cao(hi, them=(ss(1.7, 2.6, np.abs(d) / w) * ss(4.2, 2.8, np.abs(d) / w) * .60 * ss(.003, .010, pw)).ravel())
    p3 = np.array([-1.9, 0, 1.9]); z = z_hang(11); z[0] = Z0 - .002; pw = (2 * PI * RTB * f_mu(z) / SO_MUI)[:, None]; w = np.minimum(.0011, .11 * pw); dt = np.tile(p3, SO_MUI)[None] * w / pw / SO_MUI * 2 * PI; T = np.repeat((np.arange(SO_MUI) + .5) / SO_MUI * 2 * PI, 3)[None] + dt; go = np.tile([0, 1., 0], SO_MUI)[None] * np.minimum(.0042, .24 * pw + .0003)
    lo = vo("Bat", mat_bat(T, np.repeat(z[:, None], T.shape[1], 1), go), None, nap=False); quay_mat(lo, ngoai_); deform(lo, lom_bat); ghi("bat", lo, hi, 1.)


def tehen():
    """Vong tehen: hai tang canh hoa va mieng ong, ma vang."""
    zt = Z0 + T_TEH * (ZD - Z0)
    def X(th, q):          # q: (do cao, ban kinh, bien do canh, so canh)
        return np.stack([np.stack([(r + a * np.abs(np.cos(k * th / 2)) ** .6) * np.sin(th), YC - (r + a * np.abs(np.cos(k * th / 2)) ** .6) * np.cos(th), 0 * th + zt + z], -1) for z, r, a, k in q])
    H = [(-.0055, .0230, .0035, 16), (-.0040, .0232, .0036, 16), (-.0028, .0222, .0034, 16), (-.0022, .0190, .0028, 16), (-.0018, .0178, .0010, 16), (-.0012, .0178, .0016, 24), (.0006, .0182, .0016, 24), (.0016, .0170, .0014, 24), (.0020, .0142, .0004, 24), (.0024, .0130, 0, 1), (.0052, .0126, 0, 1), (.0064, .0134, 0, 1), (.0072, .0132, 0, 1), (.0074, .0118, 0, 1), (.0066, .0108, 0, 1), (.0, .0102, 0, 1), (-.006, .0098, 0, 1)]
    Q = np.array(H); k = np.linspace(0, len(H) - 1, 90); i = np.minimum(k.astype(int), len(H) - 2); f = (k - i)[:, None]; q = Q[i] * (1 - f) + Q[i + 1] * f; q[:, 3] = Q[i, 3]; hi = vo("Tehen_h", X(np.linspace(0, 2 * PI, 260, False), q), None, nap=False); deform(hi, lambda P, N: P + N * (.00025 * fbm(P, 160, 3))[:, None]); paint(hi, "vang_", np.ones(len(hi.data.vertices))); paint(hi, "vang_", np.zeros(len(hi.data.vertices))); xong_cao(hi)
    lo = vo("Tehen", X(np.linspace(0, 2 * PI, 16, False), [(-.0062, .0272, 0, 1), (-.0026, .0262, 0, 1), (.0016, .0178, 0, 1), (.0024, .0130, 0, 1), (.0072, .0130, 0, 1), (.0060, .0106, 0, 1), (-.004, .0100, 0, 1)]), None, nap=False); [quay_mat(o, lambda P: np.where((np.hypot(P[:, 0], P[:, 1] - YC) > .0115)[:, None], 1, -.2) * (P - V(0, YC, zt - .004))) for o in (hi, lo)]; ghi("teh", lo, hi, 1.4)          # nhom rieng: tia nuong cua bat khong cham canh hoa ma vang


def dai_chan():
    """Dai om chan bat (koshimaki): cho treo che gay."""
    def X(th, q): return np.stack([np.stack([*elip(th, o, o), 0 * th + z], -1) for o, z in q])
    nho = [(.0010, 1.7135), (.0030, 1.7140), (.0042, 1.7132), (.0046, 1.7120), (.0042, 1.7108), (.0034, 1.7098), (.0034, 1.7010), (.0042, 1.6992), (.0066, 1.6978), (.0086, 1.6966), (.0090, 1.6954), (.0082, 1.6944), (.0060, 1.6942), (.0020, 1.6944), (-.0045, 1.6945), (-.0112, 1.6947)]; Q = np.array(nho); k = np.linspace(0, len(Q) - 1, int(70 / ST)); q = np.stack([np.interp(k, np.arange(len(Q)), Q[:, j]) for j in (0, 1)], 1); th = np.linspace(0, 2 * PI, int(1100 / ST), False); hi = vo("Dai_h", X(th, q), None, nap=False); quay_mat(hi, ngoai_); P = verts(hi); deform(hi, lambda P, N: P + N * (bua(P, 55, 9) * .0003 + .0003 * fbm(P, 40, 3))[:, None]); ve_gi(hi, d=np.abs(P[:, 2] - 1.704), rong=.004, seed=8, manh=.7); xong_cao(hi)
    lo = vo("Dai", X(np.linspace(0, 2 * PI, 40, False), [(.0, 1.7140), (.0044, 1.7135), (.0036, 1.7000), (.0092, 1.6960), (-.0112, 1.6945)]), None, nap=False); quay_mat(lo, ngoai_); ghi("bat", lo, hi, 1.)


# ------------------------------------------------------------------ tam tran + dinh
zt_tran = lambda a: 1.7205 + .0105 * np.exp(-(a / 9.) ** 2) + .0035 * np.abs(np.cos(np.clip(np.abs(a) - 9, 0, 99) / 44 * PI * 1.5)) * (np.abs(a) > 9) * ss(54, 40, np.abs(a)) - .006 * ss(40, 54, np.abs(a))
def tam_tran():
    def X(u, v): a = -54 + 108 * np.asarray(u); A, W = np.meshgrid(a, v); zt = zt_tran(A); z = zt + (1.7035 - zt) * W; return mat_bat(rd(A), z, .0066)
    L = .27; hi = tam_giap("Tran_h", X(tham_mep(L, .004, int(330 / ST)), tham_mep(.018, .003, int(40 / ST), 7)), .0026, .0022, "tlr", ngoai=(0, -1, 0), cao=.45); P, N = verts(hi), normals(hi); khac(hi, bua(P, 60, 2) * .0003 + .0003 * fbm(P, 50, 3)); a = np.degrees(np.arctan2(P[:, 0], -(P[:, 1] - YC))); d = zt_tran(a) - P[:, 2]; paint(hi, "vien_", ss(.0036, .0026, d)); paint(hi, "xuong_", .25 + .5 * (P[:, 0] > -.03)); ve_gi(hi, d=P[:, 2] - 1.7035, rong=.005, seed=3); xong_cao(hi)
    lo = tam_giap("Tran", X(np.linspace(0, 1, 23), np.array([0, 1.])), .0026, .0022, "t", ngoai=(0, -1, 0), thap=True, trong=.0001); ghi("bat", lo, hi, 1.1)
    a = rd(np.array([-47, -35, -23, 23, 35, 47.])); C = mat_bat(a, np.full(6, 1.7115), .0068); N = nm(mat_bat(a, np.full(6, 1.7115), .0168) - C); dh = dinh_tan("Dinh_h", C, N, .0042, .62, mat=SAT); dl = dinh_tan("Dinh", C, N, .0042, .62, thap=True); ghi("bat", dl, dh, 1.3)
    a = rd(np.linspace(-41, 41, 8)[[0, 1, 2, 5, 6, 7]]); C = mat_bat(a, np.full(6, 1.7062), .0068); dn = dinh_tan("DinhNho_h", C, nm(mat_bat(a, np.full(6, 1.7062), .0168) - C), .0017, .6, mat=SAT); ghi("bat", [], dn)


# ------------------------------------------------------------------ luoi trai
BT = 62.
def mat_luoi(a, v, ha=0.):
    """Luoi trai: a do (-62..62), v 0 chan bat .. 1 mep ngoai."""
    a, v = np.broadcast_arrays(np.asarray(a, float), np.asarray(v, float)); th = rd(a); c = np.cos(np.clip(a / BT, -1, 1) * PI / 2); x, y = elip(th, .0025, .0025); vn = .0045 + .0375 * c ** .72 + .0035 * np.exp(-(a / 6.) ** 2) - .0014 * np.cos(a / BT * PI * 4) * (1 - np.exp(-(a / 12.) ** 2)) * c; dx, dy = np.sin(th) * .42, -np.cos(th) - .25; l = np.hypot(dx, dy); w = 1 - (1 - v) ** 1.25
    z = 1.7040 - (.0160 * c ** .5 + .002) * (.62 * v + .38 * v * v) - .0016 * np.exp(-(a / 6.) ** 2) * v; return np.stack([x + dx / l * vn * w, y + dy / l * vn * w, z - ha], -1)


def luoi_trai():
    n, m = int(520 / ST), int(90 / ST); A, W = np.meshgrid(np.linspace(-BT, BT, n), np.linspace(0, 1, m)); hi = tam_giap("Luoi_h", mat_luoi(A, W), .0022, .002, "", ngoai=(0, -.4, 1.)); P, N = verts(hi), normals(hi); me_ = mat_luoi(np.linspace(-BT, BT, 400), 1.); t = KDTree(400); [t.insert(p, i) for i, p in enumerate(me_)]; t.balance(); d = np.array([t.find(p)[2] for p in P]); tr = doc_mat(hi)
    khac(hi, tr * (bua(P, 48, 6) * .00035 + mop(P, N, 2, (.012, .02), seed=3) * .0009 - .0006 * gs(d - .0085, .0006) - .0006 * gs(d - .0105, .0006))); ve_gi(hi, d=d, rong=.007, seed=6, manh=.8); xong_cao(hi)
    def vien(n, q): a = np.linspace(-BT, BT, n); C = mat_luoi(a, 1.); C[:, 2] -= .0009; return tube("v", C, .0024, q, up=(0, 0, 1))
    vh = vien(int(700 / ST), 18); deform(vh, lambda P, N: P + N * (.00025 * fbm(P, 90, 3))[:, None]); paint(vh, "vien_", np.ones(len(vh.data.vertices))); paint(vh, "xuong_", .18 + .62 * ss(.055, -.02, verts(vh)[:, 0])); xong_cao(vh); vl = vien(33, 5)
    lo = tam_giap("Luoi", mat_luoi(*np.meshgrid(np.linspace(-BT, BT, 33), np.array([0, .45, 1.]))), .0022, .002, "", ngoai=(0, -.4, 1.), thap=True); A, W = np.meshgrid(np.linspace(-BT + 1, BT - 1, int(420 / ST)), np.linspace(-.02, .93, int(90 / ST)))          # lot da duoi luoi trai
    lot = grid("LotLuoi_h", mat_luoi(A, W, .0034)); quay_mat(lot, lambda P: P * 0 + V(0, 0, -1)); P = verts(lot); e = (1 - W.ravel()) * .05 * np.cos(rd(A.ravel()) * 1.4); h, ch = khau(e - .006, A.ravel() * .0026, .0055, .62, .0008); deform(lot, lambda P, N: P + N * (h * .0006 + .0005 * fbm(P, 70, 4) + .0006 * nhan_da(P, 70, 2))[:, None]); paint(lot, "chi_", ch); xong_cao(lot, DA_LOT); ghi("bat", [lo, vl], [hi, vh, lot], 1.1, .6)


def doc_mat(o): c = np.empty(len(o.data.vertices) * 4, VL.F4); o.data.color_attributes["mat_"].data.foreach_get("color", c); return c[::4].astype(float)


# ------------------------------------------------------------------ lot long mu
def long_mu():
    def X(th, z, go=0.): f = f_mu(np.clip(z, Z0, 1.9)); x, y = elip(th, -.0062, -.0062, s=1.); k = np.where(z < Z0, 1, f); return np.stack([x * k + go * np.sin(th), YC + (y - YC) * k - go * np.cos(th), z + 0 * th], -1)
    zh = np.linspace(1.692, ZD - .015, int(170 / ST)); th = np.linspace(0, 2 * PI, int(620 / ST), False); T, Z = np.meshgrid(th, zh); vc = np.abs((Z - 1.72) / .024 % 1 - .5) * .024; mi = np.abs((T * 12 / (2 * PI)) % 1 - .5) * (2 * PI * .12 / 12); h, ch = khau(np.minimum(vc, 9), T * .12, .0060, .62, .0009); g = .0016 * (1 - ss(0, .006, np.minimum(vc, mi))) * (Z > 1.712) - (.0042 * np.sqrt(np.maximum(1 - ((Z - 1.7005) / .0085) ** 2, 0)))
    hi = vo("Long_h", X(T, Z, g), None, nap=False); quay_mat(hi, lambda P: -ngoai_(P)); deform(hi, lambda P, N: P + N * (h.ravel() * .0005 * (Z.ravel() > 1.712) + .0009 * fbm(P, 40, 4) + .0007 * nhan_da(P, 60, 4))[:, None]); paint(hi, "chi_", (ch * (Z > 1.712)).ravel()); xong_cao(hi, DA_LOT, them=ss(1.73, 1.80, Z.ravel()) * .5)
    zl = np.array([1.6925, 1.6965, 1.7045, 1.712, 1.755, 1.80, ZD - .023]); T, Z = np.meshgrid(np.linspace(0, 2 * PI, 28, False), zl); lo = vo("Long", X(T, Z, -.0042 * np.sqrt(np.maximum(1 - ((Z - 1.7005) / .0085) ** 2, 0))), None, nap=False); bm = bmesh.new(); bm.from_mesh(lo.data); bm.verts.ensure_lookup_table(); u = bm.loops.layers.uv.active; r = [bm.verts[6 * 28 + i] for i in range(28)]; c = bm.verts.new(Vector(np.mean([v.co for v in r], 0)) + Vector((0, 0, .008)))
    for i in range(28):
        f = bm.faces.new((r[i], r[(i + 1) % 28], c)); f.smooth = True
        for l in f.loops: a = 0 if l.vert == c else 1; g = 2 * PI * (l.vert.index % 28) / 28; l[u].uv = (2 + a * .03 * math.cos(g), a * .03 * math.sin(g))
    bm.to_mesh(lo.data); bm.free(); bmesh_dong(lo); quay_mat(lo, lambda P: -ngoai_(P)); cap = ellipsoid("LongDinh_h", (0, YC, ZD - .021), (.040, .044, .008), DA_LOT); cap.data.flip_normals(); ghi("long", lo, [hi, cap], .45)


def bmesh_dong(o):
    """Cho moi mat quay cung chieu voi mat ke."""
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); o.data.update(); return o


# ================================================================== 2. che gay (shikoro) bon la.   goc p: 0 sau gay, + ben TRAI
LA = ((0., .325), (.222, .550), (.452, .780), (.682, 1.)); NL = len(LA); PM = lambda t: 117 - float(arg("pm", 18)) * np.clip(t, 0, 1) ** 1.5          # goc mep truoc cua la theo do sau t
GX, GB, GF, CU = M_["gay_rong"] - RX, .052, .012, .012          # xoe ngang, xoe ra sau, xoe ra truoc; CU: mep duoi vong len nhe o giua gay
HG = Z0 + .002 - M_["gay_duoi"]          # chieu cao che gay
def khung_gay(p, t):
    """Mat bao che gay: p do tinh tu sau gay, t 0 chan bat .. 1 mep duoi. -> (diem, phap tuyen)"""
    p, t = np.broadcast_arrays(np.asarray(p, float), np.asarray(t, float)); q = rd(p); s, c = np.sin(q), np.cos(q); g = np.maximum(t, 0) ** 1.14; rx, rb, rf = RX + .0045 + (GX - .0045) * g, RB + .0045 + (GB - .0045) * g, RF + .0045 + (GF - .0045) * g; zb = M_["gay_duoi"] + CU * ss(88, 40, np.abs(p)); X = np.stack([rx * s, YC + np.where(c > 0, rb, rf) * c, Z0 + .002 - (Z0 + .002 - zb) * t], -1); r = nm(np.stack([s / RX, c / RB, 0 * s], -1)); k = ss(-.06, .12, t); N = nm(r * (1 - .10 * k)[..., None] + np.stack([0 * s, 0 * s, .43 * k], -1)); return X, N
_PP = np.linspace(-118, 118, 60); _LG = np.linalg.norm(khung_gay(_PP, 1.)[0] - khung_gay(_PP, 0.)[0], axis=1)
def dai_gay(p): return np.interp(p, _PP, _LG)          # do dai doc cua che gay tai cot p (met)
def dem_la(v): return .0050 * (1 - v) + .0012 * np.sin(PI * v)          # la duoi nam ngoai la tren: mep tren cheo ra, mep duoi chui vao sau la ke
def mat_la(i, u, v):
    """u -1..1 ngang, v 0..1 doc cua la i. Goc bo tron."""
    a, b = LA[i]; U, W = np.meshgrid(u, v); t = a + (b - a) * W; L = rd(PM(b)) * (RX + GX * b); dm = (1 - np.abs(U)) * L; rr = .010 if i < NL - 1 else .019; bo = 1 - np.sqrt(np.maximum(1 - np.clip(1 - dm / rr, 0, 1) ** 2, 0)); cao = (b - a) * dai_gay(105.); t = a + (b - a) * (W + (.5 - W) * 2 * bo * (rr / cao) * .5); X, N = khung_gay(U * PM(t), t); return X + N * dem_la(W)[..., None]


COT = np.linspace(-95, 95, 13)          # cot day buoc: buoc ~.040 m, day rong .0095
HE_LA = (0., .4, .7, 1.)          # he so trong so cua tung la (la tren cung cung theo dau)
def ghi_fac(o, v): a = o.data.attributes.get("fac_") or o.data.attributes.new("fac_", "FLOAT", "POINT"); a.data.foreach_set("value", np.broadcast_to(np.asarray(v, np.float32), len(o.data.vertices)).copy()); return o          # dau de tinh trong so: -1 cung theo dau, 0..1 che gay, 2 quai theo khan, 3 nut theo khan (cung)


def che_gay():
    for i, (a, b) in enumerate(LA):
        L = rd(PM(b)) * (RX + GX * b) * 1.9; cao = (b - a) * HG; u = np.linspace(-1, 1, int(900 / ST)); v = np.linspace(0, 1, int(cao / .0006 / ST)); X = mat_la(i, u, v); U, W = np.meshgrid(u, v); ngo = ngoai_(X); cuoi = i == NL - 1; hi = tam_giap("La%d_h" % i, X, .0019, .0034 if cuoi else .0016, "d" if cuoi else "", ngoai=ngo, cao=.5)
        # tam_giap xep mat ngoai truoc, mat trong sau, cung thu tu (v, u)
        P, N = verts(hi), normals(hi); tr = doc_mat(hi); UU = np.r_[U.ravel(), U.ravel()][:len(P)]; WW = np.r_[W.ravel(), W.ravel()][:len(P)]; sv = WW * cao; p = UU * PM(a + (b - a) * WW); cot = np.abs((p - COT[0]) / (COT[1] - COT[0]) % 1 - 0.); cot = np.minimum(cot, 1 - cot)
        ranh = -.0005 * gs(np.minimum(cot, .5 - cot) * .040, .0007) * ss(.0, .1, WW) * ss(.9, .7, WW); dv = (1 - WW) * cao          # ranh doc giua cac mieng la (iyozane) noi sang nhau
        h = bua(P, 42, 20 + i) * .0003 + mop(P, N, 3, (.014, .026), seed=30 + i) * .0016 + ranh + .0005 * ss(.0035, .0015, sv) + .0004 * fbm(P, 30, 3, seed=i); khac(hi, h)
        c2 = np.minimum(cot, .5 - cot) * 2 * (COT[1] - COT[0]) * .0028; keo = -.0019 * np.exp(-(c2 / .0035) ** 2) * ss(.009, .0, sv) * (i > 0); deform(hi, lambda P, N: P + np.stack([0 * keo, 0 * keo, keo], 1))          # mep tren nhap nho theo tung mieng
        nx = (a + (b - a) * WW); che = ss(-.030, .0, nx - LA[i + 1][0]) * ss(.045, .015, nx - LA[i + 1][0]) * .55 if i < NL - 1 else 0 * WW; lon_ = fbm(P, 11, 4, seed=60); mt_ = ss(.16, .34, lon_ + .28 * ss(.010, .0, np.minimum(dv, sv + .002)) - .05)          # mang mon lon, lech ben, bam theo mep
        paint(hi, "son_", .97 * np.ones(len(P))); paint(hi, "sang_", mt_ * .58 * tr); ve_gi(hi, d=(sv if i < NL - 1 else np.minimum(sv, dv)) + .004, rong=.005, seed=40 + i, manh=.55)
        if cuoi: paint(hi, "vien_", tr * ss(.0040, .0032, dv)); paint(hi, "xuong_", .12 + .70 * (ss(-62, -48, p) * ss(20, 4, p) + ss(70, 80, p)))          # vien mep duoi: mot phan boc da xuong ban, con lai mon tro sat
        xong_cao(hi, them=np.where(tr > .5, che, .45)); pc = (COT[1:] + COT[:-1]) / 2; pc = pc[np.abs(pc) < PM(b) - 6]; D = [(q, .70) for q in pc] if cuoi else []; D += [(sg * (PM(a + (b - a) * w) - 3.8), w) for sg in (1, -1) for w in ((.34, .74) if i else (.5,))]; D = np.array(D); t = a + (b - a) * D[:, 1]; C, Nn = khung_gay(D[:, 0], t); C = C + Nn * (dem_la(D[:, 1]) + .0004)[:, None]; dh = dinh_tan("DinhLa%d_h" % i, C, Nn, .0034 if cuoi else .0024, .6, mat=SAT)
        v_ = np.array([0, .34, .68, 1.]) if cuoi else np.array([0, .5, 1.]); Xl = mat_la(i, np.linspace(-1, 1, 33), v_); lo = tam_giap("La%d" % i, Xl, .0019, .0032, "", ngoai=ngoai_(Xl), thap=True); ghi_fac(lo, HE_LA[i]); ghi("la%d" % i, lo, [hi, dh, lot_la(i, L)], .95, .62)


def lot_la(i, L):
    """Lot vai da cu may sat mat trong tung la (ukebari), nuong thang len mat trong cua ban thap: nhin tu duoi len thay lop lot nau mon, khong phai ho den, va khong bao gio tach khoi la."""
    a, b = LA[i]; cao = (b - a) * HG; u, v = np.linspace(-1, 1, int(760 / ST)), np.linspace(0, 1, int(cao / .0007 / ST)); X = mat_la(i, u, v); N = khung_gay(np.meshgrid(u, v)[0] * PM(a), (a + (b - a) * v)[:, None])[1]; hi = grid("LotLa%d_h" % i, X - N * .0038); quay_mat(hi, lambda P: -ngoai_(P)); U, W = np.meshgrid(u, v); U, W = U.ravel(), W.ravel(); P = verts(hi); d = np.minimum(np.minimum(W, 1 - W) * cao, (1 - np.abs(U)) * L / 2); s = U * L / 2
    h, ch = khau(d - .0085, s + W * cao, .0066, .62, .0011); nhun = np.sin(s * 190 + 3 * fbm(P, 18, 2, seed=3)) * gs(d - .0085, .008); deform(hi, lambda P, N: P + N * (h * .0004 + nhun * .0005 + .0006 * fbm(P, 30, 4, seed=5 + i) + .0005 * nhan_da(P, 55, 3) - .0030 * ss(.0040, .0022, d))[:, None]); paint(hi, "chi_", ch); return xong_cao(hi, LOTG, them=ss(.012, .002, W * cao) * .5)


# ------------------------------------------------------------------ day buoc: moi cot mot day det long xuong ca
DUT = {(2, 9): .56, (1, 3): .50, (3, 4): .54}          # (la, cot): day dut, con lai doan tren
def duong_day(p, k, n, den=1.):
    """Duong day o cot p (do), bac qua mep tren cua la k: tu la tren (hoac dai chan bat) xuong la k. -> (tam, phap tuyen, t)"""
    t0 = LA[k][0]; cao = dai_gay(p); d = np.array([-.0140, -.0125, -.0095, -.005, -.0008, .0030, .0090, .0125, .0140]) * (1.10 if k == NL - 1 else 1.); d[:3] = np.maximum(d[:3], -.0105 + np.arange(3) * .0012) if k == 0 else d[:3]; t = t0 + d / cao; v_tren = (t - LA[k - 1][0]) / (LA[k - 1][1] - LA[k - 1][0]) if k else 0 * t; o_tren = dem_la(np.clip(v_tren, 0, 1)) if k else 0 * t; o = np.where(d < -.001, o_tren, dem_la(np.clip((t - t0) / (LA[k][1] - LA[k][0]), 0, 1))); o[3] = (o[2] + o[4]) / 2 + .0012; no = np.array([-.0012, .0009, .0014, .0015, .0017, .0016, .0014, .0009, -.0012]); X, N = khung_gay(p, t); C = X + N * (o + no)[:, None]; A = np.concatenate([spline(C, 64), np.stack([np.interp(np.linspace(0, 8, 64), np.arange(9), q) for q in (*N.T, t)], 1)], 1); x = np.linspace(0, 63 * den, n) if n > 8 else np.array([0, .19, .45, .79, 1.]) * 63 * den; A = np.stack([np.interp(x, np.arange(64), A[:, j]) for j in range(7)], 1)
    if den < 1: A[:, :3] += A[:, 3:6] * (np.linspace(0, 1, n) ** 3 * .0022)[:, None]          # dau dut venh ra
    return A[:, :3], A[:, 3:6], A[:, 6]


def day_buoc():
    H, L = [], []
    for k in range(NL):
        for j, p in enumerate(COT):
            if k == 0 and abs(p) > 92: continue
            den = DUT.get((k, j), 1.); n = int(64 / max(ST, 1.)); C, N, _ = duong_day(p, k, n, den); T = nm(np.gradient(C, axis=0)); B = nm(np.cross(N, T)); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; q = 44; a = np.linspace(0, 2 * PI, q, False); ca, sa = np.cos(a), np.sin(a); x = np.sign(ca) * np.abs(ca) ** .5; y = np.sign(sa) * np.abs(sa) ** .8; x4 = x * 2; sh = np.abs((s[:, None] / .0034 + np.abs(x4 - np.round(x4 / 1.) * 1.)[None] * 1.1 + .5 * (np.round(x4).astype(int) % 2)[None]) % 1 - .5) * 2; tre = .0007 * math.sin(p * 3.1 + k * 2); nghieng = .0009 * math.sin(p * 1.7 + k * 5) * np.linspace(-1, 1, n)          # long xuong ca, moi day lech mot chut
            X = C[:, None] + B[:, None] * (tre + nghieng[:, None] + x[None] * .00475)[..., None] + N[:, None] * (y[None] * (.0014 - .00042 * sh * (sa > 0)))[..., None]; o = vo("d", X, None); mon(o, nho=1.6, to=5., canh=.7, khe=.8); o.data.materials.append(LUA[(j * 5 + k * 7) % 3]); H.append(o)
            C, N, t = duong_day(p, k, 5, den); T = nm(np.gradient(C, axis=0)); B = nm(np.cross(N, T)); e = np.array([-1, -.90, .90, 1.]); hh = np.array([-.0016, .0012, .0012, -.0016]); X = C[:, None] + B[:, None] * (tre + e[None] * .0054)[..., None] + N[:, None] * hh[None, :, None]; o = vo("d", X, None, kin=False); quay_mat(o, lambda P, N0=N.mean(0): P * 0 + N0); tt = np.repeat(t, 4); f0, f1 = (HE_LA[k - 1] if k else 0.), HE_LA[k]; ghi_fac(o, f0 + (f1 - f0) * ss(-.05, .05, tt - LA[k][0])); L.append(o)
    hi = join(H, "Day_h"); lo = join(L, "Day"); ghi("day", lo, hi, 1.25)


# ------------------------------------------------------------------ tai lat (fukigaeshi)
def mat_tai(s, w, bo=True):
    """Tai lat ben trai (+X): s 0 chan (mep truoc la dau) .. 1 mep ngoai, w 0 tren .. 1 duoi."""
    S_, W = np.meshgrid(s, w); L = .054; d = S_ * L; r = .0085; g0 = .003; gm = rd(122); cung = r * gm; x = np.where(d < g0, d, np.where(d < g0 + cung, g0 + r * np.sin(np.clip((d - g0) / r, 0, gm)), g0 + r * math.sin(gm) + (d - g0 - cung) * math.cos(gm))); y = np.where(d < g0, 0, np.where(d < g0 + cung, r * (1 - np.cos(np.clip((d - g0) / r, 0, gm))), r * (1 - math.cos(gm)) + (d - g0 - cung) * math.sin(gm)))          # x theo huong ra truoc, y ra ngoai
    f = ss(.25, 1, S_); Lw = .043 + .011 * f; ro = .011; e_ = np.clip((d - (L - ro)) / ro, 0, 1); cat = ro * (1 - np.sqrt(np.maximum(1 - e_ ** 2, 0))) * bo; wt = .5 + (W - .5) * (Lw - 2 * cat) / .0445 - .13 * f
    p0 = 113.; A, N = khung_gay(p0, (.015 + .335 * wt) * .124 / HG); e = khung_gay(p0 + .5, (.015 + .335 * wt) * .124 / HG)[0] - khung_gay(p0 - .5, (.015 + .335 * wt) * .124 / HG)[0]; T = nm(e); N = nm(N * (1, 1, 0)); X = A + N * (.0062 + y)[..., None] + T * x[..., None]; X[..., 2] += .004 * f * np.cos((W - .5) * PI); return X


def tai_lat():
    for s in (1, -1):
        u, w = tham_mep(.054, .004, int(90 / ST), 8), tham_mep(.043, .004, int(70 / ST), 8); X = mat_tai(u, w); Y = np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0)); Y = Y * np.sign(-Y[len(w) // 2, -12, 1]); hi = tam_giap("Tai_h", X, .0020, .0028, "tdr", ngoai=Y, cao=.55); tr = doc_mat(hi); P, N = verts(hi), normals(hi); c = mat_tai(np.array([.67]), np.array([.5]))[0, 0]; k = len(u) * len(w); U, W = np.meshgrid(u, w); U, W = (np.r_[q.ravel(), q.ravel()][:len(P)] for q in (U, W)); d = np.minimum(np.minimum(W, 1 - W) * .043, (1 - U) * .054)
        rr = np.linalg.norm(P - c, axis=1); g = np.arctan2((P - c)[:, 2], (P - c)[:, 0]); vg = ss(.0016, .0008, np.abs(rr - .0098)); nh_ = ss(.0052, .0046, rr * (np.abs(np.cos(g)) ** .66 + np.abs(np.sin(g)) ** .66) ** 1.5 * .62); em = np.maximum(vg, nh_) * tr; khac(hi, tr * (em * .0012 - .0004 * gs(d - .0062, .0006) + .0005 * fbm(P, 60, 4) + .0004 * nhan_da(P, 90, 3) * (1 - em)))          # an nho: vong + sao bon canh
        paint(hi, "vien_", ss(.0034, .0027, d)); paint(hi, "xuong_", np.full(len(P), .72 if s > 0 else .30)); paint(hi, "son_", tr * .92 * (1 - .8 * em)); ve_gi(hi, d=d, rong=.004, seed=50 + s, manh=.6); xong_cao(hi, them=tr * ss(.0030, .0012, np.abs(rr - .0128)) * .35); XL = mat_tai(np.array([0, .12, .22, .32, .44, .72, .92, 1.]), np.array([0, .33, .67, 1.])); YL = np.cross(np.gradient(XL, axis=1), np.gradient(XL, axis=0)); lo = tam_giap("Tai", XL, .0020, .0028, "", ngoai=YL * np.sign(-YL[2, 5, 1]), thap=True)
        if s < 0: hi.data.transform(Matrix.Scale(-1, 4, (1, 0, 0))); hi.data.flip_normals(); lo.data.transform(Matrix.Scale(-1, 4, (1, 0, 0))); lo.data.flip_normals()
        ghi("tai", lo, hi, 1.25, .6)


# ================================================================== 3. chom truoc (maedate): trang khuyet om vong an.   mat phang chom: x ngang, y len, h ra truoc
AL = rd(20.); OC = V(0, -.1580, 1.7745); UC, FC = V(0, math.sin(AL), math.cos(AL)), V(0, -math.cos(AL), math.sin(AL)); TLC = 1.12
def chom3(x, y, h): x, y, h = np.broadcast_arrays(np.asarray(x, float) * TLC, np.asarray(y, float) * TLC, np.asarray(h, float)); return OC + x[..., None] * V(1, 0, 0) + y[..., None] * UC + (h - x * x / (2 * .165))[..., None] * FC
def tiet_dien(nf, nb): return np.linspace(0, 1, nf), np.linspace(1, 0, nb + 2)[1:-1]
def trang(s, nf, nb, thap=False):
    """Loft trang khuyet: moi lat ngang la mot vong kin (mat truoc co song + ranh khac, mat sau phang)."""
    f1, f2 = s * rd(100.5), s * rd(84.5); O = np.stack([.066 * np.sin(f1), -.066 * np.cos(f1)], -1); I = np.stack([.0653 * np.sin(f2), .0183 - .0653 * np.cos(f2)], -1); tf, tb = tiet_dien(nf, nb); w = np.linalg.norm(O - I, axis=1)[:, None]; d = np.minimum(tf, 1 - tf)[None] * w; dn = tf[None] * w; g = np.degrees(f1)[:, None]
    h = .0010 + .0030 * ss(-.0004, .0042, d) if thap else .0008 + .0020 * np.sqrt(np.clip(d / .0026, 0, 1)) + .0011 * ss(.003, .009, d) - .0008 * gs(dn - .0042, .0006) * ss(.004, .008, w) - .0009 * gs((g / 7.5 + .5) % 1 - .5, .07) * ss(.0052, .0058, dn) * ss(.0092, .0086, dn) * ss(.012, .016, w); F = O[:, None] * (1 - tf)[None, :, None] + I[:, None] * tf[None, :, None]; B = O[:, None] * (1 - tb)[None, :, None] + I[:, None] * tb[None, :, None]; Q = np.concatenate([F, B], 1); H = np.concatenate([h, np.full((len(s), len(tb)), -.0012)], 1); return chom3(Q[..., 0], Q[..., 1], H)
RA, RI, YA = .0275, .0198, -.0215
def vong_an(n, nf, nb, thap=False):
    a = np.linspace(0, 2 * PI, n + 1); tf, tb = tiet_dien(nf, nb); r = np.r_[RA + (RI - RA) * tf, RA + (RI - RA) * tb]; d = np.minimum(tf, 1 - tf) * (RA - RI); A = a[:, None]; khac_ = gs((A / (2 * PI) * 8 + .5) % 1 - .5, .035) * ss(.0012, .0022, d)[None]; hf = .0030 + .0020 * np.sqrt(np.clip(d / .0022, 0, 1))[None] + 0 * A if not thap else .0030 + .0018 * (d > 1e-5)[None] + 0 * A; hf = hf if thap else hf - .0013 * khac_ - .0006 * gs(tf - .5, .07)[None] * (1 - khac_); H = np.concatenate([hf, np.full((n + 1, len(tb)), .0)], 1); return chom3(r[None] * np.sin(A), YA + r[None] * np.cos(A), H)
def sao(na, nr):
    """Sao bon canh lom giua vong an, mat giua noi hat tron."""
    a = np.linspace(0, 2 * PI, na, False); R = .0212 / (np.abs(np.cos(a)) ** (2 / 3.) + np.abs(np.sin(a)) ** (2 / 3.)) ** 1.5; q = np.linspace(0, 1, nr); rr = q[:, None] * R[None]; h = .0006 + .0032 * (1 - q[:, None]) ** .8 + .0022 * np.sqrt(np.maximum(1 - (rr / .0052) ** 2, 0)) - .0009 * gs(rr - .0062, .0007); h[-1] = .0004; X = chom3(rr * np.sin(a), YA + rr * np.cos(a), h); return np.concatenate([X, chom3(R * np.sin(a), YA + R * np.cos(a), np.full(na, -.0016))[None]], 0)


def chom():
    hi = [vo("Trang_h", trang(np.linspace(-.995, .995, int(420 / ST)), int(64 / ST), 6), None), vo("VongAn_h", vong_an(int(420 / ST), int(44 / ST), 6), None, nap=False), vo("Sao_h", sao(int(280 / ST), int(46 / ST)), None, nap=False)]
    def cuong(thap): z = np.array([1.7085, 1.7165, 1.7245, 1.7335]); y = np.array([-.1755, -.1815, -.1858, -.1872]) + .0110; w = np.array([.0095, .0085, .0070, .0060]); C = np.stack([0 * z, y, z], 1); C, w = (C, w) if thap else (spline(C, 60), np.interp(np.linspace(0, 3, 60), range(4), w)); a = np.linspace(0, 2 * PI, 4 if thap else 40, False) + (PI / 4 if thap else 0); ca, sa = np.cos(a), np.sin(a); e = .5; k = 1.25 if thap else 1.; return vo("Cuong", C[:, None] + np.stack([np.sign(ca) * np.abs(ca) ** e * w[:, None] * k, 0 * ca * w[:, None], 0 * ca * w[:, None]], -1) + (np.sign(sa) * np.abs(sa) ** e * .0019 * k)[None, :, None] * V(0, -.95, .3), None)
    hi.append(cuong(False)); mt = lambda P: np.where((np.einsum("ij,j->i", P - OC, FC) > -.02)[:, None], 1., 1.) * FC
    for o in hi[2:3]: quay_mat(o, mt)
    for o in hi: deform(o, lambda P, N: P + N * (.00022 * fbm(P, 130, 3) + bua(P, 110, 4) * .00018)[:, None]); paint(o, "vang_", np.ones(len(o.data.vertices))); xong_cao(o)
    sl = vo("Sao", np.stack([sao(16, 2)[0], sao(16, 46)[11], *sao(16, 2)[1:]]), None, nap=False); quay_mat(sl, mt); lo = [vo("Trang", trang(np.array([-.99, -.90, -.80, -.70, -.60, -.49, -.37, -.25, -.125, 0, .125, .25, .37, .49, .60, .70, .80, .90, .99]), 4, 0, True), None), vo("VongAn", vong_an(28, 4, 0, True), None, nap=False), sl, cuong(True)]; ghi("chom", lo, hi, 1.5)


# ================================================================== 4. quai mu: day ben tron tam tao, nut duoi cam, hai duoi
def day_ben(ten, C, r=.0032, thap=False, canh=6, doan=None, nap=True):
    """Day tet tron 4 + 4 tao dan cheo nhau (kumihimo)."""
    L = dai_duong(C); m = (doan or max(int(L / .022), 3)) + 1 if thap else max(int(L / .00042 / ST), 30); D = deu(C, m); T, N, B = frames(D)
    if thap: a = np.linspace(0, 2 * PI, canh, False); return vo(ten, D[:, None] + (N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]) * r * 1.02, None, nap=nap)
    s = np.linspace(0, L, m); n = 4; om = 2 * PI / (r * 5.6); ds = []; b = np.linspace(0, 2 * PI, 10, False)
    for ch in (1, -1):
        for i in range(n):
            f = ch * (om * s) + 2 * PI * i / n + (0 if ch > 0 else .0); er = N * np.cos(f)[:, None] + B * np.sin(f)[:, None]; et = B * np.cos(f)[:, None] - N * np.sin(f)[:, None]; R0 = r * .74 + ch * r * .17 * np.cos(n * om * s); O = D + er * R0[:, None]; d = nm(T + et * (ch * om * r * .74)[..., None] if np.ndim(ch) else T + et * (ch * om * r * .74)); q = np.cross(d, er); ds.append(vo("t", O[:, None] + er[:, None] * (np.cos(b)[None, :, None] * r * .25) + q[:, None] * (np.sin(b)[None, :, None] * r * .46), None))
    ds.append(tube("loi", D, r * .62, 8)); [bom_uv(o) if not o.data.color_attributes.get("uv_m") else None for o in ds]; [mon(o, nho=1.5, to=4., canh=.5, khe=.3) for o in ds]; o = join(ds, ten); paint(o, "ban_", np.zeros(len(o.data.vertices))); return o


def mat_khan():
    V_, F_, k = [], [], 0
    for o in load_part("khan"): P = verts(o); o.data.calc_loop_triangles(); V_ += P.tolist(); F_ += [tuple(i + k for i in t.vertices) for t in o.data.loop_triangles]; k += len(P); ten = [g.name for g in o.vertex_groups]; W = doc_trong_so(o, ten); bpy.data.objects.remove(o)
    return np.array(V_), F_, ten, W
KV, KF, KT, KW = mat_khan(); B_KHAN = BVHTree.FromPolygons(KV.tolist() + P_.tolist(), KF + [tuple(int(j) + len(KV) for j in t) for t in ON._T]); B_K = BVHTree.FromPolygons(KV.tolist(), KF)


def duong_quai():
    """Duong quai ben trai: tu trong vanh mu truoc tai, nam sat mat khan theo xuong ham, gap nhau duoi cam."""
    C = deu([(.1010, -.034, 1.7015), (.0965, -.040, 1.686), (.0925, -.046, 1.664), (.087, -.057, 1.636), (.078, -.075, 1.606), (.060, -.099, 1.579), (.034, -.122, 1.560), (.010, -.134, 1.553), (.0, -.135, 1.552)], 48); ra = .0034
    for lan in range(8):
        for i in range(1, 48):
            p = C[i]; c = V(0, -.02, min(p[2] + .01, 1.66)); d = p - c; l = np.linalg.norm(d); d = d / l; h = B_KHAN.ray_cast(Vector(c + d * .30), Vector(-d), .30)
            if h[0] is not None: t = .30 - h[3] + ra; sat = ss(1.682, 1.664, p[2]); C[i] = c + d * (max(l, t) * (1 - sat) + t * sat)
        if lan < 7: C[1:-1] = .5 * C[1:-1] + .25 * (C[2:] + C[:-2]); C[-1, 0] = 0
    return C


def quai():
    C = duong_quai(); K = C[-1] + V(0, -.0014, -.0010); lo, hi = [], []; Cn = C.copy(); Cn[-1] = C[-1] + V(.0015, 0, 0)
    for s in (1, -1): D = Cn * (s, 1, 1); D = D if s > 0 else duong_phai(D); hi.append(day_ben("q", D)); lo.append(ghi_fac(day_ben("q", D, thap=True, doan=11, nap=False), 2.))
    a = np.linspace(0, 2 * PI, 80); tr = np.stack([np.sin(a) + 2 * np.sin(2 * a), np.cos(a) - 2 * np.cos(2 * a), -np.sin(3 * a)], 1) * (.0032, .0027, .0032); hi.append(day_ben("nut", K + tr[:, [0, 2, 1]] * (1, .9, 1), .0029)); lo.append(ghi_fac(ellipsoid("nut", K, (.0114, .0060, .0100), seg=10), 3.)); kiem_uv(lo[-1])
    for s, dx, dz in ((1, .011, .032), (-1, .014, .026)):          # hai duoi nut ngan, nam tren mat khan
        D = np.stack([K + V(s * .003, -.001, -.005), K + V(s * dx * .7, -.002, -.013), K + V(s * dx, -.001, -.022), K + V(s * dx * .94, 0, -dz)]); D = deu(D, 24); y = D[:, 1].copy()
        for i in range(24): h = B_KHAN.ray_cast(Vector((D[i, 0], -.40, D[i, 2])), Vector((0, 1, 0)), .40); y[i] = -.40 + h[3] - .0038 if h[0] is not None else y[i]
        D[:, 1] = np.where(np.arange(24) < 4, np.minimum(y, D[:, 1]), y); D[:, 1] = np.minimum(VL._mem(D[:, 1:2], 10)[:, 0], y + .0012); hi.append(day_ben("d", D, .0028)); lo.append(ghi_fac(day_ben("d", D, .0028, thap=True, doan=3), 2.)); e = D[-1] + V(s * .0005, 0, -.013); g = B_KHAN.ray_cast(Vector((e[0], -.40, e[2])), Vector((0, 1, 0)), .40); e[1] = -.40 + g[3] - .0042 if g[0] is not None else e[1]; h = nm(e - D[-1]); hi.append(dau_tua("t", D[-1], h, .0036, .012, mat=QUAI, seed=s + 2)); lo.append(ghi_fac(dau_tua("t", D[-1], h, .0036, .012, thap=True), 2.))
    for o in hi:
        if not o.data.materials: o.data.materials.append(QUAI)
    ghi("quai", lo, hi, 1.35)


def duong_phai(D):
    """Ben phai khan khong doi xung: ep lai cho nam sat mat khan."""
    D = D.copy()
    for lan in range(5):
        for i in range(1, len(D) - 1):
            p = D[i]; c = V(0, -.02, min(p[2] + .01, 1.66)); d = p - c; l = np.linalg.norm(d); d = d / l; h = B_KHAN.ray_cast(Vector(c + d * .30), Vector(-d), .30)
            if h[0] is not None: t = .30 - h[3] + .0034; sat = ss(1.682, 1.664, p[2]); D[i] = c + d * (max(l, t) * (1 - sat) + t * sat)
        if lan < 4: D[1:-1] = .5 * D[1:-1] + .25 * (D[2:] + D[:-2])
    return D


def kiem_uv(o):
    if not o.data.uv_layers: unwrap(o, 66)
    return o


# ================================================================== trong so
WS, WC = float(arg("ws", .55)), float(arg("wc", .40))
TEN_W = ["head", "neck_01", "neck_02", "spine_05", "clavicle_l", "clavicle_r"]
def trong_so_mu(o):
    """Theo thuoc tinh fac_ (xem ghi_fac). Che gay: fac x (giua gay WS spine_05, hai ben sat mat WC xuong don); quai: dung trong so cua mat khan gan nhat."""
    f = np.empty(len(o.data.vertices), np.float32); o.data.attributes["fac_"].data.foreach_get("value", f); P = verts(o); p = np.degrees(np.arctan2(P[:, 0], P[:, 1] - YC)); g = np.where((f >= 0) & (f <= 1.01), f, 0); sp = WS * ss(110, 60, np.abs(p)) * g; cl = WC * ss(50, 90, np.abs(p)) * g; W = np.zeros((len(P), 6)); W[:, 3] = sp; W[:, 4] = cl * (p > 0); W[:, 5] = cl * (p < 0); W[:, 0] = 1 - W.sum(1); nut = f > 2.5; q_ = P[nut].mean(0) if nut.any() else None; idx = [TEN_W.index(n) if n in TEN_W else -1 for n in KT]
    for i in np.nonzero(f > 1.5)[0]:
        x = q_ if nut[i] else P[i]; c, _, k, _ = B_K.find_nearest(Vector(x)); a, b, d = KV[list(KF[k])]; M = np.stack([a - d, b - d], 1); s, t = np.linalg.lstsq(M, np.array(c) - d, rcond=None)[0]; w = np.clip([s, t, 1 - s - t], 0, 1) @ KW[list(KF[k])]; z = np.zeros(6)
        for j, v in zip(idx, w): z[j if j >= 0 else 0] += v
        k_ = ss(1.690, 1.668, x[2]); W[i] = z / z.sum() * k_ + np.eye(6)[0] * (1 - k_)
    ghi_trong_so(o, TEN_W, W); return o


if "trongso" in AR: CHI = "khong"
MON = dict(bat=bat, tehen=tehen, dai=dai_chan, tran=tam_tran, luoi=luoi_trai, long=long_mu, gay=che_gay, day=day_buoc, tai=tai_lat, chom=chom, quai=quai)
for k, f in MON.items():
    if lam(k): f(); bao(k)
print({k: (sum(map(tris, v[0])), sum(map(tris, v[1]))) for k, v in KHOI.items()}, "tong thap", 0 if "trongso" in AR else sum(tris(o) for v in KHOI.values() for o in v[0]))


def chup_mu(ten, ds, the="goc", goc=("f", "q", "s", "b", "u"), px=800):
    G = dict(f=((0, -1, .02), .42), q=((-.75, -1, .18), .42), s=((1, -.05, .04), .42), b=((.35, 1, .12), .46), u=((-.35, -1, -.75), .42), t=((-.3, -1, 1.2), .42)); R = []
    for g in goc: d, w = G[g]; R.append(shoot("mu_%s_%s" % (ten, g), center=(0, -.02, 1.69), width=w, dir=d, the=the, px=px, theo="head"))
    return R


# ================================================================== nuong, gop, luu
def nuong_nhom(ten, nhom, size, cage, cach=2.5, margin=.003, ao=48):
    """nhom: [(thap, [cao], ti le UV, ti le mat trong)]: moi nhom dat cach xa nhau khi nuong, chung mot tam anh -> mot vat."""
    L, H, k0 = [], [], 0
    for i, (lo, hi, k, tg) in enumerate(nhom):
        for o, kk, tt_ in zip(lo, k, tg):
            me = o.data; nl = len(me.loops); u = np.empty(nl * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2).astype(float); st, tt, a3 = np.empty(len(me.polygons), np.int32), np.empty(len(me.polygons), np.int32), np.empty(len(me.polygons), np.float32); [me.polygons.foreach_get(n, x) for n, x in (("loop_start", st), ("loop_total", tt), ("area", a3))]; vi = np.empty(nl, np.int32); me.loops.foreach_get("vertex_index", vi)
            f = np.repeat(np.arange(len(st)), tt); nx = np.arange(nl) + 1; nx[st + tt - 1] = st; ua = np.abs(np.bincount(f, u[:, 0] * u[nx, 1] - u[nx, 0] * u[:, 1])) / 2; u = u * math.sqrt(a3.sum() / max(ua.sum(), 1e-12)) * kk; a = me.color_attributes.get("mat_")
            if a: c = np.empty(len(me.vertices) * 4, np.float32); a.data.foreach_get("color", c); w = np.bincount(f, c[::4][vi] < .5) == tt; u[w[f]] *= tt_
            me.uv_layers.active.data.foreach_set("uv", u.astype(np.float32).ravel()); me.uv_layers.active.name = "UVMap"; x = me.attributes.new("lech_", "FLOAT", "POINT"); x.data.foreach_set("value", np.full(len(me.vertices), i * cach, np.float32)); deform(o, lambda P, N: P + (i * cach, 0, 0)); L.append(o)
        for o in hi: o.location.x += i * cach; H.append(o)
    lo = join(L, ten); bpy.context.view_layer.update(); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=margin, rotate=True); bpy.ops.object.mode_set(mode="OBJECT"); bake(lo, H, ten.split("_")[-1], size, cage, ao=ao)
    x = np.empty(len(lo.data.vertices), np.float32); lo.data.attributes["lech_"].data.foreach_get("value", x); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); lo.data.attributes.remove(lo.data.attributes["lech_"]); [bpy.data.objects.remove(o) for o in H]; bpy.context.view_layer.update(); return lo


def dat_the_luoi(o, the):
    """Dinh cua vat o tu the `the` (tron tuyen tinh nhu trong game)."""
    G = giai(THE[the]); ten = [g.name for g in o.vertex_groups]; W = doc_trong_so(o, ten); P = verts(o); Q = np.zeros_like(P)
    for j, n in enumerate(ten): R, p = G[n]; Q += W[:, j:j + 1] * ((P - GOC[n]) @ R.T + p)
    return Q


def than_the(the):
    G = giai(THE[the]); Q = np.zeros_like(P_)
    for j, n in enumerate(ON._TEN): R, p = G[n]; Q += ON._W[:, j:j + 1] * ((P_ - GOC[n]) @ R.T + p)
    return Q


DO_THE = ("goc", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay")


def kiem_mu(lo):
    """Khoang ho giua dau (the goc) va long mu; che gay co cam vao nguoi o tu the nao khong."""
    P = verts(lo); z = P[:, 2]; dau = (P_[:, 2] > 1.66) & (np.abs(P_[:, 0]) < .1); t = KDTree(len(P)); [t.insert(p, i) for i, p in enumerate(P)]; t.balance(); print("  dau cach mu it nhat %.1f mm" % (1000 * min(t.find(p)[2] for p in P_[dau])))
    q = np.nonzero((z < 1.66) & (np.hypot(P[:, 0], P[:, 1] - YC) > .118) & (P[:, 1] > -.09))[0]
    for t in DO_THE:
        Q, L = than_the(t), dat_the_luoi(lo, t); B = BVHTree.FromPolygons(Q.tolist(), [f for f in ON._T.tolist() if P_[f, 2].max() < 1.535]); m = []
        for p in L[q]: c, n, _, d = B.find_nearest(Vector(p)); m.append(d if (Vector(p) - c).dot(n) > 0 else -d)
        m = np.array(m); i = q[m.argmin()]; print("  %-9s che gay cach nguoi %.1f mm (o %s), %d dinh gan hon 2 cm" % (t, m.min() * 1000, P[i].round(3), (m < .02).sum()))


for v in KHOI.values():
    for o in v[0]:
        if not o.data.attributes.get("fac_"): ghi_fac(o, -1.)
if CAO:
    for k, v in KHOI.items():
        for o in v[1]: rigid(o, "head")
        for o in v[0]: bpy.data.objects.remove(o)
    bpy.context.view_layer.update(); nguoi(); load_part("khan"); chup_mu("cao", None, goc=arg("goc", "f,q,s,b,u").split(",")); sys.exit(0)


if "trongso" in AR:          # chi tinh lai trong so tren ban da nuong (can thuoc tinh fac_ luu san)
    lo = load_part("mu")[0]; trong_so_mu(lo); kiem_mu(lo); finish("mu", [lo], 9000); sys.exit(0)
nhom = []
for k, v in KHOI.items():
    for o in v[0]: trong_so_mu(o)
    nhom.append((v[0], v[1], v[2], v[3]))
lo = nuong_nhom("SAM_mu", nhom, CO, .005, ao=32 if CO > 1024 else 20); kiem_mu(lo); finish("mu", [lo], 9000)
