"""Hai canh tay samurai: ong tay ao do rong nhun nep (mo phong vai that), kote boc cang tay (vai cham, luoi vong, chin nan sat son den), op khuyu tron hinh gio xoay treo bang day xanh, hai day det do bac that nut, tam che mu ban tay (tekko) son den vien sat mon (khong vang) co khuyen deo ngon giua, gang da toi du nam ngon.
Dung ben TRAI o the goc, nuong mot lan roi soi guong sang phai (chung mot o UV). Gang lay dung luoi ban tay cua nguoi (day ra 1.4 - 2.6 mm) nen trong so, the nam kiem va nam khien giu nguyen; luc nuong cac ngon duoc xoe ra cho khoi an nham, nuong xong tra ve cho cu.
Ong tay: mieng vai lay trong so cua ao trong (parts/giap.blend, sua giap thi chay lai 'trongso'); ben phai giua bap tay pha nhe (.15) xuong xoan upperarm_twist_01_r.
Chay:  python chay.py bo_phan/tay.py                         nuong 2048, luu parts/tay.blend
       python chay.py bo_phan/tay.py cao [chup=ca,khuyu]     chi chup ban cao o the goc, khong nuong
       python chay.py bo_phan/tay.py nuong=512 thu           nuong thu vao tex/tay_thu_*, khong luu parts/
       python chay.py bo_phan/tay.py xem chup=tq@sam_thu     chup lai tu parts/tay.blend, khong dung gi
       python chay.py bo_phan/tay.py trongso                 dung lai ban thap, chi thay trong so trong parts/tay.blend (khong nuong)
       them: mophong (tinh lai vai), chi=ao,kote,khuyu,day,tekko,gang, chup=tq@sam_thu,tay_r@gio_cao..., nguoi (chup cung nguoi dat xam), bo=sode,giap (chup cung bo phan khac)"""
import sys; sys.argv += [] if "--" in sys.argv else ["--"]
from om_nguoi import *; from vat_lieu import *; import om_nguoi as ON, vat_lieu as VL, bo_dung as BD
from bo_phan.lamen import son, chi, vang, day_lua, dai_buoc, day_det, nuong_bo, uv_met
from bo_phan.lamen import _vl as chung
from bo_phan.do_cu import *
AR = sys.argv[sys.argv.index("--") + 1:]; arg = lambda k, d=None: next((a.split("=", 1)[1] for a in AR if a.startswith(k + "=")), d); bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)
CAO_, THU, XEM, CO, CHI, CHUP = "cao" in AR, "thu" in AR, "xem" in AR, int(arg("nuong", 2048)), arg("chi"), [c for c in arg("chup", "").split(",") if c]
lam = lambda k: not XEM and (not CHI or k in CHI.split(","))
reset(); PI = np.pi; _T, _W, _TEN, _F = ON._T, ON._W, ON._TEN, ON._F; _mem, _lang, _o = VL._mem, VL._lang, VL._o; gs = lambda x, w: np.exp(-(np.asarray(x, float) / w) ** 2)
TU_THE = ("goc", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay")


# ================================================================== 1. khuon canh tay trai: truc, khung ngang, ban kinh da
J, E, H = (GOC[k + "_l"] for k in ("upperarm", "lowerarm", "hand")); a_, f_ = don(E - J), don(H - E); LT, LC = np.linalg.norm(E - J), np.linalg.norm(H - E); b_ = don(a_ - f_)          # b_: huong mom khuyu (ra sau, hoi xuong)
n_ = V(.82, 0, .576); n_ = don(n_ - a_ * (n_ @ a_))          # goc 0 cua canh tay tren: ra ngoai va len
_top = np.array(_TEN)[ON._top]; _tay = np.array([t.startswith(("upperarm", "lowerarm", "hand")) and t.endswith("_l") for t in _top]); _vaiv = np.array([t.startswith(("upperarm", "lowerarm", "hand", "clavicle")) and t.endswith("_l") for t in _top])
B_TAY = BVHTree.FromPolygons(P_.tolist(), [t for t in _T.tolist() if sum(_vaiv[v] for v in t) >= 2])


def truc(w):
    """w (met) doc canh tay tinh tu khop vai -> tam, tiep tuyen, huong goc 0, huong goc 90 (truoc). Khung nghieng deu qua khuyu."""
    w = np.atleast_1d(np.asarray(w, float)); k = ss(-.055, .055, w - LT)[:, None]; T = nm(a_ * (1 - k) + f_ * k); C = np.where(w[:, None] < LT, J + a_ * w[:, None], E + f_ * (w[:, None] - LT)); O = nm(n_ - T * (T @ n_)[:, None]); F = np.cross(T, O); F = F * np.sign(-(F @ V(0, 1, 0)).sum() or 1.); return C, T, O, F


def do_da(C, O, F, n=72, xa=.15):
    """Ban kinh da (m, n) quanh cac tam C theo khung (O, F)."""
    g = np.arange(n) / n * 2 * PI; R = np.full((len(C), n), np.nan)
    for i in range(len(C)):
        for j in range(n):
            d = O[i] * math.cos(g[j]) + F[i] * math.sin(g[j]); h = B_TAY.ray_cast(Vector(C[i] + d * xa), Vector(-d), xa); R[i, j] = xa - h[3] if h[0] is not None else np.nan
        k = ~np.isnan(R[i]); R[i] = np.interp(np.arange(n), np.nonzero(k)[0], R[i, k], period=n)
    return R


def tab(R, x0, dx, x, g):
    """Doc bang R (m hang cach dx tu x0, n goc) tai x (met), goc g (rad)."""
    x, g = np.broadcast_arrays(np.asarray(x, float), np.asarray(g, float)); u = np.clip((x - x0) / dx, 0, len(R) - 1.001); v = (g / (2 * PI) % 1) * R.shape[1]; i, j = u.astype(int), np.floor(v).astype(int); u, v = u - i, v - j; j0, j1 = j % R.shape[1], (j + 1) % R.shape[1]; return (R[i, j0] * (1 - v) + R[i, j1] * v) * (1 - u) + (R[i + 1, j0] * (1 - v) + R[i + 1, j1] * v) * u


def thap_tan(R, k=2):
    """Chi giu cac song dai quanh vong (bac <= k): tiet dien tron trinh."""
    Q = np.fft.rfft(R, axis=1); Q[:, k + 1:] = 0; return np.fft.irfft(Q, R.shape[1], axis=1)


WA = np.arange(.060, LT + .075, .005); _C, _T_, _O, _Fr = truc(WA); RA = do_da(_C, _O, _Fr); RA = _mem(RA, 2); rb = lambda w, g: tab(RA, WA[0], .005, w, g)
fb = don(b_ - f_ * (f_ @ b_)); lat = np.cross(f_, fb); YK = np.arange(.015, LC + .012, .006); RK = do_da(E + f_ * YK[:, None], np.tile(fb, (len(YK), 1)), np.tile(lat, (len(YK), 1)))          # cang tay: goc 0 = phia mom khuyu, goc pi = phia nep gap
_rk = _mem(thap_tan(np.maximum(RK, _mem(thap_tan(RK, 4), 1)), 2), 6); _rk = _rk + np.maximum((RK - _rk).max(1), 0)[:, None] * .6


def r_kote(y, g):
    """Ban kinh mat vai cua kote tai y met duoi khuyu."""
    return tab(_rk, YK[0], .006, y, g) + np.interp(y, [.02, .05, .12, .20, .264], [.0145, .0105, .0082, .0074, .0100])


def S_k(y, g, h=0.): r = r_kote(y, g) + h; y, g, r = np.broadcast_arrays(np.asarray(y, float), np.asarray(g, float), r); return E + f_ * y[..., None] + (fb * np.cos(g)[..., None] + lat * np.sin(g)[..., None]) * r[..., None]
Y_TREN = lambda g: .030 + .020 * (.5 - .5 * np.cos(np.asarray(g, float))); Y_DUOI = LC * SAM["tay"]["kote_den"]          # mep tren vat: phia nep gap thap hon de gap khuyu
CAO, THAP = {}, {}


def them(k, hi, lo, w):
    """hi: danh sach ban cao, lo: ban thap, w: ten xuong hoac ham(o)."""
    CAO.setdefault(k, []).extend(hi if isinstance(hi, (list, tuple)) else [hi])
    if lo is not None: (rigid(lo, w) if isinstance(w, str) else w(lo)); THAP.setdefault(k, []).append(lo)


# ================================================================== 2. vat lieu
M = {}
def vl(k):
    if k not in M: M[k] = dict(ao=lambda: vai_do("AoDoTay"), cham=lambda: VL._vai("VaiChamTay", "#0D131C", "#1E2938", "#3D4B5C", 0, .0013, .6, .50, 0., None, .5, nhat=.34, chi=("#6F7F86", "#B9C4C4")), vien=lambda: VL._vai("VaiVienTay", "#111C2C", "#29415F", "#5A7690", 1, .0011, .6, .28, 0., None, .5, nhat=.42, chi=("#8B9AA0", "#CBD2CC")),
        xich=lambda: VL.xich("XichTay", o=.0062, gi=.45, ban=.30, sang=.72), son=lambda: son_cu("SonTay", .65), sat=lambda: sat_cu("SatTay"), gang=lambda: da("DaGangTay", ("#14110F", "#332A26", "#5E5046"), mon_=.34, ban=.20, k=.30), gang2=lambda: da("DaLongTay", ("#1A1410", "#443429", "#75604E"), mon_=.55, ban=.20, k=.32), xanh=lambda: chung(chi, "#2B465F", "#4C7088"), dayxam=lambda: day_lua("#7D7668", "DayXamTay"), daydo=lambda: day_lua("#74302B", "DayDoTay"))[k]()
    return M[k]


# ================================================================== 3. ong tay ao: kho vai dai hon canh tay, mo phong cho tu nhun nep
NC, N0, N1 = 52, 7, 40; WV, WG, WC = .074, LT + .036, LT + .062; GO = np.arange(NC) / NC * 2 * PI + math.radians(200)          # luoi vai CO Y tho (o ~1 cm): vai chi gap duoc thanh nep to 3-4 cm nhu vai bong day, roi moi noi suy min. cot 0 = duong may o mat trong / sau; WG: tu day tro xuong nam trong kote (ghim)
GX = {}          # mat dung chung giua cac mon: mat ong tay, luoi gang
TEP_MP = os.path.join(TEX, "tay_mophong.npz")


def vong_vai(g, d=.0078):
    """Vong nach: nam sat ao trong (bo phan giap), cheo qua dinh vai xuong duoi nach."""
    c = V(.158, .029, 1.424); o0 = don(V(-.12, 0, 1)); F = V(0, -1, 0); P = c + o0 * (np.cos(g) * np.where(np.cos(g) > 0, .093, .076))[:, None] + F * (np.sin(g) * .088)[:, None]
    for i, p in enumerate(P): q, n, _, _ = BVH.find_nearest(Vector(p)); P[i] = np.array(q) + np.array(n) * d
    for _ in range(3): P = .5 * P + .25 * (np.roll(P, 1, 0) + np.roll(P, -1, 0))
    return ra_ngoai(P, d)


def du_rong(w): return np.interp(w, [.06, .12, .20, LT - .02, LT + .012, LT + .030, LT + .05], [.0165, .021, .025, .029, .021, .0066, .0052])
def kho_ao():
    """(luoi dau, luoi kho vai phang) cua ong tay: N0 hang om vai, N1 hang xep nep doc canh tay."""
    g = GO; R0 = vong_vai(g); w = np.linspace(WV, WC, N1); C, T, O, F = truc(w); G, W = np.meshgrid(g, w); U = np.stack([np.cos(G) * 1.1, np.sin(G) * 1.1, W * 11], -1); BN = float(arg('buoc', .042)); t = ss(WV - .01, WV + .10, W) * ss(WG - .004, WG - .03, W)
    f = W / BN + .40 * np.sin(G * 1 + 1.) + .9 * perlin(U); q = 2 * PI * f; nep = (np.sin(q) + .25 * np.sin(2 * q + 1)) * (.0075 + .0055 * perlin(U * .8 + 3)) * t
    r = rb(W, G); r = .45 * r + .55 * thap_tan(r, 2); r = np.maximum(r + du_rong(W) + nep, rb(W, G) + .0045) + .0016 * np.sin(13 * G) * ss(WG - .035, WG - .008, W); X1 = C[:, None] + (O[:, None] * np.cos(G)[..., None] + F[:, None] * np.sin(G)[..., None]) * r[..., None]
    k = np.linspace(0, 1, N0 + 1)[:-1, None, None]; X0 = R0 * (1 - k) + X1[0] * k; bung = np.sin(k * PI) * .010; X0 = X0 + (O[0] * np.cos(g)[:, None] + F[0] * np.sin(g)[:, None])[None] * bung; S = X0.shape; X0 = np.concatenate([X0[:1], ra_ngoai(X0[1:].reshape(-1, 3), .0095).reshape(S[0] - 1, NC, 3)]); X = np.concatenate([X0, X1])
    dai = 1 + float(arg('du', .30)) * ss(WV - .03, WV + .12, w) * ss(WG, WG - .02, w); L = np.r_[0, np.cumsum(np.diff(w) * .5 * (dai[1:] + dai[:-1]))]; r1 = (thap_tan(rb(W, G), 0) + np.interp(w, [WV, .13, LT, WG, WC], [.017, .024, .030, .020, .010])[:, None]); K1 = J + a_ * (WV + L)[:, None, None] + (O[0] * np.cos(G)[..., None] + F[0] * np.sin(G)[..., None]) * r1[..., None]; K1[0] = X1[0]; return X, np.concatenate([X0, K1])


def mo_phong():
    X, K = kho_ao(); s = bpy.context.scene; m, n = X.shape[:2]; Fq, _, _ = _o(m, n, True)
    k = np.nonzero((P_[:, 0] > .03) & (P_[:, 2] > .95) & (P_[:, 2] < 1.60))[0]; v = np.full(len(P_), -1); v[k] = np.arange(len(k)); fq = [v[f].tolist() for f in _F if (v[f] >= 0).all()]; co = mesh("_va", P_[k], fq); co.modifiers.new("va", "COLLISION"); co.collision.thickness_outer = .0045; co.collision.thickness_inner = .02; co.collision.cloth_friction = 14.; co.collision.damping = .6
    o = luoi("_vai", X.reshape(-1, 3), Fq); o.shape_key_add(name="goc"); q = o.shape_key_add(name="kho"); q.data.foreach_set("co", K.astype(np.float32).ravel()); q.value = 0
    gh = np.r_[0:2 * n, (N0 + int((np.linspace(WV, WC, N1) < WG).sum())) * n:m * n]; g = o.vertex_groups.new(name="ghim"); g.add(gh.tolist(), 1., "REPLACE"); md = o.modifiers.new("vai", "CLOTH"); c = md.settings; c.rest_shape_key = q; c.quality = int(arg("cl", 9)); c.mass = .22; c.air_damping = 1.; c.tension_stiffness = 26; c.compression_stiffness = float(arg("nen", 30)); c.shear_stiffness = 4; c.bending_stiffness = float(arg("uon", 9)); c.tension_damping = c.compression_damping = 12; c.shear_damping = 8; c.bending_damping = .8; c.vertex_group_mass = "ghim"; c.use_pressure = True; c.uniform_pressure_force = float(arg("apsuat", .5))
    cs = md.collision_settings; cs.collision_quality = 3; cs.distance_min = .0035; cs.use_self_collision = True; cs.self_distance_min = .004; cs.self_friction = 6; het = int(arg("khung", 75)); md.point_cache.frame_start, md.point_cache.frame_end = 1, het
    for f in range(1, het + 1):
        s.frame_set(f)
        if f % 15 == 0: bao("mo phong", f)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); Y = np.empty(m * n * 3, np.float32); e.data.vertices.foreach_get("co", Y); Y = Y.reshape(m, n, 3).astype(float); s.frame_set(1); bpy.data.objects.remove(o); bpy.data.objects.remove(co); bpy.context.view_layer.update(); print("  vai lech khoi luoi dau: tb %.1f mm, max %.1f mm" % (1000 * np.linalg.norm(Y - X, axis=-1).mean(), 1000 * np.linalg.norm(Y - X, axis=-1).max())); np.savez_compressed(TEP_MP, X=Y.astype(np.float32)); return Y


def day_luoi(X, km, kn):
    """Noi suy luoi (m, n kin, 3) day len km x kn lan."""
    m, n = X.shape[:2]; A = spline(X.reshape(m, -1), km * (m - 1) + 1).reshape(-1, n, X.shape[2]).transpose(1, 0, 2); A = np.concatenate([A[-3:], A, A[:3]]); q = len(A); B = spline(A.reshape(q, -1), kn * (q - 1) + 1)[3 * kn:(3 + n) * kn]; return B.reshape(n * kn, -1, X.shape[2]).transpose(1, 0, 2)


def phap_luoi(X):
    """Phap tuyen ngoai cua luoi kin theo truc 1."""
    Y = np.concatenate([X[:, -1:], X, X[:, :1]], 1); N = np.cross(np.gradient(Y, axis=0), np.gradient(Y, axis=1))[:, 1:-1]; N = nm(N); return N * np.sign((N * (X - X.mean(1, keepdims=True))).sum())


def mem2(X, n):
    """Lam mem luoi (m, n kin, ...) n lan, giu hai hang dau mut."""
    for _ in range(n): X = .5 * X + .25 * (np.roll(X, 1, 1) + np.roll(X, -1, 1)); Y = X.copy(); Y[1:-1] = .5 * X[1:-1] + .25 * (X[2:] + X[:-2]); X = Y
    return X


def trong_so_da(P, w, mem=0, luoi_=None):
    """Trong so lay tu da gan nhat: gan vai lay ca than (an khop ao trong), xuong duoi chi lay canh tay. w: vi tri doc tay (met)."""
    W = np.empty((len(P), len(_TEN))); k = ss(.085, .035, w)
    def tai(B, p, T): q, _, f, _ = B.find_nearest(Vector(p)); a, b, c = P_[T[f]]; s, t = np.linalg.lstsq(np.stack([a - c, b - c], 1), np.array(q) - c, rcond=None)[0]; return np.clip([s, t, 1 - s - t], 0, 1) @ _W[T[f]]
    for i, p in enumerate(P): W[i] = k[i] * tai(BVH, p, _T) if k[i] > 0 else 0; W[i] += (1 - k[i]) * tai(B_TAY, p, T_TAY) if k[i] < 1 else 0
    W = W / W.sum(1, keepdims=True)
    if luoi_: m, n = luoi_; A = W.reshape(m, n, -1); A = mem2(A, mem); A[0] = A[1]; W = A.reshape(m * n, -1)          # hang mep gap vao di cung hang ke, khong bi keo nhon
    return W
T_TAY = np.array([t for t in _T.tolist() if sum(_vaiv[v] for v in t) >= 2])


f_xoan = lambda u: .15 * ss(1.05, .70, u) * ss(.35, .70, u)          # phan trong so upperarm_r tra cho xuong xoan. Hai xuong nay lech nhau toi 150 do luc gio kiem qua dau: tra nhieu (.8) thi ong tay bi that con 1/3 o giua bap tay; .15 thi con .71 ma goc duoi sode khong dam vao

def lam_ao():
    X = np.load(TEP_MP)["X"].astype(float) if os.path.exists(TEP_MP) and "mophong" not in AR else mo_phong(); m, n = X.shape[:2]
    X = .45 * X + .55 * mem2(X, 1); w = np.r_[np.linspace(0, WV, N0 + 1)[:-1], np.linspace(WV, WC, N1)]; C, T, O, F = truc(w); D = X - C[:, None]; dc = (D * T[:, None]).sum(-1); Q = D - dc[..., None] * T[:, None]; r = np.linalg.norm(Q, axis=-1)          # duoi sode: ep bot mat ngoai cho tam che vai co cho nam
    g = np.arctan2((Q * F[:, None]).sum(-1), (Q * O[:, None]).sum(-1)); tr = np.interp(w, [0, .05, .10, .16, .22, .26], [.0735, .0725, .0680, .0655, .0670, .085])[:, None]; tran = np.where(np.abs(g) < 1.6, tr + .030 * ss(.9, 1.6, np.abs(g)), .2); r2 = np.where(r > tran - .006, tran - .006 + .006 * np.tanh((r - tran + .006) / .006), r); X = X + Q * ((r2 - r) / r)[..., None] * ss(.01, .04, w)[:, None, None]
    k = w < .13; d_ = float(arg('ho', .0115)); nach = ss(1.15, .65, np.abs((GO + PI) % (2 * PI) - PI - PI * np.sign((GO + PI) % (2 * PI) - PI)))[:, None]; Y = X[k]; Y = Y * nach + ra_ngoai(Y, d_) * (1 - nach); Y = mem2(Y, 1); Y = Y * nach + ra_ngoai(Y, d_) * (1 - nach); M_ = mem2(Y, 14); M_[0] = Y[0]; M_[-3:] = Y[-3:]; X[k] = Y * (1 - nach) + M_ * nach          # phu ra ngoai ong tay cut cua ao trong (bo phan giap, cach da ~6 mm)
    y_ = (X - E) @ f_; D = X - E - y_[..., None] * f_; g = np.arctan2(D @ lat, D @ fb); ng = ss(-.004, .002, np.linalg.norm(D, axis=-1) - r_kote(y_, g)); X = X - (np.maximum(y_ - Y_TREN(g) + .0015, 0) * ng * .9 * (w < WG + .01)[:, None])[..., None] * f_          # vai tran ra ngoai mieng kote: day len tren mieng
    KM, KN = 9, 8; D2 = day_luoi(X, KM, KN); m2, n2 = D2.shape[:2]; N2 = phap_luoi(mem2(D2, 2)); nn = ((D2 - mem2(D2, 60)) * phap_luoi(mem2(D2, 30))).sum(-1)
    w2 = np.interp(np.arange(m2) / KM, np.arange(m), w)[:, None]; u2 = np.arange(n2) / n2; cv = .47; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D2, axis=0), axis=-1).mean(1))][:, None]; um = np.broadcast_to(u2 * cv, (m2, n2)); vm = np.broadcast_to(L, (m2, n2)); may = np.minimum(um, cv - um) * np.where(um < cv / 2, 1, -1)
    kh, c1 = khau(np.abs(may) - .0045, vm, .0058, .6, .0008); k0, c0 = khau(vm - .0065, um, .0060, .6, .0008); tren_ = L[-1, 0] - vm; P3 = D2.reshape(-1, 3)
    h = .0010 * gs(may, .0034) - .0009 * gs(may, .0007) + .0006 * kh + .0005 * k0 * (vm < .02) + .0010 * ss(.0085, .0070, vm); h = h + .0012 * fbm(P3 * (1, 1, 1.5), 42, 3, seed=5).reshape(m2, n2) + .0005 * fbm(P3, 120, 3, seed=8).reshape(m2, n2) + .0018 * nep_nhun(um.ravel(), tren_.ravel() - .020, 70, .030, 3).reshape(m2, n2) * ss(.055, .03, tren_) + .0011 * nep_nhun(um.ravel(), vm.ravel() - .010, 46, .040, 5).reshape(m2, n2)
    GX["mat_ao"] = [BVHTree.FromPolygons(D2.reshape(-1, 3).tolist(), _o(m2, n2, True)[0].tolist())]; hi = vo("Ao_high", D2 + N2 * h[..., None], None, nap=False, uvm=False); ve_uv(hi, um.ravel(), vm.ravel(), lap=cv); paint(hi, "chi_", np.maximum(c1, c0 * (vm < .02)).ravel()); ve_nep(hi, (nn / .0055).clip(-1.4, 1.1).ravel()); mon(hi, to=7., them=(.75 * ss(.022, .004, tren_)).ravel()); son_vai(hi); hi.data.materials.append(vl("ao"))
    im = np.unique([int(np.abs(w2[:, 0] - x).argmin()) for x in np.r_[np.linspace(0, WV, 7), np.linspace(WV, WG - .004, 17), WC - .008]]); jn = np.round(np.arange(20) / 20 * n2).astype(int); G = (D2 + N2 * .0004)[im][:, jn]; w_ = w2[im, 0]
    vao = G[:1] - N2[im[:1]][:, jn] * .0050 + (G[:1] - G[1:2]) * .25; G = np.concatenate([vao, G]); w_ = np.r_[0, w_]; GX["mat_ao"].append(BVHTree.FromPolygons(G.reshape(-1, 3).tolist(), _o(len(G), 20, True)[0].tolist())); lo = vo("Ao", G, None, nap=False); W = trong_so_da(G.reshape(-1, 3), np.repeat(w_, 20), 2, (len(G), 20)); GX.update(w_ao=w_, W_ao=W, G_ao=G); them("ao", hi, lo, lambda o: ghi_trong_so(o, list(_TEN), W.copy())); bao("ao: cao %d, thap %d" % (tris(hi), tris(lo)))


# ================================================================== 4. kote: vai cham + luoi vong, chin nan sat, mep sat mon, khe buoc day o mat trong
NAN = 9; G_NAN = np.radians(np.linspace(-132, 132, NAN)); BUOC_G = G_NAN[1] - G_NAN[0]


def lam_kote():
    g = np.linspace(0, 2 * PI, 400, False); v = np.linspace(0, 1, 420); yt = Y_TREN(g); Y = yt + (Y_DUOI - yt) * v[:, None]; G = np.broadcast_to(g, Y.shape); R = r_kote(Y, G); U = G * .040; dt, db = Y - yt, Y_DUOI - Y; trong_ = np.abs((G - PI + PI) % (2 * PI) - PI); ben = (PI - np.radians(132) - BUOC_G * .5)          # trong_: goc lech khoi duong giua mat trong
    P0 = S_k(Y, G); vien = np.minimum(dt, db); hv, mv, cv = vien_khau(vien, .0105, U)          # vai nen
    s = (trong_ - ben) * R; kx, cx = khau(s + .0030, Y, .0055, .6, .0007); h = .0016 * hv * (mv > 0) + .0005 * kx * (vien > .012) + .0005 * fbm(P0.reshape(-1, 3), 60, 3, seed=2).reshape(Y.shape)
    q, u = _manh("Kote_vai", P0, h, (trong_ < ben) | (mv > 0), G); ve_uv(q, U.ravel()[u], Y.ravel()[u], lap=.040 * 2 * PI); paint(q, "chi_", np.maximum(cv, cx * (vien > .012)).ravel()[u]); mon(q); q.data.materials.append(vl("cham")); hi = [q]
    q, u = _manh("Kote_xich", P0, 0 * h - .0006, (trong_ > ben - .03) & (vien > .0095), G); vong_xich(q, G.ravel()[u] * .040 / .0054, -Y.ravel()[u] / .0026, .0011); ve_uv(q, U.ravel()[u], Y.ravel()[u], lap=.040 * 2 * PI); mon(q); q.data.materials.append(vl("xich")); hi.append(q)
    for i, gc in enumerate(G_NAN):          # nan sat
        y0, y1 = Y_TREN(gc) + .0125, Y_DUOI - .0120; m, n = 330, 46; y = np.linspace(y0, y1, m)[:, None]; t = np.linspace(-1, 1, n)[None]; be = .5 * BUOC_G * r_kote(y, gc) * np.interp(y, [.03, .10, .26], [.80, .80, .74]); gg = gc + t * be * 1.02 / r_kote(y, gc); dx, dy = (1 - np.abs(t)) * be, np.minimum(y - y0, y1 - y); rc = .0055; d = np.where((dx < rc) & (dy < rc), rc - np.hypot(rc - dx, rc - dy), np.minimum(dx, dy)); P = S_k(y, gg)
        h = .0026 * np.sqrt(np.maximum(1 - (1 - np.clip(d / .0016, 0, 1)) ** 2, 0)) + .0009 * (1 - t ** 2) + .0002 * fbm(P, 46, 3, seed=i) - .0012 * (d <= 0) - .0010 * ss(.0, -.0006, d); q = vo("Nan%d" % i, P + _huong(np.broadcast_to(gg, P.shape[:2])) * h[..., None], None, kin=False, nap=False); _ngoai(q, E + f_ * y, None); paint(q, "vang_", (.0 * ss(.0022, .0014, d) * ss(-.0002, .0004, d) * (.62 + .6 * fbm(P, 42, 3, seed=i + 20))).clip(0, 1).ravel()); paint(q, "tong_", np.full(m * n, .5 + .25 * math.sin(i * 2.4)))
        paint(q, "sut_", np.maximum(ss(.10, .55, fbm(P, 36, 4, seed=i + 3) + .62 * np.exp(-d / .004) - .22), .9 * ss(.05, .30, fbm(P, 11, 4, seed=90) - .16)).ravel()); mon(q, nho=2., to=6., khe=.6, them=.6 * _bong_day(y * np.ones_like(gg), gg).ravel()); q.data.materials.append(vl("son")); hi.append(q); yd = np.array([y0 + .0060, y1 - .0055]); hi.append(dinh_tan("dk%d" % i, S_k(yd, gc, .0032), _huong(np.full(2, gc)), .0020, .65, mat=vl("sat")))
    for y_ in (.118, .176):          # lua xanh ket cac nan
        for k in range(NAN - 1):
            gk = G_NAN[k] + BUOC_G / 2; w = .0062 / r_kote(y_, gk)
            for e in (-.0029, .0029): t = np.linspace(-1, 1, 9); C = S_k(y_ + e + 0 * t, gk + t * w * 1.25, .0016 + .0018 * np.sqrt(np.maximum(1 - t ** 2, 0))); hi += day_det("lk", C, _huong(gk + t * w * 1.25), .0042, .0009, mat_duoi=False, mat=vl("xanh"), tong=.3 + .4 * ((k * 7 + int(y_ * 1000)) % 5) / 5)[0]
    [bpy.data.objects.remove(o) for o in list(bpy.data.objects) if o.name.split(".")[0] == "lk"]
    z = np.linspace(0, 1, 9); yz = .066 + (Y_DUOI - .030 - .066) * z; sg = np.where(np.arange(9) % 2, 1, -1)          # day buoc cheo mat trong
    for s_ in (1, -1): hi.append(soi_ben("lc", S_k(yz, PI + s_ * sg * .24, .0020), .0013, 2, mat=vl("dayxam"), up=-fb))
    for y_, r_ in ((0., .0021), (1., .0020)): q = np.linspace(0, 2 * PI, 241); C = S_k(Y_TREN(q) + (Y_DUOI - Y_TREN(q)) * y_, q, .0004); t = tube("mep", C, r_, 12, mat=vl("sat"), caps=False); deform(t, lambda P, N: P + N * (.0004 * fbm(P, 60, 3))[:, None]); bom_uv(t); mon(t); hi.append(t)
    gl = np.arange(22) / 22 * 2 * PI; yt = Y_TREN(gl); q = np.array([0, .045, .20, .40, .60, .80, .955, 1.]); YY = yt + (Y_DUOI - yt) * q[:, None]; hh = np.array([.0019, .0022, .0026, .0028, .0028, .0026, .0022, .0019])[:, None]; L = [S_k(YY, gl, hh)]; tr = [S_k(yt + .012, gl, -.0035), S_k(yt - .0012, gl, -.0012)]; du = [S_k(Y_DUOI + .0012 + 0 * gl, gl, -.0012), S_k(Y_DUOI - .006 + 0 * gl, gl, -.0052)]; lo = vo("Kote", np.concatenate([np.stack(tr), L[0], np.stack(du)]), None, nap=False); them("kote", hi, lo, "lowerarm_l"); bao("kote: cao %d, thap %d" % (sum(tris(o) for o in hi), tris(lo)))


def _huong(g): g = np.asarray(g, float); return fb * np.cos(g)[..., None] + lat * np.sin(g)[..., None]
def _bong_day(y, g):
    """Bong toi quanh hai day do tren mat kote (0..1)."""
    return np.maximum(gs(y - _y_day(0, g), .0115), gs(y - _y_day(1, g), .0110))
def _y_day(k, g): return Y_TREN(g) + .0165 if k == 0 else LC - .0300 + 0 * np.asarray(g, float)


def _manh(ten, P0, h, mk, G):
    """Ban cao lay mot phan cua luoi ong P0 (mat na mk), day ra h met. Tra ve (vat, chi so dinh giu lai)."""
    m, n = G.shape; F, i, j = _o(m, n, True); k = mk.ravel()[F].all(1); u, F = np.unique(F[k], return_inverse=True); X = (P0 + _huong(G) * h[..., None]).reshape(-1, 3)[u]; return _ngoai(luoi(ten, X, F.reshape(-1, 4)), E + f_ * np.linspace(0, LC, 200)[:, None], None), u


def _ngoai(o, C, N):
    """Lat mat neu phan lon mat quay ve phia truc C."""
    me = o.data; c, n, a = (np.empty(len(me.polygons) * k, np.float32) for k in (3, 3, 1)); me.polygons.foreach_get("center", c); me.polygons.foreach_get("normal", n); me.polygons.foreach_get("area", a); c, n = c.reshape(-1, 3), n.reshape(-1, 3); s = slice(None, None, max(len(c) // 3000, 1)); C = np.asarray(C, float).reshape(-1, 3); i = ((c[s, None] - C[None]) ** 2).sum(-1).argmin(1)
    if (a[s] * (n[s] * (c[s] - C[i])).sum(1)).sum() < 0: me.flip_normals(); me.update()
    return o


# ================================================================== 5. day det do, op khuyu
def lam_day():
    g = np.linspace(0, 2 * PI, 40, False)
    for k, (hn, dai, v) in enumerate(((V(.75, -.55, .2), .040, 2), (V(.85, -.3, .3), .032, 2))):
        nut = g[int((_huong(g) @ hn).argmax())]; C = S_k(_y_day(k, g), g, .0036); hi, lo = dai_buoc("Buoc%d" % k, C, rong=.0068, vong=v, nut=float((nut % (2 * PI)) / (2 * PI)), duoi=dai, mau="#74302B", mau_sang="#96564B", xuong_=f_ * .7 + V(0, 0, -.6), doan=18, seed=4 + k); them("day", hi, lo, "lowerarm_l")


R_OP, CAO_OP, NV = .0345, .0105, 18
def lam_khuyu():
    """Op khuyu tron: canh gio xoay, num giua, vien vang; ba day xanh treo vao mieng kote."""
    doc = don(f_ + a_); doc = don(doc - b_ * (doc @ b_)); ng = np.cross(b_, doc); c = E + b_ * .055 + doc * .004
    def S(r, g, h=0.): x, y = r * np.cos(g) * R_OP, r * np.sin(g) * R_OP; z = CAO_OP * (1 - r ** 2.2) - x * x / .15 - y * y / .105 + h; return c + doc * x[..., None] + ng * y[..., None] + b_ * z[..., None]
    if "mat_ao" in GX:          # dat sat tren mat ao: moi diem vanh deu o ngoai vai
        rr, aa = np.meshgrid([.35, .65, .97], np.arange(16) / 16 * 2 * PI); Q = S(rr.ravel(), aa.ravel(), -.0024); d = [max([(Vector(h[0]) - Vector(p)) @ Vector(b_) for h in (B.ray_cast(Vector(p + b_ * .08), Vector(-b_), .2) for B in GX["mat_ao"]) if h[0] is not None] or [-.02]) for p in Q]; c = c + b_ * np.percentile(d, 94); print('  op khuyu cach khop %.1f mm' % (1000 * ((c - E) @ b_)))
    r = np.r_[np.linspace(.004, .80, 120), np.linspace(.80, 1., 46)[1:]][:, None]; g = np.linspace(0, 2 * PI, 420, False)[None]; r, g = np.broadcast_arrays(r, g); d = (1 - r) * R_OP; f = (g / (2 * PI) * 9 + .55 * r ** 1.2) % 1; ca = ss(.25, .36, r) * ss(.0075, .0095, d); h = ca * .0016 * (np.sqrt(f) * ss(1., .90, f) - .3) + .0024 * np.sqrt(np.maximum(1 - (r / .22) ** 2, 0)) * (r < .22) - .0008 * gs(r - .245, .018) + .0019 * vien_cuon(d, .0048); P = S(r, g)
    hi = vo("Op_high", S(r, g, h + .0002 * fbm(P, 60, 3, seed=3)), None, nap=False, uvm=True); _ngoai(hi, c - b_ * .05, None); paint(hi, "vang_", np.maximum(ss(.0056, .0046, d), np.maximum(ss(.215, .195, r), .75 * ca * ss(.13, .05, np.abs(f - .90)))).ravel()); paint(hi, "sut_", ss(.12, .5, fbm(P, 50, 4, seed=9) - .05).ravel()); paint(hi, "tong_", np.full(P[..., 0].size, .5)); mon(hi, nho=2., to=6., khe=.8); hi.data.materials.append(vl("son")); hs = [hi]; gd = np.arange(6) / 6 * 2 * PI + .3; ld = np.full(6, .78); hs.append(dinh_tan("dop", S(ld, gd, .0006), b_, .0021, .6, mat=vl("sat")))
    q = np.arange(NV) / NV * 2 * PI; vg = [(.93, -.0060), (1.015, -.0022), (.985, .0016), (.62, .0010), (.24, .0016)]; lo = vo("Op", np.stack([S(np.full(NV, a), q, h_) for a, h_ in vg] ), None, nap=False); b = bmesh.new(); b.from_mesh(lo.data); b.verts.ensure_lookup_table(); lay = b.loops.layers.uv.active; t = [b.verts[4 * NV + i] for i in range(NV)]
    fc = b.faces.new(t); fc.normal_update(); fc = fc if fc.normal.dot(Vector(b_)) > 0 else (fc.normal_flip(), fc)[1]; b.to_mesh(lo.data); b.free(); me = lo.data; uv = me.uv_layers.active.data          # UV chieu thang cho ca dia, vanh gap xuong de rieng
    for p in me.polygons:
        ng_ = max(p.vertices) < 2 * NV and min(p.vertices) < NV
        for l in p.loop_indices: v = verts_(me, me.loops[l].vertex_index) - c; x, y = v @ doc, v @ ng; k = 1. if not ng_ else 1.0; uv[l].uv = (x * k + (.09 if ng_ else 0), y * k)
    bmt = bmesh.new(); bmt.from_mesh(me); bmesh.ops.triangulate(bmt, faces=[x for x in bmt.faces if len(x.verts) > 4]); bmt.to_mesh(me); bmt.free(); _ngoai(lo, c - b_ * .05, None); w = W_OP; them("khuyu", hs, lo, lambda o: tron_xuong(o, w))
    gq = np.linspace(-1.2, 1.2, 97); mieng = S_k(Y_TREN(gq), gq, .003); A0, A1 = (S(np.array([.8]), np.array([x]))[0] for x in (-.55, .55)); dau = 1. if gq[((mieng - A1) ** 2).sum(1).argmin()] > gq[((mieng - A0) ** 2).sum(1).argmin()] else -1.
    for s in (-1, 0, 1):          # day treo: tu op khuyu xuong, chui duoi dai do o mieng kote
        gk = dau * s * .42; A = S(np.array([.80]), np.array([s * .55]), .0022)[0]; B = S_k(Y_TREN(gk) + .0150, gk, .0034); M2 = S_k(Y_TREN(gk) + .0010, gk, .0052); m_ = (A + M2) / 2 + b_ * .0040; C = np.array([A, A + (m_ - A) * .5 + b_ * .0022, m_, M2, B]); nk = _huong(np.array(gk)); N = np.array([b_, b_, nm(b_ + nk), nk, nk]); h2, l2 = day_det("Treo%d" % s, C, N, .0075, .0012, mat_duoi=False, mat=vl("xanh"), doan=5, tong=.3 + .3 * s)
        def tl(o, A=A, M2=M2): u = ss(.05, .95, ((verts(o) - A) @ don(M2 - A)) / np.linalg.norm(M2 - A)); return tron_xuong(o, {"lowerarm_l": W_OP["lowerarm_l"] + u * W_OP["upperarm_l"], "upperarm_l": W_OP["upperarm_l"] * (1 - u)})
        them("khuyu", h2, l2, tl)
verts_ = lambda me, i: np.array(me.vertices[i].co, float)
W_OP = {"lowerarm_l": .74, "upperarm_l": .26}


# ================================================================== 6. gang: luoi ban tay cua nguoi day ra; tam che mu ban tay
TY = TAY["l"]; h_, t_, q_ = TY["h"], TY["t"], TY["q"]


def luoi_gang():
    s = (P_ - E) @ f_; giu = (s > LC - .030) & (P_[:, 0] > .30); F = np.array([f for f in _F if giu[f].all()]); u, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 4); P, N, W = P_[u], N_[u], _W[u]; W = W / W.sum(1, keepdims=True); top = [_TEN[i] for i in W.argmax(1)]; y = (P - H) @ h_; long_ = (N @ q_)
    d = .0019 + .0006 * ss(.1, -.5, long_) - .0005 * ss(.2, .7, long_); d = np.where([t[-4:-2] == "03" for t in top], np.minimum(d, .0017), d); d = d + .0011 * ss(.012, -.014, y); ed = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]]), 1), axis=0); dg = np.bincount(ed.ravel(), minlength=len(P)).astype(float); d = _lang(d[:, None], ed[:, 0], ed[:, 1], dg, 3)[:, 0]; N = nm(_lang(N, ed[:, 0], ed[:, 1], dg, 2)); X = P + N * d[:, None]; return X, F, W, top, ed, dg


def xoe(P, W):
    """Xoe cac ngon quanh khop goc (chi de nuong): khong ngon nao nam trong tam tia cua ngon ben."""
    X = np.zeros_like(P); Z = {}
    for n, a in dict(index=17, middle=5, ring=-8, pinky=-22, thumb=10).items(): Z[n] = (GOC["%s_01_l" % n], xoay(-q_, a * XOE_DAU))
    for j, t in enumerate(_TEN):
        if W[:, j].max() <= 0: continue
        k = t.split("_")[0]; X += W[:, j:j + 1] * (((P - Z[k][0]) @ Z[k][1].T + Z[k][0]) if k in Z and "metacarpal" not in t and t.endswith("_l") else P)
    return X
XOE_DAU = 1. if (xoay(-q_, 10) @ h_ - h_) @ t_ > 0 else -1.


def lam_gang():
    X, F, W, top, ed, dg = luoi_gang(); GX.update(X=X, F=F, W=W); X1 = xoe(X, W); lo = luoi("Gang", X1, F); nhan = np.array([t.split("_")[0] if t.split("_")[0] in Z5 else "hand" for t in top])
    # duong may: vien canh ban tay va hai ben ngon = cho phap tuyen doi tu mat mu sang mat long
    me = lo.data; N = normals(lo); side = np.zeros(len(X)); dn = {}
    for k in NGON + ("thumb",): a, b = GOC["%s_01_l" % k], GOC["%s_03_l" % k]; d0 = don(b - a); qf = q_ if k != "thumb" else don(q_ * .55 + don(GOC["pinky_01_l"] - GOC["index_01_l"]) * .8); dn[k] = don(qf - d0 * (qf @ d0))
    for i in range(len(X)): side[i] = N[i] @ (dn[nhan[i]] if nhan[i] in dn else q_)
    side = _lang(side[:, None], ed[:, 0], ed[:, 1], dg, 2)[:, 0]; fs = side[F].mean(1) > .12; fn = np.vstack([np.sort(F[:, [k, (k + 1) % 4]], 1) for k in range(4)]); fi = np.tile(np.arange(len(F)), 4); D = {}
    for e, i in zip(map(tuple, fn.tolist()), fi): D.setdefault(e, []).append(fs[i])
    seam = {e for e, v in D.items() if len(v) == 2 and v[0] != v[1]}
    # moi mat long / mu: tach tung ngon ra de trai phang khong meo
    fk = np.array([max(set(nhan[f]), key=list(nhan[f]).count) for f in F]); D2 = {}
    for e, i in zip(map(tuple, fn.tolist()), fi): D2.setdefault(e, []).append(fk[i])
    cat = seam | {e for e, v in D2.items() if len(v) == 2 and v[0] != v[1] and "thumb" in v}; bm = bmesh.new(); bm.from_mesh(me); bm.verts.ensure_lookup_table()
    for e in bm.edges:
        if tuple(sorted((e.verts[0].index, e.verts[1].index))) in cat: e.seam = True
    bm.to_mesh(me); bm.free()
    for q in bpy.context.view_layer.objects: q.select_set(False)
    lo.select_set(True); bpy.context.view_layer.objects.active = lo; me.uv_layers.new(name="UVMap") if not me.uv_layers else None; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT")
    try: bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", margin=.004)
    except TypeError: bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.004)
    bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode="OBJECT")
    # ban cao
    hi = copy(lo, "Gang_high"); paint(hi, "b0", np.stack([(side + 1) / 2, [t[-4:-2] == "03" for t in top], nhan == "hand"], 1)); subdiv(hi, 3); P, N = verts(hi), normals(hi); A = hi.data.color_attributes["b0"]; c = np.empty(len(P) * 4, np.float32); A.data.foreach_get("color", c); c = c.reshape(-1, 4); hi.data.color_attributes.remove(A); sd = c[:, 0] * 2 - 1
    ds = np.abs(np.arcsin(sd.clip(-1, 1)) - math.asin(.12)) * (.0080 + .0060 * c[:, 2]); y = (P - H) @ h_; x = (P - H) @ t_
    G1 = {n: GOC["%s_01_l" % n] for n in Z5}; gap = np.zeros(len(P)); doc_ = np.zeros(len(P))
    for n in Z5:          # nep gap o khop ngon
        for i in (1, 2, 3): p = xoe(GOC["%s_%02d_l" % (n, i)][None], _w1(n, i))[0]; d = don(GOC["%s_%02d_l" % (n, min(i + 1, 3))] - GOC["%s_%02d_l" % (n, min(i, 2))]); d = xoe((GOC["%s_01_l" % n] + d)[None], _w1(n, 2))[0] - GOC["%s_01_l" % n]; v = P - p; l = v @ d; r = np.linalg.norm(v - np.outer(l, d), axis=1); gap += np.sin(l / .0021 + 1.6 * perlin(P * 90)) * gs(l, .0060) * ss(.020, .012, r)
    ch = khau(ds - .0026, (P @ h_) + .7 * (P @ t_), .0036, .58, .00055); cuon = (P - E) @ f_
    h = .0008 * gs(ds, .0012) - .0004 * gs(ds - .0021, .0007) + .0005 * ch[0] * (y > -.004) + .00055 * gap * (.6 + .6 * ss(-.1, .5, -sd)) + .00026 * nhan_da(P, 120, seed=3) + .00045 * fbm(P, 42, 3, seed=4) + .0009 * np.sin(y / .0034 + 2.2 * perlin(P * 45)) * gs(y - .002, .011)
    lg = ss(.10, .30, sd) * ss(.022, .030, y) * ss(.088, .080, y) * c[:, 2]; mep = ss(.0, .5, lg) * ss(1., .5, lg); h = h + .0009 * ss(.35, .65, lg); deform(hi, lambda P, N: P + N * h[:, None])          # mieng da dap long ban tay
    paint(hi, "chi_", np.maximum(ch[1] * (y > -.004), .0 * mep)); mon(hi, nho=2., to=6., them=(.5 * gs(ds - .0019, .0006)).clip(0, 1)); hi.data.materials.append(vl("gang")); hi.data.materials.append(vl("gang2")); Fh = np.empty(len(hi.data.polygons) * 4, np.int32); hi.data.polygons.foreach_get("vertices", Fh); hi.data.polygons.foreach_set("material_index", (lg[Fh.reshape(-1, 4)].mean(1) > .5).astype(np.int32)); hi.data.update()
    a = me.attributes.new("that_", "FLOAT_VECTOR", "POINT"); a.data.foreach_set("vector", X.astype(np.float32).ravel()); them("gang", hi, lo, lambda o: ghi_trong_so(o, list(_TEN), W.copy())); bao("gang: cao %d, thap %d" % (tris(hi), tris(lo)))
Z5 = NGON + ("thumb",)
def _w1(n, i): w = np.zeros((1, len(_TEN))); w[0, _TEN.index("%s_%02d_l" % (n, i))] = 1; return w


def lam_tekko():
    """Tam son den om mu ban tay, loe ve dot ngon; dai da giu qua long co tay khong can vi co day do; khuyen day deo ngon giua."""
    X, F, W = (GX[k] for k in "XFW") if "X" in GX else luoi_gang()[:3]; B = BVHTree.FromPolygons(X.tolist(), F.tolist()); nx, ny = 33, 33; x = np.linspace(-.046, .062, nx); y = np.linspace(-.012, .100, ny); Z = np.full((ny, nx), np.nan)
    for i in range(ny):
        for j in range(nx):
            h = B.ray_cast(Vector(H + h_ * y[i] + t_ * x[j] - q_ * .06), Vector(q_), .12)
            if h[0] is not None: Z[i, j] = .06 - h[3]
    k = ~np.isnan(Z); Z = np.where(k, Z, -.018)          # do cao cua mu gang so voi truc ban tay (theo -q)
    Z = np.maximum(Z, -.012); Z0 = Z.copy()
    for _ in range(60): Z = np.maximum(.5 * Z + .125 * (np.roll(Z, 1, 0) + np.roll(Z, -1, 0) + np.roll(Z, 1, 1) + np.roll(Z, -1, 1)), Z0 - .0006); Z[0], Z[-1], Z[:, 0], Z[:, -1] = Z[1], Z[-2], Z[:, 1], Z[:, -2]
    for _ in range(6): Z[1:-1, 1:-1] = .5 * Z[1:-1, 1:-1] + .125 * (Z[2:, 1:-1] + Z[:-2, 1:-1] + Z[1:-1, 2:] + Z[1:-1, :-2])
    Zg = Z0.copy()
    for _ in range(3): Zg[1:-1, 1:-1] = np.maximum(Zg[1:-1, 1:-1], .25 * (Zg[2:, 1:-1] + Zg[:-2, 1:-1] + Zg[1:-1, 2:] + Zg[1:-1, :-2]))
    for _ in range(3): Zg[1:-1, 1:-1] = .5 * Zg[1:-1, 1:-1] + .125 * (Zg[2:, 1:-1] + Zg[:-2, 1:-1] + Zg[1:-1, 2:] + Zg[1:-1, :-2])
    def zt(x_, y_, Z=Z): u, v = np.clip((x_ - x[0]) / (x[1] - x[0]), 0, nx - 1.001), np.clip((y_ - y[0]) / (y[1] - y[0]), 0, ny - 1.001); i, j = v.astype(int), u.astype(int); a, b = v - i, u - j; return (Z[i, j] * (1 - b) + Z[i, j + 1] * b) * (1 - a) + (Z[i + 1, j] * (1 - b) + Z[i + 1, j + 1] * b) * a
    yk = lambda x_: np.interp(x_, [-.030, -.004, .021, .046], [.066, .0765, .0815, .0800])          # mep truoc dung sau khop ngon
    def S(u, v, h=0.):          # u -1..1 (ut -> tro), v 0..1 (co tay -> khop)
        p = 3.2; G = np.arctan2(v * 2 - 1, u); m_ = (np.abs(np.cos(G)) ** p + np.abs(np.sin(G)) ** p) ** (-1 / p); U, V_ = u * np.sqrt(1 - (2 * v - 1) ** 2 / 2), (2 * v - 1) * np.sqrt(1 - u * u / 2); k = .80; G2 = np.arctan2(V_, U); m2 = (np.abs(np.cos(G2)) ** p + np.abs(np.sin(G2)) ** p) ** (-1 / p); u2, v2 = u * (1 - k) + U * m2 * k, ((2 * v - 1) * (1 - k) + V_ * m2 * k + 1) / 2
        hw = np.interp(v2, [0, .25, .6, 1.], [.0260, .0305, .0365, .0395]); x0 = np.interp(v2, [0, .5, 1], [.0045, .0060, .0085]); X_ = x0 + u2 * hw; Y_ = .0060 + v2 * (yk(X_) - .0060); z = np.maximum(zt(X_, Y_) + .0036 + .0028 * (1 - u2 ** 2) * (1 - (2 * v2 - 1) ** 2) - .0028 * np.abs(u2) ** 4, zt(X_, Y_, Zg) + .0026) + .0012 * ss(.85, 1., v2) + h; return H + h_ * Y_[..., None] + t_ * X_[..., None] - q_ * z[..., None]
    uu, vv = tham_mep(.070, .005, 110, 10) * 2 - 1, tham_mep(.072, .005, 110, 10); u, v = np.meshgrid(uu, vv); hi = tam_giap("Tek_high", S(u, v), .0018, .0042, "tdlr", -q_, cao=.42); Q = verts(hi); n0 = len(Q); xx, yy = (Q - H) @ t_, (Q - H) @ h_; c0 = (.0095, .0440); D = np.hypot(xx - c0[0], yy - c0[1]); an = np.arctan2(yy - c0[1], xx - c0[0]); dg = np.full(n0, 9.)
    for k in range(3):          # ba nhat gio xoay + vong but ho: cung huy hieu voi khien va tsuba cua nhan vat nay
        t = np.linspace(0, 1, 60); r = .0030 + .0078 * t; g = k * 2 * PI / 3 + 2.0 * t + .4; w = .0019 * (1 - t) ** .7 + .0003; px, py = c0[0] + r * np.cos(g), c0[1] + r * np.sin(g); dg = np.minimum(dg, (np.sqrt((xx[:, None] - px) ** 2 + (yy[:, None] - py) ** 2) - w).min(1))
    ho = ss(.30, .42, np.abs((an - .9 + PI) % (2 * PI) - PI)); dg = np.minimum(dg, np.abs(D - .0148) - .00085 * ho + .003 * (1 - ho)); mk = ss(.00035, -.00015, dg); V0 = np.stack([u.ravel(), v.ravel()], 1); mau_ = np.zeros(n0); a = hi.data.color_attributes["mat_"]; c = np.empty(n0 * 4, np.float32); a.data.foreach_get("color", c); ngo = c[::4] > .5
    rn = np.zeros(n0); q = int(ngo.sum()); du = np.minimum((1 - np.abs(V0[:, 0])) * .035, np.minimum(V0[:, 1], 1 - V0[:, 1]) * .074); dv = np.zeros(n0) + 9; dv[:q] = du[:q]; rn = -np.exp(-((dv - .0085) / .0006) ** 2); khac(hi, np.where(ngo, .00055 * mk + .0005 * rn + .00018 * fbm(Q, 60, 3, seed=6), 0)); paint(hi, "vang_", np.maximum(mk, ss(.0050, .0040, dv)) * ngo); paint(hi, "sut_", ss(.20, .6, fbm(Q, 42, 4, seed=15) - .08 + .3 * np.exp(-dv / .004)) * (1 - mk) * ss(.016, .024, D)); paint(hi, "tong_", np.full(n0, .55)); mon(hi, nho=2., to=6., khe=.8); hi.data.materials.append(vl("son")); hs = [hi]
    e = np.array([(-.72, .17), (.72, .17), (-.74, .84), (.74, .84), (0, .90)]); C = S(e[:, 0], e[:, 1], .0012); hs.append(dinh_tan("dt", C, -q_, .0024, .6, mat=vl("sat")))
    ul, vl_ = np.linspace(-1, 1, 9), np.linspace(0, 1, 9); u, v = np.meshgrid(ul, vl_); lo = tam_giap("Tekko", S(u, v, .0003), .0018, .0042, "tdlr", -q_, thap=True, trong=.014, cao=.40); them("tekko", hs, lo, "hand_l")
    p1, p2 = GOC["middle_01_l"], GOC["middle_02_l"]; d = don(p2 - p1); c = p1 + (p2 - p1) * .40; n = nm(-q_ + d * (q_ @ d)); b = np.cross(d, n); g = np.linspace(0, 2 * PI, 61); r = []          # khuyen day quanh dot goc ngon giua
    for a in g: w = n * math.cos(a) + b * math.sin(a); hh = B_ngon(X, F, W, "middle").ray_cast(Vector(c + w * .03), Vector(-w), .03); r.append(.03 - hh[3] if hh[0] is not None else .0105)
    r = np.array(r); r[-1] = r[0]; r = np.maximum(_mem(r, 4), _mem(r, 1)) + .0017; C = c + (n[None] * np.cos(g)[:, None] + b[None] * np.sin(g)[:, None]) * r[:, None] + d * (.0022 * np.cos(g))[:, None]; mt = vl("daydo"); hk = [soi_ben("kh", C[:-1], .0015, 3, mat=mt, kin=True, up=d)]; cl = C[np.round(np.linspace(0, 60, 9)[:-1]).astype(int)]; rl = nm(cl - c); vg = np.stack([cl + rl * x_ * .0016 + d * y_ * .0016 for x_, y_ in ((-.6, 0), (1.1, 1.0), (1.1, -1.0))], 1); lk = [vo("Khuyen", np.concatenate([vg, vg[:1]]), None, nap=False)]
    them("khuyen", hk, lk[0], lambda o: ghi_trong_so(o, ["middle_01_l"], np.ones((len(o.data.vertices), 1)))); A = C[0]; Bm = S(np.array([.32]), np.array([.985]), .0016)[0]; hk = [soi_ben("kn", np.array([Bm + h_ * -.006, Bm + h_ * .003 - q_ * .0025, (A + Bm) / 2 - q_ * .0040, A]), .0015, 3, mat=mt, up=n)]; ln = vo("Noi", np.stack([p + np.array([n * .0016, nm(-n + b * 1.4) * .0016, nm(-n - b * 1.4) * .0016]) for p in deu(np.array([Bm, (A + Bm) / 2 - q_ * .0040, A]), 4)]), None, nap=False); them("khuyen", hk, ln, lambda o: tron_xuong(o, {"hand_l": 1 - ss(.15, .85, ((verts(o) - Bm) @ don(A - Bm)) / np.linalg.norm(A - Bm)), "middle_01_l": ss(.15, .85, ((verts(o) - Bm) @ don(A - Bm)) / np.linalg.norm(A - Bm))}))


def B_ngon(X, F, W, n):
    if n not in GX: k = np.array([t.startswith(n) for t in _TEN]); m = W[:, k].sum(1) > .5; GX[n] = BVHTree.FromPolygons(X.tolist(), [f for f in F.tolist() if all(m[v] for v in f)])
    return GX[n]


# ================================================================== 7. lap, nuong, soi guong
for k, f in (("ao", lam_ao), ("kote", lam_kote), ("day", lam_day), ("khuyu", lam_khuyu), ("gang", lam_gang), ("tekko", lam_tekko)):
    if lam(k): f(); bao("xong", k)
print("TAM GIAC mot ben:", {k: sum(tris(o) for o in L) for k, L in THAP.items()}, "tong hai ben", 2 * sum(tris(o) for L in THAP.values() for o in L), "| ban cao %.0fk" % (sum(tris(o) for L in CAO.values() for o in L) / 1000), flush=True)


def lat_sang(o, ten):
    """Soi guong vat ben trai (co trong so) sang phai; bap tay doi mot phan sang xuong xoan."""
    q = mirror_x(o, ten); tn = [g.name for g in o.vertex_groups]; W = doc_trong_so(o, tn); tp = [n[:-1] + {"l": "r", "r": "l"}[n[-1]] if n[-2:] in ("_l", "_r") else n for n in tn]
    if "upperarm_r" in tp: P = verts(o); u = (P - J) @ a_ / LT; i = tp.index("upperarm_r"); tp = tp + ["upperarm_twist_01_r"]; f = f_xoan(u); W = np.c_[W, W[:, i] * f]; W[:, i] *= 1 - f
    ghi_trong_so(q, tp, W); return q


def khop_ao_trong(o):
    """Mieng ong tay (u < .3 doc bap tay, nhat dan den .6) lay trong so cua ao trong (bo phan giap) ngay duoi no: hai lop vai di cung nhau, vai ao trong khong thoi ra khoi ong tay khi gio tay. Chua co parts/giap.blend thi giu nguyen."""
    G = load_part("giap"); ben = np.sign(verts(o)[:, 0].mean()); doc_ = lambda P: ((P * (ben, 1, 1) - J) @ a_) / LT
    if not G: return o
    bpy.context.view_layer.update(); tg = sorted({g.name for x in G for g in x.vertex_groups}); V_ = np.concatenate([verts(x) for x in G]); WG_ = np.concatenate([doc_trong_so(x, tg) for x in G]); T, n = [], 0
    for x in G: x.data.calc_loop_triangles(); T += [[v + n for v in t.vertices] for t in x.data.loop_triangles]; n += len(x.data.vertices)
    T = np.array(T); inv = np.unique(np.round(V_ * 1e5).astype(int), axis=0, return_inverse=True)[1].ravel(); cha = list(range(inv.max() + 1))
    def goc_(x):
        while cha[x] != x: cha[x] = cha[cha[x]]; x = cha[x]
        return x
    for t in inv[T]: cha[goc_(t[1])] = goc_(t[0]); cha[goc_(t[2])] = goc_(t[0])
    dao = np.array([goc_(x) for x in inv]); dung = V_[:, 0] * ben > 0; ao = np.isin(dao, np.unique(dao[dung & (V_[:, 0] * ben > .215) & (V_[:, 2] > 1.26)])); c = V_[T].mean(1); F = T[ao[T].all(1) & (c[:, 0] * ben > .12) & (c[:, 2] > 1.28)]          # ao trong = manh co ong tay cut vuon ra qua x .215 (truoc day loc .165 nen dinh ca giap: dinh duoi nach lay lan trong so giap, vai gap nhon)
    [bpy.data.objects.remove(x) for x in G]; P = verts(o); k = ss(.60, .30, doc_(P)); B = BVHTree.FromPolygons(V_.tolist(), F.tolist()); ten = sorted({g.name for g in o.vertex_groups} | set(tg)); W = doc_trong_so(o, ten); cot = [ten.index(t) for t in tg]
    for i in np.nonzero(k > 0)[0]: q, _, f, _ = B.find_nearest(Vector(P[i])); a, b, c = V_[F[f]]; s, t = np.linalg.lstsq(np.stack([a - c, b - c], 1), np.array(q) - c, rcond=None)[0]; w = np.clip([s, t, 1 - s - t], 0, 1); m = np.zeros(len(ten)); m[cot] = (w / w.sum()) @ WG_[F[f]]; W[i] = W[i] * (1 - k[i]) + m * k[i]
    c = W.max(0) > 1e-4; o.vertex_groups.clear(); ghi_trong_so(o, [t for t, x in zip(ten, c) if x], W[:, c]); print("  khop ao trong: %d dinh, %d mat ao trong" % ((k > 0).sum(), len(F))); return o


def tra_ngon(o):
    """Dua cac dinh gang ve vi tri that (luc nuong ngon bi xoe)."""
    a = o.data.attributes.get("that_")
    if a is None: return o
    v = np.empty(len(o.data.vertices) * 3, np.float32); a.data.foreach_get("vector", v); v = v.reshape(-1, 3); k = np.abs(v).sum(1) > 0; P = verts(o); P[k] = v[k]; o.data.vertices.foreach_set("co", P.astype(np.float32).ravel()); o.data.attributes.remove(a); o.data.update(); return o


def kiem_ho(objs, ve=True):
    """O moi tu the: dem dinh da canh tay / ban tay nhin thay tu ngoai (tia khong vuong do hay than nguoi), va do da loi ra khoi do."""
    k = np.arange(60) + .5; ph, th = np.arccos(1 - 2 * k / 60), PI * (1 + 5 ** .5) * k; HU = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); du, FA, k = [], [], 0
    for o in objs: tn = [g.name for g in o.vertex_groups]; du.append((verts(o), doc_trong_so(o, tn), tn)); FA += [[v + k for v in p.vertices] for p in o.data.polygons]; k += len(o.data.vertices)
    FA += (_T + k).tolist(); u = np.where(P_[:, 0] > 0, (P_ - J) @ a_, (P_ * (-1, 1, 1) - J) @ a_); vung = np.nonzero(np.array([t.startswith(("upperarm", "lowerarm", "hand", "index", "middle", "ring", "pinky", "thumb")) for t in _top]) & (u > .03))[0]
    for the in TU_THE + ("chien",):
        G = giai(THE[the]); dat = lambda P, W, tn: sum(W[:, j:j + 1] * ((P - GOC[n]) @ G[n][0].T + G[n][1]) for j, n in enumerate(tn) if W[:, j].max() > 0); X = np.vstack([dat(*d) for d in du]); Y = dat(P_, _W, _TEN); B = BVHTree.FromPolygons(np.vstack([X, Y]).tolist(), FA); nn = np.zeros_like(Y); t = np.cross(Y[_T[:, 1]] - Y[_T[:, 0]], Y[_T[:, 2]] - Y[_T[:, 0]]); [np.add.at(nn, _T[:, j], t) for j in range(3)]; nn = nm(nn); lo_ = []
        for i in vung[::2]:
            p = Y[i] + nn[i] * .0003; c = sum(B.ray_cast(Vector(p), Vector(h), 3.)[0] is None for h in HU if h @ nn[i] > .15)
            if c: lo_.append(i)
        d = {}
        for i in lo_: d[_top[i]] = d.get(_top[i], 0) + 1
        print("  %-9s da lo %3d / %d diem %s" % (the, len(lo_), len(vung[::2]), {str(k): v for k, v in sorted(d.items(), key=lambda x: -x[1])[:6]}), flush=True)


def kiem_vai(lo, mems=(4,), fx=dict(chuan=None)):
    """Ao trong (bo phan giap: da + 5.8 mm, trong so da, cut 4.8 cm duoi khop vai) co loi ra khoi ong tay khong. In so diem loi > 1 mm va do loi lon nhat, hai ben."""
    G0 = verts(lo); m, n = len(G0) // 20, 20; w = GX["w_ao"]; Fq = [[v for v in p.vertices] for p in lo.data.polygons]; sk = np.nonzero(_vaiv & (P_[:, 0] > .145))[0]; us = (P_[sk] - J) @ a_; sk = sk[us < .048]; S0 = P_[sk] + N_[sk] * .0058; iu = _TEN.index("upperarm_l"); ic = _TEN.index("clavicle_l")
    for me in mems:
        W0 = trong_so_da(G0, np.repeat(w, 20), me, (m, n)) if me != "co" else GX["W_ao"]
        for tf, f in fx.items():
            f = f or (lambda u: f_xoan(u)); ra = []
            for the in TU_THE + ("chien",):
                G = giai(THE[the])
                for ben in "lr":
                    k = np.array([1., 1, 1]) if ben == "l" else np.array([-1., 1, 1]); tn = [t if ben == "l" else t[:-1] + {"l": "r", "r": "l"}[t[-1]] if t[-2:] in ("_l", "_r") else t for t in _TEN]
                    def dat(P, W, fu): W = np.c_[W, W[:, iu] * fu]; W[:, iu] *= 1 - fu; return sum(W[:, j:j + 1] * ((P * k - GOC[n]) @ G[n][0].T + G[n][1]) for j, n in enumerate(tn + ["upperarm_twist_01_r"]) if W[:, j].max() > 0)
                    Y = dat(G0, W0, f((G0 - J) @ a_ / LT) if ben == "r" else 0 * G0[:, 0]); S = dat(S0, _W[sk], 0 * S0[:, 0]); B = BVHTree.FromPolygons(Y.tolist(), Fq if ben == "l" else [q[::-1] for q in Fq]); d = []
                    for q in S:
                        c, nn, i, _ = B.find_nearest(Vector(q)); d.append(0 if min(Fq[i]) < 40 else (Vector(q) - c) @ nn)
                    d = np.array(d); ra.append("%s%s %d/%.0f" % (the[-4:], ben, (d > .001).sum(), 1000 * d.max()))
            print("  mem", me, tf, " ".join(ra), flush=True)


KET = []; PHONG = 2.5


def mep_gap(o):
    """Dai vai gap vao trong o mieng vai (hang 0-1) khong co ban cao nen nuong ra den: cho no dung lai anh cua dai vai ke ben (hang 1-2), soi qua mep."""
    if "G_ao" not in GX: return o
    G = GX["G_ao"]; k = KDTree(60); [k.insert(p, i) for i, p in enumerate(G[:3].reshape(-1, 3))]; k.balance(); uv = o.data.uv_layers.active.data; ma = {}
    for v in o.data.vertices:
        _, i, d = k.find(v.co)
        if d < 2e-5: ma[v.index] = divmod(i, 20)
    ke, gap = {}, []
    for p in o.data.polygons:
        if not all(v in ma for v in p.vertices): continue
        h = {ma[v][0] for v in p.vertices}; c = sorted({ma[v][1] for v in p.vertices}); c = 19 if c == [0, 19] else c[0]
        for l in p.loop_indices: r, j = ma[o.data.loops[l].vertex_index]; (ke.__setitem__((c, r, j), np.array(uv[l].uv)) if h == {1, 2} else gap.append((l, c, r, j)) if h == {0, 1} else None)
    for l, c, r, j in gap: a, b = ke[c, 1, j], ke[c, 2, j]; uv[l].uv = a if r == 1 else a + (b - a) * .32
    print("  mep gap: %d goc UV dung lai dai ke" % len(gap)); return o


def chep_trong_so(o, L):
    """Trong so cua vat da nuong o lay lai tu cac ban thap vua dung L (dinh trung vi tri): sua trong so khong phai nuong lai."""
    k = KDTree(sum(len(x.data.vertices) for x in L)); i = 0; ten = sorted({g.name for x in L for g in x.vertex_groups}); W = []
    for x in L: [k.insert(p, i + j) for j, p in enumerate(verts(x))]; i += len(x.data.vertices); W.append(doc_trong_so(x, ten))
    k.balance(); h = [k.find(p) for p in verts(o)]; print("  chep trong so: dinh lech xa nhat %.3f mm" % (1000 * max(x[2] for x in h))); o.vertex_groups.clear(); ghi_trong_so(o, ten, np.concatenate(W)[[x[1] for x in h]]); return o


if "trongso" in AR:
    L = [tra_ngon(x) for q in THAP.values() for x in q]; cu = load_part("tay"); o = next(x for x in cu if x.name.startswith("SAM_tay_l")); [bpy.data.objects.remove(x) for x in cu if x is not o]; [bpy.data.objects.remove(x) for q in CAO.values() for x in q]; mep_gap(chep_trong_so(o, L)); [bpy.data.objects.remove(x) for x in L]; o.name = o.data.name = "SAM_tay_l"; bpy.context.view_layer.update(); KET = [trong_so_nach(khop_ao_trong(x), "tay", x.name[-1]) for x in (o, lat_sang(o, "SAM_tay_r"))]; finish("tay", KET, 12000); kiem_ho(KET)
elif XEM: KET = load_part("tay"); kiem_ho(KET) if "kiem" in AR else None
elif CAO_:          # ban cao (gang dang xoe ngon de nuong nen se thay da o ngon tay, khong phai loi)
    for L in THAP.values():
        for o in L: o.hide_render = True
    if "vai" in AR: kiem_vai(THAP["ao"][0], (0, 1), dict(het=lambda u: ss(1.02, .5, u), khong=lambda u: 0 * u, doan=lambda u: ss(.12, .42, u) * ss(1.02, .55, u), dau=lambda u: ss(-.3, .1, u) * ss(1.02, .5, u), dau2=lambda u: ss(-.1, .25, u) * ss(1.02, .5, u), nua=lambda u: (.5 + .5 * ss(-.05, .25, u)) * ss(1.02, .5, u)))
else:
    NHOM = [("ao", .80), ("kote", 1.05), ("day", .9), ("khuyu", 1.1), ("tekko", 1.15), ("khuyen", .8), ("gang", 1.)]; nh = [(THAP[k], CAO[k], t) for k, t in NHOM if k in THAP]; 
    if "gang" in THAP:          # phong to gang luc nuong: tia chi con xuat phat cach mat 6 / 2.5 = 2.4 mm, khong vuong ngon ben canh
        for o in THAP["gang"]: deform(o, lambda P, N: P * PHONG)
        for o in CAO["gang"]: o.scale = (PHONG,) * 3
        nh = [(a, b, t / PHONG) if a is THAP["gang"] else (a, b, t) for a, b, t in nh]; bpy.context.view_layer.update()
    o = nuong_bo("tay_thu" if THU else "tay", nh, CO, cage=float(arg("cage", .006)), khu_rang=1 if CO < 2048 else 2, ao=int(arg("ao", 24)))
    for L in CAO.values():
        for q in L: bpy.data.objects.remove(q)
    tra_ngon(o); mep_gap(o); o.name = o.data.name = "SAM_tay_l"; KET = [trong_so_nach(khop_ao_trong(x), "tay", x.name[-1]) for x in (o, lat_sang(o, "SAM_tay_r"))]
    if not THU and not CHI: finish("tay", KET, 12000)
    if "kiem" in AR or not THU: kiem_ho(KET)
bao("dung xong")


# ================================================================== 8. chup
CAN = dict(ca=dict(center=(.33, -.02, 1.22), width=.64, dir=(.35, -1, .15)), cas=dict(center=(.33, -.02, 1.22), width=.64, dir=(.45, 1, .2)), can=dict(center=(.33, -.02, 1.22), width=.64, dir=(1, -.15, .2)), vai=dict(center=(.24, .02, 1.40), width=.30, dir=(.5, -1, .35)), khuyu=dict(center=(.36, .03, 1.20), width=.24, dir=(.35, 1, -.05), theo="lowerarm_l"), khuyu2=dict(center=(.36, .0, 1.20), width=.26, dir=(.9, -.8, .1), theo="lowerarm_l"), cang=dict(center=(.415, -.075, 1.125), width=.26, dir=(.7, -.25, .6), theo="lowerarm_l"), cangt=dict(center=(.415, -.075, 1.125), width=.26, dir=(-.8, -.9, .1), theo="lowerarm_l"),
           mu=dict(center=(.505, -.20, 1.00), width=.20, dir=(.75, -.35, .55), theo="hand_l"), long=dict(center=(.505, -.20, .99), width=.20, dir=(-.75, .1, -.45), theo="hand_l"), mu_r=dict(center=(-.505, -.20, 1.00), width=.20, dir=(-.75, -.35, .55), theo="hand_r"), long_r=dict(center=(-.505, -.20, .99), width=.20, dir=(.75, .1, -.45), theo="hand_r"), khuyu_r=dict(center=(-.36, .03, 1.20), width=.26, dir=(-.35, 1, -.05), theo="lowerarm_r"),
           tren=dict(center=(0, 0, 1.2), width=1.3, dir=(-.62, -1, .16)), tren2=dict(center=(0, 0, 1.2), width=1.3, dir=(.7, -1, .16)), sau=dict(center=(0, 0, 1.2), width=1.3, dir=(.5, 1, .25)), nach_r=dict(center=(-.17, .0, 1.38), width=.34, dir=(-.15, -1, -.25), theo="clavicle_r"), nach_l=dict(center=(.17, .0, 1.38), width=.34, dir=(.15, -1, -.25), theo="clavicle_l"), nam_r=dict(center=(-.52, -.21, .985), width=.20, dir=(.5, -.6, -.6), theo="hand_r"), nam_r2=dict(center=(-.52, -.21, .985), width=.20, dir=(-.1, -1, -.1), theo="hand_r"), nam_l=dict(center=(.52, -.21, .985), width=.20, dir=(-.5, .6, -.5), theo="hand_l"), sau2=dict(center=(0, 0, 1.2), width=1.3, dir=(-.6, 1, .25)), truoc=dict(center=(0, 0, 1.2), width=1.3, dir=(0, -1, .1)))
bpy.context.view_layer.update()
if CHUP and "nguoi" in AR: nguoi()
if CHUP and arg("bo"): [load_part(b) for b in arg("bo").split(",")]
for c in CHUP: ten, the = (c.split("@") + ["goc"])[:2]; shoot("tay_%s_%s%s" % (ten, the, "_n" if CAO_ else ""), ten if ten in VIEW else "front", px=int(arg("px", 900)), the=the, compare=False, **({} if ten in VIEW else CAN[ten]))
bao("XONG HET")
