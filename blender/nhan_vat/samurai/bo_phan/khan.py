"""Khan vai tim xam bac mau cua samurai: lop trum ham (mep vat cheo chu V tu thai duong xuong cam, vien vai cu bac trang), hai vong quan co long gap nep, duoi khan giat vao trong giap nguc.
Mat la mot ho toi: mat na vai den keo len song mui + khan trum den phu kin chan may, chi con khe mat cao khoang 1 cm (nhin thay bong toi va duong vien sang quanh mat, nhu anh 09, 16, 24, 33). Yem trong om sat da tu vai len toi sau gay: dau ngua hay cui thi cho ho ra van la vai.
Nep vai la nep THAT: ba vong vai va duoi khan duoc mo phong vai roi len vai nguoi (co lop ao va mep giap nguc lam vat can), ket qua cat o tex/khan_sim.npz; ban thap la mot luoi tham so (goc quanh co, doc tu mep mat xuong nguc) ep len mat ngoai cua dong vai.
Chay:  python chay.py bo_phan/khan.py [sim (mo phong lai)] [xem (chup ban cao, khong nuong)] [nuong=1024] [chup=the:goc,...]"""
import sys; sys.argv += [] if "--" in sys.argv else ["--"]
from om_nguoi import *; from vat_lieu import *; import om_nguoi as ON; _T, _W, _TEN = ON._T, ON._W, ON._TEN
AR = sys.argv[sys.argv.index("--") + 1:]; arg = lambda k, d=None: next((a.split("=", 1)[1] for a in AR if a.startswith(k + "=")), d); bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)
reset(); SIM = os.path.join(TEX, "khan_sim.npz"); CO = int(arg("nuong", 2048)); PI = np.pi
gs = lambda x, w: np.exp(-(np.asarray(x, float) / w) ** 2)
trn = lambda a: (np.asarray(a) + PI) % (2 * PI) - PI          # goc ve -pi..pi


# ================================================================== 1. nguoi o cac lat ngang.   goc a: 0 truoc mat (-Y), + ve ben TRAI nhan vat (+X), pi sau gay
cy = lambda z: np.interp(z, [1.40, 1.50, 1.56, 1.62, 1.70], [.005, .005, -.004, -.018, -.016])
huong = lambda a: np.stack([np.sin(a), -np.cos(a), 0 * np.asarray(a)], -1)


def ban_kinh(z, n=180, loi=True):
    """Ban kinh mat cat ngang dau / co o cao do z theo n goc; loi: bao loi (vai cang qua cho lom)."""
    a = np.arange(n) / n * 2 * PI; D = huong(a); c = V(0, cy(z), z); r = np.zeros(n)
    for i, d in enumerate(D): h = BVH.ray_cast(Vector(c + d * .125), Vector(-d), .125); r[i] = .125 - h[3] if h[0] is not None else np.nan
    ok = ~np.isnan(r); r = np.interp(np.arange(n), np.nonzero(ok)[0], r[ok], period=n)
    if loi:          # ham do cua bao loi: max theo huong roi giao cac nua mat phang
        P = D[:, :2] * r[:, None]; h = (P @ D[:, :2].T).max(0); C = D[:, :2] @ D[:, :2].T; r = np.where(C > .02, h[None] / np.maximum(C, .02), 9).min(1)
    return r


ZB = np.linspace(1.50, 1.76, 53); RB = np.stack([ban_kinh(z) for z in ZB]); AB = np.arange(180) / 180 * 2 * PI
def rb(a, z):
    """Ban kinh bao loi tai goc a, cao z (noi suy hai chieu)."""
    a, z = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float)); j = (a % (2 * PI)) / (2 * PI) * 180; j0 = np.floor(j).astype(int) % 180; fj = j - np.floor(j); k = np.clip((z - ZB[0]) / (ZB[1] - ZB[0]), 0, len(ZB) - 1.001); k0 = k.astype(int); fk = k - k0; f = lambda u, v: RB[u, v % 180]
    return (f(k0, j0) * (1 - fj) + f(k0, j0 + 1) * fj) * (1 - fk) + (f(k0 + 1, j0) * (1 - fj) + f(k0 + 1, j0 + 1) * fj) * fk


def z_mep(a): b = np.abs(trn(a)); return np.interp(np.degrees(b), [0, 14, 30, 48, 66, 82, 100, 180], [1.6125, 1.6135, 1.6175, 1.6310, 1.6620, 1.6880, 1.6960, 1.6960])          # mep tren lop che mat


# ------------------------------------------------------------------ khuon mat: ba duong mep quanh khe mat
def z_hem(a): b = np.degrees(np.abs(trn(a))); return np.interp(b, [0, 5, 12, 24, 38, 52, 66, 82, 100, 180], [1.5815, 1.5835, 1.5900, 1.6060, 1.6270, 1.6480, 1.6690, 1.6880, 1.6960, 1.6960])          # mep vat chu V cua lop trum ham (cat lai tu dong vai mo phong)
def z_na(a): b = np.degrees(np.abs(trn(a))); return np.interp(b, [0, 6, 14, 24, 32, 40, 50, 70, 180], [1.6605, 1.6602, 1.6592, 1.6603, 1.6618, 1.6632, 1.6665, 1.6680, 1.6680])          # mep tren mat na: song mui, duoi mi mat, cheo len thai duong
def z_trum(a): b = np.degrees(np.abs(trn(a))); return np.interp(b, [0, 6, 12, 20, 26, 32, 38, 44, 58, 68, 78, 92, 180], [1.6652, 1.6663, 1.6690, 1.6695, 1.6670, 1.6622, 1.6575, 1.6540, 1.6550, 1.6650, 1.6760, 1.6850, 1.6850])          # mep duoi khan trum: duoi long may


# ================================================================== 2. mo phong
TL = 10.          # phong to khi mo phong (bo giai vai on dinh hon o co lon)
def vat_can():
    """Nguoi + lop ao + mep giap nguc: vat can cua vai."""
    z, y = P_[:, 2], P_[:, 1]; truoc = ss(.02, -.03, y); dinh = 1.425 * truoc + 1.455 * (1 - truoc); d = .0025 + .0085 * ss(1.535, 1.50, z); d = np.maximum(d, .022 * ss(.070, .085, np.abs(P_[:, 0])) * ss(1.545, 1.525, z)); d = np.maximum(d, .026 * ss(dinh + .004, dinh - .006, z) * ss(.14, .10, np.abs(P_[:, 0]))); k = (z > 1.25) & (np.abs(P_[:, 0]) < .30)
    f = np.array([t for t in _T.tolist() if all(k[v] for v in t)]); u, f = np.unique(f, return_inverse=True); return mesh("can", (P_ + N_ * d[:, None])[u] * TL, f.reshape(-1, 3).tolist())


def luoi_kin(X): m, n = X.shape[:2]; return [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(m - 1) for j in range(n)]


def manh_mat(n=156, m=40):
    """Lop che mat: tu mep duoi mui, sat ham, qua cam roi that vao co."""
    def bac(r, z):          # vai cang tu mui xuong cam: bao loi theo chieu doc, khong hien moi
        for _ in range(60): q = .5 * (np.roll(r, 1, 0) + np.roll(r, -1, 0)); q[0], q[-1] = r[0], r[-1]; r = np.where(z > 1.557, np.maximum(r, q), r)
        return r
    a = np.arange(n) / n * 2 * PI; zt = z_mep(a); RR = bac(np.stack([rb(a, np.maximum(zt + (1.557 - zt) * u, 1.557)) for u in np.linspace(0, 1, 24)]), np.linspace(2, 1.5575, 24)[:, None]); dz = np.linspace(0, 1, m); X = np.empty((m, n, 3)); zd = np.interp(np.degrees(np.abs(trn(a))), [0, 60, 100, 180], [1.455, 1.500, 1.535, 1.490])
    for i, t in enumerate(dz):
        z = zt + (zd - zt) * t; uu = np.clip((zt - z) / (zt - 1.557), 0, 1) * 23; u0 = np.minimum(uu.astype(int), 22); j = np.arange(n); r = RR[u0, j] * (1 - uu + u0) + RR[u0 + 1, j] * (uu - u0) + .0045 + .004 * ss(0, .12, t); co = rb(a, np.clip(z, 1.50, 1.557)) + .030; r = r + (np.minimum(co, r) - r) * ss(1.560, 1.515, z); r = r + .005 * np.sin(t * 15 + 1.5 * np.sin(a)) * ss(.45, .65, t); X[i] = huong(a) * r[:, None]; X[i, :, 1] += cy(np.maximum(z, 1.557)); X[i, :, 2] = z
    return X


def manh_quan(n, m, r0, rong, zc, lech, pha, gap=2.0, bien=.020, day=.012):
    """Mot vong quan co: vong kin be rong `rong`, xep gap san theo duong luon (gap nep, bien do `bien`), nghieng theo `lech` (ben trai cao hon / thap hon), truoc thap hon."""
    a = np.arange(n) / n * 2 * PI; t = np.linspace(0, 1, m); X = np.empty((m, n, 3)); cao = rong * .52; c, s = np.cos(a), np.sin(a); zg = zc - .036 * ((1 + c) / 2) ** 1.3 + .016 * s ** 2 + lech * s
    for i, q in enumerate(t):
        z = zg + cao * (.5 - q); r = np.where(c > 0, r0[1], r0[2]) * c ** 2 + r0[0] * s ** 2 + bien * np.sin(2 * PI * gap * q + pha + .9 * np.sin(a + pha)) + day * (q - .3) + .004 * np.sin(5 * a + 3 * q + pha); X[i] = huong(a) * r[:, None]; X[i, :, 1] += -.004; X[i, :, 2] = z
    return X


def manh_duoi(n=22, m=40):
    """Duoi khan: tu trong vong quan di xuong, hoi cheo sang trai, chui vao sau giap nguc."""
    C = np.array([(-.018, -.136, 1.530), (-.010, -.142, 1.505), (.002, -.138, 1.475), (.012, -.124, 1.450), (.019, -.097, 1.428), (.022, -.0935, 1.405), (.023, -.0965, 1.385)]); C = deu(C, m); w = np.interp(np.linspace(0, 1, m), [0, .3, 1], [.050, .066, .074]); x = np.linspace(-.5, .5, n); T = nm(np.gradient(C, axis=0)); N = nm(np.cross(T, (1., 0, 0))); N = N * np.sign(-N[:, 1:2]); B = nm(np.cross(N, T)); B = B * np.sign(B[:, :1])
    return C[:, None] + B[:, None] * (x[None] * w[:, None])[..., None] + N[:, None] * (.0035 * np.cos(x * 15 + np.linspace(0, 2, m)[:, None]) - .010 * (x[None] * 2) ** 2 * .6)[..., None]


def mo_phong(khung=110):
    M = [manh_mat(), manh_quan(160, 34, (.090, .112, .084), .150, 1.566, .010, .6), manh_quan(176, 36, (.110, .134, .102), .165, 1.560, -.018, 2.4)]; Vs, F, mau, k = [], [], [], 0; ghim = []
    for i, X in enumerate(M):
        m, n = X.shape[:2]; f = luoi_kin(X) ; F += [tuple(q + k for q in p) for p in f]; g = np.zeros((m, n))
        if i == 0: g[0] = 1; g[1] = .9; g[2] = .5
        ghim.append(g.ravel()); Vs.append(X.reshape(-1, 3)); k += m * n
    V0 = np.vstack(Vs); ghim = np.concatenate(ghim); o = mesh("vai", V0 * TL, F); b = vat_can(); s = bpy.context.scene; s.gravity = (0, 0, -9.8); s.frame_start, s.frame_end = 1, khung
    g = o.vertex_groups.new(name="ghim"); [g.add(np.nonzero(ghim == v)[0].tolist(), float(v), "REPLACE") for v in np.unique(ghim) if v > 0]
    b.modifiers.new("va", "COLLISION"); b.collision.thickness_outer = .012; b.collision.thickness_inner = .1; b.collision.cloth_friction = 12.; b.collision.damping = .6
    c = o.modifiers.new("v", "CLOTH"); q = c.settings; q.quality = 8; q.mass = .35; q.air_damping = 2.; q.tension_stiffness = q.compression_stiffness = 22; q.shear_stiffness = 8; q.bending_stiffness = 5.; q.tension_damping = q.compression_damping = 12; q.shear_damping = 8; q.bending_damping = 1.; q.vertex_group_mass = "ghim"; q.pin_stiffness = 3.
    d = c.collision_settings; d.use_collision = True; d.distance_min = .012; d.collision_quality = 4; d.friction = 12; d.use_self_collision = True; d.self_distance_min = .024; d.self_friction = 9; c.point_cache.frame_start, c.point_cache.frame_end = 1, khung
    for f in range(1, khung + 1):
        s.frame_set(f)
        if f % 20 == 0: bao("khung", f)
    dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg); P = np.empty(len(e.data.vertices) * 3, np.float32); e.data.vertices.foreach_get("co", P); P = P.reshape(-1, 3) / TL; assert np.isfinite(P).all()
    np.savez_compressed(SIM, P=P, V0=V0, co=np.array([X.shape[:2] for X in M])); [bpy.data.objects.remove(x) for x in (o, b)]; bao("mo phong xong", P.min(0).round(3), P.max(0).round(3))


if "sim" in AR or not os.path.exists(SIM): mo_phong(int(arg("khung", 90)))
Z = np.load(SIM); MANH, k = [], 0
for m, n in Z["co"]: MANH.append(Z["P"][k:k + m * n].reshape(m, n, 3).astype(float)); k += m * n
if "xemsim" in AR:
    ng = nguoi(); M4 = [Nut("m%d" % i).xong(c, .85) for i, c in enumerate([(.25, .2, .3), (.35, .25, .25), (.22, .30, .35), (.35, .33, .2)])]; ds = []
    for i, X in enumerate(MANH): o = grid("v%d" % i, X, M4[i], wrap=i < 3); subdiv(o, 1); ds.append(o)
    for t, d in (("f", (0, -1, .05)), ("q", (-.8, -1, .2)), ("s", (1, -.1, .1)), ("b", (.3, 1, .3))): shoot("khan_sim_" + t, center=(0, -.02, 1.55), width=.46, dir=d, the="goc", px=700)
    sys.exit(0)


# ================================================================== 3. ban cao: lam min, duoi khan, day that, soi xo
def normals_luoi(X, kin):
    """Phap tuyen luoi, quay ra xa truc co."""
    Y = np.concatenate([X[:, -1:], X, X[:, :1]], 1) if kin else X; N = np.cross(np.gradient(Y, axis=1), np.gradient(Y, axis=0)); N = nm(N[:, 1:-1] if kin else N); h = X - np.stack([0 * X[..., 0], cy(X[..., 2]), X[..., 2]], -1); return N * (1 if (N * h).sum() > 0 else -1)


def luoi_mem(X, n, kin=True):
    """Lam mem luoi (m, n, 3), giu nguyen hai mep tren / duoi."""
    for _ in range(n):
        Y = .5 * (np.roll(X, 1, 1) + np.roll(X, -1, 1)) if kin else np.concatenate([X[:, :1], .5 * (X[:, 2:] + X[:, :-2]), X[:, -1:]], 1); X = .5 * X + .5 * Y; Y = X.copy(); Y[1:-1] = .5 * (X[2:] + X[:-2]); X = .5 * X + .5 * Y
    return X


import vat_lieu as VL; _mem = VL._mem
def cay(*X, kin=True):
    """BVH cua cac luoi vai."""
    V_, F_, k = [], [], 0
    for A in X: m, n = A.shape[:2]; V_ += A.reshape(-1, 3).tolist(); F_ += [tuple(int(j) + k for j in q) for q in VL._o(m, n, kin)[0]]; k += m * n
    return BVHTree.FromPolygons(V_, F_)


def ngoai_lop(X, B, d, kin=None):
    """Day cac diem cua luoi X ra (theo huong tia ngang tu truc co) cho cach cac lop ben trong B it nhat d met (d: so hoac mang)."""
    Y = np.array(X, float); S = Y.reshape(-1, 3); d = np.broadcast_to(np.asarray(d, float), Y.shape[:-1]).ravel()
    for i, p in enumerate(S):
        c = V(0, cy(p[2]), p[2]); e = p - c; l = np.linalg.norm(e); e = e / (l + 1e-9); t = 0.
        for b in B:
            h = b.ray_cast(Vector(c + e * .16), Vector(-e), .16)
            if h[0] is not None: t = max(t, .16 - h[3])
        if t and l < t + d[i]: S[i] = c + e * (t + d[i])
    return Y


def cat_mep(X):
    """Cat bo phan tren cua lop trum ham theo duong z_hem, chia lai hang tu mep moi xuong."""
    m, n = X.shape[:2]; Y = np.empty_like(X); a = np.arange(n) / n * 2 * PI; zh = z_hem(a)
    for j in range(n): z = np.minimum.accumulate(X[:, j, 2]); i0 = np.interp(-min(zh[j], z[0]), -z[:22], np.arange(22)); q = np.linspace(i0, m - 1, m); Y[:, j] = np.stack([np.interp(q, np.arange(m), X[:, j, k]) for k in range(3)], 1)
    return Y


def mat_na(na=150, nv=34):
    """Mat na vai den: cang tu song mui qua go ma ra thai duong, buong thang xuong duoi cam (mep duoi lot trong lop trum ham)."""
    a = np.radians(np.linspace(-82, 82, na)); zt, zd = z_na(a), np.minimum(z_hem(a) - .016, z_na(a) - .014); t = np.linspace(0, 1, nv)[:, None]; Z = zt + (zd - zt) * t; R = rb(a[None], Z)
    for _ in range(90): q = .5 * (np.roll(R, 1, 0) + np.roll(R, -1, 0)); q[0], q[-1] = R[0], R[-1]; R = np.maximum(R, q)          # vai cang theo chieu doc: mui -> cam
    for _ in range(3): q = R.copy(); q[:, 1:-1] = .5 * R[:, 1:-1] + .25 * (R[:, 2:] + R[:, :-2]); R = np.maximum(q, R - .0006)
    b = np.degrees(np.abs(a))[None]; n1 = gs(t - .30 - .18 * (b / 60) ** 1.3, .030) + .8 * gs(t - .52 - .10 * (b / 60), .035) + .7 * gs(t - .74 + .10 * (b / 60), .04) + .6 * gs(t - .12 - .30 * (b / 55), .03); R = R + .0030 + .0017 * n1 * ss(4, 16, b) * ss(70, 45, b) + .0006 * np.sin(a[None] * 9 + t * 7) * ss(0, .2, t); X = huong(a)[None] * R[..., None]; X[..., 1] += cy(Z); X[..., 2] = Z; return X


def khan_dau(na=150, nv=26):
    """Khan trum den duoi mu: quan ngang tran, mep duoi sat long may, hai ben lot trong lop trum ham; phia tren khuat trong long mu."""
    a = np.arange(na) / na * 2 * PI; b = np.degrees(np.abs(trn(a)))[None]; z0 = z_trum(a); t = np.linspace(0, 1, nv)[:, None]; Z = z0 + (1.752 - z0) * t; R = rb(a[None], np.where(b < 62, np.maximum(Z, 1.6850), Z)); R = np.maximum(R, rb(a[None], Z)); R[:6] = _mem(R[:6].T, 4, True).T          # truoc tran vai buong thang tu go may xuong, khong lom vao ho mat
    A = a[None]; nep = np.sin((Z - 1.66) * 260 + 2.6 * np.sin(A * 1.0 + .9) + 1.5 * np.sin(A * 2 + 2.1)) * ss(.02, .12, t) * (.45 + .55 * np.sin(A * 1.5 + Z * 60 + 1.)); R = R + .0050 - .0018 * ss(56, 70, b) * (Z < 1.70) + .0030 * ss(1.700, 1.735, Z) + .0013 * nep + .0007 * np.cos(A * 7) * ss(.3, .7, t); X = huong(a)[None] * R[..., None]; X[..., 1] += cy(Z); X[..., 2] = Z; return X


NA, DAU = mat_na(), khan_dau(); DAU = ngoai_lop(DAU, [cay(NA, kin=False)], np.where(DAU[..., 2] < 1.70, .0016, 0.)); B_DEN = [cay(NA, kin=False), cay(DAU), BVH]


def sat_da(X):
    """Keo mep vat cua lop trum ham ve sat hai lop vai den (hoac da), bao loi de lai khe ho truoc tai."""
    m, n = X.shape[:2]; a = np.arange(n) / n * 2 * PI; Y = X.copy(); D = huong(a)
    for i in range(14):
        z = X[i, :, 2]; k = ss(14, 2, i); r = np.hypot(X[i, :, 0], X[i, :, 1] - cy(z)); t = np.zeros(n)
        for j, d in enumerate(D):
            c = V(0, cy(z[j]), z[j])
            for B in B_DEN:
                h = B.ray_cast(Vector(c + d * .125), Vector(-d), .125)
                if h[0] is not None: t[j] = max(t[j], .125 - h[3] + .0030)
        t = np.where(t > 0, np.minimum(t, r), r); t = np.maximum(_mem(t[:, None], 6, True)[:, 0], t - .0008); t = r + (t - r) * k; Y[i, :, :2] = D[:, :2] * t[:, None]; Y[i, :, 1] += cy(z)
    return Y


def nep_cang(X):
    """Nep cang cua lop che mat: toa tu hai ben canh mui / cam, hoi tu ve cho buoc sau tai."""
    m, n = X.shape[:2]; a = trn(np.arange(n) / n * 2 * PI); b = np.degrees(np.abs(a)); t = np.linspace(0, 1, m)[:, None]; N = normals_luoi(X, True); h = np.zeros((m, n)); R = np.random.default_rng(4)
    for i, t0 in enumerate((.10, .20, .31, .43, .56, .70, .85)):
        for s in (1, -1): q = np.clip(b / 105, 0, 1); lech = R.normal(0, .025); tk = t0 + lech + (.40 + .10 * (t0 - .4) - t0 - lech) * q ** 1.25 + .012 * np.sin(a * 5 + i * 2 + s); be = .020 + .014 * (1 - q); h += (np.sign(a) * s > 0) * gs(t - tk[None], be[None]) * (R.uniform(.55, 1.15) * np.interp(b, [0, 8, 28, 70, 110, 135], [0, .15, .75, 1, .7, 0]))[None]
    for c, k, r in ((.50, .9, .045), (.66, 1., .05)): h += k * gs(t - c - .10 * (1 - np.cos(a))[None], r) * ss(40, 8, b)[None]          # hai nep ngang duoi cam
    return X + N * (.0026 * h * ss(0, .07, t))[..., None]


def ha_gay(X, sau=.016):
    """Vong quan: nua duoi o sau gay ru xuong them cho phu toi co ao, ap ra ngoai lop ao."""
    m, n = X.shape[:2]; a = np.arctan2(X[..., 0], -(X[..., 1] - cy(X[..., 2]))); b = np.degrees(np.abs(a)); z = X[..., 2]; k = ss(70, 130, b) * ss(1.555, 1.505, z); Y = X.copy(); Y[..., 2] -= sau * k; i = k > .01; Y[i] = ra_ngoai(Y[i], .0165); return Y


CHE, Q1, Q2 = MANH[:3]; CHE = nep_cang(sat_da(cat_mep(luoi_mem(CHE, 4)))); CHE[:30] = ngoai_lop(CHE[:30], B_DEN[:2], .0022); Q1, Q2 = luoi_mem(Q1, 2), ha_gay(luoi_mem(Q2, 2))
def no_gay(X, no=float(arg("no", .010)), len_=float(arg("len", .010))):
    """Hai ben va sau gay: vong quan no ra `no` met (khong gan mat trong che gay hon 2 cm), che bot khe nhin xuyen giua mep che gay va vai. Duoi z 1.51 giu nguyen: co ao sau gay (co_gay trong giap.py) do theo khan o do."""
    c = np.stack([0 * X[..., 0], cy(X[..., 2]), X[..., 2]], -1); d = nm((X - c) * (1, 1, 0)); z = X[..., 2]; r = np.linalg.norm((X - c)[..., :2], axis=-1); y = X[..., 1] - c[..., 1]; b = np.degrees(np.abs(np.arctan2(X[..., 0], -y))); k = ss(62, 98, b) * ss(1.508, 1.532, z) * ss(1.592, 1.552, z) * ss(.070, .100, r)
    m = SAM["mu"]; t = np.clip((1.702 - z) / (1.702 - m["gay_duoi"]), 0, 1) ** 1.14; rx, ry = m["rx"] + .0045 + (m["gay_rong"] - m["rx"] - .0045) * t, m["ry_sau"] + .0045 + .0475 * t; tran = r / np.sqrt((X[..., 0] / rx) ** 2 + (np.maximum(X[..., 1] - m["tam"][1], 0) / ry) ** 2 + 1e-9) - .020          # mat trong che gay theo huong tia
    return X + d * np.clip(no * k, 0, np.maximum(tran - r, 0))[..., None] + V(0, 0, 1) * (len_ * k)[..., None]
Q1, Q2 = no_gay(Q1), no_gay(Q2)


def duoi_khan(nu=26, nv=70):
    """Duoi khan: chui ra duoi mep vong tren, ru truoc nguc, phan cuoi giat vao sau mep giap nguc; nep doc don o dau tren."""
    B = cay(CHE, Q1, Q2); v, u = np.linspace(0, 1, nv), np.linspace(-1, 1, nu); z = np.interp(v, [0, 1], [1.528, 1.378]); xc = np.interp(v, [0, .35, .7, 1], [-.010, .004, .024, .030]); w = np.interp(v, [0, .2, .55, 1], [.015, .020, .031, .037]); Y = np.empty((nv, nu)); X = xc[:, None] + w[:, None] * u[None]
    for i in range(nv):
        for j in range(nu):
            h = B.ray_cast(Vector((X[i, j], -.4, z[i])), Vector((0, 1, 0)), .37); y = -.4 + h[3] if h[0] is not None else 0.; q = BVH.ray_cast(Vector((X[i, j], -.4, z[i])), Vector((0, 1, 0)), .5); Y[i, j] = min(y if z[i] > 1.452 else 0., -.4 + q[3] - .0135 if q[0] is not None else 0.)
    for k in range(28): T = Y.copy(); T[1:-1] = .5 * (Y[2:] + Y[:-2]); T[:, 1:-1] = .5 * T[:, 1:-1] + .25 * (T[:, 2:] + T[:, :-2]); Y = np.where((z > 1.447)[:, None], np.minimum(Y, T), np.where((z < 1.424)[:, None], Y, T))          # vai cang bac qua nep, khong lun vao khe
    f = 3.2 * u[None] + .5 * np.sin(v * 5)[:, None]; nep = (.0052 * np.cos(f * 1.9 + .6) + .0022 * np.cos(f * 4.1 + 1 + v[:, None] * 2)) * ss(1., .45, v)[:, None] * ss(1, .8, np.abs(u))[None] * np.interp(v, [0, .2, 1], [1.1, 1., .35])[:, None]; Y = Y - .0032 - nep.clip(-.0026, 9) - .0012 * ss(.8, 1, np.abs(u))[None] * 0; chui = ss(.10, 0, v)[:, None] * .016; zz = z[:, None] + .004 * np.sin(u * 2.2 + .5)[None] * ss(.3, 0, v)[:, None]; return np.stack([X + (.0022 * np.sin(v * 15 + 1)[:, None] + .0014 * np.sin(v * 33)[:, None] * np.sign(u)[None]) * (np.abs(u) ** 3)[None], Y + chui, np.broadcast_to(zz, X.shape)], -1)


DUOI = duoi_khan()
def yem(na=96, nv=22):
    """Lop vai trong om sat da (an dung theo da): tu duoi co ao len toi chan toc sau gay, lot trong vong quan. Dau ngua / cui lam vong quan xo lech thi cho ho ra van la vai, khong phai da."""
    a = np.arange(na) / na * 2 * PI; b = np.abs(trn(a)); X = np.empty((nv, na, 3)); D = huong(a); bd = np.degrees(b)
    zt = np.interp(bd, [0, 40, 75, 100, 125, 180], [1.500, 1.515, 1.560, 1.585, 1.598, 1.602]); dai = np.interp(bd, [0, 40, 75, 95, 125, 180], [.122, .114, .100, .108, .150, .176])          # do dai tu co xuong
    for j in range(na):          # truot tren mat da: tu diem tren co di xuong theo huong D
        c = V(0, cy(zt[j]), zt[j]); q, n, *_ = BVH.find_nearest(Vector(c + D[j] * .06)); P = np.array(q)
        for i in range(nv): X[i, j] = P; n = np.array(n); g = V(D[j][0], D[j][1], -.55); g = nm(g - n * (g @ n)); q, n, *_ = BVH.find_nearest(Vector(P + g * dai[j] / (nv - 1))); P = np.array(q)
    X = luoi_mem(X, 16); sau = np.broadcast_to(b > 2.2, X.shape[:2])
    for _ in range(80): X[..., 1] = np.where(sau, np.maximum(X[..., 1], .5 * (np.roll(X[..., 1], 1, 1) + np.roll(X[..., 1], -1, 1))), X[..., 1])          # vai bac qua ranh song lung
    X = luoi_mem(X, 4); day = .0048 + .0070 * ss(1.545, 1.505, X[..., 2])
    for d in np.linspace(.2, 1, 4): S = X.reshape(-1, 3); X = np.stack([ra_ngoai(p[None], e)[0] for p, e in zip(S, (day * d).ravel())]).reshape(X.shape)
    X = X - normals_luoi(X, True) * (.0088 * ss(.70, 1., np.linspace(0, 1, nv)))[:, None, None]; return X          # mep ngoai chui xuong duoi lop ao


YEM = yem()
mau_ = lambda ten, sang=1., **k: it_bong(VL._vai(ten, "#2A2430", "#62586A", "#978D9E", 0, .00125, .55, .20, 0., None, .75, sang=sang, nhat=.60, chi=("#3A3440", "#8A8092"), **k), .2)
VAI = it_bong(VL._vai("KhanVai", "#2A2430", "#62586A", "#978D9E", 0, .00125, .55, .24, 0., None, .75, nhat=.60, chi=("#3A3440", "#8A8092"), vien=("#5A5146", "#9C9280", "#CFC6B2")), .2); SOI = mau_("KhanSoi", 1.18); DEN = it_bong(VL._vai("KhanDen", "#060508", "#111014", "#26232A", 0, .00125, .55, .10, 0., None, .7, nhat=.34, chi=("#141217", "#3A3640")), .15)          # VAI: thuoc tinh vien_ = vien vai bac trang o mep vat; DEN: mat na + khan trum


def toi_sau(m):
    """Nhan mau vai voi mau toi theo thuoc tinh sau_ (1 = nua sau, ra khoang khan_toi; 0 = tim nhat duoi cam)."""
    t = m.node_tree; p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED").inputs["Base Color"]; n = t.nodes.new("ShaderNodeMix"); n.data_type, n.blend_type = "RGBA", "MULTIPLY"; a = t.nodes.new("ShaderNodeAttribute"); a.attribute_name = "sau_"; t.links.new(a.outputs["Fac"], n.inputs[0]); t.links.new(p.links[0].from_socket, n.inputs[6]); n.inputs[7].default_value = (.27, .265, .285, 1.); t.links.new(n.outputs[2], p); return m
VAI, SOI = toi_sau(VAI), toi_sau(SOI)
def ve_sau(o): P = verts(o); b = np.degrees(np.abs(np.arctan2(P[:, 0], -(P[:, 1] - cy(P[:, 2]))))); return paint(o, "sau_", ss(38, 88, b + 9 * fbm(P, 13, 3, seed=77)))          # chi truoc cam con tim nhat, hai ben chuyen mem


def soi_xo(mep, N, trong, buoc=.0021, seed=0, dai=(.004, .012)):
    """Soi vai tua ra khoi mep: mep (k, 3) duong mep, N phap tuyen ngoai, trong: huong tu mep di vao trong tam vai. -> danh sach duong soi"""
    R = np.random.default_rng(seed); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mep, axis=0), axis=1))]; T = nm(np.gradient(mep, axis=0)); D = []
    for s in np.arange(.002, L[-1], buoc):
        if perlin(np.array([[s * 70, seed * 3.7, 0]]))[0] + R.uniform(-.55, .55) < .02: continue          # tua tung cum, khong deu nhu rang luoc
        s = s + R.uniform(-.5, .5) * buoc; i = min(int(np.searchsorted(L, s)), len(mep) - 1); p, n, t, o = mep[i], N[i], T[i], -nm(trong[i]); d = dai[0] + (dai[1] - dai[0]) * R.random() ** 2.4; d *= 1.8 if R.random() < .06 else 1; k = R.normal(0, .85); g = R.normal(0, .8); q = np.linspace(-.35, 1, 7)[:, None]; D.append(p + n * .0009 + o * q * d + t * (k * q ** 2 * d) + n * (.0012 * np.sin(q * 3 + g * 5)) + V(0, 0, -1) * (.35 * d * q.clip(0) ** 2))
    return D


def khoang_hem(P): a = np.arctan2(P[:, 0], -(P[:, 1] - cy(P[:, 2]))); return (P[:, 2] - z_hem(a)).clip(0) * .8          # do cao tren mep vat (bong toi sat vien)


def ban_cao():
    """Ca bon tam vai thanh luoi day 1.2 mm co det, nep, soi xo. -> {ten: [vat]}"""
    H = {}
    for ten, X, kin, sd in (("che", CHE, True, 1), ("q1", Q1, True, 2), ("q2", Q2, True, 3), ("duoi", DUOI, False, 4), ("yem", YEM, True, 5), ("dau", DAU, True, 6), ("na", NA, False, 7)):
        m, n = X.shape[:2]; o = grid(ten, X, None, wrap=kin); o = subdiv(o, 1 if ten in ("yem", "dau", "na") or "xem" in AR else 2); P = verts(o); k = len(P); u = np.empty(len(o.data.loops) * 2, np.float32); o.data.uv_layers[0].data.foreach_get("uv", u); u = u.reshape(-1, 2); L, W = (VL._dai(X, 1, kin)[:, -1].mean(), VL._dai(X, 0)[-1].mean()); vi = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get("vertex_index", vi); uu, vv = np.zeros(k), np.zeros(k); uu[vi] = u[:, 0]; vv[vi] = u[:, 1]
        c = np.ones((len(vi), 4), np.float32); c[:, 0] = u[:, 0] * L; c[:, 1] = u[:, 1] * W; o.data.color_attributes.new("uv_m", "FLOAT_COLOR", "CORNER").data.foreach_set("color", c.ravel())
        E = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", E); a, b = E[::2], E[1::2]; dg = np.maximum(np.bincount(a, minlength=k) + np.bincount(b, minlength=k), 1).astype(float); N = normals(o); S = VL._lang(P, a, b, dg, 90); h = np.einsum("ij,ij->i", P - S, N) / .0022; h = VL._lang(h[:, None], a, b, dg, 3)[:, 0]; s_ = np.einsum("ij,ij->i", N, P - V(0, 0, 0) * (1, 1, 0) * 1 - np.c_[0 * P[:, 0], 0 * P[:, 0] + cy(P[:, 2]), P[:, 2]]); sg = 1. if s_.sum() > 0 else -1.
        if sg < 0: o.data.flip_normals(); N = -N; h = -h
        ve_nep(o, h.clip(-1.3, 1.1)); dm = vv * W if ten != "duoi" else np.minimum(uu, 1 - uu) * L; dm2 = (1 - vv) * W if ten != "duoi" else dm; d = np.minimum(dm, dm2); ch = 0 * d
        kh, ch = khau(dm - .0065, uu * L if ten != "duoi" else vv * W, .0052, .62, .0007) if ten in ("che", "q2") else (0 * d, 0 * d); deform(o, lambda P, N: P + N * (kh * .0005 + .0007 * ss(.0062, .0045, dm) * (ten in ("che", "q2")) + .00045 * fbm(P, 75, 4, seed=sd) + .0006 * fbm(P, 28, 3, seed=sd + 9))[:, None]); paint(o, "chi_", ch)
        if ten == "che":          # vien vai nhat may gap mep, mon tung doan
            q = fbm(P, 38, 4, seed=21); vi_ = ss(.0080, .0068, dm + .0014 * q) * (1 - .62 * ss(.02, .30, fbm(P, 17, 5, seed=22))); paint(o, "vien_", vi_); deform(o, lambda P, N: P + N * (.0012 * np.sqrt(np.clip(1 - ((dm - .0040) / .0042) ** 2, 0, 1)))[:, None])
        if ten in ("na", "dau"): paint(o, "khe_", (.75 * ss(.014, .002, khoang_hem(P))) * (ten == "na") + .55 * ss(.3, .8, vv) * (ten == "dau"))
        if ten == "yem": paint(o, "khe_", np.full(k, .30))
        md = o.modifiers.new("d", "SOLIDIFY"); md.thickness = .0011; md.offset = -1; apply(o); mon(o, nho=2., to=9., canh=.55, khe=.75); o.data.materials.append(DEN if ten in ("na", "dau") else VAI); H[ten] = [o]; ten in ("che", "q1", "q2", "yem") and ve_sau(o)
        if ten in ("yem", "dau", "na"): continue
        G = normals_luoi(X, kin) * (1. if True else 1.); D = []
        if ten == "duoi": D += soi_xo(X[:, 0], G[:, 0], X[:, 2] - X[:, 0], .0016, 11) + soi_xo(X[:, -1], G[:, -1], X[:, -3] - X[:, -1], .0016, 12)
        elif ten == "che": D += soi_xo(np.vstack([X[0], X[0][:1]]), np.vstack([G[0], G[0][:1]]), np.vstack([X[2] - X[0], X[2][:1] - X[0][:1]]), .0034, 13, (.002, .0055))
        else: D += soi_xo(X[-1], G[-1], X[-3] - X[-1], .0022, 14 + sd, (.003, .010)) + soi_xo(X[0], G[0], X[2] - X[0], .0026, 24 + sd, (.003, .008))
        t = join([tube("s", q, np.linspace(.00030, .00016, len(q)), 5) for q in D], ten + "_soi"); t.data.materials.append(SOI); H[ten].append(t); ten == "duoi" or ve_sau(t)
    return H


# ================================================================== 4. ban thap
GOC_ = np.concatenate([np.interp(np.linspace(0, 1, 23), np.linspace(0, 1, 6), [0, 29, 60, 96, 137, 180]), -np.interp(np.linspace(0, 1, 23), np.linspace(0, 1, 6), [0, 29, 60, 96, 137, 180])[1:-1][::-1]]); GOC_ = np.radians(np.sort(np.where(GOC_ >= 180, -180, GOC_)))          # 44 cot, day o phia truoc, duong noi UV sau gay
def than_khan():
    """Mat bao ngoai cua lop che mat + hai vong quan: luoi (goc, doc)."""
    B = cay(CHE, Q1, Q2); na, nz = 288, 150; a = np.arange(na) / na * 2 * PI; zt = CHE[0][:, 2]; zt = np.interp(a, np.arange(len(zt)) / len(zt) * 2 * PI, zt, period=2 * PI) - .0008; A_ = np.concatenate([Q1, Q2], 0) if Q1.shape[1] == Q2.shape[1] else None; PQ = np.vstack([Q1.reshape(-1, 3), Q2.reshape(-1, 3)]); g = np.arctan2(PQ[:, 0], -(PQ[:, 1] - cy(PQ[:, 2]))); zb, zw = np.empty(na), np.empty(na)
    for i, x in enumerate(a): k = np.abs(trn(g - x)) < .05; zb[i], zw[i] = np.percentile(PQ[k, 2], 1.5), PQ[k, 2].max()
    zb, zw = (_mem(q[:, None], 30, True)[:, 0] for q in (zb, zw)); t = np.linspace(0, 1, nz)[:, None]; Z = zt + (zb + .0015 - zt) * t; R = np.full((nz, na), np.nan)
    for i in range(nz):
        for j, d in enumerate(huong(a)): c = V(0, cy(Z[i, j]), Z[i, j]); h = B.ray_cast(Vector(c + d * .3), Vector(-d), .295); R[i, j] = .3 - h[3] if h[0] is not None else np.nan
    for i in range(nz): ok = ~np.isnan(R[i]); R[i] = np.interp(np.arange(na), np.nonzero(ok)[0], R[i][ok], period=na)
    for _ in range(14): S = .5 * R + .125 * (np.roll(R, 1, 1) + np.roll(R, -1, 1)); S[1:-1] += .125 * (R[2:] + R[:-2]); S[0] += .25 * R[0]; S[-1] += .25 * R[-1]; R = S
    tw = ((zt - zw) / (zt - zb))[None]; hang = np.r_[0, np.linspace(.13, 1, 6)][:, None] * tw.clip(.1, .8); hang = np.vstack([hang, tw.clip(.1, .8) + (1 - tw.clip(.1, .8)) * np.linspace(0, 1, 14)[1:, None]]); m = len(hang); X = np.empty((m, len(GOC_), 3))
    for j, x in enumerate(GOC_):
        J = (x % (2 * PI)) / (2 * PI) * na; j0 = int(J) % na; f = J - int(J); T = hang[:, j0] * (1 - f) + hang[:, (j0 + 1) % na] * f; r = np.interp(T, t[:, 0], R[:, j0] * (1 - f) + R[:, (j0 + 1) % na] * f) + .0006; z = np.interp(T, t[:, 0], Z[:, j0] * (1 - f) + Z[:, (j0 + 1) % na] * f); X[:, j] = huong(x) * r[:, None]; X[:, j, 1] += cy(z); X[:, j, 2] = z
    tr = X[:1] - .0055 * np.stack([np.sin(GOC_), -np.cos(GOC_), 0 * GOC_], -1)[None]; tr[..., 2] -= .0045; cuoi = X[-1:] - .014 * np.stack([np.sin(GOC_), -np.cos(GOC_), 0 * GOC_], -1)[None]; cuoi[..., 2] -= .001; return np.concatenate([tr, X, cuoi], 0)


def trong_so(o):
    """Lop che mat theo head; hai vong quan pha dan head -> neck_02 -> neck_01 -> spine_05 (+ xuong don theo nguoi o sat vai)."""
    P = verts(o); z = P[:, 2]; c = np.cos(np.arctan2(P[:, 0], -(P[:, 1] - cy(z)))); q = z + .010 * c; hd = ss(1.488, 1.580, q + .014 * np.maximum(c, 0) ** 2 * ss(1.525, 1.548, z)); sau = ss(float(arg("s0", .25)), float(arg("s1", -.45)), c) * float(arg("sau", .035)); sp = ss(1.535, 1.455, q - .018 * (1 - np.abs(c)) - .012 * (c < 0) * np.abs(c) - sau); con = (1 - hd) * (1 - sp); n2 = ss(1.50, 1.56, q); W = {"head": hd, "neck_02": con * n2, "neck_01": con * (1 - n2), "spine_05": (1 - hd) * sp}; return tron_xuong(o, W)


def ngoai_mat(o, h):
    P, N = verts(o), normals(o)
    if (N * h(P)).sum() < 0: o.data.flip_normals(); o.data.update()
    return o


def vo_den(ten, X, kin):
    """Ban thap cua mat na / khan trum: them mep gap vao trong de thay do day vai."""
    s = 1. if ten == "MatNa" else -1.; tr = X[0].copy(); tr[:, 2] -= s * .0030; c = np.stack([0 * tr[:, 0], cy(tr[:, 2]), tr[:, 2]], -1); d = nm((tr - c) * (1, 1, 0)); r = np.linalg.norm(tr - c, axis=1)
    for k in range(len(tr)): h = BVH.ray_cast(Vector(c[k] + d[k] * .16), Vector(-d[k]), .16); tr[k] = c[k] + d[k] * (min(.16 - h[3], r[k]) - .0012 if h[0] is not None else r[k] - .0042)          # mep gap vao toi sat da: nhin nghieng khong thay khe ho
    o = vo(ten, np.concatenate([tr[None], X], 0), None, kin=kin, nap=False); return ngoai_mat(o, lambda P: P - np.stack([0 * P[:, 0], cy(P[:, 2]), P[:, 2]], 1))


def khong_loi(X, S, ho=.0016, lan=10, kin=True):
    """Day luoi ban thap X ra toi khi moi diem S cua cac lop ben trong (da, mat na, khan trum) nam duoi mat vai it nhat `ho` met."""
    m, n = X.shape[:2]; X = X.copy(); _, I_, J_ = VL._o(m - 1, n, kin)
    for _ in range(lan):
        Y = X[1:]; B = cay(Y, kin=kin); D = np.zeros((m - 1, n)); dem = 0
        for p in S:
            c = V(0, cy(p[2]), p[2]); e = p - c; l = np.linalg.norm(e); e = e / l; h = B.ray_cast(Vector(c + e * .16), Vector(-e), .16)
            if h[0] is None: continue
            t = .16 - h[3]
            if l > t - ho and l - t < .012: i, j = I_[h[2]], J_[h[2]]; q = (j + 1) % n; d = l - t + ho + .0002; dem += 1; D[i, j], D[i, q], D[i + 1, j], D[i + 1, q] = (max(D[a, b], d) for a, b in ((i, j), (i, q), (i + 1, j), (i + 1, q)))
        if not dem: break
        r = Y - np.stack([0 * Y[..., 0], cy(Y[..., 2]), Y[..., 2]], -1); X[1:] = Y + nm(r * (1, 1, 0)) * D[..., None] * .8
    print("  khong_loi: con", dem, "diem"); return X


def diem_mat(X, k=4):
    """Diem rai day tren luoi X (m, n, 3)."""
    a, b = (np.linspace(0, X.shape[i] - 1, (X.shape[i] - 1) * k + 1) for i in (0, 1)); i, j = np.minimum(a.astype(int), X.shape[0] - 2), np.minimum(b.astype(int), X.shape[1] - 2); f, g = (a - i)[:, None, None], (b - j)[None, :, None]; return ((X[i][:, j] * (1 - g) + X[i][:, j + 1] * g) * (1 - f) + (X[i + 1][:, j] * (1 - g) + X[i + 1][:, j + 1] * g) * f).reshape(-1, 3)


def ban_thap():
    """-> [lop trum ham + hai vong quan, yem, duoi khan, khan trum, mat na]"""
    a = np.radians([-82, -70, -58, -48, -38, -29, -21, -14, -7, 0, 7, 14, 21, 29, 38, 48, 58, 70, 82]); j = np.interp(a, np.radians(np.linspace(-82, 82, NA.shape[1])), np.arange(NA.shape[1])).round().astype(int); i = (np.array([0, .18, .42, .66, .86, 1]) * (NA.shape[0] - 1)).round().astype(int); tam = lambda X: nm((X - np.stack([0 * X[..., 0], cy(X[..., 2]), X[..., 2]], -1)) * (1, 1, 0)); Xn = NA[i][:, j]; Xn = Xn + tam(Xn) * .0003; Xn = khong_loi(np.concatenate([Xn[:1], Xn], 0), P_[(P_[:, 2] > 1.57) & (P_[:, 2] < 1.665) & (P_[:, 1] < -.05)], .0014, 14, False)[1:]; na = vo_den("MatNa", Xn, False); trong_so(na)
    g = np.array([0, 7, 14, 21, 28, 36, 44, 54, 70, 95, 125, 155, 180, 205, 235, 265, 290, 306, 316, 324, 332, 339, 346, 353]); j = (g / 360 * DAU.shape[1]).round().astype(int); i = (np.array([0, .14, .42, 1]) * (DAU.shape[0] - 1)).round().astype(int); Xd = DAU[i][:, j]; Xd = Xd + tam(Xd) * .0005; dd = vo_den("KhanDau", Xd, True); rigid(dd, "head")
    X = than_khan(); k = X[..., 2] > 1.565; k[0] = False; X[k] = ra_ngoai(X[k], .0036); cam = (X[..., 1] < -.06) & (X[..., 2] > 1.535) & (X[..., 2] < 1.590); cam[0] = False; X[cam] = ra_ngoai(X[cam], .0068); X[1:10] = ngoai_lop(X[1:10], [cay(Xn, kin=False), cay(Xd)], .0020); S = np.vstack([P_[(P_[:, 2] > 1.57) & (P_[:, 2] < 1.70)], diem_mat(Xn), diem_mat(np.concatenate([Xd, Xd[:, :1]], 1)[:3])]); X = khong_loi(X, S); lo = ngoai_mat(vo("Khan", X, None, nap=False), lambda P: P - np.stack([0 * P[:, 0], cy(P[:, 2]), P[:, 2]], 1)); trong_so(lo)
    i = np.linspace(0, YEM.shape[0] - 1, 6).round().astype(int); j = (np.arange(0, YEM.shape[1], 3) + YEM.shape[1] // 2) % YEM.shape[1]; ye = vo("Yem", YEM[i][:, j] + normals_luoi(YEM, True)[i][:, j] * .0004, None, nap=False); P, N = verts(ye), normals(ye); N[:, 2].sum() < 0 and ye.data.flip_normals(); an_theo_nguoi(ye, ("head", "spine", "neck", "clavicle"), 1)
    i = np.linspace(0, DUOI.shape[0] - 1, 13).round().astype(int); j = np.linspace(0, DUOI.shape[1] - 1, 9).round().astype(int); G = normals_luoi(DUOI, False); Y = DUOI[i][:, j] + G[i][:, j] * .0006; Y = np.concatenate([Y[:, :1] - G[i][:, j[:1]] * .004 + (.0008, 0, 0), Y, Y[:, -1:] - G[i][:, j[-1:]] * .004 - (.0008, 0, 0)], 1); du = vo("Duoi", Y, None, kin=False, nap=False); P, N = verts(du), normals(du); N[:, 1].sum() > 0 and du.data.flip_normals()
    TEN = ("head", "neck_02", "neck_01", "spine_05"); trong_so(du); W = doc_trong_so(du, list(TEN)); k = ss(1.475, 1.437, P[:, 2])[:, None]; W = W * (1 - k) + np.array([[0, 0, 0, 1.]]) * k; tron_xuong(du, dict(zip(TEN, W.T))); return [lo, ye, du, dd, na]


def tach_uv(o, goc, k=.72):
    """Cat dai UV vong quanh co thanh manh truoc va manh sau gay (nho hon k lan, it nhin thay) de xep kin to anh."""
    me = o.data; u = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2); P = verts(o)
    for p in me.polygons:
        c = P[list(p.vertices)].mean(0)
        if abs(math.degrees(math.atan2(c[0], -(c[1] - cy(c[2]))))) > goc:
            for l in p.loop_indices: u[l] = u[l] * k + 9. + (4. if c[0] < 0 else 0.)
    me.uv_layers.active.data.foreach_set("uv", u.ravel()); return o


def soi_thap(lo):
    """Vai soi vai xo that o mep (bang mong hai mat), lay mau o mot diem sang cua vai."""
    R = np.random.default_rng(5); D = soi_xo(DUOI[22:, 0], normals_luoi(DUOI, False)[22:, 0], (DUOI[:, 2] - DUOI[:, 0])[22:], .0060, 31, (.006, .012))[:9] + soi_xo(DUOI[22:, -1], normals_luoi(DUOI, False)[22:, -1], (DUOI[:, -3] - DUOI[:, -1])[22:], .0060, 32, (.006, .012))[:9]; n2 = Q2.shape[1]; k = np.r_[np.arange(n2 - 44, n2), np.arange(0, 45)]; G = normals_luoi(Q2, True); D += soi_xo(Q2[-1][k], G[-1][k], (Q2[-3] - Q2[-1])[k], .010, 33, (.005, .011)); D = [D[i] for i in np.linspace(0, len(D) - 1, min(len(D), 27)).round().astype(int)]; V_, F_ = [], []
    for q in D: p, m_, e = q[1], q[4], q[6]; t = nm(e - p); b = nm(np.cross(t, V(.1, -1, .2))) * .00055; i = len(V_); V_ += [p - b, p + b, m_ + b * .8, m_ - b * .8, e] * 2; F_ += [(i, i + 1, i + 2, i + 3), (i + 3, i + 2, i + 4), (i + 8, i + 7, i + 6, i + 5), (i + 7, i + 8, i + 9)]          # hai mat rieng dinh de phap tuyen khong triet tieu
    o = mesh("soi", V_, F_); return o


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


def kiem_khan(lo):
    """O moi tu the: diem da nao cua ham, cam, co, vai (phan duoc che o the goc) loi ra ngoai khan."""
    F = [tuple(p.vertices) for p in lo.data.polygons]; k = (P_[:, 2] > 1.43) & (P_[:, 2] < 1.60) & (np.hypot(P_[:, 0], P_[:, 1]) < .135); i = np.nonzero(k)[0]; Z0_ = None
    for t in DO_THE:
        Q, B = than_the(t), None; L = dat_the_luoi(lo, t); B = BVHTree.FromPolygons(L.tolist(), F); n = np.cross(Q[_T[:, 1]] - Q[_T[:, 0]], Q[_T[:, 2]] - Q[_T[:, 0]]); N = np.zeros_like(Q); [np.add.at(N, _T[:, j], n) for j in range(3)]; N = nm(N); che = np.array([B.ray_cast(Vector(Q[j] + N[j] * .0003), Vector(N[j]), .09)[0] is not None for j in i])
        if Z0_ is None: Z0_ = che
        x = Z0_ & ~che; print("  %-9s che %d / %d diem da, ho them %d" % (t, che.sum(), len(i), x.sum()), "quanh " + str(P_[i[x]].mean(0).round(3)) if x.any() else "")


if "xem" in AR:
    H = ban_cao(); LO = ban_thap(); print({o.name: tris(o) for o in LO}, {k: sum(map(tris, v)) for k, v in H.items()}); cao = [o for v in H.values() for o in v]; bpy.context.view_layer.update(); ng = nguoi()
    for k, t in (("cao", cao), ("thap", LO)):
        for g, d in (("f", (0, -1, .05)), ("q", (-.8, -1, .2)), ("s", (1, -.1, .1)), ("b", (.3, 1, .3))): shoot("khan_%s_%s" % (k, g), center=(0, -.02, 1.55), width=.40, dir=d, the="goc", px=800, only=t + [ng])
    sys.exit(0)


H = ban_cao(); LO = ban_thap(); bao("ban cao", sum(tris(o) for v in H.values() for o in v), "ban thap", [tris(o) for o in LO]); vong = [copy(o) for o in H["yem"]]; tach_uv(LO[0], 85); tach_uv(LO[1], 90)          # yem lot duoi vong quan: tia nuong lot khe thi gap vai, khong ra mau den
lo = nuong_nhom("SAM_khan", [([LO[0]], H["che"] + H["q1"] + H["q2"] + vong, [1.], [1.]), ([LO[1]], H["yem"], [.55], [1.]), ([LO[2]], H["duoi"], [1.15], [1.]), ([LO[3]], H["dau"], [.75], [1.]), ([LO[4]], H["na"], [1.1], [1.])], CO, .012, ao=32 if CO > 1024 else 20)
so = soi_thap(lo); u = np.empty(len(lo.data.loops) * 2, np.float32); lo.data.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2); vi = np.empty(len(lo.data.loops), np.int32); lo.data.loops.foreach_get("vertex_index", vi); c = u[np.linalg.norm(verts(lo)[vi] - DUOI[30, 13], axis=1).argmin()]          # soi xo lay mau o giua duoi khan
so.data.uv_layers.new(name="UVMap").data.foreach_set("uv", (np.tile(c, (len(so.data.loops), 1)) + np.random.default_rng(3).uniform(-.0015, .0015, (len(so.data.loops), 2))).astype(np.float32).ravel()); so.data.materials.append(lo.data.materials[0])
P0, P1 = verts(lo), verts(so); ten = [g.name for g in lo.vertex_groups]; W = doc_trong_so(lo, ten); g_ = P1.reshape(-1, 10, 3)[:, :2].mean(1); i = np.repeat(np.linalg.norm(g_[:, None] - P0[None], axis=2).argmin(1), 10); ghi_trong_so(so, ten, W[i].copy()); lo = join([lo, so], "SAM_khan"); kiem_khan(lo); finish("khan", [lo], 3000)
