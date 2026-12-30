"""Thu vien long thu, bom toc, vai rach, day quan cho boss 2. Bo phan khac dung:  from long_vai import *   (da gom san bo_dung).
Ve lai tranh dung chung (tex/long_*, bom_*, vai_tua_*):  python chay.py long_vai.py
  LONG:  vanh_long (vanh long theo duong), mang_long (mang long phu mat)      BOM:  bom_do (ca khoi bom dung vi tri), moc_toc -> chum_toc -> long_toc (tu dung lon rieng)
  VAI:   TamVai + vai_rach (tam vai rach co nep, tu ve tranh), luoi_nep (chi luoi nep, de tu nuong), ve_tam_vai (chi tranh)
  TUA:   co_rach, soi_tua, day_treo, quan_day (chung tranh vai_tua)      NUT ban cao:  vat_vai, vat_tho, vat_da      KHAC:  guong_x, mat_long, mat_bom, mat_tua, it_bong
Don vi met. Moi ham dung luoi tra ve vat da co UV va vat lieu MB_*, chi con gan xuong (tham so xuong=, hoac rigid()/skin()) roi finish().
Vat co phap tuyen rieng (long, toc): doi xung bang guong_x(), KHONG dung mirror_x(); gop bang join() binh thuong."""
from bo_dung import *
F4 = np.float32
hx = lambda h: np.array([int(MAU.get(h, h).lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])          # '#hex' hoac ten MAU -> sRGB 0..1 (dung khi ve tranh)
nm = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
_ts = lambda A, B, t: A + (np.asarray(B) - A) * np.clip(t, 0, 1)[..., None]


# ================================================================== cong cu nho
def nhieu2(h, w, lx, ly, seed, p=1.2):
    """Nhieu 2D lap lien o mep, do dai tuong quan lx (ngang), ly (doc) px, do lech chuan 1."""
    fx = np.fft.rfftfreq(w) * lx; fy = np.fft.fftfreq(h)[:, None] * ly; r = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(seed).normal(size=(h, w))) * (1 + (fx * 2.2) ** 2 + (fy * 2.2) ** 2) ** -p, (h, w)); return (r - r.mean()) / r.std()


def mo2(x, r):
    """Lam mo Gauss ban kinh r px (lap mep)."""
    h, w = x.shape; return np.fft.irfft2(np.fft.rfft2(x) * np.exp(-2 * (np.pi * r) ** 2 * (np.fft.rfftfreq(w) ** 2 + np.fft.fftfreq(h)[:, None] ** 2)), (h, w))


def phong2(A, h, w):
    """Phong mang (m, n) len (h, w), noi suy tuyen tinh."""
    m, n = A.shape; y, x = np.linspace(0, m - 1, h), np.linspace(0, n - 1, w); i, j = np.minimum(y.astype(int), m - 2), np.minimum(x.astype(int), n - 2); a, b = (y - i)[:, None], (x - j)[None]
    return (A[i][:, j] * (1 - b) + A[i][:, j + 1] * b) * (1 - a) + (A[i + 1][:, j] * (1 - b) + A[i + 1][:, j + 1] * b) * a


def lay2(A, u, v):
    """Lay mau tuyen tinh mang A (hang = v tu tren xuong, cot = u) tai u, v 0..1."""
    m, n = A.shape; y, x = np.clip(v, 0, 1) * (m - 1), np.clip(u, 0, 1) * (n - 1); i, j = np.minimum(y.astype(int), m - 2), np.minimum(x.astype(int), n - 2); a, b = y - i, x - j
    return (A[i, j] * (1 - b) + A[i, j + 1] * b) * (1 - a) + (A[i + 1, j] * (1 - b) + A[i + 1, j + 1] * b) * a


def deu(C, n, them=0.):
    """Lay lai duong C (k, 3) thanh n diem cach deu theo chieu dai."""
    C = np.asarray(C, float); C = spline(C, max(8 * len(C), 60)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; t = np.linspace(0, L[-1], n); return np.stack([np.interp(t, L, C[:, i]) for i in range(3)], 1)


def dai_duong(C): return float(np.linalg.norm(np.diff(np.asarray(C, float), axis=0), axis=1).sum())


def _tai(A, u):
    """Noi suy mang (m, d) tai u 0..1."""
    A = np.asarray(A, float); x = np.clip(u, 0, 1) * (len(A) - 1); i = np.minimum(x.astype(int), len(A) - 2); t = (x - i)[:, None]; return A[i] * (1 - t) + A[i + 1] * t


def dat_phap(o, N=None, goc=None):
    """Dat phap tuyen rieng: N (dinh, 3) hoac goc (so goc mat, 3)."""
    if goc is not None: o.data.normals_split_custom_set([tuple(map(float, n)) for n in nm(np.asarray(goc, float))])
    else: o.data.normals_split_custom_set_from_vertices([tuple(map(float, n)) for n in nm(np.asarray(N, float))])
    o.data.update(); return o


def guong_x(o, ten=None):
    """Ban sao doi xung qua x = 0, giu dung phap tuyen rieng (long, toc) va UV. Ten nhom xuong _l <-> _r duoc doi theo.  b = guong_x(a, 'tay_long_r')"""
    me = o.data; k = len(me.loops); N = np.empty(k * 3, F4); me.corner_normals.foreach_get("vector", N); N = N.reshape(-1, 3) * (-1, 1, 1); st = np.empty(len(me.polygons), int); tt = st.copy(); me.polygons.foreach_get("loop_start", st); me.polygons.foreach_get("loop_total", tt)
    q = copy(o, ten); q.data.transform(Matrix.Scale(-1, 4, (1, 0, 0))); q.data.flip_normals(); idx = np.arange(k)
    for s, t in zip(st, tt): idx[s + 1:s + t] = idx[s + 1:s + t][::-1]          # flip_normals giu goc dau, dao cac goc con lai
    dat_phap(q, goc=N[idx])
    for g in q.vertex_groups: g.name = "~" + g.name
    for g in q.vertex_groups: n = g.name[1:]; g.name = n[:-2] + {"_l": "_r", "_r": "_l"}[n[-2:]] if n[-2:] in ("_l", "_r") else re_xuong(n)
    return q


def re_xuong(n):
    """Doi ben trong ten xuong dang co _l_ / _r_ o giua (mane_l_01) va skirt_fl/fr/bl/br."""
    for a, b in (("mane_l_", "mane_r_"), ("mane_r_", "mane_l_"), ("skirt_fl", "skirt_fr"), ("skirt_fr", "skirt_fl"), ("skirt_bl", "skirt_br"), ("skirt_br", "skirt_bl")):
        if n.startswith(a): return b + n[len(a):]
    return n


def _gan(o, xuong):
    if xuong is None: return o
    return rigid(o, xuong) if isinstance(xuong, str) else skin(o, list(xuong))


# ================================================================== VE SOI: mot o tranh, ve gap doi roi thu nho. Hang 0 = chan soi
class _O:
    def __init__(s, w, h, nen, k=2):
        s.k, s.w, s.h = k, w * k, h * k; s.C = np.tile(np.asarray(nen, F4), (s.h, s.w, 1)); s.A = np.zeros((s.h, s.w), F4); s.X = s.A.copy(); s.Z = s.A.copy()

    def soi(s, x, w, c, z, lap=False, vien=.42):
        """x, w (N, h): tam va nua be rong px; c (N, h, 3) mau; z (N,) 0 sau .. 1 truoc (soi xep theo z)."""
        i = np.argsort(z, kind="stable"); x, w, c, z = x[i], w[i], c[i], z[i]; R = int(np.ceil(w.max())) + 1; d = np.arange(-R, R + 1); xi = np.floor(x)[..., None].astype(int) + d; e = (xi + .5 - x[..., None]) / np.maximum(w, .3)[..., None]
        ok = (np.abs(e) < 1) & (w[..., None] > .3)
        if lap: xi %= s.w
        else: ok &= (xi >= 3) & (xi < s.w - 3)
        a, y, _ = np.nonzero(ok); xk = xi[ok]; ek = e[ok]; s.C[y, xk] = c[a, y] * (1 - vien * ek ** 2)[:, None]; s.A[y, xk] = 1; s.X[y, xk] = ek; s.Z[y, xk] = z[a]

    def xong(s, dam=.55, phap=.62, nham=(.66, .86)):
        """-> BC (h, w, 4), N, ORM; soi nam sau toi hon."""
        k = s.k; tb = lambda a: a.reshape(s.h // k, k, s.w // k, k, *a.shape[2:]).mean((1, 3)); sau = dam + (1 - dam) * s.Z; C = s.C * np.where(s.A > 0, sau, 1)[..., None]; A = tb(s.A); P = tb(C * s.A[..., None]); r = 10
        n_ = mo2(A, r) + 1e-4; nen = np.stack([mo2(P[..., i], r) / n_ for i in range(3)], -1); C = np.where(A[..., None] > .02, P / np.maximum(A, .02)[..., None], nen.clip(0, 1)); nx = tb(s.X * s.A) * phap; nz = np.sqrt(np.clip(1 - nx ** 2, .1, 1)); z = tb(s.Z)
        return np.concatenate([C, A[..., None]], -1), np.stack([nx * .5 + .5, np.full_like(nx, .5), nz * .5 + .5], -1), np.stack([np.clip(.45 + .55 * z + .1 * (A < .5), 0, 1), nham[0] + (nham[1] - nham[0]) * np.abs(tb(np.abs(s.X))), 0 * z], -1)


def _xep(ten, S, cells):
    """cells: [((x0, y0, w, h), (BC, N, ORM))], y0 tinh tu day anh; tranh trong o hang 0 = tren. Ghi 3 anh tex/<ten>_*."""
    BC = np.zeros((S, S, 4), F4); N = np.zeros((S, S, 3), F4); N[:] = (.5, .5, 1); R = np.zeros((S, S, 3), F4); R[:] = (1, .7, 0); BC[..., :3] = np.mean([c[1][0][..., :3].mean((0, 1)) for c in cells], 0)
    for (x, y, w, h), (b, n, r) in cells: s = (slice(y, y + h), slice(x, x + w)); BC[s] = b[::-1]; N[s] = n[::-1]; R[s] = r[::-1]
    array_png(ten + "_BC", BC); array_png(ten + "_N", N, True); array_png(ten + "_ORM", R, True); print("VE", ten, S, "%.0fs" % (time.time() - T0))


# ================================================================== TRANH LONG THU: hang tren 5 o chum rong, hang giua 8 o chum nhon, day = dai long kin lap ngang
LONG_RAM = [(i * 204 + 2, 584, 204, 440) for i in range(5)]; LONG_NHON = [(i * 128, 138, 128, 440) for i in range(8)]; LONG_NEN = (0, 0, 1024, 132)


def ve_long():
    r = np.random.default_rng(11); U = r.uniform; G, M, S, NAU = hx("#433F3B"), hx("#928E88"), hx("#D2CDC4"), hx("#6A5038"); cells = []

    def cum(o, xc, hw, L, lech, n, w0, z0, sang, cong):
        """mot chum: n soi tu chan rong hw chum ve mui"""
        h = o.h; t = np.linspace(0, 1, h)[None]; a = U(-1, 1, n)[:, None]; L_ = L * (1 - .42 * np.abs(a) ** 1.4 * U(.3, 1, (n, 1))) * U(.86, 1.02, (n, 1)); q = t / L_; toe = U(.02, .26, (n, 1))
        x = xc + lech * (t / L) ** 1.6 + a * hw * (1 - (1 - toe) * np.clip(t / L, 0, 1) ** 1.35) + cong * np.sin(np.clip(t / L, 0, 1) * 2.6) + 1.6 * np.sin(t * U(6, 15, (n, 1)) + U(0, 6, (n, 1))); w = U(*w0, (n, 1)) * np.clip(1 - q, 0, 1) ** .55 * (.75 + .5 * ss(0, .25, q)); goc_ = U(0, .12, (n, 1)); w = np.where(q < 1, np.maximum(w, .7), 0) * ss(goc_, goc_ + .04, t)
        c = _ts(_ts(np.broadcast_to(G, (n, h, 3)), M, ss(.0, .30, q)), S, ss(.28, .85, q) * U(.35, 1.05, (n, 1))); nau = (U(0, 1, (n, 1)) < .16) * U(.35, .8, (n, 1)); c = _ts(c, NAU * (.6 + .7 * q[..., None]), nau * np.ones((1, h)))
        c = c * (sang * U(.72, 1.22, (n, 1)) * (1 - .34 * np.abs(a) ** 2) * (1 + .10 * np.sin(t * 40 + U(0, 6, (n, 1)))))[..., None]; o.soi(x, w, c.clip(0, 1), np.clip(z0 + .30 * (1 - np.abs(a[:, 0])) + U(-.12, .12, n), 0, 1))
    for k, (x0, y0, w, h) in enumerate(LONG_RAM):
        o = _O(w, h, G); W = o.w; m = 7 + k % 2; tam = (np.arange(m) + .5 + U(-.22, .22, m)) / m * .84 + .08
        for j in r.permutation(m): cum(o, tam[j] * W, W / m * U(.52, .74), U(.50, .74), U(-24, 24), 46, (1.8, 4.2), .05, .78, U(-8, 8))             # lop duoi ngan, toi
        m = 5 + k % 2; tam = (np.arange(m) + .5 + U(-.25, .25, m)) / m * .80 + .10
        for j in r.permutation(m): cum(o, tam[j] * W, W / m * U(.40, .62), U(.72, .985), U(-34, 34), 44, (1.8, 4.6), .42, U(.88, 1.12), U(-10, 10))
        cells.append(((x0, y0, w, h), o.xong(.62)))
    for k, (x0, y0, w, h) in enumerate(LONG_NHON):
        o = _O(w, h, G); W = o.w; cong = U(-22, 22)
        for j in range(3): cum(o, W * U(.34, .66), W * U(.16, .25), U(.50, .82), U(-52, 52), 26, (1.8, 4.), .1, .82, cong)
        cum(o, W * .5, W * U(.24, .33), .985, U(-22, 22), 62, (2., 5.), .45, 1.08, cong); cells.append(((x0, y0, w, h), o.xong(.62)))
    x0, y0, w, h = LONG_NEN; o = _O(w, h, G); n = 2600; t = np.linspace(0, 1, o.h)[None]; y1 = U(-.5, .95, (n, 1)); L = U(.45, .9, (n, 1)); q = (t - y1) / L; ph = U(0, o.w, n); x = ph[:, None] + (U(-26, 26, (n, 1)) + 34 * np.sin(ph[:, None] / o.w * 2 * np.pi * 23)) * np.clip(q, 0, 1) ** 1.3; wd = np.where((q > 0) & (q < 1), np.maximum(U(1.8, 4.4, (n, 1)) * np.clip(1 - q, 0, 1) ** .5, .7), 0)
    c = _ts(_ts(np.broadcast_to(G, (n, o.h, 3)), M, ss(0, .5, q)), S, ss(.4, 1, q) * U(.2, .8, (n, 1))) * U(.6, 1.05, (n, 1))[..., None]; o.soi(x, wd, c, (y1[:, 0] + .5) / 1.45 * .8 + U(0, .2, n), lap=True); b, N, R = o.xong(.62); b[..., :3] *= .92; b[..., 3] = 1; cells.append(((x0, y0, w, h), (b, N, R))); _xep("long", 1024, cells)


# ================================================================== TRANH BOM DO: 4 cot day (lon toc dac), 2 cot lon thua, 3 cot soi thua, 2 cot soi bay
BOM_DAY = [(i * 128, 0, 128, 1024) for i in range(4)]; BOM_LON = [(512 + i * 96, 0, 96, 1024) for i in range(2)]; BOM_SOI = [(704 + i * 64, 0, 64, 1024) for i in range(3)]; BOM_BAY = [(896 + i * 64, 0, 64, 1024) for i in range(2)]


def ve_bom():
    r = np.random.default_rng(23); U = r.uniform; G, M, S = hx("#43171A"), hx("#8B3331"), hx("#C0605A"); cells = []

    def lon(o, n, xc, hw, L, chum, w0, z0, sang, song, dam=0., toe0=.10):
        """n soi; chum = so ngon nhon; soi di song song toi giua lon roi tum ve ngon cua chum"""
        t = np.linspace(0, 1, o.h)[None]; a = np.sort(U(-1, 1, n)); r.shuffle(a); a = a[:, None]; tip = np.sort(U(-.75, .75, chum)) if chum > 1 else np.zeros(1); Lt = U(.74, .95, chum); Lt[r.integers(chum)] = 1; j = np.argmin(np.abs(a - tip[None]) + U(0, .35, (n, chum)), 1); Lk = (L * Lt[j])[:, None]
        L_ = Lk * np.where(U(0, 1, (n, 1)) < .22, U(.45, .85, (n, 1)), U(.88, 1.0, (n, 1))); q = t / L_; b = a * (1 - .25 * ss(.3, .9, t)) ; e = ss(.40, 1., t / Lk) ** 1.2; xk = b * (1 - e) + (tip[j][:, None] * .72 + a * toe0) * e
        x = xc + hw * xk + song * (np.sin(t * 7.5 + 1) + .55 * np.sin(t * 15 + 2.2 + a * .7)) * (.2 + t) + 2.2 * np.sin(t * U(8, 26, (n, 1)) + U(0, 6, (n, 1))); w = U(*w0, (n, 1)) * np.clip(1 - q, 0, 1) ** .45 * (.8 + .25 * np.sin(t * U(5, 14, (n, 1)) + U(0, 6, (n, 1)))); goc_ = U(0, .11, (n, 1)) * (1 - .35 * (1 - np.abs(a))); w = np.where(q < 1, np.maximum(w, .75), 0) * ss(goc_, goc_ + .035, t)
        c = _ts(np.broadcast_to(G, (n, o.h, 3)), M, ss(.0, .30, t) * U(.72, 1.1, (n, 1))); hl = np.exp(-((t - .46 - .06 * a) / .26) ** 2) * .85 + .55 * ss(.62, .98, t); chon = U(0, 1, (n, 1)) ** 1.7; c = _ts(c, S, hl * chon * (1 - .75 * np.abs(a) ** 2)); c = _ts(c, S * 1.12 + .03, (U(0, 1, (n, 1)) < .07) * hl * .75)
        c = _ts(c, G * .85, (U(0, 1, (n, 1)) < .16) * U(.4, .85, (n, 1)) * np.ones_like(t)); c = c * (sang * U(.80, 1.16, (n, 1)) * (1 - dam * np.abs(a) ** 2.2) * (1 + .09 * np.sin(t * U(20, 60, (n, 1)) + U(0, 6, (n, 1)))))[..., None]
        o.soi(x, w, c.clip(0, 1), np.clip(z0 + .35 * (1 - np.abs(a[:, 0])) * U(.3, 1, n) + U(-.1, .1, n), 0, 1), vien=.38)
    for k, (cell, sg) in enumerate(zip(BOM_DAY, (.74, .92, 1.04, 1.16))):
        o = _O(cell[2], cell[3], G); W = o.w; lon(o, 120, W / 2, W * .455, .93, 3, (4., 8.), .0, sg * .74, 3, .35, .34); lon(o, 160, W / 2, W * .445, 1., (3, 1, 2, 1)[k], (1.8, 4.6), .38, sg, 5, .32, .14); cells.append((cell, o.xong(.66)))
    for k, cell in enumerate(BOM_LON): o = _O(cell[2], cell[3], G); W = o.w; lon(o, 34, W / 2, W * .40, .96, 2, (2., 4.6), .1, .88, 8, .2, .20); lon(o, 26, W / 2, W * .30, 1., 2 + k, (2.2, 5.), .45, 1.1, 8, .2, .10); cells.append((cell, o.xong(.5)))
    for k, cell in enumerate(BOM_SOI): o = _O(cell[2], cell[3], G); W = o.w; lon(o, 13, W / 2, W * .34, .995, 2, (2., 4.4), .4, 1.05, 7, 0, .12); cells.append((cell, o.xong(.7)))
    for k, cell in enumerate(BOM_BAY): o = _O(cell[2], cell[3], G); W = o.w; lon(o, 5, W / 2, W * .16, .995, 1, (4., 7.5), .5, .95, 6, 0, .10); cells.append((cell, o.xong(.7)))
    _xep("bom", 1024, cells)


# ================================================================== vat lieu dung chung
def _vat(ten, ve):
    if not all(os.path.exists(os.path.join(TEX, ten + s + ".png")) for s in ("_BC", "_N", "_ORM")): ve()
    return bpy.data.materials.get("MB_" + ten) or it_bong(game_material(ten, True, True), {"bom": .22, "long": .30}.get(ten, .25))


def it_bong(m, k=.25):
    """Giam phan chieu (Specular) cho vai / long / toc: soi toi khong bi xam. Trong Unreal dat Specular = k * .5 cho vat lieu nay."""
    next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Specular IOR Level"].default_value = k * .5; return m


def mat_long(): """Vat lieu long thu MB_long (hai mat, cat alpha)."""; return _vat("long", ve_long)
def mat_bom(): """Vat lieu bom toc do MB_bom (hai mat, cat alpha)."""; return _vat("bom", ve_bom)
def mat_tua(): """Vat lieu MB_vai_tua: manh co rach, soi tua, day thung, day da quan (hai mat, cat alpha)."""; return _vat("vai_tua", ve_tua)


# ================================================================== THE LONG
class _Gom:
    """Gom dinh / mat / uv / phap tuyen nhieu manh vao mot vat."""
    def __init__(s): s.V, s.F, s.U, s.N, s.n = [], [], [], [], 0

    def them(s, V, F, U, N): s.V.append(V.reshape(-1, 3)); s.F.append(np.asarray(F) + s.n); s.U.append(np.asarray(U).reshape(-1, 2)); s.N.append(N.reshape(-1, 3)); s.n += V.size // 3

    def xong(s, ten, mat):
        o = mesh(ten, np.vstack(s.V), [f for F in s.F for f in F.tolist()], mat, uv=np.vstack(s.U)); return dat_phap(o, np.vstack(s.N))


def _the(g, R, D, O, dai, rong, G, nghieng, o, S, yaw, r, thon=.22, cong=0., mem=.55):
    """N the long: goc R, huong D, phia ngoai O, chieu dai, be rong, trong luc G (N, 3), nghieng ngang (N, 3) tang dan ve ngon, o tranh (N, 4) px, S doan."""
    N = len(R); t = np.linspace(0, 1, S + 1); P, T = [R], [nm(D)]
    for j in range(S): d = nm(D + G * (t[j] * .6 + .4 * t[j + 1]) ** 1.2 * 1.5 + nghieng * (t[j] + .3) - O * (cong * t[j])[:, None] if np.ndim(cong) else nm(D + G * (t[j] * .6 + .4 * t[j + 1]) ** 1.2 * 1.5 + nghieng * (t[j] + .3))); P.append(P[-1] + d * (dai / S)[:, None]); T.append(d)
    P, T = np.stack(P, 1), np.stack(T, 1); W = nm(np.cross(T, O[:, None])); n = np.cross(W, T); c, s = np.cos(yaw)[:, None, None], np.sin(yaw)[:, None, None]; W = W * c + n * s; n = np.cross(W, T)
    be = rong[:, None] * (1 - thon * t ** 1.5) * .5; V = np.stack([P - W * be[..., None], P + W * be[..., None]], 2); Nn = nm(O[:, None] * .9 + n * mem + T * .12); Nn = np.repeat(Nn[:, :, None], 2, 2)
    i = np.arange(N)[:, None] * (S + 1) * 2 + np.arange(S)[None] * 2; F = np.stack([i, i + 1, i + 3, i + 2], -1).reshape(-1, 4); lat = r.random(N) < .5; x0, y0, w, h = o.T; a, b = (x0 + 2) / 1024, (x0 + w - 2) / 1024; a, b = np.where(lat, b, a), np.where(lat, a, b); y1 = (y0 + h - 2) / 1024; v = y1[:, None] - ((h - 4) / 1024)[:, None] * t
    A, B = np.broadcast_to(a[:, None], (N, S)), np.broadcast_to(b[:, None], (N, S)); U = np.stack([np.stack([A, v[:, :-1]], -1), np.stack([B, v[:, :-1]], -1), np.stack([B, v[:, 1:]], -1), np.stack([A, v[:, 1:]], -1)], 2); g.them(V, F, U, Nn)


def _ve_truong(a, m, k=3):
    """so / vec / mang theo duong -> (m, k)"""
    a = np.asarray(a, float); a = np.broadcast_to(a, (2, k)) if a.ndim < 2 and k > 1 and a.size in (1, k) else a.reshape(-1, k) if a.size > 1 else np.full((2, k), float(a)); return _tai(a, np.linspace(0, 1, m))


def vanh_long(ten, C, huong, ngoai=None, dai=.12, rong=.05, lop=4, bang=.05, loe=.45, ru=.35, day=1., kin=None, nen=True, xu=.5, seg=3, seed=1, xuong=None, mat=None):
    """Vanh long thu moc doc duong C (co tay, duoi goi, vien vai, canh hong). Ton ~ 6 tam giac / the, ~ 900 cho vong chu vi 1 m.
    C: (k, 3) chan long, nam sat da, ngay duoi mep giap; kin=True neu la vong (tu nhan neu hai dau gan nhau).
    huong: chieu long do, vec 3 hoac (k, 3) (vd doc cang tay ve phia khuyu, hoac (0, 0, -1)). ngoai: phia xa khoi than, vec 3 hoac (k, 3); vong kin de None = ra khoi tam.
    dai: chieu dai long (so hoac (k,)); rong: be rong mot the; lop: so hang; bang: be rong dai chan long theo huong (hang dau sat mep giap de len tren);
    loe 0..1: xoe ra ngoai; ru: trong luc; day: mat do; xu 0..1: do roi; nen: them dai long kin ben duoi de khong ho da; xuong: ten mot xuong hoac danh sach cho skin().
    vd: vanh_long('chan_long_l', vong, (0, 0, -1), dai=.15, loe=.5, xuong='calf_l')"""
    C = np.asarray(C, float); r = np.random.default_rng(seed); U = r.uniform; kin = np.linalg.norm(C[0] - C[-1]) < .3 * dai_duong(C) if kin is None else kin
    if kin and np.linalg.norm(C[0] - C[-1]) > 1e-4: C = np.vstack([C, C[:1]])
    m = 96; Cs = deu(C, m); L = dai_duong(Cs); H = nm(_ve_truong(huong, m)); tam = Cs[:-1].mean(0); O = Cs - tam if ngoai is None else _ve_truong(ngoai, m); O = nm(O - H * (O * H).sum(1)[:, None]); T = np.gradient(Cs, axis=0); T = nm(T); Dl = _ve_truong(dai, m, 1)[:, 0]; g = _Gom()
    cum_ = max(int(L / (rong * 1.55)), 3); cu = (np.arange(cum_) + U(.2, .8, cum_)) / cum_; cl, cn, cx = U(.80, 1.16, cum_), U(-1, 1, cum_), U(-1, 1, cum_)
    for k in range(lop + 1):
        f = min(k / max(lop - 1, 1), 1); nh = k == lop; n = max(int(L / rong * (1.25 if nh else 1.55) * day), 4); u = (np.arange(n) + .37 * k + U(-.48, .48, n)) / n; u = u % 1 if kin else np.clip(u, 0, 1); j = np.argmin(np.abs(u[:, None] - cu[None]) + U(0, .3 / cum_, (n, cum_)), 1)
        if nh: f = U(0, .8, n)
        P, h, o_, t_, dl = _tai(Cs, u), nm(_tai(H, u)), nm(_tai(O, u)), nm(_tai(T, u)), np.interp(u, np.linspace(0, 1, m), Dl); f_ = np.broadcast_to(np.asarray(f, float), (n,)); R = P + h * (bang * (f_ + U(-.18, .18, n)))[:, None] + o_ * (.012 * (1 - f_) + U(-.003, .005, n))[:, None]
        lo = np.clip(loe * (1.05 - .30 * f_) * (1 + .55 * xu * cn[j]) + U(-.16, .16, n) * xu + .14 * nh, .02, .95); D = nm(h * (1 - lo)[:, None] + o_ * lo[:, None]); chum = np.clip((cu[j] - u) * L / dl, -.6, .6) * .8 + cx[j] * .30 * xu + U(-.14, .14, n) * xu; ln = dl * (.78 + .22 * f_) * cl[j] * U(1 - .3 * xu, 1 + .16 * xu, n)
        c = np.array([LONG_NHON[i] for i in r.integers(8, size=n)] if nh else [LONG_RAM[a] if b < .68 else LONG_NHON[a + 3] for a, b in zip(r.integers(5, size=n), r.random(n))], float); w = np.where(c[:, 2] > 150, rong * 1.35, rong * .85) * U(.85, 1.2, n)
        _the(g, R, D, o_, ln, w, np.tile((0, 0, -ru), (n, 1)) * U(.7, 1.3, (n, 1)), t_ * chum[:, None], c, seg, U(-.5, .5, n) * (1 + .5 * nh), r, cong=np.full(n, .25 * loe))
    if nen: _nen(g, Cs, H, O, Dl, bang, loe, ru)
    return _gan(g.xong(ten, mat or mat_long()), xuong)


def _nen(g, C, H, O, dl, bang, loe, ru, b=24):
    i = np.linspace(0, len(C) - 1, b + 1).round().astype(int); C, H, O, dl = C[i], H[i], O[i], dl[i]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; X = [C + O * .004]; q = [0, .5, 1.]
    for a in q[1:]: X.append(C + H * ((bang + dl * .24) * a)[:, None] + O * (.004 + dl * .16 * loe * a)[:, None])
    X = np.stack(X); V = X; m, n = X.shape[:2]; F, U = [], []; ku = max(round(L[-1] / .8 * 2) / 2, .25) / L[-1]
    for a in range(m - 1):
        for j in range(n - 1): F.append((a * n + j, a * n + j + 1, (a + 1) * n + j + 1, (a + 1) * n + j)); v0, v1 = (.126 - .120 * q[a], .126 - .120 * q[a + 1]); U += [(L[j] * ku, v0), (L[j + 1] * ku, v0), (L[j + 1] * ku, v1), (L[j] * ku, v1)]
    F = np.array(F); e = np.cross(V[0, 1] - V[0, 0], V[1, 0] - V[0, 0]) @ O[0]
    if e < 0: F = F[:, ::-1]; U = np.array(U).reshape(-1, 4, 2)[:, ::-1]
    g.them(V, F, U, np.repeat(O[None], m, 0) + .1 * H[None])


def mang_long(ten, X, huong=None, dai=.12, rong=.05, day=1., loe=.35, ru=.35, nen=True, xu=.5, seg=3, seed=1, ngoai=None, xuong=None, mat=None):
    """Mang long thu phu kin mot mat (rau su tu vai, long canh hong, co).  X: luoi diem (m, n, 3), hang 0 = phia chan long tren cung, long do ve hang cuoi.
    huong: vec 3 (None = theo cot cua luoi); ngoai: vec 3 chi phia ngoai de lat dung mat; dai: so hoac (m, n). Cac tham so khac nhu vanh_long.
    vd: mang_long('hong_long_l', X, dai=.16, ngoai=(0, -1, 0), xuong='pelvis')"""
    X = np.asarray(X, float); r = np.random.default_rng(seed); U = r.uniform; X = np.stack([deu(q, 40) for q in np.moveaxis(np.stack([deu(q, 40) for q in X]), 1, 0)], 1); du, dv = np.gradient(X, axis=1), np.gradient(X, axis=0); N = nm(np.cross(du, dv)); A = np.linalg.norm(np.cross(du, dv), axis=-1)
    if ngoai is not None and (N.reshape(-1, 3) @ np.asarray(ngoai, float)).mean() < 0: N = -N
    H = nm(dv) if huong is None else nm(np.broadcast_to(np.asarray(huong, float), X.shape)); H = nm(H - N * (H * N).sum(-1)[..., None] * .9); S = A.sum() * (40 / 39) ** 2; g = _Gom(); dl = np.asarray(dai, float); dl = np.broadcast_to(dl, (40, 40)) if dl.ndim == 0 else phong2(dl, 40, 40)
    n = max(int(S / (rong * float(dl.mean()) * .30) * day), 8); hang = max(int(np.sqrt(n * .9)), 2); p = (A / A.sum()).ravel(); q = r.choice(1600, n * 5, p=p); C = np.stack([(q // 40 + U(-.5, .5, n * 5)) / 39, (q % 40 + U(-.5, .5, n * 5)) / 39], 1).clip(0, 1); lay = lambda M: np.stack([lay2(M[..., i], C[:, 1], C[:, 0]) for i in range(3)], 1); P = lay(X); k = [0]; d = np.linalg.norm(P - P[0], axis=1)
    for _ in range(n - 1): i = int(np.argmax(d * U(.85, 1, len(d)))); k.append(i); d = np.minimum(d, np.linalg.norm(P - P[i], axis=1))          # diem rai deu nhung khong thanh hang
    P, h, o_ = P[k], nm(lay(H)[k]), nm(lay(N)[k]); v = C[k, 0]; ln = lay2(dl, C[k, 1], v) * U(1 - .32 * xu, 1 + .2 * xu, n); t_ = np.cross(h, o_); ch = fbm(P + seed, 1 / (rong * 2.2), 2); ch2 = fbm(P + seed + 7, 1 / (rong * 2.4), 2); lo = np.clip(loe * (1 + .9 * xu * ch2 * 2) + U(-.1, .1, n) * xu, .02, .9)
    nh = r.random(n) < .42; c = np.array([LONG_NHON[a] if b else LONG_RAM[a % 5] for a, b in zip(r.integers(8, size=n), nh)], float); w = np.where(nh, rong * .85, rong * 1.35) * U(.85, 1.2, n)
    _the(g, P + o_ * .003, nm(h * (1 - lo)[:, None] + o_ * lo[:, None]), o_, ln, w, np.tile((0, 0, -ru), (n, 1)), t_ * (ch * 1.1 * xu)[:, None], c, seg, U(-.45, .45, n), r, cong=np.full(n, .3 * loe))
    if nen:
        Y = X[::5][:, ::5]; Y = np.concatenate([Y, X[-1:, ::5]], 0) if len(Y) < 9 else Y; Y = np.concatenate([Y, X[::5, -1:] if len(X[::5]) == len(Y) else np.concatenate([X[::5, -1:], X[-1:, -1:]], 0)], 1); m, b = Y.shape[:2]; L = np.linalg.norm(np.diff(Y, axis=1), axis=-1).mean(0); L = np.r_[0, np.cumsum(L)] / .8; F, Uv = [], []
        for a in range(m - 1):
            for j in range(b - 1): F.append((a * b + j, a * b + j + 1, (a + 1) * b + j + 1, (a + 1) * b + j)); v0, v1 = (.126, .066) if a % 2 == 0 else (.066, .006); Uv += [(L[j], v0), (L[j + 1], v0), (L[j + 1], v1), (L[j], v1)]
        Nn = np.repeat(np.repeat(N[::5][:, ::5][:1, :1], m, 0), b, 1) * 0 + nm(np.cross(np.gradient(Y, axis=1), np.gradient(Y, axis=0))); s = np.sign((Nn * N.mean((0, 1))).sum()) or 1; F = np.array(F)
        if s < 0: F = F[:, ::-1]; Uv = np.array(Uv).reshape(-1, 4, 2)[:, ::-1]
        g.them(Y, F, Uv, Nn * s)
    return _gan(g.xong(ten, mat or mat_long()), xuong)


# ================================================================== BOM TOC
def moc_toc(goc, huong, dai, truong, buoc=22, quan=.72):
    """Moc duong dan toc: N soi tu goc (N, 3), huong dau (N, 3), chieu dai (N,). truong(P, t, i) -> vec (N, 3) keo soi di (t 0..1 doc soi, i = 0..N-1); quan: quan tinh 0..1.
    truong co the tra ve (vec, P_moi) de day diem ra khoi khoi dac. Tra ve mang (N, buoc + 1, 3) dua thang vao long_toc()."""
    P = np.asarray(goc, float).copy(); D = nm(np.asarray(huong, float)); L = np.broadcast_to(np.asarray(dai, float), (len(P),)); Q = [P.copy()]; i = np.arange(len(P))
    for k in range(buoc):
        v = truong(P, (k + .5) / buoc, i); P2 = None
        if isinstance(v, tuple): v, P2 = v
        if P2 is not None: P = P2
        D = nm(D * quan + nm(v) * (1 - quan)); P = P + D * (L / buoc)[:, None]; Q.append(P.copy())
    Q = np.stack(Q, 1); Q[:, 1:-1] = Q[:, 1:-1] * .5 + (Q[:, :-2] + Q[:, 2:]) * .25; return Q


def long_toc(ten, G, r=.04, det=.42, xoan=.7, the=3, bay=1, song=.02, cot=None, tam=None, seg=12, loi=True, seed=0, xuong=None, mat=None):
    """Lon toc hinh ngon lua: loi dac det hai mat, thon nhon, van xoan + the alpha soi thua om quanh + soi bay o ngon.
    G: danh sach duong dan (k >= 3, 3) tu chan toc toi ngon. r: nua be rong lon (so hoac moi lon mot so). det: do day / rong. xoan: do van. the: so the soi quanh moi lon; bay: so soi bay o ngon.
    song: bien do luon song (met) tang dan ve ngon. cot: cot mau 0 toi .. 3 sang (so, mang, hoac None = ngau nhien). tam: diem tam khoi toc, hoac ham P -> phap tuyen, de bong do nhu mot khoi (nen co).
    seg: so doan doc lon (tam giac = 8*seg loi + 2*(seg-2) moi the). loi=False: chi the soi.
    vd: long_toc('dau_bom', duong_dan, r=.045, tam=MANE['c'], xuong=['head', 'mane_m_01', ...])"""
    q = np.random.default_rng(seed); U = q.uniform; g = _Gom(); n = len(G); R = np.broadcast_to(np.asarray(r, float), (n,)); fn = tam if callable(tam) else (lambda P: nm(P - np.asarray(tam, float))) if tam is not None else None

    def day_(C, k, ph, a, kep):          # them song + khung quay quanh duong
        t = np.linspace(0, 1, len(C)); T = nm(np.gradient(C, axis=0)); No = fn(C) if fn else np.tile(nm(np.array([.2, -.5, .85])), (len(C), 1)); W = nm(np.cross(T, No)); No = np.cross(W, T); s = song * a * ss(.15, 1, t); f = 2 * np.pi * dai_duong(C) / U(.50, .85); C = C + W * (s * np.sin(f * t + ph))[:, None] + No * (s * .55 * np.sin(f * t * 1.17 + ph * 1.9))[:, None]
        T = nm(np.gradient(C, axis=0)); q_ = np.r_[0, np.cumsum(1. / len(C) + .30 * np.linalg.norm(np.diff(T, axis=0), axis=1))]; t = np.interp(np.linspace(0, q_[-1], k + 1), q_, t); C = _tai(C, t); T = nm(np.gradient(C, axis=0)); W = nm(np.cross(T, nm(_tai(No, t)))); return C, T, W, np.cross(W, T), t          # doan ngan o cho cong

    def keo(C, them, cu):          # keo dai ngon, cong len
        if them <= 0: return C
        d = nm(C[-1] - C[-3]); L = dai_duong(C) * them; e = nm(cu - d * (cu @ d)); k = np.linspace(0, 1, 5)[1:, None]; return np.vstack([C, C[-1] + d * L * k + e * L * .45 * k ** 2])
    for i in range(n):
        C0 = deu(G[i], 40); L = dai_duong(C0); rr = R[i]; ph, a = U(0, 6.28), U(.6, 1.3); c = int(cot if np.ndim(cot) == 0 else cot[i]) if cot is not None else int(q.choice(4, p=(.15, .3, .3, .25)))
        S = max(int(round(seg * min(1.45, max(.5, L / .7)))), 5)
        if loi:
            C, T, W, No, t = day_(deu(C0, 72), S, ph, a, 1); g_ = (U(-1, 1) * .5 + U(-1, 1) * xoan * 1.5 * ss(.1, 1, t))[:, None]; W, No = W * np.cos(g_) + No * np.sin(g_), No * np.cos(g_) - W * np.sin(g_); b = rr * np.interp(t, [0, .10, .30, .62, .86, 1], [.55, .85, 1, .86, .56, .26]) * (1 + .12 * np.sin(t * 9 + ph)); e = det * b * np.interp(t, [0, .3, .8, 1], [1, 1, .8, .35])
            X = np.stack([C - W * b[:, None], C + No * e[:, None], C + W * b[:, None], C - No * e[:, None]], 1); vo = fn(C) if fn else No; Nn = nm(np.stack([-W * .75 + No * .45, No, W * .75 + No * .45, -No], 1) + vo[:, None] * .55); x0, y0, w, h = BOM_DAY[c]; u = np.array([x0 + 3, x0 + w / 2, x0 + w - 3, x0 + w / 2, x0 + 3]) / 1024; u = u[::-1] if q.random() < .5 else u; v = 1 - (.004 + .992 * t); F, uv = [], []
            for j in range(S):
                for k in range(4): F.append((j * 4 + k, j * 4 + (k + 1) % 4, (j + 1) * 4 + (k + 1) % 4, (j + 1) * 4 + k)); uv += [(u[k], v[j]), (u[k + 1], v[j]), (u[k + 1], v[j + 1]), (u[k], v[j + 1])]
            g.them(X, F, uv, Nn)
        for k in range(the + bay):
            by = k >= the; t0 = U(.35, .7) if by else U(0, .30); cu = nm(np.array([U(-.4, .9), U(-.2, .6), U(.0, 1.2)])); C = keo(C0[int(t0 * 39):], U(.12, .35) if by else U(.02, .16), cu); st = max(int(S * (1 - t0) * (1.0 if by else .85)), 4); C, T, W, No, t = day_(deu(C, 60), st, ph + U(-.7, .7), a * U(.8, 1.6), 0); z = U(-1, 1); lech = rr * z * (.75 + .75 * t ** 1.4 * U(.4, 1.6)); nho = rr * det * U(.55, 1.25) + rr * U(0, .5) * t; C = C + W * lech[:, None] + No * nho[:, None]
            g_ = (z * .75 + U(-.5, .5) + U(-1, 1) * .9 * t)[:, None]; W, No = W * np.cos(g_) + No * np.sin(g_), No * np.cos(g_) - W * np.sin(g_); cell = BOM_BAY[q.integers(2)] if by else BOM_LON[q.integers(2)] if q.random() < .6 else BOM_SOI[q.integers(3)]; b = rr * (U(.35, .6) if by else U(.75, 1.15) if cell[2] == 96 else U(.6, .95)) * np.interp(t, [0, .15, .6, 1], [.6, 1, .95, .5])
            X = np.stack([C - W * b[:, None], C + W * b[:, None]], 1); vo = fn(C) if fn else No; Nn = np.repeat(nm(No * .6 + vo * .8)[:, None], 2, 1); x0, y0, w, h = cell; u = [(x0 + 2) / 1024, (x0 + w - 2) / 1024][::1 if q.random() < .5 else -1]; v = 1 - (.004 + .992 * t); F, uv = [], []
            for j in range(st): F.append((j * 2, j * 2 + 1, j * 2 + 3, j * 2 + 2)); uv += [(u[0], v[j]), (u[1], v[j]), (u[1], v[j + 1]), (u[0], v[j + 1])]
            g.them(X, F, uv, Nn)
    return _gan(g.xong(ten, mat or mat_bom()), xuong)


# khoi bom cua boss: q(P) = 1 tren mat khoi MANE, phia duoi tam khoi thanh ong lui dan ra sau lung
def bom_q(P):
    """Khoang cach chuan hoa toi khoi bom (1 = mat ngoai) va huong ra ngoai."""
    c, r = np.array(MANE["c"]), np.array(MANE["r"]); d = P - c; z = np.minimum(d[:, 2], 0); d = d.copy(); d[:, 1] += z * .40; d[:, 2] = np.maximum(d[:, 2], z * .12); q = np.linalg.norm(d / r, axis=1); n = d / r ** 2; return q, nm(n + np.array([0, 0, 1e-5]))


def chum_toc(D, k, manh=.7, toe=.35, seed=0):
    """Tum cac duong dan D (N, S+1, 3) thanh k bui lon: than hoi tu ve duong giua bui, ngon toe nhe. Lam mat ve song song nhu cao."""
    r = np.random.default_rng(seed); D = np.asarray(D, float); F_ = np.concatenate([D[:, 0] * .7, D[:, D.shape[1] // 2]], 1); c = [int(r.integers(len(D)))]; d = np.linalg.norm(F_ - F_[c[0]], axis=1)
    for _ in range(min(k, len(D)) - 1): i = int(np.argmax(d)); c.append(i); d = np.minimum(d, np.linalg.norm(F_ - F_[i], axis=1))
    j = np.argmin(np.linalg.norm(F_[:, None] - F_[c][None], axis=2), 1); t = np.linspace(0, 1, D.shape[1]); w = (manh * r.uniform(.6, 1.15, len(D)))[:, None] * (ss(.10, .62, t) - toe * ss(.66, 1, t)); return D + (D[np.array(c)[j]] - D) * w.clip(0, .95)[..., None]


def bom_do(ten="dau_bom", seed=4, nhieu_=1., gio=(.55, .25, .15), xuong=True):
    """Ca khoi bom do dung vi tri khung.py (~28k tam giac khi nhieu_=1): lop toi trong, lop giua, lop ngoai, vanh truoc om mat na vut len nhu lua, soi bay. gio: huong gio. Tra ve MOT vat, da gan xuong head + mane_*.
    vd: b = bom_do('dau_bom')          # chan toc nam sau vien mat na (y ~ -.60, rong +-.19, dinh z 2.80)"""
    r = np.random.default_rng(seed); U = r.uniform; cm, rm = np.array(MANE["c"]), np.array(MANE["r"]); gio = np.asarray(gio, float); N = lambda k: max(int(k * nhieu_), 3); O = []; phap = lambda P: bom_q(P)[1]; G9 = 2.39996

    def goc(n, q):          # chan toc rai tren mat q cua khoi bom, bo phia mat na va phia duoi truoc
        m = n * 5; i = np.arange(m) + .5; z = 1 - 2 * i / m; a = i * G9 + len(O); u = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1); P = cm + u * rm * q; ok = ~((P[:, 1] < -.36) & (np.abs(P[:, 0]) < .20) & (P[:, 2] < 2.86)) & (u[:, 2] > -.62) & ~((u[:, 2] < -.1) & (P[:, 1] < -.30)); P, u = P[ok], u[ok]; k = r.permutation(len(P))[:n]; return P[k], u[k]

    def vanh(n):          # vanh chan toc om mat na: goc 0 = ben trai boss, 90 = dinh
        a = np.radians(np.linspace(-32, 212, n) + U(-6, 6, n)); u = np.stack([np.cos(a), np.zeros(n), np.sin(a)], 1); return np.stack([.185 * u[:, 0], -.60 + .06 * U(-1, 1, n) + .05 * np.abs(u[:, 0]), 2.50 + .29 * u[:, 2]], 1), u

    lx = U(-1, 1, 97)          # moi lon lech ngang mot chut, khong re ngoi

    def truong(qd, nang, phong, day=5.):
        """qd: lop q muc tieu; nang: ngon bay ra ngoai; phong: gio"""
        def f(P, t, i):
            q, o = bom_q(P); sau = ss(-.30, .28, P[:, 1]); ben = ss(.10, .34, np.abs(P[:, 0])) * ss(2.95, 2.60, P[:, 2]); d = np.stack([np.clip(P[:, 0] / .20, -1, 1) * .22 * (1 - sau) + lx[i % 97] * .45, .95 * (1 - .8 * sau), -(1.45 * sau + .60 * ben)], 1); d -= o * (d * o).sum(1)[:, None]; cx = np.stack([fbm(P + k, 1.9, 2) for k in (3.1, 11.7, 23.9)], 1)
            k = np.clip((qd[i] - q) * day, -1.2, 1.8); e = ss(.40, 1, np.full(len(P), t))[:, None]; return nm(d) + o * k[:, None] + cx * .68 + (gio * phong[i][:, None] + o * nang[i][:, None] + np.array([0, 0, .75]) * (nang[i] * (1 - .9 * sau))[:, None]) * e
        return f

    def lop(P, q0, dai, qd, nang, phong, r_, cot, the, bay, seg, song, xoan=.7, loi=True, det=.42, quan=.74, chum=0, day=5.):
        n = len(P); D = moc_toc(P, q0, U(*dai, n) * (1 + .25 * ss(-.3, .15, P[:, 1])), truong(U(*qd, n), U(*nang, n), U(*phong, n), day), quan=quan)
        if chum: D = chum_toc(D, max(int(n / chum), 2), seed=seed + len(O))
        O.append(long_toc("_b%d" % len(O), D, U(*r_, n) * (.75 + .5 * U(0, 1, n) ** 2), det, xoan, the, bay, song, r.choice(cot, n), phap, seg, loi, seed + len(O)))
    xuoi = lambda u: nm(u * (1, .6, 1) + np.array([0, .55, .15]))
    # vo trong toi mau: khong bao gio ho so
    g = _Gom(); f, b = np.meshgrid(np.radians(np.linspace(-15, 222, 15)), np.radians(np.linspace(-74, 74, 9)), indexing="ij"); u = np.stack([np.sin(b), -np.cos(b) * np.cos(f), np.cos(b) * np.sin(f)], -1); X = cm + u * rm * (.46 + .34 * ss(np.radians(35), np.radians(100), f))[..., None]; Fv, uv = [], []
    for a in range(14):
        for c in range(8):
            Fv.append((a * 9 + c, a * 9 + c + 1, (a + 1) * 9 + c + 1, (a + 1) * 9 + c)); x0, x1 = (8, 120)[::1 if c % 2 else -1]; v0, v1 = .84 - .38 * a / 14, .84 - .38 * (a + 1) / 14; uv += [(x0 / 1024, v0), (x1 / 1024, v0), (x1 / 1024, v1), (x0 / 1024, v1)]
    Fv = np.array(Fv); s_ = np.cross(X[5, 5] - X[5, 4], X[6, 4] - X[5, 4]) @ u[5, 4]
    if s_ < 0: Fv = Fv[:, ::-1]; uv = np.array(uv).reshape(-1, 4, 2)[:, ::-1]
    g.them(X, Fv, uv, u); O.append(g.xong("_bv", mat_bom()))
    P, u = goc(N(30), .62); lop(P, xuoi(u), (.70, .95), (.82, .90), (0, 0), (0, .1), (.080, .115), [0], 0, 0, 8, .020, .3, det=.22)
    P, u = goc(N(34), .68); lop(P, xuoi(u), (.66, .95), (.90, .98), (0, .15), (.05, .3), (.042, .062), [0, 1, 2, 2], 1, 0, 11, .040, chum=2.5)
    P, u = goc(N(68), .72); lop(P, xuoi(u), (.62, 1.0), (.99, 1.08), (.1, .6), (.2, .8), (.030, .054), [1, 2, 3, 3], 1, 1, 13, .050, .40, det=.24, chum=3)
    P, u = vanh(N(18)); lop(P, nm(u + np.array([0, .75, .10])), (.50, .75), (.86, .95), (.1, .5), (.1, .5), (.054, .080), [0, 1, 1, 2], 1, 0, 11, .024, chum=2)
    P, u = vanh(N(34)); lop(P, nm(u + np.array([0, .30, .30])), (.45, .80), (.98, 1.12), (.6, 1.6), (.3, 1.1), (.030, .056), [1, 2, 2, 3, 3], 2, 1, 15, .044, .9, chum=2.4)

    def lua(phong, len_):          # ngon lua: khong bam khoi, vut cheo ra roi cong len theo gio
        def f(P, t, i):
            _, o = bom_q(P); e = ss(.25, .95, np.full(len(P), t))[:, None]; cx = np.stack([fbm(P + k, 2.6, 1) for k in (41.1, 51.7, 63.9)], 1); return o * .75 + np.array([0, .55, .1]) * (1 - e) + (np.array([0, 0, 1.]) * len_[i][:, None] + gio * phong[i][:, None]) * e + cx * 1.1
        return f
    n = N(30); a = np.radians(np.linspace(2, 178, n) + U(-5, 5, n)); u = np.stack([np.cos(a), U(-.45, .45, n), np.sin(a)], 1); P = cm + nm(u) * rm * .78; q0 = nm(nm(u) * (.8, .3, .7) + np.array([0, .8, .0])); D = moc_toc(P, q0, U(.24, .44, n), lua(U(.2, 1.4, n), U(.2, 1.0, n)), quan=.78); O.append(long_toc("_bl", D, U(.022, .040, n), .5, .9, 1, 1, .050, r.choice([1, 3, 3, 2], n), phap, 14, seed=seed + 50))
    P, u = goc(N(12), .72); lop(P, xuoi(u), (.55, .95), (1.05, 1.20), (.4, 1.2), (.3, 1.2), (.022, .034), [1], 1, 2, 13, .044, 1., False)
    P, u = vanh(N(10)); lop(P, nm(u + np.array([0, .3, .3])), (.55, .85), (1.08, 1.25), (.8, 1.6), (.3, 1.4), (.020, .034), [2], 1, 2, 13, .044, 1., False)
    o = join(O, ten); print("BOM", tris(o), "tam giac")
    if xuong: skin(o, ["head"] + ["mane_%s_%02d" % (k, i) for k in "mlr" for i in (1, 2, 3)] + ["mane_t_01"], power=4., bias={"mane_t_01": 1.25})
    return o


# ================================================================== VAI RACH: ve tranh
def _rang(x, k, sau, r, mu=.62):
    """Duong rang cua 1D: 0 o mui nhon, sau dan o day khe (khe tron, mui nhon). x tang dan."""
    d = r.uniform(.45, 1.7, k + 2); d = np.cumsum(d); d = x[0] + (d - d[0]) / (d[-1] - d[0]) * (x[-1] - x[0]) * 1.02; i = np.clip(np.searchsorted(d, x) - 1, 0, k); q = (x - d[i]) / (d[i + 1] - d[i]); w = (d[i + 1] - d[i]) / (d[-1] - d[0]) * (k + 1); lech = r.uniform(.55, 1.8, k + 2)[i]; s = sau * r.uniform(.45, 1.25, k + 2)[i] * w ** .5; return s * np.sin(np.pi * np.clip(q, 0, 1) ** lech) ** mu


def _noi(M):
    """Giu phan vai dinh lien voi mep tren, bo manh vun bay lo lung."""
    h, w = M.shape; G = np.zeros_like(M); G[:5] = M[:5]
    def hang(y, y0):
        m = M[y]; l = np.cumsum(m & ~np.r_[False, m[:-1]]) * m; k = np.bincount(l, weights=(G[y0] | G[y]) & m, minlength=1) > 0; k[0] = False; G[y] = k[l]
    for _ in range(3):
        for y in range(1, h): hang(y, y - 1)
        for y in range(h - 2, -1, -1): hang(y, y + 1)
    return G


def ve_tam_vai(w, h, W, H, seed=0, lai=6, dai=.22, khe=.45, so_khe=None, ben=.03, lo=8, lo_r=(.010, .042), nghieng=.14, mau=("#582C2C", "#2E181A", "#8C5E55"), ban=.5, bui=.5, det=.0045, gap=None, tua=.014, thu=.55):
    """Ve mot tam vai rach (rong w x cao h px = W x H met) -> BC (h, w, 4), N, ORM, hang 0 = mep tren.
    lai: so luoi rach lon o gau; dai: chieu sau khe giua cac luoi (m); khe, so_khe: duong rach sau (ti le chieu cao) va so duong; ben: rach hai mep ben (m); lo: so lo thung, lo_r: ban kinh (m); nghieng: do cong cua luoi;
    mau: (nen, ranh toi, song sang bac); ban: vet ban + mau kho 0..1; bui: bac bui o song nep; det: buoc soi det (m); gap: mang do cao nep gap -1..1; tua: soi tua thua ra (m); thu: do dai ngan khac nhau giua cac luoi (ti le dai)."""
    r = np.random.default_rng(seed); U = r.uniform; sx, sy = w / W, h / H; k_ = [seed * 100]
    def n(lx, ly, p=1.2): k_[0] += 1; return nhieu2(h, w, max(lx * sx, .6), max(ly * sy, .6), k_[0], p)
    y, x = np.mgrid[0:h, 0:w].astype(F4); x = (x + .5) / sx; y = (y + .5) / sy; v = y / H; lon, vua, nho = n(.09, .13), n(.018, .026), n(.004, .005, 1.)
    xt = np.linspace(-.4 * W, 1.4 * W, 6000); kk = lambda q: max(int(q * 1.8), 2); tip = np.interp(xt, np.linspace(xt[0], xt[-1], kk(lai) + 1), U(0, dai * thu, kk(lai) + 1)); z = tip + _rang(xt, kk(lai), dai, r) + _rang(xt, kk(lai * 3), dai * .26, r) + _rang(xt, kk(lai * 9), dai * .06, r); z -= z[(xt > 0) & (xt < W)].min()
    y0 = H - dai * 1.6; lech = nghieng * np.maximum(y - y0, 0) ** 2 / (dai * 1.6) * np.sin(x / W * 5.1 + seed) + .07 * W / max(lai, 1) * lon * ss(H - dai * 2.5, H, y); xs = x + lech; g = np.gradient(z, xt); D = (H - np.interp(xs, xt, z) - y) / np.sqrt(1 + (.75 * np.interp(xs, xt, mo_1(np.abs(g), 25))) ** 2)
    for _ in range(so_khe if so_khe is not None else max(int(lai * .5), 1)):
        a, b = U(.06, .94) * W, H - dai * .5 - U(.2, 1) * khe * H; t = np.clip((y - b) / (H - b), 0, 1); D = np.minimum(D, np.hypot(xs - a - .02 * lon * t, np.maximum(b - y, 0)) - U(.004, .016) * (W / lai / .3) ** .5 * t ** .7 * 1.6)
    if ben: 
        yt = np.linspace(0, H, 3000); L_, R_ = (_rang(yt, max(int(H / .13), 2), ben, r, .8) + _rang(yt, max(int(H / .035), 3), ben * .25, r) + ben * .5 for _ in "ab"); e = ss(.03, .30, y / H); D = np.minimum(D, np.minimum(x - np.interp(y, yt, L_) * e, W - x - np.interp(y, yt, R_) * e) + .002 * (1 - e))
    goc = np.full((h, w), 9., F4)
    for _ in range(lo):
        cx, cy = U(.07, .93) * W, H - dai * .6 - U(0, 1) ** 1.5 * .70 * H; a = lo_r[0] + (lo_r[1] - lo_r[0]) * U(0, 1) ** 1.7; b = a * U(1.2, 2.8); xi = U(-.35, .35); m = 2 * b + .05; j0, j1, i0, i1 = [int(np.clip(q, 0, l)) for q, l in (((cy - m) * sy, h), ((cy + m) * sy, h), ((cx - m) * sx, w), ((cx + m) * sx, w))]
        if j1 - j0 < 2 or i1 - i0 < 2: continue
        s = (slice(j0, j1), slice(i0, i1)); q = np.hypot((x[s] - cx + (y[s] - cy) * xi) / a, (y[s] - cy) / b); goc[s] = np.minimum(goc[s], (q - 1) * a + vua[s] * a * .22 + nho[s] * .0012 + .3 * a * np.sin(3 * np.arctan2(y[s] - cy, x[s] - cx) + cx * 90) * .5)
    D = np.minimum(D, goc); D = D + (vua * .0019 + nho * .0012) * ss(.0, .10, v); px = 1 / min(sx, sy); s1, s2 = n(.0011, .06, 1.), n(.05, .0011, 1.); tu = np.where(s1 > 1.0, tua * .55, 0) + np.where(s1 > 1.7, tua * .6, 0); tu = np.maximum(tu, np.where((s2 > 1.6) & (goc < .006), tua * .5, 0)); A = np.maximum(np.clip(D / px + .5, 0, 1), np.clip((D + tu) / px, 0, 1) * .85 * ss(.02, .1, v)); mep = np.minimum(np.minimum(x * sx, w - x * sx), h - y * sy) > 1.5; A = A * mep; A = np.where((A > .4) & ~_noi(A > .4), 0, A)
    tx, ty = max(det * sx, 4.) , max(det * sy, 4.); wx, wy = x * sx + 1.6 * n(.05, .05), y * sy + 1.6 * n(.06, .03); a, b = np.sin(wx * np.pi / tx), np.sin(wy * np.pi / ty); o = np.sign(np.sin(wx * np.pi / tx * .5 + .01) * np.sin(wy * np.pi / ty * .5 + .01)); we = np.where(o > 0, np.abs(a) ** .6 * (.70 + .30 * np.abs(b)), np.abs(b) ** .6 * (.70 + .30 * np.abs(a))) * (1 + .20 * n(.0015, .04, 1.)) * (1 - .30 * ss(.4, 1.5, vua))
    G = phong2(gap, h, w) if gap is not None else n(.05, .40, 1.6) * .6; nh1, nh2 = n(.030, .22, 1.5), n(.022, .030); gan = np.exp(-(n(.045, .11, 1.6) / .13) ** 2); Hh = we * tx / sx * .11 + nh1 * .0022 + nh2 * .0009 - gan * .0011 + ss(0, .003, D) * ss(.009, .003, D) * .0009
    nen, toi, sang = map(hx, mau); to = (h, w, 1); C = np.tile(nen, to); C = _ts(C, toi, ss(.15, -1.6, G + .28 * n(.12, .30) + .18 * nh1) * .90); C = _ts(C, sang, ss(.15, 1.25, G + .45 * n(.07, .28) + .2 * nh1) * .75 * bui); C = _ts(C, sang * .5 + .22, ss(.7, 1.9, n(.10, .22)) * ss(.0, .8, G + .3) * .32 * bui)
    do = ss(.42, 1.02, v + .11 * n(.09, .16)); C = _ts(C, hx("#6E5A52"), do * .70 * ban); C = _ts(C, hx("#3A2C28"), ss(.80, 1.08, v + .05 * vua + .06 * lon) * .55 * ban); st = n(.06, .10, 1.5) + .16 * vua; C = _ts(C, hx("#210F0F"), ss(1.25, 1.55, st) * .80 * ban); C = _ts(C, hx("#1B0D0C"), np.exp(-((st - 1.22) / .05) ** 2) * .35 * ban)
    f1, _, idc = cells(np.stack([x, y * .8, 0 * x], -1).reshape(-1, 3)[::1], 38., seed) if w * h < 3e5 else (np.ones(h * w), 0, np.zeros(h * w)); C = _ts(C, hx("#1B0D0C"), (ss(.30, .20, f1.reshape(h, w) + .06 * nho) * (idc.reshape(h, w) > .8)) * .6 * ban)
    C = C * (1 + .085 * n(.0035, .30, 1.))[..., None].clip(.6, 1.5) * (1 + .05 * n(.0016, .03, 1.))[..., None] * (.90 + .14 * we)[..., None]; vm = ss(.0035, .0005, np.abs(D - .001)); C = _ts(C, C * 1.45 + .05, vm * .7 * (nho > -.7)); C = C * (1 - .34 * ss(.030, .004, D) * (1 - vm))[..., None]
    gx = (np.roll(Hh, -1, 1) - np.roll(Hh, 1, 1)) * .5 * sx; gy = (np.roll(Hh, 1, 0) - np.roll(Hh, -1, 0)) * .5 * sy; N = nm(np.stack([-gx.clip(-1.5, 1.5) * .8, -gy.clip(-1.5, 1.5) * .8, np.ones_like(gx)], -1)); ao = np.clip(.80 + .20 * G.clip(-1.6, 1) - .10 * gan, .30, 1) * (.90 + .10 * we); ro = np.clip(.88 + .03 * vua - .16 * ss(1.25, 1.55, st) * ban, .5, 1)
    return np.concatenate([C.clip(0, 1), A[..., None]], -1).astype(F4), (N * .5 + .5).astype(F4), np.stack([ao, ro, 0 * ro], -1).astype(F4)


def mo_1(a, k): return np.convolve(np.pad(a, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")


class TamVai:
    """Tam tranh dung chung cho nhieu manh vai cua mot vat lieu MB_<ten> (tex/<ten>_BC co alpha, _N, _ORM).
    t = TamVai('lung_vai', 2048); a = vai_rach('lung_ao', X, t, o=(0, 0, .75, 1)); b = vai_rach('lung_khan', Y, t, o=(.75, 0, .25, 1)); t.xong()"""
    def __init__(s, ten, size=2048): s.ten, s.S, s.vat = ten, size, []; s.B = np.zeros((size, size, 4), F4); s.N = np.zeros((size, size, 3), F4); s.N[:] = (.5, .5, 1); s.R = np.zeros((size, size, 3), F4); s.R[:] = (1, .9, 0)

    def o_px(s, o): return [int(round(k * s.S)) for k in o]

    def dat(s, o, m):
        x, y, w, h = s.o_px(o)
        for A, a in zip((s.B, s.N, s.R), m): A[y:y + h, x:x + w] = a[::-1]

    def xong(s):
        """Ghi anh, gan vat lieu cho moi manh. Tra ve danh sach vat."""
        m = s.B[..., 3] > .02; s.B[~m, :3] = s.B[m][:, :3].mean(0) if m.any() else .2; array_png(s.ten + "_BC", s.B); array_png(s.ten + "_N", s.N, True); array_png(s.ten + "_ORM", s.R, True); mt = it_bong(game_material(s.ten, True, True))
        for o in s.vat: o.data.materials.clear(); o.data.materials.append(mt)
        s.B = s.N = s.R = None; print("VAI", s.ten, s.S, [(o.name, tris(o)) for o in s.vat], "%.0fs" % (time.time() - T0)); return s.vat


# ================================================================== VAI RACH: luoi
def _nep(u, v, nep, vong, seed):
    """Do cao nep gap (~ -1.4..1.3, dinh tron, ranh hep) va do lech ngang."""
    q = lambda a, b, s: perlin(np.stack([u * a, v * b, np.full_like(u, seed * 3.71 + s)], -1), seed + 5); w = q(nep * .45, .9, 0) + .4 * q(nep * 1.1, 2.0, 1.3); f = 2 * np.pi * nep * u + w * 4.4; a = np.clip(.70 + 1.5 * q(nep * .42, .8, 2.6), .12, 1.5); h = (np.sqrt(np.cos(f / 2) ** 2 + .015) - .62) / .38; h = h * a + .26 * np.cos(f * 2.13 + 4 * w) * ss(.12, .7, v) + .22 * q(nep * 1.7, 3.5, 4.4); s = -np.sin(f) * a
    if vong: k = (1 - (2 * u - 1) ** 2); f2 = 2 * np.pi * 4.2 * (v - .30 * k ** .8) + 2.2 * w; m = vong * ss(.02, .16, v) * ss(.62, .30, v) * ss(.10, .75, k); h = h * (1 - .80 * m) + m * 1.1 * (np.sqrt(np.cos(f2 / 2) ** 2 + .02) - .62) / .38; s = s * (1 - .8 * m)
    return h, s


def luoi_nep(X, nep=7, sau=.05, sau_tren=.35, vong=0., luoi=.04, ngoai=None, seed=1, lech=.35):
    """Dung mat vai co nep gap that tu luoi/duong dan X -> (P (m, n, 3), N, u, v, W, H, ham nep). Dung rieng khi muon tu lam ban cao / nuong."""
    X = np.stack([deu(c, 48) for c in X], 1) if isinstance(X, (list, tuple)) else np.stack([deu(c, 48) for c in np.moveaxis(np.asarray(X, float), 1, 0)], 1); H = float(np.mean([dai_duong(X[:, j]) for j in range(X.shape[1])])); W = float(np.mean([dai_duong(deu(X[i], 40)) for i in range(0, 48, 6)])); m, n = max(int(round(H / luoi)) + 1, 4), max(int(round(W / luoi)) + 1, 3)
    P = np.stack([deu(r, n) for r in X]); P = np.stack([deu(P[:, j], m) for j in range(n)], 1); N = nm(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    if ngoai is not None and (N.reshape(-1, 3) @ np.asarray(ngoai, float)).sum() < 0: N = -N
    for _ in range(3): N = nm(N + .5 * (np.roll(N, 1, 0) * (np.arange(m) > 0)[:, None, None] + np.roll(N, -1, 0) * (np.arange(m) < m - 1)[:, None, None]))
    v, u = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij"); T = nm(np.gradient(P, axis=1)); fn = lambda a, b: _nep(a, b, nep, vong, seed); h, s = fn(u, v); sau_ = min(sau, .55 * W / max(nep, 1)); A = sau_ * (sau_tren + (1 - sau_tren) * v ** .8); return P + N * (h * A)[..., None] + T * (s * A * lech)[..., None], N, u, v, W, H, fn


def vai_rach(ten, X, tam, o=(0, 0, 1, 1), nep=7, sau=.05, sau_tren=.35, vong=0., luoi=.04, cuon=.05, ngoai=None, xuong=None, neo=None, lot=0., seed=1, lech=.35, size=2048, **ve):
    """Tam vai rach that: nep gap bang luoi, luoi rach dai ngan khac nhau, lo thung vien xo (alpha), tranh ve san (khong can nuong). Tra ve vat.
    X: danh sach duong dan tu mep tren xuong gau, moi duong (k, 3), xep tu mep nay sang mep kia; hoac luoi (m, n, 3) hang 0 = mep tren.
    tam: TamVai dung chung (nho goi tam.xong() cuoi cung) hoac ten tranh 'lung_vai' (tu tao, tu ghi luon, co size px). o: o tranh (x, y, rong, cao) 0..1.
    nep: so nep gap doc; sau: do sau nep (m); sau_tren: ti le do sau o mep tren; vong 0..1: them nep vong hinh chu U nhu vai rủ giua hai vai; luoi: canh o luoi (tam giac = 2*W*H/luoi^2); cuon: ngon luoi quan ra vao (m); ngoai: vec 3 phia mat ngoai.
    xuong: ten xuong; hoac danh sach chuoi xuong, moi duong dan mot chuoi [['cape_a_01', ...], ['cape_b_01', ...]]; hoac danh sach ten cho skin(). neo: (xuong, ti_le) phan mep tren gan cung vao xuong do.
    lot > 0: them lop lot cach vao trong lot met (day vai nhin thay o mep, gap doi tam giac). **ve: lai, dai, khe, so_khe, ben, lo, lo_r, mau, ban, bui, det, tua, nghieng, thu cua ve_tam_vai().
    Vai lanh (khan quang co, dai vai): dai=.01, lo=0, so_khe=0, ben=0; vong kin: lap lai duong dan dau o cuoi danh sach (nep khong khop o cho noi: dat cho noi sau gay, duoi bom).
    vd: vai_rach('choang_ao', [CAPE[k] for k in 'abcde'], 'choang_vai', nep=6, sau=.10, vong=.5, ngoai=(0, 1, 0), lai=8, dai=.30, lo=14, xuong=[['cape_%s_%02d' % (k, i) for i in (1, 2, 3, 4)] for k in 'abcde'], neo=('spine_03', .08))"""
    P, N, u, v, W, H, fn = luoi_nep(X, nep, sau, sau_tren, vong, luoi, ngoai, seed, lech); m, n = u.shape; t = TamVai(tam, size) if isinstance(tam, str) else tam; px = t.o_px(o); b, a = np.meshgrid(np.linspace(0, 1, 160), np.linspace(0, 1, 160), indexing="ij"); ve = dict(ve); dai = ve.get("dai", .22); lai = ve.get("lai", 6)
    M = ve_tam_vai(px[2], px[3], W, H, seed, gap=fn(a, b)[0].clip(-1.6, 1.4), **ve); t.dat(o, M); k = ss(1 - min(dai * 1.5 / H, .9), 1.02, v); z = lambda f, s: perlin(np.stack([u * f, v * .8, np.full_like(u, s + seed)], -1), seed + 31); T = nm(np.gradient(P, axis=1)); P = P + N * (cuon * k ** 1.4 * (z(lai * 1.1, .3) * 1.5 + .7 * z(lai * 2.6, 5.1)))[..., None] + T * (cuon * .7 * k ** 1.4 * z(lai * .9, 9.7))[..., None]
    A = M[0][..., 3]; hi, wi = np.linspace(0, px[3], m).astype(int), np.linspace(0, px[2], n).astype(int); co = np.maximum.reduceat(np.maximum.reduceat(A, hi[:-1], 0), wi[:-1], 1) > .25; i, j = np.nonzero(co); q = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], 1); e = np.cross(P[0, 1] - P[0, 0], P[1, 0] - P[0, 0]) @ N[0, 0]; q = q if e > 0 else q[:, ::-1]; V = P.reshape(-1, 3)
    Uv = np.stack([px[0] + 2.5 + (px[2] - 5) * u.ravel(), px[1] + px[3] - 2.5 - (px[3] - 5) * v.ravel()], 1) / t.S; us, k = np.unique(q, return_inverse=True); q = k.reshape(q.shape); V, Uv, uu, vv = V[us], Uv[us], u.ravel()[us], v.ravel()[us]
    if lot: V = np.vstack([V, V - N.reshape(-1, 3)[us] * lot]); q = np.vstack([q, q[:, ::-1] + len(us)]); Uv, uu, vv = np.vstack([Uv, Uv]), np.r_[uu, uu], np.r_[vv, vv]
    ob = mesh(ten, V, q, None, uv=Uv[q.ravel()]); t.vat.append(ob)
    if xuong is None: pass
    elif isinstance(xuong, str): rigid(ob, xuong)
    elif isinstance(xuong[0], str): skin(ob, list(xuong))
    else: xuong_vai(ob, uu, vv, X, xuong, neo)
    if isinstance(tam, str): t.xong()
    return ob


def xuong_vai(ob, u, v, X, chuoi, neo=None):
    """Trong so muot theo (u, v) cua tam vai: chuoi[i] = ten cac xuong cua duong dan thu i. neo = (xuong, ti le tren)."""
    X = [np.asarray(c, float) for c in X] if isinstance(X, (list, tuple)) else [np.asarray(X)[:, j] for j in np.linspace(0, np.asarray(X).shape[1] - 1, len(chuoi)).astype(int)]; mid = np.stack([deu(c, 9)[4] for c in X]); uc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; uc /= uc[-1]; ten, W = [], []; f = np.interp(u, uc, np.arange(len(uc)))
    for c, ch in enumerate(chuoi):
        L = np.array([np.linalg.norm(BONE[b][1] - BONE[b][0]) for b in ch]); s = np.r_[0, np.cumsum(L)] / L.sum(); g = np.interp(v, (s[1:] + s[:-1]) / 2, np.arange(len(ch))) if len(ch) > 1 else 0 * v; wc = np.clip(1 - np.abs(f - c), 0, 1)
        for i, b in enumerate(ch): ten.append(b); W.append(wc * np.clip(1 - np.abs(g - i), 0, 1))
    if neo: k = ss(neo[1], neo[1] * .3, v); W = [w * (1 - k) for w in W]; ten.append(neo[0]); W.append(k)
    t_ = list(dict.fromkeys(ten)); W = [sum(w for n, w in zip(ten, W) if n == a) for a in t_]; ten = t_          # nhieu chuoi dung chung mot xuong: cong don
    W = np.stack(W, 1); np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); W[W < .02] = 0; W /= W.sum(1, keepdims=True); return set_weights(ob, ten, W)


# ================================================================== MANH CO, SOI TUA, DAY, DA QUAN: tranh dung chung tex/vai_tua_* 1024
TUA_XAM = [(i * 128, 216, 128, 808) for i in range(4)]; TUA_DO = [(512 + i * 128, 216, 128, 808) for i in range(2)]; TUA_SOI = [(768, 216, 128, 808)]; TUA_DAY_SOI = [(896, 216, 128, 808)]; BANG = dict(day=(0, 72), da=(76, 180), chi=(184, 212))          # BANG: dai lap ngang (y0, y1 px)


def ve_tua():
    cells_ = []; xam = ("#6B625B", "#3A3431", "#978C81"); nau = ("#64504B", "#33282A", "#8E776E")
    for k, c in enumerate(TUA_XAM): cells_.append((c, ve_tam_vai(c[2], c[3], .16, .80, 300 + k, lai=(2, 1.2, 2.2, 1.4)[k], dai=(.46, .40, .50, .46)[k], khe=.5, so_khe=2, ben=.004, lo=2, lo_r=(.004, .010), mau=nau if k == 3 else xam, ban=.35, bui=.7, tua=.007, nghieng=.10, det=.003)))
    for k, c in enumerate(TUA_DO): cells_.append((c, ve_tam_vai(c[2], c[3], .16, .80, 330 + k, lai=1.4 + k, dai=.46, khe=.4, so_khe=1, ben=.004, lo=2, lo_r=(.004, .010), ban=.35, bui=.55, tua=.007, nghieng=.10, det=.003)))
    r = np.random.default_rng(5); U = r.uniform
    for c, m, w0 in ((TUA_SOI[0], 15, (1.6, 3.4)), (TUA_DAY_SOI[0], 60, (1.8, 3.6))):
        o = _O(c[2], c[3], hx("#4A3F35")); t = np.linspace(0, 1, o.h)[None]; L = U(.35, 1, (m, 1)); q = t / L; x = (U(.10, .90, (m, 1)) + U(-.10, .10, (m, 1)) * t + .035 * np.sin(t * U(5, 13, (m, 1)) + U(0, 6, (m, 1))) * (.3 + t)) * o.w; w = np.where(q < 1, U(*w0, (m, 1)) * (1 - .4 * q), 0); cl = _ts(np.broadcast_to(hx("#8A7A66"), (m, o.h, 3)), hx("#5E2A29"), (U(0, 1, (m, 1)) < .3) * .8 * np.ones_like(t)) * (U(.5, 1.05, (m, 1)) * (1 + .22 * np.sin(t * 700 + U(0, 6, (m, 1)))))[..., None]; o.soi(x, w, cl.clip(0, 1), U(0, 1, m)); cells_.append((c, o.xong(.6, nham=(.85, .95))))

    def dai_(y0, y1, mau, kieu):          # dai lap ngang 1024 px
        h, w = y1 - y0, 1024; y, x = np.mgrid[0:h, 0:w].astype(float); n = lambda a, b, s, p=1.2: nhieu2(h, w, a, b, 900 + s, p); C0, C1 = hx(mau[0]), hx(mau[1])
        if kieu == "day": f = x / 1024 * 26 + y / h * 1.0; a = np.abs(np.sin(np.pi * f)); sy_ = np.sin(np.pi * (f * 6 + y / h * 5)); H = a ** .7 * 5 + sy_ * .7 + .35 * n(2, 2, 1); t = np.clip(a ** .8 * .85 + .18 * sy_ + .12 * n(6, 6, 2), 0, 1.1); ro = np.full_like(t, .92)
        elif kieu == "chi": f = x / 1024 * 90 + y / h; a = np.abs(np.sin(np.pi * f)); H = a * 1.8 + .3 * n(2, 2, 3); t = a * .8 + .15 * n(5, 3, 4); ro = np.full_like(t, .9)
        else: e = np.minimum(y, h - 1 - y) / h; nut = np.exp(-(n(16, 9, 5, 1.5) / .10) ** 2); vet = np.exp(-(n(70, 4, 6, 1.4) / .10) ** 2); H = ss(0, .10, e) * 3.2 + n(3, 3, 7) * .35 - nut * .9 - vet * .6 + n(60, 14, 8) * .8; t = np.clip(.30 + .30 * ss(.0, .14, e) + .20 * n(50, 16, 9) + .10 * n(4, 3, 10) - .35 * nut + .30 * np.exp(-((e - .08) / .03) ** 2), 0, 1.1); ro = np.clip(.66 + .07 * n(20, 20, 11) + .15 * nut, .4, .95)
        C = _ts(np.tile(C1, (h, w, 1)), C0, t); gx, gy = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / 2, np.gradient(H, axis=0); N = nm(np.stack([-gx, gy, np.full_like(gx, 1.3)], -1)) * .5 + .5; ao = np.clip(.45 + .6 * t, .3, 1); return np.concatenate([C, np.ones((h, w, 1))], -1), N, np.stack([ao, ro, 0 * ro], -1)
    for k, m in (("day", ("#7D6F5A", "#2A221A")), ("da", ("#6B4230", "#1E120D")), ("chi", ("#7E7468", "#26211C"))): a, b = BANG[k]; cells_.append(((0, a, 1024, b - a), dai_(a, b, m, k)))
    _xep("vai_tua", 1024, cells_)


def co_rach(ten, goc, dai=.45, rong=.10, n=None, kieu="xam", huong=(0, 0, -1), gio=(.18, .10, 0), song=.10, xoan=.6, ngoai=None, seg=8, seed=1, xuong=None, xu=.45):
    """Cac manh co rach / tua vai mong treo doc mot doan (can giao, day cung, mep giap). Dung tranh chung MB_vai_tua. ~ 4*seg tam giac moi manh.
    goc: (k, 3) duong treo (mep tren cua manh nam doc duong nay) hoac mot diem (3,). dai, rong: met; n: so manh (None = phu kin duong). kieu: 'xam' | 'do' | 'soi' (vai soi chi) | 'tua' (chum soi day). huong: chieu ru; gio: lech dan ve ngon; song: luon song; xoan: van.
    vd: co_rach('lung_co_p2', [a, b], dai=.8, rong=.12, n=3, xuong='flag_p2')"""
    r = np.random.default_rng(seed); U = r.uniform; g = _Gom(); goc_ = C = np.atleast_2d(np.asarray(goc, float)); C = np.vstack([C, C + np.array([rong * .2, 0, 0])]) if len(C) == 1 else C; L = dai_duong(C); C = deu(C, 32); n = n or max(int(L / rong * 1.2), 1); o_ = {"xam": TUA_XAM, "do": TUA_DO, "soi": TUA_SOI, "tua": TUA_DAY_SOI}[kieu]; t = np.linspace(0, 1, seg + 1); T0 = nm(C[-1] - C[0]); h0 = nm(np.asarray(huong, float)); gi = np.asarray(gio, float)
    for k in range(n):
        u = np.clip((k + .5 + U(-.3, .3) * (n > 1)) / n, .02, .98); P = _tai(C, np.array([u]))[0]; w = rong * U(1 - xu * .5, 1 + xu * .4); l = dai * U(1 - xu, 1 + xu * .25); e = nm(T0 - h0 * (T0 @ h0)) if abs(T0 @ h0) < .97 else nm(np.cross(h0, (0, 1, .1))); f = np.cross(h0, e)
        if ngoai is not None and f @ np.asarray(ngoai, float) < 0: f = -f
        ph, ph2, c1, c2 = U(0, 6.28), U(0, 6.28), U(.5, 1.4), U(-1, 1); a = ss(0, .5, t); D = h0 + gi * (t ** 1.2 * U(.6, 1.6))[:, None] + f * (np.cos(t * 6.28 * c1 + ph) * song * 5 * a)[:, None] + e * (np.cos(t * 5 * c1 + ph2) * song * 2.6 * a)[:, None]; D = nm(D); X = P + np.r_[np.zeros((1, 3)), np.cumsum((D[1:] + D[:-1]) / 2, 0)] * l / seg; g_ = (c2 * xoan * 2.2 * ss(.05, 1, t) + .25 * np.sin(t * 5 + ph))[:, None]; e0 = T0 if len(goc_) > 1 else e; mx_ = ss(.0, .30, t)[:, None]; E = nm(e0 * (1 - mx_) + e * mx_); E = nm(E - D * (E * D).sum(1)[:, None] * mx_); Fz = np.cross(D, E); Wd = E * np.cos(g_) + Fz * np.sin(g_); Nn = np.cross(D, Wd) * (1 if np.cross(D[0], Wd[0]) @ f > 0 else -1)
        gap = .16 * w * np.sin(t * 7 + ph2) * a + .06 * w; b = w * .5 * (1 - .12 * t) * (.62 + .38 * ss(0, .22, t)); V = np.stack([X - Wd * b[:, None], X + Nn * gap[:, None], X + Wd * b[:, None]], 1); x0, y0, cw, ch = o_[r.integers(len(o_))]; us = [(x0 + 2) / 1024, (x0 + cw / 2) / 1024, (x0 + cw - 2) / 1024][::1 if r.random() < .5 else -1]; v = (y0 + ch - 3 - (ch - 6) * t) / 1024; F, uv = [], []
        for j in range(seg):
            for i in (0, 1): F.append((j * 3 + i, j * 3 + i + 1, j * 3 + i + 4, j * 3 + i + 3)); uv += [(us[i], v[j]), (us[i + 1], v[j]), (us[i + 1], v[j + 1]), (us[i], v[j + 1])]
        F = np.array(F); s = np.cross(V[0, 1] - V[0, 0], V[1, 0] - V[0, 0]) @ Nn[0]
        if s < 0: F = F[:, ::-1]; uv = np.array(uv).reshape(-1, 4, 2)[:, ::-1]
        g.them(V, F, uv, np.repeat(Nn[:, None], 3, 1) + np.stack([-Wd, 0 * Wd, Wd], 1) * .18)
    return _gan(g.xong(ten, mat_tua()), xuong)


def soi_tua(ten, goc, dai=.12, rong=.06, n=None, xuong=None, seed=1, **k):
    """Soi chi tua, treo doc mot mep vai / day: nhu co_rach voi kieu='soi'.  vd: soi_tua('t', [a, b], .15, xuong='loin_01')"""
    return co_rach(ten, goc, dai, rong, n, "soi", seed=seed, xuong=xuong, seg=k.pop("seg", 4), **k)


def _ong_bang(g, C, r, bang, n=6, tile=None, up=(0, 0, 1)):
    """ong day thung: UV chay doc theo dai lap ngang"""
    y0, y1 = BANG[bang]; C = np.asarray(C, float); m = len(C); r = np.broadcast_to(np.asarray(r, float), (m,)); T, N, B = frames(C, up); a = np.linspace(0, 2 * np.pi, n + 1); d = N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]; V = C[:, None] + d * r[:, None, None]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] / (tile or 2 * np.pi * r.mean() * 1024 / (y1 - y0)); vv = (y0 + 1.5 + (y1 - y0 - 3) * np.linspace(0, 1, n + 1)) / 1024; F, uv = [], []
    for i in range(m - 1):
        for j in range(n): F.append((i * (n + 1) + j, i * (n + 1) + j + 1, (i + 1) * (n + 1) + j + 1, (i + 1) * (n + 1) + j)); uv += [(L[i], vv[j]), (L[i], vv[j + 1]), (L[i + 1], vv[j + 1]), (L[i + 1], vv[j])]
    F = np.array(F); s = np.cross(V[0, 1] - V[0, 0], V[1, 0] - V[0, 0]) @ d[0, 0]
    if s < 0: F = F[:, ::-1]; uv = np.array(uv).reshape(-1, 4, 2)[:, ::-1]
    g.them(V, F, uv, d)


def day_treo(ten, A, B, r=.008, vong=.08, n=20, canh=6, bang="day", xoan_=.0, xuong=None, C=None):
    """Day thung treo tu A toi B, vong xuong `vong` met (hoac theo duong C (k, 3)). bang: 'day' thung | 'chi' soi manh | 'da'.  vd: day_treo('d', a, b, .006, .05, xuong='spine_03')"""
    t = np.linspace(0, 1, n)[:, None]; C = np.asarray(A, float) * (1 - t) + np.asarray(B, float) * t - np.array([0, 0, 1.]) * vong * 4 * t * (1 - t) if C is None else deu(C, n); g = _Gom(); _ong_bang(g, C, r, bang, canh); return _gan(g.xong(ten, mat_tua()), xuong)


def quan_day(ten, C, r, kieu="da", rong=.024, tu=0., den=1., cao=.0035, phu=.12, seg=9, duoi=.10, seed=1, xuong=None):
    """Quan day quanh can (chuoi dao, can giao, than cung). kieu 'da': dai da de mep len nhau; 'day': day thung tron; 'chi': soi manh. Dung MB_vai_tua.
    C: (k, 3) truc can; r: ban kinh can (so hoac (k,)); rong: be rong dai (day: duong kinh soi); cao: do day; tu, den: khoang 0..1 doc can; phu: phan de len vong truoc (da) hoac khe ho am (day: 0 = sat nhau); seg: doan moi vong; duoi: chieu dai dau day tho ra (0 = khong).
    Tam giac: da ~ 4*seg moi vong, day ~ 6*seg moi vong.   vd: quan_day('dao_can_l', [a, b], .032, 'da', .026, tu=.1, den=.9, xuong='weapon_l')"""
    q = np.random.default_rng(seed); C = np.asarray(C, float); rr = np.broadcast_to(np.asarray(r, float), (len(C),)); D = deu(C, 200); T, N, B = frames(D); L = dai_duong(D); buoc = rong * (1 - phu); s0, s1 = tu * L, den * L; vong = max((s1 - s0 - rong) / buoc, .5); m = int(vong * seg) + 1; k = np.linspace(0, 1, m); s = s0 + rong * .5 + (s1 - s0 - rong) * k; a = 2 * np.pi * vong * k; lay = lambda M, x: np.stack([np.interp(x / L, np.linspace(0, 1, 200), M[:, i]) for i in range(3)], 1); R_ = lambda x: np.interp(x / L, np.linspace(0, 1, len(rr)), rr); g = _Gom()
    lac = rong * .10 * np.interp(k * vong, np.arange(int(vong) + 2), q.uniform(-1, 1, int(vong) + 2)); s = s + lac * np.sin(np.pi * k); d = lay(N, s) * np.cos(a)[:, None] + lay(B, s) * np.sin(a)[:, None]; tr = lay(T, s)
    if kieu == "da":
        y0, y1 = BANG["da"]; w = rong * .5; V = []; Nn = []; hs = ((-1, .15), (-.80, .85), (.55, 1.55), (1, 1.15)) if cao > 0 else ((-1, 0), (1, 0))
        for e, c in hs: x = s + e * w; V.append(lay(D, x) + d * (R_(x) + cao * c)[:, None]); Nn.append(d + tr * (.9 * (e > .9) - .7 * (e < -.9)))
        V, Nn = np.stack(V, 1), np.stack(Nn, 1); c = V.shape[1]; Lg = k * vong * 2 * np.pi * rr.mean() / (rong * 1024 / (y1 - y0)); vv = (y0 + 2 + (y1 - y0 - 4) * (np.array([e for e, _ in hs]) * .5 + .5)) / 1024; F, uv = [], []
        for i in range(m - 1):
            for j in range(c - 1): F.append((i * c + j, i * c + j + 1, (i + 1) * c + j + 1, (i + 1) * c + j)); uv += [(Lg[i], vv[j]), (Lg[i], vv[j + 1]), (Lg[i + 1], vv[j + 1]), (Lg[i + 1], vv[j])]
        F = np.array(F)
        if np.cross(V[0, 2] - V[0, 1], V[1, 1] - V[0, 1]) @ d[0] < 0: F = F[:, ::-1]; uv = np.array(uv).reshape(-1, 4, 2)[:, ::-1]
        g.them(V, F, uv, Nn)
    else:
        y0, y1 = BANG[kieu]; b = np.radians(np.linspace(-105, 105, 4)); O = lay(D, s) + d * (R_(s) + rong * .36)[:, None]; e = d[:, None] * np.cos(b)[None, :, None] + tr[:, None] * np.sin(b)[None, :, None]; V = O[:, None] + e * rong * .52; Lg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(O, axis=0), axis=1))] / (np.pi * rong * 1024 / (y1 - y0)); vv = (y0 + 2 + (y1 - y0 - 4) * np.linspace(.1, .9, 4)) / 1024; F, uv = [], []
        for i in range(m - 1):
            for j in range(3): F.append((i * 4 + j, i * 4 + j + 1, (i + 1) * 4 + j + 1, (i + 1) * 4 + j)); uv += [(Lg[i], vv[j]), (Lg[i], vv[j + 1]), (Lg[i + 1], vv[j + 1]), (Lg[i + 1], vv[j])]
        F = np.array(F)
        if np.cross(V[0, 2] - V[0, 1], V[1, 1] - V[0, 1]) @ d[0] < 0: F = F[:, ::-1]; uv = np.array(uv).reshape(-1, 4, 2)[:, ::-1]
        g.them(V, F, uv, e)
    o = g.xong(ten, mat_tua())
    if duoi: e = nm(np.cross(tr[-1], d[-1])); P = lay(D, s[-1:])[0] + d[-1] * (R_(s[-1:])[0] + cao); X = np.stack([P, P + e * duoi * .2 + d[-1] * duoi * .12, P + e * duoi * .25 + d[-1] * duoi * .2 - np.array([0, 0, duoi * .4]), P + d[-1] * duoi * .15 - np.array([0, 0, duoi * .95])]); g = _Gom(); _ong_bang(g, deu(X, 7), np.linspace(rong * (.30 if kieu == "da" else .5), rong * .16, 7), "da" if kieu == "da" else kieu, 4); o = join([o, g.xong(ten + "_d", mat_tua())], ten)
    return _gan(o, xuong)


# ================================================================== vat lieu Nut cho ban chi tiet cao (nuong)
def _soi_det(n, soi):
    """do cao soi det 0..1 theo UV cua luoi; soi = so soi (ngang, doc) tren mot don vi UV"""
    q = n.add("ShaderNodeSeparateXYZ"); n.t.links.new(n.add("ShaderNodeTexCoord").outputs["UV"], q.inputs[0]); a, b = (n.math("MULTIPLY", q.outputs[i], math.pi * soi[i]) for i in (0, 1)); s = n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", a, .5)), n.math("SINE", n.math("MULTIPLY", b, .5))); sa, sb = n.math("ABSOLUTE", n.math("SINE", a)), n.math("ABSOLUTE", n.math("SINE", b)); t = n.math("GREATER_THAN", s, 0); return n.math("ADD", n.math("MULTIPLY", sa, t), n.math("MULTIPLY", sb, n.math("SUBTRACT", 1, t)))


def vat_vai(ten="VaiNhung", nen="vai_do", toi="vai_do_toi", sang="#96544C", soi=(300, 300), ban=.6, k=1.):
    """Vat lieu Nut nhung do nang, cu, cho ban CAO de bake(): ranh toi, song bac bui, vet mau kho, soi det tho theo UV. soi: so soi (u, v) tren 1 don vi UV (UV 0..1 cua grid(): dat = be rong met / .0045).
    vd: hi = grid('hi', X, vat_vai(soi=(400, 420))); bake(low, [hi], 'co_khan')"""
    n = Nut(ten); d = _soi_det(n, soi); l = n.noise(2.6 * k, 5); cv = n.cavity(); c = n.mix(srgb(toi), srgb(nen), n.ramp(n.math("ADD", n.math("MULTIPLY", cv, 1.), n.math("MULTIPLY", l, .35)), (.52, 0), (.72, 1))); c = n.mix(c, srgb(sang), n.math("MULTIPLY", n.ramp(n.math("ADD", cv, n.math("MULTIPLY", n.noise(9 * k, 5), .12)), (.56, 0), (.68, 1)), .55)); c = n.mix(c, srgb("#6A4A44"), n.math("MULTIPLY", n.ramp(n.noise(5 * k, 6, stretch=(1, 1, .4)), (.50, 0), (.70, 1)), .35)); v = n.ramp(n.noise(6.5 * k, 7, .62), (.60, 0), (.67, 1)); c = n.mix(c, srgb("#1B0D0C"), n.math("MULTIPLY", v, ban)); c = n.mix(c, (0, 0, 0), n.math("MULTIPLY", n.math("SUBTRACT", 1, d), .35))
    return n.xong(c, n.ramp(v, (0, .88), (1, .68)), 0., n.math("ADD", d, n.math("MULTIPLY", n.noise(30 * k, 5), 1.2)), .55, .0014)


def vat_tho(ten="VaiTho", nen="#5F5650", toi="#2A2624", sang="#8B8076", soi=(200, 200), ban=.5, k=1.):
    """Vat lieu Nut vai bo tho xam nau (co rach, lot ao, vai quan tay) cho ban cao. Tham so nhu vat_vai()."""
    return vat_vai(ten, nen, toi, sang, soi, ban, k)


def vat_da(ten="DaThuoc", nen="da_nau", toi="#160D0A", sang="#7A5038", k=1.):
    """Vat lieu Nut da thuoc cu nut ne, bong mo o song (day dai, vo, gang) cho ban cao. den: vat_da('GangTay', nen='da_den', toi='#0B0A0B', sang='#4A4746')."""
    n = Nut(ten); v = n.voro(70 * k, "DISTANCE_TO_EDGE"); nut = n.ramp(v, (0, 0), (.09, 1)); l = n.noise(7 * k, 6); cv = n.cavity(); c = n.mix(srgb(toi), srgb(nen), n.ramp(n.math("ADD", cv, n.math("MULTIPLY", l, .3)), (.52, 0), (.70, 1))); c = n.mix(c, srgb(sang), n.math("MULTIPLY", n.ramp(n.math("ADD", cv, n.math("MULTIPLY", n.noise(22 * k, 5), .10)), (.57, 0), (.66, 1)), .7)); c = n.mix(c, srgb(toi), n.math("MULTIPLY", n.math("SUBTRACT", 1, nut), .5)); return n.xong(c, n.ramp(n.math("ADD", cv, n.math("MULTIPLY", l, .3)), (.55, .78), (.75, .48)), 0., n.math("ADD", n.math("MULTIPLY", nut, .7), n.math("MULTIPLY", n.noise(60 * k, 5), .8)), .45, .0012)


if __name__ == "__main__": reset(); ve_long(); ve_bom(); ve_tua()
