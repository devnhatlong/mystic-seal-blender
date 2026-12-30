from bo_dung import *
from bo_dung import _img
"""Sau chan boss: giap sat cu den nau, ri dong xanh reu, nhieu manh, dui thit ghep, ban chan vuot chim. Mot bo mau duoc nuong, roi lap vao tung chan.
Chan canh nhau khac vet: ong dong va chop goi duoi co hai ban mau (xem KIEU), cac tam con lai soi guong xen ke."""
reset()
NHANH = "--nhanh" in sys.argv                          # xem nhanh hinh khoi, khong nuong (them --nuong de nuong tho)
BUOC = .0046 if NHANH else .0030                    # o luoi ban chi tiet cao (m)
R_ = np.radians
CHUP = next((a[7:].split(",") for a in sys.argv if a.startswith("--chup=")), [])
CANH = {"front": dict(view="front"), "side": dict(view="side"), "rear": dict(view="rear"), "tq": dict(view="tq"), "tq2": dict(view="tq2"), "tqr": dict(view="tqr"),
        "fr": dict(center=(-1.15, -1.1, .95), width=2.1, dir=(-.35, -1, .12)), "fl": dict(center=(.95, -1.0, 1.1), width=2.3, dir=(.45, -1, .10)), "ml": dict(center=(1.3, .3, .95), width=2.0, dir=(1, .1, .1)), "rl": dict(center=(1.0, 1.2, .8), width=1.8, dir=(.5, 1, .25)), "chan": dict(center=(-1.5, -1.38, .25), width=.95, dir=(-.4, -1, .35)),
        "ong": dict(center=(-1.42, -1.25, .72), width=1.1, dir=(-.6, -1, .15)), "vong": dict(center=(.78, -.85, 1.72), width=.95, dir=(.2, -1, .1)), "lung": dict(center=(1.2, -1.1, .75), width=1.3, dir=(-.9, .5, .15)), "goif": dict(center=(1.02, -1.05, 1.2), width=.8, dir=(-.2, -1, .15)), "duoi": dict(center=(0, 0, .8), width=4.3, dir=(-.35, -1, -.45)), "nguoc": dict(center=(1.15, -1.1, .8), width=1.5, dir=(-1, .6, .25)), "tren": dict(center=(.75, -.8, 1.9), width=1.0, dir=(1, -.5, .25)), "goi": dict(center=(-1.15, -1.1, 1.55), width=1.1, dir=(-.5, -1, .4))}


def chup():
    if CHUP: ghost(skip=("leg",) if CHUP[0] in ("front", "side", "rear", "tq") else ("leg", "arm", "cloth", "tail", "shield", "weapon", "head", "shell"))
    for c in CHUP: kw = dict(CANH[c]); v = kw.pop("view", "front"); shoot("chan_" + c, v, 800, **kw)


if "--xem" in sys.argv: load_part("chan"); chup(); sys.exit()                  # chi chup lai ban da luu, khong dung lai


# ------------------------------------------------------------------ cong cu nho
def cg(x, *p):
    """Noi suy cong qua cac diem (x, y), giu nguyen ngoai bien."""
    X, Y = np.array(p, float).T; m = np.gradient(Y, X); x = np.clip(x, X[0], X[-1]); i = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2); h = X[i + 1] - X[i]; t = (x - X[i]) / h
    return (2 * t ** 3 - 3 * t * t + 1) * Y[i] + (t ** 3 - 2 * t * t + t) * h * m[i] + (3 * t * t - 2 * t ** 3) * Y[i + 1] + (t ** 3 - t * t) * h * m[i + 1]


def gs(x, w): return np.exp(-(np.asarray(x) / w) ** 2)
def mui(x, k=1.2): return np.clip(1 - np.abs(x), 0, 1) ** k            # 1 o tam, nhon


def mo(h, s, wrap):
    """Lam mo Gauss mang 2 chieu (hang, cot), wrap: cot khep vong."""
    r = int(s * 3) + 1; k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); k /= k.sum()
    for ax, md in ((0, "edge"), (1, "wrap" if wrap else "edge")):
        q = np.pad(h, [(r, r) if x == ax else (0, 0) for x in (0, 1)], mode=md); n = q.shape[ax]; f = np.fft.rfft(q, axis=ax) * np.fft.rfft(np.r_[k, np.zeros(n - len(k))])[(slice(None), None) if ax == 0 else (None, slice(None))]
        q = np.roll(np.fft.irfft(f, n, axis=ax), -r, ax); h = q[r:-r] if ax == 0 else q[:, r:-r]
    return h


def luoi(name, V, F, mat=None, uv=None, att=None):
    """Tao luoi nhanh tu mang: F la danh sach mang (k, 3) / (k, 4); uv theo goc."""
    F = [np.asarray(f, np.int32) for f in F if len(f)]; me = bpy.data.meshes.new(name); me.vertices.add(len(V)); me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel()); L = np.concatenate([f.ravel() for f in F]); n = np.concatenate([np.full(len(f), f.shape[1]) for f in F])
    me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L.astype(np.int32)); me.polygons.add(len(n)); me.polygons.foreach_set("loop_start", np.r_[0, np.cumsum(n)[:-1]].astype(np.int32)); me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", np.ones(len(n), bool))
    if uv is not None: me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    for k, v in (att or {}).items(): paint(o, k, v)
    return o


def qgrid(m, n, wrap=False, o=0):
    """Mat bon goc cua luoi m hang n cot."""
    i, j = np.meshgrid(np.arange(m - 1), np.arange(n if wrap else n - 1), indexing="ij"); q = (j + 1) % n; return (np.stack([i * n + j, i * n + q, (i + 1) * n + q, (i + 1) * n + j], -1) + o).reshape(-1, 4)


def gphap(X, wrap):
    """Phap tuyen cua mang diem luoi (huong ra ngoai voi quy uoc goc a cua tam giap)."""
    dj = np.roll(X, -1, 1) - np.roll(X, 1, 1) if wrap else np.gradient(X, axis=1); n = np.cross(dj, np.gradient(X, axis=0)); return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)


class Khoi:
    """Gom nhieu manh diem / mat / thuoc tinh lam mot."""
    def __init__(s): s.V, s.F, s.A, s.n = [], [], [], 0
    def them(s, V, F, **att): V = np.asarray(V, float).reshape(-1, 3); s.V.append(V); s.F += [np.asarray(f) + s.n for f in F]; s.n += len(V); s.A.append({k: np.broadcast_to(np.asarray(v, float).ravel(), len(V)) for k, v in att.items()})
    def ong(s, C, r, k=10, kin=False, **att):
        """Vien tron doc duong C."""
        C = np.asarray(C, float); T = np.roll(C, -1, 0) - np.roll(C, 1, 0) if kin else np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12; N = np.cross(T, C * (1, 1, 0) + (0, 0, 1e-4)); N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12; B = np.cross(T, N); a = np.arange(k) / k * 2 * np.pi; r = np.broadcast_to(np.asarray(r, float), len(C))
        X = C[:, None] + (N[:, None] * np.cos(a)[:, None] + B[:, None] * np.sin(a)[:, None]) * r[:, None, None]; f = qgrid(len(C) + kin, k, True) % (len(C) * k); s.them(X, [f], **{q: np.repeat(np.broadcast_to(v, len(C)), k) for q, v in att.items()})
    def xong(s, name, mat): K = sorted({k for a in s.A for k in a}); return luoi(name, np.concatenate(s.V), s.F, mat, att={k: np.concatenate([a.get(k, np.zeros(len(v))) for a, v in zip(s.A, s.V)]) for k in K})


# ------------------------------------------------------------------ vat lieu ban chi tiet cao
def vl_giap():
    """Sat cu nang, gan den den nau reu. Thuoc tinh: vang vien dong, mon canh trai, ban ranh ban, gi cho gi, bun bun kho ve phia gau, xanh nhieu ri dong (0: sat den nau, 1: reu xanh)."""
    n = Nut("Giap"); v, m, b, g, bu, xa = (n.attr(k) for k in ("vang", "mon", "ban", "gi", "bun", "xanh")); M = n.math; tru = lambda x: M("SUBTRACT", 1., x); nhan = lambda x, y: M("MULTIPLY", x, y); cong = lambda x, y: M("ADD", x, y); lech = lambda x, k: nhan(M("SUBTRACT", x, .5), k); hon = lambda x, y: M("MAXIMUM", x, y)
    big, mid, dom, fine, soc = n.noise(2.6, 4), n.noise(9, 7, .68, .5), n.noise(16, 7, .72, .9), n.noise(85, 4, .72), n.noise(13, 7, .68, .5, stretch=(1, 1, .11))
    iron = n.mix(n.ramp(big, (.36, (.080, .067, .049)), (.50, (.060, .064, .051)), (.64, (.050, .064, .058))), n.ramp(mid, (.30, .26), (.43, .64), (.54, 1.05), (.70, 1.85)), 1., "MULTIPLY"); iron = n.mix(iron, n.ramp(soc, (.34, .55), (.47, .88), (.56, 1.08), (.70, 1.65)), .70, "MULTIPLY")                    # vet chay doc theo chan
    den = n.ramp(dom, (.49, 0.), (.57, 1.)); iron = n.mix(iron, (.013, .013, .012), nhan(den, .66)); sang = n.ramp(dom, (.355, 1.), (.40, 0.)); iron = n.mix(iron, (.125, .122, .100), nhan(sang, .55))          # mang oxit den, mang kim loai lo
    con = n.ramp(cong(cong(v, lech(dom, 1.7)), cong(lech(soc, .8), lech(fine, .25))), (.60, 0.), (.84, 1.)); v = nhan(v, con)                                               # vien dong bong troc, lo sat
    gold = n.mix(n.ramp(mid, (.30, (.040, .024, .012)), (.50, (.098, .060, .026)), (.72, (.178, .115, .052))), (.030, .044, .033), n.ramp(cong(soc, nhan(b, .5)), (.50, 0.), (.64, .85))); gold = n.mix(gold, n.ramp(xa, (.0, 1.75), (.15, 1.)), 1., "MULTIPLY")                      # vong tay (xanh = 0) con vang hon dai vien giap
    c = n.mix(iron, gold, v); vd = n.ramp(cong(cong(cong(nhan(soc, .55), nhan(dom, .30)), nhan(b, .34)), cong(lech(fine, .16), nhan(xa, .115))), (.52, 0.), (.63, 1.)); vd = nhan(vd, tru(nhan(v, .4)))
    c = n.mix(c, n.mix(n.ramp(fine, (.3, (.026, .042, .037)), (.55, (.046, .072, .062)), (.75, (.082, .116, .099))), n.ramp(fine, (.3, (.034, .036, .020)), (.55, (.064, .067, .038)), (.75, (.112, .114, .070))), n.ramp(n.noise(6.5, 4, .6, .8), (.44, 0.), (.56, 1.))), nhan(vd, cong(.50, nhan(xa, .30))))            # ri dong: xanh ngoc xen reu vang
    rs = nhan(g, n.ramp(cong(n.noise(20, 8, .72), lech(fine, .2)), (.40, 0.), (.54, 1.))); c = n.mix(c, n.ramp(fine, (.3, (.034, .011, .007)), (.55, (.080, .029, .013)), (.75, (.150, .064, .028))), nhan(rs, .85))
    bn = n.ramp(cong(b, lech(fine, .5)), (.24, 0.), (.70, 1.)); c = n.mix(c, (.011, .009, .007), nhan(bn, .86))
    s1 = n.ramp(n.noise(26, 3, .5, 0, stretch=(8, 8, .12)), (.63, 0.), (.70, 1.)); w = n.add("ShaderNodeTexNoise"); w.inputs["Scale"].default_value = 24; w.inputs["Detail"].default_value = 2; n.t.links.new(n.map((8, 8, .16), (.5, .9, .3)), w.inputs["Vector"]); s2 = n.ramp(w.outputs[0], (.655, 0.), (.70, 1.)); xuoc = hon(s1, s2)
    mg = cong(cong(m, lech(dom, 1.1)), cong(lech(fine, .30), lech(soc, .7))); mm = cong(nhan(n.ramp(mg, (.22, 0.), (.62, 1.)), .48), nhan(n.ramp(mg, (.62, 0.), (.98, 1.)), .52)); mm = hon(mm, nhan(nhan(xuoc, .22), tru(bn))); c = n.mix(c, n.mix((.225, .226, .205), (.20, .138, .068), v), nhan(mm, .80))
    bk = n.ramp(cong(cong(bu, lech(dom, 1.9)), cong(lech(soc, 1.6), lech(fine, .5))), (.42, 0.), (.86, 1.)); c = n.mix(c, n.ramp(cong(nhan(mid, .5), nhan(fine, .5)), (.34, (.022, .017, .012)), (.52, (.048, .037, .026)), (.70, (.086, .068, .048))), nhan(bk, .84)); mm = nhan(mm, tru(nhan(bk, .8)))      # bun kho
    ph = nhan(hon(hon(nhan(vd, .85), nhan(den, .35)), hon(hon(rs, bn), bk)), tru(mm))
    ro = n.mix(cong(cong(.36, nhan(mid, .36)), cong(nhan(ph, .26), lech(fine, .16))), cong(.31, nhan(fine, .10)), nhan(mm, .90))
    h = cong(cong(nhan(fine, .55), nhan(vd, .55)), cong(cong(nhan(den, .35), nhan(bk, .8)), nhan(xuoc, -.55))); return n.xong(c, ro, M("SUBTRACT", .88, nhan(ph, .80)), h, .50, .0022)


GIAP = vl_giap()


# ------------------------------------------------------------------ tam giap: ham R(|a|, a, z) + vien duoi/tren theo goc. Toa do doan: x = -sin a, y = cos a (mat truoc), z doc xuong
class Tam:
    def __init__(s, name, R, zb, zt, cols, rows, a1=None, trong=(2, 2), day=.011, vang="bt", net=None, dinh=(), ky=1.06, seed=1, u=.155, dai=.0095, song=1., tron=.0085, mep=.6, ho=False, buoc=1., xanh=.45, bun=0.):
        s.xanh, s.bun = xanh, bun; s.buoc = BUOC * buoc; s.name, s.R, s.zb, s.zt, s.ky, s.a1, s.seed, s.u, s.day, s.tron = name, R, zb, zt, ky, a1, seed, u, day, tron; s.wrap = a1 is None
        s.net, s.vang, s.dinh, s.dai, s.ho, s.song = net, vang, dinh, dai, ho, song; s.thap(cols, rows, trong, mep)

    def diem(s, a, z, dr=0.):
        r = s.R(np.abs(a), a, z) + dr; return np.stack([-np.sin(a) * r, np.cos(a) * r * s.ky, z], -1)

    def thap(s, cols, rows, trong, mep):
        """Ban it tam giac: mat ngoai + mep day + phan mat trong nhin thay."""
        c = R_(np.array(cols, float)); a = np.r_[-c[:0:-1], c]; a = a if s.wrap else a
        if s.wrap: a = a[a < np.pi - 1e-3] if c[-1] > np.pi - 1e-3 else a
        n = len(a); v = np.array(rows, float); m = len(v); zb, zt = s.zb(np.abs(a), a), s.zt(np.abs(a), a); z = zb + (zt - zb) * v[:, None]
        # hai hang sat mep nam dung .016 m cach mep
        z[1] = np.minimum(zb + .016, z[2] - .004); z[-2] = np.maximum(zt - .016, z[-3] + .004); e = np.zeros((m, n)); e[0] = e[-1] = s.tron * mep
        if not s.wrap: e[:, 0] = e[:, -1] = s.tron * mep
        A = np.broadcast_to(a, (m, n)); X = s.diem(A, z, e); N = gphap(X, s.wrap); Y = X - N * s.day; Y[..., 2] = X[..., 2]
        V = np.concatenate([X.reshape(-1, 3), Y.reshape(-1, 3)]); k = m * n; U = np.stack([A * s.u, z], -1); w = 2 * np.pi * s.u; F, T = [], []

        def uv(q, chart, inn=False):
            j = q % n; i = (q % k) // n; p = U[i, j].copy()
            if s.wrap: jm = j.max(1, keepdims=True) == n - 1; p[..., 0] += np.where(jm & (j == 0), w, 0)
            if inn: b = q >= k; p[..., 1] += np.where(b & (i == 0), -s.day, 0) + np.where(b & (i == m - 1), s.day, 0); p[..., 0] += 0 if s.wrap else np.where(b & (j == n - 1), s.day, 0) - np.where(b & (j == 0), s.day, 0)
            return p * (.36 if chart else 1) + (chart * 3., 0)
        q = qgrid(m, n, s.wrap); F.append(q); T.append(uv(q, 0))
        g = qgrid(m, n, s.wrap)[:, ::-1] + k; row = np.repeat(np.arange(m - 1), n if s.wrap else n - 1); lo, hi = trong
        for t, msk in enumerate((row < lo, row >= m - 1 - hi)):
            if lo + hi >= m - 1:
                if t: break
                msk = row >= 0
            if msk.any(): F.append(g[msk]); T.append(uv(g[msk], 1 + t))
        j = np.arange(n if s.wrap else n - 1); r = (j + 1) % n; L = (m - 1) * n
        E = [np.stack([j + k, r + k, r, j], -1), np.stack([L + j, L + r, L + r + k, L + j + k], -1)][:1 if s.ho else 2]
        if not s.wrap: i = np.arange(m - 1) * n; E += [np.stack([i, i + n, i + n + k, i + k], -1), np.stack([i + n - 1, i + n - 1 + k, i + 2 * n - 1 + k, i + 2 * n - 1], -1)]
        for q in E: F.append(q); T.append(uv(q, 0, True))
        F = np.concatenate(F); used, inv = np.unique(F, return_inverse=True); s.V, s.F, s.UV = V[used], inv.reshape(-1, 4), np.concatenate(T); s.mep = [np.nonzero((used < k) & (used // n == i))[0] for i in (0, m - 1)]

    def cao(s, dx=0.):
        """Ban chi tiet cao: bua go, mop, xuoc, ro, gan noi, vien cuon, dinh tan."""
        na = int((2 * np.pi if s.wrap else 2 * s.a1) * s.u / s.buoc); a = np.linspace(-np.pi, np.pi, na, False) if s.wrap else np.linspace(-s.a1, s.a1, na); zb, zt = s.zb(np.abs(a), a), s.zt(np.abs(a), a); nv = int((zt - zb).max() / s.buoc); v = np.linspace(0, 1, nv)[:, None]
        z = zb + (zt - zb) * v; A = np.broadcast_to(a, z.shape); X = s.diem(A, z); N = gphap(X, s.wrap); da = a[1] - a[0]; g = lambda f: np.gradient(f, da * s.u)
        d0, d1 = (z - zb) / np.sqrt(1 + g(zb) ** 2), (zt - z) / np.sqrt(1 + g(zt) ** 2); ds = np.full(z.shape, 9.) if s.wrap else (s.a1 - np.abs(A)) * s.u; Q = X.reshape(-1, 3) + (0, 0, s.seed * 3.1); sh = z.shape; F = lambda f, o=3, sd=0, G=.5: fbm(Q, f, o, G, s.seed * 10 + sd).reshape(sh)
        r = np.random.default_rng(s.seed + 40); h = .0032 * F(4.5, 3) + .0011 * F(17, 3, 3); f1, _, _ = cells(Q, 34, s.seed); f1 = f1.reshape(sh); h -= .0017 * np.clip(1 - f1 * 1.25, 0, 1) ** 1.5 * ss(-.25, .35, F(6, 2, 5))         # vet bua
        gi = ss(.05, .45, F(5, 4, 8)) * .8; vang = np.zeros(sh); U = A * s.u
        for _ in range(int(9 * (zt - zb).mean() / .5) + 2):                       # mop
            j, y, w = r.integers(na), r.uniform(.12, .88), r.uniform(.018, .045); cz = zb[j] + (zt - zb)[j] * y; q = np.hypot((U - a[j] * s.u), (z - cz) * r.uniform(.7, 1.3)) / w; h += -.10 * w * np.clip(1 - q ** 2, 0, 1) ** 1.6 + .018 * w * gs(q - 1.15, .22)
        for _ in range(int(10 * (zt - zb).mean() / .5) + 3):                      # vet chem
            j, y, t, L = r.integers(na), r.uniform(.05, .95), r.uniform(-1.2, 1.2) + (np.pi if r.random() < .5 else 0), r.uniform(.02, .10); cz = zb[j] + (zt - zb)[j] * y; x, y = U - a[j] * s.u, z - cz; p, q = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
            k = np.clip(1 - (p / L) ** 2, 0, 1); h -= r.uniform(.0012, .0026) * k * gs(q, max(.0021, s.buoc * .9))
        xd = np.zeros(sh); ch = (zt - zb).mean() / .5
        for _ in range(int(5 * ch) + 1):                                          # mop lon, day be, mep gay
            j, y, w = r.integers(na), r.uniform(.08, .92), r.uniform(.045, .085); cz = zb[j] + (zt - zb)[j] * y; t = r.uniform(0, 3.14); x, y = U - a[j] * s.u, z - cz; q = np.hypot((x * np.cos(t) + y * np.sin(t)) * r.uniform(1.1, 1.9), -x * np.sin(t) + y * np.cos(t)) / w; h += -.075 * w * ss(1.0, .35, q) + .005 * w * gs(q - 1.10, .15)
        for _ in range(int(13 * ch) + 3):                                         # vet xuoc dai, phan lon doc theo chan, hoi cong, dut quang
            j, y, L = r.integers(na), r.uniform(.05, .95), r.uniform(.07, .20); t = np.pi / 2 + (r.normal(0, .28) if r.random() < .7 else r.uniform(-1.3, 1.3)); cz = zb[j] + (zt - zb)[j] * y; x, y = U - a[j] * s.u, z - cz; p = x * np.cos(t) + y * np.sin(t); q = -x * np.sin(t) + y * np.cos(t) + r.normal(0, .5) * p * p; d = r.uniform(.0013, .0026); w = max(.0019, s.buoc * .75)
            k = np.clip(1 - (p / L) ** 4, 0, 1) * ss(-.45, -.1, perlin(np.stack([p * 16, 0 * p + _, 0 * p], -1).reshape(-1, 3), s.seed).reshape(sh)); h += -d * k * gs(q, w) + .35 * d * k * gs(q - 2.1 * w, w); xd = np.maximum(xd, k * gs(q, w * 1.25))
        ro = ss(.28, .55, F(42, 3, 12, .6)) * ss(-.05, .35, F(5, 2, 14)); h -= .0017 * ro; gi = np.maximum(gi * .55, ro * .9)
        if s.net: dh, dg, dv = s.net(np.abs(A), A, z, s.R(np.abs(A), A, z)); h += dh; gi = np.maximum(gi, dg); vang = np.maximum(vang, dv)
        for k, d in (("b", d0), ("t", d1), ("s", ds)):                              # dai vien: noi nhe, ranh ke ben trong
            if k == "s" and s.wrap: continue
            if k in s.vang: on = ss(s.dai + .0015, s.dai - .001, d); h += .0016 * on * (vang < .5) - .0026 * gs(d - s.dai - .0045, .0024); vang = np.maximum(vang, on * ss(1.0, .35, d / s.dai) * .85)
            else: h -= .0018 * gs(d - .020, .0024)
        K = Khoi(); kb, km = h - mo(h, .0045 / s.buoc, s.wrap), h - mo(h, .014 / s.buoc, s.wrap); X = X + N * h[..., None]; dm = np.minimum(np.minimum(d0, d1), ds)
        mon = np.clip(kb / .0011, 0, 1) * .8 + np.clip(km / .0035, 0, 1) * .5 + .35 * gs(dm, .010) + .80 * s.song * gs(A * s.u, .0050) * ss(-.05, .42, F(8, 4, 30)) + .26 * s.song * gs(A * s.u, .018) + .34 * xd; ban = np.clip(-kb / .0011, 0, 1) * .75 + np.clip(-km / .003, 0, 1) * .6 + .42 * ss(.055, .0, dm - .018) * (dm > .017) * ss(-.5, .3, F(10, 3, 35))
        bun = (s.bun * .80 * ss(.32, .0, d0 + .10 * F(6, 3, 33)) ** 1.3 + .25 * gs(d0, .02)).clip(0, 1); gi = np.maximum(gi, s.bun * .85 * ss(.26, .02, d0 + .07 * F(6, 3, 34))); K.them(X, [qgrid(*sh, s.wrap)], vang=vang, mon=mon.clip(0, 1), ban=ban.clip(0, 1), gi=gi, bun=bun, xanh=s.xanh)
        it = max(1, int(.008 / s.buoc)); Y = (X - N * s.day * .8)[::it]; K.them(Y, [qgrid(*Y.shape[:2], s.wrap)[:, ::-1]], vang=0, mon=.1, ban=np.clip(.75 + .5 * F(9, 3, 20)[::it], 0, 1), gi=.5, xanh=s.xanh)
        # vien cuon
        E = lambda e, zz, k: K.ong(s.diem(a, zz + (s.tron * .5 if k == "b" else -s.tron * .5), .0005), s.tron * (1 + .10 * perlin(np.c_[a * 7, zz * 5, a * 0 + s.seed])), 10, s.wrap, vang=.9 * float(k in s.vang), mon=np.clip(.40 + .35 * perlin(np.c_[a * 9, zz * 9, a * 0 + 3]), 0, 1), ban=np.clip(.12 + .3 * perlin(np.c_[a * 6, zz * 6, a * 0 + 9]), 0, 1), gi=.45, bun=.75 * s.bun * (k == "b"), xanh=s.xanh)
        E(0, zb, "b"); E(1, zt, "t")
        if not s.wrap:
            for j in (0, -1): t = np.linspace(0, 1, 60); zz = zb[j] + (zt[j] - zb[j]) * t; K.ong(s.diem(np.full(60, a[j] * (1 - .003 / s.a1)), zz), s.tron, 10, False, vang=.9 * float("s" in s.vang), mon=.45, ban=.2, gi=.4, xanh=s.xanh)
        for (ai, zi, rr) in s.dinh:                                                # dinh tan
            c = s.diem(np.array([R_(ai)]), np.array([zi]))[0]; e = s.diem(np.array([R_(ai) + .01, R_(ai)]), np.array([zi, zi + .002])); t1 = e[0] - c; t2 = e[1] - c; t1 /= np.linalg.norm(t1); t2 /= np.linalg.norm(t2); nn = np.cross(t1, t2); p, q = np.meshgrid(np.linspace(0, np.pi / 2, 7), np.arange(20) / 20 * 2 * np.pi, indexing="ij")
            K.them(c + (t1 * (np.cos(q) * np.sin(p))[..., None] + t2 * (np.sin(q) * np.sin(p))[..., None] + nn * (np.cos(p) * .62)[..., None]) * rr, [qgrid(7, 20, True)[:, ::-1]], vang=.8, mon=np.cos(p) * .6, ban=ss(.7, 1., np.sin(p)) * .9, gi=.4, xanh=s.xanh)
        K.V = [x + (dx, 0, 0) for x in K.V]; return K.xong(s.name + "_cao", GIAP)


deg = lambda *p: tuple((R_(x), y) for x, y in p)
C20 = (0, 7, 18, 34, 54, 78, 102, 118, 138, 160, 180)                       # cot cua tam om tron (doi xung) -> 20 cot
# --- ong dong chan
cheo = lambda z: R_(9) + R_(64) * ss(.10, .60, z)                            # gan cheo chay tu canh xuong song giua


def R_ong(b, a, z):
    r = cg(z, (-.05, .164), (-.012, .151), (.045, .125), (.13, .107), (.25, .108), (.42, .128), (.56, .147), (.70, .150)) + .020 * gs(z - .45, .14) * ss(R_(95), R_(165), b)
    r = r + .024 * mui(b / .36, 1.25) * (1 - .35 * ss(.05, -.04, z)) + .0065 * gs((b - cheo(z)) * r, .011) * ss(.08, .2, z) - .006 * gs((b - cheo(z) * .55) * r, .022) * ss(.18, .4, z)
    return r + .007 * ss(R_(117.5), R_(113), b)


def net_ong(b, a, z, r):
    s = (b - cheo(z)) * r; k = ss(.08, .2, z); h = -.0022 * gs(s - .017, .003) * k - .002 * gs(b * r - .021, .003) - .0032 * gs((b - R_(118)) * r, .0028) + .0022 * gs((b - R_(111)) * r, .0045); g = .9 * gs(s - .02, .010) * k + .8 * gs(b * r - .024, .008) + .8 * gs((b - R_(121)) * r, .012)
    return h, g.clip(0, 1), .55 * gs((b - R_(111)) * r, .0040) * (z < .62)


ong = lambda name, seed, **kw: Tam(name, R_ong, lambda b, a: cg(b, *deg((0, .052), (38, .026), (80, -.030), (112, -.026), (180, .008))) + .012 * gs(a - R_(-57), .09), lambda b, a: cg(b, *deg((0, .63), (90, .65), (128, .665), (180, .60))),
          C20, (0, .03, .10, .22, .40, .60, .80, .95, 1), trong=(2, 2), net=net_ong, seed=seed, u=.140, dinh=[(q * 104, z, .0062) for q in (-1, 1) for z in (.10, .21, .32, .43)], bun=.95, **kw)
ONG, ONG2 = ong("ong", 1, xanh=.30), ong("ong_b", 12, xanh=1.)                # hai ban mau khac vet: chan canh nhau khong giong nhau


# --- chop goi nhon (tren ong dong va tren doan hai)
def chop(tip, bot, base, r0, a1, hb, seed, name, lun, xanh=.4):
    def R(b, a, z):
        r = cg(z, (bot - .02, r0 - .012), (bot + .10, r0 - .001), (base, r0 + .006), (base + .14, r0 + .010), (tip, r0 + .022))
        return r + .030 * mui(b / .42, 1.15) * (1 - .3 * ss(bot + .06, bot, z)) + .006 * gs((b - R_(58) * (1 - .75 * ss(base, tip, z))) * r, .013) * ss(bot + .05, bot + .16, z) - .007 * gs((b - R_(30)) * r, .024) * ss(tip, base, z) + .020 * ss(a1 - R_(26), a1, b) * ss(base - .06, base + .02, z)
    zt = lambda b, a: base + (tip - base) * np.clip(1 - b / R_(104), 0, 1) ** 1.55 + .055 * mui((b - a1 + R_(3)) / R_(15), 1.1)
    zb = lambda b, a: bot + hb * np.clip(b / R_(72), 0, 1) ** .82 - .03 * ss(R_(85), a1, b)

    def net(b, a, z, r):
        k = bot + hb * np.clip(b / R_(72), 0, 1) ** .82; q = (z - k - lun) * .8; h = .0022 * gs(q, .0045) - .0022 * gs(q - .008, .0024) - .002 * gs(q + .008, .0024) - .002 * gs(b * r - .023, .003); return h, (.9 * gs(q - .016, .01) + .7 * gs(b * r - .026, .008)).clip(0, 1), .85 * ss(.0048, .0034, np.abs(q))
    c = (0, 8, 20, 38, 62, 88, np.degrees(a1) - 13, np.degrees(a1))
    return Tam(name, R, zb, zt, c, (0, .06, .24, .46, .68, .88, 1), a1=a1, trong=(0, 4), net=net, seed=seed, u=r0, dinh=[(q * 92, base - .055, .0085) for q in (-1, 1)], vang="bts", day=.012, xanh=xanh)


CHOP1, CHOP1B = (chop(.985, .445, .665, .166, R_(128), .135, i, k, .052, x) for i, k, x in ((2, "chop1", .40), (13, "chop1_b", 1.)))
CHOP2 = chop(.85, .375, .640, .176, R_(124), .150, 3, "chop2", .060)


# --- giap doan hai (duoi goi tren): loe o mep duoi
def R_dui(b, a, z):
    r = cg(z, (.09, .176), (.125, .163), (.19, .143), (.30, .145), (.45, .160), (.62, .160)) + .016 * mui(b / .34, 1.2); k = 0
    for q in (42, 92): k = k + .0070 * gs((b - R_(q) * (.50 + .50 * ss(.14, .5, z))) * r, .015)
    return r + k * ss(.13, .20, z)


def net_dui(b, a, z, r):
    h = g = 0
    for q in (42, 92): s = (b - R_(q) * (.50 + .50 * ss(.14, .5, z))) * r; h = h - .0024 * gs(s - .021, .0032); g = g + .55 * gs(s - .025, .010)
    return h * ss(.13, .2, z), np.clip(g, 0, 1), 0 * b


DUI = Tam("dui", R_dui, lambda b, a: cg(b, *deg((0, .085), (60, .10), (120, .135), (180, .160))) + .014 * gs(a - R_(64), .10), lambda b, a: cg(b, *deg((0, .59), (90, .60), (135, .56), (180, .485))),
          C20, (0, .04, .13, .30, .52, .76, .94, 1), trong=(2, 2), net=net_dui, seed=4, xanh=.35, u=.152, dinh=[(q * 140, z, .0065) for q in (-1, 1) for z in (.24, .34, .44)])


# --- giap doan mot (va doan hai cua hai chan sau): luoi nho len o dau ngoai
def R_hong(b, a, z):
    r = cg(z, (.015, .184), (.05, .170), (.11, .153), (.24, .155), (.42, .168), (.58, .158)) + .014 * mui(b / .30, 1.2) + .016 * gs(b, .42) * ss(.10, .02, z)
    for q in (36, 96): r = r + .0065 * gs((b - R_(q)) * .16, .014) * ss(.09, .17, z) * ss(.555, .50, z)
    return r


def net_hong(b, a, z, r):
    h = g = 0; k = ss(.09, .17, z) * ss(.555, .5, z)
    for q in (36, 96): s = (b - R_(q)) * .16; h = h - .0024 * (gs(s - .020, .0032) + (q < 50) * gs(s + .020, .0032)) * k; g = g + .65 * gs(s - .024, .010) * k
    return h - .0024 * gs(z - .155 - .02 * np.cos(a), .003), np.clip(g, 0, 1), 0 * b


HONG = Tam("hong", R_hong, lambda b, a: cg(b, *deg((0, .012), (22, .035), (70, .075), (125, .135), (180, .165))) + .013 * gs(a - R_(80), .09), lambda b, a: cg(b, *deg((0, .545), (90, .55), (180, .53))) - .012 * gs(a - R_(-34), .1),
          C20, (0, .04, .14, .32, .54, .78, .95, 1), trong=(2, 2), net=net_hong, seed=5, xanh=.8, u=.162, dinh=[(q * 40, .115, .007) for q in (-1, 1)] + [(q * 100, .50, .007) for q in (-1, 1)])
# --- dai noi (lame) luon duoi mep cac tam lon
DAI = Tam("dai", lambda b, a, z: cg(z, (0, .160), (.03, .152), (.10, .147)) + .008 * mui(b / .3), lambda b, a: -.010 * mui(b / .5) + .006 * np.sin(3 * a), lambda b, a: .095 + 0 * b, C20, (0, .18, .7, .95, 1), trong=(2, 0), ho=True, seed=6, u=.152, vang="b", dai=.008, tron=.006, song=0.,
          dinh=[(q * d, .055, .0065) for q in (-1, 1) for d in (48, 128)])


# --- vong vang tren dui thit: hai bang hoa van xoan, ba goi noi
def net_vong(b, a, z, r):
    h = np.zeros(np.shape(z)); u = (a + np.pi) / (2 * np.pi)
    for cz, hh, n, k in ((.056, .021, 14, 1), (.118, .021, 14, -1)):
        x = (u * n) % 1 - .5; w = 2 * np.pi * .17 / n; e = np.where(np.floor(u * n) % 2 > 0, 1, -1) * k; X, Y = x * w, (z - cz) * e; q = np.hypot(X, Y); t = np.arctan2(Y, X * e); sp = np.cos(t - q / .0052) * ss(.024, .018, q) * ss(.0, .004, q); i = ss(hh + .001, hh - .001, np.abs(z - cz)); h = h - .0024 * i + (.0036 * ss(-.1, .35, sp) * ss(.0225, .019, q) + .003 * gs(q, .0042) + .0026 * gs(np.abs(X) - w / 2, .0022)) * i
    for c in (.087,): h = h + .0050 * np.sqrt(np.clip(1 - ((z - c) / .0075) ** 2, 0, 1)) * (.75 + .25 * np.cos((a * .17 + (z - c)) / .0016 / 2))      # day xoan giua
    return h, .15 + 0 * h, 1. + 0 * h


VONG = Tam("vong", lambda b, a, z: .172 + .004 * gs(z - .087, .03) + .006 * (gs(z, .018) + gs(z - .174, .018)), lambda b, a: 0 * b, lambda b, a: .174 + 0 * b, C20, (0, .1, .35, .5, .65, .9, 1), trong=(2, 2), net=net_vong, seed=8, u=.172, dai=.012, tron=.0095, ky=1.0, song=0., buoc=.62, xanh=0.)
MU = Tam("mu", lambda b, a, z: cg(z, (-.03, .150), (.02, .128), (.07, .108), (.13, .099), (.19, .101)) + .016 * mui(b / .45), lambda b, a: cg(b, *deg((0, -.040), (30, -.012), (62, .006), (100, .062))) + .010 * np.cos(b * 7), lambda b, a: cg(b, *deg((0, .185), (50, .178), (100, .150))),
         (0, 12, 30, 52, 78, 100), (0, .08, .30, .58, .92, 1), a1=R_(100), trong=(1, 0), ho=False, seed=9, u=.105, vang="b", dai=.008, tron=.0065)
TAMS = [ONG, CHOP1, CHOP2, DUI, HONG, DAI, VONG, MU, ONG2, CHOP1B]


# ------------------------------------------------------------------ gan vao chan
class Khung:
    """He truc mot doan chan: goc o khop duoi, z ve khop tren, y = mat truoc."""
    def __init__(s, k, i, front, L0):
        A, B = np.array(LEG[k][i]), np.array(LEG[k][i + 1]); s.B, s.L = B, np.linalg.norm(A - B); s.z = (A - B) / s.L; f = np.array(front, float); f -= s.z * (f @ s.z); s.y = f / np.linalg.norm(f); s.x = np.cross(s.y, s.z); s.k, s.bone = s.L / L0, "leg_%s_%02d" % (k, i + 1); s.key = k

    def __call__(s, P): return s.B + s.x * P[:, :1] + s.y * P[:, 1:2] + s.z * P[:, 2:3] * s.k


def mop(P, seed, manh=1., mep=((), ())):
    """Bien the tung chan: vo, meo, me mep."""
    r = np.random.default_rng(seed); d = P * (1, 1, 0); d /= np.linalg.norm(d, axis=1)[:, None] + 1e-9; P = P + d * (fbm(P + seed * 5.3, 5, 2) * .007 * manh)[:, None]
    for _ in range(3): c = P[r.integers(len(P))]; w = r.uniform(.05, .09); q = np.linalg.norm(P - c, axis=1) / w; P = P - d * (np.clip(1 - q * q, 0, 1) * w * r.uniform(.08, .20) * manh)[:, None]
    for d_, ds_ in zip((1, -1), mep):                                         # me mep: vai cho lom sau, nhon
        for _ in range(r.integers(1, 4) if len(ds_) else 0): c = P[r.choice(ds_)]; P = P + np.clip(1 - np.linalg.norm(P - c, axis=1) / r.uniform(.040, .060), 0, 1)[:, None] * (0, 0, d_ * r.uniform(.014, .032) * manh)
    return P


GOM = {"giap": [], "thit": []}                                               # cac manh da gan vao chan: (V, F, UV, bone hoac {bone: trong so})


def lap(nhom, V, F, UV, w, guong=False):
    if guong: F, UV = [f[:, ::-1] for f in F], [u[:, ::-1] for u in UV]
    GOM[nhom].append((V, F, UV, w))


class Bo:
    """Mot atlas: cac mau it tam giac dat canh nhau (cach dx) de nuong chung, xong thi giu UV da xep."""
    def __init__(s, name): s.name, s.M = name, {}
    def them(s, k, V, F, UV, dx): s.M[k] = dict(V=np.asarray(V, float), F=F, UV=UV, dx=np.array((dx, 0, 0) if np.isscalar(dx) else dx, float))
    def xep(s, le=.0028, thu=(("ANY", "CONCAVE", 0),)):
        """thu: cac cach xep (kieu xoay, kieu bao, goc xoay san); giu cach cho mat do diem anh cao nhat."""
        V, F3, U3, F4, U4, n = [], [], [], [], [], 0; s.thu = []
        for i, (k, m) in enumerate(s.M.items()):
            V.append(m["V"] + m["dx"])
            for f, u in zip(m["F"], m["UV"]): (F3 if f.shape[1] == 3 else F4).append(f + n); (U3 if f.shape[1] == 3 else U4).append(u + (i * 20., 0)); s.thu.append((k, f.shape[1], len(f)))
            n += len(V[-1])
        uv = np.concatenate([u.reshape(-1, 2) for u in U3 + U4]); o = s.low = luoi(s.name, np.concatenate(V), F3 + F4, uv=uv)
        for q in bpy.context.view_layer.objects: q.select_set(False)
        o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.object.mode_set(mode="OBJECT"); tot = -1.; U = lambda: o.data.uv_layers[0].data;
        for xo, bao, g in thu:
            c_, s_ = np.cos(R_(g)), np.sin(R_(g)); U().foreach_set("uv", (uv @ np.array([[c_, s_], [-s_, c_]])).astype(np.float32).ravel()); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=le, rotate=True, rotate_method=xo, shape_method=bao); bpy.ops.object.mode_set(mode="OBJECT")
            q = np.empty(len(uv) * 2, np.float32); U().foreach_get("uv", q); q = q.reshape(-1, 2); k = np.linalg.norm(q[1] - q[0]) / np.linalg.norm(uv[1] - uv[0]); print("  xep", xo, bao, g, "%.4f" % k)
            if k > tot: tot, r = k, q
        U().foreach_set("uv", r.ravel()); c3 = 0; c4 = sum(f.size for f in F3); got = {k: [] for k in s.M}
        for k, sz, m in s.thu:
            if sz == 3: got[k].append(r[c3:c3 + m * 3].reshape(-1, 3, 2)); c3 += m * 3
            else: got[k].append(r[c4:c4 + m * 4].reshape(-1, 4, 2)); c4 += m * 4
        for k in s.M: s.M[k]["UV"] = got[k]
        print("  atlas %s: %d tam giac mau, phu %.0f%%" % (s.name, tris(o), 100 * sum(abs(np.cross(f[:, i] - f[:, 0], f[:, i + 1] - f[:, 0])).sum() / 2 for u in got.values() for f in u for i in range(1, f.shape[1] - 1)))); return o


# ------------------------------------------------------------------ gai nho doc gay ong dong
def gai_cao(dx):
    t, a = np.meshgrid(np.linspace(0, 1, 40), np.arange(28) / 28 * 2 * np.pi, indexing="ij"); r = .0165 * (1 - t) ** .85 * (1 + .10 * np.cos(5 * a) * (1 - t)) + .0006; X = np.stack([np.cos(a) * r * 1.25, np.sin(a) * r + .016 * t * t, .056 * t - .004], -1); K = Khoi()
    X = X + (np.stack([np.cos(a), np.sin(a), 0 * a], -1) * (.0009 * fbm(X.reshape(-1, 3), 90, 3).reshape(t.shape) * (1 - t))[..., None]); K.them(X, [qgrid(40, 28, True)], vang=0, mon=(ss(.5, 1, t) * .9 + .25 * np.clip(np.cos(5 * a), 0, 1)).ravel(), ban=(ss(.35, 0, t) * .7).ravel(), gi=(ss(.7, .1, t) * .7).ravel(), xanh=.3); K.V[0] = K.V[0] + (dx, 0, 0); return K.xong("gai_cao", GIAP)


def gai_thap():
    V, F4, U4, F3, U3 = [], [], [], [], []
    for t in (0, .5): r = .0165 * (1 - t) ** .85 + .0006; a = np.arange(5) / 5 * 2 * np.pi; V += list(np.stack([np.cos(a) * r * 1.25, np.sin(a) * r + .016 * t * t, 0 * a + .056 * t - .004], -1))
    V.append((0, .016, .052))
    for j in range(5): q = (j + 1) % 5; F4.append((j, q, 5 + q, 5 + j)); U4.append([(j * .02, 0), (j * .02 + .02, 0), (j * .02 + .02, .03), (j * .02, .03)]); F3.append((5 + j, 5 + q, 10)); U3.append([(j * .02, .03), (j * .02 + .02, .03), (j * .02 + .01, .062)])
    return np.array(V), [np.array(F3), np.array(F4)], [np.array(U3), np.array(U4)]


BG = Bo("chan_giap_mau"); CAO = []
for i, T in enumerate(TAMS): BG.them(T.name, T.V, [T.F], [T.UV], i * 1.3); CAO.append(T.cao(i * 1.3))
BG.them("gai", *gai_thap(), len(TAMS) * 1.3); CAO.append(gai_cao(len(TAMS) * 1.3))
print("CAO giap: %d tam giac, %.0fs" % (sum(map(tris, CAO)), time.time() - T0)); BG.xep(thu=[(a, b, g) for a in ("ANY", "CARDINAL") for b in ("CONCAVE", "CONVEX", "AABB") for g in (0, 90)])
if "--mau" in sys.argv:                                                       # xem rieng bo mau
    BG.low.hide_render = True
    for i in range(0, 7): shoot("chan_mau%d" % i, "front", 620, center=(i * 1.3, 0, .42 if i < 5 else .08), width=1.25 if i < 5 else .5, dir=(-.45, 1, .28))
    sys.exit()


# ================================================================== THIT: vat lieu
def vl_thit():
    """Da chet xam tim: bam tim, gan, mun mu, do dan o chan dui, den dan ve phia goi."""
    n = Nut("Thit"); M = n.math; do, toi, gan, mun, ban = (n.attr(k) for k in ("do", "toi", "ganm", "mun", "ban")); big, mid, fine = n.noise(5, 5, .6, .5), n.noise(17, 6, .62, .8), n.noise(95, 4, .7)
    c = n.mix(n.ramp(big, (.32, (.150, .115, .165)), (.48, (.315, .265, .285)), (.66, (.43, .385, .375))), n.ramp(mid, (.30, (.125, .070, .115)), (.48, (.31, .255, .275)), (.70, (.50, .455, .43))), .55)
    c = n.mix(c, (.235, .060, .080), M("MULTIPLY", do, n.ramp(mid, (.25, .95), (.75, .35)))); c = n.mix(c, (.085, .060, .115), M("MULTIPLY", gan, .85)); c = n.mix(c, (.46, .30, .27), M("MULTIPLY", mun, .6))
    c = n.mix(c, n.ramp(mid, (.28, (.085, .058, .090)), (.70, (.215, .170, .200))), n.ramp(toi, (.05, 0.), (.38, .88))); c = n.mix(c, n.ramp(mid, (.3, (.016, .012, .016)), (.7, (.054, .043, .051))), n.ramp(toi, (.26, 0.), (.74, .96))); c = n.mix(c, (.085, .032, .040), M("MULTIPLY", ban, .80)); ho = n.cavity(); c = n.mix(c, (.075, .035, .055), n.ramp(ho, (.40, .75), (.495, 0.))); c = n.mix(c, (.60, .54, .50), M("MULTIPLY", n.ramp(ho, (.51, 0.), (.60, .45)), M("MULTIPLY", M("SUBTRACT", 1., gan, clamp=True), M("SUBTRACT", 1., M("MULTIPLY", toi, .7))))); c = n.mix(c, n.ramp(fine, (.3, .55), (.7, 1.3)), .35, "MULTIPLY")
    r = M("ADD", M("ADD", .40, M("MULTIPLY", mid, .28)), M("MULTIPLY", ban, .15)); r = M("SUBTRACT", r, M("MULTIPLY", M("MAXIMUM", do, mun), .14)); return n.xong(c, r, 0., M("ADD", fine, M("MULTIPLY", n.voro(150), .6)), .35, .0016)


def vl_da():
    """Da thuoc nhan den nau cua ban chan va khop. thuoc tinh thit: phan thit do lo ra."""
    n = Nut("Da"); M = n.math; mon, ban, thit = (n.attr(k) for k in ("mon", "ban", "thit")); mid, fine = n.noise(15, 6, .62, .6), n.noise(90, 5, .7)
    c = n.ramp(mid, (.25, (.045, .037, .034)), (.5, (.092, .074, .067)), (.75, (.068, .068, .058))); t = n.ramp(mid, (.25, (.062, .020, .018)), (.5, (.135, .050, .040)), (.75, (.205, .100, .080)))
    c = n.mix(c, t, thit); c = n.mix(c, (.24, .20, .17), M("MULTIPLY", mon, .62)); c = n.mix(c, n.mix((.018, .014, .013), (.045, .010, .012), thit), M("MULTIPLY", ban, .85)); c = n.mix(c, n.ramp(fine, (.3, .6), (.7, 1.3)), .5, "MULTIPLY")
    r = M("SUBTRACT", M("ADD", .52, M("MULTIPLY", mid, .3)), M("ADD", M("MULTIPLY", mon, .12), M("MULTIPLY", thit, .16))); return n.xong(c, r, 0., M("ADD", fine, M("MULTIPLY", n.voro(120), .8)), .45, .0018)


def vl_gan():
    """Khop: gan co nau do sam, xo doc theo chan, khe gan den. Thuoc tinh: noi dinh bo gan, ban khe, toi khuat duoi giap."""
    n = Nut("Gan"); M = n.math; noi, ban, toi = (n.attr(k) for k in ("noi", "ban", "toi")); mid, fine, xo, xo2 = n.noise(11, 6, .62, .6), n.noise(95, 4, .7), n.noise(30, 6, .68, .3, stretch=(1, 1, .09)), n.noise(85, 4, .65, .2, stretch=(1, 1, .07))
    c = n.ramp(mid, (.30, (.011, .0040, .0036)), (.50, (.024, .0078, .0060)), (.70, (.037, .0150, .0105))); c = n.mix(c, n.ramp(xo, (.34, .45), (.50, 1.), (.66, 1.60)), .75, "MULTIPLY")
    c = n.mix(c, (.066, .031, .022), M("MULTIPLY", M("MULTIPLY", noi, .60), n.ramp(xo2, (.36, .25), (.60, 1.)))); c = n.mix(c, (.007, .0035, .004), M("MULTIPLY", n.ramp(ban, (.12, 0.), (.70, 1.)), .95)); c = n.mix(c, (.009, .005, .005), M("MULTIPLY", toi, .85)); c = n.mix(c, n.ramp(fine, (.3, .7), (.7, 1.2)), .4, "MULTIPLY")
    r = M("SUBTRACT", M("ADD", M("ADD", .52, M("MULTIPLY", mid, .30)), M("MULTIPLY", ban, .15)), M("MULTIPLY", noi, .10)); return n.xong(c, r, 0., M("ADD", M("MULTIPLY", xo2, .7), M("MULTIPLY", fine, .4)), .42, .0018)


def vl_vuot():
    n = Nut("Vuot"); M = n.math; t, mon, ban = (n.attr(k) for k in ("doc", "mon", "ban")); s = n.noise(60, 5, .65)
    c = n.mix(n.ramp(s, (.3, (.024, .020, .018)), (.7, (.062, .052, .045))), (.30, .255, .20), M("MULTIPLY", mon, .85)); c = n.mix(c, (.020, .012, .011), M("MULTIPLY", ban, .9)); return n.xong(c, M("ADD", .26, M("MULTIPLY", s, .28)), 0., s, .25, .0012)


THIT, DA, GAN, VUOT = vl_thit(), vl_da(), vl_gan(), vl_vuot(); BT = Bo("chan_thit_mau"); CAOT = []; VOX = .0065 if NHANH else .0046


def dai_duong(C): return np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]


def theo(P, C, up=(0, 1, 0)):
    """Toa do cua diem P quanh duong C: (chi so gan nhat, goc, ban kinh, do dai doc duong, chan duong vuong goc)."""
    T, N, B = frames(C, up); L = dai_duong(C); D = np.concatenate([((p[:, None] - C) ** 2).sum(-1).argmin(1) for p in np.array_split(P, max(1, len(P) // 20000))]); q = P - C[D]; e = L[-1] / (len(C) - 1) * .75; t = np.clip((q * T[D]).sum(1), -e, e)
    c = C[D] + T[D] * t[:, None]; q = P - c; return D, np.arctan2((q * B[D]).sum(1), (q * N[D]).sum(1)), np.sqrt((q ** 2).sum(1)), L[D] + t, c


# ------------------------------------------------------------------ khop: bo gan co keo doc theo chan
def khop_r(z): return .128 + .012 * np.sin(np.pi * np.clip(z / .40, 0, 1))


def khop_cao(dx):
    na, nz = int(2 * np.pi * .13 / (.004 if NHANH else .0026)), int(.40 / (.004 if NHANH else .0026)); a = np.arange(na) / na * 2 * np.pi; z = np.linspace(0, .40, nz)[:, None]; A = np.broadcast_to(a, (nz, na)); Z = np.broadcast_to(z, A.shape); r = khop_r(Z); X = np.stack([-np.sin(A) * r, np.cos(A) * r, Z], -1); N = gphap(X, True); Q = X.reshape(-1, 3)
    F = lambda f, o=3, s=0: fbm(Q, f, o, .5, 60 + s).reshape(A.shape); D = lambda f, o=3, s=0, kz=.12: fbm(Q * (1, 1, kz), f, o, .5, 80 + s).reshape(A.shape); eo = gs(Z - .20, .13)
    p = A * 9 / (2 * np.pi) + 1.25 * D(7, 2, 1, .55) + .22 * F(9, 2, 2); t = np.abs(np.cos(np.pi * p)); to = .45 + .75 * ss(-.35, .45, D(9, 2, 3, .2)); bo = t ** .55 * to                         # bo gan lon, cho to cho nho, luon va chap vao nhau
    p2 = A * 31 / (2 * np.pi) + 1.6 * D(12, 3, 4, .35) + .35 * F(16, 2, 5); t2 = np.abs(np.cos(np.pi * p2)); xo = ridged(Q * (1, 1, .12), 45, 2, .5, 71).reshape(A.shape)                       # soi nho
    nh = 1 - np.abs(np.sin(np.pi * (Z / .031 + 1.9 * F(6, 3, 6) + .5 * np.sin(A * 2)))); nh = nh ** 5 * ss(-.05, .40, F(8, 2, 7)) * (1 - .55 * t)                                               # vai nep nhan ngang ngan, khong deu
    h = .0170 * bo * (.60 + .40 * eo) + .0026 * t2 ** .7 + .0010 * xo - .0020 * nh + .0014 * F(70, 3, 5) + .0030 * F(10, 2, 8); kb = h - mo(h, .010 / .0026 if not NHANH else 3, True); toi = ss(.105, .02, np.minimum(Z, .40 - Z) + .02 * F(9, 3, 9))
    K = Khoi(); K.them(X + N * (h - .003)[..., None], [qgrid(nz, na, True)], noi=(np.clip(kb / .0038, 0, 1) * ss(.35, .9, bo)).clip(0, 1), ban=(np.clip(-kb / .0042, 0, 1) * .9 + .75 * (1 - t) ** 2.2 + .30 * nh).clip(0, 1), toi=toi); K.V[0] = K.V[0] + (dx, 0, 0); return K.xong("khop_cao", GAN)


KA, KZ = 14, np.array([0, .06, .115, .165, .20, .235, .285, .34, .40])
def khop_thap():
    a = np.arange(KA) / KA * 2 * np.pi; r = khop_r(KZ)[:, None] + .004; X = np.stack([-np.sin(a) * r, np.cos(a) * r, np.broadcast_to(KZ[:, None], (len(KZ), KA))], -1); f = qgrid(len(KZ), KA, True); U = np.stack([(f % KA) * (.82 / KA), KZ[f // KA]], -1); U[..., 0] += np.where((f % KA == 0) & ((f % KA).max(1, keepdims=True) == KA - 1), .82, 0); return X.reshape(-1, 3), [f], [U]


def dat_khop(tren, J, duoi, l1, l2, k1, k2, w1, w2, xoay=0., kr=1.):
    """Uon ong khop qua khop J: tu phia duoi (xuong con) len phia tren (xuong cha). k1,k2: he so ban kinh hai dau."""
    J, u, d = np.array(J), np.array(tren) - J, np.array(duoi) - J; u, d = u / np.linalg.norm(u), d / np.linalg.norm(d); t = KZ / .40; p0, p2 = J + d * l2, J + u * l1; p1 = J + (d * l2 + u * l1) * .12
    C = ((1 - t) ** 2)[:, None] * p0 + (2 * t * (1 - t))[:, None] * p1 + (t ** 2)[:, None] * p2; T, N, B = frames(C, (.13, .2, 1)); a = np.arange(KA) / KA * 2 * np.pi + xoay; r = (khop_r(KZ) + .004) * (k2 + (k1 - k2) * t) * kr
    X = C[:, None] + (N[:, None] * np.cos(a)[:, None] + B[:, None] * np.sin(a)[:, None]) * r[:, None, None]; M = BT.M["khop"]; w = np.repeat(ss(.22, .78, t), KA); lap("thit", X.reshape(-1, 3), M["F"], M["UV"], {w1: w, w2: 1 - w}, guong=False)


BT.them("khop", *khop_thap(), 3.0); CAOT.append(khop_cao(3.0))


# ------------------------------------------------------------------ ban chan chim: co chan o goc (0,0,.30), ngon giua huong -Y
NGON = [(0., 1., 1.12), (R_(50), 1.05, 1.04), (R_(-52), 1.05, 1.04), (R_(172), .76, .95)]    # goc, tam voi, do to
VOI = .354


def ngon(goc, k, b):
    """Duong tam va ban kinh cua ngon, vuot."""
    d = np.array([np.sin(goc), -np.cos(goc), 0]); Z = np.array([0, 0, 1.]); q = lambda u, z: d * u * k + Z * z; sau = abs(goc) > 2
    P = [q(.00, .150), q(.055, .120), q(.115, .108 if sau else .114), q(.165, .092), q(.205, .080), q(.240, .068)]; C = spline(P, 60); t = np.linspace(0, 1, 60); r = cg(t, (0, .052), (.22, .043), (.42, .0415), (.54, .031), (.66, .0375), (.78, .028), (.90, .0315), (1, .026)) * b
    V = spline([q(.215, .074), q(.262, .080), q(.305, .066), q(.336, .036), q(VOI, .0)], 60); s = np.linspace(0, 1, 60); rv = cg(s, (0, .0265), (.22, .0262), (.52, .0190), (.80, .0095), (1, .0012)) * b; return C, r, V, rv, d


def vuot(C, r, n, m, he=1.):
    """Vuot cong, mat cat hinh giot: song tren tron, bung phang. Tra ve (m, n, 3), goc, t."""
    i = np.linspace(0, len(C) - 1, m); C = np.stack([np.interp(i, range(len(C)), C[:, k]) for k in range(3)], 1); r = np.interp(i, range(len(r)), r); T, N, B = frames(C, (0, 0, 1)); a = np.arange(n) / n * 2 * np.pi; S = np.sin(a)
    X = C[:, None] + N[:, None] * (np.cos(a) * r[:, None] * .74)[..., None] + B[:, None] * (np.where(S > 0, S * 1.12, S * .80) * r[:, None])[..., None]; return X, a, np.linspace(0, 1, m)


def chan_cao(dx):
    P = []; C0 = spline([(0, .004, .46), (0, .002, .30), (0, -.010, .20), (0, -.030, .125), (0, -.045, .085)], 40); r0 = cg(np.linspace(0, 1, 40), (0, .080), (.35, .084), (.6, .086), (.8, .092), (1, .072)); P.append(tube("co", C0, np.stack([r0, r0 * 1.06], 1), 28)); P.append(ellipsoid("gan", (0, -.050, .070), (.080, .088, .060))); P.append(ellipsoid("got", (0, .035, .064), (.052, .062, .056)))
    for g, k, b in NGON:
        C, r, V, rv, d = ngon(g, k, b); P.append(tube("ng", C, r, 24)); e = d * .012
        ro = np.array([d, (-d[1], d[0], 0), (0, 0, 1)]).T; P += [ellipsoid("dem", C[25] - (0, 0, .062), np.array([.050, .034, .038]) * b, rot=ro), ellipsoid("dem", C[43] - (0, 0, .040), np.array([.040, .027, .028]) * b, rot=ro), ellipsoid("dot", C[24] + (0, 0, .013), np.array([.036, .036, .032]) * b), ellipsoid("dot", C[39] + (0, 0, .011), np.array([.032, .032, .028]) * b), ellipsoid("mong", C[54] + e + (0, 0, .004), np.array([.031, .031, .031]) * b)]
        w = np.array([-d[1], d[0], 0]); f = 1 if abs(g) < 2 else -.4; P.append(tube("day", spline([w * -.0 + d * .062 * abs(f) + (0, 0, .36), d * .070 + (0, 0, .24), d * .086 * k + (0, 0, .170), C[22] + (0, 0, .026)], 24), .0145, 10))
    o = fuse(P, VOX, 3, "chan_cao")
    if not NHANH: subdiv(o, 1)
    X, N = verts(o), normals(o); near = np.full(len(X), 9.); u = np.zeros(len(X)); idx = np.zeros(len(X), int)
    for i, (g, k, b) in enumerate(NGON): C, r, *_ = ngon(g, k, b); D, a, q, l, _ = theo(X, C); m = q / r[D] < near; near[m], u[m], idx[m] = (q / r[D])[m], l[m], i
    nt = ss(1.75, 1.25, near) * ss(.06, .10, u); tren = ss(-.35, .25, N[:, 2]); F = lambda f, oc=3, s=0: fbm(X, f, oc, .5, 90 + s)
    p = u / .0145 + .55 * F(16, 2); s = np.abs(np.sin(np.pi * p)); h = nt * tren * (.0042 * s ** .6 - .0030)                    # vay ngang tren ngon
    p = X[:, 2] / .026 + 2.4 * F(6, 4, 2); s2 = 1 - np.abs(np.sin(np.pi * p)); co = ss(.10, .16, X[:, 2]) * (1 - nt); h -= co * .0062 * s2 ** 3.5; f1, f2, _ = cells(X + .004 * np.stack([F(30, 2, 5), F(30, 2, 6), F(30, 2, 7)], 1), 62, 3); e = ss(.20, .0, f2 - f1); h -= .0017 * e * (1 - .7 * nt * tren)
    p3 = np.abs(np.sin(np.pi * (np.arctan2(X[:, 0], -X[:, 1]) * 5 + X[:, 2] * 9 + 2.2 * F(10, 2, 8)))); h += .0030 * co * p3 ** 2 + .0030 * F(26, 4, 4); X2 = X + N * h[:, None]
    X2[:, 2] = np.where(X2[:, 2] < .004, .0015 + .0025 * np.tanh(X2[:, 2] / .02), X2[:, 2]); o.data.vertices.foreach_set("co", X2.astype(np.float32).ravel()); o.data.update()
    ban = (.8 * nt * tren * (1 - s) ** 1.5 + co * s2 ** 2 + .6 * e + .5 * ss(.05, .0, X[:, 2])).clip(0, 1); mon = (nt * tren * s ** 3 * ss(-.3, .5, F(20, 3, 11)) * .9 + .45 * co * p3 ** 4).clip(0, 1); paint(o, "ban", ban); paint(o, "mon", mon); paint(o, "thit", (ss(.0, .5, F(8, 3, 12)) * .38 * nt + .15 * ss(.1, .5, F(6, 3, 13))).clip(0, 1)); o.data.materials.append(DA)
    K = Khoi()
    for i, (g, k, b) in enumerate(NGON):
        *_, V, rv, d = ngon(g, k, b); X, a, t = vuot(V, rv, 36, 90); T_, A = np.meshgrid(t, a, indexing="ij"); N = gphap(X, True); N *= np.sign((N * (X - X.mean(1, keepdims=True))).sum()); Q = np.stack([np.cos(A) * .8, np.sin(A) * .8, T_ * .35 + i], -1).reshape(-1, 3); v = ridged(Q, 4, 4, .6, 30 + i).reshape(A.shape); f = fbm(X.reshape(-1, 3), 70, 3, .5, i).reshape(A.shape)
        X = X + N * ((v - .5) * .0020 * (1 - T_) - .0016 * gs(np.sin(T_ * 38 + f), .25) * ss(.45, .0, T_) + .0008 * f)[..., None]; mon = ss(.45, 1.0, T_ + .12 * f) * .75 + ss(.55, .95, np.sin(A)) * ss(.12, .35, T_) * .45 * ss(-.4, .4, f)
        K.them(X, [qgrid(90, 36, True)], doc=T_, mon=mon.clip(0, 1), ban=(ss(.30, .10, T_) * .9 + .5 * (v < .35)).clip(0, 1))
    q = K.xong("vuot_cao", VUOT)
    for x in (o, q): x.data.transform(Matrix.Translation((dx, 0, 0)))
    return o, q


def do_uv(o):
    """smart_project roi dua UV ve don vi met."""
    unwrap(o, 72, .002); me = o.data; n = len(me.loops); u = np.empty(n * 2, np.float32); me.uv_layers[0].data.foreach_get("uv", u); f = np.empty(n, np.int32); me.loops.foreach_get("vertex_index", f); f, u = f.reshape(-1, 3), u.reshape(-1, 3, 2).astype(float); V = verts(o)
    A = np.linalg.norm(np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]]), axis=1).sum(); e, g = u[:, 1] - u[:, 0], u[:, 2] - u[:, 0]; return V, f, u * np.sqrt(A / np.abs(e[:, 0] * g[:, 1] - e[:, 1] * g[:, 0]).sum())


def chan_thap(o, ntam, dx):
    """Da: giam con ntam tam giac (tu luoi min), vuot: dung tay."""
    q = lowpoly(o, ntam, "chan_low"); m = q.modifiers.new("t", "TRIANGULATE"); apply(q); V, f, u = do_uv(q); V = V - (dx, 0, 0); bpy.data.objects.remove(q); V, F3, U3, F4, U4 = [V], [f], [u], [], []; n = len(V[0])
    for i, (g, k, b) in enumerate(NGON):
        *_, C, r, d = ngon(g, k, b); X, a, t = vuot(C, r * 1.02, 7, 7); X[-1] = C[-1]; L = dai_duong(C)[-1]; w = .1; f = qgrid(6, 7, True)[:42]; R = np.interp(t, np.linspace(0, 1, 60), r); V.append(np.r_[X[:-1].reshape(-1, 3), X[-1][:1]]); j = np.arange(7)
        J = f % 7; I = f // 7; J = np.where((J == 0) & (J.max(1, keepdims=True) == 6), 7, J); uu = lambda I, J: np.stack([(J / 7 - .5) * 6.0 * np.maximum(R[I], .004) + i * .3 + 3, t[I] * L], -1); F4.append(f + n); U4.append(uu(I, J))
        F3.append(np.stack([35 + j, 35 + (j + 1) % 7, 0 * j + 42], -1) + n); U3.append(np.stack([uu(0 * j + 5, j), uu(0 * j + 5, j + 1), uu(0 * j + 6, j + .5)], 1)); n += 43
    return np.concatenate(V), [np.concatenate(F3), np.concatenate(F4)], [np.concatenate(U3), np.concatenate(U4)]


CC, VC = chan_cao(5.0); CAOT += [CC, VC]; BT.them("chan", *chan_thap(CC, 1260, 5.0), 5.0)
print("CAO chan: %d + %d tam giac, %.0fs" % (tris(CC), tris(VC), time.time() - T0))
if "--cao" in sys.argv: BG.low.hide_render = True
if "--chan" in sys.argv:
    for i, d in enumerate(((-.5, -1, .35), (1, -.1, .15), (0, -1, .6), (.7, 1, .4))): shoot("chan_bc%d" % i, "front", 700, center=(5, -.05, .20), width=.85, dir=d, only=[CC, VC])
    sys.exit()


# ------------------------------------------------------------------ dui thit ghep cua chan truoc trai (dung ngay tai cho trong khong gian that)
J0, J1, J2, J3 = (np.array(p) for p in LEG["fl"][:4]); D1, D2 = np.linalg.norm(J1 - J0), np.linalg.norm(J2 - J1); GOC = J0 - (J1 - J0) / D1 * .20 + (0, .05, -.02)
DC = spline([GOC, J0, J0 + (J1 - J0) * .5 + (.015, -.01, .025), J1 + (.004, -.004, .01), J1 + (J2 - J1) * .5 + (.012, -.012, 0), J2, J2 + (J3 - J2) * .28], 240); DS = dai_duong(DC); S0, S1, S2 = (DS[((DC - j) ** 2).sum(1).argmin()] for j in (J0, J1, J2)); SV = S0 + .90 * D1; TV, NV, BV = frames(DC, (0, 0, 1)); RV = .172


def dui_r(s): return cg(s, (0, .20), (S0, .235), (S0 + .16, .315), (S0 + .30, .262), (SV, .163), (S1 + .02, .146), (S1 + .16, .157), (S1 + .34, .138), (S2 - .06, .112), (S2 + .05, .108), (DS[-1], .100))


def tren_dui(s, a, r=1., dr=0.):
    """Diem tren mat dui: s doc duong, a goc, r he so."""
    i = np.interp(s, DS, np.arange(len(DS))); q = lambda M: np.stack([np.interp(i, np.arange(len(M)), M[:, k]) for k in range(3)], -1); a = np.asarray(a, float); return q(DC) + (q(NV) * np.cos(a)[..., None] + q(BV) * np.sin(a)[..., None]) * (dui_r(s) * r + dr)[..., None]


def huong(v, s):
    """Goc quanh dui ung voi huong v (the gioi)."""
    i = np.searchsorted(DS, s); return np.arctan2(BV[i] @ np.array(v, float), NV[i] @ np.array(v, float))


def dui_cao():
    r = np.random.default_rng(21); P = [tube("d0", DC, dui_r(DS) * .935, 40, sec=lambda a, t: 1 + .035 * np.sin(2 * a + 4 * t) + .02 * np.sin(3 * a - 6 * t))]
    trong, ngoai, sau, tr = (-1, -.45, 0), (.75, -.5, .45), (.2, 1, .2), (0, -1, .1)
    def bap(v, s, b, t, L, do, q=.62, tw=0.):                                 # mot bap co dai theo doan chan
        a = huong(v, s); c = tren_dui(np.array([s - L * .5, s - L * .2, s + L * .2, s + L * .5]), np.array([a - tw, a - tw * .4, a + tw * .4, a + tw]), q); k = np.linspace(0, 1, 26); P.append(tube("bap", spline(c, 26), np.stack([b * np.sin(np.pi * (k * .92 + .04)) ** .55, t * np.sin(np.pi * (k * .92 + .04)) ** .55], 1), 16, up=v))
    bap(ngoai, S0 + .15, .125, .115, .52, 0, .74, .25); bap(tr, S0 + .20, .105, .10, .46, 0, .72, -.2); bap(sau, S0 + .16, .13, .12, .46, 0, .72, .2); bap((0, .2, 1), S0 + .08, .13, .11, .40, 0, .72)
    bap(ngoai, S1 + .15, .064, .070, .42, 0, .70, .35); bap(tr, S1 + .19, .046, .062, .44, 0, .76, -.3); bap(sau, S1 + .13, .070, .076, .36, 0, .70, .2); bap(trong, S1 + .15, .050, .064, .36, 0, .74, .2); bap((-.4, -.8, 0), S1 + .22, .036, .046, .40, 0, .82, -.35)
    for v, dz in ((ngoai, 0), (tr, .01), ((-.6, -.7, 0), 0)): a = huong(v, S2 - .05); P.append(ellipsoid("goi", tren_dui(np.array([S2 - .05 + dz]), np.array([a]), .72)[0], (.045, .045, .058)))
    ac = huong((.50, -1, .10), S0 + .24)
    for i in range(26):                                                       # u thit o goc dui: to o hong, nho dan ve cum mun
        s, a = S0 + r.uniform(-.06, .33), r.uniform(-np.pi, np.pi); q = r.uniform(.045, .082) * (1.15 - .5 * (s - S0) / .33); P.append(ellipsoid("u", tren_dui(np.array([s]), np.array([a]), 1., -q * .50)[0], (q, q * r.uniform(.8, 1.1), q * r.uniform(.85, 1.2)), seg=20))
    MUN = []
    for i in range(64):
        t = r.random() ** .7; s, a = S0 + .235 + r.normal(0, .075), ac + r.normal(0, .42); q = .012 + .036 * r.random() ** 1.6; q *= .75 + .5 * np.exp(-((a - ac) / .4) ** 2)
        if s > SV - .125: continue
        MUN.append((*tren_dui(np.array([s]), np.array([a]), 1.03, q * .25)[0], q)); P.append(ellipsoid("m", MUN[-1][:3], (q, q, q), seg=18))
    o = fuse(P, .0075 if NHANH else .0074, 2 if NHANH else 6, "dui_cao")
    if not NHANH: subdiv(o, 1)
    X, N = verts(o), normals(o); D, a, q, s, ct = theo(X, DC, (0, 0, 1)); F = lambda f, oc=3, sd=0, g=.5: fbm(X, f, oc, g, 130 + sd); rr = dui_r(s)
    w = ss(.215, .080, np.abs(s - SV)) ** 1.25; X = X + (ct + (NV[D] * np.cos(a)[:, None] + BV[D] * np.sin(a)[:, None]) * (RV - .017) - X) * (w * .93)[:, None]        # vua khit long vong vang
    X = X + N * (.016 * np.exp(-((s - SV + .140) / .030) ** 2) + .011 * np.exp(-((s - SV - .128) / .024) ** 2))[:, None]                                        # thit phoi ra hai mep vong
    M_ = np.array(MUN); dm = np.full(len(X), 9.)
    for c in M_: dm = np.minimum(dm, np.linalg.norm(X - c[:3], axis=1) / c[3])
    mun = ss(1.30, 1.0, dm); ke = np.zeros(len(X)); C2 = [np.linalg.norm(X - c[:3], axis=1) - c[3] for c in M_]; C2 = np.sort(np.stack(C2, 1), 1)[:, :2]; ke = gs(C2[:, 1] - C2[:, 0], .006) * ss(.03, .0, C2[:, 0])
    h = .0050 * F(9, 3) + .0022 * F(30, 3, 2) - .0045 * ke
    n1 = 1 - np.abs(np.sin(np.pi * (s / .034 + 2.2 * F(5, 3, 4)))); nh = ss(S1 - .09, S1 - .01, s) * ss(S1 + .09, S1 + .02, s) + ss(S2 - .16, S2 - .05, s); h -= .0042 * n1 ** 4 * np.clip(nh, 0, 1)      # nep o khop
    g = np.zeros(len(X)); rg = np.random.default_rng(5); u = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    for k in range(17):                                                       # gan noi: duong lang thang tu hong xuong goi, co nhanh
        s0 = rg.uniform(S0 - .05, S2 - .30); L = rg.uniform(.25, .62); a0 = rg.uniform(-np.pi, np.pi); t = np.linspace(0, 1, 40); f = np.cumsum(rg.normal(0, 1, 40)) * .05; f = np.convolve(np.pad(f, 4, mode="edge"), np.ones(9) / 9, "valid"); av = a0 + f + .10 * np.sin(t * rg.uniform(9, 16) + k); sv = s0 + L * t
        i = np.clip((s - s0) / L, 0, 1); d = np.hypot(u(a - np.interp(i, t, av)) * rr, np.maximum(np.maximum(s0 - s, s - s0 - L), 0)); wd = .0062 * (1 - .55 * i); g = np.maximum(g, gs(d, wd) * (1 - mun))
        for _ in range(2): j = rg.integers(8, 30); e = rg.choice((-1, 1)); L2 = rg.uniform(.06, .16); i2 = np.clip((s - sv[j]) / L2, 0, 1); d = np.hypot(u(a - av[j] - e * i2 ** .8 * rg.uniform(.35, .7) - .06 * np.sin(i2 * 9)) * rr, np.maximum(np.maximum(sv[j] - s, s - sv[j] - L2), 0)); g = np.maximum(g, gs(d, .0040 * (1 - .6 * i2)) * .8 * (1 - mun))
    h += .0048 * g * (1 - ss(.10, .02, np.abs(s - SV))); X = X + N * h[:, None]; o.data.vertices.foreach_set("co", X.astype(np.float32).ravel()); o.data.update()
    cum = np.exp(-((s - S0 - .20) / .15) ** 2 - (u(a - ac) / .75) ** 2); do = (.35 * cum + .55 * ss(.05, .55, F(6, 3, 9)) + .5 * ss(S0 + .06, S0 - .08, s) + .25 * gs(np.abs(s - SV) - .10, .03)).clip(0, 1); toi = (ss(SV + .06, S2 - .22, s + .20 * F(6, 4, 6, .6)) * .97 + .60 * ss(-.02, .42, F(5, 4, 7, .6)) * ss(SV + .06, SV + .22, s) + .12 * ss(SV, SV + .1, s) + .30 * ss(.1, .5, F(4, 3, 17))).clip(0, 1)
    ban = (ke * (.9 + .5 * cum) + .28 * cum * (1 - np.clip(nh, 0, 1)) + n1 ** 4 * np.clip(nh, 0, 1) * .8 + .5 * ss(S0 + .02, S0 - .12, s) + .7 * ss(.105, .085, np.abs(s - SV))).clip(0, 1); paint(o, "do", do); paint(o, "toi", toi); paint(o, "ganm", g * .9); paint(o, "mun", mun * .55 * (.4 + .6 * r.random())); paint(o, "ban", ban); o.data.materials.append(THIT); return o


KD = 24
def dui_thap(o):
    """Luoi 24 cot quanh truc, ban tia tu ngoai vao mat ban chi tiet cao."""
    X = verts(o); f = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get("vertex_index", f); f = f.reshape(-1, 4); b = BVHTree.FromPolygons(X.tolist(), f.tolist())
    s = theo(X, DC, (0, 0, 1))[3]; k = ((s[f] < SV + .015) & (s[f] > S0 - .17)).all(1); u, v = np.unique(f[k], return_inverse=True); t = luoi("dui_tren", X[u], [v.reshape(-1, 4)]); lowpoly(t, 2700, "dui_tren_low"); t2 = bpy.data.objects["dui_tren_low"]; t2.modifiers.new("t", "TRIANGULATE"); apply(t2); V1, F1, U1 = do_uv(t2); [bpy.data.objects.remove(x) for x in (t, t2)]
    S = np.unique(np.r_[SV - .045, SV + .02, SV + .06, np.linspace(SV + .095, S2 + .16, 14)]); A = -np.pi + np.arange(KD) / KD * 2 * np.pi; V = []
    for s in S:
        c = tren_dui(np.full(KD, s), A, 0); e = tren_dui(np.full(KD, s), A, 0, .55)
        for p, q in zip(c, e): h = b.ray_cast(Vector(q), Vector(p - q).normalized()); V.append(np.array(h[0]) if h[0] else p + (q - p) * .3)
    V = np.array(V); f = qgrid(len(S), KD, True); e = V.reshape(len(S), KD, 3); d = e - e.mean(1, keepdims=True); R = np.linalg.norm(d, axis=2).mean(1); J = f % KD; J = np.where((J == 0) & (J.max(1, keepdims=True) == KD - 1), KD, J); I = f // KD; g = 1 if (gphap(e, True) * d).sum() > 0 else -1
    if g < 0: f, I, J = f[:, ::-1], I[:, ::-1], J[:, ::-1]
    s = np.r_[theo(V1, DC, (0, 0, 1))[3], np.repeat(S, KD)]; w1, w2, wb = 1 - ss(S1 - .10, S1 + .10, s), 1 - ss(S2 - .08, S2 + .07, s), ss(S0 + .02, S0 - .15, s) * .8; W = {"body": wb, "leg_fl_01": w1 * (1 - wb), "leg_fl_02": (1 - w1) * w2, "leg_fl_03": (1 - w1) * (1 - w2)}
    return np.r_[V1, V], [F1, f + len(V1)], [U1, np.stack([(J / KD - .5) * 2 * np.pi * R[I] * g + 3, S[I]], -1)], W


CD = dui_cao(); CAOT.append(CD); *_dt, WD = dui_thap(CD); BT.them("dui", *_dt, 0.); print("CAO dui: %d tam giac, %.0fs" % (tris(CD), time.time() - T0)); BT.xep()
if "--dui" in sys.argv:
    for i, d in enumerate(((.25, -1, .1), (1, -.25, .1), (-1, -.7, .1), (.4, 1, .2))): shoot("chan_dui%d" % i, "front", 800, center=(.80, -.90, 1.50), width=1.45, dir=d, only=[CD])
    sys.exit()

# ================================================================== lap vao sau chan
TRUOC = {"fr": (-.75, -.66, 0), "fl": (.65, -.76, 0), "mr": (-.98, .08, 0), "ml": (.98, .12, 0), "rr": (-.72, .70, 0), "rl": (.72, .70, 0)}      # huong mat truoc cua ong dong
KIEU = {"fr": ("", False), "fl": ("", False), "mr": ("_b", False), "ml": ("_b", True), "rr": ("_b", True), "rl": ("_b", False)}      # ban mau ong dong, co soi guong them khong
HAT = {k: i for i, k in enumerate(LEG)}; GM = BG.M


def giap(T, k, K, seed, xoay=0., kr=1., dz=0., kz=1., manh=1., lat=False):
    """Lap tam T vao doan K; kz < 0: lat nguoc dau; lat: soi guong trai phai (tam doi xung nen chi doi vet ban)."""
    m = GM[T]; P = mop(m["V"].copy(), seed, manh, next(t.mep for t in TAMS if t.name == T) if not T.startswith("chop") else ((), ())); P = P * (kr, kr, kz) + (0, 0, dz); c, s = np.cos(xoay), np.sin(xoay); P[:, :2] = P[:, :2] @ np.array([[c, s], [-s, c]]); g = (k[1] == "l") != lat
    if g: P[:, 0] *= -1
    g = g != (kz < 0); lap("giap", K(P), m["F"], m["UV"], K.bone, g); return P


def gai(k, K, a, z, to, nga):
    """Gai tren gay ong dong tai goc a, cao z."""
    r = ONG.R(np.abs(a), a, z) - .002; d = np.array([-np.sin(a), np.cos(a), 0]); u = np.array([0, 0, 1.]) * (1 if nga > 0 else -1); b = np.cross(u, d); P = GM["gai"]["V"] * to; g = k[1] == "l"; d2 = d * np.cos(nga) + u * np.sin(abs(nga)); u2 = np.cross(d2, b); P = d * r * (1, ONG.ky, 1) + (0, 0, z) + b * P[:, :1] + u2 * P[:, 1:2] + d2 * P[:, 2:3]
    if g: P = P * (-1, 1, 1)
    lap("giap", K(P), GM["gai"]["F"], GM["gai"]["UV"], K.bone, g)


for k, q in LEG.items():
    r = np.random.default_rng(100 + HAT[k]); s = 200 + HAT[k] * 10; f = np.array(TRUOC[k], float); sau = k[0] == "r"; kk = "leg_%s_" % k; hong, goi1, goi2, co, mui_ = map(np.array, q); truocL = k == "fl"
    G = Khung(k, 2, f, .77); w = {"fr": .98, "fl": .95, "mr": .96, "ml": .97, "rr": .95, "rl": .97}[k]; kb, la = KIEU[k]
    giap("ong" + kb, k, G, s, r.uniform(-.06, .06), w, lat=la); giap("chop1" + kb, k, G, s + 1, r.uniform(-.05, .05), w * 1.01, r.uniform(-.008, .008), manh=.8, lat=la)
    for z, t, e in ([(.54, 1.15, .5), (.47, .95, .35), (.385, 1.35, .3), (.30, .85, .1), (.22, 1.2, -.2), (.14, .8, -.3)] if truocL else [(.50, .85, .45), (.40, 1.0, .3), (.29, .75, .1), (.17, .9, -.25)]): gai(k, G, np.pi + r.uniform(-.16, .16), z + r.uniform(-.015, .015), t * r.uniform(.9, 1.12), e)
    if not truocL:
        H1 = Khung(k, 0, f * .55 + (0, 0, 1.) if not sau else f + (0, 0, .6), .63); H2 = Khung(k, 1, f + (0, 0, .5) if not sau else f * .2 + (0, 0, 1.), .63 if sau else .75); e = .985 if sau else 1.
        giap("hong", k, H1, s + 2, r.uniform(-.08, .08), 1.03 if not sau else 1.02, .600 if sau else 0., -1.02 if sau else 1., lat=la)
        if sau: giap("hong", k, H2, s + 4, r.uniform(-.08, .08), .96, -.012, 1.09, lat=not la)
        else: giap("dui", k, H2, s + 4, r.uniform(-.08, .08), 1., lat=kb != ""); giap("chop2", k, H2, s + 5, r.uniform(-.05, .05), 1.0, manh=.8, lat=kb != ""); giap("dai", k, H2, s + 6, r.uniform(-.4, .4), 1.02, .035)
        d1 = (goi1 - hong) / np.linalg.norm(goi1 - hong); dat_khop(hong - d1 * .3 + (0, 0, .02), hong, goi1, .16, .22, 1.50, 1.12, "body", kk + "01", r.uniform(0, 6))
        dat_khop(hong, goi1, goi2, .22, .20 if not sau else .22, 1.0 if not sau else 1.1, .98 if not sau else 1.1, kk + "01", kk + "02", r.uniform(0, 6)); dat_khop(goi1, goi2, co, .22, .22, .92, .94, kk + "02", kk + "03", r.uniform(0, 6))
    # ban chan
    m = BT.M["chan"]; d = mui_ - co; y = np.hypot(d[0], d[1]); d = d[:2] / y; P = m["V"].copy(); P[:, :2] *= y / VOI * (.97 + .06 * r.random()); P[:, 2] *= co[2] / .30; g = k[1] == "l"
    if g: P[:, 0] *= -1
    t = np.array([-d[1], d[0]]) * -1; X = np.c_[co[:2] + P[:, :1] * -t - P[:, 1:2] * d, P[:, 2]]; c = X[:, 2] < .001; X[c, 2] = .001 + (X[c, 2] - .001) * .3; wt = ss(.33, .42, P[:, 2])
    if k == "fr": e = np.r_[d, 0]; K = Khung(k, 3, e, 1.); K.z = np.array([0, 0, .84]) - e * .54; K.z /= np.linalg.norm(K.z); K.y = e - K.z * (e @ K.z); K.y /= np.linalg.norm(K.y); K.x = np.cross(K.y, K.z); K.B = co + e * .062 - (0, 0, .175); K.k = 1.; K.bone = kk + "foot"; giap("mu", k, K, s + 7, 0., 1.04, -.010, 1.08, manh=.6)
    lap("thit", X, m["F"], m["UV"], {kk + "foot": 1 - wt, kk + "03": wt}, g)
# dui thit + vong vang
lap("thit", BT.M["dui"]["V"], BT.M["dui"]["F"], BT.M["dui"]["UV"], WD)
i = np.searchsorted(DS, SV); m = GM["vong"]; P = m["V"] - (0, 0, .087); P = P * (1.0, 1.0, 1.05); zt = -TV[i]; yt = NV[i]; xt = np.cross(yt, zt); lap("giap", DC[i] + xt * P[:, :1] + yt * P[:, 1:2] + zt * P[:, 2:3], m["F"], m["UV"], "leg_fl_01")


def ket(nhom, name, mat):
    """Noi cac manh da lap thanh mot vat co UV va trong so."""
    V, F, U, n, W = [], {3: [], 4: []}, {3: [], 4: []}, 0, {}
    for v, f, u, w in GOM[nhom]:
        for a, b in zip(f, u): F[a.shape[1]].append(a + n); U[a.shape[1]].append(b.reshape(-1, 2))
        for b, x in (w if isinstance(w, dict) else {w: np.ones(len(v))}).items(): W.setdefault(b, []).append((n, x))
        V.append(v); n += len(v)
    o = luoi(name, np.concatenate(V), F[3] + F[4], mat, np.concatenate(U[3] + U[4])); nm = list(W); A = np.zeros((n, len(nm)))
    for j, b in enumerate(nm):
        for i, x in W[b]: A[i:i + len(x), j] = x
    A[A < .02] = 0; return set_weights(o, nm, A / A.sum(1, keepdims=True))


def nuong(low, highs, name, size, cage):
    """Nhu bake() trong bo_dung nhung nhanh hon: AO, nham, kim loai nuong chung mot luot bang nut Ambient Occlusion."""
    c = bpy.context.scene; c.render.engine = "CYCLES"; c.cycles.device = "CPU"; c.cycles.use_denoising = False; c.render.threads_mode = "FIXED"; c.render.threads = 6; t0 = time.time(); B = c.render.bake; B.use_selected_to_active = True; B.cage_extrusion = cage; B.max_ray_distance = cage * 2.5; B.margin = 12; B.margin_type = "EXTEND"
    an = [o for o in c.objects if o not in highs and o != low and not o.hide_render]
    for o in an: o.hide_render = True
    for o in c.objects: o.select_set(o in highs or o == low)
    bpy.context.view_layer.objects.active = low; tg = bpy.data.materials.new("_bake"); tg.use_nodes = True; low.data.materials.clear(); low.data.materials.append(tg); T = tg.node_tree.nodes.new("ShaderNodeTexImage"); tg.node_tree.nodes.active = T; keep = []

    def di(kind, duoi, spp, data): im = _img(name + duoi, size, data); T.image = im; c.cycles.samples = spp; bpy.ops.object.bake(type=kind, use_clear=True); save_png(im, os.path.join(TEX, name + duoi + ".png")); bpy.data.images.remove(im)
    di("NORMAL", "_N", 3, True)
    for m in {m for h in highs for m in h.data.materials}:
        t = m.node_tree; p = next(x for x in t.nodes if x.type == "BSDF_PRINCIPLED"); o = next(x for x in t.nodes if x.type == "OUTPUT_MATERIAL"); e = t.nodes.new("ShaderNodeEmission"); q = t.nodes.new("ShaderNodeCombineColor"); a = t.nodes.new("ShaderNodeAmbientOcclusion"); a.samples = 10; a.inputs["Distance"].default_value = .14; t.links.new(a.outputs["AO"], q.inputs[0])
        for sock, k in (("Roughness", 1), ("Metallic", 2)):
            x = p.inputs[sock]
            if x.is_linked: t.links.new(x.links[0].from_socket, q.inputs[k])
            else: q.inputs[k].default_value = x.default_value
        t.links.new(p.inputs["Base Color"].links[0].from_socket, e.inputs[0]); t.links.new(e.outputs[0], o.inputs[0]); keep.append((t, q, e))
    di("EMIT", "_BC", 2, False)
    for t, q, e in keep: t.links.new(q.outputs[0], e.inputs[0])
    di("EMIT", "_ORM", 2, True)
    for o in an: o.hide_render = False
    B.use_selected_to_active = False; low.data.materials.clear(); low.data.materials.append(game_material(name)); print("NUONG %s %d anh trong %.0fs" % (name, size, time.time() - t0))


if NHANH and "--nuong" not in sys.argv:                                       # xem hinh khoi: vat lieu tam
    t1, t2 = Nut("t1").xong((.16, .17, .14), .45, .8), Nut("t2").xong((.20, .15, .14), .6)
else: nuong(BG.low, CAO, "chan_giap", 1024 if NHANH else 2048, .02); nuong(BT.low, CAOT, "chan_thit", 1024 if NHANH else 2048, .03); t1, t2 = BG.low.data.materials[0], BT.low.data.materials[0]
OG, OT = ket("giap", "chan_giap", t1), ket("thit", "chan_thit", t2)
for o in CAO + CAOT + [BG.low, BT.low]: o.hide_render = True
print("THAP: giap %d + thit %d, %.0fs, z min %.3f" % (tris(OG), tris(OT), time.time() - T0, min(verts(OG)[:, 2].min(), verts(OT)[:, 2].min())))

if "--dang" in sys.argv:
    ad = bpy.data.armatures.new("rig"); rg_ = bpy.data.objects.new("rig", ad); bpy.context.scene.collection.objects.link(rg_); bpy.context.view_layer.objects.active = rg_; bpy.ops.object.mode_set(mode="EDIT")
    for n_, cha, a, b in bones(): e = ad.edit_bones.new(n_); e.head, e.tail = a, b; e.parent = ad.edit_bones.get(cha) if cha else None
    bpy.ops.object.mode_set(mode="POSE")
    for n_, (ax, g) in {"leg_fr_01": ((0, 1, 0), 18), "leg_fr_02": ((0, 1, 0), 22), "leg_fr_03": ((0, 1, 0), -30), "leg_fr_foot": ((1, 0, 0), -28), "leg_fl_01": ((1, 0, 0), 14), "leg_fl_02": ((1, 0, 0), -38), "leg_fl_03": ((1, 0, 0), 34), "leg_rl_02": ((0, 1, 0), 18), "leg_rl_03": ((0, 1, 0), -20), "leg_ml_02": ((0, 1, 0), 25), "leg_ml_03": ((0, 1, 0), -30)}.items():
        pb = rg_.pose.bones[n_]; h = pb.bone.head_local; pb.matrix = Matrix.Translation(pb.matrix.translation) @ Matrix.Rotation(R_(g), 4, ax) @ Matrix.Translation(-pb.matrix.translation) @ pb.matrix; bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")
    for o in (OG, OT): m = o.modifiers.new("rig", "ARMATURE"); m.object = rg_
chup()
if not NHANH and "--dang" not in sys.argv: finish("chan", [OG, OT], 30000)
