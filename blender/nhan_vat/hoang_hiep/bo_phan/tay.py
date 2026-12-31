"""tay: hai canh tay Hoang Hiep - vom vai co thuy truoc / sau, bon la giap bap tay, tay ao dem quan vai xanh so mep, op khuyu co canh nho, bao tay da nhieu lop, tam op cang tay (chi tay phai), gang da nam ngon.
Dung ben TRAI (+X, the goc) roi soi guong sang phai. Vom vai trai / phai nuong rieng (vet mop khac nhau), mon con lai dung chung tranh.
Khuyu va co tay la KHOP CAU (hai ong cung long nhau, moi ong cung mot xuong): cang tay xoay toi 131 do, co tay 113 do trong THE nen khong the noi da muot. Co tay: gang ket thuc bang chom cau, xoay trong co_gang (vanh da theo cang tay) nen khong ho lo den.
Trong so ngon tay KHAC nhau hai ben (bang CN): tay phai om can kiem, tay trai om quai khien.
Chay:  python chay.py bo_phan/tay.py              nuong 2048, luu parts/tay.blend
       python chay.py bo_phan/tay.py thu 512      nuong thu vao tex/_taythu_* (khong dung toi tranh that), khong luu; chi=bao,gang: chi lam lai vai mon, con lai lay tu parts/tay.blend; them ten anh: truoc ben sau chien chay vai khuyu cang gang1 gang2 ...
       python chay.py bo_phan/tay.py nan ...      chi hinh khoi ban thap, khong nuong"""
from vat_lieu import *
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []; CO = next((int(a) for a in AR if a.isdigit()), 2048); NAN, THU = "nan" in AR, "thu" in AR; CHI = next((a[4:].split(",") for a in AR if a.startswith("chi=")), None)          # chi: chi dung vai mon (khi thu)
reset(); RD = np.radians
J, E, H = (GOC[k + "_l"] for k in ("upperarm", "lowerarm", "hand")); a_, f_ = don(E - J), don(H - E); b_ = don(a_ - f_); LT, LC = np.linalg.norm(E - J), np.linalg.norm(H - E)          # truc bap tay, cang tay, huong mom khuyu
ra = V(.82, 0, .576); ra = don(ra - a_ * (ra @ a_)); tr = np.cross(a_, ra)          # quanh bap tay: goc 0 = ra ngoai, + = ve phia truoc
fb = don(b_ - f_ * (f_ @ b_)); lat = np.cross(f_, fb); doc = don(a_ + f_)          # quanh cang tay: goc 0 = phia mom khuyu, +90 = ra ngoai; doc = doc canh tay tai khuyu
MANH = []          # (ten vat cuoi, low, [high], trong so)


# ================================================================== may dung manh
def spl2(M, u, v):
    """Mat Catmull-Rom qua luoi dieu khien M (k, l, 3) tai u, v 0..1 (mang bat ky)."""
    k, l = M.shape[0] - 1, M.shape[1] - 1; P = np.concatenate([2 * M[:1] - M[1:2], M, 2 * M[-1:] - M[-2:-1]], 0); P = np.concatenate([2 * P[:, :1] - P[:, 1:2], P, 2 * P[:, -1:] - P[:, -2:-1]], 1)
    def h(t, n): t = np.asarray(t, float) * n; i = np.floor(t).astype(int).clip(0, n - 1); x = t - i; return i, [(-x + 2 * x ** 2 - x ** 3) / 2, (2 - 5 * x ** 2 + 3 * x ** 3) / 2, (x + 4 * x ** 2 - 3 * x ** 3) / 2, (-x ** 2 + x ** 3) / 2]
    i, A = h(u, k); j, B = h(v, l); return sum((A[p] * B[q])[..., None] * P[i + p, j + q] for p in range(4) for q in range(4))


def tron_goc(x, y, k=.92, p=2.6):
    """O vuong [-1, 1]^2 -> hinh bau tron goc; p (so hoac mang theo dau y) lon = vuong hon."""
    X, Y = x * np.sqrt(1 - y * y / 2), y * np.sqrt(1 - x * x / 2); g = np.arctan2(Y, X); F = (np.abs(np.cos(g)) ** p + np.abs(np.sin(g)) ** p) ** (-1 / p); return x * (1 - k) + X * F * k, y * (1 - k) + Y * F * k


def tam(ten, X, UV, ngoai, day=.0022, cuon=.005, cao=.5, thap=False, trong=None, mat=None):
    """Nhu tam_giap() cua thu vien nhung khoang cach toi mep la khoang cach THAT (mep tron duoc) va nhan UV met cho truoc (m, n, 2). Tra ve vat; vat['..'] khong co, mang d nam trong D_[ten]."""
    m, n = X.shape[:2]; N = nm(np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0))); s = 1. if (N * ngoai).sum() > 0 else -1.; N = N * s; V0 = X.reshape(-1, 3); I = np.arange(m * n).reshape(m, n); vg = np.r_[I[0, :-1], I[:-1, -1], I[-1, :0:-1], I[:0:-1, 0]]; q = m * n
    C = V0[vg]; C2 = np.vstack([C, (C + np.roll(C, -1, 0)) / 2]); d = np.concatenate([np.sqrt(((V0[i:i + 4000, None] - C2[None]) ** 2).sum(-1).min(1)) for i in range(0, q, 4000)]); d[vg] = 0
    g = (1 - ss(.35, 1.2, d / cuon)) * cuon * cao * .8 if thap else vien_cuon(d, cuon) * cuon * cao; Nv = N.reshape(-1, 3); O, In = V0 + Nv * g[:, None], V0 - Nv * day; F, _, _ = _o(m, n); U = UV.reshape(-1, 2)
    ok = np.ones(len(F), bool) if trong is None else d[F].min(1) < trong; w = U[vg]; t = nm(np.roll(w, -1, 0) - np.roll(w, 1, 0)); nr = np.stack([t[:, 1], -t[:, 0]], 1); nr = nr * (1 if (nr * (w - U.mean(0))).sum() > 0 else -1) * day * 1.6; k = np.arange(len(vg)); k2 = (k + 1) % len(vg); lech = np.array([0, U[:, 1].max() - U[:, 1].min() + day * 8])
    Fs = np.vstack([F, F[ok][:, ::-1] + q, np.stack([vg[k2], vg[k], vg[k] + q, vg[k2] + q], 1)]); Us = np.vstack([U[F], U[F[ok][:, ::-1]] + lech, np.stack([w[k2], w[k], w[k] + nr[k], w[k2] + nr[k2]], 1)])
    if s < 0: Fs, Us = Fs[:, ::-1], Us[:, ::-1]
    V1 = np.vstack([O, In]); c, Fs = np.unique(Fs, return_inverse=True); o = luoi(ten, V1[c], Fs.reshape(-1, 4), mat, uv=Us.reshape(-1, 2)); D_[ten] = np.r_[d, d][c]; return paint(o, "mat_", (c < q) * 1.)
D_ = {}
from vat_lieu import _o, _mem, _vai, _gon, _ct, _nh, _cg, _gx, _xuoc, _phu


def ghi(vat, lo, hi, w): MANH.append((vat, lo, hi if isinstance(hi, list) else [hi], w)); return lo
def deu_m(L, w, n): return tham_mep(L, w, n, 9)
def tao(ten, S, cao_, thap_, ngoai, uvm, day=.0022, cuon=.005, trong=.02, **k):
    """Tao ban thap (va ban cao neu can) cua mot tam tu ham S(u, v) voi hai day tham so; uvm = (dai u, dai v) met."""
    r = []
    for ds, th in ((thap_, True), (cao_, False)):
        if NAN and not th: r.append(None); continue
        u, v = np.meshgrid(ds[1], ds[0]); X = S(u, v); r.append(tam(ten + ("_lo" if th else "_hi"), X, np.stack([u * uvm[0], v * uvm[1]], -1), ngoai(X), day, cuon, thap=th, trong=trong if th else (.085 if ten[:3] == "vom" else None), **k))
    return r


# ================================================================== vat lieu rieng: thep chung cua ca bo giap + lop gi nau loang rieng cua tay; da nau do ranh den
def thep_tay(ten, sang=1., cu=.30, gi=.12, mo=.5, nhat=.50, ri=.55):
    """thep() cua thu vien (nhu giap nguc, ong chan) phu them lop cu cua tay: mang gi nau 1-4 cm (sang toi +-15 %, nau hon o cho lom 'nau_'), vien va cho hai la chong nhau toi ('toi_'), mang sang mem ve tay ('lo_'), do nham loang lo de vet bong bi cat vun. mo: do manh cua mang nau; nhat: do bao hoa cua nen thep; ri: do dam cua gi nau do."""
    m = thep(ten, cu=cu, gi=gi, ban=.16, xuoc=.45, sang=sang, k=.30); n = Nut.__new__(Nut); n.m, n.t = m, m.node_tree; n.co = n.add("ShaderNodeTexCoord").outputs["Object"]; p = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED"); c, r, k = (p.inputs[x].links[0].from_socket for x in ("Base Color", "Roughness", "Metallic"))
    lon, vua, nho = n.noise(17, 5, .58, .7), n.noise(44, 6, .66, .8), n.noise(130, 5, .68); thap = n.attr("nau_"); f = _cg(n, n.mix(n.mix(lon, vua, .45), nho, .22), _nh(n, thap, .13)); P = n.ramp(f, (.47, 0), (.60, 1)); Q = n.ramp(f, (.36, 1), (.47, 0))          # P: mang nau toi, Q: mang con sang
    kl = n.math("POWER", k, 2.); x = n.add("ShaderNodeHueSaturation"); x.inputs["Saturation"].default_value = nhat; n.put(x.inputs["Color"], c); x = n.mix(c, x.outputs[0], kl); x = n.mix(x, n.mix(x, (.70, .635, .565), 1., "MULTIPLY"), _nh(n, _nh(n, P, kl), .55 + mo * .6)); x = n.mix(x, n.mix(x, (1.26, 1.26, 1.25), 1., "MULTIPLY"), _nh(n, Q, kl)); x = n.mix(x, n.mix(x, srgb("#675547"), .50), _nh(n, _nh(n, thap, n.ramp(nho, (.40, .2), (.60, 1.))), .65))
    u = n.ramp(n.mix(n.mix(vua, lon, .3), nho, .25), (.38, .15), (.60, 1.)); x = n.mix(x, _gx(sang)("#D6D0C4"), _nh(n, _nh(n, n.attr("lo_"), u), kl)); t = n.attr("toi_"); tv = n.ramp(n.mix(vua, nho, .3), (.32, .55), (.62, 1.)); x = n.mix(x, n.mix(x, (.36, .325, .29), 1., "MULTIPLY"), _nh(n, t, tv))
    g = n.ramp(_cg(n, _cg(n, _nh(n, n.noise(60, 7, .68, .5), 1.5), -.80), n.attr("gi_")), (.24, 0), (.60, .45), (.95, 1)); g = _nh(n, g, n.ramp(n.attr("gi_"), (.03, 0), (.18, 1))); x = n.mix(x, n.mix((.178, .088, .053), (.105, .050, .031), nho), _nh(n, g, ri)); n.t.links.new(x, p.inputs["Base Color"])          # gi nau do theo gi_, cung cach pha voi ong chan
    q = _cg(n, _cg(n, r, -.025), _cg(n, _nh(n, P, .15), _cg(n, _nh(n, Q, -.075), _cg(n, _nh(n, n.math("SUBTRACT", n.mix(vua, nho, .5), .5), .55), _nh(n, t, .10))))); q = _cg(n, q, _nh(n, g, .30)); n.t.links.new(n.math("MAXIMUM", n.math("MINIMUM", q, .92), .32), p.inputs["Roughness"]); n.t.links.new(_nh(n, k, _nh(n, n.math("SUBTRACT", 1., _nh(n, P, .16)), n.math("SUBTRACT", 1., _nh(n, g, .62)))), p.inputs["Metallic"]); return m


def gi_tay(o, d, D=None, doc=(0, 0, -1), rong=.0050, r=.0060, manh=.85, seed=0, nguon=None, dai=(.012, .034), beo=.0028, dom=()):
    """Nhu ve_gi() nhung them vet gi CHAY thanh vet doc theo huong `doc` tu dinh D va tu cac diem `nguon` tren vien (k, 3): vet hep, dai ngau nhien, nhat dan. dom: [(tam, ban kinh, do manh)] = mang gi loang rieng."""
    P = verts(o); u = fbm(P, 26, 4, seed=seed); g = np.exp(-np.maximum(d, 0) / (rong * (1 + 1.3 * fbm(P, 9, 2, seed=seed + 5)).clip(.15, 3))) if d is not None else np.zeros(len(P)); R = np.random.default_rng(seed + 9); doc = don(np.asarray(doc, float)); C = [(c, 1.) for c in (() if D is None else D)] + [(c, .85) for c in (() if nguon is None else nguon)]
    for c in () if D is None else D: g = np.maximum(g, 1.1 * np.exp(-np.linalg.norm(P - c, axis=1) / r))
    w = P + .0018 * np.stack([fbm(P, 45, 3, seed=seed + 60 + a) for a in range(3)], 1)
    for c, m in C:
        q = w - c; t = q @ doc; b = np.linalg.norm(q - t[:, None] * doc, axis=1); L = R.uniform(*dai); a = beo * R.uniform(.7, 1.35) * (1 + .5 * np.clip(t / L, 0, 1)); g = np.maximum(g, m * R.uniform(1.05, 1.6) * np.exp(-(b / a) ** 2) * ss(-.002, .001, t) * np.exp(-(np.maximum(t, 0) / L) ** 1.6))
    for c, r_, m in dom: g = np.maximum(g, 1.6 * m * (.35 + .75 * ss(-.35, .30, fbm(P, 75, 4, seed=seed + 80))) * np.exp(-(np.linalg.norm(P + .5 * r_ * np.stack([fbm(P, .9 / r_, 3, seed=seed + 70 + a) for a in range(3)], 1) - c, axis=1) / r_) ** 2.2))
    return paint(o, "gi_", (g * (1 + 1.5 * u) * manh).clip(0, 1))


def da_tay(ten, mau3, mon_=.45, sang=1., nut=.0, ban=.10, k=.34):
    """Da nau do cu: mau3 = (ranh, nen, canh mon). Nhu da() cua thu vien nhung doc them 'sac_' (dam nhat tung dai, .5 = giu nguyen) va 'sang_' (mep mon ve tay), vet nut to chinh duoc (mac dinh khong co, vi tren mat rong trong nhu chu viet)."""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); a, b, e = mau3; lon, vua, nho = n.noise(9, 5, .6, .5), n.noise(34, 6, .66, .4), n.noise(150, 5, .7); van = n.ramp(n.voro(330, "DISTANCE_TO_EDGE"), (0, 0), (.10, 1)); nt = _nh(n, n.ramp(n.voro(110, "DISTANCE_TO_EDGE"), (0, 1), (.030, 0)), n.ramp(n.noise(13, 4, .6), (.46, 0), (.64, 1)))
    m = n.mix(g(a), g(b), n.ramp(n.mix(n.mix(lon, vua, .45), nho, .25), (.26, 0), (.56, 1))); m = n.mix(m, g(e), _nh(n, n.ramp(n.mix(vua, nho, .4), (.50, 0), (.74, 1)), .10 + .30 * mon_)); m = n.mix(m, g(e), _nh(n, c, n.ramp(n.mix(vua, nho, .4), (.36, .10 + .3 * mon_), (.60, .45 + .4 * mon_)))); m = n.mix(m, g(e, 1.10), _nh(n, n.attr("sang_"), n.ramp(n.mix(n.mix(lon, vua, .5), nho, .4), (.38, .12), (.60, 1.)))); m = n.mix(m, g(e, 1.05), _nh(n, _xuoc(n, 1.7), .30 * mon_))
    sc = n.attr("sac_"); m = n.mix(m, n.mix(n.mix(m, (.55, .52, .50), 1., "MULTIPLY"), n.mix(m, (1.45, 1.42, 1.38), 1., "MULTIPLY"), sc), n.ramp(sc, (.0, 0), (.02, 1))); kk = n.math("MAXIMUM", _nh(n, q, .93), _nh(n, nt, .55 * nut)); m = n.mix(m, srgb("#0C0705"), kk); chi = n.attr("chi_"); m = n.mix(m, n.mix(srgb("#2B1F16"), srgb("#5C4734"), nho), _nh(n, chi, .85))
    r = n.mix(n.ramp(n.mix(vua, nho, .3), (.32, .62), (.68, .80)), .54, _nh(n, c, .7)); r = n.mix(r, .86, n.math("MAXIMUM", kk, chi)); m, r, mt = _phu(n, m, r, 0., q, 0., ban, None); return n.xong(m, r, mt, n.math("SUBTRACT", _cg(n, _nh(n, van, .22), _cg(n, _nh(n, vua, .40), _nh(n, nho, .12))), _nh(n, nt, .45 * nut)), k, .0012)


MAU_XANH = ("#14171A", "#363F44", "#656F74")
THEP_VOM, THEP_LA = dict(sang=.92, cu=.30, mo=.55), dict(sang=.88, cu=.34, mo=.5)
DA_BAO, DA_OP, DA_GANG, DA_MU = ("#130D09", "#35271E", "#735D49"), ("#19130E", "#41342A", "#7E6B58"), ("#140E0A", "#3A2B22", "#725B48"), ("#1E1611", "#57463A", "#93796A")          # nau hoi do: dai bao tay, tam op, gang, mu gang


# ================================================================== vom vai
LV = A3(*[[(.058, -.183, 1.318), (.098, -.184, 1.312), (.140, -.175, 1.312), (.180, -.157, 1.316), (.214, -.128, 1.325)],          # day thuy truoc
          [(.057, -.188, 1.378), (.099, -.190, 1.374), (.145, -.180, 1.374), (.190, -.157, 1.377), (.228, -.120, 1.384)],
          [(.066, -.176, 1.438), (.108, -.179, 1.440), (.156, -.168, 1.441), (.205, -.144, 1.434), (.246, -.108, 1.414)],
          [(.083, -.136, 1.487), (.128, -.140, 1.494), (.179, -.129, 1.496), (.231, -.106, 1.478), (.273, -.072, 1.434)],
          [(.101, -.070, 1.510), (.148, -.074, 1.522), (.201, -.068, 1.527), (.256, -.052, 1.499), (.299, -.026, 1.432)],
          [(.110, .010, 1.514), (.157, .012, 1.528), (.211, .014, 1.538), (.269, .018, 1.505), (.311, .024, 1.427)],          # dinh vai
          [(.104, .085, 1.503), (.151, .092, 1.517), (.206, .094, 1.519), (.262, .086, 1.486), (.303, .072, 1.418)],
          [(.099, .136, 1.462), (.145, .146, 1.470), (.198, .147, 1.468), (.249, .130, 1.443), (.290, .100, 1.399)],
          [(.097, .157, 1.402), (.140, .169, 1.405), (.190, .167, 1.403), (.236, .148, 1.392), (.272, .116, 1.374)],
          [(.100, .160, 1.342), (.138, .171, 1.342), (.182, .168, 1.342), (.222, .150, 1.340), (.252, .120, 1.336)]])
PH_ = LV.copy()          # vom PHAI: thuy truoc ngan va lui ra ngoai (tay kiem can cu dong, cho cho khoa ao choang va duoi khan truoc nguc phai nhu anh)
PH_[:4] = [[(.150, -.168, 1.372), (.172, -.160, 1.366), (.195, -.146, 1.364), (.218, -.128, 1.366), (.238, -.106, 1.370)], [(.146, -.172, 1.405), (.170, -.165, 1.402), (.195, -.151, 1.401), (.220, -.131, 1.402), (.242, -.106, 1.404)],
           [(.136, -.166, 1.445), (.165, -.160, 1.446), (.195, -.146, 1.445), (.225, -.124, 1.440), (.254, -.095, 1.422)], [(.108, -.132, 1.487), (.146, -.135, 1.493), (.188, -.124, 1.494), (.234, -.102, 1.477), (.276, -.068, 1.436)]]


def lam_mem(M):
    u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 33), indexing="ij"); X = spl2(M, u, v)
    for _ in range(14): X[1:-1] = .5 * X[1:-1] + .25 * (X[:-2] + X[2:]); X[:, 1:-1] = .5 * X[:, 1:-1] + .25 * (X[:, :-2] + X[:, 2:])
    return X
LV2 = dict(l=lam_mem(LV), r=lam_mem(PH_))


def S_vom(u, v, ben="l"):
    x, y = tron_goc(u * 2 - 1, v * 2 - 1, .93, np.where(v < .5, 2.35, 2.9)); return spl2(LV2[ben], (y + 1) / 2, (x + 1) / 2)


def w_vom(P):
    """Vom di theo xuong don; rieng mep ngoai cung (xa co) nhac nhe theo bap tay (toi da .48, gan bang la tren cung .53) de khi gio tay cac la khong dam xuyen vanh vom. Thuy sau (phia ngoai) cung nhac theo de tay vung ra sau khong day la giap thung vom. Thuy truoc va phia co giu nguyen theo xuong don."""
    w = .48 * ss(.01, .115, P[:, 0] - J[0]); w = w + .55 * ss(.03, .13, P[:, 1] - J[1]) * ss(-.05, .06, P[:, 0] - J[0]) * (1 - w / .7); return ["clavicle_l", "upperarm_l"], np.stack([1 - w, w], 1)


def vom_vai(ben):
    lo, hi = tao("vom_" + ben, lambda u, v: S_vom(u, v, ben), (deu_m(.50, .007, 270), deu_m(.24, .007, 140)), (np.r_[0, .016, .045, np.linspace(.09, .91, 18), .955, .984, 1], np.r_[0, .033, .08, np.linspace(.15, .85, 10), .92, .967, 1]), lambda X: X - (J + (-.03, 0, -.05)), (.24, .46), .0024, .007, .026)
    if hi: chi_tiet_vom(hi, ben)
    ghi("HH_vai_giap_" + ben, lo, hi, w_vom); return lo


# ================================================================== bon la giap bap tay
LA = [(-.008, .088, .0862, .0880, 106, .53), (.066, .113, .0715, .0834, 112, .71), (.093, .138, .0666, .0797, 114, .85), (.118, .163, .0637, .0764, 114, .95)]          # s tren, s duoi, ban kinh tren, duoi, nua goc om, phan theo upperarm


def S_la(i):
    s0, s1, r0, r1, g, _ = LA[i]
    def S(u, v):
        c = 2 * u - 1; q = c * RD(g); nghieng = .007 * np.sin(q); nhon = .0045 * (1 - np.minimum(np.abs(c) / .9, 1)) - .010 * ss(.72, 1., np.abs(c)); s = s0 + nghieng + (s1 - s0 + nhon) * v + (.008 * ss(.8, 1, np.abs(c)) * (1 - v)); r = r0 + (r1 - r0) * v ** .8 + .0014 * np.sin(np.pi * v) - (.0025 * (1 - ss(0, .40, v)) if i else 0)          # mep tren bi la tren che: thu vao de khi gio tay khong dam ra ngoai
        k = 1 + .05 * np.sin(q) ** 2; return J + a_ * s[..., None] + ((ra * np.cos(q)[..., None] + tr * np.sin(q)[..., None]) * (r * k)[..., None])
    return S


def la_vai():
    for i, L in enumerate(LA):
        W = 2 * RD(L[4]) * L[3]; hh = L[1] - L[0]; lo, hi = tao("la%d" % i, S_la(i), (deu_m(hh, .0045, 40 if i else 70), deu_m(W, .0045, 210)), (np.r_[0, .5, .90, 1] if i else np.r_[0, .35, .70, .94, 1], np.r_[0, .02, np.linspace(.085, .915, 16), .98, 1]), lambda X: X - X.mean((0, 1)) + ra * .05, (W, hh), .0020, .0048, .012)
        if hi: chi_tiet_la(hi, i)
        ghi("HH_la_vai_l", lo, hi, {"clavicle_l": 1 - L[5], "upperarm_l": L[5]})


# ================================================================== op khuyu
def S_khuyu(u, v):
    """Chom cau quanh khop khuyu; nua duoi (ve phia cang tay) xoe dan thanh vanh tru ban kinh R_VANH quanh truc cang tay, nen vien cuon luon nam NGOAI la duoi khuyu o moi do gap."""
    x, y = tron_goc(u * 2 - 1, v * 2 - 1, .95, 2.35); x = x * RD(104); y = y * RD(np.where(y > 0, 50, 60)); r = np.hypot(x, y) + 1e-9; k = np.sin(r) / r; d = ss(0, RD(30), y); R = .0635 + .0055 * np.clip(np.abs(y) / RD(60), 0, 1) ** 3 * (1 - d) + .0028 * np.exp(-(r / .55) ** 2) - .0075 * ss(RD(62), RD(104), np.abs(x)) * (1 - d); Q = (b_ * np.cos(r)[..., None] + lat * (x * k)[..., None] + doc * (y * k)[..., None] * 1.10) * R[..., None]
    t = Q @ f_; q = Q - f_ * t[..., None]; n = np.linalg.norm(q, axis=-1) + 1e-9; h = R_VANH + .0012 * ss(.030, .050, t); m = np.sqrt((n - h) ** 2 + .0030 ** 2); n2 = (n + h + m) / 2 - .0015; return E + b_ * .002 + f_ * t[..., None] + q * (1 + (n2 / n - 1) * d)[..., None]


R_VANH = .0588          # ban kinh vanh duoi op khuyu quanh truc cang tay (la duoi khuyu: toi da .0545 + vien cuon)
def S_canh(u, v):
    """Canh khuyu hinh vo so ben ngoai: goc hep o dinh ban le tren op, xoe tron ra phia truoc, mat phong, om theo khuyu; mep ngoai luon nhe theo cac song toa tu dinh."""
    x, y = tron_goc(u * 2 - 1, v * 2 - 1, 1., 1.95); w = .0190 + .0135 * ss(-.95, .25, x); z = .0250 - .0385 * (x + 1); g = y * w; f = 1 + .030 * np.cos(np.arctan2(g, .013 - z) * 9) * ss(-.2, .9, x); z = .013 + (z - .013) * f; g = g * f
    return E + b_ * z[..., None] + lat * (np.interp(z, [-.056, -.036, -.012, .008, .026], [.0585, .0615, .0632, .0636, .0621]) + .0052 * (1 - np.minimum(x * x + y * y, 1)))[..., None] + doc * (g - .0015)[..., None]


def S_la_khuyu(u, v):          # la nho ngay tren op khuyu, theo bap tay
    q = (2 * u - 1) * RD(108); s = LT - .073 + .032 * v + .010 * np.cos(q); r = .0604 - .0068 * v - .0012 * np.sin(np.pi * v); hb = don(b_ - a_ * (a_ @ b_)); hl = np.cross(a_, hb); hl = hl * np.sign(hl @ lat); return E + a_ * (s - LT)[..., None] + (hb * np.cos(q)[..., None] + hl * np.sin(q)[..., None]) * r[..., None]


VG = [(.010, .052, .0510, .0540, .016), (.040, .078, .0492, .0535, .006)]          # hai vong duoi khuyu: t tren, t duoi, ban kinh tren, duoi, phia truoc khoet xuong


def S_vong(i):
    t0, t1, r0, r1, kh = VG[i]
    def S(u, v): q = u * 2 * np.pi; t = t0 + kh * (.5 - .5 * np.cos(q)) * (1 - v) + (t1 - t0) * v + .004 * np.cos(q) * v; r = r0 + (r1 - r0) * v + .0015 * np.sin(np.pi * v); return E + f_ * t[..., None] + (fb * np.cos(q)[..., None] + lat * np.sin(q)[..., None]) * r[..., None]
    return S


def vong_kin(ten, S, nu, nv, cao_, day=.002, cuon=.0045):
    r = []
    for (a, b), th in (((nu, nv), True), (cao_, False)):
        if NAN and not th: r.append(None); continue
        v = (np.r_[0, .5, .9, 1] if nv == 4 else np.linspace(0, 1, nv)) if th else tham_mep(.045, cuon, b); u, v = np.meshgrid(np.linspace(0, 1, a, False), v); X = S(u, v); r.append(tam_giap(ten + ("_lo" if th else "_hi"), X, day, cuon, kin=True, thap=th, trong=.012 if th else None))
    return r


def khuyu():
    lo, hi = tao("khuyu", S_khuyu, (deu_m(.15, .0055, 110), deu_m(.24, .0055, 170)), (np.r_[0, .04, np.linspace(.13, .87, 9), .96, 1], np.r_[0, .025, np.linspace(.08, .92, 13), .975, 1]), lambda X: X - E, (.225, .148), .0022, .0055, .016)
    if hi: chi_tiet_khuyu(hi)
    ghi("HH_op_khuyu_l", lo, hi, {"upperarm_l": 1.})
    lo, hi = tao("canh", S_canh, (deu_m(.065, .004, 60), deu_m(.095, .004, 90)), (np.r_[0, .08, .27, .5, .73, .92, 1], np.r_[0, .05, .18, .34, .5, .66, .82, .95, 1]), lambda X: X * 0 + lat, (.085, .066), .0020, .0042, .010)
    if hi: chi_tiet_nho(hi, 3)
    ghi("HH_op_khuyu_l", lo, hi, {"upperarm_l": 1.})
    lo, hi = tao("lakhuyu", S_la_khuyu, (deu_m(.04, .004, 36), deu_m(.24, .004, 200)), (np.r_[0, .5, 1], np.linspace(0, 1, 17)), lambda X: X - E - a_ * -.05, (.24, .040), .0018, .004, .010)
    if hi: chi_tiet_nho(hi, 4)
    ghi("HH_op_khuyu_l", lo, hi, {"upperarm_l": 1.})
    for i in (0, 1):
        lo, hi = vong_kin("vongk%d" % i, S_vong(i), 24, 4, (300, 40))
        if hi: chi_tiet_nho(hi, 5 + i)
        ghi("HH_op_khuyu_l", lo, hi, {"lowerarm_l": 1.})


# ================================================================== tay ao dem va vai xanh quan
def ong_quanh(T0, d, e1, e2, s, r, n, day_=None):
    """Vong ong: s (m,) doc truc, r (m,) hoac (m, n) ban kinh -> X (m, n, 3), goc q."""
    q = np.linspace(0, 2 * np.pi, n, False); r = np.asarray(r, float); r = r[:, None].repeat(n, 1) if r.ndim == 1 else r; s = np.asarray(s, float); s = s[:, None].repeat(n, 1) if s.ndim == 1 else s
    return T0 + d * s[..., None] + (e1 * np.cos(q)[None, :, None] + e2 * np.sin(q)[None, :, None]) * r[..., None], q


def r_tren(s): return np.interp(s, [-.060, -.045, -.02, .03, .10, .17, .20, .23, LT, LT + .025, LT + .042, LT + .050], [.012, .042, .062, .068, .0635, .0592, .0548, .0482, .0502, .0445, .0270, .008])
def r_duoi(t): return np.interp(t, [-.0495, -.042, -.026, 0, .03, .07, .10], [.008, .026, .0430, .0490, .0482, .0465, .0450])


def w_tay_ao(P):
    s = (P - J) @ a_; w = ss(-.055, .055, s); return ["clavicle_l", "upperarm_l"], np.stack([1 - w, w], 1)


def tay_ao():
    s = np.array([-.058, -.045, -.022, .02, .07, .12, .155, .190, .215, .240, .262, LT, LT + .018, LT + .034, LT + .046]); X, _ = ong_quanh(J, a_, ra, tr, s, r_tren(s), 16); lo = vo("ao1_lo", X); hi = None
    if not NAN: hi = cao_tay_ao(1)
    ghi("HH_tay_ao_l", lo, hi, w_tay_ao); t = np.array([-.046, -.034, -.018, 0, .022, .05, .085]); X, _ = ong_quanh(E, f_, fb, lat, t, r_duoi(t), 16); lo = vo("ao2_lo", X); hi = None
    if not NAN: hi = cao_tay_ao(2)
    ghi("HH_tay_ao_l", lo, hi, {"lowerarm_l": 1.})


XA = (.128, .222)          # bang vai xanh: tu s, toi s (mep duoi that: gau_xanh)
_hb = don(b_ - a_ * (a_ @ b_)); QH = np.arctan2(_hb @ tr, _hb @ ra); SX, Q0 = 8, -.39          # QH: goc cua mom khuyu quanh bap tay; SX: so mui luon o mep duoi; Q0: goc huong ra ngoai suon khi dung (cho dat nep chu U)
lech_goc = lambda q, q0: (np.asarray(q) - q0 + np.pi) % (2 * np.pi) - np.pi
co_la = lambda q: ss(RD(122), RD(96), np.abs(lech_goc(q, QH)))          # 1 = cho co la khuyu nam duoi vai
pha_luon = lambda q: SX / 2 * lech_goc(q, Q0) + np.pi / 2 + .30 * np.sin(q - Q0)          # mui luon: |sin| = 1 o giua mui, 0 o khe giua hai mui
def r_xanh(s, q): k = co_la(q); return k * np.interp(s, [.128, .165, .190, .204, .222], [.0622, .0630, .0628, .0642, .0644]) + (1 - k) * (r_tren(s) + np.interp(s, [.17, .222], [.0050, .0030]))
def gau_xanh(q):
    """Mep duoi vai: vat ngoai, phu len bo tren la khuyu, luon thanh tung mui tron nhu anh ben hong; phia trong tay (khong co la) dai hon."""
    k = co_la(q); return k * (.2116 + .009 * np.cos(lech_goc(q, QH))) + (1 - k) * .2225 + .0030 * (np.abs(np.sin(pha_luon(q))) ** .65 - .62) * np.exp(-(lech_goc(q, Q0) / 1.0) ** 4) + .0012 * np.sin(q * 3 + 1)


def bang_xanh():
    n = 48; q = np.linspace(0, 2 * np.pi, n, False); g = gau_xanh(q) + .0010 * np.sin(np.arange(n) * 2.7); X = []; vong = lambda s, r: J + a_ * s[:, None] + (ra * np.cos(q)[:, None] + tr * np.sin(q)[:, None]) * r[:, None]
    for k in (0, .30, .52, .70, .87, 1): s = XA[0] + (g - XA[0]) * k; r = r_xanh(s, q) + .0010; X.append(vong(s, r))
    s = g - .0020; X.append(vong(s, r_xanh(s, q) - .0042)); lo = vo("xanh_lo", np.stack(X), nap=False); hi = None
    if not NAN: hi = cao_xanh()
    ghi("HH_bang_xanh_l", lo, hi, {"upperarm_l": 1.})


# ================================================================== bao tay da
BT = (.066, .2475); NB = 7
def r_bao(t): return np.interp(t, [.06, .10, .16, .22, .25], [.0585, .0565, .0505, .0450, .0440])
def bao(t, q, dem=True):
    """Ban kinh bao tay tai t (met doc cang), goc q: 7 dai da de len nhau, mep duoi moi dai venh ra."""
    x = (t - BT[0] + .0055 * np.cos(q - 1.2) * np.sin(np.pi * np.clip((t - BT[0]) / (BT[1] - BT[0]), 0, 1))) / (BT[1] - BT[0]) * NB; i = np.floor(x).clip(0, NB - 1); z = (x - i).clip(0, 1); h = .0004 + (.0031 * np.sqrt(np.maximum(1 - (1 - np.minimum(z / .62, 1)) ** 2, 0)) + .0014 * np.exp(-((z - .80) / .110) ** 2)) * np.sqrt(np.maximum(1 - (np.maximum(z - .86, 0) / .14) ** 2, 0)) - .0011 * np.exp(-(z / .055) ** 2) * (i > 0); return r_bao(t) + h * (1 + .15 * np.sin(i * 4.1)), i, z



def bao_tay():
    n = 24; q = np.linspace(0, 2 * np.pi, n, False); X = []; L = BT[1] - BT[0]; lech = lambda t: .0055 * np.cos(q - 1.2) * np.sin(np.pi * np.clip((t - BT[0]) / L, 0, 1)); P = lambda t, r: E + f_ * t[:, None] + (fb * np.cos(q)[:, None] + lat * np.sin(q)[:, None]) * r[:, None]; o1 = np.ones(n)
    X.append(P(o1 * (BT[0] + .012), o1 * (r_bao(BT[0]) - .0050))); X.append(P(o1 * BT[0], o1 * (r_bao(BT[0]) - .0030)))
    for i in range(NB):
        for z in (.02, .52, .85): t = BT[0] + (i + z) / NB * L; t = t - lech(t); X.append(P(t, bao(t, q)[0]))
    X.append(P(o1 * BT[1], o1 * r_bao(BT[1]) + .0010)); X.append(P(o1 * (BT[1] - .012), o1 * (r_bao(BT[1]) - .0045))); X.append(P(o1 * (BT[1] - .024), o1 * .012)); lo = vo("bao_lo", np.stack(X)); hi = None
    if not NAN: hi = cao_bao()
    ghi("HH_bao_tay_l", lo, hi, {"lowerarm_l": 1.}); lo = vo("co_lo", co_gang(CO_T, 24)); hi = None
    if not NAN: hi = cao_co()
    ghi("HH_bao_tay_l", lo, hi, {"lowerarm_l": 1.})


# co gang da tho ra khoi bao tay, theo cang tay: moi om sat cau co tay cua gang (ban kinh RCO quanh khop co tay) nen co tay be kieu nao cung khong ho lo den; ben trong co vach da
RCO = .0385; CO_T = np.array([(-.036, .0385), (-.024, .0398), (-.0135, .0402), (-.0085, .0392), (-.0072, .0372), (-.0100, .0335), (-.0140, .0180)])          # (x tinh tu khop co tay, ban kinh)
def co_gang(TR, n): q = np.linspace(0, 2 * np.pi, n, False); x, r = TR[:, :1] + LC, TR[:, 1:]; r = r * (1 + .012 * np.sin(2 * q + 1)[None]); return E + f_ * (x + 0 * r)[..., None] + (fb * np.cos(q)[None, :, None] + lat * np.sin(q)[None, :, None]) * r[..., None]


# tam op cung ben ngoai cang tay phai: huong co dinh o the goc (tay phai, roi soi sang trai), khong doi theo the "mau"
_w = V(-.85876, .60579, -.02103); _w = _w * (-1, 1, 1); no = don(_w - f_ * (_w @ f_)); ng = np.cross(f_, no)
def S_op(u, v):
    x = 2 * u - 1; t = .046 + .200 * v; g = RD(38 - 4 * v); r = r_bao(t) + .0062 + .0125 * (1 - v) ** 3.2 + .0025 * v ** 6 - .0020 * np.abs(x) ** 3; t = t - .010 * (1 - v) ** 3 * (1 - x * x) * -1 + .0035 * x * (1 - v); q = x * g; return E + f_ * t[..., None] + (no * np.cos(q)[..., None] + ng * np.sin(q)[..., None]) * r[..., None]


def tam_op():
    lo, hi = tao("op", S_op, (deu_m(.20, .0045, 150), deu_m(.09, .0045, 70)), (np.r_[0, .022, .12, .30, .52, .76, .975, 1], np.r_[0, .05, .27, .5, .73, .95, 1]), lambda X: X * 0 + no, (.076, .20), .0032, .0045, .018)
    if hi: chi_tiet_op(hi)
    ghi("HH_tam_op_r", lo, hi, {"lowerarm_l": 1.})


# ================================================================== gang da nam ngon
TL = TAY["l"]; hx = TL["h"]; hy = don(TL["t"] - hx * (TL["t"] @ hx)); hz = np.cross(hx, hy); hz = hz * np.sign(hz @ TL["q"]); MT = np.stack([hx, hy, hz])          # khung ban tay: x doc ban tay, y ut -> tro, z phia long
vao = lambda P: (np.asarray(P, float) - H) @ MT.T
ra_ = lambda Q: H + np.asarray(Q, float) @ MT
NG = {}
for k in NGON + ("thumb",):
    q = [GOC["%s_%02d_l" % (k, i)] for i in (1, 2, 3)]; q.append(q[2] + (q[2] - q[1]) * (1.02 if k != "thumb" else .82)); NG[k] = np.array(q)
# day tung ngon: ban kinh tai (khop 1, khop 2, khop 3, dau) va do lech ve phia mu tay (xuong trong THE di qua gan giua can kiem nen thit gang phai lech ra ngoai)
BK = dict(index=(.0128, .0119, .0109, .0100), middle=(.0130, .0121, .0111, .0102), ring=(.0126, .0117, .0107, .0098), pinky=(.0114, .0107, .0098, .0090), thumb=(.0178, .0142, .0128, .0112))
LE = dict(index=(.0015, .0050, .0060, .0050), middle=(.0015, .0055, .0070, .0060), ring=(.0015, .0055, .0070, .0060), pinky=(.0010, .0045, .0060, .0050), thumb=(0, 0, 0, 0))


# CN: do lech them ve phia mu tay (m, tai khop 1, 2, 3, dau) va phan CUON ma thit gang nhan tu tung dot xuong (01, 02, 03) cho tay phai / trai. Xuong ngon trong THE nam chat hon can kiem 35 mm va quai khien nen neu theo tron thi dau ngon
# giua, ap ut chui het vao can; so duoi day giai bang toi uu (truc ngon cach truc can = ban kinh can + ban kinh ngon - 2 mm, cac ngon ke nhau khong long, khong ho). The goc khong doi.
CN = dict(index=((.0030, .0060, .0055, .0035), (1., 1., 1.), (.97, 1., .95)), middle=((.0025, .0045, .0045, .0045), (1., 1., 1.), (1., .92, .50)), ring=((0, -.0010, -.0038, .0044), (1., 1., 1.), (.97, .86, .50)), pinky=((0, -.0008, -.0038, -.0040), (1., 1., 1.), (.88, .95, .90)))          # tay phai: thit theo tron xuong, goc tung ngon da giai rieng o khung.NAM_KIEM


_d = don(NG["thumb"][2] - NG["thumb"][1]); _u = don(hz * .75 + (GOC["pinky_01_l"] - GOC["index_01_l"]) * 6); NC = np.cross(_d, don(_u - _d * (_u @ _d))); LN = np.array([0, .003, .011, .018])          # ngon cai: thit cong ve phia ngon tro (trong THE xuong ngon cai chia ra ngoai nam tay)


def huong_ngon(k):
    q = NG[k]; d = nm(np.diff(q, axis=0)); D = np.stack([d[0], nm(d[0] + d[1]), nm(d[1] + d[2]), d[2]]); z = hz if k != "thumb" else don(hz * .75 + (GOC["pinky_01_l"] - GOC["index_01_l"]) * 6); return d, D, nm(-z + D * (D @ z)[:, None])          # doan, tiep tuyen tai khop, huong mu ngon


def tam_ngon(k, x):
    """Truc thit cua ngon k tai x (met tinh tu khop 1): diem, tiep tuyen, huong mu, ban kinh."""
    q = NG[k]; d, D, U = huong_ngon(k); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; x = np.asarray(x, float); C = q + U * np.array(LE[k])[:, None] + (NC * LN[:, None] if k == "thumb" else 0); g = lambda A: np.stack([np.interp(x, L, A[:, i]) for i in range(3)], 1)
    n = 200; t = np.linspace(0, L[-1], n); P = np.stack([np.interp(t, L, C[:, i]) for i in range(3)], 1); P = _mem(P, 60); ngoai = lambda a, b, c: np.where(x[:, None] < 0, a, np.where(x[:, None] > L[-1], b, c)); Pm = np.stack([np.interp(x, t, P[:, i]) for i in range(3)], 1); Pm = Pm + ngoai(d[0] * x[:, None], d[2] * (x - L[-1])[:, None], 0 * Pm) + (g(U) * (np.interp(x, L, CN[k][0]) * ss(-.004, .014, x))[:, None] if k in CN else 0); return Pm, nm(g(D)), nm(g(U)), np.interp(x, L, BK[k]), L


def ong_ngon(k, xs, n, no_=0.):
    """X (m, n, 3) cua ngon tai cac tram xs; cuoi cung tron dan. Goc 0 = mu ngon."""
    P, T, U, r, L = tam_ngon(k, xs); e = L[-1] + .0045; rr = np.minimum(r, np.sqrt(np.maximum(r[-1] ** 2 - np.maximum(xs - (e - r[-1]), 0) ** 2, 1e-8))); U = nm(U - T * (U * T).sum(1)[:, None]); B = np.cross(T, U); q = np.linspace(0, 2 * np.pi, n, False); w = 1.03; return P[:, None] + (U[:, None] * (np.cos(q)[None] * rr[:, None])[..., None] + B[:, None] * (np.sin(q)[None] * rr[:, None] * w)[..., None]) * (1 + no_)


XK = {k: vao(NG[k][0]) for k in NGON}; _y = np.array([XK[k][1] for k in ("pinky", "ring", "middle", "index")]); _x = np.array([XK[k][0] for k in ("pinky", "ring", "middle", "index")]); _z = np.array([XK[k][2] for k in ("pinky", "ring", "middle", "index")]); X0 = .092
BANT = np.array([          # x, tam y, nua rong, day phia mu, day phia long. x < 0 = chom cau ban kinh RCO quanh khop co tay: xoay trong moi cua co_gang ma khong ho
    (-.0376, 0, .0082, .0082, .0082), (-.0320, 0, .0214, .0214, .0214), (-.0235, 0, .0305, .0305, .0305), (-.0135, 0, .0361, .0361, .0361), (-.0050, 0, .0382, .0378, .0380), (.0010, 0, .0375, .0355, .0365), (.0080, .001, .0357, .0300, .0320), (.022, .004, .0370, .0228, .0262), (.044, .0085, .0415, .0183, .0218), (.066, .0110, .0450, .0168, .0180), (.084, .0115, .0470, .0160, .0160), (.0945, .0115, .0455, .0135, .0130), (.1005, .0115, .0400, .0080, .0080)])


def noi_mep(P, mep=-.008, giua=.050, h0=-.080, h1=-.025, dem=.011):
    """Noi canh ban tay phia ngon ut cho boc lay khop ngon ut (khong noi thi khop nam ngoai ban tay ca 2 cm, nhin nhu ngon ut khong thuoc ban tay), va don them mieng thit o goc ngon ut phia long ban tay cho sat can kiem.
    mep: vi tri canh ban tay so voi tam khop, giua: tu day tro ra moi noi, h0..h1: noi dan tu co tay toi khop, dem: mieng thit day bao nhieu."""
    T = TAY["l"]; h = don(T["h"]); t = don(T["t"] - h * (T["t"] @ h)); q = np.cross(h, t); q = q if q @ T["q"] > 0 else -q; Q = P - GOC["pinky_01_l"]; k = np.clip((giua - Q @ t) / (giua - .007), 0, None)
    P = P - t * ((.007 - mep) * ss(h0, h1, Q @ h) * np.where(k < 1, k ** 1.5, k))[..., None]; Q = P - GOC["pinky_01_l"]; return P + q * (dem * np.exp(-((Q @ h + .002) / .016) ** 2 - ((Q @ t - .004) / .026) ** 2) * ss(-.002, .008, Q @ q))[..., None]


def ban_tay(x, n, no_=0.):
    """Ban tay (khong ngon) dang ong det tu cua gang toi goc ngon: X (m, n, 3), goc 0 = mu tay."""
    B = np.stack([np.interp(x, BANT[:, 0], BANT[:, i]) if len(x) < 30 else spline_deu(x, BANT[:, 0], BANT[:, i]) for i in range(1, 5)], 1); q = np.linspace(0, 2 * np.pi, n, False); c, s = np.cos(q), np.sin(q); p = 2 + 1.0 * ss(.0, .05, x)[:, None]; F = (np.abs(c)[None] ** p + np.abs(s)[None] ** p) ** (-1 / p)
    y = B[:, :1] + B[:, 1:2] * s[None] * F * (1 + no_); z = -np.where(c > 0, B[:, 2:3], B[:, 3:4]) * c[None] * F * (1 + no_); w = ss(.01, .09, x)[:, None]; xx = x[:, None] + (np.interp(y, _y, _x) - X0) * w; z = z + np.interp(y, _y, _z) * w; return noi_mep(ra_(np.stack([np.broadcast_to(xx, y.shape), y, z], -1)))


def spline_deu(x, X, Y): o = np.interp(np.linspace(X[0], X[-1], 400), X, Y); o = _mem(o, 40); return np.interp(x, np.linspace(X[0], X[-1], 400), o)


def w_ngon(k, P, ben="l"):
    """Trong so cho dinh thuoc ngon k: ban tay -> 01 -> 02 -> 03, chuyen trong +-h quanh mat phan giac cua khop."""
    q = NG[k]; d, D, U = huong_ngon(k); w = [ss(-h, h, (P - q[i]) @ D[i]) for i, h in enumerate((.0110, .0065, .0055))]
    if k == "thumb": w[0] = ss(-.022, .012, (P - q[0]) @ D[0])
    else: w = [a * c for a, c in zip(w, CN[k][1 if ben == "r" else 2])]
    return ["hand_l"] + ["%s_%02d_l" % (k, i) for i in (1, 2, 3)], np.stack([1 - w[0], w[0] * (1 - w[1]), w[0] * w[1] * (1 - w[2]), w[0] * w[1] * w[2]], 1)


def w_ban_tay(P, ben="l"):
    """Ban tay: theo hand_l, sat goc ngon thi theo dot 1 cua ngon gan nhat."""
    y = vao(P)[:, 1]; T = ("pinky", "ring", "middle", "index"); A = np.array([1 - ss(-.0, .013, np.abs(y - XK[k][1])) if 0 else np.exp(-((y - XK[k][1]) / .0085) ** 2) for k in T]).T + 1e-6; A /= A.sum(1, keepdims=True); W = np.stack([ss(-.0110, .0110, (P - NG[k][0]) @ huong_ngon(k)[1][0]) * CN[k][1 if ben == "r" else 2][0] for k in T], 1) * A; return ["hand_l"] + [k + "_01_l" for k in T], np.c_[1 - W.sum(1), W]


def thu_goc(X, k):
    """Thu hai vong goc cua ong ngon vao long ban tay: ngon gap 80 do quanh can kiem thi goc ngon khong loi ra nhu bi cat ."""
    X = X.copy()
    for i, (f, dich) in enumerate(GOC_NGON.get(k, GOC_NGON["khac"])): c = X[i].mean(0); X[i] = c + (X[i] - c) * f + ra_(np.array([0, dich, 0])) - ra_(np.zeros(3))
    return X
GOC_NGON = dict(khac=((.55, 0), (.93, 0)))


def gang():
    lo, w = [vo("bant_lo", ban_tay(np.array([-.0376, -.0320, -.0235, -.0135, -.0050, .0010, .0080, .022, .044, .066, .084, .0945, .1005]), 24))], [w_ban_tay]
    for k in NG:
        L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(NG[k], axis=0), axis=1))]; e = L[-1] + .0045; r = BK[k][3]
        xs = np.r_[-.016 if k != "thumb" else -.012, -.007, 0, .007, L[1] * .5, L[1] - .0075, L[1] - .0025, L[1] + .0025, L[1] + .0075, (L[1] + L[2]) / 2 if k in ("middle", "ring", "thumb") else [], L[2] - .0060, L[2], L[2] + .0060, e - r, e - r * .5, e - r * .12]; X = thu_goc(ong_ngon(k, np.asarray(xs, float), 12), k); lo.append(vo("ng_%s_lo" % k, X)); w.append(lambda P, ben="l", k=k: w_ngon(k, P, ben))
    ghi("HH_gang_l", lo, None if NAN else cao_gang(), w)


# ================================================================== chi tiet ban cao
def cach(P, C):
    """Khoang cach tu P (n, 3) toi tap diem C (k, 3)."""
    return np.concatenate([np.sqrt(((P[i:i + 4000, None] - C[None]) ** 2).sum(-1).min(1)) for i in range(0, len(P), 4000)])
VL = {}
def vl(ten, ham):
    if ten not in VL: VL[ten] = ham(ten)
    return VL[ten]
gan = lambda o, m: o.data.materials.append(m)


def chi_tiet_vom(o, ben):
    P, N = verts(o), normals(o); d = D_[o.name]; w = np.linspace(0, 1, 160); C = S_vom(np.zeros(160), w, ben); dn = cach(P, C); S = lambda u, v: S_vom(np.array([float(u)]), np.array([float(v)]), ben)[0]; L = ben == "l"; s0 = 0 if L else 40
    h = .0015 * (1 - ss(.0265, .0285, dn)) - .0007 * np.exp(-((dn - .0292) / .0011) ** 2)          # gan vien chong phia co nhu anh sau lung
    T = [S(.60, .17), S(.62, .74), S(.34, .55), S(.30, .90)] if L else [S(.45, .24), S(.72, .80), S(.40, .63), S(.70, .45)]; mo_, bu_ = mop(P, N, seed=3 + s0, tam=np.array(T), r=(.013, .024)), bua(P, 30, s0); lom_ = (.9 * np.maximum(-mo_, 0) + .30 * np.maximum(-bu_, 0)).clip(0, 1); h = h + mo_ * .0012 + bu_ * .00016 + .0005 * fbm(P, 7, 1, seed=s0)
    K = [(S(.42, .80), S(.56, .73)), (S(.70, .15), S(.50, .24)), (S(.38, .55), S(.44, .42)), (S(.78, .60), S(.70, .70))] if L else [(S(.30, .76), S(.44, .86)), (S(.36, .12), S(.58, .20)), (S(.62, .66), S(.80, .73)), (S(.72, .38), S(.60, .33)), (S(.50, .56), S(.40, .50))]
    c, sg = vet_chem(P, N, nhat=K, rong=.00085, seed=5 + s0); D = np.array([S(.075, x) for x in (.16, .33, .5, .67, .84)]); h = h + c * .0006 + dinh(P, D, .0036) * .0017; khac(o, h); paint(o, "sang_", sg * .42)
    gi_tay(o, d, D, (0, 0, -1), .0060, .0065, .85, s0 + 2, np.array([S(u, v) for u, v in ((((.18, .985), (.33, .99), (.60, .99), (.10, .02), (.22, .015), (.80, .985), (.985, .62), (.985, .35)) if L else ((.22, .985), (.40, .99), (.66, .99), (.14, .02), (.84, .985), (.985, .55), (.985, .30))) + (((.08, .28), (.08, .62)) if L else ((.08, .42), (.08, .74))))]), (.016, .046), .0036, [(S(u, v), r_, m) for u, v, r_, m in ((.40, .24, .013, .80), (.63, .28, .011, .75), (.28, .11, .010, .75), (.55, .52, .013, .55), (.36, .82, .014, .70), (.70, .74, .012, .65))] if L else [(S(u, v), r_, m) for u, v, r_, m in ((.46, .18, .011, .75), (.68, .36, .012, .70), (.62, .62, .013, .60), (.36, .80, .014, .75), (.66, .88, .011, .65))]); paint(o, "toi_", (.80 * np.exp(-(np.maximum(d - .004, 0) / .013) ** 1.2) * (d > .0035) + .45 * np.exp(-((dn - .034) / .008) ** 2)).clip(0, 1)); vet = lambda T_, w: np.max([k * np.exp(-(np.linalg.norm((P + .55 * r_ * np.stack([fbm(P, .8 / r_, 3, seed=s0 + j + 50) for j in (1, 2, 3)], 1)) - S(*c), axis=1) / r_) ** 2) for c, r_, k in T_], 0) * w
    paint(o, "lo_", vet([((.56, .34), .046, 1.), ((.70, .52), .046, .30), ((.42, .20), .030, .55), ((.52, .76), .044, .8)], .78)); paint(o, "nau_", np.maximum(vet([((.50, .20), .030, 1.), ((.68, .14), .024, .9), ((.34, .10), .022, .8), ((.60, .30), .018, .7), ((.44, .86), .030, .9), ((.74, .66), .024, .8), ((.30, .40), .026, .7)] if L else [((.52, .28), .026, 1.), ((.36, .20), .022, .8), ((.70, .60), .028, .9), ((.50, .84), .032, 1.), ((.30, .74), .024, .8)], .85), lom_)); ve_mau(o, [S(.44, .20), S(.62, .14), S(.33, .27), S(.56, .33), S(.24, .13), S(.74, .24)] if L else [S(.55, .22), S(.40, .15), S(.66, .34)], [.0050, .0046, .0034, .0038, .0030, .0028] if L else [.0044, .0032, .0028], seed=s0); mon(o, them=.55 * np.exp(-((dn - .0290) / .0016) ** 2)); gan(o, vl("ThepVom", lambda t: thep_tay(t, **THEP_VOM)))


def chi_tiet_la(o, i):
    P, N = verts(o), normals(o); d = D_[o.name]; q_ = np.arctan2((P - J) @ tr, (P - J) @ ra); paint(o, "lo_", .32 * np.maximum(np.exp(-(lech_goc(q_, .55 + .1 * i) / .42) ** 2), .8 * np.exp(-(lech_goc(q_, -1.15 - .08 * i) / .36) ** 2))); S = S_la(i); s1 = lambda u, v: S(np.array([float(u)]), np.array([float(v)]))[0]; D = np.array([s1(u, v) for u in (.055, .945) for v in ((.42, .74) if i else (.62, .80))]); q = np.arctan2((P - J) @ tr, (P - J) @ ra); s = (P - J) @ a_
    mo_, bu_ = mop(P, N, 4, (.010, .022), seed=11 + i), bua(P, 36, i); h = mo_ * .0011 + bu_ * .00016 + .0003 * fbm(P, 12, 1, seed=i) + dinh(P, D, .0034) * .0016; c, sg = vet_chem(P, N, 3, (.02, .05), .0008, seed=21 + i); khac(o, h + c * .0005); paint(o, "sang_", sg * .4); b = LA[i - 1][1] + .007 * np.sin(q) if i else .056; R_ = np.random.default_rng(70 + i); uv = [(x, (.47 if i else .60) if R_.random() < .7 else .97) for x in R_.uniform(.10, .90, 9)]; gi_tay(o, d, D, a_, .0045, .0055, .85, 30 + i, np.array([s1(*x) for x in uv]), (.010, .024), .0030, [(s1(x, .78), .008, .65) for x in R_.uniform(.14, .86, 2)]); paint(o, "nau_", (.9 * np.maximum(-mo_, 0) + .30 * np.maximum(-bu_, 0) + .55 * ss(.05, .55, fbm(P, 20, 4, seed=80 + i)) * ss(LA[i][1] + .01, LA[i][1] - .022, s)).clip(0, 1)); paint(o, "toi_", np.maximum(1 - ss(b, b + .013, s), .55 * np.exp(-(np.maximum(d - .004, 0) / .007) ** 1.2) * (d > .0035))); mon(o, them=.62 * (1 - ss(b - .001, b + .0070, s))); gan(o, vl("ThepLa", lambda t: thep_tay(t, **THEP_LA)))


def chi_tiet_khuyu(o):
    P, N = verts(o), normals(o); d = D_[o.name]; Q = P - E; x, y = Q @ lat, Q @ doc; T = E + np.array([b_ * .06 + lat * .012 + doc * .022, b_ * .05 - lat * .035 - doc * .012]); c, sg = vet_chem(P, N, nhat=[(E + b_ * .062 - lat * .02 - doc * .01, E + b_ * .062 + lat * .01 + doc * .012), (E + b_ * .05 + lat * .035 - doc * .02, E + b_ * .05 + lat * .040 + doc * .012), (E + b_ * .055 - doc * .035, E + b_ * .06 - lat * .012 - doc * .02)], rong=.0008)
    mo_, bu_ = mop(P, N, seed=8, tam=T, r=(.014, .022)), bua(P, 34, 4); khac(o, mo_ * .0011 + bu_ * .00016 + .0003 * fbm(P, 10, 1, seed=4) + c * .0005 - .0006 * np.exp(-((d - .0125) / .0010) ** 2)); paint(o, "sang_", sg * .40); sk = lambda u, v: S_khuyu(np.array([float(u)]), np.array([float(v)]))[0]; gi_tay(o, d, None, doc, .0055, .006, .85, 44, np.array([sk(*x) for x in ((.24, .03), (.40, .02), (.52, .02), (.71, .03), (.84, .06), (.33, .93), (.62, .94))]), (.012, .032), .0034, [(sk(.36, .36), .011, .65), (sk(.62, .62), .012, .6), (sk(.50, .14), .009, .6)]); paint(o, "nau_", (.9 * np.maximum(-mo_, 0) + .30 * np.maximum(-bu_, 0) + .75 * ss(.10, .60, fbm(P, 17, 4, seed=47))).clip(0, 1)); paint(o, "toi_", .80 * np.exp(-(np.maximum(d - .004, 0) / .011) ** 1.2) * (d > .0035)); mon(o); gan(o, vl("ThepVom", lambda t: thep_tay(t, **THEP_VOM)))


def chi_tiet_nho(o, seed):
    P, N = verts(o), normals(o); d = D_.get(o.name); t = (P - E) @ f_
    if d is None: d = np.minimum(np.abs(t - VG[seed - 5][0]), np.abs(t - VG[seed - 5][1]))
    song = 0 * d; kh_ = song; mo_ = mop(P, N, 2, (.008, .018), seed=seed)
    if seed == 3:          # canh khuyu: bay song toa hinh quat tu dinh ban le
        x, y = .013 - (P - E) @ b_, (P - E) @ doc + .0015; g = np.arctan2(y, x); r = np.hypot(x, y); w = ss(.011, .026, r) * ss(.0045, .0085, d); song = np.cos(g * 9) * w; kh_ = np.exp(-((np.cos(g * 9) + 1) / .30) ** 2) * w
    khac(o, mo_ * .0008 + bua(P, 40, seed) * .00012 + .0003 * fbm(P, 14, 1, seed=seed) + .0009 * song); gi_tay(o, d, None if seed != 3 else [E + b_ * .013 + lat * .0660], a_ if seed == 4 else f_, .0050, .0055, .90, seed); paint(o, "nau_", (.8 * np.maximum(-mo_, 0) + (.6 if seed != 3 else 1.2) * ss(.05, .55, fbm(P, 22, 4, seed=90 + seed) + (.25 if seed == 3 else 0))).clip(0, 1)); paint(o, "toi_", .50 * kh_ + (.60 if seed != 3 else .80) * np.exp(-(np.maximum(d - .003, 0) / .006) ** 1.2) * (d > .0028)); mon(o, them=.5 * (1 - ss(.046, .057, t)) if seed == 6 else .22 * kh_ if seed == 3 else (.5 * ss(LT - .050, LT - .041, (P - J) @ a_ - .010 * ((P - E) @ b_ / .06)) if seed == 4 else None)); gan(o, vl("ThepLa", lambda t: thep_tay(t, **THEP_LA)))


def cao_tay_ao(k):
    if k == 1: s = np.r_[np.linspace(-.058, .0, 40), np.linspace(.0, LT + .046, 330)[1:]]; X, q = ong_quanh(J, a_, ra, tr, s, r_tren(s), 220)
    else: s = np.linspace(-.046, .092, 170); X, q = ong_quanh(E, f_, fb, lat, s, r_duoi(s), 220)
    o = vo("ao%d_hi" % k, X); n = X.shape[0] * X.shape[1]; A = np.tile(q, X.shape[0]); Sg = np.repeat(s, 220); ex = len(o.data.vertices) - n; dem = lambda x, v=0.: np.r_[x, np.full(ex, v)]
    if k == 1:          # phan tren: mui bong cuon ngang; gan khuyu: nep don
        t = Sg / .0235 + .10 * np.sin(A * 2 + 1) + .06 * np.sin(A * 5); f = t % 1; g = np.sin(np.pi * f) ** .55; m = 1 - ss(.215, .245, Sg); khe = np.exp(-(np.minimum(f, 1 - f) * .0235 / .0016) ** 2) * m; _, chi = khau(np.minimum(f, 1 - f) * .0235, A * .058, .0060, .6, .0009); nn = nep_ep(((Sg - .205) / .105).clip(0, 1), 5, 2, A); h = (g - .6) * .0030 * m + .0022 * nn
        h = h + .0006 * perlin(np.stack([np.cos(A) * 9, np.sin(A) * 9, Sg * 90], 1)) * m
    else: nn = nep_ep(((Sg + .035) / .12).clip(0, 1), 6, 5, A); h = .0022 * nn; khe = chi = 0 * h
    deform(o, lambda P, N: P + N * dem(h)[:, None]); paint(o, "khe_", dem(khe * .85)); paint(o, "chi_", dem(chi * (khe > .2) * .8)); ve_nep(o, dem((h / .0026).clip(-1.3, 1)))
    bong_ = (.80 * (1 - ss(LA[3][1] - .004, LA[3][1] + .012, Sg)) if k == 1 else 0 * Sg); mon(o, them=dem(np.maximum(bong_, .7 * ss(XA[1] + .012, XA[1] - .002, Sg) if k == 1 else .4 + bong_))); gan(o, vl("VaiAo", lambda t: vai_chan(t, sang=.80))); return o


def cao_xanh():
    """Mat ngoai: mot nep chu U treo tu hai diem duoi la giap (nhu anh ben hong). Mat truoc va trong: vai quan bon vong dep xoan nhe, mep duoi moi vong de len vong sau (nhu anh truoc). Mep duoi gan thang, om tay."""
    n, m = 380, 220; q = np.linspace(0, 2 * np.pi, n, False); k = np.linspace(0, 1, m)[:, None]; g = gau_xanh(q) + .0060; s = XA[0] + (g - XA[0]) * k; r = r_xanh(s, q); A = np.broadcast_to(q, s.shape); vq = np.stack([np.cos(A), np.sin(A)], -1)
    Aw = lech_goc(A, Q0); y = (s - .164) / .047; w = perlin(np.concatenate([vq * 1.6, s[..., None] * 22], -1)); f = y + .60 * (np.abs(Aw) / .50) ** 1.6 + .16 * Aw + .16 * w; G = lambda c, r_: np.exp(-((f - c) / r_) ** 2); U_ = np.exp(-(np.abs(Aw) / .66) ** 4)
    rong_ = .115 + .06 * np.abs(Aw); u = U_ * (.0032 * G(.92, .20) - .0030 * G(.62, rong_) + .0028 * G(.36, .13) - .0008 * G(.10, .07)); mem = perlin(np.concatenate([vq * 1.4, s[..., None] * 34], -1) + 3); xep = np.cos(5.5 * Aw + 2.2 * w) * ss(1.25, .25, y) * ss(-.7, 0, y); cq = (s - XA[0]) / .0205 + Aw / (2 * np.pi) + .09 * perlin(np.concatenate([vq * 1.8, s[..., None] * 12], -1) + 7); fq, iq = cq % 1, np.floor(cq); Wq = 1 - np.exp(-(np.abs(Aw) / .92) ** 6); vong_ = Wq * (.0021 * ss(0, .16, fq) * (.55 + .45 * fq) * ss(1., .955, fq) + .0005 * perlin(np.concatenate([vq * 7, fq[..., None] * 2.2 + iq[..., None] * 5], -1))); h = u + (1 - .7 * U_) * (1 - .8 * Wq) * (.0034 * mem + .0011 * xep) + vong_
    lu = np.abs(np.sin(pha_luon(A))) ** .65; dg = gau_xanh(q) - s; h = h + (.0007 * (lu - .6) * (1 - Wq) + .0009 * np.exp(-((dg - .0022) / .0014) ** 2)) * ss(.45, 1., y) + .00012 * fbm(np.concatenate([vq * .06, s[..., None]], -1).reshape(-1, 3), 60, 3).reshape(A.shape)
    X = J + a_ * s[..., None] + (ra * np.cos(A)[..., None] + tr * np.sin(A)[..., None]) * (r + h)[..., None]; o = vo("xanh_hi", X, nap=False); ve_uv(o, (A * .060 + .3 * s).ravel(), s.ravel(), lap=2 * np.pi * .060); khe = np.maximum(U_ * (.22 + .5 * w).clip(0, 1) * G(.62, .070 + .05 * np.abs(Aw)), .35 * np.exp(-(lu / .28) ** 2) * ss(.60, 1., y) * (1 - Wq)); khe = np.maximum(khe, .95 * Wq * np.maximum(np.exp(-(fq / .085) ** 2), .8 * ss(.975, 1., fq))); ve_nep(o, (h / .0024 - .5 * khe - .45 * Wq).clip(-1.3, 1.).ravel())
    so = perlin(np.stack([A * 60, s * 25, 0 * A], -1)); paint(o, "sac_", (.50 + .45 * so * np.exp(-np.abs(dg) / .005) + .30 * np.exp(-np.abs(dg) / .0025) + .10 * w + Wq * (.13 * np.sin(iq * 2.3 + 1) + .16 * np.exp(-((fq - .90) / .07) ** 2))).clip(.03, 1).ravel()); ld = LA[3][1] + .007 * np.sin(A); mon(o, them=np.maximum(.55 * khe, .90 * (1 - ss(ld - .002, ld + .009, s))).ravel()); gan(o, vl("VaiXanhTay", lambda t: _vai(t, *MAU_XANH, 1, .0014, .40, .06, 0., None, .45, sang=.80, kb=(.90, .38), nhat=.36, chi=("#252E35", "#5D6B75")))); return o


def cao_bao():
    n, m = 260, 330; q = np.linspace(0, 2 * np.pi, n, False); t = np.linspace(BT[0], BT[1], m); A, Tt = np.meshgrid(q, t); rg = .0012 * perlin(np.stack([np.cos(A) * 5, np.sin(A) * 5, Tt * 30], -1)); r, i, z = bao(Tt + rg, A); r = r + .0009 * fbm(np.stack([np.cos(A) * .05, np.sin(A) * .05, Tt], -1).reshape(-1, 3), 28, 3).reshape(A.shape)
    P = lambda t_, r_: E + f_ * t_[..., None] + (fb * np.cos(q)[None, :, None] + lat * np.sin(q)[None, :, None]) * r_[..., None]; X = P(Tt, r); o1 = np.ones((1, n)); dau = [P(o1 * (BT[0] + .012 - .012 * k), o1 * (r_bao(BT[0]) - .0050 + .0020 * k)) for k in np.linspace(0, 1, 8)]; cuoi = [P(o1 * (BT[1] - .012 * k), o1 * (r_bao(BT[1]) + .0010 - .0055 * k ** .5)) for k in np.linspace(.05, 1, 10)] + [P(o1 * (BT[1] - .012 - .012 * k), o1 * ((r_bao(BT[1]) - .0045) * (1 - k) + .012 * k)) for k in np.linspace(.2, 1, 6)]
    X = np.concatenate(dau + [X] + cuoi, 0); o = vo("bao_hi", X); z2, i2 = (np.concatenate([np.full((8, n), v0), a, np.full((16, n), v1)], 0).ravel() for a, v0, v1 in ((z, .5, .5), (i, 0, NB - 1))); A2 = np.tile(q, X.shape[0]); trong = np.concatenate([np.ones((8, n)) * .8, 0 * A, np.ones((16, n)) * np.linspace(.6, 1, 16)[:, None]], 0).ravel(); zd = (1 - z2) * (BT[1] - BT[0]) / NB; hk, chi = khau(zd - .0052, A2 * .05, .0062, .60, .0008); chi = chi * (trong < .5)
    deform(o, lambda P, N: P + N * (nhan_da(P, 62, 3, f_) * .0007 + hk * .00055 * (trong < .5) + .00035 * fbm(P, 110, 2))[:, None]); paint(o, "chi_", chi * .55); mon(o, them=np.maximum(np.maximum(np.exp(-(z2 / .15) ** 2), .95 * ss(.935, .985, z2)) * (np.maximum(i2, z2 > .5) > 0) * (z2 < 1.1), trong)); paint(o, "sac_", (.50 + .16 * np.sin(i2 * 2.4 + 1.3) + .10 * perlin(np.stack([np.cos(A2) * 1.7, np.sin(A2) * 1.7, i2 * 3.7], -1))).clip(.05, 1)); paint(o, "sang_", np.maximum(.62 * np.exp(-((z2 - .81) / .075) ** 2), .30 * np.exp(-((z2 - .50) / .20) ** 2)) * (trong < .5)); gan(o, vl("DaBao", lambda t: da_tay(t, DA_BAO, sang=.86))); return o


def cao_co():
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(CO_T, axis=0), axis=1))]; x = np.linspace(0, t[-1], 90); T2 = np.stack([_mem(np.interp(x, t, CO_T[:, i]), 3) for i in (0, 1)], 1); n = 240; X = co_gang(T2, n); o = vo("co_hi", X); q = np.linspace(0, 2 * np.pi, n, False); m = len(X); A = np.tile(q, m); xx = np.repeat(T2[:, 0], n); ngoai = np.repeat((x < t[4]) * 1., n); ex = len(o.data.vertices) - m * n; de = lambda a, v=0.: np.r_[a, np.full(ex, v)]
    hk, chi = khau(xx + .0128, A * .040, .0056, .60, .0009); hk, chi = hk * ngoai, chi * ngoai; nn = nep_ep(((xx + .036) / .024).clip(0, 1), 3, 8, A) * ngoai; deform(o, lambda P, N: P + N * (de(.0011 * nn + .0005 * hk) + nhan_da(P, 85, 4) * .0004)[:, None]); paint(o, "chi_", de(chi * .8)); mon(o, them=de(np.maximum(.95 * (1 - ss(-.0262, -.0215, xx)), .55 * (1 - ngoai)), .8)); gan(o, vl("DaGang", lambda t: da_tay(t, DA_GANG, mon_=.35))); return o


def chi_tiet_op(o):
    P, N = verts(o), normals(o); d = D_[o.name]; t = (P - E) @ f_; hk, chi = khau(d - .0085, ((P - E) @ f_) + ((P - E) @ ng), .0066, .60, .0009); D = np.array([S_op(np.array([u]), np.array([v]))[0] for u in (.13, .87) for v in (.085, .93)]); c, sg = vet_chem(P, N, 7, (.02, .06), .0010, seed=3, huong=ng)
    khac(o, nhan_da(P, 50, 6) * .0006 + hk * .0006 + .0010 * fbm(P, 15, 3, seed=2) + c * .0006 - .0008 * np.exp(-((d - .0062) / .0009) ** 2) + dinh(P, D, .0046) * .0022); paint(o, "chi_", chi * .8); mon(o); gan(o, vl("DaOp", lambda t: da_tay(t, DA_OP, mon_=.50, sang=.72)))


# ------------------------------------------------------------------ gang: khoi hoa (voxel) roi khac nep, duong may, tam op mu tay; cat rieng tung ngon de nuong khong an nham
PANEL = np.array([(-.022, -.024), (-.022, .027), (-.006, .0355), (.030, .0435), (.060, .0530), (.0905, .0465), (.0960, .0330), (.0870, .0060), (.0700, -.0200), (.0480, -.0330), (.020, -.0345), (-.006, -.0330)])


def cao_gang():
    xs = np.r_[np.linspace(-.0376, -.003, 46), np.linspace(-.002, .1005, 70)]; D = [vo("g_bt", ban_tay(xs, 72))]
    for k in NG: L = np.linalg.norm(np.diff(NG[k], axis=0), axis=1).sum(); D.append(vo("g_" + k, ong_ngon(k, np.r_[np.linspace(-.016 if k != "thumb" else -.012, L - .008, 60), np.linspace(L - .007, L + .0044, 18)], 36)))
    # mang da giua cac ngon va mo ngon cai
    for a, b in (("index", "middle"), ("middle", "ring"), ("ring", "pinky")): c = (XK[a] + XK[b]) / 2; D.append(ellipsoid("g_w", ra_(c + (.001, 0, .0015)), (.0100, .0085, .0085), rot=MT.T, seg=20))
    D.append(ellipsoid("g_c", ra_((.036, .041, .0125)), (.026, .012, .010), rot=MT.T, seg=24)); D.append(ellipsoid("g_u", ra_((.040, -.022, .010)), (.034, .014, .013), rot=MT.T, seg=24))
    o = fuse(D, .00115, 5, "gang_hi"); P, N = verts(o), normals(o); Q = vao(P); h = np.zeros(len(P)); them = np.zeros(len(P)); chi = np.zeros(len(P)); K = list(NG); kc = []
    for k in K: q = NG[k]; C, *_ = tam_ngon(k, np.linspace(.004 if k != "thumb" else .012, np.linalg.norm(np.diff(q, axis=0), axis=1).sum(), 60)); kc.append(cach(P, C))
    kc = np.array(kc); gn = kc.argmin(0); gn = np.where(kc.min(0) < .0165, gn, -1)
    for j, k in enumerate(K):
        m = gn == j; p, n_ = P[m], N[m]; q = NG[k]; d, D3, U = huong_ngon(k); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]; i = np.argmin([seg_dist(p, q[a], q[a + 1]) for a in range(3)], 0); x = L[i] + ((p - q[i]) * d[i]).sum(1); C, T, Up, r, _ = tam_ngon(k, x); w = p - C; Up = nm(Up - T * (Up * T).sum(1)[:, None]); g = np.arctan2((w * np.cross(T, Up)).sum(1), (w * Up).sum(1)); mu = ss(1.9, 1.1, np.abs(g)); lg = 1 - mu; e = np.zeros(len(p)); den = np.zeros(len(p))
        for a in (1, 2) + (() if k != "thumb" else (0,)):          # nep o khop: mu tay ba ranh nong, long tay ranh sau
            s = x - L[a] + .0010 * np.sin(g * 3 + a) + .0012 * perlin(np.stack([g * 1.5, x * 90, 0 * g + a + j], 1))
            for s1, k1, r1 in ((-.0052, .6, .0010), (0, 1., .0011), (.0050, .6, .0010)): z = np.exp(-((s - s1) / r1) ** 2); e -= .00095 * k1 * z * mu; den = np.maximum(den, .42 * k1 * z * mu)
            for s1, k1, r1 in ((-.0036, .7, .0012), (.0012, 1., .0014), (.0062, .5, .0012)): z = np.exp(-((s - s1) / r1) ** 2); e -= .0012 * k1 * z * lg; den = np.maximum(den, .50 * k1 * z * lg)
            e += .0010 * np.exp(-(s / .0085) ** 2) * mu
        v = r * (np.abs(g) - 1.62); hk, c = khau(v, x, .0052, .60, .0008); rong_ = ss(L[-1] + .003, L[-1] - .004, x) * ss(.006, .014, x); e += (.00065 * hk + .0008 * np.exp(-(np.abs(v) / .0020) ** 2)) * rong_; chi[m] = c * rong_; h[m] = e; them[m] = np.maximum(den, .55 * np.exp(-np.abs(v) / .0010) * rong_)
        ben = np.sort(kc[:, m], 0)[1] - r; h[m] += .0006 * perlin(np.stack([x * 130, g * 2.2, 0 * x + j], 1)); them[m] = np.maximum(them[m], .75 * ss(.0070, .0010, ben) * ss(1.0, 1.7, np.abs(g)))
    # tam op mu tay (da nhat hon) co mep may, ba duong gan
    db, sb = bien(Q[:, :2] + .0006 * fbm(P, 60, 2)[:, None], PANEL); zc = np.interp(Q[:, 0], [-.022, -.006, .02, .05, .09], [-.012, -.004, .001, -.0005, -.001]) + .004 * ss(.030, .040, Q[:, 1]) * -1; db = np.minimum(db, zc - Q[:, 2]); mu = (N @ -hz > -.6) & (Q[:, 2] < .012); pn = np.where(mu, ss(-.0004, .0008, db), 0); hk, c = khau(db - .0050, sb, .0058, .60, .0009); h += .0017 * pn + .0006 * hk * pn; chi = np.maximum(chi, c * pn); them = np.maximum(them, np.where(mu, np.exp(-((db + .0011) / .0011) ** 2) * .9, 0))
    for y0, y1 in ((.031, .036), (.007, .009), (-.012, -.014)): yy = y0 + (y1 - y0) * (Q[:, 0] - .03) / .05; s = (Q[:, 1] - yy); z = np.exp(-(s / .0016) ** 2) * ss(.026, .036, Q[:, 0]) * ss(.082, .072, Q[:, 0]) * pn; h += .0011 * z; them = np.maximum(them, .5 * (np.exp(-((np.abs(s) - .0026) / .0009) ** 2)) * ss(.026, .036, Q[:, 0]) * ss(.082, .072, Q[:, 0]) * pn)
    ct = Q[:, 0]; g = np.arctan2(Q[:, 1], -Q[:, 2]); nn = nep_ep(((ct + .034) / .070).clip(0, 1), 6, 3, g) * (gn < 0) * (1 - .6 * pn); h += .0017 * nn; them = np.maximum(them, .55 * ss(.25, .9, -nn))
    lt = (gn < 0) & (N @ hz > .3); h += np.where(lt, .0016 * nep_ep(((ct - .015) / .075).clip(0, 1), 4, 9, Q[:, 1] * 40), 0)          # nep long ban tay
    deform(o, lambda P, N: P + N * (_muot(o, h) + nhan_da(P, 85, 4) * .00045 + .0004 * fbm(P, 70, 3))[:, None]); paint(o, "chi_", chi * .9); mon(o, them=them.clip(0, 1), canh=.55); m2 = vl("DaMuGang", lambda t: da_tay(t, DA_MU, mon_=.45, sang=1.18)); gan(o, vl("DaGang", lambda t: da_tay(t, DA_GANG, mon_=.35))); gan(o, m2)
    F = np.empty(len(o.data.polygons) * 4, np.int32); o.data.polygons.foreach_get("vertices", F); F = F.reshape(-1, 4); o.data.polygons.foreach_set("material_index", (pn[F].mean(1) > .5).astype(np.int32)); o.data.update(); R = []
    for j in range(-1, len(K)):          # cat rieng
        if j < 0: giu = (gn < 0) | np.array([((P - NG[k][0]) @ huong_ngon(k)[1][0]) < (.016 if k != "thumb" else .020) for k in K]).any(0) & True; giu = np.where(gn >= 0, np.choose(gn.clip(0), [((P - NG[k][0]) @ huong_ngon(k)[1][0]) < (.016 if k != "thumb" else .020) for k in K]), True)
        else: giu = (gn == j) | ((gn < 0) & (kc[j] < .034))
        q = copy(o, "gang_hi%d" % (j + 1)); bm = bmesh.new(); bm.from_mesh(q.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[a] for a in np.nonzero(~giu)[0]], context="VERTS"); bm.to_mesh(q.data); bm.free(); R.append(q)
    o.hide_render = True; bpy.data.objects.remove(o); return R


def _muot(o, h):
    E_ = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", E_); a, b = E_[::2], E_[1::2]; dg = np.maximum(np.bincount(a, minlength=len(h)) + np.bincount(b, minlength=len(h)), 1); s = .5 * h + .5 * (np.bincount(a, h[b], len(h)) + np.bincount(b, h[a], len(h))) / dg; return s


# ================================================================== dai da: khep la giap o mat trong bap tay, giu op khuyu; dinh ban le canh khuyu
def dai():
    q = RD(np.linspace(98, 262, 15)); s = .147 + .007 * np.sin(q); r = .0676 + .0030 * np.abs(np.cos((q - RD(98)) / RD(164) * np.pi)) ** 3; C = J + a_ * s[:, None] + (ra * np.cos(q)[:, None] + tr * np.sin(q)[:, None]) * r[:, None]; nn_ = lambda P: nm((P - J) - ((P - J) @ a_)[:, None] * a_)
    lo = [day_da("dai1_lo", C, .020, .0032, ngoai=nn_, thap=True, treo=True, doan=12)]; hi = [] if NAN else [day_da("dai1_hi", C, .020, .0032, ngoai=nn_, mat=vl("DaDai", lambda t: da(t, "do")))]
    c = C[8] + nn_(C[8:9])[0] * .0034; t = don(C[9] - C[7]); n_ = nn_(C[8:9])[0]; lo.append(khoa("kh1_lo", c, t, n_, .020, .0018, giu=False, thap=True))
    if not NAN: hi.append(khoa("kh1_hi", c, t, n_, .020, .0018, giu=False))
    hb = don(b_ - a_ * (a_ @ b_)); hl = np.cross(a_, hb); hl = hl * np.sign(hl @ lat); q = RD(np.linspace(84, 276, 15)); r = .0522 + 0 * q; C = E - a_ * .030 + (hb * np.cos(q)[:, None] + hl * np.sin(q)[:, None]) * r[:, None]; lo.append(day_da("dai2_lo", C, .017, .0030, ngoai=nn_, thap=True, treo=True, doan=10))
    if not NAN: hi.append(day_da("dai2_hi", C, .017, .0030, ngoai=nn_, mat=vl("DaDai", lambda t: da(t, "do"))))
    c = S_canh(np.array([.16]), np.array([.5]))[0]; lo.append(dinh_tan("dinh_lo", c + lat * .0002, lat, .0062, .5, thap=True))
    if not NAN: hi.append(dinh_tan("dinh_hi", c + lat * .0002, lat, .0062, .5))
    ghi("HH_dai_tay_l", lo, hi or None, [{"upperarm_l": 1.}] * len(lo))


# ================================================================== chay
def dat_so(o, w):
    if callable(w): n, W = w(verts(o)); set_weights(o, n, W)
    else: set_weights(o, list(w), np.tile(list(w.values()), (len(o.data.vertices), 1)))


def guong(o, ten):
    """Ban soi guong sang phai: dao x, lat mat, doi ten xuong _l <-> _r."""
    q = mirror_x(o, ten); q.data.name = ten
    for g in q.vertex_groups: g.name = "~" + g.name[:-1] + ("r" if g.name.endswith("_l") else "l")
    for g in q.vertex_groups: g.name = g.name[1:]
    return q


def dat_gang(o, ben, W):
    """Trong so gang cho ben 'l' / 'r' (tinh tren hinh ben trai, truoc khi soi guong): manh so 'mid' dung ham W[mid](P, ben)."""
    P = verts(o); m = np.empty(len(P), np.int32); o.data.attributes["mid"].data.foreach_get("value", m); T = ["hand_l"] + ["%s_%02d_l" % (k, i) for k in NG for i in (1, 2, 3)]; A = np.zeros((len(P), len(T)))
    for j, w in enumerate(W):
        if (m == j).any(): n, w_ = w(P[m == j], ben); A[np.ix_(m == j, [T.index(x) for x in n])] = w_
    k = A.sum(0) > 0; return set_weights(o, [t for t, x in zip(T, k) if x], A[:, k])


def danh_dau(L, ten="mid"):
    for j, o in enumerate(L): a = o.data.attributes.new(ten, "INT", "POINT"); a.data.foreach_set("value", np.full(len(o.data.vertices), j, np.int32))


def nan():
    M = {"thep": thep("T_nan", cu=.35), "vai": vai_chan("V_nan"), "xanh": vai_xanh("X_nan"), "da": da("D_nan", "nau"), "gang": da("G_nan", "sam")}; R = []
    for ten, lo, _, w in MANH:
        if isinstance(lo, list):
            for o, x in zip(lo, w): dat_so(o, x)
            danh_dau(lo); Wg = w; lo = join(lo, "dai_lo" if "dai" in ten else "gang_lo"); w = None
        k = "xanh" if "xanh" in ten else "vai" if "tay_ao" in ten else "gang" if "gang" in ten else "da" if ("bao_tay" in ten or "tam_op" in ten) else "thep"; lo.data.materials.clear(); lo.data.materials.append(M[k]); w and dat_so(lo, w); print("%-20s %5d" % (lo.name, tris(lo)))
        if ten.endswith("_r"): R.append(guong(lo, lo.name + "_r")); lo.hide_render = True
        elif lo.name == "vom_r_lo": R.append(guong(lo, "vom_r")); lo.hide_render = True
        elif "gang" in ten: dat_gang(lo, "r", Wg); q = guong(lo, "gang_lo_r"); dat_gang(lo, "l", Wg); R += [lo, q]
        elif lo.name.startswith("vom") and ten.endswith("_l") or not lo.name.startswith("vom"): R += [lo, guong(lo, lo.name + "_r")]
    print("TONG hai tay", sum(tris(o) for o in R)); return R


ANH_ = dict(taykiem=dict(center=(-.35, 0, .95), width=.42, dir=(-.5, -1, .1)), khiensau=dict(center=(.35, 0, 1.0), width=1.0, dir=(.1, 1, .05)), xanh=dict(center=mx(J + a_ * .185), width=.26, dir=(-1, 0, 0)), vaiben=dict(center=mx(J + a_ * .13), width=.55, dir=(-1, 0, .05)),
            nach1=dict(center=J + (-.04, -.02, -.13), width=.34, dir=(.35, -1, -.35)), nach2=dict(center=J + (-.04, .02, -.13), width=.34, dir=(.2, 1, -.35)), nachr=dict(center=mx(J + (-.04, -.02, -.13)), width=.34, dir=(-.35, -1, -.35)),
            kh1=dict(center=E, width=.40, dir=(.35, 1, -.05), theo="upperarm_l"), kh2=dict(center=E, width=.40, dir=(1, .1, .4), theo="upperarm_l"), kh3=dict(center=E, width=.40, dir=(-.3, -1, .2), theo="upperarm_l"), kh4=dict(center=E, width=.40, dir=(-1, .3, -.4), theo="upperarm_l"),
            vomt=dict(center=J + (-.045, 0, -.03), width=.25, dir=(.1, -1, .15)), vomb=dict(center=mx(J + a_ * .06), width=.25, dir=(-1, 0, .1)), vomr=dict(center=J + (-.02, 0, -.02), width=.25, dir=(.35, 1, .2)), canhk=dict(center=mx(E), width=.20, dir=(-1, -.25, .05)), canhc=dict(center=mx(E), width=.26, dir=(-.30, -1, .06), the="chien"),
            truoc=dict(view="front"), ben=dict(view="side"), sau=dict(view="rear"), chien=dict(view="chien"), trai=dict(view="left"), chay=dict(view="tq2", the="chay"), chay2=dict(view="tqr2", the="chay"), chay3=dict(view="tq", the="chay"),
            vair=dict(center=mx(J + (-.03, 0, -.04)), width=.42, dir=(-.25, -1, .15)), vai=dict(center=J + (-.03, 0, -.04), width=.42, dir=(.25, -1, .15)), vai2=dict(center=J + (-.02, 0, -.04), width=.42, dir=(.6, 1, .25)), vai3=dict(center=J + (0, 0, -.06), width=.42, dir=(1, -.2, .1)),
            khuyu=dict(center=E, width=.30, dir=(.35, 1, -.05), theo="upperarm_l"), khuyu2=dict(center=E, width=.30, dir=(1, .1, .4), theo="upperarm_l"), khuyu3=dict(center=E, width=.30, dir=(-.3, -1, .2), theo="upperarm_l"),
            cang=dict(center=mx(E * .45 + H * .55), width=.34, dir=(-1, -.55, .2), theo="lowerarm_r"), cang2=dict(center=mx(E * .45 + H * .55), width=.34, dir=(-.3, 1, .2), theo="lowerarm_r"))
for _s, _b in (("r", "hand_r"), ("l", "hand_l")):
    _T = TAY[_s]; _c = _T["c"] - _T["q"] * .015
    for _i, _d in enumerate((-_T["q"], _T["q"], _T["t"] + .3 * _T["h"], -_T["t"] + .3 * _T["h"], _T["h"] - _T["q"] * .5)): ANH_["gang%s%d" % (_s, _i + 1)] = dict(center=_c, width=.22, dir=_d, theo=_b)


def chup(ds=(), the=None):
    for k in AR:
        t = None
        for x in ("mau", "chien", "chay", "goc"):
            if k.startswith(x + ":"): t, k = x, k.split(":")[1]
        if k in ANH_:
            q = dict(ANH_[k]); q["the"] = t or q.get("the")
            if k.startswith(("gang", "kh", "cang")): q["only"] = [o for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render and hien(o, k)]
            shoot("_tay_%s%s" % ((t + "_") if t else "", k), px=760, **q)


def bong():
    """Dung quanh hai tay: bo phan khac neu da co trong parts/ (chi doc), con thieu thi dung khoi xam + quai khien gia."""
    B = [p for p in ("than", "vat", "vu_khi", "chan", "dau", "choang") if os.path.exists(os.path.join(PARTS, p + ".blend"))]; ghost(skip=["tay", "choang"] + B)
    for p in B:
        for o in load_part(p): o["ngoai"] = p
    if "vu_khi" not in B: T = TAY["l"]; o = tube("quai", [T["c"] - T["t"] * .085, T["c"] + T["t"] * .085], .012, 12, mat=bpy.data.materials["Ghost"]); rigid(o, "hand_l"); o["quai"] = 1
    print("CANH", B)


def hien(o, k):
    """Vat nao hien trong anh can canh k: cua minh, kiem, khien (chi anh ban tay trai)."""
    if o.get("ngoai"): return o.name == "HH_kiem" or (o.name == "HH_khien" and k.startswith("gangl"))
    return not o.name.startswith("g") or o.name.startswith("gang") or set(g.name for g in o.vertex_groups) <= {"sword_r"} or bool(o.get("quai"))


def tach(o, k, ten):
    """Lay rieng cac mat cua manh so k (thuoc tinh 'pid') thanh vat moi."""
    q = copy(o, ten); q.data.name = ten; p = np.empty(len(q.data.vertices), np.int32); q.data.attributes["pid"].data.foreach_get("value", p); bm = bmesh.new(); bm.from_mesh(q.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(~np.isin(p, k))[0]], context="VERTS"); bm.to_mesh(q.data); bm.free(); q.data.attributes.remove(q.data.attributes["pid"])
    dung = {g.group for v in q.data.vertices for g in v.groups if g.weight > 0}
    for g in list(q.vertex_groups)[::-1]:
        if g.index not in dung: q.vertex_groups.remove(g)
    return q


def va_anh(ten):
    """Diem anh nuong hut (tia khong gap ban cao: goc ngon cai vui trong long ban tay, mat trong) = den tuyet doi. To lai bang mau lan can (thu nho dan roi do nguoc len), khong thi mo ngon cai ra se thay vet den."""
    D = lambda k: os.path.join(TEX, "%s_%s.png" % (ten, k)); m = None
    for k in ("BC", "ORM"):
        i = bpy.data.images.load(D(k), check_existing=False); a = pixels(i).copy(); a = a.reshape(i.size[1], i.size[0], -1); m = (a[..., :3].max(-1) > .002) if m is None else m; T = [(a[..., :3] * m[..., None], m.astype(F4))]
        while T[-1][1].shape[0] > 1: c, w = T[-1]; n = c.shape[0] // 2; T.append((c.reshape(n, 2, n, 2, 3).sum((1, 3)), w.reshape(n, 2, n, 2).sum((1, 3))))
        x = T[-1][0] / max(float(T[-1][1].max()), 1e-6)
        for c, w in T[-2::-1]: x = np.repeat(np.repeat(x, 2, 0), 2, 1); x = np.where(w[..., None] > 0, c / np.maximum(w, 1e-6)[..., None], x)
        a[..., :3] = np.where(m[..., None], a[..., :3], x); i.pixels.foreach_set(a.astype(np.float32).ravel()); save_png(i, D(k)); bpy.data.images.remove(i)
    for i in bpy.data.images:
        if os.path.basename(i.filepath).startswith(ten + "_"): i.reload()
    print("VA %s: %.1f%% diem anh trong" % (ten, 100 * (1 - m.mean())))


TEN_ANH = "_taythu" if THU else "tay"


def lam():
    vat = []; nhom = []; Wg = next((w for ten, *_, w in MANH if "gang" in ten), None)
    for ten, lo, hi, w in MANH:
        if "gang" in ten: danh_dau(lo)
        L = lo if isinstance(lo, list) else [lo]; W = w if isinstance(w, list) else [w]; k = vat.index(ten) if ten in vat else len(vat); vat += [ten] if k == len(vat) else []
        for o, x in zip(L, W): dat_so(o, x); a = o.data.attributes.new("pid", "INT", "POINT"); a.data.foreach_set("value", np.full(len(o.data.vertices), k, np.int32))
        if len(L) > 1 and len(L) == len(hi): nhom += [(a, [b]) for a, b in zip(L, hi)]
        else: nhom.append((L, hi))
    for lo, hi in nhom: print("%-12s thap %5d  cao %7d" % ((lo[0] if isinstance(lo, list) else lo).name, sum(tris(o) for o in (lo if isinstance(lo, list) else [lo])), sum(tris(o) for o in hi)))
    bao_ = lambda *a: print("%.0fs" % (time.time() - T0), *a); bao_("dung xong, bat dau nuong"); G = nuong_tach(TEN_ANH, nhom, CO, .006, ao=24 if CO > 1100 else 8); va_anh(TEN_ANH); va_goc_ngon(TEN_ANH, G); bao_("nuong xong")
    for _, hi in nhom:
        for o in hi: bpy.data.objects.remove(o)
    R = []
    for i, t in enumerate(vat):
        o = tach(G, [i], t + "_")
        if t.endswith("_r"): R.append(guong(o, t)); bpy.data.objects.remove(o)
        else:
            if "gang" in t: dat_gang(o, "r", Wg); q = guong(o, t[:-1] + "r"); dat_gang(o, "l", Wg); R.append(q)
            elif not t.startswith("HH_vai_giap"): R.append(guong(o, t[:-1] + "r"))
            o.name = o.data.name = t; R.append(o)
    for o in R:
        if "mid" in o.data.attributes: o.data.attributes.remove(o.data.attributes["mid"])
    bpy.data.objects.remove(G); return R


if "xem" in AR: [o for o in load_part("tay")]; bong(); chup(); sys.exit(0)          # chi chup lai parts/tay.blend da luu
for _k, _f in dict(vom=lambda: (vom_vai("l"), vom_vai("r")), la=la_vai, khuyu=khuyu, ao=tay_ao, xanh=bang_xanh, bao=bao_tay, op=tam_op, dai=dai, gang=gang).items():
    if CHI is None or _k in CHI: _f()
assert CHI is None or THU or NAN, "chi= chi dung khi thu"
if NAN: nan(); bong(); chup(); sys.exit(0)
KQ = lam()
if THU:
    print("TONG", sum(tris(o) for o in KQ))
    if CHI:          # mon khong lam lai: lay ban da luu
        _t = {o.name for o in KQ}; [bpy.data.objects.remove(o) for o in load_part("tay") if o.name.split(".")[0] in _t]
else: giap_vai_phai(KQ); finish("tay", KQ, 24000)
bong(); chup()
