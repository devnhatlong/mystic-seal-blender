"""Bo phan THAN cua Hoang Hiep: giap nguc + giap lung (HH_giap_nguc), dai deo cheo (HH_dai_cheo), ao lot chan bong (HH_ao_lot), khan xanh (HH_khan).
python chay.py bo_phan/than.py                 dung, nuong 2048, luu parts/than.blend, chup ba anh
python chay.py bo_phan/than.py xem [anh ...]   chi dung ban cao, chup nhanh, khong nuong
python chay.py bo_phan/than.py nhanh [anh ...] nuong thu 512, khong luu parts/
Moi mat (giap, ao, khan) la mot ham giai tich: ban cao va ban thap lay mau cung ham do nen luon khop nhau."""
from vat_lieu import *
import vat_lieu as VL
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
KIEU = AR[0] if AR else "het"; ANH_ = AR[1:]
NET = .62 if KIEU == "xem" else .82          # do min luoi ban cao
bao = lambda *a: print("%.0fs" % (time.time() - T0), *a)
gon = VL._gon


# ================================================================== 1. be mat than: mat cat sieu elip thay doi theo do cao
#            z     ngang  truoc  sau    mu    tam y
_K = np.array([(.950, .218, .194, .188, 2.00, .000), (1.000, .2140, .1900, .1840, 2.00, .000), (1.020, .2110, .1870, .1810, 2.00, .000), (1.040, .2058, .1818, .1764, 2.00, .000), (1.060, .1970, .1725, .1690, 2.00, .000), (1.078, .1872, .1630, .1608, 2.00, .000), (1.095, .1838, .1600, .1580, 2.00, .000),
    (1.115, .1840, .1620, .1575, 2.02, .000), (1.145, .1865, .1695, .1585, 2.10, .000), (1.185, .1910, .1800, .1605, 2.22, -.001), (1.240, .1955, .1895, .1630, 2.36, -.003), (1.295, .1970, .1915, .1650, 2.42, -.004), (1.345, .1940, .1855, .1645, 2.45, -.004), (1.390, .1865, .1730, .1570, 2.45, -.002), (1.430, .1745, .1530, .1420, 2.42, .001), (1.460, .1610, .1310, .1230, 2.36, .004), (1.490, .1430, .1040, .1010, 2.30, .007), (1.56, .10, .06, .06, 2.2, .010)])
_z = np.linspace(.95, 1.56, 611); _g = np.exp(-(np.arange(-30, 31) / 8.) ** 2 / 2); _g /= _g.sum()
_T = [np.convolve(np.pad(np.interp(_z, _K[:, 0], _K[:, i]), 30, mode="edge"), _g, "valid") for i in range(1, 6)]
lay = lambda z: [np.interp(z, _z, t) for t in _T]


def F(g, z, lech=0.):
    """Diem tren mat than: g (rad) tinh tu chinh giua NGUC, duong = ve ben trai nhan vat (+X)."""
    g, z = np.asarray(g, float), np.asarray(z, float); a, bt, bs, n, y0 = lay(z); s, c = np.sin(g), np.cos(g); r = ((np.abs(s) / a) ** n + (np.abs(c) / np.where(c > 0, bt, bs)) ** n) ** (-1 / n) + lech
    return np.stack([r * s, y0 - r * c, z], -1)


def FT(d, z, lech=0.):
    """Mat giap nguc (d do): than + song giua phan hai mat phang + bau nguc."""
    X = F(np.radians(d), z, lech); x = X[..., 0]; k = .0125 * song_giua(x, .088, .0014) * (ss(1.052, 1.11, z) * ss(1.415, 1.34, z) * .85 + .15); X[..., 1] -= k; return X


def FS(h, z, lech=0.):
    """Mat giap lung: h (do) tinh tu giua LUNG, duong = ben trai nhan vat. Ranh song lung va hai ba vai."""
    X = F(np.pi - np.radians(h), z, lech - .0050 * ss(74, 84, np.abs(h))); x = np.abs(X[..., 0]); X[..., 1] += .0055 * np.exp(-((x - .082) / .042) ** 2 - ((z - 1.36) / .065) ** 2) - .0060 * np.exp(-(x / .020) ** 2) * ss(1.08, 1.16, z) * ss(1.47, 1.42, z); return X


# ================================================================== 2. luoi tam giap tu bon duong vien
M_DO = .0031          # met tren mot do goc, de do dai duong vien trong mat phang (do, z)
def cung(K):
    """Duong (do, z) qua cac diem K -> ham c(t), t 0..1 deu theo chieu dai."""
    C = spline(np.asarray(K, float), 3000); L = np.r_[0, np.cumsum(np.hypot(np.diff(C[:, 0]) * M_DO, np.diff(C[:, 1])))]; L /= L[-1]; return lambda t: np.stack([np.interp(t, L, C[:, 0]), np.interp(t, L, C[:, 1])], -1)


def coons(V, u, v):
    """V = dict(t=nua mep tren, b=nua mep duoi, l=mep ben) tinh cho ben trai nhan vat, doi xung qua giua. u: cot (0 phai .. 1 trai), v: hang tu tren xuong. Tra ve (do, z) (m, n, 2)."""
    q = np.abs(2 * u - 1); sg = np.sign(2 * u - 1); T, B, L = V["t"](q), V["b"](q), V["l"](v); T0, B0 = V["t"](1.), V["b"](1.); w = v[:, None, None]; G = (1 - w) * T[None] + w * B[None] + (q ** 2.2)[None, :, None] * (L[:, None] - (1 - w) * T0 - w * B0); G[..., 0] *= sg[None]; return G


VT = dict(t=cung([(0, 1.404), (8, 1.4055), (16, 1.411), (24, 1.4215), (31, 1.434), (37, 1.446), (42, 1.4565), (46, 1.463), (50, 1.4655), (54, 1.4655), (57.5, 1.463)]), l=cung([(57.5, 1.463), (60, 1.443), (63, 1.416), (67, 1.378), (70.5, 1.340), (74.2, 1.303), (78, 1.2735), (83.5, 1.2560), (90, 1.2495), (96, 1.2478), (97.5, 1.234), (97.5, 1.18), (97.5, 1.10), (97.5, 1.060), (97.5, 1.036)]), b=cung([(0, 1.0135), (3, 1.0165), (8, 1.0210), (16, 1.0262), (30, 1.0315), (60, 1.0355), (97.5, 1.036)]))
VS = dict(t=cung([(0, 1.468), (14, 1.469), (26, 1.474), (33, 1.480), (39, 1.485), (48, 1.486), (57, 1.482)]), l=cung([(57, 1.482), (58.5, 1.455), (61, 1.42), (65, 1.38), (70, 1.335), (74.5, 1.298), (80.5, 1.2700), (86, 1.2550), (92.5, 1.2490), (94, 1.236), (94, 1.18), (94, 1.10), (94, 1.038)]), b=cung([(0, 1.021), (10, 1.0245), (25, 1.030), (60, 1.036), (94, 1.038)]))


def kc(P, D):
    """Khoang cach tu P (n, 3) toi day diem day D (k, 3)."""
    P, D = P.astype(np.float32), np.asarray(D, np.float32); r = np.empty(len(P), np.float32); dd = (D ** 2).sum(1)
    for a in range(0, len(P), 30000): Q = P[a:a + 30000]; r[a:a + 30000] = np.sqrt(((Q ** 2).sum(1)[:, None] - 2 * Q @ D.T + dd).min(1).clip(0))
    return r.astype(float)


def phap(X, tam=(0, 0)):
    """Phap tuyen luoi X (m, n, 3), huong ra xa truc than."""
    N = nm(np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0))); return N * (1. if (N[..., :2] * (X[..., :2] - np.asarray(tam))).sum() > 0 else -1.)


def tam2(ten, X, UV, day=.003, d=None, trong=None, mat=None, N=None):
    """Tam co do day tu mat ngoai X (m, n, 3), UV (m, n, 2) met trai phang dung hinh (khong meo o lo nach nhu tam_giap). trong: chi giu mat trong sau vao chung nay met tu mep (d = khoang cach toi mep)."""
    m, n = X.shape[:2]; N = phap(X) if N is None else N; Fn, i, j = VL._o(m, n); q = m * n; U = UV.reshape(-1, 2); ok = np.ones(len(Fn), bool) if trong is None else d.reshape(-1)[Fn].min(1) < trong; Fs, Us = [Fn, Fn[ok][:, ::-1] + q], [U[Fn], U[Fn[ok][:, ::-1]] * (-1, 1) + (U[:, 0].max() * 2 + .05, 0)]; I = np.arange(q).reshape(m, n)
    for b, k, lat in ((I[0], I[1], 0), (I[-1], I[-2], 1), (I[:, 0], I[:, 1], 1), (I[:, -1], I[:, -2], 0)): e = nm(U[b] - U[k]) * day * 1.4; p, t = np.arange(len(b) - 1), np.arange(1, len(b)); p, t = (p, t) if lat else (t, p); Fs.append(np.stack([b[p], b[t], b[t] + q, b[p] + q], 1)); Us.append(np.stack([U[b[p]], U[b[t]], U[b[t]] + e[t], U[b[p]] + e[p]], 1))
    Fa, Ua = np.vstack(Fs), np.vstack(Us); a, b, c = (X.reshape(-1, 3)[Fn[len(Fn) // 2, k]] for k in (0, 1, 2)); s = np.cross(b - a, c - a) @ N.reshape(-1, 3)[Fn[len(Fn) // 2, 0]]
    if s < 0: Fa, Ua = Fa[:, ::-1], Ua[:, ::-1]
    V_ = np.vstack([X.reshape(-1, 3), (X - N * day).reshape(-1, 3)]); k, Fa = np.unique(Fa, return_inverse=True); o = luoi(ten, V_[k], Fa.reshape(-1, 4), mat, uv=Ua.reshape(-1, 2)); return paint(o, "mat_", (k < q) * 1.)


def chia(L, w, n, giua=True):
    """Tham so luoi thap cho canh dai L: hai hang dinh giu vien cuon rong w, con lai chia deu n o."""
    a = np.array([0, .5 * w, 1.15 * w]) / L; return np.r_[a, np.linspace(a[-1], 1 - a[-1], n + 1)[1:-1], 1 - a[::-1]]


def chia_doc(L, w, n1, n2, n3, a=.24, b=.57):
    """Hang cua ban thap: day hon o doan a..b cua mep ben (day lo nach cong gap)."""
    k = np.array([0, .5 * w, 1.15 * w]) / L; return np.r_[k, np.linspace(k[-1], a, n1 + 1)[1:], np.linspace(a, b, n2 + 1)[1:], np.linspace(b, 1 - k[-1], n3 + 1)[1:-1], 1 - k[::-1]]


def tam(ten, ham, V, u, v, w=(.009, .0040), wb=(.008, .0034), wt=(.006, .0015), thap=False, them=None, day=.0030):
    """Dung mot tam giap (cao / thap) tu ham mat va vien V. w, wb, wt = (be rong, do cao) vien cuon o mep ben, mep duoi, mep tren. them(P, N, d) -> do cao khac them (ban cao). Tra ve (vat, dict khoang cach)."""
    G = coons(V, u, v); X = ham(G[..., 0], G[..., 1]); N = phap(X); P = X.reshape(-1, 3); t = np.linspace(0, 1, 420); D = {}
    for k, c in (("t", V["t"](t)), ("d", V["b"](t)), ("b", V["l"](np.linspace(0, 1, 700)))): D[k] = np.minimum(*(kc(P, ham(s * c[:, 0], c[:, 1])) for s in (1, -1)))
    h = np.zeros(len(P))
    for k, (a, b) in (("b", w), ("d", wb), ("t", wt)): d = D[k]; b = b * (np.where(P[:, 2] > 1.262, 1., .25) if k == "b" else 1.); h = np.maximum(h, (1 - ss(.55 * a, 1.2 * a, d)) * b * .88) if thap else np.where(np.abs(vien_cuon(d, a) * b) > np.abs(h), vien_cuon(d, a) * b, h)
    if them: h = h + them(P, N.reshape(-1, 3), D)
    X = X + N * h.reshape(X.shape[:2])[..., None]; de = np.minimum(np.minimum(D["t"], D["d"]), D["b"]); UV = np.stack([np.radians(G[..., 0]) * .186, G[..., 1]], -1); return tam2(ten, X, UV, day, de.reshape(X.shape[:2]), .024 if thap else .034), D


# ================================================================== 3. duong day deo, vet xuoc, trong so
def tren_giap(x, z, sau=0, cao=.012):
    """Diem ngay ngoai mat giap nguc (sau=0) hoac lung (sau=1) tai x, z: de day deo khong bi hut xuong mat ao ben duoi."""
    d = np.linspace(-95, 95, 1500); Q = (FS if sau else FT)(d, np.full(1500, z), cao); return Q[int(np.argmin(np.abs(Q[:, 0] - x)))]


DEO = np.array([(-.108, .004, 1.514)] + [(-.112, -.052, 1.500)] + [tren_giap(x, z) for x, z in ((-.111, 1.452), (-.097, 1.396), (-.074, 1.345), (-.036, 1.293), (.004, 1.241), (.052, 1.193), (.103, 1.153), (.150, 1.127), (.187, 1.114))]
    + [tren_giap(x, z, 1) for x, z in ((.187, 1.118), (.150, 1.142), (.103, 1.183), (.052, 1.238), (.000, 1.298), (-.045, 1.355), (-.082, 1.410), (-.103, 1.452))] + [(-.110, .060, 1.500), (-.108, .004, 1.514)])          # dai cheo khep kin: vai phai -> hong trai -> vong sau lung ve
KHOA_, MOC_ = np.array([-.070, -.176, 1.340]), np.array([.036, -.192, 1.207])          # khoa gan vai, vong giu co luoi dai thong xuong
_ts_z = [1.022, 1.072, 1.104, 1.138, 1.172, 1.195]; _ts_w = np.array([(.60, .40, 0, 0, 0), (.12, .78, .10, 0, 0), (0, .25, .60, .15, 0), (0, 0, .28, .47, .25), (0, 0, 0, .10, .90), (0, 0, 0, 0, 1)]); X4 = ["pelvis", "spine_01", "spine_02", "spine_03", "spine_04"]
def w_giap(P): return np.stack([np.interp(P[:, 2], _ts_z, _ts_w[:, i]) for i in range(5)], 1)
def gan_giap(o): return set_weights(o, X4, w_giap(verts(o)))


BONG_ = ("#D8D3C8", .27, .86)          # thep mai sang: mau, do nham, kim loai
def diu(m, mau=.58, nham=.50, kl=.90, nen="#9C9B97"):
    """Lam thep em nhu tranh phun: keo mau ve mot nen (chi cho kim loai tran, gi va mau giu nguyen), do nham it lom dom hon. Doc them 'he_' (he so mau RGB / 2), 'nh_' (cong vao do nham), 'kt_' (bot kim loai), 'bong_' (thep mai sang: canh chu V cua vat giap, duong mon tren song nguc) do sac_do() ve: vat nao dung diu() deu phai qua sac_do()."""
    t = m.node_tree; p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED"); S = lambda k: p.inputs[k].links[0].from_socket; c, r, k = S("Base Color"), S("Roughness"), S("Metallic")
    def nut_(op, a, b, d=None): n = t.nodes.new("ShaderNodeMath"); n.operation = op; [(t.links.new(x, n.inputs[i]) if hasattr(x, "node") else setattr(n.inputs[i], "default_value", x)) for i, x in enumerate((a, b, d)) if x is not None]; return n.outputs[0]
    a_ = t.nodes.new("ShaderNodeAttribute"); a_.attribute_name = "am_"; y = t.nodes.new("ShaderNodeMix"); y.data_type = "RGBA"; t.links.new(nut_("MULTIPLY", a_.outputs["Fac"], .54), y.inputs[0]); t.links.new(c, y.inputs[6]); y.inputs[7].default_value = (*srgb("#66493B"), 1); c = y.outputs[2]; k = nut_("MULTIPLY", k, nut_("MULTIPLY_ADD", a_.outputs["Fac"], -.45, 1.)); r = nut_("MULTIPLY_ADD", a_.outputs["Fac"], .14, r)
    x = t.nodes.new("ShaderNodeMix"); x.data_type = "RGBA"; t.links.new(nut_("MULTIPLY", nut_("POWER", k, 3.), mau), x.inputs[0]); t.links.new(c, x.inputs[6]); x.inputs[7].default_value = (*srgb(nen), 1); A = lambda ten, ra="Fac": (lambda n: (setattr(n, "attribute_name", ten), n.outputs[ra])[1])(t.nodes.new("ShaderNodeAttribute")); g = t.nodes.new("ShaderNodeVectorMath"); g.operation = "SCALE"; g.inputs["Scale"].default_value = 2.; t.links.new(A("he_", "Color"), g.inputs[0]); w = t.nodes.new("ShaderNodeMix"); w.data_type = "RGBA"; w.blend_type = "MULTIPLY"; w.inputs[0].default_value = 1.; t.links.new(x.outputs[2], w.inputs[6]); t.links.new(g.outputs[0], w.inputs[7]); bg = A("bong_"); tron = lambda a, b: nut_("MULTIPLY_ADD", bg, nut_("SUBTRACT", b, a), a)
    y = t.nodes.new("ShaderNodeMix"); y.data_type = "RGBA"; t.links.new(bg, y.inputs[0]); t.links.new(w.outputs[2], y.inputs[6]); y.inputs[7].default_value = (*srgb(BONG_[0]), 1); t.links.new(y.outputs[2], p.inputs["Base Color"]); t.links.new(tron(nut_("ADD", nut_("MULTIPLY_ADD", r, 1 - nham, .50 * nham), A("nh_")), BONG_[1]), p.inputs["Roughness"]); t.links.new(tron(nut_("MULTIPLY", nut_("MULTIPLY", k, kl), nut_("MULTIPLY_ADD", A("kt_"), -1., 1.)), BONG_[2]), p.inputs["Metallic"]); return m


# ================================================================== 4. ban cao cua giap
Z_DAY = 1.076          # day thung that lung nam quanh cao do nay (the goc); duoi no la vat giap lo ra (z 1.0135 - 1.07)
def sac_do(o, dd, truoc, db=None):
    """Ve sac do lon cua thep nhu tranh: hai nua hai ben song nguc mot sang mot toi (nua toi dam nhat sat song nen song nhin nhu nep gap that), mang sang loang lo tren nguc trai, toi dan ve lo nach, suon va day thung, vat giap duoi day thung xam cu (toi, nham) con vien ngoai chu V va duong mon tren song nguc la thep mai sang. dd, db: khoang cach toi mep duoi, mep ben (n,). Ghi 'he_', 'nh_', 'kt_', 'ban_', 'bong_'."""
    P = verts(o); x, z = P[:, 0], P[:, 2]; v = fbm(P, 7, 3, seed=61); w = fbm(P, 34, 4, .6, seed=62); he = 1 + .14 * v; nh = .05 * fbm(P, 9, 2, seed=63); kt = 0 * x + .06; am = 0 * x; bo = 0 * x
    vat = ss(Z_DAY + .004, Z_DAY - .010, z); trong_ = ss(.0065, .0105, dd); f = vat * trong_
    if truoc:
        a = np.abs(x); tr = ss(.0008, -.0008, x); ph = 1 - tr; tren_ = 1 - vat; q = ((x - .040) / .055) ** 2 + ((z - 1.325) / .070) ** 2; sg = np.exp(-q * (1 + .8 * fbm(P, 16, 3, seed=64)).clip(.4, 2)) * ph
        nua = tr * (.68 + .17 * ss(.004, .075, a) - .24 * ss(.095, .180, a)) + ph * (1.11 - .47 * ss(.045, .160, a) - .13 * ss(1.27, 1.17, z)); he *= nua + .50 * vat * (.92 - nua); am = ph * (.042 - .034 * sg) + tr * (.030 - .055 * ss(.17, .09, a)); he *= 1 + .46 * sg; nh -= .04 * sg; co_ = tr * ss(1.270, 1.345, z); he *= 1 - .12 * co_; nh += .09 * co_; kt = kt + .13 * ph * ss(.17, .05, a) + .24 * sg; he *= 1 - f * (.10 * tr + .06 * ss(.03, .12, a))
        m0 = fbm(P * (1, 1, .8), 44, 4, .55, seed=71); m1 = ss(-.20, .24, m0 + .35 * fbm(P, 21, 2, seed=72)); m2 = fbm(P * (1, 1, .45), 150, 4, .62, seed=73); nong = np.exp(-(((x - .055) / .075) ** 2 + ((z - 1.320) / .085) ** 2) ** 1.5) * ph; k = tren_ * (.45 + .55 * nong + .10 * tr)          # dom loang 1 - 4 cm + vet co nho
        he *= 1 + k * (.48 * (m1 - .60) + .40 * m2); nh = nh + k * (.17 * (.55 - m1) - .08 * m2); kt = kt + .10 * k * (1 - m1)
        e = .30 * ss(.055, .008, db) * ss(1.215, 1.255, z); e = np.maximum(e, .30 * ss(1.150, 1.094, z) * tren_ * (1 + .5 * w)); he *= 1 - e; nh = nh + .22 * e          # toi dan 5 - 6 cm ve lo nach va day thung
        mo = ss(-.45, .15, fbm(P, 22, 3, seed=75)); bo = .82 * np.exp(-(x / .00115) ** 2) * ss(1.088, 1.105, z) * ss(1.372, 1.33, z) * (.30 + .70 * mo)          # duong mon tren song nguc
        bo = np.maximum(bo, .62 * nong * ss(.15, .32, m2) * ss(.45, .8, m1))          # lom dom thep tran trong mang sang
        bo = np.maximum(bo, (ss(.0082, .0062, dd) + .38 * np.exp(-((dd - .0174) / .0012) ** 2)) * (1 - .50 * ss(.10, .19, a)) * (.55 + .45 * ss(-.30, .15, fbm(P, 48, 3, seed=76))))          # vien ngoai chu V va mep tren ranh khac
    else: bo = ss(.0082, .0062, dd) * .45 * ss(-.35, .25, fbm(P, 30, 3, seed=76))
    he *= 1 - (.36 if truoc else .26) * f; nh = nh + .20 * f - .02 * vat * (1 - trong_)
    b = np.exp(-((np.maximum(np.abs(z - Z_DAY) - .014, 0)) / (.0115 * (1 + 1.9 * w).clip(.35, 2.6))) ** 1.3) * (.72 + .8 * w).clip(0, .95); b = np.maximum(b, f * np.exp(-((dd - .0140) / .0022) ** 2) * (.45 + .9 * w).clip(0, .8)); paint(o, "ban_", b.clip(0, 1)); paint(o, "bong_", bo.clip(0, 1))
    paint(o, "he_", (he[:, None] * np.stack([1 + am, 1 + 0 * am, 1 - 1.3 * am], 1) / 2).clip(0, 1)); paint(o, "kt_", kt.clip(0, 1)); return paint(o, "nh_", nh.clip(-.12, .5))


def gi_ve(o, d, D_, rong=.013, seed=0, chay=1.8):
    """Nhu ve_gi() nhung moi diem co (vi tri, ban kinh, do manh) rieng."""
    P = verts(o); u = fbm(P, 26, 4, seed=seed); g = np.exp(-np.maximum(d, 0) / (rong * (1 + 1.3 * fbm(P, 9, 2, seed=seed + 5)).clip(.15, 3)))
    for c, r, m in D_: q = P - c; q[:, 2] = np.where(q[:, 2] < 0, q[:, 2] / chay, q[:, 2]); g = np.maximum(g, m * np.exp(-(np.linalg.norm(q, axis=1) / r) ** 1.5))
    am = 0 * g
    for c, r, m in D_: q = (P - c) * (1, 1, .75); am = np.maximum(am, min(m * 1.05, 1) * np.exp(-(np.linalg.norm(q, axis=1) / (r * 1.45)) ** 2))
    v = fbm(P * (1, 1, .55), 30, 5, .62, seed=seed + 40); am = np.maximum(am, .55 * np.exp(-np.maximum(d, 0) / .016)); paint(o, "am_", am * ss(-.42, .38, v + .55 * (am - .45)))
    return paint(o, "gi_", (g * .72 * (1 + 1.9 * u)).clip(0, 1))


DAY_ = 1.6          # luoi ban cao cua giap nguc day hon de vet xuoc manh khong bi rang cua (mon() nhan cung he so nen canh mon giu nguyen be rong)
def nguc_cao(ten="nguc_h"):
    D0 = deu(DEO, 900)[60:460]; sx = [(FT(-80, 1.128), FT(-22, 1.296))]; sx2 = [(FT(-5, 1.246), FT(-30, 1.172)), (FT(7, 1.112), FT(40, 1.158)), (FT(33, 1.350), FT(52, 1.262)), (FT(-52, 1.300), FT(-62, 1.205))]
    def khac_(P, N, D):
        e = np.minimum(np.minimum(D["t"], D["d"]), D["b"]); k = ss(.010, .030, e); a, sg = vet_chem(P, N, nhat=sx, rong=.0012, seed=3); a2, sg2 = vet_chem(P, N, nhat=sx2, rong=.0009, seed=5); a = np.minimum(a, .7 * a2); sg = np.maximum(sg * .9, .55 * sg2) * ss(-.7, .0, fbm(P, 40, 3, seed=12)); b, s2 = vet_chem(P, N, 6, (.02, .05), .0009, seed=23)
        lom = mop(P, N, tam=[FT(-46, 1.225), FT(33, 1.165), FT(52, 1.292), FT(14, 1.120), FT(-20, 1.175)], r=(.020, .040), seed=5)
        khac_.sang = (sg * .85 + s2 * .28 + .55 * np.exp(-(P[:, 0] / .0011) ** 2) * (P[:, 1] < 0) * ss(1.06, 1.09, P[:, 2]) * ss(1.39, 1.34, P[:, 2]) * ss(-.25, .35, fbm(P, 30, 3, seed=8) + .1)).clip(0, 1); r1 = -np.exp(-((D["d"] - .0145) / .0011) ** 2) * .0007          # ranh khac chay doc mep duoi
        khac_.sang = np.maximum(khac_.sang, .60 * np.exp(-((D["d"] - .0036) / .0018) ** 2) * ss(-.45, .25, fbm(P, 24, 3, seed=9)))          # canh sang manh tren vien duoi hinh chu V
        r1 = r1 + (.0036 * song_giua(P[:, 0], .100, .0008) + .0022 * song_giua(P[:, 0], .030, .0006)) * (ss(1.072, 1.115, P[:, 2]) * ss(1.405, 1.36, P[:, 2]) * .75 + .25) * ss(.004, .016, e)          # song giua sac hon ban thap: chi vao anh phap tuyen, khong doi hinh ngoai
        return k * (lom * .0026 + .00040 * bua(P, 30, 2) + .0011 * fbm(P, 11, 2, seed=4)) + a * .0010 * k + b * .0006 * k + r1
    o, D = tam(ten, FT, VT, np.linspace(0, 1, int(430 * NET * DAY_)), np.linspace(0, 1, int(350 * NET * DAY_)), them=khac_); P = verts(o); q = len(D["t"]); n = len(P); r = lambda a: np.r_[a, np.full(n - q, .02)]
    gi_ve(o, np.minimum(r(D["b"]) * .8, r(D["t"]) * .8), [(FT(-26, 1.318), .026, 1.1), (FT(-29, 1.272), .030, 1.), (FT(-47, 1.185), .030, .95), (FT(-80, 1.205), .060, .85), (FT(-68, 1.24), .045, .7), (FT(44, 1.240), .036, 1.), (FT(66, 1.215), .050, .85), (FT(20, 1.095), .026, .8), (FT(70, 1.12), .032, .8), (FT(27, 1.300), .020, .8), (FT(13, 1.296), .015, .7), (FT(-38, 1.050), .024, .95), (FT(-12, 1.056), .015, .8), (FT(15, 1.046), .016, .9), (FT(46, 1.052), .026, 1.), (FT(80, 1.048), .026, .85)], .015, 3)
    paint(o, "sang_", np.r_[khac_.sang, np.zeros(n - q)] * .8); ve_mau(o, [FT(2.5, 1.336), FT(12, 1.290), FT(47, 1.262)], (.0075, .0085, .0060), seed=4, bui=5); sac_do(o, r(D["d"]), True, r(D["b"]))
    dd = kc(P, D0) - .0145; mon(o, 2.2 * DAY_, 7. * DAY_, them=.48 * np.exp(-(np.maximum(dd, 0) / .0030) ** 1.4) * (P[:, 1] < 0)); o.data.materials.append(diu(thep("ThepNguc", cu=.12, gi=.12, xuoc=.45, ban=.20))); bao(ten, n); return o


def lung_cao(ten="lung_h"):
    def khac_(P, N, D): e = np.minimum(np.minimum(D["t"], D["d"]), D["b"]); k = ss(.010, .030, e); b, s2 = vet_chem(P, N, 8, (.03, .09), .0015, seed=21); khac_.sang = s2 * .5; return k * (mop(P, N, tam=[FS(-52, 1.22), FS(40, 1.19), FS(-20, 1.30)], r=(.030, .050), seed=8) * .0017 + .00045 * bua(P, 30, 7) + .0011 * fbm(P, 11, 2, seed=9)) + b * .0004 * k - np.exp(-((D["d"] - .0145) / .0011) ** 2) * .0007
    o, D = tam(ten, FS, VS, np.linspace(0, 1, int(350 * NET)), np.linspace(0, 1, int(290 * NET)), wt=(.008, .0034), them=khac_); P = verts(o); q = len(D["t"]); n = len(P); r = lambda a: np.r_[a, np.full(n - q, .02)]
    gi_ve(o, np.minimum(r(D["b"]), r(D["d"]) * 1.4), [(FS(-50, 1.20), .04, .9), (FS(30, 1.12), .035, .9), (FS(60, 1.18), .045, .8), (FS(-75, 1.17), .05, .8), (FS(-60, 1.052), .024, .75), (FS(35, 1.050), .020, .7)], .014, 6); sac_do(o, r(D["d"]), False); paint(o, "sang_", np.r_[khac_.sang, np.zeros(n - q)] * .7); D0 = deu(DEO, 900)[440:860]; mon(o, them=.48 * np.exp(-(np.maximum(kc(P, D0) - .0145, 0) / .0030) ** 1.4) * (P[:, 1] > 0)); o.data.materials.append(diu(thep("ThepLung", cu=.35, gi=.18, xuoc=.45, ban=.35, sang=.86), nen="#7A766F")); bao(ten, n); return o


def nguc_thap(): o, _ = tam("nguc_l", FT, VT, chia(.50, .009, 42), chia_doc(.46, .008, 6, 12, 9), thap=True); return o
def lung_thap(): o, _ = tam("lung_l", FS, VS, chia(.50, .009, 32), chia_doc(.44, .008, 4, 11, 7), wt=(.008, .0034), thap=True); return o


# ------------------------------------------------------------------ vien da o co giap: om mep tren, may chi, ngang ~4.3 cm
def vien_co(thap=False):
    q1 = .665; m = 2 if thap else int(66 * NET) + 2; q = np.linspace(-1, 1, 33 if thap else int(560 * NET)); C = VT["t"](np.abs(q) * q1); C[:, 0] *= np.sign(q) + (q == 0); R = .160 * np.pi / 180; c2 = C * (R, 1); T = nm(np.gradient(VL._mem(c2, 1 if thap else 14), axis=0)); n_ = np.stack([T[:, 1], -T[:, 0]], 1); n_ = n_ * np.where((n_[:, 1] < 0) | (n_[:, 0] * q > 0), 1, -1)[:, None]
    be = .0440 - .012 * ss(.45, 1., np.abs(q)); d = np.array([-.0012, .0055, .5, .93, 1.]) if thap else np.linspace(0, 1, m); dd = (np.where(d < .1, d, d * 1.)[:, None] * np.ones_like(be) if not thap else np.stack([np.full_like(be, a) if a < .1 else a * be for a in d])); dd = dd if thap else -.0012 + d[:, None] * (be + .0012)
    G = c2[None] + n_[None] * dd[..., None]; dg, z = G[..., 0] / R, G[..., 1]; e = be[None] - dd; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c2, axis=0), axis=1))][None].repeat(len(dd), 0)
    if thap: h = .0046 + .0024 * (dd < .003) + .0010 * (np.abs(dd - .0055) < 1e-4) - .0018 * (e < 1e-4)
    else:
        a, chi = khau(e - .0052, s, .0062, .62, .00095); Y = np.stack([s, dd, 0 * s], -1).reshape(-1, 3); g = nhan_da(Y, 60, 3, (0, 1, 0)).reshape(s.shape); h = .0044 + .0030 * np.sqrt(np.maximum(1 - ((dd - .0034) / .0048) ** 2, 0)) - .0009 * np.exp(-((dd - .0092) / .0011) ** 2) - .0024 * (1 - np.sqrt(np.clip(e / .0022, 0, 1))) + a * .0008 + g * .0006 + .0009 * fbm(Y, 42, 3, seed=5).reshape(s.shape) + .0010 * np.exp(-((e - .0105) / .0012) ** 2)
    X = FT(dg, z); N = phap(X); X = X + N * h[..., None]; o = tam2("co_l" if thap else "co_h", X, np.stack([s, -dd], -1), .0046, np.minimum(dd, e), .006 if thap else None)
    if thap: return o
    k = len(o.data.vertices); q_ = chi.size; paint(o, "chi_", np.r_[chi.ravel(), np.zeros(k - q_)][:k]); mon(o, nho=2., to=6.); o.data.materials.append(da("DaCo", ("#211813", "#5A483C", "#8C7667"), mon_=.75, ban=.22)); bao("vien co", k); return o


# ================================================================== 5. ao lot: than binh + co + hai tay ngan
#            zb(ben) zt(truoc) zs(sau) ngang  truoc  sau    mu    y0
_A = np.array([(.985, .985, .985, .1845, .162, .158, 2.0, 0), (1.040, 1.040, 1.040, .183, .160, .157, 2.0, 0), (1.095, 1.095, 1.095, .1715, .1475, .146, 2.0, 0), (1.180, 1.180, 1.180, .177, .164, .149, 2.2, 0), (1.250, 1.250, 1.250, .1825, .1755, .151, 2.35, -.003), (1.320, 1.320, 1.320, .1815, .1745, .1485, 2.42, -.004), (1.385, 1.375, 1.380, .1770, .158, .1420, 2.42, -.002),
    (1.440, 1.415, 1.430, .1710, .136, .1215, 2.36, .001), (1.478, 1.440, 1.462, .1560, .114, .0980, 2.25, .004), (1.498, 1.454, 1.490, .1300, .099, .0890, 2.12, .007), (1.507, 1.462, 1.506, .1060, .0905, .0870, 2.0, .010), (1.517, 1.474, 1.520, .0960, .0850, .0860, 2.0, .010), (1.532, 1.490, 1.536, .0930, .0825, .0860, 2.0, .010), (1.535, 1.4935, 1.5395, .0895, .0790, .0825, 2.0, .010), (1.530, 1.488, 1.534, .0860, .0750, .0790, 2.0, .010), (1.488, 1.462, 1.493, .0740, .0640, .0680, 2.0, .010), (1.470, 1.458, 1.474, .0020, .0020, .0020, 2.0, .010)])
_va = np.r_[0, np.cumsum(np.hypot(np.diff(_A[:, 0]), np.diff(_A[:, 3])) + .004)]; _va /= _va[-1]; _Ad = spline(np.c_[_A], 1500); _vd = np.interp(np.linspace(0, len(_A) - 1, 1500), np.arange(len(_A)), _va)
def AO(g, v):
    """Mat ngoai ao lot: g rad (0 truoc nguc, + ben trai), v 0 day .. 1 long co."""
    k = [np.interp(v, _vd, _Ad[:, i]) for i in range(8)]; s, c = np.sin(g), np.cos(g); r = ((np.abs(s) / k[3]) ** k[6] + (np.abs(c) / np.where(c > 0, k[4], k[5])) ** k[6]) ** (-1 / k[6]); w = np.abs(s) ** 2.2; return np.stack([r * s, k[7] - r * c, k[0] * w + np.where(c > 0, k[1], k[2]) * (1 - w)], -1)


def w_ao(P):
    """Trong so than ao: duoi z 1.30 giong giap; tren do chia cho spine_05, xuong don, co."""
    W = np.c_[w_giap(P), np.zeros((len(P), 4))]; x, z = np.abs(P[:, 0]), P[:, 2]; r = np.hypot(P[:, 0], P[:, 1] - .01); c5 = ss(1.36, 1.46, z); cl = ss(.085, .150, x) * ss(1.33, 1.43, z) * .75; co = ss(1.478, 1.525, z) * ss(.112, .095, r) * .45; W *= (1 - np.maximum(c5, cl))[:, None]; W[:, 5] = np.maximum(c5, cl) - cl; f = W[:, 5] * co; W[:, 5] -= f; W[:, 8] = f; W[:, 6] = cl * (P[:, 0] > 0); W[:, 7] = cl * (P[:, 0] <= 0)
    m = .8 * ss(1.545, 1.475, z) * ss(.075, .10, r) * ss(1.18, 1.30, z) * ss(.185, .15, x); W *= (1 - m)[:, None]; W[:, 4] += m; return W          # phan nam duoi giap di theo giap (spine_04) de khong choc qua khi chay
X_AO = X4 + ["spine_05", "clavicle_l", "clavicle_r", "neck_01"]


def ao_than(thap=False):
    if thap: v = np.delete(_va, 13); n = 34
    else: v = np.linspace(0, 1, int(370 * NET)); n = int(500 * NET)
    g = np.linspace(-np.pi, np.pi, n, False); Gg, Vv = np.meshgrid(g, v); X = AO(Gg, Vv)
    if thap: X = X + phap(X) * (.0026 * (1 - ss(_va[10], _va[11], Vv)))[..., None]
    if not thap:
        so = 30; a = (Gg / 2 / np.pi * so) % 1; r = np.hypot(X[..., 0], X[..., 1]); wd = 2 * np.pi * r / so; d = np.minimum(a, 1 - a) * wd; Q = X.reshape(-1, 3); doc = VL._dai(X, 0); phong = np.sqrt(np.clip(1 - (2 * a - 1) ** 2, 0, 1)); N = phap(X); t_ = np.stack([np.floor(Gg / 2 / np.pi * so) * 3.3, doc * 34, 0 * a], -1); h = .0052 * phong * (.88 + .5 * perlin(t_)) + .0011 * fbm(Q, 26, 3).reshape(a.shape) + .0014 * perlin(np.stack([a * 1.5, doc * 95, np.floor(Gg / 2 / np.pi * so) * 2.7], -1)) * np.exp(-d / .008); c, chi = khau(d, doc, .0060, .6, .0009); mep = ss(.93, .955, Vv); h = h * (1 - ss(_va[10], _va[11], Vv)) + .0008 * c; X = X + N * h[..., None]
    o = vo("ao_l" if thap else "ao_h", X, None, nap=False)
    if thap:          # doan z 1.10 - 1.18 nam kin duoi giap o moi tu the: bo cho nhe
        bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if 1.10 < f.calc_center_median().z < 1.17], context="FACES"); bm.to_mesh(o.data); bm.free(); return o
    mon(o); paint(o, "chi_", chi.ravel() * .8); o.data.materials.append(MAT_AO()); bao("ao than", len(o.data.vertices)); return o


def MAT_AO(): return bpy.data.materials.get("DaAoLot") or da("DaAoLot", ("#120E0B", "#32261E", "#5C4939"), mon_=.40, ban=.35)
TAY_R = .0705
def ao_tay(s, thap=False):
    """Tay ao ngan (s = +1 trai, -1 phai): vong dau nam dung tren than ao, vong cuoi qua khop vai 7 cm, mep gap vao trong va bit toi."""
    J = GOC["upperarm_l"]; A_ = don(GOC["lowerarm_l"] - J); q = 20 if thap else int(230 * NET); a = np.linspace(0, 2 * np.pi, q, False); B = don(np.cross(A_, (0, 1, 0))); B = B * np.sign(B[2]); Y = np.array([0, 1., 0]); Y = don(Y - A_ * (Y @ A_)) * .95; vong = lambda t, r: J + A_ * t + (Y * np.cos(a)[:, None] + B * np.sin(a)[:, None]) * r
    c0 = np.stack([0 * a + .45, .010 + .076 * np.cos(a), 1.402 + .083 * np.sin(a)], 1); R0 = []
    for p in c0: h = AO_BVH.ray_cast(Vector(p), Vector((-1, 0, 0))); R0.append(h[0])
    R0 = np.array(R0) + (-.001, 0, 0); K = np.stack([R0, R0 * .45 + vong(-.012, .083) * .55, vong(.006, .0815), vong(.038, .0755), vong(.070, TAY_R)]); t = np.array([0, .5, 1.1, 1.7, 2.3, 3.1, 4.]) if thap else np.linspace(0, 4, int(150 * NET)); X = np.stack([spline(K[:, i], 401)[np.round(t / 4 * 400).astype(int)] for i in range(q)], 1)
    if thap: c_ = X.mean(1, keepdims=True); d_ = nm(X - c_); X = X + d_ * (np.array([0, .6, 1, 1, 1, 1, .8]) * .0036)[:, None, None]
    if not thap:
        Lg = VL._dai(X, 0); N = nm(np.cross(np.roll(X, -1, 1) - np.roll(X, 1, 1), np.gradient(X, axis=0))); N = N * (1 if (N * (X - X.mean(1, keepdims=True))).sum() > 0 else -1); so = 13; f = (a / 2 / np.pi * so)[None] % 1; f = np.repeat(f, len(X), 0); phong = np.sqrt(np.clip(1 - (2 * f - 1) ** 2, 0, 1)); d = np.minimum(f, 1 - f) * 2 * np.pi * .075 / so; T = t[:, None] / 4; an = np.repeat(a[None], len(X), 0)
        gap = nep_ep((T * .9 + .05).repeat(q, 1), 5, 7 + s, an) * ss(.95, -.4, np.sin(an)); k = np.floor(a / 2 / np.pi * so)[None] * 2.9; h = .0046 * phong * (.85 + .5 * perlin(np.stack([0 * f + k, Lg * 40, 0 * f + s], -1))) * ss(0, .10, T) + .0036 * gap + .0010 * fbm(X.reshape(-1, 3), 30, 3, seed=2 + s).reshape(f.shape) + .0036 * np.exp(-((Lg - .004) / .0042) ** 2); c, chi = khau(d, Lg, .0060, .6, .0009); X = X + N * (h + .0008 * c)[..., None]
    C = J + A_ * .070; cuoi = [C + (X[-1] - C) * .955 + A_ * .003, C + (X[-1] - C) * .90 - A_ * .004, C + (X[-1] - C) * .84 - A_ * .030]; tt = np.r_[t / 4, 1, 1, .9]; X = np.concatenate([X, np.stack(cuoi)], 0); X = X * (s, 1, 1); o = vo(("tay_l" if thap else "tay_h") + "lr"[s < 0], X, None, nap=False); bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); uv = bm.loops.layers.uv.active; n = len(X) * q; r = [bm.verts[n - q + i] for i in range(q)]; f = bm.faces.new(r)
    if f.calc_center_median().dot(Vector((s, 0, -1))) and f.normal @ Vector((A_ * (s, 1, 1)).tolist()) < 0: f.normal_flip()
    f.normal_update()
    if f.normal @ Vector((A_ * (s, 1, 1)).tolist()) < 0: f.normal_flip()
    for l in f.loops: i = l.vert.index % q; l[uv].uv = (.30 + .05 * math.cos(a[i]), .05 * math.sin(a[i]))
    f.smooth = True; bmesh.ops.triangulate(bm, faces=[f]); bm.to_mesh(o.data); bm.free(); o.data.update(); P = verts(o); W = np.zeros((len(P), 11)); W0 = w_ao(np.tile(P[:q], (len(X), 1))); up = np.repeat(ss(-.02, .72, tt), q); W[:, :9] = W0 * (1 - up)[:, None]; W[:, 9 if s > 0 else 10] = up; W[W < .02] = 0; W = _bon(W); set_weights(o, X_AO + ["upperarm_l", "upperarm_r"], W)
    if thap: return o
    mon(o); k = chi.size; paint(o, "chi_", np.r_[chi.ravel() * .8, np.zeros(len(P) - k)]); o.data.materials.append(MAT_AO()); return o


def _bon(W): W = W.copy(); np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); return W / W.sum(1, keepdims=True)


def mat_ngoai(*vat):
    """Nhu mat_cua() nhung chi lay MAT NGOAI cua tam giap: diem gan mep khong bi hut vao mat trong (dai da se chui xuong duoi giap)."""
    V, Fc, k = [], [], 0
    for o in vat:
        P = verts(o); a = o.data.color_attributes.get("mat_"); w = np.ones(len(P), bool)
        if a: c = np.empty(len(P) * 4, np.float32); a.data.foreach_get("color", c); w = c[::4] > .5
        V += P.tolist(); Fc += [tuple(i + k for i in p.vertices) for p in o.data.polygons if w[list(p.vertices)].all()]; k += len(P)
    B = BVHTree.FromPolygons(V, Fc)
    def S(P): r = [B.find_nearest(Vector(p))[:2] for p in np.asarray(P, float)]; return np.array([a for a, _ in r]), np.array([b for _, b in r])
    return S


# ================================================================== 6. dai cheo, khoa, dai hong, dai vai
def khoa_thap(ten, c, t, n, rong, r=.0024, dai=.034, giu=True):
    """Ban thap cua khoa(): khung 16 canh (khoa() co san chi 8 canh, nhin gan ra bat giac)."""
    b = np.cross(n, t); A, Bn = dai / 2, rong / 2 + r * 1.6; a = np.linspace(0, 2 * np.pi, 16, False) + np.pi / 16; x = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .42 * A; y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .42 * Bn; P = c + t * x[:, None] + b * y[:, None] + n * r * .7; T = nm(np.roll(P, -1, 0) - np.roll(P, 1, 0)); w = np.cross(T, n); g = np.linspace(0, 2 * np.pi, 5, False) + .3; X = P[:, None] + w[:, None] * (np.cos(g)[None] * r * 1.22)[..., None] + n * (np.sin(g)[None] * r * 1.05)[..., None]; ds = [vo("k", np.concatenate([X, X[:1]], 0), None, nap=False)]
    q = khoa("k2", c, t, n, rong, r=r, dai=dai, giu=giu, thap=True); bm = bmesh.new(); bm.from_mesh(q.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index < 36], context="VERTS"); bm.to_mesh(q.data); bm.free(); return join(ds + [q], ten)          # bo khung cu (9 vong x 4 dinh), giu kim khoa va vong da


def cat_uv(o, k):
    """Cat dai UV dai cua day_da thap thanh k khuc de xep kin tranh hon."""
    l = o.data.uv_layers.active.data; u = np.empty(len(l) * 2, np.float32); l.foreach_get("uv", u); u = u.reshape(-1, 4, 2); m = u[..., 0].mean(1); L = u[..., 0].max(); h = np.unique(np.round(u[..., 0].min(1), 5)); c = h[np.linspace(0, len(h), k + 1).astype(int)[:-1]]; i = np.searchsorted(c, m) - 1; u[..., 1] += i[:, None] * .08; u[..., 0] -= c[i][:, None]; l.foreach_set("uv", u.ravel()); return o


def day_khoa(S, thap=False):
    """Moi mon da + khoa nam tren giap. Tra ve dict ten -> vat."""
    R = {}; k = "_l" if thap else "_h"; dn = lambda t: dict(thap=True) if thap else dict(mat=t); DD = None if thap else (bpy.data.materials.get("DaDeo") or da("DaDeo", ("#1C1410", "#4A382D", "#80664F"), mon_=.55, ban=.25)); TK = None if thap else thep("ThepKhoa", cu=.9, gi=.55, sang=.70); mk = lambda: dict(thap=True) if thap else dict(mat=TK, mat_da=DD)
    R["deo"] = day_da("deo" + k, DEO, .0290, .0034, S=S, kin=True, **(dict(thap=True, doan=62) if thap else dict(mat=DD)))
    global XD_
    if not thap: XD_ = verts(R["deo"])[: (len(R["deo"].data.vertices) // 29) * 29].reshape(-1, 29, 3)
    elif "XD_" in globals():          # lay mau thang tu ban cao: mep khong bi gay khuc
        bpy.data.objects.remove(R["deo"]); i = np.linspace(0, len(XD_) - 1, 73).round().astype(int); R["deo"] = o = vo("deo_l", XD_[i][:, [0, 3, 14, 25, 28]], None, kin=False, nap=False); P = verts(o); o.data.flip_normals() if (normals(o)[2::5] * S(P[2::5])[1]).sum() < 0 else None
    if thap: cat_uv(R["deo"], 4)
    def tren(p, doc, len_, cao=.0036): Q, Nq = S(np.atleast_2d(p)); t = nm(np.asarray(doc, float)); return Q[0] + Nq[0] * cao, Nq[0], nm(t - Nq[0] * (t @ Nq[0]))
    c, n, t = tren(KHOA_, (.62, -.08, -.78), 0); R["khoa"] = khoa_thap("khoa_l", c, t, n, .0290) if thap else khoa("khoa_h", c, t, n, .0290, r=.0024, dai=.034, **mk())
    c, n, t = tren(MOC_, (.68, .05, -.70), 0, .0030); b = np.cross(n, t); H = .0165          # vong da giu, om ngang dai, va luoi dai thong xuong
    vg = np.array([c + b * x + n * y for x, y in ((-H, -.001), (-H, .0040), (-.012, .0056), (.012, .0056), (H, .0040), (H, -.001))]); R["vong"] = day_da("vong" + k, vg, .0130, .0026, ngoai=lambda P: nm((P - c) - t * ((P - c) @ t)[:, None] + n * .006), chi=False, **(dict(thap=True, doan=5) if thap else dict(mat=DD)))
    g = c + n * .0060; xu = np.array([(0, 0, .012), (.001, 0, -.004), (.002, -.0015, -.024), (.0005, -.001, -.044), (-.001, .0015, -.060)]); R["luoi"] = day_da("luoi" + k, g + xu + n * np.array([-.004, .002, .003, .0022, .001])[:, None], .0215, .0030, ngoai=n, duoi="nhon", treo=True, **(dict(thap=True, doan=5) if thap else dict(mat=DD, lo=(.020, 2, .015))))
    def om_mat(o, c, n):          # uon khoa theo do cong cua giap: moi diem giu do cao tren mat, chi doi cho theo mat
        def f(P, N): h = (P - c) @ n; Q, Nq = S(P - np.outer(h, n)); return Q + Nq * h[:, None]
        deform(o, f); return o
    for s in (1, -1):          # dai hong co khoa, noi giap lung voi giap nguc: dai chui ra tu duoi mep giap nguc (97.5 do) roi cai khoa nam bet tren giap lung, tu truoc nhin khong lo ra ngoai bong nguoi
        P_ = lambda d: F(np.radians(s * d), 1.172); R["hong%d" % s] = day_da("hong%d" % s + k, np.stack([P_(d) for d in np.linspace(98.6, 125, 7)]), .0230, .0030, S=S, duoi="nhon", **(dict(thap=True, doan=8) if thap else dict(mat=DD, seed=s + 3))); c, n, t = tren(P_(109), P_(113) - P_(105), 0, 0.); R["kh%d" % s] = om_mat(khoa("kh%d" % s + k, c + n * .0013, t, n, .0230, r=.0017, dai=.026, giu=False, **mk()), c, n)
    C = np.array([(.108, -.098, 1.452), (.112, -.066, 1.480), (.112, -.020, 1.503), (.110, .030, 1.503), (.108, .070, 1.483), (.104, .098, 1.455)]); R["vai"] = day_da("vai" + k, C, .0290, .0034, S=S, dau="nhon", duoi="nhon", **(dict(thap=True, doan=8) if thap else dict(mat=DD, seed=9)))
    return R


# ================================================================== 7. khan xanh: hai vong quanh co, nut that, hai duoi
def mau_theo(C, V_, m):
    """Noi suy cac cot V_ (k, d) cho tung diem khoa C theo do dai -> (P (m, 3), V (m, d))."""
    D = spline(C, 60 * len(C)); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]; t = np.linspace(0, L[-1], m); i = np.interp(t, L, np.linspace(0, len(C) - 1, len(D))); D = np.stack([np.interp(t, L, D[:, k]) for k in range(3)], 1); W = spline(np.asarray(V_, float), 60 * len(C)); return D, np.stack([np.interp(i, np.linspace(0, len(C) - 1, len(W)), W[:, k]) for k in range(W.shape[1])], 1), t


def dai_khan(ten, C, Nk, w, day, thap, seed=0, nep=3., sau=.0036, m=40, q=11, mat=None):
    """Dai vai cuon det chay theo C, phap tuyen khoa Nk, rong w va day `day` tai tung diem khoa. Nep chay doc dai, lan sang nhau. Thap: chi mat ngoai + hai mep."""
    C = np.asarray(C, float); k = len(C); P, W, t = mau_theo(C, np.c_[Nk, np.broadcast_to(w, k), np.broadcast_to(day, k)], m if thap else int(np.linalg.norm(np.diff(C, axis=0), axis=1).sum() / .0013 * NET)); T = nm(np.gradient(P, axis=0)); N = nm(W[:, :3]); N = nm(N - T * (N * T).sum(1)[:, None]); B = np.cross(T, N)
    a = np.linspace(np.radians(-38), np.radians(218), q) if thap else np.linspace(0, 2 * np.pi, int(110 * NET), False); x = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .75; y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .62; tt = t[:, None]; X_ = np.broadcast_to(x, (len(t), len(a))); Z = lambda f, g, s: perlin(np.stack([tt * f + 0 * X_, X_ * g, 0 * X_ + seed * 1.7 + s], -1))
    f = np.pi * nep * X_ + 5.5 * Z(5, .45, 0) + 1.8 * np.sin(tt * 9 + seed); h = (gon(f, .05) * (.55 + 1.9 * Z(6, .9, 2)).clip(.05, 1.5) + (.34 * gon(2.1 * f + 5 * Z(13, 1.2, 5), .06) * (.5 + 1.6 * Z(10, 1.5, 9)).clip(0, 1.2) + .55 * Z(22, 2.2, 11)) * (0 if thap else 1) + .45 * Z(8, .7, 13)) * sau * ss(-.35, .45, np.sin(a)) * (.85 if thap else 1.); r = 1 + .16 * Z(12, .2, 7); X = P[:, None] + B[:, None] * (X_ * r * W[:, 3:4] / 2)[..., None] + N[:, None] * (y[None] * W[:, 4:5] / 2 + h)[..., None]; o = vo(ten, X[:, ::-1], None, kin=not thap, nap=not thap)
    if thap:
        if (normals(o).reshape(X.shape) * N[:, None]).sum() < 0: o.data.flip_normals()
        return o
    ve_uv(o, np.r_[(X_ * W[:, 3:4] / 2)[:, ::-1].ravel(), np.zeros(len(o.data.vertices) - X_.size)], np.r_[(tt + 0 * X_).ravel(), np.zeros(len(o.data.vertices) - X_.size)]); ve_nep(o, np.r_[(h / sau * .9 - .1)[:, ::-1].ravel(), np.zeros(len(o.data.vertices) - X_.size)]); mon(o, to=9); o.data.materials.append(mat or MAT_KHAN()); return o


def MAT_KHAN():
    """Vai xanh cua thu vien, giam do dam (.82) va sang len (1.12) cho dung mau xanh da phien bac cua khan trong tranh."""
    m = bpy.data.materials.get("VaiKhan")
    if not m: m = it_bong(vai_xanh("VaiKhan", xo=.55, ban=.18, sang=.95)); t = m.node_tree; p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED"); h = t.nodes.new("ShaderNodeHueSaturation"); h.inputs["Saturation"].default_value = .82; h.inputs["Value"].default_value = 1.12; t.links.new(p.inputs["Base Color"].links[0].from_socket, h.inputs["Color"]); t.links.new(h.outputs[0], p.inputs["Base Color"])
    return m
NUT = np.array([-.134, -.139, 1.432]); NUT_N = don((-.42, -.86, .26))
VONG_A = [(-.128, -.128, 1.434), (-.098, -.149, 1.426), (-.050, -.1665, 1.415), (.000, -.171, 1.413), (.050, -.1615, 1.422), (.090, -.133, 1.451), (.117, -.084, 1.481), (.126, -.025, 1.503), (.118, .038, 1.516), (.082, .092, 1.514), (.0, .116, 1.506), (-.082, .092, 1.514), (-.120, .036, 1.517), (-.130, -.025, 1.508), (-.132, -.080, 1.482), (-.130, -.122, 1.446)]
VONG_AN = [(-.4, -.85, .3), (-.3, -.85, .4), (-.12, -.85, .5), (0, -.85, .52), (.15, -.84, .52), (.35, -.75, .55), (.55, -.5, .65), (.6, -.1, .8), (.5, .35, .8), (.3, .6, .7), (0, .7, .7), (-.3, .6, .7), (-.5, .35, .8), (-.6, -.1, .8), (-.55, -.5, .65), (-.42, -.84, .3)]
VONG_B = [(-.137, -.133, 1.434), (-.118, -.127, 1.444), (-.088, -.128, 1.448), (-.044, -.136, 1.446), (.000, -.139, 1.446), (.044, -.128, 1.452), (.078, -.100, 1.470), (.098, -.058, 1.496), (.104, -.010, 1.514), (.098, .038, 1.524), (.066, .082, 1.524), (.0, .100, 1.518), (-.066, .082, 1.524), (-.100, .036, 1.525), (-.108, -.012, 1.517), (-.112, -.064, 1.496), (-.122, -.106, 1.462), (-.131, -.130, 1.436)]
VONG_BN = [(-.35, -.7, .6), (-.3, -.6, .75), (-.2, -.55, .8), (-.1, -.55, .85), (0, -.55, .85), (.1, -.55, .85), (.3, -.45, .85), (.45, -.25, .85), (.5, 0, .85), (.4, .3, .85), (.2, .5, .85), (0, .55, .85), (-.2, .5, .85), (-.4, .3, .85), (-.5, 0, .85), (-.45, -.3, .85), (-.35, -.6, .7), (-.42, -.8, .4)]


def nut(thap=False):
    """Nut that: mot cuc vai vo + mot dai quan cheo ngang mat nut."""
    n = NUT_N; U = don(np.array([0, 0, 1.]) - n * n[2]); R = np.cross(U, n); q, m = (12, 7) if thap else (int(200 * NET), int(130 * NET)); a = np.linspace(0, 2 * np.pi, q, False); b = np.linspace(-1.35, 1.35, m); A_, B_ = np.meshgrid(a, b); f = 5 * A_ + 2.2 * np.sin(2 * B_ + 1) + 1.6 * perlin(np.stack([np.cos(A_) * 1.5, np.sin(A_) * 1.5, B_ * 1.4 + 4], -1)); h = gon(f, .04); r = 1 + .085 * h * np.cos(B_) * (.5 if thap else 1) + .10 * np.sin(2 * A_ + .6)
    X = NUT + R * (np.cos(B_) * np.cos(A_) * r * .0265)[..., None] + n * (np.sin(B_) * .0190)[..., None] + U * (np.cos(B_) * np.sin(A_) * r * .0235)[..., None]; o = vo("nut_l" if thap else "nut_h", X, None)
    if not thap: ve_nep(o, h.ravel()); mon(o, to=9); o.data.materials.append(MAT_KHAN())
    D = don(U * .80 + R * .60); g = np.radians([-28, 10, 50, 90, 130, 170, 208]); o2 = dai_khan("quan_l" if thap else "quan_h", [NUT + D * math.cos(x) * .0285 + n * math.sin(x) * .0235 for x in g], [D * math.cos(x) + n * math.sin(x) for x in g], .025, .0085, thap, 5, 2., .0026, m=9, q=8); return [o, o2]


DUOI = (dict(x=(-.136, -.148, -.150, -.149), z=(1.426, 1.372, 1.300, 1.228), w=(.026, .043, .050, .046), ho=.0105, seed=2), dict(x=(-.146, -.167, -.171, -.170), z=(1.428, 1.380, 1.325, 1.268), w=(.022, .036, .041, .038), ho=.0065, seed=5))
def duoi(i, thap=False):
    """Mot duoi khan (i = 0 dai o tren, 1 ngan o duoi): treo tu nut, ap vao suon nguc phai, nep doc. Hang 0 = dau tren."""
    K = DUOI[i]; m, n = (19, 9) if thap else (int(300 * NET), int(110 * NET)); v = np.linspace(0, 1, m); u = np.linspace(-1, 1, n); c = lambda k: spline(np.array(K[k])[:, None], 400)[np.round(v * 399).astype(int), 0]; x, z, w = c("x"), c("z"), c("w"); g = np.radians(np.linspace(-75, -20, 200)); X0, T0_ = [], []
    for a, b in zip(x, z): Q = F(g, np.full(200, min(b, 1.405))); y_ = lambda k: np.array([k, np.interp(k, Q[:, 0], Q[:, 1]), b]); X0.append(y_(a)); T0_.append(nm(y_(a + .012) - y_(a - .012)))
    X0, T_ = np.array(X0), np.array(T0_); N = nm(np.cross(T_, (0, 0, 1))); N = N * np.sign(-N[:, 1:2]); W, V_ = np.meshgrid(u, v); s = K["seed"]; p = lambda f, g_, q: perlin(np.stack([W * f, V_ * g_, 0 * W + s * 2.3 + q], -1)); ph = np.pi * (1.55 + .7 * ss(.45, .0, V_)) * W + 3.6 * p(.6, 1.7, 0) + s * 1.7; h = gon(ph, .05) * (.45 + .55 * ss(.95, .05, V_)) * (.75 + 1.5 * p(1., 2.4, 3)).clip(.1, 1.6) + (0 if thap else 1) * (.22 * gon(2.3 * ph + 5 * p(1, 4, 6), .06) * ss(.7, .1, V_) + .40 * p(1.6, 6, 12))
    noi = NUT[1] + .004 + (N[:, 1] * 0); nga = ss(0, .30, v); y = X0[:, 1] * nga + noi * (1 - nga); X0[:, 1] = VL._mem(y, 3 if thap else 400); amp = .0052 * (.85 if thap else 1.); X = X0[:, None] + T_[:, None] * (W * (1 + .05 * p(.1, 5, 9)) * w[:, None] / 2)[..., None] + N[:, None] * (K["ho"] + .004 + .0040 * p(.5, 2.2, 8) * V_ + h * amp - .004 * W ** 2)[..., None]
    o = grid(("duoi%d" % i) + ("_l" if thap else "_h"), X)
    if (normals(o) * np.repeat(N, n, 0)).sum() < 0: o.data.flip_normals()
    if thap: return o
    ve_uv(o, (W * w[:, None] / 2).ravel(), (V_ * .2).ravel()); ve_nep(o, (h * .9 - .05).ravel()); mon(o, to=10); o.data.materials.append(MAT_KHAN()); return o


def w_khan(o, kieu):
    P = verts(o); n = ["spine_04", "spine_05", "neck_01", "scarf_01", "scarf_02"]; W = np.zeros((len(P), 5)); z = P[:, 2]
    if kieu == "nut": W[:, 1] = 1
    elif kieu == "duoi": a = ss(1.425, 1.385, z); b = ss(1.350, 1.295, z); W[:, 1] = 1 - a; W[:, 3] = a * (1 - b); W[:, 4] = a * b
    else: g = np.exp(-(np.linalg.norm(P - NUT, axis=1) / .05) ** 2); a = np.maximum((ss(1.44, 1.53, z) * .55 + .15) if o.name.startswith("va") else (ss(1.42, 1.52, z) * .60 + .30), g); c = .30 * ss(1.50, 1.54, z) * (kieu == "vong"); W[:, 0] = 1 - a; W[:, 1] = a * (1 - c); W[:, 2] = a * c
    return set_weights(o, n, W)


# ================================================================== 8. dung ca bo
def dung(thap):
    """Tra ve dict nhom -> danh sach vat (da gan trong so)."""
    global AO_BVH, S_
    if not thap or "S_" not in globals():
        t = ao_than(True); AO_BVH = BVHTree.FromPolygons(verts(t).tolist(), [tuple(p.vertices) for p in t.data.polygons]); a, b, c = nguc_thap(), lung_thap(), vien_co(True); S_ = mat_ngoai(a, b, c, t); [bpy.data.objects.remove(x) for x in (a, b, c, t)]
    G = dict(nguc=[nguc_thap() if thap else nguc_cao()], lung=[lung_thap() if thap else lung_cao()], co=[vien_co(thap)], ao=[ao_than(thap)]); [gan_giap(o) for k in ("nguc", "lung", "co") for o in G[k]]; set_weights(G["ao"][0], X_AO, _bon(w_ao(verts(G["ao"][0])))); G["tay"] = [ao_tay(1, thap), ao_tay(-1, thap)]; bao("ao tay")
    D = day_khoa(S_, thap); [gan_giap(o) for o in D.values()]; G["deo"] = [D["deo"]]; G["khoa"] = [D["khoa"]]; G["vong"] = [D["vong"]]; G["luoi"] = [D["luoi"]]; G["hong"] = [D["hong1"], D["hong-1"], D["vai"]]; G["kh"] = [D["kh1"], D["kh-1"]]; bao("day da")
    A = dai_khan("va" + "hl"[thap], VONG_A, VONG_AN, [.030, .040, .046, .048, .048, .046, .044, .042, .042, .042, .042, .042, .042, .042, .038, .028], .0125, thap, 1, 1.9, .0036, m=52, q=14); B = dai_khan("vb" + "hl"[thap], VONG_B, VONG_BN, [.018, .028, .036, .044, .046, .046, .044, .042, .040, .040, .040, .040, .040, .040, .040, .034, .026, .018], .0130, thap, 3, 1.7, .0036, m=46, q=13); w_khan(A, "vong"); w_khan(B, "vong"); N = nut(thap); [w_khan(o, "nut") for o in N]; T = [duoi(0, thap), duoi(1, thap)]; [w_khan(o, "duoi") for o in T]; G.update(va=[A], vb=[B], nut=N, duoi=T); bao("khan"); return G


# ================================================================== 9. nuong
def nuong(ten, nhom, size, cage=.008, ao=32, uv=None, **k):
    """Nhu nuong_tach() nhung moi nhom co ti le UV rieng va dau 'vat_' de tach lai thanh nhieu vat. nhom: (ma vat, ti le uv, [thap], [cao]). uv: ham xep UV rieng, None = tu xep."""
    L, H = [], []
    for i, (ma, tl, lo, hi) in enumerate(nhom):
        for o in lo:
            n = len(o.data.vertices); o.data.attributes.new("lech_", "FLOAT", "POINT").data.foreach_set("value", np.full(n, i * 2.5, np.float32)); q = len(o.data.polygons); o.data.attributes.new("vat_", "INT", "FACE").data.foreach_set("value", np.full(q, ma, np.int32)); tr = np.full(q, tl, np.float32); mt = o.data.color_attributes.get("mat_")
            if mt: c = np.empty(n * 4, np.float32); mt.data.foreach_get("color", c); w = c[::4] < .5; tr[[bool(w[list(p.vertices)].all()) for p in o.data.polygons]] *= .42          # mat trong giap khuat: it cho trong tranh
            o.data.attributes.new("tl_", "FLOAT", "FACE").data.foreach_set("value", tr); deform(o, lambda P, N: P + (i * 2.5, 0, 0)); L.append(o)
        for o in hi: o.location.x += i * 2.5; H.append(o)
    lo = join(L, ten); bpy.context.view_layer.update(); me = lo.data
    if uv is None:
        for q in bpy.context.view_layer.objects: q.select_set(q == lo)
        bpy.context.view_layer.objects.active = lo; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode="OBJECT"); me = lo.data
        t = np.empty(len(me.polygons), np.float32); me.attributes["tl_"].data.foreach_get("value", t); c = np.empty(len(me.polygons), np.int32); me.polygons.foreach_get("loop_total", c); u = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2) * np.repeat(t, c)[:, None]; me.uv_layers.active.data.foreach_set("uv", u.ravel())
        bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=.003, rotate=True, rotate_method="CARDINAL", shape_method="CONCAVE"); bpy.ops.object.mode_set(mode="OBJECT"); me = lo.data
    bake(lo, H, ten, size, cage, ao, **k); x = np.empty(len(me.vertices), np.float32); lo.data.attributes["lech_"].data.foreach_get("value", x); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0)))
    for a in ("lech_", "tl_"): lo.data.attributes.remove(lo.data.attributes[a])
    for i, (_, _, _, hi) in enumerate(nhom):
        for o in hi: o.location.x -= i * 2.5
    bpy.context.view_layer.update(); return lo


def tach_vat(lo, ten):
    """Tach vat da nuong theo dau 'vat_' -> danh sach vat ten[ma]."""
    R = []
    for ma, t in enumerate(ten):
        o = copy(lo, t); o.data.name = t; bm = bmesh.new(); bm.from_mesh(o.data); l = bm.faces.layers.int["vat_"]; bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[l] != ma], context="FACES"); bm.to_mesh(o.data); bm.free(); o.data.attributes.remove(o.data.attributes["vat_"]); R.append(o)
    bpy.data.objects.remove(lo); return R


def o_uv(o, x, y, w, h, lat=False):
    """Dat UV cua o vua khit o chu nhat (x, y, w, h) trong tranh. lat: dao chieu doc (hang 0 cua grid() nam tren)."""
    l = o.data.uv_layers.active.data; u = np.empty(len(l) * 2, np.float32); l.foreach_get("uv", u); u = u.reshape(-1, 2); a, b = u.min(0), u.max(0); u = (u - a) / (b - a)
    if lat: u[:, 1] = 1 - u[:, 1]
    l.foreach_set("uv", (u * (w, h) + (x, y)).astype(np.float32).ravel())


def rach_duoi(w, h, W, H, luoi_, khe, seed):
    """Mat na duoi khan: vai luoi nhon dai ngan (luoi_: (x giua, nua rong, do hut len) theo ti le / met), khe toac doc (x, dai met, rong met), mep xo soi doc. Tra ve (A, D) nhu rach(), hang 0 = mep tren."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32); x = (x + .5) / w; y = (y + .5) / h * H; sx = w / W; n = lambda lx, ly, s, p=1.2: nhieu2(h, w, max(lx * sx, .6), max(ly * h / H, .6), seed * 10 + s, p)
    d = np.full(x.shape, 9., np.float32); xs = x + .035 * n(.02, .05, 1) * ss(H * .4, H, y); z = np.full(x.shape, H * .60)
    for c, r, hut in luoi_: q = np.clip(1 - np.abs(xs - c) / r, 0, 1); z = np.maximum(z, H - hut - (H * .40 - hut) * (1 - q ** .55))
    d = (z - y) * .45; d = np.minimum(d, np.minimum(x, 1 - x) * W - .0008 - .0009 * np.abs(n(.0012, .006, 2)))
    for a, l, r in khe: t = np.clip((y - (H - l)) / l, 0, 1); d = np.minimum(d, np.where(y > H - l, np.abs(xs - a) * W - r * t ** .8, 9))
    d = d + .0007 * n(.002, .003, 3); s = n(.0007, .020, 4, 1.); A = np.clip(d * sx + .5, 0, 1); soi = np.where(s > .9, .0050 + .008 * ss(.9, 2.4, s), 0); A = np.maximum(A, np.clip((d + soi) * sx, 0, 1) * (y > H * .35) * .9); A[-2:] = 0; A[:, :2] = A[:, -2:] = 0; return A.astype(np.float32), d.astype(np.float32)


def dan_alpha(ten, A, D, o):
    """Nhu ghep_alpha() nhung vien xo hep (1 mm) hop voi manh vai nho."""
    p = os.path.join(TEX, ten + "_BC.png"); i = bpy.data.images.load(p, check_existing=False); B = pixels(i).copy(); bpy.data.images.remove(i); S = B.shape[0]; x, y, w, h = (int(round(k * S)) for k in o); d = phong2(D, h, w)[::-1]; a = phong2(A, h, w)[::-1]; c = B[y:y + h, x:x + w, :3]; vm = ss(.0011, .0001, d) * (a > .3); c = c * (1 - .30 * ss(.010, .001, d) * (1 - vm))[..., None]; B[y:y + h, x:x + w, :3] = c + (c * 1.22 + .03 - c) * vm[..., None] * .7; k = 4; B[max(y - k, 0):y + h + k, max(x - k, 0):x + w + k, 3] = 0; B[y:y + h, x:x + w, 3] = a; array_png(ten + "_BC", B); [j.reload() for j in bpy.data.images if j.filepath and os.path.basename(j.filepath) == ten + "_BC.png"]


O_DUOI = ((.006, .470, .235, .524), (.250, .470, .200, .524))
def hoan_thanh(size):
    """Dung ban cao + ban thap, nuong hai bo anh (than: thep, da, ao | khan: vai xanh co alpha), tra ve cac vat cuoi."""
    H = dung(False); L = dung(True); print("tam giac thap:", {k: sum(tris(o) for o in v) for k, v in L.items()}, sum(tris(o) for v in L.values() for o in v)); N = lambda k: [o for x in k.split() for o in L[x]], lambda k: [o for x in k.split() for o in H[x]]
    g = lambda ma, tl, k: (ma, tl, N[0](k), N[1](k)); V = nuong("than", [g(0, 1.12, "nguc"), g(0, .85, "lung"), g(0, 1.12, "co"), g(1, .62, "ao"), g(1, .80, "tay"), g(2, 1.05, "deo"), g(2, 1.5, "khoa"), g(2, 1.4, "vong"), g(2, 1.4, "luoi"), g(0, .9, "hong"), g(0, 1.2, "kh")], size, .008, 32); [bpy.data.objects.remove(o) for k, v in H.items() if k not in ("va", "vb", "nut", "duoi") for o in v]
    o_uv(L["va"][0], .004, .004, .992, .235); o_uv(L["vb"][0], .004, .247, .992, .212); o_uv(L["nut"][0], .462, .470, .530, .255); o_uv(L["nut"][1], .462, .737, .530, .257); [o_uv(o, *O_DUOI[i], lat=True) for i, o in enumerate(L["duoi"])]
    s2 = size // 2; K = nuong("khan", [(0, 1, [L["va"][0]], [H["va"][0]]), (0, 1, [L["vb"][0]], [H["vb"][0]]), (0, 1, L["nut"], H["nut"]), (1, 1, [L["duoi"][0]], [H["duoi"][0]]), (1, 1, [L["duoi"][1]], [H["duoi"][1]])], s2, .013, 32, uv=1, alpha=True, two_sided=True); [bpy.data.objects.remove(o) for k in ("va", "vb", "nut", "duoi") for o in H[k]]
    RD = (([(.20, .22, .034), (.50, .20, .0), (.80, .24, .022)], [(.345, .088, .0022), (.655, .062, .0018)]), ([(.26, .28, .012), (.72, .30, .030)], [(.50, .070, .0024)]))
    for i, (lu, kh) in enumerate(RD): q = O_DUOI[i]; W_, H_ = DUOI[i]["w"][2], DUOI[i]["z"][0] - DUOI[i]["z"][3]; dan_alpha("khan", *rach_duoi(int(q[2] * s2), int(q[3] * s2), W_, H_, lu, kh, 3 + i), q)
    it_bong(K.data.materials[0]); vong, d = tach_vat(K, ["HH_khan", "HH_duoi"]); d2 = copy(d); deform(d2, lambda P, N: P - N * .0028); d2.data.flip_normals(); K = join([vong, d, d2], "HH_khan"); return tach_vat(V, ["HH_giap_nguc", "HH_ao_lot", "HH_dai_deo"]) + [K]


GOC_CHUP = dict(truoc=dict(center=(.018, 0, 1.24), width=.72), ben=dict(center=(0, 0, 1.24), width=.72, dir=(-1, 0, 0)), sau=dict(center=(.018, 0, 1.24), width=.72, dir=(0, 1, 0)), trai=dict(center=(0, 0, 1.24), width=.72, dir=(1, 0, 0)), cheo=dict(center=(0, 0, 1.24), width=.70, dir=(-.62, -1, .16)), cheo2=dict(center=(0, 0, 1.24), width=.70, dir=(.7, -1, .16)), can=dict(center=(-.03, -.1, 1.33), width=.32, dir=(-.15, -1, .1)), khan=dict(center=(-.10, -.1, 1.38), width=.30, dir=(-.6, -1, .15)), tren=dict(center=(0, 0, 1.40), width=.55, dir=(-.15, -.7, 1.)), duoi=dict(center=(0, 0, 1.08), width=.48, dir=(-.2, -1, -.35)), nach=dict(center=(-.17, 0, 1.33), width=.34, dir=(-1, -.55, .05)),
    ctruoc=dict(center=(0, 0, 1.10), width=.80, dir=(-.30, -1, .06), the="chien"), csau=dict(center=(0, 0, 1.12), width=.80, dir=(.4, 1, .2), the="chien"), cben=dict(center=(0, 0, 1.12), width=.80, dir=(-1, -.25, .1), the="chien"), chtruoc=dict(center=(0, -.05, 1.2), width=.80, dir=(-.3, -1, .06), the="chay"), chsau=dict(center=(0, 0, 1.2), width=.80, dir=(.4, 1, .2), the="chay"), chben=dict(center=(0, 0, 1.2), width=.80, dir=(-1, -.2, .1), the="chay"), chtrai=dict(center=(0, 0, 1.2), width=.80, dir=(1, -.2, .1), the="chay"), goc=dict(center=(0, 0, 1.24), width=.80, the="goc"))


def chup(ds, bo=("than", "dau", "choang", "tay", "vat")):
    G = ghost(skip=bo) if bo is not None else []
    for a in ds:
        if a in VIEW: shoot("_than_" + a, a, 1000)
        else: shoot("_than_" + a, px=1000, **GOC_CHUP[a])
    for o in G: bpy.data.objects.remove(o)


if __name__ == "__main__":
    reset()
    if KIEU == "xem": dung(False); chup(ANH_ or ["front", "truoc"])
    elif KIEU == "lap":          # xem cung cac bo phan da xong cua nguoi khac
        co = [b for b in ("than", "vat", "tay", "chan", "dau", "vu_khi", "choang") if load_part(b)]; print("co:", co); chup(ANH_ or ["front"], [b for b in co])
    elif KIEU == "thap": dung(True); [o.data.materials.append(it_bong(Nut("x").xong((.35, .34, .33), .6))) for o in bpy.data.objects if o.type == "MESH" and not o.data.materials]; print(sum(tris(o) for o in bpy.data.objects if o.type == "MESH")); chup(ANH_ or ["truoc", "ben"])
    else:
        V_ = hoan_thanh(1024 if KIEU == "nhanh" else 2048)
        if KIEU != "nhanh": finish("than", V_, 15000)
        chup(ANH_ or ["front", "side", "rear"])
    bao("xong")
