"""tay: hai canh tay Khai Hoang - giap vai dau su tu dong "chay" (nan rieng theo anh chinh), ba la giap sat bap tay voi MOT dai vang, ao xich, op khuyu sat, bao tay vang cham cuon, gang da nam chuoi dao.
Nan ben TRAI (+X) roi soi guong sang phai, ben phai mop meo hon. Dau su tu: nan khoi (nan_su_tu) -> got net -> chia min -> khac soi theo tung lon, nep nhan, vet chem (chi_tiet) -> nuong -> nhuom gi trong khe (gi_khe).
Chay:  python chay.py bo_phan/tay.py            nuong day du va luu parts/tay.blend
       python chay.py bo_phan/tay.py anh        nhu tren, them anh kiem tra anh/_tay_*.png
       python chay.py bo_phan/tay.py xem        chi dung ban cao de ngam, khong nuong"""
import kim_loai
from kim_loai import *
import long_vai as lv
from long_vai import vanh_long, mang_long, guong_x
reset()
ARGS = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
XEM = "xem" in ARGS; CO = next((int(a) for a in ARGS if a.isdigit()), 2048)
nm = lambda v: np.asarray(v, float) / (np.linalg.norm(np.asarray(v, float), axis=-1, keepdims=True) + 1e-12)
vg = lambda v, a: np.asarray(v, float) - np.asarray(a, float) * (np.asarray(v, float) * a).sum(-1, keepdims=True)
R = math.radians; VAI, KH, CT, TAM = (A3(*p) for p in ARM[1:]); LG = PAULDRON
MANH = []           # (ten, low, [high], {xuong: trong so} hoac list xuong cho skin)


# ================================================================== may dung manh giap: mat tham so S(u, v) + do cao h, ban cao va ban thap cung mot cong thuc
def cot(n, a=0., b=1., gap0=(), gap1=()):
    """Day tham so (x, chim): n diem deu a..b, them cac nac gap vao trong o hai dau: gap = ((x, chim), ...)."""
    return np.array([*gap0, *[(x, 0.) for x in np.linspace(a, b, n)], *gap1], float)


def manh(ten, S, U, V, h=None, ngoai=None, mat=None, kin=False, thap=False):
    """Luoi (V hang, U cot). S(u, v) -> diem; h(u, v, P, N) -> m hoac (m, {thuoc tinh: mang}); ngoai(P) -> huong ra ngoai. Tra ve vat; o['u'], o['v'] nam trong DL[ten]."""
    U, V = (np.asarray(x, float) for x in (U, V)); U = U if U.ndim == 2 else np.stack([U, U * 0], 1); V = V if V.ndim == 2 else np.stack([V, V * 0], 1); u, v = np.meshgrid(U[:, 0], V[:, 0]); chim = np.maximum(*np.meshgrid(U[:, 1], V[:, 1])); e = 1e-4
    X = S(u, v); vc = v.clip(.004, .996); du = S(u + e, vc) - S(u - e, vc); dv = S(u, vc + e) - S(u, vc - e); N = nm(np.cross(du, dv)); lat = (N * ngoai(X)).sum(-1).mean() < 0; N = -N if lat else N; at = {}
    if h is not None: H = h(u, v, X, N); H, at = H if isinstance(H, tuple) else (H, {}); X = X + N * H[..., None]
    P = X - N * chim[..., None]; n, m = u.shape; j = np.arange(m if kin else m - 1); i = np.arange(n - 1)[:, None]; k = (j + 1) % m; q = np.stack([i * m + j, i * m + k, (i + 1) * m + k, (i + 1) * m + j], -1).reshape(-1, 4); q = q[:, ::-1] if lat else q
    o = luoi(ten, P.reshape(-1, 3), q, mat); DL[ten] = (u.ravel(), v.ravel(), q)
    for t, x in at.items():
        if t != "them": paint(o, t, np.broadcast_to(x, u.shape).ravel())
    DL[ten + "_them"] = np.broadcast_to(at["them"], u.shape).ravel() if "them" in at else None
    if thap:
        A = np.concatenate([P, P[:, :1]], 1) if kin else P; su = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=1), axis=-1).mean(0))]; sv = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=-1).mean(1))]; a, b, c, d = (np.broadcast_to(x, (n - 1, len(j))).ravel() for x in (su[j][None], su[j + 1][None], sv[:-1, None], sv[1:, None]))
        if thap == "cuc": s = sv / sv[-1]; g = u[0] * 2 * np.pi; g = np.r_[g, 2 * np.pi]; f = lambda x, y: np.stack([s[y] * np.cos(g[x]), s[y] * np.sin(g[x])], -1) * sv[-1]; I, J = np.broadcast_arrays(i, j); uv = np.stack([f(J, I), f(J + 1, I), f(J + 1, I + 1), f(J, I + 1)], -2).reshape(-1, 4, 2)
        else: uv = np.stack([np.stack([a, c], -1), np.stack([b, c], -1), np.stack([b, d], -1), np.stack([a, d], -1)], 1)
        uv = uv[:, ::-1] if lat else uv; o.data.uv_layers.new(name="UVMap").data.foreach_set("uv", (uv * .25).astype(F4).ravel()); b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-5); bmesh.ops.dissolve_degenerate(b, edges=b.edges, dist=1e-6); b.to_mesh(o.data); b.free(); o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    return o


DL = {}


def cao(o, them=None, **k): t = DL.get(o.name + "_them"); t = t if them is None else (them if t is None else np.maximum(t, them)); return mon(o, them=t, **k)
def ghi(ten, lo, hi, xuong): MANH.append((ten, lo, hi if isinstance(hi, list) else [hi], xuong)); return lo


def hai_vl(o, mask, m0, m1):
    """Hai vat lieu tren mot luoi: mat co mask (dinh) > .5 dung m1."""
    o.data.materials.clear(); o.data.materials.append(m0); o.data.materials.append(m1); q = DL[o.name][2]; o.data.polygons.foreach_set("material_index", (mask[q].mean(1) > .5).astype(np.int32)); return o


M = {}


def nham(m, a, b):
    """Doi do nham cua vat lieu: r -> a + (b - a) r (lam mo da, sat)."""
    t = m.node_tree; q = next(x for x in t.nodes if x.type == "BSDF_PRINCIPLED").inputs["Roughness"]; n = t.nodes.new("ShaderNodeMapRange"); t.links.new(q.links[0].from_socket, n.inputs[0]); n.inputs[3].default_value, n.inputs[4].default_value = a, b; t.links.new(n.outputs[0], q); return m


def vl(k):
    if k not in M:
        M[k] = dict(la=lambda: nham(giap("LaSat", cu=.5, gi=.34, nen=None, sang=.82, mau=.08, ban=.3), .12, 1.), cang=lambda: giap("CangVang", cu=.55, gi=.2, xanh=.34, mau=.10, ban=.30, nen="#74634A", sang=.80), op=lambda: sat("OpKhuyu", cu=.30, gi=.22, sang=1.05, ban=.2),
                    gang=lambda: nham(giap("GangSat", cu=.4, gi=.20, nen=None, sang=.72, mau=.06, ban=.25), .34, 1.), ngon=lambda: nham(da("NgonDa", "den", cu=.12, sang=1.45, ban=.18), .52, .96), da=lambda: da("DaGang", "den", cu=.55, sang=1.0, ban=.2), nau=lambda: da("DaiNau", "nau", cu=.5, ban=.3), xich=lambda: xich("AoXich", "xich", sang=.52, ban=.35), vai=lambda: da("AoDa", "den", cu=.4, sang=.95, ban=.3), dong=lambda: dong("DongVai", cu=.42, xanh=.28, mau=.06))[k]()
    return M[k]


# ================================================================== 1. ao tay: da may mui o vai, giap luoi xich xuong khuyu
_C = np.array([(.37, -.10, 2.318), (.50, -.097, 2.290), (.62, -.083, 2.232), (.75, -.055, 2.140), (.87, -.022, 2.035), (.965, -.060, 1.955), (1.06, -.142, 1.897), (1.16, -.222, 1.830)])
C_AO = lv.deu(spline(_C, 400), 300); T_AO = nm(np.gradient(C_AO, axis=0)); L_AO = lv.dai_duong(C_AO); R_AO = np.interp(np.linspace(0, 1, 300), (0, .18, .33, .50, .66, .78, 1), (.170, .160, .142, .130, .126, .120, .092))


def ong(C, T, r, u, v, bat=None):
    """Ong doc duong day C: u = goc/2pi (0 = phia tren ngoai, .25 = phia truoc), v doc duong. Khung lay theo phuong thang dung nen khong xoan."""
    x = v * (len(C) - 1); i = np.clip(np.floor(x).astype(int), 0, len(C) - 2); f = (x - i)[..., None]; c = C[i] * (1 - f) + C[i + 1] * f; t = nm(T[i] * (1 - f) + T[i + 1] * f); q = r[i] * (1 - f[..., 0]) + r[i + 1] * f[..., 0]; eo = nm(vg(np.broadcast_to((0., 0., 1.), t.shape), t)); ef = np.cross(t, eo); a = u * 2 * np.pi
    q = q * (bat(a, v) if bat else 1.); return c + (eo * np.cos(a)[..., None] + ef * np.sin(a)[..., None]) * q[..., None]


S_ao = lambda u, v: ong(C_AO, T_AO, R_AO, u, v)
ra_ao = lambda P: P - C_AO[np.argmin(((P[..., None, ::1] - C_AO[::10]) ** 2).sum(-1), -1) * 10] if P.size < 9e4 else P - C_AO[np.stack([np.argmin(((P[:, :1] - C_AO[::10]) ** 2).sum(-1), -1)] * P.shape[1], 1) * 10]


def h_ao(u, v, P, N, da_=False):
    a = u * 2 * np.pi; n = fbm(P.reshape(-1, 3), 9, 2, seed=3).reshape(u.shape); s = v * L_AO
    kh = np.exp(-((v - .60) / .11) ** 2) * (.35 + .65 * ss(-.2, .8, np.cos(a - R(115)))); h = .0065 * kh * np.sin(s / .030 * 2 * np.pi + 1.6 * np.cos(a - R(115)) + 3 * n) + .004 * n          # nep don o khuyu
    if da_: k = 26; w = np.abs(np.sin(u * np.pi * k)); d = (.36 - v) * L_AO; h = h + .0065 * w ** .55 + .0045 * vanh(d, .016, "tron") + .002; kh = np.minimum(w * 3, 1); h = h - .0016 * (np.abs(np.sin(s / .011 * np.pi)) < .35) * (np.abs(d - .021) < .0016); return h, dict(them=.8 * (1 - ss(.10, .40, w)))
    return h


def ao_tay():
    o1 = manh("AoDa_h", S_ao, .5 + np.arange(420) / 420, cot(150, 0, .36, gap1=((.36, .006),)), lambda *a: h_ao(*a, True), ra_ao, vl("vai"), kin=True); cao(o1)
    o2 = manh("AoXich_h", S_ao, .5 + np.arange(480) / 480, cot(300, .33, .93), h_ao, ra_ao, vl("xich"), kin=True); u, v, _ = DL["AoXich_h"]; vong_xich(o2, u * 60, v * L_AO / .0112, .0028); cao(o2, canh=.7)
    V = np.r_[np.linspace(0, .36, 6), np.linspace(.44, .52, 2), np.linspace(.555, .74, 7), .82, .92]; lo = manh("ao", S_ao, .5 + np.arange(28) / 28, V, lambda u, v, P, N: np.full(u.shape, .0035), ra_ao, kin=True, thap=True); ghi("ao", lo, [o1, o2], ["clavicle_l", "upperarm_l", "lowerarm_l"])


# ================================================================== 2. ba la giap sat bap tay; mep la giua la dai vang duy nhat (anh chinh)
_u = nm(KH - VAI); _eo = nm(vg((0, 0, 1.), _u)); _ef = np.cross(_u, _eo); L_BT = np.linalg.norm(KH - VAI)
AT = lambda t: VAI + _u * (t * L_BT) + np.array([0, 0, -.022]) * (1 - t)          # truc ao tay ha thap hon truc xuong mot chut o phia vai
LA = (dict(t=(.36, .53), r=(.150, .172), a=(-152, 146), mui=.012, W=(.55, .45), vang=0), dict(t=(.50, .715), r=(.147, .172), a=(-150, 148), mui=.004, W=(.25, .75), vang=1), dict(t=(.68, .80), r=(.143, .157), a=(-157, 156), mui=.012, W=(0., 1.), vang=0)); DAI_V = .028


def mep_la(a):
    """Vien duoi la giap: ba mui nhon kieu vom gothic lat nguoc, mui giua o phia ngoai dai nhat. 0..1."""
    x = a / R(56); f = np.abs((x + .5) % 1 - .5) * 2; nho = (1 - f) ** 1.7; return nho * np.where(np.abs(x) < .5, 1., .62)


def la_giap(i, L):
    t0, t1 = L["t"]; r0, r1 = L["r"]; a0, a1 = R(L["a"][0]), R(L["a"][1]); cao_ = (t1 - t0) * L_BT; dv = L["vang"]

    def S(u, v):
        a = a0 + (a1 - a0) * u; t = t0 + (t1 - t0) * v; r = r0 + (r1 - r0) * v ** 1.35 + .010 * np.exp(-(a / .30) ** 2) * v * (1 - dv) - .030 * ss(R(95), R(150), np.abs(a)) * (.4 + .6 * v); c = VAI + _u * (t * L_BT + L["mui"] * mep_la(a) * v)[..., None] + np.array([0, 0, -.022]) * (1 - t)[..., None]
        return c + (_eo * np.cos(a)[..., None] * 1.0 + _ef * np.sin(a)[..., None] * .97) * r[..., None]

    def h(u, v, P, N, tho=False):
        a = a0 + (a1 - a0) * u; H = cao_ + L["mui"] * mep_la(a); db = (1 - v) * H; de = np.minimum(u, 1 - u) * (a1 - a0) * r1; d = np.minimum(db, de)
        if tho: return (.0058 * ((db > .001) & (db < DAI_V + .001)) if dv else .0040 * ((d > .001) & (d < .010))) + .0015
        Q = P.reshape(-1, 3); f = lambda x: x.reshape(u.shape); s = a * r1; w = .034; kh = khia(s / w + .5, 1, 1.5)
        if dv:          # dai vang phang, hai go vien va day hat cham o giua
            g1 = np.maximum(vanh(db, .0080, "tron"), vanh(db - DAI_V + .0080, .0080, "tron")); g0 = vanh(db, DAI_V, "vat"); g2 = vanh(db - .0092, .0096, "hat", s, .0125); m = ss(DAI_V + .003, DAI_V + .008, db) * ss(.004, .012, de); hh = .0038 * g0 + .0030 * g1 + .0022 * g2 + m * .0030 * kh; va = ss(DAI_V + .0008, DAI_V - .0008, db)
        else: g1 = vanh(d, .0105, "tron"); g2 = 0 * d; m = ss(.013, .020, d); hh = .0046 * g1 + m * .0032 * kh; va = 0 * d
        r_, sg = vet_chem(Q, N.reshape(-1, 3), 7, (.05, .15), .003, seed=21 + i); hh = hh + f(bua(Q, 26, i)) * .0014 * m + f(r_) * .0034 * (1 - .6 * va); y0 = DAI_V + .016 if dv else .027
        C = np.array([s_ for s_ in rai((a1 - a0) * r1, .075)]) + a0 * r1; dn = f(dinh(np.stack([s.ravel(), db.ravel()], 1), np.stack([C, np.full(len(C), y0)], 1), .0055)); hh = hh + dn * .0036
        khe = .8 * ss(.0030, 0, np.abs(db - DAI_V - .0015)) + .45 * ss(.5, 1., g0) * ss(.5, .1, np.maximum(g1, g2)) if dv else .5 * ss(.006, 0, np.abs(d - .0135)); return hh, dict(vang=va, them=np.maximum(.55 * (1 - kh) * m, np.maximum(khe, .7 * ss(.55, .2, v))))
    ra = lambda P: P - (VAI + _u * ((P - VAI) @ _u)[..., None]); trong = lambda n, v0: tuple((x, .0095) for x in np.linspace(v0, .02, n))          # mat trong cua la giap: khoi nhin xuyen khi giang tay
    hi = manh("La%d_h" % i, S, cot(430, gap0=((0, .010), (0, .005)), gap1=((1, .005), (1, .010))), cot(95, .0, 1, gap1=((1, .004), (1, .009), *trong(24, .97))), h, ra, vl("la")); cao(hi, (np.arange(len(hi.data.vertices)) // 434 > 96) * .72, canh=.22 if not dv else 1.)
    e = 1 - (DAI_V - .001 if dv else .0055) / cao_; e2 = e - .007 / cao_; am = np.unique(np.r_[0, 1, [(R(56) * k * .5 - a0) / (a1 - a0) for k in range(-5, 6)]]); am = am[(am >= 0) & (am <= 1)]; am = np.unique(np.r_[am, (am[1:] + am[:-1]) / 2])
    lo = manh("la%d" % i, S, np.array([(0, .010), *[(x, 0) for x in am], (1, .010)]), np.array([(.05, 0), (.5, 0), (e2, 0), (e, 0), (1, .001), (1, .0095), (.5, .0095), (.05, .0095)]), lambda *q: h(*q, True), ra, thap=True)
    ghi("la%d" % i, lo, hi, {"pauldron_l": L["W"][0], "upperarm_l": L["W"][1]})


# ================================================================== 4. op khuyu: chom sat tron co vanh, hai dai da
def op_khuyu():
    z = nm(nm(KH - VAI) - nm(CT - KH)); z = nm(z + np.array([.02, .0, .06])); y = nm(vg((0, 0, 1.), z)); x = np.cross(y, z); c = np.array([.888, .012, 1.972]); r = .136
    TO = R(124); RV = R(88)
    def S(u, v):
        a = u * 2 * np.pi; t = v * TO; k = 1 - .10 * ss(R(96), TO, t); return c + (x * np.cos(a)[..., None] + y * np.sin(a)[..., None]) * (r * np.sin(t) * k)[..., None] + z * (r * .96 * np.cos(t))[..., None]
    def h(u, v, P, N, tho=False):
        d = (RV - v * TO) * r
        if tho: return .006 * (np.abs(d - .008) < .007)
        Q = P.reshape(-1, 3); f = lambda q: q.reshape(u.shape); a = u * 2 * np.pi; m = ss(.028, .034, d); g1, g2 = vanh(d, .0170, "tron"), vanh(d - .0205, .006, "tron"); rc, _ = vet_chem(Q, N.reshape(-1, 3), 5, (.06, .14), .0026, seed=14)
        C = rai(2 * np.pi, .42); dn = dinh(np.stack([a.ravel() * r, d.ravel()], 1), np.stack([C * r, np.full(len(C), .036)], 1), .0060); n = fbm(Q, 5, 3, seed=11)
        return .0070 * g1 + .0028 * g2 + f(bua(Q, 21, 4)) * .0022 * m + f(rc) * .0040 * (d > 0) + f(dn) * .0042 + f(n) * .0025 * m, dict(them=np.maximum(.6 * ss(.010, 0, np.abs(d - .029)), .75 * ss(0, -.006, d)))
    ra = lambda P: P - c; hi = manh("Op_h", S, np.arange(300) / 300, cot(170), h, ra, vl("op"), kin=True); cao(hi)
    e = lambda d: (RV - d / r) / TO; lo = manh("op", S, np.arange(28) / 28, np.array([0, .11, .24, .37, .49, .58, e(.018), e(.012), e(.003), e(-.002), .86, 1]), lambda *q: h(*q, True), ra, kin=True, thap="cuc"); ghi("op", lo, hi, {"upperarm_l": .5, "lowerarm_l": .5})
    j = np.argmin(np.linalg.norm(C_AO - AT(.855), axis=1))          # dai da that quanh dai xich lo ra giua la giap cuoi va op khuyu, khoa quay ra sau
    for i, (tam, n, r1, r2, w, bw, mau) in enumerate(((C_AO[j], T_AO[j], R_AO[j] + .0100, R_AO[j] + .0100, .036, {"upperarm_l": .8, "lowerarm_l": .2}, "da"),)):
        a1 = nm(vg((0, 0, 1.), n)); a2 = np.cross(n, a1)
        def Sd(u, v): a = u * 2 * np.pi; e = a1 * np.cos(a)[..., None] * r1 + a2 * np.sin(a)[..., None] * r2; return tam + e * (1 - .20 * ss(.62, .95, nm(e) @ nm(z)))[..., None] + n * ((v - .5) * w + .006 * np.sin(3 * a))[..., None]
        def hd(u, v, P, N): d = np.minimum(v, 1 - v) * w; s = u * 2 * np.pi * r1; q = .0042 * ss(0, .003, d) + .0010 * vanh(d - .002, .0045); chi = (np.abs(d - .0085) < .0011) * (np.abs((s / .0095) % 1 - .5) < .32); lo_ = (np.hypot((s / .032 % 1 - .5) * .032, (v - .5) * w) < .0032); return q + .0011 * chi - .0035 * lo_ + .0012 * fbm(P.reshape(-1, 3), 40, 3, seed=6).reshape(u.shape), dict(them=.9 * lo_)
        rd = lambda P: P - tam; hi = manh("Dai%d_h" % i, Sd, np.arange(500) / 500, cot(46, gap0=((0, .008), (0, .003)), gap1=((1, .003), (1, .008))), hd, rd, vl(mau), kin=True); cao(hi); u0 = np.array(.885); b = Sd(u0, np.array(.5)); T = nm(Sd(u0 + 1e-3, np.array(.5)) - b); nn = nm(rd(b)); H = [hi]
        q = [(-.022, -.027), (.022, -.027), (.022, .027), (-.022, .027)]; K = lv.deu(np.array([b + T * s + n * t + nn * .008 for s, t in q + q[:1]]), 60, ); k = tube("Khoa%d_h" % i, K, .0052, 12, up=nn, mat=vl("dong")); cao(k); H.append(k); k = tube("Chot%d_h" % i, [b - T * .020 + nn * .011, b + nn * .013, b + T * .030 + nn * .010], .0036, 10, mat=vl("dong")); cao(k); H.append(k)
        ghi("dai%d" % i, manh("dai%d" % i, Sd, np.arange(32) / 32, np.array([(0, .004), (.06, -.0045), (.94, -.0045), (1, .004)]), None, rd, kin=True, thap=True), H, bw)


# ================================================================== 5. bao cang tay vang: loe ve khuyu, song nhon phia tren, o cham hai cuon
_f = nm(CT - KH); L_CT = np.linalg.norm(CT - KH); _up = nm(vg((0, 0, 1.), _f)); _fr = np.cross(_f, _up); B1, B2, T1 = R(6), R(172), .985
def nhon(x, w): return np.maximum(1 - np.abs(x) / w, 0)
def _goc(b): return (b - B1 + np.pi) % (2 * np.pi) - np.pi, (b - B2 + np.pi) % (2 * np.pi) - np.pi
def t_dau(b): a, c = _goc(b); return .372 - .118 * nhon(a, R(150)) ** 1.9 - .030 * nhon(c, R(60)) ** 1.5          # bao cang ngan va map nhu anh chinh
def r_cang(t): return .1070 + .046 * np.clip((.97 - t) / .655, 0, 1.3) ** 1.45 + .004 * ss(.93, 1.0, t)
def duoi_cang(b): return .030 * ((1 - np.cos(b)) / 2) ** 1.6 - .004 * ((1 + np.cos(b)) / 2) ** 2          # phinh xuong phia duoi canh tay


def S_cang(u, v):
    b = B2 - 2 * np.pi + 2 * np.pi * u; t = t_dau(b); t = t + (T1 - t) * v; a, c = _goc(b); r = duoi_cang(b) + r_cang(t) * (1 + .070 * (1 - .65 * ss(.70, .98, t)) * np.exp(-np.abs(a) / .20) + .050 * np.exp(-np.abs(c) / .20) - .022 * np.cos(2 * (b - R(89)))); ct = KH + _f * (t * L_CT)[..., None]
    return ct + (_up * np.cos(b)[..., None] + _fr * np.sin(b)[..., None]) * r[..., None]


def h_cang(u, v, P, N, tho=False):
    b = B2 - 2 * np.pi + 2 * np.pi * u; t0 = t_dau(b); t = t0 + (T1 - t0) * v; r = r_cang(t) + duoi_cang(b); a, c = _goc(b); s0, s1 = (t - t0) * L_CT, (T1 - t) * L_CT; truoc = (b > B1) & (b < B2); gb = np.minimum(np.abs(a), np.abs(c)) * r
    if tho: return np.maximum.reduce([.0085 * ((s0 > .001) & (s0 < .018)), .0075 * ((s1 > .001) & (s1 < .015)), .0050 * ((s1 > .029) & (s1 < .041)), .0040 * (gb < .004), .0024 + 0 * u])
    Q = P.reshape(-1, 3); f = lambda q: np.asarray(q).reshape(u.shape); e1, e2 = vanh(s0, .0195, "tron"), vanh(s1, .0155, "tron"); e3 = vanh(s1 - .028, .0125, "tron"); e4 = vanh(s0 - .0235, .0065, "hat", b * .15, .0085); sg = vanh(gb + .0085, .017, "tron")
    d = np.minimum.reduce([gb - .0085, s0 - .032, s1 - .044]); e5 = vanh(d - .003, .0050, "tron"); m = ss(.010, .013, d); ren = ss(.0005, .003, d)
    # o truoc: hai cuon lon, ti le tang theo be rong o
    w = r_cang(np.linspace(0, 1, 400)) * (B2 - B1) / 1.00; x = np.interp(t, np.linspace(0, 1, 400), np.cumsum(L_CT / 399 / w)); xm = np.interp(.695, np.linspace(0, 1, 400), np.cumsum(L_CT / 399 / w)); y = (b - (B1 + B2) / 2) / (B2 - B1) * 1.00; o1 = hoa_cang((x - xm) * 1.27, -y * 1.27); yv = (np.abs(y) - .412) * 2.95; o1 = np.maximum(o1, .9 * khac((x - xm) * 2.95 + .25 + .5 * (y > 0), yv + .25, "day") * (np.abs(yv) < .255))
    # o sau: ranh gothic doc cang tay, day la cuon chay giua
    bs = (b - (B2 - 2 * np.pi + B1) / 2); ys = bs * r / .155; o3 = khac(t * L_CT / .155 + .1, ys + .25, "day") * (np.abs(ys) < .255); vs = np.abs(np.abs(bs) * r - .049); o6 = vanh(vs + .003, .006, "tron"); fl = khia(np.abs(bs) / R(10.5) + .22, 1, 1.5) * ss(.052, .056, np.abs(bs) * r); mui = ss(0, .012, s0 - .045 - .018 * np.abs((np.abs(bs) / R(10.5) + .22) % 1 * 2 - 1))
    hv = np.where(truoc, o1, o3) * m; ro = np.where(truoc, 0, np.maximum(o6, .75 * fl * mui)) * m
    cham = np.where(truoc, (np.maximum(np.cos(b * r / .0042 * np.pi) * np.cos(s0 / .0042 * np.pi), 0) ** 2) * m * (hv < .06), 0)          # nen dap cham
    hh = .0092 * e1 + .0078 * e2 + .0055 * e3 + .0035 * e4 + .0062 * sg * (np.minimum(s0, s1) > .012) + .0028 * e5 + .0084 * hv + .0042 * ro - .0010 * cham + .0016 * ren * 0
    rc, g = vet_chem(Q, N.reshape(-1, 3), 7, (.05, .13), .0026, seed=33); hh = hh + f(rc) * .0042 + f(bua(Q, 20, 2)) * .0016
    va = np.maximum.reduce([ss(.08, .25, x_) for x_ in (e1, e2, e3, e4, sg, e5, hv, ro * .9)]); nen_ = m * (1 - ss(.02, .22, np.maximum(hv, ro))); return hh, dict(vang=np.maximum(va, f(g) > .5), them=np.maximum(.62 * nen_, .85 * (ss(.004, 0, np.abs(s1 - .0215)) + ss(.004, 0, np.abs(s0 - .0215))).clip(0, 1)))


_HO = {}


def hoa_cang(x, y):
    """Hoa van o truoc bao cang: hai cuon lon canh nhau (nhu anh chinh), hai cap cuon nho tren duoi, la acanthus lap goc. x doc cang -.45...45, y -.5...5 (len = song nhon). Tra ve 0..1."""
    if not _HO:
        k = Khoi((0, -.50, -.03), (.50, .50, .10), .0025); la = kim_loai._ve_la
        k.xoan((.205, .010), .150, .036, 205, -1.70, .0265, duoi=((.0, -.165), (.040, -.115)), nang=(.014, .032), la=(62, 160, 262), h=.026, ranh=2, nu=.95)
        k.xoan((.150, .300), .104, .026, 215, -1.40, .0215, duoi=((.0, .100), (.026, .170)), nang=(.012, .024), la=(100, 200, 290), h=.021, ranh=2, nu=.95); k.xoan((.165, -.302), .112, .027, 150, 1.40, .0220, duoi=((.0, -.115), (.028, -.185)), nang=(.012, .024), la=(100, 200, 290), h=.021, ranh=2, nu=.95)
        la(k, (0, .02), 90, .30, .034, 0, n=3); la(k, (0, .27), 90, .20, .026, 0, n=2); la(k, (0, -.21), -90, .24, .028, 0, n=2); la(k, (.300, .165), 48, .19, .036, .5, n=2); la(k, (.300, -.155), -40, .17, .034, -.5, n=2); la(k, (.262, .355), 28, .17, .028, .6, n=1); la(k, (.285, -.345), -24, .16, .028, -.6, n=1); la(k, (.02, .40), 20, .13, .022, .5, n=1); la(k, (.02, -.42), -15, .12, .022, -.5, n=1); la(k, (.375, .06), 14, .10, .022, .4, n=1); la(k, (.385, -.05), -24, .10, .022, -.4, n=1)
        k.cau((0, -.075, .012), (.050, .064, .044), k=.004); k.cau((0, -.075, .046), (.026, .034, .026), k=.003)
        for i in range(-2, 3): k.cau((.0 + abs(i) * .020, -.075 + i * .055, .012 - .003 * abs(i)), (.0085, .0085, .012), k=.002)
        H = np.nan_to_num(k.do_cao(), nan=0.).clip(0, None); hi = (k.lo + k.v * (k.n - 1))[:2]; _HO.update(H=(H / np.percentile(H[H > 0], 99.5)).clip(0, 1), lo=np.array([-hi[0], k.lo[1]]), hi=hi)
    return kim_loai._lay(_HO["H"], _HO["lo"], _HO["hi"], x, y)


def cang_tay():
    ra = lambda P: P - (KH + _f * ((P - KH) @ _f)[..., None]); hi = manh("Cang_h", S_cang, np.arange(680) / 680, cot(250, gap0=((.05, .032), (0, .030), (0, .012), (0, .004)), gap1=((1, .004), (1, .020), (1, .038))), h_cang, ra, vl("cang"), kin=True); cao(hi)
    b = lambda g: ((R(g) - B2) / (2 * np.pi)) % 1; U = np.sort(np.unique(np.round([b(g) for g in (172, 180, 188, 200, 214, 228, 243, 258, 273, 288, 303, 318, 334, 348, 358, 366, 374, 384, 396, 409, 422, 436, 450, 464, 478, 491, 504, 515, 524)], 5))); H = (T1 - .32) * L_CT; e = lambda d: d / H; g = lambda d: 1 - d / H
    V = np.array([(.05, .032), (0, .024), (0, .001), (e(.006), 0), (e(.014), 0), (e(.024), 0), (.30, 0), (.52, 0), (.72, 0), (g(.043), 0), (g(.035), 0), (g(.026), 0), (g(.0125), 0), (g(.005), 0), (1, .001), (1, .038)]); ghi("cang", manh("cang", S_cang, U, V, lambda *q: h_cang(*q, True), ra, kin=True, thap=True), hi, {"lowerarm_l": 1.})


# ================================================================== 6. ban tay nam chuoi dao. He rieng: x ve phia chuoi (ngon ut), y theo cang tay ra ngon, z ve long ban tay; goc = truc chuoi tai DAO grip
g_ = nm(A3(*DAO["guard"]) - A3(*DAO["pommel"])); HX = -g_; HY = nm(vg(_f, g_)); HZ = np.cross(HX, HY); HM = np.stack([HX, HY, HZ], 1); HO = A3(*DAO["grip"]); W = lambda p: HO + np.asarray(p, float) @ HM.T; WL = lambda P: (P - HO) @ HM
NGON = (("tro", -.0790, .0298, 1.00, -2), ("giua", -.0225, .0308, 1.06, 3), ("nhan", .0335, .0294, 1.02, 1), ("ut", .0850, .0264, .92, -5))


def dot(ten, a, b, D, wx, wz, mu=.0, cap=.90, rong2=None, ngon_=False, seed=0, n=18):
    """Mot dot ngon: thung bau vuong tu khop a toi khop b, D = phia mu tay. Mat mu op la sat co go, long la da."""
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); T = (b - a) / L; D = nm(vg(D, T)); X = np.cross(T, D); ca = cap * wz; dai = L + 2 * ca; rong2 = rong2 or (wx, wz)
    def zz(v): return v * dai - ca
    def S(u, v):
        al = u * 2 * np.pi; z = zz(v); q = np.where(z < 0, -z / ca, np.where(z > L, (z - L) / ca, 0)).clip(0, 1); p = (1 - q ** 2.1) ** (1 / 2.1); k = (np.abs(np.cos(al)) ** 2.35 + np.abs(np.sin(al)) ** 2.35) ** (-1 / 2.35); t = (z / L).clip(0, 1); wa, wb = wx * (1 - t) + rong2[0] * t, wz * (1 - t) + rong2[1] * t
        eo = 1 - .07 * np.sin(np.pi * t) ** 1; bu = 1 + (.16 + mu) * np.exp(-((z + .1 * ca) / (.34 * L)) ** 2) * np.maximum(np.cos(al), 0) ** 1.5
        return W(a + T * z[..., None] + (X * (np.sin(al) * wa * k * p * eo)[..., None] + D * (np.cos(al) * wb * k * p * eo * bu)[..., None]))
    def h(u, v, P, N, tho=False):
        if tho: return .0020 + 0 * u
        al = (u * 2 * np.pi + np.pi) % (2 * np.pi) - np.pi; z = zz(v); Q = P.reshape(-1, 3); f = lambda q: q.reshape(u.shape); y0, y1 = -.55 * ca, L + (.62 if ngon_ else .30) * ca; dm = np.minimum.reduce([(R(103) - np.abs(al)) * wz * 1.05, z - y0, y1 - z + .22 * wz * (np.cos(al * 1.6) - 1)]); pl = ss(-.0002, .0016, dm)
        ri = vanh(dm, .0052, "tron"); kh = np.zeros_like(z)
        for q in ((.60,) if not ngon_ else (.52,)): kd = z - L * q; kh = kh + ss(.0, .0024, kd) * .0005 - .0009 * np.exp(-(kd / .0016) ** 2)          # khe hai la chong nhau
        nh = f(fbm(Q, 55, 3, seed=seed)); nep = np.sin(z / .0065 * np.pi + 5 * nh) * .0010 * np.exp(-((z - L) / (.45 * wz)) ** 2)
        rc, _ = vet_chem(Q, N.reshape(-1, 3), 3, (.02, .05), .0018, seed=seed + 90); hh = pl * (.0014 + .0007 * ri + kh + .0009 * nh + f(bua(Q, 60, seed)) * .0008 + f(rc) * .0011) + (1 - pl) * (.0009 * nh + nep)
        return hh, dict(vong=pl, them=.55 * ss(.0030, 0, np.abs(dm + .0012)))
    ra = lambda P: P - W(a * .5 + b * .5) if False else P - W(a + T * (((WL(P) - a) @ T).clip(0, L))[..., None]); hi = manh(ten + "_h", S, .5 + np.arange(96) / 96, cot(84), h, ra, None, kin=True); pl = np.empty(len(hi.data.vertices) * 4, F4); hi.data.color_attributes["vong"].data.foreach_get("color", pl); hai_vl(hi, pl.reshape(-1, 4)[:, 0], vl("da"), vl("ngon")); cao(hi, canh=.30)
    vt = [0, .30 * ca, ca * .72, ca * 1.05, ca + L * .33, ca + L * .67, ca * 1.08 + L, ca * 1.62 + L, ca * 1.88 + L, dai]; ghi(ten, manh(ten, S, .5 + np.arange(n) / n, np.array(vt) / dai, lambda *q: h(*q, True), ra, kin=True, thap=True), hi, {"hand_l": 1.})


def ban_tay():
    po = lambda g, r: np.array([0, math.cos(R(g)) * r, math.sin(R(g)) * r])
    for i, (k, x, w, s, lech) in enumerate(NGON):
        d = 1.0 if i < 3 else .94; J = [po(-78 + lech, .073 * d), po(2 + lech, .0835 * s * d), po(74 + lech, .0745 * d), po(143 + lech, .0600 * d)]; xx = [x * .93, x, x * 1.0 + .002, x * .97 + .003]; J = [q + np.array([a, 0, 0]) for q, a in zip(J, xx)]
        for j in range(3):
            m = (J[j] + J[j + 1]) / 2 * (0, 1, 1); dz = w * (.98, .95, .90)[j]; e = w * (1.0, .985, .95)[j]; e2 = w * (.985, .95, .84)[j]; dot("%s%d" % (k, j), J[j], J[j + 1], m, e, dz * .94, mu=(.10, .06, 0)[j], rong2=(e2, dz * (.92 if j < 2 else .80)), ngon_=j == 2, seed=i * 3 + j)
    c = [np.array(p) for p in ((-.040, -.128, -.004), (-.112, -.082, .044), (-.094, -.040, .0965), (-.030, -.016, .1075))]          # ngon cai: goc, khop ban, khop giua, dau
    D = [(-.7, -.5, .5), (-.75, -.25, .62), (-.25, -.10, 1.)]
    for j, (wx, wz, w2) in enumerate(((.038, .036, (.034, .032)), (.031, .030, (.029, .0275)), (.029, .0265, (.0255, .022)))): dot("cai%d" % j, c[j], c[j + 1], D[j], wx, wz, mu=(.0, .05, .05)[j], rong2=w2, ngon_=j == 2, seed=20 + j)
    # khoi ban tay tu trong bao cang tay toi goc ngon
    Y = np.array([(.014, -.205, .012), (.012, -.165, .002), (.004, -.115, -.022), (.002, -.060, -.052), (.001, -.010, -.070), (.001, .030, -.074)]); K = lv.deu(spline(Y, 200), 160); T = nm(np.gradient(K, axis=0)); Lb = lv.dai_duong(K); tv = np.linspace(0, 1, 160)
    A = np.interp(tv, (0, .22, .50, .78, .92, 1), (.103, .105, .107, .113, .110, .098)); Bm = np.interp(tv, (0, .22, .50, .78, .92, 1), (.089, .082, .060, .043, .038, .022))
    def S(u, v):
        al = u * 2 * np.pi; x = v * 159; i = np.clip(np.floor(x).astype(int), 0, 158); f = x - i; L_ = lambda M: M[i] * (1 - f[..., None]) + M[i + 1] * f[..., None] if M.ndim == 2 else M[i] * (1 - f) + M[i + 1] * f; t = nm(L_(T)); X = np.array([1., 0, 0]); X = nm(vg(np.broadcast_to(X, t.shape), t)); Dn = np.cross(X, t); Dn = Dn * np.where(Dn[..., 2:] > 0, -1, 1); n = 2.05 + .75 * ss(.1, .6, v); k = (np.abs(np.cos(al)) ** n + np.abs(np.sin(al)) ** n) ** (-1 / n); p = np.sqrt(np.maximum(1 - ((v - .90) / .1003).clip(0, 1) ** 2.2, 0))
        return W(L_(K) + X * (np.sin(al) * L_(A) * k * (.75 + .25 * p) * np.where(v >= .9999, 0, 1))[..., None] + Dn * (np.cos(al) * L_(Bm) * k * p)[..., None])
    def h(u, v, P, N, tho=False):
        al = (u * 2 * np.pi + np.pi) % (2 * np.pi) - np.pi; s = v * Lb; q = WL(P); x = q[..., 0]; g = np.array([a[1] * .95 for a in NGON])
        me = ss(R(112), R(104), np.abs(al)); kn = np.zeros_like(v)
        for a, w_ in zip(g, [a[2] for a in NGON]): kn = np.maximum(kn, np.sqrt(np.maximum(1 - ((x - a) / (w_ * 1.0)) ** 2 - ((s - Lb * .925) / .028) ** 2, 0)))
        if tho: return .004 * me + .009 * kn * me
        Q = P.reshape(-1, 3); f = lambda z: z.reshape(u.shape); gan = np.zeros_like(v)
        for a in g: gan = np.maximum(gan, np.exp(-((x - a * (.55 + .45 * v)) / .010) ** 2))
        bl = [.30, .575, .655, .735, .815, .89]; hh = np.zeros_like(v); ri = np.zeros_like(v); kk = np.zeros_like(v); cong = .020 * (np.cos(al * .9) - .4) / Lb
        for a, b_ in zip(bl, bl[1:]): t = (v + cong - a) / (b_ - a); m = (t >= 0) & (t < 1); hh = np.where(m, .0022 + .0062 * t, hh); ri = np.where(m, np.maximum(ri, vanh((1 - t) * (b_ - a) * Lb, .0075, "tron")), ri); kk = np.where(m, np.maximum(kk, ss(.0055, 0, t * (b_ - a) * Lb)), kk)
        bao = me * ((v + cong) >= bl[0]); co_ = np.exp(-((v + cong - bl[0]) * Lb / .004) ** 2); nh = f(fbm(Q, 42, 3, seed=77)); rc, _ = vet_chem(Q, N.reshape(-1, 3), 7, (.03, .10), .0024, seed=70)
        c1, c2 = vanh(s - Lb * .13, .010, "tron"), vanh(s - Lb * .185, .006, "tron")
        s1 = (v + cong) * Lb; me2 = (s1 > bl[0] * Lb) & (s1 < bl[1] * Lb); b4 = bon_la(al * .088, s1 - (bl[0] + .148) * Lb, .027); hoa = np.maximum(vanh(-b4 + .003, .006, "tron"), .9 * np.sqrt(np.maximum(1 - (al * .088) ** 2 / .0075 ** 2 - (s1 - (bl[0] + .148) * Lb) ** 2 / .0075 ** 2, 0))) * me2 * (np.abs(al) < R(60)); vien = vanh(s1 - bl[0] * Lb, .0075, "tron"); vien2 = vanh(bl[1] * Lb - s1, .0095, "tron"); go = np.maximum(hoa, .9 * vanh(np.abs(np.abs(al) * .088 - .050) + .002, .004, "tron") * me2 * ss(.012, .018, s1 - bl[0] * Lb) * ss(.012, .018, bl[1] * Lb - s1))
        hs = bao * (hh + .0030 * go + .0030 * vien + .0028 * ri + .0016 * gan * (kn < .05) + f(bua(Q, 32, 7)) * .0014 + f(rc) * .003 + .0095 * kn) + (1 - bao) * (.0012 * nh + .0014 * np.sin(s / .011 * np.pi + 4 * nh) * ss(.1, .3, v)) 
        dv = dinh(np.stack([al.ravel() * .085, s.ravel()], 1), np.array([(a_ * .085, (b_ - .040) * Lb - .020 * (math.cos(a_ * .9) - .4)) for b_ in bl[1:4] for a_ in (R(-72), R(72))]), .0052); hs = hs + f(dv) * .003 * bao
        return hs, dict(vong=np.maximum(bao, 0), vang=np.maximum.reduce([ss(.1, .3, go), ss(.1, .3, vien), ss(.1, .3, vien2)]) * bao, them=np.maximum(bao * .9 * kk * (kn < .05), .9 * ss(.004, 0, np.abs(R(108) - np.abs(al)) * .05)))
    ra = lambda P: P - W(np.stack([np.zeros(P.shape[:-1]), *np.moveaxis(K[np.argmin(((WL(P)[:, :1, None, 1:] - K[None, None, :, 1:]) ** 2).sum(-1), -1).repeat(P.shape[1], 1)][..., 1:], -1, 0)], -1))
    hi = manh("Ban_h", S, .5 + np.arange(290) / 290, cot(220), h, ra, None, kin=True); pl = np.empty(len(hi.data.vertices) * 4, F4); hi.data.color_attributes["vong"].data.foreach_get("color", pl); hai_vl(hi, pl.reshape(-1, 4)[:, 0], vl("da"), vl("gang")); cao(hi)
    ghi("ban", manh("ban", S, .5 + np.arange(24) / 24, (0, .14, .30, .45, .60, .74, .84, .90, .95, .985, 1), lambda *q: h(*q, True), ra, kin=True, thap=True), hi, {"hand_l": 1.})


# ================================================================== 7. long thu
def long_thu():
    b = B2 - 2 * np.pi + np.linspace(0, 2 * np.pi, 40, False)
    tl = .388 - .085 * nhon(_goc(b)[0], R(140)) ** 1.25; xd = (1 - np.cos(b)) / 2; dl = .80 + .62 * xd; c0 = lambda dt, r: KH + _f * ((tl + dt) * L_CT)[:, None] + (_up * np.cos(b)[:, None] + _fr * np.sin(b)[:, None]) * r[:, None]; rt = r_cang(tl) + duoi_cang(b)
    o = [vanh_long("LongCang_l", c0(.02, rt - .030), -_f, dai=.128 * dl, rong=.054, lop=4, bang=.050, loe=.26, ru=.14, xu=.7, seed=4, day=1.2, xuong="lowerarm_l"), vanh_long("LongCang2_l", c0(-.045, rt - .030), -_f, dai=.120 * dl, rong=.054, lop=3, bang=.030, loe=.62, ru=.16, xu=.8, seed=9, nen=False, day=1.25, xuong="lowerarm_l")]
    q = np.radians(np.linspace(-54, 112, 52)); vai = lambda t, k: AT(t) + (_eo * np.cos(q)[:, None] + _ef * np.sin(q)[:, None]) * k; ng = nm(vg(_eo * np.cos(q)[:, None] + _ef * np.sin(q)[:, None], _u)); bo = .55 + .45 * np.sin(np.linspace(.12, np.pi - .12, 52)) ** .6; bo = bo * (1 - .30 * ss(.1, -.7, q))          # rau day mom, phia lung ngan lai cho khoi dam qua vanh ham
    v1 = vanh_long("LongVai1", vai(.20, .150), _u, ngoai=ng, dai=.160 * bo, rong=.058, lop=4, bang=.075, loe=.62, ru=.10, day=1.25, kin=False, xu=.8, seed=6); v2 = vanh_long("LongVai2", vai(.345, .163), _u, ngoai=ng, dai=.125 * bo, rong=.056, lop=3, bang=.045, loe=.58, ru=.14, day=1.2, kin=False, nen=False, xu=.85, seed=12)
    o.append(join([v1, v2], "LongVai_l")); set_weights(o[-1], ["pauldron_l", "upperarm_l"], np.tile((.5, .5), (len(o[-1].data.vertices), 1))); return o


# ================================================================== dung ban trai
DUNG = [("ao", ao_tay), ("la", lambda: [la_giap(i, L) for i, L in enumerate(LA)]), ("op", op_khuyu), ("cang", cang_tay), ("tay", ban_tay)]; CHON = [a for a in ARGS if a in dict(DUNG)] or [k for k, _ in DUNG]
for k, fn in DUNG:
    if k in CHON: fn(); print("  dung", k, "%.0fs" % (time.time() - T0))
# ================================================================== 8. giap vai dau su tu "chay dong": nan rieng theo anh chinh. He rieng (m): x ve phia lung (soi guong), y len, z ra ngoai; goc tai C_VAI
C_VAI = A3(.660, -.125, 2.358); NHIN = (.985, -.17, .0); VM = dict(a=.292, tren=.240, duoi=.50, z=.200, sau=.24, cy=-.020, cz=-.060, p=2.6)


def _vom(P, t=0., grad=False):
    """Khoang cach toi mat vom giap vai (sieu bau duc), thu vao t. grad: tra them phap tuyen."""
    x, y, z = P[..., 0], P[..., 1] - VM["cy"], P[..., 2] - VM["cz"]; a = VM["a"] - t; b = np.where(y > 0, VM["tren"], VM["duoi"]) - t; c = np.where(z > 0, VM["z"], VM["sau"]) - t; p = VM["p"]; X, Y, Z = np.abs(x) / a, np.abs(y) / b, np.abs(z) / c
    f = (X ** p + Y ** p + Z ** p + 1e-9) ** (1 / p); g = np.stack([np.sign(x) * X ** (p - 1) / a, np.sign(y) * Y ** (p - 1) / b, np.sign(z) * Z ** (p - 1) / c], -1) * (f ** (1 - p))[..., None]; m = np.linalg.norm(g, axis=-1) + 1e-6; d = (f - 1) / m; return (d, g / m[..., None]) if grad else d


def _vo(x, y, z, n=0.):
    """Diem gan dung (x, y, z) keo ve mat vom roi nang len n. Tra ve (diem, phap tuyen)."""
    q = A3(x, y, z)
    for _ in range(8): d, g = _vom(q, 0., True); q = q - g * d
    g = _vom(q, 0., True)[1]; return q + g * n, g


def _mieng(P): return (((np.abs(P[..., 0]) / .222) ** 4 + (np.abs(P[..., 1] + .305) / (.316 + .024 * ss(.10, .20, P[..., 2]))) ** 4 + 1e-9) ** .25 - 1) * .24          # mieng ngoac: vom mieng cao dan ve phia mui


# ---- chi tiet bac hai va bac ba: soi khac theo tung lon, ranh, nep nhan, lo rau, vet thoi gian. Moi lon duoc ghi lai luc nan de soi chay dung theo no
class Nan(Khoi):
    """Khoi co ghi lai tung lon (duong tam, khung, be rong, loai) vao s.so. loai: bom, la, cuon, mat, moi, vien, hoa, tron (khong khac soi)."""
    def __init__(s, *a, **k): super().__init__(*a, **k); s.so = []; s.loai = "mat"

    def loc(s, C, w, h=None, nor=(0, 0, 1), n=None, vuot=None, tho=False, am=False, loai=None, nhom=None, **kw):
        C = np.asarray(C, float); L = np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); m = n or int(np.clip(L / (s.v * 1.4), 14, 130))          # mau day hon thu vien: lon khong con gon ngang
        if not am:
            kn = np.linspace(0, 1, len(C)); X = C if tho else kim_loai._muot(spline(C, m), 6 if len(C) > 3 else 0); t = np.linspace(0, 1, len(X)); W = np.interp(t, kn, np.broadcast_to(np.asarray(w, float), len(C))); H = np.interp(t, kn, np.broadcast_to(np.asarray(h, float), len(C))) if h is not None else W * .7
            if vuot: q = np.array(kim_loai._LO if vuot is True else vuot); q = np.interp(t, q[:, 0], q[:, 1]); W, H = W * q, H * (.25 + .75 * q)
            T = nm(np.gradient(X, axis=0)); N = np.broadcast_to(np.asarray(nor, float), (len(C), 3)); N = np.stack([np.interp(t, kn, N[:, i]) for i in range(3)], 1); N = nm(N - T * (N * T).sum(1)[:, None]); s.so.append(dict(X=X, T=T, N=N, B=np.cross(N, T), W=W, H=H, S=np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))], loai=loai or s.loai, nhom=nhom or "%d" % len(s.so)))
        return super().loc(C, w, h, nor=nor, n=m, vuot=vuot, tho=tho, am=am, **kw)


tach = lambda fn, P, n=300000: np.concatenate([fn(P[a:a + n]) for a in range(0, len(P), n)])          # chay tung khuc cho do RAM
def bam(j, s): x = np.sin(np.asarray(j, float) * 127.1 + np.asarray(s, float) * 311.7) * 43758.5453; return x - np.floor(x)


def gan_lon(so, P):
    """Moi dinh P: lon nam tren cung i, khoang cach d1 (toi lon do) va d2 (toi lon ke tiep), q = -1..1 ngang lon, s = met doc lon, W = nua be rong tai cho, ben = 1 neu x < 0."""
    n = len(P); r = dict(i=np.full(n, -1, np.int32), d1=np.full(n, .5, F4), d2=np.full(n, .5, F4), q=np.zeros(n, F4), c=np.zeros(n, F4), s=np.zeros(n, F4), t=np.zeros(n, F4), W=np.full(n, 1e-3, F4)); nh = np.array([hash(e["nhom"]) for e in so] + [0]); A = P.copy(); A[:, 0] = np.abs(A[:, 0])
    for i, e in enumerate(so):
        X, T, N, B, W, H, S = (e[c].astype(F4) for c in "XTNBWHS"); K = P if np.abs(X[:, 0]).max() < .012 else A; R_ = max(W.max(), H.max()) + .008; m = np.nonzero(((K > X.min(0) - R_) & (K < X.max(0) + R_)).all(1))[0]; g = S[-1] / max(len(X) - 1, 1) * .5
        for a in range(0, len(m), 150000):
            j = m[a:a + 150000]; p = K[j].astype(F4); D = (p * p).sum(1)[:, None] - 2 * p @ X.T + (X * X).sum(1); c = D.argmin(1); z = D[np.arange(len(j)), c] < (R_ + g) ** 2; j, p, c = j[z], p[z], c[z]
            if not len(j): continue
            u = np.clip(((p - X[c]) * T[c]).sum(1), np.where(c == 0, 0, -g), np.where(c == len(X) - 1, 0, g)); f = np.abs(u) / (2 * g + 1e-9); b = np.clip(c + np.sign(u).astype(int), 0, len(X) - 1); w, h = W[c] * (1 - f) + W[b] * f + 1e-5, H[c] * (1 - f) + H[b] * f + 1e-5; o = p - X[c] - T[c] * u[:, None]; x, y, z = (o * B[c]).sum(1), (o * N[c]).sum(1), (o * T[c]).sum(1); mn = np.minimum(w, h)
            l = np.sqrt((x / w) ** 2 + (y / h) ** 2 + (z / mn) ** 2) + 1e-6; d = l * (l - 1) / (np.sqrt((x / w ** 2) ** 2 + (y / h ** 2) ** 2 + (z / mn ** 2) ** 2) + 1e-6); hon = d < r["d1"][j]; k = j[hon]; cung = nh[r["i"][j]] == nh[i]; v = hon & ~cung; r["d2"][j[v]] = r["d1"][j[v]]; v = ~hon & ~cung; r["d2"][j[v]] = np.minimum(r["d2"][j[v]], d[v])
            s = S[c] + u; r["d1"][k] = d[hon]; r["i"][k] = i; r["W"][k] = w[hon]; r["c"][k] = np.abs(z / mn)[hon]; r["s"][k] = s[hon]; r["t"][k] = (s / S[-1])[hon]; r["q"][k] = (np.arctan2(x, np.maximum(y, .15 * h) * w / h) / (np.pi / 2))[hon]
    return r


# loai: b = be rong mot soi (m), g = nua be rong khe, D = do sau khe, vo = do vo uon, dut = 1 lien mach .. 0 dut doan, tang = chenh cao giua hai soi, phu = so vach min trong mot soi, tron = do phong cua soi
SOI = dict(bom=dict(b=.0125, g=.0017, D=.0030, vo=.45, dut=.85, tang=.0018, phu=4, tron=.0010), la=dict(b=.0125, g=.0016, D=.0026, vo=.28, dut=.88, tang=.0012, phu=4, tron=.0008), cuon=dict(b=.0125, g=.0017, D=.0024, vo=.06, dut=1., tang=.0, phu=3, tron=.0008), ham=dict(b=.0234, g=.0017, D=.0024, vo=.04, dut=1., tang=.0, phu=0, tron=.0006), mat=dict(b=.0150, g=.0013, D=.0015, vo=.30, dut=.50, tang=.0005, phu=4, tron=.0002), moi=dict(b=.0165, g=.0016, D=.0021, vo=.05, dut=1., tang=.0, phu=0, tron=.0006), hoa=dict(b=.0100, g=.0010, D=.0012, vo=.05, dut=1., tang=0., phu=0, tron=.0002))


def _goi(P):
    """Khoang cach toi hai goi tran tron (khoi cau trong nan_su_tu)."""
    d = np.full(len(P), .5)
    for c, R_, g in (((.150, .180, .015, -.002), (.092, .058, .092), -34), ((.105, .215, .035, -.006), (.075, .044, .066), -20)): p = (np.abs(P) * (1, 0, 0) + P * (0, 1, 1) - _vo(*c)[0]) @ kim_loai._xoay((0, 0, g)); a = np.linalg.norm(p / R_, axis=1) + 1e-6; d = np.minimum(d, a * (a - 1) / (np.linalg.norm(p / np.square(R_), axis=1) + 1e-6))
    return d


def khac_soi(so, r, P, dv):
    """Soi khac tren mat tung lon: tra ve do cao h (m), khe 0..1 (long ranh, de nhuom den), tong -1..1 (sac do rieng tung soi)."""
    n = len(P); h, khe, tong = np.zeros(n, F4), np.zeros(n, F4), np.zeros(n, F4); goi = _goi(P); ben = (P[:, 0] < 0) * 1.
    for i, e in enumerate(so):
        c = SOI.get(e["loai"]); m = np.nonzero((r["i"] == i) & (r["d1"] < .013))[0]
        if c is None or not len(m): continue
        q, s, W = r["q"][m].astype(float), r["s"][m].astype(float), r["W"][m].astype(float); w0 = e["W"].max(); k = max(2, round(2.6 * w0 / c["b"])); sd = i * 7.31 + ben[m] * 53.7; L = np.stack([q * k * .30 + sd, s / .052, sd * .37], 1)
        u = (q * .5 + .5) * k + c["vo"] * (tach(lambda p: perlin(p, 5), L) + .35 * tach(lambda p: perlin(p * (2.3, 3.1, 1), 6), L)); j, jj = np.floor(u), np.round(u); be = 2.6 * W / k; x = np.abs(u - jj) * be; mo = ss(.0020, .0052, be) * ss(1.02, .80, np.abs(q)) * ss(.50, .08, r["c"][m]) * (ss(.0015, .0085, dv[m]) * ss(.0010, .0100, goi[m]) * ss(.015, .10, r["t"][m]) * ss(1., .93, r["t"][m]) if e["loai"] in ("bom", "la") else 1.)
        a = np.maximum(ss(-.20, .25, tach(lambda p: perlin(p, 8), np.stack([jj * 5.3 + sd, s / .045, sd], 1)) + (c["dut"] - .5) * 1.2), c["dut"] >= 1.); D = c["D"] * (.55 + .45 * bam(jj, sd)) * (.80 + .45 * tach(lambda p: perlin(p, 14), np.stack([jj * 2.9 + sd, s / .030, sd], 1))).clip(.25, 1.2) * a * mo; v = np.maximum(1 - x / c["g"], 0) ** 1.25; f = (u - j) * 2 - 1
        h_ = -D * v + c["tang"] * (bam(j, sd + 3) - .5) * mo * ss(0, .9, x / c["g"]) + c["tron"] * mo * (1 - f * f)
        if not c["phu"]: h[m], khe[m], tong[m] = h_, np.maximum(1 - x / (c["g"] * 1.15), 0) ** 1.1 * a * mo, (bam(j, sd + 9) - .5) * mo; continue
        u2 = u * c["phu"] + .5 * tach(lambda p: perlin(p, 11), L * (3.1, 2.2, 1)); j2 = np.round(u2); x2 = np.abs(u2 - j2) * be / c["phu"]; a2 = ss(-.05, .30, tach(lambda p: perlin(p, 12), np.stack([j2 * 3.7 + sd, s / .022, sd], 1)) + .10) * ss(.0014, .0028, be / c["phu"]) * mo * (1 - v); v2 = np.maximum(1 - x2 / .00085, 0)
        h[m] = h_ - .0007 * v2 * a2; khe[m] = np.maximum(.72 * np.maximum(1 - x / (c["g"] * 1.15), 0) ** 1.1 * a * mo * ss(.0008, .0020, D + .0006), .32 * v2 * a2); tong[m] = (bam(j, sd + 9) - .5) * 2 * mo
    return h, khe, tong


# nep khac tay tren mat: (x, y) nhin thang vao mat, chieu len luoi; ben trai va phai lech nhau chut. (diem, nua be rong, sau) mm
def _net_mat():
    R0 = np.random.RandomState(8); o = [([(.146, .181), (.170, .188), (.200, .184)], 2.0, 2.6), ([(.147, .174), (.172, .172), (.200, .160)], 2.1, 3.0), ([(.144, .167), (.166, .158), (.190, .141)], 2.0, 2.6), ([(.139, .160), (.156, .147), (.174, .128)], 1.7, 2.0)]          # vet chan chim
    o += [([(.050, .129), (.076, .124), (.106, .126), (.132, .137)], 2.0, 2.4), ([(.058, .119), (.086, .111), (.118, .113), (.146, .126)], 1.7, 1.9), ([(.074, .108), (.100, .101), (.128, .103)], 1.4, 1.3)]          # bong mat
    o += [([(.0085, .172), (.0125, .188), (.0085, .207)], 2.2, 3.4), ([(.023, .180), (.030, .196), (.030, .213)], 2.0, 3.0), ([(.042, .194), (.050, .208), (.054, .222)], 1.7, 2.2)]          # nep cau may dung
    o += [([(.052, .208), (.084, .224), (.122, .235), (.160, .232)], 2.0, 2.6), ([(.074, .211), (.106, .222), (.142, .226), (.178, .216)], 1.5, 1.7)]          # nep tran tren song may
    o += [([(.043, .134), (.047, .146), (.046, .158)], 1.6, 2.0), ([(.052, .131), (.057, .142), (.056, .152)], 1.4, 1.6)]          # nep nhan suon mui khi gam
    for t in np.linspace(.04, .96, 13): p = np.array([.030 + .150 * t, .171 + .050 * t ** .8 - .006 * t ** 4]); d = np.array([.012 + .010 * t, .012 - .006 * t]) * R0.uniform(.8, 1.3); p = p + R0.normal(size=2) * .0015; o.append(([p - d * .55, p + (d[1] * .10, .001), p + d * .6], R0.uniform(1.0, 1.5), R0.uniform(1.0, 1.9)))          # long may xien
    for a in range(3):          # long ma: ba hang net toa ra tu nep ma
        for t in np.linspace(.05, .95, 7): p = np.array([.112 + .070 * t + .032 * a, .100 - .100 * t + .010 * a]) + R0.normal(size=2) * .0035; d = np.array([.024, -.004 - .018 * t]) * R0.uniform(.7, 1.25); o.append(([p, p + d * .5 + (.0, .0022), p + d], R0.uniform(1.0, 1.6), R0.uniform(1.0, 1.9)))
    for t in np.linspace(.1, .95, 9): p = np.array([.016 + .150 * t, .050 - .010 * t - .030 * t ** 4]); o.append(([p + (0, .0045), p + (.0012, -.002), p + (.0008, -.0085)], 1.1, R0.uniform(.9, 1.6)))          # nut doc moi tren
    return o
LO_RAU = [(.030, .100), (.048, .103), (.066, .100), (.026, .086), (.044, .088), (.063, .086), (.081, .083), (.032, .072), (.051, .073), (.070, .071), (.088, .067)]
NET_BEN = [([(-.020, .178), (.030, .188), (.070, .178), (.090, .154)], 2.7, 3.6), ([(-.016, .160), (.028, .165), (.058, .150), (.068, .132)], 2.5, 3.3), ([(-.010, .197), (.042, .207), (.088, .196), (.108, .174)], 2.0, 2.7), ([(.000, .146), (.026, .147), (.044, .137)], 1.8, 2.2), ([(.016, .176), (.044, .177), (.062, .166)], 1.4, 1.7), ([(.050, .200), (.080, .190), (.098, .168)], 1.3, 1.5)]          # (z, y) nhin tu ben: vong tren goi tran nhu anh chinh


CHEM = [("mat", [(-.196, .236), (-.150, .172), (-.112, .112), (-.094, .070)], 3.3, 3.4), (-1, [(.100, .010), (.040, -.034), (-.030, -.078), (-.075, -.100)], 3.4, 3.4), (-1, [(.070, -.085), (.030, -.128), (-.012, -.166)], 2.6, 2.6), ("mat", [(.128, .112), (.172, .066), (.206, .034)], 2.7, 2.8), (1, [(.060, .150), (.020, .100), (-.030, .040)], 3.0, 3.0), ("mat", [(.030, .243), (.052, .206), (.060, .180)], 1.8, 2.6)]          # vet dao chem dai, thang, cat ngang qua cac lon


def khac_net(P, N, cay):
    """Khac cac net tay (V nhon hai dau, ba via noi hai ben) va lo chan rau. cay: BVH luoi goc. Tra ve h, khe."""
    h, khe, tr = np.zeros(len(P), F4), np.zeros(len(P), F4), np.zeros(len(P), F4); R0 = np.random.RandomState(31)
    def chieu(a, b, tu): o, d = (Vector((a, b, 1)), Vector((0, 0, -1))) if tu == "mat" else (Vector((tu, b, a)), Vector((-tu, 0, 0))); p = cay.ray_cast(o, d)[0]; return None if p is None else np.array(p)
    def net(C, g, D, day=.012):
        m = np.nonzero(((P > C.min(0) - .012) & (P < C.max(0) + .012)).all(1))[0]
        if not len(m): return
        p = P[m].astype(F4); X = C.astype(F4); c = ((p * p).sum(1)[:, None] - 2 * p @ X.T + (X * X).sum(1)).argmin(1); o = P[m] - C[c]; sau = (o * N[m]).sum(1); o = o - N[m] * sau[:, None]; x = np.linalg.norm(o, axis=1); t = c / (len(C) - 1); vu = np.sin(np.pi * np.clip(t * .94 + .03, 0, 1)) ** .55 * (np.abs(sau) < day); w = g * (.35 + .65 * vu) + 1e-6
        v = np.maximum(1 - x / w, 0) ** 1.15 * vu; h[m] = np.minimum(h[m], -D * v) + .16 * D * vu * np.exp(-((x - 1.7 * w) / (.55 * w)) ** 2); khe[m] = np.maximum(khe[m], np.maximum(1 - x / (1.15 * w), 0) * vu * min(D / .0018, 1))
    for tu, C, g, D in CHEM:
        X = [chieu(a, b, tu) for a, b in spline(C, 500)]; X = np.array([x for x in X if x is not None]); i = khe.copy(); net(X, g * 1e-3, D * 1e-3, .006); m = khe > i; tr[m] = np.maximum(tr[m], khe[m] - i[m]); khe = i
    for f in (1, -1):
        for tu, ds in (("mat", _net_mat()), (f, NET_BEN)):
            for C, g, D in ds:
                C = np.array(C) + R0.normal(size=(len(C), 2)) * .0014; C = spline(C, 48); X = [chieu(*((f * a, b, "mat") if tu == "mat" else (a, b, f))) for a, b in C]; X = [x for x in X if x is not None]
                if len(X) < 12: continue
                X = np.array(X); nhay = np.nonzero(np.linalg.norm(np.diff(X, axis=0), axis=1) > .016)[0]; X = X[: nhay[0] + 1] if len(nhay) else X          # tia nhay sang mat sau: cat tai do
                if len(X) >= 8: X = lv.deu(X, max(int(np.linalg.norm(np.diff(X, axis=0), axis=1).sum() / .0006), 12)); net(X, g * 1e-3 * R0.uniform(.85, 1.2), D * 1e-3 * R0.uniform(.8, 1.2))
        for a, b in LO_RAU:
            c = chieu(f * a + R0.normal() * .001, b + R0.normal() * .001, "mat")
            if c is None: continue
            x = np.linalg.norm(P - c, axis=1); m = x < .009; w = R0.uniform(.0019, .0025); h[m] += (-.0024 * np.maximum(1 - (x[m] / w) ** 2, 0) + .0004 * np.exp(-((x[m] - 1.6 * w) / (.5 * w)) ** 2)).astype(F4); khe[m] = np.maximum(khe[m], ss(1.15 * w, .5 * w, x[m]))
    return h, khe, tr


def canh_cua(o): E = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", E); a, b = E[::2], E[1::2]; return a, b, np.maximum(np.bincount(a, minlength=len(o.data.vertices)) + np.bincount(b, minlength=len(o.data.vertices)), 1).astype(float)


def got_net(o, so):
    """Got sac luoi goc: khoet sau khe, dua cao song (loc sac nhieu co) roi ghi 'sau' = hoc lom rong va 'song' = song loi rong."""
    P, N = verts(o), normals(o); a, b, deg = canh_cua(o); q = gan_lon(so, P); w = (np.array([e["loai"] in ("bom", "la") for e in so] + [False])[q["i"]] * np.maximum(ss(.016, .007, _goi(P)), ss(.12, .06, q["t"])) * ss(.012, .004, q["d1"]))[:, None]; P = P * (1 - w) + kim_loai._lang(P, a, b, deg, 40) * w; S1 = kim_loai._lang(P, a, b, deg, 10); S2 = kim_loai._lang(S1, a, b, deg, 34); S3 = kim_loai._lang(S2, a, b, deg, 170); k1, k2, k3 = (((P - S) * N).sum(1) for S in (S1, S2, S3)); mong = ss(.35, .75, (N * nm(kim_loai._lang(N, a, b, deg, 12))).sum(1))          # nanh, mep mong: khong got
    h = (1.25 * k1).clip(-.0022, .0014) + (.40 * k2).clip(-.0026, .0014); paint(o, "sau", np.maximum(ss(.0010, .0075, -k2), ss(.0030, .0170, -k3))); paint(o, "song", ss(.0008, .0050, k2) * mong); return deform(o, lambda *_: P + N * (h * mong)[:, None])


def doc_mau(o, ten): x = np.empty(len(o.data.vertices) * 4, F4); o.data.color_attributes[ten].data.foreach_get("color", x); return x.reshape(-1, 4)[:, 0]


def vet_cu(P, N, song, seed=5):
    """Dau vet thoi gian: mop, me canh tren song loi, vet chem, ro duc. Tra ve h, trang (kim loai moi lo)."""
    R0 = np.random.RandomState(seed); h, tr = np.zeros(len(P), F4), np.zeros(len(P), F4); loi = np.nonzero(song > .55)[0]
    for _ in range(60): c = P[R0.randint(len(P))]; x = ((P - c) ** 2).sum(1); r = R0.uniform(.007, .022); m = x < r * r; h[m] -= (r * R0.uniform(.09, .17) * (1 - x[m] / r ** 2) ** 1.6).astype(F4)
    for _ in range(170):          # me nho tren song: lat cat phang nghieng
        i = loi[R0.randint(len(loi))]; r = R0.uniform(.0030, .0075); d = nm(np.cross(N[i], R0.normal(size=3))); o = P - P[i]; m = np.nonzero((o * o).sum(1) < (2.2 * r) ** 2)[0]; o = o[m]; y = o @ d; x = np.sqrt(np.maximum((o * o).sum(1) - y * y, 0)); v = np.maximum(1 - np.abs(y) / (r * .55), 0) * np.maximum(1 - (x / (2.1 * r)) ** 2, 0); h[m] -= (R0.uniform(.0012, .0028) * v).astype(F4); tr[m] = np.maximum(tr[m], ss(.1, .5, v))
    a, g = vet_chem(P, N, 22, (.025, .10), .0010, seed=seed + 2); b, g2 = vet_chem(P, N, 7, (.06, .15), .0026, seed=seed + 3); return h + .0011 * a + .0026 * b, np.maximum(tr, np.maximum(.35 * g, .8 * g2))


def day_ham(so, r, P, lam=.054, A=.0078, bx=.0036):
    """Day cuon khac chim tren go vanh ham, giua hai ranh doc: mot net luon song, trong moi bung song mot vong oc nho; mon mat tung quang. Tra ve net 0..1."""
    i = next(i for i, e in enumerate(so) if e["loai"] == "ham"); m = np.nonzero((r["i"] == i) & (r["d1"] < .010) & (np.abs(r["q"]) < .34))[0]; net = np.zeros(len(P), F4); s, a = r["s"][m] + (P[m, 0] < 0) * .021, r["q"][m] * np.pi / 2 * r["W"][m]
    k = np.floor(2 * s / lam); x = s - (k + .5) * lam / 2; y = a * np.where(k % 2, -1, 1); w = 2 * np.pi / lam; d = np.abs(y - A * np.cos(w * x)) / np.sqrt(1 + (A * w * np.sin(w * x)) ** 2); y = y + .0030; c = np.hypot(x, y); d2 = np.abs((c / bx - np.arctan2(y, x) / (2 * np.pi) + .5) % 1 - .5) * bx; d = np.minimum(d, np.where(c < .0072, d2, 1.))
    net[m] = np.maximum(1 - d / .00125, 0) ** .9 * ss(.05, .12, r["t"][m]) * ss(.95, .90, r["t"][m]) * ss(-.50, -.15, tach(lambda p: fbm(p, 24, 3, seed=15), P[m])); return net


def chi_tiet(k, o, cay):
    """Khac toan bo chi tiet len ban cao da chia min o; ghi cac thuoc tinh cho vat lieu dong_vai()."""
    P, N = verts(o), normals(o); song, sau, dv = doc_mau(o, "song"), doc_mau(o, "sau"), _vom(P); r = gan_lon(k.so, P); h, khe, tong = khac_soi(k.so, r, P, dv); ngoai = ss(-.012, -.006, dv); lon = ss(.010, .004, r["d1"])
    be = (r["W"] / .020).clip(.35, 1.); ke = ss(.0040 * be, .0004, r["d2"] - r["d1"]) * ss(.011, .004, r["d1"]) * be; ria = be * ss(.0046, .0006, np.maximum(np.abs(r["d1"] + .0015), np.abs(dv + .001))); cr = np.maximum(ke, ria * (r["i"] >= 0)); h = h * (1 - .7 * cr) - .0036 * cr          # khe sac giua hai lon va chan lon
    h2, khe2, tr2 = khac_net(P, N, cay); nen_ = (1 - lon) * ss(.012, .003, np.abs(dv)) * ss(.17, .10, P[:, 2]) * ss(.12, .02, P[:, 1]) * ss(-.165, -.150, P[:, 2]) * ss(.70, .85, np.abs(N[:, 0])); h = h + h2
    # nen tam ham: dap cham nhu do cham noi, sam mau
    g = .0052; q = P[:, [2, 1]] / g; q = np.stack([q[:, 0] + .5 * (np.floor(q[:, 1]) % 2), q[:, 1]], 1); f = q - np.floor(q) - .5; cham = np.maximum(1 - (f * f).sum(1) / .30 ** 2, 0) * nen_; net = day_ham(k.so, r, P); h = h - .0012 * cham - .0015 * net
    mui_ = ss(1.10, .92, np.linalg.norm((np.abs(P) * (1, 0, 0) + P * (0, 1, 1) - (0, .150, .196)) / (.050, .036, .042), axis=1)); m = np.nonzero(mui_ > 0)[0]; a, b, _ = cells(P[m], 290, 3); h[m] -= (.00045 * mui_[m] * ss(.16, .02, b - a)).astype(F4)          # da mui san
    hv, tr = vet_cu(P, N, song); n1 = tach(lambda p: fbm(p, 30, 3, seed=4), P); n2 = tach(lambda p: fbm(p, 150, 2, seed=6), P); ro = ss(.36, .52, n2) * ss(-.1, .3, n1); h = h + hv + .0011 * n1 + .00030 * n2 - .0008 * ro + .0010 * tach(lambda p: bua(p, 44, 3), P) * (1 - .6 * lon)
    h = h * ngoai; paint(o, "khe", np.maximum.reduce([khe, khe2, cr ** 1.2, .55 * cham, .62 * net, .5 * ro]) * ngoai); paint(o, "tong", .5 + .5 * tong); paint(o, "moi_", np.maximum(tr, tr2) * ngoai); paint(o, "nen_", nen_ * ngoai); paint(o, "mat_", np.maximum(ss(1.15, .75, np.linalg.norm((np.abs(P) * (1, 0, 0) + P * (0, 1, 1) - (.0205, .122, .209)) / (.0125, .0095, .0145), axis=1)), 1 - ss(.80, 1.10, np.linalg.norm((np.abs(P) * (1, 0, 0) + P * (0, 1, 1) - (.096, .157, .118)) @ _xo(27) / (.054, .0165, .042), axis=1)))); return deform(o, lambda *_: P + N * h[:, None])


def dong_vai():
    """Dong co gia cua giap vai: gi nau den dong trong khe va hoc, song mon vang nhat, moi soi mot sac, nham bong khong deu."""
    n = Nut("DongVai"); c, q = kim_loai._ct(n); x = kim_loai._xuoc(n); m, r, mt, h = kim_loai._dong(n, c, q, x, .30, .26, 1.14); A = n.attr; M = lambda a, b: n.math("MULTIPLY", a, b, clamp=True); X = lambda a, b: n.math("MAXIMUM", a, b); lon, vua, mn = n.noise(11, 5, .62, .5), n.noise(42, 6, .66, .4), n.noise(170, 4, .65)
    m = n.mix(m, n.mix(srgb("#8F7850"), srgb("#EBDCB4"), A("tong")), .40)          # sac rieng tung soi
    gia = n.ramp(n.mix(lon, vua, .45), (.44, 0), (.62, 1)); m = n.mix(m, srgb("#5A411F"), M(gia, .34)); r = n.mix(n.mix(r, .36, .45), .60, M(gia, .7))          # mang gi nau loang, nham loang lo
    s = M(n.ramp(A("sau"), (.05, 0), (.30, .55), (.72, 1)), n.ramp(vua, (.25, .60), (.55, 1.))); s = X(s, M(A("nen_"), .94)); m = n.mix(m, srgb("#1C1008"), M(s, .92)); r = n.mix(r, .78, s); mt = n.mix(mt, .55, M(s, .8))
    k_ = n.ramp(A("khe"), (.06, 0), (.70, 1)); m = n.mix(m, srgb("#130A05"), M(k_, .92)); r = n.mix(r, .84, k_); mt = n.mix(mt, .35, k_)
    e = M(X(M(c, .95), M(A("song"), .75)), n.ramp(n.mix(vua, mn, .35), (.34, .15), (.56, 1.))); e = M(e, n.math("SUBTRACT", 1., k_)); m = n.mix(m, srgb("#F8EECF"), M(e, .92)); r = n.mix(r, .22, M(e, .85)); w = M(A("moi_"), .80); m = n.mix(m, srgb("#F9ECC8"), w); r = n.mix(r, .30, w); r = n.math("ADD", r, n.math("MULTIPLY", n.math("SUBTRACT", mn, .5), .30))
    y = n.add("ShaderNodeHueSaturation"); y.inputs["Saturation"].default_value = 1.02; n.put(y.inputs["Color"], m); m = y.outputs[0]; o_ = A("mat_"); m = n.mix(m, srgb("#0A0604"), M(o_, .95)); r = n.mix(r, .55, o_)
    m, r, mt = kim_loai._phu(n, m, r, mt, X(q, k_), .05, .30, None); return n.xong(m, r, mt, h, .30, .0013)


def gi_khe(ten, dam=.90):
    """Nhuom gi nau den vao moi hoc va khe theo ban do AO da nuong (kenh R cua ORM): mau toi di, nham len, bot kim loai. Loang lo theo dom de khong deu nhu son."""
    G = {h: bpy.data.images.load(os.path.join(TEX, ten + h + ".png"), check_existing=True) for h in ("_BC", "_ORM")}; [g.reload() for g in G.values()]; B, O = pixels(G["_BC"]).copy(), pixels(G["_ORM"]).copy(); n = len(B); A = O[..., 0]
    for _ in range(max(round(n / 1024), 1)): A = .5 * A + .125 * sum(np.roll(A, d, x) for d in (1, -1) for x in (0, 1))          # bot hat nhieu cua AO
    y, x = np.meshgrid(np.arange(n) / n, np.arange(n) / n, indexing="ij"); q = np.stack([x.ravel(), y.ravel(), x.ravel() * 0], 1); sang = B[..., :3] @ np.array((.3, .59, .11), F4); dom = tach(lambda p: fbm(p, 26, 4, .6, 3), q).reshape(n, n); p = (ss(.94, .44, A + .18 * dom) * dam * (1 - .75 * ss(.74, .86, sang))).astype(F4)[..., None]
    B[..., :3] = B[..., :3] * (1 - p) + np.array((.105, .062, .030), F4) * p; O[..., 1:2] = O[..., 1:2] * (1 - p) + .80 * p; O[..., 2:3] = O[..., 2:3] * (1 - .55 * p)
    for h, X in (("_BC", B), ("_ORM", O)): i = _img(ten + "_t", n, h != "_BC"); i.pixels.foreach_set(X.ravel()); save_png(i, os.path.join(TEX, ten + h + ".png")); bpy.data.images.remove(i); G[h].reload()


def chia_min(o, muc, giu):
    """Tach mat ngoai nhin thay (giu) ra chia min 'muc' lan, phan khuat giu tho. Tra ve [min, tho]."""
    P = verts(o); F = np.empty(len(o.data.loops), np.int32); o.data.loops.foreach_get("vertex_index", F); F = F.reshape(-1, 4); f = giu[F].all(1); ra = []
    for ten, m in ((o.name, f), (o.name + "_tho", ~f)):
        i, q = np.unique(F[m], return_inverse=True); x = luoi(ten + "_", P[i], q.reshape(-1, 4), o.data.materials[0]); [paint(x, t, doc_mau(o, t)[i]) for t in ("sau", "song")]; ra.append(x)
    bpy.data.objects.remove(o); ra[0] = subdiv(ra[0], muc) if muc else ra[0]; ra[0].data.polygons.foreach_set("use_smooth", [True] * len(ra[0].data.polygons)); return ra


def nan_su_tu(v=.0024):
    k = Nan((0, -.31, -.215), (.345, .305, .275), v); lo, hi = k.lo, k.lo + k.v * k.n; C, L = k.cau, k.loc
    k.ham(lambda P: _vom(P), lo, hi, 0)
    def lon(D, w, **kw): P, N = zip(*[_vo(*d) for d in D]); L(P, w, nor=np.array(N), **{**dict(ranh=2, sau=.24, vuot=True, k=.004, nhon=.35), **kw})
    k.loai = "bom"          # ---- bom: nam sau nep rong khong deu, chay tu tran va thai duong ve co nhu dong chay
    lon([(.000, .24, .075, -.004), (.010, .25, .030, .006), (.018, .25, -.030, .006), (.006, .25, -.095, .002), (.014, .25, -.165, -.012)], [.030, .046, .050, .044, .032], ranh=2, sau=.22, vuot=None)
    lon([(.050, .23, .070, -.004), (.085, .24, .020, .004), (.100, .24, -.045, .006), (.080, .24, -.110, .002), (.092, .24, -.168, -.014)], [.030, .050, .058, .048, .032], ranh=3, sau=.20, vuot=None, lech=.5)
    lon([(.190, .165, .040, -.014), (.232, .150, -.015, .012), (.245, .165, -.070, .022), (.215, .190, -.125, .022), (.225, .180, -.190, .010)], [.018, .042, .054, .046, .036], ranh=3, sau=.24, vuot=None)
    # goi tran: khoi phong to tron min o hai ben tran (net chinh cua anh)
    c, g = _vo(.150, .180, .015, -.002); C(c, (.092, .058, .092), (0, 0, -34), k=.009); c, g = _vo(.105, .215, .035, -.006); C(c, (.075, .044, .066), (0, 0, -20), k=.010)
    k.loai = "mat"          # ---- mat: song mui, mui tron nho cao, mom
    C((0, .150, .085), (.125, .082, .062), k=.03); C((0, .078, .125), (.112, .072, .085), k=.030); C((.046, .076, .172), (.054, .041, .050), (0, 22, -8), k=.018); C((.150, .070, .070), (.070, .062, .060), (0, 30, 0), k=.022)
    L([(0, .205, .092), (0, .182, .128), (0, .158, .158), (0, .150, .180)], [.040, .031, .030, .036], [.026, .024, .026, .026], k=.008)
    C((0, .153, .195), (.040, .032, .032), k=.009); C((.033, .139, .180), (.024, .022, .024), k=.007)                         # chop mui, canh mui
    C((.0205, .124, .209), (.0115, .0080, .013), (28, 0, 20), k=.005, am=True); L([(0, .114, .217), (0, .094, .223), (0, .074, .232)], [.003, .006, .008], .010, k=.009, am=True)          # lo mui, nhan trung
    # hoc mat, con nguoi, mi, go may giu xech
    C((.094, .158, .130), (.064, .026, .048), (0, 24, 27), k=.012, am=True); C((.094, .155, .113), (.043, .026, .023), (0, 24, 24), k=.004)
    L([(.036, .141, .140), (.062, .158, .137), (.098, .176, .121), (.142, .192, .090)], [.004, .0085, .0100, .004], k=.003, loai="tron"); L([(.036, .137, .140), (.068, .133, .137), (.108, .147, .118), (.148, .180, .086)], [.004, .0085, .0095, .004], k=.003, loai="tron")
    L([(.010, .168, .156), (.040, .177, .158), (.088, .200, .136), (.142, .220, .094), (.192, .218, .042)], [.014, .023, .027, .025, .010], [.015, .023, .026, .023, .010], k=.008)
    L([(.0165, .188, .070), (.021, .191, .106), (.014, .182, .146)], [.006, .013, .007], .011, k=.009); L([(.052, .184, .072), (.053, .194, .106), (.038, .187, .140)], [.005, .012, .006], .011, k=.009)          # nep cau may
    # nep ma: tu canh mui vong xuong khoe mom; go ma keo ra sau
    L([(.040, .134, .172), (.066, .108, .184), (.104, .078, .166), (.142, .048, .136), (.184, .010, .112), (.212, -.040, .094)], [.007, .015, .020, .022, .021, .008], k=.008)
    L([(.050, .124, .154), (.098, .117, .141), (.150, .118, .115), (.202, .096, .080), (.240, .050, .056), (.262, .000, .040)], [.006, .016, .023, .024, .018, .005], k=.009)
    # vom mieng khoet xuyen, moi tren cuon day chay thanh vanh ham xuong mui duoi
    k.ham(_mieng, lo, hi, .006, True)
    L([(0, .056, .228), (.022, .044, .234), (.056, .032, .224), (.096, .027, .192), (.138, .021, .154), (.176, .003, .124), (.206, -.038, .104)], [.008, .013, .018, .019, .019, .020, .018], k=.008, loai="moi", nhom="ham")
    L([(0, .040, .200), (.050, .030, .186), (.110, .022, .140), (.165, .002, .100)], [.024, .022, .020, .016], .018, k=.005, loai="tron")
    V = [(.176, .010, .114), (.208, -.030, .102), (.224, -.080, .094), (.229, -.135, .087), (.230, -.190, .076), (.228, -.232, .066), (.232, -.258, .074), (.246, -.270, .092)]; L(V, [.014, .023, .027, .026, .024, .021, .015, .003], [.012, .018, .019, .019, .018, .016, .012, .003], nor=(.85, 0, .52), ranh=1, sau=.12, k=.007, loai="ham", nhom="ham")
    C((0, .058, .219), (.026, .0125, .0135), k=.010)          # lap khe giua moi va mom
    L([(.056, .038, .212), (.064, .012, .223), (.063, -.016, .222), (.055, -.038, .213)], [.0170, .0145, .0095, .0025], k=.004, loai="tron")          # hai nanh tren ngan, map
    k.loai = "la"          # ---- tam ham: la lua chu S chong len nhau, vong co chu C, cuon oc, hoa thi tron
    X = .285; la = lambda D, w, **kw: lon([(X, y, z, n) for z, y, n in D], w, **{**dict(ranh=2, sau=.28, k=.004), **kw})
    la([(.010, .112, -.014), (-.055, .078, .010), (-.088, .020, .015), (-.080, -.030, .010), (-.055, -.052, .002)], [.012, .023, .024, .016, .005], vuot=None, ranh=1, sau=.12)
    la([(.030, .132, -.014), (-.030, .118, .008), (-.085, .122, .012), (-.140, .134, .008), (-.185, .140, .002)], [.010, .018, .020, .018, .014], ranh=1, sau=.12, vuot=None)
    la([(.062, .112, -.016), (.022, .068, .013), (-.024, .010, .022), (-.044, -.050, .018), (-.028, -.100, .004)], [.014, .031, .034, .025, .006], vuot=None, lech=.35)
    la([(.112, .074, -.014), (.062, .036, .014), (.018, -.016, .027), (-.002, -.070, .024), (.010, -.120, .014), (.034, -.136, .002)], [.010, .024, .027, .023, .014, .004], ranh=1, sau=.12, vuot=None)
    la([(.124, .034, -.014), (.084, -.004, .012), (.048, -.058, .020), (.038, -.118, .016), (.052, -.176, .002)], [.012, .028, .030, .022, .005], vuot=None, lech=-.3)
    def xo(z0, y0, r0, r1, a0, vong, w, duoi=(), nh=1.):
        a = np.radians(np.linspace(a0, a0 + 360 * vong, 22)); r = np.linspace(r0, r1, 22); D = [(X, y, z, .012 if i else -.006) for i, (z, y) in enumerate(duoi)] + [(X, y0 + q * math.sin(b), z0 + q * math.cos(b), (.013 + .010 * i / 21) * nh) for i, (q, b) in enumerate(zip(r, a))]
        lon(D, np.r_[np.linspace(w * .6, w, len(duoi) + 6), np.linspace(w, w * .62, 16)], vuot=None, ranh=0, k=.003, loai="cuon"); p, g = _vo(X, y0, z0, .016 * nh); C(p, (r1 * .95,) * 3, k=.003)
    xo(-.136, .058, .054, .016, 30, -1.10, .0205, ((-.070, .040),)); xo(-.076, -.088, .043, .014, 100, 1.35, .0165, ((-.150, -.030),)); la([(-.105, -.146, .000), (-.060, -.158, .012), (-.012, -.150, .014), (.030, -.150, .010), (.060, -.178, .002)], [.006, .014, .017, .014, .005], ranh=1, sau=.15, vuot=None)
    p, g = _vo(.270, -.208, .012, .003); t = nm(A3(0, 1, 0) - g * g[1]); b = np.cross(g, t); C(p, (.024, .036, .036), k=.004)
    for i in range(6): a = i * math.pi / 3; e = t * math.cos(a) + b * math.sin(a); L([p + e * .008 + g * .013, p + e * .020 + g * .019, p + e * .031 + g * .012], [.005, .0115, .008], .007, nor=g, k=.002, loai="hoa")
    C(p + g * .021, (.0090,) * 3, k=.002); s = np.linspace(0, 2 * math.pi, 25); k.loc([p + (t * math.cos(q) + b * math.sin(q)) * .040 + g * .003 for q in s], .0065, nor=g, k=.003, tho=True, loai="tron")
    # ---- khoet long, cat mep co va mep duoi, vien
    k.ham(lambda P: _vom(P, .021), lo, hi, .004, True)
    n_ = nm(A3(0, -.50, -.87)); p_ = A3(0, -.125, -.108); k.cat(p_, n_, .003); k.cat((0, 0, -.186), (0, 0, -1), .003); k.cat((0, -.262, 0), (0, -1, 0), .022)
    def vien(r, day, w):
        """Go tron chay doc mep co: giao cua mat vom (nong day) voi mat cat."""
        def f(P): d = _vom(P, -day); e = np.maximum((P - p_) @ n_, -.186 - P[..., 2]); return np.where(P[..., 1] < -.240, .5, np.sqrt(d * d + (e + r * .6) ** 2) - r)
        k.ham(f, lo, hi, w)
    vien(.0125, .003, .004)
    # vanh che co: vien tron moc ra 2-3 cm quanh nua tren cua dau, tat dan ve hai ben
    moc = lambda P: .056 * ss(.02, .17, P[..., 1])
    def dia(P): r = _vom(P, -.002); return np.maximum.reduce([np.abs(P[..., 2] + .176) - .0055, r - moc(P), -r - .020, -P[..., 1] + .06])
    def go(P): r = _vom(P, 0.) - moc(P) - .001; z = P[..., 2] + .174; return np.sqrt(r * r + z * z + np.minimum(P[..., 1] - .06, 0) ** 2) - .0092
    def loe(P): r, z = _vom(P, -.002), P[..., 2]; return np.maximum.reduce([np.abs(z + .128) - .048, (r - (moc(P) - .004) * ss(-.070, -.172, z) ** 1.6) * .8, -r - .010, -P[..., 1] + .03])          # suon loe noi bom vao vien, nhin truoc khong ho khe
    k.ham(dia, lo, hi, .006); k.ham(loe, lo, hi, .008); k.ham(go, lo, hi, .003)
    return k


_xo = lambda g: np.array([[math.cos(R(g)), -math.sin(R(g)), 0], [math.sin(R(g)), math.cos(R(g)), 0], [0, 0, 1]])


def su_tu(chi_cao=False, n=8450, muc=2):
    """Giap vai trai. Ban cao: nan khoi -> got net -> chia min mat ngoai (muc) -> khac chi tiet -> dat vao vai. Tra ve ([cao], thap)."""
    k = nan_su_tu(); goc = luoi("VaiL_h", *k.mang(), dong_vai()); cay = BVHTree.FromPolygons([tuple(p) for p in verts(goc)], [tuple(p.vertices) for p in goc.data.polygons]); got_net(goc, k.so); P = verts(goc); his = chia_min(goc, muc, (_vom(P) > -.0125) & (P[:, 2] > -.183)); chi_tiet(k, his[0], cay); print("  khac su tu: %d dinh, %.0fs" % (len(his[0].data.vertices), time.time() - T0))
    for hi in his:
        P0 = verts(hi); d = _vom(P0); trong = ss(-.010, -.017, d); mat = 1 - ss(.75, 1.15, np.linalg.norm((np.abs(P0) * (1, 0, 0) + P0 * (0, 1, 1) - (.096, .157, .118)) @ _xo(27) / (.052, .0155, .040), axis=1)); cao(hi, np.maximum(.85 * trong, .80 * mat), to=8., khe=1.2)
    lo = None if chi_cao else thap_su_tu(k, n)
    for o in (*his, lo):
        if o: deform(o, lambda P, N: lan_sau(P)); dat(o, C_VAI, NHIN)
    return his if chi_cao else (his, lo)


def thap_su_tu(k, n):
    """Luoi thap: giam mat (long trong thua hon mat ngoai), xoa manh vun va mat trung, roi mo UV: ca mat ngoai la MOT dao (chieu toa tu tam vom, noi long), phan con lai la dao nho."""
    lo = luoi("VaiL", *k.mang(3, 1, lambda P: ss(.02, .08, P[..., 2]), .002)); t = .2 + .8 * ss(-.012, -.018, _vom(verts(lo))); g = lo.vertex_groups.new(name="w"); [g.add(np.nonzero(np.round(t, 1) == x)[0].tolist(), float(x), "REPLACE") for x in np.unique(np.round(t, 1)) if x > 0]
    m = lo.modifiers.new("d", "DECIMATE"); m.ratio = n / tris(lo); m.use_symmetry = True; m.symmetry_axis = "X"; m.vertex_group = "w"; m.vertex_group_factor = 6.; apply(lo); lo.vertex_groups.clear(); don_vun(lo); me = lo.data; me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    F = np.array([p.vertices[:] for p in me.polygons]); P = verts(lo); C = P[F].mean(1); N = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]); A = np.linalg.norm(N, axis=1) / 2; N = nm(N); G = A3(0, -.03, -.085); D = nm(C - G); x = ((N * D).sum(1) > .10) & (_vom(C) > -.010)
    E = {}; [E.setdefault((min(a, b), max(a, b)), []).append(i) for i, f in enumerate(F) for a, b in zip(f, np.roll(f, -1))]; K = np.array([v for v in E.values() if len(v) == 2])
    for _ in range(4): s_ = np.bincount(K[:, 0], x[K[:, 1]], len(F)) + np.bincount(K[:, 1], x[K[:, 0]], len(F)); x = np.where(s_ >= 2, True, np.where(s_ <= 1, False, x)) if _ else np.where(s_ == 3, True, np.where(s_ == 0, False, x))
    nh = np.arange(len(F)); kk = K[x[K[:, 0]] & x[K[:, 1]]]
    while True:
        cu = nh.copy(); np.minimum.at(nh, kk[:, 0], nh[kk[:, 1]]); np.minimum.at(nh, kk[:, 1], nh[kk[:, 0]]); nh = nh[nh]
        if (cu == nh).all(): break
    w = np.bincount(nh[x], A[x], len(F)); x &= nh == w.argmax(); d = nm(P - G) @ np.stack([(1, 0, 0), nm(A3(0, 1, -.12)), nm(A3(0, .12, 1))], 1); th = np.arccos(d[:, 2].clip(-1, 1)); f = np.arctan2(d[:, 1], d[:, 0]); U = np.stack([np.cos(f), np.sin(f)], 1) * th[:, None] * .3
    me.uv_layers.new(name="UVMap"); bpy.ops.object.select_all(action="DESELECT"); lo.select_set(True); bpy.context.view_layer.objects.active = lo; bpy.context.scene.tool_settings.mesh_select_mode = (False, False, True); l = np.empty(len(me.loops) * 2, F4)
    chon = lambda q: (bpy.ops.object.mode_set(mode="OBJECT"), me.vertices.foreach_set("select", np.zeros(len(P), bool)), me.edges.foreach_set("select", np.zeros(len(me.edges), bool)), me.polygons.foreach_set("select", q), bpy.ops.object.mode_set(mode="EDIT"), bpy.ops.uv.select_all(action="SELECT")); het = np.ones(len(F), bool)
    def doc(): bpy.ops.object.mode_set(mode="OBJECT"); me.uv_layers[0].data.foreach_get("uv", l); L = l.reshape(-1, 3, 2); a, b = L[:, 1] - L[:, 0], L[:, 2] - L[:, 0]; return L, (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2
    ghi_ = lambda L: me.uv_layers[0].data.foreach_set("uv", L.ravel())
    e1, e2 = P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]; u1 = nm(e1); x2 = (e2 * u1).sum(1); y2 = np.linalg.norm(e2 - u1 * x2[:, None], axis=1) + 1e-9; x1 = np.linalg.norm(e1, axis=1) + 1e-9
    def ep(L):          # do gian nho nhat cua moi mat tren anh, so voi trung vi (mat bi ep det thi anh bi keo soc)
        a, b = (L[:, 1] - L[:, 0]) / x1[:, None], L[:, 2] - L[:, 0]; b = (b - a * x2[:, None]) / y2[:, None]; p = (a * a).sum(1) + (b * b).sum(1); d = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; t = np.sqrt(np.maximum((p - np.sqrt(np.maximum(p * p - 4 * d * d, 0))) / 2, 0)); return t / np.median(t[x])
    for vong in range(6):          # noi long dao chinh; mat nao bi lat hoac ep det (moi, rang) thi dua sang dao nho roi lam lai
        L, _ = doc(); L[:] = U[F]; ghi_(L); chon(x); bpy.ops.uv.minimize_stretch(fill_holes=False, blend=0., iterations=300); L, s_ = doc(); lat = x & ((s_ < 1e-9) | (ep(L) < .30))
        if not lat.any(): break
        x &= ~lat
    U = L.copy(); chon(~x); bpy.ops.uv.smart_project(angle_limit=math.radians(78), island_margin=.003, area_weight=.3); L, _ = doc(); L[x] = U[x]; L[~x] += 3; ghi_(L); chon(het); bpy.ops.uv.average_islands_scale()
    L, _ = doc(); t_ = ~x & (_vom(C) < -.012); L[t_] = L[t_].mean((0, 1)) + (L[t_] - L[t_].mean((0, 1))) * .45; ghi_(L)          # long trong khong ai nhin: chi cap it diem anh
    chon(het); bpy.ops.uv.pack_islands(margin=.003, rotate=True, shape_method="CONCAVE"); L, s_ = doc()
    print("  su tu thap: %d tam giac, dao chinh %d mat sau %d vong (%.0f%% dien tich anh), lat nguoc %d, %.0f px/m o 2048" % (len(F), x.sum(), vong + 1, 100 * np.abs(s_[x]).sum(), (s_[x] < 0).sum(), 2048 * math.sqrt(np.abs(s_[x]).sum() / A[x].sum()))); return lo


def don_vun(o, it=10):
    """Xoa manh roi duoi it dinh, mat trung ba dinh, dinh va canh mo coi."""
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.dissolve_degenerate(b, edges=b.edges, dist=1e-5); bmesh.ops.triangulate(b, faces=b.faces); b.verts.ensure_lookup_table(); thay, xoa, co = set(), [], {}
    for v in b.verts:
        if v in thay: continue
        q, M = [v], {v}
        while q:
            for e in q.pop().link_edges:
                for y in e.verts:
                    if y not in M: M.add(y); q.append(y)
        thay |= M; xoa += list(M) if len(M) < it else []
    bmesh.ops.delete(b, geom=xoa, context="VERTS"); trung = []
    for f in b.faces: i = tuple(sorted(v.index for v in f.verts)); co.setdefault(i, []).append(f)
    trung = [f for v in co.values() if len(v) > 1 for f in v]; bmesh.ops.delete(b, geom=trung, context="FACES"); bmesh.ops.delete(b, geom=[e for e in b.edges if not e.link_faces], context="EDGES"); bmesh.ops.delete(b, geom=[v for v in b.verts if not v.link_faces], context="VERTS"); b.to_mesh(o.data); b.free(); o.data.update(); print("  don vun %s: %d dinh roi, %d mat trung" % (o.name, len(xoa), len(trung))); return o


def nuong_long(lo, hi, ten, size, no, tia, mem=3, san=.0032):
    """Nuong voi long rieng: phong luoi thap theo phap tuyen da lam mem, tia khong bi quat rang luoc va khong hut trong hoc. Roi va cac diem anh truot tia."""
    q = copy(lo, "_long"); P, N0 = verts(q), normals(q); E = np.empty(len(q.data.edges) * 2, np.int32); q.data.edges.foreach_get("vertices", E); a, b = E[::2], E[1::2]; deg = np.maximum(np.bincount(a, minlength=len(P)) + np.bincount(b, minlength=len(P)), 1).astype(float)
    N = nm(kim_loai._lang(N0, a, b, deg, mem)); N = np.where(((N * N0).sum(1) < .72)[:, None], N0, N)          # vat mong nhu rang: lam mem se lam phap tuyen quay bay, giu ban goc
    T = BVHTree.FromPolygons([tuple(p) for p in P], [tuple(p.vertices) for p in q.data.polygons]); r = [T.ray_cast(Vector(p + n * 4e-4), Vector(n), no * 3)[3] for p, n in zip(P, N)]; r = np.array([no if d is None else max(min(no, .45 * d), san) for d in r]); deform(q, lambda *_: P + N * r[:, None])          # trong khe hep long thu lai cho khoi dam vao vach doi dien
    B = bpy.context.scene.render.bake; B.use_cage = True; B.cage_object = q; q.hide_render = True; bake(lo, hi, ten, size, tia / 2.5); B.cage_object = None; B.use_cage = False; bpy.data.objects.remove(q); return va_lo(ten)


def va_lo(ten, n=40):
    """Diem anh khong trung ban cao (nham = 0) lay mau lan tu diem anh dung canh do."""
    I = {}
    for h in ("_BC", "_N", "_ORM"): g = bpy.data.images.load(os.path.join(TEX, ten + h + ".png"), check_existing=True); g.reload(); I[h] = (g, pixels(g).copy())
    ok = I["_ORM"][1][..., 1] > .02; t0 = (~ok).mean()
    for _ in range(n):
        if ok.all(): break
        w = sum(np.roll(ok, s, a).astype(F4) for s in (1, -1) for a in (0, 1)); m = ~ok & (w > 0)
        for g, X in I.values(): X[m] = sum((np.roll(X, s, a) * np.roll(ok, s, a)[..., None])[m] for s in (1, -1) for a in (0, 1)) / w[m][:, None]
        ok = ok | m
    for h, (g, X) in I.items(): i = _img(ten + "_t", X.shape[0], h != "_BC"); i.pixels.foreach_set(X.ravel()); save_png(i, os.path.join(TEX, ten + h + ".png")); bpy.data.images.remove(i); g.reload()
    print("  va %s: %.1f%% diem anh ngoai dao hoac truot tia" % (ten, 100 * t0))


def lan_sau(P):
    """Bat doi xung nhe: tam ham phia lung ngan hon phia truoc (theo ban ve sau va ben), mat hoi vat."""
    x, y, z = P.T; m = ss(.02, .16, x) * ss(-.06, -.12, y); return np.stack([x, y + (-.07 - y) * .34 * m, z], 1)


def chup(R_, khac=()):
    """Anh kiem tra: ban tay bon phia, vai, bao cang (chi co phan tay), roi ca nguoi canh ban ve."""
    c = tuple(HO)
    for i, d in enumerate(((0, -1, 0), (0, 1, .1), (1, -.2, .1), (-.3, -.5, 1))): shoot("_tay_h%d" % i, center=c, width=.48, dir=d, px=700, only=R_)
    shoot("_tay_v2", center=(.78, -.12, 2.25), width=.95, dir=(1, -.1, .1), px=1000, only=R_); shoot("_tay_c0", center=(1.08, -.2, 1.90), width=.62, dir=(-.1, -1, .25), px=1000, only=R_); shoot("_tay_c2", center=(1.02, -.05, 1.92), width=.7, dir=(.3, 1, .1), px=1000, only=R_)
    for k in khac: load_part(k)
    for v in ("front", "the", "side", "rear"): shoot("_tay_s_" + v, v, px=1600)
    shoot("_tay_v0", center=(.80, -.2, 2.24), width=.95, dir=(-.15, -1, .12), px=1000); shoot("_tay_v1", center=(.75, -.1, 2.28), width=.95, dir=(.35, 1, .1), px=1000); shoot("_tay_r0", center=(-.95, -.2, 2.08), width=1.25, dir=(.1, -1, .1), px=1000)


print("LOW:", {m[0]: tris(m[1]) for m in MANH}, sum(tris(m[1]) for m in MANH), "HIGH:", sum(tris(h) for m in MANH for h in m[2]))
if XEM:
    LONG = long_thu() if "khonglong" not in ARGS else []; hs, ls = su_tu() if "khongsutu" not in ARGS else ([], None); print("long", [tris(o) for o in LONG])
    for m in MANH: m[1].hide_render = True
    if ls: ls.hide_render = True
    ghost(skip=("tay",)); chup(LONG + [h for m in MANH for h in m[2]] + hs)
    sys.exit(0)


# ================================================================== nuong: tach roi tung manh cho khoi dinh bong nhau, nuong chung mot anh, roi dua ve cho cu
UU = dict(ao=.74, op=.85, dai=.9, cang=1.42, la=1.05)          # mat do diem anh rieng: bao cang la hoa tiet chinh, ao phan lon bi che


def nuong_giap():
    lo_, hi_ = [], []
    for i, (ten, lo, hi, x) in enumerate(MANH):
        skin(lo, x) if isinstance(x, list) else set_weights(lo, list(x), np.tile(list(x.values()), (len(lo.data.vertices), 1))); d = np.array([(i % 7) * 1.1, 3 + (i // 7) * 1.1, 0]); a = lo.data.attributes.new("pid", "INT", "POINT"); a.data.foreach_set("value", np.full(len(lo.data.vertices), i, np.int32))
        for o in (lo, *hi): deform(o, lambda P, N: P + d)
        lo_.append(lo); hi_ += hi; lo["d"] = 0
    lo = join(lo_, "tay_giap_l"); bpy.context.view_layer.objects.active = lo; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode="OBJECT")
    n = len(lo.data.loops); L = np.empty(n * 2, F4); V = np.empty(n, np.int32); U = lo.data.uv_layers[0].data; U.foreach_get("uv", L); lo.data.loops.foreach_get("vertex_index", V); q = lay_pid(lo)[V]; L = L.reshape(-1, 2) * np.array([UU.get(m[0].rstrip("0123456789"), 1.) for m in MANH], F4)[q][:, None]; U.foreach_set("uv", L.ravel())
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=.0035, rotate=True); bpy.ops.object.mode_set(mode="OBJECT")
    bake(lo, hi_, "tay_giap", CO, cage=.014); [bpy.data.objects.remove(o) for o in hi_]; pid = lay_pid(lo); D = np.stack([(pid % 7) * 1.1, 3 + (pid // 7) * 1.1, pid * 0.], 1); deform(lo, lambda P, N: P - D); return lo


def lay_pid(o): p = np.empty(len(o.data.vertices), np.int32); o.data.attributes["pid"].data.foreach_get("value", p); return p


def bong_khe(o, ten, size, xa=.10, k=.9):
    """Nuong them AO cua ca canh tay da lap (la giap de len ao, ke ngon tay...) roi nhan vao kenh R cua ORM va lam toi nhe anh mau."""
    s = bpy.context.scene; w = s.world or bpy.data.worlds.new("w"); s.world = w; w.light_settings.distance = xa; m = bpy.data.materials.new("_ao"); m.use_nodes = True; cu = o.data.materials[0]; o.data.materials.clear(); o.data.materials.append(m); i = _img(ten + "_ao", size, True); t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = i; m.node_tree.nodes.active = t
    s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.samples = 48; s.render.threads_mode = "FIXED"; s.render.threads = 5; s.render.bake.use_selected_to_active = False; s.render.bake.margin = 12
    for q in s.objects: q.select_set(q == o)
    bpy.context.view_layer.objects.active = o; bpy.ops.object.bake(type="AO", use_clear=True); A = pixels(i)[..., :1].copy(); o.data.materials.clear(); o.data.materials.append(cu); w.light_settings.distance = 10.
    for hau, he in (("_ORM", k), ("_BC", .35)):
        p = os.path.join(TEX, ten + hau + ".png"); g = bpy.data.images.load(p, check_existing=True); g.reload(); X = pixels(g).copy(); X[..., : 1 if hau == "_ORM" else 3] *= (1 - he + he * A); h = _img(ten + "_t", size, hau == "_ORM"); h.pixels.foreach_set(X.ravel()); save_png(h, p); bpy.data.images.remove(h); g.reload()
    bpy.data.images.remove(i)


from bo_dung import _img
MEO = [((-1.12, -.31, 1.90), .075, .016), ((-1.02, -.245, 1.80), .06, .012), ((-1.17, -.10, 1.90), .07, .014), ((-.86, .135, 1.93), .06, .013), ((-.80, -.24, 2.33), .06, .013), ((-.66, .10, 2.48), .07, .016)]          # vet mop rieng ben phai: tam, ban kinh, sau


def sang_phai(o, ten):
    q = mirror_x(o, ten)
    for g in q.vertex_groups: g.name = "~" + g.name
    for g in q.vertex_groups: n = g.name[1:]; g.name = n[:-2] + "_r" if n.endswith("_l") else n
    def f(P, N):
        for c, r, h in MEO: d = np.linalg.norm(P - c, axis=1) / r; P = P - N * (h * np.maximum(1 - d * d, 0) ** 2)[:, None]
        return P
    return deform(q, f)


hs, ls = su_tu(); ls.name = ls.data.name = "tay_vai_l"; rigid(ls, "pauldron_l"); [setattr(h, "hide_render", True) for m in MANH for h in m[2]]
nuong_long(ls, hs, "tay_vai", CO, .014, .045); [bpy.data.objects.remove(o) for o in hs]; gi_khe("tay_vai"); giap_l = nuong_giap(); bong_khe(giap_l, "tay_giap", CO); bong_khe(ls, "tay_vai", CO, .07, .6)
LONG = long_thu(); long_l = join(LONG, "tay_long_l")
giap_r, vai_r, long_r = sang_phai(giap_l, "tay_giap_r"), sang_phai(ls, "tay_vai_r"), guong_x(long_l, "tay_long_r"); CUOI = [giap_l, ls, long_l, giap_r, vai_r, long_r]
for o in (giap_l, giap_r): o.data.attributes.remove(o.data.attributes["pid"])
finish("tay", CUOI, 40000)
if "anh" in ARGS:
    KHAC = [k for k in ("dau", "nguc", "chan", "dao", "lung", "choang") if os.path.exists(os.path.join(PARTS, k + ".blend"))]; ghost(skip=("tay", *KHAC, *(("hong",) if "choang" in KHAC else ()))); chup(CUOI, KHAC)
