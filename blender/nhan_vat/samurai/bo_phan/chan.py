"""Hai chan samurai tu that lung xuong: quan phong vai bong day xanh re (mo phong vai that roi tum vao mieng ong giap), tam che dui ba la thep treo day da ben PHAI, day da ben TRAI,
ong giap cang chan (suneate) nep sat son den tren vai cham buoc ba day det do, tat tabi cham tach ngon cai, dep rom waraji co day rom quan co chan.
Ong giap, day do, tat, dep dung chan TRAI roi soi guong sang phai (chung mot o UV); quan va tam che dui rieng tung ben.
Chay:  python chay.py bo_phan/chan.py [nhanh (chup ban cao, khong nuong)] [nuong=512] [ao=8] [chi=quan,ong,...] [chup=front@sam_dung,...] [px=900] [mophong (chay lai mo phong vai)] [nguoi (chup cung nguoi dat xam)] [giu_anh (khong nuong lai)] [lap_lo] [thu=<thu muc> (ghi anh va vat thu sang cho khac)] [xem kem=vat,... (chup ban da luu)]"""
from om_nguoi import *
from vat_lieu import *
import vat_lieu as VL, om_nguoi as ON
from om_nguoi import _TEN, _T, _F, _top, _W
reset()
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
arg = lambda k, d=None: next((a.split("=", 1)[1] for a in AR if a.startswith(k + "=")), d)
if arg("thu"):          # ban thu: anh va vat luu sang thu muc khac, khong dung toi ban dang dung (van doc ket qua mo phong vai o tex/)
    import bo_dung as BD; TEX0 = TEX; TEX = BD.TEX = os.path.join(arg("thu"), "tex"); PARTS = BD.PARTS = os.path.join(arg("thu"), "parts"); [os.makedirs(x, exist_ok=True) for x in (TEX, PARTS)]
else: TEX0 = TEX
NHANH, CO, CHI, CHUP = "nhanh" in AR, int(arg("nuong", 2048)), arg("chi"), [c for c in arg("chup", "").split(",") if c]
lam = lambda k: not CHI or k in CHI.split(",")
bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)
gs = lambda x, w: np.exp(-(np.asarray(x, float) / w) ** 2)
S1 = np.array([-1., 1, 1]); nua = lambda a: np.abs((np.degrees(a) + 180) % 360 - 180)          # nua(a): goc lech khoi mat truoc 0..180


def cg(x, *p):
    """Noi suy cong don dieu tung doan qua cac diem (x, y), giu nguyen ngoai bien."""
    X, Y = np.array(sorted(p), float).T; m = np.gradient(Y, X); x = np.clip(x, X[0], X[-1]); i = np.clip(np.searchsorted(X, x) - 1, 0, len(X) - 2); h = X[i + 1] - X[i]; t = (x - X[i]) / h
    return (2 * t ** 3 - 3 * t * t + 1) * Y[i] + (t ** 3 - 2 * t * t + t) * h * m[i] + (3 * t * t - 2 * t ** 3) * Y[i + 1] + (t ** 3 - t * t) * h * m[i + 1]


def lap_lo(ten, vong=64):
    """Diem anh ma tia nuong khong trung (den tuyet doi trong BC, nam trong khe nep sau) duoc lay theo diem gan nhat co mau, cho ca BC, N, ORM."""
    A = {}
    for k in ("BC", "N", "ORM"): i = bpy.data.images.load(os.path.join(TEX, "%s_%s.png" % (ten, k))); w, h = i.size; x = np.empty(w * h * 4, np.float32); i.pixels.foreach_get(x); A[k] = x.reshape(h, w, 4)[..., :3]; bpy.data.images.remove(i)
    m = A["BC"].sum(2) < 1.5 / 255; lo0 = m.mean(); dich = lambda M, d, t: np.roll(M, d, t); n = m.copy()
    for d, t in ((1, 0), (-1, 0), (1, 1), (-1, 1)): n |= dich(m, d, t)
    m, src = n, np.arange(m.size).reshape(m.shape)
    for _ in range(vong):
        for d, t in ((1, 0), (1, 1), (-1, 0), (-1, 1)): lay = m & ~dich(m, d, t); src = np.where(lay, dich(src, d, t), src); m = m & ~lay
    for k, x in A.items(): array_png("%s_%s" % (ten, k), x.reshape(-1, 3)[src.ravel()].reshape(x.shape), k != "BC")
    for i in bpy.data.images:
        if i.filepath and os.path.basename(i.filepath).startswith(ten + "_"): i.reload()
    print("  lap lo: %.1f%% diem anh trong truoc, %.1f%% sau" % (100 * lo0, 100 * m.mean()), flush=True)


def mem_ao(ten, lo, r=.012, giu=.45):
    """Bong AO va phap tuyen trong hoc vai truoc goi ('hoc_' tren ban thap) nhoe r met va nhat con `giu`, soi vai nho giu nguyen: tu the goc hoc nay kin, khi ngoi no mo ra thanh vet toi mep cung nhin nhu lo thung."""
    me = lo.data; me.calc_loop_triangles(); n = len(me.loop_triangles) * 3; L, V = np.empty(n, np.int32), np.empty(n, np.int32); me.loop_triangles.foreach_get("loops", L); me.loop_triangles.foreach_get("vertices", V); h = np.empty(len(me.vertices), np.float32); me.attributes["hoc_"].data.foreach_get("value", h); ph = np.empty(len(me.vertices), np.int32); me.attributes["phan_"].data.foreach_get("value", ph); u = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u)
    i = bpy.data.images.load(os.path.join(TEX, ten + "_ORM.png"), check_existing=False); S = i.size[0]; x = np.empty(S * S * 4, np.float32); i.pixels.foreach_get(x); bpy.data.images.remove(i); A = x.reshape(S, S, 4)[..., :3].copy(); W, Q = np.zeros((S, S)), np.zeros((S, S)); H, U, X3 = h[V].reshape(-1, 3), u.reshape(-1, 2)[L].reshape(-1, 3, 2) * S - .5, verts(lo)[V].reshape(-1, 3, 3); q = ph[V[::3]] == TEN.index("quan")
    dt = lambda a, b: a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]; px = math.sqrt(np.abs(dt(U[q][:, 1] - U[q][:, 0], U[q][:, 2] - U[q][:, 0])).sum() / np.linalg.norm(np.cross(X3[q][:, 1] - X3[q][:, 0], X3[q][:, 2] - X3[q][:, 0]), axis=1).sum())          # diem anh moi met
    for (a, b, c), g in zip(U[q], H[q]):
        d = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]); l, r_ = np.floor(np.min((a, b, c), 0)).astype(int).clip(0, S - 1), np.ceil(np.max((a, b, c), 0)).astype(int).clip(0, S - 1)
        if abs(d) < 1e-9: continue
        X, Y = np.meshgrid(np.arange(l[0], r_[0] + 1), np.arange(l[1], r_[1] + 1)); s = ((b[1] - c[1]) * (X - c[0]) + (c[0] - b[0]) * (Y - c[1])) / d; t = ((c[1] - a[1]) * (X - c[0]) + (a[0] - c[0]) * (Y - c[1])) / d; k = (s > -.02) & (t > -.02) & (s + t < 1.02); W[Y[k], X[k]] = np.maximum(W[Y[k], X[k]], (s * g[0] + t * g[1] + (1 - s - t) * g[2])[k]); Q[Y[k], X[k]] = 1
    sg = r * px; f = np.exp(-2 * (math.pi * sg) ** 2 * (np.fft.fftfreq(S)[:, None] ** 2 + np.fft.rfftfreq(S)[None] ** 2)); nhoe = lambda Z: np.fft.irfft2(np.fft.rfft2(Z) * f, (S, S)); G = nhoe(A[..., 0] * Q) / np.maximum(nhoe(Q), 1e-3); W = W.clip(0, 1); v = A[..., 0]; cu = v.copy(); v = v + (np.minimum(G, 1) - v) * .85 * W; A[..., 0] = 1 - (1 - v) * (1 - (1 - giu) * W); array_png(ten + "_ORM", A, True)
    i = bpy.data.images.load(os.path.join(TEX, ten + "_N.png"), check_existing=False); i.colorspace_settings.name = "Non-Color"; i.pixels.foreach_get(x); bpy.data.images.remove(i); N = x.reshape(S, S, 4)[..., :3].astype(float) * 2 - 1; f1 = np.exp(-2 * (math.pi * .002 * px) ** 2 * (np.fft.fftfreq(S)[:, None] ** 2 + np.fft.rfftfreq(S)[None] ** 2)); n1 = lambda Z: np.fft.irfft2(np.fft.rfft2(Z) * f1, (S, S)); D1, D2 = np.maximum(n1(Q), 1e-3), np.maximum(nhoe(Q), 1e-3); T = []
    for j in (0, 1): b1 = n1(N[..., j] * Q) / D1; b2 = nhoe(N[..., j] * Q) / D2; T.append(N[..., j] - b1 + (b1 + (b2 - b1) * .9 * W) * (1 - .5 * W))          # soi vai (< 2 mm) giu, nep vua nhoe va thoai
    k = W > .002; N[k, 0], N[k, 1] = T[0][k], T[1][k]; N[k, 2] = np.sqrt(1 - (N[k, 0] ** 2 + N[k, 1] ** 2).clip(0, .98)); array_png(ten + "_N", N * .5 + .5, True)
    for i in bpy.data.images:
        if i.filepath and os.path.basename(i.filepath).startswith(ten + "_"): i.reload()
    print("  mem AO: %.0f diem anh / m, AO vung hoc %.2f -> %.2f" % (px, cu[W > .5].mean(), A[..., 0][W > .5].mean()), flush=True)


if "lap_lo" in AR: lap_lo("chan"); sys.exit(0)
if "xem" in AR:          # chi chup bo phan da luu (kem=vat,giap,...): anh/chan_bo_<goc>_<the>.png
    nguoi(); [load_part(b) for b in ["chan"] + [x for x in arg("kem", "").split(",") if x]]; print({o.name: tris(o) for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("SAM_")})
    for c in CHUP: g, the = (c.split("@") + ["goc"])[:2]; v = dict(front=(0, -1, .05), tq=(-.65, -1, .15), tq2=(.65, -1, .15), side=(-1, -.1, .1), rear=(.3, 1, .12), rear2=(-.3, 1, -.05), duoi=(.1, -1, -.25))[g]; shoot("chan_bo_%s_%s" % (g, the), "front", px=int(arg("px", 900)), the=the, compare=False, center=(0, -.02, float(arg("z", .60))), width=float(arg("rong", 1.3)), dir=v)
    sys.exit(0)


# ================================================================== 1. khuon chan that: tam va ban kinh tung lat cat ngang cua chan trai (goc a do tu mat truoc -Y, + ra ngoai +X)
_la = np.array([n.startswith(("thigh", "calf", "foot", "ball")) and n.endswith("_l") for n in _TEN])[_top]; _BL = BVHTree.FromPolygons(P_.tolist(), [t for t in _T.tolist() if sum(_la[v] for v in t) >= 2])
ZB, AB = np.linspace(.090, .800, 72), np.linspace(0, 2 * np.pi, 73)
def _bang():
    C = np.stack([cg(ZB, (.10, .1465), (.20, .1485), (.30, .144), (.40, .1415), (.45, .1345), (.50, .1215), (.55, .110), (.60, .103), (.65, .098), (.72, .095), (.80, .092)), cg(ZB, (.10, .010), (.20, .012), (.30, .013), (.40, .0125), (.45, .001), (.50, -.0185), (.55, -.033), (.60, -.0405), (.65, -.048), (.72, -.055), (.80, -.059))], 1); R = np.full((len(ZB), len(AB)), np.nan)
    for i, z in enumerate(ZB):
        for j, a in enumerate(AB[:-1]):
            d = np.array([math.sin(a), -math.cos(a), 0]); c = np.array([*C[i], z]); h = _BL.ray_cast(Vector(c + d * .2), Vector(-d), .2)
            if h[0] is not None: R[i, j] = .2 - h[3]
        ok = ~np.isnan(R[i, :-1]); R[i, :-1] = np.interp(np.arange(72), np.nonzero(ok)[0], R[i, :-1][ok], period=72)
    for _ in range(3): Q = R[:, :-1]; Q = .5 * Q + .25 * (np.roll(Q, 1, 1) + np.roll(Q, -1, 1)); Q[1:-1] = .5 * Q[1:-1] + .25 * (Q[2:] + Q[:-2]); R[:, :-1] = Q
    R[:, -1] = R[:, 0]; return C, R
CB, RB_ = _bang()
def rb(a, z):
    """Ban kinh da chan trai tai goc a, do cao z (noi suy)."""
    a, z = np.broadcast_arrays(np.asarray(a, float) % (2 * np.pi), np.asarray(z, float)); u, v = a / (2 * np.pi) * 72, (np.clip(z, ZB[0], ZB[-1]) - ZB[0]) / (ZB[1] - ZB[0]); i, j = np.minimum(v.astype(int), len(ZB) - 2), np.minimum(u.astype(int), 71); f, g = v - i, u - j
    return (RB_[i, j] * (1 - g) + RB_[i, j + 1] * g) * (1 - f) + (RB_[i + 1, j] * (1 - g) + RB_[i + 1, j + 1] * g) * f
cx, cy = (lambda z: np.interp(z, ZB, CB[:, 0])), (lambda z: np.interp(z, ZB, CB[:, 1]))
def quanh(a, z, d=0.):
    """Diem cach da chan trai `d` met (theo phuong ngang) o goc a, do cao z."""
    a, z, d = np.broadcast_arrays(np.asarray(a, float), np.asarray(z, float), np.asarray(d, float)); r = rb(a, z) + d; return np.stack([cx(z) + r * np.sin(a), cy(z) - r * np.cos(a), z], -1)


# ================================================================== 2. quan: may bang mo phong vai that (Blender cloth) tren nguoi, hai ong lien hong co day dung kin
NO, NI = 56, 16                                       # so o nua vong ngoai (giua truoc -> hong -> giua sau), so cot phu o day dung
ZT, ZD, ZG = 1.040, .792, .432                        # mep that lung, day dung, cho tum duoi goi
def nep_may(a, v, sd):
    """Nep doc ep san trong kho vai (met): 9 nep quanh ong quan, cao thap lech nhau, tat dan o mieng tum."""
    a = np.asarray(a, float); f = 9 * a + .9 * np.sin(2 * a + 1.3 + sd * 2) + .7 * np.sin(3 * a - 2.5 * v + sd) + 1.2 * sd; return (.0175 + .0065 * np.sin(5 * a + sd * 1.7 + 2 * v)) * VL._gon(f, .05) * ss(1.02, .80, v)


def khuon_quan(hong, chan, rong=1., tum=False):
    """Luoi quan: hong = cac do cao z vong hong (tren -> day dung), chan = tham so 0..1 doc ong quan. Tra ve V (n, 3), F, chi so cot, hang, ben. tum=False: kho vai rong luc chua tum; True: that lung bo vao nguoi, ong quan tum quanh goi."""
    s = np.linspace(0, 1, NO + 1); q = np.linspace(0, 1, NI + 2)[1:-1]; n = NO + 1 + NI; VV, FF, CC, HH, BB = [], [], [], [], []; k = 0; m0 = len(hong) - 1
    H = []
    for z in hong:          # nua vong hong trai theo do dai cung
        R = vong_than(z, 0, 96)[:, :2]; R = np.roll(R, -48, 0); R = np.vstack([R, R[:1]])[48:][::-1]; R = R if R[0, 1] < 0 else R[::-1]          # giua truoc -> +X -> giua sau
        R[:, 0] = np.maximum(R[:, 0], 0)
        if z < .925: sau = ss(.0, .05, R[:, 1] + .045)[:, None]; R = R * (1 - sau) + H0 * sau          # vai thong thang xuong tu cho mong nho nhat, khong om vao nep duoi mong
        else: H0 = R.copy()
        c = np.array([0, R[:, 1].mean()]); w = ss(ZT, ZD, z); d = (.012 + .016 * w) if tum else .022 + .018 * w; Q = R - c; L = np.linalg.norm(Q, axis=1, keepdims=True); R = c + Q * (L + d) / L; R[0, 0] = R[-1, 0] = 0
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))]; l /= l[-1]; H.append(np.stack([np.interp(s, l, R[:, 0]), np.interp(s, l, R[:, 1]), 0 * s + z], 1))
    r0 = H[-1]; yt, ys = r0[0, 1], r0[-1, 1]; day_ = np.stack([0 * q, ys + (yt - ys) * (.5 - .5 * np.cos(np.pi * q)), ZD - .012 * np.sin(np.pi * q)], 1); C = np.vstack([r0, day_]); a = np.r_[np.radians(-46 + 272 * s), np.radians(226 + 88 * q)]
    for t, sd in ((1, 0), (-1, 1)):
        L = []; rng = np.random.default_rng(5 + sd); ph = rng.uniform(0, 6.28, 9)
        for v in chan:
            z = ZD + ((ZG - .040) - ZD) * v if tum else ZD + ((ZG - .040 - float(arg('thua', .050))) - ZD) * v; zz = max(z, ZG - .035); tr = np.cos(a + np.pi / 2)          # tr = -sin(a): 1 o phia trong dui
            if tum: d = .0045 + .03 * ss(.62, .2, v) + 0 * a; gon = .0030 * np.sin(23 * a + 1.5 * np.sin(3 * a + ph[0]))
            else: d = .024 + .038 * ss(0, .5, v) - .026 * ss(.72, 1, v) - .026 * np.maximum(tr, 0) * ss(.9, .45, v); gon = nep_may(a, v, sd) * (.35 + .65 * (1 - np.maximum(tr, 0)))
            R = quanh(a, 0 * a + zz, d * rong + gon); R[:, 2] = z; R[:, 0] = np.maximum(R[:, 0], .0035 + .004 * ss(0, .3, v)); m = ss(.34, .0, v); X = C * m + R * (1 - m); X[:, 2] = z + (C[:, 2] - ZD) * m; L.append(X)
        V = np.vstack([np.vstack(H[:-1]), C, np.vstack(L[1:])]); F = []; o0 = m0 * (NO + 1); cot = np.r_[np.tile(np.arange(NO + 1), m0), np.tile(np.arange(n), len(chan))]; hg = np.r_[np.repeat(np.arange(m0), NO + 1), m0 + np.repeat(np.arange(len(chan)), n)]
        for i in range(m0): j = np.arange(NO); A = i * (NO + 1) + j; B = (i + 1) * (NO + 1) + j; F.append(np.stack([A, A + 1, B + 1, B], 1))
        for i in range(len(chan) - 1): j = np.arange(n); jj = (j + 1) % n; F.append(np.stack([o0 + i * n + j, o0 + i * n + jj, o0 + (i + 1) * n + jj, o0 + (i + 1) * n + j], 1))
        F = np.vstack(F); F = F if t < 0 else F[:, ::-1]; VV.append(V * (t, 1, 1)); FF.append(F + k); CC.append(cot); HH.append(hg); BB.append(0 * cot + sd); k += len(V)
    return np.vstack(VV), np.vstack(FF), np.concatenate(CC), np.concatenate(HH), np.concatenate(BB)


def han(V, F):
    """Gop cac dinh trung nhau tren duong giua than (x = 0). Tra ve V, F moi va chi so cu -> moi."""
    K = np.round(V, 6); g = np.abs(V[:, 0]) < 1e-5; m = np.arange(len(V)); D = {}
    for i in np.nonzero(g)[0]: m[i] = D.setdefault(tuple(K[i, 1:]), i)
    u, r = np.unique(m, return_inverse=True); return V[u], r[F], r


HONG, CHAN = np.linspace(ZT, ZD, 24), np.linspace(0, 1, 47); TEP_MP = os.path.join(TEX0, "chan_mophong.npz")
def mo_phong():
    """Cho vai roi tren nguoi: khung hinh 1 la kho vai rong, 35 khung dau tum that lung va ong quan, con lai de vai nam yen."""
    A, F, cot, hg, ben = khuon_quan(HONG, CHAN); B = khuon_quan(HONG, CHAN, tum=True)[0]; B[np.abs(A[:, 0]) < 1e-5, 0] = 0; V, F2, r = han(A, F); u = np.unique(r, return_index=True)[1]; B = B[u]; hg2 = hg[u]
    s = bpy.context.scene; co = mesh("_nguoi_va", P_, _F.tolist()); K = [v.index for v in co.data.vertices if v.co.z > 1.16 or v.co.z < .2 or (abs(v.co.x) > .25)]; bm = bmesh.new(); bm.from_mesh(co.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[i] for i in K], context="VERTS"); bm.to_mesh(co.data); bm.free()
    co.modifiers.new("va", "COLLISION"); co.collision.thickness_outer = .004; co.collision.thickness_inner = .03; co.collision.cloth_friction = 12.; co.collision.damping = .6
    o = mesh("_vai", V + .0012 * np.stack([fbm(V, 14, 2, seed=i) for i in (1, 2, 3)], 1) * (np.abs(V[:, :1]) > 1e-5), F2.tolist()); o.shape_key_add(name="goc"); k = o.shape_key_add(name="tum"); k.data.foreach_set("co", B.astype(np.float32).ravel()); k.value = 0; k.keyframe_insert("value", frame=1); k.value = 1; k.keyframe_insert("value", frame=45)
    tren, duoi = hg2 <= 1, hg2 >= len(HONG) - 1 + len(CHAN) - 5; g = o.vertex_groups.new(name="ghim"); g.add(np.nonzero(tren | duoi)[0].tolist(), 1., "REPLACE")
    m = o.modifiers.new("vai", "CLOTH"); c = m.settings; c.quality = int(arg('cl', 9)); c.mass = .28; c.air_damping = 1.; c.tension_stiffness = 28; c.compression_stiffness = float(arg('nen', 14)); c.shear_stiffness = float(arg('cat', 5)); c.bending_stiffness = float(arg("uon", 24.)); c.tension_damping = c.compression_damping = 12; c.shear_damping = 8; c.bending_damping = 1.5; c.vertex_group_mass = "ghim"; c.use_pressure = True; c.uniform_pressure_force = float(arg("apsuat", .12)); m.collision_settings.collision_quality = 3; m.collision_settings.distance_min = .004; m.collision_settings.use_self_collision = True; m.collision_settings.self_distance_min = .0045; m.collision_settings.self_friction = 6; m.point_cache.frame_start, m.point_cache.frame_end = 1, 110
    for f in range(1, 111):
        s.frame_set(f)
        if f % 22 == 0: bao("mo phong", f)
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); X = np.empty(len(V) * 3, np.float32); e.data.vertices.foreach_get("co", X); X = X.reshape(-1, 3).astype(float); s.frame_set(1); bpy.data.objects.remove(o); bpy.data.objects.remove(co); bpy.context.view_layer.update(); print("  vai sau mo phong", X.min(0).round(3), X.max(0).round(3)); np.savez_compressed(TEP_MP, X=X[r].astype(np.float32)); return X[r]


if "mophong" in AR or not os.path.exists(TEP_MP): XM = mo_phong()
else: XM = np.load(TEP_MP)["X"].astype(float)
A0, FM, COT, HG, BEN = khuon_quan(HONG, CHAN); _, FQ, RQ = han(A0, FM); VQ = XM[np.unique(RQ, return_index=True)[1]]
if "thu_vai" in AR:
    subdiv(mesh("thu", VQ, FQ.tolist(), Nut("v").xong(srgb("quan"), .8)), 2); nguoi() if "nguoi" in AR else None
    for c in CHUP or ["front", "side", "rear"]: shoot("chan_thu_" + c, c, compare=False, center=(0, 0, .72), width=.85, the="goc", px=800)
    sys.exit(0)


# ================================================================== 3. vat lieu
_g, _nh, _cg = VL._gx, VL._nh, VL._cg
def vai_quan(ten="VaiQuan", bang=None, soi=.0021, gau=(.405, .700, "#443B30"), nhat=.50, xo=.55, sang=1., k=.5):
    """Vai bong day xanh re det cheo, bac mau o song nep, ngam bun dat tu duoi len. 'truoc_' (mat truoc dui, goi): vet ngam nhat mot nua, mep nhoe 4-5 cm; 'mep_': vai cm cuoi sat day buoc van ngam dam."""
    a, b, e = bang or ("#131B1B", "#2F423F", "#566966"); m = VL._vai(ten, a, b, e, 1, soi, xo, .22, 0., None, k, gau=None, sang=sang, nhat=nhat, chi=("#182020", "#57645C"))
    n = Nut.__new__(Nut); n.m, n.t = m, m.node_tree; n.co = n.add("ShaderNodeTexCoord").outputs["Object"]; c = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED").inputs["Base Color"]; cu = c.links[0].from_socket          # cho co xat ('co_': goi, mong) bac xam, so soi; lang dang vet bui
    s = n.add("ShaderNodeSeparateXYZ"); n.t.links.new(n.co, s.inputs[0]); nho = n.noise(130, 5, .72); tru = lambda a, b: n.math("SUBTRACT", a, b); tr, me = n.attr("truoc_"), n.attr("mep_"); fz = n.math("DIVIDE", tru(s.outputs[2], gau[0]), gau[1] - gau[0]); n1 = n.noise(120, 5, .7)
    f = _cg(n, fz, _nh(n, tru(n.mix(n.noise(6, 6, .7, .4, (1, 1, .25)), n.noise(22, 6, .66, .4), .35), .5), 1.1)); f2 = _cg(n, fz, _nh(n, tru(n.noise(6, 2, .45, .3, (1, 1, .45)), .5), .60)); dai_ = lambda f: n.ramp(f, (.0, .78), (.55, .42), (1., 0))          # f: vet ngam loang lo (sau chan), f2: loang em (truoc)
    nau = n.mix(dai_(f), n.math("MAXIMUM", _nh(n, dai_(f2), .5), _nh(n, me, .72)), tr); toi = _nh(n, n.mix(n.ramp(f, (-.0, .70), (.28, 0)), _nh(n, me, .62), tr), n.ramp(n1, (.35, .5), (.6, 1))); cu = n.mix(n.mix(cu, srgb(gau[2]), nau), _g(.40)(gau[2]), toi)
    w = _nh(n, n.attr("co_"), n.ramp(n.mix(n.noise(26, 7, .70, .4), n.noise(150, 4, .7), .35), (.40, .10), (.62, 1.))); m1 = n.mix(cu, n.mix(srgb("#525E5B"), srgb("#747B73"), n.noise(120, 4, .7)), _nh(n, w, .46))
    ho_ = tru(1., n.attr("khe_")); d = _cg(n, n.math("DIVIDE", tru(.550, s.outputs[2]), .155), _nh(n, tru(n.mix(n.noise(9, 6, .68, .6, (1, 1, .45)), n.noise(34, 6, .7), .35), .5), 2.4))          # bui kho trang bac tu mep tum len toi .55, dam bun toe o sat mep; lop vai tum giau trong ong giap ('khe_') thi toi, khong bui
    m1 = n.mix(m1, n.mix(srgb("#4C4437"), srgb("#736A55"), nho), _nh(n, _nh(n, n.ramp(d, (.05, 0), (1.10, 1)), n.ramp(n.mix(VL._nepv(n), nho, .5), (.34, .20), (.62, .62))), ho_)); dom = n.noise(48, 5, .66, .5); b = _nh(n, n.mix(n.ramp(dom, (.555, 0), (.63, 1)), n.ramp(dom, (.50, 0), (.72, .45)), tr), _nh(n, n.ramp(d, (.45, 0), (1.15, .85)), ho_)); n.put(c, n.mix(m1, n.mix(srgb("#241D15"), srgb("#3B3124"), nho), b)); return m


def son_den(ten="SonDen", sang=1., bun=None):
    """Son mai den anh xanh tren nan sat: bong vua, canh mon tung mang lo son lot nau do roi toi sat sam, xuoc nho, chan bam bui."""
    n = Nut(ten); c, q = VL._ct(n); c = _nh(n, c, n.ramp(n.noise(10, 4, .62, .8), (.44, .10), (.60, 1.))); g = _g(sang); lon, vua, nho, min_ = n.noise(7, 4, .55, .5), n.noise(34, 6, .64, .5), n.noise(140, 5, .68), n.noise(420, 3, .6); x = VL._xuoc(n, 1.6)
    m = n.mix(g("#101015"), g("#1C1D24"), n.ramp(n.mix(n.mix(lon, vua, .45), nho, .15), (.34, 0), (.68, 1))); m = n.mix(m, g("#3A3C42"), _nh(n, n.ramp(n.mix(vua, nho, .4), (.52, 0), (.72, 1)), .26)); m = n.mix(m, g("#6A7078"), _nh(n, x, .40))
    t = _nh(n, c, n.ramp(n.mix(vua, nho, .45), (.47, 0), (.61, 1))); t = n.math("MAXIMUM", t, _nh(n, n.ramp(_cg(n, n.noise(23, 7, .72, .7), _nh(n, c, .16)), (.655, 0), (.70, 1)), .85)); s = _nh(n, n.ramp(t, (.45, 0), (.85, 1)), n.ramp(nho, (.35, .3), (.6, 1.)))          # t: troc son, s: lo sat
    m = n.mix(m, n.mix(srgb("#3A2620"), srgb("#57443A"), nho), _nh(n, n.ramp(t, (.15, 0), (.5, 1)), .80)); m = n.mix(m, g("#77777A"), _nh(n, s, .75)); kk = _nh(n, q, .85); m = n.mix(m, srgb("#08090C"), kk)
    r = n.mix(n.ramp(n.mix(vua, nho, .35), (.34, .30), (.66, .47)), .62, t); r = n.mix(r, .42, s); r = n.mix(r, .85, kk); mt = _nh(n, s, .9); m, r, mt = VL._phu(n, m, r, mt, q, 0., .34, bun)
    return n.xong(m, r, mt, _cg(n, _cg(n, _nh(n, vua, .25), _nh(n, nho, .12)), n.math("SUBTRACT", 0., _cg(n, _nh(n, t, .45), _nh(n, x, .25)))), .30, .0010)


def thep_nhat(ten="ThepNhat", sang=1., gi=.75, xin=0.):
    """Thep xam cu, mon xin: nen xam toi loang, mang dau bui nau den dong trong khe, gi loang tu mep ('gi_'), canh mon sang dut quang, vet chem bac ('lo_', 'sang_'). xin 0..1: bui phu mong loang lo, canh va xuoc bot sang, mat nham hon."""
    n = Nut(ten); c, q = VL._ct(n); g = _g(sang); x, x2 = VL._xuoc(n), VL._xuoc(n, 2.3); lon, vua, nho, min_ = n.noise(6, 4, .5, .4), n.noise(26, 6, .64, .5), n.noise(120, 5, .68), n.noise(420, 3, .6); soc = n.noise(44, 5, .6, .25, (1, 1, .22))
    m = n.mix(g("#55565A"), g("#7F8081"), n.ramp(n.mix(n.mix(lon, vua, .5), nho, .2), (.33, 0), (.66, 1))); m = n.mix(m, g("#3B3833"), _nh(n, n.ramp(n.mix(n.noise(12, 6, .66, .8), nho, .22), (.46, 0), (.68, 1)), .62)); m = n.mix(m, g("#96968F"), _nh(n, n.ramp(n.mix(n.mix(vua, soc, .35), nho, .25), (.52, 0), (.68, 1)), .42)); m = n.mix(m, g("#9C9B95"), _nh(n, _nh(n, n.attr("lo_"), n.ramp(vua, (.3, .25), (.62, 1.))), .75))
    a = n.attr("gi_"); f = _nh(n, a, n.ramp(n.mix(soc, vua, .5), (.30, .35), (.68, 1.))); f = _cg(n, f, _nh(n, _nh(n, n.math("SUBTRACT", nho, .5), .5), n.ramp(a, (.05, 0), (.4, 1)))); loang, dam = _nh(n, n.ramp(f, (.05, 0), (.75, 1)), gi), _nh(n, n.ramp(f, (.52, 0), (.95, 1)), gi)
    m = n.mix(m, g("#654C3C"), _nh(n, loang, .75)); m = n.mix(m, n.mix(srgb("#4C3326"), srgb("#2C1F18"), nho), _nh(n, dam, .74)); ro = _nh(n, n.ramp(n.noise(190, 3, .5), (.27, 1), (.36, 0)), n.ramp(n.noise(15, 4, .6), (.46, 0), (.62, 1))); m = n.mix(m, srgb("#1F1A16"), _nh(n, ro, .60))
    e = _nh(n, c, n.ramp(n.mix(vua, nho, .3), (.38, .18), (.60, 1.))); m = n.mix(m, g("#AAA9A2"), _nh(n, e, .60 - .15 * xin)); xx = _nh(n, n.math("MAXIMUM", x, _nh(n, x2, .6)), .45); m = n.mix(m, g("#ADABA4"), _nh(n, xx, .55)); m = n.mix(m, g("#BFBDB5"), _nh(n, n.attr("sang_"), .80)); kk = _nh(n, n.ramp(q, (.03, 0), (.48, 1)), .92); m = n.mix(m, srgb("#15120F"), kk)
    r = n.ramp(n.mix(vua, nho, .4), (.34, .46 + .08 * xin), (.66, .68 + .06 * xin)); r = n.mix(r, .86, n.math("MAXIMUM", kk, loang)); r = n.mix(r, .38, _nh(n, n.math("MAXIMUM", e, n.attr("sang_")), .6)); r = _cg(n, r, _nh(n, n.math("SUBTRACT", min_, .5), .12)); mt = n.mix(n.mix(1., .35, _nh(n, kk, .8)), .2, n.math("MAXIMUM", dam, _nh(n, loang, .5)))
    if xin: bu = _nh(n, _cg(n, n.ramp(n.mix(n.noise(9, 6, .68, .6), nho, .30), (.42, .10), (.66, .46)), _nh(n, n.noise(60, 5, .7), .12)), xin); m = n.mix(m, n.mix(srgb("#453D32"), srgb("#5E5444"), nho), bu); r = n.mix(r, .90, _nh(n, bu, 1.1)); mt = _nh(n, mt, n.math("SUBTRACT", 1., _nh(n, bu, .9)))
    h = n.math("SUBTRACT", _cg(n, _nh(n, vua, .35), _cg(n, _nh(n, nho, .2), _nh(n, dam, .15))), _cg(n, _nh(n, xx, .35), _nh(n, ro, .25))); m, r, mt = VL._phu(n, m, r, mt, q, 0., .58, None); return n.xong(m, r, mt, h, .32, .0014)


def _ve_hoa():
    """Hoa van det nho cua tat: 4 x 4 o qua tram long nhau, tam co cham, soi nhoe nhu vai nhuom soi truoc khi det. R = mat hoa."""
    S = 256; y, x = (np.mgrid[0:S, 0:S] + .5) / 64; x, y = x + .035 * VL.nhieu2(S, S, 5, 26, 21), y + .035 * VL.nhieu2(S, S, 26, 5, 22); r = np.random.default_rng(8).uniform(.45, 1, (2, 4, 4)); h = np.zeros((S, S))
    for k in (0, 1): u, v = x + .5 * k, y + .5 * k; i, j = np.floor(u).astype(int) % 4, np.floor(v).astype(int) % 4; d = np.abs(u % 1 - .5) + np.abs(v % 1 - .5); h = np.maximum(h, r[k][j, i] * np.maximum(ss(.065, .025, np.abs(d - .30)), ss(.13, .07, d)))
    return np.stack([h * (.78 + .22 * VL.nhieu2(S, S, 4, 4, 23)).clip(0, 1.2), h, h], -1).clip(0, 1)


def vai_tabi(ten="VaiTabi"):
    """Vai tat cham cu: xanh xam bac thanh mang, hoa van det nho mo dan cho mon, ranh va duoi day dep toi ('toi_'), bun kho leo tu de va mui ngon len, bui phu song vai."""
    n = Nut(ten); c, q = VL._ct(n); g = _g(1.); det = VL._o_anh("_det0", lambda: VL._ve_det(0)); T, G, O = VL._anh(n, det, 1 / .0384, 1 / .0384, (0, 1, 2)); hoa, = VL._anh(n, VL._o_anh("_hoa_tabi", _ve_hoa), 1 / .046, 1 / .046, (0,)); z = VL._nepv(n); lon, vua, nho = n.noise(11, 5, .6, .5), n.noise(30, 6, .66, .4), n.noise(130, 5, .7); tru = lambda a, b: n.math("SUBTRACT", a, b); lon_ = lambda a, b: n.math("MAXIMUM", a, b)
    m = n.mix(g("#1F2835"), g("#3A485A"), n.ramp(_cg(n, _nh(n, z, .75), _nh(n, n.mix(lon, vua, .5), .55)), (.36, 0), (.68, 1))); bac = n.ramp(n.mix(n.noise(15, 6, .62, .7), vua, .30), (.47, 0), (.62, 1)); m = n.mix(m, g("#5A6879"), _nh(n, bac, .66)); m = n.mix(m, g("#73808D"), _nh(n, n.ramp(_cg(n, _nh(n, z, .55), _nh(n, n.mix(vua, nho, .4), .75)), (.62, 0), (.88, 1)), .42))
    m = n.mix(m, n.mix(g("#8999A8"), g("#A0A8AD"), bac), _nh(n, _nh(n, hoa, n.ramp(n.mix(lon, vua, .5), (.38, .20), (.60, 1.))), .62)); m = n.mix(m, g("#8E979F"), _nh(n, c, n.ramp(nho, (.35, .2), (.60, .65))))          # hoa van mo o cho mon, song vai so bac
    m = n.mix(VL._mul(n, m, .80), VL._mul(n, m, 1.10), n.ramp(n.mix(G, nho, .35), (.24, 0), (.76, 1))); m = n.mix(VL._mul(n, m, .55), m, n.ramp(O, (0, 0), (1, 1))); d = n.attr("chi_"); m = n.mix(m, n.mix(g("#3A4048"), g("#7E8282"), nho), _nh(n, d, .80))
    m = n.mix(m, g("#756C5D"), _nh(n, n.ramp(n.mix(n.noise(19, 6, .68, .5), nho, .3), (.36, .05), (.64, .36)), .80)); to = lon_(_nh(n, q, .90), _nh(n, n.attr("toi_"), .84)); m = n.mix(m, srgb("#17171A"), to)          # bui kho, roi ranh may va duoi day dep
    s = n.add("ShaderNodeSeparateXYZ"); n.t.links.new(n.co, s.inputs[0]); y, h = s.outputs[1], s.outputs[2]; len_ = lon_(tru(1.04, n.math("DIVIDE", h, .064)), _nh(n, tru(1., n.math("DIVIDE", _cg(n, y, .224), .078)), .97)); b = _cg(n, len_, _nh(n, tru(n.mix(n.noise(20, 7, .70, .5), nho, .25), .5), 1.5)); ban = lon_(b, _cg(n, _nh(n, n.attr("ban_"), .55), tru(b, .25)))
    kho, uot = n.ramp(ban, (.12, 0), (.72, 1)), n.ramp(_cg(n, ban, _nh(n, tru(nho, .5), .5)), (.52, 0), (.90, 1)); vay = _nh(n, n.ramp(n.noise(75, 3, .6), (.60, 0), (.68, 1)), n.ramp(n.math("DIVIDE", h, .125), (.25, 1), (1., 0))); m = n.mix(m, n.mix(srgb("#5C503F"), srgb("#7B6E5A"), n.ramp(nho, (.35, 0), (.65, 1))), _nh(n, kho, .78)); m = n.mix(m, n.mix(srgb("#2E261D"), srgb("#463B2D"), n.noise(70, 4)), lon_(_nh(n, uot, .84), _nh(n, vay, .62)))
    return n.xong(m, n.ramp(nho, (.3, .88), (.7, .97)), 0., _cg(n, _cg(n, _nh(n, T, _nh(n, tru(1., _nh(n, uot, .7)), .8)), _nh(n, hoa, .12)), _nh(n, n.mix(nho, vua, .5), _cg(n, .85, _nh(n, uot, .5)))), .5, .0009)


def rom(ten="Rom", sang=1., bun=.006, bang=("#5E4E33", "rom", "#CBBB92", "#D8CBA6"), loang=0.):
    """Rom ben: soi doc theo 'uv_m' (v = theo soi), vang xam, khe nau toi, bun o duoi. bang: toi, nen, sang, canh mon; loang 0..1: do sang dut quang (mang uot toi, dam bun khong deu)."""
    n = Nut(ten); c, q = VL._ct(n); g = _g(sang); T, G = VL._anh(n, VL._o_anh("_soi", VL._ve_soi), 11., 34.); lon, nho = n.noise(20, 5, .62, .4), n.noise(210, 4, .7); m = n.mix(g(bang[0]), g(bang[1]), n.ramp(n.mix(n.mix(lon, G, .55), nho, .2), (.30, 0), (.58, 1))); m = n.mix(m, g(bang[2]), _nh(n, n.ramp(n.mix(G, nho, .35), (.47, 0), (.68, 1)), .55)); m = n.mix(m, g(bang[3]), _nh(n, c, .45)); m = n.mix(m, srgb("#1C150C"), _nh(n, q, .92))
    m, r, mt = VL._phu(n, m, n.mix(.78, .94, nho), 0., q, 0., .35, bun)
    if loang: w = n.mix(n.noise(15, 5, .66, .6), n.noise(50, 5, .7, .4), .40); m = n.mix(m, n.mix(VL._mul(n, m, .36), VL._mul(n, m, 1.32), n.ramp(w, (.41, 0), (.58, 1))), loang); m = n.mix(m, n.mix(srgb("#1D1710"), srgb("#352C20"), nho), _nh(n, n.ramp(n.noise(24, 6, .7, .8), (.52, 0), (.61, 1)), .85 * loang))          # uot toi tung quang, bun bam khong deu
    return n.xong(m, r, mt, _cg(n, T, _nh(n, nho, .4)), .6, .0010)


M = {}
def vl(k):
    if k not in M: M[k] = dict(quan=vai_quan, son=lambda: son_den(bun=.25), cham=lambda: VL._vai("VaiCham", "#08090D", "#131722", "#272D39", 0, .0013, .6, .34, 0., .25, .5, nhat=.28, chi=("#3C4148", "#585E66")), tabi=vai_tabi,
        do=lambda: VL._vai("VaiDo", "#2C0E0D", "#5D1E1C", "#7E453C", 1, .0011, .8, .58, 0., .24, .5, nhat=.30), den=lambda: VL._vai("VaiDen", "#08080A", "#17181C", "#303137", 1, .0011, .7, .34, 0., .10, .5, nhat=.30), thep=lambda: thep_nhat(sang=.27, gi=.6, xin=.45), dinh=lambda: thep("ThepDinhS", cu=.8, gi=.5, sang=.58), da=lambda: da("DaDaiS", "do", mon_=.6, ban=.3), khoa=lambda: thep("ThepKhoaS", cu=.9, gi=.5, sang=.6), rom=lambda: rom(bun=None, bang=("#2E271B", "#544932", "#6A5E45", "#75694E"), loang=1.), soi=lambda: rom("RomSoi", .54, .045, loang=.50))[k]()
    return M[k]


# ================================================================== 4. trong so, gom ban cao / ban thap
CAO, THAP = {}, {}
def mat_do(o, kd):
    u = np.empty(len(o.data.loops) * 2, np.float32); d = o.data.uv_layers.active.data; d.foreach_get("uv", u); d.foreach_set("uv", u * kd); return o


def them(k, hi=None, lo=None, can=None, kd=1.):
    """can: ten xuong, hoac ham(o) ghi trong so, hoac cap (cho ban cao, cho ban thap). kd: mat do anh so voi chuan."""
    for o, D in ((hi, CAO), (lo, THAP)):
        if o is None: continue
        if D is THAP or NHANH: c = can[D is THAP] if isinstance(can, tuple) else can; rigid(o, c) if isinstance(c, str) else c(o)
        if D is THAP: mat_do(o, kd); o["phan"] = k
        D.setdefault(k, []).append(o)


def lat(o, ten):
    """Soi guong vat (da co trong so chan trai) sang chan phai."""
    q = mirror_x(o, ten); doi = {g.index: g.name[:-1] + {"l": "r", "r": "l"}[g.name[-1]] for g in q.vertex_groups if g.name[-2:] in ("_l", "_r")}
    for i in doi: q.vertex_groups[i].name = "#%d" % i
    for i, t in doi.items(): q.vertex_groups[i].name = t
    return q


def theo_mat(goc):
    """Ham ghi trong so chep tu diem gan nhat (noi suy) tren vat `goc` (dai buoc, moc treo an theo mat quan)."""
    V0 = verts(goc); F0 = [t for p in goc.data.polygons for t in ([p.vertices[0], p.vertices[1], p.vertices[2]], [p.vertices[0], p.vertices[2], p.vertices[-1]])[:len(p.vertices) - 2]]; ten = [g.name for g in goc.vertex_groups]; W0 = doc_trong_so(goc, ten); B = BVHTree.FromPolygons(V0.tolist(), F0)
    def f(o):
        X = verts(o); W = np.empty((len(X), len(ten)))
        for i, p in enumerate(X): q, _, t, _ = B.find_nearest(Vector(p)); a, b, c = V0[F0[t]]; s = np.linalg.lstsq(np.stack([a - c, b - c], 1), np.array(q) - c, rcond=None)[0]; W[i] = np.clip([s[0], s[1], 1 - s[0] - s[1]], 0, 1) @ W0[F0[t]]
        ghi_trong_so(o, ten, W / W.sum(1, keepdims=True)); return o
    return f


_BN = BVHTree.FromPolygons(P_.tolist(), [t for t in _T.tolist() if P_[t, 0].min() > -.002 and P_[t, 2].max() < 1.15]); _tn = [t for t in _T.tolist() if P_[t, 0].min() > -.002 and P_[t, 2].max() < 1.15]
def khoeo(P):
    """0..1: do nam o phia sau goi (mat truoc 0, sau 1)."""
    x = np.abs(P[:, 0]); z = P[:, 2]; u, v = x - cx(z), P[:, 1] - cy(z); return ss(-.15, .55, v / np.maximum(np.hypot(u, v), 1e-4))


def mieng_ong(P):
    """0..1: lop vai tum sat ong chan, nam trong ong giap (phai cung voi ong chan). Lop vai phong ben ngoai cung cao do thi khong, neu khong no bi hat len xuyen tam che khi gap goi."""
    d = np.array([_BN.find_nearest(Vector(p))[3] if p[2] < .49 else 1. for p in P.tolist()]); return (1 - ss(.436, .472, P[:, 2])) * ss(.026, .014, d)


def so_quan(o, ben_, mem=3):
    """Trong so quan: diem ben nao chi lay theo nua than ben do (ong quan phong qua giua khong bi keo theo chan kia); diem tren duong giua lay trung binh hai ben, roi lam mem doc theo luoi."""
    V0 = verts(o); T = np.array(_tn); ok = np.array([n.startswith(("pelvis", "spine_01", "thigh", "calf")) for n in _TEN]); doi = np.array([_TEN.index(n[:-1] + {"l": "r", "r": "l"}[n[-1]]) if n[-2:] in ("_l", "_r") else i for i, n in enumerate(_TEN)]); W = np.empty((len(V0), len(_TEN)))
    for i, p in enumerate(V0):
        t = -1. if ben_[i] > .5 else 1.; q, _, f, _ = _BN.find_nearest(Vector(p * (t, 1, 1))); a, b, c = P_[T[f]]; k = np.linalg.lstsq(np.stack([a - c, b - c], 1), np.array(q) - c, rcond=None)[0]; w = (np.clip([k[0], k[1], 1 - k[0] - k[1]], 0, 1) @ _W[T[f]]) * ok; w = w[doi] if t < 0 else w; W[i] = .5 * (w + w[doi]) if abs(p[0]) < 2e-3 and p[2] > .785 else w
    W /= W.sum(1, keepdims=True); k, z = khoeo(V0), V0[:, 2]; c = np.where(ben_ > .5, ss(.560, .426, z), ss(.605, .428, z)); k = k * ss(.66, .60, z)          # vung khoeo: chuyen dui -> ong chan that thoai de vai gap em, khong nhon
    for t in "lr": a, b = _TEN.index("thigh_" + t), _TEN.index("calf_" + t); m = (ben_ < .5) == (t == "l"); W[m] *= (1 - k[m])[:, None]; W[m, a] += (k * (1 - c))[m]; W[m, b] += (k * c)[m]
    E = np.array([e.vertices[:] for e in o.data.edges]); n = np.bincount(E.ravel(), minlength=len(W)).astype(float)
    for _ in range(mem): A = np.zeros_like(W); np.add.at(A, E[:, 0], W[E[:, 1]]); np.add.at(A, E[:, 1], W[E[:, 0]]); W = .5 * W + .5 * A / n[:, None]
    z = V0[:, 2]; k = ss(.790, .768, z) * ss(.055, .030, np.abs(V0[:, 0])) * (z > .62)          # be trong dui sat hang: theo han dui nhu da that
    for t in "lr": m = (ben_ < .5) == (t == "l"); a = _TEN.index("thigh_" + t); h = np.maximum(W[:, a], k); du = np.maximum(1 - W[:, a], 1e-9); W[m] *= ((1 - h) / du)[m, None]; W[m, a] = h[m]
    k = mieng_ong(V0)          # mieng ong tum nam trong ong giap: cung voi ong chan
    for t in "lr": m = (ben_ < .5) == (t == "l"); W[m] *= (1 - k[m])[:, None]; W[m, _TEN.index("calf_" + t)] += k[m]
    ghi_trong_so(o, list(_TEN), W); return o


def hep_quan(P, tn, ben_):
    """Ong quan ben nao chi duoc theo dui, ong chan ben do; gan day dung thi duoc ca hai."""
    t = np.array([0 if n[-2:] not in ("_l", "_r") else (1 if n[-1] == "l" else -1) for n in tn]); c = np.array([n.startswith("calf") for n in tn]); g = (np.abs(P[:, 0]) < .03) & (P[:, 2] > .764); x = np.where(ben_ < .5, 1, -1); hg_ = np.where(np.array([n == "pelvis" for n in tn])[None], (1 - ss(.786, .738, P[:, 2]) * ss(.060, .040, np.abs(P[:, 0])))[:, None], 1.); hg_ = np.where(c[None], hg_, hg_ * (1 - mieng_ong(P))[:, None]); return hg_ * (((t[None] * x[:, None] >= 0) | g[:, None]) & ~(c[None] & (P[:, 2] > .72)[:, None]) & ~(np.array([n.startswith("spine") for n in tn])[None] & (P[:, 2] < .93)[:, None]))


TU_THE = ("goc", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay")
def dat_the(P, W, tn, G):
    """Dat diem P (trong so W theo cac xuong tn) vao tu the G = giai(THE[..])."""
    X = np.zeros_like(P); [np.add(X, W[:, j:j + 1] * ((P - GOC[n]) @ G[n][0].T + G[n][1]), out=X) for j, n in enumerate(tn) if W[:, j].max() > 0]; return X


def xuyen_che(o, che, the="sam_ngoi"):
    """Do vai quan chui qua tam che: so dinh quan nam ngoai mat tam, trong khoang 3 cm."""
    G = giai(THE[the]); f = lambda x: dat_the(verts(x), doc_trong_so(x, list(_TEN)), _TEN, G); X, Y = f(o), f(che); B = BVHTree.FromPolygons(Y.tolist(), [list(q.vertices) for q in che.data.polygons]); E = [e.vertices[:] for e in o.data.edges]; n = []
    for a, b in E:
        d = Vector(X[b] - X[a]); l = d.length
        if l > 1e-6 and B.ray_cast(Vector(X[a]), d / l, l)[0] is not None: n.append((verts(o)[a].round(3).tolist(), verts(o)[b].round(3).tolist()))
    return n


def nhuong_che(o, ben_, lap=60, the_=("sam_ngoi", "chay", "sam_thu")):
    """Sau toi uu: dinh vai nao con loi ra ngoai tam che dui phai khi gap goi thi chuyen dan trong so ong chan -> dui (vai bi tam che chan lai), lan nhat dan ra vong quanh."""
    tn = list(_TEN); P = verts(o); W = doc_trong_so(o, tn); W /= W.sum(1, keepdims=True); E = np.array([e.vertices[:] for e in o.data.edges]); ia, ib = tn.index("thigh_r"), tn.index("calf_r"); G_ = [giai(THE[t]) for t in the_]; dau = None
    for v in range(lap):
        xau = np.zeros(len(P))
        for G in G_:
            R, T = G["thigh_r"]; Z = ((dat_the(P, W, tn, G) - T) @ R + GOC["thigh_r"]) * S1; z = Z[:, 2]; u, w = Z[:, 0] - cx(z), -(Z[:, 1] - cy(z)); a, q = np.arctan2(u, w), np.hypot(u, w)
            k = (np.abs(np.degrees(a) % 360 - LA_GIUA) < LA[2][4] + 6) & (z > .560) & (z < .70) & (q > .02) & (ben_ > .5) & (P[:, 2] < .53); xau = np.maximum(xau, np.where(k, q - rb(a, z) - tran_vai(a, z, 1), 0))
        n = xau > .0015; dau = int(n.sum()) if dau is None else dau
        if not n.any(): break
        h = n.astype(float)
        for _ in range(3): b = h.copy(); np.maximum.at(b, E[:, 0], .62 * h[E[:, 1]]); np.maximum.at(b, E[:, 1], .62 * h[E[:, 0]]); h = b
        d = .07 * h * W[:, ib]; W[:, ib] -= d; W[:, ia] += d
    print("  nhuong che: %d dinh loi ra -> %d sau %d vong" % (dau, int(n.sum()), v + 1), flush=True); ghi_trong_so(o, tn, W); return o


def toi_uu(o, loc, mien, hep=None, la=False, bien=.0035, lap=140, buoc=1.6, mem=5, xa=.13, ben_=None):
    """Chinh trong so cua ban thap de o moi tu the vai nam ngoai da it nhat `bien` met (va nam trong tam che dui neu la=True), canh khong gian qua da.
    loc: tien to xuong duoc dung; mien(P): mat na dinh than xet va cham; hep(P, ten): mat na (dinh, xuong) duoc phep. Xuong doc gradien da lam mem theo luoi nen trong so van tron."""
    tn = [n for n in _TEN if n.startswith(loc)]; P = verts(o); W = doc_trong_so(o, tn); W /= W.sum(1, keepdims=True); W0 = W.copy(); tw = np.ones(W.shape) if hep is None else hep(P, tn).astype(float); cho = tw > 0;          # tw: tran trong so cua tung xuong
    F = [list(q.vertices) for q in o.data.polygons]; F4 = np.array([f if len(f) == 4 else f + f[-1:] for f in F]); E = np.array([e.vertices[:] for e in o.data.edges]); L0 = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1); dg = np.bincount(E.ravel(), minlength=len(P)).astype(float)[:, None]
    def lm(A): B = np.zeros_like(A); np.add.at(B, E[:, 0], A[E[:, 1]]); np.add.at(B, E[:, 1], A[E[:, 0]]); return .5 * A + .5 * B / dg
    m = mien(P_); S0 = np.vstack([P, P[F4].mean(1), P[E].mean(1)]); ca = []; TB = [np.array([t for t in _T.tolist() if m[t].all() and d * P_[t, 0].mean() > -.004]) for d in (1, -1)]; TAM = [P_[t].mean(1) for t in TB]; BE = (S0[:, 0] < 0).astype(int); bs = None if ben_ is None else np.concatenate([ben_, ben_[F4].mean(1), ben_[E].mean(1)]); BE = BE if bs is None else np.where(np.abs(S0[:, 0]) > .014, BE, (bs > .5).astype(int)); BO = la & (khoeo(S0) > .25) & (S0[:, 2] < .62)          # moi nua vai chi xet va cham voi nua than ben do
    for the in TU_THE[1:]: G = giai(THE[the]); Y = dat_the(P_, _W, _TEN, G); ca.append(([BVHTree.FromPolygons(Y.tolist(), t.tolist()) for t in TB], np.stack([(P - GOC[n]) @ G[n][0].T + G[n][1] for n in tn]), G.get("thigh_r")))
    for v in range(lap):
        soi_ = []; g = np.zeros_like(W); tong = [0, 0., 0]
        for B, TV, Gr in ca:
            X = np.einsum("ij,jik->ik", W, TV); S = np.vstack([X, X[F4].mean(1), X[E].mean(1)]); gS = np.zeros_like(S)
            for i, p in enumerate(S.tolist()):
                if BO[i]: continue
                c, n, f, d = B[BE[i]].find_nearest(p, .07)
                if c is None: continue
                h = (p[0] - c[0]) * n[0] + (p[1] - c[1]) * n[1] + (p[2] - c[2]) * n[2]
                if h < bien and np.abs(TAM[BE[i]][f] - S0[i]).max() < xa: soi_.append((h, v, i, f)); gS[i] = np.array(n) * (h - bien); tong[0] += h < 0; tong[1] = max(tong[1], -h)
            if la:
                Z = ((X - Gr[1]) @ Gr[0] + GOC["thigh_r"]) * S1; phai = np.ones(len(X), bool) if ben_ is None else ben_ > .5; z = Z[:, 2]; u, w = Z[:, 0] - cx(z), -(Z[:, 1] - cy(z)); a, q = np.arctan2(u, w), np.hypot(u, w); k = (np.abs(np.degrees(a) % 360 - LA_GIUA) < LA[2][4] + 4) & (z > .572) & (z < .808) & (q > .02) & phai; thua = np.where(k, q - rb(a, z) - np.maximum(tran_vai(a, z, 1), .008), 0).clip(0, .09); tong[2] += int((thua > .002).sum()); gS[:len(X)] += 2. * ((thua / np.maximum(q, 1e-3))[:, None] * np.stack([u, -w, 0 * u], 1) * S1) @ Gr[0].T
            gX = gS[:len(X)].copy(); [np.add.at(gX, F4[:, k], gS[len(X):len(X) + len(F4)] * .5) for k in range(4)]; [np.add.at(gX, E[:, k], gS[len(X) + len(F4):] * .5) for k in (0, 1)]; e = X[E[:, 0]] - X[E[:, 1]]; l = np.maximum(np.linalg.norm(e, axis=1), 1e-6); q = (np.maximum(l - 2.4 * L0, 0) * .01 + np.minimum(l - .30 * L0, 0) * .10).clip(-.002, .002); d = e * (q / l)[:, None]; np.add.at(gX, E[:, 0], d); np.add.at(gX, E[:, 1], -d)
            D = TV - X; t = np.einsum("jik,ik->ij", D, gX); g += t / ((D ** 2).sum(-1).T * cho).sum(1).clip(1e-3)[:, None]
        g = np.where(cho, g, 0)
        for _ in range(mem): g = lm(g)
        W = np.where(cho, W - buoc * g, 0); W = W0 + .94 * (W - W0) + .06 * lm(W - W0); W = W.clip(0); W /= W.sum(1, keepdims=True); W = np.minimum(W, tw); W /= W.sum(1, keepdims=True)
        if v % 35 == 0 or v == lap - 1: print("    toi uu %s vong %3d: %4d diem trong da, sau nhat %.1f mm, %d diem chom tam che" % (o.name, v, tong[0], 1000 * tong[1], tong[2]), flush=True)
    if "soi_loi" in AR:
        for h, v, i, f in sorted(soi_)[:14]: k = i if i < len(P) else F4[i - len(P)][0] if i < len(P) + len(F4) else E[i - len(P) - len(F4)][0]; w = _W[TB[BE[i]][f]].mean(0); print("     %.1f mm vai %s %s | da %s %s" % (h * 1000, np.round(S0[i], 3), {n[:9]: round(float(x), 2) for n, x in zip(tn, W[k]) if x > .02}, np.round(TAM[BE[i]][f], 3), {n[:9]: round(float(x), 2) for n, x in zip(_TEN, w) if x > .02}))
    ghi_trong_so(o, tn, W); return o


TEP_TS = os.path.join(TEX0, "chan_trongso.npz"); TS = os.path.exists(TEP_TS)
def nap_ts(o):
    """Trong so quan da chot (cac bo phan khac may theo no): doc lai tu tex/chan_trongso.npz thay vi toi uu lai, vi TU_THE doi thi ket qua toi uu doi theo. Them tham so toi_uu de tinh lai."""
    Z = np.load(TEP_TS); P = verts(o); assert len(P) == len(Z["P"]) and np.abs(P - Z["P"]).max() < 1e-5, "luoi quan da doi: chay lai voi toi_uu"; ghi_trong_so(o, [str(x) for x in Z["ten"]], Z["W"].astype(float)); return o


NHON_P = [(-0.1169, 0.1293, 0.4334), (-0.1194, 0.1228, 0.4266), (-0.2098, 0.0876, 0.4397), (-0.223, 0.0463, 0.4792), (-0.202, 0.0792, 0.428), (-0.2136, -0.002, 0.4453)]          # dinh nhon o mep sau goi phai
def sua_gau(o):
    """Sau khi nuong: mep tum sau goi khong vuot nhon khi gap goi. Chi dung toi vung quanh cac dinh nhon.
    Trai: lam mem trong so theo luoi. Phai: lam mem theo khoang cach that (cac lop vai sat nhau di cung nhau, khong dam qua nhau) roi ep mep phong vao gan ong chan, nhieu nhat 1,7 cm, giu thu tu cac lop."""
    P = verts(o); tn = [g.name for g in o.vertex_groups]; W = doc_trong_so(o, tn); W /= W.sum(1, keepdims=True); W0 = W.copy(); n = len(P); E = np.array([e.vertices[:] for e in o.data.edges]); dg = np.bincount(E.ravel(), minlength=n).astype(float)[:, None]; mep = np.ones(n); dem = {}
    for f in o.data.polygons:
        for e in f.edge_keys: dem[e] = dem.get(e, 0) + 1
    for e, c in dem.items():
        if c == 1: mep[list(e)] = 0
    def vung(C, r0, r1): d = np.linalg.norm(P[:, None] - np.array(C)[None], axis=2).min(1); return (ss(r1, r0, d) * ss(.53, .48, P[:, 2]) * mep)[:, None]
    m = vung([(.0433, .0473, .4522), (.0312, .0444, .4668), (.0304, .0206, .4454), (.0391, .0233, .4390), (.0382, -.0075, .4404)], .02, .06)
    for _ in range(40): A = np.zeros_like(W); np.add.at(A, E[:, 0], W[E[:, 1]]); np.add.at(A, E[:, 1], W[E[:, 0]]); W = W + .5 * (A / dg - W) * m
    W /= W.sum(1, keepdims=True); m = vung(NHON_P, .04, .08); i = np.nonzero(m[:, 0] > 0)[0]; j = np.nonzero((np.linalg.norm(P - P[i].mean(0), axis=1) < .35) & (P[:, 0] < 0))[0]; K = np.exp(-(np.linalg.norm(P[i][:, None] - P[j][None], axis=2) / .025) ** 2); K /= K.sum(1, keepdims=True)
    for _ in range(4): W[i] += (K @ W[j] - W[i]) * m[i]
    W /= W.sum(1, keepdims=True); u, v = P[:, 0] + .140, P[:, 1] - .006; r = np.hypot(u, v); a = np.degrees(np.arctan2(-u, -v)) % 360; k = .45 * (P[:, 0] < 0) * ss(.495, .455, P[:, 2]) * ss(75, 30, np.abs((a - 185 + 180) % 360 - 180)) * mep; r2 = np.where(r > .088, .088 + (r - .088) * (1 - k), r); Q = P.copy(); Q[:, 0], Q[:, 1] = -.140 + u * r2 / r, .006 + v * r2 / r
    d = np.linalg.norm(Q - P, axis=1); print("  sua gau: %d dinh doi trong so, %d dinh doi cho, xa nhat %.1f mm" % ((np.abs(W - W0).max(1) > 1e-4).sum(), (d > 1e-5).sum(), 1000 * d.max())); q = d > 1e-7; deform(o, lambda X, N: np.where(q[:, None], Q, X)); ghi_trong_so(o, tn, W); return o


theo_da = lambda o: an_theo_nguoi(o, ("calf", "foot", "ball"), 2)
def b_(L, w, buoc, k=6): return tham_mep(L, w, max(int(L / buoc), 8), k)
def kc(P, E):
    """Khoang cach tu P toi dam diem E."""
    E = np.asarray(E, float).reshape(-1, 3); t = KDTree(len(E))
    for i, e in enumerate(E): t.insert(e, i)
    t.balance(); f = t.find; return np.array([f(p)[2] for p in P])
day_min = lambda C, b=.0007: deu(C, max(int(dai_duong(C) / b), 4))


def gi_mem(o, P, C, seed=0, chay=2.2, them_=0.):
    """Ve gi mem vao 'gi_': C = [(x, y, z, ban kinh, do dam)], chay xuong duoi, cong them_ (mang)."""
    g = np.zeros(len(P)) + them_; w = P + .010 * np.stack([fbm(P * (1, 1, .4), 40, 3, seed=seed + i) for i in (1, 2, 3)], 1)
    for x, y, z, b, k in C: q = w - (x, y, z); q[:, 2] = np.where(q[:, 2] < 0, q[:, 2] / chay, q[:, 2]); g = g + k * np.exp(-(np.linalg.norm(q, axis=1) / b) ** 1.8)
    return paint(o, "gi_", (g * (1 + .8 * fbm(P * (1, 1, .3), 38, 4, seed=seed + 7))).clip(0, 1))


# ================================================================== 5. quan: lam net vai sau mo phong, ban thap lay dung dinh cua ban cao
LA = ((.806, .728, .0150, .0240, 54), (.745, .660, .0162, .0320, 59), (.680, .577, .0200, .0480, 64)); LA_GIUA = 72.          # tam che dui: z tren, z duoi, cach da tren, cach da duoi, nua goc om (do); goc giua tam tinh tu mat truoc
Z_DAI = dict(l=.690, r1=.742, r2=.672)
def tran_vai(a, z, ben):
    """Do phong lon nhat cua vai (met, cach da theo phuong ngang) o goc a, do cao z: nhuong cho vat giap hong, tam che dui va dai that."""
    A = np.degrees(a) % 360; d = np.interp(z, [.56, .62, .665, .70, .80], [.090, .060, .040, .029, .027]); w = lambda z0, b: 1 - ss(0, b, np.abs(z - z0)); z = z - ben * (-.010 + .016 * np.sin(a)) * 0
    if ben:
        q = ss(LA[2][4] + 16, LA[2][4] + 2, np.abs(A - LA_GIUA)); t = np.interp(z, [.552, .577, .606, .662, .742, .806, .830], [.072, .0430, .0300, .0165, .0103, .0085, .016]); d = d * (1 - q) + np.minimum(d, t) * q
        for k in ("r1", "r2"): v = w(Z_DAI[k] - .010 + .016 * np.sin(a), .042); d = d * (1 - v) + np.minimum(d, .0105) * v
    else: v = w(Z_DAI["l"], .060); d = d * (1 - v) + np.minimum(d, .0160) * v
    return d


def nen_(d, dm): return np.where(d < .55 * dm, d, dm * (1 - .45 * np.exp(-np.maximum(d - .55 * dm, 0) / (.45 * dm))))
def ep_vai(P, ben):
    """Ep vai xuong duoi tran: duoi z .78 tinh theo phuong ngang quanh truc chan, tren do theo diem da gan nhat."""
    P = P.copy(); z = P[:, 2]; t = np.where(ben > 0, -1., 1.); x = P[:, 0] * t; u, v = x - cx(z), -(P[:, 1] - cy(z)); a, r = np.arctan2(u, v), np.hypot(u, v); dm = np.where(ben > 0, tran_vai(a, z, 1), tran_vai(a, z, 0)); k = 1 - ss(.765, .800, z); d = r - rb(a, z); dn = nen_(d, dm); r2 = r + (dn - d) * k * (d > 0)
    P[:, 0], P[:, 1] = (cx(z) + r2 * np.sin(a)) * t, cy(z) - r2 * np.cos(a); w = ss(.765, .800, z) * np.maximum(ss(.05, .10, np.abs(P[:, 0])), ss(.85, .91, z)); dm2 = np.interp(z, [.77, .90, 1.0, 1.04], [.027, .025, .018, .0125]); q = (ben > 0) * ss(LA[2][4] + 18, LA[2][4], np.abs(np.degrees(a) % 360 - LA_GIUA)); dm2 = dm2 * (1 - q) + np.minimum(dm2, np.interp(z, [.815, .92], [.0080, .025])) * q
    for i in np.nonzero(w > .01)[0]:
        q, n, _, l = BVH.find_nearest(Vector(P[i])); s = (P[i] - np.array(q)) @ np.array(n)
        if s > 0: P[i] += np.array(n) * (float(nen_(s, dm2[i])) - s) * w[i]
    return P


NR, M0 = NO + 1 + NI, len(HONG) - 1; NUA = M0 * (NO + 1) + len(CHAN) * NR; iH = lambda sd, i, j: RQ[sd * NUA + np.where(i < M0, i * (NO + 1) + j, M0 * (NO + 1) + j)]; iL = lambda sd, i, j: RQ[sd * NUA + M0 * (NO + 1) + i * NR + j]
if lam("quan") or lam("che") or lam("dai"):
    E_ = np.unique(np.sort(np.vstack([FQ[:, [0, 1]], FQ[:, [1, 2]], FQ[:, [2, 3]], FQ[:, [3, 0]]]), 1), axis=0); dg_ = np.bincount(E_.ravel(), minlength=len(VQ)).astype(float); u1 = np.unique(RQ, return_index=True)[1]; cot, hg, ben = COT[u1].astype(float), HG[u1].astype(float), BEN[u1]
    S_ = VL._lang(VQ, E_[:, 0], E_[:, 1], dg_, 9); to = mesh("_to", VQ, FQ.tolist()); N_Q = normals(to); bpy.data.objects.remove(to); nn = ((VQ - S_) * N_Q).sum(1); tu = ss(0, 4, hg) * ss(len(CHAN) + M0 - 5, len(CHAN) + M0 - 9, hg); VC = ep_vai(VQ + N_Q * (nn.clip(-.018, .018) * (.35 + .55 * ss(.72, .66, VQ[:, 2])) * tu)[:, None], ben); sg_ = np.where(ben > .5, -1., 1.)
    for i in np.nonzero((hg > M0) & (VC[:, 2] > .5))[0]:          # ho da toi thieu 7 mm (hai ong quan ap nhau o ben thi cho lan nhau vai mm)
        t = np.array([sg_[i], 1, 1]); q, n, _, d = _BN.find_nearest(Vector(VC[i] * t)); h = (VC[i] * t - np.array(q)) @ np.array(n)
        hm = .007 + .008 * ss(.64, .70, VC[i, 2]) * ss(.05, .02, abs(VC[i, 0]))
        if h < hm: VC[i] = (VC[i] * t + np.array(n) * min(hm - h, .016)) * t
    g0 = .0035 * (ss(M0 + 1, M0 + 8, hg) * ss(.72, .66, VC[:, 2])) - .0095 * ss(M0, M0 + 2, hg) * ss(.66, .71, VC[:, 2]); VC[:, 0] = np.where(ben > .5, np.minimum(VC[:, 0], -g0), np.maximum(VC[:, 0], g0)); VC = .8 * VC + .2 * VL._lang(VC, E_[:, 0], E_[:, 1], dg_, 1) * 1.
    hi = mesh("Quan_h", VC, FQ.tolist()); u_ = 2 * np.pi * cot / NR; paint(hi, "tsa", np.stack([np.cos(u_), np.sin(u_), hg], 1)); paint(hi, "tsb", np.stack([ben * 1., nn, 0 * nn], 1)); hi = subdiv(hi, 2); P = verts(hi); nv = len(P)
    def lay_(o, t): a = o.data.color_attributes[t]; c = np.empty(len(o.data.vertices) * 4, np.float32); a.data.foreach_get("color", c); return c.reshape(-1, 4)[:, :3].astype(float)
    A, B = lay_(hi, "tsa"), lay_(hi, "tsb"); hi.data.color_attributes.remove(hi.data.color_attributes["tsa"]); hi.data.color_attributes.remove(hi.data.color_attributes["tsb"]); ct, hr, bn, nn = (np.arctan2(A[:, 1], A[:, 0]) % (2 * np.pi)) / 2 / np.pi * NR, A[:, 2], B[:, 0], B[:, 1]; CV = .70; um, vm = ct * CV / NR, hr * .0102; CUOI = (len(CHAN) + M0 - 6) * .0102
    may = (ct - NO / 2) * CV / NR; kh, ch = khau(np.abs(may) - .0042, vm, .0060); h = .0009 * gs(may, .0036) + .0008 * kh; ch = ch * 1.                                          # duong may doc hong
    giua = np.where(hr < M0, np.minimum(ct, np.abs(ct - NO)) * CV / NR, 9.); k2, c2 = khau(giua - .0045, vm, .0060); h = h + .0008 * gs(giua, .0036) + .0008 * k2; ch = np.maximum(ch, c2)          # duong may giua truoc, giua sau
    h = h + .0020 * nep_nhun(um, CUOI - vm, 62, .045, 3) + .0014 * nep_nhun(um, vm - .012, 48, .05, 5); h = h + .0016 * fbm(P * (1, 1, .55), 30, 3, seed=5) + .0006 * fbm(P, 95, 3, seed=8)
    xv, yv = (ct - 15.) * CV / NR, vm - (M0 + 24) * .0102; xv, yv = xv + .10 * yv, yv - .10 * xv; dv = np.minimum(.033 - np.abs(xv), .041 - np.abs(yv)) + .0022 * fbm(P, 30, 2, seed=2); dv = np.where(bn < .5, dv, -9.); kv, cv = khau(dv - .0045, np.where(.033 - np.abs(xv) < .041 - np.abs(yv), yv, xv), .0068, .60, .0010); h = h + .0013 * ss(-.0002, .0016, dv) + np.where(dv > 0, .0010 * kv, 0); ch = np.maximum(ch, np.where(dv > 0, cv, 0))          # mieng va goi trai
    deform(hi, lambda P, N: P + N * h[:, None]); ve_uv(hi, um, vm, lap=CV); paint(hi, "chi_", ch); paint(hi, "khe_", ss(CUOI + .008, CUOI + .026, vm)); paint(hi, "sac_", np.where(dv > 0, .78, 0.)); paint(hi, "co_", np.where(dv > 0, .5, ss(.0, .30, fbm(P * (1, 1, .6), 12, 4, seed=21) + .26 * gs(P[:, 2] - .535, .070) * ss(.0, -.06, P[:, 1]) + .20 * gs(P[:, 2] - .88, .07) * ss(.02, .08, P[:, 1])))); kt, t_ = CUOI - vm, np.where(bn > .5, -1., 1.); g_t = np.abs(np.degrees(np.arctan2(P[:, 0] * t_ - cx(P[:, 2].clip(.09, .80)), cy(P[:, 2].clip(.09, .80)) - P[:, 1]))); truoc = ss(135., 85., g_t); hoc = truoc * ss(.66, .56, P[:, 2]) * ss(.010, .055, kt); ranh = truoc * ss(.80, .68, P[:, 2]) * ss(.004, .035, kt); paint(hi, "truoc_", truoc); paint(hi, "mep_", ss(.045, .0, kt))          # kt: chieu dai vai tinh tu day buoc len; ranh: ranh nep dui va goi phia truoc bot nhuom toi; hoc: vung goi lam mem ca bong AO, phap tuyen (khi ngoi cho nay cang phong, hoc toi nhin nhu lo thung)
    hn = (nn / .0068).clip(-1.05, 1.1); ve_nep(hi, np.where(hn < 0, hn * (1 - .65 * ranh - .25 * hoc), hn * (1 - .30 * hoc))); mon(hi, to=7., them=.8 * ss(.006, .0, CUOI - vm + .012)); mm = lay_(hi, "mon"); mm[:, 1] *= 1 - .70 * ranh - .22 * hoc; paint(hi, "mon", mm); hi.data.materials.append(vl("quan")); PQ = verts(hi)[:len(VC)]; HOC = hoc[:len(VC)]; assert np.abs(PQ - VC).max() < .03
    cH, cG = np.r_[0:NO + 1:2], np.r_[NO + 3:NR:3]; rH, rL = np.r_[0, 3, 7, 11, 15, 19, M0], np.r_[0, 1, 3, 5, 8, 11, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 37, 38, 39, 40, 41, 42, 44, len(CHAN) - 1]; rg = np.r_[cH, cG]; rg = np.roll(rg, -int(np.argmin(np.abs(rg - (NO + 9))))); FL, UL = [], []; dl = lambda X, t: np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=t), axis=-1).mean(1 - t))]
    for sd in (0, 1):
        for idx, kd, lc in ((iH(sd, *np.meshgrid(rH, cH, indexing="ij")), .60, (sd * 1., 0)), (iL(sd, *np.meshgrid(rL, np.r_[rg, rg[0]], indexing="ij")), 1., (sd * 1., 1.))):
            X = PQ[idx]; U, W_ = dl(X[2:-3] if kd == 1 else X, 1), dl(X, 0); i, j = (x.ravel() for x in np.meshgrid(np.arange(len(X) - 1), np.arange(X.shape[1] - 1), indexing="ij")); f = np.stack([idx[i, j], idx[i, j + 1], idx[i + 1, j + 1], idx[i + 1, j]], 1); uv = np.stack([np.stack([U[j + b], W_[i + a]], 1) * kd + lc for a, b in ((0, 0), (0, 1), (1, 1), (1, 0))], 1)
            if sd == 0: f, uv = f[:, ::-1], uv[:, ::-1]
            FL.append(f); UL.append(uv)
    FL, UL = np.vstack(FL), np.vstack(UL); k, f = np.unique(FL, return_inverse=True); k_quan = k; HOC = HOC[k]; QL = luoi("Quan", PQ[k], f.reshape(-1, 4), uv=UL.reshape(-1, 2)); them("quan", hi, None, lambda o: so_quan(o, bn, 10)); them("quan", None, QL, lambda o: nap_ts(o) if TS and "toi_uu" not in AR else nhuong_che(toi_uu(so_quan(o, ben[k], 2), ("pelvis", "spine_01", "thigh", "calf"), lambda P: (P[:, 2] > .36) & (P[:, 2] < 1.12) & (np.abs(P[:, 0]) < .25), lambda P, tn: hep_quan(P, tn, ben[k]), la=True, bien=.006, mem=6, lap=240, ben_=ben[k].astype(float)), ben[k])); bao("quan", tris(hi), tris(QL)); 
    def nua_(t): q = copy(QL, "_nua"); bm = bmesh.new(); bm.from_mesh(q.data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().x * t < 0], context="FACES"); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS"); bm.to_mesh(q.data); bm.free(); f = (mat_cua(q), theo_mat(q)); bpy.data.objects.remove(q); return f
    (S_QL, T_QL), (S_QR, T_QR) = nua_(1), nua_(-1)          # mat quan tung ben: dai da ben nao chi bam vai ben do


# ================================================================== 6. tam che dui phai ba la + day da
def la_dui(i):
    zt, zb, dt, db, nu = LA[i]
    def f(u, v):
        s, v = np.meshgrid(2 * np.asarray(u) - 1, v); a = np.radians(LA_GIUA + nu * s); zd, zr = zb + (.030 if i == 2 else .022) * np.abs(s) ** 2.4 - .003 * np.cos(s * np.pi), zt - .006 * np.abs(s) ** 2; z = zr + (zd - zr) * v; d = dt + (db - dt) * (.45 * v + .55 * v ** 3) - .0030 * ss(.80, 1, np.abs(s)); X = quanh(a, z, d); return X * S1
    return f


def vay_song(x, y, p=.019):
    """Vay song (ba vong long nhau, hang duoi de len hang tren): h -1..0 cua net khac."""
    h = np.zeros_like(x); xong_ = np.zeros(x.shape, bool)
    for j in range(-3, 9):          # hang thap truoc: no de len
        for i in np.arange(np.floor(x.min() / p) - 1, np.ceil(x.max() / p) + 2): r = np.hypot(x - (i + .5 * (j % 2)) * p, y - j * p * .25) / (p * .5); k = (r < 1) & ~xong_; h = np.where(k, -np.maximum.reduce([np.exp(-((r - c) / .055) ** 2) for c in (.96, .64, .32)]), h); xong_ |= k
    return h


if lam("che"):
    for i in range(3):
        L = la_dui(i); nu = LA[i][4]; X = L(b_(.19, .0055, .0011), b_(.09, .0055, .0010)); hi = tam_giap("La%d_h" % i, X, .0024, .0056, ngoai=(-1, -.45, 0), trong=.016, cao=.60); P, N = verts(hi), normals(hi); q = X.shape[0] * X.shape[1]; g = lambda A, b=0.: np.r_[np.asarray(A).ravel(), np.full(len(P) - q, b)]; A, B = VL._dai(X, 0), VL._dai(X, 1); td, tl = A[-1] - A, np.minimum(B, B[:, -1:] - B); d = np.minimum(np.minimum(td, A), tl)
        h = -.0009 * (np.exp(-((td - .0110) / .0009) ** 2) * (tl > .010)) - .0009 * (np.exp(-((td - .0345) / .0009) ** 2) * (tl > .010)) * (i == 2); xm = B - B[:, -1:] / 2; h = h + (.00075 * vay_song(xm, td - .0125) * (td > .0122) * (td < .0335) * ss(.008, .011, tl) if i == 2 else 0); h = h + .0016 * gs(td - .022, .010) * (i < 2)
        vc, sg = vet_chem(P, N, 5, (.02, .07), .0011, seed=31 + i); khac(hi, g(h) + bua(P, 30, i) * .00045 + mop(P, N, 4, (.012, .030), seed=12 + i) * .0016 + vc * .00022); P = verts(hi); vn = fbm(P, 30, 3, seed=i)
        gi_mem(hi, P, [(*X[int(len(X) * .3), 12], .016, .6), (*X[int(len(X) * .3), -12], .018, .7), (*X[int(len(X) * .7), X.shape[1] // 3], .020, .35)], seed=i, them_=g(.42 * np.exp(-np.maximum(d, 0) / .0035) + .35 * np.exp(-A / .010) * (i > 0), .5)); paint(hi, "sang_", sg * .5); paint(hi, "lo_", g(.55 * gs(td - .020, .012) + .6 * np.exp(-td / .006)) * (.7 + vn).clip(0, 1.2)); paint(hi, "ban_", g(.6 * np.exp(-(A - .066) ** 2 / .0004 * 0 - A / .012) * (i > 0) + .5 * gs(td - .0110, .0016)))
        mon(hi, them=np.maximum(g(np.clip(-h / .0009, 0, 1) * .9, .4), (g(.46 * np.exp(-np.abs(td - .0138) / .0045) + .40 * np.exp(-np.maximum(tl - .0045, 0) / .005) * (tl > .004) + .55 * np.exp(-A / .012) * (i > 0)) * (.75 + 1.3 * vn)).clip(0, .8))); hi.data.materials.append(vl("thep")); lo = tam_giap("La%d" % i, L(np.array([0, .07, .18, .30, .43, .57, .70, .82, .93, 1]), np.array([0, .10, .34, .60, .84, .935, 1])), .0024, .0056, ngoai=(-1, -.45, 0), trong=.0, thap=True, cao=.60); them("la%d" % i, hi, lo, "thigh_r", 1.15)
        for u, v in ((.075, .30), (.925, .30)) + (((.5, .30),) if i else ()):
            e = 1e-3; c, du, dv_ = L([u], [v])[0, 0], L([u + e], [v])[0, 0], L([u], [v + e])[0, 0]; n = nm(np.cross(du - c, dv_ - c)); n = n * np.sign(n @ np.array([-1, -.45, 0])); them("dinh", dinh_tan("Dinh_h", c + n * .0004, n, .0044, mat=vl("dinh")), dinh_tan("Dinh", c + n * .0004, n, .0044, thap=True), "thigh_r", 1.3)
    bao("tam che dui")
if lam("dai"):
    vg = lambda z, a0, a1, n=26, ng=0., nn=0.: quanh(np.radians(np.linspace(a0, a1, n)), z + ng * np.cos(np.radians(np.linspace(a0, a1, n))) + nn * np.sin(np.radians(np.linspace(a0, a1, n))), .016)
    def can_dai(o): (T_QR if verts(o)[:, 0].mean() < 0 else T_QL)(o); tn = [g.name for g in o.vertex_groups]; W = doc_trong_so(o, tn) * np.array([[1. if n == "thigh_l" else 0. if n == "thigh_r" else .45 for n in tn], [1. if n == "thigh_r" else 0. if n == "thigh_l" else .45 for n in tn]])[int(verts(o)[:, 0].mean() < 0)]; ghi_trong_so(o, tn, W / W.sum(1, keepdims=True)); return o          # dai that chat vao dui hon vai
    for k, z, w, a0, a1, dn in (("r1", Z_DAI["r1"], .022, LA_GIUA + 46, 360 + LA_GIUA - 46, 15), ("r2", Z_DAI["r2"], .017, LA_GIUA + 50, 360 + LA_GIUA - 50, 14)): C = vg(z - .010, a0, a1, ng=.003, nn=.016) * S1; them("dai", *(day_da("Dai_%s%d" % (k, t), C, w, .0030, S=S_QR, mat=None if t else vl("da"), thap=bool(t), doan=dn if t else None, seed=len(k) + t) for t in (0, 1)), can_dai)
    C = vg(Z_DAI["l"], 0, 360, 49, .003); C[-1] = C[0]; them("dai", *(day_da("Dai_l%d" % t, C, .024, .0032, S=S_QL, mat=None if t else vl("da"), thap=bool(t), doan=18 if t else None, kin=True, seed=7) for t in (0, 1)), can_dai)
    Q, Nq = S_QL(vg(Z_DAI["l"], 52, 60, 2, .003)); K = (Q[0] + Nq[0] * .0036, Q[1] - Q[0], Nq[0], .024); them("khoa", khoa("Khoa_h", *K, r=.0024, mat=vl("khoa"), mat_da=vl("da")), khoa("Khoa", *K, r=.0024, thap=True), T_QL, 1.3)
    a = np.radians([62, 72, 80, 84, 86]); C = quanh(a, Z_DAI["l"] - np.array([0, .001, .010, .034, .060]), .02); Q, Nq = S_QL(C); C = Q + Nq * np.array([.0042, .0046, .0048, .0040, .0034])[:, None]; them("luoi", *(day_da("Luoi%d" % t, C, .021, .0026, ngoai=Nq.mean(0), mat=None if t else vl("da"), thap=bool(t), doan=7 if t else None, treo=True, duoi="nhon", lo=None if t else (.020, 3, .014), seed=9) for t in (0, 1)), T_QL, 1.2)
    L = la_dui(0); e = 1e-3; D0 = []          # dai treo: dau duoi tan vao la tren, vat qua mep la roi len that lung
    for v in (.30, .20, .10, .035): c = L([.5], [v])[0, 0]; n = nm(np.cross(L([.5 + e], [v])[0, 0] - c, L([.5], [v + e])[0, 0] - c)); n = n * np.sign(n @ np.array([-1, -.45, 0])); D0.append((c + n * (.0032 if v > .05 else .0052), n))
    Q = np.stack([quanh(math.radians(LA_GIUA - 7 * t), .822, .012) * S1 * (1 - t) + np.array([-.128, -.082, 1.015]) * t for t in np.linspace(0, 1, 7)]); Q, Nq = S_QR(Q); C = np.vstack([[x[0] for x in D0], Q + Nq * .0030]); NN = np.vstack([[x[1] for x in D0], Nq]); C[4:] = .5 * C[4:] + .5 * VL._mem(C, 2, False)[4:]
    def can_treo(o): T_QR(o); tn = [g.name for g in o.vertex_groups]; W = doc_trong_so(o, tn); k = ss(.860, .806, verts(o)[:, 2])[:, None]; d = np.zeros(len(tn)); d[tn.index("thigh_r")] = 1; ghi_trong_so(o, tn, W * (1 - k) + d * k); return o
    them("dai", *(day_da("Treo%d" % t, C, .020, .0028, ngoai=NN.mean(0), mat=None if t else vl("da"), thap=bool(t), doan=10 if t else None, treo=True, duoi="vuong", seed=4) for t in (0, 1)), can_treo); c, n = D0[0]; c, n = (D0[0][0] + D0[1][0]) / 2, nm(D0[0][1] + D0[1][1]); them("dinh", dinh_tan("Dinh_h", c + n * .0028, n, .0046, mat=vl("dinh")), dinh_tan("Dinh", c + n * .0028, n, .0046, thap=True), "thigh_r", 1.3); bao("day da")


# ================================================================== 7. ong giap cang chan (suneate): nep sat son tren vai cham, loe o goi; day do; nut
N_NEP, BUOC_NEP, NUA_NEP = 9, math.radians(26.), math.radians(11.3)
zt_ong = lambda a: .424 + .027 * (.5 + .5 * np.cos(a)) ** 1.4
zb_ong = lambda a: .121 - .010 * (.5 + .5 * np.cos(a)) ** 2
d_ong = lambda a, z: .0052 + .0085 * (1 - ss(-.002, .036, zt_ong(a) - z)) ** 1.4 + .0022 * (1 - ss(-.002, .022, z - zb_ong(a))) + .0018 * (.5 - .5 * np.cos(a)) * gs(z - .330, .05)
def nep(a, z, be=1.):
    """Nep sat: tra ve (h met, mat 0..1, t ngang -1..1, chi so nep, khoang cach toi dau nep). be: he so be ngang."""
    b = (np.asarray(a, float) + np.pi) % (2 * np.pi) - np.pi; i = np.clip(np.round(b / BUOC_NEP), -(N_NEP // 2), N_NEP // 2); t = (b - i * BUOC_NEP) / (NUA_NEP * be); k = .5 + .5 * np.sin(i * 7.7 + 1); tr = .436 - .010 * (np.abs(i) / 4) ** 1.5 - .0105 * np.abs(t) ** 2.2 + .002 * k; du = .134 + .0035 * (np.abs(i) / 4) + .006 * np.abs(t) ** 2.2; e = np.minimum(tr - z, z - du); r = rb(a, z) + d_ong(a, z); en = (1 - np.abs(t)) * NUA_NEP * r
    m = ss(0, .0009, en) * ss(0, .0009, e); return (.0042 * np.minimum(ss(0, .0018, en) * .999 + .001, ss(0, .0018, e)) + .0015 * (1 - np.minimum(np.abs(t), 1)) ** 1.1 + .0005 * np.sin(i * 3.1)) * m, m, t, i, e


if lam("ong"):
    a = np.linspace(0, 2 * np.pi, 500, False); v = b_(.32, .0055, .00140); v = np.unique(np.round(np.r_[v, np.arange(.020, .110, .0021), np.arange(.930, .985, .0021)], 5)); aa, vv = np.meshgrid(a, v); T_, B_ = zt_ong(aa), zb_ong(aa); z = T_ + (B_ - T_) * vv; X = quanh(aa, z, d_ong(aa, z)); hi = tam_giap("Ong_h", X, .0030, .0060, mep="td", kin=True, trong=.012, cao=.50); nq = X.shape[0] * X.shape[1]; P, N = verts(hi), normals(hi); g = lambda A, b=0.: np.r_[np.asarray(A, float).ravel(), np.full(len(P) - nq, b)]
    h, m, t, i, e = nep(aa, z); r = rb(aa, z) + d_ong(aa, z); b = (aa + np.pi) % (2 * np.pi) - np.pi; khe_ = (np.abs(t) - 1) * NUA_NEP * r; mk, mc = khau(np.where((np.abs(b) < 4.5 * BUOC_NEP + .02) & (z < .424) & (z > .146), (np.abs(t) - BUOC_NEP / NUA_NEP / 2) * NUA_NEP * r, 9.), z, .0066, .60, .0008); dv = np.minimum(T_ - z, z - B_); kv, cv = khau(dv - .0085, aa * .066, .0056, .58, .0007); Pn = quanh(aa, z); mai_ = ss(-.07, .09, fbm(Pn.reshape(-1, 3) * (1, 1, .55), 17, 4, seed=41)).reshape(aa.shape) * ss(.135, .20, z + .03 * fbm(Pn.reshape(-1, 3), 24, 3, seed=43).reshape(aa.shape)); mk, mc, kv, cv = mk * (.25 + .75 * mai_), mc * mai_, kv * (.25 + .75 * mai_), cv * mai_; sau = np.abs(np.abs(b) - np.pi) * r; ks, cs = khau(np.abs(sau) - .0045, z, .0065); cs = cs * mai_; o_ = khia(aa * .066 / .0135, 1, 1.2) * (1 - m)
    R_ = []          # dinh tan dau nep
    for j in range(-(N_NEP // 2), N_NEP // 2 + 1):
        for zc in (.3840, .1790): ac = np.array([j * BUOC_NEP]); hc = nep(ac, np.array([zc]))[0]; R_.append(quanh(ac, np.array([zc]), d_ong(ac, np.array([zc])) + hc)[0])
    R_ = np.array(R_); hd = np.zeros(X.shape[:2])
    for c in R_: dd = np.linalg.norm(X - c, axis=-1) / .0034; hd = np.maximum(hd, np.where(dd < 1.35, np.sqrt(np.maximum(1 - dd ** 2, 0)) * .0019, 0))
    go_ = (.00035 * fbm(P * (1, 1, .5), 60, 3, seed=4) + .0004 * bua(P, 46, 3)); khac(hi, g(h + hd + (1 - m) * (.0008 * np.maximum(mk, 0) + .0008 * kv + .0008 * ks + .0006 * gs(sau, .004))) + np.where(g(m) > .5, go_, .0008 * fbm(P, 70, 3, seed=6)))
    paint(hi, "chi_", g((1 - m) * np.maximum.reduce([mc, cv, cs]))); nh = g(np.clip((1 - m) * (np.abs(t) < 1.9), 0, 1)); paint(hi, "ban_", g(.35 * np.exp(-np.maximum(e, 0) / .004) * m + .45 * ss(.17, .12, z))); ve_uv(hi, g(aa * .066), g(z), lap=2 * np.pi * .066); ve_nep(hi, g(-.30 + .28 * o_)); mon(hi, them=np.maximum(g(.55 * np.exp(-np.maximum(khe_, 0) / .0012) * (1 - m) * (np.abs(t) < 1.5)), g(.75 * np.maximum(np.exp(-np.abs(z - .1535) / .004), np.exp(-np.abs(z - .4085 - .004 * np.cos(aa)) / .005)) * 0 + 0 * z)))
    hi.data.materials.append(vl("cham")); hi.data.materials.append(vl("son")); mm = g(m) > .5; f = np.empty(len(hi.data.polygons) * 4, np.int32); hi.data.polygons.foreach_get("vertices", f); hi.data.polygons.foreach_set("material_index", mm[f.reshape(-1, 4)].all(1).astype(np.int32))
    al = np.sort(np.concatenate([[(j + q * .94) * BUOC_NEP if False else j * BUOC_NEP + q * NUA_NEP * .93 for q in (-1, 0, 1)] for j in range(-4, 5)] + [[math.radians(x) for x in (133, 148, 164, 180, 196, 212, 227)]])); al = al % (2 * np.pi); al = np.sort(al); vl_ = np.array([0, .022, .060, .10, .24, .40, .56, .72, .85, .935, .975, 1.]); aa, vv = np.meshgrid(al, vl_); T_, B_ = zt_ong(aa), zb_ong(aa); z = T_ + (B_ - T_) * vv; hl, ml, _, _, _ = nep(aa, np.clip(z, .150, .418)); hl = hl * ss(.440, .430, z) * ss(.128, .136, z)
    lo = tam_giap("Ong", quanh(aa, z, d_ong(aa, z) + hl * .97), .0030, .0060, mep="td", kin=True, trong=0., thap=True, cao=.50); them("ong", hi, lo, "calf_l", 1.2); bao("ong giap", tris(hi), tris(lo))

BAO_ONG = lambda a, z: rb(a, z) + d_ong(a, z) + .0064          # ban kinh bao ngoai cua ong giap, day do om ngoai
DAY_DO = (("tren", lambda a: .4085 + .0045 * np.cos(a), 2, 1.10, 1), ("giua", lambda a: .2850 + .0020 * np.cos(a + .5), 1, 1.85, 0), ("co", lambda a: .1560 - .0020 * np.cos(a), 2, .62, 0))          # ten, do cao, so vong, goc nut, co no
MAU_DAY = ("do", "den", "do")          # day giua gan den de ong chan khong thanh ba vach do nhu tat soc
if lam("do"):
    n, c = 520, 17
    for it, (ten, zf, vong, ak, no_) in enumerate(DAY_DO):
        a = np.linspace(0, 2 * np.pi, n, False); x = np.linspace(-1, 1, c)
        for w in range(vong):
            lech = ((.0054, -.0050)[w] if vong == 2 else 0) + .0013 * np.sin(a * (1 + w) + 1.7 * it + 2.4 * w) + .0008 * np.sin(3 * a + it + w); wd = .0051 * (1 + .10 * np.sin(2 * a + it + w)); wd = wd * (1 - .30 * gs(((a - ak + np.pi) % (2 * np.pi)) - np.pi, .12)); Xs = []
            for k in range(-2, c + 2):
                xx = x[np.clip(k, 0, c - 1)]; zz = zf(a) + lech + xx * wd; nh = .0011 * perlin(np.stack([np.cos(a) * 2.6, np.sin(a) * 2.6, 0 * a + it * 3 + w * 7 + xx * 1.7], -1)) + .0007 * perlin(np.stack([np.cos(a) * 8, np.sin(a) * 8, 0 * a + xx * 2.6 + w * 5 + it], -1)) - .0004; day = {-2: -.0020, -1: .0001, c: .0001, c + 1: -.0020}.get(k, .0019 * (1 - .25 * abs(xx) ** 6) + nh) + .0007 * w; r = BAO_ONG(a, zz) + day; Xs.append(np.stack([cx(zz) + r * np.sin(a), cy(zz) - r * np.cos(a), zz], 1))
            hi = vo("DayDo_h", np.array(Xs), None, kin=True, nap=False); mon(hi, nho=1.8, to=5.); ve_nep(hi, np.repeat(np.array([-.2] * 2 + [0.] * c + [-.2] * 2), n) + .35 * fbm(verts(hi), 90, 2)); hi.data.materials.append(vl(MAU_DAY[it])); them("do", hi, None, "calf_l")
        b = .0108 if vong == 2 else .0056; al = np.linspace(0, 2 * np.pi, 20, False); lo = vo("DayDo", np.array([(lambda zz, r: np.stack([cx(zz) + r * np.sin(al), cy(zz) - r * np.cos(al), zz], 1))(zf(al) + y * b, BAO_ONG(al, zf(al) + y * b) * 1.008 + e) for y, e in ((-1.06, -.0026), (-.90, .0020), (.90, .0020), (1.06, -.0026))]), None, kin=True, nap=False); them("do", None, lo, "calf_l", 1.25)
        zk = float(zf(ak)); r = float(BAO_ONG(ak, zk)) + .0024; c0 = np.array([cx(zk) + r * math.sin(ak), cy(zk) - r * math.cos(ak), zk]); nk = np.array([math.sin(ak), -math.cos(ak), 0]); tk = np.array([math.cos(ak), math.sin(ak), 0]); bk = np.array([0, 0, 1.]); Kk = lambda p: c0 + np.asarray(p, float) @ np.stack([tk, bk, nk])
        def cuc(ten_, tam, truc, rs, m_, n_, hi_):          # cuc vai dep: truc theo (t, b), rs = (dai, rong, day)
            d = nm(np.array([*truc, 0.])); e = np.array([-d[1], d[0], 0]); x = np.linspace(-1, 1, m_); g_ = np.linspace(0, 2 * np.pi, n_, False); s = np.maximum(1 - np.abs(x) ** 2.6, .05) ** .5; Y = np.array([np.array([*tam]) + d * xi * rs[0] + e * (np.cos(g_)[:, None] * rs[1] * si) + np.array([0, 0, 1.]) * (np.sin(g_)[:, None] * rs[2] * si) for xi, si in zip(x, s)]); o = vo(ten_, Kk(Y.reshape(-1, 3)).reshape(m_, n_, 3), None)
            if hi_: P = verts(o); q = (P - Kk(tam)) @ np.stack([tk, bk, nk]).T; u = q[:, :2] @ e[:2]; deform(o, lambda P, N: P + N * (.00060 * np.sin(u / rs[1] * 5 + 2 * fbm(P, 90, 2, seed=it)) + .0005 * fbm(P, 160, 2))[:, None]); mon(o, nho=1.8, to=5.); o.data.materials.append(vl(MAU_DAY[it]))
            return o
        for tam, tr, rs in (((0, 0, .0022), (.25, 1), (.0078, .0058, .0048)), ((.0125, .0035, .0026), (1, .35), (.0100, .0052, .0036)), ((-.0118, .0030, .0026), (-1, .30), (.0092, .0050, .0034)))[:3 if no_ else 1]: them("nut", cuc("Nut_h", tam, tr, rs, 40, 44, 1), cuc("Nut", tam, tr, tuple(1.05 * v for v in rs), 3, 5, 0), "calf_l", 1.25)
        for Ct, sdt in (([(.0015, -.003, .0040), (.0050, -.013, .0062), (.0080, -.026, .0050), (.0085, -.040, .0030)], 1), ([(-.0015, -.003, .0034), (-.0060, -.012, .0052), (-.0070, -.022, .0042), (-.0100, -.031, .0026)], 2)) if it != 1 else (([(.001, -.003, .0040), (.0095, -.010, .0060), (.0135, -.022, .0045), (.0150, -.036, .0026)], 1), ([(-.001, -.003, .0034), (-.0020, -.014, .0054), (.0005, -.025, .0040), (-.0010, -.033, .0026)], 2)): them("nut", *(day_da("Duoi%d" % t, Kk(np.array(Ct)), .0092, .0015, ngoai=nk, mat=None if t else vl(MAU_DAY[it]), thap=bool(t), doan=3 if t else None, treo=True, chi=False, seed=sdt + it) for t in (0, 1)), "calf_l", 1.25)
    bao("day do, nut")


# ================================================================== 8. tat tabi cham va dep rom waraji
KHE = np.array([.1495, .0])          # khe ngon cai: x
def khoi_ban_chan():
    """Khoi dac: ban chan nguoi phong ra, lap khe giua bon ngon nho, chung mot mui tat."""
    o = mesh("_bc", P_, _F.tolist()); bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.co.z > .235 or v.co.x < .05 or abs(v.co.x) > .24 or (v.co.z > .2 and v.co.y < -.06)], context="VERTS"); e = [x for x in bm.edges if x.is_boundary]; bmesh.ops.holes_fill(bm, edges=e, sides=0); bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:]); bm.to_mesh(o.data); bm.free()
    deform(o, lambda P, N: P + N * (.0030 + .0008 * gs(P[:, 2] - .118, .02) + .0040 * ss(.045, .070, P[:, 2]) * ss(.112, .098, P[:, 2]) * ss(.03, -.02, P[:, 1]))[:, None]); L = [o]
    for a, b, r0, r1 in (((.167, -.150, .019), (.1665, -.2135, .0145), .0125, .0108), ((.181, -.145, .018), (.1805, -.198, .0135), .0118, .0102), ((.1945, -.135, .0165), (.194, -.182, .0125), .0112, .0098), ((.135, -.15, .020), (.1345, -.214, .0155), .0135, .0125)): L += [tube("_n", np.linspace(a, b, 8), np.linspace(r0, r1, 8), 14), ellipsoid("_n", b, (r1, r1 * 1.05, r1 * .92), seg=16)]
    o = fuse(L, .0021, 9, "Tabi_h"); return o


def phu_da(P, day, mien=None):
    """Day diem nam duoi (da + day) ra ngoai theo phap tuyen da gan nhat."""
    P = P.copy()
    for i in (range(len(P)) if mien is None else np.nonzero(mien)[0]):
        for _ in range(3):
            c, n, _, d = BVH.find_nearest(Vector(P[i])); h = (P[i] - np.array(c)) @ np.array(n)
            if h >= day - 1e-5: break
            P[i] += np.array(n) * (day - h)
    return P


def bao_da(lo, day=.0008, lap=6):
    """Ban thap: dinh da (va tam mat da) nao loi khoi luoi thi day cac dinh cua mat gan nhat ra."""
    T = _T[(P_[_T][:, :, 2].max(1) < .19) & (P_[_T][:, :, 2].min(1) > .009) & (P_[_T][:, :, 0].min(1) > 0)]; S = np.vstack([P_[np.unique(T)], P_[T].mean(1)]); F = [tuple(q.vertices) for q in lo.data.polygons]
    for v in range(lap):
        P = verts(lo); B = BVHTree.FromPolygons(P.tolist(), F); D = np.zeros_like(P); m = np.zeros(len(P)); dem = 0
        for p in S:
            c, n, f, d = B.find_nearest(Vector(p)); h = (p - np.array(c)) @ np.array(n)
            if h > -day and d < .012: dem += h > 0; [D.__setitem__(i, D[i] + np.array(n) * (h + day)) or m.__setitem__(i, m[i] + 1) for i in F[f]]
        deform(lo, lambda P, N: np.stack([*(P + D / np.maximum(m, 1)[:, None] * .9).T[:2], np.maximum((P + D / np.maximum(m, 1)[:, None] * .9)[:, 2], np.minimum(P[:, 2], .0030))], 1))
    print("  tat: con %d diem da cham luoi thap" % dem); return lo


def khac_khe(P):
    """Xe khe ngon cai: day mat vao trong khe tu dau ngon ve sau."""
    P = P.copy(); dx = np.abs(P[:, 0] - KHE[0] - .05 * (P[:, 1] + .2)); w = np.exp(-(dx / .0036) ** 2); m = ss(-.168, -.190, P[:, 1]); yk = -.1985; P[:, 1] = np.where(P[:, 1] < yk, P[:, 1] * (1 - w) + yk * w, P[:, 1]); P[:, 2] = P[:, 2] - w * m * np.sign(P[:, 2] - .016) * np.minimum(np.abs(P[:, 2] - .016), .0080); P[:, 2] -= .0035 * np.exp(-(dx / .0030) ** 2) * ss(-.150, -.172, P[:, 1]) * (1 - m) * (P[:, 2] > .02); return P


DAY_DEP = .0078
if lam("giay"):
    hi = khoi_ban_chan(); deform(hi, lambda P, N: khac_khe(P)); deform(hi, lambda P, N: phu_da(P, .0019)); eh = np.array([e.vertices[:] for e in hi.data.edges]); dh = np.bincount(eh.ravel(), minlength=len(hi.data.vertices)).astype(float)
    for _ in range(3): deform(hi, lambda P, N: (lambda k: P + (VL._lang(P, eh[:, 0], eh[:, 1], dh, 14) - P) * k[:, None])(ss(.1535, .1575, P[:, 0]) * ss(-.135, -.155, P[:, 1]) * ss(.014, .020, P[:, 2]))); deform(hi, lambda P, N: phu_da(P, .0016, P[:, 1] < -.13))
    deform(hi, lambda P, N: np.stack([P[:, 0], P[:, 1], np.maximum(P[:, 2], .0035 + .15 * (np.minimum(P[:, 2], .0035) - .0035))], 1)); nho_ = lowpoly(hi, 24000, "_s"); S_T = mat_cua(nho_); hi = subdiv(hi, 1); P, N = verts(hi), normals(hi)
    xc = .1495 + .02 * (P[:, 1] + .17) * (P[:, 1] > -.17); dg = np.where(P[:, 2] > .022, np.abs(P[:, 0] - xc), 9.); dg = np.where(P[:, 1] < .015, dg, 9.); dg = np.where((P[:, 1] >= .015) & (P[:, 2] > .012), np.abs(P[:, 0] - .140), dg); s_ = np.where(P[:, 1] < .015, P[:, 1], P[:, 2]); k1, c1 = khau(dg - .0030, s_, .0056, .62, .0009); dd = np.abs(P[:, 2] - .0165); k2, c2 = khau(dd, np.arctan2(P[:, 0] - .15, P[:, 1] + .07) * .09, .0056, .6, .0008)
    sA, sB = P[:, 2] + .55 * P[:, 1], P[:, 1] - .12 * P[:, 2]; nh = .0015 * VL._gon(2 * np.pi * (sA + .010 * fbm(P, 16, 2, seed=3)) / .0165, .12) * ss(-.085, -.045, P[:, 1]) * ss(.050, .020, P[:, 1]) * ss(.060, .085, P[:, 2]) * (.55 + 1.1 * fbm(P, 20, 2, seed=5)).clip(0, 1.1) + .0011 * VL._gon(2 * np.pi * (sB + .008 * fbm(P, 18, 2, seed=6)) / .0135, .12) * gs(P[:, 1] + .140, .022) * ss(.02, .032, P[:, 2]) * (.5 + 1.2 * fbm(P, 24, 2, seed=8)).clip(0, 1); h = nh + .0010 * gs(dg, .0030) + .0009 * k1 + .0007 * k2 + .0008 * fbm(P, 55, 3, seed=2) + .0004 * fbm(P, 170, 2)
    deform(hi, lambda P, N: P + N * h[:, None]); deform(hi, lambda P, N: np.stack([P[:, 0], P[:, 1], np.maximum(P[:, 2], .0030)], 1)); deform(hi, lambda P, N: phu_da(P, .0013, (P[:, 1] < -.165) & (np.abs(P[:, 0] - KHE[0]) < .016) & (P[:, 2] > .004))); paint(hi, "chi_", np.maximum(c1, c2)); ve_nep(hi, (.55 * nh / .0014 + .5 * fbm(P, 11, 3, seed=4)).clip(-1, 1)); paint(hi, "ban_", .80 * ss(.024, .007, P[:, 2] + .008 * fbm(P, 30, 3)) + .35 * ss(-.16, -.215, P[:, 1]) * (1 + fbm(P, 40, 3))); dxk = np.abs(P[:, 0] - KHE[0] - .05 * (P[:, 1] + .2)); mon(hi, them=.95 * np.exp(-(dxk / .0026) ** 2) * ss(-.172, -.190, P[:, 1])); hi.data.materials.append(vl("tabi"))
    lo = bao_da(lowpoly(hi, 1480, "Tabi")); lo.data.materials.clear(); [lo.data.color_attributes.remove(x) for x in list(lo.data.color_attributes)]; bm = bmesh.new(); bm.from_mesh(lo.data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if max(v.co.z for v in f.verts) < .0068 or f.calc_center_median().z > .176], context="FACES"); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS"); bm.to_mesh(lo.data); bm.free(); [lo.data.uv_layers.remove(x) for x in list(lo.data.uv_layers)]; unwrap(lo, 72); me = lo.data; uv = np.empty(len(me.loops) * 2); me.uv_layers.active.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2); me.calc_loop_triangles(); tl = np.array([t.loops[:] for t in me.loop_triangles]); tv = verts(lo)[np.array([t.vertices[:] for t in me.loop_triangles])]; e = uv[tl]; A2 = np.abs(np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0])).sum(); A3_ = np.linalg.norm(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]), axis=1).sum(); me.uv_layers.active.data.foreach_set("uv", (uv * math.sqrt(A3_ / A2)).astype(np.float32).ravel()); 
    def can_tat(o): an_theo_nguoi(o, ("calf", "foot", "ball"), 0); tn = [g.name for g in o.vertex_groups]; W = doc_trong_so(o, tn); P = verts(o); k = ss(-.045, -.072, P[:, 1]) * ss(.112, .100, P[:, 2]); a, b = tn.index("calf_l"), tn.index("foot_l"); W[:, b] += W[:, a] * k; W[:, a] *= 1 - k; k = .75 * ss(.110, .122, P[:, 2]); W[:, a] += W[:, b] * k; W[:, b] *= 1 - k; ghi_trong_so(o, tn, W); return o          # mu ban chan theo han xuong ban chan
    them("tabi", hi, lo, can_tat, 1.2); T_T = theo_mat(THAP["tabi"][0]); bao("tabi", tris(hi), tris(lo))
    # de dep rom
    Ph = verts(nho_); Ph = Ph[Ph[:, 2] < .034][:, :2]; from mathutils.geometry import convex_hull_2d; Hc = Ph[convex_hull_2d([Vector(p) for p in Ph])]; Hc = np.vstack([Hc, Hc[:1]]); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Hc, axis=0), axis=1))]; Q = np.stack([np.interp(np.linspace(0, l[-1], 721)[:-1], l, Hc[:, i]) for i in (0, 1)], 1); Q = VL._mem(Q, 260, True); T2 = np.roll(Q, -1, 0) - np.roll(Q, 1, 0); N2 = nm(np.stack([T2[:, 1], -T2[:, 0]], 1)); N2 = N2 * np.sign((N2 * (Q - Q.mean(0))).sum()); Q = Q + N2 * .0042; truc = lambda y: np.stack([np.interp(y, [-.19, -.05, .05], [.160, .150, .141]), np.clip(y, -.185, .045)], 1)
    def de(f, zz, n): i = np.linspace(0, 720, n + 1)[:-1]; q = np.stack([np.interp(i, np.arange(721), np.r_[Q[:, k], Q[0, k]]) for k in (0, 1)], 1); g_ = truc(q[:, 1]); return np.stack([np.c_[g_ + (q - g_) * a_, np.full(n, b_z)] for a_, b_z in zip(f, zz)])
    ph = np.linspace(0, np.pi, 16); vien_f, vien_z = 1 + .0 * ph, DAY_DEP / 2 + np.cos(ph) * (DAY_DEP / 2 - .0002); f = np.r_[np.linspace(.03, .96, 52), .965 + .035 * np.sin(ph), np.linspace(.96, .03, 52)]; zz = np.r_[np.full(52, DAY_DEP), vien_z, np.zeros(52)]; X = de(f, zz, 560); hi = vo("De_h", X); P = verts(hi); nq = X.shape[0] * 560; s_ = np.r_[np.tile(np.arange(560) / 560 * dai_duong(np.c_[Q, 0 * Q[:, 0]]), X.shape[0]), 0, 0][:len(P)] if len(P) > nq else np.tile(np.arange(560) / 560 * .62, X.shape[0]); fr = np.r_[np.repeat(f, 560), np.zeros(len(P) - nq)]
    hx_, hy_ = P[:, 0] / .0125, P[:, 1] / .0068; le = np.floor(hx_).astype(int) % 2; so = np.abs(np.cos(np.pi * (hy_ + .5 * le))) ** .6 * (.72 + .28 * np.abs(np.sin(np.pi * hx_))) + .30 * fbm(P * (.25, 1, 1), 260, 2, seed=3); tet = np.abs(np.sin(np.pi * (s_ / .0095 + P[:, 2] / DAY_DEP * .9))) ** .7 + .25 * fbm(P, 240, 2, seed=5); bien_ = ss(.895, .915, fr); ho = np.where(bien_ > .5, tet, so); duoi_ = P[:, 2] < .0012
    def lun(P, N): R = P + N * ((ho - 1) * .0012 * ~duoi_ + .0010 * (bien_ > .5) * (P[:, 2] > .0012))[:, None]; R[:, 2] = np.where(duoi_, (1 - ho).clip(0, 1.2) * .0013, np.clip(R[:, 2], 0, DAY_DEP + .0006)); return R
    deform(hi, lun); ve_uv(hi, np.where(bien_ > .5, s_, P[:, 1]), np.where(bien_ > .5, P[:, 2] + fr * .05, P[:, 0])); paint(hi, "ban_", np.where(duoi_, .75, .25) * (.6 + .8 * fbm(P, 24, 3, seed=7)).clip(0, 1)); mon(hi, them=ss(.45, .05, ho) * .9); hi.data.materials.append(vl("rom"))
    lo = vo("De", de([.0, .90, 1.0, 1.0, .965, .0], [DAY_DEP, DAY_DEP, DAY_DEP - .0016, .0010, -.0006, -.0006], 32), None, nap=False); them("de", hi, lo, theo_da, .72)
    # day rom: quai ngon, quai cheo mu ban chan, quan co chan
    DUONG = []
    def soi(ten, C, r, doan, kin=False, sat=.78, tu_do=False):
        C = deu(np.asarray(C, float), 70); C = C[:-1] if kin else C
        if not tu_do: Cq, Nq = S_T(C); Nq = nm(VL._mem(Nq, 6, kin)); C = VL._mem(Cq + Nq * r * sat, 2, kin)
        C = np.vstack([C, C[:1]]) if kin else C; DUONG.append(C); them("soi", soi_ben(ten + "_h", C, r, 2, mat=vl("soi"), kin=kin, xo=1.3), soi_ben(ten, C, r * 1.02, thap=True, canh=4, doan=doan, kin=kin), T_T, 1.1)
    R_S = .0031; TRONG, NGOAI_ = (.1135, -.086, .010), (.2055, -.104, .010); dv = lambda a, z, d=.004: quanh(np.radians(a), z, d)
    soi("QuaiA", [(.1495, -.196, .008), (.1492, -.183, .036), (.142, -.160, .046), (.126, -.128, .046), (.1145, -.100, .028), TRONG], R_S, 8); soi("QuaiB", [(.1505, -.196, .008), (.1502, -.183, .036), (.164, -.166, .042), (.188, -.140, .034), (.203, -.118, .022), NGOAI_], R_S, 8)
    soi("CheoA", [TRONG, (.120, -.078, .044), (.136, -.064, .074), (.158, -.046, .090), (.172, -.018, .096), (.174, .012, .098)], R_S, 8); soi("CheoB", [NGOAI_, (.197, -.090, .036), (.178, -.070, .062), (.155, -.056, .084), (.133, -.034, .094), (.121, -.006, .098), (.122, .018, .099)], R_S, 9)
    soi("GotA", [(.1115, .030, .009), (.1135, .038, .035), (.122, .052, .066), (.134, .060, .092)], R_S, 4); soi("GotB", [(.170, .034, .009), (.1715, .036, .035), (.166, .046, .066), (.156, .056, .092)], R_S, 4)
    a = np.linspace(0, 360, 41); soi("CoA", dv(a, .0975 + .002 * np.sin(np.radians(a)) + .004 * np.cos(np.radians(a))), R_S * 1.05, 14, kin=True); soi("CoB", dv(a, .1045 + .0018 * np.sin(np.radians(a * 1 + 120)) + .003 * np.cos(np.radians(a)), .0045), R_S, 14, kin=True)
    for x, y, z, u in ((.1120, -.086, .003, 0), (.2070, -.104, .003, 0), (.1105, .031, .003, 0), (.1715, .035, .003, 0)): them("soi", *(soi_ben("Mau%d" % t, np.array([(x, y, z), (x + (.001 if x < .15 else -.001), y + .0005, z + .011), (x + (.0035 if x < .15 else -.0035), y + .001, z + .020)]), .0040, 2, mat=None if t else vl("soi"), thap=bool(t), canh=4, doan=2 if t else None) for t in (0, 1)), theo_da, 1.1)
    Q0, N0 = S_T(np.array([[.153, -.050, .100]])); n0 = nm(N0[0]); c0 = Q0[0] + n0 * .0052; x0 = np.array([1., 0, 0]); y0 = nm(np.cross(n0, x0))
    for C, dn in (([(-.009, .002, .000), (-.003, .004, .003), (.003, -.003, .004), (.009, -.002, .000)], 3), ([(.002, -.001, .003), (.009, -.011, .004), (.015, -.025, .001)], 2), ([(-.002, -.001, .003), (-.008, -.010, .004), (-.011, -.022, .001)], 2)): C = np.array(C); C = c0 + x0 * C[:, :1] - y0 * C[:, 1:2] * np.sign(y0[2]) * -1 + n0 * C[:, 2:]; them("soi", *(soi_ben("NutCo%d" % t, C, R_S * .95, 2, mat=None if t else vl("soi"), thap=bool(t), canh=4, doan=dn if t else None) for t in (0, 1)), T_T, 1.1)
    paint(CAO["tabi"][0], "toi_", np.exp(-(np.maximum(kc(verts(CAO["tabi"][0]), np.vstack([deu(C, 90) for C in DUONG])) - .0026, 0) / .0036) ** 1.6)); bpy.data.objects.remove(nho_); bao("dep rom")
for k, L in THAP.items(): print("  thap %-7s %5d tam giac, %d vat" % (k, sum(tris(o) for o in L), len(L)))
print("  cao:", {k: sum(tris(o) for o in L) // 1000 for k, L in CAO.items()}); print("  cao: %d nghin tam giac" % (sum(tris(o) for L in CAO.values() for o in L) / 1000), flush=True)
CHUNG = ("ong", "do", "nut", "tabi", "de", "soi")          # nuong mot lan, soi guong sang phai


# ================================================================== 9. nuong, tach thanh vat cuoi
def xep_nhe(o, margin=.003):
    """Xep lai cac manh UV, giu mat do da dat cho tung mon."""
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=margin, rotate=True); bpy.ops.object.mode_set(mode="OBJECT"); return o


def kiem_da(objs, z0=0., z1=.985):
    """Dem diem da nhin thay duoc tu ngoai (ban 40 tia tu moi dinh da trong vung, tia nao khong vuong do hay than la lo) o moi tu the; kem diem thap nhat."""
    k = np.arange(44) + .5; ph, th = np.arccos(1 - 2 * k / 44), np.pi * (1 + 5 ** .5) * k; HU = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], 1); HU = HU[HU[:, 2] < .55]; vung = np.nonzero((P_[:, 2] > z0) & (P_[:, 2] < z1) & (np.abs(P_[:, 0]) < .26))[0]; du = []; k = 0; FA = []
    for o in objs: tn = [g.name for g in o.vertex_groups]; du.append((verts(o), doc_trong_so(o, tn), tn)); FA += [[v + k for v in p.vertices] for p in o.data.polygons]; k += len(o.data.vertices)
    FA += (_T + k).tolist()
    for the in TU_THE:
        G = giai(THE[the]); X = np.vstack([dat_the(*d, G) for d in du]); Y = dat_the(P_, _W, _TEN, G); B = BVHTree.FromPolygons(np.vstack([X, Y]).tolist(), FA); nn = np.zeros_like(Y); t = np.cross(Y[_T[:, 1]] - Y[_T[:, 0]], Y[_T[:, 2]] - Y[_T[:, 0]]); [np.add.at(nn, _T[:, j], t) for j in range(3)]; nn = nm(nn); lo_ = []
        for i in vung:
            p = Y[i] + nn[i] * .0003
            if any(B.ray_cast(Vector(p), Vector(h), 3.)[0] is None for h in HU if h @ nn[i] > .15): lo_.append(i)
        if "soi_loi" in AR and len(lo_) < 12:
            W2 = np.vstack([np.stack([w[:, tn.index(n)] if n in tn else np.zeros(len(w)) for n in _TEN], 1) for _, w, tn in du]); P2 = np.vstack([d[0] for d in du]); t = KDTree(len(P2)); [t.insert(x, j) for j, x in enumerate(P2)]; t.balance()
            for i in lo_[:5]: j = t.find(P_[i])[1]; print("      da %s %s | do %s %s" % (np.round(P_[i], 3), {n[:9]: round(float(x), 2) for n, x in zip(_TEN, _W[i]) if x > .02}, np.round(P2[j], 3), {n[:9]: round(float(x), 2) for n, x in zip(_TEN, W2[j]) if x > .02}))
        q = np.round(P_[lo_], 2); print("  %-9s da lo %3d diem; thap nhat: do %.4f, da %.4f %s" % (the, len(lo_), X[:, 2].min(), Y[:, 2].min(), "  ".join(str(x) for x in q[::max(len(q) // 6, 1)].tolist())), flush=True)


def doe(z, ben_): return np.where(np.asarray(ben_) > .5, -1., 1.) * .040 * ss(.794, .742, z)          # do tach ngang hai ong quan khi nuong, de tia nuong ong nay khong an vao ong kia


if "quan" in THAP and "la0" in THAP:
    for the in TU_THE:
        for k in ("la0", "la1", "la2"): x = [c for o in THAP[k] for c in xuyen_che(THAP["quan"][0], o, the)]; x and print("  %-9s vai xuyen %s: %d canh %s" % (the, k, len(x), x[:4]), flush=True)
KETQUA = []
if not NHANH:
    VL.xep_uv = xep_nhe; TEN = list(THAP)
    if "giu_anh" in AR: VL.bake = lambda low, H, ten, size, cage, **k: (low.data.materials.clear(), low.data.materials.append(game_material(ten)), low.data.polygons.foreach_set("material_index", [0] * len(low.data.polygons)))          # hinh khong doi, chi doi trong so: dung lai anh cu
    for L in THAP.values():
        for o in L: x = doe(verts(o)[:, 2], ben[k_quan]) if o.name == "Quan" else np.zeros(len(o.data.vertices)); a = o.data.attributes.new("doe_", "FLOAT", "POINT"); a.data.foreach_set("value", x.astype(np.float32)); deform(o, lambda P, N: P + np.outer(x, (1, 0, 0)))
    for o in CAO.get("quan", []): x = doe(verts(o)[:, 2], bn); deform(o, lambda P, N: P + np.outer(x, (1, 0, 0)))
    for i, k in enumerate(TEN):
        for o in THAP[k]: a = o.data.attributes.new("phan_", "INT", "POINT"); a.data.foreach_set("value", np.full(len(o.data.vertices), i, np.int32)); a = o.data.attributes.new("hoc_", "FLOAT", "POINT"); a.data.foreach_set("value", (HOC if o.name == "Quan" else np.zeros(len(o.data.vertices))).astype(np.float32))
    NHOM = [["quan"], ["la0", "khoa", "de"], ["la1", "luoi", "nut"], ["la2"], ["dai"], ["dinh"], ["ong"], ["do"], ["tabi"], ["soi"]]; nh = [([o for k in g for o in THAP.get(k, [])], [o for k in g for o in CAO.get(k, [])]) for g in NHOM]; lo = nuong_tach("chan", [g for g in nh if g[0]], CO, cage=.006, ao=int(arg("ao", 32))); "giu_anh" in AR or (lap_lo("chan"), mem_ao("chan", lo)); lo.data.attributes.remove(lo.data.attributes["hoc_"])
    for L in CAO.values():
        for o in L: bpy.data.objects.remove(o)
    x = np.empty(len(lo.data.vertices), np.float32); lo.data.attributes["doe_"].data.foreach_get("value", x); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); lo.data.attributes.remove(lo.data.attributes["doe_"])
    x = np.empty(len(lo.data.vertices), np.int32); lo.data.attributes["phan_"].data.foreach_get("value", x)
    def tach(ks, ten):
        ks = [TEN.index(k) for k in ks if k in TEN]
        if not ks: return None
        q = copy(lo, ten); bm = bmesh.new(); bm.from_mesh(q.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[i] for i in np.nonzero(~np.isin(x, ks))[0]], context="VERTS"); bm.to_mesh(q.data); bm.free(); q.data.attributes.remove(q.data.attributes["phan_"])
        for g in list(q.vertex_groups):
            if not any(e.group == g.index and e.weight > 0 for v in q.data.vertices for e in v.groups): q.vertex_groups.remove(g)
        return q
    ol, gl = tach(["ong", "do", "nut"], "SAM_ong_chan_l"), tach(["tabi", "de", "soi"], "SAM_giay_l"); KETQUA = [o for o in (tach(["quan"], "SAM_quan"), tach(["la0", "la1", "la2", "dinh", "dai", "khoa", "luoi"], "SAM_che_dui"), ol, lat(ol, "SAM_ong_chan_r") if ol else None, gl, lat(gl, "SAM_giay_r") if gl else None) if o]; bpy.data.objects.remove(lo); [sua_gau(o) for o in KETQUA if o.name == "SAM_quan"]; kiem_da(KETQUA)
    if not CHI: finish("chan", KETQUA, 13000)
else:
    if "kiem" in AR: L = [o for L in THAP.values() for o in L]; kiem_da(L + [lat(o, o.name + "_kr") for k in CHUNG for o in THAP.get(k, [])], z0=0. if "tabi" in THAP else .47); [bpy.data.objects.remove(o) for o in list(bpy.data.objects) if o.name.endswith("_kr")]
    for L in THAP.values():
        for o in L: o.hide_render = "thap" not in AR
    for k in CAO:
        for o in list(CAO[k]):
            o.hide_render = "thap" in AR
            if k in CHUNG: lat(o, o.name + "_r").hide_render = "thap" in AR
    if "thap" in AR: [(o.data.materials.clear(), o.data.materials.append(M.setdefault("x", Nut("xam").xong((.35, .36, .35), .7)))) for L in THAP.values() for o in L]; [lat(o, o.name + "_r") for k in CHUNG for o in THAP.get(k, [])]
bao("dung xong")


# ================================================================== 10. chup
if CHUP and "nguoi" in AR: nguoi()
CAN = dict(chan=dict(center=(0, -.02, .52), width=1.16, dir=(0, -1, .06)), chant=dict(center=(0, -.02, .52), width=1.16, dir=(-.65, -1, .15)), chant2=dict(center=(0, -.02, .52), width=1.16, dir=(.65, -1, .15)), chanb=dict(center=(0, -.02, .52), width=1.16, dir=(-1, -.1, .1)), chans=dict(center=(0, -.02, .52), width=1.16, dir=(.5, 1, .15)),
           quan=dict(center=(0, -.03, .66), width=.62, dir=(.35, -1, .05)), che=dict(center=(-.17, -.09, .69), width=.34, dir=(-1, -.75, .15), theo="thigh_r"), dai=dict(center=(.16, -.07, .69), width=.30, dir=(.8, -1, .1), theo="thigh_l"), ong=dict(center=(.145, .0, .29), width=.42, dir=(.55, -1, .1), theo="calf_l"), ongs=dict(center=(.145, .0, .29), width=.42, dir=(.5, 1, .1), theo="calf_l"), day=dict(center=(.17, -.02, .41), width=.16, dir=(.9, -.6, .1), theo="calf_l"),
           giay=dict(center=(.155, -.07, .065), width=.34, dir=(.75, -1, .7), theo="foot_l"), giayp=dict(center=(-.155, -.07, .065), width=.34, dir=(-.5, -1, 1.), theo="foot_r"), giay2=dict(center=(.150, -.05, .065), width=.36, dir=(-1, -.35, .35), theo="foot_l"), giay3=dict(center=(.150, -.04, .065), width=.34, dir=(.6, 1, .4), theo="foot_l"), tren=dict(center=(.158, -.075, .05), width=.36, dir=(0, -.15, 1), theo="foot_l"), duoi=dict(center=(.150, -.07, .03), width=.36, dir=(.2, -.4, -1), theo="foot_l"), khoeo=dict(center=(.13, 0, .50), width=.42, dir=(1, .5, .1), theo="calf_l"))
bpy.context.view_layer.update()
for c in CHUP:
    ten, the = (c.split("@") + ["goc"])[:2]; goc = ten in VIEW
    shoot("chan_%s_%s%s" % (ten, the, "_n" if NHANH else ""), ten if goc else "front", px=int(arg("px", 900)), the=the, compare=False, **({} if goc else CAN[ten]))
bao("XONG HET")
