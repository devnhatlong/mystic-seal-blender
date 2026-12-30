from bo_dung import *
"""Vu khi cua boss (ban 3): hai dao cong, dao gay cua tay l2, thiet thuan lon khac hoa van quy. Tham so: --nhanh (khong nuong), --khien (chi nuong lai khien, giu nguyen dao da luu) / --dao (mot nhom), --xem (chup lai file da luu), --chup, --anh=ten,ten."""
NHANH = "--nhanh" in sys.argv                             # chi xem hinh, khong nuong
F4 = np.float32
nm = lambda v: np.asarray(v, float) / (np.linalg.norm(v) + 1e-12)


# ================================================================== ve tren mat phang (raster): hang 0 = duoi cung, don vi met
class Mat:
    """O ve phang tu (x0, y0) den (x1, y1), res diem anh / met."""
    def __init__(s, x0, y0, x1, y1, res):
        s.x0, s.y0, s.res = x0, y0, res; s.w, s.h = int(round((x1 - x0) * res)), int(round((y1 - y0) * res)); s.x1, s.y1 = x0 + s.w / res, y0 + s.h / res
        s.x = (x0 + (np.arange(s.w, dtype=F4) + .5) / res)[None]; s.y = (y0 + (np.arange(s.h, dtype=F4) + .5) / res)[:, None]

    def zeros(s, v=0.): return np.full((s.h, s.w), v, F4)

    def win(s, x0, y0, x1, y1):
        a, b = max(int((x0 - s.x0) * s.res) - 1, 0), min(int((x1 - s.x0) * s.res) + 2, s.w); c, d = max(int((y0 - s.y0) * s.res) - 1, 0), min(int((y1 - s.y0) * s.res) + 2, s.h)
        return (slice(c, max(d, c)), slice(a, max(b, a)))

    def lay(s, A, x, y):
        """Noi suy hai chieu A tai (x, y)."""
        u = np.clip((np.asarray(x) - s.x0) * s.res - .5, 0, s.w - 1.001); v = np.clip((np.asarray(y) - s.y0) * s.res - .5, 0, s.h - 1.001); i, j = v.astype(int), u.astype(int); a, b = v - i, u - j
        return (A[i, j] * (1 - a) + A[i + 1, j] * a) * (1 - b) + (A[i, j + 1] * (1 - a) + A[i + 1, j + 1] * a) * b


def mo(A, sig):
    """Lam mo Gauss, sig tinh bang diem anh."""
    A = np.asarray(A, F4)
    for ax in (0, 1):
        r = int(min(3 * sig + 1, A.shape[ax] - 1)); k = np.exp(-.5 * (np.arange(-r, r + 1) / sig) ** 2); k /= k.sum(); n = A.shape[ax] + 2 * r; pad = [(0, 0), (0, 0)]; pad[ax] = (r, r); B = np.pad(A, pad, mode="edge")
        sh = [1, 1]; m = n + 2 * r; sh[ax] = m // 2 + 1; B = np.fft.irfft(np.fft.rfft(B, m, axis=ax) * np.fft.rfft(k, m).reshape(sh), m, axis=ax); sl = [slice(None)] * 2; sl[ax] = slice(2 * r, 2 * r + A.shape[ax]); A = B[tuple(sl)].astype(F4)
    return A


def vn(sh, cx, cy=None, seed=0):
    """Nhieu tron -1..1, o rong cx, cao cy diem anh."""
    cy = cy or cx; g = np.random.default_rng(seed); a = g.uniform(-1, 1, (int(sh[0] / cy) + 4, int(sh[1] / cx) + 4)).astype(F4)

    def w(n, c): t = np.arange(n) / c; i = t.astype(int); f = (t - i).astype(F4); return i, np.stack([-.5 * f + f * f - .5 * f ** 3, 1 - 2.5 * f * f + 1.5 * f ** 3, .5 * f + 2 * f * f - 1.5 * f ** 3, -.5 * f * f + .5 * f ** 3])
    i, u = w(sh[0], cy); j, v = w(sh[1], cx); b = sum(a[i + k] * u[k][:, None] for k in range(4)); return sum(b[:, j + k] * v[k][None] for k in range(4)) * 1.4


def fb(sh, c, octv=4, gain=.55, seed=0, ty=1.):
    r, a, s = 0, 1, 0
    for k in range(octv):
        if c / 2 ** k < 1.2: break
        r = r + a * vn(sh, c / 2 ** k, c * ty / 2 ** k, seed * 31 + k); s += a; a *= gain
    return (r / s).astype(F4)


def quet(M, P, r, n=0, thang=False):
    """Quet mot net qua cac diem P (k, 2), ban kinh r (so hoac day theo t). Tra ve cua so, q = khoang cach / ban kinh (co dau: + ben trai net), s = do dai doc net, t = 0..1."""
    P = np.asarray(P, float); n = n or max(12, len(P) * 9); C = P if thang else spline(P, n); n = len(C); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; r = np.atleast_1d(np.asarray(r, float)); R = np.maximum(np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(r)), r) if len(r) > 1 else np.full(n, r[0]), 1e-5)
    m = R.max(); W = M.win(C[:, 0].min() - m, C[:, 1].min() - m, C[:, 0].max() + m, C[:, 1].max() + m); X, Y = M.x[:, W[1]], M.y[W[0]]; sh = (Y.shape[0], X.shape[1]); q = np.full(sh, 9., F4); s = np.zeros(sh, F4)
    if not sh[0] * sh[1]: return W, q, s, s
    for i in range(n - 1):
        a, b = C[i], C[i + 1]; d = b - a; e = max(R[i], R[i + 1]); w = M.win(min(a[0], b[0]) - e, min(a[1], b[1]) - e, max(a[0], b[0]) + e, max(a[1], b[1]) + e); w = (slice(max(w[0].start - W[0].start, 0), max(w[0].stop - W[0].start, 0)), slice(max(w[1].start - W[1].start, 0), max(w[1].stop - W[1].start, 0)))
        x, y = X[:, w[1]] - a[0], Y[w[0]] - a[1]; u = np.clip((x * d[0] + y * d[1]) / (d @ d + 1e-18), 0, 1); f = np.hypot(x - u * d[0], y - u * d[1]) / (R[i] + (R[i + 1] - R[i]) * u); g = np.where(d[0] * y - d[1] * x >= 0, f, -f); Q = q[w]; k = f < np.abs(Q); Q[k] = g[k]; S = s[w]; S[k] = (L[i] + u * (L[i + 1] - L[i]))[k]
    return W, q, s, s / (L[-1] + 1e-9)


pf = lambda q, p=.5: np.clip(1 - q * q, 0, None) ** p      # mat cat tron


def smax(a, b, k): h = np.clip(k - np.abs(a - b), 0, None) / k; return np.maximum(a, b) + h * h * k * .25


# ================================================================== son: dong co, thep ro (mau tuyen tinh)
lp = lambda a, b, t: np.asarray(a, F4) * (1 - np.asarray(t, F4)[..., None]) + np.asarray(b, F4) * np.asarray(t, F4)[..., None]


def nz2(sh, res): return lambda f, o=4, s=0, ty=1.: fb(sh, res / f, o, seed=s, ty=ty)      # nhieu phang


def nz3(P): return lambda f, o=4, s=0, ty=1.: fbm(P.reshape(-1, 3), f, o, seed=s).reshape(P.shape[:2]).astype(F4)          # nhieu khoi: khong lo duong noi


def xuoc(M, k, rnd, lo, hi, day, goc=None):
    """k vet xuoc thang ngau nhien -> 0..1."""
    A = M.zeros()
    for _ in range(k):
        c = np.array((rnd.uniform(M.x0, M.x1), rnd.uniform(M.y0, M.y1))); a = rnd.uniform(0, np.pi) if goc is None else rnd.normal(*goc); l = rnd.uniform(lo, hi) / 2; d = np.array((np.cos(a), np.sin(a))) * l; e = np.array((-d[1], d[0])) * rnd.uniform(-.08, .08)
        W, q, s, t = quet(M, [c - d, c + e, c + d], [day * .3, day * rnd.uniform(.6, 1.2), day * .2], 8); A[W] = np.maximum(A[W], pf(q, 1.) * rnd.uniform(.35, 1))
    return A


def dong(nz, H, res, G, xanh=.5, seed=0, do=0.):
    """Dong vang co: G = 1 vang noi, 0 nen gi xanh. xanh: muc gi. do: am nau do."""
    n1, n2, n3 = nz(9, 4, seed), nz(38, 4, seed + 1), nz(170, 3, seed + 2); cn, cr = (H - mo(H, .0022 * res)) / .0011, (H - mo(H, .010 * res)) / .006
    mon = np.clip(ss(.15, 1.1, cn + .35 * n2) * .75 + ss(.1, 1.2, cr + .3 * n1) * .55, 0, 1) * (.35 + .65 * G); ban = np.clip(ss(.05, 1.1, -cn + .25 * n2) * .8 + ss(.0, 1.0, -cr + .25 * n1) * .75, 0, 1)
    vang = lp(lp((.165, .108, .042), (.350, .235, .088), ss(-.7, .5, n1 + .5 * n2)), (.62, .455, .200), mon * .85); vang = lp(vang, (.22, .10, .045), np.clip(do + .4 * ss(.1, .7, nz(5, 3, seed + 9)), 0, 1) * .5)
    gi = lp(lp((.050, .058, .028), (.098, .112, .052), ss(-.5, .6, n2 + .6 * n1)), (.150, .195, .115), ss(.25, .8, n1 * .6 + n3 * .7) * .5); nen = lp(gi, (.170, .122, .052), ss(.05, .75, n1 + .55 * n2) * .55)
    a = np.clip(ss(.1, .75, n1 * .7 + n2 * .6 + (xanh - .5) * 1.2) * xanh * 1.3 + ban * xanh * .8, 0, 1) * (1 - mon); a = np.clip(a * G + (1 - G) * (1 - .55 * mon), 0, 1); C = lp(np.where(G[..., None] > .5, vang, nen), gi, a * G) if xanh else vang
    C = lp(C, vang, (1 - G) * mon * .8); C = lp(C, (.020, .022, .015), ban * .86) * (1 + .22 * n3[..., None])
    Me = np.clip(.95 - .62 * a - .55 * ban, .08, 1); Ro = np.clip(.45 + .10 * n2 + .08 * n3 - .13 * mon + .27 * a + .38 * ban, .2, .95); return np.clip(C, .008, .9), Ro, Me


def mau_kho(X, Y, nz, tam, R, rnd=None, M=None, k=0):
    """Mau kho 0..1 quanh diem tam: mang loang + (neu co M) giot chay doc xuong va giot ban."""
    m = ss(.20, .30, 1. - np.hypot((X - tam[0]) / R[0], (Y - tam[1]) / R[1]) + 1.05 * nz(10, 4, 301) + .40 * nz(48, 3, 302) - .18)
    for i in range(k):
        a = np.array((rnd.normal(tam[0], R[0] * .55), rnd.normal(tam[1], R[1] * .45))); l = rnd.uniform(.08, .40); g = rnd.uniform(.0018, .0052); P = [a, a + (rnd.normal(0, .004), -l * .45), a + (rnd.normal(0, .006), -l)]; W, q, s, t = quet(M, P, [g * 1.7, g * .8, g * .6, g * 1.7], 18); m[W] = np.maximum(m[W], ss(1., .6, np.abs(q)))
        for _ in range(4): b = np.array((rnd.normal(tam[0], R[0] * .9), rnd.normal(tam[1] + R[1] * .3, R[1] * .9))); g = rnd.uniform(.0010, .0045); W, q, s, t = quet(M, [b, b + (rnd.normal(0, g), -g * rnd.uniform(.3, 3))], [g, g * .5], 6); m[W] = np.maximum(m[W], ss(1., .6, np.abs(q)))
    return np.clip(m * ss(-.95, -.35, nz(60, 3, 303) + .6 * nz(14, 3, 304)), 0, 1)


def tham_mau(C, Ro, Me, m, nz):
    n = nz(30, 3, 305); return lp(C, lp((.068, .0140, .0055), (.020, .0055, .0030), np.clip(ss(-.5, .5, n) + 1.8 * np.clip(m - mo(m, 4), 0, 1), 0, 1)), m * .94), Ro * (1 - m) + (.78 + .12 * n) * m, Me * (1 - m) + .42 * m


def thep(M, de, ds, wb, H, seed, ri=.3, mau=None, x_ri=None, de0=None, sg=1.):
    """Thep cu: de / ds = khoang cach toi canh sac / song dao (de0: nhu de, bo qua me), wb = be rong vat. ri: muc gi set, mau: (muc, x tam, do loang) mau kho, x_ri(x): them ban theo chieu dai."""
    sh = H.shape; nz = nz2(sh, M.res); n1, n2, n3 = nz(6, 3, seed), nz(45, 4, seed + 1), nz(260, 3, seed + 2); doc = fb(sh, M.res / 26, 4, seed=seed + 3, ty=.05); mai_ = fb(sh, M.res / 260, 2, seed=seed + 4, ty=9.); cn = (H - mo(H, .0016 * M.res)) / .0005; cr = (H - mo(H, .006 * M.res)) / .0016
    v = np.clip((de if de0 is None else de0) / np.maximum(wb, 1e-4), 0, 3); vat = ss(1.03, .98, v); C = lp((.085, .088, .090), (.140, .145, .148), np.clip(.5 + .5 * doc + .25 * n1, 0, 1)); C = lp(C, lp((.200, .208, .212), (.430, .440, .440), np.clip(np.clip(1 - v, 0, 1) ** .9 + .10 * n1 + .09 * doc + .10 * mai_, 0, 1)), vat)
    C = lp(C, (.50, .51, .51), np.exp(-((v - 1) / .03) ** 2) * (.55 + .4 * n2)); sang = np.maximum(ss(.0088, .0060, (de if de0 is None else de0) + .0012 * n2 + .0008 * n1), ss(.0022, .0012, de)) * sg; C = lp(C, (.78, .79, .78), sang * .95); C = lp(C, (.55, .56, .56), ss(.0040, .0016, ds + .0010 * n2) * .75); C = lp(C, (.62, .63, .63), ss(.6, 1.8, cn) * .45); C = lp(C, (.022, .022, .020), np.clip(ss(.3, 1.6, -cn) * .7 + ss(.2, 1.2, -cr) * .5, 0, 1) * (1 - .8 * sang))
    Ro = .50 + .07 * n2 + .04 * n3 - .12 * vat - .12 * sang + .1 * ss(.2, 1.2, -cr); Me = np.clip(.95 - .15 * vat - .20 * sang, 0, 1).astype(F4); ban = 0 if x_ri is None else x_ri(M.x + 0 * M.y)
    q = n1 * .55 + n2 * .50 + (ri - .5) * .9 + ban - .30 * sang - .1 * vat; am = np.clip(ss(.05, .60, q), 0, 1); r = np.clip(ss(.40, .75, q + .25 * n3) + ss(.8, 2., -cn) * .35 * am, 0, 1); C = C * (1 - .55 * am[..., None] * np.array((.78, 1, 1.12), F4)); C = lp(C, lp((.028, .013, .008), (.088, .034, .017), ss(-.2, .6, n3 + n2 * .5)), r * .85); Me = Me - .25 * am - .5 * r; Ro = Ro + .10 * am + .22 * r
    if mau:                                               # mau kho: mang loang quanh x tam, tia chay ve mui, giot ban
        k, xc, sp = mau; rnd = np.random.default_rng(seed + 5); m = .86 * ss(0, .10, k * np.exp(-((M.x - xc) / sp) ** 2) + .55 * nz(9, 3, seed + 5) + .16 * n2 - .66 - .46 * np.minimum(v, 1.6)); y0, y1 = M.y0 + .01, M.y1 - .01
        for i in range(int(34 * k)):
            a = np.array((rnd.normal(xc - sp * .3, sp * .6), rnd.uniform(y0, y1))); l = rnd.uniform(.03, .16); g = rnd.uniform(.0014, .0042); d = np.array((l, -l * rnd.uniform(.0, .45))); W, q, t, u = quet(M, [a, a + d * .5 + (0, rnd.normal(0, .003)), a + d], [g * 1.5, g * .8, g * .55, g * 1.3], 14); m[W] = np.maximum(m[W], ss(1., .75, np.abs(q)))
        for i in range(int(70 * k)): a = np.array((rnd.normal(xc, sp), rnd.uniform(y0, y1))); g = rnd.uniform(.0008, .0036); W, q, t, u = quet(M, [a, a + (g * rnd.uniform(.2, 3), 0)], [g, g * .5], 6); m[W] = np.maximum(m[W], ss(1., .7, np.abs(q)))
        m = np.clip(m * ss(-.75, -.35, n2 + .5 * n3), 0, 1); vien = np.clip(m - mo(m, .0016 * M.res), 0, 1); C = lp(C, lp((.095, .0105, .0060), (.028, .0060, .0040), np.clip(ss(-.3, .5, n2 + .5 * n1) + vien, 0, 1)), m * .92); Me = Me * (1 - .92 * m); Ro = Ro * (1 - m) + (.40 + .12 * n2) * m
    return np.clip(C * (1 + .05 * n3[..., None]), .008, .9), np.clip(Ro, .18, .95), np.clip(Me, .03, 1)


# ================================================================== luoi 3D tu mang diem + anh ve
def luoi(name, X, uv, mat=None, vong=False, lat=False, cat=()):
    """Luoi (m, n, 3) kem UV (m, n, 2). vong: cot cuoi trung cot dau (gop dinh). cat: cac hang bi cat dao UV."""
    X = np.asarray(X, float); uv = np.asarray(uv, float); m, n = X.shape[:2]; k = n - 1 if vong else n; i, j = np.mgrid[0:m - 1, 0:n - 1]; i, j = i.ravel(), j.ravel(); c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)]; c = c[::-1] if lat else c
    F = np.stack([a * k + b % k for a, b in c], 1); U_ = np.stack([uv[a, b] for a, b in c], 1)
    if len(cat): U_[..., 0] += np.searchsorted(np.asarray(cat), i, side="right")[:, None] * 7.
    me = bpy.data.meshes.new(name); me.vertices.add(m * k); me.vertices.foreach_set("co", X[:, :k].astype(F4).ravel()); me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel()); me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype=np.int32)); me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(F), bool)); me.uv_layers.new(name="UVMap").data.foreach_set("uv", U_.astype(F4).ravel())
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def don(o):
    """Bo mat suy bien (cuc, mui nhon)."""
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.dissolve_degenerate(b, dist=1e-6, edges=b.edges); b.to_mesh(o.data); b.free(); return o


def phap(P, vong, lat):
    if vong: Q = np.concatenate([P[:, -2:-1], P, P[:, 1:2]], 1); du = (Q[:, 2:] - Q[:, :-2])
    else: du = np.gradient(P, axis=1)
    N = np.cross(du, np.gradient(P, axis=0)) * (-1 if lat else 1); return N / (np.linalg.norm(N, axis=-1)[..., None] + 1e-12)


def anh(name, A): i = bpy.data.images.new(name, A.shape[1], A.shape[0], alpha=False, float_buffer=True, is_data=True); p = np.ones((*A.shape[:2], 4), F4); p[..., :3] = A if A.ndim == 3 else A[..., None]; i.pixels.foreach_set(p.ravel()); i.update(); i.pack(); return i


def chat(name, C, Ro, Me, Hd=None):
    n = Nut(name); uv = n.add("ShaderNodeTexCoord").outputs["UV"]

    def im(s, A): t = n.add("ShaderNodeTexImage", interpolation="Linear", extension="EXTEND"); t.image = anh(name + s, A); n.t.links.new(uv, t.inputs[0]); return t.outputs[0]
    s = n.add("ShaderNodeSeparateColor"); n.t.links.new(im("_rm", np.stack([Ro, Me, Ro * 0], -1)), s.inputs[0]); return n.xong(im("_c", C), s.outputs[0], s.outputs[1], im("_h", Hd * 100) if Hd is not None else None, 1., .01)


def phien(name, M, P, uvm, H, C, Ro, Me, buoc, vong=False, lat=False):
    """Manh chi tiet cao: diem goc P (m, n, 3), uvm = toa do tren o ve M; day theo phap tuyen mot khoang H (da lam mo co buoc luoi), phan con lai thanh bump."""
    Hm = mo(H, max(buoc * M.res * .5, .4)); N = phap(P, vong, lat); X = P + N * M.lay(Hm, uvm[..., 0], uvm[..., 1])[..., None]; uv = np.stack([(uvm[..., 0] - M.x0) / (M.x1 - M.x0), (uvm[..., 1] - M.y0) / (M.y1 - M.y0)], -1)
    return luoi(name, X, uv, chat(name, C, Ro, Me, H - Hm), vong, lat)


def goi_uv(o, mg=.003):
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=mg, rotate=True, scale=True, margin_method="FRACTION"); bpy.ops.object.mode_set(mode="OBJECT"); return o


# ================================================================== KHIEN: hinh vien theo ref/v3_khien.png
KT = np.array((SHIELD["w"] / 815, SHIELD["h"] / 1683)); KW, KH = SHIELD["w"] / 2, SHIELD["h"] / 2          # o ve goc: anh mat truoc phong 3 lan, truc giua x = 428, y 22 (mui gai) .. 1705 (day)
px = lambda P: (np.atleast_2d(np.asarray(P, float)) - (428, 863.5)) * KT * (1, -1)                          # diem anh -> met, goc o tam khien
guong = lambda P: [(856 - q[0], *q[1:]) for q in P]                                                         # doi xung trai phai
TREN = [(21, 232), (165, 143), (296, 93), (428, 78), (560, 93), (691, 143), (835, 232)]
PHAI = [(835, 232), (803, 350), (787, 480), (782, 640), (781, 860), (783, 1060), (797, 1230), (830, 1358)]
DAY = [(830, 1358), (765, 1448), (660, 1550), (548, 1636), (428, 1705)]
VIEN = .072                                               # be rong vanh


def deu(C, n):
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; q = np.linspace(0, s[-1], n); return np.stack([np.interp(q, s, C[:, i]) for i in range(C.shape[1])], -1)


CC = [deu(spline(px(P), 500), 601) for P in (TREN, PHAI, DAY, guong(DAY)[::-1], guong(PHAI)[::-1])]        # nam canh, di theo chieu kim dong ho
NN = [np.stack([t[:, 1], -t[:, 0]], -1) for t in (np.gradient(c, axis=0) / np.linalg.norm(np.gradient(c, axis=0), axis=1)[:, None] for c in CC)]          # huong vao trong
LC = [float(np.linalg.norm(np.diff(c, axis=0), axis=1).sum()) for c in CC]


def kc(P, e):
    """Khoang cach tu cac diem P (k, 2) toi canh e."""
    P = np.asarray(P, float); C = CC[e][::6]; r = np.full(len(P), 9.)
    for a, b in zip(C, C[1:]): d = b - a; q = P - a; u = np.clip(q @ d / (d @ d), 0, 1); q = q - u[:, None] * d; r = np.minimum(r, np.einsum("ij,ij->i", q, q))
    return np.sqrt(r)


_L = {}


def lech(e, d, m, a=0., b=1.):
    """Duong song song canh e, lui vao d, cat mong o hai goc; m diem deu, doan a..b."""
    k = (e, round(float(d), 5))
    if k not in _L:
        Q = CC[e] + NN[e] * d; o = np.ones(len(Q), bool)
        if d > 1e-4: o = np.minimum(kc(Q, (e - 1) % 5), kc(Q, (e + 1) % 5)) >= d - 1e-5
        i = np.nonzero(o)[0]; _L[k] = (Q, i[0], i[-1])
    Q, i, j = _L[k]; t = i + (j - i) * np.linspace(a, b, m); return np.stack([np.interp(t, np.arange(len(Q)), Q[:, c]) for c in (0, 1)], -1)


def nua(d):
    """Nua be rong theo cao do cua hinh vien da lui vao d."""
    Q = np.vstack([lech(0, d, 401, .5, 1), lech(1, d, 301), lech(2, d, 201)]); o = np.argsort(Q[:, 1], kind="stable"); y, x = Q[o, 1], np.maximum(Q[o, 0], 0); return (lambda v: np.interp(v, y, x)), y[0], y[-1]


def hang_y(d, n0, n1, n2):
    """Ham nua be rong va cac hang y cua tam khien it tam giac: hai hang nam dung dinh goc tren va goc duoi de khong ho voi vanh."""
    f, a, b = nua(d); y = np.linspace(a, b, 4001); x = f(y); u, v = (float(y[np.argmax(np.where(k, x, 0))]) for k in (y > .5, y < -.5)); return f, np.r_[np.linspace(a + 1e-4, v, n0)[:-1], np.linspace(v, u, n1), np.linspace(u, b - 1e-4, n2)[1:]][:, None]


def cong(x, y): return .085 * (1 - np.clip(np.abs(x) / KW, 0, 1.1) ** 2) + .035 * (1 - (y / KH) ** 2) - .085       # tam khien cong nhe


def noi(A, h, w):
    """Phong / thu mang (m, n, ...) thanh (h, w, ...), hai chieu."""
    m, n = A.shape[:2]; i, j = np.linspace(0, m - 1.0001, h), np.linspace(0, n - 1.0001, w); a, b = i.astype(int), j.astype(int); sh = (1,) * (A.ndim - 2); u, v = (i - a).reshape(-1, 1, *sh), (j - b).reshape(1, -1, *sh)
    B = A[a] * (1 - u) + A[a + 1] * u; return B[:, b] * (1 - v) + B[:, b + 1] * v


def sau_vien(M):
    """Khoang cach vao trong vien khien tren o ve M."""
    h, w = M.h // 5, M.w // 5; X, Y = np.meshgrid(np.linspace(M.x0, M.x1, w), np.linspace(M.y0, M.y1, h)); P = np.stack([X.ravel(), Y.ravel()], -1); d = np.min([kc(P, e) for e in range(5)], 0).reshape(h, w); f, y0, y1 = nua(0)
    d = np.where((np.abs(X) < f(Y)) & (Y > y0) & (Y < y1), d, -d); return noi(d, M.h, M.w).astype(F4)


def sat(nz, H, res, seed, gi=.5, sang=1.):
    """Sat den cu cua mat khien: xam nau, mep khac mon sang, ranh day ghet, loang ri."""
    n0, n1, n2, n3 = nz(2.6, 3, seed + 3), nz(7, 4, seed), nz(38, 4, seed + 1), nz(170, 3, seed + 2); cn, cr = (H - mo(H, .0026 * res)) / .0013, (H - mo(H, .012 * res)) / .007
    mep = np.clip(ss(.30, 1.2, cn + .35 * n2 + .15 * n3) * .95 + ss(.5, 1.5, cr + .3 * n1) * .35, 0, 1) * ss(-1.0, .1, n1 + .5 * n2); ban = np.clip(ss(.45, 1.6, -cn + .15 * n2) * .60 + ss(.10, .85, -cr + .15 * n1) * .80, 0, 1)
    C = lp((.056, .048, .037), (.130, .112, .084), ss(-.8, .8, n0 + .7 * n1 + .28 * n2)); C = lp(C, (.088, .090, .086), ss(.0, .9, nz(2.8, 3, seed + 6)) * .42); ri = np.clip(ss(.18, .85, nz(3.6, 4, seed + 7) + .22 * n2 + (gi - .5)) + .30 * ban, 0, 1) * (1 - mep)
    C = lp(C, lp((.075, .034, .016), (.170, .078, .032), ss(-.4, .6, n2 + .5 * n3)), ri * .40); C = lp(C, (.360, .315, .235), mep * .85); C = lp(C, (.012, .010, .008), ban * .86) * (sang * (1 + .13 * n3[..., None]))
    Me = np.clip(.82 - .45 * ri - .55 * ban + .1 * mep, .05, 1); Ro = np.clip(.50 + .11 * n2 + .08 * n3 - .14 * mep + .22 * ri + .30 * ban, .22, .95); return np.clip(C, .006, .9), Ro, Me


SK = lambda sd: lambda nz, H, res, G, xanh, seed, do: thau(nz, H, res, sd)          # nuoc thau cua phu kien khien


def thau(nz, H, res, seed):
    """Thau / sat ma vang cu cua vanh, gai: nau vang, canh mon sang, ranh den."""
    n0, n1, n2, n3 = nz(3.1, 3, seed + 3), nz(9, 4, seed), nz(38, 4, seed + 1), nz(170, 3, seed + 2); cn, cr = (H - mo(H, .0022 * res)) / .0011, (H - mo(H, .010 * res)) / .006
    mep = np.clip(ss(.45, 1.6, cn + .4 * n2) * .9 + ss(.6, 1.7, cr + .4 * n1) * .4, 0, 1); ban = np.clip(ss(.1, 1.2, -cn + .25 * n2) * .8 + ss(.1, 1.1, -cr + .25 * n1) * .8, 0, 1)
    C = lp(lp((.060, .042, .021), (.140, .100, .050), ss(-.7, .7, n1 + .5 * n2 + .4 * n0)), (.205, .152, .082), ss(-.1, .9, n0 + .6 * n2) * .5); C = lp(C, (.080, .040, .019), ss(.0, .75, nz(5, 3, seed + 9) + .3 * n2) * .60); C = lp(C, (.042, .043, .028), ss(.1, .9, nz(6, 3, seed + 10) + .4 * n2) * .50); C = lp(C, (.60, .485, .29), mep * .85); C = lp(C, (.014, .012, .008), ban * .92) * (1 + .22 * n3[..., None])
    return np.clip(C, .006, .9), np.clip(.45 + .10 * n2 + .08 * n3 - .14 * mep + .32 * ban, .22, .95), np.clip(.95 - .55 * ban - .15 * (1 - mep), .05, 1)


# ================================================================== KHIEN: hoa van khac
def hoa_van(M):
    """Tra ve do cao H (am = khac xuong), mat na net khac K, vet chem do V. Toa do net lay tu anh thiet ke."""
    H = M.zeros(); K = M.zeros(); V = M.zeros()

    def khac(P, r, d=.0068, thang=False, n=0, met=False):
        P = np.asarray(P, float) if met else px(P); r = np.atleast_1d(np.asarray(r, float)); r = r * 1.18; W, q, s, t = quet(M, P, r, n, thang); a = np.abs(q); rr = np.interp(t, np.linspace(0, 1, len(r)), r) / .0088 if len(r) > 1 else np.full_like(t, r[0] / .0088)
        k = ss(1., .30, a).astype(F4); H[W] = np.minimum(H[W], -d * k * np.clip(rr, .12, 1.25) ** .8); K[W] = np.maximum(K[W], ss(1.0, .55, a) * np.clip(rr * 2, 0, 1))
    B = .0078; nhon = lambda P, r=B: khac(P, [.0012, r * .8, r, r * .75, .0010]); thang = lambda P, r=B: khac(P, r, thang=True); vut = lambda P, r=B: khac(P, [r * .85, r, r * .6, .0010])       # nhon hai dau / deu / vuot nhon mot dau

    # dai vien: hai duong, rang cua tam giac, tam giac con ben trong
    D1, D2 = .107, .188
    for e in range(5):
        for d in (D1, D2):
            Q = lech(e, d, 300)
            if e == 0 and d == D2:
                for s in (-1, 1): khac(Q[Q[:, 0] * s > .066], .0060, .0060, True, met=True)
            elif e in (2, 3) and d == D2: khac(Q[np.abs(Q[:, 0]) > .066], .0060, .0060, True, met=True)
            else: khac(Q, .0060 if d == D2 else .0052, .0058, True, met=True)
    khac([(384, 214), (428, 264), (472, 214)], .0068, thang=True); khac([(384, 1548), (428, 1480), (472, 1548)], .0068, thang=True)          # mui V giua tren va duoi

    def rang(e, a, b, n):
        o, i = lech(e, D1 + .010, 2 * n + 1, a, b), lech(e, D2 - .010, 2 * n + 1, a, b); Z = np.empty((2 * n + 1, 2)); Z[::2] = o[::2]; Z[1::2] = i[1::2]; khac(Z, .0056, .0060, True, met=True)
        for j in range(n): T = np.array([o[2 * j], o[2 * j + 2], i[2 * j + 1]]); c = T.mean(0) - (T[2] - T[:2].mean(0)) * .06; q = c + (T - c) * .36; khac(np.vstack([q, q[:1]]), .0042, .0052, True, met=True)
        for j in range(n - 1): T = np.array([i[2 * j + 1], i[2 * j + 3], o[2 * j + 2]]); c = T.mean(0) - (T[2] - T[:2].mean(0)) * .06; q = c + (T - c) * .24; khac(np.vstack([q, q[:1]]), .0034, .0040, True, met=True)
    rang(0, .02, .435, 8); rang(0, .565, .98, 8); rang(2, .03, .86, 7); rang(3, .14, .97, 7)
    for e, f in ((1, lambda t: t), (4, lambda t: 1 - t)): rang(e, *sorted((f(.02), f(.415))), 9); rang(e, *sorted((f(.60), f(.98))), 9)
    for g in (lambda P: P, guong):                        # giua hai canh ben: sao nhon va moc xoan
        thang(g([(712, 800), (664, 843), (712, 886)]), .0062); khac(g([(716, 843), (690, 832), (668, 843), (690, 854), (716, 843)]), .0050, .0055); vut(g([(672, 792), (668, 768), (684, 752), (700, 762), (694, 776), (686, 770)]), .0052); vut(g([(700, 800), (712, 782), (716, 758)]), .0048); vut(g([(672, 896), (668, 918), (684, 934), (700, 924), (694, 910)]), .0052); vut(g([(700, 886), (712, 906), (716, 930)]), .0048)

    # sao sau canh long vao vong gai, con mat
    vong = lambda r, n=65: [(430 + r * math.cos(a), 841 + r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, n)]
    khac(vong(153), .0074, thang=True)
    for g in (lambda P: P, lambda P: [(860 - q[0], q[1]) for q in P]):
        thang(g([(430, 606), (246, 966)]), .0086); vut(g([(246, 966), (330, 938), (400, 912)]), .0084); thang(g([(430, 1082), (245, 719)]), .0086); vut(g([(245, 719), (330, 748), (398, 771)]), .0084)
        for P in ([(362, 706), (346, 692), (334, 668)], [(276, 843), (254, 838), (230, 842)], [(362, 976), (346, 1000), (336, 1030)]): vut(g(P), .0080)
    khac([(328, 843), (380, 802), (430, 788), (480, 802), (532, 843), (480, 882), (430, 896), (380, 882), (328, 843)], .0080, n=80); khac(vong(37), .0074, thang=True); khac(vong(22), .0052, .0050, True)

    # chu tren va duoi truc giua
    vut([(430, 474), (430, 440), (430, 386)], .0078)
    for g in (lambda P: P, lambda P: [(860 - x, y) for x, y in P]):
        khac(g([(394, 449), (464, 507), (396, 568)]), [.0030, .0080, .0082, .0080, .0024], thang=True); khac(g([(430, 1120), (461, 1151), (398, 1216)]), [.0070, .0080, .0080, .0074], thang=True); vut(g([(398, 1216), (416, 1238), (430, 1274)]), .0076); vut(g([(414, 1200), (396, 1198), (384, 1206)]), .0050)

    # canh gai trai / phai / duoi phai
    nhon([(238, 664), (258, 606), (300, 562), (330, 540), (346, 488)], .0084)
    for a, b in (((230, 578), (276, 630)), ((250, 543), (306, 598)), ((298, 560), (352, 588)), ((300, 494), (346, 546))): nhon([a, ((a[0] + b[0]) / 2 + 3, (a[1] + b[1]) / 2 - 3), b], .0076)
    nhon([(513, 473), (522, 520), (545, 552), (596, 590), (625, 668)], .0084)
    for a, b in (((506, 572), (554, 543)), ((556, 594), (602, 543)), ((586, 614), (634, 570))): nhon([a, ((a[0] + b[0]) / 2 - 3, (a[1] + b[1]) / 2 - 3), b], .0076)
    nhon([(514, 1214), (524, 1168), (556, 1128), (604, 1076), (652, 1018)], .0084)
    for a, b in (((506, 1106), (546, 1152)), ((533, 1084), (580, 1130)), ((556, 1062), (608, 1098)), ((500, 1166), (540, 1160))): nhon([a, ((a[0] + b[0]) / 2 + 3, (a[1] + b[1]) / 2 - 2), b], .0074)

    # xoan oc goc duoi trai
    th = np.linspace(0, 1.72 * 2 * math.pi, 40); r = 5 + 41 * (th / th[-1]) ** .85; khac([(296 + p * math.cos(-a - .6), 1122 + p * math.sin(-a - .6)) for p, a in zip(r, th)], [.0060, .0080, .0084, .0080, .0014]); vut([(336, 1122), (352, 1114), (372, 1106)], .0076); vut([(326, 1160), (340, 1180), (356, 1202)], .0076)

    # moc goc
    for g in (lambda P: P, guong):
        nhon(g([(240, 468), (230, 402), (217, 332)]), .0080); khac(g([(217, 332), (290, 303), (352, 277)]), .0076, thang=True); vut(g([(352, 277), (366, 318), (391, 348)]), .0084); nhon(g([(293, 338), (258, 378), (240, 428)]), .0080); nhon(g([(212, 373), (246, 388), (284, 420)]), .0074); nhon(g([(303, 272), (318, 296), (322, 322)]), .0070); nhon(g([(272, 283), (284, 306), (298, 330)]), .0060)
        nhon(g([(234, 1212), (226, 1270), (217, 1338)]), .0080); khac(g([(217, 1338), (290, 1396), (357, 1444)]), .0076, thang=True); vut(g([(357, 1444), (366, 1412), (377, 1378)]), .0084); nhon(g([(236, 1216), (256, 1296), (296, 1348)]), .0078); nhon(g([(306, 1370), (304, 1392), (294, 1420)]), .0070)

    # vet xuoc lon va vet chem do mau
    for P, r, d in (([(214, 1018), (240, 1044), (268, 1066)], .0060, .0040), ([(346, 432), (330, 440), (358, 446)], .0055, .0035), ([(552, 430), (532, 440), (528, 458)], .0055, .0035), ([(180, 280), (206, 292), (232, 306)], .0040, .0030), ([(300, 1300), (330, 1312), (352, 1330)], .0036, .0026), ([(560, 690), (600, 704), (640, 726)], .0036, .0026), ([(390, 330), (410, 356), (440, 370)], .0032, .0024)): khac(P, [.0008, r, r * .7, .0008], d)
    G = [(398, 1342), (450, 1306), (520, 1262), (575, 1212), (636, 1156)]; khac(G, [.0010, .0085, .0165, .0125, .0010], .0115); W, q, s, t = quet(M, px(G), [.002, .013, .024, .018, .002]); V[W] = np.maximum(V[W], ss(1., .75, np.abs(q)))
    return H, K, V


LOM = ((.20, .62, .070, .0040), (-.19, -.36, .080, .0045), (.17, -.12, .060, .0036), (-.24, .22, .055, .0036), (.02, .93, .060, .0034), (-.05, -.93, .060, .0040), (.27, -.62, .06, .0040))         # vet mop: (x, y, ban kinh, sau)


def khien():
    """Tra ve cac nhom [(cao, thap, ti le khi nuong)] trong toa do rieng cua khien: x ngang, y len, z ra truoc. Moi nhom bay rieng luc nuong de manh nay khong an vao manh kia."""
    M = Mat(-KW, -KH, KW, KH, 700 if NHANH else 1250); de = sau_vien(M); sh = de.shape; X, Y = M.x + 0 * M.y, M.y + 0 * M.x; nz = nz2(sh, M.res); rnd = np.random.default_rng(3); E, K, V = hoa_van(M)
    H = .0030 * np.minimum(nz(6, 2, 40) + .15, 0) - .0006 * ss(.25, .8, nz(26, 2, 41)) + .0012 * nz(3, 2, 44)
    for x, y, r, d in LOM: W = M.win(x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r); q = np.hypot(X[W] - x, (Y[W] - y) * 1.25) / r * (1 + .25 * nz(11, 2, 43)[W]); H[W] += (d * (-np.exp(-q ** 2.6) + .16 * np.exp(-((q - 1.15) / .22) ** 2))).astype(F4)
    bo = np.clip(mo(K, .0050 * M.res) * 2.2, 0, 1) * (1 - K); H = H + .0011 * bo * ss(-.6, .5, nz(30, 2, 45)); H = H + mo(E * (1 + .16 * nz(24, 3, 46)), .9)                      # bavia hai ben net khac
    xx = xuoc(M, 210, rnd, .03, .20, .0011); ro = ss(.35, .75, nz(110, 3, 42)); H = (H - .0006 * xx - .0004 * ro).astype(F4)
    C, Ro, Me = sat(nz, H, M.res, 11, .30, 1.8); C = np.minimum(lp(C, C.mean(-1, keepdims=True) * np.array((1.08, 1.0, .88)), .45), .42); vk = np.clip(mo(K, .0020 * M.res) - K, 0, 1); C = lp(C, (.46, .385, .27), np.clip(vk * 3.6, 0, 1) * ss(-1.0, .10, nz(16, 3, 47)) * .90); Ks = ss(.25, .85, K); C = lp(C, (.0085, .0068, .0052), Ks * .90); Ro = Ro + .2 * Ks; Me = Me * (1 - .7 * Ks); C = lp(C, (.33, .31, .27), xx * .32); C = lp(C, (.010, .009, .007), ss(VIEN + .036, VIEN - .004, de) * .82)
    m = np.clip(mau_kho(X, Y, nz, (.150, -.600), (.17, .15), np.random.default_rng(8), M, 24) * .9, 0, 1); m2 = mau_kho(X, Y, nz2(sh, M.res * .83), (.25, .54), (.045, .06), np.random.default_rng(5), M, 3) * .7; m3 = mau_kho(X, Y, nz2(sh, M.res * .9), (-.235, .56), (.035, .07), np.random.default_rng(6), M, 3) * .65; m = np.maximum(np.maximum(m, m2), m3); C, Ro, Me = tham_mau(C, Ro, Me, m, nz)
    vt = V * ss(-.9, -.2, nz(40, 3, 48)); C = lp(C, lp((.140, .012, .008), (.045, .006, .004), ss(-.4, .5, nz(60, 3, 49))), vt * .92); Ro = Ro * (1 - vt) + .34 * vt; Me = Me * (1 - vt)
    f, y0, y1 = nua(.046); b = .0036 if NHANH else .0020; m_, n = int((y1 - y0) / b), int(KW * 2 / b); y = np.linspace(y0 + 1e-4, y1 - 1e-4, m_)[:, None] + np.zeros((1, n)); x = np.linspace(-1, 1, n)[None] * f(y); Hm = mo(H, b * M.res * .85)
    ta = [luoi("ck_truoc", np.stack([x, y, cong(x, y) + M.lay(Hm, x, y)], -1), np.stack([(x + KW) / 2 / KW, (y + KH) / 2 / KH], -1), chat("ck_truoc", C, Ro, Me, np.clip(H - Hm, -.0016, .0016)))]
    f2, y = hang_y(.050, 6, 13, 7); x = np.linspace(-1, 1, 13)[None] * f2(y); y = y + 0 * x; tb = [don(luoi("t_truoc", np.stack([x, y, cong(x, y)], -1), np.stack([x, y], -1)))]
    zs = lambda x, y: cong(x, y) - .026                   # mat tam sau
    return [(ta, tb, 1.), vanh_khien(rnd), gai_khien(), lung_khien(zs, rnd), tay_cam(zs), day_thung(zs)]


# ------------------------------------------------------------------ vanh
MCN = np.array([(0, -.036), (0, .010), (.012, .027), (.057, .027), (VIEN, .010), (VIEN, -.034), (.060, -.048), (.012, -.048)])          # mat cat vanh: (lui vao, cao)
CHIPV = {0: ((.13, .016, .012), (.31, .012, .009), (.655, .020, .013), (.80, .010, .010)), 1: ((.14, .012, .011), (.47, .016, .013), (.78, .012, .010)), 2: ((.30, .016, .013), (.62, .012, .010)), 3: ((.42, .014, .012), (.80, .018, .012)), 4: ((.18, .014, .011), (.42, .011, .009), (.74, .016, .013))}        # me canh: canh -> (vi tri 0..1, nua rong, sau)


def vanh_canh(e, t, D):
    """Diem vanh cua canh e tai cac vi tri t (0..1) cho cac diem mat cat D (n, 2)."""
    P = np.empty((len(t), len(D), 3)); t = np.asarray(t)
    for j, (d, z) in enumerate(D):
        q = lech(e, max(d, 0), 1201); Q = np.stack([np.interp(t * 1200, np.arange(1201), q[:, c]) for c in (0, 1)], -1); n = np.stack([np.interp(t * 600, np.arange(601), NN[e][:, c]) for c in (0, 1)], -1); u = np.zeros(len(t))
        for v, w, s in CHIPV[e]: u = np.maximum(u, s * np.clip(1 - np.abs((t - v) * LC[e]) / w, 0, 1))
        k = ss(.020, .004, d); P[:, j, :2] = Q + n * (u * k)[:, None]; P[:, j, 2] = z - np.sign(z + .01) * u * .35 * k + cong(Q[:, 0], Q[:, 1])
    a, b = P[0] - P[1], P[-1] - P[-2]; k = np.minimum(.0035, np.maximum(np.asarray(D)[:, 0], 0) * .12)[:, None]; P[0] += a / np.linalg.norm(a, axis=1)[:, None] * k; P[-1] += b / np.linalg.norm(b, axis=1)[:, None] * k; return P          # hai dau an vao nhau o goc, khong ho khe


def vanh_khien(rnd):
    cao, thap = [], []; D = np.vstack([MCN, MCN[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]; nc = 88; g = np.linspace(0, s[-1], nc + 1); Dd = np.stack([np.interp(g, s, D[:, i]) for i in (0, 1)], -1); k = np.exp(-.5 * (np.arange(-3, 4) / 1.) ** 2); k /= k.sum(); Dd = np.stack([np.convolve(np.r_[Dd[-4:-1, i], Dd[:, i], Dd[1:4, i]], k, "valid") for i in (0, 1)], -1); Dd[-1] = Dd[0]
    bk = (s[6] + s[7]) / 2                                # giua mat sau tren chu vi mat cat
    for e in range(5):
        L = LC[e]; m = int(L / (.006 if NHANH else .0035)); t = np.linspace(0, 1, m); P = vanh_canh(e, t, Dd); M = Mat(0, 0, s[-1], L, 600 if NHANH else 1100); ph = noi(P, M.h, M.w); nz = nz3(ph); X, Y = M.x + 0 * M.y, M.y + 0 * M.x; xv = xuoc(M, int(90 * L), rnd, .01, .08, .0011)
        H = .0016 * np.minimum(nz(9, 2, 50) + .1, 0) - .0010 * ss(.2, .7, nz(60, 2, 51)) - .0007 * xv
        for _ in range(int(9 * L)):                       # vet mop va vet nut
            x, y, r = rnd.uniform(s[1], s[4]), rnd.uniform(0, L), rnd.uniform(.006, .017); W = M.win(x - 2 * r, y - 2 * r, x + 2 * r, y + 2 * r); H[W] -= (rnd.uniform(.0015, .0040) * np.exp(-(np.hypot(X[W] - x, (Y[W] - y) * rnd.uniform(.6, 1.4)) / r) ** 2.4)).astype(F4)
        for _ in range(int(5 * L)): x, y = rnd.uniform(s[1], s[4]), rnd.uniform(.02, L - .02); W, q, _s, _t = quet(M, [(x, y), (x + rnd.normal(0, .012), y + rnd.normal(0, .012)), (x + rnd.normal(0, .026), y + rnd.normal(0, .020))], [.0003, .0019, .0003], 14); H[W] -= (.0030 * pf(q, 1)).astype(F4)
        for v in {0: (.13, .5, .87), 1: (.045, .955), 2: (.42,), 3: (.58,), 4: (.045, .955)}[e]: W = M.win(bk - .02, v * L - .02, bk + .02, v * L + .02); q = np.hypot(X[W] - bk, Y[W] - v * L) / .0125; H[W] += (.0075 * pf(q, .5) - .0012 * np.exp(-((q - 1.12) / .15) ** 2)).astype(F4)
        C, Ro, Me = thau(nz, H, M.res, 21 + e); C = lp(C, (.60, .48, .28), np.clip(sum(np.exp(-((X - v) / .0035) ** 2) for v in s[1:5]) * ss(-.5, .4, nz(24, 3, 52)) * .75 + xv * .45, 0, 1)); C = lp(C, (.012, .010, .008), np.clip(ss(s[4] - .001, s[4] + .008, X) * ss(s[5] + .02, s[5], X), 0, 1) * .75)
        mm = np.maximum.reduce([mau_kho(ph[..., 0], ph[..., 1], nz, c, r) for c, r in (((.21, 1.12), (.035, .05)), ((.515, .22), (.05, .17)), ((.50, -.36), (.05, .22)), ((.30, -1.05), (.08, .09)), ((-.42, -.95), (.05, .05)))]); C, Ro, Me = tham_mau(C, Ro, Me, mm * .85, nz)
        uvm = np.stack([np.repeat(g[None], m, 0), np.repeat(t[:, None] * L, nc + 1, 1)], -1); cao.append(phien("ck_vanh%d" % e, M, P, uvm, H, C, Ro, Me, .004, True))
        them = [v + u * w / L for v, w, _ in CHIPV[e] for u in (-1.02, 0, 1.02)]; k = np.sort(np.r_[[v for v in np.linspace(0, 1, {0: 17, 1: 15, 2: 9, 3: 9, 4: 15}[e]) if min(abs(v - q) for q in them) > .012 or v in (0., 1.)], them]); Dl = MCN + np.sign(MCN - (VIEN / 2, -.010)) * .0007; Dl = np.vstack([Dl, Dl[:1]]); Dl[:, 0] = np.maximum(Dl[:, 0], 0)
        thap.append(luoi("t_vanh%d" % e, vanh_canh(e, k, Dl), np.stack([np.repeat(s[None], len(k), 0), np.repeat(k[:, None] * L, 9, 1)], -1) * .78, vong=True))
    return cao, thap, 1.


# ------------------------------------------------------------------ gai va dinh
def gai(cao, thap, ten, O, I, w, seed, kieu="gai"):
    """Gai bon canh: O mui ngoai, I mui trong (diem anh), w nua be rong lon nhat. kieu 'de': chi la mieng de nhon chia vao trong."""
    O, I = px(O)[0], px(I)[0]; ax = I - O; L = np.linalg.norm(ax); ax /= L; n = np.array((-ax[1], ax[0])); k = 90; t = np.linspace(0, 1, k)
    if kieu == "gai": kz = ((0, .33, .56, .80, 1), (-.010, .024, .060, .040, .0035), (-.010, -.040, -.050, -.012, -.010), (-.010, -.006, .014, .012, -.002)); fw = lambda t: np.where(t < .58, (t / .58) ** 1.25, np.clip((1 - t) / .42, 0, 1) ** 1.12)
    else: kz = ((0, .25, .50, .75, 1), (.0275, .050, .054, .036, .0035), (.010, .008, .004, -.006, -.010), (.018, .018, .015, .010, -.002)); fw = lambda t: np.interp(t, (0, .30, .34, 1), (.62, 1, .98, 0)) ** 1.05

    def vo(t, na):
        a = np.linspace(0, 2 * np.pi, na + 1); c, s = np.cos(a), np.sin(a); c, s = np.sign(c) * np.abs(c) ** 1.62, np.sign(s) * np.abs(s) ** 1.62; Q = O + ax * (t * L)[:, None]; zf, zb, zm = (np.interp(t, kz[0], z) for z in kz[1:]); xy = Q[:, None] + n * (w * fw(t))[:, None, None] * c[None, :, None]
        return np.concatenate([xy, (cong(xy[..., 0], xy[..., 1]) + zm[:, None] + np.where(s > 0, s * (zf - zm)[:, None], s * (zm - zb)[:, None]))[..., None]], -1)
    P = vo(t, 64); r = w * .85; C = 2 * np.pi * r; M = Mat(0, 0, C, L, 700 if NHANH else 1700); nz = nz3(noi(P, M.h, M.w)); a = M.x / r + 0 * M.y; rnd = np.random.default_rng(seed); xv = xuoc(M, int(500 * L), rnd, .008, .05, .0008); H = (.0014 * np.minimum(nz(16, 2, seed) + .1, 0) - .0009 * ss(.2, .7, nz(70, 2, seed + 1)) - .0006 * xv).astype(F4)
    Cc, Ro, Me = thau(nz, H, M.res, seed + 40); song = np.exp(-(np.abs(np.mod(a + np.pi / 4, np.pi / 2) - np.pi / 4) / .13) ** 2); Cc = lp(Cc, (.66, .55, .35), np.clip(song * ss(-.6, .3, nz(28, 3, seed + 2)) * .85 + xv * .4 + .5 * ss(.24, .0, M.y / L) * (kieu == "gai"), 0, 1))
    if seed % 3 == 0: Cc, Ro, Me = tham_mau(Cc, Ro, Me, ss(.30, .55, nz(14, 3, seed + 5) + .5 * ss(.6, .1, M.y / L)) * .8, nz)
    b = np.linspace(0, 1, 65); cao.append(phien("c_" + ten, M, P, np.stack([np.repeat(b[None] * C, k, 0), np.repeat(t[:, None] * L, 65, 1)], -1), H, Cc, Ro, Me, .003, True)); tr = np.array((0, .18, .36, .56, .78, 1.) if kieu == "gai" else (0, .30, .52, .76, 1.)); nt = 8; thap.append(don(luoi("t_" + ten, vo(tr, nt), np.stack([np.repeat(np.linspace(0, C, nt + 1)[None], len(tr), 0), np.repeat(tr[:, None] * L, nt + 1, 1)], -1) * .95, vong=True)))


def dinh_tan(cao, thap, ten, p, z, r, seed, sau=False, dep=.85):
    """Dinh tan chom cau tai p (met), day o cao do z tren mat khien."""
    x, y = p; e = 1e-3; n = np.array((-(cong(x + e, y) - cong(x - e, y)) / 2 / e, -(cong(x, y + e) - cong(x, y - e)) / 2 / e, 1.)) * (-1 if sau else 1); D = ma((x, y, float(cong(x, y)) + z), n, (1, 0, 0)); c, t = [], []
    tien(c, t, ten, [(r * 1.02, -.006), (r, r * .28), (r * .80, r * .62 * dep), (r * .45, r * .90 * dep), (.0003, r * dep)], 26, 48, 8, [0, 1, 2, 4], lambda a, q, h, nz: (-.0008 * ss(.2, .7, nz(70, 3, seed)) + .0010 * np.minimum(nz(40, 2, seed + 1), 0), .4), seed, .8, son=SK(seed + 60)); cao += [doi(o, D) for o in c]; thap += [doi(o, D) for o in t]


def gai_khien():
    cao, thap = [], []; gai(cao, thap, "gai0", (428, 22), (428, 206), .056, 60); dinh_tan(cao, thap, "dg0", px((428, 117))[0], .050, .0190, 160)
    for s, g in ((0, lambda P: P), (1, lambda P: (856 - P[0], P[1]))):
        gai(cao, thap, "gai1%d" % s, g((160, 84)), g((227, 220)), .051, 63 + s); dinh_tan(cao, thap, "dg1%d" % s, px(g((192, 148)))[0], .047, .0175, 163 + s)
        for i, y in enumerate((490, 703, 993)): gai(cao, thap, "gai%d%d" % (2 + i, s), g((797 + 2 * (i > 0), y)), g((748, y + (0, 2, 0)[i])), .023, 66 + 2 * i + s); dinh_tan(cao, thap, "dg%d%d" % (2 + i, s), px(g((766, y)))[0], .044, .0115, 166 + 2 * i + s)
        gai(cao, thap, "de0%d" % s, g((640, 1552)), g((604, 1476)), .058, 75 + s, "de"); dinh_tan(cao, thap, "dd0%d" % s, px(g((634, 1522)))[0], .044, .0165, 175 + s)
        for i, q in enumerate(((803, 242), (797, 1350))): dinh_tan(cao, thap, "dv%d%d" % (i, s), px(g(q))[0], .024, .0195, 180 + 2 * i + s)
    gai(cao, thap, "de1", (428, 1698), (428, 1566), .052, 78, "de"); dinh_tan(cao, thap, "dd1", px((428, 1660))[0], .042, .0170, 178); return cao, thap, 1.6


# ------------------------------------------------------------------ mat sau
DOC, NGANG_, BN = (-.190, .190), (.632, .050, -.590), .049        # nep sat: x cac nep doc, y cac nep ngang, nua be rong


def lung_khien(zs, rnd):
    M = Mat(-KW, -KH, KW, KH, 450 if NHANH else 850); X, Y = M.x + 0 * M.y, M.y + 0 * M.x; sh = X.shape; nz = nz2(sh, M.res); de = sau_vien(M); xs = xuoc(M, 170, rnd, .03, .22, .0014)
    H = .0042 * np.minimum(nz(6, 2, 60) + .2, 0) + .0014 * nz(3, 2, 61) - .0012 * ss(.3, .8, nz(55, 3, 62)); nep = M.zeros(); chay = M.zeros(); V = M.zeros(); T = []
    for x in DOC: q = ss(BN, BN - .004, np.abs(X - x + .003 * nz(7, 2, 63))); H = H * (1 - .5 * q) + .010 * q; nep = np.maximum(nep, q); T += [(x, 1.02), (x, -.955)] + [(x, y) for y in (NGANG_[0], NGANG_[2])]
    for y in NGANG_: q = ss(BN, BN - .004, np.abs(Y - y + .003 * nz(7, 2, 64))); H = np.where(q > .02, .010 * (nep > .5) + (.0115 + .0015 * nz(9, 2, 65)) * q + H * (1 - q), H); nep = np.maximum(nep, q); T += [(x, y) for x in (-.375, .375, 0)]
    for x, y in T: W = M.win(x - .03, y - .03, x + .03, y + .03); e = np.hypot(X[W] - x, Y[W] - y) / .0145; H[W] += (.0085 * pf(e, .5) - .0012 * np.exp(-((e - 1.12) / .16) ** 2)).astype(F4); V[W] = np.maximum(V[W], ss(1.04, .92, e)); W = M.win(x - .02, y - .17, x + .02, y); chay[W] = np.maximum(chay[W], np.exp(-((X[W] - x) / .007) ** 2) * np.exp((Y[W] - y) / .06))
    b = M.zeros()
    for P, r, d, k in (([(-.02, .76), (.04, .81), (.085, .86)], .010, .009, 0), ([(-.10, .87), (-.075, .92), (-.06, .96)], .006, .005, .8), ([(.04, .31), (.0, .37), (-.09, .48)], .016, .010, 1), ([(-.40, .80), (-.37, .84), (-.33, .90)], .007, .006, .7), ([(.10, -.47), (.03, -.40), (-.04, -.33)], .008, .007, 0), ([(.10, -.93), (.0, -.84), (-.12, -.71)], .013, .011, 0), ([(.36, -.42), (.32, -.38), (.30, -.36)], .006, .005, 0)): P = [(-x, y) for x, y in P]; W, q, s, t = quet(M, P, [.0008, r, r * .8, .0008], 30); H[W] -= (d * pf(q, 1)).astype(F4); W, q, s, t = quet(M, P, [.002, r * 2.2, r * 1.8, .002], 30); b[W] = np.maximum(b[W], ss(1, .5, np.abs(q)) * k)
    H = (H - .0007 * xs).astype(F4); C, Ro, Me = sat(nz, H, M.res, 63, .52, .92); C = lp(C * (.80 + .15 * nep)[..., None], (.105, .108, .108), nep * ss(-.6, .5, nz(9, 3, 74)) * .55); Cd, Rd, Ed = thau(nz, H, M.res, 71); C, Ro, Me = lp(C, Cd, V), Ro * (1 - V) + Rd * V, Me * (1 - V) + Ed * V; C = lp(C, (.150, .062, .026), np.clip(chay * ss(-.3, .5, nz(28, 3, 68)) * .50 + ss(.35, .95, nz(4.2, 4, 72)) * .42 * (1 - .8 * nep), 0, 1)); C = lp(C, (.34, .32, .29), xs * .35); C = lp(C, (.090, .012, .008), b * ss(-.7, .2, nz(26, 3, 73)) * .8); C = lp(C, (.010, .009, .007), ss(VIEN + .030, VIEN - .004, de) * .8)
    f, y0, y1 = nua(.046); b_ = .006 if NHANH else .0032; m, n = int((y1 - y0) / b_), int(KW * 2 / b_); y = np.linspace(y0 + 1e-4, y1 - 1e-4, m)[:, None] + np.zeros((1, n)); x = np.linspace(-1, 1, n)[None] * f(y); cao = [phien("ck_sau", M, np.stack([x, y, zs(x, y)], -1), np.stack([x, y], -1), H, C, Ro, Me, b_, lat=True)]
    f2, y = hang_y(.050, 6, 9, 6); x = np.linspace(-1, 1, 9)[None] * f2(y); y = y + 0 * x; thap = [don(luoi("t_sau", np.stack([x, y, zs(x, y)], -1), np.stack([x, y], -1) * .52, lat=True))]

    def nep_(ten, A, B, k, z):                            # nep: mat tren + hai thanh ben
        A, B = np.array(A), np.array(B); t = np.linspace(0, 1, k)[:, None]; Q = A + (B - A) * t; L = np.linalg.norm(B - A); d = (B - A) / L; n = np.array((-d[1], d[0])); R = [(-BN - .0005, 0), (-BN + .002, z), (BN - .002, z), (BN + .0005, 0)]; P = np.stack([np.c_[Q + n * u, zs(*(Q + n * u).T) - h] for u, h in R], 1); uv = np.stack([np.stack([0 * t[:, 0] + v, t[:, 0] * L], -1) for v in (0, .012, .012 + 2 * BN, .024 + 2 * BN)], 1); thap.append(luoi(ten, P, uv * .52))
    for i, x in enumerate(DOC): nep_("t_doc%d" % i, (x, 1.100), (x, -1.065), 13, .0102)
    for i, y in enumerate(NGANG_): h = float(nua(.060)[0](y)); nep_("t_ngang%d" % i, (-h, y), (h, y), 11, .0118)
    return cao, thap, 1.


def de_vuong(cao, thap, ten, p, zs, w, h, seed, lui=.0115):
    """Mieng de thau vuong bat vao nep sat, hai dinh. w nua ngang, h nua cao, lui: cao hon tam sau bao nhieu."""
    x, y = p; z = float(zs(x, y)) - lui; e = 1e-3; n = np.array(((zs(x + e, y) - zs(x - e, y)) / 2 / e, (zs(x, y + e) - zs(x, y - e)) / 2 / e, -1.)); D = ma((x, y, z), n, (0, 1, 0)); bo = lambda a: np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .22, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .22], -1); a = np.linspace(0, 2 * np.pi, 129)
    pr = np.array([(1., -.004), (1., .0065), (.955, .0092), (.5, .0095), (.001, .0096)]); pr = np.stack([np.interp(np.linspace(0, 4, 60), range(5), pr[:, i]) for i in (0, 1)], -1); R = max(w, h); P = np.stack([np.repeat(pr[:, 1:], 129, 1), pr[:, :1] * h * bo(a)[None, :, 0], pr[:, :1] * w * bo(a)[None, :, 1]], -1)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pr * (R, 1), axis=0), axis=1))]; M = Mat(0, 0, 2 * np.pi * R * .8, s[-1], 700 if NHANH else 1500); ph = noi(P, M.h, M.w); nz = nz3(ph); H = (-.0009 * ss(.2, .7, nz(60, 3, seed)) + .0012 * np.minimum(nz(24, 2, seed + 1), 0)).astype(F4)
    for v in (-.72, .72): q = np.hypot(ph[..., 1] - v * h, ph[..., 2]) / .0085; H += ((ph[..., 0] > .006) * (.0055 * pf(q, .5) - .0010 * np.exp(-((q - 1.15) / .16) ** 2))).astype(F4)
    C, Ro, Me = thau(nz, H, M.res, seed + 3); uvm = np.stack([np.repeat(np.linspace(0, M.x1, 129)[None], 60, 0), np.repeat(s[:, None], 129, 1)], -1); c = [phien("c_" + ten, M, P, uvm, H, C, Ro, Me, .002, True)]
    q = np.array([(1, 1), (-1, 1), (-1, -1), (1, -1), (1, 1)], float); pl = np.array([(1.003, -.004), (1.003, .0068), (.96, .0098), (.001, .0100)]); V = np.stack([np.repeat(pl[:, 1:], 5, 1), pl[:, :1] * h * q[None, :, 0], pl[:, :1] * w * q[None, :, 1]], -1); ra = (pl[:, 1:] < 0) * .011
    t = [don(luoi("t_" + ten, V, np.stack([V[..., 1] + q[None, :, 0] * ra, V[..., 2] + q[None, :, 1] * ra], -1) * .8, vong=True))]; cao += [doi(o, D) for o in c]; thap += [doi(o, D) for o in t]


TRUC_L1 = (-.035, .049, 1.)                               # truc nam dam l1, giong TRUC["l1"] trong tay.py


def tay_cam(zs):
    """Hai quai da doc nhu anh thiet ke. Quai ben x duong di qua dung tam nam tay l1 theo truc nam; quai kia doi xung."""
    cao, thap = [], []; I = np.array(ma_khien().inverted()); g = (I @ np.r_[np.array(ARM["l1"][3], float), 1])[:3]; t = I[:3, :3] @ nm(TRUC_L1); print("nam tay l1 trong khien", g.round(3), "truc", t.round(3), "cach lung", round(float(zs(g[0], g[1]) - g[2]), 3))
    for s in (1, -1):
        q = g * (s, 1, 1); a = t * (s, 1, 1); xd = DOC[s > 0]; h = float(zs(q[0], q[1])) - q[2]; F = []
        for k in (1, -1): p = lambda dy, u, v: (xd + (q[0] + a[0] * dy * k - xd) * u, q[1] + dy * k, float(zs(xd, q[1] + dy * k)) - .017 - (h - .017) * v); F.append([p(.310, 0, 0), p(.272, 0, .02), p(.232, .15, .20), p(.180, .55, .66), p(.130, .92, .95), tuple(q + a * .085 * k)])
        D = spline(F[0] + [tuple(q + a * .03), tuple(q - a * .03)] + F[1][::-1], 181); m = len(D); w = np.abs(np.linspace(-1, 1, m)); r0 = np.interp(w, (0, .22, .36, .55, .80, 1), (.0218, .0222, .0300, .0370, .0410, .0400) if s > 0 else (.0350, .0350, .0355, .0370, .0410, .0400)); r1 = np.interp(w, (0, .22, .36, .55, .80, 1), (.0218, .0218, .0200, .0155, .0090, .0075) if s > 0 else (.0240, .0240, .0215, .0155, .0090, .0075))
        ong(cao, thap, "quai%d" % s, D, np.stack([r0, r1], -1), np.ones(m), 40, 8, (0, 0, 1), 70 + s, .8, np.unique(np.linspace(0, 180, 23).astype(int)), "quai")
        for i, dy in enumerate((.300, -.300)): de_vuong(cao, thap, "deq%d%d" % (s, i), (xd, q[1] + dy), zs, .044, .040, 200 + 5 * i + s, .020)
    return cao, thap, 2.


def day_thung(zs):
    """Hai nut day thung tren nep doc ben x duong: mot nut vong co duoi thong, mot nut cheo chu X."""
    cao, thap = [], []; x = DOC[1]; z = lambda u, v, h: (x + u, v, float(zs(x + u, v)) - h); R = .0088; so = [0]

    def day(P, n, nt, r=R): D = spline(P, n); r_ = np.full(n, r); r_[0] = r_[-1] = r * .7; ong(cao, thap, "day%d" % so[0], D, np.stack([r_, r_], -1), np.ones(n), 20, 5, (0, .3, 1), 260 + so[0], .55, np.unique(np.linspace(0, n - 1, nt).astype(int)), "day"); so[0] += 1
    y = -.300; b = BN + .012                               # nut vong: quai moc len de quai da, bon vong quan chat, hai duoi lech nhau
    for dy, ng, h in ((.027, .013, .024), (.0085, .011, .030), (-.010, .013, .031), (-.0285, .010, .025)): day([z(-b, y + dy - ng, -.006), z(-b - .003, y + dy - ng, .011), z(-b * .62, y + dy - ng * .6, h), z(0, y + dy, h + .006), z(b * .62, y + dy + ng * .6, h), z(b + .003, y + dy + ng, .011), z(b, y + dy + ng, -.006)], 60, 13)
    day([z(-.020, y + .020, .040), z(-.030, y + .065, .034), z(-.024, y + .105, .036), z(.002, y + .122, .038), z(.026, y + .100, .036), z(.026, y + .060, .036), z(.008, y + .015, .046), z(.002, y - .030, .046), z(.020, y - .072, .030), z(.040, y - .108, .026), z(.036, y - .150, .024)], 110, 22); day([z(.010, y + .030, .048), z(-.006, y - .010, .052), z(-.012, y - .045, .042), z(-.030, y - .078, .028), z(-.034, y - .100, .026)], 60, 12)
    y = NGANG_[2]
    for s in (-1, 1):
        for d in (-.011, .011): day([z(-.074, y + s * -.070 + d, .006), z(-.052, y + s * -.050 + d, .030), z(0, y + d, .038 + .009 * (s > 0)), z(.052, y + s * .050 + d, .030), z(.074, y + s * .070 + d, .006)], 60, 11)
    day([z(-.020, y - .004, .044), z(.0, y - .012, .058), z(.018, y + .004, .056), z(.006, y + .018, .057), z(-.014, y + .008, .054), z(-.010, y - .030, .040), z(-.022, y - .080, .022)], 80, 17); return cao, thap, 2.


def ma_khien():
    z = Vector(SHIELD["n"]).normalized(); x = Vector((0, 0, 1)).cross(z).normalized(); y = z.cross(x); a = math.radians(3.); x, y = x * math.cos(a) - y * math.sin(a), y * math.cos(a) + x * math.sin(a); M = Matrix((x, y, z)).transposed().to_4x4(); M.translation = Vector(SHIELD["c"]); return M



def ong(cao, thap, ten, D, r, da, nc, nt, up, seed, mat_do, tr, kieu, day=None):
    """Ong co chat lieu rieng (cao + thap) doc duong D (m, 3), ban kinh r (m, 2). kieu: da, da_sat (giua boc da, hai dau dong), day (quan day), go. tr: cac hang giu lai cho ban it tam giac."""
    m = len(D); T, N, B = frames(D, up); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(D, axis=0), axis=1))]; R0 = float(np.mean(r))
    def vo(I, n, k=1.): a = np.linspace(0, 2 * np.pi, n); return D[I][:, None] + N[I][:, None] * (np.cos(a)[None] * r[I][:, :1] * k)[..., None] + B[I][:, None] * (np.sin(a)[None] * r[I][:, 1:] * k)[..., None], np.stack([np.repeat(a[None] * R0, len(I), 0), np.repeat(s[I][:, None], n, 1)], -1)
    I = np.arange(m); P, uvm = vo(I, nc + 1); M = Mat(0, 0, 2 * np.pi * R0, s[-1], 900 if NHANH else 1500); i = np.interp(M.y[:, 0], s, I); a = M.x[0] / R0; Pr = np.stack([np.interp(i, I, D[:, k])[:, None] + np.interp(i, I, N[:, k] * r[:, 0])[:, None] * np.cos(a)[None] + np.interp(i, I, B[:, k] * r[:, 1])[:, None] * np.sin(a)[None] for k in range(3)], -1); nz = nz3(Pr)
    H, C, Ro, Me = chat_ong(kieu, M, nz, seed, np.interp(M.y, s, da) + 0 * M.x, R0); cao.append(phien("c_" + ten, M, P, uvm, H, C, Ro, Me, s[-1] / m, True)); P, uvm = vo(np.asarray(tr), nt + 1, 1.0); P = P + phap(P, True, False) * (float(mo(H, 4).mean()) + .0004); thap.append(luoi("t_" + ten, P, uvm * mat_do, vong=True)); return M


def chat_ong(kieu, M, nz, seed, da, R0):
    """Do cao va mau cho ong: da (boc da / day quan) va phan con lai la dong."""
    a, y = M.x / R0 + 0 * M.y, M.y + 0 * M.x; n1, n2, n3 = nz(14, 3, seed), nz(70, 4, seed + 1), nz(260, 3, seed + 2)
    if kieu == "day":                                     # day thung ba soi xoan
        f = np.mod(3 * a / 2 / np.pi + 3 * y / .058 + .06 * n1, 1); Hd = (.0030 * np.clip(np.sin(np.pi * f), 0, 1) ** .6 - .0030 + .0004 * np.sin((a * 14 - y * 900)) + .0004 * n3).astype(F4); kh = np.exp(-(np.minimum(f, 1 - f) / .10) ** 2)
    elif kieu == "vai":                                   # dai gie ru: nep nhan chay doc, soi tua
        u = np.cos(a); f = np.sin(u * 8.5 + 2.2 * n1 + np.sin(y * 26) * .8); Hd = (.0016 * f + .0008 * n1 + .0005 * n2 - .0006).astype(F4); kh = ss(-.45, -.95, f) * .9
    else:                                                 # bang da / gie quan xoan oc, lop sau de len lop truoc
        b = {"quai": .040, "gie": .030}.get(kieu, .0155); e = {"quai": 1.6, "gie": 1.4}.get(kieu, .4); f = np.mod(y / b + a / 2 / np.pi + .10 * n1 + e * .06 * np.sin(a * 1. + 3 * n1) + e * .05 * n1, 1); to = b / .0155; Hd = ((.0024 * min(to, 1.5) * ss(0, .10 / to ** .6, f) * (1 - .62 * f)) * (1 + .3 * n1) + .0004 * to * n2 + (kieu != "quan") * .0007 * np.sin(f * 2 * np.pi * 2.5 + 4 * n1)).astype(F4); kh = np.exp(-(np.minimum(f, 1 - f) / (.09 / to ** .5)) ** 2)
    mau = {"quai": ((.026, .013, .008), (.082, .040, .022), (.200, .112, .064)), "day": ((.062, .048, .028), (.150, .118, .070), (.29, .24, .155)), "gie": ((.014, .012, .013), (.044, .036, .038), (.105, .092, .090)), "vai": ((.012, .010, .011), (.040, .032, .034), (.090, .078, .077))}.get(kieu, ((.020, .012, .009), (.052, .029, .018), (.13, .078, .046)))
    C = lp(mau[0], mau[1], ss(-.6, .7, n1 * .5 + n2 * .8)); cn = (Hd - mo(Hd, .003 * M.res)) / .0008; C = lp(C, mau[2], ss(.2, 1.3, cn + .5 * n3) * .75); C = lp(C, (.012, .009, .007), np.clip(kh * .85, 0, 1)); C = lp(C, (.045, .010, .008), ss(.3, .8, nz(20, 3, seed + 7)) * .5) * (1 + .2 * n3[..., None]); Ro = .72 + .12 * n2 - .14 * ss(.2, 1.3, cn); Me = 0 * Ro + .02
    Hk = (.0010 * np.minimum(n1, 0) - .0006 * ss(.2, .7, n2)).astype(F4); Ck, Rk, Ek = thau(nz, Hk, M.res, seed + 20); w = ss(.4, .6, da).astype(F4); return Hd * w + Hk * (1 - w), lp(Ck, C, w), np.clip(Rk * (1 - w) + Ro * w, .2, .95), Ek * (1 - w) + Me * w


# ================================================================== LUOI KIEM / DAO: x doc luoi, y ve song dao, z be day
def phoi(cao, thap, ten, E, S, day, hang, tr, hv, seed, mau, ri=.3, x_ri=None, hai=False, res=1500, mat_do=1., gay=None, E0=None, S0=None, do_sang=1., toi=None):
    """E, S: (k, 2) canh sac va song dao (cung chi so). day(x): nua be day; hang: cac hang ngang cua ban thap (v 0..1 hoac ham theo chi so); tr: chi so cot giu lai; hv(M, X, Y, de, ds, wb): khac them; hai: hai luoi; gay: x tu do tro di la mat gay (khong vat)."""
    res = 700 if NHANH else res; k = len(E); M = Mat(min(E[:, 0].min(), S[:, 0].min()) - .004, min(E[:, 1].min(), S[:, 1].min()) - .006, max(E[:, 0].max(), S[:, 0].max()) + .004, max(S[:, 1].max(), E[:, 1].max()) + .006, res); X, Y = M.x + 0 * M.y, M.y + 0 * M.x; xs = M.x[0]

    def ham(Q):
        o = np.argsort(Q[:, 0], kind="stable"); y = np.interp(xs, Q[o, 0], Q[o, 1]); g = np.gradient(mo(y[None], 10)[0], 1 / M.res); return y[None], np.sqrt(1 + np.clip(g, -3, 3) ** 2)[None]
    (ey, eg), (sy, sg) = ham(E), ham(S); e0, g0 = (ey, eg) if E0 is None else ham(E0); s0, h0 = (sy, sg) if S0 is None else ham(S0); de0, ds0 = np.clip((Y - e0) / g0, 0, None).astype(F4), np.clip((s0 - Y) / h0, 0, None).astype(F4); de, ds = np.clip((Y - ey) / eg, 0, None).astype(F4), np.clip((sy - Y) / sg, 0, None).astype(F4); w = np.maximum(s0 - e0, 1e-4); T_ = day(M.x).astype(F4); wb = (w * (.5 if hai else .46)).astype(F4)
    vat = np.clip(de0 / wb, 0, 1); vat2 = np.clip(ds0 / wb, 0, 1) if hai else np.clip(.55 + ds / .004 * .45, 0, 1)
    if gay is not None and hai: vat2 = np.maximum(vat2, ss(gay - .012, gay + .012, X))
    z = np.minimum(T_ * np.minimum(vat, vat2), .0002 + de * .30); z = np.minimum(z, .0002 + ds * .30) if hai and gay is None else z
    for side, sg in ((0, 1), (1, -1)):
        sd = seed + side * 13; nz = nz2(X.shape, M.res); rnd = np.random.default_rng(sd); lo_ = ss(.28, .55, nz(70, 3, sd + 60)) * ss(.0, .45, nz(5, 3, sd + 61)); xv = xuoc(M, int(34 * (E[-1, 0] - E[0, 0])), rnd, .02, .13, .0007); xd = xuoc(M, int(110 * (E[-1, 0] - E[0, 0])), rnd, .01, .045, .0006, (np.pi / 2, .35)) * ss(.03, .0, de)
        H = (z + hv(M, X, Y, de, ds, w) * np.clip(z / .002, 0, 1) + .0006 * nz(9, 2, sd + 62) * np.clip(z / .003, 0, 1) - .0011 * lo_ * np.clip(z / .003, 0, 1) - .00045 * xv - .0005 * xd).astype(F4)
        C, Ro, Me = thep(M, de if not hai else np.minimum(de, ds + 1 * (X > (gay if gay is not None else 9))), ds if not hai else ds + 1, wb, H, sd, ri, mau, x_ri, (np.minimum(de0, ds0 + 1 * (X > (gay if gay is not None else 9))) if hai else de0), do_sang); C = lp(C, (.62, .63, .63), np.clip(xv * .35 + xd * .40, 0, 1)); Ro = Ro - .08 * xv; C = C * (.50 + .50 * do_sang); C = C if toi is None else lp(C, C * np.array(toi, F4), ss(.96, 1.05, np.clip(de0 / wb, 0, 3)))
        m, n = k, 46 if NHANH else 64; v = np.linspace(0, 1, n); v = v - .10 * np.sin(2 * np.pi * v) * (0 if hai else 1); I = np.arange(k); P = E[I][:, None] + (S[I] - E[I])[:, None] * v[None, :, None]; Hm = mo(H, .0011 * M.res); uv = np.stack([(P[..., 0] - M.x0) / (M.x1 - M.x0), (P[..., 1] - M.y0) / (M.y1 - M.y0)], -1); vc = chat("c_%s_%d" % (ten, side), C, Ro, Me, H - Hm)
        zc = lambda P: M.lay(Hm, P[..., 0], P[..., 1]) ; Z = zc(P); Z[:, 0] = np.minimum(Z[:, 0], .0003); Z[:, -1] = np.minimum(Z[:, -1], .0003) if hai and gay is None else Z[:, -1]; cao.append(luoi("c_%s_%d" % (ten, side), np.stack([P[..., 0], P[..., 1], sg * Z], -1), uv, vc, lat=sg > 0)); zs = Z[:, -1]
        J = np.asarray(tr); V = np.stack([np.broadcast_to(h[J] if hasattr(h, "__len__") else h, len(J)) for h in hang], 1); Pl = E[J][:, None] + (S[J] - E[J])[:, None] * V[..., None]; Zl = zc(Pl) + .0002; Zl[:, 0] = 0; Zl[:, -1] = zs[J] + .0001; Zl[0] = Zl[0] * (np.linalg.norm(E[J[0]] - S[J[0]]) > 1e-3); Zl[-1] = Zl[-1] * (np.linalg.norm(E[J[-1]] - S[J[-1]]) > 1e-3)
        thap.append(don(luoi("t_%s_%d" % (ten, side), np.stack([Pl[..., 0], Pl[..., 1], sg * Zl], -1), Pl * mat_do, lat=sg > 0)))
        if side == 0: z0, uv0, M0 = zs, uv, vc
    if zs.max() > .0008:                                  # dai song dao
        A = lambda I, a, b: np.stack([np.stack([S[I][:, 0], S[I][:, 1], a[I]], -1), np.stack([S[I][:, 0], S[I][:, 1], -b[I]], -1)], 1); I = np.arange(k); dai = np.r_[0, np.cumsum(np.linalg.norm(np.diff(S, axis=0), axis=1))]
        cao.append(luoi("c_%s_s" % ten, A(I, z0, zs), np.stack([uv0[:, -1], uv0[:, -4]], 1), M0, lat=True)); thap.append(don(luoi("t_%s_s" % ten, A(J, z0, zs), np.stack([np.stack([dai[J], 0 * J], -1), np.stack([dai[J], 0 * J + .011], -1)], 1) * mat_do, lat=True)))
    return M


def tien(cao, thap, ten, Pr, k, nc, nt, tr, ve, seed, mat_do=1., bep=1., tach=None, sau=False, cu=0., son=None):
    """Vat tien tron quanh truc x. Pr: (ban kinh, x) ho so tu truoc ra sau; ve(M, p, a, X, Y) -> do cao khac, xanh. UV cua ban cao la hinh chieu phang (y, z). bep: ti le z."""
    Pr = np.array(Pr, float); Q = spline(Pr, k); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; a = np.linspace(0, 2 * np.pi, nc + 1); R = Pr[:, 0].max() + .004
    vo = lambda Q, a: np.stack([np.repeat(Q[:, 1:], len(a), 1), Q[:, :1] * np.cos(a)[None], Q[:, :1] * np.sin(a)[None] * bep], -1); rs = 700 if NHANH else 1500
    M = Mat(0, 0, 2 * np.pi * R * .8, s[-1], rs); X, Y = M.x + 0 * M.y, M.y + 0 * M.x; al = X / R / .8; i = np.interp(M.y[:, 0], s, np.arange(k)); rr, xx = (np.interp(i, np.arange(k), Q[:, c])[:, None] + 0 * M.x for c in (0, 1)); nz = nz3(np.stack([xx, rr * np.cos(al), rr * np.sin(al) * bep], -1)); H, xanh = ve(al, rr, xx, nz); H = np.asarray(H, F4)
    C, Ro, Me = (son or dong)(nz, H, M.res, np.ones_like(H), xanh, seed, cu); C = C * (1 - .45 * cu); Ro = np.clip(Ro + .12 * cu, 0, 1); P = vo(Q, a); uvm = np.stack([np.repeat(a[None] * R * .8, k, 0), np.repeat(s[:, None], nc + 1, 1)], -1); cao.append(phien("c_" + ten, M, P, uvm, H, C, Ro, Me, s[-1] / k, True, sau))
    Hm = mo(H, 5); b = np.linspace(0, 2 * np.pi, nt + 1); J = [int(np.argmin(np.abs(Q[:, 1] - Pr[t, 1]) + np.abs(Q[:, 0] - Pr[t, 0]))) for t in tr]; Pl = vo(Q[J], b); Pl = Pl + phap(P, True, sau)[J][:, np.linspace(0, nc, nt + 1).astype(int)] * Hm.mean(1)[np.clip((s[J] * M.res).astype(int), 0, M.h - 1)][:, None, None]
    sl = s[J]; nhom = [(0, len(J))] if tach is None else [(0, tach + 1), (tach, len(J))]
    for t, (u, v) in enumerate(nhom):
        d = sl[u:v]; ph = np.abs(Q[J[u], 0]) < .004 or np.abs(Q[J[v - 1], 0]) < .004 or tach is not None              # mo thanh dia hay thanh dai
        if ph: o = d - d[0] + Q[J[u], 0] if Q[J[u], 0] < Q[J[v - 1], 0] else d[-1] - d + Q[J[v - 1], 0]; uv = np.stack([o[:, None] * np.cos(b), o[:, None] * np.sin(b)], -1)
        else: uv = np.stack([np.repeat(b[None] * Q[J[u:v], 0].mean(), v - u, 0), np.repeat(d[:, None], nt + 1, 1)], -1)
        thap.append(don(luoi("t_%s%d" % (ten, t), Pl[u:v], uv * mat_do, vong=True, lat=sau)))


SONG = {                                                  # song dao (x doc luoi, y ve song): cac doan noi nhau o rang cua, theo ref/v3_the.png
    "r1": ([(.175, .047), (.40, .045), (.65, .044), (.85, .046), (.98, .053), (1.04, .066)], [(1.049, .046), (1.07, .031), (1.10, .030), (1.14, .050), (1.172, .086)], [(1.182, .064), (1.205, .047), (1.24, .043), (1.28, .056), (1.318, .082)], [(1.328, .058), (1.37, .036), (1.45, .022), (1.54, .027), (1.62, .048), (1.68, .080)]),
    "r2": ([(.175, .047), (.40, .045), (.65, .046), (.80, .055), (.87, .070)], [(.880, .048), (.92, .028), (.99, .021), (1.07, .037), (1.13, .068), (1.16, .096)], [(1.171, .070), (1.22, .043), (1.32, .020), (1.44, .016), (1.56, .033), (1.64, .060), (1.68, .083)])}


def vang_cu(nz, H, res, G, xanh, seed, do):
    """Vang cu cua chan dao, nui chuoi: giua dong vang va thau tram, ghet den trong ranh."""
    a, b = dong(nz, H, res, G, xanh, seed, do), thau(nz, H, res, seed + 7); return a[0] * .42 + b[0] * .58, a[1] * .5 + b[1] * .5, a[2] * .5 + b[2] * .5


def dao_cong(seed, dau, kieu):
    """Dao cong rong ban, chan dia vom. dau: danh sach me (x, sau, rong); kieu: r1 / r2 (rang cua song dao)."""
    cao, thap = [], []; D = [spline(q, max(40, int((q[-1][0] - q[0][0]) * 330))) for q in SONG[kieu]]; S = np.vstack(D); k = len(S); x = np.maximum.accumulate(S[:, 0]) + np.arange(k) * 1e-7; S[:, 0] = x; moc = np.cumsum([len(d) for d in D]); tr = {0, k - 1} | {int(m) - 1 for m in moc} | {int(m) for m in moc[:-1]}
    for d, m in zip(D[1:], moc): tr.add(int(m + np.argmin(d[:, 1])))
    eb = spline([(.175, -.048), (.40, -.052), (.65, -.063), (.85, -.080), (1.02, -.100), (1.18, -.114), (1.32, -.112), (1.44, -.086), (1.54, -.042), (1.62, .016), (1.68, S[-1, 1])], 900); e0 = np.interp(x, eb[:, 0], eb[:, 1]); ey = e0.copy()
    for q, d, w in dau:                                   # me luoi: hinh hoc that
        u = (x - q) / w; ey = np.maximum(ey, e0 + d * np.clip(1 - np.abs(u) - .25 * (u > 0) * np.clip(u, 0, 1), 0, 1) * (np.abs(u) < 1)); tr |= {int(np.argmin(np.abs(x - v))) for v in (q - w, q, q + w)}
    E = np.stack([x, ey + .0007 * fbm(np.stack([x, x * 0, x * 0 + seed], -1), 60, 3, seed=seed)], -1); E[-1] = S[-1]; E0 = np.stack([x, e0], -1); lo = [i for i in np.linspace(0, k - 1, 33).astype(int) if min(abs(i - t) for t in tr) > 6]; tr = sorted(tr | set(lo)); x1 = SONG[kieu][0][-1][0]

    def hv(M, X, Y, de, ds, w):
        ran = lambda c, r, d, a, b: -d * np.exp(-((ds - c) / r) ** 4) * ss(a, a + .02, X) * ss(b, b - .03, X); return ran(.0245, .0095, .0019, .20, x1 - .07) + ran(.0095, .0016, .0012, .20, x1 - .03) + ran(.0395, .0016, .0012, .20, x1 - .10) - .0016 * ss(.1, .7, nz2(X.shape, M.res)(17, 3, seed + 70)) * ss(.0, .02, de)
    phoi(cao, thap, "luoi%d" % seed, E, S, lambda x: np.interp(x, (.17, .5, 1.1, 1.45, 1.65, 1.68), (.0088, .0080, .0070, .0048, .002, .0008)), [0, .22, .48, .76, 1], tr, hv, seed, (.92, .98, .36) if kieu == "r1" else (1.02, 1.30, .24), .30, lambda x: .55 * ss(.42, .2, x) + .20 * ss(.5, .9, x) * ss(1.5, 1.2, x), E0=E0, S0=np.stack([x, np.interp(x, (.17, .6, 1., 1.25, 1.45, 1.6, 1.68), (.047, .047, .054, .058, .050, .062, .084))], -1), do_sang=.62, toi=(.86, .70, .56))

    # chan dao: dia vom dong cham canh sen, vanh hat, day xoan
    def ve(a, r, x, nz):
        n1, n2 = nz(16, 2, seed + 30), nz(55, 3, seed + 31); g = lambda c, w: np.exp(-((r - c) / w) ** 2); tr_ = 1. * (x > .112); H = .0016 * np.minimum(n1 + .1, 0) - .0007 * ss(.2, .7, n2)
        v = (np.mod(a * 16 / 2 / np.pi, 1) - .5) * 2; u = np.clip((r - .062) / .044, 0, 1); b = np.sqrt(np.clip(np.sin(np.pi * np.clip(u * .85 + .15, 0, 1)), 0, 1)) * .96; e = np.abs(v) / (b + 1e-3); H = H + tr_ * np.where((r > .062) & (r < .106), .0040 * (1 - ss(.74, 1., e)) - .0024 * np.exp(-((e - .6) / .13) ** 2) - .0014 * np.exp(-(v / .09) ** 2), 0)
        for c, w, h in ((.1165, .0050, .0040),): nb = round(2 * np.pi * c / (w * 2.2)); q = (np.mod(a * nb / 2 / np.pi, 1) - .5) * 2 * np.pi * c / nb; H = H + tr_ * h * pf(np.hypot(r - c, q) / w, .5)
        H = H + tr_ * (.0022 * g(.1085, .0018) + .0022 * g(.0585, .0022) - .0010 * g(.054, .0018)); vz = np.mod(a * 9 / 2 / np.pi + 1.2 * np.sin((r - .02) * 55) * .3, 1); H = H + (1 - tr_) * (r > .034) * (r < .118) * (-.0013 * np.exp(-((vz - .5) / .06) ** 2)); return H, .42
    Pt = [(.139, .1125), (.1425, .1175), (.1395, .1245), (.131, .1275), (.1255, .1295), (.1215, .1375), (.111, .156), (.094, .177), (.072, .193), (.056, .2005), (.0495, .2035), (.0475, .211), (.038, .216), (.012, .218), (.0003, .2185)]
    Pt = [(r, x - .015) for r, x in Pt]; tien(cao, thap, "chan%d" % seed, Pt, 130 if NHANH else 170, 260 if NHANH else 340, 36, [0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 14], ve, seed + 100, .95, sau=False, son=vang_cu)
    tien(cao, thap, "long%d" % seed, [(.139, .0975), (.133, .0965), (.120, .0985), (.095, .1035), (.060, .1065), (.030, .1075), (.0003, .1075)], 60, 200 if NHANH else 260, 36, [0, 2, 3, 6], ve, seed + 101, .55, sau=True, son=vang_cu)
    # ao luoi (om goc luoi), chuoi quan da, num chuoi
    x = np.linspace(.181, .237, 41); hw = np.interp(x, (.181, .223, .2235, .237), (.0525, .0535, .0565, .0565)); hz = np.interp(x, (.181, .223, .2235, .237), (.0165, .0140, .0170, .0170)); bo = lambda a: np.stack([np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .5, np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .6], -1)
    hop(cao, thap, "ao%d" % seed, x, hw, hz, bo, [0, 30, 31, 40], 12, seed + 102)
    y = np.linspace(-.166, .126, 147); D = np.stack([y, 0 * y, 0 * y], -1); r = np.interp(y, (-.166, -.05, .05, .126), (.0195, .0212, .0212, .0205)); ong(cao, thap, "chuoi%d" % seed, D, np.stack([r, r], -1), np.ones(147), 48, 12, (0, 0, 1), seed + 103, 1., np.r_[0:147:18, 146], "quan")

    def ve2(a, r, x, nz):
        n2 = nz(55, 3, seed + 41); u = np.clip((x + .222) / .056, 0, 1); H = .0034 * np.abs(np.sin(a * 4)) ** .7 * np.sin(np.pi * u) ** .6 - .0006 * ss(.2, .7, n2); q = (np.mod(a * 18 / 2 / np.pi, 1) - .5) * 2 * np.pi * .029 / 18; return H + .0024 * pf(np.hypot((x + .1625) / .9, q) / .0046, .5) * (r > .02), .4
    tien(cao, thap, "num%d" % seed, [(.0205, -.150), (.0290, -.1525), (.0305, -.1625), (.0285, -.1725), (.0215, -.1755), (.0225, -.181), (.0320, -.190), (.0385, -.204), (.0350, -.221), (.0245, -.234), (.0165, -.241), (.0195, -.2475), (.0180, -.2555), (.0095, -.2625), (.0003, -.2645)], 90, 160 if NHANH else 180, 12, [0, 1, 2, 3, 4, 6, 7, 8, 10, 11, 14], ve2, seed + 104, 1., sau=True, son=vang_cu)
    return cao, thap


def dao_gay(seed):
    """Dao gay cua tay l2: ban rong nhu dao phay, song lom, dau bi gay cheo rang cua; chuoi quan gie toi, khong co chan dao."""
    cao, thap = [], []; g = [(.105, .078), (.125, .074), (.18, .060), (.26, .056), (.35, .064), (.45, .086), (.54, .112), (.592, .128)]; v = [(.600, .121), (.628, .104), (.650, .084), (.659, .064), (.690, .055), (.732, .030), (.762, .009), (.770, -.008), (.800, -.018), (.842, -.038), (GAY_LEN, -.060)]
    S1 = spline(g, 200); S2 = np.array(v, float); S2 = np.vstack([np.linspace(a, b, 12)[1 if i else 0:] for i, (a, b) in enumerate(zip(S2, S2[1:]))]); S = np.vstack([S1, S2]); k = len(S); x = np.maximum.accumulate(S[:, 0]) + np.arange(k) * 1e-7; S[:, 0] = x; tr = {0, 199, k - 1} | {int(np.argmin(np.hypot(x - a, S[:, 1] - b))) for a, b in v}
    eb = spline([(.105, -.088), (.20, -.095), (.35, -.102), (.52, -.106), (.68, -.100), (.80, -.082), (GAY_LEN, -.060)], 400); e0 = np.interp(x, eb[:, 0], eb[:, 1]); ey = e0.copy()
    for q, d, w in ((.235, .014, .016), (.41, .010, .012), (.545, .018, .022), (.70, .008, .010)): u = (x - q) / w; ey = np.maximum(ey, e0 + d * np.clip(1 - np.abs(u), 0, 1)); tr |= {int(np.argmin(np.abs(x - t))) for t in (q - w, q, q + w)}
    E = np.stack([x, ey + .0010 * fbm(np.stack([x, x * 0, x * 0 + seed], -1), 45, 3, seed=seed)], -1); E[-1] = S[-1]; lo = [i for i in np.linspace(0, k - 1, 15).astype(int) if min(abs(i - t) for t in tr) > 6]; tr = sorted(tr | set(lo))
    hv = lambda M, X, Y, de, ds, w: -.0020 * ss(.05, .7, nz2(X.shape, M.res)(9, 3, seed + 70)) - .0016 * np.exp(-((ds - .020) / .003) ** 2) * ss(.52, .46, X) + .0014 * nz2(X.shape, M.res)(5, 2, seed + 71)
    phoi(cao, thap, "luoig", E, S, lambda x: np.interp(x, (.1, .4, .6, .8, GAY_LEN), (.0105, .0100, .0090, .0062, .0030)), [0, .20, .44, .74, 1], tr, hv, seed, (.98, .60, .20), .44, lambda x: .55 * ss(.32, .1, x) + .10, res=1500, E0=np.stack([x, e0], -1), S0=np.stack([x, np.interp(x, (.1, .3, .6, GAY_LEN), (.070, .060, .105, .035))], -1), do_sang=.50, toi=(.62, .54, .38))
    # chuoi quan gie, dau gie buoc goc luoi, hai duoi gie
    y = np.linspace(-.158, .122, 141); D = np.stack([y, 0 * y, 0 * y], -1); r = np.interp(y, (-.158, -.154, -.149, -.120, -.06, .06, .088, .104, .122), (.0008, .0175, .0245, .0262, .0215, .0218, .0300, .0330, .0270)); ong(cao, thap, "chuoig", D, np.stack([r * np.interp(y, (.06, .10, .122), (1, 1.9, 2.4)), r], -1), np.ones(141), 48, 12, (0, 0, 1), seed + 3, 1., [0, 2, 5, 20, 45, 80, 105, 116, 125, 133, 140], "gie")
    for i, (P, w) in enumerate((([(.096, .052, .012), (.104, .062, .026), (.130, .074, .030), (.180, .078, .024), (.235, .070, .028), (.285, .078, .022)], .017), ([(.094, -.020, .034), (.108, -.026, .040), (.140, -.030, .032), (.185, -.022, .030), (.225, -.030, .026)], .020))):          # duoi gie ru xuong theo luoi
        C = spline(P, 71); u = np.linspace(0, 1, 71); ong(cao, thap, "duoi%d" % i, C, np.stack([w * np.interp(u, (0, .12, .8, 1), (.7, 1, .8, .25)) * (1 + .16 * np.sin(u * 23 + i)), np.full(71, .0030)], -1), np.ones(71), 32, 4, (0, 0, 1), seed + 5 + i, .9, [0, 8, 18, 30, 44, 58, 70], "vai")
    return cao, thap


def hop(cao, thap, ten, x, hw, hz, bo, tr, nt, seed, mat_do=1.):
    """Ao dong hop bau duc quanh luoi."""
    a = np.linspace(0, 2 * np.pi, 97); vo = lambda I, a: np.stack([np.repeat(x[I][:, None], len(a), 1), hw[I][:, None] * bo(a)[None, :, 0], hz[I][:, None] * bo(a)[None, :, 1]], -1); I = np.arange(len(x)); P = vo(I, a); L = 4 * (hw.max() + hz.max()); M = Mat(0, 0, L, x[-1] - x[0], 1400); p = P[len(x) // 2]; c = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; c *= L / c[-1]
    nz = nz3(np.stack([np.repeat(M.y + x[0], M.w, 1), np.interp(M.x[0], c, p[:, 1])[None] + 0 * M.y, np.interp(M.x[0], c, p[:, 2])[None] + 0 * M.y], -1)); y = M.y / M.y1 + 0 * M.x; H = (-.0008 * ss(.2, .7, nz(60, 3, seed)) - .0010 * np.exp(-((y - .12) / .025) ** 2) - .0010 * np.exp(-((y - .62) / .025) ** 2) + .0010 * np.sin(M.x * 2 * np.pi * 60 / L) * (y > .16) * (y < .58)).astype(F4)
    C, Ro, Me = vang_cu(nz, H, M.res, np.ones_like(H), .45, seed, 0.); uvm = np.stack([np.repeat(c[None], len(x), 0), np.repeat((x - x[0])[:, None], 97, 1)], -1); cao.append(phien("c_" + ten, M, P, uvm, H, C, Ro, Me, .0014, True)); J = np.linspace(0, 96, nt + 1).astype(int); tr = np.asarray(tr); thap.append(luoi("t_" + ten, vo(tr, a[J]), uvm[tr][:, J] * mat_do, vong=True))


def ma(goc, x, y_goi_y):
    """Ma tran: x doc vat, y gan huong y_goi_y nhat."""
    x = Vector(x).normalized(); y = Vector(y_goi_y); y = (y - x * y.dot(x)).normalized(); M = Matrix((x, y, x.cross(y))).transposed().to_4x4(); M.translation = Vector(goc); return M


# === CHAY
def doi(o, M): o.data.transform(M); o.data.update(); return o


def xoa(L):
    for o in L: me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    bpy.data.orphans_purge(do_recursive=True)


def do_dao():
    """[(ten, xuong, ma tran the gioi, cao, thap)]. goc: huong canh sac cua luoi (the gioi)."""
    ds = []
    for k, goc, me in (("r1", (-.62, -.08, .78), ((.56, .010, .010), (.79, .015, .014), (.93, .008, .009), (1.23, .011, .013))), ("r2", (-.52, -.10, -.80), ((.50, .008, .008), (.735, .010, .011), (1.03, .017, .017), (1.37, .009, .010)))): c, d = SWORD[k]; ds.append(("vu_khi_dao_" + k, "weapon_" + k, ma(c, d, -Vector(goc)), *dao_cong(31 if k == "r1" else 47, me, k)))
    c, d = SWORD["l2"]; ds.append(("vu_khi_dao_l2", "weapon_l2", ma(c, d, -Vector((.86, .10, .42))), *dao_gay(91))); return ds
def nuong(ten, ds, size, cage, buoc=.7, ti=None):
    """Gop moi manh thap (bay cach nhau trong phong lam viec), trai UV, nuong, tach lai va dua ve cho that."""
    ti = ti or [1.] * len(ds); lab = [Matrix.Translation((0, 0, buoc * i)) @ Matrix.Scale(ti[i], 4) for i in range(len(ds))]; highs, lows = [], []
    for i, (t, x, M, cao, thap) in enumerate(ds):
        o = join(thap, t); rigid(o, x); o.vertex_groups.new(name="_%d" % i).add(list(range(len(o.data.vertices))), 1., "REPLACE"); lows.append(doi(o, lab[i])); highs += [doi(h, lab[i]) for h in cao]
        for q in {m for h in cao for m in h.data.materials} if ti[i] != 1 else ():
            for v in q.node_tree.nodes:
                if v.type == "BUMP": v.inputs["Distance"].default_value *= ti[i]        # phong to luc nuong thi do sau vet khac cung phong theo
    print(ten, "cao", sum(tris(h) for h in highs), "thap", [tris(o) for o in lows], "%.0fs" % (time.time() - T0)); L = join(lows, ten); goi_uv(L); U_ = np.empty(len(L.data.loops) * 2, F4); L.data.uv_layers[0].data.foreach_get("uv", U_); print("UV", U_.min(), U_.max()); bake(L, highs, ten, size, cage, 16); xoa(highs); ra = []
    for i, (t, x, M, *_) in enumerate(ds):
        o = copy(L, t) if len(ds) > 1 else L; o.name = o.data.name = t; b = bmesh.new(); b.from_mesh(o.data); dl = b.verts.layers.deform.active; g = o.vertex_groups["_%d" % i].index; bmesh.ops.delete(b, geom=[v for v in b.verts if g not in v[dl]], context="VERTS"); b.to_mesh(o.data); b.free()
        for v in [v for v in o.vertex_groups if v.name != x]: o.vertex_groups.remove(v)
        ra.append(doi(o, M @ lab[i].inverted()))
    if len(ds) > 1: xoa([L])
    return ra


if __name__ == "__main__":
    reset(); XEM = "--xem" in sys.argv; K = khien() if "--dao" not in sys.argv and not XEM else []; TI = [k[2] for k in K]; K = [("vk%d" % i, "shield", ma_khien(), k[0], k[1]) for i, k in enumerate(K)]
    if XEM:
        O_ = load_part("vu_khi"); G_ = ghost(("weapon", "shield"))
        for o in O_: b = bmesh.new(); b.from_mesh(o.data); print(o.name, tris(o), [g.name for g in o.vertex_groups], o.data.materials[0].name, "canh ho", sum(e.is_boundary for e in b.edges), "mat rong 0", sum(f.calc_area() < 1e-10 for f in b.faces)); b.free()
    elif NHANH:
        D = do_dao() if "--khien" not in sys.argv else []; O_ = []; TH = []
        for t, x, M, cao, thap in K + D: O_ += [doi(o, M) for o in cao]; TH += [doi(o, M) for o in thap]; print(t, "cao", sum(tris(o) for o in cao), "thap", sum(tris(o) for o in thap), {o.name: tris(o) for o in thap} if "--dem" in sys.argv else "")
        G_ = ghost(("weapon", "shield"))
        if "--thap" in sys.argv:
            m = Nut("Xam").xong((.4, .38, .34), .5, .3)
            for o in TH: o.data.materials.clear(); o.data.materials.append(m)
            O_, TH = TH, O_
        for o in TH: o.hide_render = True
        print("dung xong %.0fs" % (time.time() - T0))
    else:
        O_ = [join(nuong("vu_khi_khien", K, 2048, .02, 4., TI), "vu_khi_khien")] if K else []; D = do_dao() if "--khien" not in sys.argv else []; O_ += nuong("vu_khi_dao", D, 2048, .006) if D else []
        if "--khien" in sys.argv or "--dao" in sys.argv:  # chi nuong lai mot nhom: lay nhom kia tu file da luu
            t = "vu_khi_khien" if K else "vu_khi_dao"; cu = load_part("vu_khi"); O_ += [o for o in cu if not o.name.startswith(t)]; xoa([o for o in cu if o.name.startswith(t)])
        if len(O_) == 4: finish("vu_khi", O_, 18000)
        G_ = ghost(("weapon", "shield")) if "--chup" in sys.argv else []
    if NHANH or XEM or "--chup" in sys.argv:
        MK = ma_khien(); c = MK.translation; hg = lambda *v: (MK.to_3x3() @ Vector(v)).normalized(); vt = lambda *v: MK @ Vector(v); KO = [o for o in O_ if o.name.startswith(("ck_", "c_gai", "c_de", "c_dg", "c_dd", "c_dv", "c_quai", "c_day", "t_", "vu_khi_khien"))]
        chon = next((a[6:] for a in sys.argv if a.startswith("--anh=")), "khien,khien_sau,dao1,dao2,dao3").split(","); d1, d2, d3 = (Vector(SWORD[k][0]) + Vector(SWORD[k][1]).normalized() * l for k, l in (("r1", .72), ("r2", .72), ("l2", .36)))
        for a in chon:
            if a in VIEW: shoot("_vk_" + a, a)
        for a, v in dict(khien=dict(center=c, width=2.75, dir=hg(0, 0, 1), only=KO), khien_sau=dict(center=c, width=2.75, dir=hg(0, 0, -1), only=KO), khien_ben=dict(center=c, width=2.75, dir=hg(1, 0, .22), only=KO), khien_can=dict(center=vt(0, .1, 0), width=.95, dir=hg(-.35, .25, 1), only=KO), khien_tren=dict(center=vt(.2, .95, 0), width=.95, dir=hg(-.3, .35, 1), only=KO), khien_day=dict(center=vt(.1, -.85, 0), width=1.0, dir=hg(.3, -.2, 1), only=KO), khien_tay=dict(center=vt(.05, -.05, 0), width=1.2, dir=hg(.5, .25, -1), only=KO), khien_xa=dict(center=c, width=9., dir=(.2, -1, .05)),
                         dao1=dict(center=d1, width=2.05, dir=(.05, -1, .1)), dao1s=dict(center=d1, width=2.05, dir=(-.1, 1, .1)), dao2=dict(center=d2, width=2.05, dir=(-.35, -.8, .15)), dao3=dict(center=d3, width=1.35, dir=(.1, -1, .1)), dao3s=dict(center=d3, width=1.35, dir=(-.1, 1, .1)), chan=dict(center=Vector(SWORD["r2"][0]) + Vector(SWORD["r2"][1]) * .10, width=.62, dir=(.55, -.9, .2)), mui=dict(center=Vector(SWORD["r1"][0]) + Vector(SWORD["r1"][1]) * 1.28, width=.95, dir=(.05, -1, .1))).items():
            if a in chon: shoot("_vk_" + a, px=1000, **v)
