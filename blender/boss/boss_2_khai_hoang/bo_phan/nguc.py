"""Than tren cua Khai Hoang: giap nguc hinh thung voi mat quy va bom lua, giap lung, vong co rang thu, hai chot quy, hai lop bung ranh gothic, dai lung cham, da lot, ao lot xich.
Chay:  python chay.py bo_phan/nguc.py            (nuong that 2048, luu parts/nguc.blend)
       --thu            chi dung ban cao va chup thu      --co=512   nuong thu nho      --nhom=2,3   chi nuong lai vai nhom (cac nhom khac lay anh cu trong thu muc nhap)"""
from kim_loai import *
import kim_loai as K, tempfile
from mathutils.geometry import delaunay_2d_cdt
from mathutils import noise as _mn
reset()
arg = lambda k, d=None: next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--%s=" % k)), d)
THU, CO, CHI = "--thu" in sys.argv, int(arg("co", 2048)), arg("nhom")
unit = lambda v: np.asarray(v, float) / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
bao = lambda *a: print("  [%.0fs]" % (time.time() - T0), *a)


# ================================================================== 1. mat than: tiet dien sieu ellip theo cao do
def mem(x, X, Y):
    """Noi suy bac ba giu don dieu (khong vong qua dinh)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float); h = np.diff(X); d = np.diff(Y) / h; m = np.r_[d[0], np.where(d[1:] * d[:-1] > 0, 2 * d[1:] * d[:-1] / (d[1:] + d[:-1] + 1e-12), 0), d[-1]]; x = np.clip(x, X[0], X[-1]); i = np.clip(np.searchsorted(X, x) - 1, 0, len(h) - 1); t = (x - X[i]) / h[i]
    return Y[i] * (1 + 2 * t) * (1 - t) ** 2 + h[i] * m[i] * t * (1 - t) ** 2 + Y[i + 1] * t * t * (3 - 2 * t) + h[i] * m[i + 1] * t * t * (t - 1)


class Vong:
    """Mat quanh than. q: 0 = giua truoc, .5 = suon trai boss (+X), 1 = giua lung, am = ben phai boss; z = cao do. Trong moi goc phan tu, q chia deu theo do dai cung."""
    def __init__(s, z, w, yf, yb, yc, p=2.4, nz=460, nq=360):
        s.z0, s.z1, s.nz, s.nq = z[0], z[-1], nz, nq; s.Z = np.linspace(z[0], z[-1], nz); w, yf, yb, yc = (mem(s.Z, z, a) for a in (w, yf, yb, yc)); s.w, s.yf = w, yf; f = np.linspace(0, np.pi / 2, 1500); a, b = np.sin(f) ** (2 / p), np.cos(f) ** (2 / p); T, L = [], []
        for y1, dao in ((yf, 0), (yb, 1)):
            x = w[:, None] * a; y = yc[:, None] + (y1 - yc)[:, None] * b; l = np.c_[np.zeros(nz), np.cumsum(np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)), 1)]; g = np.linspace(0, 1, nq + 1); A = np.stack([np.stack([np.interp(g, l[i] / l[i, -1], x[i]), np.interp(g, l[i] / l[i, -1], y[i])], 1) for i in range(nz)]); T.append(A[:, ::-1] if dao else A); L.append(l[:, -1])
        s.T = np.concatenate([T[0], T[1][:, 1:]], 1); s.Lf, s.Lb = L; dv = np.hypot(np.diff(s.Z), np.diff(yf)); s.V = np.r_[0, np.cumsum(dv)]

    def P(s, q, z):
        q = (np.asarray(q, float) + 1) % 2 - 1; sg = np.where(q < 0, -1., 1.); j = np.abs(q) * 2 * s.nq; i = (np.clip(z, s.z0, s.z1) - s.z0) / (s.z1 - s.z0) * (s.nz - 1); i, j = np.broadcast_arrays(i, j); a = np.clip(i.astype(int), 0, s.nz - 2); b = np.clip(j.astype(int), 0, 2 * s.nq - 1); u, v = (i - a)[..., None], (j - b)[..., None]
        r = (s.T[a, b] * (1 - v) + s.T[a, b + 1] * v) * (1 - u) + (s.T[a + 1, b] * (1 - v) + s.T[a + 1, b + 1] * v) * u; return np.stack([r[..., 0] * sg, r[..., 1], np.broadcast_to(z, i.shape)], -1)

    def N(s, q, z): z = np.clip(z, s.z0 + .006, s.z1 - .006); return unit(np.cross(s.P(np.asarray(q) + .005, z) - s.P(np.asarray(q) - .005, z), s.P(q, z + .005) - s.P(q, z - .005)))
    def lf(s, z): return np.interp(z, s.Z, s.Lf)
    def lb(s, z): return np.interp(z, s.Z, s.Lb)
    def v(s, z): return np.interp(z, s.Z, s.V)
    def zv(s, v): return np.interp(v, s.V, s.Z)
    def qu(s, u, z): a = np.abs(u); f, b = s.lf(z), s.lb(z); return np.where(np.asarray(u) < 0, -1, 1) * np.where(a <= f, .5 * a / f, .5 + .5 * (a - f) / b)                 # u met tu giua truoc
    def qs(s, u, z): a = np.abs(u); return np.where(np.asarray(u) < 0, 1, -1) * (1 - .5 * a / s.lb(z))                                                              # u met tu giua lung, u > 0 = ben phai boss (-X)
    def ux(s, x, z, sau=False):
        """x nhin thang truoc (hoac sau) -> u met."""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float)); i = np.clip(np.round((z - s.z0) / (s.z1 - s.z0) * (s.nz - 1)).astype(int), 0, s.nz - 1); r = np.empty(x.shape); g = np.linspace(0, 1, s.nq + 1)
        for k in np.ndindex(x.shape): t = s.T[i[k]]; t = t[s.nq:][::-1] if sau else t[:s.nq + 1]; r[k] = np.sign(x[k]) * np.interp(abs(x[k]), t[:, 0], g) * (s.Lb if sau else s.Lf)[i[k]]
        return r


TH = Vong([1.28, 1.42, 1.55, 1.62, 1.68, 1.75, 1.85, 1.95, 2.05, 2.13, 2.20, 2.28, 2.35, 2.42, 2.47],
          [.390, .410, .412, .420, .436, .466, .512, .542, .550, .542, .528, .496, .435, .335, .215],
          [-.30, -.345, -.385, -.440, -.502, -.557, -.606, -.622, -.606, -.566, -.505, -.405, -.285, -.140, -.040],
          [.360, .365, .350, .340, .335, .332, .330, .328, .330, .332, .330, .315, .285, .215, .130],
          [.020, .020, .010, .000, -.02, -.04, -.055, -.06, -.06, -.06, -.05, -.04, -.02, .010, .035])
Sf = lambda u, v: (lambda z: (TH.P(TH.qu(u, z), z), TH.N(TH.qu(u, z), z)))(TH.zv(v))
Sb = lambda u, v: (lambda z: (TH.P(TH.qs(u, z), z), TH.N(TH.qs(u, z), z)))(TH.zv(v))
phang = lambda u, v: (np.stack([u, v, np.zeros_like(u)], -1), np.broadcast_to(A3(0, 0, 1), (*np.shape(u), 3)))


# ================================================================== 2. dung tam giap co bien dang bat ky, va dai quanh than
def gan(uv, D):
    """Khoang cach co dau toi da giac D (duong = trong), do dai cung, diem gan nhat."""
    A, B = D, np.roll(D, -1, 0); E = B - A; L = np.linalg.norm(E, axis=1); S = np.r_[0, np.cumsum(L)]; best = np.full(len(uv), 9e9); s = np.zeros(len(uv)); ins = np.zeros(len(uv), bool); Q = np.zeros_like(uv); x, y = uv[:, 0], uv[:, 1]
    for a, e, l, s0 in zip(A, E, L, S):
        if l < 1e-9: continue
        t = np.clip(((x - a[0]) * e[0] + (y - a[1]) * e[1]) / (l * l), 0, 1); qx, qy = a[0] + t * e[0], a[1] + t * e[1]; d = (x - qx) ** 2 + (y - qy) ** 2; m = d < best; best = np.where(m, d, best); s = np.where(m, s0 + t * l, s); Q[m, 0] = qx[m]; Q[m, 1] = qy[m]
        b1 = a[1] + e[1]; c = (a[1] > y) != (b1 > y); ins ^= c & (x < e[0] * (y - a[1]) / (e[1] if abs(e[1]) > 1e-12 else 1e-12) + a[0])
    d = np.sqrt(best); return np.where(ins, d, -d), s, Q


def noi(*doan, buoc=.006, nhan=False):
    """Ghep cac doan (danh sach diem 2D, tung doan duoc noi spline) thanh vien; nhan=True: tra ve them so thu tu doan cua tung diem."""
    R, moc = [], []
    for i_, c in enumerate(doan): c = np.asarray(c, float); X = spline(c, 200) if len(c) > 2 else c; l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]; n = max(int(round(l[-1] / buoc)), 1); g = np.linspace(0, l[-1], n + 1)[:-1]; R.append(np.stack([np.interp(g, l, X[:, 0]), np.interp(g, l, X[:, 1])], 1)); moc.append(np.full(n, i_))
    return (np.vstack(R), np.concatenate(moc)) if nhan else np.vstack(R)


def ve_doan(D, L, s):
    """So thu tu doan vien tai do dai cung s."""
    S = np.r_[0, np.cumsum(np.linalg.norm(np.roll(D, -1, 0) - D, axis=1))]; return L[np.clip(np.searchsorted(S, s, "right") - 1, 0, len(L) - 1)]


def son(o, att):
    for k, v in (att or {}).items(): paint(o, k, np.clip(v, 0, 1))
    return o


def tam_cao(ten, S, D, b, day, ham, mat):
    """Ban cao: luoi o b phu kin D, mep gap vao trong 'day' met. ham(u, v, d, s) -> (h, thuoc tinh)."""
    lo, hi = D.min(0) - day - b, D.max(0) + day + b; nu, nv = (np.ceil((hi - lo) / b)).astype(int) + 1; U, V = np.meshgrid(lo[0] + b * np.arange(nu), lo[1] + b * np.arange(nv)); uv = np.stack([U.ravel(), V.ravel()], 1); d, s, q = gan(uv, D); ok = d > -day; i = np.arange(nu * nv).reshape(nv, nu); F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); F = F[ok[F].all(1)]; u = np.unique(F); r = np.zeros(nu * nv, int); r[u] = np.arange(len(u)); F = r[F]; uv, d, s, q = uv[u], d[u], s[u], q[u]
    w = np.where(d[:, None] < 0, q, uv); P, N = S(w[:, 0], w[:, 1]); h, att = ham(w[:, 0], w[:, 1], np.maximum(d, 0), s); o = luoi(ten, P + N * (h - np.maximum(-d, 0))[:, None], F, mat); return son(o, att)


def uv_doc(o): U = np.empty(len(o.data.loops) * 2, np.float32); o.data.uv_layers.active.data.foreach_get("uv", U); return U.reshape(-1, 2).astype(float)


def tam_thap(ten, S, D, hs, vien, trong, day, n=None, ph=.6, giu=None):
    """Ban it tam giac: vien = cac khoang lui tu mep (dong diem chay theo mep), trong = buoc luoi ben trong; hs(u, v, d) do cao da lam mem; UV = (u, v) met; giu(uv, d) = cac dinh khong duoc giam."""
    E = np.roll(D, -1, 0) - np.roll(D, 1, 0); nr = unit(np.stack([-E[:, 1], E[:, 0]], 1)); a = D[:, 0] @ np.roll(D[:, 1], -1) - D[:, 1] @ np.roll(D[:, 0], -1); nr = nr if a > 0 else -nr; pts = [D]
    for w in vien: q = D + nr * w; pts.append(q[gan(q, D)[0] > w * .8])
    lo, hi = D.min(0), D.max(0); gx, gy = np.meshgrid(np.arange(lo[0], hi[0], trong), np.arange(lo[1], hi[1], trong * .866)); gx = gx + (np.arange(gx.shape[0]) % 2 * trong * .5)[:, None]; q = np.stack([gx.ravel(), gy.ravel()], 1); q = q[gan(q, D)[0] > (max(vien) if len(vien) else 0) + trong * .55]; pts.append(q); X = np.vstack(pts); m = len(D)
    r = delaunay_2d_cdt([Vector(p) for p in X], [(i, (i + 1) % m) for i in range(m)], [], 1, 1e-7); X2 = np.array([p[:] for p in r[0]]); F = [tuple(f) for f in r[2]]; d = np.maximum(gan(X2, D)[0], 0); P, N = S(X2[:, 0], X2[:, 1]); h = hs(X2[:, 0], X2[:, 1], d); V = P + N * h[:, None]
    # chieu mat quay ra ngoai theo UV nguoc kim dong ho
    F = [f if (X2[f[1]] - X2[f[0]])[0] * (X2[f[2]] - X2[f[0]])[1] - (X2[f[1]] - X2[f[0]])[1] * (X2[f[2]] - X2[f[0]])[0] > 0 else f[::-1] for f in F]
    k = [int(np.argmin(((X2 - p) ** 2).sum(1))) for p in D]; P0, N0 = S(D[:, 0], D[:, 1]); M = len(V); V = np.vstack([V, P0 - N0 * day]); W = np.vstack([X2, D - nr * day * ph])
    for i in range(m):
        j = (i + 1) % m; f = (k[i], M + i, M + j, k[j]); F.append(f if a > 0 else f[::-1])
    o = mesh(ten, V, F, uv=[W[i] for f in F for i in f])
    if n and tris(o) > n: 
        md = o.modifiers.new("d", "DECIMATE"); md.ratio = n / tris(o)
        if giu is not None:
            vg = o.vertex_groups.new(name="giam"); g_ = giu(X2, d); vg.add([i for i in range(len(V)) if i >= M or not g_[i]], 1., "REPLACE"); md.vertex_group = "giam"; md.vertex_group_factor = 0.; print("  giu %d dinh vanh" % g_.sum())
        apply(o); o.vertex_groups.clear()
    # huong long nuong: giua tam theo phap tuyen mat nen (tia song song, canh bom khong gay rang cua), mep theo phap tuyen luoi
    c = len(o.data.vertices); L = np.empty(len(o.data.loops), int); o.data.loops.foreach_get("vertex_index", L); U = uv_doc(o); X = np.zeros((c, 2)); X[L] = U; w = ss(.006, .020, gan(X, D)[0])[:, None]; g = np.empty(c * 3, np.float32); o.data.vertex_normals.foreach_get("vector", g); g = unit(g.reshape(-1, 3) * (1 - w) + S(X[:, 0], X[:, 1])[1] * w)
    o.data.attributes.new("cg_", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", g.astype(np.float32).ravel()); return o


def trai_uv(o, D, le=.034, rho=None):
    """Trai lai UV (dang la met u, v) theo do dai that tren mat 3D: giu yen dai vien rong 'le', ben trong giai phuong trinh dieu hoa voi trong so cotang, nen vach dung cua bom duoc chia du diem anh thay vi bi nen lai. rho(u, v): nho hon 1 = vung duoc chia nhieu diem hon."""
    n = len(o.data.vertices); L = np.empty(len(o.data.loops), int); o.data.loops.foreach_get("vertex_index", L); W = uv_doc(o); U = np.zeros((n, 2)); U[L] = W; X = U.copy(); co_dinh = gan(X, D)[0] < le; bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.triangulate(bm, faces=bm.faces); F = np.array([[v.index for v in f.verts] for f in bm.faces]); bm.free(); P = verts(o); A, B, C = [], [], []
    for i in range(3): a, b, c = F[:, i], F[:, (i + 1) % 3], F[:, (i + 2) % 3]; p, q = P[a] - P[c], P[b] - P[c]; w = np.maximum((p * q).sum(1) / (np.linalg.norm(np.cross(p, q), axis=1) + 1e-12), .02) * .5; w = np.minimum(w, 20.) * (rho(*X[F].mean(1).T) if rho else 1.); A.append(a); B.append(b); C.append(w)
    a, b, w = map(np.concatenate, (A, B, C)); deg = np.bincount(a, w, n) + np.bincount(b, w, n); tu = ~co_dinh
    def nhan(x): return np.where(tu, deg * x - np.bincount(a, w * x[b], n) - np.bincount(b, w * x[a], n), 0)
    for k in (0, 1):
        x = U[:, k].copy(); r = -nhan(x); z = r / deg; p = z.copy(); rz = r @ z
        for _ in range(3000):
            q = nhan(p); al = rz / (p @ q + 1e-30); x += al * p; r -= al * q; z = r / deg; r2 = r @ z
            if r2 < 1e-14 * max(rz, 1e-30) or r2 < 1e-16: break
            p = z + r2 / rz * p; rz = r2
        U[:, k] = x
    dt = lambda: (lambda e: (e[:, 1, 0] - e[:, 0, 0]) * (e[:, 2, 1] - e[:, 0, 1]) - (e[:, 1, 1] - e[:, 0, 1]) * (e[:, 2, 0] - e[:, 0, 0]))(U[F]); dem = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
    for _ in range(60):          # vai tam giac lat nguoc: keo dinh ve giua cac dinh ke
        lat = dt() <= 0
        if not lat.any(): break
        v = np.zeros(n, bool); v[F[lat]] = True; v &= tu; tb = np.stack([(np.bincount(a, U[b, k], n) + np.bincount(b, U[a, k], n)) / dem for k in (0, 1)], 1); U[v] = .5 * U[v] + .5 * tb[v]
    e = U[F]; s2 = (e[:, 1, 0] - e[:, 0, 0]) * (e[:, 2, 1] - e[:, 0, 1]) - (e[:, 1, 1] - e[:, 0, 1]) * (e[:, 2, 0] - e[:, 0, 0]); s3 = np.linalg.norm(np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]]), axis=1); d = np.sqrt(np.abs(s2) / (s3 + 1e-12)); print("  trai uv: %d/%d mat lat nguoc, mat do 1/5/50/95%% = %s" % ((s2 < 0).sum(), len(F), np.percentile(d, (1, 5, 50, 95)).round(2))); o.data.uv_layers.active.data.foreach_set("uv", U[L].astype(np.float32).ravel()); return o


def long_nuong(lo, k):
    """Vat long tuy bien cho group co thuoc tinh cg_; tra ve None neu khong can."""
    if "cg_" not in lo.data.attributes: return None
    n = len(lo.data.vertices); g, f = np.empty(n * 3, np.float32), np.empty(n * 3, np.float32); lo.data.attributes["cg_"].data.foreach_get("vector", g); lo.data.vertex_normals.foreach_get("vector", f); g, f = g.reshape(-1, 3), f.reshape(-1, 3); g = np.where(np.linalg.norm(g, axis=1)[:, None] < .1, f, unit(g + 1e-9)); c = copy(lo, "_long"); c.data.vertices.foreach_set("co", (verts(lo) + g * k).astype(np.float32).ravel()); c.data.update(); c.hide_render = True; return c


def dai_cao(ten, S, q, zb, zt, nt, day, ham, mat, vong=False):
    """Dai chay quanh than. S(q, z) -> P, N. zb/zt(q): mep duoi, tren. ham(a, b, H, q) voi a = met doc dai tinh tu q[0], b = met tu mep duoi."""
    q = np.asarray(q, float); z0, z1 = zb(q), zt(q); c = S(q, (z0 + z1) / 2)[0]; a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; a = a - np.interp(0, q, a) if q[0] <= 0 <= q[-1] else a; k = max(int(day / .003), 2); t = np.r_[np.zeros(k), np.linspace(0, 1, nt), np.ones(k)]; dp = np.r_[np.linspace(day, day / k, k), np.zeros(nt), np.linspace(day / k, day, k)]; Q, T_ = np.meshgrid(q, t); Z = z0 + (z1 - z0) * T_; H = np.broadcast_to(z1 - z0, Z.shape); P, N = S(Q.ravel(), Z.ravel()); h, att = ham(np.broadcast_to(a, Z.shape).ravel(), (H * T_).ravel(), H.ravel(), Q.ravel()); n, m = len(q), len(t)
    i = np.arange(n * m).reshape(m, n); i = np.c_[i, i[:, :1]] if vong else i; F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); return son(luoi(ten, P + N * (h - np.repeat(dp, n))[:, None], F, mat), att)


def dai_thap(ten, S, q, zb, zt, hang, hs, day, ph=.6):
    """Ban it tam giac cua dai: hang = cac vi tri t(H) tu mep duoi (ham cua be cao H -> met), hs(a, b, H, q). UV met."""
    q = np.asarray(q, float); z0, z1 = zb(q), zt(q); c = S(q, (z0 + z1) / 2)[0]; a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]; a = a - np.interp(0, q, a) if q[0] <= 0 <= q[-1] else a; H = z1 - z0; hm = H.max(); V, U = [], []; n = len(q)
    for i, f in enumerate([hang[0], *hang, hang[-1]]):
        b = np.broadcast_to(f(H), H.shape); lop = i in (0, len(hang) + 1); P, N = S(q, z0 + b); h = np.full(n, -day) if lop else hs(a, b, H, q); V.append(P + N * h[:, None]); U.append(np.stack([a, b + (0 if not lop else (-day if i == 0 else day) * ph)], 1))
    m = len(V); V, U = np.vstack(V), np.vstack(U); F = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(m - 1) for j in range(n - 1)]; return mesh(ten, V, F, uv=[U[i] for f in F for i in f])


def ganh(o, A, n=1):
    """Lam mem mang (n vong)."""
    for _ in range(n): q = np.pad(A, 1, "edge"); A = (q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] + 2 * A) / 6
    return A


def mon2(o, them=None, moi=None, giu=1., **k):
    """mon() roi them kim loai moi lo ra (vet chem) vao kenh canh mon. giu: nhan do mon canh."""
    mon(o, them=them, **k)
    if moi is None and np.ndim(giu) == 0 and giu == 1.: return o
    a = o.data.color_attributes["mon"]; c = np.empty(len(o.data.vertices) * 4, np.float32); a.data.foreach_get("color", c); c = c.reshape(-1, 4); c[:, 0] *= giu
    if moi is not None: c[:, 0] = np.maximum(c[:, 0], moi); c[:, 1] *= 1 - .8 * np.asarray(moi)
    a.data.foreach_set("color", c.ravel()); return o


# ================================================================== 3. vat lieu rieng: dong / giap co 'toi' (0..1) de sam dan nhu tranh
KLB = .78                                 # do kim loai cua mat soi bom: dong cu xin, con chut mau phan khuech tan nen vung khong bat den van sang


def vl(ten, kieu="dong", nen="#5E5240", cu=.42, xanh=.22, gi=.15, ban=.22, mau=0., sang=1., k=.32, toi=(.26, .22, .19), am=None, bang=None):
    """bang: cac moc (vi tri, mau sRGB) - lop dong lay mau theo thuoc tinh 'sac' (0 = nau trong khe, 1 = vang kem o song soi) thay cho mau dong ngau nhien."""
    n = Nut(ten); c, q = K._ct(n); x = K._xuoc(n); D = K._dong(n, c, q, x, cu, xanh, sang)
    if bang:
        vua, to_ = n.noise(34, 6, .62, .3), n.noise(8, 5, .6, .4); g = n.math("ADD", n.attr("sac"), n.math("ADD", n.math("MULTIPLY", n.math("SUBTRACT", vua, .5), .34), n.math("MULTIPLY", n.math("SUBTRACT", to_, .5), .30))); m = n.ramp(g, *((p, tuple(v * sang for v in srgb(h))) for p, h in bang)); m = n.mix(m, n.mix(m, (.62, .46, .30), 1., "MULTIPLY"), n.math("MULTIPLY", n.ramp(n.noise(17, 6, .7, .8), (.50, 0), (.70, 1)), .45)); m = n.mix(m, srgb("#F0DDB0"), n.math("MULTIPLY", n.math("MULTIPLY", x, .55), n.attr("sac")))
        r = n.mix(n.mix(n.ramp(vua, (.3, .44), (.7, .60)), .70, q), .32, n.math("MULTIPLY", c, .85)); D = (m, r, n.mix(n.mix(KLB, .35, q), 1., c), D[3])
    if kieu == "giap":
        S = K._sat(n, c, q, x, cu, gi, sang); u = n.mix(n.noise(23, 6, .65, .4), n.noise(130, 6, .72), .5); m = n.mix(tuple(v * .34 for v in srgb(nen)), tuple(v * 1.12 for v in srgb(nen)), n.ramp(u, (.36, 0), (.66, 1))); m = n.mix(m, srgb("#C9B07A"), n.math("MULTIPLY", c, .78)); m = n.mix(m, srgb("#8F7A52"), n.math("MULTIPLY", x, .45)); S = (n.mix(m, srgb("#0C0906"), n.math("MULTIPLY", q, .9)), S[1], S[2], S[3])
        v = n.ramp(n.math("ADD", n.attr("vang"), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(70, 4), .5), .35)), (.36, 0), (.60, 1)); m, r, mt, h = (n.mix(a, b, v) for a, b in zip(S, D))
    elif kieu == "sat": m, r, mt, h = K._sat(n, c, q, x, cu, gi, sang)
    else: m, r, mt, h = D
    t = n.math("MULTIPLY", n.attr("toi"), n.ramp(n.noise(9, 5, .6, .5), (.3, .72), (.7, 1.))); t = n.math("MULTIPLY", t, n.math("SUBTRACT", 1., n.math("MULTIPLY", c, .55))); m = n.mix(m, n.mix(m, toi, 1., "MULTIPLY"), t); r = n.math("ADD", r, n.math("MULTIPLY", t, .10))
    if am: m = n.mix(m, am, 1., "MULTIPLY")
    m, r, mt = K._phu(n, m, r, mt, q, mau, ban, None); return n.xong(m, r, mt, h, k, .0017)


def vanh(d, w, kieu="tron"):
    """Go tron chan thoai (thay vanh() cua thu vien: chan dung gay rang cua tren luoi)."""
    t = 2 * np.asarray(d, float) / w - 1; return np.where(np.abs(t) < 1, np.maximum(1 - t * t, 0) ** .72, 0.)


# ================================================================== 4. GIAP NGUC
CX, PX = 797., 391.
px = lambda x, y: (TH.ux((x - CX) / PX, 1.832 + (870 - y) / PX) * 1., TH.v(1.832 + (870 - y) / PX))          # diem anh trong chinh.png -> (u, v) tren mat giap nguc
xz = lambda x, z: (float(TH.ux(x, z)), float(TH.v(z)))
_side = lambda z, k=1.: (float(TH.lf(z)) * k, float(TH.v(z)))


def vien_nguc(b, nhan=False):
    co = [xz(0, 2.106), xz(.06, 2.109), xz(.12, 2.122), xz(.172, 2.150), xz(.212, 2.20), xz(.238, 2.26), xz(.252, 2.32), xz(.258, 2.372)]; vai = [co[-1], xz(.385, 2.342)]; nach = [vai[-1], xz(.394, 2.26), xz(.392, 2.17), xz(.402, 2.09), xz(.428, 2.022), xz(.470, 1.976), (xz(.52, 1.962)[0], TH.v(1.962)), _side(1.972, .985)]
    suon = [nach[-1], _side(1.80, .985)]; duoi = [suon[-1], xz(.462, 1.778), xz(.405, 1.738), xz(.335, 1.690), xz(.255, 1.650), xz(.165, 1.632), xz(.080, 1.645), xz(0, 1.660)]; g = lambda c: [(-p[0], p[1]) for p in c[::-1]]
    D, L = noi(g(suon), g(nach), g(vai), g(co)[:-1] + co, vai, nach, suon, duoi + g(duoi)[1:], buoc=b, nhan=True); D, L = D[::-1], np.roll(L[::-1], -1); return (D, L) if nhan else D           # nguoc kim dong ho. Doan: 0, 6 suon; 1, 5 nach; 2, 4 vai; 3 co; 7 duoi


VN, LN = vien_nguc(.006, True)
_p = lambda *a: np.array([xz(*q) for q in a])
VET = [spline(_p(*c), 30) for c in (((.395, 1.795), (.440, 1.838), (.492, 1.868)), ((-.470, 1.905), (-.442, 1.850), (-.405, 1.812)), ((-.205, 1.742), (-.150, 1.727), (-.098, 1.724)))]          # ba vet chem ngan, nong, tren nen toi canh bom


def vet_ngan(u, v):
    """-> (do cao, mep moi lo mo 0..1) cua ba vet chem ngan."""
    uv = np.stack([np.ravel(u), np.ravel(v)], 1); h, m = np.zeros(len(uv)), np.zeros(len(uv))
    for i, C in enumerate(VET):
        near = np.abs(uv - C.mean(0)).max(1) < .13
        if not near.any(): continue
        d, s = bien(uv[near], C, False); t = s / np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); g = np.interp(t, (0, .2, .7, 1), (0, 1, .8, 0)); x = d / (.0042 * g + 1e-5); h[near] += np.where(x < 1, -(1 - x) * .0036 * g, np.where(x < 2, .0008 * g * np.sin((x - 1) * np.pi), 0)); m[near] = np.maximum(m[near], np.where((x < 1.5) & (x > .5), g * .34, 0))
    return h.reshape(np.shape(u)), m.reshape(np.shape(u))


# lon bom lua do tu chinh.png (diem anh): duong giua, nua rong (px), do cao (m), so ranh, toi dau -> toi cuoi
LON = [
    ([(872, 784), (890, 771), (915, 766), (938, 774), (954, 793), (960, 816), (952, 841), (936, 863), (917, 885), (902, 906)], 6.0, .010, 2, .1, .95), ([(885, 794), (910, 800), (930, 808), (944, 823), (949, 840)], 4.5, .004, 1.5, .7, .9),
    ([(800, 850), (803, 872), (812, 890), (815, 910)], 5.5, .004, 2, .8, 1.), ([(880, 812), (886, 830), (886, 850), (891, 868), (885, 889), (874, 910)], 6, .007, 2, .5, 1.), ([(801, 815), (803, 840), (810, 862), (822, 880), (831, 899), (828, 914)], 7, .009, 2, .4, .95),
    ([(870, 785), (895, 787), (920, 790), (940, 799), (948, 811), (950, 826)], 5.5, .011, 2, .3, .7), ([(845, 772), (862, 786), (878, 802), (889, 820), (893, 842), (900, 862), (908, 880), (902, 900)], 8, .013, 2.4, .1, .9), ([(803, 790), (806, 815), (813, 838), (826, 858), (838, 876), (846, 897)], 8, .015, 2.4, .1, .7),
    ([(824, 764), (833, 782), (849, 799), (865, 815), (872, 836), (867, 857), (856, 874), (848, 892), (853, 909)], 10, .019, 3, .0, .9), ([(855, 776), (875, 788), (897, 802), (914, 818), (923, 838), (920, 860)], 10.5, .020, 3, .1, .6), ([(876, 769), (895, 760), (912, 754), (930, 761), (945, 777), (955, 796)], 6, .017, 2, .1, .3), ([(866, 776), (885, 776), (905, 774), (924, 776), (940, 788), (950, 811)], 8.5, .022, 2.5, .0, .2),
    ([(820, 775), (828, 800), (840, 822), (855, 840), (865, 858), (861, 874)], 9, .021, 2.6, .0, .4), ([(806, 766), (811, 790), (817, 812), (827, 832), (842, 848), (857, 861), (868, 872)], 11.5, .028, 3, .0, .15),
    ([(725, 783), (706, 771), (688, 762), (671, 765), (658, 781), (652, 804), (657, 829), (668, 849), (682, 871), (695, 890)], 6, .010, 2, .1, .95), ([(722, 794), (703, 799), (687, 807), (678, 821), (676, 836)], 4.5, .004, 1.5, .7, .9), ([(793, 840), (791, 862), (786, 882), (778, 900), (781, 913)], 6, .006, 2, .6, 1.),
    ([(712, 830), (706, 850), (711, 872), (723, 890), (735, 905)], 6, .008, 2, .4, 1.), ([(752, 850), (742, 862), (744, 880), (757, 897), (768, 911)], 5.5, .005, 2, .7, 1.), ([(722, 785), (700, 787), (682, 793), (670, 807), (666, 825), (670, 843)], 5.5, .011, 2, .3, .7), ([(791, 800), (789, 826), (783, 849), (772, 868), (762, 887), (766, 906)], 8.5, .014, 2.6, .1, .85),
    ([(756, 770), (738, 784), (720, 800), (708, 818), (704, 838), (698, 856), (688, 870)], 9, .017, 2.6, .0, .7), ([(772, 764), (764, 782), (748, 797), (733, 814), (725, 835), (729, 859), (741, 880), (751, 897), (749, 911)], 10, .019, 3, .0, .9), ([(742, 776), (722, 788), (703, 802), (688, 818), (680, 837), (686, 857), (698, 875)], 10.5, .020, 3, .1, .75), ([(722, 768), (705, 758), (688, 753), (672, 758), (660, 773)], 6, .017, 2, .1, .3), ([(727, 776), (710, 776), (692, 774), (675, 777), (662, 786), (653, 801)], 8.5, .022, 2.5, .0, .2),
    ([(789, 782), (786, 804), (777, 824), (762, 840), (746, 852), (734, 861)], 8, .021, 2.4, .0, .3), ([(785, 766), (780, 788), (770, 808), (756, 825), (740, 840), (726, 856)], 12, .028, 3, .0, .15), ([(797, 812), (798, 838), (795, 862), (797, 886), (796, 902)], 6, .010, 2, .85, 1.),
    # soi manh keo dai ngon bom xuong duoi, chim dan vao tam giap
    ([(730, 848), (736, 868), (751, 890), (763, 911)], 2.8, .004, 1, .7, 1.), ([(767, 880), (762, 896), (768, 914)], 2.6, .004, 1, .8, 1.), ([(788, 852), (782, 878), (775, 897), (778, 914)], 2.8, .004, 1, .7, 1.), ([(806, 860), (817, 882), (832, 899), (842, 914)], 2.8, .004, 1, .7, 1.), ([(853, 858), (850, 880), (843, 898), (847, 914)], 2.8, .004, 1, .7, 1.),
    ([(890, 864), (883, 884), (874, 902), (870, 916)], 2.8, .004, 1, .7, 1.), ([(905, 878), (898, 896), (893, 912)], 2.6, .004, 1, .8, 1.), ([(696, 862), (705, 884), (718, 901), (729, 914)], 2.8, .004, 1, .7, 1.), ([(684, 862), (696, 884), (711, 904)], 2.6, .004, 1, .8, 1.), ([(930, 862), (919, 884), (905, 903)], 2.6, .004, 1, .8, 1.),
    ([(778, 907), (788, 900), (797, 892), (806, 900), (816, 907)], 3.4, .015, 1, .0, .0)]
RONG, SOI = 1.20, .0190                  # nhan be rong lon (1.22 o ban truoc: khe rong qua); be rong mot soi lon, met
_day = lambda x, y: x + np.sign(x - CX) * max(0., 12.5 - abs(x - CX)) * float(1 - ss(790, 840, y)) * (abs(x - CX) > 2)               # hai lon giua khep lai, chi chua mot khe hep cho mat quy an ben trong


NG0, NG1 = .56, .92                       # doan ngon lon bom chim dan vao tam giap (0 = goc, 1 = ngon)
BUOC, NOC = .0009, 2.1                    # buoc luoi cua truong do cao bom; do doc toi da cua vach lon (2.1 = ~65 do): vach thoai thi anh nuong du diem, khong thanh rang cua


def mo(A, r, b=BUOC):
    """Lam mem Gauss mang (u, v), r met."""
    r = r / b; k = np.arange(-int(3 * r + 1), int(3 * r + 2)); w = np.exp(-.5 * (k / r) ** 2); w = w / w.sum(); m = k[-1]
    for ax in (0, 1): q = np.pad(A, [(m, m) if i == ax else (0, 0) for i in (0, 1)], "edge"); A = sum(w[i] * (q[i:i + A.shape[0]] if ax == 0 else q[:, i:i + A.shape[1]]) for i in range(len(k)))
    return A


def nan_bom(b=BUOC):
    """Bom lua la truong do cao tren luoi (u, v): moi lon mot vom thoai, vach nghieng NOC, ben trong chia soi lon va soi manh chay doc. Tra ve mang: H do cao, H0 do cao chua co soi, sac do sang son 0..1, canh, khe, toi, ng (ngon chim)."""
    u0 = max(abs(px(652, 800)[0]), abs(px(960, 815)[0])) + .055; v0, v1 = px(797, 930)[1], px(797, 738)[1]; nu, nv = int(2 * u0 / b) + 1, int((v1 - v0) / b) + 1; gu, gv = -u0 + b * np.arange(nu), v0 + b * np.arange(nv); O = dict(H0=np.full((nu, nv), -.05)); O.update({k: np.zeros((nu, nv)) for k in ("dh", "sac", "canh", "khe", "toi", "ng")})
    for i, (C, w, z, r, t0, t1) in enumerate(LON):
        vom = i == len(LON) - 1; g = np.random.RandomState(i + 3); m = len(C) - 1; Q = np.array([(*px(_day(x, y), y), z * (.30 + .70 * math.sin(math.pi * min(j / m * 1.25, 1.)) ** .8) * float(1 - ss(NG0, 1.02, k)) - .0045 * float(ss(NG0 + .1, 1, k)) + (.001 if k < 1 else 0)) for j, (x, y) in enumerate(C) for k in (abs(2 * j / m - 1) * .7 if vom else j / m,)]); W = np.full(len(C), w / PX * RONG) * np.interp(np.abs(Q[:, 0]), (.25, .45), (1., 1.12)); kn = np.linspace(0, 1, m + 1)
        L = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum(); n = int(np.clip(L / .002, 40, 200)); X = K._muot(spline(Q, 60), 4); X = K._muot(np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, 60), X[:, j]) for j in range(3)], 1), .02); t = np.linspace(0, 1, n); tv = .45 + .5 * np.abs(2 * t - 1) if vom else t; vu = np.interp(tv, (0, .10, .32, .54, .76, .90, 1), (.22, .90 if z > .025 else .64, 1., .95, .56, .27, .06)); Wt = np.interp(t, kn, W) * vu; Ht = np.interp(t, kn, W) * (.55 + 6 * z) * (.30 + .70 * vu)
        if np.abs(X[:, 0]).max() > .28:          # lon ngoai cung: day truc lon vao trong vua du de chan vach dung truoc vanh nach, khong leo len vanh
            Vd = np.concatenate([VN + (np.roll(VN, -1, 0) - VN) * k for k in (0, .25, .5, .75)]); a = np.arange(n); G = np.exp(-.5 * ((a[:, None] - a) * L / (n - 1) / .060) ** 2); G /= G.sum(1, keepdims=True)
            def thieu():          # con thieu bao nhieu met de chan vach cach mep nach .0235; huong day trung binh
                qd = NOC * Wt / Ht; rc = qd / np.sqrt(1 + qd * qd); q = X[:, None, :2] - Vd[None]; dq = np.hypot(q[..., 0], q[..., 1]); e = dq.argmin(1); m_ = np.clip(.0255 + rc * Wt + np.maximum(X[:, 2] + Ht * np.sqrt(1 - rc * rc), 0) / NOC - dq[a, e], 0, .03) * (np.abs(X[:, 0]) > .20); return m_, unit((unit(q[a, e]) * m_[:, None]).sum(0) + 1e-9)
            m_, hg = thieu(); X0 = X.copy()
            if m_.max() > .0005:
                ha_ = 1 - .30 * np.clip(G @ m_ / (G @ m_).max(), 0, 1); Ht = Ht * ha_; X[:, 2] *= ha_
                for _ in range(8): m_, h2 = thieu(); X[:, :2] += hg * (G @ m_)[:, None] * .8
                print("  lon %d day vao %.1f mm, con thieu %.1f mm" % (i, np.hypot(*(X - X0)[:, :2].T).max() * 1000, thieu()[0].max() * 1000))
        T = unit(np.gradient(X[:, :2], axis=0))
        R = Wt.max() + .055 / NOC; i0, i1 = np.clip(((X[:, 0].min() - R + u0) / b, (X[:, 0].max() + R + u0) / b), 0, nu - 1).astype(int); j0, j1 = np.clip(((X[:, 1].min() - R - v0) / b, (X[:, 1].max() + R - v0) / b), 0, nv - 1).astype(int); P = np.stack(np.meshgrid(gu[i0:i1], gv[j0:j1], indexing="ij"), -1); sh = P.shape[:2]; P = P.reshape(-1, 2); e = np.empty(len(P), int)
        for q in range(0, len(P), 40000): e[q:q + 40000] = ((P[q:q + 40000, None] - X[None, :, :2]) ** 2).sum(-1).argmin(1)
        D = P - X[e, :2]; l = L / (n - 1) * .5; al = (D * T[e]).sum(1); x = D[:, 1] * T[e, 0] - D[:, 0] * T[e, 1]; du = al - np.clip(al, np.where(e == 0, 0, -l * 1.5), np.where(e == n - 1, 0, l * 1.5)); d = np.hypot(x, du) + 1e-7; tt = np.clip((e + np.clip(al / (2 * l), -.5, .5)) / (n - 1), 0, 1); w_, h_, z_ = (np.interp(tt, t, A) for A in (Wt, Ht, X[:, 2])); w_ = w_ + 1e-4; r1 = d / w_ * np.where(x < 0, -1, 1); c = np.abs(r1); qd = NOC * w_ / h_; rc = qd / np.sqrt(1 + qd * qd)
        v = np.sqrt(1 - np.minimum(c, rc) ** 2); mep = z_ + h_ * np.sqrt(1 - rc * rc); h = np.where(c < rc, z_ + h_ * v, mep - NOC * (d - rc * w_)); sau = np.maximum(mep - h, 0)
        # soi lon rong hep khac nhau (n1), ranh giua cac soi co cai nong cai sau, ranh sau mo rong dan ve ngon; trong tung soi lai co 3 soi manh
        n1 = max(int(round(2 * w / PX * RONG / SOI)), 1) + (w > 8); f0, f1, f2 = g.uniform(0, 6.28, 3); be = g.uniform(.55, 1.6, n1); mc = np.r_[-1, -1 + 2 * np.cumsum(be) / be.sum()]; dr = np.r_[1., g.permutation(np.resize((1., .45, .30), n1 - 1)) if n1 > 1 else (), 1.]
        x_ = np.clip(r1 + (.11 * np.sin(2.6 * tt + f0) + .04 * np.sin(7 * tt + f1)) * (n1 > 1), -1.7, 1.7); q = np.interp(x_, np.r_[mc[0] - 1, mc, mc[-1] + 1], np.arange(-1, n1 + 2)); k_ = np.clip(np.floor(q).astype(int), -1, n1); f = np.clip(q - k_, 0, 1); ngau = g.uniform(-1, 1, 64)[k_]; j = np.clip(k_ + (f > .5), 0, n1); dj = dr[j]
        f = f ** (.86 + .12 * ngau); a = 1 - dj * np.abs(2 * f - 1) ** (2.5 - 1.45 * dj * ss(.0, .60, tt)); ws = w_ * np.r_[mc[1] - mc[0], np.diff(mc), mc[-1] - mc[-2]][k_ + 1]; q2 = np.where(ws > .017, 4, 3) * f + .25 * np.sin(5 * tt + f2 + 2 * ngau); a2 = 1 - np.abs(2 * (q2 % 1) - 1) ** 1.6; co1, co2 = ss(3 * b, 8 * b, ws), ss(7 * b, 14 * b, ws) * (.55 + .45 * np.sin(9 * tt + 3 * ngau)); v_ = 1 - ss(.92, 1.35, c)
        soi = fbm(np.stack([q * 4.5, tt * L * 16, np.full(len(q), i * 3.7)], 1), 1., 2, seed=5) * ss(4 * b, 9 * b, ws) * v_
        dh = ws * (.025 * soi + (.30 * (a - .75) + .06 * ngau * a) * co1 + .055 * (a2 - .6) * a * co2) * (.22 + .78 * v_)
        nl = g.uniform(-1, 1); sac = .08 + .66 * (a * co1 + .8 * (1 - co1)) ** 1.9 + .30 * (a2 - .60) * a * co2 - .16 * ss(.30, .03, a2) * a * co2 + .24 * (v - .62) + .13 * ngau * co1 + .06 * nl + .02 + .26 * soi; sac = np.maximum(sac, .08) * (1 - .40 * ss(.0, .012, sau)) * (.6 + .4 * v_)
        khe = np.maximum(.75 * dj * ss(.40, .0, a) * co1 * v_, .40 * ss(.001, .016, sau)); canh = ss(.90, .99, a) * co1 * ss(.35, .75, v) * (.55 + .45 * a2) * v_; toi = np.interp(tt, (0, 1), (t0, t1)); ng = np.full(len(tt), .3) if vom else tt
        S = (slice(i0, i1), slice(j0, j1)); th = h.reshape(sh) > O["H0"][S]
        for key, A in dict(H0=h, dh=dh, sac=sac, canh=canh, khe=khe, toi=toi, ng=ng).items(): O[key][S] = np.where(th, A.reshape(sh), O[key][S])
    O["H0"] = mo(np.maximum(O["H0"], -.03), .0010); O["H"] = mo(O["H0"] + mo(O["dh"], .0007), .0006); O.update({k: mo(O[k], .0008) for k in ("sac", "canh", "khe", "toi", "ng")}); bong = ss(.0008, .0085, mo(O["H0"], .0060) - O["H0"]); O["sac"] *= 1 - .42 * bong; O["khe"] = np.maximum(O["khe"], .45 * bong); O["lo"], O["hi"] = np.array((gu[0], gv[0])), np.array((gu[-1], gv[-1])); return O


MAT_Z, MAT_S, MAT_D = 2.030, .168, .120             # cao do tam mat, ti le ngang, ti le do noi: mat an sau hai lon giua


def mat_quy(k, rau=True):
    """Dau quy trong khung hien tai cua k (rong +-.30, ca sung +-.56): may xech chu V, hoc mat sau, mui det, mom gam ho nanh, sung cong, tai doi."""
    tl = k.s[0]; C = lambda *a, k=.02, k_=k, **q: k_.cau(*a, k=k * tl * 1.15, **q); L = lambda *a, k=.012, k_=k, **q: k_.loc(*a, k=k * tl * 1.15, **q)
    C((0, .09, 0), (.235, .17, .135), k=.05); C((.185, -.075, .02), (.095, .105, .085), k=.05); C((0, -.03, .06), (.12, .12, .10), k=.05)
    L([(0, .12, .13), (0, .04, .175), (0, -.03, .215), (0, -.085, .235)], [.052, .042, .046, .056], [.04, .042, .044, .036], k=.016)                                           # song mui ngan
    C((.052, -.096, .212), (.044, .034, .038), (0, 25, 24), k=.010); C((.040, -.112, .246), (.019, .012, .028), (20, 15, 28), k=.004, am=True)
    for y, z in ((.045, .172), (.010, .192), (-.022, .206)): L([(.022, y + .004, z + .014), (.050, y + .014, z - .002), (.080, y + .036, z - .040)], [.008, .012, .004], k=.006)
    C((.122, -.012, .150), (.082, .040, .070), (0, 0, 28), k=.010, am=True); C((.122, -.010, .088), (.050, .040, .040), k=.003); C((.112, -.012, .127), (.014, .020, .014), k=.002, am=True)              # hoc mat xech, con nguoi
    L([(.012, .000, .205), (.050, .022, .205), (.115, .070, .185), (.190, .130, .135), (.265, .215, .050)], [.026, .044, .048, .040, .014], [.034, .044, .044, .038, .02], k=.010)                      # may xech du
    L([(.030, .085, .175), (.080, .130, .155), (.150, .185, .105), (.195, .235, .045)], [.014, .024, .022, .006], [.018, .024, .022, .01], k=.008)
    for a in ([(.0, .06, .20), (.0, .13, .155), (.0, .22, .09)], [(.030, .11, .17), (.040, .16, .14), (.030, .24, .07)]): L(a, [.008, .010, .003], [.014, .016, .005], k=.008, am=True)
    L([(.062, -.055, .185), (.130, -.052, .140), (.195, -.075, .110), (.245, -.13, .070), (.262, -.21, .01)], [.010, .020, .024, .020, .006], k=.010)                             # go ma
    L([(.020, -.128, .245), (.070, -.108, .222), (.125, -.118, .178), (.180, -.170, .122), (.215, -.250, .06)], [.012, .018, .021, .022, .016], [.016, .02, .022, .022, .018], k=.008)     # moi tren nhech
    C((0, -.225, .125), (.150, .085, .150), k=.008, am=True)
    L([(.0, -.150, .205), (.050, -.150, .195), (.105, -.165, .155), (.150, -.200, .105)], [.022, .018, .016, .012], .020, k=.005)
    L([(.205, -.215, .055), (.175, -.300, .085), (.110, -.352, .130), (.045, -.366, .158), (0, -.368, .164)], [.024, .028, .028, .028, .030], [.03, .032, .032, .03, .03], k=.010)          # ham duoi
    C((0, -.400, .125), (.075, .042, .050), k=.02)
    L([(.082, -.150, .190), (.090, -.205, .205), (.086, -.262, .200), (.072, -.310, .182)], [.028, .025, .016, .002], k=.003); L([(.130, -.165, .145), (.137, -.210, .150), (.130, -.250, .140)], [.018, .015, .002], k=.003)       # nanh tren
    for x, d in ((.0135, .040), (.041, .036)): L([(x, -.160, .212), (x, -.175 - d * .6, .216), (x, -.180 - d, .210)], [.0140, .0128, .005], k=.002)
    L([(.112, -.335, .145), (.116, -.285, .158), (.108, -.235, .152)], [.020, .015, .002], k=.003)                                                                                       # nanh duoi
    for x in (.018, .052): L([(x, -.350, .172), (x, -.318, .176), (x, -.300, .172)], [.0145, .012, .004], k=.002)
    L([(.110, .185, .070), (.190, .262, .095), (.305, .305, .090), (.420, .285, .060), (.520, .345, .030), (.560, .385, .022)], [.052, .052, .044, .032, .015, .003], .046, ranh=0, k=.006)                      # sung
    for i in range(6): q = i / 6; x, y = np.interp(q, (0, .5, 1), (.16, .33, .47)), np.interp(q, (0, .5, 1), (.24, .30, .30)); L([(x - .012, y - .052, .10 - .06 * q), (x, y, .150 - .075 * q), (x + .012, y + .052, .10 - .06 * q)], .0075 - .003 * q, .008, k=.004, am=True)
    L([(.225, .040, .010), (.335, .090, .050), (.440, .150, .040), (.500, .175, .015)], [.050, .052, .026, .003], .020, k=.008); L([(.255, .050, .045), (.340, .092, .076), (.430, .142, .060)], [.018, .022, .004], .018, k=.004, am=True)               # tai doi
    for x, a in ((.0, 0), (.045, 6), (.090, 12), (.140, 18)) if rau else (): L([(x, -.385 + a * .003, .06), (x * 1.3, -.44, .095), (x * 1.6, -.52 + a * .002, .075), (x * 1.3, -.575 + a * .004, .02)], [.034, .036, .024, .003], .030, ranh=2, sau=.34, k=.005)


def nan_mat(v=.0009): c = (0, float(TH.v(MAT_Z)), .002); k = Khoi((0, c[1] - .100, -.012), (.112, c[1] + .070, .050), v); k.khung(c, MAT_S, MAT_D); mat_quy(k); return k.khung()


def bom_mang(k, ten, mat, S, cat=-.004, mem_=0, tho=()):
    v, q = k.mang(*tho); q = q[(v[q][:, :, 2] > cat).any(1)]; u = np.unique(q); r = np.zeros(len(v), int); r[u] = np.arange(len(u)); v, q = v[u].astype(float), r[q]; e = np.vstack([q[:, [i, (i + 1) % 4]] for i in range(4)]); v = K._lang(v, e[:, 0], e[:, 1], np.bincount(e.ravel(), minlength=len(v))[:, None][:, 0].astype(float), mem_) if mem_ else v; P, N = S(v[:, 0], v[:, 1]); o = luoi(ten, P + N * v[:, 2:], q, mat); return o, v


BOM, KM = nan_bom(), nan_mat(); bao("nan bom va mat")


def do_cao(k, mem_=0):
    H = np.nan_to_num(k.do_cao(), nan=0.).clip(0, None); H = ganh(None, H, mem_); lo = k.lo.copy(); hi = (k.lo + k.v * (k.n - 1))[:2]; lo[0] = -hi[0] if k.doi else lo[0]; return lambda u, v: K._lay(H, lo, hi, np.asarray(u, float), np.asarray(v, float))


def tra(A, r=0.):
    """Ham (u, v) -> gia tri mang A cua bom, lam mem r met."""
    A = mo(A, r) if r else A; return lambda u, v: K._lay(A, BOM["lo"], BOM["hi"], np.asarray(u, float), np.asarray(v, float))


HM = do_cao(KM); HM2 = do_cao(KM, 14); HB2 = tra(np.maximum(BOM["H0"] + .45 * BOM["dh"], 0), .0016)
LOM = [(.505, 2.075, .060, .0060), (-.47, 2.155, .052, .0055), (-.50, 1.915, .075, .0075), (.60, 1.905, .055, .0060), (-.30, 1.745, .048, .0055), (.33, 2.205, .040, .0040)]           # vet mop: u, z, ban kinh, sau


def lom(u, v):
    h = np.zeros(np.shape(u))
    for a, z, r, s in LOM: x, y = (u - a) / r, (v - TH.v(z)) / (r * .8); q = np.sqrt(x * x + y * y + .25 * x * y); h = h - s * (np.exp(-q ** 2 * 2.2) - .22 * np.exp(-((q - 1.15) / .28) ** 2))
    return h


VT = lambda u: TH.v(np.interp(np.abs(u), (0, .20, .36, .50, .64, .80), (1.80, 1.80, 1.80, 1.845, 1.885, 1.905)))          # dinh cac vom ranh gothic


def ham_nguc(u, v, d, s):
    z = TH.zv(v); au = np.abs(u); L = ve_doan(VN, LN, s); du = L == 7; ng = (L != 3) & ~du; P = np.stack([u, v, 0 * u], 1)
    r1 = vanh(d, .022) * .0095; r2 = vanh(d, .020) * .0105 + vanh(d - .027, .009) * .0045; rim = np.where(du, r2, np.where(ng, r1, 0.)); vr = np.where(du, .038, np.where(ng, .023, 0))
    f = khia_vom(u, v, 19, (0., float(TH.v(1.40))), VT, None, 2.75, 1.35, .50); w = ss(.040, .052, d) * ss(VT(u) + .03, VT(u) - .002, v); fl = -(1 - f) * w * .0125
    hh = lom(u, v) + bua(P, 26., 3) * .0011 + fbm(P, 9, 3, seed=4) * .0014
    ct, moi = vet_ngan(u, v)
    N = np.broadcast_to(A3(0, 0, 1), P.shape); c2, m2 = vet_chem(P, N, 22, (.04, .13), .0022, seed=12); hh = hh + ct + c2 * .0028 * (rim < .002)
    D_ = [a * float(TH.ux(q, z_)) for a in (1, -1) for q, z_ in ((.352, 2.30), (.350, 2.20), (.356, 2.10), (.392, 2.01), (.452, 1.938))]; ds = np.stack([D_, TH.v(np.array([2.30, 2.20, 2.10, 2.01, 1.938] * 2))], 1); dn = dinh(np.stack([u, v], 1), ds, .0085); hh = hh + dn * .0060
    nm = ss(.016, .0, d - vr) * (rim < .0012); goc = ss(1.92, 2.10, z) * ss(.24, .38, au); vang = np.maximum.reduce([(rim > .0012) * 1., (dn > .05) * 1., .24 * goc, .50 * ss(.0002, .0030, _HBL(u, v)) * ss(1.98, 1.88, z)]); toi = np.clip(.62 * ss(2.06, 1.88, z) * ss(.18, .42, au) + .06 * ss(1.86, 1.74, z) + .42 * goc + 1.2 * ss(1.99, 2.05, z) * ss(.34, .26, au), 0, 1) * (rim < .0012) * (1 - moi) * (1 - .55 * w * f ** 6)
    att = dict(vang=vang, toi=toi, ban_=.30 * (1 - f) * w * ss(1.80, 1.66, z), khe_=np.clip(np.maximum.reduce([.48 * (1 - f) ** 2 * w, .05 * _phu_bom(u, v), .75 * nm, .55 * ss(-.0006, -.0028, ct), .62 * ss(2.0, 2.06, z) * ss(.33, .26, au)]), 0, 1), moi_=np.maximum(moi, m2 * .55)); return rim + fl + hh, att


_phu_bom = lambda u, v: ss(.0004, .0050, _HBL(u, v))                # vung bong toi quanh va duoi bom
_HBL = tra(np.maximum(BOM["H0"], 0), .0060)


def nguc_cao():
    mv = vl("NenNguc", "giap", nen="#95846A", cu=.45, ban=.20, mau=.10, sang=1.36); a = tam_cao("nguc_cao", Sf, VN, .0021, .012, ham_nguc, mv); g = lambda k: (lambda c: (a.data.color_attributes[k].data.foreach_get("color", c), c.reshape(-1, 4)[:, 0])[1])(np.empty(len(a.data.vertices) * 4, np.float32)); khe, moi = g("khe_"), g("moi_"); mon2(a, khe, moi); bao("tam nguc", tris(a))
    return [a, bom_cao()]


BANG = ((.04, "#3E3022"), (.26, "#5B4932"), (.50, "#8E7B57"), (.74, "#D0BB8C"), (.96, "#F6E4BC"))
def bom_cao():
    """Ban cao cua bom: luoi do cao, son theo soi (song vang kem, suon nau), ngon chim dan vao mau tam giap."""
    H = BOM["H"]; nu, nv = H.shape; i = np.arange(nu * nv).reshape(nu, nv); ok = H > -.0145; F = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1)[ok[:-1, :-1] & ok[1:, :-1] & ok[1:, 1:] & ok[:-1, 1:]]; u = np.unique(F); r = np.zeros(nu * nv, int); r[u] = np.arange(len(u)); F = r[F]; g = {k: BOM[k].ravel()[u] for k in ("H", "sac", "canh", "khe", "toi", "ng")}; U = BOM["lo"][0] + BUOC * (u // nv); V = BOM["lo"][1] + BUOC * (u % nv); P = np.stack([U, V, g["H"]], 1)
    ng = ss(NG0 - .14, NG1 - .08, g["ng"] + .10 * fbm(P, 16, 3, seed=21)); t = np.clip(g["toi"] * .95 - .05 + .14 * fbm(P, 14, 2, seed=8), 0, 1); t = np.maximum(t, .80 * ng); h = g["H"] + .0006 * fbm(P, 45, 3, seed=9) + .0005 * bua(P, 40, 2); Q, N = Sf(U, V)
    b = luoi("bom_cao", Q + N * h[:, None], F, vl("DongBom", "giap", nen="#95846A", cu=.30, xanh=.06, ban=.06, mau=.03, toi=(.72, .65, .57), am=(1.0, .985, .97), bang=BANG)); son(b, dict(toi=t, sac=(g["sac"] * (1.10 * ss(1.72, 1.90, TH.zv(V)) + 1.42 * ss(1.90, 1.72, TH.zv(V))) - .05) * (1 - .08 * t), vang=(1 - .95 * ss(.86, 1.02, g["ng"] + .05 * fbm(P, 30, 2, seed=22))) * ss(-.004, .005, g["H"]))); paint(b, "mon", np.stack([np.clip(g["canh"] * (1 - .25 * t), 0, 1), np.clip(g["khe"], 0, 1), np.ones(len(U))], 1)); bao("bom", tris(b)); return b


def mat_cao():
    c, q = bom_mang(KM, "mat_cao", vl("DongMat", cu=.50, xanh=.12, ban=.10, sang=.46, toi=(.24, .20, .17), am=(.99, 1.0, 1.10)), Sf); son(c, dict(toi=np.clip(.66 + .45 * ss(.012, .032, np.abs(q[:, 0])) + .3 * ss(.018, .006, q[:, 2]) + .5 * ss(-.042, -.056, q[:, 1] - float(TH.v(MAT_Z))), 0, 1))); mon2(c, .95 * (1 - ss(.003, .014, q[:, 2])), giu=.30); bao("mat", tris(c)); return [c]


def mat_thap(n=900):
    """Mat quy la luoi rieng, chim giua hai lon bom."""
    c, q = bom_mang(KM, "mat", None, Sf, .001, 0, (2, 1, None, .0003)); ban_thap(c, n, False); unwrap(c, 66, .010); return c


def hs_nguc(u, v, d):
    z = TH.zv(v); r = np.where(d < .001, .0040, np.interp(d, (0, .006, .016, .024), (.0040, .0095, .0095, .001))) * (1 - (_toi_duong(_DC, u, v) < d + .004) * 1.); return np.maximum(r + lom(u, v), np.maximum(HB2(u, v), HM2(u, v) * .45) + .0015)


_DC = VN[LN == 3]
def _toi_duong(D, u, v): return np.sqrt(np.min([(u - a) ** 2 + (v - b) ** 2 for a, b in D[::2]], 0))


# ================================================================== 5. GIAP LUNG
xl = lambda x, z: (float(TH.ux(x, z, True)), float(TH.v(z)))
_sl = lambda z, k=1.: (float(TH.lb(z)) * k, float(TH.v(z)))


def vien_lung(b, nhan=False):
    co = [xl(0, 2.352), xl(.10, 2.357), xl(.19, 2.374), xl(.258, 2.392)]; vai = [co[-1], xl(.375, 2.352)]; nach = [vai[-1], xl(.398, 2.26), xl(.402, 2.17), xl(.418, 2.08), xl(.455, 2.01), (xl(.51, 1.975)[0], TH.v(1.972)), _sl(1.972, .975)]
    suon = [nach[-1], _sl(1.80, .975)]; duoi = [suon[-1], xl(.42, 1.745), xl(.30, 1.700), xl(.15, 1.672), xl(0, 1.650)]; g = lambda c: [(-p[0], p[1]) for p in c[::-1]]; D, L = noi(g(suon), g(nach), g(vai), g(co)[:-1] + co, vai, nach, suon, duoi + g(duoi)[1:], buoc=b, nhan=True); D, L = D[::-1], np.roll(L[::-1], -1); return (D, L) if nhan else D


VL, LL = vien_lung(.006, True)


def ham_lung(u, v, d, s):
    z = TH.zv(v); au = np.abs(u); L = ve_doan(VL, LL, s); P = np.stack([u, v, 0 * u + 3], 1); du = L == 7; rim = np.where(du, vanh(d, .020) * .0100 + vanh(d - .027, .009) * .0045, np.where(L != 3, vanh(d, .021) * .0090, 0)); vr = np.where(du, .038, np.where(L != 3, .022, 0))
    f = khia_vom(u, v, 13, (0., float(TH.v(1.14))), lambda u: TH.v(np.interp(np.abs(u), (0, .25, .5, .75), (2.16, 2.12, 2.02, 1.90))), None, 1.75, 1.35, .55); w = ss(.040, .052, d) * ss(.030, .046, au); fl = -(1 - f) * w * .0110
    g = np.exp(-(au / .017) ** 2) * ss(.03, .05, d); dot = np.abs(((v - TH.v(1.66)) / .052) % 1 - .5) * 2; go = g * (.008 + .007 * np.sqrt(1 - dot ** 2 * .96))          # song lung chia dot nhu dot song
    ds = np.array([(a * xl(x, z_)[0], TH.v(z_)) for a in (1, -1) for x, z_ in ((.352, 2.31), (.366, 2.21), (.376, 2.10), (.424, 2.00), (.46, 1.915), (.44, 1.80))]); dn = dinh(np.stack([u, v], 1), ds, .0085); N = np.broadcast_to(A3(0, 0, 1), P.shape); c, m = vet_chem(P, N, 26, (.05, .20), .0028, seed=31)
    h = rim + fl + go + dn * .006 + bua(P, 24., 5) * .0012 + fbm(P, 8, 3, seed=6) * .002 + c * .0035 * (rim < .002); toi = np.clip(.45 + .3 * ss(2.0, 1.75, z), 0, 1) * (rim < .0012) * (go < .003); return h, dict(vang=np.maximum.reduce([(rim > .0012) * 1., (dn > .05) * 1., (go > .004) * 1.]), toi=toi, khe_=np.clip(np.maximum.reduce([.7 * (1 - f) ** 2 * w, .7 * ss(.016, 0, d - vr) * (rim < .0012), .75 * ss(.036, .018, au) * (go < .004) * ss(.03, .05, d)]), 0, 1), moi_=m * .6)


def doc(o, k): c = np.empty(len(o.data.vertices) * 4, np.float32); o.data.color_attributes[k].data.foreach_get("color", c); return c.reshape(-1, 4)[:, 0]
def lung_cao(): a = tam_cao("lung_cao", Sb, VL, .0032, .012, ham_lung, vl("NenLung", "giap", nen="#5C503C", cu=.5, ban=.3, mau=.12)); mon2(a, doc(a, "khe_"), doc(a, "moi_")); return [a]
def hs_lung(u, v, d): z = TH.zv(v); r = np.interp(d, (0, .006, .016, .024), (.004, .0095, .0095, .0)); r = np.where((z > 2.30) & (np.abs(u) < .24), 0, r); return np.maximum(r, np.interp(np.abs(u), (0, .012, .03), (.013, .008, 0)))


# ================================================================== 6. VONG CO, RANG THU, CHOT QUY
Pf, Pb = lambda x, z: Sf(np.array([xz(x, z)[0]]), np.array([xz(x, z)[1]]))[0][0], lambda x, z: TH.P(np.array([1 - .5 * TH.ux(x, z, True) / TH.lb(z)]), np.array([z]))[0]
_CO = [Pf(*q) for q in ((0, 2.106), (.06, 2.109), (.12, 2.122), (.172, 2.150), (.212, 2.20), (.238, 2.26), (.252, 2.32), (.260, 2.375))] + [Pb(*q) for q in ((.262, 2.402), (.248, 2.392), (.19, 2.374), (.10, 2.357), (0, 2.352))]
CV = spline(np.vstack([[_CO[1] * (-1, 1, 1)], _CO, [_CO[-2] * (-1, 1, 1)]]), 1400); _i0, _i1 = np.argmin(np.abs(CV[:300, 0])), 1100 + np.argmin(np.abs(CV[1100:, 0])); CV = CV[_i0:_i1 + 1]; CV[0, 0] = CV[-1, 0] = 0.; _l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(CV, axis=0), axis=1))]; LCO = _l[-1]; CV = np.stack([np.interp(np.linspace(0, LCO, 700), _l, CV[:, i]) for i in range(3)], 1); CV[1:-1] = .25 * CV[:-2] + .5 * CV[1:-1] + .25 * CV[2:]
_T = unit(np.gradient(CV, axis=0)); _T[0] = _T[-1] = (1, 0, 0); _T[-1] = (-1, 0, 0); _tam = A3(0, -.20, 2.4); _h = (_tam - CV) * (1, 1, 0); _E = unit(unit(_h) * .52 + A3(0, 0, .85)); _E = unit(_E - _T * (_E * _T).sum(1)[:, None]); _N = np.cross(_T, _E)


def Sco(q, z):
    """Vong co: q 0..1 tu giua truoc vong ben trai boss ra sau; z = do cao doc vanh (0 = mep giap nguc)."""
    j = np.clip(np.asarray(q, float), 0, 1) * 699; i = np.clip(j.astype(int), 0, 698); f = (j - i)[..., None]; L = lambda A: A[i] * (1 - f) + A[i + 1] * f; N = unit(L(_N)); return L(CV) + L(_E) * np.asarray(z)[..., None] + N * .006, N


CO0, CO1 = -.020, .046
def ham_co(a, b, H, q):
    P = np.stack([a, b, 0 * a + 7], 1); t = H - b; r = vanh(t, .017) * .0085; g = vanh(b - .031, .006) * .003; h = r + g - .004 * ss(.030, .024, b) + fbm(P, 30, 3, seed=2) * .0006; c, m = vet_chem(P, np.broadcast_to(A3(0, 0, 1), P.shape), 14, (.02, .05), .0016, seed=5)
    return h + c * .0016, dict(vang=np.maximum((r > .001) * 1., (g > .0006) * .9), toi=.5 * ss(.05, .02, b), khe_=np.maximum(.95 * ss(.028, .022, b), .7 * ss(.012, 0, t - .018) * (t > .017)))
def co_cao(): o = dai_cao("co_cao", Sco, np.linspace(0, 1, 640), lambda q: 0 * q + CO0, lambda q: 0 * q + CO1, 52, .010, ham_co, vl("VongCo", "giap", nen="#4C4B42", cu=.5, xanh=.5, ban=.25)); mon2(o, doc(o, "khe_")); return [o]
co_thap = lambda: dai_thap("co", Sco, np.r_[np.linspace(0, .36, 13), np.linspace(.36, 1, 13)[1:]], lambda q: 0 * q + CO0, lambda q: 0 * q + CO1, [lambda H: 0 * H, lambda H: 0 * H + .026, lambda H: H - .018, lambda H: H - .009, lambda H: H], lambda a, b, H, q: np.where(b > H - .001, .002, np.where(b > H - .012, .0085, -.001)), .012)


def rang_cao(i):
    """Mot rang thu nho (he phang: x ngang, y len, z ra), ban cao."""
    o = ellipsoid("rang_cao%d" % i, (0, 0, 0), (1, 1, 1), seg=40); r = np.random.RandomState(i + 4); a, b, c = r.uniform(.92, 1.08, 3)

    def f(P, N): x, y, z = P.T; y1 = np.sign(y) * np.abs(y) ** .8; k = 1 - .34 * ss(.2, -1., y) + .10 * ss(.4, 1, y); return np.stack([x * .0076 * a * k, y1 * .0142 * b - .001 * (1 - y), np.abs(z) ** .85 * np.sign(z) * .0082 * c * (1 - .35 * ss(.1, -1, y)) + .0005], 1)
    deform(o, f); P = verts(o); deform(o, lambda P, N: P + N * (fbm(P, 160, 3, seed=i) * .0007 - .0009 * np.exp(-((P[:, 1] - .007) / .0012) ** 2))[:, None]); o.data.materials.append(vl("Rang", cu=.55, xanh=.35, ban=.2, sang=.92)) if not bpy.data.materials.get("Rang") else o.data.materials.append(bpy.data.materials["Rang"]); mon2(o, .8 * ss(.0035, .0, P[:, 2])); return o


def rang_thap(i):
    X = [(-.0078, .0142, -.002), (.0078, .0142, -.002), (.0058, -.0162, -.002), (-.0058, -.0162, -.002), (-.0048, .0105, .0080), (.0048, .0105, .0080), (.0030, -.0110, .0062), (-.0030, -.0110, .0062)]; F = [(4, 7, 6, 5), (0, 4, 5, 1), (1, 5, 6, 2), (2, 6, 7, 3), (3, 7, 4, 0)]; return mesh("rang%d" % i, X, F, uv=[(X[q][0], X[q][1]) for f in F for q in f])


def chot(v=.0009):
    """Chot giu ao choang: dau quy ngam khoen tron, nu tron tren dinh."""
    k = Khoi((0, -.086, -.012), (.074, .080, .060), v); k.cau((0, .002, -.008), (.043, .046, .013), k=.004); k.khung((0, .004, .004), .150, .185); mat_quy(k, False); k.khung(); k.cau((0, .062, .012), (.0155, .0140, .0150), k=.004); k.loc([(-.0, .047, .010), (.010, .049, .012), (.017, .052, .006)], [.0055, .005, .003], k=.002)
    a = np.linspace(0, np.pi, 24); k.loc([(math.sin(t) * .0225, -.0505 + math.cos(t) * .0240, .0330 + .012 * ss(0, .5, t / np.pi)) for t in a], .0052, .0052, tho=True, k=.0010); return k


# ================================================================== 7. HAI LOP BUNG RANH GOTHIC
BU = Vong([1.46, 1.55, 1.64, 1.70, 1.75, 1.80, 1.88], [.412, .413, .416, .421, .436, .460, .500], [-.360, -.366, -.374, -.388, -.415, -.450, -.500], [.345, .345, .338, .332, .328, .326, .324], [.02, .02, .01, 0, -.02, -.03, -.05])
lop = lambda off: (lambda q, z: (lambda N: (BU.P(q, z) + N * off, N))(BU.N(q, z)))
LOP = dict(a=(lop(0.), lambda q: mem(np.abs(q), (0, .14, .30, .5, .75, 1), (1.590, 1.622, 1.668, 1.690, 1.672, 1.655)), lambda q: mem(np.abs(q), (0, .3, .5, 1), (1.78, 1.80, 1.845, 1.80))),
           b=(lop(-.013), lambda q: mem(np.abs(q), (0, .5, 1), (1.525, 1.575, 1.560)), lambda q: mem(np.abs(q), (0, .5, 1), (1.68, 1.755, 1.73))))


def ham_bung(a, b, H, q):
    P = np.stack([a, b, 0 * a + 11], 1); n = .0465; t = (a / n + .5) % 1 * 2 - 1; r = vanh(b, .015) * .0070 + vanh(b - .019, .006) * .003; y = b - .030 - n * .55 * (np.abs(t) ** 1.8); w = ss(0, .006, y); f = np.abs(t) ** 1.35; c, m = vet_chem(P, np.broadcast_to(A3(0, 0, 1), P.shape), 16, (.03, .10), .0022, seed=9)
    return r - (1 - f) * w * .0085 + bua(P, 28., 8) * .0010 + fbm(P, 9, 3, seed=14) * .0012 + c * .0026, dict(vang=(r > .0008) * 1., toi=.45 * (r < .0008) + .25 * ss(.10, .16, b), khe_=np.clip(np.maximum.reduce([.65 * (1 - f) ** 2 * w, .75 * ss(.032, .024, b) * (b > .0245), ss(H - .075, H - .02, b)]), 0, 1), moi_=m * .5)


def bung_cao(k): S, zb, zt = LOP[k]; o = dai_cao("bung_cao_" + k, S, np.linspace(0, 1, 620), zb, zt, 96, .009, ham_bung, vl("NenBung" + k, "giap", nen="#5A4A34", cu=.5, ban=.28, mau=.05)); mon2(o, doc(o, "khe_"), doc(o, "moi_")); return [o]
bung_thap = lambda k: dai_thap("bung_" + k, LOP[k][0], np.r_[np.linspace(0, .5, 13), np.linspace(.5, 1, 9)[1:]], LOP[k][1], LOP[k][2], [lambda H: 0 * H, lambda H: 0 * H + .0075, lambda H: 0 * H + .020, lambda H: H * .55, lambda H: H], lambda a, b, H, q: np.where(b < .001, .003, np.where(b < .012, .0070, 0.)), .012)


# ================================================================== 8. DAI LUNG CHAM + DA LOT
DL = Vong([1.36, 1.44, 1.50, 1.58, 1.64, 1.72], [.470, .468, .468, .470, .468, .460], [-.424, -.420, -.415, -.409, -.404, -.398], [.418, .418, .418, .416, .412, .405], [.02] * 6, 2.3)
Sd = lambda q, z: (DL.P(q, z), DL.N(q, z))
zb_d = lambda q: mem(np.abs(q), (0, .052, .109, .160, .217, .265, .325, .5, .75, 1), (1.402, 1.424, 1.452, 1.479, 1.508, 1.530, 1.552, 1.570, 1.545, 1.532))
zt_d = lambda q: mem(np.abs(q), (0, .11, .20, .30, .5, .75, 1), (1.624, 1.622, 1.634, 1.652, 1.668, 1.664, 1.660))


_q = lambda x, y: ((x - 705) * .00064, (520 - y) * .00064)          # diem anh cua ban phong to dai lung trong chinh.png -> (a doc dai, b tu mep duoi) met
NUT = [([(636, 372), (668, 352), (705, 346), (744, 356), (792, 388), (868, 402)], 4.2), ([(772, 362), (742, 350), (705, 346), (660, 360), (600, 384), (520, 394)], 3.6), ([(702, 346), (686, 298), (664, 250), (656, 222)], 4.4), ([(708, 346), (730, 296), (746, 250), (758, 224)], 4.2),          # canh cung om nu, hai than chu V
    ([(692, 336), (658, 318), (640, 288), (622, 262), (588, 252), (556, 268), (548, 296), (570, 314), (598, 306), (604, 286)], 3.7), ([(632, 280), (612, 316), (584, 340), (566, 372)], 3.3), ([(560, 262), (536, 250), (516, 262)], 2.8), ([(588, 252), (596, 232), (586, 216)], 2.6),          # nut trai
    ([(722, 334), (756, 312), (776, 284), (790, 256), (824, 250), (858, 266), (872, 294), (852, 316), (824, 308), (816, 288)], 3.8), ([(780, 284), (800, 322), (834, 348), (862, 366)], 3.6), ([(862, 266), (886, 254), (900, 268)], 2.7), ([(818, 250), (806, 230), (816, 214)], 2.6),          # nut phai
    ([(500, 254), (468, 276), (456, 314), (470, 350), (506, 368), (534, 356)], 3.4), ([(928, 250), (958, 278), (968, 316), (952, 352), (918, 370), (892, 356)], 3.5), ([(452, 236), (424, 266), (414, 310), (426, 352), (448, 376)], 2.6), ([(972, 232), (1000, 268), (1008, 312), (996, 352), (972, 378)], 2.7),
    ([(460, 352), (493, 364), (531, 386), (579, 396), (636, 392)], 2.3), ([(774, 396), (807, 390), (845, 400), (880, 394)], 2.3), ([(764, 305), (793, 354), (817, 372), (845, 370), (862, 348), (856, 320)], 2.6), ([(503, 262), (497, 300), (512, 345)], 2.2), ([(588, 293), (617, 270), (648, 262), (668, 276)], 2.4), ([(912, 268), (924, 300), (914, 334)], 2.1)]          # net phu lam hoa van roi hon nhu tranh          # cung chu C hai ben, mo ra ngoai


def nut_dai(a, b, q0, rong=1.14):
    """Nut hoa gothic noi thap giua dai, rong ~.38 m: 0..1."""
    uv = np.stack([a, b + zb_d(q0) - zb_d(0.)], 1); r = np.zeros(len(uv)); k = np.nonzero((np.abs(a) < .21) & (b > .02))[0]; q = uv[k]; h = np.zeros(len(k)); g = np.random.RandomState(6)
    for C, w in NUT:
        C = spline(np.array([_q(*p) for p in C]), 40); C = C + .0010 * np.stack([fbm(np.c_[C * 40, np.full(40, g.uniform(0, 50))], 1., 2, seed=j) for j in (3, 4)], -1); d, s = bien(q, C, False); t = s / np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); w = w * .00138 * rong * np.interp(t, (0, .15, .8, 1), (.75, 1.1, .95, .55)) * (1 + .22 * np.sin(t * 19 + g.uniform(0, 6))); h = np.maximum(h, np.clip(1 - (d / w) ** 2, 0, None) ** .6 * (.85 + .15 * np.sin(t * 9)))
    for x, y, R in ((655, 214, .0068), (759, 215, .0064), (586, 210, .0040), (817, 208, .0040), (705, 300, .0046), (512, 268, .0036), (904, 274, .0036)): d = np.hypot(*(q - _q(x, y)).T) / (R * 1.15); h = np.maximum(h, np.sqrt(np.clip(1 - d * d, 0, None)))
    d = np.hypot((q[:, 0] - _q(705, 0)[0]) / 1.12, q[:, 1] - _q(0, 420)[1]); h = np.maximum(h, np.where(d < .0120, .95 * np.sqrt(np.clip(1 - (d / .0120) ** 2, 0, None)), np.clip(1 - ((d - .0178) / .0040) ** 2, 0, None) ** .6)); r[k] = h; return r


def ham_dai(a, b, H, q):
    P = np.stack([a, b, 0 * a + 17], 1); aa = np.abs(a); t = H - b; r = vanh(b, .027) * .0115; rt = vanh(t, .012) * .0050; c = nut_dai(a, b, q); vien_c = ss(.02, .55, nut_dai(a, b, q, 2.3)) * (1 - ss(.02, .30, c)); f = ss(.030, .036, b) * ss(.016, .022, t)
    e, mc = vet_chem(P, np.broadcast_to(A3(0, 0, 1), P.shape), 20, (.03, .09), .0020, seed=41); vom = np.exp(-((b - .5 * H) / (.42 * H)) ** 2) * .0022          # ban dai tron, hoi phong, chi con vet bua va gi dong
    h = r + rt + vom * f + c * .0044 * f - vien_c * .0008 * f + bua(P, 26., 9) * .0012 * f + fbm(P, 8, 3, seed=15) * .0014 + e * .0020; quanh = ss(.24, .14, aa) * f          # nen quanh nut hoa hoi do nau
    vg = np.maximum.reduce([(r > .0012) * 1., (rt > .0010) * .45, .52 * ss(.12, .55, c) * f]); mep = ss(.019, .009, b) * (r > .001)          # chi goc duoi cua vanh bat sang
    return h, dict(vang=vg, toi=np.clip(.52 * (1 - ss(.05, .3, c) * .9) * f + .18 * ss(.45, .80, aa) + .50 * (rt > .001) + .38 * (r > .0012) * (1 - mep), 0, 1), khe_=np.clip(np.maximum.reduce([.34 * quanh * ss(.30, .02, c), .80 * vien_c * f, .85 * ss(.0355, .0275, b) * (b > .0262), .8 * ss(.016, 0, t - .011) * (t > .011)]), 0, 1), moi_=mc * .35, nut_=c)


def dai_lung_cao(): o = dai_cao("dai_cao", Sd, np.linspace(-1, 1, 1500), zb_d, zt_d, 118, .012, ham_dai, vl("NenDai", "giap", nen="#6E563A", cu=.62, ban=.22, mau=.06, xanh=.22, sang=.95, toi=(.38, .32, .27))); mon2(o, doc(o, "khe_"), doc(o, "moi_"), giu=.85 - .35 * doc(o, "nut_")); return [o]
_qd = np.r_[np.linspace(0, .28, 11), np.linspace(.28, .60, 9)[1:], np.linspace(.60, 1, 8)[1:]]
dai_lung_thap = lambda: dai_thap("dai", Sd, np.r_[-_qd[:0:-1], _qd], zb_d, zt_d, [lambda H: 0 * H, lambda H: 0 * H + .0125, lambda H: 0 * H + .0275, lambda H: .0275 + (H - .0415) * .5, lambda H: H - .013, lambda H: H - .006, lambda H: H], lambda a, b, H, q: np.where((b < .001) | (b > H - .001), .0035, np.where(b < .015, .0115, np.where(b > H - .010, .0050, np.where(b < .030, .0008, .0020 + .0015 * (np.abs(a) < .20))))), .014)
DA_ = Vong([1.36, 1.44, 1.56, 1.72], [.452, .452, .452, .445], [-.396, -.394, -.388, -.380], [.402, .402, .400, .392], [.02] * 4, 2.3); Sda = lambda q, z: (DA_.P(q, z), DA_.N(q, z)); zb_a, zt_a = lambda q: zb_d(q) + .032, lambda q: mem(np.abs(q), (0, .5, 1), (1.622, 1.690, 1.682))


def ham_da(a, b, H, q):
    P = np.stack([a, b, 0 * a + 23], 1); d = np.minimum(b, H - b); return -.004 * ss(.006, 0, d) + fbm(P, 22, 4, seed=3) * .0016 - .0018 * ss(.55, .85, ridged(P * (1, 3, 1), 16, 3, seed=8)), dict(khe_=.35 + 0 * a)


def da_cao(): o = dai_cao("da_cao", Sda, np.linspace(0, 1, 860), zb_a, zt_a, 90, .030, ham_da, da("DaLot", "den", cu=.35, ban=.20, sang=.42)); mon2(o, doc(o, "khe_")); return [o]          # da tron gan den, khong dinh, mep duoi nam cao hon vanh dai .03 m nen nhin truoc khong thay
da_thap = lambda: dai_thap("da", Sda, np.r_[np.linspace(0, .5, 11), np.linspace(.5, 1, 9)[1:]], zb_a, zt_a, [lambda H: 0 * H, lambda H: H * .5, lambda H: H], lambda a, b, H, q: 0 * b, .030, .35)


# ================================================================== 9. AO LOT XICH: than (nua trai, soi guong), o vai, co
AO_ = Vong([1.28, 1.42, 1.55, 1.64, 1.70, 1.76, 1.85, 1.95, 2.05, 2.13, 2.20, 2.28, 2.35, 2.42, 2.47], [.376, .394, .390, .388, .390, .402, .468, .510, .520, .513, .500, .470, .412, .315, .200],
           [-.285, -.330, -.345, -.350, -.358, -.385, -.500, -.585, -.574, -.534, -.474, -.376, -.258, -.118, -.022], [.345, .350, .325, .312, .304, .298, .294, .294, .298, .302, .300, .286, .258, .192, .112], [.020, .020, .010, .000, -.01, -.03, -.055, -.06, -.06, -.06, -.05, -.04, -.02, .010, .035])
def Sao(q, z): N = AO_.N(q, z); return AO_.P(q, z), N
ZA0, ZA1 = 1.30, 2.462
VAI = spline([(.26, -.09, 2.05), (.37, -.092, 2.185), (.47, -.096, 2.285), (.555, -.098, 2.312), (.64, -.082, 2.262)], 60); _tv, _nv, _bv = frames(VAI, (0, 1, 0)); RV = np.interp(np.linspace(0, 1, 60), (0, .25, .5, .75, 1), (.235, .198, .168, .150, .140))
GAY = spline([(0, -.02, 2.20), (0, -.13, 2.325), (0, -.26, 2.415), (0, -.39, 2.455), (0, -.50, 2.470)], 60); _tg, _ng, _bg = frames(GAY, (0, 1, 0)); RG = np.interp(np.linspace(0, 1, 60), (0, .3, .6, 1), (.215, .188, .170, .160))


def ong(C, T, N, B, R):
    """Mat ong: q 0..1 quanh truc, z 0..1 doc truc."""
    def S(q, z):
        j = np.clip(np.asarray(z, float), 0, 1) * (len(C) - 1); i = np.clip(j.astype(int), 0, len(C) - 2); f = (j - i)[..., None]; L = lambda A: A[i] * (1 - f) + A[i + 1] * f; r = R[i] * (1 - f[..., 0]) + R[i + 1] * f[..., 0]; a = 2 * np.pi * np.asarray(q); n = L(N) * np.cos(a)[..., None] + L(B) * np.sin(a)[..., None]; return L(C) + n * r[..., None], unit(n)
    return S


Sv, Sg = ong(VAI, _tv, _nv, _bv, RV), ong(GAY, _tg, _ng, _bg, RG)
VX = .0145                                  # buoc vong xich


def vai_lung_cao():
    """Vai den lo ra ngay duoi dai lung (z 1.28..1.53): nep ngang chung xuong, nep doc mem, soi tho."""
    q, z = np.linspace(0, 1, 760), np.linspace(1.285, 1.53, 190); Q, Z = np.meshgrid(q, z); P, N = Sao(Q.ravel(), Z.ravel()); u, v = (Q * 1.72).ravel(), Z.ravel(); X = np.stack([u, v, 0 * u], 1); w = fbm(X, 4, 3, seed=61); a = ridged(np.stack([u * 1.1 + .35 * w * .2, v * 3.4 + .5 * u + .25 * w, 0 * u], 1), 4.2, 3, seed=62); b_ = np.sin(u * 46 + 5 * w + 9 * v)
    h = .0130 * ss(.45, .95, a) + .0045 * b_ * ss(1.52, 1.40, v) + .0035 * fbm(X, 16, 3, seed=63) - .004; i = np.arange(len(q) * len(z)).reshape(len(z), -1); F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); o = luoi("vai_lung_cao", P + N * (h * ss(1.53, 1.50, v))[:, None], F, xich("VaiLung", "vai", ban=.40, sang=.55)); mon2(o, np.clip(.25 + .65 * ss(.0015, -.0045, h), 0, 1), giu=.35); return o


def ao_cao():
    q, z = np.linspace(0, 1, 740), np.r_[np.linspace(1.515, 1.62, 16)[:-1], TH.zv(np.linspace(TH.v(1.62), TH.v(ZA1), 420))]; Q, Z = np.meshgrid(q, z); P, N = Sao(Q.ravel(), Z.ravel()); u = (Q * 2 * .86).ravel(); v = TH.v(Z.ravel()); w = fbm(np.stack([u, v, 0 * u], 1), 3, 2, seed=77)
    n = A3(.50, -.09, 2.02); r = np.linalg.norm(P - n, axis=1); g = np.arctan2(P[:, 1] - n[1], P[:, 2] - n[2]); h = .010 * ss(.42, .10, r) * ss(.09, .21, r) * np.sin(g * 5 + 9 * r + 2.2 * w) + .006 * np.sin(v * 34 + 6 * w + 2 * np.cos(u * 4)) * ss(.05, .3, r); h = (h + fbm(P, 6, 3, seed=70) * .006) * (.35 + .65 * ss(1.55, 1.80, P[:, 2])); i = np.arange(len(q) * len(z)).reshape(len(z), -1); F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4)
    o = luoi("ao_cao", P + N * h[:, None], F, xich("XichAo", "xich", ban=.40, sang=.55)); vong_xich(o, u / VX, v / VX, .0030); mon2(o, np.clip(.35 + .45 * ss(-.002, -.009, h) + .35 * ss(2.10, 2.22, P[:, 2]) * (np.abs(P[:, 0]) < .26), 0, 1)); return [o, vai_lung_cao()]


def ong_cao(ten, S, L, na, nz, mat, kieu):
    q, z = np.linspace(0, 1, na, False), np.linspace(0, 1, nz); Q, Z = np.meshgrid(q, z); Q, Z = Q.ravel(), Z.ravel(); P, N = S(Q, Z); a = Q * 2 * np.pi
    if kieu == "vai": h = .009 * np.sin(Z * 26 + 1.6 * np.sin(a * 2 + 1) + .8 * np.sin(a * 3)) * ss(0, .2, Z) + fbm(P, 7, 3, seed=71) * .007
    else: h = .0075 * np.sin(Z * 21 + 1.3 * np.sin(a * 2) + .9 * np.sin(a * 3 + 2)) + fbm(P, 8, 3, seed=72) * .008 - .0022 * (np.exp(-(((a * 14 / 6.2832) % 1 - .5) / .06) ** 2))
    i = np.arange(na * nz).reshape(nz, na); i = np.c_[i, i[:, :1]]; F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); t = (P[F[len(F) // 2]]); huong = np.sign(np.cross(t[1] - t[0], t[3] - t[0]) @ N[F[len(F) // 2][0]]); F = F if huong > 0 else F[:, ::-1]
    o = luoi(ten, P + N * h[:, None], F, mat)
    if kieu == "vai": vong_xich(o, np.round(L[0] / VX) * Q, L[1] / VX * Z, .0030)
    mon2(o, .30 + .5 * ss(-.002, -.009, h)); return [o]


NZ_VAI = (0, .10, .20, .30, .40, .49, .58, .67, .76, .84, .92, 1)          # 12 vong: o nach du vong de gian deu khi gio tay


def trong_so_vai(v, f, s):
    """O vai: spine_03 -> clavicle -> upperarm rai het chieu dai do THEO TUNG DUONG DOC, nen mat duoi (dai hon) bat dau chuyen tu |x| ~ .42; vanh ngoai chi theo canh tay mot nua, ong tay cua phan tay truot ben ngoai."""
    na = 36; q, z = np.arange(na) / na, np.linspace(0, 1, 56); Q, Z = np.meshgrid(q, z); M = Sv(Q.ravel(), Z.ravel())[0]; l = np.r_[np.zeros((1, na)), np.cumsum(np.linalg.norm(np.diff(M.reshape(56, na, 3), axis=0), axis=2), 0)]; T = (l / l[-1:]).ravel()
    P = verts(v) * (f, 1, 1); t = T[np.argmin(((P[:, None] - M[None]) ** 2).sum(-1), 1)]; up = .5 * ss(.10, 1, t); sp = np.minimum(1 - ss(0, .96, t), 1 - up); set_weights(v, ["spine_03", "clavicle_" + s, "upperarm_" + s], np.stack([sp, 1 - sp - up, up], 1))


def ong_thap(ten, S, na, nz, L, lat):
    q, z = np.linspace(0, 1, na + 1), np.asarray(nz, float); Q, Z = np.meshgrid(q, z); P, N = S(Q.ravel(), Z.ravel()); n = na + 1; F = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(len(z) - 1) for j in range(na)]; F = [f[::-1] for f in F] if lat else F; o = mesh(ten, P, F, uv=[(Q.ravel()[i] * L[0], Z.ravel()[i] * L[1]) for f in F for i in f])
    m = o.modifiers.new("w", "WELD"); m.merge_threshold = 1e-5; return apply(o)


def ao_thap(tren=False):
    """Ao lot nua trai: manh duoi (nen vung khuat sau giap) va manh tren (co, vai) mo UV rieng."""
    z = [2.06, 2.14, 2.22, 2.29, 2.35, 2.40, 2.44, 2.462] if tren else [1.30, 1.40, 1.50, 1.60, 1.67, 1.74, 1.82, 1.90, 1.98, 2.06]; q = np.r_[np.linspace(0, .26, 6), np.linspace(.26, .74, 11)[1:], np.linspace(.74, 1, 6)[1:]]; Q, Z = np.meshgrid(q, z); Q, Z = Q.ravel(), Z.ravel(); P, N = Sao(Q, Z); n = len(q); m = len(z); F = [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(m - 1) for j in range(n - 1)]
    if tren: U = np.where(Q <= .5, (Q - .5) * 2 * AO_.lf(Z), (Q - .5) * 2 * AO_.lb(Z)); W = AO_.v(Z)
    else: U = np.interp(Q, (0, .27, .73, 1), (0, .14, .86, 1)) * 1.25; W = np.interp(TH.v(Z), (TH.v(1.30), TH.v(1.315), TH.v(1.50), TH.v(1.60), TH.v(2.06)), (0, .012, .17, .185, .75))
    return mesh("ao", P, F, uv=[(U[i], W[i]) for f in F for i in f])


def lot_trong():
    """Lop da toi lot mat trong giap truoc va lung: nhin xuyen o nach khong thay thung."""
    R = []
    for S, D in ((Sf, vien_nguc(.05)), (Sb, vien_lung(.05))): o = tam_thap("lot", S, D, lambda u, v, d: 0 * u - .010, (), .11, .001); o.data.flip_normals(); R.append(o)
    return R


# ================================================================== 10. DAY DA + KHOA (mau phang, dat nhieu cho)
DAY_L, DAY_R = .150, .0205
def day_cao():
    D = noi([(-DAY_L, -DAY_R), (DAY_L - .022, -DAY_R)], [(DAY_L - .022, -DAY_R), (DAY_L - .006, -DAY_R * .55), (DAY_L, 0), (DAY_L - .006, DAY_R * .55), (DAY_L - .022, DAY_R)], [(DAY_L - .022, DAY_R), (-DAY_L, DAY_R)], [(-DAY_L, DAY_R), (-DAY_L, -DAY_R)], buoc=.004)

    def h(u, v, d, s):
        P = np.stack([u, v, 0 * u + 31], 1); ch = np.exp(-((d - .0045) / .0010) ** 2) * ss(.2, .5, np.abs((s / .0085) % 1 - .5) * 2); lo = np.min([np.hypot(u - x, v) for x in (.045, .070, .095, .120)], 0); dn = dinh(np.stack([u, v], 1), [(-.132, 0), (-.112, 0)], .0065)
        return -.0022 * ss(.0035, 0, d) - .0010 * np.exp(-((d - .0045) / .0018) ** 2) + .0013 * ch - .004 * ss(.0042, .0030, lo) + dn * .0045 + fbm(P, 40, 4, seed=5) * .0010 - .0010 * ss(.5, .85, ridged(P * (3, 1, 1), 26, 3, seed=6)), dict(dn_=(dn > .1) * 1., khe_=np.clip(np.maximum(ss(.0055, .0030, lo), .7 * np.exp(-((d - .0045) / .0018) ** 2)), 0, 1))
    m = da("DaDay", "nau", cu=.7, ban=.35, sang=.60); a = tam_cao("day_cao", phang, D, .0011, .0045, h, m); a.data.materials.append(vl("KhoaDong", cu=.40, xanh=.25, ban=.15)); t = doc(a, "dn_"); f = np.empty(len(a.data.polygons) * 4, np.int32); a.data.polygons.foreach_get("vertices", f); a.data.polygons.foreach_set("material_index", (t[f.reshape(-1, 4)].min(1) > .5).astype(np.int32)); mon2(a, doc(a, "khe_"))
    k = Khoi((-.065, -.036, -.006), (.060, .036, .016), .0009, False); R = [(-.022, -.028), (.0, -.0295), (.022, -.028), (.0245, 0), (.022, .028), (0, .0295), (-.022, .028), (-.0245, 0), (-.022, -.028)]; k.loc([(x, y, .0065) for x, y in R], [.0048, .0056, .0048, .0044, .0048, .0056, .0048, .0044, .0048], .0042, tho=True, k=.0015); k.loc([(-.022, 0, .0085), (0, 0, .0105), (.026, .0005, .0095)], [.0030, .0032, .0022], k=.001)
    for y in (.028, -.028):
        for x in (.022, -.022): k.cau((x, y, .0068), (.0066, .0066, .0050), k=.002)
    k.loc([(.043, -.0255, .0015), (.043, -.0245, .0060), (.043, 0, .0068), (.043, .0245, .0060), (.043, .0255, .0015)], .0060, .0022, tho=True, k=.001); b = luoi("khoa_cao", *k.mang(), bpy.data.materials["KhoaDong"]); mon2(b); return [a, b]


def day_thap():
    xs = [-DAY_L, -.10, -.035, 0., .035, .09, DAY_L - .020, DAY_L]; ys = [DAY_R] * 7 + [.006]; V, U = [], []
    for x, y in zip(xs, ys): V += [(x, -y, -.0045), (x, -y, -.0006), (x, y, -.0006), (x, y, -.0045)]; U += [(x, -y - .004), (x, -y), (x, y), (x, y + .004)]
    F = [(i * 4 + j, (i + 1) * 4 + j, (i + 1) * 4 + j + 1, i * 4 + j + 1) for i in range(7) for j in range(3)]; Q = [[U[i] for i in f] for f in F]; n = len(V)
    # khung khoa: 8 canh, moi canh 3 mat (ngoai, tren, trong)
    R = [(-.024, -.0305), (.024, -.0305), (.024, .0305), (-.024, .0305)]; r = [(-.0165, -.0225), (.0165, -.0225), (.0165, .0225), (-.0165, .0225)]
    for i in range(4): V += [(*(np.array(R[i]) * 1.03), 0), (*R[i], .0105), (*r[i], .0105), (*(np.array(r[i]) * .97), 0)]
    m = [np.array(R) * 1.17, np.array(R), np.array(r), np.array(r) * .80]
    for i in range(4):
        for j in range(3): a, b = n + i * 4 + j, n + (i + 1) % 4 * 4 + j; F.append((a, b, b + 1, a + 1)); Q.append([tuple(m[j][i] + (0, .062)), tuple(m[j][(i + 1) % 4] + (0, .062)), tuple(m[j + 1][(i + 1) % 4] + (0, .062)), tuple(m[j + 1][i] + (0, .062))])
    n = len(V); V += [(-.018, -.003, .011), (.026, -.0022, .0115), (.026, .0022, .0115), (-.018, .003, .011)]; F.append((n, n + 1, n + 2, n + 3)); Q.append([(.058 + x, .040 + y) for x, y in ((-.018, -.003), (.026, -.0022), (.026, .0022), (-.018, .003))])
    n = len(V); Y = [(-.0265, 0), (-.0255, .0082), (.0255, .0082), (.0265, 0)]; V += [(x, y, z) for x in (.0368, .0492) for y, z in Y]; F += [(n + j, n + 4 + j, n + 5 + j, n + 1 + j) for j in range(3)]; w = [-.034, -.0255, .0255, .034]; Q += [[(.100 + dx, .078 + w[j]) for dx, j in ((0, j_), (.0124, j_), (.0124, j_ + 1), (0, j_ + 1))] for j_ in range(3)]
    return mesh("day", V, F, uv=[p for f in Q for p in f])


def dat_duong(o, C, N, dx=0., keo=True):
    """Uon vat phang (x doc, y ngang, z ra ngoai) theo duong C (k, 3), phap tuyen N."""
    C = np.asarray(C, float); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; T = unit(np.gradient(C, axis=0)); N = unit(N - T * (N * T).sum(1)[:, None]); B = np.cross(N, T); P = verts(o); a = np.abs(P[:, 0]); k = max(l[-1] / 2 - DAY_L - .006, 0) if keo else 0; s = l[-1] / 2 + P[:, 0] + dx + np.sign(P[:, 0]) * np.interp(a, (.050, .105), (0, k)); g = lambda A: np.stack([np.interp(s, l, A[:, i]) for i in range(3)], 1); t = g(T); X = g(C) + t * (s - np.clip(s, 0, l[-1]))[:, None] + unit(g(B)) * P[:, 1:2] + unit(g(N)) * P[:, 2:3]; o.data.vertices.foreach_set("co", X.astype(F4).ravel()); o.data.update(); return o


def duong_day():
    """Cho dat day: hai suon (noi giap truoc - sau) va hai vai."""
    q = np.linspace(.385, .615, 60); z = np.full(60, 1.885); s = (TH.P(q, z) + TH.N(q, z) * .0085, TH.N(q, z)); a, b = Pf(.322, 2.325), Pb(.322, 2.325); C = spline([Pf(.322, 2.27), a, (a + b) / 2 + (0, -.05, .072), (a + b) / 2 + (0, .05, .070), b, Pb(.322, 2.27)], 80); t = unit(np.gradient(C, axis=0)); n = np.cross(A3(1, 0, 0), t); n = n if n[40, 2] > 0 else -n; g = np.linspace(0, 1, 80); C = C + n * (.017 + .004 * np.sin(np.pi * g))[:, None]
    Q, Z = np.meshgrid(np.linspace(.25, .75, 90), np.linspace(2.2, 2.462, 50)); M, K_ = Sao(Q.ravel(), Z.ravel())          # day vai nam tren ao luoi, khong chim
    for _ in range(4): i = ((C[:, None] - M[None]) ** 2).sum(-1).argmin(1); h = ((C - M[i]) * K_[i]).sum(1); C = C + K_[i] * np.clip(.012 - h, 0, .05)[:, None]; C[1:-1] = (C[:-2] + C[1:-1] * 2 + C[2:]) / 4
    t = unit(np.gradient(C, axis=0)); n = np.cross(A3(1, 0, 0), t); n = n if n[40, 2] > 0 else -n; return [s, (C, n)]
# ================================================================== XEM THU BAN CAO
def guong(o): return mirror_x(o)


def xem_cao(gi):
    A = []; hai = lambda L: L + [guong(o) for o in L]
    if "n" in gi: A += nguc_cao() + mat_cao()
    if "l" in gi: A += lung_cao()
    if "c" in gi:
        A += hai(co_cao()); R = [rang_cao(i) for i in range(4)]
        for i in range(17):
            for f in (1, -1): A.append(dat_rang(copy(R[(i * 3 + (f < 0)) % 4]), i, f))
        [bpy.data.objects.remove(r) for r in R]; k = chot(); m = vl("ChotSat", "sat", cu=.25, gi=.10, ban=.12, sang=1.45); o = luoi("chot_cao", *k.mang(), m); mon2(o); dat_chot(o); A += hai([o])
    if "b" in gi: A += hai(bung_cao("a")) + hai(bung_cao("b"))
    if "d" in gi: A += dai_lung_cao() + hai(da_cao())
    if "x" in gi: A += hai(ao_cao()) + hai(ong_cao("vai_cao", Sv, (1.05, .46), 420, 200, bpy.data.materials["XichAo"], "vai")) + ong_cao("gay_cao", Sg, (1.15, .56), 460, 220, da("DaGay", "den", cu=.4, ban=.25, sang=.9), "da")
    if "k" in gi:
        D = day_cao()
        for C, N in duong_day(): A += hai([dat_duong(copy(o), C, N) for o in D])
        [bpy.data.objects.remove(o) for o in D]
    print("  tong tam giac cao:", sum(tris(o) for o in A)); return A


def dat_rang(o, i, f=1):
    s = (i + (.5 if f > 0 else .5)) * .0172 / LCO; P, N = Sco(np.array([s]), np.array([-.004])); e = _E[int(s * 699)]; x = np.cross(e, N[0]); X = verts(o); w = P[0] - N[0] * .003 + X[:, :1] * x + X[:, 1:2] * e + X[:, 2:] * N[0]; w = w * (f, 1, 1); o.data.vertices.foreach_set("co", w.astype(F4).ravel())
    if f < 0: o.data.flip_normals()
    o.data.update(); return o


def dat_chot(o): u, v = xz(.205, 2.120); P, N = Sf(np.array([u]), np.array([v])); return dat(o, P[0] + N[0] * .010, unit(N[0] + A3(0, -.35, .05)), (.10, 0, 1), rong=.84)


if __name__ == "__main__" and arg("xem"):
    A = xem_cao(arg("xem")); G = ghost(skip=("nguc", "hong", "choang", "lung", "tay") if "g" not in arg("xem") else ("nguc", "choang"))
    goc = arg("goc", "tnsd")
    if "t" in goc: shoot("_nguc_a", center=(0, -.4, 1.90), width=1.35, dir=(0, -1, .08), px=1300)
    if "n" in goc: shoot("_nguc_b", center=(0, -.3, 1.88), width=1.35, dir=(.9, -1, .12), px=1100)
    if "s" in goc: shoot("_nguc_c", center=(0, 0, 1.88), width=1.35, dir=(.35, 1, .15), px=1000)
    if "d" in goc: shoot("_nguc_d", center=(0, 0, 1.88), width=1.35, dir=(1, -.05, .1), px=1000)
    if "z" in goc: shoot("_nguc_e", center=(0, -.6, 2.03), width=.62, dir=(.0, -1, .0), px=1200)
    if arg("tam"): shoot("_nguc_k", center=tuple(float(x) for x in arg("tam").split(",")), width=float(arg("rong", .3)), dir=(0, -1, .05), px=1200)
    sys.exit(0)


# ================================================================== 11. BAN IT TAM GIAC, UV, NUONG, GHEP ANH
O_ = dict(          # o trong tam 2048: x, y, rong, cao (goc duoi trai)
    dai=(6, 6, 2036, 212), nguc=(6, 226, 1386, 852), ao=(1400, 226, 642, 560), chot=(1400, 794, 300, 284), day=(1708, 794, 334, 190), rang=(1708, 992, 334, 86),
    lung=(6, 1086, 800, 500), vai=(814, 1086, 850, 270), ao2=(814, 1364, 850, 222), gay=(1672, 1086, 370, 170), mat=(1672, 1264, 370, 322), da=(6, 1594, 1120, 180), co=(6, 1782, 1120, 104), bung_a=(1134, 1594, 908, 180), bung_b=(1134, 1782, 908, 180))
NHOM = {"1": ("nguc",), "2": ("dai", "co"), "3": ("lung", "chot", "day", "rang"), "4": ("bung_a", "gay"), "5": ("bung_b", "vai"), "6": ("da",), "7": ("ao", "ao2"), "8": ("mat",)}; LONG = {"1": .026, "2": .009, "3": .012, "4": .012, "5": .016, "6": .010, "7": .022, "8": .006}; SIEU = {"1": 2, "2": 2}          # nhom nuong o co gap doi roi thu nho: mep bom va hoa van dai lung khong gay bac


def ha(q, co, phap=False):
    """Thu nho anh (n * co, n * co, 3) ve co; phap: anh phap tuyen thi chuan hoa lai."""
    n = q.shape[0] // co
    if n < 2: return q
    q = q.reshape(co, n, co, n, -1).mean((1, 3))
    if phap: v = q * 2 - 1; q = v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9) * .5 + .5
    return q


def xep(o, k, w=None, xoay=False):
    """Dat UV (met) cua o vao o anh k; w(U) nan UV truoc (nen vung khuat)."""
    U = uv_doc(o); U = w(U) if w else U; U = np.stack([-U[:, 1], U[:, 0]], 1) if xoay else U; lo, hi = U.min(0), U.max(0); x, y, a, b = O_[k]; s = A3(a, b) / (hi - lo); U = (A3(x, y) + (U - lo) * s) / 2048; o.data.uv_layers.active.data.foreach_set("uv", U.astype(np.float32).ravel()); print("  o %-7s %4.0f x %4.0f px/met, %d tam giac" % (k, *s, tris(o))); return o


def nen(moc, k):
    """Nen truc u: ngoai +-moc chi con k lan."""
    def f(U): U = U.copy(); a = np.abs(U[:, 0]); U[:, 0] = np.sign(U[:, 0]) * (np.minimum(a, moc) + k * np.maximum(a - moc, 0)); return U
    return f


def doi(o, d): o.data.transform(Matrix.Translation(d)); return o
DO = dict(day=(3, 0, 0), rang=(3.4, 0, 0), chot=(3.8, 0, 0))            # xuong nho: cho nuong rieng, xa than


def nguc_thap(n=13800):
    """Luoi day roi giam, nen canh tam giac tu chay doc song va chan lon bom; UV nen vung hong khuat, roi trai theo do dai that."""
    D = vien_nguc(.014); o = tam_thap("nguc", Sf, D, hs_nguc, (.007, .016, .0245), .0042, .012, n, giu=lambda q, d: (d < .0255) & (np.abs(q[:, 0]) > .22) & (q[:, 1] > TH.v(1.86))); bom = tra(np.maximum(BOM["H0"], 0)); trai_uv(o, D, .034, lambda u, v: 1 - .30 * ss(.001, .006, bom(u, v))); f = nen(.50, .45); o.data.uv_layers.active.data.foreach_set("uv", f(uv_doc(o)).astype(np.float32).ravel()); return o


def thap():
    L = {}; L["nguc"] = xep(nguc_thap(), "nguc"); L["dai"] = xep(dai_lung_thap(), "dai", nen(.72, .60)); L["co"] = xep(co_thap(), "co"); L["lung"] = xep(tam_thap("lung", Sb, vien_lung(.020), hs_lung, (.008, .024), .022, .012, 2900), "lung", nen(.50, .7))
    for k in "ab": L["bung_" + k] = xep(bung_thap(k), "bung_" + k)
    L["mat"] = xep(mat_thap(), "mat")
    L["da"] = xep(da_thap(), "da"); L["ao"] = xep(ao_thap(), "ao"); L["ao2"] = xep(ao_thap(True), "ao2"); L["vai"] = xep(ong_thap("vai", Sv, 18, NZ_VAI, (1.05, .46), False), "vai"); L["gay"] = xep(ong_thap("gay", Sg, 20, (0, .2, .4, .6, .8, 1), (1.15, .56), False), "gay", None, True); L["day"] = xep(day_thap(), "day")
    R = [doi(rang_thap(i), (i * .05, 0, 0)) for i in range(4)]
    for i, r in enumerate(R): U = uv_doc(r); r.data.uv_layers.active.data.foreach_set("uv", (U + (i * .0185, 0)).astype(np.float32).ravel())
    R = xep(join(R, "rang"), "rang"); L["rang"] = R; k = chot(); c = luoi("chot", *k.mang(3, 1, None, .0004)); ban_thap(c, 900); unwrap(c, 66, .012); L["chot"] = xep(c, "chot"); return L


def cao(g):
    if g == "1": return nguc_cao()
    if g == "2": return dai_lung_cao() + [o for o in co_cao()]
    if g == "3":
        k = chot(); o = luoi("chot_cao", *k.mang(), vl("ChotSat", "sat", cu=.25, gi=.10, ban=.12, sang=1.45)); mon2(o); return lung_cao() + [doi(o, DO["chot"])] + [doi(o, DO["day"]) for o in day_cao()] + [doi(rang_cao(i), (DO["rang"][0] + i * .05, 0, 0)) for i in range(4)]
    if g == "4": return bung_cao("a") + ong_cao("gay_cao", Sg, (1.15, .56), 460, 220, da("DaGay", "den", cu=.4, ban=.25, sang=.9), "da")
    if g == "5": return bung_cao("b") + ong_cao("vai_cao", Sv, (1.05, .46), 420, 200, xich("XichAo", "xich", ban=.40, sang=.55), "vai")
    return da_cao() if g == "6" else mat_cao() if g == "8" else ao_cao()


def nuong(L):
    ds = CHI.split(",") if CHI else list(NHOM); w = bpy.data.worlds.new("ao"); bpy.context.scene.world = w; w.light_settings.distance = .30
    for g in ds:
        if g not in NHOM: continue
        lo = join([doi(copy(L[k], "_lo"), DO.get(k, (0, 0, 0))) for k in NHOM[g]], "_lo_" + g); H = cao(g); bao("nhom", g, "ban cao", sum(tris(o) for o in H)); B = bpy.context.scene.render.bake; c = long_nuong(lo, LONG[g]); B.use_cage = c is not None; B.cage_object = c; bake(lo, H, "_nt%s" % g, CO * SIEU.get(g, 1), LONG[g], ao=24 if g not in SIEU else 10); B.cage_object = None; B.use_cage = False
        for o in H + [lo] + ([c] if c else []): me = o.data; bpy.data.objects.remove(o); bpy.data.meshes.remove(me)
    R = {}; f = CO / 2048
    for s in ("_BC", "_N", "_ORM"):
        A = np.zeros((CO, CO, 3), np.float32); A[:] = (.5, .5, 1) if s == "_N" else (.05, .04, .03) if s == "_BC" else (1, .7, 0)
        for g, ks in NHOM.items():
            i = bpy.data.images.load(os.path.join(TEX, "_nt%s%s.png" % (g, s)), check_existing=False); i.colorspace_settings.name = "Non-Color"; q = ha(pixels(i)[..., :3], CO, s == "_N")
            for k in ks: x, y, a, b = (int(round(v * f)) for v in O_[k]); m = max(int(4 * f), 1); A[max(y - m, 0):y + b + m, max(x - m, 0):x + a + m] = q[max(y - m, 0):y + b + m, max(x - m, 0):x + a + m, :3]
            bpy.data.images.remove(i)
        if s == "_BC": g = A @ np.array([.25, .60, .15], np.float32); A = np.clip(g[..., None] + (A - g[..., None]) * .87, 0, 1)          # diu mau vang cho hop tranh
        R[s] = A
    return R


def trong_so_doc(o, z, X, ten):
    """Trong so theo mot truc: gia tri z, moc X cho tung xuong (noi suy giua hai xuong ke)."""
    z = np.asarray(z); W = np.stack([np.interp(z, X, np.eye(len(X))[i]) for i in range(len(X))], 1); return set_weights(o, ten, W)


def lap_rap_nguc(L):
    """Nhan ban, soi guong, gan xuong. Tra ve (giap cung, ao mem, hai chot quy - vat rieng de bo duoc neu ao choang da co khuy)."""
    G, A = [], []; r = lambda o, b: (rigid(o, b), G.append(o))
    U = A3(O_["gay"][0] + 24, O_["gay"][1] + 24) / 2048
    for o in lot_trong(): q = uv_doc(o); q = U + (q - q.min(0)) / np.ptp(q, axis=0) * ((O_["gay"][2] - 48) / 2048, (O_["gay"][3] - 48) / 2048); o.data.uv_layers.active.data.foreach_set("uv", q.astype(np.float32).ravel()); r(o, "spine_03")
    r(L["nguc"], "spine_03"); r(L["mat"], "spine_03"); r(L["lung"], "spine_03"); r(L["dai"], "pelvis")
    for k, b in (("co", "spine_03"), ("bung_a", "spine_02"), ("bung_b", "spine_01"), ("da", "pelvis")): r(L[k], b); r(mirror_x(L[k]), b)
    for i in range(17):
        for f in (1, -1): o = copy(L["rang"], "r"); bm = bmesh.new(); bm.from_mesh(o.data); j = (i * 3 + (f < 0)) % 4; bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index // 8 != j], context="VERTS"); bm.to_mesh(o.data); bm.free(); doi(o, (-j * .05, 0, 0)); r(dat_rang(o, i, f), "spine_03")
    bpy.data.objects.remove(L["rang"]); dat_chot(L["chot"]); rigid(L["chot"], "spine_03"); c = join([L["chot"], mirror_x(L["chot"])], "nguc_chot")
    for C, N in duong_day(): o = dat_duong(copy(L["day"], "d"), C, N); r(o, "spine_03"); r(mirror_x(o), "spine_03")
    bpy.data.objects.remove(L["day"])
    for f, s in ((1, "l"), (-1, "r")):
        o = L["ao"] = join([L["ao"], L.pop("ao2")], "ao") if f > 0 else mirror_x(L["ao"]); z = verts(o)[:, 2]; trong_so_doc(o, z, (1.44, 1.62, 1.84, 2.06), ["pelvis", "spine_01", "spine_02", "spine_03"]); A.append(o); v = L["vai"] if f > 0 else mirror_x(L["vai"]); trong_so_vai(v, f, s); A.append(v)
    g = L["gay"]; P = verts(g); t = np.argmin(((P[:, None] - GAY[None]) ** 2).sum(-1), 1) / 59; trong_so_doc(g, t, (.05, .55, .95), ["spine_03", "neck_01", "head"]); A.append(g); g, a = join(G, "nguc_giap"), join(A, "nguc_ao")
    for o in (g, a): m = o.modifiers.new("w", "WELD"); m.merge_threshold = 2e-5; apply(o)
    return g, a, c


def ao_chung(o, size):
    """AO lan hai tren ban da lap: bong do giua cac lop giap len nhau."""
    s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.render.threads_mode = "FIXED"; s.render.threads = 5; s.cycles.samples = 48; q = join([copy(x) for x in o], "_ao"); m = bpy.data.materials.new("_ao"); m.use_nodes = True; t = m.node_tree.nodes.new("ShaderNodeTexImage"); i = bpy.data.images.new("_ao", size, size); i.colorspace_settings.name = "Non-Color"; t.image = i; m.node_tree.nodes.active = t; q.data.materials.clear(); q.data.materials.append(m); q.data.polygons.foreach_set("material_index", [0] * len(q.data.polygons))
    for x in s.objects: x.hide_render = x != q; x.select_set(x == q)
    bpy.context.view_layer.objects.active = q; s.render.bake.use_selected_to_active = False; s.render.bake.margin = 8; bpy.ops.object.bake(type="AO", use_clear=True); a = pixels(i)[..., 0].copy(); bpy.data.objects.remove(q); bpy.data.images.remove(i)
    for x in s.objects: x.hide_render = False
    return a


if __name__ == "__main__":
    L = thap()
    if THU:
        for o in L.values(): o.data.materials.append(Nut("Tho").xong((.35, .33, .30), .55, .4))
        g, a, c = lap_rap_nguc(L); print("  tong", tris(g), tris(a), tris(c)); G = ghost(skip=("nguc", "hong", "choang", "lung", "tay", "dau")); shoot("_nguc_f", center=(0, -.3, 1.88), width=1.35, dir=(.6, -1, .12), px=1300); shoot("_nguc_g", center=(0, -.3, 1.88), width=1.35, dir=(.6, 1, .25), px=1000); sys.exit(0)
    R = nuong(L); g, a, c = lap_rap_nguc(L); w = ao_chung([g, a, c], CO // 2); w = np.repeat(np.repeat(w, 2, 0), 2, 1); R["_ORM"][..., 0] *= .35 + .65 * w; bao("da ghep anh")
    for s, A in R.items(): array_png("nguc" + s, A, True)
    M = game_material("nguc")
    for o in (g, a, c): [o.data.attributes.remove(o.data.attributes[k]) for k in ("cg_",) if k in o.data.attributes]; o.data.materials.clear(); o.data.materials.append(M); o.data.polygons.foreach_set("material_index", [0] * len(o.data.polygons)); o.data.update()
    finish("nguc", [g, a, c], 26000)
    if "--giu" not in sys.argv: [os.remove(os.path.join(TEX, f)) for f in os.listdir(TEX) if f.startswith("_nt")]
