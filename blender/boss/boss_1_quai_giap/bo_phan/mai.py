from bo_dung import *
"""Mai cua boss, ban 3: vom BET va RONG. Phia truoc va hai ben la mot lop vo nat (hang tram manh chitin cong, vay, lo, chong len nhau) co vai khe than do; phia sau la cac tam mai rua chong lop; dai kim loai cham o giua; vien thep hinh chu W o mep truoc; tam giap duoi. Tham so: --nhanh (khong nuong), --goc a,b (chi chup cac goc nay), --chi vo,vien,... (chi dung nhung phan nay de xem nhanh)."""
from mathutils import geometry
from bo_dung import _img
reset()
NHANH = "--nhanh" in sys.argv; H = .0060 if NHANH else .0050; RNG = np.random.default_rng
LEN = lambda v: np.linalg.norm(v, axis=-1)
DV = lambda v: v / (LEN(v)[..., None] + 1e-12)
lerp = lambda a, b, t: a + (b - a) * t


# ================================================================== mat mai tren DIA: (x, y) trong hinh tron don vi, tam = dinh, +y = sau, +x = trai boss
def dia(p):
    p = np.asarray(p, float); q = p.reshape(-1, 2); t = LEN(q); s = np.arctan2(q[:, 0], q[:, 1]) / (2 * np.pi); X = mai(s, np.clip(t, 1e-4, 1)); m = t > 1
    if m.any(): X[m] += (t[m] - 1)[:, None] * (mai(s[m], 1) - mai(s[m], .95)) / .05
    return X.reshape(*p.shape[:-1], 3)


def phap(p, e=.03):
    p = np.asarray(p, float); return DV(np.cross(dia(p + (e, 0)) - dia(p - (e, 0)), dia(p + (0, e)) - dia(p - (0, e))))


def ban_do(p0):
    """Ban do phang (met) quanh diem p0 tren dia: uv = (p - p0) A; +v = xuoi xuong vanh."""
    p0 = np.asarray(p0, float); e = .02; J = [(dia(p0 + d) - dia(p0 - d)) / (2 * e) for d in (A3(e, 0), A3(0, e))]; n = phap(p0); h = p0 / LEN(p0) if LEN(p0) > .12 else A3(0, 1)
    b = J[0] * h[0] + J[1] * h[1]; b = DV(b - n * (b @ n)); a = np.cross(b, n); A = np.array([[a @ J[0], b @ J[0]], [a @ J[1], b @ J[1]]]); return p0, A, np.linalg.inv(A)


# ================================================================== da giac
def dt(L): return .5 * np.sum(L[:, 0] * np.roll(L[:, 1], -1) - np.roll(L[:, 0], -1) * L[:, 1])


def kc(p, L):
    """Khoang cach co dau (duong = ben trong, tinh ca lo thung) toi cac vong L, va diem gan nhat tren vien."""
    a = np.concatenate(L).astype(np.float32); e = np.concatenate([np.roll(q, -1, 0) for q in L]).astype(np.float32) - a; l2 = (e * e).sum(1) + 1e-12; D = np.empty(len(p)); Q = np.empty((len(p), 2))
    for c in range(0, len(p), 6000):
        q = np.asarray(p[c:c + 6000], np.float32)[:, None]; w = q - a; u = np.clip((w * e).sum(-1) / l2, 0, 1); f = w - u[..., None] * e; d2 = (f * f).sum(-1); k = d2.argmin(1); r = np.arange(len(k)); d = np.sqrt(d2[r, k])
        y0 = a[:, 1] > q[..., 1]; y1 = a[:, 1] + e[:, 1] > q[..., 1]; x = a[:, 0] + e[:, 0] * (q[..., 1] - a[:, 1]) / np.where(np.abs(e[:, 1]) < 1e-9, 1e-9, e[:, 1]); t = ((y0 != y1) & (q[..., 0] < x)).sum(1) % 2 == 1
        D[c:c + 6000] = np.where(t, d, -d); Q[c:c + 6000] = q[:, 0] - f[r, k]
    return D, Q


def duong(p, C, w0, w1):
    """Vet nut doc duong gay C: 1 o giua vet, 0 ngoai; be rong w0 -> w1."""
    C = np.asarray(C, float); a, e = C[:-1], np.diff(C, axis=0); n = len(a); R = np.zeros(len(p))
    for i in range(n): u = np.clip(((p - a[i]) @ e[i]) / (e[i] @ e[i] + 1e-12), 0, 1); w = lerp(w0, w1, (i + u) / n); R = np.maximum(R, np.exp(-(LEN(p - a[i] - u[:, None] * e[i]) / w) ** 2))
    return R


def xe(L, r, buoc=.07, amp=.006, khuyet=.2, sau=.022, he=None):
    """Bien da giac L (met) thanh mep nham: chia nho, lech ngau nhien, them vet me chu V. he(p) -> he so 0..1 cho tung cho."""
    L = np.asarray(L, float); L = L if dt(L) > 0 else L[::-1]; R = []; k = len(L)
    for i in range(k):
        a, b = L[i], L[(i + 1) % k]; d = b - a; l = LEN(d) + 1e-9; d = d / l; n = A3(-d[1], d[0]); m = max(1, int(round(l / buoc))); h = he((a + b) / 2) if he else 1; R.append(a + r.normal(size=2) * amp * .4 * h)
        for j in range(1, m + (l > .05)):
            t = (j - (.5 if j == m or m == 1 else 0) + r.uniform(-.25, .25)) * l / m; t = np.clip(t, .012, l - .012) if l > .03 else l / 2; q = a + d * t
            if r.random() < khuyet * h and l > .045:
                s = r.uniform(.25, 1) ** 1.4 * sau; g = r.uniform(.25, .65) * s
                if t - g > .01 and t + g < l - .01: R += [q - d * g, q + n * s + d * g * r.uniform(-.7, .7), q + d * g * r.uniform(.6, 1.1)]; continue
            if j < m: R.append(q + n * r.normal() * amp * h)
    return np.array(R)


def cdt(Q, E, L):
    """Tam giac hoa cac diem Q voi canh bat buoc E, chi giu phan ben trong cac vong L."""
    v, _, f, o, _, _ = geometry.delaunay_2d_cdt([Vector(q) for q in Q], [tuple(map(int, e)) for e in E], [], 0, 1e-7, True); ix = [min(k) if k else -1 for k in o]; T = np.array([[ix[i] for i in t] for t in f if len(t) == 3 and min(ix[i] for i in t) >= 0])
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]; a = Q[T]; s = (a[:, 1, 0] - a[:, 0, 0]) * (a[:, 2, 1] - a[:, 0, 1]) - (a[:, 1, 1] - a[:, 0, 1]) * (a[:, 2, 0] - a[:, 0, 0])
    T[s < 0] = T[s < 0][:, ::-1]; return T[(kc(a.mean(1), L)[0] > 0) & (np.abs(s) > 1e-8)]


# ================================================================== kho chua: ban it tam giac (gop dan) va ban chi tiet cao (moi tam mot vat)
class Thap:
    """Gom moi manh cua mot luoi cuoi: dinh, tam giac, UV theo met, xuong, so manh (de tach ra khi nuong)."""
    def __init__(s, ten): s.ten = ten; s.V, s.F, s.U, s.I, s.B, s.S, s.n, s.k = [], [], [], [], [], [], 0, 0; s.cao = []; s.dem = {}

    def them(s, V, F, U, xuong, sac=()):
        """U: UV theo goc (len(F), 3, 2)."""
        s.V.append(V); s.F.append(np.asarray(F) + s.n); s.U.append(np.asarray(U)); s.I.append(np.full(len(V), s.k)); s.B.append((xuong, s.n, s.n + len(V))); s.S += [tuple(sorted((a + s.n, b + s.n))) for a, b in sac]; s.n += len(V)

    def xong(s): s.k += 1

    def luoi(s):
        V, F, U = np.concatenate(s.V), np.concatenate(s.F), np.concatenate(s.U); o = mesh(s.ten, V, F, uv=U.reshape(-1, 2)); assert len(o.data.polygons) == len(F), "mat hong: %d" % (len(F) - len(o.data.polygons))
        S = set(s.S); a = o.data.attributes.get("sharp_edge") or o.data.attributes.new("sharp_edge", "BOOLEAN", "EDGE"); a.data.foreach_set("value", [tuple(sorted(e.vertices)) in S for e in o.data.edges]); m = o.modifiers.new("w", "WEIGHTED_NORMAL"); m.keep_sharp = True; m.weight = 80; apply(o)
        for b, i, j in s.B: rigid(o, b, range(i, j))
        s.o = o; s.vi = np.concatenate(s.I); return o


def luoi_nhanh(ten, V, F, mat, co=None, che=()):
    """F: (n, 4) tu giac, nhanh hon from_pydata. co: nhan dinh, canh noi hai dinh cung nhan >= 0 la canh sac. che: cac tu giac dau can cat san theo duong cheo 0-2 (day khe)."""
    k = np.zeros(len(F), bool); k[:len(che)] = che; Q, T = F[~k], F[k]; L = np.concatenate([Q.ravel(), T[:, [0, 1, 2]].ravel(), T[:, [0, 2, 3]].ravel()]).astype(np.int32); D = np.r_[np.arange(len(Q)) * 4, len(Q) * 4 + np.arange(len(T) * 2) * 3].astype(np.int32)
    me = bpy.data.meshes.new(ten); n = len(D); me.vertices.add(len(V)); me.vertices.foreach_set("co", np.asarray(V, np.float32).ravel()); me.loops.add(len(L)); me.loops.foreach_set("vertex_index", L); me.polygons.add(len(D))
    me.polygons.foreach_set("loop_start", D); me.polygons.foreach_set("use_smooth", np.ones(n, bool)); me.update(calc_edges=True); me.materials.append(mat)
    if co is not None and (co >= 0).any(): e = np.empty(len(me.edges) * 2, np.int32); me.edges.foreach_get("vertices", e); e = co[e.reshape(-1, 2)]; me.attributes.new("sharp_edge", "BOOLEAN", "EDGE").data.foreach_set("value", (e[:, 0] >= 0) & (e[:, 0] == e[:, 1]))
    o = bpy.data.objects.new(ten, me); bpy.context.scene.collection.objects.link(o); return o


def cong(V, F, N, lan=(1, 6)):
    """Do cong tung dinh (duong = loi), lam mo dan: tra ve cac ban o so lan mo trong 'lan'."""
    a = F.ravel(); b = np.roll(F, -1, 1).ravel(); a, b = np.r_[a, b], np.r_[b, a]; e = V[b] - V[a]; m = len(V); c = np.maximum(np.bincount(a, minlength=m), 1); k = -np.bincount(a, (e * N[a]).sum(1) / ((e * e).sum(1) + 1e-7), m) / c; R = []
    for i in range(1, max(lan) + 1):
        k = .5 * k + .5 * np.bincount(a, k[b], m) / c
        if i in lan: R.append(k)
    return R


def o_luoi(L, h, bo=.35):
    """Luoi o vuong canh h trong cac vong L, mep hut vao vien. Tra ve uv, d, tu giac, canh bien co huong."""
    A = np.concatenate(L); lo, hi = A.min(0) - h, A.max(0) + h; nx, ny = (np.ceil((hi - lo) / h).astype(int) + 1); g = np.stack(np.meshgrid(lo[0] + np.arange(nx) * h, lo[1] + np.arange(ny) * h), -1).reshape(-1, 2); d, q = kc(g, L); k = (d > bo * h).reshape(ny, nx)
    c = k[:-1, :-1] & k[1:, :-1] & k[:-1, 1:] & k[1:, 1:]; y, x = np.nonzero(c); i = y * nx + x; F = np.stack([i, i + 1, i + nx + 1, i + nx], 1); u = np.unique(F); M = np.zeros(len(g), int); M[u] = np.arange(len(u)); F = M[F]; g, d, q = g[u], d[u], q[u]
    a = F.ravel(); b = np.roll(F, -1, 1).ravel(); w = len(u) + 1; k1 = a * w + b; k2 = b * w + a; v = ~np.isin(k1, k2); B = np.stack([a[v], b[v]], 1); r = np.unique(B); g[r] = q[r]; d[r] = 0; return g, np.maximum(d, 0), F, B


def kep(uv, d, KH, h):
    """Khac cac khe hep co mep sac: hut nut luoi vao giua khe (day) va hai mep khe. KH: [(duong gay, cac nua be rong, sau, kieu)]. Tra ve uv moi, do sau, giam mon, mon mep, nhan canh sac."""
    p0 = uv; uv = uv.copy(); n = len(uv); sau, mon, gan_, co = np.zeros(n), np.zeros(n), np.ones(n), np.full(n, -1)
    for j, (C, W, D, kieu) in enumerate(KH):
        C = np.asarray(C, float); W = np.asarray(W, float); a, e_ = C[:-1], np.diff(C, axis=0); l = LEN(e_) + 1e-9; s = np.r_[0, np.cumsum(l)] / l.sum(); q0, q1 = C.min(0) - 3 * h - W.max(), C.max(0) + 3 * h + W.max(); m = np.nonzero(((p0 > q0) & (p0 < q1)).all(1))[0]
        if not len(m): continue
        p = p0[m]; E = np.full(len(m), 9.); Q = p.copy(); T_ = np.zeros(len(m)); ben = np.zeros(len(m)); dau = np.zeros(len(m), bool)
        for i in range(len(a)):
            t = ((p - a[i]) @ e_[i]) / l[i] ** 2; u = np.clip(t, 0, 1); q = a[i] + u[:, None] * e_[i]; x = LEN(p - q); k = x < E; E[k] = x[k]; Q[k] = q[k]; T_[k] = lerp(s[i], s[i + 1], u[k]); v = p - a[i]; ben[k] = np.sign(e_[i][0] * v[:, 1] - e_[i][1] * v[:, 0])[k]; dau[k] = ((i == 0) & (t < 0) | (i == len(a) - 1) & (t > 1))[k]
        w = np.interp(T_, np.linspace(0, 1, len(W)), W); D_ = D * np.clip(w / W.max(), 0, 1) ** .6; f = (d[m] > .5 * h) & (co[m] < 0) & ~dau; k0 = f & (E < .56 * h); k1 = f & (E >= .56 * h) & (E < 1.6 * h) & (w < 1.45 * h); hv = (p - Q) / (E[:, None] + 1e-9)
        x = np.where(dau, 9, np.clip(1 - E / np.maximum(w, .8 * h), 0, 1) * D_ * (E < 5)); x[k0] = D_[k0]; x[k1] = 0; x[dau] = 0; sau[m] = np.maximum(sau[m], x); uv[m[k0]] = Q[k0]; uv[m[k1]] = Q[k1] + hv[k1] * np.maximum(w[k1], .1 * h)[:, None]
        co[m[k0]] = 3 * j; co[m[k1]] = 3 * j + 1 + (ben[k1] > 0); gan_[m] *= 1 - (1 - ss(1.6 * h, 3.2 * h, E)) * (~dau | (E < h)); k = k1 & (ben > 0) & (kieu == "chem"); mon[m[k]] = np.clip(D_[k] / D, 0, 1)
    return uv, sau, gan_, mon, co


def tam(K, ten, L, surf, lift, mat, T=.026, b=.012, ct=None, xuong="shell", g=.14, h=1., them=None, canh=(), kUV=1., duoi=.3, r=None, mon=1., khe=(), tu_do=None):
    """Mot tam giap day: K = kho (Thap). L: cac vong mep (met, vong dau la vien, sau la lo thung). surf(uv) -> X, N. lift(uv, d) -> do nang. ct(c) -> chi tiet cao."""
    r = r or RNG(1); L = [q if (dt(q) > 0) == (i == 0) else q[::-1] for i, q in enumerate(np.asarray(l, float) for l in L)]; at = lambda uv, z: (lambda X, N: X + N * np.asarray(z)[:, None])(*surf(uv))
    # ---- it tam giac: vien, vong vat canh, diem trong
    P = np.concatenate(L); n = len(P); s = np.cumsum([0] + [len(q) for q in L]); E = [(a + i, a + (i + 1) % (c - a)) for a, c in zip(s, s[1:]) for i in range(c - a)]; pv = np.concatenate([np.roll(q, 1, 0) for q in L]); nx = np.concatenate([np.roll(q, -1, 0) for q in L]); hu = lambda e: np.stack([-e[:, 1], e[:, 0]], 1) / (LEN(e)[:, None] + 1e-9)
    n1, n2 = hu(P - pv), hu(nx - P); m = n1 + n2; m /= np.maximum((m * m).sum(1, keepdims=True) / 2, .55); R = P + m * b; R = R[kc(R, L)[0] > b * .6]; lo, hi = P.min(0), P.max(0); ny = int((hi[1] - lo[1]) / (g * .87)) + 2
    G = np.array([(lo[0] + (i + (j % 2) * .5) * g, lo[1] + (j + .3) * g * .87) for j in range(ny) for i in range(int((hi[0] - lo[0]) / g) + 2)]); G = G[kc(G, L)[0] > g * .33]; X = np.zeros((0, 2)) if them is None else np.asarray(them, float)
    if len(X): X = X[kc(X, L)[0] > b * 1.5]; G = G[(LEN(G[:, None] - X[None]).min(1) > g * .45)] if len(G) else G
    Y = np.zeros((0, 2)) if tu_do is None or not len(tu_do) else np.asarray(tu_do, float)
    if len(Y): Y = Y[kc(Y, L)[0] > b * 1.3]; R = R[LEN(R[:, None] - Y[None]).min(1) > .012] if len(Y) else R; G = G[(LEN(G[:, None] - Y[None]).min(1) > g * .4)] if len(G) and len(Y) else G
    Q = np.concatenate([P, R, X, Y, G]); e2 = [(n + len(R) + i, n + len(R) + i + 1) for i in range(len(X) - 1) if LEN(X[i + 1] - X[i]) < g * 1.6]; t1 = cdt(Q, E + e2, L); d = np.maximum(kc(Q, L)[0], 0); d[:n] = 0; z = lift(Q, d); V1 = at(Q, z + np.where(np.arange(len(Q)) < n, .12 * T, .5 * T)); G2 = np.concatenate([Y, G[::2]]); Q2 = np.concatenate([P, G2]); t2 = cdt(Q2, E, L)[:, ::-1]
    V2 = at(Q2, np.r_[z[:n], lift(Q2, np.r_[np.zeros(n), np.full(len(G2), .1)])[n:]] - .5 * T); o2 = len(Q); F = [t1, t2 + o2]; U = [Q[t1] * kUV, Q2[t2] * (-1, 1) * kUV * duoi]; W, UW = [], []
    for a, c in zip(s, s[1:]):
        acc = 0.; cot = 0.
        for i in range(a, c):
            j = a + (i + 1 - a) % (c - a); l = LEN(P[j] - P[i])
            if acc + l > .62: acc = 0.; cot += T * 1.6
            W += [(i, i + o2, j + o2), (i, j + o2, j)]; y = 50 + cot + a; x0, x1, y1 = acc * .42, (acc + l) * .42, y + T * .62; UW += [[(x0, y1), (x0, y), (x1, y)], [(x0, y1), (x1, y), (x1, y1)]]; acc += l
    F.append(np.array(W)); U.append(np.array(UW) * kUV); F = np.concatenate(F); U = np.concatenate(U); K.them(np.concatenate([V1, V2]), F, U, xuong, E + [(a + o2, c + o2) for a, c in E]); K.dem[ten] = len(F)
    # ---- chi tiet cao
    h = H * h; LH = []
    for q in L:
        w = []
        for i in range(len(q)): a, c = q[i], q[(i + 1) % len(q)]; l = LEN(c - a); k = max(1, int(l / max(.021, 3 * h))); v = A3(-(c - a)[1], (c - a)[0]) / (l + 1e-9); w += [a + (c - a) * j / k + (v * r.normal() * .0014 if j else 0) for j in range(k)]
        LH.append(np.array(w))
    uv, d, F1, B = o_luoi(LH, h); uv, sau, gan_, monk, co = kep(uv, d, khe, h); q4 = co[F1]; q4 = np.where(q4 % 3 == 0, q4, -1 - np.arange(4)); k_ = (q4[:, 1] == q4[:, 3]) & (q4[:, 0] != q4[:, 2]); F1[k_] = np.roll(F1[k_], -1, 1); q4[k_] = np.roll(q4[k_], -1, 1); che = q4[:, 0] == q4[:, 2]; X, N = surf(uv); c = dict(uv=uv, d=d, X=X, N=N, L=L, b=b, T=T, **{k: np.zeros(len(uv)) for k in ("mon", "ban", "reu", "gi", "phu")}); c["tong"] = np.ones(len(uv)); c["loi"] = np.ones(len(uv)); bb = b * (.45 + 1.3 * ss(-.2, .55, fbm(X, 15, 3, seed=7))); z = lift(uv, d) + T * (.12 + .38 * (1 - (1 - np.clip(d / bb, 0, 1)) ** 1.35))
    z = z + ct(c) if ct else z; c["loi"] *= ss(1.2 * h, 3 * h, d) * gan_; z -= sau; k_ = ss(0, .004, sau); c["ban"] += 1.5 * k_; c["phu"] = np.maximum(c["phu"], k_ * 1.2); c["mon"] = np.maximum(c["mon"] * np.maximum(gan_, .25), .6 * monk) * (1 - k_); c["mon"] = np.maximum(c["mon"], mon * (1 - ss(.35, 1.15, d / bb)) * ss(-.22, .42, fbm(X, 7, 4, seed=5))); VT = X + N * z[:, None]; me = [VT]; Fs = [F1]; at_ = {k: [c[k]] for k in ("mon", "ban", "tong", "reu", "gi", "loi", "phu")}; no = len(VT); M = np.full(len(VT), -1); r_ = np.unique(B); M[r_] = np.arange(len(r_)); zb = lift(uv[r_], d[r_]) - .5 * T; prev = r_; hang = 5
    for i in range(hang + 1):         # thanh ben: dinh rieng de mep tren sac
        u = i / hang; w = lerp(VT[r_], X[r_] + N[r_] * zb[:, None], u); w = w + (fbm(w, 45, 2, seed=3) * .0025 * np.sin(np.pi * u))[:, None] * N[r_]; cur = np.arange(len(r_)) + no; me.append(w); prev = cur if i == 0 else prev; i and Fs.append(np.stack([prev[M[B[:, 0]]], cur[M[B[:, 0]]], cur[M[B[:, 1]]], prev[M[B[:, 1]]]], 1)); no += len(r_); prev = cur
        for k in at_: at_[k].append(c[k][r_] if k in ("tong", "reu", "gi", "loi", "phu") else np.clip(c["mon"][r_], 0, .6) * (1 - u) ** 2 if k == "mon" else np.full(len(r_), .25 + .5 * u))
    u3, d3, F3, _ = o_luoi(LH, max(h * 2.4, .011)); X3, N3 = surf(u3); me.append(X3 + N3 * (lift(u3, d3) - .5 * T + fbm(X3, 14, 3) * .003 * ss(0, .03, d3))[:, None]); Fs.append(F3[:, ::-1] + no)
    for k in at_: at_[k].append(np.full(len(u3), {"mon": 0, "ban": .75, "tong": float(np.mean(c["tong"])), "reu": .1, "gi": .25, "loi": .4, "phu": .8}[k]))
    n = sum(map(len, me)); return them_cao(K, ten, np.concatenate(me), np.concatenate(Fs), mat, {k: np.concatenate(v) for k, v in at_.items()}, np.r_[co, np.full(n - len(co), -1)], che)


def them_cao(K, ten, V, F, mat, at, co=None, che=()):
    o = luoi_nhanh("h_" + ten, V, F, mat, co, che); N = normals(o); o.data.attributes.new("goc", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", np.asarray(V, np.float32).ravel()); c1, c2 = cong(V, F, N, (2, 14)); q = max(H, .004) / .0052; m = len(V); g = lambda k, v=0.: np.broadcast_to(at.get(k, v), (m,))
    loi = ss(4, 16, c1 / q) * .55; lom = ss(2, 10, -c1 / q) * .6 + ss(.7, 4, -c2 / q) * .55; paint(o, "A", np.stack([np.clip(np.maximum(g("mon"), loi * g("loi", 1.)), 0, 1), np.clip(g("ban") + lom, 0, 1), g("tong", 1.) * .5], 1)); paint(o, "B", np.stack([np.clip(g("reu"), 0, 1), np.clip(g("gi"), 0, 1), g("phu")], 1)); K.cao.append((K.k, o)); K.xong(); return o


def ong(K, ten, C, r, mat, n=6, m=7, xuong="shell", kUV=1., sua=None, sec=None, up=(0, 0, 1), at=None, hn=20, hm=None):
    """Que / day / xuong: ong doc duong C (diem dieu khien), r ban kinh theo cac moc. sua(P, N, t) -> do day chi tiet cao."""
    dai = LEN(np.diff(spline(C, 60), axis=0)).sum(); r = np.atleast_1d(np.asarray(r, float)); R = lambda t: np.interp(t, np.linspace(0, 1, len(r)), r)

    def lam(n, m, chi_tiet):
        t = np.linspace(0, 1, m); X = spline(C, m); _, N, B = frames(X, up); a = np.linspace(0, 2 * np.pi, n, False); q = R(t)[:, None] * (sec(a[None], t[:, None]) if sec else 1.) * np.ones((m, n)); D = N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]; P = X[:, None] + D * q[..., None]
        if chi_tiet and sua: P = P + D * sua(P.reshape(-1, 3), np.repeat(t, n)).reshape(m, n)[..., None]
        return np.concatenate([P.reshape(-1, 3), X[:1], X[-1:]]), t
    V, t = lam(n, m, False); F, U = [], []; vong = 2 * np.pi * float(np.mean(r))
    for i in range(m - 1):
        for j in range(n):
            k = (j + 1) % n; a, b, c, d = i * n + j, i * n + k, (i + 1) * n + k, (i + 1) * n + j; u0, u1, v0, v1 = j / n * vong, (j + 1) / n * vong, t[i] * dai, t[i + 1] * dai; F += [(a, b, c), (a, c, d)]; U += [[(u0, v0), (u1, v0), (u1, v1)], [(u0, v0), (u1, v1), (u0, v1)]]
    for j in range(n):
        k = (j + 1) % n; q = lambda x, s: (np.cos(x * 2 * np.pi / n) * r[0] * s + 9 * s, np.sin(x * 2 * np.pi / n) * r[0]); F += [(m * n, k, j), (m * n + 1, (m - 1) * n + j, (m - 1) * n + k)]; U += [[(9., 0), q(j + 1, 1), q(j, 1)], [(-9., 0), q(j, -1), q(j + 1, -1)]]
    K.them(V, F, np.array(U, float) * kUV, xuong); K.dem[ten] = len(F); hm = hm or int(np.clip(dai / .006, 14, 260)); V, _ = lam(hn, hm, True); i, j = np.meshgrid(np.arange(hm - 1), np.arange(hn), indexing="ij"); i, j = i.ravel(), j.ravel(); k = (j + 1) % hn; F = np.stack([i * hn + j, i * hn + k, (i + 1) * hn + k, (i + 1) * hn + j], 1)
    j = np.arange(0, hn, 2); c = hm * hn; F = np.concatenate([F, np.stack([np.full(len(j), c), (j + 2) % hn, j + 1, j], 1), np.stack([np.full(len(j), c + 1), (hm - 1) * hn + j, (hm - 1) * hn + j + 1, (hm - 1) * hn + (j + 2) % hn], 1)]); return them_cao(K, ten, V, F, mat, at or {})


# ================================================================== vat lieu
def tach(n, ten): s = n.add("ShaderNodeSeparateColor"); n.t.links.new(n.attr_color(ten), s.inputs[0]); return s.outputs


def nut_moi(ten): n = Nut(ten); n.co = n.add("ShaderNodeAttribute", attribute_name="goc").outputs["Vector"]; return n      # toa do goc luu trong thuoc tinh 'goc', dich manh ra xa van dung van


def vl_sat(ten="sat"):
    """Vo chitin den nhu sat: mep mon sang, xanh dong, reu, gi, dat bam trong ranh."""
    n = nut_moi(ten); A, B = tach(n, "A"), tach(n, "B"); to, vua, min_ = n.noise(3.2, 5, .6), n.noise(17, 7, .62), n.noise(85, 5, .6); xuoc = n.math("MAXIMUM", n.noise(9, 3, .5, stretch=(34, .7, 14)), n.noise(9, 3, .5, stretch=(.8, 20, 40)))
    c = n.ramp(n.math("ADD", n.math("MULTIPLY", to, .55), n.math("MULTIPLY", vua, .45)), (.32, (.019, .023, .021)), (.48, (.032, .038, .035)), (.62, (.056, .063, .056)), (.75, (.094, .102, .090))); c = n.mix(c, n.mix((0, 0, 0), (1.62, 1.60, 1.56), A[2]), 1., "MULTIPLY")
    xanh = n.math("MULTIPLY", n.ramp(vua, (.40, 0), (.60, 1)), n.ramp(to, (.42, 0), (.62, 1))); c = n.mix(c, (.044, .066, .054), n.math("MULTIPLY", xanh, .40)); k_reu = n.math("MULTIPLY", B[0], n.ramp(vua, (.36, 0), (.56, 1))); c = n.mix(c, n.ramp(min_, (.35, (.045, .055, .028)), (.65, (.135, .140, .085))), k_reu)
    k_gi = n.math("MULTIPLY", B[1], n.ramp(n.noise(26, 7, .7), (.40, 0), (.58, 1))); c = n.mix(c, n.ramp(min_, (.35, (.060, .024, .013)), (.65, (.175, .075, .034))), k_gi); c = n.mix(c, (.20, .195, .19), B[2], "MULTIPLY"); k_mon = n.math("MULTIPLY", A[0], n.ramp(n.noise(48, 5, .65), (.34, .12), (.58, 1)), clamp=True); k_x = n.ramp(xuoc, (.68, 0), (.75, .40))
    c = n.mix(c, (.33, .335, .315), n.math("MAXIMUM", k_mon, n.math("MULTIPLY", n.math("MULTIPLY", k_x, .55), n.math("SUBTRACT", 1., B[2], clamp=True)))); k_ban = n.math("MULTIPLY", A[1], n.ramp(vua, (.25, .55), (.6, 1)), clamp=True); c = n.mix(c, (.026, .025, .022), n.math("MULTIPLY", k_ban, .92)); phi = n.math("MAXIMUM", n.math("MAXIMUM", k_reu, k_gi), k_ban, clamp=True)
    rg = n.mix(n.ramp(n.math("ADD", n.math("MULTIPLY", vua, .6), n.math("MULTIPLY", min_, .4)), (.35, .44), (.62, .74)), .9, phi); rg = n.mix(rg, .78, n.math("MULTIPLY", B[2], .35)); rg = n.mix(rg, .33, n.math("MULTIPLY", k_mon, .85)); kl = n.mix(n.mix(.72, .05, phi), .95, k_mon); cao = n.math("ADD", n.math("MULTIPLY", n.noise(120, 6, .7), .6), n.math("ADD", n.math("MULTIPLY", vua, .8), n.math("MULTIPLY", k_x, -.9)))
    return n.xong(c, rg, kl, cao, .55, .0035)


def vl_dai():
    """Dai kim loai xam bac cham noi hoa van."""
    n = nut_moi("dai"); A, B = tach(n, "A"), tach(n, "B"); vua, to = n.noise(22, 7, .62), n.noise(5, 4, .6); c = n.ramp(vua, (.35, (.095, .095, .088)), (.65, (.20, .198, .184))); c = n.mix(c, (.36, .355, .33), n.math("MULTIPLY", A[0], n.ramp(vua, (.3, .4), (.55, 1)), clamp=True)); k = n.math("MULTIPLY", A[1], n.ramp(vua, (.2, .7), (.55, 1)), clamp=True); c = n.mix(c, (.030, .029, .026), n.math("MULTIPLY", k, .95))
    c = n.mix(c, (.12, .10, .06), n.math("MULTIPLY", n.ramp(to, (.52, 0), (.68, .55)), n.ramp(vua, (.4, 0), (.6, 1)))); return n.xong(c, n.mix(n.ramp(vua, (.35, .34), (.65, .55)), .85, k), n.mix(.95, .15, k), n.noise(150, 5, .7), .3, .002)


def vl_xuong(ten, a, b, v):
    """Xuong / vay nhat: vang xam, o ban, mep sam."""
    n = nut_moi(ten); A, B = tach(n, "A"), tach(n, "B"); vua = n.noise(19, 7, .65); to = n.noise(6, 4, .6); c = n.ramp(vua, (.32, a), (.66, b)); c = n.mix(c, v, n.ramp(to, (.44, 0), (.68, .7))); c = n.mix(c, tuple(min(1, x * 1.35) for x in b), n.math("MULTIPLY", A[0], .55)); c = n.mix(c, (.035, .024, .018), n.math("MULTIPLY", A[1], .85)); c = n.mix(c, (.13, .035, .022), n.math("MULTIPLY", B[1], n.ramp(vua, (.40, 0), (.6, 1))))
    return n.xong(c, n.ramp(vua, (.3, .5), (.7, .78)), 0., n.math("ADD", n.noise(75, 6, .7), n.noise(26, 4, .6, stretch=(3, 3, .5))), .35, .003)


def vl_thit():
    """Thit thoi do sam ben trong, cho uot cho kho, tim bam."""
    n = nut_moi("thit"); A, B = tach(n, "A"), tach(n, "B"); to, vua, min_ = n.noise(4.5, 5, .6), n.noise(20, 7, .65, 1.2), n.noise(70, 6, .7); c = n.ramp(vua, (.34, (.006, .0035, .0035)), (.54, (.022, .0065, .0055)), (.76, (.090, .020, .015))); c = n.mix(c, (.040, .022, .032), n.ramp(to, (.45, 0), (.62, .7))); c = n.mix(c, (.050, .020, .010), n.math("MULTIPLY", B[1], n.ramp(vua, (.4, 0), (.6, 1))))
    c = n.mix(c, (.150, .052, .038), n.math("MULTIPLY", A[0], n.ramp(min_, (.35, .1), (.65, .6)))); c = n.mix(c, (.24, .036, .024), n.math("MULTIPLY", n.ramp(n.noise(11, 5, .7, .6, stretch=(4, 4, .55)), (.54, 0), (.65, 1)), n.ramp(to, (.46, .08), (.60, 1)))); c = n.mix(c, (.007, .005, .005), A[1]); c = n.mix(c, (.011, .010, .009), B[0]); return n.xong(c, n.mix(n.ramp(vua, (.35, .32), (.65, .62)), .92, n.math("MAXIMUM", A[1], B[0])), 0., n.math("ADD", vua, n.math("MULTIPLY", min_, .5)), .5, .005)


SAT, DAI, THIT = vl_sat(), vl_dai(), vl_thit(); VAY = vl_xuong("vay", (.062, .070, .062), (.190, .200, .178), (.105, .098, .078)); XUONG = vl_xuong("xuong", (.060, .050, .038), (.23, .20, .155), (.10, .068, .042))


# ================================================================== chi tiet cua vo
def nut_ngau(L, r, n, dai=(.07, .22), w=.0042):
    """n vet nut tu mep L[0] (uu tien cho khuyet) chay vao trong: gan thang, gay goc nhon, nho dan. Tra ve cac khe cho kep()."""
    q = L[0]; e0, e1 = q - np.roll(q, 1, 0), np.roll(q, -1, 0) - q; lom = e0[:, 0] * e1[:, 1] - e0[:, 1] * e1[:, 0] < 0; k = np.where(lom, 5., 1.); k /= k.sum(); R = []; c = q.mean(0)
    for _ in range(n): i = r.choice(len(q), p=k); R += nut_tu(q[i], np.arctan2(*(c - q[i])[::-1]) + r.uniform(-.5, .5), r.uniform(*dai), r, w * r.uniform(.7, 1.1))
    return R


def nut_tu(p, a, l, r, w=.0036):
    """Mot vet nut tu p theo huong a, dai l; doi khi re mot nhanh nhon."""
    D = lambda x: A3(np.cos(x), np.sin(x)); P = [np.array(p, float) - D(a) * .004]; d, s = 0., r.choice([-1, 1])
    while d < l: x = r.uniform(.016, .05); P.append(P[-1] + D(a + s * r.uniform(.08, .55)) * x); d += x; s = -s if r.random() < .75 else s
    R = [(P, (w, w * .8, w * .5, .0005), .013, "nut")]
    if len(P) > 3 and r.random() < .5: i = r.integers(1, len(P) - 1); b = a + s * r.uniform(.5, .85); R.append(([P[i], P[i] + D(b) * l * .16, P[i] + D(b - s * .3) * l * .36], (w * .6, w * .4, .0005), .009, "nut"))
    return R


def vet_chem(L, r, n, dai=(.10, .28), a0=None):
    """n nhat chem dai, thang, sac: giua rong hai dau nhon, mot mep bong."""
    R = []; q = L[0]; lo, hi = q.min(0), q.max(0); a0 = r.uniform(0, np.pi) if a0 is None else a0
    for _ in range(n):
        p = lo + (hi - lo) * r.uniform(0, 1, (30, 2)); p = p[kc(p, L)[0] > .03]
        if not len(p): break
        a = a0 + r.normal() * .4; l = r.uniform(*dai); t = np.linspace(-.5, .5, 5); w = r.uniform(.0032, .0052); R.append((p[0] + np.outer(t * l, (np.cos(a), np.sin(a))) + np.outer((t * t - .1) * l * r.uniform(-.12, .12), (-np.sin(a), np.cos(a))), (.0006, w * .8, w, w * .6, .0005), .010, "chem"))
    return R


def lo_toac(c, l, w, goc, n, r):
    """Lo thung bi dam toac: khe dai lech, cac luoi kim loai cong len hoac cup xuong quanh mep, vet rach nhon chay ra. Tra ve vong, ham nang, diem phu cho luoi thua, cac vet nut noi tiep."""
    R_ = np.array([[np.cos(goc), np.sin(goc)], [-np.sin(goc), np.cos(goc)]]); M = np.diag([l / 2, w / 2]) @ R_; Mi = np.linalg.inv(M); c = np.asarray(c, float); D = lambda p, a: A3(p * np.cos(a), p * np.sin(a)); g = np.sort((np.arange(n) + r.uniform(-.24, .24, n)) / n * 2 * np.pi + .2 * r.normal()); g[0] = r.normal() * .12; g = np.sort(np.mod(g, 2 * np.pi)); g2 = np.r_[g[1:], g[0] + 2 * np.pi]; doc = np.abs(np.cos(g)); tip = np.where(doc > .6, r.uniform(1.40, 1.85, n), r.uniform(1.10, 1.30, n)); V, amp, Y = [], [], []; luoi = set(r.choice(n, 2, replace=False))
    for i in range(n):
        a, b = g[i], g2[i]; k = b - a; dl = min(.17, k * .2); V.append(D(tip[i], a + r.normal() * .04)); x0, x1 = a + dl * r.uniform(.6, 1.2), b - dl * r.uniform(.6, 1.2); m = lerp(x0, x1, r.uniform(.3, .7)); V.append(D(r.uniform(.94, 1.04), x0))
        if i in luoi: p = r.uniform(.34, .55); m = lerp(x0, x1, r.uniform(.25, .75)); V += [D((1 + p) / 2 + r.uniform(.04, .18), lerp(x0, m, .45)), D(p, m - .10), D(p + .10, m + .12), D((1 + p) / 2 + r.uniform(.04, .18), lerp(m, x1, .5))]; amp.append(r.choice([1, 1, -1]) * r.uniform(.8, 1.2) * w * .5)
        else:
            z_ = max(3, int(k * 2.6)); V += [D(r.uniform(*((.74, .90) if (j + i) % 2 else (.96, 1.12))), lerp(x0, x1, (j + r.uniform(.3, .7)) / z_)) for j in range(z_)]; amp.append(r.uniform(-.1, .5) * w * .3)
        V.append(D(r.uniform(.94, 1.04), x1)); Y += [D(1.24, m), D(1.02, m), D(1.22, a + dl * 2.2)]
    amp = np.array(amp); U = lambda q: c + np.asarray(q) @ M

    def nang(u):
        v = (np.asarray(u) - c) @ Mi; p = LEN(v); t = np.mod(np.arctan2(v[:, 1], v[:, 0]) - g[0], 2 * np.pi); i = np.clip(np.searchsorted(np.r_[g, g[0] + 2 * np.pi] - g[0], t, "right") - 1, 0, n - 1); x = np.minimum(t - (g[i] - g[0]), g2[i] - g[0] - t); return amp[i] * ss(1.30, .35, p) * lerp(1, ss(0, .35, x), ss(.98, 1.16, p))
    nut = [q for i in range(n) if doc[i] > .45 or r.random() < .5 for q in nut_tu(U(D(tip[i] * .97, g[i])), np.arctan2(*(U(D(1, g[i])) - c)[::-1]) + r.normal() * .2, r.uniform(.04, .13), r, .0034)]
    return U(np.array(V)), nang, U(np.array(Y)), nut


def dap(X, seed, k=1.):
    """Mat bi dap bua, ro, nham."""
    f1, f2, i = cells(X, 8.5, seed); g1, _, j = cells(X, 42, seed + 3); return k * (.0062 * (ss(.05, .75, f1) - .6) + fbm(X, 5, 3, seed=seed) * .0065 + fbm(X, 36, 3, seed=seed + 9) * .0016 - .0034 * ss(.80, .97, j) * (1 - ss(.08, .22 + .30 * j, g1)))


def ct_vo(kieu, r, seed, Lp, dau=(), tong=1., reu=0., gi=0., song=None, vien=None, xuoi=None, toi=0., dk=1.):
    """Tao ham chi tiet cho mot tam. kieu: 'vay' (vay rua co khung vien), 'rach' (tam xe). dau: [(kieu, uv, ban kinh)]. toi: do am muoi chung. song(uv) -> khoang cach toi song giua. vien(uv, d) -> khoang cach toi mep co vien day. xuoi(uv) 0..1 tu dinh xuong mep duoi."""
    def f(c):
        X, d, uv = c["X"], c["d"], c["uv"]; z = dap(X, seed, dk * (1. if kieu == "vay" else 1.3)); g = xuoi(uv) if xuoi else np.full(len(uv), .5); n3, n12 = fbm(X, 3.3, 3, seed=seed + 1), fbm(X, 15, 4, seed=seed + 2)
        if kieu == "vay":          # khung vien go cao, ranh, roi cac vong lon len nhu mai rua
            w = vien(uv, d) if vien else d; W = (.034 if vien is None else .115) + n12 * .005; rv = .0058 if vien is None else .0090; v = ss(W + rv, W - rv, w); k_ = ss(-.55, .15, n12 + n3 * .6); z += .0040 * v * k_ - .0050 * k_ * np.exp(-((w - W - rv * .8) / rv) ** 2); c["loi"] *= 1 - .95 * np.exp(-((w - W) / .016) ** 4); c["ban"] += .9 * np.exp(-((w - W - rv * .8) / (rv * 1.3)) ** 2) * ss(-.7, .0, n12)
        else: c["ban"] += .5 * ss(.05, .5, -n3); c["loi"] *= .7
        soc = fbm(np.stack([uv[:, 0], uv[:, 1] * .07, uv[:, 0] * 0 + seed], 1), 34, 3, seed=seed + 5); z += .0016 * soc * ss(-.5, .4, n3); c["ban"] += .35 * ss(.05, .5, -soc)
        if kieu == "vay": k_ = ss(W + .012, W - .020, w) * (ss(.5, .75, g) if vien is None else 1); c["mon"] = np.maximum(c["mon"], .50 * k_ * ss(-.35, .45, fbm(X, 10, 4, seed=seed + 11))); c["tong"] = c["tong"] * (1 + .45 * k_)
        me = ss(.17, .205, fbm(X, 17, 3, seed=seed + 4) - d * 11); z -= .0050 * me; c["mon"] = np.maximum(c["mon"], me * .30 * ss(-.2, .4, n12))
        for k, q, R in dau:
            e = LEN(uv - q)
            if k == "dinh": z += .010 * np.sqrt(np.clip(1 - (e / R) ** 2, 0, 1)) - .004 * np.exp(-((e - R * 1.15) / (R * .22)) ** 2); c["ban"] += .8 * np.exp(-((e - R * 1.15) / (R * .25)) ** 2); c["mon"] = np.maximum(c["mon"], .8 * (e < R * .75))
            elif k == "lom": z -= .010 * np.exp(-(e / R) ** 2) - .003 * np.exp(-((e - R * 1.5) / (R * .4)) ** 2); c["ban"] += .5 * np.exp(-(e / R) ** 2)
            elif k == "vong": z += .0065 * np.exp(-((e - R) / (R * .17)) ** 2) - .004 * (e < R * .8); c["ban"] += .5 * (e < R * .78) + .5 * np.exp(-((e - R * 1.35) / (R * .15)) ** 2); c["mon"] = np.maximum(c["mon"], .75 * np.exp(-((e - R) / (R * .1)) ** 2))
            elif k == "thoi": u = np.abs(uv - q) @ A3(1.25, .8); z += .008 * np.exp(-((u - R) / (R * .16)) ** 2) + .010 * (1 - ss(0, R * .45, u)); c["ban"] += .7 * np.exp(-((u - R * .68) / (R * .16)) ** 2) + .5 * np.exp(-((u - R * 1.3) / (R * .16)) ** 2); c["mon"] = np.maximum(c["mon"], .9 * np.exp(-((u - R) / (R * .1)) ** 2) + (u < R * .3))
            elif k == "dam":           # cho dao cam: mep mop dai theo luoi dao (R = (nua dai, nua rong, goc)), khe that do kep() khac
                l_, w_, a_ = R; v = (uv - q) @ np.array([[np.cos(a_), -np.sin(a_)], [np.sin(a_), np.cos(a_)]]) / (l_, w_); e = LEN(v) * (1 + .18 * fbm(X, 26, 2, seed=seed)); z += -.013 * (1 - ss(.25, 1.25, e)) + .0055 * np.exp(-((e - 1.55) / .28) ** 2) * (.4 + .6 * ss(-.3, .4, fbm(X, 13, 2, seed=seed + 7))); c["ban"] += .9 * (1 - ss(.4, 1.2, e)); c["phu"] += .5 * (1 - ss(.6, 1.9, e)); c["gi"] += .5 * (1 - ss(1, 2.6, e))
            elif k == "toac": c["phu"] += .55 * (1 - ss(R * .7, R * 1.7, e + n12 * .02)); c["gi"] += .45 * (1 - ss(R, R * 2, e + n12 * .03)) * ss(-.2, .4, n3)
        if song is not None: e = song(uv); k_ = ss(-.45, .45, n12) * lerp(.45, 1, ss(.1, .6, g)); x = ss(.05, .5, g); c["mon"] = np.maximum(c["mon"], np.maximum((1 - ss(.004, .011 + .018 * k_ * x, e)) * lerp(.25, 1, k_), .62 * (1 - ss(.0, .085, e)) * k_ * x)); c["tong"] = c["tong"] * (1 + .55 * np.exp(-(e / .11) ** 2) * x); z += .004 * (1 - ss(.0, .012, e))
        c["ban"] += .85 * (1 - ss(.0, .22, g)) * ss(-.5, .4, n3 + .3) + .30 * ss(.0, .5, n12) * ss(-.2, .4, n3); c["tong"] = c["tong"] * tong * (1 + .22 * n3); c["reu"] += reu * ss(-.35, .35, n3 + .25); c["gi"] += gi * ss(-.05, .45, fbm(X, 6, 3, seed=seed + 6)) + .30 * ss(.25, .6, fbm(X, 7, 3, seed=seed + 8))
        # muoi: day o phan tren (chui duoi tam ke), dong o ranh mep, loang to nho khong deu
        m1, m2 = fbm(X, 2.1, 3, seed=seed + 21), fbm(X, 7.5, 4, seed=seed + 22); muoi = (.95 * (1 - ss(.02, .42, g + m2 * .22)) if xuoi else 0) + .60 * ss(.02, .42, m1 + m2 * .55) + .38 * (1 - ss(.015, .075, d + m2 * .03)) * (kieu == "vay"); s_ = np.exp(-(song(uv) / .07) ** 2) * ss(.1, .5, g) if song is not None else 0; c["phu"] += toi + (1 - toi) * np.clip(muoi, 0, 1) * .62 * (1 - .8 * s_); return z
    return f

# ================================================================== vi tri tren DIA
def Pc(*a): return [(t * np.sin(np.radians(h)), t * np.cos(np.radians(h))) for h, t in a]      # (goc tu sau vong sang trai boss, t)
def Gu(q): return [(-x, y) for x, y in q]


CHI = next((sys.argv[i + 1].split(",") for i, a in enumerate(sys.argv) if a == "--chi"), None); LAM = lambda k: CHI is None or k in CHI
CUA = cua_tay()
_s, _t = np.meshgrid(np.arange(720) / 720, np.linspace(.01, 1, 200)); _X = mai(_s, _t).reshape(-1, 3); _D = np.stack([(_t * np.sin(2 * np.pi * _s)).ravel(), (_t * np.cos(2 * np.pi * _s)).ravel()], 1)
def len_dia(P): return _D[np.argmin(((_X - np.asarray(P, float)) ** 2).sum(1))]
def moc(p, z=0.): p = np.asarray(p, float); return dia(p) + phap(p) * z


CD = {k: len_dia(v) for k, v in CUA.items()}; BD = np.array([len_dia(c) for c in spline(BAND, 14)]); XB = lambda y: np.interp(y, BD[::-1, 1], BD[::-1, 0]); print("CUA", {k: v.round(2) for k, v in CD.items()})
VOK = Thap("mai_vo"); DAM = {}


# ================================================================== LOP VO NAT: ban do cao tren dia, xep hang nghin manh chong nhau roi khac lo, cuon, khe than
THAN = [((-.385, -.72), .16, 1.), ((-.49, -.71), .12, .95), ((-.76, -.44), .10, .7), ((-.344, -.49), .07, .7), ((-.21, -.27), .06, .5), ((-.40, -.34), .07, .55), ((.55, -.63), .12, .9), ((.68, -.47), .14, .9), ((.50, -.50), .09, .8), ((.56, -.29), .06, .7), ((.36, -.21), .05, .7), ((.20, -.25), .06, .5), ((.17, -.42), .06, .5),
        ((-.86, .02), .10, .6), ((.90, .06), .10, .7), ((-.62, -.12), .07, .5), ((.74, -.12), .07, .5), ((.40, -.74), .07, .6), ((-.50, .16), .06, .5), ((.48, .18), .06, .5)]        # (cho, ban kinh m, do manh)
MAU = np.array([(.026, .034, .030), (.022, .028, .034), (.052, .049, .036), (.075, .082, .072), (.150, .165, .152), (.046, .034, .026), (.034, .046, .040)]); PM = np.array([.27, .20, .16, .13, .07, .09, .08])


def mo(Z, s):
    """Lam mo Gauss (s: so o) bang FFT."""
    k = np.fft.fftfreq(Z.shape[0]); m = np.fft.rfftfreq(Z.shape[1]); return np.fft.irfft2(np.fft.rfft2(Z) * np.exp(-2 * (np.pi * s) ** 2 * (k[:, None] ** 2 + m[None] ** 2)), Z.shape)


class Nat:
    """Ban do cao cua lop vo: H (m, theo phap tuyen mai), mau, cac mat na."""
    def __init__(s, buoc):
        n = int(2.06 / buoc) + 1; s.n = n; s.ax = np.linspace(-1.03, 1.03, n); s.b = s.ax[1] - s.ax[0]; x, y = np.meshgrid(s.ax, s.ax); s.P = np.stack([x, y], -1); s.T = np.hypot(x, y); q = s.P.reshape(-1, 2); s.X = dia(q).reshape(n, n, 3); s.N = phap(q).reshape(n, n, 3); X = s.X.reshape(-1, 3)
        F = lambda f, o, sd: fbm(X, f, o, seed=sd).reshape(n, n)
        s.W = np.stack([F(7, 3, 71) * .020 + F(26, 2, 73) * .006, F(7, 3, 72) * .020 + F(26, 2, 74) * .006], -1); s.f3, s.f9, s.f40 = F(2.6, 3, 75), F(9, 3, 76), F(40, 3, 77)
        s.sau = ss(-.02, .22, y + .05 * np.sin(x * 11)); s.H = -.060 + .060 * F(1.7, 3, 78) + .022 * F(6, 3, 79); s.H0 = s.H + .045; s.M = np.broadcast_to(np.array((.018, .016, .015)), (n, n, 3)).copy(); s.D = np.full((n, n), .0); s.tong = np.ones((n, n)); s.den = np.zeros((n, n)); s.lop = np.zeros((n, n))

    def o(s, p0, R):
        """cua so quanh p0 ban kinh R met: lat cat, toa do met da be cong"""
        _, A, _ = ban_do(p0); r = R / np.linalg.svd(A)[1].min(); i = np.searchsorted(s.ax, [p0[0] - r, p0[0] + r]); j = np.searchsorted(s.ax, [p0[1] - r, p0[1] + r]); k = (slice(max(j[0], 0), j[1]), slice(max(i[0], 0), i[1])); return k, (s.P[k] - p0) @ A + s.W[k]

    def manh(s, r, p0, R, z, ngh, cong_, day=.012, sang=1.):
        """mot manh chitin: da giac meo, nghieng, mep cong len (mot phia hoac ca vong), chong len nhung gi thap hon"""
        k, u = s.o(p0, R * 1.5)
        if min(u.shape[:2]) < 3: return
        m = r.integers(4, 8); a = (np.arange(m) + r.uniform(-.38, .38, m)) / m * 2 * np.pi + r.uniform(0, 7); b = R * r.uniform(.45, 1.05, m); dg = np.min([bb - u @ A3(np.cos(aa), np.sin(aa)) for aa, bb in zip(a, b)], 0)
        for _ in range(r.integers(0, 3)):      # me khuyet
            g = r.uniform(0, 2 * np.pi); e = A3(np.cos(g), np.sin(g)); v = u - e * R * r.uniform(.45, .8); x, y = v @ e, v @ A3(-e[1], e[0]); dg = np.minimum(dg, np.maximum(-x - .0, np.abs(y) - (x + R * .1) * r.uniform(.25, .7)) if r.random() < .7 else LEN(v) - R * r.uniform(.12, .3))
        tr = dg > 0
        if tr.sum() < 4: return
        H = s.H[k]; hc = .68 * np.quantile(H[tr], .5) + .32 * s.H0[k].mean() + z; g = r.uniform(0, 2 * np.pi); e = A3(np.cos(g), np.sin(g)); x = u @ e; g2 = g + r.normal() * .5; y = u @ A3(np.cos(g2), np.sin(g2)); h = hc + np.clip(x * ngh + cong_[0] * np.maximum(y, 0) ** 2 / R + cong_[1] * (u ** 2).sum(-1) / R, -.06, .072) - .0045 * (1 - np.clip(dg / .006, 0, 1)) ** 2 + .004 * s.f9[k]
        w = tr & (h > H); s.H[k] = np.where(w, h, H); c = MAU[r.choice(len(MAU), p=PM)] * r.uniform(.45, 1.15) * sang; s.M[k][w] = c; s.D[k] = np.where(w, dg, np.where(~tr & (h > H - .01), np.minimum(s.D[k], 1), s.D[k])); s.den[k][w] = 0; s.lop[k] = np.where(w, r.random(), s.lop[k])

    def lo(s, r, p0, R, kieu):
        """lo thung mep vom: 'lo' thung sau, 'cuon' ong / vay cuon nho cao mieng rach, 'buou' cuc loi"""
        k, u = s.o(p0, R * 1.9)
        if min(u.shape[:2]) < 3: return
        g = r.uniform(0, np.pi); q = np.stack([u @ A3(np.cos(g), np.sin(g)), u @ A3(-np.sin(g), np.cos(g)) * r.uniform(1.0, 1.9)], -1); e = LEN(q) / R; th = np.arctan2(q[..., 1], q[..., 0]); f0 = r.uniform(0, 7); H = s.H[k]; hc = np.median(H[e < 1.1]) if (e < 1.1).any() else 0
        if kieu == "buou": h = hc - .3 * R + R * .95 * np.sqrt(np.clip(1 - (e / 1.05) ** 2, 0, 1)); w = (e < 1.05) & (h > H); s.H[k] = np.where(w, h, H); s.M[k][w] = MAU[r.choice(len(MAU), p=PM)] * r.uniform(.7, 1.2); return
        rach = 1 + .35 * np.sin(th * r.integers(2, 4) + f0) + .20 * np.sin(th * r.integers(4, 7) + f0 * 2); cao = (R * .55 if kieu == "cuon" else R * .20) * rach; vanh = cao * np.exp(-((e - 1.02) / (.17 if kieu == "cuon" else .24)) ** 2); trong = 1 - ss(.70, .97, e); day = hc - (R * 1.5 if kieu == "lo" else R * .9)
        h = np.maximum(H, hc + vanh - .012) if kieu == "cuon" else H + vanh; h = np.where(e < 1.6, h, H); s.H[k] = lerp(h, np.minimum(h, day), trong); s.den[k] = np.maximum(s.den[k], trong)
        if kieu == "cuon": w = (e > .8) & (e < 1.35) & (h > H); s.M[k][w] = MAU[r.choice([0, 2, 3, 4, 4, 6])] * r.uniform(.8, 1.4)

    def rac(s, r, n, xa, sau_=1.):
        """n cho ngau nhien (uu tien phia truoc va hai ben), khong de len dai kim loai / cua tay"""
        R = []
        while len(R) < n:
            p = r.uniform(-1, 1, 2); t = LEN(p)
            if t > .99 or (p[1] > .18 and r.random() > .25 * sau_) or (p[1] < 0 and abs(p[0] - XB(p[1])) < xa) or any(LEN(p - c) < .10 for c in CD.values()): continue
            R.append(p)
        return R

    def dung(s):
        r = RNG(20); Z = lambda a, b: r.uniform(a, b)
        for p in s.rac(r, 120, .02): s.manh(r, p, Z(.12, .22), Z(-.02, .015), Z(-.22, .22), (Z(-.1, .35), Z(-.15, .15)))
        for p in s.rac(r, 70, .06): s.lo(r, p, Z(.035, .080), "lo")
        for p in s.rac(r, 430, .04): s.manh(r, p, Z(.060, .13), Z(-.010, .018), Z(-.38, .38), (Z(-.2, .9), Z(-.25, .35)))
        for p in s.rac(r, 170, .07): s.lo(r, p, Z(.024, .064), r.choice(["lo", "cuon", "cuon", "cuon", "buou"]))
        for p in s.rac(r, 560, .05): s.manh(r, p, Z(.030, .085), Z(-.004, .016), Z(-.55, .55), (Z(-.2, 1.9), Z(-.3, .8)), sang=1.15)
        for p in s.rac(r, 190, .08): s.lo(r, p, Z(.014, .042), r.choice(["lo", "lo", "cuon", "cuon", "buou"]))
        for p in s.rac(r, 260, .05): s.manh(r, p, Z(.014, .034), Z(.0, .010), Z(-.6, .6), (Z(0, 1.2), Z(0, .6)), sang=1.3)
        n = s.n; T = s.T; H = s.H; H = np.where(H > .02, .025 + .065 * np.tanh((H - .025) / .065), H); a_ = np.degrees(np.arctan2(s.P[..., 0], s.P[..., 1])) % 360; H = H + .045 * np.exp(-((T - .93) / .035) ** 2) * ss(136, 146, a_) * ss(206, 196, a_)
        for c in CD.values(): e = np.linalg.norm(s.X - dia(c), axis=-1) + s.W[..., 0] * .8; H = H + .040 * np.exp(-((e - .135) / .035) ** 2) * (1 + .6 * s.f9); H = lerp(H, -.13, 1 - ss(.085, .120, e)); s.den = np.maximum(s.den, 1 - ss(.08, .13, e))
        H = lerp(H, -.088 + .38 * (H - H.mean()), s.sau); x, y = s.P[..., 0], s.P[..., 1]; bn = (1 - ss(.16, .21, np.abs(x - XB(y)) * 2.1)) * (y < .02); H = lerp(H, np.clip(H, -.005, .004), bn); H = lerp(H, .25 * H, ss(.955, .995, T)); s.H = H = H + .0035 * s.f9 + .0016 * s.f40
        px = lambda m: m / (s.b * 2.0)                           # met -> so o (1 don vi dia ~ 2 m)
        s.m2, s.m5 = H - mo(H, px(.012)), H - mo(H, px(.045)); s.m1 = mo(H, px(.0022)) - mo(H, px(.0070)); gy, gx = np.gradient(H, s.b * 2.0); s.doc = np.hypot(gx, gy)
        # khe than: chi o day khe, quanh cac diem THAN
        E = np.zeros((n, n)); rd = ridged(s.X.reshape(-1, 3) + s.W.reshape(-1, 2)[:, [0, 1, 0]] * 1.5, 7.5, 3, .55, 81).reshape(n, n)
        for p, R, k in THAN: d = np.linalg.norm(s.X - dia(np.array(p)), axis=-1); E = np.maximum(E, k * np.exp(-(d / R) ** 2))
        khe = ss(.004, -.022, s.m5); net = ss(.42, .74, rd); s.E = np.clip(E * (khe * (.30 + .9 * net) + .55 * net * ss(.012, -.006, s.m5)) * 1.25 - .10, 0, 1) * (1 - s.sau * .6) * (1 - .8 * bn) * ss(.985, .95, T)
        # mau: day khe den, mep mon sang, sac than hong quanh cho chay
        to = np.clip(1.05 + 9 * s.m5, .28, 1.5) * (1 - .82 * s.den) * lerp(1, .45, ss(.9, 2.2, s.doc)) * (1 + .35 * s.f3 + .25 * s.f9) * lerp(1, .55, s.sau); s.mon = np.clip(ss(.0014, .0052, s.m1) * (1 - .8 * s.sau) * ss(-.25, .35, s.f9 + .3 * s.f3) * ss(-.020, .010, s.m5) * (1 - s.den), 0, 1); s.mau = s.M * to[..., None]; s.ban = np.clip(ss(.004, -.03, s.m5) + s.den * .8, 0, 1)
        nong = ss(.05, .5, mo(s.E, px(.012))); s.mau = lerp(s.mau, s.mau * (.55, .40, .36) + np.array((.012, .002, .0)), nong[..., None]); return s


def luoi_dia(T, b):
    """O vuong trong hinh tron, mep hut ve duong tron don vi. Tra ve chi so diem dung, tu giac, vi tri moi."""
    n = T.shape[0]; k = T < 1 - b * .35; c = k[:-1, :-1] & k[1:, :-1] & k[:-1, 1:] & k[1:, 1:]; y, x = np.nonzero(c); i = y * n + x; F = np.stack([i, i + 1, i + n + 1, i + n], 1); u = np.unique(F); M = np.zeros(n * n, int); M[u] = np.arange(len(u)); F = M[F]; a = F.ravel(); q = np.roll(F, -1, 1).ravel(); w = len(u) + 1; v = ~np.isin(a * w + q, q * w + a); return u, F, np.unique(np.stack([a[v], q[v]], 1))


def vl_nat():
    """Chitin vo nat: mau tung manh (M), mep mon sang lanh, khe den, than do phat sang (E)."""
    n = nut_moi("nat"); A = tach(n, "A"); M_, E_ = n.attr_color("M"), tach(n, "E")[0]; vua, min_, to = n.noise(24, 7, .66), n.noise(95, 6, .7), n.noise(5, 4, .6); soc_ = n.noise(11, 4, .6, stretch=(1, 1, 9)); c = n.mix(n.mix(M_, (1.9, 1.9, 1.9), 1., "MULTIPLY"), n.ramp(n.math("ADD", n.math("MULTIPLY", vua, .6), n.math("MULTIPLY", min_, .4)), (.32, .20), (.50, .53), (.68, 1.)), 1., "MULTIPLY")
    c = n.mix(c, n.mix(c, (1.25, .80, .62), 1., "MULTIPLY"), n.ramp(n.noise(9, 6, .7), (.52, 0), (.66, .8))); k_m = n.math("MULTIPLY", A[0], n.ramp(vua, (.30, .25), (.55, 1)), clamp=True); c = n.mix(c, (.31, .35, .335), n.math("MULTIPLY", k_m, .70)); c = n.mix(c, (.008, .007, .007), n.math("MULTIPLY", A[1], .72))
    rg = n.mix(n.ramp(n.math("ADD", n.math("MULTIPLY", vua, .5), n.math("MULTIPLY", soc_, .5)), (.36, .30), (.62, .62)), .92, A[1]); rg = n.mix(rg, .26, n.math("MULTIPLY", k_m, .8)); m = n.xong(c, rg, n.mix(.18, .45, k_m), n.math("ADD", n.math("MULTIPLY", min_, .7), n.math("ADD", n.math("MULTIPLY", vua, .9), n.math("MULTIPLY", soc_, .5))), .6, .004)
    e = n.math("MULTIPLY", E_, n.ramp(n.noise(48, 5, .7), (.34, .35), (.60, 1.25))); p = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED"); n.put(p.inputs["Emission Color"], n.ramp(e, (.03, (0, 0, 0)), (.20, (.16, .008, .001)), (.48, (.75, .055, .006)), (.85, (1., .26, .035)))); p.inputs["Emission Strength"].default_value = 1.; return m


NATM = vl_nat() if LAM("nat") else None


def lop_vo():
    C = Nat(.0032 if NHANH else .0024); C.dung(); u, F, _ = luoi_dia(C.T, C.b); P = C.P.reshape(-1, 2)[u]; bien = luoi_dia(C.T, C.b)[2]; P[bien] /= LEN(P[bien])[:, None]; Hh = C.H.reshape(-1)[u]; V = C.X.reshape(-1, 3)[u] + C.N.reshape(-1, 3)[u] * Hh[:, None]; V[bien] = dia(P[bien] * .99999); h = luoi_nhanh("cao_nat", V, F, NATM); f = lambda Z: Z.reshape(-1)[u]
    h.data.attributes.new("goc", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", V.astype(np.float32).ravel()); paint(h, "M", C.mau.reshape(-1, 3)[u]); paint(h, "A", np.stack([f(C.mon), f(C.ban), f(C.den)], 1)); paint(h, "E", np.stack([f(C.E)] * 3, 1)); print("lop vo cao", len(F), "than %.1f %%" % (100 * (f(C.E) > .22).mean()), "%.0fs" % (time.time() - T0))
    # ban thap: luoi thua tu cung ban do cao, giam dan, UV = toa do dia
    b = .0068; n = int(2.06 / b) + 1; ax = np.linspace(-1.03, 1.03, n); x, y = np.meshgrid(ax, ax); T = np.hypot(x, y); u, F, bien = luoi_dia(T, ax[1] - ax[0]); P = np.stack([x, y], -1).reshape(-1, 2)[u]; P[bien] /= LEN(P[bien])[:, None]; k = (P + 1.03) / C.b; i = np.clip(k.astype(int), 0, C.n - 2); w = k - i; Hm = mo(C.H, .0030 / C.b * 1.0)
    H = (Hm[i[:, 1], i[:, 0]] * (1 - w[:, 0]) + Hm[i[:, 1], i[:, 0] + 1] * w[:, 0]) * (1 - w[:, 1]) + (Hm[i[:, 1] + 1, i[:, 0]] * (1 - w[:, 0]) + Hm[i[:, 1] + 1, i[:, 0] + 1] * w[:, 0]) * w[:, 1]; V = dia(np.clip(P, -.99999, .99999)) + phap(P * .9999) * H[:, None]; V[bien] = dia(P[bien] * .99999); o = mesh("mai_trong", V, F, uv=(.5 + P * .496)[F].reshape(-1, 2)); m = o.modifiers.new("d", "DECIMATE"); m.ratio = SO_TG / (len(F) * 2); m.use_collapse_triangulate = True; apply(o); print("lop vo thap", tris(o)); return h, o


SO_TG = 17500


def lot():
    """Mat trong toi, kin: mot vom nho hon quay mat vao trong, mep chui duoi mep lop vo; sau vom mu trum nang len cho dinh mu cua boss (mu_)."""
    t = np.array([.997, .985, .93, .80, .60, .38, .16]); z = np.array([.005, -.065, -.12, -.15, -.16, -.16, -.16])
    def lam(n, t, z, k=0.):
        a = np.linspace(0, 2 * np.pi, n, False); P = np.stack([t[:, None] * np.sin(a), t[:, None] * np.cos(a)], -1); q = P.reshape(-1, 2); zz = np.repeat(z, n); mu_ = ss(.62, .36, np.abs(q[:, 0])) * ss(-.30, -.52, q[:, 1]) * ss(0, -.06, zz); X = dia(q) + phap(q) * (zz + .055 * mu_)[:, None]; m = len(t); X = X + phap(q) * (k * (1 - .7 * mu_) * fbm(X, 7, 4, seed=5) * (zz < -.05))[:, None]; i, j = np.meshgrid(np.arange(m - 1), np.arange(n), indexing="ij"); i, j = i.ravel(), j.ravel(); r = (j + 1) % n; F = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + r, i * n + r], 1); return X, F, q
    X, F, q = lam(40, t, z); X = np.vstack([X, moc((0, .001), -.16)]); q = np.vstack([q, (0, 0)]); m = len(t); T = [(( m - 1) * 40 + j, m * 40, (m - 1) * 40 + (j + 1) % 40) for j in range(40)]; f = [tuple(v) for v in F] + T; o = mesh("lot", X, f, uv=np.concatenate([(.068 + q[list(v)] * .060) for v in f]))
    o.data.flip_normals() if (normals(o)[:40 * 3] * phap(q[:40 * 3])).sum() > 0 else None; tt = np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, m), t); zz = np.interp(np.linspace(0, 1, 60), np.linspace(0, 1, m), z); X, F, q2 = lam(260, tt, zz, .030); h = luoi_nhanh("cao_lot", X, F, NATM); (normals(h) * phap(q2)).sum() > 0 and h.data.flip_normals()
    h.data.attributes.new("goc", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", X.astype(np.float32).ravel()); paint(h, "M", np.broadcast_to((.020, .014, .013), (len(X), 3))); paint(h, "A", np.stack([0 * X[:, 0], .45 + 0 * X[:, 0], 0 * X[:, 0]], 1)); paint(h, "E", 0 * X); return h, o


if LAM("nat"): NAT_H, NAT_L = lop_vo(); LOT_H, LOT_L = lot()


# ================================================================== cac tam mai rua phia sau: vien ve tren DIA
VO = {     # ten: (vien, kieu, L0, L1, tuy chon)
    "C0": ([(-.22, -.085), (-.11, -.135), (0, -.115), (.08, -.145), (.18, -.10), (.28, -.04), (.31, .08), (.26, .17), (.13, .205), (.05, .21), (0, .235), (-.07, .20), (-.15, .205), (-.26, .16), (-.32, .05)], "vay", .040, .050, dict(song=1, T=.030, tong=.60, toi=.25, nut=5, chem=3)),
    "K1": ([(.105, .20), (.051, .16), (0, .15), (-.058, .16), (-.094, .20), (-.102, .279), (-.132, .324), (-.137, .351), (-.106, .372), (-.06, .386), (0, .412), (.055, .389), (.097, .368), (.132, .35), (.132, .324), (.083, .282)], "vay", .022, .092, dict(song=1, T=.034, tong=1.25, gi=0.2, dau=[("dinh", (.052, .27), .016), ("dinh", (.085, .325), .013), ("dinh", (-.09, .33), .012)])),
    "K2": ([(.078, .375), (.042, .355), (0, .35), (-.046, .355), (-.08, .38), (-.099, .456), (-.135, .503), (-.158, .543), (-.085, .577), (0, .622), (.086, .581), (.160, .552), (.13, .507), (.102, .456)], "vay", .024, .100, dict(song=1, T=.036, tong=1.4, gi=0.3, dau=[("thoi", (0, .475), .030)])),
    "K3": ([(.106, .56), (.062, .545), (0, .545), (-.059, .545), (-.098, .565), (-.123, .625), (-.172, .655), (-.206, .708), (-.113, .742), (0, .792), (.107, .753), (.180, .72), (.190, .686), (.148, .664), (.123, .625)], "vay", .022, .098, dict(song=1, T=.036, tong=1.2, gi=0.25, dau=[("vong", (-.085, .665), .040), ("dinh", (.075, .62), .016), ("dam", (-.155, .69), .5)], nut=3)),
    "K4": (Pc((-19, 1.012), (-10, 1.026), (0, 1.055), (10, 1.026), (19.5, 1.012), (19, .90), (16.5, .83), (12, .73), (5, .72), (0, .725), (-5, .72), (-12, .73), (-17, .82), (-18.5, .9)), "vay", .012, .046, dict(song=1, vien=1, T=.036, tong=1., gi=0.2, dau=[("lom", (.10, .82), .040), ("lom", (.135, .87), .022), ("lom", (-.16, .84), .030)], nut=3)),
    "L2": (Pc((20.5, 1.01), (28, 1.015), (36.5, 1.01), (37, .9), (34, .80), (29, .745), (22, .73), (13.5, .735), (17.5, .83), (20, .9)), "vay", .004, .034, dict(vien=1, T=.032, tong=.95, gi=0.15)),
    "L1": (Pc((37.5, 1.01), (46, 1.015), (55, 1.01), (56, .90), (53, .79), (46, .74), (39, .73), (35, .78), (38, .90)), "vay", .004, .036, dict(vien=1, T=.032, tong=1.05, gi=0.2, reu=.15)),
    "SB": (Pc((56, 1.01), (64, 1.02), (73, 1.01), (74.5, .9), (74, .81), (69, .74), (62, .735), (54.5, .78), (57, .9)), "vay", .004, .034, dict(vien=1, T=.032, reu=.2)),
    "L3": (Pc((34, .79), (42, .785), (47, .775), (49, .67), (46, .56), (40, .51), (33, .53), (31, .64), (31.5, .72)), "vay", .010, .070, dict(tong=1.05, gi=.25)),
    "SC": (Pc((48, .79), (56, .805), (64, .785), (65, .69), (62, .58), (55, .54), (48, .56), (50.5, .67)), "vay", .010, .068, dict(tong=.9, reu=.45)),
    "SD": (Pc((66, .785), (72, .76), (79, .755), (80, .65), (74, .58), (66, .565), (63.5, .59), (66.5, .69)), "vay", .010, .072, dict(tong=1., gi=0.2, reu=.3)),
    "SU": (Pc((39, .565), (46, .59), (55, .575), (63, .595), (62, .48), (55, .38), (45, .34), (37, .38), (36, .48)), "vay", .014, .074, dict(tong=.95, gi=0.3)),
    "F1": ([(.345, .29), (.226, .235), (.09, .225), (.06, .301), (.05, .396), (.095, .449), (.14, .55), (.221, .556), (.313, .585), (.35, .523), (.350, .40)], "rach", .008, .050, dict(tong=1.0, gi=.5, xe=(.011, .4, .04), lo=[(.225, .430, .32, .125, 1.25, 5)])),
    "F2": ([(.330, .56), (.241, .53), (.12, .53), (.11, .583), (.175, .604), (.140, .623), (.165, .658), (.205, .700), (.245, .74), (.268, .650), (.292, .725), (.335, .66)], "rach", .008, .052, dict(tong=1.75, xe=(.010, .3, .03), T=.018)),
    "R2": (Gu(Pc((20.5, 1.01), (28, 1.016), (36.5, 1.01), (37.5, .9), (35, .78), (29, .74), (22, .735), (14, .735), (18, .83), (20, .9))), "vay", .004, .034, dict(vien=1, T=.032, tong=.95, gi=.2)),
    "R1": (Gu(Pc((37.5, 1.01), (46, 1.018), (56, 1.01), (57, .90), (54, .78), (46, .725), (39, .735), (36, .78), (38.5, .90))), "vay", .004, .036, dict(vien=1, T=.032, tong=1.05, gi=0.25)),
    "RB": (Gu(Pc((57, 1.01), (66, 1.02), (76, 1.01), (77, .90), (74, .79), (67, .75), (60, .745), (55, .78), (58, .9))), "vay", .004, .034, dict(vien=1, T=.032, tong=.9, gi=.2)),
    "RS": (Gu(Pc((33, .79), (42, .765), (52, .785), (60, .765), (63, .66), (60, .54), (53, .48), (45, .44), (38, .48), (32, .59), (30, .7))), "vay", .010, .074, dict(tong=.95, gi=.5, reu=.3, nut=3, chem=2)),
    "RC": (Gu(Pc((62, .775), (72, .80), (82, .80), (90, .785), (93, .68), (86, .58), (77, .54), (66, .50), (62, .54), (65, .66))), "vay", .010, .074, dict(tong=1.0, nut=3, chem=2, xe=(.007, .3, .03))),
    "E1": ([(-.05, .399), (-.095, .36), (-.165, .28), (-.245, .30), (-.268, .373), (-.204, .394), (-.186, .45), (-.245, .481), (-.271, .54), (-.188, .555), (-.13, .54), (-.10, .498), (-.075, .457)], "rach", .008, .050, dict(tong=1.25, gi=.6, xe=(.010, .4, .035), T=.024)),
    "E2": ([(-.12, .57), (-.191, .545), (-.277, .565), (-.36, .60), (-.36, .66), (-.268, .642), (-.285, .72), (-.225, .725), (-.17, .655), (-.14, .611)], "rach", .008, .052, dict(tong=1.75, xe=(.010, .3, .03), T=.018)),
}
def tam_vo(i, ten, q, kieu, L0, L1, T=.026, tong=1., reu=0., gi=0., nut=2, chem=1, dau=(), song=0, vien=0, lo=(), toi=0., **kw):
    r = RNG(100 + i); q = np.array(q, float); p0, A, Ai = ban_do(q.mean(0)); uv = lambda p: (np.asarray(p, float) - p0) @ A; pd = lambda u: p0 + u @ Ai; t = LEN(q); t0, t1 = t.min(), t.max(); xd = lambda u: np.clip((LEN(pd(u)) - t0) / (t1 - t0), 0, 1)
    if ten == "C0": xd = lambda u: np.clip(LEN(pd(u)) / .27, 0, 1)
    a, k, s = kw.get("xe", (.007, .38, .022) if vien else (.005, .22, .024)); mep = (lambda p: .35 if LEN(pd(p[None]))[0] > .985 else 1.) if t1 > 1 else None; Lp = [xe(uv(q), r, .085 if kieu == "vay" else .075, a if kieu == "vay" else a * .6, k, s if kieu == "vay" else s * 1.25, mep)]
    TO = [lo_toac(uv(l[:2]), *l[2:], RNG(60 + i + 7 * j)) for j, l in enumerate(lo)]; Lp += [x[0] for x in TO]
    ng = r.normal(size=2) * (.014 if kieu == "vay" else .035) * (0 if song else 1); sc = float(LEN(A[0])); nh = lambda u: np.abs(pd(u)[:, 0]) * sc; vc = lambda u: ss(.0, .5, xd(u))

    Lq = [uv(q)]

    def lift(u, d):
        X = dia(pd(u)); z = lerp(L0, L1, xd(u) ** 1.15) + fbm(X, 2.6, 2, seed=40 + i) * (.006 if kieu == "vay" else .012) + u @ ng + sum(x[1](u) for x in TO)
        if kieu == "vay": z = z + (.115 if not song else .05) * np.clip(kc(u, Lq)[0], 0, .10 if not song else .06)
        if song: e = nh(u); z = z + (.052 * np.clip(1 - e / .30, 0, 1) ** 1.15 + .008 * np.exp(-(e / .011) ** 2)) * lerp(.45, 1, vc(u))
        if vien: z = z + .036 * ss(.930, 1.03, LEN(pd(u))) + .005 * ss(.934, .954, LEN(pd(u)))
        return z
    D = [("dam", uv(p), (.042, .020, R)) if k_ == "dam" else (k_, uv(p), R) for k_, p, R in dau]; Lh = Lp[0]
    them = uv([(0, y) for y in np.arange(q[:, 1].min() + .02, q[:, 1].max(), .055)]) if song else None
    KH = nut_ngau(Lp, r, nut) + [x for y in TO for x in y[3]] + vet_chem(Lp, r, chem, (.10, .30) if kieu == "vay" else (.08, .24), r.uniform(.2, 1.2))
    for k_, p, R in D:
        if k_ == "dam": h_ = A3(np.cos(R[2]), np.sin(R[2])); KH = [(np.array([p - h_ * R[0], p, p + h_ * R[0]]), (.0040, .0095, .0040), .018, "khe")] + KH + nut_tu(p + h_ * R[0], R[2] + r.normal() * .3, r.uniform(.04, .12), r, .0034) + nut_tu(p - h_ * R[0], R[2] + np.pi + r.normal() * .3, r.uniform(.03, .08), r, .0030)
    D += [("toac", uv(l[:2]), (l[2] + l[3]) / 4) for l in lo]
    f = ct_vo(kieu, r, 300 + i * 7, Lh, D, tong, reu, gi, nh if song else None, (lambda u, d: np.minimum((1.012 - LEN(pd(u))) * 1.75, 9)) if vien else None, xd, toi); return tam(VOK, ten, Lp, lambda u: (dia(pd(u)), phap(pd(u))), lift, SAT, T, .0095 if kieu == "vay" else .0065, f, g=.125 if kieu == "vay" else .10, them=them, r=r, khe=KH, tu_do=np.concatenate([x[2] for x in TO]) if TO else None)


if LAM("vo"):
    for i, (k, (q, kieu, L0, L1, o)) in enumerate(VO.items()): tam_vo(i, k, q, kieu, L0, L1, **o)


# ================================================================== manh chitin that cong len tren lop vo: cho dang ngoai nham nho
def manh_cong(ten, p, R, r, z0, tilt, cong_, T=.013, tong=1., gi=0., dai_=1., goc=None, toi=.30):
    """p: cho tren dia. tilt: (huong, do doc) mep chech len; cong_: do cong (duong = mep vom len)."""
    p0, A, Ai = ban_do(p); m = r.integers(6, 10); a = (np.arange(m) + r.uniform(-.36, .36, m)) / m * 2 * np.pi; q = np.stack([np.cos(a), np.sin(a)], 1) * (R * r.uniform(.60, 1.12, (m, 1))) * (dai_, 1 / dai_ ** .5); g = r.uniform(0, np.pi) if goc is None else goc; q = q @ np.array([[np.cos(g), np.sin(g)], [-np.sin(g), np.cos(g)]]); L = xe(q, r, .042, .006, .22, .016); e = A3(np.cos(tilt[0]), np.sin(tilt[0])); f = A3(-e[1], e[0]); uv = lambda u: p0 + u @ Ai; sd = int(r.integers(9999)); k2 = r.uniform(-1.6, .5)
    lf = lambda u, d: z0 + (u @ e + R * .55) * tilt[1] + cong_ * np.maximum(u @ e + R * .3, 0) ** 2 / R + cong_ * k2 * (u @ f) ** 2 / R + fbm(dia(uv(u)), 13, 2, seed=sd) * .012
    return tam(VOK, ten, [L], lambda u: (dia(uv(u)), phap(uv(u))), lf, SAT, T, .0040, ct_vo("rach", r, sd % 900, L, (), tong, .25, gi, toi=toi, dk=.6), h=.8, r=r, mon=1., duoi=.36, khe=nut_ngau([L], r, 1, (.03, .08), .0034) if r.random() < .5 else [], g=.075)


# goc nghieng theo ban do phang: +v = xuoi xuong vanh; -v (len dinh) = pi * 1.5
if LAM("manh"):
    r = RNG(57); DS = []
    while len(DS) < 54:
        h, t = np.radians(r.uniform(82, 276)), np.sqrt(r.uniform(.05, .80)); p = A3(t * np.sin(h), t * np.cos(h)); R = r.uniform(.045, .105) * (1.25 if t < .55 else 1)
        if (p[1] < .05 and abs(p[0] - XB(p[1])) < .075 + R * .45) or any(LEN(p - c) < .10 + R * .5 for c in CD.values()) or any(LEN(p - q) < (R + S) * .42 for q, S in DS): continue
        DS.append((p, R))
    for i, (p, R) in enumerate(DS): manh_cong("m%d" % i, p, R, r, r.uniform(-.022, .004), (np.pi * .5 + r.normal() * .9, r.uniform(.02, .38)), r.uniform(-.5, .7), r.uniform(.014, .024), r.choice([.40, .5, .65, .85, 1.2]), r.choice([0, .3, .8]), r.uniform(1, 1.6))
    # vay lon den, nhan, o hai ben dai kim loai gan dinh va mep tren ben trai
    for i, (p, R, z, a, k, c, d, g) in enumerate([((-.135, -.165), .22, .030, 1.8, .10, -.25, 1.5, .5), ((-.265, -.085), .20, .030, 2.2, .16, -.2, 1.5, .7), ((-.330, -.235), .15, .034, 1.9, .25, -.1, 1.3, .3), ((.185, -.115), .19, .030, 1.2, .16, -.2, 1.6, 2.5), ((.330, -.135), .17, .034, 1.1, .25, .1, 1.7, 2.6), ((.480, -.105), .16, .036, 1.2, .30, .2, 1.8, 2.7), ((.620, -.105), .14, .030, 1.3, .35, .3, 1.7, 2.8), ((.260, -.060), .20, .046, 1.3, .15, -.1, 1.8, 2.6), ((.420, -.030), .19, .044, 1.3, .22, 0, 1.8, 2.7), ((.700, -.02), .16, .040, 1.4, .3, .2, 1.6, 2.9), ((-.45, -.10), .16, .036, 1.9, .3, .1, 1.5, .5), ((-.60, -.08), .15, .034, 1.8, .3, .2, 1.4, .5)]): manh_cong("t%d" % i, p, R, RNG(600 + i), z, (a, k * .55), c * .5 - .06, .020, [.62, .85, .72][i % 3], .1, d, g, .20)


def vay_oval(ten, p, rong, dai, xoay=0., z=.03, ngua=.25, nghieng=0., seed=0):
    r = RNG(seed); z += .010; X0, n = moc(p, z), phap(p); _, A, Ai = ban_do(p); e = .01; b = DV(dia(np.asarray(p) + A3(0, 1) @ Ai * e) - dia(np.asarray(p) - A3(0, 1) @ Ai * e)); R = Matrix.Rotation(xoay, 3, Vector(n)); b = np.array(R @ Vector(b)); a = np.cross(b, n); b2 = DV(b * np.cos(ngua) + n * np.sin(ngua)); a2 = DV(a * np.cos(nghieng) + n * np.sin(nghieng)); n2 = DV(np.cross(a2, b2)); w, l = rong / 2, dai / 2
    g = np.linspace(0, 2 * np.pi, 15)[:-1]; L = np.stack([np.cos(g) * w * (1 - .22 * np.sin(g)) * (1 - .45 * np.abs(np.sin(g)) ** 3), np.sin(g) * l], 1) * (1 + r.normal(size=(14, 1)) * .035); L[r.integers(14)] *= .86; surf = lambda u: (X0 + u[:, :1] * a2 + u[:, 1:] * b2 - n2 * ((u[:, :1] / w) ** 2 * w * .10 + (u[:, 1:] / l) ** 2 * l * .10 - np.abs(u[:, :1] / w) * w * .16), DV(n2 + a2 * (u[:, :1] / w) * .2 + b2 * (u[:, 1:] / l) * .2))

    def ct(c):
        d, u, X = c["d"], c["uv"], c["X"]; c["gi"] += .6 * ss(.1, .5, fbm(X, 9, 3, seed=seed)); c["ban"] += .5 * ss(.2, .5, -fbm(X, 14, 3, seed=seed + 2)) + .6 * np.exp(-(LEN(u - (0, -l * .72)) / .011) ** 2); c["ban"] += .55 * ss(.6, 1.0, LEN(u / (w, l))) * ss(-.4, .3, fbm(X, 13, 3, seed=seed + 5)); c["mon"] += .35 * ss(.55, 1, 1 - LEN(u / (w, l))); return .0014 * np.sin(d * 2 * np.pi / .016 + fbm(X, 11) * 2.5) * .05 + fbm(X, 16, 3) * .0016 + .0015 * np.exp(-(u[:, 0] / .009) ** 2) - .006 * np.exp(-(LEN(u - (0, -l * .72)) / .008) ** 2)
    tam(VOK, ten, [L], surf, lambda u, d: np.zeros(len(u)), VAY, .012, .005, ct, g=.09, h=.62, r=r, kUV=1.2, duoi=.6, mon=.5)
# vay nhat mau hinh la gan dai kim loai (theo ref: hai cai lon ben trai boss, vai cai nho)
if LAM("la"):
    for i, (p, w, l, x, z, ng, ngh) in enumerate([((.205, -.330), .165, .240, .15, .055, .10, .05), ((.205, -.560), .115, .230, -.30, .050, .18, .2), ((.330, -.690), .125, .270, -.05, .055, .10, .12), ((.120, -.450), .065, .110, .9, .040, .3, .3), ((.330, -.455), .075, .140, .6, .045, .3, -.3), ((.450, -.40), .080, .13, 1.2, .045, .35, .3), ((-.215, -.52), .075, .155, .2, .045, .25, -.2), ((-.42, -.545), .080, .165, -.4, .050, .3, .3), ((-.55, -.33), .080, .13, .8, .045, .3, -.3), ((.60, -.33), .070, .12, -.6, .045, .3, .2)]): vay_oval("vay%d" % i, p, w, l, x, z, ng, ngh, 500 + i)


# ================================================================== dai kim loai cham hoa van
def dai():
    P = np.array(BAND, float); C = spline(P, 200); p = np.array([len_dia(c) for c in C]); k = np.ones(9) / 9; p = np.stack([np.convolve(np.pad(p[:, j], 4, "edge"), k, "valid") for j in (0, 1)], 1); N = phap(p); lv = LEN(C - dia(p)); s = np.r_[0, np.cumsum(LEN(np.diff(C, axis=0)))]; dai_ = s[-1]
    u = ss(dai_ - .42, dai_ - .16, s); C = dia(p) + N * lerp(.022, .015, u)[:, None]; T, _, _ = frames(C); N = DV(N - T * (N * T).sum(1, keepdims=True)); W = np.cross(T, N); at = lambda v, Y: np.stack([np.interp(v, s, Y[:, j]) for j in range(3)], 1)

    def surf(q): u, v = q[:, :1], q[:, 1]; n = DV(at(v, N) + at(v, W) * u * 1.6); return at(v, C) + at(v, W) * u - at(v, N) * (u ** 2 * .9), n
    r = RNG(9); rg = lambda v: np.interp(v, [0, dai_ * .5, dai_], [.124, .112, .098]); v = np.linspace(.01, dai_ - .05, 13); ph = [(rg(x) + r.normal() * .0025, x + r.normal() * .01) for x in v]; tr = [(-rg(x) + r.normal() * .0025, x + r.normal() * .01) for x in v[::-1]]; toe = [(.085, dai_), (.066, dai_ - .045), (.045, dai_ + .012), (.022, dai_ - .075), (.0, dai_ - .01), (-.024, dai_ - .055), (-.05, dai_ + .015), (-.07, dai_ - .04), (-.09, dai_ - .005)]; L = np.array(ph + toe + tr)
    # hoa van: than day leo uon song, moi nhip mot cuon xoan, la nho
    lam = .235; nv = []
    q = np.linspace(-.05, dai_ + .05, 260); nv.append((np.stack([.040 * np.sin(2 * np.pi * q / lam), q], 1), .0052, .0040))
    for i in range(int(dai_ / lam * 2) + 1):
        dau = 1 if i % 2 == 0 else -1; y = (i + .5) * lam / 2; a = np.linspace(0, 1, 46); R = .046 * (1 - a) ** .85 + .006; f = -np.pi / 2 + a * 2.05 * 2 * np.pi; c = A3(-dau * .034, y); nv.append((np.stack([c[0] + dau * R * np.cos(f) * -1, c[1] + R * np.sin(f)], 1), .0046, .0022)); nv.append((np.stack([c[0] + np.cos(np.linspace(0, 6.3, 9)) * .0045, c[1] + np.sin(np.linspace(0, 6.3, 9)) * .0045], 1), .005, .005))
        for g, l in ((.5, .034), (1.25, .030), (-.4, .028)): b = np.linspace(0, 1, 8); e = A3(-dau * np.cos(g), np.sin(g)); m_ = A3(dau * .052, y + .012 * g); nv.append((m_ + np.outer(b * l, e) + np.outer(np.sin(b * np.pi) * .007, (-e[1], e[0])), .0060, .0016))

    def ct(c):
        q, X, d = c["uv"], c["X"], c["d"]; w = rg(q[:, 1]) - np.abs(q[:, 0]); h = np.zeros(len(q)); trong = ss(.024, .030, w)
        for P_, a, b in nv:
            lo, hi = P_.min(0) - .02, P_.max(0) + .02; m = ((q > lo) & (q < hi)).all(1); h[m] = np.maximum(h[m], duong(q[m], P_, a, b)) if m.any() else 0
        h = np.sqrt(np.clip(h, 0, 1)) * trong; f1, _, _ = cells(X, 210, 4); bien = np.exp(-((w - .010) / .0052) ** 2) + .8 * np.exp(-((w - .0235) / .0028) ** 2); z = .0042 * h + .0040 * bien - .0010 * (1 - ss(.1, .5, f1)) * trong * (1 - h) + fbm(X, 7, 3) * .003 + fbm(X, 40, 3) * .0009; mon = ss(.35, .9, np.maximum(h, bien)); c["mon"] += mon * ss(-.6, .3, fbm(X, 11, 3)) * .9; c["ban"] += (1 - ss(.1, .5, np.maximum(h, bien))) * ss(.004, .012, w) * .8
        for v0 in np.arange(.06, dai_, .36): e = np.hypot(np.abs(q[:, 0]) - rg(q[:, 1]) + .0165, q[:, 1] - v0); z += .006 * np.sqrt(np.clip(1 - (e / .0085) ** 2, 0, 1)); c["mon"] += .8 * (e < .006); c["ban"] += np.exp(-((e - .010) / .002) ** 2)
        me = nutd(q); z -= .008 * me; c["ban"] += me; return z
    N_ = [k[0] for k in nut_ngau([L], r, 5, (.05, .13))]; nutd = lambda q: np.max([duong(q, n, .0045, .0012) for n in N_], 0); return tam(VOK, "dai", [L], surf, lambda q, d: fbm(surf(q)[0], 3, 2, seed=5) * .006, DAI, .020, .007, ct, g=.115, h=.42, r=r, kUV=1.75, duoi=.25, them=[(x, y) for y in np.arange(.08, dai_ - .1, .115) for x in (-.001,)])


if LAM("dai"): dai()


# ================================================================== VIEN THEP hinh chu W: mu trum (giua), hai canh ben, va vien hai hong
def vl_thep():
    """Thep xanh xam SAM, phang, chi mep ngoai 1 cm (B[0]) mon sang, ranh den, lam tam gi."""
    n = nut_moi("thep"); A, B = tach(n, "A"), tach(n, "B"); vua, to, min_ = n.noise(20, 7, .64), n.noise(4.5, 5, .6), n.noise(90, 5, .65); xuoc = n.math("MAXIMUM", n.noise(9, 3, .5, stretch=(30, .8, 12)), n.noise(9, 3, .5, stretch=(.9, 22, 34))); c = n.ramp(n.math("ADD", n.math("MULTIPLY", vua, .55), n.math("MULTIPLY", to, .45)), (.33, (.020, .024, .030)), (.49, (.042, .049, .059)), (.64, (.084, .095, .108)), (.78, (.140, .152, .165)))
    c = n.mix(c, (.105, .070, .046), n.math("MULTIPLY", B[1], n.ramp(n.noise(30, 7, .7), (.45, 0), (.6, .8)))); k = n.math("MULTIPLY", A[0], n.ramp(vua, (.28, .30), (.52, 1)), clamp=True); kx = n.ramp(xuoc, (.66, 0), (.74, .5)); km = n.math("MULTIPLY", k, B[0], clamp=True); c = n.mix(c, (.150, .162, .176), n.math("MAXIMUM", n.math("MULTIPLY", k, .7), kx)); c = n.mix(c, (.40, .42, .44), n.math("MULTIPLY", km, .95)); b = n.math("MULTIPLY", A[1], n.ramp(vua, (.2, .75), (.6, 1)), clamp=True); c = n.mix(c, (.014, .015, .018), n.math("MULTIPLY", b, .93))
    return n.xong(c, n.mix(n.mix(n.ramp(vua, (.35, .50), (.65, .65)), .36, km), .88, b), n.mix(.92, .15, b), n.math("ADD", n.math("MULTIPLY", min_, .6), n.math("ADD", n.math("MULTIPLY", vua, .7), n.math("MULTIPLY", kx, -.8))), .4, .0025)


THEP = vl_thep(); goc_rim = lambda i: 2 * np.pi * np.asarray(i, float) / len(RIM)


def vien(ten, i0, i1, W, mu=False, T=.044, dau=(0, 0), seed=0, tong=1., m_=0):
    """Thanh vien doc vanh mai tu moc RIM i0 den i1. u: 0 = mep duoi / mep truoc, W = mep tren. dau: (nhon dau, nhon cuoi) = do keo nhon mep duoi (m)."""
    k = np.linspace(i0, i1, 260); a = goc_rim(k); r = RNG(seed); d_ = np.stack([np.sin(a), np.cos(a)], 1); g = LEN(dia(d_ * .999) - dia(d_ * .95)) / .049; E = dia(d_ * .9999)
    if mu:
        lip = spline(np.array(HOOD[::-1]), 260) if i0 < i1 else spline(np.array(HOOD), 260); lip = lip + A3(0, -.030, .045) * np.exp(-(np.abs(lip[:, :1]) / .10) ** 1.3); s0 = np.r_[0, np.cumsum(LEN(np.diff(lip, axis=0)))]; s1 = np.r_[0, np.cumsum(LEN(np.diff(E, axis=0)))]; lip = np.stack([np.interp(s1 / s1[-1], s0 / s0[-1], lip[:, j]) for j in range(3)], 1); rd = lip - (0, 0, 1.72); rd[:, 1] = 0; rd = DV(DV(rd) * .86 + A3(0, .42, 0)); b0 = lip - rd * .012; Q = lip + rd * W; rong = LEN(Q - b0)      # khung mu dung nghieng, mat huong ve truoc
    else: b0 = E + phap(d_ * .985) * .062 - A3(0, 0, .012); t1 = 1 - W / g; Q = dia(d_ * t1[:, None]) + phap(d_ * t1[:, None]) * .048; rong = LEN(Q - b0)
    s = np.r_[0, np.cumsum(LEN(np.diff((b0 + Q) / 2, axis=0)))]; S = s[-1]; Gd = DV(np.gradient((b0 + Q) / 2, axis=0)); Bn = DV(Q - b0); Nn = DV(np.cross(Gd, Bn)); Nn *= np.sign((Nn * (A3(0, -1, .2) if mu else phap(d_ * .9))).sum(1).mean()); at = lambda v, Y: np.stack([np.interp(v, s, Y[:, j]) for j in range(3)], 1) + np.where(v < 0, v, np.where(v > S, v - S, 0))[:, None] * (Gd[0] * (v < 0)[:, None] + Gd[-1] * (v > S)[:, None]); rg = lambda v: np.interp(v, s, rong)
    W_ = lambda v: rg(v) if mu else np.full(len(np.atleast_1d(v)), W)

    def surf(q): u, v = q[:, 0], q[:, 1]; w = np.clip(u / W_(v), -.2, 1.2); n = DV(at(v, Nn) - np.where((v < 0) | (v > S), 0, 1)[:, None] * at(np.clip(v, 0, S), Bn) * (w - .5)[:, None] * .3); return at(v, b0) * (1 - w)[:, None] + at(v, Q) * w[:, None] + at(np.clip(v, 0, S), Nn) * ((1 - (2 * w - 1) ** 2) * .006)[:, None], n
    m = max(5, int(S / .085)); v = np.linspace(0, S, m); D0, D1 = [(-.004 + r.normal() * .003, x) for x in v[1:-1]], [(w * 1. + r.normal() * .004, x) for x, w in zip(v[1:-1], W_(v)[1:-1])]
    if m_: D1 = [(u + (.030 if j % 3 == m_ else 0), x) for j, (u, x) in enumerate(D1)]                       # mau nhon mep tren
    c0 = [(W_(v[:1])[0], 0.), (W_(v[:1])[0] * .72, -dau[0] * .42), (W_(v[:1])[0] * .42, -dau[0]), (W_(v[:1])[0] * .16, -dau[0] * .42), (-.004, 0.)] if dau[0] else [(W_(v[:1])[0] + .010, -.012), (-.008, -.004)]; c1 = [(-.004, S), (W_(v[-1:])[0] * .16, S + dau[1] * .42), (W_(v[-1:])[0] * .42, S + dau[1]), (W_(v[-1:])[0] * .72, S + dau[1] * .42), (W_(v[-1:])[0], S)] if dau[1] else [(-.008, S + .004), (W_(v[-1:])[0] + .010, S + .012)]; L = np.array(c0 + D0 + c1 + D1[::-1]); L = xe(L, r, .10, .0035, .30, .014)
    N_ = [k_[0] for k_ in nut_ngau([L if dt(L) > 0 else L[::-1]], r, max(2, int(S / .35)), (.03, .10))]

    def ct(c):
        q, X, d = c["uv"], c["X"], c["d"]; u, v = q[:, 0], q[:, 1]; w = W_(np.clip(v, 0, S)); x = u / w; z = np.zeros(len(q)); n1, n2 = fbm(X, 5, 3, seed=seed), fbm(X, 14, 4, seed=seed + 1); f1, _, j = cells(X, 15, seed + 2); z += .0060 * (ss(.05, .8, f1) - .5) + .006 * n1
        ra = np.exp(-((d - .0165) / .0030) ** 2); z -= .0045 * ra; c["ban"] += .85 * ra; c["reu"] = 1 - ss(.0065, .0105, d); c["mon"] = np.maximum(c["mon"], .75 * c["reu"] * ss(-.35, .20, n2 + .10))
        nh = .110; e = np.mod(v, nh) - nh / 2; o_ = np.floor(v / nh); f = np.where(o_ % 2 == 0, 1, -1); y = (x - .5) * w; h = np.zeros(len(q))      # hoa van khac: cung tron long nhau, tam giac, vach
        R1 = np.hypot(e, y - f * .021); h = np.maximum(h, np.exp(-((R1 - .029) / .0024) ** 2)); h = np.maximum(h, np.exp(-((R1 - .015) / .0022) ** 2)); h = np.maximum(h, np.exp(-((np.abs(e) * .9 + f * y - .014) / .0022) ** 2) * (np.abs(e) < .040)); h = np.maximum(h, np.exp(-((np.abs(e) - nh / 2 + .003) / .0022) ** 2)); con = ss(-.55, .05, n1 + .5 * n2) * ss(.021, .026, d); h *= con; z -= .0038 * h; c["ban"] += .9 * h
        for v0 in np.arange(.075, S, .30):
            for u0 in (.5,): e2 = np.hypot((x - u0) * w - .0, v - v0 - .075); z += .007 * np.sqrt(np.clip(1 - (e2 / .010) ** 2, 0, 1)); c["mon"] = np.maximum(c["mon"], .8 * (e2 < .008)); c["ban"] += .8 * np.exp(-((e2 - .0120) / .0025) ** 2)
        me = ss(.10, .16, fbm(X, 16, 3, seed=seed + 4) - d * 9); z -= .009 * me; c["mon"] = np.maximum(c["mon"], .55 * me * ss(-.3, .3, n2)); nu = np.max([duong(q, a_, .0042, .0010) for a_ in N_], 0) if N_ else 0; z -= .010 * nu; c["ban"] += nu + .45 * ss(.05, .5, -n1 + n2 * .3); c["gi"] += .7 * ss(.0, .5, n2 - n1); c["tong"] = c["tong"] * tong; return z
    return tam(VOK, ten, [L], surf, lambda q, d: fbm(surf(q)[0], 3.2, 2, seed=seed) * .008, THEP, T, .010, ct, g=.10, h=.75, r=r, kUV=1.5, duoi=.25, mon=1.)


if LAM("vien"):
    vien("mu", 8, 12, .100, True, .036, (.085, .085), 1); vien("tl", 4.95, 8, .095, False, .036, (0, .030), 2); vien("tr", 12, 15.45, .090, False, .036, (.030, 0), 3); vien("hl", 4.1, 5.12, .090, False, .030, (0, 0), 4, .8)


# ================================================================== tam giap duoi: 5 manh chu V chong nhau, cong quanh duoi
D0, D1 = A3(0, 1.27, 1.73), A3(.01, 1.60, 1.05); doc = DV(D1 - D0); ra_ = np.cross(A3(1, 0, 0), doc); ra_ = ra_ if ra_[1] > 0 else -ra_; EX = DV(np.cross(doc, ra_))
DUOI = [(-.06, .355, .275, "tail_01"), (.17, .305, .250, "tail_01"), (.39, .245, .225, "tail_02"), (.60, .185, .200, "tail_02"), (.80, .125, .185, "tail_03")]
for i, (k, w, l, bone) in enumerate(DUOI):
    r = RNG(700 + i); Rw = w * 1.05; O = lerp(D0, D1, k)
    def surf(q, O=O, Rw=Rw): a = q[:, 0] / Rw; n = np.sin(a)[:, None] * EX + np.cos(a)[:, None] * ra_; return O + n * Rw - ra_ * Rw * .92 + q[:, 1:] * doc, n
    L = [(-w * .55, -.02), (0, -.05), (w * .55, -.02), (w * .98, l * .08), (w * 1.12, l * .36), (w * 1.06, l * .60), (w * .84, l * .55), (w * .55, l * .74), (w * .24, l * .86), (0, l * 1.18)]; L += [(-x, y) for x, y in L[-2:2:-1]]; nh = lambda q: np.abs(q[:, 0]); xd = lambda q, l=l: np.clip((q[:, 1] + .03) / (l * 1.15), 0, 1); Lp = xe(L, r, .10, .002, .10, .012)
    lf = lambda q, d, xd=xd, w=w: lerp(.0, .058, xd(q) ** 1.2) + .034 * np.clip(1 - np.abs(q[:, 0]) / (w * .55), 0, 1) ** 1.1 * lerp(.5, 1, xd(q))
    tam(VOK, "duoi%d" % i, [Lp], surf, lf, SAT, .028, .011, ct_vo("vay", r, 800 + i, Lp, (), 1.0, .1, .15, nh, None, xd), bone, .11, .8, [(0, y) for y in np.arange(.0, l, .06)], r=r)
# ================================================================== UV, nuong, trong so, luu
print(VOK.ten, "tam giac", sum(VOK.dem.values()), VOK.dem)


def xep_uv(o, margin):
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=margin, rotate=True, margin_method="FRACTION"); bpy.ops.object.mode_set(mode="OBJECT")


def nuong(K, ten, size, ao2=1024, cage=.022):
    """Tach moi manh ra xa nhau roi nuong (khong dinh mau cua manh ben canh), rap lai, nuong them bong che khuat giua cac manh."""
    o = K.luoi(); xep_uv(o, .0022); V = verts(o); off = np.stack([K.vi % 9 * 5., K.vi // 9 * 5., K.vi * 0 + 20.], 1); o.data.vertices.foreach_set("co", (V + off).astype(np.float32).ravel()); o.data.update()
    for k, h in K.cao: h.data.transform(Matrix.Translation((k % 9 * 5., k // 9 * 5., 20.)))
    h = join([h for _, h in K.cao], "cao_" + ten); bpy.context.view_layer.update(); bake(o, [h], ten, size, cage, 16); o.data.vertices.foreach_set("co", V.astype(np.float32).ravel()); o.data.update(); bpy.data.objects.remove(h)
    K.size, K.ao2 = size, ao2; return o


def bong(K, ten, khac):
    """AO tai cho (cac tam chong nhau): nhan vao kenh R cua ORM va phu ban vao mau."""
    s = bpy.context.scene; o = K.o; m = o.data.materials[0].node_tree; t = m.nodes.new("ShaderNodeTexImage"); i = _img("ao", K.ao2, True); t.image = i; m.nodes.active = t; s.render.engine = "CYCLES"; s.cycles.samples = 48; s.render.bake.use_selected_to_active = False; s.render.bake.margin = 10
    for q in s.objects: q.select_set(q == o)
    if not s.world: s.world = bpy.data.worlds.new("w0")
    s.world.light_settings.distance = .5; bpy.context.view_layer.objects.active = o; bpy.ops.object.bake(type="AO", use_clear=True); a = pixels(i)[..., 0].copy(); m.nodes.remove(t); bpy.data.images.remove(i); a = (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5; k = K.size // K.ao2; a = np.repeat(np.repeat(a, k, 0), k, 1)
    for duoi in ("_ORM", "_BC"):
        p = os.path.join(TEX, ten + duoi + ".png"); g = next(q for q in bpy.data.images if os.path.normpath(bpy.path.abspath(q.filepath)) == os.path.normpath(p)); A = pixels(g).copy()
        if duoi == "_ORM": A[..., 0] *= ss(.0, .85, a); A[..., 1] = lerp(A[..., 1], .92, ss(.55, .1, a) * .8)
        else: A[..., :3] *= lerp(.45, 1, ss(.0, .7, a))[..., None]
        array_png(ten + duoi, A[..., :3], duoi == "_ORM"); g.reload()


if not NHANH:
    from types import SimpleNamespace
    nuong(VOK, "mai", 2048); d = Matrix.Translation((30, 0, 0)); LOT_L.data.transform(d); LOT_H.data.transform(d); low = join([NAT_L, LOT_L], "mai_trong"); nl = np.nonzero(verts(low)[:, 0] > 15)[0]; bake(low, [NAT_H, LOT_H], "mai_trong", 2048, .030, 24, sang=1.); V = verts(low); V[nl, 0] -= 30; low.data.vertices.foreach_set("co", V.astype(np.float32).ravel()); low.data.update()
    for q in (NAT_H, LOT_H): bpy.data.objects.remove(q)
    rigid(low, "shell"); TRK = SimpleNamespace(o=low, size=2048, ao2=1024); bong(VOK, "mai", TRK); bong(TRK, "mai_trong", VOK); finish("mai", [VOK.o, low], 38000)
else:
    print("DUNG CAO %.0fs" % (time.time() - T0))
    if LAM("nat"): NAT_L.hide_render = LOT_L.hide_render = True
gx = [o for k in ("dau", "than", "chan", "tay", "vu_khi") for o in load_part(k)] if "--that" in sys.argv else ghost(skip=("shell", "g_head")); goc = next((sys.argv[i + 1].split(",") for i, a in enumerate(sys.argv) if a == "--goc"), ["the", "sau", "tq2", "top", "g1", "g2"])
GAN = {"mt": dict(center=(.15, -.7, 2.05), width=3.4, dir=(.72, -.70, -.11)), "mp": dict(center=(-.15, -.7, 2.05), width=3.4, dir=(-.72, -.70, -.11)), "mtg": dict(center=(.1, -1.0, 2.35), width=1.7, dir=(.72, -.70, -.11)), "mpg": dict(center=(-.1, -1.0, 2.35), width=1.7, dir=(-.72, -.70, -.11)), "g1": dict(center=(0, -1.0, 2.15), width=2.3, dir=(.1, -1, .30)), "g2": dict(center=(.75, -.6, 2.1), width=1.6, dir=(.8, -1, .35)), "g3": dict(center=(-.75, -.6, 2.1), width=1.6, dir=(-.8, -1, .35)), "g4": dict(center=(0, .9, 2.2), width=2.4, dir=(-.35, 1, .4)), "g5": dict(center=(0, -1.0, 2.2), width=1.1, dir=(.2, -1, .3)), "duoi": dict(center=(0, .2, 1.6), width=3.2, dir=(.3, 1, -.6)), "duoi2": dict(center=(0, -.6, 1.6), width=3.0, dir=(-.2, -1, -.5)), "trai": dict(center=(1.0, .1, 2.0), width=2.4, dir=(1, .1, .25)), "phai": dict(center=(-1.0, .1, 2.0), width=2.4, dir=(-1, .1, .25))}
for v in goc: w = {"sau": "tqr"}.get(v, v); shoot("_mai_" + v, w if w in VIEW else "front", 1800 if v == "the" else 1000, **GAN.get(v, {}))
print("HET %.0fs" % (time.time() - T0))
