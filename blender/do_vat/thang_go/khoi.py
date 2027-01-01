"""Bo dung hinh: luoi ong kin (loft) cho go hep, khuc go tron, van, day thung ben va vong buoc. Don vi met, z len. UV: V chay doc theo thanh, met / 1.6."""
import bpy, bmesh, math, os
import numpy as np
from mathutils import Vector, noise
HERE = os.path.dirname(os.path.abspath(__file__)); GO, TOI, DAY, SAT = 0, 1, 2, 3; TEN = ["Go", "GoToi", "Day", "Sat"]; MET = {GO: 1.6, TOI: 1.6, SAT: .5}
V = lambda *a: np.array(a, float); don = lambda a: np.asarray(a, float) / np.linalg.norm(a)
def nz(p, f, s=0.): return noise.noise(Vector((p[0] * f + s * 7.13, p[1] * f + s * 3.77, p[2] * f - s * 5.31)))
def em(a, b, x): t = min(1, max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t)


class Khoi:
    def __init__(k, hat=1): k.v, k.f, k.uv, k.m, k.sac, k.rng, k.moc = [], [], [], [], [], np.random.default_rng(hat), []
    def R(k, a, b): return float(k.rng.uniform(a, b))

    def dem(k, ten): k.moc.append((ten, sum(len(f) - 2 for f in k.f))); print('   %-16s %6d' % (ten, k.moc[-1][1] - (k.moc[-2][1] if len(k.moc) > 1 else 0)))

    def luoi(k, X, S, mat, nap=(1, 1), uv=None, us=None, U=None, mun=None):
        """X: m x n x 3, vong CCW nhin tu dau ngon ve goc (phap tuyen ra ngoai); S: m x n do dai doc truc; nap: 0 ho, 1 nap canh sac, 2 nap muot; mun: huong tho tren mat cat (None: nut toa tam nhu dau khuc go tron)."""
        X, S = np.asarray(X, float), np.asarray(S, float); m, n = X.shape[:2]; us = us or 1 / MET[mat]; o = uv if uv is not None else (k.R(0, 1), k.R(0, 1)); b = len(k.v)
        if U is None: U = np.r_[0, np.cumsum(np.linalg.norm(np.roll(X, -1, 1) - X, axis=2).mean(0))] * us
        U, W = U + o[0], S * us + o[1]; k.v += [tuple(p) for p in X.reshape(-1, 3)]; I = lambda i, j: b + i * n + j % n
        for i in range(m - 1):
            for j in range(n):
                q = (j + 1) % n; k.f.append((I(i, j), I(i, q), I(i + 1, q), I(i + 1, j))); k.m.append(mat); k.uv += [(U[j], W[i, j]), (U[j + 1], W[i, q]), (U[j + 1], W[i + 1, q]), (U[j], W[i + 1, j])]
        for d, i in ((0, 0), (1, m - 1)):
            if not nap[d]: continue
            if nap[d] == 'dai':
                for q in ((2, 3, 4, 5), (1, 2, 5, 6), (0, 1, 6, 7), (11, 0, 7, 8), (10, 11, 8, 9)): q = q if d else q[::-1]; k.f.append(tuple(I(i, j) for j in q)); k.m.append(mat); mv = don(mun); mu = don(np.cross(mv, X[-1].mean(0) - X[0].mean(0))); k.uv += [(X[i, j] @ mu * us + o[0], X[i, j] @ mv * us + o[1] + .3) for j in q]
                k.sac += [(I(i, j), I(i, (j + 1) % n)) for j in range(n)]; continue
            if nap[d] == 2:
                mu, mv = don(X[i, 0] - X[i].mean(0)), None; mv = np.cross(mu, don(X[-1].mean(0) - X[0].mean(0))); q = list(range(n)) if d else list(range(n))[::-1]; k.f.append(tuple(I(i, j) for j in q)); k.m.append(mat); k.uv += [(float(X[i, j] @ mu) * us + o[0], float(X[i, j] @ mv) * us + o[1]) for j in q]; continue          # dau khuat: mot mat phang
            tam = nap[d][1] if isinstance(nap[d], tuple) else X[i].mean(0); kieu = nap[d][0] if isinstance(nap[d], tuple) else nap[d]; c = len(k.v); k.v.append(tuple(tam)); r = np.linalg.norm(X[i] - tam, axis=1).mean() * us * (1 if d else -1); oc = (k.R(0, 1), k.R(0, 1))
            if mun is not None: mv = don(mun); mu = don(np.cross(mv, X[-1].mean(0) - X[0].mean(0))); phang = lambda p: ((np.asarray(p) @ mu) * us + oc[0], (np.asarray(p) @ mv) * us + oc[1])
            for j in range(n):
                q = (j + 1) % n; a, e = (j, q) if d else (q, j); ua, ue = (U[j], U[j + 1]) if d else (U[j + 1], U[j]); k.f.append((I(i, a), I(i, e), c)); k.m.append(mat); k.uv += [(ua, W[i, a]), (ue, W[i, e]), ((ua + ue) / 2, W[i].mean() + r)] if mun is None else [phang(X[i, a]), phang(X[i, e]), phang(tam)]
                if kieu == 1: k.sac.append((I(i, j), I(i, q)))
                if kieu == 3: k.sac += [(I(i, j), I(i, q)), (I(i, j), c)]

    def vat(k, ten, col=None):
        me = bpy.data.meshes.new(ten); me.from_pydata(k.v, [], k.f); dung = sorted(set(k.m)); lut = {a: i for i, a in enumerate(dung)}
        for a in dung: me.materials.append(vat_lieu(TEN[a]))
        me.polygons.foreach_set("material_index", [lut[a] for a in k.m]); me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(k.uv, np.float32).ravel()); me.polygons.foreach_set("use_smooth", [True] * len(k.f)); me.update()
        E = {tuple(sorted(e.vertices)): e for e in me.edges}
        for a, b in k.sac: E[tuple(sorted((a, b)))].use_edge_sharp = True
        o = bpy.data.objects.new(ten, me); (col or bpy.context.scene.collection).objects.link(o); w = o.modifiers.new("n", "WEIGHTED_NORMAL"); w.keep_sharp, w.mode, w.weight = True, "FACE_AREA", 50
        bpy.context.view_layer.update(); g = bpy.context.evaluated_depsgraph_get(); me2 = bpy.data.meshes.new_from_object(o.evaluated_get(g), preserve_all_data_layers=True, depsgraph=g); o.modifiers.clear(); o.data = me2; bpy.data.meshes.remove(me); me2.name = ten; return o


def vat_lieu(ten):
    if ten in bpy.data.materials: return bpy.data.materials[ten]
    m = bpy.data.materials.new(ten); m.use_nodes = True; nt = m.node_tree; p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); L = nt.links.new; goc = "Go" if ten == "GoToi" else ten

    def anh(d, data):
        t = nt.nodes.new("ShaderNodeTexImage"); f = os.path.join(HERE, "tex", goc + d + ".png"); t.image = bpy.data.images.load(f, check_existing=True)
        if data: t.image.colorspace_settings.name = "Non-Color"
        return t.outputs[0]
    c = anh("_BC", False)
    if ten == "GoToi": x = nt.nodes.new("ShaderNodeMix"); x.data_type, x.blend_type = "RGBA", "MULTIPLY"; x.inputs[0].default_value = 1; x.inputs[7].default_value = (*TOI_NHAN, 1); L(c, x.inputs[6]); c = x.outputs[2]
    L(c, p.inputs["Base Color"]); n = nt.nodes.new("ShaderNodeNormalMap"); L(anh("_N", True), n.inputs["Color"]); L(n.outputs[0], p.inputs["Normal"]); s = nt.nodes.new("ShaderNodeSeparateColor"); L(anh("_ORM", True), s.inputs[0]); L(s.outputs[1], p.inputs["Roughness"]); L(s.outputs[2], p.inputs["Metallic"]); p.inputs["Specular IOR Level"].default_value = .3; return m


TOI_NHAN = (.60, .62, .66)          # GoToi = Go x he so nay (tuyen tinh)


# ------------------------------------------------------------------ tiet dien
def chu_nhat(w, h, c):
    """12 diem CCW tren (ngang, dung), duong noi UV o giua canh duoi."""
    a, b = w / 2, h / 2; return np.array([(0, -b), (a - c, -b), (a, -b + c), (a, 0), (a, b - c), (a - c, b), (0, b), (-a + c, b), (-a, b - c), (-a, 0), (-a, -b + c), (-a + c, -b)])
def tam_van(w, h, c):
    a, b, e = w / 2, h / 2, w * .17; return np.array([(-e, -b), (e, -b), (a - c, -b), (a, -b + c), (a, b - c), (a - c, b), (e, b), (-e, b), (-a + c, b), (-a, b - c), (-a, -b + c), (-a + c, -b)])
def tron(n, r=1., pha=0.): t = np.arange(n) * 2 * np.pi / n + pha; return np.stack([np.cos(t), np.sin(t)], 1) * r


def khung(P, len_):
    """Khung doc theo duong: T, ngang = len x T, dung."""
    P = np.asarray(P, float); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; A = np.cross(len_, T); A /= np.linalg.norm(A, axis=1)[:, None]; return T, A, np.cross(T, A)


def khuc(K, p0, p1, r0, r1, n=10, m=8, mat=GO, cong=(0, 0, 0), dau=("cat", "cat"), gho=.05, mat_go=0, hat=0., lech=.010, vat_=.25):
    """Khuc go tron hoi cong queo. dau: cat (cat phang vat mep) | nhon (deo nhon) | gay (toe dam); gho: do go ghe theo ban kinh; mat_go: so mau mat."""
    p0, p1 = V(*p0), V(*p1); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; c = .010; t = [0.]; cu = {"cat": c / L, "nhon": .16 / L, "gay": .05 / L}
    t = np.r_[0, np.linspace(cu[dau[0]], 1 - cu[dau[1]], m), 1]; len_ = V(0, 0, 1) if abs(d[2]) < .8 else V(0, 1, 0); q = np.linspace(0, 1, 2); cong = V(*cong)
    P = p0 + d * (t * L)[:, None] + cong * np.sin(np.pi * t)[:, None]; a_ = np.cross(len_, d); a_ /= np.linalg.norm(a_); b_ = np.cross(d, a_)
    for i, x in enumerate(t): P[i] += (a_ * nz(d * x * L, 1.1, hat + 3) + b_ * nz(d * x * L, 1.1, hat + 9)) * lech * min(1, 8 * x * (1 - x))
    T, A, B = khung(P, len_); C = tron(n, 1, .3 + hat); M = [(K.R(.12, .88), K.R(0, 2 * math.pi), K.R(.10, .22), K.R(.04, .07)) for _ in range(mat_go)]; X, S = np.zeros((len(t), n, 3)), np.zeros((len(t), n))
    for i, x in enumerate(t):
        R_ = r0 + (r1 - r0) * x
        for j in range(n):
            e = 1 + gho * nz(d * x * L * .9 + V(C[j, 0], C[j, 1], 0) * .35, 2.6, hat) * 1.8 + gho * .5 * nz(d * x * L + V(C[j, 0], C[j, 1], 0) * .2, 8, hat)
            for zt, g, cao, rong in M: w = (g - math.atan2(C[j, 1], C[j, 0]) + math.pi) % (2 * math.pi) - math.pi; e += cao * math.exp(-((x - zt) * L / rong) ** 2 - (w * R_ / rong) ** 2)
            X[i, j] = P[i] + (A[i] * C[j, 0] + B[i] * C[j, 1]) * R_ * e; S[i, j] = x * L
    nap = []
    for o, i, w in ((0, 0, -1), (1, len(t) - 1, 1)):
        g = X[i].mean(0); R_ = r1 if o else r0
        if dau[o] == "cat": X[i] = g + (X[i] - g) * (1 - .8 * c / R_); k = np.array([C[j] @ (math.cos(hat * 5 + o), math.sin(hat * 5 + o)) * R_ * vat_ for j in range(n)]); k -= abs(k).max(); X[i] += T[i] * (k * w)[:, None]; S[i] += k * w; nap.append((1, X[i].mean(0) - T[i] * w * .003)); ke = i - w; X[ke] += T[ke] * (k * w)[:, None]; S[ke] += k * w
        elif dau[o] == "nhon": X[i] = g + (X[i] - g) * .42 + (A[i] * K.R(-.2, .2) + B[i] * K.R(-.2, .2)) * R_; nap.append((1, X[i].mean(0) + T[i] * w * .012))
        else:
            k = np.array([(.1, 1.)[j % 2] * K.R(.25, 1.35) for j in range(n)]) * R_ * 3.3; X[i] = g + (X[i] - g) * np.where(np.arange(n) % 2, .62, .98)[:, None] + T[i] * (k * w)[:, None]; S[i] += k * w; nap.append((3, g + T[i] * w * R_ * .25))
    K.luoi(X, S, mat, nap); return P


def dam(K, p0, p1, w, h, mat=TOI, len_=(0, 0, 1), m=8, c=.018, hat=0., nham=.004, mon=.006, vat_dau=(0, 0), ham=None, nap_c=.008, t=None, cong=(0, 0, 0)):
    """Go hop deo bang riu: canh vat khong deu, mat loi lom. ham(t_met, X, tiet dien) chinh vong neu can."""
    p0, p1 = V(*p0), V(*p1); L = np.linalg.norm(p1 - p0); d = (p1 - p0) / L; t = np.r_[0, nap_c / L, np.linspace(0, 1, m)[1:-1], 1 - nap_c / L, 1] if t is None else np.r_[0, nap_c / L, np.array(t) / L, 1 - nap_c / L, 1]
    P = p0 + d * (t * L)[:, None] + V(*cong) * np.sin(np.pi * t)[:, None]; T, A, B = khung(P, V(*len_)); C0 = chu_nhat(w, h, c); G = [1, 2, 4, 5, 7, 8, 10, 11]; X, S = np.zeros((len(t), 12, 3)), np.zeros((len(t), 12))
    for i, x in enumerate(t):
        C = C0.copy(); q = d * x * L
        for j in range(12):
            e = nz(q + V(*C0[j], 0) * 1.0 + V(*C0[j][::-1], 1), 5.5, hat + 1) * nham * 1.7 + nz(q + V(0, *C0[j]), 15, hat) * nham * .6
            if j in G: e -= max(0, nz(q + V(j // 3, 0, 0), 7, hat + 20)) * mon * 2.2
            C[j] += C0[j] / np.linalg.norm(C0[j]) * e
        if i in (0, len(t) - 1): C *= np.maximum(0, 1 - np.array([nap_c * 1.6 / w, nap_c * 1.6 / h]))
        X[i] = P[i] + A[i] * C[:, :1] + B[i] * C[:, 1:]; S[i] = x * L
        if ham: ham(x * L, X[i], C0)
    for i, w_, o in ((0, -1, 0), (1, -1, 0), (len(t) - 2, 1, 1), (len(t) - 1, 1, 1)):
        k = (C0[:, 0] / w * vat_dau[o] + C0[:, 1] / h * vat_dau[o] * .5); k -= abs(k).max(); X[i] += T[i] * (k * w_)[:, None]; S[i] += k * w_
    K.luoi(X, S, mat, (1, 1), mun=A[0])


# ------------------------------------------------------------------ day thung
def nan(P, n=6, kin=None):
    """Duong cong muot qua cac diem (Catmull-Rom)."""
    P = np.asarray(P, float); Q = np.r_[[2 * P[0] - P[1]], P, [2 * P[-1] - P[-2]]]; t = np.linspace(0, 1, n, endpoint=False)[:, None]; r = []
    for i in range(1, len(Q) - 2): a, b, c, d = Q[i - 1:i + 3]; r.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3))
    return np.r_[np.concatenate(r), P[-1:]]


def gon(P, s):
    """Bo bot diem (Douglas-Peucker), sai so s."""
    P = np.asarray(P); giu = {0, len(P) - 1}; X = [(0, len(P) - 1)]
    while X:
        a, b = X.pop()
        if b - a < 2: continue
        d = P[b] - P[a]; q = P[a + 1:b] - P[a]; l = d @ d; u = np.clip(q @ d / l, 0, 1) if l > 1e-12 else np.zeros(len(q)); e = np.linalg.norm(q - u[:, None] * d, axis=1); i = int(e.argmax())
        if e[i] > s: i += a + 1; giu.add(i); X += [(a, i), (i, b)]
    return P[sorted(giu)]


def day(K, P, r, n=5, sai=.0016, thon=None):
    """Ong day theo duong P, khung truyen song song; UV khop anh Day (1/4 anh = 1 vong)."""
    P = gon(P, sai) if sai else np.asarray(P); m = len(P); D = np.diff(P, axis=0); l = np.linalg.norm(D, axis=1); D /= l[:, None]; T = np.r_[D[:1], [don(a + b) for a, b in zip(D, D[1:])], D[-1:]]
    u = np.cross(T[0], V(.3, .5, .81)); u /= np.linalg.norm(u); C = tron(n); X = []
    for i in range(m):
        u = u - T[i] * (u @ T[i]); u /= np.linalg.norm(u); v = np.cross(T[i], u); g = 1 / max(.72, D[min(i, m - 2)] @ T[i]) if 0 < i < m - 1 else 1; e = r * (thon(i / (m - 1)) if thon else 1) * (1 + (g - 1) * .6); X.append(P[i] + (u * C[:, :1] + v * C[:, 1:]) * e)
    K.luoi(X, np.repeat(np.r_[0, np.cumsum(l)][:, None], n, 1), DAY, (2, 2), (K.R(0, 1), K.R(0, 1)), 1 / (8 * np.pi * r), np.linspace(0, .25, n + 1)); return P


def xo(K, p, d, L, r, n=6):
    """Dau day tua: vai soi nhon, cong."""
    d = don(d); a = don(np.cross(d, V(.4, .31, .86))); b = np.cross(d, a)
    for i in range(n):
        g = i * 2 * np.pi / n + K.R(-.3, .3); o = (a * math.cos(g) + b * math.sin(g)); l = L * K.R(.55, 1.15); q0 = p + o * r * .45 - d * r * .8; q1 = p + o * r * K.R(.8, 1.5) + d * l * .5; q2 = q1 + o * r * K.R(-.6, 1.2) + d * l * .5 + V(0, 0, -l * .08); c = tron(3); X = []
        for q, e in ((q0, .52), (q1, .40)): X.append(q + (a * c[:, :1] + b * c[:, 1:]) * r * e)
        K.luoi(X, [[0] * 3, [l / 2] * 3], DAY, (2, (2, q2)), None, 1 / (8 * np.pi * r), np.linspace(0, .08, 4))


def bao(Q):
    """Bao loi 2D, CCW."""
    Q = sorted(set(map(tuple, np.round(Q, 6).tolist()))); cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); H = []
    for L in (Q, Q[::-1]):
        h = []
        for p in L:
            while len(h) > 1 and cr(h[-2], h[-1], p) <= 1e-12: h.pop()
            h.append(p)
        H += h[:-1]
    return np.array(H)


def tia(H, g):
    """Khoang cach tu goc toi vien da giac loi H theo huong g."""
    d = V(math.cos(g), math.sin(g)); a, b = H, np.roll(H, -1, 0); e = b - a; den = d[0] * e[:, 1] - d[1] * e[:, 0]; den = np.where(abs(den) < 1e-10, np.inf, den); t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den; s = (a[:, 0] * d[1] - a[:, 1] * d[0]) / den; return t[(s > -1e-6) & (s < 1 + 1e-6) & (t > 0)].max()


class Than:
    """Mot thanh (truc c + t d, tiet dien loi) de vong day om quanh."""
    def __init__(s, c, d, sec=None, r=None, len_=(0, 0, 1)):
        s.c, s.d = V(*c), don(d); u = V(*len_) if abs(s.d @ V(*len_)) < .9 else V(0, 1, 0); A = don(np.cross(u, s.d)); B = np.cross(s.d, A); sec = tron(12, r / math.cos(math.pi / 12)) if sec is None else np.asarray(sec); s.q = s.c + A * sec[:, :1] + B * sec[:, 1:]
    def cat(s, o, f, e, n, k): t = (k - (s.q - o) @ f) / (s.d @ f); p = s.q + s.d * t[:, None] - o; return np.stack([p @ e, p @ n], 1)


def vong(than, o, f, e, n, so, r, dau=0., chong=0., buoc=2.06, goc=38, mau=44, tam=0.):
    """Duong day quan `so` vong quanh bao loi cua cac thanh, trong mat phang (e, n), tien dan theo f. chong: phan goi len lop day duoi."""
    o, f, e, n = V(*o), don(f), don(e), don(n); N = int(mau * so); R = []; v8 = tron(8, r * 1.06)
    for i in range(N + 1):
        x = i / mau; g = dau + x * 2 * np.pi; k = tam + (x - so / 2) * buoc * r; H = bao(np.concatenate([(t.cat(o, f, e, n, k)[:, None] + v8[None]).reshape(-1, 2) for t in than])); l = tia(H, g); a, b = l * math.cos(g), l * math.sin(g)
        R.append(o + f * k + e * a + n * (b + (math.copysign(chong * math.exp(-(a / (2.6 * r + chong * .8)) ** 2), b) if chong else 0)))
    R = np.array(R); D = np.diff(R, axis=0); D /= np.linalg.norm(D, axis=1)[:, None]; N_ = np.cross(f, D); t = np.r_[0, np.degrees(np.arccos(np.clip((D[1:] * D[:-1]).sum(1), -1, 1))), 0]; t = np.cumsum(t) + np.linspace(0, .5, len(R)); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(R, axis=0), axis=1))]
    m = max(3, round(t[-1] / goc)); q = np.interp(np.linspace(0, t[-1], m + 1), t, l); Q = np.stack([np.interp(q, l, R[:, i]) for i in range(3)], 1)          # moi khuc ngoat `goc` do mot diem, doan thang khong ton diem
    for i in range(1, m): d = Q[i + 1] - Q[i - 1]; d = d / np.linalg.norm(d); h = Q[i] - (Q[i - 1] + Q[i + 1]) / 2; h = h - d * (h @ d); k = np.linalg.norm(h); Q[i] = Q[i] + h / max(k, 1e-9) * min(k * .06, r * .12)          # day ra nua do vong cung
    for i in (0, -1): Q[i] = Q[i] + don(o - Q[i]) * r * 2.0          # dau day luon vao trong
    return Q


def buoc_x(K, A, B, n, r, so=(2, 2), nsd=5, goc=38, duoi=None, tam=None, dau=None):
    """Buoc cheo chu X hai thanh A, B cham nhau; n: huong tu A sang B. duoi: (dai, huong) dau day thua tua ra."""
    n = don(n); o = (A.c + B.c) / 2 if tam is None else V(*tam); n_ = lambda a: don(a - n * (a @ n)); ban = lambda t: abs((t.q - t.c) @ np.cross(n, n_(t.d))).max(); g = dau if dau is not None else -2.2
    a, b, ra, rb = (n_(A.d), n_(B.d), ban(A), ban(B)) if ban(A) >= ban(B) else (n_(B.d), n_(A.d), ban(B), ban(A)); b = -b if a @ b < 0 else b; th = math.degrees(math.acos(min(1, a @ b))); w = don(b - a * (a @ b)) if th > 2 else np.cross(n, a)
    if th > 68: ph = min(45, max(24, math.degrees(math.atan((rb + r) / ra)))); G = (ph, -max(ph, 114 - th))       # om sat thanh to, vat cheo qua thanh nho
    else: G = (th * .25, min(th * .9, 45))
    F = [a * math.cos(math.radians(x)) + w * math.sin(math.radians(x)) for x in G]
    for i, (f, so_) in enumerate(zip(F, so)):
        if not so_: continue
        f = don(f); e = np.cross(n, f); P = vong((A, B), o, f, e, n, so_, r, g + i * .5, (1.75 * r if i and so[0] else 0), goc=goc); day(K, P, r, nsd, 0)
    if duoi: day_thua(K, P[len(P) // 2 + 4], *duoi, r, nsd)


def day_thua(K, p, L, h, r, nsd=5, ngoai=None):
    """Dau day thua: tho ra khoi nut, ru xuong, tua dau."""
    p, h = V(*p), don(h); Q = nan([p - h * r * 1.2, p + h * r * 1.6 + V(0, 0, r * .6), p + h * r * 2.6 + V(0, 0, -L * .30), p + h * r * K.R(1.6, 2.6) + V(K.R(-.1, .1) * L, K.R(-.06, .06) * L, -L * .68), p + h * r * 2.0 + V(K.R(-.14, .14) * L, K.R(-.06, .06) * L, -L)], 4); Q = day(K, Q, r, nsd, r * .45); xo(K, Q[-1], Q[-1] - Q[-2], r * 7, r, 5)


def quan(K, A, z, so, r, nsd=5, goc=36, pha=0.):
    """Quan vong tron quanh mot thanh tai vi tri cach tam z doc truc."""
    o = A.c + A.d * z; e = don(np.cross(A.d, V(.3, .9, .2) if abs(A.d[1]) < .8 else V(1, 0, 0))); n = np.cross(A.d, e); return day(K, vong((A,), o, A.d, e, n, so, r, pha, goc=goc), r, nsd, 0)


def hop(ten, a, b, col):
    """Hop va cham UBX."""
    (x0, y0, z0), (x1, y1, z1) = np.minimum(a, b), np.maximum(a, b); v = [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]; me = bpy.data.meshes.new(ten); me.from_pydata(v, [], [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]); o = bpy.data.objects.new(ten, me); col.objects.link(o); o.display_type = "WIRE"; o.hide_render = True; return o


# ------------------------------------------------------------------ kiem
def soat(o):
    bm = bmesh.new(); bm.from_mesh(o.data); ho = sum(not e.is_manifold for e in bm.edges); tam = sum(len(f.verts) - 2 for f in bm.faces); be = sum(f.calc_area() < 1e-9 for f in bm.faces); xau, dao, con = 0, 0, set(bm.verts)
    while con:
        q = [con.pop()]; F = set()
        while q:
            v = q.pop()
            for e in v.link_edges:
                w = e.other_vert(v)
                if w in con: con.remove(w); q.append(w)
            F.update(v.link_faces)
        dao += 1; vol = 0
        for f in F: c = [v.co for v in f.verts]; vol += sum(c[0].dot(c[i].cross(c[i + 1])) for i in range(1, len(c) - 1)) / 6
        xau += vol <= 0
    bm.free(); X = np.array([v.co for v in o.data.vertices]); return dict(tam_giac=tam, canh_ho=ho, mat_suy_bien=be, manh=dao, manh_lat_nguoc=xau, nho=X.min(0).round(4).tolist(), lon=X.max(0).round(4).tolist())


def diem_canh(o, b=.015):
    """Diem rai day tren moi canh va tam mat (toa do vat)."""
    X = np.array([v.co for v in o.data.vertices]); E = np.array([e.vertices for e in o.data.edges]); a, c = X[E[:, 0]], X[E[:, 1]]; n = np.ceil(np.linalg.norm(c - a, axis=1) / b).astype(int).clip(1); R = [X] + [a[n >= k] + (c - a)[n >= k] * (k / n[n >= k])[:, None] for k in range(1, n.max())]; return np.concatenate(R + [np.array([f.center for f in o.data.polygons])])
