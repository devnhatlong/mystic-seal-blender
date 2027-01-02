"""Nan nguoi mac dinh tu hinh CC0 cua MakeHuman va ep khop vao dung khop xuong Manny (the chu A). Ghi mau_than.npz: luoi, UV, trong so, mat, long may, toc."""
import numpy as np, json, sys
from mau_mh import *
V3 = lambda *a: np.array(a, float); don = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12); ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
MN = {x["ten"]: np.array(x["goc"]) for x in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xuong_manny.json")))}
HAI = lambda t, w: {t % "l": w, t % "r": w}
DANG = {"stomach/stomach-tone-incr": .9, "torso/torso-muscle-pectoral-incr": .35, "torso/torso-vshape-incr": .25, **HAI("arms/%s-lowerarm-muscle-incr", .5), **HAI("arms/%s-upperarm-shoulder-muscle-incr", .35), **HAI("arms/%s-upperarm-muscle-incr", .2), **HAI("legs/%s-lowerleg-muscle-incr", .3),
        "buttocks/buttocks-volume-decr": .3, "head/head-age-incr": .22, "chin/chin-bones-incr": .35, "chin/chin-width-incr": .15, **HAI("cheek/%s-cheek-bones-incr", .5), **HAI("cheek/%s-cheek-volume-decr", .55), **HAI("eyes/%s-eye-height2-decr", .35), **HAI("eyes/%s-eye-bag-incr", .25),
        "nose/nose-hump-incr": .3, "nose/nose-width2-decr": .2, "mouth/mouth-lowerlip-volume-decr": .35, "mouth/mouth-upperlip-volume-decr": .3, "forehead/forehead-temple-decr": .2, "eyebrows/eyebrows-trans-down": .45, "eyebrows/eyebrows-trans-forward": .3, "neck/neck-scale-horiz-incr": .25}
# khuon mat (chi dau doi, than va khop giu nguyen nhu DANG): mat chu O dai, cam gon, mui thang, may ram nho ra, mi mat hoi sup cho ve met
DANG_MAT = {**DANG, "head/head-age-incr": .20, "nose/nose-scale-depth-decr": .48, "nose/nose-hump-incr": .28, "nose/nose-point-up": .08, "nose/nose-width1-decr": .2, "nose/nose-point-width-decr": .2, "eyebrows/eyebrows-trans-forward": .38, "eyebrows/eyebrows-trans-down": .42,
            **HAI("eyes/%s-eye-scale-incr", .18), **HAI("eyes/%s-eye-height2-decr", .28), **HAI("eyes/%s-eye-eyefold-down", .35), **HAI("eyes/%s-eye-corner2-down", .15), **HAI("eyes/%s-eye-push2-in", .3), **HAI("eyes/%s-eye-push1-in", .3), **HAI("eyes/%s-eye-bag-incr", .35),
            "mouth/mouth-scale-horiz-incr": .25, "mouth/mouth-angles-up": .12, "mouth/mouth-lowerlip-volume-decr": .2, "mouth/mouth-upperlip-volume-decr": .15, "mouth/mouth-cupidsbow-incr": .3, "chin/chin-width-incr": 0., "chin/chin-width-decr": .28, "chin/chin-bones-incr": 0., "chin/chin-triangle": .32, "chin/chin-height-incr": .2, "chin/chin-prominent-incr": .25,
            **HAI("cheek/%s-cheek-bones-incr", .55), **HAI("cheek/%s-cheek-volume-decr", .7), **HAI("cheek/%s-cheek-inner-decr", .4), **HAI("ears/%s-ear-wing-decr", .25)}
NGON = ("index", "middle", "ring", "pinky"); CAO = 1.81


def nan(mo, them=None):
    M = Mau(); M.nan(**{**mo, **(them or {})}); return M


def khung(d, n): x = don(d); z = don(np.cross(x, n)); return np.stack([x, np.cross(z, x), z], 1)


def khop_manny(M):
    rig = json.load(open(D + "/rigs/standard/rig.game_engine.json")); W0 = json.load(open(D + "/rigs/standard/weights.game_engine.json"))["weights"]; V = doi(M.V); than = np.unique([v for f, g in zip(M.F, M.g) if g == "body" for v in f]); z0 = V[than][:, 2].min(); k = CAO / (V[than][:, 2].max() - z0)
    chuan = lambda P: (P - V3(0, 0, z0)) * k; J = {}
    for n, b in rig.items():
        if b["tail"]["strategy"] == "CUBE": J[n] = (chuan(doi(M.khop(b["head"]["cube_name"]))), chuan(doi(M.khop(b["tail"]["cube_name"]))))
    V = chuan(V); H = {n: a for n, (a, _) in J.items()}; T = {}
    # --- than, co: bien doi tron theo do cao
    zs = [0., H["thigh_l"][2], H["upperarm_l"][2], H["neck_01"][2], H["head"][2]]; zt = [0. - .04, MN["thigh_l"][2], MN["upperarm_l"][2], MN["neck_01"][2], MN["head"][2]]
    yd = [MN["thigh_l"][1] - H["thigh_l"][1], MN["thigh_l"][1] - H["thigh_l"][1], MN["upperarm_l"][1] - H["upperarm_l"][1], MN["neck_01"][1] - H["neck_01"][1], MN["head"][1] - H["head"][1]]; yd[0] = yd[1] = yd[1] + .012
    xs = [MN["thigh_l"][0] / H["thigh_l"][0]] * 2 + [MN["upperarm_l"][0] / H["upperarm_l"][0], .96, .97]
    def than_(P): z = P[:, 2]; kx = np.interp(z, zs, xs); return np.stack([P[:, 0] * kx, P[:, 1] * np.interp(z, zs, [.95, .95, .95, .96, .97]) + np.interp(z, zs, yd), np.interp(z, zs, zt) + np.maximum(z - zs[-1], 0) * .97], 1)
    for n in ("pelvis", "spine_01", "spine_02", "spine_03", "neck_01", "clavicle_l", "clavicle_r", "Root"): T[n] = than_
    T["head"] = lambda P: than_(H["head"][None])[0] + (P - H["head"]) * .97
    # --- tay, chan: moi doan quay, keo dai rieng
    def doan(n, a1, b1, n0, n1, ngang):
        a0, b0 = J[n][0], J[n][1]; R0, R1 = khung(b0 - a0, n0), khung(b1 - a1, n1); s = V3(np.linalg.norm(b1 - a1) / np.linalg.norm(b0 - a0), ngang, ngang); A = R1 @ np.diag(s) @ R0.T; return lambda P: a1 + (P - a0) @ A.T
    for s in "lr":
        f = 1 if s == "l" else -1; nh = lambda D_, a, b, c: np.cross(D_[b] - D_[a], D_[c] - D_[b])
        u = ["upperarm_" + s, "lowerarm_" + s, "hand_" + s]; n0, n1 = nh(H, *u), nh(MN, *u); T[u[0]] = doan(u[0], MN[u[0]], MN[u[1]], n0, n1, .95); T[u[1]] = doan(u[1], MN[u[1]], MN[u[2]], n0, n1, .95)
        l = ["thigh_" + s, "calf_" + s, "foot_" + s]; tr = V3(0, -1, 0); T[l[0]] = doan(l[0], MN[l[0]], MN[l[1]], tr, tr, .95); T[l[1]] = doan(l[1], MN[l[1]], MN[l[2]], tr, tr, .95)
        # ban chan: giu de bang mat dat
        h0, b0 = H["foot_" + s], H["ball_" + s]; h1, b1 = MN["foot_" + s], MN["ball_" + s]; g = lambda a, b: np.arctan2((b - a)[0], -(b - a)[1]); q = g(h1, b1) - g(h0, b0); c_, s_ = np.cos(q), np.sin(q); kd = np.linalg.norm((b1 - h1)[:2]) / np.linalg.norm((b0 - h0)[:2]); kz = h1[2] / h0[2]
        def chan(P, h0=h0, h1=h1, c_=c_, s_=s_, kd=kd, kz=kz): d = P - h0; x, y = d[:, 0] * .96, d[:, 1] * kd; return np.stack([h1[0] + c_ * x - s_ * y, h1[1] + s_ * x + c_ * y, P[:, 2] * kz], 1)
        T["foot_" + s] = T["ball_" + s] = chan
        # ban tay: dong dang tot nhat qua cac goc ngon
        q0 = np.array([H["hand_" + s]] + [H["%s_01_%s" % (x, s)] for x in NGON + ("thumb",)]); q1 = np.array([MN["hand_" + s]] + [MN["%s_01_%s" % (x, s)] for x in NGON + ("thumb",)]); w = V3(2, 1, 1, 1, 1, .6)[:, None]
        m0, m1 = (w * q0).sum(0) / w.sum(), (w * q1).sum(0) / w.sum(); U, S, Vt = np.linalg.svd((w * (q1 - m1)).T @ (q0 - m0)); E = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]); R = U @ E @ Vt; sc = (S * np.diag(E)).sum() / (w * (q0 - m0) ** 2).sum(); du = q1 - ((q0 - m0) @ R.T * sc + m1); print("ban tay", s, "ti le", round(sc, 3), "du (mm)", (np.linalg.norm(du, axis=1) * 1000).round(1))
        def ban(P, m0=m0, m1=m1, R=R, sc=sc, q0=q0, du=du): K = np.exp(-((P[:, None] - q0[None]) ** 2).sum(-1) / (2 * .022 ** 2)); return (P - m0) @ R.T * sc + m1 + (K @ du) / np.maximum(K.sum(1), 1.)[:, None]
        T["hand_" + s] = ban
        for x in NGON + ("thumb",):
            N_ = ["%s_%02d_%s" % (x, i, s) for i in (1, 2, 3)]; ngang0 = H["pinky_01_" + s] - H["index_01_" + s]; ngang1 = MN["pinky_01_" + s] - MN["index_01_" + s]
            if x == "thumb": ngang0, ngang1 = (nh(D_, "hand_" + s, "index_01_" + s, "pinky_01_" + s) for D_ in (H, MN))
            for i, n in enumerate(N_): a1 = MN[n]; b1 = MN[N_[i + 1]] if i < 2 else a1 + don(MN[N_[2]] - MN[N_[1]]) * np.linalg.norm(J[n][1] - J[n][0]) * sc * 1.0; T[n] = doan(n, a1, b1, ngang0, ngang1, sc)
    n_ = len(V); ten = [n for n in W0 if n in T]; W = np.zeros((n_, len(ten)))
    for j, n in enumerate(ten):
        for i, w in W0[n]:
            if i < n_: W[i, j] += w
    W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
    def ap(P, w): return sum(w[:, j:j + 1] * T[n](P) for j, n in enumerate(ten) if w[:, j].max() > 0)
    return dict(V=V, W=W, ten=ten, ap=ap, chuan=chuan, T=T, J=J, H=H)


def trong_so(P, W, ten):
    """trong so MakeHuman -> xuong Manny that (spine 1..5, neck 1..2)"""
    c = {n: W[:, j] for j, n in enumerate(ten)}; z = P[:, 2]; r = {}
    nut = [("pelvis", .955), ("spine_01", 1.025), ("spine_02", 1.095), ("spine_03", 1.175), ("spine_04", 1.30), ("spine_05", 1.43)]; S = sum(c[n] for n in ("pelvis", "spine_01", "spine_02", "spine_03", "Root") if n in c); zz = [v for _, v in nut]
    for i, (n, _) in enumerate(nut): r[n] = S * np.interp(z, zz, [float(i == j) for j in range(6)])
    a = ss(1.555, 1.61, z); r["neck_01"], r["neck_02"] = c["neck_01"] * (1 - a), c["neck_01"] * a
    for n in ten:
        if n not in r and n not in ("Root",) and not n.startswith("spine"): r[n] = c[n]
    k = list(r); A = np.stack([r[n] for n in k], 1); np.put_along_axis(A, np.argsort(-A, 1)[:, 4:], 0, 1); A[A < .015] = 0; return k, A / np.maximum(A.sum(1, keepdims=True), 1e-9)


def gon(F, FT, T, V, W):
    """bo dinh khong dung, mat deu ve tu giac (tam giac lap dinh cuoi = -1)"""
    dung = np.unique([v for f in F for v in f]); m = -np.ones(len(V), int); m[dung] = np.arange(len(dung)); return V[dung], W[dung], [[int(m[v]) for v in f] for f in F], [[T[t] for t in f] for f in FT]


if __name__ == "__main__":
    mo = vi_mo(dict(caucasian=.75, asian=.25), co=.95, nang=.38, cao=.5, dep=.9); M = nan(mo, DANG); K = khop_manny(M); P0 = K["ap"](K["V"], K["W"]); k, W = trong_so(P0, K["W"], K["ten"]); b = [i for i, g in enumerate(M.g) if g == "body"]
    M = nan(mo, DANG_MAT); K = khop_manny(M); P = K["ap"](K["V"], K["W"]); m = np.maximum(ss(1.525, 1.56, P0[:, 2]), ss(-.052, -.068, P0[:, 1]) * ss(1.49, 1.52, P0[:, 2])) * (np.abs(P0[:, 0]) < .12); P = P0 + (P - P0) * m[:, None]          # duoi cam giu nguyen than cu
    Vb, Wb, Fb, Ub = gon([M.F[i] for i in b], [M.FT[i] for i in b], M.T, P, W); print("than", Vb.min(0).round(3), Vb.max(0).round(3), len(Fb), {len(f) for f in Fb})
    ra = dict(V=Vb, W=Wb, ten=np.array(k), F=np.array(Fb), UV=np.array(Ub).reshape(-1, 2))
    for t, (d, n) in dict(mat=("eyes", "high-poly"), may=("eyebrows", sys.argv[1] if len(sys.argv) > 1 else "eyebrow009"), mi=("eyelashes", "eyelashes01"), toc=("hair", "ponytail01")).items():
        v, T, F, FT = phu(d, n, M); v = K["chuan"](doi(v)); w = np.zeros((len(v), len(K["ten"]))); w[:, K["ten"].index("head")] = 1; v = K["ap"](v, w); F4_ = [f + [f[-1]] if len(f) == 3 else f for f in F]; U = [t_ + [t_[-1]] if len(t_) == 3 else t_ for t_ in FT]; ra[t + "_V"], ra[t + "_F"], ra[t + "_UV"] = v, np.array(F4_), T[np.array(U)].reshape(-1, 2); print(t, len(v), len(F), v.min(0).round(3), v.max(0).round(3))
    np.savez_compressed("mau_than.npz", **ra)
