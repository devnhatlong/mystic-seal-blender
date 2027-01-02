"""Doc du lieu hinh nguoi MakeHuman (CC0) bang numpy: khong chay add-on. Toa do tra ve: met, mat nhin -Y, tay trai +X, Z len (nhu khung.py)."""
import numpy as np, gzip, json, os, re
D = os.environ.get("MH_DULIEU", ""); G = os.environ.get("MH_GOI_DA", "")          # du lieu MakeHuman da tai ve, xem nguon/GIAY_PHEP.md
doi = lambda v: np.stack([v[..., 0], -v[..., 2], v[..., 1]], -1) * .1


def obj(p):
    V, T, F, FT, g, n = [], [], [], [], [], "?"
    for l in open(p, encoding="utf8", errors="ignore"):
        a = l.split()
        if not a: continue
        if a[0] == "v": V.append([float(x) for x in a[1:4]])
        elif a[0] == "vt": T.append([float(x) for x in a[1:3]])
        elif a[0] in "go" and len(a) > 1: n = a[1]
        elif a[0] == "f": q = [x.split("/") for x in a[1:]]; F.append([int(x[0]) - 1 for x in q]); FT.append([int(x[1]) - 1 if len(x) > 1 and x[1] else 0 for x in q]); g.append(n)
    return np.array(V), np.array(T), F, FT, np.array(g)


def dich(ten, n):
    """doc mot .target -> mang (n, 3)"""
    d = np.zeros((n, 3)); p = os.path.join(D, "targets", ten + ".target.gz")
    for l in gzip.open(p, "rt", encoding="utf8"):
        a = l.split()
        if len(a) == 4 and a[0].isdigit(): d[int(a[0])] = [float(x) for x in a[1:]]
    return d


class Mau:
    def __init__(s): s.V, s.T, s.F, s.FT, s.g = obj(os.path.join(D, "3dobjs", "base.obj")); s.goc = s.V.copy()

    def nan(s, **k):
        """k: ten duong dan dich -> he so; da gom macro qua vi_mo()"""
        s.V = s.goc + sum(w * dich(t, len(s.goc)) for t, w in k.items() if abs(w) > 1e-6); return s

    def khop(s, ten): i = np.unique([v for f, g in zip(s.F, s.g) if g == ten for v in f]); return s.V[i].mean(0)


def vi_mo(toc=dict(caucasian=1.), co=.75, nang=.5, cao=.5, dep=.5, tuoi="young"):
    """macro -> {dich: he so}. co / nang / cao / dep 0..1 nhu thanh truot MakeHuman"""
    def hai(x, a, b, c): return {a: 1 - 2 * x, b: 2 * x} if x < .5 else {b: 2 - 2 * x, c: 2 * x - 1}
    r = {"macrodetails/%s-male-%s" % (t, tuoi): w for t, w in toc.items()}
    for m, a in hai(co, "minmuscle", "averagemuscle", "maxmuscle").items():
        for w, b in hai(nang, "minweight", "averageweight", "maxweight").items():
            k = a * b
            if k <= 0: continue
            r["macrodetails/universal-male-%s-%s-%s" % (tuoi, m, w)] = k
            if cao != .5: r["macrodetails/height/male-%s-%s-%s-%s" % (tuoi, m, w, "maxheight" if cao > .5 else "minheight")] = k * abs(cao - .5) * 2
            if dep != .5: r["macrodetails/proportions/male-%s-%s-%s-%s" % (tuoi, m, w, "idealproportions" if dep > .5 else "uncommonproportions")] = k * abs(dep - .5) * 2
    return r


def phu(thu_muc, ten, M):
    """do / toc / mat (.mhclo) om theo nguoi da nan -> (V, T, F, FT) trong toa do goc cua MakeHuman"""
    d = os.path.join(G, thu_muc, ten); p = os.path.join(d, ten + ".mhclo"); R, sc, of, ob = [], {}, False, ten + ".obj"
    for l in open(p, encoding="utf8", errors="ignore"):
        a = l.split()
        if not a or a[0].startswith("#"): continue
        if a[0] == "verts": of = True; continue
        if a[0].endswith("_scale") and not of: sc[a[0][0]] = (int(a[1]), int(a[2]), float(a[3]))
        elif a[0] == "obj_file": ob = a[1]
        elif of:
            if re.match(r"^-?\d", a[0]): R.append([float(x) for x in a])
            elif R: of = False
    k = np.ones(3)
    for c, i in (("x", 0), ("y", 1), ("z", 2)):
        if c in sc: k[i] = abs(M.V[sc[c][0]][i] - M.V[sc[c][1]][i]) / sc[c][2]
    _, T, F, FT, _ = obj(os.path.join(d, ob)); V = []
    for r in R: V.append(M.V[int(r[0])] if len(r) == 1 else sum(M.V[int(r[j])] * r[3 + j] for j in range(3)) + np.array(r[6:9]) * k)
    return np.array(V), T, F, FT
