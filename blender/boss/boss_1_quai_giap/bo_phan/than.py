from bo_dung import *
"""Than thit duoi mai, duoi re cay, gie rach quanh vanh mai, dai vai do, vai xanh vay vang."""
reset()
# Moi so do trong file nay theo dang CU (mai cao, hep). Khop chung doc tu khung.py duoc doi nguoc ve dang cu, dung va nuong xong moi keo ca khoi sang dang MOI (bet, rong) bang moi().
_K, _D = A3(1.25, 1.04, .86), A3(0, 0, -.07)
cu, moi = lambda P: (np.asarray(P, float) - _D) / _K, lambda P: np.asarray(P, float) * _K + _D
_mai_moi = mai
def mai(s, t): return cu(_mai_moi(s, t))
def mai_bvh(ns=160, nt=40):
    X = mai(np.arange(ns)[None] / ns, np.linspace(.02, 1, nt)[:, None]); return BVHTree.FromPolygons([Vector(p) for p in X.reshape(-1, 3)], [(i * ns + j, i * ns + (j + 1) % ns, (i + 1) * ns + (j + 1) % ns, (i + 1) * ns + j) for i in range(nt - 1) for j in range(ns)])
LEG, ARM = ({k: tuple(tuple(cu(p)) for p in q) for k, q in D.items()} for D in (LEG, ARM)); TAIL, RED, TEAL = (tuple(tuple(cu(p)) for p in q) for q in (TAIL, RED, TEAL)); RAG = [(x / 1.25, y / 1.04) for x, y in RAG]
BONE_MOI, BONE = BONE, {k: (cu(a), cu(b)) for k, (a, b) in BONE.items()}
NH = "--nhanh" in sys.argv; CHI = next((a[6:] for a in sys.argv if a.startswith("--chi=")), "")      # --nhanh: khong nuong; --chi=thit | vai
rg = np.random.default_rng(11); BM = mai_bvh()
unit = lambda v: np.asarray(v, float) / np.linalg.norm(v)
G = A3(.72, -.50, 2.03)                       # tam khoi thit ghep nhot nhat ben trai


VANH = mai(np.linspace(0, 1, 400, False), 1.)


def cao_vanh(P):
    """Do cao cua P so voi vanh mai cung huong."""
    q = np.arctan2(P[:, 0], P[:, 1] + .1); a = np.arctan2(VANH[:, 0], VANH[:, 1] + .1); o = np.argsort(a); z = np.interp(q, a[o], VANH[o, 2], period=2 * np.pi)
    return P[:, 2] - z


khuat = lambda P: ss(.05, .20, cao_vanh(P))           # 1 = nam khuat trong mai


def trong(P, m=.075):
    """Ep diem nam trong mat mai it nhat m; cang xuong duoi vanh cang tha."""
    P = np.array(P, float); m = m + .050 * ss(.42, .16, cao_vanh(P))
    for i in np.nonzero(P[:, 2] > 1.62)[0]:
        q, n, _, _ = BM.find_nearest(Vector(P[i])); d = (Vector(P[i]) - q).dot(n) + m[i]
        if d > 0: P[i] -= np.array(n) * d * (1 - ss(.03, .22, q[2] - P[i, 2]))
    return P


def vo_ngoai(o):
    """Chi giu manh lien lon nhat (bo cac tui rong ben trong)."""
    bm = bmesh.new(); bm.from_mesh(o.data); seen = set(); best = []
    for v in bm.verts:
        if v.index in seen: continue
        L, q = [v], [v]; seen.add(v.index)
        while q:
            for e in q.pop().link_edges:
                for w in e.verts:
                    if w.index not in seen: seen.add(w.index); L.append(w); q.append(w)
        if len(L) > len(best): best = L
    best = set(best); bmesh.ops.delete(bm, geom=[v for v in bm.verts if v not in best], context="VERTS"); bm.to_mesh(o.data); bm.free(); o.data.update(); return o


def chup(name, views, px=640, cot=2):
    """Ghep nhieu goc vao mot anh. views: [(view, center, width, dir)] hoac ten view."""
    A = []
    for i, w in enumerate(views):
        w = (w,) if isinstance(w, str) else w; p = shoot("than__%d" % i, w[0], px, *w[1:]) if len(w) > 1 else shoot("than__%d" % i, w[0], px, compare=False); im = bpy.data.images.load(p, check_existing=False); A.append(pixels(im).copy()); bpy.data.images.remove(im); os.remove(p)
    while len(A) % cot: A.append(np.ones_like(A[0]))
    q = np.concatenate([np.concatenate(A[i:i + cot], 1) for i in range(0, len(A), cot)][::-1], 0); i = bpy.data.images.new("_g", q.shape[1], q.shape[0]); i.pixels.foreach_set(q.ravel()); save_png(i, os.path.join(ANH, name + ".png")); bpy.data.images.remove(i)


def bvh(o): return BVHTree.FromPolygons([v.co.copy() for v in o.data.vertices], [tuple(p.vertices) for p in o.data.polygons])


# ================================================================== THIT: ban chi tiet cao
def khoi_thit():
    F = []
    E = lambda c, r, rot=None: F.append(ellipsoid("e", c, r, rot=rot, seg=28))
    def O(P, r, n=14, k=14): F.append(tube("o", spline(P, k), np.interp(np.linspace(0, 1, k), np.linspace(0, 1, len(r)), r), n))
    # vom thit lot trong mai
    ns = 84; t = np.r_[.03, np.linspace(.1, 1, 16)]; X = mai(np.arange(ns)[None] / ns, t[:, None]); c = A3(0, .05, 2.15); k = np.interp(t, [0, .65, 1], [.905, .895, .83])[:, None, None]
    X = c + (X - c) * k; X[..., 1] = np.where(X[..., 1] < -.86, -.86 + (X[..., 1] + .86) * .22, X[..., 1])
    X = np.concatenate([X, (X[-1] - c)[None] * (.8, .8, .5) + c - (0, 0, .12), (X[-1] - c)[None] * (.3, .3, .2) + c - (0, 0, .2)]); m = len(X); v = np.vstack([X.reshape(-1, 3), X[0].mean(0), X[-1].mean(0)])
    f = [(i * ns + j, i * ns + (j + 1) % ns, (i + 1) * ns + (j + 1) % ns, (i + 1) * ns + j) for i in range(m - 1) for j in range(ns)] + [(m * ns, (j + 1) % ns, j) for j in range(ns)] + [(m * ns + 1, (m - 1) * ns + j, (m - 1) * ns + (j + 1) % ns) for j in range(ns)]
    F.append(mesh("vom", v, f))
    # loi than, nguc, goc co
    E((0, .05, 1.86), (.69, 1.0, .55)); E((0, -.68, 1.74), (.47, .38, .37)); E((0, -.70, 2.1), (.42, .32, .4)); O([(0, -.7, 1.98), (0, -.93, 2.03), (0, -1.10, 2.06)], [.24, .17, .07]); E((.68, -.02, 2.08), (.15, .16, .22))
    E((-.18, -.98, 1.86), (.13, .13, .15)); E((.20, -.93, 1.80), (.13, .13, .14))
    # bung dot ve phia duoi: cac dot chong len nhau nhu bung au trung
    C = spline([(0, .28, 1.68), (0, .62, 1.61), (0, .95, 1.51), (0, 1.20, 1.40), (0, 1.38, 1.27)], 9)
    for i, p in enumerate(C):
        u = i / 8; rx = np.interp(u, [0, .35, .7, 1], [.58, .50, .33, .13]); rz = np.interp(u, [0, .35, .7, 1], [.45, .39, .27, .12]); T = unit(C[min(i + 1, 8)] - C[max(i - 1, 0)]); x = A3(1, 0, 0); z = np.cross(x, T)
        E(p, (rx, .13 - .045 * u, rz), np.array([x, T, z]).T)
    # khoi thit ghep nhot nhat (trai boss) chay xuong goc chan fl
    E((.75, -.46, 2.07), (.27, .31, .27)); E((.78, -.24, 1.92), (.19, .20, .20)); E((.62, -.72, 1.92), (.20, .17, .22)); E((.83, -.60, 1.86), (.17, .19, .18)); E((.62, -.30, 1.74), (.18, .26, .2))
    O([(.45, -.50, 2.02), (.58, -.74, 1.88), (.70, -.85, 1.74), (.78, -.90, 1.65)], [.26, .235, .185, .13])
    E((.66, -.22, 2.37), (.21, .24, .2)); E((.70, .06, 2.25), (.16, .2, .2))
    # bap thit hai suon
    for c, r in (((.70, .33, 1.97), (.17, .18, .17)), ((.62, .10, 1.98), (.2, .17, .24)), ((.63, .62, 1.90), (.19, .19, .17)), ((.50, .92, 1.84), (.2, .17, .15)), ((.60, .42, 1.66), (.17, .24, .2)), ((.44, .85, 1.62), (.2, .2, .2)), ((.62, -.05, 1.66), (.17, .2, .2)),
                 ((-.68, -.28, 2.2), (.2, .28, .3)), ((-.70, .20, 2.02), (.18, .2, .22)), ((-.72, -.06, 1.92), (.15, .17, .19)), ((-.62, .58, 1.92), (.2, .2, .18)), ((-.50, .92, 1.84), (.2, .17, .15)), ((-.55, -.62, 1.86), (.2, .22, .26)), ((-.60, .42, 1.66), (.17, .24, .2)), ((-.44, .85, 1.62), (.2, .2, .2)), ((-.62, -.30, 1.68), (.18, .24, .2))): E(c, r)
    # o khop day bao goc chan va tay: ong thit thuon vao trong giap + cac nep gap tron
    for k, q in LEG.items():
        h = np.array(q[0]); d = unit(np.array(q[1]) - h); i = h * (.35, .8, 1) + (0, 0, .04)
        if k != "fl":
            O([i, h - d * .05, h + d * .08, h + d * .21], [.25, .205, .165, .115])
            a = unit(np.cross(d, (0, 0, 1))); b = np.cross(d, a); w = np.linspace(0, 2 * np.pi, 25)[:, None]
            for s, R, r in ((-.05, .205, .042), (.025, .185, .036), (.09, .16, .030)):
                s2 = s + .018 * np.sin(w * 2 + R * 90) + .01 * np.sin(w * 3 + s * 70); F.append(tube("n", h + d * s2 + (a * np.cos(w) + b * np.sin(w)) * (R + .012 * np.sin(w * 3 + s * 50)), r * (1 + .25 * np.sin(w[:, 0] * 2 + s * 40)), 10, up=d))
    for k, q in ARM.items():
        a = np.array(q[0]); d = unit(np.array(q[1]) - a)
        if k in ("r1", "r2", "l1", "l2"): O([a * (.5, .9, 1), a - d * .03, a + d * .10, a + d * .20], [.19, .135, .10, .07]); n = unit(np.cross(d, (0, 0, 1))); E(a + d * .02 + (0, 0, .05), (.12, .12, .10)); E(a + n * .07 - (0, 0, .04), (.09, .09, .1))
        elif k[0] == "c": O([a + (0, 0, .16), a, a + d * .08, a + d * .20], [.13, .085, .06, .036])
    o = vo_ngoai(fuse(F, .017, 8, "tho")); b = bvh(o)

    def cham(p, d):                             # ban tia tu ngoai vao: diem tren mat thit + phap tuyen
        h = b.ray_cast(Vector(p) + Vector(d) * 1.6, -Vector(d)); return (np.array(h[0]), np.array(h[1])) if h[0] else (None, None)
    F = [o]
    # xuong suon noi duoi da: vong quanh nguc truoc va hai suon
    for i, be in enumerate(np.linspace(8, 98, 9)):
        be = math.radians(be); L = []
        for ph in np.radians(np.linspace(-74, 74, 27)):
            p, n = cham((0, -.24, 1.90), unit((math.sin(ph), -math.cos(be) * math.cos(ph), -math.sin(be) * math.cos(ph) - .05)))
            if p is not None: L.append(p + n * .002)
        if len(L) > 8: L = np.array(L); L[1:-1] = (L[:-2] + L[1:-1] * 2 + L[2:]) / 4; t = np.linspace(0, 1, len(L)); F.append(tube("s", L, (.021 + .006 * np.sin(i * 2.1 + t * 9)) * np.sin(np.pi * np.clip(t, .04, .96)) ** .4, 10))
    for x in (-1, 1):
        for i, y in enumerate((-.34, -.18, -.02, .24, .40, .56, .70)):
            L = []
            for an in np.radians(np.linspace(14, -88, 18)):
                p, n = cham((0, y - .05 * math.sin(an), 1.92), unit((x * math.cos(an), .10 * math.sin(an), math.sin(an))))
                if p is not None and np.linalg.norm(p - G) > .34: L.append(p + n * .001)
            if len(L) > 7: L = np.array(L); L[1:-1] = (L[:-2] + L[1:-1] * 2 + L[2:]) / 4; t = np.linspace(0, 1, len(L)); F.append(tube("s", L, (.019 + .005 * np.sin(i * 1.7 + t * 11)) * np.sin(np.pi * np.clip(t, .05, .95)) ** .5, 10))
    # gan, soi thit cang ngang cac hoc toi
    for i in range(64):
        x = rg.choice((-1, 1)); y = rg.uniform(-.75, 1.0); a0 = math.radians(rg.uniform(5, 40)); a1 = a0 - math.radians(rg.uniform(35, 75)); y2 = y + rg.uniform(-.28, .28)
        p, n = cham((0, y, 1.95), unit((x * math.cos(a0), 0, math.sin(a0)))); q, n2 = cham((0, y2, 1.95), unit((x * math.cos(a1), 0, math.sin(a1))))
        if p is None or q is None or min(np.linalg.norm(p - G), np.linalg.norm(q - G)) < .28 or np.linalg.norm(p - q) > .6: continue
        t = np.linspace(0, 1, 14)[:, None]; L = p + (q - p) * t; S = []
        for z, u in zip(L, t[:, 0]):
            h = b.find_nearest(Vector(z)); s = np.array(h[0]) + np.array(h[1]) * .006; S.append(s * .62 + z * .38 if (z - s) @ np.array(h[1]) > 0 else s)
        S = np.array(S); S += np.sin(np.linspace(0, 9, 14) + i)[:, None] * .008 * np.array(n); r = rg.uniform(.010, .021); F.append(tube("g", S, r * (1 + .9 * (1 - np.sin(np.pi * t[:, 0])) ** 2), 8))
    # mun nuoc va buou nho quanh khoi thit ghep
    mun = []
    for so, tam_, xoe, r0, r1 in ((11, (.45, -.55, -.62), .34, .055, .095), (15, (.25, -.85, -.35), .32, .028, .046), (40, (-.05, -.98, .05), .30, .010, .020)):
        dem = 0
        for i in range(400):
            d = unit(A3(*tam_) + rg.normal(size=3) * xoe); p, n = cham(G + (-.04, 0, -.03), d)
            if p is None or p[2] < 1.70 or p[1] > -.40 or np.linalg.norm(p - G) > .42: continue
            r = rg.uniform(r0, r1)
            if any(np.linalg.norm(p - c) < (r + s) * .74 for c, s in mun): continue
            mun.append((p, r)); F.append(ellipsoid("m", p + n * r * .12, r * rg.uniform(.9, 1.2, 3), seg=16)); dem += 1
            if dem >= so: break
    for i in range(26):                         # vai buou le o phia sau khoi ghep va suon phai
        d = unit(rg.normal(size=3) * (1, .9, .5)); p, n = cham((0, rg.uniform(-.3, .7), 1.9), d)
        if p is not None and p[2] < 2.2 and p[1] > -.8: r = rg.uniform(.025, .055); F.append(ellipsoid("m", p + n * r * .1, r * rg.uniform(.8, 1.3, 3), seg=16)); mun.append((p, r * .5))
    o = vo_ngoai(fuse(F, .0138, 3, "than_cao")); deform(o, lambda P, N: trong(P, .085)); print("  thit tho %d dinh, %.0fs" % (len(o.data.vertices), time.time() - T0)); return subdiv(o), mun


BUNG = spline([(0, .28, 1.68), (0, .62, 1.61), (0, .95, 1.51), (0, 1.20, 1.40), (0, 1.38, 1.27)], 60)


def to_thit(o, mun, duoi=False):
    """Khac chi tiet + son mau, do nham cho ban chi tiet cao."""
    P, N = verts(o), normals(o); n1 = lambda f, s, k=4: fbm(P, f, k, seed=s); W = P + np.stack([n1(3, 5, 2), n1(3, 6, 2), n1(3, 7, 2)], -1) * .10
    nhat = 1 - ss(.72, 1.18, np.linalg.norm((P - G - (.02, -.02, -.05)) / (.36, .42, .40), axis=1) + n1(5, 1) * .22); mu = np.zeros(len(P)); mr = np.zeros(len(P))
    for c, r in mun:
        i = np.nonzero(np.abs(P - c).max(1) < r * 2.6)[0]; d = np.linalg.norm(P[i] - c, axis=1) / r; mu[i] = np.maximum(mu[i], 1 - ss(.8, 1.35, d)); mr[i] = np.maximum(mr[i], np.exp(-((d - 1.30) / .30) ** 2) * np.interp(r, (.012, .07), (1, .45)))
    k = np.argmin(((P[:, None, 1:] - BUNG[None, ::3, 1:]) ** 2).sum(-1), 1) if len(P) < 1 else np.clip((P[:, 1] + .30 * (P[:, 2] - 1.6) - .28) / 1.12, -.5, 1.4)      # vi tri doc bung
    bung = ss(-.02, .22, k) * ss(1.98, 1.78, P[:, 2]); f = np.mod(k * 8.5 + n1(2.2, 9, 2) * .35, 1); nep = np.minimum(f, 1 - f)        # 0 o ranh dot
    nguc = ss(-.42, -.62, P[:, 1]) * ss(1.95, 1.75, P[:, 2]) * (1 - nhat); f2 = np.mod((P[:, 2] - .45 * P[:, 0] ** 2 + .25 * P[:, 1]) * 13 + n1(3, 12, 2) * .5, 1); nep2 = np.minimum(f2, 1 - f2)
    c1, c2, _ = cells(W * (1, 1, .7), 4.4, 3); o_ = 1 - ss(0, .30, c2 - c1); bap = ss(0, .75, c2 - c1); c3, c4, _ = cells(W, 11, 8); o2 = 1 - ss(0, .35, c4 - c3)
    soi = ridged(np.c_[W[:, 0] * 11, W[:, 1] * 11, W[:, 2] * 2.4], 1, 2, seed=20); nhan = ridged(np.c_[P[:, 0] * 8, P[:, 1] * 10, P[:, 2] * 26] + n1(5, 30, 2)[:, None] * 1.2, 1, 2, seed=22)
    gm = np.abs(perlin(W * 5.5 + 3, 41)); gan = np.maximum(1 - ss(.015, .065, gm), .8 * (1 - ss(.012, .045, np.abs(perlin(W * 9.5 + 7, 43))))) * ss(-.1, .25, n1(2.4, 44, 2) + .1)
    ho = ss(.12, .55, n1(2.8, 60, 2) + .08 * o_) * (1 - nhat) * ss(2.35, 2.2, P[:, 2]) * (1 - bung * .6)                               # hoc lom uot
    h = nhat * (.016 * (bap - .7) - .004 * o2 + .0035 * gan - .0030 * ss(.6, .95, nhan) + n1(8, 70, 2) * .006)
    h += (1 - nhat) * (.026 * (bap - .7) + .012 * (soi - .4) + n1(6, 71, 2) * .010 + .0045 * gan - .0065 * o2 - .0045 * ss(.55, .95, nhan) * (1 - bung)) - ho * .030
    h += -bung * .026 * (1 - ss(0, .30, nep)) + bung * .010 * np.sin(np.pi * np.clip(f, 0, 1)) - bung * .003 * (nhan - .3) - nguc * .016 * (1 - ss(0, .26, nep2)); h *= 1 - .92 * mu
    P2 = P + N * h[:, None]; o.data.vertices.foreach_set("co", P2.astype(np.float32).ravel()); o.data.update()
    # mau (tuyen tinh)
    mix = lambda a, b, t: a + (np.asarray(b) - a) * np.asarray(t)[:, None]; v1, v2, v3 = (n1(4.5, 80) + 1) / 2, (n1(11, 81) + 1) / 2, (n1(2.2, 82, 3) + 1) / 2
    C = mix(np.tile(A3(.128, .106, .103), (len(P), 1)), (.225, .192, .192), ss(.42, .72, v1)); C = mix(C, (.115, .062, .052), ss(.45, .7, v3)); do = np.clip(np.maximum(bung * ss(.35, .55, v2 * .4 + v3 * .6 + .08), nguc * .85) + ss(1.62, 1.30, P[:, 2]) * .4, 0, 1)
    C = mix(C, (.088, .040, .034), do * .85); C = mix(C, (.165, .118, .114), bung * ss(.18, .5, nep) * ss(.5, .75, v2) * .55); C = mix(C, (.235, .185, .18), (1 - nhat) * ss(.55, .85, soi) * .30)
    C = mix(C, (.335, .295, .305), nhat); C = mix(C, (.215, .175, .205), nhat * ss(.46, .72, v1) * .85); C = mix(C, (.340, .300, .275), nhat * ss(.55, .75, v3) * .55); C = mix(C, (.165, .115, .138), nhat * o_ * .5)
    tim = np.clip(nhat * ss(-.50, -.80, P[:, 1] - .25 * (P[:, 2] - 1.95)) + mr * .55, 0, 1); C = mix(C, (.180, .112, .142), tim * ss(.35, .65, v2 + .15 * mr) * .75); C = mix(C, (.355, .305, .310), mu * .8 * (.35 + .65 * nhat)); C = mix(C, (.125, .055, .080), mr * (1 - mu) * .7)
    C = mix(C, (.12, .075, .135), gan * (.34 + .34 * nhat)); C = mix(C, (.045, .014, .013), np.clip(ho * .9 + bung * (1 - ss(0, .14, nep)) * .7 + nguc * (1 - ss(0, .14, nep2)) * .7, 0, 1)); C = mix(C, (.045, .026, .028), (1 - nhat) * np.clip(o_ * .6 + o2 * .22 + ss(.55, .95, nhan) * .3, 0, 1))
    C = mix(C, C * 1.45, (1 - nhat) * bap * .7); C = C * (1 - .30 * ss(1.0, 1.25, P[:, 1]))[:, None]; C = C * (1 - .55 * np.maximum(ss(2.25, 2.7, P[:, 2]), ss(-.80, -.95, P[:, 1]) * ss(1.80, 1.95, P[:, 2]) * ss(.50, .36, np.abs(P[:, 0]))))[:, None]
    paint(o, "mau", C); paint(o, "nham", np.clip(.62 - .02 * nhat - .08 * mu - .22 * ho - .10 * bung * (1 - ss(0, .2, nep)) + .10 * (v2 - .5), .2, 1)); return o


def vat_lieu_thit():
    n = Nut("ThitCao"); c = n.attr_color("mau"); s = n.noise(95, 5, .6); m = n.noise(38, 6, .62); cav = n.cavity()
    c = n.mix(c, n.ramp(m, (.3, (.55, .45, .47)), (.7, (1.35, 1.32, 1.28))), .55, "MULTIPLY"); c = n.mix(c, n.ramp(s, (.35, .6), (.65, 1.25)), .4, "MULTIPLY")
    c = n.mix(c, (.030, .012, .012), n.ramp(cav, (.36, .85), (.47, 0.))); c = n.mix(c, n.mix(c, (1.7, 1.6, 1.55), 1, "MULTIPLY"), n.ramp(cav, (.53, 0.), (.66, .7)))
    r = n.math("ADD", n.attr("nham"), n.math("MULTIPLY", n.math("SUBTRACT", s, .5), .45), clamp=True); r = n.math("ADD", r, n.ramp(cav, (.38, -.18), (.5, 0.)), clamp=True)
    v = n.voro(170); return n.xong(c, r, 0., n.math("ADD", n.math("MULTIPLY", m, 1.), n.math("MULTIPLY", v, .5)), .35, .0035)


# ================================================================== DUOI: re cay vat xoan, thuot thanh roi
_g = lambda i, x, y: tuple((np.array(TAIL[i]) + np.array(TAIL[i + 1])) / 2 + (x, y, 0))
DUOI = np.array([(0, .94, 1.58), TAIL[0], _g(0, 0, .01), TAIL[1], _g(1, .035, .012), TAIL[2], _g(2, -.038, -.022), TAIL[3], _g(3, .032, .03), TAIL[4], (.10, 1.95, .43), (.05, 2.00, .33)])
R_DUOI = lambda t: np.interp(t, [0, .09, .27, .45, .63, .81, .91, 1], [.150, .130, .084, .056, .035, .020, .010, .0025])


def khoi_duoi():
    F = []; m = 90; C = spline(DUOI, m); t = np.linspace(0, 1, m); r = R_DUOI(t); T, N, B = frames(C, (1, 0, 0)); F.append(tube("d", C, r * .80, 14))
    for i in range(7):
        ph = i * 2 * np.pi / 7 + t * (9 + 1.5 * np.sin(i * 2.4)) + .5 * np.sin(t * 13 + i * 1.9); of = r * (.70 + .22 * np.sin(t * 21 + i * 2.7)); L = C + (N * np.cos(ph)[:, None] + B * np.sin(ph)[:, None]) * of[:, None]
        F.append(tube("d", L[:int(m * (.97 - .02 * i))], (r * (.40 + .13 * np.sin(t * 17 + i * 1.3)) + .0008)[:int(m * (.97 - .02 * i))], 9))
    for i in range(34):                         # re con, gai toe ra
        u = rg.uniform(.16, .86); k = int(u * (m - 1)); a = rg.uniform(0, 2 * np.pi); q = N[k] * np.cos(a) + B[k] * np.sin(a); L = rg.uniform(.05, .15) * (1.15 - .6 * u); d = unit(T[k] * 1.25 + q * .75); p = C[k] + q * r[k] * .6; w = np.linspace(0, 1, 8)[:, None]
        F.append(tube("d", p + d * L * w + (T[k] * .5 - q * .4 + A3(0, 0, -.35)) * L * w ** 2 * rg.uniform(.3, 1.1), np.interp(w[:, 0], [0, .3, 1], [.013, .008, .0022]) * (1.2 - .5 * u), 7))
    o = fuse(F, .0058, 1, "duoi_cao"); subdiv(o); P, N_ = verts(o), normals(o); D = ((P[:, None] - C[None, ::2]) ** 2).sum(-1); k = np.argmin(D, 1) * 2; q = P - C[k]; u = np.clip(t[k] + (q * T[k]).sum(1) / np.linalg.norm(np.diff(C, axis=0), axis=1).sum(), 0, 1); a = np.arctan2((q * B[k]).sum(1), (q * N[k]).sum(1)) - u * 9
    so = ridged(np.c_[np.cos(a) * 2.6, np.sin(a) * 2.6, u * 7], 1, 3, seed=90); no = fbm(P, 26, 3, seed=91); h = (so - .45) * r[k] * .20 + no * r[k] * .10; deform(o, lambda P, N: P + N * h[:, None]); v = (fbm(P, 9, 3, seed=92) + 1) / 2
    C_ = A3(.040, .029, .026) + (A3(.092, .069, .061) - A3(.040, .029, .026)) * (ss(.45, .85, so) * .65)[:, None]; C_ = C_ + (A3(.12, .04, .035) - C_) * (ss(.5, .75, v) * (1 - ss(.2, .6, u)) * .7)[:, None]; C_ = C_ * (1 - .55 * ss(.35, .05, so))[:, None] * (1 - .35 * ss(.6, 1, u))[:, None]
    paint(o, "mau", C_); paint(o, "nham", .62 - .10 * so); return o


# ================================================================== THIT: ban it tam giac, UV, trong so
def mo_uv(o, an, so=64):
    """Chia mat thanh cac manh lon lien nhau (theo phap tuyen da lam muot + vi tri), trai phang tung manh; manh chong len chinh no thi cat doi. an: 0..1 khuat -> thu nho UV."""
    me = o.data; X2 = lambda a, b: a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]; bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces[:]); bm.to_mesh(me); bm.faces.index_update(); bm.faces.ensure_lookup_table(); nf = len(bm.faces); E = np.array([(e.link_faces[0].index, e.link_faces[1].index) for e in bm.edges if len(e.link_faces) == 2]); bm.free()
    ke = [[] for _ in range(nf)]
    for x, y in E: ke[x].append(y); ke[y].append(x)
    N = np.array([p.normal[:] for p in me.polygons]); C = np.array([p.center[:] for p in me.polygons]); A = np.array([p.area for p in me.polygons]); K = np.array([an[list(p.vertices)].mean() for p in me.polygons]); S = N * A[:, None]
    for _ in range(14): q = S.copy(); np.add.at(q, E[:, 0], S[E[:, 1]]); np.add.at(q, E[:, 1], S[E[:, 0]]); S = q / 3.
    S /= np.linalg.norm(S, axis=1)[:, None] + 1e-12; Ft = np.c_[C * 1.5, S * 1.0]; Ft[:, :3] *= (1 - .45 * K)[:, None]

    def chia(ids, k, w=None):                   # chia tap mat ids thanh k manh lien nhau
        import heapq
        g = Ft[ids] if w is None else w[ids]; g = g / 1.; s = [int(np.argmax(np.linalg.norm(g - g.mean(0), axis=1)))]; d = np.linalg.norm(g - g[s[0]], axis=1)
        while len(s) < k: s.append(int(np.argmax(d))); d = np.minimum(d, np.linalg.norm(g - g[s[-1]], axis=1))
        trong_ = np.zeros(nf, bool); trong_[ids] = True; nhan = {}; H = [(0., j, int(ids[i])) for j, i in enumerate(s)]; ct = [Ft[ids[i]] if w is None else w[ids[i]] for i in s]; heapq.heapify(H); X = Ft if w is None else w
        while H:
            c, j, i = heapq.heappop(H)
            if i in nhan: continue
            nhan[i] = j
            for m in ke[i]:
                if trong_[m] and m not in nhan: heapq.heappush(H, (max(c, float(np.linalg.norm(X[m] - ct[j]))) + .002, j, m))
        return nhan

    L = np.full(nf, -1); moi = 0; con = np.arange(nf); thanh = []                 # tung manh luoi roi (than, duoi)
    sot = set(range(nf))
    while sot:
        q = [sot.pop()]; T = [q[0]]
        while q:
            for m in ke[q.pop()]:
                if m in sot: sot.discard(m); q.append(m); T.append(m)
        thanh.append(np.array(T))
    for T in thanh:
        k = max(1, int(round(so * (A[T] * (1 - .7 * K[T])).sum() / (A * (1 - .7 * K)).sum()))); k = max(k, 9) if len(T) > 300 else k
        for i, j in chia(T, min(k, len(T))).items(): L[i] = moi + j
        moi = L.max() + 1
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; ed = lambda m: bpy.ops.object.mode_set(mode=m); ev = np.array([tuple(e.vertices) for e in me.edges]); mm = {tuple(sorted(x)): i for i, x in enumerate(ev)}
    ef = [[] for _ in ev]
    for p_ in me.polygons:
        for x in p_.edge_keys: ef[mm[tuple(sorted(x))]].append(p_.index)
    for vong in range(7):
        me.edges.foreach_set("use_seam", [bool(len(f) != 2 or L[f[0]] != L[f[1]]) for f in ef]); ed("EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.001); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); ed("OBJECT")
        U = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", U); U = U.reshape(-1, 3, 2).astype(float); xau = []; a2 = X2(U[:, 1] - U[:, 0], U[:, 2] - U[:, 0])
        for j in range(L.max() + 1):
            f = np.nonzero(L == j)[0]
            if not len(f): continue
            t = np.abs(a2[f]).sum() / 2; W = U[f]; lo = W.min((0, 1)); si = (W.max((0, 1)) - lo).max() + 1e-9; n = 220; im = np.zeros((n, n), int); W = (W - lo) / si * (n - 2)      # do phan bi de len nhau
            for w, x in zip(W, a2[f]):
                x0, y0 = np.floor(w.min(0)).astype(int); x1, y1 = np.ceil(w.max(0)).astype(int); gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5); c = [(w[(r + 1) % 3, 0] - w[r, 0]) * (gy - w[r, 1]) - (w[(r + 1) % 3, 1] - w[r, 1]) * (gx - w[r, 0]) for r in range(3)]; c = np.stack(c) * np.sign(x or 1)
                im[y0:y1 + 1, x0:x1 + 1] += (c > 0).all(0)[:n - y0, :n - x0]
            nguoc = np.abs(a2[f][np.sign(a2[f]) != np.sign(a2[f].sum())]).sum() / 2; tl = A[f] / (np.abs(a2[f]) / 2 + 1e-12); gian = np.average(np.abs(np.log(tl / np.median(tl))), weights=A[f])
            if len(f) > 3 and ((im > 1).sum() > .012 * (im > 0).sum() + 6 or nguoc > .02 * t or gian > .42): xau.append(j)
        if not xau or vong == 6: break
        for j in xau:
            f = np.nonzero(L == j)[0]; b = L.max()
            for i, k in chia(f, 2, np.c_[C * 3, S * .8]).items():
                if k: L[i] = b + 1
    f = np.sqrt(1 - .82 * K)[:, None, None]
    for j in range(L.max() + 1):
        i = L == j
        if i.any(): U[i] *= 1 - .62 * np.average(K[i], weights=A[i])
    me.uv_layers.active.data.foreach_set("uv", U.astype(np.float32).ravel()); ed("EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=.004, rotate=True, shape_method="CONCAVE"); ed("OBJECT")
    me.uv_layers.active.data.foreach_get("uv", (q := np.empty(len(me.loops) * 2, np.float32))); q = q.reshape(-1, 3, 2); print("  UV %d manh, con %d manh xau, phu %.0f%%, vong %d" % (len(np.unique(L)), len(xau), np.abs(X2(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])).sum() * 50, vong)); return o


def ha_thit(cao, duoi):
    P = verts(cao); q = copy(cao, "than_thap"); m = q.modifiers.new("d0", "DECIMATE"); m.ratio = min(1, 90000 / tris(q)); apply(q); w = khuat(verts(q)); w = w - .09 * (np.linalg.norm((verts(q) - G) / (.34, .42, .38), axis=1) < 1) * (w < .1); g = q.vertex_groups.new(name="an")
    for i in range(-1, 11): g.add(np.nonzero(np.round(w * 10) == i)[0].tolist(), .12 + (.88 * i / 10 if i > 0 else i * .06), "REPLACE")
    m = q.modifiers.new("d", "DECIMATE"); m.ratio = N_THIT / tris(q); m.vertex_group = "an"; m.vertex_group_factor = .02; apply(q); q.vertex_groups.clear(); deform(q, lambda P, N: trong(P, .066))
    w = khuat(verts(q)); print("  than thap %d tam giac, dinh khuat %d / %d" % (tris(q), (w > .5).sum(), len(w))); d = lowpoly(duoi, N_DUOI, "duoi_thap"); o = join([q, d], "than_thit"); o.data.materials.clear(); bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary], sides=8); bmesh.ops.triangulate(bm, faces=bm.faces[:]); bm.to_mesh(o.data); bm.free()
    for a in list(o.data.color_attributes): o.data.color_attributes.remove(a)
    for u in list(o.data.uv_layers): o.data.uv_layers.remove(u)
    o.data.uv_layers.new(name="UVMap"); mo_uv(o, khuat(verts(o))); return o


def trong_so_thit(o):
    P = verts(o); W = {"body": np.ones(len(P))}; W["belly"] = ss(1.68, 1.42, P[:, 2]) * ss(.75, .35, np.abs(P[:, 1] + .05)) * ss(.75, .45, np.abs(P[:, 0])) * 2.5; C = spline(TAIL, 200); k = np.argmin(((P[:, None] - C[None]) ** 2).sum(-1), 1) / 199 * 4; dd = np.sqrt(((P[:, None] - C[None]) ** 2).sum(-1).min(1)); ra = ss(1.02, 1.32, P[:, 1]) * ss(1.75, 1.55, P[:, 2])
    for i in range(4): W["tail_%02d" % (i + 1)] = np.clip(1 - np.abs(k - i - .5), 0, 1) * ra * 6 if i else np.clip(1.5 - k, 0, 1) * ra * 3
    end = (P[:, 1] > 1.80) & (P[:, 2] < .62)
    for n in list(W):
        W[n] = np.where(end, float(n == "tail_04"), W[n])
    W["body"] = np.where(P[:, 1] > 1.5, np.where(P[:, 2] < 1.45, 0, 1), W["body"])
    for l, q in LEG.items():
        h = np.array(q[0]); e = np.array(q[1]) - h; L = np.linalg.norm(e); e = e / L; x = (P - h) @ e; r = np.linalg.norm(P - h - x[:, None] * e, axis=1); W["leg_%s_01" % l] = ss(-.04, .20, x) * ss(.30, .20, r) * 7
    for l, q in ARM.items():
        h = np.array(q[0]); e = np.array(q[1]) - h; e = e / np.linalg.norm(e); x = (P - h) @ e; r = np.linalg.norm(P - h - x[:, None] * e, axis=1); W["arm_%s_upper" % l] = ss(-.02, .16, x) * ss(.17, .11, r) * (7 if l[0] != "f" else 0)
    n = [k for k in W if W[k].max() > 0]; M = np.stack([W[k] for k in n], 1); k = np.argsort(-M, 1)[:, 4:]; np.put_along_axis(M, k, 0, 1); M /= M.sum(1, keepdims=True); M[M < .02] = 0; M /= M.sum(1, keepdims=True); return set_weights(o, n, M)


# ================================================================== VAI: ve tam anh (atlas) bang mang so
S_ = 2048; srgb = lambda x: np.where(np.clip(x, 0, 1) <= .0031308, np.clip(x, 0, 1) * 12.92, 1.055 * np.clip(x, 1e-9, 1) ** (1 / 2.4) - .055)
# ten: (x0, y0, rong u, dai v, xoay). Hang 0 = duoi cung anh; v = 0 o mep tren tam vai
O_VAI = {"A": (0, 1428, 512, 620, 0), "B": (512, 1428, 512, 620, 0), "C": (1024, 1428, 512, 620, 0), "D": (1536, 1428, 512, 620, 0), "E": (0, 800, 512, 620, 0), "F": (512, 800, 512, 620, 0), "G": (1024, 800, 512, 620, 0),
         "H0": (1536, 800, 128, 620, 0), "H1": (1664, 800, 128, 620, 0), "H2": (1792, 800, 128, 620, 0), "H3": (1920, 800, 128, 620, 0), "DO": (0, 0, 352, 1530, 1), "XANH": (0, 400, 330, 1000, 1), "DAI": (1020, 392, 390, 1024, 1), "H4": (1540, 0, 160, 384, 0), "H5": (1704, 0, 160, 384, 0), "H6": (1868, 0, 176, 384, 0)}
MANH = {}       # ten -> [(uL, uR, sL, sR, ut, vt, pL, pR)]: hinh cac manh rach, dung chung cho anh va luoi


def nhieu(h, w, lx, ly, seed, p=1.2):
    """Nhieu 2D qua FFT, do dai tuong quan lx, ly (px), do lech chuan 1."""
    fx = np.fft.rfftfreq(w) * lx; fy = np.fft.fftfreq(h)[:, None] * ly; r = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(seed).normal(size=(h, w))) * (1 + (fx * 2.2) ** 2 + (fy * 2.2) ** 2) ** -p, (h, w)); return (r - r.mean()) / r.std()


def mo(x, r):
    h, w = x.shape; return np.fft.irfft2(np.fft.rfft2(x) * np.exp(-2 * (np.pi * r) ** 2 * (np.fft.rfftfreq(w) ** 2 + np.fft.fftfreq(h)[:, None] ** 2)), (h, w))


def chia_manh(ten, k, s0, s1, v0, v1, seed, p0=.7, p1=1.7):
    """k manh nhon: khe rach bat dau o v trong s0..s1, mui o v0..v1."""
    r = np.random.default_rng(seed); u = np.r_[0, np.cumsum(r.uniform(.6, 1.5, k))]; u = .02 + u / u[-1] * .96; s = np.r_[r.uniform(.45, .8), r.uniform(s0, s1, k - 1), r.uniform(.45, .8)]; L = []
    for j in range(k): vt = r.uniform(v0, v1) if j != k // 2 else v1; L.append((u[j], u[j + 1], min(s[j], vt - .15), min(s[j + 1], vt - .15), u[j] + (u[j + 1] - u[j]) * r.uniform(.2, .8), vt, r.uniform(p0, p1), r.uniform(p0, p1)))
    MANH[ten] = L


def bien(m, v, ben):
    """Mep trai/phai (ben = 0/1) cua manh m tai v."""
    uL, uR, sL, sR, ut, vt, pL, pR = m; a, s, p = ((uL, sL, pL), (uR, sR, pR))[ben]; return a + (ut - a) * np.clip((v - s) / (vt - s), 0, 1) ** p


chia_manh("A", 4, .15, .5, .50, .985, 3, .8, 1.7); chia_manh("B", 5, .08, .45, .42, .985, 14, .75, 1.6); chia_manh("C", 3, .25, .6, .62, .985, 25, .9, 1.8); chia_manh("D", 5, .05, .4, .40, .985, 36, .75, 1.6); chia_manh("E", 6, .05, .3, .45, .985, 47, .7, 1.4); chia_manh("F", 5, .04, .25, .42, .985, 58, .7, 1.4)
chia_manh("G", 4, .2, .5, .6, .985, 69, .8, 1.6); chia_manh("DO", 3, .62, .78, .84, .99, 72, 1., 1.6); chia_manh("XANH", 2, .60, .70, .84, .99, 83, 1.1, 1.6); chia_manh("DAI", 4, .2, .5, .62, .99, 94, .8, 1.5)


def ve_vai():
    BC = np.zeros((S_, S_, 4)); BC[..., :3] = .05; HH = np.zeros((S_, S_)); RM = np.zeros((S_, S_, 3)); RM[...] = (1, .9, 0)
    def dat(ten, C, al, H, ao, ro, me):
        x0, y0, w, h, xo = O_VAI[ten]; f = (lambda a: np.swapaxes(a, 0, 1)) if xo else (lambda a: a[::-1]); ys, xs = (slice(y0, y0 + w), slice(x0, x0 + h)) if xo else (slice(y0, y0 + h), slice(x0, x0 + w))
        BC[ys, xs, :3] = f(C); BC[ys, xs, 3] = f(al); HH[ys, xs] = f(H); RM[ys, xs] = f(np.stack([ao, ro, me], -1))
    for i, (ten, (x0, y0, w, h, xo)) in enumerate(O_VAI.items()):
        sd = 1000 * (i + 1); n = lambda lx, ly, k, p=1.2: nhieu(h, w, lx, ly, sd + k, p); y, x = np.mgrid[0:h, 0:w].astype(float); v, u = (y + .5) / h, (x + .5) / w; r = np.random.default_rng(sd)
        if ten[0] == "H":                       # chum toc / soi xo
            al = np.zeros((h, w)); H = np.zeros((h, w)); C = np.tile(A3(.034, .027, .023), (h, w, 1)); k = int(w * .8); yy = np.arange(h); vv = yy / h; lon_ = 3 if w < 150 else 4; gl = (np.arange(lon_) + r.uniform(.25, .75, lon_)) / lon_; Ll = r.uniform(.62, .99, lon_); Ll[r.integers(lon_)] = .995; cl = r.uniform(-.12, .12, lon_)
            for q in range(k):
                a = r.uniform(.08, .92) * w; j = int(np.clip(a / w * lon_, 0, lon_ - 1)) if r.random() < .8 else r.integers(lon_); g = gl[j] * w + r.normal() * .022 * w; L = Ll[j] * (r.uniform(.45, .97) if q % 4 else r.uniform(.93, 1.)); f1, f2, f3 = r.uniform(.7, 2.2), r.uniform(0, 6.3), r.uniform(.006, .032) * w
                xs = a + (g - a) * np.clip(vv / Ll[j], 0, 1.2) ** .85 + f3 * np.sin(vv * f1 * 6.3 + f2) * vv ** .6 + cl[j] * w * vv ** 2; wd = r.uniform(1.1, 2.7) * np.clip((L - vv) / L * 1.6, 0, 1) ** .6 * (1 + .5 * (vv < .25)); c = A3(.022, .017, .015) + (A3(.062, .047, .041) - A3(.022, .017, .015)) * r.random() ** 2.6; z = r.random()
                for d in range(-3, 4):
                    xi = np.round(xs).astype(int) + d; e = np.abs(xi - xs); a_ = np.clip(wd - e + .5, 0, 1) * (vv < L); ok = (xi > 1) & (xi < w - 2) & (a_ > .05); xk, yk, ak, ek = xi[ok], yy[ok], a_[ok], e[ok]; al[yk, xk] = np.maximum(al[yk, xk], ak); top = z * 3 + 1 >= H[yk, xk]; hh = z * 3 + 1.6 * np.sqrt(np.clip(1 - (ek / (wd[ok] + .5)) ** 2, 0, 1)); t = top & (ak > .3); H[yk[t], xk[t]] = hh[t]; C[yk[t], xk[t]] = c * (.75 + .5 * (1 - ek[t] / 3.5))[:, None]
            C *= (1 + .16 * n(30, 90, 5))[..., None].clip(.6, 1.5); ao = np.clip(.55 + H * .14, 0, 1); dat(ten, C, al, H * .55, ao, np.clip(.80 + .06 * n(20, 60, 6), .6, 1), np.zeros((h, w))); continue
        # hinh rach: khoang cach (px) toi mep, > 0 la co vai
        lon, vua, nho = n(26, 60, 1), n(9, 16, 2), n(3, 4, 3, 1.); D = np.full((h, w), -99.); goc = np.full((h, w), 99.)
        for i_, m in enumerate(MANH[ten]):          # tren cho bat dau rach thi hai manh van lien nhau
            a, b = bien(m, v[:, 0], 0) * w - (i_ > 0) * np.clip(m[2] - v[:, 0], 0, 1) * h * .5, bien(m, v[:, 0], 1) * w + (i_ < len(MANH[ten]) - 1) * np.clip(m[3] - v[:, 0], 0, 1) * h * .5; d = np.minimum(np.minimum(x - a[:, None], b[:, None] - x), (m[5] * h - y) * .5); D = np.maximum(D, d)
        ben_ = np.minimum(np.minimum(x, w - 1 - x), h - 1 - y); khe = ss(.03, .25, v); D = D + (lon * 3.2 + vua * 2.6 + nho * 1.4) * khe - 1.5 * khe
        for q in range({"DO": 5, "XANH": 3, "DAI": 9, "C": 6, "E": 11, "F": 12}.get(ten, 8)):       # lo thung dai theo soi doc
            cx, cy = r.uniform(.08, .92) * w, r.uniform(.22, .85) * h; rx = r.uniform(4, 17); ry = rx * r.uniform(1.4, 4.2); q_ = np.hypot((x - cx + (y - cy) * r.uniform(-.2, .2)) / rx, (y - cy) / ry); goc = np.minimum(goc, (q_ - 1) * rx + vua * 2.6 + nho * 1.3)
        D = np.minimum(D, goc); D = np.minimum(D, ben_ - 1.5)
        soi = n(1.0, 46, 7, 1.); soi2 = n(40, 1.0, 8, 1.); tua = np.maximum(np.where(soi > .95, 15, 0) + np.where(soi > 1.7, 16, 0), np.where((soi2 > 1.5) & (goc < 4), 9, 0)); al = np.maximum(np.clip(D * .5 + .5, 0, 1), np.clip((D + tua) * .5, 0, 1) * (ben_ > 2) * .9); mep = ss(26, 0, D)
        # soi det: doc / ngang dan nhau
        T = {"DO": 5.0, "XANH": 4.2}.get(ten, 5.6); wx, wy = x + lon * 1.5 + 2.2 * n(50, 50, 9), y + 2. * n(60, 30, 10); a, b = np.sin(wx * np.pi / T), np.sin(wy * np.pi / T); o = np.sign(np.sin(wx * np.pi / T * .5 + .01) * np.sin(wy * np.pi / T * .5 + .01)); det = np.where(o > 0, np.abs(a) ** .6 * (.72 + .28 * np.abs(b)), np.abs(b) ** .6 * (.72 + .28 * np.abs(a)))
        det = det * (1 + .18 * n(1.2, 22, 11, 1.)) * (1 - .35 * ss(.3, 1.4, vua)); nep = n(44, 260, 12, 1.6); nhau = n(26, 34, 13); H = det * 1.15 + nep * 3.4 + nhau * 1.9 + n(11, 120, 14) * 1.0 - mep * 1.5; me = np.zeros((h, w)); ro = .90 + .04 * vua
        ban, bui = ss(-.2, 1.3, n(90, 120, 15)), ss(.2, 1.6, n(60, 160, 16)); mx = lambda A, B, t: A + (np.asarray(B) - A) * np.clip(t, 0, 1)[..., None]
        if ten == "DO":
            C = mx(np.tile(A3(.086, .016, .013), (h, w, 1)), (.112, .030, .023), bui * .7); C = mx(C, (.055, .032, .027), ss(.58, .12, v + .06 * lon) * .95); C = mx(C, (.045, .013, .011), ban * .8); C = mx(C, (.10, .055, .040), ss(.9, 1.0, v + .02 * vua) * .5)
        elif ten == "XANH":
            C = mx(np.tile(A3(.032, .060, .066), (h, w, 1)), (.055, .098, .104), bui * .6); C = mx(C, (.010, .040, .054), ban * .85); C = mx(C, (.05, .06, .05), ss(.82, 1., v) * .5)
            q = 66.; rw = np.floor((y + lon * 2) / (q * .5)); vy = np.full_like(y, 9.); 
            for k in (0, 1):                    # vay ca: cung tron so le tung hang, vien chi vang + cham giua
                R_ = rw + k; cx = (np.floor((x + lon * 2 + (R_ % 2) * q / 2) / q) + .5) * q - (R_ % 2) * q / 2; d = np.hypot(x + lon * 2 - cx, (y + lon * 2) - (R_ - .0) * q * .5 + q * .12); vy = np.where(d < q * .5, np.minimum(vy, np.minimum(np.abs(d - q * .46), np.where(d < q * .34, np.abs(d - q * .27) * 1.35, 9))), vy)
            vang = ss(2.4, 1.0, vy); vien = np.minimum(x, w - x) + lon * 1.5; bv = ss(24, 21, np.abs(vien - 26) * 2.6) * (1 - .5 * (np.abs(vien - 26) < 3)); con = ss(.35, -1.0, n(40, 60, 21) + .5 * vua) * (.55 + .45 * (soi > -.6)); vang = np.maximum(vang * .9, bv) * con; C = mx(C, (.215, .140, .050), vang); C = mx(C, (.33, .235, .095), vang * (det > .8) * .5); me = vang * .75; ro = ro - .42 * vang; H = H + vang * 1.3
        else:
            t = {"A": 0, "B": .5, "C": .2, "D": .8, "E": .35, "F": .9, "G": 1.4, "DAI": 0}[ten]; C = np.tile(A3(.034, .028, .023) + (A3(.042, .032, .028) - A3(.034, .028, .023)) * t, (h, w, 1)); C = mx(C, (.030, .026, .023) if t < .6 else (.062, .043, .034), ss(.1, 1.6, n(70, 240, 17)) * .7); C = mx(C, (.056, .049, .044), bui * .45); C = mx(C, (.022, .020, .022), ban * .7)
            C = mx(C, (.046, .020, .017), ss(1.1, 2.3, n(60, 130, 18)) * .7)
        C = C * (.62 + .55 * det)[..., None] * (1 + .07 * nep)[..., None].clip(.6, 1.4) * (1 + .13 * n(1.2, 30, 19, 1.))[..., None].clip(.5, 1.6); C = mx(C, C * 1.7 + .008, mep * .45 * (nho > -.4)); sau = H - mo(H, 9); ao = np.clip(.86 + .055 * sau, .35, 1) * (.72 + .28 * ss(0, .16, v)); dat(ten, C, al, H, ao, np.clip(ro - .10 * ban, .3, 1), me)
    gx = (np.roll(HH, -1, 1) - np.roll(HH, 1, 1)) / 2; gy = (np.roll(HH, -1, 0) - np.roll(HH, 1, 0)) / 2; q = np.stack([-gx.clip(-1.6, 1.6) * .8, -gy.clip(-1.6, 1.6) * .8, np.ones_like(gx)], -1); q /= np.linalg.norm(q, axis=-1, keepdims=True)
    BC[..., :3] = srgb(BC[..., :3].clip(.012, .9)); array_png("than_vai_BC", BC); array_png("than_vai_N", q * .5 + .5, True); array_png("than_vai_ORM", RM, True)


# ================================================================== VAI: luoi
CAP = [(np.array(LEG[k][i]), np.array(LEG[k][i + 1]), (.21 if k == "fl" else .175) if i == 0 else .15) for k in LEG for i in (0, 1)] + [(np.array(ARM[k][i]), np.array(ARM[k][i + 1]), (.10, .085)[i]) for k in ("r1", "r2", "l1", "l2") for i in (0, 1)] + [(np.array(ARM[k][i]), np.array(ARM[k][i + 1]), .06) for k in ("c1", "c2", "c3", "c4", "f1") for i in (0, 1)]


def tranh(P, b, da=.016, lan=3):
    """Day vai ra ngoai chan, tay va than thit."""
    P = np.array(P, float)
    for _ in range(lan):
        for a, c, r in CAP:
            d = c - a; t = np.clip((P - a) @ d / (d @ d), 0, 1); q = P - a - t[:, None] * d; l = np.linalg.norm(q, axis=1); m = l < r
            if m.any(): e = q[m] / (l[m, None] + 1e-9); e[:, 2] *= .35; P[m] += e * (r - l[m])[:, None]
        if b:
            for i in range(len(P)):
                q, n, _, l = b.find_nearest(Vector(P[i]), .5)
                if q is not None and (x := (Vector(P[i]) - q).dot(n)) < da: P[i] = np.array(q) + np.array(n) * da if x < 0 else P[i] + np.array(n) * (da - x)
    return P


def tranh_tam(D_, b, da=.016, toi=.30):
    """Day ca tam vai ra ngoai than thit va tay chan. D_: [(P, O, v, sl)] moi manh rach (hang, cot, 3). Tren khe rach moi manh doi cung nhau (khong ho khe); duoi khe rach moi manh tu lach."""
    vs = np.linspace(0, 1, 25); toi = np.full(25, toi) if np.isscalar(toi) else np.interp(vs, np.linspace(0, 1, len(toi)), toi); D = np.zeros(25); D_ = [(np.array(P, float), O * (1, 1, 0) / (np.linalg.norm(O[..., :2], axis=-1)[..., None] + 1e-9), v, sl) for P, O, v, sl in D_]
    for P, O, v, sl in D_:
        d = np.zeros(len(v)); lim = np.interp(v, vs, toi)
        for _ in range(7):
            for i in range(1, len(v)):
                k = 0
                for x in P[i] + O[i] * d[i]:
                    q, nn, _, l = b.find_nearest(Vector(x), .6)
                    if q is not None: k = max(k, da - (Vector(x) - q).dot(nn))
                d[i] = min(d[i] + k * 1.1, lim[i])
        D = np.maximum(D, np.interp(vs, v, d))
    for i in range(1, 25): D[i] = max(D[i], D[i - 1] * .95)
    for i in range(23, 0, -1): D[i] = max(D[i], D[i + 1] * .82)
    D[0] = min(D[0], D[1] * .3); R = [P + O * np.interp(v, vs, D)[:, None, None] for P, O, v, sl in D_]
    for _ in range(2):
        E = []
        for P, (_p, O, v, sl) in zip(R, D_):
            g = P.mean(1); rg_ = np.linalg.norm(P[:, -1] - P[:, 0], axis=1) / 2; Q = g.copy()
            for a, c, r in CAP:
                d = c - a; t = np.clip((Q - a) @ d / (d @ d), 0, 1); q = Q - a - t[:, None] * d; l = np.linalg.norm(q, axis=1); r2 = r + np.minimum(rg_, .05) * .7; m = l < r2; m[0] = False
                if m.any(): e = q[m] / (l[m, None] + 1e-9); e[:, 2] *= .3; Q[m] += e * (r2[m] - l[m])[:, None]
            e = Q - g
            for _ in range(2): e[1:-1] = (e[:-2] + 2 * e[1:-1] + e[2:]) / 4; e[-1] = (e[-1] + e[-2]) / 2
            E.append(e)
        M = np.mean([np.stack([np.interp(vs, v, e[:, k]) for k in range(3)], 1) for e, (_p, O, v, sl) in zip(E, D_)], 0); S = []
        for P, e, (_p, O, v, sl) in zip(R, E, D_): g = ss(sl - .02, sl + .22, v)[:, None]; mm = np.stack([np.interp(v, vs, M[:, k]) for k in range(3)], 1); S.append(P + (mm * (1 - g) + e * g)[:, None])
        R = S
    return R


class Vai:
    """Gom cac tam vai thanh mot luoi: dinh, mat, UV, trong so."""
    def __init__(s, b): s.P, s.F, s.UV, s.W, s.n, s.b = [], [], [], [], 0, b

    def uv(s, ten, u, v, lat):
        x0, y0, w, h, xo = O_VAI[ten]; u = np.clip(1 - u if lat else u, .004, .996); v = np.clip(v, .003, .997); return ((x0 + v * h) / S_, (y0 + u * w) / S_) if xo else ((x0 + u * w) / S_, (y0 + (1 - v) * h) / S_)

    def tam(s, ten, pos, wfn, nr=8, lat=False, cot=2, xoe=.05, seed=0, dv=1., cham=True, toi=.30):
        """pos(u, v) -> (P, O): vi tri va huong ra ngoai. Moi manh rach la mot dai rieng (toe / cuon rieng tu cho rach tro xuong)."""
        r = np.random.default_rng(seed); w = O_VAI[ten][2]; Ps, F, UV = [], [], []; k0 = 0
        for m in MANH[ten]:
            t = np.r_[np.linspace(0, 1, nr)]; v = (m[5] + .006) * t; L = np.clip(bien(m, v, 0) - 7 / w, 0, 1); R = np.clip(bien(m, v, 1) + 7 / w, 0, 1); q = np.linspace(0, 1, cot + 1); u = L[:, None] + (R - L)[:, None] * q; vv = np.repeat(v[:, None], cot + 1, 1); uu = 1 - u if lat else u
            P, O = pos(uu, vv * dv); sl = max([x for x, k in ((m[2], m is not MANH[ten][0]), (m[3], m is not MANH[ten][-1])) if k] or [.5]); g = ss(sl, 1.15, vv)[..., None]; e = np.cross(O, (0, 0, 1)); a, b_, c = r.uniform(-.4, 1) * xoe, r.uniform(-1, 1) * xoe * .8, r.uniform(-1, 1) * xoe * .7
            P = P + O * g * a + e * g * b_ + O * (np.sin(vv * 9 + r.uniform(0, 6)) * c * .5)[..., None] * g + O * ((q - .5) * r.uniform(-1, 1) * xoe * 1.3)[None, :, None] * g
            Ps.append((P, O, v, sl)); U_, V_ = s.uv(ten, u, vv, False); UV.append(np.stack([U_, V_], -1).reshape(-1, 2)); n = cot + 1
            for i in range(nr - 1):
                for j in range(cot): a_ = k0 + i * n + j; F.append((a_, a_ + 1, a_ + n + 1, a_ + n))
            k0 += nr * n
        P = np.vstack([x.reshape(-1, 3) for x in (tranh_tam(Ps, s.b, toi=toi) if cham else [x[0] for x in Ps])])
        s.them(P, F, np.vstack(UV), wfn(P, np.concatenate([np.repeat((m[5] + .006) * np.linspace(0, 1, nr), cot + 1) for m in MANH[ten]])))

    def the(s, ten, C, w, O, wfn, lat=False, cot=2, bien_=.0):
        """The toc: dai cong theo duong C, rong w(t), mat huong O."""
        C = np.asarray(C, float); m = len(C); t = np.linspace(0, 1, m); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-9; e = np.cross(T, O + A3(.011, .017, .003)); e /= np.linalg.norm(e, axis=1)[:, None] + 1e-9; n_ = np.cross(e, T); q = np.linspace(-.5, .5, cot + 1); P = (C[:, None] + e[:, None] * (q[None] * np.asarray(w).reshape(-1, 1))[..., None] - n_[:, None] * ((q[None] * 2) ** 2 * np.asarray(w).reshape(-1, 1) * .16)[..., None]).reshape(-1, 3)
        U_, V_ = s.uv(ten, np.broadcast_to(q + .5, (m, cot + 1)), np.repeat(t[:, None], cot + 1, 1), lat); n = cot + 1; s.them(P, [(i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j) for i in range(m - 1) for j in range(cot)], np.stack([U_, V_], -1).reshape(-1, 2), wfn(P, np.repeat(t, n)))

    def them(s, P, F, UV, W): s.P.append(P); s.F += [tuple(i + s.n for i in f) for f in F]; s.UV.append(UV); s.W.append(W); s.n += len(P)

    def soat(s):
        P, UV = np.vstack(s.P), np.vstack(s.UV) * S_; F = np.array(s.F); d = lambda A, i, j: np.linalg.norm(A[F[:, i]] - A[F[:, j]], axis=1); r = np.maximum((d(P, 0, 1) + .004) / (d(UV, 0, 1) + 4), (d(P, 1, 2) + .004) / (d(UV, 1, 2) + 4)); m = np.median(r); k = np.nonzero(r > 3.2 * m)[0]
        print("  vai gian > 3.2 lan: %d / %d mat" % (len(k), len(F)), [tuple(P[F[i, 0]].round(2)) + (round(r[i] / m, 1),) for i in k[np.argsort(-r[k])][:14]])

    def xong(s, name):
        P, UV = np.vstack(s.P), np.vstack(s.UV); F = s.F; ten = sorted({k for w in s.W for k in w}); W = np.zeros((len(P), len(ten))); i = 0
        for p, w in zip(s.P, s.W):
            for k, x in w.items(): W[i:i + len(p), ten.index(k)] = x
            i += len(p)
        k = np.round(np.c_[P, UV * 4] / 2e-4).astype(np.int64); _, dau, ve = np.unique(k, axis=0, return_index=True, return_inverse=True); ve = ve.ravel(); G = [tuple(ve[j] for j in f) for f in F]; G = [f for f in G if len(set(f)) == 4]; P, UV, W = P[dau], UV[dau], W[dau]
        o = mesh(name, P, G); me = o.data; vi = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", vi); me.uv_layers.new(name="UVMap").data.foreach_set("uv", UV[vi].astype(np.float32).ravel()); j = np.argsort(-W, 1)[:, 4:]; np.put_along_axis(W, j, 0, 1); W /= W.sum(1, keepdims=True); return set_weights(o, ten, W)


def ts_gie(P, v, dau=.12, cuoi=.62, max_=1.):
    """Trong so gie: tren theo body, duoi theo hai moc gie gan tam tam vai nhat (ca tam chung mot ti le de khong bi xe)."""
    X = np.array(RAG); c = P.mean(0); D = np.stack([np.full(len(P), np.hypot(c[0] - x, c[1] - y)) for x, y in X], 1); D = 1 / (D + .05) ** 4; k = np.argsort(-D, 1)[:, 2:]; np.put_along_axis(D, k, 0, 1); D /= D.sum(1, keepdims=True); g = ss(dau, cuoi, v) * max_; return {"body": 1 - g, **{"rag_%02d" % (i + 1): g * D[:, i] for i in range(len(RAG))}}


def ts_chuoi(ten, dau=.10):
    n = sorted(k for k in BONE if k.startswith(ten))
    def f(P, v): D = np.stack([seg_dist(P, *BONE[k]) for k in n], 1) + 1e-3; D = (D.min(1, keepdims=True) / D) ** 5; D /= D.sum(1, keepdims=True); g = ss(0, dau, v); return {"body": 1 - g, **{k: g * D[:, i] for i, k in enumerate(n)}}
    return f


def b_thit():
    """BVH cua ban thit it tam giac (hoac khoi elip khi chi lam vai)."""
    o = next((o for o in XONG if o.name.startswith("than_thit")), None); q = o or ellipsoid("tam", (0, .05, 1.84), (.74, 1.05, .58)); b = bvh(q)
    if not o: bpy.data.objects.remove(q)
    return b


def khoi_vai(b):
    V = Vai(b); r = np.random.default_rng(5); s_ = np.linspace(0, 1, 801); X = mai(s_, 1.); Tg = np.gradient(X, axis=0); Tg[0] = Tg[-1] = Tg[1]; Ng = np.stack([Tg[:, 1], -Tg[:, 0], 0 * s_], 1); Ng /= np.linalg.norm(Ng, axis=1)[:, None]; c = A3(0, .05, 0); Ng *= np.sign(((X - c) * (1, 1, 0) * Ng).sum(1))[:, None]
    for _ in range(12): Ng = (np.roll(Ng, 6, 0) + Ng + np.roll(Ng, -6, 0)) / 3
    Ng /= np.linalg.norm(Ng, axis=1)[:, None]; day_s = [0, .05, .095, .143, .19, .238, .286, .333, .372, .40, .56, .585, .619, .667, .714, .762, .81, .857, .905, .952, 1]; day_z = [1.28, 1.34, 1.46, 1.62, 1.98, 2.28, 2.16, 1.80, 1.62, 1.6, 1.32, 1.28, 1.34, 1.44, 1.44, 1.52, 1.62, 1.62, 1.44, 1.34, 1.28]
    at = lambda s, A: np.stack([np.interp(np.mod(s, 1), s_, A[:, k]) for k in range(3)], -1)

    def vanh(s0, s1, ten, lop, lat, seed, them=0.):
        q = np.random.default_rng(seed); ph = q.uniform(0, 6.3, 4); A = .020 + .008 * lop; zd = lambda s: np.interp(np.mod(s, 1), day_s, day_z)
        def pos(u, v):
            s = s0 + (s1 - s0) * u; T = at(s, X); O = at(s, Ng); O /= np.linalg.norm(O, axis=-1)[..., None]; L = np.clip(T[..., 2] - zd(s) + them - .05 * lop, .20, .74); d = np.hypot(*(at(s1, X) - at(s0, X))[:2]); g = .35 + .65 * np.clip(v * 1.6, 0, 1)
            f = A * g * (np.sin(u * d * 46 + ph[0] + 1.2 * np.sin(v * 2.4 + ph[1])) + .55 * np.sin(u * d * 83 + ph[2] + v * 1.5)); off = -.030 - .055 * lop - .02 * np.sin(v * 3 + ph[3]) * v; P = T + O * (off + f - .06 * v * (1 - lop) * 0)[..., None]; P[..., 2] += .055 - (L + .055) * v; return P, O
        V.tam(ten, pos, ts_gie, nr=8, lat=lat, xoe=.075, seed=seed, toi=(.01, .02 + .04 * lop, .08 + .05 * lop, .14, .18, .20))
    # hai lop quanh vanh mai, chua cho mu trum o truoc
    bo = "ABCDEBADCE"
    def rai(a, z, n, lop, sd):
        e = np.linspace(a, z, n + 1)
        for i in range(n): d = (z - a) / n; vanh(e[i] - d * .06, e[i + 1] + d * .06, ("FEBDFEADFE" if lop else bo)[(i * 3 + sd) % 10], lop, bool((i + sd) % 2), sd * 100 + i, r.uniform(-.13, .10))
    rai(.055, .385, 6, 0, 1); rai(.565, .945, 7, 0, 2); rai(.04, .375, 5, 1, 3); rai(.575, .96, 6, 1, 4)
    # vay rach duoi bung truoc + vai mieng duoi bung giua
    def quanh(a0, a1, z0, L, ten, lat, seed, y0=-.10, dy=0.):
        q = np.random.default_rng(seed); ph = q.uniform(0, 6.3, 3)
        aa = np.linspace(a0, a1, 31); rr = []
        for x in aa: e = (math.sin(x), -math.cos(x), 0); h = b.ray_cast(Vector((e[0] * 1.8, y0 + e[1] * 1.8, z0)), Vector(e) * -1); rr.append((h[0] - Vector((0, y0, z0))).length if h[0] else np.nan)
        rr = np.array(rr); rr = np.where(np.isnan(rr), np.nanmedian(rr), rr); rr = np.minimum(rr, np.median(rr) + .10)
        for _ in range(14): rr[1:-1] = (rr[:-2] + 2 * rr[1:-1] + rr[2:]) / 4
        def pos(u, v):
            a = a0 + (a1 - a0) * u; d = np.stack([np.sin(a), -np.cos(a), 0 * a], -1); T = d * np.interp(a, aa, rr)[..., None] + (0, y0, z0)
            f_ = .026 * (.3 + v) * (np.sin(a * 17 + ph[0] + np.sin(v * 2 + ph[1])) + .5 * np.sin(a * 31 + ph[2])); P = T + d * (f_ - .015 - .05 * v - .035 * ss(.10, 0, v))[..., None]; P[..., 2] += .03 - L * v; return P, d
        V.tam(ten, pos, lambda P, v: ts_gie(P, v, .15, .95, .5), nr=8, lat=lat, xoe=.06, seed=seed)
    for a0, a1, z0, L, ten, lat, sd in ((-62, -22, 1.55, .52, "G", 0, 61), (-30, 12, 1.50, .60, "F", 1, 62), (4, 44, 1.53, .50, "G", 1, 63), (-100, -58, 1.52, .42, "D", 0, 64), (40, 78, 1.50, .40, "E", 1, 65), (-46, 4, 1.42, .50, "E", 0, 66), (96, 130, 1.42, .36, "G", 1, 69), (-132, -98, 1.42, .36, "D", 1, 70)): quanh(math.radians(a0), math.radians(a1), z0, L, ten, bool(lat), sd)
    # dai dai: do, xanh, xanh den
    def dai(ten, Q, w, tw, seed, wfn, nr, A, nf, cot=3, day=0.):
        Q = np.array(Q, float); q = np.random.default_rng(seed); ph = q.uniform(0, 6.3, 4); Cn = spline(Q, 90); tt = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Cn, axis=0), axis=1))]; tt /= tt[-1]
        def pos(u, v):
            C = np.stack([np.interp(v, tt, Cn[:, k]) for k in range(3)], -1); a = np.interp(v, np.linspace(0, 1, len(tw)), tw); e = np.stack([np.cos(a), np.sin(a), 0 * a], -1); O = np.stack([np.sin(a), -np.cos(a), 0 * a], -1); W = np.interp(v, np.linspace(0, 1, len(w)), w)
            x = u - .5; f = A * (np.sin(u * nf * 6.3 + ph[0] + .9 * np.sin(v * 5 + ph[1])) + .4 * np.sin(u * nf * 11 + ph[2] + v * 3)) * (W / .30).clip(.35, 1.1); P = C + e * (x * W)[..., None] + O * (f - day * (x * 2) ** 2)[..., None]; P[..., 2] += .012 * np.sin(u * 7 + ph[3]) * (1 - v); return P, O
        V.tam(ten, pos, wfn, nr=nr, cot=cot, xoe=.035, seed=seed)
    dai("DO", ((-.47, -.90, 2.08), (-.50, -.965, 1.93), RED[1], RED[2], RED[3], (-.53, -1.16, .43)), [.10, .12, .17, .23, .30, .36], [.25, .05, -.12, .18, .35], 81, ts_chuoi("cloth_red", .22), 22, .034, 1.1)
    dai("DAI", ((-.42, -.88, 2.14), (-.40, -.97, 1.94), (-.40, -1.02, 1.5), (-.34, -1.00, 1.1), (-.27, -1.0, .80)), [.26, .30, .30, .24], [-.35, -.1, .2], 82, lambda P, v: ts_gie(P, v, .1, .8), 12, .026, 1.7, 2)
    dai("DAI", ((-.64, -.74, 2.20), (-.67, -.84, 2.02), (-.70, -.92, 1.6), (-.72, -.90, 1.24), (-.70, -.86, 1.0)), [.26, .30, .30, .26], [-.7, -.6, -.5], 83, lambda P, v: ts_gie(P, v, .1, .8), 11, .026, 1.8, 2)
    dai("XANH", (TEAL[0], TEAL[1], TEAL[2], (.575, -1.15, .98)), [.13, .19, .22, .20], [.45, .25, .05], 84, ts_chuoi("cloth_teal"), 14, .020, 1.3, 4, .05)
    # soi toc quanh goc duoi va hai ben cuoi bung
    def toc(p, d, L, w, ten, wfn, seed, cong=.25, ro=.25):
        q = np.random.default_rng(seed); t = np.linspace(0, 1, 7)[:, None]; d = unit(d); p = np.asarray(p, float); C = p + d * L * cong * np.sin(np.clip(t * 1.4, 0, 1) * np.pi / 2) + A3(0, 0, -1) * L * t ** 1.15 * (1 - cong * .3) + A3(*q.uniform(-1, 1, 2), 0) * L * .10 * np.sin(t * np.pi * q.uniform(.8, 1.7)); C = tranh(C, b, .012, 1); C[0] = p - d * .02
        for _ in range(2): C[1:-1] = (C[:-2] + 2 * C[1:-1] + C[2:]) / 4
        C[-1] = C[-2] + (C[-2] - C[-3]) * .8; O = unit(d * (1, 1, .2) + A3(*q.uniform(-ro, ro, 2), 0) + A3(1e-3, 0, 0)); V.the(ten, C, w * np.interp(t[:, 0], [0, .3, 1], [.8, 1, .75]), O, wfn, bool(q.integers(2)))
    ts_duoi = lambda P, v: (lambda g, z: {"body": (1 - g) * .6, "tail_01": (1 - g) * .4 + g * (1 - z), "tail_02": g * z})(ss(.05, .5, v), .5 * ss(1.30, .85, P[:, 2]) * ss(1.15, 1.45, P[:, 1]))
    def mat(p, d):
        h = b.ray_cast(Vector(p) + Vector(d) * 1.2, -Vector(d)); return np.array(h[0]) if h[0] else np.array(p)
    for i in range(48):
        x = -1 if i % 2 else 1; f = (i // 2) / 23; a = math.radians(np.interp(f, [0, 1], [66, 14]) + r.uniform(-7, 7)); y = np.interp(f, [0, 1], [.94, 1.24]) + r.uniform(-.06, .06); z = np.interp(f, [0, 1], [1.62, 1.50]); d = unit((x * math.sin(a), .75 * math.cos(a) + .15, .25)); p = mat((0, y, z), d); toc(p, d, r.uniform(.46, .84) + .10 * math.sin(f * math.pi), r.uniform(.10, .16), "H%d" % (i % 4), ts_duoi, 500 + i, .20, .5)
    Cd = spline(DUOI, 60); Td = frames(Cd, (1, 0, 0))
    Ct = spline(TAIL, 200)

    def ts_re(goc):                             # soi moc tren duoi: ca soi theo dot duoi tai goc, ngon hoi troi sang dot sau
        k = np.argmin(((Ct - goc) ** 2).sum(1)) / 199 * 4; ra = float(ss(1.02, 1.32, goc[1])); w = np.array([np.clip(1.5 - k, 0, 1)] + [np.clip(1 - abs(k - j - .5), 0, 1) for j in (1, 2, 3)]); w = w / max(w.sum(), 1e-6)
        return lambda P, v: {"body": np.full(len(P), 1 - ra), **{"tail_%02d" % (j + 1): np.full(len(P), ra * w[j]) for j in range(4)}}
    for i in range(20):
        k = int(r.uniform(6, 36)); a = i * 2.399; q = Td[1][k] * math.cos(a) + Td[2][k] * math.sin(a); u = k / 59; toc(Cd[k] + q * R_DUOI(u) * .8, unit(q * .8 + Td[0][k]), r.uniform(.26, .50) * (1.15 - .5 * u), r.uniform(.06, .10), "H%d" % (4 + i % 3), ts_re(Cd[k]), 600 + i, .30, .5)
    for i, (x, y, z, L) in enumerate(((-.86, -.66, 2.12, .5), (-.50, -1.03, 2.0, .6), (.50, -.98, 1.98, .42), (-.98, .10, 2.02, .42), (-.92, .70, 2.02, .5), (.92, .72, 2.0, .46), (.60, 1.16, 1.86, .5), (-.62, 1.14, 1.86, .55))): toc((x, y, z), (x, y, .1), L, .13, "H%d" % (i % 4), lambda P, v: ts_gie(P, v, .1, .8), 700 + i, .10)
    V.soat(); return V.xong("than_vai")


N_THIT, N_DUOI, BUDGET = 9800, 1000, 18000
XONG = []
if CHI != "vai":
    cao, mun = khoi_thit(); print("  thit cao %d tam giac, %.0fs" % (tris(cao), time.time() - T0)); to_thit(cao, mun); duoi = khoi_duoi(); M = vat_lieu_thit(); cao.data.materials.append(M); duoi.data.materials.append(M); print("  duoi %d; to xong %.0fs" % (tris(duoi), time.time() - T0))
    if "--cao" not in sys.argv:
        thit = ha_thit(cao, duoi); print("  ha xong %.0fs" % (time.time() - T0))
        if not NH: bake(thit, [cao, duoi], "than_thit", 2048, .028, 16)
        else: thit.data.materials.append(bpy.data.materials.new("MB_tam"))
        trong_so_thit(thit); XONG.append(thit); cao.hide_render = duoi.hide_render = not NH; thit.hide_render = NH
    if CHI == "thit":
        ghost(skip=("body", "tail", "cloth", "shield", "head", "arm")); V4 = [("side", (.6, -.2, 1.85), 1.7, (1, -.35, .02)), ("low", (0, 0, 1.6), 2.4), ("side", (0, .5, 1.5), 2.6, (1, .5, -.05)), ("front", (0, 0, 1.8), 2.4)]; chup("than_t" if NH else "than_t_nuong", V4, 760)
        if NH and "--cao" not in sys.argv: cao.hide_render = duoi.hide_render = True; thit.hide_render = False; chup("than_t_thap", V4, 760)

if CHI == "vai" and os.path.exists(os.path.join(PARTS, "than.blend")): XONG = [o for o in load_part("than") if o.name.startswith("than_thit")]          # thu vai voi than da nuong lan truoc
if CHI != "thit":
    ve_vai(); print("  ve vai xong %.0fs" % (time.time() - T0)); vai = khoi_vai(b_thit()); vai.data.materials.append(game_material("than_vai", True, True)); XONG.append(vai); print("  vai %d tam giac, %.0fs" % (tris(vai), time.time() - T0))
    if "--anh" in sys.argv: ghost(skip=("tail", "cloth", "shield", "head", "body")); chup("than_v", [("front",), ("side",), ("rear",), ("tq2",)], 800); chup("than_v2", [("front", (-.5, -.9, 1.2), 1.7, (-.3, -1, .05)), ("front", (.5, -.9, 1.45), 1.0, (.2, -1, .02)), ("rear", (0, 1, 1.4), 1.6, (.25, 1, .05)), ("side", (.6, -.1, 1.8), 1.9, (1, -.25, .05)), ("right", (-.8, 0, 1.7), 2.0, (-1, -.2, .02)), ("tqr",)], 800)
for o in XONG: deform(o, lambda P, N: moi(P))
for o in bpy.context.scene.objects: o.hide_render = o not in XONG and o.type == "MESH"
if "--xem" in sys.argv: ghost(skip=("body", "tail", "cloth")); chup("_than", [("the",)], 1000, 1); chup("_than2", [("tq2",), ("low",), ("rear",), ("side",)], 700)
if not CHI: finish("than", XONG, BUDGET)
