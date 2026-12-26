"""San da tron cham khac truoc tuong (An Dai): mat san phu noi, go tron, vanh khung da, thanh da ben ngoai.
Toa do cuc bo: goc o tam san, don vi met. Moi ban do cao tinh bang met."""
from zones.garden import *

AN = 2048                      # canh anh
HW = 5.2                       # nua be rong vung mat san tren anh
PF = 2 * HW / AN               # met / diem anh cua mat san
RF = 5.15                      # mep ngoai mat san cham
ZF = DZ - .028                 # cao do trung binh mat san
CR = (1.42, 2.70, 4.06)        # ba vong tron chinh
OCT = math.pi / 8              # goc dinh dau tien cua bat giac (canh phang quay ve loi vao)


# ================================================================== cong cu anh
def nz(g, beta, lo=1, hi=1e9):
    """Noise lap lai duoc AN x AN, 0..1 (sinh thang trong mien tan so; noise muot chi can tan so thap)."""
    m = 340 if beta >= 1.3 else AN // 2 - 1
    f = np.arange(-m, m + 1)
    r = np.hypot(f[:, None], np.arange(m + 1)[None])
    k = np.where((r >= lo) & (r <= hi), np.maximum(r, 1) ** -beta, 0).astype(np.float32)
    F = np.zeros((AN, AN // 2 + 1), np.complex64)
    F[f, :m + 1] = k * (g.standard_normal(k.shape, np.float32) + 1j * g.standard_normal(k.shape, np.float32))
    x = np.fft.irfft2(F, s=(AN, AN))
    a, b = np.percentile(x[::7, ::7], (1, 99))
    return np.clip((x - a) / (b - a), 0, 1).astype(np.float32)


def blur(x, s):
    f, fr = np.fft.fftfreq(x.shape[0])[:, None], np.fft.rfftfreq(x.shape[1])[None]
    return np.fft.irfft2(np.fft.rfft2(x) * np.exp(-2 * (math.pi * s) ** 2 * (f * f + fr * fr)).astype(np.float32), s=x.shape).astype(np.float32)


def st(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t[..., None]


DOME = lambda k: np.clip(1 - k * k, 0, 1) ** .8
FLANK = lambda k: np.clip(1 - ((k - 1.45) / .75) ** 2, 0, 1)
CONE = lambda k: np.clip(1 - k, 0, 1)
BAND = lambda k: .45 * np.clip((1 - k) * 7, 0, 1) + .55 * np.exp(-((k - .78) / .15) ** 2)          # dai phang hai mep go
LIP = lambda k: np.exp(-((k - 1.14) / .11) ** 2)


def warp(A, wx, wy):
    """Lay A tai (x + wx, y + wy), noi suy song tuyen."""
    n, m = A.shape
    x, y = np.clip(np.arange(m)[None] + wx, 0, m - 1.01), np.clip(np.arange(n)[:, None] + wy, 0, n - 1.01)
    i, j = x.astype(np.int32), y.astype(np.int32)
    u, v = (x - i).astype(np.float32), (y - j).astype(np.float32)
    k, A = j * m + i, A.ravel()
    return (A[k] * (1 - u) + A[k + 1] * u) * (1 - v) + (A[k + m] * (1 - u) + A[k + m + 1] * u) * v


def stroke(A, P, w, a, prof=DOME, ext=1.0):
    """Ve net P (diem anh) len A theo kieu lay max. w: nua be rong, a: bien do (tung diem)."""
    n, (hh, ww) = len(P), A.shape
    w, a = np.broadcast_to(w, n), np.broadcast_to(a, n)
    for i in range(n - 1):
        (ax, ay), (bx, by) = P[i], P[i + 1]
        p = ext * max(w[i], w[i + 1]) + 1
        x0, x1, y0, y1 = max(0, int(min(ax, bx) - p)), min(ww, int(max(ax, bx) + p) + 2), max(0, int(min(ay, by) - p)), min(hh, int(max(ay, by) + p) + 2)
        if x0 >= x1 or y0 >= y1: continue
        X, Y = np.arange(x0, x1, dtype=np.float32)[None] - ax, np.arange(y0, y1, dtype=np.float32)[:, None] - ay
        ux, uy = bx - ax, by - ay
        t = np.clip((X * ux + Y * uy) / max(ux * ux + uy * uy, 1e-6), 0, 1)
        d = np.hypot(X - t * ux, Y - t * uy)
        v = (a[i] + (a[i + 1] - a[i]) * t) * prof(d / np.maximum(w[i] + (w[i + 1] - w[i]) * t, .3))
        W = A[y0:y1, x0:x1]
        np.maximum(W, v, out=W)


def pbr(name, col, h, px, k=1.0, rough=.82):
    """Vat lieu tu anh mau (0..1 sRGB) + ban do cao (met), px: met / diem anh."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")

    def img(nm, arr, data):
        im = bpy.data.images.new(nm, AN, AN, alpha=False)
        if data: im.colorspace_settings.name = "Non-Color"
        a = np.ones((AN, AN, 4), np.float32)
        a[..., :3] = np.clip(arr, 0, 1)
        im.pixels.foreach_set(a.ravel())
        im.filepath_raw, im.file_format = os.path.join(TEX, nm + ".png"), "PNG"
        im.save(); im.pack()
        t = nt.nodes.new("ShaderNodeTexImage")
        t.image = im
        return t
    nt.links.new(img(name + "_color", col, False).outputs[0], p.inputs["Base Color"])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(img(name + "_normal", normal_map(h, k / (2 * px)), True).outputs[0], nm.inputs["Color"])
    nt.links.new(nm.outputs[0], p.inputs["Normal"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = rough, .35
    return m


# ================================================================== hoa van mat san
def pol(r, a):
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def smooth_table(g, n, amp, k=2):
    """Bang so ngau nhien khep kin, lam min k lan."""
    t = g.normal(0, 1, n)
    for _ in range(k): t = (np.roll(t, 1) + 2 * t + np.roll(t, -1)) / 4
    return t / t.std() * amp


def slabs(g):
    """Chia mat san thanh phien lon theo vong tron va tia. -> (vet nut [(P, nua rong, sau)], ban do cao do phien)."""
    B_ = [0, CR[0] + .14, CR[1] + .15, CR[2] + .13, 9]
    num, A2 = (2, 5, 8, 11), np.linspace(0, math.tau, 361)
    jr = [None] + [smooth_table(g, 360, .013, 1) + smooth_table(g, 360, .012, 6) for _ in range(3)] + [None]
    ring = lambda k, a: B_[k] + np.interp(a % math.tau, A2, np.append(jr[k], jr[k][0]))
    sec, rs = [], np.arange(0, 5.6, .07)
    for k, n in enumerate(num):
        a0 = g.random() * 6.28
        for j in range(n):
            walk = np.cumsum(g.normal(0, .020, len(rs)))
            walk = walk - walk[int((B_[k] + .5) / .07)] + g.normal(0, .010, len(rs))
            sec.append((k, (a0 + (j + g.uniform(-.24, .24)) * math.tau / n) % math.tau, g.normal(0, .16), walk))
    bang = lambda s, r: s[1] + (s[2] * (r - B_[s[0]]) + np.interp(r, rs, s[3])) / np.maximum(r, .35)
    # nhan phien cho tung diem anh
    c = (np.arange(AN, dtype=np.float32) + .5) * PF - HW
    X, Y = np.meshgrid(c, c)
    r, a = np.hypot(X, Y), np.arctan2(Y, X) % math.tau
    lab, base = np.zeros((AN, AN), np.int32), 0
    kr = sum((r > ring(k, a)).astype(np.int32) for k in (1, 2, 3))
    for k, n in enumerate(num):
        m = kr == k
        rel = np.stack([(a[m] - bang(s, r[m])) % math.tau for s in sec if s[0] == k])
        lab[m] = base + np.argmin(rel, 0)
        base += n
    # gop phien ke nhau: khong nut giua hai phien cung nhom
    grp = list(range(base))

    def root(i):
        while grp[i] != i: i = grp[i]
        return i
    at_ = lambda x, y: lab[min(AN - 1, max(0, int((y + HW) / PF))), min(AN - 1, max(0, int((x + HW) / PF)))]
    cr = []
    for s in sec:                       # nut toa tia
        k = s[0]
        rr = np.arange(max(.36, B_[k]), min(B_[k + 1], RF + .05) + .04, .075)
        cr.append(pol(rr, bang(s, rr)))
    for k in (1, 2, 3):                 # nut theo vong tron, cat tai cho gap tia
        cut = sorted([bang(s, np.array([B_[k]]))[0] % math.tau for s in sec if s[0] in (k - 1, k)])
        for a0, a1 in zip(cut, cut[1:] + [cut[0] + math.tau]):
            aa = np.linspace(a0, a1, max(2, int((a1 - a0) * B_[k] / .075)))
            cr.append(pol(ring(k, aa), aa))
    sides = []
    for P in cr:
        m = len(P) // 2
        d = P[min(m + 1, len(P) - 1)] - P[max(0, m - 1)]
        n_ = np.array([-d[1], d[0]]) / max(1e-6, np.hypot(*d)) * .06
        sides.append((at_(*(P[m] + n_)), at_(*(P[m] - n_))))
    for i, j in sides:
        if g.random() < .36: grp[root(i)] = root(j)
    off = [(g.uniform(-.0105, .0105), g.normal(0, .0036), g.normal(0, .0036)) for i in range(base)]
    G_ = np.array([off[root(i)] for i in range(base)], np.float32)[lab]
    out = []
    for P, (i, j) in zip(cr, sides):
        n, same = len(P), root(i) == root(j)
        if same and g.random() < .55: continue
        x = np.arange(0, n + 6, 4)
        out.append((P, np.interp(np.arange(n), x, g.uniform(.006, .023, len(x))) * (.38 if same else 1), .012 if same else .036))
    for a, r0, L, tw in ((-1.75, 1.8, 2.3, .5), (.35, .9, 2.6, -.7), (2.5, 2.2, 2.2, .8), (-2.75, 3.1, 1.6, 1.2), (-.62, 3.0, 1.9, -.9), (1.35, 2.9, 1.7, .6)):   # nut dai cat ngang
        p, d, P = np.array([r0 * math.cos(a), r0 * math.sin(a)]), a + tw, []
        for _ in range(int(L / .08)):
            P.append(p); d += g.normal(0, .17) + (a + tw - d) * .12
            p = p + .08 * np.array([math.cos(d), math.sin(d)])
        P = np.array(P)
        out.append((P, .012 * np.sin(np.linspace(.15, math.pi, len(P))) ** .5 + .002, .029))
    return out, G_[..., 0] + G_[..., 1] * X + G_[..., 2] * Y


def art(R):
    """Net cham noi: [(P met, nua rong, bien do, hang)]. hang 3: dai phang hai go, 2: co luoi that, 1: chi tren anh."""
    S = []
    line = lambda P, w, a, k=1: S.append((np.asarray(P, float), w, a, k))
    circ = lambda r, w, a, k=2: line(pol(r + .006 * np.sin(np.linspace(0, 1, 241) * 44 + r * 9), np.linspace(0, math.tau, 241)), w, a, k)
    for r in CR:                          # vong tron: hai go song song
        circ(r, .088, .0140, 3)
    circ(5.03, .030, .010); circ(.62, .018, .009, 1)
    V = lambda r, k: pol(r, OCT + k * math.pi / 4)
    seg = lambda p, q, n=8: np.linspace(p, q, n)
    s = .17                               # o vuong tam + bat giac nho
    line(np.array([(-s, -s), (s, -s), (s, s), (-s, s), (-s, -s)]) * 1.38, .026, .014, 2)
    for r, w, a in ((.44, .022, .012), (.92, .024, .012), (1.02, .016, .008)):
        for k in range(8): line(seg(V(r, k), V(r, k + 1), 5), w, a, 2 if r < 1 else 1)
    # bat giac lon da vo: tung canh co doan mat, co canh bi xe dich
    brk = {0: [(0, 1)], 1: [(0, .34), (.62, 1)], 2: [(0, 1)], 3: [(.10, 1)], 4: [(0, .52)], 5: [(0, 1)], 6: [(0, .42), (.55, 1)], 7: [(.24, 1)]}
    mv = {1: (.05, .03), 4: (.07, -.05), 6: (-.03, .035)}
    for k in range(8):
        for t0, t1 in brk[k]:
            for r, w, a in ((2.42, .080, .0200),):
                p, q = V(r, k), V(r, k + 1)
                P = seg(p + (q - p) * t0, p + (q - p) * t1, 9)
                dr, tw = mv.get(k, (0, 0))
                m = P.mean(0); d = P - m; ra = OCT + (k + .5) * math.pi / 4
                P = m + d @ np.array([[math.cos(tw), math.sin(tw)], [-math.sin(tw), math.cos(tw)]]) + dr * np.array([math.cos(ra), math.sin(ra)])
                line(P, w, a, 3)
    for k in range(8):                    # tam tia hinh thoi dai tu bat giac nho toi dinh bat giac lon
        a = OCT + k * math.pi / 4
        e, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
        for sg in (-1, 1):
            line([e * r + n * sg * o for r, o in ((.95, .015), (1.25, .055), (1.6, .085), (1.95, .06), (2.33, .008))], .024, .017, 2)
        line([e * 1.02, e * 1.6, e * 2.25], .012, .006, 1)
    # --- re cay moc tu dinh bat giac ra ngoai; o chiem cho 1.6 cm
    q_ = .016
    M_ = int(2 * HW / q_)
    occ, occ2, K_ = np.zeros((M_, M_), bool), np.zeros((M_, M_), bool), np.arange(M_) * q_ - HW     # cam di qua / cam gieo net moi

    def stamp(P, d, o=None):
        for x, y in P:
            i0, j0, k = int((x + HW) / q_), int((y + HW) / q_), int(d / q_) + 1
            a, b_, c, e = max(0, j0 - k), min(M_, j0 + k + 1), max(0, i0 - k), min(M_, i0 + k + 1)
            if a < b_ and c < e: (occ if o is None else o)[a:b_, c:e] |= (K_[c:e][None] - x) ** 2 + (K_[a:b_][:, None] - y) ** 2 < d * d
    busy = lambda x, y, o=occ: o[min(M_ - 1, max(0, int((y + HW) / q_))), min(M_ - 1, max(0, int((x + HW) / q_)))]
    vort = [(3.36 * math.cos(a), 3.36 * math.sin(a), sg, .46) for a, sg in [(OCT + (k + .5) * math.pi / 4 + R.uniform(-.14, .14), 1 if k % 2 else -1) for k in range(8)] if R.random() < .85]
    vort += [(r * math.cos(a), r * math.sin(a), sg, .34) for r, a, sg in ((4.58, -2.55, 1), (4.55, -.95, -1), (4.6, .55, 1), (4.6, 2.05, -1), (4.55, 3.0, 1), (1.98, -1.55, 1), (1.98, .8, -1), (2.0, 2.4, 1))]

    def field(x, y):
        """Huong chay: tia toa + xoay quanh tam + xoay cuc bo + noise."""
        r = math.hypot(x, y) + 1e-6
        ex, ey = x / r, y / r
        n1, n2 = noise.noise(V3((x * .55, y * .55, 3.3))), noise.noise(V3((x * 1.7, y * 1.7, 9.1)))
        if r < CR[0]: a, b_ = .30 * math.sin(4 * math.atan2(y, x)), 1
        elif r < CR[1]: a, b_ = .8, 1.1 * math.sin((r - 1.4) * 4.5) + 1.4 * n1
        elif r < CR[2]: a, b_ = .50, 1.0 + 1.4 * n1
        else: a, b_ = .62, -1.0 + 2.2 * n1
        b_ += n2 * .8
        vx, vy = ex * a - ey * b_, ey * a + ex * b_
        l = math.hypot(vx, vy); vx, vy = vx / l, vy / l
        for cx, cy, sg, s_ in vort:
            dx, dy = x - cx, y - cy
            d = math.hypot(dx, dy)
            if d < s_ * 2.2:
                k = math.exp(-(d / s_) ** 4) * 3
                vx += k * (-dy * sg + dx * .22) / (d + .02); vy += k * (dx * sg + dy * .22) / (d + .02)
        l = math.hypot(vx, vy) + 1e-6
        return vx / l, vy / l
    roots = []

    def grow(p, d, L, w, lv, curl):
        P, dl = [p], .055
        for i in range(int(L / dl)):
            fx, fy = field(*p)
            if fx * math.cos(d) + fy * math.sin(d) < 0 and lv: fx, fy = -fx, -fy
            d += .20 * math.sin(math.atan2(fy, fx) - d) + R.gauss(0, .10) + curl * (i * dl / L) ** 2
            p = (p[0] + dl * math.cos(d), p[1] + dl * math.sin(d))
            if math.hypot(*p) > 4.96 or (i > 3 and busy(*p) and (lv or abs(math.hypot(*p) - CR[2]) > .16)): break
            P.append(p)
        if len(P) < 5: return
        P = np.array(P); n = len(P)
        roots.append((P, np.linspace(w, w * .42, n), np.linspace(.015, .009, n) * (1 if lv < 2 else .8), 2 if lv < 2 else 1))
        stamp(P[:-2], w * 1.5 + .012)
        if lv < 2:
            for j, i in enumerate(range(4, n - 3, 5 if lv else 6)):
                sg = 1 if (j + lv) % 2 else -1
                e = P[i + 1] - P[i]
                a, o = math.atan2(e[1], e[0]) + sg * R.uniform(.6, 1.0), w * 1.5 + .05
                grow((P[i][0] + o * math.cos(a), P[i][1] + o * math.sin(a)), a, L * R.uniform(.28, .5), w * .66, lv + 1, sg * R.uniform(-.1, .5))
    for r in CR:                                          # chua cho cho hoa van chinh
        stamp(pol(r, np.linspace(0, math.tau, int(r * 105))), .085)
    for P, w, a, k in list(S):
        if len(P) < 40: stamp(resample(P, .03)[0], .034)
    for k in range(8):
        a = OCT + k * math.pi / 4 + R.uniform(-.04, .04)
        grow((2.83 * math.cos(a), 2.83 * math.sin(a)), a, 2.3, .044, 0, R.choice((-.12, .12)))
    for k in range(17):
        a = (k + R.uniform(-.3, .3)) * math.tau / 17
        grow((4.19 * math.cos(a), 4.19 * math.sin(a)), a, .95, .033, 1, R.uniform(-.2, .2))
    S += roots
    occ2 |= occ
    for i in range(9000):                                 # net nhe lap cho trong, cach deu theo truong
        r, a = math.sqrt(R.random()) * 4.98, R.random() * math.tau
        x, y = r * math.cos(a), r * math.sin(a)
        if r < .66 or busy(x, y, occ2): continue
        gap = .050 + .095 * ss(-.35, .45, noise.noise(V3((x * .8, y * .8, 21))))
        hf, L = [], R.uniform(1.0, 3.4)
        for sg in (1, -1):
            p, P = (x, y), []
            for _ in range(int(L / 2 / .03)):
                fx, fy = field(*p)
                p = (p[0] + sg * fx * .03, p[1] + sg * fy * .03)
                if not .68 < math.hypot(*p) < 4.97 or busy(*p): break
                P.append(p)
            hf.append(P)
        P = np.array(hf[1][::-1] + hf[0]); n = len(P)
        if n < 17: continue
        w, t = .011 + .017 * R.random() ** 1.3, np.sin(np.linspace(.12, math.pi - .12, n)) ** .6
        t = t * (.75 + .35 * np.sin(np.arange(n) * R.uniform(.12, .35) + R.random() * 6))
        S.append((P[::2], (w * t + .002)[::2], ((.0070 + .0090 * R.random()) * t)[::2], 2 if w > .020 and n > 24 else 1))
        stamp(P, gap + w, occ2); stamp(P, .32 * gap + w)
    return S


def floor_maps():
    """-> (vat lieu, ban do cao met, net noi, vet nut). Net va vet nut tra ve da duoc uon theo anh."""
    g, R = np.random.default_rng(83), random.Random(83)
    S, (cr, slab_) = art(R), slabs(g)
    px = lambda P: (P + HW) / PF
    c = (np.arange(AN, dtype=np.float32) + .5) * PF - HW
    X, Y = np.meshgrid(c, c)
    r = np.hypot(X, Y)
    wide, mid, fin_, grit = nz(g, 1.9, 2), nz(g, 1.4, 12), nz(g, 1.0, 70), nz(g, .55, 260)
    W1 = [(nz(g, 1.6, 7) - .5) * 16 for _ in range(2)]                    # uon muot cho vet nut (diem anh)
    wx, wy = (w + (nz(g, 1.25, 40, 170) - .5) * 3.2 for w in W1)           # them gon nho cho net cham

    def bend(P, wx=wx, wy=wy):
        P, _ = resample(P, .05)
        i = np.clip(px(P).astype(int), 0, AN - 1)
        return P - np.stack([wx[i[:, 1], i[:, 0]], wy[i[:, 1], i[:, 0]]], -1) * PF
    wear = st(.12, .52, nz(g, 1.8, 3)) * (1 - .45 * np.exp(-(X / .55) ** 2) * (Y < 1))             # loi di mon hon
    up, dn, crk, chip, near = (np.zeros((AN, AN), np.float32) for _ in range(5))
    for P, w, a, k in S:
        stroke(up, px(P), np.asarray(w) / PF, a, BAND if k == 3 else DOME)
        stroke(dn, px(P), np.asarray(w) / PF, np.asarray(a) * .38, LIP if k == 3 else FLANK, 1.5 if k == 3 else 2.2)
    rel = warp(up - dn * (up < .002), wx, wy) * (.40 + .80 * wear) * (.80 + .45 * mid)
    cap = .0085 + .0100 * wear
    rel = blur(np.where(rel > 0, cap * np.tanh(rel / cap), rel), 1.1)
    for P, w, d in cr:
        stroke(crk, px(P), (w + .003) / PF, d, lambda k: np.clip(1.35 - k * 1.35, 0, 1))
        stroke(chip, px(P), (w * 2.2 + .016) / PF, d / .036, CONE)
        stroke(near, px(P), .16 / PF, d / .036, CONE)
    crk, chip, near, slab_ = (warp(a, *W1) for a in (crk, chip, near, slab_))
    ed_ = np.maximum(abs(X), abs(Y)) - .161 + (mid - .5) * .016 + (fin_ - .5) * .006       # o vuong tam: mep me, day dong dat
    socket = st(.011, -.011, ed_) * .052 - st(-.02, -.15, ed_) * .010
    pit = st(.80, .97, nz(g, 1.0, 45, 400)) * .0042 + st(.72, .92, mid) * .003
    crk = crk * (.75 + .5 * fin_)
    h = slab_ + rel * (1 - st(.3, 1, chip)) - crk - chip * (.0045 + .011 * st(.45, .75, mid)) - socket - pit
    h += (wide - .5) * .016 + (mid - .5) * .0065 + (fin_ - .5) * .0034 + (grit - .5) * .0013 - .020 * st(RF - .10, RF - .01, r)
    # --- mau: ran vet toi, song mon sang, loang va reu
    cav, cav2 = blur(h, 5) - h, blur(h, 14) - h
    t = np.clip(.42 * wide + .30 * mid + .28 * fin_, 0, 1)
    col = mix(np.array((.232, .262, .284)), np.array((.425, .464, .490)), st(.15, .85, t)).astype(np.float32)
    col *= (1 - .30 * st(.48, .78, nz(g, 1.6, 5)))[..., None] * (.88 + .24 * grit)[..., None]
    col *= (1 - .34 * st(.15, .75, blur(np.abs(rel) + crk * .5, 16) / .006) * st(.25, .75, nz(g, 1.4, 10)))[..., None]      # ban dong quanh cho cham
    col = mix(col, np.array((.500, .542, .566)), .50 * st(.0012, .0060, -cav) * (.35 + .65 * fin_))
    dirt = np.clip(st(.0008, .0062, cav) * .62 + st(.0015, .0100, cav2) * .55, 0, .92)
    col = mix(col, np.array((.055, .064, .068)), dirt)
    col = mix(col, np.array((.030, .036, .040)), st(.006, .022, crk))
    col = mix(col, mix(np.array((.030, .036, .038)), np.array((.170, .178, .160)), st(.02, .15, -ed_) * (.3 + .7 * fin_)), st(.012, .030, socket))
    damp = st(.35, .70, nz(g, 1.6, 5)) * st(.15, .85, near + .25 * mid)
    col = mix(col, np.array((.115, .130, .136)), .66 * damp)
    ang = np.arctan2(Y, X)
    side_ = np.exp(-((ang - .75) / .75) ** 2) + .8 * np.exp(-((abs(ang) - 2.7) / .45) ** 2)
    ms = st(.60, .90, nz(g, 1.5, 5) * .62 + .28 * fin_ + .24 * st(2.9, 5.1, r) * side_ + .12 * dirt - .06) * (.35 + .65 * fin_)
    col = mix(col, mix(np.array((.150, .150, .070)), np.array((.330, .290, .120)), fin_), .62 * ms)
    fit = lambda w, P: np.interp(np.linspace(0, 1, len(P)), np.linspace(0, 1, np.size(w)), np.ravel(w))
    S = [(Q, fit(w, Q), a, k) for Q, w, a, k in ((bend(P), w, a, k) for P, w, a, k in S if k > 1)]
    cr = [(Q, fit(w, Q), d) for Q, w, d in ((bend(P, *W1), w, d) for P, w, d in cr)]
    return add("ARENAFLOOR", pbr("ArenaFloor", col * (1.24, 1.18, 1.17), h, PF, 1.9)), h, S, cr


# ================================================================== luoi
class K:
    """Gom luoi, moi dinh co UV va phap tuyen rieng."""
    def __init__(self):
        self.v, self.f, self.uv, self.n = [], [], [], []

    def add(self, P, F, uv, nr):
        c = len(self.v)
        self.f += [tuple(i + c for i in f) for f in F]
        self.v += [tuple(map(float, p)) for p in P]; self.uv += [tuple(map(float, p)) for p in uv]; self.n += [tuple(map(float, p)) for p in nr]

    def finish(self, name, mat):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        me.materials.append(M[mat])
        idx = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", idx)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.array(self.uv, np.float32)[idx].ravel())
        me.polygons.foreach_set("use_smooth", [True] * len(self.f))
        me.update()
        me.normals_split_custom_set([self.n[i] for i in idx])
        return place(name, me, "Garden", (*DISC, 0))


def cdt(pts, edges, ok):
    """Tam giac hoa co canh rang buoc. -> (diem n x 2, tam giac nguoc kim dong ho)."""
    from mathutils.geometry import delaunay_2d_cdt
    v, _, f, *_ = delaunay_2d_cdt([Vector((float(x), float(y))) for x, y in pts], edges, [], 0, 1e-4)
    v, F = np.array([(p.x, p.y) for p in v]), []
    for t in f:
        a, b_, c = v[list(t)]
        s = (b_[0] - a[0]) * (c[1] - a[1]) - (b_[1] - a[1]) * (c[0] - a[0])
        if abs(s) > 1e-7 and ok((a + b_ + c) / 3): F.append(tuple(t) if s > 0 else tuple(t)[::-1])
    return v, F


def resample(P, step):
    P = np.asarray(P, float)
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    u = np.linspace(0, d[-1], max(2, int(round(d[-1] / step)) + 1))
    return np.stack([np.interp(u, d, P[:, i]) for i in (0, 1)], -1), u / max(d[-1], 1e-6)


def ribs(lines, pts, ed, inside, cell=.03):
    """Them diem + canh cho luoi: net giua va hai chan net [(P, nua rong, buoc, buoc canh chan)]; bo diem qua day."""
    seen = {(int(p[0] // cell), int(p[1] // cell)) for p in pts}
    for P, w, step, both in lines:
        Q, u = resample(P, step)
        wq = np.interp(u, np.linspace(0, 1, len(P)), np.broadcast_to(w, len(P)))
        d = np.gradient(Q, axis=0)
        n = np.stack([-d[:, 1], d[:, 0]], -1) / np.maximum(np.hypot(*d.T), 1e-6)[:, None]
        for i, s in enumerate((0, 1, -1)):
            last = None
            for p in Q + n * (s * wq)[:, None]:
                k = (int(p[0] // cell), int(p[1] // cell))
                if not inside(p) or (k in seen and not both): last = None; continue
                seen.add(k); pts.append(p)
                if last is not None and (i == 0 or both): ed.append((last, len(pts) - 1))
                last = len(pts) - 1
    return seen


def floor_mesh(mat, h, S, cr):
    hb = blur(h, .9)
    pts = list(pol(RF, np.linspace(0, math.tau, 121)[:-1]))
    ed = [(i, (i + 1) % 120) for i in range(120)]
    L = [(P, w + .010, .085, True) for P, w, d in cr if d > .02]
    L.append((np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]) * .161, .013, .054, True))
    L += [(P, np.asarray(w) * 1.12, .16 if k == 3 else .10, False) for P, w, a, k in S]
    seen, R = ribs(L, pts, ed, lambda p: np.hypot(*p) < RF - .02), random.Random(4)
    for i in range(-32, 33):                # diem lap
        for j in range(-32, 33):
            p = np.array([i * .16 + R.uniform(-.05, .05), j * .16 + R.uniform(-.05, .05)])
            k = (int(p[0] // .03), int(p[1] // .03))
            if np.hypot(*p) < RF - .08 and not any((k[0] + a, k[1] + b_) in seen for a in (-1, 0, 1) for b_ in (-1, 0, 1)): pts.append(p)
    v, F = cdt(pts, ed, lambda c: np.hypot(*c) < RF)
    ix = np.clip(((v + HW) / PF).astype(int), 0, AN - 1)
    q = K()
    q.add(np.column_stack([v, hb[ix[:, 1], ix[:, 0]] + ZF]), F, v / (2 * HW) + .5, [(0, 0, 1)] * len(v))
    return q.finish("GardenArenaFloor", mat)


# ================================================================== vanh khung da
R0, R1, R2, R3 = 5.447, 5.595, 6.41, 6.62      # vien trong, long khung, vien ngoai
RM, LP, DP, PM = 5.985, 3.14, .785, 1024 / 3.14        # ban kinh giua khung, dai / rong mot o anh, diem anh / met
# goc hai dau tung khung (do), khe ho truoc khung (do), nhich ra ngoai, cao do, nghieng doc, nghieng ngang (do)
PANELS = [(-103, -72, 1.25, .012, .004, .25, -.2), (-72, -44, .25, .0, -.002, -.2, .1), (-44, -14, .95, .035, -.012, .5, -1.0), (-14, 17, .2, .0, .0, .0, .0),
          (17, 47, .2, .008, -.004, -.35, .2), (47, 76, 1.1, .03, -.020, .5, .5), (76, 106, .3, .0, .0, .0, .0), (106, 137, .2, .006, .002, .2, .0),
          (137, 167, .85, .02, -.016, -.7, -.6), (167, 197, .2, .0, .0, .0, .0), (197, 227, .3, .01, -.003, .2, .2), (227, 257, .5, .045, -.022, -.75, -1.3)]


def rinceau(R, x0, x1):
    """Day re cuon chu S, moi nua song om mot cuon xoan co la: [(P, w, a, hang)]."""
    S, n = [], max(1, round((x1 - x0) / .52))
    hw, mir = (x1 - x0) / n, R.choice((-1, 1))
    C = lambda *p: np.array(p, float)

    def leaf_(p, d, L, w, curl):
        P = [p]
        for i in range(6):
            P.append(P[-1] + L / 6 * np.array([math.cos(d), math.sin(d)])); d += curl / 6
        P = np.array(P)
        if P[:, 1].min() < .025 or P[:, 1].max() > DP - .025 or P[:, 0].min() < .02 or P[:, 0].max() > LP - .02: return
        S.append((P, w * np.sin(math.pi * np.linspace(.12, .97, 7) ** .75) + .003, np.linspace(.024, .015, 7), 1))
        S.append((P[1:6], .0045, -.007, 0))              # gan la
    X = np.arange(x0, x1 + .01, .035)
    S.append((np.stack([X, DP / 2 + mir * .245 * np.sin(math.pi * (X - x0) / hw)], -1), .019, .024, 2))
    for j in range(n):
        sg = mir * (1 if j % 2 == 0 else -1)
        c = C(x0 + (j + .5) * hw, DP / 2 - sg * .055)
        u = np.linspace(0, 1, 30)
        a, r = math.pi - sg * math.tau * 1.7 * u, hw * .5 * .93 * np.exp(-2.35 * u) + .012
        P = c + np.stack([r * np.cos(a), r * np.sin(a) * 1.06], -1)
        S.append((P, np.linspace(.019, .012, 30), np.linspace(.024, .026, 30), 2))
        S.append((np.array([P[-1], P[-1] + .004]), .034, .030, 1))
        for k, v in enumerate((2, 5, 8, 11, 14, 17, 21)):
            if R.random() < .1: continue
            d = P[v + 1] - P[v]; t, o = math.atan2(d[1], d[0]), math.atan2(*(P[v] - c)[::-1])
            out = 1 if k % 3 else -1
            dr = t + math.remainder((o if out > 0 else o + math.pi) - t, math.tau) * .55
            leaf_(P[v] + .012 * C(math.cos(dr), math.sin(dr)), dr, (.155 - .10 * v / 30) * R.uniform(.85, 1.2) * (1 if out > 0 else .6), .028 * R.uniform(.8, 1.2), sg * out * R.uniform(.2, 1.1))
        for f in (.08, .24, .40, .60, .76, .92):         # la phia ngoai than, huong ra vien
            x = x0 + (j + f) * hw
            y = DP / 2 + sg * .245 * math.sin(math.pi * f)
            dr = math.pi / 2 * sg - (f - .5) * 2.1 * sg + R.uniform(-.25, .25)
            leaf_(C(x, y) + .014 * C(math.cos(dr), math.sin(dr)), dr, R.uniform(.09, .17), .027, R.uniform(-.9, .9))
        for f, k in ((0, 1), (0, -1), (.5, -1)):         # la lap goc doi dien
            dr = -sg * math.pi / 2 + k * R.uniform(.25, .75)
            leaf_(C(x0 + (j + f) * hw, DP / 2 - sg * (.10 if f == 0 else .27)), dr, R.uniform(.11, .2), .024, R.uniform(-.8, .8))
    return S


def fill(R, S):
    """Lap cho trong cua khung bang la va mau cuon nho."""
    c = .015
    occ = np.zeros((int(DP / c) + 1, int(LP / c) + 1), bool)
    yy, xx = np.arange(occ.shape[0])[:, None] * c, np.arange(occ.shape[1])[None] * c

    def stamp(P, d):
        for x, y in resample(P, .02)[0]: occ[(xx - x) ** 2 + (yy - y) ** 2 < d * d] = True
    for P, w, a, k in S:
        if k: stamp(P, float(np.max(w)) + .012)
    for _ in range(900):
        x, y, d, cu, L = R.uniform(.03, LP - .03), R.uniform(.03, DP - .03), R.uniform(0, 6.28), R.choice((-1, 1)) * R.uniform(.3, 3.2), R.uniform(.07, .19)
        P = [(x, y)]
        for i in range(7):
            x += L / 7 * math.cos(d); y += L / 7 * math.sin(d); d += cu / 7
            if not (.022 < x < LP - .022 and .022 < y < DP - .022) or occ[int(y / c), int(x / c)]: break
            P.append((x, y))
        if len(P) < 5 or occ[int(P[0][1] / c), int(P[0][0] / c)]: continue
        P, w = np.array(P), R.uniform(.016, .027)
        S.append((P, w * np.sin(math.pi * np.linspace(.15, .95, len(P)) ** .8) + .003, R.uniform(.014, .023), 1))
        stamp(P, w + .010)
    return S


def medal(R, cx):
    """Khoi An bat giac nho giua khung."""
    S, V = [], lambda r, k: np.array([cx, DP / 2]) + pol(r, OCT + k * math.pi / 4)
    gone = R.randrange(8)
    for r, w, a in ((.325, .017, .026), (.262, .012, .018)):
        for k in range(8):
            if k == gone and r > .3: S.append((np.linspace(V(r, k), V(r, k + .35), 3), w, a, 2)); continue
            S.append((np.linspace(V(r, k), V(r, k + 1), 4), w, a, 2 if r > .3 else 1))
    for k in range(8): S.append((np.linspace(V(.095, k), V(.245, k), 4), np.array([.018, .015, .010, .005]), .022, 1))
    q = .05
    S.append((np.array([(cx + x * q, DP / 2 + y * q) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]), .014, .028, 1))
    return S


def ring_maps():
    """Anh thu hai: 12 khung phu dieu (6 hang x 2), dai da mat tren, dai da mat ben. -> (vat lieu, cao do, net tung khung)."""
    g = np.random.default_rng(61)
    up, dn, vein, crk = (np.zeros((AN, AN), np.float32) for _ in range(4))
    wide, mid, fin_, grit = nz(g, 1.9, 2), nz(g, 1.4, 14), nz(g, 1.0, 80), nz(g, .5, 280)
    nets = []
    for i in range(12):
        R = random.Random(300 + i)
        if i in (0, 3, 8, 10):
            c = LP / 2 + R.uniform(-.25, .25)
            S = medal(R, c) + rinceau(R, .06, c - .36) + rinceau(R, c + .36, LP - .06)
        else: S = rinceau(R, .06, LP - .06)
        fill(R, S); nets.append(S)
        y0, x0 = i // 2 * 256, i % 2 * 1024
        sub = lambda A: A[y0:y0 + 256, x0:x0 + 1024]
        for P, w, a, k in S:
            if k == 0: stroke(sub(vein), P * PM, w * PM, -a, DOME); continue
            stroke(sub(up), P * PM, w * PM, a, lambda k: np.clip(1 - k ** 2.6, 0, 1) ** .6)
        for _ in range(R.choice((1, 2, 2, 3))):          # nut ngang khung
            x, P = R.uniform(.2, LP - .2), []
            for t in np.linspace(-.02, DP + .02, 14): P.append((x, t)); x += R.gauss(0, .028)
            stroke(sub(crk), np.array(P) * PM, R.uniform(.004, .009) * PM, 1, CONE)
    Y = np.arange(AN)[:, None] / 256.
    top, side = (Y >= 6) & (Y < 7), Y >= 7
    for i in range(11):                                  # nut nho tren da vien
        x, y, d, P = g.uniform(0, 1950), g.uniform(1545, 2030), g.uniform(0, 6.28), []
        for _ in range(int(g.uniform(4, 12))): P.append((x, y)); d += g.normal(0, .26); x += 13 * math.cos(d); y += 13 * math.sin(d)
        stroke(crk, np.array(P), np.linspace(2.0, .8, len(P)), np.linspace(.75, .3, len(P)), CONE)
    wx, wy = (((nz(g, 1.4, 20) - .5) * 10 + (nz(g, 1.1, 90, 300) - .5) * 2.6) * (Y < 6) for _ in range(2))
    wear = st(.15, .60, nz(g, 1.7, 4))
    broke = st(.80, .87, nz(g, 1.5, 6)) * (Y < 6)
    rel = warp(up - vein * (up > .008), wx, wy) * (.45 + .62 * wear) * (.75 + .45 * mid)
    rel = blur(rel * (1 - broke) + broke * (.008 + .010 * fin_), .7)
    pit = st(.78, .97, nz(g, 1.0, 60, 500)) * .0035
    crk = warp(crk, wx, wy)
    h = rel - crk * .016 - pit + (wide - .5) * .010 * (Y >= 6) + (mid - .5) * (.006 + .007 * (Y >= 6)) + (fin_ - .5) * np.where(Y < 6, .0034, .0013) + (grit - .5) * np.where(Y < 6, .0011, .0008)
    h -= (st(.70, .90, mid) * .006) * (Y >= 6)
    cav, cav2 = blur(h, 5) - h, blur(h, 13) - h
    t = np.clip(.35 * wide + .35 * mid + .30 * fin_, 0, 1)
    col = mix(np.array((.210, .238, .256)), np.array((.385, .420, .440)), st(.15, .85, t)).astype(np.float32) * (.90 + .20 * grit)[..., None]
    deep = st(.012, .003, rel) * (Y < 6)                 # long khung: dat, reu
    soil = mix(np.array((.110, .124, .126)), np.array((.205, .205, .160)), st(.35, .8, .5 * fin_ + .5 * nz(g, 1.4, 9)))
    col = col + (soil - col) * (.62 * deep)[..., None]
    col = mix(col, np.array((.455, .494, .512)), .42 * st(.0012, .006, -cav) * (.3 + .7 * fin_))
    col = mix(col, np.array((.055, .064, .067)), np.clip(st(.0010, .0065, cav) * .66 + st(.002, .010, cav2) * .35, 0, .9))
    col = mix(col, np.array((.030, .036, .040)), st(.15, .7, crk))
    ms = st(.58, .82, .6 * nz(g, 1.5, 6) + .3 * fin_ + .1 * mid) * (.4 + .6 * fin_)
    col = mix(col, mix(np.array((.140, .145, .070)), np.array((.300, .275, .120)), fin_), .55 * ms * (Y < 7))
    low = np.clip(1 - (Y - 7) / .55 + (mid - .5) * .5, 0, 1) * side           # mat ben: toi, chan am
    col = mix(col * np.where(side, .74, 1)[..., None], np.array((.052, .062, .062)), .86 * low)
    return add("ARENARING", pbr("ArenaRing", col * (1.22, 1.15, 1.12), h, 1 / PM, 1.4)), h, nets


def polar(tc, rm):
    """Khung toa do vien mat tren: x nguoc chieu goc, y = ban kinh, h = z."""
    return lambda x, y, h: V3((y * math.cos(tc - x / rm), y * math.sin(tc - x / rm), h))


def facing(tc, rm):
    """Khung toa do vien mat ben: x theo goc, y = z, h = nho ra."""
    return lambda x, y, h: V3(((rm + h) * math.cos(tc + x / rm), (rm + h) * math.sin(tc + x / rm), y))


def rough(R, x0, x1, y0, y1, step=.13, jit=.006, cut=.018, big=.12):
    """Vien da vuong thanh da giac nguoc kim dong ho, goc me, canh sut."""
    c, Q = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], []
    lim = .4 * min(x1 - x0, y1 - y0)
    k = [min(lim, R.uniform(.035, .075) if R.random() < big else R.uniform(.4, 1.3) * cut) for _ in range(4)]
    for i in range(4):
        a, b_ = V3(c[i]), V3(c[(i + 1) % 4])
        L = (b_ - a).length; d = (b_ - a) / L; n = V3((-d.y, d.x))
        s0, s1 = k[i] * R.uniform(.6, 1.4), L - k[(i + 1) % 4] * R.uniform(.6, 1.4)
        m = max(1, round((s1 - s0) / step))
        for j in range(m + 1):
            Q.append(a + d * (s0 + (s1 - s0) * j / m) + n * (abs(R.gauss(0, jit)) + (R.uniform(.010, .026) if 0 < j < m and R.random() < .10 else 0)))
    return Q


def block(q, R, Q, h0, h1, T, cap, side, b=.016, X=None, bump=.003):
    """Vien da me canh: Q da giac trong khung T, h0 day, h1 mat. cap(x, y), side(l, x, y, h) -> uv."""
    n = len(Q)
    N2 = []
    for i in range(n):
        e = (Q[i] - Q[i - 1]).normalized() + (Q[(i + 1) % n] - Q[i]).normalized()
        N2.append(V3((e.y, -e.x)).normalized())
    bs = [b * R.uniform(.55, 1.5) * (2.2 if R.random() < .09 else 1) for _ in range(n)]
    bs = [min(k, .4 * (Q[i] - Q[i - 1]).length, .4 * (Q[(i + 1) % n] - Q[i]).length) for i, k in enumerate(bs)]      # me khong rong hon canh ngan
    rows = [[(p.x, p.y, h0) for p in Q], [(p.x, p.y, h1 - k) for p, k in zip(Q, bs)], [((p - m * k).x, (p - m * k).y, h1 + R.gauss(0, bump)) for p, m, k in zip(Q, N2, bs)]]
    X = X or Matrix()
    X3 = X.to_3x3()

    def nor(p, v):
        o = T(*p)
        e = 1e-3
        return (X3 @ ((T(p[0] + e, p[1], p[2]) - o) * v[0] + (T(p[0], p[1] + e, p[2]) - o) * v[1] + (T(p[0], p[1], p[2] + e) - o) * v[2])).normalized()
    P = [[X @ T(*p) for p in r] for r in rows]
    ls = [0]
    for i in range(n): ls.append(ls[-1] + (Q[(i + 1) % n] - Q[i]).length)
    pts, uv, nr, F = [], [], [], []
    for k, h in ((0, 0), (1, .45)):                      # mat ben
        for i in range(n + 1):
            j = i % n
            pts.append(P[k][j]); uv.append(side(ls[i], *rows[k][j], N2[j])); nr.append(nor(rows[k][j], (N2[j].x, N2[j].y, h)))
    F += [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)]
    c = len(pts)
    for k, h in ((1, .45), (2, 6)):                      # me canh + mat tren
        for j in range(n):
            pts.append(P[k][j]); uv.append(cap(rows[k][j][0], rows[k][j][1])); nr.append(nor(rows[k][j], (N2[j].x, N2[j].y, h)))
    F += [(c + i, c + (i + 1) % n, c + n + (i + 1) % n, c + n + i) for i in range(n)]
    m_ = [sum(p[a] for p in rows[2]) / n for a in range(3)]          # mat tren: quat tu tam, khong gap mep
    F += [(c + n + i, c + n + (i + 1) % n, c + 2 * n) for i in range(n)]
    pts.append(X @ T(*m_)); uv.append(cap(m_[0], m_[1])); nr.append(nor(m_, (0, 0, 1)))
    q.add(pts, F, uv, nr)


VS = lambda z: (1792 + 6 + min(1, max(0, (z + 1.07) / .52)) * .52 * PM) / AN          # cao do that -> toa do dung cua dai mat ben


def cap_uv(R, turn=False, y0=0.):
    u, v = R.random(), (1540 + R.random() * 160) / AN
    return (lambda x, y: (u + (y - y0) * PM / AN, (1664 + x * PM) / AN)) if turn else (lambda x, y: (u + x * PM / AN, v + (y - y0) * PM / AN))


def side_uv(R):
    u = R.random()
    return lambda l, x, y, h, m: (u + l * PM / AN, VS(h))


def moulding(q, R, prof, t0, t1, dr, dz):
    """Doan go cong quet theo cung tron; prof: (ban kinh, cao do so voi DZ)."""
    n, m = max(2, round((t1 - t0) * 5.3 / .21)), len(prof)
    s, u, P, uv, nr = R.random() * 99, R.random(), [], [], []
    v0 = (1545 + R.random() * 180) / AN
    for i in range(n + 1):
        t = t0 + (t1 - t0) * i / n
        e = V3((math.cos(t), math.sin(t), 0))
        w = [noise.noise(V3((t * 9, k * .7, s))) * .006 - max(0, noise.noise(V3((t * 14, 3 + k * .3, s))) - .28) * .05 for k in range(m)]
        for k, (r, z) in enumerate(prof):
            P.append(e * (r + dr) + V3((0, 0, DZ + z + dz + (w[k] if 0 < k < m - 1 else 0))))
            a, b_ = prof[max(0, k - 1)], prof[min(m - 1, k + 1)]
            d = V3((-(b_[1] - a[1]), b_[0] - a[0])).normalized()
            nr.append(e * d.x + V3((0, 0, d.y))); uv.append((u - (t - t0) * 5.3 * PM / AN, v0 + (r - prof[0][0]) * PM / AN + (0 if 0 < k < m - 1 else .012 * (1 if k else -1))))
    F = [(i * m + k, i * m + k + 1, (i + 1) * m + k + 1, (i + 1) * m + k) for i in range(n) for k in range(m - 1)]
    q.add(P, F, uv, nr)
    for i, s_ in ((0, 1), (n, -1)):
        Q, t = P[i * m:i * m + m], t0 + (t1 - t0) * i / n
        q.add(Q, [tuple(range(m))[::s_]], [(u + k * .004, VS(-.75)) for k in range(m)], [(math.sin(t) * s_, -math.cos(t) * s_, 0)] * m)


def ring_mesh(mat, h, nets):
    q, R, D = K(), random.Random(16), math.radians
    n, z, e = 72, K(), [pol(1, k * math.tau / 72) for k in range(72)]           # nen den duoi moi khe
    F_ = [(6.36, -1.5), (6.36, DZ - .16), (5.462, DZ - .16), (5.446, DZ - .058), (5.160, DZ - .058), (5.125, DZ - .12), (4.9, DZ - .12)]
    for i, (a, b_) in enumerate(zip(F_, F_[1:])):
        na, nb = (1, 0) if i == 0 else (0, 1)
        z.add([(*(p * r_), h_) for r_, h_ in (a, b_) for p in e], [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)], [(0, 0)] * 2 * n, [(*(p * na), nb) for p in e] * 2)
    z.finish("GardenArenaBase", VOID)
    # --- hai go tron
    for prof in ([(5.176, -.10), (5.179, -.032), (5.198, -.015), (5.240, -.007), (5.282, -.015), (5.301, -.034), (5.304, -.10)],
                 [(5.326, -.10), (5.329, -.026), (5.346, -.011), (5.408, -.008), (5.424, -.022), (5.427, -.10)]):
        t, end = R.random() * .4, 0
        end = t + math.tau
        while t < end - .02:
            L = min(R.uniform(.16, .50), end - t)
            if end - t - L < .12: L = end - t
            moulding(q, R, prof, t + R.uniform(.0006, .0018), t + L - R.uniform(.0006, .0018), R.gauss(0, .0025), R.gauss(0, .0025) - .004)
            t += L
    # --- khung
    hb = blur(h, 1.0)
    miss_in, miss_out = {(2, 1), (8, 3)}, {(11, 1), (5, 2)}
    for i, (a0, a1, gap, out, dz, tx, ty) in enumerate(PANELS):
        a0, a1 = D(a0 + gap), D(a1)
        am = (a0 + a1) / 2
        ey, ex = V3((math.cos(am), math.sin(am), 0)), V3((-math.sin(am), math.cos(am), 0))
        c = ey * RM + V3((0, 0, DZ))
        X = Matrix.Translation(c + ey * out + V3((0, 0, dz))) @ Matrix.Rotation(D(tx), 4, ey) @ Matrix.Rotation(D(ty), 4, ex) @ Matrix.Rotation(D(R.gauss(0, .15)), 4, "Z") @ Matrix.Translation(-c)
        jig = lambda: X @ Matrix.Translation((R.gauss(0, .002), R.gauss(0, .002), R.gauss(0, .0022)))
        # long khung: luoi theo net cham
        bd, m = [], (22, 6)
        for k in range(m[0]): bd.append((LP * k / m[0], 0))
        for k in range(m[1]): bd.append((LP, DP * k / m[1]))
        for k in range(m[0]): bd.append((LP - LP * k / m[0], DP))
        for k in range(m[1]): bd.append((0, DP - DP * k / m[1]))
        pts = [np.array(p, float) for p in bd]
        ed = [(k, (k + 1) % len(bd)) for k in range(len(bd))]
        S = nets[i]
        ribs([(P, np.asarray(w) * 1.25, .085, False) for P, w, a, k in S if k == 2] + [(P, np.asarray(w) * 1.1, .07, False) for P, w, a, k in S if k == 1 and len(P) == 7], pts, ed, lambda p: .03 < p[0] < LP - .03 and .03 < p[1] < DP - .03, .042)
        v, F = cdt(pts, ed, lambda c: True)
        ox, oy = i % 2 * 1024, i // 2 * 256
        ix, iy = np.clip(v[:, 0] * PM, 2, 1021).astype(int) + ox, np.clip(v[:, 1] * PM, 2, 253).astype(int) + oy
        own = PANELS[(i + 1) % 12][2] > .6                   # khung nay co thanh ngang rieng o cuoi
        b0, b1 = a0 + .03 / RM, a1 - (.03 / RM if own else 0)

        def T(s, t, z):
            r_, a = R1 - .01 + t / DP * (R2 - R1 + .02), b0 + s / LP * (b1 - b0)
            return V3((r_ * math.cos(a), r_ * math.sin(a), DZ - .036 + z))
        up = X.to_3x3() @ V3((0, 0, 1))
        q.add([X @ T(s, t, z) for (s, t), z in zip(v, hb[iy, ix])], [f[::-1] for f in F],
              np.column_stack([(np.clip(v[:, 0] * PM, 4, 1020) + ox) / AN, (np.clip(v[:, 1] * PM, 4, 252) + oy) / AN]), [up] * len(v))
        # vien trong, vien ngoai: da nho noi nhau
        for r0, r1, lo, hi, z0, miss in ((R0, R1, .30, .52, -.10, miss_in), (R2, R3, .36, .74, -.125, miss_out)):
            t, k, rm = a0, 0, (r0 + r1) / 2
            while t < a1 - .004:
                l = min(R.uniform(lo, hi) / rm, a1 - t)
                if (a1 - t - l) * rm < lo * .6: l = a1 - t
                if (i, k) not in miss:
                    o, w = R.uniform(-.004, .010) if r0 > 6 else 0, l * rm / 2 - R.uniform(.001, .004)
                    block(q, R, rough(R, -w, w, r0 - (.004 if r0 > 6 else 0), r1 + o), DZ + z0, DZ + R.uniform(-.003, .003), polar(t + l / 2, rm), cap_uv(R, y0=r0), side_uv(R), .014 if r0 < 6 else .018, jig())
                else:                    # vien vo: con lai goc da gay, lun xuong
                    w = l * rm / 2
                    block(q, R, rough(R, -w * .9, w * R.uniform(.1, .5), r0, r1 - .055, .07, .016, .045, .6), DZ + z0, DZ - .062, polar(t + l / 2, rm), cap_uv(R, y0=r0), side_uv(R), .022, jig(), .010)
                t += l; k += 1
        # thanh ngang chia khung
        for t in (a0 + .058 / RM, ) + ((a1 - .058 / RM,) if own else ()):
            s = R1 + R.uniform(.3, .5) if R.random() < .5 else R2 + .003
            for y0, y1 in ((R1 + .003, s), (s + .003, R2 - .003)):
                if y1 - y0 > .1: block(q, R, rough(R, -.056, .056, y0, y1), DZ - .10, DZ + R.uniform(-.004, .001), polar(t, RM), cap_uv(R, True, y0), side_uv(R), .014, jig())
    # --- thanh ben: da xep, vien thut vien nho
    t = 0
    while t < math.tau - .01:
        l = min(R.uniform(.38, .92) / 6.55, math.tau - t)
        if (math.tau - t - l) * 6.55 < .3: l = math.tau - t
        c = t + l / 2
        front = abs(math.remainder(c + math.pi / 2, math.tau)) < .2
        if front or R.random() > .07:
            push = R.gauss(0, .009) + (R.uniform(.03, .085) if R.random() < .16 and not front else 0)
            w, u = l * 6.55 / 2 - R.uniform(.002, .008), R.random()
            uv = lambda x, y, u=u: (u + x * PM / AN, VS(y))
            block(q, R, rough(R, -w, w, -1.10, DZ - .128 - R.uniform(0, .012), .16, .008, .024, .2), -.17, push, facing(c, 6.565), uv, lambda l, x, y, h, m, uv=uv: uv(x, y + h) if abs(m.y) > .7 else uv(x + h, y), .020,
                  Matrix.Translation((0, 0, R.gauss(0, .003))), .006)
        t += l
    return q.finish("GardenArenaRing", mat)


def rubble(mat):
    """Manh da roi quanh chan san, gan cho vien vo, nua chim trong dat."""
    q, R = K(), random.Random(12)
    big_ = [(-131, 7.02, .44, .22), (-117.5, 6.92, .24, .15), (-46, 6.92, .34, .19), (64, 6.97, .42, .21), (149, 6.95, .32, .17), (-168, 6.95, .30, .16)]
    big_ += [(a + R.gauss(0, 5), r + R.uniform(.02, .45), s_ * R.uniform(.25, .5), h_ * R.uniform(.45, .75)) for a, r, s_, h_ in big_ for _ in range(3)]
    for a, r, s_, hh in big_:
        a = math.radians(a)
        x, y = r * math.cos(a), r * math.sin(a)
        if abs(x) < .75 and y < 0: continue
        w = s_ * R.uniform(.30, .44)
        X = tilt(x, y, H(x + DISC[0], y + DISC[1]) - hh * .35, R.gauss(0, 13), R.gauss(0, 13), R.uniform(0, 360))
        u, lo = R.random(), R.uniform(-.86, -.74)
        block(q, R, rough(R, -s_ / 2, s_ / 2, -w, w, .09, .018, .055, .5), 0, hh, lambda x, y, h: V3((x, y, h)), lambda x, y: (u + x * PM / AN, VS(lo + y * .4)),
              lambda l, x, y, h, m: (u + l * PM / AN, VS(-1.0 + h)), .030, X, .014)
    return q.finish("GardenArenaRubble", mat)


def arena():
    mat, h, S, cr = floor_maps()
    a = floor_mesh(mat, h, S, cr)
    mat, h, nets = ring_maps()
    for o in (a, ring_mesh(mat, h, nets), rubble(mat)):
        print("  ", o.name, sum(len(p.vertices) - 2 for p in o.data.polygons), "tris")
