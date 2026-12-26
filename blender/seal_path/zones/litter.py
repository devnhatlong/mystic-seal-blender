"""La vang rung, hoa vang, bui tham quanh san tron. Anh plants/litter.png ve bang litter_atlas.py.
Moi cao do lay tu tia chieu xuong mat da that luc dung, nen da bo, mo, san co xe dich it cung khong lo lung."""
from zones.garden import *
from mathutils.bvhtree import BVHTree

LR, LN = random.Random(41), np.random.default_rng(41)       # so ngau nhien rieng
IMG = bpy.data.images.load(os.path.join(HERE, "plants", "litter.png"))
IMG.pack()


def litter_mat(name, k):
    m = plant(name, k)
    next(n for n in m.node_tree.nodes if n.type == "TEX_IMAGE").image = IMG
    return m


LIT = add("LIT", litter_mat("PlantLitter", (.92, .88, .90)))
LITDARK = add("LITDARK", litter_mat("PlantLitterDark", (.56, .57, .58)))
LITSHADE = add("LITSHADE", litter_mat("PlantLitterShade", (.40, .50, .56)))       # la tren san gan cong vang: ha do de khong ruc cam
STALK, STALKD = add("STALK", plant("PlantStalk", (.84, .81, .74))), add("STALKD", plant("PlantStalkDark", (.60, .58, .54)))    # co moc xen bui: vat lieu rieng de kit.plant_prune khong nhat mat
UP = V3((0, 0, 1))
CARPET_, SPRAY_, PLATE_ = [(i * 512, 0, 512) for i in range(4)], [(i * 512, 512, 512) for i in range(4)], [(1024, 1024, 512), (1536, 1024, 512), (1024, 1536, 512), (1536, 1536, 512)]
LEAF_ = [(i % 4 * 256, 1024 + i // 4 * 256, 256) for i in range(8)]
FLOWER_, SIDEFL = [(0, 1536, 256), (0, 1792, 256)], (256, 1792, 256)                 # SIDEFL: hoa nhin ngang co cuong
STAR_ = [(512, 1536, 256), (512, 1792, 256), (768, 1792, 256)]                      # o giua: vang o liu
BIG_ = [(256, 1536, 256), (768, 1536, 256)]                                         # la bui to: son vang, do gi


class Leafy:
    """Luoi la: moi goc mang phap tuyen rieng."""

    def __init__(self):
        self.v, self.f, self.m, self.uv, self.n = [], [], [], [], []

    def face(self, pts, st, nrm, cell, mat):
        """pts: diem; st: toa do 0..1 trong o anh (t huong len); nrm: phap tuyen tung goc."""
        x, y, s = cell
        k = len(self.v)
        if (V3(pts[1]) - V3(pts[0])).cross(V3(pts[2]) - V3(pts[0])).dot(nrm[0]) < 0:      # mat phai quay ra ngoai
            pts, st, nrm = pts[::-1], st[::-1], nrm[::-1]
        self.v += [tuple(p) for p in pts]
        self.f.append(tuple(range(k, k + len(pts)))); self.m.append(mat)
        for a, b_ in st: self.uv += ((x + 3 + a * (s - 6)) / 2048, 1 - (y + s - 1 - b_ * (s - 4)) / 2048)
        self.n += [tuple(n) for n in nrm]

    def finish(self, name):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        used = sorted(set(self.m))
        for i in used: me.materials.append(M[i])
        me.polygons.foreach_set("material_index", [used.index(i) for i in self.m])
        me.polygons.foreach_set("use_smooth", [True] * len(self.f))
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", self.uv)
        me.update()
        me.normals_split_custom_set(self.n)
        return place(name, me, "Garden")


# ================================================================== mat dat that: ban do cao do tu tia chieu
class Ground:
    X0, X1, Y0, Y1, ST = -46.5, -27.0, 60.6, 95.0, .07
    HOLD = True                                              # dai san sat tuong phai (x > -31) lay cao do da luu: doi tuong, doi cong thi la va bui quanh san tron van y nguyen

    def __init__(self):
        bpy.context.view_layer.update()
        V, F = [], []
        for o in scene.objects:
            if o.type != "MESH" or any(k in o.name for k in ("FogVolume", "Ember", "Rift", "Vista", "Tree")) or ("Foliage" in o.name and "Turf" not in o.name): continue
            me = o.data
            co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", co)
            mw = np.array(o.matrix_world)
            co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
            ok = (co[:, 0] > self.X0 - 1) & (co[:, 0] < self.X1 + 1) & (co[:, 1] > self.Y0 - 1) & (co[:, 1] < self.Y1 + 1) & (co[:, 2] < 2.5)
            if not ok.any(): continue
            vi, ls = np.empty(len(me.loops), np.int32), np.empty(len(me.polygons), np.int32)
            me.loops.foreach_get("vertex_index", vi); me.polygons.foreach_get("loop_start", ls)
            keep = np.logical_or.reduceat(ok[vi], ls)
            k = len(V)
            V += co.tolist()
            end = np.append(ls[1:], len(vi))
            F += [[k + j for j in vi[a:b_].tolist()] for a, b_ in zip(ls[keep], end[keep])]
        self.bvh = BVHTree.FromPolygons(V, F)
        s = self.ST
        self.x, self.y = np.arange(self.X0, self.X1, s), np.arange(self.Y0, self.Y1, s)
        self.XX, self.YY = np.meshgrid(self.x, self.y)
        self.Z = np.array([[self.ray(x, y) for x in self.x.tolist()] for y in self.y.tolist()])
        if self.HOLD:
            z = np.load(os.path.join(HERE, "plants", "yard_hold.npz"))["z"]
            self.Z[:, -z.shape[1]:] = z
        g = np.array([[H(x, y) for x in np.arange(self.X0, self.X1 + .5, .5).tolist()] for y in np.arange(self.Y0, self.Y1 + .5, .5).tolist()])
        self.H = self.bil(g, (self.XX - self.X0) / .5, (self.YY - self.Y0) / .5)
        self.r = np.hypot(self.XX - DISC[0], self.YY - DISC[1])
        self.analyse()
        self.D = self.bed(self.r < DRO - .12)                # mat san

    def analyse(self):
        self.wall = self.Z > self.H + .17                    # da bo, mo, thanh san, be tuong
        ok = ~self.wall
        self.low = self.mean(np.where(ok, self.Z, self.H), ok, 5)
        self.rel = np.where(ok, self.Z - self.low, 1.)       # cao hon (manh da vo) hay thap hon (khe, ho dat) quanh do
        up = self.rel > .045
        self.proud = up & (sum(self.sh(up, i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)) > 4)
        self.block = self.wall | self.proud
        self.far, self.tall = self.reach(self.block), self.reach(self.Z > self.H + .42)      # khoang cach toi vat chan / toi vat cao (mo, tuong)
        self.S = self.bed(~self.block)                       # manh da nhoc len thi nen la chui xuong duoi: da lo ra giua dam la

    def mean(self, a, ok, n):
        """Trung binh quanh n o, chi tinh o ok."""
        z, w = a * ok, ok * 1.
        for i in (0, 1):
            z, w = (sum(np.roll(t, k, i) for k in range(-n, n + 1)) for t in (z, w))
        return np.where(w > 0, z / np.maximum(w, 1), a)

    def reach(self, m):
        """Khoang cach (toi da .56 m) toi o gan nhat trong m."""
        out = np.where(m, 0., .56)
        for i in range(1, 8):
            m = self.grow(m) | (self.sh(m, 1, 1) | self.sh(m, -1, -1) | self.sh(m, 1, -1) | self.sh(m, -1, 1) if i % 2 == 0 else m)      # xen ke 4 va 8 huong: gan tron
            out[m & (out > .55)] = i * self.ST
        return out

    def ray(self, x, y):
        h = self.bvh.ray_cast(V3((x, y, 1.6)), V3((0, 0, -1)), 6)
        return h[0].z if h[0] else -1.3

    @staticmethod
    def sh(a, i, j): return np.roll(np.roll(a, i, 0), j, 1)

    def grow(self, m): return m | self.sh(m, 1, 0) | self.sh(m, -1, 0) | self.sh(m, 0, 1) | self.sh(m, 0, -1)

    def bed(self, ok):
        """Nen la: lap khe hep, mat em; duoi vat chan thi keo dai mat dat ben canh (phan do bi da che)."""
        z, w = np.where(ok, self.Z, 0), ok.astype(float)
        N8 = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]
        for _ in range(9):
            zs, ws = sum(self.sh(z * w, *k) for k in N8), sum(self.sh(w, *k) for k in N8)
            z = np.where((w == 0) & (ws > 0), zs / np.maximum(ws, 1), z); w = np.where(ws > 0, 1., w)
        z = np.where(w > 0, z, self.H)
        up = np.maximum.reduce([self.sh(z, *k) for k in N8])
        return .25 * z + .75 * sum(self.sh(up, *k) for k in N8) / 9

    @staticmethod
    def bil(a, u, v):
        u, v = np.clip(u, 0, a.shape[1] - 1.001), np.clip(v, 0, a.shape[0] - 1.001)
        i, j = u.astype(int), v.astype(int)
        p, q = u - i, v - j
        return (a[j, i] * (1 - p) + a[j, i + 1] * p) * (1 - q) + (a[j + 1, i] * (1 - p) + a[j + 1, i + 1] * p) * q

    def get(self, a, x, y):
        return float(self.bil(a, np.float64((x - self.X0) / self.ST), np.float64((y - self.Y0) / self.ST)))

    def room(self, x, y):
        """Khoang trong toi vat chan / thanh san gan nhat va huong tranh xa no."""
        e, f = .10, self.get(self.tall, x, y)
        gx = self.get(self.tall, x + e, y) - self.get(self.tall, x - e, y); gy = self.get(self.tall, x, y + e) - self.get(self.tall, x, y - e)
        d = math.hypot(x - DISC[0], y - DISC[1])
        if d - DRO < f + .02: return max(0, d - DRO), ((x - DISC[0]) / d, (y - DISC[1]) / d)
        k = math.hypot(gx, gy)
        return (f, (gx / k, gy / k)) if k > 1e-6 and f < .55 else (9., (1., 0.))

    def noise(self, k, seed):
        """Nhieu mem, o k met, tam 0, khoang -1..1."""
        g = np.random.default_rng(seed).uniform(-1, 1, (int((self.Y1 - self.Y0) / k) + 3, int((self.X1 - self.X0) / k) + 3))
        u, v = (self.XX - self.X0) / k, (self.YY - self.Y0) / k
        e = lambda t: np.floor(t) + (t % 1) ** 2 * (3 - 2 * (t % 1))
        return self.bil(g, e(u), e(v))

    def streak(self, deg, a, b_, seed):
        """Nhieu keo dai: dai a met theo huong deg, rong b_ met."""
        t = np.random.default_rng(seed).uniform(-1, 1, (64, 64))
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        X, Y = self.XX - self.X0, self.YY - self.Y0
        u, v = (X * c + Y * s) / a + 20, (-X * s + Y * c) / b_ + 20
        i, j = np.floor(u).astype(int), np.floor(v).astype(int)
        p, q = sm(0, 1, u - i), sm(0, 1, v - j)
        g = lambda di, dj: t[(j + dj) % 64, (i + di) % 64]
        return (g(0, 0) * (1 - p) + g(1, 0) * p) * (1 - q) + (g(0, 1) * (1 - p) + g(1, 1) * p) * q

    def kerb(self, s):
        """Mep trong cua da bo ben s, theo tung hang y (trung vi truot)."""
        out = []
        for j, y in enumerate(self.y):
            xs = np.arange(2.0, 3.5, self.ST)
            hit = [d for d in xs if self.wall[j, int((PX + s * d - self.X0) / self.ST)]] if y < DISC[1] - DRO - .3 else []
            out.append(hit[0] if hit else np.nan)
        out = np.array(out)
        med = [np.nanmedian(w) if np.isfinite(w := out[max(0, j - 12):j + 13]).any() else 2.6 for j in range(len(out))]
        return PX + s * np.array(med)


sm = lambda a, b_, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b_ - a), 0, 1))


# ================================================================== mat do la rung
# vat la: tam x, y, nua dai, nua rong, huong doc, do day (> 1: giua dam lien, < .8: chi la le)
PATCH = [(-33.72, 71.5, 1.85, .62, 95, 1.3), (-34.15, 70.4, .65, .30, 140, .95), (-33.55, 74.4, .70, .26, 80, .8),        # dam chinh sat da bo phai (anh g)
         (-33.60, 66.8, .60, .26, 100, .85), (-33.85, 65.6, .50, .16, 128, .75), (-33.62, 63.7, .50, .22, 85, .7),
         (-32.35, 63.8, 1.45, .42, 101, .72), (-32.10, 67.9, .55, .30, 60, .55), (-32.5, 73.8, .8, .3, 95, .55),              # ngoai da bo phai
         (-38.55, 75.70, 1.35, .56, 32, 1.25), (-37.75, 76.15, .80, .30, -8, 1.1), (-39.45, 74.7, .75, .36, 62, .95),           # dam truoc san, ben trai (anh f, e)
         (-38.30, 73.7, .75, .20, 98, .85), (-38.10, 71.9, .55, .15, 70, .65), (-39.15, 72.7, .75, .30, 80, .7), (-38.2, 65.0, .5, .16, 100, .6),
         (-34.0, 76.35, .55, .20, 10, .65), (-39.4, 68.2, .50, .35, 20, .6)]
STREAK = [(-34.9, 72.9, .60, .10, 142, .62), (-35.0, 74.6, .50, .09, 150, .55), (-34.6, 67.6, .55, .10, 138, .62), (-35.3, 65.6, .45, .09, 150, .5), (-37.1, 74.9, .65, .11, 40, .65),
          (-36.7, 72.4, .45, .09, 35, .55), (-37.2, 70.3, .50, .09, 48, .55), (-36.2, 69.0, .40, .08, 140, .5), (-37.4, 67.0, .45, .09, 30, .55), (-36.9, 63.6, .50, .09, 145, .55), (-35.7, 76.0, .6, .1, 8, .5)]


def density(g):
    """Tra ve (mat do tren dat, mat do tren san) 0..1: dam nho vien rach, day o giua, tan rat nhanh ra ria."""
    X, Y = g.XX, g.YY
    n0, n1, n2, n3 = g.noise(.22, 4), g.noise(.45, 1), g.noise(.95, 2), g.noise(1.9, 6)
    st = g.streak(38, .9, .16, 5)                            # vet gio thoi cheo
    wx, wy = X + .20 * n2 + .10 * n1, Y + .24 * g.noise(.8, 3) + .10 * g.noise(.4, 7)
    rag = .30 * n1 + .34 * n2 + .20 * n0 + .30 * st
    D = np.zeros(X.shape)

    def put(v): np.maximum(D, v, out=D)

    def field(e, a, k=1.):
        """e: 0 o tam, 1 o vien."""
        put(a * sm(.05, .85, 1.05 - e + rag * k) ** 1.25)

    def spot(x, y, rx, ry, rz, a, k=1.):
        c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
        u, v = (wx - x) * c + (wy - y) * s, -(wx - x) * s + (wy - y) * c
        field(np.hypot(u / rx, v / ry), a, k)
    for p in PATCH: spot(*p)
    for p in STREAK: spot(*p, 1.3)
    th = np.degrees(np.arctan2(Y - DISC[1], X - DISC[0])) % 360
    d = np.maximum(g.r - DRO - .02, 0) * (g.r > DRO - .4) + 9 * (g.r <= DRO - .4)      # vet la nep chan vanh san, dut quang
    for t0, t1, w, a in ((187, 213, .72, 1.2), (209, 229, .34, .85), (232, 246, .22, .6), (292, 304, .24, .5), (313, 330, .30, .55)):
        field(np.maximum(d / w, np.abs(th - (t0 + t1) / 2) / (t1 - t0) * 2 * .95), a, 1.1)
    for tx, ty, L, W, _ in TOMBS[:2] + TOMBS[5:7]:           # chan mo phia loi vao va phia loi di: tung vat ngan
        s = 1 if tx < PX else -1
        field(np.maximum(ty - W / 2 - .2 - Y, 0) / .30 + 9 * (Y > ty) + 9 * (np.abs(X - tx) > L / 2 + .1) + .42 - .9 * n3, .62)
        field(np.maximum((X - tx) * s - L / 2 - .2, 0) / .26 + 9 * ((X - tx) * s < 0) + 9 * (np.abs(Y - ty) > W / 2 + .1) + .55 - .9 * n3, .5)
    D *= 1 - .80 * sm(.018, .055, np.where(g.wall, 0, g.rel))      # la troi khoi mat da nhoc, don vao cho trung
    D *= 1 + .35 * sm(.012, .04, -g.rel)
    out = np.clip(D, 0, 1) * (g.r > DRO - .4)
    D = np.zeros(X.shape)
    spot(-31.95, 85.5, 1.7, .70, 74, .34, 1.5); spot(-32.4, 81.9, 1.1, .42, 100, .24, 1.5); spot(-33.4, 87.2, .8, .3, 130, .2, 1.4)
    return out, np.clip(D * (g.r < DRI + .1), 0, 1)


# ================================================================== dat la
def curled(q, p, nrm, ang, L, cell, fold, curl, twist, rows, mat=LIT):
    """Mot chiec la cong: gap doc gan giua, ngon va cuong venh; diem thap nhat cham p."""
    n = V3(nrm).normalized()
    t = V3((math.cos(ang), math.sin(ang), 0)); t = (t - n * t.dot(n)).normalized()
    b_ = n.cross(t)
    hgt = lambda u, s: fold * abs(s) + curl * u * u * 2 + twist * u * s * 2
    us = [i / rows - .5 for i in range(rows + 1)]
    lo = min(hgt(u, s) for u in us for s in (-.5, 0, .5))
    P = lambda u, s: V3(p) + (t * u + b_ * s * (1 - .25 * abs(fold)) + n * (hgt(u, s) - lo)) * L

    def N_(u, s, side):
        d = n - b_ * (fold * side + twist * u * 2) - t * (curl * 4 * u + twist * s * 2)
        return (d.normalized() * .72 + UP * .42).normalized()
    for i in range(rows):
        for side, s0, s1 in ((-1, -.5, 0), (1, 0, .5)):
            C_ = [(us[i], s0), (us[i], s1), (us[i + 1], s1), (us[i + 1], s0)]
            q.face([P(*c) for c in C_], [(c[1] + .5, c[0] + .5) for c in C_], [N_(*c, side) for c in C_], cell, mat)


def loose(q, g, x, y, bed, dens, pile, big_=1.0):
    """La le: tren da tran thi nam sat, trong dam thi go nghieng chong nhau; giua dam vang hon, ra ria nau va o liu."""
    e, disc = .06, bed is g.D
    z = g.get(bed, x, y)
    zx = (g.get(bed, x + e, y) - g.get(bed, x - e, y)) / (2 * e); zy = (g.get(bed, x, y + e) - g.get(bed, x, y - e)) / (2 * e)
    if max(abs(zx), abs(zy)) > .55: return
    k = .10 + .30 * min(1, dens * 1.3)
    n = V3((-zx + LR.gauss(0, k), -zy + LR.gauss(0, k), 1))
    t = LR.random() + .30 * g.get(g.tone, x, y) + .22 * (.45 - min(.9, dens))
    if disc: cell = LEAF_[LR.choice((3, 3, 3, 2, 5, 5, 6, 4))]
    else: cell = LEAF_[LR.choice((0, 1, 2, 2)) if t < .50 else 3 if t < .62 else 4 if t < .78 else LR.choice((5, 5, 6)) if t < .97 else 7]
    L = LR.uniform(.105, .185) * big_ * (1.12 if cell in (LEAF_[2], LEAF_[5]) else 1)
    near = LR.random() < (.50 if dens > .4 else .30)
    curled(q, (x, y, z + pile + .004), n, LR.random() * math.tau, L, cell, LR.choice((1, 1, -1)) * abs(LR.gauss(.12, .28)), LR.gauss(.10, .22), LR.gauss(0, .16), 2 if near else 1,
           LITSHADE if disc else LITDARK if LR.random() < .42 - .34 * min(1, dens) else LIT)


def carpet(q, g, x, y, s, bed, D, kind_, order, thick):
    """Tham la phu theo mat nen, chui nhe duoi chan da."""
    n, a = 4, LR.random() * math.tau
    ca, sa, fl = math.cos(a) * s, math.sin(a) * s, LR.choice((-1, 1))

    def P(i, j):
        u, v = (i / n - .5) * fl, j / n - .5
        px, py = x + u * ca - v * sa, y + u * sa + v * ca
        d = g.get(D, px, py)
        return V3((px, py, g.get(bed, px, py) + .008 + .005 * order + thick * d * (1 + 1.1 * math.exp(-g.get(g.far, px, py) / .22) * (bed is g.S))))
    G_ = [[P(i, j) for j in range(n + 1)] for i in range(n + 1)]

    def N_(i, j):
        a_, b_ = G_[min(n, i + 1)][j] - G_[max(0, i - 1)][j], G_[i][min(n, j + 1)] - G_[i][max(0, j - 1)]
        c = a_.cross(b_)
        return ((c if c.z > 0 else -c).normalized() * .7 + UP * .4).normalized()
    for i in range(n):
        for j in range(n):
            C_ = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            q.face([G_[c[0]][c[1]] for c in C_], [(c[0] / n, c[1] / n) for c in C_], [N_(*c) for c in C_], CARPET_[kind_], LIT)


def drifts(q, g, D, bed, thick, step=.36):
    """Tham la chi o long dam; ria dam va vet cheo la la le, thua dan."""
    done, k = [], 0
    if bed is g.S:
        DF = np.where(g.far < .10, .75, D)                   # duoi chan da coi nhu van day la
        pts = [(LR.random() * .30 - g.get(D, x, y), x, y) for x in np.arange(g.X0, g.X1, step / 2).tolist() for y in np.arange(g.Y0, g.Y1, step / 2).tolist()]
        for _, x, y in sorted(pts):
            x, y = x + LR.uniform(-.08, .08), y + LR.uniform(-.08, .08)
            d = g.get(D, x, y)
            if d < .34 or g.get(g.far, x, y) < .06: continue
            r = step * (1.0 if d > .6 else 1.35)
            if any((x - a) ** 2 + (y - b_) ** 2 < r * r for a, b_ in done): continue
            done.append((x, y))
            m = (d + sum(g.get(DF, x + .28 * math.cos(a), y + .28 * math.sin(a)) for a in range(6))) / 7      # mat do ca vung tham phu
            carpet(q, g, x, y, LR.uniform(.80, 1.02) if m > .55 else LR.uniform(.66, .86), bed, D, 0 if m > .68 else 1 if m > .50 else 2 if m > .34 else 3, k % 4, thick)
            k += 1
    n, st = 0, .092 if bed is g.S else .13
    for x in np.arange(g.X0 + .2, g.X1 - .2, st).tolist():
        for y in np.arange(g.Y0 + .2, g.Y1 - .2, st).tolist():
            d = g.get(D, x, y)
            if d < .05 or LR.random() > d * (2.0 if bed is g.D else .72 if d > .5 else 1.0 if y < 80 else .8): continue
            w = .05 if LR.random() < .70 else .20                 # mot phan la bi gio dat ra ngoai ria
            px, py = x + LR.gauss(0, w), y + LR.gauss(0, w * .8)
            if (bed is g.S and g.get(g.far, px, py) < .06) or (bed is g.D and math.hypot(px - DISC[0], py - DISC[1]) > DRO - .25): continue
            d = max(.05, g.get(D, px, py))
            f = g.get(g.far, px, py) if bed is g.S else 9
            loose(q, g, px, py, bed, d, thick * d * (1 + 1.1 * math.exp(-f / .22)) + .022 * (d > .34)); n += 1
    return k, n


def scatter(q, g):
    """La roi le tren loi di, san tron va bai co."""
    def one(x, y, m=1.):
        r = math.hypot(x - DISC[0], y - DISC[1])
        if DRO - .25 < r < DRO + .1: return
        bed = g.D if r < DRO else g.S
        if bed is g.S and g.get(g.far, x, y) < .10: return
        z = [g.ray(x + dx, y + dy) for dx, dy in ((0, 0), (.06, 0), (-.06, 0), (0, .06), (0, -.06))]
        if max(z) - min(z) > .035: return                    # khong de la bac qua khe
        loose(q, g, x, y, bed, 0, max(z) - g.get(bed, x, y), m)
    for _ in range(26): one(PX + LR.uniform(-2.6, 2.6), LR.uniform(61, 76.6), .9)
    for _ in range(12):
        a, r = LR.random() * 6.28, DRO * math.sqrt(LR.random())
        one(DISC[0] + r * math.cos(a), DISC[1] + r * math.sin(a), 1.05)
    for _ in range(90): one(PX + LR.choice((-1, 1)) * LR.uniform(2.6, 8.5), LR.uniform(62, 92))
    for x, y, r, k in ((-37.55, 73.3, .26, 4), (-34.5, 72.6, .30, 5), (-34.9, 62.9, .34, 4), (-36.9, 75.6, .35, 5), (-38.3, 63.6, .3, 4), (-33.2, 80.6, .4, 3)):
        for _ in range(k): one(x + LR.gauss(0, r * .6), y + LR.gauss(0, r * .6))      # nhom la mac o khe da


# ================================================================== bui la to
def dome(q, c, nrm, s, cell, h, mat, up=.55, ang=None):
    """Tam 4 tam giac, tam nho cao (h > 0) hoac trung nhu chen (h < 0)."""
    n = V3(nrm).normalized()
    a = LR.random() * math.tau if ang is None else ang
    t = V3((math.cos(a), math.sin(a), 0)); t = (t - n * t.dot(n)).normalized()
    b_ = n.cross(t)
    K = [(-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5)]
    P = [V3(c) + (t * u + b_ * v) * s for u, v in K]
    top = V3(c) + n * h * s
    nn = [((n + (t * u + b_ * v) * h * 2.2).normalized() * (1 - up) + UP * up).normalized() for u, v in K]
    nt = (n * (1 - up) + UP * up).normalized()
    for i in range(4):
        j = (i + 1) % 4
        q.face([P[i], P[j], top], [(K[i][0] + .5, K[i][1] + .5), (K[j][0] + .5, K[j][1] + .5), (.5, .5)], [nn[i], nn[j], nt], cell, mat)


def upright(q, c, ang, w, h, lean, cell, mat):
    """Canh bui dung, ngon nga theo lean; phap tuyen han len troi."""
    s, m = V3((math.cos(ang), math.sin(ang), 0)) * w / 2, V3(lean)
    P = [V3(c), V3(c) + UP * h * .52 + m * .35, V3(c) + UP * h * .98 + m]
    f = LR.random() < .5
    for i in range(2):
        nn = [(m * (1.2 / h) + s * (e * .5 / w) + UP * (.75 + .3 * k)).normalized() for e, k in ((-1, i), (1, i), (1, i + 1), (-1, i + 1))]
        q.face([P[i] - s, P[i] + s, P[i + 1] + s, P[i + 1] - s], [((1 - u) if f else u, v) for u, v in ((0, i / 2), (1, i / 2), (1, (i + 1) / 2), (0, (i + 1) / 2))], nn, cell, mat)


def bloom(q, c, p, o, s, side=.4, mat=LIT):
    """Hoa vang: ngua len troi hoac quay ve phia loi di; mot phan la hoa co cuong nhin ngang. c: ngon bui, cuong moc tu do len."""
    c, p = V3(c), V3(p)
    d = math.hypot(p.x - DISC[0], p.y - DISC[1])
    if d < DRO + .06: p += V3((p.x - DISC[0], p.y - DISC[1], 0)) * ((DRO + .06) / d - 1)       # khong lo lung tren vanh san
    if d < DRO + .62 and p.y < 78: p.z = min(p.z, DZ - .02)      # truoc san: hoa khong nho qua mat vanh
    foot = p.copy()
    if LR.random() < side:
        foot = p - UP * s * 1.25
        upright(q, foot, LR.gauss(0, .5), s * 1.75, s * 1.75, (LR.gauss(.03, .03), LR.gauss(0, .03), 0), SIDEFL, mat)
    else:
        dome(q, p, o * LR.uniform(.1, .6) + V3((LR.gauss(0, .3), LR.gauss(-.75, .35), 1)), s, FLOWER_[LR.randrange(2)], -LR.uniform(.05, .2), mat, .35)
    if foot.z > c.z - .02:                                      # cuong
        r, w = c.lerp(foot, -.6) if foot.z - c.z > .12 else c - UP * .15, V3((.035, 0, 0))
        q.face([r - w, r + w, foot + w, foot - w], [(.35, 0), (.65, 0), (.65, .13), (.35, .13)], [UP] * 4, SIDEFL, LITDARK)


def shrublet(q, g, x, y, h, out, rust, flow, tan, rich=0):
    """Mot goc bui: canh dung phia trong toi, mam la nam ngang nhieu tang, hoa ngoi tren. rich: bui sat mat, la to son va do gi."""
    z = g.get(g.S, x, y) - .03
    o = V3((*out, 0))
    red, airy = LR.random() < rust, LR.random() < .30
    room, away = g.room(x, y)
    a0 = math.atan2(away[0], -away[1]) if room < .6 else LR.random() * math.pi        # sat da: canh lon nam doc theo da
    if rich: a0 = 2.93                                          # goc sat mat: hai canh cheo 45 do voi huong nhin, khong lo canh mong
    for i in range(2):
        hh = h * LR.uniform(.86, 1.12) * (1.18 if airy and i == 0 else 1) / .80         # ngon cay trong o anh chi cao .8
        w = hh * LR.uniform(.95, 1.35) if h > .55 else hh * LR.uniform(1.3, 1.7)
        if i: w = min(w, max(.45, 2 * (room + .10)))
        upright(q, (x + LR.gauss(0, .05), y + LR.gauss(0, .05), z), a0 + i * 1.57 + LR.gauss(0, .08 if rich else .25), w, hh, V3((.10 * h, 0, 0)) + o * h * LR.uniform(.05, .32),
                SPRAY_[3] if red else SPRAY_[2] if LR.random() < (tan + .25 if airy else tan) else SPRAY_[LR.randrange(2)], LITDARK if i == 0 and not red and not airy else LIT)
    if red:
        for _ in range(5 if rich else 3):
            p = V3((x, y, z)) + o * LR.uniform(.02, .16) + V3((LR.uniform(-.17, .17) - .06 * (rich > 0), LR.uniform(-.17, .17), h * LR.uniform(.50, 1.10 if rich else 1.0)))
            dome(q, p, o * LR.uniform(0, .7) + V3((LR.gauss(0, .3), LR.gauss(0, .3), 1)), LR.uniform(.25, .40), STAR_[LR.choice((0, 2, 2, 1))], LR.uniform(.14, .34), LIT if LR.random() < .7 else LITDARK, .4)
    else:
        m = 2 if airy else 3 if h < .6 else 4
        for i in range(m):
            t = (i + LR.random()) / m * (.8 if airy else 1)
            r = (1.05 - .55 * t) * h * .42
            a = i * 2.4 + a0
            p = V3((x + math.cos(a) * r * LR.random(), y + math.sin(a) * r * LR.random(), z + h * (.30 + .66 * t))) + o * h * .22 * (1 - t)
            tn = LR.random() < tan
            s, (free, aw) = LR.uniform(.40, .64) * (.72 + .36 * h), g.room(p.x, p.y)
            if s * .42 > free + .04: p += V3((*aw, 0)) * (s * .42 - free - .04)      # day mam la ra khoi canh da
            dome(q, p, o * LR.uniform(.05, .55) + V3((LR.gauss(0, .24), LR.gauss(-.10, .24), 1)), s, PLATE_[(3 if tn else 2) if t > .72 and LR.random() < flow else 1 if tn else 0], LR.uniform(.03, .15), LIT if t > .45 else LITDARK, .45)
    for i in range(rich):                                       # la to bang ban tay, chia ra ngoai va ve phia loi di
        a = a0 + i * 2.4
        d = V3((math.cos(a), math.sin(a), 0))
        t = LR.uniform(.45, 1.05)
        p = V3((x, y, z + h * t)) + d * h * LR.uniform(.12, .42) * (1.25 - .6 * t)
        curled(q, p, d * LR.uniform(.2, .8) + V3((0, LR.uniform(-.6, 0), 1)), a + LR.gauss(0, .5), LR.uniform(.14, .205), BIG_[LR.random() < .45], LR.uniform(-.05, .30), -LR.uniform(.02, .22), LR.gauss(0, .12), 2, LIT if t > .7 and LR.random() < .6 else LITDARK)
    if LR.random() < flow and not (red and not rich):
        for _ in range(LR.choice((1, 1, 1, 2, 3)) + (rich > 0)):
            bloom(q, (x, y, z + h * .9), V3((x + LR.uniform(-.22, .22), y + LR.uniform(-.22, .22), z + h * (LR.uniform(.62, 1.04) if rich else LR.choice((LR.uniform(.86, 1.08), LR.uniform(1.08, 1.32)))))), o, LR.uniform(.070, .112) * (1.25 if rich else 1), .15 if rich else .45, LITDARK if LR.random() < (.5 if rich else .25) else LIT)


# tam x, y, nua rong, nua sau, xoay, cao, ti le do gi, ti le hoa, ti le nau vang
CLUMPS = [(-41.6, 77.15, 1.9, 1.05, -24, .80, .08, .36, .2), (-39.65, 76.60, 1.05, .85, 0, .74, .40, .45, .34), (-43.4, 78.4, 1.2, 1.0, 0, .62, .15, .4, .3),
          (-39.65, 70.3, 1.0, 1.25, 0, .92, .18, .22, .24), (-31.2, 69.0, 1.6, 1.35, 4, 1.15, .06, .30, .12), (-32.2, 70.7, .7, .6, 0, .55, .45, .3, .4),
          (-31.0, 76.0, 1.9, 1.25, 24, .84, .14, .32, .22), (-31.9, 74.9, .6, .6, 0, .5, .5, .3, .4), (-28.9, 78.6, .9, 1.7, 0, .9, .15, .4, .3)]
RICH = ((-39.6, 76.7, 1.1),)              # goc bui sat mat nguoi choi (anh e): la to
CORNER = [(-39.15, 76.72, .48, 1), (-39.74, 77.08, .66, 1), (-40.08, 77.28, .72, 1), (-40.52, 77.50, .76, 1), (-39.92, 76.72, .54, 0), (-40.28, 76.90, .62, 0), (-40.55, 76.60, .56, 0), (-40.72, 77.12, .70, 0)]      # x, y, cao, do gi

def hedges(q, g, c):
    """Bui moc thanh cum cao thap, co khoang trong; co kho cao moc xen va moc o khoang trong. c: luoi co (anh cua kit)."""
    pts, stalk = [], []
    nA, nB, nH = g.noise(1.15, 51), g.noise(.45, 52), g.noise(.85, 53)

    def fits(x, y):
        if g.get(g.far, x, y) < .06 or g.get(g.tall, x, y) < .19 or on_disc(x, y, .30): return False
        if y < DISC[1] - DRO and abs(x - PX) < 2.95: return False
        return not (y > DISC[1] and abs(x - PX) < 1.35)

    def sow(x, y, pres, h, k, out, rust, flow, tan):
        """pres: do day mong muon (0 = nua co nua khong); k: vi tri trong cum 0 giua .. 1 ria."""
        if not fits(x, y): return
        p = pres + .62 * g.get(nA, x, y) + .30 * g.get(nB, x, y)
        r, near = math.hypot(x - DISC[0], y - DISC[1]) - DRO, sum(math.hypot(x - a, y - b_) < r_ for a, b_, r_ in RICH)
        h = min(h * (.80 + .52 * g.get(nH, x, y) + LR.uniform(-.14, .14)) * (1.06 - .34 * k * k), 1.15)
        if x < -38 and y < 80: h = min(h, .52 + .40 * r)       # khong che vanh san tron
        if p > .12 - .5 * near:
            h = max(.38, h)
            if any((x - a[0]) ** 2 + (y - a[1]) ** 2 < (.20 + .12 * min(h, a[2])) ** 2 for a in pts): return
            pts.append((x, y, h, out, rust, flow, tan, near))
            if LR.random() < .34: stalk.append((x + LR.gauss(0, .1), y + LR.gauss(0, .1), h * LR.uniform(1.10, 1.50)))
        elif p > -.55 and LR.random() < .42: stalk.append((x, y, LR.uniform(.38, .85)))
    for x, y, h, r in CORNER:
        if fits(x, y): pts.append((x, y, h, (.25, -.75), r, .8, .35, 1))
    for x, y, rx, ry, rz, h, rust, flow, tan in CLUMPS:
        co, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
        for _ in range(int(rx * ry * 90)):
            u, v = LR.uniform(-1.15, 1.15), LR.uniform(-1.15, 1.15)
            e = math.hypot(u, v)
            if e > 1.15: continue
            u_, v_ = u * rx, v * ry
            sow(x + u_ * co - v_ * s, y + u_ * s + v_ * co, .78 - .85 * e ** 3, h, e, ((u * co - v * s) * e, (u * s + v * co) * e), rust, flow, tan)
    for _ in range(1500):                                       # vong sau san, chua loi di giua; dau trai tan vao dong co
        t = LR.uniform(30, 172)
        a, r = math.radians(t), LR.uniform(6.95, 9.0)
        x, y = DISC[0] + r * math.cos(a), DISC[1] + r * math.sin(a)
        left = t > 90
        w = float(sm(8.0, 9.0, r + .5 * g.get(nA, x, y)))
        end = float(sm(122, 160, t)) if left else float(sm(52, 32, t)) if t < 52 else 0.
        k = (r - 7.7) / 1.0
        sow(x, y, .46 - .75 * w - (1.0 if left else .35) * end, 1.0 - .25 * end, min(1, abs(k)), (math.cos(a) * k * .7, math.sin(a) * k * .7), .10 + .25 * end, .55, .22 + .3 * end)
    for _ in range(150):                                        # dong co cao ben trai san, moc sat vanh da (anh e, d)
        a, r = math.radians(LR.uniform(128, 214)), LR.uniform(6.95, 9.6)
        x, y = DISC[0] + r * math.cos(a), DISC[1] + r * math.sin(a)
        if fits(x, y) and g.get(nA, x, y) > -.45 and g.get(g.leaf, x, y) < .25: stalk.append((x, y, LR.uniform(.30, .62)))
    for x, y, h, o, rust, flow, tan, near in pts: shrublet(q, g, x, y, h, o, rust, flow, tan, near * LR.choice((3, 4, 5)))
    done = []
    for x, y, h in stalk:
        if not fits(x, y) or any((x - a) ** 2 + (y - b_) ** 2 < .05 for a, b_ in done): continue
        done.append((x, y))
        sward(c, x, y, g.get(g.S, x, y) - .02, 1 if h > .6 else 2, h, "seed" if LR.random() < .28 else "green" if LR.random() < .30 else "grass", STALKD if LR.random() < .6 else STALK, .07, (.26, LR.gauss(0, .10)), LR.uniform(.75, 1.15))
    return pts


def mow(g, D, pts):
    """Nhat bot co, bui cu nam giua dam la va duoi bui moi (chi bo tron tung tam co, khong cat doi)."""
    import bmesh
    K = np.zeros(g.Z.shape, bool)
    for x, y, *_ in pts: K[int((y - g.Y0) / g.ST), int((x - g.X0) / g.ST)] = True
    for _ in range(2): K = g.grow(K)
    P = np.maximum(sm(.30, .75, D) * .80, K * .72)             # chua lai it co: vuon qua dam la, chen trong bui
    P2 = np.maximum(np.maximum(P, K * 1.), 1. * ((g.XX > -41.4) & (g.XX < -38.4) & (g.YY > 71.0) & (g.YY < 76.4)))      # bui cu che dam la truoc san
    tot = 0
    for nm in ("GardenGrassFoliage", "GardenFoliage", "GardenWallsRightBushFoliage", "GardenWallsRightIvyFoliage"):
        o = scene.objects.get(nm)
        if not o: continue
        me, dead, last, kill = o.data, [], None, False
        for p in me.polygons:
            v = [me.vertices[i].co for i in p.vertices]
            if not (last and len(v) == 4 and (v[0] - last[0]).length < 1e-5 and (v[1] - last[1]).length < 1e-5):
                c = (v[0] + v[1]) / 2
                kill = False
                if g.X0 < c.x < g.X1 and g.Y0 < c.y < g.Y1 and c.z < -.2:
                    kill = LR.random() < (P if 'Grass' in nm else P2)[int((c.y - g.Y0) / g.ST), int((c.x - g.X0) / g.ST)]
            last = (v[3], v[2]) if len(v) == 4 else None
            if kill: dead.append(p.index)
        if dead:
            bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[i] for i in dead], context="FACES")
            bm.to_mesh(me); bm.free()
        tot += len(dead)
    return tot


def regrow(g, D, pts, c):
    """Co thap moc lai quanh ria dam la va chan bui; vai nhanh vuon len giua dam la, trong khe da."""
    near = [(p[0], p[1]) for p in pts]
    for _ in range(3000):
        x, y = PX + LR.choice((-1, 1)) * LR.uniform(2.2, 7.2), LR.uniform(61.5, 80)
        d, path = g.get(D, x, y), abs(x - PX) < 2.9
        box = -41.6 < x < -38.4 and 70.6 < y < 76.6
        if not (.05 < d < .62 or box and d < .3) or g.get(g.far, x, y) < (.06 if path else .11) or math.hypot(x - DISC[0], y - DISC[1]) < DRO + .15: continue
        if LR.random() > (.62 if box else .16 if path else .50) or any((x - a) ** 2 + (y - b_) ** 2 < .08 for a, b_ in near): continue
        near.append((x, y))
        z, h_ = g.get(g.S, x, y) - .02, LR.uniform(.09, .17) if path else LR.uniform(.18, .46)
        sward(c, x, y, z, 1 if path else 2, h_, LR.choice(("grass", "grass", "green")) if h_ > .27 else "turf", STALKD, .08, (.22 + LR.gauss(0, .1), LR.gauss(0, .15)), 1.2 if h_ > .27 else 1.8)


def straw(c):
    """Luoi co: anh cua kit."""
    me = bpy.data.meshes.new("GardenLitterGrassFoliage")
    me.from_pydata(c.v, [], c.f)
    used = sorted(set(c.m))
    for i in used: me.materials.append(M[i])
    me.polygons.foreach_set("material_index", [used.index(i) for i in c.m])
    me.polygons.foreach_set("use_smooth", [True] * len(c.f))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", c.uv)
    me.update()
    n = np.array([p.normal[:] for p in me.polygons])          # phap tuyen nghieng len troi nhu kit.plant_normals
    n = n * np.where(n[:, 2:] < 0, -1, 1) * .45 + (0, 0, .8)
    me.normals_split_custom_set(np.repeat(n / np.linalg.norm(n, axis=1)[:, None], 4, 0).tolist())
    place("GardenLitterGrassFoliage", me, "Garden")
    return len(c.f) * 2


def litter():
    t0 = time.time()
    keep = PR.getstate(); PR.seed(77)
    g = Ground()
    g.tone = np.clip(g.noise(.65, 31) + .6 * g.noise(1.7, 32), -1, 1)      # la doi mau theo tung dam
    D, DS = density(g)
    g.leaf = D
    h, c = Leafy(), Leafy()
    c.s = []
    pts = hedges(h, g, c)
    q = Leafy()
    a, b_ = drifts(q, g, D, g.S, .040), drifts(q, g, DS, g.D, .012)
    scatter(q, g)
    cut = mow(g, D, pts)
    regrow(g, D, pts, c)
    new = straw(c)
    PR.setstate(keep)
    for o in (q.finish("GardenLitterFoliage"), h.finish("GardenHedgeFoliage")):
        print("LITTER", o.name, "tris", sum(len(p.vertices) - 2 for p in o.data.polygons))
    print("LITTER tham %d+%d, la le %d+%d, goc bui %d, nhat co cu %d mat, co moi %d tris, %.1fs" % (a[0], b_[0], a[1], b_[1], len(pts), cut, new, time.time() - t0))
