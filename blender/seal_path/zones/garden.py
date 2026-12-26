"""Vung GARDEN: dong co, tuong cong, vuon trong bao, tuong phai co cong vang, tuong Nguoi Canh An."""
from kit import *
shared_bush = bush

GZ = -1.05                # mat dat chuan cua vung
PX = -36.0                # truc duong di
SX, SY = -35.8, 98.0      # tuong Nguoi Canh An; be rong 7.4 (x) sau 6.0 (y), mat truoc be y = 95
WX = -26.5                # truc tuong phai
PY = 86.0                 # cong vang tren tuong phai
BACK = 5.0                # ca cum tuong phai lui ra sau bao nhieu met (moi thu dung o cho cu, cuoi cung wall_group() doi mot lan; sua so nay la du)
V3 = Vector
FX, FY = WX - 1.0, 85.675                            # khoi cong nam thang trong tuong, mat tien nho .2 m; F: tam mat tien
BAY = at(FX, FY, GZ, -90)                            # +x doc mat tien ve phia loi vao, -y ra san, z = 0 mat dat
MOURN = [(-27.86, 91.40, .84, 1.0, -98), (-27.86, 79.95, .84, 1.0, -82)]     # hai tuong ao choang doi xung hai ben cong, giua hoc tuong
KEEP = at(-28.1, 85.5, GZ, -70).inverted()           # khoang san truoc cong khong trong cay cu (yard.py lat lai phan nay)
KEEPM = [(-29.80, 89.09), (-27.86, 79.75)]


def in_bay(x, y, m=0):
    """Trong khoang san chua cho cong vang?"""
    p = KEEP @ V3((x, y, GZ))
    return (-3.2 - m < p.x < 3.1 + m and -.50 - m < p.y < 3) or (-6.2 - m < p.x < -3 and .1 - m < p.y < 3.4) or any(max(abs(x - a), abs(y - b_)) < .72 + m for a, b_ in KEEPM)


# ================================================================== builder luoi co dinh chung (to bong muot)
class G:
    def __init__(self):
        self.v, self.f, self.m, self.uv, self.s = [], [], [], [], []

    def quadmesh(self, P, mat, closed=True, smooth=True, out=None, tip=False, cap0=False):
        """P: danh sach vong diem (cung so diem). Tu chon chieu mat ra ngoai (hoac theo out)."""
        n, k0 = len(P[0]), len(self.v)
        for r in P:
            self.v += [tuple(p) for p in r]
        nk = n if closed else n - 1
        mi = len(P) // 2
        a, b_, c = P[mi - 1], P[mi], sum((V3(p) for p in P[mi]), V3()) / n
        score = 0
        for k in range(nk):
            k1 = (k + 1) % n
            nn = (V3(a[k1]) - V3(a[k])).cross(V3(b_[k]) - V3(a[k]))
            score += nn.dot(V3(out) if out is not None else V3(a[k]) - c)
        flip = score < 0
        fm = mat if callable(mat) else None
        T = TILE[mat if fm is None else fm(0, 0)]
        us = [0]
        ref = P[mi]
        for k in range(nk):
            us.append(us[-1] + (V3(ref[(k + 1) % n]) - V3(ref[k])).length / T)
        vv = 0
        for i in range(len(P) - 1):
            v1 = vv + (V3(P[i + 1][0]) - V3(P[i][0])).length / T
            for k in range(nk):
                k1 = (k + 1) % n
                q = [k0 + i * n + k, k0 + i * n + k1, k0 + (i + 1) * n + k1, k0 + (i + 1) * n + k]
                u = [(us[k], vv), (us[k + 1], vv), (us[k + 1], v1), (us[k], v1)]
                if tip and i == len(P) - 2:
                    q, u = q[:3], u[:3]
                if flip:
                    q.reverse(); u.reverse()
                self.f.append(q)
                self.m.append(mat if fm is None else fm(i, k))
                self.s.append(smooth)
                for t in u:
                    self.uv += t
            vv = v1
        if cap0:
            q = [k0 + k for k in range(n)]
            if not flip:
                q.reverse()
            self.f.append(q); self.m.append(mat if fm is None else fm(0, 0)); self.s.append(False)
            for k in range(n):
                self.uv += (math.cos(k), math.sin(k))

    def tri(self, pts, mat):
        k = len(self.v)
        self.v += [tuple(p) for p in pts]
        self.f.append(tuple(range(k, k + len(pts)))); self.m.append(mat); self.s.append(False)
        self.uv += (0, 0, 1, 0, 1, 1, 0, 1)[:2 * len(pts)]

    def tube(self, pts, rad, n, mat, tip=False, cap0=False):
        """Ong theo duong gay khuc, vong noi lien nhau."""
        pts = [V3(p) for p in pts]
        P, side = [], None
        for i, p in enumerate(pts):
            d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
            if side is None:
                side = d.cross(V3((0, 1, 0)) if abs(d.y) < .8 else V3((1, 0, 0))).normalized()
            side = (side - d * side.dot(d)).normalized()
            w = d.cross(side)
            r = rad[i]
            P.append([p + (side * math.cos(a) + w * math.sin(a)) * r for a in (j * math.tau / n for j in range(n))])
        self.quadmesh(P, mat, tip=tip, cap0=cap0)

    def finish(self, name, col, mesh_only=False):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        used = sorted(set(self.m))
        for i in used:
            me.materials.append(M[i])
        lut = {a: i for i, a in enumerate(used)}
        me.polygons.foreach_set("material_index", [lut[i] for i in self.m])
        me.polygons.foreach_set("use_smooth", self.s)
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", self.uv)
        me.update()
        return me if mesh_only else place(name, me, col)


VOID = add("VOID", flat("HoodVoid", (.003, .004, .005), 0, 1))
CLOAK = add("CLOAK", material("CloakStone", plain * .86, big * .4 + fine * .35, 3, .85), 3)
CHAIN = add("CHAIN", flat("OldChain", (.085, .072, .058), 0, .5, .55))


def frac(x):
    return x - math.floor(x)


def hsh(*a):
    return frac(math.sin(sum(k * c for k, c in zip(a, (12.9898, 78.233, 37.719)))) * 43758.5453)


# ================================================================== anh ve rieng cho vung nay (so ngau nhien rieng)
RN = np.random.default_rng(77)


def nz(beta, lo=1, n=N, k=1, hi=1e9):
    """Noise lap lai duoc 0..1; k > 1: keo dai theo truc doc."""
    f = np.fft.fftfreq(n) * n
    fx, fy = np.meshgrid(f, f)
    r = np.hypot(fx, fy * k)
    a = np.fft.ifft2(np.fft.fft2(RN.standard_normal((n, n))) * np.where((r >= lo) & (r <= hi), np.maximum(r, 1) ** -beta, 0)).real
    p, q = np.percentile(a, (1, 99))
    return np.clip((a - p) / (q - p), 0, 1)


def img(name, a, data=False):
    """Luu anh co kich thuoc bat ky (hang 0 = day anh), co the kem alpha."""
    h, w, c = a.shape
    im = bpy.data.images.new(name, w, h, alpha=c == 4)
    if data: im.colorspace_settings.name = "Non-Color"
    px = np.ones((h, w, 4), np.float32)
    px[..., :c] = np.clip(a, 0, 1)
    im.pixels.foreach_set(px.ravel())
    im.filepath_raw, im.file_format = os.path.join(TEX, name + ".png"), "PNG"
    im.save(); im.pack()
    return im


def imat(name, col, height, s, rough, cut=None, emit=0):
    """Vat lieu tu anh mau (kem alpha neu cut) va ban do cao."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    L, t = nt.links.new, nt.nodes.new("ShaderNodeTexImage")
    t.image = img(name + "_color", col)
    L(t.outputs[0], p.inputs["Base Color"])
    if height is not None:
        tn, nm = nt.nodes.new("ShaderNodeTexImage"), nt.nodes.new("ShaderNodeNormalMap")
        tn.image = img(name + "_normal", normal_map(height, s), True)
        L(tn.outputs[0], nm.inputs["Color"]); L(nm.outputs[0], p.inputs["Normal"])
    if cut:
        g = nt.nodes.new("ShaderNodeMath")
        g.operation, g.inputs[1].default_value = "GREATER_THAN", cut
        L(t.outputs[1], g.inputs[0]); L(g.outputs[0], p.inputs["Alpha"])
    if emit:
        L(t.outputs[0], p.inputs["Emission Color"]); p.inputs["Emission Strength"].default_value = emit
    p.inputs["Roughness"].default_value = rough
    return m


def tint(name, base, k, rough=None, metal=None):
    """Ban sao vat lieu co san, nhan mau k (dung chung anh)."""
    m = M[base].copy(); m.name = name
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    src = next(l.from_socket for l in nt.links if l.to_socket == p.inputs["Base Color"])
    if rough is not None: p.inputs["Roughness"].default_value = rough
    if metal is not None: p.inputs["Metallic"].default_value = metal
    if max(k) > 1:                                                       # glTF bo he so mau > 1: nuong thang vao anh
        im = src.node.image
        a = np.empty(len(im.pixels), np.float32); im.pixels.foreach_get(a)
        a = a.reshape(im.size[1], im.size[0], -1)[..., :3]
        a = np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4) * np.array(k)
        src.node.image = img(name + "_color", np.where(a <= .0031308, a * 12.92, 1.055 * np.clip(a, 1e-6, 1) ** (1 / 2.4) - .055))
        return m
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type, mx.blend_type, mx.inputs[0].default_value = "RGBA", "MULTIPLY", 1
    mx.inputs[7].default_value = (*k, 1)
    nt.links.new(src, mx.inputs[6]); nt.links.new(mx.outputs[2], p.inputs["Base Color"])
    return m


def blur(a, r):
    """Lam mo tron bang FFT (lap lai duoc)."""
    n, m = a.shape
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(m)[None]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (math.pi * r) ** 2 * (fx ** 2 + fy ** 2))).real


def flag_tex():
    """Da lat xanh xam mon: mat duc tho da nhan, lom cham, nut chi, vet reu va cat bam."""
    a, b_, c, d = nz(1.8, 2), nz(1.7, 5, hi=70), nz(1.2, 30), nz(1.5, 3)
    rd = 1 - np.abs(nz(1.8, 6, hi=120) * 2 - 1)                       # song da
    pit = np.clip((.075 - nz(1.7, 8, hi=80)) / .10, 0, 1)
    ch = nz(1.7, 3)
    hair = np.clip(1 - np.abs(ch - .5) / .007, 0, 1) * np.clip((nz(1.7, 2) - .55) * 6, 0, 1)
    ht = .60 * a + .34 * b_ + .15 * rd + .050 * c - .15 * pit - .16 * hair
    cav = ht - blur(ht, 7)
    t = np.clip(.42 * a + .24 * b_ + .12 * rd + .22 * c, 0, 1)
    col = ramp(t, (.170, .200, .228), (.345, .388, .424))
    col *= (1 + np.clip(cav * 3.0, -.36, .34) - .20 * pit - .50 * hair)[..., None]
    ms = np.clip((d * .8 + c * .2 - .74) * 6, 0, .7)[..., None]
    col = col * (1 - ms) + ramp(c, (.050, .056, .030), (.135, .135, .066)) * ms
    col *= 1 - np.clip(nz(1.8, 2) * 1.5 - 1.0, 0, .30)[..., None]
    return imat("FlagStone", col, ht, 8, .72)


def relief_field(w=1024, h=512):
    """Phu dieu nap mo da mon: hinh nguoi nam cam kiem, vien chuoi hat va chu co hai ben. Tra ve do cao 0..1."""
    y, x = np.mgrid[0:h, 0:w]
    x, y = x / w * 2.7, y / h * 1.35 - .675            # met, tam doc = 0
    z = np.zeros((h, w))

    def up(d, r, k):                                   # d: khoang cach toi truc, r: ban kinh, k: cao
        np.maximum(z, k * np.sqrt(np.clip(1 - (d / r) ** 2, 0, 1)), out=z)

    def seg(ax, ay, bx, by):
        t = np.clip(((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
        return np.hypot(x - ax - t * (bx - ax), y - ay - t * (by - ay)), t
    up(np.maximum(np.abs(x - .44) / .85, np.abs(y) / 1.25), .20, .32)                             # goi
    hw = np.interp(x, [.58, .66, .84, 1.2, 1.9, 2.32, 2.36], [.04, .23, .25, .185, .215, .25, .0])   # than ao
    fold = .5 + .5 * np.cos(y / np.maximum(hw, .02) * 9 + 1.3 * np.sin(x * 3.1))
    body = np.where((x > .58) & (x < 2.36), np.sqrt(np.clip(1 - (y / np.maximum(hw, .01)) ** 2, 0, 1)) * (.50 + .20 * fold * ss_(1.0, 1.5, x)), 0)
    np.maximum(z, body, out=z)
    up(np.hypot((x - .45) / 1.15, y), .115, .85)                                                  # dau trum mu
    for s in (-1, 1):                                                                             # tay chap tren chuoi kiem
        d, _ = seg(.74, s * .21, 1.02, s * .19); up(d, .055, .72)
        d, _ = seg(1.02, s * .19, 1.10, s * .02); up(d, .05, .80)
    d, _ = seg(1.00, 0, 1.14, 0); up(d, .030, .95)
    d, _ = seg(1.16, -.15, 1.16, .15); up(d, .026, .95)
    d, t = seg(1.16, 0, 2.16, 0); up(d, .042 * (1 - .5 * t), .92)
    e = np.minimum(np.minimum(x, 2.7 - x), .675 - np.abs(y))                                      # vien ngoai
    np.maximum(z, .42 * np.clip(1 - np.abs(e - .055) / .022, 0, 1) ** .5, out=z)
    for s in (-1, 1):                                                                             # hang chu co: net doc, net cheo
        rr = random.Random(5 + s)
        cx = .26
        while cx < 2.45:
            wd = rr.uniform(.035, .07)
            for _ in range(rr.choice((2, 3, 3))):
                a, b_ = (cx + rr.uniform(-wd, wd), rr.choice((-.05, 0, .05))), (cx + rr.uniform(-wd, wd), rr.choice((-.05, .05)))
                if math.hypot(a[0] - b_[0], a[1] - b_[1]) < .03: b_ = (a[0], -a[1] + .001 if a[1] else .05)
                d, _ = seg(a[0], s * .455 + a[1], b_[0], s * .455 + b_[1]); up(d, .012, .40)
            cx += wd * 2 + .045
    n1, n2 = nz(1.6, 2)[:h, :w], nz(1.1, 8)[:h, :w]
    wear = np.clip(1.25 - 1.15 * n1, .18, 1)                                                      # cho mon phang, cho con sac
    return z * wear, n1, n2


def ss_(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def tomb_tex():
    z, n1, n2 = relief_field()
    c = nz(.7, 40)[:512, :1024]
    ht = z * 1.25 + n1 * .14 + n2 * .10 + c * .03
    t = np.clip(.40 * n1 + .40 * n2 + .20 * c, 0, 1)
    col = ramp(t, (.185, .214, .240), (.37, .408, .440)) * (.72 + .75 * z)[..., None]
    ms = (np.clip((nz(1.6, 3)[:512, :1024] - .64) * 4, 0, .6) * np.clip(1.1 - 1.6 * z, 0, 1))[..., None]
    col = col * (1 - ms) + ramp(c, (.055, .055, .026), (.15, .14, .062)) * ms
    m = imat("TombRelief", col, ht, 9, .76)
    return m, z


def twig_tex():
    """4 chum canh con mam bi gio keo ve mot phia (o 2x2), alpha cat vien."""
    n, A, C = 1024, np.zeros((1024, 1024)), np.zeros((1024, 1024, 3))
    pts = []                                     # x, y, ban kinh, do sang

    def stroke(P, r0, r1, b_):
        L = 0
        for (ax, ay), (bx, by) in zip(P, P[1:]):
            L += math.hypot(bx - ax, by - ay)
        s = 0
        for (ax, ay), (bx, by) in zip(P, P[1:]):
            l_ = math.hypot(bx - ax, by - ay); k = max(1, int(l_ / .7))
            for i in range(k):
                t = i / k
                r = r0 + (r1 - r0) * (s + l_ * t) / max(L, 1)
                pts.append((ax + (bx - ax) * t, ay + (by - ay) * t, r, b_))
            s += l_
    rr = random.Random(3)
    leaves = []

    def branch(x, y, a, L, r, lv, bend):
        P, k = [(x, y)], max(3, int(L / 26))
        for i in range(k):
            a += bend / k + rr.gauss(0, .07)
            x, y = x + math.cos(a) * L / k, y + math.sin(a) * L / k
            P.append((x, y))
        stroke(P, r, max(.75, r * .45), rr.uniform(.75, 1.2))
        if lv < 3:
            m = {0: 8, 1: 5, 2: 2}[lv]
            for i in range(m):
                u = .10 + .88 * (i + rr.random() * .8) / m
                q = u * k; j = min(k - 1, int(q)); t = q - j
                px, py = P[j][0] + (P[j + 1][0] - P[j][0]) * t, P[j][1] + (P[j + 1][1] - P[j][1]) * t
                aa = math.atan2(P[j + 1][1] - P[j][1], P[j + 1][0] - P[j][0])
                sg = -1 if i % 2 else 1
                branch(px, py, aa + sg * rr.uniform(.35, .75), L * rr.uniform(.34, .56) * (1.2 - .65 * u), max(.95, r * .62), lv + 1, -sg * rr.uniform(.1, .5))
        if lv >= 2 and rr.random() < LEAFY[cell]:
            leaves.append((P[-1][0], P[-1][1], a + rr.gauss(0, .7), rr.uniform(17, 30), rr.random()))
    LEAFY = (.02, .09, .20, .05)
    for cell in range(4):
        ox, oy = cell % 2 * 512, cell // 2 * 512
        k0, l0 = len(pts), len(leaves)
        branch(ox + 256, oy + 3, math.pi / 2 + rr.gauss(0, .05), 415, 2.9, 0, rr.choice((-.35, .35)))
        pts[k0:] = [p for p in pts[k0:] if ox + 4 < p[0] < ox + 507 and oy + 1 < p[1] < oy + 507]
        leaves[l0:] = [p for p in leaves[l0:] if ox + 33 < p[0] < ox + 479 and oy + 33 < p[1] < oy + 479]
    P = np.array(pts)
    ix, iy = np.floor(P[:, 0]).astype(int), np.floor(P[:, 1]).astype(int)
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            X, Y = np.clip(ix + dx, 0, n - 1), np.clip(iy + dy, 0, n - 1)
            c = np.clip(P[:, 2] + .5 - np.hypot(X + .5 - P[:, 0], Y + .5 - P[:, 1]), 0, 1)
            np.maximum.at(A, (Y, X), c)
    g = nz(.8, 20)
    C[:] = ramp(g, (.075, .083, .098), (.190, .205, .235))
    yy, xx_ = np.mgrid[0:n, 0:n] + .5
    for x, y, a, L, t in leaves:
        x0, x1, y0, y1 = max(0, int(x - 32)), int(x + 32), max(0, int(y - 32)), int(y + 32)
        X, Y = xx_[y0:y1, x0:x1] - x, yy[y0:y1, x0:x1] - y
        u, v = (X * math.cos(a) + Y * math.sin(a)) / L, (-X * math.sin(a) + Y * math.cos(a)) / L
        k = np.clip((.21 * np.clip(np.sin(np.clip(u, 0, 1) ** .8 * math.pi), 0, 1) ** .8 - np.abs(v - .10 * np.sin(u * 3))) * L + .5, 0, 1) * (u > 0) * (u < 1)
        A[y0:y1, x0:x1] = np.maximum(A[y0:y1, x0:x1], k)
        cl = np.array((.060, .062, .026)) * (1 - t) + np.array((.21, .135, .035)) * t if t > .6 else np.array((.050, .060, .030)) * (.7 + t)
        q = (k > .2)[..., None]
        C[y0:y1, x0:x1] = np.where(q, cl * (.8 + .4 * (v[..., None] > 0)), C[y0:y1, x0:x1])
    return np.dstack([C, A])


FLAGST = add("FLAGST", flag_tex(), 2.4)
_m, RELIEF = tomb_tex()
TOMBREL = add("TOMBREL", _m, 1)
TOMBST = add("TOMBST", tint("TombStone", FLAGST, (1.26, 1.28, 1.32)), 2.4)      # da mo: bat sang trang ro hon da lat
DARKST, DARKPL = add("DARKST", tint("StoneShade", STONE, (.60, .65, .62)), 4), add("DARKPL", tint("PlainShade", PLAIN, (.62, .66, .62)), 3)
DUSKST, DUSKPL = add("DUSKST", tint("StoneDusk", STONE, (.20, .23, .22)), 4), add("DUSKPL", tint("PlainDusk", PLAIN, (.21, .23, .22)), 3)
PALEST = add("PALEST", tint("PaleStatue", CLOAK, (1.55, 1.48, 1.28)), 3)
STEEL = add("STEEL", tint("OldSteel", PLAIN, (1.0, 1.0, .97), .50, .5), 1.1)
_m = plant("PlantTwig", (1, 1, 1))
next(n for n in _m.node_tree.nodes if n.type == "TEX_IMAGE").image = img("PlantTwig_color", twig_tex())
next(n for n in _m.node_tree.nodes if n.type == "MATH" and n.operation == "GREATER_THAN").inputs[1].default_value = .28
TWIG = add("TWIG", _m)
FLAG2, FLAG3 = add("FLAG2", tint("FlagStoneB", FLAGST, (.78, .81, .84)), 2.4), add("FLAG3", tint("FlagStoneC", FLAGST, (.95, .92, .87)), 2.4)
DARKFLAG = add("DARKFLAG", tint("FlagShade", FLAGST, (.45, .47, .46)), 2.4)
GALEBARK = add("GALEBARK", tint("GaleBark", BARK, (3.5, 3.75, 3.85)), 1.2)


# ================================================================== tuong trum mu
def lerptab(tab, x):
    for a, b_ in zip(tab, tab[1:]):
        if x <= b_[0]:
            t = max(0, (x - a[0]) / (b_[0] - a[0])); t = t * t * (3 - 2 * t) * .6 + t * .4
            return [p + (q - p) * t for p, q in zip(a[1:], b_[1:])]
    return tab[-1][1:]


def hood(g, c, k=1.0, n=28, m=15, mat=None, soft=False):
    """Mu trum nhon co mieng ho that: cac cung nhon quat tu vien truoc ra sau gay quanh truc ngang o co. c: tam co."""
    mat = PLAIN if mat is None else mat
    c = V3(c)
    #      goc    cao    rong  lui y
    tab = [(-.44, 1.20, .40, -.30), (-.33, 1.37, .52, -.26), (-.14, 1.60, .585, -.17), (.04, 1.70, .61, -.09), (.22, 1.52, .625, -.02), (.55, 1.16, .63, .03),
           (1.0, .95, .61, .06), (1.5, .82, .56, .06), (2.0, .72, .46, .02)]
    if soft:             # ban tron, thap hon cho tuong nho
        tab = [(-.44, 1.22, .42, -.24), (-.33, 1.32, .50, -.22), (-.14, 1.38, .55, -.15), (.04, 1.36, .58, -.08), (.22, 1.29, .59, -.02), (.55, 1.12, .60, .03)] + tab[6:]

    def sec(ph, sw=1, sh=1, dy=0, rip=0):
        h, w, y0 = lerptab(tab, ph)
        d, ring = V3((0, math.sin(ph), math.cos(ph))), []
        for i in range(n + 1):
            t = i / n * 2 - 1
            u = 1 - abs(t)
            x = math.copysign((1 - u ** 2.2) ** .82 * (.76 + .24 * math.sin(min(1, u / .42) * math.pi / 2)), t)
            f = 1 + rip * math.sin(ph * 11 + 2.2 * u + (1.1 if t > 0 else 0))
            ring.append(c + (V3((x * w * sw * f, y0 + dy, 0)) + d * h * sh * u * (1 + (f - 1) * .6)) * k)
        return ring
    P = [sec(-.44 + 2.44 * (i / m) ** 1.25, rip=.045 * ss(.05, .3, i / m)) for i in range(m + 1)]
    g.quadmesh(P, mat)
    rim = P[0]
    g.tube([p + V3((0, -.02, 0)) * k for p in rim], [.062 * k] * (n + 1), 6, mat)
    lin = [rim, sec(-.44, .93, .965, .07), sec(-.44, .90, .945, .20)]
    g.quadmesh(lin, mat, closed=False)
    deep = [sec(-.44, .90, .945, .20), sec(-.40, .86, .92, .42)]
    g.quadmesh(deep, VOID, closed=False)
    q = deep[-1]
    g.quadmesh([[q[i], q[n - i]] for i in range(n // 2 + 1)], VOID, closed=False, out=(0, -1, 0))


def pleat(w, sharp=.8):
    """Nep vai: song tron, khe sau."""
    return abs(math.sin(math.pi * w)) ** sharp


def robed(q):
    """Tuong gac hoc tuong: manh, trum mu nhon, tay chap truoc nguc, cao ~3.45 m, nhin ve -Y. Ve vao G."""
    n = 36
    ths = [k * math.tau / n for k in range(n)]
    tab = [(0, .60, .50), (.2, .52, .44), (.9, .42, .36), (1.7, .36, .29), (2.2, .37, .27), (2.5, .36, .25), (2.66, .27, .21), (2.78, .18, .17)]
    P = []
    for i in range(11):
        z = 2.78 * i / 10
        rx, ry = interp(tab, z)
        A = .34 * (1 - ss(0, 2.7, z)) + .10
        ring = []
        for t in ths:
            f = 1 - A * .62 + A * pleat(t * 9 / math.tau + .25 * math.sin(2 * t + 1) + .05 * z)
            ring.append(V3((rx * f * math.cos(t), ry * f * math.sin(t), z)))
        P.append(ring)
    q.quadmesh(P, CLOAK)
    P = []
    for i in range(8):           # ao choang ngan trum ca tay, he truoc nguc
        t = i / 7
        ring = []
        for a in ths:
            fr = max(0, -math.sin(a)) ** 5
            f = 1 - .06 * t + .17 * t * (pleat(a * 9 / math.tau + .4 * math.sin(2 * a + 1), 1.2) - .3)
            ring.append(V3(((.18 + .235 * math.sin(t * 1.5) + .05 * t) * f * math.cos(a), (.17 + .19 * math.sin(t * 1.5) + .05 * t) * f * math.sin(a) - .01,
                            2.84 - .08 * t - t * t * (1.12 - .26 * fr + .10 * math.sin(2 * a + 1)))))
        P.append(ring)
    P.append([p * .94 + V3((0, 0, .17)) for p in P[-1]])
    q.quadmesh(P, CLOAK)
    q.tube([(.30 * math.cos(a), .25 * math.sin(a) - .04, 2.70 + .03 * math.sin(2 * a)) for a in (i * math.tau / 14 for i in range(15))], [.07] * 15, 5, PLAIN)
    hood(q, (0, -.02, 2.72), .60, 20, 9, CLOAK, soft=True)
    for s in (-1, 1):           # hai ban tay tho ra khoi ao, dat tren chuoi kiem
        q.tube([(s * .15, -.30, 1.93), (s * .10, -.46, 1.93 + s * .05), (s * .02, -.565, 1.93 + s * .05), (-s * .055, -.60, 1.92 + s * .05), (-s * .07, -.55, 1.91 + s * .05)], [.085, .075, .068, .062, .03], 8, PLAIN)
    b = lambda x0, x1, y0, y1, z0, z1: q.quadmesh([[V3((x, y, z)) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))] for z in (z0, z1)], PLAIN, smooth=False, cap0=True)
    b(-.065, .065, -.61, -.55, .0, 1.68); b(-.25, .25, -.63, -.53, 1.66, 1.74); b(-.035, .035, -.61, -.55, 1.74, 2.10); b(-.06, .06, -.63, -.53, 2.08, 2.18)
    q.tube([(0, 0, -.10), (0, 0, .04)], [.64, .64], 12, PLAIN)


# ================================================================== cay gio thoi
def tree(seed, size, limbs=5, br=7, tw=6, leaves=.3, leaf_s=1.0, lean=.35, wp=1.0, fork=.25, rm=.011, mats=(OLIVE, OLIVE, OCHRE, BARK), xmax=99):
    """Cay gio thoi: than cong, che thap, canh toe nhieu huong roi luon theo gio +X, nhanh con min.
    -> (mesh than canh to, mesh canh nho + la)."""
    r = random.Random(seed)
    T, F = G(), G()

    def path(p, d, L, k, pull, jit, lift=0):
        pts, ds, ph = [p], [d], r.random() * 6.28
        a, b_ = r.gauss(0, 1), r.gauss(0, 1)
        for i in range(k):
            wob = math.sin(ph + i * 5.2 / k)
            d = (d + V3((pull * (.5 + i / k), 0, lift)) + V3((r.gauss(0, .4), a * wob + r.gauss(0, .4), b_ * wob + r.gauss(0, .4))) * jit).normalized()
            p = p + d * L / k
            pts.append(p); ds.append(d)
        return pts, ds

    def at_(pts, ds, u):
        x = min(len(pts) - 1.001, u * (len(pts) - 1)); i = int(x)
        return pts[i].lerp(pts[i + 1], x - i), ds[i + 1]

    def side(d, sgn, up):
        """Huong re nhanh: lech sang ben so voi canh me."""
        a = d.cross(V3((r.gauss(0, .35), .45, 1)))
        a = a.normalized() if a.length > .05 else V3((0, 1, 0))
        b_ = a.cross(d)
        f = r.gauss(0, .6)
        return ((a * math.cos(f) + b_ * math.sin(f)) * sgn + V3((.12, 0, up))).normalized()

    def leafat(p, d):
        dd = (d + V3((r.gauss(.2, .5), r.gauss(0, .6), r.gauss(-.1, .5)))).normalized()
        leaf(F, p, dd, r.uniform(.06, .11) * leaf_s, .1, r.choice(mats))

    def ribbon(pts, w):
        d = (pts[-1] - pts[0]).normalized()
        o = d.cross(V3((r.gauss(0, .35), 1, r.gauss(0, .35)))).normalized() * w
        for i in range(len(pts) - 2):
            a, b_ = 1 - .75 * i / (len(pts) - 1), 1 - .75 * (i + 1) / (len(pts) - 1)
            F.tri([pts[i] - o * a, pts[i] + o * a, pts[i + 1] + o * b_, pts[i + 1] - o * b_], BARK)
        F.tri([pts[-2] - o * .5, pts[-2] + o * .5, pts[-1]], BARK)

    def twigs(pts, ds, L, rad):
        for j in range(tw):
            u = .12 + .88 * (j + r.random() * .7) / tw
            p, d = at_(pts, ds, u)
            l_ = L * r.uniform(.30, .55) * (1.1 - .55 * u)
            q, dq = path(p, (d * .75 + side(d, 1 if j % 2 else -1, .05) * .75).normalized(), l_, 3, .10 * wp, .13)
            ribbon(q, max(rad * .42, rm))
            for i in range(3):
                p2, d2 = at_(q, dq, .25 + .25 * i + .2 * r.random())
                e_ = p2 + (d2 * .8 + side(d2, 1 if i % 2 else -1, .0) * .7).normalized() * l_ * r.uniform(.25, .5)
                ribbon([p2, e_], rm * .8)
                if r.random() < leaves: leafat(p2.lerp(e_, r.uniform(.3, 1)), d2)
            if r.random() < leaves: leafat(q[-1], dq[-1])
            lt = l_ * r.uniform(.9, 1.3)
            if q[2].x < xmax: twigs_end(F, q[2], dq[-1], lt)

    def branches(pts, ds, L, rr, n, u0):
        for j in range(n):
            u = u0 + (1 - u0) * (j + r.random() * .6) / n
            p, d = at_(pts, ds, u)
            l_ = L * r.uniform(.40, .62) * (1.15 - .6 * u)
            rad = max(rr[min(len(rr) - 1, int(u * (len(rr) - 1)))] * .55, rm * 1.4)
            q, dq = path(p, (d * .7 + side(d, 1 if j % 2 else -1, .12) * .8).normalized(), l_, 5, .09 * wp, .10, .01)
            T_ = [rad * (1 - .8 * i / 5) for i in range(6)]
            F.tube(q, T_, 3, BARK, tip=True)
            twigs(q, dq, l_, rad)
    R0 = size * .029
    trunk, dt = path(V3((0, 0, -.4)), V3((lean, r.gauss(0, .06), 1)).normalized(), size * .85, 10, .045 * wp, .055)
    rt = [R0 * (1 - .86 * (i / 10) ** .8) for i in range(11)]
    T.tube(trunk, rt, 8, BARK, tip=True)
    branches(trunk, dt, size * .5, rt, max(3, br // 2), .55)
    for i in range(limbs):
        u = fork + (.86 - fork) * i / max(1, limbs - 1) + r.uniform(-.03, .03)
        p, d = at_(trunk, dt, u)
        az = i * 2.4 + r.random() * .7
        out = V3((math.cos(az) * .8 + .35, math.sin(az), .25 + .25 * r.random())).normalized()
        L = size * (.66 - .34 * u) * r.uniform(.85, 1.1)
        q, dq = path(p, (d * .55 + out * .85).normalized(), L, 7, .075 * wp, .085, .02)
        rad = rt[min(10, int(u * 10))] * .66
        rr = [rad * (1 - .84 * (j / 7) ** .85) for j in range(8)]
        T.tube(q, rr, 5, BARK, tip=True)
        branches(q, dq, L, rr, br, .16)
    for i in range(5):          # re noi
        a = i * 1.257 + r.random() * .5
        T.tube([(0, 0, .5), (size * .07 * math.cos(a), size * .07 * math.sin(a), .05), (size * .15 * math.cos(a), size * .15 * math.sin(a), -.35)],
               [size * .024, size * .018, .02], 5, BARK)
    return T.finish("WindTree%d" % seed, None, True), F.finish("WindTreeFoliage%d" % seed, None, True)


# ================================================================== cay bat theo gio: than cong chu S, canh dai tuon ve +X
def smooth_(P, n):
    """Duong cong Catmull-Rom qua cac diem dieu khien, n doan deu."""
    P = [V3(p) for p in P]
    Q = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out = []
    for i in range(n + 1):
        u = i / n * (len(P) - 1); j = min(len(P) - 2, int(u)); t = u - j
        a, b_, c, d = Q[j:j + 4]
        out.append((b_ * 2 + (c - a) * t + (a * 2 - b_ * 5 + c * 4 - d) * t * t + (b_ * 3 - a - c * 3 + d) * t ** 3) / 2)
    return out


def limb(g, pts, rad, n, mat=GALEBARK, seed=0, knob=.14, tip=True):
    """Ong noi vong co buou, tiet dien khong tron deu."""
    P, side = [], None
    for i, p in enumerate(pts):
        d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        side = d.cross(V3((0, 1, 0)) if abs(d.y) < .8 else V3((1, 0, 0))) if side is None else side - d * side.dot(d)
        side.normalize(); w = d.cross(side)
        P.append([p + (side * math.cos(a) + w * math.sin(a)) * rad[i] * (1 + knob * noise.noise(V3((seed + math.cos(a) * 1.1, math.sin(a) * 1.1, i * .55))) * 1.6) for a in (j * math.tau / n for j in range(n))])
    g.quadmesh(P, mat, tip=tip)


def gale(seed, stems, size=1.0, dens=1.0, leaves=.20, w=1.15, twig=1.55, fan=.0):
    """Cay gio giat. stems: (cac diem dieu khien, ban kinh goc, ban kinh ngon, so canh, dai canh, u bat dau canh).
    Than, canh lon, canh vua: ong that; canh con: dai manh vuot nhon; vai chiec la o dau. -> (mesh than canh, mesh canh con + la)."""
    r, T, F = random.Random(seed), G(), G()
    LC = [CELL["leaf_olive"][0], CELL["leaf_olive"][1], CELL["leaf_olive"][0], CELL["leaf_ochre"][0]]

    def at_(P, u):
        x = max(0, min(len(P) - 1.001, u * (len(P) - 1))); i = int(x)
        return P[i].lerp(P[i + 1], x - i), (P[i + 1] - P[i]).normalized()

    def run(p, d, L, k, e, pull, jit):
        """Di tu p theo d, gio keo dan ve huong +X ngang len goc e; hoi gay khuc."""
        t, P, ph = V3((math.cos(e), r.gauss(0, .20), math.sin(e))).normalized(), [p], r.random() * 6.28
        for i in range(k):
            d = (d.lerp(t, pull) + V3((r.gauss(0, jit), r.gauss(0, jit), r.gauss(0, jit) + .10 * math.sin(ph + i * 1.9)))).normalized()
            p = p + d * L / k; P.append(p)
        return P

    def turn(d, a):
        return Matrix.Rotation(a, 3, V3((r.gauss(0, .45), -1, r.gauss(0, .45))).normalized()) @ d

    def rib(P, h):
        """Dai manh vuot nhon, be rong dung de nhin ngang luon thay net."""
        o = (P[-1] - P[0]).cross(V3((r.gauss(0, .3), -1, r.gauss(0, .3)))).normalized() * h
        n = len(P) - 1
        for i in range(n - 1): F.tri([P[i] - o * (1 - .8 * i / n), P[i] + o * (1 - .8 * i / n), P[i + 1] + o * (1 - .8 * (i + 1) / n), P[i + 1] - o * (1 - .8 * (i + 1) / n)], GALEBARK)
        q = o * (1 - .8 * (n - 1) / n)
        F.tri([P[-2] - q, P[-2] + q, P[-1]], GALEBARK)

    def leaf_(p, d):
        d = (d + V3((.25, r.gauss(0, .5), r.gauss(-.15, .5)))).normalized()
        L = r.uniform(.09, .15) * size
        o = d.cross(V3((r.gauss(0, .7), -1, r.gauss(0, .7)))).normalized() * L * .30
        x, y, a, b_ = r.choice(LC)
        u0, u1, v0, v1 = (x + 4) / 2048, (x + a - 4) / 2048, 1 - (y + b_ - 2) / 2048, 1 - (y + 4) / 2048
        quad(F, [p - o, p + o, p + d * L + o, p + d * L - o], [(u0, v0), (u1, v0), (u1, v1), (u0, v1)], PLANTDARK)

    def twigs(P, L, e, h):
        """Canh con va soi toc doc theo mot canh vua."""
        m = max(2, int(L / (.26 * size) * dens))
        for i in range(m):
            u = .14 + .86 * (i + r.random() * .8) / m
            p, d = at_(P, u)
            sg = 1 if i % 2 else -1
            l_ = min(1.0 * size, L * r.uniform(.30, .52)) * (1.15 - .5 * u)
            q = run(p, turn(d, sg * r.uniform(.25, .62)), l_, 3, e + sg * r.uniform(.05, .32), .20, .07)
            rib(q, h)
            for j in range(max(1, round(l_ / (.17 * size) * twig))):
                p2, d2 = at_(q, r.uniform(.12, .95))
                d3 = turn(d2, r.choice((-1, 1)) * r.uniform(.22, .60))
                k = p2 + d3 * l_ * r.uniform(.28, .55)
                rib([p2, k] if l_ < .45 else [p2, p2.lerp(k, .5) + V3((0, 0, .02 * r.gauss(0, 1))), k + V3((.05, 0, .02)) * l_], h * .78)
                if r.random() < leaves: leaf_(k, d3)
            if r.random() < leaves * 1.5: leaf_(q[-1], d)

    def child(P, L, rad, n, e):
        for j in range(n):
            u = .14 + .84 * (j + r.random() * .7) / n
            p, d = at_(P, u)
            sg = 1 if j % 2 else -1
            l_ = L * r.uniform(.36, .58) * (1.22 - .70 * u)
            q = run(p, turn(d, sg * r.uniform(.30, .70)), l_, 4, e + sg * r.uniform(.05, .35), .20, .08)
            rr = max(.017 * size, rad * (1 - .75 * u) * .60)
            limb(T, q, [rr * (1 - .82 * i / 4) for i in range(5)], 3, seed=j)
            twigs(q, l_, e + sg * .12, .0105 * w)
        twigs(P[-4:], L * .42, e, .0105 * w)
    for si, (ctrl, r0, r1, nl, LL, u0) in enumerate(stems):
        n = max(9, len(ctrl) * 3)
        P = smooth_(ctrl, n)
        P = [p + V3([noise.noise(p * .9 + V3((seed, a * 7, 0))) * .12 * size for a in range(3)]) * min(1, i / 3) for i, p in enumerate(P)]
        rad = [r0 + (r1 - r0) * (i / n) ** .75 for i in range(n + 1)]
        if ctrl[0][2] < .1: rad[0] *= 1.7; rad[1] *= 1.22                 # goc loe
        limb(T, P, rad, 9 if r0 > .16 else 7, seed=seed + si * 3.3)
        for j in range(nl):
            u = u0 + (.97 - u0) * (j + r.random() * .55) / nl
            p, d = at_(P, u)
            sg = -1 if j % 3 == 1 else 1                                  # da so toa len phia tren, canh thu ba dam ngang duoi gio
            e = fan + (r.uniform(.42, .85) if sg > 0 else r.uniform(.02, .32))
            L = LL * r.uniform(.75, 1.15) * (1.15 - .55 * (u - u0) / (1 - u0))
            q = run(p, turn(d, sg * r.uniform(.30, .75)), L, 7, e, .13, .07)
            rb = rad[min(n, int(u * n))] * .62
            limb(T, q, [max(.015 * size, rb * (1 - .86 * (i / 7) ** .85)) for i in range(8)], 5, seed=seed + j)
            child(q, L, rb, max(3, int(L / (.60 * size) * dens)), e)
        child(P[int(n * max(u0, .55)):], LL * .85, r1 * 1.8, max(3, int(4 * dens)), fan + .5)
        if ctrl[0][2] < .1:
            for i in range(5):                                            # re noi bam dat
                a = i * 1.257 + r.random() * .6
                L = r0 * r.uniform(4, 6.5)
                limb(T, smooth_([V3(ctrl[0]) + V3((0, 0, .75 * size)), V3(ctrl[0]) + V3((L * .35 * math.cos(a), L * .35 * math.sin(a), .42)), V3(ctrl[0]) + V3((L * math.cos(a + .2), L * math.sin(a + .2), .02))], 4), [r0 * .60, r0 * .55, r0 * .42, r0 * .28, r0 * .1], 6, seed=i)
    return T.finish("GaleTree%d" % seed, None, True), F.finish("GaleTreeFoliage%d" % seed, None, True)


def trees():
    # cong vao va suon trai cong: giu nguyen kieu cu
    kinds = [tree(1, 6.4, 4, 5, 5, .25, lean=.42, wp=2.2), tree(2, 6.8, 4, 5, 5, .2, lean=.25, wp=1.8), tree(3, 5.6, 4, 4, 5, .2, lean=.5, wp=2.4)]
    tall = tree(14, 14.5, 5, 5, 5, .12, lean=.16, wp=1.7, fork=.42, rm=.018)
    near = tree(9, 5.2, 4, 5, 5, .75, 1.0, lean=.3, wp=.8, mats=(OCHRE, OLIVE, OLIVE, GRASS))
    # hang cay sau san tron ben trai: cay dan dau dai, cap doi gan san, cay cong
    lead = gale(51, [([(0, 0, -.4), (.45, .1, 1.5), (1.5, 0, 3.1), (3.2, -.1, 4.5), (5.3, 0, 5.7), (7.2, .1, 6.6), (9.0, 0, 7.8), (10.4, 0, 9.0)], .28, .04, 10, 3.9, .30)], 1.0)
    pair = gale(52, [([(0, 0, -.4), (-.20, 0, 1.4), (.10, 0, 2.7), (1.0, .1, 3.7), (2.3, 0, 4.5), (3.6, 0, 5.7)], .16, .028, 6, 2.5, .36),
                     ([(.85, .2, -.4), (.80, .3, 1.1), (1.5, .3, 2.4), (2.9, .4, 3.4), (4.6, .5, 4.2), (6.0, .5, 5.3)], .15, .028, 7, 2.5, .32)], .95)
    bow = gale(53, [([(0, 0, -.4), (.5, 0, 1.3), (.35, 0, 2.5), (1.1, 0, 3.4), (2.4, 0, 3.8), (3.7, 0, 3.8)], .16, .028, 7, 2.2, .38)], .9)
    # cay lon nhieu than ben phai tuong, xoe rong toi tuong phai
    big_ = gale(54, [([(0, 0, -.4), (-.40, 0, 1.6), (.10, 0, 4.2), (.95, 0, 6.6), (1.20, 0, 8.6), (2.2, .1, 10.0), (4.6, .1, 11.3), (7.2, .1, 12.8)], .36, .045, 9, 4.4, .42),
                     ([(-.12, 0, 2.9), (.95, .1, 5.0), (3.1, .2, 7.2), (5.7, .3, 9.0), (8.6, .4, 10.4), (11.0, .4, 11.4)], .25, .04, 10, 4.2, .24),
                     ([(1.7, .5, -.4), (1.9, .5, 1.5), (2.9, .6, 3.2), (4.8, .7, 4.7), (7.2, .8, 5.9), (8.8, .8, 7.0)], .19, .035, 8, 3.2, .34),
                     ([(-1.5, 1.2, -.4), (-1.5, 1.2, 1.8), (-.8, 1.2, 3.8), (.5, 1.2, 5.6), (2.1, 1.2, 7.0)], .16, .03, 5, 2.5, .42)], 1.15, .95)
    # canh lon vuon vao goc tren trai gan cong
    reach = gale(55, [([(0, 0, -.4), (1.0, .5, 1.5), (2.3, 1.2, 3.3), (3.7, 1.7, 5.0), (5.2, 2.2, 6.5), (7.2, 2.5, 7.8)], .30, .045, 6, 3.6, .42),
                      ([(2.1, 1.1, 3.0), (3.8, 1.5, 4.0), (5.7, 1.9, 4.6), (7.5, 2.2, 5.3)], .13, .03, 6, 2.3, .16)], .9, .95, .22, .8)
    dead = gale(60, [([(0, 0, -.2), (-.06, 0, .5), (.09, .02, 1.05), (.04, 0, 1.55)], .055, .018, 4, .80, .36)], .5, .35, 0, .7, .35, .7)
    spots = [  # kieu, x, y, ti le, xoay
        (dead, -32.35, 68.9, 1.05, 0), (dead, -39.4, 62.9, .7, 140), (dead, -44.6, 80.4, .9, 70), (lead, -51.4, 92.6, .95, 0), (pair, -45.0, 94.2, 1.06, -3), (bow, -43.9, 98.8, 1.0, 3),
        (big_, -31.2, 100.2, 1.0, 0),
        (reach, -46.9, 67.6, 1.05, -4), (tall, -18.9, 66.6, .8, -50),
        (kinds[2], -44.8, 55.4, .95, -8), (kinds[1], -18.7, 79, 1.15, 4), (near, -42.9, 49.5, 1.12, 4)]
    for i, (k, x, y, s, rz) in enumerate(spots):
        for me, nm in zip(k, ("GardenTree_%02d", "GardenTreeFoliage_%02d")):
            place(nm % i, me, "Garden", (x, y, H(x, y)), (0, 0, math.radians(rz)), s)


def deadfall(g, pts, r0, seed=0):
    """Canh kho gay nam tren dat, vai nhanh cut."""
    r = random.Random(seed)
    P = smooth_([(x, y, H(x, y) + z) for x, y, z in pts], 9)
    limb(g, P, [r0 * (1 - .8 * i / 9) for i in range(10)], 6, seed=seed)
    for i in (2, 4, 5, 7):
        q, L = P[i], r.uniform(.3, .75)
        d = V3((r.uniform(-1, 1), r.uniform(-1, 1), r.uniform(.05, .6))).normalized()
        limb(g, [q, q + d * L * .5 + V3((0, 0, .02)), q + d * L + V3((r.gauss(0, .08), 0, .05))], [r0 * .4, r0 * .3, .006], 4, seed=i)


# ================================================================== cong baroque-gothic
def scroll(q, x, z, s, mir=1, w=.7, mat=PLAIN):
    """Cuon xoan chu S: xoan lon duoi, xoan nho tren, dua vao than ben trong."""
    pts = []
    for i in range(15):          # xoan duoi
        a = -math.pi * .5 + i * .52
        r = .12 + .040 * i
        pts.append((x + mir * (r * math.cos(a)) * s, z + (.62 + r * math.sin(a)) * s))
    last = pts[-1]
    end = (x - mir * 1.05 * s, z + 2.1 * s)
    for i in range(1, 7):
        t = i / 6
        pts.append((last[0] + (end[0] - last[0]) * t ** 1.7, last[1] + (end[1] - last[1]) * (1 - (1 - t) ** 1.6)))
    for (a, b_), (c, d) in zip(pts, pts[1:]):
        q.beam((a, 0, b_), (c, 0, d), w, .17 * s, mat)


def pilaster(q, x, y, w, d, h, s, ped=1.5):
    """Tru tuong co be nhieu lop va dau cot. y: mat tuong, s=-1 nho ra -Y."""
    c = y + s * d / 2
    for z0, hh, e, mt in ((-.4, .75, .42, PLAIN), (.35, .16, .30, PLAIN), (.51, ped - .75, .2, STONE), (ped - .24, .14, .36, PLAIN), (ped - .1, .1, .22, PLAIN)):
        q.box(x, c, z0, w + e, d + e, hh, mt)
    q.box(x, c, ped, w, d, h - ped - .7, PLAIN)
    q.box(x, c + s * .05, ped + .35, w * .5, d, h - ped - 1.5, STONE)
    for z0, hh, e in ((h - .7, .12, .14), (h - .58, .3, .04), (h - .28, .14, .2), (h - .14, .14, .34)):
        q.box(x, c, z0, w + e, d + e, hh, PLAIN)


def gatehouse(q, thick=3.2, panel=None, half=2.1, spring=4.9):
    """Goc: tam loi vao, z=0 mat dat, mat truoc -Y. Cao ~15 m."""
    q.round = True
    t = thick / 2
    q.arch_wall(8.0, half, spring, 9.2, thick, z0=-.5, frame=False)
    for s in (-1, 1) if panel is None else ():             # cong vang: khung, tru lam rieng trong portal()
        q.frame(2.1, 0, 4.9, s * (t + .10), .30, .24, PLAIN)
        q.frame(2.38, 0, 4.9, s * (t + .16), .16, .40, PLAIN)
        q.frame(2.62, 4.9, 4.9, s * (t + .05), .34, .16, STONE)
        q.box(0, s * (t + .22), 6.85, .55, .5, 1.0, PLAIN, 1.25)      # da khoa
        for x in (-3.35, 3.35):
            pilaster(q, x, s * t, .85, .42, 8.3, s)
        for x in (-2.32, 2.32):
            q.box(x, s * (t + .16), 4.62, .62, .55, .14, PLAIN)
            q.box(x, s * (t + .16), 4.76, .74, .66, .14, PLAIN)
    for x in (-2.1, 2.1) if panel is None else ():          # gio chi nho vao long cong
        for z0, h, e in ((-.4, 1.15, .42), (.75, .15, .56), (.9, .12, .3), (3.0, .14, .22), (3.14, .16, .40), (3.3, .1, .26)):
            q.box(x, 0, z0, e, thick - .1, h, PLAIN)
    for z0, h, e in ((8.3, .30, .55), (8.6, .16, .75), (8.76, .85, .45), (9.6, .16, .9), (9.76, .2, 1.25), (9.96, .14, 1.55), (10.1, .16, 1.2)):
        q.box(0, 0, z0, 8.0 + e, thick + e, h, PLAIN if h < .5 else STONE)
    for i in range(23):
        for s in (-1, 1):
            q.box((i - 11) * .39, s * (t + .36), 9.44, .2, .26, .17, PLAIN)
    # tang 1 cua dau hoi
    d = min(thick, 1.7)
    old = q.M
    q.M = old @ Matrix.Translation((0, 0, 10.25))
    q.box(0, 0, 0, 7.4, d + .5, .3, PLAIN)
    q.arch_wall(4.0, .5, 1.25, 2.35, d, z0=0, sill=.35, frame=False)
    q.box(0, 0, .3, 1.0, .5, 1.5, PLAIN)
    for s in (-1, 1):
        q.frame(.5, .35, 1.25, s * (d / 2 + .05), .14, .16, PLAIN)
        for x in (-1.75, -1.0, 1.0, 1.75):
            q.box(x, s * (d / 2 + .08), .3, .34, .26, 1.95, PLAIN)
            q.box(x, s * (d / 2 + .1), 2.1, .46, .36, .16, PLAIN)
        q.prism(0, s * (d / 2 - .1), .4, 1.35, .24, .14, 8, PLAIN)
        q.prism(0, s * (d / 2 - .1), 1.35, 1.65, .13, .05, 8, PLAIN)
        scroll(q, s * 2.75, .3, .92, s, d * .55)
        finial(q, s * 3.75, 0, .1, 3.5, .42)
        finial(q, s * 3.05, d * .3, .3, 1.7, .26)
    for z0, h, e in ((2.3, .14, .3), (2.44, .16, .65), (2.6, .12, .95), (2.72, .14, .5)):
        q.box(0, 0, z0, 4.0 + e, d + e, h, PLAIN)
    # tang 2
    q.box(0, 0, 2.8, 2.7, d * .75, 1.15, STONE)
    for s in (-1, 1):
        for x in (-1.15, 0, 1.15):
            q.box(x, s * d * .39, 2.85, .3, .16, 1.1, PLAIN)
        scroll(q, s * 1.85, 2.82, .5, s, d * .4)
        finial(q, s * 2.05, 0, 2.8, 1.7, .24)
        finial(q, s * 1.2, 0, 4.15, 1.25, .2)
    q.box(0, 0, 3.92, 3.0, d * .85, .12, PLAIN)
    q.box(0, 0, 4.04, 3.3, d, .14, PLAIN)
    pts = [(1.0 * math.cos(a), 4.16 + .55 * math.sin(a)) for a in (i * math.pi / 8 for i in range(9))]   # dau cung
    fr, bk = [(x, -d * .3, z) for x, z in pts], [(x, d * .3, z) for x, z in pts]
    q.hull([fr, bk] + [[fr[i], fr[(i + 1) % 9], bk[(i + 1) % 9], bk[i]] for i in range(9)], PLAIN)
    finial(q, 0, 0, 4.6, 1.5, .27)
    q.M = old
    if panel is not None:
        poly = [(-half, -.3)] + q.arch(half, spring) + [(half, -.3)]
        q.face([(x, -t + .45, z) for x, z in poly], (0, -1, 0), panel)


def coping(q, x0, x1, h, t, ruin=.0):
    """Go, may tuong va phien dinh vo le."""
    L, c = x1 - x0 + .04, (x0 + x1) / 2          # nho qua dau tuong 2 cm: khong trung mat
    q.box(c, 0, -.4, L, t + .36, .95, PLAIN)
    q.box(c, 0, .55, L, t + .2, .14, PLAIN)
    q.box(c, 0, h - .62, L, t + .16, .12, PLAIN)
    q.box(c, 0, h - .24, L, t + .3, .12, PLAIN)
    q.box(c, 0, h - .12, L, t + .55, .16, PLAIN)
    x = x0
    while x < x1 - .1:
        w = min(random.uniform(.7, 1.5), x1 - x)
        if random.random() > .18 + ruin:
            q.box(x + w / 2, random.gauss(0, .03), h + .04, w * .97, t * .8, random.uniform(.16, .34), PLAIN, .94)
        x += w


def buttress(q, x, h, t, w=.9, fin=3.6, s=.42):
    for z0, hh, e in ((-.4, 1.3, .3), (.9, .14, .42), (1.04, h - 1.4, 0), (h - .36, .16, .2), (h - .2, .28, .4)):
        q.box(x, 0, z0, w + e, t + .5 + e, hh, PLAIN)
    q.box(x, 0, h + .08, w * 1.15, t * .8, .55, PLAIN)
    q.box(x, 0, h + .63, w * 1.35, t * .95, .12, PLAIN)
    finial(q, x, 0, h + .75, fin, s)


def niche_wall(q, c, w, h, t, half=1.0, spring=4.1):
    """Doan tuong co hoc vom nong; mat truoc -Y."""
    old = q.M
    q.M = old @ Matrix.Translation((c, -t / 2 + .5, 0))
    q.round = True
    q.arch_wall(w, half, spring, h, 1.0, z0=-.4, sill=-.2, frame=False)
    q.frame(half, 0, spring, -.52, .2, .18, PLAIN)
    q.frame(half + .2, 0, spring, -.5, .1, .3, PLAIN)
    for x in (-half - .14, half + .14):
        q.box(x, -.5, spring - .14, .5, .42, .2, PLAIN)
    q.box(0, -.62, spring + half - .1, .34, .3, .6, PLAIN, 1.2)
    q.M = old
    q.box(c, t / 2 - (t - 1) / 2, -.4, w, t - 1, h + .4, STONE)
    # be tuong
    for z0, hh, e in ((-.4, .72, 1.62), (.32, .12, 1.46), (.44, .82, 1.18), (1.26, .1, 1.34), (1.36, .12, 1.50)):
        q.box(c, -t / 2 - .05, z0, e, e, hh, PLAIN)


def ruin(q, x0, x1, t, hf, base=-.8):
    """Tuong do: cac cot gach cao thap theo tung hang, hai lop truoc sau lech nhau. hf(x): cao do dinh."""
    for lay in (-1, 1):
        x = x0
        while x < x1 - .05:
            w = min(random.uniform(.25, .90), x1 - x)
            hh = max(.25, .21 * round((hf(x + w / 2) + random.uniform(-.45, .25) - (.25 if lay > 0 else 0)) / .21) + random.gauss(0, .05))
            y0, y1 = (-t / 2 * random.uniform(.88, 1.04), .02) if lay < 0 else (-.02, t / 2 * random.uniform(.85, 1.04))
            lo = [(x, y0, base), (x + w, y0, base), (x + w, y1, base), (x, y1, base)]
            hi = [(p[0], p[1], hh + random.uniform(-.26, .20)) for p in lo]
            q.hull([hi[:3], [hi[0], hi[2], hi[3]]] + [[lo[k], lo[(k + 1) % 4], hi[(k + 1) % 4], hi[k]] for k in range(4)], STONE)
            if random.random() < .42:
                slab(q, x + w / 2, (y0 + y1) / 2, hh + .16, w * .8, t * .42, .22, PLAIN, .16, random.gauss(0, 8), 5)
            x += w


PM = BAY @ Matrix.Translation((0, 1.5 * .74, 0)) @ Matrix.Scale(.74, 4)      # he cu cua gatehouse: mat tien y = -1.5
PHW, PSP = 2.25, 5.0                                 # nua be rong va chan vom cong vang


def walls(fig):
    q = B()
    t, h = 1.6, 6.3
    q.M = at(PX, 58.2, GZ)
    gatehouse(q)
    q.M = at(PX, 58, GZ)
    ND = 5.9
    niche_wall(q, -ND, 3.8, h, t)
    q.box(-ND, 0, h - .24, 3.8, t + .3, .12, PLAIN)
    q.box(-ND, 0, h - .12, 3.8, t + .55, .16, PLAIN)
    for k in range(4):
        q.box(-ND + (k - 1.5) * .95, 0, h + .04, .92, t * .8, random.uniform(.15, .32), PLAIN, .94)
    # ben phai: hoc tuong con dung, phan tren va dau ngoai do bac thang xuong mep vuc
    niche_wall(q, ND, 3.8, 5.25, t)
    for x0, x1, z1 in ((4.0, 4.95, 6.35), (4.95, 5.6, 5.95), (5.6, 6.35, 5.62), (6.35, 6.8, 5.38)):
        q.box((x0 + x1) / 2, random.gauss(0, .04), 5.2, x1 - x0, t * random.uniform(.9, 1), z1 - 5.2, STONE)
    q.box(4.45, 0, 6.33, .95, t + .45, .16, PLAIN); q.box(5.3, -.05, 5.94, .7, t * .9, .2, PLAIN, .93)
    ruin(q, 7.8, 8.9, t, lambda x: 4.3 - (x - 7.8) * 3.6, -3.0)
    for k in range(9):
        slab(q, random.uniform(5.2, 8.4), random.uniform(-2.3, -1.2), random.uniform(.1, .45), random.uniform(.4, .95), random.uniform(.35, .7), .36, STONE, .16, None, 15)
    for x0, x1 in ((-17.5, -7.8),):
        q.box((x0 + x1) / 2, 0, -.4, x1 - x0, t, h + .4, STONE)
        coping(q, x0, x1, h, t, .05)
    for x, fin, s in ((-8.3, 3.7, .42), (-14.4, 3.9, .42)):
        buttress(q, x, h, t, fin=fin, s=s)
    # dau tuong trai gay nham nho
    for s, x0, x1 in ((-1, 17.5, 21.6),):
        x, hh = x0, h
        while x < x1:
            w = random.uniform(.4, 1.3)
            hh = max(.4, min(hh * random.uniform(.80, 1.06) - w * random.uniform(.2, 1.3), h * (1 - .82 * (x - x0) / (x1 - x0)) + random.uniform(-.5, .5)))
            a, b_, d_ = s * x, s * (x + w), t / 2 * random.uniform(.8, 1)
            lo = [(a, -d_, -.8), (b_, -d_, -.8), (b_, d_, -.8), (a, d_, -.8)]
            hi = [(p[0], p[1], hh + random.uniform(-.35, .35) * min(1, w)) for p in lo]
            q.hull([lo, hi[:3], [hi[0], hi[2], hi[3]]] + [[lo[k], lo[(k + 1) % 4], hi[(k + 1) % 4], hi[k]] for k in range(4)], STONE)
            if random.random() < .55:
                slab(q, (a + b_) / 2, random.gauss(0, .2), hh + random.uniform(.05, .2), w * .8, random.uniform(.6, 1.2), .24, PLAIN, .18, None, 9)
            x += w
    for s in (-1, 1):
        place("GateWarden", fig, "Garden", (PX + s * ND, 57.12, GZ + 1.50), (0, 0, -s * .22), .96)

    q.finish("GardenWalls", "Garden")

    # tuong phai, mat nhin ve -X: da toi, chi mat dung cong vang giu mau thuong
    q, h2 = B(), 6.9
    q.M = at(WX, 79, GZ, -90)       # x dia phuong = 79 - y
    lx = lambda y: 79 - y
    for y0, y1 in ((78.2, 82.75), (88.6, 96.5)):
        q.box((lx(y0) + lx(y1)) / 2, 0, -.5, y1 - y0, t, h2 + .5, STONE)
        coping(q, lx(y1), lx(y0), h2, t, .05)
    for y, fin, s in ((78.42, 3.6, .46), (81.6, 2.8, .36), (89.75, 2.8, .36), (93.4, 3.0, .38), (96.2, 3.6, .42)):
        buttress(q, lx(y), h2, t, fin=fin, s=s)
    for y in (79.95, 91.40):      # hoc mu tren tuong, sau hai tuong canh cong
        old = q.M
        q.M = old @ Matrix.Translation((lx(y), 0, 0))
        q.frame(.80, .7, 3.9, -t / 2 - .08, .24, .2, PLAIN)
        q.box(0, -t / 2 - .1, .62, 2.3, .35, .16, PLAIN)
        q.M = old
    coping(B(), -5.90, -2.9, 4.6, 1.3)                           # bo di, chi de giu day so ngau nhien: phan tuong do ben duoi khong doi hinh
    ks = K()
    # doan nam (y 62..78) do nat, cao nhat 2.6 m: de camera 7 thay tuong Nguoi Canh An
    ruin(q, lx(78.25), lx(76.9), t, lambda x: 2.4 + (lx(76.9) - x) * 2.9)
    ruin(q, lx(76.9), lx(62.3), t, lambda x: min(2.35, 1.55 + .95 * math.sin(x * .9 + 1.2) + .5 * math.sin(x * 2.3)) * min(1, .35 + (lx(62.3) - x) * .4))
    for y, hh in ((64.3, 1.7), (70.2, 2.2), (75.6, 2.3)):       # goc tru tuong con sot
        z, i = -.45, 0
        while z < hh:
            e, h_ = (1.0 if z < .5 else .72), .42 + .10 * hsh(y, i)
            for s in (-1, 1):
                if z + h_ > hh and s > 0: break
                block(ks, q.M @ tilt(lx(y) + .04 * hsh(i, y) - .02, s * (t + .5 * e) * .26, z, 0, 0, (hsh(y, i, s) - .5) * 5), .62 + .62 * e, (t + .5 * e) * .52 - .015, h_ - .012, DARKFLAG, .035, .016, .45, i * 7 + int(y) + s, 2)
            z += h_; i += 1
    for k in range(34):                                          # gach vo truoc chan tuong
        s_ = random.uniform(.25, .8)
        slab(q, lx(random.uniform(62.5, 77.8)), -random.uniform(.9, 2.9) ** 1.0, random.uniform(.12, .2) + s_ * .35, s_ * 1.3, s_, s_ * .6, random.choice((STONE, PLAIN)), .16, None, 13)
    ruin(q, lx(99.6), lx(96.5), t, lambda x: h2 * ss(lx(99.9), lx(96.3), x) ** .8)
    q.M = PM
    n0, u = len(q.f), len(q.uv)
    gatehouse(q, 3.0, VOID, PHW, PSP)
    q.face([(x, 1.1, z) for x, z in [(-PHW, -.3)] + q.arch(PHW, PSP) + [(PHW, -.3)]], (0, 1, 0), STONE)      # lung cong: xay bit
    for i in range(n0, len(q.f)):                                # dai gach qua hep nhin nhu ngoac vuong: doi sang da tron
        P = [q.v[j] for j in q.f[i]]
        n = 2 * len(P)
        if q.m[i] == STONE and all(max(p[a] for p in P) - min(p[a] for p in P) < .62 for a in (0, 1)):
            q.m[i] = PLAIN
            q.uv[u:u + n] = [c * TILE[STONE] / TILE[PLAIN] for c in q.uv[u:u + n]]
        u += n
    q.m = [{STONE: DARKST, PLAIN: DARKPL}.get(m, m) if i < n0 else m for i, m in enumerate(q.m)]
    for i, f in enumerate(q.f):                                  # dau hoi huong ra loi vao: trong anh goc gan nhu den
        P = [V3(q.v[j]) for j in f[:3]]
        if (P[1] - P[0]).cross(P[2] - P[0]).normalized().y < -.6 and P[0].y < 84.4: q.m[i] = {DARKST: DUSKST, DARKPL: DUSKPL}.get(q.m[i], q.m[i])
    q.finish("GardenWallsRight", "Garden"); ks.finish("GardenWallStubs", "Garden")
    portal()


def chain(g, pts, link=.40, r=.055, mat=None):
    """Xich mat to doc duong gay khuc."""
    mat = CHAIN if mat is None else mat
    pts = [V3(p) for p in pts]
    seg = [(b_ - a).length for a, b_ in zip(pts, pts[1:])]
    tot, step = sum(seg), link * .74
    n = max(1, int(tot / step))
    at_ = lambda s: next((pts[i].lerp(pts[i + 1], (s - sum(seg[:i])) / seg[i]) for i in range(len(seg)) if s <= sum(seg[:i + 1]) + 1e-6), pts[-1])
    for k in range(n):
        a, b_ = at_(k * tot / n), at_((k + 1) * tot / n)
        c, d = (a + b_) / 2, (b_ - a).normalized()
        e = d.cross(V3((0, 1, 0)) if abs(d.y) < .9 else V3((1, 0, 0))).normalized()
        w = d.cross(e)
        if k % 2:
            e, w = w, -e
        P = []
        for i in range(6):
            t = i * math.tau / 6 + .52
            x, y = math.copysign(abs(math.cos(t)) ** .8, math.cos(t)), math.copysign(abs(math.sin(t)) ** .8, math.sin(t))
            cc = c + d * x * link * .47 + e * y * link * .27
            nr = (d * x + e * y).normalized()
            P.append([cc + (nr * math.cos(u) + w * math.sin(u)) * r for u in (j * math.tau / 3 + .4 for j in range(3))])
        P.append(P[0])
        g.quadmesh(P, mat)


def interp(tab, z):
    for a, b_ in zip(tab, tab[1:]):
        if z <= b_[0]:
            t = (z - a[0]) / (b_[0] - a[0]); t = t * t * (3 - 2 * t) * .5 + t * .5
            return [p + (q - p) * t for p, q in zip(a[1:], b_[1:])]
    return tab[-1][1:]


# ================================================================== bui am: cac tam mo mem
def dust():
    def mat(name, col, k, wall=False):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree
        nt.nodes.clear()
        N_ = lambda t: nt.nodes.new("ShaderNode" + t)
        L = nt.links.new
        out, mx, em, tr, uv, gr, geo, ns, cam = (N_(t) for t in ("OutputMaterial", "MixShader", "Emission", "BsdfTransparent", "UVMap", "TexGradient", "NewGeometry", "TexNoise", "CameraData"))
        uv.uv_map = "UVMap"
        gr.gradient_type = "SPHERICAL"
        L(uv.outputs[0], gr.inputs[0]); L(geo.outputs["Position"], ns.inputs["Vector"])
        ns.inputs["Scale"].default_value, ns.inputs["Detail"].default_value = .55, 4

        def rng_(sock, a, b_, c, d):
            n = N_("MapRange"); n.interpolation_type = "SMOOTHSTEP"
            L(sock, n.inputs["Value"])
            for key, v in (("From Min", a), ("From Max", b_), ("To Min", c), ("To Max", d)): n.inputs[key].default_value = v
            return n.outputs[0]
        sp, dt, face = N_("SeparateXYZ"), N_("VectorMath"), N_("Math")
        dt.operation, face.operation = "DOT_PRODUCT", "ABSOLUTE"
        L(geo.outputs["Position"], sp.inputs[0]); L(geo.outputs["Normal"], dt.inputs[0]); L(geo.outputs["Incoming"], dt.inputs[1]); L(dt.outputs["Value"], face.inputs[0])
        fac = k
        for sock in (rng_(gr.outputs[1], 0, .8, 0, 1), rng_(ns.outputs[0], .30, .68, .30, 1), rng_(cam.outputs["View Distance"], 3, 10, 0, 1), rng_(sp.outputs["Z"], GZ + .02, GZ + .75, 0, 1),
                     rng_(sp.outputs["X"], WX - .5, WX - 1.8, 0, 1) if wall else None, rng_(face.outputs[0], .12, .5, 0, 1)):
            if sock is None: continue
            n = N_("Math"); n.operation = "MULTIPLY"
            L(sock, n.inputs[0])
            if isinstance(fac, float): n.inputs[1].default_value = fac
            else: L(fac, n.inputs[1])
            fac = n.outputs[0]
        em.inputs[0].default_value = (*col, 1)
        L(fac, mx.inputs[0]); L(tr.outputs[0], mx.inputs[1]); L(em.outputs[0], mx.inputs[2]); L(mx.outputs[0], out.inputs[0])
        m.surface_render_method = "BLENDED"
        return m
    m1, m2, m3 = mat("DustWarm", (.098, .104, .090), .24), mat("DustBrown", (.120, .124, .102), .32), mat("DustGold", (.150, .138, .088), .22)
    m4 = mat("DustLow", (.120, .110, .080), .34)
    # vat lieu, x, y, nua rong, z tam, nua cao, xoay
    P_ = lambda u, v: tuple(BAY @ V3((u, v, 0)))[:2]
    cards = [(m1, -30.0, 47.5, 6, -.3, 2.2, 10), (m1, -24.5, 45, 6.5, -.6, 3.0, 0), (m1, -36, 64.6, 4.2, .2, 2.2, 0), (m1, -35.6, 69.5, 6, 0, 2.0, 8),
             (m4, -36.4, 93.4, 6.2, -.65, .85, -3), (m4, -41.6, 95.4, 4.0, -.55, .80, 6), (m4, -30.8, 95.6, 3.8, -.50, .80, -12),     # truoc be tuong: mong, thap (be con co tam rieng trong statue.py)
             (m2, *P_(.6, -2.0), 5.2, .2, 2.4, -88), (m3, *P_(0, -1.1), 3.6, .5, 2.5, -90), (m3, *P_(-.6, -3.2), 4.2, -.2, 1.7, -76),
             (m2, *P_(-4.6, -1.7), 3.6, 0, 1.9, -72), (m2, *P_(5.2, -3.3), 4.4, 0, 2.0, -84), (m2, -31.0, 74.4, 5.0, -.2, 1.7, -20)]
    dust_cards("FogVolumeRaysDust", cards[:7] + cards[-1:], [m1, m2, m3, m4])
    dust_cards("FogVolumeRaysPortalDust", cards[7:-1], [m1, m2, m3, m4])


def dust_cards(name, cards, mats):
    v, f, uv = [], [], []
    for m_, x, y, w, z, h, rz in cards:
        c, s = math.cos(math.radians(rz)) * w, math.sin(math.radians(rz)) * w
        f.append(tuple(range(len(v), len(v) + 4)))
        v += [(x - c, y - s, z - h), (x + c, y + s, z - h), (x + c, y + s, z + h), (x - c, y - s, z + h)]
        uv += [-1, -1, 1, -1, 1, 1, -1, 1]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    for m_ in mats: me.materials.append(m_)
    me.polygons.foreach_set("material_index", [mats.index(c[0]) for c in cards])
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv)
    me.update()
    o = place(name, me, "FX")
    o.visible_shadow = False


# ================================================================== loi da, mo, coc nhon
def clip(poly, m, n):
    out = []
    for a, b_ in zip(poly, poly[1:] + poly[:1]):
        da, db = (a - m).dot(n), (b_ - m).dot(n)
        if da <= 0: out.append(a)
        if da * db < 0: out.append(a.lerp(b_, da / (da - db)))
    return out


# ================================================================== khoi da mon: moi goc mat co phap tuyen rieng
class K:
    """Khoi da: canh vat duoc danh bong tron con mat lon van phang (phap tuyen dat tay)."""

    def __init__(self):
        self.v, self.f, self.uv, self.n, self.m = [], [], [], [], []

    def poly(self, P, Nr, UV, mat):
        g = sum(((P[i] - P[0]).cross(P[i + 1] - P[0]) for i in range(1, len(P) - 1)), V3())
        if g.length < 1e-9: return
        if g.dot(sum(Nr, V3())) < 0: P, Nr, UV = P[::-1], Nr[::-1], UV[::-1]
        k = len(self.v)
        self.v += [tuple(p) for p in P]; self.f.append(tuple(range(k, k + len(P)))); self.m.append(mat)
        self.n += [tuple(n) for n in Nr]
        for u in UV: self.uv += u

    def finish(self, name, col, mesh_only=False):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        used = sorted(set(self.m))
        for i in used: me.materials.append(M[i])
        lut = {a: i for i, a in enumerate(used)}
        me.polygons.foreach_set("material_index", [lut[i] for i in self.m])
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", self.uv)
        me.update()
        me.normals_split_custom_set(self.n)
        return me if mesh_only else place(name, me, col)


def steps(a, b_, r, seg):
    n = max(1, round((b_ - a - 2 * r) / seg))
    return [a] + [a + r + (b_ - a - 2 * r) * i / n for i in range(n + 1)] + [b_]


def block(k, M_, L, W, Hh, mat, r=.03, amp=.01, seg=.36, seed=0, chips=0, warp=None, skip=(), under=False):
    """Khoi da mon tam day tai goc M_: dai L (x), rong W (y), cao Hh; canh tron r, mat nhap nho amp, sut me chips cho."""
    rr = random.Random(seed)
    r = min(r, L * .3, W * .3, Hh * .45)
    a, b_ = L / 2, W / 2
    X, Y, Z = steps(-a, a, r, seg), steps(-b_, b_, r, seg * 1.2), [0, Hh - r, Hh]
    C = []
    for _ in range(chips):
        e = rr.random()
        C.append((V3((rr.choice((-a, a)), rr.uniform(-b_, b_), Hh)) if e < .35 else V3((rr.uniform(-a, a), rr.choice((-b_, b_)), Hh)), rr.uniform(.18, .34) * min(1, W * 1.6), min(rr.uniform(.022, .050) * min(1, W * 2), .8 * r)))
    so, uo, T = V3((seed * 3.17 % 91, seed * 1.73 % 57, 0)), (rr.random(), rr.random()), TILE[mat]
    R3, clamp = M_.to_3x3(), lambda x, q: max(-q, min(q, x))

    def vert(p, fn):
        c = V3((clamp(p.x, a - r), clamp(p.y, b_ - r), min(p.z, Hh - r)))
        d = p - c
        ed = (abs(d.x) > 1e-6) + (abs(d.y) > 1e-6) + (abs(d.z) > 1e-6) > 1
        n = d.normalized() if d.length > 1e-6 else fn
        q = c + n * r if ed else p
        t = amp * (noise.noise(q * 1.9 + so) + .5 * noise.noise(q * 5.1 + so))
        if ed: t -= r * .9 * max(0, noise.noise(q * 3.3 + so) + .1)
        for cc, R_, dp in C:
            w = 1 - (p - cc).length / R_
            if w > 0: t -= dp * min(1, w * 2.2); n = (n + (c - V3((0, 0, Hh * .5))).normalized() * .5 * w).normalized() if ed else n
        q = q + n * t
        if warp: q = warp(q)
        return M_ @ q, (R3 @ n).normalized()

    def grid(A, Bb, mk, fn, u):
        G_ = [[vert(mk(s, t), fn) for t in Bb] for s in A]
        for i in range(len(A) - 1):
            for j in range(len(Bb) - 1):
                c = [G_[i][j], G_[i + 1][j], G_[i + 1][j + 1], G_[i][j + 1]]
                st = [(A[i], Bb[j]), (A[i + 1], Bb[j]), (A[i + 1], Bb[j + 1]), (A[i], Bb[j + 1])]
                k.poly([p for p, _ in c], [n for _, n in c], [(uo[0] + (s + u) / T, uo[1] + (t + u * .37) / T) for s, t in st], mat)
    if "z" not in skip: grid(X, Y, lambda s, t: V3((s, t, Hh)), V3((0, 0, 1)), 0)
    if under: grid(X, Y, lambda s, t: V3((s, t, 0)), V3((0, 0, -1)), 0)             # mat day, cho khoi treo tren dau nguoi choi
    for g in (-1, 1):
        if "y" not in skip: grid(X, Z, lambda s, t, g=g: V3((s, g * b_, t)), V3((0, g, 0)), g * 1.3)
        if "x" not in skip: grid(Y, Z, lambda s, t, g=g: V3((g * a, s, t)), V3((g, 0, 0)), g * 2.1)


def flagst(k, P, M_, th, mat, c=.018, und=.0, rr=random, skirt=True):
    """Phien da da giac P (toa do 2D dia phuong), mat tren z = 0, day th, mep vat tron c."""
    n = len(P)
    P = [V3((p[0], p[1], 0)) for p in P]
    if sum(P[i].x * P[(i + 1) % n].y - P[(i + 1) % n].x * P[i].y for i in range(n)) < 0: P.reverse()
    en = [V3(((P[(i + 1) % n] - P[i]).y, -(P[(i + 1) % n] - P[i]).x, 0)).normalized() for i in range(n)]
    o = [(en[i - 1] + en[i]).normalized() if (en[i - 1] + en[i]).length > .1 else en[i] for i in range(n)]
    cen, R3, T = sum(P, V3()) / n, M_.to_3x3(), TILE[mat]
    a, u0, v0 = rr.random() * 6.28, rr.random(), rr.random()
    ca, sa, up = math.cos(a) / T, math.sin(a) / T, V3((0, 0, 1))
    uv = lambda p: (u0 + p.x * ca - p.y * sa, v0 + p.x * sa + p.y * ca)
    cc = [c * (1 + 1.2 * max(0, noise.noise(V3((p.x * 2.3 + u0 * 50, p.y * 2.3, v0 * 9))))) for p in P]
    A = [p - up * th for p in P]
    Bq = [p - up * cc[i] * .8 for i, p in enumerate(P)]
    Tq = [p - o[i] * cc[i] * 1.5 + up * und * noise.noise(V3((p.x * 1.7 + u0 * 30, p.y * 1.7, 0))) for i, p in enumerate(P)]
    ns, nc, nt = [R3 @ q for q in o], [(R3 @ (q * .75 + up * .55)).normalized() for q in o], [(R3 @ (q * .24 + up)).normalized() for q in o]
    W = lambda Q: [M_ @ q for q in Q]
    A_, B_, T_, U = W(A), W(Bq), W(Tq), (R3 @ up).normalized()
    for i in range(n):
        j = (i + 1) % n
        if skirt: k.poly([A_[i], A_[j], B_[j], B_[i]], [ns[i], ns[j], nc[j], nc[i]], [uv(P[i] + en[i] * th), uv(P[j] + en[i] * th), uv(P[j]), uv(P[i])], mat)
        k.poly([B_[i], B_[j], T_[j], T_[i]], [nc[i], nc[j], nt[j], nt[i]], [uv(P[i]), uv(P[j]), uv(Tq[j]), uv(Tq[i])], mat)
        k.poly([T_[i], T_[j], M_ @ cen], [nt[i], nt[j], U], [uv(Tq[i]), uv(Tq[j]), uv(cen)], mat)


def shard(rr, s, n=None):
    """Da giac manh vo co ~ s."""
    n = n or rr.choice((4, 5, 5, 6))
    a0, k = rr.random() * 6.28, rr.uniform(.55, .95)
    return [(s * .5 * rr.uniform(.72, 1.15) * math.cos(a0 + i * math.tau / n + rr.uniform(-.25, .25)), k * s * .5 * rr.uniform(.72, 1.15) * math.sin(a0 + i * math.tau / n + rr.uniform(-.25, .25))) for i in range(n)]


# ================================================================== loi lat da, go da, mo, manh vo
def hw_(y):
    """Nua be rong loi lat: thang 2.68, loe ra khi cham vanh san tron."""
    return 2.68 + .85 * ss(74.2, 77.6, y) + .07 * noise.noise(V3((y * .55, 3, 0)))


def flagstones(k):
    """Lat da khong deu: o Voronoi co trong so, mach day khit theo mot truong lech chung nen hai phien canh nhau luon khop."""
    V2, r = lambda x, y: Vector((x, y)), random.Random(41)
    y0, y1, S = 59.2, DISC[1] - DRO + 1.5, []
    for rad, tries in ((.74, 260), (.52, 700), (.36, 1500), (.25, 900)):      # to truoc, nho chen sau
        for _ in range(tries):
            y = r.uniform(y0, y1)
            p = V2(PX + r.uniform(-1, 1) * (hw_(y) - .1), y)
            if rad > .7 and r.random() < .35: continue
            if all((p - q).length > (rad + w) * r.uniform(.92, 1.0) for q, w in S): S.append((p, rad))

    def shift(p):
        a, b_ = V3((p.x * 1.5, p.y * 1.5, 0)), V3((p.x * 5.5, p.y * 5.5, 7))
        return V2(p.x + .085 * noise.noise(a) + .028 * noise.noise(b_), p.y + .085 * noise.noise(a + V3((40, 0, 0))) + .028 * noise.noise(b_ + V3((40, 0, 0))))
    for s, w in S:
        poly = [V2(s.x - 2, s.y - 2), V2(s.x + 2, s.y - 2), V2(s.x + 2, s.y + 2), V2(s.x - 2, s.y + 2)]
        for o, wo in S:
            d = o - s
            if o is not s and d.length < 3.2:
                poly = clip(poly, s + d * (.5 + (w * w - wo * wo) / (2 * d.length_squared)), d.normalized())
                if len(poly) < 3: break
        if len(poly) < 3: continue
        dx, big_ = abs(s.x - PX), w > .5
        if s.y < 60.0 and r.random() < .5: continue
        if dx > 1.7 and r.random() < .07: continue                       # mat phien: lo dat
        parts = [poly]
        if r.random() < (.50 if big_ else .10):                          # phien nut
            a = r.random() * 3.14
            nn, m = V2(math.cos(a), math.sin(a)), s + V2(r.gauss(0, .12), r.gauss(0, .12))
            parts = [clip(poly, m, nn), clip(poly, m, -nn)]
            if r.random() < .4:
                nn = V2(math.cos(a + 1.3), math.sin(a + 1.3)); parts = [parts[0], clip(parts[1], m, nn), clip(parts[1], m, -nn)]
        sink, tone = -.035 if r.random() < .10 else 0, r.choice((FLAGST, FLAGST, FLAGST, FLAG2, FLAG2, FLAG3))
        lift, tx, ty = r.gauss(0, .012), r.gauss(0, .55), r.gauss(0, .55)
        if sink or r.random() < .06: tx, ty = r.gauss(0, 2.4), r.gauss(0, 2.4)
        for q in parts:
            q = [p for i, p in enumerate(q) if (p - q[i - 1]).length > .03]
            if len(q) < 3: continue
            e_ = []
            for i, p in enumerate(q):
                nx = q[(i + 1) % len(q)]; m = max(1, round((nx - p).length / .27))
                e_ += [shift(p.lerp(nx, t / m)) for t in range(m)]
            e_ = [V2(PX + max(-hw_(p.y), min(hw_(p.y), p.x - PX)), max(y0 + .2, p.y)) for p in e_]
            e_ = [p for i, p in enumerate(e_) if (p - e_[i - 1]).length > .02]
            if len(e_) < 4: continue
            c = sum(e_, V2(0, 0)) / len(e_)
            ar = sum(e_[i].x * e_[(i + 1) % len(e_)].y - e_[(i + 1) % len(e_)].x * e_[i].y for i in range(len(e_))) / 2
            if abs(ar) < .025 or (c - V2(*DISC)).length < DRO - .55: continue
            m, sg, P = len(e_), 1 if ar > 0 else -1, []
            for i, p in enumerate(e_):                                    # co vao nua mach; goc bi mon tron hon
                d0, d1 = (p - e_[i - 1]).normalized(), (e_[(i + 1) % m] - p).normalized()
                n0 = V2(d0.y + d1.y, -d0.x - d1.x) * sg
                n0 = n0.normalized() if n0.length > .2 else V2(0, 0)
                g = .009 + .030 * max(0, noise.noise(V3((p.x * .9, p.y * .9, 21))) - .05) + .016 * max(0, 1 - d0.dot(d1))
                P.append(p - n0 * g - c)
            z = H(c.x, c.y) + .055 + lift + sink + r.gauss(0, .004)
            flagst(k, P, tilt(c.x, c.y, max(z, H(c.x, c.y) + .018), tx + r.gauss(0, .3), ty + r.gauss(0, .3)), .11, tone, .015, .008, r)


def kerbs(k):
    """Go da dai hai ben loi: khoi dai noi nhau, vai khoi lech, nga vao trong hoac vo doi; cuoi loi om ra vanh san."""
    r = random.Random(17)
    for s in (-1, 1):
        y, i = 60.75, 0
        while True:
            L = r.choice((r.uniform(1.0, 1.6), r.uniform(1.7, 2.7))) if y < 73.6 else r.uniform(.8, 1.15)
            ym = y + L / 2
            x = PX + s * (hw_(ym) + .21)
            if math.hypot(x - DISC[0], ym - DISC[1]) < DRO + .30: break
            yaw = 90 - math.degrees(math.atan2(s * (hw_(ym + .3) - hw_(ym - .3)), .6)) + r.gauss(0, 1.1)
            W, Hh, z = r.uniform(.36, .45), .50, H(x, ym) - .26 + r.gauss(0, .018)
            rx, ry, dx = r.gauss(0, 1.2), r.gauss(0, .7), r.gauss(0, .018)
            e = (s, i)
            if e in ((1, 3), (-1, 6)): rx, dx, z, yaw = 13, -s * .10, z - .03, yaw + s * 4       # nghieng vao trong
            if e in ((-1, 2),): ry, z = 4.5, z - .07                                             # lun mot dau
            if e == (-1, 4):                                                                      # mat khoi: chi con hai manh
                flagst(k, shard(r, .62), tilt(x - s * .25, ym - .3, H(x, ym) + .16, 9, -14, 30), .20, FLAGST, .03, 0, r)
                flagst(k, shard(r, .48), tilt(x + s * .1, ym + .45, H(x, ym) + .13, -12, 8, 80), .18, FLAGST, .03, 0, r)
            elif L > 2.2 and r.random() < .6:                                                    # vo doi, hai nua lech nhau
                t = r.uniform(.4, .6)
                for a, q in ((0, t), (t, 1)):
                    yy = y + L * (a + q) / 2
                    block(k, tilt(PX + s * (hw_(yy) + .21) + dx + r.gauss(0, .02), yy, z + r.gauss(0, .012), rx + r.gauss(0, 1), ry + r.gauss(0, 1.4), yaw + r.gauss(0, 1.6)), L * (q - a) - .025, W, Hh, FLAGST, .035, .018, .34, r.randrange(999), 2)
            else:
                block(k, tilt(x + dx, ym, z, rx, ry, yaw), L - .02, W, Hh, FLAGST, .035, .018, .34, r.randrange(999), 2)
            y += L + r.choice((.01, .02, .04, .09)); i += 1


TOMBS = [(-42.5, 69.0, 4.6, 2.3, 1), (-43.0, 75.4, 4.4, 2.2, -1), (-49.2, 71.6, 4.2, 2.1, 3), (-48.6, 84.4, 4.2, 2.1, 2), (-50.6, 78.6, 4.0, 2.0, -4),
         (-29.9, 67.0, 4.2, 2.2, -1), (-29.9, 73.0, 4.2, 2.2, 1.5), (-41.8, 92.2, 4.4, 2.1, 1), (-31.3, 93.2, 4.0, 1.9, -2), (-54, 67.2, 3.6, 1.9, 6)]


def tomb(k, x, y, L, W, rz, i=0):
    """Mo phien thap: be rong, bac, co that, nap day co go, khung noi va long khac phu dieu mon."""
    r = random.Random(300 + i)
    near = i in (0, 1, 5, 6)
    S = .40 if near else .8
    M_ = tilt(x, y, H(x, y) - r.uniform(.0, .05), r.gauss(0, .8), r.gauss(0, .8), rz)
    T_ = lambda z, x=0, y=0: M_ @ Matrix.Translation((x, y, z))
    sd = lambda: r.randrange(9999)
    block(k, T_(-.40), L + .86, W + .86, .52, TOMBST, .035, .014, S * 1.3, sd(), 4)
    block(k, T_(.09), L + .44, W + .44, .15, TOMBST, .028, .010, S * 1.3, sd(), 3)
    block(k, T_(.20), L - .02, W - .02, .20, TOMBST, .02, .006, S * 1.8, sd(), 0, None, ("z",))
    cut = {1: (.32, .10), 5: (-.55, -.14), 3: (.2, .2)}.get(i)            # nap vo lam hai: cho cat, do cheo
    halves = [(-1, 1, 0, 0)] if not cut else [(-1, cut[0], 0, 1), (cut[0], 1, 1, 0)]
    for h_, (u0, u1, c0, c1) in enumerate(halves):
        N_ = M_ if not cut else M_ @ tilt(0, 0, (-.035, .0)[h_], r.gauss(0, 1.2), (1.6, -.9)[h_], (0, 1.2)[h_])
        x0, x1 = u0 * L / 2 + (.02 if c0 else 0), u1 * L / 2 - (.02 if c1 else 0)

        def part(xa, xb, yc, w, z0, hh, rd, am, ch, sg=S):
            cx = (xa + xb) / 2

            def warp(p):                                                  # keo nghieng va lam nham canh vo
                t = max(0, min(1, (p.x + cx - x0) / (x1 - x0)))
                t = (t if c1 else 1 - t) ** 3
                yy = p.y + yc
                return V3((p.x + t * (cut[1] * yy * 1.5 + .07 * noise.noise(V3((yy * 2.4, 5, i))) + .03 * noise.noise(V3((yy * 8, h_, i)))), p.y, p.z))
            block(k, N_ @ Matrix.Translation((cx, yc, z0)), xb - xa, w, hh, TOMBST, rd, am, sg, sd(), ch, warp if cut else None)
        e = lambda v: (0 if c0 else v, 0 if c1 else v)
        part(x0 - e(.05)[0], x1 + e(.05)[1], 0, W + .10, .355, .06, .018, .004, 0, S * 1.6)
        part(x0 - e(.13)[0], x1 + e(.13)[1], 0, W + .26, .405, .135, .032, .004, 5 if near else 3)
        for g in (-1, 1): part(x0 + e(.04)[0], x1 - e(.04)[1], g * (W / 2 - .15), .22, .52, .085, .022, .006, 1)
        for g, c in ((-1, c0), (1, c1)):
            if not c: part(g * (L / 2 - .15) - .11, g * (L / 2 - .15) + .11, 0, W - .5, .52, .085, .022, .006, 0)
        nx, ny = (26, 12) if near else (12, 6)                            # long phu dieu: luoi noi theo ban do cao
        pw, ph = L - .5, W - .5
        a, b_ = max(-pw / 2, x0 + (.03 if c0 else 0)), min(pw / 2, x1 - (.03 if c1 else 0))
        nx = max(3, round(nx * (b_ - a) / pw))
        R3 = N_.to_3x3() @ V3((0, 0, 1))
        P, U = [], []
        for ix in range(nx + 1):
            for iy in range(ny + 1):
                px, py = a + (b_ - a) * ix / nx, ph * (iy / ny - .5)
                u, v = px / pw + .5, iy / ny
                if i % 2: u, v = 1 - u, 1 - v
                s_ = RELIEF[min(511, int(v * 511)), min(1023, int(u * 1023))]
                P.append(N_ @ V3((px, py, .560 + .045 * s_))); U.append((u, v))
        for ix in range(nx):
            for iy in range(ny):
                q = [ix * (ny + 1) + iy, (ix + 1) * (ny + 1) + iy, (ix + 1) * (ny + 1) + iy + 1, ix * (ny + 1) + iy + 1]
                k.poly([P[t] for t in q], [R3] * 4, [U[t] for t in q], TOMBREL)


def ledge(g, x, y, sx, sy, h, rz=0, seed=0, mat=None, n=20):
    """Tang da phang dinh, canh mon tung lop, to bong muot."""
    r = random.Random(seed)
    so, c, s = V3((seed * 5.3, seed * 1.9, 0)), math.cos(math.radians(rz)), math.sin(math.radians(rz))
    z0, tx, ty = H(x, y), r.gauss(0, .05), r.gauss(0, .05)
    P = []
    for t, k_ in ((-.55, 1.12), (.10, 1.04), (.38, 1.02), (.46, .95), (.72, .93), (.80, .86), (.95, .80), (1.0, .68), (1.01, .35), (1.0, 0)):
        ring = []
        for j in range(n):
            a = j * math.tau / n
            d = V3((math.cos(a), math.sin(a), 0))
            q = 1 + .34 * noise.noise(d * 1.4 + so) + .16 * noise.noise(d * 3.6 + so + V3((0, 0, t * 1.4))) + .05 * noise.noise(d * 9 + so + V3((0, 0, t * 5)))
            px, py = sx * k_ * q * d.x, sy * k_ * q * d.y
            pz = h * (t + .10 * noise.noise(V3((px, py, seed + 3.0)))) + (px * tx + py * ty) * max(0, t)
            ring.append(V3((x + px * c - py * s, y + px * s + py * c, z0 + pz)))
        P.append(ring)
    mt, nf, u = ROCK if mat is None else mat, len(g.f), len(g.uv)
    g.quadmesh(P, mt, tip=True)
    for i_, f in enumerate(g.f[nf:]):                    # ba vong trong cung: chieu anh thang tu tren xuong cho khoi tum
        if i_ >= n * (len(P) - 4):
            g.uv[u:u + 2 * len(f)] = [c_ / TILE[mt] for v in f for c_ in g.v[v][:2]]
        u += 2 * len(f)


# ================================================================== vu khi cam xuong dat
def blade(g, M_, tab, mat, t=.012):
    """Luoi dep tiet dien thoi: tab = (z, nua be rong)."""
    g.quadmesh([[M_ @ V3(p) for p in ((w, 0, z), (0, t * min(1, w / .02), z), (-w, 0, z), (0, -t * min(1, w / .02), z))] for z, w in tab], mat, smooth=False)


def pole(g, M_, L, r, bow=0, mat=None, seed=0):
    g.tube([M_ @ V3((bow * math.sin(math.pi * t) + .012 * noise.noise(V3((seed, t * 4, 0))), .012 * noise.noise(V3((seed, 9, t * 4))), L * t)) for t in (0, .22, .45, .7, 1)], [r * 1.08, r, r, r * .96, r * .9], 7, WOOD if mat is None else mat, cap0=False)
    q = M_ @ V3((0, 0, L))
    g.quadmesh([[q + (M_.to_3x3() @ V3((r * .95 * a * math.cos(j * math.tau / 7), r * .95 * a * math.sin(j * math.tau / 7), b_))) for j in range(7)] for a, b_ in ((1, -.09), (1.25, -.08), (1.25, 0), (.9, .03), (.05, .035))], IRON)


def spear(g, x, y, L, rx, ry, head=True, r=.026, kind=None, rz=0, seed=0):
    """Giao / kich / can gay cam nghieng. kind: 'leaf', 'halberd', None = can tron."""
    M_ = tilt(x, y, H(x, y) - .35, rx, ry, rz)
    kind = kind or ("leaf" if head else None)
    pole(g, M_, L, r, .03 * math.sin(seed * 2.1), None, seed)
    if kind == "leaf":
        blade(g, M_ @ Matrix.Translation((0, 0, L)), ((0, .016), (.10, .020), (.16, .050), (.26, .047), (.42, .026), (.55, .002)), STEEL)
    if kind == "halberd":
        blade(g, M_ @ Matrix.Translation((0, 0, L)), ((-.05, .022), (.10, .026), (.45, .012), (.62, .002)), STEEL)
        for s, tab in ((1, ((.02, .05), (.12, .07), (.20, .13), (.28, .21), (.31, .22))), (-1, ((.02, .035), (.10, .028), (.22, .004)))):
            g.quadmesh([[M_ @ V3((s * a, p * b_, L - .16 + q * h + (0 if s > 0 else -a * .25))) for p, q in ((1, 1), (-1, 1), (-1, -1), (1, -1))] for a, h in tab for b_ in (.014 * (1 - a / .33) + .002,)], STEEL, smooth=False)


def sword(g, x, y, L, rx, ry, rz=0, w=.032, z=None):
    """Kiem cam xuong dat: luoi, chan kiem cong nhe, chuoi quan, qua chuoi tron."""
    M_ = tilt(x, y, (H(x, y) if z is None else z) - .28, rx, ry, rz)
    blade(g, M_, ((0, w * .7), (L * .5, w * .9), (L, w)), STEEL, .009)
    g.tube([M_ @ V3((a * .155, 0, L + .012 + .012 * a * a)) for a in (-1, -.5, 0, .5, 1)], [.017, .012, .019, .012, .017], 6, IRON)
    g.tube([M_ @ V3((0, 0, L + q)) for q in (.02, .10, .17, .24)], [.016, .020, .019, .015], 6, WOOD)
    g.quadmesh([[M_ @ V3((R_ * math.cos(j * math.tau / 8), .7 * R_ * math.sin(j * math.tau / 8), L + q)) for j in range(8)] for R_, q in ((.012, .235), (.024, .245), (.031, .268), (.024, .29), (.004, .30))], IRON)


def pennant(q, g, x, y, L, rx, ry):
    """Cot manh co co rach nho bay theo gio +X."""
    M_ = tilt(x, y, H(x, y) - .3, rx, ry)
    pole(g, M_, L, .021, .05, None, 4)
    blade(g, M_ @ Matrix.Translation((0, 0, L)), ((0, .012), (.08, .030), (.24, .001)), IRON)
    r = random.Random(8)
    end, top = [.62, .86, .58, .74, .40], L - .10
    pt = lambda i, j: M_ @ V3((.02 + end[i] * j / 5, .07 * math.sin(j * 1.5 + i * .5) * j / 5, top - .50 * i / 4 * (1 - .25 * j / 5) - .10 * (j / 5) ** 2))
    for i in range(4):
        for j in range(5):
            if j > 2 and r.random() < .25: continue
            q.face([pt(i, j), pt(i, j + 1), pt(i + 1, j + 1), pt(i + 1, j)], (0, -1, 0), CLOTH)


def boulder(q, x, y, sx, sy, sz, rz=0, flat=.75, sink=.35, seed=0):
    """Tang da dep, canh goc, dinh bi cat phang."""
    q.M = tilt(x, y, H(x, y), random.gauss(0, 4), random.gauss(0, 4), rz)
    n, m = 11, 6
    P = []
    for i in range(m + 1):
        ph = -.9 + (math.pi / 2 + .9) * i / m
        ring = []
        for k in range(n):
            th = k * math.tau / n
            d = V3((math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph)))
            r = 1 + .30 * noise.noise(d * 1.7 + V3((seed * 7.3, x, y))) + .13 * noise.noise(d * 4 + V3((seed, 2, 5)))
            p = d * r
            p.z = min(p.z, flat + .10 * noise.noise(V3((p.x * 2, p.y * 2, seed))))
            ring.append((p.x * sx, p.y * sy, p.z * sz - sink * 0))
        P.append(ring)
    for i in range(m):
        for k in range(n):
            j = (k + 1) % n
            for t in ([P[i][k], P[i][j], P[i + 1][j]], [P[i][k], P[i + 1][j], P[i + 1][k]]):
                c = (V3(t[0]) + V3(t[1]) + V3(t[2])) / 3
                q.face(t, (c.x / sx, c.y / sy, c.z / sz), ROCK)
    q.M = Matrix()


BOULD = [(-41.3, 51.9, 2.1, 1.3, .75, 10), (-39.5, 50.6, 1.5, .8, .45, -12), (-38.3, 52.6, .95, .55, .42, 14), (-42.2, 54.7, 1.3, 1.1, 2.3, 20),
         (-40.4, 53.9, .6, .45, .35, 0), (-32.3, 51.4, 1.9, 1.0, .5, -8), (-30.3, 52.7, 1.8, 1.0, .6, 14), (-33.6, 53.2, .9, .45, .28, 5),
         (-31.7, 55.2, 1.0, .75, .95, 0), (-29.7, 54.7, 1.3, 1.1, 1.1, 30), (-39.0, 46.6, 1.7, 1.1, .5, 10), (-32.6, 46.8, 1.8, 1.2, .5, -20),
         (-29.9, 48.7, 1.7, 1.3, .7, 0), (-46.6, 55.6, 1.3, .9, .9, 0), (-20.4, 63.6, 1.8, 1.2, 1.5, 20), (-22.6, 65.0, 1.0, .8, .6, 0), (-18.6, 69.5, 1.4, 1.1, 1.1, 50), (-21.5, 74.5, 1.7, 1.2, .8, 0),
         (-34.2, 105.2, 1.8, 1.2, .8, 0)]
BEHIND = {(-20.4, 63.6): (-18.6, 63.8), (-22.6, 65.0): (-18.6, 72.6), (-21.5, 74.5): (-18.3, 75.6)}       # da nam sau tuong phai: nhuong cho khi tuong lui (BOULD giu so cu vi blocked() dung)
LEDGE = [(-56.6, 90.6, 3.6, 2.0, 1.25, 8), (-53.6, 93.8, 2.6, 1.5, .85, -12), (-58.4, 85.6, 2.4, 2.0, 1.0, 30), (-49.6, 97.4, 2.4, 1.3, .60, 5), (-55.6, 77.0, 2.0, 1.5, .8, 30), (-43.6, 103.6, 2.6, 1.3, .8, -5), (-54.6, 72.0, 1.5, 1.1, .55, 70),
         (-48.0, 107.0, 2.6, 1.4, .7, 10), (-39.2, 107.8, 2.0, 1.2, .5, -15), (-28.4, 107.0, 2.4, 1.5, .8, 20)]


def solids():
    q, k, g, r = B(), K(), G(), random.Random(63)
    flagstones(k); kerbs(k)
    for i, t in enumerate(TOMBS): tomb(k, *t, i)
    for i, (x, y, sx, sy, sz, rz) in enumerate(BOULD):
        x, y = BEHIND.get((x, y), (x, y))
        if y < 57: boulder(q, x, y, sx, sy, sz, rz, seed=i + 1)
        else: ledge(g, x, y, sx, sy, sz, rz, i + 1)
    for i, (x, y, sx, sy, sz, rz) in enumerate(LEDGE): ledge(g, x, y, sx, sy, sz, rz, 40 + i, None, 26)
    # cum giao, kich, kiem cam xuong dat
    for i, (x, y, L, rx, ry, kd) in enumerate(((-41.9, 77.9, 3.6, -3, 33, None), (-42.3, 78.1, 2.7, 2, -3, None), (-41.4, 78.3, 2.9, 5, -16, "leaf"),               # trai, sat san tron
                                (-30.75, 75.5, 4.3, 3, 7, None), (-31.0, 75.8, 4.7, -4, 15, "leaf"), (-30.5, 75.9, 3.5, 5, 33, None), (-31.3, 75.6, 3.1, -5, -9, "halberd"), (-31.5, 76.0, 2.2, 0, -34, None),
                                (-28.9, 78.3, 3.4, 3, 9, "leaf"), (-29.2, 78.6, 2.8, -5, -13, None), (-31.6, 90.9, 3.0, 3, 9, None), (-43.7, 90.35, 3.0, 4, 14, None), (-44.75, 91.0, 2.6, -3, -12, "leaf"),
                                (-44.9, 73.4, 2.9, 5, 21, None), (-46.2, 76.6, 2.5, 0, 12, "leaf"), (-49.6, 80.6, 2.7, 0, 15, None), (-28.6, 70.2, 3.2, 3, 10, "halberd"))):
        spear(g, x, y, L, rx, ry, False, .027, kd, r.uniform(-25, 25), i)
    for x, y, L, rx, ry, rz in ((-32.55, 74.6, 1.15, 5, -17, 20), (-32.75, 71.2, .95, -6, 12, -35), (-28.1, 74.85, 1.2, 4, 15, 10), (-45.7, 77.0, 1.1, 8, 14, 35), (-39.75, 70.85, 1.0, -7, -13, -15), (-39.2, 90.5, 1.1, 5, 14, 10),
                                (-33.35, 91.9, 1.15, -4, -12, 30), (-31.9, 75.3, 1.3, 0, 24, -10)):
        sword(g, x, y, L, rx, ry, rz)
    pennant(q, g, -29.5, 94.0, 4.2, -2, 4)
    deadfall(g, ((-32.86, 66.3, .20), (-32.95, 67.2, .31), (-33.3, 67.9, .14), (-33.6, 68.9, .07)), .075, 4)
    deadfall(g, ((-45.6, 70.6, .10), (-44.6, 71.4, .24), (-43.6, 71.6, .16), (-42.4, 72.2, .08)), .07, 7)
    # phien vo chong nghieng noi loi gap san, nua chon trong dat
    for x, y, s, z, rx, ry, rz in ((-39.15, 75.0, 1.25, .16, 11, -17, 20), (-39.65, 75.9, 1.05, .20, -14, -21, 70), (-39.0, 76.3, .95, .14, 8, 12, 130), (-39.9, 74.6, .75, .10, -7, 16, 200), (-39.5, 76.9, .70, .10, 14, 6, 15),
                                   (-32.5, 77.3, 1.0, .13, -10, 15, 50), (-32.1, 76.5, .7, .10, 9, -12, 110), (-41.2, 66.6, .9, .08, 6, 9, 30), (-45.95, 69.5, .9, .10, -8, 10, 75), (-45.6, 77.4, 1.1, .10, 9, -8, 10),
                                   (-29.0, 81.8, .9, .09, 5, 12, 40), (-31.6, 89.6, .9, .08, -6, 9, 160), (-40.4, 89.9, 1.0, .09, 8, 8, 95), (-28.2, 70.6, .8, .08, 8, -9, 5)):
        flagst(k, shard(r, s, 6), tilt(x, y, H(x, y) + z, rx, ry, rz), .17, FLAGST, .028, .01, r)
    # bia mo nho, chan cot gay va vun da ben trai be tuong
    for x, y, w, h, rx, ry, rz in ((-41.35, 95.6, .62, .95, -7, 9, 12), (-42.6, 96.9, .60, .80, 9, -12, 20), (-47.6, 88.6, .6, .9, -5, 12, 8), (-52.4, 84.6, .6, 1.0, 6, -9, -14)):
        M_ = tilt(x, y, H(x, y) - .2, rx, ry, rz)
        pts = [(-w * .47, 0), (-w * .16, 0), (w * .16, 0), (w * .47, 0), (w * .49, h * .34), (w * .46, h * .68)] + [(w * .47 * math.cos(a) * r.uniform(.93, 1), h * .74 + w * .42 * math.sin(a) * r.uniform(.9, 1)) for a in (i * math.pi / 8 for i in range(9))] + [(-w * .47, h * .66), (-w * .49, h * .33)]
        flagst(k, pts, M_ @ Matrix.Translation((0, -.09, 0)) @ Matrix.Rotation(math.pi / 2, 4, "X"), .18, FLAGST, .026, .012, r)
        block(k, tilt(x, y, H(x, y) - .12, 0, 0, rz), w * 1.35, .42, .20, FLAGST, .03, .012, .4, r.randrange(999), 1)
    for x, y, R_, h in ((-41.9, 94.6, .26, .42),):
        M_ = tilt(x, y, H(x, y) - .1, r.gauss(0, 5), r.gauss(0, 5))
        lathe(g, M_, [(R_ * a, z) for a, z in ((1.35, 0), (1.35, .16), (1.15, .22), (1, .30), (1, h), (.8, h + .07), (.35, h + .02), (.05, h + .05))], 12, PLAIN)
    for x, y, L, W, h, rx, ry, rz in ((-41.0, 94.3, .95, .62, .46, 14, -9, 25), (-40.6, 94.9, .70, .52, .40, -18, 12, 70), (-42.3, 95.6, .85, .50, .42, 8, 16, -20), (-40.7, 95.5, .62, .46, .80, 6, -11, 40), (-43.3, 94.9, .70, .5, .35, -10, 8, 110),
                                      (-31.3, 94.3, .8, .5, .4, 10, -12, 35), (-31.7, 95.0, .55, .42, .36, -14, 9, 80)):      # khoi xay do ben be tuong
        block(k, tilt(x, y, H(x, y) - .12, rx, ry, rz), L, W, h, FLAGST, .05, .03, .24, r.randrange(999), 4)
    for x, y, s in ((-42.4, 94.4, .5), (-39.9, 97.6, .7), (-38.75, 64.4, .4), (-33.1, 77.9, .4)):
        ledge(g, x, y, s * 1.2, s * .85, s * .75, r.uniform(0, 90), r.randrange(99), FLAGST, 11)
    # manh vo nho rai quanh loi, mo va chan tuong
    n = 0
    while n < 210:
        z_ = r.random()
        if z_ < .24: x, y, s = PX + r.choice((-1, 1)) * r.uniform(1.0, 4.6), r.uniform(50, 57), r.uniform(.12, .40)
        elif z_ < .60: x, y, s = PX + r.choice((-1, 1)) * (2.75 + abs(r.gauss(0, .9))), r.uniform(60.5, 78.5), r.uniform(.08, .30)
        elif z_ < .74: x, y, s = PX + r.gauss(0, 1.3), r.uniform(61, 76.2), r.uniform(.05, .13)
        elif z_ < .88: x, y, s = r.uniform(-33, -28), r.uniform(77, 96), r.uniform(.10, .36)
        else: x, y, s = r.uniform(-55, -38), r.uniform(62, 97), r.uniform(.12, .42)
        n += 1
        if on_disc(x, y) or in_bay(x, y) or abs(x - SX) < 4.1 and abs(y - SY) < 3.4: continue
        on = abs(x - PX) < hw_(y) and y > 59.6
        flagst(k, shard(r, s * 1.5), tilt(x, y, H(x, y) + s * (.35 if not on else .28) + (.05 if on else .02), r.gauss(0, 12), r.gauss(0, 12), 0), s * .75, FLAGST if r.random() < .8 or on else ROCK, s * .11, 0, r)
    for x, y in ((-38.6, 52.0), (-38.9, 53.0), (-33.2, 55.0)):      # que cui
        q.tube((x, y, H(x, y) + .03), (x + 1.1, y + .25, H(x + 1.1, y + .25) + .10), .035, .02, 5, BARK)
    q.finish("GardenStones", "Garden"); k.finish("GardenPaving", "Garden"); g.finish("GardenRelics", "Garden")


# ================================================================== cong vang: khoi vang chay cham, cot tron, hai tuong ao choang
def gold_tex():
    """Khoi vang boc cham: dam mo duc nhu may, soi cuon ngan (tich phan duong), mot dai sang doc giua o cong, nen o liu toi."""
    global RN
    keep, RN = RN, np.random.default_rng(33)
    n = N
    y, x = np.mgrid[0:n, 0:n].astype(float)
    psi = blur(nz(1.9, 3), 6)                                            # ham dong
    gy, gx = np.roll(psi, -1, 0) - np.roll(psi, 1, 0), np.roll(psi, -1, 1) - np.roll(psi, 1, 1)
    k = 1 / np.percentile(np.hypot(gx, gy), 90)
    vx, vy = gy * k * 1.25, .60 - gx * k
    l_ = np.hypot(vx, vy) + 1e-9; vx, vy = vx / l_, vy / l_
    src, out, w = .45 * nz(.9, 10, hi=120) + .55 * nz(1.3, 5, hi=45), np.zeros((n, n)), 0
    for sg in (-1, 1):
        X, Y = x.copy(), y.copy()
        for i in range(14):
            ix, iy, g = np.rint(X).astype(int) % n, np.rint(Y).astype(int) % n, math.exp(-(i / 8) ** 2)
            out += src[iy, ix] * g; w += g
            X, Y = X + vx[iy, ix] * 2 * sg, Y + vy[iy, ix] * 2 * sg
    nm = lambda a, p, q: np.clip((a - np.percentile(a, p)) / (np.percentile(a, q) - np.percentile(a, p)), 0, 1)
    s = nm(blur(out / w, 1.8), 2, 99.5)
    m = nm(.52 * nz(1.8, 1.5, k=1.8) + .36 * blur(nz(1.6, 4, k=1.4), 4) + .12 * blur(nz(1.2, 9), 1.5), 2, 99)
    t = y / n * math.tau
    vein = np.exp(-((x / n - .47 - .07 * np.sin(t + .6) - .03 * np.sin(t * 2 + 2)) / .13) ** 2)
    v = .56 * ss_(.18, .92, m) * (.42 + .58 * s) + .50 * ss_(.40, .95, m) * ss_(.45, 1, s) ** 1.4 + .46 * vein * ss_(.12, .75, m) * (.35 + .65 * s)
    v = np.clip(v / np.percentile(v, 99.8), 0, 1)
    RN = keep
    c = lambda p0, p1: ss_(p0, p1, v)[..., None]
    col = np.array((.050, .055, .027)) * (1 - c(0, .34)) + np.array((.155, .132, .042)) * c(0, .34)
    col = col * (1 - c(.26, .70)) + np.array((.33, .255, .072)) * c(.26, .70)
    return col * (1 - c(.66, 1)) + np.array((.62, .485, .17)) * c(.66, 1), v


_c, GOLDH = gold_tex()
GOLDSMOKE = add("GOLDSMOKE", imat("GoldRelief", _c, blur(GOLDH, 4), 6, .75, None, .56), 1)
GOLDH = blur(GOLDH, 9)


def carve_tex(w=256, h=1024):
    """Dai cham day leo cuon xoan cho tru va vom cong (rong 1 : dai 4), hai vien go noi."""
    z = np.zeros((h, w))
    y, x = np.mgrid[0:h, 0:w]

    def dab(px, py, r, k):
        for oy in (-h, 0, h):
            y0, y1, x0, x1 = max(0, int(py + oy - r - 1)), min(h, int(py + oy + r + 2)), max(0, int(px - r - 1)), min(w, int(px + r + 2))
            if y0 < y1 and x0 < x1:
                d = np.hypot(x[y0:y1, x0:x1] - px, y[y0:y1, x0:x1] - py - oy) / r
                z[y0:y1, x0:x1] = np.maximum(z[y0:y1, x0:x1], k * np.sqrt(np.clip(1 - d * d, 0, 1)))

    def petal(px, py, a, L, r):
        for i in range(12):
            t = i / 11
            dab(px + math.cos(a + .5 * t) * L * t, py + math.sin(a + .5 * t) * L * t, r * math.sin(math.pi * (.18 + .78 * t)) + 1, .72 - .15 * t)
    stem = lambda t: (w * (.5 + .27 * math.sin(math.tau * 2 * t)), h * t)
    for i in range(700): dab(*stem(i / 700), 8.5, .75)
    for j in range(4):
        s = 1 if j % 2 == 0 else -1
        cx, cy = w * (.5 - .12 * s), h * (j + .5) / 4
        for i in range(150):                                             # than xoan cuon vao tam
            t = i / 149
            a, r = (0 if s > 0 else math.pi) + s * t * 7.6, w * .285 * (1 - .80 * t)
            dab(cx + r * math.cos(a), cy + r * math.sin(a), 7.5 - 2 * t, .78)
            if i in (18, 40, 62, 84): petal(cx + r * math.cos(a), cy + r * math.sin(a), a + s * .9, 34 - i * .14, 12)
        for i in range(6): petal(cx, cy, i * math.tau / 6, 20, 8)
        dab(cx, cy, 9, 1)
        for q_ in (-1, 1): petal(*stem((j + .5 + q_ * .36) / 4), math.pi / 2 * q_ + s * .7, 44, 14)
    e = np.minimum(x, w - 1 - x) / w
    z = np.maximum(z * (e > .085), .95 * ((e < .06) & (e > .008)))
    n1, n2 = nz(1.5, 4)[:h, :w], nz(1.0, 14)[:h, :w]
    z = blur(z * np.clip(1.15 - .55 * n1, .3, 1), 1.3)
    col = ramp(np.clip(.5 * n1 + .5 * n2, 0, 1), (.185, .200, .205), (.34, .355, .345)) * (.42 + .80 * z)[..., None]
    return imat("CarvedBand", col, z * 1.1 + n2 * .10, 7, .8)


CARVED = add("CARVED", carve_tex(), 1)


def mourner(q, mat):
    """Tuong nguoi trum khan dai, dau hoi cui, hai tay chap truoc nguc, cao ~3.25 m, nhin ve -Y."""
    n = 48
    ths = [j * math.tau / n for j in range(n)]
    P = []
    for i in range(12):                                                  # ao dai xep nep
        z = 2.62 * i / 11
        rx, ry = interp([(0, .56, .48), (.15, .50, .43), (.9, .40, .34), (1.7, .35, .28), (2.2, .37, .26), (2.62, .20, .17)], z)
        A = .22 * (1 - ss(0, 2.7, z)) + .07
        P.append([V3((rx * (1 - A * .6 + A * pleat(t * 7 / math.tau + .3 * math.sin(2 * t + 1) + .07 * z)) * math.cos(t), ry * (1 - A * .6 + A * pleat(t * 7 / math.tau + .3 * math.sin(2 * t + 1) + .07 * z)) * math.sin(t), z)) for t in ths])
    q.quadmesh(P, mat)
    q.quadmesh([[V3((.108 * math.cos(a) * math.sin(b_), -.075 + .125 * math.sin(a) * math.sin(b_), 2.97 - .165 * math.cos(b_))) for a in ths[::3]] for b_ in (i * math.pi / 7 + .02 for i in range(8))], mat)
    P = []
    for i, (z, rx, ry, dy) in enumerate(((3.225, .015, .02, -.03), (3.20, .085, .10, -.03), (3.13, .145, .165, -.03), (3.02, .172, .195, -.02), (2.90, .176, .19, 0), (2.80, .185, .185, .01), (2.70, .25, .20, .01), (2.58, .35, .235, 0),
                                         (2.40, .405, .27, -.01), (2.15, .425, .30, -.02), (1.85, .44, .325, -.02), (1.55, .455, .34, -.01))):
        ring, w = [], ss(2.75, 1.6, z)
        for t in ths:
            fr = max(0, -math.sin(t))                                    # mep khan mo ra truoc mat va nguc
            op = fr ** 4 * (.42 * ss(3.17, 3.05, z) * (1 - ss(2.82, 2.70, z)) + .10 * w)
            f = (1 + (.05 + .13 * w) * (pleat(t * 6 / math.tau + .35 * math.sin(2 * t + 2), 1.1) - .5)) * (1 - op)
            ring.append(V3((rx * f * math.cos(t), ry * f * math.sin(t) + dy, z + (.42 * fr ** 2 + .07 * math.sin(3 * t)) * w ** 1.5)))
        P.append(ring)
    P.append([p * .93 + V3((0, 0, .20)) for p in P[-1]])
    q.quadmesh(P, mat)
    for s in (-1, 1):                                                    # canh tay gap, tay ao ru
        q.tube([(s * .36, -.05, 2.20), (s * .37, -.24, 1.92), (s * .20, -.38, 2.02), (s * .05, -.41, 2.16), (s * .015, -.39, 2.25)], [.10, .105, .085, .05, .02], 8, mat)
        q.quadmesh([[V3((s * (.29 - .10 * a) + .10 * (1 - .5 * v_) * math.cos(t), -.27 - .06 * a + .06 * math.sin(t), 1.98 - .55 * v_ + .05 * a)) for t in ths[::4]] for a, v_ in ((0, 0), (0, .35), (.1, .7), (.2, 1))], mat)
    q.quadmesh([[V3((r_ * math.cos(t), r_ * .9 * math.sin(t), z)) for t in ths[::3]] for r_, z in ((.66, -.10), (.66, .02), (.60, .05), (.3, .06))], mat)


def lathe(g, M_, prof, n, mat):
    g.quadmesh([[M_ @ V3((r * math.cos(j * math.tau / n), r * math.sin(j * math.tau / n), z)) for j in range(n)] for r, z in prof], mat)


def moulding(g, prof, mat, M_, z0):
    """Go nhieu lop chay doc hai tru roi vong qua vom: prof = (cach mep vom, y)."""
    st = [((-1, 0), z0), ((-1, 0), (z0 + PSP) / 2)] + [((-math.cos(a), math.sin(a)), PSP) for a in (i * math.pi / 26 for i in range(27))] + [((1, 0), (z0 + PSP) / 2), ((1, 0), z0)]
    P = [[M_ @ V3((d[0] * (PHW + r), y, z + d[1] * (PHW + r))) for r, y in prof] for d, z in st]
    g.quadmesh(P, mat, closed=False, out=M_.to_3x3() @ V3((0, -1, 0)))


def carved(k, A, B_, nr, w):
    """Dai cham noi hai day diem A, B_ (hai mep), rong w; van chay doc dai."""
    v = 0
    for a, b_, c, d in zip(A, B_, A[1:], B_[1:]):
        v1 = v + ((c + d) / 2 - (a + b_) / 2).length / (4 * w)
        k.poly([a, b_, d, c], [nr] * 4, [(0, v), (1, v), (1, v1), (0, v1)], CARVED)
        v = v1


def portal():
    """Tam vang noi khoi ngang mat vom, tru chum nhieu go, vom nhieu lop, dai cham day leo, hai tuong ao choang."""
    g, k, st, M_ = G(), K(), K(), PM
    nr = (M_.to_3x3() @ V3((0, -1, 0))).normalized()
    nx, nz_, top = 16, 34, PSP + PHW
    P, U = [], []
    for j in range(nz_ + 1):
        z = -.3 + (top + .3) * j / nz_
        hw = PHW + .02 if z < PSP else math.sqrt(max(.0009, (PHW + .02) ** 2 - (z - PSP) ** 2))
        for i in range(nx + 1):
            x = hw * (i / nx * 2 - 1)
            u, v = x / 4.6 + .5, (z + .3) / 7.6
            P.append(M_ @ V3((x, -1.22 - .24 * GOLDH[min(1023, int(v * 1023)), min(1023, int(u * 1023))] * math.cos(x / hw * 1.45), z))); U.append((u, v))
    for j in range(nz_):
        for i in range(nx):
            q = [j * (nx + 1) + i, j * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i + 1, (j + 1) * (nx + 1) + i]
            k.poly([P[t] for t in q], [nr] * 4, [U[t] for t in q], GOLDSMOKE)
    k.finish("PortalGold", "Garden")
    # vom va tru chum: hai cum go, giua la dai cham
    z0 = 1.10
    moulding(g, [(-.02, -1.15), (-.02, -1.50), (.03, -1.57), (.085, -1.60), (.14, -1.57), (.17, -1.51), (.20, -1.50), (.215, -1.56), (.235, -1.565)], PLAIN, M_, z0)
    moulding(g, [(.495, -1.565), (.515, -1.56), (.525, -1.52), (.545, -1.60), (.60, -1.69), (.67, -1.72), (.74, -1.69), (.795, -1.60), (.81, -1.54), (.84, -1.60), (.91, -1.60), (.93, -1.48)], PLAIN, M_, z0)
    ring = lambda r: [M_ @ V3((d * (PHW + r), -1.545, z)) for d, z in ((-1, z0), (-1, PSP))] + [M_ @ V3((-math.cos(a) * (PHW + r), -1.545, PSP + math.sin(a) * (PHW + r))) for a in (i * math.pi / 26 for i in range(1, 27))] + [M_ @ V3((PHW + r, -1.545, z0))]
    carved(st, ring(.225), ring(.505), nr, .28 * .74)
    box = lambda x, z, L, W, h, mat=PLAIN, r=.03, sg=1.4, ch=0: block(st, M_ @ Matrix.Translation((x, -1.5, z)), L, W, h, mat, r, .008, sg, int(x * 31 + z * 97) % 997, ch, under=z > 1)
    for s in (-1, 1):
        for z, h, L, W in ((-.5, .98, 2.02, 1.02), (.48, .13, 1.96, .90)): box(s * 3.10, z, L, W, h, PLAIN, .05, 1.0, 2)                        # bac chan chung
        for z, h, L, W in ((.61, .34, 1.02, .62), (.94, .17, 1.14, .74)): box(s * 2.71, z, L, W, h)                                             # de tru chum
        for z, h, L, W in ((4.66, .07, 1.06, .56), (4.73, .17, 1.00, .52), (4.90, .08, 1.10, .66), (4.98, .10, 1.18, .74)): box(s * 2.71, z, L, W, h)     # go chan vom
        # tru tuong ngoai: than co dai cham, dau tru nhieu lop
        for z, h, L, W in ((.61, .50, .74, .56), (1.11, 6.24, .60, .44), (7.35, .10, .72, .54), (7.45, .46, .64, .48), (7.91, .13, .78, .60), (8.04, .28, .92, .72)): box(s * 3.63, z, L, W, h)
        A = [M_ @ V3((s * 3.63 - .19, -1.735, z)) for z in (1.55, 4.2, 6.95)]
        carved(st, A, [p + M_.to_3x3() @ V3((.38, 0, 0)) for p in A], nr, .38 * .74)
    A = [M_ @ V3((x, -1.76, 8.88)) for x in (-4.1, 0, 4.1)]                                                                                      # dai cham duoi mai
    carved(st, A, [p + M_.to_3x3() @ V3((0, 0, .54)) for p in A], nr, .54 * .74)
    for z, h, L, W in ((7.30, .85, .42, .62), (8.12, .16, .56, .74)): box(0, z, L, W, h)                                                          # da khoa
    mg = G(); mourner(mg, PALEST)
    pal = mg.finish("PortalWardenMesh", None, True)
    pl = K()
    for i, (x, y, s, h, rz) in enumerate(MOURN):
        for z, w, hh in ((-.4, 1.19, .60), (.20, 1.06, .13), (.33, .88, h - .47), (h - .14, .98, .08), (h - .06, 1.08, .11)):
            block(pl, at(x, y, GZ + z, -90), w, w, hh, FLAGST, .03, .010, .8, i * 10 + int(z * 9) + 4, 2)
        place("PortalWarden", pal, "Garden", (x, y, GZ + h + .13), (0, 0, math.radians(rz)), s)
    pl.finish("PortalPlinths", "Garden"); st.finish("PortalStonework", "Garden")
    g.finish("PortalMouldings", "Garden")
    p = lambda u, v, z: tuple(BAY @ V3((u, v, z - GZ)))
    light("PortalGlow", "SPOT", p(-1.1, -4.3, 2.8), 480, (1, .84, .48), .7, p(-.7, -1.2, 2.5), 132)      # chum chi roi mat cong, khong hat xuong san tron
    light("PortalGlowArch", "POINT", p(0, -1.2, 3.1), 40, (1, .84, .46), .35)
    light("WallFill", "AREA", (-31, 95.5, 5), 40, (.55, .85, .95), 5, (-27, 94, 2), shadow=False)
    light("PortalGlowLow", "POINT", p(.5, -2.5, .45), 16, (1, .80, .42), .5)


# ================================================================== vet dat am
def soil_tex():
    n = 1024
    y, x = np.mgrid[0:n, 0:n] / (n / 2) - 1
    a, b_, c, e = nz(1.7, 2), nz(1.2, 8), nz(.8, 40), nz(1.5, 30, hi=160)
    al = np.clip(1.32 - np.hypot(x, y) * 1.15 - .62 * a - .34 * (1 - nz(1.0, 14)), 0, 1)
    peb = np.clip((e - .94) * 8, 0, 1)
    col = ramp(np.clip(.5 * a + .35 * b_ + .25 * c - .05, 0, 1), (.15, .14, .09), (.35, .32, .22))
    col = col * (1 - peb[..., None] * .5) + np.array((.33, .34, .33)) * peb[..., None] * .5
    m = imat("DampSoil", np.dstack([col, np.clip(al * 3, 0, 1)]), a * .5 + b_ * .3 + peb * .15 + c * .03, 2, .95, .42)
    next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Specular IOR Level"].default_value = .1
    return m


SOIL = add("SOIL", soil_tex())


def soil():
    """Mang dat am sam giua co: tam anh cat vien xo xac, om theo mat co."""
    r, k = random.Random(29), K()
    global SOILS
    S = SOILS = [(-39.9, 66.2, 1.6), (-39.6, 73.6, 1.7), (-40.2, 77.6, 1.8), (-32.0, 70.2, 1.5), (-32.0, 76.6, 1.7), (-42.4, 72.2, 1.9), (-45.9, 74.0, 2.2), (-46.3, 78.6, 2.4), (-45.0, 66.0, 2.0), (-30.4, 70.2, 1.6),
         (-29.6, 76.8, 1.9), (-28.9, 80.4, 1.7), (-29.2, 83.9, 1.8), (-28.9, 87.2, 1.9), (-29.7, 90.4, 1.7), (-38.9, 92.4, 2.2), (-34.6, 91.9, 2.3), (-43.9, 88.6, 2.5), (-48.4, 88.0, 2.2), (-52.2, 81.8, 2.6), (-46.8, 82.0, 1.9),
         (-45.3, 91.5, 2.0), (-40.6, 95.8, 1.7), (-52.0, 74.4, 2.0), (-31.4, 96.0, 1.6), (-38.6, 62.4, 1.2), (-33.2, 62.6, 1.2), (-43.0, 81.6, 1.9)]
    for x, y, s in S:
        a, m, q = r.random() * 6.28, 6, r.uniform(.6, .95)
        if in_bay(x, y): continue
        G_ = []
        for i in range(m + 1):
            for j in range(m + 1):
                u, v = i / m * 2 - 1, j / m * 2 - 1
                px, py = x + s * (u * math.cos(a) - v * q * math.sin(a)), y + s * (u * math.sin(a) + v * q * math.cos(a))
                G_.append((V3((px, py, turf_z(px, py) + .022)), (i / m, j / m)))
        for i in range(m):
            for j in range(m):
                c = [G_[t] for t in (i * (m + 1) + j, (i + 1) * (m + 1) + j, (i + 1) * (m + 1) + j + 1, i * (m + 1) + j + 1)]
                k.poly([p for p, _ in c], [V3((0, 0, 1))] * 4, [t for _, t in c], SOIL)
    k.finish("GardenSoilFoliage", "Garden")


def turf_h(x, y, off=.10):
    """Cao do luoi tham co kho tai mot nut luoi."""
    m = .74 + .95 * noise.noise(V3((x * .45, y * .45, 31))) + .35 * noise.noise(V3((x * 1.3, y * 1.3, 8)))
    if y < 57: m -= .30 * math.exp(-((x - PX) / .55) ** 2)
    return H(x, y) + off * (.25 + .75 * ss(.1, .8, m)) + (.012 if y < 57 else -.012) - .4 * ss(-2.1, -1.2, edge(x, y) + 1.3 * noise.noise(V3((x * .8, y * .8, 3))))


def turf_z(x, y):
    """Mat tham co (luoi 1 m noi thang) tai diem bat ky trong vuon."""
    i, j = math.floor(x), math.floor(y)
    a, b_ = x - i, y - j
    q = [turf_h(i, j), turf_h(i + 1, j), turf_h(i + 1, j + 1), turf_h(i, j + 1)]
    z = (q[0] * (1 - a) + q[1] * a) * (1 - b_) + (q[3] * (1 - a) + q[2] * a) * b_
    return max(z, H(x, y) + .01)


# ================================================================== thuc vat
def blocked(x, y, m=0):
    if edge(x, y) > (-.5 if 41 < y < 44 else -1.3): return True
    if y < 57:
        if abs(x - PX) < .10 + .25 * abs(noise.noise(V3((3, y * .7, 0)))) + m and y > 41: return True
        if -57 < x < -43.5 and y < 53.6: return True
    if 56.0 < y < 60.4: return True
    if 60 < y < DISC[1] and abs(x - PX) < 2.75 + m: return True
    if abs(x - SX) < 4.0 and abs(y - SY) < 3.3: return True
    if math.hypot(x - DISC[0], y - DISC[1]) < DRO + .15 + m: return True
    if WX - 1.3 < x < WX + 1.1 and y < 99.5 or in_bay(x, y, .12): return True
    for tx, ty, L, W, _ in TOMBS:
        if abs(x - tx) < L / 2 + .46 and abs(y - ty) < W / 2 + .50: return True
    for bx, by, sx, sy, sz, _ in BOULD + LEDGE:
        if (x - bx) ** 2 / (sx * .85) ** 2 + (y - by) ** 2 / (sy * .85) ** 2 < 1: return True
    return False


def on_disc(x, y, m=.25):
    return math.hypot(x - DISC[0], y - DISC[1]) < DRO + m


def tuft(g, x, y, n, h, wide=1.0, spread=.16, tall=0):
    """Bui co: huong nga cuon theo tung dam; tall: them ngong co kho co bong hat."""
    if on_disc(x, y): return
    wa = 2.2 * noise.noise(V3((x * .22, y * .22, 17)))
    lean = (math.cos(wa) * .28, math.sin(wa) * .28)
    mt = PLANT if y < 60 or PR.random() < .22 else PLANTMID
    dry = noise.noise(V3((x * .35, y * .35, 4))) + PR.gauss(0, .18)
    if h < .25:
        sward(g, x, y, None, 1 if n < 9 else 2, h * 1.5, "turfgreen" if dry < -.22 else "turf", mt, spread * .8, lean, 2.1)
    else:
        sward(g, x, y, None, 1 if n < 8 else 2, h * 1.35, "green" if dry < -.22 else "grass", mt, spread * .8, lean)
    if tall:
        sward(g, x, y, None, 1, h * 2.3, "seed", mt, spread, lean, 1.0)


GOLDGRASS = add("GOLDGRASS", flat("GoldenGrass", (.40, .27, .09), 0, .9))
STRAW = add("STRAW", flat("StrawGrass", (.37, .265, .085), 0, .95))
PALE = add("PALE", flat("PaleStraw", (.46, .335, .15), 0, .95))
BROWNGRASS = add("BROWNGRASS", flat("BrownGrass", (.20, .135, .045), 0, .95))
AMBER = add("AMBER", flat("AmberLeaf", (.29, .155, .034), 0, .85))
# bui chang vang trong vuon (ten co "chapel": kit.kind chon ban la toi)
DOLIVE, DOCHRE, DRUST = (add("D" + n.upper(), flat(n + "ChapelShade", c, 0, .9)) for n, c in (("Olive", (.05, .05, .02)), ("Ochre", (.10, .06, .015)), ("Rust", (.09, .04, .012))))
DUSK = ((DOLIVE, DOCHRE, DOLIVE), (DOLIVE, DRUST, DOCHRE), (DOLIVE, DOLIVE, DOLIVE), (DOCHRE, DOLIVE, DRUST), (OLIVE, OCHRE, OLIVE))
SOILS = []


def turf():
    """Tham co kho ap sat mat dat: lop nen mau rom duoi cac bui co, mep an hien theo noise."""
    r_ = np.random.default_rng(21)                # khong dung rng chung de vung khac khong doi
    n_ = 15000
    px, py, a, L = r_.random(n_) * N, r_.random(n_) * N, r_.random(n_) * math.tau, r_.uniform(35, 95, n_)
    bend, tone, hgt = r_.normal(0, .5, n_), r_.random(n_), np.linspace(.25, 1, n_)      # soi sau nam tren soi truoc
    sh, ht = np.full((N, N), .16), np.zeros((N, N))
    for t in np.linspace(0, 1, 90):               # moi soi rom la mot net cong, ve dan theo chieu dai
        th = a + bend * t
        for o in (-1, 0, 1):
            ix = (px + np.cos(a + bend * t * .5) * L * t - np.sin(th) * o).astype(int) % N
            iy = (py + np.sin(a + bend * t * .5) * L * t + np.cos(th) * o).astype(int) % N
            up = hgt >= ht[iy, ix]
            ht[iy[up], ix[up]] = hgt[up]
            sh[iy[up], ix[up]] = ((.30 + .70 * tone) * (.55 + .45 * hgt) * (1 - .22 * abs(o)))[up]
    k = np.clip(big * .3 + .35, 0, 1)
    col = ramp(k, (.415, .385, .20), (.61, .515, .262)) * (.12 + .95 * sh)[..., None]
    mt = add("TURF", material("StrawTurf", col, ht * .6 + sh * .4, 3, .97), 1.8)
    m2 = add("TURF2", tint("StrawTurfDusk", mt, (.95, .76, .42)), 1.8)      # trong vuon: vang dat, toi hon ngoai cong
    turf_sheets("GardenTurfFoliage", mt, m2, ((-44, -28, 41, 57, .5, .075), (-62, -28, 60, 101, 1, .10), (-62, -22, 101, 111, 1, .10), (-25, -16, 61, 86, 1, .10)))


def turf_sheets(name, mt, m2, sheets):
    v, f, uv = [], [], []

    def sheet(x0, x1, y0, y1, st_, off):
        ids = {}
        nx, ny = int(round((x1 - x0) / st_)), int(round((y1 - y0) / st_))
        for j in range(ny + 1):
            for i in range(nx + 1):
                x, y = x0 + i * st_, y0 + j * st_
                ids[i, j] = len(v)
                v.append((x, y, turf_h(x, y, off)))
        for j in range(ny):
            for i in range(nx):
                x, y = x0 + (i + .5) * st_, y0 + (j + .5) * st_
                if edge(x, y) > -1.1 or (57 < y < DISC[1] and abs(x - PX) < 3.1) or (abs(x - SX) < 3.4 and abs(y - SY) < 2.7) or math.hypot(x - DISC[0], y - DISC[1]) < DRO - .8 or (x < -43.6 and y < 53): continue
                f.append([ids[i, j], ids[i + 1, j], ids[i + 1, j + 1], ids[i, j + 1]])
    for a in sheets: sheet(*a)
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(M[mt]); me.materials.append(M[m2])
    me.polygons.foreach_set("material_index", [int(v[c[0]][1] > 57) for c in f])
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", [c for q in f for i in q for c in (v[i][0] / 1.8, v[i][1] / 1.8)])
    me.polygons.foreach_set("use_smooth", [True] * len(f))
    me.update()
    place(name, me, "Garden")


def rib(q, a, b_, w, mat=BARK):
    """Canh manh dang dai bang 2 tam giac."""
    a, b_ = V3(a), V3(b_)
    o = (b_ - a).cross(V3((random.gauss(0, .4), 1, random.gauss(0, .3)))).normalized() * w
    q.face([a - o, a + o, b_ + o * .6, b_ - o * .6], (0, -1, 0), mat)


def bush(q, x, y, z=None, s=1.0, n=130, mats=None):
    """Bui ram trong vuon: bui chung, mau tron."""
    if on_disc(x, y, .25 + .5 * s) or in_bay(x, y, .1): return
    shared_bush(q, x, y, z, s * 1.05, n, mats or PR.choice(((OCHRE, AMBER, OLIVE), (OCHRE, RUST, AMBER), (OLIVE, OCHRE, OCHRE), (RUST, OCHRE, OLIVE, OCHRE))))


def leaf2(q, p, d, L, w, mat):
    leaf(q, p, d, L, w, mat)


def shrub(q, x, y, z=None, h=1.0, stems=6, ls=.2, mats=(OCHRE, OLIVE, OLIVE, OLIVE), fine_=False):
    """Cay bui than dung (tien canh anh 14, 15)."""
    if on_disc(x, y, .6): return
    z = H(x, y) - .05 if z is None else z
    f, mt = fams_of(mats)
    sprays(q, (x, y, z), stems, h * (.95 if fine_ else 1.1), f, mt, (1.6, 4.0), .8, .18)
    sprays(q, (x, y, z), max(2, stems // 2), h * .7, f, mt, (.5, 1.2))


def hang(q, p, L, nrm=(0, -1, 0), ls=.16, mats=(OLIVE, OLIVE, OCHRE, AMBER)):
    """Soi day leo buong tu do tu go tuong: hai tam bat cheo."""
    nrm = V3(nrm)
    u = nrm.cross(V3((0, 0, 1))).normalized()
    for s in (1, -1):
        creeper(q, V3(p) + V3((0, 0, .06)), (u + nrm * .6 * s).normalized(), nrm, max(.3, min(.75, L * .5)), L * PR.uniform(.9, 1.1), "hang")


def clear(q):
    """Bo la, canh cao qua mat dat .3 m nam trong hanh lang di bo; tam la nhieu doan thi bo ca tam."""
    ids, runs, i = (PLANT, PLANTMID, PLANTDARK), [], 0
    for fc, mt in zip(q.f, q.m):
        P = [q.v[k] for k in fc]
        bad = min(abs(p[0] - PX) for p in P) < .42 and P[0][1] < 81 and max(p[2] for p in P) > GZ + .30
        n = 2 * len(fc)
        if mt in ids and runs and runs[-1][3] == mt and runs[-1][4] == (P[0], P[1]):
            r = runs[-1]
            r[0].append(fc); r[1].extend(q.uv[i:i + n]); r[2] |= bad; r[4] = (P[-1], P[2])
        else:
            runs.append([[fc], list(q.uv[i:i + n]), bad, mt, (P[-1], P[2])])
        i += n
    keep = [r for r in runs if not r[2]]
    q.f, q.m, q.uv = [f for r in keep for f in r[0]], [r[3] for r in keep for _ in r[0]], [u for r in keep for u in r[1]]
    if isinstance(q, G): q.s = [False] * len(q.f)


def stalk(g, x, y, z, h, lean, mat, w=.007):
    """Mot cong co dung, cong ngon theo lean, vuot nhon."""
    a = random.uniform(-.7, .7)
    o, b_ = V3((math.cos(a), math.sin(a), 0)) * w, V3((lean[0], lean[1], 0)) * h
    P = [V3((x, y, z - .03)) + V3((0, 0, h * (t - .22 * t ** 3))) + b_ * t * t for t in (0, .4, .75, 1)]
    for i, (k0, k1) in enumerate(((.8, 1), (1, .7))): g.tri([P[i] - o * k0, P[i] + o * k0, P[i + 1] + o * k1, P[i + 1] - o * k1], mat)
    g.tri([P[2] - o * .7, P[2] + o * .7, P[3]], mat)


def meadow(g):
    """Dong co kho vang: day sat ngoai hai go da, quanh mo, tran len suon trai toi mep vuc; moi bui mot tam rong."""
    for _ in range(21900):
        far = _ >= 9000
        if _ < 5600:                                                      # hai dai ngoai go da va quanh mo
            x, y = PX + random.choice((-1, 1)) * (3.05 + 6.0 * random.random() ** 1.7), random.uniform(60.6, 78)
        elif _ < 9000:                                                    # vanh ngoai san tron
            a, r = random.uniform(0, math.tau), DRO + .35 + 5.0 * random.random() ** 1.4
            x, y = DISC[0] + r * math.cos(a), DISC[1] + r * math.sin(a)
        elif _ < 9900: x, y = random.uniform(-41.8, -39.05), random.uniform(64.3, 68.2)      # bai co vang truoc mo dau tien ben trai (anh g)
        else: x, y = random.uniform(-58, -40.5), 74 + 25 * random.random() ** .85 if _ < 18700 else random.uniform(60.8, 76)      # suon trai: dong co lien
        c = noise.noise(V3((x * .30, y * .30, 23))) + .4 * noise.noise(V3((x * .9, y * .9, 5)))
        if x > -27.9 and y < 98 or blocked(x, y) or c < (-.50 if far else -.34) - .5 * random.random(): continue
        if any((x - a) ** 2 + (y - b_) ** 2 < (k_ * .5) ** 2 for a, b_, k_ in SOILS) and random.random() < .75: continue
        wa = 2.2 * noise.noise(V3((x * .22, y * .22, 17)))
        h = random.uniform(.24, .36) * (1 + .5 * c) * (1.22 if far else 1)
        dry = noise.noise(V3((x * .4, y * .4, 4))) + random.gauss(0, .2)
        a = random.uniform(0, math.pi)
        sd, p = V3((math.cos(a), math.sin(a), 0)), V3((x, y, turf_z(x, y) - .03))
        ln = V3((.26 + math.cos(wa) * .2 + random.gauss(0, .1), math.sin(wa) * .28 + random.gauss(0, .1), 0)) * h
        card(g, [p, p + V3((0, 0, h)) + ln], sd, h * random.uniform(1.6, 2.0), "green" if dry < -.20 else "grass", PLANT if random.random() < .70 else PLANTMID)
        if random.random() < .03: sward(g, x, y, None, 1, h * 2.2, "seed", PLANTMID, .06, (.32, 0), 1.0)


def foliage():
    random.seed("vuon")
    g = G()
    # co: tham rom min truoc camera 13, thua dan ra xa (ben duoi da co lop turf)
    def field(x0, x1, y0, y1, dens, n, h, wide=1.0, margin=0, spread=.16, tall=0):
        for _ in range(int((x1 - x0) * (y1 - y0) * dens)):
            x, y = random.uniform(x0, x1), random.uniform(y0, y1)
            c = noise.noise(V3((x * .45, y * .45, 9)))
            if blocked(x, y, margin) or random.random() > .80 + c * .9: continue
            if y < 57 and abs(x - PX) > 2.6 + (y - 46.5) * .95: continue        # ngoai tam nhin camera 13: de turf va co thua lo
            near = min(1.15, max(.5, math.hypot(x - PX, y - 45) / 7.5))          # cang gan camera la cang manh
            tuft(g, x, y, n, h * random.uniform(.6, 1.2) * (1 + c * .8) * (.42 + .58 * ss(.1, 1.1, abs(x - PX))), wide * near, spread, 1 if random.random() < tall else 0)
    field(-43.3, -28.8, 46.6, 56.2, 27, 12, .27, .95, 0, .20, .07)
    field(-43.3, -28.8, 49.5, 56.2, 3.0, 9, .46, .95, 0, .13, .3)
    field(-39.2, -32.8, 46.5, 50.5, 17, 12, .25, .95, 0, .20, .03)

    def loose(x0, x1, y0, y1, dens, n, h, wide):
        for _ in range(int((x1 - x0) * (y1 - y0) * dens)):
            x, y = random.uniform(x0, x1), random.uniform(y0, y1)
            c = noise.noise(V3((x * .45, y * .45, 9)))
            if blocked(x, y) or random.random() > .72 + c * 1.1: continue
            tuft(g, x, y, n, h * random.uniform(.65, 1.15) * (1 + c * .6), wide, .19, 1 if random.random() < .12 else 0)
    loose(-43.3, -28.6, 41.5, 56.2, 4.0, 7, .40, 1.6)
    loose(-44, -28.6, 40.6, 46.5, 3.0, 8, .55, 1.9)
    loose(-56, -43.5, 53.8, 56.2, 1.6, 7, .5, 1.6)
    loose(-44, -28.0, 60.5, 88, 2.6, 7, .36, 1.4)
    loose(-25, -17.5, 61.5, 84, 2.0, 7, .5, 2.2)
    loose(-58, -44, 60.5, 98, 1.6, 7, .40, 2.4)
    loose(-44, -28, 88, 100, 1.0, 7, .42, 1.7)
    keep = random.getstate(); random.seed(77)
    loose(-60, -22, 99.5, 109.5, 3.2, 8, .40, 2.2); loose(-61, -58, 62, 100, 1.6, 7, .40, 2.4)
    meadow(g)
    for _ in range(1500):                # co cao hon hai ben dau loi (tien canh anh b, g), xen bong hat
        x, y = PX + random.choice((-1, 1)) * random.uniform(3.15, 8.4), random.uniform(60.5, 67.6)
        c = noise.noise(V3((x * .42, y * .42, 51)))
        if x > -27.9 or blocked(x, y) or c < -.30: continue
        sward(g, x, y, None, 2, random.uniform(.24, .44) * (1 + .7 * c), "green" if random.random() < .45 else "grass", PLANT if PR.random() < .5 else PLANTMID, .13, (.30, .05), 1.35)
        if random.random() < .05: sward(g, x, y, None, 1, .8, "seed", PLANTMID, .1, (.3, 0), 1.0)
    for i in range(150):                 # tien canh anh b: co la cao toi mau tran qua go trai, vai khom ben phai
        x, y = (random.uniform(-41.2, -38.0), random.uniform(62.4, 66.9)) if i < 55 else (-38.2 + abs(random.gauss(0, .55)), random.uniform(62.3, 65.0)) if i < 100 else (random.uniform(-32.7, -28.6), random.uniform(68.7, 71.3)) if i < 128 else (random.uniform(-32.7, -28.6), random.uniform(61.4, 65.1))
        if abs(x - PX) < 1.0: continue
        sward(g, x, y, -.925 if abs(x - PX) < 2.75 else None, 2, random.uniform(.42, .72), "green" if random.random() < .7 else "grass", PLANTMID if random.random() < .7 else PLANTDARK, .10, (.32, -.05), .85)
    for cx, cy, n in ((-38.4, 62.7, 30), (-37.6, 63.0, 30), (-37.2, 63.9, 24), (-38.6, 64.2, 24), (-39.8, 63.6, 22), (-38.2, 65.6, 18), (-37.2, 65.2, 12), (-34.4, 63.4, 10), (-33.0, 65.6, 14), (-40.4, 66.2, 16)):      # cong co cao le loi sat ong kinh anh b
        for _ in range(n):
            x, y = cx + random.gauss(0, .46), cy + random.gauss(0, .40)
            if abs(x - PX) < .90: continue
            stalk(g, x, y, H(x, y) + .04, random.uniform(.40, .95), (random.gauss(.28, .30), random.gauss(-.05, .18)), random.choice((GRASS, GOLDGRASS, STRAW, STRAW, OLIVE)), random.uniform(.006, .010))
    random.setstate(keep)
    for _ in range(420):                 # co ngan bi giam tren loi mon, co moc o khe da
        y = random.uniform(44, 56) if _ < 150 else random.uniform(57, 88)
        x = PX + (random.gauss(0, .55) if y < 56 else random.choice((-1, 1)) * random.uniform(3.2, 4.2))
        if 56 < y < 60.5: x = PX + random.choice((-1, 1)) * random.uniform(1.3, 1.9)
        tuft(g, x, y, 8, .13 if y < 56 else .28, .85, .17)
    keep = random.getstate(); random.seed(5)
    for _ in range(900):                 # co kho sat go da, moc theo dam chu khong thanh hang
        x, y = PX + (random.uniform(3.1, 3.7) if _ % 3 else -random.uniform(3.2, 3.9)), random.uniform(60.6, 77.5)
        c = noise.noise(V3((x * .8, y * .55, 14)))
        if c < -.02 or blocked(x, y): continue
        tuft(g, x, y, 9, random.uniform(.16, .30) * (1 + c), 1.2, .15)
    for x, y, k_ in ((-36.6, 75.9, 5), (-37.3, 72.7, 3), (-34.2, 74.6, 3), (-33.7, 66.4, 5), (-34.3, 70.6, 2), (-38.1, 68.0, 4), (-35.2, 62.6, 3), (-37.9, 76.1, 4), (-33.9, 76.0, 4)):      # co thap moc trong mach da
        for _ in range(k_ + 2): sward(g, x + random.gauss(0, .20), y + random.gauss(0, .16), -.925, 1, random.uniform(.10, .20), "turfgreen" if random.random() < .3 else "turf", PLANTMID, .05, (.2, 0), 2.0)
    random.setstate(keep)
    clear(g)
    g.finish("GardenGrassFoliage", "Garden")

    q, w, wb = B(), B(), B()             # w: day leo tren tuong phai, wb: bui o chan tuong; ca hai di theo tuong
    for x, y, s in ((-39.6, 55.2, 1.45), (-40.6, 55.7, 1.3), (-38.7, 55.9, 1.0), (-38.9, 54.5, .9), (-32.2, 54.0, 1.0), (-30.6, 55.8, 1.4), (-29.2, 55.7, 1.3), (-33.0, 56.0, .9), (-37.9, 56.1, .75), (-42.4, 56.0, 1.3), (-43.0, 53.9, 1.2), (-29.8, 53.4, 1.0), (-34.3, 56.1, .6),
                    (-41.0, 53.4, .9), (-33.2, 52.4, .6), (-48, 56, 1.2)):
        bush(q, x, y, None, s, int(150 * s), random.choice(((AMBER, OCHRE, OCHRE), (AMBER, OCHRE, RUST), (OCHRE, OLIVE, AMBER))))
    for x, y, s in ((-37.9, 51.3, .95), (-38.6, 51.0, 1.0), (-37.4, 50.9, .8), (-38.1, 50.7, .9), (-39.2, 51.5, .8), (-34.4, 53.0, .75), (-33.6, 52.2, .7), (-34.2, 54.6, .6),
                    (-41.8, 53.3, .9), (-39.9, 54.6, .9), (-38.6, 56.0, .9), (-32.6, 53.6, .8), (-31.4, 53.8, .9), (-29, 53, .9), (-34.3, 50.8, .8), (-39.7, 48.6, .9), (-32.4, 48.6, .9),
                    (-39.6, 43.6, .9), (-32.6, 43.8, 1.0), (-40.8, 45, 1.0), (-31, 45.4, .9)):
        fern(q, x, y, None, s * .72, random.choice((RUST, RUST, OLIVE, OCHRE)))
    for _ in range(20):                  # bui vang bo vuc hai ben cau
        x, y = random.choice((random.uniform(-44, -38.6), random.uniform(-33.4, -28.6))), random.uniform(41.4, 46.5)
        if blocked(x, y): continue
        s = random.uniform(1.0, 1.5)
        bush(q, x, y, None, s, int(85 * s), (OCHRE, AMBER, OCHRE, OLIVE))
    keep = random.getstate(); random.seed(12)
    for x, y, h, k in ((-37.35, 57.2, .8, 6), (-37.5, 57.7, 1.25, 9), (-37.7, 58.1, 1.75, 10), (-37.25, 58.6, 1.1, 8), (-37.6, 59.2, 1.5, 8), (-34.4, 58.9, .8, 5)):      # bui sat camera 14: la nho, gap doi
        shrub(q, x, y, None, h, k, .13, (OLIVE, OCHRE, OLIVE, GOLDGRASS), fine_=True)
    random.setstate(keep)
    for x, y, h, ls in ((-37.8, 59.8, 1.5, .13), (-34.2, 58.7, 1.2, .2), (-38.4, 60.7, 1.3, .22), (-34.3, 60.6, 1.0, .20), (-33.9, 60.9, 1.2, .2),
                        (-32.5, 63.6, .7, .24), (-39.6, 71.0, .7, .24), (-40.0, 63.6, .8, .24), (-39.9, 78.0, .8, .24)):
        shrub(q, x, y, None, h, 5 if h < 1.5 else 7, ls, **({} if y < 61 else {"mats": (DOLIVE, DOCHRE, DOLIVE)}))
    n = 0
    for _ in range(600):                 # bui thap mau dat trong vuon
        if n >= 68: break
        x, y = (random.uniform(-45, -27.8), random.uniform(61, 78)) if n < 56 else (random.uniform(-33, -28), random.uniform(78, 100))
        if blocked(x, y, .35) or noise.noise(V3((x * .3, y * .3, 2))) < -.12 or abs(x - PX) < 4.4 and 64.6 < y < 68.6: continue
        s = random.uniform(.6, 1.15)
        if random.random() < .72: bush(q, x, y, None, s, int(72 * s), PR.choice(DUSK))
        else: fern(q, x, y, None, s * .85, PR.choice((DOCHRE, DRUST, DOLIVE, OLIVE)))
        n += 1
    for x, y, s in ((-39.7, 71.4, 1.15), (-40.7, 71.9, 1.25), (-41.7, 71.6, 1.2), (-42.8, 72.1, 1.3), (-44.0, 71.8, 1.2), (-39.6, 70.7, .9), (-43.6, 78.2, 1.2), (-44.8, 77.7, 1.1), (-29.8, 70.0, 1.2), (-28.7, 70.3, 1.1), (-31.2, 70.0, .9), (-28.6, 65.0, 1.0), (-28.6, 78.55, 1.2), (-28.1, 75.6, 1.0), (-28.3, 79.8, 1.0), (-28.4, 83, 1.0), (-28.3, 89.4, 1.0)):
        bush(wb if x > -28.65 else q, x, y, None, s, int(120 * s), PR.choice(DUSK))
    for x, y, s in ((-39.5, 62.6, 1.2), (-40.6, 63.0, 1.3), (-41.6, 64.2, 1.3), (-38.75, 63.5, 1.0), (-38.15, 64.0, .75), (-38.95, 64.4, 1.0), (-40.3, 64.6, 1.2), (-38.05, 63.3, .95), (-38.5, 62.9, .85), (-39.3, 63.9, 1.35),
                    (-32.9, 69.9, .85), (-29.6, 63.6, 1.0), (-28.6, 62.6, 1.1)):      # khoi bui day toi ben trai dau loi (anh b)
        bush(q, x, y, None, s, int(125 * s), random.choice(((OLIVE, DOLIVE, DOCHRE), (DOLIVE, OCHRE, DOLIVE), (DOLIVE, DOLIVE, DOCHRE))))
    # thuong xuan tren cong va tuong
    X, N_ = (1, 0, 0), (0, -1, 0)
    fy = 56.55
    keep = random.getstate(); random.seed(6)
    for i in range(26):                  # bui toi quanh goc cay dau va hai ben tuong; suon trai de trong cho dong co
        x, y = (random.uniform(-54.5, -49.8), random.uniform(90, 95)) if i < 9 else (random.uniform(-44.5, -39.6), random.uniform(93.5, 98)) if i < 14 else (random.uniform(-32.6, -28.2), random.uniform(83, 90))
        if blocked(x, y, .3): continue
        s = random.uniform(.9, 1.4)
        bush(q, x, y, None, s, int(80 * s), PR.choice(DUSK))
    random.setstate(keep)
    ivy(q, (-40.0, fy, GZ), X, N_, 1.1, 5.5, 9)
    ivy(q, (-33.1, fy - .4, 4.2), X, N_, 1.0, 3.6, 6, True)
    ivy(q, (-33.6, fy, GZ), X, N_, 1.3, 4.0, 7)
    ivy(q, (-44.6, 57.15, GZ), X, N_, 3.0, 5.5, 9)
    ivy(q, (-53, 57.15, GZ + 3.0), X, N_, 7.5, 3.1, 9, True)
    ivy(q, (-29.3, 57.05, GZ), X, N_, 1.0, 4.2, 8)
    ivy(q, (-38.0, fy - .2, 4.6), X, N_, 4.0, 1.7, 7, True)
    ivy(w, (WX - .85, 78.6, GZ), (0, 1, 0), (-1, 0, 0), 3.2, 6.0, 8)
    ivy(w, (WX - .95, 78.4, GZ + 3.6), (0, 1, 0), (-1, 0, 0), 3.3, 3.3, 7, True)
    for y0, h in ((64, 1.5), (65, 2.1), (70, 2.0), (71, 1.25), (72, 1.25), (73, 1.4), (75, 2.1)):     # chi cac mang tuong con dung
        ivy(w, (WX - .85, y0, GZ), (0, 1, 0), (-1, 0, 0), .8, h, 2)
    # day buong tu go cong, vom va mai tuong trai
    for k in range(9):
        hang(q, (random.uniform(-40.2, -38.3) if k < 6 else random.uniform(-33.8, -32.0), 56.02, GZ + 8.7 - PR.uniform(0, .5)), random.uniform(.8, 4.6))
    for x in (-40.1, -39.4, -38.7, -33.6, -32.9, -32.2):        # mang la che dau day
        s = PR.uniform(.9, 1.4)
        creeper(q, (x + PR.gauss(0, .12), 56.0, GZ + 8.45), V3((1, 0, 0)), V3((0, -1, 0)), s, s * .7, "ivy")
    for x, L in ((-37.75, 2.3), (-37.5, 1.5), (-37.2, 1.0), (-36.7, .7), (-35.3, .6), (-34.75, 1.2), (-34.45, 1.9)):
        dx = min(1, abs(x - PX) / 2.1)
        hang(q, (x, 56.4, GZ + 4.95 + 2.1 * math.sqrt(1 - dx * dx)), L)
    for _ in range(9):
        hang(q, (random.uniform(-52, -40.4), 56.9, GZ + 6.3), random.uniform(1.0, 3.4))
    for _ in range(7):
        y = random.uniform(78.5, 83)
        hang(w, (WX - 1.12, y, GZ + 6.85), random.uniform(1.0, 3.6), (-1, 0, 0))
    clear(q)
    q.finish("GardenFoliage", "Garden"); w.finish("GardenWallsRightIvyFoliage", "Garden"); wb.finish("GardenWallsRightBushFoliage", "Garden")


def drape(o, walls):
    """Day leo ap theo mat da that: chia nho tung tam, dat truoc mat tru op thay vi chim trong do; bo tam dung giua troi vi tuong o do da do."""
    from mathutils.bvhtree import BVHTree
    V, F = [], []
    for a in walls:
        k = len(V)
        V += [v.co[:] for v in a.data.vertices]; F += [[k + i for i in p.vertices] for p in a.data.polygons]
    bvh = BVHTree.FromPolygons(V, F)
    face = lambda p: bvh.ray_cast(V3((WX - 1.45, p.y, p.z)), V3((1, 0, 0)), 2.6)[0]
    me, cards = o.data, []
    uv = me.uv_layers[0].data
    for f in me.polygons:                                        # gom cac doan noi tiep thanh tam
        P, U = [me.vertices[i].co.copy() for i in f.vertices], [uv[i].uv.copy() for i in f.loop_indices]
        if cards and (P[0] - cards[-1][0][-1][0]).length < 1e-5 and (P[1] - cards[-1][0][-1][1]).length < 1e-5:
            cards[-1][0].append((P[3], P[2])); cards[-1][1].append((U[3], U[2]))
        else: cards.append(([(P[0], P[1]), (P[3], P[2])], [(U[0], U[1]), (U[3], U[2])], f.material_index))
    v, fs, us, ms, drop = [], [], [], [], 0
    for R, U, mt in cards:
        nx, G_, bare = max(2, math.ceil((R[0][1] - R[0][0]).length / .22)), [], 0
        rows = [(i, t) for i in range(len(R) - 1) for t in (0, .5)] + [(len(R) - 2, 1)]
        for i, t in rows:
            a, b_ = R[i][0].lerp(R[i + 1][0], t), R[i][1].lerp(R[i + 1][1], t)
            ua, ub = U[i][0].lerp(U[i + 1][0], t), U[i][1].lerp(U[i + 1][1], t)
            for j in range(nx + 1):
                p = a.lerp(b_, j / nx); h = face(p)
                if h is None: bare += 1
                else: p.x = min(p.x, h.x - .04 - .35 * max(0, WX - .85 - p.x))
                G_.append((p, ua.lerp(ub, j / nx)))
        if bare > .34 * len(G_): drop += 1; continue
        k, n = len(v), nx + 1
        v += [p[:] for p, _ in G_]
        for i in range(len(rows) - 1):
            for j in range(nx):
                c = [i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j]
                if (G_[c[1]][0] - G_[c[0]][0]).cross(G_[c[3]][0] - G_[c[0]][0]).x > 0: c.reverse()      # mat phai quay ra san
                fs.append([k + t for t in c]); ms.append(mt)
                for t in c: us += G_[t][1][:]
    mats, name = list(me.materials), me.name
    new = bpy.data.meshes.new("drape")
    new.from_pydata(v, [], fs)
    for m in mats: new.materials.append(m)
    new.polygons.foreach_set("material_index", ms)
    new.uv_layers.new(name="UVMap").data.foreach_set("uv", us)
    new.update()
    o.data = new
    bpy.data.meshes.remove(me); new.name = name
    print("IVY tuong phai: %d tam, bo %d tam khong co da do" % (len(cards), drop))


def wall_group():
    """Tuong phai: gop moi manh da (tuong, cong vang, go chi, hai tuong) thanh MOT vat GardenWallsRight; day leo, den, bui sang la con cua no.
    Keo GardenWallsRight la ca cum di theo. Sau do lui ca cum BACK met."""
    o = scene.objects["GardenWallsRight"]
    drape(scene.objects["GardenWallsRightIvyFoliage"], [o, scene.objects["GardenWallStubs"]])
    parts = [scene.objects[n] for n in ("GardenWallStubs", "PortalGold", "PortalPlinths", "PortalStonework", "PortalMouldings", "PortalWarden", "PortalWarden.001")]
    for p in parts:
        if p.data.users > 1: p.data = p.data.copy()
    with bpy.context.temp_override(active_object=o, object=o, selected_objects=[o] + parts, selected_editable_objects=[o] + parts):
        bpy.ops.object.join()
    c = V3((WX, 79.0, GZ))                                       # tam xoay, keo: chan tuong
    o.data.transform(Matrix.Translation(-c)); o.location = c
    bpy.context.view_layer.update()
    for n in ("GardenWallsRightIvyFoliage", "GardenWallsRightBushFoliage", "FogVolumeRaysPortalDust", "PortalGlow", "PortalGlowArch", "PortalGlowLow", "WallFill"):
        k = scene.objects[n]
        k.parent, k.matrix_parent_inverse = o, o.matrix_world.inverted()
        k.hide_select = k.type == "MESH"                         # bam trung day leo hay bui sang thi van chon buc tuong
    o.location.x += BACK
    bpy.context.view_layer.update()


def build():
    t0 = time.time()
    def lap(n):
        print("  garden", n, "%.1fs" % (time.time() - t0))
    fg = G()
    robed(fg)
    fig = fg.finish("GardenHooded", None, True)
    walls(fig); lap("walls")
    from zones import statue, arena, litter
    skip = os.environ.get("SKIP", "").split(",")          # dung thu nhanh: SKIP=statue,arena,litter
    if "statue" not in skip: statue.warden()
    dust(); lap("statue")
    if "arena" not in skip: arena.arena()
    lap("arena")
    solids(); lap("solids")
    trees(); lap("trees")
    turf(); soil(); lap("turf")
    foliage(); lap("foliage")
    if "litter" not in skip: litter.litter()
    lap("litter")
    wall_group()
    from zones import yard
    yard.yard(); lap("yard")
    for o in C["Garden"].objects:
        print("  tris", o.name, sum(len(p.vertices) - 2 for p in o.data.polygons))
