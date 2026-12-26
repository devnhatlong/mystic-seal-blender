"""Bo dung hinh dung chung cho map Seal Path. Import file nay TRUOC moi thu khac (no xoa scene)."""
import bpy, math, random, os, time
import numpy as np
from mathutils import Vector, Matrix, noise

T0 = time.time()
SEED = 7
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TEX = os.path.join(HERE, "textures", str(os.getpid()))
os.makedirs(TEX, exist_ok=True)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
C = {}


def collection(name):
    if name not in C:
        C[name] = bpy.data.collections.new(name)
        scene.collection.children.link(C[name])
    return C[name]


# ------------------------------------------------------------------ textures
N = 1024
rng = np.random.default_rng(SEED)


def fnoise(beta, lo=1):
    """Noise lap lai duoc (tileable), chuan hoa 0..1."""
    f = np.fft.fftfreq(N) * N
    r = np.hypot(*np.meshgrid(f, f))
    amp = np.where(r >= lo, np.maximum(r, 1) ** (-beta), 0)
    n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * amp).real
    a, b = np.percentile(n, (1, 99))
    return np.clip((n - a) / (b - a), 0, 1)


def bricks(rows, cols, mortar):
    y, x = np.mgrid[0:N, 0:N] / N
    warp = (fnoise(1.8, 3) - .5) * .012
    y, x = (y + warp) % 1, (x + warp.T) % 1
    r = np.floor(y * rows).astype(int)
    xs = x * cols + (r % 2) * .5
    c = np.floor(xs).astype(int) % cols
    fy, fx = y * rows % 1, xs % 1
    d = np.minimum(np.minimum(fy, 1 - fy) / rows, np.minimum(fx, 1 - fx) / cols)
    return np.clip(d / mortar, 0, 1), rng.random((rows, cols))[r, c]


def save_image(name, arr, data=False):
    im = bpy.data.images.new(name, N, N, alpha=False)
    if data:
        im.colorspace_settings.name = "Non-Color"
    px = np.ones((N, N, 4), np.float32)
    px[..., :3] = np.clip(arr, 0, 1)
    im.pixels.foreach_set(px.ravel())
    im.filepath_raw = os.path.join(TEX, name + ".png")
    im.file_format = "PNG"
    im.save()
    im.pack()
    return im


def normal_map(h, s):
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * s
    dy = (np.roll(h, -1, 0) - np.roll(h, 1, 0)) * s
    l = np.sqrt(dx * dx + dy * dy + 1)
    return np.stack([-dx / l * .5 + .5, -dy / l * .5 + .5, 1 / l * .5 + .5], -1)


def ramp(t, a, b):
    return np.array(a) * (1 - t[..., None]) + np.array(b) * t[..., None]


def material(name, color, height, strength, rough):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    t = nt.nodes.new("ShaderNodeTexImage")
    t.image = save_image(name + "_color", color)
    nt.links.new(t.outputs[0], p.inputs["Base Color"])
    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = save_image(name + "_normal", normal_map(height, strength), True)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(tn.outputs[0], nm.inputs["Color"])
    nt.links.new(nm.outputs[0], p.inputs["Normal"])
    p.inputs["Roughness"].default_value = rough
    return m


def flat(name, col, emit=0, rough=.6, metal=0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Base Color"].default_value = (*col, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    if emit:
        p.inputs["Emission Color"].default_value = (*col, 1)
        p.inputs["Emission Strength"].default_value = emit
    return m


big, fine, stain = fnoise(1.7), fnoise(1.0, 8), fnoise(1.5, 2)
e, idv = bricks(8, 4, .006)
h_st = e * (.75 + .25 * idv) + fine * .25
stone = ramp(big * .5 + idv * .5, (.13, .15, .17), (.33, .35, .36)) * (.4 + .6 * e[..., None]) * (.7 + .5 * fine[..., None])
stone = stone * (1 - .5 * np.clip(stain * 2 - 1, 0, 1)[..., None])
plain = ramp(big * .6 + fine * .4, (.13, .145, .16), (.36, .37, .37)) * (1 - .45 * np.clip(stain * 2 - 1, 0, 1)[..., None])
moss = np.clip(big * 2.4 - .8, 0, 1)
ground = ramp(fine, (.055, .055, .045), (.16, .15, .12)) * (1 - moss[..., None]) + ramp(fine, (.09, .075, .03), (.27, .22, .09)) * moss[..., None]
rockh = 1 - np.abs(fnoise(1.5, 2) * 2 - 1)
rock = ramp(rockh * .6 + fine * .4, (.075, .09, .11), (.30, .33, .36))
xx = np.mgrid[0:N, 0:N][1] / N * 2 * np.pi
def fibre(beta, k):
    """Noise keo dai doc tho go (theo truc doc cua anh), lap lai duoc."""
    f = np.fft.fftfreq(N) * N
    fx, fy = np.meshgrid(f, f)
    r = np.hypot(fx, fy * k)
    n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * np.where(r >= 3, np.maximum(r, 1) ** -beta, 0)).real
    a, b = np.percentile(n, (1, 99))
    return np.clip((n - a) / (b - a), 0, 1)


crack = np.clip((fibre(1.1, 26) - .24) / .10, 0, 1)  # vet nut toi
grain = np.clip(.75 * fibre(.9, 14) + .25 * (.5 + .5 * np.sin(xx * 9 + big * 14)), 0, 1) * (.25 + .75 * crack)
wood = ramp(grain * .6 + fine * .4, (.020, .020, .023), (.115, .106, .105))
bark = ramp(grain * .5 + fine * .5, (.045, .05, .066), (.165, .175, .22))
ropeh = .5 + .5 * np.sin(np.mgrid[0:N, 0:N].sum(0) / N * 2 * np.pi * 16)
rope_c = ramp(ropeh * .7 + fine * .3, (.07, .06, .05), (.30, .26, .21))

TILE, M, MAT = [], [], {}


def add(name, mat, tile=1):
    MAT[name] = len(M)
    M.append(mat)
    TILE.append(tile)
    return MAT[name]


STONE = add("STONE", material("Stone", stone, h_st, 5, .85), 4)          # tuong gach da
PLAIN = add("PLAIN", material("PlainStone", plain, big * .5 + fine * .5, 4, .8), 3)  # da tron: cot, gio, tuong, phien lat
GROUND = add("GROUND", material("Ground", ground, fine * .6 + big, 4, .95), 5)
ROCK = add("ROCK", material("Rock", rock, rockh + fine * .3, 7, .85), 7)
WOOD = add("WOOD", material("Wood", wood, grain * .5 + fine * .2, 3, .85), 1.6)
BARK = add("BARK", material("Bark", bark, grain * .5 + fine * .3, 3, .9), 1.2)
ROPE = add("ROPE", material("Rope", rope_c, ropeh, 5, .95), .35)
IRON = add("IRON", flat("Iron", (.045, .045, .048), 0, .45, .8))
CLOTH = add("CLOTH", flat("BannerCloth", (.045, .035, .026), 0, .95))
CARPET = add("CARPET", flat("Carpet", (.10, .035, .025), 0, .95))
PAPER = add("PAPER", flat("Paper", (.42, .40, .33), 0, .9))
GRASS = add("GRASS", flat("DryGrass", (.21, .16, .05), 0, .9))         # co vang ua
OLIVE = add("OLIVE", flat("OliveLeaf", (.115, .105, .035), 0, .85))
OCHRE = add("OCHRE", flat("OchreLeaf", (.23, .115, .025), 0, .85))        # la, duong xi vang cam
RUST = add("RUST", flat("RustLeaf", (.20, .085, .025), 0, .85))
GOLD = add("GOLD", flat("GoldGlow", (1, .62, .16), 3.0))                  # phat sang vang
GOLDSOFT = add("GOLDSOFT", flat("GoldSoft", (.95, .72, .30), .8))
CANDLE = add("CANDLE", flat("Candle", (.45, .40, .30), 0, .6))
# bong xa: cang so lon cang xa, mau cang gan mau suong
SIL1 = add("SIL1", flat("Silhouette1", (0, 0, 0), 0, 1))
SIL2 = add("SIL2", flat("Silhouette2", (0, 0, 0), 0, 1))
SIL3 = add("SIL3", flat("Silhouette3", (0, 0, 0), 0, 1))
for i_, c_ in ((SIL1, (.014, .062, .076)), (SIL2, (.027, .104, .120)), (SIL3, (.042, .148, .166))):
    p_ = next(n for n in M[i_].node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p_.inputs["Emission Color"].default_value = (*c_, 1)
    p_.inputs["Emission Strength"].default_value = 1
    p_.inputs["Specular IOR Level"].default_value = 0


# ------------------------------------------------------------------ builder
class B:
    """Gom nhieu khoi vao mot mesh; UV tinh theo huong mat, dung don vi met."""

    def __init__(self):
        self.v, self.f, self.m, self.uv = [], [], [], []
        self.M = Matrix()
        self.round = False  # True: vom tron (Roman), False: vom nhon

    def arch(self, half, spring):
        if self.round:
            return [(-half * math.cos(i * math.pi / 14), spring + half * math.sin(i * math.pi / 14)) for i in range(15)]
        return arch(half, spring)

    def face(self, pts, out, mat):
        w = [self.M @ Vector(p) for p in pts]
        n = Vector((0, 0, 0))
        for i in range(len(w)):
            a, b = w[i], w[(i + 1) % len(w)]
            n += Vector(((a.y - b.y) * (a.z + b.z), (a.z - b.z) * (a.x + b.x), (a.x - b.x) * (a.y + b.y)))
        if n.length < 1e-9:
            return
        n.normalize()
        if n.dot(self.M.to_3x3() @ Vector(out)) < 0:
            w.reverse()
            n = -n
        t = Vector((0, 0, 1)).cross(n)
        t = Vector((1, 0, 0)) if t.length < .15 else t.normalized()
        bt = n.cross(t)
        k = len(self.v)
        self.v += [tuple(p) for p in w]
        self.f.append(tuple(range(k, k + len(w))))
        self.m.append(mat)
        s = TILE[mat]
        for p in w:
            self.uv += (p.dot(t) / s, p.dot(bt) / s)

    def hull(self, faces, mat):
        """Khoi loi: tu huong mat ra ngoai tam."""
        allp = [Vector(p) for f in faces for p in f]
        c = sum(allp, Vector()) / len(allp)
        for f in faces:
            fc = sum((Vector(p) for p in f), Vector()) / len(f)
            self.face(f, fc - c, mat)

    def box(self, x, y, z, sx, sy, sz, mat=STONE, taper=1):
        """Tam x,y; day z."""
        a, b = sx / 2, sy / 2
        q = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        lo = [(x + i * a, y + j * b, z) for i, j in q]
        hi = [(x + i * a * taper, y + j * b * taper, z + sz) for i, j in q]
        self.hull([lo, hi] + [[lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]] for i in range(4)], mat)

    def prism(self, x, y, z0, z1, r0, r1, n=8, mat=STONE, rot=None):
        rot = math.pi / n if rot is None else rot
        ring = lambda r, z: [(x + r * math.cos(rot + i * math.tau / n), y + r * math.sin(rot + i * math.tau / n), z)
                             for i in range(n)]
        lo = ring(r0, z0)
        if r1 < .01:
            self.hull([lo] + [[lo[i], lo[(i + 1) % n], (x, y, z1)] for i in range(n)], mat)
        else:
            hi = ring(r1, z1)
            self.hull([lo, hi] + [[lo[i], lo[(i + 1) % n], hi[(i + 1) % n], hi[i]] for i in range(n)], mat)

    def tube(self, p0, p1, r0, r1, n=5, mat=WOOD):
        p0, p1 = Vector(p0), Vector(p1)
        q = (p1 - p0).to_track_quat("Z", "Y")
        old = self.M
        self.M = old @ Matrix.Translation(p0) @ q.to_matrix().to_4x4()
        self.prism(0, 0, 0, (p1 - p0).length, r0, max(r1, .012), n, mat)
        self.M = old

    def beam(self, p0, p1, w, h, mat=STONE):
        """Thanh hop noi hai diem trong mat phang XZ, be day w theo Y."""
        p0, p1 = Vector(p0), Vector(p1)
        d = (p1 - p0).normalized()
        u = Vector((-d.z, 0, d.x)) * h / 2
        y = Vector((0, w / 2, 0))
        a = [p0 - u - y, p0 + u - y, p0 + u + y, p0 - u + y]
        b = [p1 - u - y, p1 + u - y, p1 + u + y, p1 - u + y]
        self.hull([a, b] + [[a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]] for i in range(4)], mat)

    def gable(self, hw, y0, y1, z0, z1, mat=PLAIN, thick=.5):
        for s in (-1, 1):
            a = [(s * hw, y0, z0), (s * hw, y1, z0), (0, y1, z1), (0, y0, z1)]
            b = [(p[0], p[1], p[2] - thick) for p in a]
            self.hull([a, b] + [[a[i], a[(i + 1) % 4], b[(i + 1) % 4], b[i]] for i in range(4)], mat)

    # --- vom nhon gothic, mat tuong nam trong mat phang XZ, day theo Y
    def arch_wall(self, width, half, spring, top, thick, z0=0, sill=None, glass=None, top1=None, frame=True, mat=STONE):
        W, t = width / 2, thick / 2
        top1 = top if top1 is None else top1
        tz = lambda x: top + (top1 - top) * (x + W) / width
        sill = z0 if sill is None else sill
        arc = self.arch(half, spring)
        for s in (-1, 1):
            o = (0, s, 0)
            for a, b in ((-W, -half), (half, W)):
                self.face([(a, s * t, z0), (b, s * t, z0), (b, s * t, tz(b)), (a, s * t, tz(a))], o, mat)
            for (x0, h0), (x1, h1) in zip(arc, arc[1:]):
                self.face([(x0, s * t, h0), (x1, s * t, h1), (x1, s * t, tz(x1)), (x0, s * t, tz(x0))], o, mat)
            if sill > z0:
                self.face([(-half, s * t, z0), (half, s * t, z0), (half, s * t, sill), (-half, s * t, sill)], o, mat)
            self.face([(s * half, -t, sill), (s * half, t, sill), (s * half, t, spring), (s * half, -t, spring)],
                      (-s, 0, 0), mat)
            self.face([(s * W, -t, z0), (s * W, t, z0), (s * W, t, tz(s * W)), (s * W, -t, tz(s * W))], (s, 0, 0), mat)
        for (x0, h0), (x1, h1) in zip(arc, arc[1:]):
            self.face([(x0, -t, h0), (x1, -t, h1), (x1, t, h1), (x0, t, h0)], (-(x0 + x1) / 2, 0, spring - 9 - h0), mat)
        self.face([(-W, -t, top), (W, -t, top1), (W, t, top1), (-W, t, top)], (0, 0, 1), mat)
        if sill > z0:
            self.face([(-half, -t, sill), (half, -t, sill), (half, t, sill), (-half, t, sill)], (0, 0, 1), mat)
        if glass is not None:
            self.window(half, sill, spring, 0, glass, sides=(-1, 1))
        if frame:
            for s in (-1, 1):
                self.frame(half, sill, spring, s * (t + .1), .3, .22)

    def frame(self, half, sill, spring, y, w, d, mat=STONE):
        a = [(-half, sill)] + self.arch(half, spring) + [(half, sill)]
        b = [(-half - w, sill)] + self.arch(half + w, spring) + [(half + w, sill)]
        for i in range(len(a) - 1):
            q = [a[i], a[i + 1], b[i + 1], b[i]]
            f0 = [(p[0], y - d / 2, p[1]) for p in q]
            f1 = [(p[0], y + d / 2, p[1]) for p in q]
            self.hull([f0, f1] + [[f0[j], f0[(j + 1) % 4], f1[(j + 1) % 4], f1[j]] for j in range(4)], mat)

    def window(self, half, sill, spring, y, glass, sides=(-1,)):
        """Tam kinh + song cua."""
        poly = [(-half, sill)] + self.arch(half, spring) + [(half, sill)]
        for s in sides:
            self.face([(p[0], y + s * .03, p[1]) for p in poly], (0, s, 0), glass)
        apex = spring + half * (1 if self.round else 1.732)
        self.box(0, y, sill, .14, .22, apex - sill, STONE)
        for k in range(1, 4):
            self.box(0, y, sill + (spring - sill) * k / 3, half * 2, .18, .12, STONE)

    def pinnacle(self, x, y, z, s=1.0, h=4.0):
        self.box(x, y, z, s, s, h * .35)
        self.box(x, y, z + h * .35, s * 1.3, s * 1.3, .2)
        self.prism(x, y, z + h * .35 + .2, z + h, s * .62, 0, 4)

    def crenels(self, x0, x1, y, z, skip=.12):
        n = max(1, int((x1 - x0) / 1.8))
        for i in range(n):
            if random.random() > skip:
                self.box(x0 + (i + .5) * (x1 - x0) / n, y, z, 1.05, .6, random.uniform(.8, 1.25))

    def finish(self, name, col, mesh_only=False):
        me = bpy.data.meshes.new(name)
        me.from_pydata(self.v, [], self.f)
        used = sorted(set(self.m))
        for i in used:
            me.materials.append(M[i])
        lut = {a: i for i, a in enumerate(used)}
        me.polygons.foreach_set("material_index", [lut[i] for i in self.m])
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", self.uv)
        me.update()
        return me if mesh_only else place(name, me, col)


def arch(half, spring, n=6):
    """Diem vom nhon tu trai sang phai (x, z)."""
    r = [(-half + 2 * half * math.cos(a), spring + 2 * half * math.sin(a))
         for a in (i / n * math.pi / 3 for i in range(n + 1))]
    return [(-x, z) for x, z in r] + r[-2::-1]


def place(name, me, col, loc=(0, 0, 0), rot=(0, 0, 0), s=1):
    """Tao object tu mesh. s: so hoac bo ba."""
    o = bpy.data.objects.new(name, me)
    o.location, o.rotation_euler = loc, rot
    o.scale = s if isinstance(s, (tuple, list)) else (s, s, s)
    collection(col).objects.link(o)
    return o


def at(x, y, z=0, deg=0):
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(deg), 4, "Z")


def tilt(x, y, z, rx=0, ry=0, rz=0):
    """Ma tran dat vat bi nghieng (do)."""
    r = math.radians
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(r(rz), 4, "Z") @ Matrix.Rotation(r(ry), 4, "Y") @ Matrix.Rotation(r(rx), 4, "X")


def mesh_of(fn, name):
    """fn(b) ve vao builder o goc toa do -> mesh dung lai nhieu lan bang place()."""
    q = B()
    fn(q)
    return q.finish(name, None, True)


def light(name, kind, loc, power, col, r=.3, target=None, angle=60, shadow=True):
    d = bpy.data.lights.new(name, kind)
    d.energy, d.color, d.use_shadow = power, col, shadow
    if kind in ("POINT", "SPOT"):
        d.shadow_soft_size = r
    if kind == "SPOT":
        d.spot_size, d.spot_blend = math.radians(angle), .7
    if kind == "AREA":
        d.size = r
    o = bpy.data.objects.new(name, d)
    o.location = loc
    if target is not None:
        o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    collection("Lights").objects.link(o)
    return o


# ------------------------------------------------------------------ dia hinh: ham do cao dung chung
def ss(a, b, x):
    t = min(1, max(0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


RECTS = [  # x0, x1, y0, y1
    (-28, 16, -30, 1), (-16, 16, -1, 12.5), (-43, -14, -1, 17), (-61, -27, 40, 62), (-61, -16, 61, 110)]

# san da tron truoc tuong (khu vuon): tam, ban kinh mat san trong, ban kinh ngoai ke ca vanh, cao do mat vanh
DISC, DRI, DRO, DZ = (-36.0, 83.0), 5.3, 6.6, -.58


def edge(x, y):
    """<0: tren dao, >0: khoang cach ra ngoai mep vuc."""
    return min(max(x0 - x, x - x1, y0 - y, y - y1) for x0, x1, y0, y1 in RECTS)


def H(x, y, rough=1):
    """Cao do mat dat tai (x, y). Goi ham nay de dat moi vat len mat dat."""
    p = Vector((x, y, 0))
    n = noise.noise(p / 7) * .28 + noise.noise(p / 2.2) * .07
    if y > 28:
        z, k = -1.0, (.25 + .75 * ss(2.2, 6, abs(x + 36))) * ss(DRO + .4, DRO + 4.5, math.hypot(x - DISC[0], y - DISC[1]))     # quanh san tron: phang
    elif y > -1 and x < -14:
        z, k = -1.5 * ss(-14, -25, x), .35
    else:
        z, k = 0, .15 if y > 0 else 0
    return z + n * k * rough - (.12 if y < .4 and x > -12 else 0)


# ------------------------------------------------------------------ thuc vat, do vat dung chung (ve vao builder q)
# ------------------------------------------------------------------ thuc vat: tam cong dan anh plants/atlas.png (ve bang plants_atlas.py)
PR = random.Random(5)           # so ngau nhien rieng cho cay co: chinh cay khong lam xe dich vat khac
ATLAS = bpy.data.images.load(os.path.join(HERE, "plants", "atlas.png"))
ATLAS.pack()


def plant(name, k):
    """Vat lieu la: cat vien theo alpha, hai mat; k: mau nhan."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    N_ = lambda t: nt.nodes.new("ShaderNode" + t)
    L = nt.links.new
    tx, mx, gt, geo, sg, vm = N_("TexImage"), N_("Mix"), N_("Math"), N_("NewGeometry"), N_("Math"), N_("VectorMath")
    tx.image = ATLAS
    mx.data_type, mx.blend_type, mx.inputs[0].default_value = "RGBA", "MULTIPLY", 1
    mx.inputs[7].default_value = (*k, 1)
    L(tx.outputs[0], mx.inputs[6]); L(mx.outputs[2], p.inputs["Base Color"])
    gt.operation, gt.inputs[1].default_value = "GREATER_THAN", .38
    L(tx.outputs[1], gt.inputs[0]); L(gt.outputs[0], p.inputs["Alpha"])
    sg.operation, sg.inputs[1].default_value, sg.inputs[2].default_value = "MULTIPLY_ADD", -2, 1     # mat sau: dung lai phap tuyen huong len
    L(geo.outputs["Backfacing"], sg.inputs[0])
    vm.operation = "SCALE"
    L(geo.outputs["Normal"], vm.inputs[0]); L(sg.outputs[0], vm.inputs["Scale"]); L(vm.outputs[0], p.inputs["Normal"])
    p.inputs["Roughness"].default_value, p.inputs["Specular IOR Level"].default_value = .85, .2
    m.use_backface_culling = False
    return m


PLANT = add("PLANT", plant("Plant", (.95, .92, .86)))
PLANTMID = add("PLANTMID", plant("PlantMid", (.72, .70, .66)))
PLANTDARK = add("PLANTDARK", plant("PlantDark", (.52, .50, .46)))
CELL = {"grass": [(0, 0, 512, 512), (512, 0, 512, 512), (1024, 0, 512, 512)], "green": [(1536, 0, 512, 512), (512, 0, 512, 512)], "seed": [(0, 512, 512, 512)],
        "turf": [(512, 512, 512, 256)], "turfgreen": [(512, 768, 512, 256)], "ivy": [(0, 1536, 512, 512)], "hang": [(512, 1536, 256, 512), (768, 1536, 256, 512)], "twig": [(1536, 1536, 512, 512)]}
for i_, k_ in enumerate(("ochre", "rust", "olive", "mix")):
    CELL["fern_" + k_], CELL["spray_" + k_] = [(1024 + i_ * 256, 512, 256, 512)], [(i_ * 512, 1024, 512, 512)]
    CELL["leaf_" + k_] = [(1024 + (j % 4) * 128, 1536 + j // 4 * 256, 128, 256) for j in (2 * i_, 2 * i_ + 1)]


def kind(mat):
    """Vat lieu mau cu -> (ho mau, vat lieu la)."""
    n = M[mat].name.lower() if mat is not None else "drygrass"
    f = "olive" if "olive" in n or "moss" in n else "rust" if "rust" in n else "ochre" if any(k in n for k in ("ochre", "amber", "dryleaf")) else "grass"
    return f, PLANTDARK if "chapel" in n else PLANT if any(k in n for k in ("straw", "golden")) else PLANTMID


def quad(q, pts, uv, mat):
    k, M_ = len(q.v), getattr(q, "M", None)
    q.v += [tuple(M_ @ Vector(p)) if M_ is not None else tuple(p) for p in pts]
    q.f.append(tuple(range(k, k + 4))); q.m.append(mat)
    for u in uv: q.uv += u
    if hasattr(q, "s"): q.s.append(False)


def card(q, path, side, w, cell, mat):
    """Dai la: path = cac diem tam tu goc toi ngon; side = vector ngang (hoac danh sach); w = be rong."""
    x, y, a, b = PR.choice(CELL[cell])
    e = 3
    u0, u1, v0, v1 = (x + e) / 2048, (x + a - e) / 2048, 1 - (y + b - 1) / 2048, 1 - (y + e) / 2048
    if PR.random() < .5: u0, u1 = u1, u0
    n = len(path) - 1
    sd = side if isinstance(side, list) else [side] * (n + 1)
    for i in range(n):
        va, vb = v0 + (v1 - v0) * i / n, v0 + (v1 - v0) * (i + 1) / n
        o0, o1 = sd[i] * w / 2, sd[i + 1] * w / 2
        quad(q, [path[i] - o0, path[i] + o0, path[i + 1] + o1, path[i + 1] - o1], [(u0, va), (u1, va), (u1, vb), (u0, vb)], mat)


def sward(q, x, y, z, k, h, cell, mat, spread=.12, lean=(.25, 0), aspect=1.15):
    """k tam co dung xoay deu quanh diem, goc om theo doc dat, ngon nga theo lean."""
    tf = cell.startswith("turf")
    if tf:                       # co lun: chum tam hep xoe ra, nhin tu tren xuong khong thanh vet thang
        k, aspect, spread = max(3, k + 2), aspect * .5, max(spread, h * .45)
    a0 = PR.random() * math.pi
    for i in range(k):
        a = a0 + math.pi * (i + PR.uniform(-.2, .2)) / k
        s, hh = Vector((math.cos(a), math.sin(a), 0)), h * PR.uniform(.8, 1.2)
        c = Vector((x + PR.gauss(0, spread), y + PR.gauss(0, spread), 0))
        w = hh * aspect * PR.uniform(.9, 1.2)
        if z is None:
            g = H(c.x, c.y)
            t = max(-.35, min(.35, (H(c.x + s.x * w * .3, c.y + s.y * w * .3) - H(c.x - s.x * w * .3, c.y - s.y * w * .3)) / (w * .6)))
        else:
            g, t = z, 0
        c.z = g - .035 * min(1, hh * 2)
        s = s + Vector((0, 0, t))
        b = Vector((lean[0] * PR.uniform(.5, 1.5) + PR.gauss(0, .10), lean[1] + PR.gauss(0, .12), 0)) * hh
        if tf: b += Vector((-s.y, s.x, 0)) * hh * PR.choice((-1, 1)) * PR.uniform(.35, .75)
        card(q, [c, c + Vector((0, 0, hh * .52)) + b * .28, c + Vector((0, 0, hh * .97)) + b] if hh > .34 else [c, c + Vector((0, 0, hh)) + b * .8], s, w, cell, mat)


def leaf(q, p, d, L, w, mat):
    """Mot chiec la: hai doan, hoi gap cong."""
    f, mt = kind(mat)
    p, d = Vector(p), Vector(d).normalized()
    s = d.cross(Vector((PR.gauss(0, .4), PR.gauss(0, .4), 1)))
    if s.length < .05: s = Vector((1, 0, 0))
    s.normalize()
    up = s.cross(d)
    card(q, [p, p + d * L * .62 + up * L * .10, p + d * L * 1.15 - up * L * PR.uniform(0, .18)], s, L * .62, "leaf_" + ("mix" if f == "grass" else f), mt)


def twigs_end(q, p, d, L, r=PR):
    """Chum canh con manh, cong, lac dac la o dau canh cay."""
    p, d = Vector(p), Vector(d).normalized()
    s = d.cross(Vector((r.gauss(0, .5), 1, r.gauss(0, .5))))
    if s.length < .05: return
    L = min(L, .7)
    card(q, [p - d * L * .04, p + d * L * .5, p + d * L * .95 + Vector((L * .10, 0, -L * r.uniform(0, .14)))], s.normalized(), L, "twig", PLANTDARK)


def grass(q, x, y, z=None, n=9, h=.55, mat=None, wind=.35):
    """Bui co vang ua, nga theo gio +X."""
    f, mt = kind(mat)
    green = f == "olive" or (mat is None and PR.random() < .2)
    if h < .27:
        sward(q, x, y, z, 1 if n < 7 else 2, h * 1.35, "turfgreen" if green else "turf", mt, .10, (wind * .5, 0), 2.2)
    else:
        sward(q, x, y, z, 1 if n < 6 else 2 if n < 10 else 3, h * 1.3, "green" if green else "grass", mt, .11, (wind * .8, 0))


def fern(q, x, y, z=None, s=.8, mat=None):
    """Duong xi: cac tau la cong vom xoe tron."""
    z = H(x, y) if z is None else z
    f, mt = kind(mat if mat is not None else PR.choice((OCHRE, OCHRE, RUST, OLIVE)))
    n = PR.randint(6, 8)
    for i in range(n):
        a = i * math.tau / n + PR.uniform(-.3, .3)
        d, L, up = Vector((math.cos(a), math.sin(a), 0)), s * PR.uniform(.75, 1.2), PR.uniform(.85, 1.35)
        path = [Vector((x, y, z - .03)) + d * L * .92 * t + Vector((0, 0, L * (up * t - .95 * t * t))) for t in (0, .28, .55, .8, 1)]
        r = PR.gauss(0, .25)
        card(q, path, Vector((-d.y, d.x, r)).normalized(), L * .5, "fern_" + ("mix" if f == "grass" or PR.random() < .2 else f), mt)


def sprays(q, c, n, s, fams, mt, rise=(.35, 1.0), flat=.8, droop=.28):
    """n canh la toa ra tu goc c, dai ~ s: moi canh mot tam cong ru ngon."""
    for i in range(n):
        a = i * 2.4 + PR.uniform(-.4, .4)
        e = PR.uniform(*rise)
        d = Vector((math.cos(a) * flat, math.sin(a) * flat, e)).normalized()
        L = s * PR.uniform(.72, 1.15)
        sd = Vector((-math.sin(a), math.cos(a), 0)) * math.cos(r := PR.uniform(-.9, .9)) + Vector((0, 0, 1)).cross(Vector((-math.sin(a), math.cos(a), 0))) * math.sin(r) * .6 + Vector((0, 0, math.sin(r) * .7))
        sd = (sd - d * sd.dot(d)).normalized()
        b = Vector(c) + Vector((math.cos(a), math.sin(a), 0)) * s * PR.uniform(0, .10)
        card(q, [b, b + d * L * .5 + Vector((0, 0, L * .04)), b + d * L * .97 - Vector((0, 0, L * PR.uniform(.3, 1) * droop))], sd, L, "spray_" + PR.choice(fams), mt)


def fams_of(mats):
    k = [kind(m) for m in mats]
    f = [("mix" if a == "grass" else a) for a, _ in k]
    return f + (["mix"] if len(set(f)) > 1 else []), k[0][1]


def bush(q, x, y, z=None, s=1.0, n=70, mats=None):
    """Bui cay la: canh la toa tron, them vai canh thap sat dat."""
    z = H(x, y) if z is None else z
    f, mt = fams_of(mats or (OCHRE, RUST, OLIVE, OLIVE))
    k = max(6, min(14, int(n / 10)))
    c = Vector((x, y, z - .06))
    if s > .95:                  # bui lon: ghep nhieu cum nho de la giu dung co
        m = min(8, round((s / .72) ** 2))
        for i in range(m):
            a, r = i * 2.4 + PR.uniform(-.3, .3), (s - .6) * .62 * math.sqrt((i + .3) / m)
            ci = c + Vector((math.cos(a) * r, math.sin(a) * r, (s - .75) * .8 * (1 - i / m)))
            if ci.z - c.z > .2: q.tube(c, ci, .016, .010, 3, BARK)
            sprays(q, ci, 6, .78, f, mt, (.3, 1.8))
        return sprays(q, c, 5, .8, f, mt, (.15, .5), 1.0)
    sprays(q, c, k * 2 // 3, s * 1.05, f, mt, (.6, 2.2))
    sprays(q, c, k - k * 2 // 3, s * .8, f, mt, (.15, .5), 1.0)


def creeper(q, c, u, nrm, w, h, cell):
    """Mot mang day leo ap tuong, hoi phong ra giua; c: tam."""
    c, up = Vector(c), Vector((0, 0, 1))
    b = PR.uniform(.06, .16)
    if cell == "hang":
        card(q, [c - up * h * t + nrm * (b * math.sin(math.pi * min(1, t + .15)) + .03) for t in (1, .66, .33, 0)], (u + nrm * PR.gauss(0, .3)).normalized(), w, cell, PLANTMID)
    else:
        card(q, [c + up * h * (t - .5) + nrm * (b * math.sin(math.pi * t) + .03) for t in (0, .5, 1)], (u + nrm * PR.gauss(0, .12) + up * PR.gauss(0, .15)).normalized(), w, cell, PLANTMID)


def ivy(q, o, u, nrm, w, h, n, down=False, ls=.17, mats=(OLIVE, OLIVE, OLIVE, OCHRE)):
    """Thuong xuan phu tuong: o goc, u huong ngang, nrm phap tuyen; down: ru tu tren xuong."""
    o, u, nrm = Vector(o), Vector(u), Vector(nrm)
    for i in range(n):
        x, L = w * (i + PR.random()) / n, h * PR.uniform(.35, 1)
        if down:
            hh = min(L, 1.9)
            creeper(q, o + u * x + Vector((0, 0, h + .1)), u, nrm, max(.35, hh * .5), hh, "hang")
            if L > 1.9: creeper(q, o + u * (x + PR.gauss(0, .1)) + Vector((0, 0, h - hh * .8)), u, nrm, .7, min(1.6, L - 1.5), "hang")
        else:
            z = 0
            while z < L:                       # dai hep, la to; tuong rong thi xen mang lon
                if w > 2 and PR.random() < .5:
                    s = min(L - z + .5, PR.uniform(1.3, 1.9))
                    creeper(q, o + u * x + Vector((0, 0, z + s * .42)), u, nrm, s, s, "ivy")
                else:
                    s = max(.9, min(L - z + .3, PR.uniform(1.3, 1.8)))
                    k = s * .5
                    creeper(q, o + u * max(k * .4, min(w - k * .4, x + PR.gauss(0, .15))) + Vector((0, 0, z + s * .95)), u, nrm, k, s, "hang")
                z += s * .6


def plant_prune():
    """Don co sau khi dung xong moi khu: bo tam co bi van, da de len; ha tam co lo lung xuong mat do gan nhat."""
    ids = {M[i].name for i in (PLANT, PLANTMID, PLANTDARK)}
    leafy = [o for o in scene.objects if o.type == "MESH" and any(m and m.name in ids for m in o.data.materials)]
    skip = [o for o in scene.objects if o in leafy or any(k in o.name for k in ("FogVolume", "Ember", "Rift", "Vista", "Rope", "Twigs"))]
    soft = [o for o in scene.objects if o.name == "Terrain" or "Turf" in o.name]
    jobs = []
    for o in leafy:
        if o.matrix_world != Matrix(): continue          # cay dat lai nhieu lan: khong co co
        me, uv = o.data, o.data.uv_layers[0].data
        ok = [i for i, m in enumerate(me.materials) if m and m.name in ids]
        run, last = [], None
        for p in me.polygons:
            if p.material_index not in ok or len(p.vertices) != 4:
                last = None; continue
            v = [me.vertices[i].co for i in p.vertices]
            if last and (v[0] - last[3]).length < 1e-5 and (v[1] - last[2]).length < 1e-5:
                run[-1][0].append(p.index)
            else:
                u = uv[p.loop_start].uv
                run.append([[p.index], v[0].copy(), v[1].copy(), None, u.y > .75 or (u.y > .49 and u.x < .5 and p.normal.length > 0)])
            run[-1][3] = (v[2] + v[3]) / 2
            last = v
        jobs.append((o, [r for r in run if r[4]]))
    dg, sc = bpy.context.evaluated_depsgraph_get(), bpy.context.scene
    for o in skip + soft: o.hide_viewport = True
    dg.update()
    kill, up, cut, low = {}, Vector((0, 0, 1)), 0, 0
    for o, run in jobs:
        kill[o.name] = [False] * len(run)
        for i, (_, a, b, top, _) in enumerate(run):
            m = (a + b) / 2
            h = top.z - m.z
            if h > .02 and any(sc.ray_cast(dg, p + up * .055, up, distance=max(.03, h * .8 - .055))[0] for p in (m, m.lerp(a, .45), m.lerp(b, .45))):
                kill[o.name][i] = True; cut += 1
    for o in soft: o.hide_viewport = False
    dg.update()
    for o, run in jobs:
        dead, me = [], o.data
        for i, (fs, a, b, top, _) in enumerate(run):
            if kill[o.name][i]:
                dead += fs; continue
            m = (a + b) / 2
            hit, p, *_ = sc.ray_cast(dg, m + up * .12, -up, distance=1.2)
            if not hit: dead += fs; cut += 1
            elif m.z - p.z > .03:
                for f in fs:
                    for k in me.polygons[f].vertices: me.vertices[k].co.z -= m.z - p.z + .02
                low += 1
        if dead:
            import bmesh
            bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[i] for i in dead], context="FACES")
            bm.to_mesh(me); bm.free()
    for o in skip: o.hide_viewport = False
    dg.update()
    print("PLANT prune: %d tam, bo %d, ha %d" % (sum(len(r) for _, r in jobs), cut, low))


def plant_normals():
    """Phap tuyen cua la nghieng han len troi: anh sang chuyen mem, khong lo tung manh phang."""
    ids, done = {M[i].name for i in (PLANT, PLANTMID, PLANTDARK)}, 0
    for me in bpy.data.meshes:
        slot = [i for i, m in enumerate(me.materials) if m and m.name in ids]
        if not slot or not me.polygons: continue
        n = len(me.polygons)
        mi, cnt, nr = np.empty(n, np.int32), np.empty(n, np.int32), np.empty(n * 3, np.float32)
        me.polygons.foreach_get("material_index", mi); me.polygons.foreach_get("loop_total", cnt); me.polygons.foreach_get("normal", nr)
        nr = nr.reshape(-1, 3)
        k = np.isin(mi, slot)
        if "Ivy" in me.name:         # day leo ap tuong: giu huong mat tuong, khong lat, de sang toi theo tuong va khong co vet cat ngang
            nr[k] = nr[k] * .9 + (0, 0, .25)
        else:
            nr[k] = nr[k] * np.where(nr[k][:, 2:] < 0, -1, 1) * .45 + (0, 0, .8)
        nr[k] /= np.linalg.norm(nr[k], axis=1)[:, None]
        me.normals_split_custom_set(np.repeat(nr, cnt, 0).tolist())
        done += 1
    print("PLANT normals: %d mesh" % done)


def wind_tree(seed, size=7, leaves=True, wind=(1, 0, 0)):
    """Ham ve cay bi gio thoi nga ve +X. Dung: mesh_of(wind_tree(3, 8), 'WindTree3')."""
    W = Vector(wind)

    def f(q):
        r = random.Random(seed)

        def grow(p, d, L, rad, lv):
            k = 5 if lv == 0 else 4 if lv < 3 else 3
            for i in range(k):
                d = (d + W * (.07 + .07 * lv) + Vector((r.gauss(0, .13), r.gauss(0, .15), r.gauss(0, .10)))).normalized()
                e_ = p + d * L / k
                q.tube(p, e_, rad, rad * .84, 7 if lv == 0 else 5 if lv == 1 else 3, BARK)
                p, rad = e_, rad * .84
                if lv < 4 and (lv > 0 or i >= 2):
                    for _ in range(2 if lv else 1):
                        s_ = Vector((r.gauss(.35, .45), r.gauss(0, .85), r.uniform(-.15, .75))).normalized()
                        grow(p, (d * .7 + s_).normalized(), L * r.uniform(.45, .68), rad * .55, lv + 1)
                if leaves and lv >= 3 and r.random() < .55:
                    dd = (d + Vector((r.gauss(0, .6), r.gauss(0, .6), r.gauss(0, .6)))).normalized()
                    leaf(q, p, dd, r.uniform(.06, .11), .1, r.choice((OLIVE, OLIVE, OCHRE)))
        grow(Vector((0, 0, -.3)), Vector((.28, r.gauss(0, .1), 1)).normalized(), size * .78, size * .042, 0)
        for i in range(5):
            a = i * 1.257 + r.random() * .5
            q.tube((0, 0, .35), (size * .13 * math.cos(a), size * .13 * math.sin(a), -.35), size * .026, .03, 5, BARK)
    return f


def vine(q, pts, r=.07, thorns=True, mat=None):
    """Day gai leo qua danh sach diem."""
    mat = BARK if mat is None else mat
    pts = [Vector(p) for p in pts]
    for i, (a, b_) in enumerate(zip(pts, pts[1:])):
        n = max(2, int((b_ - a).length / .35))
        prev = a
        for k in range(1, n + 1):
            p = a.lerp(b_, k / n) + (Vector([random.gauss(0, r * .6) for _ in range(3)]) if k < n else Vector())
            rr = r * (1 - .6 * (i + k / n) / len(pts))
            q.tube(prev, p, rr, rr * .92, 5, mat)
            if thorns and random.random() < .7:
                t = Vector([random.gauss(0, 1) for _ in range(3)]).normalized()
                q.tube(p, p + t * r * 3.2, rr * .45, 0, 3, mat)
            prev = p


def rope(q, p0, p1, sag=.5, r=.05, n=12):
    """Day thung vong xuong; tra ve cac diem de buoc day treo."""
    p0, p1 = Vector(p0), Vector(p1)
    P = [p0.lerp(p1, i / n) - Vector((0, 0, sag * 4 * (i / n) * (1 - i / n))) for i in range(n + 1)]
    for a, b_ in zip(P, P[1:]):
        q.tube(a, b_, r, r, 6, ROPE)
    return P


def finial(q, x, y, z, h=2.0, s=.35):
    """Ngon thap gothic co gai la (crocket)."""
    q.box(x, y, z, s * 1.7, s * 1.7, h * .1, PLAIN)
    q.box(x, y, z + h * .1, s * 1.15, s * 1.15, h * .2, PLAIN)
    q.prism(x, y, z + h * .3, z + h * .36, s * 1.05, s * 1.05, 4, PLAIN)
    q.prism(x, y, z + h * .36, z + h, s * .62, .02, 4, PLAIN)
    for k in range(3):
        zz, rr = z + h * (.46 + .16 * k), s * (.95 - .24 * k)
        q.prism(x, y, zz, zz + h * .035, rr * .35, rr, 4, PLAIN, rot=0)
        q.prism(x, y, zz + h * .035, zz + h * .09, rr, rr * .2, 4, PLAIN, rot=0)


def column(q, x, y, z, h, r=.35, n=12):
    """Cot tron co de va dau cot."""
    q.box(x, y, z, r * 2.9, r * 2.9, r * .5, PLAIN)
    q.prism(x, y, z + r * .5, z + r * .9, r * 1.4, r * 1.1, n, PLAIN)
    q.prism(x, y, z + r * .9, z + h - r * 1.2, r, r * .92, n, PLAIN)
    q.prism(x, y, z + h - r * 1.2, z + h - r * .4, r * .95, r * 1.45, n, PLAIN)
    q.box(x, y, z + h - r * .4, r * 3, r * 3, r * .4, PLAIN)


def slab(q, x, y, z, w, d, h=.14, mat=None, jitter=.12, rz=None, tiltdeg=2.0):
    """Phien da/van khong deu, hoi nghieng. z la MAT TREN."""
    rz = random.uniform(0, 360) if rz is None else rz
    old = q.M
    q.M = old @ tilt(x, y, z - h, random.gauss(0, tiltdeg), random.gauss(0, tiltdeg), rz)
    k = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    c = [(i * w / 2 + random.uniform(-1, 1) * jitter * w, j * d / 2 + random.uniform(-1, 1) * jitter * d) for i, j in k]
    lo, hi = [(a, b_, 0) for a, b_ in c], [(a * .96, b_ * .96, h) for a, b_ in c]
    q.hull([lo, hi] + [[lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]] for i in range(4)], PLAIN if mat is None else mat)
    q.M = old


def rocks(q, x, y, z, w, d, h, n=5, mat=None):
    """Cum da tang goc canh, dung dung nhu cot da nut."""
    for _ in range(n):
        old = q.M
        s = random.uniform(.45, 1)
        q.M = old @ tilt(x + random.uniform(-.5, .5) * w, y + random.uniform(-.5, .5) * d, z - .4, random.gauss(0, 9), random.gauss(0, 9), random.uniform(0, 360))
        m = random.choice((5, 6))
        rr = [random.uniform(.75, 1.15) for _ in range(m)]
        R = min(w, d) * .42 * s
        ring = lambda k, zz, tz: [(R * k * rr[i] * math.cos(i * math.tau / m), R * k * rr[i] * math.sin(i * math.tau / m), zz + tz * math.cos(i * math.tau / m)) for i in range(m)]
        a, b_, c = ring(1.1, 0, 0), ring(1, h * s * .7, .1 * h), ring(.6, h * s, .22 * h * s)
        cen = Vector((0, 0, h * s / 2))
        for lo, hi in ((a, b_), (b_, c)):
            for i in range(m):
                j = (i + 1) % m
                for tri in ([lo[i], lo[j], hi[j]], [lo[i], hi[j], hi[i]]):
                    q.face(tri, sum((Vector(p) for p in tri), Vector()) / 3 - cen, ROCK if mat is None else mat)
        top = sum((Vector(p) for p in c), Vector()) / m
        for i in range(m):
            q.face([c[i], c[(i + 1) % m], top], (0, 0, 1), ROCK if mat is None else mat)
        q.M = old


def crate(q, x, y, z, s=.9, rz=0, lid=True):
    old = q.M
    q.M = old @ at(x, y, z, rz)
    q.box(0, 0, .04, s * .94, s * .94, s * .74, WOOD)
    for i in (-1, 1):
        for k in range(3):
            q.box(0, i * s * .49, .04 + k * s * .26, s, .05, s * .23, WOOD)
            q.box(i * s * .49, 0, .04 + k * s * .26, .05, s, s * .23, WOOD)
        for j in (-1, 1):
            q.box(i * s * .48, j * s * .48, 0, .11, .11, s * .84, WOOD)
    if lid:
        for k in range(4):
            q.box(0, (k - 1.5) * s * .25, s * .8, s * 1.04, s * .23, .05, WOOD)
    q.M = old


def barrel(q, x, y, z, r=.36, h=.95):
    q.prism(x, y, z, z + h * .5, r * .84, r, 12, WOOD)
    q.prism(x, y, z + h * .5, z + h, r, r * .84, 12, WOOD)
    for t in (.1, .33, .67, .9):
        q.prism(x, y, z + h * t - .025, z + h * t + .025, r * 1.03 - abs(t - .5) * r * .32, r * 1.03 - abs(t - .5) * r * .32, 12, IRON)


def banner(q, x, y, z, h=5.5, lean=(6, 8), w=1.1, L=2.4, rz=0, wind=.5):
    """Cot co nghieng, co rach bay theo gio."""
    old = q.M
    q.M = old @ tilt(x, y, z - .3, lean[0], lean[1], rz)
    q.tube((0, 0, 0), (0, 0, h), .05, .04, 6, WOOD)
    q.prism(0, 0, h, h + .5, .09, 0, 4, IRON)
    q.tube((-w * .1, 0, h - .2), (w, 0, h - .2), .035, .035, 5, WOOD)
    nx, nz = 6, 9
    end = [L * random.uniform(.55, 1) for _ in range(nx + 1)]
    pt = lambda i, k: Vector((w * i / nx + wind * (end[i] * k / nz) ** 1.4 * .45, .16 * math.sin(i * 1.3 + k * .8) * k / nz, h - .22 - end[i] * k / nz))
    for i in range(nx):
        for k in range(nz):
            if k > 4 and random.random() < .22:
                continue
            q.face([pt(i, k), pt(i + 1, k), pt(i + 1, k + 1), pt(i, k + 1)], (0, -1, 0), CLOTH)
    q.M = old


def hooded(q, h=2.6, sword=True):
    """Tuong nguoi trum mu goc cua Mystic Seal, dung o goc toa do, mat nhin ve -Y."""
    k = h / 2.75
    old = q.M
    q.M = old @ Matrix.Scale(k, 4)
    for z0, z1, r0, r1 in ((0, .5, .62, .5), (.5, 1.4, .5, .37), (1.4, 1.95, .37, .46), (1.95, 2.2, .46, .24)):
        q.prism(0, 0, z0, z1, r0, r1, 12, PLAIN)
    for i in range(9):  # nep ao
        a = i * math.tau / 9
        q.tube((.6 * math.cos(a), .6 * math.sin(a), 0), (.36 * math.cos(a), .36 * math.sin(a), 1.9), .07, .03, 4, PLAIN)
    q.prism(0, -.03, 2.1, 2.45, .25, .24, 9, PLAIN)
    q.prism(0, -.0, 2.45, 2.8, .24, .04, 9, PLAIN)
    for s in (-1, 1):
        q.tube((s * .42, 0, 1.98), (s * .34, -.36, 1.55), .13, .12, 7, PLAIN)
        q.tube((s * .34, -.36, 1.55), (0, -.52, 1.42), .12, .08, 7, PLAIN)
    if sword:
        q.box(0, -.55, .02, .12, .05, 1.35, PLAIN)
        q.box(0, -.55, 1.33, .5, .08, .08, PLAIN)
        q.box(0, -.55, 1.4, .07, .07, .3, PLAIN)
    q.M = old
