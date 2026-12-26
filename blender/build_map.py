"""Dung map gothic u am. Chay:
  blender -b --factory-startup --python blender/build_map.py
Don vi: met. Nguoi choi bat dau o (0,-98), di len phia bac (+Y) qua cau vao nha tho.
"""
import bpy, math, random, os, time
import numpy as np
from mathutils import Vector, Matrix, noise

T0 = time.time()
SEED = 7
random.seed(SEED)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = os.path.join(ROOT, "blender", "textures")
MODELS = os.path.join(ROOT, "public", "models")
os.makedirs(TEX, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene


def collection(name):
    c = bpy.data.collections.new(name)
    scene.collection.children.link(c)
    return c


C = {n: collection(n) for n in
     ("Terrain", "Cathedral", "Castle", "Bridge", "Graveyard", "Nature", "Props", "Lights", "FX", "Cameras")}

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
stone = ramp(big * .5 + idv * .5, (.20, .205, .21), (.43, .42, .39)) * (.4 + .6 * e[..., None]) * (.7 + .5 * fine[..., None])
stone = stone * (1 - .5 * np.clip(stain * 2 - 1, 0, 1)[..., None])
e2, id2 = bricks(16, 10, .004)
slate = ramp(id2, (.09, .105, .125), (.20, .215, .235)) * (.35 + .65 * e2[..., None]) * (.7 + .5 * fine[..., None])
moss = np.clip(big * 2.4 - 1.1, 0, 1)
dirt = ramp(fine, (.10, .085, .07), (.25, .22, .18))
ground = dirt * (1 - moss[..., None]) + ramp(fine, (.07, .08, .045), (.19, .20, .11)) * moss[..., None]
e3, id3 = bricks(9, 7, .010)
cob = ramp(id3, (.16, .16, .16), (.34, .33, .30)) * (.35 + .65 * e3[..., None]) * (.65 + .5 * fine[..., None])
rockh = 1 - np.abs(fnoise(1.5, 2) * 2 - 1)
rock = ramp(rockh * .6 + fine * .4, (.10, .105, .115), (.34, .33, .32))
yy = np.mgrid[0:N, 0:N][1] / N * 2 * np.pi
grain = .5 + .5 * np.sin(yy * 22 + big * 9)
wood = ramp(grain * .6 + fine * .4, (.055, .045, .038), (.17, .145, .125))

M = [
    material("Stone", stone, h_st, 5, .85),
    material("Slate", slate, e2 * (.6 + .4 * id2) + fine * .1, 5, .55),
    material("Ground", ground, fine * .6 + big, 4, .95),
    material("Cobble", cob, e3 * (.7 + .3 * id3) + fine * .15, 5, .7),
    material("Rock", rock, rockh + fine * .3, 6, .9),
    material("Wood", wood, grain * .4 + fine * .4, 4, .9),
    flat("GlassLit", (1.0, .27, .045), 1.1),
    flat("GlassDark", (.012, .018, .028), 0, .15),
    flat("Flame", (1.0, .25, .03), 5),
    flat("Iron", (.035, .033, .032), 0, .5, .8),
    flat("ClothRed", (.13, .012, .012), 0, .95),
    flat("DryGrass", (.17, .15, .085), 0, 1),
]
STONE, SLATE, GROUND, COB, ROCK, WOOD, LIT, DARK, FLAME, IRON, CLOTH, GRASS = range(12)
M[CLOTH].use_backface_culling = False
TILE = [4, 3, 6, 4, 9, 2, 1, 1, 1, 1, 1, 1]
print("textures %.1fs" % (time.time() - T0))


# ------------------------------------------------------------------ builder
class B:
    """Gom nhieu khoi vao mot mesh; UV tinh theo huong mat, dung don vi met."""

    def __init__(self):
        self.v, self.f, self.m, self.uv = [], [], [], []
        self.M = Matrix()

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

    def gable(self, hw, y0, y1, z0, z1, mat=SLATE, thick=.5):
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
        arc = arch(half, spring)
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
        a = [(-half, sill)] + arch(half, spring) + [(half, sill)]
        b = [(-half - w, sill)] + arch(half + w, spring) + [(half + w, sill)]
        for i in range(len(a) - 1):
            q = [a[i], a[i + 1], b[i + 1], b[i]]
            f0 = [(p[0], y - d / 2, p[1]) for p in q]
            f1 = [(p[0], y + d / 2, p[1]) for p in q]
            self.hull([f0, f1] + [[f0[j], f0[(j + 1) % 4], f1[(j + 1) % 4], f1[j]] for j in range(4)], mat)

    def window(self, half, sill, spring, y, glass, sides=(-1,)):
        """Tam kinh + song cua."""
        poly = [(-half, sill)] + arch(half, spring) + [(half, sill)]
        for s in sides:
            self.face([(p[0], y + s * .03, p[1]) for p in poly], (0, s, 0), glass)
        apex = spring + half * 1.732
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
    o = bpy.data.objects.new(name, me)
    o.location, o.rotation_euler, o.scale = loc, rot, (s, s, s)
    C[col].objects.link(o)
    return o


def at(x, y, z=0, deg=0):
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(deg), 4, "Z")


# ------------------------------------------------------------------ terrain
def ss(a, b, x):
    t = min(1, max(0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


KEEP = 6.0  # cao do san lau dai


def H(x, y):
    p = Vector((x, y, 0))
    n = noise.fractal(p / 28, 1, 2, 4) * 2.2 + noise.noise(p / 5) * .25
    yc = -42 + 5 * math.sin(x / 38) * ss(8, 40, abs(x))
    north = ss(yc, yc + 14, y)
    flat_in = (1 - ss(37, 44, abs(x))) * (1 - ss(90, 97, y)) * north
    path = (1 - ss(3, 11, abs(x))) * (1 - north)
    z = n * (1 - .97 * max(flat_in, path)) + KEEP * north
    cliff = noise.noise(p / 9) * 3
    z -= 30 * (1 - ss(11, 17, abs(y - yc) + cliff * ss(6, 14, abs(x))))
    z -= 34 * north * max(ss(43, 56, abs(x) + cliff), ss(96, 110, y + cliff))
    d = math.hypot(x, y - 12)
    ridge = 1 - abs(noise.fractal(p / 45 + Vector((9, 3, 0)), 1, 2, 5))
    return z + ss(120, 172, d) * (34 + 52 * ridge ** 2)


def terrain():
    step = 1.6
    xs = np.arange(-176, 176.1, step)
    ys = np.arange(-160, 196.1, step)
    nx, ny = len(xs), len(ys)
    v = [(float(x), float(y), H(float(x), float(y))) for y in ys for x in xs]
    f = [(j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i) for j in range(ny - 1) for i in range(nx - 1)]
    me = bpy.data.meshes.new("Terrain")
    me.from_pydata(v, [], f)
    for i in (GROUND, ROCK, COB):
        me.materials.append(M[i])
    me.update()
    idx = []
    for p in me.polygons:
        x, y, z = p.center
        j = noise.noise(Vector((x, y, 0)) / 3)
        if p.normal.z < .78 + j * .06:
            idx.append(1)
        elif (abs(x) < 2.6 + j * 1.6 and y < 8) or (abs(x) < 15 + j * 5 and -20 < y < 8 and j > -.25):
            idx.append(2)
        else:
            idx.append(0)
    me.polygons.foreach_set("material_index", idx)
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    uv = me.uv_layers.new(name="UVMap").data
    norm = [p.normal for p in me.polygons]
    out = []
    for k, p in enumerate(me.polygons):
        n = norm[k]
        for vi in p.vertices:
            x, y, z = v[vi]
            if idx[k] == 1:  # vach da: chieu ngang de khong bi keo gian
                out += ((x if abs(n.y) > abs(n.x) else y) / 9, z / 9)
            else:
                s = 6 if idx[k] == 0 else 4
                out += (x / s, y / s)
    uv.foreach_set("uv", out)
    place("Terrain", me, "Terrain")


terrain()
print("terrain %.1fs" % (time.time() - T0))

# ------------------------------------------------------------------ cathedral
lit = lambda p=.6: LIT if random.random() < p else DARK
K = Matrix.Translation((0, 0, KEEP))
b = B()
b.M = K
b.box(0, 40, -1.5, 34, 62, 1.7, COB)
for i in range(5):  # bac them
    b.box(0, 4.8 - i * .55, -.2, 13 + i * 1.1, 1.2, .4 - i * .08, STONE)
Y0, BAY, NB = 16, 6, 8
for s in (-1, 1):
    for i in range(NB):
        y = Y0 + BAY * (i + .5)
        side = lambda x: K @ at(s * x, y, 0, 90)
        b.M = side(8)
        b.arch_wall(BAY, 2.1, 6, 13, 1.2)
        b.arch_wall(BAY, 1.35, 19.5, 25, 1.0, z0=13, sill=15.5, glass=lit(.75))
        b.M = side(15)
        b.arch_wall(BAY, 1.3, 6.3, 10, 1.0, sill=2.6, glass=lit(.6))
    b.M = K
    # mai canh ben
    a = [(s * 15.9, Y0, 9.8), (s * 15.9, 64, 9.8), (s * 8.4, 64, 13.6), (s * 8.4, Y0, 13.6)]
    lo = [(p[0], p[1], p[2] - .4) for p in a]
    b.hull([a, lo] + [[a[i], a[(i + 1) % 4], lo[(i + 1) % 4], lo[i]] for i in range(4)], SLATE)
    b.box(s * 11.5, 64, 0, 8, 1, 12)
    for i in range(1, NB + 1):  # tru tuong + phi tru bay
        y = Y0 + BAY * i
        b.box(s * 16.6, y, 0, 2.6, 1.3, 9)
        b.box(s * 16.8, y, 9, 1.9, 1.15, 6.5)
        b.pinnacle(s * 16.8, y, 15.5, 1.15, 5.5)
        pts = [(s * (16.2 - 7.6 * math.sin(t * math.pi / 2)), y, 13.6 + 7.6 * (1 - math.cos(t * math.pi / 2)) + 1.6 * t)
               for t in (k / 6 for k in range(7))]
        for p, q in zip(pts, pts[1:]):
            b.beam(p, q, .7, 1.0)
        b.beam((s * 16.4, y, 15.4), (s * 8.4, y, 23.6), .55, .45)
        b.box(s * 8.7, y, 13, .8, 1, 13)
        b.pinnacle(s * 8.8, y, 25.2, .8, 3.6)
        b.prism(s * 7.2, y, 0, 17, .42, .42, 8)
        b.prism(s * 7.2, y, 16.6, 17.3, .45, .75, 8)
b.gable(9.1, Y0 - 1.5, 64.4, 25, 39)
b.box(0, 39.5, 38.8, .35, 49, .5, IRON)
for i in range(NB + 1):  # suon vom
    b.M = K @ at(0, Y0 + BAY * i)
    b.frame(6.9, 17, 17, 0, .5, .6)
# hau dien (apse)
P = [(8.2 * math.cos(math.radians(a)), 64 + 8.2 * math.sin(math.radians(a))) for a in range(0, 181, 36)]
for (x0, y0), (x1, y1) in zip(P, P[1:]):
    w = math.hypot(x1 - x0, y1 - y0)
    b.M = K @ at((x0 + x1) / 2, (y0 + y1) / 2, 0, math.degrees(math.atan2(y1 - y0, x1 - x0)))
    b.arch_wall(w, 1.3, 16, 25, 1, sill=4, glass=LIT)
b.M = K
for x, y in P:
    b.box(x * 1.06, 64 + (y - 64) * 1.06, 0, 1.4, 1.4, 25)
    b.pinnacle(x * 1.06, 64 + (y - 64) * 1.06, 25, 1.1, 5)
b.prism(0, 64, 25, 38, 9.4, 0, 10, SLATE)
# ban tho
b.box(0, 60, .2, 9, 5, .5)
b.box(0, 60.5, .7, 3.6, 1.3, 1.2)
# mat tien
b.M = K @ at(0, 13.5)
b.arch_wall(15.4, 2.7, 5, 13, 2.6, glass=None)
for k in range(1, 4):
    b.frame(2.7 + .35 * k, 0, 5, -1.3 - .22 * k, .35, .35)
b.box(0, 0, 13, 15.4, 2, 12.5)
b.box(0, -1.1, 12.7, 15.4, .6, .5)
b.hull([[(-9, -1, 25.5), (9, -1, 25.5), (0, -1, 40)], [(-9, 1, 25.5), (9, 1, 25.5), (0, 1, 40)],
        [(-9, -1, 25.5), (-9, 1, 25.5), (0, 1, 40), (0, -1, 40)], [(9, -1, 25.5), (9, 1, 25.5), (0, 1, 40), (0, -1, 40)],
        [(-9, -1, 25.5), (9, -1, 25.5), (9, 1, 25.5), (-9, 1, 25.5)]], STONE)
b.pinnacle(0, 0, 39.4, 1, 5)
ring = [(math.cos(i * math.tau / 24), math.sin(i * math.tau / 24)) for i in range(24)]
b.face([(4 * x, -1.06, 19.4 + 4 * z) for x, z in ring], (0, -1, 0), LIT)
b.face([(4 * x, 1.06, 19.4 + 4 * z) for x, z in ring], (0, 1, 0), LIT)
for s in (-1.2, 1.2):  # cua so hoa hong
    for r0, r1 in ((3.9, 4.5), (1.9, 2.1), (.6, .9)):
        for i in range(24):
            p, q = ring[i], ring[(i + 1) % 24]
            f = [[(r * x, s + d, 19.4 + r * z) for r, (x, z) in ((r0, p), (r0, q), (r1, q), (r1, p))] for d in (-.15, .15)]
            b.hull(f + [[f[0][j], f[0][(j + 1) % 4], f[1][(j + 1) % 4], f[1][j]] for j in range(4)], STONE)
    for i in range(12):
        a = i * math.tau / 12
        b.beam((.7 * math.cos(a), s, 19.4 + .7 * math.sin(a)), (4 * math.cos(a), s, 19.4 + 4 * math.sin(a)), .2, .16)


def tower(cx, cy, hw, top, stage, whole):
    base = K @ at(cx, cy)
    b.M = base
    b.box(0, 0, 0, hw * 2, hw * 2, stage)
    for z in (0, 12.7, 25, stage):
        b.box(0, 0, z, hw * 2 + .9, hw * 2 + .9, .55)
    for i in (-1, 1):
        for j in (-1, 1):
            b.box(i * hw, j * hw, 0, 2.2, 2.2, 14)
            b.box(i * hw, j * hw, 14, 1.7, 1.7, stage - 14 + (0 if not whole else top - stage))
    for d in range(4):
        b.M = base @ at(0, 0, 0, 90 * d) @ at(0, -hw)
        for x in (-1.9, 1.9):
            for sill, spr in ((3, 8.2), (15, 20.5)):
                b.window(.95, sill, spr, -.06, lit(.3))
                b.frame(.95, sill, spr, -.16, .28, .35)
        if whole:
            b.M = b.M @ at(0, .6)
            b.arch_wall(hw * 2, 2.0, stage + 6.2, top, 1.1, z0=stage)
            b.M = b.M @ at(0, -.5)
            b.hull([[(-2.8, -.3, top), (2.8, -.3, top), (0, -.3, top + 6)], [(-2.8, .5, top), (2.8, .5, top), (0, .5, top + 6)],
                    [(-2.8, -.3, top), (-2.8, .5, top), (0, .5, top + 6), (0, -.3, top + 6)],
                    [(2.8, -.3, top), (2.8, .5, top), (0, .5, top + 6), (0, -.3, top + 6)]], STONE)
        else:  # thap do nat
            x = -hw + .5
            while x < hw:
                b.box(x, .5, stage, 1.02, 1.0, max(.4, 7 * (.5 + .5 * math.sin(x * .7 + d * 1.9)) * random.uniform(.6, 1.1)))
                x += 1
    b.M = base
    if whole:
        b.box(0, 0, top, hw * 2 + .6, hw * 2 + .6, .5)
        b.prism(0, 0, top + .5, top + 33, hw * .98, 0, 8, SLATE)
        for i in (-1, 1):
            for j in (-1, 1):
                b.pinnacle(i * hw, j * hw, top, 1.5, 9)
        b.box(0, 0, top + 32, .16, .16, 3.4, IRON)
        b.box(0, 0, top + 34, 1.3, .16, .16, IRON)


tower(-12.6, 11, 5, 42, 30, True)
tower(12.6, 11, 5, 42, 28, False)
# thap trung tam
cb = K @ at(0, 43)
b.M = cb
b.box(0, 0, 29, 10, 10, 19)
for z in (36, 47.6):
    b.box(0, 0, z, 10.8, 10.8, .5)
for d in range(4):
    b.M = cb @ at(0, 0, 0, 90 * d) @ at(0, -5)
    for x in (-2.6, 0, 2.6):
        old = b.M
        b.M = old @ at(x, 0)
        b.window(.75, 38, 43, -.06, lit(.7))
        b.frame(.75, 38, 43, -.16, .22, .35)
        b.M = old
b.M = cb
b.prism(0, 0, 48, 92, 5.2, 0, 8, SLATE)
for i in (-1, 1):
    for j in (-1, 1):
        b.box(i * 5, j * 5, 29, 1.7, 1.7, 19)
        b.pinnacle(i * 5, j * 5, 48, 1.7, 13)
b.box(0, 0, 91, .2, .2, 5, IRON)
b.box(0, 0, 94, 1.9, .2, .2, IRON)
b.finish("Cathedral", "Cathedral")

# ghe nguyen, mot so do nga
b = B()
for i in range(9):
    for s in (-1, 1):
        if random.random() < .15:
            continue
        b.M = K @ at(s * 3.7 + random.uniform(-.2, .2), 22 + i * 3.4, .2, random.gauss(0, 5))
        b.box(0, 0, .42, 4.2, .5, .09, WOOD)
        b.box(0, .27, .3, 4.2, .08, .9, WOOD)
        for x in (-2, 2):
            b.box(x, .05, 0, .1, .6, 1.25, WOOD)
b.finish("Pews", "Cathedral")

# ------------------------------------------------------------------ castle walls
b = B()


def wall(x0, y0, x1, y1, breach=()):
    L = math.hypot(x1 - x0, y1 - y0)
    base = K @ at(x0, y0, 0, math.degrees(math.atan2(y1 - y0, x1 - x0)))
    n = round(L / 4)
    w = L / n
    for i in range(n):
        b.M = base
        x = (i + .5) * w
        if i in breach:
            for k in range(4):
                b.box(x - w / 2 + (k + .5) * w / 4, 0, -4, w / 4, 2.4, 4 + random.uniform(.6, 4.5))
            continue
        b.box(x, 0, -4, w, 2.4, 14)
        b.box(x, -1.2, 9.4, w, .5, .6)
        b.crenels(x - w / 2, x + w / 2, -1, 10)
        if i % 2:
            b.box(x, -1.5, -4, 1.2, 1.2, 11.5, taper=.8)
    b.M = K


def round_tower(x, y, r, h, roof=True):
    b.M = K @ at(x, y)
    b.prism(0, 0, -6, h, r * 1.12, r, 14)
    b.prism(0, 0, h, h + 1, r, r * 1.2, 14)
    b.prism(0, 0, h + 1, h + 1.6, r * 1.2, r * 1.2, 14)
    if roof:
        b.prism(0, 0, h + 1.6, h + r * 4.2, r * 1.25, 0, 14, SLATE)
        b.box(0, 0, h + r * 4.1, .12, .12, 2, IRON)
    else:
        for i in range(14):
            a = i * math.tau / 14
            b.box(r * math.cos(a), r * math.sin(a), h + 1.6, 1.1, 1.1, random.uniform(.2, 3))
    for a in range(0, 360, 60):
        b.M = K @ at(x, y, 0, a + 30) @ at(0, -r * 1.05)
        b.window(.4, h * .55, h * .55 + 2.2, -.05, lit(.3))
        b.frame(.4, h * .55, h * .55 + 2.2, -.1, .22, .3)
    b.M = K


wall(-34, -20, -7, -20)
wall(7, -20, 34, -20, (3, 4))
wall(-34, 86, -34, -20, (9, 10, 20))
wall(34, -20, 34, 86, (6, 14, 15))
wall(34, 86, -34, 86)
round_tower(-34, -20, 4.2, 17)
round_tower(34, -20, 4.2, 15, False)
round_tower(-34, 86, 4.2, 18)
round_tower(34, 86, 4.2, 18)
round_tower(-7.2, -20, 3.3, 18)
round_tower(7.2, -20, 3.3, 18)
b.M = K @ at(0, -20)
b.arch_wall(9, 2.5, 5, 15, 5, z0=0)
b.box(0, -2.7, 14.6, 9, .6, .5)
b.crenels(-4, 4, -2.2, 15, 0)
for x in (-2.0, -1.0, 0, 1.0, 2.0):  # luoi sat keo len
    b.box(x, -.5, 5.6, .13, .13, 3.2, IRON)
for z in (6.2, 7.2):
    b.box(0, -.5, z, 5, .1, .13, IRON)
for x in (-7.2, 7.2):  # co rach
    pts = [(-.9, 0), (-.95, -5.5), (-.5, -6.6), (-.1, -5.7), (.35, -7.2), (.8, -5.9), (.9, 0)]
    b.face([(x + px, -4.0, 14 + pz) for px, pz in pts], (0, -1, 0), CLOTH)
    b.box(x, -3.9, 14, 2.3, .14, .14, IRON)
b.finish("CastleWalls", "Castle")

# ------------------------------------------------------------------ bridge
b = B()
YA, YB, W = -62, -22, 7
for i in range(4):
    L = (YB - YA) / 4
    y = YA + L * (i + .5)
    z = lambda yy: KEEP * (yy - YA) / (YB - YA)
    b.M = at(0, y, 0, 90)
    b.arch_wall(L, 3.7, -9.5, z(y - L / 2) - .05, W, z0=-32, top1=z(y + L / 2) - .05)
    for s in (-1, 1):
        for k in range(5):
            yy = y - L / 2 + (k + .5) * L / 5
            if (i, k, s) in ((2, 1, 1), (2, 2, 1), (1, 3, -1)):
                continue
            b.M = at(s * 3.25, yy, z(yy))
            b.box(0, 0, -.4, .5, L / 5, 1.35)
            b.box(0, 0, .95, .7, L / 5, .18)
        b.M = at(s * 3.5, y - L / 2, z(y - L / 2))
        b.box(0, 0, -30, 2, 2.2, 29, taper=.75)
        b.box(0, 0, -.6, 1.3, 1.3, 2.5)
        b.box(0, 0, 1.9, 1.6, 1.6, .22)
b.M = Matrix()
z0 = KEEP
b.hull([[(-3, YA, .02), (3, YA, .02), (3, YB, z0 + .02), (-3, YB, z0 + .02)],
        [(-3, YA, -.4), (3, YA, -.4), (3, YB, z0 - .4), (-3, YB, z0 - .4)]], COB)
b.finish("Bridge", "Bridge")


# ------------------------------------------------------------------ props
def mesh_of(fn, name):
    q = B()
    fn(q)
    return q.finish(name, None, True)


def statue(q):  # ke canh mo trum mu chong kiem
    q.prism(0, 0, 0, 1.5, .55, .36, 9)
    q.prism(0, 0, 1.5, 2.05, .36, .46, 9)
    q.prism(0, 0, 2.05, 2.3, .46, .2, 9)
    q.prism(0, -.04, 2.2, 2.75, .25, .05, 8)
    for s in (-1, 1):
        q.tube((s * .42, 0, 2.05), (s * .3, -.4, 1.6), .13, .11, 6, STONE)
        q.tube((s * .3, -.4, 1.6), (0, -.55, 1.42), .11, .08, 6, STONE)
    q.box(0, -.56, 0, .13, .05, 1.4, STONE)
    q.box(0, -.56, 1.36, .55, .08, .09, STONE)
    q.box(0, -.56, 1.4, .08, .08, .38, STONE)


def brazier(q):
    for a in range(3):
        c, s = math.cos(a * math.tau / 3), math.sin(a * math.tau / 3)
        q.tube((.42 * c, .42 * s, 0), (.12 * c, .12 * s, 1.1), .035, .035, 4, IRON)
    q.prism(0, 0, 1.0, 1.32, .18, .44, 9, IRON)
    for i in range(5):
        a = i * 1.257
        q.prism(.15 * math.cos(a), .15 * math.sin(a), 1.25, 1.65 + .13 * (i % 3), .12, 0, 5, FLAME)


def candles(q):
    r = random.Random(3)
    for _ in range(11):
        x, y, h = r.gauss(0, .3), r.gauss(0, .25), r.uniform(.08, .4)
        q.prism(x, y, 0, h, .045, .04, 6, STONE)
        q.prism(x, y, h, h + .1, .022, 0, 4, FLAME)


def grave(kind):
    def f(q):
        q.box(0, 0, -.3, .95, .42, .45)
        if kind == 0:
            q.box(0, 0, .1, .7, .2, .75)
            poly = arch(.35, .85)
            a, c = [(x, -.1, z) for x, z in poly], [(x, .1, z) for x, z in poly]
            n = len(a)
            q.hull([a, c] + [[a[i], a[(i + 1) % n], c[(i + 1) % n], c[i]] for i in range(n)], STONE)
        elif kind == 1:
            q.box(0, 0, .1, .2, .18, 1.7)
            q.box(0, 0, 1.1, .85, .18, .2)
        elif kind == 2:
            q.box(0, 0, .1, .5, .5, 1.3, taper=.7)
            q.prism(0, 0, 1.4, 1.9, .3, 0, 4)
        else:
            q.box(0, -.9, -.2, .95, 2.1, .5)
            q.box(.08, -.9, .3, 1.1, 2.25, .14)
    return f


def tree(seed, size):
    def f(q):
        r = random.Random(seed)

        def grow(p, d, L, rad, lv):
            k = 3 if lv < 2 else 2
            for i in range(k):
                d = (d + Vector((r.gauss(0, .24), r.gauss(0, .24), r.gauss(.02, .15)))).normalized()
                e = p + d * L / k
                q.tube(p, e, rad, rad * .8, 6 if lv < 2 else 4 if lv < 3 else 3)
                p, rad = e, rad * .8
                if lv < 4 and (lv or i):
                    side = Vector((r.gauss(0, 1), r.gauss(0, 1), r.uniform(-.1, .6))).normalized()
                    grow(p, (d * .5 + side).normalized(), L * r.uniform(.5, .72), rad * .62, lv + 1)
            if lv < 4:
                grow(p, d, L * .6, rad, lv + 1)
        grow(Vector((0, 0, -.4)), Vector((r.gauss(0, .1), r.gauss(0, .1), 1)), size, size * .075, 0)
        for i in range(6):
            a = i * 1.05 + r.random() * .5
            q.tube((0, 0, .55), (size * .22 * math.cos(a), size * .22 * math.sin(a), -.4), size * .045, .04, 5)
    return f


def boulder(seed):
    def f(q):
        off = Vector((seed * 7.1, 3, 1))
        n, m = 9, 6
        pt = lambda i, j: (lambda v: v * (1 + .55 * noise.noise(v * 1.3 + off)) * (1 - .3 * (v.z < 0)))(
            Vector((math.sin(j / m * math.pi) * math.cos(i % n / n * math.tau),
                    math.sin(j / m * math.pi) * math.sin(i % n / n * math.tau), math.cos(j / m * math.pi) * .75)))
        for i in range(n):
            for j in range(m):
                q4 = [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)]
                q4 = q4[1:] if j == 0 else q4[:3] if j == m - 1 else q4
                q.face(q4, sum(q4, Vector()), ROCK)
    return f


ST, BR, CA = mesh_of(statue, "Statue"), mesh_of(brazier, "Brazier"), mesh_of(candles, "Candles")
GR = [mesh_of(grave(k), "Grave%d" % k) for k in range(4)]
TR = [mesh_of(tree(s, z), "DeadTree%d" % i) for i, (s, z) in enumerate(((11, 5), (23, 6), (5, 4.2), (42, 7)))]
BO = [mesh_of(boulder(i), "Boulder%d" % i) for i in range(4)]


def light(x, y, z, power, r=.25, col=(1, .48, .16)):
    d = bpy.data.lights.new("Fire", "POINT")
    d.energy, d.color, d.shadow_soft_size = power, col, r
    o = bpy.data.objects.new("Fire", d)
    o.location = (x, y, z)
    C["Lights"].objects.link(o)


def fire(x, y, z, power=260):
    place("Brazier", BR, "Props", (x, y, z), (0, 0, random.random() * 6))
    light(x, y, z + 1.9, power)


for i in range(4):
    y = YA + 10 * i
    for s in (-1, 1):
        if (i, s) == (2, 1):
            continue
        place("Statue", ST, "Props", (s * 3.5, y, KEEP * i / 4 + 2.1), (0, 0, -s * math.pi / 2), 1.15)
for x, y in ((-3.6, -88), (3.8, -74), (-4.6, -65), (4.6, -65)):
    fire(x, y, H(x, y))
for x, y in ((-4, -14), (4, -14), (-5.5, 2), (5.5, 2)):
    fire(x, y, KEEP)
for x, y in ((-5.2, 58), (5.2, 58), (-6, 38), (6, 38), (-6, 20), (6, 20)):
    fire(x, y, KEEP + .2, 420)
light(0, -20, KEEP + 6, 300)
for y in (26, 46, 62):  # sang nhe tren vom
    light(0, y, KEEP + 15, 900, 1.5, (1, .62, .34))
for x, y, z in ((-1, 60.3, 1.9), (1, 60.3, 1.9), (-2.8, 57.6, .2), (3, 57.4, .2), (-3.6, 3, .1), (3.4, 2.6, .1)):
    place("Candles", CA, "Props", (x, y, KEEP + z), (0, 0, random.random() * 6))

# nghia dia
taken = []


def free(x, y, d):
    if any((x - a) ** 2 + (y - c) ** 2 < d * d for a, c in taken):
        return False
    taken.append((x, y))
    return True


def slope(x, y):
    return abs(H(x + 1, y) - H(x - 1, y)) + abs(H(x, y + 1) - H(x, y - 1))


def add_grave(x, y, z):
    k = random.choices(range(4), (5, 3, 2, 2))[0]
    place("Grave", GR[k], "Graveyard", (x, y, z), (random.gauss(0, .09), random.gauss(0, .11), random.gauss(0, .2)),
          random.uniform(.85, 1.3))


for s in (-1, 1):
    for i in range(6):
        for j in range(9):
            x, y = s * (6.5 + i * 3.2) + random.gauss(0, .4), -100 + j * 3.9 + random.gauss(0, .5)
            if random.random() < .72 and slope(x, y) < 1.3 and free(x, y, 1.5):
                add_grave(x, y, H(x, y))
    for i in range(3):
        for j in range(5):
            x, y = s * (21 + i * 3.4) + random.gauss(0, .3), -12 + j * 4 + random.gauss(0, .3)
            if random.random() < .7 and free(x, y, 1.5):
                add_grave(x, y, H(x, y))

for x, y, k, s in ((-19, -84, 3, 1.0), (15, -88, 1, 1.0), (-17, -73, 0, 1.2), (16, -68, 3, .9), (-24, 0, 1, 1), (25, 8, 0, 1.1)):
    taken.append((x, y))
    place("DeadTree", TR[k], "Nature", (x, y, H(x, y)), (0, 0, k * 2.1 + x), s)
n = 0
while n < 38:
    x, y = random.uniform(-90, 90), random.uniform(-125, -56)
    if abs(x) > 13 and slope(x, y) < 2 and H(x, y) > -5 and free(x, y, 5):
        n += 1
        place("DeadTree", TR[random.randrange(4)], "Nature", (x, y, H(x, y)), (0, 0, random.random() * 6), random.uniform(.7, 1.3))
n = 0
while n < 110:
    x, y = random.uniform(-90, 90), random.uniform(-125, 84)
    inside = abs(x) < 33 and y > -24
    if abs(x) > 6 and not (abs(x) < 20 and y > 0) and slope(x, y) < 5 and free(x, y, 1.6):
        n += 1
        s = random.uniform(.3, .8) if inside else random.uniform(.4, 2.4)
        place("Boulder", BO[n % 4], "Nature", (x, y, H(x, y)), (random.random(), random.random(), random.random() * 6), s)

# dong do nat: thap phai va cho tuong vo
b = B()
for cx, cy, sp, cnt in ((17, 3, 4.5, 60), (22, -23.5, 4, 26), (22, -16, 4, 30), (30, 6, 3, 30), (30, 38, 3, 30), (-30, 44, 3, 30)):
    for _ in range(cnt):
        x, y = random.gauss(cx, sp * .6), random.gauss(cy, sp * .6)
        s = random.uniform(.25, 1.0)
        b.M = Matrix.Translation((x, y, H(x, y) - .1)) @ Matrix.Rotation(random.random() * 6, 4, "Z") @ Matrix.Rotation(random.gauss(0, .4), 4, "X")
        b.box(0, 0, 0, s * 1.5, s, s * .8)
b.finish("Rubble", "Props")

# nha nguyen do nat canh duong
b = B()
for i in range(4):
    b.M = at(-24, -92 + i * 5, H(-24, -86) - .6, 90)
    b.arch_wall(5, 1.4, 4, (8.5, 9, 6.6, 7.3)[i], .9, top1=(9, 6.6, 8.6, 4.6)[i])
b.M = at(-28, -72.5, H(-24, -86) - .6)
b.arch_wall(8, 1.8, 5, 9, .9, sill=2, top1=11)
b.finish("RuinedChapel", "Castle")

# co kho
b = B()
n = 0
while n < 3000:
    x = random.gauss(0, 22)
    y = random.uniform(-112, -60) if random.random() < .8 else random.uniform(-18, 14)
    if abs(x) < 3 or (y > -20 and abs(x) < 19) or abs(x) > 60 or slope(x, y) > 2:
        continue
    n += 1
    z = H(x, y) - .05
    for _ in range(7):
        a, h = random.random() * 6.28, random.uniform(.25, .75)
        px, py = x + random.gauss(0, .16), y + random.gauss(0, .16)
        dx, dy = math.cos(a), math.sin(a)
        b.face([(px - dy * .025, py + dx * .025, z), (px + dy * .025, py - dx * .025, z), (px + dx * h * .45, py + dy * h * .45, z + h)],
               (0, 0, 1), GRASS)
b.finish("Grass", "Nature")

# ------------------------------------------------------------------ sky, moon, fog
w = bpy.data.worlds.new("NightSky")
scene.world = w
w.use_nodes = True
nt = w.node_tree
nt.nodes.clear()
nn = lambda t: nt.nodes.new(t)
tc, sep, mp, ns, rp, mixn, bg, out = (nn("ShaderNode" + t) for t in
    ("TexCoord", "SeparateXYZ", "Mapping", "TexNoise", "ValToRGB", "MixRGB", "Background", "OutputWorld"))
nt.links.new(tc.outputs["Generated"], sep.inputs[0])
nt.links.new(sep.outputs["Z"], rp.inputs[0])
cr = rp.color_ramp
cr.elements[0].position, cr.elements[0].color = 0, (.085, .105, .115, 1)
cr.elements[1].position, cr.elements[1].color = .75, (.007, .011, .018, 1)
el = cr.elements.new(.22)
el.color = (.035, .050, .062, 1)
nt.links.new(tc.outputs["Generated"], mp.inputs[0])
mp.inputs["Scale"].default_value = (1.6, 1.6, 6)
nt.links.new(mp.outputs[0], ns.inputs["Vector"])
ns.inputs["Scale"].default_value = 1.8
ns.inputs["Detail"].default_value = 8
mixn.blend_type = "OVERLAY"
mixn.inputs[0].default_value = .85
nt.links.new(rp.outputs[0], mixn.inputs[1])
nt.links.new(ns.outputs[0], mixn.inputs[2])
nt.links.new(mixn.outputs[0], bg.inputs[0])
bg.inputs[1].default_value = 1.0
nt.links.new(bg.outputs[0], out.inputs[0])

me = bpy.data.meshes.new("Moon")
R = 62
me.from_pydata([(R * math.cos(i * math.tau / 64), 0, R * math.sin(i * math.tau / 64)) for i in range(64)], [], [tuple(range(64))])
mm = bpy.data.materials.new("Moon")
mm.use_nodes = True
nt = mm.node_tree
nt.nodes.clear()
em, o, ns, rp, tc = (nt.nodes.new("ShaderNode" + t) for t in ("Emission", "OutputMaterial", "TexNoise", "ValToRGB", "TexCoord"))
nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])
ns.inputs["Scale"].default_value = .035
ns.inputs["Detail"].default_value = 7
rp.color_ramp.elements[0].position, rp.color_ramp.elements[0].color = .38, (.30, .32, .31, 1)
rp.color_ramp.elements[1].position, rp.color_ramp.elements[1].color = .62, (.85, .82, .70, 1)
nt.links.new(ns.outputs[0], rp.inputs[0])
nt.links.new(rp.outputs[0], em.inputs[0])
em.inputs[1].default_value = .75
nt.links.new(em.outputs[0], o.inputs[0])
me.materials.append(mm)
moon = place("Moon", me, "FX", (62, 640, 300))

fog = B()
fog.box(0, 15, -34, 350, 350, 110, STONE)
fo = fog.finish("Fog", "FX")
fm = bpy.data.materials.new("Fog")
fm.use_nodes = True
nt = fm.node_tree
nt.nodes.clear()
o, vol, geo, sep, rng_, ns, mul = (nt.nodes.new("ShaderNode" + t) for t in
    ("OutputMaterial", "VolumePrincipled", "NewGeometry", "SeparateXYZ", "MapRange", "TexNoise", "Math"))
nt.links.new(geo.outputs["Position"], sep.inputs[0])
nt.links.new(sep.outputs["Z"], rng_.inputs["Value"])
for k, val in (("From Min", -22), ("From Max", 38), ("To Min", .0095), ("To Max", .0007)):
    rng_.inputs[k].default_value = val
nt.links.new(geo.outputs["Position"], ns.inputs["Vector"])
ns.inputs["Scale"].default_value = .035
mul.operation = "MULTIPLY"
nt.links.new(rng_.outputs[0], mul.inputs[0])
nt.links.new(ns.outputs[0], mul.inputs[1])
vol.inputs["Color"].default_value = (.62, .72, .76, 1)
vol.inputs["Anisotropy"].default_value = .35
nt.links.new(mul.outputs[0], vol.inputs["Density"])
nt.links.new(vol.outputs[0], o.inputs["Volume"])
fo.data.materials.clear()
fo.data.materials.append(fm)
fo.display_type = "WIRE"


def sun(name, frm, power, col, ang):
    d = bpy.data.lights.new(name, "SUN")
    d.energy, d.color, d.angle = power, col, math.radians(ang)
    o = bpy.data.objects.new(name, d)
    o.rotation_euler = Vector(frm).to_track_quat("Z", "Y").to_euler()
    o.location = (0, 0, 120)
    C["Lights"].objects.link(o)
    return o


sun("Moonlight", (.85, .1, .62), 4.0, (.70, .84, 1), 1.5)
fill = sun("SkyFill", (-.5, -.8, .7), .8, (.55, .72, .95), 25)
fill.data.use_shadow = False


def cam(name, loc, target, lens):
    d = bpy.data.cameras.new(name)
    d.lens, d.clip_end = lens, 2500
    o = bpy.data.objects.new(name, d)
    o.location = loc
    o.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    C["Cameras"].objects.link(o)
    return o


scene.camera = cam("Cam_Hero", (-1.5, -108, 3.4), (2, 0, 29), 25)
cam("Cam_Courtyard", (-9, -15.5, KEEP + 1.8), (2, 14, KEEP + 17), 18)
cam("Cam_Interior", (0, 17.5, KEEP + 2.2), (0, 60, KEEP + 9.5), 20)
cam("Cam_Aerial", (-105, -112, 74), (2, 12, 14), 30)

cam("Cam_Bridge", (-36, -58, 7), (3, -34, 3), 24)

start = bpy.data.objects.new("PlayerStart", None)
start.location = (0, -98, H(0, -98))
C["Props"].objects.link(start)


def put(obj, k, v):
    try:
        setattr(obj, k, v)
    except Exception as ex:
        print("SKIP", k, ex)


put(scene.render, "engine", "BLENDER_EEVEE")
put(scene.render, "resolution_x", 1600)
put(scene.render, "resolution_y", 900)
for k, val in (("taa_render_samples", 48), ("volumetric_end", 420), ("volumetric_tile_size", "4"), ("volumetric_samples", 96),
               ("use_volumetric_shadows", True), ("use_raytracing", False), ("shadow_pool_size", "1024")):
    put(scene.eevee, k, val)
put(scene.view_settings, "view_transform", "AgX")
put(scene.view_settings, "look", "AgX - High Contrast")
put(scene.view_settings, "exposure", .15)

bpy.ops.wm.save_as_mainfile(filepath=os.path.join(ROOT, "blender", "gothic_map.blend"), compress=True)
print("saved %.1fs" % (time.time() - T0))

for o in scene.objects:
    o.select_set(o.type in {"MESH", "EMPTY"} and o.users_collection[0] is not C["FX"])
bpy.ops.export_scene.gltf(filepath=os.path.join(MODELS, "gothic_map.glb"), export_format="GLB", use_selection=True,
                          export_image_format="JPEG", export_animations=False)
tris = sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in scene.objects if o.type == "MESH")
print("DONE objects=%d tris=%d %.1fs" % (len(scene.objects), tris, time.time() - T0))
