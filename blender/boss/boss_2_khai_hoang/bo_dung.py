"""Bo cong cu dung boss 2 (lay tu boss 1): luoi, nhieu (noise), nuong vat lieu, gan trong so xuong, chup so voi anh thiet ke.
Moi bo phan (bo_phan/*.py) dung:  from bo_dung import *"""
import bpy, bmesh, numpy as np, math, os, sys, random, time
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.dont_write_bytecode = True
from khung import *
TEX, PARTS, REF = (os.path.join(HERE, d) for d in ("tex", "parts", "ref"))
ANH = os.path.join(HERE, "anh")
T0 = time.time()
A3 = lambda *a: np.array(a, float)


def srgb(h):
    """'#B08D4C' hoac ten trong MAU -> mau tuyen tinh (r, g, b) cho nut vat lieu."""
    h = MAU.get(h, h).lstrip("#"); c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]; return tuple(x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c)


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.unit_settings.system = "METRIC"
    return s


# ================================================================== nhieu, chay theo mang (N, 3)
def _hash(i, seed):
    h = (i[..., 0] * 374761393 + i[..., 1] * 668265263 + i[..., 2] * 2147483647 + seed * 1274126177) & 0xffffffff
    h = ((h ^ (h >> 13)) * 1274126177) & 0xffffffff
    return h ^ (h >> 16)


def perlin(P, seed=0):
    P = np.asarray(P, float); i = np.floor(P).astype(np.int64); f = P - i; u = f * f * f * (f * (f * 6 - 15) + 10); r = 0
    for c in range(8):
        o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1]); h = _hash(i + o, seed)
        a = (h & 0xffff) / 65535 * 2 * np.pi; z = (h >> 16 & 0xffff) / 32767.5 - 1; q = np.sqrt(np.maximum(1 - z * z, 0)); d = f - o
        r = r + (d[..., 0] * np.cos(a) * q + d[..., 1] * np.sin(a) * q + d[..., 2] * z) * np.prod(np.where(o, u, 1 - u), -1)
    return r * 1.5


def fbm(P, freq=1., octv=4, gain=.5, seed=0):
    """Nhieu nhieu tang, khoang -1..1. freq = so gon tren 1 met."""
    P = np.asarray(P, float); r, a, s = 0, 1, 0
    for k in range(octv): r = r + a * perlin(P * freq * 2 ** k + k * 17.3, seed + k); s += a; a *= gain
    return r / s


def ridged(P, freq=1., octv=4, gain=.5, seed=0):
    """Gan noi nhon: 0..1, 1 o dinh gan."""
    P = np.asarray(P, float); r, a, s = 0, 1, 0
    for k in range(octv): r = r + a * (1 - np.abs(perlin(P * freq * 2 ** k + k * 9.1, seed + k)) * 2).clip(0, 1) ** 2; s += a; a *= gain
    return r / s


def cells(P, freq=1., seed=0):
    """Voronoi: tra ve F1, F2, ma o (0..1). F2-F1 nho = ranh giua hai o."""
    P = np.asarray(P, float).reshape(-1, 3) * freq; i = np.floor(P).astype(np.int64); f1 = np.full(len(P), 9.); f2 = f1.copy(); id_ = np.zeros(len(P))
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                q = i + (x, y, z); h = _hash(q, seed); h2 = _hash(q, seed + 77)
                c = q + np.stack([(h & 1023) / 1023, (h >> 10 & 1023) / 1023, (h2 & 1023) / 1023], -1); d = np.linalg.norm(P - c, axis=-1)
                m = d < f1; f2 = np.where(m, f1, np.minimum(f2, d)); id_ = np.where(m, (h2 >> 10 & 1023) / 1023, id_); f1 = np.where(m, d, f1)
    return f1, f2, id_


def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


# ================================================================== luoi
def mesh(name, v, f, mat=None, smooth=True, uv=None):
    """uv: (so goc, 2) theo thu tu goc mat."""
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, p)) for p in v], [], [tuple(map(int, q)) for q in f]); me.validate(); me.update()
    me.polygons.foreach_set("use_smooth", [smooth] * len(me.polygons))
    if uv is not None: me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, np.float32).ravel())
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def spline(P, n):
    """Catmull-Rom qua cac diem P (k, d) -> n mau."""
    P = np.asarray(P, float); k = len(P) - 1; t = np.linspace(0, k, n); i = np.minimum(t.astype(int), k - 1); u = (t - i)[:, None]
    a, b, c, d = P[np.maximum(i - 1, 0)], P[i], P[i + 1], P[np.minimum(i + 2, k)]
    return .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)


def frames(C, up=(0, 0, 1)):
    """Khung song song doc duong C: tiep tuyen T, ngang N, doc B (khong xoan)."""
    C = np.asarray(C, float); T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12
    n = np.cross(np.asarray(up, float), T[0]); n = n if np.linalg.norm(n) > .05 else np.cross((1, .1, 0), T[0]); N = [n / np.linalg.norm(n)]
    for t in T[1:]: q = N[-1] - t * (N[-1] @ t); N.append(q / np.linalg.norm(q))
    N = np.array(N); return T, N, np.cross(T, N)


def tube(name, C, r, n=16, up=(0, 0, 1), sec=None, mat=None, caps=True):
    """Ong doc duong C (m, 3). r: so, (m,) hoac (m, 2) = ban kinh theo N va B. sec(a, t) -> he so ban kinh (a: goc (m,n), t: 0..1 doc ong). Co UV (vong, doc)."""
    C = np.asarray(C, float); m = len(C); r = np.asarray(r, float); r = np.broadcast_to(r[:, None] if r.ndim == 1 else r, (m, 2)) if r.ndim else np.full((m, 2), float(r))
    T, N, B = frames(C, up); a = np.linspace(0, 2 * np.pi, n, False)[None].repeat(m, 0); t = np.linspace(0, 1, m)[:, None].repeat(n, 1); k = sec(a, t) if sec else 1.
    v = C[:, None] + N[:, None] * (np.cos(a) * r[:, :1] * k)[..., None] + B[:, None] * (np.sin(a) * r[:, 1:] * k)[..., None]
    v = v.reshape(-1, 3); f, uv = [], []; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]
    for i in range(m - 1):
        for j in range(n):
            q = (j + 1) % n; f.append((i * n + j, i * n + q, (i + 1) * n + q, (i + 1) * n + j)); uv += [(j / n, L[i]), ((j + 1) / n, L[i]), ((j + 1) / n, L[i + 1]), (j / n, L[i + 1])]
    if caps:
        for i, s in ((0, -1), (m - 1, 1)):
            c = len(v); v = np.vstack([v, C[i]])
            for j in range(n):
                q = (j + 1) % n; f.append((c, i * n + j, i * n + q) if s > 0 else (c, i * n + q, i * n + j)); uv += [(.5, .5)] * 3
    return mesh(name, v, f, mat, uv=uv)


def grid(name, X, mat=None, wrap=False, thick=0.):
    """Mat luoi tu mang diem X (m, n, 3), UV 0..1. thick > 0: them do day (vao trong)."""
    X = np.asarray(X, float); m, n = X.shape[:2]; f, uv = [], []; w = n if wrap else n - 1
    for i in range(m - 1):
        for j in range(w):
            q = (j + 1) % n; f.append((i * n + j, i * n + q, (i + 1) * n + q, (i + 1) * n + j)); uv += [(j / w, i / (m - 1)), ((j + 1) / w, i / (m - 1)), ((j + 1) / w, (i + 1) / (m - 1)), (j / w, (i + 1) / (m - 1))]
    o = mesh(name, X.reshape(-1, 3), f, mat, uv=uv)
    if thick: md = o.modifiers.new("d", "SOLIDIFY"); md.thickness = thick; md.offset = -1; apply(o)
    return o


def ellipsoid(name, c, r, mat=None, rot=None, seg=32):
    a = np.linspace(0, 2 * np.pi, seg, False); b = np.linspace(-np.pi / 2, np.pi / 2, seg // 2 + 1)[1:-1]
    v = [(np.cos(y) * np.cos(x), np.cos(y) * np.sin(x), np.sin(y)) for y in b for x in a] + [(0, 0, -1), (0, 0, 1)]; f = []; m = len(b)
    for i in range(m - 1):
        for j in range(seg): q = (j + 1) % seg; f.append((i * seg + j, i * seg + q, (i + 1) * seg + q, (i + 1) * seg + j))
    for j in range(seg): q = (j + 1) % seg; f += [(m * seg, q, j), (m * seg + 1, (m - 1) * seg + j, (m - 1) * seg + q)]
    v = np.array(v) * np.asarray(r, float); v = v @ np.array(rot).T if rot is not None else v
    return mesh(name, v + np.asarray(c, float), f, mat)


def apply(o):
    """Ap dung moi modifier va phep bien doi cua vat."""
    dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); old = o.data; o.modifiers.clear(); o.data = me; me.name = old.name
    if not old.users: bpy.data.meshes.remove(old)
    me.transform(o.matrix_world); o.matrix_world = Matrix(); return o


def join(objs, name):
    objs = [o for o in objs if o]; bpy.context.view_layer.update()
    for o in bpy.context.view_layer.objects: o.select_set(False)
    for o in objs: o.hide_set(False); o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1: bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active; o.name = o.data.name = name; return o


def fuse(objs, vox, smooth=2, name=None):
    """Hoa nhieu khoi kin (chong nhau) thanh mot khoi lien, o luoi vox met. vox .006 cho ban tay, .01 - .015 cho than."""
    o = join(objs, name or objs[0].name); m = o.modifiers.new("r", "REMESH"); m.mode = "VOXEL"; m.voxel_size = vox; m.use_smooth_shade = True
    if smooth: s = o.modifiers.new("s", "SMOOTH"); s.iterations = smooth; s.factor = .5
    return apply(o)


def verts(o):
    v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("co", v); return v.reshape(-1, 3).astype(float)


def normals(o):
    v = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get("normal", v); return v.reshape(-1, 3).astype(float)


def deform(o, fn):
    """fn(P, N) -> P moi (mang N x 3). Dung de day/khac hoa tiet: P + N * h[:, None]."""
    P = np.asarray(fn(verts(o), normals(o)), np.float32); o.data.vertices.foreach_set("co", P.ravel()); o.data.update(); return o


def subdiv(o, n=1, simple=False):
    m = o.modifiers.new("s", "SUBSURF"); m.levels = m.render_levels = n; m.subdivision_type = "SIMPLE" if simple else "CATMULL_CLARK"; return apply(o)


def bevel(o, w, seg=2, angle=35):
    m = o.modifiers.new("b", "BEVEL"); m.width = w; m.segments = seg; m.limit_method = "ANGLE"; m.angle_limit = math.radians(angle); return apply(o)


def copy(o, name=None):
    q = o.copy(); q.data = o.data.copy(); q.name = name or o.name + "_c"; bpy.context.scene.collection.objects.link(q); return q


def mirror_x(o, name=None):
    q = copy(o, name); q.data.transform(Matrix.Scale(-1, 4, (1, 0, 0))); q.data.flip_normals(); return q


def phong_to(rig, objs, dich):
    """Doi mo hinh, xuong va dong tac sang co `dich` lan so voi so do trong khung.py. Co hien tai ghi trong rig["co"], nen goi lai khong bi nhan hai lan."""
    k = dich / rig.get("co", 1.); rig["co"] = float(dich)
    if abs(k - 1) < 1e-6: return
    K = Matrix.Scale(k, 4); a = rig.animation_data.action if rig.animation_data else None
    for d in {o.data.name: o.data for o in objs}.values(): d.transform(K)
    for o in objs: o.location *= k
    rig.data.transform(K)
    for f in ([f for l in a.layers for st in l.strips for b in st.channelbags for f in b.fcurves] if hasattr(a, "layers") else a.fcurves) if a else ():
        if f.data_path.endswith("location"):
            for q in f.keyframe_points: q.co.y *= k; q.handle_left.y *= k; q.handle_right.y *= k
    for o in bpy.context.scene.objects:
        if o.type == "CAMERA": o.location *= k; o.data.ortho_scale *= k; o.data.clip_end *= k


def tris(o): return sum(len(p.vertices) - 2 for p in o.data.polygons)


def lowpoly(o, n, name=None):
    """Ban sao cua o, giam con khoang n tam giac (giu hinh)."""
    q = copy(o, name or o.name + "_low"); t = tris(q)
    if t > n: m = q.modifiers.new("d", "DECIMATE"); m.ratio = n / t; apply(q)
    return q


def paint(o, name, val):
    """Ghi mot gia tri 0..1 tren moi dinh (mang N, hoac N x 3 mau) thanh thuoc tinh mau 'name' de vat lieu doc bang attr()."""
    val = np.asarray(val, float); c = np.ones((len(o.data.vertices), 4), np.float32); c[:, :3] = val[:, None] if val.ndim == 1 else val
    a = o.data.color_attributes.get(name) or o.data.color_attributes.new(name, "FLOAT_COLOR", "POINT"); a.data.foreach_set("color", c.ravel()); return o


# ================================================================== vat lieu thu tuc cho ban chi tiet cao (se duoc nuong)
class Nut:
    """Viet gon cay nut: n = Nut('Ten'); n.noise(8) tra ve o ra; n.mix(a, b, t); n.xong(mau, nham, kim_loai, do_cao, k)."""
    def __init__(s, name):
        s.m = bpy.data.materials.new(name); s.m.use_nodes = True; s.t = s.m.node_tree; s.t.nodes.clear(); s.co = s.add("ShaderNodeTexCoord").outputs["Object"]

    def add(s, typ, **kw):
        n = s.t.nodes.new(typ)
        for k, v in kw.items(): setattr(n, k, v)
        return n

    def put(s, sock, v):
        if isinstance(v, bpy.types.NodeSocket): s.t.links.new(v, sock)
        elif v is not None:
            if hasattr(sock.default_value, "__len__"): v = tuple(v) if hasattr(v, "__len__") else (v,) * 3; sock.default_value = (*v, 1.)[:len(sock.default_value)]
            else: sock.default_value = v

    def noise(s, scale, detail=6, rough=.55, dist=0., stretch=None):
        n = s.add("ShaderNodeTexNoise"); n.inputs["Scale"].default_value = scale; n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = rough; n.inputs["Distortion"].default_value = dist
        s.t.links.new(s.map(stretch) if stretch else s.co, n.inputs["Vector"]); return n.outputs[0]

    def voro(s, scale, feature="F1", out="Distance"):
        n = s.add("ShaderNodeTexVoronoi", feature=feature); n.inputs["Scale"].default_value = scale; s.t.links.new(s.co, n.inputs["Vector"]); return n.outputs[out]

    def map(s, scale=(1, 1, 1), rot=(0, 0, 0)):
        n = s.add("ShaderNodeMapping"); n.inputs["Scale"].default_value = scale; n.inputs["Rotation"].default_value = rot; s.t.links.new(s.co, n.inputs["Vector"]); return n.outputs[0]

    def attr(s, name): return s.add("ShaderNodeAttribute", attribute_name=name).outputs["Fac"]
    def attr_color(s, name): return s.add("ShaderNodeAttribute", attribute_name=name).outputs["Color"]
    def cavity(s): return s.add("ShaderNodeNewGeometry").outputs["Pointiness"]            # ~.5 phang, >.5 canh loi, <.5 ranh

    def ramp(s, v, *stops):
        """stops: (vi tri, mau RGB hoac so)"""
        n = s.add("ShaderNodeValToRGB"); e = n.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for k, (p, c) in zip(e, stops): k.position = p; k.color = (*(c if hasattr(c, "__len__") else (c,) * 3), 1)
        s.put(n.inputs[0], v); return n.outputs[0]

    def mix(s, a, b, t, mode="MIX"):
        n = s.add("ShaderNodeMix", data_type="RGBA", blend_type=mode); s.put(n.inputs[0], t); s.put(n.inputs[6], a); s.put(n.inputs[7], b); return n.outputs[2]

    def math(s, op, a, b=None, c=None, clamp=False):
        n = s.add("ShaderNodeMath", operation=op, use_clamp=clamp)
        for i, v in enumerate((a, b, c)):
            if v is not None: s.put(n.inputs[i], v)
        return n.outputs[0]

    def xong(s, color, rough=.7, metal=0., height=None, k=.3, dist=.004):
        p, o = s.add("ShaderNodeBsdfPrincipled"), s.add("ShaderNodeOutputMaterial"); s.put(p.inputs["Base Color"], color); s.put(p.inputs["Roughness"], rough); s.put(p.inputs["Metallic"], metal)
        if height is not None: b = s.add("ShaderNodeBump"); b.inputs["Strength"].default_value = k; b.inputs["Distance"].default_value = dist; s.put(b.inputs["Height"], height); s.t.links.new(b.outputs[0], p.inputs["Normal"])
        s.t.links.new(p.outputs[0], o.inputs[0]); return s.m


# ================================================================== UV va nuong anh
def unwrap(o, angle=60, margin=.004):
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.smart_project(angle_limit=math.radians(angle), island_margin=margin, area_weight=.3); bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(margin=margin, rotate=True); bpy.ops.object.mode_set(mode="OBJECT"); return o


def _img(name, size, data=False):
    i = bpy.data.images.get(name)
    if i: bpy.data.images.remove(i)
    i = bpy.data.images.new(name, size, size, alpha=False, float_buffer=False); i.colorspace_settings.name = "Non-Color" if data else "sRGB"; return i


def pixels(i): p = np.empty(i.size[0] * i.size[1] * 4, np.float32); i.pixels.foreach_get(p); return p.reshape(i.size[1], i.size[0], 4)


def save_png(i, path): i.filepath_raw = path; i.file_format = "PNG"; i.save()


def array_png(name, arr, data=False):
    """Luu mang (cao, rong, 3|4) 0..1 (hang 0 = duoi cung) thanh tex/<name>.png. Mau trong mang la gia tri sRGB nhu thay tren anh."""
    h, w = arr.shape[:2]; i = bpy.data.images.new(name + "_t", w, h, alpha=arr.shape[2] == 4); i.colorspace_settings.name = "Non-Color" if data else "sRGB"
    p = np.ones((h, w, 4), np.float32); p[..., :arr.shape[2]] = np.clip(arr, 0, 1); i.pixels.foreach_set(p.ravel()); save_png(i, os.path.join(TEX, name + ".png")); bpy.data.images.remove(i)


def game_material(name, alpha=False, two_sided=False, sang=0.):
    """Vat lieu cuoi: doc tex/<name>_BC.png (sRGB, alpha neu co), _N.png (OpenGL), _ORM.png (R=AO, G=nham, B=kim loai). sang > 0: them tex/<name>_E.png (mau tu phat sang) voi do manh do."""
    n = Nut("MB_" + name); n.m.use_backface_culling = not two_sided; U = n.add("ShaderNodeTexCoord").outputs["UV"]

    def im(s, data):
        t = n.add("ShaderNodeTexImage"); p = os.path.join(TEX, name + s + ".png"); t.image = bpy.data.images.load(p, check_existing=True); t.image.reload(); t.image.colorspace_settings.name = "Non-Color" if data else "sRGB"; n.t.links.new(U, t.inputs[0]); return t
    c, nm, orm = im("_BC", 0), im("_N", 1), im("_ORM", 1); s = n.add("ShaderNodeSeparateColor"); n.t.links.new(orm.outputs[0], s.inputs[0]); k = n.add("ShaderNodeNormalMap"); n.t.links.new(nm.outputs[0], k.inputs["Color"])
    p, o = n.add("ShaderNodeBsdfPrincipled"), n.add("ShaderNodeOutputMaterial"); n.t.links.new(n.mix(c.outputs[0], s.outputs[0], .55, "MULTIPLY"), p.inputs["Base Color"]); n.t.links.new(s.outputs[1], p.inputs["Roughness"]); n.t.links.new(s.outputs[2], p.inputs["Metallic"]); n.t.links.new(k.outputs[0], p.inputs["Normal"])
    if alpha: n.t.links.new(n.math("GREATER_THAN", c.outputs[1], .4), p.inputs["Alpha"])
    if sang: n.t.links.new(im("_E", 0).outputs[0], p.inputs["Emission Color"]); p.inputs["Emission Strength"].default_value = sang
    n.t.links.new(p.outputs[0], o.inputs[0]); return n.m


def bake(low, highs, name, size=2048, cage=.02, ao=32, alpha=False, two_sided=False, sang=0.):
    """sang > 0: nuong them <name>_E.png (Emission Color cua vat lieu ban cao, cho khong phat sang thi den). Nuong mau, phap tuyen, nham, kim loai, AO tu cac vat chi tiet cao (vat lieu lam bang Nut.xong) xuong low (da unwrap). Gan vat lieu MB_<name> cho low. low nam trong highs thi nuong thang tu chinh no."""
    s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.use_denoising = False; s.render.threads_mode = "FIXED"; s.render.threads = 5; t0 = time.time()
    own = highs == [low] or not highs; highs = [low] if own else highs; mats = {m for h in highs for m in h.data.materials if m}
    B = s.render.bake; B.use_selected_to_active = not own; B.cage_extrusion = cage; B.max_ray_distance = cage * 2.5; B.margin = 12; B.margin_type = "EXTEND"
    old = list(low.data.materials); hidden = [o for o in s.objects if o not in highs and o != low and not o.hide_render]
    for o in hidden: o.hide_render = True
    tgt = None
    if not own: tgt = bpy.data.materials.new("_bake"); tgt.use_nodes = True; low.data.materials.clear(); low.data.materials.append(tgt); low.data.polygons.foreach_set("material_index", [0] * len(low.data.polygons))
    for o in s.objects: o.select_set(o in highs or o == low)
    bpy.context.view_layer.objects.active = low

    def go(kind, img, samples):
        for m in ([tgt] if tgt else mats): t = m.node_tree.nodes.get("_B") or m.node_tree.nodes.new("ShaderNodeTexImage"); t.name = "_B"; t.image = img; m.node_tree.nodes.active = t
        s.cycles.samples = samples; bpy.ops.object.bake(type=kind, use_clear=True); return pixels(img).copy()

    def emit(sock, img):
        keep = []
        for m in mats:
            t = m.node_tree; p = next(x for x in t.nodes if x.type == "BSDF_PRINCIPLED"); o = next(x for x in t.nodes if x.type == "OUTPUT_MATERIAL"); e = t.nodes.new("ShaderNodeEmission"); q = p.inputs[sock]
            if q.is_linked: t.links.new(q.links[0].from_socket, e.inputs[0])
            elif sock == "Emission Color": e.inputs[0].default_value = (0, 0, 0, 1)
            else: v = q.default_value; e.inputs[0].default_value = tuple(v) if hasattr(v, "__len__") else (v, v, v, 1)
            t.links.new(e.outputs[0], o.inputs[0]); keep.append((t, p, o, e))
        r = go("EMIT", img, 4)
        for t, p, o, e in keep: t.links.new(p.outputs[0], o.inputs[0]); t.nodes.remove(e)
        return r
    bc = _img(name + "_BC", size); emit("Base Color", bc); save_png(bc, os.path.join(TEX, name + "_BC.png"))
    if sang: em = _img(name + "_E", size); emit("Emission Color", em); save_png(em, os.path.join(TEX, name + "_E.png")); bpy.data.images.remove(em)
    nm = _img(name + "_N", size, True); go("NORMAL", nm, 4); save_png(nm, os.path.join(TEX, name + "_N.png"))
    w = _img(name + "_w", size, True); r = emit("Roughness", w)[..., 0]; mt = emit("Metallic", w)[..., 0]; a = go("AO", w, ao)[..., 0] if ao else np.ones_like(r)
    i = _img(name + "_ORM", size, True); i.pixels.foreach_set(np.stack([a, r, mt, np.ones_like(r)], -1).ravel()); save_png(i, os.path.join(TEX, name + "_ORM.png"))
    for x in (bc, nm, w, i): bpy.data.images.remove(x)
    for o in hidden: o.hide_render = False
    B.use_selected_to_active = False; low.data.materials.clear(); low.data.materials.append(game_material(name, alpha, two_sided, sang)); low.data.polygons.foreach_set("material_index", [0] * len(low.data.polygons)); low.data.update()
    print("NUONG %s %d anh trong %.0fs" % (name, size, time.time() - t0)); return low


# ================================================================== trong so xuong
BONE = {n: (np.array(a), np.array(b)) for n, _, a, b in bones()}


def seg_dist(P, a, b): d = b - a; t = np.clip(((P - a) @ d) / (d @ d), 0, 1); return np.linalg.norm(P - a - t[:, None] * d, axis=1)


def skin(o, names, power=6., bias=None):
    """Trong so muot theo khoang cach toi cac doan xuong trong names. power lon = khop gap gon hon. bias: {xuong: he so khoang cach}."""
    P = verts(o); D = np.stack([seg_dist(P, *BONE[n]) * (bias or {}).get(n, 1) for n in names], 1) + 1e-4; W = (D.min(1, keepdims=True) / D) ** power
    k = np.argsort(-W, 1)[:, 4:]; np.put_along_axis(W, k, 0, 1); W[W < .02] = 0; W /= W.sum(1, keepdims=True); return set_weights(o, names, W)


def rigid(o, name, idx=None):
    if idx is None: o.vertex_groups.clear(); idx = range(len(o.data.vertices))
    g = o.vertex_groups.get(name) or o.vertex_groups.new(name=name); g.add([int(i) for i in idx], 1., "REPLACE"); assert name in BONE, name; return o


def set_weights(o, names, W):
    o.vertex_groups.clear()
    for j, n in enumerate(names):
        assert n in BONE, n; g = o.vertex_groups.new(name=n); w = np.round(W[:, j], 3)
        for x in np.unique(w[w > 0]): g.add(np.nonzero(w == x)[0].tolist(), float(x), "REPLACE")
    return o


def finish(part, objs, budget):
    """Kiem tra va luu cac vat cuoi cua mot bo phan vao parts/<part>.blend."""
    n = 0
    for o in objs:
        apply(o); t = tris(o); n += t; assert o.data.uv_layers, o.name + " thieu UV"; assert len(o.data.materials) == 1 and o.data.materials[0].name.startswith("MB_"), o.name + " can dung mot vat lieu MB_"
        g = {x.index: x.name for x in o.vertex_groups}; assert set(g.values()) <= set(BONE), o.name; bad = sum(sum(e.weight for e in v.groups) < .95 for v in o.data.vertices); assert not bad, "%s: %d dinh thieu trong so" % (o.name, bad)
        while len(o.data.uv_layers) > 1: o.data.uv_layers.remove(o.data.uv_layers[-1])
        for a in list(o.data.color_attributes): o.data.color_attributes.remove(a)
        P = verts(o); print("  %-22s %6d tam giac  %s .. %s" % (o.name, t, P.min(0).round(2), P.max(0).round(2)))
    print("XONG %s: %d tam giac (toi da %d)%s, %.0fs" % (part, n, budget, "" if n <= budget else "  <-- VUOT", time.time() - T0))
    bpy.data.libraries.write(os.path.join(PARTS, part + ".blend"), set(objs), path_remap="ABSOLUTE", fake_user=True, compress=True)


def load_part(part):
    p = os.path.join(PARTS, part + ".blend")
    if not os.path.exists(p): return []
    with bpy.data.libraries.load(p) as (a, b): b.objects = a.objects
    for o in b.objects: bpy.context.scene.collection.objects.link(o)
    return list(b.objects)


# ================================================================== hinh khoi tam: xem bo phan cua minh trong tong the
def dao_vien(n=60):
    """Vien luoi dao ben trai boss, mang (2n, 3): song dao tu chan len mui roi luoi sac tu mui xuong chan. Mat phang y = DAO_Y."""
    a, b = spline(DAO_LUNG, n), spline(DAO_SAC, n)[::-1]; q = np.vstack([a, b]); return np.stack([q[:, 0], np.full(len(q), DAO_Y), q[:, 1]], 1)


def ghost(skip=()):
    """Khoi xam cua ca con boss. skip: tien to bo phan can bo: 'dau', 'nguc', 'tay', 'chan', 'dao', 'lung', 'choang', 'hong'."""
    n = Nut("Ghost"); m = n.xong((.16, .155, .15), .9); G = []; S = lambda k: k in skip; T = lambda t, P, r, k=12, **kw: G.append(tube("g_" + t, P, r, k, mat=m, **kw)); E = lambda t, c, r, **kw: G.append(ellipsoid("g_" + t, c, r, m, **kw))
    A = lambda *p: np.array(p, float)
    if not S("dau"):
        E("head", HEAD["c"], (.17, .22, .27)); E("mane", MANE["c"], MANE["r"]); T("mane_lung", spline(MANE_B["m"], 12), np.stack([np.linspace(.40, .30, 12), np.linspace(.20, .05, 12)], 1), up=(1, 0, 0))
        for f in (1, -1): q = spline(TUSK, 14) * (f, 1, 1); T("tusk", q, np.linspace(.062, .008, 14))
    if not S("nguc"): E("chest", CHEST["c"], CHEST["r"]); T("waist", [(0, .02, 1.40), (0, .0, 1.60), (0, -.06, 1.80)], [[.44, .37], [.46, .38], [.50, .40]], 24, up=(0, 1, 0)); T("neck", [HEAD["neck"], HEAD["pivot"]], .2)
    for f, k in ((1, "l"), (-1, "r")):
        F = A(f, 1, 1)
        if not S("tay"):
            q = np.array(ARM) * F; E("pauldron", np.array(PAULDRON["c"]) * F, PAULDRON["r"]); T("up", np.linspace(q[1], q[2], 6), .125 * A(1.1, 1.1, 1, .95, .9, .85)); T("lo", np.linspace(q[2], q[3], 6), .115 * A(.9, 1.05, 1.1, 1., .9, .8)); E("hand", q[4], (.09, .10, .10))
        if not S("dao"):
            v = dao_vien(24) * F; N = len(v) // 2; X = np.stack([v[:N], v[N:][::-1]], 1); G.append(grid("g_blade", X, m, thick=.03)); T("grip", np.linspace(DAO["pommel"], DAO["guard"], 5) * F, A(.05, .03, .03, .04, .10), 10)
        if not S("chan"):
            q = np.array(LEG[k]); T("thigh", np.linspace(q[0], q[1], 6), A(.20, .20, .19, .17, .15, .14)); E("knee", q[1] + A(0, -.05, 0), (.17, .12, .19)); T("calf", np.linspace(q[1], q[2], 6), A(.13, .15, .14, .125, .11, .10)); T("foot", [q[2] + A(0, .10, -.10), q[2] + A(0, 0, -.10), q[3], q[4]], [[.08, .10], [.10, .12], [.11, .07], [.06, .04]], 12, up=(0, 0, 1))
        if not S("hong"): a, b = map(np.array, TASSET[k]); T("tasset", np.linspace(a, b, 5), np.stack([[.16, .22, .23, .18, .03], [.03] * 5], 1), 16, up=(0, 0, 1))
    if not S("hong"):
        T("loin", spline(LOIN, 10), np.stack([np.linspace(.20, .22, 10), np.full(10, .015)], 1), 12, up=(0, 1, 0))
        for k, (a, b) in SKIRT.items(): T("skirt", np.linspace(a, b, 4), .05)
    if not S("lung"):
        T("bow", spline(BOW, 30), np.r_[np.linspace(.03, .055, 15), np.linspace(.055, .03, 15)])
        for a, b, *_ in POLE.values(): T("pole", np.linspace(a, b, 4), .022, 8)
        for a, b in ARROW: T("arrow", np.linspace(a, b, 4), .010, 6)
    if not S("choang"):
        X = np.stack([spline(CAPE[k], 16) for k in "abcde"], 1); X = np.stack([spline(r, 24) for r in X]); G.append(grid("g_cape", X, m, thick=.02))
    return G


# ================================================================== chup anh
VIEW = {  # huong nhin truc giao, tam, be rong (m). front/side/rear khop khung 4.4 x 4.0 m cua ref/
    "front": ((0, -1, 0), (0, 0, 1.75), 4.4, "front.png"), "side": ((1, 0, 0), (0, 0, 1.75), 4.4, "side.png"), "rear": ((0, 1, 0), (0, 0, 1.75), 4.4, "rear.png"), "right": ((-1, 0, 0), (0, 0, 1.75), 4.4, None), "top": ((0, -.01, 1), (0, 0, 1.6), 4.4, None),
    "the": ((0, -1, .08), (0, -.2, 1.80), 4.42, "chinh.png"),        # phoi canh, khop anh chinh
    "tq": ((-.62, -1, .16), (0, 0, 1.75), 4.6, None), "tq2": ((.7, -1, .16), (0, 0, 1.75), 4.6, None), "tqr": ((.7, 1, .30), (0, 0, 1.75), 4.6, None), "low": ((-.35, -1, -.12), (0, 0, 1.75), 4.6, None)}


def _light():
    s = bpy.context.scene
    if s.objects.get("_key"): return
    w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; b = w.node_tree.nodes["Background"]; b.inputs[0].default_value = (.23, .22, .20, 1); b.inputs[1].default_value = .75
    for n, d, e, c in (("_key", (-.5, -.75, .9), 3.4, (1, .95, .88)), ("_fill", (.9, -.7, .3), 1.1, (.75, .85, 1)), ("_rim", (.3, 1, .8), 2.4, (.85, .93, 1)), ("_rim2", (-.9, .5, .6), 1.4, (1, .95, .9))):
        l = bpy.data.lights.new(n, "SUN"); l.energy, l.color, l.angle = e, c, .12; o = bpy.data.objects.new(n, l); o.rotation_euler = Vector(d).to_track_quat("Z", "Y").to_euler(); s.collection.objects.link(o)


def shoot(name, view="front", px=900, center=None, width=None, dir=None, compare=True, only=None):
    """Chup vao anh/<name>.png. view: ten trong VIEW; doi center/width/dir de chup can canh. compare: dat anh thiet ke cung goc ben trai. only: chi hien cac vat nay."""
    s = bpy.context.scene; _light(); os.makedirs(ANH, exist_ok=True); d, c, w, ref = VIEW[view]; close = center is not None or width is not None or dir is not None; d, c, w = Vector(dir or d).normalized(), Vector(center or c), width or w
    cam = s.objects.get("_cam") or bpy.data.objects.new("_cam", bpy.data.cameras.new("_cam"))
    if cam.name not in s.collection.objects: s.collection.objects.link(cam)
    pc = view == "the" and not dir; cam.data.type = "PERSP" if pc else "ORTHO"; cam.data.ortho_scale = w; cam.data.clip_end = 60; cam.data.angle = 2 * math.atan(w / 2 / 10.5); cam.location = c + d * (10.5 if pc else 20); cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); s.camera = cam
    s.render.engine = "BLENDER_EEVEE"; s.eevee.taa_render_samples = 24; s.view_settings.view_transform = "AgX"; s.view_settings.look = "AgX - Medium High Contrast"; s.view_settings.exposure = .25
    try: s.eevee.use_raytracing = False; s.eevee.use_fast_gi = True
    except AttributeError: pass
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = px, int(px * (1740 / 1665 if view == "the" and not close else 1000 / 1100)), 100; s.render.image_settings.file_format = "PNG"; p = os.path.join(ANH, name + ".png"); s.render.filepath = p
    hid = [o for o in s.objects if only is not None and o.type == "MESH" and o not in only and not o.hide_render]
    for o in hid: o.hide_render = True
    bpy.ops.render.render(write_still=True)
    for o in hid: o.hide_render = False
    if compare and ref and not close:
        a = bpy.data.images.load(p); b = bpy.data.images.load(os.path.join(REF, ref)); k = a.size[1] / b.size[1]; b.scale(int(b.size[0] * k), a.size[1]); q = np.concatenate([pixels(b), pixels(a)], 1); i = bpy.data.images.new("_c", q.shape[1], q.shape[0]); i.pixels.foreach_set(q.ravel()); save_png(i, p)
        for x in (a, b, i): bpy.data.images.remove(x)
    print("ANH", p); return p
