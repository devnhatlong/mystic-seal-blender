"""Bo cong cu dung nhan vat Hoang Hiep (cung bo voi hai boss): luoi, nhieu (noise), nuong vat lieu, gan trong so xuong, dat tu the, chup so voi anh thiet ke.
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


def giap_vai_phai(objs):
    """Vai phai (tay kiem) phai gio khuyu cao hon vai: vom vai lat len theo bap tay o phia ngoai, cac la giap theo sat bap tay hon, de ong tay ao khong choc qua mat giap. Goi MOT lan tren ban vua dung (vai trai giu nguyen)."""
    J = GOC["upperarm_r"]
    for o in objs:
        t = o.name.split(".")[0]
        if t not in ("HH_vai_giap_r", "HH_la_vai_r"): continue
        P = verts(o); k = o.vertex_groups["upperarm_r"].index; cu = np.array([sum(e.weight for e in v.groups if e.group == k) for v in o.data.vertices])
        if t == "HH_vai_giap_r": x, y = J[0] - P[:, 0], P[:, 1] - J[1]; w = .13 + .53 * ss(-.045, .075, x); w = w + .55 * ss(.03, .13, y) * ss(-.05, .06, x) * (1 - w)
        else: assert abs(cu.min() - .53) < .02, "la vai da sua trong so roi"; w = np.interp(cu, [.53, .71, .85, .95], [.70, .81, .84, .96])
        set_weights(o, ["clavicle_r", "upperarm_r"], np.stack([1 - w, w], 1))


def doc_trong_so(o, ten):
    W = np.zeros((len(o.data.vertices), len(ten))); cot = {g.index: ten.index(g.name) for g in o.vertex_groups}
    for v in o.data.vertices:
        for e in v.groups: W[v.index, cot[e.group]] = e.weight
    return W / W.sum(1, keepdims=True)


def ghi_trong_so(o, ten, W):
    np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); W[W < .02] = 0; W /= W.sum(1, keepdims=True); j = W.max(0) > 0; set_weights(o, [n for n, a in zip(ten, j) if a], W[:, j])


def vai_theo_giap(objs):
    """Vai va giap quanh vai phai an theo nhau khi khuyu gio cao hon vai. Goi luc lap rap, khi da nap du bo phan (ban trong parts/ giu nguyen).
    Co ao, ao choang: phan vat tren vom vai an theo vom. Tay ao, ao lot, bang xanh: phan nam duoi vom va cac la giap an theo giap va thut vao 9 mm, de khong loi qua mat giap."""
    O = {o.name.split(".")[0]: o for o in objs}; vom, la = O.get("HH_vai_giap_r"), O.get("HH_la_vai_r")
    if vom is None or la is None: return
    for t in ("HH_co_ao", "HH_ao_choang_dai", "HH_ao_choang_ngan"):
        if t in O: _phu_theo(O[t], vom)
    for t in ("HH_tay_ao_r", "HH_ao_lot", "HH_bang_xanh_r"):
        if t in O: _lot_theo(O[t], (la, vom))


def xoan_theo_giap(objs):
    """Goi sau vai_theo_giap: phan trong so upperarm_r cua giap vai, day da va ao nam duoi giap chuyen sang xuong xoan upperarm_twist_01_r, nhat dan ve 0 truoc khuyu, de giap khong bi cuon xuong duoi canh tay khi vung kiem len cao."""
    J, E = GOC["upperarm_r"], GOC["lowerarm_r"]; a = E - J; L = np.linalg.norm(a); a = a / L; X = "upperarm_twist_01_r"
    for o in objs:
        t = o.name.split(".")[0]; ten = [g.name for g in o.vertex_groups]
        if "upperarm_r" not in ten or X in ten or t == "HH_op_khuyu_r": continue
        W = doc_trong_so(o, ten + [X]); i = ten.index("upperarm_r"); u = (verts(o) - J) @ a / L; f = np.ones(len(W)) if t in ("HH_vai_giap_r", "HH_la_vai_r", "HH_bang_xanh_r") else (u < .75) * 1. if t == "HH_dai_tay_r" else ss(1., .82, u); W[:, -1] = W[:, i] * f; W[:, i] *= 1 - f; ghi_trong_so(o, ten + [X], W)


def _gan_nhat(V, ds, ten):
    """trong so cua diem giap gan nhat va khoang cach toi no"""
    C, W = [], []
    for o in ds: P, w = verts(o), doc_trong_so(o, ten); F = [list(p.vertices) for p in o.data.polygons]; C += [P, np.array([P[f].mean(0) for f in F])]; W += [w, np.array([w[f].mean(0) for f in F])]
    C, W = np.concatenate(C), np.concatenate(W); D = np.linalg.norm(V[:, None] - C[None], axis=2); return W[D.argmin(1)], D.min(1)


def _lot_theo(o, giap):
    ten = list(dict.fromkeys(g.name for q in (o, *giap) for g in q.vertex_groups)); V, W = verts(o), doc_trong_so(o, ten); g, d = _gan_nhat(V, giap, ten); m = ss(.13, .17, -V[:, 0]); t = ss(.06, .02, d) * m; ghi_trong_so(o, ten, W * (1 - t[:, None]) + g * t[:, None])
    J, E = GOC["upperarm_r"], GOC["lowerarm_r"]; a = np.asarray(E) - J; a = a / np.linalg.norm(a); r = J + ((V - J) @ a)[:, None] * a - V; o.data.vertices.foreach_set("co", (V + r / np.maximum(np.linalg.norm(r, axis=1), 1e-6)[:, None] * (.009 * ss(.045, .02, d) * m)[:, None]).astype(np.float32).ravel()); o.data.update()


def _phu_theo(co, vom):
    ten = list(dict.fromkeys(g.name for o in (co, vom) for g in o.vertex_groups)); V, W = verts(co), doc_trong_so(co, ten); g, d = _gan_nhat(V, (vom,), ten); E = np.array([e.vertices[:] for e in co.data.edges]); nh = np.arange(len(V))
    while True:          # tung manh roi: khoa va day xoan gan cung vao nguc thi giu nguyen
        m = nh.copy(); np.minimum.at(m, E[:, 0], nh[E[:, 1]]); np.minimum.at(m, E[:, 1], nh[E[:, 0]])
        if (m == nh).all(): break
        nh = m
    cung = np.isin(nh, [i for i in np.unique(nh) if "spine_05" in ten and W[nh == i, ten.index("spine_05")].min() > .999]); K = V[cung]; k = np.linalg.norm(V[:, None] - K[None, ::4], axis=2).min(1) if len(K) else np.full(len(V), 9.)
    t = ss(.11, .04, d) * ss(.03, .08, -V[:, 0]) * ss(.012, .06, k) * ss(1.61, 1.56, V[:, 2]) * ss(1.38, 1.46, V[:, 2]) * ~cung; M = W * (1 - t[:, None]) + g * t[:, None]; q = np.where(t > 0)[0]; gan = np.zeros(len(V), bool); gan[q] = True
    for _ in range(3): A = np.zeros_like(M); n = np.zeros(len(M)); np.add.at(A, E[:, 0], M[E[:, 1]]); np.add.at(A, E[:, 1], M[E[:, 0]]); np.add.at(n, E[:, 0], 1); np.add.at(n, E[:, 1], 1); M = np.where(gan[:, None], .5 * M + .5 * A / np.maximum(n, 1)[:, None], M)
    ghi_trong_so(co, ten, M)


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

# ================================================================== khung xuong va tu the
def khung_xuong(ten="root"):
    """Bo xuong day du: nguyen xuong Manny (dung truc) + xuong them. Ten vat "root" thanh xuong goc trong Unreal."""
    a = bpy.data.armatures.new(ten); o = bpy.data.objects.new(ten, a); s = bpy.context.scene; s.collection.objects.link(o)
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT")
    for d in MANNY:
        b = a.edit_bones.new(d["ten"]); b.head = (0, 0, 0); b.tail = (0, d["dai"], 0); m = Matrix(d["truc"]).to_4x4(); m.translation = d["goc"]; b.matrix = m; b.parent = a.edit_bones.get(d["cha"]) if d["cha"] else None
    for n, p, x, y in THEM:
        b = a.edit_bones.new(n); b.head, b.tail = x, y; b.parent = a.edit_bones[p]; b.align_roll(Vector((0, -1, 0)) if abs(don(np.array(y) - np.array(x))[1]) < .8 else Vector((0, 0, 1)))
    bpy.ops.object.mode_set(mode="OBJECT"); o.show_in_front = True; a.display_type = "STICK"; return o


def dat_the(rig, G):
    """Dat bo xuong vao tu the da giai: G = giai(THE[...])."""
    M = lambda R, p: Matrix.LocRotScale(Vector(p), Matrix(R.tolist()), None)
    W = {n: M(R, p) @ Matrix.Translation(-Vector(GOC[n])) @ rig.data.bones[n].matrix_local for n, (R, p) in G.items()}
    for n in THU_TU:
        b = rig.pose.bones[n]; g = b.bone; b.rotation_mode = "QUATERNION"
        b.matrix_basis = (g.matrix_local.inverted() @ g.parent.matrix_local @ W[g.parent.name].inverted() @ W[n]) if g.parent else g.matrix_local.inverted() @ W[n]


# ================================================================== hinh khoi tam: xem bo phan cua minh trong tong the
def ghost(skip=()):
    """Khoi xam cua ca nhan vat (the goc, da gan xuong). skip: bo phan can bo: 'dau', 'than', 'vat' (vat ao, day, tui), 'tay', 'chan', 'vu_khi', 'choang'."""
    n = Nut("Ghost"); m = n.xong((.16, .155, .15), .9); G = []; S = lambda k: k in skip; A = lambda *p: np.array(p, float)
    def T(b, P, r, k=12, **kw): o = tube("g", P, r, k, mat=m, **kw); G.append(o); (skin(o, b) if isinstance(b, (list, tuple)) else rigid(o, b)); return o
    def E(b, c, r, **kw): o = ellipsoid("g", c, r, m, **kw); G.append(o); rigid(o, b); return o
    if not S("dau"): E("head", (0, -.012, 1.735), (.104, .125, .127)); E("head", (0, -.055, 1.615), (.075, .085, .065)); T("visor", [(-.112, -.02, 1.72), (-.08, -.125, 1.755), (0, -.165, 1.77), (.08, -.125, 1.755), (.112, -.02, 1.72)], [[.008, .05]] * 5); T("neck_01", [(0, .02, 1.45), (0, .0, 1.60)], .078)
    if not S("than"): T(["spine_01", "spine_02", "spine_03", "spine_04", "spine_05"], [(0, -.01, 1.02), (0, -.01, 1.12), (0, -.012, 1.24), (0, -.01, 1.36), (0, .0, 1.45), (0, .01, 1.49)], [[.185, .155], [.18, .15], [.20, .175], [.205, .172], [.15, .13], [.09, .08]], 24, up=(0, 1, 0))
    if not S("vat"):
        a = np.linspace(0, 2 * np.pi, 33); t = np.linspace(0, 1, 7)[:, None]; r = lambda i: VAT["r_tren"][i] + (VAT["r_duoi"][i] - VAT["r_tren"][i]) * t
        o = grid("g", np.stack([r(0) * np.sin(a), -r(1) * np.cos(a), np.repeat(VAT["tren"] + (VAT["duoi"] - VAT["tren"]) * t, 33, 1)], 2), m, thick=.012); G.append(o); skin(o, [b for b in BONE if b.startswith("skirt")] + ["pelvis"]); E("pelvis", TUI, (.055, .03, .055)); T(["rope_01", "rope_02"], ROPE, .008)
    for s in "lr":
        J = lambda k: GOC[k + "_" + s]; f = 1 if s == "l" else -1
        if not S("tay"):
            E("clavicle_" + s, J("upperarm") + A(f * .015, 0, .012), (.105, .10, .095)); T("upperarm_" + s, np.linspace(J("upperarm"), J("lowerarm"), 5), A(.075, .072, .064, .058, .056)); E("lowerarm_" + s, J("lowerarm"), (.062, .062, .062)); T("lowerarm_" + s, np.linspace(J("lowerarm"), J("hand"), 5), A(.056, .062, .058, .050, .042))
            h = TAY[s]; T("hand_" + s, [J("hand"), J("hand") + h["h"] * .05, J("hand") + h["h"] * .098], [[.030, .024], [.044, .020], [.044, .016]], up=h["q"])
            for k in NGON + ("thumb",):
                q = [J(k + "_%02d" % i) for i in (1, 2, 3)]; q.append(q[2] + (q[2] - q[1]) * .9)
                for i in range(3): T("%s_%02d_%s" % (k, i + 1, s), [q[i], q[i + 1]], .0115, 8)
        if not S("chan"):
            T("thigh_" + s, np.linspace(J("thigh"), J("calf"), 6), A(.095, .098, .09, .08, .07, .062)); E("calf_" + s, J("calf") + A(0, -.03, -.01), (.068, .06, .085)); T("calf_" + s, np.linspace(J("calf"), J("foot"), 6), A(.06, .068, .068, .06, .05, .046)); T("foot_" + s, [J("foot") + A(0, .055, -.045), J("foot") + A(0, 0, -.04), J("ball") + A(0, .01, .03), J("ball") + A(f * .008, -.095, .015)], [[.036, .036], [.044, .042], [.048, .034], [.024, .016]], 12, up=(0, 0, 1))
    if not S("vu_khi"):
        k = KIEM; b = np.cross(k["huong"], k["mat"]); T("sword_r", [k["nuom"], k["chan_kiem"]], .014); E("sword_r", k["nuom"], (.024,) * 3); T("sword_r", [k["chan_kiem"] - b * .107, k["chan_kiem"] + b * .107], .009); T("sword_r", [k["chan_kiem"], k["mui"] - k["huong"] * .09, k["mui"]], [[.004, .025], [.004, .021], [.001, .002]], 8, up=k["mat"])
        k = KHIEN; w = np.cross(k["n"], k["u"]); y = np.linspace(-.5, .5, 14); r = np.interp(y, [-.5, -.42, -.25, 0, .25, .5], [.02, .20, .36, .46, .50, .50]); x = np.linspace(-1, 1, 9)
        o = grid("g", (k["c"] + k["u"] * (y * k["cao"])[:, None])[:, None] + w * (x * (r * k["rong"])[:, None])[..., None] - k["n"] * (k["cong"] * np.abs(x) ** 1.3 * (r / .5)[:, None])[..., None], m, thick=.012); G.append(o); rigid(o, "shield_l"); T("scabbard", np.linspace(*VO_KIEM, 4), [[.028, .014]] * 4, 10)
    if not S("choang"): X = np.stack([spline(CAPE[k], 16) for k in "abcde"], 1); X = np.stack([spline(r, 24) for r in X]); o = grid("g", X, m, thick=.01); G.append(o); skin(o, [b for b in BONE if b.startswith("cape")])
    return G


# ================================================================== chup anh
# huong nhin truc giao, tam, be rong (m), anh doi chieu. front/side/rear/chien khop khung 2.2 x 2.1 m cua ref/ (600 px / m, mat dat cach day .12 m)
VIEW = {"front": ((0, -1, 0), (0, 0, .93), 2.2, "front.png"), "side": ((-1, 0, 0), (0, 0, .93), 2.2, "side.png"), "rear": ((0, 1, 0), (0, 0, .93), 2.2, "rear.png"), "chien": ((-.30, -1, .06), (-.13, 0, .93), 2.2, "chien.png"),
        "left": ((1, 0, 0), (0, 0, .93), 2.2, None), "tq": ((-.62, -1, .16), (0, 0, .93), 2.3, None), "tq2": ((.7, -1, .16), (0, 0, .93), 2.3, None), "tqr": ((.7, 1, .25), (0, 0, .93), 2.3, None), "tqr2": ((-.7, 1, .25), (0, 0, .93), 2.3, None)}


def _light():
    s = bpy.context.scene
    if s.objects.get("_key"): return
    w = bpy.data.worlds.new("w"); s.world = w; w.use_nodes = True; b = w.node_tree.nodes["Background"]; b.inputs[0].default_value = (.23, .22, .20, 1); b.inputs[1].default_value = .75
    for n, d, e, c in (("_key", (-.5, -.75, .9), 3.4, (1, .95, .88)), ("_fill", (.9, -.7, .3), 1.1, (.75, .85, 1)), ("_rim", (.3, 1, .8), 2.4, (.85, .93, 1)), ("_rim2", (-.9, .5, .6), 1.4, (1, .95, .9))):
        l = bpy.data.lights.new(n, "SUN"); l.energy, l.color, l.angle = e, c, .12; o = bpy.data.objects.new(n, l); o.rotation_euler = Vector(d).to_track_quat("Z", "Y").to_euler(); s.collection.objects.link(o)


def shoot(name, view="front", px=900, center=None, width=None, dir=None, compare=True, only=None, the=None, theo=None):
    """Chup vao anh/<name>.png.   view: ten trong VIEW; doi center/width/dir de chup can canh. compare: dat anh thiet ke cung goc ben trai. only: chi hien cac vat nay.
    the: "mau" (mac dinh, the dung trong anh thiet ke), "chien" (the chien dau, mac dinh cua view chien), "goc" (the chu A dang dung hinh). Vat da co trong so xuong tu dong di theo tu the; vat chua gan xuong dung yen o the goc.
    theo: ten xuong - center va dir tinh theo toa do THE GOC roi di theo xuong do (chup can canh ban tay, khien... khi da vao tu the)."""
    s = bpy.context.scene; _light(); os.makedirs(ANH, exist_ok=True); the = the or ("chien" if view == "chien" else "mau"); d, c, w, ref = VIEW[view]; close = center is not None or width is not None or dir is not None; d, c, w = Vector(d if dir is None else dir).normalized(), Vector(center if center is not None else c), width or w
    rig = s.objects.get("root") or khung_xuong(); G = giai(THE[the]); tam = []
    if rig.data.pose_position == "POSE" and not rig.get("co_dong_tac"): dat_the(rig, G)
    if theo: R, P = G[theo]; c = Vector(P + R @ (np.array(c) - GOC[theo])); d = Vector(R @ np.array(d))
    for o in s.objects:
        if o.type == "MESH" and len(o.vertex_groups) and not any(x.type == "ARMATURE" for x in o.modifiers): x = o.modifiers.new("_the", "ARMATURE"); x.object = rig; tam.append((o, x))
    cam = s.objects.get("_cam") or bpy.data.objects.new("_cam", bpy.data.cameras.new("_cam"))
    if cam.name not in s.collection.objects: s.collection.objects.link(cam)
    cam.data.type = "ORTHO"; cam.data.ortho_scale = w; cam.data.clip_end = 60; cam.location = c + d * 20; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); s.camera = cam
    s.render.engine = "BLENDER_EEVEE"; s.eevee.taa_render_samples = 24; s.view_settings.view_transform = "AgX"; s.view_settings.look = "AgX - Medium High Contrast"; s.view_settings.exposure = .25
    try: s.eevee.use_raytracing = False; s.eevee.use_fast_gi = True
    except AttributeError: pass
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = px, int(px * 1260 / 1320), 100; s.render.image_settings.file_format = "PNG"; p = os.path.join(ANH, name + ".png"); s.render.filepath = p
    hid = [o for o in s.objects if only is not None and o.type == "MESH" and o not in only and not o.hide_render]
    for o in hid: o.hide_render = True
    bpy.ops.render.render(write_still=True)
    for o in hid: o.hide_render = False
    for o, x in tam: o.modifiers.remove(x)
    if compare and ref and not close:
        a = bpy.data.images.load(p); b = bpy.data.images.load(os.path.join(REF, ref)); k = a.size[1] / b.size[1]; b.scale(int(b.size[0] * k), a.size[1]); q = np.concatenate([pixels(b), pixels(a)], 1); i = bpy.data.images.new("_c", q.shape[1], q.shape[0]); i.pixels.foreach_set(q.ravel()); save_png(i, p)
        for x in (a, b, i): bpy.data.images.remove(x)
    print("ANH", p); return p


def va_goc_ngon(ten, O):
    """Goc ngon tay cua gang bi vui trong long ban tay luc nuong nen anh phap tuyen o do hong (vet den khi ngon gap, goc lo ra). Chep be mat tu doan ngay phia duoi cua chinh ngon do. O: luoi (hoac danh sach luoi) mang UV cua gang."""
    U = []
    for o in (O if isinstance(O, (list, tuple)) else [O]):
        me = o.data; g = {v.index: v.name for v in o.vertex_groups}; n = [max(((x.weight, g[x.group]) for x in v.groups), default=(0, ""))[1] for v in me.vertices]; uv = me.uv_layers[0].data; k = {v.index: v.name.split("_")[0] for v in o.vertex_groups}
        da, dao = {}, []; ke = [[] for _ in me.vertices]
        for e in me.edges: a, b = e.vertices; ke[a].append(b); ke[b].append(a)
        for v in range(len(me.vertices)):
            if v in da: continue
            st = [v]; da[v] = len(dao); C = [v]
            while st:
                for w in ke[st.pop()]:
                    if w not in da: da[w] = len(dao); st.append(w); C.append(w)
            t = [n[c].split("_")[0] for c in C]; f = max(set(t), key=t.count); dao.append(f if f in NGON + ("thumb",) and t.count(f) > .5 * len(C) and any(n[c].split("_")[0] == f and "_03_" in n[c] for c in C) else None)
        for f in range(len(dao)):
            if dao[f] is None: continue
            F = [p for p in me.polygons if da[p.vertices[0]] == f]; cha = {}          # chi lay manh UV lon nhat (bo nap dau ngon)
            def goc_(x):
                while cha.setdefault(x, x) != x: x = cha[x]
                return x
            K = lambda l: (me.loops[l].vertex_index, round(uv[l].uv[0], 5), round(uv[l].uv[1], 5))
            for p in F:
                for l in p.loop_indices: cha[goc_(K(l))] = goc_(K(p.loop_start))
            N_ = [goc_(K(p.loop_start)) for p in F]; m = max(set(N_), key=N_.count); L = [l for p, x in zip(F, N_) if x == m for l in p.loop_indices]; U.append((dao[f], np.array([uv[l].uv[:] for l in L]), np.array([n[me.loops[l].vertex_index] for l in L])))
    D = lambda k: os.path.join(TEX, "%s_%s.png" % (ten, k)); I = {k: bpy.data.images.load(D(k), check_existing=False) for k in ("N", "BC", "ORM")}; A = {k: pixels(i).copy().reshape(i.size[1], i.size[0], -1) for k, i in I.items()}; S = A["N"].shape[0]; tong = 0
    for f, P, W in U:
        x0, y0 = np.floor(P.min(0) * S).astype(int); x1, y1 = np.ceil(P.max(0) * S).astype(int)
        if x1 - x0 < 20 or y1 - y0 < 20: continue
        goc, ngoai = P[[w.startswith("hand") or "_01_" in w for w in W]].mean(0), P[["_03_" in w for w in W]].mean(0); tr = int(np.argmax(np.abs(ngoai - goc))); chieu = 1 if ngoai[tr] > goc[tr] else -1          # tr: truc UV chay doc ngon (0 = x, 1 = y)
        a = A["N"][y0:y1, x0:x1, :3]; h = (a[..., 2] < .70) | (np.abs(a - (.5, .5, 1)).max(-1) < .006); h = h if tr == 1 else h.T; h = h if chieu > 0 else h[::-1]; nua = h.shape[0] // 2; h[nua:] = False
        for _ in range(3): h = h | np.roll(h, 1, 1) | np.roll(h, -1, 1) | np.roll(h, 1, 0) | np.roll(h, -1, 0); h[nua + 4:] = False
        if not h.any(): continue
        idx = np.arange(h.shape[0])[:, None].repeat(h.shape[1], 1); lay = idx.copy(); xau = h.copy()
        for b in range(1, 40):
            if not xau.any(): break
            q = idx + 9 * b; ok = xau & (q < h.shape[0] - 2); t = np.zeros_like(xau); r, c = np.nonzero(ok); t[r, c] = ~h[q[r, c], c]; lay[t] = q[t]; xau &= ~t
        for k in A:
            b = A[k][y0:y1, x0:x1]; b = b if tr == 1 else b.transpose(1, 0, 2); b = b if chieu > 0 else b[::-1]; c = np.arange(h.shape[1])[None].repeat(h.shape[0], 0); b[...] = b[lay, c].copy()
        tong += int(h.sum()); print("  %-7s o UV %s truc %d: va %.0f%%" % (f, (x0, y0, x1, y1), tr, 100 * h.mean()))
    for k, i in I.items(): i.pixels.foreach_set(A[k].astype(np.float32).ravel()); save_png(i, D(k)); bpy.data.images.remove(i)
    for i in bpy.data.images:
        if os.path.basename(i.filepath).startswith(ten + "_"): i.reload()
    print("VA GOC NGON %s: %d diem anh" % (ten, tong))
