"""Dia hinh, bau troi, suong, anh sang, 16 camera khop voi 16 anh tham khao."""
from kit import *

TEAL = (.108, .196, .208)  # mau suong/chan troi


def terrain():
    st = .5
    X, Y = np.arange(-68, 24, st), np.arange(-38, 118, st)
    ids, v, uvw = {}, [], []
    for j, y in enumerate(Y):
        for i, x in enumerate(X):
            x, y = float(x), float(y)
            if edge(x, y) > 6.5:
                continue
            p = Vector((x, y, 0))
            d = edge(x, y) + noise.noise(p / 5) * 1.5 + noise.noise(p / 1.7) * .7
            z = H(x, y) - 52 * ss(.4, 5.2, max(d, 0) if edge(x, y) > -1.2 else 0) + (noise.noise(p / 1.1) * 2.5 if d > 1.2 else 0)
            ids[i, j] = len(v)
            v.append((x, y, z))
    f = []
    for (i, j), a in ids.items():
        q = [a, ids.get((i + 1, j)), ids.get((i + 1, j + 1)), ids.get((i, j + 1))]
        if None not in q:
            f.append(q)
    me = bpy.data.meshes.new("Terrain")
    me.from_pydata(v, [], f)
    me.materials.append(M[GROUND]); me.materials.append(M[ROCK])
    me.update()
    idx, uv = [], []
    for p in me.polygons:
        n = p.normal
        r = n.z < .8
        idx.append(int(r))
        for vi in p.vertices:
            x, y, z = v[vi]
            uv += ((x if abs(n.y) > abs(n.x) else y) / 7, z / 11) if r else (x / 5, y / 5)
    me.polygons.foreach_set("material_index", idx)
    me.polygons.foreach_set("use_smooth", [not i for i in idx])
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv)
    place("Terrain", me, "Terrain")


def sky():
    w = bpy.data.worlds.new("TealSky")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    tc, sep, rp, ns, mx, bg, out, lp, bg2, ms = (nt.nodes.new("ShaderNode" + t) for t in
        ("TexCoord", "SeparateXYZ", "ValToRGB", "TexNoise", "MixRGB", "Background", "OutputWorld", "LightPath", "Background", "MixShader"))
    L = nt.links.new
    L(tc.outputs["Generated"], sep.inputs[0]); L(sep.outputs["Z"], rp.inputs[0])
    e0, e1 = rp.color_ramp.elements
    e0.position, e0.color = 0, (.150, .275, .290, 1)
    e1.position, e1.color = .8, (.008, .022, .026, 1)
    m = rp.color_ramp.elements.new(.30)
    m.color = (.036, .078, .084, 1)
    L(tc.outputs["Generated"], ns.inputs["Vector"])
    ns.inputs["Scale"].default_value, ns.inputs["Detail"].default_value = 2.2, 6
    mx.blend_type, mx.inputs[0].default_value = "OVERLAY", .35
    L(rp.outputs[0], mx.inputs[1]); L(ns.outputs[0], mx.inputs[2]); L(mx.outputs[0], bg.inputs[0])
    bg2.inputs[0].default_value, bg2.inputs[1].default_value = (.075, .15, .17, 1), .30  # anh sang moi truong
    L(lp.outputs["Is Camera Ray"], ms.inputs[0]); L(bg2.outputs[0], ms.inputs[1]); L(bg.outputs[0], ms.inputs[2])
    L(ms.outputs[0], out.inputs[0])


def fog():
    q = B()
    q.box(-20, 95, -70, 330, 330, 190, PLAIN)
    o = q.finish("FogVolume", "FX")
    fm = bpy.data.materials.new("Fog")
    fm.use_nodes = True
    nt = fm.node_tree
    nt.nodes.clear()
    N_ = lambda t: nt.nodes.new("ShaderNode" + t)
    L = nt.links.new
    out, vol, geo, sep = N_("OutputMaterial"), N_("VolumePrincipled"), N_("NewGeometry"), N_("SeparateXYZ")
    L(geo.outputs["Position"], sep.inputs[0])

    def math_(op, a, b_=None):
        m = N_("Math"); m.operation = op
        for i, k in enumerate((a, b_)):
            if k is None: continue
            if isinstance(k, (int, float)): m.inputs[i].default_value = k
            else: L(k, m.inputs[i])
        return m.outputs[0]
    mr = N_("MapRange")
    L(sep.outputs["Z"], mr.inputs["Value"])
    for k, val in (("From Min", -16), ("From Max", -3.5), ("To Min", .034), ("To Max", .0016)):
        mr.inputs[k].default_value = val
    # khong co suong trong sanh nha nguyen
    room = math_("MULTIPLY", math_("LESS_THAN", sep.outputs["Y"], .3), math_("GREATER_THAN", sep.outputs["Z"], -.5))
    dens = math_("MULTIPLY", mr.outputs[0], math_("SUBTRACT", 1, math_("MULTIPLY", room, .93)))
    L(dens, vol.inputs["Density"])
    vol.inputs["Color"].default_value = (.35, .6, .62, 1)
    vol.inputs["Anisotropy"].default_value = .3
    vol.inputs["Emission Color"].default_value = (*TEAL, 1)
    L(math_("MULTIPLY", dens, .62), vol.inputs["Emission Strength"])
    L(vol.outputs[0], out.inputs["Volume"])
    o.data.materials.clear()
    o.data.materials.append(fm)
    o.display_type = "WIRE"


def suns():
    for name, frm, pw, col, ang, sh in (("Moon", (.55, -.45, .75), 1.7, (.66, .86, 1), 2, True), ("Fill", (-.6, -.5, .5), .28, (.55, .85, .95), 30, False)):
        o = light(name, "SUN", (0, 0, 60), pw, col, shadow=sh)
        o.data.angle = math.radians(ang)
        o.rotation_euler = Vector(frm).to_track_quat("Z", "Y").to_euler()


CAMS = [  # vi tri, diem nhin, tieu cu
    ((0, -25.6, 2.2), (1.6, 0, 2.2), 22), ((0, -4.6, 3.1), (0, 0, 2.2), 24), ((0, -3.4, 2.1), (.3, 12, 1.4), 24),
    ((0, .5, 3.3), (.6, 20, 2.75), 21), ((.1, 6.9, 3.4), (.4, 30, 4.6), 23), ((-.3, 13.2, 3.4), (-3, 40, 9.5), 21),
    ((-.5, 14.9, 4.3), (-33.6, 52.6, .6), 24), ((-18, 7.5, 3.0), (-44, 25.7, -.6), 24), ((-26, 2.5, 3.0), (-46, 12.3, -1.7), 24),
    ((-34, 5, 2.2), (-46, 32, -.3), 24), ((-36, 15.4, 1.5), (-36, 50, -2.5), 24), ((-36, 21.5, .8), (-36, 46, -3.2), 24),
    ((-36, 45, 2.4), (-36, 60, -1.9), 24), ((-36, 55.4, .9), (-35.6, 90, 5.3), 24), ((-36, 66, 1.1), (-35.4, 90, 3.75), 24),
    ((-36, 65.0, .7), (-35.9, 85, 2.9), 24),
    # 17-23: khu san tron va tuong, theo 7 anh bo sung (g loi vao, b vao vuon, c toi san, f san va be, e mep san, d tren san, a cong vang)
    ((-35.6, 61.5, 1.5), (-36, 81.5, -.5), 24), ((-36, 60.6, .3), (-35.9, 80.6, 2.5), 24), ((-36.2, 69.3, .3), (-36, 89.3, 1.9), 24),
    ((-37.2, 70.5, 1.0), (-40.3, 90.3, -1.0), 24), ((-37.85, 73.8, .7), (-36.85, 93.8, -4.4), 24), ((-35.4, 77.3, 1.4), (-35.6, 97.3, -5.0), 24),
    ((-37, 71.5, 1.3), (-32.3, 90.9, -3.5), 24)]


def cameras():
    for i, (loc, tg, lens) in enumerate(CAMS, 1):
        d = bpy.data.cameras.new("Cam_%02d" % i)
        d.lens, d.clip_start, d.clip_end = lens, .05, 2000
        o = bpy.data.objects.new(d.name, d)
        o.location = loc
        o.rotation_euler = (Vector(tg) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        collection("Cameras").objects.link(o)
        scene.camera = scene.camera or o


def settings():
    r, ev, vs = scene.render, scene.eevee, scene.view_settings
    r.engine = "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y = 1600, 900
    for k, val in (("taa_render_samples", 32), ("volumetric_end", 330), ("volumetric_start", .5), ("volumetric_tile_size", "4"),
                   ("volumetric_samples", 96), ("use_volumetric_shadows", False), ("shadow_pool_size", "1024"), ("shadow_resolution_scale", .5)):
        setattr(ev, k, val)
    vs.view_transform, vs.look, vs.exposure = "AgX", "AgX - Medium High Contrast", .10


def build():
    random.seed(SEED)
    terrain(); sky(); fog(); suns(); cameras(); settings()
    e_ = bpy.data.objects.new("PlayerStart", None)
    e_.location = (0, -20, 0)
    collection("Markers").objects.link(e_)
