"""Nhan vat di thu: ao choang do, di mot vong qua dam co cao va quanh san tron de xem co re ra. Chi de xem trong Blender, KHONG xuat vao file game.
Moi vat co ten bat dau bang "Preview" deu bi bo qua khi xuat va khi kiem tra duong di."""
import bpy, math
import numpy as np
from mathutils import Vector, noise
import wind

# vong khep kin: loi da -> dam co cao -> giua cac mo -> dai co sat san tron -> len san -> ve loi da
WAY = [(-36.5, 65.0), (-40.3, 66.0), (-44.5, 65.9), (-48.1, 65.5), (-49.0, 66.9), (-47.6, 68.8), (-45.8, 71.0), (-46.4, 75.0), (-46.8, 78.0), (-45.8, 80.7), (-44.5, 82.9), (-43.7, 85.2), (-42.6, 87.4), (-40.4, 87.0), (-37.0, 82.5), (-36.0, 76.0), (-35.3, 69.6)]
KEY = 3                    # moi 3 khung mot khoa
BACK = 4.2                 # Cam_24 di sau nhan vat bao nhieu met


def cloak():
    """Ao choang trum dau, cao 1.8 m, mat nhin ve -Y; gau ao bay nhe ra sau."""
    old = bpy.data.materials.get("PreviewCloak")
    m = old or bpy.data.materials.new("PreviewCloak")
    m.use_nodes = True
    nt = m.node_tree
    for n in [n for n in nt.nodes if n.label == "Toi"]: nt.nodes.remove(n)
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"); p.inputs["Roughness"].default_value = .9
    at, mx = nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeMix")       # "toi": hoc mat trong mu den dan
    at.attribute_name, mx.data_type, at.label, mx.label = "toi", "RGBA", "Toi", "Toi"
    mx.inputs[6].default_value, mx.inputs[7].default_value = (.23, .035, .028, 1), (.004, .003, .003, 1)
    nt.links.new(at.outputs["Fac"], mx.inputs[0]); nt.links.new(mx.outputs[2], p.inputs["Base Color"])
    # (z, rong x, sau y, lech y): gau ao -> eo -> vai -> co -> mu
    R = [(.04, .36, .40, .16), (.18, .335, .365, .13), (.45, .29, .30, .075), (.80, .25, .235, .025), (1.08, .245, .20, 0), (1.30, .265, .185, -.005), (1.42, .24, .165, 0), (1.49, .155, .135, 0), (1.55, .125, .135, .005),
         (1.62, .135, .155, .01), (1.70, .130, .150, .02), (1.77, .095, .115, .04), (1.81, .035, .05, .07)]
    n, Z = 72, np.concatenate((np.linspace(R[0][0], 1.52, 38), np.arange(1.535, 1.762, .0135), np.linspace(1.775, R[-1][0], 5)))
    C = np.array(R)
    v, f, dark = [], [], []
    for z in Z:
        a, b, c = (np.interp(z, C[:, 0], C[:, i]) for i in (1, 2, 3))
        hem = max(0, 1 - z / 1.35)
        for i in range(n):
            t = i * math.tau / n
            fold = 1 + hem ** .8 * (.085 * math.sin(9 * t + 2.1 * z) + .05 * math.sin(14 * t - 1.3)) + .02 * noise.noise(Vector((math.cos(t) * 2, math.sin(t) * 2, z * 3)))
            x, y = a * fold * math.cos(t), b * fold * math.sin(t) + c
            e = math.hypot(x / .074, (z - 1.645) / .088) if math.sin(t) < 0 else 9      # hoc mat lom vao trong mu, vanh mu nho ra
            if e < 1: y += .13 * math.sqrt(1 - e * e)
            elif e < 1.5: y -= .022 * math.sin((e - 1) * math.tau)
            dark.append(min(max((1.0 - e) / .28, 0), 1))
            v.append((x, y, z + (.02 * math.sin(5 * t) if z < .1 else 0)))
    for j in range(len(Z) - 1):
        for i in range(n): f.append((j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i))
    f.append(tuple(range((len(Z) - 1) * n, len(Z) * n)))
    for s in (-1, 1):                                             # tay ao: ong lien tu trong vai toi truoc bung, hai tay long vao nhau
        P = [Vector(p) for p in ((s * .15, .01, 1.395), (s * .225, 0, 1.33), (s * .275, -.03, 1.17), (s * .262, -.10, 1.055), (s * .18, -.205, 1.01), (s * .08, -.262, 1.0), (-s * .02, -.272, 1.0))]
        rad, k0, up = (.055, .078, .082, .080, .076, .082, .070), len(v), None
        W = []
        for i in range(len(P) - 1):
            a, b, c, d = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
            for t in (0, .33, .67) if i < len(P) - 2 else (0, .33, .67, 1):
                W.append((.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3), rad[i] + (rad[i + 1] - rad[i]) * t))
        for i, (p, r) in enumerate(W):
            T = (W[min(i + 1, len(W) - 1)][0] - W[max(i - 1, 0)][0]).normalized()
            up = (up or Vector((0, 1, 0))); up = (up - T * up.dot(T)).normalized(); w = T.cross(up)
            for k in range(14):
                t = k * math.tau / 14; q = 1 + .05 * math.sin(3 * t + i * .9)
                v.append(p + (up * math.cos(t) + w * math.sin(t)) * r * q)
        for j in range(len(W) - 1):
            for i in range(14): f.append((k0 + j * 14 + i, k0 + j * 14 + (i + 1) % 14, k0 + (j + 1) * 14 + (i + 1) % 14, k0 + (j + 1) * 14 + i))
        for j in (0, len(W) - 1): f.append(tuple(k0 + j * 14 + i for i in range(14)))
    me = bpy.data.meshes.new("PreviewPlayer")
    me.from_pydata(v, [], f); me.validate()
    me.materials.append(m)
    me.attributes.new("toi", "FLOAT", "POINT").data.foreach_set("value", dark + [0.] * (len(me.vertices) - len(dark)))
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.update()
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    return me


def route(n):
    """n diem cach deu tren vong khep kin (Catmull-Rom)."""
    P = [Vector(p) for p in WAY]; m = len(P); Q = []
    for i in range(m):
        a, b, c, d = P[i - 1], P[i], P[(i + 1) % m], P[(i + 2) % m]
        for k in range(40):
            t = k / 40
            Q.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    Q = np.array([q[:] for q in Q] + [Q[0][:]])
    L = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))))
    s = np.linspace(0, L[-1], n, endpoint=False)
    return np.stack([np.interp(s, L, Q[:, a]) for a in range(2)], 1), L[-1]


def player():
    sc = bpy.context.scene
    col = bpy.data.collections.get("Preview")
    if not col: col = bpy.data.collections.new("Preview"); sc.collection.children.link(col)
    for o in list(col.objects): bpy.data.objects.remove(o)
    for a in [a for a in bpy.data.actions if a.name.startswith("PreviewPlayer") and not a.users]: bpy.data.actions.remove(a)
    for a in [a for a in bpy.data.meshes if a.name.startswith("PreviewPlayer") and not a.users]: bpy.data.meshes.remove(a)
    o = bpy.data.objects.new("PreviewPlayer", cloak()); col.objects.link(o)
    t = bpy.data.objects.new("PreviewTrail", None); col.objects.link(t)
    t.parent, t.location, t.empty_display_size, t.hide_render = o, (0, wind.TAIL, 0), .15, True
    t.hide_select = True
    N = wind.LOOP // KEY
    W, length = route(N)
    fx = [k for k in sc.objects if k.name.startswith(("FogVolume", "Ember", "Preview")) or ("Foliage" in k.name and "Turf" not in k.name)]
    seen = [k for k in fx if not k.hide_viewport]
    for k in seen: k.hide_viewport = True
    dg = bpy.context.evaluated_depsgraph_get(); dg.update()
    Z, bad = [], []
    for x, y in W:
        ok, p, *_ = sc.ray_cast(dg, Vector((x, y, 1.0)), Vector((0, 0, -1)), distance=5)
        Z.append(p.z if ok else -1.)
        for a in range(20):                                       # do tu .35 m tro len
            d = Vector((math.cos(a * math.tau / 20), math.sin(a * math.tau / 20), 0))
            hit = [h for h in (.35, .55, 1.0, 1.5) if sc.ray_cast(dg, Vector((x, y, Z[-1] + h)), d, distance=.42)[0]]
            nm = hit and sc.ray_cast(dg, Vector((x, y, Z[-1] + hit[0])), d, distance=.42)[4].name
            if hit and not (nm.startswith("GardenArena") and hit == [.35]): bad.append((round(float(x), 1), round(float(y), 1), nm)); break      # buoc len bac san tron
    from mathutils.bvhtree import BVHTree
    solid = [k for k in sc.objects if k.type == "MESH" and k.name.startswith("Garden") and ("Foliage" not in k.name)]
    trees = [(k.name, BVHTree.FromPolygons([k.matrix_world @ v.co for v in k.data.vertices], [p.vertices[:] for p in k.data.polygons])) for k in solid]
    CAN = lambda e, d, l: next((n for n, b in trees if b.ray_cast(e, d, l)[0]), None)
    for k in seen: k.hide_viewport = False
    Z = np.array(Z)
    Z = sum(np.roll(Z, i) for i in range(-1, 2)) / 3
    T = np.roll(W, -2, 0) - np.roll(W, 2, 0)
    A = np.unwrap(np.arctan2(T[:, 1], T[:, 0]) + math.pi / 2)      # mat nhin ve -Y
    turn = round((A[-1] - A[0]) / math.tau) * math.tau
    step = length / N
    act = None
    for i in range(N + 1):
        j, f = i % N, 1 + i * KEY
        ph = i * step / .75 * math.pi                              # sai chan .75 m
        o.location = (W[j][0], W[j][1], Z[j] + .018 * abs(math.sin(ph)))
        o.rotation_euler = (.035, .022 * math.sin(ph), A[j] + (turn if i == N else 0))
        o.keyframe_insert("location", frame=f); o.keyframe_insert("rotation_euler", frame=f)
    cam = sc.objects.get("Cam_24")
    if not cam:
        cam = bpy.data.objects.new("Cam_24", bpy.data.cameras.new("Cam_24"))
        (bpy.data.collections.get("Cameras") or col).objects.link(cam)
    cam.animation_data_clear()
    cam.data.lens, cam.data.clip_end, cam.rotation_mode = 26, 600, "XYZ"
    soft = lambda a, n: sum(np.roll(a, i, 0) for i in range(-n, n + 1)) / (2 * n + 1)      # goc nhin thu ba: di theo sau nhan vat tren chinh con duong do
    G = np.column_stack((W, Z)); back = round(BACK / step)
    eye, aim, last = soft(np.roll(G, back, 0), 9) + (0, 0, 2.0), soft(G, 5) + (0, 0, 1.0), None
    kin = []
    for i in range(N + 1):
        e, a = Vector(eye[i % N]), Vector(aim[i % N])
        last = (a - e).to_track_quat("-Z", "Y").to_euler("XYZ", last) if last else (a - e).to_track_quat("-Z", "Y").to_euler()
        cam.location, cam.rotation_euler = e, last
        cam.keyframe_insert("location", frame=1 + i * KEY); cam.keyframe_insert("rotation_euler", frame=1 + i * KEY)
        t_ = Vector(G[i % N]) + Vector((0, 0, 1.2)) - e; h = CAN(e, t_.normalized(), t_.length - .4)
        if h: kin.append((1 + i * KEY, h))
    if kin: print("PREVIEW Cam_24 bi che:", kin[:6], len(kin))
    for x in (o, cam):                                             # di deu, khong khung o cho noi vong
        for c in [c for l in x.animation_data.action.layers for s in l.strips for c in s.channelbags]:
            for u in c.fcurves:
                for p in u.keyframe_points: p.interpolation = "LINEAR"
    sc.camera = cam
    sc.frame_start, sc.frame_end, sc.sync_mode = 1, wind.LOOP, "FRAME_DROP"
    sc.frame_set(1)
    print("PREVIEW vong %.0f m, %.2f m/s, cham vat: %s" % (length, length / (wind.LOOP / sc.render.fps), bad or "khong"))
    return o, t
