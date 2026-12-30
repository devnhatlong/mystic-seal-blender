"""Ghep cac bo phan (parts/*.blend) thanh boss hoan chinh: khung xuong, dong tac dung tho, luu boss_2_khai_hoang.blend.
Chay:  python chay.py lap_rap.py [--thu: dung khoi tho, khong luu]  [--anh: chup]
--xuat: khong ghep lai, chi xuat boss_2_khai_hoang.fbx cho Unreal tu file .blend dang co (ke ca phan sua tay). Chay khong co --xuat se GHI DE boss_2_khai_hoang.blend. """
from bo_dung import *
import tempfile
THU, CHUP = "--thu" in sys.argv, "--anh" in sys.argv
BO = ("nguc", "chan", "tay", "dau", "dao", "lung", "choang")
RA, TEN = HERE, "boss_2_khai_hoang"; FPS, N = 30, 180          # vong lap 6 giay
TAU = 2 * math.pi


def khung_xuong():
    a = bpy.data.armatures.new("Armature"); o = bpy.data.objects.new("Armature", a); bpy.context.scene.collection.objects.link(o)        # Unreal bo qua nut ten "Armature", nen root la xuong goc
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT")
    for n, p, x, y in bones():
        b = a.edit_bones.new(n); b.head, b.tail = x, y; b.parent = a.edit_bones.get(p) if p else None
        b.align_roll(Vector((0, -1, 0)) if abs((Vector(y) - Vector(x)).normalized().y) < .8 else Vector((0, 0, 1)))
    bpy.ops.object.mode_set(mode="OBJECT"); o.show_in_front = True; a.display_type = "STICK"; return o


def gan(rig, objs):
    for o in objs:
        for g in [g for g in o.vertex_groups if g.name not in BONE]: o.vertex_groups.remove(g)
        o.parent = rig; m = o.modifiers.new("Armature", "ARMATURE"); m.object = rig


class Dien:
    """Dat goc quay the gioi cho tung xuong: quay(ten, truc, do) nghieng quanh truc the gioi tai khop, cong don len tu the goc."""
    def __init__(s, rig): s.p = rig.pose.bones; s.R = {b.name: b.bone.matrix_local.to_3x3() for b in s.p}

    def dat(s, k, n, goc=(0, 0, 0), dich=(0, 0, 0)):
        b, R = s.p[n], s.R[n]; q = Matrix.Rotation(math.radians(goc[2]), 3, "Z") @ Matrix.Rotation(math.radians(goc[1]), 3, "Y") @ Matrix.Rotation(math.radians(goc[0]), 3, "X")
        b.rotation_mode = "QUATERNION"; v = (R.inverted() @ q @ R).to_quaternion(); v.make_compatible(s.t[n]) if n in s.t else None; s.t[n] = v; b.rotation_quaternion = v; b.location = R.inverted() @ Vector(dich)
        b.keyframe_insert("rotation_quaternion", frame=k)
        if n in s.dich: b.keyframe_insert("location", frame=k)


def dung_tho(rig):
    """Khom thap tho nang: nguc phong, hai dao nhip nhe, dau quet cham roi hat mot cai, ao choang va bom bay theo gio. Hai ban chan tru yen. Moi tan so la so nguyen nen lap kin."""
    s = bpy.context.scene; s.render.fps = FPS; s.frame_start, s.frame_end = 0, N; D = Dien(rig); D.t, D.dich = {}, {"pelvis"}; hut = {}
    for k in LEG:       # chan: dui va ong bam theo co chan co dinh
        e = bpy.data.objects.new("ik_" + k, None); e.location = LEG[k][2]; s.collection.objects.link(e); hut[k] = e
        c = rig.pose.bones["calf_" + k].constraints.new("IK"); c.target = e; c.chain_count = 2; c.iterations = 200
        e = bpy.data.objects.new("huong_" + k, None); e.rotation_mode = "QUATERNION"; e.rotation_quaternion = rig.data.bones["foot_" + k].matrix_local.to_quaternion(); s.collection.objects.link(e); hut[k + "_h"] = e
        c = rig.pose.bones["foot_" + k].constraints.new("COPY_ROTATION"); c.target = e
    S = lambda t, n, ph=0.: math.sin(TAU * (n * t + ph)); r = random.Random(11); P = {n: r.random() for n, *_ in bones()}
    bum = lambda t, a, w: math.exp(-(((t - a + .5) % 1 - .5) / w) ** 2)
    for k in range(0, N + 1):
        t = k / N; tho = S(t, 2); lac = lambda u: bum(u, .62, .030) - .5 * bum(u, .70, .040); hat = lac(t)
        D.dat(k, "pelvis", (.6 * S(t, 2, .06), .7 * S(t, 1, .03), 1.0 * S(t, 1)), (.016 * S(t, 1), .010 * S(t, 1, .5), -.016 + .018 * tho))
        D.dat(k, "spine_01", (.5 * S(t, 2, .02), .4 * S(t, 1, .02), .5 * S(t, 1, -.02))); D.dat(k, "spine_02", (-.9 * S(t, 2, -.02), .4 * S(t, 1, .01), .5 * S(t, 1, -.03))); D.dat(k, "spine_03", (-1.4 * S(t, 2, -.05), .5 * S(t, 1), .6 * S(t, 1, -.04)))
        D.dat(k, "neck_01", (.8 * S(t, 2, -.1), 1.2 * S(t, 1, .5), 1.6 * S(t, 1, -.03))); D.dat(k, "head", (1.6 * S(t, 2, -.16) - 3.5 * hat, 1.6 * S(t, 1, .48) + 7 * hat, 3.0 * S(t, 1, -.05) + 7 * hat))
        D.dat(k, "jaw", (2.0 + 2.6 * S(t, 2, -.12) + 7 * bum(t, .655, .06), 0, 0))
        for f, b in ((1, "l"), (-1, "r")):
            h = .02 if b == "l" else .47; D.dat(k, "clavicle_" + b, (0, -f * 1.6 * S(t, 2, -.06), f * .6 * S(t, 2, -.06))); D.dat(k, "pauldron_" + b, (.6 * S(t, 2, -.14), -f * 1.0 * S(t, 2, -.14), 0))
            D.dat(k, "upperarm_" + b, (1.0 * S(t, 2, h * .2), f * 1.4 * S(t, 1, h), 1.2 * S(t, 1, h + .06))); D.dat(k, "lowerarm_" + b, (1.2 * S(t, 2, h * .2 - .08), f * 1.2 * S(t, 1, h - .08), 1.4 * S(t, 1, h - .02))); D.dat(k, "hand_" + b, (1.8 * S(t, 2, h * .2 - .16), f * 2.0 * S(t, 1, h - .16), 1.0 * S(t, 2, h)))
            D.dat(k, "tasset_" + b, (1.0 * S(t, 2, .1), f * .8 * S(t, 2, .15), 0))
        for i, c in enumerate("abcde"):       # song gio chay tu mep phai sang mep trai va tu tren xuong
            for j in range(1, 5): g = (.5, 1.6, 2.6, 4.2)[j - 1]; q = -.10 * j - .07 * i; D.dat(k, "cape_%s_%02d" % (c, j), (g * (.9 * S(t, 2, q) + .45 * S(t, 5, q * 1.7 + P["cape_%s_01" % c])), .5 * g * S(t, 3, q + .2), .7 * g * S(t, 1, q)))
        for m in ("m", "l", "r"):
            for j in range(1, 4): g = (.8, 1.8, 3.)[j - 1]; q = P["mane_%s_01" % m] * .3 - .09 * j; D.dat(k, "mane_%s_%02d" % (m, j), (g * S(t, 2, q) - 1.0 * j * lac(t - .018 * j), g * .7 * S(t, 3, q), g * .8 * S(t, 1, q) - .9 * j * lac(t - .018 * j)))
        D.dat(k, "mane_t_01", (2.2 * S(t, 2, .1) + 1.2 * S(t, 5, .3), 1.8 * S(t, 3, .4), 2 * S(t, 1, .2)))
        for j in range(1, 4): g = (1.2, 2.6, 4.2)[j - 1]; D.dat(k, "loin_%02d" % j, (g * S(t, 2, -.09 * j) , g * .8 * S(t, 3, .3 - .09 * j), .6 * g * S(t, 1, -.09 * j)))
        for n in P:
            if n.startswith("skirt"): D.dat(k, n, (1.4 * S(t, 2, P[n]), 1.0 * S(t, 3, P[n]), 0))
            elif n.startswith("flag"): D.dat(k, n, (5 * S(t, 2, P[n]) + 3 * S(t, 7, P[n]), 4 * S(t, 3, P[n]) + 3 * S(t, 5, P[n]), 3 * S(t, 1, P[n])))
    # ghi lai chuyen dong that cua chan roi bo rang buoc
    for q in bpy.context.view_layer.objects: q.select_set(False)
    rig.select_set(True); bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode="POSE"); bpy.ops.pose.select_all(action="SELECT")
    bpy.ops.nla.bake(frame_start=0, frame_end=N, step=1, only_selected=False, visual_keying=True, clear_constraints=True, use_current_action=True, bake_types={"POSE"}); bpy.ops.object.mode_set(mode="OBJECT")
    for e in hut.values(): bpy.data.objects.remove(e)
    rig.animation_data.action.name = "DungTho"; s.render.fps = FPS


def kiem(rig):
    """Chan phai dung yen, khung dau = khung cuoi."""
    s = bpy.context.scene; W = {}
    for k in list(range(0, N, 10)) + [N]:
        s.frame_set(k); W[k] = {b.name: np.array(b.head) for b in rig.pose.bones} | {b.name + "_duoi": np.array(b.tail) for b in rig.pose.bones}
    truot = max(np.linalg.norm(W[k][n % l] - np.array(LEG[l][i])) for k in W for l in LEG for n, i in (("foot_%s", 2), ("ball_%s", 3), ("ball_%s_duoi", 4))); lap = max(np.linalg.norm(W[0][n] - W[N][n]) for n in W[0]); b = [W[k]["pelvis"][2] for k in W]
    dau = max(np.linalg.norm(W[k]["weapon_l_duoi"] - W[0]["weapon_l_duoi"]) for k in W)
    print("KIEM chan truot toi da %.1f mm, lech diem noi vong lap %.2f mm, than nang ha %.1f cm, tay dao xe dich %.1f cm" % (truot * 1000, lap * 1000, (max(b) - min(b)) * 100, dau * 100)); s.frame_set(0)


def xuat(rig, objs, ten):
    """FBX don vi cm that (nhan 100 vao du lieu) de xuong trong Unreal co ti le 1."""
    s = bpy.context.scene; os.makedirs(RA, exist_ok=True); s.unit_settings.scale_length = .01; K = Matrix.Scale(100, 4)
    for o in objs: o.data.transform(K)
    rig.data.transform(K)
    for f in dong(rig.animation_data.action):
        if f.data_path.endswith("location"):
            for q in f.keyframe_points: q.co.y *= 100; q.handle_left.y *= 100; q.handle_right.y *= 100
    for q in s.objects: q.select_set(q == rig or q in objs)
    bpy.context.view_layer.objects.active = rig; p = os.path.join(RA, ten + ".fbx")
    bpy.ops.export_scene.fbx(filepath=p, use_selection=True, object_types={"ARMATURE", "MESH"}, mesh_smooth_type="FACE", use_tspace=False, add_leaf_bones=False, use_armature_deform_only=False, bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0, bake_anim_step=1, path_mode="STRIP")
    print("FBX", p, os.path.getsize(p) // 1024, "KB")


def dong(a):
    return [f for l in a.layers for st in l.strips for b in st.channelbags for f in b.fcurves] if hasattr(a, "layers") else a.fcurves


def xuat_tay():
    """Xuat dung nhung gi dang co trong boss_2_khai_hoang.blend (da sua tay), khong dung lai va khong luu de len file do."""
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, TEN + ".blend")); s = bpy.context.scene; rig = s.objects["Armature"]
    if bpy.context.mode != "OBJECT": bpy.ops.object.mode_set(mode="OBJECT")
    objs = [o for o in s.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)]; bo = [o.name for o in s.objects if o.type == "MESH" and o not in objs]
    for o in [rig] + objs: o.hide_set(False); o.hide_select = False
    s.frame_set(0); xuat(rig, objs, TEN); print("TONG", len(objs), "vat", sum(tris(o) for o in objs), "tam giac", "| bo qua vi chua gan xuong: %s" % bo if bo else "")


def gop():
    """Moi bo phan mang theo ban sao vat lieu va anh dung chung (MB_long.001...): gop ve mot ban."""
    for K in (bpy.data.materials, bpy.data.images):
        for x in [x for x in K if x.name[-4:-3] == "." and x.name[-3:].isdigit() and x.name[:-4] in K]: x.user_remap(K[x.name[:-4]]); K.remove(x)
    x = [m.name for m in bpy.data.materials if m.users and "." in m.name]; assert not x, x


def don(objs):
    """Bo dinh va canh le, mat trung (cung bo dinh) va mat dien tich gan bang 0, de so tam giac trong Blender va Unreal bang nhau."""
    import bmesh
    for o in objs:
        m = bmesh.new(); m.from_mesh(o.data); thay, bo = set(), []; n = [Vector(x.vector) for x in o.data.corner_normals]; L = [list(p.loop_indices) for p in o.data.polygons]
        for f in m.faces:
            k = frozenset(v.index for v in f.verts); bo.append(f) if k in thay or f.calc_area() < 1e-10 else thay.add(k)
        x = {f.index for f in bo}; n = [n[l] for i, q in enumerate(L) if i not in x for l in q]; bmesh.ops.delete(m, geom=bo, context="FACES_ONLY"); e = [e for e in m.edges if not e.link_faces]; bmesh.ops.delete(m, geom=e, context="EDGES"); v = [v for v in m.verts if not v.link_faces]; bmesh.ops.delete(m, geom=v, context="VERTS")
        if bo or e or v: m.to_mesh(o.data); o.data.update(); o.data.normals_split_custom_set(n); print("DON", o.name, "bo %d mat, %d canh, %d dinh" % (len(bo), len(e), len(v)))
        m.free()


def main():
    s = reset(); objs = []
    if THU:
        dem = {}; M = {"head": "head", "mane": "head", "mane_lung": "mane_m_02", "tusk": "head", "chest": "spine_03", "waist": "spine_01", "neck": "neck_01", "bow": "spine_03", "pole": "spine_03", "arrow": "spine_03", "loin": "loin_02", "skirt": "skirt_b"}
        L = {"pauldron": "pauldron", "up": "upperarm", "lo": "lowerarm", "hand": "hand", "blade": "weapon", "grip": "weapon", "thigh": "thigh", "knee": "calf", "calf": "calf", "foot": "foot", "tasset": "tasset"}
        for g in ghost():
            n = g.name[2:].split(".")[0]
            if n == "cape": skin(g, [b for b in BONE if b.startswith("cape")])
            else: rigid(g, M[n] if n in M else L[n] + ("_l" if verts(g)[:, 0].mean() > 0 else "_r"))
            objs.append(g)
    else:
        for b in BO:
            q = load_part(b); objs += q; print("BO", b, len(q), "vat", sum(tris(o) for o in q), "tam giac")
    gop(); don(objs); rig = khung_xuong(); gan(rig, objs); dung_tho(rig); kiem(rig)
    if CHUP:
        s.frame_set(0); rig.data.pose_position = "REST"       # anh doi chieu chup o the goc
        for v in ("the", "front", "side", "rear", "tq", "tq2", "tqr"): shoot(("_thu_" if THU else "boss_") + v, v, 1000)
        rig.data.pose_position = "POSE"
    if not THU:
        if not s.objects.get("_key"):
            from bo_dung import _light; _light()
        s.frame_set(0); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, TEN + ".blend"), compress=True, relative_remap=True)
    print("TONG", len(objs), "vat", sum(tris(o) for o in objs), "tam giac,", len({m.name for o in objs for m in o.data.materials}), "vat lieu, %.0fs" % (time.time() - T0))


if __name__ == "__main__": xuat_tay() if "--xuat" in sys.argv else main()
