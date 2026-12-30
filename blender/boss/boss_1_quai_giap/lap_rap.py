"""Ghep cac bo phan (parts/*.blend) thanh boss hoan chinh: khung xuong, dong tac dung tho, luu boss_1_quai_giap.blend va xuat FBX cho Unreal.
Chay:  python chay.py lap_rap.py [--thu: dung khoi tho]  [--anh: chup]
--xuat: khong ghep lai, chi xuat FBX tu boss_1_quai_giap.blend ban vua sua tay. Chay khong co --xuat se GHI DE boss_1_quai_giap.blend. """
from bo_dung import *
import tempfile
THU, CHUP = "--thu" in sys.argv, "--anh" in sys.argv
BO = ("mai", "dau", "chan", "tay", "vu_khi", "than")
RA, TEN = HERE, "boss_1_quai_giap"; FPS, N = 30, 180          # vong lap 6 giay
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
    """Than nang ha theo nhip tho, chan tru yen tai cho, dau lac cham roi giat mot cai, tay thong va vai du dua. Moi tan so la so nguyen nen lap kin."""
    s = bpy.context.scene; s.render.fps = FPS; s.frame_start, s.frame_end = 0, N; D = Dien(rig); D.t, D.dich = {}, {"body", "belly"}; hut = {}
    for k in LEG:       # chan: 3 khuc bam theo co chan co dinh
        for ten, vi in (("ik_" + k, LEG[k][3]),):
            e = bpy.data.objects.new(ten, None); e.location = vi; s.collection.objects.link(e); hut[k] = e
        c = rig.pose.bones["leg_%s_03" % k].constraints.new("IK"); c.target = hut[k]; c.chain_count = 3; c.iterations = 200
        e = bpy.data.objects.new("huong_" + k, None); e.rotation_mode = "QUATERNION"; e.rotation_quaternion = rig.data.bones["leg_%s_foot" % k].matrix_local.to_quaternion(); s.collection.objects.link(e); hut[k + "_h"] = e
        c = rig.pose.bones["leg_%s_foot" % k].constraints.new("COPY_ROTATION"); c.target = e
    S = lambda t, n, ph=0.: math.sin(TAU * (n * t + ph)); r = random.Random(7); P = {n: r.random() for n, *_ in bones()}
    bum = lambda t, a, w: math.exp(-(((t - a + .5) % 1 - .5) / w) ** 2)
    for k in range(0, N + 1):
        t = k / N; tho = S(t, 2); giat = bum(t, .62, .012) - .7 * bum(t, .655, .014) + .35 * bum(t, .69, .02)
        D.dat(k, "body", (1.1 * S(t, 2, .08), .7 * S(t, 1, .2), .8 * S(t, 1)), (.018 * S(t, 1, .1), .012 * S(t, 1, .4), -.022 + .026 * tho))
        D.dat(k, "shell", (.4 * S(t, 2, -.06), .5 * S(t, 1, .1), 0)); D.dat(k, "belly", (1.2 * S(t, 2, .2), 1.5 * S(t, 1, .3), 0), (0, 0, -.018 * S(t, 2, .05)))
        D.dat(k, "neck", (1.0 * S(t, 2, -.1), 2.0 * S(t, 1, .55), 3.0 * S(t, 1, .15)))
        D.dat(k, "head", (2.5 * S(t, 2, -.18) - 3 * giat, 4 * S(t, 1, .45) + 11 * giat, 5 * S(t, 1, .05) + 7 * giat))
        ngap = bum(t, .60, .030); D.dat(k, "jaw", (-3 + 4.5 * S(t, 2, -.12) + 1.2 * S(t, 9, .3) - 9 * ngap + 8 * bum(t, .665, .045), 0, 1.5 * S(t, 1, .3) + 2.5 * giat))          # ham ha ngap theo nhip tho, dop mot cai roi gao (goc duong = ha to them)
        for a, b in (("arm_r1", 1.), ("arm_r2", .9), ("arm_l1", .45), ("arm_l2", .8)):
            f = P[a + "_upper"]; D.dat(k, a + "_upper", (1.8 * b * S(t, 2, f), 1.6 * b * S(t, 1, f), 1.5 * b * S(t, 1, f + .3))); D.dat(k, a + "_lower", (2.2 * b * S(t, 2, f - .1), 1.5 * b * S(t, 1, f - .1), 2. * b * S(t, 1, f + .2)))
            D.dat(k, a + "_hand", (3 * b * S(t, 2, f - .2), 2.5 * b * S(t, 1, f - .2), 1.5 * b * S(t, 2, f + .1)))
        for a in ("f1", "c1", "c2", "c3", "c4"):
            f, g = P["arm_%s_upper" % a], 1.2 if a[0] == "c" else .8
            for i, n in enumerate(("upper", "lower", "hand")): D.dat(k, "arm_%s_%s" % (a, n), ((2.2 + i * 1.6) * g * S(t, 1 + (i > 0), f - .09 * i), (1.8 + i * 1.3) * g * S(t, 2, f + .3 - .09 * i), (2 * i) * S(t, 1, f)))
        for i in range(1, 5): D.dat(k, "tail_%02d" % i, ((1.5 + i) * S(t, 2, -.07 * i), (1 + i * .8) * S(t, 1, .2 - .07 * i), (2.5 + 1.8 * i) * S(t, 1, -.08 * i)))
        for n in P:
            if n.startswith(("cloth", "rag")): f = P[n] if n[0] == "r" else P[n[:-3] + "_01"] - .1 * int(n[-2:]); D.dat(k, n, (3.2 * S(t, 2, f) + 1.8 * S(t, 5, f * 3), 2.6 * S(t, 3, f + .2) + 2.2 * S(t, 1, f), 0))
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
        s.frame_set(k); W[k] = {b.name: np.array(b.head) for b in rig.pose.bones}
    truot = max(np.linalg.norm(W[k]["leg_%s_foot" % l] - np.array(LEG[l][3])) for k in W for l in LEG); lap = max(np.linalg.norm(W[0][n] - W[N][n]) for n in W[0]); b = [W[k]["body"][2] for k in W]
    print("KIEM chan truot toi da %.1f mm, lech diem noi vong lap %.2f mm, than nang ha %.1f cm" % (truot * 1000, lap * 1000, (max(b) - min(b)) * 100)); s.frame_set(0)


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
    """Xuat dung nhung gi dang co trong boss_1_quai_giap.blend (da sua tay), khong dung lai va khong luu de len file do."""
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, TEN + ".blend")); s = bpy.context.scene; rig = s.objects["Armature"]
    if bpy.context.mode != "OBJECT": bpy.ops.object.mode_set(mode="OBJECT")
    objs = [o for o in s.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)]; bo = [o.name for o in s.objects if o.type == "MESH" and o not in objs]
    for o in [rig] + objs: o.hide_set(False); o.hide_select = False
    s.frame_set(0); xuat(rig, objs, TEN); print("TONG", len(objs), "vat", sum(tris(o) for o in objs), "tam giac", "| bo qua vi chua gan xuong: %s" % bo if bo else "")


def main():
    s = reset(); objs = []
    if THU:
        for g in ghost():
            n = g.name[2:]; m = {"shell": "shell", "body": "body", "head": "head", "shield": "shield"}.get(n) or (n if n in BONE else "weapon_r1" if not any(o.name.startswith("g_sword") for o in objs) else "weapon_r2" if sum(o.name.startswith("g_sword") for o in objs) == 1 else "weapon_l2")
            rigid(g, m); g.data.uv_layers.new(name="UVMap") if not g.data.uv_layers else None; objs.append(g)
    else:
        for b in BO:
            q = load_part(b); objs += q; print("BO", b, len(q), "vat", sum(tris(o) for o in q), "tam giac")
    rig = khung_xuong(); gan(rig, objs); dung_tho(rig); kiem(rig)
    if CHUP:
        s.frame_set(0)
        for v in ("the", "front", "side", "rear", "tq", "tq2", "tqr", "top"): shoot("boss_" + v, v, 900)
    if not THU:
        for o in [o for o in s.objects if o.type in ("LIGHT", "CAMERA") and o.name.startswith("_")]: o.hide_viewport = False
        if not s.world: 
            from bo_dung import _light; _light()
        s.frame_set(0); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, TEN + ".blend"), compress=True, relative_remap=True)
    if objs: xuat(rig, objs, os.path.join(tempfile.gettempdir(), "boss_thu") if THU else TEN)
    print("TONG", sum(tris(o) for o in objs), "tam giac,", len({m.name for o in objs for m in o.data.materials}), "vat lieu, %.0fs" % (time.time() - T0))


xuat_tay() if "--xuat" in sys.argv else main()
