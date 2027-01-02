"""Bo dong tac dung chung cho moi nhan vat: chi bo xuong Manny cua Unreal, khong giap, khong ao choang.
Chay:  python chay.py xuat_chung.py                       -> ../dong_tac_chung/dong_tac_chung.blend (nguoi mau tron + moi dong tac)
       python chay.py xuat_chung.py --fbx [TayKhong_Di ...] -> ../dong_tac_chung/fbx/<ten>.fbx (khong ghi ten nao = tat ca), nhap thang vao Unreal voi skeleton SK_Mannequin
       --ra <thu muc>: ghi vao thu muc khac."""
from bo_dung import *
import lap_rap as L, nguoi_mau as N
BO = {d["ten"] for d in MANNY}; THEM_VK = {"sword_r", "shield_l"}          # kiem, khien: xuong rieng de nguoi mau cam vu khi, khong co trong FBX
A_ = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
RA = A_[A_.index("--ra") + 1] if "--ra" in A_ else os.path.normpath(os.path.join(HERE, "..", "dong_tac_chung"))


DUNG = ("DungTho", "ChienDau", "VeDungTho", "GioKhienDung")


def xuong_chung(giu):
    o = khung_xuong(); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT")
    for b in [b for b in o.data.edit_bones if b.name not in giu]: o.data.edit_bones.remove(b)
    bpy.ops.object.mode_set(mode="OBJECT"); return o


def dong_tac(rig, giu, ten=None):
    """Ghi moi dong tac (hoac cac ten trong `ten`) len bo xuong chung. giu = None: ghi du moi xuong."""
    goc = L.dong_tac; bo = giu and giu - {"upperarm_twist_01_r"}          # xuong xoan vai phai chi de giu giap cua Hoang Hiep
    if ten is None: L.dong_tac = lambda *a, **k: goc(*a, **{**k, "xuong": bo}); K = L.cac_dong_tac(rig); L.dong_tac = goc; return K
    import don_danh as DD
    for t in ten:
        if t in DUNG: goc(rig, t, L.dung(t), xuong=bo); continue
        q = DD.don_da_tinh(t); goc(rig, t, [DD.doi(G, g) for G, g in zip(q["G"], q["goc"])], q["goc"], xuong=bo); L.NHIP[t] = q["n"]


def xuat_fbx(ten, giu=BO, d=None):
    """Moi dong tac mot FBX, don vi cm, chi co xuong. giu = None: du xuong ao choang, vat ao, vu khi (xem xuat_unreal.py)."""
    import don_danh as DD
    reset(); s = bpy.context.scene; s.render.fps = L.FPS; rig = xuong_chung(giu) if giu else khung_xuong(); ten = ten or [*DUNG, *DD.DON]; dong_tac(rig, giu, ten); rig.animation_data_create(); rig.data.transform(Matrix.Scale(100, 4)); s.unit_settings.scale_length = .01; d = d or os.path.join(RA, "fbx"); os.makedirs(d, exist_ok=True)
    for t in ten:
        a = bpy.data.actions[t]
        for f in a.layers[0].strips[0].channelbags[0].fcurves:
            if f.data_path.endswith("location"):
                for q in f.keyframe_points: q.co.y *= 100
                f.update()
        L.chon(rig, t); s.frame_start, s.frame_end = 0, L.NHIP[t]; rig.select_set(True); bpy.context.view_layer.objects.active = rig
        bpy.ops.export_scene.fbx(filepath=os.path.join(d, t + ".fbx"), use_selection=True, object_types={"ARMATURE"}, add_leaf_bones=False, use_armature_deform_only=False, bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0, bake_anim_step=1)
    print("FBX", len(ten), "dong tac ->", d)


MON_ROI = {"_Giao_": ("giao", "SM_GIAO", "giao_r"), "_Katana_": ("katana", "SM_KATANA", "katana_r")}          # dong tac co chu nay trong ten -> (thu muc trong vu_khi/, vat, xuong them cho no)
def cam_mon(rig):
    """Nguoi mau cam giao, katana hai tay trong cac dong tac cua mon do: moi mon mot xuong rieng nam trung sword_r (khong thu nho theo no); dong tac nao thi chi mon cua no giu co that, cac mon khac (ca kiem khien) thu nho lai."""
    from bpy_extras import anim_utils
    co = {}
    for dau, (muc, ten, xuong) in MON_ROI.items():
        p = os.path.normpath(os.path.join(HERE, "..", "..", "vu_khi", muc, "parts", muc + ".blend"))
        if not os.path.exists(p): print("khong co", p, "-> nguoi mau khong cam", muc); continue
        with bpy.data.libraries.load(p) as (a, b): b.objects = [ten]
        o = b.objects[0]; bpy.context.scene.collection.objects.link(o); o.name = "NM_" + muc; o.vertex_groups["sword_r"].name = xuong; o.data.materials.clear(); o.data.materials.append(bpy.data.objects["NM_kiem"].data.materials[0]); [o.modifiers.remove(m) for m in list(o.modifiers)]; o.parent = rig; o.modifiers.new("Armature", "ARMATURE").object = rig
        bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode="EDIT"); E = rig.data.edit_bones; c = E["sword_r"]; x = E.new(xuong); x.head, x.tail, x.roll, x.parent, x.inherit_scale = c.head, c.tail, c.roll, c, "NONE"; bpy.ops.object.mode_set(mode="OBJECT"); co[dau] = xuong
    for a in bpy.data.actions:
        g = any(d in a.name for d in co); C = anim_utils.action_ensure_channelbag_for_slot(a, a.slots[0])
        for q in (q for q in C.fcurves if g and q.data_path in ('pose.bones["sword_r"].scale', 'pose.bones["shield_l"].scale')):
            for k in q.keyframe_points: k.co.y = .001
            q.update()
        for d, x in co.items():
            for i in range(3): C.fcurves.new('pose.bones["%s"].scale' % x, index=i, group_name=x).keyframe_points.insert(0, 1. if d in a.name else .001)


def thu_vien():
    """File .blend: nguoi mau tron mang moi dong tac; TrinhDien noi tat ca lai de xem."""
    reset(); O = N.nguoi_mau(); giu = BO | THEM_VK; rig = xuong_chung(giu); s = bpy.context.scene
    for o in O: o.parent = rig; m = o.modifiers.new("Armature", "ARMATURE"); m.object = rig
    dong_tac(rig, giu); cam_mon(rig); s.frame_set(0); os.makedirs(RA, exist_ok=True); p = os.path.join(RA, "dong_tac_chung.blend"); rig.show_in_front = False; rig.hide_set(False)
    from bo_dung import _light
    _light(); bpy.ops.wm.save_as_mainfile(filepath=p, compress=True); print("THU VIEN", p, os.path.getsize(p) // 1024, "KB,", len(bpy.data.actions), "dong tac")


if __name__ == "__main__": xuat_fbx([x for i, x in enumerate(A_) if x[:2] != "--" and (i == 0 or A_[i - 1] != "--ra")]) if "--fbx" in A_ else thu_vien()
