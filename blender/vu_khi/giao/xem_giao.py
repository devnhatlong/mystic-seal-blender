"""Anh thu giao tren nguoi:  python chay.py xem_giao.py tay|lung|lung_nguoi [--khong_khien]   -> anh/_<che do>_*.png
tay: nguoi mac dinh cam giao nhu cam kiem (TN_DungTho) de xem long ban tay om can; lung: samurai deo giao (TN_TayKhong_DungTho); lung_nguoi: nguoi mac dinh deo giao."""
from giao import *
import don_danh as DD
CHE = next((a for a in AR if a in ("tay", "lung", "lung_nguoi")), "tay"); SAMU, NGUOI = os.path.join(NV, "samurai"), os.path.join(NV, "nguoi_mac_dinh")
CHE_DA = ("MB_da_than", "MB_da_canh_tay", "MB_da_cang_tay", "MB_da_hong", "MB_da_dui", "MB_da_cang_chan", "MB_da_ban_chan", "MB_kho")
def napt(d, p):
    O = nap(d, p)
    for i in {n.image for o in O for m in o.data.materials if m and m.node_tree for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}:
        q = os.path.join(d, "tex", os.path.basename(i.filepath.replace("\\", "/")))
        if os.path.exists(q): i.filepath = q
    return O
reset(); g = napt(HERE, "giao")[0]; T = napt(NGUOI, "than") + (napt(NGUOI, "toc") if CHE != "lung" else []); S = [o for k in ("mu", "khan", "giap", "sode", "vat", "vu_khi", "tay", "chan") for o in napt(SAMU, k)] if CHE == "lung" else []
if CHE == "lung":
    for o in T: b = {i for i, m in enumerate(o.data.materials) if m and m.name.split(".")[0] in CHE_DA}; m = bmesh.new(); m.from_mesh(o.data); bmesh.ops.delete(m, geom=[f for f in m.faces if f.material_index in b], context="FACES"); m.to_mesh(o.data); m.free()
rig = khung_xuong(); rig.hide_render = True; cung = {"SM_KATANA": ("kiem", "sword_r"), "SM_KHIEN_TRON": ("khien", "shield_l")}; J = json.load(open(os.path.join(SAMU, "fbx", "cho_deo.json"))); F = np.diag([1., -1, 1, 1]); B = lambda b: np.array(rig.data.bones[b].matrix_local); X = lambda b: np.array(rig.pose.bones[b].matrix)
for o in T + S:
    [o.modifiers.remove(m) for m in list(o.modifiers)]
    if not o.name.startswith(tuple(cung)): m = o.modifiers.new("A", "ARMATURE"); m.object = rig; o.parent = rig
[g.modifiers.remove(m) for m in list(g.modifiers)]
def chup_(ten, f, CANH):
    G = DD.don_da_tinh(ten)["G"]; G = G[f % len(G)]; dat_the(rig, G); bpy.context.view_layer.update()
    for o in S:
        k = next((v for t, v in cung.items() if o.name.startswith(t)), None)
        if k: j = J[k[0]]; M = np.eye(4); M[:3, :3] = np.array(j["truc"]).T; M[:3, 3] = np.array(j["cho"]) / 100; o.matrix_world = Matrix((X(j["xuong"]) @ F @ M @ F @ np.linalg.inv(B(k[1]))).tolist()); o.hide_render = k[0] == "khien" and "--khong_khien" in AR
    g.matrix_world = Matrix((X("sword_r") @ np.linalg.inv(B("sword_r")) if CHE == "tay" else X(DEO["xuong"]) @ np.linalg.inv(B(DEO["xuong"])) @ dat_lung() @ np.linalg.inv(dat_tay())).tolist()); nen_xem(); s = bpy.context.scene; s.render.image_settings.file_format = "PNG"; h = G["hand_r"][1]
    for n, (c, d, w, px, py) in CANH.items(): may_anh(h + np.array(c) if n[0] == "t" else c, d, w, px, py); s.render.filepath = os.path.join(ANH, "_%s_%s.png" % (CHE, n)); bpy.ops.render.render(write_still=True)
if CHE == "tay": chup_("TN_DungTho", 0, dict(a_truoc=((0, -.2, .95), (0, -1, .05), 2.5, 800, 1000), b_ngang=((0, -.2, .95), (-1, 0, .05), 2.7, 1000, 1000), t_1=((0, -.03, -.06), (-1, -.5, .3), .30, 800, 800), t_2=((0, -.03, -.06), (.9, -.6, .2), .30, 800, 800), t_3=((0, -.03, -.06), (-.2, -1, .5), .30, 800, 800)))
else: chup_("TN_TayKhong_DungTho", 0, dict(a_truoc=((0, .1, 1.15), (0, -1, .06), 2.5, 800, 1000), b_sau=((0, .1, 1.15), (0, 1, .1), 2.5, 800, 1000), c_phai=((0, .1, 1.15), (-1, 0, .05), 2.5, 800, 1000), d_trai=((0, .1, 1.15), (1, 0, .05), 2.5, 800, 1000), e_cheo=((0, .1, 1.15), (-.7, 1, .35), 2.5, 800, 1000)))
print("XONG")
