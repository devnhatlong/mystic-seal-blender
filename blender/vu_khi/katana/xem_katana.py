"""Anh thu katana tren nguoi mac dinh:  python chay.py xem_katana.py tay|hong   -> anh/_<che do>_*.png
tay: tay phai cam kiem (TN_DungTho), vo rong ben hong trai; hong: kiem da tra vao vo (TN_TayKhong_DungTho)."""
from katana import *
import don_danh as DD
CHE = next((a for a in AR if a in ("tay", "hong")), "tay"); reset(); M = nap_mon(); T = nap(NGUOI, "than") + nap(NGUOI, "toc"); rig = khung_xuong(); rig.hide_render = True; B = lambda b: np.array(rig.data.bones[b].matrix_local); X = lambda b: np.array(rig.pose.bones[b].matrix) @ np.linalg.inv(B(b))
for o in T: [o.modifiers.remove(m) for m in list(o.modifiers)]; m = o.modifiers.new("A", "ARMATURE"); m.object = rig; o.parent = rig
for o in M.values(): o.modifiers.clear()
G = DD.don_da_tinh("TN_DungTho" if CHE == "tay" else "TN_TayKhong_DungTho")["G"][0]; dat_the(rig, G); bpy.context.view_layer.update(); M["vo"].matrix_world = Matrix(X("scabbard").tolist()); M["kiem"].matrix_world = Matrix((X("sword_r") if CHE == "tay" else X("scabbard") @ tra_kiem()).tolist()); nen_xem(); s = bpy.context.scene; s.render.image_settings.file_format = "PNG"; h = G["hand_r"][1]; v = X("scabbard"); mieng = v[:3, :3] @ SY["mieng"] + v[:3, 3]
CANH = dict(a_truoc=((0, -.1, .95), (-.35, -1, .10), 2.1, 900, 1100), b_trai=((0, 0, .95), (1, -.25, .08), 2.1, 900, 1100), **(dict(t_1=(h + V(0, -.03, -.06), (-1, -.5, .3), .42, 800, 800), t_2=(h + V(0, -.03, -.06), (.9, -.6, .2), .42, 800, 800)) if CHE == "tay" else dict(h_1=(mieng, (.9, -.7, .35), .75, 900, 900), h_2=(mieng, (-.2, -1, .25), .75, 900, 900), h_3=(mieng, (.15, -.2, 1), .75, 900, 900))))
for n, (c, d, w, px, py) in CANH.items(): may_anh(c, d, w, px, py); s.render.filepath = os.path.join(ANH, "_%s_%s.png" % (CHE, n)); bpy.ops.render.render(write_still=True)
print("XONG", CHE)
