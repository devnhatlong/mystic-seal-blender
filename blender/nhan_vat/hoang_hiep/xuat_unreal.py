"""Xuat Hoang Hiep cho Unreal: nhan vat (khong kem kiem khien), kiem, khien rieng, va moi dong tac (du xuong ao choang, vat ao, vu khi).
Chay:  python chay.py xuat_unreal.py                 -> fbx/hoang_hiep.fbx, fbx/kiem.fbx, fbx/khien.fbx, fbx/cho_deo.json (cho deo kiem trong vo, khien sau lung)
       python chay.py xuat_unreal.py --dong [Chay ...] -> fbx/dong_tac/<ten>.fbx (khong ghi ten nao = tat ca), fbx/duong_goc.json (duong di cua nhan vat khi vao, ra thang leo)
       --ra <thu muc>: ghi vao thu muc khac.
Sau do chay Scripts/nhan_vat.py ben project Unreal de nhap. Nguon: hoang_hiep.blend dang co (ke ca phan sua tay); dong tac thi tinh lai tu don/."""
from bo_dung import *
import json, lap_rap as L, xuat_chung as C
A_ = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []; RA = A_[A_.index("--ra") + 1] if "--ra" in A_ else os.path.join(HERE, "fbx")
VU_KHI = {"HH_kiem": ("kiem", "sword_r"), "HH_khien": ("khien", "shield_l")}
LUNG = dict(cho=(0., 1.19), nghieng=-16, nga=-.30, ho=-.07)          # khien deo sau lung: tam (x, z), do nghieng, ngua theo suon ao choang, khoang ho voi ao (am = an vao ao cho ap lung)


def he3(u, n): u = don(np.asarray(u, float)); n = np.asarray(n, float); n = don(n - u * (n @ u)); return np.stack([u, n, np.cross(u, n)], 1)
def m4(R, t): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M


def cho_deo(rig, O):
    """Kiem nam trong vo, khien ap sau lung: ma tran dua vat tu the goc toi cho deo, roi doi ve toa do cua xuong mang no -> cm, truc Unreal (lat Y)."""
    B = {b: np.array(rig.data.bones[b].matrix_local) for b in ("sword_r", "shield_l", "scabbard", "spine_05")}; d = don(VO_KIEM[1] - VO_KIEM[0])
    R = he3(d, V(.72, .69, 0)) @ he3(KIEM["huong"], KIEM["mat"]).T; K = m4(R, VO_KIEM[0] - d * .012 - R @ KIEM["chan_kiem"])
    # khien: dat trong the dung tho tay khong (ao choang da ru xuong), day ra sau cho toi khi ho voi ao giap `ho` m, so theo o luoi 2 cm
    L.chon(rig, "TayKhong_DungTho"); bpy.context.scene.frame_set(0); g_ = bpy.context.evaluated_depsgraph_get(); W = []
    for t, o in O.items():
        if t not in VU_KHI and t != "HH_mu_trum": q = o.evaluated_get(g_); h = q.to_mesh(); W.append(np.array([v.co for v in h.vertices])); q.to_mesh_clear()
    W = np.concatenate(W); W = W[(W[:, 1] > 0) & (abs(W[:, 0]) < .35)]; sp = np.array(rig.pose.bones["spine_05"].matrix); x0 = float(sp[0, 3])
    a = math.radians(LUNG["nghieng"]); u, n = V(math.sin(a), LUNG["nga"], math.cos(a)), V(0, 1, -LUNG["nga"]); R = he3(u, n) @ he3(KHIEN["u"], KHIEN["n"]).T; S = m4(R, V(x0 + LUNG["cho"][0], 0, LUNG["cho"][1]) - R @ KHIEN["c"]); P = np.array([v.co for v in O["HH_khien"].data.vertices]) @ S[:3, :3].T + S[:3, 3]
    o_ = lambda q: np.round(q[:, [0, 2]] / .02).astype(int); g = {}
    for k, y in zip(map(tuple, o_(W)), W[:, 1]): g[k] = max(g.get(k, -9), y)
    x = max(g[k] - y for k, y in zip(map(tuple, o_(P)), P[:, 1]) if k in g) + LUNG["ho"]; S[1, 3] += x; ho = [P[i, 1] + x - g[k] for i, k in enumerate(map(tuple, o_(P))) if k in g]; print("KHIEN sau lung: tam y %.3f, ho voi ao %.3f..%.3f m, giua %.3f" % ((S[:3, :3] @ KHIEN["c"] + S[:3, 3])[1], min(ho), max(ho), float(np.median(ho)))); S = B["spine_05"] @ np.linalg.inv(sp) @ S          # ve the goc
    F = np.diag([1., -1, 1, 1]); J = {}
    for t, M, cha, b in (("kiem", K, "scabbard", "sword_r"), ("khien", S, "spine_05", "shield_l")): T = F @ np.linalg.inv(B[cha]) @ M @ B[b] @ F; J[t] = dict(xuong=cha, cho=[round(float(x) * 100, 3) for x in T[:3, 3]], truc=[[round(float(x), 6) for x in T[:3, i]] for i in range(3)])
    json.dump(J, open(os.path.join(RA, "cho_deo.json"), "w"), indent=1); print("CHO DEO", J)


def nguoi():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, "hoang_hiep.blend")); s = bpy.context.scene; rig = s.objects["root"]; os.makedirs(RA, exist_ok=True)
    if bpy.context.mode != "OBJECT": bpy.ops.object.mode_set(mode="OBJECT")
    O = {o.name: o for o in s.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)}
    for o in [rig, *O.values()]: o.hide_viewport = False; o.hide_set(False); o.hide_select = False
    cho_deo(rig, O)
    for t, (ten, xuong) in VU_KHI.items():          # vu khi: dinh tinh theo truc xuong cam no, nen trong Unreal gan vao xuong do la khop ngay
        d = O[t].data.copy(); q = bpy.data.objects.new(ten, d); s.collection.objects.link(q); q.data.transform(Matrix.Scale(100, 4) @ rig.data.bones[xuong].matrix_local.inverted()); u = s.unit_settings.scale_length; s.unit_settings.scale_length = .01
        for x in s.objects: x.select_set(x == q)
        bpy.context.view_layer.objects.active = q; bpy.ops.export_scene.fbx(filepath=os.path.join(RA, ten + ".fbx"), use_selection=True, object_types={"MESH"}, mesh_smooth_type="FACE", add_leaf_bones=False, bake_anim=False, path_mode="STRIP"); s.unit_settings.scale_length = u; bpy.data.objects.remove(q)
    N = [o for t, o in O.items() if t not in VU_KHI and t != "HH_mu_trum"]; L.NHIP.setdefault("DungTho", 180); s.frame_set(0); L.xuat(rig, N, os.path.join(RA, "hoang_hiep.fbx")); print("TONG", len(N), "vat", sum(tris(o) for o in N), "tam giac")


def nhay_chem_khong(ten="NhayChem"):
    """NhayChem danh cho luc DANG o tren khong: bo phan bay cua hong, vi trong game do cao do khoi va cham lo. Dung tu khung 20, cham dat o khung 36."""
    import don_danh as DD, runpy
    q = DD.don_da_tinh(ten); e = runpy.run_path(os.path.join(HERE, "don", "nhay_chem_tk.py")); h = lambda f: max(0., e["DINH"] - e["G"] / 2 * (f - e["FD"]) ** 2 - (e["Z0"] + (e["ZD"] - e["Z0"]) * (f - e["F0"]) / (e["F1"] - e["F0"]))) if e["F0"] < f < e["F1"] else 0.
    return dict(q, G=[{b: (R, p - V(0, 0, h(f))) for b, (R, p, *_) in G.items()} for f, G in enumerate(q["G"])])


def dong(ten):
    import don_danh as DD
    ten = ten or [*C.DUNG, *DD.DON, "NhayChemKhong", "TN_NhayChemKhong"]; goc = DD.don_da_tinh; K = {t: nhay_chem_khong(t[:-5]) for t in ("NhayChemKhong", "TN_NhayChemKhong") if t in ten}; DD.don_da_tinh = lambda t: K.get(t) or goc(t); C.xuat_fbx(ten, None, os.path.join(RA, "dong_tac")); duong_goc(); luoi_bac(); hai_tay()


def luoi_bac():
    """Dong tac cau thang: giua mat bac dau tien cach goc nhan vat bao xa luc bat dau, va mot vong di duoc bao xa (cm). Game dua vao do de canh cho chan roi dung giua bac."""
    import don_danh as DD
    J = {t: dict(giua=round(D["bac"]["moc"] * 100, 2), vong=round(float(-DD.v3(DD.dich_goc(D))[1]) * 100, 2)) for t, D in ((t, DD.DON[t]) for t in DD.DON) if D.get("bac")}; json.dump(J, open(os.path.join(RA, "luoi_bac.json"), "w")); print("LUOI BAC", J)


def hai_tay():
    """Vu khi hai tay: [giay, 0..1] = tay trai dang nam tren can bao nhieu phan, moi khung mot moc. Game dua vao do de khoa tay trai dung tren can (nhan vat vai rong, tay ngan hon van nam dung)."""
    import don_danh as DD
    J = {t: [[round(f / 30, 4), round(float(DD.cong(D["bam_l"], f)[0]), 3)] for f in range(D["n"] + 1)] for t, D in ((t, DD.DON[t]) for t in DD.DON) if D.get("giao") or D.get("katana")}; json.dump(J, open(os.path.join(RA, "hai_tay.json"), "w")); print("HAI TAY", len(J), "dong tac")


def duong_goc():
    """Vao va ra thang leo: game tu dat nhan vat theo duong nay (khoi va cham tat), moi khung mot bo ba: ve phia truoc (cm), con phai quay phai bao nhieu do nua, len cao (cm)."""
    import don_danh as DD
    J = {t: [[round(float(-g[1]) * 100, 2), round(float(DD.cong(DD.DON[t]["quay"], f)[0]), 2) if DD.DON[t].get("quay") else 0., round(float(g[2]) * 100, 2)] for f, g in enumerate(map(DD.v3, DD.don_da_tinh(t)["goc"]))] for t in ("Thang_Bam", "Thang_Roi", "Thang_LenDinh", "Thang_XuongDinh") if t in DD.DON.f}; json.dump(J, open(os.path.join(RA, "duong_goc.json"), "w")); print("DUONG GOC", {t: (len(q) - 1, q[-1]) for t, q in J.items()})


if __name__ == "__main__": dong([x for i, x in enumerate(A_) if x[:2] != "--" and (i == 0 or A_[i - 1] != "--ra")]) if "--dong" in A_ else nguoi()
