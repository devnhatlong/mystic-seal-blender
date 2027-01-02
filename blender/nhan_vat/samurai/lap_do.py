"""Rap nguoi mac dinh va samurai (= nguoi mac dinh + do mac) tu parts/, luu file Blender va xuat cho Unreal.
  python chay.py lap_do.py                -> ../nguoi_mac_dinh/nguoi_mac_dinh.blend, samurai.blend: mo hinh + bo dang TN_ (nhan Space de xem)
  python chay.py lap_do.py --xuat         -> ../nguoi_mac_dinh/fbx/{nguoi,toc}.fbx, fbx/{mu,giap,tay,chan}.fbx (mo hinh theo xuong), fbx/{kiem,khien}.fbx (mo hinh cung), vat_lieu.json, cho_deo.json
  them `nguoi` hoac `samurai` de chi lam mot ben.
Nguoi mac dinh cam them cay giao va katana hai tay (../../vu_khi) de xem hai bo dong tac do; chung khong xuat cung nhan vat, vu khi la mon roi.
Nhan vat moi: chep thu muc samurai/, doi cac bo phan trong bo_phan/, sua MON, VU_KHI, DA_CHE o day."""
from bo_dung import *
from bo_dung import _light
import json
A_ = [a for a in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])]; BEN = [a for a in A_ if a in ("nguoi", "samurai")] or ["nguoi", "samurai"]; NGUOI = os.path.normpath(os.path.join(HERE, "..", "nguoi_mac_dinh")); VK = os.path.normpath(os.path.join(HERE, "..", "..", "vu_khi"))
MON = {"mu": ("mu", "khan"), "giap": ("giap", "sode", "vat", "vu_khi"), "tay": ("tay",), "chan": ("chan",)}          # mon do (mot mo hinh trong Unreal) gom cac bo phan nao
VU_KHI = {"SM_KATANA": ("kiem", "sword_r"), "SM_KHIEN_TRON": ("khien", "shield_l")}          # vat bat dau bang ten nay: khong thuoc mon nao, xuat rieng, gan vao xuong cam no
DA_CHE = ("MB_da_than", "MB_da_canh_tay", "MB_da_cang_tay", "MB_da_hong", "MB_da_dui", "MB_da_cang_chan", "MB_da_ban_chan", "MB_kho")          # phan da bi do che kin: bo di de khong loi qua do
VAI = {"toc", "may", "mi", "khan"}          # anh co phan trong suot (alpha)


def nap(thu_muc, part):
    p = os.path.join(thu_muc, "parts", part + ".blend"); assert os.path.exists(p), p
    with bpy.data.libraries.load(p) as (a, b): b.objects = a.objects
    for o in b.objects: bpy.context.scene.collection.objects.link(o)
    for i in {n.image for o in b.objects if o.type == "MESH" for m in o.data.materials if m and m.node_tree for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}:          # anh luon lay trong tex/ canh parts/, du file bo phan duoc nuong o thu muc khac
        q = os.path.join(thu_muc, "tex", os.path.basename(i.filepath.replace("\\", "/")))
        if os.path.exists(q): i.filepath = q
    return [o for o in b.objects if o.type == "MESH"]


def gan(rig, objs):
    for o in objs:
        o.parent = rig; [o.modifiers.remove(m) for m in list(o.modifiers)]; m = o.modifiers.new("Armature", "ARMATURE"); m.object = rig


def anh_cua(m):
    """Ten bo anh (x trong x_BC.png) cua mot vat lieu."""
    T = [n.image for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]; b = [os.path.basename(bpy.path.abspath(i.filepath)).rsplit("_", 1) for i in T]; b = {x[0] for x in b if x[1][:2] == "BC"}; assert len(b) == 1, (m.name, [i.filepath for i in T]); return b.pop()


def co_alpha(m): b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"); return b.inputs["Alpha"].is_linked


def tach_vu_khi(objs): W = {t: [o for o in objs if o.name.startswith(t)] for t in VU_KHI}; return W, [o for o in objs if not any(o in q for q in W.values())]


def bo_da(o):
    """Bo cac mat thuoc phan da bi che."""
    b = {i for i, m in enumerate(o.data.materials) if m and m.name.split(".")[0] in DA_CHE}; m = bmesh.new(); m.from_mesh(o.data); bmesh.ops.delete(m, geom=[f for f in m.faces if f.material_index in b], context="FACES"); m.to_mesh(o.data); m.free()


# ------------------------------------------------------------------ xuat cho Unreal
def fbx(p, objs, rig=None):
    s = bpy.context.scene; s.unit_settings.scale_length = .01
    for q in s.objects: q.select_set(q == rig or q in objs)
    bpy.context.view_layer.objects.active = rig or objs[0]
    bpy.ops.export_scene.fbx(filepath=p, use_selection=True, object_types={"ARMATURE", "MESH"}, mesh_smooth_type="FACE", use_tspace=False, add_leaf_bones=False, use_armature_deform_only=False, bake_anim=False, path_mode="STRIP"); print("FBX", os.path.basename(p), os.path.getsize(p) // 1024, "KB,", sum(tris(o) for o in objs), "tam giac")


def xuat_bo(thu_muc, nhom, cung):
    """nhom: ten tep -> cac vat theo xuong; cung: ten tep -> (cac vat, xuong cam)."""
    ra = os.path.join(thu_muc, "fbx"); os.makedirs(ra, exist_ok=True); J = {}; s = bpy.context.scene
    for o in {*[o for q in nhom.values() for o in q], *[o for q, _ in cung.values() for o in q]}:
        for m in o.data.materials: t = m.name.split(".")[0]; a = anh_cua(m); J[t[3:] if t[:3] == "MB_" else t] = dict(anh=a, loai="vai" if co_alpha(m) else "kin" if thu_muc == NGUOI else "hai_mat")
    json.dump(J, open(os.path.join(ra, "vat_lieu.json"), "w"), indent=1); print("VAT LIEU", J); rig = khung_xuong()
    for t, (objs, xuong) in cung.items():          # dinh tinh theo truc xuong cam no, nen trong Unreal gan vao xuong do la khop ngay
        K = Matrix.Scale(100, 4) @ rig.data.bones[xuong].matrix_local.inverted(); C = []
        for o in objs: q = bpy.data.objects.new(t, o.data.copy()); s.collection.objects.link(q); q.data.transform(K @ o.matrix_world); C.append(q)
        fbx(os.path.join(ra, t + ".fbx"), C); [bpy.data.objects.remove(q) for q in C]
    T = [o for q in nhom.values() for o in q]; gan(rig, T); phong_to(rig, T, 100)
    for t, objs in nhom.items(): fbx(os.path.join(ra, t + ".fbx"), objs, rig)


def he3(u, n): u = don(np.asarray(u, float)); n = np.asarray(n, float); n = don(n - u * (n @ u)); return np.stack([u, n, np.cross(u, n)], 1)
def m4(R, t): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = t; return M


def cho_deo(rig, W, D, lung=dict(cho=(.0, 1.22), nghieng=0., nga=.10, ho=.006, lun=6, xuong="spine_04")):
    """Cat vu khi: katana nam trong vo, khien ap sau lung -> fbx/cho_deo.json (cm, truc Unreal), tinh tu xuong mang no (scabbard, lung["xuong"]: spine_04 di theo lung giap, spine_05 gap hon nen khien bi ho khi ngoi).
    Ap bang mat go; tay cam o giua khien lun vao giap lung, khong ai thay. lun = phan tram dien tich duoc lun (no day sau lung)."""
    B = {b: np.array(rig.data.bones[b].matrix_local) for b in ("sword_r", "shield_l", "scabbard", lung["xuong"])}; SY = SAM["saya"]
    f = SY["dai"] * 4 * KATANA["cong"] / KATANA["luoi"] ** 2 - .0125; e = don(V(0, 0, 1) - SY["huong"] * SY["huong"][2])          # vo cong deu quanh truc cua no con luoi cong dan ve phia song: nghieng kiem f radian thi hai duong cong trung nhau
    R = he3(SY["huong"] * math.cos(f) + e * math.sin(f), e) @ he3(KIEM["huong"], KATANA["canh"]).T; K = m4(R, SY["mieng"] - R @ (KIEM["tam"] + KIEM["huong"] * (KATANA["tsuba"] + .004)))          # song song vo, luoi ben ngua len troi, tsuba cham mieng vo
    X = np.concatenate([np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in D["giap"] if o.name not in ("SAM_saya", "SAM_sode")]); X = X[(X[:, 1] > 0) & (abs(X[:, 0]) < .3) & (X[:, 2] > .8)]
    a = math.radians(lung["nghieng"]); u, n = V(math.sin(a), lung["nga"], math.cos(a)), V(0, 1, -lung["nga"]); R = he3(u, n) @ he3(KHIEN["u"], KHIEN["n"]).T; S = m4(R, V(lung["cho"][0], 0, lung["cho"][1]) - R @ KHIEN["c"]); P = np.concatenate([np.array([v.co for v in o.data.vertices]) for o in W["SM_KHIEN_TRON"]]); P = P[(P - KHIEN["c"]) @ don(KHIEN["n"]) > -.045] @ S[:3, :3].T + S[:3, 3]; Y = {}
    o_ = lambda q: map(tuple, np.round(q[:, [0, 2]] / .02).astype(int)); g = {}
    for k, y in zip(o_(X), X[:, 1]): g[k] = max(g.get(k, -9), y)
    for k, y in zip(o_(P), P[:, 1]): Y[k] = min(Y.get(k, 9), y)
    x = float(np.percentile([g[k] - Y[k] for k in Y if k in g], 100 - lung["lun"])) + lung["ho"]; S[1, 3] += x; h = [Y[k] + x - g[k] for k in Y if k in g]; print("KHIEN sau lung: day ra %.3f m, ho voi giap %.3f..%.3f, giua %.3f" % (x, min(h), max(h), float(np.median(h))))
    F = np.diag([1., -1, 1, 1]); J = {}
    for t, M, cha, b in (("kiem", K, "scabbard", "sword_r"), ("khien", S, lung["xuong"], "shield_l")): T = F @ np.linalg.inv(B[cha]) @ M @ B[b] @ F; J[t] = dict(xuong=cha, cho=[round(float(q) * 100, 3) for q in T[:3, 3]], truc=[[round(float(q), 6) for q in T[:3, i]] for i in range(3)])
    os.makedirs(os.path.join(HERE, "fbx"), exist_ok=True); json.dump(J, open(os.path.join(HERE, "fbx", "cho_deo.json"), "w"), indent=1); print("CHO DEO", J); return K, S


# ------------------------------------------------------------------ file Blender de xem
CANH_KIEM = [("dung tho", ["TN_DungTho"]), ("di bo", ["TN_Di"] * 4), ("chay", ["TN_Chay"] * 4), ("gio khien, do, ha khien", ["TN_GioKhien", "TN_DoKhien", "TN_HaKhien"]), ("di trong the thu", ["TN_DiToi", "TN_DiToi"]), ("lui trong the thu", ["TN_DiLui", "TN_DiLui"]), ("ngoi xuong, ngoi, dung day", ["TN_NgoiXuong", "TN_Ngoi", "TN_DungDay"]), ("di rinh", ["TN_NgoiDi"] * 4), ("nhay", ["TN_NhayLen", "TN_TiepDat"]), ("chem nhe", ["TN_DanhNhe1"]), ("trong kich", ["TN_DanhManh"]), ("lan ne", ["TN_LanNe"])]
CANH_KHONG = [("dung tho", ["TN_TayKhong_DungTho"]), ("di bo", ["TN_TayKhong_Di"] * 4), ("chay", ["TN_TayKhong_Chay"] * 4), ("ngoi xuong, ngoi, dung day", ["TN_TayKhong_NgoiXuong", "TN_TayKhong_Ngoi", "TN_TayKhong_DungDay"]), ("di rinh", ["TN_TayKhong_NgoiDi"] * 4), ("the thu", ["TN_TayKhong_ChienDau"]), ("chuoi 5 don", ["TN_TayKhong_Da"]), ("dam manh", ["TN_TayKhong_DamManh"]), ("dam tu luc", ["TN_TayKhong_DamTuLuc"]), ("dam khi chay", ["TN_TayKhong_DamChay"]), ("lan roi dam", ["TN_TayKhong_DamLan"]), ("nhay dam", ["TN_TayKhong_NhayDam"]), ("ha tay, dung tho", ["TN_TayKhong_VeDungTho", "TN_TayKhong_DungTho"])]

G_ = lambda *a: ["TN_Giao_" + x if isinstance(x, str) else x for x in a]
CANH_GIAO = [("giao: dung tho", G_("DungTho")), ("giao: di bo", G_(*["Di"] * 4)), ("giao: chay", G_(*["Chay"] * 4)), ("giao: chay nhanh", G_(*["ChayNhanh"] * 5)), ("giao: the chien dau", G_("ChienDau")), ("giao: gio do, do, ha do", G_("GioDo", "Do", "HaDo")), ("giao: di trong the do", G_("DiToi", "DiToi")), ("giao: ngoi xuong, ngoi, dung day", G_("NgoiXuong", "Ngoi", "DungDay")), ("giao: di rinh", G_(*["NgoiDi"] * 4)), ("giao: nhay", G_("NhayLen", "TiepDat")),
             ("giao: chuoi 4 don", G_("Don4")), ("giao: dam manh", G_("DonManh")), ("giao: dam tu luc", G_("DonTuLuc")), ("giao: dam khi chay", G_("DonChay")), ("giao: lan roi dam", G_("DonLan")), ("giao: nhay dam", G_("DonNhay")), ("giao: gat don", G_("Gat")), ("giao: huc can", G_("Huc")), ("giao: lan ne", G_("LanNe")), ("giao: nhay lui", G_("NhayLui")), ("giao: ve dung tho", G_("VeDungTho", "DungTho"))]

CANH_KATANA = [("katana: " + t, ["TN_Katana_" + x for x in M]) for t, M in (("dung tho", ["DungTho"]), ("di bo", ["Di"] * 4), ("chay", ["Chay"] * 4), ("chay nhanh", ["ChayNhanh"] * 5), ("the chien dau", ["ChienDau"]), ("gio do, do, ha do", ["GioDo", "Do", "HaDo"]), ("di trong the do", ["DiToi", "DiToi"]), ("ngoi xuong, ngoi, dung day", ["NgoiXuong", "Ngoi", "DungDay"]), ("di rinh", ["NgoiDi"] * 4), ("nhay", ["NhayLen", "TiepDat"]),
               ("chuoi 4 don", ["Don4"]), ("chem manh", ["DonManh"]), ("chem tu luc", ["DonTuLuc"]), ("chem khi chay", ["DonChay"]), ("lan roi dam", ["DonLan"]), ("nhay chem", ["DonNhay"]), ("gat don", ["Gat"]), ("huc can", ["Huc"]), ("lan ne", ["LanNe"]), ("nhay lui", ["NhayLui"]), ("ve dung tho", ["VeDungTho", "DungTho"]))]
MON_ROI = {"SM_GIAO": ("_Giao_", "sword_r", "giao_r"), "SM_KATANA": ("_Katana_", "sword_r", "katana_r"), "SM_VO_KATANA": ("_Katana_", "scabbard", "vo_katana")}          # vat -> (hien trong dong tac co chu nay, xuong goc, xuong rieng cua no)


def mon_roi(rig, objs, canh_khung):
    """Moi vu khi roi mot xuong rieng, dong tac cua mon nao thi mon do hien, con lai thu nho (trong TrinhDien doi theo tung canh: canh_khung = [(khung dau, ten dong tac)])."""
    from bpy_extras import anim_utils
    bpy.context.view_layer.objects.active = rig; bpy.ops.object.mode_set(mode="EDIT"); E = rig.data.edit_bones
    for o in objs:
        d, goc, x = MON_ROI[o.name]; c = E[goc]; e = E.new(x); e.head, e.tail, e.roll, e.parent, e.inherit_scale = c.head, c.tail, c.roll, c, "NONE"; o.vertex_groups[goc].name = x
    bpy.ops.object.mode_set(mode="OBJECT")
    for a in bpy.data.actions:
        C = anim_utils.action_ensure_channelbag_for_slot(a, a.slots[0])
        for d, _, x in (MON_ROI[o.name] for o in objs):
            for i in range(3):
                F = C.fcurves.new('pose.bones["%s"].scale' % x, index=i, group_name=x)
                for f, t in (canh_khung if a.name == "TrinhDien" else [(0, a.name)]): F.keyframe_points.insert(f, 1. if d in t else .001).interpolation = "CONSTANT"


def luu_xem(p, rig, objs, canh, an, roi=()):
    import lap_rap as L, don_danh as DD
    s = bpy.context.scene; K = []; L.TAI_CHO |= {"TN_Di", "TN_Chay", "TN_TayKhong_Di", "TN_TayKhong_Chay", "TN_NgoiDi", "TN_TayKhong_NgoiDi", "TN_DiToi", "TN_DiLui", *(d + x for d in ("TN_Giao_", "TN_Katana_") for x in ("Di", "Chay", "ChayNhanh", "NgoiDi", "DiToi"))}; KH = []; A = []
    for t in dict.fromkeys(x for _, M in canh for x in M): q = DD.don_da_tinh(t); L.dong_tac(rig, t, [DD.doi(G, g) for G, g in zip(q["G"], q["goc"])], q["goc"], an)
    for t, M in canh: s.timeline_markers.new(t, frame=len(K)); print("CANH %-28s khung %4d" % (t, len(K))); KH.append((len(K), M[0])); q = L.noi_canh(DD, M); K += q; A += [an] * len(q)
    L.dong_tac(rig, "TrinhDien", K, an=A); mon_roi(rig, roi, KH) if roi else None; s.render.fps = L.FPS; s.frame_start, s.frame_end = 0, len(K) - 1; rig["co_dong_tac"] = 1; rig.animation_data_create(); L.chon(rig, "TrinhDien"); s.frame_set(0); rig.hide_set(True); _light(); bpy.ops.wm.save_as_mainfile(filepath=p, compress=True); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile(compress=True); print("LUU", p, os.path.getsize(p) // 1024, "KB,", sum(tris(o) for o in objs), "tam giac")


if __name__ == "__main__":
    for ben in BEN:
        reset(); T = nap(NGUOI, "than"); Q = nap(NGUOI, "toc")
        if ben == "nguoi":
            if "--xuat" in A_: xuat_bo(NGUOI, {"nguoi": T, "toc": Q}, {})
            else: V_ = nap(os.path.join(VK, "giao"), "giao") + nap(os.path.join(VK, "katana"), "katana"); rig = khung_xuong(); gan(rig, T + Q + V_); luu_xem(os.path.join(NGUOI, "nguoi_mac_dinh.blend"), rig, T + Q + V_, CANH_KHONG + CANH_GIAO + CANH_KATANA, True, V_)
            continue
        D = {m: [o for b in B for o in nap(HERE, b)] for m, B in MON.items()}; W, D["giap"] = tach_vu_khi(D["giap"])
        if "--xuat" in A_:
            for o in T + Q: bpy.data.objects.remove(o)
            bpy.context.view_layer.update(); rig = khung_xuong(); cho_deo(rig, W, D); bpy.data.objects.remove(rig); bpy.context.view_layer.update()
            xuat_bo(HERE, D, {VU_KHI[t][0]: (q, VU_KHI[t][1]) for t, q in W.items()})
        else:
            for o in T: bo_da(o)
            for o in Q: bpy.data.objects.remove(o)
            T = [o for o in T if len(o.data.polygons)]; rig = khung_xuong(); X = T + [o for q in D.values() for o in q] + [o for q in W.values() for o in q]; gan(rig, X); luu_xem(os.path.join(HERE, "samurai.blend"), rig, X, CANH_KIEM, False)
