"""Ghep cac bo phan (parts/*.blend) thanh nhan vat Hoang Hiep: khung xuong Manny, dong tac, luu hoang_hiep.blend.
Chay:  python chay.py lap_rap.py [--thu: dung khoi tho, khong luu .blend]  [--anh: chup]
--xuat [--dong DanhNhe1]: khong ghep lai, chi xuat hoang_hiep.fbx (cm, bo xuong Manny) tu file .blend dang co, ke ca phan sua tay. Chay khong co --xuat se GHI DE hoang_hiep.blend.
Thu tu dung lai: than, vat, tay, chan, dau, vu_khi (truoc sau tuy y) -> choang (vai duoc tha roi len cac bo phan kia) -> lap_rap.
Dong tac: DungTho (lap 6 giay), ChienDau (lap 4 giay), DanhNhe1 (don chem nhe, goc tien len; xem don_danh.py), TrinhDien (dang gan: dung tho -> vao the chien dau -> chem -> ve lai)."""
from bo_dung import *
from bo_dung import _light
THU, CHUP = "--thu" in sys.argv, "--anh" in sys.argv
BO = ("than", "vat", "tay", "chan", "dau", "vu_khi", "choang")
TEN = "hoang_hiep"; FPS = 30; TAU = 2 * math.pi
NHIP = {"DungTho": 180, "ChienDau": 120}
S = lambda t, n, ph=0.: math.sin(TAU * (n * t + ph))


# ================================================================== tu the theo thoi gian
def day_du(ten):
    """Tham so tu the, them huong khien that de hai tu the noi suy duoc voi nhau."""
    T = {**THE[ten]}
    if "khien_u" not in T: R = giai(T)["shield_l"][0]; T["khien_u"], T["khien"] = R @ KHIEN["u"], R @ KHIEN["n"]
    T.setdefault("vat", 1.); T.setdefault("cuon", 0.); return T


def _q(R): return Matrix(np.asarray(R).tolist()).to_quaternion()


def tron(a, b, k):
    """Noi suy hai bo tham so tu the, k: 0..1."""
    if isinstance(a, dict) or isinstance(b, dict): a, b = a or {}, b or {}; return {x: tron(a.get(x), b.get(x), k) for x in {**a, **b}}
    M = lambda v: v is not None and np.ndim(v) == 2
    if M(a) or M(b): I = np.eye(3); return np.array(_q(I if a is None else a).slerp(_q(I if b is None else b), k).to_matrix())
    return np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k


def them(T, xoay_=None, hong=(0, 0, 0), tay=None):
    """Cong them chuyen dong nho vao mot bo tham so tu the."""
    T = {**T, "hong": np.asarray(T["hong"], float) + hong, "xoay": dict(T["xoay"]), "co_tay": dict(T["co_tay"])}
    for n, g in (xoay_ or {}).items(): T["xoay"][n] = T["xoay"].get(n, np.eye(3)) @ goc3(*g)
    for s, v in (tay or {}).items(): T["co_tay"][s] = np.asarray(T["co_tay"][s], float) + v
    return T


PH = {n: random.Random(n).random() for n, *_ in bones()}


def bay(t, gio, nhip=1):
    """Ao choang, vat ao, day thung, khan bay theo gio. nhip: so chu ky co so trong mot vong."""
    X = {}
    for i, c in enumerate("abcde"):
        for j in range(1, 5): g = gio * (.4, 1.3, 2.2, 3.4)[j - 1]; q = -.11 * j - .06 * i; g *= .6 if c == "a" else 1.; X["cape_%s_%02d" % (c, j)] = (g * (.9 * S(t, 2 * nhip, q) + .4 * S(t, 5 * nhip, q * 1.7 + PH["cape_%s_01" % c])), .4 * g * S(t, 3 * nhip, q + .2), .5 * g * S(t, nhip, q))
    for n in PH:
        if n.startswith("skirt"): X[n] = (.9 * gio * S(t, 2 * nhip, PH[n]), .7 * gio * S(t, 3 * nhip, PH[n]), 0)
        elif n.startswith("rope") or n.startswith("scarf"): g = 1.6 * gio * (1 if n.endswith("01") else 1.8); X[n] = (g * S(t, 2 * nhip, PH[n[:4] == "rope" and "rope_01" or "scarf_01"] - (.12 if n.endswith("02") else 0)), g * .8 * S(t, 3 * nhip, .3), 0)
    return X


def tho(T, t):
    """Dung yen tho nhe, vai nhac theo nhip, dau quet cham nhin quanh, mui kiem nhip nhe."""
    h = S(t, 2); X = dict(pelvis=(.3 * S(t, 2, .05), .5 * S(t, 1, .02), .6 * S(t, 1)), spine_01=(.3 * S(t, 2, .02), -.4 * S(t, 1, .02), 0), spine_03=(-.6 * S(t, 2, -.02), .2 * S(t, 1), .3 * S(t, 1, -.03)), spine_05=(-.9 * S(t, 2, -.05), 0, .3 * S(t, 1, -.05)),
                          neck_01=(.5 * S(t, 2, -.10), 0, 2.2 * S(t, 1, -.04)), head=(.9 * S(t, 2, -.14) + 1.2 * S(t, 1, .3), .8 * S(t, 1, .45), 5.5 * S(t, 1, -.06)), clavicle_l=(0, -1.0 * S(t, 2, -.05), 0), clavicle_r=(0, 1.0 * S(t, 2, -.05), 0), **bay(t, 1.))
    T = them(T, X, (.007 * S(t, 1), .003 * S(t, 1, .4), -.003 + .003 * h), dict(r=(.004 * S(t, 1), .006 * S(t, 2, -.1), .004 * S(t, 2, -.08)), l=(.004 * S(t, 1), .005 * S(t, 2, -.14), .004 * S(t, 2, -.1))))
    T["luoi"] = np.asarray(T["luoi"], float) + (.012 * S(t, 1, .1), .010 * S(t, 2, -.15), .018 * S(t, 2, -.12)); return T


def chien(T, t):
    """Thu the: nhun goi, tho manh, mui kiem dao nhe, khien giu chac, ao choang bay manh."""
    X = dict(pelvis=(.5 * S(t, 2, .05), .6 * S(t, 1), 1.2 * S(t, 1)), spine_01=(.6 * S(t, 2), 0, 0), spine_03=(-1.2 * S(t, 2, -.03), 0, .8 * S(t, 1, -.04)), spine_05=(-1.4 * S(t, 2, -.06), 0, 0), neck_01=(.8 * S(t, 2, -.1), 0, -1.0 * S(t, 1, -.02)), head=(1.2 * S(t, 2, -.14), .6 * S(t, 1, .4), -1.6 * S(t, 1, -.05)), **bay(t, 2.0))
    T = them(T, X, (.012 * S(t, 1), .008 * S(t, 1, .25), -.012 + .012 * S(t, 2)), dict(r=(.010 * S(t, 1, .1), .012 * S(t, 2, -.1), .012 * S(t, 2, -.08)), l=(.006 * S(t, 1), .006 * S(t, 2, -.1), .010 * S(t, 2, -.06))))
    T["luoi"] = np.asarray(T["luoi"], float) + (0, .05 * S(t, 1, .1), .05 * S(t, 2, -.12)); return T


def chan_di(A, B, k):
    """Chuyen the A -> B, tung chan nhac len mot: trai nua dau, phai nua sau."""
    e = lambda x: float(ss(0, 1, x)); T = tron(A, B, e(k)); K = lambda Q: khung3(Q["khien_u"], Q["khien"])
    M = tron(K(A), K(B), e(k)); T["khien_u"], T["khien"] = M[:, 0], M[:, 1]; T["co_tay"]["l"] = T["co_tay"]["l"] + V(.05, -.05, .03) * math.sin(math.pi * k) ** 2; T["co_tay"]["r"] = T["co_tay"]["r"] + V(-.035, 0, .01) * math.sin(math.pi * k) ** 2        # khien xoay deu, dua ra xa vat ao trong luc xoay; tay kiem cung dua ra ngoai cho chan kiem khong quet vao vat ao
    T["vat"] = max(float(T["vat"]), float(ss(0, .22, k) * ss(0, .30, 1 - k)))        # vat ao nhac theo dui ngay tu buoc dau
    for s, a in (("l", .05), ("r", .48)):
        u = min(1, max(0, (k - a) / .45)); v = e(u); p = tron(A["co_chan"][s], B["co_chan"][s], v); p[2] += .09 * math.sin(math.pi * v); T["co_chan"][s] = p; T["ban_chan"][s] = tron(A["ban_chan"][s], B["ban_chan"][s], v) @ goc3(x=16 * math.sin(math.pi * v))
    return T


def dong_tac(rig, ten, F):
    """F(k) -> tham so tu the o khung k. Ghi thanh action `ten`."""
    a = bpy.data.actions.new(ten); a.use_fake_user = True; rig.animation_data_create(); rig.animation_data.action = a; truoc = {}
    if hasattr(a, "slots") and rig.animation_data.action_slot is None: rig.animation_data.action_slot = a.slots[0] if len(a.slots) else a.slots.new("OBJECT", rig.name)
    n = F["n"]; g = F.get("goc")
    for k in range(n + 1):
        G = F["f"](k); dat_the(rig, giai(G) if "hong" in G else G)          # F co the tra ve tham so tu the, hoac tu the da giai san (don danh)
        if not k or g is not None: rig.location = (0, -g[k] if g is not None else 0, 0); rig.keyframe_insert("location", frame=k)          # goc dich chuyen = root motion trong Unreal; dong tac dung yen khoa goc tai cho
        for b in THU_TU:
            p = rig.pose.bones[b]; q = p.rotation_quaternion.copy()
            if b in truoc: q.make_compatible(truoc[b])
            p.rotation_quaternion = q; truoc[b] = q
            if b != "visor": p.keyframe_insert("rotation_quaternion", frame=k)          # kinh mu de tu do, xoay tay khong bi dong tac keo ve
            if b in ("pelvis", "shield_l"): p.keyframe_insert("location", frame=k)
    return a


def lui(T, y):
    """Dich mot bo tham so tu the theo truc truoc sau (y am = tien len)."""
    d = V(0, y, 0); return {**T, "hong": np.asarray(T["hong"], float) + d, "co_tay": {s: np.asarray(p, float) + d for s, p in T["co_tay"].items()}, "co_chan": {s: np.asarray(p, float) + d for s, p in T["co_chan"].items()}}


def cac_dong_tac(rig):
    import don_danh as DD
    m, c = day_du("mau"), day_du("chien"); a, b = NHIP["DungTho"], NHIP["ChienDau"]; D, D2, NGHI = 36, 44, 30
    A = lambda k: tho(m, k / a % 1); B = lambda k: chien(c, k / b % 1); X = {t: DD.don_da_tinh(t) for t in DD.DON}; x = X["DanhNhe1"]; tien = x["tien"]
    n1 = a; n2 = n1 + D; n3 = n2 + b; n4 = n3 + x["n"]; n5 = n4 + NGHI; n6 = n5 + D2
    def dien(k):
        if k <= n1: return A(k)
        if k <= n2: return chan_di(A(k - n1), B(k - n2 + b), (k - n1) / D)
        if k <= n3: return B(k - n2)
        if k <= n4: return x["G"][k - n3]
        if k <= n5: return lui(B(k - n4), -tien)
        return chan_di(lui(B(k - n4), -tien), A(k - n6 + a), (k - n5) / D2)
    dong_tac(rig, "DungTho", dict(n=a, f=A)); dong_tac(rig, "ChienDau", dict(n=b, f=B))
    for t, q in X.items(): dong_tac(rig, t, dict(n=q["n"], f=lambda k: DD.doi(q["G"][k], q["goc"][k]), goc=q["goc"])); NHIP[t] = q["n"]
    dong_tac(rig, "TrinhDien", dict(n=n6, f=dien)); s = bpy.context.scene; s.render.fps = FPS; s.frame_start, s.frame_end = 0, n6 - 1; rig["co_dong_tac"] = 1
    for t, k in (("dung tho", 0), ("vao the", n1), ("chien dau", n2), ("chem nhe 1", n3), ("thu the", n4), ("ve lai", n5)): s.timeline_markers.new(t, frame=k)
    return dict(cuoi=n6, chien=n2, chem=n3)


def chon(rig, ten):
    a = bpy.data.actions[ten]; rig.animation_data.action = a
    if hasattr(a, "slots") and len(a.slots): rig.animation_data.action_slot = a.slots[0]


def kiem(rig, K):
    s = bpy.context.scene
    for ten, the in (("DungTho", "mau"), ("ChienDau", "chien")):
        chon(rig, ten); n = NHIP[ten]; W = {}
        for k in list(range(0, n, 10)) + [n]: s.frame_set(k); W[k] = {b.name: np.array(b.head) for b in rig.pose.bones}
        t = max(np.linalg.norm(W[k][b + "_" + c] - W[0][b + "_" + c]) for k in W for b in ("foot", "ball") for c in "lr"); d = max(np.linalg.norm(W[k]["foot_" + c] - V(*THE[the]["co_chan"][c])) for k in W for c in "lr"); l = max(np.linalg.norm(W[0][b] - W[n][b]) for b in W[0])
        print("KIEM %s: chan truot %.2f mm, lech cho dat %.2f mm, diem noi vong lap %.3f mm" % (ten, t * 1000, d * 1000, l * 1000))
    M = K["TrinhDien"] = {}; n = K["cuoi"]; chon(rig, "TrinhDien")
    for k in range(n + 1): s.frame_set(k); M[k] = {b.name: np.array(rig.matrix_world @ b.head) for b in rig.pose.bones}
    x = max(((max(np.linalg.norm(M[k + 1][b] - 2 * M[k][b] + M[k - 1][b]) for b in ("pelvis", "head", "hand_l", "foot_l", "foot_r"))), k) for k in range(1, n) if not K["chem"] < k < K["chem"] + NHIP["DanhNhe1"]); print("KIEM TrinhDien: %d khung, doi toc do lon nhat ngoai don chem %.0f mm (khung %d), diem noi vong lap %.3f mm" % (n, x[0] * 1000, x[1], max(np.linalg.norm(M[0][b] - M[n][b]) for b in M[0]) * 1000))
    chon(rig, "DanhNhe1"); s.frame_set(NHIP["DanhNhe1"]); print("KIEM DanhNhe1: goc tien %.3f m" % -rig.matrix_world.translation[1]); chon(rig, "TrinhDien"); s.frame_set(0)


# ================================================================== ghep, xuat
def gan(rig, objs):
    for o in objs:
        for g in [g for g in o.vertex_groups if g.name not in BONE]: o.vertex_groups.remove(g)
        o.parent = rig; m = o.modifiers.new("Armature", "ARMATURE"); m.object = rig


def gop():
    """Moi bo phan mang theo ban sao vat lieu va anh dung chung (MB_x.001...): gop ve mot ban."""
    for K in (bpy.data.materials, bpy.data.images):
        for x in [x for x in K if x.name[-4:-3] == "." and x.name[-3:].isdigit() and x.name[:-4] in K]: x.user_remap(K[x.name[:-4]]); K.remove(x)
    x = [m.name for m in bpy.data.materials if m.users and "." in m.name]; assert not x, x
    m = bpy.data.materials["MB_dau"].copy(); m.name = "MB_mu"        # mu sat co vat lieu rieng de trong Unreal an duoc mu khi doi mu trum
    for n in ("HH_mu", "HH_kinh_mu"): bpy.data.objects[n].data.materials[0] = m
    for n in ("than", "vat", "tay", "chan"): bpy.data.materials["MB_" + n].use_backface_culling = False        # giap la vo mong mot lop: ve ca mat trong


def don_luoi(objs):
    """Bo dinh va canh le, mat trung va mat dien tich gan bang 0, de so tam giac trong Blender va Unreal bang nhau."""
    for o in objs:
        m = bmesh.new(); m.from_mesh(o.data); thay, bo = set(), []; n = [Vector(x.vector) for x in o.data.corner_normals]; L = [list(p.loop_indices) for p in o.data.polygons]
        for f in m.faces:
            k = frozenset(v.index for v in f.verts); bo.append(f) if k in thay or f.calc_area() < 1e-10 else thay.add(k)
        x = {f.index for f in bo}; n = [n[l] for i, q in enumerate(L) if i not in x for l in q]; bmesh.ops.delete(m, geom=bo, context="FACES_ONLY"); e = [e for e in m.edges if not e.link_faces]; bmesh.ops.delete(m, geom=e, context="EDGES"); v = [v for v in m.verts if not v.link_faces]; bmesh.ops.delete(m, geom=v, context="VERTS")
        if bo or e or v: m.to_mesh(o.data); o.data.update(); o.data.normals_split_custom_set(n); print("DON", o.name, "bo %d mat, %d canh, %d dinh" % (len(bo), len(e), len(v)))
        m.free()


def xuat(rig, objs, p, dong="DungTho"):
    """FBX don vi cm that (nhan thang vao du lieu), vat goc ten root nhu Manny."""
    s = bpy.context.scene; chon(rig, dong); s.frame_start, s.frame_end = 0, NHIP[dong]; s.unit_settings.scale_length = .01; phong_to(rig, objs, 100)
    for q in s.objects: q.select_set(q == rig or q in objs)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.export_scene.fbx(filepath=p, use_selection=True, object_types={"ARMATURE", "MESH"}, mesh_smooth_type="FACE", use_tspace=False, add_leaf_bones=False, use_armature_deform_only=False, bake_anim=True, bake_anim_use_all_actions=False, bake_anim_use_nla_strips=False, bake_anim_simplify_factor=0, bake_anim_step=1, path_mode="STRIP")
    print("FBX", p, os.path.getsize(p) // 1024, "KB")


def xuat_tay():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, TEN + ".blend")); s = bpy.context.scene; rig = s.objects["root"]
    if bpy.context.mode != "OBJECT": bpy.ops.object.mode_set(mode="OBJECT")
    objs = [o for o in s.objects if o.type == "MESH" and any(m.type == "ARMATURE" and m.object == rig for m in o.modifiers)]
    for o in [rig] + objs: o.hide_viewport = False; o.hide_set(False); o.hide_select = False
    d = sys.argv[sys.argv.index("--dong") + 1] if "--dong" in sys.argv else "DungTho"; NHIP.setdefault(d, int(bpy.data.actions[d].frame_range[1]))
    s.frame_set(0); xuat(rig, objs, os.path.join(HERE, TEN + ("" if d == "DungTho" else "_" + d) + ".fbx"), d); print("TONG", len(objs), "vat", sum(tris(o) for o in objs), "tam giac")


def main():
    s = reset(); objs = []
    if THU: objs = ghost()
    else:
        for b in BO: q = load_part(b); objs += q; print("BO", b, len(q), "vat", sum(tris(o) for o in q), "tam giac")
        vai_theo_giap(objs)
    (None if THU else gop()); don_luoi(objs); rig = khung_xuong(); gan(rig, objs); K = cac_dong_tac(rig); kiem(rig, K)
    if CHUP:
        s.frame_set(0); P = "_thu_" if THU else "hh_"
        for v in ("front", "side", "rear", "tq", "tq2", "tqr"): shoot(P + v, v, 1000)
        s.frame_set(K["chien"])
        for v in ("chien", "tqr"): shoot(P + "chien" + ("" if v == "chien" else "_sau"), v, 1000, the="chien")
    s.frame_set(0)
    if THU and "--xuat" in sys.argv: return xuat(rig, objs, os.path.join(ANH, "_thu.fbx"))
    if not THU:
        _light(); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, TEN + ".blend"), compress=True, relative_remap=True)
    h = [o for o in objs if not o.hide_render]; print("TONG", len(h), "vat hien,", sum(tris(o) for o in h), "tam giac,", len({m.name for o in h for m in o.data.materials}), "vat lieu, %.0fs" % (time.time() - T0))


if __name__ == "__main__": xuat_tay() if "--xuat" in sys.argv and not THU else main()
