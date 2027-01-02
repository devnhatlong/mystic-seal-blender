"""Ghep cac bo phan (parts/*.blend) thanh nhan vat Hoang Hiep: khung xuong Manny, dong tac, luu hoang_hiep.blend.
Chay:  python chay.py lap_rap.py [--thu: dung khoi tho, khong luu .blend]  [--anh: chup]
--xuat [--dong DanhNhe1]: khong ghep lai, chi xuat hoang_hiep.fbx (cm, bo xuong Manny) tu file .blend dang co, ke ca phan sua tay. Chay khong co --xuat se GHI DE hoang_hiep.blend.
Thu tu dung lai: than, vat, tay, chan, dau, vu_khi (truoc sau tuy y) -> choang (vai duoc tha roi len cac bo phan kia) -> lap_rap.
Dong tac: DungTho (lap 6 giay), ChienDau (lap 4 giay), VeDungTho (the thu -> dung tho), GioKhienDung (dung tho -> gio khien), moi don trong don/ mot dong tac rieng (goc di chuyen theo; xem don_danh.py), TrinhDien (dang gan: dung tho -> vao the chien dau -> lan luot tung canh trong CANH -> ve lai)."""
from bo_dung import *
from bo_dung import _light
THU, CHUP = "--thu" in sys.argv, "--anh" in sys.argv
BO = ("than", "vat", "tay", "chan", "dau", "vu_khi", "choang")
TEN = "hoang_hiep"; FPS = 30; TAU = 2 * math.pi
NHIP = {"DungTho": 180, "ChienDau": 120, "VeDungTho": 44, "GioKhienDung": 14}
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


THEO = ("pelvis", "sword_r", "shield_l", "ik_foot_l", "ik_foot_r", "ik_hand_gun", "ik_hand_l")          # xuong di chuyen duoc, khong chi xoay: ik_* phai theo ban chan, ban tay thi bo chinh ban chan trong Unreal moi chay dung
def dong_tac(rig, ten, K, goc=None, an=False, xuong=None):
    """K = tu the da giai tung khung (theo goc); goc = (x, y[, z]) cua goc tung khung. Ghi thanh action `ten`, moi khung mot khoa (kenh dung im thi hai khoa). an = True (hoac danh sach tung khung): giau kiem va khien bang cach thu nho xuong cua chung. xuong = chi ghi cac xuong nay."""
    from bpy_extras import anim_utils
    a = bpy.data.actions.new(ten); a.use_fake_user = True; o = a.slots.new("OBJECT", rig.name); C = anim_utils.action_ensure_channelbag_for_slot(a, o); n = len(K); F = np.arange(n, dtype=float); B = rig.data.bones
    def ghi(duong, V_, nhom):
        im = np.ptp(V_, axis=0).max() < 1e-6 and n > 2; X = [0, n - 1] if im else slice(None); m = 2 if im else n
        for i in range(V_.shape[1]):
            c = C.fcurves.new(duong, index=i, group_name=nhom); c.keyframe_points.add(m); c.keyframe_points.foreach_set("co", np.stack([F[X], V_[X, i]], 1).ravel()); c.keyframe_points.foreach_set("interpolation", np.ones(m, int)); c.update()
    ghi("location", np.c_[goc if goc is not None else np.zeros((n, 2)), np.zeros((n, 2))][:, :3], rig.name)          # goc dich chuyen = root motion trong Unreal; dong tac dung yen khoa goc tai cho
    TT = [b for b in THU_TU if b in B]; L_ = {b: np.array(B[b].matrix_local) for b in TT}; R = {b: np.array([G[b][0] for G in K]) @ L_[b][:3, :3] for b in TT}; P = {b: np.array([G[b][1] for G in K]) + np.einsum("tij,j->ti", np.array([G[b][0] for G in K]), L_[b][:3, 3] - GOC[b]) for b in {*THEO, *(CHA[b] for b in THEO if CHA[b])} if b in B}
    for b in TT:
        if b == "visor" or (xuong is not None and b not in xuong): continue          # kinh mu de tu do, xoay tay khong bi dong tac keo ve
        c = CHA[b]; M = L_[b] if c is None else np.linalg.inv(L_[c]) @ L_[b]; W = R[b] if c is None else np.einsum("tji,tjk->tik", R[c], R[b]); X = np.einsum("ji,tjk->tik", M[:3, :3], W); Q = np.array([_q(x) for x in X])
        for i in range(1, n):
            if Q[i] @ Q[i - 1] < 0: Q[i] = -Q[i]
        ghi('pose.bones["%s"].rotation_quaternion' % b, Q, b)
        if b in THEO: ghi('pose.bones["%s"].location' % b, ((P[b] if c is None else np.einsum("tji,tj->ti", R[c], P[b] - P[c])) - M[:3, 3]) @ M[:3, :3], b)
    for b in ("sword_r", "shield_l"):
        if b in B and (xuong is None or b in xuong): ghi('pose.bones["%s"].scale' % b, np.repeat(np.where(np.broadcast_to(an, n), .001, 1.)[:, None], 3, 1), b)
    for b in rig.pose.bones: b.rotation_mode = "QUATERNION"
    return a


# canh trinh dien: (nhan, [dong tac hoac (dong tac, tu khung, toi khung), ...]). Don noi tiep (bat_dau) thi cac don truoc duoc chen vao truoc; so nguyen = dung yen bay nhieu khung
# (ten, khung dau, khung cuoi) = chi lay mot doan cua dong tac. Canh nhay: do cao lay tu khoa `cao`; doan dang roi (`roi`) thi roi tu cao xuong cho toi luc cham dat
CANH = [("chuoi chem nhe", ["DanhNhe4"]), ("trong kich", ["DanhManh"]), ("trong kich tu luc", ["DanhTuLuc"]), ("chem khi chay", ["ChemChay"]), ("nhay chem", ["NhayChem"]), ("lan ne", ["LanNe"]), ("chem sau khi lan", ["ChemLan"]), ("nhay lui", ["NhayLui"]),
        ("do khien", ["GioKhien", 8, "DoTrung", 8, "HaKhien"]), ("do xong phan don", ["GioKhien", 4, "DoTrung", "PhanDon"]), ("gat don", ["GatDon"]), ("huc khien", ["HucKhien"]), ("dam chi mang", ["DamChiMang"]), ("dam len", ["DamLen"]),
        ("vo the do", ["GioKhien", 6, "VoTheDo"]), ("trung don nhe", ["TrungNhe"]), ("trung don nang", ["TrungNang"]), ("nga roi dung day", ["NgaDay"]), ("di toi", ["DiToi", "DiToi"]), ("di lui", ["DiLui", "DiLui"]), ("di trai", ["DiTrai", "DiTrai"]), ("di phai", ["DiPhai", "DiPhai"]), ("di bo", ["Di"] * 3), ("chay", ["Chay"] * 4), ("chay nhanh", ["ChayNhanh"] * 5),
        ("nhay len", ["NhayLen", "TiepDat"]), ("roi tu cao", [("TrenKhong", 12, 30), "TiepDatManh"])]
T_ = lambda *a: [x if isinstance(x, int) else ("TayKhong_" + x[0], *x[1:]) if isinstance(x, tuple) else "TayKhong_" + x for x in a]
CANH_KHONG = [("tay khong: dung", [("TayKhong_DungTho", 0, 90)]), ("tay khong: di", T_(*["Di"] * 3)), ("tay khong: chay", T_(*["Chay"] * 4)), ("tay khong: chay nhanh", T_(*["ChayNhanh"] * 5)), ("tay khong: di lui", T_("DiLui", "DiLui")), ("tay khong: di trai", T_("DiTrai", "DiTrai")), ("tay khong: di phai", T_("DiPhai", "DiPhai")),
              ("tay khong: nhay len", T_("NhayLen", "TiepDat")), ("tay khong: roi tu cao", T_(("TrenKhong", 12, 30), "TiepDatManh")), ("tay khong: lan ne", T_("LanNe")), ("tay khong: nhay lui", T_("NhayLui")), ("tay khong: dam", T_("Dam2")), ("tay khong: dam manh", T_("DamManh")), ("tay khong: da", T_("Da")),
              ("tay khong: trung nhe", T_("TrungNhe")), ("tay khong: trung nang", T_("TrungNang")), ("tay khong: nga, day", T_("NgaDay")), ("tay khong: chet", T_("Chet", 20)), ("tay khong: nhat do", T_("NhatDo")), ("tay khong: uong binh", T_("UongBinh")), ("tay khong: day cua", T_("DayCua")), ("tay khong: ngoi nghi", T_("NgoiXuong", "NgoiNghi", "DungDay"))]
# cau thang, thang leo: (nhan, [dong tac...], giau kiem khien, dao cu). Dao cu (bac thang, thang go mau) chi hien trong canh cua no, khong xuat sang Unreal
CANH_THANG = [("len cau thang", ["LenBac"] * 3, False, "bac"), ("xuong cau thang", ["XuongBac"] * 3, False, "bac"), ("chay len cau thang", ["ChayLenBac"] * 2, False, "bac"), ("chay xuong cau thang", ["ChayXuongBac"] * 2, False, "bac"),
              ("tay khong: len cau thang", T_(*["LenBac"] * 3), True, "bac"), ("tay khong: xuong cau thang", T_(*["XuongBac"] * 3), True, "bac"), ("tay khong: chay len cau thang", T_(*["ChayLenBac"] * 2), True, "bac"), ("tay khong: chay xuong cau thang", T_(*["ChayXuongBac"] * 2), True, "bac"),
              ("leo thang len", ["Thang_Bam", "Thang_Dung", *["Thang_Len"] * 3, "Thang_LenDinh"], True, "thang"), ("leo thang xuong", ["Thang_XuongDinh", *["Thang_Xuong"] * 3, "Thang_Roi"], True, "thang")]
TAI_CHO = {"Di", "Chay", "ChayNhanh", "TayKhong_Di", "TayKhong_Chay", "TayKhong_ChayNhanh"}          # trong TrinhDien dien tai cho, khong thi chay xa toi 19 m, mat khoi man hinh


def noi_canh(DD, M):
    """Mot canh -> tu the tung khung (toa do san, bat dau tu goc), vai tinh lien mot mach qua cac dong tac."""
    N = DD.NUA; Gs = []; o = np.zeros(3); dat = False; E = [x if isinstance(x, int) else (DD.DON[x], None, None) if isinstance(x, str) else (DD.DON[x[0]], *x[1:]) for x in M]; the = E[0][0].get("the", "chien")
    if M[0] in TAI_CHO: return [DD._doi2(G, -DD.v3(g)) for t in M for q in [DD.don_da_tinh(t)] for G, g in zip(q["G"][:-1], q["goc"])]
    if all(not isinstance(x, int) and x[0].get("lap") and x[1] is None for x in E): return [DD._doi2(G, o) for i, (D, _, _) in enumerate(E) for o in [DD.v3(DD.dich_goc(D)) * i] for G in DD.tinh(D)[0][:-1]]
    if E[0][0].get("bat_dau") and not DD.DON[E[0][0]["bat_dau"][0]].get("lap") and E[0][0]["bat_dau"][0] != "DoKhien":          # chuoi don: chen cac don truoc
        T = [(E[0][0], None, None)]
        while T[0][0].get("bat_dau"): t, f = T[0][0]["bat_dau"]; T.insert(0, (DD.DON[t], 0, f))
        E = T + E[1:]
    for x in E:
        if isinstance(x, int): Gs += [Gs[-1]] * (x * N); continue
        D, a, b = x; a, b = a or 0, D["n"] if b is None else b; G = DD.rieng(D); g = DD.duong_goc(D, G); Z = [DD.do_cao(D, f / N) for f in range(a * N, b * N + 1)]
        if D.get("roi"): t = [(b * N - f) / N / FPS for f in range(a * N, b * N + 1)]; Z = [8. * u - 4.9 * u * u for u in t]          # roi nhanh dan, cham dat o khoang 8 m/giay
        if D.get("quay"): G = [{q: (M @ R, p if q in DD.PHU else c + M @ (p - c)) for q, (R, p) in X.items()} for i, X in enumerate(G) for M, c in [(goc3(z=float(DD.cong(D["quay"], i / N)[0])), DD.v3(g[min(len(g) - 1, i // N)]) * (1 - i % N / N) + DD.v3(g[min(len(g) - 1, i // N + 1)]) * (i % N / N))]]          # tu the ghi theo goc da quay: trong game nhan vat quay, o day quay luon tu the
        t = o - DD.v3(g[a]); Gs = Gs[:-1] + [DD._doi2(q, t + (0, 0, z)) for q, z in zip(G[a * N:b * N + 1], Z)]; o = t + DD.v3(g[b]); dat = max(dat, bool(D.get("dat")) * (2 if D.get("khong_ve") else 1))
    return DD.vai(Gs, 0 if the == "khong" and E[-1] and not isinstance(E[-1], int) and E[-1][0].get("khong_ve") else 14, dat, the)[::N]


def hop_mau(ten, H, mau, khung):
    """Dao cu cua mot canh: cac hop (x0, x1, y0, y1, z0, z1), chi hien trong khung[0]..khung[1]."""
    V_, F = [], []
    for x0, x1, y0, y1, z0, z1 in H: i = len(V_); V_ += [(x, y, z) for z in (z0, z1) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]; F += [[i + j for j in f] for f in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]
    m = bpy.data.meshes.new(ten); m.from_pydata(V_, [], F); o = bpy.data.objects.new(ten, m); bpy.context.scene.collection.objects.link(o); t = bpy.data.materials.get("DaoCu_" + mau[0]) or bpy.data.materials.new("DaoCu_" + mau[0]); t.diffuse_color = (*mau[1], 1); t.use_nodes = True; t.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*mau[1], 1); t.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .85; m.materials.append(t); o.hide_select = True
    for k, an in ((0, True), (khung[0], False), (khung[1], True)):
        for d in ("hide_viewport", "hide_render"): setattr(o, d, an); o.keyframe_insert(d, frame=k)
    return o


def canh_thang(DD, ten, M, dao_cu, dau):
    """Mot canh cau thang hoac thang leo kem dao cu. dau = khung bat dau trong TrinhDien. Xuong thi bat dau tu tren cao de het canh vua cham dat."""
    K = noi_canh(DD, M); z = max(0., -sum(float(DD.v3(DD.don_da_tinh(t)["goc"][-1])[2]) for t in M)); K = [DD._doi2(G, (0, 0, z)) for G in K]; khung = (dau, dau + len(K))
    if dao_cu == "bac":
        B = DD.DON[M[0]]["bac"]; S, C = B["sau"], B["cao"]; N = round(sum(float(DD.v3(DD.don_da_tinh(t)["goc"][-1])[1]) for t in M) / -S)
        H = [(-1., 1., -(B["moc"] + S * (k + .5)), -(B["moc"] + S * (k - .5)), -.02, h) for k in range(-4, N + 4) for h in [z + B["z0"] + k * C * B["len"]] if h > .01]
        hop_mau("DaoCu_" + ten, H, ("da", (.16, .155, .15)), khung)
    else:          # thang: thanh ngang cach 30 cm, mat thang truoc nguoi dang treo 45 cm, mat san tren cao hon goc nguoi treo cao nhat 1.8 m
        o = np.zeros(3) + (0, 0, z); T = []
        for t in M: g = DD.don_da_tinh(t)["goc"]; T += [(t, o)]; o = o + DD.v3(g[-1]) - DD.v3(g[0])
        y, tren = next(v[1] - .45 for t, v in T if t in ("Thang_Len", "Thang_Xuong")), max(v[2] for t, v in T + [("", o)] if t in ("Thang_Len", "Thang_Xuong", "Thang_LenDinh")); san = tren + 1.8
        H = [(s * .25 - .03, s * .25 + .03, y - .03, y + .03, 0, san + .0) for s in (-1, 1)] + [(-.25, .25, y - .02, y + .02, .3 * k - .02, .3 * k + .02) for k in range(1, round(san / .3))] + [(-1., 1., y - 2.2, y - .06, san - .08, san)] + [(s * .9 - .06, s * .9 + .06, y - d - .06, y - d + .06, 0, san - .08) for s in (-1, 1) for d in (.2, 2.)]
        hop_mau("DaoCu_" + ten, H, ("go", (.13, .075, .04)), khung)
    return K


def ve_dung(DD, G, n):
    """n - 1 khung dung tho tay khong sau mot canh. Canh ket thuc o the dung thi hoa dan vao, canh dang di hoac nam thi cat thang."""
    T = DD.tinh(DD.DON["TayKhong_DungTho"])[0]; N = DD.goc_the("khong")["G"]; d = G["pelvis"][1] - N["pelvis"][1]; lech = max(np.abs(G[b][0] - N[b][0]).max() for b in ("pelvis", "thigh_l", "thigh_r", "calf_l", "calf_r", "spine_05"))
    if lech > .02 or abs(d[2]) > .005: return [T[f] for f in range(1, n)]
    A = DD._doi2(G, (-d[0], -d[1])); return [DD.hoa(A, T[f], DD.muot(f / (n - 2))) for f in range(1, n)]


def luu_mau_vai(objs):
    """Ghi vai_mau.npz: diem mau tren vat ao va tren hai chan (cho, phap tuyen, trong so xuong) de don_danh.py day vat ao khong cho chan loi qua."""
    O = {o.name: o for o in objs}; X = sorted({g.name for t in ("HH_vat_ao", "HH_quan", "HH_giap_chan_l", "HH_giap_chan_r") for g in O[t].vertex_groups if g.name in CHA})
    def lay(t, loc, m):
        o = O[t]; n = [g.name for g in o.vertex_groups]; P = np.array([v.co for v in o.data.vertices]); N = np.array([v.normal for v in o.data.vertices]); W = np.zeros((len(P), len(X)))
        for v in o.data.vertices:
            for g in v.groups:
                if n[g.group] in X: W[v.index, X.index(n[g.group])] = g.weight
        i = np.nonzero(loc(P, N))[0]; W /= np.maximum(W.sum(1, keepdims=True), 1e-9); d = np.full(len(i), 9.); k = [0]          # rai deu: moi lan lay diem xa cac diem da lay nhat
        while len(k) < min(m, len(i)): d = np.minimum(d, ((P[i] - P[i[k[-1]]]) ** 2).sum(1)); k.append(int(d.argmax()))
        i = i[k]; return P[i], N[i], W[i]
    ngoai = lambda P, N: ((P * (1, 1, 0) - V(0, -.01, 0)) * N).sum(1) > .5 * np.linalg.norm(P[:, :2], axis=1); S, N, WS = lay("HH_vat_ao", lambda P, N: ngoai(P, N) & (P[:, 2] < 1.0), 380); T = [lay("HH_quan", lambda P, N: P[:, 2] > .50, 420)] + [lay("HH_giap_chan_" + x, lambda P, N: P[:, 2] > .44, 130) for x in "lr"]
    np.savez_compressed(os.path.join(HERE, "vai_mau.npz"), xuong=np.array(X), S=S.astype("f4"), N=N.astype("f4"), WS=WS.astype("f4"), T=np.concatenate([t[0] for t in T]).astype("f4"), WT=np.concatenate([t[2] for t in T]).astype("f4")); print("MAU vai:", len(S), "diem vat ao,", sum(len(t[0]) for t in T), "diem chan")


def dung(ten):
    """Cac dong tac dung: DungTho (tha long, lap), ChienDau (the thu, lap), VeDungTho (tu the thu ha kiem, buoc tung chan ve tha long), GioKhienDung (dang tha long gio khien len: khien len truoc, hai chan buoc ra theo)."""
    import don_danh as DD
    m, c = day_du("mau"), day_du("chien"); a, b, n = NHIP["DungTho"], NHIP["ChienDau"], NHIP["VeDungTho"]
    def gio(k):
        A = {**tho(m, 0.), "cuon_r": 0.}; B = DD.the_o(DD.goc_the(), DD.DON["DoKhien"], 0)[0]; T, C = chan_di(A, B, min(1., k * 1.5)), chan_di(A, B, k); T["co_chan"], T["ban_chan"] = C["co_chan"], C["ban_chan"]; return T
    T = {"DungTho": lambda k: tho(m, k / a % 1), "ChienDau": lambda k: chien(c, k / b % 1), "VeDungTho": lambda k: chan_di(chien(c, k / b % 1), tho(m, (k - n) / a % 1), k / n), "GioKhienDung": lambda k: gio(k / NHIP["GioKhienDung"])}[ten]; return [giai(T(k)) for k in range(NHIP[ten] + 1)]


def cac_dong_tac(rig):
    import don_danh as DD
    m, c = day_du("mau"), day_du("chien"); a, b = NHIP["DungTho"], NHIP["ChienDau"]; D, D2, NGHI = 36, NHIP["VeDungTho"], 14
    A, B = dung("DungTho"), dung("ChienDau"); K = A[:-1] + [giai(chan_di(tho(m, k / a % 1), chien(c, (k - D) / b % 1), k / D)) for k in range(D)] + B[:-1]; nhan = [("dung tho", 0), ("vao the", a), ("chien dau", a + D)]
    dong_tac(rig, "DungTho", A); dong_tac(rig, "ChienDau", B); [dong_tac(rig, t, dung(t)) for t in ("VeDungTho", "GioKhienDung")]
    for t in DD.DON: q = DD.don_da_tinh(t); dong_tac(rig, t, [DD.doi(G, g) for G, g in zip(q["G"], q["goc"])], q["goc"], DD.la_khong(DD.DON[t].get("the")) and not DD.DON[t].get("cam") and not ("giao" in DD.DON[t] or DD.DON[t].get("katana"))); NHIP[t] = q["n"]
    co = lambda M: all(isinstance(x, int) or (x if isinstance(x, str) else x[0]) in DD.DON.f for x in M); AN = [False] * len(K)
    for ten, M in CANH:
        if co(M): nhan.append((ten, len(K))); K += noi_canh(DD, M) + B[1:NGHI]          # xong mot canh thi ve cho cu, sang canh sau
    AN += [False] * (len(K) - len(AN))
    for ten, M in CANH_KHONG:          # cac canh tay khong: kiem khien duoc giau di
        if co(M): nhan.append((ten, len(K))); K += noi_canh(DD, M); K += ve_dung(DD, K[-1], NGHI)
    AN += [True] * (len(K) - len(AN))
    for ten, M, an, dao_cu in CANH_THANG:
        if co(M): nhan.append((ten, len(K))); K += canh_thang(DD, ten, M, dao_cu, len(K)); AN += [an] * (len(K) - len(AN))
    n = len(K); nhan.append(("ve lai", n)); K += [giai(chan_di(chien(c, (k + NGHI) / b % 1), tho(m, (k - D2) / a % 1), k / D2)) for k in range(D2 + 1)]
    dong_tac(rig, "TrinhDien", K, an=np.array(AN + [False] * (len(K) - len(AN)))); s = bpy.context.scene; s.render.fps = FPS; s.frame_start, s.frame_end = 0, len(K) - 2; rig["co_dong_tac"] = 1; rig.animation_data_create(); chon(rig, "TrinhDien")
    for t, k in nhan: s.timeline_markers.new(t, frame=k); print("CANH %-20s khung %4d" % (t, k))
    return dict(cuoi=len(K) - 1, chien=a + D, nhan=nhan)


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
    n = K["cuoi"]; chon(rig, "TrinhDien"); M = {}
    for k in (0, n): s.frame_set(k); M[k] = {b.name: np.array(rig.matrix_world @ b.head) for b in rig.pose.bones}
    print("KIEM TrinhDien: %d khung, diem noi vong lap %.3f mm" % (n, max(np.linalg.norm(M[0][b] - M[n][b]) for b in M[0]) * 1000)); import don_danh as DD
    for t in DD.DON:          # doc lai tu action: goc, tu the cuoi phai dung nhu da tinh
        q = DD.don_da_tinh(t); chon(rig, t); x = 0
        for k in (0, q["n"] // 3, q["n"]): s.frame_set(k); x = max(x, max(np.linalg.norm(np.array(rig.matrix_world @ b.head) - q["G"][k][b.name][1]) for b in rig.pose.bones if b.name not in DD.PHU and b.name in q["G"][k]))
        print("KIEM %-11s %3d khung, goc di (%.2f, %.2f, %.2f) m, lech so voi ban tinh %.3f mm" % (t, q["n"], *DD.v3(q["goc"][-1]), x * 1000))
    chon(rig, "TrinhDien"); s.frame_set(0)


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
        vai_theo_giap(objs); xoan_theo_giap(objs)
    (None if THU else gop()); don_luoi(objs); rig = khung_xuong(); gan(rig, objs); luu_mau_vai(objs); K = cac_dong_tac(rig); kiem(rig, K)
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
