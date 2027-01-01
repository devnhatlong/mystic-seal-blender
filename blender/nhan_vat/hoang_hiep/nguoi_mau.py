"""Nguoi mau tron: than hinh don gian tren dung bo xuong Manny, khong giap khong ao choang. Dung de xem cac dong tac dung chung cho moi nhan vat."""
from bo_dung import *


def nguoi_mau(vu_khi=True):
    """-> danh sach vat da gan xuong; vat ten NM_kiem, NM_khien la vu khi tam."""
    A = lambda *p: np.array(p, float); J = lambda k: GOC[k]; O = []
    sang, toi, cam, thep = (Nut(n).xong(c, r, m) for n, c, r, m in (("NM_than", (.52, .50, .46), .55, 0.), ("NM_khop", (.055, .058, .065), .5, 0.), ("NM_truoc", (.75, .16, .03), .5, 0.), ("NM_thep", (.45, .46, .48), .35, .9)))
    def T(b, P, r, m=sang, k=20, **kw): o = tube("NM", P, r, k, mat=m, **kw); O.append(o); (skin(o, b, 5.) if isinstance(b, (list, tuple)) else rigid(o, b)); return o
    def E(b, c, r, m=sang, **kw): o = ellipsoid("NM", c, r, m, **kw); O.append(o); rigid(o, b); return o
    # than: nguc, eo, hong lien mot khoi
    T(["pelvis", "spine_01", "spine_02", "spine_03", "spine_04", "spine_05"], [(0, -.022, .86), (0, -.020, .92), (0, -.022, .99), (0, -.026, 1.08), (0, -.028, 1.17), (0, -.022, 1.27), (0, -.014, 1.36), (0, -.002, 1.43), (0, .010, 1.475), (0, .014, 1.50)],
      [[.085, .070], [.150, .108], [.152, .110], [.132, .100], [.136, .104], [.160, .118], [.172, .120], [.155, .100], [.090, .070], [.055, .055]], up=(0, 1, 0), k=32)
    E("spine_05", (0, -.108, 1.385), (.030, .024, .030), cam); T(["neck_01", "neck_02"], [J("neck_01") - A(0, 0, .05), J("neck_01"), J("neck_02"), J("head") + A(0, 0, .03)], [.056, .050, .049, .050], toi)
    h = J("head"); E("head", h + A(0, -.022, .090), (.076, .096, .112)); E("head", h + A(0, -.052, .020), (.052, .062, .050)); E("head", h + A(0, -.118, .070), (.012, .016, .024), cam); [E("head", h + A(x, -.103, .098), (.016, .012, .008), toi) for x in (-.032, .032)]
    for s in "lr":
        f = 1 if s == "l" else -1; j = lambda k: GOC[k + "_" + s]
        E("upperarm_" + s, j("upperarm"), (.060, .060, .060), toi); T("clavicle_" + s, [j("clavicle") + A(f * .03, .0, .0), j("upperarm") - A(f * .02, 0, 0)], [.050, .058]); u = don(j("lowerarm") - j("upperarm")); T("upperarm_" + s, np.linspace(j("upperarm") + u * .02, j("lowerarm") - u * .015, 7), A(.052, .057, .056, .052, .046, .042, .040))
        E("lowerarm_" + s, j("lowerarm"), (.043,) * 3, toi); u = don(j("hand") - j("lowerarm")); T("lowerarm_" + s, np.linspace(j("lowerarm") + u * .015, j("hand") - u * .012, 7), A(.041, .046, .046, .041, .035, .030, .027)); E("hand_" + s, j("hand"), (.029,) * 3, toi)
        t = TAY[s]; T("hand_" + s, [j("hand") + t["h"] * .008, j("hand") + t["h"] * .035, j("hand") + t["h"] * .070, j("hand") + t["h"] * .098], [[.027, .019], [.038, .017], [.043, .015], [.041, .012]], up=t["q"])
        for k in NGON + ("thumb",):
            q = [j(k + "_%02d" % i) for i in (1, 2, 3)]; q.append(q[2] + (q[2] - q[1]) * .9); r = .0098 if k != "thumb" else .0115
            for i in range(3): T("%s_%02d_%s" % (k, i + 1, s), [q[i], (q[i] + q[i + 1]) / 2, q[i + 1]], [r, r * .96, r * .9], sang if i else toi, 10)
        E("thigh_" + s, j("thigh") + A(f * .010, 0, .0), (.084, .086, .084), toi); u = don(j("calf") - j("thigh")); T("thigh_" + s, np.linspace(j("thigh") + u * .03, j("calf") - u * .02, 8), A(.083, .086, .083, .077, .069, .061, .055, .052)); E("calf_" + s, j("calf") + A(0, -.006, 0), (.054, .056, .056), toi)
        u = don(j("foot") - j("calf")); T("calf_" + s, [j("calf") + u * x + A(0, y, 0) for x, y in ((.02, 0), (.07, .008), (.14, .014), (.21, .010), (.29, .003), (.36, 0), (.41, 0))], A(.050, .055, .055, .048, .039, .034, .033)); E("foot_" + s, j("foot"), (.036, .040, .036), toi)
        a, b = j("foot"), j("ball"); T("foot_" + s, [A(a[0], a[1] + .062, .030), A(a[0], a[1] + .035, .036), A(a[0], a[1] - .03, .046), A(b[0], b[1] + .05, .036), A(b[0], b[1] + .01, .027)], [[.022, .024], [.034, .034], [.038, .042], [.043, .034], [.045, .026]], up=(0, 0, 1)); T("ball_" + s, [A(b[0], b[1] + .012, .026), A(b[0], b[1] - .03, .022), A(b[0] + f * .006, b[1] - .078, .016)], [[.045, .025], [.043, .020], [.024, .013]], toi, up=(0, 0, 1))
    if vu_khi:
        k = KIEM; b = np.cross(k["huong"], k["mat"]); n = len(O); T("sword_r", [k["nuom"], k["chan_kiem"]], .013, toi, 10); E("sword_r", k["nuom"], (.021,) * 3, thep); T("sword_r", [k["chan_kiem"] - b * .10, k["chan_kiem"] + b * .10], .008, thep, 8); T("sword_r", [k["chan_kiem"], k["mui"] - k["huong"] * .09, k["mui"]], [[.004, .025], [.004, .021], [.001, .002]], thep, 8, up=k["mat"]); kiem = O[n:]
        k = KHIEN; w = np.cross(k["n"], k["u"]); y = np.linspace(-.5, .5, 14); r = np.interp(y, [-.5, -.42, -.25, 0, .25, .5], [.02, .20, .36, .46, .50, .50]); x = np.linspace(-1, 1, 9)
        o = grid("NM", (k["c"] + k["u"] * (y * k["cao"])[:, None])[:, None] + w * (x * (r * k["rong"])[:, None])[..., None] - k["n"] * (k["cong"] * np.abs(x) ** 1.3 * (r / .5)[:, None])[..., None], thep, thick=.012); rigid(o, "shield_l"); o.name = "NM_khien"; O = [o for o in O if o not in kiem]
        for q in bpy.context.view_layer.objects: q.select_set(q in kiem)
        bpy.context.view_layer.objects.active = kiem[0]; bpy.ops.object.join(); kiem[0].name = "NM_kiem"; r = [kiem[0], o]
    else: r = []
    for q in bpy.context.view_layer.objects: q.select_set(q in O)
    bpy.context.view_layer.objects.active = O[0]; bpy.ops.object.join(); O[0].name = "NM_nguoi"
    for p in O[0].data.polygons: p.use_smooth = True
    return [O[0]] + r


if __name__ == "__main__":
    reset(); o = nguoi_mau(); rig = khung_xuong()
    for x in o: x.parent = rig; m = x.modifiers.new("Armature", "ARMATURE"); m.object = rig
    bpy.ops.wm.save_as_mainfile(filepath=sys.argv[sys.argv.index("--") + 1]); print("NGUOI MAU", sum(len(x.data.polygons) for x in o), "mat")
