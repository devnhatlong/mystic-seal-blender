"""Do katana hai tay:  python chay.py katana.py --deo
In: dau can va mui (truc rieng), mat cat can o hai cho tay nam, lech so voi katana va vo cua samurai, luoi nam trong vo, khe ho (mm, am = dam vao) cua kiem da tra vao vo va cua vo toi da nguoi mac dinh o vai khung cua bo dong tac tay khong. Doc parts/katana.blend, khong ghi gi."""
from katana import *
TU_THE = [("the goc", 0), ("TN_TayKhong_DungTho", 0), ("TN_TayKhong_DungTho", 45), ("TN_TayKhong_Di", 0), ("TN_TayKhong_Di", 14), ("TN_TayKhong_Chay", 4), ("TN_TayKhong_Chay", 14), ("TN_TayKhong_Ngoi", 0), ("TN_TayKhong_NgoiDi", 7)]
CHIA = {"can": lambda z: (z < .065) & (z > -.165), "4 cm can them": lambda z: z <= -.165, "tsuba": lambda z: (z >= .065) & (z < .0725)}          # phan cua kiem do rieng (luoi nam trong vo nen do vo la du); "4 cm can them" = doan dai hon katana samurai


def tam_giac(o): me = o.data; me.calc_loop_triangles(); f = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", f); return f.reshape(-1, 3)
def cay(P, F): return BVHTree.FromPolygons(P.tolist(), F.tolist())
def day_mat(P, F, buoc=.004):
    """Rai diem tren mat luoi (dinh + diem trong tam giac) de canh dai cua ban thap khong bi bo sot."""
    R = [P]
    for T in P[F]:
        k = int(max(np.linalg.norm(T[1] - T[0]), np.linalg.norm(T[2] - T[0]), np.linalg.norm(T[2] - T[1])) / buoc)
        if k > 1: i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1)); i, j = i[i + j <= k] / k, j[i + j <= k] / k; R.append(T[0] + i[:, None] * (T[1] - T[0]) + j[:, None] * (T[2] - T[0]))
    return np.vstack(R)


def trong(B, q):
    """Diem q nam trong khoi: dem giao cat theo 5 huong (phap tuyen mat gan nhat hay sai o khe ngon tay)."""
    n = 0
    for h in ((.3, .5, .8), (-.7, .2, .4), (.1, -.9, .3), (.6, -.3, -.7), (-.4, .6, -.6)):
        o, dem, h = Vector(q), 0, Vector(h).normalized()
        while (x := B.ray_cast(o, h)[0]) is not None and dem < 60: dem += 1; o = x + h * 1e-5
        n += dem % 2
    return n >= 3


def khe(B, F, top, ten, Q):
    """(khe ho nho nhat co dau, phan than gan nhat, diem)."""
    r = []
    for q in Q: c, _, f, d = B.find_nearest(Vector(q)); r.append((d, f))
    d = np.array([x for x, _ in r]); i = np.nonzero(d < .15)[0]; s = d.copy(); s[i] = [-d[j] if trong(B, Q[j]) else d[j] for j in i]; j = int(s.argmin()); return s[j] * 1000, ten[top[F[r[j][1]][0]]], Q[j]


def do():
    import don_danh as DD
    reset(); M = nap_mon(); C = {o.name.split(".")[0]: o for o in nap(SAMU, "vu_khi")}; R = {m: np.array(mt(m).inverted()) for m in M}; ap = lambda T, P: P @ T[:3, :3].T + T[:3, 3]; P = {m: ap(R[m], verts(o)) for m, o in M.items()}; F = {m: tam_giac(o) for m, o in M.items()}; cu = {"kiem": ap(R["kiem"], verts(C["SM_KATANA"])), "vo": ap(R["vo"], verts(C["SAM_saya"]))}
    k = P["kiem"]; a, b = k[k[:, 2].argmin()], k[k[:, 2].argmax()]; ac, bc = cu["kiem"][cu["kiem"][:, 2].argmin()], cu["kiem"][cu["kiem"][:, 2].argmax()]
    print("DAU CAN z %.4f m (samurai %.4f), lech truc x %+.1f mm; MUI z %.4f (samurai %.4f), x %+.1f mm (samurai %+.1f); dai tong %.4f m" % (a[2], ac[2], a[0] * 1000, b[2], bc[2], b[0] * 1000, bc[0] * 1000, b[2] - a[2]))
    def cat(Q, FF, z):          # be ngang x, y cua mat cat tai z (giao tuyen cua cac canh)
        E = np.concatenate([FF[:, [0, 1]], FF[:, [1, 2]], FF[:, [2, 0]]]); p, q = Q[E[:, 0]], Q[E[:, 1]]; i = (p[:, 2] - z) * (q[:, 2] - z) < 0; t = ((z - p[i, 2]) / (q[i, 2] - p[i, 2]))[:, None]; X = p[i] + (q[i] - p[i]) * t; return np.ptp(X[:, 0]) * 1000, np.ptp(X[:, 1]) * 1000, X[:, 0].min() * 500 + X[:, 0].max() * 500
    Fc = tam_giac(C["SM_KATANA"]); print("MAT CAT CAN (rong x day, tam x, mm):", "  ".join("z %+.3f: %.1f x %.1f, %+.1f" % (z, *cat(k, F["kiem"], z)) for z in (.04, 0, TAY_TRAI, -.185)), " | samurai:", "  ".join("z %+.3f: %.1f x %.1f, %+.1f" % (z, *cat(cu["kiem"], Fc, z)) for z in (.04, 0, -.140)))
    def lech(A, B): T = KDTree(len(B)); [T.insert(p, i) for i, p in enumerate(B)]; T.balance(); return max(T.find(p)[2] for p in A) * 1000
    for ten, A, B in (("luoi + habaki (z > .0725)", k[k[:, 2] > .0725], cu["kiem"][cu["kiem"][:, 2] > .0725]), ("tsuba + seppa + fuchi (.0517 < z < .0725)", k[(k[:, 2] > .0517) & (k[:, 2] < .0725)], cu["kiem"][(cu["kiem"][:, 2] > .0517) & (cu["kiem"][:, 2] < .0725)]), ("vo kiem", P["vo"], cu["vo"])): print("SO VOI SAMURAI  %-44s %d / %d dinh, lech lon nhat %.4f mm" % (ten, len(A), len(B), max(lech(A, B), lech(B, A))))
    # luoi trong vo: ban thap chi co long vo sau 3 cm, nen coi vach trong la mat ngoai lui vao 2 mm go
    K = R["vo"] @ tra_kiem() @ np.array(mt("kiem")); S = day_mat(k, F["kiem"]); q = ap(K, S); l = q[(S[:, 2] > .0975) & (q[:, 2] > 0)]; z = np.linspace(.10, ZY, 60); g = ap(K, np.stack([(moc_luoi(z)[0] + moc_luoi(z)[3]) / 2, 0 * z, z], 1)); B = cay(P["vo"], F["vo"]); vach = min(B.find_nearest(Vector(p))[3] for p in l[l[:, 2] > .032]) * 1000
    lap = (((np.abs(l[:, 0] - cong_vo(l[:, 2])) / (va(l[:, 2]) - .002)) ** 2.25 + (np.abs(l[:, 1]) / (vb(l[:, 2]) - .002)) ** 2.25) ** (1 / 2.25)).max(); t = q[(S[:, 2] > .0709) & (S[:, 2] < .0712)]; t = t[(np.abs(t[:, 0]) < .0235) & (np.abs(t[:, 1]) < .0155)]; lun = (t[:, 2] - P["vo"][:, 2].min()) * 1000
    print("LUOI TRONG VO: mui cach day vo %.1f mm; tam ban luoi lech truc vo x %+.1f .. %+.1f, y %+.1f .. %+.1f mm; lap long vo toi da %.2f (1 = cham vach go day 2 mm); cach mat ngoai vo it nhat %.1f mm; mat tsuba an vao mieng vo %.1f .. %.1f mm (tsuba day 5)" % ((LV - q[:, 2].max()) * 1000, *[f((g[:, 0] - cong_vo(g[:, 2])) * 1000) for f in (min, max)], *[f(g[:, 1] * 1000) for f in (min, max)], lap, vach, lun.min(), lun.max()))
    # khe ho toi nguoi
    T = nap(NGUOI, "than"); rig = khung_xuong(); G0 = tra_kiem() @ np.array(mt("kiem")); deo = {t: ap(G0, S[f(S[:, 2])]) for t, f in CHIA.items()}; deo["vo"] = ap(np.array(mt("vo")), day_mat(P["vo"], F["vo"])); tay_ = ap(np.array(mt("kiem")), S[S[:, 2] < -.05]); Bx = lambda b: np.array(rig.data.bones[b].matrix_local)
    for o in T: [o.modifiers.remove(m) for m in list(o.modifiers)]; m = o.modifiers.new("A", "ARMATURE"); m.object = rig; o.parent = rig
    ten = sorted({g.name for o in T for g in o.vertex_groups}); top = np.concatenate([[max(((e.weight, ten.index(o.vertex_groups[e.group].name)) for e in v.groups), default=(0, 0))[1] for v in o.data.vertices] for o in T])
    for t, f in TU_THE + [("TN_DungTho", 0)]:
        G = None
        if t != "the goc": G = DD.don_da_tinh(t)["G"]; G = G[f % len(G)]; dat_the(rig, G)
        bpy.context.view_layer.update(); dg = bpy.context.evaluated_depsgraph_get(); VV, FF, n = [], [], 0
        for o in T:
            e = o.evaluated_get(dg); me = e.to_mesh(); v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3).astype(float); me.calc_loop_triangles(); w = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", w); W = np.array(e.matrix_world); VV.append(ap(W, v)); FF.append(w.reshape(-1, 3) + n); n += len(v); e.to_mesh_clear()
        VV, FF = np.vstack(VV), np.vstack(FF); B = cay(VV, FF); X = lambda b: np.array(rig.pose.bones[b].matrix) @ np.linalg.inv(Bx(b)); r = []
        if t != "TN_DungTho": D = X("scabbard"); r = [(m, *khe(B, FF, top, ten, ap(D, q))) for m, q in deo.items()]
        else: D = X("scabbard"); r = [("vo", *khe(B, FF, top, ten, ap(D, deo["vo"]))), ("duoi can trong tay phai (z < -5 cm)", *khe(B, FF, top, ten, ap(X("sword_r"), tay_)))]
        print("KHE HO %-20s %3d  " % (t, f) + "  ".join("%s %.1f mm (%s, cao %.2f)" % (m, d, b, p[2]) for m, d, b, p in r))
