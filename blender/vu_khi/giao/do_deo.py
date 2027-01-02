"""Do khe ho cua giao khi deo sau lung:  python chay.py giao.py --deo [--tim]
Dung nguoi mac dinh va samurai (parts/ cua ho) o vai khung cua cac dong tac tay khong, treo giao theo DEO trong giao.py, in khoang cach nho nhat toi tung mon va do cao chan sat.   --tim: do luon cho gan nhat (y cua DEO["qua"]) cho vai do nga va vi tri ngang."""
from giao import *
SAMU, NGUOI = os.path.join(NV, "samurai"), os.path.join(NV, "nguoi_mac_dinh"); HO = .012


def do():
    import don_danh as DD
    reset(); g = nap(HERE, "giao")[0]; T = np.linalg.inv(dat_tay()); P = np.c_[verts(g), np.ones(len(g.data.vertices))] @ T.T; t = np.arange(16) / 16 * 2 * PI; Z = np.arange(.13, 1.75, .015); P = np.concatenate([P[:, :3], np.stack([R0 * np.cos(t)[None].repeat(len(Z), 0), R0 * np.sin(t)[None].repeat(len(Z), 0), Z[:, None].repeat(16, 1)], 2).reshape(-1, 3)]); bpy.data.objects.remove(g)
    mon = {"nguoi": nap(NGUOI, "than") + nap(NGUOI, "toc")}; [mon.update({k: nap(SAMU, k)}) for k in ("mu", "khan", "giap", "sode", "vat", "vu_khi", "tay", "chan")]; W = mon.pop("vu_khi"); mon["vo kiem"] = [o for o in W if o.name.startswith("SAM_saya")]; khien = [o for o in W if o.name.startswith("SM_KHIEN")]; kiem = [o for o in W if o.name.startswith("SM_KATANA")]; rig = khung_xuong()
    for o in [o for q in mon.values() for o in q]: [o.modifiers.remove(m) for m in list(o.modifiers)]; m = o.modifiers.new("A", "ARMATURE"); m.object = rig; o.parent = rig
    J = json.load(open(os.path.join(SAMU, "fbx", "cho_deo.json"))); F = np.diag([1., -1, 1, 1]); B = lambda b: np.array(rig.data.bones[b].matrix_local); X = lambda b: np.array(rig.pose.bones[b].matrix)
    def treo(k, b): j = J[k]; M = np.eye(4); M[:3, :3] = np.array(j["truc"]).T; M[:3, 3] = np.array(j["cho"]) / 100; return X(j["xuong"]) @ F @ M @ F @ np.linalg.inv(B(b))
    def cay(o, M=None):
        dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg); me = e.to_mesh(); me.calc_loop_triangles(); v = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3).astype(float); f = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("vertices", f); M = np.array(e.matrix_world) if M is None else M; v = v @ M[:3, :3].T + M[:3, 3]; e.to_mesh_clear(); return BVHTree.FromPolygons(v.tolist(), f.reshape(-1, 3).tolist())
    def gan_(cs, Q): return min(((c.find_nearest(Vector(q))[3] or 9) if True else 9, i) for c in cs for i, q in enumerate(Q))
    KH = [("TN_TayKhong_DungTho", 0), ("TN_TayKhong_DungTho", 45), ("TN_TayKhong_Di", 0), ("TN_TayKhong_Di", 14), ("TN_TayKhong_Chay", 4), ("TN_TayKhong_Chay", 14), ("TN_TayKhong_Ngoi", 0), ("TN_TayKhong_NgoiDi", 7)]
    for i, (ten, f) in enumerate(KH):
        G = DD.don_da_tinh(ten)["G"]; dat_the(rig, G[f % len(G)]); bpy.context.view_layer.update(); C = {k: [cay(o) for o in q] for k, q in mon.items()}; C["can katana"] = [cay(o, treo("kiem", "sword_r")) for o in kiem]; C["khien"] = [cay(o, treo("khien", "shield_l")) for o in khien]; D = X(DEO["xuong"]) @ np.linalg.inv(B(DEO["xuong"])); ngoai = [k for k in C if k != "khien"]
        def dat(M): W = D @ M; return P @ W[:3, :3].T + W[:3, 3], W
        if i == 0 and "--tim" in AR:          # di tu ngoai vao: moi buoc tien dung bang khe ho con thua, nen khong bao gio dam xuyen
            for nhom, ks in (("than + giap", ngoai), ("them khien", list(C))):
                for xo in (-.13, -.09, -.05):
                    for ng in (-6., -3., 0., 3., 6.):
                        DEO["nga"] = ng; DEO["qua"][0] = xo; DEO["qua"][1] = .60
                        for _ in range(25):
                            Q, _w = dat(dat_lung()); d = min((gan_(C[k], Q)[0], k) for k in ks)
                            if d[0] - HO < .0008: break
                            DEO["qua"][1] -= (d[0] - HO) * .98
                        Q, _w = dat(dat_lung()); print("%-12s ngang %+.2f nga %+.0f: y = %.3f  cham %s; khien %.3f; chan sat cao %.3f, cach lung: z1.4 %.3f" % (nhom, xo, ng, DEO["qua"][1], d[1], gan_(C["khien"], Q)[0], Q[:, 2].min(), DEO["qua"][1]))
            return
        Q, W_ = dat(dat_lung()); z = W_[:3, 2]; r = {}
        for k in C: d, j = gan_(C[k], Q); r[k] = d
        g_ = BVHTree.FromPolygons(Q[:1].tolist() * 3, [(0, 1, 2)]); xuyen = [k for k in C for c in C[k] if any((h := c.ray_cast(Vector(W_[:3, 3]), Vector(z), DAI))[0] is not None for _ in (0,))]
        print("%-22s %3d  nghieng %.1f do, chan sat cao %.3f, mui cao %.3f | %s%s" % (ten, f, math.degrees(math.acos(min(1, abs(z[2])))), Q[:, 2].min(), Q[:, 2].max(), "  ".join("%s %.1f" % (k, d * 100) for k, d in r.items()), "  | TRUC CAN XUYEN QUA: " + ", ".join(sorted(set(xuyen))) if xuyen else ""))
