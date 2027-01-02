"""python chay.py xem_dong.py <anh ra> <goc nhin: truoc,cheo,phai,trai,sau> TEN:f,f,f ... : hang anh dat xam (Workbench), moi dong tac mot hang."""
import sys; from bo_dung import *; import don_danh as DD
A = sys.argv[sys.argv.index("--") + 1:]; RA, NHIN, DS = A[0], A[1], A[2:]
Z = np.load(next(p for p in (os.path.join(HERE, "..", d, "mau_than.npz") for d in ("nguoi_mac_dinh", "")) if os.path.exists(p))); TEN_ = [str(n) for n in Z["ten"]]; W = Z["W"]; VX = Z["V"]; F_ = Z["F"].tolist()
def than(G): P = np.zeros_like(VX); [np.add(P, W[:, j:j + 1] * ((VX - GOC[n]) @ G[n][0].T + G[n][1]), out=P) for j, n in enumerate(TEN_)]; return P
d = {"truoc": (0, -1, .08), "cheo": (-.75, -1, .22), "cheo_t": (.75, -1, .22), "phai": (-1, 0, .05), "trai": (1, 0, .05), "sau": (.25, 1, .15)}[NHIN]; s = reset(); hang = []
def mau(n, c): m = bpy.data.materials.new(n); m.diffuse_color = (*c, 1); return m
da, kim, kh, san = mau("da", (.62, .52, .44)), mau("kim", (.2, .35, .6)), mau("kh", (.55, .13, .1)), mau("san", (.25, .27, .25)); canh_ = mau("canh", (.95, .75, .1)); f = don(V(*d)); ph = don(np.cross(V(0, 0, 1), f)); B_ = 1.35
tong = max(len(x.split(":")[1].split(",")) for x in DS)
for h, x in enumerate(DS):
    t, K = x.split(":"); D = DD.DON[t]; Gs = DD.rieng(D); q = D["the"]; g0 = DD.duong_goc(D, Gs)
    for i, k in enumerate(K.split(",")):
        k = float(k); G = DD._doi2(Gs[int(round(k * 4))], -DD.v3(g0[int(k)])); o_ = ph * (B_ * i) ; P = than(G) + o_ + V(0, 0, -2.15 * h); o = mesh("than", P, F_, da); [setattr(p, "use_smooth", True) for p in o.data.polygons]; L_ = o_ + V(0, 0, -2.15 * h)
        if not DD.la_khong(q):
            R, p = G["sword_r"]; fn = lambda y: p + R @ (y - GOC["sword_r"]) + L_; c, u = KIEM["chan_kiem"], KIEM["huong"]; tube("k", [fn(c - u * .22), fn(c)], .014, 8, mat=kh); tube("k", [fn(c), fn(c + u * .72)], .013, 6, mat=kim); R2, p2 = G["shield_l"]; c2, n2 = KHIEN["c"], KHIEN["n"]; fn2 = lambda y: p2 + R2 @ (y - GOC["shield_l"]) + L_; tube("k", [fn2(c2 - n2 * .01), fn2(c2 + n2 * .01)], .245, 28, mat=kh)
        if "giao" in D: R, p = G["sword_r"]; g_ = lambda m_: p + R @ (KIEM["tam"] + KIEM["huong"] * (m_ - GIAO["tam"]) - GOC["sword_r"]) + L_; tube("k", [g_(0.), g_(GIAO["dai"] - GIAO["luoi"])], .0155, 10, mat=kh); tube("k", [g_(GIAO["dai"] - GIAO["luoi"]), g_(GIAO["dai"])], .012, 6, mat=kim)
        if D.get("katana"):
            R, p = G["sword_r"]; u, e_ = KIEM["huong"], -cheo(KIEM["huong"], KIEM["mat"]); g_ = lambda m_, c_=0.: p + R @ (KIEM["tam"] + u * m_ + e_ * c_ - GOC["sword_r"]) + L_; tube("k", [g_(-.205), g_(.064)], .0135, 10, mat=kh); tube("k", [g_(.064), g_(.070)], .038, 16, mat=kh); tube("k", [g_(.07), g_(.50, .004), g_(.964, -.012)], .009, 6, mat=kim); tube("k", [g_(.07, .014), g_(.50, .018), g_(.940, .004)], .004, 6, mat=canh_)
        m = mesh("san", [o_ + V(0, 0, -2.15 * h) + ph * a + don(np.cross(ph, V(0, 0, 1))) * b for a, b in ((-.62, -.9), (.62, -.9), (.62, .9), (-.62, .9))], [(0, 1, 2, 3)], san)
w = B_ * tong; hh = 2.15 * len(DS); cam = bpy.data.objects.new("c", bpy.data.cameras.new("c")); s.collection.objects.link(cam); cam.data.type = "ORTHO"; cam.data.ortho_scale = max(w, hh); tam = ph * (B_ * (tong - 1) / 2) + V(0, 0, 1.0 - 2.15 * (len(DS) - 1) / 2); cam.location = Vector(tam + f * 20); cam.rotation_euler = Vector(-f).to_track_quat("-Z", "Y").to_euler(); cam.data.clip_end = 100; s.camera = cam
s.render.engine = "BLENDER_WORKBENCH"; s.display.shading.light = "STUDIO"; s.display.shading.color_type = "MATERIAL"; s.display.shading.show_cavity = True; s.display.shading.show_shadows = True; s.render.resolution_x = int(230 * tong); s.render.resolution_y = int(230 * tong * hh / w); s.render.resolution_percentage = 100; s.render.filepath = RA; bpy.ops.render.render(write_still=True); print("ANH", RA)
