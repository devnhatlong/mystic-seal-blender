"""Katana hai tay va vo kiem: dung y thanh katana cua samurai (luoi, habaki, seppa, tsuba, fuchi), chi co can dai hon 4 cm cho hai tay nam. Mon roi, nhan vat nao tren bo xuong chung cung cam duoc, khong dinh vao giap hay dai lung cua ai.
  python chay.py katana.py             dung ban cao + ban thap, nuong tex/katana_{BC,N,ORM}.png (mot bo anh cho ca kiem va vo), luu parts/katana.blend (the goc: kiem trong tay phai, vo ben hong trai) va katana.blend (dung thang canh nhau de xem)
  python chay.py katana.py --xuat      fbx/katana.fbx, fbx/vo_katana.fbx, fbx/vat_lieu.json, fbx/cho_deo.json cho Unreal (doc parts/katana.blend)
  python chay.py katana.py --deo       do: dau can, mui, so voi katana cua samurai, luoi nam trong vo, khe ho toi nguoi mac dinh khi deo
  python chay.py katana.py --anh       anh thu vao anh/_*.png (them --cao: chup ban cao, khong nuong; --co=1024: nuong nho cho nhanh; --xem: chup ban da luu; --xep: chi dem tam giac va xep UV)
Hinh va vat lieu muon thang tu nhan_vat/samurai/bo_phan/vu_khi.py (sua luoi hay vo o do thi chay lai file nay); rieng o day: can_quan() va can_thap() cho can dai, cach chia o UV, cho xuat.
Truc rieng khi dung hinh:  kiem: z doc can -> mui, 0 = giua long ban tay phai, x = phia luoi ben (KATANA["canh"]), y = mat ben (KIEM["mat"]);  vo: z tu mieng -> mui, x = phia luoi ben khi tra kiem (ngua len troi), y = mat ngoai.
Hai tay nam: giua long ban tay phai o z = 0, ban tay trai o z = TAY_TRAI, duoi can o CAN_SAU. Tu tsuba tro len khong duoc doi: don danh, vet chem, vo kiem deu tinh theo do.
Xuat: kiem theo truc xuong sword_r, vo theo truc xuong scabbard, nen trong Unreal gan vao xuong do voi bien doi bang khong la dung cho. cho_deo.json, muc "kiem" = kiem da tra vao vo, tinh theo xuong scabbard.
Cho tim nhan_vat: ../../nhan_vat; dang lam o thu muc nhap thi dat bien moi truong NHAN_VAT tro toi thu muc that (chi doc)."""
import os, sys, json, math
HERE = os.path.dirname(os.path.abspath(__file__)); NV = os.environ.get("NHAN_VAT") or os.path.normpath(os.path.join(HERE, "..", "..", "nhan_vat")); SAMU, NGUOI = os.path.join(NV, "samurai"), os.path.join(NV, "nguoi_mac_dinh"); sys.path[:0] = [SAMU, os.path.join(SAMU, "bo_phan")]
import bo_dung as BD, vat_lieu as VL, vu_khi as VK
from vu_khi import *
HERE = os.path.dirname(os.path.abspath(__file__)); TEX, PARTS, ANH, FBX = (os.path.join(HERE, d) for d in ("tex", "parts", "anh", "fbx")); [os.makedirs(d, exist_ok=True) for d in (TEX, PARTS, ANH, FBX)]
for _m in (BD, VL, VK): _m.TEX, _m.PARTS, _m.ANH = TEX, PARTS, ANH          # moi thu ghi ra deu nam trong thu muc nay, khong bao gio ghi vao nhan_vat
CO = int(lay("co", ["2048"])[0]); TEN = dict(kiem="SM_KATANA", vo="SM_VO_KATANA"); XUONG = dict(kiem="sword_r", vo="scabbard")

# ================================================================== can dai cho hai tay (met, z tinh tu giua long ban tay phai)
CAN_SAU, TAY_TRAI = -.205, -.140                                   # duoi can (samurai: -.165); giua long ban tay trai
DZ = CAN_SAU - KATANA["can_sau"]; PQ0, DOAN0 = VK.PQ, VK.ZW1 - VK.ZW0          # do dai them, buoc quan va doan quan day cua katana samurai
ZW0, ZK = VK.ZW0 + DZ, CAN_SAU; PQ = (DOAN0 - DZ) / (DOAN0 / PQ0 + 2)          # them dung HAI o thoi: buoc quan rong them 1,5 %, hai dau can (sat fuchi, sat kashira) giu y nhip quan cu
MENUKI = tuple(ZW0 + (k + f) * PQ for k, f in ((6, .379), (7, .368)))          # (mat +y, mat -y): lui vao khoang trong giua hai ban tay, lech nhau mot o thoi, cung vi tri trong o thoi nhu ban samurai
VK.ZW0, VK.ZK, VK.PQ = ZW0, ZK, PQ; VK.PF_K = [(z + DZ, k, d) for z, k, d in VK.PF_K]; VK.KATANA["can_sau"] = CAN_SAU          # kashira() cua samurai doc cac so nay


def can_quan():
    """can_quan() cua samurai, doan quan dai hon: cung mat cat, cung soi, cung da ca; khac so vong luoi va cho dat menuki."""
    m, n = int(round(940 * (ZW1 - ZW0) / DOAN0)), 300; z = np.linspace(ZW0, ZW1, m); sg = np.arange(n) / n; t = sg * 2 * PI          # sg = 0: giua mat +y, .25: phia +x (luoi ben)
    ph = np.linspace(0, 2 * PI, 2001); cv = np.stack([RA * np.sin(ph), RB * np.cos(ph)], 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cv, axis=0), axis=1))]; CV = L[-1]; ph = np.interp(sg * CV, L, ph); dv = np.stack([np.sin(ph), np.cos(ph)], 1); nx = nm(np.stack([np.sin(ph) / RA, np.cos(ph) / RB], 1))
    Z, S = np.meshgrid(z, sg, indexing="ij"); near = np.round(2 * S) / 2; du = (S - near) / .25; T = np.tanh(2.15 * du) / np.tanh(2.15); Gs = near + .25 * T; cheo_ = 1 / (1 + (PQ * .25 * 2.15 / np.cosh(2.15 * du) ** 2 / (.25 * CV)) ** 2) ** .5          # Gs: do doc cua soi; cheo_: cos goc nghieng
    hw = PQ / 4 * (1.0 - .16 * np.exp(-(du / .34) ** 2)); TD = .00155; v_, top = {}, {}
    for d in (1, -1): k = np.round((Z - ZW0 - d * PQ * Gs) / PQ); v_[d] = (Z - ZW0 - d * PQ * Gs - k * PQ) / hw; top[d] = k
    mat = np.where(np.abs(near - .5) < .1, 1, 0); j = np.round((Z - ZW0) / PQ - .5 * mat); tren = np.where((j + mat) % 2 == 0, 1, -1); pr = lambda v: np.sqrt(np.clip(1 - np.abs(v) ** 5, 0, 1)); H = np.full(Z.shape, -1.); So = np.zeros(Z.shape); Br = np.zeros(Z.shape)
    for d in (1, -1):
        v, o_ = v_[d], v_[-d]; tr = tren == d; gan = np.exp(-(du / .55) ** 2); nang = ss(1.25, .35, np.abs(o_)) * gan; song = np.exp(-(v / .45) ** 2) * np.exp(-(du / .30) ** 2); h = TD * pr(v) * np.where(tr, 1., 1 - .30 * nang) + np.where(tr, .0011 * nang + .0004 * song * nang, 0) * pr(v) ** .5
        al = (S * CV * 1.12 + 0 * Z) / cheo_; c4 = (v + 1) * 2.5; col = np.floor(c4).clip(0, 4); fr = c4 - col; st = al / .00190 + np.where(col % 2 == 0, fr, 1 - fr) * .85 + top[d] * .37; br = np.abs(np.sin(PI * st)) ** .6 * np.clip(np.sin(PI * fr.clip(0, 1)), 0, 1) ** .45; h = h + .00026 * (br - .6) * pr(v); ok = (np.abs(v) < 1) & (h > H); H = np.where(ok, h, H); So = np.where(ok, .5 + .5 * np.sin(top[d] * 12.9898 * d + d * 3.1), So); Br = np.where(ok, br, Br)
    # menuki: hai manh vang dup noi hinh ba cum la gio, nam lech hai mat
    gc = lambda a: (a + .5) % 1 - .5; mk = np.zeros(Z.shape)
    for c, zc in zip((0., .5), MENUKI):
        x, y = gc(S - c) * CV, Z - zc
        for a, x0, y0, l, w in ((.25, .0005, -.010, .011, .0030), (-.25, -.0008, .001, .012, .0034), (.18, .0006, .0115, .010, .0028)): u, q = (y - y0) * math.cos(a) + (x - x0) * math.sin(a), (x - x0) * math.cos(a) - (y - y0) * math.sin(a); e = (u / l) ** 2 + (q / (w * (1 - .35 * u / l).clip(.4, 1.5))) ** 2; mk = np.maximum(mk, np.sqrt(np.clip(1 - e, 0, 1)) * (1 - .30 * np.exp(-(q / .00045) ** 2)))
    nang = .0019 * mk; skin = H < 0; P3 = np.stack([np.sin(t)[None].repeat(m, 0) * CV / 2 / PI, np.cos(t)[None].repeat(m, 0) * CV / 2 / PI, Z], -1); q = skin & (mk < .05); h0 = np.zeros(Z.shape); F1, F2, I = cells(P3[q], 1 / .00155, 5); h0[q] = .00062 * np.sqrt(np.clip(1 - (F1 / (.48 + .22 * I)) ** 2, 0, 1)); H = np.where(skin, h0 - .00005 + np.where(mk > .05, .00025, 0), H); vg = skin & (mk > .05); base = nang * np.where(skin, 1., .62)
    R_ = np.stack([RA * dv[:, 0], RB * dv[:, 1]], 1); lui = TD + .00035; X = np.concatenate([(R_[None] * phinh(z)[:, None, None] + nx[None] * (H + base - lui)[..., None]) + np.stack([cong_can(z), 0 * z], 1)[:, None], Z[..., None]], 2); o = vo("can_h", X, nap=False); paint(o, "da_", (skin & ~vg).ravel() * 1.); paint(o, "vang_", vg.ravel() * 1.); paint(o, "sac_", So.ravel())
    khe = np.where(skin, 0, .55 * (1 - Br) * 1.); kk = np.min([np.where(np.abs(v_[d]) < 1, 1 - np.abs(v_[d]), 9) for d in (1, -1)], 0); mep = np.where(skin, ss(1.45, 1.02, np.minimum(np.abs(v_[1]), np.abs(v_[-1]))) * .8 * ~vg, ss(.14, .02, kk) * .5); mon(o, nho=1.8, to=7., canh=.9, khe=.9, them=np.maximum(khe * .55, mep).ravel()); o.data.materials.append(lua_quan()); return o


def can_thap():
    """can_thap() cua samurai voi doan quan dai hon (12 vong thay 10, deu khoang cach nhu cu)."""
    n = 22; K = [(ZW0 - .0117, .30, 0), (ZW0 - .0108, .78, 0), (ZW0 - .0088, .95, .0002), (ZW0 - .0045, 1.045, .0008), (ZW0 + .0020, 1.05, .0014)]; W = [(q, float(phinh(np.array(q))), -.0004) for q in np.linspace(ZW0 + .0032, .0512, 12)]; F = [(.0518, 1.045, .0012), (.0640, 1.06, .0013), (.0648, 1.06, .0008), (.0648, .7, 0)]; return sac(vo("can_l", dau_can(0, K + W + F, n, PI / 22), nap=True), 50)


VK.can_quan, VK.can_thap = can_quan, can_thap          # dung_kiem() cua samurai goi hai ham nay


# ================================================================== dung, xep UV, nuong
MAT_DO = dict(kiem=(1.25, 1.9, 1.6, 2.1, 2.3), vo=(1.75, 1.75, 1.8, 1.8, 1.7, 1.8))          # mat do diem anh tung nhom theo thu tu dung (kiem: luoi, habaki, seppa, tsuba, can; vo: than, kurikata, day 1, day 2, vong no, nut). Luoi de nguyen mot dai nen dai het be ngang anh, cac mon khac lap cho con lai
def cat_uv(o, z0):
    """Cat dao UV cua ban thap tai vong z = z0 (phan tren nhay sang cho khac) de vo dai khong ep nho ca bo anh."""
    me = o.data; P = verts(o); u = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2); v = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", v)
    for p in me.polygons:
        r = range(p.loop_start, p.loop_start + p.loop_total)
        if P[v[r], 2].mean() > z0: u[r, 1] += 3.
    me.uv_layers.active.data.foreach_set("uv", u.ravel()); return o


def dung_hinh():
    dung_kiem(); dung_vo(); [g.update(k=k, ten=g["lo"][0].name.split(".")[0]) for m, K in MAT_DO.items() for g, k in zip([g for g in G if g["mon"] == m], K, strict=True)]; cat_uv(next(o for g in G for o in g["lo"] if o.name.startswith("than_l")), DA1)          # cat ngay mep boc da, duoi vong chi do
    for m in TEN: print("%.0fs %s: thap %d, cao %d tam giac" % (time.time() - T0, m, sum(tris(o) for g in G if g["mon"] == m for o in g["lo"]), sum(tris(o) for g in G if g["mon"] == m for o in g["hi"])), [(o.name, tris(o)) for g in G if g["mon"] == m for o in g["lo"]])


def nuong_bo(size, cage=.0040):
    """Nhu nuong() cua samurai: tach tung nhom ra xa roi nuong chung mot bo anh. Tra ve {mon: vat thap o truc rieng}."""
    L, H, so = [], [], list(TEN)
    for i, g in enumerate(G):
        for o in g["lo"]:
            ti_le(o, g["k"]); n = len(o.data.vertices); [o.data.attributes.new(a, "FLOAT", "POINT").data.foreach_set("value", np.full(n, x, np.float32)) for a, x in (("lech_", i * 1.6), ("mon_id", so.index(g["mon"])))]; o.data.materials.clear(); deform(o, lambda P, N: P + (i * 1.6, 0, 0)); L.append(o)
        for o in g["hi"]: o.location.x += i * 1.6; H.append(o)
    lo = join(L, "katana"); bpy.context.view_layer.update(); ph = xep(lo); print("thap %d, cao %d tam giac, phu UV %.2f" % (tris(lo), sum(tris(o) for o in H), ph)); mat_do(lo)
    if "--xep" in AR: sys.exit(0)
    nuong_anh(lo, H, "katana", size, cage, 40 if size > 1500 else 12, 6 if size > 1500 else 2); x, k = (np.empty(len(lo.data.vertices), np.float32) for _ in "ab"); lo.data.attributes["lech_"].data.foreach_get("value", x); lo.data.attributes["mon_id"].data.foreach_get("value", k); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); ra = {}
    for i, m in enumerate(so):
        o = copy(lo, TEN[m]); o.data.name = TEN[m]; bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[j] for j in np.nonzero(np.abs(k - i) > .5)[0]], context="VERTS"); bm.to_mesh(o.data); bm.free(); [o.data.attributes.remove(o.data.attributes[a]) for a in ("lech_", "mon_id")]; [o.data.color_attributes.remove(c) for c in list(o.data.color_attributes)]; o.data.update(); ra[m] = o
    bpy.data.objects.remove(lo); return ra


def mat_do(lo):
    """In so diem anh moi met cua tung nhom."""
    me = lo.data; me.calc_loop_triangles(); n = len(me.loop_triangles); vi, li = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32); me.loop_triangles.foreach_get("vertices", vi); me.loop_triangles.foreach_get("loops", li); u = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); P, Q = verts(lo)[vi].reshape(-1, 3, 3), u.reshape(-1, 2)[li].reshape(-1, 3, 2).astype(float); x = np.empty(len(me.vertices), np.float32); me.attributes["lech_"].data.foreach_get("value", x); g = np.round(x[vi[::3]] / 1.6).astype(int); a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1); e, f = Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]; b = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
    print("   diem anh / m:", "  ".join("%s %.0f" % (G[i]["ten"], CO * math.sqrt(b[g == i].sum() / a[g == i].sum())) for i in range(len(G))))


# ================================================================== anh thu
def nen_xem(w=1.):
    """Den trung tinh va nen xam de xem."""
    s = bpy.context.scene; BD._light(); s.world.node_tree.nodes["Background"].inputs[0].default_value = (.30, .30, .31, 1); s.world.node_tree.nodes["Background"].inputs[1].default_value = w; s.render.engine = "BLENDER_EEVEE"; s.eevee.taa_render_samples = 48; s.view_settings.view_transform = "AgX"; s.view_settings.look = "AgX - Medium High Contrast"; s.view_settings.exposure = .35


def may_anh(c, d, w, px, py):
    s = bpy.context.scene; cam = s.objects.get("may_anh") or bpy.data.objects.new("may_anh", bpy.data.cameras.new("may_anh"))
    if cam.name not in s.collection.objects: s.collection.objects.link(cam)
    d = Vector(d).normalized(); cam.data.type = "ORTHO"; cam.data.ortho_scale = w; cam.location = Vector(c) + d * 5; cam.rotation_euler = d.to_track_quat("Z", "Y").to_euler(); s.camera = cam; s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = px, py, 100; return cam


CANH_NHAU = V(.20, 0, .05)          # cho dat vo canh kiem khi xem (truc rieng cua kiem)
def chup(tien, vat):
    """Anh thu. vat = {mon: [cac vat o truc rieng]}; vo dat canh kiem, rieng anh tra_vo: kiem da tra vao vo."""
    nen_xem(); s = bpy.context.scene; s.render.image_settings.file_format = "PNG"; I = []; b = CANH_NHAU; K = np.linalg.inv(np.array(mt("vo"))) @ tra_kiem() @ np.array(mt("kiem"))
    for t, c, d, w, px, py in (("ca", (.08, 0, .385), (0, 1, 0), 1.28, 620, 1700), ("ca_sau", (.08, 0, .385), (0, -1, 0), 1.28, 620, 1700), ("can", (0, 0, -.065), (.25, 1, .05), .31, 620, 1500), ("can_sau", (0, 0, -.065), (.35, -1, .05), .31, 620, 1500), ("can_canh", (0, 0, -.065), (1, .25, -.1), .31, 620, 1500), ("duoi", (0, 0, -.185), (.5, .6, -.9), .08, 800, 800), ("tsuba", (0, 0, .07), (.3, .5, 1), .13, 900, 900), ("mui", (-.083, 0, .905), (.1, 1, .1), .16, 700, 1100),
                              ("vo_day", b + (.01, 0, .15), (-.2, 1, 0), .33, 620, 1500), ("vo_mieng", b + (0, 0, .02), (.3, .8, -1), .12, 900, 900), ("vo_duoi", b + (0, 0, .88), (.3, 1, .35), .22, 700, 1100), ("tra_vo", b + (0, 0, .36), (.1, 1, 0), 1.34, 560, 1800), ("tra_can", b + (0, 0, -.02), (.35, 1, -.25), .36, 620, 1500)):
        if CHUP and t not in CHUP: continue
        tra = t.startswith("tra")
        for m, ds in vat.items():
            for o in ds: o.matrix_world = Matrix((np.array(Matrix.Translation(b)) @ (K if m == "kiem" else np.eye(4))).tolist()) if tra or m == "vo" else Matrix()
        may_anh(c, d, w, px, py); s.render.filepath = os.path.join(ANH, "_%s_%s.png" % (tien, t)); bpy.ops.render.render(write_still=True); I.append(s.render.filepath)
    print("ANH", *I, sep="\n  ")


# ================================================================== luu, xuat
def nap(thu_muc, part):
    """Lay cac vat trong <thu muc>/parts/<part>.blend (the goc), anh lay trong tex/ canh parts/."""
    with bpy.data.libraries.load(os.path.join(thu_muc, "parts", part + ".blend")) as (a, b): b.objects = a.objects
    for o in b.objects: bpy.context.scene.collection.objects.link(o)
    O = [o for o in b.objects if o.type == "MESH"]
    for i in {n.image for o in O for m in o.data.materials if m and m.node_tree for n in m.node_tree.nodes if n.type == "TEX_IMAGE" and n.image}:
        q = os.path.join(thu_muc, "tex", os.path.basename(i.filepath.replace("\\", "/")))
        if os.path.exists(q): i.filepath = q
    return O


def nap_mon():
    """{mon: vat da luu} o the goc."""
    O = {o.name.split(".")[0]: o for o in nap(HERE, "katana")}; return {m: O[t] for m, t in TEN.items()}


def tra_kiem():
    """Ma tran (the goc) dua kiem tu tay phai vao vo ben hong: nhu cho_deo() trong samurai/lap_do.py. Song song vo, luoi ben ngua len troi, tsuba cham mieng vo."""
    he3 = lambda u, n: (lambda u, n: np.stack([u, n, np.cross(u, n)], 1))(don(u), don(n - don(u) * (n @ don(u)))); SY = SAM["saya"]; f = SY["dai"] * 4 * KATANA["cong"] / KATANA["luoi"] ** 2 - .0125; e = don(V(0, 0, 1) - SY["huong"] * SY["huong"][2])          # vo cong deu quanh truc cua no con luoi cong dan ve phia song: nghieng kiem f radian thi hai duong cong trung nhau
    M = np.eye(4); M[:3, :3] = he3(SY["huong"] * math.cos(f) + e * math.sin(f), e) @ he3(KIEM["huong"], KATANA["canh"]).T; M[:3, 3] = SY["mieng"] - M[:3, :3] @ (KIEM["tam"] + KIEM["huong"] * (KATANA["tsuba"] + .004)); return M


def kiem_luoi(o):
    """(so manh, canh ho, manh kin bi lon trong ra ngoai)."""
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-6); b.verts.ensure_lookup_table(); xong, r = set(), [0, 0, 0]
    for v in b.verts:
        if v.index in xong: continue
        ch, F = [v], set(); xong.add(v.index)
        while ch:
            for e in (q := ch.pop()).link_edges:
                F.update(e.link_faces); x = e.other_vert(q)
                if x.index not in xong: xong.add(x.index); ch.append(x)
        ho = sum(len(e.link_faces) != 2 for e in {e for f in F for e in f.edges}); c = sum((f.calc_center_median() for f in F), Vector()) / max(len(F), 1); tt = sum((f.calc_center_median() - c) @ f.normal * f.calc_area() for f in F) / 3; r[0] += 1; r[1] += ho; r[2] += tt < 0
    b.free(); return tuple(r)


def dung():
    reset(); dung_hinh()
    if "--cao" in AR:
        for g in G: [bpy.data.objects.remove(o) for o in g["lo"]]
        chup("cao", {m: [o for g in G if g["mon"] == m for o in g["hi"]] for m in TEN}); return
    R = nuong_bo(CO); [bpy.data.objects.remove(o) for g in G for o in g["hi"]]; W = []
    for m, o in R.items():
        P = verts(o); print("XONG %s: %d tam giac, z %.4f .. %.4f m, (manh, canh ho, manh lon trong) %s" % (o.name, tris(o), P[:, 2].min(), P[:, 2].max(), kiem_luoi(o)))
        q = copy(o, o.name + "_goc"); q.data.transform(mt(m)); rigid(q, XUONG[m]); o.name = o.data.name = "x_" + m; q.name = q.data.name = TEN[m]; W.append(q)
    bpy.data.libraries.write(os.path.join(PARTS, "katana.blend"), set(W), path_remap="RELATIVE_ALL", fake_user=True, compress=True); [bpy.data.objects.remove(q) for q in W]
    for m, o in R.items(): o.name = o.data.name = TEN[m]
    if "--anh" in AR: chup("thap", {m: [o] for m, o in R.items()})
    R["kiem"].matrix_world = Matrix(); R["vo"].matrix_world = Matrix.Translation(CANH_NHAU); nen_xem(); may_anh((.08, 0, .385), (0, 1, 0), 1.28, 620, 1700); p = os.path.join(HERE, "katana.blend")
    for k in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.armatures): [k.remove(x) for x in list(k) if not x.users]
    bpy.ops.wm.save_as_mainfile(filepath=p, compress=True); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile(compress=True); print("LUU", p, os.path.getsize(p) // 1024, "KB")


def xem():
    """--xem: chup lai ban da luu (ve truc rieng)."""
    reset(); M = nap_mon(); [[o.modifiers.clear(), o.data.transform(mt(m).inverted())] for m, o in M.items()]; chup("thap", {m: [o] for m, o in M.items()})


def xuat():
    """Nhu xuat_bo() / cho_deo() trong samurai/lap_do.py va xuat() cua giao: dinh tinh theo truc xuong mang no (cm); cho_deo.json: cho va ba truc (Unreal) cua kiem da tra vao vo, theo xuong scabbard."""
    reset(); O = nap_mon(); rig = khung_xuong(); s = bpy.context.scene; s.unit_settings.scale_length = .01; B = lambda b: np.array(rig.data.bones[b].matrix_local)
    for m, ten in (("kiem", "katana"), ("vo", "vo_katana")):
        q = bpy.data.objects.new(ten, O[m].data.copy()); s.collection.objects.link(q); q.data.transform(Matrix.Scale(100, 4) @ rig.data.bones[XUONG[m]].matrix_local.inverted()); p = os.path.join(FBX, ten + ".fbx")
        for x in s.objects: x.select_set(x == q)
        bpy.context.view_layer.objects.active = q; bpy.ops.export_scene.fbx(filepath=p, use_selection=True, object_types={"MESH"}, mesh_smooth_type="FACE", use_tspace=False, add_leaf_bones=False, bake_anim=False, path_mode="STRIP"); P = verts(q); print("FBX", ten, os.path.getsize(p) // 1024, "KB,", tris(q), "tam giac,", [x.name for x in q.data.materials], "theo %s (cm): %s .. %s" % (XUONG[m], P.min(0).round(2), P.max(0).round(2))); bpy.data.objects.remove(q)
    json.dump({"katana": dict(anh="katana", loai="kin")}, open(os.path.join(FBX, "vat_lieu.json"), "w"), indent=1); F = np.diag([1., -1, 1, 1]); T = F @ np.linalg.inv(B("scabbard")) @ tra_kiem() @ B("sword_r") @ F; J = {"kiem": dict(xuong="scabbard", cho=[round(float(x) * 100, 3) for x in T[:3, 3]], truc=[[round(float(x), 6) for x in T[:3, i]] for i in range(3)])}; json.dump(J, open(os.path.join(FBX, "cho_deo.json"), "w"), indent=1); print("CHO DEO", J)


if __name__ == "__main__":
    if "--xuat" in AR: xuat()
    elif "--deo" in AR: from do_deo import do; do()
    elif "--xem" in AR: xem()
    else: dung()
