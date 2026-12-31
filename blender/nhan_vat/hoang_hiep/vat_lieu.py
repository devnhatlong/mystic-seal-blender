"""Thu vien vat lieu va cong cu cham dung chung cho Hoang Hiep (The Vagrant Knight).   Dung:  from vat_lieu import *      (da gom san bo_dung va khung). Don vi met.
QUY TRINH BAN CAO:  dung luoi day -> deform() bang cac ham do cao -> ve_uv() neu la vai / xich -> mon(high) SAU CUNG -> gan vat lieu -> bake().   Khong goi mon() thi mat canh mon va khe ban.

MUC LUC
 0 LUOI     luoi (tao vat nhanh tu mang), vo (ong / dai loft tu mang), tam_giap (tam co do day + vien cuon, ban cao va ban thap), tham_mep (chia o day o hai mep), xep_uv (chi xep lai UV co san), khac (day do cao len tam_giap), nuong_tach (nuong cac mon de len nhau, khong an nham), mat_cua (mat cua vat -> ham S(P)), deu, dai_duong, nm, bom_uv
   THUOC TINH ve len dinh ban cao, vat lieu tu doc:  mon() 'mon' canh mon + khe ban | ve_uv() 'uv_m' toa do vai / xich theo met | ve_gi() 'gi_' gi set | ve_mau() 'mau_' vet mau | paint(o,'ban_',v) bui dat | paint(o,'sang_',v) kim loai moi lo ra | paint(o,'chi_',v) chi may | ve_nep() 'nep_' ranh / song nep vai
 1 VAT LIEU thep, thep_luoi, da, vai_chan, vai_xanh, vai_choang, xich, day_thung, da_nguoi, go (long khien), lot_toi (lot den trong mieng ong)
 2 DO CAO   (tra ve mang h, dung trong deform: P + N * (h * met)[:, None])
   giap: bien (khoang cach toi vien 2D), vien_cuon, vanh, dinh, rai, bua, mop, vet_chem, song_giua, khia
   vai:  chan_bong + khac_chan_bong (chan bong qua tram), khau (duong chi), vien_khau (dai vien), vong_xich (vong giap luoi bang luoi that), nep_toa (nep toa tu moc ghim), nep_vai (nep doc / nep vong), nep_nhun
   da:   nhan_da (nut nhan), lop_chong (cac lop da de len nhau: bao tay, giay), nep_ep (nep don o khop)
 3 DO NHO   (thap=True tra ve ban it tam giac cung hinh, co UV)   day_da (dai da nam tren mat), khoa (khoa + luoi ga + dai giu), dinh_tan, soi_ben (day thung soi that), nut_thung (nut hoa), dau_tua (dau day xo), quan_da (quan can)
 4 VAI RACH TamVai + vai_rach (tam vai ve tranh san, khong can nuong), luoi_nep, xuong_vai, rach (chi mat na rach), ghep_alpha (cat rach cho vai tu nuong)"""
from bo_dung import *
from mathutils.kdtree import KDTree
F4 = np.float32
hx = lambda h: np.array([int(MAU.get(h, h).lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)])          # '#hex' hoac ten MAU -> sRGB 0..1 (dung khi ve tranh)
nm = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)
_ts = lambda A, B, t: A + (np.asarray(B) - A) * np.clip(t, 0, 1)[..., None]


# ================================================================== 0. luoi
def luoi(ten, v, q, mat=None, smooth=True, uv=None):
    """Tao vat tu mang dinh (n, 3) va mang mat (m, 3|4), nhanh hon mesh() nhieu lan. uv: (m * 3|4, 2) theo goc mat.   Dung:  o = luoi('A', V, F, thep())"""
    v, q = np.asarray(v, F4), np.asarray(q, np.int32); me = bpy.data.meshes.new(ten); n, k = q.shape; me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel()); me.loops.add(n * k); me.loops.foreach_set("vertex_index", q.ravel()); me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, np.int32))
    me.polygons.foreach_set("use_smooth", np.full(n, smooth)); me.update(calc_edges=True)
    if uv is not None: me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uv, F4).ravel())
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(ten, me); bpy.context.scene.collection.objects.link(o); return o


def _o(m, n, kin=False):
    """Mat bon canh cua luoi m x n (n vong kin neu kin): (k, 4) va chi so hang, cot cua tung o."""
    w = n if kin else n - 1; i, j = np.meshgrid(np.arange(m - 1), np.arange(w), indexing="ij"); i, j = i.ravel(), j.ravel(); q = (j + 1) % n; return np.stack([i * n + j, i * n + q, (i + 1) * n + q, (i + 1) * n + j], 1), i, j


def _dai(X, truc, kin=False):
    """Do dai cong don cua luoi X (m, n, 3) theo truc 0 hoac 1; kin: them cot khep vong."""
    X = np.concatenate([X, X[:, :1]], 1) if kin else X; d = np.linalg.norm(np.diff(X, axis=truc), axis=-1); return np.concatenate([np.zeros_like(d[:1] if truc == 0 else d[:, :1]), np.cumsum(d, truc)], truc)


def vo(ten, X, mat=None, kin=True, nap=True, uvm=True):
    """Loft: X (m, n, 3) = m vong doc theo chieu dai, moi vong n diem (kin: khep vong). nap: bit hai dau. UV theo met (doc, ngang), tu lat mat ra ngoai khi kin; uvm: ve luon thuoc tinh 'uv_m'.   Dung:  o = vo('ong', X, da())"""
    X = np.asarray(X, float); m, n = X.shape[:2]; F, i, j = _o(m, n, kin); L = _dai(X, 0).mean(1); W = _dai(X, 1, kin).mean(0); U = np.stack([np.stack([L[i], W[j]], 1), np.stack([L[i], W[j + 1]], 1), np.stack([L[i + 1], W[j + 1]], 1), np.stack([L[i + 1], W[j]], 1)], 1)
    if kin:
        c = X.mean(1); a = X[i, j]; N = np.cross(X[i, (j + 1) % n] - a, X[i + 1, j] - a)
        if (N * (a - c[i])).sum() < 0: F, U = F[:, ::-1], U[:, ::-1]; lat = True
        else: lat = False
    V = X.reshape(-1, 3); o = luoi(ten, V, F, None, uv=U.reshape(-1, 2))
    if nap and kin:
        bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); lay = bm.loops.layers.uv.active; g = W[-1] / 6.28
        for h, s in ((0, -1), (m - 1, 1)):
            r = [bm.verts[h * n + k] for k in range(n)]; r = r if (s > 0) != lat else r[::-1]; f = bm.faces.new(r); f.smooth = True
            for l in f.loops: a = 2 * math.pi * (l.vert.index % n) / n; l[lay].uv = (L[h] + s * g * 1.3 + g * math.cos(a), W[-1] * .5 + g * math.sin(a))
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4]); bm.to_mesh(o.data); bm.free(); o.data.update()
    if uvm: bom_uv(o)
    if mat: o.data.materials.append(mat)
    return o


def bom_uv(o):
    """Chep UV hien co (dang theo met) thanh thuoc tinh 'uv_m' cho vat lieu vai / da.   Dung:  bom_uv(o)"""
    k = len(o.data.loops); u = np.empty(k * 2, F4); o.data.uv_layers.active.data.foreach_get("uv", u); c = np.ones((k, 4), F4); c[:, :2] = u.reshape(-1, 2); a = o.data.color_attributes.get("uv_m") or o.data.color_attributes.new("uv_m", "FLOAT_COLOR", "CORNER"); a.data.foreach_set("color", c.ravel()); return o


def ve_uv(o, u, v, lap=None):
    """Ghi toa do soi vai / vong xich theo MET vao thuoc tinh 'uv_m' (u ngang, v doc, moi dinh mot so). lap: chu ky cua u khi mat khep vong (chu vi, met) de khong bi vach o cho noi. Khong goi thi vat lieu tu chieu hop theo truc the gioi.
    Dung:  ve_uv(o, goc / 2 / pi * 1.4, z, lap=1.4)"""
    me = o.data; k = len(me.loops); vi = np.empty(k, np.int32); me.loops.foreach_get("vertex_index", vi); c = np.ones((k, 4), F4); u = np.asarray(u, float)[vi]; c[:, 1] = np.asarray(v, float)[vi]
    if lap: st = np.empty(len(me.polygons), np.int32); tt = st.copy(); me.polygons.foreach_get("loop_start", st); me.polygons.foreach_get("loop_total", tt); u0 = np.repeat(u[st], tt); u = u0 + (u - u0 + lap / 2) % lap - lap / 2
    c[:, 0] = u; a = me.color_attributes.get("uv_m")
    if a: me.color_attributes.remove(a)
    me.color_attributes.new("uv_m", "FLOAT_COLOR", "CORNER").data.foreach_set("color", c.ravel()); return o


def deu(C, n):
    """Lay lai duong C (k, 3) thanh n diem cach deu theo chieu dai (di qua cac diem bang spline).   Dung:  C = deu(C, 40)"""
    C = np.asarray(C, float); C = spline(C, max(12 * len(C), 80)) if len(C) > 2 else C; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; t = np.linspace(0, L[-1], n); return np.stack([np.interp(t, L, C[:, i]) for i in range(3)], 1)


def dai_duong(C): """Do dai cong don / tong do dai duong gap khuc C.   Dung:  L = dai_duong(C)"""; return float(np.linalg.norm(np.diff(np.asarray(C, float), axis=0), axis=1).sum())


def _mem(A, n, kin=False):
    """Lam mem mang (m, ...) theo truc 0, n lan."""
    A = np.asarray(A, float)
    for _ in range(int(n)): B = np.roll(A, 1, 0) + np.roll(A, -1, 0); C = .5 * A + .25 * B; A = C if kin else np.concatenate([A[:1], C[1:-1], A[-1:]], 0)
    return A


def mat_cua(*vat):
    """Bien mot hay nhieu vat (nen dung ban thap / khoi tron, khong dung ban co dinh tan) thanh ham mat S(P) -> (diem gan nhat, phap tuyen), dua vao day_da(S=...).   Dung:  S = mat_cua(giap_nguc)"""
    V, F, k = [], [], 0
    for o in vat: P = verts(o); V += P.tolist(); F += [tuple(i + k for i in p.vertices) for p in o.data.polygons]; k += len(P)
    B = BVHTree.FromPolygons(V, F)
    def S(P): r = [B.find_nearest(Vector(p))[:2] for p in np.asarray(P, float)]; return np.array([a for a, _ in r]), np.array([b for _, b in r])
    return S


def tham_mep(L, w, n, k=9):
    """Tham so 0..1 cho canh dai L met: hai mep (be rong w) chia k o nho, giua chia n o: de vien cuon tron ma khong ton dinh.   Dung:  u = tham_mep(.30, .006, 60)"""
    a = np.linspace(0, w / L, k + 1); return np.r_[a, np.linspace(w / L, 1 - w / L, n + 1)[1:-1], 1 - a[::-1]]


def tam_giap(ten, X, day=.0022, cuon=.0045, mep="tdlr", ngoai=(0, -1, 0), kin=False, trong=None, mat=None, thap=False, cao=.5):
    """Tam giap tu luoi mat ngoai X (m, n, 3): them do day that, mat trong, va vien cuon tron o cac mep chon. mep: 't' hang 0, 'd' hang cuoi, 'l' cot 0, 'r' cot cuoi. cuon: be rong vien; cao: do noi / be rong. kin: n khep vong (ong). trong: chi lam mat trong sau vao chung nay met tu mep (tiet kiem cho ban thap), None = ca tam.
    ngoai: vec phia ngoai, hoac mang (3,) 'tam' khi kin (tu nhan: xa truc). thap=True: khong ve vien tron, chi nang mep mot chut. Tra ve vat co UV theo met va dau 'mat_' (1 = mat ngoai): khac do cao len no bang khac(o, h), dung deform() thi mat trong thung ra ngoai o cho mop.
    Dung:  hi = tam_giap('Vai_high', X_day, mat=thep()); lo = tam_giap('Vai', X_thua, thap=True, trong=.02); xep_uv(lo)     (X_day: dung tham_mep() cho hai chieu)"""
    X = np.asarray(X, float); m, n = X.shape[:2]; Y = np.concatenate([X[:, -1:], X, X[:, :1]], 1) if kin else X; N = np.cross(np.gradient(Y, axis=1), np.gradient(Y, axis=0)); N = nm(N[:, 1:-1] if kin else N); h = X - X.mean(1, keepdims=True) if kin else np.asarray(ngoai, float); s = 1. if (N * h).sum() > 0 else -1.; N = N * s
    A = _dai(X, 0); B = _dai(X, 1); D = {"t": A, "d": A[-1:] - A, "l": B, "r": B[:, -1:] - B}; mep = [c for c in mep if not (kin and c in "lr")]; d = np.min([D[c] for c in mep], 0) if mep else np.full((m, n), 9.); g = vien_cuon(d, cuon) * cuon * cao if not thap else (1 - ss(.35, 1.2, d / cuon)) * cuon * cao * .8
    db = np.minimum(A, A[-1:] - A) if kin else np.min([D[c] for c in "tdlr"], 0); O, I = X + N * g[..., None], X - N * day; F, i, j = _o(m, n, kin); W = _dai(X, 1, kin); a, b = A.mean(1), W.mean(0); q = m * n; U = np.stack([np.stack([b[j], a[i]], 1), np.stack([b[j + 1], a[i]], 1), np.stack([b[j + 1], a[i + 1]], 1), np.stack([b[j], a[i + 1]], 1)], 1)
    ok = np.ones(len(F), bool) if trong is None else db.reshape(-1)[F].min(1) < trong; Fs, Us = [F, F[ok][:, ::-1] + q], [U, U[ok][:, ::-1] * (1, 1) + (0, a[-1] * 1.15 + day * 6)]
    for c in (("t", "d") if kin else ("t", "d", "l", "r")):          # thanh mep noi mat ngoai voi mat trong
        if c in "td": r = 0 if c == "t" else m - 1; k = np.arange(n if kin else n - 1); p, t = r * n + k, r * n + (k + 1) % n; ua, ub = np.stack([b[k], 0 * b[k] + a[r]], 1), np.stack([b[k + 1], 0 * b[k] + a[r]], 1); e = np.array([0, -1. if c == "t" else 1.]) * day * 1.5; f = np.stack([t, p, p + q, t + q], 1) if c == "t" else np.stack([p, t, t + q, p + q], 1); u = np.stack([ub, ua, ua + e, ub + e] if c == "t" else [ua, ub, ub + e, ua + e], 1)
        else: r = 0 if c == "l" else n - 1; k = np.arange(m - 1); p, t = k * n + r, (k + 1) * n + r; ua, ub = np.stack([0 * a[k] + b[r], a[k]], 1), np.stack([0 * a[k] + b[r], a[k + 1]], 1); e = np.array([-1. if c == "l" else 1., 0]) * day * 1.5; f = np.stack([p, t, t + q, p + q], 1) if c == "l" else np.stack([t, p, p + q, t + q], 1); u = np.stack([ua, ub, ub + e, ua + e] if c == "l" else [ub, ua, ua + e, ub + e], 1)
        Fs.append(f); Us.append(u)
    F, U = np.vstack(Fs), np.vstack(Us)
    if s < 0: F, U = F[:, ::-1], U[:, ::-1]
    V = np.vstack([O.reshape(-1, 3), I.reshape(-1, 3)]); k, F = np.unique(F, return_inverse=True); o = luoi(ten, V[k], F.reshape(-1, 4), mat, uv=U.reshape(-1, 2)); return paint(o, "mat_", (k < q) * 1.)


def khac(o, h):
    """Day do cao h (n,) tinh bang MET theo phap tuyen. Voi vat tu tam_giap() thi mat trong di CUNG chieu mat ngoai (mop lom ca tam, khong thung sang nhau): dung ham nay thay cho deform() khi khac tam_giap.   Dung:  P, N = verts(o), normals(o); khac(o, mop(P, N, 4) * .003 + bua(P) * .0005)"""
    a = o.data.color_attributes.get("mat_"); s, h = 1., np.array(np.broadcast_to(h, (len(o.data.vertices),)), float)
    if a:
        c = np.empty(len(h) * 4, F4); a.data.foreach_get("color", c); w = c[::4] > .5; s = np.where(w, 1., -1.); q = int(w.sum())
        if 2 * q == len(h) and w[:q].all(): h[q:] = h[:q]          # mat trong chep dung do cao cua mat ngoai doi dien (mop, vet_chem chi an phia cung phap tuyen)
        elif q < len(h):
            P = verts(o); t = KDTree(q)
            for i, p in enumerate(P[w]): t.insert(p, i)
            t.balance(); g = h[w]; h[~w] = [g[t.find(p)[1]] for p in P[~w]]
    return deform(o, lambda P, N: P + N * (h * s)[:, None])


def xep_uv(o, margin=.004):
    """Giu cac manh UV san co (cua vo, tam_giap, tube, day_da thap...), chi can deu ti le va xep lai vao 0..1. Dung thay unwrap() sau khi join cac ban thap.   Dung:  lo = join([...], 'Tay'); xep_uv(lo); bake(lo, highs, 'Tay')"""
    for q in bpy.context.view_layer.objects: q.select_set(False)
    o.select_set(True); bpy.context.view_layer.objects.active = o; bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(margin=margin, rotate=True); bpy.ops.object.mode_set(mode="OBJECT"); return o


def nuong_tach(ten, nhom, size=2048, cage=.006, uv="xep", cach=2.5, angle=60, **k):
    """Nuong nhieu mon nam sat / de len nhau ma khong an nham vao nhau: tach tung nhom ra xa theo x khi nuong roi dua ve cho cu. nhom: danh sach (thap, [cao, ...]) (thap co the la danh sach vat, cung nhom thi con bong AO cho nhau). uv: 'xep' giu manh UV co san, 'mo' = unwrap(angle), None = da xep xong (cac thap chung mot o UV).
    Trong so xuong cua cac ban thap duoc giu. **k: ao, alpha, two_sided cua bake(). Tra ve vat thap da gop ten `ten`.   Dung:  lo = nuong_tach('Nguc', [(tam_lo, [tam_hi]), ([dai_lo, khoa_lo], [dai_hi, khoa_hi])], 1024)"""
    L, H = [], []
    for i, (lo, hi) in enumerate(nhom):
        for o in lo if isinstance(lo, (list, tuple)) else [lo]: x = np.full(len(o.data.vertices), i * cach, F4); a = o.data.attributes.new("lech_", "FLOAT", "POINT"); a.data.foreach_set("value", x); deform(o, lambda P, N: P + (i * cach, 0, 0)); L.append(o)
        for o in hi: o.location.x += i * cach; H.append(o)
    lo = join(L, ten); bpy.context.view_layer.update()
    if uv == "xep": xep_uv(lo)
    elif uv == "mo": unwrap(lo, angle)
    bake(lo, H, ten, size, cage, **k); x = np.empty(len(lo.data.vertices), F4); lo.data.attributes["lech_"].data.foreach_get("value", x); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); lo.data.attributes.remove(lo.data.attributes["lech_"])
    for i, (_, hi) in enumerate(nhom):
        for o in hi: o.location.x -= i * cach
    bpy.context.view_layer.update(); return lo


# ------------------------------------------------------------------ canh mon, khe ban va cac lop ve tay
def _lang(X, a, b, deg, n):
    m = len(X); X = X.copy()
    for _ in range(n):
        for c in range(X.shape[1]): X[:, c] = .5 * X[:, c] + .5 * (np.bincount(a, X[b, c], m) + np.bincount(b, X[a, c], m)) / deg
    return X


def mon(o, nho=2.2, to=7., canh=1., khe=1., them=None):
    """Tinh canh loi bi mon sang va khe lom dong ban cho ban cao o, ghi thuoc tinh 'mon' ma moi vat lieu o day doc. nho, to: hai co chi tiet tinh bang so canh luoi. canh, khe: do manh. them: mang (n,) 0..1 cong vao khe (cho can toi them).
    Dung:  mon(high)   # sau cung, sau moi deform(), truoc shoot() / bake() / join()"""
    P, N = verts(o), normals(o); E = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", E); a, b = E[::2], E[1::2]; deg = np.maximum(np.bincount(a, minlength=len(P)) + np.bincount(b, minlength=len(P)), 1).astype(float); L = np.median(np.linalg.norm(P[a] - P[b], axis=1)) + 1e-9
    n1, n2 = max(int(nho ** 2), 1), max(int(to ** 2), 2); S1 = _lang(P, a, b, deg, n1); S2 = _lang(S1, a, b, deg, n2 - n1); k1 = np.einsum("ij,ij->i", P - S1, N) / (L * nho); k2 = np.einsum("ij,ij->i", P - S2, N) / (L * to); e = np.maximum(ss(.035, .16, k1), .8 * ss(.05, .26, k2)) * canh; c = np.maximum(ss(.03, .20, -k1) * .8, ss(.03, .24, -k2)) * khe
    c = c if them is None else np.maximum(c, them); s = _lang(np.stack([e, c], 1), a, b, deg, 1); return paint(o, "mon", np.stack([s[:, 0].clip(0, 1), s[:, 1].clip(0, 1), np.ones(len(P))], 1))


def ve_gi(o, d=None, diem=None, rong=.025, r=.02, chay=1.5, manh=1., seed=0):
    """Ve gi set loang ra tu mep va quanh dinh tan (thuoc tinh 'gi_', thep() doc). d: mang (n,) khoang cach toi mep (tu bien() hoac tu tinh); diem: (k, 3) tam dinh; rong, r: do loang met; chay: vet gi chay xuong duoi dai gap may lan r.
    Dung:  ve_gi(hi, d=khoang_cach_mep, diem=TAM_DINH)"""
    P = verts(o); g = np.zeros(len(P)); u = fbm(P, 26, 4, seed=seed)
    if d is not None: g = np.maximum(g, np.exp(-np.maximum(d, 0) / (rong * (1 + 1.3 * fbm(P, 9, 2, seed=seed + 5)).clip(.15, 3))))
    for c in np.atleast_2d(np.asarray(diem, float)) if diem is not None else (): q = P - c; q[:, 2] = np.where(q[:, 2] < 0, q[:, 2] / chay, q[:, 2]); g = np.maximum(g, np.exp(-np.linalg.norm(q, axis=1) / r) * 1.1)
    return paint(o, "gi_", (g * (1 + 1.9 * u) * manh).clip(0, 1))


def ve_mau(o, diem, r=.008, seed=0, bui=8):
    """Vet mau kho nho: mot dom tron meo tai moi diem + vai hat ban quanh (thuoc tinh 'mau_', moi vat lieu doc). diem (k, 3) gan mat vat (tu dinh vao dinh gan nhat); r: ban kinh (so hoac moi diem mot so).   Dung:  ve_mau(nguc_high, [(.012, -.18, 1.34), (.045, -.18, 1.29)], .009)"""
    P = verts(o); D = np.stack([P[((P - c) ** 2).sum(1).argmin()] for c in np.atleast_2d(np.asarray(diem, float))]); R = np.random.default_rng(seed); q = np.broadcast_to(np.asarray(r, float), len(D)); C = [(c, a, 1.) for c, a in zip(D, q)]
    for c, a in zip(D, q): C += [(c + R.normal(size=3) * a * 2.2, a * R.uniform(.12, .32), .9) for _ in range(bui)]
    w = P + .75 * q.mean() * np.stack([fbm(P, .7 / q.mean(), 3, seed=s) for s in (1, 2, 3)], 1); m = np.zeros(len(P))
    for c, a, k in C: m = np.maximum(m, k * (1 - ss(.25, 1.30, np.linalg.norm(w - c, axis=1) / a)))
    return paint(o, "mau_", m)


def ve_nep(o, h):
    """Ghi do cao nep vai h (-1.4 ranh .. 1 song, tu nep_vai / nep_toa) vao 'nep_' de vat lieu vai lam toi ranh, sang song nhu tranh ve.   Dung:  h, s = nep_vai(u, v, 7); deform(...); ve_nep(o, h)"""
    h = np.asarray(h, float); return paint(o, "nep_", np.stack([(.5 + .42 * h).clip(0, 1), 0 * h, 0 * h + 1], 1))


# ================================================================== 1. vat lieu
def nhieu2(h, w, lx, ly, seed, p=1.2):
    """Nhieu 2D lap lien o mep, do dai tuong quan lx (ngang), ly (doc) px, do lech chuan 1.   Dung:  nhieu2(512, 512, 40, 40, 3)"""
    fx = np.fft.rfftfreq(w) * lx; fy = np.fft.fftfreq(h)[:, None] * ly; r = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(seed).normal(size=(h, w))) * (1 + (fx * 2.2) ** 2 + (fy * 2.2) ** 2) ** -p, (h, w)); return (r - r.mean()) / r.std()


def _o_anh(ten, ham):
    """Anh lap (tile) trong bo nho, tao mot lan."""
    i = bpy.data.images.get(ten)
    if i: return i
    A = ham(); h, w = A.shape[:2]; i = bpy.data.images.new(ten, w, h, alpha=True, float_buffer=True); i.colorspace_settings.name = "Non-Color"; p = np.ones((h, w, 4), F4); p[..., :3] = A; i.pixels.foreach_set(p.ravel()); i.update(); i.pack(); return i


def _ve_det(cheo):
    """32 x 32 soi det, 16 px moi soi. R = do cao, G = sac do tung soi, B = 1 la soi, 0 la khe. cheo: det cheo (len) hay tron (lanh)."""
    n, px = 32, 16; S = n * px; r = np.random.default_rng(3 + cheo); y, x = (np.mgrid[0:S, 0:S] + .5) / px; x = x + .14 * nhieu2(S, S, 90, 16, 1); y = y + .14 * nhieu2(S, S, 16, 90, 2); i, j = np.floor(x).astype(int) % n, np.floor(y).astype(int) % n; a, b = x % 1 - .5, y % 1 - .5; W = r.uniform(.78, 1.12, (2, n)); T = r.uniform(.25, .75, (2, n)); sl = nhieu2(S, S, 6, 40, 5), nhieu2(S, S, 40, 6, 6)
    tren = ((i + j) % 4 < 2) if cheo else ((i + j) % 2 == 0); q = lambda e, w: np.sqrt(np.maximum(1 - (e / (.5 * w)) ** 2, 0)); f = (lambda e: .86 + .14 * np.cos(np.pi * e)) if cheo else (lambda e: .60 + .40 * np.cos(np.pi * e)); d = q(a, W[0][i] * (1 + .10 * sl[0])) * np.where(tren, f(b), .30); g = q(b, W[1][j] * (1 + .10 * sl[1])) * np.where(tren, .30, f(a))
    h = np.maximum(d, g); t = np.where(d > g, T[0][i] + .10 * sl[0], T[1][j] + .10 * sl[1]); soi = np.where(d > g, np.sin((a * 9 + b * 6) * 2.2), np.sin((b * 9 + a * 6) * 2.2)); return np.stack([(h + .05 * soi).clip(0, 1), t.clip(0, 1), ss(.12, .34, h)], -1)


_VX = dict(R=.445, w=.125, py=.48)          # vong xich, don vi = buoc ngang giua hai vong: ban kinh giua, ban kinh day thep, buoc doc giua hai hang


def _mot_vong(q, p, t, le):
    """Do cao mot vong nghieng (nua duoi de len hang duoi, hang chan / le nghieng nguoc nhau): q, p lech ngang / doc toi tam, t ngau nhien 0..1. -9 = ngoai vong."""
    a, b = np.radians(24 * (.8 + .4 * t)), np.radians(13 * (.5 + t)) * np.where(le, 1, -1); q, p = q / np.cos(b), p / np.cos(a); d = np.abs(np.hypot(q, p) - _VX["R"]); return np.where(d < _VX["w"], -np.sin(a) * p + np.sin(b) * q + np.sqrt(np.maximum(_VX["w"] ** 2 - d * d, 0)), -9.)


def _ve_vong():
    """8 x 16 hang vong sat dan nhau (bon trong mot). R = do cao, G = sac do tung vong, B = 1 la vong."""
    n, m, py = 8, 16, _VX["py"]; S = 768; y, x = np.mgrid[0:S, 0:S] + .5; x, y = x / S * n, y / S * m * py; T = np.random.default_rng(4).uniform(0, 1, (m, n)); Z = np.full((S, S), -9.); G = np.zeros((S, S))
    for j in range(-3, m + 3):
        for i in range(-1, n + 1): t = T[j % m, i % n]; z = _mot_vong(x - (i + .5 * (j % 2) + .25 + .035 * np.sin(t * 40)), y - ((j + .5) * py + .03 * np.sin(t * 70)), t, j % 2); k = z > Z; Z = np.where(k, z, Z); G = np.where(k, t, G)
    b = Z > -5; return np.stack([np.where(b, ((Z + .22) / .58).clip(.06, 1), 0), G, b * 1.], -1)


def _ve_soi():
    """To soi doc (day thung, soi len): R = do cao, G = sac do. Soi chay theo u."""
    S = 512; a = nhieu2(S, S, 140, 5, 1, 1.); b = nhieu2(S, S, 60, 2.2, 2, 1.); c = nhieu2(S, S, 200, 16, 3); return np.stack([(.5 + .16 * a + .12 * b).clip(0, 1), (.5 + .14 * b + .14 * c).clip(0, 1), 0 * a], -1)


def _anh(n, i, ku, kv, kenh=(0, 1)):
    """Doc anh lap i, ku / kv = so lan lap tren 1 met theo 'uv_m'; vat khong co 'uv_m' thi chieu hop theo truc the gioi."""
    A = n.attr_color("uv_m"); f = n.add("ShaderNodeSeparateColor"); n.put(f.inputs[0], A); R = []
    for hop in (0, 1):
        v = n.add("ShaderNodeVectorMath", operation="MULTIPLY"); n.t.links.new(n.co if hop else A, v.inputs[0]); v.inputs[1].default_value = (ku, ku, kv) if hop else (ku, kv, 0); t = n.add("ShaderNodeTexImage", image=i); n.t.links.new(v.outputs[0], t.inputs[0])
        if hop: t.projection = "BOX"; t.projection_blend = .25
        s = n.add("ShaderNodeSeparateColor"); n.t.links.new(t.outputs[0], s.inputs[0]); R.append(s)
    return [n.mix(R[1].outputs[k], R[0].outputs[k], f.outputs[2]) for k in kenh]


def _ct(n):
    """canh (0..1), khe (0..1) tu 'mon'; vat chua goi mon() thi lay tam tu Pointiness (chi co trong Cycles)."""
    s = n.add("ShaderNodeSeparateColor"); n.put(s.inputs[0], n.attr_color("mon")); p = n.cavity(); p = n.math("ADD", p, n.math("MULTIPLY", n.math("LESS_THAN", p, .02), .5)); f = s.outputs[2]; return n.mix(n.ramp(p, (.52, 0), (.62, 1)), s.outputs[0], f), n.mix(n.ramp(p, (.38, 1), (.485, 0)), s.outputs[1], f)


def _nepv(n): s = n.add("ShaderNodeSeparateColor"); n.put(s.inputs[0], n.attr_color("nep_")); return n.mix(.5, s.outputs[0], s.outputs[2])


def _xuoc(n, d=1.):
    """Vet xuoc manh, dai, thua, nhieu huong, 0..1 (lat cat cua cac lop nhieu det mong nen tren mat nao cung ra VACH, khong ra cham)."""
    r = None
    for i, (rot, sc) in enumerate((((.45, .2, 0), 1.), ((1.25, .5, 0), .8), ((.9, -.9, 0), .9), ((-.35, 1.1, 0), 1.1), ((1.5, -.35, .4), .7))):          # xoay truoc roi moi ep (nut Mapping ep truoc xoay sau nen can hai nut)
        e = n.add("ShaderNodeMapping"); e.inputs["Scale"].default_value = (1, 1, 55); n.t.links.new(n.map((1, 1, 1), rot), e.inputs["Vector"]); t = n.add("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = 7 * sc * d; t.inputs["Detail"].default_value = 1.; t.inputs["Distortion"].default_value = .06; n.t.links.new(e.outputs[0], t.inputs["Vector"])
        q = n.math("MULTIPLY", n.ramp(t.outputs[0], (.69, 0), (.75, 1)), n.ramp(n.noise((9.1, 11.3, 8.1, 10.2, 12.7)[i] * d, 2, stretch=(1, 1, 1 + .02 * i)), (.56, 0), (.65, 1))); r = q if r is None else n.math("MAXIMUM", r, q)
    return r


_nh = lambda n, a, b: n.math("MULTIPLY", a, b)
_cg = lambda n, a, b: n.math("ADD", a, b)
_gx = lambda sang: lambda h, f=1.: tuple(v * f * sang for v in srgb(h))


def _phu(n, m, r, mt, k, mau, ban, bun):
    """Lop phu chung: bui dat trong khe ('ban_', ban), bun duoi do cao bun (met), dom mau kho nho ('mau_', mau)."""
    b = _nh(n, _nh(n, n.ramp(n.noise(15, 6, .68, .5), (.44, 0), (.66, 1)), n.mix(.18, 1., k)), ban); b = n.math("MAXIMUM", b, _nh(n, n.attr("ban_"), n.ramp(n.noise(34, 6, .7), (.35, .25), (.6, 1))))
    if bun is not None:
        s = n.add("ShaderNodeSeparateXYZ"); n.t.links.new(n.co, s.inputs[0]); z = _cg(n, s.outputs[2], _nh(n, n.math("SUBTRACT", n.noise(13, 6, .7), .5), bun * .9)); b = n.math("MAXIMUM", b, n.ramp(n.math("DIVIDE", z, bun * 2), (.22, .9), (.5, 0)))
    m = n.mix(m, n.mix(srgb("#3A2F24"), srgb("#5A4D3C"), n.noise(70, 4)), _nh(n, b, .80)); r = n.mix(r, .92, b); mt = n.mix(mt, 0., _nh(n, b, .85)); u = n.noise(130, 4, .6, .3); s = n.ramp(_cg(n, n.attr("mau_"), _nh(n, n.math("SUBTRACT", u, .5), .8)), (.15, 0), (.80, 1)); s = _nh(n, s, n.ramp(n.attr("mau_"), (.01, 0), (.10, 1)))
    if mau:
        d = n.voro(13); c = n.add("ShaderNodeSeparateColor"); n.put(c.inputs[0], n.voro(13, out="Color")); co = n.math("GREATER_THAN", c.outputs[0], 1 - .30 * mau); rr = _cg(n, .06, _nh(n, c.outputs[1], .13)); g = n.ramp(n.math("DIVIDE", _cg(n, d, _nh(n, n.math("SUBTRACT", u, .5), .06)), rr), (.45, 1), (1., 0)); s = n.math("MAXIMUM", s, _nh(n, g, co))
    return n.mix(m, n.mix(srgb("#7C4034"), srgb("#4F1F18"), n.ramp(s, (.35, 0), (.95, 1))), n.ramp(s, (0, 0), (.45, .62), (1, .88))), n.mix(r, n.ramp(u, (.3, .42), (.7, .68)), s), n.mix(mt, 0., _nh(n, s, .9))


def thep(ten="Thep", cu=.5, gi=.30, mau=0., ban=.30, xuoc=.5, sang=1., bun=None, k=.32):
    """Thep tam cu, xin, xam am: bong mo rong, canh mon sang, khe den, xuoc nhe, mang gi nau do loang tu mep / dinh (ve_gi), dom mau (ve_mau hoac mau > 0 rai ngau nhien).
    cu 0..1: xin toi va lom dom hon; gi 0..1: luong gi (0 = khong tu sinh gi, chi theo ve_gi); xuoc 0..1; ban: bui; bun: cao do z (met) dinh bun; sang: nhan do sang.   Dung:  hi.data.materials.append(thep(gi=.4))   ong chan: thep('ThepChan', cu=.7, gi=.55, bun=.12)"""
    n = Nut(ten); c, q = _ct(n); x = _xuoc(n); x2 = _xuoc(n, 2.3); g = _gx(sang); lon, vua, nho, min_ = n.noise(9, 5, .56, .6), n.noise(30, 6, .62, .5), n.noise(120, 5, .66), n.noise(420, 3, .6)
    d = n.mix(n.mix(lon, vua, .52), nho, .24); m = n.mix(g("#6C665B"), g("#9A9285"), n.ramp(d, (.30 + .05 * cu, 0), (.68 + .05 * cu, 1))); m = n.mix(m, g("#C0B9AB"), _nh(n, n.ramp(n.mix(n.mix(vua, lon, .55), nho, .22), (.49, 0), (.66, 1)), .62 - .34 * cu)); m = n.mix(m, g("#544D43"), _nh(n, n.ramp(n.mix(n.noise(19, 7, .70, .9), nho, .22), (.47, 0), (.74, 1)), .08 + .20 * cu))
    e = _nh(n, c, n.ramp(vua, (.25, .45), (.55, 1.))); m = n.mix(m, g("#ECE8DE"), _nh(n, e, .85)); xx = _nh(n, n.math("MAXIMUM", x, _nh(n, x2, .6)), xuoc); m = n.mix(m, g("#E2DED4"), _nh(n, xx, .62)); m = n.mix(m, g("#F0ECE2"), n.attr("sang_"))
    ro = _nh(n, n.ramp(n.noise(170, 3, .5), (.27, 1), (.37, 0)), n.ramp(n.noise(13, 4, .6), (.50, 0), (.66, 1)))          # ro li ti thanh dam
    kk = _nh(n, n.ramp(q, (.04, 0), (.65, 1)), .70 + .25 * cu); m = n.mix(m, srgb("#15110D"), n.math("MAXIMUM", kk, _nh(n, ro, .38)))
    A = _nh(n, n.attr("gi_"), n.ramp(n.mix(vua, nho, .3), (.34, .35), (.62, 1.))); f = _cg(n, _cg(n, n.noise(16, 8, .74, 1.1), _nh(n, A, .26)), _cg(n, _nh(n, q, .10), .34 * (gi - .3) if gi else -.16)); loang = n.ramp(f, (.545, 0), (.72, 1)); dam = n.ramp(_cg(n, f, _nh(n, n.math("SUBTRACT", nho, .5), .42)), (.66, 0), (.74, 1))
    m = n.mix(m, g("#7E5F50"), _nh(n, loang, .44)); m = n.mix(m, n.mix(srgb("#60402F"), srgb("#2E1F19"), n.ramp(n.mix(min_, nho, .5), (.40, 0), (.60, 1))), _nh(n, dam, .74))
    r = n.mix(n.ramp(n.mix(vua, nho, .4), (.36, .37), (.64, .55)), .80, n.math("MAXIMUM", n.math("MAXIMUM", dam, kk), _nh(n, loang, .55))); r = n.mix(r, .30, _nh(n, e, .7)); r = _cg(n, r, _nh(n, n.math("SUBTRACT", min_, .5), .16)); mt = n.mix(n.mix(1., .35, _nh(n, kk, .8)), .12, n.math("MAXIMUM", dam, _nh(n, loang, .45)))
    h = _cg(n, _nh(n, vua, .75), _cg(n, _nh(n, nho, .28), _nh(n, dam, .16))); h = n.math("SUBTRACT", h, _cg(n, _nh(n, xx, .35), _nh(n, ro, .14))); m, r, mt = _phu(n, m, r, mt, q, mau, ban, bun); return n.xong(m, r, mt, h, k, .0016)


def thep_luoi(ten="ThepLuoi", doc=(26, 26, .8), mau=0., ban=.08, sang=1., k=.16, truc=None):
    """Thep luoi kiem sach hon: sang, van mai doc luoi, canh rat sang, vai vet me va dom xin. doc = do gian theo x, y, z: truc co so NHO la huong van; hoac truc = vec huong luoi (nen dung: truc=KIEM['huong']).   Dung:  thep_luoi(truc=KIEM['huong'])"""
    n = Nut(ten); c, q = _ct(n); x = _xuoc(n, 1.5); g = _gx(sang); u = n.noise(16, 6, .6, .3)
    if truc is None: w, w2 = n.noise(30, 5, .65, 0., doc), n.noise(95, 4, .6, 0., doc)
    else:
        t = don(truc); a = don(np.cross(t, (0, .3, 1))); b = np.cross(t, a); D = []          # toa do (ngang, ngang, doc) theo luoi
        for v, s in ((a, 26.), (b, 26.), (t, .8)): p = n.add("ShaderNodeVectorMath", operation="DOT_PRODUCT"); n.t.links.new(n.co, p.inputs[0]); p.inputs[1].default_value = tuple(v * s); D.append(p.outputs["Value"])
        z = n.add("ShaderNodeCombineXYZ"); [n.t.links.new(o, i) for o, i in zip(D, z.inputs)]; W = []
        for s in (30, 95): p = n.add("ShaderNodeTexNoise"); p.inputs["Scale"].default_value = s; p.inputs["Detail"].default_value = 4; n.t.links.new(z.outputs[0], p.inputs["Vector"]); W.append(p.outputs[0])
        w, w2 = W
    m = n.mix(g("#949088"), g("#CDC9C0"), n.ramp(n.mix(n.mix(u, w, .38), w2, .25), (.34, 0), (.66, 1))); m = n.mix(m, g("#F4F2EA"), _nh(n, c, .85)); m = n.mix(m, g("#6F6B63"), _nh(n, x, .5)); m = n.mix(m, srgb("#3A332B"), _nh(n, n.ramp(n.noise(21, 7, .72, .8), (.57, 0), (.74, 1)), .42)); m = n.mix(m, srgb("#15120E"), _nh(n, q, .85)); m = n.mix(m, g("#FFFDF5"), n.attr("sang_"))
    r = n.mix(n.ramp(w, (.3, .30), (.7, .42)), .7, q); r = n.mix(r, .20, _nh(n, c, .7)); m, r, mt = _phu(n, m, r, 1., q, mau, ban, None); return n.xong(m, r, mt, n.math("SUBTRACT", _cg(n, _nh(n, w, .3), _nh(n, w2, .15)), _nh(n, x, .5)), k, .0010)


DA = dict(nau=("#1C1410", "#46342A", "#7C614B"), do=("#1C1310", "#463229", "#775F4E"), sam=("#17120E", "#40332A", "#7C6955"), giay=("#201913", "#504135", "#806C59"))          # sac do da: dai deo, that lung va tui, gang tay, giay
def da(ten="Da", kieu="nau", mon_=.6, ban=.25, mau=0., sang=1., bun=None, k=.5):
    """Da thuoc nau cu: canh mon bac sang, nep nhan toi, van da nho, cho bong do cam tay. kieu: 'nau' (chung) | 'do' (dai deo, that lung, tui, vo kiem) | 'sam' (gang tay, quan) | 'giay'; hoac bo ba mau (toi, vua, sang). mon_ 0..1: do soc. Duong chi may: paint(o, 'chi_', v).   Dung:  da('DaTui', 'do')"""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); a, b, e = DA.get(kieu, kieu); lon, vua, nho = n.noise(9, 5, .6, .5), n.noise(34, 6, .66, .4), n.noise(150, 5, .7); v = n.voro(330, "DISTANCE_TO_EDGE"); van = n.ramp(v, (0, 0), (.10, 1)); nut = n.ramp(n.voro(46, "DISTANCE_TO_EDGE"), (0, 1), (.030, 0)); nut = _nh(n, nut, n.ramp(n.noise(13, 4, .6), (.46, 0), (.64, 1)))
    m = n.mix(g(a), g(b), n.ramp(n.mix(n.mix(lon, vua, .55), nho, .22), (.30, 0), (.58, 1))); m = n.mix(m, g(e), _nh(n, n.ramp(n.mix(vua, nho, .35), (.50, 0), (.72, 1)), .22 + .35 * mon_)); m = n.mix(m, g(e, 1.25), _nh(n, c, n.ramp(n.mix(vua, nho, .4), (.36, .15 + .3 * mon_), (.60, .55 + .4 * mon_)))); m = n.mix(m, g(e, 1.05), _nh(n, _xuoc(n, 1.7), .35 * mon_))
    kk = n.math("MAXIMUM", _nh(n, q, .88), _nh(n, nut, .55)); m = n.mix(m, srgb("#0D0806"), kk); chi = n.attr("chi_"); m = n.mix(m, n.mix(srgb("#33271D"), srgb("#66543F"), nho), _nh(n, chi, .85)); r = n.mix(n.ramp(n.mix(vua, nho, .3), (.32, .52), (.68, .74)), .44, _nh(n, c, .7)); r = n.mix(r, .86, n.math("MAXIMUM", kk, chi)); m, r, mt = _phu(n, m, r, 0., q, mau, ban, bun)
    return n.xong(m, r, mt, n.math("SUBTRACT", _cg(n, _nh(n, van, .22), _cg(n, _nh(n, vua, .50), _nh(n, nho, .28))), _nh(n, nut, .45)), k, .0013)


def _vai(ten, a, b, e, det, soi, xo, ban, mau, bun, k, gau=None, sang=1., kb=(.8, .85), chi=("#33291F", "#5E4F3E"), nhat=.45, vien=None):
    """Khung chung cho cac loai vai: a ranh toi, b nen, e song bac; det 0 tron / 1 cheo; soi: co soi (met)."""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); T, G, O = _anh(n, _o_anh("_det%d" % det, lambda: _ve_det(det)), 1 / (32 * soi), 1 / (32 * soi), (0, 1, 2)); z = _nepv(n); lon, vua, nho = n.noise(5, 5, .6, .5), n.noise(22, 6, .66, .4), n.noise(120, 5, .7); vv = n.attr("vien_"); ga, gb, ge, ge2 = (n.mix(g(p, f), g(q_, f), vv) if vien else g(p, f) for p, q_, f in zip((a, b, e, e), (vien or (a, b, e)) + ((vien or (a, b, e))[2],), (1, 1, 1, 1.12)))
    m = n.mix(ga, gb, n.ramp(_cg(n, _nh(n, z, .75), _nh(n, n.mix(lon, vua, .5), .55)), (.36, 0), (.68, 1))); m = n.mix(m, ge, _nh(n, n.ramp(_cg(n, _nh(n, z, .55), _nh(n, n.mix(vua, nho, .4), .75)), (.60, 0), (.86, 1)), nhat)); m = n.mix(m, ge2, _nh(n, c, n.ramp(nho, (.35, .25), (.60, .75))))          # song nep va canh mon bac mau
    m = n.mix(m, n.mix(_mul(n, m, .66), _mul(n, m, 1.30), n.attr("sac_")), n.ramp(n.attr("sac_"), (.0, 0), (.02, 1))); m = n.mix(_mul(n, m, .78), _mul(n, m, 1.12), n.ramp(n.mix(G, nho, .35), (.24, 0), (.76, 1))); m = n.mix(_mul(n, m, .50), m, n.ramp(O, (0, 0), (1, 1)))          # sac do tung soi, khe soi
    m = n.mix(m, g(a, .55), n.math("MAXIMUM", _nh(n, q, .85), _nh(n, n.attr("khe_"), .92))); sm = _nh(n, n.ramp(n.noise(8, 7, .70, .8), (.52, 0), (.70, 1)), xo); m = n.mix(m, g(a, .9), _nh(n, sm, .50))
    if gau:          # vet nuoc, dat ngam dan len tu gau: gau = (z thap, z cao, mau)
        s = n.add("ShaderNodeSeparateXYZ"); n.t.links.new(n.co, s.inputs[0]); f = _cg(n, n.math("DIVIDE", n.math("SUBTRACT", s.outputs[2], gau[0]), max(gau[1] - gau[0], 1e-3)), _nh(n, n.math("SUBTRACT", n.mix(n.noise(6, 6, .7, .4, (1, 1, .25)), vua, .35), .5), 1.1)); m = n.mix(m, g(gau[2]), n.ramp(f, (.0, .78), (.55, .42), (1., 0))); m = n.mix(m, g(gau[2], .40), _nh(n, n.ramp(f, (-.0, .70), (.28, 0)), n.ramp(nho, (.35, .5), (.6, 1))))
    d = n.attr("chi_"); m = n.mix(m, n.mix(n.mix(g(chi[0]), ga, vv), n.mix(g(chi[1]), n.mix(gb, ge, .5), vv), nho), _nh(n, d, .9)); m, r, mt = _phu(n, m, n.ramp(nho, (.3, .84), (.7, .95)), 0., q, mau, ban, bun); return n.xong(m, r, mt, _cg(n, _nh(n, T, kb[0]), _nh(n, n.mix(nho, vua, .5), kb[1])), k, .0009)


def _mul(n, m, f): return n.mix(m, (f, f, f), 1., "MULTIPLY")


VX3 = ("#141D24", "#314655", "#5E727D")          # xanh khan / vien: toi, vua, bac
def vai_chan(ten="VaiChan", xo=.5, ban=.25, mau=0., sang=1., bun=None, soi=.0016, k=.55):
    """Vai lanh day chan bong nau sam (vat ao, ao trong). Doc 'khe_' (ranh duong chan), 'chi_' (mui chi), 'sac_' (sac do tung o) do khac_chan_bong() ve; paint(o, 'vien_', mat) = 1 thi thanh vai XANH (dai vien) trong cung vat lieu, bien khong bi rang cua. xo 0..1: vet xin; soi: co soi (met).   Dung:  khac_chan_bong(hi, u, v); mon(hi); hi.data.materials.append(vai_chan())"""
    return _vai(ten, "#1D1814", "#433A32", "#6C6358", 0, soi, xo, ban, mau, bun, k, sang=sang, nhat=.5, vien=("#151C21", "#35444E", "#5F6F78"))


def vai_xanh(ten="VaiXanh", xo=.5, ban=.15, mau=0., sang=1., bun=None, soi=.0014, k=.5):
    """Vai len xanh bac mau (khan, vien vat ao, tay ao): det cheo, song nep bac xam, ranh xanh den. Mep xo: dung rach() + ghep_alpha hoac vai_rach(mau=XANH).   Dung:  vai_xanh()"""
    return _vai(ten, *VX3, 1, soi, xo, ban, mau, bun, k, sang=sang, nhat=.45, chi=("#22313C", "#5B7484"))


def vai_choang(ten="VaiChoang", gau=(.25, 1.0), xo=.5, ban=.12, mau=0., sang=1., bun=None, soi=.0020, k=.6):
    """Vai lanh tho xam be (ao choang, mu trum). gau = (z thap, z cao): duoi z thap ngam nau toi hoan toan, nhat dan toi z cao; None = khong. Nen goi ve_nep(o, h) de ranh nep toi nhu tranh.   Dung:  vai_choang(gau=(.3, 1.1))"""
    return _vai(ten, "#544C3E", "#8E836E", "#B8AE99", 0, soi, xo, ban, mau, bun, k, gau=(*gau, "#5E4D39") if gau else None, sang=sang, nhat=.55)


def xich(ten="Xich", o=.009, gi=.35, ban=.25, mau=0., sang=1., k=1., bun=None):
    """Giap luoi vong sat dan nhau KHONG can luoi day: vong o = 9 mm hien bang mau + do cao (nuong ra BC / N). Can ve_uv(o, u, v) theo met (v doc, u ngang) de vong nam dung chieu; khong co thi tu chieu hop. Mat luoi rat gan thi dung them vong_xich() cho hinh that.   Dung:  ve_uv(hi, u, v); hi.data.materials.append(xich())"""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); b = o / 1.14; T, G, O = _anh(n, _o_anh("_vong", _ve_vong), 1 / (8 * b), 1 / (16 * _VX["py"] * b), (0, 1, 2)); W = n.attr_color("vong"); ws = n.add("ShaderNodeSeparateColor"); n.put(ws.inputs[0], W); T = n.mix(T, ws.outputs[0], ws.outputs[2]); O = n.mix(O, n.ramp(ws.outputs[0], (.05, 0), (.25, 1)), ws.outputs[2]); lon, nho = n.noise(9, 6, .62, .4), n.noise(130, 5, .7)
    m = n.mix(g("#453F36"), g("#7C7464"), n.ramp(n.mix(n.mix(lon, G, .55), nho, .25), (.34, 0), (.66, 1))); m = n.mix(m, g("#989080"), _nh(n, n.ramp(T, (.62, 0), (.98, 1)), .60)); w = _nh(n, n.ramp(_cg(n, n.noise(14, 6, .7, .6), _nh(n, n.attr("gi_"), .3)), (.62 - .22 * gi, 0), (.80 - .22 * gi, 1)), .75); m = n.mix(m, n.mix(srgb("#5C3A27"), srgb("#33211A"), nho), w)
    m = n.mix(srgb("#0C0A08"), m, n.ramp(T, (.10, 0), (.50, 1))); m = n.mix(m, srgb("#0C0A08"), n.math("MAXIMUM", n.math("SUBTRACT", 1., O), _nh(n, q, .7))); r = n.mix(n.mix(.50, .68, nho), .9, n.math("MAXIMUM", w, n.math("SUBTRACT", 1., O))); mt = n.mix(1., .2, n.math("MAXIMUM", w, n.math("SUBTRACT", 1., O))); m, r, mt = _phu(n, m, r, mt, q, mau, ban, bun); return n.xong(m, r, mt, T, k, .0016)


def day_thung(ten="DayThung", ban=.25, mau=0., sang=1., k=.6, tam=None):
    """Day thung gai nau vang, tho soi doc theo tao. Dung cho soi_ben / nut_thung / dau_tua (da co 'uv_m').   tam: bo ba mau rieng.   Dung:  soi_ben('Day', C, .008, mat=day_thung())"""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); T, G = _anh(n, _o_anh("_soi", _ve_soi), 9., 26.); lon, nho = n.noise(16, 5, .6, .4), n.noise(190, 4, .7); a, b, e = tam or ("#1E170F", "#50443A", "#867863"); m = n.mix(g(a), g(b), n.ramp(n.mix(n.mix(lon, G, .55), nho, .2), (.30, 0), (.58, 1))); m = n.mix(m, g(e), _nh(n, n.ramp(n.mix(G, nho, .35), (.48, 0), (.70, 1)), .45)); m = n.mix(m, g(e, 1.05), _nh(n, c, .42)); m = n.mix(m, srgb("#0F0A06"), _nh(n, q, .92))
    m, r, mt = _phu(n, m, n.mix(.80, .95, nho), 0., q, mau, ban, None); return n.xong(m, r, mt, _cg(n, T, _nh(n, nho, .4)), k, .0011)


def da_nguoi(ten="DaNguoi", ban=.35, sang=1., k=.35):
    """Da mat gio suong: ung do (ve paint(o, 'do_', v) cho mui, ma, vanh tai), quang mat / hom ma toi (paint 'toi_'), rau ngan lam cham (paint 'rau_' 0..1), lo chan long, bui den. Mau MAU['da_mat'].   Dung:  paint(o, 'rau_', v); mon(o); o.data.materials.append(da_nguoi())"""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); lon, vua, nho = n.noise(16, 5, .6, .4), n.noise(60, 6, .66, .4), n.noise(300, 4, .7); v = n.voro(900); lo = n.ramp(v, (.10, 0), (.40, 1)); nhan = n.ramp(n.voro(260, "DISTANCE_TO_EDGE"), (0, 0), (.09, 1))
    m = n.mix(g("#60483D"), g("#806A5C"), n.ramp(n.mix(lon, vua, .45), (.34, 0), (.64, 1))); m = n.mix(m, g("#8A4A3C"), _nh(n, n.math("MAXIMUM", _nh(n, n.attr("do_"), .50), _nh(n, n.ramp(n.noise(24, 5, .62), (.52, 0), (.72, 1)), .28)), n.ramp(vua, (.3, .6), (.7, 1)))); m = n.mix(m, g("#5D3A30"), _nh(n, n.attr("toi_"), .70)); m = n.mix(m, g("#9F8573"), _nh(n, c, .30)); m = n.mix(m, g("#4A2A22"), _nh(n, q, .75)); m = n.mix(m, g("#6A4436"), _nh(n, n.math("SUBTRACT", 1., lo), .22))
    R = n.attr("rau_"); soi = n.ramp(n.noise(520, 2, .5, 0., (1, 1, .35)), (.44, 1), (.58, 0)); m = n.mix(m, n.mix(srgb("#2A1E18"), srgb("#5A4638"), nho), _nh(n, R, n.mix(.42, .92, soi))); b = _nh(n, n.ramp(n.noise(20, 7, .72, .6), (.50, 0), (.72, 1)), ban); m = n.mix(m, srgb("#35261C"), _nh(n, b, .55)); r = n.mix(n.ramp(vua, (.3, .46), (.7, .62)), .80, n.math("MAXIMUM", b, _nh(n, R, .7))); m, r, mt = _phu(n, m, r, 0., q, 0, 0., None)
    return n.xong(m, r, mt, _cg(n, _cg(n, _nh(n, lo, .30), _nh(n, nhan, .22)), _cg(n, _nh(n, vua, .4), _nh(n, _nh(n, R, soi), .6))), k, .0007)


def go(ten="Go", van=(14, 14, 1), sang=1., ban=.3, k=.6):
    """Go van cu xam nau (mat trong khien): tho doc, nut ne, mat go. van = gian theo x, y, z, truc co so NHO la huong tho; ranh giua cac tam van tu day bang deform.   Dung:  go()"""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); a, b, d = n.noise(11, 6, .62, .5, van), n.noise(55, 5, .65, .2, van), n.noise(5, 4, .6); nut = n.ramp(n.noise(26, 3, .5, .3, van), (.30, 1), (.36, 0)); m = n.mix(g("#1E1814"), g("#443B33"), n.ramp(n.mix(a, b, .45), (.34, 0), (.64, 1))); m = n.mix(m, g("#665D54"), _nh(n, n.ramp(n.mix(b, d, .5), (.50, 0), (.68, 1)), .50)); m = n.mix(m, g("#9C8D7E"), _nh(n, c, .55)); m = n.mix(m, srgb("#0E0A07"), n.math("MAXIMUM", _nh(n, q, .9), _nh(n, nut, .8)))
    m, r, mt = _phu(n, m, n.mix(.70, .90, b), 0., q, 0, ban, None); return n.xong(m, r, mt, n.math("SUBTRACT", _cg(n, _nh(n, a, .5), _nh(n, b, .6)), _nh(n, nut, .8)), k, .0018)


def lot_toi(ten="LotToi", mau="#120E0B"):
    """Lot den mo cho long ong tay, mieng mu, trong co ao: nguoi xem khong nhin xuyen vao rong.   Dung:  lot_toi()"""
    n = Nut(ten); return n.xong(n.mix(srgb(mau), tuple(2.2 * v for v in srgb(mau)), n.noise(60, 5)), .95)


# ================================================================== 2a. do cao: giap
def bien(uv, D, kin=True):
    """uv (n, 2), D duong gap khuc (m, 2). Tra ve (khoang cach co dau: duong = nam TRONG da giac kin, s = do dai cung tai diem gan nhat chay theo vien). kin=False: khoang cach khong dau.   Dung:  d, s = bien(np.stack([x, z], 1), VIEN); h = vien_cuon(d, .006)"""
    uv = np.asarray(uv, float); D = np.asarray(D, float); A = D if kin else D[:-1]; B = np.roll(D, -1, 0) if kin else D[1:]; E = B - A; L = np.linalg.norm(E, axis=1); S = np.r_[0, np.cumsum(L)]; best = np.full(len(uv), 9e9); s = np.zeros(len(uv)); ins = np.zeros(len(uv), bool)
    for a, e, l, s0 in zip(A, E, L, S):
        if l < 1e-12: continue
        w = uv - a; t = np.clip(w @ e / (l * l), 0, 1); d = ((w - t[:, None] * e) ** 2).sum(1); m = d < best; best[m] = d[m]; s[m] = s0 + t[m] * l
        if kin: b = a + e; c = (a[1] > uv[:, 1]) != (b[1] > uv[:, 1]); ins ^= c & (uv[:, 0] < e[0] * (uv[:, 1] - a[1]) / (e[1] if abs(e[1]) > 1e-12 else 1e-12) + a[0])
    d = np.sqrt(best); return np.where(ins, d, -d) if kin else d, s


def vien_cuon(d, w):
    """Vien thep cuon tron quanh day: go tron sat mep, roi mot ranh lom hep, roi mat tam. d: khoang cach tu mep vao, w: be rong go. h -.18..1.   Dung:  P + N * (vien_cuon(d, .006) * .003)[:, None]"""
    d = np.asarray(d, float); t = 2 * d / w - 1; r = np.where((d >= 0) & (d <= w), np.sqrt(np.maximum(1 - t * t, 0)), 0); return r - .18 * np.exp(-((d - w * 1.18) / (.20 * w)) ** 2)


def vanh(d, w, kieu="kep", s=None, buoc=None):
    """Vanh trang tri chay theo mep: 'tron' go nua tron, 'kep' hai go kep mot ranh, 'vat' dai phang vat canh, 'khac' mot ranh khac chim cach mep w. h 0..1 ('khac': -1..0).   Dung:  h = vanh(d - .012, .006, 'kep')"""
    d = np.asarray(d, float); q = lambda a, b: np.where((d > a * w) & (d < b * w), np.sqrt(np.maximum(1 - (2 * (d / w - a) / (b - a) - 1) ** 2, 0)), 0)
    if kieu == "khac": return -np.exp(-((d - w) / (.0009 + .08 * w)) ** 2)
    if kieu == "vat": return ss(0, .16 * w, d) * (1 - ss(.80 * w, w, d))
    return q(0, 1) if kieu == "tron" else np.maximum(np.maximum(q(0, .55), .72 * q(.68, 1.)), .30 * ss(0, .1 * w, d) * (1 - ss(.9 * w, w, d)))


def dinh(P, C, r, cao=1.):
    """Dau dinh tan hinh vom co vanh lom quanh: P (n, 3|2), C (k, 3|2) tam dinh, r ban kinh. h -.25..1. (Muon dinh roi, sac net: dinh_tan())   Dung:  P + N * (dinh(P, TAM, .004) * .0025)[:, None]"""
    P, C = np.asarray(P, float), np.atleast_2d(np.asarray(C, float)); h = np.zeros(len(P))
    for c in C: d = np.sqrt(((P[:, :len(c)] - c) ** 2).sum(1)) / r; h = np.where(d < 1, np.sqrt(np.maximum(1 - d * d, 0)) * cao, np.where(d < 1.35, np.minimum(h, -.25 * np.sin((d - 1) / .35 * np.pi)), h))
    return h


def rai(dai, buoc, le=.5):
    """Vi tri cach deu tren vien dai `dai`, buoc gan dung, de rai dinh.   Dung:  for s in rai(L, .04): ..."""
    n = max(int(round(dai / buoc)), 1); return (np.arange(n) + le) * dai / n


def bua(P, freq=32., seed=0):
    """Vet bua go lom nong khap mat (tam giap ren tay): 0 phang .. -1 day vet. Chi nen 0.3 - 0.7 mm.   Dung:  P + N * (bua(P, 32) * .0005)[:, None]"""
    a, b, i = cells(np.asarray(P) + .010 * fbm(P, freq * .4, 2, seed=seed + 5)[:, None], freq, seed); return -np.maximum(1 - (a / .62) ** 2, 0) * (.35 + .65 * i)


def mop(P, N, n=5, r=(.018, .045), seed=0, tam=None):
    """Cho mop, don lom to va thua (n cho, ban kinh r met), day hoi lech, vanh hoi phong. h -1..+.12. tam: (k, 3) dat tay.   Dung:  P + N * (mop(P, N, 5, seed=3) * .003)[:, None]"""
    P, N = np.asarray(P, float), np.asarray(N, float); R = np.random.default_rng(seed); h = np.zeros(len(P)); I = R.integers(len(P), size=n) if tam is None else [int(np.argmin(((P - c) ** 2).sum(1))) for c in np.atleast_2d(np.asarray(tam, float))]
    for i in I: a = R.uniform(*r); t = nm(np.cross(N[i], R.normal(size=3))); q = P - P[i]; d = np.linalg.norm(q + t * (q @ t * R.uniform(-.35, .1))[:, None], axis=1) / a * (1 + .18 * fbm(P, 1.2 / a, 2, seed=int(i) % 97)); h = np.where((N @ N[i]) > .1, h - R.uniform(.45, 1.) * np.maximum(1 - d ** 1.7, 0) ** 1.4 + .12 * np.exp(-((d - 1.12) / .16) ** 2), h)
    return h


def vet_chem(P, N, n=8, dai=(.04, .14), rong=.0016, seed=1, huong=None, nhat=None):
    """Vet chem dai tren giap: n nhat hoi cong, giua sau hai dau nong, mep day len. Tra ve (h -1..+.3, sang 0..1 kim loai moi lo). nhat: danh sach (diem dau, diem cuoi) dat tay thay cho ngau nhien.
    Dung:  h, sg = vet_chem(P, N, 6, seed=4); deform: P + N * (h * .0012)[:, None]; roi paint(o, 'sang_', sg)"""
    P, N = np.asarray(P, float), np.asarray(N, float); R = np.random.RandomState(seed); h = np.zeros(len(P)); g = np.zeros(len(P)); K = []
    for a in range(n if nhat is None else len(nhat)):
        if nhat is None: i = R.randint(len(P)); c, m = P[i], N[i]; t = np.cross(m, R.normal(size=3)) if huong is None else np.asarray(huong, float) + R.normal(size=3) * .25; L = R.uniform(*dai) * .5
        else: p, q = (np.asarray(x, float) for x in nhat[a]); c = (p + q) / 2; i = int(np.argmin(((P - c) ** 2).sum(1))); m = N[i]; t = q - p; L = np.linalg.norm(t) / 2
        t = nm(t - m * (t @ m)); b = np.cross(m, t); q = P - c; x = q @ t / L; y = q @ b + .06 * L * (x * x - .4) * R.uniform(-1, 1) + rong * .5 * np.sin(x * 9 + i); k = (np.abs(x) < 1) & (np.abs(q @ m) < .05 + L * .5) & (N @ m > .2); w = rong * R.uniform(.7, 1.3) * np.sqrt(np.maximum(1 - x * x, 0)) + 1e-6; e = np.abs(y) / w; f = np.maximum(1 - x * x, 0) ** .5
        h = np.where(k & (e < 1), np.minimum(h, -(1 - e) * f), np.where(k & (e < 2.2), np.maximum(h, .3 * f * np.sin((e - 1) / 1.2 * np.pi)), h)); g = np.where(k & (e < 1.3), np.maximum(g, f * (1.3 - e)), g)
    return h, g.clip(0, 1)


def song_giua(x, rong=.05, tron=.0012):
    """Song sac giua giap nguc / ong chan / giap goi: x = khoang cach co dau toi duong giua (met). h 0..1, 1 o dinh song, tat dan het sau `rong`.   Dung:  P + N * (song_giua(P[:, 0], .06) * .006)[:, None]"""
    a = np.sqrt(np.asarray(x, float) ** 2 + tron ** 2) - tron; return np.maximum(1 - a / rong, 0) ** 1.6


def khia(u, n=1., sac=1.7):
    """Ranh khia lap theo u, song nhon hep, long lom: h 0 (day) .. 1 (song); n ranh tren mot don vi u.   Dung:  P + N * (khia(goc / 6.283, 24) * .001)[:, None]"""
    return np.abs((np.asarray(u, float) * n) % 1 * 2 - 1) ** sac


# ================================================================== 2b. do cao: vai
def khau(d, s, buoc=.0065, dai=.64, r=.0009):
    """Duong chi may: d khoang cach (met, co dau hay khong) toi duong may, s do dai doc duong. Tra ve (h -.5..1: ranh ep hai ben, mui chi noi; chi 0..1 de paint 'chi_').   Dung:  h, c = khau(d - .008, s); P + N * (h * .0010)[:, None]; paint(o, 'chi_', c)"""
    d, s = np.abs(np.asarray(d, float)), np.asarray(s, float); f = (s / buoc) % 1; t = (f - dai / 2) / (dai / 2); e = np.where(f < dai, np.sqrt(np.maximum(1 - np.abs(t) ** 3, 0)), 0); c = np.sqrt(np.maximum(1 - (d / r) ** 2, 0)) * e; return np.maximum(c, 0) * 1.3 - .5 * np.exp(-(d / (2.2 * r)) ** 2), ss(.05, .5, c)


def vien_khau(d, w, s=None, day=.55):
    """Dai vien vai may om mep: d khoang cach tu mep vao, w be rong dai. Tra ve (h 0..1 mat dai hoi phong, mep trong ep xuong, mat = 1 trong dai, chi = mui chi sat mep trong). Doi vat lieu theo mat (ban cao tach manh, hoac hai vat).
    Dung:  h, mat, c = vien_khau(d, .014, s); P + N * (h * .0030)[:, None]"""
    d = np.asarray(d, float); t = np.clip(d / w, 0, 1.6); mat = (d < w) * 1.; h = np.where(d < w, (1 - np.abs(2 * t - 1) ** 4) * (1 - day) + day * ss(0, .10, t) * (1 - ss(.94, 1, t)), 0) - .25 * np.exp(-((t - 1.03) / .05) ** 2); c = np.zeros_like(h)
    if s is not None: a, c = khau(d - w * .82, s, .0055, .6, .0007); h = h + .22 * a
    return h, mat, c


def chan_bong(u, v, rong=.06, cao=.07, seed=0, phong=.42, xo=1.):
    """Chan bong qua tram: u, v tinh bang SO O (qua tram rong 1 theo u, cao 1 theo v), rong / cao: co mot o that (met, so hoac mang) de duong chi dung co. Tra ve (h 0 o duong chi .. 1 dinh goi, khe 0..1 ranh, chi 0..1 mui chi, sac 0..1 ngau nhien tung o).
    Goi phong tron, moi goi cao thap khac nhau, duong chi lun sau, nhun nho vuong goc duong chi. Vong kin: u chay du so nguyen o.   Dung:  xem khac_chan_bong()"""
    u, v = np.asarray(u, float), np.asarray(v, float); rong, cao = (np.broadcast_to(np.asarray(a, float), u.shape) for a in (rong, cao)); Q = np.stack([u * rong, v * cao, 0 * u + seed * .37], -1); u = u + xo * .030 * perlin(Q * 11 + 3); v = v + xo * .030 * perlin(Q * 11 + 31); a, b = u + v, u - v; ia, ib = np.floor(a), np.floor(b); fa, fb = a - ia, b - ib; ng = np.sqrt(1 / rong ** 2 + 1 / cao ** 2); da_, db_ = np.minimum(fa, 1 - fa) / ng, np.minimum(fb, 1 - fb) / ng
    k = np.sin(ia * 12.9898 + ib * 78.233 + seed) * 43758.5453; k = k - np.floor(k); h = ((1 - (2 * fa - 1) ** 2).clip(0) * (1 - (2 * fb - 1) ** 2).clip(0)) ** phong * (.80 + .28 * k); d = np.minimum(da_, db_); S = np.where(da_ < db_, (fb + ib) / ng, (fa + ia) / ng); nh = perlin(np.stack([S * 150, 0 * S + ia * 3.1, 0 * S + ib * 1.7 + seed], -1))
    h = h + .10 * nh * np.exp(-d / .0085) * ss(0, .002, d) * xo + .06 * perlin(Q * 48) * h * xo; khe = np.exp(-(d / .0021) ** 2); _, c = khau(d, S, .0058, .62, .0009); return h * ss(-.0004, .0034, d) + .07 * c, khe, c, .03 + .94 * k


def khac_chan_bong(o, u, v, rong=.06, cao=.07, day=.008, seed=0, mat=None, **k):
    """Lam tat ca cho mot tam chan bong: day goi len theo phap tuyen (day = do phong met, am neu phap tuyen quay vao trong), ve 'khe_', 'chi_', 'sac_', 'nep_'. mat: (n,) 0..1 cho nao co chan (0 = phang, vd duoi dai vien). Luoi can o <= 2.5 mm. Xong roi goi mon(o).
    Dung:  u = goc / 2 / pi * 22; v = (z - .55) / .07; khac_chan_bong(hi, u, v, chu_vi / 22, .07); mon(hi); hi.data.materials.append(vai_chan())"""
    h, khe, c, sac = chan_bong(u, v, rong, cao, seed, **k); w = np.ones(len(h)) if mat is None else np.asarray(mat, float); deform(o, lambda P, N: P + N * (h * day * w)[:, None]); paint(o, "khe_", khe * w * .9); paint(o, "chi_", c * w); paint(o, "sac_", sac * w); ve_nep(o, (h * 1.9 - 1.25) * w); return o


def vong_xich(o, u, v, day=.0016):
    """Giap luoi bang hinh that: u, v (n,) tinh bang SO VONG (u ngang: 1 = 7.9 mm; v doc huong LEN: 1 hang = 3.8 mm voi vong 9 mm). Day dinh theo phap tuyen va ve 'vong' cho xich(). Luoi can >= 6 dinh moi vong nen chi dung cho manh nho; binh thuong xich() + ve_uv la du.   Dung:  vong_xich(o, x / .0079, z / .0038); mon(o); xich()"""
    u, v = np.asarray(u, float), np.asarray(v, float); Z = np.full(len(u), -9.); T = np.random.default_rng(4).uniform(0, 1, (16, 8))
    for dj in range(-3, 4):
        j = (np.floor(v) + dj).astype(int); le = j % 2
        for di in (-1, 0, 1): i = np.floor(u).astype(int) + di; t = T[j % 16, i % 8]; Z = np.maximum(Z, _mot_vong(u - (i + .5 * le + .25 + .035 * np.sin(t * 40)), (v - j - .5) * _VX["py"] - .03 * np.sin(t * 70), t, le))
    h = np.where(Z > -5, ((Z + .22) / .58).clip(.06, 1), 0); deform(o, lambda P, N: P + N * (h * day)[:, None]); return paint(o, "vong", np.stack([h, 0 * h, 0 * h + 1], 1))


_gon = lambda f, e=.02: (np.sqrt(np.cos(f / 2) ** 2 + e) - .62) / .38          # nep: song tron, ranh hep, -1.3..1


def nep_toa(P, moc, N0=(0, -1, 0), so=11, xa=.22, gan=.015, quat=None, seed=0):
    """Nep vai toa quat tu diem ghim (khoa ao choang, vai, nut that): P (n, 3), moc diem ghim, N0 phap tuyen mat vai tai do, so: so nep trong ca vong tron, xa: tat dan sau chung nay met, gan: bat dau hien. quat = (vec huong giua, goc mo do) chi toa trong mot quat. h ~ -1.3..1.
    Dung:  h = nep_toa(P, KHOA, (0, -1, 0), 12, .25, quat=((-1, 0, -.6), 120)); P + N * (h * .006)[:, None]; ve_nep(o, h)"""
    n = nm(np.asarray(N0, float)); q = np.asarray(P, float) - np.asarray(moc, float); a = nm(np.asarray(quat[0], float) - n * (n @ np.asarray(quat[0], float))) if quat else nm(np.cross(n, (.2, .1, 1))); b = np.cross(n, a); x, y = q @ a, q @ b; r = np.hypot(x, y); t = np.arctan2(y, x); w = perlin(np.stack([np.cos(t) * 1.6, np.sin(t) * 1.6, r * 5 + seed], -1)); f = so * t + 3.2 * w; h = _gon(f) + .35 * _gon(2.1 * f + 4 * w + 1) * ss(.06, .16, r)
    m = ss(gan * .3, gan * 2.5, r) * np.exp(-(r / xa) ** 1.6) * (.65 + .7 * perlin(np.stack([np.cos(t) * 2.3, np.sin(t) * 2.3, 0 * r + seed + 9], -1)) + .2); return h * m * (1 - ss(.72, 1., np.abs(t) / math.radians(quat[1] / 2)) if quat else 1.)


def nep_vai(u, v, nep=7, vong=0., seed=1):
    """Nep vai ru: u 0..1 ngang, v 0..1 tu tren xuong. nep: so nep doc; vong 0..1: them nep vong chu U ru giua hai vai (nhu lung ao choang trong anh). Tra ve (h ~ -1.4..1.3, s lech ngang) : X + N * h * sau + T * s * sau * .35.   Dung:  h, s = nep_vai(u, v, 7, .8)"""
    q = lambda a, b, s: perlin(np.stack([u * a, v * b, np.full_like(u, seed * 3.71 + s)], -1), seed + 5); w = q(nep * .45, .9, 0) + .4 * q(nep * 1.1, 2.0, 1.3); f = 2 * np.pi * nep * u + w * 4.4; a = np.clip(.70 + 1.5 * q(nep * .42, .8, 2.6), .12, 1.5); h = _gon(f, .015) * a + .26 * np.cos(f * 2.13 + 4 * w) * ss(.12, .7, v) + .22 * q(nep * 1.7, 3.5, 4.4); s = -np.sin(f) * a
    if vong: k = (1 - (2 * u - 1) ** 2); f2 = 2 * np.pi * 6. * (v - .36 * k ** .8) + 2.6 * w; m = vong * ss(.01, .10, v) * ss(.80, .35, v) * ss(.06, .55, k); h = h * (1 - .80 * m) + m * 1.15 * _gon(f2); s = s * (1 - .8 * m)
    return h, s


def nep_nhun(s, d, so=60., sau=.03, seed=0):
    """Nhun nho vuong goc mot duong may / day that (mieng tui, co tay, duoi day thung): s do dai doc duong (met), d khoang cach toi duong. so: nep tren met, sau: tat sau met. h -1..1.   Dung:  P + N * (nep_nhun(s, d) * .0025)[:, None]"""
    s, d = np.asarray(s, float), np.abs(np.asarray(d, float)); w = perlin(np.stack([s * so * .35, d * 30, 0 * s + seed], -1)); return _gon(2 * np.pi * s * so + 1.7 * w) * np.exp(-(d / sau) ** 1.3)


# ================================================================== 2c. do cao: da
def nhan_da(P, co=55., seed=0, huong=None):
    """Nut nhan da cu: mang nep gay khuc -1..0 thanh tung dam. co: so o nhan tren met; huong: vec, nhan keo dai theo huong nay.   Dung:  P + N * (nhan_da(P) * .0007)[:, None]"""
    P = np.asarray(P, float); Q = P + .012 * np.stack([fbm(P, co * .5, 2, seed=seed + s) for s in (1, 2, 3)], 1)
    if huong is not None: t = nm(np.asarray(huong, float)); Q = Q - t * (Q @ t)[:, None] * .65
    a, b, i = cells(Q, co, seed); return -(1 - ss(.0, .15, b - a)) * ss(-.25, .25, fbm(P, 14, 2, seed=seed + 9) + .08)


def lop_chong(t, n, le=.10, moi=.12, seed=0, nguoc=False):
    """n lop da / vai quan de len nhau theo t 0..1 (bao tay, mu giay, la giap vai). Lop sau (t lon) chui duoi lop truoc; nguoc=True thi nguoc lai. moi: do tron mep, le: do nghieng mat lop. Tra ve (h 0..1, khe 0..1 bong duoi mep, ma lop).
    Dung:  h, khe, i = lop_chong((dai + .004 * song) / L, 7); P + N * (h * .0035)[:, None]; mon(o, them=khe)"""
    t = np.asarray(t, float) * n; t = n - t if nguoc else t; i = np.floor(t).clip(0, n - 1); f = (t - i).clip(0, 1); k = np.sin(i * 7.13 + seed) * .5 + .5; h = (1 - le - .55 * (1 - f)) + le * k; h = h * np.sqrt(np.maximum(1 - (np.maximum(f - (1 - moi), 0) / moi) ** 2, 0)); return h, np.exp(-f / .07) * (t > .5), i


def nep_ep(t, n=5, seed=0, a=None):
    """Nep don ngang o khop (co tay gang, co giay, khuyu): t 0..1 doc khop, n nep, a: goc quanh ong (rad) de nep dut quang lech nhau. h -1..1, tat o hai dau.   Dung:  P + N * (nep_ep(t, 5, a=goc) * .0016)[:, None]"""
    t = np.asarray(t, float); a = 0 * t if a is None else np.asarray(a, float); w = perlin(np.stack([np.cos(a) * 1.3, np.sin(a) * 1.3, t * 3 + seed], -1)); f = 2 * np.pi * n * t + 2.6 * w; return (_gon(f, .008) + .35 * _gon(2.3 * f + 3 * w + 1, .01)) * .8 * ss(0, .12, t) * ss(1, .88, t) * (.62 + 1.1 * perlin(np.stack([np.cos(a) * 2.4, np.sin(a) * 2.4, t * n * .8 + seed + 5], -1)).clip(-.55, .5))


# ================================================================== 3. do nho
def _khung_doc(C, S, ngoai, kin, mem):
    """Khung doc duong nam tren mat: P, T doc, N ngoai, B ngang."""
    P = C; N = None
    if S is not None:
        for _ in range(2): Q, N = S(P); P = _mem(Q, mem * .5, kin)
    elif callable(ngoai): N = ngoai(P)
    else: N = np.broadcast_to(np.asarray((0, -1, 0) if ngoai is None else ngoai, float), P.shape)
    N = nm(_mem(N, mem, kin)); T = nm((np.roll(P, -1, 0) - np.roll(P, 1, 0)) if kin else np.gradient(P, axis=0)); N = nm(N - T * (N * T).sum(1)[:, None]); return P, T, N, np.cross(T, N)


def day_da(ten, C, rong=.028, day=.0032, S=None, ngoai=None, mat=None, thap=False, chi=True, dau="vuong", duoi="vuong", lo=None, kin=False, nang=.0004, doan=None, treo=False, seed=0):
    """Dai da co do day chay theo duong C (k, 3), nam om mat S. S: ham S(P) -> (diem, phap tuyen), lay bang mat_cua(vat); khong co S thi ngoai = vec (hoac ham) phap tuyen. dau, duoi: 'vuong' | 'nhon' (luoi dai tron nhon). lo: (vi tri met dau tien tinh tu cuoi, so lo, buoc) do lo xo khoa. kin: vong kin (C dau = cuoi).
    chi: hai duong chi hai mep. thap=True: ban it tam giac (doan: so doan, mac dinh 1 doan / 2.2 cm; 6 tam giac moi doan, treo=True dong ca mat duoi: 8). nang: ho khoi mat.   Dung:  hi = day_da('Dai_high', C, .03, S=S, mat=da('DaDai', 'do')); lo = day_da('Dai', C, .03, S=S, thap=True)"""
    L = dai_duong(deu(C, 200)); m = (doan or max(int(L / .022), 4)) + 1 if thap else int(np.clip(L / .0011, 60, 1600)); P = deu(C, m); P = P[:-1] if kin else P; mf = 0 if thap else int(np.clip((.014 / (L / m)) ** 2, 2, 400)); P, T, N, B = _khung_doc(P, S, ngoai, kin, mf); m = len(P); s = np.linspace(0, L, m); w = rong / 2
    if thap: x = np.array([-1, -.86, .86, 1.]); h = np.array([-.35, .98, .98, -.35]); x, h = (np.r_[x], np.r_[h])
    else: c = np.linspace(-1, 1, 27); x = np.r_[-1, c * .985, 1]; h = np.r_[-.35, 1 - .42 * np.abs(c) ** 8 + .06 * (1 - c * c), -.35]
    W = np.ones(m)
    for k, e in ((dau, s), (duoi, L - s)): W = W * (np.sqrt(np.maximum(1 - (1 - np.clip(e / (rong * .85), 0, 1)) ** 2.2, 0)).clip(.12) if k == "nhon" else 1.)
    if kin: W = np.ones(m)
    X = P[:, None] + B[:, None] * (x[None] * w * W[:, None])[..., None]; H = np.tile(h * day, (m, 1))
    if S is not None: Q, _ = S(X.reshape(-1, 3)); e = ((Q.reshape(X.shape) - P[:, None]) * N[:, None]).sum(-1).clip(-rong * .45, rong * .45); H = H + _mem(e, mf, kin)
    H = H + nang; ch = np.zeros(H.shape); toi = np.zeros(H.shape)
    if not thap:
        ed = (1 - np.abs(x))[None] * w; ss_ = np.broadcast_to(s[:, None], H.shape); Y = np.stack([ss_, np.broadcast_to(x * w, H.shape), 0 * H + seed], -1); tr = (np.abs(x) < .99)[None]
        if chi: a, ch = khau(ed - .0032, ss_, .0062, .62, .0009); ch = ch * tr; H = H + a * .0007 * tr
        H = H + tr * (.00045 * fbm(Y * (1, 1.6, 1), 60, 3, seed=seed) - .0008 * ss(.10, .0, np.abs(perlin(Y * (95, 26, 1)))) * ss(.0, .5, perlin(Y * 21 + 5)))          # gon va nep gay ngang
        if lo:
            for k in range(lo[1]): d = np.hypot(ss_ - (L - lo[0] - k * lo[2]), x[None] * w) / .0021; H = H - tr * day * .9 * (1 - ss(.75, 1.05, d)) + tr * .0004 * np.exp(-((d - 1.25) / .25) ** 2); toi = np.maximum(toi, tr * (1 - ss(.7, 1.1, d)))
    X = X + N[:, None] * H[..., None]
    if thap and S is not None:          # ban thap: do giua hai hang dinh, cho nao mat duoi (song giap) sap choi len thi nang ca hang
        for _ in range(3):
            A_ = X[:, 1:3]; j = np.roll(np.arange(m), -1) if kin else np.minimum(np.arange(m) + 1, m - 1); D_ = A_[j]; g = np.stack([a * (1 - f) + b * f for a, b in ((A_[:, 0], D_[:, 1]), (A_[:, 1], D_[:, 0]), (A_[:, 0], D_[:, 0]), (A_[:, 1], D_[:, 1]), (A_[:, 0], A_[:, 1])) for f in np.linspace(0, 1, 9)], 1).reshape(-1, 3)
            Q, Nq = S(g); q = g - Q; c = (day * .45 - (q * Nq).sum(-1)).clip(0, day) * (np.linalg.norm(q - Nq * (q * Nq).sum(-1)[:, None], axis=1) < day * .5); c = c.reshape(m, -1).max(1); X[:, 1:3] += N[:, None] * np.maximum(c, np.roll(c, 1) if kin else np.r_[0, c[:-1]])[:, None, None] * 1.05
    if kin: X = np.concatenate([X, X[:1]], 0)
    dong = treo or not thap; X = X[:, ::-1]; o = vo(ten, X, None, kin=dong, nap=dong and not kin)
    if not dong and (np.cross(X[0, 2] - X[0, 1], X[1, 1] - X[0, 1]) @ N[0]) < 0: o.data.flip_normals()
    if thap: return o
    if kin: ch, toi = (np.concatenate([a, a[:1]], 0) for a in (ch, toi))
    paint(o, "chi_", ch[:, ::-1].ravel()); mon(o, nho=1.8, to=6., them=toi[:, ::-1].ravel()); o.data.materials.append(mat or da("DaDai", "do")); return o


def _ghep(ds, ten): return join(ds, ten)


def dinh_tan(ten, C, N, r=.0045, cao=.55, mat=None, thap=False):
    """Dinh tan dau vom that: C (k, 3) tam nam tren mat, N (k, 3) hoac (3,) phap tuyen. cao: do vom / r. thap: 6 canh, 18 tam giac moi dinh. Tra ve mot vat.   Dung:  dinh_tan('Dinh_high', TAM, PHAP, .004, mat=thep('ThepDinh', gi=.5))"""
    C = np.atleast_2d(np.asarray(C, float)); N = nm(np.broadcast_to(np.asarray(N, float), C.shape)); q, hs = (6, ((1., -.12), (.70, .74))) if thap else (28, [(1.10, -.10), (1.10, .03), (1.03, .10), (.99, .12)] + [(math.cos(a), .12 + .88 * math.sin(a)) for a in np.linspace(.12, 1.45, 9)]); a = np.linspace(0, 2 * np.pi, q, False); V, F, U = [], [], []; f0, i, j = _o(len(hs), q, True); k = 0
    for z, (c, n) in enumerate(zip(C, N)):
        x = nm(np.cross(n, (.31, .17, .93))); y = np.cross(n, x); g = 1 + .05 * math.sin(z * 5.1); R = [c + (x * np.cos(a)[:, None] + y * np.sin(a)[:, None]) * r * u * g + n * r * cao * h for u, h in hs]; v = np.vstack(R + [c + n * r * cao * hs[-1][1] * 1.02]); t = len(hs) * q; f = np.vstack([np.stack([f0[:, 0], f0[:, 1], f0[:, 2]], 1), np.stack([f0[:, 0], f0[:, 2], f0[:, 3]], 1), np.stack([(len(hs) - 1) * q + np.arange(q), (len(hs) - 1) * q + (np.arange(q) + 1) % q, np.full(q, t)], 1)]); uv = np.vstack([np.stack([np.cos(a), np.sin(a)], 1) * r * (len(hs) - .7 * e) / len(hs) for e in range(len(hs))] + [np.zeros((1, 2))]) + (z * r * 2.4, 0); V.append(v); F.append(f + k); U.append(uv[f]); k += len(v)
    o = luoi(ten, np.vstack(V), np.vstack(F), None, uv=np.vstack(U).reshape(-1, 2))
    if thap: return o
    deform(o, lambda P, N_: P + N_ * (.05 * r * fbm(P, .6 / r, 2))[:, None]); mon(o, nho=1.5, to=4., canh=.8); o.data.materials.append(mat or thep("ThepDinh", cu=.9, gi=.6, sang=.68)); return o


def khoa(ten, c, doc, ngoai, rong=.028, r=.0022, mat=None, mat_da=None, giu=True, thap=False, dai=None):
    """Khoa dai thep: khung chu nhat bo goc om ngang dai da rong `rong`, kim khoa, va vong da giu dau dai. c: tam khoa NAM TREN mat ngoai cua dai da; doc: huong doc dai (ve phia dau dai tho ra); ngoai: phap tuyen. giu: co vong da giu cach khoa 1.1 rong. Luoi dai tho ra: tu lam bang day_da(duoi='nhon', lo=...).
    Dung:  khoa('Khoa_high', c, t, n, .03); lo = khoa('Khoa', c, t, n, .03, thap=True)"""
    c = np.asarray(c, float); n = nm(np.asarray(ngoai, float)); t = nm(np.asarray(doc, float)); t = nm(t - n * (t @ n)); b = np.cross(n, t); A, Bn = (dai or rong * 1.05) / 2, rong / 2 + r * 1.6; q = 8 if thap else 88; a = np.linspace(0, 2 * np.pi, q, False) + (np.pi / 8 if thap else 0); e = .36; x = np.sign(np.cos(a)) * np.abs(np.cos(a)) ** e * A; y = np.sign(np.sin(a)) * np.abs(np.sin(a)) ** e * Bn; P = c + t * x[:, None] + b * y[:, None] + n * (r * .7 - .10 * rong * (y / Bn) ** 2 * 0)[:, None]
    def ong(P, r1, r2, k, vong, up): T = nm(np.roll(P, -1, 0) - np.roll(P, 1, 0)) if vong else nm(np.gradient(P, axis=0)); u = nm(up - T * (T @ up)[:, None]); w = np.cross(T, u); g = np.linspace(0, 2 * np.pi, k, False) + (np.pi / 4 if thap else 0); X = P[:, None] + w[:, None] * (np.cos(g)[None] * np.broadcast_to(r1, len(P))[:, None])[..., None] + u[:, None] * (np.sin(g)[None] * np.broadcast_to(r2, len(P))[:, None])[..., None]; return np.concatenate([X, X[:1]], 0) if vong else X
    k = 4 if thap else 14; ds = [vo("k", ong(P, r * (1.28 if thap else 1.05), r * (1.15 if thap else .85), k, True, n), None, nap=False)]; z = np.linspace(-1, 1, 3 if thap else 30); K = c + t * (z * A * 1.02 + (z > .9) * r * .5)[:, None] + n * (r * (.9 + 1.1 * np.sqrt(np.maximum(1 - z * z * .8, 0))))[:, None]; ds.append(vo("k", ong(K, r * (.72 - .22 * ss(.3, 1, z)), r * .62, k, False, n)))
    if not thap:
        v = np.linspace(0, 2 * np.pi, 40, False); M = c - t * A + (n * np.sin(v)[:, None] + t * np.cos(v)[:, None]) * r * 1.25 + n * r * .7; ds.append(vo("k", ong(M, r * .75, r * .35, 10, True, b), None, nap=False)); mt = mat or thep("ThepKhoa", cu=.9, gi=.6, sang=.62)
        for o in ds: deform(o, lambda P, N: P + N * (.07 * r * fbm(P, .5 / r, 3))[:, None]); mon(o, nho=1.8, to=5.); o.data.materials.append(mt)
    if giu:          # vong da giu dau dai
        g = c + t * rong * 1.1; w = rong * .16; zz = np.array([(-1, -.2), (-1, .5), (-.9, 1), (.9, 1), (1, .5), (1, -.2)]) if not thap else np.array([(-1, -.2), (-.95, 1), (.95, 1), (1, -.2)]); H = .0042; zz = deu(np.c_[zz * (rong / 2 + .0018, H), 0 * zz[:, 0]], 60)[:, :2] if not thap else zz * (rong / 2 + .0018, H); m = np.array([-1, -.94, -.6, 0, .6, .94, 1.]) if not thap else np.array([-1, 1.]); hh = np.array([0, .8, 1, 1, 1, .8, 0]) if not thap else np.array([1., 1.])
        X = np.stack([g + t * w * u + b * zz[:, :1] + n * (zz[:, 1:] + .0014 * v) + b * (np.sign(zz[:, :1]) * .0008 * v) for u, v in zip(m, hh)], 0); o = vo("g", X, None, kin=False, nap=False)
        if np.cross(X[0, 1] - X[0, 0], X[1, 0] - X[0, 0]) @ (g + n * H * .5 - X[0, 0]) > 0: o.data.flip_normals()
        if not thap: o = subdiv(o, 1); bom_uv(o); mon(o); o.data.materials.append(mat_da or da("DaDai", "do"))
        ds.append(o)
    return _ghep(ds, ten)


def soi_ben(ten, C, r=.008, soi=3, buoc=None, mat=None, thap=False, canh=7, doan=None, up=(0, 0, 1), kin=False, xo=1., seed=0):
    """Day thung ben that: `soi` tao rieng xoan quanh nhau doc duong C (k, 3), ban kinh ngoai r (met, so hoac mang theo chieu dai). buoc: chieu dai mot vong xoan (mac dinh 6.5 r). thap: ong canh canh, co UV dai (doan: so doan, mac dinh 1 doan / 3 r).
    Dung:  soi_ben('Day_high', C, .008, mat=day_thung()); lo = soi_ben('Day', C, .008, thap=True)"""
    L = dai_duong(deu(C, 300)); r0 = float(np.mean(r)); buoc = buoc or 6.5 * r0; m = (doan or max(int(L / (3 * r0)), 4)) + 1 if thap else int(np.clip(L / (r0 * .22), 40, 1500)); D = deu(C, m); D = D[:-1] if kin else D; T, N, B = frames(D, up); m = len(D)
    if kin:          # tra goc xoan cua khung ve 0 khi khep vong
        T = nm(np.roll(D, -1, 0) - np.roll(D, 1, 0)); f = nm(N[0] - T[-1] * (N[0] @ T[-1])); g = math.atan2(np.cross(N[-1], f) @ T[-1], N[-1] @ f) * np.linspace(0, 1, m); N, B = N * np.cos(g)[:, None] + B * np.sin(g)[:, None], B * np.cos(g)[:, None] - N * np.sin(g)[:, None]; buoc = L / max(round(L / buoc), 1)
    R = np.interp(np.linspace(0, 1, m), np.linspace(0, 1, np.size(r)), np.ravel(r)) if np.ndim(r) else np.full(m, float(r)); s = np.linspace(0, L, m + kin)[:m]; k = lambda X: np.concatenate([X, X[:1]], 0) if kin else X
    if thap: a = np.linspace(0, 2 * np.pi, canh, False); X = D[:, None] + (N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None]) * R[:, None, None] * .97; return vo(ten, k(X), None, nap=not kin)
    ds = []; mt = mat or day_thung(); q = 18; b = np.linspace(0, 2 * np.pi, q, False); ro = {2: .50, 3: .535, 4: .59}.get(soi, .6)
    for j in range(soi):
        f = 2 * np.pi * (s / buoc + j / soi); n1 = N * np.cos(f)[:, None] + B * np.sin(f)[:, None]; n2 = B * np.cos(f)[:, None] - N * np.sin(f)[:, None]; O = D + n1 * (R * ro)[:, None]; P1 = np.stack([s * 55, 0 * s + j * 5, 0 * s + seed], -1); u = nm(T * buoc + n2 * (2 * np.pi * R * ro)[:, None]); n3 = np.cross(u, n1); w = R * (1.02 - ro) * 1.10 * (1 + .09 * xo * perlin(P1))
        g = 1 + .055 * np.cos(5 * b[None] + 2 * np.pi * s[:, None] / (buoc * .62)) + .05 * xo * perlin(np.stack([np.repeat(s[:, None], q, 1) * 150, np.cos(b)[None].repeat(m, 0) * 2, np.sin(b)[None].repeat(m, 0) * 2 + j * 7], -1)); X = O[:, None] + n1[:, None] * (np.cos(b)[None] * g * w[:, None])[..., None] + n3[:, None] * (np.sin(b)[None] * g * w[:, None])[..., None]; ds.append(vo("s", k(X), None, nap=not kin))
    for o in ds: mon(o, nho=1.6, to=5., canh=.6, khe=.4)
    o = _ghep(ds, ten); P = verts(o); KD = np.linspace(0, m - 1, min(m, 700)).astype(int); d = np.empty(len(P))
    for a in range(0, len(P), 20000): Q = P[a:a + 20000]; D2 = (Q ** 2).sum(1)[:, None] - 2 * Q @ D[KD].T + (D[KD] ** 2).sum(1); i = D2.argmin(1); d[a:a + 20000] = np.sqrt(D2.min(1).clip(0)) / R[KD][i]          # cang gan truc cang sau trong khe giua cac tao
    c = np.empty(len(P) * 4, F4); A = o.data.color_attributes["mon"]; A.data.foreach_get("color", c); c = c.reshape(-1, 4); c[:, 1] = np.maximum(c[:, 1], ss(.86, .52, d)); A.data.foreach_set("color", c.ravel()); o.data.materials.append(mt); return o


def _xen(Q, r):
    """Duong kin 2D tu cat nhau -> do cao z luan phien tren / duoi tai cac cho cat."""
    m = len(Q); A, B = Q, np.roll(Q, -1, 0); d = B - A; K = []
    for i in range(m):
        j = np.arange(i + 2, m if i else m - 1); e = A[j] - A[i]; x = d[i][0] * d[j][:, 1] - d[i][1] * d[j][:, 0]; x = np.where(np.abs(x) < 1e-15, 1e-15, x); t = (e[:, 0] * d[j][:, 1] - e[:, 1] * d[j][:, 0]) / x; u = (e[:, 0] * d[i][1] - e[:, 1] * d[i][0]) / x; k = (t >= 0) & (t < 1) & (u >= 0) & (u < 1); K += [i + a for a in t[k]] + [b + c for b, c in zip(j[k], u[k])]
    K = np.sort(np.array(K)); z = np.where(np.arange(len(K)) % 2, 1., -1.); x = np.arange(m); return np.interp(x, np.r_[K[-1] - m, K, K[0] + m], np.r_[z[-1], z, z[0]]) * r


def nut_thung(ten, c, ngoai, len_=(0, 0, 1), r=.007, co=.036, mat=None, thap=False, **k):
    """Nut thung hinh hoa dan (nut truoc bung trong anh): mot day kin dan luan phien tren / duoi, duong kinh 2 * co. c tam sat mat, ngoai phap tuyen, len_ huong len. Day lung di vao hai ben va hai dau buong chui ra phia duoi: tu ve bang soi_ben cho bat dau tu c.
    Dung:  nut_thung('Nut_high', ROPE[0], (0, -1, 0)); lo = nut_thung('Nut', ROPE[0], (0, -1, 0), thap=True)      (thap ~ 500 tam giac)"""
    c = np.asarray(c, float); n = nm(np.asarray(ngoai, float)); y = nm(np.asarray(len_, float) - n * (n @ np.asarray(len_, float))); x = np.cross(y, n); m = 400; t = np.linspace(0, 6 * np.pi, m, False); R = co - r; g = R * (.60 + .40 * np.cos(4 * t / 3)); Q = np.stack([g * np.cos(t), g * np.sin(t)], 1); z = _mem(_xen(Q, r * 1.0), 60, True); z = z / np.abs(z).max() * r * 1.0; P = c + x * Q[:, :1] + y * Q[:, 1:] + n * (z + r * 1.7)[:, None]; P = np.vstack([P, P[:1]]); return soi_ben(ten, P, r, thap=thap, canh=5, doan=44, mat=mat, kin=True, up=n, **k)


def dau_tua(ten, p, huong, r=.007, dai=.030, mat=None, thap=False, seed=0):
    """Dau day thung xo: mot nut that tron roi chum soi toe ra. p: diem cuoi day, huong: chieu di tiep.   Dung:  dau_tua('Tua_high', ROPE[2], (0, 0, -1), .007)"""
    p = np.asarray(p, float); h = nm(np.asarray(huong, float)); a = nm(np.cross(h, (.3, 1, .2))); b = np.cross(h, a); R = np.random.default_rng(seed)
    if thap: t = np.array([-.5, .1, .8, 1.5, 2.2, 2.2 + dai / r * .55, 2.2 + dai / r]); w = np.array([.95, 1.45, 1.65, 1.15, .95, 1.15, .75]); g = np.linspace(0, 2 * np.pi, 6, False); return vo(ten, p + h * (t * r)[:, None, None] + (a * np.cos(g)[:, None] + b * np.sin(g)[:, None])[None] * (w * r)[:, None, None], None)
    v = np.linspace(0, 2 * np.pi * 1.6, 40); K = p + h * (r * (.75 + .55 * np.sin(v * .62)))[:, None] + (a * np.cos(v)[:, None] + b * np.sin(v)[:, None]) * r * .92; mt = mat or day_thung(); ds = [soi_ben("n", K, r * .72, mat=mt, seed=seed)]
    for i in range(26): g, q = R.uniform(0, 6.28), R.uniform(.1, .8); d = a * math.cos(g) + b * math.sin(g); l = dai * R.uniform(.6, 1.1); C = p + h * (1.4 * r) + d * r * q + np.array([[0, 0, 0], h * l * .5 + d * r * q * .35, h * l + d * r * q * R.uniform(.2, 1.3) + R.normal(size=3) * r * .3]); o = tube("s", spline(C, 14), np.linspace(1.1, .45, 14) * r * .20, 6); bom_uv(o); mon(o, nho=1.2, to=2.); o.data.materials.append(mt); ds.append(o)
    return _ghep(ds, ten)


def quan_da(ten, C, r, rong=.0055, day=None, tu=0., den=1., kieu="day", mat=None, thap=False, canh=10, seed=0):
    """Quan can (chuoi kiem, co tay): 'day' = day da tron quan sat nhau; 'dai' = dai da det rong `rong` de mep len nhau. C (k, 3) truc can, r ban kinh can (so hoac mang), tu / den: khoang 0..1. thap: ong tron canh canh gon theo ban kinh ngoai.   Dung:  quan_da('Can_high', [a, b], .0125, .005, mat=da('DaCan', 'sam'))"""
    D = deu(C, 240); T, N, B = frames(D); L = dai_duong(D); R = lambda x: np.interp(x, np.linspace(0, 1, np.size(r)), np.ravel(np.asarray(r, float))) if np.ndim(r) else np.full(np.shape(x), float(r)); lay = lambda M, x: np.stack([np.interp(x, np.linspace(0, 1, 240), M[:, i]) for i in range(3)], -1); day = day or (rong * .42 if kieu == "day" else .0022)
    if thap: m = max(int((den - tu) * L / .035), 2) + 1; x = np.linspace(tu, den, m); a = np.linspace(0, 2 * np.pi, canh, False); return vo(ten, lay(D, x)[:, None] + (lay(N, x)[:, None] * np.cos(a)[None, :, None] + lay(B, x)[:, None] * np.sin(a)[None, :, None]) * (R(x) + day * .9)[:, None, None], None)
    p = rong * (1.0 if kieu == "day" else .78); vong = max(((den - tu) * L - rong) / p, 1.); m = int(vong * 72); u = np.linspace(0, 1, m); s = tu + (rong * .5 + ((den - tu) * L - rong) * u) / L; f = 2 * np.pi * vong * u; f2 = f + seed; lech = .10 * rong * perlin(np.stack([u * vong * 1.3, 0 * u + seed, 0 * u], -1)); Y = np.stack([u * vong * 2 * np.pi * float(np.mean(r)), 0 * u, 0 * u + seed], -1)
    if kieu == "day": q = 16; g = np.linspace(0, 2 * np.pi, q, False); ax, ra = np.cos(g) * rong * .52, day * (1 + np.sin(g)) * .98
    else: k = np.linspace(-1, 1, 15); ax = np.r_[k, 1, -1] * rong * .5; ra = np.r_[day * (.35 + .8 * (.5 + .5 * k)) * (1 - .35 * np.abs(k) ** 10), -.0006, -.0006]
    x = s[:, None] + (ax[None] + lech[:, None]) / L; d = lay(N, s) * np.cos(f2)[:, None] + lay(B, s) * np.sin(f2)[:, None]; nh = .05 * day * perlin(np.stack([np.repeat(Y[:, :1], len(ax), 1) * 260, ax[None].repeat(m, 0) * 300, 0 * x + seed], -1)) + .10 * day * perlin(np.stack([np.repeat(Y[:, :1], len(ax), 1) * 60, ax[None].repeat(m, 0) * 90, 0 * x + seed + 3], -1)); X = lay(D, x.clip(0, 1)) + d[:, None] * (R(s)[:, None] + ra[None] + nh)[..., None]
    o = vo(ten, X, None); mon(o, nho=2., to=5., them=np.r_[np.tile(np.where(ra < day * .35, .8, 0.), m)] if kieu == "day" else None); o.data.materials.append(mat or da("DaCan", "sam")); return o


# ================================================================== 4. vai rach
def phong2(A, h, w):
    """Phong mang (m, n) len (h, w), noi suy tuyen tinh.   Dung:  phong2(A, 1024, 1024)"""
    m, n = A.shape; y, x = np.linspace(0, m - 1, h), np.linspace(0, n - 1, w); i, j = np.minimum(y.astype(int), m - 2), np.minimum(x.astype(int), n - 2); a, b = (y - i)[:, None], (x - j)[None]; return (A[i][:, j] * (1 - b) + A[i][:, j + 1] * b) * (1 - a) + (A[i + 1][:, j] * (1 - b) + A[i + 1][:, j + 1] * b) * a


def _tb(a, k): return np.convolve(np.pad(a, k, mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "valid")


def _rang(x, k, sau, r, mu=.62):
    """Duong rang cua 1D: 0 o mui nhon, sau dan o day khe (khe tron, mui nhon)."""
    d = r.uniform(.45, 1.7, k + 2); d = np.cumsum(d); d = x[0] + (d - d[0]) / (d[-1] - d[0]) * (x[-1] - x[0]) * 1.02; i = np.clip(np.searchsorted(d, x) - 1, 0, k); q = (x - d[i]) / (d[i + 1] - d[i]); w = (d[i + 1] - d[i]) / (d[-1] - d[0]) * (k + 1); lech = r.uniform(.55, 1.8, k + 2)[i]; s = sau * r.uniform(.45, 1.25, k + 2)[i] * w ** .5; return s * np.sin(np.pi * np.clip(q, 0, 1) ** lech) ** mu


def _noi(M):
    """Giu phan vai dinh lien voi mep tren, bo manh vun bay lo lung."""
    h, w = M.shape; G = np.zeros_like(M); G[:5] = M[:5]
    def hang(y, y0): m = M[y]; l = np.cumsum(m & ~np.r_[False, m[:-1]]) * m; k = np.bincount(l, weights=(G[y0] | G[y]) & m, minlength=1) > 0; k[0] = False; G[y] = k[l]
    for _ in range(3):
        for y in range(1, h): hang(y, y - 1)
        for y in range(h - 2, -1, -1): hang(y, y + 1)
    return G


def rach(w, h, W, H, seed=0, lai=6, dai=.16, khe=.30, so_khe=None, ben=.015, lo=8, lo_r=(.003, .010), nghieng=.14, tua=.008, thu=.55):
    """Mat na vai rach (rong W x cao H met, w x h px, hang 0 = mep TREN) -> (A alpha 0..1, D khoang cach toi mep rach met, goc khoang cach toi lo thung).
    lai: so luoi lon o gau; dai: khe sau nhat giua hai luoi (met); khe, so_khe: duong rach doc sau (ti le chieu cao) va so duong; ben: xo rach hai mep ben (met); lo, lo_r: so lo thung va ban kinh (met), tap trung gan gau; nghieng: luoi cong; tua: soi tua thua ra (met); thu: cac luoi dai ngan khac nhau.
    Dung:  A, D, _ = rach(1024, 1024, .9, 1.2, seed=3, lai=7, dai=.2)      ghep_alpha('choang', A, D)"""
    r = np.random.default_rng(seed); U = r.uniform; sx, sy = w / W, h / H; k_ = [seed * 100]
    def n(lx, ly, p=1.2): k_[0] += 1; return nhieu2(h, w, max(lx * sx, .6), max(ly * sy, .6), k_[0], p)
    y, x = np.mgrid[0:h, 0:w].astype(F4); x = (x + .5) / sx; y = (y + .5) / sy; v = y / H; lon, vua, nho = n(.09, .13), n(.016, .022), n(.0035, .0045, 1.)
    xt = np.linspace(-.4 * W, 1.4 * W, 6000); kk = lambda q: max(int(q * 1.8), 2); tip = np.interp(xt, np.linspace(xt[0], xt[-1], kk(lai) + 1), U(0, dai * thu, kk(lai) + 1)); z = tip + _rang(xt, kk(lai), dai, r) + _rang(xt, kk(lai * 3), dai * .30, r) + _rang(xt, kk(lai * 9), dai * .08, r); z -= z[(xt > 0) & (xt < W)].min()
    y0 = H - dai * 1.6; lech = nghieng * np.maximum(y - y0, 0) ** 2 / (dai * 1.6) * np.sin(x / W * 5.1 + seed) + .05 * W / max(lai, 1) * lon * ss(H - dai * 2.5, H, y); xs = x + lech; g = np.gradient(z, xt); D = (H - np.interp(xs, xt, z) - y) / np.sqrt(1 + (.75 * np.interp(xs, xt, _tb(np.abs(g), 25))) ** 2)
    for _ in range(so_khe if so_khe is not None else max(int(lai * .5), 1)): a, b = U(.06, .94) * W, H - dai * .5 - U(.2, 1) * khe * H; t = np.clip((y - b) / (H - b), 0, 1); D = np.minimum(D, np.hypot(xs - a - .02 * lon * t, np.maximum(b - y, 0)) - U(.002, .008) * (W / lai / .15) ** .5 * t ** .7 * 1.6)
    if ben: yt = np.linspace(0, H, 3000); L_, R_ = (_rang(yt, max(int(H / .10), 2), ben, r, .8) + _rang(yt, max(int(H / .025), 3), ben * .25, r) + ben * .5 for _ in "ab"); e = ss(.03, .30, v); D = np.minimum(D, np.minimum(x - np.interp(y, yt, L_) * e, W - x - np.interp(y, yt, R_) * e) + .002 * (1 - e))
    goc = np.full((h, w), 9., F4)
    for _ in range(lo):
        cx, cy = U(.07, .93) * W, H - dai * .6 - U(0, 1) ** 1.8 * .45 * H; a = lo_r[0] + (lo_r[1] - lo_r[0]) * U(0, 1) ** 1.7; b = a * U(1.1, 2.4); xi = U(-.35, .35); m = 2 * b + .02; j0, j1, i0, i1 = [int(np.clip(q, 0, l)) for q, l in (((cy - m) * sy, h), ((cy + m) * sy, h), ((cx - m) * sx, w), ((cx + m) * sx, w))]
        if j1 - j0 < 2 or i1 - i0 < 2: continue
        s = (slice(j0, j1), slice(i0, i1)); q = np.hypot((x[s] - cx + (y[s] - cy) * xi) / a, (y[s] - cy) / b); goc[s] = np.minimum(goc[s], (q - 1) * a + vua[s] * a * .22 + nho[s] * .0006 + .3 * a * np.sin(3 * np.arctan2(y[s] - cy, x[s] - cx) + cx * 90) * .5)
    D = np.minimum(D, goc); D = D + (vua * .0013 + nho * .0008) * ss(.0, .10, v); px = 1 / min(sx, sy); s1, s2 = n(.0008, .035, 1.), n(.035, .0008, 1.); tu = np.where(s1 > 1.3, tua * .5, 0) + np.where(s1 > 2.0, tua * .5, 0); tu = np.maximum(tu, np.where((s2 > 1.6) & (goc < .004), tua * .5, 0)); A = np.maximum(np.clip(D / px + .5, 0, 1), np.clip((D + tu) / px, 0, 1) * .85 * ss(.02, .1, v))
    mep = np.minimum(np.minimum(x * sx, w - x * sx), h - y * sy) > 1.5; A = A * mep; return np.where((A > .4) & ~_noi(A > .4), 0, A).astype(F4), D.astype(F4), goc


CHOANG = ("#978C77", "#5A5141", "#B9AE98"); CHOANG_TRONG = ("#5E5545", "#2E281F", "#857A67"); XANH = ("#314655", "#18232B", "#5E727D"); NAU_GAU = "#5F5546"          # bo ba mau (nen, ranh, song) cho vai_rach


def ve_tam_vai(w, h, W, H, seed=0, mau=CHOANG, gau=(.45, NAU_GAU), ban=.4, bui=.6, det=.0022, gap=None, lo_kim=True, **k):
    """Ve tranh mot tam vai rach -> BC (h, w, 4), N, ORM, hang 0 = mep tren. mau: (nen, ranh toi, song sang); gau: (bat dau tu ti le v nay, mau ngam nau o gau) hoac None; ban: vet ban, bui: bac o song nep; det: co soi (met); gap: mang do cao nep; **k: tham so cua rach().   Dung:  BC, N, ORM = ve_tam_vai(1024, 1024, .9, 1.2, seed=3, lai=7, dai=.2)"""
    A, D, goc = rach(w, h, W, H, seed, **k); sx, sy = w / W, h / H; k_ = [seed * 100 + 50]
    def n(lx, ly, p=1.2): k_[0] += 1; return nhieu2(h, w, max(lx * sx, .6), max(ly * sy, .6), k_[0], p)
    y, x = np.mgrid[0:h, 0:w].astype(F4); x = (x + .5) / sx; y = (y + .5) / sy; v = y / H; lon, vua, nho = n(.09, .13), n(.014, .020), n(.003, .004, 1.)
    tx, ty = max(det * sx, 3.2), max(det * sy, 3.2); wx, wy = x * sx + 1.2 * n(.05, .05), y * sy + 1.2 * n(.06, .03); a, b = np.sin(wx * np.pi / tx), np.sin(wy * np.pi / ty); o = np.sign(np.sin(wx * np.pi / tx * .5 + .01) * np.sin(wy * np.pi / ty * .5 + .01)); we = np.where(o > 0, np.abs(a) ** .6 * (.70 + .30 * np.abs(b)), np.abs(b) ** .6 * (.70 + .30 * np.abs(a))) * (1 + .10 * n(.0012, .03, 1.)) * (1 - .30 * ss(.4, 1.5, vua))
    G = phong2(gap, h, w) if gap is not None else n(.04, .30, 1.6) * .6; nh1, nh2 = n(.018, .13, 1.5), n(.013, .018); gan = np.exp(-(n(.028, .07, 1.6) / .12) ** 2); Hh = we * tx / sx * .12 + nh1 * .0013 + nh2 * .0005 - gan * .0006 + ss(0, .002, D) * ss(.006, .002, D) * .0006
    nen, toi, sang = map(hx, mau); to = (h, w, 1); C = np.tile(nen, to); C = _ts(C, toi, ss(.20, -1.4, G + .20 * n(.08, .20) + .07 * nh1) * .88); C = _ts(C, sang, ss(.10, 1.2, G + .35 * n(.05, .20) + .10 * nh1) * .75 * bui)
    if gau: do = ss(gau[0], 1.02, v + .13 * n(.05, .16) + .05 * vua); C = _ts(C, C * hx(gau[1]) * 1.95, do * .75); C = _ts(C, hx(gau[1]), do ** 1.6 * .42); C = _ts(C, hx(gau[1]) * .70, ss(.84, 1.08, v + .04 * vua + .06 * lon + .02 * n(.006, .05)) * .50)
    st = n(.05, .09, 1.5) + .18 * vua; C = _ts(C, C * .72, ss(.9, 1.5, st) * .75 * ban); C = _ts(C, C * .68, np.exp(-((st - .92) / .05) ** 2) * .45 * ban)
    C = C * (1 + .018 * n(.0028, .12, 1.))[..., None].clip(.6, 1.5) * (1 + .024 * n(.0014, .022, 1.))[..., None] * (.88 + .16 * we)[..., None]; vm = ss(.0024, .0004, np.abs(D - .0008)); C = _ts(C, C * 1.30 + .04, vm * .22 * (nho > -.7)); C = C * (1 - .40 * ss(.018, .002, D) * (1 - vm))[..., None]
    gx = (np.roll(Hh, -1, 1) - np.roll(Hh, 1, 1)) * .5 * sx; gy = (np.roll(Hh, 1, 0) - np.roll(Hh, -1, 0)) * .5 * sy; N = nm(np.stack([-gx.clip(-1.5, 1.5) * .8, -gy.clip(-1.5, 1.5) * .8, np.ones_like(gx)], -1)); ao = np.clip(.82 + .20 * G.clip(-1.6, 1) - .10 * gan, .30, 1) * (.88 + .12 * we); ro = np.clip(.90 + .03 * vua, .5, 1)
    return np.concatenate([C.clip(0, 1), A[..., None]], -1).astype(F4), (N * .5 + .5).astype(F4), np.stack([ao, ro, 0 * ro], -1).astype(F4)


def it_bong(m, k=.25):
    """Giam phan chieu (Specular) cho vai: soi toi khong bi xam.   Dung:  it_bong(vai_xanh())"""
    next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Specular IOR Level"].default_value = k; return m


class TamVai:
    """Tam tranh dung chung cho nhieu manh vai cua mot vat lieu MB_<ten> (tex/<ten>_BC co alpha, _N, _ORM).
    t = TamVai('choang_vai', 2048); a = vai_rach('Choang', X, t, o=(0, 0, .75, 1)); b = vai_rach('Khan', Y, t, o=(.75, 0, .25, 1), mau=XANH); t.xong()"""
    def __init__(s, ten, size=2048): s.ten, s.S, s.vat = ten, size, []; s.B = np.zeros((size, size, 4), F4); s.N = np.zeros((size, size, 3), F4); s.N[:] = (.5, .5, 1); s.R = np.zeros((size, size, 3), F4); s.R[:] = (1, .9, 0)

    def o_px(s, o): return [int(round(k * s.S)) for k in o]

    def dat(s, o, m):
        x, y, w, h = s.o_px(o)
        for A, a in zip((s.B, s.N, s.R), m): A[y:y + h, x:x + w] = a[::-1]

    def xong(s):
        """Ghi anh, gan vat lieu cho moi manh. Tra ve danh sach vat."""
        m = s.B[..., 3] > .02; s.B[~m, :3] = s.B[m][:, :3].mean(0) if m.any() else .2; array_png(s.ten + "_BC", s.B); array_png(s.ten + "_N", s.N, True); array_png(s.ten + "_ORM", s.R, True); mt = it_bong(game_material(s.ten, True, True))
        for o in s.vat: o.data.materials.clear(); o.data.materials.append(mt)
        s.B = s.N = s.R = None; print("VAI", s.ten, s.S, [(o.name, tris(o)) for o in s.vat], "%.0fs" % (time.time() - T0)); return s.vat


def luoi_nep(X, nep=7, sau=.022, sau_tren=.35, vong=0., luoi_=.025, ngoai=None, seed=1, lech=.35):
    """Mat vai co nep gap that tu duong dan / luoi X -> (P (m, n, 3), N, u, v, W, H, ham nep). Dung rieng khi muon tu lam ban cao roi nuong: grid('high', P) voi luoi_=.003, grid('low', P) voi luoi_=.03 cung seed.   X: xem vai_rach()   Dung:  P, N, u, v, W, H, _ = luoi_nep([CAPE[k] for k in 'abcde'], 7, .03, ngoai=(0, 1, 0))"""
    X = np.stack([deu(c, 48) for c in X], 1) if isinstance(X, (list, tuple)) else np.stack([deu(c, 48) for c in np.moveaxis(np.asarray(X, float), 1, 0)], 1); H = float(np.mean([dai_duong(X[:, j]) for j in range(X.shape[1])])); W = float(np.mean([dai_duong(deu(X[i], 40)) for i in range(0, 48, 6)])); m, n = max(int(round(H / luoi_)) + 1, 4), max(int(round(W / luoi_)) + 1, 3)
    P = np.stack([deu(r, n) for r in X]); P = np.stack([deu(P[:, j], m) for j in range(n)], 1); N = nm(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0)))
    if ngoai is not None and (N.reshape(-1, 3) @ np.asarray(ngoai, float)).sum() < 0: N = -N
    v, u = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij"); T = nm(np.gradient(P, axis=1)); fn = lambda a, b: nep_vai(a, b, nep, vong, seed); h, s = fn(u, v); sau_ = min(sau, .55 * W / max(nep, 1)); A = sau_ * (sau_tren + (1 - sau_tren) * v ** .8); return P + N * (h * A)[..., None] + T * (s * A * lech)[..., None], N, u, v, W, H, fn


def vai_rach(ten, X, tam, o=(0, 0, 1, 1), nep=7, sau=.022, sau_tren=.35, vong=0., luoi_=.03, cuon=.02, ngoai=None, xuong=None, neo=None, lot=0., o_lot=None, mau_lot=CHOANG_TRONG, seed=1, lech=.35, size=2048, **ve):
    """Tam vai rach that: nep gap bang luoi, luoi rach dai ngan khac nhau, lo thung vien xo (alpha), hai mat, tranh ve san (khong can nuong). Tra ve vat.
    X: danh sach duong dan tu mep tren xuong gau, moi duong (k, 3), xep tu mep nay sang mep kia; hoac luoi (m, n, 3) hang 0 = mep tren.   tam: TamVai dung chung (nho goi tam.xong() cuoi cung) hoac ten tranh 'choang_vai' (tu ghi luon, co size px). o: o tranh (x, y, rong, cao) 0..1.
    nep: so nep doc; sau: do sau nep (met); sau_tren: ti le do sau o mep tren; vong 0..1: nep vong chu U ru giua hai vai; luoi_: canh o luoi (tam giac = 2 * W * H / luoi_^2); cuon: ngon luoi quan ra vao (met); ngoai: vec phia mat ngoai.
    xuong: ten xuong; hoac danh sach chuoi xuong, moi duong dan mot chuoi; hoac danh sach ten cho skin(). neo: (xuong, ti_le) phan mep tren gan cung vao xuong do.
    lot > 0: them lop trong cach vao lot met (gap doi tam giac); o_lot: o tranh rieng cho lop trong, to toi hon theo mau_lot (mat trong ao choang trong anh sam hon mat ngoai). **ve: lai, dai, khe, so_khe, ben, lo, lo_r, tua, thu, mau, gau, ban, bui, det cua rach() / ve_tam_vai().   Vai lanh: dai=.01, lo=0, so_khe=0, ben=0.
    Dung:  vai_rach('Choang', [CAPE[k] for k in 'abcde'], 'choang_vai', nep=7, sau=.03, ngoai=(0, 1, 0), lai=8, dai=.16, lo=12, xuong=[['cape_%s_%02d' % (k, i) for i in (1, 2, 3, 4)] for k in 'abcde'], neo=('spine_05', .06))"""
    P, N, u, v, W, H, fn = luoi_nep(X, nep, sau, sau_tren, vong, luoi_, ngoai, seed, lech); m, n = u.shape; t = TamVai(tam, size) if isinstance(tam, str) else tam; px = t.o_px(o); b, a = np.meshgrid(np.linspace(0, 1, 160), np.linspace(0, 1, 160), indexing="ij"); ve = dict(ve); dai = ve.get("dai", .16); lai = ve.get("lai", 6); G = fn(a, b)[0].clip(-1.6, 1.4)
    M = ve_tam_vai(px[2], px[3], W, H, seed, gap=G, **ve); t.dat(o, M); pl = px
    if lot and o_lot: pl = t.o_px(o_lot); t.dat(o_lot, ve_tam_vai(pl[2], pl[3], W, H, seed, gap=-G, **{**ve, "mau": mau_lot}))
    k = ss(1 - min(dai * 1.5 / H, .9), 1.02, v); z = lambda f, s: perlin(np.stack([u * f, v * .8, np.full_like(u, s + seed)], -1), seed + 31); T = nm(np.gradient(P, axis=1)); P = P + N * (cuon * k ** 1.4 * (z(lai * 1.1, .3) * 1.5 + .7 * z(lai * 2.6, 5.1)))[..., None] + T * (cuon * .7 * k ** 1.4 * z(lai * .9, 9.7))[..., None]
    A = M[0][..., 3]; hi, wi = np.linspace(0, px[3], m).astype(int), np.linspace(0, px[2], n).astype(int); co = np.maximum.reduceat(np.maximum.reduceat(A, hi[:-1], 0), wi[:-1], 1) > .25; i, j = np.nonzero(co); q = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], 1); e = np.cross(P[0, 1] - P[0, 0], P[1, 0] - P[0, 0]) @ N[0, 0]; q = q if e > 0 else q[:, ::-1]; V = P.reshape(-1, 3); uv = lambda p: np.stack([p[0] + 2.5 + (p[2] - 5) * u.ravel(), p[1] + p[3] - 2.5 - (p[3] - 5) * v.ravel()], 1) / t.S
    us, k = np.unique(q, return_inverse=True); q = k.reshape(q.shape); V, U1, U2, uu, vv = V[us], uv(px)[us], uv(pl)[us], u.ravel()[us], v.ravel()[us]
    if lot: V = np.vstack([V, V - N.reshape(-1, 3)[us] * lot]); q = np.vstack([q, q[:, ::-1] + len(us)]); U1, uu, vv = np.vstack([U1, U2]), np.r_[uu, uu], np.r_[vv, vv]
    ob = luoi(ten, V, q, None, uv=U1[q.ravel()]); t.vat.append(ob)
    if xuong is None: pass
    elif isinstance(xuong, str): rigid(ob, xuong)
    elif isinstance(xuong[0], str): skin(ob, list(xuong))
    else: xuong_vai(ob, uu, vv, X, xuong, neo)
    if isinstance(tam, str): t.xong()
    return ob


def xuong_vai(ob, u, v, X, chuoi, neo=None):
    """Trong so muot theo (u, v) 0..1 cua tam vai: chuoi[i] = ten cac xuong cua duong dan thu i (X cung thu tu). neo = (xuong, ti le tren gan cung).   Dung:  xuong_vai(lo, u, v, [CAPE[k] for k in 'abcde'], [['cape_%s_%02d' % (k, i) for i in (1, 2, 3, 4)] for k in 'abcde'], ('spine_05', .06))"""
    X = [np.asarray(c, float) for c in X] if isinstance(X, (list, tuple)) else [np.asarray(X)[:, j] for j in np.linspace(0, np.asarray(X).shape[1] - 1, len(chuoi)).astype(int)]; mid = np.stack([deu(c, 9)[4] for c in X]); uc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(mid, axis=0), axis=1))]; uc /= uc[-1]; ten, W = [], []; f = np.interp(u, uc, np.arange(len(uc)))
    for c, ch in enumerate(chuoi):
        L = np.array([np.linalg.norm(BONE[b][1] - BONE[b][0]) for b in ch]); s = np.r_[0, np.cumsum(L)] / L.sum(); g = np.interp(v, (s[1:] + s[:-1]) / 2, np.arange(len(ch))) if len(ch) > 1 else 0 * v; wc = np.clip(1 - np.abs(f - c), 0, 1)
        for i, b in enumerate(ch): ten.append(b); W.append(wc * np.clip(1 - np.abs(g - i), 0, 1))
    if neo: k = ss(neo[1], neo[1] * .3, v); W = [w * (1 - k) for w in W]; ten.append(neo[0]); W.append(k)
    t_ = list(dict.fromkeys(ten)); W = np.stack([sum(w for n, w in zip(ten, W) if n == a) for a in t_], 1); np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); W[W < .02] = 0; W /= W.sum(1, keepdims=True); return set_weights(ob, t_, W)


def ghep_alpha(ten, A, D=None, o=(0, 0, 1, 1)):
    """Cat rach cho vai DA NUONG: dan alpha A (tu rach(), hang 0 = mep tren, tuong ung dinh o tranh) vao tex/<ten>_BC.png trong o tranh o (x, y, rong, cao); D: lam sang mep xo va toi sat mep. UV cua ban thap phai la o vuong thang (u ngang, v nguoc tu tren xuong) trong o do. bake(..., alpha=True, two_sided=True) truoc, roi goi ham nay.
    Dung:  ghep_alpha('choang', *rach(1536, 2048, W, H, seed=3)[:2], o=(0, 0, .75, 1))"""
    p = os.path.join(TEX, ten + "_BC.png"); i = bpy.data.images.load(p, check_existing=False); B = pixels(i).copy(); bpy.data.images.remove(i); S = B.shape[0]; x, y, w, h = (int(round(k * S)) for k in o); a = phong2(A, h, w)[::-1]
    if D is not None: d = phong2(D, h, w)[::-1]; vm = ss(.0024, .0004, np.abs(d - .0008)); c = B[y:y + h, x:x + w, :3]; c = c * (1 - .35 * ss(.016, .002, d) * (1 - vm))[..., None]; B[y:y + h, x:x + w, :3] = _ts(c, c * 1.25 + .05, vm * .8)
    B[y:y + h, x:x + w, 3] = a; B[-1, :, 3] = B[0, :, 3] = 0; array_png(ten + "_BC", B); [j.reload() for j in bpy.data.images if j.filepath and os.path.basename(j.filepath) == ten + "_BC.png"]
