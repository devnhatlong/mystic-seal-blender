"""Vu khi cua samurai: katana (SM_KATANA, sword_r), vo kiem (SAM_saya, scabbard), khien go tron (SM_KHIEN_TRON, shield_l). Mot bo anh tex/vu_khi_*.
Moi mon dung va nuong o HE TRUC RIENG roi moi dat vao the goc bang KH[...]:
  kiem   z doc can -> mui, x = phia LUOI BEN (KATANA['canh']), y = mat ben (KIEM['mat']); goc = KIEM['tam'] (giua long ban tay)
  vo     z tu mieng -> mui, x = phia luoi ben khi tra kiem (ngua len troi), y = mat ngoai (xa nguoi); goc = mieng vo
  khien  z = KHIEN['u'], -y = mat ngoai (KHIEN['n']), goc = dinh vom mat truoc = KHIEN['c']
Tham so:  (khong co) nuong 2048 va luu ban that | --co=1024 | --cao (chi chup ban cao, khong nuong) | --thap (chup ban thap xam) | --mon=kiem,vo,khien | --xep (chi dem tam giac, xep UV) | --chi=khien (chi nuong lai mon nay roi dan vao bo anh va cach xep UV da luu: cac mon khac giu nguyen tung diem anh, tung dinh; them --thu: chi ghi anh thu vao anh/) | --xem (chup ban da luu) | --anh=ten,... (chon anh, xem chup()) | --do (do khe ho voi nguoi o moi tu the) | --sua (kem --xem / --do: thu so tu the de nghi trong sua_the(), chi trong bo nho)"""
import sys; from om_nguoi import *; from vat_lieu import *; import vat_lieu as VL, om_nguoi as ON, bo_dung as BD
from mathutils.geometry import delaunay_2d_cdt
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
lay = lambda k, d: next((a.split("=")[1].split(",") for a in AR if a.startswith("--" + k + "=")), d)
CHI = lay("chi", [None])[0]; MON = [CHI] if CHI else lay("mon", ["kiem", "vo", "khien"]); CHUP = lay("anh", None); PI = np.pi
H_, C_ = VL._nh, VL._cg


# ================================================================== he truc rieng
def he(x, z, o): z = don(z); x = np.asarray(x, float); x = don(x - z * (x @ z)); return np.stack([x, np.cross(z, x), z], 1), np.asarray(o, float)
SY = SAM["saya"]; LV = SY["dai"]
KH = dict(kiem=he(KATANA["canh"], KIEM["huong"], KIEM["tam"]), vo=he((0, 0, 1), SY["huong"], SY["mieng"]), khien=he(-cheo(KHIEN["n"], KHIEN["u"]), KHIEN["u"], KHIEN["c"]))
XUONG = dict(kiem="sword_r", khien="shield_l", vo="scabbard"); MO = {v: k for k, v in XUONG.items()}; TEN = dict(kiem="SM_KATANA", khien="SM_KHIEN_TRON", vo="SAM_saya")
def mt(k): M, o = KH[k]; m = Matrix(M.tolist()).to_4x4(); m.translation = Vector(o); return m
rieng = lambda k, p: KH[k][0].T @ (np.asarray(p, float) - KH[k][1]); huong_rieng = lambda k, v: KH[k][0].T @ np.asarray(v, float)
G = []
def huong_ngoai(o):
    """Moi manh kin trong vat phai quay mat RA NGOAI (the tich co dau > 0): manh nao nguoc thi lat. Blender khong an mat sau nen nhin anh khong thay loi nay, nhung anh normal nuong ra z = -1 va Unreal se thay thung."""
    if o.name.startswith("long_"): return o          # long mieng vo: mat trong, co y quay vao
    me = o.data; me.calc_loop_triangles(); m = len(me.loop_triangles); t, pg = np.empty(m * 3, np.int32), np.empty(m, np.int32); me.loop_triangles.foreach_get("vertices", t); me.loop_triangles.foreach_get("polygon_index", pg); t = t.reshape(-1, 3); P = verts(o).astype(float); _, lb = np.unique(np.round(P, 7), axis=0, return_inverse=True); lb = lb.ravel(); k = lb.max() + 1; T = lb[t]; lab = np.arange(k); A, B = np.r_[T[:, 0], T[:, 1]], np.r_[T[:, 1], T[:, 2]]
    while True:
        a, b = lab[A], lab[B]; q = np.minimum(a, b); c = lab.copy(); np.minimum.at(c, a, q); np.minimum.at(c, b, q); c = c[c]; c = c[c]
        if (c == lab).all(): break
        lab = c
    w = lab[T[:, 0]]; u, w = np.unique(w, return_inverse=True); X = P[t]; c = np.stack([np.bincount(w, X.mean(1)[:, i]) for i in range(3)], 1) / np.bincount(w)[:, None]; X = X - c[w][:, None]; n = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0]); vol = np.bincount(w, (X[:, 0] * n).sum(1)); ar = np.bincount(w, np.linalg.norm(n, axis=1)); ho = np.linalg.norm(np.stack([np.bincount(w, n[:, i]) for i in range(3)], 1), axis=1) / ar; sai = (vol < 0) & (ho < .25); x = ho >= .25
    if sai.any():
        if sai.all(): me.flip_normals()
        else:
            f = np.unique(pg[sai[w]]); bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); bmesh.ops.reverse_faces(bm, faces=[bm.faces[i] for i in f]); bm.to_mesh(me); bm.free()
        me.update()
    if sai.any() or x.any(): print("   chieu mat %-12s %d manh, lat %d, ho %d" % (o.name, len(u), sai.sum(), x.sum()))
    return o
def nhom(mon_, lo, hi, k=1.): G.append(dict(mon=mon_, lo=[huong_ngoai(o) for o in lo], hi=[huong_ngoai(o) for o in hi], k=k))


# ================================================================== luoi phu tro
def sac(o, goc=45): o.data.set_sharp_from_angle(angle=math.radians(goc)); return o
def oval(a, b, n, e=2., a0=0.): t = np.linspace(0, 2 * PI, n, False) + a0; c, s = np.cos(t), np.sin(t); return np.stack([a * np.sign(c) * np.abs(c) ** (2 / e), b * np.sign(s) * np.abs(s) ** (2 / e)], 1)


def han(ten, manh, mat=None, goc=45, tam=None):
    """Han nhieu manh luoi (X (m, n, 3), U (m, n, 2)) hoac (V (k, 3), F (t, 3), U (k, 2)) thanh mot vat tam giac: dinh trung nhau thi gop, moi manh giu dao UV rieng. Moi manh phai tu quay mat ra ngoai."""
    V, F, U, k = [], [], [], 0
    for q in manh:
        if len(q) == 2: X, u = q; m, n = X.shape[:2]; f, _, _ = VL._o(m, n); f = np.vstack([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]); X, u = X.reshape(-1, 3), u.reshape(-1, 2)
        else: X, f, u = q
        V.append(X); F.append(np.asarray(f) + k); U.append(np.asarray(u)[np.asarray(f)]); k += len(X)
    V, F, U = np.vstack(V), np.vstack(F), np.vstack(U); _, i, j = np.unique(np.round(V, 6), axis=0, return_index=True, return_inverse=True); j = j.ravel(); F = j[F]; ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); o = luoi(ten, V[i], F[ok], mat, uv=U[ok].reshape(-1, 2)); return sac(o, goc) if goc else o


def chem(Q, nhat, rong):
    """Vet chem / xuoc THANG: nhat = [(dau, cuoi, he so sau)] trong cung he toa do voi Q. Tra ve h (-1 day vet .. +.2 mep day nhe), sang 0..1."""
    h, g = np.zeros(len(Q)), np.zeros(len(Q))
    for a, b, k in nhat: a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = np.linalg.norm(d); d = d / L; v = Q - a; x = v @ d; f = np.clip(np.sin(PI * np.clip(x / L, 0, 1) ** .7), 0, 1) ** .6; u = np.linalg.norm(v - x[:, None] * d, axis=1) / (rong * (.25 + .75 * f) * (1 + .22 * fbm(Q, 70, 3, seed=5))); h = np.where(u < 1, np.minimum(h, -(1 - u) * f * k), np.maximum(h, .18 * f * k * np.exp(-((u - 1.3) / .3) ** 2) * (h >= 0))); g = np.maximum(g, f * k * ss(1.1, .3, u))
    return h, g


def dai_uv(X, kin=True):
    """UV theo met cho luoi X (m, n, 3): (doc, ngang)."""
    d = lambda A, t: np.concatenate([np.zeros_like(A[:1] if t == 0 else A[:, :1])[..., 0], np.cumsum(np.linalg.norm(np.diff(A, axis=t), axis=-1), t)], t); return np.stack([d(X, 0).mean(1)[:, None].repeat(X.shape[1], 1), d(X, 1).mean(0)[None].repeat(X.shape[0], 0)], 2)


def khep(X): return np.concatenate([X, X[:, :1]], 1)
def lat(X, tam):
    """Dao chieu cot neu mat cua luoi X dang quay ve phia `tam`."""
    N = np.cross(X[:-1, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, :-1]); c = X[:-1, :-1] - np.asarray(tam, float); return X if (N * c).sum() > 0 else X[:, ::-1]


def tam_lo(ten, vien, lo, day, buoc=None, hang=2, truc=(0, 1, 2), thap=False, mat=None):
    """Tam phang co lo thung: vien (k, 2) duong bao, lo = danh sach duong kin. day(P2, d) -> nua be day (d: khoang cach toi mep gan nhat). buoc: co o luoi ben trong (None = chi cac dinh tren vien). truc: (u, v, w) cua tam nam o truc nao. """
    R = [np.asarray(vien, float)] + [np.asarray(q, float) for q in lo]; V2 = np.vstack(R); E, k = [], 0
    for r in R: n = len(r); E += [(k + i, k + (i + 1) % n) for i in range(n)]; k += n
    if buoc:
        a, b = V2.min(0), V2.max(0); x = np.arange(a[0], b[0], buoc); y = np.arange(a[1], b[1], buoc * .866); X, Y = np.meshgrid(x, y); X[1::2] += buoc / 2; Q = np.stack([X.ravel(), Y.ravel()], 1); d, _ = bien(Q, R[0]); ok = d > buoc * .6
        for r in R[1:]: dd, _ = bien(Q, r); ok &= dd < -buoc * .6
        V2 = np.vstack([V2, Q[ok]])
    v, _, f, ov, _, _ = delaunay_2d_cdt([Vector(p * 100) for p in V2], E, [], 0, 1e-7); v = np.array([V2[o[0]] if o else np.array(p) / 100 for p, o in zip(v, ov)]); f = np.array([list(t) for t in f]); c = v[f].mean(1); ok = bien(c, R[0])[0] > 0
    for r in R[1:]: ok &= bien(c, r)[0] < 0
    f = f[ok]; d = np.min([np.abs(bien(v, r)[0]) for r in R], 0) if not thap else np.zeros(len(v)); d[np.array([bool(o) and o[0] < k for o in ov])] = 0; h = day(v, d)
    e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]; w = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; f = np.where(w[:, None] > 0, f, f[:, ::-1]); ba = lambda p, z: np.column_stack([p, np.broadcast_to(z, len(p))])[:, np.argsort(truc)]; cham = np.linalg.det(np.eye(3)[:, np.argsort(truc)]) > 0
    lon = float(np.ptp(R[0][:, 0])) * 1.1; M = [(ba(v, h), f if cham else f[:, ::-1], v), (ba(v, -h), f[:, ::-1] if cham else f, v * (-1, 1) + (2.2 * lon, 0))]; y0 = R[0][:, 1].min() - .004
    for i, r in enumerate(R):
        r = np.vstack([r, r[:1]]); hh = day(r, np.zeros(len(r))); s = np.linspace(1, -1, hang); X = np.stack([ba(r, hh * t) for t in s]); ar = np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1]); dao = ((ar > 0) == (i == 0)) == cham; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]; U = np.stack([L[None].repeat(hang, 0), (y0 - hh * (1 - s[:, None]))], 2); y0 -= 2 * hh.max() + .003; X, U = (X[:, ::-1], U[:, ::-1]) if dao else (X, U); M.append((X, U))
    return han(ten, M, mat, goc=50 if thap else None)


# ================================================================== vat lieu
def kim(ten, bo, nham=(.38, .60), kl=1., vang=("#4B3A20", "#8C7142", "#C7AC74"), gi=.15, xuoc=.4, k=.3, ban=.25):
    """Kim loai phu gi den (sat den, dong den) co cho ma vang: thuoc tinh vang_ 0..1 = lop vang da mon. bo = (toi, vua, sang)."""
    n = Nut(ten); c, q = VL._ct(n); lon, vua, nho, min_ = n.noise(14, 5, .6, .5), n.noise(60, 6, .64, .4), n.noise(240, 5, .66), n.noise(900, 3, .6); x = H_(n, n.math("MAXIMUM", VL._xuoc(n, 2.), VL._xuoc(n, 4.)), xuoc); a, b, e = (srgb(h) for h in bo); va, vb, ve = (srgb(h) for h in vang); V_ = n.attr("vang_")
    m = n.mix(a, b, n.ramp(n.mix(n.mix(lon, vua, .5), nho, .3), (.32, 0), (.66, 1))); m = n.mix(m, e, H_(n, n.math("MAXIMUM", c, x), n.ramp(vua, (.3, .35), (.6, .95)))); gs = H_(n, n.ramp(C_(n, n.noise(26, 7, .72, .8), n.math("SUBTRACT", H_(n, n.attr("gi_"), .35), .30 - .30 * gi)), (.42, 0), (.58, 1)), .75); m = n.mix(m, n.mix(srgb("#5A3423"), srgb("#2C1B14"), nho), gs)
    g = n.mix(va, vb, n.ramp(n.mix(vua, nho, .4), (.30, 0), (.55, 1))); g = n.mix(g, ve, n.ramp(c, (.1, 0), (.7, 1))); mon_ = n.ramp(C_(n, n.mix(vua, nho, .45), H_(n, c, .16)), (.56, 1), (.66, .15)); vv = n.ramp(C_(n, V_, n.math("SUBTRACT", mon_, 1.)), (.20, 0), (.45, 1)); m = n.mix(m, g, vv); m = n.mix(m, srgb("#0C0908"), H_(n, q, .85))
    r = n.mix(n.ramp(n.mix(vua, nho, .5), (.3, nham[0]), (.7, nham[1])), .33, n.math("MAXIMUM", H_(n, c, .6), H_(n, vv, .55))); r = n.mix(r, .85, n.math("MAXIMUM", gs, H_(n, q, .8))); mt_ = n.mix(n.mix(kl, 1., vv), .15, n.math("MAXIMUM", gs, H_(n, q, .8))); m, r, mt_ = VL._phu(n, m, r, mt_, q, 0., ban, None); return n.xong(m, r, mt_, n.math("SUBTRACT", C_(n, H_(n, vua, .5), H_(n, nho, .35)), H_(n, x, .4)), k, .0008)


def thep_kiem():
    """Thep luoi katana: ba vung doc theo luoi (ji_ = mat tam gan luoi, kis_ = mui) + duong toi ha_ trang mo nhu may + nep sang vien duong toi nioi_. Van mai doc luoi, van thep rat nhat."""
    n = Nut("ThepKatana"); c, q = VL._ct(n); S = srgb; w, w2, mo = n.noise(1100, 3, .6, 0., (1, 1, .006)), n.noise(380, 4, .62, 0., (1, 1, .012)), n.noise(30, 4, .6, .4, (1, 1, .25)); hada = n.noise(85, 6, .68, 1.6, (1, 1, .16)); ji, ha, nioi, kis = (n.attr(k) for k in ("ji_", "ha_", "nioi_", "kis_")); x = VL._xuoc(n, 2.4)
    m = n.mix(n.mix(S("#7B7F84"), S("#969A9F"), n.mix(w2, mo, .5)), n.mix(S("#9BA0A5"), S("#BEC2C5"), n.ramp(n.mix(n.mix(hada, mo, .35), w, .25), (.34, 0), (.66, 1))), ji); m = n.mix(m, n.mix(S("#C2C6C8"), S("#E6E7E4"), n.ramp(n.mix(mo, w2, .4), (.3, 0), (.65, 1))), ha); m = n.mix(m, S("#FAFAF6"), H_(n, nioi, .55)); m = n.mix(m, S("#DADCDD"), H_(n, kis, .35))
    m = n.mix(m, S("#F6F7F5"), H_(n, c, .75)); m = n.mix(m, S("#5B5C5C"), H_(n, x, .30)); ban_ = H_(n, n.ramp(n.mix(n.noise(22, 7, .70, .8, (1, 1, .5)), w2, .2), (.57, 0), (.72, 1)), .38); m = n.mix(m, S("#55493D"), ban_); m = n.mix(m, S("#2A2520"), n.math("MAXIMUM", H_(n, q, .6), n.attr("toi_")))
    r = n.mix(n.ramp(n.mix(w2, mo, .5), (.3, .20), (.7, .30)), n.ramp(n.mix(w2, mo, .5), (.3, .27), (.7, .37)), ji); r = n.mix(r, n.ramp(mo, (.3, .40), (.7, .52)), ha); r = n.mix(r, .55, n.math("MAXIMUM", ban_, H_(n, x, .4))); k = n.mix(n.mix(.92, .78, ji), .55, ha)
    return n.xong(m, r, k, n.math("SUBTRACT", C_(n, H_(n, w, .22), H_(n, w2, .30)), H_(n, x, .35)), .07, .0008)


def lua_quan():
    """Can kiem: day lua xanh den (mac dinh), da ca duoi trang nga lo trong o thoi (da_), ma vang o menuki (vang_). sac_: sac do rieng tung soi."""
    n = Nut("LuaQuan"); c, q = VL._ct(n); S = srgb; lon, vua, nho, min_ = n.noise(20, 5, .6, .4), n.noise(90, 5, .64), n.noise(420, 4, .68), n.noise(1400, 3, .6); D, V_ = n.attr("da_"), n.attr("vang_")
    l = n.mix(S("#0E1118"), S("#1E2533"), n.ramp(n.mix(n.mix(lon, vua, .5), nho, .35), (.32, 0), (.66, 1))); l = n.mix(l, n.mix(l, S("#293142"), .6), n.attr("sac_")); l = n.mix(l, S("#465068"), H_(n, c, n.ramp(n.mix(vua, nho, .5), (.36, .25), (.62, .8)))); l = n.mix(l, S("#6E6A62"), H_(n, n.ramp(n.mix(n.noise(36, 6, .7, .5), nho, .4), (.54, 0), (.68, 1)), .30)); l = n.mix(l, S("#06070A"), H_(n, q, .85))
    d = n.mix(S("#8D7F62"), S("#CFC3A3"), n.ramp(n.mix(vua, nho, .4), (.3, 0), (.6, 1))); d = n.mix(d, S("#EFE6CC"), H_(n, c, .7)); d = n.mix(d, S("#3A2E20"), H_(n, q, .80)); g = n.mix(n.mix(S("#58431F"), S("#9C7E48"), n.ramp(nho, (.35, 0), (.6, 1))), S("#D2B67C"), H_(n, c, .9)); g = n.mix(g, S("#1E140A"), H_(n, q, .8))
    m = n.mix(n.mix(l, d, D), g, V_); r = n.mix(n.mix(n.ramp(nho, (.3, .55), (.7, .78)), n.ramp(nho, (.3, .42), (.7, .62)), D), .32, V_); r = n.mix(r, .9, H_(n, q, .7)); k = H_(n, V_, n.math("SUBTRACT", 1., H_(n, q, .8))); m, r, k = VL._phu(n, m, r, k, q, 0., .22, None); return n.xong(m, r, k, C_(n, H_(n, min_, .5), H_(n, nho, .4)), .35, .0006)


def son_then(ten="SonThen", sang=1.):
    """Son then nau den cu tren go: bong vua, xuoc mo doc vo, mep va cho co xat tray lo lop lot nau do roi toi go (tray_ 0..1)."""
    n = Nut(ten); c, q = VL._ct(n); S = lambda h: tuple(v * sang for v in srgb(h)); lon, vua, nho = n.noise(7, 5, .6, .5, (1, 1, .35)), n.noise(32, 6, .66, .5, (1, 1, .5)), n.noise(150, 5, .7); doc = n.noise(210, 4, .62, .1, (1, 1, .03)); x = n.math("MAXIMUM", VL._xuoc(n, 1.6), VL._xuoc(n, 3.)); T = n.attr("tray_")
    m = n.mix(S("#17110F"), S("#33261F"), n.ramp(n.mix(n.mix(lon, vua, .5), doc, .25), (.30, 0), (.70, 1))); m = n.mix(m, S("#54443A"), H_(n, n.ramp(n.mix(doc, vua, .35), (.47, 0), (.66, 1)), .58)); m = n.mix(m, S("#6B5A4C"), H_(n, x, .55)); f = C_(n, C_(n, H_(n, T, .30), H_(n, c, .20)), H_(n, n.math("SUBTRACT", n.mix(n.noise(58, 7, .76, .8, (1, 1, .42)), nho, .32), .5), 1.9)); lot = n.ramp(f, (.195, 0), (.25, 1)); go_ = n.ramp(f, (.30, 0), (.38, 1))
    m = n.mix(m, S("#4E2C20"), lot); m = n.mix(m, n.mix(S("#4A3928"), S("#7A644A"), n.mix(doc, nho, .4)), go_); m = n.mix(m, S("#070504"), H_(n, q, .8)); r = n.mix(n.ramp(n.mix(vua, doc, .5), (.3, .30), (.7, .48)), .62, n.math("MAXIMUM", lot, H_(n, x, .6))); r = n.mix(r, .84, n.math("MAXIMUM", go_, H_(n, q, .7))); m, r, k = VL._phu(n, m, r, 0., q, 0., .38, None)
    return n.xong(m, r, k, n.math("SUBTRACT", C_(n, H_(n, vua, .3), H_(n, doc, .22)), C_(n, C_(n, H_(n, lot, .5), H_(n, go_, .5)), H_(n, x, .25))), .35, .0011)


def sung(ten="Sung"):
    n = Nut(ten); c, q = VL._ct(n); S = srgb; a, b = n.noise(40, 5, .6, 1.2, (1, 1, .25)), n.noise(220, 4, .65); m = n.mix(S("#15100D"), S("#3C2E25"), n.ramp(n.mix(a, b, .25), (.38, 0), (.70, 1))); m = n.mix(m, S("#54443A"), H_(n, c, .45)); m = n.mix(m, S("#050403"), H_(n, q, .85)); m, r, k = VL._phu(n, m, n.mix(n.ramp(a, (.3, .36), (.7, .52)), .8, q), 0., q, 0., .25, None); return n.xong(m, r, k, H_(n, b, .4), .25, .0007)


def lua_do(ten="LuaDo"):
    """Day sageo lua do sam det phang: bac o song, den trong khe."""
    n = Nut(ten); c, q = VL._ct(n); S = srgb; lon, vua, nho = n.noise(18, 5, .6, .4), n.noise(75, 5, .66), n.noise(380, 4, .7); m = n.mix(S("#340F11"), S("#641F1D"), n.ramp(n.mix(n.mix(lon, vua, .5), nho, .35), (.30, 0), (.64, 1))); m = n.mix(m, S("#8E3E35"), H_(n, c, n.ramp(n.mix(vua, nho, .5), (.34, .2), (.62, .8)))); m = n.mix(m, S("#150506"), H_(n, q, .88)); m, r, k = VL._phu(n, m, n.ramp(nho, (.3, .66), (.7, .88)), 0., q, 0., .25, None); return n.xong(m, r, k, H_(n, nho, .5), .35, .0006)


VX_AN = .44                                                      # be rong (met) cua o anh huy hieu tren khien
def go_khien():
    """Go tam cu cua khien: bac xam nau o mat ngoai, tho doc, nut ne, vet gi chay duoi dinh (gi_), huy hieu son do phai mau (anh _huy_hieu, chi mat truoc truoc_), sac rieng tung tam (tam_)."""
    n = Nut("GoKhienTron"); c, q = VL._ct(n); S = srgb; v1, v2 = (9, 9, .55), (30, 30, 1.); a, b, t, d = n.noise(9, 6, .62, .7, (5, 5, .5)), n.noise(16, 5, .65, .3, (9, 9, .35)), n.noise(150, 4, .62, .1, (1, 1, .05)), n.noise(6, 5, .62, .5); nho = n.noise(260, 4, .7); soi = n.mix(n.noise(430, 4, .66, .15, (1, 1, .030)), n.noise(820, 3, .6, 0., (1, 1, .020)), .4); T, F = n.attr("tam_"), n.attr("truoc_")
    nut = H_(n, n.ramp(n.noise(9, 3, .5, .35, (14, 14, .5)), (.285, 1), (.33, 0)), n.ramp(n.noise(5, 3, .5), (.42, 0), (.56, 1))); g1 = n.mix(S("#4E4A3F"), S("#767061"), n.ramp(n.mix(n.mix(a, b, .5), t, .30), (.34, 0), (.64, 1))); g1 = n.mix(g1, S("#8C8473"), H_(n, n.ramp(n.mix(n.mix(t, b, .5), d, .4), (.50, 0), (.64, 1)), .58)); g1 = n.mix(g1, S("#82857A"), H_(n, n.ramp(n.mix(d, t, .3), (.46, 0), (.64, 1)), .50)); g2 = n.mix(S("#29221B"), S("#504638"), n.ramp(n.mix(n.mix(a, b, .5), t, .30), (.34, 0), (.66, 1)))
    g1 = n.mix(g1, S("#36322A"), H_(n, n.ramp(soi, (.52, 0), (.64, 1)), .45)); g1 = n.mix(g1, S("#A29A89"), H_(n, n.ramp(soi, (.36, 1), (.46, 0)), .32)); g2 = n.mix(g2, S("#1C140D"), H_(n, n.ramp(soi, (.52, 0), (.66, 1)), .50))
    m = n.mix(n.mix(g2, (.80, .79, .77), 1., "MULTIPLY"), g1, F); m = n.mix(n.mix(m, (.66, .66, .64), 1., "MULTIPLY"), n.mix(m, (1.10, 1.09, 1.06), 1., "MULTIPLY"), T)          # T: sac dam nhat rieng tung tam
    # huy hieu
    s = n.add("ShaderNodeSeparateXYZ"); n.t.links.new(n.co, s.inputs[0]); u = n.add("ShaderNodeCombineXYZ"); n.put(u.inputs[0], C_(n, n.math("DIVIDE", s.outputs[0], VX_AN), .5)); n.put(u.inputs[1], C_(n, n.math("DIVIDE", s.outputs[2], VX_AN), .5)); im = n.add("ShaderNodeTexImage", image=anh_huy_hieu(), extension="CLIP"); n.t.links.new(u.outputs[0], im.inputs[0]); p = n.add("ShaderNodeSeparateColor"); n.t.links.new(im.outputs[0], p.inputs[0])
    son = H_(n, p.outputs[0], F); mn = C_(n, n.mix(n.mix(n.mix(t, b, .45), soi, .40), n.noise(30, 7, .72, .6, (1, 1, .35)), .45), C_(n, H_(n, c, .10), H_(n, nho, .05))); son = H_(n, son, n.ramp(mn, (.525, 1), (.655, .05))); do_ = n.mix(n.mix(S("#741409"), S("#BC3016"), n.ramp(n.mix(p.outputs[1], n.mix(d, t, .5), .28), (.38, 0), (.74, 1))), S("#C8593A"), H_(n, n.ramp(n.mix(nho, t, .5), (.50, 0), (.64, 1)), .36)); m = n.mix(m, do_, H_(n, son, .98))
    m = n.mix(m, S("#948A79"), H_(n, H_(n, c, n.math("SUBTRACT", 1., H_(n, son, .70))), n.ramp(nho, (.35, .2), (.6, .58)))); gi_ = n.ramp(C_(n, n.attr("gi_"), H_(n, n.math("SUBTRACT", n.mix(t, nho, .4), .5), .9)), (.15, 0), (.85, 1)); m = n.mix(m, S("#3B2218"), H_(n, gi_, n.math("SUBTRACT", .78, H_(n, son, .42)))); kk = n.math("MAXIMUM", H_(n, q, .9), H_(n, nut, .85)); m = n.mix(m, S("#120C07"), kk); r = n.mix(n.mix(.74, .90, t), .58, H_(n, son, .6)); m, r, k = VL._phu(n, m, r, 0., q, 0., n.math("SUBTRACT", .30, H_(n, son, .18)), None)          # son it bam bui hon go: phai la cho tuoi nhat
    return n.xong(m, r, k, n.math("SUBTRACT", C_(n, C_(n, H_(n, a, .35), H_(n, b, .5)), C_(n, C_(n, H_(n, t, .40), H_(n, soi, .55)), H_(n, son, .05))), H_(n, nut, .9)), .55, .0014)


# ------------------------------------------------------------------ "vong gio": ba nhat gio xoay, lo thung tren tsuba va khac o duoi can.
def cung_gio(i, r0, r1, quet, a0=0., n=40):
    """Duong giua cua nhat gio thu i: xoay tu r1 (ngoai, dau dam) vao r0 (trong, vuot nhon)."""
    u = np.linspace(0, 1, n); a = a0 + i * 2 * PI / 3 + np.radians(quet) * u; r = r1 + (r0 - r1) * u ** .9; return np.stack([r * np.cos(a), r * np.sin(a)], 1)
def toa_do_net(Q, C):
    """Q (n, 2) -> (lech ngang co dau, vi tri 0..1 doc net)."""
    A, B = C[:-1], C[1:]; E = B - A; L = np.linalg.norm(E, axis=1); S = np.r_[0, np.cumsum(L)]; best = np.full(len(Q), 9e9); e, s = np.zeros(len(Q)), np.zeros(len(Q))
    for a, d, l, s0 in zip(A, E, L, S): w = Q - a; t = np.clip(w @ d / (l * l), 0, 1); v = w - t[:, None] * d; k = (v ** 2).sum(1); m = k < best; best[m] = k[m]; s[m] = s0 + t[m] * l; e[m] = np.sign(d[0] * w[m, 1] - d[1] * w[m, 0])
    return np.sqrt(best) * e, s / S[-1]
# ------------------------------------------------------------------ huy hieu khien "gio xe": MOT khoi son dung, rong .48 duong kinh khien: nam nhat co quet cheo cung chieu chong len nhau, dai ngan lech nhau nen hai ben lom chom khong deu, dau kho toe soi, duoi gom mot mui; son chay nho giot.
# Luat khi sua: moi net dinh vao nhau thanh MOT khoi; khong vong, khong cham roi, khong lo hay quang sang tron, khong cung ngua nam ngang; hai ben KHONG duoc co hai ba canh tay deu nhau moc ra tu mot cot thang (o xa 3 m doc thanh E, F, 手); net phai cat cheo qua khe van (net nam gon giua hai khe thi o xa 4 m ca khoi vo thanh ba cot, doc ra CHU). Soi o dung co trong game (khien ~130 diem anh), xoay, lat nguoc, soi guong.
def quet(Q, K, W, kho=(.4, 1.), dam=.10, seed=0, n=70):
    """Mot nhat co ban: K = diem dieu khien (met), W = nua be rong doc net, kho = (bat dau kho, kho het) theo vi tri 0..1: soi long but tach ra, lo go. Tra ve do phu 0..1."""
    C = spline(np.array(K, float), n); L = np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); g = ((Q > C.min(0) - .05) & (Q < C.max(0) + .05)).all(1); r = np.zeros(len(Q)); e, s = toa_do_net(Q[g], C); w = np.interp(s, np.linspace(0, 1, len(W)), W); d = s * L
    soi = .5 + .62 * fbm(np.stack([e * 520, d * 7, 0 * e + seed * 3.7], 1), 1., 3, .6, seed) + .22 * fbm(np.stack([e * 95, d * 16, 0 * e + seed], 1), 1., 3, .6, seed + 5); mep = w * (1 + .10 * fbm(np.stack([np.sign(e) * 3, d * 42, 0 * e + seed], 1), 1., 3)) + .0016 * fbm(np.stack([e * 700, d * 9, 0 * e + seed], 1), 1., 2)
    k = dam + (.66 - dam) * ss(*kho, s) + .16 * (np.abs(e) / np.maximum(mep, 1e-5)) ** 4; r[g] = ss(.0011, -.0007, np.abs(e) - mep) * ss(k - .09, k + .09, soi); return r
def anh_huy_hieu(N=1000):
    """R = do phu cua son (da mon o khe tam van, quanh dinh), G = sac do rieng tung net (net de len nhau van doc ra tung nhat)."""
    def ve():
        y, x = (np.mgrid[0:N, 0:N] + .5) / N * VX_AN - VX_AN / 2; x, y = x.ravel(), y.ravel(); Q = np.stack([x, y], 1); M = [
            quet(Q, [(.036, .164), (.008, .080), (.002, -.010), (-.016, -.130)], [.014, .042, .046, .020], (1.2, 1.5), .10, 70),          # nhat doc dan nam nhat kia lai, khong ho lo o giua
            quet(Q, [(-.048, .108), (-.006, .142), (.032, .176), (.062, .216)], [.003, .030, .023, .002], (.50, 1.), .10, 71),          # dinh, hat len phai
            quet(Q, [(.084, -.050), (.030, -.090), (-.022, -.146), (-.062, -.214)], [.003, .034, .032, .002], (.50, 1.), .10, 75),          # duoi: MOT mui dac, khong tach hai chan
            quet(Q, [(-.108, .046), (-.044, .084), (.036, .114), (.118, .176)], [.002, .024, .034, .031, .018, .0015], (.60, 1.06), .12, 72),          # ba nhat ngang than, dau kho khi ben phai khi ben trai. Dinh KHONG duoc nam giua dau vay (vay nhon + dinh tron = dau chim, dau ca co mat)
            quet(Q, [(-.096, -.086), (-.020, -.032), (.054, .006), (.136, .080)], [.002, .026, .036, .032, .019, .0015], (.58, 1.06), .12, 74),
            quet(Q, [(.094, .098), (.040, .060), (-.044, .020), (-.142, -.056)], [.002, .026, .040, .037, .021, .0015], (.56, 1.06), .12, 73)]
        M += [quet(Q, [(a, b), (a + .0006, b - l * .5), (a - .0004, b - l)], [.0019, .0015, .0013, .0022, .0007], (1.3, 1.6), 0., 60 + i, 14) for i, (a, b, l) in enumerate(((-.074, -.070, .036), (.040, -.100, .050), (.104, .020, .034)))]          # giot chay, deu bat dau tu trong net
        A, T = np.zeros(N * N), np.full(N * N, .5)
        for i, m in enumerate(M): k = m * np.where(A > .3, .62 if i < 6 else 0., 1.); T = T * (1 - k) + k * (.75, .40, .80, .98, .55, .90, .75)[min(i, 6)]; A = 1 - (1 - A) * (1 - m)
        P = np.stack([x, y, 0 * x], 1); f = fbm(P, 75, 4, .6, 9)          # mon: khe giua cac tam (cho rong cho hep), quanh mu dinh, vai mang troc
        for i, q in enumerate(TAM[1:-1]): w = .0012 + .0026 * np.clip(fbm(np.stack([0 * y + i * 5.1, y * 30, 0 * y], 1), 1., 3, .6, 21) + .12, 0, 1) + .0006 * f; A = A * ss(w * .45, w, np.abs(x - q))
        for q, z in dinh_truoc():          # quanh dinh: KHONG de quang sang tron (giong con mat), chi mot vet troc hep chay xuong duoi dinh, moi cai mot do dai
            l = max(0, .030 * math.sin(q * 91 + z * 57)) + .0005; v = z - y; A = A * ss(.45, 1., np.hypot(x - q - .0016 * f, np.where(v > 0, np.maximum(v - l, 0) * .8, v)) / (.0044 * np.where(v > 0, 1 - .75 * np.clip(v / l, 0, 1), 1.) * (1 + .9 * f)))
        A = A * (1 - .85 * ss(.735, .79, .5 + .9 * fbm(P * (1, .16, 1), 46, 6, .70, 12)))          # vet troc DOC manh, rai rac; khong de thanh dom giua khoi (nhin ra mat)
        return np.stack([A.clip(0, 1), T.clip(0, 1), 0 * A], 1).reshape(N, N, 3)
    return VL._o_anh("_huy_hieu", ve)


# ================================================================== 1. KATANA
ZT, ZL = KATANA["tsuba"], KATANA["tsuba"] + KATANA["luoi"]; RC = KATANA["luoi"] ** 2 / (8 * KATANA["cong"]); NG = math.tan(math.radians(1.0))          # RC: ban kinh cong; NG: luoi chuc nhe ve phia luoi ben de mui khong lech xa truc can
cong_luoi = lambda z: NG * (z - ZT) - (z - ZT) ** 2 / (2 * RC)          # truc luoi cong ve phia song (-x)
RCC = .725 ** 2 / (8 * .018)                                                              # ban kinh cong cua CAN: giu rieng, doi luoi dai ngan thi can va cho tay nam khong xe dich
cong_can = lambda z: np.where(z < 0, -z ** 2 / (2 * RCC), 0.)
B0, B1, LM = KATANA["ban_goc"], KATANA["ban_mui"], .037; ZY = ZL - LM          # ZY: duong yokote
def be(z): t = np.clip((z - ZY) / LM, 0, 1); return (B1 + (B0 - B1) * (1 - np.clip((z - ZT) / (ZY - ZT), 0, 1)) ** 1.12) * (1 - t ** 2.15)
def moc_luoi(z):
    """Cac moc mat cat tai z: x song, x goc song, x duong shinogi, x luoi ben; nua day o goc song, o shinogi."""
    t = np.clip((z - ZY) / LM, 0, 1); b = be(z); xs = cong_luoi(z) - B0 / 2; a = np.clip((z - ZT) / (ZY - ZT), 0, 1); hs = KATANA["day"] / 2 * (1 - .24 * a) * (1 - t) ** .75 + .00025; return xs, xs + np.minimum(.0011, b * .3) * (1 - t), xs + .335 * np.where(t > 0, B1 * (1 - t), b), xs + b, hs * .80 * (1 - .15 * t), hs
def mat_luoi(z, q):
    """Diem (x, y) tren nua mat ben +y: q 0..1 goc song, 1..2 shinogi-ji, 2..3 ji toi luoi ben."""
    xs, xg, xh, xe, hg, hs = moc_luoi(z); X = np.stack(np.broadcast_arrays(xs, xg, xh, xe)); Y = np.stack(np.broadcast_arrays(0 * hg, hg, hs, 0 * hs + .00010)); i = np.minimum(q.astype(int), 2); f = q - i; L = lambda A: np.take_along_axis(A, i[None], 0)[0] * (1 - f) + np.take_along_axis(A, i[None] + 1, 0)[0] * f; X, Y = (np.broadcast_to(A, (4,) + q.shape) for A in (X, Y)); ji = i == 2; x, y = L(X), L(Y); return x, y + np.where(ji, np.sin(PI * f) * .00028 * np.clip((ZL - z) / LM, 0, 1), 0)


def luoi_katana(thap=False):
    if thap:
        z = np.r_[.0800, .13, ZT + (ZY - ZT) * np.linspace(.17, .945, 10), ZY, ZY + LM * np.array([.18, .34, .48, .60, .71, .80, .88, .94, .98, 1.])]; Q = np.array([0, 1, 2, 3.]); Z = z[:, None].repeat(4, 1); x, y = mat_luoi(Z, Q[None].repeat(len(z), 0)); y = np.where(Q[None] == 3, 0, y); x[-1], y[-1] = x[-1, 0], 0; x[:-1, 3] -= .0006; v = np.concatenate([np.zeros((len(z), 1)), np.cumsum(np.hypot(np.diff(x, axis=1), np.diff(y, axis=1)), 1)], 1); U = np.stack([Z, v], 2)
        A = np.stack([x, y, Z], 2); B = np.stack([x, -y, Z], 2); return han("luoi_l", [(A, U), (B[:, ::-1], U[:, ::-1] * (1, -1) - (0, .01))], goc=40)
    q = np.r_[np.linspace(0, 1, 6)[:-1], 1 + np.linspace(0, 1, 13)[:-1], 2 + np.linspace(0, 1, 46) ** .92]; z = np.r_[np.linspace(.0780, ZY - .004, 1120), np.linspace(ZY - .004, ZL - .0002, 130)[1:]]; Z = z[:, None].repeat(len(q), 1); x, y = mat_luoi(Z, q[None].repeat(len(z), 0))
    R = np.random.default_rng(4); xe = moc_luoi(z)[3]; kh = np.zeros_like(z)          # me nho tren luoi ben: lom vao .3 - .8 mm
    for z0, d, r in [(.262, .0006, .0016), (.391, .0005, .0013), (.418, .0003, .0010), (.583, .0006, .0018), (.702, .0004, .0011), (.811, .0005, .0015)] + [(R.uniform(.12, ZY - .01), R.uniform(.0001, .0003), R.uniform(.0006, .0012)) for _ in range(26)]: kh = np.maximum(kh, d * np.clip(1 - np.abs(z - z0) / r, 0, 1))
    x = np.minimum(x, (xe - kh)[:, None]); y = y * (1 + .0 * x); X = np.concatenate([np.stack([x, y, Z], 2), np.stack([x, -y, Z], 2)[:, ::-1][:, 1:-1]], 1); o = vo("luoi_h", X); P = verts(o); z_ = np.r_[np.linspace(.07, ZY - .012, 200), np.linspace(ZY - .012, ZL, 2600)[1:]]; mep = np.stack([moc_luoi(z_)[3], z_], 1)
    d, s = np.empty(len(P)), np.empty(len(P)); E = mep; KE = KDTree(len(E)); [KE.insert((a, b, 0), i) for i, (a, b) in enumerate(E)]; KE.balance()
    for i, p in enumerate(P): _, j, k = KE.find((p[0], p[2], 0)); d[i], s[i] = k, E[j, 1]
    d = np.where(P[:, 2] < ZY - .01, (moc_luoi(P[:, 2])[3] - P[:, 0]) * .985, d); s = np.where(P[:, 2] < ZY - .01, P[:, 2], s); e = np.sign(P[:, 1]); f = lambda a, b, sd: fbm(np.stack([0 * s + .7 * e, s * a, d * b], 1), 1., 4, seed=sd); N_ = np.stack([s, e * .3, 0 * s], 1)
    H = .0074 + .0013 * np.sin(s * 2 * PI / .061 + 1.1 * np.sin(s * 21) + e * .5) + .0009 * np.sin(s * 2 * PI / .0265 + 2 * np.sin(s * 37)) + .0013 * f(46, 0, 3); H = H * np.interp(s, [.07, .11, ZY, ZL], [.35, 1, .86, .62]); g = d + .0015 * f(210, 300, 5); ha = .62 * ss(H + .0042, H - .0034, g) + .38 * ss(H + .0014, H - .0015, g); nioi = np.exp(-((g - H) / .00085) ** 2) * (.45 + .55 * f(60, 30, 8)).clip(0, 1); ashi = (ss(.15, .6, f(330, 60, 9)) * ss(H, H * .4, d)) * .16; may = .22 * ss(.0, .7, f(30, 120, 13)) * ss(H + .009, H + .001, d); xh = moc_luoi(P[:, 2])[2]; ji = ss(xh - .0002, xh + .0002, P[:, 0])
    kis = ss(ZY - .0002, ZY + .0002, P[:, 2]); paint(o, "ha_", (np.maximum(ha * (.86 - ashi), may) * ji).clip(0, 1)); paint(o, "nioi_", nioi * ji); paint(o, "ji_", ji); paint(o, "kis_", kis * ji); yk = np.exp(-((P[:, 2] - ZY) / .00045) ** 2) * ji; paint(o, "toi_", (.45 * ss(.006, 0, P[:, 2] - .098) + .0 * yk).clip(0, 1)); deform(o, lambda P, N: P + N * (.00006 * yk + .00003 * fbm(P * (1, 1, .2), 60, 3) * (d > .002))[:, None]); mon(o, nho=2., to=5., canh=.9, them=None); c = np.empty(len(P) * 4, np.float32); a = o.data.color_attributes["mon"]; a.data.foreach_get("color", c); c = c.reshape(-1, 4); c[:, 0] = np.maximum(c[:, 0], yk * .8); a.data.foreach_set("color", c.ravel()); o.data.materials.append(thep_kiem()); return o


def habaki(thap=False):
    """Khau vang giu goc luoi: om mat cat luoi, vat nhe len phia luoi, soc mai cheo."""
    zz = [.0705, .0955, .0972, .0975] if thap else np.r_[np.linspace(.0705, .0958, 90), np.linspace(.0958, .0975, 14)[1:]]; zz = np.asarray(zz); of = np.interp(zz, [.07, .0955, .0972, .0975], [.0015, .0012, .0008, .00005]); q = np.array([0, 1, 2, 2.95, 3.]) if thap else np.r_[np.linspace(0, 1, 8)[:-1], 1 + np.linspace(0, 1, 30)[:-1], 2 + np.linspace(0, 1, 60)]; X = []
    for z, d in zip(zz, of): zf = np.full(len(q), max(z, .0705)); x, y = mat_luoi(zf, q); P2 = np.concatenate([np.stack([x, y], 1), np.stack([x, -y], 1)[::-1][1:-1]]); c = P2.mean(0); T = np.roll(P2, -1, 0) - np.roll(P2, 1, 0); N = nm(np.stack([T[:, 1], -T[:, 0]], 1)); N = N * np.sign(((P2 - c) * N).sum(1).mean()); P2 = P2 + N * d; X.append(np.column_stack([P2, np.full(len(P2), z)]))
    X = np.stack(X)
    if not thap: X[:, :, :2] = VL._mem(X[:, :, :2].transpose(1, 0, 2).reshape(X.shape[1], -1), 3, True).reshape(X.shape[1], X.shape[0], 2).transpose(1, 0, 2)
    o = vo("habaki" + "_hl"[1 + thap], X, nap=False)
    if thap: return sac(o, 40)
    P = verts(o); k = (P[:, 2] * 1.0 + np.abs(P[:, 0]) * .55) / .00085; deform(o, lambda P, N: P + N * (.00007 * np.sin(k * 2 * PI) * ss(.0950, .0940, P[:, 2]) * ss(.0735, .0745, P[:, 2]) + .00010 * fbm(P, 130, 3))[:, None]); paint(o, "vang_", np.ones(len(P))); mon(o, canh=.9); o.data.materials.append(kim("Habaki", ("#4A3018", "#7E5B30", "#B08A50"), (.32, .48), ban=.15)); return o


def seppa(thap=False):
    """Hai vong dem mong hai ben tsuba, mep khia rang li ti."""
    r = []
    for i, (z0, z1, k) in enumerate(((ZT - .0012, ZT, 1.), (ZT + .0050, ZT + .0064, .94))):
        n = 28 if thap else 560; t = np.linspace(0, 2 * PI, n, False); a = np.array([(z0, .5), (z0, 1), (z1, 1), (z1, .12)]) if thap else np.array([(z0, .5), (z0, .97), (z0 + .0002, 1), ((z0 + z1) / 2, 1.003), (z1 - .0002, 1), (z1, .97), (z1, .7), (z1, .12)]); X = np.stack([np.column_stack([oval(.0205 * k, .0135 * k, n, 2.2) * u, np.full(n, z)]) for z, u in a])
        if not thap: X[2:5, :, :2] *= (1 + .010 * np.sign(np.sin(t * 90)))[None, :, None]
        o = vo("seppa", X, nap=False); r.append(sac(o, 40) if thap else o)
    o = join(r, "seppa" + "_hl"[1 + thap])
    if thap: return o
    paint(o, "vang_", np.full(len(o.data.vertices), .9)); mon(o); o.data.materials.append(kim("Seppa", ("#3A2818", "#6E5030", "#A98A58"), (.34, .5), ban=.3)); return o


DT = .0025; ZG = ZT + .0025                                              # tsuba: nua be day tam sat, mat phang giua
vien_tsuba = lambda t, k=1.: np.stack([.0392 * np.cos(t), .0374 * np.sin(t)], 1) * ((1 + .020 * np.cos(4 * t)) * k)[:, None]
def lo_tsuba(n):
    """Ba lo thung hinh nhat gio, cung hinh voi huy hieu tren khien."""
    r = []
    for i in range(3):
        C = cung_gio(i, .0235, .0288, 84, .35, 60); u = np.linspace(0, 1, 60); w = np.interp(u, [0, .06, .22, .6, 1], [.0012, .0036, .0044, .0032, .0009]); w = VL._mem(w, 20); T = nm(np.gradient(C, axis=0)); N = np.stack([-T[:, 1], T[:, 0]], 1); D = np.vstack([C + N * w[:, None], (C - N * w[:, None])[::-1]]); D = deu(np.c_[np.vstack([D, D[:1]]), np.zeros(len(D) + 1)], n + 1)[:-1, :2]; r.append(D)
    return r


def tsuba(thap=False):
    def vanh(n, pf):
        t = np.linspace(0, 2 * PI, n, False); X = np.stack([np.column_stack([vien_tsuba(t, 1 + dr / .038), np.full(n, ZG + z)]) for dr, z in pf]); return np.concatenate([X, X[:1]], 0)
    if thap:
        t = np.linspace(0, 2 * PI, 52, False); o = tam_lo("tsuba_l", vien_tsuba(t, 1 - .0032 / .038), lo_tsuba(20), lambda P, d: np.full(len(P), DT), thap=True); deform(o, lambda P, N: P + (0, 0, ZG)); v = vanh(52, [(-.0050, DT - .0008), (-.0040, DT + .0008), (-.0010, DT + .0008), (-.0001, DT - .0004), (-.0001, -DT + .0004), (-.0010, -DT - .0008), (-.0040, -DT - .0008), (-.0050, -DT + .0008)]); return [o, sac(han("tsuba_v", [(khep(v), dai_uv(khep(v), False))], goc=None), 50)]
    t = np.linspace(0, 2 * PI, 420, False); LO = lo_tsuba(170); r0 = .0009; day = lambda P, d: DT - r0 * (1 - np.sqrt(1 - (1 - np.minimum(d / r0, 1)) ** 2)) * .9; o = tam_lo("tsuba_h", vien_tsuba(t, 1 - .0020 / .038), LO, day, .00048, 7); P = verts(o); R_ = np.hypot(P[:, 0], P[:, 1]); mat = np.abs(P[:, 2]) > DT * .55; S = np.sign(P[:, 2]); kh = np.zeros(len(P)); g = np.arctan2(P[:, 1], P[:, 0])
    for i in range(3):          # net khac gio chay theo lo thung, va may net ngan giua hai lo
        for dr, a, q0, b in ((.0068, .35, 84, .30), (-.0058, .52, 64, .26), (.0045, .35 + 1.60, 34, .24), (.0015, .35 + 1.64, 30, .24)):
            e, s = toa_do_net(P[:, :2], cung_gio(i, .0235 + dr * .7, .0288 + dr, q0, a, 24)); kh = np.maximum(kh, ss(b * 1.7e-3, 0, np.abs(e)) * ss(0, .1, s) * ss(1., .7, s))
    deform(o, lambda P, N: P + np.stack([0 * S, 0 * S, S], 1) * (mat * ss(.0348, .0332, R_ * (1 - .020 * np.cos(4 * g))) * (.00022 * bua(P * (1, 1, .2), 210, 3) + .00022 * fbm(P, 120, 4) - .00040 * kh))[:, None]); ve_gi(o, np.abs(R_ - .034), rong=.008, manh=.7, seed=3); mon(o, nho=2., to=6., them=kh * .8); sd = kim("SatTsuba", ("#2A2624", "#4C4642", "#A0968C"), (.48, .68), .9, gi=.30, ban=.3); o.data.materials.append(sd); deform(o, lambda P, N: P + (0, 0, ZG))
    a = np.linspace(0, 2 * PI, 34, False); pf = [(-.0022 + .0021 * np.cos(x), (DT + .0009) * np.sign(np.sin(x)) * np.abs(np.sin(x)) ** .38) for x in a]; v = vo("tsuba_vh", vanh(560, pf), nap=False); P = verts(v); g = np.arctan2(P[:, 1], P[:, 0]); deform(v, lambda P, N: P + N * (.00012 * fbm(P, 110, 4) - .00035 * np.clip(mop(P, N, 12, (.002, .004), 5) * -1, 0, 1))[:, None]); paint(v, "vang_", (.80 + .9 * fbm(P, 45, 4, seed=6) - .25 * (np.abs(P[:, 2] - ZG) < .0016)).clip(0, 1)); mon(v, nho=2., to=6.); v.data.materials.append(sd); return [o, v]


# ------------------------------------------------------------------ can: fuchi, da ca duoi + day quan, menuki, kashira
ZF, ZW0, ZW1, ZK = .0524, -.1535, .0528, KATANA["can_sau"]; RA, RB = .0150, .0120          # ZW: doan quan day; RA, RB: nua truc oval (ke ca day)
phinh = lambda z: 1 + .055 * np.clip((z + .005) / .06, 0, 1) ** 2 + .050 * np.clip((-z - .03) / .12, 0, 1) ** 1.6          # eo nho o giua long ban tay, no dan ra hai dau
PQ = .0182                                                                # buoc day quan
def can_quan():
    m, n = 940, 300; z = np.linspace(ZW0, ZW1, m); sg = np.arange(n) / n; t = sg * 2 * PI          # sg = 0: giua mat +y, .25: phia +x (luoi ben)
    ph = np.linspace(0, 2 * PI, 2001); cv = np.stack([RA * np.sin(ph), RB * np.cos(ph)], 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(cv, axis=0), axis=1))]; CV = L[-1]; ph = np.interp(sg * CV, L, ph); dv = np.stack([np.sin(ph), np.cos(ph)], 1); nx = nm(np.stack([np.sin(ph) / RA, np.cos(ph) / RB], 1))
    Z, S = np.meshgrid(z, sg, indexing="ij"); near = np.round(2 * S) / 2; du = (S - near) / .25; T = np.tanh(2.15 * du) / np.tanh(2.15); Gs = near + .25 * T; cheo_ = 1 / (1 + (PQ * .25 * 2.15 / np.cosh(2.15 * du) ** 2 / (.25 * CV)) ** 2) ** .5          # Gs: do doc cua soi; cheo_: cos goc nghieng
    hw = PQ / 4 * (1.0 - .16 * np.exp(-(du / .34) ** 2)); TD = .00155; sk = np.zeros_like(Z); v_, top = {}, {}
    for d in (1, -1): k = np.round((Z - ZW0 - d * PQ * Gs) / PQ); v_[d] = (Z - ZW0 - d * PQ * Gs - k * PQ) / hw; top[d] = k
    mat = np.where(np.abs(near - .5) < .1, 1, 0); j = np.round((Z - ZW0) / PQ - .5 * mat); tren = np.where((j + mat) % 2 == 0, 1, -1); pr = lambda v: np.sqrt(np.clip(1 - np.abs(v) ** 5, 0, 1)); H = np.full(Z.shape, -1.); So = np.zeros(Z.shape); Br = np.zeros(Z.shape)
    for d in (1, -1):
        v, o_ = v_[d], v_[-d]; tr = tren == d; gan = np.exp(-(du / .55) ** 2); nang = ss(1.25, .35, np.abs(o_)) * gan; song = np.exp(-(v / .45) ** 2) * np.exp(-(du / .30) ** 2); h = TD * pr(v) * np.where(tr, 1., 1 - .30 * nang) + np.where(tr, .0011 * nang + .0004 * song * nang, 0) * pr(v) ** .5
        al = (S * CV * 1.12 + 0 * Z) / cheo_; c4 = (v + 1) * 2.5; col = np.floor(c4).clip(0, 4); fr = c4 - col; st = al / .00190 + np.where(col % 2 == 0, fr, 1 - fr) * .85 + top[d] * .37; br = np.abs(np.sin(PI * st)) ** .6 * np.clip(np.sin(PI * fr.clip(0, 1)), 0, 1) ** .45; h = h + .00026 * (br - .6) * pr(v); ok = (np.abs(v) < 1) & (h > H); H = np.where(ok, h, H); So = np.where(ok, .5 + .5 * np.sin(top[d] * 12.9898 * d + d * 3.1), So); Br = np.where(ok, br, Br)
    # menuki: hai manh vang dup noi hinh ba cum la gio, nam lech hai mat
    gc = lambda a: (a + .5) % 1 - .5; mk = np.zeros(Z.shape)
    for c, zc in ((0., -.092), (.5, -.074)):
        x, y = gc(S - c) * CV, Z - zc
        for a, x0, y0, l, w in ((.25, .0005, -.010, .011, .0030), (-.25, -.0008, .001, .012, .0034), (.18, .0006, .0115, .010, .0028)): u, q = (y - y0) * math.cos(a) + (x - x0) * math.sin(a), (x - x0) * math.cos(a) - (y - y0) * math.sin(a); e = (u / l) ** 2 + (q / (w * (1 - .35 * u / l).clip(.4, 1.5))) ** 2; mk = np.maximum(mk, np.sqrt(np.clip(1 - e, 0, 1)) * (1 - .30 * np.exp(-(q / .00045) ** 2)))
    nang = .0019 * mk; skin = H < 0; P3 = np.stack([np.sin(t)[None].repeat(m, 0) * CV / 2 / PI, np.cos(t)[None].repeat(m, 0) * CV / 2 / PI, Z], -1); q = skin & (mk < .05); h0 = np.zeros(Z.shape); F1, F2, I = cells(P3[q], 1 / .00155, 5); h0[q] = .00062 * np.sqrt(np.clip(1 - (F1 / (.48 + .22 * I)) ** 2, 0, 1)); H = np.where(skin, h0 - .00005 + np.where(mk > .05, .00025, 0), H); vg = skin & (mk > .05); base = nang * np.where(skin, 1., .62)
    R_ = np.stack([RA * dv[:, 0], RB * dv[:, 1]], 1); lui = TD + .00035; X = np.concatenate([(R_[None] * phinh(z)[:, None, None] + nx[None] * (H + base - lui)[..., None]) + np.stack([cong_can(z), 0 * z], 1)[:, None], Z[..., None]], 2); o = vo("can_h", X, nap=False); paint(o, "da_", (skin & ~vg).ravel() * 1.); paint(o, "vang_", vg.ravel() * 1.); paint(o, "sac_", So.ravel())
    khe = np.where(skin, 0, .55 * (1 - Br) * 1.); kk = np.min([np.where(np.abs(v_[d]) < 1, 1 - np.abs(v_[d]), 9) for d in (1, -1)], 0); mep = np.where(skin, ss(1.45, 1.02, np.minimum(np.abs(v_[1]), np.abs(v_[-1]))) * .8 * ~vg, ss(.14, .02, kk) * .5); mon(o, nho=1.8, to=7., canh=.9, khe=.9, them=np.maximum(khe * .55, mep).ravel()); o.data.materials.append(lua_quan()); return o


def dau_can(z, pf, n, a0=0.):
    """Loft oval theo bang (z, he so so voi RA RB)."""
    return np.stack([np.column_stack([oval(RA * k + d, RB * k + d, n, 2.1, a0) + (float(cong_can(np.array(z_))), 0), np.full(n, z_)]) for z_, k, d in pf])


PF_F = [(.0515, 1.045, -.0012), (.0517, 1.045, .0009), (.0524, 1.045, .0014), (.0534, 1.045, .0014), (.0537, 1.045, .0009), (.0621, 1.06, .0009), (.0624, 1.06, .0014), (.0640, 1.06, .0014), (.0648, 1.06, .0009), (.0648, .6, 0)]
PF_K = [(ZW0 + .0030, 1.05, -.0012), (ZW0 + .0028, 1.05, .0008), (ZW0 + .0020, 1.05, .0014), (ZW0 + .0006, 1.05, .0014), (ZW0 + .0002, 1.05, .0009), (ZW0 - .0040, 1.045, .0009), (ZW0 - .0072, 1.01, .0006), (ZW0 - .0095, .93, .0001), (ZW0 - .0108, .78, 0), (ZW0 - .0114, .55, 0), (ZW0 - .01165, .28, 0), (ZW0 - .0117, .02, 0)]
def dong_den(): return bpy.data.materials.get("DongDen") or kim("DongDen", ("#14151B", "#2B2C33", "#77747A"), (.34, .52), .95, gi=.05, ban=.25)
def fuchi(): 
    X = D3k(dau_can(0, PF_F, 260), 130); o = vo("fuchi_h", X, nap=False); P = verts(o); g = np.arctan2(P[:, 1] / RB, P[:, 0] / RA); giua = ss(.0541, .0545, P[:, 2]) * ss(.0619, .0614, P[:, 2]); u, v = g / (2 * PI) * 78, (P[:, 2] - .0537) / .00098; r = np.floor(v); a = np.hypot((u + .5 * (r % 2)) % 1 - .5, (v % 1 - .5) * .92); cham = np.sqrt(np.clip(1 - (a / .47) ** 2, 0, 1)); song = np.abs(P[:, 2] - .0579 - .0017 * np.sin(g * 5) - .0006 * np.sin(g * 10 + 1)); w = ss(.0008, .0005, song) * giua
    deform(o, lambda P, N: P + N * (giua * (1 - w) * .00022 * cham + w * .00055 + .00008 * fbm(P, 130, 3))[:, None]); paint(o, "vang_", np.maximum(w, (1 - giua) * .75 * (P[:, 2] < .0645))); mon(o, them=giua * (1 - w) * (1 - cham) * .5); o.data.materials.append(dong_den()); return o
def D3k(X, m):
    """Chia lai loft X (k, n, 3) thanh m vong cach deu theo chieu dai mat cat (giu goc gay)."""
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=2).mean(1))]; u = np.unique(np.r_[np.linspace(0, L[-1], m), L]); i = np.searchsorted(L, u, "right").clip(1, len(L) - 1) - 1; f = ((u - L[i]) / (L[i + 1] - L[i] + 1e-12))[:, None, None]; return X[i] * (1 - f) + X[i + 1] * f
def kashira():
    o = vo("kashira_h", D3k(dau_can(0, PF_K, 420), 260)[::-1], nap=True); P = verts(o); g = np.arctan2(P[:, 1] / RB, P[:, 0] / RA); xc = float(cong_can(np.array(ZK))); Q = np.stack([(P[:, 0] - xc) / RA, P[:, 1] / RB], 1) * .0138; duoi = ss(ZW0 - .0085, ZW0 - .0100, P[:, 2]); k = np.zeros(len(P))
    for i in range(3): e, s = toa_do_net(Q, cung_gio(i, .0020, .0092, 118, .5, 24)); w = np.interp(s, [0, .15, .5, 1], [.0005, .0015, .0011, .0003]); k = np.maximum(k, ss(w * 1.12, w * .45, np.abs(e)))
    k = k * duoi; e = np.exp(-((np.hypot(*Q.T) - .0113) / .00045) ** 2) * duoi; day = np.zeros(len(P))          # quai day lua luon qua lo hai ben
    for s in (1, -1): day = np.maximum(day, ss(.0042, .0036, np.abs(P[:, 0] - xc)) * ss(ZW0 - .0070, ZW0 - .0060, P[:, 2]) * ss(ZW0 + .0004, ZW0 - .0002, P[:, 2]) * (np.sign(P[:, 1]) == s))
    deform(o, lambda P, N: P + N * (.00060 * k - .0004 * e + .00012 * fbm(P, 110, 4) - .0005 * day - .00030 * np.clip(-mop(P, N, 7, (.002, .005), 2), 0, 1))[:, None]); paint(o, "vang_", np.maximum(np.maximum(k, ss(ZW0 - .0001, ZW0 + .0004, P[:, 2]) * .75), day * 0)); mon(o, them=e * .6 + day * .5); o.data.materials.append(dong_den()); return o


def can_thap():
    """Ca can la mot ong kin: day kashira -> doan quan -> fuchi, khuat duoi seppa."""
    n = 22; a0 = PI / 22; K = [(ZW0 - .0117, .30, 0), (ZW0 - .0108, .78, 0), (ZW0 - .0088, .95, .0002), (ZW0 - .0045, 1.045, .0008), (ZW0 + .0020, 1.05, .0014)]; z = np.linspace(ZW0 + .0032, .0512, 10); W = [(q, float(phinh(np.array(q))), -.0004) for q in z]; F = [(.0518, 1.045, .0012), (.0640, 1.06, .0013), (.0648, 1.06, .0008), (.0648, .7, 0)]; return sac(vo("can_l", dau_can(0, K + W + F, n, a0), nap=True), 50)


def dung_kiem():
    nhom("kiem", [luoi_katana(True)], [luoi_katana()], 1.25); nhom("kiem", [habaki(True)], [habaki()], 1.3); nhom("kiem", [seppa(True)], [seppa()], 1.1); nhom("kiem", tsuba(True), tsuba(), 1.55); nhom("kiem", [can_thap()], [fuchi(), can_quan(), kashira()], 1.65)


# ================================================================== 2. VO KIEM (SAM_saya)
cong_vo = lambda z: (LV ** 2 / 4 - (z - LV / 2) ** 2) / (2 * RC)          # cong cung ban kinh voi luoi, vong len phia luoi ben
DV = 1.125          # vo to hon vo that 12 % de nhin tu sau lung van ra mot vach cheo ro
va = lambda z: DV * np.interp(z / LV, [0, .39, .89, 1], [.0205, .0198, .0187, .0184]); vb = lambda z: DV * np.interp(z / LV, [0, .39, .89, 1], [.0136, .0132, .0124, .0122])
_ph = np.linspace(0, 2 * PI, 2001); A2, B2 = .0200 * DV, .0133 * DV; _o2 = oval(A2, B2, 2000, 2.25); _o2 = np.vstack([_o2, _o2[:1]]); _LO = np.r_[0, np.cumsum(np.linalg.norm(np.diff(_o2, axis=0), axis=1))]; CVO = _LO[-1]          # chu vi vo; s = 0 o phia +x (luoi ben), CVO / 4 o +y (mat ngoai), CVO / 2 o -x (song kiem)
def tren_vo(s, z, h=0.):
    """Diem tren mat vo: s (met) quanh chu vi, z doc vo, h nhac len khoi mat."""
    s, z, h = np.broadcast_arrays(np.asarray(s, float), np.asarray(z, float), np.asarray(h, float)); q = (s % CVO); x, y = np.interp(q, _LO, _o2[:, 0]) / A2, np.interp(q, _LO, _o2[:, 1]) / B2; a, b = va(z), vb(z); nx, ny = np.sign(x) * np.abs(x) ** 1.25 / a, np.sign(y) * np.abs(y) ** 1.25 / b; l = np.hypot(nx, ny); return np.stack([cong_vo(z) + a * x + h * nx / l, b * y + h * ny / l, z], -1)
def vong_vo(z, h, n, a0=CVO / 2): return tren_vo(a0 + np.arange(n) / n * CVO, z, h)


def dai_vo(ten, C, w, hs, nang=0., m=None, thap=False, mat=None, kieu="lua", dau=0):
    """Dai det (day sageo, da quan) nam tren mat vo theo duong C (k, 2) = (s, z) met. w nua be rong, hs be day, nang: nhac them (so hoac (k,)). kieu 'lua' (tet), 'da' (mep de len nhau), 'tron' (day tron). dau: so met cuoi day bi xo tua."""
    C = np.asarray(C, float); nang = np.broadcast_to(np.asarray(nang, float), len(C)); D = np.column_stack([C, nang]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; m = m or max(int(L[-1] / .0006), 30); D = np.stack([np.interp(np.linspace(0, L[-1], m), L, D[:, i]) for i in range(3)], 1); T = nm(np.gradient(D[:, :2], axis=0)); N = np.stack([T[:, 1], -T[:, 0]], 1); l = np.linspace(0, L[-1], m)
    v = np.array([-1.0, -.96, .96, 1.0]) if thap else np.r_[-1., np.linspace(-1, 1, 21), 1.]; h = np.array([-.8, 1, 1, -.8]) if thap else np.r_[-.8, np.sqrt(np.clip(1 - np.abs(np.linspace(-1, 1, 21)) ** (6 if kieu != "tron" else 2), 0, 1)), -.8]; h = np.where(h < 0, h if thap else h * 1., h); X2 = D[:, None, :2] + N[:, None] * (v[None, :, None] * w); hh = np.where(h[None] < 0, -.0008, hs * h[None]) + D[:, 2:]
    if not thap:
        lv = l[:, None]; V_ = v[None]
        if kieu == "lua": c4 = (V_ + 1) * 2; co = np.floor(c4).clip(0, 3); fr = c4 - co; st = lv / .0021 + np.where(co % 2 == 0, fr, 1 - fr) * .9; br = np.abs(np.sin(PI * st)) ** .6 * np.clip(np.sin(PI * fr.clip(0, 1)), 0, 1) ** .4; hh = hh + .00030 * (br - .6) * (h[None] > .2)
        elif kieu == "da": br = np.ones((m, len(v))); hh = hh + (.0009 * V_ + .0005 * perlin(np.stack([lv * 90 + 0 * V_, V_ * 2 + 0 * lv, 0 * V_ + 0 * lv], -1))) * (h[None] > 0)
        else: br = .5 + .5 * np.sin(2 * PI * (lv / .0030 + V_ * .55)); hh = hh + .00022 * (br - .5) * (h[None] > 0)
    X = tren_vo(X2[..., 0], X2[..., 1], hh); o = vo(ten, X, None, kin=True, nap=True); P = verts(o)
    if thap: return sac(o, 50)
    mep = (np.abs(v) > .9)[None].repeat(m, 0) * .55; mon(o, nho=1.7, to=5., them=np.maximum(mep, (1 - br) * .5 if kieu != "da" else mep).ravel()[:len(P)]); o.data.materials.append(mat); return o


KU = .078; SG0, SG1 = .101, .129; DA0, DA1 = .175, .345; ZKO = LV - .0690          # kurikata; doan quan sageo; doan boc da; mep op kojiri
def dung_vo():
    lac, sg, lu, da_ = son_then(), sung(), lua_do(), VL.da("DaVoKiem", ("#15100D", "#3A2B22", "#705845"), mon_=.55, ban=.35, k=.45); sat_ = kim("SatVo", ("#2C2826", "#57504B", "#A39A90"), (.46, .66), .9, gi=.42, ban=.35); ca = MAU
    # than vo son then
    z = np.linspace(.010, ZKO + .006, 940); n = 200; X = np.stack([vong_vo(q, 0, n) for q in z]); o = vo("than_h", X, nap=False); P, N = verts(o), normals(o); R = np.random.default_rng(11); tr = np.zeros(len(P)); gg = np.arctan2(P[:, 1] / B2, (P[:, 0] - cong_vo(P[:, 2])) / A2)
    for c, rz, rg, k in [((ZKO - .076, .4), .034, .9, .9), ((ZKO - .125, 2.6), .050, .7, .8), ((.55, -1.5), .034, .8, .6), ((.40, 1.2), .022, .6, .8), ((.47, 2.2), .030, .6, .7), ((ZKO - .051, -2.4), .035, .9, .8), ((.155, 1.6), .012, .8, .6), ((.37, 3.0), .018, .7, .7), ((.60, .2), .06, .5, .55)]: d = np.hypot((P[:, 2] - c[0]) / rz, ((gg - c[1] + PI) % (2 * PI) - PI) / rg); tr = np.maximum(tr, k * ss(1., .2, d))
    cu = ss(LV - .165, LV - .085, P[:, 2] + .020 * fbm(P, 16, 3, seed=21)); duoi_ = .5 - .5 * np.cos(gg); tr = np.maximum(tr, cu * (.30 + .45 * duoi_) * ss(.34, .62, .5 + fbm(P * (1, 1, .45), 26, 4, seed=22)))          # 15 cm cuoi hay quet dat: xuoc mon va bam bui, nang hon o bung duoi (phia song, -x)
    tr = np.maximum(tr, .55 * ss(.02, .0, ZKO - P[:, 2])); tr = np.maximum(tr, .45 * np.exp(-((np.abs(gg) - 0) / .30) ** 2) * ss(.3, .7, .5 + fbm(P, 8, 3, seed=3))); nh = []
    for _ in range(14): zc, a0, l, da = R.uniform(LV - .15, ZKO - .008), CVO / 2 + R.normal() * CVO * .17, R.uniform(.008, .030) / 2, R.uniform(-.010, .010); nh.append((*tren_vo(np.array([a0 - da, a0 + da]), np.array([zc - l, min(zc + l, ZKO)])), R.uniform(.4, 1.)))
    for _ in range(30): zc, a0, l, da = R.uniform(.03, ZKO - .016), R.uniform(0, CVO), R.uniform(.012, .05) / 2, R.uniform(-.006, .006); nh.append((*tren_vo(np.array([a0 - da, a0 + da]), np.array([zc - l, zc + l])), R.uniform(.35, 1.)))
    h, s_ = chem(P, nh, .0006); deform(o, lambda P, N: P + N * (.00040 * fbm(P * (1, 1, .35), 26, 4) + .00010 * fbm(P, 220, 3) + h * .00028 - .00028 * np.clip(-mop(P, N, 10, (.006, .014), 4), 0, 1))[:, None]); paint(o, "tray_", (tr + .5 * s_).clip(0, 1)); paint(o, "ban_", cu * (.50 + .50 * duoi_)); mon(o); o.data.materials.append(lac)
    # mieng sung
    pf = [(.0300, -.0060), (-.0002, -.0060), (-.0012, -.0054), (-.0016, -.0038), (-.0016, -.0006), (-.0010, .0010), (.0002, .0016), (.0120, .0016), (.0132, .0010), (.0136, -.0005)]; X = D3k(np.stack([vong_vo(q, d, 190) for q, d in pf]), 130); k = vo("mieng_h", X, nap=False); P = verts(k); deform(k, lambda P, N: P + N * (.00015 * fbm(P, 90, 4))[:, None]); mon(k); k.data.materials.append(sg); lt = vo("long_h", np.stack([vong_vo(.0295, -.0126, 190), vong_vo(.0290, -.0062, 190), vong_vo(.0040, -.0061, 190)]), nap=True); P = verts(lt)
    N = normals(lt)
    if (N * (np.stack([cong_vo(P[:, 2]), 0 * P[:, 0], P[:, 2]], 1) - P)).sum() < 0: lt.data.flip_normals()
    lt.data.materials.append(lot_toi())
    # vong dong mong giua than, mep vang mon
    def vong_kl(ten, z0, r, dd, mt_, vg): X = D3k(np.stack([vong_vo(z0 + a * r, d, 190) for a, d in ((-1, -.0004), (-1, .0008), (-.86, .0013), (-.72, .0008), (-.6, .0007), (.6, .0007), (.72, .0008), (.86, .0013), (1, .0008), (1, -.0004))]), 60); o = vo(ten, X, nap=False); P = verts(o); paint(o, "vang_", ss(.62, .72, np.abs(P[:, 2] - z0) / r) * vg); deform(o, lambda P, N: P + N * (.00012 * fbm(P, 100, 4))[:, None]); mon(o); o.data.materials.append(mt_); return o
    vk = vong_kl("vong_h", .675, .0070, 0, dong_den(), .85)
    # op kojiri sat, mep tren luon song, khac mot duong chay theo mep
    n = 200; g = np.arange(n) / n * 2 * PI; zt = ZKO + .0050 * np.cos(2 * g) + .0022 * np.cos(4 * g); u = np.linspace(0, 1, 170); ze = LV - .0012; hang = []
    for q in u:
        zz = zt + (ze - zt) * min(q / .78, 1.); d = np.interp(q, [0, .012, .03, .70, .78], [-.0002, .0008, .0012, .0013, .0012]); hang.append(tren_vo(CVO / 2 + np.arange(n) / n * CVO, zz, d))
        if q > .78: t = (q - .78) / .22; c = np.array([cong_vo(ze), 0, 0]); r = tren_vo(CVO / 2 + np.arange(n) / n * CVO, np.full(n, ze), .0012); k_ = (1 - t ** 2.4) * .985 + .015; r = np.stack([c[0] + (r[:, 0] - c[0]) * k_, r[:, 1] * k_, np.full(n, ze + .0034 * (1 - (1 - t) ** 2.2))], 1); hang[-1] = r
    kj = vo("kojiri_h", np.stack(hang), nap=True); P, N = verts(kj), normals(kj); g = np.arctan2(P[:, 1] / (.0124 * DV), (P[:, 0] - cong_vo(P[:, 2])) / (.0187 * DV)) + PI; zm = ZKO + .0050 * np.cos(2 * g) + .0022 * np.cos(4 * g); dm = P[:, 2] - zm; h, s_ = vet_chem(P, N, 7, (.01, .025), .0006, 5); ra = np.exp(-((dm - .0040) / .0005) ** 2) + np.exp(-((dm - .0054) / .0005) ** 2); deform(kj, lambda P, N: P + N * (-.00035 * ra + .00018 * bua(P, 130, 3) + .00016 * fbm(P, 90, 4) + h * .0004 - .0005 * np.clip(-mop(P, N, 9, (.005, .011), 7), 0, 1))[:, None]); paint(kj, "ban_", (.55 + .25 * np.cos(g) + .20 * ss(.03, .065, dm)).clip(0, 1)); ve_gi(kj, np.abs(dm), rong=.010, manh=.9); mon(kj, them=ra * .7); kj.data.materials.append(sat_)
    # boc da quan xoan + hai dau buoc chi
    vong = (DA1 - DA0) / .0118; t = np.linspace(0, 1, 900); dq = dai_vo("da_h", np.stack([t * vong * CVO, DA0 + .007 + (DA1 - DA0 - .014) * t + .0007 * np.sin(t * 61) + .0005 * np.sin(t * 143)], 1), .0078, .0011, .0006, mat=da_, kieu="da"); lot = vo("lotda_h", np.stack([vong_vo(q, .0005, 160) for q in np.linspace(DA0, DA1, 200)]), nap=False); mon(lot); lot.data.materials.append(da_); chi = []
    for z0 in (DA0 + .0012, DA1 - .0078): t = np.linspace(0, 1, 260); chi.append(dai_vo("chi_h", np.stack([t * 5 * CVO, z0 + t * .0066], 1), .0009, .0014, .0014, mat=lu, kieu="tron"))
    # kurikata: num sung co lo luon day, nam mat ngoai
    def ku(n1, n2): t = np.linspace(0, PI, n1); D = np.stack([KU + .0165 * np.cos(t) * (1 + .10 * np.sin(t)), float(vb(KU)) - .0012 + .0118 * np.sin(t) ** .8], 1); a = np.linspace(0, 2 * PI, n2, False); return D, [np.stack([KU + .0056 * np.cos(a), float(vb(KU)) + .0042 + .0023 * np.sin(a)], 1)]
    D, LO = ku(200, 90); r0 = .0026; kh = tam_lo("ku_h", D, LO, lambda P, d: .0056 - r0 * (1 - np.sqrt(1 - (1 - np.minimum(d / r0, 1)) ** 2)), .00055, 7, truc=(2, 1, 0)); xk = float(cong_vo(KU)); deform(kh, lambda P, N: P + (xk, 0, 0)); deform(kh, lambda P, N: P + N * (.00012 * fbm(P, 110, 3))[:, None]); mon(kh); kh.data.materials.append(sg); D, LO = ku(9, 8); kl_ = tam_lo("ku_l", D, LO, lambda P, d: np.full(len(P), .0054), truc=(2, 1, 0), thap=True); deform(kl_, lambda P, N: P + (xk, 0, 0))
    # sageo: luon qua kurikata, quan 3 vong, nut o mat ngoai, hai vong no va hai duoi day
    Q = CVO / 4; t = np.linspace(0, 1, 300); quan = dai_vo("sg_h", np.stack([Q + t * 3.0 * CVO, SG0 + .0045 + (SG1 - SG0 - .009) * t], 1), .0046, .0016, .0002, mat=lu); tq_ = np.linspace(-1, 1, 90); sgk = np.stack([Q + tq_ * .43 * CVO, KU + (SG0 + .0030 - KU) * ss(.12, .98, np.abs(tq_)), .0004 + .0035 * np.exp(-(tq_ / .30) ** 2) - .0030 * ss(.90, 1., np.abs(tq_))], 1); qua = dai_vo("sgk_h", sgk[:, :2], .0042, .0014, sgk[:, 2], mat=lu); ZN = .1155
    def duong(P, n=160): return spline(np.asarray(P, float), n)
    d1 = duong([(Q + .002, ZN, .0030), (Q + .006, ZN + .014, .0032), (Q + .0125, ZN + .040, .0030), (Q + .0165, ZN + .075, .0034), (Q + .0215, ZN + .112, .0030), (Q + .0225, ZN + .150, .0030)]); d2 = duong([(Q - .001, ZN, .0030), (Q - .004, ZN + .012, .0040), (Q + .0005, ZN + .034, .0036), (Q + .0060, ZN + .060, .0046), (Q + .0085, ZN + .088, .0032), (Q + .0125, ZN + .112, .0032)])
    def no(s, l, r): a = np.linspace(0, 2 * PI, 90); rr = np.sin(a / 2) ** .8; return np.stack([Q + s * (rr * l * np.cos((a - PI) * .33)), ZN + rr * l * np.sin((a - PI) * .33) * 1.3 + r * rr, .0036 + .0028 * np.sin(a / 2) + .0006 * (a > PI)], 1)
    n1, n2 = no(1, .021, .010), no(-1, .019, .007); duoi = [dai_vo("d%d_h" % i, q[:, :2], .0042, .0015, q[:, 2], mat=lu) for i, q in enumerate((d1, d2, n1, n2))]; nt = ellipsoid("nut_h", tren_vo(Q + .0005, ZN, .0052), (.0085, .0042, .0068), seg=120); P = verts(nt); c = tren_vo(Q + .0005, ZN, .0052); q = (P - c) / (.0085, .0042, .0068); nep = np.abs(np.sin((q[:, 0] * 1.1 + q[:, 2] * .7) * 4.2)) ** .5; br = np.abs(np.sin(PI * ((P[:, 0] - P[:, 2]) / .0019))) ** .6; deform(nt, lambda P, N: P + N * (-.0011 * (1 - nep) + .00025 * (br - .5))[:, None]); bom = None; mon(nt, nho=1.8, to=6., them=(1 - nep) * .7); nt.data.materials.append(lu); tua = []
    for i, q in enumerate((d1, d2)):          # dau day xo thanh tua ngan
        p0, p1 = tren_vo(q[-4, 0], q[-4, 1], q[-4, 2] + .0006), tren_vo(q[-1, 0], q[-1, 1], q[-1, 2] + .0006); h_ = nm(p1 - p0); R = np.random.default_rng(3 + i); b = nm(np.cross(h_, p1 - (cong_vo(p1[2]), 0, p1[2])))
        for _ in range(22): w = R.uniform(-1, 1); a = p1 + b * .0038 * w; e = a + h_ * R.uniform(.010, .017) + b * .0035 * (w + R.normal() * .5); o_ = tube("s", spline([a - h_ * .002, (a + e) / 2 + R.normal(size=3) * .0006, e], 12), np.linspace(.00062, .0003, 12), 6); mon(o_, nho=1.2, to=2.); o_.data.materials.append(lu); tua.append(o_)
    # ------------------------------------------------ ban thap
    N_ = 22; ds = lambda D: np.stack([vong_vo(q, d, N_) for q, d in D]); than = [(.0290, -.0120), (.0290, -.0058), (-.0010, -.0056), (-.0016, -.0008), (.0004, .0014), (.0128, .0014), (.0138, .0000), (.052, 0), (SG0 - .0006, 0), (SG0 + .0004, .0016), (SG1 - .0004, .0016), (SG1 + .0006, 0), (DA0 - .0004, 0), (DA0 + .0006, .0016), (DA0 + .085, .0020), (DA1 - .0006, .0016), (DA1 + .0004, 0), (.49, 0), (.63, 0), (.765, 0), (ZKO + .001, .0002), (ZKO + .0018, .0011), (LV - .030, .0012), (LV - .0012, .0011)]; X = ds(than); c = np.array([cong_vo(LV), 0]); E = [np.column_stack([c + (X[-1][:, :2] - c) * k_, np.full(N_, z_)]) for k_, z_ in ((.90, LV + .0012), (.52, LV + .0021))]; lo = sac(vo("than_l", np.concatenate([X, np.stack(E)]), nap=True), 50); lo["trong"] = 2
    qh = lambda q, n=9: np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(q)), q[:, i]) for i in range(3)], 1); dl = []
    for i, (q, n) in enumerate(((d1, 16), (d2, 15), (n1, 27), (n2, 27))): e = qh(q, n); e = np.vstack([e, e[-1] + (e[-1] - e[-2]) * .55]) if i < 2 else e; dl.append(dai_vo("dl%d" % i, e[:, :2], .0043, .0015, e[:, 2], m=len(e), thap=True))
    qn = qh(sgk, 27); dl.append(dai_vo("dl5", qn[:, :2], .0043, .0015, qn[:, 2] + .0001, m=27, thap=True)); nl = ellipsoid("nut_l", tren_vo(Q + .0005, ZN, .0052), (.0082, .0040, .0065), seg=8); nl.data.uv_layers.new(name="UVMap"); unwrap(nl, 80); nl.data.uv_layers.active.name = "UVMap"
    nhom("vo", [lo], [o, k, lt, vk, kj, dq, lot, *chi, quan], .82); nhom("vo", [kl_], [kh], 1.); nhom("vo", [dl[0]], [duoi[0]] + tua[:22], 1.); nhom("vo", [dl[1], dl[4]], [duoi[1], qua] + tua[22:], 1.); nhom("vo", dl[2:4], duoi[2:4], .9); nhom("vo", [nl], [nt], 1.)


# ================================================================== 3. KHIEN TRON
RK, DK, VM = KHIEN_TRON["r"], KHIEN_TRON["day"], KHIEN_TRON["vom"]; RD = RK - .0085; RT = .0088          # RD: tam day thung om vanh, RT: ban kinh day
mt_ = lambda r: VM * (r / RK) ** 2                                        # mat truoc: y cua mat ngoai (dinh vom o y = 0, lui dan ve phia nguoi)
ms_ = lambda r: mt_(r) + DK - .0035 * ss(.16, RK, r)                       # mat sau
TAM = np.array([-.2372, -.1660, -.0975, -.0270, .0385, .1090, .1715, .2372]); GZ = (.132, 0., -.132)          # mep cac tam van; do cao ba nep sat sau lung, nep giua do tay cam
YT, RT_, XM, XC, XD = QUAI["cao"], .0130, .0662, .150, (.108, .136)          # tay cam nam ngang (truc x) qua dung tam khien: cach dinh vom mat truoc, ban kinh thanh go, x cua hai ma sat, dau chan ma, hai dinh tan moi chan. Nam tay om vua thanh go nay (khung.QUAI["nam"]), lung ban tay cach mat go 4 mm


def van_go():
    """Bay tam van day, moi tam mot sac, mot do lech, mep me, tho noi, hai vet chem."""
    mt = go_khien(); R = np.random.default_rng(17); r = []; RV = RD - .0015
    for i, (a, b) in enumerate(zip(TAM, TAM[1:])):
        a, b = a + .0006, b - .0006; n1, n2, nz = 74, 46, 470; e = .0022; u = np.r_[a, a + e * (1 - np.cos(np.linspace(.15, PI / 2, 5))), np.linspace(a + e, b - e, n1)[1:-1], b - e * (1 - np.cos(np.linspace(PI / 2, .15, 5))), b]; x = np.r_[u, np.linspace(b - .0008, a + .0008, n2)]; truoc = np.r_[np.ones(len(u)), np.zeros(n2)]; zm = np.sqrt(np.maximum(RV ** 2 - np.maximum(np.abs(x), 0) ** 2, .0004)); zm = np.minimum(zm, np.sqrt(max(RV ** 2 - min(a * a, b * b) * (a * b > 0), .0004)))
        t = np.sin(np.linspace(-PI / 2, PI / 2, nz)) * .35 + np.linspace(-1, 1, nz) * .65; lo_, hi_ = R.uniform(-.004, 0), R.uniform(-.004, 0); Z = t[:, None] * zm[None]; X = np.broadcast_to(x, Z.shape).copy(); rr = np.hypot(X, Z); c = (a + b) / 2; w = b - a; lech = R.uniform(-.0010, .0010); ng = R.uniform(-.0012, .0012); cup = R.uniform(.0003, .0011); q = (X - c) / w
        canh = np.minimum(X - a, b - X); bo = np.where(truoc[None] > 0, .0022 * (1 - np.sqrt(np.clip(1 - (1 - np.clip(canh / .0024, 0, 1)) ** 2, 0, 1))), .0008 * np.clip(1 - canh / .002, 0, 1)); yt = mt_(rr) + lech + ng * q * 2 + cup * (4 * q * q - .3) + bo; ys = ms_(rr) + lech * .5 - bo; Y = np.where(truoc[None] > 0, yt, ys); o = vo("van%d" % i, np.stack([X, Y, Z], 2), nap=True); P, N = verts(o), normals(o); f = N[:, 1] < -.3; s = N[:, 1] > .3; P5 = P + (i * 3.1, 0, i * 1.7)
        tho = fbm(P5 * (1, .5, .045), 210, 4, .6, seed=i); to = fbm(P5 * (1, .5, .07), 46, 3, seed=i + 9); rn = ridged(P5 * (1, .4, .05), 75, 3, seed=i + 4); nt = np.zeros(len(P)); tr = np.zeros(len(P))          # nut ne dai doc tho, mot hai cho bat dau tu dau tam
        for _ in range(3 + i % 2): x0, zc, l, wd = R.uniform(a + .008, b - .008), R.choice([-1, 1]) * R.uniform(.05, .20), R.uniform(.035, .11), R.uniform(.0005, .0012); d = np.abs(P[:, 0] - x0 - .0022 * fbm(P * (0, 0, 1) + (0, i, 0), 26, 3, seed=i)) / (wd * np.sqrt(np.clip(1 - ((P[:, 2] - zc) / l) ** 2, 1e-4, 1))); nt = np.maximum(nt, ss(1.3, .2, d) * (np.abs(P[:, 2] - zc) < l))
        nh = [((-.155, 0, .062), (-.075, 0, .128)), ((.108, 0, -.052), (.196, 0, .004)), ((-.110, 0, -.168), (-.035, 0, -.132)), ((.120, 0, -.120), (.165, 0, -.062))]; h, sg = chem(P * (1, 0, 1), [(*q, k_) for q, k_ in zip(nh, (1., .8, .7, .6))], .0016); md = np.min([np.hypot(P[:, 0] - x0, (P[:, 2] - z0) * .55) / r0 for x0, z0, r0 in ((-.062, .155, .009), (.083, -.022, .008), (.140, .070, .007), (-.128, -.066, .0085), (.005, -.175, .007))], 0); mat = np.exp(-md ** 2) * (1 - .6 * np.exp(-((md - .9) / .2) ** 2)); vong = np.cos(md * 9) * np.exp(-(md / 2.2) ** 2)
        H = .00075 * tho + .0011 * to - .0011 * rn - .0032 * nt * (f | s) + np.where(f, .0022 * h, 0) + .0009 * mat + .00026 * vong - .0025 * np.clip(-mop(P, N, 5, (.008, .018), seed=30 + i), 0, 1) * f * .6; me = ss(.0035, 0, np.minimum(P[:, 0] - a, b - P[:, 0])) * ss(.25, .65, fbm(P5 * (.3, 1, 1), 32, 4, seed=i + 2)); H = H - .0035 * me * f; deform(o, lambda P, N: P + N * H[:, None])
        gi = np.zeros(len(P))
        for x0, z0 in dinh_truoc(): dx, dz = np.abs(P[:, 0] - x0), z0 - P[:, 2]; gi = np.maximum(gi, np.exp(-(dx / .0042) ** 2) * np.where(dz > 0, np.exp(-dz / .030), np.exp(-(dz / .005) ** 2)) + .8 * np.exp(-((dx ** 2 + dz ** 2) / .0078 ** 2)))
        paint(o, "gi_", (gi * f * .95).clip(0, 1)); paint(o, "truoc_", f * 1. + (~f & ~s) * .5); paint(o, "tam_", np.full(len(P), [.35, .72, .48, .85, .30, .66, .50][i])); mon(o, nho=2., to=7., canh=.85, them=nt * .9); c_ = np.empty(len(P) * 4, np.float32); A_ = o.data.color_attributes["mon"]; A_.data.foreach_get("color", c_); c_ = c_.reshape(-1, 4); dm = np.minimum(P[:, 0] - a, b - P[:, 0]); c_[:, 0] *= np.where(f, 1., ss(.0045, .0005, dm) * .5); c_[:, 1] *= np.where(f, 1., .7); c_[:, 0] = np.maximum(c_[:, 0], sg * f * .7); A_.data.foreach_set("color", c_.ravel()); o.data.materials.append(mt); r.append(o)
    for sau in (0, 1):          # lot toi sau khe giua cac tam de tia nuong khong lot qua
        q = np.array([.002, .06, .12, .18, RV - .002]); g = np.linspace(0, 2 * PI, 60, False); X = np.stack([np.stack([k * np.sin(g), np.full(60, float(ms_(k) - .0030 if sau else mt_(k) + .0036)), -k * np.cos(g)], 1) for k in q]); w = vo("lot%d" % sau, X, nap=False, kin=True)
        if normals(w)[:, 1].mean() * (1 if sau else -1) < 0: w.data.flip_normals()
        w.data.materials.append(lot_toi("LotKhien", "#0D0906")); r.append(w)
    return r


def dinh_truoc():
    """(x, z) cac dinh THAT o mat truoc: hang giua thay bang cac dinh tan cua chan ma sat."""
    return [(x, z) for z in GZ for x in dinh_x(z) if z != GZ[1] or abs(x) > XC + .02] + [(h * x, GZ[1]) for h in (1, -1) for x in XD]
dinh_x = lambda z0: [(a + b) / 2 + .004 * math.sin(i * 2.3 + z0 * 40) for i, (a, b) in enumerate(zip(TAM, TAM[1:])) if math.hypot((a + b) / 2, z0) < .212]
def phap_sau(x, z): r = math.hypot(x, z); g = 2 * VM * r / RK ** 2; return don(V(-g * x / max(r, 1e-6), 1, -g * z / max(r, 1e-6)))


def nep_sat(z0, thap=False, seed=0):
    """Nep sat det om mat sau, hai dau vat tron."""
    L = math.sqrt((RD - .016) ** 2 - z0 ** 2); m, W, D = (9, .0122, .0036) if thap else (260, .0122, .0036); x = np.array([-L, -L + .25 * W, -L + W, -L * .5, 0, L * .5, L - W, L - .25 * W, L]) if thap else np.linspace(-L, L, m); w = W * np.sqrt(np.clip(1 - (np.clip(np.abs(x) - (L - W), 0, W) / W) ** 2, .10 if thap else .02, 1)); pf = [(-1, -.35), (-1, 1), (1, 1), (1, -.35)] if thap else [(-1, -.35), (-1, .55), (-.97, .85), (-.90, 1)] + [(k, 1) for k in np.linspace(-.8, .8, 22)] + [(.90, 1), (.97, .85), (1, .55), (1, -.35)]
    Z = z0 + w[:, None] * np.array([p for p, _ in pf])[None]; X = x[:, None].repeat(len(pf), 1); Y = ms_(np.hypot(X, z0)) + D * np.array([q for _, q in pf])[None] + .0006; o = vo("nep", np.stack([X, Y, Z], 2), kin=thap, nap=thap); P, N = verts(o), normals(o)
    if not thap and N[:, 1].sum() < 0: o.data.flip_normals()
    if thap:
        return sac(o, 50)
    P, N = verts(o), normals(o); h, s = vet_chem(P, N, 7, (.02, .05), .0009, 3 + seed); deform(o, lambda P, N: P + N * (.00045 * bua(P, 75, seed) + .0003 * fbm(P, 60, 4, seed=seed) + .0005 * h)[:, None]); ve_gi(o, W - np.abs(P[:, 2] - z0), np.array([(x0, ms_(math.hypot(x0, z0)) + D, z0) for x0 in dinh_x(z0)]), rong=.006, r=.012, seed=seed); mon(o); o.data.materials.append(bpy.data.materials.get("SatKhien") or kim("SatKhien", ("#2E2A27", "#57504A", "#A0968B"), (.50, .70), .9, gi=.46, ban=.45, k=.4)); return o


DT, BT = .0044, .020                                                    # ma sat: be day, be rong (met)
yc_ = lambda x: float(ms_(abs(x))) + .0042 + DT / 2                       # chan ma nam tren nep sat giua: y cua giua be day
def duong_ma(s, n):
    """Duong giua be day cua ma sat ben s (-1, 1) trong mat phang (x, y): dau tron tren dau thanh go, thang xuong, be ngang ra ngoai, chan nam doc nep sat giua."""
    P = np.array([(XM, YT + .0165), (XM, YT), (XM, .046), (XM + .0006, .033), (XM + .0050, .0255), (XM + .0140, yc_(XM + .014)), (XM + .028, yc_(XM + .028)), (XM + .055, yc_(XM + .055)), (XC, yc_(XC))]); P = spline(np.c_[P, 0 * P[:, 0]], n)[:, :2] if n > 20 else P; return P * (s, 1)


def ma_sat(s, thap=False):
    """Ma sat ren: dai det uon goc, hai dau vat tron."""
    P = duong_ma(s, 9 if thap else 240); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]; N = np.stack([-T[:, 1], T[:, 0]], 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; d = np.minimum(L, L[-1] - L); w = BT / 2 * (np.sqrt(np.clip(1 - (np.clip(BT / 2 - d, 0, BT / 2) / (BT / 2)) ** 2, .06, 1)) if not thap else np.where(d < 1e-6, .55, 1.)); v = oval(1, 1, 44, 7.) if not thap else np.array([(1, 1), (-1, 1), (-1, -1), (1, -1)], float)
    X = np.stack([P[:, None, 0] + N[:, None, 0] * v[None, :, 0] * DT / 2, P[:, None, 1] + N[:, None, 1] * v[None, :, 0] * DT / 2, w[:, None] * v[None, :, 1]], 2); o = vo("ma%d" % s, X, nap=True)
    if thap: return sac(o, 40)
    P3, N3 = verts(o), normals(o); h, _ = vet_chem(P3, N3, 4, (.01, .03), .0007, 9 + s); deform(o, lambda P, N: P + N * (.00050 * bua(P, 85, 5 + s) + .00025 * fbm(P, 70, 4, seed=5 + s) + .0004 * h)[:, None]); ve_gi(o, None, np.array([(s * x, yc_(x) + DT / 2, 0) for x in XD] + [(s * XM, YT, 0)]), r=.011, seed=s + 2); mon(o); o.data.materials.append(bpy.data.materials["SatKhien"]); return o


def thanh_go(thap=False):
    """Thanh go tien tron kep giua hai ma sat, hai dau bit dai sat: rieng phan go va phan dai."""
    a = XM - DT / 2; x = np.array([-a, -a + .0015, -.0520, -.0512, -.026, 0, .026, .0512, .0520, a - .0015, a]) if thap else np.linspace(-a, a, 320); g = lambda q: RT_ * (1 + .045 * np.cos(np.clip(q / .052, -1, 1) * PI / 2)) - .0006
    if thap: r = np.where(np.abs(x) > .0516, RT_ + .0016, g(x)); t = np.linspace(0, 2 * PI, 12, False); return sac(vo("tc_l", np.stack([x[:, None].repeat(12, 1), YT + r[:, None] * np.cos(t), r[:, None] * np.sin(t)], 2), nap=False), 55)
    t = np.linspace(0, 2 * PI, 120, False); o = vo("tc_h", np.stack([x[:, None].repeat(120, 1), YT + g(x)[:, None] * np.cos(t), g(x)[:, None] * np.sin(t)], 2), nap=False); P, N = verts(o), normals(o); q = P + (2.3, .7, .4); deform(o, lambda P, N: P + N * (.00030 * fbm(q * (.06, 1, 1), 260, 4, .6, seed=3) + .00035 * fbm(q * (.1, 1, 1), 60, 3, seed=8) - .00045 * ridged(q * (.05, 1, 1), 110, 3, seed=6))[:, None]); mon(o, nho=1.6, to=5.); o.data.materials.append(VL.go("GoTayCam", van=(1, 15, 15), sang=1.9, ban=.15)); r = [o]
    for s in (-1, 1): u = np.array([(.0514, -.002), (.0516, .0012), (.0524, .0018), (.0560, .0019), (.0600, .0018), (a, .0014)]); u = spline(np.c_[u, 0 * u[:, 0]], 40)[:, :2]; b = vo("dai%d" % s, np.stack([s * u[:, :1].repeat(120, 1), YT + (RT_ + u[:, 1])[:, None] * np.cos(t), (RT_ + u[:, 1])[:, None] * np.sin(t)], 2), nap=False); deform(b, lambda P, N: P + N * (.00022 * bua(P, 110, 4 + s))[:, None]); ve_gi(b, None, np.array([(s * XM, YT - .012, 0)]), r=.008, seed=7 + s); mon(b); b.data.materials.append(bpy.data.materials["SatKhien"]); r.append(b)
    return r


def dung_khien():
    vg = van_go(); day = VL.day_thung("ThungVanh", ban=.35, tam=("#241E18", "#564A39", "#857760")); day2 = VL.day_thung("ThungBuoc", ban=.30, tam=("#1C1712", "#4A3E2E", "#756649")); yv = (float(mt_(RD)) + float(ms_(RD))) / 2; t = np.linspace(0, 2 * PI, 241); vanh = np.stack([RD * np.sin(t), 0 * t + yv, -RD * np.cos(t)], 1); rh = soi_ben("vanh_h", vanh, RT, soi=3, buoc=.040, mat=day, kin=True, up=(0, 1, 0)); bu = []
    for i in range(30):          # day nho buoc vanh vao mep van: qua lo khoan o r = .213
        g = 2 * PI * (i + .5) / 30 + .02 * math.sin(i * 7.); rl = RD - .0245
        for e in (-.0021, .0021): p = np.array([(rl + .001, mt_(rl) + .005), (rl, mt_(rl) - .0002), (rl + .007, mt_(rl) - .0011), (RD - .006, yv - RT - .0004), (RD + .002, yv - RT - .0012), (RD + RT + .0008, yv), (RD + .002, yv + RT + .0012), (RD - .006, yv + RT + .0006), (rl + .007, ms_(rl) + .0011), (rl, ms_(rl) + .0002), (rl + .001, ms_(rl) - .005)]); p = spline(p, 46); g2 = g + e / p[:, 0] + .006 * np.linspace(-1, 1, 46); o = tube("b", np.stack([p[:, 0] * np.sin(g2), p[:, 1], -p[:, 0] * np.cos(g2)], 1), .00165, 8); bom_uv(o); mon(o, nho=1.3, to=3.); o.data.materials.append(day2); bu.append(o)
    bu = join(bu, "buoc_h"); nep = [nep_sat(z, seed=i) for i, z in enumerate(GZ)]; ds = bpy.data.materials["SatKhien"]
    Cs = [(x, float(ms_(math.hypot(x, z))) + .0040, z) for z in GZ for x in dinh_x(z)]; ks = [x for x in range(len(Cs)) if Cs[x][2] != GZ[1] or abs(Cs[x][0]) > XC + .02]; Cs = np.array(Cs)[ks]; Cf = np.array([(x, float(mt_(math.hypot(x, z))) + .0002, z) for x, z in dinh_truoc()]); nf = np.array([-phap_sau(x, z) for x, _, z in Cf]); dt = dinh_tan("dt_h", Cf, nf, .0058, .55, ds); dsau = dinh_tan("ds_h", Cs, np.array([phap_sau(x, z) for x, _, z in Cs]), .0044, .45, ds)
    # ban thap: hai mat dia + vanh
    def dia(y, sau):
        n = 60; R = np.array([.0, .085, .165, RD - .001]); g = np.linspace(0, 2 * PI, n + 1); X = np.stack([np.stack([r * np.sin(g), np.full(n + 1, float(y(r))), -r * np.cos(g)], 1) for r in R]); U = np.stack([X[..., 0], X[..., 2]], 2); X, U = (X, U) if not sau else (X[:, ::-1], U[:, ::-1] * (-1, 1)); return X, U
    Xa, Ua = dia(mt_, False); Xb, Ub = dia(ms_, True); da_, db = han("dia_t", [(Xa, Ua)], goc=None), han("dia_s", [(Xb, Ub)], goc=None)
    for o_, s in ((da_, -1), (db, 1)):
        if normals(o_)[:, 1].mean() * s < 0: o_.data.flip_normals()
    n, k, cung = 60, 7, 5; g = np.linspace(0, 2 * PI, n + 1); b = np.linspace(0, 2 * PI, k + 1) + PI / 2; X = np.stack([np.stack([(RD + RT * 1.02 * math.cos(q)) * np.sin(g), np.full(n + 1, yv + RT * 1.02 * math.sin(q)), -(RD + RT * 1.02 * math.cos(q)) * np.cos(g)], 1) for q in b], 1); X[:, -1] = X[:, 0]; X[-1] = X[0]; M = []
    N = np.cross(X[:-1, 1:] - X[:-1, :-1], X[1:, :-1] - X[:-1, :-1]); c0 = np.stack([RD * np.sin(g), 0 * g + yv, -RD * np.cos(g)], 1)[:-1, None]; X = X if (N * (X[:-1, :-1] - c0)).sum() > 0 else X[:, ::-1]
    for i in range(cung): Y = X[i * n // cung:(i + 1) * n // cung + 1]; M.append((Y, dai_uv(Y) + (0, i * .07)))
    vl = han("vanh_l", M, goc=None); nhom("khien", [da_, db, vl] + [nep_sat(z, True) for z in GZ], vg + [rh, bu, dt, dsau] + nep, .80)
    # tay cam o dung giua khien: thanh go tron, hai ma sat, dinh tan xuyen qua van
    tan = np.array([(h * x, yc_(x) + DT / 2, 0) for h in (-1, 1) for x in XD] + [(h * (XM + DT / 2), YT, 0) for h in (-1, 1)]); pt = np.array([phap_sau(x, 0) for x, _, _ in tan[:-2]] + [(-1, 0, 0), (1, 0, 0)])
    nhom("khien", [thanh_go(True)], thanh_go(), 1.15); nhom("khien", [ma_sat(h, True) for h in (-1, 1)], [ma_sat(h) for h in (-1, 1)] + [dinh_tan("dm_h", tan, pt, .0052, .5, ds)], 1.)


# ================================================================== nuong chung mot bo anh, tach ba mon, dat vao the goc
def ti_le(o, k):
    """Dua UV ve ti le k (o UV / met), giu nguyen hinh manh."""
    me = o.data; me.calc_loop_triangles(); n = len(me.loop_triangles); vi, li = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32); me.loop_triangles.foreach_get("vertices", vi); me.loop_triangles.foreach_get("loops", li); u = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2)
    P, Q = verts(o)[vi].reshape(-1, 3, 3), u[li].reshape(-1, 3, 2).astype(float); a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum(); e, f = Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]; b = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum(); me.uv_layers.active.data.foreach_set("uv", (u * k * math.sqrt(a / max(b, 1e-12))).astype(np.float32).ravel()); return o


def xep(lo):
    """Xep UV: thu vai cach xep cua Blender, giu cach phu kin nhat. Tra ve phan dien tich da phu."""
    me = lo.data; k = len(me.loops); me.calc_loop_triangles(); li = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", li); tot = (0, None); u0 = np.empty(k * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u0)
    for q in bpy.context.view_layer.objects: q.select_set(False)
    lo.select_set(True); bpy.context.view_layer.objects.active = lo
    for sm in ("CONCAVE", "AABB"):
        for rm in ("CARDINAL",):          # khong xoay cheo: soi luoi manh (song kiem, mep dai) nam cheo luoi diem anh se rang cua
            me.uv_layers.active.data.foreach_set("uv", u0); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=.0030, rotate=True, rotate_method=rm, shape_method=sm); bpy.ops.object.mode_set(mode="OBJECT"); u = np.empty(k * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); q = u.reshape(-1, 2)[li].reshape(-1, 3, 2); e, f = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; dt = float(np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum() / 2); print("   xep", sm, rm, round(dt, 3)); tot = max(tot, (dt, u), key=lambda t: t[0])
    me.uv_layers.active.data.foreach_set("uv", tot[1]); return tot[0]


def nuong_anh(low, highs, ten, size, cage, ao, mau=4):
    """Nhu bake() cua bo_dung nhung nhanh hon tren may yeu: nham + kim loai chung mot luot, AO dung vat lieu tron (khong phai tinh lai hang chuc lop nhieu cho moi tia)."""
    s = bpy.context.scene; s.render.engine = "CYCLES"; s.cycles.device = "CPU"; s.cycles.use_denoising = False; s.render.threads_mode = "FIXED"; s.render.threads = 5; t0 = time.time(); mats = {m for h in highs for m in h.data.materials if m}; B = s.render.bake; B.use_selected_to_active = True; B.cage_extrusion = cage; B.max_ray_distance = .0085; B.margin = 12; B.margin_type = "EXTEND"
    tgt = bpy.data.materials.new("_bake"); tgt.use_nodes = True; low.data.materials.clear(); low.data.materials.append(tgt); low.data.polygons.foreach_set("material_index", [0] * len(low.data.polygons)); node = tgt.node_tree.nodes.new("ShaderNodeTexImage"); tgt.node_tree.nodes.active = node
    for o in s.objects: o.select_set(o in highs or o == low)
    bpy.context.view_layer.objects.active = low

    for m in mats: m.cycles.emission_sampling = "NONE"          # khong thi Cycles coi 3 trieu tam giac phat sang la den, dung cay den mat nhieu phut

    def go(kind, hau, n, data=True): i = BD._img(ten + hau, size, data); node.image = i; s.cycles.samples = n; bpy.ops.object.bake(type=kind, use_clear=True); print("   nuong", hau, "%.0fs" % (time.time() - t0)); return i
    def emit(lay_, hau, data):
        keep = []
        for m in mats: t = m.node_tree; p = next(x for x in t.nodes if x.type == "BSDF_PRINCIPLED"); o = next(x for x in t.nodes if x.type == "OUTPUT_MATERIAL"); e = t.nodes.new("ShaderNodeEmission"); moi = lay_(t, p, e); t.links.new(e.outputs[0], o.inputs[0]); keep.append((t, p, o, [e] + moi))
        i = go("EMIT", hau, mau, data)
        for t, p, o, ds in keep: t.links.new(p.outputs[0], o.inputs[0]); [t.nodes.remove(x) for x in ds]
        return i
    noi = lambda t, q, v: t.links.new(q.links[0].from_socket, v) if q.is_linked else setattr(v, "default_value", q.default_value)
    def m1(t, p, e): noi(t, p.inputs["Base Color"], e.inputs[0]); return []
    def m2(t, p, e): c = t.nodes.new("ShaderNodeCombineColor"); noi(t, p.inputs["Roughness"], c.inputs[1]); noi(t, p.inputs["Metallic"], c.inputs[2]); t.links.new(c.outputs[0], e.inputs[0]); return [c]
    D = lambda h: os.path.join(TEX, ten + h + ".png"); save_png(emit(m1, "_BC", False), D("_BC")); nn = go("NORMAL", "_N", mau); print("   normal nguoc (b < .4): %.3f%% anh" % (100 * (pixels(nn)[..., 2] < .4).mean())); q_ = pixels(nn).copy(); x_ = q_[..., 2] < .49; q_[x_, :3] = (.5, .5, 1.); nn.pixels.foreach_set(q_.ravel()); save_png(nn, D("_N"))
    # (o tren) thanh lo hep hon long nuong: tia di tu trong khoi ra, z < 0: lay phap tuyen phang
    rm = pixels(emit(m2, "_rm", True)).copy(); tron = Nut("_tron").xong((.8, .8, .8), .9); cu = [(h, list(h.data.materials)) for h in highs]
    for h, _ in cu: [h.data.materials.__setitem__(k, tron) for k in range(len(h.data.materials))]
    s.world = s.world or bpy.data.worlds.new("w"); a = pixels(go("AO", "_ao", ao))[..., 0].copy()
    for h, ds in cu: [h.data.materials.__setitem__(k, m) for k, m in enumerate(ds)]
    i = BD._img(ten + "_ORM", size, True); rm[..., 0] = a; rm[..., 3] = 1; i.pixels.foreach_set(rm.ravel()); save_png(i, D("_ORM")); B.use_selected_to_active = False; low.data.materials.clear(); low.data.materials.append(game_material(ten)); low.data.update(); print("NUONG %s %d trong %.0fs" % (ten, size, time.time() - t0))


def nuong(size, cage=.0040):
    L, H = [], []; so = ["kiem", "vo", "khien"]
    for i, g in enumerate(G):
        for o in g["lo"]:
            ti_le(o, g["k"]); n = len(o.data.vertices); [o.data.attributes.new(a, "FLOAT", "POINT").data.foreach_set("value", np.full(n, x, np.float32)) for a, x in (("lech_", i * 1.6), ("mon_id", so.index(g["mon"])))]; o.data.materials.clear(); deform(o, lambda P, N: P + (i * 1.6, 0, 0)); L.append(o)
        for o in g["hi"]: o.location.x += i * 1.6; H.append(o)
    lo = join(L, "vu_khi"); bpy.context.view_layer.update(); ph = xep(lo); me = lo.data; print("thap %d, cao %d tam giac, phu UV %.2f" % (tris(lo), sum(tris(o) for o in H), ph))
    if "--xep" in AR: sys.exit(0)
    nuong_anh(lo, H, "vu_khi", size, cage, 40 if size > 1500 else 12, 6 if size > 1500 else 2); x, k = (np.empty(len(lo.data.vertices), np.float32) for _ in "ab"); lo.data.attributes["lech_"].data.foreach_get("value", x); lo.data.attributes["mon_id"].data.foreach_get("value", k); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); ra = []
    for i, m in enumerate(so):
        if not (np.abs(k - i) < .5).any(): continue
        o = copy(lo, TEN[m]); o.data.name = TEN[m]; bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[j] for j in np.nonzero(np.abs(k - i) > .5)[0]], context="VERTS"); bm.to_mesh(o.data); bm.free(); [o.data.attributes.remove(o.data.attributes[a]) for a in ("lech_", "mon_id")]; o.data.transform(mt(m)); o.data.update(); rigid(o, XUONG[m]); ra.append(o)
    bpy.data.objects.remove(lo); return ra


def phu_uv(ds, size):
    """Diem anh nao nam trong dao UV cua cac vat ds: mang bool (size, size), hang 0 = duoi cung."""
    r = np.zeros((size, size), bool)
    for o in ds:
        me = o.data; me.calc_loop_triangles(); li = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", li); u = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u)
        for T in u.reshape(-1, 2)[li].reshape(-1, 3, 2).astype(float) * size:
            a, b = np.floor(T.min(0) - .5).astype(int).clip(0, size - 1), np.ceil(T.max(0) + .5).astype(int).clip(1, size); X, Y = np.meshgrid(np.arange(a[0], b[0]) + .5, np.arange(a[1], b[1]) + .5); e = [(T[(i + 1) % 3, 0] - T[i, 0]) * (Y - T[i, 1]) - (T[(i + 1) % 3, 1] - T[i, 1]) * (X - T[i, 0]) for i in range(3)]; L = [np.hypot(*(T[(i + 1) % 3] - T[i])) * .71 for i in range(3)]; r[a[1]:b[1], a[0]:b[0]] |= np.all([q >= -l for q, l in zip(e, L)], 0) | np.all([q <= l for q, l in zip(e, L)], 0)
    return r


def nuong_rieng(mon_, size, cage=.0040):
    """Nuong lai MOT mon bang cach xep UV da luu roi dan vao bo anh da luu; vat va diem anh cua cac mon khac khong doi."""
    cu = {o.name.split(".")[0]: o for o in load_part("vu_khi")}; c = cu.pop(TEN[mon_]); L, H = [], []; vl = c.data.materials[0]
    for i, g in enumerate(G):
        for o in g["lo"]: ti_le(o, g["k"]); o.data.materials.clear(); deform(o, lambda P, N: P + (i * 1.6, 0, 0)); o.data.attributes.new("lech_", "FLOAT", "POINT").data.foreach_set("value", np.full(len(o.data.vertices), i * 1.6, np.float32)); L.append(o)
        for o in g["hi"]: o.location.x += i * 1.6; H.append(o)
    lo = join(L, "moi_"); bpy.context.view_layer.update(); n = len(lo.data.loops); x = np.empty(len(lo.data.vertices), np.float32); lo.data.attributes["lech_"].data.foreach_get("value", x); dv = lambda o: (lambda a: (o.data.loops.foreach_get("vertex_index", a), a)[1])(np.empty(len(o.data.loops), np.int32)); assert n == len(c.data.loops), "luoi doi so canh: phai nuong lai ca bo"
    P0, P1 = verts(c).astype(float)[dv(c)], ((verts(lo) - np.outer(x, (1, 0, 0))) @ KH[mon_][0].T + KH[mon_][1])[dv(lo)]; d = np.linalg.norm(P0 - P1, axis=1); print("   goc luoi khac ban cu (> .05 mm): %d / %d, xa nhat %.2f mm" % ((d > 5e-5).sum(), n, d.max() * 1000)); assert d.max() < .006, "luoi doi cho: phai nuong lai ca bo"
    u = np.empty(n * 2, np.float32); c.data.uv_layers.active.data.foreach_get("uv", u); lo.data.uv_layers.active.data.foreach_set("uv", u)
    A, B = phu_uv([c], size), phu_uv(cu.values(), size); print("   dao UV chong nhau: %d diem anh" % (A & B).sum()); M, K = A & ~B, B.copy()          # vien quanh dao: diem nao gan dao nao hon thi theo dao do
    for _ in range(12):
        no = lambda q: q | np.roll(q, 1, 0) | np.roll(q, -1, 0) | np.roll(q, 1, 1) | np.roll(q, -1, 1); m, k = no(M) & ~K, no(K) & ~M; M, K = M | (m & ~k), K | k
    global TEX; that = TEX; TEX = os.path.join(ANH, "_tam"); os.makedirs(TEX, exist_ok=True); BD.TEX = TEX; nuong_anh(lo, H, "tam_" + mon_, size, cage, 40 if size > 1500 else 12, 6 if size > 1500 else 2); BD.TEX = that; tam, TEX = TEX, that
    for h in ("_BC", "_N", "_ORM"):
        o, q = (bpy.data.images.load(p) for p in (os.path.join(TEX, "vu_khi%s.png" % h), os.path.join(tam, "tam_%s%s.png" % (mon_, h)))); [setattr(i.colorspace_settings, "name", "sRGB" if h == "_BC" else "Non-Color") for i in (o, q)]
        if o.size[0] != size: assert "--thu" in AR, "anh da luu rong %d: nuong cung co" % o.size[0]; o.scale(size, size)
        a = pixels(o).copy(); a[M] = pixels(q)[M]; o.pixels.foreach_set(a.ravel()); save_png(o, os.path.join(ANH, "thu_vu_khi%s.png" % h) if "--thu" in AR else os.path.join(TEX, "vu_khi%s.png" % h))
    lo.data.materials.clear(); lo.data.materials.append(vl); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); lo.data.attributes.remove(lo.data.attributes["lech_"]); bpy.data.meshes.remove(c.data); lo.name = lo.data.name = TEN[mon_]; [setattr(o.data, "name", k) for k, o in cu.items()]; lo.data.transform(mt(mon_)); lo.data.update(); rigid(lo, XUONG[mon_]); [i.reload() for i in bpy.data.images if os.path.basename(i.filepath).startswith("vu_khi_")]; return [lo, *cu.values()]


# ================================================================== chup, do
def goc_nhin(k, c, d): M, o = KH[k]; return dict(center=tuple(o + M @ np.array(c, float)), dir=tuple(M @ np.array(d, float)), theo=XUONG[k])
def chup(ds, px=1000, dau=""):
    K = lambda w, k, c, d, **q: dict(width=w, **goc_nhin(k, c, d), **q); A = dict(kiem=K(1.20, "kiem", (0, 0, .40), (0, 1, 0)), kiem2=K(1.20, "kiem", (0, 0, .40), (.3, -1, .1)), can=K(.27, "kiem", (0, 0, -.05), (.15, 1, .05)), can2=K(.27, "kiem", (0, 0, -.05), (1, .5, -.1)), tsuba=K(.13, "kiem", (0, 0, .07), (.25, .35, 1)), tsuba2=K(.13, "kiem", (0, 0, .06), (.3, .6, -1)), mui=K(.13, "kiem", (float(cong_luoi(ZL - .041)), 0, ZL - .041), (.1, 1, .1)), luoi=K(.16, "kiem", (float(cong_luoi(.45)), 0, .45), (.1, 1, .05)), goc_luoi=K(.15, "kiem", (0, 0, .12), (.1, 1, .2)), kas=K(.07, "kiem", (0, 0, -.155), (.5, .6, -.9)),
             vo=K(1.08, "vo", (.01, 0, .48), (0, 1, 0)), vo2=K(1.08, "vo", (.01, 0, .48), (.5, -1, .1)), mieng=K(.20, "vo", (.005, 0, .07), (.4, 1, -.6)), sageo=K(.24, "vo", (.015, 0, .15), (-.2, 1, 0)), kojiri=K(.20, "vo", (.005, 0, LV - .065), (.3, 1, .35)), da=K(.24, "vo", (.02, 0, .29), (.2, 1, .1)), khien=K(.56, "khien", (0, 0, 0), (0, -1, 0)), khien2=K(.26, "khien", (-.10, 0, .11), (-.35, -1, .25)), khien3=K(.60, "khien", (0, 0, 0), (-.8, -1, .2)), lung=K(.56, "khien", (0, 0, 0), (0, 1, 0)), lung2=K(.50, "khien", (0, .04, .04), (.8, 1, .6)), quai=K(.34, "khien", (0, .04, 0), (.5, 1, .9)), quai2=K(.34, "khien", (0, .04, 0), (.15, .35, 1)))
    for t in ds:
        if t in A: a = dict(A[t]); shoot("vu_khi_" + dau + t, px=px, only=[o for o in bpy.data.objects if o.name.split(".")[0] == TEN[MO[a["theo"]]] or o.get("cao") == MO[a["theo"]]], compare=False, **a)
        else:          # '<the>.<goc>': goc nhin toan than hoac can canh tay
            the, g = t.split("."); G_ = giai(THE[the]); T = dict(tayp=("hand_r", KIEM["tam"]), tayt=("hand_l", TAY["l"]["c"]), hong=("pelvis", V(.20, -.05, 1.0)), hong2=("pelvis", V(.20, -.05, 1.0)))
            if g[:4] in ("tayp", "tayt", "hong"):
                b, c = T[g[:4]]; D = dict(tayp1=(-1, -.3, .2), tayp2=(.5, -.6, .9), tayp3=(1, .2, -.3), tayp4=(-.2, .6, 1), tayt1=(.3, .6, .9), tayt2=(-.9, .4, .5), tayt3=(-.3, .9, -.2), tayt4=(-1, -.2, .1), hong=(1, -.4, .25), hong2=(.3, 1, .3)); R, p = G_[b]; c = p + R @ (c - GOC[b]); shoot("vu_khi_%s%s_%s" % ("sua_" * ("--sua" in AR), the, g), px=px, center=tuple(c), width=.9 if g[:4] == "hong" else .30, dir=D[g], the=the, compare=False)
            else: shoot("vu_khi_%s%s_%s" % ("sua_" * ("--sua" in AR), the, g), g, px=px, the=the, compare=False)


def do_khe():
    """Do khe ho giua ba mon (ban thap da luu) va than nguoi o moi tu the."""
    ds = load_part("vu_khi"); O = {o.name.split(".")[0]: (verts(o), [list(p.vertices) for p in o.data.polygons]) for o in ds}
    for t in ("goc", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay"):
        g = giai(THE[t]); P = np.zeros_like(P_)
        for j, n in enumerate(ON._TEN): R, p = g[n]; P += ON._W[:, j:j + 1] * ((P_ - GOC[n]) @ R.T + p)
        B = BVHTree.FromPolygons(P.tolist(), ON._T.tolist()); tx = [ON._TEN[i] for i in ON._top]
        for n, (Q, _) in O.items():
            b = XUONG[{v: k for k, v in TEN.items()}[n]]; R, p = g[b]; Q = (Q - GOC[b]) @ R.T + p; s, a = [], []
            for q in Q:
                c, nn, f, d = B.find_nearest(Vector(q)); a.append(tx[ON._T[f][0]]); trong = 0
                if d < .05 and (Vector(q) - c) @ nn <= 0:          # xac nhan nam trong bang dem giao cat theo 5 huong (phap tuyen mat gan nhat hay sai o khe ngon tay)
                    for h in ((.3, .5, .8), (-.7, .2, .4), (.1, -.9, .3), (.6, -.3, -.7), (-.4, .6, -.6)):
                        o_, dem = Vector(q), 0; h = Vector(h).normalized()
                        while True:
                            x = B.ray_cast(o_, h)[0]
                            if x is None or dem > 60: break
                            dem += 1; o_ = x + h * 1e-5
                        trong += dem % 2
                s.append(-d if trong >= 3 else d)
            s = np.array(s); i = s.argmin(); xa = [(x, round(1000 * min(v for v, y in zip(s, a) if y == x), 1)) for x in sorted(set(a)) if min(v for v, y in zip(s, a) if y == x) < .004]; print("%-9s %-14s gan nhat %6.1f mm (%s)  z thap nhat %.3f  cham: %s" % (t, n, s[i] * 1000, a[i], Q[:, 2].min(), xa[:12]))


def sua_the():
    """--sua: thu cac so de nghi cho khung.py ngay trong bo nho (khong ghi file): ngon tay phai om vua can oval 30 x 24 tren ban tay nguoi mac dinh, khien xoay quanh phap tuyen cho quai trung truc nam, vo kiem ne dui khi ngoi."""
    N = {**NAM_KIEM, **dict(index=(23.0, 77.2, 32.0, 2.0), middle=(50.5, 65.5, 17.4, 2.5), ring=(70.8, 43.8, 50.4, -1.0), pinky=(81.3, 41.6, 27.9, -6.4), thumb=(2.4, 30.6, 27.7, 10.7, 59.5))}
    for t in ("sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay"): THE[t]["nam"] = {**THE[t]["nam"], "r": N}
    THE["sam_thu"]["khien_u"] = (-.99, -.07, -.14); THE["gio_cao"]["khien_u"] = (-.87, -.30, -.38); THE["sam_ngoi"]["xoay"]["scabbard"] = goc3(x=-20, z=24)


if __name__ == "__main__":
    reset()
    if "--sua" in AR: sua_the()
    if "--do" in AR: do_khe(); sys.exit(0)
    if "--xem" in AR: load_part("vu_khi"); nguoi(); chup(CHUP or ["sam_dung.tq", "sam_thu.tq"]); sys.exit(0)
    for k, f in (("kiem", dung_kiem), ("vo", dung_vo), ("khien", dung_khien)):
        if k in MON: f(); print("%.0fs %s: thap %d, cao %d" % (time.time() - T0, k, sum(tris(o) for g in G if g["mon"] == k for o in g["lo"]), sum(tris(o) for g in G if g["mon"] == k for o in g["hi"])), [(o.name, tris(o)) for g in G if g["mon"] == k for o in g["lo"]], sorted([(tris(o), o.name) for g in G if g["mon"] == k for o in g["hi"]])[-6:])
    if "--cao" in AR or "--thap" in AR:
        xam = Nut("_xam").xong((.45, .43, .40), .5)
        for g in G:
            for ds, an in ((g["lo"], "--thap" not in AR), (g["hi"], "--thap" in AR)):
                for o in ds:
                    o.hide_render = an; o.matrix_world = mt(g["mon"]); rigid(o, XUONG[g["mon"]]); o["cao"] = g["mon"]
                    if ds is g["lo"]: o.data.materials.clear(); o.data.materials.append(xam)
        chup(CHUP or ["kiem", "khien"], dau="thap_" if "--thap" in AR else "cao_"); sys.exit(0)
    co = int(lay("co", ["2048"])[0]); ra = nuong_rieng(CHI, co) if CHI else nuong(co)
    if "--thu" in AR: sys.exit(0)
    finish("vu_khi", ra, 7000)
    for g in G:
        for o in g["hi"]: bpy.data.objects.remove(o)
    bpy.context.view_layer.update(); nguoi(); chup(CHUP or ["kiem", "vo", "khien", "sam_dung.tq", "sam_thu.tq"]); print("%.0fs XONG" % (time.time() - T0))
