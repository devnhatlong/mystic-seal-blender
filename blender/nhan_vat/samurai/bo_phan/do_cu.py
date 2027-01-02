"""Vat lieu do CU dung chung cho giap.py va tay.py (hai bo phan phai khop mau o duong noi vai).          from bo_phan.do_cu import *
  vai_do(ten)                 vai do nau bac mau cua ao trong va ong tay. Goi son_vai(o) truoc do: ghi len ban cao cac thuoc tinh 'phai_' (bac: dinh vai, mat ngoai bap tay), 'toi_' (nach, mo hoi), 'lon_' / 'vua_' (loang), 'ban_' (bui dat ve phia cua tay).
                              Moi thuoc tinh la HAM CUA VI TRI o the goc va doi xung trai / phai, nen hai ben duong noi vai cung mau du nuong vao hai bo anh khac nhau (ong tay phai la ban soi guong cua ong tay trai).
  son_cu(ten)                 son den mon canh lo sat toi; vien cuon ('vang_' = 1) la day xuong ban mot doan, sat mon mot doan ('xuong_' 0..1); 'chem_' = vet chem lo sat.
  sat_cu(ten)                 sat toi mon canh: dinh, khuyen, mu tua.
  xuong_tung_doan(P, seed)    0..1: doan nao cua vien con la xuong ban."""
import numpy as np; from om_nguoi import *; import om_nguoi as ON, vat_lieu as VL
from vat_lieu import nm, Nut, _ct, _anh, _o_anh, _ve_det, _nepv, _nh, _cg, _phu, _xuoc, _mul
VAI_TOI, VAI_NEN, VAI_PHAI = "#150A0B", "#43201F", "#7A4A45"          # khe nep, nen, cho phai
_J, _E, _H = (GOC[k + "_l"] for k in ("upperarm", "lowerarm", "hand")); _a, _f = don(_E - _J), don(_H - _E); _LT = np.linalg.norm(_E - _J)
guong = lambda P: np.asarray(P, float) * (0, 1, 1) + np.abs(np.asarray(P, float)[..., :1]) * (1, 0, 0)          # dua moi diem ve nua TRAI


# ================================================================== vai do: truong bac mau tinh tren luoi 1 cm roi noi suy
_LO, _B, _N3 = np.array([0., -.26, 1.02]), .010, (56, 56, 60); _LUOI = {}


def _truong():
    """Luoi 3 chieu: [phai, toi, ban] tinh tu phap tuyen da gan nhat (lam mem) va vi tri doc canh tay."""
    if "F" in _LUOI: return _LUOI["F"]
    from mathutils.kdtree import KDTree
    k = np.nonzero((P_[:, 2] > .98) & (P_[:, 2] < 1.66) & (P_[:, 0] > -.03) & (P_[:, 0] < .55))[0]; T = KDTree(len(k)); [T.insert(p, i) for i, p in enumerate(P_[k])]; T.balance(); I, J_, K = np.meshgrid(*[np.arange(n) for n in _N3], indexing="ij"); X = _LO + _B * np.stack([I, J_, K], -1).reshape(-1, 3); D = np.empty((len(X), 3)); R = np.empty(len(X))
    for i, x in enumerate(X): h = T.find_n(x, 6); q = np.array([1 / (e[2] + .004) for e in h]); D[i] = (N_[k][[e[1] for e in h]] * q[:, None]).sum(0) / q.sum(); R[i] = h[0][2]
    D = D.reshape(_N3 + (3,))
    for _ in range(3):
        for ax in range(3): Y = np.concatenate([D.take([0], ax), D, D.take([-1], ax)], ax); D = .25 * Y.take(range(0, D.shape[ax]), ax) + .5 * D + .25 * Y.take(range(2, D.shape[ax] + 2), ax)
    N = nm(D.reshape(-1, 3)); w = (X - _J) @ _a; y = (X - _E) @ _f; doc = np.where((w > _LT) | (y > 0), _LT + np.maximum(y, 0), w); tay = ss(-.05, .03, w) * ss(.14, .20, X[:, 0])          # doc: met doc canh tay tu khop vai; tay: 1 tren canh tay, 0 tren than
    len_ = ss(.10, .85, N @ don(V(.15, .10, 1))) * ss(1.36, 1.44, X[:, 2]); ngoai = ss(.05, .90, N @ don(V(.82, .12, .55))); phai = len_ * (1 - tay) + np.maximum(.85 * ngoai, len_ * ss(.16, .02, doc)) * tay * np.interp(doc, [0, .08, .18, .27, .34], [1., .95, .70, .42, .30])
    nach = np.exp(-(np.linalg.norm((X - V(.165, .0, 1.335)) * (1, .8, 1), axis=1) / .075) ** 2); trong = ss(.1, .9, N @ don(V(-.75, -.1, -.66))) * tay; toi = np.maximum(nach * ss(.5, -.3, N[:, 2]), .55 * trong); ban = tay * ss(.17, .33, doc) * (.55 + .45 * ss(.3, -.6, N[:, 2]))
    _LUOI["F"] = np.stack([phai, toi, ban], -1).reshape(_N3 + (3,)); return _LUOI["F"]


def tra_truong(P):
    F = _truong(); u = ((guong(P) - _LO) / _B).clip(0, np.array(_N3) - 1.001); i = u.astype(int); u = u - i; R = 0
    for c in range(8): o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1]); j = i + o; R = R + F[j[:, 0], j[:, 1], j[:, 2]] * np.prod(np.where(o, u, 1 - u), -1)[:, None]
    return R


def son_vai(o, ban=1.):
    """Ghi thuoc tinh mau vai len ban cao o (o the goc)."""
    P = verts(o); Q = guong(P); f, t, b = tra_truong(P).T; l, v = fbm(Q, 6.5, 4, seed=21), fbm(Q, 24, 4, seed=22); vet = fbm(Q * (1, 1, .6), 11, 4, seed=23); f = (f * (.95 + 1.1 * l + .5 * v)).clip(0, 1); paint(o, "phai_", f); paint(o, "toi_", (t * (1 + 1.2 * l)).clip(0, 1)); paint(o, "lon_", (.5 + 1.1 * l).clip(0, 1)); paint(o, "vua_", (.5 + 1.0 * v).clip(0, 1))
    return paint(o, "ban_", (ban * (b * (.75 + 1.5 * vet) + .30 * ss(.18, .42, vet))).clip(0, .85))


def vai_do(ten="VaiDo", det=1, soi=.0012, k=.5, mau=(VAI_TOI, VAI_NEN, VAI_PHAI), chi=("#1A0D0E", "#6B4540")):
    """Vai do nau cu: nen nep gan den, song nep va mat ngoai bac hong xam, soi vai day, bui dat trong khe."""
    n = Nut(ten); c, q = _ct(n); a, b, e = (srgb(x) for x in mau); T, G, O = _anh(n, _o_anh("_det%d" % det, lambda: _ve_det(det)), 1 / (32 * soi), 1 / (32 * soi), (0, 1, 2)); z = _nepv(n); lon, vua, nho = n.attr("lon_"), n.attr("vua_"), n.noise(120, 5, .7); ph = n.attr("phai_")
    m = n.mix(a, b, n.ramp(_cg(n, _nh(n, z, .95), _nh(n, n.mix(lon, vua, .5), .45)), (.38, 0), (.76, 1)))          # ranh nep toi han, nen nau do
    f = _nh(n, ph, n.ramp(_cg(n, _nh(n, z, .75), _nh(n, n.mix(vua, nho, .45), .6)), (.34, .12), (.80, 1.))); m = n.mix(m, e, _nh(n, f, .92)); m = n.mix(m, n.mix(b, e, .75), _nh(n, c, _nh(n, n.ramp(nho, (.35, .2), (.60, .8)), n.mix(.35, .85, ph))))          # cho phai: an theo song nep; canh mon
    m = n.mix(_mul(n, m, .78), _mul(n, m, 1.14), n.ramp(n.mix(G, nho, .35), (.24, 0), (.76, 1))); m = n.mix(_mul(n, m, .52), m, n.ramp(O, (0, 0), (1, 1)))          # sac do tung soi, khe soi
    t = n.math("MAXIMUM", _nh(n, q, .88), _nh(n, n.attr("toi_"), .62)); m = n.mix(m, tuple(x * .55 for x in a), t); sm = n.ramp(n.noise(9, 7, .70, .8), (.54, 0), (.70, 1)); m = n.mix(m, tuple(x * .9 for x in a), _nh(n, sm, .30))
    d = n.attr("chi_"); m = n.mix(m, n.mix(srgb(chi[0]), srgb(chi[1]), nho), _nh(n, d, .9)); m, r, mt = _phu(n, m, n.ramp(nho, (.3, .86), (.7, .96)), 0., q, 0., .30, None); return n.xong(m, r, mt, _cg(n, _nh(n, T, .8), _nh(n, n.mix(nho, n.noise(22, 6, .66, .4), .5), .85)), k, .0009)


# ================================================================== son den, sat, vien cu
def xuong_tung_doan(P, seed=0): return ss(-.05, .07, fbm(guong(P) if seed < 0 else P, 5.5, 3, seed=abs(seed) + 60))


def _vien_cu(n, c, q, xg, vua, nho):
    """(mau, nham, kim loai) cua vien cuon: day xuong ban (xg = 1) hoac sat mon (xg = 0)."""
    s = n.mix(srgb("#2E2B29"), srgb("#4A4744"), n.ramp(n.mix(vua, nho, .45), (.36, 0), (.62, 1))); s = n.mix(s, srgb("#6F6A62"), _nh(n, c, .55)); x = n.mix(srgb("#574F42"), srgb("#8C8370"), n.ramp(n.mix(vua, nho, .4), (.34, 0), (.60, 1))); x = n.mix(x, srgb("#A39A86"), _nh(n, c, .45)); x = n.mix(x, srgb("#3A3127"), _nh(n, n.ramp(n.noise(64, 6, .74, .7), (.52, 0), (.68, 1)), .6))
    m = n.mix(s, x, xg); m = n.mix(m, srgb("#120E0B"), _nh(n, n.ramp(q, (.08, 0), (.75, 1)), .82)); return m, n.mix(.58, .82, xg), n.mix(.55, 0., xg)


def son_cu(ten="SonCu", mon_=.6, ban=.30, k=.24, a="#121217", b="#1B1C22"):
    """Son den cu: bong mo, canh mon lo lop lot nau roi sat toi, mang son bong lon theo 'sut_', xuoc mo; vien theo 'vang_' + 'xuong_'; vet chem 'chem_'; khe ngang 'gap_' (khong ve thi khong doi gi)."""
    n = Nut(ten); c, q = _ct(n); lon, vua, nho = n.noise(11, 5, .6, .5), n.noise(45, 6, .64, .4), n.noise(260, 4, .62); t = n.attr("tong_"); m = n.mix(srgb(a), srgb(b), n.ramp(n.mix(n.mix(lon, vua, .45), t, .30), (.33, 0), (.67, 1))); m = n.mix(m, srgb("#2A2C33"), _nh(n, n.ramp(n.mix(vua, nho, .3), (.52, 0), (.68, 1)), .32))
    x = n.math("MAXIMUM", _xuoc(n, 1.2), _nh(n, _xuoc(n, 2.6), .7)); m = n.mix(m, srgb("#4A4844"), _nh(n, x, .25 + .25 * mon_)); e = _nh(n, c, n.ramp(n.mix(vua, lon, .4), (.40 - .16 * mon_, 0), (.60, 1.))); nau = n.ramp(e, (.06, 0), (.45, 1)); lo = n.ramp(_cg(n, e, _nh(n, n.math("SUBTRACT", nho, .5), .9)), (.50, 0), (.72, 1)); s = n.ramp(_cg(n, n.attr("sut_"), _nh(n, n.math("SUBTRACT", nho, .5), .35)), (.42, 0), (.56, 1)); lo = n.math("MAXIMUM", _nh(n, lo, .35 + .6 * mon_), s); nau = n.math("MAXIMUM", nau, n.ramp(n.attr("sut_"), (.12, 0), (.42, 1)))
    m = n.mix(m, srgb("#2F2723"), _nh(n, nau, .60)); sat = n.mix(n.mix(srgb("#3A2A21"), srgb("#292422"), nho), srgb("#5E5A54"), n.ramp(n.mix(vua, nho, .5), (.40, 0), (.60, 1))); sat = n.mix(sat, srgb("#837D73"), _nh(n, c, .45)); m = n.mix(m, sat, lo); kk = n.ramp(q, (.05, 0), (.6, 1)); m = n.mix(m, srgb("#060608"), _nh(n, kk, .80))
    r = n.ramp(n.mix(n.mix(lon, vua, .5), nho, .25), (.34, .36), (.66, .54)); r = n.mix(r, .60, _nh(n, x, .6)); r = n.mix(r, .66, nau); r = n.mix(r, .56, lo); r = n.mix(r, .85, kk); mt = _nh(n, lo, n.ramp(n.mix(vua, nho, .5), (.42, .15), (.58, .75)))
    ch = n.ramp(n.attr("chem_"), (.30, 0), (.62, 1)); mc = n.mix(srgb("#5E5850"), srgb("#98928A"), n.ramp(n.mix(vua, nho, .55), (.38, 0), (.64, 1))); mc = n.mix(mc, srgb("#15100D"), _nh(n, n.ramp(n.attr("chem_"), (.80, 0), (1., 1)), .85)); m, r, mt = n.mix(m, mc, ch), n.mix(r, .46, ch), n.mix(mt, .65, ch)          # vet chem: hai ben mep lo sat sang, long ranh toi
    vm, vr, vt = _vien_cu(n, c, q, n.attr("xuong_"), vua, nho); v = n.ramp(_cg(n, n.attr("vang_"), _nh(n, n.math("SUBTRACT", n.mix(vua, nho, .45), .5), .45)), (.44, 0), (.56, 1)); m, r, mt = n.mix(m, vm, v), n.mix(r, vr, v), n.mix(mt, vt, v)
    m = n.mix(m, _mul(n, m, .50), _nh(n, n.attr("gap_"), n.math("SUBTRACT", 1., _nh(n, v, .7))))          # 'gap_' (giap.khe_ngang): khe ngang giua cac hang day va canh sang cua no toi di 40-45%
    ran = _nh(n, n.ramp(n.voro(95, "DISTANCE_TO_EDGE"), (0, 1), (.045, 0)), n.ramp(lon, (.52, 0), (.66, .55))); h = _cg(n, _nh(n, n.mix(vua, nho, .25), .6), _nh(n, n.math("SUBTRACT", 1., n.math("MAXIMUM", lo, _nh(n, x, .4))), .45)); h = n.math("SUBTRACT", h, _nh(n, ran, .25)); m, r, mt = _phu(n, m, r, mt, q, 0., ban, None); return n.xong(m, r, mt, h, k, .0012)


def sat_cu(ten="SatCu", sang=1., ban=.25, k=.28):
    """Sat ren toi cu: canh mon xam, khe den nau."""
    n = Nut(ten); c, q = _ct(n); g = lambda h: tuple(x * sang for x in srgb(h)); a, b = n.noise(40, 6, .66, .5), n.noise(220, 4, .65); m = n.mix(g("#26221F"), g("#4A4744"), n.ramp(n.mix(a, b, .4), (.34, 0), (.62, 1))); m = n.mix(m, g("#7B756B"), _nh(n, c, .65)); m = n.mix(m, g("#4A3023"), _nh(n, n.ramp(n.noise(28, 7, .76, .8), (.52, 0), (.66, 1)), .5)); m = n.mix(m, srgb("#0B0908"), _nh(n, n.ramp(q, (.06, 0), (.7, 1)), .85)); m, r, mt = _phu(n, m, n.ramp(b, (.3, .44), (.7, .64)), .70, q, 0., ban, None); return n.xong(m, r, mt, b, k, .0009)


def doc_mau(o, t):
    """Kenh do cua thuoc tinh mau t tren dinh (0 neu chua co)."""
    A = o.data.color_attributes.get(t)
    if A is None: return np.zeros(len(o.data.vertices))
    c = np.empty(len(A.data) * 4, np.float32); A.data.foreach_get("color", c); return c[::4].astype(float)


def trong_so_nach(o, tep, khoa, xa=3e-4, chi=None):
    """Trong so vung nach / vai da khop tren 245 khung hinh that (ao trong + ong tay coi nhu MOT manh vai: canh khong gian, khong gap nhon, hai lop di cung nhau).
    Doc tex/<tep>_nach.npz (bo khop: _nhap/samurai/anh/gt2/py/khop_nach.py); khoa: 'ao' | 'co' | 'l' | 'r'. Dinh nao cach dinh da khop duoi xa met thi thay trong so, con lai giu nguyen (ao trong nan theo khan nen xe dich vai mm moi lan khan doi: dung xa=.004; dinh ke nhau cach 8 mm tro len). chi: mang bool, chi xet cac dinh nay."""
    from mathutils.kdtree import KDTree
    f = os.path.join(TEX, tep + "_nach.npz")
    if not os.path.exists(f): return o
    Z = np.load(f); P, W, tn = Z[khoa + "_P"], Z[khoa + "_W"], [str(x) for x in Z[khoa + "_ten"]]; k = KDTree(len(P)); [k.insert(p, i) for i, p in enumerate(P)]; k.balance(); g = [x.name for x in o.vertex_groups]; ten = g + [t for t in tn if t not in g]; A = np.c_[doc_trong_so(o, g), np.zeros((len(o.data.vertices), len(ten) - len(g)))]; n = 0; cot = [ten.index(t) for t in tn]
    for i, p in enumerate(verts(o)):
        if chi is not None and not chi[i]: continue
        _, j, d = k.find(p)
        if d < xa: A[i] = 0; A[i, cot] = W[j]; n += 1
    c = A.max(0) > 1e-4; o.vertex_groups.clear(); ghi_trong_so(o, [t for t, x in zip(ten, c) if x], A[:, c]); print("  trong so nach %s: %d / %d dinh" % (khoa, n, len(P))); return o
