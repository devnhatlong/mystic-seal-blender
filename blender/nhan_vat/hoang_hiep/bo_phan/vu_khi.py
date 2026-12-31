from vat_lieu import *
import vat_lieu as VL
"""Vu khi cua Hoang Hiep: kiem thang (HH_kiem, sword_r), khien (HH_khien, shield_l), vo kiem (HH_vo_kiem, scabbard). Mot bo anh tex/vu_khi_* chung.
Moi mon dung va nuong o HE TRUC RIENG cua no (truc z doc mon, -y la mat nhin ra ngoai) roi moi dat vao the goc bang ma tran KH[...]: tho go, van luoi kiem chay dung chieu.
Tham so: --cao (chi ban cao, khong nuong), --nho (nuong 512), --co=1024 (co anh khac), --xep (chi dem tam giac va xep UV), --xem (chup lai file da luu), --anh=ten,ten (chon anh chup), --mon=kiem,khien,vo (chi dung vai mon, dung voi --cao), --thu (nuong thu ra ten rieng _vk_thu, khong dung vao ban that)."""
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []; CAO, NHO, XEM = ("--" + k in AR for k in ("cao", "nho", "xem")); lay = lambda k, d: next((a.split("=")[1].split(",") for a in AR if a.startswith("--" + k + "=")), d)
CHUP = lay("anh", None); MON = lay("mon", ["kiem", "khien", "vo"])


# ================================================================== he truc rieng
def he(z, ngoai, o): z = don(z); y = -np.asarray(ngoai, float); y = don(y - z * (y @ z)); return np.stack([np.cross(y, z), y, z], 1), np.asarray(o, float)
_d = don(VO_KIEM[1] - VO_KIEM[0]); LV = float(np.linalg.norm(VO_KIEM[1] - VO_KIEM[0])) + .016
KH = dict(kiem=he(KIEM["huong"], KIEM["mat"], KIEM["chan_kiem"]), khien=he(KHIEN["u"], KHIEN["n"], KHIEN["c"]), vo=he(-_d, V(.72, .69, 0), VO_KIEM[0]))
XUONG = dict(kiem="sword_r", khien="shield_l", vo="scabbard"); TEN = dict(kiem="HH_kiem", khien="HH_khien", vo="HH_vo_kiem")
def mt(k): M, o = KH[k]; m = Matrix(M.tolist()).to_4x4(); m.translation = Vector(o); return m
rieng = lambda k, p: KH[k][0].T @ (np.asarray(p, float) - KH[k][1])
def sac(o, goc=50): o.data.set_sharp_from_angle(angle=math.radians(goc)); return o
def ti_le(o, k):
    """Dua UV ve ti le k (o UV / met), giu nguyen hinh manh."""
    me = o.data; me.calc_loop_triangles(); n = len(me.loop_triangles); vi, li = np.empty(n * 3, np.int32), np.empty(n * 3, np.int32); me.loop_triangles.foreach_get("vertices", vi); me.loop_triangles.foreach_get("loops", li); u = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2)
    P, Q = verts(o)[vi].reshape(-1, 3, 3), u[li].reshape(-1, 3, 2).astype(float); a = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1).sum(); e, f = Q[:, 1] - Q[:, 0], Q[:, 2] - Q[:, 0]; b = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum(); me.uv_layers.active.data.foreach_set("uv", (u * k * math.sqrt(a / max(b, 1e-12))).astype(np.float32).ravel()); return o
D3 = lambda P2, n: deu(np.c_[P2, 0 * np.asarray(P2)[:, 0]], n)[:, :2]          # chia deu duong 2D
def gach(P, nhat, rong):
    """Vet xuoc / chem thang, hai dau vuot nhon, giua sau. nhat: (dau, cuoi[, he so rong]). Tra ve (h -1..+.25 mep day, sang 0..1)."""
    P = np.asarray(P, float); h, g = np.zeros(len(P)), np.zeros(len(P))
    for q in nhat: a, b, k = (*q, 1.)[:3]; a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = np.linalg.norm(d); d = d / L; v = P - a; x = v @ d; e = np.linalg.norm(v - x[:, None] * d + .55 * rong * k * np.stack([fbm(P, 16, 2, seed=i) for i in (3, 4, 5)], 1), axis=1); t = np.clip(x / L, 0, 1); w = rong * k * (np.sin(np.pi * t ** .8) ** .5 + 1e-4) * (1 + .45 * fbm(P, 45, 3)); f = np.sin(np.pi * t ** .8) ** .6 * ((x > 0) & (x < L)); u = e / w; h = np.where(u < 1, np.minimum(h, -(1 - u ** 1.4) * f), np.maximum(h, .25 * f * np.exp(-((u - 1.35) / .30) ** 2) * (h >= 0))); g = np.maximum(g, f * ss(1.15, .55, u))
    return h, g
def lom(P, C, r, sau, seed=0):
    """Mop lom em, khong vanh."""
    R = np.random.default_rng(seed); h = np.zeros(len(P))
    for c in C: a = R.uniform(*r); t = nm(R.normal(size=3)); q = np.asarray(P) - c; d = np.linalg.norm(q + t * (q @ t * R.uniform(-.4, .3))[:, None], axis=1) / a * (1 + .22 * fbm(P, .9 / a, 2, seed=int(a * 1e5) % 91)); h -= R.uniform(*sau) * np.exp(-(1.5 * d) ** 2 * (1 + .6 * d))
    return h
def xuoc_nn(P, n, dai, R, nghieng=.5):
    """n vet xuoc ngau nhien gan doc truc z, bam tren mat (vo kiem)."""
    ra = []
    for _ in range(n): c = P[R.integers(len(P))]; l = R.uniform(*dai) / 2; d = l * nm(np.array([R.normal() * nghieng, 0, 1.])); q = [c - d, c + d]; ra.append((*[np.array([x[0], c[1], x[2]]) for x in q], R.uniform(.5, 1.)))
    return ra
def thep_mai(ten="LuoiKiem", sang=1.):
    """Thep luoi kiem mai bong: hai nua hai ben song giua khac han nhau ngay trong mau nen (nua_ = 1 nua sang, 0 nua toi) de o xa van doc ra nhu anh thiet ke, van mai min keo dai doc luoi (truc z rieng), it vet xin; vien canh sac sang.
    Nua sang bot chat kim loai: thep bong that phai soi moi truong sang moi trang, duoi nen xam deu thi chi ra xam."""
    n = Nut(ten); c, q = VL._ct(n); g = VL._gx(sang); H_, C_ = VL._nh, VL._cg; w, w2, w3, v = n.noise(900, 3, .6, 0., (1, 1, .006)), n.noise(330, 4, .62, 0., (1, 1, .008)), n.noise(150, 3, .55, 0., (1, 1, .012)), n.noise(26, 4, .55, .3); x = VL._xuoc(n, 2.2); a = n.attr("nua_"); u = n.ramp(n.mix(n.mix(w3, w2, .45), w, .22), (.34, 0), (.66, 1))
    m = n.mix(n.mix(g("#8A8987"), g("#CCCAC7"), u), n.mix(g("#DAD8D4"), g("#FFFFFD"), u), a); xin = n.ramp(n.mix(n.noise(24, 4, .58, .5, (1, 1, .22)), w2, .30), (.54, 0), (.70, 1)); m = n.mix(m, n.mix(g("#55524D"), g("#A5A19A"), a), H_(n, xin, .16)); m = n.mix(m, srgb("#4A3A2C"), H_(n, n.ramp(n.mix(n.noise(19, 6, .66, .6), v, .3), (.62, 0), (.74, 1)), .20)); m = n.mix(m, g("#3B3936"), H_(n, n.attr("toi_"), n.ramp(n.mix(w2, v, .3), (.36, .45), (.62, 1.))))
    m = n.mix(m, n.mix(g("#BDBAB4"), g("#FFFDF8"), a), H_(n, c, .55)); m = n.mix(m, n.mix(g("#A9A6A0"), g("#8B8881"), a), H_(n, x, .30)); m = n.mix(m, srgb("#15120E"), H_(n, q, .70)); m = n.mix(m, g("#FFFCF4"), n.attr("sang_"))
    rr = n.mix(n.ramp(n.mix(w2, v, .4), (.3, .22), (.7, .34)), .55, n.math("MAXIMUM", H_(n, xin, .6), q)); rr = n.mix(rr, .58, n.attr("toi_")); rr = n.math("ADD", rr, n.math("MULTIPLY", n.math("SUBTRACT", n.attr("nham_"), .5), .22)); m, rr, k = VL._phu(n, m, rr, n.mix(n.mix(.90, KL_SANG, a), .70, xin), q, 0., .04, None); return n.xong(m, rr, k, n.math("SUBTRACT", C_(n, H_(n, w, .30), H_(n, w2, .35)), C_(n, H_(n, x, .4), H_(n, xin, .2))), .08, .0010)
def thep_em(ten="ThepKhien", sang=1.):
    """Thep mat khien: xam em nhu phun co, soi mo doc (truc z rieng), it loang; gi va vet nau chi theo gi_, mau_ da ve."""
    n = Nut(ten); c, q = VL._ct(n); g = VL._gx(sang); H_, C_ = VL._nh, VL._cg; lon, vua, nho, doc, soi = n.noise(4.5, 3, .5, .3), n.noise(15, 4, .56, .3), n.noise(120, 4, .62), n.noise(55, 4, .6, 0., (1, 1, .07)), n.noise(330, 3, .6, 0., (1, 1, .03)); x, x2 = VL._xuoc(n), VL._xuoc(n, 2.3); d = n.mix(n.mix(n.mix(lon, vua, .42), doc, .28), nho, .12)
    m = n.mix(g("#6E6D69"), g("#969490"), n.ramp(d, (.30, 0), (.70, 1))); m = n.mix(m, g("#A09C93"), H_(n, n.ramp(n.mix(vua, nho, .55), (.50, 0), (.72, 1)), .30)); m = n.mix(m, g("#454441"), H_(n, n.ramp(n.mix(n.noise(8, 5, .6, .5, (1, 1, .7)), n.mix(doc, nho, .5), .45), (.50, 0), (.72, 1)), .50)); m = n.mix(m, g("#98948B"), H_(n, soi, .14)); m = n.mix(m, n.mix(g("#4A4843"), g("#B0ACA3"), n.attr("em_")), n.math("MULTIPLY", n.math("ABSOLUTE", n.math("SUBTRACT", n.attr("em_"), .5)), .95)); may = n.ramp(n.mix(n.noise(10, 6, .66, .9), nho, .22), (.47, 0), (.66, 1)); m = n.mix(m, g("#3D3C3A"), H_(n, may, .46)); m = n.mix(m, g("#E4E2DA"), H_(n, c, .80)); m = n.mix(m, g("#DAD8D0"), H_(n, n.math("MAXIMUM", x, H_(n, x2, .5)), .26)); m = n.mix(m, g("#F2EFE6"), n.attr("sang_")); m = n.mix(m, g("#3F3D3A"), H_(n, n.ramp(n.mix(n.noise(46, 7, .74, .8), nho, .35), (.51, 0), (.67, 1)), .48)); m = n.mix(m, g("#B5B1A8"), H_(n, n.ramp(n.mix(n.noise(38, 7, .72, .5), n.noise(210, 3, .6), .35), (.54, 0), (.68, 1)), .20))          # hai lop hat bui, xin li ti nhu phun co; em_: mang sang toi rong, chuyen em nhu phun co (.5 = khong doi)
    kk = H_(n, n.ramp(q, (.05, 0), (.65, 1)), .85); m = n.mix(m, srgb("#15110D"), kk); u = n.noise(30, 7, .68, .6); G_ = n.attr("gi_"); loang = n.ramp(H_(n, G_, C_(n, .35, u)), (.06, 0), (.62, 1)); dam = n.ramp(C_(n, G_, H_(n, n.math("SUBTRACT", n.mix(u, nho, .35), .5), 1.6)), (.70, 0), (1., 1)); le = H_(n, n.ramp(n.mix(n.noise(17, 7, .72, .7), nho, .15), (.575, 0), (.70, 1)), .55)
    m = n.mix(m, g("#75594B"), H_(n, loang, .62)); m = n.mix(m, srgb("#5E4537"), H_(n, le, .50)); m = n.mix(m, n.mix(srgb("#64402F"), srgb("#31201A"), n.ramp(n.mix(n.noise(300, 3), nho, .5), (.42, 0), (.58, 1))), H_(n, dam, .66))
    rr = n.mix(n.ramp(n.mix(vua, nho, .4), (.36, .50), (.64, .62)), .80, n.math("MAXIMUM", n.math("MAXIMUM", n.math("MAXIMUM", dam, H_(n, may, .45)), kk), H_(n, n.math("MAXIMUM", loang, le), .5))); rr = n.mix(rr, .34, H_(n, c, .7)); mt_ = n.mix(.80, .15, n.math("MAXIMUM", n.math("MAXIMUM", dam, H_(n, kk, .7)), H_(n, loang, .5)))
    h = n.math("SUBTRACT", C_(n, C_(n, H_(n, vua, .5), H_(n, nho, .25)), C_(n, H_(n, soi, .12), H_(n, dam, .16))), H_(n, x, .22)); m, rr, mt_ = VL._phu(n, m, rr, mt_, q, 0., .10, None); return n.xong(m, rr, mt_, h, .30, .0016)
def da2(ten, bo, mon_=.5, ban=.2, sang=1., k=.45, van_=.45, nut_=.25, co=420, nham=(.50, .72, .42)):
    """Nhu da() cua vat_lieu nhung mau rieng, van da min hon va gan nhu khong nut ne."""
    n = Nut(ten); c, q = VL._ct(n); g = VL._gx(sang); a, b, e = bo; H_, C_ = VL._nh, VL._cg; lon, vua, nho = n.noise(9, 5, .6, .5), n.noise(34, 6, .66, .4), n.noise(170, 5, .7); van = n.ramp(n.voro(co, "DISTANCE_TO_EDGE"), (0, 0), (.12, 1)); nut = H_(n, n.ramp(n.voro(70, "DISTANCE_TO_EDGE"), (0, 1), (.03, 0)), n.ramp(n.noise(13, 4, .6), (.50, 0), (.66, 1)))
    m = n.mix(g(a), g(b), n.ramp(n.mix(n.mix(lon, vua, .55), nho, .24), (.30, 0), (.60, 1))); m = n.mix(m, g(e), H_(n, n.ramp(n.mix(vua, nho, .4), (.50, 0), (.74, 1)), .20 + .30 * mon_)); m = n.mix(m, g(e, 1.2), H_(n, c, n.ramp(n.mix(vua, nho, .45), (.38, .10 + .25 * mon_), (.62, .45 + .4 * mon_)))); m = n.mix(m, g(e, 1.1), H_(n, VL._xuoc(n, 1.7), .45 * mon_)); m = n.mix(m, g(e, 1.15), n.attr("sang_"))
    kk = n.math("MAXIMUM", H_(n, q, .88), H_(n, nut, nut_)); m = n.mix(m, srgb("#0B0705"), kk); chi = n.attr("chi_"); m = n.mix(m, n.mix(srgb("#33271D"), srgb("#66543F"), nho), H_(n, chi, .85)); rr = n.mix(n.ramp(n.mix(vua, nho, .3), (.32, nham[0]), (.68, nham[1])), nham[2], H_(n, c, .7)); rr = n.mix(rr, .86, n.math("MAXIMUM", kk, chi)); m, rr, mt_ = VL._phu(n, m, rr, 0., q, 0., ban, None)
    return n.xong(m, rr, mt_, n.math("SUBTRACT", C_(n, H_(n, van, van_ * .4), C_(n, H_(n, vua, .5), H_(n, nho, .30))), H_(n, nut, nut_ * .8)), k, .0011)
def go_xam(ten="GoKhien", van=(13, 13, 1.1), sang=1., ban=.10, k=.6):
    """Go long khien nhu go() cua vat_lieu nhung xam nau vua, tho nhe bang nua, vai vet nau do chay doc nhu ct_vk.png: de quai da nau do noi len tren."""
    n = Nut(ten); c, q = VL._ct(n); g = VL._gx(sang); H_, C_ = VL._nh, VL._cg; a, b, d = n.noise(11, 6, .62, .5, van), n.noise(55, 5, .65, .2, van), n.noise(5, 4, .6); nut = n.ramp(n.noise(26, 3, .5, .3, van), (.30, 1), (.36, 0)); m = n.mix(g("#6A625A"), g("#8B8278"), n.ramp(n.mix(a, b, .45), (.32, 0), (.68, 1))); m = n.mix(m, g("#9C948A"), H_(n, n.ramp(n.mix(b, d, .5), (.50, 0), (.68, 1)), .30)); m = n.mix(m, g("#7A5B4C"), H_(n, n.ramp(n.mix(n.noise(7, 4, .6, .4, (4.5, 4.5, .8)), a, .3), (.52, 0), (.68, 1)), .36)); m = n.mix(m, g("#BDB2A5"), H_(n, c, .40)); m = n.mix(m, srgb("#2A211B"), n.math("MAXIMUM", H_(n, q, .85), H_(n, nut, .35)))
    m, r, mt = VL._phu(n, m, n.mix(.70, .88, b), 0., q, 0, ban, None); return n.xong(m, r, mt, n.math("SUBTRACT", C_(n, H_(n, a, .5), H_(n, b, .6)), H_(n, nut, .6)), k, .0012)
NGH = float(lay("ngh", [.50])[0])                                                                   # do nghieng them cua phap tuyen hai nua luoi
KL_SANG = float(lay("kl", [.08])[0])                                          # chat kim loai cua nua luoi sang
G = []                                                                       # nhom nuong: dict(mon, lo, hi, k)
def nhom(mon_, lo, hi, k=1.): G.append(dict(mon=mon_, lo=lo, hi=hi, k=k))


# ================================================================== 1. KIEM (goc o chan kiem, luoi len +z, chan kiem ngang theo x)
LK = DAI_KIEM["luoi"]; ZN = -DAI_KIEM["can"]; ZM = .686; ZR, DR = .430, .200        # ZM: noi bat dau vat vao mui, ZR: cuoi ranh giua, DR: doan ranh vuot dan (sau va rong cung ve 0; do tren ref/ct_vk.png, front.png)
BL = .0340, .0286                                                        # nua be ngang luoi o chan kiem va o ZM: rong hon DAI_KIEM["ban"] de dung ti le ct_vk.png
ME_K = [(.118, 1, .0012, .0034), (.236, -1, .0017, .0044), (.352, 1, .0021, .0050), (.369, 1, .0011, .0030), (.497, -1, .0014, .0036), (.560, 1, .0019, .0042), (.655, -1, .0020, .0046)]          # me lon: (z, ben, sau, nua rong)
be = lambda z: np.where(z < ZM, BL[0] - (BL[0] - BL[1]) * np.clip(z, 0, 1) / ZM, BL[1] * (1 - np.clip((z - ZM) / (LK - ZM), 0, 1) ** 1.85) + .00012)
khuyet = lambda z, s: sum(np.where(s == b, d * np.maximum(1 - np.abs(z - z0) / r, 0), 0.) for z0, b, d, r in ME_K)
vuot = lambda z: ss(ZR, ZR - DR, z)                                      # 1 o than ranh, giam em ve 0 o cuoi ranh
RG = lambda x, z: np.abs(x) / np.maximum((.0112 - .0022 * np.clip(z / ZR, 0, 1)) * vuot(z) ** .75, 1e-5)          # ranh giua: 0 o truc, 1 o mep ranh; hai mep ranh chum dan ve song giua
def day_luoi(x, z, min_=True):
    """Nua be day luoi tai (x, z): hai mat nghieng gap nhau thanh song giua sac, ranh thoat mau o nua tren, vat canh hep."""
    w = be(z); hm = np.interp(z, [0, .5, ZM, .78, LK], [.0044, .0039, .0035, .0025, .0005]); b = np.minimum(.0052, w * .36); a = np.abs(x); t = np.clip(a / np.maximum(w - b, 1e-5), 0, 1); than = hm * (1 - .56 * t)
    if min_: than = than - .00125 * vuot(z) ** 1.5 * np.clip(1 - RG(x, z) ** 2.6, 0, 1) ** .9
    e = np.clip((w - a) / b, 0, 1); return np.where(e < 1, .00016 + (hm * .44 - .00016) * e ** .92, than)


def luoi_kiem(thap=False):
    if thap:
        zz = np.unique(np.round(np.r_[-.004, .06, .16, .26, .345, ZR, .53, .61, ZM, .712, .736, .757, .776, .793, .808, LK, [q for z, _, _, r in ME_K for q in (z - r, z, z + r)]], 5)); A = np.array([-1, -.755, -.34, 0, .34, .755, 1.])
    else: zz = np.linspace(-.004, LK, 820); e = 1 - .25 * np.linspace(0, 1, 9) ** 1.1; A = np.unique(np.round(np.r_[-e, np.linspace(-.75, .75, 55), [-.012, .012, -.024, .024], e], 5))
    m, n = len(zz), len(A); Z = zz[:, None].repeat(n, 1); W = be(zz)[:, None] - (.00035 * (zz[:, None] < LK - 1e-4) if thap else 0); X = A[None] * W; S = np.where(X < 0, -1, 1); lim = W - khuyet(Z, S); X1 = np.where(np.abs(X) > lim, S * (lim + (np.abs(X) - lim) * .02), X); H = day_luoi(X1, Z, not thap)
    if thap: H = np.where(np.abs(A)[None] > .99, 0, np.where(np.abs(A)[None] < .5, H - .00035, H)); H[:, 3] = H[:, 2] + (H[:, 3] - H[:, 2]) * (1 - vuot(zz))
    if not thap:          # me nho li ti tren canh, canh hoi luon
        R = np.random.default_rng(5)
        for _ in range(38): z0, s, r, d = R.uniform(.03, .80), R.choice([-1, 1]), R.uniform(.0009, .0024), R.uniform(.3, .9); u = np.abs(Z - z0 - (np.abs(X) - W) * R.uniform(-.5, .5)) / r; H = np.where((S == s) & (u < 1), H - (H - .00006) * d * (1 - u) * ss(.0058 * R.uniform(.3, 1), 0, W - np.abs(X)), H)
        H = np.maximum(H, .00005) + .00006 * fbm(np.stack([X * 3, 0 * X, Z], -1).reshape(-1, 3), 24, 3, seed=2).reshape(m, n) * (np.abs(A)[None] < .9)
    if thap:          # hai mat hai manh UV phang, noi nhau o hai canh sac
        V_ = np.vstack([np.stack([X1, -H, Z], 2).reshape(-1, 3), np.stack([X1, H, Z], 2).reshape(-1, 3)]); F, i, j = VL._o(m, n); q = m * n; T = np.arange(2 * q).reshape(2, m, n); T[1, :, 0], T[1, :, -1] = T[0, :, 0], T[0, :, -1]; T = T.ravel(); u = np.stack([X1, Z], 2).reshape(-1, 2); Fa = np.vstack([F, F[:, ::-1] + q]); U = np.vstack([u, u * (-1, 1) + (.08, 0)])[Fa]; Fa = T[Fa]; k, Fa = np.unique(Fa, return_inverse=True); o = globals_luoi("kiem_luoi_l", V_[k], Fa.reshape(-1, 4), None, uv=U.reshape(-1, 2))
        if (normals(o)[:, 1] * verts(o)[:, 1]).sum() < 0: o.data.flip_normals()
        return sac(o, 60)
    Y = np.concatenate([np.stack([X1, -H, Z], 2), np.stack([X1, H, Z], 2)[:, ::-1]], 1); o = vo("kiem_luoi_h", Y); P, N = verts(o), normals(o); do = [((-.0250, -.003, .482), (.0050, -.003, .520), .9), ((-.0170, -.003, .508), (.0100, -.003, .538), .8), ((-.004, -.003, .530), (.0250, -.003, .562), .7), ((.008, .003, .500), (-.020, .003, .535), .8), ((.018, .003, .525), (-.006, .003, .552), .6)]; m_ = [((-.026, -.003, .300), (.004, -.003, .322)), ((.004, .003, .610), (-.024, .003, .575)), ((-.022, .003, .22), (.010, .003, .20)), ((.028, -.003, .150), (.012, -.003, .185)), ((-.022, -.003, .655), (.010, -.003, .636)), ((.010, .003, .38), (.026, .003, .43))]
    h, sg = gach(P, m_ + do, .0010); deform(o, lambda P, N: P + N * (h * .00045)[:, None]); _, s3 = gach(P, do, .0017); _, s4 = gach(P, do, .0011); a, sx, z = np.abs(P[:, 0]), np.sign(P[:, 0]), P[:, 2]; w = be(z); q = RG(P[:, 0], z); tr = ss(1.06, .92, q)
    paint(o, "mau_", (s3 * (.16 + .4 * fbm(P, 70, 3, seed=8))).clip(0, 1)); paint(o, "sang_", sg * .25 * (s3 < .05)); paint(o, "ban_", ss(.030, .0, z) * .4)
    vr = vuot(z); tr = ss(1.06, .92, q) * ss(0, .12, vr); r = a / w; canh = ss(1.16, .86, (w - a) / np.minimum(.0052, w * .36)); L_ = lambda f, s: fbm(np.stack([0 * z, .5 * np.sign(P[:, 1]), z], 1), f, 3, seed=s); so = fbm(np.stack([P[:, 0], .004 * np.sign(P[:, 1]), z * .012], 1), 210, 3, seed=14); ben = ss(-.00025, .00025, P[:, 0])
    vet = np.exp(-((r - .59 + .05 * (1 - vr)) / (.13 + .09 * (1 - vr))) ** 2) * (.78 + .55 * L_(6, 21)).clip(.35, 1); mo = np.exp(-((r - .27) / .035) ** 2) * (1 - vr) * (.5 + 1.1 * L_(9, 33)).clip(0, 1)          # vet: vet trang hep chay doc nua sang; mo: vet toi manh noi tiep mep ranh toi gan mui
    sang_n, toi_n = .36 + .10 * (1 - vr) + .70 * vet - .06 * canh - .34 * mo + .26 * so, .13 + .18 * so + .10 * ss(.25, .8, r) + .16 * canh; nua = (ben * sang_n + (1 - ben) * toi_n) * (1 - tr) + (ben * .52 + (1 - ben) * .30 + .16 * so) * tr; paint(o, "nua_", nua.clip(0, 1))          # nua sang: +x (phia tren man hinh o ca bon goc nhin); ranh gioi sang toi nam dung song giua tu chan toi mui
    paint(o, "nham_", (.5 + .9 * L_(5, 8) + .35 * L_(17, 9) - .25 * vet * ben).clip(0, 1)); song = np.exp(-(a / .0007) ** 2) * .55; mo = mo * ben * .30; me_r = np.exp(-((q - 1) / .10) ** 2) * ss(0, .35, vr); gv = np.exp(-((w - a - .0054) / .0005) ** 2) * np.where(sx > 0, .22, .45) * (w > .015); paint(o, "toi_", np.maximum.reduce([song, mo, .26 * tr * vr, s4 * .95, me_r * (.80 - .14 * sx), gv, .30 * ss(.026, .0, z)]).clip(0, 1))
    mon(o, nho=2., to=6., canh=.9); o.data.materials.append(thep_mai()); N = normals(o); mat = (np.abs(N[:, 1]) > .5) * (1 - .25 * tr); o.data.normals_split_custom_set_from_vertices(nm(N + np.outer(NGH * sx * ss(.0002, .0008, a) * mat * (1 - canh * .6), (1, 0, 0))).tolist()); return o          # phap tuyen hai nua nghieng them de hai nua bat sang khac nhau, luoi van mong


globals_luoi = VL.luoi
RCK = 1.09                                                               # chan kiem dai them cho can voi luoi rong
def chan_kiem(thap=False):
    x = np.r_[-.1080, -.1068, -.1035, -.0985, -.0935, -.0900, -.0865, -.070, -.045, -.026, -.0135, 0]; x = np.r_[x, -x[:-1][::-1]] if thap else np.sign(np.linspace(-1, 1, 330)) * .1080 * (1 - (1 - np.abs(np.linspace(-1, 1, 330))) ** 1.35); a = np.abs(x); x = x * RCK; q = 16 if thap else 52; t = np.linspace(0, 2 * np.pi, q, False) + (np.pi / q if thap else 0)
    kn = .0108 * np.sqrt(np.clip(1 - ((a - .0982) / .0099) ** 2, 0, 1)); tay = np.interp(a, [0, .012, .03, .06, .09, .108], [.0112, .0100, .0084, .0072, .0062, .0040]) * (a < .0995) ; r = np.maximum(tay, kn) + .0003; ry = np.maximum(np.interp(a, [0, .014, .03, .06, .09, .108], [.0125, .0118, .0078, .0064, .0056, .003]) * (a < .0995), kn * .92) + .0003
    zc = -.0085 + .0160 * (a / .108) ** 2.1; tren = r + .0095 * np.clip(1 - a / .019, 0, 1) ** 1.25; duoi = r + .0030 * np.clip(1 - a / .017, 0, 1); c, s = np.cos(t), np.sin(t); e = .80; cx, sx = np.sign(c) * np.abs(c) ** e, np.sign(s) * np.abs(s) ** e; X = np.stack([x[:, None].repeat(q, 1), ry[:, None] * cx[None], zc[:, None] + np.where(sx[None] > 0, tren[:, None], duoi[:, None]) * sx[None]], 2); o = vo("kiem_chan" + "_hl"[1 + thap], X)
    if thap: return o
    P, N = verts(o), normals(o); h, sg = vet_chem(P, N, 12, (.006, .022), .0006, 11); deform(o, lambda P, N: P + N * (.00014 * fbm(P, 90, 4) + .00022 * bua(P, 95) + h * .0002 - .0006 * np.exp(-((np.abs(P[:, 0]) - .0865 * RCK) / .0011) ** 2))[:, None]); ve_gi(o, np.abs(np.abs(P[:, 0]) - .022), rong=.012, manh=.5); paint(o, "sang_", sg * .5); mon(o); o.data.materials.append(thep("ThepChuoi", cu=.45, gi=.24, sang=.84)); return o


def nuom_kiem(thap=False):
    R = np.array([.0004, .0040, .0068, .0086, .0097, .0108, .0128, .0160, .0196, .0216, .0232, .0266, .0290, .0300]); Y = np.array([.0202, .0196, .0176, .0148, .0132, .0128, .0132, .0130, .0122, .0114, .0098, .0078, .0045, .0])          # dia tron, giua noi num, vanh ngoai vat xuong
    if thap: k = [1, 2, 4, 6, 8, 10, 12, 13]; R, Y = R[k], Y[k]
    else: q_ = spline(np.stack([R, Y], 1), 90); R, Y = q_[:, 0], q_[:, 1]
    r = np.r_[R, R[:-1][::-1]]; y = np.r_[-Y, Y[:-1][::-1]]; q = 32 if thap else 112; t = np.linspace(0, 2 * np.pi, q, False); o = vo("nuom" + "_hl"[1 + thap], np.stack([r[:, None] * np.cos(t), y[:, None].repeat(q, 1), ZN + r[:, None] * np.sin(t)], 2)); q = 10 if thap else 60; t = np.linspace(0, 2 * np.pi, q, False)
    zc, rr = ([ZN + .022, ZN + .0300, ZN + .0318], [.0125, .0128, .0112]) if thap else ([ZN + .022, ZN + .0265, ZN + .0278, ZN + .0300, ZN + .0314, ZN + .0318], [.0120, .0120, .0132, .0132, .0122, .0110]); co = vo("co", np.stack([np.array(rr)[:, None] * np.cos(t), np.array(rr)[:, None] * .90 * np.sin(t), np.array(zc)[:, None].repeat(q, 1)], 2), nap=False)
    if thap: o = join([o, co], "nuom_l"); unwrap(o, 50); return o
    for x in (o, co): P, N = verts(x), normals(x); h, sg = vet_chem(P, N, 5, (.005, .016), .0007, 3); deform(x, lambda P, N: P + N * (.00014 * fbm(P, 90, 4) + .00025 * bua(P, 80) + h * .0002)[:, None]); paint(x, "sang_", sg * .4); mon(x); x.data.materials.append(bpy.data.materials.get("ThepChuoi") or thep("ThepChuoi", cu=.45, gi=.24, sang=.84))
    return join([o, co], "nuom_h")


def can_kiem(thap=False):
    C = [(0, 0, ZN + .0310), (0, 0, -.0155)]; r = np.array([.0122, .0133, .0142, .0145, .0144, .0140]); f = lambda P, N: P * (1.05, .88, 1)
    if thap: zz = np.r_[ZN + .0305, ZN + .0325, ZN + .0365, np.linspace(ZN + .0385, -.0235, 8), -.0205, -.0165]; R = np.interp(zz, np.linspace(ZN + .031, -.0155, 6), r) + .0024; R[[1, 2, -2]] += .0012; R[0] -= .001; a = np.linspace(0, 2 * np.pi, 16, False); o = vo("can_l", np.stack([R[:, None] * np.cos(a), R[:, None] * np.sin(a), zz[:, None].repeat(16, 1)], 2), nap=False); return deform(o, f)
    m = da2("DaCan", ("#120C09", "#2C2019", "#584533"), mon_=.40, van_=.25); o = [quan_da("can_h", C, r, .0082, day=.0026, tu=.012, den=.988, mat=m), tube("loi", np.linspace(C[0], C[1], 12), r[[0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5]] + .0006, 40, caps=False)]; mon(o[1], them=np.ones(len(o[1].data.vertices))); o[1].data.materials.append(m)
    for z0, r0 in ((ZN + .0340, .0136), (-.0195, .0152)): a, b = np.linspace(0, 2 * np.pi, 90, False), np.linspace(0, 2 * np.pi, 18, False); X = np.stack([(r0 + .0036 * np.cos(b)[None]) * np.cos(a)[:, None], (r0 + .0036 * np.cos(b)[None]) * np.sin(a)[:, None], z0 + .0030 * np.sin(b)[None] + .0004 * np.sin(a * 3)[:, None]], 2); q = vo("vong", np.concatenate([X, X[:1]], 0), nap=False); mon(q); q.data.materials.append(m); o.append(q)
    return deform(join(o, "can_h"), f)


def dung_kiem():
    nhom("kiem", [luoi_kiem(True)], [luoi_kiem()], 1.28); nhom("kiem", [chan_kiem(True)], [chan_kiem()], 1.1); nhom("kiem", [nuom_kiem(True)], [nuom_kiem()], 1.1); nhom("kiem", [can_kiem(True)], [can_kiem()], 1.45)


# ================================================================== 2. KHIEN (goc o tam song khien, +z ve canh phang, -y ra ngoai, +y ve phia tay)
HK, WK = KHIEN["cao"] / 2, KHIEN["rong"] / 2; ZG = HK - .079          # ZG: do cao hai goc nhon
SAU = lambda x, z: KHIEN["cong"] * (.90 * np.abs(x) / WK + .10 * (x / WK) ** 2) + .009 * (np.asarray(z) / HK) ** 2          # do lui cua mat ngoai (hai nua gap theo song giua)
GO = .0098                                                                # mat go nam sau mat thep
_H = np.array([(.0, 0), (.033, .032), (.087, .0815), (.146, .1427), (.190, .2034), (.223, .264), (.264, .3855), (.281, .4705), (.290, .568), (.2925, HK + ZG)]) - (0, HK)          # nua vien ben +x: mui -> goc, do tren ref/ct_vk.png
_T = np.array([(.2925, ZG), (.210, ZG + .0125), (.121, ZG + .0315), (.060, ZG + .0515), (0, HK)])                                                                               # canh phang: goc -> dinh giua, hoi lom


def vien(nb, nt, day=False):
    """Vien khien kin tu mui di len ben +x, qua hai goc, xuong ben -x: diem (n, 2), huong vao trong m (n, 2) (vat cheo o goc), do dai cung s, vi tri 4 goc."""
    a, b = spline(_H, 900), spline(_T, 500); a, b = D3(a, 3000), D3(b, 2000); la, lb = dai_duong(np.c_[a, a[:, :1] * 0]), dai_duong(np.c_[b, b[:, :1] * 0]); g = lambda C, l, n, u: np.stack([np.interp(u, np.linspace(0, l, len(C)), C[:, i]) for i in (0, 1)], 1)
    def chia(l, n): u = np.linspace(0, l, n + 1); e = np.array([.0005, .001, .0016, .0024, .0036]); return np.unique(np.r_[u, e, l - e]) if day else u
    ua, ub = chia(la, nb), chia(lb, nt)
    if not day and nt: xb = np.linspace(WK, 0, nt + 1); ub = np.interp(-xb, -b[:, 0], np.linspace(0, lb, len(b)))
    A, B = g(a, la, nb, ua), g(b, lb, nt, ub); C = np.vstack([A, B[1:], (B * (-1, 1))[::-1][1:], (A * (-1, 1))[::-1][1:-1]]); s = np.r_[ua, la + ub[1:], la + lb + (lb - ub[::-1])[1:], la + 2 * lb + (la - ua[::-1])[1:-1]]; L = 2 * (la + lb); goc = np.array([0, la, la + lb, la + 2 * lb])
    # phap tuyen vao trong tren vien lien tuc, tung doan mot; gan goc thi tron dan sang huong phan giac
    def T_(C, u, l): e = 2e-3; return nm(np.stack([np.interp(np.clip(u + e, 0, l), np.linspace(0, l, len(C)), C[:, i]) - np.interp(np.clip(u - e, 0, l), np.linspace(0, l, len(C)), C[:, i]) for i in (0, 1)], 1))
    ph = lambda T: np.stack([-T[:, 1], T[:, 0]], 1); M = np.empty((len(s), 2)); Lc = .052; doan = [(0, la, lambda u: T_(a, u, la)), (la, la + lb, lambda u: T_(b, u, lb)), (la + lb, la + 2 * lb, lambda u: T_(b, lb - u, lb) * (1, -1)), (la + 2 * lb, L, lambda u: T_(a, la - u, la) * (1, -1))]; dau = [(ph(f(np.array([0.])))[0], ph(f(np.array([e - b_])))[0]) for b_, e, f in doan]
    def pg(n1, n2): m = nm(n1 + n2); return m / (m @ n1)
    pgs = [pg(dau[k - 1][1], dau[k][0]) for k in range(4)]
    for k, (b_, e, f) in enumerate(doan): i = (s >= b_ - 1e-9) & (s <= e + 1e-9); u = s[i] - b_; n = ph(f(u)); l = e - b_; x, y = np.clip(1 - u / Lc, 0, 1)[:, None], np.clip(1 - (l - u) / Lc, 0, 1)[:, None]; M[i] = n * (1 - x - y) + pgs[k] * x + pgs[(k + 1) % 4] * y
    return C, M, s, L, goc


def len_mat(C, M, d, h):
    """Diem tren khien: cach vien d, cao h so voi mat thep ngoai (am = lui vao trong)."""
    P = C + M * np.asarray(d, float).reshape(-1, 1) if np.ndim(d) else C + M * d; return np.stack([P[:, 0], SAU(P[:, 0], P[:, 1]) - h, P[:, 1]], 1)


def o_luoi(C, M, nb, nt, d):
    """Luoi hang ngang (nb + 1, 2 nt + 1, 2) phu long khien, bien trung vien cach mep d."""
    Q = C + M * d; n = len(Q); P = np.empty((nb + 1, 2 * nt + 1, 2)); a = np.linspace(1, -1, 2 * nt + 1); tr = Q[nb:nb + 2 * nt + 1]; R = Q[:nb + 1]; zt = R[-1, 1]
    for j in range(nb + 1): t = np.clip((R[j, 1] - R[0, 1]) / (zt - R[0, 1]), 0, 1); k = R[j, 0] / R[-1, 0]; P[j] = np.stack([a * R[j, 0] * (1 - t ** 6) + tr[:, 0] * k * t ** 6, R[j, 1] + (tr[:, 1] - zt) * t ** 5], 1)
    return P


def khien_thap(nb=26, nt=6):
    C, M, s, L, goc = vien(nb, nt); n = len(C); w = 2 * nt + 1; X_ = lambda x: np.sign(x) * np.interp(np.abs(x), np.linspace(0, .3, 200), np.r_[0, np.cumsum(np.hypot(np.diff(np.linspace(0, .3, 200)), np.diff(SAU(np.linspace(0, .3, 200), 0))))]); VS, FS, US = [], [], []; k0 = 0
    for ngoai in (1, 0):
        pf = [(.0360, 0), (.0290, 0), (.0263, .0032), (.0235, .0044), (.0125, .0050), (.0040, .0042), (.0004, .0008), (.0004, -.0088)] if ngoai else [(.0420, -GO), (.0342, -GO), (.0320, -.0126), (.0290, -.0133), (.0055, -.0130), (.0004, -.0088)]
        I = o_luoi(C, M, nb, nt, pf[0][0]); q = (nb + 1) * w; V0 = np.stack([I[..., 0], SAU(I[..., 0], I[..., 1]) - pf[0][1], I[..., 1]], 2).reshape(-1, 3); U0 = np.stack([X_(I[..., 0]), I[..., 1]], 2).reshape(-1, 2); F, i, j = VL._o(nb + 1, w); F = F[:, ::-1]; tam = [tuple(f) for f in F]
        tam = [f if f[0] // w and f[-1] // w and f[1] // w and f[2] // w else tuple(dict.fromkeys(0 if v // w == 0 else v for v in f)) for f in tam]; tam = [f for f in tam if len(f) > 2]          # hang mui don ve mot diem
        ring0 = np.r_[[0], [r * w for r in range(1, nb + 1)], [nb * w + c for c in range(1, w)], [r * w + w - 1 for r in range(nb - 1, 0, -1)]]; assert len(ring0) == n; Vs, Us, Rg = [V0], [U0], [ring0]; l = 0; b = q; ub = np.stack([X_(C[:, 0] + M[:, 0] * pf[0][0]), C[:, 1] + M[:, 1] * pf[0][0]], 1)
        for (d0, h0), (d1, h1) in zip(pf, pf[1:]): l += math.hypot(d1 - d0, h1 - h0); Vs.append(len_mat(C, M, d1, h1)); Us.append(ub - M * l); Rg.append(np.arange(n) + b); b += n
        for r0, r1 in zip(Rg, Rg[1:]): e = np.roll(np.arange(n), -1); tam += [(r0[x], r1[x], r1[y], r0[y]) for x, y in zip(range(n), e)]
        if not ngoai: tam = [f[::-1] for f in tam]
        V1, U1 = np.vstack(Vs), np.vstack(Us) * ((1, 1) if ngoai else (-.76, .76)); VS.append(V1); FS += [tuple(int(v) + k0 for v in f) for f in tam]; US += [U1[v] + (0 if ngoai else .8, 0) for f in tam for v in f]; k0 += len(V1); cuoi = Rg[-1] + k0 - len(V1); VS_c = cuoi if ngoai else VS_c; gop = dict(zip(cuoi.tolist(), VS_c.tolist())) if not ngoai else {}
    FS = [tuple(gop.get(v, v) for v in f) for f in FS]; dung = sorted({v for f in FS for v in f}); m = {v: i for i, v in enumerate(dung)}; o = mesh("khien_l", np.vstack(VS)[dung], [tuple(m[v] for v in f) for f in FS], uv=US); o["go"] = (m[k0 - len(V1)], sum(1 for v in dung if k0 - len(V1) <= v < k0 - len(V1) + q + n)); P, N = verts(o), normals(o)          # go: dai dinh nam tren mat go (de nang bong nuong)
    if (N[:, 1] * np.where(P[:, 1] - SAU(P[:, 0], P[:, 2]) < .004, -1, 1)).sum() < 0: o.data.flip_normals()
    return o


def va(tam, a, b, ngang, h_, sg_, rong, sau, buoc=.0006):
    """Manh va luoi min nam trung khop tren tam thep doc vet chem a -> b (x, z), de vet chem sac net ma tam lon khong can luoi day: noi suy vi tri va cac lop ve tu tam, roi khac vet len."""
    a, b = np.asarray(a, float), np.asarray(b, float); d = b - a; L = np.linalg.norm(d); d /= L; e = np.array([-d[1], d[0]]); m, n = int((L + .024) / buoc), int(ngang / buoc); U, W = np.meshgrid(np.linspace(-.012, L + .012, m), np.linspace(-ngang / 2, ngang / 2, n), indexing="ij"); Q = a + d * U[..., None] + e * W[..., None]; Q = np.stack([Q[..., 0], SAU(Q[..., 0], Q[..., 1]), Q[..., 1]], 2).reshape(-1, 3); T = B_TAM["bvh"]; V_, F_ = B_TAM["v"], B_TAM["f"]; R = [T.find_nearest(Vector(q)) for q in Q]; p = np.array([r[0] for r in R]); f = F_[[r[2] for r in R]]; w = np.linalg.norm(V_[f] - p[:, None], axis=2); w = 1 / (w + 2e-5) ** 1.5; w /= w.sum(1, keepdims=True)
    X = p.reshape(m, n, 3)
    for _ in range(2): X = VL._mem(X, 14).transpose(1, 0, 2)
    N0 = nm(np.cross(np.gradient(X, axis=1), np.gradient(X, axis=0))); N0 = N0 * (-np.sign(N0[..., 1:2])); P = (X + N0 * .00012).reshape(-1, 3); o = grid("va", P.reshape(m, n, 3))
    if normals(o)[:, 1].mean() > 0: o.data.flip_normals()
    nh = [(np.r_[a, 0][[0, 2, 1]], np.r_[b, 0][[0, 2, 1]])] if h_ is None else h_; K = np.stack([Q[:, 0], 0 * Q[:, 0], Q[:, 2]], 1); h, s = gach(K, nh, rong); ra = ss(0, .004, np.minimum(np.minimum(U + .012, L + .012 - U), ngang / 2 - np.abs(W))).ravel(); deform(o, lambda P, N: P + N * (h * sau * ra + .00012 * fbm(P, 240, 2) * ra)[:, None])
    for t in ("gi_", "ban_", "mau_", "em_"): paint(o, t, (B_TAM[t][f] * w).sum(1))
    paint(o, "sang_", (s * sg_).clip(0, 1)); g = (B_TAM["gi_"][f] * w).sum(1); paint(o, "gi_", np.maximum(g, .55 * np.exp(-(np.maximum(np.abs(W.ravel()) - rong, 0) / .004) ** 2) * (np.abs(h) > 0) * (.5 + fbm(P, 60, 3)).clip(0, 1))); mon(o, nho=2.5, to=8.); c = np.empty(len(P) * 4, np.float32); A = o.data.color_attributes["mon"]; A.data.foreach_get("color", c); c = c.reshape(-1, 4); c[:, :2] = np.maximum(c[:, :2] * ra[:, None], (B_TAM["mon"][f] * w[..., None]).sum(1)); A.data.foreach_set("color", c.ravel()); return o, (a, d, e, L, ngang)


B_TAM = {}
NG_X, NG_Z = float(lay("ngx", [.22])[0]), float(lay("ngz", [.245])[0])
def nghieng(P, N):
    """Phap tuyen hai nua mat khien nghieng them (chi doi anh phap tuyen, tam thep van phang): nua +x ngua ve mui, nua -x ngua ve canh phang.
    The dung mui khien quay len, the chien dau canh phang quay len, nen o ca hai the nua ben trai man hinh ngua len don sang, nua ben phai cup xuong toi, dung nhu front.png va chien.png. Them mot vung ngua manh hon (dom sang mem) o phia tren moi nua, loang lo theo nhieu."""
    P = np.asarray(P, float); x, z = P[:, 0], P[:, 2]; s = ss(-.0012, .0012, x) * 2 - 1; g = np.zeros(len(P))
    for cx, cz, rx, rz in ((.105, -.085, .075, .150), (-.115, .120, .085, .120)): g = np.maximum(g, np.exp(-((x - cx) / rx) ** 2 - ((z - cz) / rz) ** 2))
    lo = fbm(P * (1, 0, .8), 9, 4, seed=61); g = (g * (1 + .9 * lo)).clip(0, 1.4); a = 1 + .30 * lo; return nm(N + np.stack([s * (NG_X * a + .16 * g), 0 * s, -s * (NG_Z * a + .16 * g)], 1))
CHEM = [((.176, .202), (-.034, -.018), .034, .0026, .0024, .95), ((-.236, .040), (-.078, .186), .022, .0013, .0011, .55), ((-.137, -.104), (-.194, -.170), .020, .0014, .0012, .75), ((.080, -.110), (.128, -.170), .016, .0009, .0007, .45)]          # vet chem sau (anh front), vet dai manh va cac vet nho (anh chien): (x, z) dau, cuoi, be ngang manh va, nua rong, sau, sang
def mat_khien():
    """Tam thep ngoai: gap song giua, mop, gi va vet nau do loang tu nep; vet chem nam tren cac manh va luoi min."""
    C, M, *_ = vien(330, 112); I = o_luoi(C, M, 330, 112, .010); X = np.stack([I[..., 0], SAU(I[..., 0], I[..., 1]), I[..., 1]], 2); o = grid("khien_mat_h", X); P, N = verts(o), normals(o)
    if N[:, 1].mean() > 0: o.data.flip_normals(); N = -N
    f = lambda C: np.array([(x, float(SAU(x, z)), z) for x, z in C]); h = lom(P, f([(.115, -.030), (-.150, .115), (-.095, -.175), (.190, .115), (.060, .235), (-.050, -.02), (-.20, -.02)]), (.034, .060), (.0009, .0018), 5)
    h = h * ss(.004, .030, np.abs(P[:, 0])); deform(o, lambda P, N: P + N * (h + bua(P, 20, 3) * .00016 + .0007 * fbm(P, 6, 2, seed=6))[:, None]); d, _ = bien(P[:, ::2], vien(60, 20)[0]); d = d - .026
    B_ = np.array([(sx * (WK - .058), 0, ZG - .052) for sx in (1, -1)]); B_[:, 1] = SAU(B_[:, 0], B_[:, 2]); g = np.exp(-np.maximum(d, 0) / (.031 * (1 + 1.5 * fbm(P, 7, 3, seed=9)).clip(.12, 3.2)))
    for b in B_: g = np.maximum(g, .9 * np.exp(-np.linalg.norm(P - b, axis=1) / .018))
    cho = ss(-.35, .30, fbm(P * (1, 1, .8), 5.5, 3, seed=41)); g = (g * (.25 + .75 * cho) * (1 + 1.8 * fbm(P, 22, 4, seed=3)) * .95).clip(0, 1); loang = np.exp(-np.maximum(d, 0) / (.060 * (1 + 1.6 * fbm(P, 4.5, 3, seed=19)).clip(.1, 3))) * ss(-.25, .35, fbm(P * (1.3, 1, .7), 12, 5, seed=23)); v = {"gi_": g, "ban_": (np.exp(-np.maximum(d, 0) / .007) * .8).clip(0, 1), "mau_": (loang * .15).clip(0, .15), "em_": (.5 + .42 * ss(.0, 1., np.exp(-((P[:, 2] - .06 - .10 * fbm(P, 3, 2, seed=52)) / .20) ** 2) * ss(.0, .085, d)) - .30 * ss(.10, .0, d) + .26 * fbm(P * (1.2, 1, .7), 4.5, 3, seed=51) + .42 * fbm(P * (1, 1, .75), 14, 4, seed=77)).clip(0, 1)}
    for t, x in v.items(): paint(o, t, x)
    mon(o, canh=.9, them=ss(.004, .0, np.abs(d)) * .8); c = np.empty(len(P) * 4, np.float32); o.data.color_attributes["mon"].data.foreach_get("color", c); o.data.calc_loop_triangles(); F_ = np.empty(len(o.data.loop_triangles) * 3, np.int32); o.data.loop_triangles.foreach_get("vertices", F_); F_ = F_.reshape(-1, 3); P = verts(o); B_TAM.update(v, mon=c.reshape(-1, 4)[:, :2].astype(float), v=P, f=F_, bvh=BVHTree.FromPolygons(P.tolist(), F_.tolist(), all_triangles=True)); m = thep_em(); ra = [o]; sut = np.zeros(len(P))
    for a, b, ng, r, sau, sg in CHEM: q, (a, dd, e, L, ng) = va(o, a, b, ng, None, sg, r, sau); u, w = (P[:, ::2] - a) @ dd, (P[:, ::2] - a) @ e; sut = np.maximum(sut, ss(-.008, -.005, u) * ss(L + .008, L + .005, u) * ss(ng / 2 - .003, ng / 2 - .006, np.abs(w))); q.data.normals_split_custom_set_from_vertices(nghieng(verts(q), normals(q)).tolist()); q.data.materials.append(m); ra.append(q)
    N0 = normals(o); deform(o, lambda P, N: P + N * (-.0050 * sut)[:, None]); o.data.normals_split_custom_set_from_vertices(nghieng(verts(o), N0).tolist()); o.data.materials.append(m); return ra, B_          # giu phap tuyen cu: doc cua ho lam nghieng phap tuyen lan ra ngoai mep manh va


def vien_khien():
    """Nep thep cuon qua mep, tan dinh: quet mat cat doc vien."""
    C, M, s, L, goc = vien(360, 120, day=True); pf = np.array([(.0275, -.0030), (.0264, .0000), (.0262, .0026), (.0250, .0040), (.0225, .0046), (.0125, .0050), (.0055, .0047), (.0022, .0036), (.0006, .0016), (.0, -.0012), (.0, -.0076), (.0006, -.0104), (.0024, -.0122), (.0060, -.0131), (.0180, -.0134), (.0285, -.0134), (.0318, -.0128), (.0330, -.0112), (.0336, -.0085)]); pf = D3(spline(pf, 400), 42); X = np.stack([len_mat(C, M, d, h) for d, h in pf], 1); o = vo("khien_vien_h", np.concatenate([X, X[:1]], 0), nap=False, kin=True); P, N = verts(o), normals(o)
    ho = np.min([np.abs((np.tile(np.r_[s, L][:, None], (1, len(pf))).ravel() - g + L / 2) % L - L / 2) for g in goc], 0); h, sg = vet_chem(P, N, 60, (.008, .035), .0008, 9); m = mop(P, N, 18, (.006, .014), seed=6); deform(o, lambda P, N: P + N * (h * .0005 + m * .0008 + .0003 * bua(P, 60, 2) + .0003 * fbm(P, 16, 3, seed=2) - .0011 * np.exp(-(ho / .0011) ** 2))[:, None])
    ve_gi(o, None, None); P = verts(o); g = (ss(-.05, .55, fbm(P, 11, 4, seed=7))); sau = P[:, 1] - SAU(P[:, 0], P[:, 2]); paint(o, "gi_", (g * .8).clip(0, 1)); paint(o, "ban_", np.where(sau > .008, .42, 0.)); paint(o, "sang_", sg * .5); mon(o, them=np.exp(-(ho / .0014) ** 2) * .8); o.data.materials.append(thep("ThepVien", cu=.65, gi=.60, sang=.66)); o.data.materials.append(thep("ThepVienTrong", cu=.70, gi=.45, sang=.56, ban=.45))
    f = np.empty(len(o.data.polygons) * 3, np.float32); o.data.polygons.foreach_get("center", f); f = f.reshape(-1, 3); o.data.polygons.foreach_set("material_index", ((f[:, 1] - SAU(f[:, 0], f[:, 2])) > .0095).astype(np.int32)); return o


def tram_dinh():
    """Tam dinh tan tren vien (khong cham goc): do dai cung."""
    C, M, s, L, goc = vien(400, 130); r = []
    for a, b, n in zip(goc, np.r_[goc[1:], L], (5, 2, 2, 5)): r += list(np.linspace(a + .040, b - .040, n + (1 if n == 2 else 1)))
    i = [int(np.argmin(np.abs(s - x))) for x in r]; return C[i], M[i]


def go_khien():
    """Long khien: nam tam van doc, khe ho, nut, vet xuoc; boc trong nep thep."""
    C, M, *_ = vien(250, 84); I = o_luoi(C, M, 250, 84, .012); x = I[..., 0]; kh = np.array([-.196, -.099, .002, .104, .198]); d = np.min([np.abs(x - k - .0016 * np.sin(I[..., 1] * 17 + k * 40)) for k in kh], 0); i = np.digitize(x, kh); lech = np.array([.0004, -.0006, .0002, .0007, -.0003, .0003])[i]; X = np.stack([x, SAU(x, I[..., 1]) + GO + lech - .0030 * np.exp(-(d / .0014) ** 2) + .0009 * ss(.0, .035, d), I[..., 1]], 2); o = grid("khien_go_h", X)
    if normals(o)[:, 1].mean() < 0: o.data.flip_normals()
    P, N = verts(o), normals(o); h, sg = vet_chem(P, N, 26, (.015, .07), .0009, 31); hn, _ = vet_chem(P, N, 22, (.05, .20), .0008, 17, huong=(0, 0, 1)); deform(o, lambda P, N: P + N * (h * .0008 + hn * .0014 + .0006 * fbm(P * (6, 1, .5), 14, 4))[:, None]); dm, _ = bien(P[:, ::2], vien(60, 20)[0]); b = np.exp(-np.maximum(dm - .032, 0) / .016)
    for p, r in BONG: b = np.maximum(b, 1.05 * np.exp(-(np.linalg.norm((P - p) * (1, 0, 1), axis=1) / r) ** 2))
    paint(o, "ban_", (b * .45).clip(0, 1)); paint(o, "sang_", 0 * b); mon(o, khe=1.1, them=(hn < -.15) * .7); o.data.materials.append(go_xam()); N = normals(o); o.data.normals_split_custom_set_from_vertices(nm(N + (0, 0, -.22)).tolist()); return o          # go hoi ngua ve mui khien: the dung (mui len tren) don them anh sang tu tren xuong


# ------------------------------------------------------------------ quai deo: theo dung cang tay va nam tay trai
TAYL = dict(tam=rieng("khien", TAY["l"]["c"]), t=KH["khien"][0].T @ TAY["l"]["t"], khuyu=rieng("khien", GOC["lowerarm_l"]), co=rieng("khien", GOC["hand_l"]))
trong_ = lambda x, z: np.stack([x, SAU(x, z) + GO, z + 0 * np.asarray(x)], -1)          # diem tren mat go
def phap_trong(x, z=0.): e = 1e-3; g = (SAU(np.asarray(x) + e, z) - SAU(np.asarray(x) - e, z)) / 2 / e; return nm(np.stack([-g, 1 + 0 * g, 0 * g], -1))
ZQ1, ZQ2 = float(TAYL["tam"][2]) + .004, -.096          # quai nam tay (phia canh phang), quai cang tay
BONG = [((.150, 0, ZQ1), .034), ((-.150, 0, ZQ1), .034), ((.150, 0, ZQ2), .034), ((-.150, 0, ZQ2), .034), ((-.012, 0, -.10), .085), ((.05, 0, .05), .05), ((-.05, 0, .06), .05), ((.0, 0, .03), .05), ((.09, 0, -.07), .035), ((-.09, 0, .08), .035)]          # cho dong bui, bong toi duoi quai


def duong_quai(k):
    """k = 1 quai nam tay, 2 quai cang tay: diem, phap tuyen, be rong, do day theo chieu dai (tu +x sang -x)."""
    z = ZQ1 if k == 1 else ZQ2; x0 = .172 if k == 1 else .165; f = lambda a, b, n: np.linspace(a, b, n)
    if k == 1:
        c, t = TAYL["tam"], TAYL["t"]; xa, xb = .108, -.112; A = trong_(f(x0, xa, 12), z); B = trong_(f(xb, -x0, 12), z); g = c + t * f(.046, -.040, 9)[:, None]; g[:, 2] = z + (g[:, 2] - z) * .5; P = np.vstack([A, g, B]); u = np.r_[np.zeros(12), np.ones(9), np.zeros(12)]
    else:
        a = (z - TAYL["khuyu"][2]) / (TAYL["co"][2] - TAYL["khuyu"][2]); c = TAYL["khuyu"] + (TAYL["co"] - TAYL["khuyu"]) * a; r = .0605; xa, xb = .100, -.118; A, B = trong_(f(x0, xa, 12), z), trong_(f(xb, -x0, 12), z)
        def tiep(p, s): v = p - c; L = math.hypot(v[0], v[1]); return math.atan2(v[1], v[0]) + s * math.acos(r / L)          # goc tiep tuyen tu diem p toi vong tron cang tay
        a0, a1 = tiep(A[-1], 1), tiep(B[0], -1); a1 = a1 + 2 * np.pi if a1 < a0 else a1; q = f(a0, a1, 26); g = np.stack([c[0] + r * np.cos(q), c[1] + r * np.sin(q), 0 * q + z], 1); P = np.vstack([A, g, B]); u = np.r_[np.zeros(12), np.ones(26), np.zeros(12)]
    D = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; s = np.linspace(0, D[-1], 700); Q = np.stack([np.interp(s, D, P[:, i]) for i in range(3)], 1); Q = VL._mem(Q, 260 if k == 1 else 60); T = nm(np.gradient(Q, axis=0)); N = nm(np.stack([T[:, 1], -T[:, 0], 0 * s], 1)); N = N * np.where((N[:, 1:2].mean() > 0), 1, -1); tay = np.interp(s, D, u)
    if k == 1: q = np.stack([0 * s, 0 * s + 1, 0 * s], 1); w = .036 - .015 * ss(.3, 1, tay); d = .0042 + .0036 * ss(.3, 1, tay)
    else: tr = nm(TAYL["co"] - TAYL["khuyu"]); N = nm(N - tr * (N @ tr)[:, None] * tay[:, None]); w = .037 - .003 * tay; d = .0044 + 0 * s
    return Q + N * .0006, N, w, d


def dai(ten, P, N, w, d, thap=False, seg=20, chi=True, seed=0, mat=None, tron=False):
    """Dai da co be rong, do day doi doc duong P; hai mat deu co (khong nam sat mat)."""
    P, N = np.asarray(P, float), np.asarray(N, float); D = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; L = D[-1]; m = seg + 1 if thap else int(L / .0013); s = np.linspace(0, L, m); g = lambda A: np.stack([np.interp(s, D, A[:, i]) for i in range(3)], 1); Q, n = g(P), nm(g(N)); w, d = np.interp(s, D, w), np.interp(s, D, d); T = nm(np.gradient(Q, axis=0)); n = nm(n - T * (n * T).sum(1)[:, None]); B = np.cross(T, n)
    if thap: x, h = np.array([-1, -.90, .90, 1.]), np.array([.22, 1.02, 1.02, .22])
    else: c = np.linspace(-1, 1, 31); x = np.r_[-.97, -1, c * .985, 1, .97, np.linspace(.8, -.8, 7)]; h = np.r_[0, .35, 1 - .34 * np.abs(c) ** 9 + .05 * (1 - c * c), .35, 0, np.zeros(7)]
    H = h[None] * d[:, None]; ch = np.zeros(H.shape); W = x[None] * w[:, None] / 2
    if not thap:
        tr = np.zeros(len(x)); tr[2:33] = 1; S = np.broadcast_to(s[:, None], H.shape); Y = np.stack([S, W, 0 * S + seed], -1); W = W + .0007 * fbm(np.stack([S, np.sign(x)[None] * .1 + 0 * S, 0 * S + seed], -1), 30, 3) * np.sign(x)[None]
        if tron: e = np.minimum(s, L - s)[:, None]; W = W * np.sqrt(np.maximum(1 - (1 - np.clip(e / (w[:, None] * .5), 0, 1)) ** 2.2, 0)).clip(.10)
        if chi: a, ch = khau((w[:, None] / 2 - np.abs(x[None]) * w[:, None] / 2) - .0034, S, .0064, .62, .0009); ch = ch * tr; H = H + a * .0007 * tr
        H = H + tr * (.0005 * fbm(Y * (1, 1.6, 1), 60, 3, seed=seed) - .0009 * ss(.10, .0, np.abs(perlin(Y * (95, 26, 1)))) * ss(.0, .5, perlin(Y * 21 + 5)))
    X = Q[:, None] + B[:, None] * W[..., None] + n[:, None] * H[..., None]; o = vo(ten, X)
    if thap: return sac(o, 70)
    k = len(o.data.vertices) - ch.size; paint(o, "chi_", np.r_[ch.ravel(), np.zeros(k)]); mon(o, nho=1.8, to=6.); o.data.materials.append(mat); return o


def op(ten, c, n, a, b, cao, thap=False, mu=4.5, mat=None, seed=0, nam=(0, 0, 1)):
    """Tam op bo goc (thep) / goi da: hinh chu nhat tron a x b (nua canh theo ngang, doc), day cao, tam c, phap tuyen n."""
    n = don(n); z = don(np.asarray(nam, float) - n * (n @ np.asarray(nam, float))); x = np.cross(n, z); q = 12 if thap else 120; t = np.linspace(0, 2 * np.pi, q, False) + (np.pi / 12 if thap else 0); ex = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / mu); ez = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / mu); R = [(1, -.15), (1.0, .62), (.90, 1.)] if thap else [(1, -.2), (1, .3), (1, .62), (.985, .82), (.955, .95), (.91, 1.)] + [(k, 1.02) for k in np.linspace(.86, .04, 26)]
    o = vo(ten, np.stack([c + x * (ex * a * k)[:, None] + z * (ez * b * k)[:, None] + n * h * cao for k, h in R]))
    if thap: return o
    P, N = verts(o), normals(o); h, sg = vet_chem(P, N, 5, (.006, .02), .0006, 3 + seed); deform(o, lambda P, N: P + N * (.0005 * fbm(P, 60, 4, seed=seed) + .0005 * bua(P, 80, seed) + h * .0004)[:, None]); paint(o, "sang_", sg * .5); mon(o); o.data.materials.append(mat); return o


def goi_da(thap=False):
    """Goi da nho lot giua cang tay va khien, vien khau."""
    a, b, H = .054, .066, .0285; c0 = np.array([-.012, -.103]); q = 16 if thap else 150; t = np.linspace(0, 2 * np.pi, q, False); mu = 3.4; ex = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / mu); ez = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / mu); R = [(1.06, 0), (1.05, .10), (.985, .13), (.965, .42), (.88, .80), (.60, .98), (.12, .97)] if thap else [(1.06, -.02), (1.062, .05), (1.05, .10), (1.01, .115), (.99, .13)] + [(k, .13 + .87 * (1 - (k / .99) ** 5.) ** .62) for k in np.linspace(.985, .03, 48)]
    X = []
    for k, h in R: x, z = c0[0] + ex * a * k, c0[1] + ez * b * k; y = SAU(x, z) + GO; y = y * (1 - h) + (.0100 + H) * h if h > .12 else y + h * H; X.append(np.stack([x, y, z], 1))
    o = vo("goi" + "_hl"[1 + thap], np.stack(X), nap=True)
    if thap: return o
    P, N = verts(o), normals(o); r = np.repeat([k for k, _ in R], q); s = np.tile(t * .06, len(R)); r, s = (np.r_[v, np.zeros(len(P) - len(v))] for v in (r, s)); hk, ck = khau((r - 1.028) * .06, s, .0062, .62, .0009); d2 = np.abs(np.abs(P[:, 0] - c0[0]) - .018); deform(o, lambda P, N: P + N * (hk * .0007 + .0009 * fbm(P, 45, 4) - .0022 * np.exp(-(d2 / .0024) ** 2) * (r < .86) + .0003 * nhan_da(P, 55))[:, None]); paint(o, "chi_", ck); mon(o); o.data.materials.append(da2("DaGoi", ("#17120E", "#3B2F27", "#6E5C4B"), mon_=.5)); return o


def dung_khien():
    lo = khien_thap(); mk, B_ = mat_khien(); print('mat khien', len(mk)); C, M = tram_dinh(); T1 = len_mat(C, M, .0130, .0050); N1 = -phap_trong(T1[:, 0]); T2 = len_mat(C, M, .0175, -.0134); td = thep("ThepDinh", cu=.75, gi=.5, sang=.62); dn = dinh_tan("dn_h", T1, N1, .0058, .50, td); dt = dinh_tan("dt_h", T2, -N1, .0052, .42, td); Bn = -phap_trong(B_[:, 0]); db = dinh_tan("db_h", B_ + Bn * .0004, Bn, .0092, .50, td)
    nhom("khien", [lo], mk + [vien_khien(), go_khien(), dn, dt, db], 1.06); nhom("khien", [dinh_tan("dn_l", T1, N1, .0058, .50, thap=True), dinh_tan("db_l", B_ + Bn * .0004, Bn, .0092, .50, thap=True)], [copy(dn), copy(db)], .9)
    mq = ("#281812", "#603E2F", "#8A654F"); dq, top = da2("DaQuai", mq, mon_=.65), thep("ThepOp", cu=.70, gi=.45, sang=.56); Lp, Hp, Lo, Ho, D_ = [], [], [], [], []
    for k in (1, 2):
        P, N, w, d = duong_quai(k); Lp.append(dai("quai%d_l" % k, P, N, w, d, True, (24, 32)[k - 1])); Hp.append(dai("quai%d_h" % k, P, N, w, d, seed=k, mat=dq)); z = ZQ1 if k == 1 else ZQ2
        for s in (1, -1):
            x = s * ((.172 if k == 1 else .165) - .004); c = trong_(np.array(x), z) + phap_trong(np.array(x)) * .0008; n = phap_trong(np.array(x)); [L_.append(op("op%d%d_%s" % (k, s, e), c, n, .0215, .0250, .0068, thap=e == "l", mat=top, seed=k * 3 + s)) for L_, e in ((Lo, "l"), (Ho, "h"))]; D_ += [(c + n * .0068 + V(0, 0, e), n) for e in (.0115, -.0115)]
    nhom("khien", [Lp[0]], [Hp[0]], .85); nhom("khien", [Lp[1]], [Hp[1]], .85)
    A, B = np.array([-.128, ZQ1]), np.array([.120, ZQ2]); u = np.linspace(-.05, 1.05, 60); q = A + (B - A) * u[:, None]; x, z = q[:, 0] + .006 * np.sin(np.pi * u), q[:, 1]; P = trong_(x, z); N = phap_trong(x); de = np.maximum(ss(.017, .010, np.abs(u - .0) * .325), ss(.017, .010, np.abs(u - 1.) * .325)); de = np.maximum(ss(.24, .12, u), ss(.76, .88, u)); P = P + N * (.0004 + .0050 * de + .010 * np.exp(-((x - .045) / .03) ** 2) * 0)[:, None]          # quai cheo nam sat go, hai dau de len hai quai ngang
    P = VL._mem(P, 6); Hc, Lc = dai("cheo_h", P, N, np.full(60, .031), np.full(60, .0040), seed=5, mat=da2("DaCheo", mq, mon_=.55, sang=1.06), tron=True), dai("cheo_l", P, N, np.full(60, .031), np.full(60, .0040), True, 12); nhom("khien", [Lc], [Hc], .8); nhom("khien", [goi_da(True)], [goi_da()], .6)
    D_ += [(P[i] + N[i] * .0042, N[i]) for i in (3, 56)]; c, n = np.array([a for a, _ in D_]), np.array([a for _, a in D_]); nhom("khien", Lo, Ho, .9); nhom("khien", [dinh_tan("dq_l", c, n, .0056, .52, thap=True)], [dinh_tan("dq_h", c, n, .0056, .52, td)], .9)


# ================================================================== 3. VO KIEM (goc o mieng, mui o -z, -y ra ngoai)          be ngang wv, wi di theo BL cua luoi: long mieng .0346 > .0340
wv = lambda z: np.interp(-np.asarray(z, float), [0, .30, .68, LV], [.0360, .0347, .0320, .0309]); tv = lambda z: np.interp(-np.asarray(z, float), [0, .30, .68, LV], [.0128, .0122, .0106, .0100]); ZCH = -(LV - .128)          # ZCH: mieng op chuoi vo
def lat_cat(z, w, t, n, gap=1.18):
    """Vong mat cat hinh la co song giua."""
    a = np.linspace(0, 2 * np.pi, n, False); c, s = np.cos(a), np.sin(a); x = np.sign(c) * np.abs(c) ** .92; y = np.sign(s) * (1 - np.abs(x) ** gap).clip(0) ** .72; return np.stack([w * x, t * y, np.full(n, z)], 1)
def ong_vo(ten, hang, n, nap=False): return vo(ten, np.stack([lat_cat(z, w, t, n) for z, w, t in hang]), nap=nap)
def hang_deu(h, m): return D3_3(np.asarray(h, float), m)
def D3_3(h, m): L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]; u = np.linspace(0, L[-1], m); return np.stack([np.interp(u, L, h[:, i]) for i in range(3)], 1)


def dung_vo():
    NL, NH = 16, 96; ds = lambda zs, d: [(z, float(wv(z)) + e, float(tv(z)) + e) for z, e in zip(zs, np.broadcast_to(d, len(zs)))]; th, dvo, dsam = thep("ThepVo", cu=.55, gi=.34, sang=.82), da2("DaVo", ("#2A1E17", "#523C30", "#6A5344"), mon_=.45, van_=.22, nut_=.12, nham=(.64, .80, .62)), da2("DaVoSam", ("#231D18", "#483B32", "#74655A"), mon_=.42, van_=.25, nham=(.62, .78, .58))
    # than da boc go: song giua, duong khau mat trong, vet sot
    lo = ong_vo("vo_l", ds([-.156, -.30, -.45, -.58, ZCH - .002], 0), NL); zz = np.linspace(-.030, ZCH - .012, 440); hi = ong_vo("vo_h", ds(zz, 0), NH); P, N = verts(hi), normals(hi); m = P[:, 1] > .002; d = np.abs(P[:, 0]); hk, ck = khau(np.where(m, d, 9) - .0042, P[:, 2], .0070, .62, .0009); R = np.random.default_rng(5); h, sg = gach(P, xuoc_nn(P, 18, (.012, .060), R), .0015); mp = lom(P, P[R.integers(len(P), size=9)], (.012, .024), (.6, 1.), 4) * ss(.0005, .0045, np.abs(P[:, 1]))
    deform(hi, lambda P, N: P + N * ((.35 + .65 * ss(1., .86, d / wv(P[:, 2]))) * np.where(m, .0014 * np.exp(-(d / .0030) ** 2) - .0022 * np.exp(-(d / .0007) ** 2), .0008 * np.exp(-(d / .0022) ** 2)) + hk * .0007 + h * .0006 + mp * .0009 + .0008 * fbm(P * (1, 1, .5), 34, 4) + .0002 * nhan_da(P, 42, huong=(0, 0, 1)))[:, None]); paint(hi, "chi_", ck); paint(hi, "sang_", sg * .4); mon(hi); hi.data.materials.append(dvo)
    # quan day da duoi mieng (anh rear) nam giua hai dai treo
    zz = np.linspace(-.034, -.155, 340); W = np.stack([lat_cat(z, float(wv(z)), float(tv(z)) - .0004, NH, 1.45) for z in zz]); A = np.arange(NH) / NH; f = (-zz[:, None] / .0072 + A[None]) % 1; g = np.sqrt(np.maximum(1 - (2 * f - 1) ** 2, 0)); X = W + nm(W * (1, 1.6, 0)) * (.0008 + .0024 * g + .0003 * perlin(np.stack([W[..., 0] * 90, W[..., 1] * 90 + 3, zz[:, None] * 300 + 0 * W[..., 0]], -1)))[..., None]; qh = vo("quan_h", X, nap=False); mon(qh, nho=1.8, to=5., them=(1 - g).ravel() ** 3 * .9); qh.data.materials.append(dsam); ql = ong_vo("quan_l", ds([-.036, -.0585, -.104, -.153], .0026), NL)
    nhom("vo", [lo], [hi], .88); nhom("vo", [ql], [qh], 1.15)
    # mieng thep co moi cuon + long toi
    wi, ti = .0346, .0052; mieng = [(-.016, wi, ti), (.0030, wi, ti), (.0066, wi + .0012, ti + .0014), (.0078, .0362, .0110), (.0066, .0394, .0166), (.0028, .0403, .0176), (-.0006, .0394, .0166), (-.0026, .0377, .0146), (-.0045, .0375, .0144)] + ds([-.0300], .0019) + ds([-.0315, -.0335, -.0360, -.0380, -.0392], [.0030, .0038, .0038, .0026, .0004])
    mh = ong_vo("mieng_h", hang_deu(mieng, 150), NH); P, N = verts(mh), normals(mh); R = np.random.default_rng(6); h, sg = gach(P, xuoc_nn(P, 9, (.008, .024), R), .0008); mp = lom(P, P[R.integers(len(P), size=6)], (.006, .012), (.5, 1.), 3); deform(mh, lambda P, N: P + N * (.0003 * fbm(P, 70, 4) + .0004 * bua(P, 70) + h * .0004 + mp * .0008 * (P[:, 2] < .0))[:, None]); ve_gi(mh, np.abs(P[:, 2] + .031), rong=.008, manh=.6); paint(mh, "sang_", sg * .5); mon(mh); mh.data.materials.append(th); lt = ong_vo("long_h", [(-.0455, .0010, .0002), (-.0450, wi * .9, ti * .9), (-.044, wi, ti), (-.014, wi + .0001, ti + .0001)], NH); lt.data.flip_normals(); lt.data.materials.append(lot_toi())
    ml = ong_vo("mieng_l", [(-.0440, .0012, .0003), (-.0440, wi, ti), (.0040, wi, ti), (.0078, .0362, .0110), (.0055, .0399, .0172), (-.0022, .0383, .0153), (-.0045, .0375, .0144)] + ds([-.0305, -.0335, -.0375, -.0392], [.0020, .0036, .0034, .0002]), NL); ml["trong"] = 3 * NL; nhom("vo", [ml], [mh, lt], 1.)
    # op mui thep
    t = np.r_[np.linspace(0, .8, 60), .8 + .2 * (1 - (1 - np.linspace(0, 1, 50)[1:]) ** 1.6)]; pw = lambda t: float(wv(ZCH)) * (1 - t ** 2.5 * .985) + .0016 * (1 - t); pt = lambda t: float(tv(ZCH)) * (1 - t ** 3.2 * .975) + .0016 * (1 - t); ch = [(ZCH - .128 * x, pw(x), pt(x)) for x in t]; co = [(ZCH + .0040, pw(0) - .0014, pt(0) - .0014), (ZCH + .0038, pw(0) + .0010, pt(0) + .0010), (ZCH + .0020, pw(0) + .0020, pt(0) + .0020), (ZCH - .0040, pw(0) + .0020, pt(0) + .0020), (ZCH - .0062, pw(.05) + .0008, pt(.05) + .0008), (ZCH - .0072, pw(.056), pt(.056))]
    oh = ong_vo("mui_h", hang_deu(co + [c for c in ch if c[0] < ZCH - .009], 220), 120, nap=True); P, N = verts(oh), normals(oh); R = np.random.default_rng(8); h, sg = gach(P, xuoc_nn(P, 12, (.010, .045), R), .0009); mp = lom(P, P[R.integers(len(P) * 2 // 3, size=7)], (.008, .015), (.4, .9), 9) * ss(.0005, .0040, np.abs(P[:, 1])); deform(oh, lambda P, N: P + N * (ss(-LV + .001, -LV + .022, P[:, 2]) * ss(1.0, .88, np.abs(P[:, 0]) / (wv(ZCH) * (1 - ((ZCH - P[:, 2]) / .128).clip(0, 1) ** 2.5) + 1e-4)) * (P[:, 2] < ZCH - .009))[:, None] * (.0009 * np.exp(-(P[:, 0] / .0016) ** 2) * (np.abs(P[:, 1]) > .002) + .0003 * fbm(P, 60, 4) + .0004 * bua(P, 60) + h * .0005 + mp * .0009)[:, None]); ve_gi(oh, np.abs(P[:, 2] - ZCH + .006), rong=.012, manh=.7); paint(oh, "sang_", sg * .6); mon(oh); oh.data.materials.append(th)
    ol = ong_vo("mui_l", [co[0], co[1], co[3], co[5]] + [(ZCH - .128 * x, pw(x), pt(x)) for x in (.28, .50, .68, .82, .92, .975, 1.)], NL, nap=True); nhom("vo", [ol], [oh], 1.05)
    # hai dai treo, quai va khoen
    Lb, Hb, Lk, Hk = [], [], [], []
    for i, z0 in enumerate((-.0500, -.1580)):
        b = lambda q, d: [(z0 + a * .0085, float(wv(z0)) + e, float(tv(z0)) + e) for a, e in zip(q, d)]; bl = ong_vo("dai%d_l" % i, b((1, .94, -.94, -1), (.0004, .0033, .0033, .0004)), NL); bh = ong_vo("dai%d_h" % i, hang_deu(b((1, 1, .93, .5, 0, -.5, -.93, -1, -1), (.0002, .0022, .0031, .0034, .0035, .0034, .0031, .0022, .0002)), 60), NH); P, N = verts(bh), normals(bh); s = np.arctan2(P[:, 1], P[:, 0]) * .024; hk, ck = khau(.0085 - np.abs(P[:, 2] - z0) - .0024, s, .0058, .62, .0008); deform(bh, lambda P, N: P + N * (hk * .0006 + .0005 * fbm(P, 60, 4))[:, None]); paint(bh, "chi_", ck); mon(bh); bh.data.materials.append(dvo); Lb.append(bl); Hb.append(bh)
        x0 = .0130; f = lat_cat(z0, float(wv(z0)) + .0033, float(tv(z0)) + .0033, 400); f = f[f[:, 1] < 0]; f = f[np.argsort(f[:, 0])]; y0 = float(np.interp(x0, f[:, 0], f[:, 1])); g = (np.interp(x0 + .004, f[:, 0], f[:, 1]) - np.interp(x0 - .004, f[:, 0], f[:, 1])) / .008; n = don(V(g, -1, 0)); c = V(x0, y0, z0)
        for L_, e in ((Lk, "l"), (Hk, "h")): L_.append(op("tai%d_%s" % (i, e), c + V(0, 0, -.0035), n, .0062, .0098, .0052, thap=e == "l", mat=dsam, seed=i))
        ck_ = c + n * .0032 + V(0, 0, -.0185); ex = np.cross(n, (0, 0, 1)); nn = don(n + V(0, 0, -.12)); ez = np.cross(ex, nn)
        for L_, q, k, e in ((Lk, 14, 5, "l"), (Hk, 120, 24, "h")): a, v = np.linspace(0, 2 * np.pi, q, False), np.linspace(0, 2 * np.pi, k, False); r = ex * np.cos(a)[:, None] + ez * np.sin(a)[:, None]; X = ck_ + r[:, None] * (.0118 + .0021 * np.cos(v))[None, :, None] + nn * (.0021 * np.sin(v))[None, :, None]; o = vo("khoen%d_%s" % (i, e), np.concatenate([X, X[:1]], 0), nap=False); L_.append(o); e == "h" and (mon(o), o.data.materials.append(bpy.data.materials.get("ThepKhoen") or thep("ThepKhoen", cu=.6, gi=.4, sang=.9)))
        dl = [dinh_tan("dt%d_%s" % (i, e), c + n * .0052 + V(0, 0, .0010), n, .0030, .55, None if e == "l" else th, thap=e == "l") for e in "lh"]; Lk.append(dl[0]); Hk.append(dl[1])
    nhom("vo", Lb, Hb, .95); nhom("vo", Lk[0:1] + Lk[3:4], Hk[0:1] + Hk[3:4], 1.); nhom("vo", Lk[1:2] + Lk[4:5], Hk[1:2] + Hk[4:5], 1.); nhom("vo", Lk[2:3] + Lk[5:6], Hk[2:3] + Hk[5:6], 1.)


# ================================================================== nuong chung mot bo anh, tach ba mon, dat vao the goc
def xep(lo):
    """Xep UV: thu vai cach xep cua Blender, giu cach phu kin nhat. Tra ve phan dien tich da phu."""
    me = lo.data; lay_ = me.uv_layers.active.data; k = len(me.loops); me.calc_loop_triangles(); li = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", li); tot = (0, None); u0 = np.empty(k * 2, np.float32); lay_.foreach_get("uv", u0)
    for sm in ("CONCAVE", "AABB"):
        for rm in ("CARDINAL", "ANY", "AXIS_ALIGNED"):
            me.uv_layers.active.data.foreach_set("uv", u0); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.pack_islands(margin=.0030, rotate=True, rotate_method=rm, shape_method=sm); bpy.ops.object.mode_set(mode="OBJECT"); u = np.empty(k * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", u); q = u.reshape(-1, 2)[li].reshape(-1, 3, 2); e, f = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; dt = float(np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum() / 2); print("   xep", sm, rm, round(dt, 3), q.max((0, 1)).round(2)); tot = max(tot, (dt, sm + rm, u), key=lambda t: t[0])
    me.uv_layers.active.data.foreach_set("uv", tot[2]); return tot[0]


def xoa_vach(A):
    """Bo cac vach AO rong mot diem tren kim loai: luc nuong, mau lay lech trong mot diem anh chui vao khe .12 mm duoi mep manh va nen bi toi han. Thay bang trung vi 3 x 3; vet that rong hon nen con nguyen."""
    for _ in range(2): m = np.median(np.stack([np.roll(A[..., 0], (y, x), (0, 1)) for y in (-1, 0, 1) for x in (-1, 0, 1)]), 0); k = (A[..., 0] < m - .06) & (A[..., 2] > .5); A[..., 0][k] = m[k]; print("   vach AO", int(k.sum()))
    return A


def thu_nho(ten, S, lo):
    """Anh nuong gap doi co S (hoac dung co S) -> co S: lap cac diem truot tia bang diem ben canh, long toi trong mieng vo thi phap tuyen phang, lay trung binh 2 x 2 cho net het rang cua."""
    A = {k: None for k in ("BC", "N", "ORM")}
    for k in A: i = bpy.data.images.load(os.path.join(TEX, "%s_%s.png" % (ten, k)), check_existing=False); i.colorspace_settings.name = "sRGB" if k == "BC" else "Non-Color"; A[k] = pixels(i)[..., :3].copy(); bpy.data.images.remove(i)
    n = A["BC"].shape[0]; z = A["N"][..., 2] * 2 - 1; hong = z < .06; hong |= sum(np.roll(hong, d, ax) for ax in (0, 1) for d in (1, -1)) > 0; print("   diem phap tuyen nguoc", int(hong.sum())); rong = (A["BC"].max(-1) < 1.5 / 255) | hong
    for _ in range(24):          # lap dan tu ngoai vao
        m = [np.roll(~rong, d, ax) for ax in (0, 1) for d in (1, -1)]; w = sum(x.astype(np.float32) for x in m); k = rong & (w > 0)
        for t in A: A[t][k] = sum(np.roll(A[t], d, ax)[k] * x[k][:, None] for x, (ax, d) in zip(m, ((0, 1), (0, -1), (1, 1), (1, -1)))) / w[k][:, None]
        rong = rong & ~k
    A["N"][rong] = (.5, .5, 1); A["ORM"][rong] = (1, .8, 0); a = np.empty(len(lo.data.vertices), np.float32); lo.data.attributes["trong_"].data.foreach_get("value", a); u = np.empty(len(lo.data.loops) * 2, np.float32); lo.data.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2) * n
    for p in lo.data.polygons:
        if all(a[v] > .5 for v in p.vertices): q = u[list(p.loop_indices)]; x0, y0 = np.floor(q.min(0)).astype(int); x1, y1 = np.ceil(q.max(0)).astype(int) + 1; A["N"][y0:y1, x0:x1] = (.5, .5, 1)
    A["ORM"] = xoa_vach(A["ORM"]); lo.data.attributes["go_"].data.foreach_get("value", a); k = np.zeros((n, n), bool)
    for p in lo.data.polygons:          # to cac tam giac nam tren mat go vao mat na k
        if all(a[v] > .5 for v in p.vertices):
            q = u[list(p.loop_indices)]
            for i in range(1, len(q) - 1): b = q[[0, i, i + 1]]; x0, y0 = np.floor(b.min(0)).astype(int); x1, y1 = np.ceil(b.max(0)).astype(int) + 1; X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5); e = [(b[j][0] - b[j - 1][0]) * (Y - b[j - 1][1]) - (b[j][1] - b[j - 1][1]) * (X - b[j - 1][0]) for j in range(3)]; k[y0:y1, x0:x1] |= np.all([v >= -.7 for v in e], 0) | np.all([v <= .7 for v in e], 0)
    print("   AO mat go: %d diem, trung vi %.2f" % (k.sum(), np.median(A["ORM"][k, 0]) if k.any() else 0)); A["ORM"][k, 0] = .6 + .4 * A["ORM"][k, 0]; f = n // S          # bong nuong tren go khong duoi .6
    for k in A:
        B = A[k].reshape(S, f, S, f, 3).mean((1, 3)) if f > 1 else A[k]
        if k == "N": B = B * 2 - 1; B = nm(B) * .5 + .5
        array_png("%s_%s" % (ten, k), B, k != "BC")
    for i in bpy.data.images:
        if i.filepath and os.path.basename(i.filepath).startswith(ten + "_"): i.reload()


def nuong(ten, size, cage=.0040, gap=1):
    """Nuong tat ca cac nhom (tach xa nhau theo x) vao mot bo anh co size (gap = 2: nuong gap doi roi thu nho), cat thanh ba mon va dat vao the goc."""
    L, H = [], []; so = ["kiem", "khien", "vo"]
    for i, g in enumerate(G):
        for o in g["lo"]:
            ti_le(o, g["k"]); n = len(o.data.vertices); [o.data.attributes.new(a, "FLOAT", "POINT").data.foreach_set("value", np.full(n, x, np.float32)) for a, x in (("lech_", i * 1.6), ("mon_id", so.index(g["mon"])))]; o.data.attributes.new("trong_", "FLOAT", "POINT").data.foreach_set("value", (np.arange(n) < o.get("trong", 0)).astype(np.float32)); o.data.attributes.new("go_", "FLOAT", "POINT").data.foreach_set("value", ((np.arange(n) >= o["go"][0]) & (np.arange(n) < sum(o["go"])) if "go" in o else np.zeros(n)).astype(np.float32)); o.data.materials.clear(); deform(o, lambda P, N: P + (i * 1.6, 0, 0)); L.append(o)
        for o in g["hi"]: o.location.x += i * 1.6; H.append(o)
    lo = join(L, ten); bpy.context.view_layer.update(); print("thap %d, cao %d tam giac" % (tris(lo), sum(tris(o) for o in H))); ph = xep(lo); print("phu UV %.2f, %.0f diem anh / met" % (ph, size * math.sqrt(ph / 1.9)))
    if "--xep" in AR: print("  ".join("%s %d" % (o.name, tris(o)) for o in sorted(H, key=tris, reverse=True))); sys.exit(0)
    bake(lo, H, ten, size * gap, cage, ao=14 if gap > 1 or size < 1500 else 40); thu_nho(ten, size, lo); x, k = (np.empty(len(lo.data.vertices), np.float32) for _ in "ab"); lo.data.attributes["lech_"].data.foreach_get("value", x); lo.data.attributes["mon_id"].data.foreach_get("value", k); deform(lo, lambda P, N: P - np.outer(x, (1, 0, 0))); ra = []
    for i, m in enumerate(so):
        if not (np.abs(k - i) < .5).any(): continue
        o = copy(lo, TEN[m]); o.data.name = TEN[m]; bm = bmesh.new(); bm.from_mesh(o.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.verts[j] for j in np.nonzero(np.abs(k - i) > .5)[0]], context="VERTS"); bm.to_mesh(o.data); bm.free(); [o.data.attributes.remove(o.data.attributes[a]) for a in ("lech_", "mon_id", "trong_", "go_")]; o.data.transform(mt(m)); o.data.update(); rigid(o, XUONG[m]); ra.append(o)
    bpy.data.objects.remove(lo); return ra


def goc_nhin(k, c, d): M, o = KH[k]; return dict(center=tuple(o + M @ np.array(c, float)), dir=tuple(M @ np.array(d, float)), theo=XUONG[k])
def chup(ds, px=1000, dau=""):
    A = dict(front=dict(view="front"), side=dict(view="side"), rear=dict(view="rear"), chien=dict(view="chien"), chay=dict(view="tq", the="chay"), chay2=dict(view="tqr2", the="chay"), tqr=dict(view="tqr"), chiens=dict(view="tqr", the="chien"), chiens2=dict(view="left", the="chien"),
             khien=dict(width=.92, **goc_nhin("khien", (0, 0, 0), (0, -1, 0))), khien2=dict(width=.46, **goc_nhin("khien", (.13, 0, .20), (.35, -1, .25))), long=dict(width=.92, **goc_nhin("khien", (0, 0, 0), (0, 1, 0))), long2=dict(width=.50, **goc_nhin("khien", (.02, .05, .01), (.75, 1, .45))), quai=dict(width=.55, **goc_nhin("khien", (.0, .08, .01), (.9, .55, .5))), quai2=dict(width=.55, **goc_nhin("khien", (.0, .08, .01), (-.9, .55, .3))),
             kiem=dict(width=1.12, **goc_nhin("kiem", (0, 0, .30), (0, -1, 0))), chuoi=dict(width=.34, **goc_nhin("kiem", (0, 0, -.09), (.25, -1, .1))), luoi=dict(width=.22, **goc_nhin("kiem", (0, 0, .51), (.35, -1, .0))), can=dict(width=.10, **goc_nhin("kiem", (0, 0, .30), (.1, -1, .1))), mui=dict(width=.26, **goc_nhin("kiem", (0, 0, .71), (.2, -1, .2))),
             vo=dict(width=.95, **goc_nhin("vo", (0, 0, -.40), (0, -1, 0))), mieng=dict(width=.27, **goc_nhin("vo", (0, 0, -.08), (.3, -1, .55))), mui_vo=dict(width=.27, **goc_nhin("vo", (0, 0, -.73), (.5, -1, -.1))), vo_sau=dict(width=.30, **goc_nhin("vo", (0, 0, -.12), (-.5, 1, .2))))
    for t in ds: a = dict(A[t]); toan = "width" not in a; shoot("_vu_khi_" + dau + t, a.pop("view", "front"), px=px if toan else 1000, only=None if toan or t.startswith("quai") else [o for o in bpy.data.objects if o.name.split(".")[0] in TEN.values() or o.get("cao")], **a)


# ================================================================== chay
if __name__ == "__main__":
    reset()
    if XEM: ra = load_part("_vk_thu" if "--thu" in AR else "vu_khi"); ghost(skip=("vu_khi", *lay("bo", []))); chup(CHUP or ["front", "side", "rear", "chien"]); sys.exit(0)
    for k, f in (("kiem", dung_kiem), ("khien", dung_khien), ("vo", dung_vo)):
        if k in MON: f(); print("%.0fs %s: thap %d, cao %d" % (time.time() - T0, k, sum(tris(o) for g in G if g["mon"] == k for o in g["lo"]), sum(tris(o) for g in G if g["mon"] == k for o in g["hi"])))
    if CAO:
        THAP = "--thap" in AR
        for g in G:
            for o in g["lo"]: o.hide_render = not THAP; o.matrix_world = mt(g["mon"]); rigid(o, XUONG[g["mon"]]); o["cao"] = 1
            for o in g["hi"]: o.hide_render = THAP; o.matrix_world = mt(g["mon"]); rigid(o, XUONG[g["mon"]]); o["cao"] = 1
        ghost(skip=("vu_khi", *lay("bo", []))); chup(CHUP or ["khien", "kiem"], dau="cao_"); sys.exit(0)
    co = int(lay("co", ["512" if NHO else "2048"])[0]); THU = "_vk_thu" if "--thu" in AR else "vu_khi"; ra = nuong(THU, co, gap=1); finish(THU, ra, 9000)
    for g in G:
        for o in g["hi"]: bpy.data.objects.remove(o)
    bpy.context.view_layer.update()
    ghost(skip=("vu_khi", *lay("bo", []))); chup(CHUP or ["front", "side", "rear", "chien"], dau="thu_" if "--thu" in AR else ""); print("%.0fs XONG" % (time.time() - T0))
