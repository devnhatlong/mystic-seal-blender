"""Bo phan "vat": tu eo toi dui (tru chan va vo kiem): vat ao chan bong, giap luoi, lop vai toi, day thung quanh eo + nut + hai dau buong, dai kiem + khoa + day treo vo kiem, tui da.
Chay:  python chay.py bo_phan/vat.py                             dung day du: nuong 2048, gan xuong, luu parts/vat.blend
       python chay.py bo_phan/vat.py that 2048 <px> <goc...>     nhu tren roi chup
       python chay.py bo_phan/vat.py cao <px> <o luoi mm> <goc...>   chi ban cao, chup nhanh (khong nuong)
       python chay.py bo_phan/vat.py thap 0 <px> <goc...>        chi luoi thap, xam (khong co goc: ghi file tam de chup voi cac bo phan khac)
       python chay.py bo_phan/vat.py thu <anh> <px> <goc...>     nuong thu nho, khong dung toi parts/ (bien VAT_TAM: noi de file tam)
       python chay.py bo_phan/vat.py xem vat|thu <px> <goc...>   chup lai ban da nuong; bien VAT_HOP=1: dat canh cac bo phan that trong parts/ thay cho khoi xam
       python chay.py bo_phan/vat.py ts                          chi tinh lai trong so vat ao / giap luoi / lop toi roi luu, khong nuong
       python chay.py bo_phan/vat.py kt                          kiem tra bang so: dui co choi ra khoi vat ao / giap luoi khong (bien KT: danh sach tham so khac de thu)"""
from vat_lieu import *
import vat_lieu as VL
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
CHE = AR[0] if AR else "that"; TAM_ = os.path.join(os.environ.get("VAT_TAM", TEX), "_vat_thu.blend")
bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)

VKT = don(VO_KIEM[1] - VO_KIEM[0]); VKN = V(.72, .69, 0); VKN = don(VKN - VKT * (VKN @ VKT)); VKB = np.cross(VKN, VKT)          # vo kiem (khop voi bo_phan/vu_khi.py): truc mieng -> mui, phap tuyen mat ngoai, be ngang
vk = lambda s, b=0., n=0.: VO_KIEM[0] + VKT * s + VKB * b + VKN * n

# ================================================================== 1. mat hong: moi mon deu dua vao day.   a = goc do quanh nguoi: 0 truoc (-Y), 90 ben TRAI (+X), -90 ben phai, 180 sau
ZT, CY = 1.045, -.008                   # dinh vat ao (duoi giap nguc), tam elip theo y
_K = spline(np.array([(.470, .2745, .2320), (.545, .2645, .2235), (.650, .2505, .2120), (.800, .2285, .1915), (.900, .2120, .1770), (1.000, .1895, .1600), (1.040, .1770, .1500), (1.090, .1620, .1370)]), 400)      # z, rx, ry cua mat GIUA lop vai
BK = lambda z: (np.interp(z, _K[:, 0], _K[:, 1]), np.interp(z, _K[:, 0], _K[:, 2]))
SANG_VAI, PHAN_CHIEU = .61, .25           # do sang mau vai chan bong (khop anh ca the dung lan the chien dau); Specular cua MB_vat: .5 thi vai toi bi phu mot lop xam nhat
DAY_V, PHONG = .011, .0084              # do day lop vai, do phong cua o chan
rad = np.radians


def nep(a, z):
    """Nep nang mem cua vat ao (met), 0 o eo, tang dan toi gau."""
    t = ((ZT - z) / (ZT - .545)).clip(0, 1.2); w = perlin(np.stack([np.cos(a) * 1.6, np.sin(a) * 1.6, z * 2.2], -1), 3); return .55 * t ** 1.7 * (.0062 * np.sin(3 * a + .9) + .0058 * np.sin(5 * a + 2.3 + 1.2 * w) + .0045 * np.sin(8 * a + .4 + 2 * w) + .008 * w)


def hong(A, Z, off=0., co_nep=True):
    """Diem tren mat hong tai goc A (do), cao Z, cach mat giua vai `off` met ra ngoai -> (P, phap tuyen)."""
    A, Z = np.broadcast_arrays(np.asarray(A, float), np.asarray(Z, float)); a = rad(A); rx, ry = BK(Z); r1, r2 = BK(Z + .004); sn, cs = np.sin(a), np.cos(a); n = np.stack([sn / rx, -cs / ry, 0 * a], -1); L = np.linalg.norm(n, axis=-1); n = n / L[..., None]; n[..., 2] = -((r1 - rx) * np.abs(sn) + (r2 - ry) * np.abs(cs)) / .004; n = nm(n)
    P = np.stack([rx * sn, CY - ry * cs, Z], -1); return P + n * ((nep(a, Z) if co_nep else 0) + off)[..., None], n


def goc_z(P): rx, ry = BK(P[:, 2]); return np.degrees(np.arctan2(P[:, 0] / rx, -(P[:, 1] - CY) / ry))


def phap(P): return hong(goc_z(np.asarray(P, float)), np.asarray(P, float)[:, 2])[1]


# ------------------------------------------------------------------ dai kiem: cao do theo goc (quang cheo xuong hong trai)
_DA = np.array([-180, -160, -139, -115, -90, -60, -30, 0, 30, 60, 85, 103, 120, 150, 180.]); _DZ = np.array([.995, 1.008, 1.013, 1.013, 1.010, 1.006, 1.000, .993, .976, .946, .920, .911, .923, .959, .995])
_tA = np.arange(-540, 541, 5.); _tZ = np.interp((_tA + 180) % 360 - 180, _DA, _DZ)
for _ in range(6): _tZ = .5 * _tZ + .25 * (np.roll(_tZ, 1) + np.roll(_tZ, -1))
z_dai = lambda a: np.interp((np.asarray(a, float) + 180) % 360 - 180, _tA, _tZ)

# ------------------------------------------------------------------ bon tam vat ao, di tu khe truoc VONG SANG PHAI: a tu -14 ve -374.   z_ho: cao do bat dau xe
Z_BEN, Z_SAU = .850, .893
_kb = lambda z, z0: ((z0 - z) / (z0 - .545)).clip(0, 1.15)
E1 = lambda z: np.interp(z, (.50, .545, .80, .90, 1.02), (-25.2, -24.3, -19.0, -16.8, -14.2)); E4 = lambda z: -360 + np.interp(z, (.50, .545, .80, .90, 1.02), (3.2, 2.4, -7.7, -10.8, -13.6))
TAM = (dict(e=(E1, lambda z: -126 + 3.4 * _kb(z, Z_BEN)), u=(0, 7.), ho=(9., Z_BEN), loe=(.002, .002), xanh=1.),            # truoc phai
       dict(e=(lambda z: -126 - 2.2 * _kb(z, Z_BEN), lambda z: -182 + 9. * _kb(z, Z_SAU)), u=(7., 10.5), ho=(Z_BEN, Z_SAU), loe=(-.003, .001), xanh=0.),        # sau phai
       dict(e=(lambda z: -182 - 4.5 * _kb(z, Z_SAU), lambda z: -234 + 1.7 * _kb(z, Z_BEN)), u=(10.5, 14.), ho=(Z_SAU, Z_BEN), loe=(.001, -.003), xanh=0.),       # sau trai
       dict(e=(lambda z: -234 - 2.6 * _kb(z, Z_BEN), E4), u=(14., 22.5), ho=(Z_BEN, 9.), loe=(.002, .002), xanh=1.))          # truoc trai
HANG = 8.                               # so o chan theo chieu cao
VIEN = .0205                            # be rong dai vien
SUT = ((-52, .0014, 3.6), (-155, .0016, 3.2), (-196, .0012, 4.), (-262, .0013, 4.2), (-318, .0018, 3.4))          # cho gau suon, xo len: (goc, sau, rong do)
gau = lambda a: .5545 - .0165 * np.cos(2 * rad(a)) + .024 * np.exp(-((np.abs((np.asarray(a, float) + 182 + 180) % 360 - 180) / 40) ** 2)) + sum(d * np.exp(-((a - g) / w) ** 2) for g, d, w in SUT) + .0012 * np.sin(rad(a) * 5 + 1) + .0008 * np.sin(rad(a) * 11) + .021 * (ss(-72, -124, np.asarray(a, float)) * (np.asarray(a) > -126) + ss(-290, -236, np.asarray(a, float)) * (np.asarray(a) < -234))          # goc sau cua hai tam truoc hot cao hon (nhu anh ngang): giang chan thi khong cup vao trong.   gau: thap o truoc va sau, cao hon o hai ben


def tam(i, s, t, thap=False):
    """Tam thu i tai luoi tham so s (0..1 ngang) x t (0..1 tu tren xuong). Tra ve dict: S mat giua, N, d khoang cach toi mep ho, u, v so o, sd do dai doc mep, a, z."""
    T = TAM[i]; s, t = np.meshgrid(s, t); a = T["e"][0](0 * t + .8) * (1 - s) + T["e"][1](0 * t + .8) * s
    for _ in range(4): z = ZT + (gau(a) - ZT) * t; e0, e1 = T["e"][0](z), T["e"][1](z); a = e0 + (e1 - e0) * s
    rx, ry = BK(z); m = np.sqrt((rx * np.cos(rad(a))) ** 2 + (ry * np.sin(rad(a))) ** 2) * math.pi / 180; D = []
    for k, (e, zo) in enumerate(zip((e0, e1), T["ho"])): x = np.abs(a - e) * m; D.append((x ** 1.22 + (np.maximum(z - zo, 0) * .74) ** 1.22) ** (1 / 1.22))          # tren dinh khe: vien om thanh mui nhon
    dh = (z - gau(a)) * 1.03; d = np.minimum(np.minimum(*D), dh); sd = np.where(dh < np.minimum(*D), a * .0043, z)
    loe = sum(l * _kb(z, min(zo, 1.02)) * np.exp(-(x / .045) ** 2) for l, x, zo in zip(T["loe"], D, T["ho"])) ; S, N = hong(a, z); S = S + N * loe[..., None]
    return dict(S=S, N=N, d=d, u=T["u"][0] + (T["u"][1] - T["u"][0]) * s, v=t * HANG, sd=sd, a=a, z=z, D=D, dh=dh, xanh=T["xanh"], m=m, s=s, t=t)


MEP_V = lambda d: 1 - .42 * ss(VIEN + .012, VIEN - .004, d)          # vien xanh mong va phang: hai mat ep lai gan mep


def do_day(q, thap):
    """Do dich ra ngoai cua mat ngoai (met) + cac mat na de ve."""
    d, z, a = q["d"], q["z"], q["a"]; rong = (BK(z)[0] + BK(z)[1]) / 2 * 2 * math.pi / 22.5; cao = np.full_like(z, .061); xo = 0. if thap else .7; h, khe, chi, sac = chan_bong(q["u"], q["v"], rong, cao, 1, xo=xo)
    r = np.sqrt(np.maximum(1 - (1 - (d / .0065).clip(0, 1)) ** 2, 0)) if not thap else np.where(d < .003, .55, 1.); K = ss(VIEN + .0004, VIEN + .0045, d); bv, mat, cv = vien_khau(d, VIEN, q["sd"]); bv = np.maximum(bv, 0) * ss(.0, .004, d) if not thap else (d < VIEN + .001) * (d > .003) * .8
    ep = np.exp(-((z - z_dai(a)) / .021) ** 4)          # dai kiem that chat, ep o chan bep xuong
    P = q["S"] + q["N"] * (DAY_V / 2 + .004); e = P - VO_KIEM[0]; sv = e @ VKT; lom = (.0215 - np.abs(e @ VKN)).clip(0, .013) * ss(.0470, .0360, np.abs(e @ VKB)) * ss(-.02, .0, sv) * ss(.24, .16, sv)          # vo kiem ti vao: vai lom xuong
    ph = (.80 + .25 * perlin(np.stack([np.cos(rad(a)) * 3, np.sin(rad(a)) * 3, z * 6], -1), 8)) * (1 - .80 * ep) * (.35 + .65 * ss(1.055, .97, z)); off = DAY_V / 2 * r * MEP_V(d) + PHONG * h * K * ph + bv * .0016 - .0015 * ep - lom
    return off, dict(khe0=khe, chi=np.maximum(chi * K, cv * mat), sac=sac * K, K=K, mat=mat, h=h, ep=ep)


def vat_cao(buoc=.0018):
    """Bon tam ban cao, han lien thanh mot vat."""
    V, F, W = [], [], {k: [] for k in ("khe_", "chi_", "sac_", "vien_", "nep_", "ban_", "u", "v", "ep", "ranh", "gan")}; k0 = 0; nz = int(.53 / buoc)
    t = np.r_[np.linspace(0, 1 - .014, nz), 1 - .014 * (1 - np.linspace(0, 1, 14)[1:])]
    for i, T in enumerate(TAM):
        L = abs(T["e"][1](np.array(.75)) - T["e"][0](np.array(.75))) * .0042; s = tham_mep(L, .009, int(L / buoc), 9); q = tam(i, s, t); off, M = do_day(q, False); z, a = q["z"], q["a"]; P = q["S"] + q["N"] * off[..., None]
        Q = P * 1.; P = P + q["N"] * (.0011 * fbm(Q, 34, 3, seed=2) * (.4 + M["K"]))[..., None]          # vai nhau nhe
        xo = ss(.50, .62, .5 + .5 * fbm(Q, 60, 4, seed=9)) * (.55 + .45 * ss(.62, .56, z)); g = perlin(np.stack([np.cos(rad(a)) * 2.4, np.sin(rad(a)) * 2.4, z * 0], -1), 4); bl = q["xanh"] + 0 * z
        dk = np.where(M["K"] > .02, .0021 * np.sqrt(-np.log(M["khe0"].clip(1e-300, 1))), 1.); W["ranh"].append(dk); W["gan"].append(M["K"] * np.exp(-((dk - .0050) / .0017) ** 2) * ss(.30, .62, .5 + .6 * fbm(Q, 55, 3, seed=12)))          # khoang cach toi duong chan; dai vai soi bac sang hai ben ranh
        W["vien_"].append(M["mat"] * bl * (1 - .55 * xo * ss(.006, .0, np.minimum(q["d"], np.abs(q["d"] - VIEN)) - .001)) * (1 - ss(.55, .8, xo) * .5)); W["khe_"].append(M["K"] * np.exp(-(dk / .0015) ** 2) * .86); W["chi_"].append(M["chi"] * (1 - .7 * xo)); tren = ss(.010, .022, z - z_dai(a)); W["sac_"].append(np.where(M["mat"] > .5, np.where(np.broadcast_to(bl, z.shape) > .4, 0, .80), .40 + .20 * W["gan"][-1] + .24 * (M["sac"] - .5) + .42 * tren).clip(0, 1))          # tren dai kiem luon nam trong bong mep giap nguc: sang hon mot chut de khong den kit
        W["nep_"].append(np.where(M["mat"] > .5, .60, .5 + .42 * (M["h"] * 1.9 - 1.15) + 7 * nep(rad(a), z)).clip(0, 1)); bun = ss(.645 + .05 * g, .545, z) * (.35 + .65 * ss(.35, .65, .5 + .6 * fbm(Q * (1, 1, .55), 22, 5, seed=5))); W["ban_"].append((bun * .85).clip(0, 1)); W["u"].append(rad(a) * .245); W["v"].append(z); W["ep"].append(M["ep"] * (1 - ss(-.004, .012, z - z_dai(a))))
        f, *_ = VL._o(*z.shape); V.append(P.reshape(-1, 3)); F.append(f + k0); k0 += z.size
    V, F = np.vstack(V), np.vstack(F); W = {k: np.concatenate([x.ravel() for x in w]) for k, w in W.items()}; _, ix, iv = np.unique(np.round(V, 6), axis=0, return_index=True, return_inverse=True); iv = iv.ravel(); F = iv[F]; F = F[(F[:, 0] != F[:, 1]) & (F[:, 2] != F[:, 3]) & (F[:, 0] != F[:, 3]) & (F[:, 1] != F[:, 2])]
    o = luoi("vat_cao", V[ix], F); W = {k: w[ix] for k, w in W.items()}
    for k in ("khe_", "chi_", "sac_", "vien_", "ban_"): paint(o, k, W[k])
    paint(o, "nep_", np.stack([W["nep_"], 0 * W["nep_"], 0 * W["nep_"] + 1], 1)); ve_uv(o, W["u"], W["v"], lap=2 * math.pi * .245); mon(o, them=.55 * W["ep"]); c = np.empty(len(o.data.vertices) * 4, F4); mo = o.data.color_attributes["mon"].data; mo.foreach_get("color", c); c = c.reshape(-1, 4); c[:, 0] = np.maximum(c[:, 0], .95 * W["gan"]); c[:, 1] = np.maximum(c[:, 1] * (1 - .62 * ss(.0024, .0044, W["ranh"])), .55 * W["ep"]); mo.foreach_set("color", c.ravel())          # ranh toi hep lai, mep o chan bac sang
    o.data.materials.append(VL._vai("VaiVat", "#1C1611", "#433930", "#7A6F62", 0, .0024, .55, .25, 0., None, .55, sang=SANG_VAI, nhat=.55, vien=("#191E23", "#3D4A50", "#707B80"))); return o


def vat_lot():
    """Mat trong cua vat ao (ban cao, luoi thua): lanh nau toi, vien xanh om vao trong."""
    V, F, X, Y, R_, k0 = [], [], [], [], [], 0; t = np.r_[np.linspace(0, .95, 100), np.linspace(.95, 1, 18)[1:]]
    for i, T in enumerate(TAM):
        L = abs(T["e"][1](np.array(.75)) - T["e"][0](np.array(.75))) * .0042; q = tam(i, tham_mep(L, .026, int(L / .004), 14), t); mp = q["d"] < VIEN * .85; Y.append(np.where(mp, .95, .45).ravel()); R_.append(.8 * np.exp(-((q["d"] - VIEN * .88) / .0016) ** 2).ravel())          # gau gap vao trong: dai sang hon + duong may toi
        r = np.sqrt(np.maximum(1 - (1 - (q["d"] / .0065).clip(0, 1)) ** 2, 0)); P = q["S"] - q["N"] * (DAY_V / 2 * r * MEP_V(q["d"]) + .0008 * fbm(q["S"], 25, 3))[..., None]; f, *_ = VL._o(*r.shape); V.append(P.reshape(-1, 3)); F.append(f + k0); k0 += r.size; X.append((q["d"] < VIEN * .8).ravel() * (1. if q["xanh"] else .0))
    V = np.vstack(V); o = luoi("vat_lot", V, np.vstack(F)[:, ::-1]); paint(o, "vien_", np.concatenate(X)); paint(o, "sac_", np.concatenate(Y)); paint(o, "khe_", np.concatenate(R_)); ve_uv(o, rad(goc_z(V)) * .245, V[:, 2], lap=2 * math.pi * .245); paint(o, "nep_", np.stack([0 * V[:, 0] + .35, 0 * V[:, 0], 0 * V[:, 0] + 1], 1)); mon(o); o.data.materials.append(VL._vai("VaiLot", "#30271F", "#756758", "#968775", 0, .0024, .5, .25, 0., None, .55, nhat=.5, vien=("#1B2227", "#42515A", "#6B7A82"))); return o


def khoa_keo(A, B):
    """Noi hai duong dinh (chi so A dai, B ngan hon, cung chieu) bang dai tam giac."""
    i = j = 0; F = []
    while i < len(A) - 1 or j < len(B) - 1:
        if j == len(B) - 1 or (i < len(A) - 1 and (i + 1) / (len(A) - 1) <= (j + 1) / (len(B) - 1) + 1e-9): F.append((A[i], A[i + 1], B[j])); i += 1
        else: F.append((A[i], B[j + 1], B[j])); j += 1
    return F


def vat_thap(k=4):
    """Ban thap: o chan phong bang luoi that (moi canh o chia theo duong chi), day 11 mm, mat trong thua, thanh mep quanh cac khe va gau. md: mat do UV."""
    V, F, U, MD = [], [], [], []; k0 = 0; ux = 0.
    for i, T in enumerate(TAM):
        nc = T["u"][1] - T["u"][0]; w = abs(T["e"][1](np.array(.75)) - T["e"][0](np.array(.75))) * .0042; hh = .0062
        def truc(n, k, dau, cuoi): x = np.arange(int(round(n * k)) + 1) / (n * k); return np.unique(np.round(np.r_[x, [dau] if dau else [], [1 - cuoi] if cuoi else []], 6))
        so = truc(nc, k, hh / w, hh / w); to = truc(HANG, k, 0, hh / .52); si, ti = truc(nc, k // 2, hh / w, hh / w), truc(HANG, k // 2 / 1., 0, hh / .52); R = []
        for tr, (s, t) in enumerate(((so, to), (si, ti))):
            q = tam(i, s, t, True); off = do_day(q, True)[0] if not tr else -DAY_V / 2 * MEP_V(q["d"]) * np.where(q["d"] < .003, .55, 1.); P = q["S"] + q["N"] * off[..., None]; m, n = P.shape[:2]; c = n // 2; x = np.concatenate([np.zeros((m, 1)), np.cumsum(np.linalg.norm(np.diff(q["S"], axis=1), axis=2), 1)], 1); x = x - x[:, c:c + 1]; y = np.concatenate([np.zeros((1, n)), np.cumsum(np.linalg.norm(np.diff(q["S"], axis=0), axis=2), 0)], 0); y = -y
            idx = k0 + np.arange(m * n).reshape(m, n); k0 += m * n; V.append(P.reshape(-1, 3)); uv = np.stack([x + 1.2 * i, y - 1.0 * tr], -1); R.append((idx, uv, q, P))
            for r in range(m - 1):
                for j in range(n - 1):
                    a, b, c_, d = idx[r, j], idx[r, j + 1], idx[r + 1, j + 1], idx[r + 1, j]; ua, ub, uc, ud = uv[r, j], uv[r, j + 1], uv[r + 1, j + 1], uv[r + 1, j]
                    cheo = np.linalg.norm(P[r, j] - P[r + 1, j + 1]) if tr else None
                    if not tr: zz = off; tm, sm = (t[r] + t[r + 1]) / 2, (s[j] + s[j + 1]) / 2; hm = chan_bong(np.array([T["u"][0] + nc * sm]), np.array([tm * HANG]), .068, .061, 1, xo=0)[0][0]; hq = [chan_bong(np.array([T["u"][0] + nc * S_]), np.array([t_ * HANG]), .068, .061, 1, xo=0)[0][0] for S_, t_ in ((s[j], t[r]), (s[j + 1], t[r]), (s[j + 1], t[r + 1]), (s[j], t[r + 1]))]; d1 = abs((hq[0] + hq[2]) / 2 - hm) <= abs((hq[1] + hq[3]) / 2 - hm)
                    else: d1 = (r + j) % 2 == 0
                    fs = [((a, b, c_), (ua, ub, uc)), ((a, c_, d), (ua, uc, ud))] if d1 else [((a, b, d), (ua, ub, ud)), ((b, c_, d), (ub, uc, ud))]
                    for f, g in fs:
                        if tr: f, g = f[::-1], g[::-1]
                        F.append(f); U.append(g); MD.append(1. if not tr else .42)
        (Io, uo, qo, Po), (Ii, ui, qi, Pi) = R; to_ = np.linspace(0, 1, 9)          # thanh mep: noi mat ngoai voi mat trong
        VV = np.concatenate([Po.reshape(-1, 3), Pi.reshape(-1, 3)]); v0 = Io[0, 0]
        def mep(A, uA, B, ra, day):          # ra: diem ben trong tam gan mep, de quay mat thanh mep ra ngoai
            f = khoa_keo(list(range(len(A))), list(range(len(A), len(A) + len(B)))); I = np.r_[A, B]; uB2 = np.stack([np.interp(np.linspace(0, 1, len(B)), np.linspace(0, 1, len(A)), uA[:, c]) for c in (0, 1)], 1) + day; W_ = np.vstack([uA, uB2])
            for x in f:
                a, b, c_ = (VV[int(I[y]) - v0] for y in x); x = x if np.cross(b - a, c_ - a) @ ((a + b + c_) / 3 - VV[int(ra[min(x[0], len(A) - 1)]) - v0]) > 0 else x[::-1]; F.append(tuple(int(I[y]) for y in x)); U.append([W_[y] for y in x]); MD.append(1.)
        for col, zo, dx in ((0, T["ho"][0], -1), (-1, T["ho"][1], 1)):
            ho = np.nonzero(qo["z"][:, col] < zo)[0]; hi_ = np.nonzero(qi["z"][:, col] < zo)[0]; r0 = max(ho[0] - 1, 0); ri = max(hi_[0] - 1, 0); r0 = int(np.argmin(np.abs(qo["z"][:, col] - qi["z"][ri, col]))); mep(Io[r0:, col], uo[r0:, col], Ii[ri:, col], Io[r0:, 2 if col == 0 else -3], (dx * .0075, 0))
        mep(Io[-1], uo[-1], Ii[-1], Io[-4], (0, -.0075))
    V, F, U = np.vstack(V), np.array(F), np.array(U); _, ix, iv = np.unique(np.round(V, 5), axis=0, return_index=True, return_inverse=True); F = iv.ravel()[F]; ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2]); o = luoi("vat_thap", V[ix], F[ok], None, uv=U[ok].reshape(-1, 2)); return mdo(o, np.array(MD)[ok])


def mdo(o, v):
    """Mat do diem anh tuong doi cua tung mat (thuoc tinh 'md')."""
    a = o.data.attributes.get("md") or o.data.attributes.new("md", "FLOAT", "FACE"); a.data.foreach_set("value", np.broadcast_to(np.asarray(v, F4), len(o.data.polygons)).copy()); return o


# ================================================================== 2. giap luoi (chi mat truoc va hai hong) + lop vai toi kin vong, treo ben trong vat ao
XA = 100.                                # giap luoi chay tu -XA toi XA
gau_x = lambda a: .640 + .014 * perlin(np.stack([a * .11, 0 * a, 0 * a + 7.], -1)) + .008 * perlin(np.stack([a * .33, 0 * a, 0 * a + 2.], -1)) + .012 * np.cos(rad(a))          # mep duoi rach khong deu
def gau_l(a):
    """Mep duoi lop vai toi: truoc nam khuat tren mep giap luoi (khong thanh vach den duoi giap luoi), hai hong va sau dai gan toi gau vat ao, rach khong deu."""
    a = np.asarray(a, float); f = rad(a); k = ss(48, 78, np.abs(a)); return (gau_x(a) + .034) * (1 - k) + k * (.618 - .014 * np.cos(f) + .016 * perlin(np.stack([np.cos(f) * 6, np.sin(f) * 6, 0 * a + 5], -1)) + .010 * perlin(np.stack([np.cos(f) * 19, np.sin(f) * 19, 0 * a + 1], -1)))


def gon(A, Z, gau_, song, ZD=1.038):
    """Do gon song (met) cua mot lop treo trong vat ao."""
    T = ((ZD - Z) / (ZD - gau_(A))).clip(0, 1.2); f = rad(A); w = perlin(np.stack([np.cos(f) * 5, np.sin(f) * 5, Z * 3], -1), 6); return song * T ** 1.3 * (.6 * np.sin(17 * f + 2.4 * w) + .7 * w)


def luoi_ong(a, t, gau_, off, song, ZD=1.038):
    """Luoi (hang tu tren xuong) cua mot lop treo trong vat ao: off = cach mat giua vat ao (so hoac mang theo a), song: do gon (met)."""
    A, T = np.meshgrid(a, t); Z = ZD + (gau_(A) - ZD) * T; P, N = hong(A, Z, off); return P + N * gon(A, Z, gau_, song, ZD)[..., None], A, Z


BV, VV = .0134, dict(R=.430, w=.112, py=.60, n=10, m=20)          # vong xich: buoc ngang (met); ban kinh giua, ban kinh day thep, buoc doc giua hai hang tinh theo BV; anh lap n x m hang
_NV = np.random.default_rng(11).uniform(0, 1, (VV["m"], VV["n"], 4))
def _tam_vong(i, j):
    """Tam vong (i, j) theo don vi BV + bon so ngau nhien cua no: vong xo lech tu do."""
    r = _NV[j % VV["m"], i % VV["n"]]; return i + .5 * (j % 2) + .25 + .16 * (r[..., 0] - .5), (j + .5) * VV["py"] + .13 * (r[..., 1] - .5), r


def _ve_vong_vat(lop):
    """Anh lap cac vong thep to, long: lop 0 = (do cao, sac tung vong, 1 la vong); lop 1 = (dom loe o canh tren, sang toi theo mat vong, 0)."""
    n, m, py = VV["n"], VV["m"], VV["py"]; S = 960; e = S / (m * py); Y, X_ = np.mgrid[0:S, 0:int(round(e * n))] + .5; Y, X_ = Y / e, X_ / e; Z = np.full(X_.shape, -9.); G, L, B = np.zeros(X_.shape), np.zeros(X_.shape), np.zeros(X_.shape)
    for j in range(-2, m + 2):
        for i in range(-2, n + 2):
            cx, cy, r = _tam_vong(np.array(i), np.array(j)); o = tuple(slice(max(int((c_ - .62) * e), 0), max(int((c_ + .62) * e), 0)) for c_ in (cy, cx)); q, p = X_[o] - cx, Y[o] - cy; a, b = np.radians(20 + 16 * r[2]), np.radians(4 + 16 * r[3]) * (1 if j % 2 else -1); q, p = q / np.cos(b), p / np.cos(a); h = np.hypot(q, p) + 1e-9; d = (h - VV["R"]) / VV["w"]; t = np.sqrt(np.maximum(1 - d * d, 0)); z = np.where(np.abs(d) < 1, -np.sin(a) * p + np.sin(b) * q + VV["w"] * t, -9.); k = z > Z[o]
            g = np.radians(60 + 60 * r[0]); f = q / h * d * np.cos(g) + p / h * d * np.sin(g); Z[o] = np.where(k, z, Z[o]); G[o] = np.where(k, .15 + .85 * r[2], G[o]); L[o] = np.where(k, ss(.50, .88, f * .80 + t * .60) * (.12 + .88 * r[1] ** 2.5), L[o]); B[o] = np.where(k, .5 + .5 * (f * .8 + t * .6 - .2), B[o])
    c = Z > -5; return np.stack([np.where(c, ((Z + .30) / .66).clip(.05, 1), 0), G, c * 1.], -1) if not lop else np.stack([L * c, B.clip(0, 1) * c, 0 * L], -1)


def xich_vat(sang=1., gi=.5, ban=.12):
    """Giap luoi vat ao: vong to, long, thep xam, khe den sau, dom loe nho o canh tren tung vong. Doc uv_m (met), mon, ban_ nhu xich() cua vat_lieu."""
    n = Nut("XichVat"); c, q = VL._ct(n); g = VL._gx(sang); nh, cg = VL._nh, VL._cg; ku, kv = 1 / (VV["n"] * BV), 1 / (VV["m"] * VV["py"] * BV); T, G, O = VL._anh(n, VL._o_anh("_vong_vat0", lambda: _ve_vong_vat(0)), ku, kv, (0, 1, 2)); L, B = VL._anh(n, VL._o_anh("_vong_vat1", lambda: _ve_vong_vat(1)), ku, kv, (0, 1)); lon, nho = n.noise(11, 6, .62, .4), n.noise(260, 4, .7)
    m = n.mix(g("#45433F"), g("#9C9992"), n.ramp(n.mix(n.mix(lon, G, .60), nho, .22), (.30, 0), (.70, 1))); w = nh(n, n.ramp(n.noise(17, 6, .7, .6), (.56, 0), (.74, 1)), gi); m = n.mix(m, n.mix(srgb("#5E4A3C"), srgb("#352A23"), nho), nh(n, w, .8)); m = n.mix(n.mix(m, (0, 0, 0), .72), m, n.ramp(B, (.18, 0), (.80, 1)))
    m = n.mix(m, g("#0A0908"), n.math("MAXIMUM", n.math("SUBTRACT", 1., n.ramp(O, (.30, 0), (.85, 1))), nh(n, q, .72))); m = n.mix(srgb("#0B0A09"), m, n.ramp(T, (.12, .12), (.46, 1))); lo = nh(n, nh(n, L, n.math("SUBTRACT", 1., nh(n, q, .75))), n.math("SUBTRACT", 1., nh(n, w, .5))); m = n.mix(m, srgb("#EFEDE6"), nh(n, lo, .92))
    kh = n.math("SUBTRACT", 1., O); r = n.mix(n.mix(n.mix(.46, .60, nho), .88, n.math("MAXIMUM", w, kh)), .30, lo); mt = n.mix(.85, .1, n.math("MAXIMUM", w, kh)); m, r, mt = VL._phu(n, m, r, mt, q, 0., ban, None); return n.xong(m, r, mt, T, 1., .0026)


def uv_xich(P): return rad(goc_z(P) + 11) * np.interp(P[:, 2], *DAY_VONG) + .0022 * fbm(P, 24, 2, seed=3), P[:, 2] + .0026 * fbm(P, 20, 2, seed=4)


def mep_vong(a0=-34., a1=13.):
    """Mep duoi giap luoi di theo vien tung vong cua hang cuoi (vai vong da rung): -> (goc, z), bon diem moi vong. Vong giu lai hay bo tinh theo tam vong nen khong vong nao bi cat doi."""
    a = np.linspace(a0, a1, 700); A, D = np.meshgrid(a, np.linspace(-.022, .020, 141), indexing="ij"); Z = gau_x(A) + D; X, N = hong(A, Z, -.0150); X = X + N * gon(A, Z, gau_x, .0050)[..., None]; u, v = (k.reshape(A.shape) / BV for k in uv_xich(X.reshape(-1, 3))); trong = np.zeros(A.shape, bool); j0 = np.floor(v / VV["py"]).astype(int); i0 = np.floor(u).astype(int)
    for j in range(j0.min() - 1, j0.max() + 2):
        for i in range(i0.min() - 1, i0.max() + 2):
            cx, cy, r = _tam_vong(np.array(i), np.array(j)); h = np.hypot(u - cx, (v - cy) * 1.06); k = np.unravel_index(h.argmin(), h.shape)
            if h[k] < .06 and D[k] > .0045 + .0085 * (r[2] > .72): trong |= h < VV["R"] + VV["w"] * .9
            elif h[k] >= .06 and h.min() < .6 and D[k] > .015: trong |= h < VV["R"] + VV["w"] * .9
    zm = np.where(trong.any(1), np.take_along_axis(Z, trong.argmax(1)[:, None], 1)[:, 0], gau_x(a) + .012); um = u[np.arange(len(a)), np.abs(D[0]).argmin()]; t = np.arange(np.ceil(um[0] * 4), np.floor(um[-1] * 4) + 1) / 4; return np.interp(t, um, a), np.interp(t, um, zm)


COT_X = np.r_[np.linspace(-XA, -38, 8)[:-1], np.linspace(-38, 18, 22), np.linspace(18, XA, 10)[1:]]          # cot cua giap luoi (ban thap), day o cho thay qua khe truoc
def giap_luoi(thap=False):
    if thap: return xich_thap()
    a, t = np.linspace(-XA, XA, 340), np.linspace(0, 1.045, 156); X, A, Z = luoi_ong(a, t, gau_x, -.0150, .0050); o = tam_giap("xich", X, .0045, .003, mep="", kin=False, ngoai=nm(X * (1, 1, 0)))          # dai qua mep 18 mm: ban thap cat theo vien vong
    P = verts(o); ve_uv(o, *uv_xich(P)); khac(o, .0012 * fbm(P, 16, 3)); a = goc_z(P); z = P[:, 2]; k = np.minimum(a - (E1(z) - 5), E4(z) + 365 - a) / 12.; toi = (1 - ss(.0, 1.0, k)) * .75 + .65 * ss(.80, .97, z) + .22 * fbm(P, 30, 3, seed=2).clip(0); mon(o, canh=.3, them=toi.clip(0, 1)); paint(o, "ban_", (ss(.70, .62, z) * .45 + .5 * ss(.1, .5, fbm(P, 12, 3, seed=6))).clip(0, 1)); o.data.materials.append(xich_vat(sang=.36)); return o


def xich_thap():
    """Ban thap giap luoi: luoi cot COT_X, hang cuoi la dai rang cua theo vien vong (mep_vong) o phan thay qua khe truoc; mat trong chi lam dai sat mep."""
    t = np.r_[0, .24, .42, .56, .70, .82, .92]; X, A, Z = luoi_ong(COT_X, t, gau_x, -.0150, .0050); m, n = A.shape; N = hong(A, Z)[1]; ag, zg = mep_vong(); k0, k1 = COT_X < ag[0] - 1.2, COT_X > ag[-1] + 1.2; ag = np.r_[COT_X[k0], ag, COT_X[k1]]; zg = np.r_[gau_x(COT_X[k0]), zg, gau_x(COT_X[k1])]
    Xg, Ng = hong(ag, zg, -.0150); Xg = Xg + Ng * gon(ag, zg, gau_x, .0050)[:, None]; uv = lambda a, z, d=0.: np.stack([rad(np.asarray(a)) * .235, np.asarray(z) + d], -1); V = np.vstack([X.reshape(-1, 3), Xg, X[-1] - N[-1] * .0045, Xg - Ng * .0020]); T = np.vstack([uv(A, Z).reshape(-1, 2), uv(ag, zg), uv(COT_X, Z[-1], -2.), uv(ag, zg, -2.)]); K = m * n; F = []
    for r in range(m - 1):
        for c in range(n - 1): a, b, c_, d = r * n + c, r * n + c + 1, (r + 1) * n + c + 1, (r + 1) * n + c; F += [(a, d, b), (b, d, c_)] if (r + c) % 2 else [(a, d, c_), (a, c_, b)]
    H = np.arange(K, K + len(ag)); keo = lambda P, Q: [(int(np.r_[P, Q][x]), int(np.r_[P, Q][z]), int(np.r_[P, Q][y])) for x, y, z in khoa_keo_goc(list(range(len(P))), list(range(len(P), len(P) + len(Q))), COT_X, ag)]; F1 = keo(np.arange(K - n, K), H); F2 = [f[::-1] for f in keo(np.arange(K + len(ag), K + len(ag) + n), H + len(ag) + n)]; k = len(F) + len(F1); F = np.array(F + F1 + F2)
    if (np.cross(V[F[0, 1]] - V[F[0, 0]], V[F[0, 2]] - V[F[0, 0]]) @ (V[F[0, 0]] * (1, 1, 0))) < 0: F = F[:, ::-1]
    o = luoi("xich", V, F, None, uv=T[F].reshape(-1, 2)); g = goc_z(V)[F].mean(1); md = np.where((g < -38) | (g > 18), .40, 1.8); md[k:] = .40; uv_ = T[F] + np.stack([0 * g, np.where(g < -38, 0, np.where(g > 18, 10., 5.))], 1)[:, None]; o.data.uv_layers.active.data.foreach_set("uv", uv_.astype(F4).ravel()); return mdo(o, md)


def khoa_keo_goc(I, J, a, b):
    """Nhu khoa_keo() nhung noi theo goc a (day I), b (day J) thay vi chia deu: dai rang cua khong bi xe lech."""
    i = j = 0; F = []
    while i < len(I) - 1 or j < len(J) - 1:
        if j == len(J) - 1 or (i < len(I) - 1 and a[i + 1] <= b[j + 1]): F.append((I[i], I[i + 1], J[j])); i += 1
        else: F.append((I[i], J[j + 1], J[j])); j += 1
    return F


DAY_VONG = (.68, .76, .84, .91, .95, .99), (.470, .418, .358, .318, .272, .222)          # (z, met vong / radian): dung yen vong hoi hep ngang, giang chan (gian ngang 1.6 .. 2.3 lan) thi hoi bet: hai the deu gan tron


CHONG, GIUA = 4., 178.                  # lop vai toi xe doc sau lung o goc GIUA, hai mep chong len nhau CHONG do moi ben: dung yen thi kin khe sau, giang chan thi mo ra nhu vat ao
OL, NL = -.0262, .0048                   # do sau lop vai toi, nua khoang cach giua hai mep chong nhau
def lot_vai(thap=False):
    a0, a1 = GIUA - 360 - CHONG, GIUA + CHONG
    if thap: a, t = np.r_[a0, a0 + CHONG, np.linspace(a0 + 2 * CHONG + 2, -XA, 7)[:-1], COT_X, np.linspace(XA, a1 - 2 * CHONG - 2, 7)[1:], a1 - CHONG, a1], np.r_[0, .24, .42, .56, .70, .86, 1.]          # cot trung voi giap luoi: hai lop gap giong nhau, khong xuyen qua nhau
    else: a, t = np.linspace(a0, a1, 281), np.r_[np.linspace(0, .94, 82), np.linspace(.94, 1, 16)[1:]]
    k = np.minimum(a - a0, a1 - a) - CHONG; X, A, Z = luoi_ong(a, t, gau_l, OL - .005 * np.exp(-((a + 5) / 34) ** 2) + np.where(a < 0, NL, -NL) * ss(15, 8, k), .0052); o = tam_giap("lot", X, .003, .002, mep="", kin=False, ngoai=nm(X * (1, 1, 0)), thap=thap)
    if thap: m = len(o.data.polygons); n = (len(a) - 1) * (len(t) - 1); return mdo(o, np.r_[np.full(n, .62), np.full(n, .36), np.full(m - 2 * n, .62)])
    P = verts(o); ve_uv(o, rad(goc_z(P)) * .22, P[:, 2], lap=2 * math.pi * .22); mon(o); ng = np.empty(len(P) * 4, F4); o.data.color_attributes["mat_"].data.foreach_get("color", ng); ng = ng[::4]; dg = P[:, 2] - gau_l(goc_z(P)); paint(o, "khe_", np.maximum(.50 * ng, .8 * np.exp(-((dg - .0155) / .0016) ** 2))); paint(o, "sac_", np.where(ng > .5, .05, np.where(dg < .015, .97, .50))); paint(o, "ban_", ss(.66, .58, P[:, 2]) * .5);          # mat ngoai (thay qua khe) toi, mat trong sang hon vi luon nam trong bong
    o.data.materials.append(VL._vai("VaiToi", "#241E18", "#6B5E51", "#8C7D6C", 0, .0026, .5, .25, 0., None, .55)); return o


# ================================================================== 3. day thung quanh eo, nut, hai dau buong
RD, AN = .0112, -31.                     # ban kinh day, goc cua nut
_E = np.array([(1.020, .2110, .1870, .1810), (1.040, .2058, .1818, .1764), (1.060, .1970, .1725, .1690), (1.078, .1872, .1630, .1608), (1.095, .1838, .1600, .1580), (1.115, .1840, .1620, .1575), (1.145, .1865, .1695, .1585)])          # mat giap nguc quanh eo (z, ngang, truoc, sau), chep tu bo_phan/than.py
def eo(a, z, off=0.):
    """Diem ngoai mat giap nguc o eo."""
    f = rad(np.asarray(a, float)); z = np.asarray(z, float) * np.ones_like(f); rx, bt, bs = (np.interp(z, _E[:, 0], _E[:, k]) for k in (1, 2, 3)); ry = np.where(np.cos(f) > 0, bt, bs); n = nm(np.stack([np.sin(f) / rx, -np.cos(f) / ry, 0 * f], -1)); return np.stack([rx * np.sin(f), -ry * np.cos(f), z], -1) + n * np.asarray(off * np.ones_like(f))[..., None]
def _vong(dz, k):
    a = np.linspace(-180, 180, 61); f = rad(a); gan = np.exp(-((a - AN) / 9) ** 2)          # gan nut hai vong chum lai
    z = 1.1010 + dz * (1 - .30 * gan) + .012 * np.sin(f) * (.6 + .4 * np.cos(f)) + .0018 * np.sin(3 * f + k * 2) + .0013 * np.sin(5 * f + k); return eo(a, z, RD - .0006 + .0008 * np.sin(4 * f + k * 3))
VONG = (_vong(.0110, 0), _vong(-.0112, 1))
_n0 = nm(eo([AN], 1.10, .01) - eo([AN], 1.10))[0]; NUT = eo([AN], 1.0985, RD + .0040)[0]


def _buong(ds):
    """Dau day buong tren mat vat ao: ds = (goc, z, cach mat giua vai)."""
    return np.array([hong(a, z, o)[0] for a, z, o in ds])
RB = .0074
BUONG = (_buong([(-34.0, 1.080, .036), (-36.0, 1.052, .042), (-37.2, 1.026, .0390), (-37.6, 1.000, .0312), (-37.0, .960, .0262), (-35.8, .915, .0246), (-34.4, .880, .0252)]), _buong([(-29.5, 1.080, .038), (-28.6, 1.050, .0435), (-28.2, 1.024, .0400), (-27.8, .998, .0312), (-26.8, .958, .0257), (-24.8, .915, .0246), (-23.6, .888, .0252)]))
MDAY = lambda dai=True: day_thung("DayVat", ban=.2, tam=("#1E170F", "#5A4E3D", "#8D816C")) if dai else day_thung("DayBuong", ban=.15, tam=("#2A2319", "#6B6151", "#9B917C"))


def day_thung_bo(thap=False):
    m, mb = (None, None) if thap else (MDAY(), MDAY(False)); D = [soi_ben("vong%d" % i, C, RD, kin=True, thap=thap, canh=9, doan=56, mat=m, seed=i) for i, C in enumerate(VONG)]; nut = [nut_thung("nut", NUT, _n0, r=.0068, co=.0315, thap=thap, mat=m)]; B = []
    for i, C in enumerate(BUONG): h = C[-1] - C[-2]; B += [soi_ben("buong%d" % i, C, RB, thap=thap, canh=7, doan=14, mat=mb, seed=5 + i), dau_tua("tua%d" % i, C[-1], h, RB, .026, thap=thap, mat=mb, seed=i)]
    return D, nut, B


# ================================================================== 4. dai kiem, khoa, day treo vo kiem
RONG_D, DAY_D = .031, .0034; CACH = DAY_V / 2 + .0022          # dai nam cach mat giua vai CACH
def da_min(ten, kieu="do", co=125., **k):
    """da() cua vat_lieu nhung o nut nho hon: vet nut to tren nap tui, dai lung trong nhu chu viet."""
    m = da(ten, kieu, **k)
    for x in m.node_tree.nodes:
        if x.type == "TEX_VORONOI" and abs(x.inputs["Scale"].default_value - 46) < .5: x.inputs["Scale"].default_value = co
    return m
MDA = lambda n="DaDai": da_min(n, mon_=.7, ban=.25, sang=1.1)
xa = lambda a: .0075 * ss(-80, -50, a) * ss(98, 72, a)          # phia truoc dai nam xa vai them mot chut: the chien dau vai phong len van khong nuot dai
def cung(a0, a1, n=60, dz=0., off=CACH): a = np.linspace(a0, a1, n); return hong(a, z_dai(a) + dz, off + xa(a))[0]
AK = 20.5                                # goc dat khoa
def dai_kiem(thap=False):
    """-> (cac mon nam sat hong, cac mon de len tren, cac vong om vo kiem)."""
    m = None if thap else MDA(); k = dict(thap=thap, mat=m); C = cung(-180, 180, 121); D = [day_da("dai", C, RONG_D, DAY_D, ngoai=phap, kin=True, doan=56, seed=1, **k)]; T = []
    n = phap(cung(AK, AK, 1))[0]; c = cung(AK, AK, 1)[0] + n * DAY_D; t = nm(cung(AK + 3, AK + 3, 1)[0] - cung(AK - 3, AK - 3, 1)[0]); T.append(khoa("khoa", c, t, n, RONG_D, .0024, thap=thap, mat_da=m))
    a = np.linspace(AK + 2, AK + 19, 12); L1 = hong(a, z_dai(a), CACH + xa(a) + DAY_D + .0008)[0]; a2, zc = AK + 20.5, z_dai(AK + 20.5)          # dau dai tho ra, vat qua mep tren cua dai roi buong xuong
    xk = float(xa(a2)); L2 = np.array([hong(a2, zc + .0125, CACH + xk - .0012)[0], hong(a2 + .1, zc + .0172, CACH + xk + .0010)[0], hong(a2 + .3, zc + .0160, CACH + xk + DAY_D + .0012)[0], hong(a2 + .8, zc - .010, CACH + xk + DAY_D + .0026)[0], hong(a2 + 1.3, zc - .034, CACH + .0085)[0], hong(a2 + 1.0, zc - .060, CACH + .0062)[0], hong(a2 + .2, zc - .088, CACH + .0060)[0]]); T.append(day_da("luoi", np.vstack([L1, L1[-1:] + phap(L1[-1:]) * .0012 + (.0, 0, .000)])[:-1], RONG_D * .92, .0028, ngoai=phap, duoi="nhon", lo=(.020, 3, .016), treo=False, doan=9, **k)); T.append(day_da("duoi", L2, .021, .0028, ngoai=phap, duoi="nhon", treo=True, doan=13, **k))
    # vong giu dau dai tho: om ngang dai, cho dai buong xuong
    # day mong: tu duoi day thung sau lung cheo xuong mieng vo kiem
    # day mong sau lung -> khoen tren cua vo kiem; day treo ngan tu dai kiem -> khoen duoi (hai khoen do bo_phan/vu_khi.py lam, nam mat ngoai vo). Dau day gap doi om khoen, co dinh tan
    a = np.linspace(197, 116, 48); z = np.interp(a, (116, 128, 142, 160, 178, 197), (.989, 1.000, 1.019, 1.043, 1.068, 1.092)); z = VL._mem(z, 20); kg = ss(.998, 1.020, z)[:, None]; Cm = hong(a, z, CACH + .001)[0] * (1 - kg) + eo(a, z, .0050) * kg
    for i, (ten, C0, s0, bn) in enumerate((("mong", Cm, .050, .0155), ("treo", hong(np.linspace(131, 119, 8), z_dai(np.linspace(131, 119, 8)) - .002, CACH + DAY_D + np.linspace(-.0008, .0014, 8))[0], .158, .0170))):
        kh = vk(s0 + .022, .0130, .0185); h = nm(kh - C0[-1]); g = kh - h * .0085; A = np.vstack([C0, [C0[-1] * .5 + g * .5 + VKN * .0035, g - h * .012, g + VKN * .0004]]); mz = lambda P, p0=C0[-1], g=g: (lambda k: nm(phap(P) * (1 - k)[:, None] + VKN * k[:, None]))(ss(0, 1, ((P - p0) @ (g - p0)) / ((g - p0) @ (g - p0)))); T.append(day_da(ten, A, bn, .0028, ngoai=mz, doan=22 if i == 0 else 7, treo=i == 1, seed=4 + i, **k))
        b0 = g - h * .030; T.append(day_da(ten + "_g", np.array([b0 - VKN * .0034, g - h * .014 - VKN * .0034, g - VKN * .0032]), bn * .97, .0028, ngoai=VKN, doan=2, treo=True, seed=6 + i, **k)); T.append(dinh_tan(ten + "_d", g - h * .0165 + mz((g - h * .0165)[None])[0] * .0034, mz((g - h * .0165)[None])[0], .0036, .6, mat=None if thap else thep("ThepDinhV", cu=.9, gi=.6, sang=.68), thap=thap))
    # hai day da ben (truoc hong trai, nhu anh truoc) tu day thung xuong vong vo kiem
    mb = None if thap else day_thung("DaBen", tam=("#17110B", "#44372B", "#70614F"), ban=.2); B = []
    for i, ds in enumerate(([(52, 1.058, .0400), (54, 1.032, .0385), (56, 1.006, .0300), (59, .964, .0265), (60.5, .926, .0245)], [(61.5, 1.058, .0400), (63, 1.032, .0385), (65, 1.004, .0300), (67.5, .955, .0265), (69.5, .908, .0245)])): a0 = ds[0][0] - 1.5; Q = np.vstack([eo([a0], 1.0960, .0110), eo([a0], 1.0790, .0170), _buong(ds)]); c0 = VONG[1][int(np.argmin(np.abs(np.linspace(-180, 180, 61) - a0)))]; ng = nm(eo([a0], 1.09, .01) - eo([a0], 1.09))[0]; f = np.linspace(0, 2 * np.pi, 25); c0 = c0 + (eo([a0], c0[2], RD)[0] - c0) * (1, 1, 0); B += [soi_ben("om%d" % i, c0 + (ng * np.cos(f)[:, None] + V(0, 0, 1) * np.sin(f)[:, None]) * (RD + .0030), .0046, soi=3, kin=True, thap=thap, canh=5, doan=10, mat=mb, seed=20 + i), soi_ben("ben%d" % i, Q, .0070, soi=3, thap=thap, canh=7, doan=12, mat=mb, seed=8 + i), dau_tua("btua%d" % i, Q[-1], Q[-1] - Q[-2], .0066, .020, thap=thap, mat=mb, seed=4 + i)]
    return D, T, B


# ------------------------------------------------------------------ tui da
AT, ZTU = -139.5, .984
_c, _n = (x[0] for x in hong([AT], [ZTU], CACH + DAY_D + .0006)); _y = nm(np.array([0, 0, 1.]) - _n * _n[2]); _x = np.cross(_y, _n); W2, H2, D2 = .064, .0595, .0245          # nua rong, nua cao, nua day
tdo = lambda x, y, n: _c + _x * np.asarray(x)[..., None] + _y * np.asarray(y)[..., None] + _n * np.asarray(n)[..., None]


def tui_da(thap=False):
    """Tui da co nap hai vat bo tron, hai khuy; toa do rieng: x ngang, y len, n ra ngoai lung."""
    e = lambda v, p: np.sign(v) * np.abs(v) ** p; m = None if thap else da_min("DaTui", mon_=.75, ban=.3, sang=1.18); O = []
    y = np.array([-1.03, -1.0, -.88, -.3, .4, .93, 1.]) if thap else np.r_[-1.03 + .03 * np.linspace(0, 1, 6), np.linspace(-1, 1, 110)[1:]]; R = []; m_ = 24 if thap else 240
    for v in y:          # moi vong: hinh chu nhat bo goc, chia deu theo chu vi
        q = np.linspace(0, 2 * np.pi, 4001); bo = math.sqrt(max(1 - max((-v - .80) / .235, 0) ** 2, 0)); wx = W2 * (1 + .045 * math.cos((v + .35) * 1.6)) * (.80 + .20 * bo) * (.80 if v < -1.001 else 1); wn = D2 * (.86 - .13 * v) * (.35 + .65 * bo) * (.55 if v < -1.001 else 1); x, n = wx * e(np.cos(q), .42), wn * (1 + e(np.sin(q), .50)); n = n + .0035 * ss(wn, 2 * wn, n) * np.cos(x / W2 * 1.4); c = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(n)))]; h = (np.arange(m_) + .5) / m_ * c[-1]; R.append(tdo(np.interp(h, c, x), v * H2 + 0 * h, np.interp(h, c, n) + .001))
    if not thap: R = [R[0].mean(0) + (R[0] - R[0].mean(0)) * k for k in np.linspace(.03, .94, 14)] + R + [R[-1].mean(0) + (R[-1] - R[-1].mean(0)) * k for k in np.linspace(.94, .03, 14)]
    o = vo("tui", np.stack(R)[::-1]); O.append(o)
    if not thap:
        P = verts(o); d = P - _c; lx, ly, ln = d @ _x, d @ _y, d @ _n; tr = ss(D2 * 1.15, D2 * 1.35, ln); g = np.exp(-(lx / .0010) ** 2) * tr; h1, c1 = khau(np.abs(lx) - .0045, ly, .0060); h2, c2 = khau(np.abs(lx) - W2 * .905, ly, .0060); h3, c3 = khau(ly + H2 * .84, lx, .0060)
        deform(o, lambda P, N: P + N * (tr * (-.0018 * g + .0007 * (h1 + h2 + h3) - .0012 * np.exp(-((np.abs(lx) - W2 * .975) / .0014) ** 2)) + .00025 * nhan_da(P, 150) + .0026 * fbm(P, 20, 3, seed=4))[:, None]); paint(o, "chi_", np.maximum(np.maximum(c1, c2), c3) * tr); mon(o); o.data.materials.append(m)
    # nap: tu mep tren lung, vong qua dinh, phu mat truoc
    L0 = np.array([0, .010, .022, .040, .060]) ; ny, nx = (10, 17) if thap else (150, 210); s = np.linspace(0, 1, ny); u = np.linspace(-1, 1, nx); duong = np.array([(.004, .000), (.0015, .0045), (.010, .0095), (.022, .0098), (.0325, .0085), (.0385, .0035), (.0405, -.006), (.0420, -.022), (.0446, -.046), (.0475, -.082)])          # (n, y - H2) doc duong giua
    duong = duong * (2 * D2 / .049, 1) + (.0022, .001); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(duong, axis=0), axis=1))]; day_ = L[-1]; vat = (np.abs(np.sin(np.pi * u)) ** .62); Lc = day_ - .0230 + .0180 * vat - .010 * ss(.86, 1.0, np.abs(u)); S, U = np.meshgrid(s, u, indexing="ij"); l = S * Lc[None]; C = deu(np.c_[duong, 0 * duong[:, 0]], 160); lc = np.linspace(0, day_, 160)
    nn, yy = np.interp(l, lc, C[:, 0]), np.interp(l, lc, C[:, 1]); xx = U * W2 * 1.045; ep = np.abs(U) ** 6; nn = nn - .0075 * ep * ss(.02, .05, l) + .0035 * np.cos(U * 1.4) * ss(.03, .07, l); yy = yy - .004 * ep * (1 - ss(.03, .05, l)); o = tam_giap("nap", tdo(xx, yy + H2, nn), .0028, .0022, ngoai=_n, thap=thap, trong=.012 if thap else None, cao=.25); O.append(o)
    if not thap:
        P = verts(o); d = P - _c; lx, ly, ln = d @ _x, d @ _y, d @ _n; mep = np.min([(Lc[None] - l).ravel(), ((1 - np.abs(U)) * W2 * 1.045).ravel()], 0); k = np.r_[mep, mep][:len(P)] if len(P) == 2 * mep.size else mep[KD_gan(P, tdo(xx, yy + H2, nn).reshape(-1, 3))]; h1, c1 = khau(k - .0050, lx * .8 + ly, .0060)
        khac(o, .0007 * h1 + .00022 * nhan_da(P, 150, seed=3) + .0028 * fbm(P, 18, 3, seed=8) - .0013 * np.exp(-(lx / .0016) ** 2) * ss(-.004, -.02, ly - H2 + .02)); paint(o, "chi_", c1); mon(o); o.data.materials.append(m)
    jj = [int(np.argmin(np.abs(u - z))) for z in (-.5, .5)]          # hai khuy da nam ngay duoi hai vat nap, quai da tu mep nap quang qua khuy
    for i, j in enumerate(jj):
        yk = float(yy[-1, j]) + H2 - .0052; nk = 2 * D2 * (.86 - .13 * yk / H2) + .0040; c = tdo(float(xx[-1, j]), yk, nk); v = np.linspace(.0, np.pi, 12); C = np.vstack([c + _x * .0088 + _y * .0105 + _n * .0044, c + _x * (np.cos(v) * .0088)[:, None] - _y * (np.sin(v) * .0095)[:, None] + _n * .0020, c - _x * .0088 + _y * .0105 + _n * .0044]); O.append(soi_ben("quai%d" % i, C, .0019, soi=2, thap=thap, canh=5, doan=8, mat=None if thap else da("DaQuai", "sam", sang=.75))); O.append(dinh_tan("khuy%d" % i, c - _n * .0004, _n, .0072, .62, mat=None if thap else da("DaKhuy", "do", sang=.72, mon_=.9), thap=thap))
    return O


def KD_gan(P, Q):
    t = KDTree(len(Q)); [t.insert(p, i) for i, p in enumerate(Q)]; t.balance(); return np.array([t.find(p)[1] for p in P])


# ================================================================== 5. trong so
XV = ["pelvis", "thigh_l", "thigh_r"] + ["skirt_%s_0%d_%s" % (k, j, s) for s in "lr" for k in "fsb" for j in (1, 2)]
def phia(P):
    """Lop vai toi, hai mep chong nhau sau lung: True = dinh thuoc mep TRAI (nam trong), False = mep phai (nam ngoai)."""
    a, z = goc_z(P), P[:, 2]; bs = (a + 360) % 360 - GIUA; Q, N = hong(a, z, 0.); return np.where(np.abs(bs) < CHONG + 1.5, ((P - Q) * N).sum(1) - gon(a, z, gau_l, .0052) < OL - .0015, bs < 0)


def ts_vat(P, noi=False, zp=(1.0, .96, .96), nua=.050, dui=.45, chia=.30, rc=13., dn=.45, dl=.40, ds=1., a0=-34., a1=16., that=1., tb=(30, 62, .80, .055, .004, .060), tp=(20, 118, .20, 45, .16)):
    """Trong so vat ao theo goc va cao do: tren dai kiem bam pelvis, duoi dai chuyen dan sang cac chuoi skirt. noi=True: giap luoi, 2: lop vai toi - khong tach o khe truoc ma gian deu tu goc a0 toi a1 (phan khuat duoi hai tam vat ao cung nhuong vai nen vong xich khong bi keo dai). Lop toi phai dung DUNG trong so cua giap luoi: cho no di cham hon thi luc chay no choi ra truoc giap luoi 1-2 cm."""
    z = P[:, 2]; a = goc_z(P); g = np.abs(a); gt = ss(40, 10, a) * ss(-64, -30, a); gi = (E1(z) + E4(z) + 360) / 2; W = {n: np.zeros(len(P)) for n in XV}
    e4 = E4(z) + 360; k = np.where(a > (e4 if noi else gi), 1 - chia * np.exp(-((a - e4) / rc) ** 2), 0.)          # mep tam trai o khe truoc nhuong mot phan cho dui PHAI (khe lech ve ben phai nen dui phai cung day vao no)
    if noi: t = ((a - a0) / (a1 - a0)).clip(0, 1); t = .6 * t + .4 * t * t * (3 - 2 * t); k = np.where(a > e4, np.minimum(k, t), t)
    bs = (a + 360) % 360 - GIUA; tr = phia(P) if noi == 2 else bs < 0; b = np.where(tr, -bs, bs); e = ss(0, .125, (Z_SAU - z).clip(0)); kb = .5 + np.where(tr, 1, -1) * (.5 * e + .5 * (1 - e) * ss(0, 26, b)); L = np.where(g < 90, k, kb)
    ph = a < 0; wf = 1 - np.where(ph, ss(tp[0], tp[1], g), ss(38, 84, g)); wb = ss(98, 142, g) * np.where((g < 125.8) & (not noi), 1 - ss(0, tp[4], Z_BEN - z), 1.); wsd = 1 - wf - wb; zc = np.interp(g, (0, 55, 95, 140, 180), (zp[0], zp[0], zp[1], zp[2], zp[2])); zd = z_dai(a); pel = np.maximum(ss(zc - nua, zc + nua, z), that * (1 - tb[2] * ss(tb[0], tb[1], a) * ss(150, 118, a)) * ss(zd - tb[3] - tb[5] * gt, zd - tb[4] - .018 * gt, z)); hai = ss(.815, .715, z)
    q = ds * ss(.905, .70, z) * ss(112, 150, g); wsd, wb = wsd + wb * q, wb * (1 - q)          # phan duoi hai tam sau di theo day xuong ben hong: giang chan thi khe sau mo rong, thay ao choang giua hai chan
    for s, w in (("l", L), ("r", 1 - L)):
        for n, x in (("f", wf), ("s", wsd), ("b", wb)):
            for j, h in ((1, 1 - hai), (2, hai)): W["skirt_%s_0%d_%s" % (n, j, s)] += w * x * h * (1 - pel)
    W["pelvis"] += pel; kd = (dn if noi else dui) * np.exp(-((z - .915) / .056) ** 2) * ss(8, 34, g) * ss(128, 88, g)          # nep hang: vai tua len dui khi nhac chan
    kd = np.maximum(kd, np.where(ph, tp[2], dl) * ss(.76, .64, z) * np.exp(-((g - 82) / np.where(ph, tp[3], 34)) ** 2))          # gau ben hong di sat dui de canh giap goi (nhan ra ngoai) khong dam thung vai
    for s, w in (("l", L), ("r", 1 - L)):
        x = kd * w
        for n in XV:
            if n != "pelvis" and not n.startswith("thigh") and n.endswith(s): W["thigh_" + s] += W[n] * x; W[n] = W[n] * (1 - x)
        W["thigh_" + s] += W["pelvis"] * x * .5; W["pelvis"] = W["pelvis"] * (1 - x * .5)
    W = np.stack([W[n] for n in XV], 1); W = (W - np.sort(W, 1)[:, -5:-4]).clip(0); W[W < .02] = 0; return W / W.sum(1, keepdims=True)          # con 4 xuong bang cach tru trong so thu nam: lien tuc, khong giat khuc nhu cat thang


_ts_z = [1.022, 1.072, 1.104, 1.138, 1.172, 1.195]; _ts_w = np.array([(.60, .40, 0, 0), (.12, .78, .10, 0), (0, .25, .60, .15), (0, 0, .28, .72), (0, 0, 0, 1), (0, 0, 0, 1.)])          # giong giap nguc (bo_phan/than.py) de day khong lun vao giap
XD = ["pelvis", "spine_01", "spine_02", "spine_03"]; w_eo = lambda P: np.stack([np.interp(P[:, 2], _ts_z, _ts_w[:, i]) for i in range(4)], 1)
XB = XV + ["rope_01", "rope_02", "spine_01", "spine_02", "spine_03"]
def ts_buong(P, chung=.16):
    """Dau day buong: tren dinh vao nut, duoi chia cho xuong rope_* va tam vat ao ben duoi no (dui nhac len thi day duoc day theo, khong bi vai nuot)."""
    z = P[:, 2]; k = ss(1.072, 1.022, z); r2 = ss(.985, .925, z); W = np.zeros((len(P), len(XB))); E = w_eo(np.tile(NUT, (len(P), 1))); c = lambda n: XB.index(n)
    W[:, :len(XV)] = ts_vat(P, that=.45) * (k * (1 - chung))[:, None]; W[:, c("rope_01")] = k * chung * (1 - r2); W[:, c("rope_02")] = k * chung * r2
    for i, n in enumerate(XD): W[:, c(n)] += E[:, i] * (1 - k)
    np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); return W / W.sum(1, keepdims=True)


def dat(P, W, ten, G):
    """Dat dinh P vao tu the G bang trong so W (LBS)."""
    Q = np.zeros_like(P)
    for j, n in enumerate(ten): R, p = G[n]; Q += W[:, j:j + 1] * ((P - GOC[n]) @ R.T + p)
    return Q


def kiem_tra(**kw):
    """Do sau nhat ma mat vat ao lan vao dui (dui = khoi tron nhu ghost), tung the."""
    rr = np.array((.095, .098, .09, .08, .07, .062)); LOP = {}
    for i in range(4): q = tam(i, np.linspace(0, 1, 40), np.linspace(0, 1, 40)); LOP["tam%d" % i] = (q["S"].reshape(-1, 3), False)
    A, Z = np.meshgrid(np.linspace(-180, 180, 100), np.linspace(1.05, .58, 40)); LOP["lot"] = (hong(A, Z, -.019)[0].reshape(-1, 3), True)
    for the in ("mau", "chien", "chay", "chayg"):
        G = giai(THE[the])
        for ten, (P, noi) in LOP.items():
            Q = dat(P, ts_vat(P, noi, **kw), XV, G); ra = []
            for s in "lr":
                a, b = G["thigh_" + s][1], G["calf_" + s][1]; d = b - a; t = ((Q - a) @ d) / (d @ d); r = np.interp(t, np.linspace(0, 1, 6), rr); k = (t > -.05) & (t < 1.05); h = np.linalg.norm(Q - a - t.clip(0, 1)[:, None] * d, axis=1) - r; h = np.where(k, h, 9); j = int(h.argmin()); ra.append("%s %.3f tai (a %.0f z %.2f) %d dinh" % (s, h[j], goc_z(P)[j], P[j, 2], (h < 0).sum()))
            print(the, ten, " | ".join(ra)) if " -" in "".join(ra) else 0



def kiem_xich(**kw):
    """Giap luoi thay qua khe truoc: do sau dui lan qua no trong tung the."""
    rr = np.array((.095, .098, .09, .08, .07, .062)); A, Z = np.meshgrid(np.linspace(-60, 45, 60), np.linspace(1.0, .645, 40)); P = hong(A, Z, -.017)[0].reshape(-1, 3); W = ts_vat(P, True, **kw)
    for the in ("goc", "mau", "chien", "chay", "chayg"):
        G = giai(THE[the]); Q = dat(P, W, XV, G); ra = []
        for s in "lr":
            a, b = G["thigh_" + s][1], G["calf_" + s][1]; d = b - a; t = ((Q - a) @ d) / (d @ d); r = np.interp(t, np.linspace(0, 1, 6), rr); h = np.linalg.norm(Q - a - t.clip(0, 1)[:, None] * d, axis=1) - r; h = np.where((t > -.05) & (t < 1.05), h, 9); j = int(h.argmin()); ra.append("%s %.3f (a %.0f z %.2f) %d" % (s, h[j], A.ravel()[j], P[j, 2], (h < 0).sum()))
        Q = Q.reshape(*A.shape, 3); e = np.linalg.norm(np.diff(Q, axis=1), axis=2) / np.linalg.norm(np.diff(P.reshape(*A.shape, 3), axis=1), axis=2); print("%-6s" % the, " | ".join(ra), "| gian ngang max %.2f" % e.max())


# ================================================================== 6. chay


def bam_vat(o, **kw): return set_weights(o, XV, ts_vat(verts(o), **kw))
def bam_dai(o, a=None, zd=None):
    """Dai kiem: moi lat cat ngang dai mot trong so (lay o duong giua dai) nen dai khong van nghieng theo vai. a: goc co dinh -> ca mon mot trong so cung (khoa); zd=True: van theo cao do cua dinh (dau dai buong xuong)."""
    P = verts(o); A = goc_z(P) if a is None else np.full(len(P), float(a)); Z = P[:, 2] if zd else z_dai(A) + (0 if a is not None else (P[:, 2] - z_dai(A)) * .6 * ss(38, 60, A) * ss(140, 118, A)); W = ts_vat(hong(A, Z)[0]); return set_weights(o, XV, W)
def nang_dinh(o, dz=.026):
    """Sau khi nuong: keo hang dinh tren cung cua vat ao len sau duoi giap nguc, de cui nguoi / lan khong ho mep. Phan van bi keo dan nam khuat sau giap; khong them tam giac, chay lai khong keo them."""
    P = verts(o); k = P[:, 2] > ZT - .007
    if P[:, 2].max() > ZT + .015: return o
    a, z = goc_z(P[k]), P[k][:, 2]; P[k] += hong(a, z + dz, 0 * z, False)[0] - hong(a, z, 0 * z, False)[0]; o.data.vertices.foreach_set("co", P.astype(np.float32).ravel()); o.data.update(); return o


def bam_eo(o, C=None): P = verts(o); return set_weights(o, XD, w_eo(P if C is None else np.tile(C, (len(P), 1))))
def bam_ben(o):
    """Day da ben hong: dau tren theo giap nguc, dau duoi theo vat ao."""
    P = verts(o); k = ss(1.066, 1.028, P[:, 2]); W = np.zeros((len(P), len(XB))); W[:, :len(XV)] = ts_vat(P) * k[:, None]; E = w_eo(P)
    for i, n in enumerate(XD): W[:, XB.index(n)] += E[:, i] * (1 - k)
    np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); W[W < .02] = 0; return set_weights(o, XB, W / W.sum(1, keepdims=True))
def bam_treo(o):
    """Day treo: dau trong theo vat ao / dai kiem, dau o khoen theo vo kiem."""
    P = verts(o); e = P - VO_KIEM[0]; k = ss(.060, .030, np.linalg.norm(e @ np.stack([VKB, VKN], 1) - (.013, .0185), axis=1)); t = XV + ["scabbard", "spine_01", "spine_02", "spine_03"]; g = ss(1.026, 1.050, P[:, 2])[:, None]; E = w_eo(P) * g; A = ts_vat(P) * (1 - g); A[:, 0] += E[:, 0]; W = np.c_[A * (1 - k)[:, None], k, E[:, 1:]]; np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); W[W < .02] = 0; return set_weights(o, t, W / W.sum(1, keepdims=True))


def guong(T):
    """The doi xung trai - phai (de thu chan phai dua len truoc)."""
    f = lambda d: {("l" if k == "r" else "r"): np.asarray(v, float) * (-1, 1, 1) for k, v in d.items()}; S = np.diag([-1., 1, 1]); q = lambda n: n[:-1] + {"l": "r", "r": "l"}[n[-1]] if n[-2:] in ("_l", "_r") else n
    return dict(T, co_tay=f(T["co_tay"]), khuyu=f(T["khuyu"]), co_chan=f(T["co_chan"]), goi=f(T["goi"]), ban_chan={("l" if k == "r" else "r"): S @ R @ S for k, R in T["ban_chan"].items()}, xoay={q(n): S @ R @ S for n, R in T["xoay"].items()})
THE["chayg"] = guong(THE["chay"])
if CHE == "kt":
    if os.environ.get("KT"):
        for kw in eval(os.environ["KT"]): print("#######", kw); kiem_tra(**kw)
        sys.exit()
    kiem_tra()
    for kw in [dict(a0=x, a1=y) for x, y in ((-45, 45), (-55, 45), (-60, 60))]: print("==", kw); kiem_xich(**kw)
    sys.exit()


GAN = dict(        # chup can canh: tam, be rong, huong, the, theo xuong
    truoc=((-.01, 0, .84), .74, (0, -1, 0), "mau"), sau=((0, 0, .84), .74, (0, 1, 0), "mau"), phai=((0, 0, .84), .74, (-1, 0, 0), "mau"), trai=((0, 0, .84), .74, (1, -.15, .1), "mau"), tq=((0, 0, .84), .74, (-.62, -1, .16), "mau"), tq2=((0, 0, .84), .74, (.6, -1, .16), "mau"), tqr=((0, 0, .84), .74, (.7, 1, .25), "mau"),
    chien=((0, 0, .70), .95, (-.30, -1, .06), "chien"), chiensau=((0, 0, .70), .95, (.4, 1, .2), "chien"), chay=((0, 0, .76), 1.0, (-.7, -1, .1), "chay"), chay2=((0, 0, .76), 1.0, (.9, -.6, .1), "chay"), chay3=((0, 0, .76), 1.0, (-.6, 1, .2), "chay"),
    nut=((-.09, 0, 1.02), .30, (-.45, -1, .05), "mau"), chayg=((0, 0, .76), 1.0, (-.7, -1, .1), "chayg"), chayg2=((0, 0, .76), 1.0, (.2, -1, .1), "chayg"), tui=((-.13, 0, 1.0), .28, (-.5, 1, .1), "mau"), treo=((.17, 0, .99), .36, (.85, -.75, .1), "mau"), treosau=((.14, 0, .97), .36, (.6, 1, .15), "mau"), o=((.10, 0, .75), .26, (.35, -1, .1), "mau"), xich=((-.04, 0, .68), .24, (-.1, -1, .05), "mau"), khoa=((.09, 0, .99), .24, (.35, -1, .1), "mau"), khes=((0, 0, .72), .30, (0, 1, 0), "mau"), kheb=((0, .1, .70), .40, (-1, .35, 0), "mau"), duoi=((0, 0, .66), .75, (-.2, -1, -.6), "mau"))


def chup(ds, px, dau="_vat_"):
    for v in ds:
        if v in VIEW: shoot(dau + v, v, px=px)
        elif v in GAN: c, w, d, t = GAN[v]; shoot(dau + v, px=px, center=c, width=w, dir=d, the=t)


def tat_ca(thap=False, buoc=.0019):
    """Dung moi mon (cao hoac thap), da gan xuong. -> {nhom: [vat]}"""
    G = {}; G["ao"] = [vat_thap()] if thap else [vat_cao(buoc), vat_lot()]; [bam_vat(o) for o in G["ao"]]; G["xich"] = [giap_luoi(thap)]; G["lot"] = [lot_vai(thap)]; [bam_vat(o, noi=True) for k in ("xich",) for o in G[k]]; [bam_vat(o, noi=2) for o in G["lot"]]
    D, N_, B = day_thung_bo(thap); [bam_eo(o) for o in D]; [bam_eo(o, NUT) for o in N_]; [set_weights(o, XB, ts_buong(verts(o))) for o in B]; G["vong"] = D[:1]; G["vong2"] = D[1:]; G["nut"] = N_; G["buong"] = B
    D, T, B = dai_kiem(thap); [bam_dai(o) for o in D + T]; bam_dai(T[0], AK); bam_dai(T[2], AK + 21, True); [bam_ben(o) for o in B]; [bam_treo(o) for o in T if o.name[:4] in ("treo", "mong")]; G["dai"] = D; G["khoa"] = T[:1]; G["luoi"] = T[1:2]; G["duoi"] = T[2:4] + T[6:7]; G["dinh"] = T[4:6] + T[7:]; G["ben"] = B
    U = tui_da(thap); [rigid(o, "pelvis") for o in U]; G["tui"] = U[:1]; G["nap"] = U[1:2]; G["khuy"] = U[2::2]; G["khuy2"] = U[3::2]; bao("thap" if thap else "cao", {k: sum(tris(o) for o in v) for k, v in G.items()}); return G


def nen(ds):
    """Khoi xam xung quanh; chup can canh thi bo tay, vu khi nhung giu vo kiem."""
    can = not set(ds) & set(VIEW)
    if os.environ.get("VAT_HOP"):          # thu voi cac bo phan that da luu cua nguoi khac
        co = [k for k in ("than", "chan", "vu_khi", "tay", "dau") if load_part(k)]; ghost(skip=("vat", "choang", *co)); return
    ghost(skip=("vat", "choang") + (("vu_khi", "tay") if can else ()))
    if can: o = tube("g", np.linspace(*VO_KIEM, 6), [[.030, .0135]] * 6, 14, up=VKN, mat=bpy.data.materials["Ghost"]); rigid(o, "scabbard")
    if can:
        for s0 in (.050, .158): c = vk(s0 + .022, .013, .0195); a = np.linspace(0, 2 * np.pi, 25); o = tube("g", c + (VKB * np.cos(a)[:, None] + VKT * np.sin(a)[:, None]) * .0118, .0021, 8, up=VKN, mat=bpy.data.materials["Ghost"]); rigid(o, "scabbard")


reset()
if CHE == "cao":          # python chay.py bo_phan/vat.py cao <px> <o luoi mm> <goc chup...>
    PX = int(AR[1]) if len(AR) > 1 else 800; o_ = float(AR[2]) / 1000 if len(AR) > 2 else .0026; ds = AR[3:] or ["front", "rear", "side", "chien"]; nen(ds); tat_ca(False, o_); chup(ds, PX); bao("xong")


# (ten vat cuoi, cac nhom, mat do diem anh)
VAT_CUOI = dict(HH_vat_ao=("ao",), HH_vat_xich=("xich",), HH_vat_lot=("lot",), HH_day_lung=("vong", "vong2", "nut", "buong"), HH_dai_kiem=("dai", "khoa", "luoi", "duoi", "dinh", "ben"), HH_tui=("tui", "nap", "khuy", "khuy2"))
MATDO = dict(ao=1.0, xich=1.05, lot=.9, vong=1.1, vong2=1.1, nut=1.15, buong=1.05, dai=1.1, khoa=1.25, luoi=1.1, duoi=1.1, dinh=1.2, ben=1.0, tui=1.2, nap=1.25, khuy=1.2, khuy2=1.2)


def cat_dai(o, dai=.40):
    """Cat manh UV dai (day thung, dai da) thanh tung khuc `dai` met de xep kin o anh."""
    me = o.data; n = len(me.loops); uv = np.empty(n * 2, F4); la = me.uv_layers.active.data; la.foreach_get("uv", uv); uv = uv.reshape(-1, 2); st, tt = (np.empty(len(me.polygons), np.int32) for _ in "ab"); me.polygons.foreach_get("loop_start", st); me.polygons.foreach_get("loop_total", tt); L = uv[:, 0].max() - uv[:, 0].min(); k = max(int(round(L / dai)), 1)
    if k > 1: c = np.add.reduceat(uv[:, 0], st) / tt - uv[:, 0].min(); i = np.minimum((c / L * k).astype(int), k - 1); uv[:, 1] += np.repeat(i, tt) * 3.; la.foreach_set("uv", uv.astype(F4).ravel())
    return o


def phu_uv(me, uv):
    """Phan o anh duoc cac mat che kin (0..1)."""
    q = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", q); q = uv.reshape(-1, 2)[q].reshape(-1, 3, 2); a, b = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]; return float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2)


def va_lo(ten):
    """Tia nuong truot (ke bui day, mep khoa) de lai diem anh den, nham = 0 nen bong choi: loang mau tu diem ben canh vao; ngoai dao UV phu mau trung binh cho mipmap khong bi den."""
    im = {k: next(i for i in bpy.data.images if bpy.path.abspath(i.filepath).replace("\\", "/").endswith("/" + ten + k + ".png")) for k in ("_BC", "_N", "_ORM")}; A = np.concatenate([pixels(im[k])[..., :3] for k in im], 2).copy(); lo = (A[..., :3].max(2) < .008) & (A[..., 7] < .02); n0 = lo.sum()
    for _ in range(16):
        W = np.zeros(lo.shape, F4); S = np.zeros_like(A); g = (~lo).astype(F4)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if i or j: w = np.roll(g, (i, j), (0, 1)); W += w; S += np.roll(A, (i, j), (0, 1)) * w[..., None]
        k = lo & (W > 0); A[k] = S[k] / W[k][:, None]; lo &= ~k
    a = A[..., 6]; a += .45 * (1 - a) * ss(.75, .35, a)          # AO nuong rieng tung vat nen mat trong vat ao chi con .2-.35, vao bong that nua thi den kit: nang bot
    A[lo] = np.r_[np.median(A[~lo][::50], 0)[:3], .5, .5, 1, 1, .85, 0]; print("va lo: %d diem trong, con %d ngoai dao" % (n0, lo.sum()))
    for i, k in enumerate(im): p = np.ones((*lo.shape, 4), F4); p[..., :3] = A[..., i * 3:i * 3 + 3]; im[k].pixels.foreach_set(p.ravel()); save_png(im[k], os.path.join(TEX, ten + k + ".png")); im[k].reload()


def nuong_vat(H, L, ten, size, ao, cage=.0055, cach=2.5):
    """Nhu nuong_tach() cua vat_lieu nhung co mat do UV rieng cho tung mat (mat trong vat ao nho lai) va tach ra lai thanh cac vat cuoi."""
    ds, ca = [], []
    for i, k in enumerate(L):
        for o in L[k]:
            if k in ("vong", "vong2", "dai", "duoi"): cat_dai(o)
            n = len(o.data.polygons); a = o.data.attributes.get("md"); v = np.ones(n, F4)
            if a: a.data.foreach_get("value", v)
            mdo(o, v * MATDO[k]); a = o.data.attributes.new("phan", "INT", "POINT"); a.data.foreach_set("value", np.full(len(o.data.vertices), i, np.int32)); deform(o, lambda P, N: P + (i * cach, 0, 0)); ds.append(o)
        for o in (H[k] if H else ()): o.location.x += i * cach; ca.append(o)
    lo = join(ds, ten); bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.uv.select_all(action="SELECT"); bpy.ops.uv.average_islands_scale(); bpy.ops.object.mode_set(mode="OBJECT")
    me = lo.data; md = np.empty(len(me.polygons), F4); me.attributes["md"].data.foreach_get("value", md); tt = np.empty(len(md), np.int32); me.polygons.foreach_get("loop_total", tt); uv = np.empty(len(me.loops) * 2, F4); me.uv_layers.active.data.foreach_get("uv", uv); me.uv_layers.active.data.foreach_set("uv", (uv.reshape(-1, 2) * np.repeat(md, tt)[:, None]).ravel())
    tot = (0, None, "")          # xep thu vai kieu, giu kieu kin o anh nhat
    for kieu in ("ANY", "CARDINAL", "AXIS_ALIGNED"):
        for hinh in ("CONCAVE", "AABB"):
            bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.uv.pack_islands(margin_method="FRACTION", margin=.0022, rotate=True, rotate_method=kieu, shape_method=hinh); bpy.ops.object.mode_set(mode="OBJECT"); me.uv_layers.active.data.foreach_get("uv", uv); f = phu_uv(me, uv)
            if f > tot[0]: tot = (f, uv.copy(), kieu + " " + hinh)
    me.uv_layers.active.data.foreach_set("uv", tot[1]); me.update(); bpy.context.view_layer.update(); print("do phu UV %.2f (%s)" % (tot[0], tot[2]))
    if not H: return []
    bake(lo, ca, ten, size, cage, ao=ao); va_lo(ten); it_bong(lo.data.materials[0], PHAN_CHIEU); ph = np.empty(len(me.vertices), np.int32); me.attributes["phan"].data.foreach_get("value", ph); deform(lo, lambda P, N: P - np.outer(ph * cach, (1, 0, 0))); K = list(L); R = []
    for ten_, nh in VAT_CUOI.items():
        o = copy(lo, ten_); o.data.name = ten_; bm = bmesh.new(); bm.from_mesh(o.data); lay = bm.verts.layers.int["phan"]; giu = {K.index(n) for n in nh}; bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[lay] not in giu], context="VERTS"); bm.to_mesh(o.data); bm.free(); g = {x.index: x for x in o.vertex_groups}; dung = {e.group for v in o.data.vertices for e in v.groups if e.weight > 0}; [o.vertex_groups.remove(x) for i, x in g.items() if i not in dung]
        for a in ("phan", "md"): o.data.attributes.remove(o.data.attributes[a])
        R.append(o)
    bpy.data.objects.remove(lo)
    for o in ca: bpy.data.objects.remove(o)
    bpy.context.view_layer.update(); return R


if CHE == "uv": nuong_vat(None, tat_ca(True), "_uv", 0, 0); sys.exit()
if CHE in ("thap", "thu", "that"):          # thap: chi xem luoi thap (xam); thu <px anh nuong> <px chup> <goc...>; that: nuong 2048 va luu
    so = lambda i, d: int(AR[i]) if len(AR) > i else d; SZ = so(1, 512) if CHE == "thu" else 2048; PX = so(2, 1000); ds = AR[3:] or ["truoc", "sau", "chien", "chay"]
    L = tat_ca(True)
    if CHE == "thap": nen(ds); [o.data.materials.append(bpy.data.materials["Ghost"]) for v in L.values() for o in v]; print("tong", sum(tris(o) for v in L.values() for o in v)); chup(ds, PX, "_vat_t_") if len(AR) > 3 else bpy.data.libraries.write(TAM_, {o for v in L.values() for o in v}, fake_user=True); sys.exit()
    H = tat_ca(False, .0030 if SZ < 1000 else .0021); R = nuong_vat(H, L, "_vat_thu" if CHE == "thu" else "vat", SZ, 8 if CHE == "thu" else 32)
    if CHE == "that":
        for o in R:
            if o.name == "HH_vat_ao": nang_dinh(o); o.vertex_groups.clear(); bam_vat(o)
        finish("vat", R, 17000)
        if not AR: sys.exit()          # chay khong tham so: chi dung va luu, khong chup
    else: bpy.data.libraries.write(TAM_, set(R), path_remap="ABSOLUTE", fake_user=True)
    nen(ds); chup(ds, PX, "_vat_n_"); bao("xong")


if CHE == "xem":          # chup lai ban da nuong: xem <vat|thu> <px> <goc...>
    if AR[1] == "vat": load_part("vat")
    else:
        with bpy.data.libraries.load(TAM_) as (a, b): b.objects = a.objects
        for o in b.objects: bpy.context.scene.collection.objects.link(o)
    ds = AR[3:]; nen(ds); chup(ds, int(AR[2]), "_vat_n_")


if CHE == "ts":          # chi tinh lai trong so ba lop vat tren ban da luu (sua ts_vat xong khong can nuong lai)
    R = load_part("vat"); [nang_dinh(o) for o in R if o.name == "HH_vat_ao"]; [o.vertex_groups.clear() for o in R if o.name[:7] == "HH_vat_"]; [bam_vat(o, noi=dict(HH_vat_ao=False, HH_vat_xich=True, HH_vat_lot=2)[o.name]) for o in R if o.name[:7] == "HH_vat_"]; finish("vat", R, 17000)
