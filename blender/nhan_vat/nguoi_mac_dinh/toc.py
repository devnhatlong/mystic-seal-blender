"""Toc nguoi mac dinh: toc den nau vuot nguoc ra sau, buoc duoi ngua THAP sau gay, vai soi xoa truoc tran, thai duong, truoc tai.  ->  parts/toc.blend (ND_toc) + tex/toc_BC (co alpha), _N, _ORM
Cach lam: ve to soi toc bang numpy (khong nuong), roi trai the toc (hair card) theo cac duong chai tu chan toc ve nut buoc, nhieu lop chong nhau tren mot lop lot kin.
  python chay.py toc.py            ve to soi + dung toc
  python chay.py toc.py luoi       chi dung lai luoi (dung anh da co trong tex/)
  python chay.py toc.py ... 1024   co anh khac 2048 de thu nhanh
Xem ket qua: python chay.py xem_toc.py"""
import sys
from bo_dung import *
DOI = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
CO = next((int(a) for a in DOI if a.isdigit()), 2048); NGAN_SACH = 12000
Z_ = np.load(os.path.join(HERE, "mau_than.npz")); P_ = Z_["V"].astype(float); _F = Z_["F"]; _T = np.concatenate([_F[:, [0, 1, 2]], _F[:, [0, 2, 3]]]); _T = _T[(P_[_T][:, :, 2] > 1.36).all(1) & (_T[:, 0] != _T[:, 2])]; BVH = BVHTree.FromPolygons(P_.tolist(), _T.tolist())
chuan = lambda v: v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)

# ================================================================== to soi toc (atlas): u ngang, v doc soi; goc toc o TREN anh
# vung: (u0, u1, v_goc, v_ngon). v tinh tu duoi len nhu UV
O = dict(lot=(.000, .300, 1., .30), D1=(.305, .395, 1., 0.), D2=(.400, .490, 1., 0.), D3=(.495, .585, 1., 0.), M1=(.590, .660, 1., 0.), M2=(.665, .735, 1., 0.), S1=(.740, .790, 1., 0.), S2=(.795, .845, 1., 0.), L1=(.850, .895, 1., 0.), L2=(.900, .945, 1., 0.), L3=(.950, .995, 1., 0.),
         V1=(.000, .072, .292, 0.), V2=(.077, .149, .292, 0.), V3=(.154, .226, .292, 0.), day=(.231, .298, .285, .008))
MAU_GOC, MAU_NGON = A3(.155, .109, .086), A3(.340, .243, .186)


def ve_soi(w, h, S, nen=None, dong=0):
    """Ve danh sach soi S len o w x h diem (ve o co gap doi roi thu lai cho min). Soi: dict(u=duong (n,), v0, v1, r=nua be rong (diem anh), z=do noi 0..1, sang, ng=nghieng phap tuyen doc soi, gu=(tam lon (n,), be rong lon)).
    Tra ve alpha, do noi, sang, nx, ny, nham, doc (h, w); hang 0 = goc toc."""
    W, H = w * 2, h * 2; B = np.zeros((7, H, W), np.float32); B[1] = -1.; ys = np.arange(H); vs = (ys + .5) / H
    for s in S:
        a, b = int(max(s["v0"], 0) * H), int(min(s["v1"], 1) * H)
        if b - a < 8: continue
        y = ys[a:b]; v = vs[a:b]; n = len(s["u"]); k = np.linspace(0, 1, n); x = np.interp(v, k, s["u"]) * W; q = (v - s["v0"]) / (s["v1"] - s["v0"]); r = s["r"] * 2 * np.clip(np.minimum(np.clip(q / s.get("ra", .05), 0, 1) ** s.get("mu", .5), np.sqrt(np.clip((1 - q) / s.get("vuot", .35), 0, 1))), .22, 1); m = np.interp(v, k, s["gu"][0]) * W; bl = s["gu"][1] * W; K = int(np.ceil(r.max())) + 1; x0 = np.round(x).astype(int)
        for d in range(-K, K + 1):
            xi = x0 + d; o = (xi - x) / r; ok = (np.abs(o) < 1) & (xi >= 0) & (xi < W); yy, xx, oo = y[ok], xi[ok], o[ok]; z = s["z"] + .05 * np.sqrt(1 - oo * oo); t = z > B[1, yy, xx]; yy, xx, oo = yy[t], xx[t], oo[t]
            B[0, yy, xx] = 1; B[1, yy, xx] = z[t]; B[2, yy, xx] = s["sang"]; B[3, yy, xx] = oo * .38 + np.clip((xx - m[ok][t]) / bl, -1, 1) * .32; B[4, yy, xx] = s["ng"] + .07 * np.sin(v[ok][t] * 31 + s["sang"] * 40); B[5, yy, xx] = s["nham"]
    B[6] = vs[:, None]
    if nen is not None: m = (B[0] < .5) & nen(vs)[:, None]; B[0][m] = 1; B[1][m] = .02; B[2][m] = .55; B[5][m] = .6
    a = B[0]; g = lambda X: X.reshape(h, 2, w, 2).sum((1, 3)); c = g(a); m = max(1, h // 420); e = c / 4; e = np.max([np.roll(e, i, 1) for i in range(-dong, dong + 1)], 0); e = np.maximum(c / 4, np.min([np.roll(e, i, 1) for i in range(-dong, dong + 1)], 0)) if dong else e; q = np.cumsum(np.pad(e, ((m + 1, m), (0, 0)), "edge"), 0); R = [.5 * e + .5 * (q[2 * m + 1:] - q[:-2 * m - 1]) / (2 * m + 1)]          # lam lien khe ho doc soi, khong de ho thanh vet dut
    for i in range(1, 7): tb = (B[i] * a).sum() / max(a.sum(), 1); R.append(np.where(c > 0, g(B[i] * a) / np.maximum(c, 1), tb))
    return R


def lap_dut(a, ho, dut):
    """theo tung cot: lap khe ho ngan hon `ho` hang va bo mau soi ngan hon `dut` hang (o da thu nho), de soi khong bi cham gach"""
    for gt, n in ((0, ho), (1, dut)):
        m = (a >= .4) == bool(gt); d = np.diff(np.pad(m.astype(np.int8), ((1, 1), (0, 0))), axis=0)
        for x in np.nonzero(m.any(0))[0]:
            for i, j in zip(np.nonzero(d[:, x] == 1)[0], np.nonzero(d[:, x] == -1)[0]):
                if j - i < n and i > 0 and j < len(a): a[i:j, x] = 0. if gt else .8
    return a


def dam(rng, n_lon, n_soi, r=(.9, 1.5), song=.035, chum=.55, mep=.08, ngon=(.72, 1.), goc=(0., .05), day_=.5, rai=1., lac=.05, vuot=.35, tu=.25, nham=(.52, .70), ra=.05, mu=.5, loi=0):
    """Cac soi cua mot to: n_lon lon nho, moi lon la mot chum soi cung luon, chum lai ve ngon (chum), ngon dut so le (ngon)."""
    k = np.linspace(0, 1, 40); S = []; c = (np.arange(n_lon) + .5 + rng.uniform(-.25, .25, n_lon)) / n_lon; c = mep + c * (1 - 2 * mep); zl = rng.permutation(n_lon) / max(n_lon - 1, 1)
    L = [c[j] + song * np.sin(2 * np.pi * (k * rng.uniform(.5, 1.3) + rng.random())) * (.25 + .75 * k) + (.5 - c[j]) * tu * k ** 2 for j in range(n_lon)]; bl = [(.62 / n_lon) * rng.uniform(.75, 1.3) * rai for _ in range(n_lon)]; ket = [rng.uniform(*ngon) for _ in range(n_lon)]
    for i in range(n_soi):
        j = rng.integers(n_lon); o = np.clip(rng.normal(0, .5), -1.15, 1.15); la = rng.random() < lac; u = L[j] + o * bl[j] * (1 - chum * k ** 1.6) + rng.normal(0, .006) * np.sin(2 * np.pi * (k * rng.uniform(1, 3) + rng.random()))
        if la: u = u + rng.normal(0, .12) * k ** rng.uniform(.8, 2)
        u = np.clip(u, .012, .988) if tu else u; e = min(1., ket[j] * rng.uniform(.80, 1.06)); sau = rng.random(); z = .55 * sau + .25 * zl[j] + .2 * (1 - abs(o)) * .9
        S.append(dict(u=u, v0=rng.uniform(*goc), v1=e, r=rng.uniform(*r) * (.75 if la else 1), z=z, sang=rng.uniform(.66, 1.38) * (1.12 if la else 1), ng=rng.normal(0, .10), nham=rng.uniform(*nham), gu=(L[j], bl[j] * 1.2), vuot=vuot, ra=ra, mu=mu))
    if loi: S += [dict(u=np.clip(L[j], .03, .97), v0=.0, v1=ket[j] * .88, r=bl[j] * loi, z=.02, sang=.80, ng=0., nham=.62, gu=(L[j], bl[j] * 1.2), vuot=.9, ra=.02, mu=1.) for j in range(n_lon)]          # loi dac nam duoi, khong ho da giua cac soi
    return S


def ve_to():
    N = CO; A = dict(BC=np.zeros((N, N, 4), np.float32), N=np.zeros((N, N, 3), np.float32), ORM=np.zeros((N, N, 3), np.float32)); A["BC"][..., :3] = MAU_GOC * 1.3; A["N"][:] = (.5, .5, 1); A["ORM"][:] = (.8, .5, 0); k = CO / 2048; rng = np.random.default_rng(11)
    def dat(ten, S, toi=1., nen=None, mau=(MAU_GOC, MAU_NGON), doc=1., dong=0):
        u0, u1, vg, vn = O[ten]; x0, x1, y0, y1 = (int(round(t * N)) for t in (u0, u1, vn, vg)); a, z, s, nx, ny, nh, v = ve_soi(x1 - x0, y1 - y0, [dict(q, r=q["r"] * k) for q in S], nen, dong); zn = np.clip(z, 0, 1); a = lap_dut(a, *(int(x * k) for x in ((90, 24) if ten[0] == "L" else (26, 10) if ten[0] in "DMV" else (0, 10)))) if ten != "lot" else a
        c = (mau[0] + (mau[1] - mau[0]) * (np.clip(v * doc, 0, 1) ** 1.15)[..., None]) * (s * (.60 + .46 * zn) * toi)[..., None]; c = c * (1 + (s - 1)[..., None] * A3(.10, 0, -.10)); d = np.sqrt(np.maximum(1 - nx * nx - ny * ny, .05)); n = np.stack([nx, ny, d], -1); n /= np.linalg.norm(n, axis=-1, keepdims=True)
        A["BC"][y0:y1, x0:x1] = np.concatenate([c, a[..., None]], -1)[::-1]; A["N"][y0:y1, x0:x1] = (n * .5 + .5)[::-1]; A["ORM"][y0:y1, x0:x1] = np.stack([.30 + .70 * zn ** .8, nh, np.zeros_like(nh)], -1)[::-1]
        print("  to %-4s %4d soi, phu %.2f  (%.0fs)" % (ten, len(S), a.mean(), time.time() - T0))
    dat("lot", dam(rng, 26, 3000, r=(.7, 1.4), song=.006, chum=.25, mep=-.02, ngon=(1.1, 1.3), goc=(-.01, .075), rai=1.1, lac=.12, tu=0, ra=.16, mu=.8), .90, nen=lambda v: v > .070)
    for t, d in (("D1", .95), ("D2", 1.), ("D3", 1.03)): dat(t, dam(rng, 7, 500, r=(.65, 1.3), song=.045, chum=.45, mep=.07, ngon=(.80, 1.02), goc=(0., .06 if t == "D1" else .17), ra=.10, mu=.8), d)
    for t in ("M1", "M2"): dat(t, dam(rng, 5, 200, r=(.65, 1.3), song=.055, chum=.6, mep=.10, ngon=(.70, 1.), goc=(0., .18), ra=.12, mu=.8), 1.08)
    for t in ("S1", "S2"): dat(t, dam(rng, 4, 40, r=(.65, 1.1), song=.09, chum=.5, mep=.14, ngon=(.6, 1.), lac=.35, goc=(0., .2), ra=.15, mu=.8), 1.15)
    for t in ("L1", "L2", "L3"): dat(t, dam(rng, 4, 46, r=(.65, 1.15), song=.13, chum=.80, mep=.14, ngon=(.55, 1.), goc=(0, .04), lac=.16, rai=.72, vuot=.55, loi=34), 1.08, dong=1)
    for t in ("V1", "V2", "V3"): dat(t, dam(rng, 8, 130, r=(.6, 1.1), song=.05, chum=.2, mep=.07, ngon=(.6, 1.), goc=(0., .55), lac=.4, vuot=.6, ra=.35, mu=1.), .95, doc=.35)
    u0, u1, vg, vn = O["day"]; x0, x1, y0, y1 = (int(round(t * N)) for t in (u0, u1, vn, vg)); X, Y = np.meshgrid(np.linspace(0, 1, x1 - x0), np.linspace(0, 1, y1 - y0)); p = (X * 3 + Y * 14) % 1; g = np.sin(np.pi * p); f = rng.normal(0, 1, X.shape); f = (f + np.roll(f, 1, 1) + np.roll(f, 2, 1)) / 3          # day gai xoan
    A["BC"][y0:y1, x0:x1] = np.concatenate([(A3(.33, .27, .205) * (.42 + .58 * g + .10 * f)[..., None]), np.ones_like(X)[..., None]], -1); nx = np.cos(np.pi * p) * .6; A["N"][y0:y1, x0:x1] = np.stack([nx * .3, nx * .8, np.ones_like(nx)], -1) / np.sqrt(nx[..., None] ** 2 * .73 + 1) * .5 + .5; A["ORM"][y0:y1, x0:x1] = np.stack([.4 + .6 * g, .85 + 0 * X, 0 * X], -1)
    array_png("toc_BC", A["BC"]); array_png("toc_N", A["N"], True); array_png("toc_ORM", A["ORM"], True); print("VE TO %d xong, %.0fs" % (N, time.time() - T0))


# ================================================================== mat so (khong tai) va duong chai
TAM = A3(0, -.012, 1.683); TRUC = A3(.076, .106, .098)
NUT = A3(0, .0865, 1.600); D0 = chuan(A3(0, .66, -.75)); W0 = A3(0, .75, .66); R_NUT = .0110          # nut buoc: tam, huong duoi, huong len cua vong
_non = [A3(0, 0, 0)] + [A3(math.cos(a), math.sin(a), 0) * r for r, k in ((.055, 5), (.11, 7)) for a in np.arange(k) / k * 2 * np.pi]


def ban_kinh(D):
    """Khoang cach tu TAM toi da dau theo huong D, lam muot trong mot non nho; ray di tu trong ra nen khong vuong vanh tai."""
    R = np.empty(len(D)); c = Vector(TAM)
    for i, d in enumerate(D):
        a = chuan(np.cross(d, (0., 0., 1.) if abs(d[2]) < .9 else (0., 1., 0.))); b = np.cross(d, a); L = []
        for o in _non:
            h = BVH.ray_cast(c, Vector(d + a * o[0] + b * o[1]), .3)
            if h[0] is not None: L.append(h[3])
        R[i] = np.mean(L) if L else .09
    return R


def phap_so(P): return chuan((P - TAM) / TRUC ** 2)


CHAI = [  # moi hang: chan toc roi 5 diem dan duong, nua ben trai (+X), tu giua tran vong qua thai duong, tren tai, sau tai toi gay
    ((.000, -.101, 1.739), (.000, -.060, 1.780), (.000, .000, 1.795), (.000, .060, 1.770), (.000, .092, 1.705), (.000, .095, 1.645)),
    ((.022, -.099, 1.743), (.024, -.056, 1.775), (.026, .000, 1.790), (.024, .060, 1.765), (.018, .090, 1.700), (.010, .095, 1.645)),
    ((.039, -.090, 1.747), (.043, -.050, 1.765), (.045, .004, 1.775), (.040, .060, 1.752), (.029, .088, 1.692), (.014, .093, 1.640)),
    ((.053, -.075, 1.739), (.058, -.036, 1.750), (.060, .012, 1.755), (.052, .060, 1.735), (.036, .084, 1.682), (.016, .091, 1.634)),
    ((.061, -.065, 1.719), (.066, -.028, 1.735), (.068, .015, 1.738), (.059, .058, 1.720), (.040, .080, 1.672), (.018, .089, 1.628)),
    ((.066, -.055, 1.702), (.071, -.020, 1.720), (.073, .016, 1.722), (.064, .054, 1.705), (.044, .076, 1.663), (.019, .087, 1.623)),
    ((.070, -.043, 1.688), (.074, -.012, 1.707), (.076, .018, 1.708), (.067, .050, 1.692), (.046, .073, 1.655), (.020, .085, 1.619)),
    ((.073, -.030, 1.677), (.077, -.006, 1.695), (.077, .018, 1.697), (.068, .047, 1.682), (.048, .070, 1.648), (.021, .083, 1.616)),
    ((.077, -.006, 1.688), (.077, .010, 1.694), (.075, .025, 1.686), (.066, .045, 1.671), (.048, .067, 1.641), (.021, .081, 1.612)),
    ((.077, .011, 1.684), (.075, .025, 1.677), (.069, .037, 1.666), (.060, .050, 1.652), (.046, .065, 1.632), (.022, .079, 1.609)),
    ((.073, .019, 1.656), (.068, .034, 1.650), (.061, .047, 1.641), (.053, .056, 1.631), (.041, .066, 1.620), (.021, .077, 1.605)),
    ((.068, .020, 1.627), (.062, .038, 1.625), (.052, .054, 1.618), (.045, .060, 1.612), (.035, .067, 1.607), (.019, .075, 1.600)),
    ((.060, .033, 1.600), (.052, .048, 1.602), (.040, .059, 1.600), (.034, .063, 1.598), (.026, .068, 1.597), (.015, .074, 1.595)),
    ((.037, .052, 1.581), (.031, .058, 1.586), (.023, .063, 1.589), (.019, .066, 1.590), (.014, .070, 1.591), (.008, .074, 1.592)),
    ((.000, .057, 1.582), (.000, .061, 1.585), (.000, .064, 1.587), (.000, .067, 1.588), (.000, .071, 1.590), (.000, .075, 1.591))]
NT = 41


def _bang():
    G = []
    for q in CHAI:
        C = spline(np.array(q), 200); C = TAM + chuan(C - TAM) * ban_kinh(chuan(C - TAM))[:, None]; L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; G.append((np.stack([np.interp(np.linspace(0, L[-1], NT), L, C[:, i]) for i in range(3)], 1), L[-1]))
    X = np.array([g[0] for g in G]); dai = np.array([g[1] for g in G]); i = np.clip((.09 / dai * (NT - 1)).astype(int), 0, int(.45 * NT)); M = np.array([X[j, k] for j, k in enumerate(i)]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(M, axis=0), axis=1))]
    return X, dai, s / s[-1], s[-1]


BANG, DAI, S_NUT, RONG_NUA = _bang()
DAY_LOT = np.interp(S_NUT, [0, .25, .45, .62, .8, 1.], [.0125, .0120, .0100, .0095, .0095, .0060])          # lop lot cach da dau (m)


def lay_s(T, s):
    """noi suy bang theo s (Catmull-Rom tren chi so hang)"""
    x = np.interp(s, S_NUT, np.arange(len(S_NUT))); i = np.minimum(x.astype(int), len(S_NUT) - 2); u = (x - i); u = u.reshape(u.shape + (1,) * (T.ndim - 1)); n = len(S_NUT) - 1; a, b, c, d = T[np.maximum(i - 1, 0)], T[i], T[i + 1], T[np.minimum(i + 2, n)]
    return .5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u ** 2 + (3 * b - a - 3 * c + d) * u ** 3)


def duong(s, t, lop=0., day=None):
    """Diem tren duong chai. s (n,) co dau: -1..1 (0 = giua tran, +-1 = giua gay, + = ben trai); t (n,) 0 = chan toc, 1 = nut buoc; lop: cach lop lot them (m).
    Tra ve P, phap tuyen, k (0 tren so -> 1 tai nut), do dai tu chan toc (m)."""
    s, t = np.broadcast_arrays(np.asarray(s, float), np.asarray(t, float)); lop = np.broadcast_to(np.asarray(lop, float), s.shape); f = np.where(s < 0, -1., 1.); a = np.clip(np.abs(s), 0, 1)
    Ls = np.interp(a, S_NUT, DAI); lech = (.0095 * fbm(np.stack([s * 7, 0 * s + 5.1, 0 * s], 1), 1, 2) + .0020 * fbm(np.stack([s * 30, 0 * s + 1.7, 0 * s], 1), 1, 1)) / Ls; t = t + lech * np.clip(1 - t * 3, 0, 1) * np.minimum(Ls / .1, 1)
    T = lay_s(BANG, a); x = np.clip(t, 0, 1) * (NT - 1); i = np.minimum(x.astype(int), NT - 2); u = (x - i)[:, None]; q = np.arange(len(s)); p = T[q, i] * (1 - u) + T[q, i + 1] * u; L = Ls * (t - lech * np.clip(1 - t * 3, 0, 1))
    d = chuan(p - TAM); R = ban_kinh(d); no = 1 - np.exp(-np.maximum(L, 0) / .011); n = phap_so(p)
    goi = 1 + .16 * np.interp(a, [0, .5, .7], [1, 1, 0]) * np.exp(-((L - .035) / .022) ** 2)          # toc phong len ngay sau chan toc truoc tran
    h = (np.interp(a, S_NUT, DAY_LOT) * goi + .0016 * fbm(np.stack([s * 9, t * 1.6, 0 * s + 3.7], 1), 1, 2)) * no + lop * (.25 + .75 * no) + .0004; p = p + n * h[:, None] + (d * (R - np.linalg.norm(p - TAM, axis=1))[:, None])
    g = np.pi * a ** .85; r = R_NUT + lop * .25; v = np.stack([np.sin(g), 0 * g, 0 * g], 1) + W0 * np.cos(g)[:, None]; e = NUT + v * r[:, None]; k = ss(.80, 1., t)
    kk = k[:, None]; p = p * (1 - kk) + e * kk; n = chuan(n * (1 - kk) + v * kk); m = np.stack([f, 1 + 0 * f, 1 + 0 * f], 1); return p * m, n * m, k, L


# ================================================================== gom luoi
class Gom:
    def __init__(s): s.V, s.F, s.U, s.N, s.K, s.n = [], [], [], [], [], 0

    def them(s, X, N, uv, k=None):
        """X, N (m, n, 3) diem va phap tuyen; uv (m, n, 2); k (m, n): do theo co (0 = xuong dau)."""
        X, N, uv = (np.asarray(a, float) for a in (X, N, uv)); m, n = X.shape[:2]; a = np.arange(m * n).reshape(m, n); Q = np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, 1:], a[1:, :-1]], -1).reshape(-1, 4); P = X.reshape(-1, 3); fn = np.cross(P[Q[:, 2]] - P[Q[:, 0]], P[Q[:, 3]] - P[Q[:, 1]])
        if (fn * N.reshape(-1, 3)[Q].mean(1)).sum() < 0: Q = Q[:, ::-1]
        ok = np.linalg.norm(fn, axis=1) > 1e-10; Q = Q[ok]; s.V.append(P); s.N.append(chuan(N.reshape(-1, 3))); s.F.append(Q + s.n); s.U.append(uv.reshape(-1, 2)[Q].reshape(-1, 2)); s.K.append(np.zeros(m * n) if k is None else np.asarray(k, float).reshape(-1)); s.n += m * n
        return len(Q) * 2


def o_uv(ten, u, v):
    """u 0..1 ngang o, v 0 = goc .. 1 = ngon -> UV"""
    a, b, g, n = O[ten]; e = .0012; return np.stack([a + e + (b - a - 2 * e) * u, g - 1e-3 + (n - g + 2e-3) * v], -1)


def the_toc(G, C, N, rong, ten, lat=0., v=(0., 1.), cong=.0, nghieng=0., k=None, tron=.30, da=None, lech=None):
    """Mot the toc doc duong giua C (m, 3), phap tuyen N; rong (m,) be ngang; nghieng: xoay quanh truc (rad, so hoac mang); cong: hai mep cup xuong (phan be rong); da: ham dua diem mep ve dung mat."""
    m = len(C); T = chuan(np.gradient(C, axis=0)); N = chuan(N - T * (N * T).sum(1, keepdims=True)); B = np.cross(T, N); g = np.broadcast_to(np.asarray(nghieng, float), (m,))[:, None]; B, N = B * np.cos(g) + N * np.sin(g), N * np.cos(g) - B * np.sin(g); w = np.broadcast_to(np.asarray(rong, float), (m,))[:, None] / 2
    X = np.stack([C - B * w - N * w * cong, C, C + B * w - N * w * cong], 1); M = np.stack([N - B * tron, N, N + B * tron], 1); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; vv = v[0] + (v[1] - v[0]) * L / L[-1]; u = np.array([1., .5, 0.] if lat else [0., .5, 1.])
    return G.them(X, M, np.stack([o_uv(ten, u, np.full(3, q)) for q in vv]), None if k is None else np.repeat(np.asarray(k)[:, None], 3, 1))


def the_dau(G, s0, t0, t1, rong, lop, ten, rng, seg=8, troi=0., lech=0., song=.0, v=(0., 1.), nghieng=0., cuoi=0., moc=True, manh=0.):
    """The nam tren dau: di theo duong chai tu t0 toi t1; hai mep duoc dat rieng len mat so nen the om theo dau. troi: troi ngang (m), song: luon song (m), cuoi: ngon venh len (m)."""
    q = np.linspace(0, 1, seg + 1) ** 1.3; t = t0 + (t1 - t0) * q; f0 = rng.random() * 6.28; ds = (troi * q + song * np.sin(f0 + q * rng.uniform(5, 9)) * q) / RONG_NUA; s = s0 + ds; lop = lop + .7 * (np.interp(abs(s0), S_NUT, DAI) * (t1 - t0) / seg) ** 2 / .88; L = lop + cuoi * np.sin(np.pi * q) ** 1.5; L = -.0022 + (L + .0022) * ss(0, min(.14, .010 / max((t1 - t0) * np.interp(abs(s0), S_NUT, DAI), .02)), q) if moc else L; L = L * (1 - .25 * ss(.75, 1, q)) if t1 < .96 else L; C, N, k, _ = duong(s, t, L)
    T = chuan(np.gradient(C, axis=0)); N = chuan(N - T * (N * T).sum(1, keepdims=True)); B = np.cross(T, N); hep = 1 - k * .62; w = rong * hep / 2 * (.82 + .18 * np.minimum(q / .12, 1)); X, M = [], []
    for e in (-1, 1) if manh else (-1, 0, 1):
        p = C + B * (e * w)[:, None]; d = chuan(p - TAM); R0, R1 = np.linalg.norm(C - TAM, axis=1), np.linalg.norm(p - TAM, axis=1)
        if e: sd = ban_kinh(d) - ban_kinh(chuan(C - TAM)); h = (sd + R0 - R1) * (1 - k); p = p + d * h[:, None] + N * (e * w * math.tan(nghieng) * (1 - .6 * k) - (.07 + .25 * k) * w)[:, None]
        X.append(p); M.append(N + B * e * .30)
    vv = v[0] + (v[1] - v[0]) * np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))] / max(np.linalg.norm(np.diff(C, axis=0), axis=1).sum(), 1e-9); u = np.array([0., .5, 1.]) if rng.random() < .5 else np.array([1., .5, 0.]); u = rng.uniform(.1, .9 - manh) + manh * u[::2] if manh else u
    return G.them(np.stack(X, 1), np.stack(M, 1), np.stack([o_uv(ten, u, np.full(len(u), a)) for a in vv]))


def ngoai(P, day):
    """day diem ra cach da it nhat `day`"""
    P = P.copy()
    for i, p in enumerate(P):
        q, n, _, d = BVH.find_nearest(Vector(p)); q, n = np.array(q), np.array(n); k = (p - q) @ n
        if k < day: P[i] = p + n * (day - k)
    return P


def deu(C, n):
    """chia lai duong C thanh n diem cach deu"""
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, L[-1], n), L, C[:, i]) for i in range(C.shape[1])], 1)


def sat(P, day):
    """dat diem cach da dung `day` (so hoac mang)"""
    day = np.broadcast_to(day, (len(P),)); R = []
    for p, d in zip(P, day): q, n, _, _ = BVH.find_nearest(Vector(p)); R.append(np.array(q) + np.array(n) * d)
    return np.array(R)


# ================================================================== dung
DUOI = [NUT - D0 * .004, NUT + D0 * .012, (.003, .1120, 1.566), (.007, .1230, 1.534), (.005, .1280, 1.500), (-.002, .1290, 1.466), (-.004, .1340, 1.432)]
XOA = [  # soi xoa: (s chan toc tren mep tran, cac diem gan dung tren mat, khoang cach toi da (mm) giua / cuoi, be rong, o, so the kem)
    (.17, ((.036, -.110, 1.727), (.045, -.107, 1.703), (.051, -.102, 1.676), (.053, -.100, 1.648)), 10, 4, .013, "L1", 1),
    (.235, ((.053, -.095, 1.724), (.061, -.088, 1.698), (.065, -.083, 1.668), (.065, -.082, 1.636), (.061, -.084, 1.602)), 10, 4, .019, "L2", 2),
    (.13, ((.030, -.113, 1.729), (.040, -.110, 1.710), (.049, -.103, 1.690), (.055, -.097, 1.668)), 7, 4, .007, "L3", 0),
    (-.07, ((-.016, -.117, 1.729), (-.024, -.117, 1.711), (-.029, -.117, 1.692), (-.030, -.117, 1.676)), 8, 4, .007, "L3", 0),
    (-.15, ((-.035, -.110, 1.728), (-.045, -.106, 1.706), (-.050, -.103, 1.684), (-.052, -.101, 1.660)), 9, 4, .010, "L2", 1),
    (-.225, ((-.052, -.096, 1.723), (-.061, -.088, 1.694), (-.065, -.083, 1.662), (-.066, -.081, 1.632), (-.063, -.083, 1.598)), 10, 4, .017, "L1", 2),
    (.36, ((.070, -.066, 1.693), (.073, -.060, 1.664), (.073, -.057, 1.634), (.071, -.056, 1.604), (.068, -.055, 1.576)), 8, 4, .015, "L3", 1),
    (-.35, ((-.070, -.067, 1.694), (-.073, -.060, 1.662), (-.073, -.055, 1.630), (-.070, -.054, 1.598), (-.066, -.055, 1.564)), 8, 4, .016, "L2", 1),
    (.44, ((.075, -.047, 1.680), (.075, -.045, 1.654), (.074, -.043, 1.626), (.071, -.042, 1.598)), 6, 3, .010, "L1", 0),
    (-.43, ((-.075, -.047, 1.680), (-.075, -.046, 1.652), (-.073, -.046, 1.622), (-.070, -.044, 1.586)), 6, 3, .011, "L3", 1),
    (.66, ((.066, .044, 1.632), (.063, .043, 1.606), (.061, .041, 1.580), (.059, .040, 1.556)), 6, 4, .009, "L2", 0),
    (-.66, ((-.066, .045, 1.630), (-.063, .044, 1.602), (-.060, .042, 1.574), (-.058, .041, 1.548)), 6, 4, .010, "L1", 0),
    (.90, ((.028, .064, 1.570), (.030, .064, 1.548), (.029, .067, 1.524)), 6, 5, .008, "L1", 0), (-.86, ((-.030, .062, 1.572), (-.031, .064, 1.550), (-.031, .067, 1.528)), 6, 5, .009, "L3", 0)]


def vat_toc():
    """game_material + giu nguyen phap tuyen o mat sau cua the toc (khong lat), de ria toc nhin nguoc khong bi den. Trong Unreal: vat lieu hai mat cung khong nhan TwoSidedSign."""
    m = game_material("toc", alpha=True, two_sided=True); t = m.node_tree; p = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED"); k = p.inputs["Normal"].links[0].from_socket; g = t.nodes.new("ShaderNodeNewGeometry"); a = t.nodes.new("ShaderNodeMath"); a.operation = "MULTIPLY_ADD"; a.inputs[1].default_value = -2; a.inputs[2].default_value = 1; t.links.new(g.outputs["Backfacing"], a.inputs[0])
    v = t.nodes.new("ShaderNodeVectorMath"); v.operation = "SCALE"; t.links.new(k, v.inputs[0]); t.links.new(a.outputs[0], v.inputs["Scale"]); t.links.new(v.outputs[0], p.inputs["Normal"]); return m


def dung():
    rng = np.random.default_rng(23); G = Gom(); dem = {}
    def ghi(t, n): dem[t] = dem.get(t, 0) + n
    DL = lambda s: float(np.interp(abs(s), S_NUT, DAI))
    MLOT = .007          # lop lot lui vao sau mep tran toc, de mep chi con soi thua
    # --- lop lot kin: bam theo duong chai, mep truoc la soi thua
    nS = 27; a = np.linspace(0, 1, nS); t = np.r_[0, .026, .05, .09, .14, .20, .27, .35, .43, .51, .59, .67, .75, .83, .91, 1.]
    for f in (1, -1):
        X, N, U = [], [], []
        for q in a:
            s_ = f * max(q, 1e-9); t_ = MLOT / DL(s_) + t * (1 - MLOT / DL(s_)); p, n, k, L = duong(np.full(len(t), s_), t_, np.where(t == 0, -.0015, -.0016 * (1 - np.exp(-t * DL(s_) / .03)))); L = L - MLOT; X.append(p); N.append(n); U.append(o_uv("lot", np.full(len(t), q), np.clip(L / .31, 0, 1)))
        X, N, U = (np.stack(z, 1) for z in (X, N, U)); X[:, 0, 0] = 0; X[:, -1, 0] = 0; ghi("lot", G.them(X, N, U))
    # --- cac lop the. so the chia theo be rong mat so; gay va sau tai ngan nen it doan hon
    def lop(ten, n, rong, cach, o, t0, t1, seg, v1=(.85, 1.), troi=.006, song=.0, ng=.10, cuoi=0., s_max=1., lech=.32):
        for i in range(n):
            s = -s_max + 2 * s_max * (i + .5 + rng.uniform(-lech, lech)) / n; L = DL(s); b = max(rng.uniform(*t0) * min(1, L / .2), rng.uniform(.007, .014) * min(1, L / .1) / L); e = rng.uniform(*t1); w = rng.uniform(*rong) * np.interp(L, [.03, .12], [.6, 1]); c = rng.uniform(*cach) * np.interp(L, [.03, .15], [.45, 1]); g = max(3, int(round(seg * np.interp(L * (e - b), [.02, .2], [.4, 1]))))
            ghi(ten, the_dau(G, s, b, e, w, c, o[rng.integers(len(o))], rng, g, troi=rng.normal(0, troi), song=song, nghieng=ng * rng.uniform(.5, 1.5) * (1 if s > 0 else -1), v=(0, rng.uniform(*v1)), cuoi=cuoi * rng.random()))
    lop("lop 1", 46, (.022, .028), (.0008, .0013), ("D1",), (0., .02), (1., 1.), 12, song=.002, ng=.05, lech=.12)
    lop("lop 2", 48, (.018, .025), (.0015, .0024), ("D1", "D2", "D3"), (.0, .22), (.97, 1.), 11, troi=.010, song=.004, ng=.05, lech=.2)
    lop("lop 3", 44, (.015, .022), (.0021, .0031), ("D2", "D3", "M1", "M2"), (.03, .42), (.76, 1.), 9, troi=.014, song=.005, ng=.06, cuoi=.0006)
    lop("soi bay", 42, (.009, .015), (.0022, .0032), ("S1", "S2"), (.03, .5), (.62, .95), 10, troi=.022, song=.008, ng=.04, cuoi=.0010, s_max=.74)
    for i in range(26):          # soi don bay khoi mat toc: lam mem vien dau
        s = rng.uniform(-.72, .72); b = rng.uniform(.06, .55); ghi("soi don", the_dau(G, s, b, b + rng.uniform(.22, .42), rng.uniform(.0022, .0036), .0030, ("S1", "S2")[i % 2], rng, 7, troi=rng.normal(0, .016), song=.0045, cuoi=rng.uniform(.0010, .0050), manh=.16))
    # --- soi to ngan o chan toc: pha mep cho mem
    for f in (1, -1):
        for i in range(54):
            q = (i + .5 + rng.uniform(-.30, .30)) / 54; L = DL(q); l = min(rng.uniform(.026, .062), L * .8); w = rng.uniform(.010, .018) * np.interp(L, [.03, .1], [.75, 1]); ghi("vien", the_dau(G, f * q, -.010 * rng.random() ** 1.8 * min(1, L / .08) / L, l / L, w, rng.uniform(.0018, .0036), ("V1", "V2", "V3")[rng.integers(3)], rng, 3, troi=rng.normal(0, .0075), nghieng=.03 * f, moc=False))
    # --- toc mai truoc tai: moc xuoi xuong
    for f in (1, -1):
        for i, (y, z, l, w, o) in enumerate(((-.0250, 1.690, .050, .008, "V1"), (-.0285, 1.692, .058, .008, "S1"), (-.0300, 1.693, .044, .009, "V2"), (-.0345, 1.695, .050, .008, "S2"), (-.0365, 1.697, .034, .009, "V3"), (-.0410, 1.699, .040, .008, "S1"), (-.0440, 1.702, .027, .009, "V1"), (-.0490, 1.707, .030, .008, "S2"))):
            y += rng.uniform(-.0015, .0015); l *= rng.uniform(.85, 1.2); q = np.linspace(0, 1, 5); C = np.stack([f * np.full(5, .09), y + .010 * q ** 1.5 + rng.normal(0, .0015) * q, z + .006 - l * q], 1)
            for j in range(5): h = BVH.ray_cast(Vector(C[j]), Vector((-f, 0, 0)), .08); C[j, 0] = h[0][0] if h[0] is not None else f * .072
            C[:, 0] = np.convolve(np.pad(C[:, 0], 1, "edge"), [.25, .5, .25], "valid"); C = ngoai(C, .0010 + .0003 * i); ghi("toc mai", the_toc(G, C, np.tile(A3(f, -.25, 0), (5, 1)), w * (1 - .5 * q), o, i % 2, cong=.1, v=(0, .9)))
    # --- soi xoa
    for i, (s0, q, d1, d2, w, o, kem) in enumerate(XOA):
        L = DL(s0); xa = i in (0, 1, 5); H, NH, _, _ = duong(np.full(3, s0), np.array([.042, .020, .003] if xa else [.022, .012, .002]) / L, np.array([-.004, .0015, .004] if xa else [-.007, -.0015, .0025])); q = np.array(q); dq = np.interp(np.arange(len(q)), [0, 1, len(q) - 1], [d1 * .75, d1, d2]) / 1000; q = sat(q, dq); C = deu(spline(np.concatenate([H, q]), 60), 41)
        for _ in range(40): C[1:-1] = .5 * C[1:-1] + .25 * (C[:-2] + C[2:])          # tron het goc gay giua cac diem dan
        nd = max(9, min(15, int(np.linalg.norm(np.diff(C, axis=0), axis=1).sum() / .009))); C = deu(C, nd); u = np.linspace(0, 1, nd); NH = np.tile(NH[0], (3, 1))
        T = chuan(np.gradient(C, axis=0)); N = chuan(C - (TAM * A3(1, 1, 0) + C * A3(0, 0, 1))); N[:3] = chuan(N[:3] + NH[0] * 2); B = chuan(np.cross(T, N)); C = C + B * (rng.uniform(.0012, .0032) * np.sin(u * rng.uniform(4, 9) + rng.uniform(0, 6)) * ss(.2, .8, u))[:, None]; m = u > .35; C[m] = ngoai(C[m], .0032)
        ghi("soi xoa", the_toc(G, C, N, w * np.interp(u, [0, .15, .5, 1.], [.9, 1., .9, .55]), o, rng.random() < .5, cong=.25, nghieng=.45 * np.sin(u * 4 + i * 2.1), tron=.45, k=-u if abs(s0) > .6 else None))
        for j in range(kem):          # the kem: vai soi manh tach dan khoi lon chinh, ngan dai khac nhau
            f = 1 if (i + j) % 2 else -1; K = deu(C, 41); e = rng.uniform(.62, .95) if j == 0 else 1.; K = deu(K[:int(41 * e)], nd - 2); a = np.linspace(0, 1, nd - 2); Bk = np.stack([np.interp(a, u, B[:, k]) for k in range(3)], 1); Nk = np.stack([np.interp(a, u, N[:, k]) for k in range(3)], 1); K = K + (Bk * f * rng.uniform(.005, .009) + Nk * .0015) * (a ** 1.3)[:, None] + Bk * (.002 * np.sin(a * 6 + j * 2 + i))[:, None]; m = a > .35; K[m] = ngoai(K[m], .0036)
            ghi("soi xoa", the_toc(G, K, Nk, rng.uniform(.005, .008) * np.interp(a, [0, .2, 1.], [.8, 1., .6]), ("L3", "L1", "L2")[(i + j) % 3], j % 2, cong=.2, nghieng=.6 * np.sin(a * 3 + i), tron=.45))
    # --- duoi toc
    K = spline(np.array([np.array(p, float) for p in DUOI]), 60); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(K, axis=0), axis=1))]; LT = L[-1]; r_ = lambda q: np.interp(q, [0, .08, .2, .42, .65, .85, 1.], [.0090, .0105, .0165, .0215, .0200, .0135, .0065]); tr = lambda q: np.stack([np.interp(q * LT, L, K[:, i]) for i in range(3)], 1)
    def the_duoi(goc, sau, q0, q1, w, o, seg, xoe, ng, v0=0.):
        q = np.linspace(q0, q1, seg + 1); c = tr(q); T = chuan(np.gradient(c, axis=0)); X = np.tile(A3(1, 0, 0), (len(q), 1)); X = chuan(X - T * (X * T).sum(1, keepdims=True)); Y = np.cross(T, X); g = goc + .35 * np.sin(q * 4 + goc * 3) * q; d = X * (np.cos(g) * 1.12)[:, None] + Y * (np.sin(g) * .88)[:, None]; r = r_(q) * sau + xoe * q ** 3; f0 = goc * 5
        C = c + d * r[:, None] + X * (.0045 * np.sin(q * 8 + 1.3 + .8 * np.sin(f0)) * q)[:, None] + Y * (.0030 * np.sin(q * 8 + f0) * q)[:, None]; return the_toc(G, C, chuan(d), w * np.interp(q, [0, .1, .35, .8, 1.], [.45, .55, 1., .9, .7]), o, rng.random() < .5, cong=.30, nghieng=ng, k=q, v=(v0, 1.), tron=.35)
    q = np.linspace(.0, .74, 8); c = tr(q); T = chuan(np.gradient(c, axis=0)); X = np.tile(A3(1, 0, 0), (8, 1)); Y = np.cross(T, X); g = np.linspace(0, 2 * np.pi, 9)[None]; r = (r_(q) * .74 * np.r_[np.ones(6), .7, .3])[:, None, None]; d = X[:, None] * np.cos(g)[..., None] * 1.1 + Y[:, None] * np.sin(g)[..., None] * .9; ghi("duoi", G.them(c[:, None] + d * r, np.broadcast_to(d, (8, 9, 3)), np.stack([o_uv("lot", np.linspace(.2, .5, 9), np.full(9, .2 + .75 * a)) for a in q]), np.repeat(q[:, None], 9, 1)))
    for i in range(12): ghi("duoi", the_duoi(i / 12 * 2 * np.pi + rng.uniform(-.2, .2), .86, 0, rng.uniform(.80, .97), .021, ("D1", "D2")[i % 2], 9, .002, rng.normal(0, .12)))
    for i in range(12): ghi("duoi", the_duoi((i + .5) / 12 * 2 * np.pi + rng.uniform(-.25, .25), 1.06, rng.uniform(0, .05), rng.uniform(.72, 1.03), .017, ("D2", "D3", "M1", "M2")[i % 4], 9, .005, rng.normal(0, .3)))
    for i in range(7): ghi("duoi", the_duoi(i / 7 * 2 * np.pi + rng.uniform(-.4, .4), 1.22, rng.uniform(.03, .2), rng.uniform(.8, 1.08), .014, ("S1", "S2", "M2")[i % 3], 7, .009, rng.normal(0, .6)))
    # --- day buoc: quan 3,5 vong roi hai dau ngan
    V2 = W0; n = 43; a = np.linspace(0, 2 * np.pi * 3.5, n); h = np.linspace(-.0050, .0050, n); r0 = R_NUT + .0026; c = NUT + D0 * h[:, None] + (A3(1, 0, 0) * np.cos(a)[:, None] + V2 * np.sin(a)[:, None]) * r0; c += D0 * (.0006 * np.sin(a * 2))[:, None]; T = chuan(np.gradient(c, axis=0)); e1 = chuan(c - NUT - D0 * h[:, None]); e2 = np.cross(T, e1); g = np.linspace(0, 2 * np.pi, 6)[None]; d = e1[:, None] * np.cos(g)[..., None] + e2[:, None] * np.sin(g)[..., None]
    ghi("day", G.them(c[:, None] + d * .0019, d, np.stack([o_uv("day", np.linspace(0, 1, 6), np.full(6, (i * .14) % 1.0 * .0 + (i % 8) / 8)) for i in range(n)])))
    for f in (1, -1):
        c = spline(np.array([NUT + A3(f * r0, 0, 0) + D0 * .004, NUT + A3(f * .0165, .004, -.008), NUT + A3(f * .019, .008, -.026), NUT + A3(f * .017, .010, -.046)]), 7); T, e1, e2 = frames(c); g = np.linspace(0, 2 * np.pi, 5)[None]; d = e1[:, None] * np.cos(g)[..., None] + e2[:, None] * np.sin(g)[..., None]; ghi("day", G.them(c[:, None] + d * .0014, d, np.stack([o_uv("day", np.linspace(0, 1, 5), np.full(5, i / 7)) for i in range(7)]), np.repeat(np.linspace(0, .22, 7)[:, None], 5, 1)))
    V, F, U, N, K_ = (np.concatenate(x) for x in (G.V, G.F, G.U, G.N, G.K)); o = mesh("ND_toc", V, F.tolist(), vat_toc(), uv=U); assert len(o.data.polygons) == len(F) and len(o.data.vertices) == len(V)
    o.data.normals_split_custom_set_from_vertices(N.tolist())
    # --- trong so: toc theo dau; duoi toc mem dan, chia cho co va lung tren
    trong_so_duoi(o, K_); print("  tam giac:", dem); return o


def trong_so_duoi(o, k, TS=(.05, .8, .97, .3, .9, .82)):
    """k: 0 = theo dau; 0..1 doc duoi toc (dau -> co -> lung tren); am = soi xoa sau gay, ngon an theo da co gan nhat (-k: doc soi)"""
    a, b, M, c, d, S = TS; o["k"] = [float(x) for x in k]; m = ss(a, b, k) * M; s5 = ss(c, d, k) * S; W = np.stack([1 - m, m * (1 - s5), 0 * m, m * s5], 1); ten = ["head", "neck_01", "neck_02", "spine_05"]
    i = np.nonzero(k < 0)[0]; T = [str(x) for x in Z_["ten"]]; g = Z_["W"][:, [T.index(n) for n in ten]]; P = verts(o)[i]; co = np.nonzero((P_[:, 2] > 1.4) & (g.sum(1) > .9))[0]; D = ((P[:, None] - P_[co][None]) ** 2).sum(-1); q = np.argsort(D, 1)[:, :6]; w = g[co[q]].mean(1); w /= w.sum(1, keepdims=True); f = ss(.1, .5, -k[i])[:, None]; W[i] = W[i] * (1 - f) + w * f; return set_weights(o, ten, W)


if __name__ == "__main__":
    reset()
    if "luoi" not in DOI: ve_to()
    o = dung(); del o["k"]; finish("toc", [o], NGAN_SACH)
