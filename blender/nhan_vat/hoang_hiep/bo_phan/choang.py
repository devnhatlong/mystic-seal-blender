"""Bo phan CHOANG cua Hoang Hiep: ao choang dai (HH_ao_choang_dai), tam choang ngan rach sau lung (HH_ao_choang_ngan), co ao gom ve khoa (HH_co_ao).
python chay.py bo_phan/choang.py                       mo phong vai, ve tranh 2048, luu parts/choang.blend, chup ba anh
python chay.py bo_phan/choang.py xem [anh ...]         tranh 1024, khong luu parts/; lan mo phong truoc duoc nho lai trong thu muc tam neu tham so khong doi
Ba lop vai deu la luoi (v, u) MO PHONG THAT: vai rong / dai hon khung nen tu gap nep, treo trong luc, va cham voi giap that cua nguoi khac (truong khoang cach), dang lon bam mat dan ve tay theo anh. Tu mot luoi min lay ra ban thap, phap tuyen, che khuat va tranh ve."""
from vat_lieu import *
import vat_lieu as VL
import hashlib, tempfile
AR = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
XEM = "xem" in AR; ANH_ = [a for a in AR if a != "xem"]
bao = lambda *a: print("%.0fs" % (time.time() - T0), *a)
NHO = os.path.join(tempfile.gettempdir(), "hh_choang_nho"); os.makedirs(NHO, exist_ok=True)


def nho(ten, khoa, ham):
    """Chi khi 'xem': nho ket qua nang trong thu muc tam. Ban cuoi luon tinh lai."""
    f = os.path.join(NHO, ten + "_" + hashlib.md5(b"".join(np.asarray(k, np.float32).tobytes() if not isinstance(k, str) else k.encode() for k in khoa)).hexdigest()[:12] + ".npy")
    if XEM and os.path.exists(f): return np.load(f)
    t = time.time(); r = ham(); bao(ten, "%.0fs" % (time.time() - t)); np.save(f, r); return r


# ================================================================== 1. than va cham: giap that, tay va vat ao o the "mau" (chieu ve khung cua spine_05)
def trong_so(o):
    n = [g.name for g in o.vertex_groups]; W = np.zeros((len(o.data.vertices), len(n)))
    for v in o.data.vertices:
        for e in v.groups: W[v.index, e.group] = e.weight
    return n, W / np.maximum(W.sum(1, keepdims=True), 1e-6)


def theo_the(o, the):
    """Dinh cua vat o tu the `the`, dua ve khung nghi cua spine_05 (ao choang di theo xuong nay)."""
    G = giai(THE[the]); P = verts(o); n, W = trong_so(o); Q = np.zeros_like(P)
    for j, b in enumerate(n): R, p = G[b]; Q += W[:, j:j + 1] * ((P - GOC[b]) @ R.T + p)
    R, p = G["spine_05"]; return (Q - p) @ R + GOC["spine_05"]


H0, O_LUOI = np.array([-.52, -.27, .16]), .010          # goc va o cua luoi khoang cach


class Va:
    """Truong khoang cach co dau (am = trong than) tren luoi deu, noi suy tuyen tinh."""
    def __init__(s, D): s.D = D; s.n = np.array(D.shape); s.G = np.stack(np.gradient(D, O_LUOI), -1)

    def __call__(s, P, day):
        """Day cac diem gan hon `day` ra ngoai. Tra ve (P moi, cham 0/1)."""
        q = (P - H0) / O_LUOI; ok = ((q >= 0) & (q < s.n - 1.001)).all(-1); q = np.clip(q, 0, s.n - 1.001); i = q.astype(int); f = q - i; d, g = 0, 0
        for c in range(8):
            o = np.array([c & 1, c >> 1 & 1, c >> 2 & 1]); w = np.prod(np.where(o, f, 1 - f), -1); j = i + o; k = (j[..., 0], j[..., 1], j[..., 2]); d = d + w * s.D[k]; g = g + w[..., None] * s.G[k]
        e = np.where(ok, np.maximum(day - d, 0), 0); return P + nm(g) * e[..., None], e > 0


def khoi_than():
    """Luoi khoang cach toi (giap + co + khan + tay + vat ao + vo kiem) o the mau."""
    A = []
    for p in ("than", "tay", "dau", "vat", "vu_khi"):
        for o in load_part(p):
            if o.name in ("HH_mu_trum", "HH_mu", "HH_mat", "HH_kinh_mu", "HH_kiem", "HH_khien") or "gang" in o.name: bpy.data.objects.remove(o); continue
            o.data.vertices.foreach_set("co", theo_the(o, "mau").astype(np.float32).ravel()); o.data.update(); o.vertex_groups.clear(); o.data.materials.clear(); A.append(o)
    A += [tube("lap", [(0, -.01, 1.02), (0, -.012, 1.24), (0, -.005, 1.40), (0, .0, 1.47), (0, .005, 1.60)], [[.17, .14], [.175, .150], [.160, .125], [.118, .098], [.078, .078]], 24, up=(0, 1, 0)), tube("lap", [(0, -.01, 1.05), (0, -.01, .56)], [[.19, .16], [.27, .22]], 24, up=(0, 1, 0))] + [ellipsoid("lap", (f * .205, 0, 1.43), (.092, .135, .082)) for f in (1, -1)]
    a = fuse(A, .008, 2, "_va"); P = verts(a); B = BVHTree.FromObject(a, bpy.context.evaluated_depsgraph_get()); x, y, z = (np.arange(H0[i], h, O_LUOI) for i, h in enumerate((.52, .56, 1.70))); g = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1); r = np.full(g.shape[:3], .3)
    from itertools import product
    for i, j, k in product(*map(range, r.shape)):
        p = Vector(g[i, j, k]); q = B.find_nearest(p, .10)
        if q[0] is not None: r[i, j, k] = q[3] * (1 if (p - q[0]).dot(q[1]) >= 0 else -1)
    for _ in range(2): r[1:-1, 1:-1, 1:-1] = .4 * r[1:-1, 1:-1, 1:-1] + .1 * (r[2:, 1:-1, 1:-1] + r[:-2, 1:-1, 1:-1] + r[1:-1, 2:, 1:-1] + r[1:-1, :-2, 1:-1] + r[1:-1, 1:-1, 2:] + r[1:-1, 1:-1, :-2])
    bpy.data.objects.remove(a); return r


def them_mat(D, P, day):
    """Them mot tam vai da mo phong (m, n, 3) lam vat can: cac lop sau phai nam ngoai no (phia +Y / +Z). Tra ve luoi khoang cach moi."""
    m, n = P.shape[:2]; F, _, _ = VL_o(m, n); N = mat_luoi(P, np.array([0, 1., 0])); B = BVHTree.FromPolygons(P.reshape(-1, 3).tolist(), F.tolist()); N = N.reshape(-1, 3); D = D.copy(); lo = np.maximum(((P.reshape(-1, 3).min(0) - .06 - H0) / O_LUOI).astype(int), 0); hi = np.minimum(((P.reshape(-1, 3).max(0) + .06 - H0) / O_LUOI).astype(int) + 1, D.shape)
    for i in range(lo[0], hi[0]):
        for j in range(lo[1], hi[1]):
            for k in range(lo[2], hi[2]):
                p = Vector(H0 + np.array([i, j, k]) * O_LUOI); q = B.find_nearest(p, .06)
                if q[0] is None: continue
                a = N[F[q[2], 0]]; e = (p.x - q[0].x) * a[0] + (p.y - q[0].y) * a[1] + (p.z - q[0].z) * a[2]
                if abs(e) < .75 * q[3] or e < -.025: continue          # ngoai mep tam vai, hoac o qua sau phia trong: khong tinh
                D[i, j, k] = min(D[i, j, k], e - day)
    return D


from vat_lieu import _o as VL_o, _noi, _ts, _gon


# ================================================================== 2. mo phong
def _muot(n, r):
    """Ma tran lam mo Gauss (n, n), ban kinh r o."""
    i = np.arange(n); K = np.exp(-.5 * ((i[:, None] - i[None]) / max(r, .3)) ** 2); return K / K.sum(1, keepdims=True)


def lam_muot(P, a, b): m, n = P.shape[:2]; return np.einsum("ij,jkd->ikd", _muot(m, a), np.einsum("jk,ikd->ijd", _muot(n, b), P, optimize=True), optimize=True)


def phong(A, m, n):
    """Lay lai mang (m0, n0, ...) thanh (m, n, ...)."""
    A = np.asarray(A, float); a, c = np.linspace(0, A.shape[0] - 1, m), np.linspace(0, A.shape[1] - 1, n); i, j = np.minimum(a.astype(int), A.shape[0] - 2), np.minimum(c.astype(int), A.shape[1] - 2); s, t = (a - i)[:, None], (c - j)[None]
    if A.ndim == 3: s, t = s[..., None], t[..., None]
    return (A[i][:, j] * (1 - t) + A[i][:, j + 1] * t) * (1 - s) + (A[i + 1][:, j] * (1 - t) + A[i + 1][:, j + 1] * t) * s


def mat_luoi(P, ngoai=None):
    N = nm(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))); return N if ngoai is None or (N * ngoai).sum() > 0 else -N


def mo_vai(G, ngang, doc, mam, ghim, va, day=.006, keo=.35, giu=(.09, .08), luc=(0, .0, -.0011), buoc=(140, 90, 45), lap=22, cung=(.35, .22), phia=(0, 1, 0), can=.6, nghi=None):
    """Vai rang buoc vi tri (khong ngau nhien). G (m, n, 3) mat dan; ngang, doc (m, n): vai rong / dai hon mat dan bao nhieu lan; mam (m, n) nep mam (met, theo phap tuyen); ghim (m, n) bool: giu dung cho cua hinh mam;
    keo: dang LON (da lam mo ban kinh giu = ti le m, n) bi keo ve mat dan, nep nho thi tu do; keo co the la mang (m, n). va: Va, day (so hoac mang): khoang ho toi vat can. cung: chong gap gay. nghi: luoi da xep nep san, lay chieu dai soi (ca duong cheo) tu day (mac dinh = G). Chay tu luoi tho toi min; buoc = 0 thi bo muc do."""
    m, n = G.shape[:2]; P = None; G, ngang, doc, mam, keo, day = (np.broadcast_to(np.asarray(a, float), (m, n) if np.ndim(a) < 3 else (m, n, 3)) for a in (G, ngang, doc, mam, keo, day)); co_nghi = nghi is not None; nghi = G if nghi is None else nghi
    for b, k_ in enumerate((4, 2, 1)):
        if not buoc[b]: continue
        mm, nn = (m, n) if k_ == 1 else (m // k_ + 1, n // k_ + 1); g = phong(G, mm, nn); N = mat_luoi(g, phong(phia, mm, nn) if np.ndim(phia) == 3 else np.asarray(phia, float)); gn = phong(nghi, mm, nn); hw = np.linalg.norm(np.diff(gn, axis=1), axis=2) * phong(ngang, mm, nn)[:, 1:]; hd = np.linalg.norm(np.diff(gn, axis=0), axis=2) * phong(doc, mm, nn)[1:]; dy = phong(day, mm, nn); M0 = g + N * phong(mam, mm, nn)[..., None]; P = M0.copy() if P is None else phong(P, mm, nn)
        gh = (phong(np.asarray(ghim, float), mm, nn) > .5)[..., None]; P0 = np.where(gh, M0, 0); ke = phong(keo, mm, nn)[..., None]; r = giu[0] * mm, giu[1] * nn; Kv, Ku = _muot(mm, r[0]), _muot(nn, r[1]); lo = lambda A: np.einsum("ij,jkd->ikd", Kv, np.einsum("jk,ikd->ijd", Ku, A, optimize=True), optimize=True); LG = lo(g); O = P.copy(); g0 = np.asarray(luc, float) * (60 / mm)
        c1, c2 = (np.linalg.norm(gn[1:, 1:] - gn[:-1, :-1], axis=2), np.linalg.norm(gn[1:, :-1] - gn[:-1, 1:], axis=2)) if co_nghi else (np.sqrt((.5 * (hw[1:] + hw[:-1])) ** 2 + (.5 * (hd[:, 1:] + hd[:, :-1])) ** 2),) * 2

        def noi(A, B, L, k, chi_dai=False):
            d = B - A; l = np.sqrt((d * d).sum(-1, keepdims=True)) + 1e-9; e = (l - L[..., None]) / l * .5 * k
            if chi_dai: e = np.minimum(e, 0)
            d *= e; A += d; B -= d
        for t in range(buoc[b]):
            V = (P - O) * .92; O = P.copy(); P = P + V + g0
            for _ in range(lap):
                for s in (0, 1): noi(P[:, s:-1:2], P[:, s + 1::2], hw[:, s::2], .9); noi(P[s:-1:2], P[s + 1::2], hd[s::2], .9)
                for s in (0, 1): noi(P[s:-1:2, :-1], P[s + 1::2, 1:], c1[s::2], .25); noi(P[s:-1:2, 1:], P[s + 1::2, :-1], c2[s::2], .25)
                for q, k in zip((2, 4), cung):          # chong gap gay
                    for s in range(q):
                        for s2 in (0, 1):
                            i0 = s + s2 * q
                            if nn > i0 + q: noi(P[:, i0:-q:2 * q], P[:, i0 + q::2 * q], hw[:, i0:nn - q:2 * q] * q * .93, k, True)
                            if mm > i0 + q: noi(P[i0:-q:2 * q], P[i0 + q::2 * q], hd[i0:mm - q:2 * q] * q * .96, k, True)
                P = np.where(gh, P0, P)
            P = P + (LG - lo(P)) * ke
            if va: P, c = va(P, dy); O = np.where(c[..., None], O + (P - O) * can, O)          # ma sat: diem cham mat bot truot
            P = np.where(gh, P0, P)
    return P


L_ = lambda z, *kv: np.interp(-np.asarray(z, float), -np.array([a for a, _ in kv]), [b for _, b in kv])          # noi suy theo z giam dan


# ================================================================== 3. ao choang dai
def mat_dai(m, n):
    """Mat dan cua ao choang dai theo anh: mat cat ngang hinh chu C, hai mep cuon vao trong de tu truoc thay dai vai sang; tu dau goi tro xuong mep mo thang ra ngoai de mui nhon lien mot tam voi gau. u 0 = mep trai nhan vat (+X)."""
    z = 1.522 - 1.345 * np.linspace(0, 1, m); R = []; hq = lambda g: np.array([math.cos(math.radians(g)), -math.sin(math.radians(g))])
    for q in z:
        yc = L_(q, (1.53, .150), (1.50, .185), (1.44, .215), (1.31, .232), (1.11, .262), (.91, .306), (.66, .394), (.48, .452), (.20, .492)); r = L_(q, (1.35, 0.), (.95, .35), (.6, 1.), (.2, 1.)); mo = ss(.82, .42, q)
        xl = L_(q, (1.53, .150), (1.48, .172), (1.42, .186), (1.34, .198), (1.25, .218), (1.10, .264), (.90, .318), (.60, .386), (.35, .374), (.2, .364)); yl = L_(q, (1.53, .110), (1.48, .143), (1.42, .180), (1.36, .190), (1.18, .191), (1.02, .216), (.90, .222), (.60, .262), (.25, .325))
        xr = L_(q, (1.53, .150), (1.48, .172), (1.42, .186), (1.34, .198), (1.25, .218), (1.10, .258), (.90, .302), (.60, .338), (.35, .335), (.2, .326)); yr = L_(q, (1.53, .110), (1.48, .143), (1.42, .180), (1.36, .190), (1.18, .202), (.90, .268), (.60, .318), (.25, .350)); D = []
        for x, y, gg in ((xl, yl, (18, 28, 38)), (xr, yr, (20, 30, 40))):          # dai mep: cuon vao (tren) -> mo thang ra (duoi), giu nguyen do dai
            g = np.array([(x, y + .06 * r + .012)]); a = np.array([(x - .012 * r, y + .012 * r), (x - .045 * r, y - .010 * r), (x - .085 * r, y + .010 * r)]); o = g + np.cumsum([hq(k) * l * r for k, l in zip(gg, (.050, .040, .045))], 0); D.append(np.vstack([a[::-1] * (1 - mo) + o[::-1] * mo, g]))
        K = [*D[0], (xl * .86, yl * .40 + yc * .60), (xl * .5, yc - .012), (0, yc), (-xr * .5, yc - .012), (-xr * .86, yr * .40 + yc * .60), *(D[1][::-1] * (-1, 1))]
        R.append(deu(np.array([(x, y, q) for x, y in K]), n))
    R = np.array(R); v, u = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij"); return lay_luoi(R, v + .036 * ss(1, .45, np.abs(2 * u - 1)) * (1 - ss(0, .22, v)), u)          # mep tren vong xuong giua lung: khong lo ra trong long co ao


# nep ao dai: moi nep mot dong, bat dau o cho nhun duoi co ao, to dan xuong gau, co nep nhap vao nep ben, co nep tach ra, giua chung la vung vai phang. (duong di (v, u), be rong (v, m), cao (v, m), lech: + suon ben phai (u lon) thoai hon)
NEP_DAI = [([(0, .050), (.3, .040), (1, .034)], [(0, .012), (.4, .018), (1, .024)], [(0, .004), (.35, .010), (1, .018)], .2),
           ([(0, .190), (.3, .185), (.6, .160), (1, .135)], [(0, .016), (.3, .032), (.7, .060), (1, .080)], [(0, .008), (.3, .014), (.7, .036), (1, .050)], .30),
           ([(0, .300), (.3, .312), (.55, .298), (.75, .268)], [(0, .014), (.3, .026), (.75, .034)], [(0, .008), (.25, .015), (.45, .014), (.66, .0), (1, 0)], -.2),
           ([(0, .440), (.3, .430), (.6, .400), (1, .375)], [(0, .016), (.3, .036), (.6, .062), (1, .088)], [(0, .008), (.3, .020), (.6, .046), (1, .066)], -.35),
           ([(0, .470), (.50, .455), (.65, .480), (1, .535)], [(0, .02), (.5, .024), (.75, .038), (1, .046)], [(0, 0), (.50, 0), (.68, .018), (1, .036)], .35),
           ([(0, .570), (.3, .610), (.6, .665), (1, .705)], [(0, .016), (.3, .034), (.6, .054), (1, .072)], [(0, .008), (.3, .018), (.6, .038), (1, .056)], .30),
           ([(0, .728), (.3, .752), (.55, .760), (.75, .772)], [(0, .014), (.3, .026), (.75, .030)], [(0, .008), (.25, .014), (.42, .012), (.62, 0), (1, 0)], .1),
           ([(0, .850), (.3, .850), (.6, .862), (1, .880)], [(0, .014), (.3, .028), (.6, .040), (1, .052)], [(0, .008), (.3, .012), (.6, .024), (1, .038)], -.25),
           ([(0, .950), (.3, .958), (1, .966)], [(0, .012), (.4, .018), (1, .022)], [(0, .004), (.35, .010), (1, .018)], -.2)]


def cao_dai(v, u, W):
    """Nep ao choang dai: do cao (met, ra ngoai) va do nghieng ngang (met, ve phia u lon); W (m, 1): be ngang tung hang."""
    h = ng = 0
    for k, (c, r, a, le) in enumerate(NEP_DAI):
        c, r, a = (lam_muot(np.interp(v, *np.array(q, float).T)[..., None], 7, 1)[..., 0] for q in (c, r, a)); c = c + .010 * perlin(np.stack([v * 2.6, 0 * u, 0 * u + 7.3 * k], -1), 13); a = (.75 + .75 * ss(.16, .38, v) - .30 * ss(.55, 1, v)) * a * (1 + .30 * perlin(np.stack([v * 4.2, 0 * u, 0 * u + 3.1 * k], -1), 17)); d = (u - c) * W / (r * np.where(u > c, 1 + le, 1 - le)); g = a * np.exp(-np.abs(d) ** 2.1 * .9); h = h + g ** 2.6; ng = ng - le * 1.6 * g
    return h ** (1 / 2.6) + .008 * perlin(np.stack([u * 5, v * 1.6, 0 * u + 1.7], -1), 19) * ss(.05, .4, v) + .0040 * perlin(np.stack([u * 20, v * 1.8, 0 * u + 5.1], -1), 23), ng


def cot_theo_nep(P, vm, nl):
    """Cot luoi thap cua ao dai: day o cho vai cong, thua o cho phang, truot em theo nep. Tra ve (ml, nl) vi tri u."""
    m, n = P.shape[:2]; Q = lam_muot(P, 2, 1.2); c = np.zeros((m, n)); w = np.linalg.norm(np.diff(Q, axis=1), axis=2).mean(1)[:, None]; c[:, 1:-1] = np.linalg.norm(Q[:, 2:] - 2 * Q[:, 1:-1] + Q[:, :-2], axis=2) / w; c = lam_muot(c[..., None], 6, 2.2)[..., 0]; d = (c / c.mean(1, keepdims=True)) ** .55 + .55; f = np.concatenate([np.zeros((m, 1)), np.cumsum(.5 * (d[:, 1:] + d[:, :-1]), 1)], 1); f /= f[:, -1:]; R = np.stack([np.interp(np.linspace(0, 1, nl), f[i], np.linspace(0, 1, n)) for i in range(m)]); return np.stack([np.interp(vm, np.linspace(0, 1, m), R[:, j]) for j in range(nl)], 1)


def lam_dai(va, m=132, n=176):
    S = mat_dai(m, n); v, u = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij"); W = np.linalg.norm(np.diff(S, axis=1), axis=2).sum(1)[:, None]; N = mat_luoi(lam_muot(S, 4, 7), np.array([0, 1., 0])); h, ng = cao_dai(v, u, W); X = S + N * h[..., None] + nm(np.gradient(S, axis=1)) * ng[..., None]
    P = nho("dai", [S, X, va.D, "f1"], lambda: mo_vai(X, 1.005, 1.0, 0., v < .02, va, .008, giu=(.045, .018), keo=.45, buoc=(60, 50, 40))); E = P - X; El = lam_muot(E, 16, 6); P = X + El + (E - El) * (1 - .85 * ss(.03, .18, v))[..., None]          # bo nep nhan cheo do mo phong sinh ra, giu nep da dat
    for _ in range(3): P = P + lam_muot(va(P, .008)[0] - P, 1.2, 1.2)
    return P, u, v


# ================================================================== 4. tam choang ngan
def _ru(f, lech=.45):
    """Tiet dien nep ru mem cua tam ngan: song rong tron, ranh nong."""
    a = 2 * np.pi * f; a = a + lech * np.sin(a); return .62 * np.cos(a) + .13 * np.cos(2 * a)


# nep ru cua tam ngan: do vong xuong giua lung (met, tinh tu co) cua tung song nep. Nam nep dau khep thanh chu U roi chu V; cac nep sau mo ra o gau thanh nep doc hai ben.
RU = [.050, .094, .146, .212, .290, .395, .56, .84, 1.35, 2.3]; CAO_RU = [.006, .0075, .0095, .0115, .0135, .0125, .0115, .0105, .0095, .008]


def lam_ngan(P1, m=200, n=200):
    """Vai ru tu hai goc vai: mot ho duong cong long nhau chay suot tam (cang xuong giua lung cang nhon thanh chu V, ra hai ben thi dung dan thanh nep doc), nen cac nep khong bao gio cat nhau. Theo ref/rear.png, nam cach mat ngoai cua ao choang dai 1 - 3 cm."""
    v, u = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij"); q = 1 - 2 * u; x = .030 * ss(0, 1, v) + q * (.156 + .026 * ss(.1, 1, v) + .026 * ss(.35, 1, v) * ss(0, .7, q) + .009 * perlin(np.stack([v * 5, np.sign(q) * 3, 0 * u], -1), 4) * ss(.12, .3, v)); zt = 1.466 + .036 * q ** 2; z = zt + (1.062 - zt) * v; F, _, _ = VL_o(*P1.shape[:2]); B = BVHTree.FromPolygons(P1.reshape(-1, 3).tolist(), F.tolist())
    def cham(i, j): r = B.ray_cast(Vector((x[i, j], .9, min(z[i, j], 1.470))), Vector((0, -1, 0))); return r[0].y if r[0] else .2
    ya = np.array([[cham(i, j) for j in range(n)] for i in range(m)]); sm = lam_muot(ya[..., None], 14, 18)[..., 0]; y = np.maximum(sm + 1.5 * lam_muot(np.maximum(ya - sm, 0)[..., None], 12, 14)[..., 0], L_(z, (1.56, .150), (1.52, .185), (1.46, .216), (1.41, .200), (1.0, .10)) - 1.3 * x ** 2) - .004 * q ** 4; S = np.stack([x, y, z], -1)
    W = lambda a, b, s: perlin(np.stack([u * a, v * b, 0 * u + s], -1), 21); g = q + .05 * (1 - q * q); r = np.clip(np.abs(g), 0, .985); za = 1.550 - .012 * q; c = np.concatenate([np.linspace(-.05, .6, 700), np.linspace(.601, 6, 900)]); p = 2.3 - 1.08 * ss(.04, .34, c)
    d = np.stack([np.stack([np.interp(za[i, j] - z[i, j], c * (1 - r[i, j] ** p), c) for j in range(n)]) for i in range(m)]); d = d * (1 + .07 * W(1.7, 1.5, 1.3) + .035 * np.sign(g) * np.sin(6 + 9 * d.clip(0, .5)) * ss(0, .5, r)); k = np.array([-.05, 0, *RU, 6.]); f = np.interp(d, k, np.arange(-1, len(k) - 1))
    gz, gx = np.gradient(lam_muot(f[..., None], 1.5, 1.5)[..., 0]); bx, bz = (np.maximum(np.linalg.norm(np.gradient(S, axis=k), axis=-1), 1e-6) for k in (1, 0)); cach = lam_muot(np.minimum(1 / np.maximum(np.hypot(gx / bx, gz / bz), 1.), .10)[..., None], 3, 3)[..., 0]
    A = np.minimum(.30 * cach, np.interp(d, RU, CAO_RU)) * ss(.004, .016, cach) * (1 + .35 * W(1.5, 2.6, 4.)) * (1 - .35 * ss(.75, 1, v)); h = _ru(f) * A * ss(.0, .055, 1.452 + .035 * q * q - z) + .005 * W(4.5, 1.3, 3.) * ss(.35, .9, v)
    N = mat_luoi(S, np.array([0, 1., 0])); X = S + N * (h * (1 - .4 * np.abs(q) ** 6) + .024 - .011 * np.abs(q) ** 3)[..., None] - np.array([0, 0, 1.]) * (np.maximum(h, 0) * .6 * ss(.45, .25, d))[..., None]; X = lam_muot(X, 2., 2.); k = ss(1.50, 1.44, z); X[..., 1] = np.where(z < 1.50, np.maximum(X[..., 1], (ya + .012 - .002 * np.abs(q) ** 3) * k + X[..., 1] * (1 - k)), X[..., 1]); return X, f, np.maximum(ss(.5, .95, r), ss(.33, .55, d))


# ================================================================== 5. co ao: dai vai quan quanh co, hai dau gom ve khoa ben nguc phai; mep duoi cuon vao trong thanh nep tron, mep tren gap vao co
#       mep duoi                  song tren (sat co)
TRAM = [((-.103, -.190, 1.463), (-.100, -.186, 1.489)), ((-.045, -.192, 1.488), (-.050, -.170, 1.533)), ((.030, -.188, 1.495), (.018, -.150, 1.563)), ((.105, -.172, 1.505), (.074, -.112, 1.592)), ((.180, -.130, 1.527), (.112, -.062, 1.604)),
        ((.246, -.075, 1.528), (.130, .000, 1.606)), ((.284, -.010, 1.503), (.126, .056, 1.602)), ((.232, .064, 1.532), (.104, .102, 1.594)), ((.180, .160, 1.480), (.064, .136, 1.588)), ((.100, .208, 1.452), (.020, .150, 1.580)),
        ((.003, .237, 1.428), (-.030, .149, 1.572)), ((-.095, .208, 1.452), (-.078, .130, 1.580)), ((-.178, .160, 1.480), (-.112, .088, 1.588)), ((-.226, .062, 1.532), (-.130, .030, 1.590)),
        ((-.276, -.012, 1.490), (-.132, -.035, 1.582)), ((-.260, -.080, 1.466), (-.129, -.092, 1.560)), ((-.214, -.140, 1.450), (-.125, -.138, 1.530)), ((-.148, -.190, 1.457), (-.121, -.184, 1.496))]
# nep co ao: [vi tri ranh (s, q)], [do sau (s, 0..1)]. s doc vong co: 0 khoa, .36 vai trai, .59 giua gay, .85 vai phai, 1 khoa; q: 0 mep duoi .. 1 song tren. Mot vung rong phang + 2-3 nep hep, tan dan het o hai dau vai
NEP_CO = [([(0, .26), (.12, .25), (.25, .30), (.36, .33), (.46, .31), (.59, .27), (.71, .29), (.85, .26), (1, .26)], [(0, .9), (.12, .75), (.25, .35), (.33, 0), (.41, 0), (.50, .7), (.59, .95), (.68, .6), (.77, 0), (.83, 0), (.92, .7), (1, .9)]),
          ([(0, .47), (.12, .46), (.25, .57), (.36, .63), (.46, .56), (.59, .51), (.71, .53), (.85, .47), (1, .47)], [(0, 1.), (.12, 1.), (.25, .8), (.36, .30), (.46, .6), (.59, 1.), (.70, .8), (.80, .30), (.86, .30), (.93, 1.), (1, 1.)]),
          ([(0, .68), (.12, .64), (.25, .76), (.36, .83), (.46, .79), (.59, .74), (.71, .76), (.85, .66), (1, .68)], [(0, .9), (.12, .9), (.25, 1.), (.36, .55), (.46, .6), (.59, .8), (.70, .7), (.80, .4), (.87, .5), (.93, .9), (1, .9)]),
          ([(0, .86), (.12, .81), (.25, .88), (.7, .9), (.85, .82), (1, .86)], [(0, .7), (.10, .6), (.20, 0), (.86, 0), (.94, .7), (1, .7)])]


def nep_co(q, s, w):
    """Do cao nep co ao (met) va mat do hang luoi thap can co. Moi nep: ranh hep o duoi, go tron chom len phia tren, xa ra thi phang."""
    h = 0; d = 1.
    for i, (c, a) in enumerate(NEP_CO):
        c, a = (lam_muot(np.interp(np.linspace(0, 1, 400), *np.array(k, float).T)[:, None, None], 8, .3)[:, 0, 0] for k in (c, a)); c, a = (np.interp(s, np.linspace(0, 1, 400), k) for k in (c, a)); c = c + .022 * perlin(np.stack([s * 6, 0 * s, 0 * s + 7.7 * i], -1), 31); o = np.minimum(.0125 + .003 * perlin(np.stack([s * 4, 0 * s, 0 * s + 3.3 * i], -1), 33), .075 * w); x = (q - c) * w / o
        h = h + a * np.minimum(.0145, .095 * w) * (np.exp(-((x - 1.35) / 1.05) ** 2) + .40 * np.exp(-((x - 3.0) / 1.7) ** 2) - .70 * np.exp(-(x / .60) ** 2)); d = d + 2.4 * a * np.exp(-((x - .6) / 1.7) ** 2)
    return h, d


def hang_co(P, un, k):
    """Hang luoi thap cua co ao: k hang tren phan co nep, day o cho co nep, + 2 hang mep cuon + 2 hang gap vao co."""
    m, n = P.shape[:2]; i0, i1 = int(.09 * m), int(.82 * m); w = np.linalg.norm(np.diff(P[i0:i1], axis=0), axis=2).sum(0); q, s = np.meshgrid(np.linspace(0, 1, 400), un, indexing="ij"); d = nep_co(q, s, np.interp(s, np.linspace(0, 1, n), w))[1]; f = np.concatenate([0 * d[:1], np.cumsum(.5 * (d[1:] + d[:-1]), 0)]); f /= f[-1]
    return np.array([np.r_[0, .045, .09 + .73 * np.interp(np.linspace(0, 1, k), f[:, j], q[:, 0]), .90, 1.] for j in range(len(un))]).T


def mat_co(m, n):
    """Mat dan co ao: hang 0 = mep cuon duoi, hang cuoi = mep gap vao co; cot 0 = khoa, di qua vai trai, sau gay, vai phai roi ve khoa."""
    R = []
    for a, c in TRAM:
        a, c = np.array(a), np.array(c); w = np.linalg.norm(c - a); up = nm(np.array([a[0] * 1.6, a[1] * .9, .16])); k = float(ss(.14, .24, abs(a[0]))); b = (.20 - .09 * k - .08 * float(ss(.05, .16, a[1]))) * w * ss(.05, .15, w); tr = nm(np.array([c[0], c[1], 0])); e = min(.022 - .008 * k, .3 * w)          # vai: om sat vom giap, mep cuon thon lai
        R.append([a + nm(c - a) * e * 1.1 - up * (.012 - .005 * k), a + nm(a - c) * e * .15 - up * .003, a * .67 + c * .33 + up * b * .95, a * .30 + c * .70 + up * b * .80, c, c - tr * .010 - (0, 0, .004), c - tr * .020 - (0, 0, min(.030, w * .35))])
    R = np.array(R); X = np.stack([deu(R[:, i], n) for i in range(R.shape[1])]); t = np.interp(np.linspace(0, 1, m), (0, .09, .32, .56, .82, .89, 1), np.arange(7)); return np.stack([spline(X[:, j], 301)[(t * 50).round().astype(int)] for j in range(n)], 1)


def lam_co(va, m=84, n=300):
    S = mat_co(m, n); t, s = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij"); i0, i1 = int(.09 * m), int(.82 * m); w = np.linalg.norm(np.diff(S[i0:i1], axis=0), axis=2).sum(0)[None]
    ngoai = nm(np.stack([S[..., 0], S[..., 1], 0 * s + .12], -1)); b = ss(.93, .80, t) * ss(.03, .13, t); h = nep_co((t - .09) / .73, s, w)[0] * b + .0035 * perlin(np.stack([s * 7, t * 1.6, 0 * s + 5.], -1), 3) * b * ss(.05, .12, w); dau = np.minimum(s, 1 - s); ghim = dau < .010
    N = mat_luoi(S, ngoai); X = S + N * h[..., None]; day = np.where(t > .84, -.05, np.where(t < .08, .002, .006 + .004 * ss(.06, .14, t)))
    P = nho("co", [S, X, day, va.D, "f1"], lambda: mo_vai(X, 1.0, 1 + .02 * b, 0., ghim, va, day, keo=np.where(t > .80, .6, .40), giu=(.030, .012), luc=(0, 0, -.0006), buoc=(0, 30, 45), phia=ngoai, cung=(.12, .05))); E = P - X; El = lam_muot(E, 7, 12); P = X + El + (E - El) * (1 - .8 * ss(.02, .07, dau))[..., None]          # bo nep nhan vun do mo phong, giu nep da dat
    for _ in range(2): P = P + lam_muot(va(P, day)[0] - P, 1.2, 2.5)
    return P, s, t


# la co ao dung ben phai: hang = chan (nam trong song tren cua dai co) -> mep nhon lat ra ngoai; cot: tu sau gay toi khoa
LA = [((.044, .134, 1.530), (.046, .140, 1.545), (.047, .144, 1.554)), ((-.016, .138, 1.550), (-.018, .148, 1.575), (-.019, .155, 1.588)), ((-.066, .113, 1.538), (-.080, .136, 1.606), (-.090, .150, 1.622)), ((-.100, .076, 1.540), (-.120, .090, 1.630), (-.138, .092, 1.648)), ((-.114, .028, 1.540), (-.140, .028, 1.630), (-.166, .024, 1.644)),
      ((-.117, -.023, 1.534), (-.148, -.036, 1.612), (-.212, -.058, 1.606)), ((-.119, -.072, 1.522), (-.140, -.086, 1.582), (-.168, -.100, 1.576)), ((-.120, -.118, 1.522), (-.132, -.128, 1.548), (-.156, -.134, 1.556)), ((-.116, -.150, 1.500), (-.122, -.158, 1.514), (-.130, -.164, 1.518)), ((-.112, -.176, 1.480), (-.114, -.182, 1.486), (-.117, -.186, 1.488))]


def lam_la(m=40, n=120):
    R = np.array(LA); X = np.stack([deu(R[:, i], n) if i < 2 else np.stack([np.interp(np.linspace(0, len(R) - 1, n), np.arange(len(R)), R[:, 2, k]) for k in range(3)], 1) for i in range(3)]); a = np.linspace(0, 1, m); G = np.stack([spline(X[:, j], m) for j in range(n)], 1); b, s = np.meshgrid(a, np.linspace(0, 1, n), indexing="ij"); N = mat_luoi(G); W = perlin(np.stack([s * 5, b * 1.2, 0 * s], -1), 9)
    return G + N * (.006 * W * ss(.0, .5, b) + .0035 * _gon(2 * np.pi * (2.2 * b + .4 * W)) * ss(0, .2, b) * ss(1., .7, s))[..., None], s, b


def tach_co(P3, P1, ho=.017):
    """Phan sau cua co ao luon cach mat ngoai ao choang dai it nhat `ho`, chua cho cho vai ru luon o giua."""
    B = BVHTree.FromPolygons(P1.reshape(-1, 3).tolist(), VL_o(*P1.shape[:2])[0].tolist()); m, n = P3.shape[:2]; k = np.zeros((m, n))
    for i in range(int(.80 * m)):
        for j in range(n):
            p = P3[i, j]
            if p[1] < .09: continue
            r = B.ray_cast(Vector((p[0], .9, p[2])), Vector((0, -1, 0)))
            if r[0]: k[i, j] = max(r[0].y + ho - p[1], 0)
    e = lam_muot(k[..., None], 5, 7)[..., 0]; P = P3.copy(); P[..., 1] += np.maximum(e * 1.25, lam_muot(np.maximum(k, e)[..., None], 2, 3)[..., 0]); return P


def chui(P2, P3, P1):
    """Phan tren cua vai ru luon xuong duoi co ao that: y khong vuot mat co ao - 8 mm (duoi mep co ao thi noi dan ra), nhung van nam ngoai ao choang dai."""
    B, A = (BVHTree.FromPolygons(P.reshape(-1, 3).tolist(), VL_o(*P.shape[:2])[0].tolist()) for P in (P3[int(.03 * len(P3)):int(.85 * len(P3))], P1)); m, n = P2.shape[:2]; L = np.full((m, n), 9.)
    def cham(C, p): h = C.ray_cast(Vector((p[0], .9, p[2])), Vector((0, -1, 0))); return h[0].y if h[0] and h[0].y > .05 else None
    for j in range(n):
        d = None
        for i in range(m):
            y = cham(B, P2[i, j])
            if y is not None: d = (y - .010, P2[i, j, 2]); L[i, j] = d[0]
            elif d: L[i, j] = d[0] + .55 * max(d[1] - .006 - P2[i, j, 2], 0) - .003
    y = P2[..., 1]; e = lam_muot(np.maximum(y - L, 0)[..., None], 6, 9)[..., 0]; X = P2.copy(); X[..., 1] = y - lam_muot(np.maximum(e, np.maximum(y - L, 0))[..., None], 2, 5)[..., 0]; t = np.array([[cham(A, q) or -1 for q in r] for r in X]); X[..., 1] = np.maximum(X[..., 1], np.where(L < 8, t + .005, -1)); return X


# ================================================================== 6. mep rach: D(diem anh) > 0 la con vai (met)
def _rang2(x, r, rong, sau):
    """Duong rang cua khong deu: 0 o mui nhon, tron o day khe. rong, sau: (nho, lon) met."""
    d = [x.min() - rong[1]]
    while d[-1] < x.max() + rong[1]: d.append(d[-1] + rong[0] + (rong[1] - rong[0]) * r.random() ** 1.7)
    d = np.array(d); i = np.clip(np.searchsorted(d, x) - 1, 0, len(d) - 2); q = (x - d[i]) / (d[i + 1] - d[i]); S = r.uniform(*sau, len(d))[i] * ((d[i + 1] - d[i]) / rong[1]) ** .5; return S * np.sin(np.pi * np.clip(q, 0, 1) ** r.uniform(.6, 1.7, len(d))[i]) ** .7


def cat_gau(X, Y, Z, W, goc, seed, rang, khe, lo, ben, z_ben, nn):
    """X (met, ngang), Z (do cao met) cua tung diem anh; W: be rong tung hang. goc: [(u, z)] duong gau ve tay; rang: [(rong, sau)]; khe: [(u, cao, rong)] duong rach doc; lo: [(u, z, a, b)] lo thung; ben: xo hai mep ben duoi z_ben. nn(lx, ly): nhieu. Tra ve (D, D khong ke lo thung)."""
    r = np.random.default_rng(seed); H = Y.max(); Wm = W.max(); xt = np.linspace(-.02, Wm + .02, 6000); zg = np.interp(xt / Wm, *np.array(goc).T); g = np.convolve(np.abs(np.gradient(zg, xt)), np.ones(121) / 121, "same"); zg = zg + sum(_rang2(xt, r, a, b) for a, b in rang) / (1 + (g / 2.2) ** 2); xs = X / W * Wm; lech = .010 * nn(.05, .07) * ss(.22, .02, Z - np.interp(xs, xt, zg)); g = np.abs(np.gradient(zg, xt)); D = (Z - np.interp(xs + lech, xt, zg)) / np.sqrt(1 + (.8 * np.interp(xs, xt, np.convolve(g, np.ones(41) / 41, "same"))) ** 2)
    for u, cao, ro in khe: z0 = np.interp(u, *np.array(goc).T); t = np.clip((z0 + cao - Z) / cao, 0, 1.4); D = np.minimum(D, np.hypot(xs - u * Wm - .006 * np.sin(Z * 37 + u * 50), np.maximum(Z - z0 - cao, 0)) - ro * t ** .6)
    Dg = D
    for u, z, a, b in lo: D = np.minimum(D, (np.hypot((xs - u * Wm) / a, (Z - z) / b) - 1) * min(a, b) + .0005 * nn(.006, .007))
    if ben: b_ = ben * ss(z_ben, z_ben - .35, Z) * (.25 + .75 * ss(.18, .36, Z)); e = .6 + .4 * np.tanh(nn(.05, .035)); e = np.minimum(X, W - X) - b_ * e * (1 + .35 * np.tanh(nn(.05, .012))); D, Dg = np.minimum(D, e), np.minimum(Dg, e)
    return D, Dg


GAU_DAI = [(0, .245), (.014, .186), (.028, .228), (.045, .272), (.072, .322), (.100, .372), (.122, .386), (.145, .356), (.17, .335), (.21, .366), (.27, .345), (.315, .300), (.36, .352), (.43, .334), (.485, .292), (.53, .318), (.59, .360), (.645, .338), (.695, .302), (.75, .352), (.805, .330), (.850, .348), (.878, .392), (.902, .376), (.928, .322), (.955, .264), (.972, .214), (.986, .176), (1, .240)]
KHE_DAI = [(.142, .110, .0035), (.395, .130, .004), (.575, .080, .004), (.785, .105, .004), (.105, .060, .003)]
LO_DAI = []          # lo giua tam vai trong nhu con mat: chi giu duong rach o gau
GAU_NGAN = [(0, 1.125), (.018, 1.090), (.060, 1.122), (.118, 1.140), (.166, 1.162), (.197, 1.134), (.235, 1.148), (.271, 1.182), (.305, 1.152), (.342, 1.134), (.395, 1.128), (.447, 1.084), (.500, 1.130), (.545, 1.155), (.605, 1.118), (.671, 1.142), (.750, 1.126), (.792, 1.176), (.868, 1.126), (.921, 1.076), (.966, 1.130), (1, 1.172)]
KHE_NGAN = [(.32, .050, .003), (.60, .040, .003), (.90, .070, .0035), (.10, .050, .003)]; LO_NGAN = [(.615, 1.216, .0042, .0130), (.985, 1.285, .010, .020)]


# ================================================================== 7. ve tranh vai
def loi(P, N, r):
    """Do loi (+) / lom (-) so voi ban lam mo ban kinh r met."""
    d = [max(np.median(np.linalg.norm(np.diff(P, axis=k), axis=2)), 1e-4) for k in (0, 1)]; return ((P - lam_muot(P, r / d[0], r / d[1])) * N).sum(-1) / r


def che(P, N, vat, tia=44, xa=.10, seed=2):
    """Che khuat (1 thoang .. 0 kin) tai cac dinh luoi, ban tia nua cau."""
    r = np.random.default_rng(seed); a = r.uniform(0, 2 * np.pi, tia); q = np.sqrt((np.arange(tia) + .5) / tia); K = np.stack([q * np.cos(a), q * np.sin(a), np.sqrt(1 - q * q)], 1); Q, M = P[::2, ::2], N[::2, ::2]; R = np.zeros(Q.shape[:2])
    for i in np.ndindex(R.shape):
        n = M[i]; t = nm(np.cross(n, (.31, .52, .79))); b = np.cross(n, t); p = Vector(Q[i] + n * .0025); e = 0.
        for k in K:
            h = vat.ray_cast(p, Vector(t * k[0] + b * k[1] + n * k[2]), xa)
            if h[3] is not None: e += 1 - (h[3] / xa) ** 1.5
        R[i] = 1 - e / tia
    return lam_muot(phong(R, *P.shape[:2])[..., None], .8, .8)[..., 0]


def mo2(A, r):
    """Lam mo Gauss anh A (h, w), ban kinh r px, mep giu nguyen."""
    k = int(3 * r) + 1; g = np.exp(-.5 * (np.arange(-k, k + 1) / r) ** 2); g /= g.sum()
    for x in (0, 1): B = np.pad(A, [(k, k) if i == x else (0, 0) for i in (0, 1)], mode="edge"); n = A.shape[x]; A = sum(q * np.take(B, np.arange(i, i + n), x) for i, q in enumerate(g))
    return A.astype(F4)


CHOANG = ("#978B77", "#574D3C", "#BDB198"); CHOANG_LOT = ("#999184", "#666053", "#BBB4A6")          # mau (nen, ranh, song) mat ngoai; mat trong (cung loai vai, xam hon mot chut; trong bong than nen hien ra toi)
def _no(M, k):
    for _ in range(k): M = M | np.roll(M, 1, 0) | np.roll(M, -1, 0); M = M | np.roll(M, 1, 1) | np.roll(M, -1, 1)
    return M


def lien_tam(K):
    """Phan vai lien nhau bang be rong >= 3 px, cong tua ngan toi da 5 px quanh no: bo soi 1-2 px va manh vun treo dau soi (nhin gan thanh dom bay lo lung)."""
    G = _noi(~_no(~K, 1))
    for _ in range(5): G = _no(G, 1) & K
    return G


def ve_vai(w, h, P, Nh, khung_, D_ham, AO, seed, mau=CHOANG, gau=None, lat=1, bui=.55, ban=.45, may=None, soi_xo=.006, sang=1., dam=1., rong=0., bun=1.):
    """Tranh mot tam vai w x h px tu luoi cao P (m, n, 3), Nh phap tuyen mat ngoai -> BC (co alpha), N, ORM; hang 0 = hang 0 cua luoi. khung_: (N, T, dau) cua ban thap. D_ham(X, Y, Z, W, nn) -> (D, D khong ke lo). Dam nhat chi di theo do cong that cua P (nep gap), nhieu tu do rat nhe.
    gau = (z thap, z cao): ngam nau dan xuong gau. may: khoang cach (met) duong may vien hai mep ben. lat = -1: mat trong. rong: them do dam nhat theo nep rong (ban kinh 8 cm). bun: do dam cua dat o gau."""
    up = lambda A: phong2(A, h, w).astype(F4); xs = np.concatenate([np.zeros((P.shape[0], 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1); ys = np.concatenate([np.zeros((1, P.shape[1])), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=2), 0)], 0); W1 = _muot(len(xs), 4) @ xs[:, -1]; xs = xs / xs[:, -1:] * W1[:, None]; X, Y, Z = up(xs), up(ys), up(P[..., 2]); W = up(np.repeat(W1[:, None], 2, 1)); sx, sy = w / float(np.median(W1)), h / float(np.median(ys[-1])); kk = [seed * 100]; px = 1 / min(sx, sy)
    def n(lx, ly, p=1.2): kk[0] += 1; return nhieu2(h, w, max(lx * sx, .6), max(ly * sy, .6), kk[0], p).astype(F4)
    lon, vua, nho, mang_ = n(.09, .12), n(.016, .022), n(.0032, .0040, 1.), n(.20, .26); D = Dg = np.full((h, w), .5, F4); A = np.ones((h, w), F4)
    if D_ham:          # doc alpha thoai 4 px va mep da lam mo: cat nguong (.4) ra duong lien, khong bac thang; soi xo mem, thua. D_ham la bo mang san co: mep rach cua mat ngoai, dung lai cho mat trong
        if callable(D_ham): D, Dg = (mo2(q + vua * .0008, 1.4) for q in D_ham(X, Y, Z, W, n)); Dt = D + soi_xo * ss(1.7, 2.8, n(.0018, .034, 1.)); K = Dt / px * .25 + .5 > .4; Dt = np.where(K & ~lien_tam(K), -2 * px, Dt)
        else: D, Dg, Dt = (up(q) for q in D_ham)
        ve_vai.rach = D, Dg, Dt; A = np.clip(Dt / px * .25 + .5, 0, 1).astype(F4)
    sd, sn = ((q - mo2(q, 2.2)).clip(-2.5, 2.5) for q in (n(.0011, .013, 1.), n(.013, .0011, 1.)))          # soi doc, soi ngang: min bang mot diem anh, bo phan rong de khong thanh ke ca-ro
    G = (up(loi(P, Nh, .030)) * 3.6 + up(loi(P, Nh, .012)) * 2.8 + (up(loi(P, Nh, .08)) * rong if rong else 0)).clip(-1.8, 1.6) * lat; ao = up(AO).clip(.05, 1); soc = n(.010, .20, 1.5); nh = np.exp(-np.abs(n(.028, .040, 1.5)) / .10) * ss(-.2, 1., n(.08, .11))
    nen, toi, sg = (hx(c) * sang for c in mau); C = np.empty((h, w, 3), F4); C[:] = nen; C = _ts(C, nen * np.array([1.03, .99, .93]), ss(.2, 1.6, n(.13, .16)) * .28); C = _ts(C, nen * np.array([.92, .93, .93]), ss(.3, 1.7, n(.10, .15)) * .22); C = _ts(C, toi, ss(.10, -1.35, G + .05 * soc + .03 * vua) * min(.52 * dam, .9)); C = _ts(C, toi, ss(.75, .25, ao) * .34); C = _ts(C, sg, ss(-.1, 1.15, G + .06 * soc + .10 * mang_ + .04 * vua) * .80 * bui)
    if gau:          # dat ngam nau dan xuong gau, vet nuoc kho co vien sam
        k = np.clip((gau[1] - Z) / (gau[1] - gau[0]) + .05 * lon + .04 * vua + .06 * n(.022, .22) + .02 * n(.007, .10, 1.), 0, 1.3); C = _ts(C, C * np.array([.86, .83, .77]), ss(.10, .85, k) * .95 * bun); C = _ts(C, hx("#696155") * sang, ss(.45, 1.05, k) * .40 * bun); C = _ts(C, hx("#4A4137") * sang, ss(.80, 1.12, k + .03 * nho) * .50 * bun); C = _ts(C, C * .80, np.exp(-((k - .62) / .035) ** 2) * .22 * bun); C = _ts(C, C * .80, np.exp(-((k - .86) / .030) ** 2) * .24 * bun)
    st = n(.05, .08, 1.5) + .20 * vua + .05 * nho; C = _ts(C, C * np.array([.84, .80, .74]), ss(1.0, 1.25, st) * ban); C = _ts(C, C * .76, np.exp(-((st - 1.05) / .06) ** 2) * .40 * ban); s2 = n(.012, .016, 1.4) + .1 * nho; C = _ts(C, hx("#4B3524"), ss(2.1, 2.4, s2 + .4 * lon) * .45 * ban)
    C = C * (1 + .024 * sd + .022 * sn + .012 * soc)[..., None].clip(.7, 1.3); C = C * (1 - .03 * nh)[..., None]; mep = np.zeros((h, w), F4); hm = 0.
    if may:          # vien may cuon hai mep ben: go noi + mui chi
        d = np.minimum(X, W - X); mep = ss(may * 1.15, may * .9, d); q = np.abs(((Y / .0085) % 1) - .5) < .30; chi = np.exp(-((d - may) / .0011) ** 2) * q; C = _ts(C, hx("#6E624D"), chi * .6); C = C * (1 - .18 * np.exp(-((d - may * 1.12) / .0014) ** 2))[..., None]; hm = ss(0, .003, d) * mep * .0011 - np.exp(-((d - may) / .0012) ** 2) * .0007 + chi * .0006
    if D_ham: C = C * (1 - .28 * ss(.016, .001, Dg) - .16 * ss(.004, .0, D) * (Dg > .006))[..., None]; C = _ts(C, sg * .92, ss(.0026, .0004, np.abs(Dg - .0010)) * .22 * ss(-.5, .9, nho + .5 * vua))
    Hh = (n(.022, .090, 1.4) * .0006 + n(.014, .020, 1.3) * .0004 + (sd + sn) * .00007 - .0004 * nh + hm + (ss(0, .003, Dg) * ss(.009, .003, Dg) * .0008 if D_ham else 0)).astype(F4)
    Nl, Tl, dau = khung_; N_, T_, H_ = (np.stack([up(q[..., i]) for i in range(3)], -1) for q in (Nl, Tl, Nh * lat)); N_ = nm(N_); T_ = nm(T_ - N_ * (N_ * T_).sum(-1, keepdims=True)); B_ = np.cross(N_, T_) * dau; z = np.maximum((H_ * N_).sum(-1), .28); gx = (np.roll(Hh, -1, 1) - np.roll(Hh, 1, 1)) * .5 * sx * lat; gy = (np.roll(Hh, 1, 0) - np.roll(Hh, -1, 0)) * .5 * sy * lat
    N = nm(np.stack([(H_ * T_).sum(-1) / z - gx.clip(-1.1, 1.1), (H_ * B_).sum(-1) / z - gy.clip(-1.1, 1.1), np.ones_like(gx)], -1)); R = ((.30 + .70 * ao) ** .9 * (1 + .02 * (sd + sn)) * (1 - .05 * nh)).clip(0, 1); return np.concatenate([C.clip(0, 1), A[..., None]], -1).astype(F4), (N * .5 + .5).astype(F4), np.stack([R, np.clip(.90 + .03 * vua, .7, 1), 0 * R], -1).astype(F4)


# ================================================================== 8. ban thap tu luoi cao
def chia(P, truc, k, deu_=.8, vung=None):
    """k vi tri 0..1 doc `truc`, day hon o cho cong nhieu."""
    A = np.moveaxis(lam_muot(P, 1.2, 1.2), truc, 0); A = A if vung is None else A[:, vung[0]:vung[1]]; c = np.zeros(len(A)); c[1:-1] = np.linalg.norm(A[2:] - 2 * A[1:-1] + A[:-2], axis=2).mean(1); L = np.linalg.norm(np.diff(A, axis=0), axis=2).mean(1); c = _muot(len(c), 1.5) @ c; m = (c / (c.mean() + 1e-9)) ** .5 + deu_; q = np.r_[0, np.cumsum(.5 * (m[1:] + m[:-1]) * (.35 + .65 * L / L.mean()))]; return np.interp(np.linspace(0, 1, k), q / q[-1], np.linspace(0, 1, len(q)))


def lay_luoi(P, V, U):
    """Lay mau song tuyen tinh luoi P (m, n, k) tai (V, U) 0..1."""
    m, n = P.shape[:2]; a, c = np.clip(V, 0, 1) * (m - 1), np.clip(U, 0, 1) * (n - 1); i, j = np.minimum(a.astype(int), m - 2), np.minimum(c.astype(int), n - 2); s, t = (a - i)[..., None], (c - j)[..., None]; return (P[i, j] * (1 - t) + P[i, j + 1] * t) * (1 - s) + (P[i + 1, j] * (1 - t) + P[i + 1, j + 1] * t) * s


def hang_theo_u(F, w, un, k, nua=.5):
    """Hang luoi thap cua vai ru om theo nep U: moi hang giu mot pha nep F o vung giua, w -> 1 (mep, gau) thi tro ve hang ngang deu."""
    m, n = F.shape; v = np.linspace(0, 1, m); jc = int(np.argmin(np.abs(np.linspace(0, 1, n) - nua))); f0 = np.maximum.accumulate(F[:, jc]) + 1e-6 * np.arange(m); q = f0 / f0[-1] * .62 + v * .38; vc = np.interp(np.linspace(0, 1, k), q, v); fc = np.interp(vc, v, f0); R = []
    for u in un:
        x = u * (n - 1); j = min(int(x), n - 2); a = x - j; f = np.maximum.accumulate(F[:, j] * (1 - a) + F[:, j + 1] * a) + 1e-6 * np.arange(m); vi = np.interp(fc, f, v); ww = w[:, j] * (1 - a) + w[:, j + 1] * a; h = np.maximum(np.interp(vi, v, ww), np.interp(vc, v, w[:, jc])); h = np.maximum.accumulate(h[::-1])[::-1] if u in (0, 1) else h; vv = vi * (1 - h) + vc * h; vv[0], vv[-1] = 0, 1; vv = np.maximum.accumulate(vv); R.append(vv * .97 + .03 * np.linspace(0, 1, k))
    return np.array(R).T


def manh(t, ten, P, N, o, vm, un, D_ham=None, AO=None, trong=None, AO2=None, day=.0035, seed=1, mau2=CHOANG_LOT, vien="lr", ve2=None, chung=False, mong=None, **ve):
    """Luoi cao P + phap tuyen ngoai N -> vat thap (co mat trong cach `day`, noi mep o cac canh `vien`), ve tranh vao o cua TamVai t. trong: o tranh mat trong; chung: mat trong dung chung o mat ngoai. mong = (z thap, z cao): hai mat sat dan vao nhau xuong gau rach, nhin ngang khong ho khe giua hai lop."""
    ml, nl = len(vm), un.shape[-1]; v = np.repeat(vm[:, None], nl, 1) if vm.ndim == 1 else vm; u = np.repeat(un[None], ml, 0) if un.ndim == 1 else un; Q = lam_muot(P, .7, .7); L = lay_luoi(Q, v, u); F, _, _ = VL_o(ml, nl); X = L.reshape(-1, 3); Q2 = lam_muot(P, .25 * len(P) / ml, .25 * P.shape[1] / nl); Tl, Dl = lay_luoi(nm(np.gradient(Q2, axis=1)), v, u), lay_luoi(np.gradient(Q2, axis=0), v, u); NL0 = lay_luoi(N, v, u)
    k = np.linalg.norm(X[F[:, 0]] - X[F[:, 2]], axis=1) < np.linalg.norm(X[F[:, 1]] - X[F[:, 3]], axis=1); q = np.where(k[:, None, None], F[:, [[0, 1, 2], [0, 2, 3]]], F[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3); g = np.cross(X[q[:, 1]] - X[q[:, 0]], X[q[:, 2]] - X[q[:, 0]]); q = q if (g * NL0.reshape(-1, 3)[q[:, 0]]).sum() > 0 else q[:, ::-1]
    tam = luoi("_t", X, q); Nl = normals(tam).reshape(ml, nl, 3); bpy.data.objects.remove(tam); a, b = np.linspace(0, 1, ml * 4), np.linspace(0, 1, nl * 3)
    def deu_(A):          # truong tren luoi thap (hang hoac cot cong) -> luoi deu
        if vm.ndim == 1: B_ = np.stack([np.interp(b, u[i], A[i]) for i in range(ml)]); return np.stack([np.interp(a, vm, B_[:, j]) for j in range(len(b))], 1)
        B_ = np.stack([np.interp(a, v[:, j], A[:, j]) for j in range(nl)], 1); return np.stack([np.interp(b, un, B_[i]) for i in range(len(a))])
    def khung_(s): return (*(np.stack([deu_(A[..., i]) for i in range(3)], -1) for A in (Nl * s, Tl)), np.sign((np.cross(Nl * s, Tl) * -Dl).sum()))
    pt = t.o_px(o); M = ve_vai(pt[2], pt[3], P, N, khung_(1), D_ham, AO if AO is not None else np.ones(P.shape[:2]), seed, **ve); t.dat(o, M)
    if D_ham:          # bo cac o luoi da rach het
        A = M[0][..., 3] > .1; yy, xx = (v * (pt[3] - 1)).astype(int), (u * (pt[2] - 1)).astype(int); co = np.array([[A[yy[i:i + 2, j:j + 2].min():yy[i:i + 2, j:j + 2].max() + 1, xx[i:i + 2, j:j + 2].min():xx[i:i + 2, j:j + 2].max() + 1].mean() > .015 for j in range(nl - 1)] for i in range(ml - 1)]); q = q[np.repeat(co.ravel(), 2)]
    else: co = np.ones((ml - 1, nl - 1), bool)
    us, kk = np.unique(q, return_inverse=True); f = kk.reshape(q.shape); V, FF, UV = [], [], []; dem = 0
    def uvo(p): return np.stack([p[0] + 1.5 + (p[2] - 3) * u.ravel(), p[1] + p[3] - 1.5 - (p[3] - 3) * v.ravel()], 1) / t.S
    V.append(X[us]); FF.append(f); UV.append(uvo(pt)[us][f]); dem += len(us)
    if trong or chung:
        p2 = pt if chung else t.o_px(trong); I = X - Nl.reshape(-1, 3) * (day * (.30 + .70 * ss(*mong, X[:, 2:])) if mong else day)
        if trong: t.dat(trong, ve_vai(p2[2], p2[3], P, mat_luoi(lam_muot(P, 3, 3.5), N), khung_(-1), D_ham and ve_vai.rach, AO2 if AO2 is not None else np.ones(P.shape[:2]), seed, **{**ve, "mau": mau2, "lat": -1, **(ve2 or {})}))
        V.append(I[us]); FF.append(f[:, ::-1] + dem); UV.append(uvo(p2)[us][f[:, ::-1]]); dem += len(us); u0 = uvo(pt); r = []; vao = []
        id_ = np.arange(ml * nl).reshape(ml, nl)
        for c, l, ok in (("l", id_[:, 0], co[:, 0]), ("r", id_[::-1, -1], co[::-1, -1]), ("t", id_[0, ::-1], co[0, ::-1]), ("d", id_[-1], co[-1])):
            if c in vien: r += [(l[i], l[i + 1]) for i in range(len(l) - 1) if ok[i]]; vao += [dict(l=(2, 0), r=(-2, 0), t=(0, -2), d=(0, 2))[c]] * (len(r) - len(vao))
        if r:
            r = np.array(r); A, B, B2, A2 = X[r[:, 0]], X[r[:, 1]], I[r[:, 1]], I[r[:, 0]]; k = len(r); V.append(np.concatenate([A, B, B2, A2])); e = np.arange(k) + dem; f1 = np.concatenate([np.stack([e, e + k, e + 2 * k], 1), np.stack([e, e + 2 * k, e + 3 * k], 1)]); nx = np.cross(B - A, A2 - A); tam_ = X[r[:, 0]] - L.mean((0, 1)); lech = np.array([L[min(max(i // nl, 0), ml - 1), nl // 2] for i in r[:, 0]]); ra = X[r[:, 0]] - lech if set(vien) <= set("lr") else tam_
            f1 = f1 if (nx * ra).sum() > 0 else f1[:, ::-1]; vao = np.array(vao) / t.S; uu = np.concatenate([u0[r[:, 0]], u0[r[:, 1]], u0[r[:, 1]] + vao, u0[r[:, 0]] + vao]); FF.append(f1); UV.append(uu[f1 - dem]); dem += 4 * k
    ob = luoi(ten, np.vstack(V), np.vstack(FF), None, uv=np.vstack([x.reshape(-1, 2) for x in UV])); t.vat.append(ob); print("  %-20s %d tam giac" % (ten, tris(ob))); return ob


# ================================================================== 9. trong so
def gan(o, ten, W):
    """W (n, k): chi giu 4 xuong lon nhat, chuan hoa."""
    W = np.array(W, float); np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); W[W < .02] = 0; W /= W.sum(1, keepdims=True); k = W.max(0) > 0; return set_weights(o, [n for n, a in zip(ten, k) if a], W[:, k])


def vai_(P, K=None):
    """Trong so vung vai nhu hai tam giap vai ben duoi: spine_05, clavicle, upperarm (theo |x|)."""
    x = np.abs(P[:, 0]); c = ss(.09, .20, x); c = c if K is None else c * ss(.03, .10, np.linalg.norm(P - K, axis=1)); a = np.interp(x, (.215, .26, .305), (0, .16, .28)) * ss(1.30, 1.40, P[:, 2]); l = P[:, 0] > 0; return {"spine_05": 1 - c, "clavicle_l": c * (1 - a) * l, "clavicle_r": c * (1 - a) * ~l, "upperarm_l": c * a * l, "upperarm_r": c * a * ~l}


def gan_ao(o):
    """Ao choang dai va tam ngan dung CHUNG mot ham theo (x, z), nen khong bao gio dam vao nhau: tren vai theo vai, duoi do theo 5 chuoi cape_a..e."""
    P = verts(o); k = ss(1.40, 1.505, P[:, 2]); R = {n: w * k for n, w in vai_(P).items()}; z = [CAPE["c"][i][2] for i in range(5)]; g = np.interp(-P[:, 2], [-(a + b) / 2 for a, b in zip(z, z[1:])], np.arange(4)); xc = np.stack([np.interp(-P[:, 2], [-q[2] for q in CAPE[c]], [q[0] for q in CAPE[c]]) for c in "abcde"], 1); f = np.zeros(len(P))
    for c in range(4): a, b = xc[:, c], xc[:, c + 1]; m = (P[:, 0] <= a) & (P[:, 0] >= b); f = np.where(m, c + (a - P[:, 0]) / (a - b), f)
    f = np.where(P[:, 0] < xc[:, 4], 4, f)
    for i, c in enumerate("abcde"):
        for j in range(4): R["cape_%s_%02d" % (c, j + 1)] = np.clip(1 - np.abs(f - i), 0, 1) * np.clip(1 - np.abs(g - j), 0, 1) * (1 - k)
    return gan(o, list(R), np.stack(list(R.values()), 1))


# ================================================================== 10. khoa, day xoan buoc cum nep, dai phu va cuc cai thu hai
def dong_cu(ten="DongCu"):
    n = Nut(ten); c, q = VL._ct(n); a, b = n.noise(40, 6, .65, .4), n.noise(170, 4, .6); m = n.mix(srgb("#474036"), srgb("#746A59"), n.ramp(n.mix(a, b, .35), (.36, 0), (.66, 1))); m = n.mix(m, srgb("#B8AD97"), n.math("MULTIPLY", c, .85)); m = n.mix(m, srgb("#17130E"), n.math("MULTIPLY", q, .95)); m = n.mix(m, srgb("#4F5546"), n.math("MULTIPLY", n.ramp(n.noise(60, 5, .7), (.56, 0), (.68, 1)), .45)); return n.xong(m, n.mix(n.ramp(a, (.3, .38), (.7, .58)), .9, q), n.mix(.92, .25, q), n.mix(a, b, .4), .3, .0008)


def dia(ten, c, n0, r, thap):
    """Khoa tron: dia vom, vanh ngoai bon soi, vong trong, nam giua, sau lo khoet quanh (nhu anh)."""
    n0 = nm(np.asarray(n0, float)); y = nm(np.array([0, 0, 1.]) - n0 * n0[2]); x = np.cross(y, n0)
    if thap: R = np.array([(1.02, -.34), (1.02, .16), (.90, .30), (.70, .16), (.34, .22), (.14, .40)]); q = 20
    else: R = np.array([(1.02, -.34), (1.02, .02)] + [(.90 + .12 * math.cos(a), .16 + .15 * math.sin(a)) for a in np.linspace(-.6, math.pi + .3, 22)] + [(v, .14 + .06 * (1 - v)) for v in np.linspace(.765, .52, 26)] + [(.44 + .07 * math.cos(a), .18 + .08 * math.sin(a)) for a in np.linspace(-.4, math.pi + .4, 14)] + [(v, .16) for v in np.linspace(.355, .285, 6)] + [(.27 * math.cos(a), .15 + .27 * math.sin(a)) for a in np.linspace(.05, 1.5, 14)]); q = 200
    a = np.linspace(0, 2 * np.pi, q, False); X = c + (x * np.cos(a)[None, :, None] + y * np.sin(a)[None, :, None]) * (R[:, :1, None] * r) + n0 * (R[:, 1:, None] * r); o = vo(ten, X, None)
    if thap: return o
    def khoet(P, N):
        d = P - c; u, v, k = d @ x, d @ y, d @ n0; ro, g = np.hypot(u, v) / r, np.arctan2(v, u); h = np.exp(-((ro - .90) / .10) ** 2) * .035 * np.cos(24 * g + 9 * (ro - .9)); lo = np.zeros(len(P))
        for i in range(6): b = i * np.pi / 3 + .3; lo = np.maximum(lo, ss(.115, .075, np.hypot(u / r - .635 * math.cos(b), v / r - .635 * math.sin(b))))
        return P + N * (h * r * (k > 0))[:, None] - n0 * (lo * .11 * r * (k > 0) * (ro < .80))[:, None] + N * (.012 * r * fbm(P, 260, 3))[:, None]
    deform(o, khoet); mon(o, nho=1.6, to=5.); o.data.materials.append(dong_cu(ten + "_m")); return o


def do_nho(P3, s, tt):
    """Tra ve vat thap da nuong vao tranh tam '_choang_nho' (512)."""
    m, n = P3.shape[:2]; t = np.linspace(0, 1, m); d = (t > .10) & (t < .80); a, b = P3[d, 0].mean(0), P3[d, -1].mean(0); K = .5 * (a + b) + np.array([-.003, -.012, -.002]); n0 = np.array([-.22, -1, .16]); vai = vai_choang("ChoangNho", gau=None, ban=.10); L, H = [], []
    L.append([dia("k", K, n0, .0245, True)]); H.append([dia("k_h", K, n0, .0245, False)])
    E = np.array([.046, -.198, 1.476]); h_ = P3[int(.27 * m), :int(.4 * n)]; k_ = np.argmin(np.abs(h_[:, 0] - .108)); cuoi = h_[k_] - nm(h_[k_] * (1, 1, 0)) * .036; g_ = P3[:int(.12 * m), :int(.4 * n)]; g_ = g_[:, np.argmin(np.abs(g_.mean(0)[:, 0] - .084))]; vao = np.array([.082, g_[:, 1].min() + .020, g_[:, 2].min() - .007]); Q = np.array([K + (.012, .004, -.012), (-.060, -.203, 1.455), (-.015, -.206, 1.456), (.022, -.204, 1.465), E, vao, cuoi])
    def dai(ten, m_, q, hi):
        D = deu(Q, m_); T_ = nm(np.gradient(D, axis=0)); nn = nm(np.array([.05, -1., .15]) - T_ * (T_ @ np.array([.05, -1., .15]))[:, None]); bb = np.cross(T_, nn); s_ = np.linspace(0, 1, m_); w = .0075 + .0065 * np.sin(np.pi * s_) ** .8 - .003 * np.exp(-((s_ - .80) / .06) ** 2); g = np.linspace(0, 2 * np.pi, q, False); A = np.repeat(g[None], m_, 0); R = 1 + (.40 * _gon(3.0 * A + 5 * s_[:, None]) + .16 * _gon(7 * A - 7 * s_[:, None]) if hi else 0); return vo(ten, D[:, None] + bb[:, None] * (np.cos(A) * w[:, None] * (1 + .4 * (R - 1)))[..., None] + nn[:, None] * (np.sin(A) * .0062 * R + .001)[..., None], None)
    lo = dai("p", 12, 8, False); hi = dai("p_h", 200, 96, True); mon(hi); hi.data.materials.append(vai); L.append([lo]); H.append([hi]); L.append([dia("c2", E + (0, -.0065, 0), (.10, -1, .12), .0125, True)]); H.append([dia("c2_h", E + (0, -.0065, 0), (.10, -1, .12), .0125, False)])
    o = nuong_tach("_choang_nho", list(zip(L, H)), tt, cage=.004, uv="mo", ao=24, angle=70)
    for h in H: [bpy.data.objects.remove(q) for q in h]
    return o, K


def dan_nho(t, o, ob):
    """Dan ba anh vua nuong vao o tranh cua TamVai, thu UV theo, xoa anh tam."""
    p = t.o_px(o)
    for s_, D_ in (("_BC", t.B), ("_N", t.N), ("_ORM", t.R)):
        f = os.path.join(TEX, "_choang_nho" + s_ + ".png"); i = bpy.data.images.load(f, check_existing=False); A = pixels(i); bpy.data.images.remove(i); k = A.shape[0] // p[2]; A = A[:p[2] * k, :p[2] * k].reshape(p[2], k, p[2], k, 4).mean((1, 3)); D_[p[1]:p[1] + p[2], p[0]:p[0] + p[2], :D_.shape[2]] = A[..., :D_.shape[2]]
        for j in list(bpy.data.images):
            if j.filepath and os.path.basename(j.filepath).startswith("_choang_nho"): bpy.data.images.remove(j)
        os.remove(f)
    u = np.empty(len(ob.data.loops) * 2, F4); ob.data.uv_layers.active.data.foreach_get("uv", u); u = u.reshape(-1, 2) * p[2] / t.S + np.array(p[:2]) / t.S; ob.data.uv_layers.active.data.foreach_set("uv", u.astype(F4).ravel()); t.vat.append(ob)


# ================================================================== 11. dung ca bo
O_DAI, O_TRONG, O_NGAN, O_CO, O_LA, O_NHO = (.002, .5, .640, .498), (.002, .002, .480, .270), (.646, .600, .352, .398), (.002, .276, .770, .220), (.486, .150, .290, .120), (.776, .276, .1875, .1875)


def dung(S=2048):
    D = nho("than", ["t2"], khoi_than); va = Va(D); P1, u1, v1 = lam_dai(va); D2 = nho("than2", [P1, D, "d"], lambda: them_mat(D, lam_muot(P1, 3, 5)[:80], .008)); P2, F2, w2 = lam_ngan(P1); P3, u3, v3 = lam_co(Va(D2)); P3 = P3 + (lam_muot(P3, .6, 3.2) - P3) * ss(.015, .07, np.minimum(u3, 1 - u3))[..., None]; Q3 = va(P3.reshape(-1, 3), .010)[0].reshape(P3.shape); P3 = P3 + lam_muot((Q3 - P3) * (ss(.05, .12, v3) * ss(.82, .74, v3))[..., None], 1., 2.); P3 = tach_co(P3, P1); P2 = chui(P2, P3, P1); P4, u4, v4 = lam_la(); bpy.ops.wm.read_factory_settings(use_empty=True)
    ng = np.array([0, 1., 0]); N1, N2 = mat_luoi(P1, ng), mat_luoi(P2, ng); N3 = mat_luoi(P3, nm(np.stack([P3[..., 0], P3[..., 1], 0 * u3 + .12], -1))); N4 = mat_luoi(P4, nm(np.stack([P4[..., 0], P4[..., 1], 0 * u4 + .1], -1))); V, F, k = [], [], 0
    for P in (P1, P2, P3, P4): V += P.reshape(-1, 3).tolist(); F += (VL_o(*P.shape[:2])[0] + k).tolist(); k += P.shape[0] * P.shape[1]
    B = BVHTree.FromPolygons(V, F); A = nho("ao", [P1, P2, P3, P4, "a3"], lambda: np.concatenate([che(P, N, B).ravel() for P, N in ((P1, N1), (P1, -N1), (P2, N2), (P3, N3), (P4, N4), (P4, -N4))])); R = []
    for P in (P1, P1, P2, P3, P4, P4): z = P.shape[0] * P.shape[1]; R.append(A[:z].reshape(P.shape[:2])); A = A[z:]
    a1, a1t, a2, a3, a4, a4t = R; t = TamVai("_choang_xem" if XEM else "choang", S); bao("che khuat")
    g1 = lambda X, Y, Z, W, nn: cat_gau(X, Y, Z, W, GAU_DAI, 5, [((.014, .060), (.012, .050)), ((.008, .024), (.003, .010))], KHE_DAI, LO_DAI, .010, .95, nn); g2 = lambda X, Y, Z, W, nn: cat_gau(X, Y, Z, W, GAU_NGAN, 8, [((.010, .030), (.003, .012))], KHE_NGAN, LO_NGAN, .007, 1.42, nn)
    vd = chia(P1, 0, 30, 2.5); dai = manh(t, "HH_ao_choang_dai", P1, N1, O_DAI, vd, cot_theo_nep(P1, vd, 61), g1, a1, trong=O_TRONG, AO2=.45 + .55 * a1t, seed=3, gau=(.26, .80), may=.013, mong=(.33, .50), sang=.88, dam=1.3, bui=.45, rong=3., ban=.18, ve2=dict(may=None, sang=.98, bun=.35, dam=.9)); gan_ao(dai)
    un = chia(P2, 1, 30, 1.6); ngan = manh(t, "HH_ao_choang_ngan", P2, N2, O_NGAN, hang_theo_u(F2, w2, un, 32), un, g2, a2, chung=True, day=.0030, mong=(1.14, 1.24), seed=6, sang=.88, gau=(1.00, 1.26), dam=1.55, bui=.60, bun=.5, rong=2.8, ban=.22); gan_ao(ngan)
    uc = chia(P3, 1, 72, 2.5); co = manh(t, "co", P3, N3, O_CO, hang_co(P3, uc, 19), uc, None, np.maximum(a3, .8 * ss(.78, .86, v3)), seed=9, sang=.88, ban=.2, rong=2., dam=1.6); la = manh(t, "la", P4, N4, O_LA, chia(P4, 0, 7, 1.), chia(P4, 1, 24, 1.), None, np.maximum(a4, a4t) * .5 + .5, chung=True, day=.0042, vien="lrd", seed=12, sang=.90, ban=.2, dam=.8)
    nh, K = do_nho(P3, v3, 768 if S > 1024 else 384); dan_nho(t, O_NHO, nh); w = vai_(verts(co), K); gan(co, list(w), np.stack(list(w.values()), 1)); w = vai_(verts(la), K); c = .35 * ss(1.55, 1.62, verts(la)[:, 2]); w = {a: b * (1 - c) for a, b in w.items()}; w["neck_01"] = c; gan(la, list(w), np.stack(list(w.values()), 1)); rigid(nh, "spine_05"); t.xong(); return [dai, ngan, join([co, la, nh], "HH_co_ao")]


def chup(ds, KQ):
    K = dict(px=800, compare=False); H = dict(cf=(0, -1, .1), cr=(0, 1, .1), cs=(-1, 0, .1), ct=(-.7, -.8, .5), cl=(.8, -.6, .4), cq=(-.6, .9, .4), cp=(.7, .9, .3), cu=(1, 0, .1)); G = dict(tqr=(.7, 1, .25), tqr2=(-.7, 1, .25), tq=(-.62, -1, .16), rear=(0, 1, 0), side=(-1, 0, 0), left=(1, 0, 0), front=(0, -1, 0))
    for a in ds:
        th = "chien" if a[:2] == "k_" else "chay" if a[:2] == "y_" else "mau"; b = a.split("_")[-1]; an = a[:2] == "n_" or a in ("r2",); KQ[0].hide_render = an
        if a in ("f", "s", "r", "c"): shoot("_choang_" + a, dict(f="front", s="side", r="rear", c="chien")[a], 760)
        elif a == "r2": shoot("_choang_r2", "rear", 760)
        elif b in G: shoot("_choang_" + a, px=900, dir=G[b], width=2.1, center=(0, .05, .95), compare=False, the=th)
        elif b == "kh": shoot("_choang_kh", px=900, dir=(-.2, -1, .12), width=.34, center=(-.06, -.18, 1.49), compare=False)
        elif b == "gau": shoot("_choang_" + a, px=900, dir=(.25, 1, .1), width=.9, center=(0, .4, .5), compare=False)
        elif b == "lung": shoot("_choang_" + a, px=900, dir=(.0, 1, .1), width=.62, center=(0, .3, 1.34), compare=False)
        else: shoot("_choang_" + a, dir=H[b], width=.8, center=(0, 0, 1.42), the=th, **K)
        KQ[0].hide_render = False


if __name__ == "__main__":
    reset(); KQ = dung(1024 if XEM else 2048); print("tong", sum(map(tris, KQ)))
    if not XEM: finish("choang", KQ, 15000)
    for p in ("than", "tay", "dau", "vat", "chan", "vu_khi"): load_part(p)
    chup(ANH_ or ["f", "s", "c"], KQ)
