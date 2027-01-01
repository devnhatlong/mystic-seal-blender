"""Dung thang go ghep doan + choi canh go cho map Seal Path.
blender -b --factory-startup --python dung_thang.py  -> thang_choi.blend (da lap), fbx/<ten>.fbx (1 m = 100 don vi Unreal), so_lieu.json
Truc: x ngang, z len, nguoi leo dung phia +Y, san va tuong phia -Y. Goc thang: mat phang truc bac thang; goc choi: mat dat, giua mep truoc san."""
import bpy, sys, os, math, json
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
bpy.ops.wm.read_factory_settings(use_empty=True)
from khoi import *
SC = bpy.context.scene; COL = bpy.data.collections.new("ThangVaChoi"); SC.collection.children.link(COL); VC = bpy.data.collections.new("VaCham"); SC.collection.children.link(VC)
XR, BUOC, RB, YT = .25, .60, .020, .06                # truc ray, chieu cao doan, ban kinh bac, mat phang thang truoc mep san
_r = np.random.default_rng(4); TD = {s: chu_nhat(.045, .070, .0095) + _r.uniform(-.0016, .0016, (12, 2)) for s in (-1, 1)}      # tiet dien ray co dinh moi ben
U_ = {s: np.r_[0, np.cumsum(np.linalg.norm(np.roll(TD[s], -1, 0) - TD[s], axis=1))] / 1.6 for s in TD}; UV = {-1: (.13, .31), 1: (.60, .77)}


# ================================================================== THANG
def ray(K, s, Z, vz, bien, nap, ghe=1., hat=0.):
    """Mot thanh ray; vz(z): do dai tho go (met) tai z; bien(z, tiet dien) -> tiet dien moi, lech z tung dinh."""
    X, S = [], []
    for z in Z:
        C, dz = TD[s].copy(), np.zeros(12); e = em(0, .05, abs(z) - .045) * em(0, .05, BUOC - .045 - z) * ghe
        for j in range(12):
            p = V(C[j, 0] + s, C[j, 1], z); k = nz(p * V(1, 1, 1), 9, hat) * .0032 + nz(p, 23, hat + 5) * .0012
            if j % 3: k -= max(0, nz(V(j // 3 * 2., s, z), 11, hat + 9)) * .0085              # canh mon
            C[j] += TD[s][j] / np.linalg.norm(TD[s][j]) * k * e
        if bien: C, dz = bien(z, C)
        X.append(np.c_[C[:, 0] + s * XR, C[:, 1], z + dz]); S.append(vz(z) + dz)
    K.luoi(X, S, GO, nap, UV[s], None, U_[s], (0, 1, 0))


def bac(K, z, hat):
    """Bac thang: truc dung cao do z, doan giua |x| < 0.20 tron deu, hai dau thoi qua ray."""
    n, e0, e1 = 12, .309 + K.R(-.004, .006), .309 + K.R(-.004, .006); X, S = [], []; C = tron(n, 1, .13)
    for x in (-e0, -e0 + .007, -.236, -.20, 0, .20, .236, e1 - .007, e1):
        r = RB / math.cos(math.pi / n) ** .5; q = [r + nz(V(x, *c), 6, hat) * (.0009 if abs(x) < .21 else .0026) for c in C]; q = np.array(q) - (.0045 if abs(x) > .3 and x in (-e0, e1) else 0)
        k = (C[:, 0] * math.cos(hat) + C[:, 1] * math.sin(hat)) * (.005 if abs(x) > .29 else 0) - (.005 if x > .29 else -.005 if x < -.29 else 0); X.append(np.c_[x + k, C[:, 0] * q, z + C[:, 1] * q]); S.append(x + k)
    K.luoi(X, S, GO, (1, 1))


def chot(K, p, d, r=.0075, l=.010, n=6, mat=GO):
    """Dau chot go / dau dinh."""
    p, d = V(*p), don(d); a = don(np.cross(d, V(.3, .8, .5))); b = np.cross(d, a); C = tron(n, 1, K.R(0, 1)); K.luoi([p + d * h + (a * C[:, :1] + b * C[:, 1:]) * r * e for h, e in (((-.006, 1), (l * .72, 1), (l, .72)) if mat != SAT else ((-.003, 1.1), (l * .7, .8)))], [[0] * n, [l] * n, [l * 1.4] * n][:3 if mat != SAT else 2], mat, (2, (2, p + d * l * 1.08)))


def khop(K, s, z, kieu):
    """Khop bac - ray: X day du, x nhe, c chot go."""
    A, B = Than((s * XR, 0, z), (0, 0, 1), TD[s] * 1.03, len_=(0, 1, 0)), Than((s * XR, 0, z), (1, 0, 0), r=RB + .001); A.q = V(s * XR, 0, z) + np.c_[TD[s] * 1.02, np.zeros(12)]
    if kieu in "cC": chot(K, (s * XR + K.R(-.003, .003), .030, z + K.R(-.004, .004)), (K.R(-.1, .1), 1, K.R(-.1, .1)))
    if kieu in "Xx": buoc_x(K, A, B, (0, 1, 0), .0068 if kieu == "X" else .0062, (2, 1) if kieu == "X" else (1, 1), 5, 33, dau=-1.75 - K.R(0, .4))
    if kieu in "XC":
        if kieu == "C": quan(K, A, .047, 2.1, .0066, 5, 32, pha=2.)
        day_thua(K, (s * (XR + .0245), .030, z + (.018 if kieu == "X" else .045)), K.R(.085, .13), (s * 1, .35, .1), .0060)


def doan(ten, hat, kieu):
    K = Khoi(hat); g = {"A": (1, -1, 1), "B": (-1, 1, -1), "C": None}[ten]
    def vz(z):       # van go gap doi o dung bac thang -> hai dau doan luon cung mot cho tren anh, ghep kieu gi cung lien van
        if g is None: return min(z, BUOC - z)
        return g[0] * min(z, .15) + g[1] * min(max(z - .15, 0), .30) + g[2] * max(z - .45, 0)
    for s in (-1, 1): ray(K, s, (0, .045, .095, .15, .215, .30, .385, .45, .505, .555, BUOC), vz, None, (1, 1), 1, hat + s * 2)
    for i, z in enumerate((.15, .45)): bac(K, z, hat + i * 3.3)
    for (s, z), t in zip(((-1, .15), (1, .15), (-1, .45), (1, .45)), kieu): khop(K, s, z, t)
    return K.vat("SM_Thang_Doan_" + ten, COL)


def chan():
    K = Khoi(31)
    for s in (-1, 1):
        def bien(z, C):
            t = em(-.12, -.32, z); C = C * (1 - (.62 if s < 0 else .38) * t ** 1.3) + V(.006, -.010) * t * s; dz = np.zeros(12)
            for j in range(12): C[j] *= 1 - .22 * t * max(0, nz(V(j * .7, s, z), 5, 3))
            if z < -.30: dz = np.array([K.R(-.006, .05) for _ in range(12)]) if s > 0 else np.array([K.R(0, .022) for _ in range(12)])
            return C, dz
        ray(K, s, (-.318, -.262, -.20, -.14, -.09, -.045, 0), lambda z: z, bien, ((3, V(s * XR + .003 * s, -.006, -.29 if s > 0 else -.319)), 1), 1.6, 40 + s)
    return K.vat("SM_Thang_Chan", COL)


def dinh():
    K = Khoi(37)
    for s in (-1, 1):
        cao = .147 if s < 0 else .141
        def bien(z, C):
            dz = np.zeros(12)
            if .05 < z < .118: C[:, 0] = np.maximum(C[:, 0] * s, .0015 + (C[:, 0] * s < -.018) * 0) * s; C[:, 1] *= .95; C[:, 0] -= s * (C[:, 0] * s > .02) * .002           # khac nguong mat trong cho day om
            if z > .12: dz = np.clip(C[:, 0] * s * .10 - C[:, 1] * .10 - .0057, -.02, 0) * (z > .125)
            if z == cao: C = C * (.80, .86)
            return C, dz
        ray(K, s, (0, .045, .0505, .1175, .1215, cao - .007, cao), lambda z: z, bien, (1, 1), .4, 44 + s)
        dam(K, (s * .252, -.100, .007), (s * .252, -.030, .007), .034, .070, GO, m=3, c=.007, nham=.002, mon=.003, hat=50 + s, nap_c=.003)          # con ke giua ray va xa
        r, W = .011, []                                     # day to om co ray roi vong qua xa ngang cua choi (xa: y -0.22..-0.10, z -0.03..0.10 theo toa do manh nay)
        for t in range(2):
            z, a = .0630 + .0225 * t, .247 + .0225 * t
            W += [(.2385, -.004, z), (.2385, -.050, z + .006), (a, -.094, .083), (a, -.160, .0885), (a, -.222, .083), (a + .004, -.2325, .035), (a + .009, -.222, -.034), (a + .012, -.160, -.0425), (a + .015, -.094, -.034), (.2845, -.050, .006 + .020 * t), (.2850, -.008, z - .006), (.2815, .032, z + .001), (.262, .0465, z + .005), (.2450, .0400, z + .012)]
        W = W[1:] if s > 0 else W; W = [(.255, -.02, .063)] + W + [(.2385, -.004, .1075), (.250, -.030, .1075)]
        day(K, nan([(s * x, y, z) for x, y, z in W], 4), r, 6, .0017); day_thua(K, (s * .277, .036, .078), .15 + .03 * s, (s * 1, .3, 0), .0095, 6)
    return K.vat("SM_Thang_Dinh", COL)


# ================================================================== CHOI CANH
CS, XC, YC, RC = 3.90, 1.08, (-.12, -2.08), (.118, .094)           # mat san; tam coc; ban kinh coc duoi, tren
XB, RL = .915, .033                                                # dam doc hai ben; ban kinh tay vin


def choi():
    K = Khoi(58); COC, CAO = {}, {}
    # --- 4 coc
    for i, (s, y, cao) in enumerate(((-1, YC[0], 5.76), (1, YC[0], 5.20), (-1, YC[1], 5.24), (1, YC[1], 5.17))):
        nhon = s < 0 and y == YC[0]; P = khuc(K, (s * (XC + .035), y + (.0 if y > -1 else -.0), -.40), (s * (XC - .004), y, cao), RC[0], RC[1] - (.006 if nhon else 0), 12, 13, TOI, (s * .012, 0, 0), ("cat", "nhon"), .045, 5, 60 + i * 2.7, .012); COC[s, y > -1] = P; CAO[s, y > -1] = cao, RC[1] - (.006 if nhon else 0)
    def coc(s, truoc, z, r=None, them=.001):
        P = COC[s, truoc]; i = int(np.clip(np.searchsorted(P[:, 2], z), 1, len(P) - 1)); t = (z - P[i - 1, 2]) / (P[i, 2] - P[i - 1, 2]); c = P[i - 1] * (1 - t) + P[i] * t; h, r1 = CAO[s, truoc]; return Than(c, P[i] - P[i - 1], r=(r or RC[0] + (r1 - RC[0]) * (z + .4) / (h + .4)) + them)
    K.dem('coc')
    # --- dam doc hai ben (goi len khac cua coc), nam xa ngang, xa truoc khac ranh cho day thang
    for s in (-1, 1): dam(K, (s * XB, -2.19, 3.635), (s * XB, .135 if s < 0 else .105, 3.635), .135, .17, TOI, m=8, c=.024, hat=70 + s * 3, nham=.005, mon=.010, vat_dau=(.03, .05))
    def ranh(t, X, C0):
        x = X[:, 0].mean()
        if .222 < abs(x) < .302: X[:, 2] -= np.array([0, 0, 0, 0, .019, .0265, .0265, .0265, .019, 0, 0, 0])
    R_ = [.06, .30, .44, .676, .684, .762, .769, .97, 1.201, 1.208, 1.286, 1.294, 1.53, 1.67, 1.91]; XA = {}
    dam(K, (-.985, -.10, 3.785), (.985, -.10, 3.785), .12, .13, TOI, t=R_, c=.016, hat=80, nham=.002, mon=.007, ham=ranh)
    for i, (y, a, b) in enumerate(((-.60, 1.165, 1.14), (-1.10, 1.14, 1.175), (-1.60, 1.17, 1.15), (-2.10, .985, .985))): dam(K, (-a, y, 3.785), (b, y, 3.785), K.R(.10, .125), .13, TOI, m=6, c=.018, hat=82 + i * 2, nham=.0025, mon=.008, vat_dau=(.02, .03))
    K.dem('dam xa')
    # --- van san: doc theo Y, mat tren 3.90, khe nho, dau so le
    rong = np.array([.215, .20, .185, .225, .19, .21, .195, .22, .20, .205]); khe = np.array([K.R(.007, .014) for _ in range(9)]); rong *= (1.930 - khe.sum()) / rong.sum(); x = -.965; VAN = []
    for i, w in enumerate(rong): VAN.append((x + w / 2, w, -K.R(.001, .022), -2.20 + K.R(.0, .035))); x += w + (khe[i] if i < 9 else 0)
    VAN[4] = (*VAN[4][:2], -.002, -2.19); VAN[5] = (*VAN[5][:2], -.010, -2.20); VAN += [(-1.0865, .222, -.232, -1.965), (1.0865, .222, -.226, -1.97)]
    for i, (xc, w, y1, y0) in enumerate(VAN):
        day_, L = K.R(.046, .054), y1 - y0; zt = CS - .0015 - K.R(0, .003); C0 = tam_van(w, day_, .006); t = np.r_[0, .012, np.linspace(0, L, 5)[1:-1], L - .012, L]; X, S = [], []
        nut, gay = i in (2, 7), i == 8; xo_, lo = K.R(-.004, .004), K.R(-.3, .3)
        for k, a in enumerate(t):
            C = C0.copy()
            for j in range(12):
                C[j, 0] += nz(V(xc * 3, a, C0[j, 0] * 2), 2.6, 90 + i) * .0055 * (1 if abs(C0[j, 0]) > w * .3 else 0); C[j, 1] += nz(V(xc + C0[j, 0] * 2, a, 0), 2.2, 120 + i) * (.0038 if C0[j, 1] > 0 else .006)
                if 3 <= j <= 5 or 8 <= j <= 10: C[j, 1] -= max(0, nz(V(j // 6, a * 1.5, xc * 4), 3.3, 130)) * .008 * (C0[j, 1] > 0)
            if k in (0, len(t) - 1): C[:, 1] = C[:, 1] * .84; C[:, 0] *= .985
            C[:, 1] = np.minimum(C[:, 1], day_ / 2 + .0015); dy = np.zeros(12)
            if k < 2 or k >= len(t) - 2:
                e = np.array([nz(V(C0[j, 0] * 9, k > 3, i), 1.7, 140) * .016 + C0[j, 0] * lo * .10 for j in range(12)]); dau_ = k >= len(t) - 2; dy = e - (abs(e).max() if dau_ else -abs(e).max())
                if nut and dau_: dy[[1, 6]] -= .075 if k == len(t) - 1 else .05; C[[1, 6], 0] -= .002
                if gay and dau_: dy[[2, 3, 4, 5]] -= .085 if k == len(t) - 1 else .078; dy[[1, 6]] -= .03 if k == len(t) - 1 else .028
            X.append(np.c_[xc + C[:, 0] * -1, y0 + a + dy, zt - day_ / 2 + C[:, 1]]); S.append(a + dy)
        K.luoi(X, S, GO, ('dai', 'dai'), mun=(1, 0, 0))
        for y in (-.10, -.60, -1.10, -1.60, -2.10):
            if not y0 + .05 < y < y1 - .05: continue
            for q in ((-.3, .3) if (K.R(0, 1) < .12 or y == -.10) else (K.R(-.25, .25),)): chot(K, (xc + q * w, y + K.R(-.022, .022), CS - .004), (K.R(-.1, .1), K.R(-.1, .1), 1), .0085, .0055, 5, SAT)
    K.dem('van dinh')
    # --- buoc dam doc vao coc
    for s in (-1, 1):
        for tr in (True, False): buoc_x(K, coc(s, tr, 3.635), Than((s * XB, YC[0 if tr else 1], 3.635), (0, 1, 0), chu_nhat(.137, .172, .02)), (-s, 0, 0), .0135, (3, 2) if tr else (2, 2), 5, 27, dau=.6 if s < 0 else 2.5)
        day_thua(K, (s * (XC + .085), YC[0] + .05, 3.58), .34 if s < 0 else .22, (s * .6, 1, 0), .012, 6)
    K.dem('buoc dam')
    # --- giang cheo: hai ben ngoai coc, phia sau ben trong coc, chong xien truoc
    def coc_r(z): return RC[0] + (RC[1] - RC[0]) * (z + .4) / 5.5
    for s in (-1, 1):
        x0 = XC + .012 + .110; a, b = V(s * (x0 + .040), YC[0] + .10, .50), V(s * (x0 + .028), YC[1] - .09, 3.27); dam(K, a, b, .115, .062, TOI, (s, 0, .01), 10, .014, 95 + s, .0035, .008, (.05, -.04), cong=(s * .004, 0, 0))
        g = Than((a + b) / 2, b - a, r=.055); c, e, cg = V(s * (x0 + .045), YC[1] - .10, .62), V(s * (x0 + .035), YC[0] + .07, 3.18), .068; P = khuc(K, c, e, .047, .040, 10, 6, GO, (s * cg, 0, 0), ("cat", "cat"), .05, 3, 97 + s, .006)
        h = lambda z: a + (b - a) * (z - a[2]) / (b - a)[2]; q = lambda z: P[int(abs(P[:, 2] - z).argmin())]
        for A_, than, tr in ((h(.66), b - a, 1), (h(3.12), b - a, 0)): buoc_x(K, coc(s, bool(tr), A_[2]), Than(A_, than, chu_nhat(.117, .064, .012), len_=(s, 0, .01)), (s, 0, 0), .0115, (2, 1) if tr else (1, 2), 5, 38)
        for z, tr in ((.77, 0), (3.02, 1)): k = (z - c[2]) / (e - c)[2]; B_ = c + (e - c) * k + V(s * cg * math.sin(math.pi * k), 0, 0); buoc_x(K, coc(s, bool(tr), z), Than(B_, e - c, r=.047), (s, 0, 0), .0115, (2, 1), 5, 38, duoi=(.16, (0, .6 if tr else -.6, 0)) if (tr and s > 0) else None)
        zc = (a + b)[2] / 2; yg = min((abs((a + (b - a) * u)[1] - (c + (e - c) * w_)[1]) + abs((a + (b - a) * u)[2] - (c + (e - c) * w_)[2]), u, w_) for u in np.linspace(.3, .7, 41) for w_ in np.linspace(.3, .7, 41)); u, w_ = yg[1:]
        buoc_x(K, Than(a + (b - a) * u, b - a, chu_nhat(.117, .064, .012), len_=(s, 0, .01)), Than(c + (e - c) * w_ + V(s * cg * math.sin(math.pi * w_), 0, 0), e - c, r=.047), (s, 0, 0), .0115, (2, 1), 5, 38, duoi=(.24, (s * .5, .3, 0)) if s < 0 else None)
        khuc(K, (s * 1.045, -.115, 2.98), (s * .585, -.10, 3.735), .046, .042, 9, 4, TOI, (0, 0, 0), ("cat", "cat"), .05, 1, 101 + s, .004, vat_=.7)                # chong xien truoc
        buoc_x(K, coc(s, True, 3.09), Than((s * .978, -.113, 3.09), (-s * .46, .015, .755), r=.047), (-s, 0, 0), .0115, (2, 1), 5, 38, dau=.6)
    yb = YC[1] + .092 + .046; c, e = V(-1.15, yb, .55), V(1.15, yb, 3.20); khuc(K, c, e, .050, .042, 10, 7, GO, (0, .0, 0), ("cat", "cat"), .05, 4, 107, .008)
    c2, e2 = V(1.15, yb + .004, .75), V(-1.15, yb + .004, 3.05); khuc(K, c2, e2, .046, .040, 10, 7, TOI, (0, .088, 0), ("cat", "cat"), .05, 3, 109, .004)
    for a, b, t, sx in ((c, e, .03, -1), (c, e, .97, 1), (c2, e2, .03, 1), (c2, e2, .97, -1)): p = a + (b - a) * t; buoc_x(K, coc(sx, False, p[2]), Than(p, b - a, r=.048), (0, 1, 0), .0115, (2, 1), 5, 38)
    d1, d2 = e - c, e2 - c2; u = np.linalg.solve(np.array([[d1[0], -d2[0]], [d1[2], -d2[2]]]), V((c2 - c)[0], (c2 - c)[2])); buoc_x(K, Than(c + d1 * u[0], d1, r=.048), Than(c2 + d2 * u[1] + V(0, .088, 0), d2, r=.045), (0, 1, 0), .0115, (2, 1), 5, 38, duoi=(.2, (.3, 1, 0)))
    K.dem('giang')
    # --- lan can: coc con, tay vin, thanh giua
    r, rd = RL, .0092; xr = XC - .004 - .088 - r + .002; yt, ys = YC[0] - .088 - r + .004, YC[1] + .088 + r - .004; CON = {}
    def con(ten, x, y, z0, z1, rr=.036, hat=0): CON[ten] = Than((x, y, 0), (0, 0, 1), r=rr + .002); khuc(K, (x, y, z0), (x, y, z1), rr, rr * .92, 9, 5, GO, (0, 0, 0), ("cat", "cat"), .05, 1, hat, .004)
    for s in (-1, 1): con(("cong", s), s * .567, yt + r + .034, 3.67, 4.985 if s < 0 else 4.965, .035, 111 + s); con(("ben", s), s * (xr + r + .034), -1.10, 3.70, 4.95, .035, 115 + s)
    con("sau", .06, ys - r - .034, 3.70, 4.99, .036, 118)
    def tai(t, z): return Than(t.c + t.d * (z - t.c[2]) / t.d[2], t.d, t.q[:0] if 0 else None, r=np.linalg.norm(t.q[0] - t.c) * .966) if isinstance(t, Than) else t
    def tay(a, b, noi, n, so=(2, 1), rr=RL, hat=0, dau=("cat", "cat"), cong=(0, 0, 0), m=5):
        """Mot thanh lan can + cac vong buoc vao than noi = [(Than, ti le doc thanh, dau day thua)]."""
        a, b = V(*a), V(*b); khuc(K, a, b, rr, rr * .92, 8, m, GO, cong, dau, .05, 2, hat, .007)
        for t, k, du in noi: p = a + (b - a) * k + V(*cong) * math.sin(math.pi * k); buoc_x(K, tai(t, p[2]), Than(p, b - a, r=rr + .002), n, rd, so, 5, 38, duoi=(du, (b - a) * (.4 if k < .5 else -.4) + V(*n) * .6) if du else None, dau=1.2)
    C4 = lambda s, tr, z: coc(s, tr, z)
    zt, zg = 4.862, 4.395; le = lambda a, b, y: (y - a) / (b - a)
    for s in (-1,):
        a, b = -.005, -2.215; tay((s * xr, a, zt), (s * xr, b, zt - .01), [(C4(s, True, zt), le(a, b, YC[0]), 0), (CON["ben", s], le(a, b, -1.10), .2), (C4(s, False, zt), le(a, b, YC[1]), 0)], (-s, 0, 0), hat=121, cong=(0, 0, -.018))
        a, b = -.02, -2.20; tay((s * xr, a, zg + .03), (s * xr, b, zg - .03), [(C4(s, True, zg), le(a, b, YC[0]), .14), (CON["ben", s], le(a, b, -1.10), 0), (C4(s, False, zg), le(a, b, YC[1]), 0)], (-s, 0, 0), (1, 1), hat=124, rr=.030, cong=(0, 0, .012))
    # ben phai: tay vin tren gay, nua sau con treo mot dau tren coc, dau gay tho ra ngoai san
    s = 1; a, b = .0, -1.33; tay((s * xr, a, zt), (s * xr, b, zt - .055), [(C4(s, True, zt), le(a, b, YC[0]), .17), (CON["ben", s], le(a, b, -1.10), 0)], (-s, 0, 0), hat=127, dau=("cat", "gay"), m=5)
    a, b = -.01, -2.21; tay((s * xr, a, zg), (s * xr, b, zg + .02), [(C4(s, True, zg), le(a, b, YC[0]), 0), (CON["ben", s], le(a, b, -1.10), 0), (C4(s, False, zg), le(a, b, YC[1]), 0)], (-s, 0, 0), (1, 1), hat=130, rr=.031, cong=(0, 0, -.02))
    p0, p1 = V(1.212, -2.18, 4.91), V(1.262, -1.46, 4.01); khuc(K, p0, p1, .032, .031, 9, 6, GO, (0, 0, 0), ("cat", "gay"), .05, 1, 133, .004); p = p0 + (p1 - p0) * .14; buoc_x(K, coc(1, False, p[2]), Than(p, p1 - p0, r=.034), (1, 0, 0), rd, (2, 1), 5, 38, duoi=(.30, (.6, .4, 0)), dau=1.2)
    # sau
    a, b = -1.20, 1.215; tay((a, ys, zt + .066), (b, ys, zt + .058), [(C4(-1, False, zt + .066), le(a, b, -XC), 0), (CON["sau"], le(a, b, .06), .16), (C4(1, False, zt + .06), le(a, b, XC), 0)], (0, 1, 0), hat=136, cong=(0, 0, -.012)); tay((a + .02, ys, zg + .066), (b, ys, zg + .09), [(C4(-1, False, zg + .066), le(a, b, -XC), .12), (CON["sau"], le(a, b, .06), 0), (C4(1, False, zg + .09), le(a, b, XC), 0)], (0, 1, 0), (1, 1), hat=139, rr=.030)
    # truoc: hai doan ngan, chua cua |x| < 0.50
    for s in (-1, 1):
        for z, rr, du in ((zt + .064, .031, .12 if s > 0 else 0), (zg + .066, .029, 0 if s > 0 else .16)): a, b = s * .508, s * 1.20; tay((a, yt, z), (b, yt, z + .012), [(CON["cong", s], le(a, b, s * .567), 0), (C4(s, True, z), le(a, b, s * XC), du)], (0, -1, 0), (2, 1) if z > 4.6 else (1, 1), hat=142 + s + z, rr=rr, m=3)
        buoc_x(K, CON['cong', s], Than((s * .567, -.10, 3.785), (1, 0, 0), chu_nhat(.122, .132, .016), len_=(0, 0, 1)), (0, 1, 0), .0095, (1, 2), 5, 36, tam=(s * .567, yt + r + .034 + .036, 3.785), dau=-1.5)          # coc cua buoc vao xa truoc
    K.dem('lan can')
    # --- day quan dau coc nhu coc dau cau
    for s, tr, z, so in ((-1, True, 5.47, 4.3), (1, True, 4.965 - .28, 0), (-1, True, 1.62, 3.3), (1, True, 1.95, 4.2), (-1, False, 2.2, 0)):
        if so: quan(K, coc(s, tr, z), 0, so, .0135, 5, 33, pha=s)
    day_thua(K, (-XC - .07, YC[0] + .06, 1.60), .30, (-.6, 1, 0), .012, 6)
    K.dem('quan coc'); den(K); K.dem('den'); cuon_day(K, coc(1, True, 4.20)); K.dem('cuon day'); return K.vat("SM_ChoiCanh", COL)


DEN = V(-1.085, .44, 0)            # cho treo den


def den(K):
    """Can treo + den long sat cu o coc truoc ben trai."""
    a, b = V(-1.084, -.30, 5.27), V(-1.080, .50, 5.43); khuc(K, a, b, .036, .030, 9, 6, TOI, (0, 0, .01), ("cat", "cat"), .05, 1, 151, .004); n = V(1, 0, 0); ax = -1.073 + .075 + .030
    c = V(-1.082, -.055, 4.98), V(-1.080, .24, 5.365); khuc(K, *c, .024, .022, 8, 4, TOI, (0, 0, 0), ("cat", "cat"), .04, 0, 153, .002, vat_=.8)
    buoc_x(K, Than((-1.078, YC[0], 5.30), (0, 0, 1), r=.090), Than((-1.078, YC[0], 5.305), b - a, r=.037), (1, 0, 0), .011, (2, 2), 5, 38, duoi=(.18, (.5, -.8, 0)))
    x, y = DEN[:2]; z = 5.085
    def lam(C, R, H, u=2., nap=(1, 1)):
        if H[0] > H[-1]: R, H = R[::-1], H[::-1]
        K.luoi([V(x, y, h) + np.c_[C * r_, np.zeros(len(C))] for r_, h in zip(R, H)], [[h] * len(C) for h in np.cumsum(np.r_[0, np.hypot(np.diff(R), np.diff(H))])], SAT, nap, None, u)
    def vong_sat(c, R, r, n1, n2, truc, k=1., pha=0.):
        T = don(truc); A = don(np.cross(T, V(.2, .3, .9) if abs(T[2]) < .8 else V(1, 0, 0))); B = np.cross(T, A); X = []
        for i in range(n1): g = pha + i * 2 * np.pi / n1; d = A * math.cos(g) + B * math.sin(g) * k; e = don(A * math.cos(g) + B * math.sin(g)); X.append([c + d * R + (e * math.cos(h) - T * math.sin(h)) * r for h in (np.arange(n2) + .5) * 2 * np.pi / n2])
        X = np.array(X); b0 = len(K.v); K.v += [tuple(p) for p in X.reshape(-1, 3)]; us, l = 2., 2 * np.pi * R / n1
        for i in range(n1):
            for j in range(n2): p, q = (i + 1) % n1, (j + 1) % n2; K.f.append((b0 + i * n2 + j, b0 + p * n2 + j, b0 + p * n2 + q, b0 + i * n2 + q)[::-1]); K.m.append(SAT); w = 2 * np.pi * r / n2; K.uv += [(i * l * us, j * w * us), ((i + 1) * l * us, j * w * us), ((i + 1) * l * us, (j + 1) * w * us), (i * l * us, (j + 1) * w * us)][::-1]
    zc = 5.432 - .012; vong_sat(V(x, y, zc - .005), .047, .0055, 12, 5, (.0, 1, .0))                        # vong qua can go
    for i in range(3): vong_sat(V(x, y, zc - .075 - i * .046), .020, .0048, 8, 4, ((1, 0, 0), (0, 1, 0), (1, 0, 0))[i], 1.45)
    z = zc - .075 - 2 * .046 - .034; vong_sat(V(x, y, z - .012), .024, .0055, 10, 4, (0, 1, 0)); h6 = tron(6, 1, .2)
    lam(h6, (.014, .030, .034, .088, .128, .122), (z - .020, z - .034, z - .060, z - .092, z - .135, z - .142)); z -= .142
    for i in range(6):
        g = .2 + i * math.pi / 3; p = V(x + .101 * math.cos(g), y + .101 * math.sin(g), 0); q = V(x + .090 * math.cos(g), y + .090 * math.sin(g), 0); L = .235 if i != 2 else .15          # mot nan gay
        D = tron(4, .0085, g); K.luoi([q + V(0, 0, z - L) + np.c_[D, np.zeros(4)], p + V(0, 0, z + .004) + np.c_[D, np.zeros(4)]], [[0] * 4, [L] * 4], SAT, (1, 1))
    vong_sat(V(x, y, z - .092), .100, .0085, 6, 4, (0, 0, 1), 1., .2 - math.pi / 2)
    lam(h6, (.086, .106, .108, .094, .050, .018, .006), (z - .228, z - .231, z - .246, z - .262, z - .274, z - .292, z - .304)); lam(tron(7, 1), (.027, .030, .027, .006), (z - .229, z - .20, z - .160, z - .152)); DEN[2] = z - .15


def cuon_day(K, T):
    """Cuon day thung vat tren chot o coc truoc ben phai."""
    o = T.c; r = .0105; h = V(.50, .87, 0) / np.linalg.norm((.50, .87)); ng = V(-h[1], h[0], 0); p = o + h * .085 + V(0, 0, .16); khuc(K, p - h * .05 - V(0, 0, .01), p + h * .11 + V(0, 0, .028), .016, .014, 7, 3, GO, dau=("cat", "cat"), hat=161, gho=.02, vat_=.1); W = []; so = 4
    for i in range(so * 12 + 1):
        t = i / 12; g = t * 2 * np.pi; a, b = .088 + .007 * math.sin(t * 2.1), .172 + .012 * math.sin(t * 1.7 + 1); d = .024 + .021 * (t - .2 * math.sin(g)) * .9; zc = .010 - b; W.append(p + h * (d + .012 * math.cos(g)) + ng * (a * math.sin(g) * (1 - .25 * math.cos(g))) + V(0, 0, zc + b * math.cos(g) + .016 + .0))
    day(K, nan(W, 2), r, 5, .0055); q = p + h * .066 + V(0, 0, -.085); A = Than(q, (0, 0, 1), sec=chu_nhat(.16, .088, .03), len_=h); A.q = q + ng * chu_nhat(.172, .1, .03)[:, :1] + h * chu_nhat(.172, .1, .03)[:, 1:]; quan(K, A, 0, 2.3, .0095, 5, pha=1); day_thua(K, q + h * .052 + ng * .03, .30, h, .0100, 5)


def va_cham():
    H = [((-1.20, -2.20, 3.70), (1.20, 0, 3.90))]; w = .115
    H += [((s * (XC + .012) - w, y - w, -.40), (s * (XC + .012) + w, y + w, 4.90)) for s in (-1, 1) for y in YC]
    t = .035; x = XC - .004 - .088 - RL; H += [((s * (x - t), -2.20, 3.90), (s * (x + t + .03), 0, 4.90)) for s in (-1, 1)]; y = YC[1] + .088 + RL; H.append(((-1.20, y - t - .03, 3.90), (1.20, y + t, 4.90)))
    y = YC[0] - .088 - RL; H += [((s * .51, y - t, 3.90), (s * 1.20, y + t + .04, 4.90)) for s in (-1, 1)]
    return [hop("UBX_SM_ChoiCanh_%02d" % i, a, b, VC) for i, (a, b) in enumerate(H)]


# ================================================================== XUAT, LAP, KIEM
def xuat(ten, vats):
    for o in SC.objects: o.select_set(False)
    for o in vats: o.hide_set(False); o.data.transform(Matrix.Scale(100, 4)); o.select_set(True)
    bpy.context.view_layer.objects.active = vats[0]; SC.unit_settings.scale_length = .01
    bpy.ops.export_scene.fbx(filepath=os.path.join(HERE, "fbx", ten + ".fbx"), use_selection=True, object_types={"MESH"}, mesh_smooth_type="SMOOTH_GROUP", add_leaf_bones=False, bake_anim=False, path_mode="STRIP")
    SC.unit_settings.scale_length = 1
    for o in vats: o.data.transform(Matrix.Scale(.01, 4)); o.select_set(False)


if __name__ == "__main__":
    from mathutils import Matrix
    os.makedirs(os.path.join(HERE, "fbx"), exist_ok=True)
    O = {"A": doan("A", 11, "XcxX"), "B": doan("B", 17, "cXXx"), "C": doan("C", 23, "xXCx"), "chan": chan(), "dinh": dinh()}; choi_ = choi(); H = va_cham(); J = {}
    for o in [*O.values(), choi_]: J[o.name] = dict(soat(o), vat_lieu=[m.name for m in o.data.materials]); xuat(o.name, [o] + (H if o is choi_ else []))
    # lap: doan k o z = 0.15 + 0.60 k
    for k, t in enumerate("ABCACB"):
        o = O[t] if k < 3 else O[t].copy(); o.location = (0, YT, .15 + BUOC * k)
        if k >= 3: o.name = "Lap_%d_%s" % (k, t); COL.objects.link(o)
    O["chan"].location = (0, YT, .15); O["dinh"].location = (0, YT, .15 + 6 * BUOC); bpy.context.view_layer.update()
    # --- so do sau khi lap
    thang = [o for o in COL.objects if o is not choi_]; W = [np.array(o.matrix_world) for o in thang]; D = {o.name: diem_canh(o) + M[:3, 3] for o, M in zip(thang, W)}; bac_z = []
    for o in thang:
        if "Doan" not in o.name and "Lap" not in o.name: continue
        X = np.array([v.co for v in o.data.vertices])
        for z in (.15, .45): q = X[(abs(X[:, 0]) < .201) & (abs(X[:, 2] - z) < .03)]; r = np.hypot(q[:, 1], q[:, 2] - z); bac_z.append((round(float(q[:, 2].min() + q[:, 2].max()) / 2 + o.location.z, 4), round(float(r.min()), 4), round(float(r.max()), 4)))
    J["bac (cao do truc, ban kinh nho nhat, lon nhat o |x|<=0.2)"] = sorted(bac_z); P = diem_canh(choi_); T = np.concatenate(list(D.values())); g = [d for n, d in D.items() if "Doan" in n or "Lap" in n]
    G = np.concatenate(g); J["thang: |x| nho nhat cua vat khong phai bac"] = float(abs(G[abs(((G[:, 2] - .30 + .15) % .30) - .15) > .0225][:, 0]).min()); J["thang: y lon nhat so voi truc bac"] = float(G[:, 1].max() - YT); J["thang: y lon nhat trong |x|<0.2"] = float(G[abs(G[:, 0]) < .2][:, 1].max() - YT)
    q = D["SM_Thang_Dinh"] - W[[o.name for o in thang].index("SM_Thang_Dinh")][:3, 3]; J["dinh: |x| nho nhat, z lon nhat"] = [float(abs(q[:, 0]).min()), float(q[:, 2].max())]
    v = np.array([p.co for p in choi_.data.vertices]); f = [p for p in choi_.data.polygons if p.normal.z > .9 and abs(p.center.z - CS) < .02 and choi_.data.materials[p.material_index].name == "Go"]; z = np.array([v[i, 2] for p in f for i in p.vertices]); J["san: z nho nhat, tb, lon nhat (mat van)"] = [round(float(x), 4) for x in (z.min(), z.mean(), z.max())]
    a = abs(P[:, 0]); J["choi: y lon nhat o |x|<0.45"] = float(P[a < .45][:, 1].max()); J["choi: |x| nho nhat o mat truoc (y>-0.35, duoi san 3.55)"] = float(a[(P[:, 1] > -.35) & (P[:, 2] < 3.55)].min()); J["cua tren san: |x| nho nhat (z>3.93, y>-0.35)"] = float(a[(P[:, 1] > -.35) & (P[:, 2] > 3.93)].min())
    J["den: tam than den"] = DEN.round(3).tolist(); J["khung bao choi"] = [P.min(0).round(3).tolist(), P.max(0).round(3).tolist()]
    json.dump(J, open(os.path.join(HERE, "so_lieu.json"), "w"), indent=1, ensure_ascii=False); print(json.dumps(J, indent=1, ensure_ascii=False)); bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "thang_choi.blend")); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile()
