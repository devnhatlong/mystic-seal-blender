"""Vai va vay giap cua Khai Hoang: ao choang do rach tat sang ben trai boss, khan quang hai nep om co, kho do giua chan, vay dai da op dong.
Chay:  python chay.py bo_phan/choang.py  [--vai: chi phan vai] [--vay: chi phan vay] [--anh: chup] [--tho: tranh nho, mo phong tho]
Ao choang: be mat nen AO + nep gap ve tay NEP + vien gau ve tay GAU theo ref/rear.png va GAU_BEN theo ref/side.png (RachAo: phan lung cat tren hinh chieu sau, tam ben suon trai cat tren hinh chieu ngang); canh cung chui qua khe hep KHE roi vai phu len no (gac_cung), tranh rieng tex/choang 4096 x 2048. Khan, mat trong ao, kho do dung chung tranh tex/choang_phu 2048.
Kho do duoc MO PHONG (mo_vai: vai rong hon khung nen tu gap nep, treo trong luc). Mau, nep nho va phap tuyen ve thang vao tranh (khong can nuong); chi vay da va bua duoc nuong (tex/vay)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from long_vai import *
from long_vai import _noi, _ts
import kim_loai as kl
from kim_loai import mon, luoi, bien, vanh, dinh, khac, bon_la, bua, dong, Khoi
THO, CHI_VAI, CHI_VAY, CHUP = ("--" + k in sys.argv for k in ("tho", "vai", "vay", "anh"))


# ================================================================== 1. rach: vai phang la hinh thang (rong W0 tren, W1 duoi, cao H met), moi vet can la mot hinh bau duc
class Rach:
    """D(x, y) > 0: con vai (khoang cach met toi mep gan nhat). x tinh tu truc giua, y tu mep tren xuong."""
    def __init__(s, W0, W1, H, seed=1): s.W0, s.W1, s.H, s.c, s.r = W0, W1, H, [], np.random.default_rng(seed)
    def rong(s, y): return s.W0 + (s.W1 - s.W0) * np.clip(y / s.H, 0, 1.3)
    def can(s, x, y, a, b, xoay=0.): s.c.append((x, y, a, b, xoay))

    def gau(s, mui):
        """mui: danh sach (u, cao, sau): dau nhon tai u, cach day `cao` met; giua no va dau nhon ke tiep la khe tron an sau `sau` met."""
        for (u0, c0, d), (u1, c1, _) in zip(mui, mui[1:]):
            x0, x1 = ((u - .5) * s.W1 for u in (u0, u1)); g = np.arctan2(c0 - c1, x1 - x0) * .8; s.can((x0 + x1) / 2, s.H + .02 - (c0 + c1) / 2, np.hypot(x1 - x0, c1 - c0) / 2 * 1.02, d - (c0 + c1) / 2 + .02, g)

    def D(s, x, y, mep=True):
        d = np.minimum(np.minimum(s.rong(y) / 2 - np.abs(x), s.H - y), .6) if mep else np.full(np.shape(x), .6)
        for cx, cy, a, b, g in s.c:
            m = max(a, b) * 1.7 + .05; k = (np.abs(x - cx) < m) & (np.abs(y - cy) < m)
            if not k.any(): continue
            X, Y = x[k] - cx, y[k] - cy; c_, s_ = np.cos(g), np.sin(g); X, Y = X * c_ + Y * s_, -X * s_ + Y * c_; q = np.hypot(X / a, Y / b) + 1e-6; d[k] = np.minimum(d[k], (q - 1) * q / (np.hypot(X / a ** 2, Y / b ** 2) + 1e-6))
        return d

    def gam(s, n, r, dai=1.7, vung=(0., 1.)):
        """Gam them n vet nho ban kinh r = (nho, lon) met doc bien hien co -> cac mau nhon kieu canh doi, khong cat dut luoi vai. vung: khoang y / H."""
        yy, xx = np.mgrid[0:480, 0:640]; x, y = ((xx + .5) / 640 - .5) * max(s.W0, s.W1), (yy + .5) / 480 * s.H; d = s.D(x, y); q = np.argwhere((np.abs(d) < s.H / 400) & (y > .05 * s.H) & (y / s.H > vung[0]) & (y / s.H < vung[1]) & (np.abs(x) < s.rong(y) / 2 + .01)); t = np.arange(12) * np.pi / 6
        for i in s.r.permutation(len(q)):
            if n <= 0: break
            a = r[0] + (r[1] - r[0]) * s.r.random() ** 2; b = a * s.r.uniform(.8, dai); x0, y0 = x[tuple(q[i])], y[tuple(q[i])]
            if s.D(x0 + np.cos(t) * a * 2.4, y0 + np.sin(t) * a * 2.4).max() > a * 1.55: s.can(x0, y0, a, b, s.r.uniform(-.5, .5)); n -= 1

    def thung(s, u, v, a, b, g=0.):
        x, y = (u - .5) * s.rong(v * s.H), v * s.H; s.can(x, y, a, b, g)
        for _ in range(3): t = s.r.uniform(0, 6.28); s.can(x + np.cos(t) * a * .8, y + np.sin(t) * b * .8, a * s.r.uniform(.25, .55), b * s.r.uniform(.25, .6), s.r.uniform(-.6, .6))


# ================================================================== 2. mo phong vai
def _muot(n, r):
    """Ma tran lam mo Gauss (n, n), ban kinh r o."""
    i = np.arange(n); K = np.exp(-.5 * ((i[:, None] - i[None]) / r) ** 2); return K / K.sum(1, keepdims=True)


def _phong(P, m, n):
    a, c = np.linspace(0, P.shape[0] - 1, m), np.linspace(0, P.shape[1] - 1, n); i, j = np.minimum(a.astype(int), P.shape[0] - 2), np.minimum(c.astype(int), P.shape[1] - 2); s, t = (a - i)[:, None, None], (c - j)[None, :, None]
    return (P[i][:, j] * (1 - t) + P[i][:, j + 1] * t) * (1 - s) + (P[i + 1][:, j] * (1 - t) + P[i + 1][:, j + 1] * t) * s


def mo_vai(cot, m, n, day, mam, chung=None, rach=None, gio=(.00015, .00012, -.0011), rung=.0, tranh=None, giu=(.085, .075), seed=3, buoc=(160, 90, 40), lap=24, huong=(0, 1, 0)):
    """Mo phong vai (rang buoc vi tri tren luoi m x n, khong ngau nhien). cot: duong dan tu mep tren xuong gau, xep ngang; day(u, v): vai rong hon duong dan bao nhieu lan (tu gap nep); mam(u, v): do nho ban dau (met) moi nep; chung(u, v): vai dai hon theo chieu doc;
    dang lon bam duong dan, nep tu hinh thanh. rach: Rach, cho vai dut that o khe gau. rung: gio giat o gau. tranh(P) -> P day ra khoi than. Tra ve P (m, n, 3), G."""
    X = np.stack([deu(c, 60) for c in cot], 1); X = np.stack([deu(r, 80) for r in X]); lay = lambda m, n: np.stack([deu(r, n) for r in np.stack([deu(X[:, j], m) for j in range(80)], 1)]); P = None
    for b, (mm, nn) in enumerate(((m // 4 + 1, n // 4 + 1), (m // 2 + 1, n // 2 + 1), (m, n))):
        G = lay(mm, nn); v, u = np.meshgrid(np.linspace(0, 1, mm), np.linspace(0, 1, nn), indexing="ij"); N = nm(np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0))); N = N * np.sign(N[mm // 2, nn // 2] @ np.asarray(huong, float))
        hw = np.linalg.norm(np.diff(G, axis=1), axis=2) * day(u, v)[:, 1:]; hd = np.linalg.norm(np.diff(G, axis=0), axis=2) * (1 if chung is None else chung(u, v)[1:]); P = G + N * mam(u, v)[..., None] if P is None else _phong(P, mm, nn)
        Kv, Ku = _muot(mm, giu[0] * mm), _muot(nn, giu[1] * nn); lo = lambda A: np.einsum("ij,jkd->ikd", Kv, np.einsum("jk,ikd->ijd", Ku, A, optimize=True), optimize=True); LG = lo(G); P0 = P[:1].copy(); O = P.copy(); cheo = np.sqrt((.5 * (hw[1:] + hw[:-1])) ** 2 + (.5 * (hd[:, 1:] + hd[:, :-1])) ** 2)
        song = np.ones((mm, nn)) if rach is None else np.where(rach.D((u - .5) * rach.rong(v * rach.H), v * rach.H, False) > -1.3 * hd.mean(), 1., .10); kw, kd, kc1, kc2 = (np.minimum(a, c)[..., None] for a, c in ((song[:, 1:], song[:, :-1]), (song[1:], song[:-1]), (song[1:, 1:], song[:-1, :-1]), (song[1:, :-1], song[:-1, 1:])))
        q = lambda a, b_, s: perlin(np.stack([u * a, v * b_, np.full_like(u, seed * 3.7 + s)], -1), seed); g0 = (np.array(gio) + N * (rung * ss(.62, 1., v) * (q(9, 4, 1.7) + .6 * q(21, 7, 4.1)))[..., None]) * (60 / mm) * ss(0, .1, v)[..., None]

        def noi(A, B, L, k, chi_dai=False):
            d = B - A; l = np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9; e = (l - L[..., None]) / l * .5 * k
            if chi_dai: e = np.minimum(e, 0)
            d *= e; A += d; B -= d
        for t in range(buoc[b]):
            V = (P - O) * .92; O = P.copy(); P = P + V + g0
            for _ in range(lap):
                for s in (0, 1): noi(P[:, s:-1:2], P[:, s + 1::2], hw[:, s::2], .9 * kw[:, s::2])
                for s in (0, 1): noi(P[s:-1:2], P[s + 1::2], hd[s::2], .9 * kd[s::2])
                for s in (0, 1): noi(P[s:-1:2, :-1], P[s + 1::2, 1:], cheo[s::2], .25 * kc1[s::2]); noi(P[s:-1:2, 1:], P[s + 1::2, :-1], cheo[s::2], .25 * kc2[s::2])
                for g, k in ((2, .35), (4, .22)):          # chong gap gay
                    for s in range(g):
                        for s2 in (0, 1): i0 = s + s2 * g; noi(P[:, i0:-g:2 * g], P[:, i0 + g::2 * g], hw[:, i0:nn - g:2 * g] * g * .93, k, True); noi(P[i0:-g:2 * g], P[i0 + g::2 * g], hd[i0:mm - g:2 * g] * g * .97, k, True)
                P[:1] = P0
            P += (LG - lo(P)) * .5
            if tranh: P = tranh(P)
            P[:1] = P0
    return P, G


# ================================================================== 3. ao choang: be mat nen (cot tu mep phai boss sang mep trai, mep lat ra truoc) + nep gap ve tay theo ref/rear.png
AO = [((-.47, .02, 2.52), (-.55, .20, 2.05), (-.60, .285, 1.73), (-.63, .36, 1.48), (-.61, .45, 1.20), (-.54, .53, .92), (-.47, .60, .40)),
      ((-.43, .14, 2.555), (-.52, .335, 2.10), (-.570, .42, 1.75), (-.585, .54, 1.47), (-.55, .66, 1.15), (-.49, .76, .85), (-.41, .86, .30)),
      ((-.30, .20, 2.51), (-.36, .365, 2.14), (-.385, .45, 1.80), (-.385, .62, 1.50), (-.35, .77, 1.17), (-.29, .90, .82), (-.21, .99, .28)),
      ((-.12, .245, 2.47), (-.14, .395, 2.10), (-.13, .475, 1.79), (-.12, .69, 1.50), (-.08, .86, 1.17), (-.03, .99, .80), (.03, 1.10, .20)),
      ((.06, .25, 2.465), (.08, .395, 2.10), (.10, .495, 1.79), (.13, .72, 1.50), (.17, .92, 1.17), (.23, 1.07, .80), (.29, 1.20, .16)),
      ((.22, .22, 2.495), (.26, .37, 2.10), (.31, .465, 1.80), (.37, .69, 1.50), (.44, .92, 1.19), (.51, 1.11, .84), (.56, 1.27, .26)),
      ((.34, .18, 2.53), (.42, .355, 2.10), (.485, .475, 1.82), (.575, .70, 1.52), (.70, .98, 1.21), (.82, 1.22, .90), (.92, 1.35, .42)),
      ((.43, .13, 2.555), (.545, .335, 2.08), (.625, .492, 1.82), (.73, .69, 1.54), (.91, 1.02, 1.24), (1.08, 1.27, .92), (1.16, 1.40, .30)),
      ((.46, .07, 2.54), (.595, .300, 2.05), (.695, .515, 1.78), (.82, .67, 1.52), (1.05, 1.00, 1.25), (1.29, 1.31, .95), (1.43, 1.46, .28)),
      ((.485, .03, 2.515), (.615, .275, 2.03), (.718, .490, 1.74), (.855, .61, 1.47), (1.09, .92, 1.20), (1.29, 1.21, 1.07), (1.41, 1.43, .94), (1.50, 1.60, .77)),
      ((.478, .015, 2.50), (.610, .250, 2.02), (.710, .435, 1.71), (.825, .52, 1.46), (1.02, .755, 1.16), (1.175, 1.01, .90), (1.305, 1.26, .62), (1.400, 1.42, .28)),
      ((.465, .0, 2.48), (.545, .100, 2.21), (.600, .220, 2.01), (.655, .312, 1.85), (.698, .388, 1.69), (.770, .405, 1.46), (.86, .50, 1.22), (.965, .655, 1.00), (1.03, .74, .76), (1.07, .80, .55), (1.12, .95, .26))]          # ba cot cuoi = tam ben suon trai: song ngoai (dau tren), giua (mui dai), mep truoc; (y, z) theo ref/side.png
NEP = [      # nep gap ve tay theo ref/rear.png: + song, - ranh. (be rong, [(x, z, cao met)]), toa do nhin tu sau
    (.058, [(.47, 2.50, .004), (.51, 2.25, .012), (.585, 1.95, .020), (.67, 1.65, .032), (.84, 1.36, .046), (1.07, 1.14, .050), (1.30, .98, .036), (1.46, .80, .02)]),
    (.042, [(.44, 2.50, -.004), (.50, 2.20, -.014), (.57, 1.90, -.026), (.615, 1.62, -.042), (.735, 1.36, -.060), (.92, 1.12, -.070), (1.08, .90, -.062), (1.17, .60, -.04), (1.20, .3, -.03)]),
    (.062, [(.98, 1.14, .0), (1.20, .91, .046), (1.32, .74, .050), (1.42, .45, .03)]),
    (.082, [(.47, 2.45, .003), (.52, 2.15, .012), (.555, 1.80, .024), (.605, 1.50, .044), (.71, 1.25, .062), (.85, 1.02, .070), (.95, .78, .062), (1.03, .50, .05), (1.06, .2, .04)]),
    (.046, [(.42, 2.45, -.003), (.46, 2.20, -.014), (.49, 1.80, -.028), (.515, 1.50, -.052), (.57, 1.20, -.070), (.66, .98, -.066), (.75, .74, -.05), (.80, .3, -.04)]),
    (.052, [(.38, 2.45, .003), (.42, 2.20, .012), (.435, 1.80, .024), (.445, 1.50, .044), (.485, 1.20, .056), (.535, .92, .062), (.565, .65, .05), (.56, .2, .04)]),
    (.044, [(.375, 1.90, -.010), (.385, 1.45, -.028), (.405, 1.15, -.044), (.45, .90, -.044), (.475, .65, -.036), (.48, .2, -.03)]),
    (.032, [(.34, 1.80, -.008), (.28, 1.715, -.024), (.19, 1.680, -.030), (.03, 1.745, -.026), (-.11, 1.87, -.008)]),          # nep vong ru tu nut buoc cung (x .35) len vai phai: day vong lech ve phia nut, canh phai keo dai cheo len
    (.036, [(.36, 1.76, .008), (.31, 1.630, .030), (.22, 1.570, .036), (.05, 1.640, .032), (-.10, 1.77, .022), (-.21, 1.93, .004)]),
    (.044, [(.375, 1.66, -.014), (.325, 1.520, -.042), (.235, 1.450, -.054), (.07, 1.520, -.048), (-.09, 1.65, -.034), (-.22, 1.84, -.008)]),
    (.056, [(.385, 1.50, .008), (.33, 1.360, .036), (.24, 1.310, .046), (.06, 1.415, .044), (-.09, 1.58, .032), (-.19, 1.78, .010)]),
    (.050, [(.27, 1.12, -.002), (.17, 1.165, -.026), (.03, 1.30, -.042), (-.10, 1.50, -.028)]),
    (.068, [(-.15, 2.35, .003), (-.17, 2.05, .012), (-.19, 1.66, .032), (-.125, 1.38, .054), (.0, 1.14, .066), (.13, .92, .068), (.23, .68, .062), (.29, .40, .05), (.31, .1, .05)]),
    (.055, [(.27, 1.03, .0), (.38, .84, -.024), (.40, .62, -.036), (.39, .2, -.04)]),
    (.042, [(-.215, 2.35, -.003), (-.235, 2.05, -.014), (-.245, 1.58, -.038), (-.18, 1.28, -.066), (-.085, 1.02, -.074), (.0, .78, -.064), (.06, .52, -.05), (.10, .1, -.04)]),
    (.062, [(-.27, 2.35, .003), (-.285, 2.05, .014), (-.300, 1.65, .036), (-.25, 1.30, .056), (-.18, 1.0, .062), (-.11, .72, .058), (-.03, .40, .045), (.0, .1, .04)]),
    (.030, [(-.34, 2.35, -.003), (-.355, 2.05, -.014), (-.375, 1.60, -.030), (-.35, 1.25, -.042), (-.305, .95, -.046), (-.24, .66, -.044), (-.15, .1, -.04)]),
    (.048, [(-.385, 2.35, .003), (-.415, 2.05, .014), (-.425, 1.60, .028), (-.405, 1.20, .038), (-.365, .90, .042), (-.30, .55, .045), (-.27, .1, .04)]),
    (.032, [(-.44, 2.35, -.003), (-.475, 2.05, -.012), (-.485, 1.50, -.032), (-.46, 1.10, -.040), (-.415, .75, -.034), (-.36, .1, -.03)]),
    (.045, [(-.50, 2.30, .004), (-.54, 1.95, .012), (-.56, 1.50, .028), (-.52, 1.05, .034), (-.45, .65, .036), (-.42, .1, .03)])]
GAU = [(1.46, .835), (1.41, .915), (1.36, .945), (1.30, .955), (1.265, .965), (1.285, .91), (1.32, .845), (1.37, .775), (1.40, .735), (1.385, .705), (1.41, .65), (1.435, .59), (1.445, .535), (1.425, .53), (1.42, .45), (1.415, .375),          # luoi ngoai cung: mui tren (1.46, .84), mui dai (1.415, .375)
       (1.385, .43), (1.35, .485), (1.318, .515), (1.29, .60), (1.272, .555), (1.268, .64), (1.26, .70), (1.225, .745), (1.20, .75), (1.19, .70), (1.175, .635), (1.155, .665), (1.145, .71), (1.115, .725), (1.08, .70), (1.055, .65), (1.05, .58), (1.085, .535), (1.045, .525), (1.045, .47), (1.085, .40),
       (1.02, .455), (.975, .515), (.955, .565), (.915, .515), (.915, .575), (.88, .60), (.835, .635), (.795, .685), (.755, .70), (.715, .685), (.69, .635), (.67, .67), (.64, .70), (.61, .70), (.595, .67), (.595, .60), (.575, .53), (.55, .545), (.535, .48), (.50, .435), (.455, .385),
       (.43, .45), (.395, .505), (.335, .525), (.335, .46), (.35, .40), (.375, .325), (.32, .375), (.27, .41), (.225, .455), (.225, .39), (.245, .32), (.275, .245), (.215, .30), (.165, .345), (.115, .34), (.085, .395), (.03, .435), (-.03, .455), (-.035, .39), (-.025, .315), (-.085, .385), (-.13, .455), (-.18, .50), (-.24, .515), (-.295, .52),
       (-.305, .465), (-.28, .40), (-.325, .445), (-.36, .425), (-.385, .50), (-.412, .575), (-.440, .49), (-.470, .60), (-.54, .72), (-.64, .88), (-1.2, 1.0), (-1.2, 3.), (2., 3.), (2., 1.3), (1.40, 1.12), (1.385, 1.0)]
GAU_GOC = [(1.560, .815), (1.490, .835), (1.430, .852), (1.375, .866), (1.315, .890), (1.270, .915), (1.248, .885), (1.262, .820), (1.232, .785), (1.20, .75), (1.15, .60), (1.0, .60), (1.0, 3.), (2., 3.), (2., 1.3), (1.62, 1.12), (1.56, .93)]          # thay GAU o x > 1.2: chi con mui tren cung; mui dai ben duoi nam rieng tren tam ben suon (GAU_BEN) de hai lop khong khep thanh vong


NEP_BEN = [      # nep dai cua tam ben suon trai, chay doc cot tu vai xuong gau nhu ref/side.png: (be rong tinh bang cot, [(v, so cot, cao met)])
    (.10, [(.40, 10.80, -.0), (.60, 10.80, -.022), (.75, 10.78, -.048), (.90, 10.76, -.050), (1., 10.75, -.03)]),
    (.17, [(.10, 10.62, .003), (.30, 10.64, .014), (.50, 10.62, .032), (.70, 10.56, .052), (.88, 10.50, .056), (1., 10.45, .03)]),
    (.13, [(.10, 10.30, -.004), (.30, 10.28, -.017), (.50, 10.24, -.040), (.70, 10.18, -.068), (.88, 10.14, -.068), (1., 10.10, -.03)]),
    (.17, [(.10, 9.98, .004), (.30, 9.95, .017), (.50, 9.90, .040), (.70, 9.82, .064), (.88, 9.78, .062), (1., 9.75, .03)]),
    (.13, [(.12, 9.62, -.003), (.32, 9.60, -.015), (.52, 9.54, -.038), (.72, 9.46, -.060), (.90, 9.42, -.034), (1., 9.40, -.0)]),
    (.15, [(.12, 9.28, .003), (.32, 9.26, .012), (.52, 9.20, .026), (.72, 9.12, .040), (.90, 9.08, .044), (1., 9.05, .03)]),
    (.11, [(.18, 8.44, -.003), (.38, 8.44, -.012), (.56, 8.44, -.028), (.74, 8.42, -.046), (.90, 8.40, -.044), (1., 8.40, -.02)]),
    (.13, [(.15, 8.88, -.003), (.35, 8.86, -.014), (.55, 8.84, -.030), (.74, 8.78, -.046), (.90, 8.74, -.018), (1., 8.70, -.0)])]


LUNG_Y = np.array([(.20, .19, .17, .15, .10, .03), (.37, .35, .32, .27, .15, .05), (.435, .415, .385, .34, .20, .06), (.43, .41, .38, .34, .22, .08), (.39, .37, .345, .30, .20, .08), (.345, .33, .305, .27, .20, .07), (.345, .325, .30, .26, .12, .05), (.32, .30, .27, .225, .08, .04), (.28, .245, .22, .10, .04, .0), (.14, .14, .13, .0, -.05, -.05)])          # mat sau cua giap lung + dai (hang z, cot |x|)


def tranh_than(P):
    """Day vai ra sau tam giap lung va dai lung THAT cua phan nguc (do tu parts/nguc.blend), mep hai ben giam dan ve 0."""
    x, y, z = np.moveaxis(P, -1, 0); i = np.interp(z, (1.22, 1.36, 1.46, 1.62, 1.74, 1.84, 2.28, 2.35, 2.42, 2.50), np.arange(10)); j = np.interp(np.abs(x), (0, .2, .3, .4, .5, .6), np.arange(6)); i0, j0 = i.astype(int).clip(0, 8), j.astype(int).clip(0, 4); a, b = i - i0, j - j0; T = LUNG_Y
    Y = (T[i0, j0] * (1 - b) + T[i0, j0 + 1] * b) * (1 - a) + (T[i0 + 1, j0] * (1 - b) + T[i0 + 1, j0 + 1] * b) * a + .008; Y = np.maximum(y, Y + .036 * np.exp(np.minimum(y - Y - .036, 0) / .055))
    k = ss(.64, .54, np.abs(x)) * ss(1.20, 1.34, z) * (y > -.05); return np.stack([x, y + (Y - y) * k, z], -1)


def _doan(x, z, p, xet=None):
    """Khoang cach tu cac diem (x, z) toi duong gap khuc p (k, 2+) va gia tri cot 3 noi suy tai diem gan nhat."""
    d, a = np.full(x.shape, 9.), np.zeros(x.shape)
    for q, r in zip(p[:-1], p[1:]): e = r[:2] - q[:2]; t = np.clip(((x - q[0]) * e[0] + (z - q[1]) * e[1]) / (e @ e + 1e-12), 0, 1); k = np.hypot(x - q[0] - t * e[0], z - q[1] - t * e[1]); b = k < d; d = np.where(b, k, d); a = np.where(b, q[2] + (r[2] - q[2]) * t, a) if len(q) > 2 else a
    return d, a


def _do_nep(X, Z):
    """Do cao nep tai (x, z) nhin tu sau: tong cac duong song (+) / ranh (-), tiet dien chuong."""
    h = np.zeros(X.shape)
    for w, p in NEP: d, a = _doan(X, Z, spline(p, 28)); h += a * np.exp(-(d / w) ** 2 * .9)
    return h


CUNG = np.array([(-.30, .452, 2.460), (0, .495, 2.215), (.22, .485, 2.035), (.40, .445, 1.890), (.62, .375, 1.748), (.80, .315, 1.668), (.98, .270, 1.610)])          # truc canh cung duoi, chep tu lung.py (CUNG)


def gac_cung(P, r=.054):
    """Vai va canh cung (ban kinh r ke ca vong va khoang ho): toi x .48 vai bi ep nam duoi canh cung, qua khe rach thi vai phu len canh cung thanh mot nep cang nhu leu, mep truoc nam ngay sau canh cung."""
    C = spline(CUNG, 400); x, y, z = np.moveaxis(P, -1, 0).copy(); k = (x > .28) & (x < 1.) & (z > 1.45) & (z < 2.15) & (y > .15); d = np.hypot(x[k][:, None] - C[None, :, 0], z[k][:, None] - C[None, :, 2]); j = d.argmin(1); d = d.min(1); xl, yl, y0 = C[j, 0], C[j, 1], y[k]
    q = ss(.490, .580, xl); mem = lambda a, b, w=.010: .5 * (a + b - np.sqrt((a - b) ** 2 + w * w)); duoi = mem(y0, yl - r + .85 * (np.hypot(d, .035) - .035)); tren = -mem(-y0, -(yl + r - .75 * (np.hypot(d, .040) - .040))); y[k] = duoi * (1 - q) + tren * q; return np.stack([x, y, z], -1)


def _deu_cot(C, n):
    """Nhu deu() nhung tra them so cot (0 .. so cot - 1) tai tung diem."""
    k = max(8 * len(C), 60); Q = spline(C, k); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]; t = np.linspace(0, L[-1], n); return np.stack([np.interp(t, L, a) for a in (*Q.T, np.linspace(0, len(C) - 1, k))], 1)


BAY_Z, BAY_K = np.array([1.25, 1.10, 1.00, .90, .76, .60, .45, .26]), np.array([7., 8., 8.5, 9., 9.5, 10., 11.])
BAY = np.zeros((7, 8, 3))          # goc bay ben trai boss: day them (dx, dy, dz) met tai (so cot BAY_K, cao do BAY_Z); tren z 1.25 va cot < 7 giu nguyen
BAY[1, :, 0] = 0, 0, 0, .005, .010, .010, .010, .010
BAY[2, :, 0] = 0, .002, .0, -.010, -.020, -.025, -.03, -.03; BAY[2, :, 1] = 0, .0, .015, .035, .055, .06, .06, .06          # hai suon cua song goc bay tach nhau ra nhu mai leu, khong ep sat
BAY[3, :, 0] = 0, .005, .015, .030, .045, .060, .080, .080; BAY[3, :, 2] = 0, 0, 0, .02, .065, .04, 0, 0
BAY[4, :, 0] = 0, .003, .018, .042, .060, .070, .080, .080; BAY[4, :, 1] = 0, 0, -.010, -.030, -.050, -.045, -.03, -.02; BAY[4, :, 2] = 0, 0, 0, .01, .02, 0, -.02, -.05
BAY[5, :, 0] = 0, 0, .010, .025, .045, .060, .068, .075; BAY[5, 5:, 2] = -.02, -.06, -.12
BAY[6, :, 0] = 0, .012, .035, .070, .120, .165, .200, .230; BAY[6, 5:, 2] = -.01, -.03, -.08


def bay_goc(P, K):
    """Mo goc bay ve phia truoc: mep truoc tam ben suon quet ra ngoai theo ref/front.png (hinh chieu ngang giu nguyen), gau dai them cho mui nhon."""
    i, j = (np.interp(a, b, np.arange(len(b))).clip(0, len(b) - 1.0001) for a, b in ((K, BAY_K), (-P[..., 2], -BAY_Z))); i0, j0 = i.astype(int), j.astype(int); a, b = i - i0, j - j0; a, b = ((t * t * (3 - 2 * t) * .5 + t * .5)[..., None] for t in (a, b))
    return P + (BAY[i0, j0] * (1 - b) + BAY[i0, j0 + 1] * b) * (1 - a) + (BAY[i0 + 1, j0] * (1 - b) + BAY[i0 + 1, j0 + 1] * b) * a


def ao_choang(m=230, n=320):
    """Tra ve P (m, n, 3) va so cot K (m, n) cua tung diem."""
    S = np.stack([deu(c, 80) for c in AO], 1); S = np.stack([_deu_cot(r, n) for r in S]); K = _phong(S[..., 3:], m, n)[..., 0]; G = np.stack([deu(S[:, j, :3], m) for j in range(n)], 1); Kv, Ku = _muot(m, .022 * m), _muot(n, .016 * n)
    G2 = np.einsum("ij,jkd->ikd", Kv, np.einsum("jk,ikd->ijd", Ku, G, optimize=True), optimize=True); G2[0], G2[:, 0], G2[:, -1] = G[0], G[:, 0], G[:, -1]; G = G2; v, u = np.meshgrid(np.linspace(0, 1, m), np.linspace(0, 1, n), indexing="ij"); U = lambda a, b, s: perlin(np.stack([u * a, v * b, np.full_like(u, s)], -1), 3)
    N = nm(np.cross(np.gradient(G, axis=1), np.gradient(G, axis=0))); N = N * np.sign(N[m // 2, n // 2, 1]); T = nm(np.gradient(G, axis=1)); X = G[..., 0] + .028 * ss(.12, .5, v) * U(3.3, 2.6, 1.7); Z = G[..., 2] + .03 * U(2.7, 3.1, 8.2)
    b = ss(8.05, 8.45, K); hb = np.zeros((m, n)); Kn = K + .10 * U(2.2, 3.4, 5.9) * ss(.1, .4, v)
    for w, p in NEP_BEN: q = spline(p, 40); hb += np.interp(v, q[:, 0], q[:, 2]) * np.exp(-((Kn - np.interp(v, q[:, 0], q[:, 1])) / w) ** 2 * .9)
    h = K_NEP * (_do_nep(X, Z) * (1 - b) + hb * ss(8.05, 8.40, K)); mep = ss(0, .055, u) * ss(1, .965, u); phang = np.maximum(ss(8.0, 8.8, K) * ss(1.10, .80, G[..., 2]), ss(10.25, 10.6, K) * ss(1.45, 1.20, G[..., 2])); h = h * (1 - .72 * phang); h = np.einsum('ij,jk,lk->il', _muot(m, 1.6), h * (.35 + .65 * mep), _muot(n, 2.)); g = np.gradient(h, axis=1) / (np.linalg.norm(np.gradient(G, axis=1), axis=2) + 1e-6)
    h2 = .012 * ss(.25, .8, v) * U(17, 2.2, 3.3) + .0045 * U(31, 6, 6.1) * ss(.1, .4, v) + .055 * ss(.72, 1., v) * U(9, 1.1, 4.4) * (1 - .65 * phang) + .013 * ss(.15, .7, v) * b * U(38, 1.6, 7.3); P = G + N * (h + h2)[..., None] - T * (.30 * h * g.clip(-.8, .8))[..., None]
    P = bay_goc(gac_cung(tranh_than(P)), K); k = (ss(8.3, 8.6, K) * ss(9.8, 9.45, K) * ss(1.08, .95, P[..., 2]))[..., None]; return P + (np.einsum("ijk,jl->ilk", P, _muot(n, .022 * n).T) - P) * k, K          # song goc bay tron deu, hai lop khong cat nhau


K_NEP = 1.22


KHE = [tuple(np.array((.440, 1.864)) + np.array((.843, -.538)) * a + np.array((.538, .843)) * b) for a, b in ((0, 0), (.022, .020), (.050, .034), (.066, .056), (.078, .041), (.105, .049), (.130, .038), (.142, .054), (.153, .030), (.178, .016), (.205, -.004), (.180, -.016), (.158, -.028), (.150, -.046), (.136, -.034), (.108, -.040), (.080, -.036), (.066, -.052), (.052, -.034), (.024, -.022))]          # khe rach hep doc canh cung (x .44 .. .61), chi vua cho canh cung chui tu lung ra mat trong ao
GAU_BEN = [(-.6, 2.9), (-.6, 2.0), (.20, 1.76), (.392, 1.70), (.398, 1.60), (.418, 1.515), (.440, 1.475), (.428, 1.440), (.452, 1.385), (.470, 1.300), (.518, 1.352), (.524, 1.290), (.540, 1.222), (.584, 1.262), (.598, 1.180), (.606, 1.088), (.676, 1.166), (.668, 1.080), (.662, 1.012), (.716, 1.058), (.718, .960), (.704, .862), (.772, .930), (.760, .850), (.752, .778), (.796, .815),          # mep truoc: sau rang nhon chuc xuong nhu anh chinh
           (.782, .730), (.778, .668), (.818, .696), (.815, .625), (.828, .560), (.846, .505), (.885, .532), (.900, .465), (.930, .425), (.965, .445), (1.015, .398), (1.078, .335),          # roi mui 1
           (1.060, .415), (1.046, .465), (1.036, .515), (1.055, .556), (1.092, .530), (1.130, .475), (1.180, .440), (1.208, .385), (1.232, .436), (1.285, .408), (1.318, .370), (1.334, .328), (1.350, .345), (1.382, .300), (1.408, .236),          # mui 2 (dai nhat)
           (1.406, .318), (1.393, .376), (1.376, .412), (1.425, .402), (1.388, .455), (1.362, .505), (1.412, .488), (1.374, .555), (1.338, .605), (1.316, .648), (1.330, .682), (1.365, .685), (1.396, .655), (1.404, .592), (1.430, .640), (1.462, .608), (1.492, .550),          # rang nho tren song mui 2, mui 3
           (1.490, .630), (1.474, .685), (1.514, .684), (1.470, .735), (1.420, .778), (1.362, .800), (1.332, .825), (1.338, .858), (1.395, .850), (1.455, .838), (1.505, .828), (1.560, .822), (1.75, 1.0), (1.75, 2.9)]          # mui 4 (dau tren)
MUI_BEN = [(1.078, .335), (1.408, .236), (1.492, .550), (1.550, .826), (.470, 1.300), (.540, 1.222), (.606, 1.088), (.662, 1.012), (.704, .862), (.752, .778)]          # khong gam khe tron quanh cac dau mui nay
VET_PHAI = [(.35, .0114, .0635, -.2347), (.4834, .0100, .0664, .1488), (.7387, .0258, .0986, -.2133), (.8889, .0146, .0752, .2097), (1.1379, .0103, .0363, .1119), (1.3439, .0209, .0522, -.1755), (1.4628, .0199, .0985, -.1967), (1.6890, .0219, .1028, .0115), (1.8943, .0102, .0282, -.2418), (2.0363, .0154, .0838, .1189), (2.2116, .0101, .0829, -.0056)]          # vet khuyet dai ngan khong deu o mep phai: (y, a, b, goc)
MEP_PHAI = np.array([(.45, .20), (.56, .165), (.62, .175), (.76, .115), (.81, .130), (.95, .070), (1.00, .085), (1.14, .032), (1.19, .042), (1.32, .010), (1.45, .0)])          # (z, be rong bi rach mat tinh tu mep phai, met): mep phai lui cheo dan ve gau, khong dung thang
LO_BEN = [(1.175, .815, .012, .034, .75), (1.02, .70, .010, .016, .3), (1.24, .905, .008, .013, .5), (.865, .60, .010, .024, .3), (1.10, .775, .006, .010, 0), (1.262, .600, .012, .017, .5), (1.205, .545, .006, .011, .2)]          # lo tren tam ben suon, toa do (y, z)
LO = [(.925, .765, .020, .040, .5), (.955, .705, .013, .022, 1.1), (.13, .79, .034, .018, .5), (.085, .765, .014, .020, 0), (-.135, .69, .022, .034, -.2), (-.305, .60, .017, .040, -.1), (1.075, .775, .013, .055, .45), (.40, .625, .010, .026, .2), (-.385, .93, .009, .028, .2), (-.555, 1.62, .008, .030, 0), (.52, .74, .012, .020, .3), (1.30, .74, .009, .018, .6)]


KT_AO = (1.25277, 4.14730, 2.66409)          # vai phang cua ao: rong tren, rong duoi, cao (met), do tu be mat truoc khi keo goc bay


class RachAo:
    """Hinh cat cua ao choang: phan lung ve tren hinh chieu nhin tu sau (x, z) theo ref/rear.png, tam ben suon trai (so cot > 9) ve tren hinh chieu nhin ngang (y, z) theo ref/side.png. D(x, y) > 0: con vai (met); x, y la toa do vai phang nhu Rach."""
    def __init__(s, P, K, W0, W1, H, seed=5, o=.004):
        s.P, s.K, s.W0, s.W1, s.H, s.c, s.r, s.o = P, K, W0, W1, H, [], np.random.default_rng(seed), o; s.gx, s.gz = np.arange(-1.3, 1.8, o), np.arange(.05, 2.75, o); X, Z = np.meshgrid(s.gx, s.gz); s.T0 = np.minimum(s._da_giac(X, Z, GAU), -s._da_giac(X, Z, KHE)); s.T = s.T0.copy(); s._duc(X, Z, LO, 1.05, ((13, .008, .022, 2.2), (44, .003, .008, 2.6)))
        T, s.r = s.T, np.random.default_rng(seed + 1); T2 = np.minimum(s._da_giac(X, Z, GAU_GOC), T.max()); T = np.where(X > 1.2, T2, T); s.T0 = np.where(X > 1.2, T2, s.T0); s.T = s._da_giac(X, Z, GAU_BEN); s._duc(X, Z, LO_BEN, 1.66, ((6, .008, .016, 2.2), (40, .003, .008, 2.6)), MUI_BEN); s.Tb, s.T = s.T, T
        s.c = [(-(s.rong(y) / 2 + .008), y, a, b, g) for y, a, b, g in VET_PHAI]

    def _duc(s, X, Z, lo, z1, nho, tranh=()):
        """Duc lo thung `lo` roi gam khe tron nho doc gau (z < z1) tren bang s.T, chua quanh cac diem `tranh`."""
        for x, z, a, b, g in lo: s._lo(X, Z, x, z, a, b, g); [s._lo(X, Z, x + np.cos(t) * a * .8, z + np.sin(t) * b * .8, a * s.r.uniform(.25, .5), b * s.r.uniform(.25, .5), s.r.uniform(-.6, .6)) for t in s.r.uniform(0, 6.28, 2)]
        o = s.o; k = np.argwhere((np.abs(s.T) < o * .8) & (Z < z1)); t = np.arange(12) * np.pi / 6
        for n, r0, r1, dai in nho:
            for i in s.r.permutation(len(k)):
                if n <= 0: break
                a = s.r.uniform(r0, r1); x, z = s.gx[k[i][1]], s.gz[k[i][0]]
                if any(np.hypot(x - p, z - q) < .045 + 3 * a for p, q in tranh): continue
                j, l = ((z + np.sin(t) * a * 2.6 - s.gz[0]) / o).astype(int).clip(0, len(s.gz) - 1), ((x + np.cos(t) * a * 2.6 - s.gx[0]) / o).astype(int).clip(0, len(s.gx) - 1)
                if s.T[j, l].max() > a * 1.7: s._lo(X, Z, x, z, a, a * s.r.uniform(.8, dai), s.r.uniform(-.7, .7)); n -= 1

    def rong(s, y): return s.W0 + (s.W1 - s.W0) * np.clip(y / s.H, 0, 1.3)

    def _da_giac(s, X, Z, poly):
        p = np.array(poly, float); a, b = p - np.roll(p, 1, 0), np.roll(p, -1, 0) - p; goc = (nm(a) * nm(b)).sum(1) < .45; i0 = np.argmax(goc); p, goc = np.roll(p, -i0, 0), np.roll(goc, -i0); k = np.r_[np.nonzero(goc)[0], len(p)]; p = np.vstack([p, p[:1]]); q = np.vstack([spline(p[i:j + 1], max(4 * (j - i), 2))[:-1] if j - i > 1 else p[i:i + 1] for i, j in zip(k[:-1], k[1:])]); x, z = X.ravel(), Z.ravel(); d = np.full(x.shape, 9.); trong = np.zeros(x.shape, bool)          # goc nhon giu nguyen, canh giua hai mui bo tron
        for (x0, z0), (x1, z1) in zip(q, np.roll(q, -1, 0)):
            e = (x1 - x0) ** 2 + (z1 - z0) ** 2 + 1e-12; t = np.clip(((x - x0) * (x1 - x0) + (z - z0) * (z1 - z0)) / e, 0, 1); d = np.minimum(d, (x - x0 - t * (x1 - x0)) ** 2 + (z - z0 - t * (z1 - z0)) ** 2)
            k = (z0 > z) != (z1 > z); trong ^= k & (x < (x1 - x0) * (z - z0) / (z1 - z0 + 1e-12) + x0)
        d = np.sqrt(d); return np.where(trong, d, -d).reshape(X.shape)

    def _elip(s, X, Z, cx, cz, a, b, g): c_, s_ = np.cos(g), np.sin(g); X, Z = X - cx, Z - cz; X, Z = X * c_ + Z * s_, -X * s_ + Z * c_; q = np.hypot(X / a, Z / b) + 1e-6; return (q - 1) * q / (np.hypot(X / a ** 2, Z / b ** 2) + 1e-6)

    def _lo(s, X, Z, cx, cz, a, b, g):
        m = max(a, b) * 2 + .06; i, j = (slice(max(int((c - m - l[0]) / s.o), 0), int((c + m - l[0]) / s.o)) for c, l in ((cz, s.gz), (cx, s.gx))); s.T[i, j] = np.minimum(s.T[i, j], s._elip(X[i, j], Z[i, j], cx, cz, a, b, g))

    def D(s, x, y, mep=True):
        v = np.clip(y / s.H, 0, 1); u = np.clip(x / s.rong(y) + .5, 0, 1); X, Y, Z = (lay2(s.P[..., i], u, v) for i in range(3)); a = lambda A: (A - s.gx[0]) / (s.gx[-1] - s.gx[0]); b = (Z - s.gz[0]) / (s.gz[-1] - s.gz[0]); K = lay2(s.K, u, v); d = np.where(K > 9., lay2(s.Tb, a(Y), b), np.where(u > .09, lay2(s.T, a(X), b), lay2(s.T0, a(X), b)))
        d = np.minimum(d, u * s.rong(y) - np.interp(Z, *MEP_PHAI.T))
        if mep: d = np.minimum(np.minimum(d, s.rong(y) / 2 - np.abs(x)), s.H - y)
        for c in s.c:
            m = max(c[2], c[3]) * 1.7 + .05; k = (np.abs(x - c[0]) < m) & (np.abs(y - c[1]) < m)
            if k.any(): d[k] = np.minimum(d[k], s._elip(x[k], y[k], *c))
        return d


# ================================================================== 4. ve tranh + luoi low cho mot tam vai da mo phong
VAI_NGOAI = ("#5A3431", "#3F2523", "#69443D"); VAI_TRONG = ("#563432", "#3A2523", "#6E4840")


def _loi(P, N, r):
    """Do loi (+) / lom (-) cua mat luoi P so voi ban lam mo ban kinh r o, tinh bang met."""
    a, b = _muot(P.shape[0], r), _muot(P.shape[1], r); return ((P - np.einsum("ij,jkd->ikd", a, np.einsum("jk,ikd->ijd", b, P, optimize=True), optimize=True)) * N).sum(-1)


def ve_vai(w, h, R, P, Nh, khung_, seed, mau, lat=1, ban=.6, xo=.013, toi_gau=1., k=1., soi=1., sau_=1., doi_mau=None, them=None, bac=0., bui_=0.):
    """Tranh mot tam vai (rong w x cao h px) -> BC co alpha, N, ORM; hang 0 = mep tren. P, Nh: luoi cao va phap tuyen; khung_ = (Nl, Tl, dau) cua luoi low; lat = -1 cho mat trong."""
    Wm = max(R.W0, R.W1); sx, sy = w / Wm, h / R.H; kk = [seed * 100]
    def n(lx, ly, p=1.2): kk[0] += 1; return nhieu2(h, w, max(lx * sx, .6), max(ly * sy, .6), kk[0], p)
    y, x = np.mgrid[0:h, 0:w].astype(F4); x = (x + .5) / sx - Wm / 2; y = (y + .5) / sy; v = y / R.H; u = (x / R.rong(y) + .5).clip(0, 1); lon, vua, nho = n(.10, .14), n(.018, .024), n(.004, .005, 1.)
    D = R.D(x, y) + (vua * .0016 + nho * .0010) * ss(.02, .10, v); px = 1 / min(sx, sy); s1, s2 = n(.0014, .05, 1.), n(.05, .0014, 1.); tu = np.where(s1 > 1.1, xo * .5, 0) + np.where(s1 > 1.8, xo * .7, 0); tu = np.maximum(tu, np.where(s2 > 1.7, xo * .4, 0)) * ss(.05, .12, v)
    A = np.maximum(np.clip(D / px + .5, 0, 1), np.clip((D + tu) / px, 0, 1) * .8); A = A * (np.minimum(np.minimum(x * sx + w / 2, w / 2 - x * sx), h - y * sy) > 1.5); A = np.where((A > .4) & ~_noi(A > .4), 0, A)
    q = _loi(P, Nh, 7.) / .020; q2 = _loi(P, Nh, 2.6) / .005; G = (lay2(q * .75 + q2 * .35, u, v) * sau_).clip(-1.8, 1.6) * lat; soc = n(.014, .34, 1.5); mang_ = n(.16, .30)
    nen, toi, sang = map(hx, mau)
    if doi_mau is not None: a = doi_mau(u, v)[..., None]; nen, toi, sang = (p + (hx(q_) - p) * a for p, q_ in zip((nen, toi, sang), VAI_NGOAI))
    C = np.broadcast_to(nen, (h, w, 3)).copy(); C = _ts(C, toi, ss(.6, 2.2, lon) * .45); C = _ts(C, toi, ss(.0, -1.5, G + .16 * soi * soc + .10 * soi * vua) * .62); C = _ts(C, sang, ss(-.1, 1.6, G + .26 * soi * soc + .45 * mang_ + .10 * soi * vua) * .62); C = _ts(C, sang * 1.12, ss(1.1, 2.0, G + .35 * soc + .5 * n(.03, .10)) * .45)
    do = ss(.46, 1.04, v + .10 * lon + .05 * mang_) * toi_gau; C = _ts(C, C.mean(2, keepdims=True) * np.array([1.14, 1.0, .90]) + .040, do * .66); C = _ts(C, hx("#2A2019") * (.6 if lat < 0 else 1), ss(.72, 1.12, v + .07 * lon + .03 * vua) * .22 * toi_gau)          # gau ban dat, bac mau
    vet = ss(.8, 1.7, n(.11, .17) + .9 * (v - .62)); C = _ts(C, hx("#1D0E0D"), ss(1.05, 1.45, n(.009, .012) + .35 * nho) * vet * .80 * ban); C = _ts(C, sang * 1.15, ss(1.25, 1.6, n(.007, .010)) * vet * .45 * ban); st = n(.07, .11, 1.5) + .14 * vua; C = _ts(C, hx("#1E0C0C"), ss(1.25, 2.3, st + .35 * nho * .5 + .3 * vua) * .55 * ban)         # moc lo cho, vet mau kho
    sd, sn = n(.0022, .10, 1.), n(.06, .0022, 1.); C = C * (1 + .030 * sd + .013 * sn)[..., None].clip(.7, 1.35); vm = ss(.0042, .0008, np.abs(D - .0012)); C = C * (1 - .32 * ss(.022, .002, D))[..., None]; C = _ts(C, sang * .92, vm * .42 * ss(-.4, .8, nho))
    if bui_: C = _ts(C, hx("#7C6C5F"), ss(.35, 1.6, G + .30 * mang_ + .25 * vua + .15 * nho) * bui_)
    if bac: g_ = (C * np.array([.30, .59, .11])).sum(2, keepdims=True); C = g_ + (C - g_) * (1 - bac)
    if them is not None: C = C * them(u, v)[..., None]
    nhan = n(.030, .13, 1.4) * .0018 + n(.012, .030, 1.3) * .0007 + n(.06, .05, 1.5) * .0012; Hh = nhan * k + (sd * .00016 + sn * .00012) + nho * .00012 + ss(0, .004, D) * ss(.011, .004, D) * .0010; Nl, Tl, dau = khung_; N_, T_, H_ = (np.stack([lay2(a[..., i], u, v) for i in range(3)], -1) for a in (Nl, Tl, Nh * lat)); N_ = nm(N_); T_ = nm(T_ - N_ * (N_ * T_).sum(-1, keepdims=True)); B_ = np.cross(N_, T_) * dau; z = np.maximum((H_ * N_).sum(-1), .30)
    gx = (np.roll(Hh, -1, 1) - np.roll(Hh, 1, 1)) * .5 * sx * lat; gy = (np.roll(Hh, 1, 0) - np.roll(Hh, -1, 0)) * .5 * sy * lat; N = nm(np.stack([(H_ * T_).sum(-1) / z - gx.clip(-1.2, 1.2), (H_ * B_).sum(-1) / z - gy.clip(-1.2, 1.2), np.ones_like(gx)], -1))
    ao = np.clip(.92 + .16 * np.minimum(G, .3), .55, 1) * (1 - .15 * ss(.015, .0, D)); ro = np.clip(.90 + .025 * vua - .08 * ss(1.4, 2.2, st) * ban, .6, 1); return np.concatenate([C.clip(0, 1), A[..., None]], -1).astype(F4), (N * .5 + .5).astype(F4), np.stack([ao, ro, 0 * ro], -1).astype(F4)


def _det(x, y, p, lech):
    """Van det vai tho chu ky p met: 0..1, soi noi / chim xen ke."""
    a, b = x / p + lech, y / p; h, k = np.abs(np.sin(np.pi * a)), np.abs(np.sin(np.pi * b)); return np.where((np.floor(a) + np.floor(b)) % 2 > 0, h * (.55 + .45 * k), k * (.55 + .45 * h)).astype(F4)


def ve_ao(w, h, R, P, Nh, khung_, seed, mau=None, lat=1, **_):
    """Tranh rieng cua mat ngoai ao choang: nhung cu xo, van det lo ra tren song nep, vet o vien sac, bui bun bam o gau. Tra ve nhu ve_vai."""
    Wm = max(R.W0, R.W1); sx, sy = w / Wm, h / R.H; kk = [seed * 100]
    def n(lx, ly, p=1.2): kk[0] += 1; return nhieu2(h, w, max(lx * sx, .6), max(ly * sy, .6), kk[0], p).astype(F4)
    y, x = np.mgrid[0:h, 0:w].astype(F4); x = (x + .5) / sx - Wm / 2; y = (y + .5) / sy; v = y / R.H; u = (x / R.rong(y) + .5).clip(0, 1); Z, X = (lay2(P[..., i], u, v).astype(F4) for i in (2, 0)); lon, vua, nho, mang_ = n(.12, .14), n(.020, .024), n(.0045, .005, 1.), n(.24, .30)
    D = (R.D(x, y) + (vua * .0013 + nho * .0008) * ss(.02, .10, v)).astype(F4); px = 1 / min(sx, sy); tu = np.where(n(.0016, .030, 1.) > 1.7, .0065, 0) + np.where(n(.030, .0016, 1.) > 2.1, .0045, 0); A = np.maximum(np.clip(D / px + .5, 0, 1), np.clip((D + tu * ss(.05, .12, v)) / px, 0, 1) * .8); A = A * (np.minimum(np.minimum(x * sx + w / 2, w / 2 - x * sx), h - y * sy) > 1.5); A = np.where((A > .4) & ~_noi(A > .4), 0, A).astype(F4)
    q, q2 = _loi(P, Nh, 11.) / .020, _loi(P, Nh, 4.2) / .0055; G = lay2(q * .75 + q2 * .35, u, v).clip(-1.9, 1.7).astype(F4); ben = (ss(8.7, 9.4, lay2(R.K, u, v)) * ss(1.9, 1.3, Z) * ss(.45, .0, lay2(Nh[..., 1], u, v))).astype(F4); G = G * np.where(G < 0, (1 - .40 * ss(1.0, .55, Z)) * (1 - .22 * ben), 1); ro_ = float(ss(3., 5., .0056 * min(sx, sy))); det = _det(x, y, .0056, .30 * vua) * ro_ + .5 * (1 - ro_);          # det nho hon diem anh thi tat, tranh van moire
    mon_ = ss(.15, 1.35, G + .42 * n(.030, .045) + .30 * vua + .35 * mang_ - .15)          # song nep: long nhung mon het, lo soi det
    nen, toi, sang = map(hx, ("#5B3431", "#351B1B", "#6B433B")); C = np.empty((h, w, 3), F4); C[:] = nen; C = _ts(C, hx("#66302D"), ss(.1, 1.5, n(.20, .26)) * .55); C = _ts(C, hx("#54433B"), ss(.2, 1.7, .8 * n(.15, .22) + 1.5 * np.exp(-((X - .02) / .26) ** 2 - ((Z - .52) / .26) ** 2)) * .72)          # mang do hon, mang bac xam nau (giua gau nhu anh sau lung)
    C = _ts(C, toi, ss(.15, -1.5, G + .12 * vua) * .74); C = _ts(C, sang, ss(-.05, 1.6, G + .22 * vua + .35 * mang_) * .58); nh = np.tanh(n(.016, .030)) + .55 * np.tanh(n(.007, .011)); C = C * (1 + .075 * nh * (1 - .6 * mon_) + .035 * n(.0016, .0060, 1.))[..., None]          # nhung bi do long tung dam
    C = _ts(C, hx("#8D6A5D"), mon_ * (.20 + .34 * det) * .72); C = C * (1 - .13 * (1 - det) * (.35 + .65 * mon_))[..., None]
    bui = ss(1.10, .38, Z + .07 * lon + .03 * vua); C = _ts(C, C.mean(2, keepdims=True) * np.array([1.18, 1.0, .89], F4) + .065, bui * .66); C = _ts(C, hx("#6E6052"), ss(.35, 1.6, n(.035, .045) + .5 * nho) * bui * .42); lam = ss(1.20, .62, Z); C = _ts(C, hx("#241A15"), ss(1.75, 1.95, n(.0075, .009) + .55 * n(.05, .07) + .2 * nho) * lam * .55)          # bui dat, vay bun ban toe
    cum = ss(.3, 1.3, n(.22, .28)); st = n(.045, .075, 1.7) + .30 * n(.16, .22) + .16 * vua + .05 * nho - .9 * (1 - cum); C = _ts(C, hx("#321716"), ss(1.72, 1.80, st) * .38); C = _ts(C, hx("#220E0D"), np.exp(-((st - 1.76) / .045) ** 2) * .30); s2 = n(.026, .034, 1.6) + .12 * nho; C = _ts(C, hx("#2A1413"), ss(2.10, 2.18, s2 - .8 * (1 - cum)) * .40)          # vet mau kho vien sac
    cr = np.exp(-np.abs(n(.030, .042, 1.5)) / .085) * ss(-.3, .9, n(.09, .12)); c2 = np.exp(-np.abs(n(.013, .017, 1.5)) / .10) * ss(.0, 1.1, n(.06, .08)); C = C * (1 - .17 * cr - .11 * c2)[..., None]          # nep nhau li ti
    C = C * (1 - (.50 - .20 * ss(1.1, .7, Z)) * ss(.026, .001, D + .004 * vua))[..., None]; C = _ts(C, sang * 1.05, ss(.0040, .0010, np.abs(D - .0014)) * .45 * ss(-.4, .8, nho)); C = _ts(C, C.mean(2, keepdims=True), ben * .10); dai_t = ss(9.4, 10.5, lay2(R.K, u, v)) * ss(1.62, 1.35, Z) * ss(.58, .85, Z); C = (C * (1 + ben * (.38 + .20 * ss(1.05, .55, Z)) + .32 * dai_t)[..., None]).astype(F4)          # tam ben suon quay ngang, it sang hon lung: nang mau cho bang anh chinh
    goc = ss(9.0, 9.6, lay2(R.K, u, v)) * ss(1.02, 1.25, X) * ss(1.25, 1.0, Z); C = (C * (1 - goc[..., None] * np.array([.11, .09, .12]))).astype(F4)          # 40 cm ngoai cung cua goc bay: do ruou sam nhu anh chinh
    st = ss(1.72, 1.80, st); Hh = (n(.030, .040, 1.5) * .0011 + n(.012, .016, 1.3) * .0005 - .0013 * cr - .0006 * c2 + det * .00034 * (.40 + .60 * mon_) + nho * .00016 * (1 - mon_) + ss(0, .004, D) * ss(.011, .004, D) * .0009).astype(F4)
    Nl, Tl, dau = khung_; N_, T_, H_ = (np.stack([lay2(a[..., i], u, v).astype(F4) for i in range(3)], -1) for a in (Nl, Tl, Nh)); N_ = nm(N_); T_ = nm(T_ - N_ * (N_ * T_).sum(-1, keepdims=True)); B_ = np.cross(N_, T_) * dau; z = np.maximum((H_ * N_).sum(-1), .30)
    gx = (np.roll(Hh, -1, 1) - np.roll(Hh, 1, 1)) * .5 * sx; gy = (np.roll(Hh, 1, 0) - np.roll(Hh, -1, 0)) * .5 * sy; N = nm(np.stack([(H_ * T_).sum(-1) / z - gx.clip(-1.1, 1.1), (H_ * B_).sum(-1) / z - gy.clip(-1.1, 1.1), np.ones_like(gx)], -1))
    ao = np.clip(.92 + .18 * np.minimum(G, .3), .50, 1) * (1 - .15 * ss(.015, .0, D)) * (1 - .15 * cr); ro = np.clip(.91 + .03 * nh - .05 * mon_ - .10 * st, .6, 1); return np.concatenate([C.clip(0, 1), A[..., None]], -1).astype(F4), (N * .5 + .5).astype(F4), np.stack([ao, ro, 0 * ro], -1).astype(F4)


class TamAo(TamVai):
    """TamVai khong vuong (w x h px)."""
    def __init__(s, ten, w, h): s.ten, s.vat, s.S = ten, [], np.array([w, h]); s.B = np.zeros((h, w, 4), F4); s.N = np.zeros((h, w, 3), F4); s.N[:] = (.5, .5, 1); s.R = np.zeros((h, w, 3), F4); s.R[:] = (1, .9, 0)
    def o_px(s, o): return [int(round(o[i] * s.S[i % 2])) for i in range(4)]


def _mat_luoi(P): N = nm(np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))); return N


def tam_vai(t, ten, o, P, R, ml, nl, ngoai, chuoi=None, cot=None, neo=None, seed=1, mau=VAI_NGOAI, trong=None, mau2=VAI_TRONG, day_=.004, vm=None, doi_trong=None, t2=None, ham=None, gan_=None, un=None, bo=None, **ve):
    """Luoi cao P (m, n, 3) -> vat low ml x nl o, tranh vao o `o` cua TamVai t; trong = o tranh thu hai: them mat trong (toi) cach `day_` met (t2: nam o tam tranh khac -> vat rieng ten + '_t'). ham: ham ve mat ngoai. chuoi, cot, neo: xem xuong_vai; gan_(vat): tu gan trong so. vm, un: vi tri hang, cot luoi low (0..1). bo(P): dinh khuat han, mat trong bo cac o nam tron trong do."""
    m, n = P.shape[:2]; vm = np.linspace(0, 1, ml) if vm is None else vm; a, b = _muot(m, max(.30 * m / ml, .5)), _muot(n, max(.30 * n / nl, .5)); Q = np.einsum("ij,jkd->ikd", a, np.einsum("jk,ikd->ijd", b, P, optimize=True), optimize=True); Q[0], Q[-1], Q[:, 0], Q[:, -1] = P[0], P[-1], P[:, 0], P[:, -1]
    un = np.linspace(0, 1, nl) if un is None else un; lay = lambda A: np.stack([np.stack([np.interp(un, np.linspace(0, 1, n), np.array([np.interp(q, np.linspace(0, 1, m), A[:, j, i]) for j in range(n)])) for q in vm]) for i in range(3)], -1); L = lay(Q); Nh, Nl = _mat_luoi(P), nm(lay(_mat_luoi(Q))); e = np.sign((Nl.reshape(-1, 3) @ np.asarray(ngoai, float)).sum() if np.ndim(ngoai) == 1 else (Nl * ngoai(L)).sum()); Nh, Nl = Nh * e, Nl * e; Tl = nm(np.gradient(L, un, axis=1)); Dl = np.gradient(L, vm, axis=0)
    F4u = np.linspace(0, 1, ml * 4); deu_ = np.linspace(0, 1, nl * 2); khung_ = lambda s: tuple(np.stack([np.stack([np.interp(deu_, un, h) for h in np.stack([np.interp(F4u, vm, A[:, j, i]) for j in range(nl)], 1)]) for i in range(3)], -1) for A in (Nl * s, Tl)) + (np.sign((np.cross(Nl * s, Tl) * -Dl).sum()),)
    px = t.o_px(o); M = (ham or ve_vai)(px[2], px[3], R, P, Nh, khung_(1), seed, mau, 1, **ve); t.dat(o, M); v, u = np.meshgrid(vm, un, indexing="ij"); Wm = max(R.W0, R.W1); U_ = (u - .5) * R.rong(v * R.H) / Wm + .5
    yy = (vm * px[3]).astype(int); A = M[0][..., 3] > .1; co = np.zeros((ml - 1, nl - 1), bool)
    for i in range(ml - 1):
        for j in range(nl - 1): c = A[yy[i]:yy[i + 1] + 1, max(int(min(U_[i, j], U_[i + 1, j]) * px[2]) - 1, 0):int(max(U_[i, j + 1], U_[i + 1, j + 1]) * px[2]) + 2]; co[i, j] = c.mean() > .02
    i, j = np.nonzero(co); q = np.stack([i * nl + j, i * nl + j + 1, (i + 1) * nl + j + 1, (i + 1) * nl + j], 1); X = L.reshape(-1, 3); k = np.linalg.norm(X[q[:, 0]] - X[q[:, 2]], axis=1) < np.linalg.norm(X[q[:, 1]] - X[q[:, 3]], axis=1); q = np.where(k[:, None, None], q[:, [[0, 1, 2], [0, 2, 3]]], q[:, [[0, 1, 3], [1, 2, 3]]]).reshape(-1, 3)          # hai mat cung duong cheo de khong dam nhau
    q = q if (np.cross(Tl, Dl) * Nl).sum() > 0 else q[:, ::-1]; us, k = np.unique(q, return_inverse=True); q = k.reshape(q.shape); obs = []; q0, us0 = q, us
    for s, o_ in ((1, o), (-1, trong)):
        if o_ is None: continue
        tt = t2 if s < 0 and t2 else t; p = tt.o_px(o_); q, us = q0, us0
        if s < 0 and bo: q = us0[q0]; us, k = np.unique(q[~bo(X)[q].all(1)], return_inverse=True); q = k.reshape(-1, 3)
        if s < 0: tt.dat(o_, ve_vai(p[2], p[3], R, P, Nh, khung_(-1), seed + 7, mau2, -1, doi_mau=doi_trong, **ve))
        uv = np.stack([p[0] + p[2] * U_.ravel()[us], p[1] + p[3] * (1 - v.ravel()[us])], 1); uv[:, 0] = uv[:, 0].clip(p[0] + 1.5, p[0] + p[2] - 1.5); uv[:, 1] = uv[:, 1].clip(p[1] + 1.5, p[1] + p[3] - 1.5); f = q if s > 0 else q[:, ::-1]; ob = mesh(ten + ("" if s > 0 else "_t"), L.reshape(-1, 3)[us] - Nl.reshape(-1, 3)[us] * (day_ if s < 0 else 0), f, None, uv=(uv / tt.S)[f.ravel()]); dat_phap(ob, Nl.reshape(-1, 3)[us] * s)
        if chuoi: xuong_vai(ob, u.ravel()[us], v.ravel()[us], cot, chuoi, neo)
        if gan_: gan_(ob)
        obs.append(ob)
    if t2: t.vat.append(obs[0]); t2.vat.append(obs[1]); print("  %-14s %d + %d tam giac" % (ten, *map(tris, obs))); return obs
    ob = join(obs, ten); t.vat.append(ob); print("  %-14s %d tam giac" % (ten, tris(ob))); return ob


# ================================================================== 5. khan quang (hai cuon moi ben, trai phai khac nhau) va kho do
KHAN = dict(      # (tam, phap tuyen ngoai, nua rong, nua day) tu khuy cai tren giap nguc len vai, vong ra sau gay
    ngoai=[((.203, -.524, 2.114), (.25, -1, .18), .028, .025), ((.306, -.492, 2.186), (.50, -1, .20), .064, .046), ((.420, -.402, 2.318), (.74, -.8, .35), .088, .060), ((.494, -.230, 2.490), (.88, -.38, .66), .094, .062), ((.482, -.03, 2.602), (.52, .10, 1), .106, .064), ((.388, .132, 2.590), (.38, .62, .85), .106, .056), ((.215, .232, 2.515), (.12, .95, .65), .092, .042), ((-.040, .240, 2.468), (0, 1, .65), .080, .036)],
    trong=[((.188, -.543, 2.136), (.18, -1, .22), .023, .022), ((.232, -.535, 2.244), (.10, -1, .30), .054, .045), ((.292, -.465, 2.390), (.35, -1, .45), .070, .056), ((.341, -.302, 2.556), (.52, -.6, .85), .072, .058), ((.338, -.082, 2.668), (.25, -.1, 1), .080, .056), ((.272, .075, 2.650), (.22, .4, 1), .078, .045), ((.155, .115, 2.580), (.1, .8, .8), .070, .034), ((-.040, .105, 2.533), (0, 1, .7), .066, .030)])


def be_mat_khan(kieu, seed, nep, xoan, m=190, n=150):
    """Mat cong cua mot cuon khan ben TRAI boss: ong bau duc doc duong tam C, nep ranh sau chay suot va xoan dan vao khuy. Cot 0 (goc -52 do) o phia vai, cot cuoi (232 do) o phia co. Tra ve P (m, n, 3), C."""
    K = KHAN[kieu]; C, O, w, d = (np.array([k[i] for k in K], float) for i in range(4)); C, O = deu(C, m), spline(O, m); w, d = (spline(a[:, None], m)[:, 0] for a in (w, d)); s = np.linspace(0, 1, m); q = lambda f, k: perlin(np.stack([s * f, 0 * s + k, 0 * s + seed * 1.7], 1), seed)
    C = C + np.stack([q(3.1, .3), q(2.7, 4.4), q(3.3, 8.1)], 1) * (.020 * ss(0, .16, s) * ss(1, .72, s))[:, None]; w = w * (1 + .16 * q(4.2, 2.2)); d = d * (1 + .14 * q(4.6, 6.2)); T = nm(np.gradient(C, axis=0)); O = nm(O - T * (O * T).sum(1)[:, None]); W = np.cross(T, O); W = W * np.sign(W[m // 3] @ np.array([1, -.2, 0]))
    a = np.radians(np.linspace(*GOC_KHAN, n)); v, u = np.meshgrid(s, np.linspace(0, 1, n), indexing="ij"); A = np.repeat(a[None], m, 0); U = lambda x, y, k: perlin(np.stack([u * x, v * y, np.full_like(u, k)], -1), seed); P = C[:, None] + W[:, None] * (w[:, None] * np.cos(A))[..., None] + O[:, None] * (d[:, None] * np.sin(A))[..., None]
    f = np.pi * (nep * u * 1.55 + xoan * (v + .9 * ss(.38, .0, v)) + .28 * U(1.3, 3.2, 3.3)) + seed; bd = .031 * (.42 + .58 * ss(0, .26, v)) * (.75 + .8 * U(2.1, 2.4, 8.8)) * np.minimum(1, w[:, None] / .060); h = bd * (np.sqrt(np.cos(f) ** 2 + .010) - .66) + .0065 * (.5 + U(1.8, 2.0, 1.2)) * (np.sqrt(np.cos(f * 2.37 + 2.2 * U(1.5, 2.6, 6.4)) ** 2 + .02) - .6) + .0035 * U(3.5, 24, 5.7) * ss(.05, .2, v)          # ranh hep sau, song tron; nep phu; nep nhau ngang o cho uon
    N = _mat_luoi(P); N = N * np.sign((N * (P - C[:, None])).sum()); return P + N * h[..., None], C


GOC_KHAN = (-52, 232); cot_khan = lambda g, n=150: int(round((g - GOC_KHAN[0]) / (GOC_KHAN[1] - GOC_KHAN[0]) * (n - 1)))          # goc (do) quanh ong -> so cot


def noi_khan(P, C, Pn, Cn, them=36, g0=-22, g1=196, sau=.030):
    """Khau cuon trong (P) vao duoi cuon ngoai (Pn): bo phan mep cuon trong quap xuong giap (goc < g0), thay bang mot tam noi vong qua khe va luon `sau` met vao trong long cuon ngoai, de khong con khe ho nhin thay vien vang giap nguc. Tra ve P moi va duong khau S (m, 3) tren suon cuon ngoai."""
    m = len(P); j0, j1 = cot_khan(g0), cot_khan(g1); Q = P[:, j0]; j = np.argmin(((Q[:, None] - Pn[None, :, j1]) ** 2).sum(-1), 1).astype(float); j = np.maximum.accumulate(_muot(m, 5.) @ j); lay = lambda A: np.stack([np.interp(j, np.arange(len(A)), A[:, i]) for i in range(3)], 1); S, Tm = lay(Pn[:, j1]), lay(Cn)
    d = Tm - S; l = np.linalg.norm(d, axis=1, keepdims=True); E = S + d / l * np.minimum(sau, .85 * l); t0 = nm(P[:, j0 + 2] - Q); L = np.linalg.norm(Q - E, axis=1)[:, None]; t = np.linspace(0, 1, them, False)[None, :, None]; a, b = E[:, None] + (d / l * -.35 * L)[:, None], Q[:, None] - (t0 * .35 * L)[:, None]
    B = (1 - t) ** 3 * E[:, None] + 3 * (1 - t) ** 2 * t * a + 3 * (1 - t) * t * t * b + t ** 3 * Q[:, None]; return np.concatenate([B, P[:, j0:]], 1), S


def khan(t, ten, kieu, ben, o, ml, nl, seed, P, C, S, toi_, song=(0., 0.)):
    """Mot cuon vai tron day (P, C tu be_mat_khan, noi_khan). ben = 1 trai boss, -1 phai (lat qua x). S: duong khau giua hai cuon, quanh no hai cuon dung chung mot trong so. toi_(u, v): do toi them vao mau; song: (lam sang song nep, lam toi ranh nep)."""
    m, n = P.shape[:2]; P, C, S = (A * (ben, 1, 1) for A in (P, C, S)); tam = lambda L: L - phong_C(C, L.shape[0])[:, None]; H, B = dai_duong(C), float(np.mean([dai_duong(P[i]) for i in range(m // 5, m, 20)])); R = Rach(B, B, H, seed); N = _mat_luoi(P); g = _loi(P, N * np.sign((N * tam(P)).sum()), 9.); g = np.tanh(g / (1.2 * g[:, 20:].std())); mau_ = lambda u, v: toi_(u, v) * (1 + lay2(np.where(g > 0, song[0], song[1]) * g, u, v))
    vm = np.r_[0, np.cumsum(np.interp(np.linspace(0, 1, ml - 1), (0, .6, .75, 1), (1, 1, 2, 2.4)))]; ob = tam_vai(t, ten, o, P, R, ml, nl, tam, seed=seed, vm=vm / vm[-1], ban=.35, toi_gau=.05, k=1., soi=.30, mau=("#4B2524", "#1E0E0E", "#693D35"), sau_=2.3, bac=.20, bui_=.15, them=mau_)
    bb = ["spine_03", "clavicle_l" if ben > 0 else "clavicle_r"]; Q = verts(ob); f = lambda Q: .45 * ss(.30, .52, np.abs(Q[:, 0])) * ss(-.45, -.15, Q[:, 1]) * ss(.30, .10, Q[:, 1]); d = np.linalg.norm(Q[:, None] - S[None], axis=2); k = ss(.070, .035, d.min(1)); a = f(Q) * (1 - k) + f(S)[d.argmin(1)] * k; set_weights(ob, bb, np.stack([1 - a, a], 1)); return ob


def phong_C(C, m): return np.stack([np.interp(np.linspace(0, 1, m), np.linspace(0, 1, len(C)), C[:, i]) for i in range(3)], 1)


KHO = dict(        # kho do giua chan: cot (x tren, x duoi, z duoi, dich y)
    chinh=[(-.215, -.10, .34, .015), (-.10, .03, .20, 0), (.03, .15, .12, -.005), (.16, .27, .04, 0), (.275, .36, .22, .015)],
    trai=[(-.175, -.155, .60, -.050), (-.115, -.095, .56, -.058), (-.055, -.045, .64, -.050)],
    phai=[(.205, .245, .46, -.016), (.238, .290, .42, -.048), (.275, .335, .50, -.044)])


DAI_T = np.array([(-.348, 1.462), (-.396, 1.39), (-.429, 1.26), (-.446, .985), (-.449, .92)])          # duong giua (y, z) cua bon dai da truoc; mat sau o +.0042


def sau_dai(P, ho, ho2=None):
    """Day vai ra sau mat trong cua dai da truoc it nhat `ho` met (z .92 .. 1.45), nen nhe nep loi. ho2: khoang ho rieng quanh hai manh gie (|x - .02| > .10)."""
    x, y, z = np.moveaxis(P, -1, 0); lim = np.interp(-z, -DAI_T[:, 1], DAI_T[:, 0]) + .0042 + ho; lim = lim + (0 if ho2 is None else (ho2 - ho) * ss(.13, .17, np.abs(x - .025))); g = y - lim; y2 = lim + np.where(g < .012, .012 * np.exp(np.minimum(g - .012, 0) / .012), g); y = y + (y2 - y) * ss(.84, .93, z)
    bung = np.interp(z, (1.20, 1.25, 1.30, 1.35, 1.40, 1.45), (-.20, -.300, -.346, -.362, -.376, -.381)) + 1.75 * x * x - .005; return np.stack([x, y + np.where(np.abs(x) < .24, np.minimum(bung - y, 0), 0) * ss(1.425, 1.395, z), z], -1)          # nam truoc giap vai o bung duoi (chan_vai); tren z 1.42 khuat sau dai lung


def kho_do(t, ten, kieu, o, ml, nl, seed, nep, gau, m=110, n=60, xe=(), **k):
    yz = np.array([p[1:] for p in LOIN]); tr = ((0, .035, 1.455), *((0, y + .02, z) for y, z in yz[1:])); cot = []
    for a, b, z1, dy in KHO[kieu]:
        c = []
        for s in np.linspace(0, 1, 6): z = 1.452 + (z1 - 1.452) * s; y = np.interp(-z, -yz[::-1, 1][::-1], yz[::-1, 0][::-1]); y = -.337 - .030 * ss(1.44, 1.25, z) + .12 * ss(1.0, .25, z); c.append((a + (b - a) * s ** 1.3, y + dy * ss(0, .25, s), z))
        cot.append(c)
    H = float(np.mean([dai_duong(c) for c in cot])); W0, W1 = (dai_duong([c[i] for c in cot]) for i in (0, -1)); R = Rach(W0 * 1.35, W1 * 1.30, H, seed); R.gau(gau); L = R.W1
    for y in np.arange(.35, H - .15, .13): R.can(R.rong(y) / 2 + .008, y + R.r.uniform(-.05, .05), R.r.uniform(.008, .028), R.r.uniform(.03, .08), R.r.uniform(-.3, .3)); R.can(-R.rong(y) / 2 - .008, y, R.r.uniform(.008, .026), R.r.uniform(.03, .08), 0)
    for a in k.pop("lo", ()): R.thung(*a)
    R.gam(k.pop("gam_", 30), (.006, .022), 2.2, (.35, 1)); R.gam(60, (.003, .008), 2.4, (.25, 1)); U = lambda u, v, a, b, s: perlin(np.stack([u * a, v * b, np.full_like(u, s)], -1), seed)
    day = lambda u, v: 1.33 - .05 * v + .25 * U(u, v, 3.1, .8, 2.2); mam = lambda u, v: (.012 + .016 * v) * np.cos(2 * np.pi * nep * (u + .10 * U(u, v, 2.2, 1.3, 7.7))) * (.7 + 1.1 * U(u, v, 3.3, 1.2, 5.1)); P, G = mo_vai(cot, m, n, day, mam, None, R, gio=(.00008, -.00004, -.0011), rung=.0007, giu=(.10, .16), seed=seed, buoc=(120, 60, 24), lap=16, huong=(0, -1, 0)); P = sau_dai(P, .012, .030) if kieu == "chinh" else sau_dai(P, .013)
    for x, z, a_, b_, g in xe: d = np.hypot(P[..., 0] - x, P[..., 2] - z); i, j = np.unravel_index(np.where(d < .014, P[..., 1], 9 + d).argmin(), d.shape); y = i / (m - 1) * R.H; x = (j / (n - 1) - .5) * R.rong(y); R.can(x, y, a_, b_, g); R.can(x + a_, y - b_ * .5, a_ * .7, b_ * .4, .6)          # vet xe tren mat vai da mo phong (toa do that)
    if kieu == "chinh": return tam_vai(t, ten, o, P, R, ml, nl, (0, -1, 0), [["loin_%02d" % i for i in (1, 2, 3)]], [np.array(LOIN)], ("pelvis", .16), seed=seed, day_=.003, **k), P, R

    def gan_(ob):          # gie nam ngay sau dai da: di theo xuong dai da toi z 1.0, duoi do moi theo kho
        z = verts(ob)[:, 2]; a = ss(.85, 1.0, z); b = ss(.40, .72, z); set_weights(ob, ["skirt_fr" if kieu == "trai" else "skirt_fl", "loin_02", "loin_03"], np.stack([a, (1 - a) * b, (1 - a) * (1 - b)], 1))
    return tam_vai(t, ten, o, P, R, ml, nl, (0, -1, 0), seed=seed, day_=.003, gan_=gan_, **k), P, R


# ================================================================== 6. vay dai da op dong (pteruges), bua kim loai: nuong chung tranh vay 1024
def da_dong(ten="VayDaDong", nau=("#1A150F", "#3A3026", "#6E5D48"), cu=.72, k=.42):
    """Mot vat lieu: thuoc tinh 'vang' = 1 dong vang cu, 0 da thuoc nau den nut ne."""
    n = Nut(ten); c, q = kl._ct(n); x = kl._xuoc(n); D = kl._dong(n, c, q, x, cu, .30, .84); u, w, d = n.noise(14, 6, .62, .4), n.noise(80, 6, .7), n.noise(26, 5, .6, 0., (1, 1, .12)); vn = n.voro(170, "DISTANCE_TO_EDGE"); a, b, e = map(srgb, nau)
    m = n.mix(a, b, n.ramp(n.mix(n.mix(u, w, .35), d, .45), (.36, 0), (.62, 1))); m = n.mix(m, e, n.math("MULTIPLY", c, n.ramp(w, (.35, .35), (.6, .9)))); m = n.mix(m, e, n.math("MULTIPLY", x, .45)); m = n.mix(m, srgb("#0A0705"), n.math("MULTIPLY", n.math("MAXIMUM", q, n.math("MULTIPLY", n.ramp(vn, (0, 1), (.09, 0)), .45)), .85))
    r = n.mix(n.ramp(w, (.3, .56), (.7, .82)), .42, n.math("MULTIPLY", c, .6)); h = n.math("ADD", n.math("MULTIPLY", n.ramp(vn, (0, 0), (.10, 1)), .5), n.math("MULTIPLY", w, .7)); v = n.ramp(n.math("ADD", n.attr("vang"), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(90, 4), .5), .3)), (.38, 0), (.58, 1))
    m, r, mt, h = (n.mix(a_, b_, v) for a_, b_ in zip((m, r, 0., h), D)); m, r, mt = kl._phu(n, m, r, mt, q, .12, .35, None); return n.xong(m, r, mt, h, k, .0014)


def _hinh_dai(L, w, kieu, r):
    """Da giac vien dai (x, s), s = 0 o tren."""
    b = w / 2
    if kieu == "rach": y = np.r_[0, np.sort(r.uniform(.2, .8, 4)), 1]; return np.array([(-b, 0), (b, 0), (b * 1.04, L * .75), *[(b - w * t, L + (r.uniform(-.055, -.02) if i % 2 else r.uniform(-.012, .012))) for i, t in enumerate(y)], (-b * 1.02, L * .7)])
    return np.array([(-b, 0), (b, 0), (b, L - .050), (b * .62, L - .022), (0, L), (-b * .62, L - .022), (-b, L - .050)])


def dai_cao(ten, L, w, kieu, seed, mat, buoc=.0011):
    """Ban cao mot dai vay nam phang: x ngang, z xuong (0 .. -L), -y la mat ngoai. kieu 'truoc': vien vang, o hoa tron tren, mui nhon cham; 'nhon': dai ngan mui nhon op dong; 'rach': dai da dai gau rach."""
    r = np.random.default_rng(seed); V = _hinh_dai(L, w, kieu, r); m, nx = int(L / buoc) + 1, int(w * 1.06 / buoc) + 1; s, xi = np.meshgrid(np.linspace(0, L, m), np.linspace(-1, 1, nx), indexing="ij"); x = xi * w * .53; uv = np.stack([x.ravel(), s.ravel()], 1); d, sc = bien(uv, V); d, sc = d.reshape(m, nx), sc.reshape(m, nx); P3 = np.stack([x, s, 0 * x], -1).reshape(-1, 3); vg = np.zeros((m, nx)); day = .0045
    h = .0012 * fbm(P3, 22, 3, seed=seed).reshape(m, nx) + .0008 * np.cos(x / w * 9.4) * ss(0, .05, s); k = ss(0, .0022, d); hv = lambda u, v, kk: khac(u.ravel(), v.ravel(), kk).reshape(m, nx)
    if kieu != "rach":
        R = vanh(d, .0085, "kep"); h += R * .0034; vg = np.maximum(vg, ss(.10, .3, R)); e = d - .0085; h -= .0011 * np.exp(-((e - .0035) / .0011) ** 2) * (e > 0)
        t0 = L - (.098 if kieu == "truoc" else .088); T = ss(-.001, .001, s - t0 - .012 * np.cos(x / w * 2 * np.pi) * .5) * (d > 0); g = hv(x / (w * .92), (s - t0) / (w * .92), "o") * ss(.004, .009, e) * (s < L - .045); h = np.maximum(h, T * (.0026 + .0022 * g + R * .0026)); vg = np.maximum(vg, T); l = vanh(s - t0 - .006 * np.cos(x / w * 2 * np.pi) + .006, .006); h = np.maximum(h, l * .0050 * (d > .002)); C = [(0, L - .030), (-w * .20, L - .054), (w * .20, L - .054)] if kieu == "truoc" else [(0, L - .032)]
        dd = np.zeros(m * nx)
        for c in C: dd = np.maximum(dd, dinh(uv, [c], .0068 if kieu == "truoc" else .009, 1.))
        dd = dd.reshape(m, nx); h = np.maximum(h, dd * .0072 + (dd > 0) * .0018); vg = np.maximum(vg, dd > 0)
        if kieu == "truoc":         # o hoa ban tron tren cung + hang dinh giua dai
            y0 = .112; s_ = s; s = s - y0; uv0 = uv; uv = uv - (0, y0); yh = .098; O = np.array([(-w * .50, .004), (w * .50, .004), (w * .50, yh - .028), (w * .36, yh - .010), (0, yh), (-w * .36, yh - .010), (-w * .50, yh - .028)]); do, so = bien(uv, O); do, so = do.reshape(m, nx), so.reshape(m, nx); q = ss(-.0004, .0014, do); f = bon_la(x / .024, (s - .052) / .024, 1., 4, math.pi / 4); fl = ss(.12, -.16, f) * (.5 + .5 * np.cos(np.hypot(x, s - .052) / .024 * 9)); fl = np.maximum(fl, np.exp(-(np.abs(f) / .10) ** 2)); nu = dinh(uv, [(0, .052)], .0070).reshape(m, nx)
            hh = q * (.0052 + .0030 * vanh(do, .0065, "hat", so) + .0026 * fl * ss(.006, .010, do) + .0016 * hv(x / w, (s - .004) / w, "o") * ss(.0065, .011, do) * (f > .16)); hh = np.maximum(hh, q * (.0060 + .0055 * np.maximum(nu, 0)) * (nu > 0)); h = np.where(q > .02, np.maximum(h, hh), h); vg = np.maximum(vg, q > .3); s, uv = s_, uv0; yh += y0
            c = [(0, y) for y in np.arange(yh + .032, t0 - .012, .040)]; dd = dinh(uv, c, .0052).reshape(m, nx); h = np.where(np.abs(dd) > 0, h + dd * .0042, h); vg = np.maximum(vg, dd > 0)
        else: dd = dinh(uv, [(0, y) for y in np.arange(.05, t0 - .02, .055)], .0062).reshape(m, nx); h = h + dd * .0046; vg = np.maximum(vg, dd > 0)
    else:
        l = np.minimum(np.abs(np.abs(x) - w * .36), .01); h -= .0013 * np.exp(-(l / .0011) ** 2) * (s < L * .82); h += .0014 * vanh(np.abs(np.abs(x) - w * .36) - .0025, .0022) * (np.sin(s / .0052 * np.pi) > -.2) * (s < L * .8); h -= .0024 * np.exp(-((x - w * .1 - .006 * np.sin(s * 40)) / .0016) ** 2) * ss(L * .70, L * .82, s); h += .0016 * fbm(P3 * (1, .25, 1), 60, 3, seed=seed + 3).reshape(m, nx)
    h = h - bua(P3, 30, seed).reshape(m, nx) * -.0007 * (vg > .5); y = -(day + h); y = np.where(d > 0, y * ss(-.0004, .0016, d) ** .5, 0.); Q = np.stack([x, y, -s], -1); c = np.maximum(-d, 0); keep = (d > -buoc * 1.5); i, j = np.nonzero(keep[:-1, :-1] & keep[1:, 1:] & keep[1:, :-1] & keep[:-1, 1:]); f = np.stack([i * nx + j, (i + 1) * nx + j, (i + 1) * nx + j + 1, i * nx + j + 1], 1)
    A, Bk = Q.reshape(-1, 3), np.stack([x, np.where(d > 0, .0042 * ss(0, .002, d) ** .5 + .0006 * fbm(P3, 40, 3, seed=seed + 9).reshape(m, nx), 0.), -s], -1).reshape(-1, 3); v = np.vstack([A, Bk]); f = np.vstack([f, f[:, ::-1] + len(A)]); us, k = np.unique(f, return_inverse=True); o = luoi(ten, v[us], k.reshape(f.shape), mat); vv = np.r_[vg.ravel(), 0 * vg.ravel()][us]; paint(o, "vang", vv); kh = np.r_[(1 - ss(.0, .006, d)).ravel() * 0, 0 * d.ravel()][us]; mon(o, canh=.42, them=kh); return o, V


def dai_low(ten, L, w, kieu, V, tho=False):
    """Ban low: tiet dien 5 diem (hai mep, song giua, hai mep sau), UV rieng: mat truoc + canh, mat sau thu nho."""
    s = np.array([0, .06, .11, .17, .215, .30, .38, L - .050, L - .022, L]) if kieu == "truoc" else np.array([0, L * .3, L * .62, L - .050, L - .022, L]) if kieu == "nhon" else np.array([0, L * .2, L * .4, L * .6, L * .76, L - .075]); s = np.unique(np.clip(s, 0, L)); b = np.full(len(s), w / 2) if kieu == "rach" else np.interp(s, (0, L - .050, L - .022, L), (w / 2, w / 2, w * .31, w * .04)); b = b + .0015; F_, B_ = -.0082, .0040; X, U_ = [], []
    for i, (a, z) in enumerate(zip(b, s)):
        for x, y, u in ((-a, .0010, -a - .006), (-a * .95, F_ * .85, -a), (0, F_ * 1.12, 0), (a * .95, F_ * .85, a), (a, .0010, a + .006)): X.append((x, y, -z)); U_.append((u, -z))
        for x in (-a, a): X.append((x, B_, -z)); U_.append((x * .30, -z))
    f, uv = [], []; ds = w / 2 + .010 + w * .15 + .006
    for i in range(len(s) - 1):
        o = i * 7
        for j in range(4): q = (o + j, o + 7 + j, o + 8 + j, o + 1 + j); f.append(q); uv += [U_[k] for k in q]
        q = (o + 6, o + 13, o + 12, o + 5); f.append(q); uv += [(U_[k][0] + ds, U_[k][1]) for k in q]
        for q, d_ in (((o + 5, o + 12, o + 7, o), 1), ((o + 4, o + 11, o + 13, o + 6), -1)): f.append(q); r_ = U_[o + (0 if d_ > 0 else 4)][0]; uv += [(r_ - d_ * (.0015 if k % 7 > 4 else 0), U_[k][1]) for k in q]          # thanh ben noi mat truoc voi mat sau
    if kieu == "rach":          # gau rang cua
        Z = V[2:-1][::-1]; Z = Z[1:-1] if len(Z) > 5 else Z; o = (len(s) - 1) * 7; K = len(Z); i0 = len(X); fr = [o + 1, o + 2, o + 3]
        for x, z in Z: X += [(x * 1.02, F_ * .8, -z - .001), (x * 1.02, B_, -z - .001)]; U_ += [(x, -z - .001), (x * .30, -z - .001)]
        cb = lambda k: min(int(k / (K - 1) * 2.999), 2)
        for k in range(K - 1):
            a, b_, p, q = cb(k), cb(k + 1), i0 + 2 * k, i0 + 2 * k + 2; f.append((fr[a], p, q)); uv += [U_[t] for t in f[-1]]
            if b_ != a: f.append((fr[a], q, fr[b_])); uv += [U_[t] for t in f[-1]]
            bk = [o + 5, o + 6]; a2, b2 = int(k >= K / 2 - .5), int(k + 1 >= K / 2 - .5); f.append((q + 1, p + 1, bk[a2])); uv += [(U_[t][0] + ds, U_[t][1]) for t in f[-1]]
            if a2 != b2: f.append((q + 1, bk[a2], bk[b2])); uv += [(U_[t][0] + ds, U_[t][1]) for t in f[-1]]
            f.append((p, p + 1, q + 1, q)); uv += [U_[p], (U_[p][0], U_[p][1] - .0015), (U_[q][0], U_[q][1] - .0015), U_[q]]          # dai UV hep cho canh dai
        for t in ((o, i0, o + 1), (o + 3, i0 + 2 * K - 2, o + 4)): f.append(t); uv += [U_[k] for k in t]          # kin khe giua mep vat va rang ngoai cung
        for a, b, g in ((o, o + 5, i0), (o + 6, o + 4, i0 + 2 * K - 2)): t = b == o + 5; e = (U_[a] if t else U_[b], U_[g]); d_ = -.0015 if t else .0015; e2 = [(x + d_, z) for x, z in e]; f.append((a, b, g + 1, g) if t else (a, b, g, g + 1)); uv += [e[0], e2[0], e2[1], e[1]] if t else [e2[0], e[0], e[1], e2[1]]
    o = mesh(ten, X, f, None, uv=uv); o["rong_uv"] = ds + w * .15 + w / 2 + .0075; return o


def op_cao(ten, W, H, mat, buoc=.0011):
    """Dai op da ba thuy vien vang nam ngay duoi dai lung, che chan cac dai vay. x -W/2..W/2, z 0..-H."""
    m, nx = int(H * 1.04 / buoc) + 1, int(W * 1.02 / buoc) + 1; s, x = np.meshgrid(np.linspace(0, H * 1.03, m), np.linspace(-W * .51, W * .51, nx), indexing="ij"); V = vien_op(W, H); uv = np.stack([x.ravel(), s.ravel()], 1); d, sc = bien(uv, V); d, sc = d.reshape(m, nx), sc.reshape(m, nx); P3 = np.stack([x, s, 0 * x], -1).reshape(-1, 3); R = vanh(d, .0085, "kep"); h = R * .0036 + .0012 * fbm(P3, 20, 3, seed=5).reshape(m, nx); e = np.abs(np.abs(x) - W * .17); h -= .003 * np.exp(-(e / .0016) ** 2); R2 = np.exp(-((e - .005) / .0022) ** 2); h += R2 * .0026; g = khac((x / .11).ravel(), ((s - H * .30) / .11).ravel(), "day").reshape(m, nx) * ss(.010, .016, d) * ss(.008, .012, e); h += g * .0030; vg = np.maximum(np.maximum(ss(.1, .3, R), ss(.3, .6, R2)), ss(.12, .3, g))
    y = np.where(d > 0, -(.0045 + h) * ss(-.0004, .0016, d) ** .5, 0.); keep = d > -buoc * 1.5; i, j = np.nonzero(keep[:-1, :-1] & keep[1:, 1:] & keep[1:, :-1] & keep[:-1, 1:]); f = np.stack([i * nx + j, (i + 1) * nx + j, (i + 1) * nx + j + 1, i * nx + j + 1], 1); us, k = np.unique(f, return_inverse=True); o = luoi(ten, np.stack([x, y, -s], -1).reshape(-1, 3)[us], k.reshape(f.shape), mat); paint(o, "vang", vg.ravel()[us]); return mon(o, canh=.05)


def vien_op(W, H, n=14):
    t = np.linspace(0, 1, n); a = lambda x0, x1, h0, h1: np.stack([x0 + (x1 - x0) * t, h0 + (h1 - h0) * np.sin(np.pi * t) ** .8], 1); b = W * .17; return np.vstack([[(-W / 2, 0), (W / 2, 0)], a(W / 2, b, H * .66, H * .90), a(b, -b, H * .74, H), a(-b, -W / 2, H * .66, H * .90)])


def op_low(ten, W, H):
    V = vien_op(W, H)[2:]; x = np.r_[np.linspace(-W / 2, -W * .17, 5), np.linspace(-W * .17, W * .17, 7)[1:-1], np.linspace(W * .17, W / 2, 5)]; k = np.argsort(V[:, 0], kind="stable"); y = np.interp(x, V[k, 0], V[k, 1]) + .0015; X, U_, f, uv = [], [], [], []
    for a, b in zip(x, y): X += [(a, -.0055, 0), (a, -.0075, -b * .6), (a, -.0065, -b), (a, .002, -b)]; U_ += [(0, a), (b * .6, a), (b, a), (b + .006, a)]
    for i in range(len(x) - 1):
        for j in range(3): q = (i * 4 + j, i * 4 + j + 1, i * 4 + j + 5, i * 4 + j + 4); f.append(q); uv += [U_[t] for t in q]
    return mesh(ten, X, f, None, uv=uv)


def dat_uv(o, cell, S=1024, vien=3):
    """Dat dao UV (don vi met, x tu -..+, y tu 0 xuong) vao o `cell` (x, y, rong, cao) px cua tranh S."""
    n = len(o.data.loops); u = np.empty(n * 2, F4); L = o.data.uv_layers[0].data; L.foreach_get("uv", u); u = u.reshape(-1, 2); a, b = u.min(0), u.max(0); k = min((cell[2] - 2 * vien) / (b[0] - a[0]), (cell[3] - 2 * vien) / (b[1] - a[1])); u = ((u - a) * k + (cell[0] + vien, cell[1] + vien)) / S; L.foreach_set("uv", u.astype(F4).ravel()); print("    uv %-12s %.0f px/m" % (o.name, k)); return o


DAI_LUNG = (.440, .350)          # elip (x, y - .02) nam giua hai thanh dai lung (do tu phan nguc): dau dai da luon vao khe nay


def luon_dai(q, tren, u0, u1):
    """Noi dau tren dai da (vong dinh dau tien) len hai vong nua o vi tri tren[0], tren[1] (moi vong (k, 3) theo thu tu dinh). UV guong lai quanh dau dai: u0, u1 = phan cua doan UV dau tien dung o vong cu va vong noi thu nhat (bo vien ngang o dau dai)."""
    b = bmesh.new(); b.from_mesh(q.data); b.verts.ensure_lookup_table(); b.faces.ensure_lookup_table(); L = b.loops.layers.uv.active; k = len(tren[0]); V = [[b.verts.new(p) for p in R] for R in tren]
    for f in [f for f in b.faces if sum(v.index < k for v in f.verts if v.index >= 0) == 2 and len(f.verts) == 4]:
        l = list(f.loops); i = next(i for i in range(4) if l[i].vert.index < k and l[(i + 1) % 4].vert.index < k); a, c, d, e = (l[(i + j) % 4] for j in range(4)); at, ct, cb, ab = (x[L].uv.copy() for x in (a, c, d, e)); g = lambda t, m, u: t + (m - t) * u; a[L].uv, c[L].uv = g(at, ab, u0), g(ct, cb, u0); duoi = (a.vert, c.vert); ud = u0
        for R, ut in zip(V, (u1, u0)):
            t_ = (R[a.vert.index], R[c.vert.index]); n = b.faces.new((t_[0], t_[1], duoi[1], duoi[0])); n.smooth, n.material_index = f.smooth, f.material_index
            for x, uv in zip(n.loops, (g(at, ab, ut), g(ct, cb, ut), g(ct, cb, ud), g(at, ab, ud))): x[L].uv = uv
            duoi, ud = t_, ut
    b.to_mesh(q.data); b.free(); q.data.update(); return q


def treo(o, ten, C, ngoai, xuong, luon=None):
    """Ban sao cua dai phang o, uon theo duong C (tu tren xuong), mat truoc quay ve `ngoai` (vec hoac (k, 3)). luon: (do lech ban kinh, u0, u1) noi them dau tren luon vao sau dai lung toi z 1.60, xem luon_dai."""
    q = copy(o, ten); P = verts(q); C = np.asarray(C, float); L = dai_duong(C); D = deu(C, 60); s = -P[:, 2] / (-P[:, 2]).max() * L; T = nm(np.gradient(D, axis=0)); Ng = np.broadcast_to(np.atleast_2d(np.asarray(ngoai, float)), (1, 3)) if np.ndim(ngoai) == 1 else np.asarray(ngoai, float); O = np.repeat(Ng, 60, 0) if len(Ng) == 1 else spline(Ng, 60); O = nm(O - T * (O * T).sum(1)[:, None]); W = np.cross(T, O)
    lay = lambda A: np.stack([np.interp(s, np.linspace(0, L, 60), A[:, i]) for i in range(3)], 1); q.data.vertices.foreach_set("co", (lay(D) + lay(W) * -P[:, :1] * 1. - lay(O) * P[:, 1:2]).astype(F4).ravel()); q.data.update()
    if luon:
        k = P[:, 2] > -1e-5; assert k.sum() == 7 and k[:7].all(), ten; g = math.atan2(D[0][1] - .02, D[0][0]); rk = 1 / math.hypot(math.cos(g) / DAI_LUNG[0], math.sin(g) / DAI_LUNG[1]) + luon[0]
        luon_dai(q, [np.array((math.cos(g) * r, .02 + math.sin(g) * r, z)) - W[0] * P[:7, :1] - O[0] * P[:7, 1:2] for r, z in ((rk + .004, 1.552), (rk, 1.600))], *luon[1:])
    return rigid(q, xuong)


def bua_cao(mat, kieu="chuong"):
    """Bua treo cao ~.055 m, goc o khoen: 'chuong' hinh giot co ganh doc, 'xu' dong bai tron cham thap tu, 'nanh' nanh boc kim loai."""
    k = Khoi((-.020, -.056, -.014), (.020, .018, .014), .0008, doi=False); k.ham(lambda P: np.hypot(np.hypot(P[..., 0], P[..., 1] - .008) - .0062, P[..., 2]) - .0017, (-.01, -.002, -.004), (.01, .018, .004), .001)
    if kieu == "chuong": k.cau((0, -.006, 0), (.0070, .0070, .0070), k=.003); k.ham(lambda P: np.hypot(P[..., 0], P[..., 2]) - (.0062 + .0062 * ss(-.004, -.030, P[..., 1])) * (1 + .06 * np.cos(8 * np.arctan2(P[..., 2], P[..., 0]))) + np.maximum(np.abs(P[..., 1] + .018) - .013, 0), (-.016, -.034, -.014), (.016, -.002, .014), .002); k.ham(lambda P: np.hypot(np.hypot(P[..., 0], P[..., 2]) - .0118, P[..., 1] + .030) - .0019, (-.016, -.034, -.014), (.016, -.026, .014), .001); k.cau((0, -.034, 0), (.0045, .0060, .0045), k=.001)
    elif kieu == "xu":
        r = lambda P: np.hypot(P[..., 0], P[..., 1] + .017); k.ham(lambda P: np.maximum(r(P) - .0165, np.abs(P[..., 2]) - .0021), (-.019, -.036, -.006), (.019, .002, .006), .001); k.ham(lambda P: np.hypot(r(P) - .0158, P[..., 2]) - .0025, (-.0195, -.0365, -.006), (.0195, .0025, .006), .001)
        k.ham(lambda P: np.maximum(np.maximum(np.minimum(np.maximum(np.abs(P[..., 0]) - .0019, np.abs(P[..., 1] + .017) - .0115), np.maximum(np.abs(P[..., 1] + .0145) - .0019, np.abs(P[..., 0]) - .0075)), r(P) - .013), np.abs(P[..., 2]) - .0040), (-.014, -.032, -.006), (.014, -.002, .006), .0008)
    else:
        k.cau((0, -.004, 0), (.0072, .0062, .0072), k=.002); k.ham(lambda P: np.hypot(np.hypot(P[..., 0], P[..., 2]) - .0072, P[..., 1] + .009) - .0016, (-.012, -.014, -.012), (.012, -.004, .012), .001)
        t = lambda P: np.clip((-P[..., 1] - .006) / .044, 0, 1); k.ham(lambda P: (np.hypot(P[..., 0] - .0085 * t(P) ** 2, P[..., 2]) - .0066 * (1 - t(P) ** 1.7) * (1 + .05 * np.cos(5 * np.arctan2(P[..., 2], P[..., 0])))) * .8, (-.012, -.052, -.010), (.018, -.004, .010), .002)
    v, q = k.mang(); o = luoi("bua_c", np.stack([v[:, 0], -v[:, 2], v[:, 1]], 1), q, mat); N = normals(o); P = verts(o)
    if (N[:, 0] * P[:, 0]).sum() < 0: o.data.flip_normals()
    mon(o); return o


def day_bua(ten, C, r=.0032, cell=(500, 560, 26, 150), S=1024, n=5, canh=3):
    """Soi day da toi treo bua: ong mong doc C (r co the la n ban kinh: that nut), UV nam trong vung da tron cua dai C1 tren tranh vay."""
    o = tube(ten, deu(C, n), r, canh, caps=False); n = len(o.data.loops); u = np.empty(n * 2, F4); L = o.data.uv_layers[0].data; L.foreach_get("uv", u); u = u.reshape(-1, 2); u[:, 1] /= max(u[:, 1].max(), 1e-6); L.foreach_set("uv", ((u * (cell[2], cell[3]) + cell[:2]) / S).astype(F4).ravel()); return o


BUA = [      # ba cum bua ban, lech nhau, buoc nut vao mep vet rach nhu anh chinh: (moc x, z; [(goc nghieng do, + sang phai anh; do dai day; [(khoang doc day 0..1, kieu, ti le)])])
    ((-.112, .765), [(-14, .070, [(1., "G2", .90)]), (11, .120, [(.50, "G3", .80), (1., "G", 1.00)])]),
    ((-.012, .812), [(19, .155, [(.30, "G", .85), (.62, "G2", 1.05), (1., "G3", 1.10)]), (3, .100, [(1., "G", 1.10)]), (-13, .055, [(1., "G3", .80)])]),
    ((.176, .788), [(11, .230, [(.24, "G2", .80), (.50, "G3", 1.05), (.72, "G", .85), (1., "G2", 1.10)]), (-12, .105, [(1., "G", .95)])])]
DAI_SUA = {      # dai da ngoai cung hai ben (lop, so thu tu): (tam x, y va huong mat ngoai x, y) tai nam muc cao, nam op theo mat dui thay vi lun vao ong quan
    (0, 10): [(-.441, .125, -.97, .23), (-.455, .150, -.85, .50), (-.470, .178, -.75, .65), (-.519, .206, -.62, .78), (-.530, .213, -.62, .78)],
    (0, 0): [(.441, .125, .97, .23), (.450, .138, .95, .30), (.474, .150, .92, .40), (.516, .160, .90, .44), (.540, .166, .90, .44)],
    (1, 9): [(-.449, .163, -.97, .23), (-.452, .188, -.85, .50), (-.460, .215, -.75, .65), (-.484, .230, -.68, .73), (-.504, .243, -.62, .78)]}


def lam_vay(kho=(), kho_luoi=None):
    M = da_dong(); M2 = da_dong("VayDa", ("#1D140F", "#443426", "#755E48")); D_ = dong("BuaDong", cu=1., xanh=.55, sang=.32, ban=.75); dat_ = []; cao = []; low = {}          # ban phang: xep cach nhau .3 m doc truc x roi nuong mot lan
    S = [("A1", .515, .080, "truoc", M, (0, 314, 206, 710)), ("A2", .515, .080, "truoc", M, (206, 314, 206, 710)), ("B1", .300, .078, "nhon", M2, (0, 0, 176, 312)), ("B2", .300, .078, "nhon", M2, (178, 0, 176, 312)), ("C1", .560, .082, "rach", M2, (414, 250, 200, 774)), ("C2", .560, .082, "rach", M2, (616, 250, 200, 774))]
    for i, (n, L, w, kieu, m, cell) in enumerate(S): o, V = dai_cao("cao_" + n, L, w, kieu, 40 + i, m); l = dai_low("low_" + n, L, w, kieu, V); dat_uv(l, cell); cao.append(o); low[n] = l; [q.data.transform(Matrix.Translation((i * .3, 0, 0))) for q in (o, l)]
    for i, (n, fn, m, t, cell) in enumerate((("G", "chuong", D_, 56, (818, 520, 204, 166)), ("G2", "xu", D_, 52, (818, 688, 204, 166)), ("G3", "nanh", D_, 48, (818, 856, 204, 166)))):
        o = bua_cao(m, fn); l = lowpoly(o, t, "low_" + n); l.data.materials.clear(); unwrap(l, 70, .01); dat_uv(l, cell); cao.append(o); low[n] = l; [q.data.transform(Matrix.Translation(((6 + i) * .3, 0, 0))) for q in (o, l)]
    o = op_cao("cao_O", .44, .115, M); l = op_low("low_O", .44, .115); dat_uv(l, (818, 0, 204, 518)); cao.append(o); low["O"] = l; [q.data.transform(Matrix.Translation((3., 0, 0))) for q in (o, l)]
    ten = list(low); A = join([low[n] for n in ten], "vay_nuong"); bake(A, cao, "vay", 512 if THO else 1024, cage=.009)
    if "--phang" in sys.argv: shoot("_choang_phang", px=1500, center=(1.0, 0, -.25), width=2.5, dir=(0, -1, .02), only=[A]); shoot("_choang_phang_c", px=1500, center=(1.0, 0, -.25), width=2.5, dir=(0, -1, .02), only=cao)
    for o in cao: o.hide_render = True
    g = {}; XV = {n: 3. if n == "O" else i * .3 for i, n in enumerate(ten)}
    for i, n in enumerate(ten):
        q = copy(A, "m_" + n); b = bmesh.new(); b.from_mesh(q.data); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[v for v in b.verts if abs(v.co.x - XV[n]) > .28 * (1 if n == "O" else .5)], context="VERTS"); b.to_mesh(q.data); b.free(); q.data.transform(Matrix.Translation((-XV[n], 0, 0))); g[n] = q
    A.hide_render = True; R = []; e_ = lambda a, k, b=.485: np.array([.455 * k * np.cos(a), .02 + b * k * np.sin(a)])
    for i, (x, x1, zt, n) in enumerate(((-.150, -.172, .985, "A1"), (-.043, -.050, .945, "A2"), (.072, .082, .940, "A1"), (.182, .212, .975, "A2"))): R.append(treo(g[n], "choang_vay_t%d" % i, [(x, DAI_T[0, 0], 1.462), (x, DAI_T[1, 0], 1.39), (x + (x1 - x) * .4, DAI_T[2, 0], 1.26), (x1, DAI_T[3, 0], zt)], (x * .8, -1, 0), "skirt_fr" if x < 0 else "skirt_fl"))
    q = copy(g["O"], "choang_vay_op"); deform(q, lambda P, N: np.stack([P[:, 0] + .018, -.381 + .30 * P[:, 0] ** 2 + P[:, 1] - .058 * ss(.01, -.11, P[:, 2]), 1.440 + P[:, 2] + .15 * P[:, 0] ** 2], 1)); a = ss(-.05, .08, verts(q)[:, 0]); R.append(set_weights(q, ["skirt_fr", "skirt_fl"], np.stack([1 - a, a], 1)))
    r = np.random.default_rng(8)
    for lop, k0, n_, goc, zd, ts in ((0, .0, 11, (14, 166), .875, ("C1", "C2")), (1, .035, 10, (20, 160), 1.150, ("B1", "B2"))):
        for i in range(n_):
            a = math.radians(goc[0] + (goc[1] - goc[0]) * (i + .5 * lop * 0) / (n_ - 1)); z1 = zd + r.uniform(-.045, .035); t = np.array([1.0, 1.02, 1.05, 1.12, 1.22 + r.uniform(-.02, .03)]) + k0; C = [(*e_(a + .010 * j * r.uniform(-1, 1), kk, b), z) for j, (kk, b, z) in enumerate(zip(t, (.435, .480, .485, .485, .485), (1.495, 1.435, 1.36, 1.22 if lop == 0 else 1.28, z1)))]; O = (np.cos(a) / .455, np.sin(a) / .485, 0); xb = C[2][0]
            if (lop, i) in DAI_SUA: C, O = [(q[0], q[1], c[2]) for q, c in zip(DAI_SUA[lop, i], C)], [(q[2], q[3], 0) for q in DAI_SUA[lop, i]]
            R.append(treo(g[ts[i % 2]], "choang_vay_%d%02d" % (lop, i), C, O, "skirt_bl" if xb > .17 else "skirt_br" if xb < -.17 else "skirt_b", (-.006, .05, .50) if lop == 0 else (.006, .13, .47)))
    if kho:          # day treo bua o mep kho do: moc phai nam tren vai that (xet ca duong rach), bua ap mat ngoai vai, trong so theo vai
        Q = np.vstack([verts(o) for o in kho]); W_ = []; nh = ["loin_01", "loin_02", "loin_03", "pelvis", "skirt_fr", "skirt_fl"]
        for o in kho: w = np.zeros((len(o.data.vertices), 6)); t = {x.index: nh.index(x.name) for x in o.vertex_groups}; [w.__setitem__((v.index, t[e.group]), e.weight) for v in o.data.vertices for e in v.groups]; W_.append(w)
        W_ = np.vstack(W_)
        Pk, Rk = kho_luoi; vk, uk = np.meshgrid(np.linspace(0, 1, Pk.shape[0]), np.linspace(0, 1, Pk.shape[1]), indexing="ij"); Dk = Rk.D((uk - .5) * Rk.rong(vk * Rk.H), vk * Rk.H)

        def mat(x, z, rong=.016):          # (y mat ngoai cung quanh (x, z), khoang cach toi mep rach)
            d = np.hypot(Pk[..., 0] - x, Pk[..., 2] - z); k = (d < rong) & (Dk > 0); i = np.unravel_index(d.argmin(), d.shape); y = [Pk[..., 1][k].min()] if k.any() else []; y += [h[1].y for f in (-rong, 0, rong) for o in kho if o.name != "choang_kho" for h in (o.ray_cast((x + f, -2., z), (0, 1, 0)),) if h[0]]; return (min(y) if y else None), float(Dk[i]) if d.min() < .03 else -1.
        da = g["G"].data.materials[0]
        for (x, z), day_ in BUA:
            d = np.hypot(Pk[..., 0] - x, Pk[..., 2] - z) + 9. * ((Dk < .002) | (Dk > .010)); i = np.unravel_index(d.argmin(), d.shape); vs = []          # nut buoc vao mep vet rach gan nhat
            if d[i] < .035: x, z = Pk[i][0], Pk[i][2]
            y0 = mat(x, z)[0] - .004; p0 = np.array([x, y0, z])
            for v, rr in (([(-.011, 0, .003), (0, -.004, 0), (.010, 0, -.004)], (.0038, .0074, .0086, .0072, .0030)), ([(.002, .004, .024), (-.003, -.007, .004), (.004, -.007, -.006), (.013, -.003, -.030)], (.0030, .0044, .0052, .0036, .0012))): vs.append(day_bua("choang_bua", p0 + np.array(v), np.array(rr), canh=5))
            for nh_, (goc, L, ds) in enumerate(day_):
                g_ = math.radians(goc); C, yt = [], y0
                for t in np.linspace(0, 1, 9): xt, zt = x + L * t * math.sin(g_) + .006 * np.sin(t * 5 + nh_ * 2) * t, z - L * t * math.cos(g_); y, _ = mat(xt, zt); y = (y if y is not None and y < yt + .03 else yt) - (0 if y is None else .006 + .004 * nh_); yt = yt + (y - yt) * (.6 if t else 0); C.append((xt, yt, zt))
                C = np.array(C); C[:, 1] = np.minimum(C[:, 1], np.convolve(np.pad(C[:, 1], 1, mode="edge"), (.25, .5, .25), "valid")); D = deu(C, 60); vs.append(day_bua("choang_bua", C))
                for t, kieu, tl in ds:
                    p = D[int(t * 59)] + (0, -.004, -.002); q = copy(g[kieu], "choang_bua"); q.data.transform(Matrix.Translation(p) @ Matrix.Rotation(-g_ * .6 + math.radians(r.uniform(-16, 16)), 4, "Y") @ Matrix.Rotation(math.radians(r.uniform(-45, 45)), 4, "Z") @ Matrix.Scale(tl, 4)); vs.append(q)
            for q in vs:
                if q.data.materials[:] != [da]: q.data.materials.clear(); q.data.materials.append(da)
                V_ = verts(q); k = np.argsort(np.linalg.norm(Q - V_.mean(0), axis=1))[:4]; w = W_[k].mean(0); R.append(set_weights(q, nh, np.repeat(w[None] / w.sum(), len(V_), 0)))
    for q in g.values(): bpy.data.objects.remove(q)
    bpy.data.objects.remove(A); [bpy.data.objects.remove(o) for o in cao]; return R


def xuong_ao(ob):
    """Ao bi buoc vao lung o hang day thung: tren z 1.62 cung theo spine_03, chuyen dan sang cape_*_02 o z 1.62 .. 1.35, phan bay theo cape_*_03 / 04."""
    P = verts(ob); x, z = P[:, 0], P[:, 2]; K = [np.array(CAPE[k]) for k in "abcde"]; bx = np.stack([np.interp(-z, -k[:, 2], k[:, 0]) for k in K], 1); f = np.array([np.interp(a, b, np.arange(5)) for a, b in zip(x, bx)]); s = ss(1.33, 1.63, z); W, ten = [s], ["spine_03"]
    for i, k in enumerate(K):
        g = np.interp(-z, -(k[1:, 2] + k[:-1, 2])[1:] / 2, (1, 2, 3)); wc = np.clip(1 - np.abs(f - i), 0, 1) * (1 - s)
        for j in (1, 2, 3): ten.append("cape_%s_%02d" % ("abcde"[i], j + 1)); W.append(wc * np.clip(1 - np.abs(g - j), 0, 1))
    W = np.stack(W, 1); np.put_along_axis(W, np.argsort(-W, 1)[:, 4:], 0, 1); W[W < .02] = 0; W /= W.sum(1, keepdims=True); return set_weights(ob, ten, W)


def vat_rach_khe(t, P, o):
    """Manh vai lat ra o mep duoi khe rach, ru xuong ngoai mat ao ngay duoi canh cung, thay mat trong toi."""
    m, n = 40, 26; q = P.reshape(-1, 3); s, a = np.meshgrid(np.linspace(0, 1, m), np.linspace(-1, 1, n), indexing="ij"); x0, z0 = .506 + .036 * a, 1.760 - .023 * a; X = x0 + .020 * s + .007 * np.sin(s * 5 + 1) * s - .012 * a * s; Z = z0 + .010 - .135 * s * (1 - .12 * a)
    Y = np.array([q[np.argsort((q[:, 0] - i) ** 2 + (q[:, 2] - min(k, l - .010)) ** 2)[:6], 1].max() for i, k, l in zip(X.ravel(), Z.ravel(), z0.ravel())]).reshape(m, n); Y = np.einsum("ij,jk,lk->il", _muot(m, 3.), Y, _muot(n, 3.)); G = np.stack([X, Y + .005 + .014 * np.sin(np.pi * np.minimum(s * 1.25, 1)) ** .8 + .007 * np.cos(a * 4.4 + 1.5 * s) * ss(.1, .6, s), Z], -1)
    R = Rach(.080, .080, .145, 9); R.gau([(-.1, .08, .08), (.12, .045, .08), (.44, .0, .085), (.74, .045, .07), (.94, .015, .07), (1.12, .08, .08)]); R.gam(8, (.003, .008), 2., (.2, 1)); return tam_vai(t, "choang_vat", o, G, R, 7, 5, (0, 1, 0), seed=41, mau=("#4A2B29", "#241513", "#6A463F"), gan_=lambda ob: rigid(ob, "spine_03"), xo=.004, soi=.3, ban=.6, toi_gau=.3)


def lam_ao(t, t2, m=230, n=320):
    """Ao choang: hai mat (tranh ngoai t, tranh trong t2) va manh lat o khe rach. Tra ve P, K, R, [vat]."""
    t0 = time.time(); P, K = ao_choang(m, n); R = RachAo(P, K, *KT_AO); print("ao choang %.0fs, vai rong %.2f / %.2f cao %.2f" % (time.time() - t0, R.W0, R.W1, R.H)); sang_ = lambda u, v: ss(.62, 1.22, lay2(P[..., 0], u, v)) * ss(1.45, .95, lay2(P[..., 2], u, v)) * ss(8.95, 8.2, lay2(K, u, v)); goc_ = lambda u, v: ss(8.6, 9.2, lay2(K, u, v)) * ss(1.10, .85, lay2(P[..., 2], u, v)); ub = float(np.mean([np.interp(8.1, k, np.linspace(0, 1, n)) for k in K[m // 3:]])); q = np.linspace(0, 1, 400); w = np.r_[0, np.cumsum(1 + .75 * ss(ub - .05, ub + .05, q[1:]))]; un = np.interp(np.linspace(0, w[-1], 76), w, q)          # tam ben suon nhieu nep hep: cot luoi low day hon
    V = tam_vai(t, "choang_ao", (0, 0, 1, 1), P, R, 53, 76, (0, 1, 0), un=un, bo=lambda P: (P[:, 2] > 1.74) & (P[:, 0] > -.44) & (P[:, 0] < .34), seed=11, trong=(0, .66, .56, .34), t2=t2, ham=ve_ao, gan_=xuong_ao, xo=.004, soi=.3, bac=.12, doi_trong=lambda u, v: np.maximum(sang_(u, v), goc_(u, v)), them=lambda u, v: 1 + .22 * ss(.55, .92, v) + .42 * sang_(u, v)); print("ve ao %.0fs" % (time.time() - t0))
    return P, K, R, V + [vat_rach_khe(t2, P, (.905, .665, .09, .16))]


def lam_khan(t2):
    """Hai cuon khan moi ben, trai phai khac nhau; cuon trong khau vao duoi cuon ngoai."""
    V = []
    for ben, on, sn, nn, xn, ot, st, nt, xt in ((1, (.285, 0, .188, .655), 21, 3.0, .55, (.665, 0, .163, .655), 22, 2.4, .45), (-1, (.475, 0, .188, .655), 27, 3.5, -.50, (.832, 0, .163, .655), 29, 2.1, -.60)):
        Pn, Cn = be_mat_khan("ngoai", sn, nn, xn); Pt, Ct = be_mat_khan("trong", st, nt, xt); Pt, S = noi_khan(Pt, Ct, Pn, Cn); b = "l" if ben > 0 else "r"; goc = np.linspace(*GOC_KHAN, 150); un = np.linspace(0, 1, Pt.shape[1]); gt = np.r_[np.linspace(-90, -22, 36, False), goc[-(Pt.shape[1] - 36):]]
        toi_n = lambda u, v: 1 - .34 * ss(140, 215, np.interp(u, np.linspace(0, 1, 150), goc)); toi_t = lambda u, v: (.70 if ben < 0 else 1.24) * (1 - .40 * ss(-22, -60, np.interp(u, un, gt))) * (1 - .86 * ss(115, 205, np.interp(u, un, gt)))          # ben trai boss nam trong bong bom: mau nen sang hon de nhin ra cung mot mau
        V.append(khan(t2, "choang_khan_ngoai_" + b, "ngoai", ben, on, 34, 17, sn, Pn, Cn, S, toi_n)); V.append(khan(t2, "choang_khan_trong_" + b, "trong", ben, ot, 30, 15, st, Pt, Ct, S, toi_t, (.28, .30) if ben < 0 else (.12, .30)))
    return V


def lam_vai():
    k = .25 if THO else 1; t = TamAo("choang", int(4096 * k), int(2048 * k)); t2 = TamVai("choang_phu", int(2048 * (.5 if THO else 1))); V = lam_ao(t, t2, *((150, 210) if THO else (230, 320)))[3]
    V += lam_khan(t2)
    kh = dict(xo=.0045, soi=.30, bac=.24, bui_=.15, sau_=1.25); a, Pk, Rk = kho_do(t2, "choang_kho", "chinh", (0, 0, .280, .655), 27, 17, 31, 4.6, [(-.06, .20, .32), (.16, .08, .40), (.41, .11, .36), (.69, .0, .47), (.90, .15, .36), (1.07, .2, .2)], lo=((.30, .70, .014, .026, 0), (.62, .62, .010, .022, .3), (.52, .80, .012, .02, 0), (.84, .74, .009, .018, 0), (.70, .84, .010, .022, .2), (.20, .78, .012, .020, -.3), (.43, .70, .008, .016, .1)), xe=((-.012, .840, .008, .028, .15), (.176, .815, .007, .026, -.1)), trong=(.565, .665, .115, .330), toi_gau=.55, gam_=14, mau=("#542C29", "#210F0F", "#66403A"), them=lambda u, v: 1.04 + .10 * ss(.4, .8, v) * ss(1.02, .86, v), **kh); V.append(a)
    V.append(kho_do(t2, "choang_kho_t", "trai", (.685, .665, .105, .330), 18, 7, 32, 1.8, [(-.05, .10, .26), (.22, .02, .22), (.52, .08, .26), (.80, .0, .24), (1.06, .1, .2)], n=30, mau=("#46302D", "#1E1212", "#73574E"), gam_=10, **kh)[0]); V.append(kho_do(t2, "choang_kho_p", "phai", (.795, .665, .105, .330), 18, 7, 33, 1.7, [(-.05, .06, .25), (.30, .0, .28), (.60, .09, .30), (.88, .02, .22), (1.06, .1, .2)], n=30, mau=("#54332F", "#301C1B", "#785349"), gam_=10, **kh)[0])
    t.xong(); t2.xong()
    for ten in ("choang", "choang_phu"): p = next(x for x in bpy.data.materials["MB_" + ten].node_tree.nodes if x.type == "BSDF_PRINCIPLED"); p.inputs["Sheen Weight"].default_value = 0.
    q = [o for o in V if o.name in ("choang_ao_t", "choang_vat")]; V = [o for o in V if o not in q] + [join(q, "choang_ao_t")]; return V, (Pk, Rk)


if __name__ == "__main__":
    reset(); O = []
    luoi_kho = None
    if not CHI_VAY: O, luoi_kho = lam_vai()
    if not CHI_VAI: O += lam_vay([o for o in O if o.name.startswith("choang_kho")], luoi_kho)
    if CHUP or THO or "--phang" in sys.argv:
        CO = [p for p in ("nguc", "chan", "tay", "dau", "dao", "lung") if "--ghep" in sys.argv and load_part(p)]; ghost(("choang", "hong", *CO)); d = "_choang_"; [shoot(d + k, k, 1000) for k in ("rear", "front", "the", "side", "tq", "tq2")]
        shoot(d + "khan", px=1200, center=(0, -.4, 2.35), width=1.5, dir=(0, -1, .1)); shoot(d + "vay", px=1100, center=(.05, -.4, .95), width=1.35, dir=(0, -1, .05)); shoot(d + "tqr", "tqr", 1000); shoot(d + "lung", px=1300, center=(.35, 0, 1.25), width=2.7, dir=(0, 1, 0), only=O); shoot(d + "lat", px=1100, center=(.95, 0, 1.2), width=1.9, dir=(0, -1, .05)); shoot(d + "gay", px=1200, center=(0, .3, 2.3), width=1.5, dir=(.15, 1, .25)); 
    if not (CHI_VAI or CHI_VAY):
        for t in ("vay_t", "vay_0", "vay_1", "bua"): q = [o for o in O if o.name.startswith("choang_" + t)]; O = [o for o in O if o not in q] + [join(q, "choang_" + t)]
        finish("choang", O, 23000)
