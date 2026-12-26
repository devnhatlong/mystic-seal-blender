"""Ve tam anh thuc vat (nen trong suot) cho co, la, duong xi, day leo -> plants/atlas.png
Chi can chay lai khi muon doi hinh la:  python blender/seal_path/plants_atlas.py   (can numpy, Pillow, scipy)
O luoi 512 px, toan anh 2048:  hang 0 co | hang 1 co cao, co lun, duong xi | hang 2 canh la | hang 3 thuong xuan, la don, canh kho"""
import math, os, random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage

SS, C = 3, 512          # ve lon gap 3 roi thu nho cho mem canh
R = random.Random(11)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plants", "atlas.png")
STRAW = [(176, 152, 92), (158, 132, 74), (192, 170, 112), (140, 116, 62), (120, 104, 56), (166, 138, 70)]
GREEN = [(104, 104, 52), (92, 96, 50), (122, 116, 60), (78, 84, 44)]
OCHRE = [(142, 102, 52), (126, 88, 44), (158, 122, 66), (108, 76, 42), (134, 110, 60)]
RUST = [(116, 72, 44), (100, 60, 38), (132, 88, 52), (86, 54, 36)]
OLIVE = [(92, 90, 46), (78, 80, 42), (108, 100, 50), (120, 104, 48), (68, 72, 40)]


def tone(c, k):
    return tuple(max(0, min(255, int(v * k))) for v in c) + (255,)


def mix(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


class Cell:
    """Mot o ve; toa do 0..1, goc duoi trai, y huong len."""

    def __init__(self, w=C, h=C):
        self.w, self.h = w, h
        self.im = Image.new("RGBA", (w * SS, h * SS), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)
        self.u = C * SS

    def p(self, x, y):
        return (x * self.u, self.h * SS - y * self.u)

    def poly(self, pts, col):
        self.d.polygon([self.p(*q) for q in pts], fill=col)

    def line(self, pts, w, col):
        self.d.line([self.p(*q) for q in pts], fill=col, width=max(1, int(w * self.u)), joint="curve")

    def shade_under(self, k=.5, r=5):
        """Lop da ve toi di mot chut, de lop ve sau noi len truoc."""
        a = np.asarray(self.im).astype(np.float32)
        a[..., :3] *= k
        self.im = Image.fromarray(a.astype(np.uint8))
        self.d = ImageDraw.Draw(self.im)

    def done(self):
        return self.im.resize((self.w, self.h), Image.LANCZOS)


def blade(c, x, y, ang, L, w, col, droop=0.0, curl=0.0, tip=None, n=22):
    """La co: dai mem, cong dan, rong nhat o 1/4 duoi, co gan giua sang."""
    pts, a = [(x, y)], ang
    for i in range(n):
        t = i / n
        a += (droop * (t ** 1.6) * 2.4 + curl * math.sin(t * 5)) / n
        pts.append((pts[-1][0] + math.sin(a) * L / n, pts[-1][1] + math.cos(a) * L / n))
    tip = tip or mix(col, (206, 186, 130), .45)
    prof = lambda t: w * (.55 + 1.2 * t if t < .3 else .91 * (1 - ((t - .3) / .7) ** 1.7) + .02)
    for i in range(n):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        dx, dy = x1 - x0, y1 - y0
        l_ = math.hypot(dx, dy) or 1
        nx, ny = -dy / l_, dx / l_
        t0, t1 = i / n, (i + 1.35) / n
        x1, y1 = x0 + dx * 1.35, y0 + dy * 1.35
        w0, w1 = prof(t0), prof(min(1, t1))
        k = .42 + .58 * min(1, t0 * 2.2)                     # goc toi (bong che)
        cc = mix(col, tip, t0 ** 1.5)
        c.poly([(x0 + nx * w0, y0 + ny * w0), (x1 + nx * w1, y1 + ny * w1), (x1, y1), (x0, y0)], tone(cc, k * 1.06))
        c.poly([(x0 - nx * w0, y0 - ny * w0), (x1 - nx * w1, y1 - ny * w1), (x1, y1), (x0, y0)], tone(cc, k * .82))
    return pts


def leaf(c, x, y, ang, L, col, wid=.30, teeth=11, bend=.15, spots=True, lobes=0, light=1.0):
    """La that: vien rang cua, gan giua va gan phu, nua sang nua toi, dom kho."""
    n = 44
    mid, a = [(x, y)], ang - bend * .5
    for i in range(n):
        a += bend / n
        mid.append((mid[-1][0] + math.sin(a) * L / n, mid[-1][1] + math.cos(a) * L / n))
    left, right = [], []
    for i, (px, py) in enumerate(mid):
        t = i / n
        q = mid[min(n, i + 1)], mid[max(0, i - 1)]
        dx, dy = q[0][0] - q[1][0], q[0][1] - q[1][1]
        l_ = math.hypot(dx, dy)
        nx, ny = -dy / l_, dx / l_
        w = wid * L * (math.sin(math.pi * t ** .72) ** .85 if 0 < t < 1 else 0) * (1 - .25 * t)
        if lobes:
            w *= .62 + .55 * abs(math.sin(math.pi * lobes * t ** .8))
        s = (t * teeth) % 1
        w *= 1 - .13 * s
        left.append((px + nx * w, py + ny * w)); right.append((px - nx * w * R.uniform(.96, 1), py - ny * w))
    k = R.uniform(.82, 1.15) * light
    c.line([(x - math.sin(ang) * L * .14, y - math.cos(ang) * L * .14), mid[2]], .0035, tone(mix(col, (70, 52, 30), .6), .9))
    for side, kk in ((left, 1.08), (right, .84)):
        c.poly(side + mid[::-1], tone(col, k * kk))
        for j in range(3):                                     # mep hoi kho, dam mau dan ra ngoai
            f = .22 * j
            inner = [(m[0] + (s_[0] - m[0]) * (.78 - f), m[1] + (s_[1] - m[1]) * (.78 - f)) for s_, m in zip(side, mid)]
            c.poly(inner + mid[::-1], tone(mix(col, (150, 140, 70), .07 * (j + 1)), k * kk * (1.0 + .035 * j)))
    vein = tone(mix(col, (214, 190, 128), .38), k)
    for side in (left, right):
        for j in range(4, n - 5, 6):
            e = side[min(n, j + 6)]
            c.line([mid[j], (mid[j][0] + (e[0] - mid[j][0]) * .86, mid[j][1] + (e[1] - mid[j][1]) * .86)], .0011 + L * .002, vein)
    c.line(mid[:-2], .0018 + L * .006, vein)
    if spots:
        for _ in range(R.randint(1, 5)):
            j, s_ = R.randint(8, n - 8), R.choice((left, right))
            f = R.uniform(.3, .95)
            px, py = mid[j][0] + (s_[j][0] - mid[j][0]) * f, mid[j][1] + (s_[j][1] - mid[j][1]) * f
            r = L * R.uniform(.012, .035)
            c.poly([(px + r * math.cos(q) * R.uniform(.6, 1.2), py + r * math.sin(q) * R.uniform(.6, 1.2)) for q in np.linspace(0, 6.28, 9)], tone(mix(col, (62, 40, 24), .65), k))


def grass_cell(cols, n, h, w=.0075, spread=.16, fall=.55, back=.6):
    c = Cell()
    for lay in range(3):
        for _ in range(n // 3):
            u = R.gauss(0, 1)
            x = .5 + max(-1.9, min(1.9, u)) * spread * .62
            ang = (x - .5) * 1.5 + R.gauss(0, .17)
            L = h * R.uniform(.45, 1.0) * (1 - .28 * abs(x - .5) / .5)
            L = min(L, (.47 - abs(x - .5)) / max(.16, abs(math.sin(ang)) * .75))
            blade(c, x, R.uniform(0, .012), ang, L, w * R.uniform(.6, 1.2), R.choice(cols), droop=(1 if ang > 0 else -1) * abs(R.gauss(fall, .35)), curl=R.gauss(0, .3))
        if lay < 2: c.shade_under((.62, .78)[lay])
    return c.done()


def seed_cell(cols):
    c = Cell()
    for _ in range(26):
        x = .5 + R.gauss(0, .06)
        blade(c, x, 0, (x - .5) * 2 + R.gauss(0, .12), R.uniform(.25, .5), .006, R.choice(cols), droop=R.gauss(0, .7))
    c.shade_under(.75)
    for _ in range(11):
        x = .5 + R.gauss(0, .05)
        pts = blade(c, x, 0, (x - .5) * 2.0 + R.gauss(0, .10), R.uniform(.62, .95), .0026, R.choice(cols), droop=R.gauss(0, .38))
        for j in range(13, 23):                               # bong hat xoe mem
            for _ in range(5):
                s = R.choice((-1, 1))
                px, py = pts[j]
                a = math.atan2(pts[j][0] - pts[j - 1][0], pts[j][1] - pts[j - 1][1]) + s * R.uniform(.2, .75)
                L = .034 * (1.25 - (j - 13) / 12) * R.uniform(.6, 1.2)
                blade(c, px, py, a, L, .0024, R.choice(cols), tip=(214, 194, 146), n=5)
    return c.done()


def turf_cell(cols, n=170):
    """Dai co lun rong 512, cao 256."""
    c = Cell(C, C // 2)
    for lay in range(3):
        for _ in range(n // 3):
            x = R.uniform(.09, .91)
            e = min(x, 1 - x)
            ang = R.gauss(0, .5)
            L = min(R.uniform(.12, .42) * min(1, .45 + e * 2.2), .9 * e / max(.2, abs(math.sin(ang))))
            blade(c, x, -.004, ang, L, .0062 * R.uniform(.6, 1.2), R.choice(cols), droop=R.gauss(0, .8), curl=R.gauss(0, .4), n=14)
        if lay < 2: c.shade_under((.62, .78)[lay])
    return c.done()


def fern_cell(cols):
    """Mot tau duong xi dung, rong 256, cao 512: la chet nhieu thuy, nhon dan len dinh."""
    c = Cell(C // 2, C)
    n, base = 19, R.choice(cols)
    y = lambda t: .02 + .95 * t
    x = lambda t: .25 + .035 * math.sin(t * 2.6)
    for j in range(n):
        t = .10 + .88 * j / n
        L = .225 * math.sin(math.pi * (.12 + .86 * t) ** .8) ** .9 + .006
        for s in (-1, 1):
            a = s * (1.28 - .55 * t) + R.gauss(0, .05)
            col, ll, m = mix(base, R.choice(cols), .45), L * R.uniform(.86, 1.05), 11
            dx, dy = math.sin(a), math.cos(a)
            c.line([(x(t), y(t)), (x(t) + dx * ll * .97, y(t) + dy * ll * .97)], .0022, tone(mix(col, (60, 44, 24), .4), .9))
            for i in range(m):                                # thuy nho tron dau
                u = (i + .35) / m
                w = ll * .105 * (1 - u) ** .55 + .0035
                px, py = x(t) + dx * ll * u, y(t) + dy * ll * u
                for g in (-1, 1):
                    b = a + g * 1.05
                    ex, ey = math.sin(b), math.cos(b)
                    q = [(px - dx * w * .30, py - dy * w * .30), (px + ex * w * .7 - dx * w * .34, py + ey * w * .7 - dy * w * .34), (px + ex * w * 1.05, py + ey * w * 1.05),
                         (px + ex * w * .75 + dx * w * .30, py + ey * w * .75 + dy * w * .30), (px + dx * w * .34, py + dy * w * .34)]
                    c.poly(q, tone(mix(col, (190, 160, 90), .18 * u), (1.05 if g * s < 0 else .84) * R.uniform(.88, 1.1)))
    c.line([(x(t), y(t) - (.03 if t == 0 else 0)) for t in np.linspace(0, .97, 20)], .0052, tone((86, 62, 34), .9))
    return c.done()


def spray_cell(cols, lw=.27, size=.092, dens=1.0, lobes=0):
    """Canh la: than chinh cong, canh phu, la xen ke nhieu lop."""
    c = Cell()
    stems = []

    def stem(x, y, a, L, w, bend, lv):
        n, pts = 14, [(x, y)]
        for i in range(n):
            a += bend / n + R.gauss(0, .035)
            pts.append((pts[-1][0] + math.sin(a) * L / n, pts[-1][1] + math.cos(a) * L / n))
        stems.append((pts, w, lv))
        if lv == 0:
            for j, s in ((2, -1), (3, 1), (5, -1), (6, 1), (8, -1), (9, 1), (11, -1)):
                stem(*pts[j], a - bend * (1 - j / n) + s * R.uniform(.60, 1.0), L * R.uniform(.40, .56) * (1.15 - j / 17), w * .6, -s * .45, 1)
    stem(.5, 0, R.gauss(0, .04), .80, .0075, R.choice((-1, 1)) * .25, 0)

    def wood():
        for pts, w, lv in stems:
            for i in range(len(pts) - 1):
                c.line(pts[i:i + 2], w * (1 - .7 * i / len(pts)), tone((74, 56, 38), R.uniform(.8, 1.05)))
    for lay in range(3):
        todo = []
        for pts, w, lv in stems:
            for j in range(4 if lv == 0 else 2, len(pts)):
                if R.random() > .60 * dens: continue
                s, d = (1 if j % 2 else -1), math.atan2(pts[j][0] - pts[j - 1][0], pts[j][1] - pts[j - 1][1])
                todo.append((pts[j], d + s * R.uniform(.35, 1.15)))
            if R.random() < .8 * dens: todo.append((pts[-1], d + R.gauss(0, .2)))
        for (x, y), a in todo:
            L = size * R.uniform(.62, 1.12)
            ex, ey = x + math.sin(a) * L, y + math.cos(a) * L
            if .03 < ex < .97 and .03 < ey < .97:
                leaf(c, x, y, a, L, R.choice(cols), lw * R.uniform(.72, 1.1), bend=R.gauss(0, .5), lobes=lobes)
        if lay == 0: wood()
        if lay < 2: c.shade_under((.60, .80)[lay])
    return c.done()


def ivy_leaf(c, x, y, ang, L, col):
    """La thuong xuan 5 thuy."""
    k = R.uniform(.82, 1.15)
    tips = [(-2.25, .52), (-1.15, .78), (0, 1.0), (1.15, .78), (2.25, .52)]
    out, cx, cy = [], x + math.sin(ang) * L * .36, y + math.cos(ang) * L * .36
    for i, (a, r) in enumerate(tips):
        for da, f in ((-.40, .60), (-.16, .88), (0, 1.0), (.16, .88), (.40, .60)):
            rr = L * .62 * r * f
            out.append((cx + math.sin(ang + a + da) * rr, cy + math.cos(ang + a + da) * rr))
    c.line([(x - math.sin(ang) * L * .2, y - math.cos(ang) * L * .2), (cx, cy)], .003, tone((84, 66, 42), .9))
    c.poly(out + [(x, y)], tone(col, k * .86))
    c.poly([(cx + (p[0] - cx) * .8, cy + (p[1] - cy) * .8) for p in out] + [(x, y)], tone(mix(col, (150, 144, 80), .10), k))
    for a, r in tips:
        c.line([(x + (cx - x) * .5, y + (cy - y) * .5), (cx + math.sin(ang + a) * L * .54 * r, cy + math.cos(ang + a) * L * .54 * r)], .0014 + L * .006, tone(mix(col, (206, 194, 138), .42), k))


def ivy_cell(hang):
    """hang: soi buong hep (256 x 512, goc o TREN); khong: mang leo day (512 x 512)."""
    c = Cell(C // 2 if hang else C, C)
    cols = OLIVE + OLIVE + OCHRE[:2] + RUST[:1]
    runs = []
    for _ in range(3 if hang else 9):
        x = .25 + R.gauss(0, .02) if hang else R.uniform(.2, .8)
        pts, y = [], .985 if hang else R.uniform(0, .25)
        while (.09 < y) if hang else (y < R.uniform(.72, .95)):
            pts.append((x, y))
            x += R.gauss(0, .016); y += -.04 if hang else .04
            x = min(max(x, .13), .37 if hang else .87)
        if len(pts) > 2: runs.append(pts)
    for lay in range(3):
        for pts in runs:
            c.line(pts, .0045, tone((78, 60, 40), 1))
            for i, (x, y) in enumerate(pts):
                f = 1.1 - .55 * i / len(pts) if hang else 1
                for _ in range(1 if hang else 2):
                    if R.random() < .72:
                        a = math.pi + R.gauss(0, .85)
                        L = R.uniform(.075, .125) * f
                        px, py = x + R.gauss(0, .028 if hang else .05), y + R.gauss(0, .02)
                        if .09 < px < (.41 if hang else .91) and .10 < py < .95: ivy_leaf(c, px, py, a, L, R.choice(cols))
        if lay < 2: c.shade_under((.60, .80)[lay])
    return c.done()


def twig_cell(cols):
    """Canh kho manh, toe nhanh, lac dac vai la."""
    c, tips = Cell(), []

    def grow(x, y, a, L, w, lv):
        n = 9
        for i in range(n):
            a += R.gauss(0, .10)
            x1, y1 = x + math.sin(a) * L / n, y + math.cos(a) * L / n
            c.line([(x, y), (x1, y1)], w * (1 - .65 * i / n), tone((66, 54, 42), R.uniform(.8, 1.1)))
            x, y = x1, y1
            if lv < 3 and i >= 2 and R.random() < .62:
                grow(x, y, a + R.choice((-1, 1)) * R.uniform(.35, .8), L * R.uniform(.32, .55), w * .55, lv + 1)
        tips.append((x, y, a))
    grow(.5, 0, 0, .80, .0075, 0)
    for x, y, a in tips:
        if R.random() < .42 and .1 < x < .9 and .1 < y < .9: leaf(c, x, y, a + R.gauss(0, .7), R.uniform(.05, .085), R.choice(cols), .3)
    return c.done()


def main():
    A = Image.new("RGBA", (2048, 2048), (0, 0, 0, 0))
    for i, im in enumerate((grass_cell(STRAW, 120, .92), grass_cell(STRAW + GREEN, 130, .86, .0085), grass_cell(STRAW[:3] + OCHRE[4:], 105, .96, .0065, .14, .8), grass_cell(GREEN + GREEN + STRAW[3:5], 120, .84, .009))):
        A.paste(im, (i * C, 0))
    A.paste(seed_cell(STRAW), (0, C))
    A.paste(turf_cell(STRAW), (C, C)); A.paste(turf_cell(GREEN + STRAW[3:]), (C, C + 256))
    for i, cols in enumerate((OCHRE, RUST + OCHRE[:1], OLIVE, OCHRE[3:] + OLIVE[2:4])):
        A.paste(fern_cell(cols), (2 * C + i * 256, C))
    for i, im in enumerate((spray_cell(OCHRE), spray_cell(RUST + OCHRE[:2], .30, .088), spray_cell(OLIVE, .24, .09, 1.1), spray_cell(OLIVE[2:4] + OCHRE, .20, .084, 1.1))):
        A.paste(im, (i * C, 2 * C))
    A.paste(ivy_cell(False), (0, 3 * C)); A.paste(ivy_cell(True), (C, 3 * C)); A.paste(ivy_cell(True), (C + 256, 3 * C))
    for i in range(8):                                        # la don 128 x 256: 2 ochre, 2 rust, 2 olive, 2 lan
        cols = (OCHRE, RUST, OLIVE, OLIVE[2:4] + OCHRE[4:])[i // 2]
        c = Cell(128, 256)
        leaf(c, .125, .055, R.gauss(0, .05), .42, R.choice(cols), R.uniform(.21, .26), bend=R.gauss(0, .3))
        A.paste(c.done(), (2 * C + (i % 4) * 128, 3 * C + (i // 4) * 256))
    A.paste(twig_cell(OCHRE + OLIVE), (3 * C, 3 * C))

    a = np.asarray(A).astype(np.float32)
    al = a[..., 3]
    gy, gx = np.mgrid[0:2048, 0:2048] / 2048
    ns = ndimage.gaussian_filter(np.random.default_rng(3).normal(size=(2048, 2048)), 2.2); ns /= ns.std()
    big = ndimage.gaussian_filter(np.random.default_rng(4).normal(size=(2048, 2048)), 22); big /= big.std()
    g = a[..., :3].mean(-1, keepdims=True); a[..., :3] = g + (a[..., :3] - g) * .88
    a[..., :3] *= (1 + .055 * ns + .07 * big)[..., None]     # lon mau nhe nhu la that
    idx = ndimage.distance_transform_edt(al < 200, return_distances=False, return_indices=True)
    rgb = a[..., :3][idx[0], idx[1]]                          # keo mau ra vung trong suot: khong vien den khi thu nho
    Image.fromarray(np.dstack([np.clip(rgb, 0, 255), al]).astype(np.uint8)).save(OUT, optimize=True)
    print("ATLAS %.1f MB, phu %.0f%%" % (os.path.getsize(OUT) / 1e6, (al > 128).mean() * 100))


main()
