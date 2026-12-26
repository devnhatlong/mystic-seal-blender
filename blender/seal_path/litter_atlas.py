"""Ve tam anh la rung vang, hoa vang, bui la to, chum la do gi -> plants/litter.png (nen trong suot)
Chi can chay lai khi muon doi hinh la:  python blender/seal_path/litter_atlas.py   (can numpy, scipy, Pillow)
O 512 px, toan anh 2048, tinh tu tren xuong:
  hang 0: 4 tham la rung vien rach (day, thung lo, vua, thua)   | hang 1: 3 canh bui nhin ngang (day, tua, thua cao co hoa), 1 cum la do gi nhin ngang
  hang 2: 8 la rung don 256 px (3 vang, 1 vang xanh, 1 son, 1 o liu, 2 nau), 2 mam la bui
  hang 3: hoa, la bui to son vang, hoa, hoa nhin ngang (256 px); chum sao, la bui to do gi, 2 chum sao (256 px); 2 mam la bui co hoa"""
import math, os, random
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

R, NR = random.Random(23), np.random.default_rng(23)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plants", "litter.png")
S, SS = 400, 3                       # co hinh mau; ve lon gap 3 roi thu nho
GOLD = [(172, 149, 80), (160, 138, 70), (180, 158, 92), (152, 131, 70), (166, 141, 66), (146, 124, 66)]
YGREEN = [(150, 139, 70), (134, 125, 60), (157, 146, 80)]
OCHRE = [(142, 110, 54), (126, 96, 48), (150, 118, 58)]
OLIVE = [(100, 90, 48), (86, 80, 44), (112, 98, 54)]
BROWN = [(96, 72, 44), (80, 60, 40)]
DARK = [(72, 72, 40), (62, 64, 38), (84, 78, 42), (56, 58, 36), (92, 82, 44), (76, 76, 46)]
TAN = [(134, 98, 46), (118, 90, 42), (146, 104, 50)]
RUST = [(162, 120, 64), (146, 106, 56), (174, 136, 78), (134, 94, 52)]
A3 = lambda c: np.array(c, np.float32)
YY, XX = np.mgrid[0:S, 0:S].astype(np.float32)
PX = lambda x, y: (S * (.5 + x), S * (.96 - .92 * y))          # toa do la: goc (0,0), ngon (0,1)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def draw(fn, k=2):
    """Ve vector len mat na L lon gap k roi thu nho: 0..1."""
    im = Image.new("L", (S * k, S * k), 0)
    fn(ImageDraw.Draw(im), lambda x, y: tuple(v * k for v in PX(x, y)), k)
    return np.asarray(im.resize((S, S), Image.LANCZOS), np.float32) / 255


def cloth(beta, seed):
    """Nhieu mem 0 tam, do lech 1."""
    n = nd.gaussian_filter(np.random.default_rng(seed).normal(size=(S, S)), beta)
    return (n - n.mean()) / n.std()


NOISE = [(cloth(2, i), cloth(26, 90 + i)) for i in range(6)]


# ------------------------------------------------------------------ hinh mau tung chiec la
def lobed(tips, sinus, c=(0, .30), p=1.15, teeth=.035, nt=5):
    """Vien la nhieu thuy: tips = [(goc do, ban kinh)], sinus = ban kinh khe; tra ve da giac va cac dau gan."""
    tips = [(a + R.gauss(0, 4), r * R.uniform(.92, 1.06)) for a, r in tips]
    n, pts = len(tips), []
    ang = [t[0] for t in tips]
    mids = [-180] + [(a + b) / 2 for a, b in zip(ang, ang[1:])] + [180]
    for i, (a, r) in enumerate(tips):
        rs = [sinus[i], sinus[i + 1]]
        for j in range(33):
            t = (j - 16) / 16                                   # -1..1 quanh dau thuy
            lim = mids[i] if t < 0 else mids[i + 1]
            th = a + (lim - a) * abs(t)
            q = (1 - abs(t)) ** p
            rr = rs[0 if t < 0 else 1] * (1 - q) + r * q
            if .06 < abs(t) < .95: rr *= 1 - teeth * ((abs(t) * nt) % 1)
            pts.append((c[0] + math.sin(math.radians(th)) * rr, c[1] + math.cos(math.radians(th)) * rr))
    ends = [(c[0] + math.sin(math.radians(a)) * r, c[1] + math.cos(math.radians(a)) * r) for a, r in tips]
    return pts, ends


def ovate(w, teeth=.07, nt=9, bend=.0):
    """La bau nhon, vien rang cua."""
    L, Q = [], []
    for j in range(61):
        t = j / 60
        k = w * math.sin(math.pi * t ** .74) ** .85 * (1 - .18 * t) * (1 - teeth * ((t * nt) % 1)) if 0 < t < 1 else 0
        cx = bend * math.sin(t * math.pi)
        L.append((cx - k, .04 + .96 * t)); Q.append((cx + k, .04 + .96 * t))
    return L + Q[::-1], [(0, 1.0)] + [(s * w * .8, y) for s in (-1, 1) for y in (.42, .62, .80)]


def leaf_sprite(shape, col, seed, vein=(228, 206, 146), kv=.42, spots=3, stalk=.10, brown=.35, round_=0):
    """Mot chiec la phang nhin tu tren: gan, nua sang nua toi, phong giua cac gan, mep hoi kho."""
    poly, ends = shape
    f = min(1, .465 / max(abs(x) for x, _ in poly))              # thu vao cho lot hinh mau
    poly, ends = [(x * f, y * f) for x, y in poly], [(x * f, y * f) for x, y in ends]
    a = draw(lambda d, P, k: d.polygon([P(*q) for q in poly], fill=255))
    if round_: a = smooth(.38, .62, nd.gaussian_filter(a, round_))
    base = (0, .05)
    main = draw(lambda d, P, k: [d.line([P(*base), P(base[0] + (x - base[0]) * .93, base[1] + (y - base[1]) * .93)], fill=255, width=int(2.6 * k)) for x, y in ends])

    def second(d, P, k):
        for x, y in ends:
            for i in range(2, 9):
                t = i / 9.5
                px, py = base[0] + (x - base[0]) * t, base[1] + (y - base[1]) * t
                th, L = math.atan2(x - base[0], y - base[1]), .24 * (1.1 - t)
                for s in (-1, 1): d.line([P(px, py), P(px + math.sin(th + s * .8) * L, py + math.cos(th + s * .8) * L)], fill=255, width=int(1.2 * k))
    sec = draw(second)
    n1, n2 = NOISE[seed % 6]
    puff = np.clip(nd.distance_transform_edt(np.maximum(main, sec * .8) < .35) / 11, 0, 1)
    inside = nd.distance_transform_edt(a > .5)
    rgb = np.ones((S, S, 1), np.float32) * A3(col)
    sh = .89 + .15 * puff + .022 * n1 + .045 * n2
    for x, y in ends[:5]:                                       # moi thuy gap nhe theo gan: mot ben sang hon
        L = math.hypot(x, y - base[1]) or 1
        X, Y = (XX / S - .5), (.96 - YY / S) / .92 - base[1]
        side, along = (X * (y - base[1]) - Y * x) / L, (X * x + Y * (y - base[1])) / L
        w = np.exp(-(side / .13) ** 2) * smooth(.02, .2, along) * (1 - smooth(L * .9, L * 1.05, along))
        sh += .085 * np.tanh(side / .025) * w
    rgb = rgb * sh[..., None]
    dry = np.clip(np.exp(-inside / 9) * brown + np.clip(n2 - 1.1, 0, 1) * brown * .8, 0, .8)[..., None]
    rgb = rgb * (1 - dry) + rgb * A3((.70, .55, .42)) * dry
    v = np.clip(main * kv + sec * kv * .42, 0, 1)[..., None]
    rgb = rgb * (1 - v) + A3(vein) * v
    for _ in range(spots):
        x, y, r = R.uniform(-.25, .25), R.uniform(.2, .75), R.uniform(3, 9)
        cx, cy = PX(x, y)
        m = np.clip(1.3 - np.hypot(XX - cx, YY - cy) / r + n1 * .25, 0, 1)[..., None] * .6
        rgb = rgb * (1 - m) + A3((92, 58, 28)) * m
    st = draw(lambda d, P, k: d.line([P(R.uniform(-.03, .03), -stalk * .4 + .0), P(*base)], fill=255, width=int(4.5 * k))) if stalk else 0 * a
    rgb = np.where((a < .5)[..., None], A3(col) * .62, rgb)
    al = np.maximum(a, st)
    return np.dstack([np.clip(rgb, 0, 255), al * 255]).astype(np.float32)


MAPLE5 = ([(-112, .46), (-55, .66), (0, .72), (55, .66), (112, .46)], [.22, .33, .40, .40, .33, .22])
MAPLE5B = ([(-118, .40), (-60, .62), (0, .74), (60, .60), (118, .40)], [.20, .28, .31, .31, .28, .20])
MAPLE3 = ([(-66, .58), (0, .72), (66, .58)], [.26, .40, .40, .26])
VINE = ([(-122, .44), (-62, .58), (0, .64), (62, .58), (122, .44)], [.24, .42, .47, .47, .42, .24])
FALL = [lambda: lobed(*MAPLE5, p=1.05), lambda: lobed(*MAPLE5B, p=1.2), lambda: lobed(*MAPLE3, p=1.0), lambda: lobed(*MAPLE5, p=1.3, teeth=.055, nt=4), lambda: ovate(.27), lambda: lobed(*MAPLE3, p=1.25, teeth=.05)]
TONES = GOLD + YGREEN + OCHRE + OLIVE + BROWN                 # 0-5 vang, 6-8 vang xanh, 9-11 son, 12-14 o liu, 15-16 nau
falls = [leaf_sprite(FALL[(0, 1, 4, 2, 4, 3, 4, 2, 0, 1, 4, 2, 4, 0, 5, 3, 1)[i]](), c, i, vein=(228, 206, 146) if i < 9 else (176, 150, 98), kv=.42 if i < 9 else .34) for i, c in enumerate(TONES)]
bigs = [leaf_sprite(lobed(*VINE, p=.80, teeth=.06, nt=4), c, 2 + i, vein=(212, 176, 104), kv=.45, spots=6, brown=.55, round_=2) for i, c in enumerate(((138, 106, 52), (122, 80, 44)))]
bushes = [leaf_sprite(lobed(*VINE, p=.72, teeth=.05, nt=3), (DARK + DARK[:3] + TAN)[i], i, vein=(168, 146, 84), kv=.30, spots=2, brown=.5, round_=3) for i in range(12)]


def petal_sprite(n, layers, cols, core, rad=.46):
    """Hoa cuc nhin tu tren: nhieu canh hep, hai lop, nhuy sam."""
    rgb, al = np.zeros((S, S, 3), np.float32), np.zeros((S, S), np.float32)
    X, Y = XX / S - .5, .5 - YY / S
    for lay in range(layers):
        for i in range(n):
            a = (i + .5 * lay) * math.tau / n + R.gauss(0, .07)
            L, w = rad * (1 - .24 * lay) * R.uniform(.86, 1.04), rad * R.uniform(.075, .11)
            u, v = X * math.sin(a) + Y * math.cos(a), X * math.cos(a) - Y * math.sin(a)
            v = v - .10 * R.gauss(0, 1) * u * u / rad
            hw = w * np.clip(1 - (2 * np.clip(u / L, 0, 1) ** 1.6 - 1) ** 4, 0, 1) ** .5 * (.35 + .65 * np.clip(u / L * 1.8, 0, 1))
            m = np.clip((hw - np.abs(v)) * S + .5, 0, 1) * (u > 0) * (u < L)
            shd = np.clip((hw + .012 - np.abs(v)) * S / 5, 0, 1) * (u > 0) * (u < L * 1.03)
            c = A3(R.choice(cols)) * R.uniform(.86, 1.08)
            k = (.50 + .52 * np.clip(u / L * 1.35, 0, 1)) * (1 - .22 * np.clip(np.abs(v) / np.maximum(hw, .002), 0, 1) ** 2) * (1 + .05 * np.sin(v * 420))
            rgb *= (1 - .45 * shd * (1 - m))[..., None]
            rgb = rgb * (1 - m[..., None]) + c * k[..., None] * m[..., None]
            al = np.maximum(al, m)
    r = np.hypot(X, Y)
    m = np.clip((rad * .17 - r) * S / 3 + .5, 0, 1)[..., None]
    dot = .85 + .16 * NOISE[1][0] + .25 * np.clip(1 - r / (rad * .17), 0, 1)
    rgb = rgb * (1 - m) + A3(core) * dot[..., None] * m
    return np.dstack([np.clip(rgb, 0, 255), np.maximum(al, m[..., 0]) * 255]).astype(np.float32)


def star_sprite(n, cols, wid=.040, droop=.0, fine=0):
    """Chum la chan vit: nhieu la mac hep dai toa tu mot diem."""
    rgb, al = np.zeros((S, S, 3), np.float32), np.zeros((S, S), np.float32)
    X, Y = XX / S - .5, .5 - YY / S
    for lay in range(2):
        for i in range(n):
            a = (i + .5 * lay) * math.tau / n + R.gauss(0, .10)
            L, w = .485 * (1 - .38 * lay) * R.uniform(.72, 1.0), wid * R.uniform(.8, 1.15)
            u, v = X * math.sin(a) + Y * math.cos(a), X * math.cos(a) - Y * math.sin(a)
            v = v - R.gauss(0, .55) * u * u
            t = np.clip(u / L, 0, 1)
            hw = w * np.clip(np.sin(math.pi * t ** .62), 0, 1) ** .9 * (1 - .10 * ((t * 9) % 1))
            m = np.clip((hw - np.abs(v)) * S + .5, 0, 1) * (u > 0) * (u < L)
            shd = np.clip((hw + .02 - np.abs(v)) * S / 9, 0, 1) * (u > .02) * (u < L)
            c = A3(R.choice(cols)) * R.uniform(.82, 1.12) * (.80 + .2 * lay)
            k = (.52 + .55 * np.clip(t * 1.5, 0, 1)) * np.where(v > 0, 1.06, .84) * (1 + .05 * np.sin((np.abs(v) - u * .5) * 260))
            rib = np.clip(1.6 - np.abs(v) * S / 1.6, 0, 1) * .40
            col = c * k[..., None] * (1 - rib[..., None]) + A3((214, 164, 92)) * rib[..., None]
            rgb *= (1 - .50 * shd * (1 - m))[..., None]
            rgb = rgb * (1 - m[..., None]) + col * m[..., None]
            al = np.maximum(al, m)
    return np.dstack([np.clip(rgb, 0, 255), al * 255]).astype(np.float32)


flowers = [petal_sprite(22, 2, [(226, 178, 62), (216, 162, 52), (232, 190, 80)], (176, 110, 30)), petal_sprite(26, 3, [(220, 164, 54), (206, 146, 44), (228, 178, 68)], (190, 116, 30)), petal_sprite(18, 2, [(230, 190, 88), (220, 172, 66)], (166, 100, 30))]
stars = [star_sprite(9, RUST), star_sprite(8, RUST[:3] + TAN[2:], .046), star_sprite(8, [(150, 120, 52), (130, 106, 46), (164, 122, 54)], .042), star_sprite(10, RUST[1:] + OCHRE[:1], .036)]


# ------------------------------------------------------------------ mat ve: dan hinh mau, co bong giua cac lop
HALF = {}


def half(sp):
    """Hinh mau thu nho mot nua (nhan truoc alpha), nho lai de dung nhieu lan."""
    if id(sp) not in HALF:
        n = sp.shape[0] // 2
        q = np.dstack([sp[..., :3] * sp[..., 3:], sp[..., 3:]])[:2 * n, :2 * n].reshape(n, 2, n, 2, 4).mean((1, 3))
        HALF[id(sp)] = np.dstack([q[..., :3] / np.maximum(q[..., 3:], 1e-3), q[..., 3]])
    return HALF[id(sp)]


class Cell:
    def __init__(self, w=512, h=512):
        self.w, self.h, self.k = w * SS, h * SS, 512 * SS
        self.rgb, self.al = np.zeros((self.h, self.w, 3), np.float32), np.zeros((self.h, self.w), np.float32)

    def stamp(self, sp, x, y, L, rot=0., sq=1., sqa=0., tone=1., shade=.55, off=.010, soft=.008, anchor=(.5, .5), tilt=0., tint=None):
        """Dan hinh mau tai (x, y) 0..1 (y huong len), dai L; sq: ep det theo huong sqa (la nghieng); tilt: sang toi hai ben."""
        k, S = L * self.k / (globals()["S"] * .92), globals()["S"]
        while k < .6 and S > 60: sp, S, k = half(sp), S // 2, k * 2
        cr, sr, ca, sa = math.cos(rot), math.sin(rot), math.cos(sqa), math.sin(sqa)
        Q = np.array([[ca, sa], [-sa, ca]]).T @ np.diag([1, sq]) @ np.array([[ca, sa], [-sa, ca]]) @ np.array([[cr, sr], [-sr, cr]]) * k
        cx, cy = x * self.k, self.h - y * self.k
        cor = [Q @ (np.array(c) - np.array(anchor) * S) for c in ((0, 0), (S, 0), (0, S), (S, S))]
        pad = int((off + soft * 3) * self.k) + 2
        x0, x1 = int(cx + min(c[0] for c in cor)) - pad, int(cx + max(c[0] for c in cor)) + pad
        y0, y1 = int(cy + min(c[1] for c in cor)) - pad, int(cy + max(c[1] for c in cor)) + pad
        m = int(.012 * self.k)
        X0, X1, Y0, Y1 = max(x0, 0), min(x1, self.w), max(y0, 0), min(y1, self.h)
        if X1 - X0 < 4 or Y1 - Y0 < 4: return
        I = np.linalg.inv(Q)
        o = I @ np.array([X0 - cx, Y0 - cy]) + np.array(anchor) * S
        im = []
        for ch in range(4):
            src = sp[..., 3] if ch == 3 else sp[..., ch] * sp[..., 3] / 255
            im.append(nd.affine_transform(src.T, np.array([[I[0, 0], I[0, 1]], [I[1, 0], I[1, 1]]]), offset=o, output_shape=(X1 - X0, Y1 - Y0), order=1).T)
        a = np.clip(im[3] / 255, 0, 1)
        if (X0 < m or X1 > self.w - m or Y0 < m or Y1 > self.h - m):     # khong de la bi cat ngang o mep o
            b = a > .3
            gy, gx = np.nonzero(b)
            if len(gx) and (gx.min() + X0 < m or gx.max() + X0 > self.w - m or gy.min() + Y0 < m or (gy.max() + Y0 > self.h - m and not getattr(self, "foot", 0))): return
        col = np.stack(im[:3], -1) / np.maximum(im[3] / 255, 1e-3)[..., None] * tone
        if tint is not None: col = col * A3(tint)
        if tilt:
            gx, gy = np.meshgrid(np.arange(X1 - X0) + X0 - cx, np.arange(Y1 - Y0) + Y0 - cy)
            col *= (1 + tilt * np.clip((gx * -sa + gy * ca) / (L * self.k * .5), -1, 1))[..., None]
        sh = nd.shift(nd.gaussian_filter(a, soft * self.k), (off * self.k, off * self.k * .4), order=1)
        r, al = self.rgb[Y0:Y1, X0:X1], self.al[Y0:Y1, X0:X1]
        r *= (1 - shade * np.clip(sh, 0, 1) * (1 - a))[..., None]
        r[:] = r * (1 - a[..., None]) + col * a[..., None]
        al[:] = np.maximum(al, a)

    def line(self, pts, w0, w1, col, tone=1.):
        """Cuong cay: day w0 -> w1 (theo ti le o)."""
        P = [(x * self.k, self.h - y * self.k) for x, y in pts]
        X0, Y0 = max(0, int(min(p[0] for p in P)) - 20), max(0, int(min(p[1] for p in P)) - 20)
        X1, Y1 = min(self.w, int(max(p[0] for p in P)) + 20), min(self.h, int(max(p[1] for p in P)) + 20)
        P = [(x - X0, y - Y0) for x, y in P]
        im = Image.new("L", (X1 - X0, Y1 - Y0), 0)
        d = ImageDraw.Draw(im)
        n = len(P) - 1
        for i in range(n):
            d.line([P[i], P[i + 1]], fill=255, width=max(2, int((w0 + (w1 - w0) * i / n) * self.k)), joint="curve")
        a = nd.gaussian_filter(np.asarray(im, np.float32) / 255, .8)
        q = self.rgb[Y0:Y1, X0:X1]
        q[:] = q * (1 - a[..., None]) + A3(col) * tone * a[..., None]
        self.al[Y0:Y1, X0:X1] = np.maximum(self.al[Y0:Y1, X0:X1], a)

    def dim(self, k):
        self.rgb *= k if not isinstance(k, np.ndarray) else k[..., None]

    def done(self):
        p = np.dstack([self.rgb * self.al[..., None], self.al * 255])
        h, w = self.h // SS, self.w // SS
        p = p.reshape(h, SS, w, SS, 4).mean((1, 3))
        return np.dstack([p[..., :3] / np.maximum(p[..., 3:] / 255, 1e-3), p[..., 3]])


def grow(x, y, a, L, bend, n=14):
    pts = [(x, y)]
    for i in range(n):
        a += bend / n
        pts.append((pts[-1][0] + math.sin(a) * L / n, pts[-1][1] + math.cos(a) * L / n))
    return pts


# ------------------------------------------------------------------ cac o
def carpet(n, rad, rag, size=.15, seed=0, crumb=40):
    """Tham la: day o giua, vien rach va lo thung theo nhieu; mau doi theo tung dam; la duoi toi, la tren sang; lan canh vun, bui dat."""
    c, todo = Cell(), []
    n1, n2, tn = NOISE[seed % 6][1], NOISE[(seed + 3) % 6][1], NOISE[(seed + 1) % 6][1]
    at = lambda f, x, y: f[int(y * S) % S, int(x * S) % S]
    for i in range(crumb):                                      # canh vun mau dat nam duoi cung
        x, y, a, L = R.uniform(.12, .88), R.uniform(.12, .88), R.random() * 6.28, R.uniform(.02, .07)
        if math.hypot(x - .5, y - .5) < rad * 1.02: c.line(grow(x, y, a, L, R.gauss(0, .8), 5), R.uniform(.004, .009), .003, (74, 60, 40), R.uniform(.5, 1.0))
    while len(todo) < n:
        x, y = R.uniform(.07, .93), R.uniform(.07, .93)
        f = 1 - math.hypot(x - .5, y - .5) / rad + rag * (.55 * at(n1, x, y) + .30 * at(n2, y, x))
        if R.random() < min(1, f * 2.2): todo.append((x, y))
    for i, (x, y) in enumerate(todo):
        t, k = i / n, R.random() + .16 * at(tn, x, y)
        j = R.randrange(6) if k < .52 else R.randrange(6, 9) if k < .66 else R.randrange(9, 12) if k < .82 else R.randrange(12, 15) if k < .97 else R.randrange(15, 17)
        c.stamp(falls[j], x, y, size * R.uniform(.70, 1.20), R.random() * 6.28, R.uniform(.45, 1), R.random() * 3.14, (.42 + .56 * t ** .9) * R.uniform(.84, 1.10), .55, .008, .007, tilt=R.gauss(0, .20))
    return c.done()


def spray(cols, flw, h=.86, airy=0.):
    """Bui nhin ngang: nhieu than cao thap, la to nam gan ngang thanh tang, hoa nho len tren; chan bui toi den. airy: thua, ngon vuon le."""
    c = Cell(); c.foot = 1
    stems = []
    for i in range(7):
        x = .5 + (i - 3) * .045 + R.gauss(0, .01)
        stems.append(grow(x, 0, (i - 3) * (.19 - .05 * airy) + R.gauss(0, .09 + .03 * airy), h * R.uniform(.50 - .12 * airy, 1.0) * (1 - .05 * abs(i - 3)), (i - 3) * .12))
    for lay in range(3):
        for s in stems: c.line(s, .009, .004, (66, 52, 34), .5 + .2 * lay)
        todo = []
        for s in stems:
            for j in range(5 - lay, 15, 2):
                for sd in (-1, 1):
                    if R.random() < (.42, .52, .60)[lay] + .20 * airy: continue
                    todo.append((s[j][0] + sd * R.uniform(.03, .15 - .05 * airy), s[j][1] + R.gauss(.005, .03), sd))
        todo.sort(key=lambda p: p[1])
        for x, y, sd in todo:
            if not (.09 < x < .91 and .05 < y < .93): continue
            kt = (.45, .72, 1.0)[lay] * (.42 + .66 * smooth(0, .75, y)) * R.uniform(.82, 1.15)
            c.stamp(bushes[R.choice(cols)], x, y, R.uniform(.125, .205) * (1 - .22 * airy), sd * R.uniform(.9, 1.9), R.uniform(.26, .66 + .2 * airy), R.gauss(0, .30 + .3 * airy), kt, .55, .012, .010, tilt=R.uniform(-.30, .05))
    for i in range(flw):                                        # hoa: ngang va nghieng
        s = R.choice(stems)
        x, y = s[-1][0] + R.gauss(0, .06), min(.90, s[-1][1] * R.uniform(.80, 1.0) + .05)
        x = min(.88, max(.12, x))
        c.line([(s[-4][0], min(y - .05, s[-4][1])), (x, y)], .005, .004, (92, 78, 36), .8)
        c.stamp(R.choice(flowers), x, y, R.uniform(.085, .125), R.random() * 6, R.uniform(.45, .85), R.gauss(0, .3), R.uniform(.78, 1.0), .5, .010, .008)
    return c.done()


def rusty():
    """Cum la chan vit do gi nhin ngang: moi than vai tang chum xoe, ngon dung."""
    c = Cell(); c.foot = 1
    stems = [grow(.5 + (i - 2) * .05, 0, (i - 2) * .22 + R.gauss(0, .05), R.uniform(.62, .86) * (1 - .07 * abs(i - 2)), (i - 2) * .12) for i in range(5)]
    for lay in range(2):
        for s in stems: c.line(s, .009, .004, (82, 54, 34), .55 + .3 * lay)
        for s in stems:
            for j in ((4, 8, 11) if lay == 0 else (6, 10, 14)):
                x, y = s[j]
                L = R.uniform(.30, .40) * (1.12 - j / 34)
                if not (L * .5 < x < 1 - L * .5): x = min(1 - L * .5, max(L * .5, x))
                c.stamp(stars[R.choice((0, 1, 3))], x, min(y, .97 - L * .3), L, R.random() * 6, R.uniform(.42, .70), R.gauss(0, .25), (.55, 1.0)[lay] * (.62 + .45 * y) * R.uniform(.88, 1.12), .55, .012, .010, tilt=-.25)
    return c.done()


def plate(cols, flw, n=7):
    """Mam la nhin tu tren: la to toa quanh cuong, chong len nhau."""
    c = Cell()
    for lay, (m, r0, k) in enumerate(((n, .30, .55), (n - 2, .25, .80), (n - 4, .13, 1.0))):
        for i in range(m):
            if lay < 2 and R.random() < .18: continue
            a = i * math.tau / m + R.uniform(-.35, .35) + lay * .5
            x, y = .5 + math.sin(a) * r0 * R.uniform(.70, 1.18), .5 + math.cos(a) * r0 * R.uniform(.70, 1.18)
            c.line([(.5, .5), (x, y)], .007, .005, (74, 60, 36), k * .8)
            c.stamp(bushes[R.choice(cols)], x, y, R.uniform(.17, .27), a + R.gauss(0, .45), R.uniform(.62, 1), R.random() * 3.14, k * R.uniform(.80, 1.12), .55, .014, .012, tilt=R.gauss(0, .14))
    for i in range(flw):
        a, r = R.random() * 6.28, R.uniform(.05, .30)
        c.stamp(R.choice(flowers), .5 + math.sin(a) * r, .5 + math.cos(a) * r, R.uniform(.14, .18), R.random() * 6, R.uniform(.75, 1), R.random() * 3, R.uniform(.88, 1.05), .6, .016, .012)
    return c.done()


def single(sp, rot=0.):
    """Mot hinh mau vua khit o 256."""
    y, x = np.nonzero(sp[..., 3] > 80)
    w = max(x.max() - x.min(), y.max() - y.min()) / (S * .92)
    c = Cell(256, 256)
    c.stamp(sp, .25, .25, .455 / w, rot, anchor=((x.max() + x.min()) / 2 / S, (y.max() + y.min()) / 2 / S))
    return c.done()


def side_flower():
    """Hoa nhin nghieng, co dai va cuong."""
    c = Cell(256, 256); c.foot = 1
    c.line(grow(.25, 0, 0, .24, .1), .010, .008, (96, 84, 40))
    c.stamp(bushes[2], .25, .10, .16, 1.6, .5, .2, .9)
    c.stamp(flowers[1], .255, .30, .34, .3, .50, .12, .72)
    c.stamp(flowers[0], .25, .335, .33, 1.1, .40, .05, 1.0, tilt=-.3)
    return c.done()


def main():
    A = np.zeros((2048, 2048, 4), np.float32)

    def put(x, y, im): A[y:y + im.shape[0], x:x + im.shape[1]] = im
    for i, im in enumerate((carpet(300, .43, .45, seed=0), carpet(230, .44, .85, seed=2), carpet(120, .45, .95, .145, seed=4), carpet(40, .46, .8, .145, seed=1, crumb=26))): put(i * 512, 0, im)
    dk, mid = [0, 1, 2, 3, 4, 5, 6, 7, 8], [0, 2, 4, 6, 8, 9, 10, 11]
    for i, im in enumerate((spray(dk, 0, .92), spray(dk + [9, 10], 1, .92, .5), spray(mid, 3, .94, 1.), rusty())): put(i * 512, 512, im)
    for i, k in enumerate((0, 1, 2, 7, 9, 12, 14, 15)): put(i % 4 * 256, 1024 + i // 4 * 256, single(falls[k]))
    put(1024, 1024, plate(dk, 0)); put(1536, 1024, plate(mid, 0))
    for i, im in enumerate((single(flowers[0]), single(bigs[0]), single(flowers[2]), side_flower())): put(i % 2 * 256, 1536 + i // 2 * 256, im)
    for i, sp in enumerate((stars[0], bigs[1], stars[2], stars[3])): put(512 + i % 2 * 256, 1536 + i // 2 * 256, single(sp))
    put(1024, 1536, plate(dk + [9], 3, 8)); put(1536, 1536, plate(mid, 1, 6))
    al = A[..., 3]
    ns = nd.gaussian_filter(NR.normal(size=(2048, 2048)), 1.6); ns /= ns.std()
    A[..., :3] *= (1 + .035 * ns)[..., None]
    idx = nd.distance_transform_edt(al < 170, return_distances=False, return_indices=True)     # keo mau ra vung trong suot: khong vien den khi thu nho
    rgb = A[..., :3][idx[0], idx[1]]
    far = nd.distance_transform_edt(al < 8)
    rgb = np.where((far > 40)[..., None], A3((110, 86, 38)), rgb)
    Image.fromarray(np.dstack([np.clip(rgb, 0, 255), np.clip(al, 0, 255)]).astype(np.uint8)).save(OUT, optimize=True)
    print("LITTER ATLAS %.1f MB, phu %.0f%%" % (os.path.getsize(OUT) / 1e6, (al > 128).mean() * 100))


main()
