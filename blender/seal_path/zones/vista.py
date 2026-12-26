"""Vista: duong chan troi lau dai (bong phang), The Seal Rift (khe nut anh sang + vong an bat giac vo), tia sang, tan lua."""
from kit import *
from world import CAMS

R = random  # da duoc gieo hat theo zone
# Khe nut treo tren vuc sat phia bac khu vuon. Vi tri tinh theo thi sai: tu san chinh (camera 4, 5) chi thay mui duoi o goc
# tren ben trai, camera 6 thay lon, con tu cau va trong vuon (camera 11-16) thi khe nam cao hon mep tren khung hinh.
RX, RY, RZ, YAW = -41, 118, 80, 20


def emi(name, col, k):
    """Vat lieu chi phat sang (khong nhan anh sang, khong bong loang)."""
    m = flat(name, (0, 0, 0), 0, 1)
    p = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p.inputs["Emission Color"].default_value = (*col, 1)
    p.inputs["Emission Strength"].default_value = k
    p.inputs["Specular IOR Level"].default_value = 0
    return add(name.upper(), m)


# ------------------------------------------------------------------ 1. bong lau dai
def spikes(q, x0, x1, y, z, step, h, mat, skip=.15):
    n = max(1, int(abs(x1 - x0) / step))
    for i in range(n + 1):
        if R.random() > skip:
            x, k = x0 + (x1 - x0) * i / n, h * R.choice((.6, .8, 1, 1.5))
            q.prism(x, y, z, z + k, .3, 0, 3, mat)
            if k > h * .9:
                q.box(x, y, z + k * .45, 1.0, .3, .3, mat)


def parapet(q, x, y, w, d, z, mat, sp=3.0, broken=.12):
    """Lo chau mai + gai nhon quanh dinh thap chu nhat."""
    for s in (-1, 1):
        for n, L, ax in ((max(2, int(w / 2.6)), w, 0), (max(2, int(d / 2.6)), d, 1)):
            for i in range(n):
                if R.random() < broken:
                    continue
                t = -L / 2 + (i + .5) * L / n
                px, py = (x + t, y + s * (d / 2 - .4)) if ax == 0 else (x + s * (w / 2 - .4), y + t)
                h = R.uniform(1.3, 2.0)
                q.box(px, py, z, 1.5 if ax == 0 else .8, .8 if ax == 0 else 1.5, h, mat)
                if R.random() < .6:
                    q.prism(px, py, z + h, z + h + sp * R.choice((.5, .8, 1.3)), .32, 0, 3, mat)


def square_tower(q, x, y, w, d, z, mat, sp=3.0, over=1.25, rz=0, corner=True):
    """Thap vuong: than, con son loe ra, lan can gai."""
    old, q.M = q.M, q.M @ at(x, y, 0, rz)
    q.box(0, 0, -60, w * 1.15, d * 1.15, 60 + z * .35, mat, .93)
    q.box(0, 0, z * .3, w, d, z * .7 - 4, mat)
    n = max(3, int(w / 2.4))
    for s in (-1, 1):  # con son
        for i in range(n):
            t = -.5 + (i + .5) / n
            q.box(t * w, s * (d / 2 + .5), z - 6.2, 1.0, 1.6, 2.6, mat)
            q.box(s * (w / 2 + .5), t * d, z - 6.2, 1.6, 1.0, 2.6, mat)
    ow, od = w + 2 * over, d + 2 * over
    q.box(0, 0, z - 4, ow, od, 4, mat)
    q.box(0, 0, z - 1.2, ow + .8, od + .8, .5, mat)
    parapet(q, 0, 0, ow, od, z, mat, sp)
    if corner:
        for i in (-1, 1):
            for j in (-1, 1):
                q.box(i * ow / 2, j * od / 2, z - 5, 1.6, 1.6, 7, mat)
                q.prism(i * ow / 2, j * od / 2, z + 2, z + 2 + sp * 1.7, .8, 0, 4, mat)
    q.M = old


def drum(q, x, y, r, z, mat, sp=2.4, flat_top=False):
    q.prism(x, y, -60, z - 3.5, r * 1.12, r, 12, mat)
    q.prism(x, y, z - 3.5, z - 1.8, r, r * 1.32, 12, mat)
    q.prism(x, y, z - 1.8, z, r * 1.32, r * 1.32, 12, mat)
    if flat_top:
        q.prism(x, y, z, z + .5, r * 1.45, r * 1.45, 12, mat)
        return
    for i in range(10):
        a = i * math.tau / 10
        px, py = x + r * 1.2 * math.cos(a), y + r * 1.2 * math.sin(a)
        if R.random() < .85:
            q.box(px, py, z, 1.1, 1.1, 1.5, mat)
            q.prism(px, py, z + 1.5, z + 1.5 + sp * R.uniform(.5, 1.3), .32, 0, 3, mat)


def spire(q, x, y, w, z, top, mat):
    """Ngon thap manh co cac thap con o goc."""
    q.box(x, y, -60, w * 1.5, w * 1.5, 60 + z * .72, mat)
    q.box(x, y, z * .7, w * 1.15, w * 1.15, z * .3, mat)
    q.box(x, y, z - .5, w * 1.4, w * 1.4, .8, mat)
    q.prism(x, y, z, top - 3, w * .72, .22, 8, mat)
    q.prism(x, y, top - 3.2, top, .2, 0, 4, mat)
    for t in (.3, .55, .78):  # gai la
        r = w * .72 * (1 - t)
        q.prism(x, y, z + (top - z) * t, z + (top - z) * t + .5, r + .1, r + .55, 8, mat)
    for i in (-1, 1):
        for j in (-1, 1):
            q.prism(x + i * w * .72, y + j * w * .72, z - 5, z + (top - z) * .33, .65, 0, 4, mat)


def curtain(q, x0, y0, x1, y1, z, mat, mer=2.4, sp=1.8, th=4, butt=11):
    """Tuong thanh dai, lo chau mai, gai nho, tru op."""
    d = math.hypot(x1 - x0, y1 - y0)
    old, q.M = q.M, q.M @ at(x0, y0, 0, math.degrees(math.atan2(y1 - y0, x1 - x0)))
    q.box(d / 2, 0, -60, d, th, 60 + z, mat)
    q.box(d / 2, 0, z - 1.6, d, th + 1.4, .7, mat)
    n = int(d / mer)
    for i in range(n):
        if R.random() < .1:
            continue
        x = (i + .5) * d / n
        q.box(x, -th / 2 + .4, z, mer * .58, .8, 1.3, mat)
        if R.random() < .75:
            q.prism(x, -th / 2 + .4, z + 1.3, z + 1.3 + sp * R.choice((.6, 1, 1.6)), .26, 0, 3, mat)
    for i in range(int(d / butt) + 1):
        q.box(i * butt, -th / 2 - .8, -60, 2, 2, 60 + z - R.uniform(3, 6), mat)
    q.M = old


def flag(q, x, y, z, h, mat):
    """Cot co nho, co rach bay ve +X."""
    q.box(x, y, z - 2, 3, 3, 3.4, mat)
    q.tube((x, y, z), (x + .5, y, z + h), .22, .14, 4, mat)
    p = [(0, 0), (2.7, .5), (2.3, -1.2), (3.1, -2.2), (1.9, -2.6), (2.0, -4.0), (.9, -3.4), (.0, -2.6)]
    q.face([(x + .5 + a, y, z + h - .3 + b_) for a, b_ in p], (0, -1, 0), mat)


def cliff(q, x, y, rx, ry, z0, z1, mat, seed, lean=0, flare=.55, n=19):
    """Vach da: cac vong nhieu goc canh, dinh khong bang phang."""
    lv, rings = 7, []
    for k in range(lv + 1):
        t = k / lv
        ring = []
        for i in range(n):
            a = i * math.tau / n
            nn = noise.noise((math.cos(a) * 1.7 + seed, math.sin(a) * 1.7, t * 2.2 + seed * .3))
            g = (1 + flare * (1 - t) ** 2) * (1 + .5 * nn) * (1 - .62 * ss(.72, 1, t))
            top = noise.noise((math.cos(a) * 1.3 - seed, math.sin(a) * 1.3, 3.1)) * (z1 - z0) * .10 * t + noise.noise((math.cos(a) * 5 + seed, math.sin(a) * 5, t * 3)) * 3.2 * t
            ring.append((x + rx * g * math.cos(a) + lean * t, y + ry * g * math.sin(a), z0 + (z1 - z0) * t + top))
        rings.append(ring)
    for lo, hi in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            o = (lo[i][0] + lo[j][0] - 2 * x, lo[i][1] + lo[j][1] - 2 * y, 0)
            q.face([lo[i], lo[j], hi[j]], o, mat)
            q.face([lo[i], hi[j], hi[i]], o, mat)
    c = (x + lean, y, sum(p[2] for p in rings[-1]) / n + .5)
    for i in range(n):
        q.face([rings[-1][i], rings[-1][(i + 1) % n], c], (0, 0, 1), mat)


def ruin(q, x, y, z, w, h, mat):
    """Thap do nat: than + hai mieng tuong con dung lech cao."""
    q.box(x, y, z - 6, w, w, h * .6 + 6, mat, .95)
    q.box(x - w * .34, y, z + h * .55, w * .28, w * .8, h * .45, mat, .7)
    q.box(x + w * .36, y, z + h * .55, w * .24, w * .7, h * .28, mat, .6)
    q.box(x + w * .05, y, z + h * .55, w * .2, w * .7, h * .12, mat, .7)
    q.prism(x - w * .4, y, z + h * .95, z + h * 1.3, .5, 0, 3, mat)


def prune(q, test, clamp=None):
    """Bo cac mat co tam thoa test; clamp: keo dinh con lai ve trong gioi han (giu nguyen chuoi so ngau nhien da dung)."""
    F, M_, U, i = [], [], [], 0
    for f, m in zip(q.f, q.m):
        n = 2 * len(f)
        if not test(sum((Vector(q.v[k]) for k in f), Vector()) / len(f)):
            F.append(f); M_.append(m); U += q.uv[i:i + n]
        i += n
    q.f, q.m, q.uv = F, M_, U
    if clamp:
        used = {k for f in F for k in f}
        for k in used: q.v[k] = clamp(q.v[k])


def mesa(q, x0, x1, y, z, mat, seed, slope=(5, 5), steps=3):
    """Doi dinh bang o chan troi: mot tam bong, dinh gan phang, hai dau ha bac."""
    r = random.Random(seed)
    top = [(x0 + (x1 - x0) * i / 14, z + .9 * noise.noise((i * .7, seed, 0)) + (1.1 if r.random() < .15 else 0)) for i in range(15)]
    L, Rr = [], []
    for side, out, w in ((-1, L, slope[0]), (1, Rr, slope[1])):
        x, h = (x0, z) if side < 0 else (x1, z)
        for i in range(steps):
            x2 = x + side * w * r.uniform(.12, .35); h2 = h - (z + 8) / steps * r.uniform(.8, 1.1)
            out.append((x2, h2)); x = x2 + side * w * r.uniform(.4, .8); h = h2 - r.uniform(.2, .8); out.append((x, h))
    pts = [(L[-1][0], -60)] + L[::-1] + top + Rr + [(Rr[-1][0], -60)]
    for (xa, za), (xb, zb) in zip(pts, pts[1:]):
        if xb - xa > .01: q.face([(xa, y, -60), (xb, y, -60), (xb, y, zb), (xa, y, za)], (0, -1, 0), mat)


def skyline():
    a, b, c = B(), B(), B()  # gan, giua, xa
    KEEP, SIL2, SIL3 = (emi("Sil" + n, col, 1) for n, col in (("Keep", (.036, .086, .096)), ("Wall", (.056, .118, .129)), ("Far", (.100, .190, .200))))
    PALE = emi("SilPale", (.21, .39, .41), 1)
    # --- phia bac: tuong thanh dai (thay tu camera 4, 5, 6); bo trong phia tay x < -13 cho bau troi sau tuong trong vuon
    curtain(b, -11, 193, 34, 190, 32, SIL2, 1.9, 2.4)
    curtain(b, 34, 190, 62, 168, 37, SIL2)
    square_tower(b, -10.5, 192, 7, 7, 37, SIL2, 2.6, .8)
    cliff(b, -21, 194, 9, 5, -60, 21, SIL2, 5.2, 3, .6, 25)  # dau tuong do vo tren mom da
    ruin(b, -18.5, 193, 19, 5, 9, SIL2)
    b.box(-15.2, 193, -60, 3.4, 3, 91.5, SIL2, .97)  # lap khe sang giua hai thap
    spikes(b, -11, 34, 188, 33.5, 1.5, 3.2, SIL2)
    spikes(b, 34, 48, 187, 36, 1.5, 3.4, SIL2)
    drum(b, -.5, 191, 3.6, 39.5, SIL2, flat_top=True)
    spire(b, 7, 190, 5.0, 36, 57, SIL2)
    spire(b, 27.5, 192, 2.4, 34, 43, SIL2)
    for x in (12, 31):
        b.box(x, 191, 30, 2.6, 2.6, 5.5, SIL2)
        b.prism(x, 191, 35.5, 37.5, 1.9, 0, 4, SIL2)
    flag(b, 16, 190, 34, 9, SIL2)
    flag(b, 23, 189, 34, 10, SIL2)
    ruin(b, 41, 184, 34, 8, 17, SIL2)
    # --- phao dai lon phia dong bac
    square_tower(a, 57, 154, 25, 24, 55, KEEP, 4.0, 1.6, rz=-8)
    # mep tay cua phao dai ha dan theo bac vo, khong de mot canh thang dung don doc (camera 11, 12)
    for x, w, z in ((44, 5, 46), (40.5, 4, 40), (38, 3, 35.5), (35, 4, 31), (31.5, 5, 27)):
        a.box(x, 149, -60, w, 7, 60 + z, KEEP, .9)
        for k in range(3):
            a.box(x + (k - 1) * w * .3, 146, z - .5, w * .22, 2, R.uniform(.6, 2.6), KEEP, .7)
        a.prism(x - w * .3, 146, z, z + R.uniform(2.5, 5), .3, 0, 3, KEEP)
    cliff(a, 37, 152, 9, 6, -60, 21, KEEP, 8.3, 2, .2, 23)
    a.box(57, 138, 40, 3.4, 4, 9, KEEP)
    a.box(66, 139, 24, 2.6, 4, 20, KEEP)
    # --- dan mo ve phia dong
    curtain(b, 74, 158, 128, 138, 27, SIL2, sp=2.6)
    square_tower(b, 106, 134, 11, 11, 42, SIL2, 3.4, 1.0, rz=12)
    spire(b, 91, 150, 3.2, 30, 41, SIL2)
    square_tower(c, 128, 164, 15, 13, 46, SIL3, 3.4, 1.0)
    square_tower(b, 126, 104, 13, 13, 34, SIL2, 3, 1.0, rz=30)
    drum(c, 138, 126, 6, 40, SIL3)
    curtain(b, 126, 104, 138, 60, 20, SIL2)
    # --- tay bac: cum vach da va phe tich rat mo, thap de khong che troi sau tuong
    cliff(c, -103, 208, 21, 15, -60, 21, SIL3, 3.3, 4)
    square_tower(c, -101, 206, 8.5, 8.5, 41, SIL3, 3, .8)
    square_tower(c, -112, 208, 6, 6, 32, SIL3, 2.4, .7, corner=False)
    ruin(c, -90, 206, 18, 7, 9, SIL3)
    cliff(c, -76, 228, 15, 10, -60, 9, SIL3, 7.7)
    b.box(-77, 227, 5, 1.6, 1.6, 9, SIL3); b.prism(-77, 227, 14, 18, 1.2, 0, 4, SIL3)
    cliff(c, -52, 235, 17, 9, -60, 6.5, SIL3, 1.2)
    cliff(c, -26, 200, 13, 8, -60, 4, SIL3, 5.4)
    cliff(c, -61, 172, 11, 8, -60, 1.5, SIL3, 9.1)
    # --- tay: vach da don doc co thap do (camera 8, 9, 10)
    cliff(c, -160, 54, 10, 13, -60, 19, PALE, 2.6, -2, .15, 27)
    cliff(c, -158, 74, 11, 14, -60, 10, PALE, 6.1, 0, .3, 23)
    cliff(c, -157, 36, 8, 8, -60, 4, PALE, 4.9, 0, .3, 21)
    c.box(-161, 50, 10, 6, 6.5, 20, PALE, .93)  # thap vo: hai goc tuong con dung lech cao
    for y, w, z, h in ((47.8, 1.6, 28, 9), (49.4, 1.3, 28, 5.5), (50.8, 1.2, 28, 2.4), (52.4, 1.5, 28, 6.5)):
        c.box(-161, y, z, 4, w, h, PALE, .75)
        c.prism(-161, y + .3, z + h - .4, z + h + 2.2, .4, 0, 3, PALE)
    spire(c, -161, 60, 1.8, 24, 35, PALE)
    curtain(c, -157, 78, -157, 63, 13, PALE, 2, 1.8, 3)
    cliff(c, -150, 118, 12, 9, -60, 5, PALE, 4.4)
    # troi ngay sau tuong trong vuon phai trong: cat dau tay cua tuong thanh va cum thap tay bac, thay bang doi dinh bang rat mo
    west = lambda p: p[0] < 3.4 and p[1] > 180
    prune(b, west, lambda p: (max(p[0], 3.4), p[1], p[2]) if p[1] > 180 else p)
    prune(c, lambda p: p[0] < -12 and p[1] > 160)
    V1, V2, V3_ = (emi("Sil" + n, col, 1) for n, col in (("MesaNear", (.050, .108, .118)), ("MesaFar", (.085, .165, .176)), ("Haze", (.122, .235, .250))))
    keep = R.getstate()
    for x, w, z in ((2.3, 2.6, 28.5), (.3, 2.2, 22.5), (-1.8, 2.6, 16)): b.box(x, 193, -60, w, 3, 60 + z, SIL2, .97)     # dau tuong vo bac thang
    ruin(c, -5.5, 193.5, 9, 4, 6, V3_); ruin(c, -13.5, 194, 7, 4, 5, V3_); cliff(c, -11, 196, 10, 4, -60, 8, V3_, 5.2, 2, .5, 25)
    R.setstate(keep)
    mesa(c, -1, 26, 187.0, 9.5, V1, 3, (9, 8)); mesa(c, -22, 6, 186.0, 6.2, V1, 5, (12, 9)); mesa(c, -30, 40, 198, 12.0, V2, 8, (16, 10))
    mesa(c, -150, -116, 214, 16.0, V3_, 11, (14, 22), 5); mesa(c, -108, -84, 222, 7.0, V3_, 13, (6, 14))
    a.finish("VistaKeep", "Vista"); b.finish("VistaWalls", "Vista"); c.finish("VistaFar", "Vista")


# ------------------------------------------------------------------ 2. The Seal Rift
def ribbon(q, p0, p1, w0, w1, mat, n=(0, -1, 0)):
    """Soi phang tu p0 den p1, nam trong mat phang co phap tuyen n."""
    p0, p1, n = Vector(p0), Vector(p1), Vector(n)
    o = n.cross(p1 - p0)
    if o.length < .01:
        return
    o.normalize()
    q.face([p0 - o * w0 / 2, p1 - o * w1 / 2, p1 + o * w1 / 2, p0 + o * w0 / 2], n, mat)


def table(rows, z):
    for a, b_ in zip(rows, rows[1:]):
        if z <= b_[0]:
            t = max(0, (z - a[0]) / (b_[0] - a[0]))
            return [u + (v - u) * t for u, v in zip(a[1:], b_[1:])]
    return list(rows[-1][1:])


def rift():
    CORE = emi("RiftCore", (1, .92, .42), 1.0)
    MID = emi("RiftMid", (1, .90, .32), .66)
    LOW = emi("RiftLow", (1, .88, .24), .38)
    CRACK = emi("RiftCrack", (1, .90, .28), .42)
    FAINT = emi("RiftFaint", (.85, .80, .24), .24)
    q = B()
    q.M = at(RX, RY, 0, YAW)
    # duong tam gay khuc + be rong: khe manh, nhon hai dau, khong co than/tan
    spine = [(34, 1.2, .1), (38, .3, 1.1), (43, 1.3, 2.3), (50, -.4, 2.9), (55, 1.0, 4.3), (63, -.8, 4.6), (69, .8, 6.0), (78, -.6, 6.4), (85, 1.1, 5.4),
             (94, -.3, 5.0), (100, 1.2, 3.4), (110, .2, 2.4), (120, 1.6, 1.1), (134, .9, .1)]
    mid = lambda z: table(spine, z)

    def sliver(z0, L, u, w, mat, y):
        """Manh kinh dai doc theo khe: nhon hai dau, gay khuc theo duong tam."""
        n = max(2, int(L / 4))
        P = []
        for k in range(n + 1):
            z = min(133, z0 + L * k / n)
            c, ww = mid(z)
            P.append(Vector((c + u * ww / 2 + R.gauss(0, .10), y, z)))
        for k in range(n):
            f = lambda t: w * (1 - abs(2 * t - .9) ** 1.6) if 0 < t < 1 else .02
            ribbon(q, P[k], P[k + 1], max(.02, f(k / n)), max(.02, f((k + 1) / n)), mat)
    for k in range(80):  # ruot mo
        sliver(R.uniform(34, 112), R.uniform(7, 20), R.uniform(-1.1, 1.1), R.uniform(.35, .85), FAINT if k % 3 else LOW, -.01 * k)
    for k in range(210):  # soi sang dan vao giua
        u = max(-1.05, min(1.05, R.gauss(0, .5)))
        m = CORE if abs(u) < .22 and R.random() < .8 else MID if abs(u) < .6 and R.random() < .7 else LOW
        sliver(R.uniform(35, 118), R.uniform(4, 17), u, R.uniform(.12, .46), m, -1  - .01 * k)
    for k in range(34):  # manh tach roi hai ben mep
        s_ = R.choice((-1, 1))
        sliver(R.uniform(37, 112), R.uniform(3, 11), s_ * R.uniform(1.15, 2.0), R.uniform(.08, .28), R.choice((LOW, CRACK, FAINT)), -.5)

    # vet nut kinh: duong thang cat NGANG qua khe roi dung lai o vong an; it nhanh, khong toe nhu canh cay
    glass, tips = [], []
    for z, deg, l0, l1 in ((45, -56, 3, 6), (50, 47, 9, 5), (55, 24, 6, 15), (60, -14, 17, 13), (66, 21, 13, 21), (71, -40, 20, 12), (75, 5, 23, 19),
                           (79, 52, 14, 22), (83, -23, 21, 23), (88, 16, 19, 14), (93, -52, 15, 19), (98, 33, 22, 12), (104, -9, 13, 20), (111, 44, 9, 13)):
        c = Vector((mid(z)[0], -.3, z))
        for sg, L in ((-1, l0), (1, l1)):
            a, p, w = math.radians(deg + R.uniform(-5, 5)) + (math.pi if sg < 0 else 0), c, R.uniform(.2, .36)
            n = max(2, int(L / 5))
            for k in range(n):
                p1 = p + Vector((math.cos(a), 0, math.sin(a))) * L / n
                w1 = w * .74
                ribbon(q, p, p1, w, w1, MID if k == 0 else CRACK if k < 3 else FAINT)
                if k and R.random() < .28:  # mot nhanh ngan, thang
                    b_ = a + R.choice((-1, 1)) * math.radians(R.uniform(35, 70))
                    ribbon(q, p1, p1 + Vector((math.cos(b_), 0, math.sin(b_))) * R.uniform(2.5, 6), w1 * .8, .05, FAINT)
                p, w, a = p1, w1, a + math.radians(R.uniform(-8, 8))
                if k == n // 2:
                    tips.append((sg, z, Vector(p)))
    for sg in (-1, 1):  # vai soi noi cac vet nut thanh o kinh
        t = [p for g, _, p in sorted(tips, key=lambda e_: e_[2].z) if g == sg]
        for a, b_ in zip(t, t[1:]):
            if R.random() < .62 and 2 < (b_ - a).length < 13:
                m = a.lerp(b_, R.uniform(.35, .65)) + Vector((sg * R.uniform(-1.2, .6), 0, 0))
                ribbon(q, a, m, .16, .10, FAINT); ribbon(q, m, b_, .10, .16, FAINT)
                c = Vector((mid(m.z)[0], -.2, m.z))
                glass.append([q.M @ v for v in (a, m, b_, c)])
    soft_mesh("FogVolumeRaysPanes", glass, [[(R.uniform(.1, .6), R.uniform(.08, .8)) for _ in range(4)] for _ in glass],
              ray_material("RiftPanes", (1, .88, .36), .09))

    # vong an bat giac vo: cung da mon, canh sut me, mot hai duong khac mo
    GROOVE = emi("SealGroove", (1, .76, .30), .30)
    RO, RI, TH = 26, 22.2, 1.8
    base = q.M @ Matrix.Translation((.5, -4, RZ)) @ Matrix.Rotation(math.radians(8), 4, "X") @ Matrix.Rotation(math.radians(-11), 4, "Z")

    def pt(a, r, y=0.):
        """Diem tren vong bat giac tai goc a (do), ban kinh apothem r."""
        k = r / math.cos(math.radians((a % 45) - 22.5))
        return Vector((k * math.cos(math.radians(a)), y, k * math.sin(math.radians(a))))

    def arc(a0, a1, M_, seed):
        old, q.M = q.M, M_
        n = max(3, int((a1 - a0) / 1.9))
        A = sorted([a0 + (a1 - a0) * k / n + (R.uniform(-.5, .5) if 0 < k < n else 0) for k in range(n + 1)] + [c for c in range(45, 361, 45) if a0 + 1 < c < a1 - 1])
        rows = []
        for k, a in enumerate(A):
            ch = lambda s_: .45 * noise.noise((a * .16, seed, s_)) + .22 * noise.noise((a * .6, seed, s_)) + (.9 if R.random() < .09 else 0)
            end = 1.1 * R.random() if k in (0, len(A) - 1) else 0
            ro, ri = RO - abs(ch(1.7)) - end, RI + abs(ch(5.1)) + end
            rows.append([pt(a, ri, .5), pt(a, ri + .35, 0), pt(a, ro - .35, 0), pt(a, ro, .5), pt(a, ro, TH), pt(a, ri, TH)])
        for r0, r1 in zip(rows, rows[1:]):
            cen = sum(r0 + r1, Vector()) / 12
            for i in range(6):
                f = [r0[i], r0[(i + 1) % 6], r1[(i + 1) % 6], r1[i]]
                q.face(f, sum(f, Vector()) / 4 - cen, PLAIN)
        for r_, s_ in ((rows[0], -1), (rows[-1], 1)):
            t = pt(A[0], 1).cross(Vector((0, 1, 0))) * -s_
            q.face(r_, t, PLAIN)
        for r_, w in ((RI + 1.15, .20), (RO - 1.0, .13)):  # duong khac, dut quang cho bi mon
            for a, b_ in zip(A, A[1:]):
                if noise.noise((a * .13, seed + 9, r_)) > (-.16 if w > .15 else .06):
                    ribbon(q, pt(a, r_, -.05), pt(b_, r_, -.05), w, w, GROOVE)
        q.M = old

    def drift(a, out, dz, rx, ry, rz):
        """Manh roi khoi vong: day ra theo ban kinh, xoay quanh tam manh."""
        c = pt(a, (RO + RI) / 2)
        m = Matrix.Identity(4)
        for g, ax in ((rz, "Z"), (ry, "Y"), (rx, "X")):
            m = m @ Matrix.Rotation(math.radians(g), 4, ax)
        return base @ Matrix.Translation(c * (1 + out) + Vector((0, 0, dz))) @ m @ Matrix.Translation(-c)
    for k, (a0, a1, out, dz, rx, ry, rz) in enumerate(((-38, 14, 0, 0, 0, 0, 0), (19, 38, .03, -.6, 5, 3, -6), (43, 101, .01, 0, 1, 0, 2), (112, 158, 0, 0, -2, -1, 2),
                                                       (163, 181, -.05, -1.4, 10, -9, 10), (186, 229, .01, 0, 1, 1, -2), (238, 251, .06, -1.2, 16, 14, 8), (297, 316, .04, -.8, -8, -7, -9))):
        arc(a0, a1, drift((a0 + a1) / 2, out, dz, rx, ry, rz), k * 3.7)
    for _ in range(70):  # vun da bay quanh
        a = R.uniform(0, 360)
        c = base @ (pt(a, R.gauss(24.5, 3.5)) + Vector((0, R.uniform(-3, 3), 0)))
        s = R.uniform(.12, .65)
        old, q.M = q.M, Matrix.Translation(c) @ Matrix.Rotation(R.random() * 6, 4, (R.random(), R.random(), .3))
        q.prism(0, 0, -s, s * R.uniform(.5, 1.3), s * .8, s * .3, R.choice((3, 4)), PLAIN)
        q.M = old
    q.finish("SealRift", "Vista")


def filaments():
    """Nhom vet nut nho, mo, phia sau tuong phai khu vuon (camera 14, 15, 16: goc tren ben phai).
    Tat ca nam trong MOT mat phang dung di qua san chinh (0, 5): tu camera 4-7 nhin dung canh nen gan nhu vo hinh."""
    F1 = emi("RiftVeinA", (.92, .84, .27), .50)
    F2 = emi("RiftVeinB", (.84, .80, .28), .26)
    q, K, Y0, cy = B(), .05, 5, 66
    nor = Vector((-1, -K, 0)).normalized()

    def S(sx, sy):
        """Toa do man hinh cua camera 15 (0..1) -> diem tren mat phang."""
        r = (sx - .5) * 1.5 / 1.055
        y = (36 + K * Y0 + r * cy) / (r + K)
        el = math.tan(math.radians(6.3) + math.atan((.5 - sy) / 1.185))
        return Vector((-K * (y - Y0), y, 1.1 + el * (y - cy)))

    def stroke(ax, ay, bx, by, wd, mat, jag=0, n=6):
        """Net ve tren man hinh; bo phan xuong thap (camera 10, 11) hoac ra sau tuong."""
        P = [(ax + (bx - ax) * t / n, ay + (by - ay) * t / n) for t in range(n + 1)]
        P = [(x + R.gauss(0, jag), y + R.gauss(0, jag) * 1.78) if 0 < t < n else (x, y) for t, (x, y) in enumerate(P)]
        for (x0, y0), (x1, y1) in zip(P, P[1:]):
            if all(.585 < x < 1.0 and y < .15 - .10 * (.95 - x) for x, y in ((x0, y0), (x1, y1))):
                p0, p1 = S(x0, y0), S(x1, y1)
                ribbon(q, p0, p1, wd * (p0.y - cy), wd * (p1.y - cy), mat, nor)
    # hai vong an bat giac dong tam, da nut: moi goc co mot vet ran noi hai vong
    def corner(rad, k):
        a = math.radians(22.5 + 45 * k)
        return .90 + rad * math.cos(a), -.10 + 1.78 * rad * math.sin(a)
    for rad, wd, mat in ((.125, .0016, F2), (.195, .0026, F1), (.212, .0012, F2)):
        for k in range(8):
            (ax, ay), (bx, by) = corner(rad, k), corner(rad, k + 1)
            for t0, t1 in ((0, .62), (.70, 1)) if k % 3 == 1 else ((0, 1),):
                stroke(ax + (bx - ax) * t0, ay + (by - ay) * t0, ax + (bx - ax) * t1, ay + (by - ay) * t1, wd, mat)
    for k in range(8):
        stroke(*corner(.125, k), *corner(.195, k), .0013, F2, .004, 5)
    q.finish("SealRiftVeins", "Vista")
    sq = [(-1, -1), (1, -1), (1, 1), (-1, 1)]  # quang mo cung nam trong mat phang do
    soft_mesh("FogVolumeRaysVeinHalo", [[S(.86 + i * .20, -.12 - k * .34) for i, k in sq]], [sq], ray_material("VeinHalo", (.85, .80, .34), .10, True))


# ------------------------------------------------------------------ 3. tia sang + quang sang (cong mau, trong suot)
def ray_material(name, col, k, halo=False, bank=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N_ = lambda t: nt.nodes.new("ShaderNode" + t)
    L = nt.links.new
    out, ad, em, tr, uv, sep = N_("OutputMaterial"), N_("AddShader"), N_("Emission"), N_("BsdfTransparent"), N_("UVMap"), N_("SeparateXYZ")
    uv.uv_map = "UVMap"
    L(uv.outputs[0], sep.inputs[0])

    def cr(sock, stops):
        r = N_("ValToRGB")
        r.color_ramp.interpolation = "EASE"
        el = r.color_ramp.elements
        while len(el) < len(stops):
            el.new(.5)
        for e_, (p, v) in zip(el, stops):
            e_.position = p
        for e_, (p, v) in zip(el, stops):
            e_.color = (v, v, v, 1)
        L(sock, r.inputs[0])
        return r.outputs[0]

    def mul(a, b_):
        n = N_("Math"); n.operation = "MULTIPLY"
        L(a, n.inputs[0])
        if isinstance(b_, (int, float)): n.inputs[1].default_value = b_
        else: L(b_, n.inputs[1])
        return n.outputs[0]
    if bank:  # tron (khong cong): duoi dac, tren tan
        s = cr(sep.outputs["Y"], [(0, 1), (.5, .92), (1, 0)])
        mx = N_("MixShader")
        em.inputs[0].default_value = (*col, 1)
        L(s, mx.inputs[0]); L(tr.outputs[0], mx.inputs[1]); L(em.outputs[0], mx.inputs[2]); L(mx.outputs[0], out.inputs[0])
        nt.nodes.remove(ad)
        m.surface_render_method = "BLENDED"
        return m
    if halo:
        gr = N_("TexGradient"); gr.gradient_type = "SPHERICAL"
        L(uv.outputs[0], gr.inputs[0])
        s = cr(gr.outputs[1], [(0, 0), (.45, .16), (1, 1)])
    else:
        s = mul(cr(sep.outputs["X"], [(0, 0), (.25, .28), (.5, 1), (.75, .28), (1, 0)]), cr(sep.outputs["Y"], [(0, 0), (.12, .9), (.45, .5), (1, 0)]))
    em.inputs[0].default_value = (*col, 1)
    L(mul(s, k), em.inputs[1])
    L(em.outputs[0], ad.inputs[0]); L(tr.outputs[0], ad.inputs[1]); L(ad.outputs[0], out.inputs[0])
    m.surface_render_method = "BLENDED"
    m.use_transparent_shadow = True
    return m


def soft_mesh(name, quads, uvs, mat):
    me = bpy.data.meshes.new(name)
    v = [p for q_ in quads for p in q_]
    me.from_pydata(v, [], [tuple(range(i, i + 4)) for i in range(0, len(v), 4)])
    me.materials.append(mat)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", [c for u in uvs for p in u for c in p])
    me.update()
    o = place(name, me, "FX")
    o.visible_shadow = False
    return o


def rays():
    quads, uvs = [], []
    n, T = 22, at(RX, RY, 0, YAW)
    for i in range(n):
        t = (i + R.uniform(.1, .9)) / n * 2 - 1  # -1..1: trai sang phai
        x0, z0 = t * 13 + R.uniform(-2, 2), 88 - abs(t) * 10 + R.uniform(-7, 7)
        x1, z1 = t * 62 + 7 + R.uniform(-5, 5), R.uniform(8, 24)
        y, w0, w1 = -8 - i * .4, R.uniform(.8, 2), R.choice((6, 9, 13, 18))
        quads.append([T @ Vector(p) for p in ((x0 - w0, y, z0), (x0 + w0, y, z0), (x1 + w1, y - 6, z1), (x1 - w1, y - 6, z1))])
        uvs.append([(0, 0), (1, 0), (1, 1), (0, 1)])
    soft_mesh("FogVolumeRays", quads, uvs, ray_material("RiftRays", (.80, .82, .46), .06))
    # suong trang bay truoc chan tuong thanh: lam chan lau dai tan dan
    # (dai khep kin quanh ban do, ngay truoc cac bong xa; cung lam mem duong chan suong)
    path = [(-134, 10), (-136, 110), (-116, 165), (-60, 185), (12, 183), (17, 138), (84, 129), (110, 94), (120, 55), (120, -20), (20, -62), (-90, -62)]
    q_ = [[(*a, -45), (*b_, -45), (*b_, 36), (*a, 36)] for a, b_ in zip(path, path[1:] + path[:1])]
    soft_mesh("FogVolumeRaysBank", q_, [[(0, 0), (1, 0), (1, 1), (0, 1)]] * len(q_), ray_material("FogBank", (.106, .240, .254), 1, bank=True))
    # quang sang mem sau khe nut, thay cho bloom
    sq = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    h = [[T @ Vector((i_ * w, 3, RZ + dz + k * hh)) for i_, k in sq] for w, hh, dz in ((9, 48, 0), (24, 52, 2), (52, 50, 6))]
    soft_mesh("FogVolumeRaysHalo", h, [sq] * 3, ray_material("RiftHalo", (1, .78, .28), .12, True))
    # man suong sang nhat o chan troi, sau cac bong xa: bac va tay
    m = [[(-5 + i_ * 230, 252, 28 + k * 52) for i_, k in sq], [(-176, 62 + i_ * 120, 16 + k * 50) for i_, k in sq]]
    front = [[(16 + i_ * 105, 127, 6 + k * 32) for i_, k in sq]]  # lop man truoc chan tuong thanh
    soft_mesh("FogVolumeRaysMist", m, [sq] * 2, ray_material("HorizonMist", (.44, .82, .86), .50, True))
    soft_mesh("FogVolumeRaysMistFront", front, [sq], ray_material("FrontMist", (.40, .84, .88), .10, True))


# ------------------------------------------------------------------ 4. tan lua
def embers():
    m = plant("Ember", (0, 0, 0))              # vien la that, tu phat sang
    p_ = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    p_.inputs["Emission Color"].default_value, p_.inputs["Emission Strength"].default_value = (1, .52, .01, 1), .8
    EMB = add("EMBER", m)
    q, cams = B(), [Vector(c[0]) for c in CAMS]
    zones = [(640, -15, 16, 2, 46, 13), (380, -46, -12, 2, 40, 10), (430, -56, -18, 40, 102, 12)]
    for n, x0, x1, y0, y1, top in zones:
        k = 0
        while k < n:
            x, y = R.uniform(x0, x1), R.uniform(y0, y1)
            on = edge(x, y) < 0
            z = H(x, y) + .25 + (top * R.random() ** 1.4) if on else R.uniform(-5, top)
            p = Vector((x, y, z))
            if min((p - c).length for c in cams) < 2.6:
                continue
            L = R.choice((.03, .04, .05, .05, .06, .07, .08, .10)) if R.random() > .05 else .08
            d = Vector((R.gauss(.5, 1), R.gauss(0, 1), R.gauss(0, .7))).normalized()
            s = d.cross(Vector((R.gauss(0, 1), R.gauss(0, 1), R.gauss(0, 1)))).normalized()
            u = d.cross(s)
            card(q, [p - d * L * .6, p + u * L * R.uniform(.08, .22), p + d * L * .6], s, L * .62, "leaf_" + R.choice(("ochre", "rust")), EMB)
            k += 1
    o = q.finish("Embers", "FX")
    o.visible_shadow = False


def build():
    skyline()
    rift()
    filaments()
    rays()
    embers()
    o = light("RiftGlow", "SUN", (RX, RY, RZ), .18, (1, .80, .42), target=(-10, 20, 0))
    o.data.angle = math.radians(8)
    o.data.volume_factor = 0
