"""San da bac nha nguyen: san lat vo, bac thang, san go gay, hai tru cong, lan can vom cheo, cau go di ve phia tay.
LUU Y: hai tru cong dat o dau ngoai san go (y 16-17.4), khong phai y 11.6, vi chi o do moi khop anh 4, 5 va 7.
Mui san sup la mot mat doc duy nhat, cao do lay tu dz(x, y), duong vien tu span(y).
West_wall() bit loi di men mat nha nguyen sang phia tay: tu san nay chi di tiep duoc bang cau go (walk.sealed() kiem tra dieu do).
done() bo cac mat khong diem nhin nao trong NEAR/FAR thay duoc: them loi di moi thi phai them diem nhin."""
from kit import *
import bmesh

DECK = 1.2                      # cao do mat san go
STAIR = 2.5                     # nua be rong long bac thang (ca ma thang = 3.25)
Y0, TREAD = 11.1, .32            # chan bac thang, be rong mat bac
Y1 = Y0 + 6 * TREAD             # mep truoc san go
GATE_L, GATE_R = (-5.55, 17.4), (5.1, 16.4)
RX0, RX1, RY, RW = -3.2, -16.6, 14.8, 1.4  # cau go
WEST = -10.4                    # tuong bit loi ben trai: tu tru op nha phu ra toi lan can, chi con duong cau go
U = random.uniform
G = random.gauss


def tinted(name, src, col, tile):
    """Ban sao mot vat lieu co san nhan voi mau (dung chung texture)."""
    m = M[src].copy()
    m.name = name
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    k = nt.nodes.new("ShaderNodeMix")        # glTF doc nut nay thanh baseColorFactor
    k.data_type, k.blend_type, k.inputs[0].default_value = "RGBA", "MULTIPLY", 1
    k.inputs[7].default_value = (*col, 1)
    nt.links.new(p.inputs["Base Color"].links[0].from_socket, k.inputs[6])
    nt.links.new(k.outputs[2], p.inputs["Base Color"])
    p.inputs["Roughness"].default_value = .56
    return add(name, m, tile)


SLATE = tinted("TerraceSlate", PLAIN, (.56, .62, .80), 2.2)     # da phien sam, anh xanh tim
DSL = tinted("TerraceDarkSlate", PLAIN, (.27, .30, .42), 2.2)   # da phien toi cua san gay
AGED = tinted("TerraceAgedStone", PLAIN, (.50, .47, .43), 2.6)  # da am nau toi cua tru cong
MOSS = tinted("TerraceMoss", GROUND, (.70, .82, .40), 1.6)
PALE = add("PALEWOOD", material("TerracePaleWood", ramp(grain * .65 + fine * .35, (.07, .07, .084), (.45, .43, .45)), grain * .5 + fine * .2, 3, .78), 1.5)  # dam bac mau
OLD = tinted("TerraceOldWood", PALE, (.25, .285, .39), 1.5)      # van cu, xam tim
VINE = tinted("TerraceVine", PALE, (.70, .82, 1.0), 1.2)      # day gai xam xanh
DEAD = tinted("TerraceDeadWood", PALE, (.60, .56, .52), 1.5)   # than cay chet
for i_ in (MOSS, AGED, DEAD):
    next(n for n in M[i_].node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Roughness"].default_value = .8
next(n for n in M[OLD].node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Roughness"].default_value = .70


# ------------------------------------------------------------------ hinh co ban rieng
def nz(x, y, z, s=1.0):
    return noise.noise(Vector((x * s, y * s, z * s)))


def ero(q, x, y, prof, n=12, mat=PLAIN, amp=.04, sq=False, rot=0.0, top=True, k=2.2):
    """Khoi tien (z, r) bi bao mon. sq: tiet dien vuong."""
    R = []
    for z, r in prof:
        ring = []
        for i in range(n):
            a = rot + i * math.tau / n
            c, s = math.cos(a), math.sin(a)
            m = 1 / max(abs(c), abs(s)) if sq else 1
            rr = r * m + nz(x + c * r, y + s * r, z, k) * amp + nz(x + c * r, y + s * r, z + 7, k * 3) * amp * .5
            ring.append((x + c * rr, y + s * rr, z))
        R.append(ring)
    for j in range(len(R) - 1):
        dz, dr = prof[j + 1][0] - prof[j][0], prof[j + 1][1] - prof[j][1]
        for i in range(n):
            i2 = (i + 1) % n
            a = rot + (i + .5) * math.tau / n
            q.face([R[j][i], R[j][i2], R[j + 1][i2], R[j + 1][i]], (math.cos(a) * dz, math.sin(a) * dz, -dr), mat)
    if top:
        zt = prof[-1][0]
        c = (x, y, zt + .01)
        for i in range(n):
            q.face([R[-1][i], R[-1][(i + 1) % n], c], (0, 0, 1), mat)


def extrude(q, poly, z0, h, mat):
    """Da giac (x, y) nguoc chieu kim dong ho -> tam day."""
    q.face([(a, b, z0 + h) for a, b in poly], (0, 0, 1), mat)
    q.face([(a, b, z0) for a, b in poly], (0, 0, -1), mat)
    for (a, b), (c, d) in zip(poly, poly[1:] + poly[:1]):
        q.face([(a, b, z0), (c, d, z0), (c, d, z0 + h), (a, b, z0 + h)], (d - b, a - c, 0), mat)


def plank(q, L, w, h=.06, s0=0.0, s1=0.0, mat=WOOD):
    """Van go doc truc +Y tu 0 den L, dau co the gay nham nho."""
    def end(y, s, sgn):
        if s <= 0:
            return [(sgn * w / 2, y), (-sgn * w / 2, y)]
        t = sorted((U(.15, .45), U(.55, .85)))
        d = 1 if sgn > 0 else -1
        ys = [y - d * s * U(.2, .9), y - d * s * U(0, .2), y - d * s * U(.5, 1), y - d * s * U(0, .5)]
        xs = [sgn * w / 2, sgn * w * (.5 - t[0]), sgn * w * (.5 - t[1]), -sgn * w / 2]
        return list(zip(xs, ys))
    extrude(q, end(0, s0, -1) + end(L, s1, 1), -h, h, mat)


def put(q, m, fn, *a, **k):
    old = q.M
    q.M = old @ m
    fn(q, *a, **k)
    q.M = old


def loose(q, x, y, z, L, w=.24, rz=None, ry=None, h=.06, mat=WOOD):
    put(q, tilt(x, y, z, G(0, 3) if ry is None else ry, G(0, 3), U(0, 360) if rz is None else rz), plank, L, w, h, U(.1, .4), U(.1, .5), mat)


def bar(q, a, b, w, h=None, mat=WOOD):
    """Dam go tiet dien chu nhat giua hai diem bat ky."""
    a, b = Vector(a), Vector(b)
    old = q.M
    q.M = old @ Matrix.Translation(a) @ (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4()
    q.box(0, 0, 0, w, h or w, (b - a).length, mat, taper=U(.86, 1))
    q.M = old


def curve(pts, sub):
    """Duong Catmull-Rom qua cac diem."""
    P = [Vector(p) for p in pts]
    P = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    C_ = []
    for i in range(1, len(P) - 2):
        a, b, c, d = P[i - 1:i + 3]
        for k in range(sub):
            t = k / sub
            C_.append(((b * 2) + (c - a) * t + (a * 2 - b * 5 + c * 4 - d) * t * t + (b * 3 - a - c * 3 + d) * t ** 3) / 2)
    C_.append(P[-2])
    return C_


def limb(q, pts, r0, r1, n=7, sub=4, mat=BARK, wob=.05):
    """Than/re cay cong muot co muc u."""
    C_ = curve(pts, sub)
    m = len(C_)
    up, R = Vector((0, 0, 1)), []
    for i, p in enumerate(C_):
        d = (C_[min(i + 1, m - 1)] - C_[max(i - 1, 0)]).normalized()
        s = d.cross(up if abs(d.z) < .9 else Vector((1, 0, 0))).normalized()
        t = s.cross(d)
        r = (r0 + (r1 - r0) * i / (m - 1)) * U(.88, 1.14)
        R.append([p + (s * math.cos(j * math.tau / n) + t * math.sin(j * math.tau / n)) * r * (1 + G(0, wob)) for j in range(n)])
    for i in range(m - 1):
        c = (C_[i] + C_[i + 1]) / 2
        for j in range(n):
            f = [R[i][j], R[i][(j + 1) % n], R[i + 1][(j + 1) % n], R[i + 1][j]]
            q.face(f, sum(f, Vector()) / 4 - c, mat)
    q.face(R[0], C_[0] - C_[1], mat)
    q.face(R[-1], C_[-1] - C_[-2], mat)
    return C_


def stick(q, a, b, r0, r1=0, n=3, mat=BARK):
    """Nhu B.tube nhung thon duoc toi mui nhon (tube co ban kinh toi thieu .012)."""
    a, b = Vector(a), Vector(b)
    old = q.M
    q.M = old @ Matrix.Translation(a) @ (b - a).to_track_quat("Z", "Y").to_matrix().to_4x4()
    if r1:
        ring = lambda r, z: [(r * math.cos(i * math.tau / n), r * math.sin(i * math.tau / n), z) for i in range(n)]
        A, C_, L = ring(r0, 0), ring(r1, (b - a).length), (b - a).length
        for i in range(n):
            j, m = (i + 1) % n, (i + .5) * math.tau / n
            q.face([A[i], A[j], C_[j], C_[i]], (math.cos(m), math.sin(m), 0), mat)
    else:
        q.prism(0, 0, 0, (b - a).length, r0, 0, n, mat)
    q.M = old


def thorn(q, p, d, L, r, mat):
    """Gai that: goc xoe, than cong, mui nhon."""
    p, d = Vector(p), Vector(d).normalized()
    s = d.cross(Vector((G(0, .3), G(0, .3), 1))).normalized()
    u = s.cross(d)
    c = [p + d * L * t + (Vector((0, 0, 1)) + s * .3) * L * .62 * t * t for t in (0, .22, .6, 1)]
    R = [[c[k] + (s * math.cos(j * math.pi / 2) + u * math.sin(j * math.pi / 2)) * r * w for j in range(4)] for k, w in ((0, 1.5), (1, .85), (2, .45))]
    for k in range(3):
        for j in range(4):
            f = [R[k][j], R[k][(j + 1) % 4]] + ([R[k + 1][(j + 1) % 4], R[k + 1][j]] if k < 2 else [c[3]])
            q.face(f, sum(f, Vector()) / len(f) - (c[k] + c[k + 1]) / 2, mat)


def twig(q, p, d, L, r, lv=0):
    """Canh gai kho phan nhanh."""
    d = Vector(d).normalized()
    p = Vector(p)
    for i in range(4):
        d = (d + Vector((G(0, .22), G(0, .22), G(.05, .18)))).normalized()
        e_ = p + d * L / 4
        stick(q, p, e_, r, r * .8, 4 if lv == 0 else 3)
        if lv < 2 and random.random() < .75:
            twig(q, e_, d + Vector((G(0, .8), G(0, .8), G(0, .5))), L * U(.35, .6), r * .6, lv + 1)
        if random.random() < .6:
            t = Vector((G(0, 1), G(0, 1), G(0, 1))).normalized()
            stick(q, e_, e_ + t * (.04 + r * 3), r * .7)
        p, r = e_, r * .8


def thornbush(q, x, y, z, s=1.0, n=5, up=.9):
    for _ in range(n):
        a = U(0, 6.28)
        twig(q, (x + G(0, .1), y + G(0, .1), z - .1), (math.cos(a), math.sin(a), U(.4, 1.6) * up), s * U(.7, 1.3), .03 * s)


def bare_tree(q, x, y, z, h, az):
    """Cay chet bi gio thoi rap ve huong az (do); nhe, khoang 2 nghin tam giac."""
    w = Vector((math.cos(math.radians(az)), math.sin(math.radians(az)), 0))
    s, up = Vector((-w.y, w.x, 0)), Vector((0, 0, 1))
    O = Vector((x, y, z))
    T = limb(q, [O - up * .3, O + w * h * .10 + up * h * .22, O + w * h * .20 + s * h * .05 + up * h * .42, O + w * h * .46 + up * h * .60, O + w * h * .85 - s * h * .05 + up * h * .68], h * .042, h * .010, 6, 3, BARK, .12)
    for i in range(4, len(T)):
        for g in (-1, 1):
            d = (w * U(.8, 1.4) + s * g * U(.2, .9) + up * U(-.05, .75)).normalized() * h * U(.28, .5)
            A = limb(q, [T[i], T[i] + d * .45 + up * h * .03, T[i] + d + w * h * .08], h * .013, h * .005, 4, 2, BARK, .1)
            for p in A[1:]:
                for _ in range(3):
                    e_ = p + (w * U(.6, 1.3) + s * G(0, .6) + up * U(-.3, .6)).normalized() * h * U(.10, .22)
                    stick(q, p, e_, h * .006, h * .003)
                    for _ in range(3):
                        stick(q, p.lerp(e_, U(.4, 1)), e_ + (w * U(.5, 1.2) + s * G(0, .6) + up * G(.05, .4)) * h * .12, h * .004)


# ------------------------------------------------------------------ san va bac thang
def patch(x, y):
    """>0: vat co, <0: mat lat."""
    return nz(x, y, 3, .42) - .10


JOINT = []      # diem tren khe da: noi co va reu moc


def cracked(q, poly, cuts):
    """Chia tu giac thanh cac manh nut, moi manh la mot phien rieng."""
    if cuts > 0:
        a, b, c, d = [Vector(p) for p in poly]
        if (b - a).length + (c - d).length < (c - b).length + (a - d).length:
            a, b, c, d = b, c, d, a
        e_, f = a.lerp(b, U(.3, .7)), d.lerp(c, U(.3, .7))
        cracked(q, (a, e_, f, d), cuts - random.choice((1, 1, 2)))
        cracked(q, (e_, b, c, f), cuts - random.choice((1, 1, 2)))
        return
    c = sum((Vector(p) for p in poly), Vector((0, 0))) / 4
    k = random.randrange(4)
    JOINT.append((Vector(poly[k]), Vector(poly[(k + 1) % 4])))
    r = [(Vector(p) - c) for p in poly]
    r = [p * max(.5, 1 - .028 / max(p.length, .05)) for p in r]
    if abs(c.x) < 6 and c.y > 5.5 and random.random() < .4:     # goc me (gan camera anh 4)
        i = random.randrange(4)
        p, a, b = r[i], r[i - 1], r[(i + 1) % 4]
        r[i:i + 1] = [p.lerp(a, U(.12, .4)), p.lerp(p * .75, U(.1, .5)), p.lerp(b, U(.12, .4))]
    put(q, tilt(c.x, c.y, H(c.x, c.y) + U(.03, .07) - .25, G(0, .9), G(0, .9)), extrude, [tuple(p) for p in r], 0, .25, random.choice((PLAIN, SLATE, SLATE)))


def court(q):
    # mat lat nut vo: luoi lech, chia nho dan ve giua
    st, nx, ny = .92, 28, 12
    P = [[Vector((-13 + st * i + U(-.2, .2), .8 + .86 * j + (U(-.2, .2) if 0 < j < ny - 1 else 0))) for j in range(ny)] for i in range(nx)]
    for i in range(nx - 1):
        for j in range(ny - 1):
            f = [P[i][j], P[i + 1][j], P[i + 1][j + 1], P[i][j + 1]]
            c = sum(f, Vector((0, 0))) / 4
            keep = .97 if abs(c.x) < 1.2 else .86 - .035 * abs(c.x)
            if patch(c.x, c.y) > 0 and abs(c.x) > 1.0:
                keep *= .12
            if random.random() < keep:
                cracked(q, f, 3 if abs(c.x) < 2.4 else random.choice((0, 1, 2)))
    # day phien dai nam doc, nghieng va chong mep nhau ben phai (anh 4)
    for k in range(5):
        y = 3.6 + .55 * k + U(0, .4)
        while y < 10.4 - .35 * k:
            L, x = U(1.5, 2.9), 3.05 + .56 * k + .10 * (8 - y) + G(0, .05)
            slab(q, x, y + L / 2, H(x, y) + .20 + .10 * k + U(-.05, .08), U(.44, .56), L - .05, .2, rz=G(-6, 3), tiltdeg=2.2, jitter=.03, mat=random.choice((SLATE, PLAIN, PLAIN)))
            y += L * U(.85, 1)
    for x, y, z, w, L, rz, rx, ry in ((3.3, 6.0, .42, .42, 2.6, -24, 5, 9), (4.4, 7.4, .72, .46, 2.9, 12, 7, -10), (5.2, 5.2, .75, .5, 2.4, -30, 9, 8), (2.75, 8.9, .34, .4, 2.0, 16, 4, 6),
                                      (-3.5, 9.0, .32, .5, 2.4, 62, 3, 6), (-4.6, 8.2, .42, .55, 2.6, 78, 4, -5), (-3.0, 7.6, .26, .45, 1.9, 48, 3, 5), (-5.6, 6.4, .4, .5, 2.3, 30, 5, 6)):
        put(q, tilt(x, y, z, rx, ry, rz), lambda b: slab(b, 0, 0, 0, w, L, .13, rz=0, tiltdeg=.5, jitter=.04, mat=random.choice((SLATE, OLD))))
    for i in range(9):      # phien bet sat chan thang ben trai
        px, py = -3.1 - .45 * i + G(0, .1), 9.9 - .16 * i
        slab(q, px, py, H(px, py) + .14 + U(0, .12), 1.3, .66, .34, rz=G(14, 9), tiltdeg=3, jitter=.06, mat=SLATE)
    for _ in range(150):    # soi vun nho gan camera
        px, py = G(0, 2.6), U(6.2, 11)
        slab(q, px, py, H(px, py) + U(.08, .13), U(.05, .16), U(.04, .12), U(.05, .09), tiltdeg=10, mat=random.choice((PLAIN, SLATE, PALE)))
    for _ in range(70):     # manh vun nam bet
        s = random.choice((-1, 1))
        px, py = s * U(1.3, 7), U(2.2, 10.6)
        slab(q, px, py, H(px, py) + U(.10, .2), U(.15, .5), U(.12, .4), U(.15, .3), tiltdeg=9, mat=random.choice((PLAIN, SLATE)))


def stairs(q):
    n, w = 6, 2 * STAIR
    for i in range(n):
        z1 = DECK * (i + 1) / n - (.015 if i == n - 1 else 0)
        y0 = Y0 + TREAD * i
        q.box(0, (y0 + .05 + Y1) / 2, z1 - .3, w + .5, Y1 - y0 - .05, .26, PLAIN)
        x = -STAIR - .05
        while x < STAIR:
            L = min(U(.65, 1.5), STAIR + .05 - x + .02)
            if L < .3:
                break
            old = q.M
            q.M = old @ tilt(x + L / 2, y0 + .19 + G(0, .018), z1 - .11, G(0, .8), G(0, .6), G(0, .8))
            a, d = L / 2 - .012, .23
            c = [(-a, -d + U(0, .05)), (a, -d + U(0, .05)), (a, d), (-a, d)]
            if random.random() < .55:      # goc me
                c = [(-a + U(.05, .25), -d), (a, -d), (a, d), (-a, d), (-a, -d + U(.05, .16))]
            extrude(q, c, 0, .11, random.choice((PLAIN, SLATE, SLATE, DSL)))
            q.M = old
            x += L
    # ma thang thap + be vuong co tam dau
    for s in (-1, 1):
        for a in range(6):
            sec = lambda t: (s * (STAIR + .34 + .16 * t * t), Y1 - .2 - 1.75 * t, (DECK + .42) - 1.15 * t ** .8)
            (xa, ya, za), (xb, yb, zb) = sec(a / 6), sec((a + 1) / 6)
            for h, l0, top in ((.28, None, 0), (.35, 0, .10)):
                lo = [(xa - h, ya, -.3 if l0 is None else za), (xa + h, ya, -.3 if l0 is None else za), (xb + h, yb, -.3 if l0 is None else zb), (xb - h, yb, -.3 if l0 is None else zb)]
                hi = [(xa - h, ya, za + top), (xa + h, ya, za + top), (xb + h, yb, zb + top), (xb - h, yb, zb + top)]
                q.hull([lo, hi] + [[lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]] for i in range(4)], PLAIN)
        pedestal(q, s * (STAIR + .68), Y0 - .35, -.25, .86, .80, G(0, 4))
        pedestal(q, s * (STAIR + .55), Y1 - .05, .1, .95, 1.66, G(0, 3))


def pedestal(q, x, y, z, w, h, rz=0):
    """Be vuong co phao chi va tam dau, dinh = z + h."""
    old = q.M
    q.M = old @ tilt(x, y, z, G(0, .8), G(0, .8), rz)
    q.box(0, 0, 0, w * 1.08, w * 1.08, h * .3, SLATE)
    ero(q, 0, 0, [(h * .3, w * .46), (h * .5, w * .45), (h - .30, w * .46), (h - .22, w * .54), (h - .16, w * .56)], 16, SLATE, .035, True)
    extrude(q, [(-w * .64, -w * .60), (w * .5, -w * .64), (w * .64, -w * .52), (w * .63, w * .63), (-w * .62, w * .62)], h - .16, .16, SLATE)
    q.M = old


# ------------------------------------------------------------------ san go gay
def deck(q):
    # khoi da do phan trong + ranh toi duoi van
    q.box(0, 13.35, -6, 6.9, 2.0, 7.05, STONE)
    q.box(0, 14.55, DECK - .12, 6.6, 3.2, .05, WOOD)
    y = Y1 - .03
    x, d = -3.35, .56      # hang phien da mep truoc
    while x < 3.3:
        L = min(U(.8, 1.7), 3.35 - x)
        slab(q, x + L / 2, y + d / 2, DECK + U(-.012, .025), L - U(.03, .08), d - U(.03, .10), .12, rz=G(0, 1.2), tiltdeg=.5, jitter=.03, mat=DSL)
        x += L
    y += d
    while y < 16.0:   # hang van ngang ban rong
        w, x = U(.30, .52), -3.4 - U(0, .15)
        while x < 3.35:
            L = U(1.1, 3.0)
            L = min(L, 3.5 - x + U(0, .25))
            if not (abs(x + L / 2) > 1.9 and random.random() < .10):
                put(q, tilt(x, y + w / 2, DECK + U(-.012, .02), G(0, .7), G(0, .4), -90 + G(0, 1.7)), plank, L - .02, w - .03, .05,
                    U(0, .15), U(0, .2) if x + L < 3.3 else U(.1, .4), random.choice((WOOD, OLD, OLD)))
            x += L
        y += w
    # dam va cot chong
    for x in (-3.1, -1.1, 1.1, 3.1):
        bar(q, (x, 13.0, DECK - .28), (x, 17.0, DECK - .30), .24, .26)
    for y in (13.9, 15.9):
        bar(q, (-3.7, y, DECK - .5), (3.8, y, DECK - .52), .26, .28)
    for x in (-3.1, 3.1):
        bar(q, (x, 15.9, DECK - .6), (x * 1.04, 15.7, -15), .34)
        bar(q, (x, 15.7, -3.2), (x, 12.6, DECK - .7), .2)


def lerps(y, tab):
    for (a, p), (b, r) in zip(tab, tab[1:]):
        if y <= b:
            return p + (r - p) * max(0, (y - a) / (b - a))
    return tab[-1][1]


EY0, EY1 = 15.35, 21.3      # dau va mui phan san sup
span = lambda y: (lerps(y, ((EY0, -3.35), (17.3, -3.1), (18.3, -2.25), (19.3, -1.35), (EY1, .15))), lerps(y, ((EY0, 3.3), (17.0, 2.95), (18.5, 2.45), (20.0, 1.65), (EY1, .75))))


def dz(x, y):
    """Mat san sup: MOT mat doc thoai len toi mui, hai mep oan xuong."""
    t = min(1.1, max(0, (y - EY0) / (EY1 - EY0)))
    a, b = span(y)
    u = abs(2 * (x - a) / (b - a) - 1)
    return DECK + 1.12 * (1 - max(0, 1 - t) ** 1.75) - (.42 * max(0, u - .3) ** 1.5 * (1 - .5 * t) - nz(x, y, 1, .8) * .12) * ss(0, .3, t)


def lay(q, x, y, yaw, L, w, h, s0, s1, mat, lift=0.0, droop=0.0):
    """Dat van bat dau tai (x, y), nam ap theo mat san sup."""
    r = math.radians(yaw)
    d, e_ = Vector((-math.sin(r), math.cos(r), 0)), Vector((math.cos(r), math.sin(r), 0))
    p = Vector((x, y, dz(x, y)))
    g = lambda v, k: (dz(x + v.x * k, y + v.y * k) - p.z) / k
    Y = Vector((d.x, d.y, g(d, min(L, .9)) - droop)).normalized()
    X = Vector((e_.x, e_.y, (g(e_, .3) + g(e_, -.3)) / 2 + G(0, .025)))
    X = (X - Y * X.dot(Y)).normalized()
    Z = X.cross(Y)
    m = Matrix((X, Y, Z)).transposed().to_4x4()
    m.translation = p + Z * lift
    put(q, m, plank, L, w, h, s0, s1, mat)


def broken_end(q):
    """Mui san gay: mot mat van/da rong, doc thoai, sup va hep dan thanh mui rach (anh 5, 6)."""
    ero(q, .2, 17.6, [(-17, 2.3), (-9, 1.9), (-4, 1.75), (0, 1.6), (.95, 1.4)], 20, ROCK, .45, True, k=.7)   # tru da do mui san
    # nen toi kin duoi van: khe ho chi thay go den, khong thay suong
    ys = [EY0 + .1 + (EY1 - EY0 - .75) * j / 9 for j in range(10)]
    R = [[(a + .28 + (b - a - .56) * i / 7, y) for i in range(8)] for y in ys for a, b in (span(y),)]
    R = [[Vector((x, y, dz(x, y) - .17)) for x, y in r] for r in R]
    for r, t in zip(R, R[1:]):
        for i in range(7):
            q.face([r[i], r[i + 1], t[i + 1], t[i]], (0, 0, 1), WOOD)
        for i, s in ((0, -1), (7, 1)):
            k = Vector((0, 0, U(.25, .5)))
            q.face([r[i], t[i], t[i] - k, r[i] - k], (s, 0, 0), WOOD)
    q.face([*R[-1], R[-1][-1] - Vector((0, 0, .3)), R[-1][0] - Vector((0, 0, .3))], (0, 1, 0), WOOD)
    for y, k in ((16.6, .1), (18.1, .25), (19.4, .2), (20.5, .25)):     # da ngang do van, dau thua ra khoi mep
        a, b = span(y)
        bar(q, (a - k, y + G(0, .1), dz(a, y) - .24), (b + k, y + G(0, .1), dz(b, y) - .24), .2, .2)
    # van chay ra vuc, chia doan so le, xoay lech; dai huong doi dan nen khong thanh hang deu
    x = -3.45
    while x < 3.3:
        w = U(.34, .66)
        c, y = x + w / 2, EY0 + U(0, .65)
        while True:
            a, b = span(y)
            cx = c - (c - .45) * .22 * (y - EY0) / (EY1 - EY0)
            if not a - .15 < cx < b + .15 or y > EY1 - .4:
                break
            L = U(1.2, 2.9)
            yaw = nz(cx, y, 5, .4) * 20 + G(0, 2.5) + (cx - .45) * 3
            stone = y < 17 and random.random() < .16
            if random.random() > .07:
                lay(q, cx, y, yaw, L, w * U(.86, 1.02), .10 if stone else .065, U(0, .2), U(.05, .4), DSL if stone else random.choice((OLD, OLD, OLD, OLD, WOOD)), U(-.02, .035))
            y += L * U(.82, 1.04)
        x += w * U(.92, 1.08)
    # phien da, van vo nam cheo tren mat, moi tam mot huong
    for _ in range(17):
        y = EY0 + .2 + 3.6 * U(0, 1) ** 1.5
        a, b = span(y)
        x = U(a + .2, b - .3)
        lay(q, x, y, random.choice((-1, 1)) * U(18, 78), U(.7, 1.7), U(.24, .5), U(.05, .09), U(.02, .25), U(.1, .3), random.choice((DSL, DSL, OLD, WOOD, OLD) if y < 18 else (OLD, WOOD, OLD)), U(.03, .07))
    # van thua ra tren vuc: trai, phai, mui
    for y, s, yaw, L in ((16.4, 1, -72, 1.5), (17.2, 1, -55, 1.3), (18.0, 1, -66, 1.7), (18.9, 1, -38, 1.5), (19.8, 1, -48, 1.3), (18.35, -1, 62, 1.3), (19.0, -1, 40, 1.6), (19.7, -1, 52, 1.1), (20.4, -1, 22, 1.3)):
        a, b = span(y)
        lay(q, b - .75 if s > 0 else a + .75, y, yaw + G(0, 6), L + .45, U(.2, .34), .065, 0, U(.2, .5), random.choice((OLD, WOOD, OLD)), U(.02, .05), U(-.02, .12))
    for x, y, yaw, L, k in ((.2, 19.6, 9, 2.0, .0), (.55, 20.0, -4, 2.1, .03), (.85, 19.7, -15, 1.8, .1), (.4, 20.6, 3, 1.0, -.02)):
        lay(q, x, y, yaw, L, U(.22, .32), .065, .1, U(.3, .6), OLD if L > 1.9 else WOOD, U(0, .05), k)
    for _ in range(44):     # vun
        y = EY0 + .2 + 3.8 * U(0, 1) ** 1.3
        a, b = span(y)
        x = U(a + .15, b - .15)
        slab(q, x, y, dz(x, y) + U(.05, .10), U(.07, .32), U(.06, .24), U(.05, .10), tiltdeg=12, mat=random.choice((WOOD, DSL, OLD)))
    # goc cot toi, thap
    for x, y, h, w in ((-3.3, 15.95, .42, .26), (-1.5, 18.9, .22, .17), (3.2, 15.9, .35, .24), (2.3, 18.9, .16, .16)):
        put(q, tilt(x, y, dz(x, y) - .8, G(0, 3), G(0, 3), G(0, 15)), lambda b: (b.box(0, 0, 0, w, w, h + .8, WOOD), b.prism(w * .15, 0, h + .8, h + .87, w * .5, .05, 4, WOOD)))
    k = dz(-.9, 19.5)
    limb(q, [(-1.15, 19.45, k + .02), (-1.05, 19.4, k + .15), (-.85, 19.35, k + .19), (-.65, 19.3, k + .14), (-.55, 19.3, k + .02)], .04, .035, 6, 3, ROPE, .02)


def side_steps(q, fo, tw):
    """Bac van gay di xuong phia vuon va mom da co co rach, cay kho (tien canh giua cua anh 7)."""
    f, r = Vector((-.66, .751, 0)), Vector((.751, .66, 0))
    S = Vector((-2.97, 17.25, 0))
    rz = math.degrees(math.atan2(f.y, f.x)) - 90
    d, z, i = 0, 1.92, 0
    while d < 5.0:
        w = U(.30, .46)
        L = U(1.65, 1.95) if d < 4.0 else U(1.0, 1.6)
        p = S + f * (d + w / 2) - r * (L / 2 + G(0, .07))
        put(q, tilt(p.x, p.y, z + U(-.02, .02), G(0, 1.2), G(0, 1.6), rz - 90 + G(0, 2.5)), plank, L, w - .035, .08, U(0, .3), U(0, .3), random.choice((OLD, OLD, SLATE, WOOD)))
        d += w
        i += 1
        if i % 2 == 0:
            z -= .10
    for s in (-.62, 0, .62):        # dam do
        a, b = S + r * s - f * .5, S + r * s + f * (4.0 + G(0, .3))
        bar(q, (a.x, a.y, 1.80), (b.x, b.y, 1.28), .2, .2)
    for dd, s, h in ((3.1, -.92, .3), (4.2, .8, .2), (2.2, .98, .3)):
        p = S + f * dd + r * s
        put(q, tilt(p.x, p.y, .16, G(0, 4), G(0, 4), rz), lambda b: b.box(0, 0, 0, .2, .2, 2.34 - .11 * dd - .6 + h, WOOD, .85))
    c = S + f * 2.6
    ero(q, c.x, c.y, [(-24, 1.9), (-12, 1.5), (-4, 1.25), (0, 1.1), (1.05, .9)], 16, ROCK, .5, True, rot=.7, k=.8)
    # cot da co co rach: dat sat canh trai anh 7, vua ra ngoai khung anh 6
    O = Vector((-10.75, 22.35, 0))
    for a, b, zt, R in ((0, 0, .95, 1.05), (-1.2, .3, .5, .95), (.1, 1.2, 1.1, .95), (.9, .5, -.9, .7), (-.3, -1.0, -.4, .8)):
        p = O + r * a + f * b
        ero(q, p.x, p.y, [(-34, R * 1.5), (-14, R * 1.3), (-6, R * 1.15), (zt - 1.2, R), (zt, R * .85)], 9, ROCK, .55, False, k=.55)
    for _ in range(12):
        p = O + r * U(-1.4, .8) + f * U(-.6, 1.4)
        slab(q, p.x, p.y, .98 + U(0, .16), U(.3, .8), U(.3, .6), .5, tiltdeg=8, mat=ROCK)
    for _ in range(26):
        p = O + r * U(-1.4, .8) + f * U(-.5, 1.6)
        grass(fo, p.x, p.y, .95, 6, U(.2, .5), random.choice((None, OLIVE)))
    torn_banner(q, O.x, O.y, .95, 3.5, -3, -5, .7, 1.7, .08, 40)
    p = O + f * .7 + r * .3
    bare_tree(tw, p.x, p.y, 1.0, 2.5, 95)
    # mom da thap cuoi bac van, cay kho bat gio (thap hon khung anh 6)
    O = S + f * 5.6 + r * 1.55
    for a, b, zt, R in ((0, 0, .15, .75), (.75, .55, -.45, .65), (-.7, .75, -.2, .7), (.3, 1.3, .0, .7)):
        p = O + r * a + f * b
        ero(q, p.x, p.y, [(-30, R * 1.6), (-10, R * 1.3), (-3, R * 1.1), (zt - .8, R), (zt, R * .8)], 8, ROCK, .4, False, k=.7)
    for _ in range(12):
        p = O + r * U(-.8, .8) + f * U(-.4, 1.4)
        grass(fo, p.x, p.y, .1, 6, U(.2, .45), random.choice((None, OLIVE)))
    bare_tree(tw, O.x, O.y, .1, 1.7, math.degrees(math.atan2(r.y, r.x)))


def deck_clutter(q, tw):
    slab(q, -1.9, 13.55, DECK + .36, .5, .46, .36, rz=12, jitter=.03, tiltdeg=1)          # khoi vuong trai
    for x, y, L, rz, w in ((1.2, 14.3, 2.0, -100, .24), (1.35, 13.75, 1.3, -40, .26), (-3.2, 13.5, 1.2, -75, .22)):
        loose(q, x, y, DECK + .08, L, w, rz, 0, mat=OLD)
    for x, y, rz in ((.4, 14.9, -112), (-.5, 13.7, -84)):        # van mong nam bep tren loi di
        put(q, tilt(x, y, DECK + .075, 0, 0, rz), plank, 1.3, .24, .05, .2, .3, OLD)
    # goc phai: khuc cot, tru lan can gay, bui gai
    limb(q, [(1.7, 15.55, DECK + .16), (2.4, 15.6, DECK + .2), (3.2, 15.4, DECK + .2)], .16, .2, 9, 3, PLAIN, .07)
    put(q, tilt(3.05, 15.0, DECK, 4, 5, 14), lambda b: finial(b, 0, 0, 0, 1.45, .2))
    slab(q, 3.25, 14.5, DECK + .5, .55, .45, .5, rz=20, tiltdeg=5, jitter=.05)
    for _ in range(30):
        slab(q, U(1.5, 3.3), U(13.7, 15.6), DECK + U(.07, .16), U(.2, .65), U(.16, .45), U(.1, .16), tiltdeg=5, mat=random.choice((SLATE, PLAIN, OLD)))
    for _ in range(70):     # manh dam, soi nho gan camera anh 5
        slab(q, U(-3.1, 3.1), U(12.9, 15.7), DECK + U(.03, .07), U(.05, .2), U(.04, .12), U(.03, .06), tiltdeg=6, mat=random.choice((SLATE, DSL, OLD)))
    for _ in range(9):
        slab(q, U(-3.2, -1.5), U(13.3, 13.6), DECK + U(.05, .12), U(.2, .5), U(.15, .3), .1, tiltdeg=5, mat=SLATE)
    for x, y, s in ((2.3, 14.7, .8), (2.8, 14.2, .7), (2.6, 15.6, .9), (3.4, 15.9, 1.1), (3.7, 15.2, 1.1), (-3.5, 16.6, .6)):
        thornbush(tw, x, y, DECK, s, 6)


# ------------------------------------------------------------------ hai tru cong
def crocket(q, a, zc, R, w, k):
    """Cuon loe: cuong la cong ra va con lan tron nam ngang o dau, hai dau co num."""
    old = q.M
    q.M = old @ Matrix.Rotation(a, 4, "Z") @ Matrix.Translation((R, 0, zc)) @ Matrix.Rotation(G(0, .05), 4, "X") @ Matrix.Scale(k * U(.93, 1.05), 4)
    prof, w = [(-.12, -.42, .62), (-.05, -.24, .85), (.05, -.08, 1), (.20, .06, 1)], w / k
    for (x0, z0, a0), (x1, z1, a1) in zip(prof, prof[1:]):
        for g in (-1, 1):       # song giua noi
            q.face([(x0 + .04, 0, z0), (x1 + .04, 0, z1), (x1, g * w * a1 / 2, z1), (x0, g * w * a0 / 2, z0)], (1, 0, -.6), AGED)
            q.face([(x0, g * w * a0 / 2, z0), (x1, g * w * a1 / 2, z1), (x1 - .14, g * w * a1 / 2, z1), (x0 - .14, g * w * a0 / 2, z0)], (0, g, 0), AGED)
    n, C0, sec = 12, Vector((.17, 0, -.02)), ((-.60, .05), (-.58, .08), (-.50, .085), (-.50, .125), (0, .145), (.50, .125), (.50, .085), (.58, .08), (.60, .05))
    ring = [[C0 + Vector((r * math.cos(i * math.tau / n), y * w, r * math.sin(i * math.tau / n))) for i in range(n)] for y, r in sec]
    for j, (A, C_) in enumerate(zip(ring, ring[1:])):
        for i in range(n):
            t = (i + .5) * math.tau / n
            dr, dy = sec[j + 1][1] - sec[j][1], (sec[j + 1][0] - sec[j][0]) * w
            q.face([A[i], A[(i + 1) % n], C_[(i + 1) % n], C_[i]], (math.cos(t) * dy, -dr, math.sin(t) * dy), AGED)
    q.face(ring[0], (0, -1, 0), AGED)
    q.face(ring[-1], (0, 1, 0), AGED)
    q.M = old


def gate_pillar(q, x, y, whole, rz=0):
    old = q.M
    q.M = old @ tilt(x, y, 0, G(0, .5), G(0, .6), rz) @ Matrix.Diagonal((.84, .84, 1, 1))
    b = DECK
    # be hai cap
    ero(q, 0, 0, [(b - .35, .98), (b + .42, .95), (b + .5, 1.03), (b + .62, 1.03)], 24, AGED, .05, True)
    ero(q, 0, 0, [(b + .62, .78), (b + 1.0, .76), (b + 1.1, .86), (b + 1.25, .86)], 24, AGED, .05, True)
    ero(q, 0, 0, [(b + 1.25, .62), (b + 1.33, .64), (b + 1.42, .52)], 16, AGED, .03)
    # than day, bi bao mon
    ero(q, 0, 0, [(b + 1.4 + .22 * i, .405 - .04 * i / 8) for i in range(9)], 16, AGED, .07, k=2.4, top=False)
    # vong gio
    ero(q, 0, 0, [(b + 3.14, .36), (b + 3.18, .50), (b + 3.27, .54), (b + 3.35, .50), (b + 3.40, .37)], 18, AGED, .03)
    ero(q, 0, 0, [(b + 3.38, .37), (b + 3.6, .39), (b + 3.75, .45)], 16, AGED, .05)
    # dau cot: hai tang la cuon roi bac loe rong
    for i in range(8):
        crocket(q, (i + .5) * math.tau / 8, b + 3.84, .40, .27, .72)
        crocket(q, i * math.tau / 8, b + 4.10, .46, .34, .92)
    ero(q, 0, 0, [(b + 3.7, .46), (b + 4.0, .52), (b + 4.2, .56)], 16, AGED, .05)
    ero(q, 0, 0, [(b + 4.16, .56), (b + 4.26, .60), (b + 4.30, .66), (b + 4.38, .66), (b + 4.42, .72), (b + 4.58, .78), (b + 4.62, .82), (b + 4.74, .81)], 24, AGED, .045, True)
    t = b + 4.74
    ero(q, 0, 0, [(t, .60), (t + .08, .62), (t + .16, .50), (t + .24, .44), (t + .30, .52), (t + .40, .52), (t + .46, .34)], 16, AGED, .03)
    if not whole:   # khuc ngon gay
        ero(q, 0, 0, [(t + .46, .34), (t + .8, .29), (t + 1.2, .25), (t + 1.42, .235)], 8, ROCK, .05)
        put(q, tilt(.05, 0, t + 1.36, 12, 16, 20), lambda k: k.box(0, 0, 0, .36, .34, .16, ROCK, .7))
    else:           # ngon gothic, nut hinh chu thap
        ero(q, 0, 0, [(t + .46, .30), (t + .7, .23), (t + 1.15, .185), (t + 1.45, .19), (t + 1.52, .27), (t + 1.60, .27)], 8, AGED, .03)
        k0 = t + 1.60
        ero(q, 0, 0, [(k0, .20), (k0 + .12, .27), (k0 + .42, .27), (k0 + .55, .2)], 8, AGED, .03)
        for i in range(4):
            a = i * 90
            put(q, at(0, 0, k0, a), lambda k: (
                k.hull([[(.18, -.14, .08), (.18, .14, .08), (.18, .14, .40), (.18, -.14, .40)], [(.50, -.18, .14), (.50, .18, .14), (.50, .18, .48), (.50, -.18, .48)],
                        [(.18, -.14, .08), (.18, .14, .08), (.50, .18, .14), (.50, -.18, .14)], [(.18, -.14, .40), (.18, .14, .40), (.50, .18, .48), (.50, -.18, .48)],
                        [(.18, -.14, .08), (.18, -.14, .40), (.50, -.18, .48), (.50, -.18, .14)], [(.18, .14, .08), (.18, .14, .40), (.50, .18, .48), (.50, .18, .14)]], AGED),
                k.prism(.46, .11, .46, .68, .085, 0, 4, AGED), k.prism(.46, -.11, .46, .68, .085, 0, 4, AGED), k.prism(.51, 0, .16, .44, .10, .07, 5, AGED)))
        ero(q, 0, 0, [(k0 + .5, .2), (k0 + .7, .13), (k0 + 1.0, .10), (k0 + 1.04, .19), (k0 + 1.12, .19), (k0 + 1.17, .1), (k0 + 1.3, .14), (k0 + 1.42, .13), (k0 + 1.72, .02)], 8, AGED, .015)
    q.M = old


def bastions(q, fo):
    """Tru da moc len tu vuc do hai tru cong va canh phai cua san."""
    x, y = GATE_L
    ero(q, x, y, [(-17, 2.4), (-12, 1.9), (-8, 1.75), (-4, 1.45), (-1.5, 1.3), (.5, 1.22), (.95, 1.2)], 20, ROCK, .5, True, k=.8)
    ero(q, 5.2, 14.4, [(-17, 3.9), (-9, 3.0), (-4, 2.65), (0, 2.45), (.85, 2.4)], 28, ROCK, .55, True, k=.6)
    for _ in range(34):     # mat tren canh phai
        a, b = U(3.6, 7.3), U(12.6, 16.7)
        slab(q, a, b, .92 + U(0, .22), U(.5, 1.0), U(.4, .8), .3, tiltdeg=5)
    # tuong chan da chay doc mep vuc
    xx = -15.0
    while xx < 15:
        w = U(1.4, 2.4)
        if xx > 3.0 or xx + w < -3.0:
            q.box(xx + w / 2, 12.35 + G(0, .06), -7, w + .02, .95 + U(0, .1), 7.35 + U(-.1, .25), STONE)
            slab(q, xx + w / 2, 12.3, .52 + U(-.05, .1), w * .96, 1.15, .22, rz=0, tiltdeg=1.5, jitter=.03)
        xx += w
    for _ in range(7):
        a = U(0, 6.28)
        fern(fo, 4.7 + 1.5 * math.cos(a), 15.2 + 1.3 * math.sin(a), 1.05, U(.6, 1))


def left_vine(q, tw):
    """Day gai xam xanh: ba soi xoan vao nhau, re nhanh, gai cong."""
    x, y = GATE_L
    C_ = curve([(x + a, y + b, z) for a, b, z in ((1.35, -.10, -1.2), (1.28, -.08, .7), (1.10, -.2, 1.9), (.76, -.36, 2.8), (.52, -.42, 3.6), (.58, -.32, 4.3), (.86, -.3, 4.9), (1.0, -.18, 5.5), (.92, 0, 6.2), (.6, .1, 6.9))], 3)
    m = len(C_)
    for k, (r0, r1, wide, end) in enumerate(((.108, .036, .12, m), (.080, .020, .27, m - 3), (.058, .012, .34, m - 8))):
        P = []
        for i, c in enumerate(C_[:end]):
            a = k * 2.1 + i * .30
            w = wide * (.7 + .5 * math.sin(i * .9 + k))
            P.append(c + Vector((math.cos(a) * w, math.sin(a) * w * .7, G(0, .03))))
        V = limb(q, P, r0, r1, 7, 3, VINE, .07)
        for i, p in enumerate(V):
            rr = r0 + (r1 - r0) * i / len(V)
            if i % 5 == k:
                a = U(-2.2, 1.2)
                thorn(q, p, (math.cos(a), math.sin(a), U(-.1, .5)), U(.12, .24) + rr, rr * .6 + .012, VINE)
            if i % 13 == 5 + 2 * k and i > 8:       # nhanh re cong
                d = Vector((U(.4, 1), U(-.6, .5), U(.3, .9))).normalized() * U(.5, .95)
                F = limb(q, [p, p + d * .35 + Vector((.05, 0, -.03)), p + d * .75 + Vector((0, G(0, .06), .05)), p + d + Vector((U(-.12, .05), 0, .22))], rr * .62, .007, 5, 3, VINE, .05)
                for j in (3, 5, 7):
                    thorn(q, F[j], (G(.3, 1), G(0, 1), G(.1, .5)), U(.08, .14), .013, VINE)
                twig(tw, F[-3], d + Vector((.2, 0, .1)), U(.35, .6), .012)


# ------------------------------------------------------------------ lan can vom cheo
def balustrade(q, p0, p1, z0, zb=.75, bay=.85, spring=.55, broken=.12):
    """Vom nhon dan cheo nhau, dinh co be nho va ngon gai."""
    p0, p1 = Vector((*p0, 0)), Vector((*p1, 0))
    L = (p1 - p0).length
    n = max(2, round(L / bay))
    bay = L / n
    old = q.M
    d = p1 - p0
    q.M = old @ Matrix.Translation((p0.x, p0.y, z0)) @ Matrix.Rotation(math.atan2(d.y, d.x), 4, "Z")
    q.box(L / 2, 0, -.6, L + .3, .55, zb + .5, STONE)
    q.box(L / 2, 0, zb - .1, L + .4, .7, .14, PLAIN)
    dead = [random.random() < broken for _ in range(n + 3)]
    s0 = zb + spring
    apex = s0 + bay * 1.732
    for i in range(n + 1):
        x = i * bay
        ero(q, x, 0, [(zb, .19), (zb + .1, .19), (zb + .14, .13), (s0 - .1, .12), (s0 - .04, .19), (s0 + .04, .19)], 8, PLAIN, .02)
        if dead[i]:
            continue
        arc = arch(bay, s0, 5)
        k1 = len(arc) if not dead[i + 1] else U(3, 8)
        for j, ((a, b), (c, e_)) in enumerate(zip(arc, arc[1:])):
            if -.05 <= x + (a + c) / 2 <= L + .05 and j < k1:
                q.beam((x + a, (-1) ** i * .035, b), (x + c * 1.0, (-1) ** i * .035, e_), .22, .23, PLAIN)
        if dead[i + 1]:
            continue
        # la xoan noi bung cung vom
        for s in (-1, 1):
            if 0 <= x + s * bay * .62 <= L:
                q.prism(x + s * bay * .62, 0, s0 + bay * 1.12, s0 + bay * 1.42, .13, .03, 4, PLAIN)
        ero(q, x, 0, [(apex - .22, .13), (apex - .05, .26), (apex + .1, .29), (apex + .16, .29)], 8, PLAIN, .03, True)
        if i % 2 == 0 or random.random() < .25:
            h = U(1.2, 1.5)
            spike(q, x, 0, apex + .14, h)
        else:
            for k in (-1, 0, 1):
                q.prism(x + k * .19, 0, apex + .14, apex + .14 + U(.12, .36), .12, .03, 4, PLAIN)
    q.M = old


def spike(q, x, y, z, h):
    """Ngon gai nhieu tang vanh nhon."""
    q.prism(x, y, z, z + h, .10, .012, 6, PLAIN)
    q.prism(x, y, z, z + h * .1, .17, .13, 6, PLAIN)
    for t, r in ((.2, .19), (.4, .16), (.58, .125), (.74, .09)):
        q.prism(x, y, z + h * (t - .07), z + h * t, .05, r, 6, PLAIN)
        q.prism(x, y, z + h * t, z + h * (t + .03), r, .05, 6, PLAIN)


# ------------------------------------------------------------------ dong do nat
def across(*P):
    """Thanh dai dam xuyen tuong tay (hien o ca hai mat)."""
    x = [p[0] for p in P]
    return min(x) < WEST - .5 and max(x) > WEST + .5


def heap(q, x, y, s, side):
    """Dong dam gay, re, than cay, da. side: -1 trai, 1 phai."""
    z, void = H(x, y), B()      # void: van ve de giu nguyen day so ngau nhien, nhung khong dung toi
    free = lambda *P: all(abs(p[0]) > (3.5 if p[1] > 8 else 2.0) and p[0] * x > 0 for p in P)
    rocks(q, x, y + .5, z, 2.6 * s, 1.6 * s, 1.5 * s, 6)
    rocks(q, x + side * 1.4, y, z, 2.0 * s, 1.5 * s, 1.1 * s, 5)
    for _ in range(int(9 * s)):
        a, b = x + G(0, 1.1), y + G(0, .7)
        t = Vector((G(-side * .5, .8), G(.1, .5), U(.12, .75))).normalized()
        L = U(1.8, 3.3) * s
        if not free((a, b), Vector((a, b, z)) + t * L):
            continue
        bar(void if across((a, b), Vector((a, b, z)) + t * L) else q, (a, b, z - .1), Vector((a, b, z)) + t * L, U(.13, .26), U(.1, .22), random.choice((WOOD, OLD, PALE)))
    for _ in range(4):
        a, b, g, L = x + G(0, 1.0), y + G(0, .5), random.choice((-1, 1)), U(1.4, 2.4) * s
        if not free((a - g * L * .9, b - .9), (a + g * L * .9, b + .3)):
            continue
        limb(void if across((a - L * .8, b), (a + L * .8, b)) else q, [(a - g * L * .8, b - U(.3, .9), z + U(0, .3)), (a - g * L * .3, b - .2, z + U(.7, 1.3) * s), (a + g * L * .3, b, z + U(1.2, 2.0) * s), (a + g * L * .8, b + U(-.3, .3), z + U(1.0, 2.6) * s)], U(.12, .22), U(.05, .13), 7, 3, BARK, .12)
    for _ in range(int(14 * s)):
        a, b, L, rz = x + G(0, 1.5), y + G(-.3, .8), U(.9, 2.2), U(0, 360)
        if free((a, b), (a - L * math.sin(math.radians(rz)), b + L * math.cos(math.radians(rz)))):
            loose(void if across((a, b), (a - L * math.sin(math.radians(rz)), b)) else q, a, b, z + .12 + U(.2, 1.3) * s * math.exp(-((a - x) / 1.2) ** 2), L, U(.16, .32), rz, G(0, 24) * math.exp(-((a - x) / 1.2) ** 2), mat=random.choice((WOOD, OLD, PALE)))
    for _ in range(int(16 * s)):
        slab(q, x + G(0, 1.7), y + G(-.6, .8), z + U(.15, .6), U(.3, .8), U(.25, .6), U(.2, .35), tiltdeg=16)


def wheel(q, x, y, z, r, rx, rz):
    old = q.M
    q.M = old @ tilt(x, y, z, rx, 0, rz)
    n = 12
    P = [Vector((r * math.cos(i * math.tau / n), r * math.sin(i * math.tau / n), 0)) for i in range(n)]
    for i in range(n - 3):
        bar(q, P[i], P[i + 1] * 1.01, .12, .15)
        if i % 2 == 0:
            bar(q, (0, 0, 0), P[i], .07, .07)
    q.prism(0, 0, -.14, .14, .16, .16, 8, WOOD)
    q.M = old


def torn_banner(q, x, y, z, h, rx, ry, w=.95, L=3.3, wind=.55, rz=0):
    """Cot co nghieng, la co rach tung dai, bay nhe theo gio."""
    old = q.M
    q.M = old @ tilt(x, y, z - .5, rx, ry, rz)
    q.tube((0, 0, 0), (0, 0, h), .065, .05, 7, WOOD)
    q.prism(0, 0, h, h + .5, .1, 0, 4, IRON)
    q.tube((-.12, 0, h - .25), (w + .5, 0, h - .32), .035, .03, 5, WOOD)
    nx, nz_ = 11, 20
    end = [L * (.55 + .45 * abs(math.sin(i * 1.25 + .6))) * U(.85, 1.05) for i in range(nx)]
    pt = lambda i, k: Vector((.42 + w * i / nx * (1 - .012 * k) + wind * (k / nz_) ** 1.6 + .05 * math.sin(k * .7 + i * .3), .13 * math.sin(i * .9 + k * .45) * (.3 + k / nz_), h - .3 - L * k / nz_))
    for i in range(nx):
        for k in range(nz_):
            if L * k / nz_ > end[i] or (k > 13 and random.random() < .05):
                continue
            f = [pt(i, k), pt(i + 1, k), pt(i + 1, k + 1), pt(i, k + 1)]
            if L * (k + 1) / nz_ > end[i]:
                f = [f[0], f[1], (f[2] + f[3]) / 2]
            q.face(f, (0, -1, 0), CLOTH)
    q.M = old


def shrub(q, x, y, z, s, n, mats, L=(.13, .27)):
    """Bui la day, mau vang nau."""
    bush(q, x, y, z, s * 1.1, n * .7, mats)


def wrecks(q):
    heap(q, -6.0, 10.6, 1.0, -1)
    heap(q, -8.6, 9.3, 1.25, -1)
    heap(q, 6.3, 10.3, 1.0, 1)
    heap(q, 8.8, 8.8, 1.3, 1)
    heap(q, -12.2, 10.0, 1.1, -1)
    heap(q, 12.2, 9.6, 1.15, 1)
    # dam lon doc ro hinh, xam bac (anh 4)
    for a, b, w, h in (((-8.6, 7.9, .5), (-5.2, 9.5, 2.35), .20, .26), ((-9.2, 8.6, 1.7), (-5.0, 9.0, 1.0), .16, .24), ((-6.9, 7.5, .25), (-4.1, 8.7, .95), .22, .16),
                       ((9.4, 7.2, .5), (5.7, 9.6, 2.7), .20, .28), ((8.9, 7.9, 1.9), (4.9, 8.6, .75), .17, .24), ((8.2, 6.5, .3), (4.4, 7.9, .85), .24, .16), ((7.4, 8.8, .6), (8.3, 9.2, 3.1), .2, .22)):
        bar(q, a, b, w, h, PALE)
    # than cay to gay cheo len (trai, anh 4)
    limb(q, [(-6.9, 8.9, .2), (-6.0, 9.4, 1.3), (-5.1, 9.8, 2.35), (-4.35, 10.1, 3.25)], .26, .17, 9, 4, DEAD, .1)
    ero(q, -4.95, 9.85, [(2.25, .12), (2.35, .3), (2.55, .32), (2.7, .14)], 9, BARK, .08)
    ero(q, -4.33, 10.1, [(3.08, .10), (3.2, .22), (3.5, .13), (3.75, .03)], 7, BARK, .05)
    limb(q, [(-4.2, 9.0, .1), (-4.4, 9.3, 1.1), (-4.55, 9.6, 1.8), (-4.8, 9.7, 2.3)], .16, .1, 8, 4, BARK, .1)
    limb(q, [(-7.8, 8.4, .1), (-6.6, 8.3, .8), (-5.2, 8.2, .75), (-3.9, 8.4, .3)], .18, .1, 8, 4, DEAD, .1)
    limb(q, [(-3.7, 7.4, .12), (-4.8, 7.8, .5), (-6.0, 7.6, .55), (-7.4, 7.9, .1)], .14, .08, 7, 4, BARK, .1)
    wheel(q, -7.4, 8.9, 1.6, .85, 62, 20)
    # cot toi dung
    for x, y, h in ((-5.6, 10.6, 3.3), (6.75, 10.4, 3.45), (-9.4, 10.8, 2.6), (9.9, 10.5, 2.8)):
        put(q, tilt(x, y, -.2, G(0, 3), G(0, 4), 20), lambda b: (b.box(0, 0, 0, .27, .27, h, WOOD), b.prism(.05, .05, h, h + .18, .13, .02, 4, WOOD), b.prism(-.07, -.04, h, h + .1, .08, .02, 4, WOOD)))
    # suon go cong nhu mong vuot (phai, anh 4)
    limb(q, [(5.3, 10.0, 2.45), (5.8, 9.6, 2.3), (6.6, 9.2, 1.8), (7.6, 8.9, 1.2), (8.6, 8.5, .75), (9.6, 8.2, .4)], .19, .15, 9, 4, DEAD, .09)
    limb(q, [(5.35, 9.9, 2.4), (5.1, 9.5, 1.8), (5.3, 9.0, 1.1), (5.1, 8.4, .4), (4.9, 8.0, 0)], .2, .13, 9, 4, DEAD, .1)
    limb(q, [(6.3, 10.7, 2.9), (6.9, 10.3, 2.4), (7.8, 9.9, 1.9), (8.9, 9.7, 1.5), (10.0, 9.6, .8)], .16, .14, 8, 4, BARK, .09)
    ero(q, 6.25, 10.7, [(2.65, .1), (2.8, .22), (3.1, .14), (3.4, .02)], 7, BARK, .05)
    limb(q, [(6.4, 9.4, 1.9), (6.2, 8.8, 1.1), (5.9, 8.2, .35), (5.7, 7.9, -.1)], .15, .1, 8, 4, BARK, .1)
    limb(q, [(5.8, 5.6, .35), (6.7, 5.4, .4)], .27, .25, 10, 4, DEAD, .08)
    limb(q, [(-2.9, 6.0, .25), (-3.6, 5.8, .3)], .2, .19, 9, 3, BARK, .06)
    slab(q, 3.4, 7.2, 1.0, .26, .16, 1.1, rz=30, tiltdeg=8, jitter=.03)
    for x, y in ((-8.8, 6.6), (10.8, 5.6), (-13.2, 7.6), (13.4, 7.2)):
        rocks(q, x, y, H(x, y), 2.2, 1.8, U(.9, 1.9), 5)


def roots(q):
    """Re xam ngoan ngoeo tren mat san (de trong mesh Foliage: buoc qua duoc)."""
    for P, r in (([(-6.8, 6.6, .3), (-5.6, 7.1, .45), (-4.2, 6.7, .5), (-2.9, 6.9, .42), (-2.0, 6.4, .3), (-1.2, 6.1, .08)], .11),
                 ([(-5.0, 6.9, .4), (-4.0, 7.3, .55), (-2.8, 7.1, .5), (-1.6, 6.9, .15)], .08),
                 ([(-6.0, 5.4, .1), (-5.0, 5.9, .45), (-4.2, 6.6, .5), (-3.2, 7.4, .2)], .09),
                 ([(5.9, 4.6, .3), (4.9, 5.0, .5), (3.7, 4.8, .42), (2.6, 5.0, .28), (1.7, 4.8, .06)], .10),
                 ([(5.2, 6.6, .3), (4.6, 5.8, .55), (4.4, 5.0, .45), (3.8, 4.1, .1)], .08),
                 ([(1.3, 7.9, .1), (2.1, 7.7, .32), (3.0, 7.9, .4), (3.4, 9.0, .7), (3.3, 9.9, 1.5)], .07)):
        P = [(a, b + (2.2 if P[0][0] < 0 else .6 if b < 7 else 1.6), c) for a, b, c in P]
        C_ = limb(q, P, r * 1.2, r * .5, 6, 4, OLD, .14)
        for p in C_[2::3]:
            if abs(p.x) < 2.7 or p.y > 10.4:
                continue
            twig(q, p, (G(0, 1), G(0, 1), U(.1, .7)), U(.5, 1.2), r * .32)


# ------------------------------------------------------------------ cau go ve phia tay
def rampz(x):
    t = min(1, max(0, (RX0 - x) / (RX0 - RX1)))
    z = DECK + (H(RX1, RY) + .06 - DECK) * t
    return max(z, H(x, RY) + .06) if x < -13.5 else z


def walkway(q):
    x = RX0 - .02
    while x > RX1 - .2:
        w = U(.24, .38)
        a, b = RW + U(-.03, .12), RW + U(-.03, .12)
        s0 = s1 = U(0, .08)
        if random.random() < .16: a, s0 = U(.98, 1.15), .3
        elif random.random() < .16: b, s1 = U(.98, 1.15), .3
        sl = math.degrees(math.atan2(rampz(x - w) - rampz(x), w))
        if s0 == .3: a += .25
        if s1 == .3: b += .25
        put(q, tilt(x - w / 2, RY - a, rampz(x - w / 2) + U(-.012, .022), G(0, .35), sl + G(0, .8), G(0, .8)), plank, a + b, w - .025, .06, s0, s1)
        x -= w
    x = RX0 + .1
    while x > RX1 - .1:     # van lot doc duoi loi di: khong bao gio thung lo
        for dy in (-.62, 0, .62):
            bar(q, (x, RY + dy, rampz(x) - .1), (x - 1.02, RY + dy, rampz(x - 1.02) - .1), .60, .05)
        x -= 1
    for s in (-1, 1):       # dam bien cong queo, tay vin gay
        x = RX0
        while x > RX1:
            L = min(U(1.8, 3.0), x - RX1 + .1)
            y0 = RY + s * (RW + .12)
            bar(q, (x, y0 + G(0, .05), rampz(x) + .06 + G(0, .04)), (x - L, y0 + G(0, .05), rampz(x - L) + .06 + G(0, .04)), .24, .26)
            bar(q, (x, RY + s * .8, rampz(x) - .22), (x - L - .1, RY + s * .8, rampz(x - L) - .22), .2, .26)
            hh = U(.45, 1.25)
            put(q, tilt(x - .3, y0 + s * .06, rampz(x) - .7, G(0, 4), G(0, 4), 0), lambda b: b.box(0, 0, 0, .19, .19, hh + .7, WOOD, .9))
            if random.random() < .55 and x < -8:
                bar(q, (x - .3, y0 + s * .1, rampz(x) + min(hh, .9)), (x - L * U(.6, 1.1), y0 + s * .15, rampz(x - L) + U(.15, .9)), .1, .14)
            x -= L
    x = RX0 - 1.6
    while x > -14.2:        # khung chong xuong vuc
        z = rampz(x)
        bar(q, (x, RY - 1.75, z - .42), (x, RY + 1.75, z - .42), .24)
        for s in (-1, 1):
            bar(q, (x, RY + s * 1.25, z - .4), (x + G(0, .2), RY + s * 1.75, -16), .3)
            bar(q, (x, RY + s * 1.35, -4), (x, RY - s * 1.3, z - .6), .15)
            bar(q, (x, RY + s * 1.3, -2.4), (x - 1.5, RY + s * .9, rampz(x - 1.5) - .3), .16)
        bar(q, (x, RY - 1.6, -4), (x, RY + 1.6, -4), .2)
        x -= 2.7


def parapet(q, fo):
    """Lan can phien da va goi da cu quanh tru trai: tien canh ben trai cua anh 7."""
    x, y = GATE_L
    # phien dai nam tren goi, noi san go voi tru
    ero(q, -4.05, 17.15, [(-9, .85), (-3, .7), (.6, .55), (1.9, .52)], 16, ROCK, .28, True, k=.9)
    slab(q, -4.0, 17.2, 2.14, 1.25, 1.15, .24, rz=8, tiltdeg=2, jitter=.04)
    slab(q, x - .25, y - .95, DECK + .95, 1.9, .5, .3, rz=5, tiltdeg=3, jitter=.04)
    # manh tuong vo dung phia tay tru
    ero(q, -7.6, 17.5, [(-16, 1.7), (-8, 1.35), (-3, 1.15), (.6, 1.0), (1.3, .95)], 20, ROCK, .4, True, k=.8)
    for dx, dy, h, w, ry, rz in ((-1.35, .0, 3.0, .62, -9, 20), (-1.95, .1, 3.5, .55, 4, -12), (-2.45, -.1, 3.1, .66, -21, 8), (-3.1, .2, 2.3, .7, -34, -6)):
        put(q, tilt(x + dx, y + dy, DECK - .6, G(0, 5), ry, rz), lambda b: (extrude(b, [(-w / 2, -.17), (w / 2, -.14), (w * .52, .15), (-w * .5, .17)], 0, h * .55, SLATE), slab(b, 0, 0, h, w * .92, .3, h * .5, SLATE, .07, 0, 1.5)))
    put(q, tilt(x - 1.95, y + .1, 2.9, 0, 4, 10), lambda b: spike(b, 0, 0, 0, 2.2))
    for a, b, L, rx, rz in ((-7.6, 17.2, 2.3, 62, 70), (-7.9, 17.0, 2.5, 48, 100), (-6.8, 16.75, 1.7, 55, 40)):
        put(q, tilt(a, b, 1.5, 0, 0, rz) @ tilt(0, 0, 0, rx), plank, L, .3, .09, .1, .5)
    for i in range(16):
        slab(q, x + U(-2.6, .9), y - 1.0 + G(0, .1), DECK + U(-.1, .9), U(.3, .7), U(.25, .5), U(.25, .5), tiltdeg=12)
    for dx, dy, dz, s in ((-1.05, -.55, 1.6, 1.0), (-1.5, -.7, 1.4, 1.1), (-.95, -.95, 1.2, .9), (-2.1, -.6, 1.6, 1.0), (-.55, -1.1, 1.1, .7), (.95, -.75, .95, .55)):
        fern(fo, x + dx, y + dy, dz, s, OLIVE if s != .7 else OCHRE)
    for dx, dy, dz in ((-1.15, -.7, 2.0), (-1.9, -.65, 2.3), (-2.6, -.6, 1.9)):
        shrub(fo, x + dx, y + dy, dz, .95, 170, (OCHRE, OLIVE, OLIVE, OLIVE, OLIVE, OLIVE, RUST))
    for _ in range(12):
        if _ % 2: grass(fo, x + U(-1.1, .6), y - .95 + G(0, .06), DECK + .94, 6, .28)
        else: grass(fo, x + U(-2.4, 1.2), y - 1.35 + G(0, .1), DECK, 7, .35)


# ------------------------------------------------------------------ tuong bit loi ben trai
def west_wall(q, fo, iv):
    """Tuong da do dinh chan ngang san truoc, hai mat deu nhin thay. Dinh tuong va dinh tru khong noi nao duoi 6.6 m:
    dong go, tru op (4.5 m), chop lan can deu la bac leo, nen thap hon 6.5 m la nhay 1.15 m qua duoc (da thu)."""
    old = q.M
    q.M = at(WEST, 0, 0, 90)        # truc x cuc bo = y that; -y cuc bo = mat phia san
    T, END = .45, 12.35
    top, caps = ((0, 8.4), (2.3, 8.4), (3.6, 7.9), (5.4, 7.5), (6.4, 6.7), (7.5, 6.6), (8.5, 7.4), (10.4, 7.2), (12, 6.9)), []
    q.box(6, 0, -1, 12.3, 2 * T, 7, STONE)
    x, last = -.15, None
    while x < 12:                   # dinh vo bac thang theo tung hang da
        w = min(U(.5, 1.15), 12.1 - x)
        h = max(6.6, round((lerps(x + w / 2, top) + G(0, .28)) * 2) / 2)
        q.box(x + w / 2, 0, 6, w, 2 * T, h - 6, STONE)
        caps.append((h, x + w / 2, w))
        if h > 6.9 and random.random() < .55:
            slab(q, x + w / 2, 0, h + .13, w * 1.02, 2 * T + .22, .15, PLAIN, .03, G(0, 1.5), 1.2)
        elif random.random() < .6:
            q.box(x + w * U(.3, .7), U(-.12, .12), h, w * U(.35, .6), U(.45, .75), U(.18, .42), random.choice((STONE, PLAIN)))
        x += w
    # chan tuong loe, gio chi ngang
    q.box(6, 0, -1, 12.3, 1.34, 1.42, STONE)
    lo, hi = ([(a, b, z) for a, b in ((-.15, -y), (12.15, -y), (12.15, y), (-.15, y))] for y, z in ((.67, .42), (T, .74)))
    q.hull([lo, hi] + [[lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]] for i in range(4)], PLAIN)
    for s in (-1, 1):
        x = 0
        while x < 11.8:
            w = min(U(1.1, 2.0), 12.2 - x)
            if random.random() < .86:
                q.box(x + w / 2, s * (T + .05), 3.0 + G(0, .008), w - .03, .24, .2, PLAIN)
            x += w
        # da khoi nho ra tung hang
        z, row = .75, 0
        while z < 8:
            x = -.5 * (row % 2)
            while x < 11.9:
                w = random.choice((.9, 1.0, 1.0, 1.3))
                a, c = max(0, x), min(11.9, x + w)
                if c - a > .3 and z + .5 < lerps((a + c) / 2, top) - .5 and not 2.6 < z + .25 < 3.3 and random.random() < .42:
                    t = U(.03, .075)         # nho ra it hon 9 cm: khong dat chan leo duoc
                    q.box((a + c) / 2, s * (T + t / 2 - .02), z + .015, c - a - .03, t + .04, .47, random.choice((PLAIN, PLAIN, PLAIN, STONE)))
                x += w
            z, row = z + .5, row + 1
        for x in (4.3, 9.0):        # tru op hai bac, mai doc
            for w, d0, d1, z0, z1 in ((1.15, .85, .5, -1, 2.2), (.95, .5, .06, 2.2, 4.0)):
                q.box(x, s * (T + d0 / 2 - .1), z0, w, d0 + .2, z1 - z0, STONE)
                q.box(x, s * (T + d0 / 2 - .06), z1 - .14, w + .14, d0 + .26, .14, PLAIN)
                zt = z1 + (d0 - d1) * 1.2
                lo = [(x + i * w / 2, s * y, z1) for i, y in ((-1, T - .1), (1, T - .1), (1, T + d0), (-1, T + d0))]
                hi = [(x + i * w / 2, s * y, zt) for i, y in ((-1, T - .1), (1, T - .1), (1, T + d1), (-1, T + d1))]
                q.hull([lo, hi] + [[lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]] for i in range(4)], PLAIN)
    # tru cuoi tuong, an vao lan can va dam xuong vuc: khong lach vong qua duoc
    q.box(END, 0, -7, 1.3, 1.3, 14.1, STONE)
    q.box(END, 0, .3, 1.5, 1.5, .5, PLAIN); q.box(END, 0, 3.0, 1.46, 1.46, .2, PLAIN); q.box(END, 0, 5.9, 1.4, 1.4, .16, PLAIN)
    q.box(END, 0, 7.1, 1.62, 1.62, .2, PLAIN); q.box(END, 0, 7.3, 1.36, 1.36, .5, PLAIN, .55)
    spike(q, END, 0, 7.75, 1.7)
    q.M = old
    # da roi duoi chan tuong, thap de khong thanh bac leo
    for s, n in ((1, 34), (-1, 26)):
        for _ in range(n):
            y, d = 6.9 + G(0, 1.7), .75 + abs(G(0, .75))
            if 1.5 < y < 11.6:
                k = U(.16, .5)
                x = WEST + s * d
                q2 = q.M
                q.M = tilt(x, y, H(x, y) - .08, G(0, 13), G(0, 13), U(0, 180))
                q.box(0, 0, 0, k * U(1.2, 1.7), k, k * .85, random.choice((STONE, PLAIN, PLAIN, ROCK)), .94)
                q.M = q2
    for x, y, w, L, ry, rz in ((WEST + 1.05, 6.2, .75, 1.25, 38, 8), (WEST - 1.0, 7.2, .7, 1.1, -40, -12)):      # phien dinh tuong truot xuong, tua vao chan
        put(q, tilt(x, y, H(x, y) - .05, 0, ry, rz), lambda b: b.box(0, 0, 0, w, L, .17, PLAIN, .97))
    # thuong xuan, co, duong xi hai ben
    for s, spots in ((1, ((1.55, 2.1, 6.4, 9), (5.1, 1.7, 3.6, 6), (9.75, 1.8, 5.2, 8))), (-1, ((1.6, 1.7, 5.4, 7), (6.1, 2.2, 3.9, 8), (10.0, 1.4, 3.6, 5)))):
        f, Y, N = WEST + s * (T + .13), Vector((0, s, 0)), Vector((s, 0, 0))      # Y doi chieu theo mat tuong de phap tuyen la huong ra ngoai
        for y, w, h, n in spots:
            ivy(iv, (f, y if s > 0 else y + w, .15), Y, N, w, h, n)
        for h, y, w in sorted(caps)[:4]:        # ru tu dinh that cua tung khoi, cho tuong thap nhat
            for _ in range(2):
                L = U(.8, 1.9)
                creeper(iv, (f, y + G(0, w * .22), h + U(.04, .14)), Y, N, L * U(.42, .6), L, "hang")
        for _ in range(26):
            y = U(1.6, 11.6)
            x = WEST + s * U(.8, 1.3)
            grass(fo, x, y, None, 9, U(.35, .7))
        for y, k in ((2.1, .8), (3.4, .7), (6.0, .75), (7.9, .85), (10.4, .8)):
            x = WEST + s * U(.85, 1.15)
            fern(fo, x, y, None, k)
        shrub(fo, WEST + s * 1.25, 3.0 if s > 0 else 8.1, None, .85, 90, (OCHRE, OLIVE, OLIVE))


def aside(seed, fn, *a):
    """Goi fn voi day so ngau nhien rieng: them bot chi tiet o day khong lam xe dich phan con lai cua map."""
    s, p = random.getstate(), PR.getstate()
    random.seed(seed); PR.seed(seed)
    fn(*a)
    random.setstate(s); PR.setstate(p)


# ------------------------------------------------------------------ thuc vat
def plants(q):
    for _ in range(2300):
        x, y = G(0, 5.2), U(.9, 11.0)
        if abs(x) > 13.5 or (abs(x) < 3.6 and y > 10.6):
            continue
        near = 1.6 < abs(x) < 5
        if abs(x) < 1.6 and y < 8:
            if random.random() < .12:
                grass(q, x, y, None, 7, .24)
            continue
        if patch(x, y) < 0 and random.random() < .90:
            continue
        grass(q, x, y, None, 9, U(.5, .8) if near and random.random() < .5 else U(.28, .55))
    near = [j for j in JOINT if abs(j[0].x) < 5.5 and j[0].y > 6]
    for a, b in random.sample(near, min(150, len(near))):       # reu det bo doc khe da
        c, d = a.lerp(b, U(.2, .8)), (b - a).normalized()
        L, w, z = U(.12, .34), U(.05, .12), H(c.x, c.y)
        rim = [c + d * L * math.cos(i * 1.047) * U(.7, 1.2) + Vector((-d.y, d.x)) * w * math.sin(i * 1.047) * U(.7, 1.3) for i in range(6)]
        for i in range(6):
            q.face([(*rim[i], z + .05), (*rim[(i + 1) % 6], z + .05), (*c, z + .10)], (0, 0, 1), MOSS)
        if random.random() < .75:
            grass(q, c.x, c.y, z + .02, 5, U(.10, .24), random.choice((None, OLIVE)))
    for _ in range(60):     # reu, co non trong khe van san
        x, y = U(-3, 3), U(13.0, 15.6)
        if abs(x) > .5:
            grass(q, x, y, DECK - .02, 5, U(.08, .2), random.choice((None, OLIVE)))
    for cx, cy, n, h in ((-2.7, 9.7, 24, .55), (2.9, 8.4, 24, .55), (3.2, 7.2, 26, .6), (-2.8, 6.3, 24, .55), (-3.5, 5.4, 32, .65), (2.8, 10.0, 16, .5), (-4.2, 4.6, 30, .65), (-3.2, 8.2, 26, .6), (2.8, 5.4, 20, .5), (3.8, 6.0, 26, .6), (-2.6, 7.4, 20, .5)):
        for _ in range(n):                        # cum co vang day (anh 4)
            grass(q, cx + G(0, .34), cy + G(0, .4), None, 9, h * U(.6, 1.15), GRASS if random.random() < .8 else OLIVE)
    for x in range(-14, 15):                      # chan bac thang, chan lan can
        for _ in range(3):
            a = x + U(0, 1)
            if abs(a) > 3.7:
                grass(q, a, U(10, 11.7), None, 8, U(.5, .9))
    for _ in range(26):
        x = random.choice((-2.6, 2.6, 3.0)) + G(0, .3)
        grass(q, x, Y0 - .25 + G(0, .2), None, 9, U(.25, .45))
    # bui duong xi va bui vang o hai ben cau thang (anh 4)
    for x, y, z, s in ((-4.0, 10.6, .3, 1.0), (-4.5, 9.9, .4, .9), (-3.9, 9.6, .1, .8), (-5.0, 11.2, .5, 1.0), (4.2, 10.9, .5, 1.1), (4.7, 10.2, .7, 1.1),
                       (4.0, 9.7, .2, .9), (5.4, 10.8, 1.0, 1.1), (7.5, 8.2, .3, .9), (-7.2, 8.2, .3, .9), (8.2, 10.8, 1.0, 1.0), (-6.6, 10.9, 1.0, 1.0), (4.3, 8.9, .1, .7)):
        fern(q, x, y, z, s)
        fern(q, x + G(0, .4), y + G(0, .4), z, s * .8)
    for x, y, z, s in ((4.35, 10.6, .3, 1.75), (5.1, 10.9, .9, 1.6), (4.6, 11.5, .6, 1.8), (-4.3, 10.9, .3, 1.2), (-4.9, 10.4, .5, 1.0), (6.2, 11.2, 1.2, 1.4), (5.6, 13.4, .95, 1.5), (4.4, 14.6, 1.0, 1.1),
                       (9.8, 10.9, .8, 1.3), (-9.6, 10.9, .8, 1.2), (12.5, 8.6, .4, 1.3), (-12.4, 8.8, .4, 1.3)):
        shrub(q, x, y, z, s, 230, (OCHRE, OCHRE, RUST, OLIVE))
    for _ in range(26):
        x = random.choice((-1, 1)) * U(4.5, 14)
        fern(q, x, U(4, 9), None, U(.5, .95))
    for _ in range(16):
        x = random.choice((-1, 1)) * U(2.4, 3.2)
        grass(q, x, U(13.2, 13.5) if x < 0 else U(13.4, 15.5), DECK, 6, .35)


NEAR = [(x, y, z) for x in (-13, -6, 0, 6, 13) for y in (.8, 5, 10) for z in (1.6, 4.6)] + [(x, y, z) for x, y in ((0, 13.2), (2.6, 14.4), (-2.4, 14.8), (0, 17), (-2.6, 17.2), (.5, 20.6), (-4.6, 19.6),
        (-7, 14.8), (-12, 14.8), (-16.5, 14.8)) for z in (2.6, 5.2)] + [(0, -3.4, 2.1), (0, -20, 2.2)]
FAR = [(x, y, z) for x, y in ((-20, 9.5), (-30, 9.5), (-36, 14), (-36, 26), (-36, 41)) for z in (.4, 3)]     # xa: bo qua mat chi thay xien


def done(q, name, smooth=True):
    """Bo mat khong diem nhin nao tren lo trinh thay duoc (quay lung hoac chim duoi dat), roi lam muot canh tu."""
    V, n = np.array(q.v), np.array([len(f) for f in q.f])
    st = np.concatenate(([0], np.cumsum(n)[:-1]))
    fi = np.repeat(np.arange(len(n)), n)
    c = np.add.reduceat(V, st) / n[:, None]
    nxt = np.arange(len(V)) + 1
    nxt[st + n - 1] = st
    W = V - c[fi]
    N_ = np.add.reduceat(np.cross(W, W[nxt]), st)
    N_ /= np.maximum(np.linalg.norm(N_, axis=1), 1e-9)[:, None]
    see = np.zeros(len(n), bool)
    for e_, k in [(e_, .05) for e_ in NEAR] + [(e_, .16) for e_ in FAR]:
        d = np.array(e_) - c
        see |= (N_ * d).sum(1) > k * np.linalg.norm(d, axis=1)
    top = np.maximum.reduceat(V[:, 2], st)
    for i in np.nonzero(see & (top < .3))[0]:       # chim duoi mat dat san
        if edge(c[i, 0], c[i, 1]) < -1 and top[i] < H(c[i, 0], c[i, 1]) - .06:
            see[i] = False
    uv = np.array(q.uv).reshape(-1, 2)[see[fi]]
    q.v = V[see[fi]].tolist()
    n = n[see].tolist()
    k, F = 0, []
    for j in n:
        F.append(tuple(range(k, k + j)))
        k += j
    q.f, q.m, q.uv = F, [a for a, b in zip(q.m, see) if b], uv.ravel()
    o = q.finish(name, "Terrace")
    if smooth:
        bm = bmesh.new()
        bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        for f in bm.faces:
            f.smooth = True
        for e_ in bm.edges:
            e_.smooth = len(e_.link_faces) == 2 and e_.calc_face_angle(9) < .72
        bm.to_mesh(o.data)
        bm.free()


def build():
    JOINT.clear()
    q = B()
    court(q); stairs(q)
    done(q, "TerraceCourt")
    fo, tw = B(), B()
    q = B()
    deck(q); broken_end(q); side_steps(q, fo, tw); deck_clutter(q, tw)
    done(q, "TerraceDeck")
    q = B()
    bastions(q, fo)
    gate_pillar(q, *GATE_L, False, 4); gate_pillar(q, *GATE_R, True, -5)
    left_vine(q, tw); parapet(q, fo)
    done(q, "TerraceGate")
    q = B()
    balustrade(q, (-3.9, 12.35), (-9.0, 12.35), .5, broken=.08)
    balustrade(q, (-9.6, 12.35), (-15, 12.35), .5, broken=.3)
    balustrade(q, (5.95, 15.9), (7.2, 12.5), .95, bay=.88, broken=0)
    balustrade(q, (7.3, 12.35), (11.0, 12.35), .5, broken=.05)
    balustrade(q, (11.5, 12.35), (15, 12.35), .5, broken=.35)
    done(q, "TerraceBalustrade")
    q = B()
    wrecks(q)
    torn_banner(q, 4.3, 10.4, .2, 8.9, 3, 7.5, .75, 3.4)
    done(q, "TerraceWreck")
    q = B()
    walkway(q)
    done(q, "TerraceWalkway")
    q, gr, iv = B(), B(), B()
    aside(21, west_wall, q, gr, iv)
    q.finish("TerraceWestWall", "Terrace")          # khong qua done(): giu ca mat tren de nhin tu tren cao van kin
    gr.finish("TerraceWestWallFoliage", "Terrace")
    iv.finish("TerraceIvyFoliage", "Terrace")
    roots(tw)
    tw.finish("TerraceTwigsFoliage", "Terrace")
    plants(fo)
    fo.finish("TerraceFoliage", "Terrace")
    # anh troi xanh lanh hat nguoc tu vuc: vien sang tren mat van va phien da (khong lam sang suong)
    l = light("TerraceSkyGlow", "AREA", (-1, 34, 17), 3000, (.55, .68, 1), 12, (0, 9, .5))
    l.data.volume_factor = 0
