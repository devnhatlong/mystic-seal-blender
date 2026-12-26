"""Vung CROSSING: san do nat, cau day thung, thap vuong ben kia vuc (anh 7-12)."""
from kit import *

R = random.uniform
G = random.gauss
PATHS = [((-16.5, 14.8), (-20, 9.5)), ((-20, 9.5), (-30, 9.5)), ((-30, 9.5), (-36, 14)), ((-36, 14), (-36, 41.5))]
BX, Y0, Y1 = -36, 17.4, 39.7      # truc cau, hai dau phan vong
SAG = 1.1
PX_ = 2.3                         # nua khoang cach hai coc dau cau


def shade(src, name, k):
    """Ban toi (he so k, co the la bo ba mau) cua vat lieu dung chung."""
    m = M[src].copy()
    m.name = name
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    k = k if isinstance(k, tuple) else (k, k, k)
    i = p.inputs["Base Color"]
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
    mx.inputs[0].default_value = 1
    nt.links.new(i.links[0].from_socket, mx.inputs[6])
    mx.inputs[7].default_value = (*k, 1)
    nt.links.new(mx.outputs[2], i)
    p.inputs["Specular IOR Level"].default_value = .3
    return add(name, m, TILE[src])


SLAB = shade(PLAIN, "CourtSlab", (.52, .53, .56))
SPUR = shade(STONE, "SpurStone", (.50, .52, .56))
SPURP = shade(PLAIN, "SpurPlain", (.42, .44, .50))
TST, TPL = shade(STONE, "TowerStone", .55), shade(PLAIN, "TowerPlain", .55)
CRAG = shade(ROCK, "CragRock", (.48, .50, .57))
BLACK = shade(ROCK, "BlackRock", .28)
ROPE = shade(ROPE, "BridgeRope", (.95, 1.08, 1.25))
OLDWOOD = shade(WOOD, "OldWood", (2.5, 2.6, 2.75))
MIDWOOD = shade(WOOD, "MidWood", (1.6, 1.65, 1.8))
DRYLEAF = add("DRYLEAF", flat("DryLeaf", (.135, .074, .021), 0, .95))
OCHRE = add("COURTOCHRE", flat("CourtOchre", (.205, .108, .022), 0, .95))      # la trong vung nay toi, nga o liu
OLIVE = add("COURTOLIVE", flat("CourtOlive", (.088, .072, .019), 0, .95))
GRASS = add("COURTGRASS", flat("CourtGrass", (.235, .172, .046), 0, .95))
MOSS = add("COURTMOSS", flat("CourtMoss", (.052, .052, .016), 0, 1))
PALE = shade(BARK, "PaleThorn", (5.2, 5.0, 4.7))


def off(x, y):
    """Khoang cach toi truc loi di."""
    p, best = Vector((x, y)), 99
    for a, b in PATHS:
        a, b = Vector(a), Vector(b)
        t = min(1, max(0, (p - a).dot(b - a) / (b - a).length_squared))
        best = min(best, (p - a.lerp(b, t)).length)
    return best


def firm(x, y):
    """Mat dat tai day chua sut xuong vuc (cung cong thuc nhieu voi world.terrain)."""
    for i, j in ((0, 0), (.5, 0), (-.5, 0), (0, .5), (0, -.5)):
        a, b = x + i, y + j
        p, e = Vector((a, b, 0)), edge(a, b)
        if e > -1.2 and e + noise.noise(p / 5) * 1.5 + noise.noise(p / 1.7) * .7 > .55:
            return False
    return True


# goc cac hop chua moi vi tri mat nguoi choi / camera co the dung: san, thuong, cau, vuon
EYES = np.array([(x, y, z) for x0, x1, y0, y1, za in ((-41.4, -14.5, .4, 17, -1.0), (-16, 16, -1, 13, .5), (-38, -34, 15, 42, -1.7), (-58, -28, 41, 104, -.7))
                 for x in (x0, x1) for y in (y0, y1) for z in (za, 4.6)])


def fin(q, name, buried=True):
    """finish() sau khi bo mat khong noi nao tren loi di nhin thay (mat day, mat lung, mat chon trong dat)."""
    V = np.array(q.v)
    ln = np.array([len(f) for f in q.f])
    st = np.r_[0, np.cumsum(ln)[:-1]]
    nx = np.arange(len(V)) + 1
    nx[st + ln - 1] = st
    n = np.add.reduceat(np.cross(V, V[nx]), st)
    c = np.add.reduceat(V, st) / ln[:, None]
    keep = np.any(n @ EYES.T - (n * c).sum(1)[:, None] > -.01 * np.linalg.norm(n, axis=1)[:, None], axis=1)
    if buried:
        for i in np.nonzero(keep)[0]:
            x, y, z = c[i]
            if z < H(x, y) - .05 and edge(x, y) < -1.6:
                keep[i] = any(p[2] > H(p[0], p[1]) - .04 or edge(p[0], p[1]) > -1.4 for p in q.v[st[i]:st[i] + ln[i]])
    t = B()
    uv = np.array(q.uv).reshape(-1, 2)
    k = 0
    for i in np.nonzero(keep)[0]:
        a, m = st[i], ln[i]
        t.v += q.v[a:a + m]
        t.f.append(tuple(range(k, k + m)))
        t.m.append(q.m[i])
        k += m
    t.uv = uv[np.repeat(keep, ln)].ravel()
    return t.finish(name, "Crossing")


# ------------------------------------------------------------------ khoi nho
def plank(q, m, L, w, h=.06, mat=WOOD):
    """Van dai theo X cuc bo, van go chay doc theo van. m: ma tran dat."""
    t = B()
    t.box(0, 0, 0, L, w, h, mat, R(.97, 1))
    k = len(q.v)
    mm = q.M @ m
    q.v += [tuple(mm @ Vector(p)) for p in t.v]
    q.f += [tuple(i + k for i in f) for f in t.f]
    q.m += t.m
    a, c = random.random(), random.random()
    for i in range(0, len(t.uv), 2):
        q.uv += (t.uv[i + 1] + a, t.uv[i] * .5 + c)


def splinter(q, m, L, w, h=.05, mat=None, k=None):
    """Van gay: 3 thanh sat nhau, dau dai ngan nhon khac nhau. k: phan bi gay toi da."""
    n, k, mat = 3, R(.05, .5) if k is None else k, OLDWOOD if mat is None else mat
    for i in range(n):
        a, b = -L / 2 + R(0, .10) * L, L / 2 - R(0, k) * L
        y0, y1 = (-.5 + i / n) * w, (-.5 + (i + 1) / n) * w
        c, t = R(y0, y1), R(.10, .35)
        lo = [(a, y0, 0), (b, y0, 0), (b + t, c, h * .3), (b, y1, 0), (a, y1, 0)]
        t_ = B()
        up = [(p[0], p[1], h * (1 if j != 2 else .6)) for j, p in enumerate(lo)]
        t_.hull([lo, up] + [[lo[j], lo[(j + 1) % 5], up[(j + 1) % 5], up[j]] for j in range(5)], mat)
        kk, mm = len(q.v), q.M @ m
        q.v += [tuple(mm @ Vector(p)) for p in t_.v]
        q.f += [tuple(j + kk for j in f_) for f_ in t_.f]
        q.m += t_.m
        u, v = random.random(), random.random()
        for j in range(0, len(t_.uv), 2):
            q.uv += (t_.uv[j + 1] + u, t_.uv[j] * .5 + v)


def pillar(q, x, y, z0, z1, rx, ry, lean=(0, 0), rz=0, cut=.25, n=7, mat=ROCK, levels=5):
    """Tru da nut goc canh; lean: do lech dinh (m); cut: do vat cua mat dinh."""
    ang = sorted((i + R(-.3, .3)) * math.tau / n for i in range(n))
    base = [R(.8, 1.15) for _ in range(n)]
    c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
    ca, h, rings = R(0, 6.28), z1 - z0, []
    for k in range(levels + 1):
        t = 1 - (1 - k / levels) ** 1.7
        dz = 1 - (1 - min(1, (k + 1) / levels)) ** 1.7 - t or .1
        sc = 1.15 - .42 * t ** 2 + (R(-.07, .07) if 0 < k < levels else 0)
        ring = []
        for i, a in enumerate(ang):
            r = base[i] * sc * R(.84, 1.12)
            u, v = rx * r * math.cos(a), ry * r * math.sin(a)
            z = z0 + h * t + (cut * min(h, 14) * .5 * math.cos(a - ca) if k == levels else R(-.3, .3) * dz * h if k else 0)
            ring.append(Vector((x + u * c - v * s + lean[0] * t, y + u * s + v * c + lean[1] * t, z)))
        rings.append(ring)
    cen = [sum(r, Vector()) / n for r in rings]
    for k in range(levels):
        for i in range(n):
            j = (i + 1) % n
            a, b, d, e = rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]
            m = (cen[k] + cen[k + 1]) / 2
            for tri in (((a, b, d), (a, d, e)) if (i + k) % 2 else ((a, b, e), (b, d, e))):
                q.face(tri, sum(tri, Vector()) / 3 - m, mat)
    for i in range(n):
        q.face((rings[-1][i], rings[-1][(i + 1) % n], cen[-1]), (0, 0, 1), mat)


def stone(q, x, y, z, s, mat=PLAIN):
    old = q.M
    q.M = old @ tilt(x, y, z, G(0, 14), G(0, 14), R(0, 360))
    q.box(0, 0, -s * .25, s * R(.8, 1.5), s * R(.7, 1.1), s * R(.4, .8), mat, R(.65, .95))
    q.M = old


def trope(q, P, r=.05, lobes=3, step=.09, pitch=.5, taper=None):
    """Day thung ben: tiet dien co mui, xoan doc theo duong gap khuc P."""
    P = [Vector(p) for p in P]
    pts = [P[0]]
    for a, b in zip(P, P[1:]):
        n = max(1, round((b - a).length / step))
        pts += [a.lerp(b, k / n) for k in range(1, n + 1)]
    n, prev, run = lobes * 3, None, 0
    for i, p in enumerate(pts):
        d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        u = d.cross(Vector((0, 0, 1)) if abs(d.z) < .8 else Vector((1, 0, 0))).normalized()
        w = d.cross(u)
        if i:
            run += (p - pts[i - 1]).length
        rr = r * (taper(i / (len(pts) - 1)) if taper else 1)
        ring = []
        for k in range(n):
            a = k * math.tau / n
            e = rr * (1 + (.17 if lobes == 3 else .2) * math.cos(lobes * a))
            a += run / pitch * math.tau
            ring.append(p + u * math.cos(a) * e + w * math.sin(a) * e)
        if prev:
            for k in range(n):
                j = (k + 1) % n
                f = (prev[0][k], prev[0][j], ring[j], ring[k])
                q.face(f, sum(f, Vector()) / 4 - (p + prev[1]) / 2, ROPE)
        prev = (ring, p)


def cord(q, p0, p1, r0, r1=None, n=4):
    """Ong day khong nap hai dau (nhe hon tube)."""
    p0, p1 = Vector(p0), Vector(p1)
    r1 = r0 if r1 is None else r1
    d = (p1 - p0).normalized()
    u = d.cross(Vector((.13, .2, 1)) if abs(d.z) < .8 else Vector((1, .1, .2))).normalized()
    v = d.cross(u)
    ring = [u * math.cos(i * math.tau / n + .8) + v * math.sin(i * math.tau / n + .8) for i in range(n)]
    for i in range(n):
        a, b = ring[i], ring[(i + 1) % n]
        q.face([p0 + a * r0, p0 + b * r0, p1 + b * r1, p1 + a * r1], a + b, ROPE)


def knot(q, p, d, r, turns=3, w=.035):
    """Vai vong day quan quanh truc d."""
    d = Vector(d).normalized()
    u = d.cross(Vector((.3, .2, 1)) if abs(d.z) < .8 else Vector((1, .2, 0))).normalized()
    v = d.cross(u)
    m = 7 if r > .1 else 5
    for t in range(turns):
        c = Vector(p) + d * (t - (turns - 1) / 2) * w * 1.7
        sk = G(0, .25)
        ring = [c + (u * math.cos(a) + v * math.sin(a)) * r + d * math.sin(a) * sk * r for a in (i * math.tau / m for i in range(m))]
        for i in range(m):         # dai gap doi: bo mat ap vao than
            a, b = ring[i], ring[(i + 1) % m]
            oa, ob = (a - c).normalized() * w * .62, (b - c).normalized() * w * .62
            for e in (-1, 1):
                q.face([a + d * e * w * .8 - oa * .4, b + d * e * w * .8 - ob * .4, b + ob, a + oa], oa + ob + d * e * w, ROPE)


def fray(q, p, d, L=.14, n=5):
    """Dau day tua ra thanh soi."""
    p, d = Vector(p), Vector(d).normalized()
    for _ in range(n):
        e = (d + Vector((G(0, .35), G(0, .35), G(0, .25)))).normalized() * L * R(.5, 1.2)
        o = e.cross(Vector((R(-1, 1), 1, .2))).normalized() * .009
        q.face([p - o, p + o, p + e + Vector((0, 0, -.02))], (0, -1, .2), ROPE)


def smooth(o):
    """Han dinh trung nhau roi to bong muot (day thung)."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=.0004)
    for f in bm.faces:
        f.smooth = True
    bm.to_mesh(o.data)
    bm.free()


def tuft(q, x, y, h=.35, n=13, z=None):
    """Tham co min, nga theo gio."""
    grass(q, x, y, z, n, h * 1.05, GRASS if PR.random() < .75 else OLIVE, .4)


def turf(q, x, y, h=.13, n=10, sp=.26):
    """Mang co lun giua cac phien da."""
    for _ in range(max(1, n // 5)):
        sward(q, x + PR.gauss(0, sp * .7), y + PR.gauss(0, sp * .7), None, 1, h * PR.uniform(1.1, 1.8), "turf" if PR.random() < .6 else "turfgreen", PLANTMID, .03, (.3, 0), 2.3)


def cushion(q, x, y, r, z=None):
    """Dem reu: cum co xanh rat lun."""
    sward(q, x, y, z, 2, r * .8, "turfgreen", PLANTDARK, .02, (.1, 0), 2.6)


def shrub(q, x, y, s=1.0, n=100, mats=None):
    """Bui thap la nho."""
    bush(q, x, y, H(x, y), s, n, mats or (DRYLEAF, OLIVE, OLIVE, OCHRE))


def thorn(q, x, y, s=1.0):
    """Canh gai kho, bac mau, vuon cong tren mat dat."""
    for i in range(4):
        a = i * 1.6 + R(0, .9)
        d, p, r = Vector((math.cos(a), math.sin(a), R(.7, 1.2))), Vector((x, y, H(x, y) - .02)), .028 * s
        for k in range(6):
            e = p + d.normalized() * R(.17, .27) * s
            q.tube(p, e, r, r * .82, 4, PALE)
            t = Vector((G(0, 1), G(0, 1), G(.3, .7))).normalized()
            q.tube(e, e + t * R(.07, .20) * s, r * .6, 0, 3, PALE)
            p, r = e, r * .82
            d += Vector((G(0, .5), G(0, .5), R(-.42, .06)))
            if e.z < H(e.x, e.y) + .06: d.z = abs(d.z) + .2


def frond(q, x, y, s=.8, mat=None, z=None):
    """Duong xi nho, chet kho."""
    fern(q, x, y, z, s * .85, PR.choice((DRYLEAF, OLIVE, OLIVE, RUST)) if mat is None else mat)


def box_crate(q, x, y, z, s=.9, rz=0, lid=True):
    """Thung go ghep van, van go chay doc theo tung tam."""
    old = q.M
    q.M = old @ at(x, y, z, rz)
    q.box(0, 0, .04, s * .92, s * .92, s * (.72 if lid else .2), WOOD)
    mt = random.choice((OLDWOOD, MIDWOOD))
    for a in range(4):
        m = Matrix.Rotation(a * math.pi / 2, 4, "Z")
        for k in range(3):
            plank(q, m @ Matrix.Translation((0, -s * .47, .03 + k * s * .265)), s * .98, .05, s * .245, mt)
        plank(q, m @ Matrix.Translation((-s * .43, -s * .51, .01)) @ Matrix.Rotation(-math.pi / 2, 4, "Y") @ Matrix.Translation((s * .4, 0, -.05)), s * .82, .04, .11, MIDWOOD)
        plank(q, m @ Matrix.Translation((s * .43, -s * .51, .01)) @ Matrix.Rotation(-math.pi / 2, 4, "Y") @ Matrix.Translation((s * .4, 0, -.05)), s * .82, .04, .11, MIDWOOD)
    if lid:
        for k in range(4):
            plank(q, Matrix.Translation((G(0, .01), (k - 1.5) * s * .26, s * .82)), s * 1.06, s * .24, .05, mt)
    q.M = old


# ------------------------------------------------------------------ A. san do nat
def court():
    st, wd, fo, rk = B(), B(), B(), B()
    # phien lat lon, luoi lech, nua chim
    slabs = []
    c, s = math.cos(.30), math.sin(.30)
    for i in range(-14, 15):
        for j in range(-9, 10):
            u, v = i * 1.75 + R(-.22, .22) + (j % 2) * .8, j * 1.55 + R(-.2, .2)
            x, y = -29 + u * c - v * s, 8 + u * s + v * c
            if not (-41.6 < x < -14.8 and .9 < y < 15.6) or random.random() < .24:
                continue
            if x > -20 and y > 11.5:
                continue
            near = off(x, y) < 2.0
            w, d = R(1.15, 1.9), R(1.0, 1.65)
            rz = 17 + G(0, 10)
            top = H(x, y) + (R(.03, .07) if near else R(.03, .16))
            slab(st, x, y, top, w, d, .22, SLAB, .07, rz, 1.2 if near else 3.2)
            slabs.append((x, y, w, d, math.radians(rz)))
    for x, y, rx, ry, w, d in ((-24.5, 5.2, 9, -7, 2.2, 1.5), (-33.6, 5.6, -11, 6, 2.0, 1.6), (-26.5, 6.4, 5, 9, 1.8, 1.3), (-37.6, 9.0, 8, 10, 1.9, 1.5),
                               (-32.3, 14.6, -14, 8, 2.0, 1.4), (-21.5, 5.5, 10, 5, 1.7, 1.2), (-39.4, 6.2, -9, -9, 2.1, 1.5)):
        old = st.M
        st.M = tilt(x, y, H(x, y) - .02, rx, ry, R(0, 90))
        st.box(0, 0, -.1, w, d, .24, SLAB, .97)
        st.M = old

    def on_slab(x, y):
        for a, b, w, d, rz in slabs:
            dx, dy = x - a, y - b
            if abs(dx) < 1.3 and abs(dy) < 1.3:
                u, v = dx * math.cos(rz) + dy * math.sin(rz), -dx * math.sin(rz) + dy * math.cos(rz)
                if abs(u) < w * .43 and abs(v) < d * .43:
                    return True
        return False

    def spot(m=0):
        while True:
            x, y = R(-42, -14.6), R(-.3, 16.4)
            if off(x, y) >= m and firm(x, y):
                return x, y
    # co, duong xi, bui
    k = 0
    while k < 1750:
        x, y = spot()
        if on_slab(x, y) or noise.noise(Vector((x / 2.4, y / 2.4, 4))) < R(-.05, .25):
            continue
        k += 1
        tuft(fo, x, y, R(.16, .34) if off(x, y) < 1.4 else R(.2, .46), 11)
    k = 0
    while k < 1900:         # tham co lun lap khe da
        x, y = spot() if k % 2 else (R(-39.5, -29), R(6.5, 14.8))
        if not firm(x, y) or on_slab(x, y) or noise.noise(Vector((x / 1.7, y / 1.7, 9))) < R(-.25, .15):
            continue
        k += 1
        turf(fo, x, y, R(.08, .17), 9)
    for _ in range(420):       # reu va co mam trong khe
        x, y, w, d, rz = random.choice(slabs)
        u, v = (random.choice((-.53, .53)) * w, R(-.5, .5) * d) if random.random() < .5 else (R(-.5, .5) * w, random.choice((-.53, .53)) * d)
        x, y = x + u * math.cos(rz) - v * math.sin(rz), y + u * math.sin(rz) + v * math.cos(rz)
        if firm(x, y):
            cushion(fo, x, y, R(.07, .19), H(x, y) + R(0, .05))
            turf(fo, x, y, R(.05, .12), 5, .09)
    for _ in range(90):        # canh que kho
        x, y = spot(.4)
        a, z, L = R(0, 6.28), H(x, y) + R(.05, .1), R(.12, .3)
        p = Vector((x, y, z))
        for _ in range(3):
            a += G(0, .45)
            e = p + Vector((math.cos(a) * L, math.sin(a) * L, G(0, .02)))
            o = Vector((-math.sin(a), math.cos(a), 0)) * .011
            fo.face([p - o, p + o, e + o * .7, e - o * .7], (0, 0, 1), BARK)
            p = e
    for _ in range(58):
        x, y = spot(1.1)
        if not on_slab(x, y):
            frond(fo, x, y, R(.4, .8))
    for x, y in ((-31, 14.8), (-32.4, 15.2), (-33.4, 15.7), (-38.6, 14.6), (-39.8, 13.6), (-40.4, 14.9), (-25, 13.2), (-24, 15.2), (-26.2, 15.3), (-29.6, 15.6), (-22, 12.6)):
        for _ in range(2):
            frond(fo, x + G(0, .4), y + G(0, .35), R(.5, .85), random.choice((DRYLEAF, OLIVE, OLIVE)))
    for x, y, z in ((-23.2, 5.2, 1.0), (-26, 4.6, 1.1), (-20.8, 6.2, .8), (-30.4, 6.0, .9), (-25.4, 14.6, 1.0), (-23.4, 13.6, .9), (-31.8, 15.2, .9), (-39.4, 15.2, 1.0),
                    (-40.6, 12.8, .9), (-38.6, 10.6, .7), (-34.2, 5.0, .9), (-20.4, 12.9, .8), (-36.8, 4.0, 1.0), (-28.4, 15.4, .8), (-41.2, 10, .7)):
        shrub(fo, x, y, z * .85, 90)

    # bui vang nau day dac doc tuong chan va quanh dong thung (anh 8, 9, 10)
    WARM = (DRYLEAF, DRYLEAF, OCHRE, OLIVE, OLIVE)
    for _ in range(34):
        x, y = R(-32.5, -20.5), R(12.3, 15.9)
        if off(x, y) > 1.25 and not (-29.2 < x < -25 and 12 < y < 14.4) and (x + 24.3) ** 2 + (y - 14.4) ** 2 > 1.2:
            shrub(fo, x, y, R(.55, 1.0), 105, WARM)
            frond(fo, x + G(0, .5), y + G(0, .4), R(.5, .9), random.choice((DRYLEAF, OLIVE)))
            for _ in range(5):
                tuft(fo, x + G(0, .6), y + G(0, .5), R(.25, .5))
    for x, y in ((-40.4, 14.6), (-39.2, 15.0), (-41.2, 13.7), (-32.2, 13.2), (-31.0, 12.6), (-33.6, 4.6), (-32.4, 3.6), (-30.2, 6.4), (-37.6, 6.6), (-39.8, 7.6), (-33.0, 15.4)):
        shrub(fo, x, y, R(.5, .85), 90, WARM)
        frond(fo, x + G(0, .4), y + G(0, .4), R(.5, .8), DRYLEAF)
    for x, y in ((-26.3, 15.5), (-25.5, 15.2), (-27.1, 15.6), (-28.4, 15.3), (-24.9, 15.8), (-27.7, 14.9), (-22.0, 13.4)):
        shrub(fo, x, y, R(.9, 1.2), 135, (DRYLEAF, OCHRE, OCHRE, OLIVE))
    for x, y, s in ((-24.35, 14.55, 1.7), (-24.0, 13.9, 1.1), (-39.6, 9.9, .7), (-27.2, 5.6, .8)):
        thorn(fo, x, y, s)
    # che chan cau (anh 10): co va bui hai ben loi vao
    for x, y, s in ((-34.1, 14.4, .75), (-33.4, 14.1, .85), (-32.9, 14.8, .8), (-38.0, 14.3, .7), (-37.6, 14.9, .5), (-38.7, 14.0, .8)):
        shrub(fo, x, y, s, 100, WARM)
        for _ in range(7):
            x_, y_ = x + G(0, .45), y + G(0, .35)
            if off(x_, y_) > 1.0:
                tuft(fo, x_, y_, R(.4, .7), 11)

    # tuong chan phia bac, vo tung doan, tru vuong co mu
    def parapet(x0, x1, y0, y1, h, th=.62, cope=True):
        """Doan tuong thap giua hai diem, chan mong sau."""
        d = Vector((x1 - x0, y1 - y0))
        g = H((x0 + x1) / 2, (y0 + y1) / 2)
        st.M = at((x0 + x1) / 2, (y0 + y1) / 2, 0, math.degrees(math.atan2(d.y, d.x)))
        L = d.length
        st.box(0, 0, g - 6, L, th, 6 + h, STONE)
        if cope:
            n, u = max(1, int(L / 1.1)), -L / 2
            for i in range(n):
                w = L / n
                t = G(0, 1.4)
                old = st.M
                st.M = old @ tilt(u + w / 2, G(0, .03), g + h - .01, G(0, 1.5), t, G(0, 1.5))
                st.box(0, 0, 0, w - .04, th + .26, .17, PLAIN, .97)
                st.M = old
                u += w
        st.M = Matrix()

    def pier(x, y, h, s=1.0, lean=0, rz=0):
        g = H(x, y)
        st.M = tilt(x, y, g, lean, G(0, .8), rz)
        st.box(0, 0, -6, s, s, 6 + h, STONE)
        st.box(0, 0, 0, s + .16, s + .16, .22, PLAIN, .96)
        st.box(0, 0, h - .02, s + .14, s + .14, .1, PLAIN)
        st.box(0, 0, h + .08, s + .36, s + .36, .17, PLAIN)
        st.box(0, 0, h + .25, s + .3, s + .3, .12, PLAIN, .8)
        st.M = Matrix()

    pier(-18.7, 16.4, 1.15, .95)
    parapet(-19.2, -22.9, 16.45, 16.45, .78)
    pier(-23.4, 16.4, 1.1, 1.0, 1.5)
    parapet(-23.9, -26.2, 16.45, 16.5, .74)
    parapet(-26.2, -27.3, 16.5, 16.5, .40, cope=False)
    pier(-29.3, 16.35, .85, .95, -4, 3)
    parapet(-29.8, -30.9, 16.45, 16.5, .35, cope=False)
    # bo tay: manh tuong cao do nat dung o y ~ 4.6, roi tuong thap, roi mep vuc trong (anh 9, 10)
    W = -42.0
    y = -1.0
    while y < 3.2:
        w = R(.45, .95)
        h = 13.0 - .12 * (y + 1) ** 1.6 + G(0, .45)
        st.box(W - .1, y + w / 2, -8, 1.3, w, 8 + h, SPUR)
        y += w
    z = -7.0
    while z < 11:       # mep tuong gay lom chom theo hang gach
        h = R(.45, 1.0)
        e = 5.0 - .10 * max(z, 0) + R(-.4, .2)
        st.box(W - .1, (2.4 + e) / 2, z, 1.26, e - 2.4, h, SPUR)
        z += h
    for y, hh in ((3.9, 7.6),):       # tru op co gio nuoc
        st.box(W + .45, y, -7, 1.6, 1.15, 7 + hh * .55, SPUR)
        st.box(W + .45, y, hh * .55, 1.8, 1.35, .2, SPURP)
        st.box(W + .3, y, hh * .55 + .2, 1.3, 1.0, hh * .45 - .4, SPUR)
        st.box(W + .3, y, hh - .2, 1.5, 1.2, .22, SPURP)
        st.box(W + .45, y, -1.6, 1.85, 1.4, .65, SPURP, .93)
    st.box(W + .62, 1.2, -1.7, .3, 5.0, .75, SPURP, 1)
    st.box(W + .6, 1.3, 4.6, .28, 4.0, .22, SPURP)
    st.round = True
    st.M = at(W + .56, 1.5, 0, 90)
    st.frame(1.2, -1.0, 1.8, 0, .3, .3, SPURP)
    st.M = Matrix()
    # tuong thap tiep theo, het o y ~ 9
    parapet(-41.8, -41.8, 4.2, 6.0, 1.0, .75, False)
    pier(-41.7, 6.4, 1.05, .95, 0, 2)
    parapet(-41.8, -41.7, 6.9, 8.4, .72, .75)
    pier(-41.6, 8.9, .95, 1.05, 1, 5)
    old = st.M
    st.M = tilt(-40.4, 7.5, H(-40.4, 7.5) + .42, 3, -6, 12)      # phien ban da ke tren gach vun
    st.box(0, 0, 0, 1.7, 2.3, .22, SLAB, .97)
    st.box(-.2, 0, -.7, .9, 1.5, .72, STONE)
    st.M = old
    # da hoc tron mep tay va vun
    for x, y, r in ((-39.4, 8.6, .42), (-40.2, 9.6, .36), (-38.9, 9.0, .3), (-41, 10.9, .3)):
        rk.prism(x, y, H(x, y) - .12, H(x, y) + r * .7, r * 1.1, r * .6, 7, PLAIN)
    for x, y, w, h in ((-42.2, 12.6, 2.5, .85), (-42.8, 15.6, 2.6, .25), (-32.0, 16.6, 1.7, 1.0), (-43.2, 10.6, 1.8, .15)):
        pillar(rk, x, y, H(x, y) - 3.5, H(x, y) + h * .85, w * .55, w * .45, (G(0, .2), .1), R(0, 180), .22, 7, CRAG)
    for _ in range(150):
        x, y = spot(1.15)
        stone(rk, x, y, H(x, y), R(.12, .42), random.choice((SLAB, SLAB, CRAG)))
    for cx, cy, n in ((-40.6, 6.4, 20), (-26.7, 15.9, 16), (-31.2, 16, 12), (-20.5, 4.6, 14), (-30, 14.8, 10)):
        for _ in range(n):
            x, y = cx + G(0, .7), cy + G(0, .5)
            if off(x, y) > 1.2 and firm(x, y):
                stone(rk, x, y, H(x, y) + R(0, .2), R(.18, .55), SLAB)
    for _ in range(300):       # soi nho trong loi di
        x, y = spot()
        r_ = R(.03, .085)
        rk.prism(x, y, H(x, y) - .01, H(x, y) + r_ * R(.5, .9), r_, r_ * .5, 4, random.choice((ROCK, SLAB)), R(0, 6))
    # da thap che van dau cau nhin tu san (anh 10), chua loi vao rong 3 m
    for x, y, h, rx, ry in ((-33.55, 14.75, 1.0, .75, .5), (-32.85, 15.65, 1.65, .75, .6), (-34.3, 15.45, .62, .34, .5), (-34.15, 16.35, .75, .3, .45),
                            (-38.35, 15.0, 1.15, .6, .45), (-37.95, 15.9, .7, .35, .5), (-39.0, 15.7, 1.7, .7, .6)):
        pillar(rk, x, y, H(x, y) - .5, H(x, y) + h, rx, ry, (G(0, .12), G(0, .08)), R(-25, 25), .35, 6, CRAG, 3)

    # van go gay
    def board(x, y, L, w, rz, ry=0, dz=.05):
        plank(wd, tilt(x, y, H(x, y) + dz, G(0, 3), ry, rz), L, w, .06, MIDWOOD)
    for _ in range(46):
        x, y = spot(1.5)
        board(x, y, R(1.0, 2.7), R(.14, .26), R(0, 180), G(0, 4), R(.03, .16))
    for _ in range(22):       # dong van duoi chan doc go (anh 8 phia truoc)
        x, y = R(-24, -19.6), R(11.0, 13.6)
        if off(x, y) > 1.35:
            board(x, y, R(1.2, 2.8), R(.16, .28), G(35, 28), G(0, 7), R(.04, .34))
    for x, y, rz in ((-22.8, 9.2, 24), (-25.8, 9.9, 75), (-27.2, 8.9, 140), (-31.2, 10.6, 60), (-33.5, 11.6, 20), (-23.6, 10.1, 160), (-29.1, 10.2, 8)):
        board(x, y, R(1.3, 2.0), .2, rz, 0, .035)

    for _ in range(46):       # dong van gay vun: chong lop, nghieng
        x, y = R(-27.6, -20.6), 10.95 + abs(G(0, 1.1))
        if off(x, y) > 1.3 and y < 14:
            splinter(wd, tilt(x, y, H(x, y) + R(.04, .55), G(0, 8), random.choice((-1, 1)) * R(4, 20), G(35, 45)), R(1.0, 2.6), R(.14, .28))
    for x, y in ((-24.6, 7.6), (-25.4, 7.2), (-26.6, 7.6), (-28, 7.4), (-29.5, 7.7), (-33.4, 7.2), (-20.6, 13.1), (-31.2, 12.9), (-30.6, 13.2)):
        for _ in range(3):
            splinter(wd, tilt(x + G(0, .4), y + G(0, .25), H(x, y) + R(.03, .25), G(0, 6), G(0, 9), R(0, 180)), R(1.0, 2.2), R(.14, .26))
    for _ in range(26):
        x, y = R(-25.6, -20.4), R(8.4, 12.6)
        plank(wd, tilt(x, y, H(x, y) + R(.0, .03), G(0, 1.2), G(0, 1), G(30, 30)), R(1.1, 2.4), R(.15, .27), .05, OLDWOOD)

    # dong thung go (anh 9 ben phai)
    g = H(-28, 13)
    st.M = tilt(-30.0, 13.5, g + .62, 3, -5, 14)
    st.box(0, 0, 0, 2.3, 1.5, .24, PLAIN, .96)
    st.box(-.2, .1, -1, 1.7, 1.0, 1.0, STONE)
    st.M = Matrix()
    box_crate(wd, -28.2, 13.9, g - .03, 1.05, 12)
    wd.M = tilt(-29.6, 12.9, g + .16, 24, 8, 40)
    box_crate(wd, 0, 0, 0, .95, 0, False)
    wd.M = tilt(-25.0, 12.9, g + .1, -6, 78, 25)
    box_crate(wd, 0, 0, 0, .8, 0, False)
    wd.M = Matrix()
    box_crate(wd, -27.0, 13.2, g - .03, 1.1, -8)
    box_crate(wd, -28.5, 12.6, g - .03, 1.0, 20, False)
    box_crate(wd, -27.05, 13.3, g + .93, .82, 22)
    box_crate(wd, -28.1, 13.95, g + .9, .75, -15, False)
    box_crate(wd, -25.6, 13.9, g - .03, .9, 34)
    box_crate(wd, -23.7, 15.3, H(-23.7, 15.3) - .03, 1.05, -14)
    g9 = H(-31.5, 7.5) - .04          # dong thung thu hai (anh 9 ben phai)
    for x, y, s_, rz, lid, dz in ((-29.8, 7.6, 1.0, 14, True, 0), (-31.0, 7.5, .95, -10, False, 0), (-28.8, 7.4, .9, 32, True, 0), (-30.0, 7.55, .8, 40, False, .97), (-31.9, 6.9, .8, 20, True, 0)):
        box_crate(wd, x, y, g9 + dz, s_, rz, lid)
    wd.M = tilt(-28.6, 6.3, g9 + .1, 28, 6, 20)
    box_crate(wd, 0, 0, 0, .85, 0, False)
    wd.M = Matrix()
    for _ in range(14):
        splinter(wd, tilt(-30.1 + G(0, 1.0), 6.6 + G(0, .5), g9 + R(.05, .7), G(0, 8), G(0, 14), R(0, 180)), R(1.0, 2.2), R(.14, .26))
    barrel(wd, -26.3, 12.4, g - .02)
    barrel(wd, -29.2, 14.7, g - .02, .38, 1.0)
    for x, y, h in ((-40.2, 2.4, 1.05), (-40.3, 1.4, 1.0), (-40.8, .2, 1.0)):
        barrel(wd, x, y, H(x, y) - .04, .4, h)
    box_crate(wd, -39.4, .5, H(-39.4, .5), 1.0, 5)
    wd.M = at(-27.4, 12.35, g, -6)        # ruong go nap cong
    wd.box(0, 0, 0, 1.15, .62, .5, WOOD)
    old = wd.M
    wd.M = old @ Matrix.Translation((-.575, 0, .5)) @ Matrix.Rotation(math.pi / 2, 4, "Y")
    wd.prism(0, 0, 0, 1.15, .3, .3, 10, WOOD, 0)
    wd.M = old
    for x in (-.42, 0, .42):
        wd.box(x, 0, 0, .07, .66, .53, IRON)
    wd.M = Matrix()
    for x, y, L, rz, ry in ((-30.4, 14.5, 2.4, 60, -38), (-26.3, 14.4, 2.2, 200, -44), (-40.3, 2.7, 1.7, 175, 62)):
        plank(wd, tilt(x, y, H(x, y) + .75, 0, ry, rz), L, .22, .07)
    # co rach nghieng
    ban = B()
    ban.M = tilt(-23.2, 14.3, H(-23.2, 14.3) - .3, -4, 19, 55) @ Matrix.Scale(1.25, 4)
    ban.tube((0, 0, 0), (0, 0, 5.0), .06, .042, 6, WOOD)
    finial(ban, 0, 0, 5.0, .7, .10)
    ban.tube((-.42, 0, 4.62), (.62, 0, 4.72), .04, .032, 5, WOOD)
    nz, x0 = 13, -.38
    for w, L, blow in ((.16, .7, .5), (.13, 1.25, .75), (.2, 1.9, 1.0), (.17, 1.5, 1.15), (.2, 2.3, 1.1), (.12, 1.1, 1.3)):     # dai vai rach bay xien theo gio
        ph = R(0, 6)
        def cl(u, k):
            t = k / nz
            d = L * t
            wv = .10 * math.sin(d * 4.2 + ph) * min(1, d)
            return Vector((x0 + u * w * (1 - .45 * t) + blow * .62 * d ** 1.25, .16 * math.sin(d * 3 + ph + u) * min(1, d), 4.62 + .1 * (x0 + .4) - d * .80 + wv + .10 * u * t))
        for k in range(nz):
            g = R(0, .16) if k > 5 else 0
            pts = [cl(g, k), cl(1 - g, k), cl(1 - g, k + 1), cl(g, k + 1)]
            ban.face(pts if k < nz - 1 else [pts[0], pts[1], (pts[2] + pts[3]) / 2], (0, -1, 0), CLOTH)
        x0 += w
    ban.M = Matrix()
    ban.finish("CourtBanner", "Crossing")
    # canh kho bac trang
    for a in ((-21.3, 11.6), (-22.2, 12.3), (-33.0, 7.0), (-39.0, 8.9)):
        p = Vector((a[0], a[1], H(*a)))
        for _ in range(4):
            q1 = p + Vector((G(0, .5), G(0, .5), R(.2, .55)))
            vine(fo, [p, q1, q1 + Vector((G(.2, .4), G(0, .4), R(-.1, .4)))], .035, True)
    fin(st, "CourtStone")
    fin(wd, "CourtWood")
    fin(rk, "CourtRubble")
    fo.finish("CourtFoliage", "Crossing")


def spur():
    """Manh tuong ngang do nat noi tu nha phu, sat ben trai anh 8: khoi toi khung hinh."""
    q, X = B(), -21.9
    y, tops = -.3, []
    while y < 7.95:
        w = min(R(.7, 1.3), 8.0 - y)
        top = 9.9 - .16 * max(0, y) ** 1.35 + G(0, .45)
        q.box(X, y + w / 2, -3.5, 1.4, w, 3.5 + top, SPUR)
        if random.random() < .5:
            q.box(X + R(-.2, .2), y + w / 2, top, R(.7, 1.2), w * .8, R(.2, .5), SPUR)
        tops.append((y, y + w, top))
        y += w
    for z0, z1, dx, dy in ((-3, .2, 2.1, 1.35), (.2, 2.9, 1.95, 1.2), (2.9, 5.2, 1.75, 1.05)):      # tru op cuoi tuong
        q.box(X, 7.6, z0, dx, dy, z1 - z0, SPUR)
        q.box(X, 7.6, z1 - .1, dx + .10, dy + .09, .16, SPURP)
        z = z0 if z0 > -1 else -1.6
        while z < z1 - .3:          # da op goc tru
            h = R(.32, .55)
            for s in (-1, 1):
                if random.random() < .75:
                    w, t = R(.4, .8) * dy, R(.03, .10)
                    q.box(X + s * (dx / 2 + t / 2 - .02), 7.6 + R(-.5, .5) * (dy - w), z + .015, t + .04, w, min(h, z1 - z) - .03, random.choice((SPUR, SPURP)))
                if random.random() < .7:
                    w, t = R(.3, .6) * dx, R(.03, .09)
                    q.box(X + s * (dx - w) / 2, 7.6 + dy / 2 + t / 2 - .02, z + .015, w, t + .04, min(h, z1 - z) - .03, random.choice((SPUR, SPURP)))
            z += h
    q.box(X, 3.4, 4.35, 1.72, 7.2, .24, SPURP)
    q.box(X, 3.4, -1.7, 1.8, 7.3, 1.5, SPURP, .96)
    for s in (-1, 1):       # da khoi loi ra khong deu
        z, row = -.2, 0
        while z < 9:
            h, y = R(.36, .55), -.2 - (row % 2) * .4
            while y < 7.0:
                w = R(.55, 1.15)
                a, b = max(-.2, y), min(7.0, y + w)
                if b - a > .3 and random.random() < .62 and any(p <= (a + b) / 2 <= r_ and z + h < t for p, r_, t in tops):
                    t = R(.04, .17)
                    q.box(X + s * (.7 + t / 2 - .02), (a + b) / 2, z + .015, t + .04, b - a - .03, h - .03, random.choice((SPUR, SPURP, SPURP)))
                y += w
            z += h
            row += 1
        z = -.1
        while z < 7.6:          # mep gay phia bac
            h = R(.35, .7)
            e = R(.05, .38) if z > 5.3 else 0
            if e:
                q.box(X + s * .33, 8.0 + e / 2 - .02, z, .66, e, h, SPUR)
            z += h
    g = lambda x, y: H(x, y)
    for _ in range(16):
        x, y = X + random.choice((-1, 1)) * R(.8, 1.7), R(2.5, 7.8)
        stone(q, x, y, g(x, y), R(.25, .6), SPURP)
    for y, L, a in ((3.6, 3.6, 24), (4.6, 3.0, 30), (5.9, 3.4, 20), (6.6, 2.6, 33)):       # van dua vao tuong
        x = X + .85 + L * math.sin(math.radians(a))
        plank(q, tilt(x, y, g(x, y), 0, -(90 - a) + 180, G(0, 7)) @ Matrix.Translation((L / 2, 0, 0)), L, .24, .06)
    fin(q, "CourtSpurWall")
    f = B()
    for _ in range(14):
        x, y = X + random.choice((-1, 1)) * R(.9, 1.6), R(3, 7.6)
        frond(f, x, y, R(.5, .9))
        shrub(f, x + G(0, .3), y, R(.4, .75), 75)
    f.finish("CourtSpurFoliage", "Crossing")


# ------------------------------------------------------------------ B. cau day thung
def ground_max(y0, y1):
    return max(H(BX + i * .25, y0 + (y1 - y0) * j / 8) for i in range(-6, 7) for j in range(9))


END0, END1 = ground_max(15.2, 17.6) + .05, ground_max(39.5, 41.9) + .05     # van dau cau nam tren mat dat


def deckz(y):
    a, b = END0, END1
    t = min(1, max(0, (y - Y0) / (Y1 - Y0)))
    return a + (b - a) * t - SAG * 4 * t * (1 - t)


def bridge():
    dk, rp, ps = B(), B(), B()
    y, i, planks = 15.3, 0, []
    while y < 41.75:
        w = R(.24, .40)
        L = 4.05 + R(-.38, .38) + (R(.2, .55) if random.random() < .15 else 0)
        yc = y + w / 2
        sl = math.degrees(math.atan2(deckz(yc + .1) - deckz(yc - .1), .2))
        z = deckz(yc) + G(0, .008)
        mt = random.choice((OLDWOOD, OLDWOOD, MIDWOOD, MIDWOOD, WOOD))
        if i > 3 and i % 7 in (2, 5) and random.random() < .75:       # van gay mot dau, giua cau van lien
            s = random.choice((-1, 1))
            splinter(dk, tilt(BX - s * .1, yc, z - .07, sl * s + G(0, 1.2), G(0, .7), (0 if s > 0 else 180) + G(0, 1.5)), 4.0, w, .07, mt, .24)
        else:
            plank(dk, tilt(BX + G(0, .11), yc, z - .07, sl + G(0, 1.6), G(0, .8), G(0, 1.7)), L, w, R(.055, .095), mt)
        i += 1
        planks.append((yc, w, z))
        y += w + R(.06, .14)
    # thanh doc duoi van: mat bi khong lot chan
    for ox, w in ((-1.65, .14), (-.33, .2), (0, .2), (.33, .2), (1.65, .14)):
        n = 20
        for k in range(n):
            a, b = 15.4 + 26.2 * k / n, 15.4 + 26.2 * (k + 1) / n
            p, q_ = (BX + ox, a, deckz(a) - .135), (BX + ox, b, deckz(b) - .135)
            dk.hull([[(p[0] + s * w / 2, p[1], p[2] + h) for s, h in ((-1, -.05), (1, -.05), (1, .05), (-1, .05))],
                     [(q_[0] + s * w / 2, q_[1], q_[2] + h) for s, h in ((-1, -.05), (1, -.05), (1, .05), (-1, .05))]] +
                    [[(e[0] + s * w / 2, e[1], e[2] + h) for e, (s, h) in ((p, c0), (p, c1), (q_, c1), (q_, c0))]
                     for c0, c1 in (((-1, -.05), (1, -.05)), ((1, -.05), (1, .05)), ((1, .05), (-1, .05)), ((-1, .05), (-1, -.05)))], WOOD)
    # day buoc van: len xuong qua tung tam van
    for ox in (-1.74, -.72, .78, 1.72):
        prev = None
        for k, (yc, w, z) in enumerate(planks):
            jx = BX + ox + (.07 if k % 2 else -.07) + G(0, .015)
            a, b = Vector((jx, yc - w * .42, z + .02)), Vector((jx + G(.0, .03), yc + w * .42, z + .02))
            if prev is not None:
                cord(rp, prev, a, .029, None, 3)
            cord(rp, a, b, .029, None, 3)
            if random.random() < .2:
                for t in (-.045, .045):
                    c = Vector((jx + t * 1.5, yc, z + .025))
                    cord(rp, c - Vector((.01, w * .52, .02)), c + Vector((.02, w * .52, .0)), .025, .025, 3)
                e = Vector((jx, yc + w * .4, z + .02))
                cord(rp, e, e + Vector((G(0, .12), R(-.05, .1), .015)), .017, .012, 3)
                fray(rp, e + Vector((G(0, .06), .05, .015)), (G(0, 1), .6, .1), .10, 3)
            prev = b
    # coc dau cau
    tops = {}
    for yy, hh in ((16.55, 4.8), (40.75, 4.0)):
        for s in (-1, 1):
            x = BX + s * PX_
            g = H(x, 16 if yy < 20 else 41.3)
            lx, ly = s * R(.05, .22), (-.18 if yy < 20 else .15) + G(0, .06)
            base, top = Vector((x, yy, g - 3)), Vector((x + lx, yy + ly, g + hh))
            for k in range(6):
                a, b = base.lerp(top, k / 6), base.lerp(top, (k + 1) / 6)
                ps.tube(a, b, .19 - .011 * k, .19 - .011 * (k + 1), 8, WOOD)
            ps.tube(top, top + Vector((.02, 0, R(.12, .3))), .12, .05, 6, WOOD)
            d = (top - base).normalized()
            at_ = base.lerp(top, (hh + 3 - .42) / (hh + 3))
            for zz, n in ((hh - .42, 6), (hh - 1.5, 4), (1.0, 4), (.25, 5)):
                knot(rp, base.lerp(top, (zz + 3) / (hh + 3)), d, .185, n, .05)
            for _ in range(2):       # dau day thua ru xuong
                a = at_ + Vector((R(-.16, .16), R(-.16, .16), -.1))
                e = a + Vector((G(0, .1), G(0, .1), -R(.9, 1.5)))
                trope(rp, [a, a + Vector((G(0, .08), G(0, .08), -.6)), e], .02, 2, .16, .2)
                fray(rp, e, (0, 0, -1), .2, 7)
            tops[yy < 20, s] = at_
    # tay vin
    mid = deckz(28.6) + 1.9
    for s in (-1, 1):
        a, b = tops[True, s], tops[False, s]
        n = 40

        def hand(t):
            base = a.lerp(b, t)
            m = (a.z + b.z) / 2 - mid
            return base - Vector((s * .14 * math.sin(math.pi * t), 0, m * 4 * t * (1 - t)))
        trope(rp, [hand(i / n) + Vector((G(0, .012), 0, G(0, .012))) for i in range(n + 1)], .068, 3, .16, .75)
        trope(rp, [hand(i / n) + Vector((s * .05 * math.sin(i * 1.1), 0, -.10 + .04 * math.cos(i * 1.3))) for i in range(n + 1)], .032, 2, .20, .45)
        lows, m = [], 13
        for k in range(m):
            t = (k + .75) / (m + .5)
            p = hand(t)
            yb = p.y + G(0, .1)
            foot = Vector((BX + s * 1.97, yb, deckz(yb) - .02))
            d = hand(t + .01) - hand(t - .01)
            knot(rp, p, d, .115, 4, .042)
            for o in (-.05, .05):
                bow = Vector((G(0, .05), o * 1.2 + G(0, .03), 0))
                trope(rp, [p + Vector((0, o * .6, -.06)), p.lerp(foot, .35) + bow, p.lerp(foot, .75) - bow * .5, foot + Vector((0, o, 0))], .024, 2, .125, .5)
            knot(rp, p.lerp(foot, .86), foot - p, .06, 3, .034)
            knot(rp, foot + Vector((0, 0, .03)), (1, 0, 0), .075, 2, .034)
            e = foot + Vector((s * .1, .05, 0))
            f = e + Vector((s * R(.02, .1), G(0, .08), -R(.25, .6)))
            cord(rp, e, f, .022, .014, 3)
            fray(rp, f, f - e, .15, 5)
            if k in ((2, 6, 9) if s > 0 else (4, 8)):       # doan day dut ru xuong tu tay vin
                e = p + Vector((s * .06, R(.25, .5), -.05))
                f = e + Vector((s * R(.05, .2), G(0, .15), -R(.5, 1.0)))
                trope(rp, [e, e.lerp(f, .5) + Vector((G(0, .04), G(0, .04), 0)), f], .022, 2, .16, .3)
                fray(rp, f, f - e, .2, 8)
            lows.append(p.lerp(foot, R(.40, .52)))
        pts = [a - Vector((0, 0, 1.1))] + lows + [b - Vector((0, 0, 1.0))]
        for p, q_ in zip(pts, pts[1:]):       # day phu chung giua cac day treo
            sg = R(.10, .28)
            trope(rp, [p.lerp(q_, i / 6) - Vector((0, 0, sg * 4 * (i / 6) * (1 - i / 6))) for i in range(7)], .022, 2, .16, .64)
        for p in lows:
            knot(rp, p, (0, 0, 1), .05, 2, .03)
    for y_, s, rx in ((24.6, 1, 70), (30.8, -1, 62), (35.2, 1, 76)):       # van gay treo lung lang ben mep
        splinter(dk, tilt(BX + s * 2.05, y_, deckz(y_) - .75, 0, s * rx, G(0, 6)), 1.5, .24, .06, OLDWOOD, .3)
        cord(rp, (BX + s * 1.9, y_, deckz(y_)), (BX + s * 1.93, y_, deckz(y_) - .35), .022, .02, 3)
    fin(dk, "BridgeDeck")
    smooth(fin(rp, "BridgeRopes", False))
    fin(ps, "BridgePosts")


def banks():
    """Cot da nghieng va be da toi hai ben dau cau."""
    q, fo = B(), B()
    for a in (  # x, y, z0, z1, rx, ry, nghieng, xoay, vat
            (-40.0, 18.0, -16, 1.0, 1.4, .8, (-.8, .2), 15, .08), (-39.1, 17.6, -14, -.1, .85, .6, (-.3, .1), -20, .2), (-41.6, 17.8, -18, .4, 1.5, 1.2, (-.4, 0), 40, .1),
            (-31.2, 21.0, -26, -5.5, 1.8, 1.4, (.3, -.2), 20, .08), (-32.2, 18.2, -16, -.3, 1.0, .8, (.45, .2), 65, .10), (-29.4, 18.6, -22, -.4, 1.6, 1.3, (.3, .2), 0, .1),
            (-26.4, 18.7, -22, -2.2, 1.9, 1.3, (0, .3), 10, .1), (-44.0, 14.5, -22, -1.6, 1.6, 2.0, (-.3, 0), 0, .1),
            # bo ben kia: phien nghieng lon ben trai, cot cao ben phai
            (-38.2, 39.4, -17, 2.5, 1.3, .6, (-3.6, .5), -18, .14), (-40.9, 39.2, -17, -.2, 1.3, .9, (-1.4, .2), 10, .15), (-42.8, 39.5, -18, .5, 1.1, .8, (-1.2, .1), 30, .12),
            (-39.0, 41.9, -4, .3, .7, .5, (-.4, .1), 15, .3), (-32.6, 41.7, -5, 1.2, .72, .62, (.15, 0), 8, .12),
            (-31.9, 39.5, -20, 1.4, 1.35, 1.0, (.4, .2), 25, .09), (-29.8, 39.4, -24, -.9, 1.5, 1.0, (.5, .2), 0, .1),
            # ben phai: mot phien nghieng nut doi, roi khoang trong
            (-32.9, 38.9, -22, 4.7, 1.75, .8, (5.0, .4), -8, .07), (-31.3, 40.0, -22, 3.2, 1.45, .7, (5.2, .3), 4, .10), (-32.4, 38.3, -22, .2, 1.0, .5, (3.4, .2), 12, .2),
            # cot gay dung rieng
            (-24.5, 41.4, -30, .9, 1.0, .8, (.7, .2), 20, .12),
            (-45.0, 39.4, -22, -.3, 1.5, 1.1, (-.3, .1), 20, .1), (-46.6, 39.0, -24, -1.2, 1.3, 1.0, (.2, 0), 60, .1)):
        pillar(q, a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], 7, CRAG, 8)
    pillar(q, -29.8, 24.4, -30, 1.8, 2.6, 2.2, (1.3, .3), 15, .08, 8, BLACK, 7)       # vach da den sat ben phai anh 11
    for side, y0, d in ((0, 18.0, 1), (1, 39.0, -1)):       # be da chong lop duoi vuc
        for _ in range(26):
            k = R(0, 1)
            x, y = BX + R(-9.5, 5.5), y0 + d * (k * 2.4 + R(-.3, .3))
            top = -3.6 - 9 * k + R(-1.6, .6)
            if abs(x - BX) < 3.3:
                top = min(top, -4.2)
            pillar(q, x, y, top - R(9, 16), top, R(.8, 1.7), R(.6, 1.2), (G(0, .5), -d * .3), R(0, 180), .1, 6, CRAG, 4)
    for x, y, w, h, n in ((-39.4, 15.9, 1.6, .9, 4), (-32.6, 15.9, 1.4, .8, 3), (-39.0, 42.4, 1.4, .8, 3), (-33.0, 42.6, 1.0, .6, 2)):
        rocks(q, x, y, H(x, y), w, w, h, n, CRAG)
    for _ in range(60):
        s = random.choice((-1, 1))
        x, y = BX + s * R(2.45, 4.2), random.choice((R(14.6, 16.2), R(41.1, 42.8)))
        if not firm(x, y):
            continue
        tuft(fo, x, y, R(.25, .5))
        if random.random() < .35:
            frond(fo, x, y, R(.5, .85))
    for _ in range(34):       # bui vang hai ben dau cau xa
        x, y = random.choice((R(-46.5, -38.8), R(-33.2, -24))), R(40.9, 46.5)
        if firm(x, y):
            shrub(fo, x, y, R(.7, 1.3), 120, (DRYLEAF, OCHRE, OCHRE, OLIVE))
    fin(q, "BridgeheadRocks")
    fo.finish("BridgeheadFoliage", "Crossing")


# ------------------------------------------------------------------ C. thap vuong
def tower():
    b = B()
    b.round = True
    C0 = at(-53, 47.5)
    b.M = C0
    b.box(0, 0, -14, 14.2, 14.2, 14.2, TST, .90)
    b.box(0, 0, .2, 13.1, 13.1, .3, TPL)
    b.box(0, 0, .5, 12.6, 12.6, .75, TPL)
    b.box(0, 0, 1.25, 12.8, 12.8, .2, TPL)
    b.box(0, 0, 1.45, 12.1, 12.1, .3, TPL, .96)
    b.box(0, 0, 1.7, 8.9, 8.9, 18.2, TST)
    for z, s, h in ((15.9, 11.5, .35), (16.25, 11.1, .9), (17.15, 11.6, .28), (17.43, 12.1, .3), (17.73, 11.3, .8), (18.53, 12.2, .28), (18.81, 12.9, .34), (19.15, 12.5, .2)):
        b.box(0, 0, z, s, s, h, TPL)
    for rot in range(4):
        F = C0 @ Matrix.Rotation(rot * math.pi / 2, 4, "Z")
        b.M = F
        b.box(-4.6, -4.6, 1.7, 1.75, 1.75, 14.2, TST)
        for x, y, r in ((-5.42, -5.42, .36), (-4.62, -5.55, .27), (-3.98, -5.4, .27), (-3.38, -5.2, .27), (4.62, -5.55, .27), (3.98, -5.4, .27), (3.38, -5.2, .27)):
            column(b, x, y, 1.75, 14.15, r, 10)
        b.M = F @ Matrix.Translation((0, -4.75, 0))
        b.arch_wall(6.4, 2.0, 9.4, 15.9, .6, 1.7, frame=False)
        b.frame(2.0, 1.75, 9.4, -.36, .34, .3, TPL)
        b.frame(2.34, 1.75, 9.4, -.30, .2, .16, TPL)
        for s in (-1, 1):
            b.box(s * 2.2, -.42, 9.15, .62, .5, .26, TPL)
            b.box(s * 2.2, -.42, 1.7, .62, .5, .5, TPL)
        b.box(0, -.3, 1.7, 4.0, .5, .35, TPL)
        b.M = F
        for i in range(15):       # dai hoa van chan thap, rang cua gio
            x = (i - 7) * .82
            b.M = F @ Matrix.Translation((x, -6.3, .87)) @ Matrix.Rotation(math.pi / 2, 4, "X")
            b.prism(0, 0, 0, .07, .3, .16, 4, TPL, 0)
        b.M = F
        for i in range(19):
            b.box((i - 9) * .64, -5.86, 18.22, .3, .4, .31, TPL)
        # tang tren do nat: cao thap theo tung khoi
        tall = (4.4, 3.0, .7, 1.5)[rot]
        for i in range(9):
            x = -4.6 + i * 1.02
            h = max(.35, tall * (1 - abs(i - 1.5) / 6.5) + R(-.5, .5))
            b.box(x, -4.9, 19.3, 1.04, 1.2, h, TST)
            if h > 2.2:
                b.box(x, -4.9, 19.3 + h, 1.06, 1.45, .2, TPL)
        b.box(-4.75, -4.75, 19.3, 1.9, 1.9, tall + .5, TST)
        b.box(-4.75, -4.75, 19.8 + tall, 2.2, 2.2, .3, TPL, .95)
    # be da phia nam tut xuong vuc
    b.M = Matrix()
    b.box(-54.2, 39.7, -32, 14.2, 6.4, 31.0, TST, .94)
    b.box(-54.2, 39.7, -1.0, 13.7, 6.3, .22, TPL)
    b.box(-54.2, 39.7, -.78, 13.4, 6.0, .3, TPL, .98)
    b.box(-54.2, 39.7, -4.6, 13.9, 6.35, .25, TPL)
    for x in (-60.2, -48.2):
        b.box(x, 37.0, -26, 1.5, 1.4, 24.2, TST, .85)
        b.box(x, 37.0, -1.8, 1.5, 1.35, .25, TPL)
    b.M = Matrix()
    q, fo = B(), B()
    for x, y, h, r in ((-45.6, 41.4, 1.6, 1.1), (-46.6, 42.6, 1.0, .9), (-46.0, 44.6, .9, .7), (-49.8, 38.6, 1.2, .8), (-52.4, 38.2, .7, .7), (-46.4, 54.6, 1.4, 1.0), (-60.4, 41.0, 1.2, 1.0)):
        z = -.5 if y < 40 else H(x, y)
        pillar(q, x, y, z - 1.5, z + h, r, r * .75, (G(0, .3), G(0, .2)), R(0, 180), .4, 6, CRAG)
    for _ in range(60):
        x, y = random.choice(((R(-60, -44), R(40.4, 41.2)), (R(-46.8, -45.4), R(41, 57)), (R(-60.8, -59.4), R(41, 60))))
        z = H(x, y)
        if not firm(x, y):
            continue
        stone(q, x, y, z, R(.15, .5))
    for _ in range(170):
        x, y = random.choice(((R(-48, -43.2), R(40.4, 41.6)), (R(-46.7, -43.5), R(41, 58)), (R(-46.7, -43.5), R(41, 50)), (R(-60, -44), R(54.5, 59))))
        if not firm(x, y):
            continue
        tuft(fo, x, y, R(.3, .6))
        if random.random() < .22:
            frond(fo, x, y, R(.6, 1.0), random.choice((OCHRE, OLIVE, RUST, OLIVE)))
    fin(b, "DarkTower")
    fin(q, "TowerRubble")
    fo.finish("TowerFoliage", "Crossing")


# ------------------------------------------------------------------ cay kho nghieng gio
def limb(q, pts, rr, n):
    """Ong lien tuc doc theo pts."""
    prev = None
    for i, p in enumerate(pts):
        d = (pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]).normalized()
        u = d.cross(Vector((.05, 1, .1))).normalized()
        v = d.cross(u)
        ring = [p + (u * math.cos(k * math.tau / n) + v * math.sin(k * math.tau / n)) * rr[i] for k in range(n)]
        if prev:
            for k in range(n):
                j = (k + 1) % n
                f = (prev[0][k], prev[0][j], ring[j], ring[k])
                q.face(f, sum(f, Vector()) / 4 - (p + prev[1]) / 2, BARK)
        prev = (ring, p)


def tree(seed, size, lean=.2, wp=.5, leaves=.1):
    """Cay manh, than cong, canh toe nhieu huong. -> (mesh than, mesh canh nho)."""
    r = random.Random(seed)
    T, F = B(), B()

    def grow(p, d, L, rad, lv):
        k = (9, 6, 4, 2)[lv]
        pts, rr, kids = [p], [rad], []
        bend = Vector((r.gauss(0, .05), r.gauss(0, .13), r.gauss(0, .08)))
        for i in range(k):
            if i % 3 == 2:
                bend = -bend + Vector((0, r.gauss(0, .07), r.gauss(0, .07)))
            d = (d + Vector(((.03 + .02 * i, .08, .11, .12)[lv] * wp, 0, 0)) + bend * 1.4 + Vector((r.gauss(0, .13), r.gauss(0, .14), r.gauss(.01, .14)))).normalized()
            p = p + d * L / k
            pts.append(p)
            rr.append(rad * (1 - .84 * ((i + 1) / k) ** (.8 if lv else 1)))
            for _ in range((i >= 3) + (i in (5, 7)) if lv == 0 else (i > 0) + (i in (2, 4)) if lv == 1 else 1 + (i == 3) if lv == 2 else 0):
                kids.append((p, d, rr[-1]))
        if lv < 3:
            limb(T if lv < 2 else F, pts, rr, (8, 5, 3)[lv])
        else:
            o = d.cross(Vector((r.gauss(0, .4), 1, r.gauss(0, .4)))).normalized() * rad
            F.face([pts[0] - o, pts[0] + o, pts[1] + o * .7, pts[1] - o * .7], (0, -1, .1), BARK)
            F.face([pts[1] - o * .7, pts[1] + o * .7, pts[2]], (0, -1, .1), BARK)
        if lv >= 2 and r.random() < leaves * 2:
            q_ = r.choice(pts[1:])
            leaf(F, q_, (r.gauss(.4, .5), r.gauss(0, .6), r.gauss(-.1, .5)), r.uniform(.06, .11), .08, r.choice((OCHRE, OLIVE)))
        if lv == 2 and r.random() < .8:
            twigs_end(F, pts[-2], d, L * r.uniform(.7, 1.1))
        for p_, d_, w_ in kids:
            sp = Vector((r.gauss(.25, .55), r.gauss(0, .8), r.uniform(-.25, .85))) if lv == 0 else Vector((r.gauss(.25, .5), r.gauss(0, .6), r.uniform(-.55, .75)))
            grow(p_, (d_ * (.45 if lv == 0 else .7) + sp).normalized(), L * r.uniform(.36, .60), max(w_ * .6, .008), lv + 1)
    grow(Vector((0, 0, -.4)), Vector((lean, r.gauss(0, .08), 1)).normalized(), size, size * .026, 0)
    for i in range(5):
        a = i * 1.257 + r.random() * .5
        c, s_ = math.cos(a) * size, math.sin(a) * size
        limb(T, [Vector((0, 0, .45)), Vector((c * .06, s_ * .06, .06)), Vector((c * .15, s_ * .15, -.35))], [size * .02, size * .016, .02], 5)
    return T.finish("BareTrunk%d" % seed, None, True), F.finish("BareTwigsFoliage%d" % seed, None, True)


def trees():
    kinds = [tree(5, 5.4), tree(11, 4.6, .3, .7), tree(23, 6.2, .15, .6)]
    for i, (x, y, z, rz, s, k) in enumerate(((-40.9, 15.9, None, 20, .9, 0), (-44.8, 43.2, None, -8, 1.0, 2), (-46.4, 55.8, None, 10, .95, 1))):
        z = H(x, y) if z is None else z
        for me, nm in zip(kinds[k], ("BareTreeTrunk", "BareTreeFoliage")):
            place("%s%d" % (nm, i), me, "Crossing", (x, y, z), (0, 0, math.radians(rz)), s)


# ------------------------------------------------------------------ mep dao vuon: cot da nut, tru dung rieng
def crags():
    q = B()
    tops = (-6, -3.2, -1.5, -.45, -2.3, .3, -4.4, -.8)       # phan lon thap hon mat dat
    k = 0

    def one(x, y, a=1.1, b=2.2):
        nonlocal k
        k += 1
        pillar(q, x, y, -32, -1 + tops[(k * 3 + int(R(0, 2))) % 8] + R(-.4, .3), R(a, b), R(1.0, 1.7), (G(0, .5), G(0, .4)), R(0, 180), .10, 7, CRAG, 5)
    for i in range(14):        # mep dong, sat vuon
        one(-26.6 + R(-.7, .3 if i < 4 else .9), 41.2 + i * 1.5, *((.8, 1.3) if i < 4 else (1.1, 2.2)))
    for i in range(7):         # goc lom huong nam
        one(-24.9 + i * 1.5, 60.4 + R(-.8, .4))
    for i in range(17):
        one(-15.3 + R(-.9, 1.1), 60.6 + i * 1.6, 1.3, 2.4)
    for x, y, top, r in ((-13.6, 45.5, -7.5, 1.7), (-4.7, 57.0, -.2, 2.3), (-17.8, 49.0, -.6, 2.2)):
        pillar(q, x, y, -36, top, r, r * .8, (G(0, .8), G(0, .5)), R(0, 180), .08, 8, CRAG, 7)
    fin(q, "IslandCrags")


# ------------------------------------------------------------------ suong bui nau mem
def mist():
    m = bpy.data.materials.new("BrownMist")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    N_ = lambda t: nt.nodes.new("ShaderNode" + t)
    L = nt.links.new
    out, mx, em, tr, uv, geo, no, gr, rp = (N_(t) for t in ("OutputMaterial", "MixShader", "Emission", "BsdfTransparent", "UVMap", "NewGeometry", "TexNoise", "TexGradient", "ValToRGB"))
    cam, near = N_("CameraData"), N_("MapRange")          # tan dan khi lai gan, khong che mat nguoi choi
    near.interpolation_type = "SMOOTHSTEP"
    near.inputs["From Min"].default_value, near.inputs["From Max"].default_value = 5, 14
    L(cam.outputs["View Distance"], near.inputs["Value"])
    uv.uv_map = "UVMap"
    gr.gradient_type = "SPHERICAL"
    L(uv.outputs[0], gr.inputs[0])
    L(geo.outputs["Position"], no.inputs["Vector"])
    no.inputs["Scale"].default_value, no.inputs["Detail"].default_value = .8, 5
    e0, e1 = rp.color_ramp.elements
    e0.position, e0.color, e1.position, e1.color = .36, (.02, .02, .02, 1), .68, (1, 1, 1, 1)
    L(no.outputs[0], rp.inputs[0])

    def mul(a, b):
        n = N_("Math"); n.operation = "MULTIPLY"
        L(a, n.inputs[0])
        if isinstance(b, (int, float)): n.inputs[1].default_value = b
        else: L(b, n.inputs[1])
        return n.outputs[0]
    em.inputs[0].default_value = (.108, .102, .080, 1)
    L(mul(mul(mul(gr.outputs[1], rp.outputs[0]), near.outputs[0]), .62), mx.inputs[0])
    L(tr.outputs[0], mx.inputs[1]); L(em.outputs[0], mx.inputs[2]); L(mx.outputs[0], out.inputs[0])
    m.surface_render_method = "BLENDED"
    v, uvs = [], []
    for x, y, z, w, h, rz in ((-30.5, 17.6, -.3, 5.5, 1.7, 20), (-27, 16.9, .1, 5, 1.5, 32), (-33, 19.5, -.6, 4.5, 1.6, 10), (-24.5, 17.8, .2, 4.5, 1.6, 40),
                              (-29, 41.5, 1.0, 6.5, 2.3, 0), (-26, 43.5, 1.6, 7, 2.4, 14), (-39.5, 44.5, .3, 5, 1.5, -10), (-32, 46.5, .8, 6, 2.0, 5), (-24.5, 42.6, 1.4, 6.5, 2.4, 6)):
        c, s = math.cos(math.radians(rz)) * w, math.sin(math.radians(rz)) * w
        v += [(x - c, y - s, z - h), (x + c, y + s, z - h), (x + c, y + s, z + h), (x - c, y - s, z + h)]
        uvs += [-1, -1, 1, -1, 1, 1, -1, 1]
    me = bpy.data.meshes.new("FogVolumeRaysMist")
    me.from_pydata(v, [], [tuple(range(i, i + 4)) for i in range(0, len(v), 4)])
    me.materials.append(m)
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", uvs)
    me.update()
    place("FogVolumeRaysMist", me, "FX").visible_shadow = False


def build():
    court()
    spur()
    bridge()
    banks()
    tower()
    trees()
    crags()
    mist()
    # anh trang phu: cau va san nam trong bong nha nguyen
    light("BridgeMoon", "SPOT", (-22, 31, 17), 15000, (.62, .84, 1), 1.0, (-36.5, 28, -2), 80)
    light("CourtMoon", "SPOT", (-19.5, 20, 16), 7000, (.62, .84, 1), 1.0, (-30, 8.5, -1), 66)
