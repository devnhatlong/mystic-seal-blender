"""Phan san moi lo ra khi tuong phai lui BACK met: tham co, dat, da vo, la rung, va doan tuong thap khep goc phia vuc.
Chay sau cung trong khu vuon, dung so ngau nhien rieng, nen khong lam doi phan vuon cu."""
from zones.garden import *
from zones import litter as L

NX = WX + BACK            # truc tuong phai moi


class Yard(L.Ground):
    X0, X1, Y0, Y1 = -30.6, NX + 1.2, 60.8, 101.0
    HOLD = False


def fresh(x, y):
    """Dat ma khu vuon cu bo trong vi tuong tung dung o day."""
    return x > -28.0 or in_bay(x, y, .12)


def corner():
    """Tuong do thap noi dau tuong truoc voi dau tuong phai moi, chay sat mep vuc."""
    q = B()
    a, b_ = V3((-27.15, 58.9, 0)), V3((-26.4, 62.0, 0))
    c = V3((NX + .9, 62.75, 0))
    for p0, p1, h0, h1, k in ((a, b_, .9, 1.5, 0), (b_ - V3((.35, 0, 0)), c, 1.75, 1.25, 1)):
        d = p1 - p0
        q.M = Matrix.Translation((p0.x, p0.y, GZ)) @ Matrix.Rotation(math.atan2(d.y, d.x), 4, "Z")
        ln = d.length
        ruin(q, 0, ln, 1.15, lambda x: h0 + (h1 - h0) * x / ln + .45 * math.sin(x * 1.7 + k) + .25 * math.sin(x * 4.1), -3.2)
    q.M = Matrix()
    for _ in range(13):
        x, s = random.uniform(-26.2, NX - 1.2), random.uniform(.22, .6)
        slab(q, x, 63.4 + abs(random.gauss(0, .55)), GZ + random.uniform(.10, .18) + s * .3, s * 1.3, s, s * .55, random.choice((STONE, PLAIN)), .16, None, 13)
    q.finish("GardenWallsCorner", "Garden")


def paving():
    """Phien da lun, vo, dan tu san tron sang cong vang; vai manh vo rai rac."""
    r, k = random.Random(8), K()
    P0, P1, done = V3((-29.25, 84.0, 0)), V3((FX + BACK - .55, FY - .1, 0)), []
    d = (P1 - P0).normalized(); s = V3((-d.y, d.x, 0)); n = (P1 - P0).length
    for _ in range(900):
        t, u, w = r.uniform(.25, n), r.gauss(0, .85), r.uniform(.38, .78)
        p = P0 + d * t + s * u
        if abs(u) > 1.75 or any((p - a).length < (w + b_) * .80 for a, b_ in done) or r.random() < .25 * abs(u): continue
        done.append((p, w))
        flagst(k, shard(r, w * 1.75, r.choice((5, 6, 7))), tilt(p.x, p.y, turf_z(p.x, p.y) + r.uniform(.012, .045), r.gauss(0, 1.8), r.gauss(0, 1.8), r.uniform(0, 360)), .16, r.choice((FLAGST, FLAG2, FLAG3)), .022, .010, r)
    for _ in range(60):
        x, y, w = r.uniform(-28.4, NX - 1.4), r.uniform(63.8, 97), r.uniform(.10, .30)
        flagst(k, shard(r, w * 1.5), tilt(x, y, turf_z(x, y) + w * .16, r.gauss(0, 11), r.gauss(0, 11), 0), w * .75, FLAGST if r.random() < .8 else ROCK, w * .11, 0, r)
    k.finish("GardenYardPaving", "Garden")


def bare():
    """Mang dat am giua co, day hon o loi sang cong."""
    r, k = random.Random(31), K()
    S = [(-26.8, 84.2, 1.9), (-25.0, 86.4, 1.7), (-27.4, 87.4, 1.6), (-25.4, 81.2, 1.5), (-26.6, 77.4, 1.9), (-24.8, 73.4, 1.6), (-26.4, 69.4, 1.7), (-25.2, 65.6, 1.5), (-26.0, 91.4, 1.9), (-25.0, 95.6, 1.7)]
    for x, y, s in S:
        a, m, q = r.random() * 6.28, 6, r.uniform(.6, .95)
        P = [[V3((x + s * (u * math.cos(a) - v * q * math.sin(a)), y + s * (u * math.sin(a) + v * q * math.cos(a)), 0)) for v in (j / 3 - 1 for j in range(m + 1))] for u in (i / 3 - 1 for i in range(m + 1))]
        for i in range(m):
            for j in range(m):
                c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                k.poly([V3((P[a_][b_].x, P[a_][b_].y, turf_z(P[a_][b_].x, P[a_][b_].y) + .022)) for a_, b_ in c], [V3((0, 0, 1))] * 4, [(a_ / m, b_ / m) for a_, b_ in c], SOIL)
    k.finish("GardenYardSoilFoliage", "Garden")
    return S


def grass(g, S):
    q = G()
    path = lambda x, y: abs(y - 84.0 - (x + 29.25) * .25) < 1.5 and 82 < y < 88
    def free(x, y, m): return fresh(x, y) and edge(x, y) < -1.3 and x < NX - .9 and g.get(g.far, x, y) > m
    for _ in range(5200):                # dong co thap day nhu phan vuon cu
        x, y = random.uniform(-30.4, NX - .9), random.uniform(61.6, 100.4)
        c = noise.noise(V3((x * .30, y * .30, 23))) + .4 * noise.noise(V3((x * .9, y * .9, 5)))
        if not free(x, y, .06) or c < -.34 - .5 * random.random(): continue
        if any((x - a) ** 2 + (y - b_) ** 2 < (k_ * .5) ** 2 for a, b_, k_ in S) and random.random() < .75 or path(x, y) and random.random() < .6: continue
        wa = 2.2 * noise.noise(V3((x * .22, y * .22, 17)))
        h, dry, a = random.uniform(.22, .34) * (1 + .5 * c), noise.noise(V3((x * .4, y * .4, 4))) + random.gauss(0, .2), random.uniform(0, math.pi)
        sd, p = V3((math.cos(a), math.sin(a), 0)), V3((x, y, turf_z(x, y) - .03))
        ln = V3((.26 + math.cos(wa) * .2 + random.gauss(0, .1), math.sin(wa) * .28 + random.gauss(0, .1), 0)) * h
        card(q, [p, p + V3((0, 0, h)) + ln], sd, h * random.uniform(1.6, 2.0), "green" if dry < -.20 else "grass", PLANT if random.random() < .55 else PLANTMID)
        if random.random() < .03: sward(q, x, y, None, 1, h * 2.2, "seed", PLANTMID, .06, (.32, 0), 1.0)
    for _ in range(620):                 # bui co cao hon, thanh dam
        x, y = random.uniform(-30.2, NX - 1.0), random.uniform(61.8, 100)
        c = noise.noise(V3((x * .45, y * .45, 9)))
        if not free(x, y, .10) or path(x, y) or random.random() > .55 + c * 1.1: continue
        tuft(q, x, y, 7, .36 * random.uniform(.65, 1.15) * (1 + c * .6), 1.4, .19, 1 if random.random() < .10 else 0)
    b = B()
    n = 0
    for _ in range(400):                 # bui thap toi mau, thua: san can thoang
        if n >= 15: break
        x, y = random.uniform(-28, NX - 1.4), random.uniform(63.5, 99)
        if not free(x, y, .45) or noise.noise(V3((x * .3, y * .3, 2))) < .02 or 79 < y < 91: continue
        s = random.uniform(.6, 1.0)
        if random.random() < .7: bush(b, x, y, None, s, int(72 * s), PR.choice(DUSK))
        else: fern(b, x, y, None, s * .85, PR.choice((DOCHRE, DRUST, DOLIVE, OLIVE)))
        n += 1
    b.finish("GardenYardFoliage", "Garden")
    for _ in range(620):                 # sau tuong va quanh dau tuong phia xa: co thua
        x, y = random.uniform(-22.6, -17.2), random.uniform(84, 109)
        c = noise.noise(V3((x * .45, y * .45, 9)))
        if edge(x, y) > -1.4 or abs(x - NX) < 1.5 and y < 100 or random.random() > .55 + c: continue
        tuft(q, x, y, 8, .36 * random.uniform(.65, 1.2) * (1 + c * .6), 1.8, .19, 1 if random.random() < .12 else 0)
    q.finish("GardenYardGrassFoliage", "Garden")


def leaves(g):
    """La rung don o chan tuong, quanh phien da va thanh vet theo gio."""
    X, Y, sm = g.XX, g.YY, L.sm
    n1, n2, st = g.noise(.45, 11), g.noise(.95, 12), g.streak(38, .9, .16, 15)
    rag = .30 * n1 + .34 * n2 + .30 * st
    D = np.zeros(X.shape)
    for x, y, rx, ry, rz, a in ((-24.6, 83.6, 1.5, .55, 62, 1.0), (-25.6, 86.6, 1.2, .5, 110, .8), (-23.4, 79.0, .6, 1.5, 0, .85), (-23.6, 73.0, .55, 1.7, 5, .9), (-24.0, 66.6, .8, 1.2, -10, .8),
                                (-26.9, 82.4, 1.0, .35, 30, .62), (-26.6, 74.6, 1.2, .3, 35, .6), (-26.9, 68.2, 1.1, .3, 40, .6), (-25.6, 91.0, 1.2, .5, 70, .75), (-23.7, 89.6, .6, 1.3, 0, .85), (-24.4, 94.6, .7, 1.4, 0, .8), (-27.6, 85.6, .8, .3, 20, .55)):
        c, s = math.cos(math.radians(rz)), math.sin(math.radians(rz))
        e = np.hypot(((X - x) * c + (Y - y) * s) / rx, (-(X - x) * s + (Y - y) * c) / ry)
        np.maximum(D, a * sm(.05, .85, 1.05 - e + rag) ** 1.25, out=D)
    D *= 1 - .80 * sm(.018, .055, np.where(g.wall, 0, g.rel))
    D = np.clip(D, 0, 1) * (g.r > DRO + .1) * (X < NX - .7)
    q = L.Leafy()
    g.tone, g.leaf = np.clip(g.noise(.65, 31) + .6 * g.noise(1.7, 32), -1, 1), D
    n = L.drifts(q, g, D, g.S, .034)
    for _ in range(130):
        x, y = L.LR.uniform(-28.4, NX - 1.2), L.LR.uniform(63.5, 98)
        if g.get(g.far, x, y) > .10 and g.r[int((y - g.Y0) / g.ST), int((x - g.X0) / g.ST)] > DRO + .1: L.loose(q, g, x, y, g.S, 0, 0, 1.0)
    q.finish("GardenYardLeavesFoliage")
    return n


def yard():
    if BACK < .5: return
    keep = random.getstate(), PR.getstate(), L.LR.getstate()
    random.seed(208); PR.seed(208); L.LR.seed(208)
    turf_sheets("GardenTurfYardFoliage", MAT["TURF"], MAT["TURF2"], ((-28, -25, 60, 101, 1, .10), (-25, -16, 86, 101, 1, .10), (-22, -16, 101, 111, 1, .10)))
    corner(); paving()
    S = bare()
    g = Yard()
    n = leaves(g)
    grass(g, S)
    print("YARD la %s" % (n,))
    random.setstate(keep[0]); PR.setstate(keep[1]); L.LR.setstate(keep[2])
