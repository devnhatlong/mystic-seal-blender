from kit import *

"""Zone chapel: nha nguyen bo hoang (trong x -9..9, y -26..0) + khoi nha phu phia tay (x -27..-9, y -14..0)."""


def dark(src, name, k, bump=1, uv=None):
    """Ban toi cua vat lieu dung chung, dung cho mat trong nha (khong co anh sang troi)."""
    k = k if isinstance(k, tuple) else (k, k, k)
    m = M[src].copy()
    m.name = name
    nt = m.node_tree
    p = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    i = p.inputs["Base Color"]
    if i.is_linked:
        s = i.links[0].from_socket
        mx = nt.nodes.new("ShaderNodeMix")
        mx.data_type, mx.blend_type = "RGBA", "MULTIPLY"
        mx.inputs[0].default_value = 1
        nt.links.new(s, mx.inputs[6])
        mx.inputs[7].default_value = (*k, 1)
        nt.links.new(mx.outputs[2], i)
    else:
        c = i.default_value
        i.default_value = (c[0] * k[0], c[1] * k[1], c[2] * k[2], 1)
    p.inputs["Specular IOR Level"].default_value = .5 * min(1, k[1])
    for x in list(nt.nodes):
        if x.type == "NORMAL_MAP":
            x.inputs["Strength"].default_value = bump
        if uv and x.type == "TEX_IMAGE":  # keo gian van theo chieu dung
            mp, tc = nt.nodes.new("ShaderNodeMapping"), nt.nodes.new("ShaderNodeUVMap")
            mp.inputs["Scale"].default_value = (*uv, 1)
            nt.links.new(tc.outputs[0], mp.inputs[0]); nt.links.new(mp.outputs[0], x.inputs[0])
    return add(name, m, TILE[src])


# go cua cu: tho doc ro, manh bac mau xen vet nut den
worn = np.clip(fibre(1.3, 7) * 1.5 - .45, 0, 1)
OLDWOOD = add("CHAPEL_OLDWOOD", material("ChapelOldWood", ramp(np.clip(grain * .55 + worn * .45, 0, 1), (.012, .013, .013), (.20, .165, .125)), grain * .6 + fine * .15, 3, .8), 1.8)
K = .66
D_STONE, D_PLAIN, D_WOOD = dark(STONE, "ChapelStone", K), dark(PLAIN, "ChapelPlain", K), dark(WOOD, "ChapelWood", (1.45, 1.35, 1.2))
D_TRIM = dark(PLAIN, "ChapelTrim", (.9, .86, .78), .45, (1.5, .55))   # da vien cua xam be, mon nhan
D_DOOR = dark(OLDWOOD, "ChapelDoor", (.66, .90, .94))
D_EDGE = dark(OLDWOOD, "ChapelDoorEdge", (1.25, 1.45, 1.4))   # go noi/chi cua mon sang hon
D_JAMB = dark(OLDWOOD, "ChapelJamb", (1.02, 1.06, .96))        # tru go nau bac mau
D_CARPET, D_BORDER, D_PAPER = dark(PLAIN, "ChapelCarpet", (.36, .27, .21), .5), dark(CANDLE, "ChapelBorder", .25), dark(PAPER, "ChapelPaper", .2)
D_GRASS, D_OCHRE, D_OLIVE = dark(GRASS, "ChapelGrass", .95), dark(OCHRE, "ChapelOchre", 1.35), dark(OLIVE, "ChapelOlive", .6)
WISP = add("WISP", flat("VioletWisp", (.20, .13, 1), 1.8))
D_IRON = dark(IRON, "ChapelIron", .35)
D_STUD = add("CHAPEL_STUD", flat("ChapelStud", (.036, .042, .046), 0, .42, .35))
D_ROBE = add("CHAPEL_ROBE", flat("ChapelRobe", (.042, .042, .038), 0, .95))
D_CANDLE = dark(CANDLE, "ChapelCandle", .13)
R = random


def mbox(q, m, *a, **k):
    """box voi ma tran cuc bo m."""
    old = q.M
    q.M = old @ m
    q.box(*a, **k)
    q.M = old


def stud(q, x, y, z, r=.035, d=-1):
    """Dinh tan nhin tu phia d (-1: -Y, 1: +Y)."""
    old = q.M
    q.M = old @ Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(90 if d < 0 else -90), 4, "X")
    q.prism(0, 0, 0, r * .8, r, r * .45, 7, D_STUD)
    q.M = old


def plank(q, x, y, z, L, rz=0, ry=0, rx=0, w=.2, t=.05, mat=WOOD):
    mbox(q, tilt(x, y, z, rx, ry, rz), 0, 0, 0, L, w, t, mat)


# ------------------------------------------------------------------ cua lon
def leaf_mesh(s):
    """Canh cua: ban le o goc, canh trai theo huong s*X; mat trong nha la -Y, day nam trong y -.15..0."""
    def f(q):
        W, H0, H1, E = 1.695, .125, 4.595, .28  # E: mep ban le lui vao, khuat sau tru go; mo cua thi lo khe troi
        bx = lambda u0, u1, v0, v1, z0, z1, m=D_DOOR: q.box(s * (u0 + u1) / 2, (v0 + v1) / 2, z0, u1 - u0, v1 - v0, z1 - z0, m)
        for i in range(8):  # van ghep phia ngoai
            bx(E + (W - E) * i / 8 + .004, E + (W - E) * (i + 1) / 8 - .004, -.075, -.03 + .008 * (i % 2), H0, H1)
        bx(E, W, -.078, -.066, H0, H1)
        if s > 0:
            bx(1.63, 1.775, -.165, -.135, H0, H1)  # nep che khe giua
        bx(E, .46, -.135, -.07, H0, H1); bx(1.5, W, -.135, -.07, H0, H1)       # do dung
        for z0, z1 in ((H0, .3), (1.42, 1.72), (4.36, H1)):
            bx(.46, 1.5, -.13, -.07, z0, z1)
        # o duoi: khung long nhau
        for k, (g, v) in enumerate(((0, -.112), (.13, -.098))):
            a, b_, z0, z1 = .46 + g, 1.5 - g, .3 + g, 1.42 - g
            for r_ in ((a, b_, z0, z0 + .05), (a, b_, z1 - .05, z1), (a, a + .05, z0 + .05, z1 - .05), (b_ - .05, b_, z0 + .05, z1 - .05)):
                bx(r_[0], r_[1], v - .008, -.07, r_[2], r_[3], D_EDGE)
        bx(.72, 1.24, -.105, -.07, .58, 1.14)
        for z in (1.40, 1.72):  # gio ngang noi
            bx(.46, 1.5, -.15, -.07, z, z + .035, D_EDGE)
        # o tren: vom tron cham
        old = q.M
        q.M = old @ Matrix.Translation((s * .98, 0, 0))
        q.round = True
        q.frame(.45, 1.78, 3.82, -.105, .05, .07, D_EDGE)
        q.frame(.36, 1.86, 3.80, -.09, .035, .05, D_EDGE)
        arc = q.arch(.51, 3.82)
        for (x0, h0), (x1, h1) in zip(arc, arc[1:]):  # lap goc tren vom
            lo, hi = [(x0, -.118, h0), (x1, -.118, h1), (x1, -.07, h1), (x0, -.07, h0)], [(x0, -.118, 4.37), (x1, -.118, 4.37), (x1, -.07, 4.37), (x0, -.07, 4.37)]
            q.hull([lo, hi] + [[lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]] for i in range(4)], D_DOOR)
        # cham noi: than day leo doi xung, nu an
        def curve(P, r):
            for a, b_ in zip(P, P[1:]):
                q.tube((a[0], -.078, a[1]), (b_[0], -.078, b_[1]), r, r * .9, 5, D_EDGE)
        curve([(0, 1.95), (0, 4.0)], .032)
        for g in (-1, 1):
            curve([(g * .29 * math.sin(t * math.pi) ** .8, 2.0 + 1.0 * t) for t in [i / 10 for i in range(11)]], .024)
            curve([(g * (.02 + .26 * t * (1.6 - t)), 3.02 + .62 * t ** 1.4) for t in [i / 7 for i in range(8)]], .022)
            for z_, l_ in ((2.35, .16), (3.25, .15), (3.55, .13)):
                curve([(0, z_), (g * l_ * .7, z_ + .13), (g * l_, z_ + .1)], .016)
        q.M = old
        for z in [.18 + .3 * i for i in range(15)]:
            stud(q, s * (1.7 if s > 0 else 1.57), -.163 if s > 0 else -.133, z, .026)
            stud(q, s * .41, -.133, z + .1, .018)
        for z in (.55, 2.4, 4.1):  # ban le sat phia ngoai
            bx(0, 1.35, -.026, -.004, z - .05, z + .05, IRON)
        # vong keo
        for v in (-.17,):
            P = [(s * 1.6 + .09 * math.sin(i * math.tau / 10), v, 1.18 + .09 * math.cos(i * math.tau / 10)) for i in range(11)]
            for a, b_ in zip(P, P[1:]):
                q.tube(a, b_, .013, .013, 4, IRON)
            stud(q, s * 1.6, -.13, 1.28, .05)
    return f


def door():
    for n, s in (("DoorL", 1), ("DoorR", -1)):
        place(n, mesh_of(leaf_mesh(s), n + "Mesh"), "Chapel", (-s * 1.7, -.45, 0), (0, 0, math.radians(78 * s)))
    b = B()
    b.round = True
    # vien da nhieu lop
    for half, w, y, d in ((1.70, .16, -.98, .30), (1.86, .10, -.95, .12), (1.96, .24, -1.02, .36), (2.20, .07, -.96, .14), (2.27, .30, -.99, .26)):
        b.frame(half, 0, 4.6, y, w, d, D_TRIM)
    for r_ in (1.91, 2.235):  # con lan tron giua cac lop
        P = [(-r_, 0)] + b.arch(r_, 4.6) + [(r_, 0)]
        for a, c in zip(P, P[1:]):
            b.tube((a[0], -1.04, a[1]), (c[0], -1.04, c[1]), .042, .042, 6, D_TRIM)
    for s in (-1, 1):
        b.box(s * 2.14, -1.08, 0, 1.0, .5, .26, D_TRIM); b.box(s * 2.14, -1.06, .26, .94, .42, .1, D_TRIM, .95)
        # tru go day dong dinh
        b.box(s * 1.56, -.80, 0, .28, .36, 4.62, D_JAMB)
        b.box(s * 1.40, -.80, 0, .12, .14, 4.62, D_JAMB)
        b.box(s * 1.48, -.86, 0, .05, .30, 4.62, D_JAMB)
        for i in range(12):
            stud(b, s * 1.59, -.98, .32 + i * .37, .038)
            stud(b, s * 1.40, -.87, .22 + i * .37, .02)
    b.box(0, -.78, 4.6, 3.4, .36, .3, D_DOOR); b.box(0, -.84, 4.9, 3.4, .34, .07, D_TRIM)
    # tympanum: nua dia + hang nguoi trum mu cham noi
    arc = b.arch(1.7, 4.6)
    for y, o in ((-.66, -1), (-.2, 1)):
        b.face([(x, y, z) for x, z in arc], (0, o, 0), D_PLAIN if o < 0 else PLAIN)
    b.box(0, -.32, 4.6, 3.4, .28, .16, PLAIN)
    for i, h in enumerate((.62, .82, 1.0, .82, .62)):
        old = b.M
        b.M = Matrix.Translation(((i - 2) * .5, -.7, 4.96)) @ Matrix.Scale(.4, 4, (0, 1, 0))
        hooded(b, h, False)
        b.M = old
    for i in range(1, 12):
        a = i * math.pi / 12
        b.tube((1.12 * math.cos(a), -.67, 4.65 + 1.1 * math.sin(a)), (1.6 * math.cos(a), -.67, 4.62 + 1.6 * math.sin(a)), .03, .045, 4, D_PLAIN)
    # phia ngoai
    for half, w, y, d in ((1.79, .11, .06, .2), (1.9, .12, .04, .12), (2.02, .3, .1, .34)):
        b.frame(half, 0, 4.6, y, w, d, PLAIN)
    b.box(0, -.32, -.1, 3.9, 1.3, .11, PLAIN); b.box(0, -.5, 0, 3.4, .34, .115, D_TRIM, .98)  # nguong cua
    b.finish("ChapelDoorway", "Chapel")


# ------------------------------------------------------------------ vo nha
def buttress(q, x, y, deg, z0, steps, mat=STONE):
    """Tru op bac thang; mat ngoai huong +Y cuc bo. steps: (rong, sau, cao toi)."""
    old = q.M
    q.M = old @ at(x, y, 0, deg)
    z = z0
    for i, (w, d, z1) in enumerate(steps):
        q.box(0, d / 2 - .1, z, w, d + .2, z1 - z, mat)
        nd = steps[i + 1][1] if i + 1 < len(steps) else 0
        q.box(0, d / 2 - .06, z1 - .16, w + .16, d + .3, .16, PLAIN)
        a, c = [(-w / 2, nd, z1), (w / 2, nd, z1), (w / 2, nd, z1 + (d - nd) * 1.3), (-w / 2, nd, z1 + (d - nd) * 1.3)], None
        lo = [(-w / 2, -.1, z1), (w / 2, -.1, z1), (w / 2, d + .02, z1), (-w / 2, d + .02, z1)]
        t0, t1 = (-w / 2, -.1), (w / 2, -.1)
        zt = z1 + max(.3, (d - nd) * 1.3)
        hi = [(-w / 2, -.1, zt), (w / 2, -.1, zt), (w / 2, nd, zt), (-w / 2, nd, zt)] if nd else [(-w / 2, -.1, zt), (w / 2, -.1, zt), (w / 2, .0, zt), (-w / 2, .0, zt)]
        q.hull([lo, hi] + [[lo[k], lo[(k + 1) % 4], hi[(k + 1) % 4], hi[k]] for k in range(4)], PLAIN)
        z = z1
    q.M = old


def rough(q, x0, x1, z0, z1, y, d=1, p=.5, skip=None, mats=(ROCK, PLAIN, PLAIN, STONE)):
    """Da khoi loi ra tren mat tuong phang XZ (mat ngoai theo d*Y)."""
    z, row = z0, 0
    while z < z1 - .3:
        h = .5
        x = x0 - (.5 if row % 2 else 0)
        while x < x1:
            w = R.choice((.9, 1.0, 1.0, 1.3))
            a, c = max(x, x0), min(x + w, x1)
            if c - a > .3 and R.random() < p and not (skip and skip((a + c) / 2, z + h / 2)):
                t = R.uniform(.03, .13)
                q.box((a + c) / 2, y + d * (t / 2 - .02), z + .015, c - a - .03, t + .04, h - .03, R.choice(mats))
            x += w
        z += h
        row += 1


def shell():
    b = B()
    b.round = True
    # tuong trong / tuong ngoai tach lop de mat trong toi hon
    for s in (-1, 1):
        b.box(s * 9.2, -13.45, -.6, .4, 26.9, 10.2, D_STONE)
        b.box(s * 9.65, -13.45, -3, .5, 26.9, 12.6, STONE)
    b.box(0, -26.2, -.6, 19, .4, 10.2, D_STONE); b.box(0, -26.65, -3, 19.8, .5, 12.6, STONE)
    old = b.M
    b.M = at(0, -.675); b.arch_wall(18.8, 1.7, 4.6, 9.6, .45, z0=-.1, frame=False, mat=D_STONE)
    b.M = at(0, -.225); b.arch_wall(19.8, 1.7, 4.6, 9.6, .45, z0=-.6, frame=False)
    b.M = old
    # dau hoi hai dau + mai
    for y0, y1 in ((-.9, 0), (-26.9, -26)):
        a, c = [(-9.9, y0, 9.6), (9.9, y0, 9.6), (0, y0, 15.2)], [(-9.9, y1, 9.6), (9.9, y1, 9.6), (0, y1, 15.2)]
        b.hull([a, c] + [[a[i], a[(i + 1) % 3], c[(i + 1) % 3], c[i]] for i in range(3)], STONE)
    for s in (-1, 1):  # mai da phien xep bac
        n = 12
        for i in range(n):
            f0, f1 = i / n, (i + 1.15) / n
            p = lambda f, up: (s * (10.5 - 10.5 * min(f, 1)), 9.25 + 6.1 * min(f, 1) + up)
            (xa, za), (xb, zb) = p(f0, .16), p(f1, .04)
            q0 = [(xa, .25, za), (xb, .25, zb), (xb, .25, zb - .3), (xa, .25, za - .3)]
            q1 = [(x, -27.2, z) for x, _, z in q0]
            b.hull([q0, q1] + [[q0[k], q0[(k + 1) % 4], q1[(k + 1) % 4], q1[k]] for k in range(4)], PLAIN)
    b.box(0, -13.5, 15.25, .35, 27.6, .3, PLAIN)
    finial(b, 0, -.1, 15.4, 2.6, .4)
    b.box(0, .06, 8.7, 20.4, .3, .22, PLAIN); b.box(0, .02, 8.92, 20.1, .2, .14, PLAIN)
    b.frame(1.1, 11.1, 11.7, .02, .3, .25, PLAIN)
    b.face([(x, .03, z) for x, z in [(-1.1, 11.1)] + b.arch(1.1, 11.7) + [(1.1, 11.1)]], (0, 1, 0), IRON)
    ST = [(1.3, 1.25, 3.2), (1.1, .9, 6.6), (.9, .5, 8.6)]
    for x in (-4.6, 4.6, 9.2):
        buttress(b, x, 0, 0, -1, ST)
    for y in (-1, -6.2, -11.4, -16.6, -21.8, -26.2):
        buttress(b, 9.9, y, -90, -3, ST)
        if y < -14:
            buttress(b, -9.9, y, 90, -3, ST)
    for x in (-9, -3, 3, 9):
        buttress(b, x, -26.9, 180, -3, ST)
    for s in (-1, 1):
        b.box(s * 9.98, -13.5, 8.9, .3, 27.2, .3, PLAIN)
    b.box(10.0, -13.5, -3, .5, 27.4, 3.5, PLAIN)
    rough(b, -9.8, -2.5, 0, 8.5, 0, p=.35, skip=lambda x, z: abs(x + 4.6) < .9)
    rough(b, 2.5, 9.8, 0, 8.5, 0, p=.35, skip=lambda x, z: abs(x - 4.6) < .9)
    b.finish("ChapelShell", "Chapel")


def annex():
    """Khoi nha phu phia tay: buc tuong toi ben trai anh 8, 9."""
    b = B()
    X0, X1, T = -27, -9.9, 10.6
    b.box((X0 + X1) / 2, -7.3, -9, X1 - X0, 13.4, T + 9, STONE)
    old = b.M
    for cx, w, hf in ((-23.35, 5.3, 1.5), (-17.75, 5.9, 0), (-12.35, 4.9, 1.2)):  # lop mat bac, y -.6..0
        if hf:
            b.M = at(cx, -.3)
            b.arch_wall(w, hf, 5.4, T, .6, z0=-3, sill=.4 if cx > -20 else -3, frame=False)
            b.frame(hf, .4 if cx > -20 else -2.6, 5.4, .36, .28, .22, PLAIN)
            b.frame(hf - .14, .4 if cx > -20 else -2.6, 5.4, .1, .14, .3, PLAIN)
            b.M = old
        else:
            b.box(cx, -.3, -3, w, .6, T + 3, STONE)
    b.box(-26.5, -.3, -9, 1.0, .6, T + 9, STONE)
    big = [(1.7, 1.35, 3.0), (1.35, .95, 6.9), (1.05, .55, 9.9)]
    for x in (-26.1, -20.3, -15.1, -10.4):
        buttress(b, x, 0, 0, -4, big)
    for y in (-.95, -6.5, -12.6):
        buttress(b, X0, y, 90, -9, big)
    for z, d in ((-.35, .16), (6.95, .16), (T - .1, .34)):   # guong nuoc
        b.box((X0 + X1) / 2, d / 2, z, X1 - X0 + .2, d, .26, PLAIN)
        b.box(X0 - d / 2, -6.9, z, d, 14.1, .26, PLAIN)
    arches = lambda x, z: (abs(x + 23.35) < 2.0 and z < 8.2) or (abs(x + 12.35) < 1.7 and z < 7.8) or any(abs(x - k) < .85 for k in (-26.1, -20.3, -15.1, -10.4))
    rough(b, X0 + .1, X1, -2, 6.9, 0, p=.55, skip=arches)
    rough(b, X0 + .1, X1, 7.2, T - .1, 0, p=.4, skip=arches)
    b.M = at(X0, 0, 0, 90)
    rough(b, -13.9, -.1, -2, 6.9, 0, p=.5, skip=lambda x, z: any(abs(x - k) < .85 for k in (-.95, -6.5, -12.6)))
    rough(b, -13.9, -.1, 7.2, T - .1, 0, p=.4)
    b.M = old
    x = X0 + .1  # tuong chan mai do vo
    while x < X1 - .5:
        w = R.uniform(.8, 1.5)
        b.box(x + w / 2, -.35, T + .1, w - .04, .7, R.choice((.5, .9, .9, 1.3, 1.3)), STONE)
        x += w
    for i in range(10):
        if R.random() < .8:
            b.box(X0 + .35, -1.4 - i * 1.25, T + .1, .7, 1.2, R.choice((.5, .9, 1.3)), STONE)
    b.finish("ChapelAnnex", "Chapel")


def annex_foot():
    b, g = B(), B()
    G = lambda x, y: H(x, y) - .02
    for x, y in ((-18.7, .75), (-17.8, .9), (-22.1, .95), (-13.6, .8)):
        barrel(b, x, y, G(x, y), .38, 1.05)
    b.M = tilt(-19.2, 2.0, G(-19.2, 2.0) + .36, 0, 90, 35); barrel(b, 0, 0, -.5); b.M = Matrix()
    for _ in range(16):  # van dua vao tuong
        x = R.choice((-24.4, -22.9, -19.1, -16.6, -13)) + R.gauss(0, .5)
        L, lean = R.uniform(1.8, 3.4), R.uniform(16, 30)
        z = G(x, 1)
        y1 = .12 + L * math.sin(math.radians(lean))
        mbox(b, Matrix.Translation((x, y1, z)) @ Matrix.Rotation(math.radians(R.gauss(0, 9)), 4, "Y") @ Matrix.Rotation(math.radians(lean), 4, "X"), 0, 0, 0, R.uniform(.16, .3), .05, L, WOOD)
    for _ in range(26):
        x, y = R.uniform(-26.5, -11), R.uniform(1.2, 4.2)
        plank(b, x, y, H(x, y) + .02, R.uniform(.8, 2.4), R.uniform(0, 180), R.gauss(0, 3), 0, R.uniform(.12, .26), .05)
    for _ in range(45):
        x, y = R.uniform(-26.6, -11), 1.0 + abs(R.gauss(0, 1.3))
        s = R.uniform(.15, .55)
        mbox(b, tilt(x, y, H(x, y) - .06, R.gauss(0, 12), R.gauss(0, 12), R.uniform(0, 180)), 0, 0, 0, s * 1.5, s, s * .8, R.choice((PLAIN, ROCK, STONE)), taper=.93)
    for _ in range(26):
        x, y = R.uniform(-26, -10.5), R.uniform(1.4, 5)
        slab(b, x, y, H(x, y) + R.uniform(.03, .09), R.uniform(.7, 1.6), R.uniform(.6, 1.2))
    for x in (-25.2, -21.4, -14.4):
        rocks(b, x, 1.6, G(x, 1.6), 1.6, 1.0, .55, 4)
    crate(b, -23.6, 1.25, G(-23.6, 1.25), .8, 15); crate(b, -16.2, 1.2, G(-16.2, 1.2), .9, -20)
    # tuong thap vo voi da mu
    X, z0 = -27, -2.6
    def pier(y, h, w=.95):
        b.box(X, y, z0, w, w, h - z0, STONE); b.box(X, y, h, w + .28, w + .28, .16, PLAIN); b.box(X, y, h + .16, w + .1, w + .1, .1, PLAIN, .8)
    pier(4.1, -.28); pier(1.5, .1, .85)
    b.box(X, 3.0, z0, .6, 1.4, 2.0, STONE); b.box(X, 3.25, -.6, .8, .75, .14, PLAIN)
    b.box(X, 2.25, z0, .6, .8, 1.5, STONE)
    mbox(b, tilt(X + .75, 2.75, H(-26.2, 2.7) - .05, 4, 14, 20), 0, 0, 0, .85, 1.3, .18, PLAIN)
    mbox(b, tilt(X + .5, .85, H(-26.4, .9) + .1, 0, -12, 8), 0, 0, 0, .9, .8, .6, STONE)
    for _ in range(14):
        x, y = X + R.uniform(.5, 2), R.uniform(.8, 4.8)
        s = R.uniform(.15, .42)
        mbox(b, tilt(x, y, H(x, y) - .04, R.gauss(0, 14), R.gauss(0, 14), R.uniform(0, 180)), 0, 0, 0, s * 1.6, s, s * .7, R.choice((PLAIN, ROCK)))
    b.finish("ChapelAnnexFoot", "Chapel")
    for _ in range(80):
        x, y = R.uniform(-27.4, -10.5), .5 + abs(R.gauss(0, 1.9))
        grass(g, x, y, n=9, h=R.uniform(.3, .6))
    for _ in range(12):
        x, y = R.uniform(-26.8, -11), R.uniform(1.0, 3.6)
        fern(g, x, y, s=R.uniform(.5, .9))
    for x, y in ((-26.3, 2.2), (-22.8, 1.9), (-15.2, 2.0)):
        bush(g, x, y, s=.9, n=50)
    g.finish("ChapelAnnexFoliage", "Chapel")


# ------------------------------------------------------------------ noi that
POSTS = [-2.7 - 3.1 * i for i in range(8)]


def interior():
    b = B()
    b.box(0, -13.2, -.5, 18.4, 26, .45, D_PLAIN)
    y = -26.0
    while y < -.95:  # san lat da
        d = R.uniform(.7, 1.05)
        x = -9.0 - R.random() * .5
        while x < 9:
            w = R.uniform(.7, 1.6)
            if abs(x + w / 2) < 2.2 or R.random() > .06:
                x0, x1 = max(x, -9), min(x + w, 9)
                if x1 - x0 > .1:
                    b.box((x0 + x1) / 2, y + d / 2, -.12, x1 - x0 - .025, min(d, -.92 - y) - .025, .12 + R.uniform(-.03, .012), D_PLAIN)
            x += w
        y += d
    # vom tuong bac: tru ap tuong, guong
    for s in (-1, 1):
        for x, w in ((4.55, .6), (8.7, .6)):
            b.box(s * x, -1.05, 0, w, .36, 9, D_PLAIN); b.box(s * x, -1.08, 0, w + .2, .5, .5, D_PLAIN); b.box(s * x, -1.08, 7.3, w + .2, .5, .2, D_PLAIN)
        old = b.M
        b.round = False
        b.M = at(s * 6.7, -.9)
        b.frame(1.4, .9, 4.2, -.08, .16, .24, D_PLAIN); b.frame(1.2, .9, 4.2, -.05, .08, .14, D_PLAIN)
        for g in (-.65, .65):
            b.M = at(s * 6.7 + g, -.9); b.frame(.5, .9, 3.6, -.04, .07, .12, D_PLAIN)
        for yy in [p - 1.55 for p in POSTS]:  # vom gia tren tuong doc
            b.M = at(s * 9, yy, 0, 90)
            b.frame(1.05, 1.0, 4.6, s * .08, .16, .2, D_PLAIN)
            for g in (-.52, .52):
                b.M = at(s * 9, yy + g, 0, 90); b.frame(.42, 1.0, 4.2, s * .05, .07, .12, D_PLAIN)
        b.M = old
        for yy in POSTS:
            b.box(s * 8.85, yy, 0, .4, .6, 9, D_PLAIN); b.box(s * 8.8, yy, 0, .55, .8, .5, D_PLAIN); b.box(s * 8.8, yy, 6.9, .5, .8, .2, D_PLAIN)
    b.box(0, -1.02, 7.35, 9.0, .3, .22, D_PLAIN)
    q0 = lambda x, z: abs(x) < 2.62 or abs(abs(x) - 4.55) < .3
    rough(b, -8.4, 8.4, .5, 7.3, -.9, -1, .5, lambda x, z: q0(x, z) or (abs(abs(x) - 6.7) < 1.5 and z < 6.6), (D_STONE, D_STONE, D_PLAIN))
    rough(b, -2.55, 2.55, 7.0, 7.4, -.9, -1, .5, None, (D_STONE, D_PLAIN))
    # tran, xa, cot go
    b.box(0, -13.4, 9.0, 18.8, 26.6, .2, D_WOOD)
    for x in range(-8, 9, 2):
        b.box(x + .1, -13.4, 8.78, .2, 25.4, .24, D_WOOD)
    for i, y in enumerate(POSTS):
        for s in (-1, 1):
            x = s * 5.2
            b.box(x, y, 0, .95, .95, .32, D_PLAIN); b.box(x, y, .32, .8, .8, .14, D_PLAIN, .9)
            b.prism(x, y, .46, 7.9, .31, .27, 8, D_WOOD)
            for zz in (2.1, 5.2):
                b.prism(x, y, zz, zz + .12, .335, .335, 8, D_IRON)
            b.box(x, y, 7.55, .8, .8, .3, D_WOOD)
            for g in (-1, 1):
                b.beam((x, y, 6.3), (x + g * 1.5, y, 7.95), .2, .2, D_WOOD)
            old = b.M
            b.M = at(x, y, 0, 90)
            for g in (-1, 1):
                b.beam((0, 0, 6.5), (g * 1.3, 0, 7.95), .18, .18, D_WOOD)
            b.M = old
        b.box(0, y, 7.9, 17.8, .36, .42, D_WOOD)
        b.beam((-3.4, y, 8.3), (0, y, 8.9), .2, .2, D_WOOD); b.beam((3.4, y, 8.3), (0, y, 8.9), .2, .2, D_WOOD)
    for s in (-1, 1):
        b.box(s * 5.2, -13.2, 8.3, .34, 25, .34, D_WOOD)
    # xa gay, van thong xuong
    for p0, p1, r_ in (((7.9, -2.2, 0), (5.9, -1.5, 5.6), .16), ((8.3, -4.4, 0), (4.4, -2.0, 3.2), .13), ((7.2, -5.2, .1), (8.7, -1.6, 4.2), .12), ((-7.6, -4.6, 0), (-6.2, -1.4, 4.6), .13), ((6.6, -9.2, .1), (8.8, -7.4, 5.0), .14)):
        b.tube(p0, p1, r_, r_ * .8, 5, D_WOOD)
    for x, y, L in ((.9, -2.7, 1.5), (-3.1, -8.9, 1.6)):
        plank(b, x, y, 7.9 - L * .5, L, R.uniform(0, 40), 90 + R.gauss(0, 7), 0, .16, .05, D_WOOD)
    b.finish("ChapelInterior", "Chapel")


def shelf(q, x, y, rz, w=2.3, h=5.2, fill=.75, lean=0):
    old = q.M
    q.M = old @ tilt(x, y, 0, lean, 0, rz)
    d = .5
    for s in (-1, 1):
        q.box(s * w / 2, 0, 0, .09, d, h, D_WOOD)
    q.box(0, 0, 0, w, d, .14, D_WOOD); q.box(0, d / 2 - .02, 0, w, .03, h, D_WOOD); q.box(0, 0, h, w + .22, d + .16, .14, D_WOOD); q.box(0, 0, h + .14, w + .06, d, .1, D_WOOD)
    n = int(h / .52)
    for k in range(n):
        z = .14 + k * (h - .14) / n
        if k:
            q.box(0, 0, z - .045, w, d - .02, .045, D_WOOD)
        u = -w / 2 + .08
        while u < w / 2 - .12:
            t, hh = R.uniform(.04, .1), R.uniform(.22, .38)
            if R.random() < fill:
                mbox(q, tilt(u + t / 2, -.02, z, 0, R.choice((0, 0, 0, 9)), 0), 0, 0, 0, t, R.uniform(.24, .32), hh, R.choice((D_CARPET, D_WOOD, D_PLAIN, D_WOOD, CLOTH, D_WOOD)))
            else:
                u += R.uniform(.1, .5)
            u += t + .006
    q.M = old


def chair(q, x, y, rz, fallen=0):
    old = q.M
    q.M = old @ (tilt(x, y, 0, 0, 0, rz) if not fallen else tilt(x, y, .27, 0, 88 * fallen, rz))
    for i in (-1, 1):
        q.box(i * .22, -.2, 0, .055, .055, .47, D_WOOD)
        q.box(i * .22, .22, 0, .06, .06, 1.25, D_WOOD)
        q.box(i * .22, 0, .2, .035, .42, .04, D_WOOD)
        q.box(i * .22, .22, 1.25, .085, .085, .06, D_WOOD)
    q.box(0, 0, .45, .54, .5, .045, D_WOOD)
    q.box(0, .22, 1.08, .42, .035, .13, D_WOOD); q.box(0, .22, .62, .42, .03, .07, D_WOOD)
    for i in (-.12, 0, .12):
        q.box(i, .22, .69, .035, .025, .39, D_WOOD)
    q.box(0, -.2, .27, .42, .03, .04, D_WOOD)
    q.M = old


def table(q, x, y, rz, w=2.0, d=.85, broken=0):
    old = q.M
    q.M = old @ (at(x, y, 0, rz) if not broken else tilt(x, y, .05, 0, broken, rz))
    for k in range(4):
        q.box(R.uniform(-.03, .03), (k - 1.5) * d / 4, .78, w, d / 4 - .015, .07, D_WOOD)
    for i in (-1, 1):
        for j in (-1, 1):
            if not (broken and i > 0):
                q.box(i * (w / 2 - .14), j * (d / 2 - .1), 0, .11, .11, .78, D_WOOD)
        q.box(i * (w / 2 - .14), 0, .64, .06, d - .2, .13, D_WOOD)
        q.box(0, i * (d / 2 - .08), .64, w - .3, .05, .13, D_WOOD)
    if not broken:
        q.box(0, 0, .2, w - .3, .08, .07, D_WOOD)
        for _ in range(4):
            q.box(R.uniform(-.4, .4) * w, R.uniform(-.25, .25) * d, .85, .24, .32, R.uniform(.05, .16), R.choice((D_CARPET, D_WOOD, D_PLAIN)))
        q.box(R.uniform(-.4, .4) * w, .1, .852, .21, .3, .005, D_PAPER)
    q.M = old


def bench(q, x, y, rz, L=2.2, tip=0):
    old = q.M
    q.M = old @ tilt(x, y, .04 if tip else 0, tip, 0, rz)
    q.box(0, 0, .43, L, .36, .07, D_WOOD)
    for i in (-1, 1):
        q.box(i * (L / 2 - .2), 0, 0, .08, .32, .43, D_WOOD)
    q.box(0, 0, .2, L - .4, .06, .08, D_WOOD)
    q.M = old


def candlestick(q, x, y, h=1.7):
    for i in range(3):
        a = i * math.tau / 3 + x
        q.tube((x, y, .22), (x + .24 * math.cos(a), y + .24 * math.sin(a), 0), .022, .016, 5, IRON)
    q.tube((x, y, .15), (x, y, h), .02, .016, 6, IRON)
    for z, r_ in ((.5, .045), (h * .55, .04), (h - .12, .045)):
        q.prism(x, y, z - .03, z, .015, r_, 8, IRON); q.prism(x, y, z, z + .03, r_, .015, 8, IRON)
    q.prism(x, y, h, h + .04, .05, .13, 10, IRON)
    q.prism(x, y, h + .04, h + .04 + R.uniform(.14, .34), .045, .04, 8, D_CANDLE)


def figure(q, x, y, rz):
    """Nguoi ao choang guc xuong, ngoi dua lung. Mat ve -Y cuc bo."""
    old = q.M
    q.M = b0 = old @ at(x, y, 0, rz)
    m, n = D_ROBE, 14

    def loft(rings, mt=m):
        """rings: (tam, rx, ry); noi cac vong elip, bit hai dau."""
        P = [[Vector(c) + Vector((rx * math.cos(k * math.tau / n), ry * math.sin(k * math.tau / n), 0)) for k in range(n)] for c, rx, ry in rings]
        for a, b_, r0, r1 in zip(P, P[1:], rings, rings[1:]):
            mid = (Vector(r0[0]) + Vector(r1[0])) / 2
            for k in range(n):
                f = [a[k], a[(k + 1) % n], b_[(k + 1) % n], b_[k]]
                q.face(f, sum(f, Vector()) / 4 - mid, mt)
        q.face(P[0], (0, 0, -1), mt); q.face(P[-1], (0, 0, 1), mt)
    # than ngoi, vai sup, dau guc ve truoc
    loft([((0, .05, 0), .56, .5), ((0, .08, .16), .44, .4), ((.01, .14, .4), .33, .28), ((.02, .16, .66), .31, .24), ((.03, .12, .84), .33, .22), ((.04, .06, .95), .24, .19), ((.05, .0, 1.02), .13, .13)])
    q.M = b0 @ tilt(.05, -.0, .93, 48, 9, 0)
    loft([((0, 0, -.04), .15, .17), ((0, .01, .08), .185, .2), ((0, .02, .2), .17, .19), ((0, .05, .31), .1, .12), ((0, .09, .37), .02, .03)])
    q.prism(0, -.165, .02, .2, .085, .06, 8, IRON)      # bong toi trong mu
    q.M = b0
    for s in (-1, 1):
        L = [(s * .27, .1, .82), (s * .37, -.08, .52), (s * .28, -.36, .36), (s * .1, -.5, .3)]
        for a, c, r0, r1 in zip(L, L[1:], (.13, .125, .13), (.125, .13, .1)):
            q.tube(a, c, r0, r1, 9, m)
        k = .34 if s > 0 else .2                         # dau goi duoi ao
        q.tube((s * .16, 0, .16), (s * .23, -.56, k), .2, .16, 10, m); q.tube((s * .23, -.56, k), (s * .28, -1.05, .08), .16, .1, 10, m)
    # vat ao trai tren san
    n = 18
    edge_ = [(.62 * math.cos(k * math.tau / n) * R.uniform(.9, 1.15), -.42 + .82 * math.sin(k * math.tau / n) * R.uniform(.9, 1.1), .015) for k in range(n)]
    mid_ = [(p[0] * .6, -.42 + (p[1] + .42) * .6, .2 + .05 * math.sin(k * 2.1)) for k, p in enumerate(edge_)]
    for k in range(n):
        q.face([edge_[k], edge_[(k + 1) % n], mid_[(k + 1) % n], mid_[k]], (0, 0, 1), m)
    q.face(mid_, (0, 0, 1), m)
    for k in range(9):                                  # nep vai
        a = math.pi * (1.05 + k * .115)
        q.tube((.24 * math.cos(a), .14 + .2 * math.sin(a), .8), (.55 * math.cos(a), .02 + .62 * math.sin(a), .03), .022, .04, 5, m)
    q.M = old


def carpet(b):
    """Tham dai mon, vien tet hai day don gian."""
    W, Y0, Y1, z = 1.9, -25.2, -1.75, .03
    y = Y0
    while y < Y1:
        d = min(.5, Y1 - y)
        for i in range(8):
            x0, x1 = -W + i * W / 4, -W + (i + 1) * W / 4
            if R.random() < .05 and 0 < i < 7:  # cho rach nham nho
                c = (x0 + W / 4 * R.uniform(.35, .75), y + d * R.uniform(.3, .7), z)
                b.face([(x0, y, z), (x1, y, z), c], (0, 0, 1), D_CARPET); b.face([(x0, y, z), c, (x0, y + d, z)], (0, 0, 1), D_CARPET)
                if R.random() < .6:
                    b.face([(x1, y, z), (x1, y + d, z), c], (0, 0, 1), D_CARPET)
                continue
            b.face([(x0, y, z), (x1, y, z), (x1, y + d, z), (x0, y + d, z)], (0, 0, 1), D_CARPET)
        for s in (-1, 1):  # tua vien
            for k in range(5):
                L = R.uniform(.04, .15)
                yy = y + k * d / 5
                b.face([(s * W, yy, z), (s * W, yy + .06, z), (s * (W + L), yy + R.uniform(-.03, .06), z - .008)], (0, 0, 1), D_BORDER)
        y += d
    zb = z + .006
    def strip(x, a, b_, w):
        n = int((b_ - a) / 1.0)
        for i in range(n):
            if R.random() < .93:
                b.box(x, a + (i + .5) * (b_ - a) / n, zb - .003, w, (b_ - a) / n, .003, D_BORDER)
    for s in (-1, 1):
        strip(s * (W - .05), Y0, Y1, .045); strip(s * (W - .57), Y0, Y1, .045)
        c, P, n = s * (W - .31), .9, 12
        for i in range(int((Y1 - Y0) / P) * n):
            for k, sg in enumerate((1, -1, 0)):
                f = lambda j: Vector((c + (sg * .16 * math.sin(j / n * math.tau) if sg else .16 * math.cos(j / n * math.tau * .5) * (1 if i % (2 * n) >= 0 else 1)), Y1 - j / n * P, zb))
                ph = i % n
                if (k == 0 and ph in (0, 11)) or (k == 1 and ph in (5, 6)) or R.random() < .03:
                    continue
                p0, p1 = f(i), f(i + 1)
                t = (p1 - p0).normalized(); o = Vector((-t.y, t.x, 0)) * .03
                b.face([p0 - o, p0 + o, p1 + o, p1 - o], (0, 0, 1), D_BORDER)


def web(q, c, u, v, r_=1.2):
    """Mang nhen goc: soi manh toa ra tu c trong goc giua u, v."""
    c, u, v = Vector(c), Vector(u).normalized(), Vector(v).normalized()
    n = u.cross(v)
    def line(a, b_):
        o = (b_ - a).cross(n)
        if o.length > 1e-6:
            o = o.normalized() * .0035
            q.face([a - o, a + o, b_ + o, b_ - o], n, D_PAPER)
    D = [(u * math.cos(t) + v * math.sin(t)) * r_ * R.uniform(.7, 1.1) for t in [i * math.pi / 12 for i in range(7)]]
    for d in D:
        line(c, c + d)
    for k in (.25, .42, .58, .75, .9):
        for a, b_ in zip(D, D[1:]):
            mid = (a + b_) * .5 * k * .9
            line(c + a * k, c + mid); line(c + mid, c + b_ * k)


def dressing():
    b = B()
    carpet(b)
    b.finish("ChapelCarpet", "Chapel")
    b = B()
    for y in (-1.9, -5.8, -8.9, -12, -15.1, -18.2, -21.3):
        shelf(b, -8.45, y - 1.5 if y < -2 else -2.45, 90 if y < -2 else 90, 2.2 if y < -2 else 2.0, R.uniform(4.6, 5.6))
    shelf(b, -7.0, -7.4, 18, 2.4, 4.9, .7); shelf(b, -7.6, -1.4, 0, 1.7, 5.4, .8)
    shelf(b, 7.7, -13.2, -70, 2.2, 4.4, .4)
    for a in ((-3.3, -7.6, 160), (-3.9, -3.6, 200), (-3.0, -2.6, 170), (-4.0, -10.2, 35), (5.3, -7.4, -150), (4.2, -11.4, 20), (-3.6, -14.2, 80), (3.4, -16.4, -60), (-6.6, -4.4, 140)):
        chair(b, *a)
    for a in ((3.3, -8.8, 40, 1), (-2.9, -11.0, 110, -1), (2.3, -13.2, 10, 1), (6.9, -5.0, 60, -1), (-2.6, -5.1, -30, -1), (3.7, -14, 70, 1), (-6.4, -12.6, 20, 1)):
        chair(b, *a)
    for a in ((-6.6, -9.8, 82), (6.9, -10.6, 95), (-6.7, -16, 88), (6.8, -17.6, 92, 2.4), (-6.8, -5.6, 100, 1.5)):
        table(b, *a)
    table(b, 3.9, -9.9, 25, 2.0, .85, 24); table(b, -4.0, -12.4, -20, 1.9, .8, -22); table(b, 6.6, -5.9, 60, 2.0, .85, 21)
    for a in ((-3.5, -9.3, 75), (3.4, -12.7, 100), (-3.3, -16.6, 95), (3.7, -19.2, 85), (-3.6, -20.8, 88)):
        bench(b, *a)
    bench(b, 6.7, -4.3, 20, 2.0, 80); bench(b, -3.9, -6.3, 100, 1.9, -78)
    for x, y, h in ((-3.0, -1.75, 1.75), (2.95, -1.8, 1.55), (-2.5, -8.0, 1.7), (2.6, -10.6, 1.8), (-2.5, -13.4, 1.7), (2.5, -15.6, 1.7), (-2.5, -19, 1.7), (2.5, -20.6, 1.7), (-4.3, -1.7, 1.45)):
        candlestick(b, x, y, h)
    slab(b, 4.1, -3.7, .06, 1.9, 1.5, .1, D_PLAIN, tiltdeg=.4, rz=10)
    b.M = Matrix()
    for _ in range(95):  # gach vun, van vo hai ben
        s = R.choice((-1, 1))
        x, y = s * R.uniform(1.95, 8.6), -1.1 - R.random() ** 1.5 * 22
        k = R.uniform(.08, .34)
        mbox(b, tilt(x, y, -.02, R.gauss(0, 14), R.gauss(0, 14), R.uniform(0, 180)), 0, 0, 0, k * 1.6, k, k * .7, R.choice((D_PLAIN, D_STONE)), taper=.9)
    for _ in range(60):
        s = R.choice((-1, 1))
        x, y, L = s * R.uniform(2.4, 8.2), -1.3 - R.random() ** 1.3 * 20, R.uniform(.6, 2.6)
        rz = R.uniform(0, 180)
        if abs(x) - L / 2 * abs(math.cos(math.radians(rz))) > 1.35:
            plank(b, x, y, R.uniform(.03, .1), L, rz, R.gauss(0, 4), 0, R.uniform(.1, .24), .04, D_WOOD)
    for x, y, h in ((7.6, -2.0, 1.2), (6.4, -2.6, .6), (8.1, -7.2, .8), (-8.0, -13, .5), (-5.6, -1.9, .45)):
        rocks(b, x, y, 0, 1.8, 1.4, h, 5, D_STONE)
    b.finish("ChapelFurniture", "Chapel")
    f = B()
    figure(f, 4.35, -3.25, -35)
    o = f.finish("ChapelRobedFigure", "Chapel")
    import bmesh
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=.002)
    bm.to_mesh(o.data); bm.free()
    o.data.shade_smooth(); o.data.set_sharp_from_angle(angle=math.radians(62))

    p = B()
    for _ in range(60):
        x, y = R.choice((-1, 1)) * R.uniform(1.7, 7.5), -1.8 - R.random() * 17
        old = p.M
        p.M = tilt(x, y, .05, R.gauss(0, 4), R.gauss(0, 4), R.uniform(0, 360))
        p.face([(-.13, -.18, 0), (.13, -.18, 0), (.13, .18, 0), (-.13, .18, 0)], (0, 0, 1), D_PAPER)
        p.M = old
    p.finish("ChapelPapersFoliage", "Chapel")

    g = B()
    def turf(x, y, n, h):
        grass(g, x, y, 0, n, h, D_GRASS if R.random() < .75 else D_OLIVE, R.uniform(-.2, .3))
    def clump(x, y, n, h, z=0):  # bui co kho ram, xoe deu
        for _ in range(max(2, n // 14)):
            hh = h * PR.uniform(.75, 1.1)
            card(g, [Vector((x + PR.gauss(0, .10), y + PR.gauss(0, .05), z)) + Vector((0, PR.uniform(-.12, .02) * t, hh * t)) for t in (0, .5, 1)], Vector((1, PR.gauss(0, .35), 0)).normalized(), hh, "grass", PLANTDARK)
    for x, n, h in ((-1.18, 45, .78), (-.86, 60, .86), (-.55, 35, .66), (1.2, 45, .84), (.92, 40, .72), (.35, 14, .5)):  # chan canh cua
        clump(x, -.76, n, h, -.02)
    for _ in range(26):
        s = R.choice((-1, 1))
        turf(s * (1.0 + abs(R.gauss(0, .8))), -1.3 - abs(R.gauss(0, .5)), 11, R.uniform(.25, .42))
    for x, y, k in ((-2.35, -1.6, .75), (-3.0, -2.0, .9), (-3.75, -1.6, .85), (-4.4, -2.1, .7), (2.3, -1.65, .8), (3.05, -1.95, .75), (3.7, -1.5, .9), (4.5, -1.8, .7)):
        bush(g, x, y, 0, k, 70, (D_OCHRE, D_OCHRE, D_OCHRE, D_OLIVE))
    for _ in range(40):
        s = R.choice((-1, 1))
        turf(s * R.uniform(2.6, 8.5), R.uniform(-12, -1.4), 8, R.uniform(.25, .5))
    for x, y, s in ((-3.7, -1.7, .95), (-2.6, -1.8, .8), (-4.6, -2.0, .9), (2.4, -1.7, .85), (3.5, -1.6, .9), (4.4, -1.9, .95), (3.0, -2.3, .7), (5.6, -2.3, .9), (-5.6, -2.7, .8), (-1.95, -1.6, .75), (1.95, -1.55, .8), (-3.2, -2.5, .85), (3.9, -2.4, .75), (-4.1, -1.35, 1.0), (2.75, -1.35, .95), (6.4, -7.6, 1.0), (7.3, -8.4, 1.1), (5.9, -8.5, .9), (4.4, -8.3, .7), (-6.2, -8.4, .8)):
        fern(g, x, y, .0, s, D_OCHRE if R.random() < .8 else D_OLIVE)
    g.finish("ChapelInnerFoliage", "Chapel")

    w = B()
    for i, y in enumerate(POSTS[:5]):
        for s in (-1, 1):
            if (i + s) % 3:
                continue
            web(w, (s * 4.9, y, 7.6), (-s, 0, 0), (0, 0, -1), R.uniform(.9, 1.4))
            web(w, (s * 5.2, y + .3, 7.6), (0, 1, 0), (0, 0, -1), R.uniform(.8, 1.4))
    web(w, (-1.25, -1.0, 4.55), (1, 0, 0), (0, 0, -1), .4)
    w.finish("ChapelCobwebFoliage", "Chapel")

    v = B()
    x, y = 4.05, -3.95
    for a in (0, math.pi / 2):
        c, s = math.cos(a), math.sin(a)
        v.face([(x, y, .35), (x + .022 * c, y + .022 * s, .6), (x, y, 1.95), (x - .022 * c, y - .022 * s, .6)], (s, -c, .1), WISP)
        v.face([(x, y, .4), (x + .05 * c, y + .05 * s, .5), (x, y, .62), (x - .05 * c, y - .05 * s, .5)], (s, -c, .1), WISP)
    v.finish("ChapelWispFoliage", "Chapel")


def haze():
    """Khong khi xanh mo trong sanh: nang vung den dan theo khoang cach nhu anh 1."""
    q = B()
    q.box(0, -13.6, .0, 17.6, 24.6, 8.7, PLAIN)
    o = q.finish("FogVolumeRaysChapelHaze", "FX")
    m = bpy.data.materials.new("FogVolumeRaysChapelHaze")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, vol = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Density"].default_value = .004
    vol.inputs["Color"].default_value = (.35, .6, .62, 1)
    vol.inputs["Emission Color"].default_value = (.10, .34, .33, 1)
    vol.inputs["Emission Strength"].default_value = .0004
    nt.links.new(vol.outputs[0], out.inputs["Volume"])
    o.data.materials.clear()
    o.data.materials.append(m)
    o.display_type = "WIRE"


def lights():
    def L(*a, cut=12, blend=.9, size_y=None, **k):
        o = light(*a, **k)
        o.data.use_custom_distance, o.data.cutoff_distance = True, cut
        o.data.volume_factor = 0
        if o.data.type == "SPOT":
            o.data.spot_blend = blend
        if size_y:
            o.data.shape, o.data.size_y = "RECTANGLE", size_y
        return o
    teal, pale = (.42, .84, .86), (.66, .86, .80)
    L("ChapelMoonDoor", "SPOT", (-1.0, -8.2, 7.3), 2300, pale, .35, (.1, 0, 2.3), 80, cut=13)
    L("ChapelMoonSide", "SPOT", (2.6, -6.4, 6.6), 750, teal, .4, (5.7, -1.0, 1.4), 75, cut=11)
    L("ChapelNave", "SPOT", (0, -25, 7.5), 2000, teal, .6, (0, -11, 0), 110, cut=26)
    L("ChapelDoorFill", "POINT", (0, -4.7, 3.6), 60, (.74, .92, .82), .4, cut=6)
    for s in (-1, 1):  # chieu cheo de noi khuon canh cua, ca khi dong lan khi mo
        L("ChapelDoorLow", "POINT", (s * 1.0, -2.7, 1.45), 75 if s > 0 else 22, (.40, .84, .86), .4, cut=4.2, shadow=False)
    L("ChapelFill", "AREA", (0, -25.6, 4.5), 260, teal, 15, (0, 0, 4.0), cut=30, size_y=7, shadow=False)
    L("ChapelWispGlow", "POINT", (4.0, -4.1, .8), 26, (.6, .55, 1), .1, cut=4)


def build():
    shell(); annex(); annex_foot(); door(); interior(); dressing(); haze(); lights()
