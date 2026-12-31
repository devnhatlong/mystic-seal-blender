import math, don_danh as DD
GHI = "Di lui trong the thu (lap, 2 buoc): mat va khien van huong ve dich, dat mui chan truoc roi ha got. File do may sinh, muon chinh thi sua don/di_lui_tk.py roi chay: python chay.py thiet_ke_don.py di_lui"
n = 32; DICH = (0, .92)          # mot vong = 2 buoc lui (.86 m/s)
Q = DD.goc_the()


def song(*truc):
    """kenh lap: moi truc = (goc, bien do 1 nhip/vong, khung dinh, bien do 2 nhip/vong, khung dinh)"""
    s = lambda f, g=0, a=0, p=0, b=0, q=0: g + a * math.cos(2 * math.pi * (f - p) / n) + b * math.cos(4 * math.pi * (f - q) / n)
    return [(f, tuple(round(s(f % n, *t), 5) for t in truc)) for f in range(-1, n + 2)]


def buoc_lap(nhac, dat, xy, yaw, cao, got):
    """ban chan lap: dung im tai xy tu khung `dat` (vong truoc) toi khung `nhac`, roi vung toi xy + DICH, cham dat o khung `dat`. got = [(khung tinh tu luc cham dat, do)]: + nhac got, - vech mui chan"""
    A, B = [], []; w = dat - nhac; g = [(f + k * n, h) for k in (-1, 0, 1) for f, h in got]
    for i in range(-2, 2 * n + 3):
        f = i / 2; k = math.floor((f - dat) / n) + 1; u = (f - (dat + k * n - w)) / w; u = min(1., max(0., u)); v = DD.muot(u) + k; h = cao * math.sin(math.pi * u ** .85) ** (1 + .4 * u) if 0 < u < 1 else 0.; f = int(f) if f == int(f) else f
        A.append((f, (round(xy[0] + DICH[0] * v, 4), round(xy[1] + DICH[1] * v, 4), round(h, 4), yaw))); B.append((f, round(float(DD.cong(g, (f - dat) % n)[0]), 2)))
    return A, B


lech = lambda k, *truc: [(f, tuple(round(float(a + b), 4) for a, b in zip(Q[k], v))) for f, v in song(*truc)]          # tay, luoi: lech so voi the thu, truc cua nguc
# nhip: chan trai (dang o truoc) nhac 2 -> cham 15 phia sau, chan phai nhac 18 -> cham 31. Buoc lui: cham bang uc ban chan (got con cao), ha got dan khi than do len; luc roi dat thi nhac mui truoc
CL, GL = buoc_lap(2, 15, (.200, -.275), 10, .045, [(0, 22), (1.8, 15), (4.5, 2), (6.5, 0), (15.5, 0), (18, -4), (19.5, -9), (22, -5), (25.5, 6), (29.5, 21)])
CR, GR = buoc_lap(18, 31, (-.200, .245), -40, .045, [(0, 22), (1.8, 15), (4.5, 2), (6.5, 0), (15.5, 0), (18, -4), (19.5, -9), (22, -5), (25.5, 6), (29.5, 21)])
H = song((.004, .034, 24), (0,), (.024, 0, 0, .013, 8))          # hong tren chan tru: phai o ~8, trai o ~24
THAN = dict(ten="DiLui", n=n, dich=DICH, lap=True, pha=dict(buoc_trai=(2, 15), buoc_phai=(18, 31)),
    hong=[(f, (round(h[0], 4), round(DICH[1] * f / n - .003 * math.sin(4 * math.pi * (f - 2) / n), 4), round(h[2], 4))) for f, h in H],
    pelvis=song((-1, 0, 0, .8, 1), (0, 2.6, 8), (-7, 5, 16)),
    spine_01=song((-1,), (0, -1.4, 8), (0, -2.8, 17)),
    spine_03=song((-1.5, 0, 0, .7, 2), (0, -1.0, 9), (0, -3.2, 18)),
    spine_05=song((0, 0, 0, .6, 3), (0, -.4, 10), (0, -2.0, 19)),
    neck_01=[(0, (0, 0, 3)), (n, (0, 0, 3))], head=[(0, (0, 0, 4)), (n, (0, 0, 4))],
    clavicle_r=song((0,), (0, 0, 0, 1.2, 4), (0,)), clavicle_l=song((0,), (0, 0, 0, -1.0, 4), (0,)),
    tay_r=lech("tay_r", (-.004, .006, 21), (-.020, .010, 21), (-.004, 0, 0, .009, 12)), khuyu_r=[(0, None), (n, None)],
    luoi=lech("luoi", (0, .03, 24), (0, .035, 23, .03, 6), (0,)),
    tay_l=lech("tay_l", (0, .005, 21), (-.008, -.010, 2), (-.002, 0, 0, .008, 12)), khuyu_l=[(0, None), (n, None)],
    khien=song((-2, 0, 0, 1.6, 6), (0, 1.2, 11), (2, 1.5, 22)),
    chan_l=CL, chan_r=CR, got_l=GL, got_r=GR)
NHIN = [(0, None), (n, None)]
MOC = None
