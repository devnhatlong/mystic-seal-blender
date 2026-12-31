import math, don_danh as DD
GHI = "Di toi trong the thu (lap, 2 buoc): giu khien va kiem, nhun goi, don trong luong tung chan. File do may sinh, muon chinh thi sua don/di_toi_tk.py roi chay: python chay.py thiet_ke_don.py di_toi"
n = 34; DICH = (0, -1.05)          # mot vong = 2 buoc; doi n = doi nhip, doi DICH = doi do dai buoc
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
# nhip: chan phai nhac 2 -> cham 15, chan trai nhac 19 -> cham 32. Hai chan cung cham dat: 32..36 va 15..19
CL, GL = buoc_lap(19, 32, (.205, -.285), 8, .045, [(0, -13), (1.5, -7), (3.5, 0), (14, 0), (17, 8), (19.5, 22), (21.5, 34), (24, 24), (28, 2), (31, -11)])
CR, GR = buoc_lap(2, 15, (-.205, .305), -36, .045, [(0, -13), (1.5, -7), (3.5, 0), (13, 0), (16.5, 8), (19.5, 24), (21.5, 36), (24, 24), (28, 2), (31, -11)])
H = song((.004, .035, 9), (0,), (.027, 0, 0, .014, 9))          # hong dua sang chan tru: trai o ~9, phai o ~26; cao nhat khi mot chan tru
THAN = dict(ten="DiToi", n=n, dich=DICH, lap=True, pha=dict(buoc_phai=(2, 15), buoc_trai=(19, 32)),
    hong=[(f, (round(h[0], 4), round(DICH[1] * f / n + .007 * math.sin(4 * math.pi * (f - 1) / n), 4), round(h[2], 4))) for f, h in H],
    pelvis=song((1.5, 0, 0, .8, 2), (0, 2.7, 26), (-5, 5.5, 17)),
    spine_01=song((0,), (0, -1.5, 26), (-1, -3.1, 18)),
    spine_03=song((0, 0, 0, .8, 3), (0, -1.0, 27), (-1, -3.6, 19)),
    spine_05=song((0, 0, 0, .6, 4), (0, -.4, 28), (0, -2.0, 20)),
    neck_01=[(0, (0, 0, 3)), (n, (0, 0, 3))], head=[(0, (0, 0, 4)), (n, (0, 0, 4))],
    clavicle_r=song((0,), (0, 0, 0, 1.2, 4), (0,)), clavicle_l=song((0,), (0, 0, 0, -1.0, 4), (0,)),
    tay_r=lech("tay_r", (-.004, .006, 22), (-.024, .010, 22), (-.004, 0, 0, .009, 13)), khuyu_r=[(0, None), (n, None)],
    luoi=lech("luoi", (0, .03, 25), (0, .035, 24, .03, 6), (0,)),
    tay_l=lech("tay_l", (0, .005, 22), (0, -.008, 22), (-.004, 0, 0, .008, 13)), khuyu_l=[(0, None), (n, None)],
    khien=song((0, 0, 0, 1.6, 7), (0, 1.2, 28), (0, 1.5, 24)),
    chan_l=CL, chan_r=CR, got_l=GL, got_r=GR)
NHIN = [(0, None), (n, None)]
MOC = None
