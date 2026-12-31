import math, don_danh as DD
GHI = "Buoc ngang sang trai trong the thu (lap): chan trai mo ra, don trong luong sang, chan phai thu theo, khong bat cheo. File do may sinh, muon chinh thi sua don/di_trai_tk.py roi chay: python chay.py thiet_ke_don.py di_trai"
n = 26; DICH = (0.70, 0)          # mot vong = mot lan mo chan roi thu chan (.81 m/s); buoc rong hon .72 m thi hai chan phai xoac qua tam voi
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
# nhip: chan trai mo ra 2 -> 12, chan phai thu theo 15 -> 25
CL, GL = buoc_lap(2, 12, (.134, -.275), 14, .045, [(0, -7), (1.5, -3), (3, 0), (12.5, 0), (15.5, 7), (17.2, 14), (19.3, 8), (21.5, 0), (24.5, -7)])
CR, GR = buoc_lap(15, 25, (-.133, .190), -48, .035, [(0, 8), (1.6, 3), (3.3, 0), (8.5, 0), (12.3, 7), (14.6, 18), (16.4, 25), (18.5, 17), (22, 8), (24.6, 9)])
H = song((.004, -.056, 7), (0, .006, 16), (.006, .014, 0, .003, 7))          # hong giu tren chan phai luc chan trai mo ra, roi do sang chan trai
THAN = dict(ten="DiTrai", n=n, dich=DICH, lap=True, pha=dict(mo_chan=(2, 12), thu_chan=(15, 25)),
    hong=[(f, (round(DICH[0] * f / n + h[0], 4), round(h[1], 4), round(h[2], 4))) for f, h in H],
    pelvis=song((1.5,), (0, 2.2, 4.6), (-2, 2.5, 10.7)),
    spine_01=song((0,), (.6, -1, 5.4), (0, -1.2, 11.5)),
    spine_03=song((0, .6, 1.5), (.4, -1, 6.9), (0, -1.6, 13)),
    spine_05=song((0, .5, 3.1), (0, -.6, 8.4), (0, -1, 14.5)),
    neck_01=[(0, (0, 0, 3)), (n, (0, 0, 3))], head=[(0, (0, 0, 4)), (n, (0, 0, 4))],
    clavicle_r=song((0,), (0, .8, 1.5, .8, 3.1), (0,)), clavicle_l=song((0,), (0, -.7, 1.5, -.7, 3.1), (0,)),
    tay_r=lech("tay_r", (-.022, -.008, 15.3), (-.034, .006, 18.4), (-.018, .006, 2.3, .006, 3.1)), khuyu_r=[(0, None), (n, None)],
    luoi=lech("luoi", (0, -.05, 16.1), (0, .025, 4.6, .02, 6.1), (0,)),
    tay_l=lech("tay_l", (0, -.006, 15.3), (-.022, -.006, 18.4), (0, .006, 2.3, .005, 3.1)), khuyu_l=[(0, None), (n, None)],
    khien=song((-4, 1.2, 4.6, .8, 6.1), (0, -2, 16.1), (0, 1, 18.4)),
    chan_l=CL, chan_r=CR, got_l=GL, got_r=GR)
NHIN = [(0, None), (n, None)]
MOC = None
