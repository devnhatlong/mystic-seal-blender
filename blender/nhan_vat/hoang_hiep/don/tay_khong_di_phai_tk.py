import math, numpy as np, don_danh as DD
from khung import GOC, V
from buoc_di import song
GHI = "Di ngang sang phai tay khong 1.1 m/giay khi dang khoa muc tieu (lap): chan phai mo ra, chan trai thu theo bat cheo nhe phia truoc mui chan phai, hong va mat huong ve doi thu. File do may sinh, muon chinh thi sua don/tay_khong_di_phai_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_di_phai"
n = 22; DICH = (-.80, 0)          # mot vong = mo chan + thu chan; chan trai cham dat o khung 0, chan phai o khung 11 (cung nhip voi di toi, di lui, di trai)


def buoc_ngang(s, dat, nhac, xy, yaw, cao, vong, got):
    """ban chan dung im tai xy tu khung `dat` toi `nhac`, roi vung toi xy + DICH, cham dat o khung dat + n. vong = vong ra truoc (-) / sau (+) luc hai chan qua nhau (m); got = [(khung tinh tu luc cham dat, do)]: + nhac got, - vech mui chan"""
    A, B = [], []; g = [(f + k * n, h) for k in (-1, 0, 1) for f, h in got]; w = n - (nhac - dat)
    for i in range(-2, 2 * n + 3):
        f = i / 2; k = math.floor((f - dat) / n); q = f - dat - k * n; u = max(0., (q - (nhac - dat)) / w); v = DD.muot(u ** .94) + k; h = math.sin(math.pi * u ** .9); f = int(f) if f == int(f) else f
        A.append((f, (round(xy[0] + DICH[0] * v, 4), round(xy[1] + DICH[1] * v + vong * h ** 2, 4), round(cao * h ** 1.3, 4), yaw))); B.append((f, round(float(DD.cong(g, q)[0]), 2)))
    return {"chan_" + s: A, "got_" + s: B}


# the goc dung chan phai o sau, nen di sang phai thi chan trai luot qua TRUOC mui chan phai (di trai thi nguoc lai). Chan phai (dan duong) buoc rong, cham gan phang; chan trai day bang uc ban chan, cham gan phang phia truoc
L = buoc_ngang("l", 0, 13.2, (-.036, -.128), 10, .026, -.025, [(0, 8), (1.8, 3), (3.6, 0), (8.3, 0), (10.8, 11), (13.2, 28), (15.3, 33), (18, 20), (20.4, 9)])
R = buoc_ngang("r", 11, 24.5, (-.768, .208), -21, .030, .01, [(0, 7), (1.6, 2), (3.2, 0), (9.3, 0), (12, 8), (13.5, 17), (15.3, 20), (18, 10), (20.5, 5)])
THAN = dict(ten="TayKhong_DiPhai", n=n, the="khong", lap=True, dich=DICH, pha=dict(mo_chan=(2, 11), thu_chan=(13, 22)),
    hong=[(f, (round(DICH[0] * f / n + v[0], 5), v[1], v[2])) for f, v in song(n, (-.008, -.010, 16), (.036, -.006, 21), (-.032, .013, 21.5, .004, 8))],
    pelvis=song(n, (3.5, 0, 0, .7, 1), (-.8, -2.8, 6), (-1.5, -5.5, 21.7)), spine_01=song(n, (1.5, 0, 0, .4, 2), (.1, 1.7, 6.6), (.8, 2.6, .3)), spine_03=song(n, (1.5, 0, 0, .4, 3), (0, 1.2, 7.6), (.3, 2.8, 1.2)), spine_05=song(n, (.5,), (0, .5, 8.6), (.3, 1.8, 2.2)),
    neck_01=song(n, (-3,), (0,), (0,)), head=song(n, (-3,), (0,), (0,)), clavicle_l=song(n, (0,), (0, 0, 0, -.8, 4.5), (0,)), clavicle_r=song(n, (0,), (0, 0, 0, .8, 4), (0,)),
    canh_l=song(n, (11, -6.5, 1.8, 1, 5), (18, 3, 14.5), (20, 3, 4), (44, 6, 16.5, 2, 5)), canh_r=song(n, (12, 6.5, 1.2, 1, 4), (19, 3.5, 13.5), (19, 3, 15), (45, 6, 4.5, 2, 4)),
    ban_l=song(n, (16, 3, 17), (4, 3, 19), (0,)), ban_r=song(n, (14, 3, 5), (4, 3, 7), (0,)), ngon_l=[(0, .42), (n, .42)], ngon_r=[(0, .45), (n, .45)],
    goi_l=[(0, (.21, -1, 0)), (n, (.21, -1, 0))], goi_r=[(0, (-.38, -1, 0)), (n, (-.38, -1, 0))], **L, **R)


def dau_nhin(D, yaw, ngua, theo=(.12, .25, .25)):
    """co va dau bu lai than: mat luon huong (yaw, ngua) do, chi con theo than mot phan nho `theo` (xoay, ngua, nghieng) cho khoi cung do"""
    Q = DD.goc_the("khong"); F = list(range(n)); C = {b: {f: np.array(DD.cong(D[b], f), float) for f in F} for b in ("neck_01", "head")}
    def huong(G, b="head"): R = G[b][0]; a = R @ V(0, -1, 0); return np.array([math.degrees(math.atan2(a[0], -a[1])), math.degrees(math.asin(a[2])), math.degrees(math.asin(-(R @ V(1, 0, 0))[2]))])
    N5 = {f: huong(DD.the_o(Q, D, f)[1], "spine_05") for f in F}; g = np.mean(list(N5.values()), 0)
    for f in F:
        t = np.array([yaw, ngua, 0.]) + np.array(theo) * (N5[f] - g)
        for _ in range(8):
            e = t - huong(DD.the_o(Q, {**D, **{b: [(f, C[b][f])] for b in C}}, f)[1])
            for b, w in (("neck_01", .4), ("head", .6)): C[b][f] += w * np.array([-e[1], e[2], e[0]])
    for b in C: D[b] = [(f, tuple(round(float(x), 3) for x in C[b][f % n])) for f in range(-1, n + 2)]


dau_nhin(THAN, 0, -2)
