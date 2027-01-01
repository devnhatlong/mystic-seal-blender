import math, numpy as np, don_danh as DD
from khung import GOC, V
from buoc_di import song, buoc_chan
GHI = "Di lui tay khong 1.1 m/giay khi dang khoa muc tieu (lap, 2 buoc): mui chan cham truoc roi ha got, mat nhin thang doi thu, tay thu san nhe. File do may sinh, muon chinh thi sua don/tay_khong_di_lui_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_di_lui"
n = 32; DICH = (0, 1.17)          # mot vong = 2 buoc lui; chan trai cham dat (phia sau) o khung 0, chan phai o khung 16
# di lui gan nhu di toi chieu nguoc: duoi dui ra sau, cham bang uc ban chan, than do qua, ban chan con lai phia truoc nhac mui len truoc roi got moi roi dat
DUI = [(0, -12.5), (.07, -14), (.14, -10.5), (.24, -2), (.34, 7), (.44, 16), (.54, 23.5), (.62, 29), (.68, 32), (.76, 27.5), (.84, 13), (.92, -3)]
GOI = [(0, 27), (.07, 24), (.15, 22), (.27, 21), (.40, 22), (.52, 20), (.62, 20), (.68, 31), (.76, 46), (.84, 52), (.92, 43)]
BAN = [(0, 27), (.05, 21), (.11, 10), (.17, 2), (.21, 0), (.46, 0), (.53, -3), (.58, -9), (.62, -14), (.68, -8), (.76, 5), (.85, 18), (.93, 28)]
THAN = dict(ten="TayKhong_DiLui", n=n, the="khong", lap=True, dich=DICH, pha=dict(trai_cham=(0, 1), phai_cham=(16, 17)),
    hong=[(f, (v[0], round(DICH[1] * f / n + .015 + v[1], 5), 0)) for f, v in song(n, (-.012, .027, 9), (0, 0, 0, .008, 5))],
    pelvis=song(n, (4, 0, 0, .8, 3), (0, 2.4, 25), (1, 4.0, 0)), spine_01=song(n, (2, 0, 0, .5, 4), (0, -1.5, 25), (0, -2.4, 1)), spine_03=song(n, (1.5, 0, 0, .5, 5), (0, -1.1, 26), (-1, -3.0, 2)), spine_05=song(n, (.5,), (0, -.4, 27), (0, -2.0, 3)),
    neck_01=song(n, (-3,), (0,), (0,)), head=song(n, (-3,), (0,), (0,)), clavicle_l=song(n, (0,), (0, 0, 0, -.8, 7), (0,)), clavicle_r=song(n, (0,), (0, 0, 0, .8, 7), (0,)),
    canh_l=song(n, (13, 5, 1.5), (17, 1, 9, 1, 6), (20, 2, 2), (46, 5, 4)), canh_r=song(n, (9, -6, 2), (18, -1, 9, 1, 7), (19, -2, 3), (43, -5, 5)),
    ban_l=song(n, (16, 3, 5), (4, 3, 6), (0,)), ban_r=song(n, (14, -3, 5), (4, -3, 6), (0,)), ngon_l=[(0, .42), (n, .42)], ngon_r=[(0, .45), (n, .45)])
buoc_chan(THAN, DUI, GOI, BAN, .62, nhac=.016, ngang=dict(l=.115, r=-.115), yaw=dict(l=9, r=-15), nhin=dict(l=(.13, -1, 0), r=(-.20, -1, 0)), hong_z=lambda f: -.030 + .012 * math.cos(4 * math.pi * (f - 11) / n))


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
