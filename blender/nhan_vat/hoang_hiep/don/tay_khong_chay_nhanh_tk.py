import math, numpy as np, don_danh as DD
from khung import GOC, V, don, cheo, goc3
from buoc_di import song, buoc_chan
GHI = "Chay nuoc rut tay khong 6.5 m/giay (lap, 2 buoc): nguoi do ve truoc, goi nang cao, got co sat mong, tay danh manh. File do may sinh, muon chinh thi sua don/tay_khong_chay_nhanh_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_chay_nhanh"
n = 18; DICH = (0, -3.90); TRU = .235          # chan trai cham dat o khung 0, chan phai o khung 9; cham .14 s, bay .16 s
DUI = [(0, 31.5), (.1, 13), (.19, -14), (.235, -25.5), (.30, -32), (.41, -20), (.52, 14), (.62, 48), (.70, 66), (.78, 68), (.87, 55), (.94, 43)]
GOI = [(0, 21), (.07, 32), (.13, 36), (.19, 24), (.235, 15), (.33, 28), (.43, 83), (.53, 115), (.61, 116), (.69, 96), (.79, 56), (.88, 24), (.94, 17)]
BAN = [(0, 6), (.045, 3), (.10, 6), (.18, 30), (.235, 58), (.33, 86), (.43, 110), (.53, 108), (.62, 78), (.70, 38), (.78, 8), (.86, -4), (.94, 1)]
B = 16.3          # tay trai ra sau nhat giua luc bay, truoc khi chan trai cham dat; khuyu gap nhat luc tay o truoc mat, mo ra luc quat xuong ngang hong
THAN = dict(ten="TayKhong_ChayNhanh", n=n, the="khong", lap=True, dich=DICH, pha=dict(trai_cham=(0, 1), phai_cham=(9, 10)),
    hong=[(f, (v[0], round(DICH[1] * f / n - .05 + v[1], 5), 0)) for f, v in song(n, (-.012, .010, 3), (0, 0, 0, .010, 2.5))],
    pelvis=song(n, (7.5, 0, 0, 1.2, 2.5), (0, 3.5, 12), (3, -9, 15.3)), spine_01=song(n, (3, 0, 0, .6, 3.5), (0, -2.4, 12), (0, 7, 15.6)), spine_03=song(n, (2, 0, 0, .6, 4), (0, -2.0, 12.6), (-1.5, 9, 15.9)), spine_05=song(n, (.5, 0, 0, .5, 4.5), (0, -.8, 13.5), (0, 6, 16.2)),
    neck_01=song(n, (-5,), (0,), (-1,)), head=song(n, (-7,), (0,), (0,)), clavicle_l=song(n, (0,), (0, 0, 0, -1.5, 4), (0,)), clavicle_r=song(n, (0,), (0, 0, 0, 1.5, 4), (0,)),
    canh_l=song(n, (-4, -43, B), (18.3, 4.8, B, -3, B + 5.5), (5, -9, B + .4, -4.5, B + 5.5), (107, 5.5, B + 5.9, 6.4, B)), canh_r=song(n, (-4, 42, B), (19.3, -4.8, B, -3, B + 5.5), (6, 9, B + .4, -4.5, B + 5.5), (108, -5.5, B + 5.9, 6.4, B)),
    ban_l=song(n, (6,), (2, 5, B + 1.5), (4,)), ban_r=song(n, (6,), (2, -5, B + 1.5), (4,)), ngon_l=[(0, .70), (n, .70)], ngon_r=[(0, .70), (n, .70)])
# hong thap nhat giua luc chan tru chiu luc, cao nhat giua luc bay (bay .16 s = nhich len 3 cm)
buoc_chan(THAN, DUI, GOI, BAN, TRU, ngang=dict(l=.055, r=-.055), yaw=dict(l=3, r=-3), hong_z=lambda f: (lambda g: -.054 + .0235 * math.cos(g) + .003 * math.cos(2 * g))(4 * math.pi * (f - (TRU + .5) / 2 * n) / n))


def goi_vuong(D, ra):
    """huong goi = vuong goc voi duong hong - co chan trong mat phang doc: got co sat mong thi cang chan van khong lat"""
    Q = DD.goc_the("khong"); T = Q["T"]
    for s in "lr":
        K = []
        for i in range(-2, 2 * n + 3):
            f = i / 2; o = GOC["pelvis"] + V(*T["hong"]) + DD.cong(D["hong"], f); J = o + T["xoay"]["pelvis"] @ goc3(*DD.cong(D["pelvis"], f)) @ (GOC["thigh_" + s] - GOC["pelvis"]); g = don(cheo(DD.ban_chan(Q, D, s, f)[0] - J, V(1, 0, 0))) + V(ra if s == "l" else -ra, 0, 0); K.append((int(f) if f == int(f) else f, tuple(round(float(x), 4) for x in g)))
        D["goi_" + s] = K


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


goi_vuong(THAN, .05); dau_nhin(THAN, 0, -5)
