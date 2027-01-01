import math
from khung import *
from buoc_di import song, chan_goc
GHI = "Dang roi, tay cam kiem va khien (lap): dung khi bay lau hon mot cu nhay, vi du roi tu cho cao. File do may sinh, muon chinh thi sua don/tren_khong_tk.py roi chay: python chay.py thiet_ke_don.py tren_khong"
n = 30


def kiem(canh, goc, van):
    """goc khop tay phai (dua, dang, xoay, khuyu), goc luoi voi cang tay, van cang tay (+ ngua) -> (co tay, huong khuyu, huong luoi) theo truc nguc"""
    c, k, u = canh_fk("r", canh); f = don(c - u * LU); e = don(-u + f * (u @ f)); g, v = math.radians(goc), math.radians(van); return [tuple(round(float(x), 5) for x in q) for q in (c, k, f * math.cos(g) + (e * math.cos(v) + cheo(f, e) * math.sin(v)) * math.sin(g))]


# tay kiem dang ra ben phai, mui chuc nhe ra ngoai; tay khien mo nua chung giu thang bang: hai ben khong cung nhip
CR = song(n, (1, 6, 19, 2, 5), (47, 5, 24, 2, 8), (-14, 5, 22), (40, 7, 28), (37, 3, 2), (56, 5, 26)); CL = song(n, (24, 5, 4, 2, 3), (38, 5, 10, 2, 6), (-8, 4, 8), (76, 6, 14))
KR = [(f, kiem(v[:4], v[4], v[5])) for f, v in CR]; KL = [(f, canh_fk("l", v)) for f, v in CL]
THAN = dict(ten="TrenKhong", n=n, lap=True, dich=(0, 0), roi=7., pha={},
    hong=song(n, (0,), (-.02, 0, 0), (.130, .006, 8)), pelvis=song(n, (4, 1.2, 6), (0, 1.4, 12), (1, 1.5, 20)), spine_01=song(n, (1, 1.0, 10), (0, -.8, 14), (1,)), spine_03=song(n, (2, 1.2, 12), (0, -.6, 16), (1, -1.0, 20)), spine_05=song(n, (2, 1.0, 14), (0,), (1, -.8, 22)),
    neck_01=[(0, (1.21, 0, -2.29)), (n, (1.21, 0, -2.29))], head=[(0, (1.82, 0, -3.43)), (n, (1.82, 0, -3.43))],          # hai dau phai bang dung gia tri NHIN giai ra, neu khong dau gat mot cai o cho noi vong
    tay_r=[(f, v[0]) for f, v in KR], khuyu_r=[(f, v[1]) for f, v in KR], luoi=[(f, v[2]) for f, v in KR],
    tay_l=[(f, tuple(v[0])) for f, v in KL], khuyu_l=[(f, tuple(v[1])) for f, v in KL], khien_tay=[(0, .75), (n, .75)])
# chan trai truoc, chan phai sau, dang rong gan bang the chien dau de ban chan treo ngay tren cho se cham dat; hai chan dua lech nhip
F = [i for i in range(-2, n + 3)]; L = dict(song(n, (37, 5, 10), (40, 8, 12), (21, 4, 14))); R = dict(song(n, (7, 5, 25), (43, 8, 27), (33, 4, 29)))
for s, K, ra, yaw in (("l", L, 14, 16), ("r", R, 19, -50)): P = [(f, chan_goc(THAN, s, f % n, *K[f % n], ra, yaw)) for f in F]; THAN["chan_" + s] = [(f, v[0]) for f, v in P]; THAN["got_" + s] = [(f, round(v[1], 3)) for f, v in P]
NHIN = [(0, (1, -14)), (n, (1, -14))]
MOC = None
