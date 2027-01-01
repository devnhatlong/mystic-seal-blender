import math
from buoc_di import song, buoc_chan
GHI = "Chay vua tay khong 4.2 m/giay (lap, 2 buoc). File do may sinh, muon chinh thi sua don/tay_khong_chay_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_chay"
n = 22; DICH = (0, -3.08)          # chan trai cham dat o khung 0, chan phai o khung 11
DUI = [(0, 27.5), (.1, 17), (.2, -4), (.285, -23), (.35, -29), (.42, -28), (.5, -15), (.6, 12), (.7, 36), (.78, 46), (.86, 44), (.94, 33)]
GOI = [(0, 18), (.08, 31), (.15, 38), (.22, 31), (.285, 26), (.33, 30), (.40, 40), (.5, 68), (.6, 97), (.68, 102), (.76, 88), (.86, 48), (.94, 21)]
BAN = [(0, -5), (.05, 0), (.12, 0), (.20, 25), (.285, 69), (.37, 80), (.5, 104), (.6, 108), (.7, 78), (.8, 36), (.9, 5)]
THAN = dict(ten="TayKhong_Chay", n=n, the="khong", lap=True, dich=DICH, pha=dict(trai_cham=(0, 1), phai_cham=(11, 12)),
    hong=[(f, (v[0], round(DICH[1] * f / n - .04 + v[1], 5), 0)) for f, v in song(n, (-.012, .012, 4), (0, 0, 0, .012, 3))],
    pelvis=song(n, (5, 0, 0, 1.1, 3), (0, 3.5, 15), (3, -7, 21)), spine_01=song(n, (2, 0, 0, .7, 4), (0, -2.0, 15), (0, 5, 21)), spine_03=song(n, (2, 0, 0, .7, 4.5), (0, -1.5, 16), (-1.5, 7, 21.5)), spine_05=song(n, (1, 0, 0, .8, 5), (0, -.6, 17), (0, 6, 0)),
    neck_01=song(n, (-3, 0, 0, -.8, 5), (0,), (-1, -5, 0)), head=song(n, (-4.5, 0, 0, -1.1, 5), (0,), (0, -5.5, 0)), clavicle_l=song(n, (0,), (0, 0, 0, -1.5, 5), (0,)), clavicle_r=song(n, (0,), (0, 0, 0, 1.5, 5), (0,)),
    canh_l=song(n, (-12, -31, .5), (19.8, 5, .5, -2, 6), (5.6, -16, .5, -4.5, 6), (101, -4, 7.8)), canh_r=song(n, (-12, 30, .5), (19.8, -5, .5, -2, 6), (5.6, 16, .5, -4.5, 6), (102, 4, 7.8)), ban_l=song(n, (8,), (4, 3, 2), (4,)), ban_r=song(n, (8,), (4, -3, 2), (4,)), ngon_l=[(0, .62), (n, .62)], ngon_r=[(0, .62), (n, .62)])
HONG = lambda f: -.041 - .033 * math.cos(4 * math.pi * (f - 3.3) / n)          # hong thap nhat giua luc chan tru chiu luc, cao nhat giua luc ca hai chan roi dat
buoc_chan(THAN, DUI, GOI, BAN, .285, ngang=dict(l=.055, r=-.055), yaw=dict(l=4, r=-4), hong_z=HONG)
