import math; from buoc_di import song, buoc_bac
GHI = "Chay len cau thang tay khong, moi buoc ba bac, 3.2 m/giay ngang (lap, 2 buoc). File do may sinh, muon chinh thi sua don/tay_khong_chay_len_bac_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_chay_len_bac"
n = 18          # mot vong = 6 bac = 1.92 m ngang, len 1.20 m; chan trai dat len bac o khung 0, chan phai o khung 9
TRU = .32          # ban chan cham bac gan 6 khung, ca hai chan roi bac hon 3 khung
DUI = [(0, 77.9), (.056, 65.6), (.111, 52.8), (.167, 39.2), (.222, 26.6), (.278, 15), (.32, 1), (.365, -10), (.41, -12), (.48, -1), (.55, 23), (.63, 53), (.71, 75), (.79, 86), (.86, 88), (.93, 85.5)]
GOI = [(0, 89.2), (.056, 87.6), (.111, 82), (.167, 72), (.222, 59.7), (.278, 43.9), (.32, 19), (.365, 13), (.41, 25), (.48, 62), (.55, 96), (.63, 118), (.71, 125), (.79, 124), (.86, 114), (.93, 99)]
BAN = [(0, 11), (.06, 7), (.13, 7), (.2, 15), (.26, 34), (.32, 58), (.39, 82), (.47, 94), (.56, 88), (.66, 55), (.76, 18), (.85, -5), (.93, -2)]
THAN = dict(ten="TayKhong_ChayLenBac", n=n, the="khong", lap=True, pha=dict(trai_cham=(0, 1), phai_cham=(9, 10)),
    hong=[(f, (v[0], round(-1.92 * f / n - .03 + v[1], 5), 0)) for f, v in song(n, (-.012, .014, 3.3), (0, 0, 0, .008, 3))],
    pelvis=song(n, (10, 0, 0, 1, 4.5), (0, 3.5, 12), (3, -9, 17)), spine_01=song(n, (6.5, 0, 0, .8, 5), (0, -2, 12), (0, 6, 17)), spine_03=song(n, (4, 0, 0, .7, 5.3), (0, -1.5, 13), (-1.5, 8, 17.4)), spine_05=song(n, (1, 0, 0, .6, 5.6), (0, -.6, 14), (0, 7, 17.7)),
    neck_01=song(n, (-14.73, 0, 15.6, 1.13, 1.13), (0.04, 1.58, 16.65), (-0.4, 5.08, 8.85)), head=song(n, (-22.09, 0, 15.6, 1.7, 1.13), (0.06, 2.37, 16.65), (-0.6, 7.62, 8.85)), clavicle_l=song(n, (0,), (0, 0, 0, -1.5, 4), (0,)), clavicle_r=song(n, (0,), (0, 0, 0, 1.5, 4), (0,)),
    canh_l=song(n, (5, -43, 17.9), (24.5, 7, 18.5, 3.5, 5.9), (5, -16, 17.9, -4, 5.6), (104, -6, 17, 11, 6)), canh_r=song(n, (5, 41.5, 17.7), (21.5, -4, 16.5, 4.2, 5), (6, 15, 17.9, -4, 5), (101, 10, 16.5, 11, 5.2)), ban_l=song(n, (8,), (4, 3, 1), (4,)), ban_r=song(n, (8,), (4, -3, 1), (4,)), ngon_l=[(0, .62), (n, .62)], ngon_r=[(0, .62), (n, .62)])
HONG = lambda f: -.076 - .018 * math.cos(4 * math.pi * (f - 2.58) / n)          # so voi mat phang doc: hong thap nhat giua luc chan tru chiu luc, cao nhat giua luc ca hai chan roi bac
buoc_bac(THAN, DUI, GOI, BAN, TRU, so=3, ngang=dict(l=.075, r=-.075), yaw=dict(l=4, r=-4), nhac=.015, nhac_som=.72, hong_z=HONG)
