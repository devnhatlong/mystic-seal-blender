import math; from buoc_di import song, buoc_chan
GHI = "Di bo tay khong 1.4 m/giay (lap, 2 buoc): got cham truoc, hong nhip, tay danh nguoc chan. File do may sinh, muon chinh thi sua don/tay_khong_di_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_di"
n = 32; DICH = (0, -1.50)          # mot vong = 2 buoc; chan trai cham dat o khung 0, chan phai o khung 16
DUI = [(0, 26.3), (.1, 22.3), (.2, 12), (.3, 2), (.4, -8), (.5, -15.5), (.56, -16.5), (.62, -11.5), (.7, 3), (.8, 20), (.88, 28.5), (.95, 28)]
GOI = [(0, 6), (.08, 15), (.15, 19), (.25, 13), (.4, 7), (.5, 13), (.62, 40), (.72, 62), (.8, 52), (.9, 20), (.96, 7)]
BAN = [(0, -19), (.05, -8), (.09, 0), (.28, 0), (.40, 7), (.5, 21), (.61, 63), (.7, 55), (.78, 28), (.88, -3), (.95, -18)]
THAN = dict(ten="TayKhong_Di", n=n, the="khong", lap=True, dich=DICH, pha=dict(trai_cham=(0, 1), phai_cham=(16, 17)),
    hong=[(f, (v[0], round(DICH[1] * f / n - .03 + v[1], 5), 0)) for f, v in song(n, (-.012, .020, 8), (0, 0, 0, .010, 4))],
    pelvis=song(n, (1.5, 0, 0, .8, 2), (0, 3.0, 24), (3, -5.0, 0)), spine_01=song(n, (1.5, 0, 0, .5, 3), (0, -1.6, 24), (0, 3.0, 0)), spine_03=song(n, (1, 0, 0, .5, 4), (0, -1.4, 25), (-1.5, 4.0, 1)), spine_05=song(n, (.5,), (0, -.6, 26), (0, 3.2, 1)),
    neck_01=song(n, (-1, 0, 0, -.6, 4), (0, .2, 26), (-1, -2.2, 1)), head=song(n, (-1, 0, 0, -.8, 5), (0, .3, 26), (0, -2.6, 1)), clavicle_l=song(n, (0,), (0, 0, 0, -.8, 7), (0,)), clavicle_r=song(n, (0,), (0, 0, 0, .8, 7), (0,)),
    # tay trai ra truoc nhat luc chan phai cham dat (khung 16), cham hon than 1 khung
    canh_l=song(n, (-5, -19, 1), (13.5, 0, 0, 2.5, 9.5), (11, -3, 1, -3, 9.5), (26, -10, 2.5)), canh_r=song(n, (-5, 19, 1), (13.5, 0, 0, 2.5, 9.5), (11, 3, 1, -3, 9.5), (26, 10, 2.5)), ban_l=song(n, (16, -4, 3), (6, 4, 4), (0,)), ban_r=song(n, (16, 4, 3), (6, -4, 4), (0,)), ngon_l=[(0, .38), (n, .38)], ngon_r=[(0, .38), (n, .38)])
buoc_chan(THAN, DUI, GOI, BAN, .585, nhac=.024, hong_z=lambda f: -.018 - .017 * math.cos(4 * math.pi * (f - 1) / n))          # hong thap nhat ngay sau khi got cham dat, cao nhat luc dung mot chan
