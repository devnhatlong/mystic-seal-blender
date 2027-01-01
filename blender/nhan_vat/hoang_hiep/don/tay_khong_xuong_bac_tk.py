import math; from buoc_di import song, buoc_bac
GHI = "Di xuong cau thang tay khong, moi buoc mot bac (lap, 2 buoc): chan tru gap dan ha nguoi xuong, chan voi cham uc ban chan truoc roi moi ha got. File do may sinh, muon chinh thi sua don/tay_khong_xuong_bac_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_xuong_bac"
n = 30          # mot vong = 2 bac = 0.64 m ngang, ha 0.40 m; chan trai cham bac o khung 0, chan phai o khung 15
# bang goc chan giai nguoc tu duong hong (roi nhanh roi ham lai sau moi lan cham) va cho dat ban chan: goi gan duoi luc cham, chan tru gap toi 90 do luc chan kia cham
DUI = [(0, 19.4), (.05, 23.4), (.1, 19.5), (.15, 18.1), (.2, 15.7), (.25, 15.3), (.3, 16.8), (.35, 19.4), (.4, 25.1), (.45, 30.8), (.5, 35.3), (.55, 38), (.58, 39.8), (.614, 43.7), (.647, 47.8), (.685, 50.3), (.727, 49.6), (.769, 46.2), (.811, 41.4), (.853, 36.7), (.895, 32.7), (.937, 27.5), (.971, 21.7)]
GOI = [(0, 8.1), (.05, 22.5), (.1, 22.4), (.15, 24.9), (.2, 25), (.25, 28.7), (.3, 36), (.35, 45.3), (.4, 60.2), (.45, 74.7), (.5, 85.5), (.55, 93), (.58, 96.9), (.614, 100.6), (.647, 102), (.685, 98.6), (.727, 88.3), (.769, 71.9), (.811, 52.9), (.853, 38.2), (.895, 31.2), (.937, 23.4), (.971, 12)]
BAN = [(0, 24), (.04, 18), (.08, 7), (.13, 0), (.33, 0), (.41, 7), (.49, 23), (.54, 35), (.59, 46), (.64, 47), (.7, 35), (.77, 22), (.86, 18), (.94, 21)]
HZ = lambda f: -0.0638 - 0.0231 * math.cos(4 * math.pi * f / n) - 0.0159 * math.sin(4 * math.pi * f / n) + 0.0008 * math.cos(8 * math.pi * f / n) + 0.0025 * math.sin(8 * math.pi * f / n) + 0.0001 * math.cos(12 * math.pi * f / n) + 0.0029 * math.sin(12 * math.pi * f / n)
THAN = dict(ten="TayKhong_XuongBac", n=n, the="khong", lap=True, pha=dict(trai_cham=(0, 1), phai_cham=(15, 16)),
    hong=[(f, (v[0], round(-.64 * f / n + .01 + v[1], 5), 0)) for f, v in song(n, (-.012, .030, 8), (0, 0, 0, .008, 1))],
    # hong ben chan voi ha xuong theo chan, than giu thang, hoi nga sau
    pelvis=song(n, (-1, 0, 0, 1.0, 2.5), (0, 2.4, 25), (3, -4.5, .5)), spine_01=song(n, (-.8, 0, 0, .7, 3.5), (0, -1.6, 26), (0, 2, 1)), spine_03=song(n, (-1, 0, 0, .7, 4), (0, -1.6, 27), (-1.5, 3, 1.5)), spine_05=song(n, (-.5, 0, 0, .5, 4.5), (0, -.8, 27), (0, 2, 2)),
    neck_01=song(n, (7.52, 0.00, 28.8, 1.40, 11.0), (-0.05, 0.74, 28.5, 0.01, 3.5), (-0.40, 0.82, 17.9, 0.00, 10.8)), head=song(n, (11.28, 0.00, 28.8, 2.09, 11.0), (-0.08, 1.11, 28.5, 0.01, 3.5), (-0.60, 1.22, 17.9, 0.00, 10.8)),
    clavicle_l=song(n, (0,), (-1.5, 0, 0, 1.2, 3), (0,)), clavicle_r=song(n, (0,), (1.5, 0, 0, -1.2, 3), (0,)),
    # hai tay van danh nguoc chan nhung ngan hon di phang, nay ra ngoai va gap them 2 khung sau moi lan cham bac; tay trai danh dai hon, tay phai gap hon va dang hon mot chut
    canh_l=song(n, (-1, -13.5, 1.8), (20, -3, 16.8, 1.2, 7), (6, -5, 1, -2, 8), (39, 7, 20, 3, 4)), canh_r=song(n, (-1, 12, 1.2), (17.5, 2.2, 8, 1.6, 6.5), (5, 4, 1, -1.5, 8), (42, 6, 5.5, 3, 3.5)),
    ban_l=song(n, (20, -3, 4), (4, 3, 5, 2, 5.5), (0,)), ban_r=song(n, (18, 3, 4), (4, -3, 5, 2, 5), (0,)), ngon_l=[(0, .34), (n, .34)], ngon_r=[(0, .36), (n, .36)])
buoc_bac(THAN, DUI, GOI, BAN, .58, len_=-1, giua=.05, yaw=dict(l=9, r=-9), ngang=dict(l=.092, r=-.092), nhin=dict(l=(.12, -1, 0), r=(-.12, -1, 0)), hong_z=HZ)
