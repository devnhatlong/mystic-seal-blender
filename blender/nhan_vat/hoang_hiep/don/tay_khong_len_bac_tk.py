import math; from buoc_di import song, buoc_bac
GHI = "Di len cau thang tay khong, moi buoc mot bac (lap, 2 buoc): don trong luong len chan truoc roi duoi goi nang nguoi, got sau day. File do may sinh, muon chinh thi sua don/tay_khong_len_bac_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_len_bac"
n = 32          # mot vong = 2 bac = 0.64 m ngang, 0.40 m cao; chan trai dat len bac o khung 0, chan phai o khung 16
# bang goc chan giai nguoc tu duong hong (len deu, chan sau day tu khung 0, chan truoc nang tiep toi khung 10; hong len 0.2-0.55 m/giay, khong khung nao dung lai) va cho dat ban chan: goi 64 do luc dat, 17 do luc day, 95 do luc vung
DUI = [(0, 51.4), (.05, 48), (.1, 43.5), (.15, 37.9), (.2, 31.6), (.25, 25), (.3, 18.7), (.35, 14.1), (.4, 10.3), (.45, 7.7), (.5, 7.2), (.55, 9), (.585, 11.5), (.614, 15), (.643, 19.7), (.676, 26.5), (.71, 34.7), (.743, 42.9), (.776, 50.6), (.813, 57.5), (.855, 62), (.896, 62.1), (.938, 58.6), (.971, 54.6)]
GOI = [(0, 63.6), (.05, 62.9), (.1, 60.4), (.15, 55.8), (.2, 49.2), (.25, 40.9), (.3, 32), (.35, 25.3), (.4, 20.1), (.45, 17.3), (.5, 18.8), (.55, 22.9), (.585, 26.9), (.614, 36.5), (.643, 50.6), (.676, 68.6), (.71, 83.5), (.743, 92), (.776, 95.5), (.813, 94.9), (.855, 89.8), (.896, 82.2), (.938, 73.3), (.971, 67)]
BAN = [(0, 0), (.04, 0), (.28, 0), (.36, 3), (.42, 6.2), (.46, 9.9), (.5, 15.6), (.54, 25.4), (.57, 36.5), (.585, 44.5), (.63, 55), (.69, 46), (.77, 21), (.83, 3), (.9, -6), (.96, -2)]
HZ = lambda f: 0.0315 -0.0105 * math.cos(4 * math.pi * f / n) -0.0095 * math.sin(4 * math.pi * f / n)
THAN = dict(ten="TayKhong_LenBac", n=n, the="khong", lap=True, pha=dict(trai_cham=(0, 1), phai_cham=(16, 17)),
    hong=[(f, (v[0], round(-.64 * f / n - .03 + v[1], 5), 0)) for f, v in song(n, (-.012, .026, 9), (0, 0, 0, .014, 15.5))],
    # hong ben chan vung nhac len (nghieng ve chan tru), xoay theo chan buoc; nguc xoay nguoc lai
    pelvis=song(n, (5.8, 0, 0, 1.7, 2.5), (0, 2.6, 9), (3, -4, .5)), spine_01=song(n, (2, 0, 0, 1, 3.5), (0, -1.2, 10), (0, 2, 1)), spine_03=song(n, (1.2, 0, 0, .7, 4.5), (0, -1.6, 11), (-1.5, 3, 1.5)), spine_05=song(n, (0,), (0, -.6, 12), (0, 2.6, 2)),
    neck_01=song(n, (-0.19, 0.00, 12.7, 1.58, 11.6), (-0.02, 0.30, 12.0, 0.01, 3.6), (-0.40, 1.16, 18.0, 0.00, 11.1)), head=song(n, (-0.29, 0.00, 12.7, 2.37, 11.6), (-0.03, 0.46, 12.0, 0.01, 3.6), (-0.60, 1.74, 18.0, 0.00, 11.1)),
    clavicle_l=song(n, (0,), (0, 0, 0, -.8, 6), (0,)), clavicle_r=song(n, (0,), (0, 0, 0, .8, 6), (0,)),
    # tay danh nguoc chan, tre hon than 1-2 khung; khuyu gap nhieu hon luc di tren dat; trai va phai hoi khac nhau
    canh_l=song(n, (6, -15, 1.5), (20.5, 3.5, 27.5, 1.2, 11), (5.5, -6, 1, -2.5, 9.8), (49, 9, 22.5)), canh_r=song(n, (4.5, 13.5, 1), (21.5, 3.3, 11.3, 1.3, 11.3), (4, 6, 1, -2.5, 10.5), (49, 8.5, 8)),
    ban_l=song(n, (18, -4, 4), (7, 5, 5.5), (0,)), ban_r=song(n, (16, 4, 4), (7, -5, 5), (0,)), ngon_l=[(0, .40), (n, .40)], ngon_r=[(0, .42), (n, .42)])
buoc_bac(THAN, DUI, GOI, BAN, .585, giua=.09, ngang=dict(l=.094, r=-.094), nhin=dict(l=(.09, -1, 0), r=(-.09, -1, 0)), hong_z=HZ)
