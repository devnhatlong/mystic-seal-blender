from buoc_di import song, chan_goc
GHI = "Dang roi, tay khong (lap): dung khi bay lau hon mot cu nhay, vi du roi tu cho cao. File do may sinh, muon chinh thi sua don/tay_khong_tren_khong_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_tren_khong"
n = 30
THAN = dict(ten="TayKhong_TrenKhong", n=n, the="khong", lap=True, dich=(0, 0), roi=7., pha={},
    hong=song(n, (0,), (-.02, 0, 0), (-.005, .006, 8)), pelvis=song(n, (8, 1.2, 6), (0, 1.4, 12), (2, 1.5, 20)), spine_01=song(n, (5, 1.0, 10), (0, -.8, 14), (0,)), spine_03=song(n, (6, 1.2, 12), (0, -.6, 16), (0, -1.0, 20)), spine_05=song(n, (4, 1.0, 14), (0,), (0, -.8, 22)),
    neck_01=[(0, (-4.16, 0, -.26)), (n, (-4.16, 0, -.26))], head=[(0, (-6.24, 0, -.38)), (n, (-6.24, 0, -.38))],          # hai dau phai bang dung gia tri NHIN giai ra (-14 do), neu khong dau gat mot cai o cho noi vong
    canh_l=song(n, (33, 7, 4, 2, 3), (43, 6, 10, 2, 6), (8, 5, 8), (50, 7, 14)), canh_r=song(n, (10, 7, 19, 2, 5), (50, 6, 24, 2, 8), (8, 5, 22), (40, 7, 28)), ban_l=song(n, (44, 5, 10), (-4, 5, 14), (0,)), ban_r=song(n, (34, 5, 25), (-10, 5, 28), (0,)), ngon_l=song(n, (.26, .04, 10)), ngon_r=song(n, (.18, .04, 24)))          # tay trai dua ra truoc va gap hon, tay phai dang ra ngoai, tre hon: hai ben khong doi xung guong
F = [i for i in range(-2, n + 3)]; L = song(n, (24, 5, 10), (42, 7, 12), (14, 4, 14)); R = song(n, (16, 5, 25), (48, 7, 27), (26, 4, 29)); L, R = dict(L), dict(R)          # chan phai treo gan tren cho se cham dat, khong de lui han ra sau
for s, K, ra in (("l", L, 4), ("r", R, 7)): P = [(f, chan_goc(THAN, s, f % n, *K[f % n], ra)) for f in F]; THAN["chan_" + s] = [(f, v[0]) for f, v in P]; THAN["got_" + s] = [(f, round(v[1], 3)) for f, v in P]
NHIN = [(0, (1, -14)), (n, (1, -14))]
