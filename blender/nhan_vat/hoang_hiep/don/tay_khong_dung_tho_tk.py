import math, don_danh as DD
from buoc_di import song
GHI = "Dung yen tay khong, tho nhe, don han trong luong sang tung chan roi nghi, dau nhin trai, nhin phai co luc dung (lap 6 giay). File do may sinh, muon chinh thi sua don/tay_khong_dung_tho_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_dung_tho"
n = 180
# song(n, (giua, bien do 1 nhip / vong, khung dinh, bien do 2 nhip / vong, khung dinh), ...): 2 nhip = nhip tho 3 giay, 1 nhip = troi cham


def tru(f, tre=0):
    """chan tru: +1 = dung han tren chan trai (khung 25..70), -1 = tren chan phai (115..160); doi chan trong khoang 1 giay quanh khung 4 va 94. tre = cham hon may khung"""
    return math.tanh(1.7 * math.sin(2 * math.pi * (f - 4 - tre) / n)) / math.tanh(1.7)


NHIN_QUANH = [(0, 0), (27, 0), (44, 13), (72, 11.5), (91, 0), (116, 0), (131, -8), (148, -7), (164, 0), (180, 0)]          # goc quay dau (do, trai +): nhin thang lau, liec trai roi dung, ve giua, liec phai ngan hon
nhin = lambda f, tre=0: float(DD.cong(NHIN_QUANH, (f - tre) % n)[0])
them = lambda K, g: [(f, tuple(round(a + b, 5) for a, b in zip(v, g(f)))) for f, v in K]          # cong them g(khung) vao kenh lap
# hong ben chan tru nhich cao, hong ben chan nghi ha xuong; long nguc nghieng nguoc lai, dau giu thang
THAN = dict(ten="TayKhong_DungTho", n=n, the="khong", lap=True, dich=(0, 0), pha={},
    hong=them(song(n, (-.004,), (0, .004, 70), (0, 0, 0, .0025, 30)), lambda f: (.024 * tru(f), 0, .001 * tru(f))),
    pelvis=them(song(n, (0, 0, 0, .3, 20), (0,), (0, .9, 30)), lambda f: (0, -2.8 * tru(f, 3), 0)), spine_01=them(song(n, (0, 0, 0, .4, 24), (0,), (0, .2, 30)), lambda f: (0, 2.3 * tru(f, 5), 0)),
    spine_03=them(song(n, (0, 0, 0, -.8, 26), (0,), (0, .3, 24)), lambda f: (0, 1.3 * tru(f, 7), 0)), spine_05=them(song(n, (0, 0, 0, -1.1, 29), (0,), (0, .4, 20)), lambda f: (0, 0, .10 * nhin(f, 4))),
    neck_01=them(song(n, (0, 0, 0, .7, 34), (0,), (0, -.7, 25)), lambda f: (0, -.5 * tru(f, 9), .33 * nhin(f, 2))), head=them(song(n, (0, 1.0, 110, .9, 37), (0, .7, 80), (0, -.7, 25)), lambda f: (0, -.4 * tru(f, 10), .57 * nhin(f))),
    clavicle_l=song(n, (0,), (0, 0, 0, -1.3, 30), (0,)), clavicle_r=song(n, (0,), (0, 0, 0, 1.3, 31), (0,)),
    # vai len theo nhip tho con canh tay van tha theo trong luc: kenh dau nguoc nhip nguc de ban tay khong dua ra truoc ra sau theo hoi tho
    canh_l=song(n, (0, 1.0, 60, -1.3, 31), (14, 0, 0, .8, 32), (14, 1.0, 50), (22, 1.2, 70, 1.0, 40)), canh_r=song(n, (-4, 1.0, 120, -1.3, 32), (13, 0, 0, .8, 33), (12, 1.0, 130), (20, 1.2, 140, 1.0, 41)),
    ban_l=song(n, (14, 1.5, 70), (6, 0, 0, 1.2, 46), (0,)), ban_r=song(n, (12, 1.5, 140), (6, 0, 0, 1.2, 47), (0,)), ngon_l=song(n, (.36, .03, 60, .015, 44)), ngon_r=song(n, (.38, .03, 130, .015, 46)))
