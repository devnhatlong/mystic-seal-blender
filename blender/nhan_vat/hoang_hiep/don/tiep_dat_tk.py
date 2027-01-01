import math
from khung import *
import don_danh as DD
GHI = "Tiep dat nhe, cam kiem va khien: cham bang uc ban chan, nhun goi, tay khien va kiem lun theo quan tinh roi ve the thu. File do may sinh, muon chinh thi sua don/tiep_dat_tk.py roi chay: python chay.py thiet_ke_don.py tiep_dat"
n = 26
PL = (.300, -.330, 0, 16); PR = (-.330, .230, 0, -55)


def kiem(canh, goc, van):
    """goc khop tay phai (dua, dang, xoay, khuyu), goc luoi voi cang tay, van cang tay (+ ngua) -> (co tay, huong khuyu, huong luoi) theo truc nguc"""
    c, k, u = canh_fk("r", canh); f = don(c - u * LU); e = don(-u + f * (u @ f)); g, v = math.radians(goc), math.radians(van); return [tuple(round(float(x), 5) for x in q) for q in (c, k, f * math.cos(g) + (e * math.cos(v) + cheo(f, e) * math.sin(v)) * math.sin(g))]


KL = [(f, [tuple(round(float(x), 5) for x in q) for q in canh_fk("l", v)[:2]]) for f, v in [(2, (24, 35, -7, 76)), (5.4, (22, 30, -9, 86)), (11, (12, 28, -13, 98)), (17, (3, 27, -16, 105))]]
THAN = dict(ten="TiepDat", n=n, pha=dict(cham=(0, 1), nhun=(1, 7), dung=(7, n)), bat_dau=("TrenKhong", 0), bot=12,
    hong=[(1.2, (0, -.014, .052)), (3, (0, .008, -.064)), (5, (.002, .020, -.124)), (6.5, (.002, .020, -.120)), (11, (0, .010, -.056)), (17, (0, .002, -.008)), (22, (0, 0, .003)), (n, (0, 0, 0))],
    pelvis=[(2, (6, 0, 0)), (5, (12, 0, -2)), (7, (12, 0, -2)), (12, (6, 0, -1)), (19, (.5, 0, 0)), (n, (0, 0, 0))], spine_01=[(2.4, (3, 0, 0)), (5.5, (8, 0, -2)), (7.5, (8, 0, -2)), (13, (4, 0, -1)), (20, (-.5, 0, 0)), (n, (0, 0, 0))], spine_03=[(2.8, (4, 0, 0)), (6, (8, 0, -2)), (8, (7.5, 0, -2)), (14, (3, 0, -1)), (21, (-1, 0, 0)), (n, (0, 0, 0))], spine_05=[(3.2, (3, 0, 0)), (6.5, (5, 0, -1)), (8.5, (4, 0, -1)), (15, (1, 0, 0)), (22, (-1, 0, 0)), (n, (0, 0, 0))],
    neck_01=[(4, (0, 0, 0)), (n, (0, 0, 0))], head=[(4, (0, 0, 0)), (n, (0, 0, 0))],
    tay_l=[(f, v[0]) for f, v in KL] + [(23, None), (n, None)], khuyu_l=[(f, v[1]) for f, v in KL] + [(23, None), (n, None)], khien=[(0, (0, 0, 0)), (1, (-6, 0, 0)), (5, (-31, 0, 2)), (8, (-29, 0, 2)), (17, (-4, 0, 0)), (n, (0, 0, 0))], khien_tay=[(4, .12), (8, 0.), (n, 0.)],
    chan_l=[(1.3, PL), (n, PL)], chan_r=[(.9, PR), (n, PR)], got_l=[(1.3, 20), (3.2, 2), (4, 0), (n, 0)], got_r=[(.9, 30), (3, 7), (4.4, 0), (n, 0)])
E_ = DD.DON["TrenKhong"]          # hai ban chan noi thang tu tu the roi
for s, cao in (("l", .030), ("r", .012)):          # voi ra tren khong roi moi dat xuong, khong quet san
    K = THAN["chan_" + s]; a = [float(x) for x in DD.cong(E_["chan_" + s], 0)]; b = K[0][1]; u = .72; THAN["chan_" + s] = [(0, tuple(a)), (round(K[0][0] * .55, 3), tuple(round(x * (1 - u) + y * u, 4) for x, y in zip(a, b))[:2] + (round(a[2] * (1 - u) + cao, 4), round(a[3] * (1 - u) + b[3] * u, 2)))] + K
NHIN = [(0, (1, -14)), (5, (2, -10)), (12, (2, -6)), (n, None)]
# tay kiem lun theo quan tinh luc cham dat, mui giu thap ben phai, roi gap khuyu dua kiem ve the thu
MOC = []
for f, c, g, v in [(2, (-1, 43, -13, 46), 37, 55), (5, (1, 35, -11, 64), 38, 50), (10, (8, 29, -7, 80), 40, 44), (16.5, (19, 23, 5, 97), 39, 32)]: k = kiem(c, g, v); MOC += [(f, "tayn", V(*k[0]), .03), (f, "luoin", V(*k[2]), .12)]
KHOP = dict(gap=[(0, -30, 30), (3, -20, 20), (22, -20, 20), (n, -30, 30)])
DANG = [(0, 60), (10, 50), (n, 40)]
