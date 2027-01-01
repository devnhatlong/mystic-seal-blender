import math
from khung import *
import don_danh as DD
from don_danh import cao_nhay
from buoc_di import chan_goc
GHI = "Nhay len cam kiem va khien (khong danh): nhun goi, bat len khung 8, khien ep truoc nguc trai, kiem giu thap ben phai, keo goi roi duoi chan cho tiep dat. Khung cuoi = khung 0 cua TrenKhong, TiepDat va TiepDatManh. File do may sinh, muon chinh thi sua don/nhay_len_tk.py roi chay: python chay.py thiet_ke_don.py nhay_len"
n = 38; BAT = 8          # khung roi dat, cung nhip voi TayKhong_NhayLen
PL = (.300, -.330, 0, 16); PR = (-.330, .230, 0, -55)


def kiem(canh, goc, van):
    """goc khop tay phai (dua, dang, xoay, khuyu), goc luoi voi cang tay, van cang tay (+ ngua) -> (co tay, huong khuyu, huong luoi) theo truc nguc"""
    c, k, u = canh_fk("r", canh); f = don(c - u * LU); e = don(-u + f * (u @ f)); g, v = math.radians(goc), math.radians(van); return [tuple(round(float(x), 5) for x in q) for q in (c, k, f * math.cos(g) + (e * math.cos(v) + cheo(f, e) * math.sin(v)) * math.sin(g))]


# tay khien: ha xuong luc nhun, hat len ep truoc nguc trai luc bat, mo dan ra khi roi
KL = [(f, [tuple(round(float(x), 5) for x in q) for q in canh_fk("l", v)[:2]]) for f, v in [(4.2, (6, 27, -10, 98)), (6.8, (8, 25, -6, 102)), (10.5, (11, 27, -2, 104)), (16, (13, 31, -4, 98)), (23, (18, 36, -6, 87)), (31, (22, 38, -7, 76))]]
THAN = dict(ten="NhayLen", n=n, pha=dict(lay_da=(0, BAT), bay=(BAT, n)), cao=cao_nhay(BAT, n, 4.9), ket_thuc=("TrenKhong", 0),
    hong=[(0, (0, 0, 0)), (2.6, (0, .018, -.085)), (4.5, (.002, .016, -.148)), (6.3, (0, -.008, -.048)), (BAT, (0, -.046, .112)), (11, (0, -.060, .185)), (16, (0, -.055, .200)), (23, (0, -.045, .175)), (30, (0, -.035, .145))],
    pelvis=[(0, (0, 0, 0)), (4.3, (14, 0, -2)), (BAT, (2, 0, 2)), (12, (-5, 0, 5)), (18, (1, 0, 4)), (26, (4, 0, 2))],
    spine_01=[(0, (0, 0, 0)), (4.6, (8, 0, -2)), (8.6, (-3, 0, 2)), (13, (-7, 0, 2)), (20, (1, 0, 1)), (28, (1, 0, 1))], spine_03=[(0, (0, 0, 0)), (4.8, (7, 0, -3)), (9, (-4, 0, 3)), (14, (-7, 0, 3)), (21, (1, 0, 1)), (29, (2, 0, 1))], spine_05=[(0, (0, 0, 0)), (5, (4, 0, -2)), (9.6, (-4, 0, 3)), (15, (-4, 0, 2)), (22, (1, 0, 1)), (30, (2, 0, 1))],
    neck_01=[(0, (0, 0, 0)), (n, (0, 0, 0))], head=[(0, (0, 0, 0)), (n, (0, 0, 0))],
    tay_l=[(0, None)] + [(f, v[0]) for f, v in KL], khuyu_l=[(0, None)] + [(f, v[1]) for f, v in KL], khien=[(0, (0, 0, 0)), (4.4, (-24, 0, 2)), (9.5, (-4, 0, -5)), (14, (2, 0, -7)), (23, (0, 0, 0)), (n, (0, 0, 0))], khien_tay=[(0, 0.), (12, 0.), (30, .75)])
A = lambda s, K: [(f, chan_goc(THAN, s, f, *g)) for f, *g in K]
# tung chan: (khung, dui, goi, ban chan, dang, mui chan): goi trai keo cao hon, chan phai de sau
L = A("l", [(10.2, 27, 25, 58, 14, 16), (13, 42, 60, 50, 11, 15), (17, 58, 88, 40, 7, 14), (21.5, 56, 84, 32, 7, 15), (26.5, 45, 60, 26, 11, 15), (32, 39, 38, 19, 13, 16)]); R = A("r", [(10, -11, 18, 66, 19, -52), (13, -3, 48, 70, 14, -46), (17, 11, 78, 70, 10, -43), (21.5, 16, 80, 60, 10, -42), (26.5, 13, 65, 46, 14, -45), (32, 10, 51, 37, 18, -49)])
THAN["chan_l"] = [(0, PL), (BAT, PL)] + [(f, v[0]) for f, v in L]; THAN["chan_r"] = [(0, PR), (BAT - .1, PR)] + [(f, v[0]) for f, v in R]
THAN["got_l"] = [(0, 0), (3, 2), (5, 12), (BAT, 54)] + [(f, v[1]) for f, v in L]; THAN["got_r"] = [(0, 0), (3, 4), (5, 20), (BAT - .1, 58)] + [(f, v[1]) for f, v in R]
E_ = DD.DON["TrenKhong"]          # cuoi: dung tu the chan cua vong roi
for s in "lr":
    for k in ("chan_", "got_"): v = DD.cong(E_[k + s], 0); THAN[k + s].append((n, tuple(float(x) for x in v) if k == "chan_" else float(v[0])))
NHIN = [(0, None), (4.4, (3, -7)), (10, (2, 5)), (19, (1, -5)), (n, (1, -14))]
# tay kiem: ha dan trong ca luc nhun va dap (khong quat xuong) | tre lai phia duoi luc nguoi bay len | noi dan ra ngoai khi roi | ve tu the roi
MOC = []
for f, c, g, v in [(8.6, (-3, 30, -14, 60), 38, 60), (11.5, (6, 36, -18, 46), 34, 64), (18, (8, 43, -19, 43), 35, 62), (24, (4, 50, -16, 42), 38, 59), (28.5, (0, 54, -13, 42), 41, 55)]: k = kiem(c, g, v); MOC += [(f, "tayn", V(*k[0]), .03), (f, "luoin", V(*k[2]), .12)]
k = kiem((-6, 27, -5, 88), 40, 46); k3 = kiem((-4, 26, -2, 108), 40, 44); MOC = [(3.5, "tayn", V(*k3[0]), .03), (3, "luoi", V(-.15, -.71, .69), .08), (6, "tayn", V(*k[0]), .03), (6, "luoi", V(-.52, -.78, .34), .08)] + MOC          # mui kiem ha deu tay theo huong the gioi, khong roi theo than luc cui
KHOP = dict(khuyu=[(0, 18, 126), (9, 30, 126), (n, 30, 126)], gap=[(0, -30, 30), (3, -20, 20), (30, -20, 20), (n, -30, 30)])
DANG = [(0, 45), (8, 55), (n, 62)]
