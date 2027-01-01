import math
from khung import *
import don_danh as DD, thiet_ke_don as TK
GHI = "Tiep dat manh tu cao, cam kiem va khien: dap hai chan, goi gap sau, than gap xuong, cang tay khien ti len goi trai, kiem dang ra ben phai, ghim mot nhip roi day nguoi len the thu. File do may sinh, muon chinh thi sua don/tiep_dat_manh_tk.py roi chay: python chay.py thiet_ke_don.py tiep_dat_manh"
n = 46
PL = (.300, -.330, 0, 16); PR = (-.330, .230, 0, -55)
# 0..1.4 hai ban chan cham (phai truoc) | 1.4..7 nhun sau, than gap tre hon hong, tay roi xuong theo quan tinh | 7..18 ghim: nay nhe roi lun lai, ngang mat len | 18..30 day goi trai dung len, hong di truoc than | 28..46 khien va kiem ve the
THAN = dict(ten="TiepDatManh", n=n, pha=dict(cham=(0, 1), nhun=(1, 8), ghim=(8, 18), dung=(18, n)), bat_dau=("TrenKhong", 0), bot=14,
    hong=[(1.2, (0, -.018, .040)), (2.6, (.004, -.018, -.105)), (4.2, (.010, -.022, -.245)), (6, (.016, -.030, -.335)), (7.8, (.018, -.034, -.355)), (12.5, (.016, -.030, -.332)), (17.5, (.020, -.040, -.348)), (23, (.018, -.040, -.240)), (29, (.010, -.018, -.105)), (35, (.002, -.002, -.022)), (40, (0, 0, .003)), (n, (0, 0, 0))],
    pelvis=[(1.6, (4, 0, 0)), (5.5, (17, 1, -3)), (8, (21, 2, -4)), (13, (19, 2, -4)), (18, (21, 2, -4)), (25, (17, 1, -3)), (33, (5, 0, -1)), (39, (0, 0, 0)), (n, (0, 0, 0))],
    spine_01=[(2, (2, 0, 0)), (6.5, (13, 1, -2)), (8.8, (14, 1, -2)), (13.5, (10, 1, -2)), (18.5, (11.5, 1, -2)), (26, (11, 1, -2)), (34, (3, 0, 0)), (40, (-.5, 0, 0)), (n, (0, 0, 0))],
    spine_03=[(2.4, (3, 0, 0)), (7, (10.5, 1, -2)), (9.4, (11, 1, -2)), (14, (7, 1, -2)), (19, (8.5, 1, -2)), (26.5, (10, 1, -2)), (35, (2, 0, 0)), (41, (-1, 0, 0)), (n, (0, 0, 0))],
    spine_05=[(2.8, (2, 0, 0)), (7.5, (5.5, 0, -2)), (10, (5.5, 0, -2)), (14.5, (2, 0, -2)), (19.5, (3, 0, -2)), (27, (6, 0, -2)), (36, (1, 0, 0)), (42, (-1, 0, 0)), (n, (0, 0, 0))],
    neck_01=[(4, (0, 0, 0)), (n, (0, 0, 0))], head=[(2, (0, 0, 0)), (7, (0, 9, 0)), (20, (0, 8, 0)), (33, (0, 0, 0)), (n, (0, 0, 0))],
    chan_l=[(1.4, PL), (n, PL)], chan_r=[(.9, PR), (n, PR)], got_l=[(1.4, 22), (3, 3), (4, 0), (n, 0)], got_r=[(.9, 34), (2.6, 20), (4.4, 30), (7, 46), (12.5, 43), (18, 46), (25, 34), (31, 12), (35.5, 0), (n, 0)],
    goi_l=[(0, (.45, -1, 0)), (1.4, (.45, -1, .05)), (4.5, (.45, -1, .9)), (20, (.45, -1, .9)), (30, (.45, -1, .1)), (34, (.45, -1, 0)), (n, (.45, -1, 0))])          # dui nam ngang: huong goi phai ngua len de dui khong tu xoay quanh truc
E_ = DD.DON["TrenKhong"]          # hai ban chan noi thang tu tu the roi
for s, cao in (("l", .030), ("r", .012)):          # voi ra tren khong roi moi dat xuong, khong quet san
    K = THAN["chan_" + s]; a = [float(x) for x in DD.cong(E_["chan_" + s], 0)]; b = K[0][1]; u = .72; THAN["chan_" + s] = [(0, tuple(a)), (round(K[0][0] * .55, 3), tuple(round(x * (1 - u) + y * u, 4) for x, y in zip(a, b))[:2] + (round(a[2] * (1 - u) + cao, 4), round(a[3] * (1 - u) + b[3] * u, 2)))] + K

# --- tay khien: dat theo toa do san khi cang tay ti len goi trai, roi doi ve truc nguc
D0 = TK.noi(dict(THAN)); Q = DD.goc_the(); r5 = lambda v: tuple(round(float(x), 4) for x in v)
def nguoi(f): return DD.the_o(Q, D0, f)[1]
def ti_goi(f, d=(-.060, -.175, .095), e=(.60, .75, -.35)):          # cang tay nam doc tren dui, ngay goi: khuyu tha thap, khien duoc ca nguoi ti do
    """co tay trai cach khop goi trai d (m), khuyu huong e -> (tay_l, khuyu_l) theo truc nguc"""
    G = nguoi(f); R = G["spine_05"][0]; return r5(R.T @ (G["calf_l"][1] + V(*d) - G["upperarm_l"][1])), r5(R.T @ don(V(*e)))
def mat_khien(f, n_, u_):
    """mat khien huong n_, truc doc khien huong u_ (the gioi) -> ba goc `khien`"""
    M = nguoi(f)["spine_05"][0].T @ khung3(V(*n_), V(*u_)) @ khung3(Q["khien"], Q["khien_u"]).T; g = math.degrees; return r5((g(math.atan2(M[2, 1], M[2, 2])), g(math.asin(-M[2, 0])), g(math.atan2(M[1, 0], M[0, 0]))))
TI = {f: ti_goi(f) for f in (6, 8, 10, 12.5, 15, 17.5, 20, 22.5, 25)}; c0 = canh_fk("l", (20, 36, -8, 78)); c1 = canh_fk("l", (8, 27, -15, 102))
THAN["tay_l"] = [(2, r5(c0[0]))] + [(f, v[0]) for f, v in TI.items()] + [(33, r5(c1[0])), (41, None), (n, None)]; THAN["khuyu_l"] = [(2, r5(c0[1]))] + [(f, v[1]) for f, v in TI.items()] + [(33, r5(c1[1])), (41, None), (n, None)]
THAN["khien"] = [(0, (0, 0, 0))] + [(f, mat_khien(f, (.18, -1, .02), (-.14, .02, 1))) for f in (6, 8, 12.5, 17.5, 22.5, 26)] + [(33, (-9, 0, 0)), (41, (0, 0, 0)), (n, (0, 0, 0))]; THAN["khien_tay"] = [(5, .05), (7, 0.), (n, 0.)]
NHIN = [(0, (1, -14)), (4, (2, -21)), (8.4, (3, -29)), (14, (3, -18)), (20, (3, -10)), (30, (2, -7)), (40, None), (n, None)]


def kiem(canh, goc, van):
    """goc khop tay phai (dua, dang, xoay, khuyu), goc luoi voi cang tay, van cang tay (+ ngua) -> (co tay, huong khuyu, huong luoi) theo truc nguc"""
    c, k, u = canh_fk("r", canh); f = don(c - u * LU); e = don(-u + f * (u @ f)); g, v = math.radians(goc), math.radians(van); return [tuple(round(float(x), 5) for x in q) for q in (c, k, f * math.cos(g) + (e * math.cos(v) + cheo(f, e) * math.sin(v)) * math.sin(g))]


# tay kiem: roi xuong theo quan tinh, dang ra ben phai giu thang bang suot luc ghim, luc dung len moi gap khuyu dua ve the thu
MOC = []
for f, c, g, v in [(2.2, (0, 48, -13, 43), 37, 56), (35.5, (17, 24, 3, 96), 39, 34)]: k = kiem(c, g, v); MOC += [(f, "tayn", V(*k[0]), .03), (f, "luoin", V(*k[2]), .12)]
MOC += [(7, "tay", V(-.605, .01, .565), .02), (7, "luoi", V(-.86, -.40, -.33), .10), (12.5, "tay", V(-.615, -.005, .63), .02), (12.5, "luoi", V(-.88, -.43, -.20), .10), (18, "tay", V(-.605, .0, .605), .02), (18, "luoi", V(-.87, -.44, -.24), .10), (27, "tay", V(-.50, -.10, .80), .04), (27, "luoi", V(-.66, -.72, .10), .12)]
KHOP = dict(gap=[(0, -30, 30), (3, -22, 22), (42, -20, 20), (n, -30, 30)])
DANG = [(0, 60), (5, 90), (20, 90), (30, 60), (n, 40)]
