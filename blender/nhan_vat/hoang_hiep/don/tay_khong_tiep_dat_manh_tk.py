from khung import *
import don_danh as DD, thiet_ke_don as TK
GHI = "Tiep dat manh tu cao, tay khong: ngoi thup sau, tay trai chong san, tay phai dang giu thang bang, ghim mot nhip roi chong goi dung day, chan phai buoc thu ve. File do may sinh, muon chinh thi sua don/tay_khong_tiep_dat_manh_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_tiep_dat_manh"
n = 46
PL = (.150, -.045, 0, 10); PR = (-.155, .050, 0, -20); PS = (-.182, .178, 0, -27)          # PS: chan phai cham dat lui ra sau cho rong the, luc dung day moi buoc ve PR
# 0..1.3 hai ban chan cham | 1.3..7 ngoi thup, than gap tre hon hong, tay trai do xuong san (6) | 7..18 ghim: nay nhe roi lun lai, mat ngang len | 19..23 tay trai roi san dat len goi | 23..31 chong goi dung day | 29..35 chan phai thu ve | 46 dung im
THAN = dict(ten="TayKhong_TiepDatManh", n=n, the="khong", pha=dict(cham=(0, 1), nhun=(1, 8), ghim=(8, 18), dung=(18, n)), bat_dau=("TayKhong_TrenKhong", 0), bot=14,
    hong=[(1.2, (0, .0, -.085)), (2.6, (-.004, .030, -.240)), (4.2, (-.008, .058, -.400)), (6, (-.010, .074, -.478)), (8, (-.010, .076, -.500)), (12.8, (-.010, .070, -.493)), (18.4, (-.006, .064, -.497)), (23.4, (.012, .044, -.370)), (28.5, (.034, .020, -.165)), (33, (.030, .012, -.055)), (38, (.006, .002, -.008)), (42, (0, 0, .002)), (n, (0, 0, 0))],
    pelvis=[(1.6, (12, 0, 0)), (5.5, (26, 4, -7)), (8, (29, 5, -9)), (13, (28, 5, -9)), (18, (29, 5, -8)), (25, (27, 2, -3)), (33, (8, -1, 1)), (39, (0, 0, 0)), (n, (0, 0, 0))],
    spine_01=[(2, (7, 0, 0)), (6.3, (16, 3, -4)), (8.8, (17, 3, -4)), (13.5, (16, 3, -4)), (18.5, (16.5, 3, -4)), (26, (16, 1, -1)), (34, (4, 0, 0)), (40, (-.5, 0, 0)), (n, (0, 0, 0))],
    spine_03=[(2.4, (8, 0, 0)), (6.8, (18, 3, -6)), (9.4, (18.5, 3, -6)), (14, (17.3, 3, -6)), (19, (17.8, 3, -5)), (26.5, (15, 1, -1)), (35, (3, 0, 0)), (41, (-1, 0, 0)), (n, (0, 0, 0))],
    spine_05=[(2.8, (5, 0, 0)), (7.2, (11, 2, -5)), (10, (11, 2, -5)), (14.5, (9.5, 2, -5)), (19.5, (10, 2, -4)), (27, (9, 0, -1)), (36, (1, 0, 0)), (42, (-1, 0, 0)), (n, (0, 0, 0))],
    head=[(2, (0, 0, 0)), (7, (0, 7, 0)), (13, (0, 5, 0)), (19, (0, 3, 0)), (32, (0, 0, 0)), (n, (0, 0, 0))],
    chan_l=[(1.4, PL), (n, PL)], chan_r=[(.9, PS), (28.5, PS), (32, (-.172, .112, .045, -24)), (35.5, PR), (n, PR)],
    got_l=[(1.4, 24), (3, 6), (5, 9), (7.5, 15), (18, 14), (24, 3), (27, 0), (n, 0)], got_r=[(.9, 34), (2.6, 24), (4.4, 36), (7, 52), (12.5, 49), (18, 52), (24, 42), (28.5, 36), (31, 32), (34, 8), (35.5, -2), (37, 0), (n, 0)],
    goi_l=[(0, (.14, -1, 0)), (1.4, (.16, -1, .05)), (4.5, (.34, -1, .8)), (20, (.34, -1, .8)), (29, (.20, -1, .15)), (35, (.14, -1, 0)), (n, (.14, -1, 0))],
    # tay phai vang ra giu thang bang: tre lai phia tren luc cham dat, roi xuong, dang ra sau
    canh_r=[(2.4, (16, 60, 6, 38)), (7, (-12, 50, 8, 24)), (12, (-15, 60, 3, 34)), (18, (-14, 56, 5, 31)), (25, (0, 38, 12, 40)), (31, (4, 24, 14, 38)), (37.5, (-7, 14, 12, 20)), (43, None), (n, None)], ban_r=[(3, (36, -18, 0)), (7.5, (30, 4, 0)), (13, (34, -10, 0)), (19, (32, -8, 0)), (29, (20, 8, 0)), (38, (14, 10, 0)), (n, None)], ngon_r=[(4, .18), (13, .26), (28, .36), (n, None)],
    canh_l=[(2.2, (44, 38, 8, 42)), (5, (66, 26, 7, 36)), (8, (84, 26, 6, 46)), (19, (78, 24, 6, 46)), (28, (36, 20, 12, 36)), (36.5, (0, 15, 14, 25)), (43, None), (n, None)], ban_l=[(4, (20, -32, 0)), (20, (10, -30, 0)), (32, (24, -4, 0)), (38, (15, 8, 0)), (n, None)], ngon_l=[(4, .10), (18, .14), (21, .34), (24, .22), (29, .26), (34, .36), (n, None)])
E_ = DD.DON["TayKhong_TrenKhong"]          # hai ban chan noi thang tu tu the roi
for s, cao in (("l", .030), ("r", .012)):          # voi ra tren khong roi moi dat xuong, khong quet san
    K = THAN["chan_" + s]; a = [float(x) for x in DD.cong(E_["chan_" + s], 0)]; b = K[0][1]; u = .72; THAN["chan_" + s] = [(0, tuple(a)), (round(K[0][0] * .55, 3), tuple(round(x * (1 - u) + y * u, 4) for x, y in zip(a, b))[:2] + (round(a[2] * (1 - u) + cao, 4), round(a[3] * (1 - u) + b[3] * u, 2)))] + K

# --- tay trai: chong san bang dau ngon (6..19), roi dat len goi trai day nguoi len (23..31)
D0 = TK.noi({k: v for k, v in THAN.items() if k[:4] not in ("canh", "ban_", "ngon")}); Q = DD.goc_the("khong")
def dui(f, a, b):
    """co tay dat tren dui trai: cach khop goi a m ve phia hong, cach truc dui b m -> (diem, huong ban tay + huong long ban tay)"""
    G = DD.the_o(Q, D0, f)[1]; K = G["calf_l"][1]; t = don(G["thigh_l"][1] - K); m = V(0, 0, 1); m = don(m - t * (m @ t)); return K + t * a + m * b, (*(don(-t * .85 + V(-.50, 0, 0))), *(-m))
r4 = lambda v: tuple(round(float(x), 4) for x in v)
SAN = (.050, -.462, .155); TI = [(f, dui(f, a, .128)) for f, a in ((24, .09), (25.2, .105), (26.5, .13), (28, .165), (30, .23), (32, .29))]          # co tay khi chong san bang dau ngon; khi ti len dui ngay tren goi
def voi(f, gap):
    """co tay tren duong tu vai toi cho chong san luc than con dang xuong, khuyu gap `gap` do: tay khong duoi thang truoc khi cham"""
    a = DD.the_o(Q, D0, f)[1]["upperarm_l"][1]; d = V(*SAN) - a; l = math.sqrt(LU * LU + LF * LF + 2 * LU * LF * math.cos(math.radians(gap))); return tuple(round(float(x), 4) for x in a + d * min(1., l / np.linalg.norm(d)))
VOI = [(f, voi(f, g)) for f, g in ((3, 42), (4, 38), (5, 34), (6, 33), (7, 38))]
THAN["bam_l"] = [(0, 0.), (1.6, 0.), (5.2, 1.), (26.5, 1.), (34, 0.), (n, 0.)]
THAN["diem_l"] = VOI + [(7.8, SAN), (17.2, SAN), (21, r4(.5 * (V(*SAN) + TI[0][1][0]) + V(-.015, -.075, .045)))] + [(f, r4(v[0])) for f, v in TI] + [(n, r4(TI[-1][1][0] + V(0, .03, .12)))]
THAN["cui_l"] = [(6, (.60, .75, .0)), (19, (.60, .75, .0)), (23.5, (.75, .8, .2)), (31, (.6, .8, .0)), (n, (.6, .8, 0))]
THAN["long_l"] = [(6, (-.10, -.72, -.70, 0, .70, -.72)), (19, (-.10, -.72, -.70, 0, .70, -.72)), (21, (-.45, -.50, -.74, 0, .55, -.45))] + [(f, r4(v[1])) for f, v in TI] + [(n, r4(TI[-1][1][1]))]
NHIN = [(0, (1, -14)), (4, (1, -26)), (8.2, (1, -42)), (14, (1, -22)), (20, (1, -12)), (30, (1, -9)), (40, None), (n, None)]
