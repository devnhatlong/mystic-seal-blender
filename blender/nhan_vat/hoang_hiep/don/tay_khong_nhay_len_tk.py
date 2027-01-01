import don_danh as DD
from don_danh import cao_nhay
from buoc_di import chan_goc
GHI = "Nhay len tay khong: nhun goi vung tay ra sau, bat len khung 8, keo goi, duoi chan cho tiep dat. Khung cuoi = khung 0 cua TayKhong_TrenKhong va TayKhong_TiepDat. File do may sinh, muon chinh thi sua don/tay_khong_nhay_len_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_nhay_len"
n = 38; BAT = 8          # khung roi dat. Trong Unreal luc nhay 500: bay 30.6 khung, vua het dong tac la cham dat
PL = (.150, -.045, 0, 10); PR = (-.155, .050, 0, -20)
THAN = dict(ten="TayKhong_NhayLen", n=n, the="khong", pha=dict(lay_da=(0, BAT), bay=(BAT, n)), cao=cao_nhay(BAT, n, 4.9), ket_thuc=("TayKhong_TrenKhong", 0),
    hong=[(0, (0, 0, 0)), (2.6, (0, .035, -.13)), (4.6, (0, .032, -.20)), (6.4, (0, .0, -.085)), (BAT, (0, -.045, .065)), (11, (0, -.06, .115)), (16, (0, -.055, .105)), (23, (0, -.045, .06)), (30, (0, -.03, .02))],
    pelvis=[(0, (0, 0, 0)), (4.4, (20, 0, 0)), (BAT, (5, 0, 0)), (12, (-4, 0, 4)), (18, (2, 0, 6)), (26, (6, 0, 4))],
    spine_01=[(0, (0, 0, 0)), (4.6, (11, 0, 0)), (8.6, (0, 0, 0)), (13, (-5, 0, -1)), (20, (4, 0, -2)), (28, (5, 0, -1))], spine_03=[(0, (0, 0, 0)), (4.8, (11, 0, 0)), (9, (-1, 0, 0)), (14, (-5, 0, -2)), (21, (4, 0, -2)), (29, (5, 0, -1))], spine_05=[(0, (0, 0, 0)), (5, (6, 0, 0)), (9.6, (-3, 0, 0)), (15, (-3, 0, -1)), (22, (3, 0, -1)), (30, (4, 0, 0))],
    # tay vung ra sau luc nhun, tay trai hat len truoc va cao hon (ngang cam), tay phai thap, mo hon va tre 1.5..2 khung; roi dang ra giu thang bang
    canh_l=[(0, None), (3.8, (-34, 21, 6, 21)), (6.9, (15, 20, 10, 38)), (10.2, (68, 17, 20, 47)), (14, (60, 29, 13, 48)), (20, (46, 41, 8, 50)), (28, (36, 42, 8, 47))],
    canh_r=[(0, None), (4.5, (-31, 25, 6, 24)), (8, (8, 27, 9, 34)), (11.6, (47, 31, 14, 42)), (15.8, (37, 45, 11, 42)), (21.8, (20, 54, 8, 41)), (29.5, (11, 52, 8, 42))],
    ban_l=[(0, None), (4.5, (10, 12, 0)), (9, (22, -4, 2)), (22, (40, -8, 0)), (30, (44, -4, 0))], ban_r=[(0, None), (5.5, (8, 14, 0)), (11, (14, 2, 0)), (24, (32, -12, 0)), (32, (34, -10, 0))],
    ngon_l=[(0, None), (4.5, .5), (11, .45), (22, .30), (30, .26)], ngon_r=[(0, None), (5.5, .46), (12.5, .36), (24, .20), (32, .18)])
A = lambda s, K: [(f, chan_goc(THAN, s, f, *g)) for f, *g in K]
# tung chan: (khung, dui, goi, ban chan, dang): goi trai keo cao hon, chan phai de sau
L = A("l", [(9.5, 8, 22, 62, 2), (12.5, 34, 60, 52, 3), (17, 55, 86, 42, 4), (21.5, 54, 84, 34, 4), (26.5, 40, 62, 26, 4), (32, 26, 40, 20, 4)]); R = A("r", [(9.5, -8, 16, 68, 2), (12.5, -6, 44, 72, 3), (17, 9, 74, 72, 4), (21.5, 16, 76, 60, 5), (26.5, 18, 59, 44, 6), (32, 14, 42, 32, 7)])
THAN["chan_l"] = [(0, PL), (BAT, PL)] + [(f, v[0]) for f, v in L]; THAN["chan_r"] = [(0, PR), (BAT - .5, PR)] + [(f, v[0]) for f, v in R]
THAN["got_l"] = [(0, 0), (3, 3), (5, 14), (BAT, 56)] + [(f, v[1]) for f, v in L]; THAN["got_r"] = [(0, 0), (3, 3), (5, 16), (BAT - .5, 58)] + [(f, v[1]) for f, v in R]
E_ = DD.DON["TayKhong_TrenKhong"]          # cuoi: dung tu the chan cua vong roi
for s in "lr":
    for k in ("chan_", "got_"): v = DD.cong(E_[k + s], 0); THAN[k + s].append((n, tuple(float(x) for x in v) if k == "chan_" else float(v[0])))
NHIN = [(0, None), (4.4, (1, -2)), (10, (1, 6)), (19, (1, -4)), (n, (1, -14))]
