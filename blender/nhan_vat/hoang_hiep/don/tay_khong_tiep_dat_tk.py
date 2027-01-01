GHI = "Tiep dat nhe, tay khong: cham bang uc ban chan, nhun goi, dung len. File do may sinh, muon chinh thi sua don/tay_khong_tiep_dat_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_tiep_dat"
n = 26
PL = (.150, -.045, 0, 10); PR = (-.155, .050, 0, -20)
THAN = dict(ten="TayKhong_TiepDat", n=n, the="khong", pha=dict(cham=(0, 1), nhun=(1, 7), dung=(7, n)), bat_dau=("TayKhong_TrenKhong", 0), bot=12,
    hong=[(1.2, (0, -.014, -.072)), (3, (0, .002, -.158)), (5, (0, .010, -.196)), (6.6, (0, .010, -.191)), (11, (0, .006, -.098)), (17, (0, .002, -.018)), (22, (0, 0, .002)), (n, (0, 0, 0))],
    # nhun vua du: nguc cui ~38 do (ban tiep dat manh moi gap sau)
    pelvis=[(2, (9, 0, 1)), (5, (14, 0, 1)), (7, (14.5, 0, 1)), (12, (8, 0, 0)), (19, (1, 0, 0)), (n, (0, 0, 0))], spine_01=[(2.4, (6.5, 0, 0)), (5.5, (8, 0, 0)), (7.5, (8, 0, 0)), (13, (4, 0, 0)), (20, (-.5, 0, 0)), (n, (0, 0, 0))], spine_03=[(2.8, (7, 0, 0)), (6, (8.5, 0, -1)), (8, (8, 0, -1)), (14, (3, 0, 0)), (21, (-1, 0, 0)), (n, (0, 0, 0))], spine_05=[(3.2, (5, 0, 0)), (6.5, (5.5, 0, -1)), (8.5, (4.5, 0, -1)), (15, (1, 0, 0)), (22, (-1, 0, 0)), (n, (0, 0, 0))],
    # hai tay khac nhau: trai o phia truoc, gap hon; phai dang ra ngoai hoi lui sau, lun va ve tre 2..3 khung
    canh_l=[(1, (37, 44, 8, 49)), (5, (30, 34, 14, 51)), (8.5, (19, 26, 16, 46)), (13.5, (8, 20, 16, 34)), (20, (-2, 14, 14, 21)), (n, None)], canh_r=[(1.4, (6, 53, 8, 45)), (6.6, (-8, 46, 8, 31)), (10.8, (-11, 33, 11, 34)), (16, (-7, 20, 13, 27)), (22.5, (-6, 13, 12, 19)), (n, None)],
    ban_l=[(3, (40, -14, 2)), (7, (32, 6, 0)), (14, (20, 12, 0)), (n, None)], ban_r=[(4, (28, -20, 0)), (8.8, (22, 2, 0)), (17, (16, 12, 0)), (n, None)], ngon_l=[(4, .28), (12, .38), (n, None)], ngon_r=[(5, .16), (14, .30), (n, None)],
    chan_l=[(.9, PL), (n, PL)], chan_r=[(1.5, PR), (n, PR)], got_l=[(.9, 20), (3, 2), (4, 0), (n, 0)], got_r=[(1.5, 26), (3.6, 4), (4.6, 0), (n, 0)])
# hai ban chan o khung 0 dang con cach san vai cm: noi thang tu tu the roi, chan trai (thap hon) cham truoc
import don_danh as DD
E_ = DD.DON["TayKhong_TrenKhong"]
for s, cao in (("l", .004), ("r", .020)):          # voi ra tren khong roi moi dat xuong, khong quet san
    K = THAN["chan_" + s]; a = [float(x) for x in DD.cong(E_["chan_" + s], 0)]; b = K[0][1]; u = .72; THAN["chan_" + s] = [(0, tuple(a)), (round(K[0][0] * .55, 3), tuple(round(x * (1 - u) + y * u, 4) for x, y in zip(a, b))[:2] + (round(a[2] * (1 - u) + cao, 4), round(a[3] * (1 - u) + b[3] * u, 2)))] + K
NHIN = [(0, (1, -14)), (5, (1, -11)), (12, (0, -5)), (n, None)]
