import math, numpy as np
from khung import *
np.set_printoptions(legacy="1.25")          # de file sinh ra ghi so thuong thay vi np.float64(...) (chan0 cua don noi tiep don dung chan_l / chan_r)
from don_danh import cong, DON, goc_the, the_o
from thiet_ke_don import xoay_chan, the_don, noi
GHI = "Danh ngay khi lan xong (noi tu LanNe khung 21): tu the ngoi xom bung len, chan trai lao toi .4 m, chem hat cheo tu duoi phai len tren trai. File do may sinh, muon chinh thi sua don/chem_lan_tk.py roi chay: python chay.py thiet_ke_don.py chem_lan"
n = 46; T = .7; F0 = 21
K0, C0, _ = the_don("LanNe", F0)          # tu the luc noi, goc toa do tai cho do
PR0 = tuple(float(x) for x in C0["r"][:2]); PR1 = xoay_chan("r", PR0, -55, -24); h0 = float(cong(DON["LanNe"]["chan_l"], F0)[2]); L0 = tuple(round(float(x), 4) for x in (C0["l"][0], C0["l"][1], h0, C0["l"][2]))
# 0-5 vung kiem ra sau ben phai khi chan trai con dang lao toi | 8 chan trai cham | 11 cham muc tieu | 11-18 theo da len cao ben trai | 18-46 thu ve
# pelvis x = 360 + cui (vi don lan da quay tron mot vong)
THAN = dict(ten="ChemLan", n=n, tien=T, dat=True, bat_dau=("LanNe", F0), pha=dict(lay_da=(0, 5), chem=(5, 12), theo=(12, 19), thu=(19, n)),
    hong=[(2.5, (-.01, -.17, -.425)), (5, (-.02, -.31, -.365)), (8, (-.01, -.47, -.215)), (11, (.0, -.59, -.09)), (14, (.005, -.645, -.045)), (18, (.005, -.67, -.03)), (24, (.0, -.69, -.03)), (32, (0, -.70, -.015)), (n, (0, -T, 0))],
    pelvis=[(3.5, (371, 0, -6)), (5, (371, 0, -7)), (9, (367, 2, 14)), (12, (363, 2, 28)), (16, (360, 1, 33)), (22, (360, 1, 27)), (36, (360, 0, 0)), (n, (360, 0, 0))],
    spine_01=[(4, (15, -2, -8)), (5.6, (15, -2, -8.5)), (10, (6, 1, 6)), (13.5, (-1, 1, 11)), (17, (-3, 0, 13)), (24, (-2, 0, 8)), (37, (0, 0, 0)), (n, (0, 0, 0))],
    spine_03=[(4.5, (13, -2, -11)), (6, (13, -2, -12)), (10.8, (4, 2, 7)), (14.5, (-3, 1, 13)), (18, (-5, 0, 15)), (25, (-3, 0, 9)), (38, (0, 0, 0)), (n, (0, 0, 0))],
    spine_05=[(5, (8, 0, -7)), (6.6, (8, 0, -8)), (11.6, (2, 0, 6)), (15.5, (-3, 0, 10)), (19, (-4, 0, 12)), (26, (-2, 0, 7)), (39, (0, 0, 0)), (n, (0, 0, 0))],
    clavicle_r=[(5, (0, 0, -10)), (7, (0, 0, -8)), (11, (0, 4, 12)), (16, (0, 16, 14)), (24, (0, 8, 8)), (37, (0, 0, 0)), (n, (0, 0, 0))], clavicle_l=[(0, (0, 0, 0)), (6, (0, 0, -4)), (13, (0, 0, 4)), (20, (0, 0, 4)), (36, (0, 0, 0)), (n, (0, 0, 0))],
    khuyu_l=[(6, (.8, .2, -.5)), (13, (.75, .3, -.8)), (24, (.75, .3, -.8)), (38, None), (n, None)],
    chan_l=[(0, L0), (2, (.30, L0[1] - .10, .062, 16)), (5, (.30, -.90, .055, 16)), (8, (.30, -.33 - T, 0, 16)), (n, (.30, -.33 - T, 0, 16))],
    chan_r=[(0, (*PR0, 0, -55)), (4, (*PR0, 0, -55)), (12, (*PR1, 0, -24)), (22, (*PR1, 0, -24)), (27, (-.35, (PR1[1] + .23 - T) / 2, .045, -42)), (32, (-.33, .23 - T, 0, -55)), (n, (-.33, .23 - T, 0, -55))],
    got_r=[(3, 0), (6, 14), (9, 34), (12, 46), (16, 50), (22, 48), (26, 32), (30, 12), (33, 0), (n, 0)], got_l=[(3, -14), (6, -18), (8, -14), (10.5, 0), (n, 0)])
NHIN = [(0, None), (5, (-3, 0)), (11, (2, 1)), (16, (6, 3)), (24, (5, 2)), (36, None), (n, None)]
# khien theo truc THE GIOI (co tay tinh tu vai trai, mat khien, dau tren khien): dang truoc ong chan trai luc con thap, mo sang trai lam doi trong khi chem, roi ve the thu
KH = [(2.6, (.20, -.34, -.04), (.60, -.80, 0), (-.15, -.1, 1)), (5, (.19, -.36, -.05), (.45, -.89, 0), (-.1, -.1, 1)), (8, (.25, -.28, -.12), (.62, -.78, 0), (-.1, -.05, 1)), (11, (.28, -.13, -.22), (.88, -.47, 0), (-.05, 0, 1)), (14, (.30, -.02, -.26), (.96, -.26, .05), (-.05, 0, 1)),
      (18, (.30, .0, -.26), (.96, -.25, .05), (-.05, 0, 1)), (24, (.28, -.06, -.26), (.90, -.43, 0), (-.1, 0, 1)), (31, (.17, -.23, -.21), (.58, -.81, 0), (-.2, -.06, 1))]
def _khien():
    Q = goc_the(); D = noi({k: v for k, v in THAN.items() if k not in ("khuyu_l",)}); ta, kh, e0 = [], [], V(*D["khien"][0][1])
    for f, t, m, u in KH:
        R = the_o(Q, D, f)[1]["spine_05"][0]; ta.append((f, tuple(round(float(x), 3) for x in R.T @ V(*t)))); m, u = V(*m), V(*u); M = R.T @ khung3(m, u) @ khung3(Q["khien"], Q["khien_u"]).T
        e = V(math.degrees(math.atan2(M[2, 1], M[2, 2])), math.degrees(math.asin(-M[2, 0])), math.degrees(math.atan2(M[1, 0], M[0, 0]))); e = e + 360 * (((e0 - e) / 360).round()); e0 = e; kh.append((f, tuple(round(float(x), 1) for x in e)))
    return ta + [(39, None), (n, None)], kh + [(39, (0, 0, 0)), (n, (0, 0, 0))]
THAN["tay_l"], THAN["khien"] = _khien()
MOC = [(5, "tay", V(-.55, -.18, .55), .05), (5, "luoi", V(-.74, .65, -.13), .12), (2.5, "tay", V(-.52, -.15, .52), .05), (2.5, "tocmui", 9.5, 2), (5, "tocmui", 3, 1.5), (8, "tocmui", 15, 2), (9, "tocmui", 22, 2), (10, "tocmui", 26.5, 2),
       (11, "mui", V(-.02, -2.10, 1.18), .05), (11, "tay", V(.04, -1.21, .94), .05), (11, "vmui", V(.72, -.10, .66), .12), (11, "tocmui", 26, 2.5), (13, "tocmui", 17, 2), (14, "tocmui", 12.5, 1.5), (15, "tocmui", 9.5, 1.5), (17, "tocmui", 6.5, 1.5), (19, "tocmui", 3.5, 1), (21, "tocmui", 2, 1), (23, "tocmui", 2, 1), (33, "luoi", V(.30, -.32, .90), .12),
       (18, "tay", V(.24, -.98, 1.49), .04), (18, "luoi", V(.44, .40, .80), .15), (18, "van", 34, 12), (22, "tay", V(.22, -.98, 1.48), .04), (22, "luoi", V(.40, .34, .85), .12), (22, "van", 24, 8), (30, "tay", V(-.12, -1.06, 1.23), .06), (38, "tay", V(-.28, -.97, 1.11), .03)]
DANG = [(0, 70), (6, 70), (10, 70), (14, 95), (20, 90), (28, 70), (38, 40), (n, 34)]
