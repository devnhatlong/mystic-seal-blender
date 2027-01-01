import math, os, runpy
from khung import *
NN = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tay_khong_ngoi_nghi_tk.py")); NG = NN["NG"]; E_ = NN["THAN"]; DD = NN["DD"]
GHI = "Dung day tu the ngoi: thu chan trai duoi hong, doi ban tay trai ve canh hong, cui ra truoc, tay trai day san cung hai chan de mong roi san, day goi dung len, buoc chan trai ve the dung. Khung dau = khung 0 cua TayKhong_NgoiNghi. File do may sinh, muon chinh thi sua don/tay_khong_dung_day_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_dung_day"
n = 64; T = .305          # tien .305 m (bang doan da lui khi ngoi xuong): ban chan phai dung yen suot
L1 = (.150, -.045 - T, 0, 10); R0 = (-.155, .050 - T, 0, -20); PR = (R0[0], R0[1], .082); LS = (.120, -.112, 0, 22)          # LS: cho uc ban chan trai khi con ngoi xom
G0, TAY0 = NN["the_goc_ngoi"](); mu = lambda f, a, b: DD.muot((f - a) / (b - a)); dau = lambda k: tuple(round(float(x), 5) for x in DD.cong(E_[k], 0))
C1 = (.450, .070, .093); H1 = (.90, .26, -.34, -.327, -.094, -.94); C2 = (.452, .075, .138); H2 = (.85, .10, -.52, -.516, -.061, -.855)          # cho chong tay trai khi day len (giong NgoiXuong): canh hong, ngay sau chan trai
# 0..4 nhom nguoi, tay trai day than len | 3..12 thu chan trai, dat uc ban chan mot lan | 4..11 tay trai doi ve canh hong | 13 mong roi san, tay trai va hai chan cung day | 19 tay trai duoi het, got ban tay roi san truoc | 20..40 dung len, tay phai day goi | 35..45 buoc chan trai ve cho | ..64 lay lai the
THAN = dict(ten="TayKhong_DungDay", n=n, the="khong", dich=(0, -T), dat=True, bat_dau=("TayKhong_NgoiNghi", 0), bot=16, pha=dict(nhom=(0, 13), day=(13, 40), dung=(40, n)),
    hong=[(0, NG["hong"]), (4, (.010, .244, -.821)), (9, (.012, .216, -.822)), (12.5, (.018, .160, -.803)), (15.5, (.024, .078, -.730)), (19, (.018, -.005, -.650)), (23, (.000, -.070, -.560)), (29, (-.034, -.155, -.375)), (35, (-.046, -.222, -.205)), (41, (-.034, -.272, -.085)), (47, (-.010, -.300, -.020)), (54, (0, -T, .002)), (n, (0, -T, 0))],
    pelvis=[(4, (-15, 5, -4)), (9, (-3, 7, 2)), (13, (10, 8, 7)), (18, (20, 7, 8)), (23, (21, 3, 4)), (30, (19, -1, 1)), (41, (9, -1, 0)), (51, (-1, 0, 0)), (58, (0, 0, 0)), (n, (0, 0, 0))],
    spine_01=[(4, (10.5, 5, 0)), (10, (13, 6, 2)), (14, (12, 7, 4)), (19, (13, 6, 4)), (24, (11, 2, 2)), (32, (8, 0, 0)), (43, (3, 0, 0)), (53, (-1, 0, 0)), (n, (0, 0, 0))],
    spine_03=[(4.5, (12, 6, -1)), (10.5, (14, 7, 2)), (14.5, (13, 8, 5)), (19.5, (14, 7, 6)), (25, (12, 2, 3)), (33, (8, 0, 0)), (44, (3.5, 0, 0)), (54, (-1.5, 0, 0)), (n, (0, 0, 0))],
    spine_05=[(5, (11, 3, -2)), (11, (12, 4, 1)), (15, (10, 5, 4)), (20, (11, 4, 6)), (26, (9, 1, 3)), (34, (4, 0, 0)), (45, (2, 0, 0)), (55, (-1.5, 0, 0)), (n, (0, 0, 0))],
    neck_01=[(0, dau("neck_01")), (n, (0, 0, 0))], head=[(0, dau("head")), (n, (0, 0, 0))], clavicle_l=[(5, (0, 0, 0)), (n, (0, 0, 0))], clavicle_r=[(8, (0, 0, 0)), (n, (0, 0, 0))],
    chan_r=[(0, R0), (n, R0)], got_r=[(0, 0), (n, 0)], chan_h_r=[(0, (0, 0, -.8, 0)), (n, (0, 0, -.8, 0))],
    canh_l=[(0, (-4, 38, 6, 24)), (18, (-4, 38, 6, 30)), (23, (10, 30, 10, 36)), (28, (24, 26, 14, 40)), (36, (24, 20, 16, 38)), (46, (4, 15, 14, 25)), (56, (-2, 13.5, 14, 20)), (n, None)], ban_l=[(4, NG["ban_l"]), (18, NG["ban_l"]), (24, (-20, -20, 0)), (31, (20, 0, 0)), (40, (18, 12, 0)), (54, None), (n, None)],
    ngon_l=[(3, NG["ngon_l"]), (5.5, -.50), (8, -.10), (10, -.35), (12, -.55), (15.5, NG["ngon_l"]), (18.5, NG["ngon_l"]), (21, -.35), (26, .15), (32, .40), (n, None)],
    bam_l=[(0, 1), (17.5, 1), (23, 0), (n, 0)],
    diem_l=[(0, NG["tay_l"]), (3, NG["tay_l"]), (5, (.472, .350, .120)), (7.5, (.466, .250, .180)), (9.5, (.457, .140, .175)), (11.5, C2), (15.5, C1), (17.5, C1), (19.5, (.450, .050, .165)), (23, (.430, -.060, .400)), (n, (.430, -.060, .400))],
    long_l=[(0, NG["long_l"]), (3, NG["long_l"]), (5.5, (.652, .608, -.454, -.332, -.31, -.891)), (7.5, (.57, .36, -.738, -.624, -.394, -.674)), (9.5, (.66, .20, -.724, -.693, -.210, -.690)), (11.5, H2), (15.5, H1), (17, H1), (19.5, (.70, .22, -.68, -.65, -.205, -.735)), (25, (.60, .30, -.75, -.30, -.50, -.60)), (n, (.60, .30, -.75, -.30, -.50, -.60))],
    cui_l=[(0, NG["cui_l"]), (4, NG["cui_l"]), (11, (-.35, 1, .1)), (17, (-.35, 1, .1)), (22, (.1, 1, .1)), (30, (.2, .95, .1)), (n, (.2, .95, .1))],
    canh_r=[(0, (34, 18, 16, 48)), (32, (34, 18, 16, 48)), (40, (20, 17, 14, 38)), (50, (0, 14, 12, 22)), (57, (-5, 12.5, 12, 18)), (n, None)], ban_r=[(32, (34, -24, -4)), (42, (18, 10, 0)), (54, None), (n, None)], ngon_r=[(0, NG["ngon_r"]), (14, .34), (32, .34), (44, .42), (n, None)],
    bam_r=[(0, 1), (30.5, 1), (39, 0), (n, 0)])
GR = [(0, dau("goi_r")), (12, (-.24, -.5, .9)), (18, (-.28, -.8, .8)), (25, (-.27, -1, .4)), (34, (-.24, -1, .05)), (46, (-.22, -1, 0)), (n, (-.22, -1, 0))]; THAN["goi_r"] = [(f, NN["goi_vuong"](THAN, "r", f, PR, DD.cong(GR, f)) if f else dau("goi_r")) for f in range(0, 45, 2)] + [(54, (-.22, -1, 0)), (n, (-.22, -1, 0))]
# ---------------- tay phai: cang tay gac tren goi den khi mong roi san, TG0..TG1 rut ve cho ban tay up len goi roi day
TR = TAY0["r"]; kg = lambda f: NN["khop_chan"](THAN, "r", f, PR, DD.cong(THAN["goi_r"], f))[2]; GAC = V(*TR[0]) - kg(0); K1 = []; TG0, TG1 = 19, 29
for f in range(0, 45, 2): p, h = NN["tren_dui"](THAN, "r", f, PR, cheo_=.28); q = kg(f) + GAC; u = 1 - mu(f, TG0, TG1); K1.append((f, tuple(p * (1 - u) + q * u + V(0, 0, .03 * math.sin(math.pi * u))), tuple(h * (1 - u) + V(*TR[1]) * u + V(.45, .15, -.1, 0, 0, 0) * math.sin(math.pi * u))))
THAN["diem_r"] = [(f, p) for f, p, _ in K1]; THAN["long_r"] = [(f, v) for f, _, v in K1]; THAN["cui_r"] = [(0, dau("cui_r")), (4, NG["cui_r"]), (13, (-.68, -.45, -.60)), (23, (-.68, -.35, -.60)), (30, (-.75, .45, -.45)), (n, (-.75, .45, -.45))]
# ---------------- chan trai: 0..FB tu nam nghieng lan len uc ban chan (khoa day 1/4 khung), dat xuong mot lan o khung 12.5, sau do ban chan thuong
FB = 14; q_ = lambda f: f / 4 if f % 4 else f // 4; F = [q_(i) for i in range(1, 4 * FB + 1)]; HS = 44; bt = NN["truc_ban"]("l", HS, LS[3]); CQ = tuple(float(x) for x in V(LS[0], LS[1], GOC["foot_l"][2]) + bt)
GL = [(0, NG["goi_l"]), (3, (.95, -.30, .08)), (7, (.82, -.45, .55)), (11, (.50, -.58, .92)), (18, (.42, -.8, .8)), (25, (.36, -1, .35)), (31, (.30, -1, 0)), (44, (.14, -1, 0)), (n, (.14, -1, 0))]
F = F[::-1]; O = NN["doan_tu_do"](THAN, "l", F, co=[(0, NG["co_l"]), (3, NG["co_l"]), (6.5, (.084, -.178, .115)), (9.5, (.5 * .084 + .5 * CQ[0] + .010, CQ[1] + .004, CQ[2] + .040)), (12.5, CQ), (FB, CQ)],
    goi=[(f, tuple(DD.cong(GL, f))) for f in range(0, FB + 1)], dung=[(0, (LS[3], HS)), (FB, (LS[3], HS))], khop=[(0, NG["ban_l_"]), (4, NG["ban_l_"]), (9, (15, 15, -4)), (13, (0, 0, 0)), (FB, (0, 0, 0))],
    u=[(0, 1), (3.5, 1), (11.5, 0), (FB, 0)], w=[(0, .45), (12.5, .45), (12.75, 0), (FB, 0)])
O = {k: v[::-1] for k, v in O.items()}; F = F[::-1]          # giai nguoc tu luc ban chan da dat xuong de goc khong thua vong 360 do
c0 = {k: E_[k][0][1] for k in ("chan_l", "got_l", "chan_h_l", "goi_l")}; w0 = E_["theo_hong"][0][1][0]; PL = lambda f: tuple(float(v) for v in DD.ban_chan(DD.goc_the("khong"), THAN, "l", f)[0])
THAN["chan_l"] = [(0, c0["chan_l"])] + O["chan"] + [(35, LS), (40, (.135, -.250, .050, 14)), (45, L1), (n, L1)]
THAN["got_l"] = [(0, c0["got_l"])] + O["got"] + [(20, 44), (26, 34), (31, 18), (35, 16), (37.5, 26), (42, 0), (45, -5), (47, 0), (n, 0)]
THAN["chan_h_l"] = [(0, c0["chan_h_l"])] + O["chan_h"] + [(n, O["chan_h"][-1][1])]
THAN["theo_hong"] = [(0, (w0, 0))] + [(f, (w, 0)) for f, w in O["w"]] + [(n, (0, 0))]
THAN["goi_l"] = [(0, c0["goi_l"])] + O["goi"] + [(f, NN["goi_vuong"](THAN, "l", f, PL(f), DD.cong(GL, f))) for f in range(FB + 2, 45, 2)] + [(54, (.14, -1, 0)), (n, (.14, -1, 0))]
if __name__ == "__main__": print("ban chan nghieng lech nhieu nhat %.1f do" % max(O["lech"]), [(f, e) for f, e in zip(F, O["lech"]) if e > 4])
NHIN = [(0, None), (7, (14, -30)), (14, (14, -36)), (25, (4, -26)), (40, (0, -8)), (52, (0, 0)), (n, None)]
