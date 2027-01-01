import math, os, runpy
from khung import *
NN = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tay_khong_ngoi_nghi_tk.py")); NG = NN["NG"]; E_ = NN["THAN"]; DD = NN["DD"]
GHI = "Ngoi xuong nghi: lui nhe chan trai, ha nguoi ngoi xom tren hai chan, chong ban tay trai xuong san canh chan, ha mong ra sau cham san, nga goi trai ra ngoai gap chan lai, doi tay trai ra sau chong, gac tay phai len goi. Khung cuoi = khung 0 cua TayKhong_NgoiNghi. File do may sinh, muon chinh thi sua don/tay_khong_ngoi_xuong_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_ngoi_xuong"
n = 72; T = .305          # lui .305 m: ban chan phai dung yen tu dau toi cuoi, nguoi ngoi xuong phia sau no
L0 = (.150, -.045, 0, 10); R0 = (-.155, .050, 0, -20); LQ = (.175, .150, 0, 16); YL, HL = 16, 6          # LQ: cho uc ban chan trai khi ngoi xom; YL, HL: huong mui va do nhac got luc mong vua cham san (het do chan nen got ha xuong)
d = lambda v: (v[0], v[1] + T, *v[2:])          # the ngoi dua ve toa do san cua dong tac nay
G0, TAY0 = NN["the_goc_ngoi"]()
C1 = (.450, .375, .093); H1 = (.90, .26, -.34, -.327, -.094, -.94); C2 = (.452, .380, .134); H2 = (.85, .10, -.52, -.516, -.061, -.855)          # cho chong tay trai lan dau: ngay canh chan trai, khi con ngoi xom
# 3..10 lui chan trai len uc ban chan | 8..28 ha nguoi ngoi xom, than cui giu trong tam tren hai chan | 29 ban tay trai cham san | 29..41 ha mong ra sau, ca tay trai va hai chan cung do | 41 mong cham san | 40..53 goi trai nga ra ngoai, ban chan lat nghieng | 44..52 tay trai doi ra sau | 46..60 nga nguoi dua vao tay, gac cang tay phai | ..72 tho ra
THAN = dict(ten="TayKhong_NgoiXuong", n=n, the="khong", dich=(0, T), dat=True, bot=0, ket_thuc=("TayKhong_NgoiNghi", 0), pha=dict(xom=(0, 29), ngoi=(29, 41), yen=(41, n)),
    hong=[(0, (0, 0, 0)), (4, (-.036, .004, -.020)), (9, (-.040, .030, -.085)), (15, (-.018, .100, -.265)), (21, (.002, .180, -.470)), (26, (.012, .240, -.585)), (30, (.022, .300, -.650)), (34, (.028, .380, -.715)), (38, (.024, .475, -.788)), (41.5, (.014, .530, -.826)), (45, (.012, .541, -.822)), (52, d(NG["hong"])), (n, d(NG["hong"]))],
    pelvis=[(0, (0, 0, 0)), (6, (8, 2, -2)), (14, (17, 2, 0)), (22, (21, 3, 4)), (30, (21, 7, 9)), (36, (10, 8, 8)), (41.5, (-3, 7, 4)), (48, (-15, 5, -2)), (55, (-17.5, 5, -4)), (62, NG["pelvis"]), (n, NG["pelvis"])],
    spine_01=[(0, (0, 0, 0)), (7, (4, 0, -1)), (15, (9, 0, 0)), (23, (11, 2, 2)), (31, (13, 7, 4)), (37, (10.5, 7, 4)), (42, (12, 6, 2)), (50, (12, 5, 0)), (57, (10.4, 5, 0)), (65, (11.5, 5, 0)), (n, NG["spine_01"])],
    spine_03=[(0, (0, 0, 0)), (7.5, (4, 0, -2)), (16, (9, 0, 0)), (24, (12, 2, 3)), (31.5, (14, 8, 6)), (37.5, (11.5, 8, 5)), (43, (14, 7, 2)), (51, (14, 6, 0)), (58, (12.3, 6, -1)), (66, (13.6, 6, -1)), (n, NG["spine_03"])],
    spine_05=[(0, (0, 0, 0)), (8, (2, 0, -3)), (17, (6, 0, -1)), (25, (9, 1, 3)), (32, (11, 5, 6)), (38, (9, 5, 4)), (44, (12, 4, 1)), (52, (13, 3, -1)), (59, (11.4, 3, -2)), (67, (12.6, 3, -2)), (n, NG["spine_05"])],
    neck_01=[(0, (0, 0, 0)), (n, NG["neck_01"])], head=[(0, (0, 0, 0)), (n, NG["head"])], clavicle_l=[(0, (0, 0, 0)), (n, NG["clavicle_l"])], clavicle_r=[(0, (0, 0, 0)), (n, (0, 0, 0))],
    chan_r=[(0, R0), (n, R0)], got_r=[(0, 0), (n, 0)], goi_r=[(0, (-.22, -1, 0))], chan_h_r=[(0, (0, 0, -.8, 0)), (n, (0, 0, -.8, 0))],
    canh_l=[(0, None), (7, (14, 20, 16, 34)), (14, (26, 24, 16, 46)), (21, (16, 30, 12, 40)), (28, (-4, 38, 6, 24)), (n, (-4, 38, 6, 24))], ban_l=[(0, None), (14, (22, -4, 0)), (24, (-20, -24, 0)), (32, NG["ban_l"]), (n, NG["ban_l"])],
    ngon_l=[(0, None), (14, .28), (22, .05), (28.5, -.45), (31.5, NG["ngon_l"]), (35, NG["ngon_l"]), (41, -.55), (45, -.10), (48.5, -.50), (51, NG["ngon_l"]), (n, NG["ngon_l"])],
    bam_l=[(0, 0), (19, 0), (28.5, 1), (n, 1)],
    diem_l=[(0, (.470, .330, .330)), (21, (.470, .330, .330)), (26, (.464, .345, .205)), (30, (.453, .372, .118)), (32.5, C1), (35, C1), (40.5, C2), (43, (.458, .430, .190)), (46, (.466, .560, .190)), (49, (.472, .662, .124)), (51, d(NG["tay_l"])), (n, d(NG["tay_l"]))],
    long_l=[(0, (.60, .30, -.75, -.30, -.50, -.60)), (21, (.60, .30, -.75, -.30, -.50, -.60)), (28, (.75, .433, -.50, -.433, -.25, -.866)), (32.5, H1), (35, H1), (40.5, H2), (44, (.58, .10, -.81, -.798, -.138, -.588)), (46.5, (.57, .36, -.738, -.624, -.394, -.674)), (48.5, (.652, .608, -.454, -.332, -.31, -.891)), (51, NG["long_l"]), (n, NG["long_l"])],
    cui_l=[(0, (.2, .95, .1)), (28, (.1, 1, .1)), (34, (-.35, 1, .1)), (41, (-.35, 1, .1)), (50.5, NG["cui_l"]), (n, NG["cui_l"])],
    canh_r=[(0, None), (8, (20, 15, 14, 52)), (n, (20, 15, 14, 52))], ngon_r=[(0, None), (12, .22), (18, .34), (40, .34), (52, .36), (64, .44), (n, NG["ngon_r"])], bam_r=[(0, 0), (8, 0), (19, 1), (n, 1)])
GN = tuple(round(float(x), 5) for x in DD.cong(E_["goi_r"], 0)); GR = [(0, (-.22, -1, 0)), (8, (-.25, -1, .1)), (20, (-.28, -1, .5)), (30, (-.28, -.8, .8)), (42, GN), (n, GN)]; PR = (R0[0], R0[1], .082)
THAN["goi_r"] = [(f, NN["goi_vuong"](THAN, "r", f, PR, DD.cong(GR, f)) if f < 52 else GN) for f in range(0, n + 1, 2)]
# ---------------- tay phai: 7..17 dat len goi phai ma ha nguoi xuong, TG0..TG1 cang tay truot ra gac tren goi
TR = TAY0["r"]; C_ = lambda K, f: DD.cong(K, f); TG0, TG1 = 16, 28
def khop_goi(f): return NN["khop_chan"](THAN, "r", f, PR, C_(THAN["goi_r"], f))[2]
tren_dui = lambda f: NN["tren_dui"](THAN, "r", f, PR)
GAC = V(*TR[0]) + (0, T, 0) - khop_goi(n); mu = lambda f, a, b: DD.muot((f - a) / (b - a)); K1 = []
for f in range(0, n + 1, 2):
    p, h = tren_dui(f); q = khop_goi(f) + GAC + V(0, 0, .018 * mu(f, 44, 52) * (1 - mu(f, 54, 64))); u = mu(f, TG0, TG1); K1.append((f, tuple(p * (1 - u) + q * u + V(0, 0, .03 * math.sin(math.pi * u) + .025 * mu(f, 8, 14) * (1 - mu(f, 15, 21)))), tuple(h * (1 - u) + V(*TR[1]) * u + V(.45, .15, -.1, 0, 0, 0) * math.sin(math.pi * u))))
THAN["diem_r"] = [(f, p) for f, p, _ in K1]; THAN["long_r"] = [(f, v) for f, _, v in K1[:-3]] + [(n, TR[1])]; THAN["cui_r"] = [(0, (-.75, .45, -.45)), (15, (-.75, .45, -.45)), (22, (-.68, -.35, -.60)), (34, (-.68, -.45, -.60)), (43, NG["cui_r"]), (n, E_["cui_r"][0][1])]
# ---------------- chan trai: ngoi xom tren uc ban chan, mong cham san roi goi moi nga ra ngoai, ban chan lat nghieng va truot tren san ve cho gap
FA, FB = 41, 58; q = lambda f: f / 4 if f % 4 else f // 4
F = [q(i) for i in range(4 * FA, 4 * FB + 1)]; LC = d(NG["co_l"]); bt = NN["truc_ban"]("l", HL, YL); CQ = tuple(float(x) for x in V(LQ[0], LQ[1], GOC["foot_l"][2]) + bt)          # co chan trai luc ngoi xom
GL = [(0, (.14, -1, 0)), (10, (.20, -1, 0)), (20, (.34, -1, .4)), (30, (.42, -.8, .8)), (40, (.45, -.55, .95)), (46, (.85, -.45, .55)), (51, (.97, -.32, .06)), (54, NG["goi_l"]), (n, NG["goi_l"])]
O = NN["doan_tu_do"](THAN, "l", F, co=[(FA, CQ), (42, CQ), (46, (.130, .136, .090)), (50, (.080, .121, .070)), (53, LC), (FB, LC)],
    goi=[(f, tuple(DD.cong(GL, f))) for f in range(FA, FB + 1)], dung=[(FA, (YL, HL)), (FB, (YL, HL))],
    khop=[(FA, (10, 4, 0)), (43, (14, 6, 0)), (48, (30, 13, -3)), (53, NG["ban_l_"]), (FB, NG["ban_l_"])], u=[(FA, 0), (41.5, 0), (48, 1), (FB, 1)], w=[(FA, 0), (41.25, 0), (41.5, .45), (FB, .45)])
cuoi = {k: E_[k][0][1] for k in ("chan_l", "got_l", "chan_h_l", "goi_l")}; x, y, h, z = cuoi["chan_l"]; cuoi["chan_l"] = (x, y + T, h, z); e = .25
PL = lambda f: tuple(float(v) for v in DD.ban_chan(DD.goc_the("khong"), THAN, "l", f)[0])
THAN["chan_l"] = [(0, L0), (2.5, L0), (6.5, (.168, .055, .055, 13)), (10, LQ), (FA - e, LQ)] + O["chan"] + [(FB + e, cuoi["chan_l"]), (n, cuoi["chan_l"])]
THAN["got_l"] = [(0, 0), (1, 0), (4, 22), (7, 18), (10, 24), (16, 36), (24, 47), (31, 50), (36, 36), (40, HL), (FA - e, HL)] + O["got"] + [(FB + e, cuoi["got_l"]), (n, cuoi["got_l"])]
THAN["goi_l"] = [(f, NN["goi_vuong"](THAN, "l", f, PL(f), DD.cong(GL, f))) for f in range(0, FA, 2)] + O["goi"] + [(FB + e, cuoi["goi_l"]), (n, cuoi["goi_l"])]
THAN["chan_h_l"] = [(0, O["chan_h"][0][1])] + O["chan_h"] + [(FB + e, cuoi["chan_h_l"]), (n, cuoi["chan_h_l"])]
w0 = E_["theo_hong"][0][1][0]; THAN["theo_hong"] = [(0, (0, 0)), (FA - e, (0, 0))] + [(f, (w, 0)) for f, w in O["w"]] + [(FB + e, (w0, 0)), (n, (w0, 0))]
if __name__ == "__main__": print("ban chan nghieng lech nhieu nhat %.1f do" % max(O["lech"]), [(f, e) for f, e in zip(F, O["lech"]) if e > 4])
NHIN = [(0, None), (7, (2, -24)), (16, (16, -34)), (24, (34, -44)), (31, (34, -42)), (38, (16, -30)), (44, (30, -34)), (50, (24, -28)), (58, (-4, -24)), (65, (-10, -30)), (n, None)]
