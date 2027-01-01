import math
import numpy as np
from khung import V, goc3, GOC, TAY, don, cheo
from don_danh import cong, the_o, goc_the, muot
GHI = "Lan ne ve truoc 2.9 m, tay khong: chui nguoi lao toi, tay phai cham san truoc, lan cheo qua vai PHAI xuong hong trai, chan phai cham dat, chan trai buoc toi, da tien dua nguoi dung len. File do may sinh, muon chinh thi sua don/tay_khong_lan_ne_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_lan_ne"
n = 35; T = 2.9
# goc lan cua hong trong truc the gioi: LAN = da lan bao nhieu do ve truoc, VAN = than van quanh truc doc (trai +) de vai phai xuong truoc, NGA = nghieng ngang (trai +)
LAN = [(0, 0), (2, 8), (4, 24), (6, 45), (8, 76), (10, 114), (12, 158), (14, 206), (16, 254), (18, 300), (20, 339), (22, 365), (24.5, 376), (28, 369), (32, 361.2), (n, 360)]
VAN = [(0, -3), (3, 2), (6, 18), (9, 33), (12, 31), (16, 20), (20, 12), (25, 0), (n, -3)]
NGA = [(0, 0), (4, 3), (9, 15), (12, 14), (17, 3), (20, 0), (n, 0)]
def _hong():
    K, x0 = [], 0.
    for i in range(2 * n + 1):
        f = i / 2; a, b, c = (float(cong(k, f)[0]) for k in (LAN, NGA, VAN)); M = goc3(z=3) @ goc3(x=a) @ goc3(y=b) @ goc3(z=c)
        x = math.degrees(math.atan2(M[2, 1], M[2, 2])); x += 360 * round((x0 - x) / 360); x0 = x
        K.append((int(f) if f == int(f) else f, (round(x, 2), round(math.degrees(math.asin(-M[2, 0])), 2), round(math.degrees(math.atan2(M[1, 0], M[0, 0])), 2))))
    return K
PL = (.150, -.045); PR = (-.155, .050); PR1 = (-.165, -2.57)          # PR1: cho chan phai cham dat khi vua lan xong, gan mong
THAN = dict(ten="TayKhong_LanNe", n=n, the="khong", dich=(0, -T), dat=True, pha=dict(lay_da=(0, 5), lan=(5, 21), thu=(21, n)),
    hong=[(0, (0, 0, 0)), (2, (0, -.035, -.075)), (4, (-.005, -.20, -.185)), (6, (-.02, -.49, -.215)), (8, (-.055, -.835, -.215)), (9, (-.07, -1.02, -.235)), (10, (-.08, -1.225, -.27)), (11, (-.085, -1.44, -.315)), (12, (-.08, -1.65, -.40)), (13, (-.07, -1.825, -.51)), (14, (-.05, -1.96, -.665)), (15, (-.03, -2.06, -.77)), (16, (-.015, -2.145, -.785)), (18, (0, -2.285, -.755)), (20, (.005, -2.44, -.655)), (22, (.01, -2.595, -.53)), (25, (.015, -2.78, -.33)), (28, (.01, -2.88, -.15)), (31, (0, -2.905, -.04)), (n, (0, -T, 0))],
    pelvis=_hong(),
    spine_01=[(0, (0, 0, 0)), (4.5, (10, 2, 3)), (7.5, (12, 2, 5)), (11.5, (28, 1, 3)), (14.5, (30, 0, 0)), (20, (21, 0, 0)), (25, (12, 0, 0)), (30, (3, 0, 0)), (n, (0, 0, 0))], spine_03=[(0, (0, 0, 0)), (5, (10, 2, 3)), (8, (12, 2, 5)), (12, (28, 1, 3)), (15, (30, 0, 0)), (20.5, (20, 0, 0)), (26, (11, 0, 0)), (31, (2, 0, 0)), (n, (0, 0, 0))],
    spine_05=[(0, (0, 0, 0)), (5.5, (5, 2, 3)), (8.5, (6, 1, 4)), (12.5, (15, 0, 0)), (16, (16, 0, 0)), (21, (11, 0, 0)), (27, (5, 0, 0)), (32, (.5, 0, 0)), (n, (0, 0, 0))],
    neck_01=[(0, (0, 0, 0)), (3, (-8, 2, 0)), (5.5, (2, 8, 3)), (9, (20, 15, 8)), (14, (24, 13, 8)), (18, (4, 5, 3)), (22, (-18, 0, 0)), (25, (-18, 0, 0)), (31, (-3, 0, 0)), (n, (0, 0, 0))], head=[(0, (0, 0, 0)), (3, (-10, 2, 0)), (5.5, (0, 8, 3)), (9, (22, 15, 8)), (14, (24, 12, 8)), (18.5, (0, 4, 2)), (22.5, (-22, 0, 0)), (25.5, (-22, 0, 0)), (31.5, (-4, 0, 0)), (n, (0, 0, 0))],
    # tay phai: thu ve sau mot chut, vuon toi cham san (7.8-9.6), gap khuyu cho vai lan qua, om ben ngoai goi phai, mo ra khi dung len
    canh_r=[(0, None), (2.5, (-22, 20, 10, 48)), (5, (34, 22, 12, 62)), (7.4, (80, 46, 24, 32)), (8.3, (42, 62, 0, 62)), (9.5, (14, 38, -60, 126)), (11.4, (52, 32, 6, 84)), (13, (56, 30, 14, 84)), (15, (50, 34, 12, 74)), (17, (46, 38, 8, 54)), (19.5, (42, 32, 10, 54)), (22.5, (30, 32, 12, 50)), (27, (-8, 24, 14, 38)), (31, (-9, 15, 13, 24)), (n, None)],
    canh_l=[(0, None), (3, (-26, 24, 10, 44)), (6, (20, 34, 14, 56)), (8, (88, 30, 36, 56)), (9.2, (128, 12, 60, 57)), (10, (142, 15, 52, 82)), (11.2, (136, 28, 24, 117)), (12.2, (110, 38, 8, 122)), (13.2, (84, 40, 11, 107)), (14.5, (60, 34, 12, 84)), (17, (44, 34, 8, 54)), (20, (16, 42, 8, 40)), (23.5, (-10, 40, 10, 40)), (28, (14, 24, 16, 40)), (32, (5, 15, 15, 26)), (n, None)],
    ban_r=[(0, None), (5, (30, 0, 0)), (7, (34, -36, 2)), (8.3, (16, -66, 4)), (9.5, (46, -52, -8)), (11.4, (52, -22, -4)), (13.5, (40, 2, 0)), (17, (28, 6, 0)), (20, (40, -8, 0)), (26, (22, 4, 0)), (n, None)], ban_l=[(0, None), (6, (32, 0, 0)), (8, (20, -28, 6)), (10, (32, -58, 12)), (11.2, (30, -60, 12)), (12.8, (24, -30, 6)), (14.5, (36, 4, 0)), (17, (32, 4, 0)), (21, (45, -20, 0)), (27, (22, 4, 0)), (n, None)],
    ngon_r=[(0, None), (3, .5), (5.5, .30), (7.8, -.72), (9.4, -.72), (10.4, -.58), (12, .35), (13, .55), (18, .4), (21, .22), (28, .36), (n, None)], ngon_l=[(0, None), (3.5, .5), (7, .30), (9.7, -.72), (11.2, -.72), (11.9, -.58), (14.5, .45), (18.5, .3), (22, .2), (29, .34), (n, None)],
    chan_l=[(0, (*PL, 0, 10)), (7.5, (*PL, 0, 10)), (8.5, (.15, -.12, .08, 10)), (12, (.20, -.90, .6, 10)), (19.5, (.16, PL[1] - T + .05, .10, 10)), (21.5, (PL[0], PL[1] - T, 0, 10)), (n, (PL[0], PL[1] - T, 0, 10))],
    chan_r=[(0, (*PR, 0, -20)), (6.5, (*PR, 0, -20)), (7.5, (PR[0], PR[1] - .10, .08, -18)), (10, (-.20, -.3, .6, -18)), (17.5, (PR1[0], PR1[1] - .01, .19, -20)), (18.4, (PR1[0], PR1[1], .06, -20)), (19, (*PR1, 0, -20)), (25, (*PR1, 0, -20)), (27, (-.15, PR1[1] - .10, .05, -20)), (30, (PR[0], PR[1] - T, 0, -20)), (n, (PR[0], PR[1] - T, 0, -20))],
    got_r=[(0, 0), (2, 0), (5, 34), (6.5, 58), (8, 65), (11, 0), (17.5, 0), (19, -6), (20.5, 0), (22.5, 4), (25, 38), (27, 30), (30, -6), (31.5, 0), (n, 0)], got_l=[(0, 0), (2.5, 0), (6, 34), (7.5, 62), (9, 70), (12, 0), (19.5, 0), (21.5, -12), (23.5, 0), (n, 0)])
# chan roi dat thi bay theo hong. Khoa ("t", khung, (x, y, z) co chan trong the gioi, goc mui chan) hoac ("h", khung, (x, y, z) trong truc hong, goc)
def _bay(K):
    r = []
    for loai, f, p, g in K:
        if loai == "t": R = goc3(z=-3) @ goc3(*cong(THAN["pelvis"], f)); p = R.T @ (V(*p) - GOC["pelvis"] - V(.012, .005, -.010) - cong(THAN["hong"], f)); g = (g - float(cong(LAN, f)[0]) + 180) % 360 - 180
        r.append((f, (*(round(float(x), 3) for x in p), round(g, 1))))
    return r
THAN["chan_h_l"] = _bay([("t", 7.5, (.165, -.19, .19), 62), ("t", 8.5, (.17, -.28, .29), 72), ("t", 10, (.18, -.52, .52), 95), ("t", 11.5, (.19, -.86, .80), 130), ("h", 14, (.12, -.40, -.42), -10), ("h", 16.5, (.12, -.38, -.36), 0), ("t", 19, (.15, -2.76, .24), -30), ("t", 21.5, (.16, -2.95, .085), -12)])
THAN["chan_h_r"] = _bay([("t", 6.5, (-.17, -.06, .18), 58), ("t", 7.25, (-.17, -.16, .28), 64), ("t", 8, (-.18, -.28, .40), 76), ("t", 9, (-.19, -.46, .58), 92), ("t", 10, (-.20, -.70, .76), 112), ("h", 12, (-.14, -.26, -.54), 5), ("h", 14.5, (-.13, -.30, -.38), 15), ("t", 16, (-.09, -2.37, .55), -86), ("t", 17, (-.12, -2.52, .38), -57), ("t", 18, (-.155, -2.585, .20), -28), ("t", 19, (-.17, -2.57, .085), -6)])
THAN["theo_hong"] = [(0, (0, 0)), (6.5, (0, 0)), (7.5, (0, 1)), (8.5, (1, 1)), (17.5, (1, 1)), (19, (1, 0)), (19.5, (1, 0)), (21.5, (0, 0)), (n, (0, 0))]
# huong dau goi: luon vuong goc voi duong hong - co chan, trong mat phang cua hong, de dui va cang chan khong bao gio lat
def _goi():
    Q = goc_the("khong"); ra = dict(l=[], r=[])
    for i in range(2 * n + 1):
        f = i / 2; T_, G = the_o(Q, THAN, f); w = cong(THAN["theo_hong"], f); Rp = G["pelvis"][0]; w0 = muot(f / 5) * muot((n - f) / 7)
        for j, s in enumerate("lr"):
            k = 1 if s == "l" else -1; g0 = V(.14, -1, 0) if s == "l" else V(-.22, -1, 0); d = don(T_["co_chan"][s] - G["thigh_" + s][1]); a = don(Rp[:, 0] * (1, 1, .6)); g = don(cheo(d, a)) + a * k * (.16 if s == "l" else .22); g = don(g0) * (1 - w0) + don(g) * w0
            v = np.linalg.solve(np.eye(3) * (1 - w[j]) + Rp * w[j], g); v = don(v) if i not in (0, 2 * n) else g0; ra[s].append((int(f) if f == int(f) else f, tuple(round(float(x), 4) for x in v)))
    THAN["goi_l"], THAN["goi_r"] = ra["l"], ra["r"]
_goi()
# chong tay: (khung, co tay trong the gioi, huong khuyu the gioi, huong ban tay + long ban tay the gioi); hai dau tu lay dung tu the FK de vao ra muot
def _chong(s, f0, K, f1):
    Q = goc_the("khong"); D = {k: v for k, v in THAN.items() if k[:4] not in ("bam_", "diem", "cui_", "long", "chan", "got_", "goi_", "theo")}; a = lambda v: tuple(round(float(x), 4) for x in v); di, cu, lo = [], [], []
    def dau(f): G = the_o(Q, D, f)[1]; R5 = G["spine_05"][0]; e, h, o = (G[b + s][1] for b in ("lowerarm_", "hand_", "upperarm_")); u = don(h - o); R = G["hand_" + s][0]; return h, don(R5.T @ ((e - o) - u * ((e - o) @ u))), np.concatenate([R @ TAY[s]["h"], R @ TAY[s]["q"]])
    for f, p, k, l in [(f0, None, None, None)] + K + [(f1, None, None, None)]:
        if p is None: p, k, l = dau(f)
        else: k = the_o(Q, D, f)[1]["spine_05"][0].T @ don(V(*k))
        di.append((f, a(p))); cu.append((f, a(k))); lo.append((f, a(l)))
    THAN["diem_" + s], THAN["cui_" + s], THAN["long_" + s] = di, cu, lo; THAN["bam_" + s] = [(0, 0), (f0, 0), (K[0][0], 1), (K[-1][0], 1), (f1, 0), (n, 0)]
def _ap(s, x, y, doc=5, lan=15):
    """ban tay ap xuong san: (x, y) = huong ngon tay tren mat san, doc = mui ngon nhac len (do), lan = canh ngon cai nhac len (do, cho ngon cai khong dam san)"""
    l = math.hypot(x, y); x, y = x / l, y / l; k = 1 if s == "r" else -1; a, b = math.radians(doc), math.radians(lan); return tuple(round(v, 3) for v in (x * math.cos(a), y * math.cos(a), math.sin(a), -y * k * math.sin(b), x * k * math.sin(b), -math.cos(b)))
CR, CL = V(.02, -1.43, .046), V(.58, -1.50, .046)          # mui ngon cham truoc, long ban tay dap phang xuong, than lan qua, roi goc ban tay roi san truoc
_chong("r", 5, [(8.1, CR + V(0, .01, .024), (-1, .2, .15), _ap("r", .65, -.76, -9, 10)), (8.7, CR, (-.95, .3, .15), _ap("r", .65, -.76)), (9.3, CR, (-.9, .4, .15), _ap("r", .65, -.76)), (9.75, CR + V(.012, .055, .044), (-.85, .45, .28), _ap("r", .61, -.78, -14, 10)), (10.2, (.05, -1.27, .140), (-.8, .5, .4), (.52, -.67, -.53, .30, .79, -.53))], 11.8)
_chong("l", 7, [(9.8, CL + V(0, .01, .024), (.74, .62, .2), _ap("l", -.25, -.97, -9, 10)), (10.4, CL, (.74, .62, .2), _ap("l", -.25, -.97, 3)), (10.9, CL, (.74, .62, .25), _ap("l", -.25, -.97, 2)), (11.5, CL + V(0, .012, .054), (.75, .55, .3), _ap("l", -.15, -.98, -17, 10))], 13)
