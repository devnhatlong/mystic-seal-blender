import math, os, runpy, numpy as np, don_danh as DD
from khung import *
GHI = "Bam thang dung yen o pha 0 (chan trai thap, tay trai cao), lap 3 giay: tho, don suc nang xuong chan duoi roi nhich lai, nam lai tung tay, cham rai nhin len ben trai roi liec xuong ben phai. Khung 0 = pha 0 cua Thang_Len. File do may sinh, muon chinh thi sua don/thang_dung_tk.py roi chay: python chay.py thiet_ke_don.py thang_dung"
U = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "thang_len_tk.py"), run_name="thang"); globals().update({k: U[k] for k in ("em", "nam", "de_chan", "NGUA", "NAM", "CUI", "X_TAY", "X_CHAN", "BAC", "BK", "CACH", "HONG", "_lat", "guong_tay", "dung", "pha0")})
N = 90; P0 = pha0(); c = lambda K: em(K); cm = lambda K: lambda f: DD.cong(K, f)          # em: cong tron hon; cm: khong vot lo, dung cho ngon tay
# nguoi chung xuong, don sang chan trai (khung 10..40), roi nhich ve giua khi tay phai nam lai (50..75); moi kenh bang 0 o khung 0 va 90
HONG_ = c([(0, (0, 0, 0)), (16, (.013, .012, -.011)), (34, (.017, .016, -.015)), (54, (.002, .010, -.008)), (70, (-.005, .006, -.006)), (90, (0, 0, 0))])
CHAU = c([(0, (0, 0, 0)), (18, (.8, 1.0, .6)), (38, (1.0, 1.4, 1.0)), (58, (.4, -.4, -.4)), (74, (.2, -.6, -.6)), (90, (0, 0, 0))])
LUNG = c([(0, (0, 0, 0)), (20, (-.2, -.9, .6)), (40, (.3, -1.2, .8)), (62, (.3, .5, -1.0)), (76, (.1, .4, -.8)), (90, (0, 0, 0))])
THO = c([(0, 0), (20, 1), (27, .92), (52, .10), (62, 0), (90, 0)])          # hit vao 0..20, tho ra cham, nghi
NHIN_ = c([(0, (0, 0, 0)), (6, (0, 0, 0)), (22, (10, 3, 1)), (36, (9, 1, 1)), (56, (-13, -15, -1)), (69, (-12, -13, -1)), (87, (0, 0, 0)), (90, (0, 0, 0))])
NAM_L = cm([(0, 0), (30, 0), (35, -.10), (40, .03), (46, 0), (90, 0)]); NAM_R = cm([(0, 0), (58, 0), (62, -.20), (65, -.16), (70, .03), (76, 0), (90, 0)])          # noi long roi nam lai
XOAY_L = cm([(0, 0), (30, 0), (36, 3.0), (44, .5), (52, 0), (90, 0)]); XOAY_R = cm([(0, 0), (58, 0), (63, 4.0), (71, .5), (78, 0), (90, 0)])
GOT_L = c([(0, 0), (16, -6), (36, -9), (58, -6), (74, -3), (90, 0)]); GOT_R = c([(0, 0), (22, 1.5), (40, 2.5), (62, -.5), (90, 0)]); GOI_ = c([(0, 0), (24, .05), (44, .08), (66, -.03), (90, 0)])


def the(f):
    f = f % N; tho = float(THO(f)[0]); P = dict(hong=P0["hong"] + HONG_(f) + V(0, .002, .003) * tho, pelvis=np.array(P0["pelvis"]) + CHAU(f) + V(.3, 0, 0) * tho, spine_01=np.array(P0["spine_01"]) + .4 * LUNG(f), spine_03=np.array(P0["spine_03"]) + .6 * LUNG(f) + V(-.9, 0, 0) * tho, spine_05=np.array(P0["spine_05"]) + .5 * LUNG(f) + V(-1.5, 0, 0) * tho + V(0, 0, .12) * NHIN_(max(0, f - 2))[0])
    P["nhin"] = tuple(np.array(P0["nhin"]) + NHIN_(f) + V(0, .8, 0) * tho); z = 1.335 + P["hong"][2] - HONG[2]
    P["tay_l"] = (*nam(X_TAY, 5 * BAC, NGUA(5 * BAC - z) + float(XOAY_L(f)[0])), NAM["do"] + float(NAM_L(f)[0]), CUI); P["tay_r"] = guong_tay((*nam(X_TAY, 4 * BAC, NGUA(4 * BAC - z) + float(XOAY_R(f)[0])), NAM["do"] + float(NAM_R(f)[0]), CUI))
    (_, gl, yl, kl, zl), (_, gr, yr, kr, zr) = P0["ban_l"], P0["ban_r"]; gl, gr = gl + float(GOT_L(f)[0]), gr + float(GOT_R(f)[0]); k = float(GOI_(f)[0]); P["ban_l"] = (de_chan(X_CHAN, 0, gl, yl), gl, yl, V(*kl) + V(k, 0, 0), zl); P["ban_r"] = (de_chan(X_CHAN, BAC, gr, -yr) * _lat, gr, yr, V(*kr) + V(k * .6, 0, 0), zr); return P


vai = lambda d: [(f, (0., d * float(THO(f % N)[0]), 0.)) for f in range(-1, N + 2)]
THAN = dung("Thang_Dung", N, (0, 0, 0), the, clavicle_l=vai(-1.6), clavicle_r=vai(1.6), thang=dict(cach=CACH, tu=-2, z0=0, lo=True))
