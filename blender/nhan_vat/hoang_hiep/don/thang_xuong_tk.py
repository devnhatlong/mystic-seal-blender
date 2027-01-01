import math, os, runpy, numpy as np, don_danh as DD
from khung import *
GHI = "Leo thang xuong, lap: moi vong xuong hai bac (60 cm). Ban chan do xuong truoc, goi chan tru gap lai ha nguoi, hai tay duoi ra, roi tay ben kia moi theo xuong; mat nhin xuong qua vai phai. Khung 0 = pha 0 cua Thang_Len, khung 15 = pha 1 thap hon mot bac (chi co va dau khac: nhin xuong). File do may sinh, muon chinh thi sua don/thang_xuong_tk.py roi chay: python chay.py thiet_ke_don.py thang_xuong"
U = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "thang_len_tk.py"), run_name="thang"); globals().update({k: U[k] for k in ("em", "em_vong", "nam", "de_chan", "NGUA", "NAM", "CUI", "X_TAY", "X_CHAN", "BAC", "BK", "CACH", "HONG", "_lat", "guong_tay", "dung", "pha0")})
N = 30; P0 = pha0(); TH = lambda f: 2 * math.pi * f / N
doi = lambda a0, b, f: a0 * math.cos(TH(f)) + b * math.sin(TH(f))          # phan doi ben moi nua vong: a0 = gia tri o pha 0, b = gia tri giua nua vong dau (chan phai va tay trai dang di)
deu = lambda s0, d, f, e=0.: s0 + d * (1 - math.cos(2 * TH(f))) / 2 + e * math.sin(2 * TH(f))          # phan giong nhau hai nua vong: s0 o pha 0 va pha 1, s0 + d o giua


def _than(f):
    h = P0["hong"]; z = h[2] - BAC * f / 15 + .0277 * (math.sin(2 * TH(f) + .209) - math.sin(.209)); r = dict(hong=V(doi(h[0], .042, f), deu(h[1], .054, f, .006), z))
    for b, (dx, by, bz) in dict(pelvis=(1.5, -5.5, -4.0), spine_01=(.5, 3.4, -.5), spine_03=(.5, 3.6, -1.8), spine_05=(.5, 2.2, -2.2)).items(): x, y, k = P0[b]; r[b] = (deu(x, dx, f), doi(y, by, f), doi(k, bz, f))
    r["nhin"] = (-20 + doi(0, -8, f - 1), -34 + doi(0, -4, f - 2), -1 + doi(0, -2, f)); return r


_cao_vai = lambda f: 1.335 + _than(f)["hong"][2] - HONG[2]
# tay (viet cho tay TRAI): u = 0 dang o thanh tren (5 bac), roi thanh o 4.5, toi thanh duoi hai bac o 13
T_TAY = em([(4.3, (0, 0, 0)), (5.0, (.016, .008, .001)), (6.0, (.064, .016, .004)), (7.2, (.098, -.075, .012)), (9.2, (.094, -.335, .018)), (11.2, (.052, -.535, .008)), (12.3, (.015, -.580, .001)), (13.2, (0, -.600, 0))]); T_NGON = em([(3.0, NAM["do"]), (4.0, .52), (4.9, .18), (6.0, -.08), (8.5, .16), (11.2, -.02), (12.5, -.04), (13.3, .10), (14.2, .50), (15, NAM["do"])])
T_NGUA = em([(4.8, 0), (7.0, .8), (9, 1), (11.2, .55), (12.8, .05), (13.4, 0)])
def _tay(u, ben=0.):
    u = u % N; gi = math.sin(math.pi * min(1, max(0, (u - 4.5) / 9))) ** 2; u1 = u + .3 * ben * gi; xa, cao, ra = T_TAY(u1) * (1 + .07 * ben * gi, 1, 1 + .5 * ben * gi)
    e0, e1 = NGUA(5 * BAC - _cao_vai(min(u, 6.))), NGUA(3 * BAC - _cao_vai(max(u, 12.))); w = DD.muot((u - 5) / 7.5); e = e0 * (1 - w) + e1 * w; t = float(T_NGUA(u1)[0]); e = e * (1 - t) + 70 * t; p, h, q = nam(X_TAY + ra, 5 * BAC, e, xa, cao); return p, h, q, float(T_NGON(u1)[0]), (CUI[0] + .32 * gi, *CUI[1:])


# ban chan (viet cho chan TRAI): u = 0 dang o thanh tren (1 bac), roi o 2, do xuong, mui cham truoc o 11.5, got ha dan
T_CHAN = em([(1.8, (0, 0, 0)), (3.2, (.070, .044, .003)), (5.0, (.168, -.060, .008)), (7.0, (.172, -.300, .012)), (9.0, (.118, -.525, .008)), (10.4, (.035, -.578, .003)), (11.6, (0, -.600, 0))])
T_GOT = em_vong([(0, float(U["T_GOT"](16)[0])), (1.8, 3), (4.5, 24), (7.5, 22), (9.8, 15), (11.6, 16), (13.5, 9), (15, float(U["T_GOT"](0)[0])), (18.5, -1), (24, -6)], N)
T_GOI = em_vong([(0, float(U["T_GOI"](16)[0])), (4, .78), (8, .50), (11.6, .34), (15, float(U["T_GOI"](0)[0])), (19, .46), (24, .72)], N)
def _chan(u, ben=0.):
    u = u % N; gi = math.sin(math.pi * min(1, max(0, (u - 2) / 9.6))) ** 2; y, z, ra = T_CHAN(u - .3 * ben * gi) * (1 + .05 * ben * gi, 1, 1); g = float(T_GOT(u)[0]); yaw = 12 - 3 * gi
    return de_chan(X_CHAN, BAC, g, yaw) + V(ra, y, z), g, yaw, (float(T_GOI(u)[0]), -1, .12), (BAC if u < 6.5 else -BAC) + BK


def the(f):
    v = math.floor(f / N); u = f - N * v; d = -2 * BAC * v; P = _than(u); nang = lambda b, k: (b[0] + V(0, 0, k), *b[1:]); P["hong"] = P["hong"] + V(0, 0, d); w = u + 15; k = d + BAC - (2 * BAC if w >= N else 0)
    P["tay_l"] = nang(_tay(u, -1.), d); P["tay_r"] = guong_tay(nang(_tay(w, 1.), k)); r, l = nang(_chan(u, 1.), d), nang(_chan(w, -1.), k); P["ban_r"] = (r[0] * _lat, r[1], -r[2], V(*r[3]) * _lat, r[4] + d); P["ban_l"] = (*l[:4], l[4] + k); return P


THAN = dung("Thang_Xuong", N, (0, 0, -2 * BAC), the, thang=dict(cach=CACH, tu=-4, z0=0, lo=True))
