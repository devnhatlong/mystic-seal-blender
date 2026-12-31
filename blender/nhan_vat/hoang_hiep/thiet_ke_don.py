"""Bien ban thiet ke don danh (don/<ten>_tk.py) thanh khoa day (don/<ten>.py) cho don_danh.py.

  python chay.py thiet_ke_don.py danh_nhe_1      -> sinh lai don/danh_nhe_1.py va in so do

Sua dong tac thi sua file _tk.py, KHONG sua tay file sinh ra. File thiet ke gom:
  THAN  cac khoa than, chan, khien, tay trai (giong DON trong don_danh.py)
  NHIN  (khung, (mat quay trai +, ngua len +) do): giu mat nhin doi thu
  MOC   vai diem tay phai va kiem bat buoc di qua (dinh lay da, cham, cuoi theo da); giai_tay.py tu tim phan con lai theo khop va suc nguoi that
  DANG  (tuy chon) canh tay tren dang toi da bao nhieu do o cac khung 0, 6, 12, 17, 20, 30, cuoi
  KHOP  (tuy chon) gioi han rieng cho khop theo thoi gian: {"khuyu" | "van" | "ut" | "gap": [(khung, nho nhat, lon nhat), ...]} do
Nhan vat nhin ve -Y, ben trai la +X, z len tren.
"""
import sys, os, runpy, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import don_danh as DD, giai_tay as GT
from khung import *


def xoay_chan(s, p, z0, z1):
    """vi tri co chan (x, y) khi ban chan xoay tu z0 sang z1 do quanh uc ban chan"""
    d = (GOC["ball_" + s] - GOC["foot_" + s]) * (1, 1, 0); q = V(*p, 0) + goc3(z=z0) @ d - goc3(z=z1) @ d; return (round(float(q[0]), 3), round(float(q[1]), 3))


def got_bu(chan, buoc, n, mong):
    """khoa got_<chan> sao cho goc nhac got THAT = duong `mong` (bu phan got / mui chan ma `buoc` tu them vao)"""
    K = []; F = sorted(set([i / 2 for i in range(2 * n + 1)]))
    for f in F:
        h = float(DD.cong(mong, f)[0])
        for c, a, b, q, g, cao in buoc:
            if c != chan or f <= a: continue
            u = (f - a) / (b - a)
            if u < 1: h -= 16 * math.sin(math.pi * min(1, u / .55)) - 11 * DD.muot((u - .5) / .4)
            elif f < b + 3: h -= -11 * (1 - DD.muot((f - b) / 3))
        K.append((int(f) if f == int(f) else f, round(h, 2)))
    return [k for i, k in enumerate(K) if i in (0, len(K) - 1) or not (K[i - 1][1] == k[1] == K[i + 1][1])]


def nhin(E, D):
    if "NHIN" not in E: return D
    Q = DD.goc_the(); n = D["n"]; F = [float(i) for i in range(n + 1)]; K = {b: dict((f, np.array(DD.cong(D[b], f), float)) for f in F) for b in ("neck_01", "head")}
    def huong(D, f): fw = DD.the_o(Q, D, f)[1]["head"][0] @ V(0, -1, 0); return np.array([math.degrees(math.atan2(fw[0], -fw[1])), math.degrees(math.asin(fw[2]))])
    g0 = huong(D, 0.)
    for f in F[1:-1]:
        t = np.array(DD.cong([(k, g0 if v is None else v) for k, v in E["NHIN"]], f), float)
        for _ in range(6):
            D1 = dict(D); D1["neck_01"] = [(f, K["neck_01"][f])]; D1["head"] = [(f, K["head"][f])]; e = t - huong(D1, f)
            K["neck_01"][f] += (-.4 * e[1], 0, .4 * e[0]); K["head"][f] += (-.6 * e[1], 0, .6 * e[0])
    for b in K: D[b] = [(int(f), tuple(round(float(x), 2) for x in K[b][f]) if 0 < f < n else (0, 0, 0)) for f in F]
    return D


def ghi(D, p, dau):
    s = "# %s\nDON = dict(ten=%r, n=%d, tien=%r, pha=%r,\n" % (dau, D["ten"], D["n"], D["tien"], D["pha"])
    s += ",\n".join("    %s=%r" % (k, v) for k, v in D.items() if k not in ("ten", "n", "tien", "pha")) + ")\n"; open(p, "w", encoding="utf8").write(s)


if __name__ == "__main__":
    ten = sys.argv[sys.argv.index("--") + 1]; d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "don", ten); E = runpy.run_path(d + "_tk.py")
    D = GT.dat_tay(nhin(E, dict(E["THAN"])), E, E.get("HAT", (5, 0, 7))); ghi(D, d + ".py", E["GHI"]); DD.kiem(runpy.run_path(d + ".py")["DON"]); print("DA GHI don/%s.py" % ten)
