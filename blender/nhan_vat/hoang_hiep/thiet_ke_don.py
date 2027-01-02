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


_TAY = ("tay_l", "tay_r", "khuyu_l", "khuyu_r", "luoi", "canh_l", "canh_r", "ban_l", "ban_r", "ngon_l", "ngon_r")
TRUNG = lambda k, Q: Q[k] if k in _TAY else (0., 0., 0.)          # gia tri cua the goc
KENH = {"chien": ("hong",) + DD.THAN + ("tay_l", "khuyu_l", "khien", "khien_tay", "got_l", "got_r"), "khong": ("hong",) + DD.THAN + ("canh_l", "canh_r", "ban_l", "ban_r", "ngon_l", "ngon_r", "got_l", "got_r")}
def the_don(ten, f):
    """trang thai cac kenh cua don `ten` o khung f, tinh theo goc toa do tai khung do -> (dict kenh, cho dat chan, pha gio)"""
    E = DD.DON[ten]; Q = DD.goc_the(E.get("the", "chien")); g = DD.duong_goc(E, DD.tho(E))[f]; K = {}
    for k in KENH["khong" if DD.la_khong(E.get("the")) else "chien"]:
        if k in E: K[k] = tuple(round(float(x), 5) for x in DD.cong([(a, TRUNG(k, Q) if v is None else v) for a, v in E[k]], f))
    h = np.array(K.get("hong", (0, 0, 0)), float); K["hong"] = tuple(round(float(x), 5) for x in h - DD.v3(g)); C = {}
    for s in "lr": w, R, _, dz, _ = DD.ban_chan(Q, {k: v for k, v in E.items() if k != "got_" + s}, s, f); F = Q["T"]["ban_chan"][s]; C[s] = (round(float(w[0] - g[0]), 4), round(float(w[1] - g[1]), 4), round(float(dz + math.degrees(math.atan2(F[1, 0], F[0, 0]))), 2))
    return K, C, DD.pha_gio(E, f)


def noi(D):
    """dien khoa dau / cuoi cho don noi tiep don khac: kenh nao khong khai thi tu ve trung tinh trong 12 khung"""
    n = D["n"]; the = D.get("the", "chien"); Q = DD.goc_the(the)
    for dau, khung in (("bat_dau", 0), ("ket_thuc", n)):
        if not D.get(dau): continue
        K, C, p = the_don(*D[dau])
        if khung == 0: D["chan0"], D["gio0"] = C, round(float(p), 4)
        else:
            d = DD.v3(DD.dich_goc(D)); K["hong"] = tuple(round(float(x), 5) for x in np.array(K["hong"]) + d)
        for k in KENH["khong" if DD.la_khong(the) else "chien"]:          # don kia khong dung kenh nay: no dung yen o gia tri trung tinh
            if k in D and k not in K and not any(x[0] == khung for x in D[k]) and np.ndim(D[k][0][1]): t = (khung, None if k in _TAY else (0., 0., 0.)); D[k] = [t] + D[k] if khung == 0 else D[k] + [t]
        for k, v in K.items():
            t = TRUNG(k, Q); L = [x for x in D.get(k, []) if x[0] != khung]; v = v[0] if len(v) == 1 else v; o = None if k in _TAY else 0. if not np.ndim(v) else tuple(float(x) for x in np.broadcast_to(t, np.shape(v)))
            if khung == 0: D[k] = [(0, v)] + (L or [(min(12, n * .4), o), (n, o)])
            else: D[k] = (L or [(0, o), (max(n - 12, n * .6), o)]) + [(n, v)]
    return D


def nhin(E, D):
    if "NHIN" not in E: return D
    D = {**{b: [(0, (0, 0, 0)), (D["n"], (0, 0, 0))] for b in ("neck_01", "head")}, **D}
    Q = DD.goc_the(D.get("the", "chien")); n = D["n"]; F = [float(i) for i in range(n + 1)]; K = {b: dict((f, np.array(DD.cong(D[b], f), float)) for f in F) for b in ("neck_01", "head")}
    def huong(D, f): fw = DD.the_o(Q, D, f)[1]["head"][0] @ V(0, -1, 0); return np.array([math.degrees(math.atan2(fw[0], -fw[1])), math.degrees(math.asin(fw[2]))])
    g0, g1 = huong(D, 0.), huong(D, float(n))          # None = nhin nhu o khung dau / khung cuoi
    for f in F[1:-1]:
        t = np.array(DD.cong([(k, (g0 if k < n / 2 else g1) if v is None else v) for k, v in E["NHIN"]], f), float)
        for _ in range(6):
            D1 = dict(D); D1["neck_01"] = [(f, K["neck_01"][f])]; D1["head"] = [(f, K["head"][f])]; e = t - huong(D1, f)
            K["neck_01"][f] += (-.4 * e[1], 0, .4 * e[0]); K["head"][f] += (-.6 * e[1], 0, .6 * e[0])
    for b in K: D[b] = [(int(f), tuple(round(float(x), 2) for x in K[b][f])) for f in F]
    return D


def _tron(v): return {k: _tron(x) for k, x in v.items()} if isinstance(v, dict) else type(v)(_tron(x) for x in v) if isinstance(v, (list, tuple)) else _tron(v.tolist()) if isinstance(v, np.ndarray) else v.item() if isinstance(v, np.generic) else v


def ghi(D, p, dau):
    D = _tron(D)
    t = ("ten", "n", "tien", "dich", "lap", "dat", "bat_dau", "ket_thuc", "the", "roi", "khong_ve", "guong", "pha"); s = "# %s\nDON = dict(%s,\n" % (dau, ", ".join("%s=%r" % (k, D[k]) for k in t if k in D))
    s += ",\n".join("    %s=%r" % (k, v) for k, v in D.items() if k not in t) + ")\n"; open(p + ".tmp", "w", encoding="utf8", newline="\n").write(s); os.replace(p + ".tmp", p)          # ghi xong moi thay, de may lenh chay song song khong doc phai file do dang


if __name__ == "__main__":
    ten = sys.argv[sys.argv.index("--") + 1]; d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "don", ten); E = runpy.run_path(d + "_tk.py")
    if "guong" in E["THAN"]: ghi(E["THAN"], d + ".py", E["GHI"]); DD.kiem(runpy.run_path(d + ".py")["DON"]); print("DA GHI don/%s.py" % ten); sys.exit()
    D = nhin(E, noi(dict(E["THAN"])))
    if not DD.la_khong(D.get("the")): D = GT.dat_tay(D, E, E.get("HAT", (5, 0, 7)))          # tay khong: hai tay da co san goc khop, khong phai giai tay kiem
    ghi(D, d + ".py", E["GHI"]); DD.kiem(runpy.run_path(d + ".py")["DON"]); print("DA GHI don/%s.py" % ten)
