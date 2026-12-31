"""Bien ban thiet ke don danh (don/<ten>_tk.py) thanh khoa day (don/<ten>.py) cho don_danh.py.

  python chay.py thiet_ke_don.py danh_nhe_1      -> sinh lai don/danh_nhe_1.py va in so do

Sua dong tac thi sua file _tk.py, KHONG sua tay file sinh ra. File thiet ke gom:
  THAN  cac khoa than, chan, khien (giong DON trong don_danh.py)
  TAY   (khung, do lech co tay phai so voi khop vai, truc the gioi, met) ; None = the chien dau
  LUOI  (khung, huong mui kiem, truc the gioi) ; mat_chem(goc cheo, goc quet) = huong nam trong mat phang chem
  LAT   cho phep van / gap co tay bao nhieu do khi may tu chon goc xoay canh luoi
  NHIN  (khung, (mat quay trai +, ngua len +) do): giu mat nhin doi thu
Nhan vat nhin ve -Y, ben trai la +X, z len tren.
"""
import sys, os, runpy, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import don_danh as DD
from khung import *


def trong_duong(K, F):
    """duong bac ba lien tuc toi dao ham bac hai qua cac khoa, dung yen o hai dau"""
    t = np.array([k for k, _ in K], float); y = np.array([v for _, v in K], float); n = len(t); h = np.diff(t); d = np.diff(y, axis=0) / h[:, None]; A = np.zeros((n, n)); b = np.zeros_like(y); A[0, 0] = A[-1, -1] = 1
    for i in range(1, n - 1): A[i, i - 1], A[i, i], A[i, i + 1] = h[i], 2 * (h[i - 1] + h[i]), h[i - 1]; b[i] = 3 * (h[i] * d[i - 1] + h[i - 1] * d[i])
    m = np.linalg.solve(A, b); ra = []
    for f in F: i = min(n - 2, max(0, int(np.searchsorted(t, f, side="right") - 1))); u = (f - t[i]) / h[i]; ra.append((2*u**3-3*u**2+1)*y[i] + (u**3-2*u**2+u)*h[i]*m[i] + (3*u**2-2*u**3)*y[i+1] + (u**3-u**2)*h[i]*m[i+1])
    return np.array(ra)


def mat_chem(goc_cheo, th, nang=0.):
    """huong luoi trong mat phang chem: th = 0 thang truoc, -90 phai tren, 90 trai duoi; nang = ngua mui len (do)"""
    a, t, n = map(math.radians, (goc_cheo, th, nang)); F = np.array([0, -math.cos(n), math.sin(n)]); U = np.array([math.cos(a), 0, -math.sin(a)]); U = don(U - F * (U @ F)); return math.cos(t) * F + math.sin(t) * U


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


def doi(E):
    Q = DD.goc_the(); D = dict(E["THAN"]); n = D["n"]; c0, c1 = D["pha"]["chem"][0] - 1, D["pha"]["theo"][0] + 3
    FT = sorted(set(list(np.arange(0, n + 1, 1.)) + list(np.arange(c0, c1 + .1, .5))))
    vai = lambda f: DD.the_o(Q, D, f)[1]
    v0 = (Q["R"] @ Q["tay_r"], Q["R"] @ Q["luoi"]); TA = [(f, v0[0] if v is None else v) for f, v in E["TAY"]]; LU = [(f, v0[1] if v is None else don(v)) for f, v in E["LUOI"]]
    a, l = trong_duong(TA, FT), trong_duong(LU, FT); tay, luoi = [], []
    for f, x, y in zip(FT, a, l):
        R = vai(f)["spine_05"][0]; r = lambda v, k: tuple(round(float(z), k) for z in R.T @ v); g = int(f) if f == int(f) else float(f)
        tay.append((g, None if f in (0, n) else r(x, 3))); luoi.append((g, None if f in (0, n) else r(don(y), 3)))
    D["tay_r"], D["luoi"] = tay, luoi; return D


def lat(E, D):
    """chon goc xoay quanh luoi moi khoa bang quy hoach dong: canh luoi di dau khi chem nhanh, co tay it gap va it van nhat, lat deu -> D["xoan"]"""
    C = dict(canh=12., gap0=22., gap=12., van0=12., van1=40., van=16., muot=9., **{}); C.update(E.get("LAT", {})); Q = DD.goc_the(); FT = [f for f, _ in D["luoi"]]; D0 = {k: v for k, v in D.items() if k not in ("canh", "xoan")}; n = D["n"]; h = np.array([GOC["hand_r"], KIEM["huong"]]); B = np.radians(np.arange(-180, 180, 3)); S_ = []; rx = np.zeros(len(FT))
    for vong in range(2):
        Gx = {}
        def G_(f, x):
            T, _ = DD.the_o(Q, D0, f); T["tay"] = dict(r=xoay(KIEM["huong"], x)); return giai(T)
        S_ = []
        for i, f in enumerate(FT):
            fx = lambda g: float(np.interp(g, FT, rx)) if vong else 0.
            e = .25; a, b = max(0, f - e), min(n, f + e); g0 = G_(f, 0.); ga, gb = G_(a, rx[i]), G_(b, rx[i]); u = (DD.tren_kiem(gb, DD.GIUA) - DD.tren_kiem(ga, DD.GIUA)) * 30 / (b - a); S_.append((f, g0, u))
        N = len(FT); R0 = [g["hand_r"][0] for _, g, _ in S_]; L_ = [R @ KIEM["huong"] for R in R0]; ref = [R0[0]]
        for i in range(1, N):        # khung doi chieu truot theo luoi, khong tu xoay
            k = np.cross(L_[i - 1], L_[i]); g = math.degrees(math.atan2(np.linalg.norm(k), L_[i - 1] @ L_[i])); ref.append((xoay(k, g) if g > 1e-4 else np.eye(3)) @ ref[-1])
        gx = lambda A, B_, l: math.atan2(np.cross(A @ DD.CANH, B_ @ DD.CANH) @ l, (A @ DD.CANH) @ (B_ @ DD.CANH)); nat = [gx(ref[i], R0[i], L_[i]) for i in range(N)]; K = np.zeros((N, len(B)))
        for i, (f, g, u) in enumerate(S_):
            v = np.linalg.norm(u); up = u - L_[i] * (u @ L_[i]); we = min(1, max(0, (v - 5) / 9)) if D["pha"]["chem"][0] <= f <= D["pha"]["theo"][1] + 1 else 0
            for j, b in enumerate(B):
                R = xoay(L_[i], math.degrees(b)) @ ref[i]; x, w = DD.xoan_tay({"lowerarm_r": g["lowerarm_r"], "hand_r": (R, g["hand_r"][1])}); x = (x - Q["xoan0"] + 180) % 360 - 180; c = (max(0, w - C["gap0"]) / C["gap"]) ** 2 + (max(0, abs(x - C["van0"]) - C["van1"]) / C["van"]) ** 2 + .15 * ((x - C["van0"]) / 40) ** 2
                if we: a = R @ DD.CANH; c += we * (math.degrees(math.acos(max(-1, min(1, a @ don(up))))) / C["canh"]) ** 2
                K[i, j] = c
        j0, j1 = (int(np.argmin(abs((B - nat[i] + math.pi) % math.tau - math.pi))) for i in (0, N - 1)); K[0] = 1e9; K[0, j0] = 0; K[-1] = 1e9; K[-1, j1] = 0; T = K[0].copy(); tu = []; dB = np.degrees((B[None] - B[:, None] + math.pi) % math.tau - math.pi)
        for i in range(1, N): df = FT[i] - FT[i - 1]; M_ = T[:, None] + (dB / df / C["muot"]) ** 2 * df + K[i][None] * df; tu.append(M_.argmin(0)); T = M_.min(0)
        j = [j1]
        for t in tu[::-1]: j.append(int(t[j[-1]]))
        y = np.unwrap(B[j[::-1]]); y[0] += (nat[0] - y[0] + math.pi) % math.tau - math.pi; y[-1] += (nat[-1] - y[-1] + math.pi) % math.tau - math.pi
        for _ in range(3):        # lam min
            z = y.copy()
            for i in range(1, N - 1): a, b = FT[i] - FT[i - 1], FT[i + 1] - FT[i]; z[i] = .5 * y[i] + .5 * (y[i - 1] * b + y[i + 1] * a) / (a + b)
            y = z
        rx = np.degrees((y - np.array(nat) + math.pi) % math.tau - math.pi); rx[0] = rx[-1] = 0
    D["xoan"] = [(f, round(float(x), 1)) for f, x in zip(FT, rx)]; D.pop("canh", None); return D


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
    D = lat(E, nhin(E, doi(E))); ghi(D, d + ".py", E["GHI"]); DD.kiem(runpy.run_path(d + ".py")["DON"]); print("DA GHI don/%s.py" % ten)
