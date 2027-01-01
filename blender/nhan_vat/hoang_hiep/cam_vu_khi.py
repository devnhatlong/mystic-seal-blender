"""Di, chay khi CAM kiem va khien (Di, Chay, ChayNhanh): muon nguyen chan, hong, nhip cua dong tac tay khong cung toc do, chi thay hai tay, nguc, dau.
Nho vay hai bo (tay khong / cam vu khi) luon cung so khung, cung quang duong, cung luc cham dat de hoa vao nhau trong Unreal. Sua dang chan thi sua file tay_khong_*_tk.py roi sinh lai ca hai."""
import os, runpy, math, numpy as np, don_danh as DD


def muon(file, ten, **thay):
    """Khoa THAN cua don/<file>_tk.py -> khoa cua ban cam vu khi; thay = cac kenh moi."""
    U = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "don", file + "_tk.py"))["THAN"]; D = {k: v for k, v in U.items() if k not in ("ngon_l", "ngon_r")}; D.update(ten=ten, cam=True, **thay); giu_dau(D, U); return D


def giu_dau(D, U):
    """Co va dau bu lai phan nguc xoay khac ban tay khong: mat nhin dung huong nhu ban tay khong o moi khung."""
    Q = DD.goc_the("khong"); n = D["n"]; C = {b: [] for b in ("neck_01", "head")}; huong = lambda K, f: DD.the_o(Q, K, f)[1]["head"][0]; E = {k: v for k, v in D.items() if k != "cam"}
    for f in range(n):
        H = huong(U, f); c = {b: np.array(DD.cong(U[b], f), float) for b in C}
        for _ in range(12):
            R = huong({**E, **{b: [(f, c[b])] for b in C}}, f); M = R.T @ H; e = np.degrees([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / 2
            for b, w in (("neck_01", .4), ("head", .6)): c[b] += w * e
        for b in C: C[b].append(tuple(round(float(x), 3) for x in c[b]))
    for b in C: D[b] = [(f, C[b][f % n]) for f in range(-1, n + 2)]
