"""Giai chuyen dong tay phai + kiem cho mot don danh, theo khop nguoi that.

Dau vao: than, hong, chan, khien da dat khoa (THAN) va vai moc bat buoc (MOC): dinh lay da, diem cham, cuoi theo da.
May tim chuyen dong ton it suc nhat (luc quan tinh cua tay va cay kiem 1.56 kg tai vai, khuyu, co tay) ma van qua cac moc, trong gioi han khop:
khuyu 18..126 do, van cang tay -40..72, lech co tay -14..34, gap co tay +-30, nang tay theo DANG; canh luoi di dung huong chem; khong dam vao nguoi, khien, vat ao.
Moc: (khung, loai, gia tri, sai so). loai: tay (co tay, m) | luoi (huong mui kiem) | mui (mui kiem, m) | vmui (huong di cua mui) | tocmui (m/s) | khuyu (do gap) | van (do van cang tay) | canhtay (huong vai -> khuyu, trong nguc) | luoin, tayn (nhu luoi, tay nhung theo truc nguc; tayn tinh tu khop vai)
Tuy chon trong file thiet ke: NUT = cac khung dat nut dieu khien (mac dinh day 2 khung mot nut toi het theo da, roi 7 nut) ; DANG co the la [(khung, do), ...].
"""
from khung import *
import don_danh as DD

RAD = math.radians; G9 = np.array([0, 0, 9.81])
MS = [(-.105, .34), (0, .30), (.105, .24), (.25, .26), (.42, .20), (.60, .14), (.78, .08)]          # khoi luong kiem: (cach giua chuoi doc theo luoi m, kg)
SUC = dict(s=62., e=38., w=13.)          # suc khop vai, khuyu, co tay (Nm) de chuan hoa
GIOI_HAN = dict(khuyu=(3, 18, 126, 5.), van=(4, -40, 72, 8.), ut=(5, -14, 34, 5.), gap=(6, -30, 30, 6.)); XOAY_VAI = (-55, 85)          # (tham so, nho nhat, lon nhat, do mem) do
DANG_F, DANG = (0, 6, 12, 17, 20, 30, 44), (60, 66, 68, 74, 64, 50, 50)          # canh tay tren dang toi da bao nhieu do, theo khung
KHE_KHUYU = .075         # khuyu cach giap nguc it nhat (m)
TL = np.array([1, 1, 1, 60, 60, 25, 25.])

# ------------------------------------------------------------------ canh tay: 7 goc khop <-> tu the
_a, _b, _c = (GOC[k + "_r"] for k in ("upperarm", "lowerarm", "hand")); LU, LF = np.linalg.norm(_b - _a), np.linalg.norm(_c - _b)
_q = TAY["r"]["q"]; _h = don(_c - _b); _h = don(_h - _q * (_h @ _q)); HB = np.stack([_h, _q, np.cross(_h, _q)], 1)


def _rot(k, a):
    x, y, z = k[:, 0], k[:, 1], k[:, 2]; O = np.zeros_like(x); K = np.stack([O, -z, y, z, O, -x, -y, x, O], 1).reshape(-1, 3, 3); s, c = np.sin(a)[:, None, None], np.cos(a)[:, None, None]; return np.eye(3) + s * K + (1 - c) * K @ K


def tay(P, R5, ps, A):
    """P (T,7): xoay vai (vecto quay, rad, trong nguc), gap khuyu, van cang tay (+ = ngua), lech co tay (+ = ve phia ut), gap co tay, do. A: canh tay tren luc dau trong nguc."""
    v = P[:, :3]; a = np.linalg.norm(v, axis=1); M = R5 @ _rot(v / np.maximum(a, 1e-9)[:, None], a) @ A; d, n = M[:, :, 0], M[:, :, 1]; th = np.radians(P[:, 3]); f = d * np.cos(th)[:, None] + np.cross(n, d) * np.sin(th)[:, None]; e = ps + d * LU; w = e + f * LF
    ph, de, ep = np.radians(P[:, 4:7].T); K = _rot(f, ph) @ np.stack([f, -n, np.cross(f, -n)], 2); K = _rot(K[:, :, 1], de) @ K; K = _rot(K[:, :, 2], ep) @ K; return dict(d=d, n=n, f=f, e=e, w=w, R=K @ HB.T, s=ps)


def nguoc(G):
    """tu the da giai G -> (canh tay tren trong nguc, gap khuyu, van, lech ut, gap co tay)"""
    s, e, w = (G[k + "_r"][1] for k in ("upperarm", "lowerarm", "hand")); d, f = don(e - s), don(w - e); n = don(np.cross(d, f)); M = np.stack([f, -n, np.cross(f, -n)], 1).T @ G["hand_r"][0] @ HB; g = math.degrees
    return G["spine_05"][0].T @ np.stack([d, n, np.cross(d, n)], 1), g(math.acos(np.clip(d @ f, -1, 1))), g(math.atan2(-M[1, 2], M[2, 2])), g(math.asin(np.clip(M[0, 2], -1, 1))), g(math.atan2(-M[0, 1], M[0, 0]))


def bspl(F, K):
    """co so B-spline bac 3 tai F voi cac nut K"""
    k = np.r_[[K[0]] * 3, K, [K[-1]] * 3]; F = np.minimum(F, K[-1] - 1e-9); B = np.stack([(F >= k[i]) & (F < k[i + 1]) for i in range(len(k) - 1)], 1).astype(float)
    for p in (1, 2, 3): B = np.stack([((F - k[i]) / (k[i + p] - k[i]) * B[:, i] if k[i + p] > k[i] else 0) + ((k[i + p + 1] - F) / (k[i + p + 1] - k[i + 1]) * B[:, i + 1] if k[i + p + 1] > k[i + 1] else 0) + 0 * F for i in range(len(k) - 1 - p)], 1)
    return B


# ------------------------------------------------------------------ bai toan
class Bai:
    def __init__(s, D, moc, dang=DANG, khop=None, nang=None, nut=None, dau=None, cuoi=None):
        """khop: {ten khop: [(khung, nho nhat, lon nhat), ...]} gioi han rieng theo thoi gian; nang: [(khung, do), ...] canh tay tren phai nang IT NHAT bay nhieu; nut: khung dat nut; dau, cuoi: tu the (da giai) can khop o khung dau, cuoi (mac dinh the chien dau)"""
        s.n = D["n"]; s.moc = moc; Q = DD.goc_the(); s.F = np.arange(s.n * 4 + 1) / 4; s.dt = 1 / 120; E = {k: v for k, v in D.items() if k not in ("tay_r", "khuyu_r", "_ban_tay", "luoi", "canh", "xoan")}; s.Gs = [DD.the_o(Q, E, f)[1] for f in s.F]
        s.g = lambda k: (np.array([G[k][0] for G in s.Gs]), np.array([G[k][1] for G in s.Gs])); s.R5, s.p5 = s.g("spine_05"); s.ps = s.g("upperarm_r")[1]; s.dang = np.interp(s.F, *zip(*dang)) if np.ndim(dang) == 2 else np.interp(s.F, DANG_F[:-1] + (s.n,), dang); s.nang = np.interp(s.F, *zip(*(nang or [(0, 0)])))
        s.A, *_ = nguoc(Q["G"]); g = D["pha"]; s.pha = g; t = max(16, min(s.n - 4, int(math.ceil(g["theo"][1] / 2)) * 2)) if "theo" in g else s.n; s.B = bspl(s.F, np.unique(np.r_[np.arange(0, t + .1, 2), np.linspace(t, s.n, max(2, min(7, int((s.n - t) / 2.5) + 1)))] if nut is None else np.array(nut, float))); s.m = s.B.shape[1]; s.tu = np.arange(2, s.m - 2); s.kc = s.F[s.B.argmax(0)]; s.vat_can()
        a, b = (s._x(G or Q["G"]) for G in (dau, cuoi)); u = np.clip((np.arange(s.m) - 1) / (s.m - 3), 0, 1)[:, None]; s.C0 = a * (1 - u) + b * u          # duong nen: tu tu the dau sang tu the cuoi
        s.han = [(j, np.full(len(s.F), a), np.full(len(s.F), b), c) if t not in (khop or {}) else (j, *(np.interp(s.F, [k[0] for k in khop[t]], [k[i] for k in khop[t]]) for i in (1, 2)), c) for t, (j, a, b, c) in GIOI_HAN.items()]

    def _x(s, G):
        """7 goc khop cua tay phai trong tu the G"""
        M, *x = nguoc(G); R = M @ s.A.T; w, v = np.linalg.eigh((R + R.T) / 2); k = v[:, -1]; a = math.atan2(k @ np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2, (np.trace(R) - 1) / 2); return np.r_[k * a, x]

    def vat_can(s):
        g = s.g; Rp, pp = g("pelvis"); P = lambda k: g(k)[1]; z = np.array([0, 0, 1.]); L_ = lambda x: np.einsum("tij,j->ti", Rp, np.asarray(x) - GOC["pelvis"]) + pp; hd = g("head")
        s.nhong = [(P("spine_01"), s.p5, .185), (P("thigh_l"), P("calf_l"), .205), (P("calf_l"), P("foot_l"), .105), (P("thigh_r"), P("calf_r"), .135), (P("upperarm_l"), P("lowerarm_l"), .105), (P("lowerarm_l"), P("hand_l"), .095), (hd[1] + .09 * hd[0][:, :, 2], hd[1] + .12 * hd[0][:, :, 2], .165), (L_(VO_KIEM[0]), L_(VO_KIEM[1]), .05), (pp - .02 * z, pp - .30 * z, .24)]          # vien nhong (dau, cuoi, ban kinh)
        Rs, ps = g("shield_l"); s.kh = (Rs @ np.stack([KHIEN["u"], KHIEN["n"], np.cross(KHIEN["u"], KHIEN["n"])], 1), ps); s.ng = (s.R5, s.p5 + np.einsum("tij,j->ti", s.R5, np.array([0, -.010, 1.26]) - GOC["spine_05"]))

    def lun(s, X):
        """X (k, T, 3) -> do lun (m) vao tung vat can: cac vien nhong, khien, giap nguc"""
        o = []
        for a, b, r in s.nhong: d = b - a; t = np.clip(((X - a) * d).sum(-1) / (d * d).sum(-1), 0, 1); o.append(r - np.linalg.norm(X - a - d * t[..., None], axis=-1))
        R, p = s.kh; q = np.abs(np.einsum("tji,ktj->kti", R, X - p)) - (.40, .045, .285); o.append(.02 - (np.linalg.norm(np.maximum(q, 0), axis=-1) + np.minimum(q.max(-1), 0)))
        R, p = s.ng; q = np.einsum("tji,ktj->kti", R, X - p) / (.215, .20, .25); o.append((1 - np.linalg.norm(q, axis=-1)) * .20 + .015); return np.stack(o)

    def vt(s, X): return np.gradient(X, s.dt, axis=0)

    def luc(s, T):
        gt = lambda X: (lambda Y: (Y[2:] - 2 * Y[1:-1] + Y[:-2]) / s.dt ** 2)(np.concatenate([2 * X[:1] - X[1:2], X, 2 * X[-1:] - X[-2:-1]])); sh, e, w = T["s"], T["e"], T["w"]
        X = [(sh + (e - sh) * .46, 2.9), (e + (w - e) * .45, 2.1), (w + (T["g"] - w) * .8, .6)] + [(T["g"] + T["l"] * d, m) for d, m in MS]; f = [m * (gt(p) + G9) for p, m in X]; M = lambda c, i: sum(np.cross(p - c, q) for (p, _), q in zip(X[i:], f[i:]))
        return np.concatenate([M(sh, 0) / SUC["s"], M(e, 1) / SUC["e"], M(w, 2) / SUC["w"]], 1)

    def tinh(s, X):
        C = s.C0.copy(); C[s.tu] += X.reshape(len(s.tu), 7) * TL; P = s.B @ C; T = tay(P, s.R5, s.ps, s.A); R, w = T["R"], T["w"]; T.update(P=P, l=R @ KIEM["huong"], c=R @ DD.CANH, g=w + R @ (KIEM["tam"] - GOC["hand_r"]), mui=w + R @ (KIEM["mui"] - GOC["hand_r"])); return T

    def du(s, X, chi=False):
        """vecto sai so; chi=True: tra them tu the"""
        T = s.tinh(X); P, F, r = T["P"], s.F, []; tau = s.luc(T); r += [.088 * tau, .22 * np.gradient(tau, axis=0), .3 * np.maximum(0, np.abs(np.gradient(P[:, 4])) * 4 - 13) / 6, .02 * np.gradient(np.gradient(P[:, 3:], axis=0), axis=0)]
        r += [.5 * (np.maximum(0, P[:, j] - b) + np.maximum(0, a - P[:, j])) / c for j, a, b, c in s.han] + [.002 * P[:, 6], .01 * (P[:, 5] - 12) / 6]
        A = np.einsum("tji,tjk->tik", s.R5, np.stack([T["d"], T["n"]], 2)); d, n = A[:, :, 0], A[:, :, 1]; x, z = np.array([-1., 0, 0]), np.array([0, 0, -1.]); k = np.cross(z, d); c = d @ z; b = x * c[:, None] + np.cross(k, x) + k * (k @ x)[:, None] / (1 + c)[:, None]          # xoay doc truc canh tay tren
        T["xv"] = np.degrees(np.arctan2((np.cross(b, n) * d).sum(1), (b * n).sum(1))); T["dang"] = np.degrees(np.arccos(np.clip(c, -1, 1))); r += [.5 * (np.maximum(0, T["xv"] - XOAY_VAI[1]) + np.maximum(0, XOAY_VAI[0] - T["xv"])) / 8, .5 * np.maximum(0, T["dang"] - s.dang) / 6, .5 * np.maximum(0, s.nang - T["dang"]) / 6]
        v = s.vt(T["g"] + T["l"] * .62); u = v - T["l"] * (v * T["l"]).sum(1)[:, None]; un = np.maximum(np.linalg.norm(u, axis=1), 1e-6); co = (T["c"] * u).sum(1) / un; si = (np.cross(T["l"], T["c"]) * u).sum(1) / un; g = np.clip((un - 5) / 6, 0, 1) * ((F > s.pha["chem"][0] - 1) & (F < s.pha["theo"][1] - 1) if "chem" in s.pha else 0 * F); r += [.5 * g * si / math.sin(RAD(9)), 1.5 * g * np.maximum(0, .5 - co)]          # canh luoi di truoc
        T["lech"] = np.degrees(np.arccos(np.clip(co, -1, 1))); T["vm"] = np.linalg.norm(s.vt(T["mui"]), axis=1)
        V = s.lun(np.stack([T["g"] + T["l"] * .08 + T["c"] * d for d in (-.10, .10)] + [T["g"] + T["l"] * d for d in (-.12, .03, .16, .30, .44, .58, .72, .86)] + [T["w"], T["e"] * .35 + T["w"] * .65])); V[4:6, 10:] = 0; V[7:9, 10:] = 0; T["lun"] = V; T["khuyu"] = s.lun(T["e"][None])[-1, 0]; r += [np.maximum(0, V).max(0) / .03, np.maximum(0, .03 - T["mui"][:, 2]) / .02, .5 * np.maximum(0, T["khuyu"] + KHE_KHUYU) / .015]
        for f, k, gt, sai in s.moc:
            i = int(round(f * 4)); a = {"tay": lambda: T["w"][i], "luoi": lambda: T["l"][i], "mui": lambda: T["mui"][i], "vmui": lambda: don(s.vt(T["mui"])[i]), "khuyu": lambda: P[i, 3], "van": lambda: P[i, 4], "canhtay": lambda: s.R5[i].T @ T["d"][i], "luoin": lambda: s.R5[i].T @ T["l"][i], "tayn": lambda: s.R5[i].T @ (T["w"][i] - T["s"][i]), "tocmui": lambda: T["vm"][i]}[k](); r.append((np.atleast_1d(a) - (don(gt) if k in ("luoi", "vmui", "canhtay", "luoin") else gt)) / sai)
        r = np.concatenate([np.ravel(q) for q in r]); return (r, T) if chi else r

    def giai(s, hat=0, vong=45):
        """Levenberg-Marquardt tu mot diem xuat phat -> (nghiem, tong sai so)"""
        g = s.pha if "chem" in s.pha else dict(lay_da=(0, s.n * .3), chem=(0, s.n * .5), theo=(0, s.n * .7)); k = s.kc[s.tu]; R = np.random.default_rng(hat); X = (sum(np.exp(-((k - c) / w) ** 2)[:, None] * R.normal(0, .45, 7) for c, w in ((g["lay_da"][1] - 1, 3.5), (g["chem"][1] - 2, 3.), (g["theo"][1] - 3, 4.))) if hat else np.zeros((len(k), 7))).ravel(); r = s.du(X); f = r @ r; lam, h = .3, 1e-3
        for _ in range(vong):
            J = np.stack([(s.du(X + h * e) - r) / h for e in np.eye(len(X))], 1); A, g = J.T @ J, J.T @ r; tot = 0
            for _ in range(7):
                d = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-4), g); d *= min(1, .5 / np.abs(d).max()); q = s.du(X + d); fq = q @ q
                if fq < f: tot = f - fq; X, r, f = X + d, q, fq; lam = max(lam * .35, 1e-5); break
                lam *= 3.5
            if tot < 2e-4 * f: break
        return X, f


def khoa(s, X):
    """nghiem X -> khoa day tay_r, khuyu_r, _ban_tay (truc nguc, moi nua khung)"""
    T = s.du(X, True)[1]; ta, kh, bt, tr = [], [], [], None; r4 = lambda v: tuple(round(float(x), 4) for x in v)
    for i in range(0, len(s.F), 2):
        f = float(s.F[i]); f = int(f) if f == int(f) else f; R5 = s.R5[i]; w, e = T["w"][i] - T["s"][i], T["e"][i] - T["s"][i]; c = don(w); e = e - c * (e @ c); e = don(e) if np.linalg.norm(e) > 1e-4 else don(np.cross(T["n"][i], c)); q = DD._ra_q(R5.T @ T["R"][i]); q = -q if tr is not None and q @ tr < 0 else q; tr = q; ta.append((f, r4(R5.T @ w))); kh.append((f, r4(R5.T @ e))); bt.append((f, r4(q)))
    return dict(tay_r=ta, khuyu_r=kh, _ban_tay=bt)


def bang(s, X):
    T = s.du(X, True)[1]; P = T["P"]; print("khung | mui m/s | canh lech do | khuyu, van, lech ut, gap co tay | luoi-cang tay | nang tay | luoi | tay | mui | dam xuyen mm")
    for f in range(s.n + 1):
        i = f * 4; print("%2d | %4.1f | %3.0f | %4.0f %4.0f %4.0f %4.0f | %3.0f | %3.0f | %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f | %5.2f %5.2f %5.2f | %.0f" % (f, T["vm"][i], T["lech"][i] if T["vm"][i] > 5 else 0, *P[i, 3:7], math.degrees(math.acos(np.clip(T["l"][i] @ T["f"][i], -1, 1))), T["dang"][i], *T["l"][i], *T["w"][i], *T["mui"][i], max(0, T["lun"][:, :, i].max()) * 1000))


def bai(D, E):
    """bai toan cua mot file thiet ke, noi dung tu the dau / cuoi khai trong D["bat_dau"], D["ket_thuc"]"""
    return Bai(D, E["MOC"], E.get("DANG", DANG), E.get("KHOP"), E.get("NANG"), E.get("NUT"), *(DD.the_o(DD.goc_the(), DD.DON[D[k][0]], D[k][1])[1] if D.get(k) else None for k in ("bat_dau", "ket_thuc")))


def dat_tay(D, E, hat=(5, 0, 7)):
    """D (khoa than, chan, khien), E (file thiet ke: MOC, DANG, KHOP) -> D them khoa day cua tay phai. Giai tu vai diem xuat phat, lay ban ton it suc nhat."""
    s = bai(D, E); K = [s.giai(h) for h in hat]; X = min(K, key=lambda k: k[1])[0]; bang(s, X); print("GIAI TAY: tong sai so tu %d diem xuat phat (cang gan nhau cang chac):" % len(K), " ".join("%.2f" % f for _, f in K))
    return {**{k: v for k, v in D.items() if k not in ("khuyu_r", "luoi", "canh", "xoan")}, **khoa(s, X)}
