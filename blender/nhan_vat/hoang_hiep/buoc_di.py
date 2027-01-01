"""Bo tinh buoc chan cho cac dong tac lap (di, chay): goc dui, goi, ban chan theo nhip buoc nguoi that -> duong di cua ban chan, do cao hong. Ban chan cham dat thi dung im tuyet doi.
Pha p: 0 = luc ban chan do cham dat, 1 = lan cham dat sau. Bang goc: [(p, do)]; dui = goc dui so voi phuong thang dung (+ ra truoc), goi = goc gap goi, ban = goc nhac got so voi mat dat (+ got cao, - mui vech)."""
import math, numpy as np, don_danh as DD
from khung import *
LD, LC = np.linalg.norm(GOC["calf_l"] - GOC["thigh_l"]), np.linalg.norm(GOC["foot_l"] - GOC["calf_l"])


def vong(K, p):
    """noi suy muot bang goc lap lai theo chu ky 1"""
    K = [(a, np.atleast_1d(np.asarray(v, float))) for a, v in K if a < 1]; return DD.cong(_keo(K), p % 1)


_L = {}
def _keo(K):
    k = tuple((a, tuple(v)) for a, v in K)
    if k not in _L: _L[k] = [(a + i, v) for i in (-1, 0, 1) for a, v in K]
    return _L[k]


def song(n, *truc):
    """kenh lap: moi truc = (goc, bien do 1 nhip / vong, khung dinh, bien do 2 nhip / vong, khung dinh)"""
    s = lambda f, g=0, a=0, p=0, b=0, q=0: g + a * math.cos(2 * math.pi * (f - p) / n) + b * math.cos(4 * math.pi * (f - q) / n)
    return [(f, tuple(round(s(f % n, *t), 5) for t in truc)) for f in range(-1, n + 2)]


def truc_ban(s, h, yaw):
    """co chan lech bao nhieu so voi cho dat khi nhac got h do quanh uc ban chan (h < 0: quanh got)"""
    a, b = GOC["foot_" + s], GOC["ball_" + s]; N = goc3(z=yaw); t = (b if h >= 0 else V(a[0], a[1] + .055, 0)) * (1, 1, 0) + (0, 0, b[2] if h >= 0 else 0); return N @ (t - a) + N @ goc3(x=h) @ (a - t) + V(0, 0, 0)


def dat_co_chan(s, co, h, yaw):
    """co = vi tri that cua khop co chan, h = goc nhac got -> gia tri (x, y, cao, goc mui chan) cho khoa chan_s"""
    p = V(*co) - truc_ban(s, h, yaw); return (round(float(p[0]), 4), round(float(p[1]), 4), round(float(p[2] - GOC["foot_" + s][2]), 4), yaw)


def buoc_chan(D, dui, goi, ban, tru, pha=dict(l=0., r=.5), ngang=dict(l=.085, r=-.085), yaw=dict(l=6, r=-6), hong_z=None, nhin=dict(l=(.06, -1, 0), r=(-.06, -1, 0)), mem=2, nhac=0., in_=True):
    """D = dict co n, dich, hong (z chua can dung), pelvis... -> D them chan_l/r, got_l/r, goi_l/r va do cao hong khop voi chan tru. tru = phan chu ky ban chan cham dat; ngang = cho dat chan theo chieu ngang; nhac = nhac them ban chan luc vung toi (m) neu mui chan quet san."""
    n = D["n"]; Q = DD.goc_the("khong"); d = V(*D["dich"], 0); yw = lambda s, p: yaw[s]; E = {k: v for k, v in D.items() if k in ("hong", "pelvis")}
    def khop(f): T = Q["T"]; X = T["xoay"].get("pelvis", np.eye(3)) @ goc3(*DD.cong(E["pelvis"], f)) if "pelvis" in E else T["xoay"].get("pelvis", np.eye(3)); o = GOC["pelvis"] + V(*T["hong"]) + DD.cong(E["hong"], f); return {s: o + X @ (GOC["thigh_" + s] - GOC["pelvis"]) for s in "lr"}
    def chan(s, p): a, b = math.radians(float(vong(dui, p)[0])), math.radians(float(vong(goi, p)[0])); return V(0, -math.sin(a) * LD - math.sin(a - b) * LC, -math.cos(a) * LD - math.cos(a - b) * LC)          # co chan tinh tu hong, mat phang doc
    h = lambda p: float(vong(ban, p)[0])
    # do cao hong: chan tru quyet dinh, lam muot bang 2 nhip + 4 nhip / vong
    if hong_z is None:
        A, B = [], []; H0 = [(f, (v[0], v[1], 0.)) for f, v in D["hong"]]; E["hong"] = H0
        for i in range(4 * n):
            f = i / 4; J = khop(f)
            for s in "lr":
                p = (f / n - pha[s]) % 1
                if p <= tru: z = GOC["foot_" + s][2] + truc_ban(s, h(p), yaw[s])[2] - chan(s, p)[2] - J[s][2]; w = 4 * math.pi * f / n; A.append([1, math.cos(w), math.sin(w)] + ([math.cos(2 * w), math.sin(2 * w)] if mem > 2 else [])); B.append(z)
        c, *_ = np.linalg.lstsq(np.array(A), np.array(B), rcond=None); z = lambda f: float(c @ ([1, math.cos(4 * math.pi * f / n), math.sin(4 * math.pi * f / n)] + ([math.cos(8 * math.pi * f / n), math.sin(8 * math.pi * f / n)] if mem > 2 else [])))
    else: z = hong_z
    ha = 0.; H0 = D["hong"]
    for _ in range(3):          # chan tru khong duoc voi qua tam: ha hong vua du
        D["hong"] = E["hong"] = [(f, (v[0], v[1], round(z(f % n) - ha, 4))) for f, v in H0]; du = 0.
        for s in "lr":
            f0 = pha[s] * n; f1 = f0 + tru * n; vt = lambda f: khop(f % n)[s] + d * math.floor(f / n); y = ((vt(f0) + chan(s, 0) - truc_ban(s, h(0), yaw[s]))[1] + (vt(f1) + chan(s, tru) - truc_ban(s, h(tru), yaw[s]))[1]) / 2
            for i in range(int(tru * n * 2) + 1): f = f0 + i / 2; J = vt(f); a = V(ngang[s], y, GOC["foot_" + s][2]) + truc_ban(s, h((f - f0) / n), yaw[s]); r = .996 * (LD + LC); x = math.hypot(J[0] - a[0], J[1] - a[1]); du = max(du, J[2] - a[2] - math.sqrt(max(0., r * r - x * x)))
        ha += du
    for s in "lr":
        # cho dat chan: trung binh giua luc cham va luc roi dat de hai dau deu khop
        f0 = pha[s] * n; f1 = f0 + tru * n; vt = lambda f: khop(f % n)[s] + d * math.floor(f / n); a0 = vt(f0) + chan(s, 0) - truc_ban(s, h(0), yaw[s]); a1 = vt(f1) + chan(s, tru) - truc_ban(s, h(tru), yaw[s]); y = (a0[1] + a1[1]) / 2; P = V(ngang[s], y, GOC["foot_" + s][2]); K, G = [], []
        if in_: print("chan %s: cham dat (%.3f, %.3f), cho dat lech giua luc cham va luc roi %.0f mm (gan 0 la toc do khop goc chan)" % (s, *P[:2], (a1[1] - a0[1]) * 1000))
        for i in range(-4, 2 * n + 5):
            f = i / 2; p = (f - f0) / n; k = math.floor(p + 1e-9); p -= k; g = h(p)
            if p <= tru + 1e-9: v = (P[0] + d[0] * k, P[1] + d[1] * k, 0.)
            else:
                u = (p - tru) / (1 - tru); c = vt(f) + chan(s, p) - truc_ban(s, g, yaw[s]); L0, L1 = P + d * k - (a1 + d * k), P + d * (k + 1) - (a0 + d * (k + 1)); w = DD.muot(u); L0[0] = L1[0] = 0; c = c + L0 * (1 - w) + L1 * w; x = P[0] + math.sin(math.pi * u) * (-.02 if s == "l" else .02); v = (x + d[0] * (k + w), c[1], max(0., c[2] - GOC["foot_" + s][2] + nhac * math.sin(math.pi * u) ** 2))
            f = int(f) if f == int(f) else f; K.append((f, (round(float(v[0]), 4), round(float(v[1]), 4), round(float(v[2]), 4), yaw[s]))); G.append((f, round(g, 2)))
        D["chan_" + s], D["got_" + s] = K, G; D["goi_" + s] = [(0, nhin[s]), (n, nhin[s])]
    if in_: x = [v[2] for _, v in D["hong"]]; print("hong len xuong %.0f mm, thap nhat %.3f (da ha %.0f mm cho chan tru voi toi)" % ((max(x) - min(x)) * 1000, min(x), ha * 1000))
    return D


def chan_goc(D, s, f, dui, goi, ban, ra=0., yaw=None):
    """Chan tren khong tai khung f theo goc nguoi that: dui (do, + ra truoc), goi (do gap), ban = goc ban chan so voi mat ngang (+ mui chuc), ra = dang ra ngoai (do) -> ((x, y, cao, yaw) cho chan_s, got). D phai co san hong va pelvis."""
    Q = DD.goc_the(D.get("the", "chien")); T = Q["T"]; X = T["xoay"].get("pelvis", np.eye(3)) @ (goc3(*DD.cong(D["pelvis"], f)) if "pelvis" in D else np.eye(3)); o = GOC["pelvis"] + V(*T["hong"]) + DD.cong(D["hong"], f); J = o + X @ (GOC["thigh_" + s] - GOC["pelvis"]); k = 1 if s == "l" else -1; a, b = math.radians(dui), math.radians(goi)
    if yaw is None: F = T["ban_chan"][s]; yaw = round(math.degrees(math.atan2(F[1, 0], F[0, 0])), 1)
    c = J + goc3(y=-k * ra) @ V(0, -math.sin(a) * LD - math.sin(a - b) * LC, -math.cos(a) * LD - math.cos(a - b) * LC); return dat_co_chan(s, c, ban, yaw), ban
