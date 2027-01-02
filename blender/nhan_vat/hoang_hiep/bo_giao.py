"""Bo dong tac cam GIAO DAI TN_Giao_*, dung chung cho moi nhan vat tren bo xuong Manny.

  python chay.py bo_giao.py                    -> sinh lai moi dong tac trong bo nay (don/tn_giao_*.py)
  python chay.py bo_giao.py TN_Giao_Don1       -> chi sinh lai may dong tac nay, kem bang so do

Muon chinh: the thu nam trong THU va CAM, tung dong tac nam trong ham cung ten. KHONG sua tay cac file don/tn_giao_*.py.
Nhan vat nhin ve -Y, ben trai la +X, z len tren, 30 khung / giay. Than va chan viet bang khoa nhu bo_dam.py (hong, chau, nguc, vai_*, chan_*, nhin). Hai tay khong dat rieng ma dat CAY GIAO:
  giao : (khung, moc, (x, y, z), (ngang, len), cho phai, cho trai). (x, y, z) = tam long ban tay phai tren can giao (m), tinh tu moc: "H" = ngay duoi khop hong, truc the gioi, z tu mat dat; "Y" = khop nguc, chi xoay ngang theo nguc; "T" = nhu "Y" va goc ngang cua huong mui cung tinh tu huong nguc dang nhin; "N" = khop nguc theo truc nguc; "V" = khop vai phai, truc the gioi; "W" = khop vai phai, xoay ngang theo nguc; "S" = mat dat noi bat dau.
         giao co the la ham(khung, tu the) -> (moc, (x, y, z), (ngang, len) hoac vecto huong, cho phai, cho trai).
         (ngang, len) = huong mui giao (do): ngang + = sang trai (vao trong), len + = ngua len; qua 90 = mui vong ra sau lung. cho phai / cho trai = moi tay nam cach chuoi bao nhieu met: khac nhau giua hai khoa thi can giao truot trong tay do.
  khuyu_r, khuyu_l : (khung, huong khuyu) theo truc nguc bo phan cui ("Y"). tay_trai : (khung, 0..1) 1 = tay trai nam can giao, 0 = tay trai cua than goc. lan : (khung, do) xoay luoi quanh truc can giao.
  None = gia tri cua the thu. May tu tim cach dat hai ban tay (xoay quanh can, khuyu cao thap) sao cho co tay nam trong tam nguoi that va doi it nhat giua hai khung."""
import sys, os, math
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import don_danh as DD, bo_dam as BD, bo_tn as BT
from khung import *
from bo_tn import mat_nhin, kenh_the, tap_tin, tr, v_, eu, C, nua
from buoc_di import chan_goc, dat_co_chan
from bo_dam import _khoa, ngang_
P_ = "TN_Giao_"; GOC_ = "khong_tn"

# ================================================================== the thu: nguoi nghieng ben trai ra truoc, tay phai giu cuoi can sat hong, tay trai do giua can, mui nham nguc doi thu
THU = dict(hong=(.0, .030, -.085), chau=(4, 0, -21), nguc=(8, 0, -9), vai_l=(0, 2), vai_r=(0, 0), chan_l=((.150, -.400), 0, -10, 0), chan_r=((-.215, .235), 0, -58, 10),
           tay_l=BD.THU["tay_l"], tay_r=BD.THU["tay_r"])
CAM = dict(giao=("Y", (-.240, -.008, -.325), (4.5, 12.), .52, .97), khuyu_r=(-.45, .60, -.80), khuyu_l=(.30, .20, -1))          # tay truoc: khuyu xuong canh suon, chi hoi khep; cang tay dua vao giua nguoi, ban tay cao giua nguc va bung
MANG = 1.05          # cam mot tay thi nam o diem can bang
BD.THU, BD.GIU, TT = THU, P_ + "ChienDau", {}          # TT: ten -> trang thai cay giao tung khung, de dong tac khac noi vao


# ================================================================== dat hai ban tay len can giao
TRUC, TAM = dict(r=KIEM["huong"], l=QUAI["huong"]), {s: o + TAY[s]["q"] * GIAO["day"] - GOC["hand_" + s] for s, o in dict(r=KIEM["tam"], l=QUAI["tam"]).items()}; CS = {s: khung3(TRUC[s], TAY[s]["h"]).T for s in "lr"}
NTH, PHI = 72, np.arange(-90, 91, 10.); TH = np.arange(NTH) * 360. / NTH
def huong(y, p): y, p = math.radians(y), math.radians(p); return V(math.sin(y) * math.cos(p), -math.cos(y) * math.cos(p), math.sin(p))
def xoay_x(a): a = np.radians(np.atleast_1d(a)); c, s, o, i = np.cos(a), np.sin(a), np.zeros(len(a)), np.ones(len(a)); return np.stack([np.stack([i, o, o], -1), np.stack([o, c, -s], -1), np.stack([o, s, c], -1)], -2)
def chuyen_truc(a, b):
    """Phep xoay ngan nhat dua huong a toi huong b."""
    k = cheo(a, b); l = np.linalg.norm(k); return np.eye(3) if l < 1e-9 else xoay(k, math.degrees(math.atan2(l, a @ b)))


_n = lambda x: x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)
_d = lambda a, b: np.sum(a * b, -1)
def the_tay(s, S, R5, g, B, khuyu, th, ph):
    """Moi cach dat ban tay s len can giao tai diem g: th = goc xoay quanh can, ph = goc xoay khuyu quanh duong vai - co tay -> dict (co tay, huong khuyu, R, ba goc co tay, gia)."""
    R = np.einsum("ij,tjk,kl->til", B, xoay_x(th), CS[s]); w = g - R @ TAM[s]; v = w - S; L = np.linalg.norm(v, axis=-1, keepdims=True); M_ = (LU + LF) * .992; w = S + v * np.minimum(1, M_ / L); thieu = np.maximum(0, L[:, 0] - M_); e = _n(w - S); L = np.minimum(L, M_)
    k = np.broadcast_to(don(khuyu), e.shape); k = _n(k - e * _d(k, e)[:, None]); m = np.cross(e, k); a = np.radians(ph); K = k[:, None] * np.cos(a)[None, :, None] + m[:, None] * np.sin(a)[None, :, None]          # (th, ph, 3)
    x = (LU ** 2 - LF ** 2 + L ** 2) / (2 * L); h = np.sqrt(np.maximum(LU ** 2 - x ** 2, 0)); E = S + (e * x)[:, None] + K * h[:, None]; u, f = _n(E - S), _n(w[:, None] - E); kk = 1 if s == "l" else -1
    H, Q, T = (np.broadcast_to((R @ TAY[s][c])[:, None], f.shape) for c in "hqt"); n = np.cross(u, f) * kk; n = _n(n - f * _d(n, f)[..., None]); p = _n(np.cross(f, T)) * kk
    up = np.degrees(np.arctan2(_d(np.cross(n, p), f), _d(n, p))) * kk; gap = np.degrees(np.arcsin(np.clip(_d(H, p), -1, 1))); ng = np.degrees(np.arcsin(np.clip(_d(H, _n(np.cross(f, p)) * -kk), -1, 1))); q = lambda x, a, b: np.maximum(0, np.maximum(a - x, x - b))
    un = u @ R5; gia = .5 * (up / 75) ** 2 + (gap / 42) ** 2 + ((ng + 5) / 20) ** 2 + (ph[None] / 38) ** 2 * .6 + (q(up, -78, 78) / 6) ** 2 + (q(gap, -56, 64) / 5) ** 2 + (q(ng, -31, 21) / 4) ** 2 + (q(un[..., 1], -2, .66) / .05) ** 2 + (q(un[..., 0] * kk, -.56, 2) / .05) ** 2 + (thieu[:, None] / .01) ** 2 + (np.maximum(0, .42 - _d(H, f)) / .06) ** 2          # so hang cuoi: goc that giua ban tay va cang tay <= 65 do (gap, ng tinh bang arcsin nen ban tay gap nguoc 170 do van ra 10)
    return dict(w=w, K=K, R=R, E=E, goc=np.stack([up, gap, ng], -1), gia=gia, thieu=thieu, gapk=np.degrees(np.arccos(np.clip(_d(u, f), -1, 1))))


def than_cach(G, P):
    """Khoang cach (m) tu cac diem P toi mat than nguoi (bung nguc, hong, dau, dui): am = lun vao."""
    m = np.full(P.shape[:-1], 9.)
    for a, b, ra, rb in (("spine_01", "spine_05", .155, .120), ("pelvis", "spine_01", .165, .125), ("spine_05", "neck_01", .150, .110)):
        R, o = G[a]; L = G[b][1] - o; l = np.linalg.norm(L); q = P - o; t = q @ L / l; x = (q - np.clip(t, 0, l)[..., None] * L / l) @ R; m = np.minimum(m, (np.sqrt((x[..., 0] / ra) ** 2 + (x[..., 1] / rb) ** 2 + (np.maximum(0, np.maximum(-t, t - l)) / rb) ** 2) - 1) * rb)
    for s in "lr":
        for a, b, r in (("thigh_" + s, "calf_" + s, .078), ("calf_" + s, "foot_" + s, .055)): A, D_ = G[a][1], G[b][1] - G[a][1]; t = np.clip((P - A) @ D_ / (D_ @ D_), 0, 1); m = np.minimum(m, np.linalg.norm(P - A - t[..., None] * D_, axis=-1) - r)
    R, o = G["head"]; return np.minimum(m, np.linalg.norm(P - o - R @ V(0, -.02, .09), axis=-1) - .115)


def duong_tot(Gia, dau, cuoi, mem=(1.0, .9)):
    """Chon chuoi (th, ph) ton it nhat qua moi khung (quy hoach dong), th di vong tron; dau / cuoi = (th, ph) bat buoc hoac None."""
    n, a, b = Gia.shape; i = np.arange(a); dt = np.minimum((i[:, None] - i) % a, (i - i[:, None]) % a) * 360. / a; Ct, Cp = mem[0] * (dt / 11) ** 2, mem[1] * ((PHI[:, None] - PHI) / 9) ** 2
    def chot(k, o):
        if o is None: return 0.
        x = np.abs((TH - o[0] + 180) % 360 - 180); return 1e4 * ((x[:, None] / 5) ** 2 + ((PHI - o[1]) / 10)[None] ** 2)
    V_ = Gia[0] + chot(0, dau); lui = []
    for k in range(1, n):
        X = V_[None] + Ct[:, :, None]; i1 = X.argmin(1); Y = X.min(1); Z = Y[:, None] + Cp[None]; j1 = Z.argmin(2); W = Z.min(2); lui.append((i1, j1)); V_ = W + Gia[k] + (chot(k, cuoi) if k == n - 1 else 0.)
    x, y = np.unravel_index(V_.argmin(), V_.shape); D = [(x, y)]
    for i1, j1 in reversed(lui): y2 = j1[x, y]; x2 = i1[x, y2]; x, y = x2, y2; D.append((x, y))
    D = D[::-1]; t = np.degrees(np.unwrap(np.radians([TH[x] for x, _ in D]))); return t, np.array([PHI[y] for _, y in D])


def lam_min(x, sig, a0=None, a1=None):
    """Lam min chuoi so, giu dung hai dau (a0, a1)."""
    r = int(3 * sig + 1); g = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sig ** 2)); g /= g.sum(); n = len(x)
    if a0 is not None: x = x + (a0 - x[0]) * np.maximum(0, 1 - np.arange(n) / 3.)
    if a1 is not None: x = x + (a1 - x[-1]) * np.maximum(0, 1 - np.arange(n)[::-1] / 3.)
    l, h = (2 * x[0] - x[r:0:-1] if n > r else np.full(r, x[0])), (2 * x[-1] - x[-2:-r - 2:-1] if n > r else np.full(r, x[-1])); y = np.convolve(np.r_[l, x, h], g, "valid"); return y


LUI = .10
VKH = dict(ten="giao", trai=None, canh=None, long_phai=6.)          # vu khi dang giai. bo_katana.py dung lai bo giai nay cho katana: trai = cho tay trai co dinh so voi tay phai (m, am = phia chuoi), canh = {r, l} huong canh luoi trong tung ban tay
def lui(r, l): d = LUI * DD.muot(min(1., max(0., (.86 - r) / .24))); return r - d, l - d          # nam hai tay thi ca hai tay lui ve phia chuoi; mang mot tay thi giu diem can bang
def cam(D, S, tam=3):
    """D = than va chan (the tay khong nao cung duoc); S = dict(giao, khuyu_r, khuyu_l, tay_trai, lan, dau, cuoi, hoa) -> D them hai tay va cay giao."""
    Q = DD.goc_the(D["the"]); n, lap = D["n"], bool(D.get("lap")); F = list(range(-1, n + 2)) if lap else list(range(n + 1)); D = {k: v for k, v in D.items() if k not in ("bam_l", "bam_r", "diem_l", "diem_r", "cui_l", "cui_r", "long_l", "long_r", "cam")}
    gk, c0 = S["giao"], CAM["giao"]; lui_ = lui if any(v > 0 for _, v in S.get("tay_trai", [(0, 1.)])) else (lambda r, l: (r, l)); gk = gk if callable(gk) else [(f, *v[:3], *((v[3], v[4]) if f == 0 and S.get("dau") and not m else lui_(*v[3:]))) for f, m, v in [(f, v[0] is None, c0 if v[0] is None else v) for f, *v in gk]]; bay = S.get("bay", lambda f: 0.)
    K_ = {s: [(f, CAM["khuyu_" + s] if v is None else v) for f, v in S.get("khuyu_" + s, [(0, None)])] for s in "lr"}; W = [(f, v) for f, v in S.get("tay_trai", [(0, 1.)])]; LN = S.get("lan", [(0, 0.)]); w_ = lambda f: float(_khoa(W, f)[0])
    dau, cuoi, hoa, dau0 = (TT[S[k][0]][S[k][1]] if S.get(k) else None for k in ("dau", "cuoi", "hoa", "dau0")); nh = S["hoa"][2] if hoa else 0
    def diem(G, f, m, p):
        if m == "H": o = G["pelvis"][1]; return V(o[0], o[1], bay(f)) + v_(*p)
        if m in "YT": return G["spine_05"][1] + ngang_(G) @ v_(*p)
        if m == "N": return G["spine_05"][1] + G["spine_05"][0] @ v_(*p)
        if m == "V": return G["upperarm_r"][1] + v_(*p)
        if m == "W": return G["upperarm_r"][1] + ngang_(G) @ v_(*p)
        return v_(*p)
    def giao(G, f):
        q = f % n if lap else f
        if callable(gk): m, p, a, r, l = gk(q, G); r, l = lui_(r, l); g = diem(G, q, m, p); a = np.asarray(a, float)
        else: g = _khoa([(x, diem(G, q, m, p)) for x, m, p, *_ in gk], q); yw = math.degrees(math.atan2(*(ngang_(G) @ V(0, -1, 0))[:2] * V(1, -1))); a = _khoa([(x, (a[0] + yw, a[1]) if m == "T" else a) for x, m, _, a, *_ in gk], q); r, l = _khoa([(x, (r, l)) for x, *_, r, l in gk], q)
        d = huong(*a) if len(a) == 2 else don(a); self_a[f] = tuple(float(x) for x in a) if len(a) == 2 else (math.degrees(math.atan2(d[0], -d[1])), math.degrees(math.asin(d[2])))
        if hoa and q < nh: u = DD.muot(q / nh); H = TT[S["hoa"][0]][min(S["hoa"][1] + int(q), max(TT[S["hoa"][0]]))]; o = TT[S["hoa"][0]][S["hoa"][1]]["goc"]; g = (H["g"] - o) * (1 - u) + g * u; d = don(H["d"] * (1 - u) + d * u); r = H["rt"] * (1 - u) + r * u; l = H["l"] * (1 - u) + l * u
        rt_[f] = float(r)          # cho cam truoc khi chan chuoi: dong tac noi sau lay so nay, khong thi bi chan hai lan, chuoi hong khoi dat 2 cm
        if d[2] > .17 and VKH["ten"] == "giao": z = max(.05, (g[2] - .004) / d[2]); r = z - .03 * math.log1p(math.exp(min(40., (z - r) / .03))) if z - r < .3 else r          # chuoi cham dat thi can truot len trong long ban tay, khong chui xuong dat
        return g, d, float(r), float(l)
    the = dict(D); self_a, rt_ = {}, {}; vong = [DD.v3(DD.dich_goc(D)) * ((f - f % n) / n) if lap else v_(0, 0, 0) for f in F]          # lap vong: khung ngoai 0..n-1 thuoc vong truoc / sau, lech dung mot doan duong di
    for lan in range(tam):
        X = [(G, *giao(G, f)) for f in F for G in [DD.the_o(Q, the, f % n if lap else f)[1]]]; KQ = {}
        tc = V(0, 0, 1) if abs(X[0][2][2]) < .8 else V(0, -1, 0); B = [khung3(X[0][2], tc)]          # khung truc di theo can giao, khong tu xoay quanh can
        for a, b in zip(X, X[1:]): B.append(khung3(b[2], tc) if lap else chuyen_truc(a[2], b[2]) @ B[-1])
        R5 = [x[0]["spine_05"][0] for x in X]; Rn = [np.eye(3) if S.get("the_gioi") else ngang_(x[0]) for x in X]; g, d, r, l = ([x[i] for x in X] for i in (1, 2, 3, 4)); ra = {}
        for s in "rl":
            kh = [don(Rn[i] @ v_(*_khoa(K_[s], F[i] % n if lap else F[i]))) for i in range(len(F))]; Sh = [x[0]["upperarm_" + s][1] for x in X]
            if s == "l" and VKH["trai"] is not None: P = [ra["r"][i]["g"] + d[i] * VKH["trai"] for i in range(len(F))]; l = [x + VKH["trai"] for x in r]
            elif s == "l":          # tay trai: cho nam tu truot dan toi cho voi toi, khong gan tay phai qua
                P = []
                for i in range(len(F)):
                    gp = ra["r"][i]["g"]; t = l[i] - r[i]; M_ = (LU + LF) * .97; q = gp - Sh[i]; b = q @ d[i]; c = b * b - (q @ q - M_ ** 2); hi = -b + math.sqrt(c) if c > 0 else -b; t = max(.14, min(t, hi)); P.append(gp + d[i] * t); l[i] = r[i] + t
            else: P = g
            T = [the_tay(s, Sh[i], R5[i], P[i], B[i], kh[i], TH, PHI) for i in range(len(F))]; Gia = np.array([t["gia"] for t in T]); cach = np.array([than_cach(X[i][0], T[i]["E"]) for i in range(len(F))]); Gia += (np.maximum(0, .045 - cach) / .02) ** 2
            if VKH["canh"]:          # luoi kiem: ban tay phai xoay quanh can theo huong canh luoi; ban tay trai khoa theo dung canh luoi do
                if s == "r": Ec = canh_luoi(S, X, g, d, [f % n if lap else f for f in F], lap)
                a_ = CS[s] @ VKH["canh"][s]; a_ = math.degrees(math.atan2(a_[2], a_[1])); U = [B[i].T @ (Ec[i][0] if s == "r" else ra["r"][i]["R"] @ VKH["canh"]["r"]) for i in range(len(F))]; U = np.array([math.degrees(math.atan2(u[2], u[1])) - a_ for u in U])
                Gia += (((TH[None] - U[:, None] + 180) % 360 - 180) ** 2 * (np.array([c[1] for c in Ec]) if s == "r" else np.full(len(F), 1 / 7. ** 2))[:, None])[:, :, None]
            if s == "r" and VKH["long_phai"]: Gia += VKH["long_phai"] * np.array([(np.maximum(0, .10 - T[i]["R"] @ TAY["r"]["q"] @ R5[i][:, 0]) / .5) ** 2 for i in range(len(F))])[:, :, None]          # long ban tay phai luon quay vao phia nguoi, khong lat ra ngoai
            if s == "l" and W: Gia *= np.array([max(.02, w_(f % n if lap else f)) for f in F])[:, None, None]
            def neo(o, i):
                if o is None or s not in o["R"]: return None
                Y = B[i].T @ o["R"][s] @ CS[s].T; t = math.degrees(math.atan2(Y[2, 1], Y[1, 1])); w = o["g" + s] - o["goc"]; w = P[i] - o["R"][s] @ TAM[s]; e = don(w - Sh[i]); k0 = don(kh[i] - e * (kh[i] @ e)); k1 = don(o["k" + s] - e * (o["k" + s] @ e)); return t, math.degrees(math.atan2(cheo(k0, k1) @ e, k0 @ k1))
            N0, N1 = neo(dau or hoa or dau0, 0), neo(cuoi, len(F) - 1)
            if s == "l": N0, N1 = (o if q and q["hai"] else None for o, q in ((N0, dau or hoa or dau0), (N1, cuoi)))
            if lap: m = Gia[1:n + 1]; t, p = (x[n:2 * n] for x in duong_tot(np.concatenate([m] * 3), None, None)); t, p = vong_min(t), vong_min(p)          # tinh ba vong, lay vong giua cho khop dau cuoi
            else:
                t, p = duong_tot(Gia, N0, N1); a0, a1 = (o and o[0] + 360 * round((t[j] - o[0]) / 360) for o, j in ((N0, 0), (N1, -1))); t = lam_min(t, 1.5, a0, a1); p = lam_min(p, 1.8, N0 and N0[1], N1 and N1[1])
            ra[s] = []
            for i, f in enumerate(F):
                q = the_tay(s, Sh[i], R5[i], P[i], B[i], kh[i], t[i:i + 1], p[i:i + 1]); w, k, R, gc = q["w"][0], q["K"][0, 0], q["R"][0], q["goc"][0, 0]; gr = w + R @ TAM[s]; ra[s].append(dict(g=gr, w=w, k=k, R=R, goc=gc, thieu=float(q["thieu"][0]), khuyu=float(q["gapk"][0, 0]), cach=float(than_cach(X[i][0], q["E"])[0, 0])))
                wl = 1. if s == "r" else w_(f % n if lap else f); KQ.setdefault("diem_" + s, []).append((f, tr(w + vong[i]))); KQ.setdefault("cui_" + s, []).append((f, tr(R5[i].T @ k))); KQ.setdefault("long_" + s, []).append((f, tr(np.r_[R @ TAY[s]["h"], R @ TAY[s]["q"]]))); b0 = DD.cong(DD._du(D["ban_" + s], Q["ban_" + s]), f) if "ban_" + s in D else Q["ban_" + s]; KQ.setdefault("ban_" + s, []).append((f, tr(np.asarray(b0, float) * (1 - wl) + gc * wl)))
                KQ.setdefault("bam_" + s, []).append((f, wl)); (s == "r" and VKH["ten"] == "giao") and KQ.setdefault("giao", []).append((f, tr((r[i], _khoa(LN, f % n if lap else f)[0]))))
        the = {**D, **KQ}
    for s in "lr":          # kenh dung im thi hai khoa la du
        for k in ("bam_" + s, "giao"):
            if k not in the: continue
            K = the[k]
            if max(np.abs(np.subtract(a[1], K[0][1])).max() for a in K) < 1e-6: the[k] = [K[0], K[-1]]
    gd = DD.duong_goc(the, DD.tho(the)) if not lap else None; TT[D["ten"]] = {f: dict(a=self_a[f], g=ra["r"][i]["g"] + vong[i], d=d[i], r=r[i], rt=rt_[f], l=l[i], R={s: ra[s][i]["R"] for s in "lr"}, gr=ra["r"][i]["g"] + vong[i], gl=ra["l"][i]["g"] + vong[i], kr=ra["r"][i]["k"], kl=ra["l"][i]["k"], hai=w_(f % n if lap else f) > .99, goc=DD.v3(gd[f]) if gd is not None else DD.v3(DD.dich_goc(the)) * (f / n), so={s: ra[s][i] for s in "lr"}, G=X[i][0]) for i, f in enumerate(F) if 0 <= f <= n}
    if VKH["ten"] != "giao": the[VKH["ten"]] = True
    return the


def canh_luoi(S, X, g, d, F, lap):
    """Canh luoi phai quay ve dau o tung khung -> [(huong, do chat 1 / do^2)]. S["canh"](khung, tu the) neu co thi lay thang; trong cac nhat chem S["nhat"] = [(f0, f1)...] canh luoi di truoc theo duong kiem; con lai song kiem ngua ve phia nguoi, co tay duoc xoay thoai mai."""
    if S.get("canh"): return [S["canh"](f, x[0]) for f, x in zip(F, X)]
    p = np.array([a + b * .6 for a, b in zip(g, d)]); v = np.gradient(p, axis=0) * 30; k = np.exp(-np.arange(-2, 3) ** 2 / 1.6); k /= k.sum(); v = np.stack([np.convolve(np.pad(v[:, i], 2, "edge"), k, "valid") for i in range(3)], 1); ra = []
    for f, x, d_, v_i in zip(F, X, d, v):
        q = v_i - d_ * (v_i @ d_); t = np.linalg.norm(q); e0 = cheo(ngang_(x[0]) @ V(1, 0, 0), d_); w = max([DD.muot(min(1., max(0., min((f - a + 1.5) / 1.5, (b + 1.5 - f) / 1.5)))) for a, b in S.get("nhat", [])] + [0.]) * min(1., max(0., (t - 2.5) / 3.))
        e = e0 * (1 - w) + (q / max(t, 1e-6)) * w; e = e - d_ * (e @ d_); ra.append((don(e), (1 - w) / 26. ** 2 * min(1., np.linalg.norm(e0)) + w / 7. ** 2))
    return ra


def vong_min(x, sig=1.6):
    """Lam min chuoi so lap vong: x = gia tri khung 0..n-1 -> khung -1..n+1."""
    r = 6; k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sig ** 2)); k /= k.sum(); y = np.convolve(np.r_[x[-r:], x, x[:r]], k, "valid"); return np.r_[y[-1], y, y[0], y[1]]


# ================================================================== than va chan
def than_goc(ten, doi=False):
    """Muon nguyen than, chan, nhip cua mot dong tac da co (ca bo cam kiem lan tay khong). doi=True: ghi lai tung khung theo the GOC_ ca khi goc la bo tay khong (de sua them bang them_, ve_dung), kem tay trai."""
    E = DD.DON[ten]
    if DD.la_khong(E.get("the", "chien")) and not doi: return {k: v for k, v in E.items() if k not in ("bat_dau", "ket_thuc", "hoa_dau")}
    the = E.get("the", "chien"); Q = DD.goc_the(the); B = DD.goc_the(GOC_)["T"]; I = np.eye(3); n = E["n"]; lap = bool(E.get("lap")); D = {k: E[k] for k in ("ten", "n", "lap", "pha", "dich", "goc", "cao", "roi", "dat", "bot", "vo_dai", "vo_nang", "nen_l", "nen_r") if k in E}; D["the"] = GOC_
    if "tien" in E: D["dich"] = (0, -E["tien"])
    for f in range(-1, n + 2) if lap else range(n + 1):
        T = DD.the_o(Q, E, f)[0]; K = dict(hong=np.asarray(T["hong"], float) - B["hong"])
        for b in DD.THAN: K[b] = eu(B["xoay"].get(b, I).T @ T["xoay"].get(b, I)) if b[:4] != "clav" else v_(0, 0, 0)
        for s in "lr": R = T["ban_chan"][s]; y, h = math.degrees(math.atan2(R[1, 0], R[0, 0])), math.degrees(math.atan2(R[2, 1], R[2, 2])); K["chan_" + s] = v_(*dat_co_chan(s, T["co_chan"][s], h, y)); K["got_" + s] = v_(h); K["goi_" + s] = don(v_(*T["goi"][s]))
        if doi and DD.la_khong(the):
            for k in (a + b for a in ("canh", "ban", "ngon") for b in ("_l", "_r")): K[k] = DD.cong(DD._du(E[k], Q[k]), f) if k in E else Q[k]
        for k, x in K.items(): D.setdefault(k, []).append((f, tr(x)))
    return D


def them_(D, **K):
    """Cong them vao cac kenh da ghi tung khung: ten kenh = ham(khung) -> cac so cong vao."""
    return {**D, **{k: [(f, tr(np.asarray(v, float) + np.asarray(h(f), float))) for f, v in D[k]] for k, h in K.items()}}


def ve_dung(D, f0, f1, l, r, nhac=.032):
    """Dua doan cuoi cua mot dong tac ve dung khung 0 cua dang dung tha long: than va tay trai doi dan trong f0..f1, moi chan nhac len dat lai trong khoang rieng (l, r)."""
    B = {**than_goc("TN_TayKhong_DungTho"), **tay_trai_cua("TN_TayKhong_DungTho", 0)}; n = D["n"]; o = DD.v3(DD.dich_goc(D)); D = dict(D)
    for k in [k for k in D if k in B and isinstance(D[k], list) and k not in ("bam_l", "bam_r")]:
        c = np.asarray(DD.cong(B[k], 0), float); a = np.asarray(DD.cong(D[k], n), float); c = c + (o if k == "hong" else (o[0], o[1], 0, 0) if k[:5] == "chan_" else 0); x0, x1 = (f0, f1) if k[-2:] not in ("_l", "_r") or k[:4] in ("canh", "ban_", "ngon", "clav") else l if k[-1] == "l" else r
        D[k] = [(f, tr(np.asarray(v, float) + (c - a) * u + ((0, 0, nhac * math.sin(math.pi * min(1., max(0., (f - x0) / (x1 - x0)))) ** 1.5, 0) if k[:5] == "chan_" else 0))) for f, v in D[k] for u in [DD.muot(min(1., max(0., (f - x0) / (x1 - x0))))]]
    return D


def tay_trai_cua(ten, f):
    """Tay trai cua mot dong tac tay khong o khung f, lam tay trai truoc / sau khi nam can giao."""
    E = DD.DON[ten]; Q = DD.goc_the(E["the"]); return {k: [(0, tr(v)), (1, tr(v))] for k in ("canh_l", "ban_l", "ngon_l") for v in [DD.cong(DD._du(E[k], Q[k]), f) if k in E else Q[k]]}


def nga(D): return BT.mat_nhin(them_(D, pelvis=lambda f: (2., 0, 0), spine_01=lambda f: (2.5, 0, 0), spine_03=lambda f: (2.5, 0, 0), spine_05=lambda f: (2., 0, 0)), 0., -2.)          # cam vu khi chay: nguoi do toi them 9 do, mat van nhin ngang


def mot_tay(ten, goc, vai, huong_, khuyu=(-.45, .9, -.2), no=MANG, lac=.35, ca=None, sua=None, **them):
    """Mang giao bang mot tay theo than cua dong tac `goc`: vai = cho long ban tay phai tinh tu khop vai phai (truc the gioi, met), lac = giu lai bao nhieu phan nhip vung tay cua dong tac goc, huong_(f) = (ngang, len)."""
    D = {**than_goc(goc), "ten": P_ + ten, **them}; D = sua(D) if sua else D; Q = DD.goc_the(D["the"]); E = DD.DON[goc]; n = D["n"]; co = "canh_r" in E or "bam_r" in E
    H = [DD.the_o(Q, E, f)[1] for f in range(n + 1)] if co and lac else None; X = np.array([g["hand_r"][1] - g["upperarm_r"][1] for g in H]) if H else np.zeros((n + 1, 3)); tb = X[:-1].mean(0) if H else X[0]; h = huong_ if callable(huong_) else lambda f: huong_; v = vai if callable(vai) else lambda f: vai
    return cam(D, dict(giao=lambda f, G: ("V", tuple(v_(*v(f)) + lac * (X[int(f)] - tb) * (1, 1, .6)), h(f), no, no + .6), khuyu_r=[(0, khuyu)], tay_trai=[(0, 0.)], **(ca or {})))


def hai_tay(ten, n, tien, K, dau=None, hoa=None, cuoi=True, mo=None, **them):
    """Don danh, the thu: than va chan viet bang khoa nhu bo_dam.dam, hai tay theo cay giao."""
    nang = them.pop("nang", None); lap = them.pop("lap", False); vung = them.pop("vung", None); D = BD.dam(P_ + ten, n, tien, {k: v for k, v in K.items() if k not in ("giao", "khuyu_r", "khuyu_l", "tay_trai", "lan", "nhat", "canh")}, them.pop("pha", None), lap, dau, None if cuoi else "tha", hoa, nang, **{k: v for k, v in them.items() if k != "trai"})
    if "trai" in them: D.update(tay_trai_cua(*them["trai"]))
    if mo: D.update(mo_tay(mo))
    if vung: a = D["canh_l"][0][1]; D["canh_l"] = [(f, a if x is None else x) for f, x in vung]          # duong vong cua tay trai khi chua nam / vua buong can giao: dua ra truoc roi moi cham can, khong xuyen qua bung
    S = {k: K[k] for k in ("giao", "khuyu_r", "khuyu_l", "tay_trai", "lan", "nhat", "canh") if k in K}; S.update(dau=dau, hoa=hoa, bay=nang or (lambda f: 0.))
    if cuoi and not lap: KHO[BD.GIU]; S["cuoi"] = (BD.GIU, 0)
    if not cuoi: KHO[P_ + "DungTho"]; S["cuoi"] = NGHI("DungTho")          # het dong tac tay phai phai dung khit dang dung tha long
    if not (dau or hoa or lap): KHO[BD.GIU]; S["dau0"] = (BD.GIU, 0)
    if dau: o = TT[dau[0]][dau[1]]; d = o["d"]; g0 = next(a for a in [S["giao"]]); q = o["a"]; S["giao"] = [(0, "S", tuple(o["g"] - o["goc"]), q, o["rt"], o["l"])] + [x for x in g0 if x[0] > 0]
    return cam(D, S)


class Kho(dict):
    def __missing__(s, t): s[t] = dict(BO)[t](); return s[t]
KHO = BD.KHO = Kho()


# ================================================================== the thu
def chien_dau():
    """Dung thu, nhun nhe; mui giao luon giu huong ve doi thu. Khung 0 dung bang the thu."""
    n = 60; c = lambda f, lan=1, d=0.: math.cos(2 * math.pi * lan * (f - d) / n) - math.cos(2 * math.pi * lan * d / n); F = range(-1, n + 2); H, a, g = THU["hong"], THU["chau"], THU["nguc"]; m, p, h, r, l = CAM["giao"]
    K = dict(hong=[(f, (H[0] + .008 * c(f, 1, 8), H[1] + .008 * c(f, 1, 20), H[2] + .007 * c(f, 2, 3))) for f in F], chau=[(f, (a[0], a[1] - .6 * c(f, 1, 11), a[2] + .9 * c(f, 1, 14))) for f in F], nguc=[(f, (g[0] + .7 * c(f, 2, 8), 0, g[2] + .8 * c(f, 1, 19))) for f in F],
             giao=[(f, m, (p[0], p[1] + .005 * c(f, 1, 24), p[2] + .005 * c(f, 2, 9)), (h[0] + .5 * c(f, 1, 30), h[1] + .7 * c(f, 2, 12)), r, l) for f in F])
    return hai_tay("ChienDau", n, 0., K, lap=True, dich=(0, 0))


def dung_tho():
    """Dung tha long: chong giao thang dung canh chan phai, tay phai nam ngang nguc, khuyu gap; than va tay trai nhu dung tay khong."""
    D = {**than_goc("TN_TayKhong_DungTho"), "ten": P_ + "DungTho"}; return cam(D, dict(giao=lambda f, G: ("S", DUNG["p"], DUNG["h"], DUNG["no"], DUNG["no"] + .5), khuyu_r=[(0, DUNG["khuyu"])], tay_trai=[(0, 0.)]))
DUNG = dict(p=(-.325, -.300, 1.305), h=(0., 88.5), no=1.40, khuyu=(-.6, .6, -.6))


DUNG_K = ("S", DUNG["p"], DUNG["h"], DUNG["no"], DUNG["no"] + .5)          # khoa giao cua dang dung
NGHI = lambda ten, f=0: (P_ + ten, f)


def ve_dung_tho():
    """Het danh: tay phai tuot can giao ve diem can bang, mui giao nang len, dung giao thang canh chan; tay trai buong can, hai chan buoc ve dang dung tha long."""
    n = 30; B = BD.THU
    K = dict(hong=[(0, None), (6, (-.010, .014, -.078)), (15, (.006, .0, -.040)), (26, (0, 0, -.004)), (n, (0, 0, 0))], chau=[(0, None), (8, (3, 0, -13.6)), (21, (.5, 0, -0.6)), (n, (0, 0, 0))], nguc=[(0, None), (9, (7, 0, -3.8)), (23, (.5, 0, 0)), (n, (0, 0, 0))],
        vai_l=[(0, None), (12, (0, 0)), (n, (0, 0))], vai_r=[(0, None), (12, (0, 0)), (n, (0, 0))], nhin=[(0, (0, -2)), (n, (0, -2))],
        giao=[(0, *[None] * 5), (4, "Y", (-.250, .020, -.262), (5., 13.), .52, 1.02), (10, "V", (-.140, -.090, -.370), (5., 28.), .78, 1.14), (15, "V", (-.175, -.205, -.240), (14., 58.), .98, 1.40), (21, "S", (-.345, -.290, 1.300), (2., 84.), 1.12, 1.50), (26.5, *DUNG_K), (n, *DUNG_K)], khuyu_r=[(0, None), (20, DUNG["khuyu"]), (n, DUNG["khuyu"])], tay_trai=[(0, 1.), (4, 1.), (14, 0.), (n, 0.)],
        chan_l=[(0, None), (3, None), (7.5, (.255, -.345), .028, 8, 10), (12.5, "tha"), (n, "tha")], chan_r=[(0, None), (12.5, None), (16.5, (-.285, .110), .030, -42, 18), (22, "tha"), (n, "tha")])
    return hai_tay("VeDungTho", n, 0., K, cuoi=False, trai=("TN_TayKhong_DungTho", 0), mo=[(0, 9.1), (10, 9.1), (18, 10.95), (n, 10.95)], vung=[(0, (38, 26, 0, 70)), (10, (38, 26, 0, 70)), (22, None), (n, None)])


# ================================================================== mang giao bang mot tay: di, chay, cau thang, ngoi rinh, nhay, lan
BUONG = (-.175, -.085, -.505)          # cho long ban tay phai tinh tu khop vai khi mang giao: tay buong, khuyu hoi gap ra sau
song = lambda f, n, b, d, l=1: b * math.cos(2 * math.pi * l * (f - d) / n)
def di(): return mot_tay("Di", "TN_TayKhong_Di", BUONG, lambda f: (3. + song(f, 32, 1.2, 10), 7. + song(f, 32, 1.1, 4, 2)), lac=.30)
def chay(): return mot_tay("Chay", "TN_TayKhong_Chay", (-.165, -.120, -.425), lambda f: (3. + song(f, 22, 1.6, 6), 8. + song(f, 22, 1.6, 3, 2)), lac=.28, sua=nga)
def chay_nhanh(): return mot_tay("ChayNhanh", "TN_TayKhong_ChayNhanh", (-.165, -.100, -.410), lambda f: (3. + song(f, 18, 2., 5), 7. + song(f, 18, 1.8, 2, 2)), lac=.28, sua=nga)
def len_bac(): return mot_tay("LenBac", "TN_TayKhong_LenBac", (-.170, -.185, -.420), lambda f: (3. + song(f, 32, 1., 10), 26. + song(f, 32, 1.1, 4, 2)), lac=.30)
def xuong_bac(): return mot_tay("XuongBac", "TN_TayKhong_XuongBac", BUONG, lambda f: (3. + song(f, 30, 1., 10), -6. + song(f, 30, 1.1, 4, 2)), lac=.30)
def chay_len_bac(): return mot_tay("ChayLenBac", "TN_TayKhong_ChayLenBac", (-.165, -.120, -.425), lambda f: (3. + song(f, 18, 1.6, 6), 30. + song(f, 18, 1.6, 3, 2)), lac=.28)
def chay_xuong_bac(): return mot_tay("ChayXuongBac", "TN_TayKhong_ChayXuongBac", (-.165, -.070, -.450), lambda f: (3. + song(f, 18, 1.6, 6), -5. + song(f, 18, 1.6, 3, 2)), (-.15, .95, -.35), lac=.28)
THAP = (-.170, -.020, -.395); K_THAP = (-.40, .95, .05)          # ngoi rinh: can giao nam ngang sat duoi hong
def ngoi(): return mot_tay("Ngoi", "TN_TayKhong_Ngoi", THAP, lambda f: (4. + song(f, 120, .5, 20), 5. + song(f, 120, .6, 50, 2)), K_THAP, lac=.5)
def ngoi_di(): return mot_tay("NgoiDi", "TN_TayKhong_NgoiDi", THAP, lambda f: (4. + song(f, 28, 1., 8), 5. + song(f, 28, .8, 4, 2)), K_THAP, lac=.35)


def doi_the(ten, goc, dau, cuoi, giao, khuyu=None, trai=None, sua=None, **them):
    """Dong tac noi hai tu the (ngoi xuong, dung day, gio len do...): than muon cua `goc`, cay giao theo khoa; dau, cuoi = (ten, khung) tu the hai dau."""
    KHO[dau[0]]; kl = them.pop("khuyu_l_", None); D = {**(sua or (lambda D: D))(than_goc(goc)), "ten": P_ + ten, "bat_dau": dau, **them}; n = D["n"]
    if cuoi: KHO[cuoi[0]]; D["ket_thuc"] = cuoi
    o = [(0, TT[dau[0]][dau[1]])] + ([(n, TT[cuoi[0]][cuoi[1]])] if cuoi else []); k = [(f, "S", tuple(x["g"] - x["goc"] + (0 if f == 0 else DD.v3(DD.dich_goc(D)))), x["a"], x["rt"], x["l"]) for f, x in o]
    if "canh_l" not in D: D.update(tay_trai_cua("TN_TayKhong_DungTho", 0))
    return cam(D, dict(giao=sorted(k + giao, key=lambda x: x[0]), khuyu_r=khuyu or [(0, DUNG["khuyu"])], tay_trai=trai or [(0, 0.)], dau=dau, cuoi=cuoi, **({"khuyu_l": [(0, kl)]} if kl else {})))


def ngoi_xuong(): return doi_the("NgoiXuong", "TN_TayKhong_NgoiXuong", NGHI("DungTho"), NGHI("Ngoi"), [(2.6, "S", (-.355, -.290, 1.190), (4., 81.), 1.10, 1.7), (5.5, "V", (-.190, -.190, -.245), (12., 62.), .93, 1.70), (11, "V", (-.175, -.060, -.390), (4., 16.), MANG, 1.65)], [(0, DUNG["khuyu"]), (12, K_THAP)], sua=lambda D: {**D, **{k: [(f, tr(DD.cong(D[k], np.interp(f, *w)))) for f, _ in D[k]] for s, w in (("l", ((-1, 0, 6.5, 19, 21), (-1, 0, 9.5, 19, 21))), ("r", ((-1, 0, 6, 13, 19, 21), (-1, 0, 2.2, 13, 19, 21)))) for k in ("chan_" + s, "got_" + s, "goi_" + s)}})
def dung_day(): return doi_the("DungDay", "TN_TayKhong_DungDay", NGHI("Ngoi"), NGHI("DungTho"), [(7, "V", (-.175, -.070, -.385), (4., 18.), MANG, 1.65), (14.5, "V", (-.190, -.195, -.230), (14., 62.), 1.00, 1.70), (20, "S", (-.350, -.290, 1.290), (3., 83.), 1.10, 1.70)], [(5, K_THAP), (18, DUNG["khuyu"])])


CO = dict(chan_l=(-.075, -.135, .120, 6.), chan_r=(.065, .030, .045, -14.))          # cong them vao ban chan luc dang roi: khep lai, chan trai co len truoc, chan phai duoi ra sau
def co_chan_(D, w, dua=0.):
    """w(f) = 0..1: bao nhieu phan dang co chan; dua = bien do dua chan nguoc nhau (m)."""
    return them_(D, chan_l=lambda f: np.array(CO["chan_l"]) * w(f) + (0, song(f, 30, dua, 6), song(f, 30, dua * .6, 0), 0), chan_r=lambda f: np.array(CO["chan_r"]) * w(f) - (0, song(f, 30, dua, 6), song(f, 30, dua * .6, 0), 0), spine_05=lambda f: (song(f, 30, 1.6 * (dua > 0), 10), 0, song(f, 30, 1.8 * (dua > 0), 22)))
TREN = ((-.205, -.130, -.395), lambda f: (5. + song(f, 30, 1.5, 24), 30. + song(f, 30, 2.5, 20)))
def tren_khong():
    D = {**co_chan_(than_goc("TN_TrenKhong"), lambda f: 1., .030), "ten": P_ + "TrenKhong", "canh_l": [(f, tr((14 + song(f, 30, 4, 4), 46 + song(f, 30, 4, 10), -4, 58 + song(f, 30, 5, 14)))) for f in range(-1, 32)], "ban_l": [(0, (-14., -4., 0.)), (30, (-14., -4., 0.))]}
    return cam(D, dict(giao=lambda f, G: ("V", tuple(v_(*TREN[0]) + (0, song(f, 30, .008, 8), song(f, 30, .012, 20))), TREN[1](f), MANG, 1.65), tay_trai=[(0, 0.)]))
def noi_roi(D, w, f):
    """Nhu co_chan_, nhung o khung f phai trung dung khung 0 cua vong roi (co ca doan dua chan)."""
    q = KHO[P_ + "TrenKhong"]; B = than_goc("TN_TrenKhong"); d = {k: np.asarray(DD.cong(q[k], 0), float) - np.asarray(DD.cong(B[k], 0), float) for k in ("chan_l", "chan_r", "spine_05")}
    return them_(D, **{k: (lambda g, x=x: x * w(g)) for k, x in d.items()})
def tay_trai_bay(n, B): return dict(canh_l=[(f, tr(x)) for f, x in B], ban_l=[(0, (-14., -4., 0.)), (n, (-14., -4., 0.))])


def nhay_len():
    KHO[P_ + "TrenKhong"]; a = DD.cong(DD._du(DD.DON["TN_TayKhong_DungTho"]["canh_l"], DD.goc_the(GOC_)["canh_l"]), 0); e = DD.cong(KHO[P_ + "TrenKhong"]["canh_l"], 0)
    return doi_the("NhayLen", "TN_NhayLen", NGHI("DungTho"), NGHI("TrenKhong"), [(4, "V", (-.140, -.250, -.110), (1., 82.), 1.24, 1.7), (9, "V", (-.190, -.205, -.220), (15., 62.), 1.14, 1.65), (16, "V", (-.170, -.140, -.350), (4., 42.), MANG, 1.65)], [(0, DUNG["khuyu"]), (12, (-.45, .9, -.2))], sua=lambda D: noi_roi(D, lambda f: DD.muot(min(1., max(0., (f - 20) / 18))), 38), **tay_trai_bay(38, [(0, a), (4, (-16, 30, 0, 46)), (8, (18, 36, -4, 64)), (15, (24, 44, -6, 74)), (22, (20, 47, -6, 68)), (38, e)]))


def tiep_dat():
    KHO[P_ + "TrenKhong"]; b = DD.cong(DD._du(DD.DON["TN_TayKhong_DungTho"]["canh_l"], DD.goc_the(GOC_)["canh_l"]), 0); a = DD.cong(KHO[P_ + "TrenKhong"]["canh_l"], 0)
    return doi_the("TiepDat", "TN_TiepDat", NGHI("TrenKhong"), NGHI("DungTho"), [(4, "V", (-.205, -.130, -.400), (5., 26.), MANG, 1.65), (9, "V", (-.200, -.120, -.400), (5., 24.), MANG, 1.65), (15.5, "V", (-.190, -.195, -.230), (15., 58.), 1.02, 1.65), (20.5, "S", (-.345, -.290, 1.300), (2., 84.), 1.12, 1.7), (25.5, *DUNG_K)], [(0, (-.45, .9, -.2)), (18, DUNG["khuyu"])], sua=lambda D: noi_roi(D, lambda f: max(0., 1 - f / 2.), 0), **tay_trai_bay(30, [(0, a), (2.5, (16, 48, -4, 58)), (6.5, (26, 42, 0, 50)), (10, (26, 38, 2, 50)), (18, (6, 30, 2, 46)), (26, b), (30, b)]))


def tiep_dat_manh():
    """Roi tu cao: quy sau, chong duoi giao xuong dat cho do; ve sau dung len bang hai chan, giao dung thang."""
    KHO[P_ + "TrenKhong"]; D = than_goc("TN_TiepDatManh"); D = noi_roi(D, lambda f: max(0., 1 - f / 2.), 0); D = ve_dung(D, 27, 45, (30, 36), (36.5, 42.5)); D = {**D, "ten": P_ + "TiepDatManh", "ket_thuc": NGHI("DungTho"), **tay_trai_bay(46, [(0, (16, 46, -4, 58)), (5, (34, 58, 0, 52)), (20, (34, 56, 2, 52)), (34, (8, 34, 2, 46)), (46, tuple(DD.cong(tay_trai_cua("TN_TayKhong_DungTho", 0)["canh_l"], 0)))])}; KHO[P_ + "DungTho"]
    return cam(D, dict(giao=[(0, "V", TREN[0], (5., 30.), MANG, 1.65), (2, "V", (-.235, -.150, -.350), (11., 58.), .84, 1.6), (4, "S", (-.522, -.285, .730), (9., 77.), .68, 1.5), (5.8, "S", (-.520, -.300, .640), (4., 82.), .66, 1.3), (22, "S", (-.500, -.300, .640), (4., 83.), .70, 1.3), (33, "S", (-.490, -.315, 1.020), (3.5, 84.5), 1.05, 1.5), (37, "S", (-.430, -.310, 1.180), (2., 86.5), 1.11, 1.5), (41.5, *DUNG_K), (46, *DUNG_K)], khuyu_r=[(0, (-.5, .9, -.2)), (34, (-.5, .9, -.2)), (44, DUNG["khuyu"])], tay_trai=[(0, 0.)], dau=NGHI("TrenKhong"), cuoi=NGHI("DungTho")))


def lan_ne():
    """Lan: tay trai buong, tay phai ha cay giao xuong sat ben phai nguoi, can giao song song duong lan va mui van huong truoc; than cuon qua ben canh, dung day thi dung giao len."""
    KHO[P_ + "DungTho"]; D = than_goc("TN_TayKhong_LanNe", True); D = them_(D, hong=lambda f: (0, 0, -float(np.interp(f, (11, 13, 14, 15, 16, 17, 18, 19, 20, 21), (0, .020, .018, .035, .065, .083, .082, .060, .032, 0))))); D = ve_dung(D, 24, 34.5, (29, 34), (24.5, 30.), .030); D0 = tay_trai_cua("TN_TayKhong_DungTho", 0); D = them_(D, **{k: (lambda f, x=np.asarray(DD.cong(D0[k], 0), float) - np.asarray(DD.cong(D[k], 0), float): x * max(0., 1 - f / 4.)) for k in ("canh_l", "ban_l")}); D = them_(D, ban_l=lambda f: np.asarray((0, -12., 0)) * float(np.interp(f, (7, 9.5, 11.5, 14), (0, 1, 1, 0)))); D = {**D, "ten": P_ + "LanNe", "ket_thuc": NGHI("DungTho"), **mo_tay([(0, 10.97), (4, 9.6), (9, 10.), (12, 9.6), (24, 9.1), (33, 10.97), (35, 10.97)])}; S_ = lambda x, y, z: (x, y - 2.9, z)
    return cam(D, dict(giao=[(0, "V", (-.175, -.135, -.420), (3., 20.), MANG, 1.65), (3, "H", (-.290, -.270, .860), (6., 3.), MANG, 1.65), (5, "H", (-.285, -.370, .850), (8., -5.), MANG, 1.65), (6.2, "H", (-.240, -.440, .800), (10., -9.), MANG, 1.65), (7.2, "H", (-.300, -.560, .580), (11., -6.), MANG, 1.65), (8.2, "H", (-.260, -.580, .340), (11., -2.), MANG, 1.65), (9.2, "H", (-.255, -.540, .170), (10., 1.), MANG, 1.65), (13, "H", (-.370, .200, .150), (10., 1.), MANG, 1.65), (16, "H", (-.345, .080, .170), (6., 4.), MANG, 1.65), (19, "H", (-.340, -.130, .320), (3., 8.), MANG, 1.65), (22, "H", (-.335, -.300, .420), (3., 14.), MANG, 1.65),
        (24.5, "V", (-.165, -.150, -.330), (6., 24.), 1.00, 1.65), (27.5, "V", (-.175, -.190, -.235), (9., 54.), 1.02, 1.65), (30.5, "S", S_(-.345, -.290, 1.290), (3., 80.), 1.14, 1.65), (34, "S", S_(*DUNG["p"]), DUNG["h"], DUNG["no"], 1.65), (35, "S", S_(*DUNG["p"]), DUNG["h"], DUNG["no"], 1.65)], khuyu_r=[(0, (-.45, .9, -.2)), (6, (-.9, .5, .1)), (18, (-.9, .5, .1)), (28, DUNG["khuyu"])], tay_trai=[(0, 0.)], the_gioi=True, cuoi=NGHI("DungTho")))


def nhay_lui():
    """Nhay lui: hai chan dap bat ra sau, chan sau cham dat truoc, hai tay van chia mui giao ve doi thu, khong ho."""
    n = 28; c = CAM["giao"]; k = lambda f, y, z, p: (f, "Y", (-.242, y - .058, z - .055), (c[2][0], p), c[3], c[4])
    K = dict(hong=[(0, None), (3.4, (-.004, .010, -.200)), (6, (.0, .060, -.190)), (9, (.0, .350, -.070)), (12, (.0, .750, -.030)), (15, (.0, 1.130, -.125)), (18, (.0, 1.365, -.225)), (21, (.0, 1.385, -.215)), (26, None), (n, None)],
        chau=[(0, None), (4, (9, 0, -19.8)), (9, (4, 0, -19.8)), (14, (2, 0, -21.5)), (18.5, (8, 0, -21.5)), (25, None), (n, None)], nguc=[(0, None), (4.5, (16, 0, -9)), (9.5, (14, 0, -8.2)), (14, (8, 0, -9)), (19, (17, 0, -9.2)), (26, None), (n, None)],
        giao=[(0, *[None] * 5), (4, *k(4, .045, -.262, 13.)[1:]), (9, *k(9, .050, -.245, 14.)[1:]), (13, *k(13, .050, -.240, 12.)[1:]), (18.5, *k(18.5, .045, -.262, 15.)[1:]), (25, *[None] * 5), (n, *[None] * 5)],
        chan_l=[(0, None), (5, (.150, -.400), 0, -10, 10), (7.5, (.150, -.392), .004, -10, 44), (9.5, (.150, -.150), .130, -10, 30), (12.5, (.150, .400), .150, -10, 8), (16, (.150, .925), .020, -10, -4), (17.2, (.150, .950), 0, -10, 0), (n, None)],
        chan_r=[(0, None), (4.5, None), (6.5, (-.215, .270), .010, -56, 28), (9, (-.215, .700), .130, -54, 30), (12, (-.215, 1.260), .110, -56, 34), (14.6, (-.215, 1.580), .006, -58, 34), (15.4, (-.215, 1.585), 0, -58, 28), (19, (-.215, 1.585), 0, -58, 8), (n, None)])
    return hai_tay("NhayLui", n, -1.35, K, pha=dict(lay_da=(0, 4), dap=(4, 7.5), bay=(7.5, 14.6), cham=(14.6, 20), thu=(20, 28)))


# ================================================================== do bang can giao: hai tay gio can giao cheo truoc nguoi
CHE = ("Y", (-.157, -.203, -.336), (45., 43.), .62, 1.04); K_CHE = dict(r=(-.60, .50, -.75), l=(.35, .15, -1))
def che(ten, goc, n, lac=(0, 0, 0)):
    D = {**than_goc(goc), "ten": P_ + ten}; m, p, a, r, l = CHE
    return cam(D, dict(giao=lambda f, G: (m, (p[0] + song(f, n, lac[0], n * .3), p[1] + song(f, n, lac[1], n * .55, 2), p[2] + song(f, n, lac[2], n * .2, 2)), (a[0], a[1] + song(f, n, lac[2] * 120, n * .3, 2)), r, l), khuyu_r=[(0, K_CHE["r"])], khuyu_l=[(0, K_CHE["l"])]))
def do_(): return che("Do", "TN_DoKhien", 120, (.002, .002, .003))
def di_thu(a):
    """Di trong the do. Buoc ngang ngan va nhanh hon bo khien (cung van toc .8 m/giay): hai chan khong doang qua 1 m, goi van gap, luc nao cung bat duoc theo huong khac."""
    g = "TN_" + a; e = {"DiTrai": 1, "DiPhai": -1}.get(a)
    if e:
        n, k, truoc, sau = 18, 18 / 26, "l" if e > 0 else "r", "r" if e > 0 else "l"; h = lambda *T: tuple(tuple(x if i % 2 == 0 else x * k for i, x in enumerate(t)) for t in T); GN_ = [(f * k, x) for f, x in BT.GN]; x0 = dict(l=(.155, -.290), r=(-.190, .330)) if e > 0 else dict(l=(.190, -.290), r=(-.155, .330)); g = "GOC_GIAO_" + a
        DD.DON[g] = BT.di_thu(g, (.486 * e, 0), n, {truoc: (1 * k, 12 * k), sau: (13 * k, 24 * k)}, x0, .045, dict(l=GN_, r=GN_), (*h((-.022 * e, 7), (.008, 7), (0, 0, .012, 6)), 0, 0, .006), (h((0, 0, .6, 2), (-2.2 * e, 7), (1.6 * e, 7)), h((0, 0), (1.3 * e, 8), (-1 * e, 8)), h((0, 0, .6, 3), (e, 9), (-.7 * e, 9))))
    D = che(a, g, DD.DON[g]["n"], (.012, .009, .012)); DD.DON.pop(g) if e else None; return D
def vung_trai(K): D = tay_trai_cua("TN_TayKhong_DungTho", 0); a = D["canh_l"][0][1]; return {**D, "canh_l": [(f, a if x is None else x) for f, x in K]}
def mo_tay(K): return dict(ngon_l=[(f, (x,)) for f, x in K])          # 9 = xoe (sap chup can giao, vua buong can), 10 = buong long, 11 = nam kin
def gio_do(): return doi_the("GioDo", "TN_GioKhien", NGHI("DungTho"), NGHI("Do"), [(6, "Y", (-.250, -.300, -.170), (40., 72.), 1.00, 1.34), (10.5, "Y", (-.166, -.216, -.318), (45., 46.), .64, 1.05)], [(0, DUNG["khuyu"]), (10, K_CHE["r"])], [(0, 0.), (4.5, 0.), (10.5, 1.), (15, 1.)], khuyu_l_=K_CHE["l"], **{**vung_trai([(0, None), (5.5, (40, 34, 0, 76)), (15, (40, 34, 0, 76))]), **mo_tay([(0, 10.95), (2, 10.95), (6, 9.05), (15, 9.05)])})
def ha_do(): return doi_the("HaDo", "TN_HaKhien", NGHI("Do"), NGHI("DungTho"), [(5, "Y", (-.205, -.240, -.290), (43., 57.), .74, 1.12), (13, "S", (-.335, -.290, 1.260), (50., 84.), 1.22, 1.60), (17, *DUNG_K)], [(0, K_CHE["r"]), (12, DUNG["khuyu"])], [(0, 1.), (3, 1.), (9, 0.), (22, 0.)], khuyu_l_=K_CHE["l"], **{**vung_trai([(0, (46, 26, 0, 78)), (7, (46, 26, 0, 78)), (19, None), (22, None)]), **mo_tay([(0, 9.1), (8, 9.1), (17, 10.95), (22, 10.95)])})


# ================================================================== chuoi danh nhe
def DAM(f, len_, r=.36, p=(.095, -.235, -.262)): return (f, "V", p, (5.5 + max(0., len_ - 9.) * .25, len_), r, r + .25)          # cuoi cu dam: tay phai day can toi truoc hong, long ban tay ngua, khuyu gap, can giao truot qua tay trai cho toi khi hai tay gan cham nhau
def don1():
    """Dam thang vao nguc: tay phai keo can giao ve sau hong, hong day tu chan sau, chan truoc truot toi, tay phai day can di thang qua tay trai."""
    n, T = 34, .42
    K = dict(hong=[(0, None), (3.6, (-.018, .078, -.108)), (6, (.004, -.100, -.112)), (8.8, (.022, -.390, -.128)), (11, (.024, -.425, -.132)), (16.5, (.010, -.405, -.100)), (27, None), (n, None)],
        chau=[(0, None), (3.6, (3, 0, -23.7)), (8.6, (11, 1, 2)), (11, (11, 1, 5)), (17, (6, 0, -12.4)), (28, None), (n, None)], nguc=[(0, None), (3.8, (7, 0, -10.4)), (9, (15, 2, 4)), (11.2, (15, 2, 7)), (17.5, (11, 0, -4.5)), (29, None), (n, None)],
        vai_r=[(0, None), (4, (1, -6)), (9, (2, 12)), (11.4, (2, 12)), (18, None), (n, None)],
        giao=[(0, *[None] * 5), (3.8, "Y", (-.312, .165, -.225), (3., 7.), .44, 1.08), (6.2, "Y", (-.228, -.020, -.245), (4.5, 8.5), .44, .90), DAM(9, 8.5), DAM(10.8, 8.5), (15, "Y", (-.168, -.150, -.280), (5.5, 9.), .45, .90), (21, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=[(0, None), (3.8, (-.80, .65, -.15)), (9, (-.75, .35, -.65)), (11, (-.75, .35, -.65)), (17, None), (n, None)],
        chan_l=[(0, None), (3, None), (5.2, (.152, -.540), .032, -10, 4), (8.2, (.154, -.790), .006, -9, -6), (9.2, (.154, -.800), 0, -9, 0), (18, (.154, -.800), 0, -10, 0), (n, None)],
        chan_r=[(0, None), (3, (-.215, .235), 0, -58, 6), (7, (-.215, .220), 0, -46, 36), (9.6, (-.215, .120), .004, -40, 44), (12, (-.215, .085), 0, -40, 40), (15, (-.215, .010), .024, -50, 26), (19, (-.215, -.185), 0, -58, 10), (n, None)])
    return hai_tay("Don1", n, T, K, pha=dict(lay_da=(0, 5), chem=(5, 11), theo=(11, 15), thu=(15, n)))


def don2():
    """Dam cao vao mat noi sau don1: tay phai nang can giao len ngang nguc, khuyu mo ra, chan truoc truot them mot buoc ngan."""
    n, T = 36, .34
    K = dict(hong=[(3.8, (-.022, .060, -.088)), (6.4, (.004, -.110, -.092)), (9, (.026, -.330, -.100)), (11.2, (.028, -.350, -.100)), (17, (.010, -.325, -.084)), (28, None), (n, None)],
        chau=[(3.8, (3, 0, -25.3)), (8.8, (8, 2, 2)), (11.2, (8, 2, 5)), (17.5, (5, 0, -9.9)), (29, None), (n, None)], nguc=[(4, (5, -3, -11.3)), (9.2, (12, 3, 4)), (11.4, (12, 3, 7)), (18, (10, 0, -3)), (30, None), (n, None)],
        vai_r=[(4, (8, -8)), (9.2, (8, 14)), (11.4, (8, 14)), (18, None), (n, None)],
        giao=[(3.9, "Y", (-.312, .145, -.172), (3., 9.), .44, 1.06), (6.4, "Y", (-.228, -.040, -.180), (4.5, 14.), .44, .90), DAM(9.2, 17., p=(.085, -.262, -.205)), DAM(11, 17., p=(.085, -.262, -.205)), (15.5, "Y", (-.170, -.150, -.255), (5.5, 12.), .45, .90), (22, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=[(3.9, (-.80, .60, .0)), (9.2, (-.75, .35, -.65)), (11.4, (-.75, .35, -.65)), (18, None), (n, None)],
        chan_l=[(3.4, (.154, -.385), 0, -10, 0), (5.6, (.154, -.500), .030, -9, 4), (8.4, (.154, -.700), .006, -8, -6), (9.4, (.154, -.710), 0, -8, 0), (18, (.154, -.710), 0, -10, 0), (n, None)],
        chan_r=[(3, (-.215, .340), 0, -58, 12), (7, (-.215, .260), 0, -38, 46), (9.8, (-.215, .150), .004, -30, 52), (12.4, (-.215, .140), 0, -32, 46), (16, (-.215, .100), .026, -48, 28), (20.5, (-.215, -.105), 0, -58, 10), (n, None)])
    return hai_tay("Don2", n, T, K, pha=dict(lay_da=(0, 6), chem=(6, 12), theo=(12, 16), thu=(16, n)), dau=NGHI("Don1", 15))


def don3():
    """Quet ngang tu trai sang phai noi sau don2: than van sang trai keo mui giao ra sau vai trai, roi hong va nguc mo sang phai keo ca cay giao quet ngang truoc mat."""
    n, T = 44, .28
    K = dict(hong=[(4, (.030, .010, -.100)), (8, (.045, -.070, -.120)), (12, (.010, -.225, -.140)), (16, (-.030, -.262, -.128)), (22, (-.022, -.262, -.100)), (35, None), (n, None)],
        chau=[(4, (4, 0, 6)), (7.6, (4, 0, 18)), (12.2, (7, 0, -24)), (16, (6, 0, -44)), (22, (5, 0, -42)), (35, None), (n, None)], nguc=[(4, (8, 2, 14)), (8, (9, 2, 26)), (12.6, (12, 0, 2)), (16.6, (11, -2, -21)), (22.5, (10, 0, -17)), (36, None), (n, None)],
        vai_l=[(4, (2, 0)), (8, (3, -4)), (15, (5, 14)), (22, (4, 10)), (34, None), (n, None)], vai_r=[(8, (2, 10)), (15, (2, -10)), (24, None), (n, None)],
        giao=[(4, "W", (.060, -.080, -.335), (40., 12.), .46, .90), (8, "W", (.075, -.060, -.345), (74., 15.), .46, .92), (10.4, "W", (.045, -.060, -.350), (50., 9.), .46, .94), (12.6, "W", (.000, -.050, -.350), (10., 5.), .46, .95), (14.8, "W", (-.035, -.040, -.335), (-24., 4.), .46, .96), (17.4, "W", (-.062, -.005, -.305), (-42., 3.), .46, .97), (21, "W", (-.066, -.005, -.300), (-42., 3.), .46, .97), (25.5, "W", (-.070, -.010, -.300), (-24., 5.), .46, .97), (30, "Y", (-.245, .030, -.270), (-5., 8.), .46, .97), (35, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=[(6, (-.80, .30, -.55)), (12.5, (-.70, .50, -.55)), (17, None), (n, None)], khuyu_l=[(4, (.85, .30, -.55)), (9, (.85, .35, -.50)), (15, (.55, -.10, -1)), (28, None), (n, None)],
        chan_l=[(2.6, (.154, -.370), 0, -8, 0), (4.8, (.160, -.490), .030, 0, 6), (8, (.165, -.650), .004, 8, -4), (9, (.165, -.655), 0, 8, 0), (12, (.165, -.655), 0, 2, 2), (17, (.165, -.655), 0, -14, 4), (30, (.160, -.660), 0, -10, 0), (n, None)],
        chan_r=[(5, (-.215, .235), 0, -46, 24), (9, (-.215, .235), 0, -34, 34), (13, (-.215, .220), 0, -52, 18), (17, (-.215, .200), 0, -66, 4), (24, (-.215, .200), 0, -66, 4), (28, (-.215, .080), .026, -60, 16), (33, (-.215, -.045), 0, -58, 10), (n, None)], nhin=[(0, (0, -2)), (8, (4, -2)), (17, (-8, -3)), (24, (-6, -3)), (34, (0, -2)), (n, (0, -2))])
    return hai_tay("Don3", n, T, K, pha=dict(lay_da=(0, 9), chem=(9, 17), theo=(17, 23), thu=(23, n)), dau=NGHI("Don2", 16))


def don4():
    """Bo giao tu tren cao xuong, don ket chuoi, noi sau don3: mui giao vong len qua vai phai ra sau, chan trai nhac cao buoc dai, ca than do xuong cung can giao."""
    n, T = 58, .55
    K = dict(hong=[(6, (-.030, .060, -.070)), (12, (-.030, .075, -.030)), (16, (-.010, -.080, -.040)), (20, (.020, -.390, -.150)), (23, (.026, -.505, -.232)), (30, (.022, -.505, -.226)), (40, (.010, -.525, -.130)), (50, None), (n, None)],
        chau=[(6, (1, 0, -43)), (12, (-5, -2, -21.5)), (16, (-3, -2, -16.1)), (20.5, (8, 1, -14.8)), (24, (13, 2, -13.6)), (31, (12, 2, -13.6)), (43, None), (n, None)], nguc=[(6, (4, 0, -16)), (12.4, (-10, -4, -9)), (16, (-11, -4, -6)), (21, (14, 2, -6)), (24.5, (23, 3, -6)), (32, (21, 2, -6)), (45, None), (n, None)],
        vai_r=[(6, (4, 0)), (12, (16, 4)), (16, (16, 4)), (22, (2, 10)), (32, (2, 8)), (45, None), (n, None)], vai_l=[(6, (6, 4)), (12, (18, 6)), (16, (18, 6)), (22, (2, 12)), (32, (2, 10)), (45, None), (n, None)],
        giao=[(4, "W", (-.110, -.215, -.190), (-38., 32.), .46, .98), (6, "W", (-.020, -.240, -.060), (-29., 54.), .46, .90), (8.4, "H", (-.265, -.190, 1.370), (-17., 80.), .46, .88), (12.4, "H", (-.170, -.270, 1.600), (-4., 118.), .46, .80), (15.6, "H", (-.170, -.270, 1.620), (-3., 124.), .46, .80), (18.4, "V", (-.030, -.300, .080), (0., 78.), .46, .80), (20.8, "V", (.070, -.280, -.190), (3., 24.), .46, .82), (23.2, "V", (.080, -.190, -.345), (6., -11.), .40, .74), (30.5, "V", (.075, -.185, -.345), (6., -10.), .40, .76), (41, "Y", (-.232, .000, -.285), (5., 4.), .46, .96), (50, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=[(4, (-.80, .40, -.45)), (12, (-.95, -.10, .10)), (16, (-.95, -.15, .15)), (21, (-.80, .10, -.60)), (32, (-.70, .45, -.60)), (43, None), (n, None)], khuyu_l=[(4, (.65, .0, -.80)), (12, (.90, -.25, .20)), (16, (.90, -.25, .20)), (21, (.70, .05, -.75)), (32, None), (n, None)],
        chan_l=[(8, (.160, -.375), 0, -12, 4), (11, (.160, -.380), .020, -10, 20), (15, (.160, -.560), .210, -8, 18), (19, (.162, -.980), .100, -8, -10), (21.4, (.162, -1.060), .004, -8, -6), (22.4, (.162, -1.060), 0, -8, 0), (42.5, (.160, -1.060), 0, -10, 0), (46, (.155, -1.010), .024, -10, 8), (49.5, (.150, -.950), 0, -10, 0), (n, None)],
        chan_r=[(3, (-.215, .345), .034, -68, 16), (6, (-.215, .200), 0, -66, 2), (14, (-.215, .200), 0, -60, 6), (19, (-.215, .200), 0, -46, 34), (21.3, (-.215, .190), 0, -41, 52), (24, (-.215, .085), .028, -38, 50), (27, (-.215, -.010), 0, -38, 50), (33, (-.215, -.020), 0, -42, 44), (38, (-.215, -.140), .030, -52, 26), (43, (-.215, -.315), 0, -58, 10), (n, None)], nhin=[(0, (-4, -2)), (12, (0, 4)), (19, (0, -2)), (24, (0, -14)), (32, (0, -12)), (45, (0, -2)), (n, (0, -2))])
    return hai_tay("Don4", n, T, K, pha=dict(lay_da=(0, 16), chem=(16, 24), theo=(24, 32), thu=(32, n)), dau=NGHI("Don3", 20))


# ================================================================== trong kich: don ca than len chan sau roi lao toi dam
LAY_DA = dict(hong=[(0, None), (6, (-.030, .090, -.120)), (14, (-.055, .150, -.165))], chau=[(0, None), (6, (2, -1, -17)), (14, (-2, -3, -18))], nguc=[(0, None), (6.5, (8, -2, -10)), (14.5, (3, -5, -10))], vai_r=[(0, None), (7, (2, -8)), (14, (4, -12))], vai_l=[(0, None), (14, (2, 10))],
    giao=[(0, *[None] * 5), (6.5, "Y", (-.275, .120, -.228), (1, 7.5), .42, 1.04), (14, "Y", (-.285, 0.15, -.190), (1, 4.5), .40, 1.06)], khuyu_r=[(0, None), (14, (-.60, .80, -.10))])


def don_manh():
    """Trong kich: thu nguoi len chan sau, mui giao ngam thang, roi chan truoc lao mot buoc dai, hong nguc va tay phai cung don vao mui giao."""
    n, T = 62, .86; L = LAY_DA
    K = dict(hong=L["hong"] + [(17.5, (-.020, -.060, -.140)), (21.5, (.022, -.640, -.190)), (25, (.030, -.800, -.262)), (32, (.026, -.800, -.256)), (44, (.006, -.815, -.120)), (55, None), (n, None)],
        chau=L["chau"] + [(17.5, (4, -1, -16)), (21.8, (11, 2, 2)), (25.5, (13, 2, 6)), (32, (12, 2, 5)), (45, None), (n, None)], nguc=L["nguc"] + [(18, (8, -3, -11.3)), (22.2, (15, 3, 4)), (26, (17, 3, 8)), (33, (16, 2, 6)), (47, None), (n, None)],
        vai_r=L["vai_r"] + [(18, (4, -8)), (22.4, (3, 15)), (33, (2, 14)), (46, None), (n, None)], vai_l=L["vai_l"] + [(23, (2, -4)), (46, None), (n, None)],
        giao=L["giao"] + [(17.6, "Y", (-.262, .095, -.220), (1, 7.), .40, 1), (20, "Y", (-.200, -.090, -.250), (4.5, 9.), .40, .84), DAM(22.6, 11., .34), DAM(26, 11.5, .34), DAM(31, 11.5, .34), (40, "Y", (-.190, -.100, -.280), (5.5, 8.), .44, .92), (50, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=L["khuyu_r"] + [(18, (-.65, .75, -.20)), (22.6, (-.80, .30, -.55)), (32, (-.80, .30, -.55)), (43, None), (n, None)],
        chan_l=[(0, None), (8, None), (11, (.150, -.400), 0, -10, 10), (14.5, (.152, -.440), .050, -10, 14), (18, (.155, -.830), .110, -9, -2), (21.6, (.158, -1.300), .012, -8, -10), (23, (.158, -1.320), 0, -8, 0), (48, (.158, -1.320), 0, -10, 0), (52, (.154, -1.290), .020, -10, 6), (55.5, (.150, -1.260), 0, -10, 0), (n, None)],
        chan_r=[(0, None), (14, (-.215, .235), 0, -62, 0), (18.4, (-.215, .225), 0, -46, 36), (21.4, (-.215, .000), .004, -34, 56), (25, (-.215, -.160), 0, -30, 58), (33, (-.215, -.170), 0, -34, 52), (39, (-.215, -.300), .036, -48, 28), (45, (-.215, -.625), 0, -58, 10), (n, None)], nhin=[(0, (0, -2)), (n, (0, -2))])
    return hai_tay("DonManh", n, T, K, pha=dict(lay_da=(0, 17), chem=(17, 25), theo=(25, 33), thu=(33, n)))


def don_tu_luc():
    """Trong kich tu luc: thu nguoi sau hon, gong giu (khung 19..46), roi bat ca nguoi bay toi dam."""
    n, T = 104, 1.55; L = LAY_DA; r = BD.rung
    K = dict(hong=r(L["hong"] + [(20, (-.065, .170, -.200)), (46, (-.078, .190, -.235)), (50, (-.040, .010, -.150)), (54.5, (.010, -.640, -.050)), (58, (.030, -1.330, -.130)), (61.5, (.036, -1.480, -.280)), (69, (.030, -1.485, -.272)), (83, (.006, -1.505, -.125)), (96, None), (n, None)], (.0012, .0015, .0015)),
        chau=r(L["chau"] + [(20, (-2, -3, -18)), (46, (-3, -4, -19)), (50.5, (2, -2, -17)), (57.6, (11, 2, 2)), (62, (14, 2, 6)), (70, (13, 2, 5)), (84, None), (n, None)], (.0, .2, .4)), nguc=r(L["nguc"] + [(20, (1, -6, -10)), (46, (0, -7, -10.5)), (51.5, (6, -4, -13.1)), (58, (14, 3, 4)), (62.5, (18, 3, 8)), (71, (16, 2, 6)), (86, None), (n, None)], (.5, .2, .6)),
        vai_r=L["vai_r"] + [(46, (6, -15)), (52, (5, -10)), (58.4, (3, 15)), (71, (2, 14)), (85, None), (n, None)], vai_l=L["vai_l"] + [(46, (2, 12)), (59, (2, -4)), (85, None), (n, None)],
        giao=L["giao"] + [(20, "Y", (-.285, 0.16, -.195), (1, 4.), .40, 1.06), (46, "Y", (-.290, 0.17, -.198), (1, 3.5), .40, 1.07), (51, "Y", (-.272, .125, -.215), (1, 5.), .40, 1.03), (55, "Y", (-.205, -.080, -.235), (4.5, 6.), .40, .84), DAM(58.6, 7., .34), DAM(62, 10., .34), DAM(69, 10.5, .34), (80, "Y", (-.192, -.090, -.280), (5.5, 8.), .44, .92), (91, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=L["khuyu_r"] + [(51, (-.60, .80, -.10)), (58.6, (-.80, .30, -.55)), (70, (-.80, .30, -.55)), (83, None), (n, None)],
        chan_l=[(0, None), (47.4, None), (49.4, (.150, -.440), .050, -10, 16), (53.6, (.154, -1.080), .220, -9, 4), (57.6, (.158, -1.930), .050, -8, -12), (59.4, (.158, -2.010), 0, -8, -4), (60.4, (.158, -2.010), 0, -8, 0), (87, (.158, -2.010), 0, -10, 0), (91, (.154, -1.980), .020, -10, 6), (95, (.150, -1.950), 0, -10, 0), (n, None)],
        chan_r=[(0, None), (14, (-.215, .235), 0, -62, 0), (46, (-.215, .235), 0, -64, 0), (50, (-.215, .235), 0, -48, 34), (52.6, (-.215, .200), .010, -36, 62), (56, (-.210, -.260), .110, -30, 68), (60, (-.215, -.740), .012, -28, 62), (62, (-.215, -.830), 0, -28, 60), (70, (-.215, -.840), 0, -34, 52), (77, (-.215, -.980), .036, -48, 28), (84, (-.215, -1.315), 0, -58, 10), (n, None)], nhin=[(0, (0, -2)), (n, (0, -2))])
    return hai_tay("DonTuLuc", n, T, K, pha=dict(lay_da=(0, 19), giu=(19, 46), chem=(46, 61), theo=(61, 71), thu=(71, n)))


# ================================================================== don theo tinh huong
def don_chay():
    """Dang chay nhanh: tay trai chup lay can giao, dap chan trai bat toi, mui giao dam dung luc chan trai cham dat; chan phai buoc theo ham lai."""
    KHO[P_ + "ChayNhanh"]; n, T = 46, 2.72
    K = dict(hong=[(0, (.0, -.050, -.022)), (2, (.0, -.470, -.046)), (4.6, (.002, -1.010, .010)), (8, (.0, -1.560, .078)), (11, (.010, -1.960, .020)), (13, (.026, -2.190, -.090)), (16, (.032, -2.370, -.160)), (21, (.020, -2.475, -.130)), (29, (.004, -2.640, -.090)), (39, None), (n, None)],
        chau=[(0, (12, 0, 0)), (4.6, (6, 0, -12.4)), (9, (1, -3, -23.7)), (11, (6, -1, -16.1)), (13.2, (13, 2, 2)), (16.5, (14, 2, 6)), (24, (9, 1, -6.2)), (36, None), (n, None)], nguc=[(0, (10, 0, 0)), (5, (8, 0, -9.5)), (9.4, (5, -5, -11.7)), (11.4, (10, -3, -9.5)), (13.6, (17, 3, 4)), (17, (18, 3, 8)), (25, (14, 1, -3)), (37, None), (n, None)],
        vai_r=[(0, None), (5, (2, -6)), (8.8, (4, -12)), (13, (3, 15)), (17, (3, 14)), (26, None), (n, None)], vai_l=[(0, None), (9, (3, 8)), (13.5, (2, -2)), (24, None), (n, None)],
        giao=[(0, "H", (-.345, -.170, 1.000), (3., 7.), MANG, 1.50), (4.6, "H", (-.320, .040, 1.120), (5., 5.), .70, 1.20), (8.6, "Y", (-.285, .160, -.195), (3., 2.), .42, 1.07), (11, "Y", (-.225, -.020, -.225), (4.5, 6.), .42, .88), DAM(13.2, 8., .34), DAM(15.6, 9., .34), (21, "Y", (-.172, -.140, -.280), (5.5, 9.), .45, .90), (29, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=[(0, None), (8.6, (-.70, .70, .15)), (13.2, (-.80, .30, -.50)), (17, (-.80, .30, -.50)), (24, None), (n, None)], tay_trai=[(0, 0.), (2.5, 0.), (7.5, 1.), (n, 1.)],
        chan_l=[(0, (.080, -.520), 0, 4, 0), (3, (.080, -.520), 0, 4, 22), (4, (.080, -.525), .003, 4, 60), (5.4, (.085, -.690), .110, 3, 72), (6.6, (.092, -.920), .200, 2, 68), (8.6, (.120, -1.560), .300, 0, 44), (11, (.145, -2.400), .150, -4, -6), (12.8, (.155, -2.660), .006, -6, -10), (14, (.155, -2.660), 0, -6, 0), (23, (.155, -2.660), 0, -8, 0), (26.5, (.155, -2.890), .040, -8, 6), (30.5, (.150, -3.120), 0, -10, -2), (32, (.150, -3.120), 0, -10, 0), (n, None)],
        chan_r=[(0, (-.060, .420), .430, -6, 64), (2, (-.060, -.350), .280, -6, 40), (4.6, (-.090, -1.220), .330, -8, 24), (7, (-.125, -1.500), .400, -10, 50), (10, (-.160, -1.530), .350, -12, 80), (13, (-.190, -1.615), .205, -14, 82), (16.6, (-.205, -1.985), .110, -30, 46), (19.6, (-.215, -2.230), .006, -50, 14), (20.6, (-.215, -2.230), 0, -52, 14), (30.5, (-.215, -2.230), 0, -56, 18), (33, (-.215, -2.370), .032, -58, 22), (36, (-.215, -2.485), 0, -58, 10), (n, None)], nhin=[(0, (0, -2)), (n, (0, -2))])
    return hai_tay("DonChay", n, T, K, pha=dict(lay_da=(0, 10), chem=(10, 15), theo=(15, 21), thu=(21, n)), hoa=NGHI("ChayNhanh", 0) + (6,), trai=("TN_TayKhong_ChayNhanh", 0), mo=[(0, 10.97), (3, 9.3), (n, 9.3)], vung=[(0, None), (4.5, (34, 26, 0, 74)), (n, (34, 26, 0, 74))])


def don_lan():
    """Ngay khi lan xong: con dang ngoi xom thi dap hai chan bat len, mui giao dam cheo tu duoi len."""
    KHO[P_ + "LanNe"]; n, T = 42, .55
    K = dict(hong=[(0, (0, -.010, -.550)), (3.4, (-.016, -.110, -.480)), (6.4, (-.012, -.320, -.330)), (9.8, (.018, -.600, -.150)), (12.4, (.022, -.660, -.120)), (19, (.008, -.600, -.110)), (31, None), (n, None)],
        chau=[(0, (20, 0, -10)), (4.4, (16, -2, -13.6)), (9.6, (9, 1, -7.4)), (12.4, (8, 2, 4)), (19, (5, 1, -8.6)), (31, None), (n, None)], nguc=[(0, (40, 0, 0)), (5, (24, -2, -9)), (10, (12, 3, -3)), (12.8, (9, 4, 6)), (19.5, (9, 1, -3)), (31, None), (n, None)],
        vai_r=[(0, None), (5, (0, -8)), (10, (4, 12)), (12.6, (5, 12)), (20, None), (n, None)], vai_l=[(0, None), (20, None), (n, None)],
        giao=[(0, "H", (-.335, -.160, .480), (3., 12.), .95, 1.34), (5.0, "H", (-.300, .020, .610), (7.6, 19.), .44, .98), (7, "H", (-.245, -.060, .690), (7., 19.), .44, .90), DAM(10, 17., p=(.075, -.262, -.262)), DAM(12, 16.5, p=(.065, -.268, -.262)), (17, "Y", (-.172, -.140, -.275), (5.5, 11.), .45, .90), (24, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=[(0, (-.70, .60, -.40)), (4.8, (-.45, .90, .10)), (10, (-.80, .30, -.55)), (12.6, (-.80, .30, -.55)), (20, None), (n, None)], khuyu_l=[(0, (.75, .30, -.60)), (8, None), (n, None)], tay_trai=[(0, 0.), (4, .30), (7, .8), (10, 1.), (n, 1.)],
        chan_l=[(0, (.200, -.560), .060, 6, -10), (2.4, (.180, -.740), .040, 0, -12), (4.8, (.160, -.900), 0, -8, -8), (6.4, (.160, -.900), 0, -10, 0), (22, (.155, -.920), 0, -10, 0), (n, None)],
        chan_r=[(0, (-.225, -.180), 0, -30, 20), (5, (-.225, -.180), 0, -36, 34), (9.8, (-.225, -.180), 0, -30, 50), (13, (-.225, -.180), 0, -30, 52), (17, (-.225, -.180), 0, -38, 42), (20.5, (-.220, -.240), .028, -48, 26), (24.5, (-.215, -.315), 0, -58, 10), (n, None)], nhin=[(0, (0, -6)), (8, (0, -2)), (n, (0, -2))])
    return hai_tay("DonLan", n, T, K, pha=dict(lay_da=(0, 7), chem=(7, 13), theo=(13, 18), thu=(18, n)), hoa=NGHI("LanNe", 21) + (5,), trai=("TN_TayKhong_LanNe", 21), mo=[(0, 9.1), (n, 9.1)], vung=[(0, None), (4.5, (86, 30, 0, 58)), (n, (86, 30, 0, 58))])


def don_nhay(khong=False):
    """Nhay len, hai tay gio giao qua vai phai roi cam thang mui xuong dat truoc mat dung luc cham dat. Cung moc khung voi NhayChem: 20 dang bay, 33 giu don, 36 cham dat. khong=True: ban danh trong game khi DANG o tren khong, bo do cao bay vi game tu lo."""
    n, T = 68, 1.45; A, B = 17.5, 36; cao = lambda f: .46 * 4 * (f - A) / (B - A) * (1 - (f - A) / (B - A)) if A < f < B else 0.
    K = dict(hong=[(0, None), (5, (-.004, .040, -.130)), (9.5, (-.004, .000, -.215)), (13.5, (.0, -.150, -.120)), (A, (.0, -.420, .010)), (26, (.0, -.835, -.010)), (33, (.008, -1.165, -.030)), (B, (.014, -1.305, -.110)), (40, (.026, -1.430, -.330)), (47, (.024, -1.435, -.335)), (55, (.008, -1.430, -.190)), (63, None), (n, None)],
        chau=[(0, None), (9, (9, 0, -39.1)), (A, (-2, -2, -42.8)), (26, (-8, -3, -44.5)), (33, (-5, -2, -41)), (35, (0, -1, -35.6)), (38, (9, 2, -27.9)), (41, (12, 2, -25.9)), (47.5, (12, 2, -25.9)), (61, None), (n, None)], nguc=[(0, None), (9.5, (14, 0, -15.1)), (18, (-4, -4, -20.4)), (26.5, (-12, -5, -20.4)), (33.5, (-10, -4, -18.6)), (35.6, (-3, -3, -15.9)), (39.4, (13, 1, -11.1)), (42.6, (17, 1, -10.9)), (48, (16, 1, -10.9)), (62, None), (n, None)],
        vai_r=[(0, None), (10, (3, -8)), (19, (16, -6)), (34.5, (18, -6)), (38.4, (6, 10)), (48, (4, 10)), (60, None), (n, None)], vai_l=[(0, None), (19, (10, 8)), (34, (12, 8)), (38.6, (2, 8)), (48, (2, 8)), (61, None), (n, None)],
        giao=[(0, *[None] * 5), (7, "Y", (-.265, .060, -.240), (5.5, 14.), .46, 1.05), (12.5, "W", (-.110, -.400, -.020), (9., 13.), .44, .88), (18.5, "W", (-.105, -.415, .125), (10., 12.), .44, .88), (26, "W", (-.105, -.415, .150), (10., 2.), .44, .88), (33.5, "W", (-.105, -.405, .110), (10., -16.), .44, .88), (36.4, "W", (-.060, -.340, -.070), (8., -25.), .44, .78), (39, "W", (-.050, -.200, -.222), (8., -25.), .42, .74), (47, "W", (-.050, -.195, -.226), (8., -25.), .42, .74), (55, "W", (-.040, -.130, -.290), (6., -4.), .44, .90), (63, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=[(0, None), (13, (-.80, .35, -.30)), (48, (-.80, .35, -.30)), (58, None), (n, None)], khuyu_l=[(0, None), (14, (.75, .10, -.65)), (48, (.60, .05, -.80)), (56, None), (n, None)],
        chan_l=[(0, None), (12.5, None), (A, (.150, -.400), 0, -10, 60), (20, (.150, -.500), .060, -8, 72), (26, (.150, -.960), .200, -6, 52), (32, (.150, -1.560), .170, -8, 4), (35.2, (.150, -1.830), .020, -10, -8), (B, (.150, -1.850), 0, -10, -6), (37.4, (.150, -1.850), 0, -10, 0), (n, None)],
        chan_r=[(0, None), (12, (-.215, .235), 0, -50, 44), (14.2, (-.212, .200), .030, -42, 60), (17.5, (-.190, -.310), .280, -26, 46), (21, (-.180, -.720), .360, -20, 34), (26, (-.185, -.860), .320, -24, 52), (32, (-.205, -.960), .160, -34, 60), (36.4, (-.215, -1.000), .0, -40, 54), (41, (-.215, -1.000), 0, -36, 62), (48, (-.215, -1.000), 0, -38, 60), (53, (-.215, -1.090), .034, -50, 32), (58.5, (-.215, -1.215), 0, -58, 10), (n, None)], nhin=[(0, (0, -2)), (20, (0, -8)), (36, (0, -14)), (41, (0, -24)), (48, (0, -22)), (60, (0, -2)), (n, (0, -2))])
    return hai_tay("DonNhay" + ("Khong" if khong else ""), n, T, K, pha=dict(lay_da=(0, 17), bay=(17, 33), chem=(35, 40), theo=(40, 48), thu=(48, n)), nang=None if khong else cao)


# ================================================================== gat don, thuc chuoi giao
def gat():
    """Gat don: mui giao ve mot vong nho, can giao hat vu khi doi thu sang trai roi ve ngay the thu."""
    n = 32
    K = dict(hong=[(0, None), (3.5, (-.010, .045, -.095)), (8, (.030, -.030, -.110)), (12, (.032, -.034, -.106)), (24, None), (n, None)], chau=[(0, None), (3.5, (4, 0, -23.1)), (8, (5, 1, -7.4)), (12, (5, 1, -4.9)), (24, None), (n, None)], nguc=[(0, None), (3.8, (8, -1, -10.4)), (8.4, (10, 2, 8)), (12.4, (10, 2, 10)), (25, None), (n, None)],
        giao=[(0, *[None] * 5), (3.8, "W", (-.060, -.020, -.315), (-6., 14.), .46, .98), (6.2, "W", (-.045, -.040, -.325), (4., 26.), .46, .96), (8.6, "W", (-.035, -.050, -.330), (26., 34.), .46, .95), (12, "W", (-.035, -.050, -.330), (30., 33.), .46, .95), (18, "W", (-.050, -.020, -.315), (14., 18.), .46, .96), (25, *[None] * 5), (n, *[None] * 5)], khuyu_r=[(0, None), (8.6, (-.75, .45, -.60)), (13, (-.75, .45, -.60)), (22, None), (n, None)],
        chan_l=[(0, None), (3, None), (5.4, (.155, -.450), .028, -6, 4), (8, (.160, -.480), 0, 0, 0), (17, (.160, -.480), 0, -2, 0), (20, (.155, -.440), .022, -8, 6), (23, None), (n, None)], chan_r=[(0, None), (4, (-.215, .235), 0, -58, 8), (9, (-.215, .235), 0, -46, 24), (14, (-.215, .235), 0, -46, 24), (24, None), (n, None)])
    return hai_tay("Gat", n, 0., K, pha=dict(lay_da=(0, 4), gat=(4, 11), thu=(11, n)))


def huc():
    """Thuc chuoi giao: mui giao vong ra sau ben trai, hong phai xoay toi day chuoi giao quat ngang vao mat doi thu."""
    n, T = 42, .40
    K = dict(hong=[(0, None), (4, (-.020, .050, -.100)), (8, (.010, -.120, -.100)), (11.6, (.030, -.350, -.112)), (15, (.030, -.380, -.112)), (22, (.014, -.390, -.096)), (34, None), (n, None)], chau=[(0, None), (4, (3, 0, -23.7)), (8, (5, 0, -8.6)), (11.8, (8, 1, 28)), (15, (8, 1, 34)), (23, (5, 0, 4)), (35, None), (n, None)], nguc=[(0, None), (4.4, (8, 0, -10.4)), (8.4, (10, 0, -3)), (12.2, (14, 2, 22)), (15.4, (14, 2, 26)), (24, (10, 0, 2)), (36, None), (n, None)],
        vai_r=[(0, None), (5, (2, -6)), (12, (6, 14)), (16, (6, 14)), (25, None), (n, None)], vai_l=[(0, None), (12, (4, -10)), (16, (4, -10)), (26, None), (n, None)],
        giao=[(0, *[None] * 5), (4, "W", (-.060, -.200, -.150), (18., 8.), .50, .96), (7, "W", (.040, -.290, -.170), (58., 16.), .52, .96), (9.6, "W", (.110, -.330, -.210), (112., 12.), .54, .98), (12, "W", (.130, -.315, -.250), (150., 6.), .55, .99), (14.6, "W", (.130, -.285, -.265), (154., 6.), .55, .99), (20, "W", (.060, -.215, -.345), (98., 16.), .52, .96), (27, "W", (-.010, -.160, -.410), (38., 15.), .48, .96), (34, *[None] * 5), (n, *[None] * 5)],
        khuyu_r=[(0, None), (4, (-.80, .35, -.30)), (26, (-.80, .35, -.30)), (35, None), (n, None)], khuyu_l=[(0, None), (4, (.75, .10, -.65)), (26, (.75, .10, -.65)), (35, None), (n, None)],
        chan_l=[(0, None), (4, None), (6.4, (.155, -.520), .030, -6, 6), (9.6, (.160, -.770), .004, 2, -6), (10.6, (.160, -.780), 0, 4, 0), (16, (.160, -.780), 0, 8, 0), (26, (.155, -.790), 0, -8, 0), (n, None)], chan_r=[(0, None), (5, (-.215, .235), 0, -56, 14), (7.5, (-.215, .235), 0, -38, 38), (9, (-.215, .215), .006, -30, 48), (11.6, (-.215, .120), .030, -20, 50), (15, (-.215, .075), 0, -14, 52), (21, (-.215, -.020), .026, -36, 30), (26, (-.215, -.165), 0, -58, 10), (n, None)], nhin=[(0, (0, -2)), (n, (0, -2))])
    return hai_tay("Huc", n, T, K, pha=dict(lay_da=(0, 8), chem=(8, 13), theo=(13, 18), thu=(18, n)))


BO = [(P_ + "ChienDau", chien_dau), (P_ + "DungTho", dung_tho), (P_ + "VeDungTho", ve_dung_tho)] + [(P_ + a, f) for a, f in (("Di", di), ("Chay", chay), ("ChayNhanh", chay_nhanh), ("LenBac", len_bac), ("XuongBac", xuong_bac), ("ChayLenBac", chay_len_bac), ("ChayXuongBac", chay_xuong_bac),
    ("Ngoi", ngoi), ("NgoiDi", ngoi_di), ("NgoiXuong", ngoi_xuong), ("DungDay", dung_day), ("TrenKhong", tren_khong), ("NhayLen", nhay_len), ("TiepDat", tiep_dat), ("TiepDatManh", tiep_dat_manh), ("LanNe", lan_ne), ("NhayLui", nhay_lui),
    ("Do", do_), ("GioDo", gio_do), ("HaDo", ha_do), ("DiToi", lambda: di_thu("DiToi")), ("DiLui", lambda: di_thu("DiLui")), ("DiTrai", lambda: di_thu("DiTrai")), ("DiPhai", lambda: di_thu("DiPhai")),
    ("Don1", don1), ("Don2", don2), ("Don3", don3), ("Don4", don4), ("DonManh", don_manh), ("DonTuLuc", don_tu_luc), ("DonChay", don_chay), ("DonLan", don_lan), ("DonNhay", don_nhay), ("DonNhayKhong", lambda: don_nhay(True)), ("Gat", gat), ("Huc", huc))]


if __name__ == "__main__":
    import thiet_ke_don as TKD
    A = [a for a in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]) if a[:3] == "TN_"]; d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "don")
    for t in A or [t for t, _ in BO]: TKD.ghi(KHO[t], os.path.join(d, tap_tin(t) + ".py"), "May sinh tu bo_giao.py, khong sua tay. Muon chinh: sua bo_giao.py roi chay: python chay.py bo_giao.py " + t)
    DD.DON.__init__(); [DD.DON.pop(t, None) for t in list(DD.DON.keys())]
    for t in A: print("=====", t); D = DD.DON[t]; DD.kiem(D, DD.rieng(D))
