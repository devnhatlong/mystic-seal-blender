"""Vao thang, roi thang: phan dung chung cho Thang_Bam, Thang_Roi, Thang_LenDinh, Thang_XuongDinh (ba file kia nap file nay) va ban thiet ke cua Thang_Bam.
Moi dong tac khai bang toa do THAT trong san luc dau: duong di khop hong, goc than (do, cong them vao the goc), cho cham cua tung ban chan / ban tay (thanh ngang, mat san) va duong di giua hai cho cham; may doi ra khoa tung khung.
  chan: cham = [dict(k="san"|"thanh", p=(x, y) | x, z=do cao mat san hay truc thanh, yaw, tu, den)], qua = [[(khung, (x, y, z))]] co chan (tinh nhu khi ban chan nam ngang) tren duong bay, got, goi = khoa
  tay:  cham = [dict(k="thanh", z) | dict(k="mat", p=(x, y), z, xoe, nh=[(khung, do)]) + tu, den], qua = duong bay cua co tay, bam, c (0..1: ban tay theo cho cham), canh, ban, ngon, cui = khoa"""
import math, os, runpy, numpy as np, don_danh as DD
from khung import *
from buoc_di import truc_ban
GHI = "Bam vao thang tu duoi dat: buoc chan trai toi sat thang, tay phai roi tay trai voi len thanh, chan phai dap len thanh thu hai, day nguoi len, chan trai theo len thanh thu nhat, chung lai. Thang cach 75 cm truoc mat, thanh thu nhat cao 30 cm; khung cuoi = khung 0 cua Thang_Dung. File do may sinh, muon chinh thi sua don/thang_bam_tk.py roi chay: python chay.py thiet_ke_don.py thang_bam"
U = runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "thang_len_tk.py"), run_name="thang"); em, nam, de_chan, khoa_chan, goc_kenh, NGUA, NAM, CUI, X_TAY, X_CHAN, LUI, BAC, BK, CACH, pha0 = (U[k] for k in ("em", "nam", "de_chan", "khoa_chan", "goc_kenh", "NGUA", "NAM", "CUI", "X_TAY", "X_CHAN", "LUI", "BAC", "BK", "CACH", "pha0"))
Q = DD.goc_the("khong"); G0 = Q["G"]; P0 = pha0(); lat = V(-1, 1, 1); ben = dict(l=V(1, 1, 1), r=lat); CAO_CHAN = GOC["foot_l"][2]; HONG0 = V(*G0["pelvis"][1]); THAN_ = ("pelvis", "spine_01", "spine_03", "spine_05")
def _dau(R): return (math.degrees(math.atan2(R[1, 0], R[0, 0])), -math.degrees(math.atan2(R[2, 1], R[2, 2])), -math.degrees(math.asin(max(-1., min(1., R[2, 0])))))
NGHI = dict(pel=tuple(HONG0), nhin=_dau(G0["head"][0]), **{b: (0., 0., 0.) for b in THAN_})          # the dung tha long
PHA = dict(pel=tuple(GOC["pelvis"] + P0["hong"]), nhin=tuple(P0["nhin"]), **{b: goc_kenh(b, P0[b]) for b in THAN_}); _vz = DD.the_o(Q, {"hong": [(0, tuple(P0["hong"] - V(*Q["T"]["hong"])))], **{b: [(0, PHA[b])] for b in THAN_}}, 0.)[1]; VAI0 = (_vz["upperarm_l"][1][2] + _vz["upperarm_r"][1][2]) / 2 - 1.335          # PHA: pha 0, goc o thanh duoi chan trai
cong = lambda a, d: tuple(float(x) + float(y) for x, y in zip(a, d))
SAN = dict(l=(.150, -.045, 10.), r=(-.155, .050, -20.))          # cho dat chan cua the dung


def _ham(K): return K if callable(K) else em(K)
def ba(*KK):
    """ba day khoa roi nhau cho ba thanh phan (x, y, z) -> ham f"""
    E = [em(K) for K in KK]; return lambda f: V(*(float(e(f)[0]) for e in E))


def buoc_thanh(s, z0, z1, f0, f1, lui=.17, ra=0., len_=.035):
    """duong bay cua ban chan giua hai thanh ngang cao z0 -> z1 (co chan luc ban chan nam ngang; clip co mat phang thang y = -.45): rut ra sau, nhac len qua thanh, dua vao"""
    k = ben[s][0]; d = z1 - z0; y = -CACH + LUI; z = z0 + BK + CAO_CHAN; return [(f0 + (f1 - f0) * u, (k * (X_CHAN + r_ * ra), y + b * lui, z + d * c + h * len_)) for u, b, c, h, r_ in ((.17, .55, .17, 0, .4), (.42, 1., .56, .2, 1), (.67, .92, .97, .6, .8), (.86, .36, 1., 1., .3))]


def buoc_xuong(s, z0, z1, f0, f1, cy, lui=.17):
    """nhu buoc_thanh nhung di xuong: nhac khoi thanh, rut ra sau, tha chan xuong, do mui vao thanh duoi"""
    k = ben[s][0]; d = z1 - z0; y = -CACH + cy + LUI; z = z0 + BK + CAO_CHAN; return [(f0 + (f1 - f0) * u, (k * X_CHAN, y + b * lui, z + d * c)) for u, b, c in ((.15, .45, -.06), (.35, .98, .12), (.55, 1., .52), (.75, .68, .88), (.89, .20, .975))]
def _tu(a, b, u): return a * (1 - u) + b * u


def _chan(s, C, cy):
    """-> ham f -> (co chan that, got, goc mui, huong goi, do cao cho dung)"""
    got, goi = _ham(C["got"]), _ham(C["goi"]); H = C["cham"]; goc_ = []
    for h in H:
        if h["k"] == "san": goc_.append(V(*h["p"], h["z"] + CAO_CHAN))
        else: goc_.append(V(h.get("p", X_CHAN) * ben[s][0], -CACH + cy + LUI, h["z"] + BK + CAO_CHAN))
    def lech(i, g, y):          # co chan lech khoi cho "ban chan nam ngang" bao nhieu khi got nhac g do
        h = H[i]
        if h["k"] == "san": return truc_ban(s, g, y)
        return de_chan(0, 0, g, y * ben[s][0], h.get("lui", LUI)) * ben[s] - V(0, -CACH + LUI, BK + CAO_CHAN)
    D = [em([(a["den"], goc_[i])] + list(q) + [(b["tu"], goc_[i + 1])]) for i, (a, b, q) in enumerate(zip(H, H[1:], C["qua"]))]
    yw = sorted([(x, h["yaw"]) for h in H for x in ((h["tu"], h["den"]) if h["den"] > h["tu"] else (h["tu"],))] + list(C.get("yaw", []))); z_ = [h["z"] + (BK if h["k"] == "thanh" else 0) for h in H]
    def f_(f):
        g = float(np.ravel(got(f))[0]); y = float(DD.cong(yw, f)[0]); k = tuple(goi(f))
        for i, h in enumerate(H):
            if f <= h["den"] or i == len(H) - 1: 
                if f >= h["tu"] or i == 0: return goc_[i] + lech(i, g, y), g, y, k, z_[i]
                a = H[i - 1]; u = DD.muot((f - a["den"]) / (h["tu"] - a["den"])); return D[i - 1](f) + lech(i - 1, g, y) * (1 - u) + lech(i, g, y) * u, g, y, k, (z_[i - 1] if u < .5 else z_[i])
    return f_


DOT, DAU_, DAY_ = .098, .172, .053          # co tay -> goc ngon tay giua, -> dau ngon (got ban tay nhac len thi xoay quanh dau ngon); co tay cao hon mat san khi long ban tay ap phang
def ap_mat(s, h, f):
    """ban tay ap tren mat san: p = cho goc ngon giua, xoe = mui ban tay quay ra ngoai (do), nh = got ban tay nhac (do) -> (co tay, R ban tay)"""
    k = ben[s][0]; a = math.radians(float(DD.cong(h["nh"], f)[0]) if "nh" in h else 0.); x = math.radians(h.get("xoe", 12.)); d = V(k * math.sin(x), -math.cos(x), 0); hh = d * math.cos(a) - V(0, 0, 1) * math.sin(a); q = -V(0, 0, 1) * math.cos(a) - d * math.sin(a)
    return V(*h["p"], h["z"]) + d * (DAU_ - DOT) * (a > 0) - hh * (DAU_ if a > 0 else DOT) - q * DAY_, khung3(hh, q) @ khung3(TAY[s]["h"], TAY[s]["q"]).T


def xay(ten, n, dich, goc, cy, pel, nhin, chan, tay, nghi, quay=None, **them):
    """cy = mat phang thang o y = -.45 + cy. Con lai: xem dau file.
    quay = khoa [(khung, do)] huong quay cua GOC so voi huong luc cuoi (0 = nhin ve -Y): hong, ban chan, dau goi, mat nhin van khai bang toa do THAT; than va tay khai theo truc goc. Tu the ghi ra la tu the so voi goc DA QUAY: game phai quay nhan vat dung theo khoa `quay` cua clip thi chan moi dung yen. Chi dung khi hai tay chua cham gi."""
    YQ = (lambda f: float(DD.cong(quay, f)[0])) if quay else (lambda f: 0.); GC_ = lambda f: V(*DD.cong(goc, f)); ve = lambda p, f: p if not YQ(f) else GC_(f) + goc3(z=-YQ(f)) @ (p - GC_(f))
    if quay: them["quay"] = quay
    F = list(range(0, n + 1)); K = {k: [] for k in ("hong", *THAN_, "neck_01", "head") + tuple(k + s for k in ("bam_", "diem_", "long_", "cui_", "ngon_", "ban_", "canh_", "chan_", "got_", "goi_", "nen_") for s in "lr")}; g = lambda v, k=5: tuple(round(float(x), k) for x in np.atleast_1d(v)); g1 = lambda v: round(float(np.ravel(v)[0]), 4)
    B = {b: _ham(them.pop(b)) for b in THAN_}; PE, NH = _ham(pel), _ham(nhin); CH = {s: _chan(s, chan[s], cy) for s in "lr"}; GX = {k: them.pop(k) for k in ("clavicle_l", "clavicle_r") if k in them}
    E_ = {}          # luot 1: than va chan
    for f in F:
        K["hong"].append((f, g(ve(PE(f), f) - HONG0)))
        for b in THAN_: K[b].append((f, g(B[b](f), 4)))
        for s in "lr": p, got, y, k, z = CH[s](f); p, y, k = ve(p, f), y - YQ(f), goc3(z=-YQ(f)) @ V(*k); K["chan_" + s].append((f, g(khoa_chan(s, p, got, y)))); K["got_" + s].append((f, g1(got))); K["goi_" + s].append((f, g(k, 4))); K["nen_" + s].append((f, g1(z)))
        E_[f] = {**{k: [(f, v[-1][1])] for k, v in K.items() if v}, **{k: [(f, DD.cong(v, f))] for k, v in GX.items()}}
    vz = {f: (lambda G: (G["upperarm_l"][1][2] + G["upperarm_r"][1][2]) / 2 - VAI0)(DD.the_o(Q, E_[f], f)[1]) for f in F}; VZ = lambda f: float(np.interp(f, F, [vz[x] for x in F]))
    def cham(s, h, f):
        if h["k"] == "mat": return ap_mat(s, h, f)
        e = float(DD.cong(h["e"], f)[0]) if "e" in h else max(8., min(86., NGUA(h["z"] - VZ(f)))); p, hh, q = nam(X_TAY, h["z"], e); k = ben[s]; return p * k + V(0, cy, 0), khung3(hh * k, q * k) @ khung3(TAY[s]["h"], TAY[s]["q"]).T
    for s in "lr":
        T = tay[s]; H = T["cham"]; DUONG = []; X = [[]] * 0 + list(T["qua"])
        DUONG.append(em(X[0] + [(H[0]["tu"], cham(s, H[0], H[0]["tu"])[0])]) if X[0] else None)
        for a, b, q in zip(H, H[1:], X[1:]): DUONG.append(em([(a["den"], cham(s, a, a["den"])[0])] + q + [(b["tu"], cham(s, b, b["tu"])[0])]))
        DUONG.append(em([(H[-1]["den"], cham(s, H[-1], H[-1]["den"])[0])] + X[-1]) if len(X) > len(H) and X[-1] else None)
        for f in F:
            i = next((i for i, h in enumerate(H) if f <= h["den"]), None); w = float(DD.cong(T["bam"], f)[0]); c = float(DD.cong(T["c"], f)[0])
            if i is None: p, Rc = DUONG[-1](f), cham(s, H[-1], f)[1]
            elif f >= H[i]["tu"]: p, Rc = cham(s, H[i], f)
            else: p = DUONG[i](f); Rc = cham(s, H[i], f)[1] if i == 0 else DD._lan_quay(cham(s, H[i - 1], f)[1], cham(s, H[i], f)[1], DD.muot((f - H[i - 1]["den"]) / (H[i]["tu"] - H[i - 1]["den"])))
            v0 = Q["canh_" + s]; L_ = lambda k, d: np.array(DD.cong([(a, d if v is None else v) for a, v in T[k]], f), float); ca, ba = L_("canh", Q["canh_" + s]), L_("ban", Q["ban_" + s]); cu = DD.cong(T["cui"], f); D = {**E_[f], "bam_" + s: [(f, w)], "diem_" + s: [(f, p)], "cui_" + s: [(f, cu)], "canh_" + s: [(f, ca)]}
            G = DD.the_o(Q, {**D, "ban_" + s: [(f, ba)]}, f)[1]; m = np.array(DD.goc_ban(s, {**G, "hand_" + s: (Rc, G["hand_" + s][1])}), float); m = np.clip(np.nan_to_num(m), (-88, -75, -35), (84, 78, 25)); v = ba * (1 - c) + m * c
            if c < 1: Rv = DD.the_o(Q, {**D, "ban_" + s: [(f, v)]}, f)[1]["hand_" + s][0]; R = DD._lan_quay(Rv, Rc, c ** 2)
            else: R = Rc; v = V(v[0], 0, 0)
            K["bam_" + s].append((f, g1(w))); K["diem_" + s].append((f, g(p))); K["long_" + s].append((f, g((*(R @ TAY[s]["h"]), *(R @ TAY[s]["q"]))))); K["cui_" + s].append((f, g(cu, 4))); K["canh_" + s].append((f, g(ca, 3))); K["ban_" + s].append((f, g(v, 3))); K["ngon_" + s].append((f, g1(L_("ngon", Q["ngon_" + s]))))
    for f in F:          # mat nhin: chia cho co va dau
        yw, pt, rl = NH(f); H = goc3(x=-pt, y=rl, z=yw - YQ(f)); w0 = float(DD.cong(nghi, f)[0]); w = {b: w0 * np.array(_dau(Q["T"]["xoay"].get(b, np.eye(3))))[[1, 2, 0]] * (-1, 1, 1) for b in ("neck_01", "head")}          # nghi = 1: chia goc co / dau nhu the dung, 0: nhu cac clip leo thang
        for _ in range(9):
            G = DD.the_o(Q, {**E_[f], **{b: [(f, goc_kenh(b, w[b]))] for b in w}}, f)[1]; M = G["head"][0].T @ H; e = np.degrees([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) / 2; w["neck_01"] += .42 * e; w["head"] += .58 * e
        for b in w: K[b].append((f, g(goc_kenh(b, w[b]), 4)))
    return {**dict(ten=ten, n=n, the="khong", dich=dich, goc=goc, **them), **GX, **K}


if __name__ != "thang_vr":
    n = 34; cy = -.30; GC = V(0, -.30, .30); pc = lambda d: cong(PHA["pel"], GC + V(*d))
    # 0..9 buoc chan trai toi, nguoi do theo | 2..12 tay phai voi, nam thanh ngang mat | 7..18 tay trai voi cao | 10..19.5 chan phai nhac len thanh hai | 18..29 duoi chan phai, hai tay keo, chan trai day mui roi theo len | ..34 chung xuong
    THAN = xay("Thang_Bam", n, tuple(GC), [(0, (0, 0, 0)), (4, (0, -.035, 0)), (9, (0, -.150, .002)), (14, (0, -.245, .035)), (20, (0, -.285, .125)), (26, (0, -.298, .245)), (31, (0, -.30, .298)), (n, tuple(GC))], cy, nghi=[(0, 1), (12, 0), (n, 0)],
        pel=[(0, NGHI["pel"]), (3, (-.020, -.045, .938)), (8, (-.006, -.190, .920)), (13, (.034, -.272, .932)), (17.5, (.036, -.292, .962)), (22, (-.010, -.305, 1.046)), (26.5, (-.026, -.292, 1.152)), (30.5, pc((-.010, .002, .010))), (n, pc((0, 0, 0)))],
        nhin=[(0, NGHI["nhin"]), (5, (-3, 9, 0)), (11, (-2, 20, 0)), (17, (3, 27, 0)), (24, (2, 24, 0)), (n, PHA["nhin"])],
        pelvis=[(0, (0, 0, 0)), (4, (5, -1, -2)), (9, (7, 1, 4)), (14, (4, 3, 7)), (19, (6, 5, 7)), (25, (4, 3, 5)), (30, (1.5, 2.4, 3.5)), (n, PHA["pelvis"])],
        spine_01=[(0, (0, 0, 0)), (5, (2, 0, 1)), (10, (1, -1, 2)), (16, (-1, -2.5, -2)), (22, (0, -3, -2)), (29, (-1.8, -2, -1)), (n, PHA["spine_01"])],
        spine_03=[(0, (0, 0, 0)), (5.5, (2, 0, 3)), (11, (1, -1, 5)), (17, (-2, -3.5, -5)), (23, (-1, -3, -4)), (29.5, (-1.4, -2.2, -3)), (n, PHA["spine_03"])],
        spine_05=[(0, (0, 0, 0)), (6, (1, 0, 3)), (11.5, (0, -1, 4)), (17.5, (-2, -2, -5)), (24, (0, -1.5, -3)), (30, (-.2, -1.4, -1.7)), (n, PHA["spine_05"])],
        chan=dict(
            l=dict(cham=[dict(k="san", p=SAN["l"][:2], z=0, yaw=10, tu=0, den=2), dict(k="san", p=(.140, -.370), z=0, yaw=8, tu=9, den=21), dict(k="thanh", z=.30, yaw=12, tu=29, den=n)], qua=[[(5, (.140, -.180, .135))], [(23.5, (.140, -.410, .250)), (26.5, (.126, -.540, .440))]], yaw=[(25.5, 5)],
                got=[(0, 0), (1, 0), (3.5, 16), (6, 2), (8.5, -8), (10.5, 0), (14, 2), (18, 16), (21, 38), (24, 30), (27, 6), (29, 2), (31, 3), (n, P0["ban_l"][1])], goi=[(0, (.14, -1, 0)), (9, (.16, -1, 0)), (20, (.25, -1, .05)), (25, (.45, -1, .12)), (30, (.36, -1, .12)), (n, P0["ban_l"][3])]),
            r=dict(cham=[dict(k="san", p=SAN["r"][:2], z=0, yaw=-20, tu=0, den=10), dict(k="thanh", z=.60, yaw=-12, tu=19.5, den=n)], qua=[[(12.5, (-.165, -.130, .220)), (15, (-.165, -.315, .500)), (17.6, (-.132, -.520, .728))]], yaw=[(16.5, -4)],
                got=[(0, 0), (3, 2), (7, 18), (10, 44), (12.5, 48), (15.5, 20), (18, 0), (20, -4), (24, -9), (n, P0["ban_r"][1])], goi=[(0, (-.22, -1, 0)), (8, (-.24, -1, 0)), (13.5, (-.58, -1, .1)), (18.5, (-.90, -1, .12)), (n, P0["ban_r"][3])])),
        tay=dict(
            r=dict(cham=[dict(k="thanh", z=1.50, tu=12, den=n)], qua=[[(0, (-.28, -.02, .90)), (4, (-.300, -.200, 1.06)), (7.5, (-.262, -.465, 1.340)), (10, (-.200, -.610, 1.498)), (11.2, (-.184, -.657, 1.507))]], bam=[(0, 0), (1, 0), (8.5, 1), (n, 1)], c=[(0, 0), (5.5, 0), (10.5, 1), (n, 1)],
                canh=[(0, None), (4, (22, 20, 10, 58)), (9, (52, 22, 4, 72)), (n, (40, 20, 0, 70))], ban=[(0, None), (5, (46, -4, 0)), (9, (62, -18, 0)), (n, (62, -10, 0))], ngon=[(0, None), (5, .22), (9, -.05), (11.3, 0), (12.6, .44), (14, .62), (16, .60), (n, .60)], cui=[(0, (-.45, .5, -.8)), (7, (-.55, .25, -.9)), (14, (-.40, .15, -1)), (22, (-.42, .2, -1)), (n, (-.5, .3, -1))]),
            l=dict(cham=[dict(k="thanh", z=1.80, tu=18, den=n)], qua=[[(0, (.305, -.08, .90)), (5, (.335, -.10, .96)), (9, (.330, -.320, 1.20)), (13, (.262, -.545, 1.600)), (16, (.206, -.622, 1.790)), (17.2, (.186, -.663, 1.780))]], bam=[(0, 0), (4, 0), (13, 1), (n, 1)], c=[(0, 0), (11, 0), (16.5, 1), (n, 1)],
                canh=[(0, None), (4, (-8, 16, 14, 30)), (9, (20, 20, 10, 62)), (14, (62, 22, 4, 70)), (n, (40, 20, 0, 70))], ban=[(0, None), (6, (20, 2, 0)), (11, (50, -8, 0)), (15, (62, -18, 0)), (n, (62, -10, 0))], ngon=[(0, None), (9, .24), (15, -.06), (17.4, 0), (18.7, .44), (20, .62), (22, .60), (n, .60)], cui=[(0, (.45, .5, -.8)), (11, (.45, .15, -.9)), (18, (.22, -.05, -1)), (25, (.34, .1, -1)), (n, (.5, .3, -1))])),
        ket_thuc=("Thang_Dung", 0), pha=dict(buoc=(0, 12), dap=(12, 21), day=(21, 29), yen=(29, n)), thang=dict(cach=.75, tu=1, z0=0))
