import math, numpy as np, don_danh as DD
from khung import *
from buoc_di import song, truc_ban
GHI = "Ngoi nghi ben lua (lap 4 giay): chan trai gap nam tren san, goi phai dung, cang tay phai gac tren goi, tay trai chong san; tho cham, dau gat gu nhe. File do may sinh, muon chinh thi sua don/tay_khong_ngoi_nghi_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_ngoi_nghi"


# ---------------------------------------------------------------- ban chan nam nghieng
def co_the(s, v):
    """Ban chan so voi cang chan: v = (duoi mui +, long ban chan quay vao trong +, mui khep vao trong +) do."""
    k = 1 if s == "l" else -1; return goc3(x=v[0]) @ goc3(y=k * v[1]) @ goc3(z=-k * v[2])


def khop_chan(D, s, f, p, g):
    """-> (goc pelvis o, Rp, khop goi, R cang chan) khi co chan o p, goi huong g (toa do san)."""
    T = DD.goc_the("khong")["T"]; Rp = T["xoay"]["pelvis"] @ goc3(*DD.cong(D["pelvis"], f)); o = GOC["pelvis"] + V(*T["hong"]) + DD.cong(D["hong"], f); a0, b0, c0 = (GOC[k + s] for k in ("thigh_", "calf_", "foot_")); J = o + Rp @ (a0 - GOC["pelvis"])
    e, w = hai_doan(J, V(*p), np.linalg.norm(b0 - a0), np.linalg.norm(c0 - b0), V(*g)); return o, Rp, e, w, khung3(w - e, V(*g)) @ khung3(c0 - b0, V(0, -1, 0)).T


def _nhan(a, b):
    """Tich quaternion (w, x, y, z), tinh ca loat."""
    (p, x, y, z), (q, u, v, w) = (np.moveaxis(np.asarray(k, float), -1, 0) for k in (a, b)); return np.stack([p * q - x * u - y * v - z * w, p * u + x * q + y * w - z * v, p * v - x * w + y * q + z * u, p * w + x * v - y * u + z * q], -1)


def _qx(g): g = np.radians(np.asarray(g, float)) / 2; o = np.zeros_like(g); return np.stack([np.cos(g), np.sin(g), o, o], -1)


def _qz(g): g = np.radians(np.asarray(g, float)) / 2; o = np.zeros_like(g); return np.stack([np.cos(g), o, o, np.sin(g)], -1)


def _lech(x, rp, r):
    """x = (..., (yaw, got, gap, w)) -> goc lech (do) giua huong tron duoc va huong can co; phat khi hai huong nguoc han nhau (tron khong on dinh)."""
    a = _nhan(_qz(x[..., 0]), _qx(x[..., 1])); b = _nhan(rp, _qx(x[..., 2])); d = (a * b).sum(-1); b = np.where(d[..., None] < 0, -b, b); w = x[..., 3:4]; q = a * (1 - w) + b * w; q = q / np.linalg.norm(q, axis=-1, keepdims=True); return 2 * np.degrees(np.arccos(np.clip(np.abs((q * r).sum(-1)), 0, 1))) + 400 * np.maximum(0, .012 - np.abs(d))


def _tim(R, Rp, cu=None, w0=None):
    """Tim (yaw, got, gap, w) de ban chan nam dung huong R: do tho tren luoi roi tinh dan; cu = loi giai khung truoc; w0 = giu w co dinh."""
    r, rp = DD._ra_q(R), DD._ra_q(Rp); W = np.array([w0]) if w0 is not None else np.arange(.3, .86, .05)
    def tinh_dan(x, b=6.):
        x = x.copy(); t = _lech(x, rp, r)
        while b > .01:
            D = np.array([[i, j, k, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) for l in ((-1, 0, 1) if w0 is None else (0,))], float) * b * (1, 1, 1, .006); Y = x + D; Y[:, 3] = np.clip(Y[:, 3], min(.3, W[0]), max(.86, W[0])); c = _lech(Y, rp, r); i = int(c.argmin())
            if c[i] < t - 1e-6: x, t = Y[i], c[i]
            else: b /= 2
        return t, x
    if cu is not None:
        k = tinh_dan(np.array([*cu[:3], cu[3] if w0 is None else w0]), 2.)
        if k[0] < 1.5: return k
    G = np.arange(-180, 180, 12.); X = np.stack(np.meshgrid(G, G, G, W, indexing="ij"), -1).reshape(-1, 4); c = np.concatenate([_lech(x, rp, r) for x in np.array_split(X, 12)]); return min((tinh_dan(X[i], 8.) for i in np.argsort(c)[:160:20]), key=lambda k: k[0])


def goi_vuong(D, s, f, p, g):
    """Huong goi g chinh cho vuong goc voi duong hong - co chan: gap goi nhieu ma g nghieng theo duong do thi may lat nguoc dui 180 do."""
    T = DD.goc_the("khong")["T"]; J = GOC["pelvis"] + V(*T["hong"]) + DD.cong(D["hong"], f) + T["xoay"]["pelvis"] @ goc3(*DD.cong(D["pelvis"], f)) @ (GOC["thigh_" + s] - GOC["pelvis"]); d = don(V(*p) - J); g = V(*g); return tuple(round(float(x), 5) for x in don(g - d * (g @ d)))


def chan_tu_do(D, s, K):
    """Ban chan xoay tu do (vd nam nghieng tren ma ngoai). Kenh chan_* chi cho quay mui va nhac got, nen tron no voi kenh chan_h_* (theo hong) o muc w = theo_hong: hai huong tron lai cho ra huong nghieng.
    K = [(khung, co chan (x, y, z), huong goi, R ban chan can co, w hoac None = tu tim)]; may tinh tu the o moi 1/4 khung nen khoa phai day 1/4 khung -> dict khoa cho chan_s, got_s, chan_h_s, goi_s, cot theo_hong."""
    O = dict(chan=[], got=[], chan_h=[], goi=[], w=[], lech=[]); cu = None; r5 = lambda *z: tuple(round(float(i), 5) for i in z)
    for f, p, g, R, w in K:
        o, Rp, _, p, _ = khop_chan(D, s, f, p, g); e, x = _tim(R, Rp, cu, w); cu = x; w = float(x[3]); t = truc_ban(s, x[1], x[0]); q = p - t; nh = q[2] - GOC["foot_" + s][2]; nh = nh + (max(.11, nh) - nh) * DD.muot(w / .3); a = V(q[0], q[1], nh + GOC["foot_" + s][2]) + t
        O["chan"].append((f, r5(q[0], q[1], nh, x[0]))); O["got"].append((f, r5(x[1])[0])); O["chan_h"].append((f, r5(*(Rp.T @ ((p - a * (1 - w)) / w - o) if w > 1e-6 else Rp.T @ (p - o)), x[2]))); O["goi"].append((f, r5(*don(np.linalg.solve((1 - w) * np.eye(3) + w * Rp, don(g)))))); O["w"].append((f, round(w, 5))); O["lech"].append(round(float(e), 1))
    return O


def day_ban(s, p, R):
    """Diem thap nhat (m) cua ban chan (giay thuong) khi co chan o p, huong R."""
    a, b = GOC["foot_" + s], GOC["ball_" + s]; k = 1 if s == "l" else -1; C = [(a[0], a[1] + .062, .030, .022, .024), (a[0], a[1] + .035, .036, .034, .034), (a[0], a[1] - .03, .046, .038, .042), (b[0], b[1] + .05, .036, .043, .034), (b[0], b[1] + .01, .027, .045, .026), (b[0], b[1] - .03, .022, .043, .020), (b[0] + k * .006, b[1] - .078, .016, .024, .013)]
    return min((p + R @ (V(x + u * rx, y, z + v * rz) - a))[2] for x, y, z, rx, rz in C for u, v in ((1, 0), (-1, 0), (0, 1), (0, -1), (.7, .7), (.7, -.7), (-.7, .7), (-.7, -.7)))


def doan_tu_do(D, s, F, co, goi, dung, khop, u, w):
    """chan_tu_do cho mot doan: F = cac khung (cach 1/4); moi tham so la bo khoa: co = co chan, goi = huong goi, dung = (yaw, nhac got) cua ban chan dung tren san, khop = goc co chan (xem co_the), u = 0 theo `dung` .. 1 theo `khop`, w = muc tron (None = tu tim khi u du lon)."""
    c = lambda K, f: DD.cong(K, f); K = []
    for f in F:
        p, g, d = c(co, f), c(goi, f), c(dung, f); W = float(c(w, f)[0])
        for _ in range(4):          # khong cho ban chan lun duoi san: nhac co chan len vua du
            g = goi_vuong(D, s, f, p, c(goi, f)); R = DD._lan_quay(goc3(z=d[0]) @ goc3(x=d[1]), khop_chan(D, s, f, p, g)[4] @ co_the(s, c(khop, f)), float(c(u, f)[0])); p = p + V(0, 0, max(0., .001 - day_ban(s, p, R))) * min(1, 4 * float(c(u, f)[0]))
        K.append((f, p, g, R, W if W < .399 else None))
    return chan_tu_do(D, s, K)


def tren_dui(D, s, f, co, x=(.085, .130, 0.), cheo_=.18):
    """Ban tay up len dau goi ben s (ban chan dat o co = (x, y, z)): -> (co tay, huong + long ban tay); x = (lui ve phia hong, cach truc dui, sang trai) m, cheo_ = mui tay cheo vao trong."""
    k_ = 1 if s == "l" else -1; o, Rp, k, _, _ = khop_chan(D, s, f, co, DD.cong(D["goi_" + s], f)); t = don(o + Rp @ (GOC["thigh_" + s] - GOC["pelvis"]) - k); m = don(k - V(*co)); m = don(m - t * (m @ t)); return k + t * x[0] + m * x[1] + V(x[2], 0, 0), V(*don(-t - m * .25 + V(-k_ * cheo_, 0, 0)), *(-m))


def the_goc_ngoi():
    """Tu the khung 0 cua NgoiNghi: (G, {ben: (co tay, huong + long ban tay)}) de cac dong tac ngoi xuong, dung day noi vao."""
    G = DD.the_o(DD.goc_the("khong"), THAN, 0.)[1]; return G, {s: (tuple(G["hand_" + s][1]), (*(G["hand_" + s][0] @ TAY[s]["h"]), *(G["hand_" + s][0] @ TAY[s]["q"]))) for s in "lr"}


# ---------------------------------------------------------------- the ngoi (dung chung cho NgoiXuong, DungDay): toa do san
NG = dict(hong=(.012, .235, -.819), pelvis=(-17, 5, -4), spine_01=(11, 5, 0), spine_03=(13, 6, -1), spine_05=(12, 3, -2), neck_01=(4, -6, 2), head=(0, -5, 3), clavicle_l=(0, 0, 0), clavicle_r=(0, 0, 0),
    chan_r=(-.155, -.255, 0, -20), goi_r=(-.24, -.30, 1),
    co_l=(.065, -.185, .066), goi_l=(.95, -.30, -.02), ban_l_=(38, 16, -6),
    tay_r=(-.160, -.265, .527), cui_r=(-.8, .1, -.6), ban_r=(62, 34, -6), ngon_r=.42,
    tay_l=(.470, .374, .058), cui_l=(0, 1, .1), long_l=(.66, .735, -.155, -.104, -.115, -.988), ban_l=(-74, -60, 0), ngon_l=-.9)
n = 120
K2 = lambda v: [(0, v), (n, v)]
S_ = lambda b, *t: [(f, tuple(round(x + y, 4) for x, y in zip(NG[b], v))) for f, v in song(n, *t)]          # dao dong quanh the ngoi
# mot nhip tho 4 giay (hit vao cao nhat o khung 50): nguc nang len, vai nhac nhe; dau tre hon nguc, liec ngon lua
THAN = dict(ten="TayKhong_NgoiNghi", n=n, the="khong", lap=True, dich=(0, 0), dat=True, pha={}, **{b: K2(NG[b]) for b in ("hong", "pelvis", "chan_r", "ngon_r", "cui_l", "long_l", "ban_l", "ngon_l")},
    spine_01=S_("spine_01", (0, -.5, 46), (0, .3, 30), (0,)), spine_03=S_("spine_03", (0, -1.1, 48), (0, .3, 34), (0, .3, 20)), spine_05=S_("spine_05", (0, -1.5, 52), (0, .2, 38), (0, .4, 26)),
    neck_01=S_("neck_01", (0, 1.4, 58, .5, 20), (0, -.4, 40), (0, 1.6, 84)), head=S_("head", (0, .8, 70, .9, 26), (0, -.8, 50), (0, 2.6, 90, .8, 30)),
    clavicle_l=S_("clavicle_l", (0,), (0, .8, 50), (0,)), clavicle_r=S_("clavicle_r", (0,), (0, 1.6, 52), (0,)),
    goi_r=S_("goi_r", (0, .020, 70), (0,), (0,)), got_r=K2(0), chan_h_r=K2((0, 0, -.8, 0)),
    bam_r=K2(1), diem_r=S_("tay_r", (0, .006, 72), (0, .003, 50), (0, .003, 54)), cui_r=S_("cui_r", (0,), (0,), (0, .03, 54)), ban_r=S_("ban_r", (0,), (0, 2.5, 66), (0,)),
    bam_l=K2(1), diem_l=K2(NG["tay_l"]))
R_ = khop_chan(THAN, "l", 0, NG["co_l"], NG["goi_l"])[4] @ co_the("l", NG["ban_l_"]); O = chan_tu_do(THAN, "l", [(f, NG["co_l"], NG["goi_l"], R_, None) for f in (0, n)])
THAN.update(chan_l=O["chan"], got_l=O["got"], chan_h_l=O["chan_h"], goi_l=O["goi"], theo_hong=[(f, (w, 0)) for f, w in O["w"]])
if __name__ == "__main__": print("chan trai nghieng: lech %.1f do, w %.2f, cho thap nhat %.0f mm" % (O["lech"][0], O["w"][0][1], day_ban("l", V(*NG["co_l"]), R_) * 1000), O["got"][0], O["chan_h"][0])
