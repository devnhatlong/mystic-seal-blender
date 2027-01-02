"""Than nguoi mac dinh lam khuon de may do: moi mon do dung cac ham nay de om vua nguoi, khong phai do lai.   from om_nguoi import *   (da gom san bo_dung / khung)
  P_, N_        dinh va phap tuyen cua nguoi o the goc;   nguoi() -> vat "_nguoi" (dat xam, da gan xuong) de chup cung, xoa no truoc finish()
  vong_than(z, day=0, n=48)          vong quanh than o do cao z (chi than, khong tinh tay), phong ra `day` m. Diem 0 o giua lung (+Y), di qua ben TRAI nhan vat (+X), giua nguc la diem n/2
  vong_chi(xuong, t, day=0, n=24)    vong quanh tay / chan: xuong 'upperarm_l', 'lowerarm_r', 'thigh_l', 'calf_r'...; t = 0..1 doc xuong (cho phep -.3..1.2); diem 0 o phia +Y, di theo chieu qua +X
  ra_ngoai(P, day)                   day cac diem P dang nam trong nguoi (hoac gan hon `day`) ra cach da it nhat `day`
  an_theo_nguoi(o, loc=None, mem=0)  trong so xuong lay tu diem da gan nhat (noi suy trong tam giac). loc: chi giu cac xuong co ten bat dau bang mot trong cac chuoi nay. mem: so lan lam mem
  tron_xuong(o, {xuong: mang 0..1})  ghi trong so tu tinh san (tu chuan hoa)"""
import sys; from bo_dung import *
_Z = np.load(os.path.join(HERE, "..", "nguoi_mac_dinh", "mau_than.npz")); P_, _W, _TEN = _Z["V"].astype(float), _Z["W"], [str(x) for x in _Z["ten"]]; _F = _Z["F"]; _T = np.concatenate([_F[:, [0, 1, 2]], _F[:, [0, 2, 3]]])
def _phap():
    n = np.cross(P_[_T[:, 1]] - P_[_T[:, 0]], P_[_T[:, 2]] - P_[_T[:, 0]]); N = np.zeros_like(P_); [np.add.at(N, _T[:, k], n) for k in range(3)]; return N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12)
N_ = _phap(); BVH = BVHTree.FromPolygons(P_.tolist(), _T.tolist()); _top = _W.argmax(1); _nh = np.array([0 if n.startswith(("pelvis", "spine", "clavicle", "neck", "thigh")) else 1 for n in _TEN])[_top]
_BT = BVHTree.FromPolygons(P_.tolist(), [t for t in _T.tolist() if not any(_nh[v] for v in t)])          # chi than, co, dui


def nguoi(mau=(.35, .29, .25)):
    o = mesh("_nguoi", P_, _F.tolist(), Nut("_dat").xong(mau, .8)); [setattr(p, "use_smooth", True) for p in o.data.polygons]; return set_weights(o, _TEN, _W)


def _vong(B, c, u, v, day, n, xa=.45):
    r = np.empty(n); a = np.arange(n) / n * 2 * np.pi
    for i, g in enumerate(a):
        d = u * math.cos(g) + v * math.sin(g); h = B.ray_cast(Vector(c + d * xa), Vector(-d), xa); r[i] = xa - h[3] if h[0] is not None else np.nan
    ok = ~np.isnan(r); r = np.interp(np.arange(n), np.nonzero(ok)[0], r[ok], period=n); r = r + day; return c + (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v) * r[:, None]


def vong_than(z, day=0., n=48): return _vong(_BT, V(0, np.interp(z, [.93, 1.1, 1.3, 1.45, 1.6], [0., .01, .015, .02, .0]), z), V(0, 1, 0), V(1, 0, 0), day, n)


def vong_chi(xuong, t, day=0., n=24):
    a, b = BONE[xuong]; d = don(b - a); u = don(V(0, 1, 0) - d * d[1]); v = cheo(u, d); v = v if v[0] > 0 else -v; i = [k for k, w in enumerate(_TEN) if w.startswith(xuong.rsplit("_", 1)[0][:5]) or w.startswith(("upperarm", "lowerarm", "hand") if "arm" in xuong else ("thigh", "calf", "foot"))]
    k = "_B" + ("a" if "arm" in xuong else "c") + xuong[-1]
    if k not in globals():
        h = ("upperarm", "lowerarm", "hand", "clavicle") if "arm" in xuong else ("thigh", "calf", "foot"); m = np.array([n.startswith(h) and n.endswith(xuong[-1]) for n in _TEN])[_top]; globals()[k] = BVHTree.FromPolygons(P_.tolist(), [q for q in _T.tolist() if all(m[x] for x in q)])
    return _vong(globals()[k], a + (b - a) * t, u, v, day, n, .22)


def ra_ngoai(P, day):
    P = np.array(P, float); S = P.reshape(-1, 3)
    for i, p in enumerate(S):
        q, n, _, d = BVH.find_nearest(Vector(p)); q, n = np.array(q), np.array(n); k = (p - q) @ n
        if k < day: S[i] = p + n * (day - k)
    return S.reshape(P.shape)


def an_theo_nguoi(o, loc=None, mem=0):
    V0 = verts(o); W = np.empty((len(V0), len(_TEN)))
    for i, p in enumerate(V0):
        q, _, f, _ = BVH.find_nearest(Vector(p)); a, b, c = P_[_T[f]]; M = np.stack([a - c, b - c], 1); s, t = np.linalg.lstsq(M, np.array(q) - c, rcond=None)[0]; W[i] = np.clip([s, t, 1 - s - t], 0, 1) @ _W[_T[f]]
    if loc: W = W * np.array([n.startswith(tuple(loc)) for n in _TEN])
    E = np.array([e.vertices[:] for e in o.data.edges]) if mem else None
    for _ in range(mem): A = np.zeros_like(W); n = np.zeros(len(W)); [(np.add.at(A, E[:, a], W[E[:, b]]), np.add.at(n, E[:, a], 1)) for a, b in ((0, 1), (1, 0))]; W = .5 * W + .5 * A / np.maximum(n, 1)[:, None]
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-9); ghi_trong_so(o, list(_TEN), W); return o


def tron_xuong(o, D): k = list(D); W = np.stack([np.broadcast_to(np.asarray(D[n], float), len(o.data.vertices)) for n in k], 1); ghi_trong_so(o, k, W / np.maximum(W.sum(1, keepdims=True), 1e-9)); return o


if __name__ == "__main__":
    for z in (.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.38, 1.44): R = vong_than(z); print("than z %.2f: x %.3f..%.3f  y %.3f..%.3f" % (z, R[:, 0].min(), R[:, 0].max(), R[:, 1].min(), R[:, 1].max()))
    for b in ("upperarm_l", "lowerarm_l", "thigh_l", "calf_l"):
        for t in (0.15, .5, .85): R = vong_chi(b, t); c = R.mean(0); print(b, t, "ban kinh %.3f..%.3f" % (np.linalg.norm(R - c, axis=1).min(), np.linalg.norm(R - c, axis=1).max()))
    H = P_[_top == _TEN.index("head")]; print("dau", H.min(0).round(3), H.max(0).round(3)); print("ban tay", P_[[n.startswith("hand_l") for n in np.array(_TEN)[_top]]].min(0).round(3), "ban chan", P_[[n.startswith(("foot_l", "ball_l")) for n in np.array(_TEN)[_top]]].min(0).round(3), P_[[n.startswith(("foot_l", "ball_l")) for n in np.array(_TEN)[_top]]].max(0).round(3))
