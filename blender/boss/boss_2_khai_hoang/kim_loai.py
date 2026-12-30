"""Thu vien kim loai va hoa tiet cham noi dung chung cho Boss 2 Khai Hoang.   Dung:  from kim_loai import *      (da gom san bo_dung va khung)
Bon nhom: 1) vat lieu dong / sat / giap / thep / da / xich   2) ham do cao hoa tiet   3) nan khoi bang truong khoang cach (Khoi) va tam giap   4) su tu vai, su tu goi, bom nguc.
QUY TAC: luon goi mon(high) truoc khi chup hoac nuong - no tinh canh mon va khe ban, vat lieu doc tu do."""
from bo_dung import *
import hashlib, inspect
try: import openvdb
except ImportError: openvdb = None
F4 = np.float32


# ================================================================== 0. luoi nhanh, do canh mon
def luoi(name, v, q, mat=None, smooth=True):
    """Tao vat tu mang dinh (n, 3) va mang mat (m, 3|4), nhanh hon mesh() nhieu lan voi luoi vai tram nghin mat."""
    v, q = np.asarray(v, F4), np.asarray(q, np.int32); me = bpy.data.meshes.new(name); n, k = q.shape; me.vertices.add(len(v)); me.vertices.foreach_set("co", v.ravel()); me.loops.add(n * k); me.loops.foreach_set("vertex_index", q.ravel())
    me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, n * k, k, np.int32)); me.polygons.foreach_set("use_smooth", np.full(n, smooth)); me.update(calc_edges=True)
    if mat: me.materials.append(mat)
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o); return o


def _lang(X, a, b, deg, n):
    """Lam tron Laplace n lan mang X (n dinh, 3) theo canh a-b."""
    m = len(X); X = X.copy()
    for _ in range(n):
        for c in range(X.shape[1]): X[:, c] = .5 * X[:, c] + .5 * (np.bincount(a, X[b, c], m) + np.bincount(b, X[a, c], m)) / deg
    return X


def mon(o, nho=2.2, to=7., canh=1., khe=1., them=None):
    """Tinh canh loi bi mon sang va khe lom dong ban cho vat o (ban high), ghi vao thuoc tinh 'mon' ma moi vat lieu trong tep nay doc. nho, to: hai co chi tiet tinh bang so canh luoi. canh, khe: do manh. them: mang (n,) 0..1 cong vao khe (vung nen can toi, vi du ngoai hoa tiet noi).
    Dung:  mon(high)   # goi sau cung, sau moi deform(), truoc shoot()/bake()."""
    P, N = verts(o), normals(o); E = np.empty(len(o.data.edges) * 2, np.int32); o.data.edges.foreach_get("vertices", E); a, b = E[::2], E[1::2]; deg = np.maximum(np.bincount(a, minlength=len(P)) + np.bincount(b, minlength=len(P)), 1).astype(float)
    L = np.median(np.linalg.norm(P[a] - P[b], axis=1)) + 1e-9; n1, n2 = max(int(nho ** 2), 1), max(int(to ** 2), 2); S1 = _lang(P, a, b, deg, n1); S2 = _lang(S1, a, b, deg, n2 - n1)
    k1 = np.einsum("ij,ij->i", P - S1, N) / (L * nho); k2 = np.einsum("ij,ij->i", P - S2, N) / (L * to); e = np.maximum(ss(.035, .16, k1), .8 * ss(.05, .26, k2)) * canh; c = np.maximum(ss(.03, .20, -k1) * .8, ss(.03, .24, -k2)) * khe; c = c if them is None else np.maximum(c, them)
    s = _lang(np.stack([e, c], 1), a, b, deg, 1); return paint(o, "mon", np.stack([s[:, 0].clip(0, 1), s[:, 1].clip(0, 1), np.ones(len(P))], 1))


# ================================================================== 1. vat lieu
def _ct(n):
    """canh (0..1), khe (0..1) tu thuoc tinh 'mon'; vat chua goi mon() thi lay tam tu Pointiness (chi co trong Cycles)."""
    s = n.add("ShaderNodeSeparateColor"); n.put(s.inputs[0], n.attr_color("mon")); p = n.cavity(); p = n.math("ADD", p, n.math("MULTIPLY", n.math("LESS_THAN", p, .02), .5)); f = s.outputs[2]
    return n.mix(n.ramp(p, (.52, 0), (.62, 1)), s.outputs[0], f), n.mix(n.ramp(p, (.38, 1), (.485, 0)), s.outputs[1], f)


def _xuoc(n, d=1.):
    """Vet xuoc manh, dai, thua, nhieu huong, 0..1."""
    r = None
    for i, (rot, st, sc) in enumerate((((.3, .5, .2), (1, 38, 38), 11), ((1.2, -.4, .9), (40, 1, 40), 9), ((-.5, .9, 2.1), (36, 36, 1), 10))):
        t = n.add("ShaderNodeTexNoise"); t.inputs["Scale"].default_value = sc * d; t.inputs["Detail"].default_value = 1.5; t.inputs["Distortion"].default_value = .15; n.t.links.new(n.map(st, rot), t.inputs["Vector"]); q = n.math("MULTIPLY", n.ramp(t.outputs[0], (.66, 0), (.74, 1)), n.ramp(n.noise((5.1, 7.3, 6.1)[i] * d, 2), (.50, 0), (.62, 1))); r = q if r is None else n.math("MAXIMUM", r, q)
    return r


VANG = dict(sang="#DAC28E", vua="#977F53", toi="#4F3D27", canh="#F4E4BC", ri="#3F2A1A")          # dong co do tu anh chinh: it bao hoa hon MAU vi AgX day mau len


def _dong(n, c, k, x, cu, xanh, sang):
    """Lop dong thau cu: tra ve mau, nham, kim loai, do cao."""
    lon, vua, min_ = n.noise(7, 5, .6, .4), n.noise(34, 6, .62, .3), n.noise(210, 4, .6); g = lambda h, f=1.: tuple(v * f * sang for v in srgb(h))
    m = n.mix(g(VANG["toi"]), g(VANG["vua"]), n.ramp(n.mix(n.mix(lon, vua, .55), n.noise(120, 5, .7), .38), (.24 + .16 * cu, 0), (.62 + .06 * cu, 1))); m = n.mix(m, g(VANG["sang"]), n.math("MULTIPLY", n.ramp(n.mix(n.mix(vua, lon, .5), n.noise(95, 5, .7), .35), (.42, 0), (.62, 1)), .85 - .4 * cu))
    m = n.mix(m, srgb(VANG["ri"]), n.math("MULTIPLY", n.ramp(n.noise(19, 6, .7, .8), (.54, 0), (.72, 1)), .10 + .55 * cu))          # dom gi nau
    e = n.math("MULTIPLY", c, n.ramp(vua, (.22, .45), (.55, 1.))); m = n.mix(m, g(VANG["canh"]), n.math("MULTIPLY", e, .92)); m = n.mix(m, g(VANG["sang"]), n.math("MULTIPLY", x, .5))
    v = n.math("MULTIPLY", n.math("MULTIPLY", n.ramp(n.noise(26, 5, .65, .5), (.50, 0), (.64, 1)), n.ramp(k, (.10, .12), (.6, 1))), xanh); m = n.mix(m, srgb("#4C6A5B"), v)                 # chut xanh dong trong khe
    ro = n.math("MULTIPLY", n.ramp(n.noise(150, 3, .5), (.30, 1), (.40, 0)), n.ramp(vua, (.35, 1), (.60, .25)))          # ro cham li ti
    kk = n.math("MAXIMUM", n.math("MULTIPLY", n.ramp(k, (.03, 0), (.45, 1)), .88 + .12 * cu, clamp=True), n.math("MULTIPLY", ro, .75)); m = n.mix(m, srgb("#0E0905"), kk)
    r = n.mix(n.mix(n.ramp(vua, (.3, .40), (.7, .60)), .74, kk), .27, n.math("MULTIPLY", e, .85)); r = n.math("ADD", r, n.math("MULTIPLY", n.math("SUBTRACT", min_, .5), .22)); mt = n.mix(n.mix(1., .55, kk), .15, v)
    h = n.math("SUBTRACT", n.math("ADD", n.math("MULTIPLY", vua, .55), n.math("MULTIPLY", min_, .30)), n.math("MULTIPLY", ro, .55)); return m, r, mt, n.math("SUBTRACT", h, n.math("MULTIPLY", x, .5))


def _sat(n, c, k, x, cu, gi, sang):
    """Lop sat den oxy hoa."""
    lon, vua, min_ = n.noise(5, 5, .6, .5), n.noise(28, 6, .65, .3), n.noise(190, 4, .62); g = lambda h, f=1.: tuple(v * f * sang for v in srgb(h))
    m = n.mix(g("#34322F"), g("#6A6761"), n.ramp(n.mix(n.mix(lon, vua, .5), n.noise(110, 5, .7), .40), (.38, 0), (.62, 1))); m = n.mix(m, g("#7F7D77"), n.math("MULTIPLY", n.ramp(vua, (.54, 0), (.72, 1)), .5 - .25 * cu))
    e = n.math("MULTIPLY", c, n.ramp(vua, (.25, .35), (.58, 1.))); m = n.mix(m, g("#B9B8B1"), n.math("MULTIPLY", e, .85)); m = n.mix(m, g("#A09F99"), n.math("MULTIPLY", x, .55))
    q = n.math("MULTIPLY", n.ramp(n.noise(16, 7, .72, .9), (.53, 0), (.68, 1)), n.mix(gi, min(gi * 2.2, 1.), n.ramp(k, (.1, 0), (.7, 1)))); m = n.mix(m, n.mix(srgb("#4A2A17"), srgb("#2A1710"), n.ramp(min_, (.4, 0), (.6, 1))), q)
    kk = n.math("MULTIPLY", n.ramp(k, (.05, 0), (.6, 1)), .85); m = n.mix(m, srgb("#0B0A0A"), kk)
    r = n.mix(n.mix(n.ramp(vua, (.3, .42), (.7, .64)), .82, n.math("MAXIMUM", q, kk)), .30, n.math("MULTIPLY", e, .8)); r = n.math("ADD", r, n.math("MULTIPLY", n.math("SUBTRACT", min_, .5), .25)); mt = n.mix(1., .25, n.math("MAXIMUM", q, n.math("MULTIPLY", kk, .7)))
    h = n.math("ADD", n.math("MULTIPLY", vua, .6), n.math("ADD", n.math("MULTIPLY", min_, .35), n.math("MULTIPLY", q, .25))); return m, r, mt, n.math("SUBTRACT", h, n.math("MULTIPLY", x, .5))


def _phu(n, m, r, mt, k, mau, ban, bun):
    """Lop phu: bui dat trong khe, bun phia duoi cao do bun, mau kho ban toe. Thuoc tinh tuy chon: 'mau_' (ve mau), 'ban_' (ve bui)."""
    b = n.math("MULTIPLY", n.ramp(n.noise(13, 6, .68, .5), (.44, 0), (.64, 1)), n.mix(.22, 1., k)); b = n.math("MULTIPLY", b, ban); b = n.math("MAXIMUM", b, n.math("MULTIPLY", n.attr("ban_"), n.ramp(n.noise(30, 6, .7), (.35, .2), (.6, 1))))
    if bun is not None:
        s = n.add("ShaderNodeSeparateXYZ"); n.t.links.new(n.co, s.inputs[0]); z = n.math("ADD", s.outputs[2], n.math("MULTIPLY", n.math("SUBTRACT", n.noise(11, 6, .7), .5), bun * .9)); b = n.math("MAXIMUM", b, n.ramp(n.math("DIVIDE", z, bun * 2), (.22, .9), (.5, 0)))
    m = n.mix(m, n.mix(srgb("#3B3126"), srgb("#5B4F3F"), n.noise(60, 4)), n.math("MULTIPLY", b, .85)); r = n.mix(r, .93, b); mt = n.mix(mt, 0., n.math("MULTIPLY", b, .9))
    a = n.attr("mau_"); t = n.noise(8.5, 3, .5, .6); u = n.noise(48, 5, .6, .4); v = n.voro(42); g = n.math("MULTIPLY", n.ramp(v, (.12, 1), (.22, 0)), n.ramp(t, (.50, 0), (.58, 1)))
    s = n.math("MAXIMUM", n.ramp(n.mix(t, u, .28), (.565, 0), (.60, 1)), g); s = n.math("MULTIPLY", s, n.ramp(mau, (0, 0), (.02, 1))) if mau else 0.
    if mau: s = n.math("MULTIPLY", s, n.ramp(n.noise(3.2, 3, .5), (.60 - .28 * min(mau, 1), 0), (.70 - .28 * min(mau, 1), 1)))
    s = n.math("MAXIMUM", s, n.ramp(n.math("ADD", a, n.math("MULTIPLY", n.math("SUBTRACT", u, .5), .8)), (.42, 0), (.55, 1))); s = n.math("MULTIPLY", s, n.ramp(a, (0, 0), (.01, 1)) if not mau else 1.)
    return n.mix(m, n.mix(srgb("#170504"), srgb("#3A0D0A"), u), n.math("MULTIPLY", s, .93)), n.mix(r, n.ramp(u, (.3, .30), (.7, .62)), s), n.mix(mt, 0., s)


def dong(ten="Dong", cu=.45, xanh=.30, mau=0., ban=.25, sang=1., bun=None, k=.32):
    """Dong thau / vang co xin mau (giap vai, goi, bao tay, day dai). cu 0..1: gia (nau den nhieu hon); xanh: gi dong trong khe; mau: 0..1 vet mau kho ban ngau nhien; ban: bui dat; sang: nhan do sang; bun: cao do z (m) duoi do dinh bun.
    Them tuy cho: paint(o, 'mau_', arr) ve mau, paint(o, 'ban_', arr) ve bui.   Dung:  high.data.materials.append(dong())"""
    n = Nut(ten); c, q = _ct(n); m, r, mt, h = _dong(n, c, q, _xuoc(n), cu, xanh, sang); m, r, mt = _phu(n, m, r, mt, q, mau, ban, bun); return n.xong(m, r, mt, h, k, .0016)


def sat(ten="Sat", cu=.4, gi=.22, mau=0., ban=.25, sang=1., bun=None, k=.36):
    """Sat / thep den oxy hoa, canh mon xam xanh, chut gi set (gi 0..1). Tham so khac nhu dong().   Dung:  sat(gi=.4, bun=.3) cho giay sat."""
    n = Nut(ten); c, q = _ct(n); m, r, mt, h = _sat(n, c, q, _xuoc(n), cu, gi, sang); m, r, mt = _phu(n, m, r, mt, q, mau, ban, bun); return n.xong(m, r, mt, h, k, .0018)


def giap(ten="Giap", cu=.5, gi=.15, xanh=.30, mau=0., ban=.25, sang=1., bun=None, nen="#5E5240", k=.34):
    """Tam giap hai kim loai trong MOT vat lieu: thuoc tinh 'vang' (0..1) = 1 la dong vang noi, 0 la nen toi. nen = mau dong den cua nen (giap nguc, dai lung, tam dui trong anh chinh); nen=None thi nen la sat den.
    Dung:  paint(high, 'vang', v); high.data.materials.append(giap())"""
    n = Nut(ten); c, q = _ct(n); x = _xuoc(n); D = _dong(n, c, q, x, cu, xanh, sang); S = _sat(n, c, q, x, cu, gi, sang)
    if nen:
        u = n.mix(n.noise(23, 6, .65, .4), n.noise(130, 6, .72), .5); m = n.mix(tuple(v * .40 for v in srgb(nen)), tuple(v * 1.05 for v in srgb(nen)), n.ramp(u, (.36, 0), (.66, 1))); m = n.mix(m, srgb("#C2A76E"), n.math("MULTIPLY", c, .75)); m = n.mix(m, srgb("#8F7A52"), n.math("MULTIPLY", x, .45)); S = (n.mix(m, srgb("#0C0906"), n.math("MULTIPLY", q, .9)), S[1], S[2], S[3])
    v = n.ramp(n.math("ADD", n.attr("vang"), n.math("MULTIPLY", n.math("SUBTRACT", n.noise(70, 4), .5), .35)), (.36, 0), (.60, 1)); m, r, mt, h = (n.mix(a, b, v) for a, b in zip(S, D)); m, r, mt = _phu(n, m, r, mt, q, mau, ban, bun); return n.xong(m, r, mt, h, k, .0017)


def thep(ten="Thep", mau=0., ban=.12, sang=1., k=.22, doc=(1, 1, 14)):
    """Thep mai sang o luoi sac: xam lanh, van mai theo mot huong (doc = do keo gian theo x, y, z; truc co so LON la huong vuong goc voi van), canh rat sang.   Dung:  thep(mau=.4) cho mep dao."""
    n = Nut(ten); c, q = _ct(n); x = _xuoc(n, 1.4); u, w = n.noise(17, 6, .6, .3), n.noise(38, 5, .65, 0., doc); g = lambda h, f=1.: tuple(v * f * sang for v in srgb(h))
    m = n.mix(g("sat_sang", .75), g("thep", 1.), n.ramp(n.mix(u, w, .55), (.36, 0), (.62, 1))); m = n.mix(m, g("#D8DDDD"), n.math("MULTIPLY", c, .8)); m = n.mix(m, g("#54585A"), n.math("MULTIPLY", x, .5)); m = n.mix(m, srgb("#2B2622"), n.math("MULTIPLY", n.ramp(n.noise(24, 7, .72, .8), (.56, 0), (.70, 1)), .6)); m = n.mix(m, srgb("#100E0D"), n.math("MULTIPLY", q, .85))
    r = n.mix(n.ramp(w, (.3, .26), (.7, .44)), .7, q); r = n.mix(r, .16, n.math("MULTIPLY", c, .7)); m, r, mt = _phu(n, m, r, 1., q, mau, ban, None); return n.xong(m, r, mt, n.math("SUBTRACT", n.math("MULTIPLY", w, .4), n.math("MULTIPLY", x, .6)), k, .0012)


def da(ten="Da", kieu="den", cu=.5, mau=0., ban=.3, sang=1., bun=None, k=.5):
    """Da thuoc toi mau: kieu 'den' (gang tay, quan) hoac 'nau' (day dai, can dao). cu: soc canh, nut ne.   Dung:  da('DaNau', 'nau')"""
    n = Nut(ten); c, q = _ct(n); u, w = n.noise(12, 6, .62, .4), n.noise(75, 6, .7); v = n.voro(230, "DISTANCE_TO_EDGE"); a, b, e = (("#141314", "#2C2A2A", "#5A5450"), ("#1F110C", "#4B2D20", "#85604A"))[kieu != "den"]; g = lambda h: tuple(x * sang for x in srgb(h))
    m = n.mix(g(a), g(b), n.ramp(n.mix(u, w, .4), (.36, 0), (.64, 1))); m = n.mix(m, g(e), n.math("MULTIPLY", c, n.ramp(w, (.35, .1 + .3 * cu), (.6, .5 + .4 * cu)))); m = n.mix(m, srgb("#070605"), n.math("MULTIPLY", q, .85))
    r = n.mix(n.ramp(w, (.3, .50), (.7, .74)), .42, n.math("MULTIPLY", c, .6)); m, r, mt = _phu(n, m, r, 0., q, mau, ban, bun); h = n.math("ADD", n.math("MULTIPLY", n.ramp(v, (0, 0), (.12, 1)), .45), n.math("MULTIPLY", w, .6)); return n.xong(m, r, mt, h, k, .0013)


def xich(ten="Xich", kieu="xich", o=.013, mau=0., ban=.35, sang=1., bun=None, k=.9):
    """Lop mem duoi giap: kieu 'xich' (giap luoi vong sat: PHAI goi vong_xich() de ve thuoc tinh 'vong'), 'tho' (mat san sat vun, o = co hat met), 'vai' (vai chan day mau den, soi det).   Dung:  xich() cho bap tay, xich('VaiChan', 'vai') cho dui."""
    n = Nut(ten); c, q = _ct(n); u = n.noise(9, 6, .62, .4); g = lambda h, f=1.: tuple(v * f * sang for v in srgb(h))
    if kieu != "vai":
        if kieu == "xich": d = n.attr("vong"); d = n.ramp(d, (.10, 0), (.55, 1))
        else: d = n.ramp(n.voro(1 / o, "DISTANCE_TO_EDGE"), (.02, 0), (.16, 1), (.30, .55), (.5, 0))
        m = n.mix(srgb("#070706"), n.mix(g("#3B3936"), g("#8B8983"), n.ramp(n.mix(u, n.noise(90, 5, .7), .5), (.36, 0), (.64, 1))), d); m = n.mix(m, srgb("#3A2114"), n.math("MULTIPLY", n.ramp(n.noise(18, 5, .7), (.54, 0), (.68, 1)), .5)); m = n.mix(m, g("#B9B8B1"), n.math("MULTIPLY", c, .5)); r = n.mix(.85, .40, d); mt = n.mix(.2, 1., d); h = d
    else:
        t = n.add("ShaderNodeTexWave", wave_type="BANDS", bands_direction="DIAGONAL"); t.inputs["Scale"].default_value = 260; t.inputs["Distortion"].default_value = 3.; t.inputs["Detail Scale"].default_value = .4; t.inputs["Detail"].default_value = 2; n.t.links.new(n.co, t.inputs["Vector"]); h = n.mix(t.outputs[1], n.noise(260, 3), .45); m = n.mix(g("#19191C"), g("#45464C"), n.ramp(n.mix(u, h, .35), (.34, 0), (.68, 1))); m = n.mix(m, g("#77767A"), n.math("MULTIPLY", c, .45)); r, mt = .88, 0.
    m = n.mix(m, srgb("#050505"), n.math("MULTIPLY", q, .8)); m, r, mt = _phu(n, m, r, mt, q, mau, ban, bun); return n.xong(m, r, mt, h, k, .001)


# ================================================================== 3a. nan khoi bang truong khoang cach
_LO = ((0, .55), (.16, .86), (.38, 1.), (.68, .78), (.88, .38), (1, .05))                # do rong mac dinh cua mot lon bom


def _xoay(rot):
    """(do quanh x, y, z) -> ma tran 3x3."""
    a, b, c = np.radians(rot); R = lambda m: np.array(m, float); return R([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]]) @ R([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]) @ R([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


def _muot(X, n):
    """Lam mem duong gay, giu hai dau; n lan tren duong ~30 diem."""
    for _ in range(int(n * (len(X) / 30) ** 2 + .5)): X = X.copy(); X[1:-1] = .5 * X[1:-1] + .25 * (X[:-2] + X[2:])
    return X


class Khoi:
    """Nan tuong bang truong khoang cach tren luoi o vox: them khoi (hoa mem voi k), khoet khoi (am=True), roi .ra() thanh luoi. doi=True: chi tinh nua x >= 0 roi doi xung.
    k = Khoi((-.5,-.5,-.3), (.5,.5,.4), .005); k.cau((0,0,0), (.4,.4,.2)); k.loc([(0,0,.2),(.2,.1,.2),(.3,.3,.1)], .05, ranh=4); o = k.ra('Ten', dong())"""
    def __init__(s, lo, hi, vox, doi=True):
        s.lo = np.array(lo, float); s.doi = doi; s.lo[0] = 0 if doi else s.lo[0]; s.v = vox; s.n = np.ceil((np.array(hi, float) - s.lo) / vox).astype(int) + 1; s.d = np.full(s.n, .5, F4); s.c = np.zeros(3); s.s = np.ones(3)

    def khung(s, c=(0, 0, 0), ti_le=1., sau=None):
        """Doi goc va ti le cho cac lenh sau: diem p -> c + p * (ti_le, ti_le, sau)."""
        s.c = np.array(c, float); s.s = np.array((ti_le, ti_le, ti_le if sau is None else sau), float); return s

    def vung(s, lo, hi):
        a = np.clip(np.floor((np.asarray(lo) - s.lo) / s.v).astype(int), 0, s.n); b = np.clip(np.ceil((np.asarray(hi) - s.lo) / s.v).astype(int) + 1, 0, s.n)
        if (b <= a).any(): return None, None
        return tuple(slice(i, j) for i, j in zip(a, b)), np.stack(np.meshgrid(*[s.lo[i] + s.v * np.arange(a[i], b[i]) for i in range(3)], indexing="ij"), -1).astype(F4)

    def gop(s, sl, d, k=.01, am=False):
        """Hoa truong d vao vung sl: hop (hoac khoet neu am) voi ban kinh hoa k."""
        A = s.d[sl]; B = -d if am else d; h = np.maximum(k - np.abs(A - B), 0) / max(k, 1e-9); s.d[sl] = (np.maximum(A, B) + h * h * k * .25 if am else np.minimum(A, B) - h * h * k * .25).astype(F4); return s

    def ham(s, fn, lo, hi, k=.01, am=False):
        """fn(P) -> khoang cach (am = ben trong)."""
        sl, P = s.vung(lo, hi); return s.gop(sl, fn(P), k, am) if sl else s

    def cau(s, c, r, rot=None, k=.02, am=False):
        """Khoi bau duc tam c, ban kinh r (3), xoay rot do."""
        c = s.c + np.asarray(c, float) * s.s; r = np.asarray(r, float) * s.s; R = r.max() + k + 3 * s.v; sl, P = s.vung(c - R, c + R)
        if sl is None: return s
        p = P - c.astype(F4); p = p @ _xoay(rot).astype(F4) if rot is not None else p; a = np.sqrt(((p / r.astype(F4)) ** 2).sum(-1)) + 1e-6; b = np.sqrt(((p / (r * r).astype(F4)) ** 2).sum(-1)) + 1e-6; return s.gop(sl, a * (a - 1) / b, k, am)

    def loc(s, C, w, h=None, nor=(0, 0, 1), ranh=0, sau=.22, vuot=None, k=.012, am=False, lech=0., n=None, tho=False, nhon=0.):
        """Lon bom / gan / day dai doc duong cong C (cac diem dieu khien 3D). w: nua be ngang (so hoac tung diem), h: nua be day (mac dinh .7 w), nor: phap tuyen mat ma lon nam len (3,) hoac tung diem, ranh: so soi (ranh doc sac net), sau: do sau ranh so voi w,
        vuot: ho so be rong [(t, he so)...], True = dang lon bom vuot nhon, lech: xoay cum soi, nhon 0..1: 0 = soi tron ranh sac, 1 = song sac ranh lom (la lua). tho=True: C la duong day san, khong noi spline."""
        C = s.c + np.asarray(C, float) * s.s; L = np.linalg.norm(np.diff(C, axis=0), axis=1).sum(); m = n or int(np.clip(L / (s.v * 3), 10, 90)); kn = np.linspace(0, 1, len(C)); X = C if tho else _muot(spline(C, m), 6 if len(C) > 3 else 0); m = len(X); t = np.linspace(0, 1, m)
        W = np.interp(t, kn, np.broadcast_to(np.asarray(w, float), len(C))) * s.s[0]; H = np.interp(t, kn, np.broadcast_to(np.asarray(h, float), len(C))) * s.s[2] if h is not None else W * .7
        if vuot: q = np.array(_LO if vuot is True else vuot); q = np.interp(t, q[:, 0], q[:, 1]); W, H = W * q, H * (.25 + .75 * q)
        T = np.gradient(X, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-12; N = np.broadcast_to(np.asarray(nor, float), (len(C), 3)) if np.ndim(nor) == 1 else np.asarray(nor, float); N = np.stack([np.interp(t, np.linspace(0, 1, len(N)), N[:, i]) for i in range(3)], 1); N = N - T * (N * T).sum(1)[:, None]; N /= np.linalg.norm(N, axis=1)[:, None] + 1e-9; B = np.cross(N, T)
        R = max(W.max(), H.max()) + k + 3 * s.v; sl, P = s.vung(X.min(0) - R, X.max(0) + R)
        if sl is None: return s
        sh = P.shape[:3]; P = P.reshape(-1, 3); out = np.full(len(P), .5, F4); X, T, N, B, W, H = (a.astype(F4) for a in (X, T, N, B, W, H)); g = L / max(m - 1, 1) * .5; xx = (X * X).sum(1)
        for a in range(0, len(P), 200000):
            p = P[a:a + 200000]; D = (p * p).sum(1)[:, None] - 2 * p @ X.T + xx; i = D.argmin(1); near = D[np.arange(len(p)), i] < (R + g) ** 2; i, p = i[near], p[near]
            if not len(p): continue
            u = np.clip(((p - X[i]) * T[i]).sum(1), np.where(i == 0, 0, -g), np.where(i == m - 1, 0, g)); f = np.abs(u) / max(2 * g, 1e-9); j = np.clip(i + np.sign(u).astype(int), 0, m - 1); wi, hi = W[i] * (1 - f) + W[j] * f + 1e-5, H[i] * (1 - f) + H[j] * f + 1e-5; q = p - X[i] - T[i] * u[:, None]
            x, y, z = (q * B[i]).sum(1), (q * N[i]).sum(1), (q * T[i]).sum(1); mn = np.minimum(wi, hi); e = np.sqrt((x / wi) ** 2 + (y / hi) ** 2 + (z / mn) ** 2) + 1e-6; d = e * (e - 1) / (np.sqrt((x / wi ** 2) ** 2 + (y / hi ** 2) ** 2 + (z / mn ** 2) ** 2) + 1e-6)
            if ranh: r = np.clip(x / wi, -1.2, 1.2); c = np.pi / 2 * ranh * r + lech; d = d - sau * wi * ((np.sqrt(np.cos(c) ** 2 + .035) - .66) * (1 - nhon) + nhon * (.52 - np.sqrt(np.sin(c) ** 2 + .06))) * (1 - ss(.66, .98, np.abs(r))) * ss(1.6 * s.v, 4.5 * s.v / max(ranh, 1) * 1.6, wi)
            o = np.full(near.size, .5, F4); o[near] = d; out[a:a + 200000] = o
        return s.gop(sl, out.reshape(sh), k, am)

    def xoan(s, tam, r0, r1, a0, vong, w, duoi=(), nang=(.0, .012), z=0., la=(), nu=.8, ranh=2, h=None, mat=None):
        """Cuon xoan oc (volute) tren mat z = z: tam (x, y), ban kinh r0 -> r1, bat dau goc a0 (do), vong > 0 nguoc kim dong ho. duoi: cac diem (x, y) dan vao dau cuon. la: goc (do, tinh tu dau cuon) moc la acanthus o phia ngoai. nu: ban kinh nu giua so voi r1. mat(x, y, nang) -> (diem, phap tuyen) neu mat cong."""
        M = mat or (lambda x, y, n: (np.array([x, y, z + n]), np.array([0, 0, 1.]))); n = int(12 + 10 * abs(vong)); a = np.radians(np.linspace(a0, a0 + 360 * vong, n)); t = np.linspace(0, 1, n); r = r0 + (r1 - r0) * t ** .85; q = np.stack([tam[0] + r * np.cos(a), tam[1] + r * np.sin(a)], 1); D = [M(x, y, nang[0] - (.012 if i == 0 else 0)) for i, (x, y) in enumerate(duoi)] + [M(x, y, nang[0] + (nang[1] - nang[0]) * u) for (x, y), u in zip(q, t)]
        W = np.r_[np.linspace(w * .6, w, len(duoi) + 5), np.linspace(w, w * .55, n - 5)]; P, N = zip(*D); s.loc(P, W, h, nor=np.array(N), ranh=ranh, sau=.3, k=.004)
        for g in la:
            u = abs(g) / (360 * abs(vong)); i = min(int(u * (n - 1)), n - 2); p = q[i]; T = q[i + 1] - q[i]; T = T / np.linalg.norm(T); O = p - np.array(tam); O = O / np.linalg.norm(O); L = r0 * .62 * (1 - .35 * u); nn = nang[0] + .004
            for d, b, ww in ((0, 1., 1.), (.10, .72, .8)): c = [p + O * w * .2, p + (O * .42 + T * .30) * L * b, p + (O * .85 + T * (.62 + d * 3)) * L * b, p + (O * .95 + T * (1.12 + d * 3)) * L * b]; P, N = zip(*[M(x, y, nn + v) for (x, y), v in zip(c, (0, .006, .008, .002))]); s.loc(P, w * 1.15 * ww, None if h is None else h, nor=np.array(N), ranh=2, sau=.3, vuot=True, k=.004)
        if nu:
            c, g = M(tam[0], tam[1], nang[1] + .3 * r1); s.cau(c, (r1 * nu,) * 3 if h is None else (r1 * nu, r1 * nu, h * 1.3), k=.003)
        return s

    def cat(s, p, nv, k=.004):
        """Cat bo nua khong gian phia nv cua mat phang qua p."""
        nv = np.asarray(nv, float) / np.linalg.norm(nv); p = s.c + np.asarray(p, float) * s.s; sl, P = s.vung(s.lo, s.lo + s.v * s.n); return s.gop(sl, -((P - p.astype(F4)) @ nv.astype(F4)), k, True)

    def mang(s, buoc=1, tron=0, giu=None, no=0.):
        """-> dinh, mat bon canh. Ban low: buoc > 1 luoi tho hon, tron = so lan lam mem truong (xoa hoa tiet nho), giu(P) -> 0..1 cho nao giu nguyen net (mat, rang, vanh), no: phong ra ngoai mot chut de om dinh hoa tiet."""
        z = lambda ax, a, b: tuple(slice(a, b) if i == ax else slice(None) for i in range(3)); guong = lambda a: np.concatenate([a[:0:-1], a], 0) if s.doi else a; b = (slice(None, None, buoc),) * 3; h = s.d[b]; d = guong(np.clip(h, -.08, .08)); g = d
        for _ in range(tron):
            for ax in range(3): q = np.pad(g, [(1, 1) if i == ax else (0, 0) for i in range(3)], "edge"); g = .25 * q[z(ax, 0, -2)] + .5 * q[z(ax, 1, -1)] + .25 * q[z(ax, 2, None)]
        if tron: w = guong(giu(np.stack(np.meshgrid(*[s.lo[i] + s.v * buoc * np.arange(h.shape[i]) for i in range(3)], indexing="ij"), -1))) if giu else 0.; d = d * w + (g - no) * (1 - w)
        d = np.pad(d, 1, constant_values=.08); g = openvdb.FloatGrid(.08); g.copyFromArray(np.ascontiguousarray(d, F4)); v, q = g.convertToQuads(isovalue=0.); lo = s.lo.copy(); lo[0] = -s.v * buoc * (h.shape[0] - 1) if s.doi else lo[0]; return ((v - 1) * s.v * buoc + lo).astype(F4), q.astype(np.int32)

    def ra(s, name, mat=None, buoc=1, tron=0): return luoi(name, *s.mang(buoc, tron), mat)

    def do_cao(s):
        """Ban do cao nhin tu +Z: mang (x, y) cua z mat tren cung (NaN neu trong), dung cho pham noi phang."""
        d = np.concatenate([s.d[:0:-1], s.d], 0) if s.doi else s.d; b = d < 0; i = b.shape[2] - 1 - b[:, :, ::-1].argmax(2); j = np.minimum(i + 1, b.shape[2] - 1); a0 = np.take_along_axis(d, i[..., None], 2)[..., 0]; a1 = np.take_along_axis(d, j[..., None], 2)[..., 0]; return np.where(b.any(2), s.lo[2] + (i + np.where(j > i, a0 / np.minimum(a0 - a1, -1e-9), 0).clip(0, 1)) * s.v, np.nan)


def _nho(ten, fn, *a):
    """Nho ket qua nan khoi vao parts/_kl_<ten>_<ma>.npz (ma theo ma nguon + tham so) de goi lai la co ngay."""
    ma = hashlib.md5((inspect.getsource(Khoi) + inspect.getsource(_muot) + inspect.getsource(_mat_thu) + inspect.getsource(_vom_vai) + inspect.getsource(fn) + (inspect.getsource(_nan_nguc) + repr((_LON, _SOI)) if 'nguc' in ten else '') + (inspect.getsource(_nam_goi) + inspect.getsource(_vom_goi) if ten == 'goi' else '') + repr(a)).encode()).hexdigest()[:10]; p = os.path.join(PARTS, "_kl_%s_%s.npz" % (ten, ma))
    if os.path.exists(p):
        try:
            with np.load(p) as z: return [z["v"], z["q"], z["v2"], z["q2"]]
        except Exception: pass
    t = time.time(); r = fn(*a); print("  NAN %s: %d dinh, %.0fs" % (ten, len(r[0]), time.time() - t)); tam = p[:-4] + "_%d.npz" % os.getpid(); np.savez(tam, v=r[0], q=r[1], v2=r[2], q2=r[3])
    try: os.replace(tam, p)
    except OSError: pass
    return r


# ================================================================== 4. su tu
def _mat_thu(k, mieng="mo", nhan=1.):
    """Mat su tu gam gu trong he chuan: mat o y = 0, x = +-.135, ma ngoai x ~ .30, chop mui z ~ .25, tran cao toi y ~ .25. mieng: 'mo' = khong co ham duoi (tay ao chui ra), 'gam' = ham duoi va nanh, 'ngam' = mom khep, nanh tren."""
    C, L = k.cau, k.loc
    C((0, .115, .0), (.255, .165, .135), k=.05); C((.215, -.055, .010), (.100, .105, .090), k=.05); C((0, -.02, .05), (.13, .12, .11), k=.05)                          # tran, go ma, goc mui
    L([(0, .135, .105), (0, .06, .152), (0, -.02, .190), (0, -.080, .212)], [.050, .046, .056, .068], [.04, .042, .044, .038], k=.022)                                 # song mui
    C((.082, -.145, .150), (.092, .062, .092), (0, 16, -14), k=.020); C((.125, -.125, .095), (.080, .072, .080), k=.03)                                                    # hai mieng mom
    C((0, -.092, .226), (.078, .034, .038), (-14, 0, 0), k=.012); C((.056, -.098, .210), (.036, .030, .036), (0, 25, 22), k=.010); L([(0, -.062, .236), (.045, -.066, .228), (.085, -.092, .196)], [.010, .013, .008], k=.010)      # chop mui rong, canh mui, vien tren
    C((.036, -.108, .254), (.020, .0125, .030), (20, 15, 28), k=.006, am=True); L([(0, -.122, .262), (0, -.142, .258), (0, -.160, .252)], [.006, .008, .012], .016, k=.012, am=True)          # lo mui, nhan trung
    for y, z in ((.036, .165), (.004, .182), (-.026, .194)): L([(.030, y + .004, z + .012), (.052, y + .012, z - .004), (.074, y + .030, z - .036)], [.006, .009, .003], k=.008)          # nep nhan hai suon song mui khi gam
    L([(.018, -.020, .160), (.055, .018, .165), (.115, .050, .150), (.180, .088, .108), (.245, .135, .045)], [.024, .038, .040, .034, .016], [.03, .036, .036, .032, .02], k=.018)      # go may xech
    L([(.030, .062, .150), (.085, .098, .138), (.155, .138, .100), (.215, .185, .045)], [.014, .022, .020, .008], [.016, .02, .02, .01], k=.012)                               # nep may thu hai
    C((.128, -.010, .135), (.070, .032, .062), (0, 0, 24), k=.014, am=True); C((.128, -.006, .086), (.046, .036, .040), k=.004)                                        # hoc mat, con nguoi
    C((.119, -.007, .128), (.0135, .0135, .013), k=.003, am=True)
    L([(.066, -.030, .118), (.096, .000, .127), (.140, .020, .120), (.190, .030, .088)], [.006, .011, .011, .006], k=.006); L([(.066, -.032, .118), (.102, -.036, .120), (.148, -.022, .108), (.190, .026, .086)], [.006, .010, .010, .005], k=.006)            # mi
    for a in () if nhan < .2 else ([(.0, .030, .175), (.0, .10, .152), (.0, .19, .115)], [(.026, .046, .176), (.036, .105, .150), (.030, .185, .118)], [(.062, .070, .165), (.078, .130, .130), (.076, .205, .090)]): L(a, [.0055, .0075, .002], np.array([.010, .012, .004]) * nhan, k=.012, am=True)           # nhan tran
    L([(.052, -.055, .185), (.082, -.040, .160), (.130, -.058, .125), (.180, -.105, .098), (.205, -.165, .070)], [.010, .017, .019, .017, .006], k=.010)                       # nep gam tu canh mui xuong khoe mom
    L([(.066, -.030, .150), (.120, -.046, .115), (.190, -.058, .092), (.240, -.105, .060), (.262, -.160, .000)], [.006, .013, .017, .014, .004], k=.010)
    for x, y, z in ((.062, -.142, .238), (.090, -.134, .224), (.118, -.132, .200), (.074, -.166, .230), (.104, -.160, .210), (.132, -.156, .180)): C((x, y, z), (.0065, .0065, .016), k=.006, am=True)            # lo chan rau mep
    if mieng != "ngam": C((0, -.285, .110), (.155, .088, .150), k=.012, am=True)
    mep = [(0, -.146, .246), (.024, -.176, .246), (.068, -.199, .222), (.112, -.192, .182), (.155, -.170, .130), (.192, -.212, .066)]; L(mep, [.006, .010, .013, .014, .017, .018], [.012, .015, .018, .018, .018, .018], k=.012); L([(.0, -.180, .222), (.050, -.198, .206), (.110, -.196, .160), (.155, -.180, .112)], [.022, .018, .016, .014], .018, k=.006)                     # moi tren
    if mieng != "mo":                        # ham duoi: cam, moi duoi, rang duoi
        y = -.03 if mieng == "gam" else .055; C((0, -.335 + y, .080), (.120, .055, .100), k=.03); C((0, -.350 + y, .150), (.060, .038, .042), k=.025); L([(0, -.292 + y, .185), (.055, -.290 + y, .172), (.115, -.268 + y * .8, .130), (.170, -.215 + y * .3, .090), (.215, -.190, .06)], [.014, .015, .015, .014, .010], k=.010)
        if mieng == "gam":
            L([(.066, -.312, .158), (.070, -.270, .170), (.064, -.232, .166)], [.016, .012, .0025], k=.004)
            for x in (.012, .036): L([(x, -.312, .176), (x, -.286, .181), (x, -.276, .181)], [.0105, .009, .004], k=.003)
    L([(.082, -.198, .200), (.090, -.243, .216), (.087, -.290, .212), (.074, -.328, .194)], [.024, .021, .013, .002], k=.004); L([(.130, -.180, .150), (.137, -.218, .158), (.131, -.254, .150)], [.015, .012, .0015], k=.004); L([(.160, -.172, .112), (.166, -.200, .116), (.162, -.222, .112)], [.011, .009, .0015], k=.004)      # nanh tren
    for x, d in ((.0125, .036), (.0375, .034), (.0600, .028)): L([(x, -.190 - x * .15, .230 - x * .3), (x, -.200 - d * .6, .236 - x * .3), (x, -.204 - d, .231 - x * .3)], [.0125, .0118, .005], k=.003)


def _vom_vai(P, t=0., cz=-.05, Rx=.465, Rz=.33):
    """Khoang cach toi vom tron cua giap vai, thu vao t."""
    x, y, z = P[..., 0], P[..., 1], np.maximum(P[..., 2] - cz, 0); ry = np.where(y > 0, .445, .62) - t; a, c = Rx - t, Rz - t; e = np.sqrt((x / a) ** 2 + (y / ry) ** 2 + (z / c) ** 2) + 1e-6; return e * (e - 1) / (np.sqrt((x / a ** 2) ** 2 + (y / ry ** 2) ** 2 + (z / c ** 2) ** 2) + 1e-6)


def _khac_vai(v):
    k = Khoi((0, -.52, -.36), (.60, .56, .50), v); cz, Rx, Rz = -.05, .465, .33; bau = _vom_vai
    lo, hi = k.lo, k.lo + k.v * k.n; k.ham(lambda P: bau(P, 0), lo, hi, 0); k.ham(lambda P: bau(P, .05), lo, hi, .01, True); k.cat((0, 0, -.33), (0, 0, -1)); k.cat((0, -.38, -.10), (0, -1, -2.0), .02)
    rx = lambda x, y: Rx * np.sqrt(np.maximum(1 - (y / (.445 if y > 0 else .62)) ** 2, 1e-4))

    def S(f, s, nang=0.):
        """Diem tren vom: f = goc quanh truc mat (do), s = 0 o dinh mat, 1 o vanh rong nhat, > 1 lui ve sau (z am). Tra ve diem va phap tuyen."""
        f = math.radians(f); a = min(s, 1) * math.pi / 2; ry = .445 if math.sin(f) > 0 else .62; p = np.array([Rx * math.cos(f) * math.sin(a), ry * math.sin(f) * math.sin(a), cz + Rz * math.cos(a) - max(s - 1, 0) * .5]); g = np.array([p[0] / Rx ** 2, p[1] / ry ** 2, max(p[2] - cz, 0) / Rz ** 2]); g /= np.linalg.norm(g) + 1e-9; return p + g * nang, g

    def B(z, y, nang=0.):
        """Diem tren suon ben (x > 0) theo mat cat nghieng (z, y) cua anh chinh."""
        ry = .445 if y > 0 else .62; q = max(z - cz, 0); x = Rx * math.sqrt(max(1 - (y / ry) ** 2 - (q / Rz) ** 2, .02)); g = np.array([x / Rx ** 2, y / ry ** 2, q / Rz ** 2]); g /= np.linalg.norm(g); return np.array([x, y, z]) + g * nang, g
    def lon(D, w, **kw): P, N = zip(*D); k.loc(P, w, nor=np.array(N), **{**dict(ranh=3, sau=.28, vuot=True, k=.008), **kw})
    # vanh sau: hai go tron chay quanh mep, cat phan day
    def go(z0, r, day):
        def f(P): x, y = P[..., 0], P[..., 1]; ry = np.where(y > 0, .445, .62) + day; a = Rx + day; e = np.sqrt((x / a) ** 2 + (y / ry) ** 2) + 1e-6; d = e * (e - 1) / (np.sqrt((x / a ** 2) ** 2 + (y / ry ** 2) ** 2) + 1e-6); return np.maximum(np.sqrt(d * d + (P[..., 2] - z0) ** 2) - r, -(y + .38 + 2.15 * (P[..., 2] + .10)) * .42)
        k.ham(f, lo, hi, .006)
    go(-.318, .020, .0); go(-.272, .009, .006)
    # lop bom sau: tu vom chay ve co (z am), cung mot chieu luon nhu ngon lua
    for i, f in enumerate(np.linspace(98, 25, 7)): d = (i % 3 - 1) * 2; lon([S(f, .60, .0), S(f + 5 + d, .85, .020), S(f + 1, 1.08, .026), S(f - 8 - d, 1.28, .020), S(f - 9, 1.44, .012), S(f - 4 + d, 1.55, .004)], .080 - .010 * (i % 2), ranh=3, lech=i * .5, sau=.30)
    # lop bom truoc: quanh mat, ngon hoi venh
    for i, f in enumerate(np.linspace(88, 20, 7)): d = (i * 2 % 3 - 1) * 2; lon([S(f - 2, .46, .010), S(f + 4 + d, .64, .040), S(f + 1, .82, .052), S(f - 7 - d, .98, .050), S(f - 9, 1.10 + .05 * (i % 2), .054), S(f - 5 + d, 1.21 + .08 * (i % 2), .064)], .066 - .010 * (i % 2), ranh=3, lech=i * .4 + .2, sau=.30)
    # rau bom hai ben ham, chay xuong mui nhon duoi
    for z0, y0, z1, y1, z2, y2, z3, y3, w in ((.13, .00, .13, -.12, .17, -.28, .13, -.44, .042), (.075, .02, .07, -.13, .11, -.28, .065, -.46, .044)): lon([B(z0, y0, .01), B(z1, y1, .026), B(z2, y2, .026), B(z3, y3, .012)], w * 1.1, ranh=3)
    # cuon xoan tren tam suon (anh chinh): chu C phia co va cuon lon phia duoi
    def xo(z0, y0, r0, r1, a0, vong, w, duoi=()): a = np.radians(np.linspace(a0, a0 + 360 * vong, 20)); r = np.linspace(r0, r1, 20); lon([B(z, y, .024 if i else -.012) for i, (z, y) in enumerate(duoi)] + [B(z0 + q * math.cos(b), y0 + q * math.sin(b), .018 + .014 * i / 19) for i, (q, b) in enumerate(zip(r, a))], np.r_[np.linspace(w * .6, w, len(duoi) + 6), np.linspace(w, w * .55, 14)], vuot=None, ranh=2, sau=.3); p, g = B(z0, y0, .030); k.cau(p, (r1 * .85,) * 3, k=.004)
    xo(-.185, .010, .072, .022, 75, 1.30, .023, ((-.05, .055), (-.10, .085))); xo(-.112, -.165, .072, .022, -80, -1.35, .024, ((.055, -.27), (.01, -.265), (-.05, -.25)))
    lon([B(-.045, -.02, .008), B(-.075, -.05, .02), B(-.045, -.10, .024), B(-.005, -.16, .02), B(-.02, -.21, .008)], .030, ranh=3); lon([B(-.02, .045, .008), B(-.03, .00, .022), B(.01, -.07, .024), B(.045, -.15, .02), B(.03, -.22, .008)], .032, ranh=3)
    lon([B(-.322, .125, .010), B(-.285, .035, .010), B(-.23, -.085, .010), B(-.165, -.225, .010), B(-.10, -.36, .010), B(-.03, -.435, .010), B(.03, -.47, .010)], .017, h=.013, vuot=None, ranh=0, k=.006)
    p, g = B(.030, -.355, .010); t = np.array([0, 0, 1.]) - g * g[2]; t /= np.linalg.norm(t); b = np.cross(g, t); k.cau(p, (.030, .062, .062), k=.006)            # hoa tron duoi cung
    for i in range(8): a = i * math.pi / 4; e = t * math.cos(a) + b * math.sin(a); k.loc([p + e * .014 + g * .022, p + e * .036 + g * .034, p + e * .056 + g * .022], [.008, .019, .014], .012, nor=g, k=.003)
    k.cau(p + g * .034, (.016,) * 3, k=.003)
    # tai tron nep ve sau
    k.loc([S(46, .52, .02)[0], S(48, .66, .075)[0], S(49, .74, .112)[0]], [.052, .062, .040], [.030, .028, .016], nor=(.15, .15, 1), k=.015); k.loc([S(46, .56, .058)[0], S(48, .66, .102)[0], S(49, .72, .125)[0]], [.028, .038, .022], [.022, .022, .012], nor=(.15, .15, 1), k=.008, am=True)
    # mat
    k.khung((0, .115, .205), 1.12, 1.0); _mat_thu(k, "mo"); k.khung()
    # mieng rong cho tay ao: khoet xuyen, roi go moi cuon quanh mep khoet
    k.ham(lambda P: (((P[..., 0] / .262) ** 4 + ((P[..., 1] + .50) / .385) ** 4 + 1e-9) ** .25 - 1) * .26 + np.maximum(P[..., 2] - .27, 0) * 1.2, lo, hi, .008, True)
    M = [(.200, -.122), (.236, -.165), (.258, -.240), (.268, -.320), (.270, -.400), (.262, -.450)]; L = [np.array([x, y, cz + Rz * math.sqrt(max(1 - (x / Rx) ** 2 - (y / .62) ** 2, 0)) - .004]) for x, y in M]; k.loc(L, [.018, .021, .022, .022, .018, .008], [.020, .022, .022, .022, .018, .010], nor=(0, 0, 1), k=.012)
    a, b = k.mang(), k.mang(3, 4, lambda P: ss(.13, .22, P[..., 2]) * ss(.44, .36, np.abs(P[..., 0])), .006); return [*a, *b]


def _long_ma(P, N):
    """Soi long ngan khac tu ria mat toa ra bom."""
    x, y, z = P[:, 0], P[:, 1] - .115, P[:, 2]; r = np.hypot(x / 1.12, y / 1.02); f = np.arctan2(y, np.abs(x)); m = ss(.20, .29, r) * (1 - ss(.335, .40, r)) * ss(.02, .08, z) * ss(-.19, -.08, P[:, 1]); h = np.sqrt(np.sin(f * 29 + 2.2 * fbm(P, 7, 2, seed=2) + r * 9) ** 2 + .08) * ss(-.5, .3, fbm(P, 16, 2, seed=4) + .25)
    return P + N * (m * (h - .5) * .0085)[:, None]


def su_tu_vai(ten="SuTuVai", mat=None, vox=.0042):
    """Giap vai dau su tu gam boc quanh vai. He rieng: mat nhin +Z, dinh dau +Y, rong ~1 (x -.5..+.5), y -.46..+.47, z -.33 (mep phia co) .. +.45 (chop mui); rong ben trong, duoi mom ho cho bap tay va long thu chui ra theo huong (0, -.65, .7).
    Tra ve (high, low_tho): high da mon(), low_tho la luoi vua chua giam mat. Tiep theo:  hi, lo = su_tu_vai('VaiL', dong()); lo = ban_thap(lo, 5000); unwrap(lo, 66); dat(hi, ...); dat(lo, ...); bake(lo, [hi], 'VaiL', 2048, cage=.022)   (cage lon hon .03 thi loi quanh mui)"""
    v, q, v2, q2 = _nho("vai", _khac_vai, vox); o = luoi(ten + "_high", v, q, mat); deform(o, _long_ma); deform(o, lambda P, N: P + .0045 * np.stack([fbm(P, 3.1, 2, seed=s) for s in (3, 5, 7)], 1) + N * (.0012 * fbm(P, 38, 3, seed=9))[:, None]); P = verts(o); mon(o, them=.72 * (1 - ss(.004, .024, _vom_vai(P))) * (1 - ss(.10, .17, P[:, 2]))); return o, luoi(ten, v2, q2)


def ban_thap(o, n=4000, doi=True):
    """Giam luoi tho xuong khoang n tam giac (doi xung x neu doi), xoa manh vun, chua mo UV.   Dung:  lo = ban_thap(lo, 5000); unwrap(lo, 66)"""
    m = o.modifiers.new("d", "DECIMATE"); m.ratio = min(1., n / max(tris(o), 1)); m.use_symmetry = doi; m.symmetry_axis = "X"; apply(o); o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons)); return o


def khung_dat(goc, nhin, len_=(0, 0, 1), rong=1., lat=False):
    """Ma tran dua he rieng (mat +Z, dinh +Y, rong 1) toi goc, mat nhin theo 'nhin', dinh huong 'len_'. rong: so hoac (x, y, z). lat: soi guong theo x cua he rieng."""
    z = np.asarray(nhin, float); z = z / np.linalg.norm(z); y = np.asarray(len_, float); y = y - z * (y @ z); y /= np.linalg.norm(y); x = np.cross(y, z); r = np.broadcast_to(np.asarray(rong, float), 3) * ((-1, 1, 1) if lat else (1, 1, 1)); M = np.eye(4); M[:3, :3] = np.stack([x, y, z], 1) * r; M[:3, 3] = goc; return Matrix(M.tolist())


def dat(o, goc, nhin, len_=(0, 0, 1), rong=1., lat=False):
    """Dat vat (he rieng) vao khung dich, ghi thang vao dinh.   Dung:  dat(hi, PAULDRON['c'], PAULDRON['look'], rong=.64)   ben phai: dat(hi2, mx(PAULDRON['c']), mx(PAULDRON['look']), rong=.64)"""
    M = khung_dat(goc, nhin, len_, rong, lat); o.data.transform(M)
    if M.determinant() < 0: o.data.flip_normals()
    o.data.update(); return o


def _nam_goi():
    """Nua phai bien dang giap goi (x, y), tu dinh xuong mui."""
    return [(0, .56), (.13, .548), (.26, .50), (.375, .41), (.445, .28), (.475, .14), (.482, .045), (.560, .065), (.528, -.035), (.488, -.10), (.468, -.22), (.425, -.345), (.33, -.445), (.19, -.525), (.07, -.592), (0, -.625)]


def _vom_goi(x, y): return .20 - .62 * x ** 2 - .30 * (y - .02) ** 2


def _khac_goi(v):
    k = Khoi((0, -.66, -.14), (.60, .60, .50), v); lo, hi = k.lo, k.lo + k.v * k.n; Q = np.array(_nam_goi()); Q = np.vstack([spline(Q[:7], 40), spline(Q[6:10], 14)[1:], spline(Q[9:], 40)[1:]])
    def nam(P):
        """khoang cach 2D toi bien dang (am = trong)."""
        return -bien(P[..., :2].reshape(-1, 2), np.vstack([Q, Q[-2:0:-1] * (-1, 1)]))[0].reshape(P.shape[:-1]).astype(F4)
    zz = lambda x, y: _vom_goi(x, y); sl, P = k.vung(lo, hi); D = np.repeat(nam(P[:, :, :1]), P.shape[2], 2); h = P[..., 2] - zz(P[..., 0], P[..., 1]); q = np.maximum(D, -(h + .055)); g = np.maximum(.022 - np.abs(D + h + .055), 0) / .022; d = np.maximum(h, q + g * g * .0055); k.gop(sl, d, 0); del P, q, g
    T = np.sqrt((D + .026) ** 2 + (h - .002) ** 2) - .030; k.gop(sl, T, .010); T = np.sqrt((D + .096) ** 2 + (h - .000) ** 2) - .008; k.gop(sl, T, .004); del D, h, T, d            # vanh cuon ngoai va chi noi ben trong
    def B(x, y, n=0.): g = np.array([1.24 * x, .60 * (y - .02), 1.]); g /= np.linalg.norm(g); return np.array([x, y, zz(x, y)]) + g * n, g
    def lon(D, w, **kw): P, N = zip(*D); k.loc(P, w, nor=np.array(N), **{**dict(ranh=3, sau=.28, vuot=True, k=.006), **kw})
    c = np.array([0, .035])
    for i, f in enumerate(np.linspace(90, 8, 9)):          # nan quat bom toa tron nhu vo so
        a = math.radians(f); e = np.array([math.cos(a), math.sin(a)]); n = np.array([-e[1], e[0]]); R = .405 if f > 40 else .405 - (40 - f) * .0012; g = lambda r, s: B(*(c + e * r + n * s), .012 + .02 * (r < R))
        lon([g(.20, 0), g(.29, .004), g(R - .035, .0), g(R, -.0)], [.020, .030, .036, .024], vuot=None, ranh=1 if i % 2 else 2, sau=.16, h=[.020, .026, .026, .016]); k.cau(B(*(c + e * (R - .02)), .026)[0], (.022, .022, .016), k=.006)
    for i, f in enumerate(np.linspace(85, 13, 8)): a = math.radians(f); e = np.array([math.cos(a), math.sin(a)]); lon([B(*(c + e * .22), .008), B(*(c + e * .33), .016), B(*(c + e * .388), .006)], .010, ranh=0)
    # rau cuon hai ben ham, chay xuong mui nhon
    def xo(x0, y0, r0, r1, a0, vong, w, duoi): a = np.radians(np.linspace(a0, a0 + 360 * vong, 20)); r = np.linspace(r0, r1, 20); lon([B(x, y, .020 if i else -.010) for i, (x, y) in enumerate(duoi)] + [B(x0 + q * math.cos(b), y0 + q * math.sin(b), .018 + .012 * i / 19) for i, (q, b) in enumerate(zip(r, a))], np.r_[np.linspace(w * .62, w, len(duoi) + 5), np.linspace(w, w * .55, 15)], vuot=None, ranh=2, sau=.3); k.cau(B(x0, y0, .028)[0], (r1 * .8,) * 3, k=.004)
    xo(.330, -.150, .068, .020, 95, -1.30, .020, ((.19, -.06), (.25, -.055))); xo(.275, -.315, .060, .018, 120, -1.30, .018, ((.015, -.345), (.10, -.335), (.17, -.285), (.215, -.255)))
    lon([B(.05, -.33, .010), B(.10, -.36, .024), B(.13, -.42, .024), B(.09, -.49, .018), B(.12, -.53, .006)], .034, ranh=3); lon([B(0, -.34, .012), B(0, -.41, .030), B(0, -.49, .024), B(0, -.56, .008)], .040, ranh=3); lon([B(.17, -.33, .008), B(.20, -.40, .018), B(.18, -.45, .016), B(.22, -.47, .006)], .024, ranh=2)
    k.khung((0, .030, .125), .98, .92); _mat_thu(k, "gam"); k.khung(); k.cau((0, -.27, .09), (.18, .13, .055), k=.01)          # day hong
    e = Q[1:] - Q[:-1]; l = np.r_[0, np.cumsum(np.linalg.norm(e, axis=1))]
    for t in np.arange(.02, l[-1], .036):          # hat tron chay trong vanh
        i = min(np.searchsorted(l, t) - 1, len(e) - 1); i = max(i, 0); u = e[i] / np.linalg.norm(e[i]); p = Q[i] + u * (t - l[i]) + np.array([u[1], -u[0]]) * .074
        if bien(p[None], np.vstack([Q, Q[-2:0:-1] * (-1, 1)]))[0][0] > .066: k.cau(B(p[0], p[1], .006)[0], (.0130,) * 3, k=.002)
    k.cat((0, 0, -.12), (0, 0, -1)); V2 = np.vstack([Q, Q[-2:0:-1] * (-1, 1)]); giu = lambda P: np.maximum(1 - ss(.22, .32, np.hypot(P[..., 0], P[..., 1] + .03)), (1 - ss(.055, .085, bien(P[:, :, 0, :2].reshape(-1, 2), V2)[0])).reshape(P.shape[:2])[..., None]); a, b = k.mang(), k.mang(3, 3, giu, .005); return [*a, *b]


def su_tu_goi(ten="SuTuGoi", mat=None, vox=.0042):
    """Giap goi mat su tu: khien vom, dinh tron, hai gai nho hai ben, mui nhon duoi, vanh cuon, bom toa quat phia tren, rau cuon hai ben. He rieng: nhin +Z, dinh +Y, x -.56..+.56 (rong than ~ .96), y -.63..+.56, z -.12 .. +.36 (mui).
    Tra ve (high da mon, low_tho).   Dung:  hi, lo = su_tu_goi('GoiL', dong()); lo = ban_thap(lo, 2500); unwrap(lo, 66); for o in (hi, lo): dat(o, A3(*LEG['l'][1]) + (.04, -.13, 0), (.30, -1, .12), rong=.36); bake(lo, [hi], ..., cage=.014)"""
    v, q, v2, q2 = _nho("goi", _khac_goi, vox); o = luoi(ten + "_high", v, q, mat); deform(o, lambda P, N: P + .003 * np.stack([fbm(P, 3.1, 2, seed=s) for s in (13, 15, 17)], 1) + N * (.0010 * fbm(P, 38, 3, seed=9))[:, None]); P = verts(o)
    mon(o, them=.80 * (1 - ss(.002, .018, P[:, 2] - _vom_goi(P[:, 0], P[:, 1])))); return o, luoi(ten, v2, q2)


# ================================================================== 2. ham do cao / bien dang 2D
def bien(uv, D, kin=True):
    """uv (n, 2), D duong gap khuc (m, 2). Tra ve (khoang cach co dau: duong = nam TRONG da giac kin, s = do dai cung tai diem gan nhat, s chay theo vien). kin=False: khoang cach khong dau.
    Dung de lam vanh, day thung, dinh tan chay theo mep:  d, s = bien(uv, vien_da_giac); h = vanh(d, .02)"""
    uv = np.asarray(uv, float); D = np.asarray(D, float); A = D; B = np.roll(D, -1, 0) if kin else D[1:]; A = A if kin else D[:-1]; E = B - A; L = np.linalg.norm(E, axis=1); S = np.r_[0, np.cumsum(L)]; best = np.full(len(uv), 9e9); s = np.zeros(len(uv)); ins = np.zeros(len(uv), bool)
    for a, e, l, s0 in zip(A, E, L, S):
        if l < 1e-12: continue
        w = uv - a; t = np.clip(w @ e / (l * l), 0, 1); d = ((w - t[:, None] * e) ** 2).sum(1); m = d < best; best[m] = d[m]; s[m] = s0 + t[m] * l
        if kin: b = a + e; c = (a[1] > uv[:, 1]) != (b[1] > uv[:, 1]); ins ^= c & (uv[:, 0] < e[0] * (uv[:, 1] - a[1]) / (e[1] if abs(e[1]) > 1e-12 else 1e-12) + a[0])
    d = np.sqrt(best); return np.where(ins, d, -d) if kin else d, s


def vanh(d, w, kieu="tron", s=None, buoc=None):
    """Vanh noi chay sat mep: d = khoang cach tu mep vao (tu bien()), w = be rong vanh. Tra ve h 0..1.
    kieu: 'tron' go nua tron, 'kep' hai go kep mot ranh, 'day' day thung xoan (can s, buoc mac dinh w*1.1), 'hat' hang hat tron (can s, buoc mac dinh w), 'vat' go vat canh phang."""
    d = np.asarray(d, float); t = 2 * d / w - 1; r = np.sqrt(np.maximum(1 - t * t, 0)); r = np.where((d > 0) & (d < w), r, 0)
    if kieu == "tron": return r
    if kieu == "vat": return ss(0, .16 * w, d) * (1 - ss(.80 * w, w, d))
    if kieu == "kep": q = lambda a, b: np.where((d > a * w) & (d < b * w), np.sqrt(np.maximum(1 - (2 * (d / w - a) / (b - a) - 1) ** 2, 0)), 0); return np.maximum(np.maximum(q(0, .55), .72 * q(.68, 1.)), .30 * ss(0, .1 * w, d) * (1 - ss(.9 * w, w, d)))
    b = buoc or (w * 1.1 if kieu == "day" else w)
    if kieu == "day": return r * (.45 + .55 * np.abs(np.cos(np.pi * (np.asarray(s) / b + .55 * t))) ** .6)
    u = (np.asarray(s) / b) % 1 * 2 - 1; return np.maximum(np.sqrt(np.maximum(1 - (t * t + u * u * (b / w) ** 2) / .88, 0)), .16 * (np.abs(t) < 1))


def khia(u, n=1., sac=1.7):
    """Ranh gothic (fluting) lap theo u: song nhon hep, long ranh lom. n = so ranh tren mot don vi u. h 0 (day ranh) .. 1 (song).   Dung:  h = khia(goc_quanh_ong, 9)"""
    return np.abs((np.asarray(u, float) * n) % 1 * 2 - 1) ** sac


def khia_vom(x, y, n=9, goc=(0., -1.6), tren=None, day=None, xoe=1.2, sac=1.7, nhon=.55):
    """Tam giap ranh gothic nhu hinh ct_giap: cac ranh xoe quat tu diem 'goc', dau tren moi ranh khep thanh VOM NHON. x, y: toa do tren tam (vi du x -.5...5); tren(x) -> y dau ranh, day(x) -> y chan ranh (ham hoac so); n so ranh trong goc xoe (radian). nhon: do cao vom so voi be rong ranh. Tra ve h 0..1 (1 = mat tam va song)."""
    x, y = np.asarray(x, float), np.asarray(y, float); a = np.arctan2(x - goc[0], y - goc[1]); g = a / xoe * n + .5; t = (g % 1) * 2 - 1; b = xoe / n * np.hypot(x - goc[0], y - goc[1]); m = np.abs(a) < xoe * (np.floor(n / 2) + .5) / n
    if tren is not None: yt = tren(x) if callable(tren) else tren; e = yt - b * nhon * (1 - np.sqrt(np.maximum(1 - (.5 + .5 * np.abs(t)) ** 2, 0)) / .866); m = m * ss(0, .10 * np.median(b), e - y)
    if day is not None: yd = day(x) if callable(day) else day; m = m * ss(0, .14 * np.median(b), y - yd - b * .25 * t * t)
    return 1 - m * (1 - np.abs(t) ** sac)


def dinh(P, C, r, cao=1.):
    """Dau dinh tan hinh vom co vanh lom quanh: P (n, 3) hoac (n, 2), C (k, 3|2) tam dinh, r ban kinh. h -.25..1.   Dung:  P + N * (dinh(P, tam, .012) * .006)[:, None]"""
    P, C = np.asarray(P, float), np.atleast_2d(np.asarray(C, float)); h = np.zeros(len(P))
    for c in C: d = np.sqrt(((P[:, :len(c)] - c) ** 2).sum(1)) / r; h = np.where(d < 1, np.sqrt(np.maximum(1 - d * d, 0)) * cao, np.where(d < 1.35, np.minimum(h, -.25 * np.sin((d - 1) / .35 * np.pi)), h))
    return h


def vong_xich(o, u, v, day=.0022):
    """Chay hoa tiet giap luoi (vong sat dan nhau) len vat o: u, v (n,) tinh bang SO VONG (vi du u = goc / 2 / pi * 60, v = dai / .012). Day dinh theo phap tuyen toi 'day' met va ve thuoc tinh 'vong' cho xich(). Luoi can it nhat ~6 dinh moi vong.   Dung:  vong_xich(o, u, v); mon(o)"""
    u, v = np.asarray(u, float), np.asarray(v, float); h = np.zeros(len(u))
    for j in (-1, 0, 1, 2):
        r = np.floor(v) + j
        for i in (-1, 0, 1): x = u - (np.floor(u) + i + .5 + .5 * (r % 2)); y = (v - r - .5) * .80; d = np.hypot(x, y); q = np.sqrt(np.maximum(1 - ((d - .46) / .165) ** 2, 0)); h = np.maximum(h, q * (.68 + .5 * x * np.where(r % 2, 1, -1) + .10 * y).clip(.12, 1.2))
    h = (h / .95).clip(0, 1); deform(o, lambda P, N: P + N * (h * day)[:, None]); return paint(o, "vong", h)


def rai(s_max, buoc, le=.5):
    """Vi tri cach deu tren vien dai s_max, buoc gan dung: de rai dinh tan, hat."""
    n = max(int(round(s_max / buoc)), 1); return (np.arange(n) + le) * s_max / n


def _vom2(x, y, a, nhon=1.):
    """Khoang cach co dau toi vom nhon nua rong a, chan vom o y = 0 (am = trong)."""
    x = np.abs(x); c = a * nhon; return np.where(y > 0, np.hypot(x + c, np.maximum(y, 0)) - (a + c), x - a)


def bon_la(x, y, r=1., canh=4, lech=0.):
    """Khoang cach co dau toi hinh hoa bon la (canh=3: ba la) ban kinh ngoai r, tam 0 (am = trong)."""
    d = np.full(np.shape(x), 9.); q = r * (.52 if canh == 4 else .50)
    for i in range(canh): a = lech + math.pi / 2 + i * 2 * math.pi / canh; d = np.minimum(d, np.hypot(x - q * math.cos(a), y - q * math.sin(a)) - (r - q))
    return np.minimum(d, np.hypot(x, y) - r * .42)


def vom_gothic(u, v, w=.055, cao=1.6):
    """Hoa tiet cua so nha tho (tracery), lap theo u chu ky 1: khung vom nhon, hai vom nho ben trong, hoa bon la o tren. v 0..cao. Tra ve h 0..1 (1 = go da noi, 0 = o lom).
    Dung:  h = vom_gothic(goc / buoc, (z - z0) / buoc)"""
    x = np.asarray(u, float) % 1 - .5; y = np.asarray(v, float); y0 = cao - .86; f = lambda d, k: np.sqrt(np.maximum(1 - (d / (w * k)) ** 2, 0)); h = f(_vom2(x, y - y0, .5 - w * .5), 1.)
    x2 = np.abs(x) - .235; b = (_vom2(x, y - y0, .5 - w) < 0); h = np.maximum(h, b * .85 * f(_vom2(x2, y - y0 + .10, .20), .7)); h = np.maximum(h, b * .9 * f(np.hypot(x, y - y0 - .47) - .175, .7)); h = np.maximum(h, b * .75 * f(bon_la(x, y - y0 - .47, .145), .5)); h = np.maximum(h, b * .6 * f(bon_la(x2, y - y0 - .06, .10, 3), .45))
    return np.maximum(h, np.maximum(f(y - w * .6, 1.), (y > y0) * (_vom2(x, y - y0, .5) > 0) * .55)) * (y > 0) * (y < cao + .02)


def bua(P, freq=34., seed=0):
    """Vet bua go lom nong khap mat: 0 (phang) .. -1 (day vet).   Dung:  P + N * (bua(P, 30) * .0012)[:, None]"""
    a, b, i = cells(np.asarray(P) + .010 * fbm(P, freq * .4, 2, seed=seed + 5)[:, None], freq, seed); return -np.maximum(1 - (a / .62) ** 2, 0) * (.35 + .65 * i)


def vet_chem(P, N, n=8, dai=(.08, .25), rong=.0035, seed=1, huong=None):
    """Vet chem sau tren giap (Scarred Conqueror): n nhat thang ngau nhien, giua sau hai dau nong, mep day len. Tra ve (h, sang): h -1..+.3 nhan do sau (m), sang 0..1 de ve kim loai moi lo ra (cong vao 'mon' hoac 'vang').
    Dung:  h, sg = vet_chem(P, N, 10, seed=4); return P + N * (h * .005)[:, None]"""
    P, N = np.asarray(P, float), np.asarray(N, float); R = np.random.RandomState(seed); h = np.zeros(len(P)); g = np.zeros(len(P))
    for _ in range(n):
        i = R.randint(len(P)); c, m = P[i], N[i]; t = np.cross(m, R.normal(size=3)) if huong is None else np.asarray(huong, float) + R.normal(size=3) * .25; t = t - m * (t @ m); t /= np.linalg.norm(t); b = np.cross(m, t); L = R.uniform(*dai) * .5; q = P - c; x = q @ t / L; y = q @ b + .0025 * np.sin(x * 2 + i); k = (np.abs(x) < 1) & (np.abs(q @ m) < .05) & (N @ m > .2)
        w = rong * R.uniform(.7, 1.4) * np.sqrt(np.maximum(1 - x * x, 0)) + 1e-6; e = np.abs(y) / w; f = np.maximum(1 - x * x, 0) ** .5; h = np.where(k & (e < 1), np.minimum(h, -(1 - e) * f), np.where(k & (e < 2.2), np.maximum(h, .3 * f * np.sin((e - 1) / 1.2 * np.pi)), h)); g = np.where(k & (e < 1.3), np.maximum(g, f * (1.3 - e)), g)
    return h, g.clip(0, 1)


# ------------------------------------------------------------------ hoa van la cuon: nan bang Khoi roi lay ban do cao
_HV = {}


def _ve_day(v):
    """Day la cuon (rinceau) chay ngang, lap theo x chu ky 1, cao .5."""
    k = Khoi((0, 0, -.03), (1, .5, .09), v, False)
    for t in (-1, 0, 1):
        for j in (0, 1):
            c = (t + .25 + .5 * j, .25); d = 1 if j else -1; a = np.radians(180 + d * np.linspace(0, 180, 14)); k.loc([(c[0] + .25 * math.cos(b), c[1] + .185 * math.sin(b), .010) for b in a], .028, .024, ranh=2, sau=.3, k=.004)          # than song
            k.xoan((c[0] + .012, c[1] + d * .012), .172, .034, 0, d * 1.30, .026, duoi=((c[0] + .245, c[1] - d * .06), (c[0] + .215, c[1] + d * .005)), nang=(.012, .020), la=(95, 190, 285), h=.020)
            for g, l, w in ((150, .115, .036), (112, .13, .040), (58, .12, .038)): b = math.radians(180 + d * (180 - g)); p = np.array([c[0] + .25 * math.cos(b), c[1] + .185 * math.sin(b)]); o = np.array([math.cos(b), math.sin(b)]); u = np.array([-o[1], o[0]]) * d; k.loc([(*(p + o * .005), .008), (*(p + o * l * .45 + u * l * .15), .018), (*(p + o * l * .72 + u * l * .60), .018), (*(p + o * l * .55 + u * l * 1.05), .010)], w, .018, ranh=3, sau=.3, vuot=True, k=.004)
    return k


def _ve_la(k, p, goc, dai, w, cong=.35, h=.02, n=3):
    """Mot la acanthus nhieu thuy tu p, huong goc (do), cong ve mot ben."""
    o = np.array([math.cos(math.radians(goc)), math.sin(math.radians(goc))]); u = np.array([-o[1], o[0]]); q = lambda a, b, z: (*(np.array(p) + o * a * dai + u * b * dai), z)
    k.loc([q(0, 0, .006), q(.4, .02 * cong, .020), q(.75, .25 * cong, .024), q(1., .8 * cong, .012)], w, h, ranh=3, sau=.3, vuot=True, k=.004)
    for i in range(n):
        for s in (1, -1): a = .12 + .22 * i; k.loc([q(a, s * .02, .004), q(a + .16, s * .16, .015), q(a + .34, s * (.26 - .03 * i), .012), q(a + .40, s * (.36 - .05 * i), .004)], w * .62, h * .8, ranh=2, sau=.3, vuot=True, k=.004)


def _ve_dui(v):
    """O giua tam che dui: x -.5..+.5, y -.75..+.75, doi xung: nu giua, ba cap cuon, la nhon len va xuong mui."""
    k = Khoi((0, -.76, -.03), (.52, .76, .10), v); k.loc([(0, -.55, .008), (0, -.2, .012), (0, .2, .012), (0, .50, .008)], [.020, .030, .030, .020], .024, ranh=2, sau=.3)
    k.xoan((.205, .130), .150, .032, 205, -1.35, .030, duoi=((.01, -.16), (.055, -.04)), nang=(.012, .024), la=(110, 205, 290), h=.022); k.xoan((.180, -.210), .125, .028, 150, 1.30, .027, duoi=((.01, .02), (.045, -.09)), nang=(.012, .022), la=(100, 195, 280), h=.020); k.xoan((.165, .435), .105, .025, 205, -1.25, .024, duoi=((.01, .22), (.045, .32)), nang=(.012, .020), la=(90, 190), h=.018); k.xoan((.110, -.470), .085, .022, 150, 1.2, .021, duoi=((.008, -.32), (.03, -.39)), nang=(.010, .018), la=(110,), h=.016)
    _ve_la(k, (0, .47), 90, .26, .052, 0, n=3); _ve_la(k, (0, -.52), -90, .22, .032, 0, n=2); _ve_la(k, (.36, .10), 62, .28, .050, .5, n=2); _ve_la(k, (.33, -.02), -58, .26, .048, -.6, n=2); _ve_la(k, (.27, -.36), -52, .22, .040, -.5, n=2); _ve_la(k, (.30, .40), 60, .24, .042, .5, n=2)
    k.cau((0, .0, .01), (.085, .105, .050), k=.004); k.cau((0, .0, .045), (.045, .060, .030), k=.003)
    for i in range(5): a = math.radians(-90 + 45 * i); k.loc([(.075 * math.cos(a), .095 * math.sin(a), .014), (.115 * math.cos(a), .14 * math.sin(a), .02), (.145 * math.cos(a), .175 * math.sin(a), .008)], [.014, .020, .005], .016, ranh=1, sau=.2)
    return k


def _ve_lung(v):
    """Giua dai lung: x -1..+1, y -.3..+.3, doi xung: hoa huong duong va day cuon nho dan ra hai ben."""
    k = Khoi((0, -.31, -.03), (1.01, .31, .09), v); k.loc([(0, -.20, .008), (.16, -.215, .012), (.36, -.13, .012), (.56, .05, .012), (.76, .10, .012), (.99, -.02, .008)], [.020, .027, .027, .025, .021, .012], .024, ranh=2, sau=.3)
    k.xoan((.175, .020), .115, .026, 235, -1.35, .025, duoi=((.02, -.19), (.07, -.10)), nang=(.012, .022), la=(120, 215), h=.020); k.xoan((.440, .115), .110, .025, 250, -1.30, .024, duoi=((.27, -.18), (.36, -.06)), nang=(.012, .020), la=(120, 220, 300), h=.018); k.xoan((.560, -.120), .100, .024, 110, 1.25, .022, duoi=((.40, -.11), (.47, -.02)), nang=(.012, .020), la=(110, 210, 290), h=.018); k.xoan((.800, -.045), .085, .020, 130, 1.2, .019, duoi=((.62, .085), (.72, .06)), nang=(.012, .018), la=(110, 210), h=.016)
    _ve_la(k, (0, .0), 90, .27, .040, 0, n=3); _ve_la(k, (.03, .03), 62, .22, .028, -.6, n=1); _ve_la(k, (.63, .10), 40, .21, .038, .6, n=2); _ve_la(k, (.27, .10), 70, .18, .036, -.5, n=2); _ve_la(k, (.28, -.17), -28, .21, .036, .5, n=2); _ve_la(k, (.86, .08), 25, .15, .022, .5, n=1); k.cau((0, -.195, .01), (.055, .055, .040), k=.004); k.cau((0, -.195, .04), (.030, .030, .026), k=.003)
    return k


def _ve_tay(v):
    """Bao tay: hai cuon lon doi lung nhau (oo), x lap chu ky 1, y -.4..+.4."""
    k = Khoi((0, -.41, -.03), (.505, .41, .09), v); k.xoan((.236, .015), .205, .040, 222, -1.65, .034, duoi=((.0, -.33), (.05, -.20)), nang=(.014, .034), la=(80, 200), h=.032, ranh=2); _ve_la(k, (0, -.08), 90, .42, .045, 0, n=3); _ve_la(k, (0, -.22), -90, .18, .032, 0, n=1); _ve_la(k, (.10, .24), 28, .30, .040, .5, n=2); _ve_la(k, (.13, -.20), -32, .32, .042, -.5, n=2); _ve_la(k, (.505, .02), 90, .20, .030, 0, n=1); _ve_la(k, (.505, .0), -90, .20, .030, 0, n=1)
    for y in (.365, -.365): k.loc([(0, y, .004), (.12, y * .93, .012), (.27, y * 1.03, .012), (.40, y * .95, .012), (.52, y, .004)], .013, .014, ranh=2, sau=.3)
    k.cau((0, -.18, .02), (.036, .036, .028), k=.003); return k


def _ve_o(v):
    """O vuong lap theo x (vien tam dui): vach ngan, chu S cuon trong moi o. x 0..1, y 0..1."""
    k = Khoi((0, 0, -.05), (1, 1, .16), v, False)
    for t in (-1, 0, 1): k.loc([(t, -.05, .02), (t, .5, .03), (t, 1.05, .02)], .055, .05, tho=True); k.xoan((t + .36, .68), .20, .055, -30, 1.15, .050, duoi=((t + .5, .5),), nang=(.02, .035), nu=.9, h=.05); k.xoan((t + .64, .32), .20, .055, 150, 1.15, .050, duoi=((t + .5, .5),), nang=(.02, .035), nu=.9, h=.05); _ve_la(k, (t + .62, .66), 45, .30, .055, .4, h=.045, n=1); _ve_la(k, (t + .38, .34), 225, .30, .055, .4, h=.045, n=1)
    return k


HOA = dict(day=(_ve_day, .0025, 1.), dui=(_ve_dui, .003, 1.), lung=(_ve_lung, .003, 1.), tay=(_ve_tay, .0025, 1.), o=(_ve_o, .005, 1.))


def hoa_van(kieu="day"):
    """Ban do cao hoa van la cuon cham tay, mang (rong, cao) gia tri 0..1, kem khung toa do. kieu:
      'day'  day cuon chay ngang, LAP theo u chu ky 1, v 0...5 (vien, dai, co chan)      'dui'  o giua tam che dui, u -.5...5, v -.75...75 (doi xung)      'lung' giua dai lung, u -1..1, v -.3...3
      'tay'  hai cuon lon doi nhau, lap theo u chu ky 1 (doi xung quanh 0), v -.4...4      'o'    o vuong co chu S cuon, lap theo u chu ky 1, v 0..1 (vien tam dui)
    Thuong dung qua khac(u, v, kieu)."""
    if kieu in _HV: return _HV[kieu]
    f, vx, _ = HOA[kieu]; ma = hashlib.md5((inspect.getsource(Khoi) + inspect.getsource(_muot) + inspect.getsource(_ve_la) + inspect.getsource(f) + str(vx)).encode()).hexdigest()[:10]; p = os.path.join(PARTS, "_kl_hv_%s_%s.npz" % (kieu, ma)); lo = None
    if os.path.exists(p):
        try:
            with np.load(p) as z: H, lo, hi = z["H"], z["lo"], z["hi"]
        except Exception: lo = None
    if lo is None:
        k = f(vx); H = np.nan_to_num(k.do_cao(), nan=0.).clip(0, None); H = (H / np.percentile(H[H > 0], 99.5)).clip(0, 1).astype(F4); hi = (k.lo + k.v * (k.n - 1))[:2]; lo = np.array([-hi[0] if k.doi else k.lo[0], k.lo[1]]); tam = p[:-4] + "_%d.npz" % os.getpid(); np.savez(tam, H=H, lo=lo, hi=hi)
        try: os.replace(tam, p)
        except OSError: pass
    _HV[kieu] = (H, lo, hi); return _HV[kieu]


def khac(u, v, kieu="day", lap=None):
    """Do cao hoa van tai (u, v): 0 = nen, 1 = dinh. lap: chu ky lap theo u (mac dinh 1 cho 'day', 'tay', 'o'). Ngoai khung tra 0.
    Dung:  h = khac(goc / 2 / pi * 3, (t - .5) * .8, 'tay');  P + N * (h * .006)[:, None];  paint(o, 'vang', ss(.08, .25, h))      (ti le: giu 1 don vi u = 1 don vi v tren mat that de cuon khong meo)"""
    H, lo, hi = hoa_van(kieu); u, v = np.asarray(u, float), np.asarray(v, float); lap = (1. if kieu in ("day", "tay", "o") else None) if lap is None else lap
    if lap: u = (u - (-.5 if kieu == "tay" else 0)) % lap + (-.5 if kieu == "tay" else 0)
    return _lay(H, lo, hi, u, v)


def _lay(H, lo, hi, u, v):
    x = (u - lo[0]) / (hi[0] - lo[0]) * (H.shape[0] - 1); y = (v - lo[1]) / (hi[1] - lo[1]) * (H.shape[1] - 1); m = (x >= 0) & (y >= 0) & (x <= H.shape[0] - 1) & (y <= H.shape[1] - 1); x, y = x.clip(0, H.shape[0] - 1.001), y.clip(0, H.shape[1] - 1.001); i, j = x.astype(int), y.astype(int); a, b = x - i, y - j
    return np.where(m, (H[i, j] * (1 - a) + H[i + 1, j] * a) * (1 - b) + (H[i, j + 1] * (1 - a) + H[i + 1, j + 1] * a) * b, 0.)


# ------------------------------------------------------------------ uon theo mat cong, tam giap
def phap(S, u, v, e=1e-3, huong=(0, -1, 0)):
    """Phap tuyen cua mat S(u, v) -> (n, 3), quay ve phia huong."""
    a = S(u + e, v) - S(u - e, v); b = S(u, v + e) - S(u, v - e); n = np.cross(a, b); n /= np.linalg.norm(n, axis=1)[:, None] + 1e-15; return n * np.where((n * np.asarray(huong, float)).sum(1) < 0, -1, 1)[:, None]


def uon(o, S, rong=1., goc=(0., 0.), sau=None, nang=0., huong=(0, -1, 0)):
    """Uon vat o he rieng (x phai, y len, z noi ra) len mat cong S(u, v) -> (n, 3): u = goc[0] + x * rong, v = goc[1] + y * rong, noi ra theo phap tuyen z * (sau or rong) + nang. huong: phia ngoai cua mat."""
    P = verts(o); u, v = goc[0] + P[:, 0] * rong, goc[1] + P[:, 1] * rong; X = np.asarray(S(u, v), float); X = X + phap(S, u, v, huong=huong) * (P[:, 2] * (sau or rong) + nang)[:, None]; o.data.vertices.foreach_set("co", X.astype(F4).ravel())
    f = o.data.polygons[len(o.data.polygons) // 2]; o.data.update(); return o


_LON = (          # lon bom nguc nua phai, toa do diem anh trong anh chinh phong to (tam 690, 1040 px = 1 don vi): (diem..., nua rong, nang, so soi)
    (((795, 236), (862, 212), (955, 160), (1060, 126), (1152, 170), (1208, 262), (1214, 366), (1166, 476), (1100, 560)), 44, .010, 2.6), (((795, 262), (885, 248), (985, 236), (1078, 262), (1128, 338), (1118, 430), (1066, 520), (1068, 600)), 42, .020, 2),
    (((795, 262), (860, 268), (942, 298), (1018, 368), (1040, 456), (1006, 548), (948, 624), (938, 706)), 52, .012, 3), (((812, 264), (872, 338), (930, 416), (942, 500), (898, 586), (856, 660), (862, 742)), 54, .026, 2.4),
    (((756, 262), (770, 340), (826, 414), (868, 484), (850, 566), (796, 640), (790, 724)), 56, .014, 3), (((712, 292), (716, 372), (748, 450), (782, 528), (766, 612), (722, 684), (740, 762)), 46, .026, 2),
    (((800, 175), (850, 128), (925, 100), (1000, 104), (1052, 92)), 30, .012, 2), (((770, 165), (800, 112), (850, 78), (912, 66), (950, 44)), 27, .006, 2))
_SOI = (((960, 205), (1060, 178), (1138, 226), (1172, 312), (1166, 402), (1112, 500)), ((900, 300), (985, 344), (1062, 408), (1080, 490), (1030, 575), (1000, 650)), ((838, 330), (900, 405), (982, 470), (978, 555), (912, 625), (898, 700)), ((775, 300), (836, 390), (902, 462), (896, 545), (838, 620), (826, 700)), ((722, 350), (770, 440), (818, 510), (800, 590), (756, 660), (760, 740)))


def _nan_nguc(v):
    k = Khoi((0, -.38, -.035), (.56, .36, .20), v); q = lambda p: ((p[0] - 690) / 1040, (400 - p[1]) / 1040)
    for i, (C, w, z, r) in enumerate(_LON):
        m = len(C) - 1; g = w / 1040; C = np.array(C, float); d = np.linspace(0, 1, m + 1); t = np.gradient(C, axis=0); t /= np.linalg.norm(t, axis=1)[:, None]; C = C + np.stack([-t[:, 1], t[:, 0]], 1) * (np.sin(d * 2.1 * np.pi) * 12 * (d > .1))[:, None]          # them nhip song
        k.loc([(*q(c), z + (.018 * math.sin(math.pi * j / m) if j < m else -.006)) for j, c in enumerate(C)], g * .92, g * 1.0, ranh=r, sau=.46, nhon=.2, vuot=((0, .20), (.15, .42), (.40, 1.), (.56, .96), (.78, .46), (1, .02)), k=.003, lech=(.35, .1, -.3, .25)[i % 4])
    k.loc([(0, -.06, .02), (0, -.15, .034), (0, -.24, .028), (0, -.33, .004)], .030, .026, ranh=3, sau=.36, vuot=True, k=.003)
    for C in _SOI: m = len(C) - 1; k.loc([(*q(c), .012 - .014 * j / m) for j, c in enumerate(C)], .0110, .012, ranh=0, vuot=True, k=.003)
    k.khung((0, .178, .034), .37, .36); _mat_thu(k, "gam", .15); k.khung(); k.cau((0, .080, .014), (.045, .045, .040), k=.02)
    for x, a in ((.0, 0), (.030, 6), (.058, 14)): k.loc([(x, .075, .045), (x * 1.3, .035, .060), (x * 1.5 + .004, -.01, .048), (x * 1.2, -.05 + x * .4, .020)], .020, .020, ranh=2, sau=.3, vuot=True, k=.004)          # rau duoi cam
    return k


def _khac_nguc(v): k = _nan_nguc(v); a, b = k.mang(), k.mang(3, 2, lambda P: 1 - ss(.10, .16, np.hypot(P[..., 0], P[..., 1] - .17)), .004); return [*a, *b]
def _cao_nguc(v): k = _nan_nguc(v); hi = (k.lo + k.v * (k.n - 1))[:2]; return [np.nan_to_num(k.do_cao(), nan=0.).clip(0, None).astype(F4), np.array([[-hi[0], k.lo[1]], hi]), np.zeros(1), np.zeros(1)]


def bom_nguc(ten="BomNguc", mat=None, S=None, rong=.81, goc=(0., 1.97), sau=None, nang=0., vox=.0030):
    """Phu dieu nguc cua anh chinh: mat quy su tu nho o giua phia tren, mot cap bom lon hinh ngon lua toa ra hai ben roi ru xuong. He rieng: x -.54..+.54, y -.35 (ngon duoi) .. +.35, mat o y ~ .178, noi cao toi ~ .13 (chop mui), bom ~ .05-.08, day chim -.03 duoi mat tam. rong .76-.80 thi khop anh chinh.
    S(u, v) -> (n, 3): mat giap nguc (u = x the gioi, v = cao do), vi du lambda x, z: np.stack([x, y_truoc(x, z), z], 1). S=None: tra ve phang. Tra ve (high da mon, low_tho). Bom la khoi rieng, vat lieu dong(); tam nen de rieng, vat lieu giap().
    Dung:  hi, lo = bom_nguc('BomNguc', dong(), S, rong=.80, goc=(0, 1.97))   roi nuong [tam_nen_high, hi] xuong mot ban low cua giap nguc (cage ~ .06), hoac day ban low theo bom_nguc_cao()."""
    v, q, v2, q2 = _nho("nguc", _khac_nguc, vox); o, l = luoi(ten + "_high", v, q, mat), luoi(ten, v2, q2); deform(o, lambda P, N: P + N * (.0009 * fbm(P, 42, 3, seed=9))[:, None]); mon(o, them=.85 * (1 - ss(.004, .034, verts(o)[:, 2])))
    if S is not None: [uon(x, S, rong, goc, sau, nang) for x in (o, l)]
    return o, l


def bom_nguc_cao(x, y, tron=0):
    """Do cao phu dieu nguc (don vi he rieng, 0 ngoai hoa tiet, toi ~ .13) va mat na vang 0..1 tai (x, y) he rieng: x = (X - goc[0]) / rong ... De day ban low cho dung bong, ve 'vang' hoac lam toi nen."""
    if "nguc" not in _HV:
        H, b, _, _ = _nho("nguc_cao", _cao_nguc, .0030); _HV["nguc"] = (H, b[0], b[1])
    H, lo, hi = _HV["nguc"]
    for _ in range(tron): q = np.pad(H, 1, "edge"); H = (q[2:, 1:-1] + q[:-2, 1:-1] + q[1:-1, 2:] + q[1:-1, :-2] + 2 * H) / 6
    h = _lay(H, lo, hi, np.asarray(x, float), np.asarray(y, float)); return h, ss(.002, .010, h)
