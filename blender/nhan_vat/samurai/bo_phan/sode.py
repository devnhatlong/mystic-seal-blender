"""Hai tam che vai lon (sode) cua samurai phieu bat: la son den mon toi sat toi, bong mo; day xanh bac THUA (.040 m) va TO (.0095 m) tach roi nhau; vien tung doan mau xuong ban / sat mon; day buoc va no mau xuong ban; khong co mau vang. Mat trong lot da nau cu may mep, thay lan cac la (khong phai lo den).
Tam cong nhe om bap tay, cach ong tay ao 2-3 cm, hoi lech ra sau, mep tren uon vao om dau vai. Tam PHAI bi chem mot nhat: dut / mat vai day, mat no day goc truoc duoi, goc do bo tron de khong dam vao bao cang tay khi vung kiem.
Tam DAI va HEP (sau la, cao .31, rong .24): mep tren nam tren vai ngay sat che gay cua mu (ho chung 3 cm o the nghi), mep duoi toi gan khuyu.
Trong so khop so tren 290-340 khung dong tac that (anh/sode4: xuat.py, khop.py, lo_do.py, do2.py, day2.py): ben trai pha upperarm_l voi clavicle_l / spine_05 / spine_03 nen nguoi gap xuong thi tam RU xuong chu khong nam ngang nhu cai khay; ben phai khoang 50-75% upperarm_twist_01_r, con lai clavicle_r / spine_05, moi hang ngang mot gia tri (chi doi deu tu truoc ra sau) nen gio kiem len thi tam di cham hon tay, truot ra ngoai vai va khong nhau la. Day buoc: dau trong theo quai vai cua giap, dau ngoai theo mep tam, giua nam tren vai ao (can parts/giap, parts/tay co truoc).
No day va day buoc dung ben trai roi soi guong sang phai sau khi nuong; hai tam giap la hai tam rieng (vet mon khac nhau).
Chay:  python chay.py bo_phan/sode.py                        nuong 2048, luu parts/sode.blend
       python chay.py bo_phan/sode.py cao chup=ngoai         chi chup ban cao o the goc
       python chay.py bo_phan/sode.py nuong=512 thu          nuong thu vao tex/sode_thu_*, khong luu parts/
       python chay.py bo_phan/sode.py xem chup=tq@sam_thu    chup lai tu parts/sode.blend, khong dung gi
       python chay.py bo_phan/sode.py trongso                chi thay trong so trong parts/sode.blend (khong nuong)
       python chay.py bo_phan/sode.py nuong=512 thu tam=<tep.blend>   nhu tren, them ban thu de chup phim
       python chay.py bo_phan/sode.py luoi=<tep.npz>         ghi ban thap + toa do (s, y) cho bo khop trong so, khong nuong
       them: bo=tay,mu,giap (chup cung bo phan khac), nguoi, kiem (do khoang ho o moi tu the voi da, ong tay, mu)"""
import sys; sys.argv += [] if "--" in sys.argv else ["--"]
from bo_phan.lamen import *; import bo_phan.lamen as LM; from bo_phan.lamen import _vl as chung, _ong_det, _doc, day_lua_, _ct, _nh, _gx, _o
import om_nguoi as ON
AR = sys.argv[sys.argv.index("--") + 1:]; arg = lambda k, d=None: next((a.split("=", 1)[1] for a in AR if a.startswith(k + "=")), d); bao = lambda *a: print("%.0fs" % (time.time() - T0), *a, flush=True)
CAO_, THU, XEM, CO, CHUP = "cao" in AR, "thu" in AR, "xem" in AR, int(arg("nuong", 2048)), [c for c in arg("chup", "").split(",") if c]
reset(); S_ = SAM["sode"]; PI = np.pi; rd = math.radians; gs = lambda x, w: np.exp(-(np.asarray(x, float) / w) ** 2)


# ================================================================== 1. mat tam giap: cong quanh truc doc canh tay, nghieng ra ngoai
NGHIENG, CAO, RONG, BK, LOE, LEN = rd(40.), S_["tren"] - S_["duoi"], S_["rong"], .160, .88, .028          # LEN: mep tren lan them len vai bay nhieu (toi sat che gay cua mu)
UON, Y_U, UD, Y_D = 3.0, .080 + LEN, {1: 1.0, -1: 1.2}, .130 + LEN          # tam gan co hon 1.3 cm va cao hon 2 cm so voi ban dau (che gay cua mu moi nho hon); .080 tren uon vao om dau vai: UON * (Y_U - y)^2 met; tu .130 tro xuong uon nhe ve phia tay: cac la long day nen tam RU vong xuong chu khong thang nhu cai khay
D_ = V(math.sin(NGHIENG), 0, -math.cos(NGHIENG)); _n = V(math.cos(NGHIENG), 0, math.sin(NGHIENG)); _R = xoay(D_, -14.); N0_, S0_ = _R @ _n, _R @ V(0, -1, 0); DINH = V(.2437, .055, 1.5180) - D_ * LEN          # DINH: giua mep tren
LA, CHOP, KHOET = int(arg("la", S_["la"])), .050, lambda s: .026 * np.abs(2 * np.asarray(s, float) - 1) ** 2.4          # tam tren cao .046, hai goc tren khoet tron (gio tay khong dam vao co)
KHUYET = {1: lambda s: .007 * np.abs(2 * np.asarray(s, float) - 1) ** 7, -1: lambda s: np.maximum(.007 * np.abs(2 * np.asarray(s, float) - 1) ** 7, .058 * np.clip(1 - np.asarray(s, float) * RONG / .135, 0, 1) ** 1.7)}          # khuyet mep duoi theo s (0 truoc .. 1 sau): tam phai bo tron goc truoc duoi chung 3 cm (khong dam vao bao cang tay khi gio kiem)


def mat(s, y, z=0., ben=1):
    """Diem tren tam TRAI: s 0..1 tu TRUOC ra SAU, y met tu mep tren, z met ra ngoai. ben = -1: tam phai (soi guong, s van tu truoc ra sau)."""
    s, y, z = np.broadcast_arrays(np.asarray(s, float), np.asarray(y, float), np.asarray(z, float)); g = (.5 - s) * RONG / BK * (LOE + (1 - LOE) * np.minimum(y / CAO, 1)); n = N0_ * np.cos(g)[..., None] + S0_ * np.sin(g)[..., None]; u, v = np.maximum(Y_U - y, 0)[..., None], np.maximum(y - Y_D, 0)[..., None]; P = DINH + D_ * y[..., None] + (n - N0_) * BK - N0_ * (UON * u ** 2 + UD[ben] * v ** 2); n = nm(n - D_ * (2 * (UON * u - UD[ben] * v) * np.cos(g)[..., None])); return (P + n * z[..., None]) * (ben, 1, 1)


def phap(s, y=.1, ben=1): return nm(mat(s, y, .01, ben) - mat(s, y, 0., ben))
# ------------------------------------------------------------------ trong so khop so tren 290-340 khung dong tac that (anh/sode4/khop.py, lo_do.py do cho ao nhoi len mat tam, do2.py do cat xuyen luoi x luoi)
# Tam: 8 hang (y = Y_NUT, met tu mep tren) cach nhau " / ", moi hang cac nut s = 0 (truoc) .. 1 (sau) chia deu, cach nhau " , ", moi nut phan tram theo XUONG. Ben phai chi hai nut truoc / sau: doi deu theo be ngang nen la khong nhau.
Y_NUT = np.array([0, .050, .0933, .1367, .18, .2233, .2667, .31]); _bang = lambda t: np.array([[[float(x) for x in n.split()] for n in r.split(",")] for r in t.split("/")]) / 100
XUONG = {1: ('clavicle_l', 'spine_05', 'spine_03', 'upperarm_l'), -1: ('clavicle_r', 'spine_05', 'upperarm_r', 'upperarm_twist_01_r')}
TAM_W = {1: _bang("""13 62 0 25 , 0 78 0 22 , 0 84 0 16 , 0 84 0 16 , 0 70 0 30 / 24 44 0 32 , 12 52 0 36 , 8 59 0 33 , 0 67 2 31 , 0 65 0 35 / 21 34 6 40 , 14 39 5 41 , 9 46 6 40 , 3 51 7 39 , 0 50 9 41 / 20 20 15 45 , 14 23 15 48 , 9 31 14 46 , 4 38 13 46 , 0 37 15 48 / 17 2 28 53 , 12 16 21 51 , 9 20 19 52 , 6 26 18 50 , 2 31 17 50 / 17 0 22 61 , 14 2 25 59 , 8 16 20 56 , 4 23 17 56 , 2 22 18 58 / 0 0 37 63 , 0 0 36 64 , 10 0 30 60 , 12 8 22 58 , 7 21 10 62 / 0 0 35 65 , 3 0 36 61 , 10 0 36 54 , 5 0 38 57 , 5 11 21 63"""),
         -1: _bang("""33 17 0 50 , 33 19 0 48 / 37 5 0 58 , 38 7 0 55 / 35 1 0 64 , 37 3 0 60 / 32 1 0 67 , 36 2 0 62 / 29 0 0 71 , 35 3 0 62 / 26 0 0 74 , 34 4 0 62 / 24 0 0 76 , 33 6 0 61 / 23 0 0 77 , 33 8 0 59""")}
# Day buoc (truoc, sau): 11 vong day tu quai vai ra mep tam, phan tram theo XUONG_DAY
XUONG_DAY = {1: ("clavicle_l", "spine_05", "neck_01", "upperarm_l"), -1: ("clavicle_r", "spine_05", "neck_01", "upperarm_r", "upperarm_twist_01_r")}
DAY_W = {1: [_bang(t)[0] for t in ("""41 21 38 0 , 36 30 32 2 , 34 32 30 3 , 40 34 13 14 , 38 35 12 15 , 32 31 14 24 , 44 27 15 14 , 47 28 12 14 , 38 28 10 24 , 23 38 8 31 , 5 57 0 38 , 0 62 0 38 , 0 76 0 24 , 0 76 0 24 , 12 53 0 35""", """30 39 31 0 , 29 37 31 3 , 29 36 32 3 , 26 41 23 10 , 26 41 23 11 , 30 44 11 15 , 33 46 3 18 , 29 55 0 16 , 18 57 4 21 , 11 52 6 31 , 9 40 10 41 , 17 42 6 35 , 3 77 0 20 , 0 81 0 19 , 0 70 0 30""")],
         -1: [_bang(t)[0] for t in ("""42 21 36 0 0 , 35 35 27 0 3 , 35 35 27 0 4 , 35 44 11 0 10 , 34 45 10 0 11 , 37 43 15 0 5 , 47 28 20 0 5 , 49 25 15 0 10 , 46 29 9 0 15 , 40 34 0 8 18 , 30 34 0 9 27 , 22 31 0 6 41 , 32 18 0 0 50 , 34 15 0 0 51 , 38 5 0 0 57""", """30 38 31 0 0 , 31 33 35 0 0 , 31 33 36 0 0 , 30 31 32 0 7 , 30 30 33 0 7 , 40 27 23 10 0 , 41 30 17 12 0 , 33 49 7 11 0 , 33 42 12 13 0 , 33 21 26 20 0 , 37 0 28 15 19 , 36 0 22 10 32 , 36 12 4 0 47 , 34 17 0 0 49 , 38 7 0 0 55""")]}


def trong_tam(s, y, ben):
    """Trong so cua diem (s, y) tren tam ben `ben`: noi suy giua cac nut cua TAM_W."""
    B = TAM_W[ben]; n = B.shape[1]; s, y = np.atleast_1d(np.asarray(s, float)), np.atleast_1d(np.asarray(y, float)); a = np.clip(s, 0, 1) * (n - 1); j = np.minimum(a.astype(int), n - 2); a = (a - j)[:, None]; k = np.clip(np.searchsorted(Y_NUT, y) - 1, 0, len(Y_NUT) - 2); b = np.clip((y - Y_NUT[k]) / (Y_NUT[k + 1] - Y_NUT[k]), 0, 1)[:, None]
    W = (B[k, j] * (1 - a) + B[k, j + 1] * a) * (1 - b) + (B[k + 1, j] * (1 - a) + B[k + 1, j + 1] * a) * b; return W / W.sum(1, keepdims=True)


def gan_tam(o, ben): s = _doc(o, "s_"); ghi_trong_so(o, list(XUONG[ben]), trong_tam(s if ben == 1 else 1 - s, _doc(o, "t_"), ben)); return o


NO_CHO = ((.905, .046), (.085, CAO - .0165), (.915, CAO - .0165))          # cho buoc ba no day (s, y)
def gan_phu(o, ben):
    """Trong so cua no day / day buoc theo thuoc tinh loai_ (0-2: no; 10, 11: day truoc, sau) va doan_ (0..1 doc day). Moi no la mot khoi cung theo cho buoc cua no."""
    m, d = _doc(o, "loai_").round().astype(int), _doc(o, "doan_"); X = list(dict.fromkeys(XUONG_DAY[ben] + XUONG[ben])); W = np.zeros((len(m), len(X)))
    for i, (s, y) in enumerate(NO_CHO): w = trong_tam(s, y, ben)[0]; W[np.ix_(m == i, [X.index(b) for b in XUONG[ben]])] = w
    for i in (0, 1): B = DAY_W[ben][i]; k = m == 10 + i; u = np.linspace(0, 1, len(B)); W[np.ix_(k, range(B.shape[1]))] = np.stack([np.interp(d[k], u, B[:, j]) for j in range(B.shape[1])], 1)
    o.vertex_groups.clear(); ghi_trong_so(o, X, W / W.sum(1, keepdims=True)); return o


def danh_dau(o, mon, doan): [o.data.attributes.new(t, "FLOAT", "POINT").data.foreach_set("value", np.broadcast_to(np.asarray(v, np.float32), len(o.data.vertices)).astype(np.float32).copy()) for t, v in (("phu_", 1.), ("loai_", mon), ("doan_", doan))]


# ------------------------------------------------------------------ vat lieu: samurai phieu bat, khong vang
def _ria(n, c, q, sang=1.):
    """Vien tam thay cho vang cua lamen (cung loi voi kusazuri): tung doan dai la day bo mau xuong ban, doan con lai da bong ra, chi con sat mon toi."""
    a, b = n.noise(30, 6, .68, .5), n.noise(190, 4, .65); g = n.ramp(n.mix(n.noise(6.5, 2, .5, .3), a, .22), (.475, 0), (.515, 1)); x = n.mix(srgb("#5F5745"), srgb("#8C8370"), n.ramp(a, (.34, 0), (.58, 1))); x = n.mix(x, srgb("#A79E88"), _nh(n, c, .45)); x = n.mix(x, srgb("#3B3226"), _nh(n, n.ramp(n.mix(a, b, .4), (.54, 0), (.68, 1)), .75)); t = n.mix(srgb("#242324"), srgb("#4A4744"), n.ramp(n.mix(a, b, .5), (.38, 0), (.62, 1))); t = n.mix(t, srgb("#6E6A64"), _nh(n, c, .55)); m = n.mix(x, t, g)
    k = n.ramp(q, (.06, 0), (.7, 1)); return n.mix(m, srgb("#0E0B09"), _nh(n, k, .85)), n.mix(n.ramp(b, (.3, .66), (.7, .88)), n.ramp(b, (.3, .42), (.7, .62)), g), n.mix(0., .55, g)
LM._vang = _ria          # son() doc ham nay cho thuoc tinh 'vang_': chi doi trong lan chay cua tep nay


def son_cu(ten, mau, mon_):
    """son() cua lamen nhung cho son bong tro ra sat SAM (khong phai sat trang), bong mo."""
    m = son(ten, mau, mon_); dich = {"#A39D93": "#5C5954", "#5B3A28": "#42301F", "#33211A": "#241A14", "#4A3226": "#33271F"}
    for x in m.node_tree.nodes:
        if x.type == "VALTORGB":          # phu bui: bot bong (.27..46 -> .42..62), khong loe trang duoi den
            for e in x.color_ramp.elements:
                for a, b in ((.27, .42), (.46, .62)):
                    if np.allclose(e.color[:3], a, atol=1e-4): e.color = (b, b, b, 1)
        for i in x.inputs:
            if i.type == "RGBA" and not i.is_linked:
                for a, b in dich.items():
                    if np.allclose(np.array(i.default_value)[:3], srgb(a), atol=2e-3): i.default_value = (*srgb(b), 1)
    return m


def thiec(ten="Thiec", sang=1.):
    """Dinh sat / thiec cu xin mau: thay cho dinh vang."""
    n = Nut(ten); c, q = _ct(n); g = _gx(sang); a, b = n.noise(45, 5, .65, .4), n.noise(260, 4, .65); m = n.mix(g("#6E6A62"), g("#A8A292"), n.ramp(n.mix(a, b, .4), (.34, 0), (.62, 1))); m = n.mix(m, g("#CFC8B4"), _nh(n, c, .6)); m = n.mix(m, srgb("#3A322A"), _nh(n, n.ramp(n.noise(70, 6, .74, .7), (.50, 0), (.68, 1)), .6)); m = n.mix(m, srgb("#0E0C0B"), _nh(n, n.ramp(q, (.06, 0), (.7, 1)), .85))
    return n.xong(m, n.mix(.42, .70, b), n.mix(.65, .15, n.ramp(q, (.1, 0), (.7, 1))), b, .2, .0008)


SON, XANH, DAY_MAU, NO_MAU = "#15161A", "#191D28", "#776D58", "#9C937D"          # la; tam tren (den hoi xanh); day buoc vai; no day
MON_LON = {1: ((.20, .175, .030), (.80, .075, .020), (.52, .228, .020)), -1: ((.66, .190, .032), (.30, .060, .022), (.93, .120, .018))}          # vet mon lon bat doi xung (s, y, ban kinh)
CHEM = V(.16, .098), V(.60, .171)          # nhat chem cheo tam phai (s, y) hai dau: cat qua hai la, dut day
DUT = {1: {(3, 1): ("dut", .52)}, -1: {(2, 1): ("mat", 0), (3, 2): ("dut", .46), (1, 4): ("dut", .60)}}          # day xau dut / mat: (la, cot tinh tu TRUOC): "mat" chi con lo xo; "dut" con khuc tren (ti le), dau xo venh ra


def doc_mau(o, t): c = np.empty(len(o.data.vertices) * 4, F4); o.data.color_attributes[t].data.foreach_get("color", c); return c.reshape(-1, 4)[:, 0].astype(float)


def lam_cu(ten, hi, ben, M):
    """Tam da qua nhieu tran: mang son bong lon khong doi xung, bui day dan xuong duoi, sac day tung soi, vai day dut / mat, mot nhat chem cheo (tam phai). Sua thang tren vat ban cao cua tam_la."""
    y_ = lambda P: (P * (ben, 1, 1) - DINH) @ D_; ds_ = lambda P: ((.5 - ((P * (ben, 1, 1) - DINH) @ S0_) / RONG)); R = np.random.default_rng(31 + ben); a, b = CHEM; d = (b - a) * (RONG, 1); L = np.linalg.norm(d); d = d / L
    def chem(P): q = np.stack([(ds_(P) - a[0]) * RONG, y_(P) - a[1]], 1); t = q @ d / L; e = np.abs(q @ V(-d[1], d[0]) - .006 * np.sin(PI * np.clip(t, 0, 1)) + .0012 * fbm(P, 60, 3, seed=7)); return e, .0017 * np.sin(PI * np.clip(t, 0, 1)) ** .5 * (t > 0) * (t < 1)
    for o in hi:
        P = verts(o); y = y_(P); bui = ss(-.02, CAO, y + .05 * fbm(P, 9, 3, seed=ben + 4)) * (.06 + .46 * ss(-.05, .35, fbm(P, 24, 4, seed=ben + 2)))
        if "_la_" in o.name:
            su, vg = doc_mau(o, "sut_") * .55, doc_mau(o, "vang_"); v = fbm(P, 46, 4, seed=9 + ben)
            for s0, y0, r in MON_LON[ben]: su = np.maximum(su, .85 * ss(1.15, .45, np.linalg.norm(P - mat(s0, y0, .002, ben), axis=1) / r + 1.5 * v))
            if ben == -1: e, w = chem(P); k = np.maximum(w, 1e-5); su = np.maximum(su, (w > 0) * .95 * ss(2.6, .9, e / k + 1.2 * v)); n = phap(ds_(P), np.maximum(y, 0), ben); deform(o, lambda P, N: P - n * (np.maximum(1 - e / k, 0) * (w > 0) * .0013)[:, None])
            paint(o, "sut_", su); paint(o, "ban_", np.maximum(doc_mau(o, "ban_"), bui).clip(0, .8)); mon(o, nho=2., to=6., khe=.7, them=doc_mau(o, "khe_")); o.data.materials.clear(); o.data.materials.append(chung(son_cu, XANH if XANH.strip("#") in o.name else SON, .60))
        elif o.name.endswith("_chi"): sua_day(o, ben, M, R, bui)
        elif "_dayvang" in o.name: o.data.materials.clear(); o.data.materials.append(chung(day_lua_, "#6A604E"))
        elif "_Dinh" in o.name or "_Cham" in o.name: o.data.materials.clear(); o.data.materials.append(chung(thiec, .80 if "_Cham" in o.name else .62))


def sua_day(o, ben, M, R, bui):
    """Sac rieng cho tung soi day xau, xoa day mat, cat ngan day dut (dau xo, venh ra). Moi soi = 26 vong x 13 diem, theo thu tu la 1.., cot trai -> phai nhin tu ngoai."""
    n = 26 * len(LM._LX); P = verts(o); K = (LA - 1) * COT; assert len(P) >= K * n, (len(P), K, n); T = doc_mau(o, "tong_"); xoa = np.zeros(len(P), bool); Q = P.copy(); ban = .5 * bui
    for k in range(K):
        la, c = k // COT + 1, k % COT; c = c if ben == 1 else COT - 1 - c; i = np.arange(k * n, (k + 1) * n); T[i] = R.choice([.30, .42, .52, .68]) + R.uniform(-.06, .06); kieu, tl = DUT[ben].get((la, c), (None, 0)); v = np.repeat(np.arange(26) / 25, 13)
        if kieu == "mat": xoa[i] = True
        if kieu == "dut":
            x = np.tile(np.arange(13), 26); het = tl + .05 * R.normal(size=13)[x]; xoa[i[v > het]] = True; f = ss(tl - .30, tl, v); N = phap(.5, .1, ben); ngang = nm(np.cross(N, D_ * (ben, 1, 1))); Q[i] += N * (f * .0024)[:, None] + ngang * (f * .0028 * (1 if k % 2 else -1) + f * .0012 * (x - 6) / 6)[:, None]; ban[i] = np.maximum(ban[i], .5 * f); T[i] = T[i] * (1 - .4 * f)          # dau xo toe ra, lem dat
    paint(o, "tong_", T.clip(0, 1)); paint(o, "ban_", ban.clip(0, .7)); deform(o, lambda P, N: Q); b = bmesh.new(); b.from_mesh(o.data); b.verts.ensure_lookup_table(); bmesh.ops.delete(b, geom=[f for f in b.faces if any(xoa[q.index] for q in f.verts)], context="FACES"); b.to_mesh(o.data); b.free(); o.data.update()


def lot_da(ten, M, ben):
    """Lot da nau cu mat trong: duong gap mo theo tung la, cho phong nhe theo vay, mot duong chi may quanh mep, mep da gap day."""
    s, r = np.linspace(.0005, .9995, int(M.W / .0009)), np.linspace(0, 1, int(CAO / .0009))[:, None]; so = s if ben == 1 else 1 - s; yt, yb = np.maximum(KHOET(so), 0) + .0001, CAO - KHUYET[ben](so) - .0001; Y = yt + (yb - yt) * r; P, N = M(s, Y, -LM.LOT, True); N = -N; d = np.minimum(np.minimum(Y - yt, yb - Y), np.minimum(s, 1 - s) * M.W); t = s * M.W
    h, c = khau(d - .0085, np.where(np.minimum(Y - yt, yb - Y) < np.minimum(s, 1 - s) * M.W, t + 0 * Y, Y + 0 * t), .0062, .62, .0010); E = (CAO - CHOP) / LA; ke = np.min([np.abs(Y - (CHOP + k * E) - .0006 * np.sin(t * 60 + k)) for k in range(LA)], 0); doc = np.abs(((t / (M.W / (COT * 2))) % 1) - .5) * 2
    z = .0006 * h + .0009 * ss(.0035, .0085, d) * ss(.016, .0095, d) - .0012 * np.exp(-(ke / .0011) ** 2) * (d > .010) + .0009 * np.exp(-((ke - .0045) / .0028) ** 2) * (d > .012) - .0004 * np.exp(-((1 - doc) / .10) ** 2) * (d > .012) + .0007 * fbm(P, 30, 4, seed=5) + .0006 * nhan_da(P.reshape(-1, 3), 55, 3).reshape(Y.shape) - .0006 * ss(.0014, 0, d); P = P + N * (z * ss(0, .0012, d))[..., None]; m, n = Y.shape; F, i, j = _o(m, n)
    o = luoi(ten + "_lot", P.reshape(-1, 3), F); paint(o, "chi_", c.ravel()); paint(o, "ban_", (.35 * ss(.10, CAO, Y) * (.3 + fbm(P, 18, 3, seed=8))).ravel().clip(0, 1)); mon(o, nho=2., to=6., them=(.55 * np.exp(-(ke / .0012) ** 2) * (d > .010)).ravel()); o.data.materials.append(chung(da_lot)); return o


def da_lot(ten): return da(ten, ("#15120F", "#2A221C", "#40342A"), mon_=.55, ban=.30)          # toi gan bang son den: nhin tu sau luc ngoi, mat trong tam vai phai doc nhu bong toi


def huy_hieu(B, c, n, len_, r, ten):
    """Huy hieu noi ma vang (vong but ho + ba nhat gio xoay, cung dau voi khien va bao tay) dap tren mat B tai c."""
    n = don(n); y = don(len_ - n * (len_ @ n)); x = np.cross(y, n); q, g = np.meshgrid(np.linspace(.0, 1.12, 130) * r, np.linspace(0, 2 * PI, 420), indexing="ij"); X, Y = q * np.cos(g), q * np.sin(g); d = np.full(X.shape, 9.)
    for k in range(3):
        t = np.linspace(0, 1, 50); rr = (.20 + .50 * t) * r; a = k * 2 * PI / 3 + 2.0 * t + .5; w = (.125 * (1 - t) ** .7 + .018) * r; d = np.minimum(d, (np.sqrt((X[..., None] - rr * np.cos(a)) ** 2 + (Y[..., None] - rr * np.sin(a)) ** 2) - w).min(-1))
    lech = np.abs((g - 1.0 + PI) % (2 * PI) - PI); ho = ss(.20, .40, lech); d = np.minimum(d, np.abs(q - .93 * r) - (.030 + .045 * (.5 + .5 * np.cos(g - 1.0 - PI))) * r * ho + .1 * r * (1 - ho)); mk = ss(.0004, -.0003, d); P0 = c + x * X[..., None] + y * Y[..., None]; Z = np.zeros(X.shape)
    for i in range(0, 130, 6):
        for j in range(0, 420, 15): h = B.ray_cast(Vector(P0[i, j] + n * .02), Vector(-n), .05); Z[i, j] = .02 - h[3] if h[0] is not None else 0.
    ii, jj = np.arange(0, 130, 6), np.arange(0, 420, 15); Zs = Z[np.ix_(ii, jj)]; Zs = np.stack([np.interp(np.arange(130), ii, Zs[:, j]) for j in range(len(jj))], 1); Z = np.stack([np.interp(np.arange(420), jj, Zs[i], period=420) for i in range(130)]); P = P0 + n * (Z - .0006 + mk * (.0015 + .0003 * np.minimum(-d, .0012) / .0012))[..., None]; o = vo(ten, P, None, nap=False); N_o = normals(o)
    if (N_o @ n).mean() < 0: o.data.flip_normals()
    mon(o, nho=2., to=5., khe=.7); o.data.materials.append(chung(vang, 1.1)); return o


COT = int(round((RONG * .965 - .012) / .040))          # so cot day xau
def tam(ben, ten, seed):
    t = np.linspace(0, 1, 13); s = t if ben == 1 else t[::-1]; y = np.linspace(0, CAO, 15); X = mat(s[None], y[:, None], 0., ben); lat = (lambda f: f) if ben == 1 else (lambda f: lambda s: f(1 - np.asarray(s, float)))          # cot chay trai -> phai khi nhin tu ngoai
    hi, lo = tam_la(ten, X, LA, buoc=.040, rong_chi=.0095, doi=1, len_chi=float(arg("lc", .020)), chop=CHOP, dinh_chop=False, cat_tren=lat(KHOET), cat_duoi=lat(KHUYET[ben]), vien="lrtd", mep_la=False, mau_son=SON, mau_la={-1: XANH}, mau_chi="#2E4B66", mau_chi_sang="#5B86A3", lot=None, mon_=.60, seed=seed, o_luoi=float(arg("o", .0010)), tam_giac=int(arg("tg", 3200)), mat_sau=.55)
    M = LM._Mat(X); lam_cu(ten, hi, ben, M); hi.append(lot_da(ten, M, ben)); la = [o for o in hi if "_la_" in o.name]; bv = [bvh_cua(o) for o in hi]
    def len_mat(s_, y_):          # diem tren mat ngoai that cua ban cao
        p, n = mat(s_, y_, 0., ben), phap(s_, y_, ben); d = [h[3] for h in (B.ray_cast(Vector(p + n * .03), Vector(-n), .05) for B in bv) if h[0] is not None]; return p + n * (.03 - min(d) if d else .002), n
    c, n = len_mat(.5, CHOP * .50); hi.append(huy_hieu(bvh_cua(next(o for o in la if XANH.strip("#") in o.name)), c - n * .0, n, -D_ * (ben, 1, 1), .0145, ten + "_huy")); hi[-1].data.materials.clear(); hi[-1].data.materials.append(chung(thiec, .55))
    s2 = np.array([.235, .765]); q = [len_mat(a, .028) for a in s2]; hi.append(dinh_tan(ten + "_khuyen", np.array([x for x, _ in q]), np.array([x for _, x in q]), .0042, .7, mat=chung(thiec, .8)))          # dinh giu hai soi day buoc vai
    if ben == -1:          # no goc truoc duoi da dut: con dinh va hai mau day cut xo dau
        C_ = (.13, CAO - .055); p, n = len_mat(*C_); hi.append(dinh_tan(ten + "_dinhno", p[None], n, .0052, .7, mat=chung(thiec, .8))); x = nm(np.cross(D_ * (ben, 1, 1), n))
        for i, (a, l) in enumerate(((.35, .017), (-.55, .011))): h = D_ * (ben, 1, 1) * math.cos(a) + x * math.sin(a); C = np.array([p + n * .0012 + h * l * u + x * .0012 * math.sin(u * 5) + n * (.0006 * u) for u in np.linspace(0, 1, 12)]); hi.append(soi_ben(ten + "_cut%d" % i, C, np.linspace(.0020, .0027, 12), 3, mat=chung(day_lua_, "#7A705C"), up=n, seed=i))
    gan_tam(lo, ben); bao("tam %s: cao %.0fk, thap %d" % (ten, sum(tris(o) for o in hi) / 1000, tris(lo))); return hi, lo, len_mat


def bvh_cua(o): o.data.calc_loop_triangles(); T = np.empty(len(o.data.loop_triangles) * 3, np.int32); o.data.loop_triangles.foreach_get("vertices", T); return BVHTree.FromPolygons(verts(o).tolist(), T.reshape(-1, 3).tolist())


def mat_vai():
    """BVH mat do that tren vai trai o the goc (ao tay, giap) de day nam sat vai."""
    V_, T_, n = [], [], 0
    for b in ("tay", "giap"):
        for o in load_part(b): o.data.calc_loop_triangles(); V_.append(verts(o)); T_.append(np.array([q.vertices[:] for q in o.data.loop_triangles]) + n); n += len(V_[-1]); bpy.data.objects.remove(o)
    return BVHTree.FromPolygons(np.concatenate(V_).tolist(), np.concatenate(T_).tolist())


R_DAY = .0017          # ban kinh day buoc vai
def phu_kien(lo, len_mat):
    """No day va day buoc cua ben TRAI -> [(thap, cao, ti le)]."""
    R = []; len_ = -D_; MV = mat_vai()
    for i, ((s, y), k) in enumerate(zip(NO_CHO, (dict(treo=.016, co=.022, duoi=.008, tua=.028), dict(treo=.022, co=.023, duoi=.008, tua=.029), dict(treo=.024, co=.024, duoi=.008, tua=.030)))):
        p, n = len_mat(s, y); w = 0 if i == 0 else 1; hi, l = nut_hoa("No%d" % i, p + n * (.0012 if w else .0026), n, len_, r=.0021, doan=8, mau=NO_MAU, seed=3 + i, **k); hi.append(dinh_tan("No%d_dinh" % i, p[None], n, .0052, .7, mat=chung(thiec, .8)))
        danh_dau(l, i, 0.); gan_phu(l, 1); R.append((l, hi, .80))
    def ha(p, n_):          # mat vai tai p theo huong n_: (khoang tu mat toi p, phap tuyen)
        h = MV.ray_cast(Vector(p + n_ * .05), Vector(-n_), .12); return (h[3] - .05, np.array(h[1])) if h[0] is not None else (None, n_)
    for i, (s, xa, ya) in enumerate(((.235, .104, -.010), (.765, .104, .072))):          # hai soi day tu quai vai
        e, n = len_mat(s, .028); mep_, n2 = mat(s, float(KHOET(s)), .0060), phap(s, .01); g = mep_ - D_ * .0060 - n2 * .0050; A = np.array(MV.ray_cast(Vector((xa, ya, 1.75)), Vector((0, 0, -1)), .5)[0]); u = np.linspace(0, 1, 60)[:, None]; C = A * (1 - u) + g * u; up_ = nm(V(.25, 0, 1.) * (1 - u) + nm(V(.5, 0, .85)) * u); cao_ = np.array([ha(p, q)[0] if ha(p, q)[0] is not None else 9. for p, q in zip(C, up_)])
        q = -cao_ + R_DAY * .85; q = np.where(np.abs(q) < .05, q, np.nan); ok = ~np.isnan(q); q = np.interp(np.arange(60), np.nonzero(ok)[0], q[ok]); dau = np.interp(u[:, 0], [0, .03], [-.0012, 0]); len_g = ss(.72, 1., u[:, 0])          # bam mat vai; gan tam thi roi mat vai len mep tam
        q0 = q.copy()
        for _ in range(60): q[1:-1] = .5 * q[1:-1] + .25 * (q[2:] + q[:-2]); q = np.maximum(q, q0)          # cang qua cho lom, khong chui vao cho loi
        C = C + up_ * ((q * (1 - len_g) + np.maximum(0, q) * len_g) + dau)[:, None] + V(0, .0035, 0) * (np.sin(PI * u * 1.6) * (1 if i else -1))          # hoi lech cho tu nhien
        C = np.concatenate([C, [mep_ + D_ * .004 + n2 * .0012, mep_ + D_ * .012 + n2 * .0003, e + n * .0010 - D_ * .003]]); C = deu(spline(C[np.r_[0:60:4, 59:len(C)]], 10), 160); m0 = 138
        for _ in range(900):          # cang soi day: het gay goc cho roi mat vai len mep tam, van khong chui vao vai
            C[1:m0] = .5 * C[1:m0] + .25 * (C[2:m0 + 1] + C[:m0 - 1])
            if _ % 30 == 29:
                for k_ in range(1, m0):
                    p_, n_, _f, d_ = MV.find_nearest(Vector(C[k_])); n_ = np.array(n_) * (1 if n_.z > -.2 else -1); h_ = float((C[k_] - np.array(p_)) @ n_)
                    if d_ < .03 and h_ < R_DAY * .8: C[k_] += n_ * (R_DAY * .8 - h_)
        C = deu(C, 160)
        di = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))]; jn = int(np.abs(di - .0200).argmin()); mt = chung(day_lua_, DAY_MAU); hi = [soi_ben("Day%d_high" % i, C, R_DAY, 3, mat=mt, up=V(0, 0, 1), seed=i)]; kn = np.linspace(0, 2 * PI * 2.2, 80); T = don(C[jn + 1] - C[jn - 1]); u1 = don(np.cross(T, (0, 0, 1))); v1 = np.cross(u1, T); hi.append(soi_ben("Day%d_nut" % i, C[jn] + T * np.linspace(-.0034, .0034, 80)[:, None] + (u1 * np.cos(kn)[:, None] + v1 * np.sin(kn)[:, None]) * .0026, .0014, 2, mat=mt, up=T))
        ja, jb = int(np.abs(di - .0155).argmin()), int(np.abs(di - .0245).argmin()); j = np.unique(np.r_[0, ja - 1, ja, jb, jb + 1, np.round(np.linspace(jb + 1, len(C) - 1, 11)).astype(int)]); Q = C[j]; N = nm(np.array([np.array(MV.find_nearest(Vector(p))[1]) for p in Q])); N[-3:] = n2; rx = np.full(len(Q), R_DAY * 1.10); rx[2:4] = .0033; l = _ong_det("Day%d" % i, Q, N, rx, rx * .95, 4); danh_dau(l, 10 + i, np.repeat(np.linspace(0, 1, len(Q)), 4)); gan_phu(l, 1); R.append((l, hi, .8)); bao("day", i, "dai %.0f mm, cach vai toi da %.1f mm" % (di[-1] * 1000, 1000 * max((MV.find_nearest(Vector(p))[3] for p in C[:int(len(C) * .7)])))); assert len(Q) == 15, len(Q)
    return R


def soi_phu(o):
    """Soi guong cac mon phu (thuoc tinh phu_ = 1) cua ben trai sang phai, dung chung anh; bo no goc truoc duoi (loai_ 1): ben phai da dut mat."""
    k = _doc(o, "phu_") > .5; q = mirror_x(o, "phu"); b = bmesh.new(); b.from_mesh(q.data); b.verts.ensure_lookup_table(); k &= np.abs(_doc(o, "loai_") - 1) > .5; bmesh.ops.delete(b, geom=[v for v in b.verts if not k[v.index]], context="VERTS"); b.to_mesh(q.data); b.free()
    i = np.nonzero(np.abs(_doc(q, "loai_") - 2) < .5)[0]; P = verts(q); P[i] += mat(*NO_CHO[2], 0., -1) - mat(*NO_CHO[2], 0., 1) * (-1, 1, 1); deform(q, lambda a, b: P)          # hai tam cong khac nhau o mep duoi: no theo tam phai
    gan_phu(q, -1)
    r = join([o, q], "SAM_sode"); return r


def ten_nhom(o): return [g.name for g in o.vertex_groups]


def kiem(o):
    """Khoang ho cua sode voi da than / dau, ong tay (parts/tay) va mu (parts/mu) o cac tu the. So am = cam vao."""
    bo = dict(sode=[o], tay=[x for x in load_part("tay")], mu=load_part("mu"), khan=load_part("khan"), giap=load_part("giap")); D = {}
    for k, L in bo.items():
        V_, W_, T_, n = [], [], [], 0
        for x in L: x.data.calc_loop_triangles(); t = np.array([q.vertices[:] for q in x.data.loop_triangles]); V_.append(verts(x)); tn = ten_nhom(x); W_.append((doc_trong_so(x, tn), tn)); T_.append(t + n); n += len(V_[-1])
        if V_: D[k] = (V_, W_, np.concatenate(T_))
    ph = _doc(o, "phu_") > .5
    for the in ("goc", "sam_dung", "sam_thu", "sam_ngoi", "gio_cao", "chay", "chien"):
        G = giai(THE[the]); dat = lambda P, W, tn: sum(W[:, j:j + 1] * ((P - GOC[n]) @ G[n][0].T + G[n][1]) for j, n in enumerate(tn) if W[:, j].max() > 0); X = {k: np.vstack([dat(v, *w) for v, w in zip(a, b)]) for k, (a, b, _) in D.items()}; X["da"] = dat(P_, ON._W, ON._TEN); dong = ""
        for k in ("da", "tay", "mu", "khan", "giap"):
            if k not in X: continue
            B = BVHTree.FromPolygons(X[k].tolist(), (ON._T if k == "da" else D[k][2]).tolist())
            for ben, s in (("trai", o_ben(o) > 0), ("phai", o_ben(o) < 0)):
                m = s & ~ph; E = D["sode"][2]; E = E[m[E].all(1)]; C = BVHTree.FromPolygons(X["sode"].tolist(), E.tolist()); cat = C.overlap(B); d = min(B.find_nearest(Vector(p))[3] for p in X["sode"][m][::2]); dong += " %s-%s %.0fmm%s" % (k, ben, 1000 * d, " CAT %d" % len(cat) if cat else "")
        print("  %-9s%s" % (the, dong), flush=True)
    for L in list(bo.values())[1:]: [bpy.data.objects.remove(x) for x in L]


def o_ben(o): a = o.data.attributes.get("ben_"); return _doc(o, "ben_")


# ================================================================== 2. lap, nuong
if XEM: KET = load_part("sode")
else:
    hl, ll, mt = tam(1, "Sode_l", 11); hr, lr, _ = tam(-1, "Sode_r", 47); PK = phu_kien(ll, mt); bao("phu kien: cao %.0fk, thap %d" % (sum(tris(x) for _, h, _ in PK for x in h) / 1000, sum(tris(l) for l, _, _ in PK)))
    print("TAM GIAC:", tris(ll) + tris(lr) + 2 * sum(tris(l) for l, _, _ in PK), "| ban cao %.0fk" % (sum(tris(x) for h in [hl, hr] + [h for _, h, _ in PK] for x in h) / 1000), flush=True); KET = []
    if "trongso" in AR:          # chi thay trong so trong parts/sode.blend, khong nuong
        L = [ll, lr] + [l for l, _, _ in PK]; M = [(x, 1) for x in L]
        for l, _, _ in PK: q = copy(l, l.name + "_p"); L.append(gan_phu(q, -1)); M.append((q, -1))
        tat = sorted({g.name for x in L for g in x.vertex_groups}); A = np.concatenate([doc_trong_so(x, tat) for x in L]); P = np.concatenate([verts(x) * (b, 1, 1) for x, b in M]); F = np.concatenate([np.full(len(x.data.vertices), x is not ll and x is not lr) for x in L]); k = KDTree(len(P)); [k.insert(p, i) for i, p in enumerate(P)]; k.balance(); o = load_part("sode")[0]; h = [k.find(p) for p in verts(o)]; print("  chep trong so: dinh lech xa nhat %.3f mm" % (1000 * max(x[2] for x in h))); o.vertex_groups.clear(); A = A[[x[1] for x in h]]; c = A.max(0) > 0; ghi_trong_so(o, [t for t, x in zip(tat, c) if x], A[:, c]); [bpy.data.objects.remove(x) for x in L + hl + hr + [x for _, h_, _ in PK for x in h_]]; o.name = o.data.name = "SAM_sode"; KET = [o]
        x = verts(o)[:, 0]; o.data.attributes.new("ben_", "FLOAT", "POINT").data.foreach_set("value", np.sign(x).astype(np.float32)); o.data.attributes.new("phu_", "FLOAT", "POINT").data.foreach_set("value", F[[i[1] for i in h]].astype(np.float32)); kiem(o); [o.data.attributes.remove(o.data.attributes[t]) for t in ("phu_", "ben_")]; finish("sode", [o], 9000)
    elif arg("luoi"):          # ban thap + toa do tren tam cho bo khop trong so (anh/sode3)
        L = [(ll, 1, 0), (lr, -1, 0)]
        for l, _, _ in PK: L.append((l, 1, 1)); q = mirror_x(l, l.name + "_p"); _doc(l, "loai_")[0] == 1 or L.append((gan_phu(q, -1), -1, 1))
        tat = sorted({g.name for x, _, _ in L for g in x.vertex_groups}); A = {k: [] for k in ("V", "T", "W", "s", "y", "ben", "loai", "doan")}; n = 0
        for x, b, f in L:
            m = len(x.data.vertices); x.data.calc_loop_triangles(); A["V"].append(verts(x)); A["T"].append(np.array([q.vertices[:] for q in x.data.loop_triangles]) + n); A["W"].append(doc_trong_so(x, tat)); s = _doc(x, "s_") if not f else np.zeros(m); A["s"].append(s if f or b == 1 else 1 - s); A["y"].append(_doc(x, "t_") if not f else np.zeros(m)); A["ben"].append(np.full(m, b)); A["loai"].append(_doc(x, "loai_").round() if f else np.full(m, -1.)); A["doan"].append(_doc(x, "doan_") if f else np.zeros(m)); n += m
        np.savez_compressed(arg("luoi"), ten=np.array(tat), **{k: np.concatenate(v) for k, v in A.items()}); print("ghi", arg("luoi"), n, "dinh"); sys.exit(0) if not CHUP else None
    elif CAO_:
        for l in [ll, lr] + [l for l, _, _ in PK]: l.hide_render = True
    else:
        o = nuong_bo("sode_thu" if THU else "sode", [(ll, hl), (lr, hr)] + PK, CO, cage=.006, khu_rang=1 if CO < 2048 else 2, ao=int(arg("ao", 24)))
        for x in hl + hr + [x for _, h, _ in PK for x in h]: bpy.data.objects.remove(x)
        o = soi_phu(o); KET = [o]; x = verts(o)[:, 0]; o.data.attributes.new("ben_", "FLOAT", "POINT").data.foreach_set("value", np.sign(x).astype(np.float32))
        if "kiem" in AR or not THU: kiem(o)
        if arg("tam"): bpy.data.libraries.write(arg("tam"), {o}); print("luu thu", arg("tam"), flush=True)          # ban thu (512) de chup voi phim_ts.py, khong dung toi parts/
        if not THU: [o.data.attributes.remove(o.data.attributes[t]) for t in ("phu_", "ben_", "t_", "s_", "la_", "loai_", "doan_") if t in o.data.attributes]; finish("sode", [o], 9000)
bao("dung xong"); bpy.context.view_layer.update()


# ================================================================== 3. chup
CAN = dict(ngoai=dict(center=(.31, .02, 1.37), width=.42, dir=(1, -.1, .55)), truoc=dict(center=(.27, .0, 1.37), width=.42, dir=(.45, -1, .2)), sau=dict(center=(.27, .03, 1.37), width=.42, dir=(.55, 1, .3)), goc_=dict(center=(.37, -.09, 1.27), width=.18, dir=(.7, -1, .2)), tren_=dict(center=(.24, .03, 1.46), width=.20, dir=(.7, -.25, 1)), no=dict(center=(.27, .13, 1.44), width=.16, dir=(.5, 1, .5)), phai=dict(center=(-.31, .02, 1.37), width=.42, dir=(-1, -.1, .55)), trong=dict(center=(.30, .02, 1.36), width=.36, dir=(-.3, -1, -.6)),
           dv1=dict(center=(.13, -.03, 1.50), width=.26, dir=(.5, -1, .6)), dv2=dict(center=(.13, .03, 1.50), width=.26, dir=(.5, 1, .7)), dv3=dict(center=(.13, 0, 1.50), width=.26, dir=(0, -.15, 1)),
           tq=dict(center=(0, 0, 1.25), width=1.3, dir=(-.62, -1, .16)), tq2=dict(center=(0, 0, 1.25), width=1.3, dir=(.7, -1, .16)), rq=dict(center=(0, 0, 1.25), width=1.3, dir=(.6, 1, .25)), rq2=dict(center=(0, 0, 1.25), width=1.3, dir=(-.6, 1, .25)), f=dict(center=(0, 0, 1.25), width=1.3, dir=(0, -1, .1)), vai_r=dict(center=(-.25, .02, 1.42), width=.55, dir=(-.5, -1, .35), theo="clavicle_r"), vai_r2=dict(center=(-.25, .02, 1.42), width=.60, dir=(-.5, 1, .45), theo="clavicle_r"), vai_l=dict(center=(.25, .02, 1.42), width=.55, dir=(.5, -1, .35), theo="clavicle_l"), vai_l2=dict(center=(.25, .02, 1.42), width=.60, dir=(.6, 1, .45), theo="clavicle_l"))
if CHUP and "nguoi" in AR: nguoi()
if CHUP and arg("bo"): [load_part(b) for b in arg("bo").split(",")]
for c in CHUP: ten, the = (c.split("@") + ["goc"])[:2]; shoot("sode_%s_%s%s" % (ten.strip("_"), the, "_n" if CAO_ else ""), "front", px=int(arg("px", 900)), the=the, compare=False, **CAN[ten])
bao("XONG HET")
