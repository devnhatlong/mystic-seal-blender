"""So do, bo xuong va tu the cua nhan vat Hoang Hiep (The Vagrant Knight). Don vi met, mat dat z = 0, mat nhin ve -Y, tay TRAI cua nhan vat o +X.
Bo xuong = nguyen bo xuong Manny cua Unreal (xuong_manny.json, cung ten, cung truc) + xuong them cho ao choang, vat ao, kiem, khien, vo kiem...
Moi bo phan DUNG O THE GOC (hai tay dang chu A nhu Manny). THE["mau"] = the dung trong anh thiet ke (front/side/rear), THE["chien"] = the chien dau. Rieng tay cam kiem dat theo cach cam that (long ban tay ap vao dui, luoi cheo xuong truoc), khong theo tranh."""
import json, os, math
import numpy as np
V = lambda *a: np.array(a, float)
mx = lambda p: np.array([-p[0], p[1], p[2]], float)
MANNY = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "xuong_manny.json")))
GOC = {b["ten"]: V(*b["goc"]) for b in MANNY}           # goc khop cua moi xuong o the goc
CHA = {b["ten"]: b["cha"] for b in MANNY}
def don(v): v = np.asarray(v, float); return v / math.hypot(*v.tolist())


def cheo(a, b):
    """Tich co huong cua hai vecto 3 chieu (nhanh hon np.cross nhieu lan)."""
    (x, y, z), (u, v, w) = (q.tolist() if isinstance(q, np.ndarray) else q for q in (a, b)); return np.array((y * w - z * v, z * u - x * w, x * v - y * u))

# ================================================================== so do cac mon (the goc), do tu anh thiet ke 200 px / m
MU = dict(dinh=1.862, rong=.208, day_cam=1.560, mep_tren=1.690, mep_duoi=1.610, tam=V(0, -.012, 1.715), ban_le=V(.104, -.004, 1.690))     # mu tru: dinh, be ngang, lo mat tu mep_duoi toi mep_tren
NGUC = dict(co=1.445, day=1.022, rong=.375, truoc=-.185, sau=.165)       # giap nguc: vien co, mep duoi giua bung, be ngang, mat truoc, mat sau
DAY = dict(z=1.095, rx=.196, ry=.172)                                     # day thung quanh eo
VAT = dict(tren=1.04, duoi=.545, r_tren=(.195, .168), r_duoi=(.292, .245)) # vat ao chan bong: hai ban kinh (x, y)
CHAN = dict(goi=.495, ong_tren=.375, ong_duoi=.115)                       # giap goi, ong giap cang chan
DAI_KIEM = dict(can=.205, luoi=.82, chan_kiem=.215, ban=.050)             # kiem: can tu nuom toi chan kiem, luoi, be ngang chan kiem, ban luoi

# ================================================================== xuong them: (ten, cha, dau, cuoi)
CAPE = {k: [V(*p) for p in q] for k, q in dict(        # ao choang dai, 5 day x 4 dot, a = mep trai (+X) ... e = mep phai
    a=((.180, .118, 1.475), (.215, .180, 1.20), (.290, .215, .90), (.360, .270, .60), (.420, .330, .28)),
    b=((.095, .132, 1.480), (.112, .204, 1.21), (.150, .262, .91), (.190, .340, .60), (.215, .420, .26)),
    c=((.000, .138, 1.482), (.000, .212, 1.21), (.000, .280, .91), (.000, .368, .60), (.000, .455, .26)),
    d=((-.095, .132, 1.480), (-.112, .204, 1.21), (-.150, .262, .91), (-.190, .340, .60), (-.215, .420, .26)),
    e=((-.180, .118, 1.475), (-.215, .180, 1.20), (-.290, .215, .90), (-.360, .270, .60), (-.400, .330, .24))).items()}
SKIRT = {k: [V(*p) for p in q] for k, q in dict(       # vat ao: truoc / hong / sau, trai va phai
    f_l=((.090, -.165, 1.02), (.125, -.205, .79), (.150, -.235, .55)), s_l=((.192, -.005, 1.02), (.245, .000, .79), (.288, .000, .55)), b_l=((.095, .150, 1.02), (.125, .195, .79), (.150, .235, .55)),
    f_r=((-.090, -.165, 1.02), (-.125, -.205, .79), (-.150, -.235, .55)), s_r=((-.192, -.005, 1.02), (-.245, .000, .79), (-.288, .000, .55)), b_r=((-.095, .150, 1.02), (-.125, .195, .79), (-.150, .235, .55))).items()}
ROPE = [V(-.106, -.192, 1.085), V(-.110, -.212, .975), V(-.112, -.226, .860)]      # hai dau day thung buong truoc bung
SCARF = [V(-.140, -.150, 1.420), V(-.150, -.190, 1.330), V(-.152, -.205, 1.235)]   # duoi khan xanh truoc nguc phai
VO_KIEM = (V(.205, -.030, 1.035), V(.430, .210, .310))                              # vo kiem ben hong trai: mieng, mui
VO_DAI = (V(.172, -.135, 1.075), V(0.365, 0.503, 0.384))                          # vo kiem dai cua bo TN_ (samurai): mieng, mui; hai ban lan ne TN_ tinh vo kiem theo so nay de khong cam xuong dat
TUI = V(-.150, .185, 1.000)                                                          # tui da sau hong phai


def khung3(d, n):
    """Khung truc giao: cot 0 = d, cot 1 = n (bo phan song song d)."""
    d = don(d); n = np.asarray(n, float); n = don(n - d * (n @ d)); return np.stack([d, n, cheo(d, n)], 1)


def xoay(truc, do):
    a = math.radians(do); x, y, z = don(truc).tolist(); n, c = math.sin(a), math.cos(a); k = 1 - c
    return np.array(((c + x * x * k, x * y * k - z * n, x * z * k + y * n), (y * x * k + z * n, c + y * y * k, y * z * k - x * n), (z * x * k - y * n, z * y * k + x * n, c + z * z * k)))


def goc3(x=0, y=0, z=0):
    """Xoay quanh X, roi Y, roi Z (do)."""
    a, b, c = math.radians(x), math.radians(y), math.radians(z); p, q, r, t, u, v = math.cos(a), math.sin(a), math.cos(b), math.sin(b), math.cos(c), math.sin(c)
    return np.array(((r * u, q * t * u - p * v, p * t * u + q * v), (r * v, q * t * v + p * u, p * t * v - q * u), (-t, q * r, p * r)))


NGON = ("index", "middle", "ring", "pinky")
def _tay(s):
    """Long ban tay o the goc: phia long tay q, huong ban tay h, truc ngang ban tay (ut -> tro) t, tam cho nam can c."""
    a, i, p, m = (GOC[k + s] for k in ("hand_", "index_01_", "pinky_01_", "middle_01_")); q = don(cheo(i - a, p - a)) * (-1 if s == "l" else 1); h = don(m - a); t = don(i - p); t = don(t - q * (t @ q))
    return dict(q=q, h=h, t=t, c=.30 * a + .70 * np.mean([GOC[n + "_01_" + s] for n in NGON], 0) + q * .036)
TAY = {s: _tay(s) for s in "lr"}

# kiem nam trong tay phai, kieu bat tay: can ap long ban tay, cheo tu goc ngon tro xuong go ban tay ben ut. NAM_KIEM giai bang toi uu tren luoi gang that sao cho long ban tay va ca nam ngon deu cham can (lun 1-2 mm nhu da bi ep):
# doi = tam nam lech khoi TAY["c"] theo (h, t, q) mm; cheo, nghieng = goc truc can (do); moi ngon = (gap khop 1, 2, 3, xoe); thumb = (goc3 cua khop goc, gap khop 2, 3); khum = xuong ban tay ut / ap ut khum lai
NAM_KIEM = dict(doi=(4.4, 8.3, -6.5), cheo=18.1, nghieng=7.3, index=(52.1, 85.6, 39.6, 2.0), middle=(71.6, 68.9, 38.3, 2.5), ring=(76.0, 45.7, 50.8, -1.0), pinky=(82.8, 37.1, 25.3, -6.4), thumb=(0.6, 24.1, 33.3, 11.5, 59.5), khum=-0.0)
_r = TAY["r"]; _a = don(_r["t"] * math.cos(math.radians(NAM_KIEM["cheo"])) + _r["h"] * math.sin(math.radians(NAM_KIEM["cheo"]))); _a = xoay(cheo(_a, _r["q"]), NAM_KIEM["nghieng"]) @ _a; _c = _r["c"] + np.stack([_r["h"], _r["t"], _r["q"]], 1) @ (np.array(NAM_KIEM["doi"]) / 1000)
KIEM = dict(huong=_a, tam=_c, nuom=_c - _a * .125, chan_kiem=_c + _a * .080, mui=_c + _a * (.080 + DAI_KIEM["luoi"]), mat=None)   # mat (tinh ben duoi): phap tuyen mat phang luoi kiem; chan kiem nam doc truc cheo(huong, mat)


# khien co TAY CAM O GIUA (khien tron cua bo TN_): mot thanh ngang sau lung khien, ban tay trai nam y nhu tay phai nam chuoi kiem (soi guong). T["khien_giua"] = True thi giai() dung cho nay thay cho quai lech tam cua khien mui nhon.
# tam = giua tay cam trong long ban tay, huong = truc tay cam (ut -> tro), cao = tu dinh vom mat truoc khien toi truc tay cam (m), mu = mat khien duoc lech khoi mu ban tay bao nhieu do (ngoai khoang nay cang tay hay dot ngon cham van), co = co tay be toi da (do) cho tay cam nam ngang voi mat khien
def _guong_nam(n): return {k: v if k == "khum" else tuple(round(float(x) * d, 3) for x, d in zip(v, (1, -1, -1, 1, 1) if k == "thumb" else (1, 1, 1, -1))) for k, v in n.items()}
_g = V(-1, 1, 1); QUAI = dict(huong=KIEM["huong"] * _g, tam=KIEM["tam"] * _g, cao=.074, mu=(24., 104.), co=28.,
    nam=_guong_nam(dict(index=(24.1, 75.0, 34.9, 2.0), middle=(53.9, 56.5, 37.7, 2.5), ring=(72.6, 41.0, 49.9, -1.0), pinky=(83.5, 32.6, 30.8, -6.4), thumb=(2.4, 30.6, 27.7, 10.7, 59.5), khum=0.)))
def _co_khien(R, n):
    """Be co tay trai cho tay cam vuong goc voi phap tuyen khien n (nhieu nhat QUAI["co"] do)."""
    a = R @ QUAI["huong"]; k = cheo(a, n); l = np.linalg.norm(k)
    if l < 1e-3: return R
    x = math.degrees(math.atan2(l, a @ n)) - 90; return xoay(k, QUAI["co"] * math.tanh(x / QUAI["co"]) * min(1., l / .35)) @ R
def _mat_khien(R, n):
    """Huong tam khien khi nam o giua: tay cam nam doc truc ngang cua khien, mat khien quay quanh tay cam cho gan n nhat trong khoang QUAI["mu"]."""
    a = R @ QUAI["huong"]; m = don(R @ -TAY["l"]["q"] - a * (a @ R @ -TAY["l"]["q"])); d = cheo(a, m); d = d if d @ (R @ TAY["l"]["h"]) > 0 else -d; x = math.degrees(math.atan2(n @ d, n @ m)); x = x + 360 if x < -116 else x; lo, hi = QUAI["mu"]; e = 12.
    x = lo + e * math.exp((x - lo - e) / e) if x < lo + e else hi - e * math.exp((hi - e - x) / e) if x > hi - e else x; x = math.radians(x); n = m * math.cos(x) + d * math.sin(x); return khung3(cheo(n, -a), n) @ khung3(KHIEN["u"], KHIEN["n"]).T


# ================================================================== tu the
IK = dict(ik_foot_l="foot_l", ik_foot_r="foot_r", ik_hand_gun="hand_r", ik_hand_r="hand_r", ik_hand_l="hand_l")          # xuong phu cua Unreal phai di theo ban chan, ban tay: bo chinh ban chan trong game doc cac xuong nay
def hai_doan(a, c, l1, l2, huong):
    d = c - a; L = min(np.linalg.norm(d), (l1 + l2) * .9995); d = don(d); x = (l1 * l1 - l2 * l2 + L * L) / (2 * L); n = np.asarray(huong, float); n = don(n - d * (n @ d)); return a + d * x + n * math.sqrt(max(l1 * l1 - x * x, 0)), a + d * L


XOAN_VAI = (22., 1.45)         # giap vai phai: canh tay tren tu xoay quanh truc no qua bao nhieu do thi giap bat dau tra lai, va tra lai may phan (so sau lon hon thi giap nam len mat truoc nhieu hon)
def xoan_vai(Rc, Ru):
    """Vung kiem len cao, canh tay tren xoay quanh truc cua no toi 130 do; giap vai treo o vai nen chi xoay theo mot phan. Tra ve R cua xuong xoan upperarm_twist_01_r (giap vai va tay ao duoi giap an theo xuong nay)."""
    a = don(GOC["lowerarm_r"] - GOC["upperarm_r"]); Q = Rc.T @ Ru; x = math.degrees(2 * math.atan2(np.array([Q[2, 1] - Q[1, 2], Q[0, 2] - Q[2, 0], Q[1, 0] - Q[0, 1]]) @ a, 1 + np.trace(Q))); u = math.copysign(max(0., abs(x) - XOAN_VAI[0]) * XOAN_VAI[1], x)
    return Ru @ xoay(a, -u) if u else Ru.copy()


# ------------------------------------------------------------------ tay khong: goc khop nhu nguoi that
def _tk(s):
    """Truc cang tay a, goc (do) dua long ban tay o the goc ve ngua ban tay 0 (ngon cai huong len khi khuyu gap 90 do), dau cua chieu up."""
    u, f = don(GOC["lowerarm_" + s] - GOC["upperarm_" + s]), don(GOC["hand_" + s] - GOC["lowerarm_" + s]); n = don(cheo(u, f)) * (1 if s == "l" else -1); q = TAY[s]["q"]; q = don(q - f * (q @ f)); return dict(a=f, g0=math.degrees(math.atan2(cheo(q, n) @ f, q @ n)), dau=1 if s == "l" else -1)
TK = {s: _tk(s) for s in "lr"}
van_cang = lambda v: max(-40., min(40., .5 * v))          # phan van ma cang tay giap chiu (do), con lai o co tay


def ban_tay_khong(s, v, cang=0.):
    """v = (van: + up / - ngua, 0 = ngon cai len; gap: + gap ve long ban tay / - ngua ra mu; nghieng: + ve phia ngon cai) do -> R ban tay so voi cang tay; cang = phan van cang tay da chiu."""
    k, t = TK[s], TAY[s]; R0 = xoay(k["a"], k["g0"] + k["dau"] * (v[0] - cang)); h = k["a"]; q = don(t["q"] - h * (t["q"] @ h)); M = khung3(h, q) @ khung3(t["h"], t["q"]).T          # M: duoi thang ban tay theo cang tay
    return R0 @ xoay(cheo(h, q), v[1]) @ xoay(cheo(h, don(t["t"] - h * (t["t"] @ h))), v[2]) @ M


LU, LF = np.linalg.norm(GOC["lowerarm_r"] - GOC["upperarm_r"]), np.linalg.norm(GOC["hand_r"] - GOC["lowerarm_r"])
def canh_fk(s, v):
    """v = (dua: + ra truoc / - ra sau; dang: + ra xa nguoi; xoay: + cang tay vao trong; khuyu: 0 = duoi thang) do, theo truc nguc -> (co tay tinh tu khop vai, huong khuyu, huong canh tay tren)."""
    k = 1 if s == "l" else -1; R = goc3(x=-v[0]) @ goc3(y=-k * v[1]) @ goc3(z=-k * v[2]); b = math.radians(v[3]); u = R @ V(0, 0, -1); return u * LU + R @ V(0, -math.sin(b), -math.cos(b)) * LF, R @ V(0, 1, 0), u


def vai_len(s, d):
    """Xuong don nhac theo canh tay: d = huong canh tay (truc nguc) -> (0, y, z) do cong them cho clavicle_s. Tay buong thi 0, gio ngang vai ~ 11, qua dau ~ 26; voi ra truoc thi vai dua toi."""
    k = 1 if s == "l" else -1; d = don(d); g = math.degrees(math.acos(max(-1, min(1, -d[2])))); e = max(0., g - 30) ** 1.15 * .10; r = math.hypot(d[0], d[1]); m = max(0., -d[1]) * r * 11 - max(0., d[1]) * r * 9; return (0., -k * min(28., e), -k * m)


# ban tay khong: moi ngon (gap khop 1, 2, 3, xoe) do; nam = 0 xoe thang, .35 buong long, 1 nam dam
NGON_TK = [(-1., dict(index=(-21, -12, -7, 5), middle=(-29, -17, -8, 0), ring=(-27, -16, -8, -5), pinky=(-14, -18, -8, -11), thumb=(4, 0, -6, -6, -8), khum=-1.)),          # -1: duoi thang, ap phang len san hay canh cua (bo xuong Manny luc nghi da cong ngon san khoang 45 do)
           (0., dict(index=(4, 6, 4, 4), middle=(4, 7, 4, 0), ring=(6, 8, 5, -4), pinky=(8, 9, 6, -9), thumb=(0, 0, 0, 2, 4), khum=0.)),
           (.35, dict(index=(16, 24, 14, 1), middle=(23, 30, 18, 0), ring=(28, 34, 20, -2), pinky=(31, 34, 21, -5), thumb=(-4, 2, 6, 12, 14), khum=3.)),
           (.7, dict(index=(48, 62, 34, 0), middle=(54, 66, 36, 0), ring=(58, 66, 36, -1), pinky=(62, 62, 36, -3), thumb=(-12, 6, 14, 26, 30), khum=5.)),
           (1., dict(index=(80, 98, 58, 0), middle=(84, 98, 58, 0), ring=(86, 96, 58, 0), pinky=(86, 92, 56, -2), thumb=(-20, 10, 22, 38, 52), khum=6.))]
# nam dam CHUAN cua nguoi mac dinh: giai tren luoi ban tay that, dau ngon cham long ban tay, bon ngon sat nhau, ngon cai gap ngang om ngoai ngon tro va ngon giua. Goi bang ngon = 10 (buong long) .. 11 (nam kin); so thu 4, 5 = khep dau ngon, khep dot giua; ngon cai so thu 6 = xoay bung ngon vao
NAM_DAM = dict(index=(64, 86.1, 64.6, -7.7, -9.7), middle=(59.9, 83.2, 71.3, 0.4, -2.5), ring=(62.6, 85.2, 66, 12.3, 4.3), pinky=(77.3, 81.2, 63.9, 20.7, 9.3), thumb=(23.6, 30.4, 35.6, 32.8, 50.9, -32.2), khum=9)
def ngon_tk(s, x):
    """x: -1 .. 1 theo NGON_TK (bo TayKhong_ cu); 10 .. 11 = tu buong long toi nam dam chuan NAM_DAM (bo TN_); 9 .. 10 = tu xoe ban tay (sap chup lay vat) toi buong long."""
    x = float(x)
    if x >= 9: X, L = ({k: v if k == "khum" else (*v, 0.) for k, v in NGON_TK[i][1].items()} for i in (1, 2)); A, B, u = (X, L, x - 9) if x < 10 else (L, NAM_DAM, min(1., x - 10))
    else: x = max(-1., min(1., x)); i = max(1, next(i for i, k in enumerate(NGON_TK) if k[0] >= x)); (a, A), (b, B) = NGON_TK[i - 1], NGON_TK[i]; u = (x - a) / (b - a)
    r = {k: np.array(A[k], float) * (1 - u) + np.array(B[k], float) * u for k in A}; r["khum"] = float(r["khum"])
    if s == "l": r["thumb"] = r["thumb"] * (1, -1, -1, 1, 1, -1)[:len(r["thumb"])]; r.update({k: r[k] * (1, 1, 1, -1, -1)[:len(r[k])] for k in NGON})
    return r


def pha_nam(A, B, w):
    """Tron hai bo goc ngon tay (dict nhu NAM_KIEM), w = 0..1 phan cua B."""
    r = {}
    for k in B:
        if k == "khum": r[k] = float(A[k]) * (1 - w) + float(B[k]) * w; continue
        if k not in NGON and k != "thumb": continue
        a, b = np.array(A[k], float), np.array(B[k], float); n = max(len(a), len(b)); r[k] = np.pad(a, (0, n - len(a))) * (1 - w) + np.pad(b, (0, n - len(b))) * w
    return r


NAM_GIAO = dict(index=(33.1, 58.7, 44.5, 2.0), middle=(52.4, 48.4, 38.2, 2.5), ring=(69.8, 31.9, 51.2, -1.0), pinky=(78.7, 26.5, 30.2, -6.4), thumb=(6.2, 25.4, 29.1, 12.4, 59.7), khum=0.)          # om vua can tron ban kinh 15,5 mm: moi dot ngon cham can (lun 1 mm), giai tren luoi nguoi mac dinh
NAM_GIAO = dict(r=NAM_GIAO, l={k: v if k == "khum" else tuple(x * y for x, y in zip(v, (1, -1, -1, 1, 1) if k == "thumb" else (1, 1, 1, -1))) for k, v in NAM_GIAO.items()})
GIAO = dict(dai=2.30, tam=1.05, luoi=.33, day=.005)          # giao dai (m): ca cay, diem can bang tinh tu chuoi (mo hinh dat diem nay vao long ban tay phai), luoi thep

NAM_KATANA = dict(index=(26.5, 71.2, 45.6, 2), middle=(58.3, 54.4, 39.1, 2.5), ring=(80.6, 30.5, 50.9, -1), pinky=(95, 17.2, 25.9, -6.4), thumb=(6, 60.4, 15.4, 3.1, 57.2), khum=0.)          # om can katana bau duc 30 x 24 mm nam cheo 30 do trong long ban tay, du nam ngon ke ca ngon ut
NAM_KATANA = dict(r=NAM_KATANA, l={k: v if k == "khum" else tuple(x * y for x, y in zip(v, (1, -1, -1, 1, 1) if k == "thumb" else (1, 1, 1, -1))) for k, v in NAM_KATANA.items()})
KATANA2 = dict(huong=V(0.19613, -0.96972, -0.14553), canh=V(-0.76753, -0.05945, -0.63825), tam=V(-0.48591, -0.19501, 0.98622), trai=-.140)          # katana cam HAI TAY, trong he cua ban tay phai o the goc: truc can (chuoi -> mui), huong canh luoi, tam can trong long ban tay; trai = long ban tay trai nam phia chuoi, cach long ban tay phai (m)


def giai(T):
    """T = tham so tu the -> {xuong: (R 3x3 the gioi, vi tri khop)}. T: hong=(dx, dy, dz), xoay={xuong: goc3(...) cong them so voi cha}, co_tay={s: diem}, khuyu={s: huong khuyu}, co_chan={s: diem}, goi={s: huong goi},
    ban_chan={s: R}, luoi=huong mui kiem, tay={s: R them vao ban tay}, nam={s: (dot 1, dot 2, dot 3, ngon cai)} do, hoac dict nhu NAM_KIEM."""
    R, P, X = {}, {}, T.get("xoay", {}); giua = T.get("khien_giua") and "khien" in T
    if giua: X = {k: v for k, v in X.items() if k != "thumb_01_l"}; T = {**T, "nam": {**T.get("nam", {}), "l": QUAI["nam"]}}
    for b in THU_TU:
        p = CHA[b]; s = b[-1]
        if p is None: R[b], P[b] = np.eye(3), GOC[b].copy()
        else: P[b] = P[p] + R[p] @ (GOC[b] - GOC[p]); R[b] = R[p].copy()
        if b == "pelvis": P[b] = P[b] + V(*T.get("hong", (0, 0, 0)))
        if b in X: R[b] = R[b] @ X[b]
        if b[:-2] == "upperarm" and s in T.get("co_tay", {}):
            a0, b0, c0 = (GOC[k + s] for k in ("upperarm_", "lowerarm_", "hand_")); e, w = hai_doan(P[b], V(*T["co_tay"][s]), np.linalg.norm(b0 - a0), np.linalg.norm(c0 - b0), T["khuyu"][s]); n0, n = cheo(b0 - a0, c0 - b0), cheo(e - P[b], w - e)
            R[b] = khung3(e - P[b], n) @ khung3(b0 - a0, n0).T; R["_lo" + s] = khung3(w - e, n) @ khung3(c0 - b0, n0).T
        if b == "upperarm_twist_01_r": R[b] = xoan_vai(R["clavicle_r"], R["upperarm_r"])
        if b[:-2] == "lowerarm" and "_lo" + s in R and s in T.get("ban", {}): R[b] = R.pop("_lo" + s) @ xoay(TK[s]["a"], TK[s]["dau"] * van_cang(T["ban"][s][0])); R[b] = xoay(R[b] @ don(GOC["hand_r"] - GOC["lowerarm_r"]), T["cuon_r"]) @ R[b] if s == "r" and T.get("cuon_r") else R[b]        # tay khong: cang tay van mot phan theo ban tay
        if b[:-2] == "lowerarm" and "_lo" + s in R:
            R[b] = R.pop("_lo" + s); m = T.get("khien")
            if s == "r" and T.get("cuon_r"): R[b] = xoay(R[b] @ don(GOC["hand_r"] - GOC[b]), T["cuon_r"]) @ R[b]        # cang tay phai van theo ban tay cam kiem
            if s == "l" and "cuon" in T: R[b] = xoay(R[b] @ don(GOC["hand_l"] - GOC[b]), T["cuon"]) @ R[b]        # ngua cang tay mot goc co dinh, long ban tay om quai khien
            elif m is not None and s == "l": f = R[b] @ don(GOC["hand_l"] - GOC[b]); u, w = (don(k - f * (k @ f)) for k in (R[b] @ KHIEN["n"], V(*m))); R[b] = xoay(f, math.degrees(math.atan2(cheo(u, w) @ f, u @ w))) @ R[b]        # ngua cang tay de mat khien quay ve huong m
        if b[:-2] == "thigh" and s in T.get("co_chan", {}):
            a0, b0, c0 = (GOC[k + s] for k in ("thigh_", "calf_", "foot_")); g = V(*T["goi"][s]); e, w = hai_doan(P[b], V(*T["co_chan"][s]), np.linalg.norm(b0 - a0), np.linalg.norm(c0 - b0), g); f0 = V(0, -1, 0); h = cheo(don(w - P[b]), g)          # h: truc ban le goi, dui va cang chan quay quanh truc nay nen khong lat khi dui chi dung huong goi
            R[b] = khung3(e - P[b], cheo(h, e - P[b])) @ khung3(b0 - a0, f0).T; R["_ca" + s] = khung3(w - e, cheo(h, w - e)) @ khung3(c0 - b0, f0).T
        if b[:-2] == "calf" and "_ca" + s in R: R[b] = R.pop("_ca" + s)
        if b[:-2] == "foot" and s in T.get("ban_chan", {}): R[b] = T["ban_chan"][s]
        if b[:-2] == "hand" and s in T.get("ban", {}): R[b] = R["lowerarm_" + s] @ ban_tay_khong(s, T["ban"][s], van_cang(T["ban"][s][0]))
        if b[:-2] == "hand" and s in T.get("ban_the_gioi", {}): R[b] = T["ban_the_gioi"][s]
        if b == "hand_r" and "luoi" in T: R[b] = khung3(T["luoi"], R["lowerarm_r"] @ don(GOC["hand_r"] - GOC["lowerarm_r"])) @ khung3(KIEM["huong"], TAY["r"]["h"]).T
        if b[:-2] == "hand" and s in T.get("tay", {}): R[b] = R[b] @ T["tay"][s]
        if b == "hand_r" and "ban_tay_r" in T: R[b] = T["ban_tay_r"]        # don danh: huong ban tay tinh san
        if b == "hand_l" and giua: R[b] = _co_khien(R[b], don(V(*T["khien"])))
        if b == "sword_r" and "truot" in T: a = R[b]; R[b] = a @ xoay(KIEM["huong"], T.get("lan", 0.)); P[b] = P["hand_r"] + a @ (KIEM["tam"] - GOC["hand_r"]) + R[b] @ (GOC[b] - KIEM["tam"]) + a @ (KIEM["huong"] * T["truot"] + TAY["r"]["q"] * GIAO["day"])          # giao: can truot doc long ban tay phai va lan quanh truc cua no
        if b == "sword_r" and T.get("katana"): a = R[b]; R[b] = a @ KATANA2["Q"]; P[b] = P["hand_r"] + a @ (KATANA2["tam"] - GOC["hand_r"]) + R[b] @ (GOC[b] - KIEM["tam"])
        if b == "shield_l" and giua: R[b] = _mat_khien(R["hand_l"], don(V(*T["khien"]))); P[b] = P["hand_l"] + R["hand_l"] @ (QUAI["tam"] - GOC["hand_l"]) + R[b] @ KHIEN["n"] * QUAI["cao"]
        elif b == "shield_l" and "khien_u" in T:          # khien xoay rieng trong tay, ban tay van nam dung quai
            h, k = TAY["l"]["c"], KHIEN; R[b] = khung3(T["khien_u"], T["khien"]) @ khung3(k["u"], k["n"]).T; P[b] = P["hand_l"] + R["hand_l"] @ (h - GOC["hand_l"]) - R[b] @ (h - GOC[b])
        if b.startswith("skirt_") and "_01_" in b and "co_chan" in T:          # vat ao nuong theo dui
            d = R["thigh_" + s] @ R["pelvis"].T; k = {"f": .85, "s": .65, "b": .40}[b[6]]; w = np.array([d[2, 1] - d[1, 2], d[0, 2] - d[2, 0], d[1, 0] - d[0, 1]]) / 2; g = math.degrees(math.asin(min(1, np.linalg.norm(w)))); w = w * (1, 1, 0)
            if g > .5: R[b] = xoay(w, g * k * T.get("vat", 1.)) @ R[b] @ X.get(b, np.eye(3))
        n = b[:-2].rsplit("_", 1)
        if s in T.get("nam", {}) and len(n) == 2 and isinstance(T["nam"][s], dict):          # tay cam kiem: moi ngon mot bo goc rieng
            c = T["nam"][s]; q = TAY[s]["q"]; k = n[0]; g = lambda i: GOC["%s_%02d_%s" % (k, i, s)]
            if n[1] == "metacarpal" and k in ("ring", "pinky"): R[b] = R[b] @ xoay(cheo(don(g(1) - GOC[b]), q), c["khum"] * (1. if k == "pinky" else .5))
            elif n[1] in ("01", "02", "03") and k in c:
                i = int(n[1]); d = don(g(i + 1) - g(i)) if i < 3 else don(g(3) - g(2))
                if k == "thumb": R[b] = R[b] @ (goc3(*c[k][:3]) if i == 1 else xoay(cheo(d, don(q * .75 + (GOC["pinky_01_" + s] - GOC["index_01_" + s]) * 6)), c[k][i + 1]) @ (xoay(d, c[k][5]) if i == 2 and len(c[k]) > 5 else np.eye(3)))          # so thu 6 (neu co): xoay hai dot ngoai quanh than ngon, cho bung ngon cai ap vao cac ngon
                else: R[b] = R[b] @ (xoay(TAY[s]["h"], c[k][4]) if i == 1 and len(c[k]) > 4 else np.eye(3)) @ (xoay(q, c[k][3]) if i == 1 else np.eye(3)) @ xoay(cheo(d, q), c[k][i - 1])          # so thu 5 (neu co): ep ngon ngang khi da gap, cho cac ngon sat nhau trong nam dam
        elif s in T.get("nam", {}) and len(n) == 2 and n[1] in ("01", "02", "03") and (n[0] in NGON or n[0] == "thumb"):
            k = int(n[1]) - 1; d = don(GOC.get("%s_%02d_%s" % (n[0], k + 2, s), 2 * GOC[b] - GOC["%s_%02d_%s" % (n[0], max(k, 1), s)]) - GOC[b]); q = TAY[s]["q"]; c = T["nam"][s]
            if n[0] == "thumb": R[b] = R[b] @ xoay(cheo(d, don(q * .75 + (GOC["pinky_01_" + s] - GOC["index_01_" + s]) * 6)), c[3] * (.55, .8, 1.)[k])
            else: R[b] = R[b] @ xoay(cheo(d, q), c[k])
    for b, c in IK.items(): R[b], P[b] = R[c], P[c]
    return {b: (R[b], P[b]) for b in THU_TU}


THE = {"goc": {}, "mau": dict(
    hong=(.018, 0, -.024), vat=.25, xoay=dict(spine_02=goc3(x=1), head=goc3(x=1)),
    co_tay=dict(r=(-.362, -.008, .912), l=(.335, -.125, .945)), khuyu=dict(r=(-.35, 1, 0), l=(.8, .8, 0)), luoi=(-.13, -.72, -.68),
    co_chan=dict(r=(-.185, .080, .082), l=(.235, -.075, .082)), goi=dict(r=(-.42, -1, 0), l=(.10, -1, 0)), ban_chan=dict(r=goc3(z=-38), l=goc3(z=8)),
    nam=dict(r=NAM_KIEM, l=(58, 75, 45, 38))),
    "chien": dict(
    hong=(.01, .02, -.145), xoay=dict(pelvis=goc3(z=-8), spine_01=goc3(x=6, z=-4), spine_03=goc3(x=6, z=-4), spine_05=goc3(x=3), neck_01=goc3(x=-6, z=8), head=goc3(x=-4, z=10)),
    co_tay=dict(r=(-.302, -.238, 1.108), l=(.282, -.330, 1.085)), khuyu=dict(r=(-.32, .6, -1), l=(.6, .4, -1)), luoi=(.04, -.62, .78), khien=(.22, -1, .10), khien_u=(-.26, -.05, 1),
    co_chan=dict(r=(-.330, .230, .082), l=(.300, -.330, .082)), goi=dict(r=(-.65, -1, 0), l=(.45, -1, 0)), ban_chan=dict(r=goc3(z=-55), l=goc3(z=16)),
    nam=dict(r=NAM_KIEM, l=(58, 75, 45, 38)))}
THE["chay"] = dict(          # the chay, chi de thu do bien dang cua luoi
    hong=(0, 0, -.05), xoay=dict(spine_01=goc3(x=8), spine_03=goc3(x=6, z=8), spine_05=goc3(z=10), head=goc3(x=-8, z=-14)), co_tay=dict(r=(-.300, -.300, 1.130), l=(.300, .220, 1.050)), khuyu=dict(r=(-.4, 1, -.4), l=(.5, 1, .1)), luoi=(-.25, -.60, .75),
    co_chan=dict(r=(-.110, .520, .420), l=(.110, -.330, .180)), goi=dict(r=(0, -1, 0), l=(0, -1, .3)), ban_chan=dict(r=goc3(x=70), l=goc3(x=-14)), nam=dict(r=NAM_KIEM, l=(58, 75, 45, 38)))
THE["chien"]["xoay"].update({"cape_%s_%02d" % (c, j + 1): goc3(x=q[0][j], y=q[1][j]) for c, q in dict(a=((-6, -2, 0, 0), (-.2, -1, -1, -1)), b=((-6, -2, 0, 0), (0, 1, 1, 0)), c=((-6, -1, 0, 0), (1, 5, 3, 0)), d=((-4, 2, 3, 2), (4, 15, 8, -2)), e=((-3, 6, 6, 3), (6, 22, 12, -22))).items() for j in range(4)})        # ao choang bay xoe ve ben phai nhan vat: gau rach lo ra giua hai chan, mep phai bay xa nhat roi ru xuong
THE["mau"]["xoay"].update(skirt_f_02_l=goc3(x=-5))          # gau ao truoc tranh mep tren op goi trai
THE["chien"]["xoay"].update(skirt_s_01_l=goc3(y=-1.5), skirt_s_02_l=goc3(y=-8), skirt_f_02_l=goc3(x=-3), skirt_s_02_r=goc3(y=6))          # vat ao tranh dui trai va canh op goi hai ben
THE["chay"]["xoay"]["scabbard"] = goc3(x=-20)          # vo kiem tranh mep khien
for _t in ("mau", "chien", "chay"): THE[_t]["xoay"].update(thumb_01_l=goc3(x=-55.4, y=12.1, z=32.6))          # ngon cai om quai khien (tay phai: NAM_KIEM)


# dung tu nhien, khong cam gi: goc cua moi dong tac TayKhong_*, dung chung cho moi nhan vat. canh, ban, ngon: xem canh_fk, ban_tay_khong, ngon_tk
THE["khong"] = dict(hong=(.012, .005, -.010), xoay=dict(pelvis=goc3(z=-3), spine_01=goc3(x=1.5), spine_03=goc3(x=1, z=1.5), neck_01=goc3(x=2, z=1), head=goc3(x=-1)),
    co_chan=dict(r=(-.155, .050, .082), l=(.150, -.045, .082)), goi=dict(r=(-.22, -1, 0), l=(.14, -1, 0)), ban_chan=dict(r=goc3(z=-20), l=goc3(z=10)),
    canh=dict(r=(-4, 13, 12, 20), l=(0, 14, 14, 22)), ban=dict(r=(12, 6, 0), l=(14, 6, 0)), ngon=dict(r=.38, l=.36))


# ================================================================== bo dong tac TN_ ("tu nhien"): tu the lay theo anh chup nguoi that dung, thu, ngoi. Dung chung cho moi nhan vat
_K, _CAI = dict(r=NAM_KIEM, l=(58, 75, 45, 38)), goc3(x=-55.4, y=12.1, z=32.6)          # _CAI: ngon cai trai om quai khien
_CO = dict(l=(.300, -.125, .082), r=(-.295, .100, .082)), dict(l=(.32, -1, 0), r=(-.50, -1, 0)), dict(l=goc3(z=22), r=goc3(z=-30))
_CN = dict(l=(.190, -.195, .082), r=(-.215, .330, .190)), dict(l=(.25, -1, .6), r=(-.55, -1, -.5)), dict(l=goc3(z=12), r=goc3(z=-14) @ goc3(x=58))
THE["tn_dung"] = dict(hong=(0, .005, -.046), xoay=dict(pelvis=goc3(x=1, z=-5), spine_01=goc3(x=2, z=2), spine_03=goc3(x=3, z=3), neck_01=goc3(x=2), head=goc3(x=2), clavicle_l=goc3(y=2), clavicle_r=goc3(y=-2), thumb_01_l=_CAI),          # dung tha long, kiem ha thap, hai chan dang rong
    co_chan=_CO[0], goi=_CO[1], ban_chan=_CO[2], co_tay=dict(r=(-.372, -.060, .915), l=(.402, -.030, .905)), khuyu=dict(r=(-.55, 1, .1), l=(.6, 1, .1)), luoi=(.10, -.96, -.26), khien=(1, -.30, .10), khien_u=(.10, .10, 1), nam=_K)
THE["tn_thu"] = dict(hong=(.0, .040, -.185), xoay=dict(pelvis=goc3(x=7, z=-22), spine_01=goc3(x=9, z=4), spine_03=goc3(x=9, z=6), spine_05=goc3(x=5, z=3), neck_01=goc3(x=-8, z=5), head=goc3(x=-12, z=4), clavicle_l=goc3(y=-5, z=-10), thumb_01_l=_CAI),          # thu sau khien: chan trai truoc, khien dua thang ra, kiem ha ben hong
    co_chan=dict(l=(.175, -.335, .082), r=(-.190, .375, .082)), goi=dict(l=(.22, -1, 0), r=(-.70, -1, 0)), ban_chan=dict(l=goc3(z=6), r=goc3(z=-52)),
    co_tay=dict(r=(-0.372, -0.100, 0.828), l=(.100, -.440, 1.160)), khuyu=dict(r=(-0.15, 0.99, 0.01), l=(.75, .05, -1)), luoi=(.07, -.95, -.30), khien=(.06, -1, .08), khien_u=(0, .06, 1), nam=_K)
THE["tn_ngoi"] = dict(hong=(.0, .115, -.465), xoay=dict(pelvis=goc3(x=21, z=-10), spine_01=goc3(x=15, z=3), spine_03=goc3(x=17, z=4), spine_05=goc3(x=11, z=2), neck_01=goc3(x=-23), head=goc3(x=-31), thumb_01_l=_CAI),          # ngoi thap di rinh: ban chan trai phang, goi phai sat dat
    co_chan=_CN[0], goi=_CN[1], ban_chan=_CN[2], co_tay=dict(r=(-0.371, -0.091, 0.381), l=(0.402, -0.244, 0.496)), khuyu=dict(r=(-0.18, 0.94, 0.3), l=(0.17, 0.98, 0.06)), luoi=(0.03, -0.99, 0.08), khien=(1, -.35, .15), khien_u=(0, .1, 1), nam=_K)
# tay khong cua cung cac the do (ten bat dau bang "khong": tay theo goc khop canh, ban, ngon)
THE["khong_tn"] = dict(hong=(0, .005, -.046), xoay=dict(pelvis=goc3(x=1, z=-4), spine_01=goc3(x=2, z=1), spine_03=goc3(x=4, z=2), spine_05=goc3(x=2), neck_01=goc3(x=3, z=1), head=goc3(x=-2)), co_chan=dict(l=(.290, -.130, .082), r=(-.290, .100, .082)), goi=_CO[1], ban_chan=_CO[2],
    canh=dict(r=(-12.6, 23.4, 6.5, 42.8), l=(-11.9, 22.6, 4.8, 43.4)), ban=dict(r=(-13.6, -4, 2), l=(-13.4, -4, 0.1)), ngon=dict(r=10.97, l=10.97))          # khuyu dua ra sau lung, cang tay gap ra truoc; nam dam quay dung nhu dang cam kiem chi ra truoc (ngon cai phia truoc, mu tay ra ngoai)
THE["khong_ngoi"] = dict(hong=(.0, .115, -.465), xoay=dict(pelvis=goc3(x=21, z=-8), spine_01=goc3(x=15, z=2), spine_03=goc3(x=17, z=3), spine_05=goc3(x=11, z=2), neck_01=goc3(x=-23), head=goc3(x=-31)), co_chan=_CN[0], goi=_CN[1], ban_chan=_CN[2],
    canh=dict(r=(18, 37.1, -2.8, 61.5), l=(21.4, 30.5, -1.3, 64.6)), ban=dict(r=(-23.2, -4, 5.2), l=(-24, -4, -0.5)), ngon=dict(r=10.97, l=10.97))


# ================================================================== ghep danh sach xuong
def _them():
    B = [("visor", "head", MU["ban_le"] * (0, 1, 1), V(0, -.130, 1.745)), ("sword_r", "hand_r", KIEM["nuom"], KIEM["mui"]), ("scabbard", "pelvis", *VO_KIEM)]
    for ten, p, q in [("cape_" + k, "spine_05", q) for k, q in CAPE.items()] + [("skirt_" + k, "pelvis", q) for k, q in SKIRT.items()] + [("rope", "pelvis", ROPE), ("scarf", "spine_05", SCARF)]:
        for i, (a, b) in enumerate(zip(q, q[1:])): n = "%s_%02d" % (ten, i + 1) if ten[:4] in ("cape", "rope", "scar") else "%s_%02d%s" % (ten[:-2], i + 1, ten[-2:]); B.append((n, p, a, b)); p = n
    return B
THEM = _them()
for _n, _p, _x, _y in THEM: CHA[_n], GOC[_n] = _p, _x
THU_TU = [b["ten"] for b in MANNY] + [n for n, *_ in THEM]        # cha luon dung truoc con

KIEM["mat"] = xoay(KIEM["huong"], 9.65) @ don(TAY["r"]["q"] - KIEM["huong"] * (TAY["r"]["q"] @ KIEM["huong"]))        # mat luoi ap theo long ban tay, canh luoi nam cung phia dot ngon tay nhu cam kiem that
KATANA2["Q"] = khung3(KATANA2["huong"], KATANA2["canh"]) @ khung3(KIEM["huong"], -cheo(KIEM["huong"], KIEM["mat"])).T          # xuong sword_r xoay them trong tay phai, nho vay mo hinh kiem nao cung de so 0 tren sword_r
# khien: dat trong the "mau" roi dua ve the goc theo cang tay trai. u: huong tu mui nhon toi canh phang (phia ban tay), n: mat ngoai
_m = giai(THE["mau"]); _R, _P = _m["lowerarm_l"]; _f = don(_m["hand_l"][1] - _P); _u = don(V(-.10, -.16, -.98)); _n = don(V(.74, -.67, .02)); _n = don(_n - _f * (_n @ _f) * .62); _u = don(_u - _n * (_u @ _n)); _c = _P + _f * .185 + _n * .098 + _u * .035
KHIEN = dict(c=GOC["lowerarm_l"] + _R.T @ (_c - _P), u=_R.T @ _u, n=_R.T @ _n, cao=.78, rong=.585, cong=.055)
THEM.append(("shield_l", "lowerarm_l", KHIEN["c"], KHIEN["c"] + KHIEN["u"] * .20)); CHA["shield_l"], GOC["shield_l"] = "lowerarm_l", KHIEN["c"]; THU_TU.append("shield_l")
def _cuon(T):
    """Goc ngua cang tay trai (do) de truc nam cua ban tay trung truc quai khien; quai doi xung nen lay chieu xoay it hon."""
    G = giai({**T, "cuon": 0.}); R = G["lowerarm_l"][0]; f = R @ don(GOC["hand_l"] - GOC["lowerarm_l"]); a, b = (don(x - f * (x @ f)) for x in (R @ TAY["l"]["t"], G["shield_l"][0] @ TAY["l"]["t"])); g = math.degrees(math.atan2(cheo(a, b) @ f, a @ b)); return (g + 90) % 180 - 90
THE["chien"]["cuon"] = _cuon(THE["chien"])
up_cang = lambda v: TK["l"]["g0"] + TK["l"]["dau"] * v          # cang tay trai up v do (0 = ngon cai huong len khi khuyu gap 90 do, am = ngua) -> gia tri kenh "cuon"
for _t, _v in (("tn_dung", -8), ("tn_thu", -65), ("tn_ngoi", 0)): THE[_t].update(khien_giua=True, cuon=up_cang(_v))          # khien tron, tay cam o giua: goc up chon sao cho co tay gan nhu khong phai be


def bones():
    """(ten, cha, dau, cuoi) cac xuong duoc gan luoi. Xuong xoan (twist) va ik_* cua Manny co trong khung nhung khong gan luoi, tru upperarm_twist_01_r (giap vai phai, xem xoan_vai)."""
    G = GOC; B = [("pelvis", None, V(0, -.02, .90), G["spine_01"])]; t = lambda a, b: G[b] + (G[b] - G[a]) * .9
    for a, b in (("spine_01", "spine_02"), ("spine_02", "spine_03"), ("spine_03", "spine_04"), ("spine_04", "spine_05"), ("spine_05", "neck_01"), ("neck_01", "neck_02"), ("neck_02", "head")): B.append((a, CHA[a], G[a], G[b]))
    B.append(("head", "neck_02", G["head"], V(0, -.02, 1.82)))
    for s in "_l", "_r":
        for a, b in (("clavicle", "upperarm"), ("upperarm", "lowerarm"), ("lowerarm", "hand"), ("hand", "middle_01"), ("thigh", "calf"), ("calf", "foot"), ("foot", "ball")): B.append((a + s, CHA[a + s], G[a + s], G[b + s]))
        B.append(("ball" + s, "foot" + s, G["ball" + s], G["ball" + s] + V(.008 if s == "_l" else -.008, -.080, .008)))
        for f in NGON + ("thumb",):
            for i in (0, 1, 2, 3):
                a = "%s_metacarpal%s" % (f, s) if i == 0 else "%s_%02d%s" % (f, i, s)
                if a in G: B.append((a, CHA[a], G[a], G["%s_%02d%s" % (f, i + 1, s)] if i < 3 else t("%s_02%s" % (f, s), a)))
    J, E = G["upperarm_r"], G["lowerarm_r"]; B.append(("upperarm_twist_01_r", "upperarm_r", J, J + (E - J) * .45))
    return B + THEM


# mau goc (sRGB) doc tu anh thiet ke
MAU = dict(thep_sang="#B4B1A7", thep="#7D7A72", thep_toi="#3D3A36", gi="#6A4433", da="#4F372B", da_toi="#2B1F19", da_sang="#7A5A45", chan="#4B3B32", chan_toi="#291F1B", chan_sang="#6A574B", xanh="#34526A", xanh_toi="#1D2D3B", xanh_sang="#56748A",
           choang="#9B8F79", choang_sang="#BBAF97", choang_toi="#565040", xich="#6F6858", xich_toi="#2C2823", day="#74593F", day_sang="#9A7C5A", thau="#7A6440", da_mat="#B07F67", da_mat_toi="#7A4E3E", rau="#3A2A22")
