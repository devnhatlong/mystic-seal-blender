"""Ti le va khop xuong chung cua Boss 2 "Khai Hoang" (Overlord Khai Hoang - The Gothic Scarred Conqueror), theo mau da chot ref/mau_da_chot.png.
Moi bo phan deu doc tu day. Don vi met. Goc (0,0,0) o mat dat, giua hai chan. Mat boss nhin ve -Y (Blender Front view). Ben PHAI cua boss = -X = ben trai anh nhin truoc. Len = +Z.
Dang khom, so do goc: dinh bom 3.15 m, mui dao 3.72 m, rong ~4.0 m ke ca vu khi. Boss that = so do goc x CO_BOSS; nguoi choi cao 1.8 m.
ref/front.png, side.png, rear.png: moi anh la khung 4.4 x 4.0 m (250 px/met), tam ngang x = 0 (side: y = 0, mat quay trai), mat dat cach day anh .25 m => doc toa do thang tu anh duoc.
Ten xuong theo mannequin cua Unreal de sau nay chuyen dong tac cho de."""
CO_BOSS = 1.8              # boss that to gap may lan so do trong file nay. Ap dung khi ghep / xuat (lap_rap.py), cac bo phan van dung theo so do goc
V = lambda *a: tuple(float(x) for x in a)
mx = lambda p: V(-p[0], p[1], p[2])

# ---------------------------------------------------------------- than, dau
PELVIS = V(0, .08, 1.40)
SPINE = (V(0, .08, 1.52), V(0, .05, 1.74), V(0, -.02, 1.98), V(0, -.10, 2.24))          # spine_01, 02, 03, goc co
HEAD = dict(neck=V(0, -.10, 2.24), pivot=V(0, -.38, 2.42), c=V(0, -.66, 2.47), crown=V(0, -.66, 2.78), chin=V(0, -.76, 2.20), look=V(0, -1, -.10),
            w=.36, eye_z=2.50, eye_x=.085)         # mat na: tam, dinh mao nhon, cam, huong nhin, be ngang mat, cao do mat. Mat truoc cua mat na o y ~ -.88
JAW = (V(0, -.60, 2.36), V(0, -.82, 2.24))         # ban le ham va dau cam
TUSK = (V(.10, -.74, 2.36), V(.22, -.86, 2.325), V(.34, -1.00, 2.37), V(.405, -1.08, 2.49), V(.385, -1.13, 2.62))         # nga BEN TRAI boss (+X), doi xung qua x. Ban kinh goc ~.062, vuot nhon
MANE = dict(c=V(0, -.22, 2.68), r=V(.47, .56, .44), top=3.15, lung=1.98)               # khoi bom do: tam, ban kinh, dinh, toc sau lung ru xuong cao do nay (rong +-.42)
CHEST = dict(c=V(0, -.13, 1.98), r=V(.55, .44, .42), truoc=-.60, sau=.32)              # giap nguc hinh thung: mat truoc phinh toi y=-.60 o z 1.95
BELT = dict(c=V(0, .02, 1.55), r=V(.47, .40), z=(1.46, 1.66))                          # dai lung ban rong, mep duoi truoc nhon xuong z 1.42
# ---------------------------------------------------------------- tay (trai = +X; phai doi xung qua x)
ARM = (V(.12, -.10, 2.30), V(.55, -.10, 2.32), V(.91, -.02, 2.00), V(1.22, -.27, 1.79), V(1.34, -.35, 1.71))           # goc xuong don, vai, khuyu, co tay, tam nam tay
PAULDRON = dict(c=V(.66, -.12, 2.36), r=V(.24, .32, .28), look=V(.94, -.30, .10))      # giap vai mat su tu nhin ra ngoai: x .45-.88, z 2.08-2.62, y -.46..+.18
# ---------------------------------------------------------------- dao: luoi nam trong mat phang XZ, ban luoi quay ra truoc (-Y). Toa do (x, z) ben trai boss, y = DAO_Y
DAO_Y = -.35
DAO = dict(pommel=V(1.15, DAO_Y, 1.40), grip=V(1.34, DAO_Y, 1.71), guard=V(1.44, DAO_Y, 1.92), tip=V(1.57, DAO_Y, 3.72))
DAO_LUNG = ((1.36, 2.02), (1.415, 2.35), (1.52, 2.72), (1.61, 3.10), (1.615, 3.42), (1.57, 3.72))         # song dao (phia trong, gan dau)
DAO_SAC = ((1.60, 1.90), (1.73, 2.25), (1.865, 2.65), (1.975, 3.05), (1.955, 3.38), (1.83, 3.58), (1.57, 3.72))        # luoi sac (phia ngoai), thep sang rong ~.05
# ---------------------------------------------------------------- chan: chan trai buoc len truoc mot chut
LEG = {"l": (V(.24, .06, 1.34), V(.73, -.37, .91), V(.77, -.03, .22), V(.90, -.33, .06), V(.96, -.47, .05)),            # hong, goi, co chan, khop ngon, mui chan
       "r": (V(-.24, .10, 1.34), V(-.75, -.245, .88), V(-.78, .17, .22), V(-.93, -.12, .06), V(-1.0, -.25, .05))}
# ---------------------------------------------------------------- do deo sau lung (rigid theo spine_03)
BOW = (V(-1.03, .34, 3.44), V(-.88, .36, 3.15), V(-.72, .38, 2.93), V(-.48, .42, 2.66), V(0, .50, 2.24), V(.42, .46, 1.88), V(.78, .38, 1.66), V(1.03, .32, 1.52))          # cung lon quan da toi, hai dau vuot vang; dau tren o vai PHAI boss, dau duoi tho ra canh suon TRAI
POLE = dict(          # can giao gay cam tren lung: goc (nam trong lung), ngon, kieu dau, co rach
    p1=(V(-.24, .22, 2.36), V(-.53, .30, 3.62), "gay", "tua"),
    p2=(V(.22, .24, 2.40), V(.56, .72, 3.60), "gay", "co"),
    p3=(V(.28, .26, 2.32), V(1.10, .92, 3.10), "mui", "tua"),
    p4=(V(.30, .28, 2.18), V(.98, 1.10, 2.62), "mui", "tua"),
    p5=(V(.30, .16, 2.42), V(.61, .42, 2.97), "gay", None),
    p6=(V(-.26, .26, 2.36), V(-.56, .50, 2.93), "gay", None))
ARROW = ((V(-.20, .30, 1.86), V(-.88, .40, 1.48)), (V(-.14, .36, 2.04), V(-.74, .70, 1.62)), (V(-.06, .38, 1.98), V(-.28, .78, 1.55)), (V(.16, .38, 2.12), V(.50, .74, 1.94)),
         (V(.24, .34, 2.06), V(.42, .86, 1.80)), (V(.40, .16, 2.20), V(1.04, .36, 2.42)), (V(.10, .40, 1.86), V(.20, .84, 1.70)))         # ten: mui (trong lung), duoi co long vu
# ---------------------------------------------------------------- vai mem: moi cot la mot chuoi xuong. Ao choang tat ve ben TRAI boss (+X)
CAPE = {          # tren vai xuong gau. a = mep phai boss ... e = mep trai boss
    "a": (V(-.44, .20, 2.44), V(-.46, .40, 1.95), V(-.46, .58, 1.45), V(-.45, .74, .98), V(-.42, .86, .55)),
    "b": (V(-.22, .30, 2.46), V(-.22, .50, 1.95), V(-.20, .72, 1.43), V(-.14, .92, .92), V(-.05, 1.06, .42)),
    "c": (V(0, .33, 2.46), V(.02, .54, 1.95), V(.10, .80, 1.42), V(.24, 1.08, .92), V(.38, 1.30, .42)),
    "d": (V(.22, .30, 2.46), V(.27, .52, 1.95), V(.44, .78, 1.45), V(.70, 1.12, .98), V(.92, 1.40, .52)),
    "e": (V(.44, .20, 2.44), V(.51, .42, 1.95), V(.74, .68, 1.50), V(1.06, 1.04, 1.12), V(1.38, 1.38, .80))}
LOIN = (V(.03, -.36, 1.42), V(.04, -.38, 1.02), V(.06, -.34, .66), V(.08, -.28, .30))             # kho do rach o giua hai chan
SKIRT = {"fr": (V(-.11, -.38, 1.42), V(-.12, -.42, .97)), "fl": (V(.13, -.38, 1.42), V(.15, -.42, .97)),            # vay da ban to dau bit dong: 4 ban truoc (2 moi xuong), va hai canh sau
         "bl": (V(.34, .30, 1.44), V(.40, .44, .92)), "br": (V(-.34, .30, 1.44), V(-.40, .44, .92)), "b": (V(0, .40, 1.44), V(0, .52, .92))}
TASSET = {"l": (V(.36, -.18, 1.52), V(.60, -.36, 1.14)), "r": (V(-.36, -.16, 1.52), V(-.60, -.30, 1.14))}          # tam che dui: ban le o dai lung, mui nhon phia duoi ngoai
MANE_B = {"m": (V(0, .06, 2.72), V(0, .32, 2.50), V(0, .42, 2.24), V(0, .46, 1.99)), "l": (V(.24, .00, 2.70), V(.30, .24, 2.48), V(.31, .36, 2.24), V(.30, .40, 2.02)),
          "r": (V(-.24, .00, 2.70), V(-.30, .24, 2.48), V(-.31, .36, 2.24), V(-.30, .40, 2.02)), "t": (V(0, -.30, 2.92), V(0, -.10, 3.12))}              # bom: giua lung, hai ben, chom dinh dau


def bones():
    """[(ten, cha, dau, duoi)]"""
    B = [("root", None, V(0, 0, 0), V(0, 0, .35)), ("pelvis", "root", PELVIS, SPINE[0])]; p = "pelvis"
    for i in range(3): B.append(("spine_%02d" % (i + 1), p, SPINE[i], SPINE[i + 1])); p = "spine_%02d" % (i + 1)
    B += [("neck_01", "spine_03", HEAD["neck"], HEAD["pivot"]), ("head", "neck_01", HEAD["pivot"], HEAD["c"]), ("jaw", "head", *JAW)]
    for s, f in (("l", V), ("r", lambda *a: mx(a))):
        q = [f(*a) for a in ARM]
        B += [("clavicle_" + s, "spine_03", q[0], q[1]), ("upperarm_" + s, "clavicle_" + s, q[1], q[2]), ("lowerarm_" + s, "upperarm_" + s, q[2], q[3]), ("hand_" + s, "lowerarm_" + s, q[3], q[4])]
        a, b = f(*DAO["grip"]), f(*DAO["guard"]); B.append(("weapon_" + s, "hand_" + s, a, b)); c = f(*PAULDRON["c"]); B.append(("pauldron_" + s, "clavicle_" + s, q[1], c))
        for n, a, b, c in zip(("thigh", "calf", "foot", "ball"), LEG[s], LEG[s][1:], ("pelvis", "thigh_" + s, "calf_" + s, "foot_" + s)): B.append((n + "_" + s, c, a, b))
        B.append(("tasset_" + s, "pelvis", *TASSET[s]))
    for k, q in CAPE.items(): p = "spine_03"; p = _chuoi(B, "cape_" + k, p, q)
    _chuoi(B, "loin", "pelvis", LOIN)
    for k, q in SKIRT.items(): B.append(("skirt_" + k, "pelvis", *q))
    for k, q in MANE_B.items(): _chuoi(B, "mane_" + k, "head", q)
    for k, (a, b, _, co) in POLE.items():
        if co: d = V(*(x + (y - x) * {"p1": .75, "p2": .65, "p3": .50, "p4": .42}[k] for x, y in zip(a, b))); B.append(("flag_" + k, "spine_03", d, V(d[0] + .12, d[1] + .10, d[2] - .42)))
    return B


def _chuoi(B, ten, p, q):
    for i, (a, b) in enumerate(zip(q, q[1:])): B.append(("%s_%02d" % (ten, i + 1), p, a, b)); p = "%s_%02d" % (ten, i + 1)
    return p


# mau goc (sRGB) doc tu mau: dung srgb('...') trong bo_dung de ra gia tri tuyen tinh cho vat lieu
MAU = dict(dong_sang="#B08D4C", dong="#7E6234", dong_toi="#3B2C18", sat="#2B2D30", sat_sang="#6E7274", thep="#A9AEAE", da_den="#1D1C1D", da_nau="#3A2219", vai_do="#5A1F24", vai_do_toi="#2B1015", bom="#8E2B28", bom_sang="#C2483C", bom_toi="#3A0F12",
           long_xam="#7C776E", long_sang="#B6AFA1", nga="#CDBB93", nga_toi="#5E4A30", mat="#FF2A18", mau_kho="#4A1213", go="#33261D")
