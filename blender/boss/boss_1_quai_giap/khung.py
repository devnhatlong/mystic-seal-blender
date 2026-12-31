"""Ti le va khop xuong chung cua Boss 1 "Quai Giap" (Grafted Chitin Abomination), ban 3: the dung THAP, DANG RONG nhu ref/v3_the.png.
Moi bo phan deu doc tu day. Don vi met. Goc (0,0,0) o mat dat, giua than. Mat boss nhin ve -Y (Blender Front view). Ben PHAI cua boss = -X = ben trai anh. Len = +Z.
So do goc: dinh mai cao 2.86 m, sai rong ~6.4 m ke ca vu khi. Boss that = so do goc x CO_BOSS; nguoi choi cao 1.8 m."""
CO_BOSS = 1.8              # boss that to gap may lan so do trong file nay. Ap dung khi ghep / xuat (lap_rap.py), cac bo phan van dung theo so do goc. Script nhap ben Unreal cung doc so nay de doi khoi va cham va den
V = lambda *a: tuple(float(x) for x in a)
_m = lambda x, y, z: V(x * 1.25, y * 1.04, z * .86 - .07)          # doi so do ban 1 sang ban 3: mai bet va rong hon

# khop chan: hong, goi tren, goi duoi (co gai nhon), co chan, mui ngon giua. Dui dang ngang, ong chan dung
LEG = {
    "fr": (V(-.72, -.55, 1.52), V(-1.66, -.53, 1.68), V(-1.94, -.67, 1.02), V(-2.02, -.71, .30), V(-2.16, -1.05, .03)),
    "fl": (V(.86, -.80, 1.70), V(1.12, -1.18, 1.34), V(1.26, -1.32, .88), V(1.36, -1.36, .30), V(1.42, -1.72, .03)),     # vai thit xam no to, quan vong vai vang, buoc len truoc
    "mr": (V(-.80, .12, 1.46), V(-1.84, .34, 1.70), V(-2.20, .46, 1.02), V(-2.28, .50, .30), V(-2.54, .32, .03)),
    "ml": (V(.80, .12, 1.46), V(1.78, .32, 1.68), V(2.12, .46, 1.02), V(2.20, .52, .30), V(2.46, .34, .03)),
    "rr": (V(-.50, .80, 1.38), V(-1.10, 1.30, 1.46), V(-1.42, 1.62, .98), V(-1.50, 1.74, .30), V(-1.66, 2.06, .03)),
    "rl": (V(.50, .80, 1.38), V(1.10, 1.30, 1.46), V(1.42, 1.62, .98), V(1.50, 1.74, .30), V(1.66, 2.06, .03)),
}
# canh tay ghep: vai (nam trong mai), khuyu, co tay, dau cac ngon / tam nam tay
ARM = {
    "r1": (V(-.88, -.32, 2.20), V(-1.48, -.56, 2.44), V(-2.08, -.94, 2.20), V(-2.24, -1.02, 2.10)),       # vuon ngang, dao cong chia ra ngoai xuong duoi
    "r2": (V(-.92, -.46, 1.86), V(-1.52, -.86, 2.20), V(-1.98, -1.42, 1.90), V(-2.00, -1.60, 1.77)),      # dao cong quet ngang truoc bung
    "l1": (V(.92, -.42, 2.02), V(1.44, -.58, 2.26), V(1.90, -.95, 1.72), V(2.00, -1.10, 1.60)),            # xo quai khien, nam tay cam
    "l2": (V(1.04, -.04, 1.86), V(2.02, -.20, 1.64), V(2.80, -.46, 1.18), V(2.93, -.54, 1.06)),            # thoc ra sau khien, cam dao gay
    "f1": (V(-.20, -1.26, 1.52), V(-.27, -1.36, 1.14), V(-.30, -1.47, .84), V(-.20, -1.58, .60)),         # canh tay DUY NHAT cua nguoi dan ba (vong tay vang)
    "c1": (V(.42, -.62, 1.28), V(.42, -.78, .92), V(.36, -.88, .58), V(.40, -1.00, .38)),                 # tay vuot den, long xu, ngon tim
    "c2": (V(.66, -.30, 1.28), V(.84, -.38, .92), V(.90, -.48, .66), V(.98, -.58, .50)),                  # tay gay, dai
    "c3": (V(.44, -.10, 1.26), V(.68, -.14, .90), V(.62, -.34, .64), V(.54, -.48, .50)),
    "c4": (V(-.44, -.36, 1.28), V(-.52, -.50, .94), V(-.76, -.66, .64), V(-.96, -.78, .54)),              # tay vuot den ben phai
}
# vu khi: tam tay nam, huong luoi (chuan hoa trong kit), huong canh sac
SWORD = {"r1": (V(-2.24, -1.02, 2.10), V(-.76, -.14, -.63)), "r2": (V(-2.00, -1.60, 1.77), V(.76, -.34, -.38)), "l2": (V(2.93, -.54, 1.06), V(.42, -.26, -.87))}
SWORD_LEN = 1.68                                          # tu tam tay nam toi mui dao
GAY_LEN = .88                                             # dao gay cua tay l2: luoi ban rong, mui gay cheo
SHIELD = dict(c=V(1.98, -1.34, 1.44), n=V(.58, -.812, .06), h=2.56, w=1.22)      # thiet thuan lon: tam, phap tuyen mat truoc, cao (ke ca gai), rong
SHELL = dict(c=V(0, .06, 1.69), rx=1.40, y0=-1.39, y1=1.52, top=_m(0, -.10, 3.40), rim_side=1.70, rear=_m(0, 1.46, 1.74), hood=_m(0, -1.46, 2.66))
# dau to hon nguoi thuong 1.25 lan, gao het, ham ha to
HEAD = dict(c=V(0, -1.66, 1.86), chin=V(.02, -1.70, 1.50), crown=V(0, -1.50, 2.18), neck=V(0, -1.18, 1.68), look=V(0, -.97, -.22), k=1.25)
# vanh mai (khep kin, tu sau -> trai boss -> truoc -> phai). Truoc: vien kim loai hinh chu W (HOOD o giua, TRIM_L / TRIM_R hai ben). Mat mai = mai(s, t) trong bo_dung.py
RIM = tuple(_m(*p) for p in (V(0, 1.46, 1.74), V(.42, 1.34, 1.84), V(.80, 1.02, 1.98), V(1.05, .55, 2.16), V(1.10, .15, 2.45), V(1.0, -.25, 2.67), V(.85, -.62, 2.50), V(.62, -.95, 2.22), V(.436, -1.14, 2.02),
       V(.32, -1.32, 2.38), V(0, -1.42, 2.62), V(-.32, -1.32, 2.36), V(-.436, -1.14, 1.97), V(-.60, -1.02, 2.22), V(-.79, -.80, 2.31), V(-.97, -.50, 2.02), V(-1.08, -.10, 2.08), V(-1.10, .25, 2.18),
       V(-1.05, .55, 2.16), V(-.80, 1.02, 1.98), V(-.42, 1.34, 1.84)))
HOOD = tuple(_m(*p) for p in (V(-.436, -1.14, 1.97), V(-.43, -1.36, 2.32), V(-.25, -1.50, 2.60), V(0, -1.54, 2.69), V(.23, -1.50, 2.59), V(.38, -1.34, 2.32), V(.436, -1.14, 2.02)))      # mep truoc mu trum
TRIM_L = RIM[8:4:-1][::1]
TRIM_R = RIM[12:16]
BAND = tuple(_m(*p) for p in (V(-.10, -1.50, 2.69), V(-.04, -1.12, 3.02), V(.06, -.62, 3.32), V(.10, -.20, 3.44)))        # dai kim loai cham hoa van, rong ~.24, tu mu trum len dinh mai
DAGGER = {}                                                # ban 3 khong con dao cam tren mai (theo ref/v3_the.png)
BODY = dict(c=V(0, .05, 1.54), r=V(1.0, 1.18, .50))
TAIL = tuple(V(x, y * 1.05, z * .86 - .07) for x, y, z in (V(0, 1.10, 1.52), V(0, 1.34, 1.30), V(.01, 1.52, 1.06), V(.03, 1.66, .82), V(.05, 1.84, .56)))
RAG = [(-1.18, -.55), (-1.22, .15), (-1.0, .88), (0, 1.30), (1.0, .88), (1.22, .15), (1.18, -.45), (0, -1.20)]     # (x, y) moc cua 8 mang gie duoi vanh mai
RAG_Z = (1.65, 1.02)                                       # cao do dau va cuoi mang gie
RED = (V(-.60, -1.02, 1.58), V(-.68, -1.12, 1.24), V(-.72, -1.18, .90), V(-.70, -1.22, .56))        # dai vai do
TEAL = (V(.56, -1.12, 1.58), V(.60, -1.22, 1.24), V(.58, -1.28, .88))                              # dai vai xanh co vay


def bones():
    """[(ten, cha, dau, duoi)]"""
    B = [("root", None, V(0, 0, 0), V(0, 0, .35)), ("body", "root", V(0, .05, 1.40), V(0, .05, 1.80)), ("shell", "body", V(0, .10, 1.80), V(0, .10, 2.5)),
         ("belly", "body", V(0, .05, 1.40), V(0, .05, 1.0)), ("neck", "body", HEAD["neck"], V(0, -1.42, 1.80)), ("head", "neck", V(0, -1.42, 1.80), V(0, -1.72, 1.88))]
    p = "body"
    for i, (a, b) in enumerate(zip(TAIL, TAIL[1:])): B.append(("tail_%02d" % (i + 1), p, a, b)); p = "tail_%02d" % (i + 1)
    for k, q in LEG.items():
        p = "body"
        for n, a, b in zip(("01", "02", "03", "foot"), q, q[1:]): B.append(("leg_%s_%s" % (k, n), p, a, b)); p = "leg_%s_%s" % (k, n)
    for k, q in ARM.items():
        p = {"f": "neck", "c": "belly"}.get(k[0], "body")
        for n, a, b in zip(("upper", "lower", "hand"), q, q[1:]): B.append(("arm_%s_%s" % (k, n), p, a, b)); p = "arm_%s_%s" % (k, n)
    for k, (c, d) in SWORD.items(): B.append(("weapon_" + k, "arm_%s_hand" % k, c, tuple(x + y * .5 for x, y in zip(c, d))))
    c = SHIELD["c"]; B.append(("shield", "arm_l1_hand", c, (c[0], c[1], c[2] + .5)))
    for n, Q in (("red", RED), ("teal", TEAL)):
        p = "body"
        for i, (a, b) in enumerate(zip(Q, Q[1:])): B.append(("cloth_%s_%02d" % (n, i + 1), p, a, b)); p = "cloth_%s_%02d" % (n, i + 1)
    for i, (x, y) in enumerate(RAG): B.append(("rag_%02d" % (i + 1), "body", V(x, y, RAG_Z[0]), V(x, y, RAG_Z[1])))
    B.append(("jaw", "head", V(0, -1.50, 1.78), V(0, -1.78, 1.56)))        # ham duoi: dong tac gao
    return B
