"""python chay.py xem_the.py ten_the [ten_the2 ...]: anh dat xam cua nguoi mac dinh o cac tu the trong khung.py, ba goc nhin."""
import sys; from bo_dung import *
Z = np.load(os.path.join(HERE, "..", "nguoi_mac_dinh", "mau_than.npz"))
def than(T, x=0.):
    G = giai(T); P = np.zeros_like(Z["V"])
    for j, n in enumerate(Z["ten"]): w = Z["W"][:, j:j + 1]; R, p = G[str(n)]; P += w * ((Z["V"] - GOC[str(n)]) @ R.T + p)
    return P + V(x, 0, 0), G
if __name__ == "__main__":
    A = sys.argv[sys.argv.index("--") + 1:]; s = reset(); m = Nut("dat").xong((.42, .36, .31), .7); k2 = Nut("kiem").xong((.25, .27, .3), .4, 1.); k3 = Nut("khien").xong((.25, .05, .04), .7)
    for i, t in enumerate(A):
        P, G = than(THE[t], 1.5 * i); o = mesh("than", P, Z["F"].tolist(), m); [setattr(p, "use_smooth", True) for p in o.data.polygons]; X = V(1.5 * i, 0, 0)
        R, p = G["sword_r"]; f = lambda q: p + R @ (q - GOC["sword_r"]) + X; h = KIEM["huong"]; c = KIEM["chan_kiem"]
        if "luoi" in THE[t]: tube("k", [f(c - h * .25), f(c)], .014, 8, mat=k3); tube("k", [f(c), f(c + h * .72)], .012, 6, mat=k2); tube("k", [f(c), f(c + h * .006)], .038, 12, mat=k2)
        if "khien" in THE[t]: R, p = G["shield_l"]; c = KHIEN["c"]; n = KHIEN["n"]; f = lambda q: p + R @ (q - GOC["shield_l"]) + X; tube("k", [f(c - n * .01), f(c + n * .01)], .26, 32, mat=k3)
        d = [(float((G[a + "_" + b][0] @ V(0, 0, 0) + G[a + "_" + b][1])[2])) for a in ("calf", "ball") for b in "lr"]; print(t, "goi l r, uc l r:", np.round(d, 3), "co tay dat:", {b: np.round(G["hand_" + b][1], 3).tolist() for b in "lr"})
    import bo_dung as B; w = 1.5 * len(A) + .2; cx = .75 * (len(A) - 1)
    tam = bpy.data.objects.new("san", bpy.data.meshes.new("san")); tam.data.from_pydata([(-3, -3, 0), (9, -3, 0), (9, 3, 0), (-3, 3, 0)], [], [(0, 1, 2, 3)]); s.collection.objects.link(tam); tam.data.materials.append(Nut("san").xong((.12, .13, .11), .9))
    for n, d in (("truoc", (0, -1, .10)), ("ben_phai", (-1, -.12, .10)), ("cheo", (-.7, -1, .25)), ("sau", (.2, 1, .12))):
        if n == "ben_phai" and len(A) > 1: continue
        shoot("the_" + n, center=(cx, 0, .85), width=max(w, 2.) if n != "ben_phai" else 2., dir=d, px=1500 if len(A) > 1 else 700, compare=False)
