"""Chup toc (parts/toc.blend) tren tuong ban than: da CC0 toi lai o chan toc, chi tu nguc tro len.  python chay.py xem_toc.py [goc | the | so] [px]  -> anh/toc/*.png"""
import sys, glob
from bo_dung import *
DOI = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []; PX = next((int(a) for a in DOI if a.isdigit()), 760); reset()
import runpy; THE.update({k: v for k, v in runpy.run_path(os.path.join(HERE, "..", "samurai", "khung.py"))["THE"].items() if k not in THE})          # cac the thu cua samurai
Z = np.load(os.path.join(HERE, "mau_than.npz")); G = os.path.join(HERE, "nguon"); TEN = [str(x) for x in Z["ten"]]; V, F, U, W = Z["V"].astype(float), Z["F"], Z["UV"].reshape(-1, 4, 2), Z["W"]


def vat(t, V, F, U, anh, nham=.55, alpha=False, W=None, toi=None):
    dung = np.unique(F); m = -np.ones(len(V), int); m[dung] = np.arange(len(dung)); FF = [f[:3] if f[2] == f[3] else f for f in m[F].tolist()]; L = [c for f, q in zip(FF, U) for c in q[:len(f)]]; n = Nut(t); im = n.add("ShaderNodeTexImage"); im.image = bpy.data.images.load(anh); n.t.links.new(n.add("ShaderNodeTexCoord").outputs["UV"], im.inputs[0]); c = im.outputs[0]
    if toi is not None: c = n.mix(c, (.022, .016, .013), n.attr("toi"))
    mt = n.xong(c, nham); p = next(x for x in n.t.nodes if x.type == "BSDF_PRINCIPLED")
    if alpha: n.t.links.new(im.outputs[1], p.inputs["Alpha"])
    o = mesh(t, V[dung], FF, mt, uv=np.array(L))
    if toi is not None: paint(o, "toi", toi[dung])
    return set_weights(o, TEN, W[dung]) if W is not None else rigid(o, "head")


k = (V[F][:, :, 2] > 1.385).all(1) & (np.abs(V[F][:, :, 0]) < .215).all(1)
toc = load_part("toc"); toi = None
if toc:          # toi da dau duoi lop toc
    B = BVHTree.FromPolygons(verts(toc[0]).tolist(), [p.vertices[:] for p in toc[0].data.polygons][:1000]); q = V[:, 2] > 1.57; toi = np.zeros(len(V)); nn = chuan = lambda v: v / np.linalg.norm(v); c = A3(0, -.012, 1.683)
    for i in np.nonzero(q)[0]: d = nn(V[i] - c); h = B.ray_cast(Vector(V[i] - d * .002), Vector(d), .05); toi[i] = .85 if h[0] is not None else 0.
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
    for _ in range(2): A = np.zeros(len(V)); n_ = np.zeros(len(V)); np.add.at(A, E[:, 0], toi[E[:, 1]]); np.add.at(A, E[:, 1], toi[E[:, 0]]); np.add.at(n_, E.ravel(), 1); toi = .5 * toi + .5 * A / np.maximum(n_, 1)
than = vat("_than", V, F[k], U[k], G + r"\skins\young_caucasian_male\young_lightskinned_male_diffuse.png", W=W, toi=toi if toi is not None else np.zeros(len(V)))
vat("_mat", Z["mat_V"], Z["mat_F"], Z["mat_UV"].reshape(-1, 4, 2), G + r"\eyes\materials\brown_eye.png", .1, True); vat("_may", Z["may_V"], Z["may_F"], Z["may_UV"].reshape(-1, 4, 2), glob.glob(G + r"\eyebrows\eyebrow009\*.png")[0], .8, True); vat("_mi", Z["mi_V"], Z["mi_F"], Z["mi_UV"].reshape(-1, 4, 2), glob.glob(G + r"\eyelashes\eyelashes01\*.png")[0], .8, True)
C = (0, .0, 1.655)
if "so" in DOI:          # do: duoi toc va soi xoa co dam vao da trong cac tu the khong
    rig = khung_xuong(); o = toc[0]; P = verts(o)
    for t in ("goc", "mau", "sam_dung", "sam_thu", "sam_ngoi", "chay", "gio_cao"):
        Gx = giai(THE[t]); ten = [g.name for g in o.vertex_groups]; Wt = doc_trong_so(o, ten)
        def da(P, W, ten): return sum(W[:, j:j + 1] * ((P - GOC[n]) @ Gx[n][0].T + Gx[n][1]) for j, n in enumerate(ten))
        Vb = da(V, W, TEN); T = np.concatenate([F[k][:, [0, 1, 2]], F[k][:, [0, 2, 3]]]); T = T[T[:, 0] != T[:, 2]]; B = BVHTree.FromPolygons(Vb.tolist(), T.tolist()); Q = da(P, Wt, ten); sau = np.array([(lambda r: (np.array(p) - np.array(r[0])) @ np.array(r[1]))(B.find_nearest(Vector(p))) for p in Q]); d = Wt[:, ten.index("head")] < .999
        print("THE %-9s duoi: %4d/%d dinh trong da, sau nhat %.1f mm | dau: %4d dinh trong da, sau nhat %.1f mm" % (t, (sau[d] < 0).sum(), d.sum(), -sau[d].min() * 1000, (sau[~d] < -.0005).sum(), -sau[~d].min() * 1000))
elif "lo" in DOI:          # soi mot cho hong: cheo trai, cao
    for n, d, c in (("lo1", (1, -.5, .2), (.03, -.08, 1.76)), ("lo2", (.8, -1, .5), (.03, -.08, 1.76)), ("lo3", (-.8, -1, .5), (-.03, -.08, 1.76))): shoot("toc/" + n, px=PX, center=c, width=.11, dir=d, the="goc")
elif "the" in DOI:
    for t in ("sam_thu", "sam_ngoi", "chay", "gio_cao"):
        for n, d in (("ben", (1, .25, .1)), ("sau", (-.5, 1, .25))): shoot("toc/the_%s_%s" % (t, n), px=PX, center=(0, .03, 1.60), width=.42, dir=d, the=t, theo="spine_05")
else:
    for n, d, c, w in (("truoc", (0, -1, 0), C, .36), ("cheo", (-.6, -1, .08), C, .36), ("cheo2", (.6, -1, .12), C, .36), ("ben", (-1, 0, 0), (0, .02, 1.63), .40), ("ben2", (1, 0, 0), (0, .02, 1.63), .40), ("sau", (0, 1, .05), (0, 0, 1.62), .42), ("sau2", (.6, 1, .25), (0, .02, 1.62), .42), ("tren", (0, -.5, 1), (0, 0, 1.70), .34), ("chan_toc", (.12, -1, .1), (.01, -.1, 1.735), .15), ("tai", (-1, -.35, 0), (0, -.02, 1.68), .17), ("gay", (.35, 1, .1), (0, .05, 1.60), .2), ("gay2", (0, 1, .15), (0, .05, 1.67), .16)): shoot("toc/" + n, px=PX, center=c, width=w, dir=d, the="goc")
