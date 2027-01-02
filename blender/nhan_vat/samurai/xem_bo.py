"""python chay.py xem_bo.py <the> <bo_phan,...|tat_ca> [goc nhin ...]: chup cac bo phan da luu trong parts/ cung nguoi dat xam o mot tu the -> anh/bo_<the>_<goc>.png"""
import sys; from om_nguoi import *
A = sys.argv[sys.argv.index("--") + 1:]; the, bp = A[0], A[1]; goc = A[2:] or ["front", "tq", "rear"]; reset(); import bo_dung as B
nguoi(); ds = [f[:-6] for f in sorted(os.listdir(PARTS)) if f.endswith(".blend")] if bp == "tat_ca" else bp.split(","); [load_part(b) for b in ds]
for g in goc: shoot("bo_%s_%s" % (the, g), g, the=the, compare=False, px=1000)
