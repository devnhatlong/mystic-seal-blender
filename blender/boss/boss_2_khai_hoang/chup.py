"""Chup boss_2_khai_hoang.blend da ghep, khong sua va khong luu file.
Chay:  python chay.py chup.py --goc=the,rear [--khung=0,45,90] [--tam=x,y,z --rong=met] [--huong=x,y,z] [--px=1000] [--chi=dau_,nguc_] [--ra=thu_muc] [--ten=tien_to]
--goc: ten goc trong VIEW cua bo_dung.py. --tam/--rong/--huong: chup can canh. --chi: chi hien vat co tien to nay. Khong co --ra thi luu vao anh/."""
from bo_dung import *
A = dict(x[2:].split("=", 1) for x in sys.argv if x.startswith("--") and "=" in x); so = lambda k: tuple(float(v) for v in A[k].split(",")) if k in A else None


def main():
    bpy.ops.wm.open_mainfile(filepath=os.path.join(HERE, "boss_2_khai_hoang.blend")); s = bpy.context.scene; ra = A.get("ra", ANH); os.makedirs(ra, exist_ok=True)
    phong_to(s.objects["Armature"], [o for o in s.objects if o.type == "MESH" and o.parent == s.objects["Armature"]], 1)          # goc may va --tam/--rong tinh theo so do goc trong khung.py
    chi = [o for o in s.objects if o.type == "MESH" and o.name.startswith(tuple(A["chi"].split(",")))] if "chi" in A else None
    for k in (int(v) for v in A.get("khung", "0").split(",")):
        s.frame_set(k)
        for g in A.get("goc", "the").split(","): shoot(os.path.join(ra, "%s_%s_%03d" % (A.get("ten", "chup"), g, k)), g, int(A.get("px", 1000)), center=so("tam"), width=float(A["rong"]) if "rong" in A else None, dir=so("huong"), only=chi)


if __name__ == "__main__": main()
