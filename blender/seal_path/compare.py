"""python compare.py <thu muc render> <so anh...> : ghep render (trai) voi anh tham khao pic/ (phai) -> cmp_XX.png"""
import sys, os
from PIL import Image
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for n in map(int, sys.argv[2:]):
    im = Image.new("RGB", (1920, 540))
    for f, x in ((os.path.join(sys.argv[1], "%02d.png" % n), 0), (os.path.join(R, "pic", "%d.png" % n), 960)):
        im.paste(Image.open(f).convert("RGB").resize((960, 540)), (x, 0))
    im.save(os.path.join(sys.argv[1], "cmp_%02d.png" % n))
