from khung import V
GHI = "Giu khien do don (lap 4 giay): ha trong tam, khien che tu cam toi goi, kiem thu sat hong phai. File do may sinh, muon chinh thi sua don/do_khien_tk.py roi chay: python chay.py thiet_ke_don.py do_khien"
n = 120
_n = lambda a, b: [(0, a), (30, b), (60, a), (90, b), (n, a)]          # tho: hai nhip moi vong
THAN = dict(ten="DoKhien", n=n, tien=0, lap=True, pha=dict(giu=(0, n)),
    hong=_n((.010, -.045, -.075), (.012, -.043, -.069)),
    pelvis=_n((4, 0, -10), (4, 0, -10.5)), spine_01=_n((5, 0, -4), (4.5, 0, -4)), spine_03=_n((4, 0, -5), (3, 0, -5)), spine_05=_n((3, 0, -3), (1.8, 0, -3)),
    neck_01=_n((-3, 0, 10), (-2.5, 0, 10)), head=_n((-5, 0, 11), (-4.2, 0, 11)), clavicle_l=_n((0, -5, -8), (0, -6, -8)), clavicle_r=_n((0, 0, 4), (0, .8, 4)),
    tay_l=_n((-.050, -.345, .020), (-.050, -.343, .026)), khuyu_l=[(0, (.75, -.10, -.75)), (n, (.75, -.10, -.75))], khien=[(0, (-4, 12, 4)), (n, (-4, 12, 4))], khien_tay=[(0, 0.), (n, 0.)],
    tay_r=_n((-.155, -.120, -.405), (-.156, -.122, -.398)), khuyu_r=[(0, (-.45, .85, -.2)), (n, (-.45, .85, -.2))], luoi=_n((.10, -.86, .50), (.10, -.85, .52)))
MOC = None
