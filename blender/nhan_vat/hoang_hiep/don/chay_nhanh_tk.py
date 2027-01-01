from buoc_di import song
from cam_vu_khi import muon
GHI = "Chay nuoc rut cam kiem va khien 6.5 m/giay (lap, 2 buoc): khien thu sat nguoi, kiem keo dai phia sau ben phai; chan, hong, nhip lay tu tay_khong_chay_nhanh. File do may sinh, muon chinh thi sua don/chay_nhanh_tk.py roi chay: python chay.py thiet_ke_don.py chay_nhanh"
n = 18; B = 16.3          # chan trai cham dat o khung 0, chan phai o khung 9; B: nhip than, tay cua ban tay khong
THAN = muon("tay_khong_chay_nhanh", "ChayNhanh",
    spine_03=song(n, (2, 0, 0, .6, 4), (0, -2.0, 12.6), (-6.5, 6, 15.9)), spine_05=song(n, (.5, 0, 0, .5, 4.5), (0, -.8, 13.5), (-7, 4, 16.6)),
    canh_r=song(n, (-38.5, 10.5, B + 1.3), (14, 2.3, 8.3, -1, 5), (-34, 3, 6.3), (31, 3.5, 2.9, -2, 3.5)), ban_r=song(n, (-60, 1.5, 4), (-19, 1.5, 7), (-33, 2, B, -1.5, 4)),
    canh_l=song(n, (16, -9, B + 1), (26, 1.5, B + 1, -1, B + 5.5), (-4, -3, B + 1.5), (104, -5, B + 2, 3, B + 6)), ban_l=song(n, (82, 2, B + 3), (0,), (0,)), khien=song(n, (-4, -3, 13, 1, 3), (0, 1.5, 14.5), (0, 2, 2)))
