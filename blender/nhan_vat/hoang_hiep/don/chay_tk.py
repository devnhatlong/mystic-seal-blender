from buoc_di import song
from cam_vu_khi import muon
GHI = "Chay vua cam kiem va khien 4.2 m/giay (lap, 2 buoc): khien che ben trai nguc, kiem keo thap phia sau ben phai; chan, hong, nhip lay tu tay_khong_chay. File do may sinh, muon chinh thi sua don/chay_tk.py roi chay: python chay.py thiet_ke_don.py chay"
n = 22          # chan trai cham dat o khung 0, chan phai o khung 11
THAN = muon("tay_khong_chay", "Chay",
    spine_03=song(n, (2, 0, 0, .7, 4.5), (0, -1.5, 16), (-6, 4.5, 21.5)), spine_05=song(n, (1, 0, 0, .8, 5), (0, -.6, 17), (-7, 3, .5)),
    canh_r=song(n, (-36, 9.5, 2), (13.5, 2, 13.5, -1, 6.5), (-35, 2, 11.5), (36, 3, 3.7, -2, 5)), ban_r=song(n, (-60, 1.5, 4), (-19, 1.5, 8), (-33, 1.5, 0, -1.5, 5.5)),
    canh_l=song(n, (8, -7, 1.5), (26, 1.5, 1.5, -1, 6), (-6, -3, 2), (96, -4, 3, 2.5, 6.5)), ban_l=song(n, (82, 2, 4), (0,), (0,)), khien=song(n, (-5, -1.5, 5, 1.5, 4), (0, 1.5, 19), (0, 2, 4)))
