from buoc_di import song
from cam_vu_khi import muon
GHI = "Chay len cau thang cam kiem va khien, moi buoc ba bac (lap, 2 buoc): khien che ben trai nguc, kiem keo thap phia sau ben phai; chan, hong, nhip lay tu tay_khong_chay_len_bac. File do may sinh, muon chinh thi sua don/chay_len_bac_tk.py roi chay: python chay.py thiet_ke_don.py chay_len_bac"
n = 18          # chan trai dat len bac o khung 0, chan phai o khung 9
THAN = muon("tay_khong_chay_len_bac", "ChayLenBac",
    spine_03=song(n, (2.5, 0, 0, .7, 5.3), (0, -1.5, 13), (-6, 5, 17.4)), spine_05=song(n, (1, 0, 0, .6, 5.6), (0, -.6, 14), (-7, 3.5, .2)),
    canh_r=song(n, (-31, 13.5, 1.2), (15, 3, 11, -1, 5), (-28, 2, 9), (32, 3, 2.5, -2, 4)), ban_r=song(n, (-60, 1.5, 3), (-19, 2, 6), (-33, 1.5, 0, -1.5, 4.5)),
    canh_l=song(n, (25, -10, .8), (27, 2, 1, -1, 5), (-6, -3, 1.5), (100, -5, 2, 2.5, 5)), ban_l=song(n, (82, 2, 3), (0,), (0,)), khien=song(n, (-5, -1.5, 4, 1.5, 3), (0, 1.5, 15.5), (0, 2, 3)))
