from buoc_di import song
from cam_vu_khi import muon
GHI = "Chay xuong cau thang cam kiem va khien, moi buoc ba bac (lap, 2 buoc): khien che ben trai nguc, kiem dua ra ngoai ben phai cho khoi cham bac; chan, hong, nhip lay tu tay_khong_chay_xuong_bac. File do may sinh, muon chinh thi sua don/chay_xuong_bac_tk.py roi chay: python chay.py thiet_ke_don.py chay_xuong_bac"
n = 18          # chan trai cham bac o khung 0, chan phai o khung 9
THAN = muon("tay_khong_chay_xuong_bac", "ChayXuongBac",
    spine_03=song(n, (1, 0, 0, .7, 3.7), (0, -1.6, 12.5), (-5, 4, 17)), spine_05=song(n, (.5, 0, 0, .5, 4.2), (0, -.8, 13.5), (-6, 3, .2)),
    canh_r=song(n, (-26, 11, 1.2), (24, 3, 11, 2, 3.5), (-28, 2, 9), (48, 5, 2.5, -3, 3)), ban_r=song(n, (-60, 1.5, 3), (-19, 2, 5), (-33, 1.5, 0, -1.5, 4.5)),
    canh_l=song(n, (8, -8, 1), (33, 3, 1, 2, 3.5), (-8, -3, 1.5), (94, -5, 2, -3, 3)), ban_l=song(n, (82, 2, 3), (0,), (0,)), khien=song(n, (-5, -1.5, 4, 1.5, 3), (0, 1.5, 15.5), (0, 2, 3)))
