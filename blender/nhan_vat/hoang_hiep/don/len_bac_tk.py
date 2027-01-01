from buoc_di import song
from cam_vu_khi import muon
GHI = "Di len cau thang cam kiem va khien (lap, 2 buoc): chan, hong, nhip lay tu tay_khong_len_bac. File do may sinh, muon chinh thi sua don/len_bac_tk.py roi chay: python chay.py thiet_ke_don.py len_bac"
n = 32          # chan trai cham bac o khung 0, chan phai o khung 16; mui kiem ngang, chech ra ben phai de khong quet vao bac phia truoc; tay kiem nang nen danh it va tre hon than 1-2 khung, co tay tre nua
THAN = muon("tay_khong_len_bac", "LenBac",
    spine_03=song(n, (1.2, 0, 0, .7, 4.5), (0, -1.6, 11), (-3, 2.2, 1.5)), spine_05=song(n, (0,), (0, -.6, 12), (-2, 1.5, 2)),
    canh_r=song(n, (7, 6.5, 2.5), (19, 0, 0, 1.4, 9.5), (-5, 2, 3), (52, 4, 5.5, -2, 4)), ban_r=song(n, (-14, 2, 6), (-10, 2, 19), (-7, 3, 20, -1.2, 5)),
    canh_l=song(n, (9, -3.5, 4), (26, 0, 0, 1.2, 9.5), (-6, -2, 3), (86, -3, 5, 2, 3.5)), ban_l=song(n, (82, 2, 6), (0,), (0,)), khien=song(n, (-13, -1.5, 15, 1.2, 5), (0, 1.5, 28), (0, 1.5, 6)))
