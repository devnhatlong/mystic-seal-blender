from buoc_di import song
from cam_vu_khi import muon
GHI = "Di bo cam kiem va khien 1.4 m/giay (lap, 2 buoc): chan, hong, nhip lay tu tay_khong_di. File do may sinh, muon chinh thi sua don/di_tk.py roi chay: python chay.py thiet_ke_don.py di"
n = 32          # chan trai cham dat o khung 0, chan phai o khung 16; kiem nang nen tay phai danh nua bien do va tre hon than 1-2 khung, co tay tre nua
THAN = muon("tay_khong_di", "Di",
    spine_03=song(n, (1, 0, 0, .5, 4), (0, -1.4, 25), (-3, 3.0, 1)), spine_05=song(n, (.5,), (0, -.6, 26), (-2, 1.8, 1.5)),
    canh_r=song(n, (-4.5, 8, 2.4), (17, 0, 0, 1.2, 10), (5, 2.5, 3), (26, 3, 5.5, -1.5, 4)), ban_r=song(n, (-16, 1.5, 6), (-5.5, 2.5, 19), (-24, 4.5, 19, -1.2, 5)),
    canh_l=song(n, (2, -4, 3), (25, 0, 0, 1, 10), (-6, -2, 3), (86, -3, 5, 2, 3.5)), ban_l=song(n, (82, 2, 6), (0,), (0,)), khien=song(n, (-8, -1.5, 7, 1.2, 5), (0, 1.5, 28), (0, 1.5, 6)))
