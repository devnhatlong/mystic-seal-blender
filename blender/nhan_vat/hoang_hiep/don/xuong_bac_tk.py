from buoc_di import song
from cam_vu_khi import muon
GHI = "Di xuong cau thang cam kiem va khien (lap, 2 buoc): chan, hong, nhip lay tu tay_khong_xuong_bac. File do may sinh, muon chinh thi sua don/xuong_bac_tk.py roi chay: python chay.py thiet_ke_don.py xuong_bac"
n = 30          # chan trai cham bac o khung 0, chan phai o khung 15; kiem ha thap phia truoc ben phai theo chieu doc xuong, nay nhe sau moi lan cham; khien lech trai de mat nhin thay bac
THAN = muon("tay_khong_xuong_bac", "XuongBac",
    spine_03=song(n, (-1, 0, 0, .7, 4), (0, -1.6, 27), (-3, 2.2, 1.5)), spine_05=song(n, (-.5, 0, 0, .5, 4.5), (0, -.8, 27), (-2, 1.4, 2)),
    canh_r=song(n, (-3, 5, 2.4), (22, 1.5, 25, 2, 4.5), (5, 2, 3), (30, 3, 5, 3, 5)), ban_r=song(n, (-16, 1.5, 6), (-5, 2, 18), (-20, 3, 18, 1.8, 6)),
    canh_l=song(n, (2, -3, 3), (28, 1, 10, 1.5, 4.5), (-6, -2, 3), (86, -2.5, 5, 2.5, 4.5)), ban_l=song(n, (82, 2, 6), (0,), (0,)), khien=song(n, (-6, -1.5, 7, 1.4, 5), (0, 1.5, 26), (0, 1.5, 6)))
