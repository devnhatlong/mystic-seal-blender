from buoc_di import song
from cam_vu_khi import muon
GHI = "Chay xuong cau thang cam kiem va khien, moi buoc ba bac (lap, 2 buoc): hai tay dang ra giu thang bang, tay kiem gap khuyu cho mui kiem khoi cham bac, khien ben trai; chan, hong, nhip lay tu tay_khong_chay_xuong_bac. File do may sinh, muon chinh thi sua don/chay_xuong_bac_tk.py roi chay: python chay.py thiet_ke_don.py chay_xuong_bac"
n = 18          # chan trai cham bac o khung 0, chan phai o khung 9
THAN = muon("tay_khong_chay_xuong_bac", "ChayXuongBac",
    spine_01=song(n, (3, 0, 0, .8, 3.2), (0, -2, 11.5), (0, 5.5, 16.5)), spine_03=song(n, (2.5, 0, 0, .7, 3.7), (0, -1.6, 12.5), (-3, 7.5, 17)), spine_05=song(n, (1.5, 0, 0, .5, 4.2), (0, -.8, 13.5), (-2, 6.5, 17.4)),
    canh_r=song(n, (-10, 23, .4), (28, -3, 16, 3, 3.6), (-12, 8, .5, -3, 4), (82, 7, 1.5, -5, 3)), ban_r=song(n, (-26, 5, 2.2), (-6, 4, 10.5), (-20, 5, 10.5)),
    canh_l=song(n, (6, -15, .4), (31, 3, .4, 2.5, 3.6), (-5, -4, .5), (100, 5, .5, -4, 3)), ban_l=song(n, (82, 2, 3), (0,), (0,)), khien=song(n, (-15, -3, 1, 1.5, 3), (0, 1.5, 15.5), (0, -3, 1.5)))
