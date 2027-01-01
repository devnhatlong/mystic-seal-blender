from buoc_di import song
from cam_vu_khi import muon
GHI = "Chay len cau thang cam kiem va khien, moi buoc ba bac (lap, 2 buoc): nguoi do ve truoc, tay kiem gap khuyu danh manh theo buoc chan trai, khien ap suon trai; chan, hong, nhip lay tu tay_khong_chay_len_bac. File do may sinh, muon chinh thi sua don/chay_len_bac_tk.py roi chay: python chay.py thiet_ke_don.py chay_len_bac"
n = 18          # chan trai dat len bac o khung 0, chan phai o khung 9
THAN = muon("tay_khong_chay_len_bac", "ChayLenBac",
    spine_01=song(n, (8, 0, 0, .8, 5), (0, -2, 12), (0, 6, 17)), spine_03=song(n, (6, 0, 0, .8, 5.3), (0, -1.5, 13), (-3, 9, 17.4)), spine_05=song(n, (3, 0, 0, .7, 5.6), (0, -.6, 14), (-2, 7.5, 17.7)),
    canh_r=song(n, (-4, 32, .4), (22, -3, .4, -1.5, 5.5), (-10, 10, .5, -3, 5.5), (86, 9, 1.5, 3, 7)), ban_r=song(n, (-26, 6, 2.2), (-6, 4, 10.5), (-22, 5, 10.5)),
    canh_l=song(n, (21, -15, .4), (28, 3, .4, 2, 15), (-4, -5, .5), (104, 6, .5, -2, 6.5)), ban_l=song(n, (82, 2, 3), (0,), (0,)), khien=song(n, (-9, -4, 1, 1.5, 3), (0, 1.5, 15.5), (0, -3, 1.5)))
