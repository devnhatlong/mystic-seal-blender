from buoc_di import song
from cam_vu_khi import muon
GHI = "Chay vua cam kiem va khien 4.2 m/giay (lap, 2 buoc): nguoi do ve truoc, tay kiem gap khuyu danh manh theo buoc chan trai, luoi kiem chech len phia truoc ben phai, khien ap suon trai danh nguoc lai; chan, hong, nhip lay tu tay_khong_chay. File do may sinh, muon chinh thi sua don/chay_tk.py roi chay: python chay.py thiet_ke_don.py chay"
n = 22          # chan trai cham dat o khung 0, chan phai o khung 11. Kiem nang nen tay phai tre hon tay khong nua khung, co tay tre them
THAN = muon("tay_khong_chay", "Chay",
    spine_01=song(n, (7.5, 0, 0, .8, 4), (0, -2.0, 15), (0, 5, 21)), spine_03=song(n, (6.5, 0, 0, .9, 4.5), (0, -1.5, 16), (-3, 8, 21.5)), spine_05=song(n, (4, 0, 0, .9, 5), (0, -.6, 17), (-2, 7, 0)),
    canh_r=song(n, (-12, 31, 1), (22, -3, 1, -1.5, 6.5), (-10, 10, 1, -3, 6.5), (84, 9, 2, 3, 8.3)), ban_r=song(n, (-28, 6, 3), (-6, 4, 13), (-22, 5, 13)),
    canh_l=song(n, (4, -16, 1), (24, 3, 1, -1.5, 6.5), (-4, -5, 1), (102, 6, 1, -2, 8)), ban_l=song(n, (82, 2, 4), (0,), (0,)), khien=song(n, (-17, -4, 1.5, 1.5, 4), (0, 1.5, 19), (0, -3, 2)))
