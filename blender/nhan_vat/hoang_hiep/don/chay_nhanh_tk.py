from buoc_di import song
from cam_vu_khi import muon
GHI = "Chay nuoc rut cam kiem va khien 6.5 m/giay (lap, 2 buoc): nguoi lao ve truoc, hai tay danh het da nhu chay nuoc rut that, tay kiem gap khuyu, khien thu sat suon trai; chan, hong, nhip lay tu tay_khong_chay_nhanh. File do may sinh, muon chinh thi sua don/chay_nhanh_tk.py roi chay: python chay.py thiet_ke_don.py chay_nhanh"
n = 18; B = 16.3          # chan trai cham dat o khung 0, chan phai o khung 9; B: nhip than, tay cua ban tay khong; kiem nang nen tay phai tre them nua khung
THAN = muon("tay_khong_chay_nhanh", "ChayNhanh",
    spine_01=song(n, (8.5, 0, 0, .7, 3.5), (0, -2.4, 12), (0, 7, 15.6)), spine_03=song(n, (7, 0, 0, .7, 4), (0, -2.0, 12.6), (-3, 10, 15.9)), spine_05=song(n, (4, 0, 0, .6, 4.5), (0, -.8, 13.5), (-2, 8, 16.4)),
    canh_r=song(n, (-8, 37, B + .6), (22, -3, B, -2, B + 5.5), (-10, 10, B + .8, -3.5, B + 5.5), (88, 8, B + 2, 5, B + .5)), ban_r=song(n, (-28, 7, B + 2.2), (-6, 5, B + 11), (-22, 6, B + 11)),
    canh_l=song(n, (8, -21, B + .3), (28, 3.5, B - 1, 2, 13), (-4, -6, B + .5), (105, 8, B + .3, -2, B + 5)), ban_l=song(n, (82, 2, B + 3), (0,), (0,)), khien=song(n, (-18, -5, B + .8, 1, 3), (0, 1.5, 14.5), (0, -3, B + 1)))
