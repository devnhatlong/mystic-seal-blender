import math; from buoc_di import song, buoc_bac
GHI = "Chay xuong cau thang tay khong, moi buoc ba bac, 3.2 m/giay ngang (lap, 2 buoc). File do may sinh, muon chinh thi sua don/tay_khong_chay_xuong_bac_tk.py roi chay: python chay.py thiet_ke_don.py tay_khong_chay_xuong_bac"
n = 18          # mot vong = 6 bac = 1.92 m ngang, xuong 1.20 m; chan trai cham bac o khung 0, chan phai o khung 9
TRU = .185          # ban chan cham bac hon 3 khung, ca hai chan roi bac gan 6 khung: moi buoc la mot cu nhay ngan xuong ba bac
DUI = [(0, 22.6), (.028, 25), (.056, 24.9), (.083, 25.4), (.111, 25.5), (.139, 25.1), (.165, 23.4), (.185, 21.6), (.215, 18.3), (.25, 14), (.29, 9.4), (.33, 6), (.37, 4.6), (.41, 5.5), (.45, 8.9), (.49, 14.6), (.53, 22.2), (.57, 30.6), (.61, 38.9), (.65, 46.2), (.69, 51.5), (.73, 54.5), (.77, 54.6), (.81, 51.7), (.85, 45.9), (.89, 37.6), (.925, 30), (.955, 24.7), (.98, 22.3)]
GOI = [(0, 33.3), (.028, 47), (.056, 55.7), (.083, 64.7), (.111, 73), (.139, 80.2), (.165, 84.7), (.185, 87.2), (.215, 93.1), (.25, 101), (.29, 107.7), (.33, 112), (.37, 114.7), (.41, 116.3), (.45, 116.5), (.49, 114.9), (.53, 110.9), (.57, 104.8), (.61, 96.8), (.65, 87.6), (.69, 77.7), (.73, 67.4), (.77, 57.3), (.81, 47.9), (.85, 39.5), (.89, 32), (.925, 27.5), (.955, 26.3), (.98, 27.7)]
BAN = [(0, 22.5), (.05, 11.5), (.09, 12.5), (.13, 21), (.185, 33), (.215, 41), (.25, 49), (.33, 74), (.4, 78), (.48, 64), (.56, 42), (.65, 24), (.74, 15), (.83, 14.5), (.91, 20), (.965, 23.5)]
THAN = dict(ten="TayKhong_ChayXuongBac", n=n, the="khong", lap=True, pha=dict(trai_cham=(0, 1), phai_cham=(9, 10)),
    hong=[(f / 2, (v[0], round(-.96 * f / n + v[1], 5), 0)) for f, v in song(2 * n, (-.012, .016, 4), (0, 0, 0, .006, 4))],          # khoa tung nua khung cho duong roi tu do khong bi lam tron
    pelvis=song(n, (1, 0, 0, 1.0, 2.6), (0, 3.5, 11.5), (3, -8, 16.5)), spine_01=song(n, (1.5, 0, 0, .8, 3.2), (0, -2, 11.5), (0, 5.5, 16.5)), spine_03=song(n, (1, 0, 0, .7, 3.7), (0, -1.6, 12.5), (-1.5, 6.5, 17)), spine_05=song(n, (.5, 0, 0, .5, 4.2), (0, -.8, 13.5), (0, 5.5, 17.4)),
    neck_01=song(n, (5.03, 0, 15.49, 0.66, 7.8), (-0.04, 0.46, 13.21), (-0.4, 3.9, 8.39)), head=song(n, (7.54, 0, 15.49, 0.99, 7.8), (-0.06, 0.69, 13.21), (-0.6, 5.85, 8.39)), clavicle_l=song(n, (0,), (0, -2, 0, -1.8, 3.4), (0,)), clavicle_r=song(n, (0,), (0, 2, 0, 1.8, 3.4), (0,)),
    canh_l=song(n, (-3, -27, 17.5), (38, 5, 15.5, 4, 3.6), (-6, -9, 17.5, -3, 4), (92, -7, 16.5, -6, 3)), canh_r=song(n, (-3, 27, 17.5), (38, -5, 15.5, 4, 3.6), (-6, 9, 17.5, -3, 4), (92, 7, 16.5, -6, 3)), ban_l=song(n, (12, 4, 1), (-2, 5, 2), (3,)), ban_r=song(n, (12, -4, 1), (-2, -5, 2), (3,)), ngon_l=[(0, .58), (n, .58)], ngon_r=[(0, .58), (n, .58)])
# hong so voi mat phang doc = hai parabol noi nhau cung van toc: luc bay hong roi deu 8 m/giay2 (chan vung keo them nen TRONG TAM roi dung trong luc 9.8), luc chan tru bi day len deu. bay, cham tinh bang giay
ROI = 8.0; DAY = -.0515          # DAY = cho hong thap nhat, giua luc chan tru chiu luc
def HONG(f):
    f = f % (n / 2); bay, cham = n * (.5 - TRU) / 30, n * TRU / 30; v = ROI / 2 * bay
    return DAY + v / cham * ((f - n * TRU / 2) / 30) ** 2 if f <= n * TRU else DAY + v * (cham + bay) / 4 - ROI / 2 * ((f - n * TRU / 2 - n / 4) / 30) ** 2
buoc_bac(THAN, DUI, GOI, BAN, TRU, so=3, len_=-1, ngang=dict(l=.085, r=-.085), yaw=dict(l=6, r=-6), nhac=.035, nhac_som=.38, hong_z=HONG)
