"""So do va bo xuong dung chung cua moi nhan vat: lay nguyen khung.py cua hoang_hiep (xuong Manny + xuong phu), nen moi dong tac trong dong_tac_chung deu dien duoc."""
import os as _os
_hh = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "hoang_hiep"); _f, __file__ = __file__, _os.path.abspath(_os.path.join(_hh, "khung.py"))
exec(compile(open(__file__, encoding="utf8").read(), __file__, "exec")); __file__ = _f


# ================================================================== tu the cua samurai (do tu anh chup trong thu muc nv)
_K = dict(r=NAM_KIEM, l=(58, 75, 45, 38)); _C = goc3(x=-55.4, y=12.1, z=32.6)          # _C: ngon cai trai om quai khien
THE["sam_dung"], THE["sam_thu"], THE["sam_ngoi"] = THE["tn_dung"], THE["tn_thu"], THE["tn_ngoi"]          # dung, thu, ngoi: dung y tu the cua bo dong tac TN_ (khung.py cua hoang_hiep)
THE["gio_cao"] = dict(hong=(0, .02, -.09), xoay=dict(pelvis=goc3(z=-12), spine_01=goc3(x=-4, z=-4), spine_03=goc3(x=-5, z=-8), spine_05=goc3(z=-6), head=goc3(x=4, z=20), clavicle_r=goc3(y=24, z=8), thumb_01_l=_C),          # vung kiem len cao nhat (trong kich): thu do bien dang cua ao, giap vai
    co_chan=dict(l=(.20, -.30, .082), r=(-.24, .26, .082)), goi=dict(l=(.2, -1, 0), r=(-.5, -1, 0)), ban_chan=dict(l=goc3(z=8), r=goc3(z=-45)),
    co_tay=dict(r=(-.300, -.020, 1.800), l=(.270, -.330, 1.120)), khuyu=dict(r=(-1, .1, -.3), l=(.7, .3, -1)), luoi=(.35, .75, .30), khien=(.3, -1, .1), khien_u=(-.1, 0, 1), khien_giua=True, nam=_K)


# ================================================================== so do trang phuc samurai (the goc, met). Moi bo phan phai nam dung trong lop cua minh de khong dam xuyen bo phan khac
SAM = dict(
    lop=dict(ao=(.004, .010), giap=(.014, .024), obi=(.026, .038), vat=(.030, .050)),          # khoang cach toi da nguoi (trong, ngoai): ao trong, giap nguc, dai obi, vat giap hong
    giap=dict(tren_truoc=1.425, tren_sau=1.455, nach=1.315, duoi=1.035),                       # giap nguc do: mep tren truoc nguc / sau lung, mep duoi nach, mep duoi
    obi=dict(duoi=1.030, tren=1.090),
    vat=dict(tren=1.045, duoi=.665, hang=4),                                                   # kusazuri: 6 tam om xuong skirt_f/s/b_l/r
    sode=dict(tren=1.490, duoi=1.180, rong=.24, la=6),                                         # tam che vai lon, treo tu quai vai, nam ngoai bap tay
    tay=dict(ao_tu=-.05, ao_den=.62, kote_tu=.12, kote_den=.97),                               # ong tay ao do: t doc upperarm -> lowerarm; kote boc cang tay (t doc lowerarm)
    quan=dict(tren=1.040, goi=.495, duoi=.400, phong=.045), ong_chan=dict(tren=.440, duoi=.105), giay=dict(co=.135),
    mu=dict(tam=V(0, -.018, 1.700), rx=.113, ry_truoc=.139, ry_sau=.125, dinh=1.853, vanh=1.700, luoi_trai=-.204, gay_duoi=1.533, gay_rong=.170),          # kabuto: tam, ban kinh, dinh, mep bat, luoi trai dua ra truoc, che gay xoe xuong
    khan=dict(duoi=1.435, tren=1.600),
    saya=dict(mieng=VO_DAI[0], huong=don(VO_DAI[1] - VO_DAI[0]), dai=float(np.linalg.norm(VO_DAI[1] - VO_DAI[0]))))             # vo kiem giat qua obi ben hong trai, chia ve sau xuong duoi; xuong 'scabbard'
KATANA = dict(can_sau=-.165, can_truoc=.064, tsuba=.066, luoi=.900, cong=.024, ban_goc=.031, ban_mui=.022, day=.0068, canh=-cheo(KIEM["huong"], KIEM["mat"]))          # do doc KIEM["huong"] tu KIEM["tam"]. canh = phia LUOI BEN (da do: moi don chem deu di ve phia nay); song kiem o phia nguoc lai, mui cong ve phia song
KHIEN_TRON = dict(r=.245, day=.016, vom=.022)                                                  # khien go tron: tam KHIEN["c"], phap tuyen KHIEN["n"], huong len KHIEN["u"]; tay cam nam ngang qua dung tam, cach dinh vom QUAI["cao"]
MAU.update(sat_mu="#4B4A4E", son_den="#1E1E24", son_xanh="#22304A", chi_xanh="#35577A", chi_xanh_sang="#5E8CA8", vang="#A98443", vang_sang="#CDA75C", chi_do="#A5302C", obi="#AE3A35", obi_toi="#6E2223", ao_do="#6A2A2C", ao_do_toi="#3A1719",
           quan="#35443C", quan_toi="#1D2722", quan_sang="#55685B", tabi="#3C5B84", tabi_toi="#22344F", rom="#A08A5E", day_trang="#CFC9B8", khan_sam="#5B5261", khan_toi="#322C38", long_thu="#6B4528", long_thu_toi="#2E1C10", long_thu_dom="#A97B48", vo_kiem="#2A211E", go_khien="#6F5A3F", go_khien_toi="#3B2E20", son_do="#8E2A22", thep_kiem="#B9BEC4")
