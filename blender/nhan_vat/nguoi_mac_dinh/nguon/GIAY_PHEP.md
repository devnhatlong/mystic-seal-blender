# Nguồn hình người

Bốn ảnh trong thư mục này (da, mắt, lông mày, lông mi) và hình người trong `../mau_than.npz` lấy từ MakeHuman, công bố theo **CC0** tháng 9/2020: dùng, sửa, bán trong game đều được, không bắt buộc ghi nguồn.

- Chủ trước khi chuyển sang CC0: Data Collection AB, Joel Palmius, Jonas Hauquier. Trang nhà: http://www.makehumancommunity.org
- `mau_than.npz` do `../mau_mh.py` tạo từ dữ liệu hình người MakeHuman rồi ép khớp bộ xương của game. Chỉ cần chạy lại `mau_mh.py` khi muốn đổi dáng người từ gốc; lúc đó tải add-on MPFB và gói `makehuman_system_assets`, giải nén rồi đặt hai biến môi trường `MH_DULIEU` (thư mục `data` của MPFB) và `MH_GOI_DA` (thư mục gói ảnh).
