# Mystic Seal (Huyền Ấn)

Game 3D dark fantasy phong cách gothic. Hiện có 2 map, chưa có code game.

![Góc chính](renders/Cam_Hero.png)

## Cấu trúc

| Đường dẫn | Nội dung |
| --- | --- |
| `blender/gothic_map.blend` | Map gốc, mở bằng Blender 5.2 |
| `blender/build_map.py` | Script dựng map, texture và xuất `.glb` |
| `blender/render.py` | Render các góc camera vào `renders/` |
| `blender/check_map.py` | Nạp lại `.glb`, kiểm tra lối đi chính |
| `public/models/gothic_map.glb` | Bản dùng trong game |

### Map 2: Seal Path (lộ trình mở đầu)

Sảnh nhà nguyện → sân vỡ → mỏm ván → cầu gỗ → lối đổ nát → cầu dây → cổng vòm → vườn mộ → sân ấn tròn trước tượng Người Canh Ấn.

| Đường dẫn | Nội dung |
| --- | --- |
| `blender/seal_path.blend` | Map gốc, có 23 camera: `Cam_01`..`Cam_16` theo thứ tự đường đi, `Cam_17`..`Cam_23` quanh sân ấn và tượng, `Cam_24` đi theo sau nhân vật thử để xem gió và cỏ rẽ |
| `public/models/seal_path_co.glb`, `seal_path_co.json` | Mẫu cỏ từng sợi và chỗ mọc của từng khóm, cho Unreal |
| `public/models/seal_path_web.glb` | Bản nhẹ cho trình duyệt; game đang chạy bằng Unreal nên không dùng tới. **Chưa có cỏ từng sợi**, xuất lại thì đồng cỏ sẽ trống. Đã giảm lưới, nén Draco, ảnh WebP (Three.js cần `DRACOLoader`; WebP đọc được sẵn). Cửa là 2 object `DoorL`, `DoorR`, gốc xoay ở bản lề |
| `public/models/seal_path_blockers.glb` | Tường và sàn vô hình chặn rơi vực, kèm mặt chắn trong tường bên trái sân vỡ: chỉ dùng để va chạm, không hiển thị |
| `public/models/seal_path.glb` | Bản đầy đủ, chưa nén |
| `public/models/seal_path_va_cham.glb` | Hình va chạm của đá cho Unreal: khối góc phẳng trước khi mài cạnh. Vật nào bạn sửa lưới bằng tay thì không dùng hình này nữa, mà va chạm theo đúng hình mới |
| `blender/seal_path/zones/` | Code từng khu: chapel, terrace, crossing, garden, vista. Sân đá cũ trước nhà nguyện tách riêng: `court.py` (đá vỡ, lớp đất, mặt bậc thang). Khu tượng tách riêng: `arena.py` (sân tròn), `statue.py` (tượng, bệ), `litter.py` (lá rụng, bụi hoa), `yard.py` (phần sân mới khi tường phải lùi ra) |
| `blender/seal_path/world.py` | Địa hình, trời, sương, ánh sáng, camera |
| `blender/seal_path/walk.py` | Kiểm tra đường đi: lộ trình chính phải thông, và lối bên trái sân vỡ phải bít kín để người chơi chỉ đi bằng cầu gỗ. Tự chạy khi xuất file game |
| `blender/seal_path/kit.py` | Bộ dựng hình và vật liệu dùng chung |
| `blender/seal_path/plants_atlas.py` | Vẽ ảnh lá, cỏ, dương xỉ `plants/atlas.png` cho cây cỏ. Chỉ cần chạy lại khi muốn đổi hình lá: `python blender/seal_path/plants_atlas.py` (cần `numpy`, `scipy`, `Pillow`) |
| `blender/seal_path/litter_atlas.py` | Vẽ ảnh lá rụng, hoa `plants/litter.png`, chạy giống `plants_atlas.py` |
| `blender/seal_path/natural.py` | Tự chạy khi dựng map: `stones()` mài tròn, làm mẻ cạnh đá và phiến đá; `grass()` bỏ các tấm cỏ phẳng, lấy chỗ đó làm mốc cho `blades.py` trồng cỏ từng sợi |
| `blender/seal_path/blades.py` | Cỏ từng sợi: 12 mẫu khóm (thảm ngắn, sợi vừa, khóm cao có bông, bụi nhỏ), mỗi mẫu 3 mức chi tiết, và cách rải chúng lên đất. Trong Blender là vật `GrassFieldFoliage`; khi đưa sang Unreal thì xuất riêng ra `seal_path_co.glb` và `seal_path_co.json` |
| `blender/seal_path/leaf_sides.py` | Tự chạy khi xuất `.glb`: thêm mặt sau cho lá cỏ để không bị đen trong game. Bản cho Unreal bỏ qua cỏ có gió, vì vật liệu `M_CoCay` tự vẽ hai mặt |
| `blender/seal_path/wind.py` | Gió: độ mềm của từng đỉnh cỏ cây và nút `SealWind` làm chúng đung đưa, rẽ ra khi nhân vật đi qua |
| `blender/seal_path/preview.py` | Nhân vật đi thử `PreviewPlayer` và `Cam_24`. Chỉ để xem trong Blender, không xuất vào file game |
| `renders/seal_path/` | Ảnh render 23 góc |

```powershell
& $blender -b --factory-startup --python blender/seal_path/build.py
& $blender -b --factory-startup blender/seal_path.blend --python blender/seal_path/export_game.py
& $blender -b --factory-startup --python blender/seal_path/check_glb.py -- seal_path_web.glb
& $blender -b blender/seal_path.blend --python blender/seal_path/shots.py -- 1-23 100 32 renders/seal_path
```

`build.py` **ghi đè** `seal_path.blend` và `seal_path.glb`. Sau đó chạy `export_game.py` để cập nhật 2 file dùng trong game.

**Bản Unreal** nằm ở project riêng `../MysticSealUE`. Sửa map xong, lưu `.blend` rồi chạy `MysticSealUE/Scripts/cap_nhat_map.ps1`; lệnh này tự xuất `seal_path.glb` và `seal_path_blockers.glb` từ chính file `.blend` đó.

**Kéo tường cổng vàng:** tường, cổng, gờ chạm và hai tượng canh là một vật `GardenWallsRight`; dây leo, đèn và bụi sáng là con của nó nên đi theo. Trong Blender: bấm vào tường, nhấn `G` rồi `X`, di chuột, bấm trái để đặt. Lưu lại rồi chạy `export_game.py`. Muốn giữ cả khi chạy lại `build.py` thì sửa `BACK` trong `zones/garden.py`.

**Gió và cỏ rẽ (trong Blender):** nhấn `Numpad 0` để nhìn qua `Cam_24`, nhấn `Z` chọn **Rendered**, rồi nhấn `Space` để phát. Nhân vật đi thử `PreviewPlayer` tự đi một vòng 40 giây qua đám cỏ. Khi đang dừng, kéo nhân vật bằng `G` thì cỏ rẽ theo ngay.

Chỉnh ở khung **Properties**, thẻ **Scene**, mục **Custom Properties**: `Suc gio` (0 = lặng gió, 1 = mặc định, 2 = gió lớn) và `Gat co` (0 = cỏ không rẽ). Nếu phát bị giật, bấm biểu tượng con mắt để ẩn các vật `FogVolume`. Xóa nhân vật thử thì gió vẫn thổi, chỉ mất phần cỏ rẽ.

Video xem nhanh: `renders/seal_path/gio_va_co_re.mp4`.

**Gió trong game:** chuyển động không nằm sẵn trong `.glb`, game phải tự tính trong vertex shader. Mỗi đỉnh cỏ cây đã có dữ liệu ở `TEXCOORD_1` = `(s, q)` (glTF lật trục dọc nên phải tính `q = 1 - v`):

| Giá trị | Ý nghĩa |
| --- | --- |
| `s` (= u) | Biên độ đung đưa, mét. Gốc bằng 0 |
| `q > 0` | Phần ngọn cỏ, bụi bị nhân vật gạt, mét |
| `q = 0` | Dây leo, cờ: đung đưa nhưng không bị gạt |
| `q < 0` | Cây lớn: đung đưa chậm, cả tán đi cùng nhau |

Riêng cỏ và dương xỉ có thêm `TEXCOORD_2`: độ lệch ngang từ gốc khóm tới đỉnh, nên gốc = đỉnh **trừ** độ lệch. Trong glTF: `gốc.x = x - u`, `gốc.z = z + (1 - v)`. Tính hướng rẽ từ gốc khóm thì cả khóm ngả về một phía, không bị kéo giãn.

Mọi phép tính dùng tọa độ thế giới (sau `modelMatrix`), vì vài cây được xoay riêng. Đổi trục: Blender `(x, y, z)` thành glTF `(x, z, -y)`.

Công thức nằm trong hàm `group()` của `wind.py`.

## Kích thước hai boss

![Hai boss cạnh nhân vật cao 1,8 m](blender/boss/so_voi_nhan_vat.png)

Cỡ của mỗi boss là số `CO_BOSS` trong file `khung.py` của boss đó, hiện là `1.8` cho cả hai (gấp 1,8 lần bản vẽ gốc). Mọi số đo khác trong code vẫn theo bản vẽ gốc. Muốn to hoặc nhỏ hơn thì đổi số này rồi:

- **Boss 1:** chạy `python chay.py lap_rap.py --xuat` trong `blender/boss/boss_1_quai_giap`, rồi chạy `Scripts/boss_1_quai_giap.py` bên project Unreal. Va chạm và đèn tự đổi theo. File `.blend` giữ cỡ cũ cho tới khi ghép lại bằng `lap_rap.py`.
- **Boss 2:** chạy `python chay.py lap_rap.py --anh` trong `blender/boss/boss_2_khai_hoang`. Lệnh này ghép lại và ghi đè file `.blend`.

Sân ấn rộng khoảng 13 m. Boss 1 để từ khoảng 2.0 trở lên thì chân sau thò ra khỏi mặt sân.

## Boss 1: Quái Giáp

Quái vật mai rùa sáu chân đứng ở sân ấn trước tượng: cao khoảng 5,3 m, rộng khoảng 12 m kể cả vũ khí, 79 xương, khoảng 151.000 tam giác. Có một động tác đứng thở lặp 6 giây, hàm há ngậm theo nhịp thở.

![Boss trong game](blender/boss/boss_1_quai_giap/anh/trong_game_truoc.png)

Tất cả nằm trong `blender/boss/boss_1_quai_giap`. Boss sau thì tạo thư mục riêng bên cạnh, ví dụ `blender/boss/boss_2_...`.

| Trong thư mục đó | Nội dung |
| --- | --- |
| `boss_1_quai_giap.blend` | Boss hoàn chỉnh. Nhấn `Z` chọn **Material Preview** để xem màu, `Space` để xem động tác |
| `khung.py` | Tỉ lệ, vị trí khớp và danh sách xương |
| `bo_phan/` | Code dựng từng phần: `mai` (mai giáp), `dau` (đầu, mũ trùm, tay trước), `chan`, `tay`, `vu_khi` (khiên, hai đao, dao gãy), `than` (thân, đuôi, vải rách) |
| `lap_rap.py` | Ghép các phần, gắn xương, làm động tác thở, xuất FBX |
| `tex/` | Ảnh vật liệu, Unreal lấy từ đây |
| `ref/` | Ảnh thiết kế. Bản đang dùng là các file `v3_...`, còn lại là của bản đầu |
| `boss_1_quai_giap.fbx` | File đưa sang Unreal |
| `anh/` | Ảnh dựng trong Blender (`boss_the.png` đặt cạnh bản thiết kế), và ảnh chụp trong game (`trong_game_...`) |

**Sửa tay trong Blender:** mở `boss_1_quai_giap.blend`, sửa, lưu, rồi chạy ở thư mục `blender/boss/boss_1_quai_giap`:

```powershell
python chay.py lap_rap.py --xuat
```

**Sửa bằng code:** chạy lại phần đã sửa rồi ghép lại. Lệnh ghép **ghi đè** `boss_1_quai_giap.blend`, mất những gì bạn sửa tay trong đó.

```powershell
python chay.py bo_phan/dau.py
python chay.py lap_rap.py --anh
```

Xuất xong thì chạy `Scripts/boss_1_quai_giap.py` bên project Unreal để cập nhật, xem mục **Boss 1: Quái Giáp** trong README bên đó.

## Boss 2: Khải Hoàng

Chiến tướng khổng lồ mặt nạ lợn rừng, bờm đỏ, hai tay hai đại đao: cao khoảng 5,8 m tới đỉnh bờm, 6,7 m tới mũi đao, rộng khoảng 7,2 m, 72 xương, khoảng 212.000 tam giác. Có một động tác đứng thở lặp 6 giây. Chưa đưa sang Unreal.

![Boss 2 đặt cạnh bản thiết kế](blender/boss/boss_2_khai_hoang/anh/boss_the.png)

Tất cả nằm trong `blender/boss/boss_2_khai_hoang`.

| Trong thư mục đó | Nội dung |
| --- | --- |
| `boss_2_khai_hoang.blend` | Boss hoàn chỉnh. Nhấn `Z` chọn **Material Preview** để xem màu, `Space` để xem động tác |
| `khung.py` | Tỉ lệ, vị trí khớp và danh sách xương |
| `bo_phan/` | Code dựng từng phần: `dau` (mặt nạ, nanh, bờm), `nguc`, `tay` (vai sư tử, tay), `chan`, `dao` (hai đại đao), `lung` (cung, giáo, tên sau lưng), `choang` (khăn cổ, áo choàng, váy giáp) |
| `kim_loai.py`, `long_vai.py` | Phần dùng chung: giáp chạm khắc, lông, vải rách |
| `lap_rap.py` | Ghép các phần, gắn xương, làm động tác thở, xuất FBX |
| `chup.py` | Chụp thêm ảnh ở góc hoặc khung hình tùy chọn, không sửa file |
| `tex/` | Ảnh vật liệu |
| `ref/` | Ảnh thiết kế. Bản đã chốt là `mau_da_chot.png`, còn `ban_truoc.png` là bản cũ không dùng |
| `anh/` | Ảnh dựng trong Blender, đủ các góc |

**Sửa bằng code:** chạy ở thư mục `blender/boss/boss_2_khai_hoang`, dựng lại phần đã sửa rồi ghép lại. Lệnh ghép **ghi đè** `boss_2_khai_hoang.blend`, mất những gì bạn sửa tay trong đó.

```powershell
python chay.py bo_phan/chan.py
python chay.py lap_rap.py --anh
```

Nếu sửa `dau`, `nguc` hoặc `choang` thì chạy thêm lệnh này trước khi ghép, để giáo, cung và tên bám đúng vào hình mới:

```powershell
python chay.py bo_phan/lung.py xep
```

## Nhân vật: Hoang Hiệp

Hiệp sĩ lang thang (The Vagrant Knight): cao 1,86 m tới đỉnh mũ, khoảng 111.000 tam giác. Dùng **đúng bộ xương của nhân vật đang điều khiển trong game** (Manny), thêm xương cho áo choàng, vạt áo, dây thừng, khăn, kính mũ, kiếm, khiên và vỏ kiếm. Có trong project Unreal, xem mục **Nhân vật** trong README bên đó.

![Hoang Hiệp đặt cạnh bản thiết kế](blender/nhan_vat/hoang_hiep/anh/hh_chien.png)

Tất cả nằm trong `blender/nhan_vat/hoang_hiep`.

| Trong thư mục đó | Nội dung |
| --- | --- |
| `hoang_hiep.blend` | Nhân vật hoàn chỉnh. Nhấn `Z` chọn **Material Preview** để xem màu, `Space` để xem động tác |
| `khung.py` | Tỉ lệ, bộ xương, các thế đứng |
| `bo_phan/` | Code dựng từng phần: `than` (giáp ngực, khăn xanh), `vat` (vạt áo, lưới xích, dây lưng), `tay`, `chan`, `dau` (mũ, mặt, mũ trùm), `vu_khi` (kiếm, khiên, vỏ kiếm), `choang` (áo choàng) |
| `vat_lieu.py` | Vật liệu dùng chung: thép gỉ, da, vải, xích |
| `lap_rap.py` | Ghép các phần, gắn xương, làm động tác, xuất FBX |
| `don/` | 78 động tác: 39 cái có kiếm khiên, 39 cái tay không (kể cả leo thang). File `_tk.py` là bản thiết kế để sửa, file cùng tên không có `_tk` do máy tính ra |
| `giai_tay.py` | Tự tìm chuyển động cánh tay cầm kiếm: khớp không vượt quá sức người, lưỡi đi đúng hướng chém, không đâm vào người hay khiên |
| `thiet_ke_don.py`, `don_danh.py` | Code tính phần còn lại của động tác: thân, bước chân, khiên, áo choàng và vạt áo bay theo |
| `buoc_di.py` | Code tính bước chân khi đi, chạy và lên xuống cầu thang |
| `cam_vu_khi.py` | Cho động tác đi, chạy tay không cầm thêm kiếm khiên |
| `xuat_unreal.py` | Xuất mô hình, kiếm, khiên và động tác cho Unreal, ra thư mục `fbx/` (không đưa lên Git) |
| `xuat_chung.py`, `nguoi_mau.py` | Làm [bộ động tác dùng chung](#bộ-động-tác-dùng-chung) cho mọi nhân vật |
| `vai_mau.npz` | Số đo vạt áo và chân, `lap_rap.py` tự tạo lại mỗi lần ghép. Đừng xóa: vạt áo dựa vào nó để không bị chân đâm qua |
| `tex/` | Ảnh vật liệu |
| `ref/` | Ảnh thiết kế |
| `anh/` | Ảnh dựng trong Blender đặt cạnh bản thiết kế |

**83 động tác.** `TrinhDien` (đang bật) nối tất cả thành một đoạn dài 188 giây, `DungTho` là đứng thở khi cầm kiếm khiên (lặp 6 giây), `ChienDau` là thế chiến đấu (lặp 4 giây), `VeDungTho` (44 khung) là hạ kiếm từ thế chiến đấu về đứng thở, `GioKhienDung` (14 khung) là đang đứng thở mà giơ khiên lên. Hai động tác này không nằm trong `TrinhDien`. Còn lại là 78 động tác ở các bảng dưới.

- **Xem lần lượt:** nhấn `Space`. Trên thanh thời gian có ghi tên từng cảnh, gõ số khung ở cột cuối vào ô khung hình hiện tại để nhảy tới. Diễn xong mỗi cảnh, nhân vật được đưa về chỗ cũ. Riêng cảnh đi bộ và chạy thì diễn tại chỗ.
- **Xem riêng một động tác:** chọn `root`, mở **Dope Sheet**, đổi sang **Action Editor** rồi chọn tên động tác.

### Động tác có kiếm khiên

| Động tác | Là gì | Số khung | Chạm mục tiêu | Lăn hoặc nối đòn từ | Di chuyển | Trong `TrinhDien` |
| --- | --- | --- | --- | --- | --- | --- |
| `DanhNhe1` | Chém nhẹ 1, chéo xuống | 44 | 15 | 30 (nối `DanhNhe2` ở 22) | tới 0,42 m | 336 |
| `DanhNhe2` | Chém nhẹ 2, trái tay | 48 | 14 | 22 | tới 0,60 m | 358 |
| `DanhNhe3` | Chém nhẹ 3, bổ chéo | 48 | 14 | 22 | tới 0,72 m | 380 |
| `DanhNhe4` | Chém nhẹ 4, đâm kết | 48 | 14 đến 16 | 22 | tới 0,66 m | 402 |
| `DanhManh` | Trọng kích | 70 | 29 | 42 | tới 1,00 m | 464 |
| `DanhTuLuc` | Trọng kích tụ lực, giữ ở khung 19 đến 47 | 104 | 61 | 77 | tới 1,35 m | 548 |
| `ChemChay` | Chém khi đang chạy, bắt đầu giữa bước chạy | 55 | 21 | 33 | tới 2,70 m | 666 |
| `NhayChem` | Nhảy chém xuống | 70 | 37 | 51 | tới 1,80 m | 735 |
| `LanNe` | Lăn né | 34 | | 21 (nối `ChemLan`) hoặc 24 | tới 2,90 m | 819 |
| `ChemLan` | Chém sau khi lăn, nối từ `LanNe` khung 21 | 46 | 11 | 22 | tới 0,70 m | 888 |
| `NhayLui` | Nhảy lùi | 28 | | 20 | lùi 1,35 m | 948 |
| `GioKhien`, `DoKhien`, `HaKhien` | Giơ khiên, giữ khiên (lặp), hạ khiên | 10, 120, 14 | che từ khung 7 | | đứng yên | 990 |
| `DoTrung` | Đỡ trúng đòn | 27 | 1 | 16 | lùi 0,24 m | trong cảnh 990 |
| `PhanDon` | Phản đòn sau khi đỡ, nối từ `DoKhien` | 62 | 22 | 34 | tới 1,00 m | trong cảnh 1071 |
| `GatDon` | Gạt đòn bằng khiên | 36 | gạt ở 7 đến 9 | 20 | tới 0,10 m | 1188 |
| `HucKhien` | Húc khiên | 42 | 14 đến 15 | 23 | tới 0,75 m | 1238 |
| `DamChiMang` | Đâm chí mạng phía trước | 90 | 22 | 55 | tới 0,20 m | 1294 |
| `DamLen` | Đâm lén sau lưng | 90 | 21 | 55 | tới 0,20 m | 1398 |
| `VoTheDo` | Vỡ thế đỡ, quỳ choáng ở khung 27 đến 48 | 70 | 1 | 57 | lùi 0,55 m | trong cảnh 1502 |
| `TrungNhe` | Trúng đòn nhẹ | 23 | 1 | 12 | lùi 0,20 m | 1602 |
| `TrungNang` | Trúng đòn nặng | 50 | 0 đến 2 | 30 | lùi 0,75 m | 1639 |
| `NgaDay` | Ngã rồi đứng dậy | 131 | 0 đến 2 | 100 | lùi 1,00 m | 1703 |
| `DiToi`, `DiLui` | Đi tới, đi lùi trong thế thủ (lặp) | 34, 32 | | | 0,93 và 0,86 m/giây | 1848, 1929 |
| `DiTrai`, `DiPhai` | Đi ngang quanh địch (lặp) | 26, 26 | | | 0,81 m/giây | 2006, 2071 |
| `Di` | Đi bộ (lặp) | 32 | | | 1,4 m/giây | 2136 |
| `Chay` | Chạy (lặp) | 22 | | | 4,2 m/giây | 2245 |
| `ChayNhanh` | Chạy nhanh (lặp) | 18 | | | 6,5 m/giây | 2346 |
| `NhayLen` | Nhảy lên, không đánh. Chân rời đất ở khung 8 | 38 | | 12 (đánh trên không) | tại chỗ | 2449 |
| `TrenKhong` | Đang rơi (lặp) | 30 | | | | 2527 |
| `TiepDat` | Tiếp đất | 26 | | 8 đến 10 | tại chỗ | trong cảnh 2449 |
| `TiepDatManh` | Tiếp đất khi rơi từ cao | 46 | | 24 | tại chỗ | trong cảnh 2527 |

### Động tác tay không

Tên đều bắt đầu bằng `TayKhong_`. Kiếm và khiên tự ẩn khi chạy các động tác này.

| Động tác | Là gì | Số khung | Chạm mục tiêu | Lăn hoặc nối đòn từ | Di chuyển | Trong `TrinhDien` |
| --- | --- | --- | --- | --- | --- | --- |
| `DungTho` | Đứng thở, đổi chân trụ, nhìn quanh (lặp) | 180 | | | | 2605 |
| `Di` | Đi bộ (lặp) | 32 | | | 1,4 m/giây | 2709 |
| `Chay` | Chạy (lặp) | 22 | | | 4,2 m/giây | 2818 |
| `ChayNhanh` | Chạy nhanh (lặp) | 18 | | | 6,5 m/giây | 2919 |
| `DiLui` | Đi lùi (lặp) | 32 | | | 1,1 m/giây | 3022 |
| `DiTrai`, `DiPhai` | Đi ngang (lặp) | 22, 22 | | | 1,1 m/giây | 3099, 3156 |
| `NhayLen` | Nhảy lên. Chân rời đất ở khung 8 | 38 | | | tại chỗ | 3213 |
| `TrenKhong` | Đang rơi (lặp) | 30 | | | | 3291 |
| `TiepDat` | Tiếp đất | 26 | | 8 đến 10 | tại chỗ | trong cảnh 3213 |
| `TiepDatManh` | Tiếp đất khi rơi từ cao, chống một tay | 46 | | 24 | tại chỗ | trong cảnh 3291 |
| `LanNe` | Lăn né | 35 | | 21 | tới 2,90 m | 3369 |
| `NhayLui` | Nhảy lùi | 28 | | 19 | lùi 1,35 m | 3418 |
| `Dam1` | Đấm thẳng | 34 | 11 | 17 (nối `Dam2`) | tới 0,45 m | 3460 |
| `Dam2` | Đấm tay sau, nối từ `Dam1` khung 17 | 40 | 11 | 18 đến 22 | tới 0,46 m | trong cảnh 3460 |
| `DamManh` | Đấm mạnh | 56 | 24 | 36 | tới 0,60 m | 3531 |
| `Da` | Đá thẳng | 46 | 17 | 31 | tới 0,30 m | 3601 |
| `TrungNhe` | Trúng đòn nhẹ | 21 | | 7 | lùi 0,13 m | 3661 |
| `TrungNang` | Trúng đòn nặng | 42 | | 22 | lùi 0,70 m | 3696 |
| `NgaDay` | Ngã rồi đứng dậy | 122 | | 103 | lùi 1,00 m | 3752 |
| `Chet` | Chết, nằm yên từ khung 66 | 80 | | | tại chỗ | 3888 |
| `NhatDo` | Cúi nhặt đồ, chạm đồ ở khung 25 đến 27 | 64 | | 46 | tại chỗ | 4002 |
| `UongBinh` | Uống bình, uống ở khung 30 đến 50 | 74 | | 50 | tại chỗ | 4080 |
| `DayCua` | Đẩy cửa hai tay, đẩy ở khung 25 đến 66 | 100 | | | tới 1,20 m | 4168 |
| `NgoiXuong`, `NgoiNghi`, `DungDay` | Ngồi xuống, ngồi nghỉ (lặp), đứng dậy | 72, 120, 64 | | | lùi rồi tới 0,30 m | 4282 |

### Cầu thang và thang leo

**Cầu thang bậc.** Làm cho bậc sâu 32 cm, cao 20 cm như cầu thang đá trong map. Tốc độ tính theo phương ngang.

| Động tác | Là gì | Số khung | Tốc độ | Trong `TrinhDien` (cầm kiếm, tay không) |
| --- | --- | --- | --- | --- |
| `LenBac`, `TayKhong_LenBac` | Đi lên (lặp) | 32 | 0,60 m/giây | 4552, 4810 |
| `XuongBac`, `TayKhong_XuongBac` | Đi xuống (lặp) | 30 | 0,64 m/giây | 4648, 4906 |
| `ChayLenBac`, `TayKhong_ChayLenBac` | Chạy lên (lặp) | 18 | 3,2 m/giây | 4738, 4996 |
| `ChayXuongBac`, `TayKhong_ChayXuongBac` | Chạy xuống (lặp) | 18 | 3,2 m/giây | 4774, 5032 |

**Thang leo.** Thanh ngang cách nhau 30 cm. Trước khi leo, kiếm và khiên được cất đi, nên cầm vũ khí hay tay không đều dùng chung bộ này.

| Động tác | Là gì | Số khung | Trong `TrinhDien` |
| --- | --- | --- | --- |
| `Thang_Bam` | Từ dưới đất bám vào thang | 34 | 5068 |
| `Thang_Len` | Leo lên hai thanh (lặp) | 32 | trong cảnh 5068 |
| `Thang_LenDinh` | Trèo qua mép lên sàn | 89 | trong cảnh 5068 |
| `Thang_Dung` | Dừng giữa thang, thở (lặp). `Thang_DungP` là bản đổi bên tay chân | 90 | trong cảnh 5068 |
| `Thang_XuongDinh` | Từ trên sàn lùi xuống thang | 98 | 5378 |
| `Thang_Xuong` | Leo xuống hai thanh (lặp) | 30 | trong cảnh 5378 |
| `Thang_Roi` | Bước xuống đất, buông thang | 36 | trong cảnh 5378 |

Bậc đá và thang gỗ hiện ra trong các cảnh này chỉ để xem cho dễ, không xuất sang Unreal. `Thang_XuongDinh` mở đầu bằng ba bước quay người 180°, nên game phải quay nhân vật theo bảng trong `fbx/duong_goc.json` (bộ điều khiển bên project Unreal đã làm sẵn). Chỗ đặt tay chân trên thang nằm ở `don/thang_bam_tk.py`, các động tác leo khác đều lấy từ đó nên đừng đổi tên file này.

### Chỉnh động tác

Số khung tính ở 30 hình/giây. Cột "Lăn hoặc nối đòn từ" là mốc đang dùng trong game, sửa ở Blueprint `BP_NhanVatChung` bên project Unreal. Phần di chuyển nằm ở `root`, để Unreal dùng làm root motion.

Muốn chỉnh một động tác thì sửa file `_tk.py` của nó trong `don/`, ví dụ `don/danh_manh_tk.py`:

| Trong file | Dùng để chỉnh |
| --- | --- |
| `THAN` | Hông, lưng, đầu, vai, tay khiên, bước chân, theo từng khung |
| `MOC` | Vài điểm mà bàn tay, mũi kiếm hoặc lưỡi kiếm phải đi qua. Máy tự tìm phần còn lại của cánh tay. Dòng `canhtay` là hướng từ vai tới khuỷu: số đầu càng âm thì khuỷu càng mở ra bên phải, số thứ ba càng lớn thì khuỷu càng cao |
| `NANG` | Cánh tay trên phải nâng **ít nhất** bao nhiêu độ (0 là buông xuôi, 90 là ngang vai). Tăng số này nếu lúc vung còn thấy kẹp nách |
| `DANG`, `KHOP` | Cánh tay trên được nâng **nhiều nhất** bao nhiêu độ (phải lớn hơn `NANG`), cổ tay và cẳng tay được gập, xoay tới đâu |

Lúc giơ kiếm lên cao, khuỷu nên mở sang bên phải và cách đầu khoảng 40 cm. Để khuỷu áp sát đầu hoặc vắt ra trước ngực thì vai trông bị vặn. Giáp vai phải tự xoay ít hơn cánh tay để luôn nằm trên vai, chỉnh bằng `XOAN_VAI` trong `khung.py`.

Sau đó chạy lệnh đầu để tính lại (khoảng 1 đến 2 phút), rồi chạy lệnh sau để ghép vào file `.blend` (khoảng 2 phút, lệnh này **ghi đè** `hoang_hiep.blend`). Mỗi lần tính lại, tay kiếm có thể xê dịch vài cm so với bản cũ dù bạn không sửa gì, nên hãy xem lại đòn đó sau khi ghép:

```powershell
python chay.py thiet_ke_don.py danh_manh
python chay.py lap_rap.py
```

Samurai và người mặc định diễn bản `TN_` riêng của đòn đó, nên phải tính lại cả bản này rồi xuất cả hai tên:

```powershell
python chay.py bo_tn.py TN_DanhManh
python chay.py xuat_unreal.py --dong DanhManh TN_DanhManh
```

Với `NhayChem` thì xuất thêm `NhayChemKhong` và `TN_NhayChemKhong` (bản diễn lúc đang trên không).

**Muốn chạy mạnh hoặc nhẹ hơn** thì sửa `don/chay_tk.py`, `don/chay_nhanh_tk.py`. Mỗi kênh viết là `(giá trị giữa, biên độ, khung đạt đỉnh, ...)`: số đầu trong `spine_01`, `spine_03`, `spine_05` là độ đổ người về trước, hai số đầu trong `canh_r` là tay kiếm ở phía trước hay phía sau và đánh xa bao nhiêu độ, `canh_l` là tay khiên. Chân và hông lấy từ bản tay không.

**Đòn nối nhau thì phải tính lại theo thứ tự**, vì đòn sau bắt đầu từ tư thế của đòn trước:

| Sửa | Tính lại tiếp |
| --- | --- |
| `danh_nhe_1` | `danh_nhe_2`, `danh_nhe_3`, `danh_nhe_4` |
| `lan_ne` | `chem_lan` |
| `do_khien` | `gio_khien`, `ha_khien`, `do_trung`, `phan_don`, `vo_the_do` |
| `tren_khong` | `nhay_len`, `tiep_dat`, `tiep_dat_manh` (chạy từng lệnh một) |
| `tay_khong_tren_khong` | `tay_khong_nhay_len`, `tay_khong_tiep_dat`, `tay_khong_tiep_dat_manh` (chạy từng lệnh một) |
| `tay_khong_dam_1` | `tay_khong_dam_2` |
| `tay_khong_di`, `tay_khong_chay`, `tay_khong_chay_nhanh` | `di`, `chay`, `chay_nhanh` |
| `tay_khong_ngoi_nghi` | `tay_khong_ngoi_xuong`, `tay_khong_dung_day` |
| `tay_khong_len_bac`, `tay_khong_xuong_bac`, `tay_khong_chay_len_bac`, `tay_khong_chay_xuong_bac` | `len_bac`, `xuong_bac`, `chay_len_bac`, `chay_xuong_bac` |
| `thang_bam` | Mọi động tác `thang_...` còn lại |

**Thay đổi trang phục** bằng cách bấm con mắt trong **Outliner**:

| Muốn | Ẩn | Hiện |
| --- | --- | --- |
| Áo choàng ngắn như hình sau lưng của bản thiết kế | `HH_ao_choang_dai` | |
| Đội mũ trùm vải thay mũ sắt | `HH_mu`, `HH_kinh_mu` | `HH_mu_trum` |

**Hạ kính mũ:** chọn `root`, nhấn `Ctrl + Tab` vào **Pose Mode**, chọn xương `visor`, rồi gõ `R` `X` `X` `-40` và `Enter`. Số dương thì kính hất lên trên. Các động tác không đụng tới xương này, nên kính giữ nguyên khi chạy.

**Sửa bằng code:** chạy ở thư mục `blender/nhan_vat/hoang_hiep`. Dựng lại phần đã sửa, rồi `choang` (áo choàng được thả rơi lên các phần kia nên phải làm sau), rồi ghép lại. Lệnh ghép **ghi đè** `hoang_hiep.blend`, mất những gì bạn sửa tay trong đó.

```powershell
python chay.py bo_phan/tay.py
python chay.py bo_phan/choang.py
python chay.py lap_rap.py --anh
```

**Xuất FBX** từ file `.blend` đang có, kể cả phần sửa tay:

```powershell
python chay.py lap_rap.py --xuat
```

Muốn kèm động tác khác thì thêm tên vào sau `--dong`. Ví dụ trọng kích, ra file `hoang_hiep_DanhManh.fbx`:

```powershell
python chay.py lap_rap.py --xuat --dong DanhManh
```

**Đưa sang Unreal:** chạy lệnh đầu để xuất mô hình, kiếm, khiên, hoặc lệnh sau để xuất động tác. Không ghi tên động tác nào là xuất tất cả (khoảng 3 phút). Sau đó làm tiếp theo mục **Nhân vật** trong README bên project Unreal.

```powershell
python chay.py xuat_unreal.py
```

```powershell
python chay.py xuat_unreal.py --dong DanhManh
```

## Người mặc định

Một người đàn ông chưa mặc đồ, chỉ có quần lót. **Mọi nhân vật sau này là người này mặc thêm đồ.** Nằm trong `blender/nhan_vat/nguoi_mac_dinh`, khoảng 40.000 tam giác, dùng bộ xương Manny.

| Trong thư mục đó | Nội dung |
| --- | --- |
| `nguoi_mac_dinh.blend` | Người hoàn chỉnh, nhấn `Space` để xem động tác tay không, rồi tới bộ cầm giáo và bộ cầm katana hai tay |
| `than.py` | Da, mắt, lông mày, quần lót. Da chia 8 vùng vật liệu `MB_da_...`, đồ che vùng nào thì ẩn vùng đó |
| `toc.py` | Tóc buộc sau gáy, là một món rời nên đổi kiểu khác được |
| `nan_than.py`, `mau_than.npz` | Dáng người và khuôn mặt: sửa các số trong `DANG`, `DANG_MAT` |

Hình người, da và mắt làm từ dữ liệu của **MakeHuman**, giấy phép CC0: dùng trong game bán được, không bắt buộc ghi nguồn. Bốn ảnh gốc cần dùng đã nằm sẵn trong `nguon/`. Chỉ khi muốn nặn lại dáng người bằng `nan_than.py` mới phải tải gói MakeHuman về, rồi đặt hai biến môi trường `MH_DULIEU`, `MH_GOI_DA` trỏ tới thư mục đã giải nén.

## Nhân vật: Samurai

Người mặc định cộng bốn món đồ, cầm katana và khiên tròn. Khoảng 80.000 tam giác. Nằm trong `blender/nhan_vat/samurai`.

| Trong thư mục đó | Nội dung |
| --- | --- |
| `samurai.blend` | Nhân vật hoàn chỉnh. Nhấn `Space` để xem lần lượt đứng, đi, chạy, thủ, ngồi, nhảy, chém. Tên từng cảnh ghi trên thanh thời gian |
| `bo_phan/` | Code dựng từng phần: `mu` (mũ), `khan` (khăn che mặt), `giap` (giáp ngực, đai), `sode` (tấm che vai), `tay`, `vat` (tà giáp), `chan` (quần, ống chân, dép), `vu_khi` (katana, vỏ, khiên có tay cầm gỗ trên hai đai sắt ở giữa), `lamen` (các lá giáp buộc dây, dùng chung) |
| `khung.py` | Số đo từng món đồ và màu (`SAM`, `KATANA`, `KHIEN_TRON`, `MAU`) |
| `om_nguoi.py` | Các hàm may đồ ôm vừa người mặc định |
| `lap_do.py` | Ghép đồ lên người, lưu file Blender, xuất cho Unreal |

Sửa một món thì chạy lại đúng phần đó rồi ghép lại. Lệnh ghép **ghi đè** `samurai.blend`:

```powershell
python chay.py bo_phan/mu.py
python chay.py lap_do.py samurai
```

Xuất cho Unreal, rồi nhập bằng `Scripts/do_mac.py` bên project Unreal:

```powershell
python chay.py lap_do.py --xuat
```

### Nhân vật mới

1. Chép thư mục `samurai` thành thư mục mới, cạnh `nguoi_mac_dinh`.
2. Sửa hoặc viết lại các file trong `bo_phan/`. Mỗi món đo theo người mặc định bằng các hàm trong `om_nguoi.py`, nên không phải dựng lại người.
3. Ở đầu `lap_do.py`: `MON` là các món đồ, `VU_KHI` là vũ khí, `DA_CHE` là các vùng da bị che.
4. Xuất, thêm tên nhân vật vào bảng `BO` trong `do_mac.py` và bảng `NHAN_VAT` trong `dieu_khien.py` bên project Unreal, rồi chạy hai script đó.

Động tác không phải làm lại: nhân vật nào trên bộ xương này cũng diễn được hết.

### Bộ dáng theo ảnh chụp

72 động tác tên bắt đầu bằng `TN_`. Samurai và người mặc định đang dùng bộ này, Hoang Hiệp vẫn dùng bộ cũ.

- **Dựng mới theo ảnh:** đứng, đi, giơ khiên và đi quanh khi thủ, ngồi rình, nhảy và tiếp đất, kèm bản tay không của đứng, đi, ngồi.
- **Dựng mới:** 13 động tác đánh tay không, xem [Đòn đấm](#đòn-đấm).
- **Lấy động tác cũ rồi chỉnh tay:** chạy, cầu thang, lăn, mọi đòn đánh, đỡ và trúng đòn. Chân và thân giữ nguyên, chỉ đổi cách cầm. Riêng `TN_DoTrung` dựng theo thế thủ mới, còn `TN_PhanDon`, `TN_VoTheDo`, `TN_TiepDatManh` có vài khung đầu chuyển từ tư thế mới sang.

Cách cầm của bộ này:

- **Kiếm:** lúc chỉ mang theo (đứng, đi, chạy, nhảy, thủ) thì mũi kiếm luôn chỉ ra trước, chếch vào trong khoảng 5°. Lúc vung chém thì theo đường chém. Khi lăn và ngã, kiếm vẫn nằm ngang sang bên vì cổ tay không gập tới được.
- **Khiên:** nắm tay trái ôm tay cầm ở đúng tâm khiên.

| Muốn chỉnh | Sửa ở đâu (trong `hoang_hiep`) |
| --- | --- |
| Dáng đứng, thủ, ngồi | `khung.py`: `THE["tn_dung"]`, `THE["tn_thu"]`, `THE["tn_ngoi"]`, tay không là `khong_tn`, `khong_ngoi` |
| Khuỷu tay khi tay không | Trong `khong_tn`, `khong_ngoi`: `canh` là (đưa tay ra trước, dang ra, xoay, **gập khuỷu**), tính bằng độ. Số đầu càng âm thì khuỷu càng ra sau. Lúc đi thì sửa `K["canh_l"]`, `K["canh_r"]` trong hàm `di` của `bo_tn.py` |
| Hướng kiếm khi mang theo | `bo_tn.py`: `LECH_KIEM` là độ chếch (âm là vào trong), `KHEP` ghi từng động tác giữ tới khung nào. Lúc đứng, thủ, ngồi thì sửa `luoi` trong `khung.py` |
| Vị trí tay khiên | `bo_tn.py`: `NE_KHIEN`, để khiên không chạm đùi hay mũ |
| Hướng nắm đấm | `ban` cùng chỗ đó, số đầu xoay nắm đấm. Đang đặt sao cho nắm đấm chỉ ra trước như cầm kiếm |
| Nắm đấm | `khung.py`: `NAM_DAM`. Gọi bằng `ngon` từ 10 (buông lỏng) tới 11 (nắm kín) |
| Nhịp bước, độ nhún, tay vung | Các hàm trong `bo_tn.py` |

```powershell
python chay.py bo_tn.py
python chay.py xuat_unreal.py --dong TN_Di
```

Lệnh đầu tính lại cả bộ, trừ các đòn đấm. Đừng sửa tay các file `don/tn_*.py` vì lệnh này ghi đè lên chúng.

### Đòn đấm

Tên đầy đủ là `TN_TayKhong_` cộng tên trong bảng. Đòn nào cũng bắt đầu từ thế thủ `ChienDau`, hoặc từ đòn đứng trước nó, và về lại thế thủ. Xem trong `nguoi_mac_dinh.blend`, từ khung 672.

| Động tác | Là gì | Số khung | Chạm mục tiêu | Lăn hoặc nối đòn từ | Di chuyển |
| --- | --- | --- | --- | --- | --- |
| `Dam1` | Đấm thẳng tay trái | 30 | 8 | 14 (nối `Dam2`) | tới 0,20 m |
| `Dam2` | Đấm thẳng tay phải, xoay hông | 34 | 10 | 16 (nối `Dam3`) | tới 0,22 m |
| `Dam3` | Móc ngang tay trái | 36 | 8 | 16 (nối `Dam4`) | tới 0,10 m |
| `Dam4` | Móc từ dưới lên bằng tay phải | 38 | 9 | 16 (nối `Da`) | tới 0,12 m |
| `Da` | Đá thẳng chân phải, kết chuỗi | 46 | 19 | 31 | tới 0,30 m |
| `DamManh` | Đấm mạnh: vung tay phải từ sau vai xuống | 56 | 20 | 36 | tới 0,42 m |
| `DamTuLuc` | Đấm tụ lực: giữ ở khung 19 đến 46, rồi lao người đấm | 100 | 58 | 76 | tới 0,95 m |
| `DamChay` | Lao tới đấm khi đang chạy nhanh | 46 | 14 | 28 | tới 2,72 m |
| `DamLan` | Đấm móc lên ngay sau khi lăn | 40 | 9 | 18 đến 20 | tới 0,50 m |
| `NhayDam` | Nhảy đấm xuống | 66 | 39 |  | tới 1,45 m |
| `NhayDamKhong` | Như trên, bỏ phần bay lên vì độ cao do game quyết định. Game dùng bản này | 66 | 39 |  | tới 1,45 m |
| `ChienDau` | Thế thủ: hai nắm tay che mặt, chân trái trước (lặp) | 60 |  |  | tại chỗ |
| `VeDungTho` | Từ thế thủ buông tay về đứng thường | 32 |  |  | tại chỗ |

Muốn chỉnh thì sửa `bo_dam.py` trong `hoang_hiep`: thế thủ nằm trong `THU`, mỗi đòn là một hàm cùng tên (`dam1`, `dam_manh`, ...). Cách ghi từng kênh có ở đầu file. Sửa xong thì chạy hai lệnh này, rồi nhập vào Unreal như các động tác khác:

```powershell
python chay.py bo_dam.py TN_TayKhong_Dam1
python chay.py xuat_unreal.py --dong TN_TayKhong_Dam1
```

Năm đòn trong chuỗi nối tiếp nhau, nên sửa `Dam1` thì tính lại và xuất cả `Dam2`. Không ghi tên nào thì lệnh đầu tính lại hết 13 động tác.

### Cầm giáo dài

Tên đầy đủ là `TN_Giao_` cộng tên trong bảng. Hai tay cùng nắm cán khi đánh và đỡ. Đứng chơi, đi, chạy, ngồi, nhảy thì tay phải cầm một mình, mũi giáo chỉ ra trước. Xem trong `nguoi_mac_dinh.blend`, sau phần tay không.

| Đòn | Là gì | Số khung | Chạm mục tiêu | Lăn hoặc nối đòn từ | Di chuyển |
| --- | --- | --- | --- | --- | --- |
| `Don1` | Đâm thẳng ngang bụng | 34 | 11 | 15 (nối `Don2`) | tới 0,42 m |
| `Don2` | Đâm cao ngang mặt | 36 | 11 | 16 (nối `Don3`) | tới 0,34 m |
| `Don3` | Quét ngang | 44 | 13 | 20 (nối `Don4`) | tới 0,28 m |
| `Don4` | Bổ từ trên xuống, kết chuỗi | 58 | 22 | 30 | tới 0,55 m |
| `DonManh` | Đâm mạnh, bước dài, dồn cả người | 62 | 24 | 36 | tới 0,86 m |
| `DonTuLuc` | Đâm tụ lực: giữ ở khung 19 đến 46, rồi lao người đâm | 104 | 60 | 76 | tới 1,55 m |
| `DonChay` | Lao tới đâm khi đang chạy nhanh | 46 | 15 | 28 | tới 2,72 m |
| `DonLan` | Đâm chếch lên ngay sau khi lăn | 42 | 12 | 18 đến 20 | tới 0,55 m |
| `DonNhay` | Nhảy lên, cắm giáo xuống | 68 | 39 |  | tới 1,45 m |
| `DonNhayKhong` | Như trên, bỏ phần bay lên vì độ cao do game quyết định. Game dùng bản này | 68 | 39 |  | tới 1,45 m |
| `Gat` | Gạt vũ khí của đối thủ | 32 | 8 | 20 | tại chỗ |
| `Huc` | Thúc chuôi giáo | 42 | 12 | 23 | tới 0,40 m |

Còn lại là các động tác thường: `ChienDau` (thế thủ), `DungTho` (đứng chống giáo), `VeDungTho`, `Di`, `Chay`, `ChayNhanh`, `LenBac`, `XuongBac`, `ChayLenBac`, `ChayXuongBac`, `Ngoi`, `NgoiXuong`, `NgoiDi`, `DungDay`, `NhayLen`, `TrenKhong`, `TiepDat`, `TiepDatManh`, `LanNe`, `NhayLui`, `Do` (giơ cán đỡ), `GioDo`, `HaDo`, `DiToi`, `DiLui`, `DiTrai`, `DiPhai`.

Muốn chỉnh thì sửa `bo_giao.py` trong `hoang_hiep`. Trong đó ghi đường đi của **cây giáo**, máy tự tìm cách đặt hai bàn tay lên cán sao cho cổ tay và khuỷu không bị bẻ quá:

| Muốn đổi | Sửa ở đâu |
| --- | --- |
| Thế thủ, chỗ hai tay nắm | `THU`, `CAM` |
| Đứng chống giáo | `DUNG` |
| Tay mang giáo khi đi, chạy, ngồi | `BUONG`, `THAP` |
| Thế đỡ | `CHE` |
| Điểm cuối của các cú đâm | `DAM` |
| Ngón tay ôm cán | `khung.py`: `NAM_GIAO` |
| Một động tác | Hàm cùng tên (`don1`, `don_manh`, ...) |

Sửa xong thì chạy hai lệnh này, rồi nhập vào Unreal như các động tác khác:

```powershell
python chay.py bo_giao.py TN_Giao_Don1
python chay.py xuat_unreal.py --dong TN_Giao_Don1
```

Bốn đòn trong chuỗi nối tiếp nhau, nên sửa `Don1` thì tính lại và xuất cả `Don2`. Không ghi tên nào thì lệnh đầu tính lại hết 39 động tác.

### Cầm katana hai tay

Tên đầy đủ là `TN_Katana_` cộng tên trong bảng. Khi đánh và đỡ thì hai tay cùng nắm chuôi, tay phải sát chuôi chắn, tay trái ở cuối chuôi. Đứng chơi, đi, chạy, ngồi, nhảy thì tay phải cầm một mình. Xem trong `nguoi_mac_dinh.blend`, sau phần cầm giáo.

| Đòn | Là gì | Số khung | Chạm mục tiêu | Lăn hoặc nối đòn từ | Di chuyển |
| --- | --- | --- | --- | --- | --- |
| `Don1` | Chém chéo từ vai phải xuống hông trái | 36 | 10 | 15 (nối `Don2`) | tới 0,42 m |
| `Don2` | Chém chéo ngược lại, từ vai trái xuống hông phải | 38 | 10 | 17 (nối `Don3`) | tới 0,30 m |
| `Don3` | Chém ngang từ phải sang trái | 46 | 11 | 20 (nối `Don4`) | tới 0,40 m |
| `Don4` | Giơ cao quá đầu rồi bổ xuống, kết chuỗi | 60 | 19 | 30 | tới 0,58 m |
| `DonManh` | Chém chéo mạnh, bước dài, dồn cả người | 64 | 21 | 36 | tới 0,90 m |
| `DonTuLuc` | Tụ lực: giấu kiếm bên hông phải, giữ ở khung 19 đến 46, rồi lao tới chém ngang | 106 | 57 | 76 | tới 1,50 m |
| `DonChay` | Chém ngang khi đang chạy nhanh | 48 | 13 | 26 | tới 2,60 m |
| `DonLan` | Đâm thẳng bằng hai tay ngay sau khi lăn | 46 | 14 | 20 | tới 0,85 m |
| `DonNhay` | Nhảy lên, bổ kiếm xuống | 68 | 36 |  | tới 1,45 m |
| `DonNhayKhong` | Như trên, bỏ phần bay lên vì độ cao do game quyết định. Game dùng bản này | 68 | 36 |  | tới 1,45 m |
| `Gat` | Gạt vũ khí của đối thủ | 32 | 7 | 20 | tại chỗ |
| `Huc` | Thúc chuôi kiếm vào mặt | 42 | 12 | 23 | tới 0,40 m |

Các động tác thường có cùng tên với bộ giáo.

Muốn chỉnh thì sửa `bo_katana.py` trong `hoang_hiep`. Thế thủ nằm ở `THU` và `CAM`, thế đỡ ở `CHE`, ngón tay ôm chuôi ở `NAM_KATANA` trong `khung.py`, mỗi đòn là một hàm cùng tên (`don1`, `don_manh`, ...). Sửa xong thì chạy như bộ giáo:

```powershell
python chay.py bo_katana.py TN_Katana_Don1
python chay.py xuat_unreal.py --dong TN_Katana_Don1
```

## Vũ khí

Vũ khí là **món rời**, không thuộc về nhân vật nào. Mỗi món một thư mục trong `blender/vu_khi`. Katana và khiên của samurai vẫn nằm trong thư mục samurai vì vỏ kiếm gắn liền với bộ giáp.

| Trong `vu_khi/giao` | Nội dung |
| --- | --- |
| `giao.blend` | Cây giáo dài 2,30 m, 6.080 tam giác |
| `giao.py` | Dựng cây giáo và ảnh vật liệu. Chạy không kèm gì là dựng lại, kèm `--xuat` là xuất cho Unreal, kèm `--deo` là tính lại chỗ đeo sau lưng |
| `parts/`, `tex/` | Mô hình và ảnh dùng khi ghép vào file xem |

`vu_khi/katana` cũng chia như vậy: katana hai tay và vỏ kiếm, lưỡi giống katana của samurai, chuôi dài hơn 4 cm cho hai tay nắm. Dựng lại bằng `katana.py`.

**Thêm một vũ khí mới:**

1. Chép thư mục `vu_khi/giao` thành thư mục mới rồi sửa phần dựng hình. Chỗ tay phải nắm phải nằm đúng ở `KIEM["tam"]`, thân vũ khí chạy theo `KIEM["huong"]` (cả hai trong `khung.py`), như vậy vào game là khớp tay ngay.
2. Cùng kiểu cầm với món đã có (ví dụ một cây giáo khác) thì không phải làm động tác mới.
3. Kiểu cầm mới thì viết một bộ động tác như `bo_giao.py`.
4. Nhập vào Unreal theo phần vũ khí trong README của project Unreal.

## Bộ động tác dùng chung

Cả 82 động tác của Hoang Hiệp và 150 động tác `TN_` nằm trên bộ xương Manny của Unreal, nên **mọi nhân vật dùng bộ xương đó đều diễn được**, không riêng Hoang Hiệp. Đã nhập thử vào một bản sao của project Unreal: các khớp kiểm tra đúng vị trí, và chạy được trên cả Manny lẫn Quinn. Hai boss có bộ xương riêng nên không dùng được bộ này.

Nằm trong `blender/nhan_vat/dong_tac_chung`:

| Trong thư mục đó | Nội dung |
| --- | --- |
| `dong_tac_chung.blend` | Người mẫu trơn, không giáp, mang đủ động tác. Nhấn `Space` để xem |
| `fbx/` | Mỗi động tác một file để nhập vào Unreal. Không đưa lên Git vì tạo lại được bằng lệnh dưới |

**Nhân vật mới** chỉ cần dựng trên bộ xương Manny (lấy `khung.py` của Hoang Hiệp làm mẫu) là dùng được ngay. Áo choàng, vạt áo thì mỗi nhân vật tự làm riêng, vì file dùng chung chỉ có phần thân người.

**Nhập vào Unreal:** kéo file FBX vào Content Browser, chọn skeleton `SK_Mannequin`. Động tác nào có ghi di chuyển thì mở ra và bật **Enable Root Motion** nếu muốn nhân vật tự dịch theo động tác.

**Nhảy trong game** ghép từ ba động tác: `NhayLen` lúc bấm nhảy, `TrenKhong` lặp khi còn trên không, rồi `TiepDat` hoặc `TiepDatManh` lúc chạm đất. Độ cao do game quyết định, động tác chỉ có dáng người.

Sau khi sửa động tác, chạy lại ở thư mục `blender/nhan_vat/hoang_hiep`:

```powershell
python chay.py xuat_chung.py
python chay.py xuat_chung.py --fbx
```

Muốn xuất riêng vài động tác thì ghi thêm tên vào sau `--fbx`, ví dụ `--fbx NhayLen TayKhong_Di`.

## Thang gỗ và chòi canh

Nằm trong `blender/do_vat/thang_go`. Trong map Unreal, chòi đứng ở khoảng sân đổ nát giữa cầu gỗ và cầu dây.

| Trong thư mục đó | Nội dung |
| --- | --- |
| `thang_choi.blend` | Chòi canh và thang đã lắp, để xem và lấy số đo |
| `dung_thang.py`, `khoi.py` | Code dựng hình. Lệnh dưới **ghi đè** `thang_choi.blend` và `fbx/` |
| `ve_tex.py`, `tex/` | Code vẽ ảnh vật liệu gỗ, dây, sắt và các ảnh đó |
| `fbx/` | Chòi và từng đoạn thang để nhập vào Unreal. Thang ghép từ các đoạn nên dài bao nhiêu cũng được |

```powershell
& "D:\Blender Foundation\Blender 5.2\blender.exe" -b --factory-startup --python blender/do_vat/thang_go/dung_thang.py
```

Đưa sang Unreal: xem mục **Cầu thang và thang leo** trong README bên project Unreal.

## Lệnh cho map 1

Chạy ở thư mục gốc của project (PowerShell):

```powershell
$blender = "D:\Blender Foundation\Blender 5.2\blender.exe"
& $blender -b --factory-startup --python blender/build_map.py
& $blender -b --factory-startup --python blender/check_map.py
& $blender -b blender/gothic_map.blend --python blender/render.py -- 100 48
```

`build_map.py` **ghi đè** `gothic_map.blend` và `gothic_map.glb`. Nếu chỉnh map bằng tay, hãy lưu sang tên khác.

## Ghi chú

- Đơn vị là mét. Người chơi bắt đầu ở object `PlayerStart`, đi theo hướng +Y của Blender (-Z trong glTF).
- `.glb` không chứa sương mù, bụi, mặt trăng, bầu trời và đèn (kể cả ánh vàng ở cổng trong vườn tượng). Các phần này phải dựng lại trong game.
- File `.blend`, `.glb`, `.png` được lưu bằng Git LFS. Chạy `git lfs install` một lần trên mỗi máy.
