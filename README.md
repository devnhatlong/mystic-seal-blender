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

Hiệp sĩ lang thang (The Vagrant Knight): cao 1,86 m tới đỉnh mũ, khoảng 111.000 tam giác. Dùng **đúng bộ xương của nhân vật đang điều khiển trong game** (Manny), thêm xương cho áo choàng, vạt áo, dây thừng, khăn, kính mũ, kiếm, khiên và vỏ kiếm. Chưa đưa sang Unreal.

![Hoang Hiệp đặt cạnh bản thiết kế](blender/nhan_vat/hoang_hiep/anh/hh_chien.png)

Tất cả nằm trong `blender/nhan_vat/hoang_hiep`.

| Trong thư mục đó | Nội dung |
| --- | --- |
| `hoang_hiep.blend` | Nhân vật hoàn chỉnh. Nhấn `Z` chọn **Material Preview** để xem màu, `Space` để xem động tác |
| `khung.py` | Tỉ lệ, bộ xương, các thế đứng |
| `bo_phan/` | Code dựng từng phần: `than` (giáp ngực, khăn xanh), `vat` (vạt áo, lưới xích, dây lưng), `tay`, `chan`, `dau` (mũ, mặt, mũ trùm), `vu_khi` (kiếm, khiên, vỏ kiếm), `choang` (áo choàng) |
| `vat_lieu.py` | Vật liệu dùng chung: thép gỉ, da, vải, xích |
| `lap_rap.py` | Ghép các phần, gắn xương, làm động tác, xuất FBX |
| `don/` | Các đòn đánh. File `_tk.py` là bản thiết kế để sửa, file cùng tên không có `_tk` do máy tính ra |
| `giai_tay.py` | Tự tìm chuyển động cánh tay cầm kiếm: khớp không vượt quá sức người, lưỡi đi đúng hướng chém, không đâm vào người hay khiên |
| `thiet_ke_don.py`, `don_danh.py` | Code tính phần còn lại của đòn đánh: thân, bước chân, khiên, áo choàng bay theo |
| `tex/` | Ảnh vật liệu |
| `ref/` | Ảnh thiết kế |
| `anh/` | Ảnh dựng trong Blender đặt cạnh bản thiết kế |

**Bốn động tác:** `TrinhDien` (đang bật: đứng thở, bước vào thế chiến đấu, chém một đòn, rồi quay về), `DungTho` (lặp 6 giây), `ChienDau` (lặp 4 giây), `DanhNhe1` (đòn chém nhẹ, 44 khung).

**Đòn chém `DanhNhe1`** bắt đầu và kết thúc ở thế chiến đấu, nhân vật tiến lên 42 cm. Trong `TrinhDien`, đòn nằm ở khung 336 đến 380.

| Đoạn | Khung | Ghi chú |
| --- | --- | --- |
| Lấy đà | 0 đến 10 | Khuỷu tay cao hơn vai từ khung 7 đến 11 |
| Chém | 10 đến 17 | Lưỡi chạm mục tiêu ở khung 15, nên tính sát thương ở khung 14 đến 16 |
| Theo đà | 17 đến 23 | |
| Thu kiếm | 23 đến 44 | Nên cho lăn hoặc nối đòn từ khoảng khung 30 |

Muốn chỉnh đòn thì sửa `don/danh_nhe_1_tk.py`:

| Trong file | Dùng để chỉnh |
| --- | --- |
| `THAN` | Hông, lưng, đầu, vai, tay khiên, bước chân, theo từng khung |
| `MOC` | Vài điểm mà bàn tay, mũi kiếm hoặc lưỡi kiếm phải đi qua. Máy tự tìm phần còn lại của cánh tay |
| `NANG` | Cánh tay trên phải nâng **ít nhất** bao nhiêu độ (0 là buông xuôi, 90 là ngang vai). Tăng số này nếu lúc vung còn thấy kẹp nách |
| `DANG`, `KHOP` | Cánh tay trên được nâng **nhiều nhất** bao nhiêu độ (phải lớn hơn `NANG`), cổ tay và cẳng tay được gập, xoay tới đâu |

Sau đó chạy lệnh đầu để tính lại (khoảng 40 giây), rồi chạy lệnh sau để ghép vào file `.blend` (lệnh này **ghi đè** `hoang_hiep.blend`):

```powershell
python chay.py thiet_ke_don.py danh_nhe_1
python chay.py lap_rap.py
```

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

Chỉ xuất riêng đòn chém (nhân vật kèm động tác `DanhNhe1`):

```powershell
python chay.py lap_rap.py --xuat --dong DanhNhe1
```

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
