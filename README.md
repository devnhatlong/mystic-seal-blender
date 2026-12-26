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
| `blender/seal_path.blend` | Map gốc, có 23 camera: `Cam_01`..`Cam_16` theo thứ tự đường đi, `Cam_17`..`Cam_23` quanh sân ấn và tượng |
| `public/models/seal_path_web.glb` | **Bản dùng trong game**: đã giảm lưới, nén Draco, ảnh WebP (Three.js cần `DRACOLoader`; WebP đọc được sẵn). Cửa là 2 object `DoorL`, `DoorR`, gốc xoay ở bản lề |
| `public/models/seal_path_blockers.glb` | Tường và sàn vô hình chặn rơi vực, kèm mặt chắn trong tường bên trái sân vỡ: chỉ dùng để va chạm, không hiển thị |
| `public/models/seal_path.glb` | Bản đầy đủ, chưa nén |
| `blender/seal_path/zones/` | Code từng khu: chapel, terrace, crossing, garden, vista. Khu tượng tách riêng: `arena.py` (sân tròn), `statue.py` (tượng, bệ), `litter.py` (lá rụng, bụi hoa), `yard.py` (phần sân mới khi tường phải lùi ra) |
| `blender/seal_path/world.py` | Địa hình, trời, sương, ánh sáng, camera |
| `blender/seal_path/walk.py` | Kiểm tra đường đi: lộ trình chính phải thông, và lối bên trái sân vỡ phải bít kín để người chơi chỉ đi bằng cầu gỗ. Tự chạy khi xuất file game |
| `blender/seal_path/kit.py` | Bộ dựng hình và vật liệu dùng chung |
| `blender/seal_path/plants_atlas.py` | Vẽ ảnh lá, cỏ, dương xỉ `plants/atlas.png` cho cây cỏ. Chỉ cần chạy lại khi muốn đổi hình lá: `python blender/seal_path/plants_atlas.py` (cần `numpy`, `scipy`, `Pillow`) |
| `blender/seal_path/litter_atlas.py` | Vẽ ảnh lá rụng, hoa `plants/litter.png`, chạy giống `plants_atlas.py` |
| `blender/seal_path/leaf_sides.py` | Tự chạy khi xuất `.glb`: thêm mặt sau cho lá cỏ để không bị đen trong game |
| `renders/seal_path/` | Ảnh render 23 góc |

```powershell
& $blender -b --factory-startup --python blender/seal_path/build.py
& $blender -b --factory-startup blender/seal_path.blend --python blender/seal_path/export_game.py
& $blender -b --factory-startup --python blender/seal_path/check_glb.py -- seal_path_web.glb
& $blender -b blender/seal_path.blend --python blender/seal_path/shots.py -- 1-23 100 32 renders/seal_path
```

`build.py` **ghi đè** `seal_path.blend` và `seal_path.glb`. Sau đó chạy `export_game.py` để cập nhật 2 file dùng trong game.

**Kéo tường cổng vàng:** tường, cổng, gờ chạm và hai tượng canh là một vật `GardenWallsRight`; dây leo, đèn và bụi sáng là con của nó nên đi theo. Trong Blender: bấm vào tường, nhấn `G` rồi `X`, di chuột, bấm trái để đặt. Lưu lại rồi chạy `export_game.py`. Muốn giữ cả khi chạy lại `build.py` thì sửa `BACK` trong `zones/garden.py`.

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
