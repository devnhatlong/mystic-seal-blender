# Thực hành: từ Blender sang Unreal và viết code đầu tiên

Bạn sẽ làm một cánh cổng đá trong Blender, đưa sang Unreal, viết code cho cổng tự mở khi nhân vật lại gần, rồi dùng script xếp thành vòng đá. Làm trên **project tập riêng**, nên có hỏng cũng không ảnh hưởng `MysticSealUE`.

Các bước đi như sau:

```
Blender (.blend)  →  xuất .glb  →  Unreal nhập thành .uasset  →  đặt vào level  →  thêm code
```

- [ ] Bài 1: Tạo project
- [ ] Bài 2: Làm cổng trong Blender và xuất file
- [ ] Bài 3: Đưa cổng vào Unreal và viết code cho nó tự mở
- [ ] Bài 4: Dùng script Python xếp vòng đá
- [ ] Bài 5: Tự đưa một vật của map thật sang bằng tay
- [ ] Bài 6: Tự nhập cả map bằng tay
- [ ] Bài 7: Để lệnh làm thay

## Bài 1: Tạo project

1. Mở Unreal: nhấn phím `Windows`, gõ `Unreal Engine`, rồi Enter. Hoặc chạy lệnh này:

```powershell
& "E:\UnrealEngine\UE_5.8\Engine\Binaries\Win64\UnrealEditor.exe"
```

2. Bấm **New Project**, chọn **Games**, rồi chọn **Third Person**.
3. Ở phần cài đặt của project:
   - Chọn **Blueprint**, không chọn C++ (C++ phải cài thêm Visual Studio).
   - **Variant**: để **None**.
   - **Quality Preset**: chọn **Scalable** cho nhẹ máy.
   - **Project Location**: `D:\Develop\Game`
   - **Project Name**: `ThucHanh`
4. Bấm **Create** và chờ. Lần đầu có thể mất vài phút.
5. Nhấn `Alt + P` để chơi thử, rồi **bấm chuột vào khung hình** thì nhân vật mới nhận phím. Đi bằng `W A S D`, nhảy bằng `Space`, dừng bằng `Esc`.

**Xong khi:** bạn điều khiển được nhân vật xám chạy trong sân mẫu.

## Bài 2: Làm cổng trong Blender và xuất file

1. Mở Blender với file mới (**File → New → General**). Đừng làm trong `seal_path.blend`.
2. Bấm vào khối lập phương có sẵn. Nhấn `F2`, đặt tên `Cong`.
3. Nhấn `N` để mở bảng bên phải, chọn thẻ **Item**, rồi nhập:
   - **Dimensions**: X = 3, Y = 0.4, Z = 4 (mét)
   - **Location**: X = 0, Y = 0, Z = 2, để chân cổng nằm đúng tâm (0, 0, 0)

   Tâm (0, 0, 0) của Blender sẽ thành điểm cầm của vật trong Unreal. Vật để xa tâm bao nhiêu thì vào Unreal lệch khỏi điểm cầm bấy nhiêu.
4. Đưa chuột vào khung 3D, nhấn `Ctrl + A`, chọn **All Transforms** để chốt kích thước. Lần này bỏ qua cũng không sao vì Unreal tự gộp khi nhập, nhưng nên tập thành thói quen: vật có xương hoặc chuyển động mà quên bước này thì dễ bị méo.
5. Đổi màu: mở thẻ **Material** (hình quả cầu) ở cột phải, bấm **Base Color** và chọn màu nâu đá. Khung 3D có thể vẫn hiện màu xám; muốn xem màu thật, đưa chuột vào khung 3D, nhấn `Z` rồi chọn **Material Preview**.
6. Vẫn để cổng đang được chọn, vào **File → Export → glTF 2.0 (.glb/.gltf)**:
   - Ở mục **Include**, tick **Selected Objects**.
   - Lưu thành `D:\Develop\Game\mystic-seal\hoc\cong.glb`

**Xong khi:** thư mục `hoc` có file `cong.glb`.

**Vật liệu:** glTF chỉ mang theo màu, độ nhám và **ảnh** gắn vào Principled BSDF. Hoa văn tạo bằng nút (Noise, Voronoi...) sẽ mất, muốn giữ thì phải nướng (bake) thành ảnh trước.

## Bài 3: Cổng tự mở bằng Blueprint

Blueprint là code dạng nối dây của Unreal, không phải gõ chữ.

### Đưa cổng vào

1. Trong Unreal, mở **Content Browser** (`Ctrl + Space`). Bấm chuột phải vào chỗ trống, chọn **New Folder**, đặt tên `DoCuaToi`, rồi mở thư mục đó.
2. Kéo file `cong.glb` từ Windows vào đây, bấm **Import**. Mở các thư mục con tới khi thấy lưới `cong` (loại **Static Mesh**).

### Tạo Blueprint

3. Quay lại thư mục `DoCuaToi`, bấm chuột phải → **Blueprint Class** → **Actor**. Đặt tên `BP_Cong` và nhấp đúp để mở.
4. Ở khung **Components** bên trái, bấm **Add**, gõ `Static Mesh`, rồi **bấm chuột vào đúng dòng Static Mesh**, đặt tên `Cua`. Đừng nhấn Enter, vì Enter chọn dòng đầu tiên là một khối có sẵn (như Cube), và cổng sẽ bị màu xám. Ở khung **Details** bên phải, mục **Static Mesh** chọn `cong`.
5. Bấm vào **DefaultSceneRoot** trước, rồi **Add → Box Collision**, đặt tên `VungMo`. Đây là vùng vô hình để biết ai đang lại gần. Trong **Details** đặt:
   - **Location**: X = 0, Y = 0, Z = 200
   - **Box Extent**: 300, 300, 200

   `VungMo` phải nằm ngang hàng với `Cua`. Nếu nó thụt vào bên dưới `Cua`, hãy kéo nó thả lên `DefaultSceneRoot` rồi chọn **Attach** (đừng chọn **Make New Root**).

### Nối code

6. Ở khung **My Blueprint**, bấm dấu **+** cạnh **Variables**, đặt tên `Dich`, đổi kiểu thành **Vector**. Biến này giữ vị trí mà cổng cần trượt tới.
7. Mở thẻ **Event Graph**. Unreal đặt sẵn vài nút mờ, trong đó có **Event ActorBeginOverlap** (có ai bước vào).
8. Thêm các nút còn lại:
   - Chuột phải vào chỗ trống, gõ `ActorEndOverlap`, chọn **Event ActorEndOverlap** (có ai bước ra).
   - Kéo biến `Dich` thả vào giữa, chọn **Set Dich**. Làm hai lần.
   - Kéo `Dich` thả vào, chọn **Get Dich**.
   - Kéo `Cua` từ khung Components thả vào.
   - Chuột phải, gõ `Move Component To` và chọn nút đó.
9. Nối dây (kéo từ chấm này sang chấm kia) theo sơ đồ:

```
Event ActorBeginOverlap ──► Set Dich (0, 0, -410) ──┐
                                                    ├──► Move  [Move Component To]
Event ActorEndOverlap ────► Set Dich (0, 0, 0) ─────┘
                                     Cua      ──►  Component
                                     Get Dich ──►  Target Relative Location
                                     1.5      ──►  Over Time (gõ số vào ô)
```

10. Bấm **Compile** rồi **Save**.
11. Quay lại level, kéo `BP_Cong` từ Content Browser đặt lên sàn. Nhấn `Alt + P`, bấm chuột vào khung hình và chạy lại gần.

**Xong khi:** lại gần thì cổng tụt xuống đất, đi xa thì cổng trồi lên.

**Vì sao -410?** Cổng cao 4 mét, Unreal tính bằng cm, nên tụt 410 là khuất hẳn dưới sàn.

**Thử thêm:** đổi **Over Time** thành 0.3 rồi 4, hoặc đổi `Set Dich` phía trên từ (0, 0, -410) thành (310, 0, 0) để cổng trượt ngang.

## Bài 4: Script Python xếp vòng đá

Blueprint chạy **trong game**. Python chạy **trong lúc làm game**, để máy làm thay việc lặp lại như nhập file, đặt hàng loạt đồ vật.

1. Mở [nhap_do.py](nhap_do.py) bằng VS Code và đọc qua. Script làm ba việc: nhập `cong.glb`, xóa vòng đá cũ, đặt 8 cổng lên vòng tròn.
2. Quay lại cửa sổ level (cửa sổ `BP_Cong` không có mục này), vào **Tools → Execute Python Script...** và chọn file đó.
3. Sửa `SO_CONG = 12` hoặc `BAN_KINH = 900`, lưu file, chạy lại. Vòng đá cũ được thay bằng vòng mới.

**Xong khi:** có 8 cổng đứng thành vòng quanh sân. Nhấn `Ctrl + S` nếu muốn giữ.

![Vòng đá trong sân mẫu](ket_qua_vong_da.jpg)

Cổng thứ chín đứng chéo bên trái trong ảnh là `BP_Cong` của bài 3.

**Nếu không thấy gì:** mở **Window → Output Log**, dòng chữ đỏ cuối cùng cho biết lỗi gì.

## Bài 5: Tự đưa một vật của map thật sang bằng tay

Cách làm y như cổng ở bài 2 và 3: xuất từ Blender, nhập vào Unreal, đặt vào chỗ. Lần này là bức tượng cạnh cổng vườn.

### Trong Blender

1. Mở `D:\Develop\Game\mystic-seal\blender\seal_path.blend` và xoay tượng:
   - Ở **Outliner** (góc trên bên phải), gõ `GateWarden` vào ô tìm kiếm rồi bấm vào đúng tên đó (không phải `GateWarden.001`, đó là tượng bên kia cổng).
   - Trên khung 3D, vào **View → Frame Selected** để bay tới tượng.
   - Đưa chuột vào khung 3D, nhấn lần lượt `R`, `Z`, gõ `90`, `Enter`. Nhấn `Ctrl + S`. Đã xoay và lưu từ trước rồi thì bỏ qua dòng này.

   Đừng thử với bia mộ: bia dính liền với nền sân trong vật `GardenPaving`, dời bia là dời cả sân.
2. Vẫn để tượng được chọn, vào **File → Export → glTF 2.0 (.glb/.gltf)**. Ở mục **Include**, tick **Selected Objects**. Lưu thành `D:\Develop\Game\mystic-seal\hoc\GateWarden.glb`.

### Trong Unreal

3. Đóng project `ThucHanh`, mở `D:\Develop\Game\MysticSealUE\MysticSealUE.uproject`. Nên đóng Blender cho nhẹ máy.
4. Nhấn `Ctrl + Space`, bấm vào thư mục **Content**, bấm chuột phải vào chỗ trống → **New Folder**, đặt tên `TuLam` rồi mở nó.
5. Bấm chuột phải vào chỗ trống → **Import to Current Folder**, chọn `GateWarden.glb`. Ở bảng cài đặt, gõ `nanite` vào ô tìm kiếm, bỏ tick **Build Nanite**, rồi bấm **Import**. Project này tắt Nanite, để tick thì tượng có thể bị giảm chi tiết.
6. Mở các thư mục con tới khi thấy lưới `GateWarden` (loại **Static Mesh**), nhấp đúp vào nó. Ở khung **Details**, gõ `complexity` vào ô tìm, đổi **Collision Complexity** thành **Use Complex Collision As Simple**. Nhấn `Ctrl + S` rồi đóng cửa sổ đó.

   Việc này cho nhân vật va chạm theo đúng hình bức tượng. Nếu bỏ qua, Unreal bọc tượng bằng một khối thô, có thể to hơn hình thật.
7. Ở cửa sổ chính, gõ `GateWarden` vào ô **Search** của **Outliner**. Bấm vào dòng `GateWarden` (không phải `GateWarden_001`) rồi nhấn `Delete` để bỏ tượng cũ.
8. Nhấn `Ctrl + Space` để mở lại Content Browser (bảng này tự đóng khi bạn bấm sang chỗ khác). Kéo lưới `GateWarden` thả vào khung 3D. Trong **Details**, đặt **Location** là `0`, `0`, `0`, gõ xong nhấn `Enter`. Tượng nhảy về đúng chỗ cạnh cổng vườn. Đưa chuột vào khung 3D, nhấn `F` để bay tới xem.

   **Vì sao là 0, 0, 0?** Khi nhập, Unreal gộp luôn vị trí trong Blender vào lưới. Hai bên dùng chung một tâm nên đặt ở tâm là khớp với map.
9. Nhấn `Ctrl + Shift + S` để lưu hết: cả level, lưới, vật liệu và ảnh (`Ctrl + S` chỉ lưu level). Rồi nhấn `Alt + P` để đi tới xem.

**Xong khi:** tượng đứng đúng chỗ cũ nhưng quay hướng khác, và nhân vật không đi xuyên qua được.

**Làm sai?** Nhấn `Ctrl + Z`. Chưa lưu thì đóng Unreal, chọn **Don't Save** là map trở lại như trước. Đã lưu rồi thì lệnh ở bài 7 dựng lại được tượng.

## Bài 6: Tự nhập cả map bằng tay

Làm trong một level mới của `MysticSealUE`, vì project này đã chỉnh đồ họa nhẹ cho card 4 GB. Level `SealPath` đang có không bị đụng tới.

### Xuất cả map từ Blender

1. Mở `seal_path.blend` và ẩn các khối sương, nhân vật đi thử của Blender. Để nguyên thì sang Unreal chúng thành những khối đặc che cả map.
   - Ở **Outliner**, xóa hết chữ trong ô tìm kiếm. Kéo mép dưới của khung này xuống cho nó cao lên.
   - Tìm nhóm `FX`, bấm mũi tên bên trái để mở ra. Bên trong có `Embers`, rồi tới 13 dòng bắt đầu bằng `FogVolume`.
   - Giữ chuột vào biểu tượng **con mắt** của dòng `FogVolume` đầu tiên, kéo dọc xuống tới dòng `FogVolumeWardenDust` rồi thả. Đừng bấm con mắt của chính dòng `FX`, vì sẽ mất luôn `Embers`.
   - Cuộn xuống cuối, bấm con mắt của nhóm `Preview`.

   Đừng dùng ô tìm kiếm ở bước này: khi tìm, Outliner hiện cả nhóm `Garden`, kéo ngang qua là ẩn mất cả khu vườn. Làm xong, con mắt của `FX`, `Embers` và `Garden` vẫn phải mở.
2. Vào **File → Export → glTF 2.0**. Các mục ở cột bên phải đang gập, bấm mũi tên cạnh tên để mở:
   - **Include**: bỏ tick **Selected Objects**, tick **Visible Objects**.
   - **Data**, mở tiếp **Material** bên trong: ô **Images** chọn **JPEG Format (.jpg)** cho nhẹ.
   - **Animation**: bỏ tick ô vuông ngay cạnh chữ.
   - Lưu thành `D:\Develop\Game\mystic-seal\hoc\ca_map.glb`
3. Vào **File → Revert**, Blender hỏi lại thì bấm **Revert**. Các khối sương hiện lại. Đừng nhấn `Ctrl + S` lúc chúng đang ẩn.

### Nhập vào Unreal

4. Mở `MysticSealUE`. Vào **File → New Level**, chọn **Basic**, bấm **Create**. Nhấn `Ctrl + S`, tạo thư mục mới `TuLamMap` trong **Content** rồi lưu level vào đó với tên `MapTuLam`.
5. Trong **Outliner**, bấm vào `Floor` rồi nhấn `Delete`.
6. Vào **File → Import Into Level...**, chọn `ca_map.glb`. Unreal hỏi thư mục để cất, bấm vào `TuLamMap` rồi **OK**. Ở bảng cài đặt, gõ `nanite` vào ô tìm kiếm, bỏ tick **Build Nanite**, bấm **Import** và chờ.

   Phải dùng **Import Into Level**. Nếu kéo file vào Content Browser như cổng đá, bạn chỉ nhận được hơn 100 lưới rời, không được xếp thành map.

### Cho nhân vật đứng được trên map

7. Trong Content Browser, mở `TuLamMap` → `ca_map` → `StaticMeshes`, bấm vào một lưới rồi nhấn `Ctrl + A`. Bấm chuột phải vào một lưới → **Asset Actions → Edit Selection in Property Matrix**. Ở khung bên phải, bấm sang thẻ **Details**, gõ `complexity` vào ô tìm, đổi **Collision Complexity** thành **Use Complex Collision As Simple**. Đừng bấm vào dòng nào ở bảng bên trái, vì bấm dòng nào thì chỉ sửa dòng đó. Đóng bảng, nhấn `Ctrl + Shift + S`.
8. Cho nhân vật đi xuyên qua cỏ lá:
   - Trong Outliner, gõ `Foliage -Turf` (có chữ Foliage nhưng không có Turf).
   - Bấm dòng `BareTreeFoliage0`, kéo xuống cuối, giữ `Shift` bấm dòng `TowerFoliage`.
   - Giữ `Ctrl` bấm dòng `GardenWallsRight` để bỏ chọn nó, vì đó là bức tường. Đáy Outliner phải ghi **40 selected**.
   - Trong Details, đổi **Collision Presets** thành **NoCollision**. Không thấy ô này là do lỡ chọn dính dòng `Scene` ở trên cùng.
   - Gõ `Embers`, bấm đúng dòng `Embers` và đổi y như vậy.
9. Gõ `PlayerStart` vào Outliner. Có hai dòng: chọn dòng có cột **Type** là **PlayerStart**, đặt **Location** là `0`, `2000`, `100` và **Rotation** là `0`, `0`, `-90`. Đó là giữa sảnh, nhìn ra cửa.
10. Nhấn `Ctrl + Shift + S`, rồi `Alt + P` để đi thử.

**Xong khi:** nhân vật đứng trong sảnh, đi ra được tới sân và cầu.

**Map sẽ không giống bản chính:** trời ban ngày, cỏ đứng yên, lá nhìn từ phía sau có thể hơi tối. Bước ra mép vực là rơi mãi không dừng, lỡ rơi thì nhấn `Esc` rồi `Alt + P` để chơi lại. Muốn giống thì phải tự thêm tiếp:

| Còn thiếu | Tự làm ở đâu |
| --- | --- |
| Tường vô hình chặn vực | Nhập thêm `public\models\seal_path_blockers.glb` như bước 6. Nhấp đúp lưới `Blockers`, đổi **Collision Complexity** như bước 7, rồi gõ `double sided` và tick **Double Sided Geometry** (thiếu ô này thì có chỗ đi xuyên qua tường). Cuối cùng chọn vật `Blockers` trong Outliner, tick **Actor Hidden In Game** |
| Trời tối, sương | Chỉnh **Intensity** và **Light Color** của `DirectionalLight`, **Fog Density** của `ExponentialHeightFog` |
| 20 cái đèn | Đặt từng cái bằng **Place Actors → Lights** |
| Gió, cỏ rẽ, lá bay | Viết vật liệu và Blueprint riêng, phần khó nhất |

Tập xong, muốn bỏ thì mở lại level `SealPath` (nhấp đúp vào nó trong `Content/SealPath/Maps`), rồi xóa thư mục `TuLamMap` và file `hoc\ca_map.glb`. Hai thứ này nặng, đừng đưa lên Git.

## Bài 7: Để lệnh làm thay

Bạn vừa làm tay hết một lượt. Mỗi lần sửa map trong Blender lại phải làm lại từ đầu, nên tôi viết lệnh làm đúng các bước đó, thêm cả đèn, sương, gió. Bạn không bắt buộc phải dùng: sửa một hai vật thì làm như bài 5 cũng được.

1. Sửa và lưu map trong Blender.
2. Nếu bạn đã tự đặt tượng `GateWarden` (hoặc vật khác của map) vào level `SealPath` như bài 5, hãy xóa nó trước:
   - Mở level `SealPath` bằng cách nhấp đúp vào nó trong `Content/SealPath/Maps`. Level `MapTuLam` của bài 6 cũng có vật tên `GateWarden`, đừng xóa nhầm.
   - Bấm vào vật đó trong **Outliner**, nhấn `Delete` rồi `Ctrl + S`.

   Lệnh sẽ đưa bản mới từ Blender sang, để cả hai thì có hai tượng chồng nhau.
3. **Đóng Unreal.** Đừng mở lại cho tới khi lệnh ở bước sau báo `XONG`. Mở giữa chừng thì cỏ hiện thành tấm trắng, đá hiện ô ca rô.
4. Nhấn phím `Windows`, gõ `PowerShell`, nhấn `Enter`. Chép lệnh dưới đây, bấm chuột phải vào cửa sổ vừa mở để dán, rồi nhấn `Enter`. Chờ khoảng 2–3 phút, tới khi thấy dòng `XONG`:

```powershell
powershell -ExecutionPolicy RemoteSigned -File "D:\Develop\Game\MysticSealUE\Scripts\cap_nhat_map.ps1"
```

   Nếu lệnh dừng, xem các dòng bắt đầu bằng `WALK`. Map trong Unreal lúc này vẫn nguyên.
   - `BLOCKED ... by X`: vật `X` đang chắn lối đi. Dời nó ra chỗ khác.
   - `STEP ... at (x, y)`: có vật thấp nằm trên lối đi, hoặc nền bị lệch. `HOLE ... at (x, y)`: lối đi mất nền. Hai số trong ngoặc là vị trí X, Y trong Blender.
   - `WALK LEFT` mà không có chữ `bit kin`: tường bên trái sân trước bị hở, hoặc có vật để trèo qua. Trả vật vừa dời ở đó về chỗ cũ.

   Sửa xong, lưu trong Blender rồi chạy lại.

5. Mở lại `MysticSealUE.uproject`. Tìm vật vừa sửa trong **Outliner**, bấm vào, đưa chuột vào khung 3D rồi nhấn `F`.

**Lỡ sửa hỏng, hoặc tập xong muốn trả lại như cũ:**

- **Chưa lưu:** trong Blender vào **File → Revert**.
- **Đã lưu:** đóng Blender, chạy lệnh dưới đây để lấy lại bản đã commit gần nhất, rồi chạy lại lệnh ở bước 4. Lệnh này bỏ mọi thay đổi chưa commit trong `seal_path.blend`.

```powershell
git -C "D:\Develop\Game\mystic-seal" restore blender/seal_path.blend
```

### Lệnh đó gọi những code nào

Hầu hết ở `D:\Develop\Game\MysticSealUE\Scripts`, mở bằng VS Code được. Lệnh cập nhật chạy theo thứ tự từ trên xuống:

| File | Việc | Giống bài |
| --- | --- | --- |
| `cap_nhat_map.ps1` | Gọi lần lượt các file dưới | |
| `export_game.py` (ở `mystic-seal\blender\seal_path`) | Kiểm tra lối đi, xuất tường vô hình chặn vực | |
| `xuat_glb.py` | Xuất hình của map từ Blender | Bài 6, bước 1–2 |
| `lay_tu_blender.py` | Lấy đèn và bầu trời từ Blender | |
| `nhap_map.py` | Nhập map vào Unreal | Bài 6, bước 6 |
| `dung_canh.py` | Va chạm, bầu trời, đèn, sương; gọi tiếp hai file dưới | Bài 6, bước 7–9 |
| `gio.py` | Gió và cỏ rẽ, tạo Blueprint `BP_Gio` | Bài 3 |
| `la_bay.py` | Lá và bụi bay | |

`gio.py` và `la_bay.py` không chạy riêng được. Sửa xong thì đóng Unreal, chạy lệnh cập nhật ở trên và thêm ` -ChiDungCanh` vào cuối cho nhanh.

`MS_Gio` mà bạn chỉnh sức gió chính là một Blueprint như `BP_Cong`: các ô `Suc Gio`, `La Bay` là biến giống `Dich`, được bật **Instance Editable** để chỉnh từ ngoài.

## Hay gặp

| Hiện tượng | Cách sửa |
| --- | --- |
| Cổng lún nửa dưới sàn, hoặc lệch xa chỗ đặt | Location ở bài 2 chưa đúng: phải là X = 0, Y = 0, Z = 2 trước khi bấm `Ctrl + A` |
| Cổng nhỏ xíu hoặc khổng lồ | Kiểm tra Dimensions ở bài 2, đơn vị là mét |
| Lại gần mà cổng không mở | So từng dây với sơ đồ: dây vào chấm **Move**, `Cua` vào **Component**, `Get Dich` vào **Target Relative Location**; và số -410 đã gõ ở `Set Dich` phía trên |
| Cổng rung lên xuống liên tục | `VungMo` đang là con của `Cua`; kéo nó lên `DefaultSceneRoot` rồi chọn **Attach** |
| Cổng màu xám thay vì màu nâu | Lúc thêm `Cua` đã nhấn Enter và chọn nhầm khối có sẵn; xóa `Cua`, thêm lại rồi nối lại dây |
| Unreal rất chậm | Đóng Blender và trình duyệt; đừng mở hai project cùng lúc |
