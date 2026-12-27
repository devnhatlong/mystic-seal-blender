# Bài 4: nhập cong.glb vào Unreal rồi tự xếp thành một vòng đá.
# Chạy trong Unreal: Tools -> Execute Python Script... -> chọn file này
import unreal, math

FILE = "D:/Develop/Game/mystic-seal/hoc/cong.glb"   # file bạn xuất từ Blender ở bài 2
SO_CONG = 12         # số cổng, thử đổi thành 12
BAN_KINH = 900     # tính bằng cm: 1200 = 12 mét

# 1. Nhập file vào thư mục Content/DoCuaToi (đã có thì thay bằng bản mới)
viec = unreal.AssetImportTask()
viec.filename = FILE
viec.destination_path = "/Game/DoCuaToi"
viec.automated = True
viec.replace_existing = True
viec.save = True
unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([viec])
luoi = [x for x in viec.get_objects() if isinstance(x, unreal.StaticMesh)][0]

# 2. Xóa vòng đá cũ, để chạy lại nhiều lần không bị chồng lên nhau
canh = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
for vat in canh.get_all_level_actors():
    if vat.get_actor_label().startswith("VongDa_"):
        canh.destroy_actor(vat)

# 3. Đặt từng cổng lên vòng tròn
for i in range(SO_CONG):
    goc = 360 / SO_CONG * i
    x = math.cos(math.radians(goc)) * BAN_KINH
    y = math.sin(math.radians(goc)) * BAN_KINH
    vat = canh.spawn_actor_from_object(luoi, unreal.Vector(x, y, 0), unreal.Rotator(roll=0, pitch=0, yaw=goc + 90))
    vat.set_actor_label("VongDa_" + str(i + 1))

unreal.log("Xong: đã xếp " + str(SO_CONG) + " cổng đá")
