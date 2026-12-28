"""Truoc khi xuat .glb: them mat sau that cho tam la co.
Trong Blender, vat lieu la tu lat phap tuyen o mat sau (nut Backfacing); glTF khong giu duoc nut do nen mat sau bi den trong game."""
import bpy
import numpy as np


def two_sided(gap=.001, wind=True):
    """wind=False: bo qua vat lieu chi dung cho cay co gio (vat lieu gio ben Unreal tu ve hai mat), nho vay co nhe bang mot nua."""
    mats = [m for m in bpy.data.materials if m.node_tree and m.name.startswith("Plant") and any(l.from_socket.name == "Backfacing" for l in m.node_tree.links)]
    used = {o.data for o in bpy.context.scene.objects if o.type == "MESH"}
    if not wind:
        still = {m.name for me in used if me.polygons and not me.uv_layers.get("Wind") for m in me.materials if m}
        mats = [m for m in mats if m.name in still]                                # vat lieu dung chung cho ca hai loai: phai nhan doi o moi luoi, nen la dung yen can vat lieu rieng
        gio = {m.name for me in used if me.polygons and me.uv_layers.get("Wind") for m in me.materials if m}
        print("LEAF dung chung voi cay co gio (nang gap doi):", sorted(m.name for m in mats if m.name in gio))
    names, add = {m.name for m in mats}, 0
    for me in used:
        slot = [i for i, m in enumerate(me.materials) if m and m.name in names]
        if not slot or not me.polygons: continue
        nv, nl, nf = len(me.vertices), len(me.loops), len(me.polygons)

        def get(c, k, w=1, t=np.float32):
            a = np.empty(len(c) * w, t); c.foreach_get(k, a); return a.reshape(-1, w) if w > 1 else a
        co, vi, no = get(me.vertices, "co", 3), get(me.loops, "vertex_index", 1, np.int32), get(me.corner_normals, "vector", 3)
        st, tot, mi, fn = (get(me.polygons, k, w, t) for k, w, t in (("loop_start", 1, np.int32), ("loop_total", 1, np.int32), ("material_index", 1, np.int32), ("normal", 3, np.float32)))
        uvs = [get(l.data, "uv", 2) for l in me.uv_layers]
        f = np.flatnonzero(np.isin(mi, slot))
        if not len(f): continue
        t = tot[f]; k = int(t.sum()); new = np.concatenate(([0], np.cumsum(t)[:-1])).astype(np.int32)
        own = np.repeat(np.arange(len(f)), t)
        src = st[f][own] + t[own] - 1 - (np.arange(k) - new[own])                 # goc cua mat cu, di nguoc chieu
        sm, act = get(me.polygons, "use_smooth", 1, bool), [l.name for l in me.uv_layers]
        V = np.concatenate((co, co[vi[src]] - fn[f][own] * gap))
        ld = np.concatenate((vi, np.arange(nv, nv + k, dtype=np.int32))).tolist()
        s0, t0 = np.concatenate((st, new + nl)).tolist(), np.concatenate((tot, t)).tolist()
        me.clear_geometry()                                                       # dung lai tu dau: noi them mat vao luoi co san lam Blender treo
        me.from_pydata(V.tolist(), [], [ld[a:a + b] for a, b in zip(s0, t0)])
        me.polygons.foreach_set("material_index", np.concatenate((mi, mi[f])))
        me.polygons.foreach_set("use_smooth", np.concatenate((sm, sm[f])))
        for n, u in zip(act, uvs): me.uv_layers.new(name=n).data.foreach_set("uv", np.concatenate((u, u[src])).ravel())
        me.update()
        me.normals_split_custom_set(np.concatenate((no, no[src])).tolist())
        assert len(me.polygons) == nf + len(f)
        add += int((t - 2).sum())
    for m in mats: m.use_backface_culling = True
    print("LEAF them mat sau: %d tam giac, %d vat lieu" % (add, len(mats)))
