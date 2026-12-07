"""Blender (bpy) içinde çalışan sentetik drone görüntüsü üreticisi.

Doğrudan çağrılmaz; `generate.py` Blender'ı arka planda şöyle başlatır:
    blender.exe -b --factory-startup -P blender_render.py -- --out <klasör> --start 0 --count 100 --seed 0

Her görüntü için:
  * rastgele zemin (asfalt / çim / beton / toprak; prosedürel doku), yollar + şerit çizgileri,
    binalar, ağaçlar, koni/kutu gibi dikkat dağıtıcılar
  * 3D araç modelleri (gerçekçi ölçeğe normalize), yol boyunca ya da otopark düzeninde,
    nesne başına rastgele renk (Object Info > Random ile ton/doygunluk/parlaklık kaydırma)
  * rastgele drone kamerası: irtifa 25–110 m, nadirden 0–45° eğim, 18–35 mm odak
  * rastgele güneş yönü/şiddeti ve gökyüzü
  * etiketler: her aracın 3D köşe noktaları kameraya izdüşürülür -> sıkı 2D kutu (YOLO formatı)
"""
from __future__ import annotations

import json
import time
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from vehicle_catalog import CATALOG  # noqa: E402

W, H = 1280, 960
POINTS: dict[str, np.ndarray] = {}  # kütüphane modeli adı -> yerel köşe noktaları (etiket izdüşümü için)


# ----------------------------------------------------------------------------- yardımcılar
def parse_args():
    import argparse
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--device", default="GPU", choices=["GPU", "CPU"])
    return ap.parse_args(argv)


def setup_render(samples: int, device: str):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.resolution_x, sc.render.resolution_y = W, H
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "JPEG"
    sc.render.image_settings.quality = 92
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    try:
        sc.cycles.denoiser = "OPTIX" if device == "GPU" else "OPENIMAGEDENOISE"
    except TypeError:
        pass
    sc.render.use_persistent_data = True
    sc.cycles.max_bounces = 4
    for vt in ("AgX", "Filmic", "Standard"):
        try:
            sc.view_settings.view_transform = vt
            break
        except TypeError:
            continue
    if device == "GPU":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpus = [d for d in prefs.devices if d.type == backend]
                if gpus:
                    for d in prefs.devices:
                        d.use = d.type == backend
                    sc.cycles.device = "GPU"
                    print(f"[render] GPU: {backend} {[d.name for d in gpus]}")
                    break
            except TypeError:
                continue
        else:
            print("[render] GPU bulunamadı, CPU kullanılıyor")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def new_material(name, color=(0.5, 0.5, 0.5, 1), rough=0.8):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = color
    b.inputs["Roughness"].default_value = rough
    return m


# ----------------------------------------------------------------------------- araç kütüphanesi
def add_color_variation(mat):
    """Malzemenin temel rengine nesne başına rastgele ton/doygunluk/parlaklık kaydırması ekler."""
    if not mat or not mat.use_nodes or mat.get("_varied"):
        return
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return
    inp = bsdf.inputs["Base Color"]
    info = nt.nodes.new("ShaderNodeObjectInfo")
    hs = nt.nodes.new("ShaderNodeHueSaturation")

    def fract_mul(k):
        m1 = nt.nodes.new("ShaderNodeMath"); m1.operation = "MULTIPLY"; m1.inputs[1].default_value = k
        m2 = nt.nodes.new("ShaderNodeMath"); m2.operation = "FRACT"
        nt.links.new(info.outputs["Random"], m1.inputs[0]); nt.links.new(m1.outputs[0], m2.inputs[0])
        return m2.outputs[0]

    def affine(sock, a, b):  # a + b*x
        m = nt.nodes.new("ShaderNodeMath"); m.operation = "MULTIPLY_ADD"
        nt.links.new(sock, m.inputs[0]); m.inputs[1].default_value = b; m.inputs[2].default_value = a
        return m.outputs[0]

    nt.links.new(fract_mul(1.0), hs.inputs["Hue"])                     # tam ton aralığı
    nt.links.new(affine(fract_mul(5.31), 0.0, 1.1), hs.inputs["Saturation"])  # gri/beyaz araçlar da çıksın
    nt.links.new(affine(fract_mul(11.7), 0.35, 1.1), hs.inputs["Value"])      # siyah..beyaz
    if inp.is_linked:
        src = inp.links[0].from_socket
        nt.links.new(src, hs.inputs["Color"])
    else:
        hs.inputs["Color"].default_value = inp.default_value
    nt.links.new(hs.outputs["Color"], inp)
    mat["_varied"] = True


def load_vehicle(entry, lib_coll):
    """glTF'i içe aktarır, meshleri birleştirir, uzunluğu +Y eksenine çevirir,
    gerçek boya ölçekler ve orijini taban merkezine alır."""
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(HERE / entry["file"]))
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    others = [o.name for o in new if o.type != "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    # hiyerarşi dönüşümlerini uygula (paylaşılan mesh'ler önce tekilleştirilir)
    for o in meshes:
        mw = o.matrix_world.copy()
        o.parent = None
        o.matrix_world = mw
    bpy.ops.object.make_single_user(object=True, obdata=True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    for n in others:  # boş (empty) ebeveynler
        if n in bpy.data.objects:
            bpy.data.objects.remove(bpy.data.objects[n], do_unlink=True)

    me = obj.data
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
    ext = v.max(0) - v.min(0)
    rot = Matrix.Identity(4)
    if ext[0] > ext[1]:  # uzunluk X'teyse Y'ye çevir
        rot = Matrix.Rotation(math.radians(90), 4, "Z")
    me.transform(rot)
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    s = entry["length_m"] / (hi[1] - lo[1])
    center = Vector(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))
    me.transform(Matrix.Scale(s, 4) @ Matrix.Translation(-center))
    me.update()
    for m in me.materials:
        add_color_variation(m)
    obj.name = "LIB_" + entry["name"]
    for c in obj.users_collection:
        c.objects.unlink(obj)
    lib_coll.objects.link(obj)
    v = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", v); v = v.reshape(-1, 3)
    obj["dims"] = list((v.max(0) - v.min(0)).astype(float))
    # etiket izdüşümü için seyreltilmiş köşe kümesi (çok poligonlu modelde hız için)
    if len(v) > 4000:
        v = v[np.random.default_rng(0).choice(len(v), 4000, replace=False)]
    POINTS[obj.name] = v.astype(np.float64)
    obj["lib"] = obj.name
    return obj


# ----------------------------------------------------------------------------- sahne
GROUND_STYLES = {
    "asphalt": [(0.05, 0.05, 0.055), (0.12, 0.12, 0.12)],
    "grass": [(0.05, 0.12, 0.03), (0.15, 0.22, 0.06)],
    "concrete": [(0.35, 0.34, 0.32), (0.55, 0.54, 0.5)],
    "dirt": [(0.18, 0.12, 0.07), (0.33, 0.25, 0.16)],
}


def ground_material(name, rng, style=None):
    style = style or rng.choice(list(GROUND_STYLES))
    c1, c2 = GROUND_STYLES[style]
    jit = lambda c: tuple(max(0, min(1, x * rng.uniform(0.75, 1.3))) for x in c) + (1,)
    m = new_material(name)
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    # Doku koordinatı: dünya konumu (metre) -> düzlem ölçeğinden bağımsız
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    noise = nt.nodes.new("ShaderNodeTexNoise")       # büyük lekeler (~5-30 m)
    noise.inputs["Scale"].default_value = rng.uniform(0.03, 0.2)
    noise.inputs["Detail"].default_value = 10
    noise.inputs["Roughness"].default_value = rng.uniform(0.5, 0.7)
    fine = nt.nodes.new("ShaderNodeTexNoise")        # ince tane (~10-30 cm)
    fine.inputs["Scale"].default_value = rng.uniform(3, 10)
    mix = nt.nodes.new("ShaderNodeMath"); mix.operation = "MULTIPLY_ADD"
    mix.inputs[1].default_value = 0.35
    nt.links.new(geo.outputs["Position"], noise.inputs["Vector"])
    nt.links.new(geo.outputs["Position"], fine.inputs["Vector"])
    nt.links.new(fine.outputs["Fac"], mix.inputs[0])
    nt.links.new(noise.outputs["Fac"], mix.inputs[2])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[0].color = jit(c1)
    ramp.color_ramp.elements[1].color = jit(c2)
    nt.links.new(mix.outputs[0], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    return m, style


def add_plane(name, size_x, size_y, loc, rot_z, mat, z=0.0):
    bpy.ops.mesh.primitive_plane_add(size=1, location=(loc[0], loc[1], z))
    p = bpy.context.active_object
    p.name = name
    p.scale = (size_x, size_y, 1)
    p.rotation_euler = (0, 0, rot_z)
    p.data.materials.append(mat)
    return p


def build_world(rng):
    sc = bpy.context.scene
    world = bpy.data.worlds.new("W"); sc.world = world; world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    sky = world.node_tree.nodes.new("ShaderNodeTexSky")
    world.node_tree.links.new(sky.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = rng.uniform(0.05, 0.25)
    sun_d = bpy.data.lights.new("Sun", "SUN")
    sun_d.energy = rng.uniform(1.5, 4.5)
    sc.view_settings.exposure = rng.uniform(-0.9, 0.1)
    for look in ("AgX - Medium High Contrast", "Medium High Contrast"):
        try:
            sc.view_settings.look = look
            break
        except TypeError:
            continue
    sun_d.angle = math.radians(rng.uniform(0.5, 5))
    sun_d.color = (1.0, rng.uniform(0.88, 1.0), rng.uniform(0.75, 1.0))
    sun = bpy.data.objects.new("Sun", sun_d); sc.collection.objects.link(sun)
    elev = math.radians(rng.uniform(20, 85))
    az = rng.uniform(0, 2 * math.pi)
    sun.rotation_euler = Euler((math.pi / 2 - elev, 0, az))


def build_scene(rng, lib, R):
    """Zemin, yollar, binalar, ağaçlar; araçları yerleştirir. Araç listesi döner."""
    gm, style = ground_material("ground", rng)
    add_plane("ground", 6 * R, 6 * R, (0, 0), 0, gm)
    road_mat, _ = ground_material("road", rng, "asphalt")
    stripe_mat = new_material("stripe", (0.8, 0.8, 0.75, 1), 0.6)
    occupied = []  # (x, y, r)

    def free(x, y, r):
        return all((x - a) ** 2 + (y - b) ** 2 > (r + c) ** 2 for a, b, c in occupied)

    placed = []
    n_roads = rng.randint(1, 3)
    base_angle = rng.uniform(0, math.pi)
    roads = []
    for i in range(n_roads):
        ang = base_angle + (math.pi / 2 if i % 2 else 0) + rng.uniform(-0.1, 0.1)
        off = rng.uniform(-0.5, 0.5) * R
        lanes = rng.choice([2, 2, 4, 6])
        lane_w = rng.uniform(3.2, 3.8)
        width = lanes * lane_w
        d = Vector((math.cos(ang), math.sin(ang)))
        n = Vector((-d.y, d.x))
        c = n * off
        add_plane(f"road{i}", 4 * R, width, (c.x, c.y), ang, road_mat, z=0.01 + 0.001 * i)
        verts, faces = [], []
        for k in range(1, lanes):  # kesikli şerit çizgileri (tek mesh: hızlı)
            lo = c + n * (-width / 2 + k * lane_w)
            for t in np.arange(-2 * R, 2 * R, 9.0):
                p = lo + d * t
                b = len(verts)
                for sd, sn in ((-1.5, -0.075), (1.5, -0.075), (1.5, 0.075), (-1.5, 0.075)):
                    q = p + d * sd + n * sn
                    verts.append((q.x, q.y, 0.02))
                faces.append((b, b + 1, b + 2, b + 3))
        if faces:
            me = bpy.data.meshes.new("stripes"); me.from_pydata(verts, [], faces); me.materials.append(stripe_mat)
            bpy.context.scene.collection.objects.link(bpy.data.objects.new("stripes", me))
        roads.append((c, d, n, lanes, lane_w, width))

    vehicles = [o for o in lib]
    weights = [o["weight"] for o in lib]

    def place(obj_lib, x, y, yaw):
        o = obj_lib.copy()  # mesh verisi paylaşılır
        o.location = (x, y, 0.0)
        o.rotation_euler = (0, 0, yaw)
        bpy.context.scene.collection.objects.link(o)
        placed.append(o)

    # yol üzerindeki araçlar
    n_on_road = rng.randint(4, 40)
    for _ in range(n_on_road * 3):
        if sum(1 for p in placed) >= n_on_road:
            break
        c, d, n, lanes, lane_w, width = rng.choice(roads)
        lane = rng.randrange(lanes)
        t = rng.uniform(-1.3 * R, 1.3 * R)
        p = c + n * (-width / 2 + (lane + 0.5) * lane_w) + d * t
        lib_o = rng.choices(vehicles, weights)[0]
        L = lib_o["dims"][1]
        if not free(p.x, p.y, L / 2):
            continue
        yaw = math.atan2(d.y, d.x) - math.pi / 2 + (math.pi if lane < lanes / 2 else 0) + rng.uniform(-0.06, 0.06)
        place(lib_o, p.x, p.y, yaw)
        occupied.append((p.x, p.y, L / 2))

    # otopark kümeleri
    for _ in range(rng.randint(0, 3)):
        cx, cy = rng.uniform(-R, R), rng.uniform(-R, R)
        ang = base_angle + rng.choice([0, math.pi / 2])
        rows, cols = rng.randint(1, 3), rng.randint(3, 10)
        for r_ in range(rows):
            for c_ in range(cols):
                if rng.random() < 0.3:
                    continue
                lib_o = rng.choices(vehicles, weights)[0]
                if lib_o["cls_name"] not in ("car", "van"):
                    continue
                lx, ly = (c_ - cols / 2) * 2.8, (r_ - rows / 2) * 6.5
                x = cx + lx * math.cos(ang) - ly * math.sin(ang)
                y = cy + lx * math.sin(ang) + ly * math.cos(ang)
                L = lib_o["dims"][1]
                if not free(x, y, L / 2 * 0.9):
                    continue
                place(lib_o, x, y, ang + rng.choice([0, math.pi]) + rng.uniform(-0.08, 0.08))
                occupied.append((x, y, L / 2 * 0.9))

    # binalar ve ağaçlar (araçların üstüne gelmesin)
    bmat = [new_material(f"b{i}", (g, g, g * rng.uniform(0.9, 1.1), 1), 0.7)
            for i, g in enumerate([rng.uniform(0.2, 0.8) for _ in range(4)])]
    tmat = new_material("tree", (rng.uniform(0.02, 0.06), rng.uniform(0.08, 0.2), 0.02, 1), 0.9)
    for _ in range(rng.randint(0, 12)):
        x, y = rng.uniform(-1.5 * R, 1.5 * R), rng.uniform(-1.5 * R, 1.5 * R)
        sx, sy = rng.uniform(8, 30), rng.uniform(8, 30)
        on_road = any(abs((Vector((x, y)) - c).dot(n)) < width / 2 + max(sx, sy) / 2 for c, d, n, _, _, width in roads)
        if on_road or not free(x, y, max(sx, sy) / 2 + 2):
            continue
        h = rng.uniform(4, 30)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, h / 2))
        b = bpy.context.active_object; b.scale = (sx, sy, h); b.rotation_euler = (0, 0, base_angle)
        b.data.materials.append(rng.choice(bmat))
        occupied.append((x, y, max(sx, sy) / 2))
    for _ in range(rng.randint(0, 40)):
        x, y = rng.uniform(-1.5 * R, 1.5 * R), rng.uniform(-1.5 * R, 1.5 * R)
        r = rng.uniform(1.5, 4.5)
        if not free(x, y, r + 1):
            continue
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=r, location=(x, y, r * 1.6))
        t = bpy.context.active_object
        t.scale = (1, 1, rng.uniform(0.7, 1.1))
        t.data.materials.append(tmat)
        occupied.append((x, y, r))
    return placed, style


def setup_camera(rng):
    sc = bpy.context.scene
    cam_d = bpy.data.cameras.new("Cam")
    cam_d.lens = rng.uniform(18, 35)
    cam_d.sensor_width = 36
    cam = bpy.data.objects.new("Cam", cam_d); sc.collection.objects.link(cam); sc.camera = cam
    h = rng.uniform(25, 110)
    tilt = math.radians(rng.choice([rng.uniform(0, 10), rng.uniform(10, 45)]))
    yaw = rng.uniform(0, 2 * math.pi)
    # kamera, görüş merkezini (0,0) zeminine düşürecek şekilde geriye alınır
    back = h * math.tan(tilt)
    # Euler(tilt,0,yaw) ile kamera +Y'ye (yaw ile döndürülmüş) bakar; bu yüzden ters yönde geri alınır
    cam.location = (back * math.sin(yaw), -back * math.cos(yaw), h)
    cam.rotation_euler = Euler((tilt, 0, yaw))
    # yaklaşık zemin görüş yarıçapı (araç yerleşimi için)
    hfov = 2 * math.atan(36 / (2 * cam_d.lens))
    R = (h / math.cos(tilt)) * math.tan(hfov / 2) * 1.1
    return cam, dict(height_m=round(h, 1), tilt_deg=round(math.degrees(tilt), 1), lens_mm=round(cam_d.lens, 1)), R


def project_points(cam, wp):
    """Dünya noktalarını (N,3) piksel koordinatına ve derinliğe izdüşürür (perspektif kamera)."""
    sc = bpy.context.scene
    inv = np.array(cam.matrix_world.inverted())
    loc = wp @ inv[:3, :3].T + inv[:3, 3]
    z = -loc[:, 2]
    vf = cam.data.view_frame(scene=sc)
    d = -vf[0].z
    xs, ys = [v.x for v in vf], [v.y for v in vf]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = (loc[:, 0] * d / z - min(xs)) / (max(xs) - min(xs))
        v = (loc[:, 1] * d / z - min(ys)) / (max(ys) - min(ys))
    return u * W, (1 - v) * H, z


def visible_fraction(cam, o, wp, n=40):
    """Kameradan araç noktalarına ışın atar; ilk çarpılan nesne aracın kendisiyse görünür sayılır
    (bina/ağaç/başka araç arkasında kalan kısımlar elenir)."""
    sc = bpy.context.scene
    dg = bpy.context.evaluated_depsgraph_get()
    origin = cam.matrix_world.translation
    idx = np.random.default_rng(0).choice(len(wp), min(n, len(wp)), replace=False)
    vis = 0
    for p in wp[idx]:
        p = Vector(p)
        dvec = p - origin
        dist = dvec.length
        hit, _, _, _, hobj, _ = sc.ray_cast(dg, origin, dvec.normalized(), distance=dist + 0.05)
        if not hit or (hobj and hobj.original == o) or (hobj and hobj.name == o.name):
            vis += 1
    return vis / len(idx)


def project_boxes(cam, objs, min_px=4, min_trunc=0.4, min_occl_vis=0.3):
    labels, dropped = [], {"small": 0, "truncated": 0, "occluded": 0}
    for o in objs:
        pts = POINTS[o["lib"]]
        mw = np.array(o.matrix_world)
        wp = pts @ mw[:3, :3].T + mw[:3, 3]
        x, y, z = project_points(cam, wp)
        ok = z > 0.1
        if not ok.any():
            continue
        x, y = x[ok], y[ok]
        x0, x1, y0, y1 = x.min(), x.max(), y.min(), y.max()
        full = (x1 - x0) * (y1 - y0)
        cx0, cx1, cy0, cy1 = max(0, x0), min(W, x1), max(0, y0), min(H, y1)
        if cx1 <= cx0 or cy1 <= cy0 or full <= 0:
            continue
        if (cx1 - cx0) * (cy1 - cy0) / full < min_trunc:
            dropped["truncated"] += 1
            continue
        if (cx1 - cx0) < min_px or (cy1 - cy0) < min_px:
            dropped["small"] += 1
            continue
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if visible_fraction(cam, o, wp[ok][inside]) < min_occl_vis:
            dropped["occluded"] += 1
            continue
        labels.append((o["cls_id"], (cx0 + cx1) / 2 / W, (cy0 + cy1) / 2 / H, (cx1 - cx0) / W, (cy1 - cy0) / H))
    return labels, dropped


def reset_scene(lib_coll):
    """Kütüphane dışındaki her şeyi siler ve sahipsiz verileri temizler."""
    sc = bpy.context.scene
    for o in list(sc.collection.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for w in list(bpy.data.worlds):
        bpy.data.worlds.remove(w)
    bpy.data.orphans_purge(do_recursive=True)


# ----------------------------------------------------------------------------- ana döngü
def main():
    args = parse_args()
    out = Path(args.out)
    for sub in ("images", "labels", "meta"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    todo = [i for i in range(args.start, args.start + args.count)
            if not (out / "images" / f"syn_{i:06d}.jpg").exists()]
    if not todo:
        return
    clear_scene()
    setup_render(args.samples, args.device)
    lib_coll = bpy.data.collections.new("LIB")  # sahneye bağlı değil -> render edilmez
    lib_coll.use_fake_user = True
    lib = []
    for e in CATALOG:
        o = load_vehicle(e, lib_coll)
        o["cls_id"], o["cls_name"], o["weight"] = e["cls_id"], e["cls_name"], e["weight"]
        lib.append(o)

    for i in todo:
        name = f"syn_{i:06d}"
        rng = random.Random(args.seed * 1_000_003 + i)
        T = [time.time()]
        reset_scene(lib_coll); T.append(time.time())
        build_world(rng)
        cam, cam_meta, R = setup_camera(rng)
        placed, style = build_scene(rng, lib, R); T.append(time.time())
        bpy.context.view_layer.update()
        labels, dropped = project_boxes(cam, placed); T.append(time.time())
        bpy.context.scene.render.filepath = str(out / "images" / f"{name}.jpg")
        bpy.ops.render.render(write_still=True); T.append(time.time())
        (out / "labels" / f"{name}.txt").write_text(
            "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels))
        meta = dict(cam_meta, ground=style, n_vehicles_placed=len(placed), n_labels=len(labels), dropped=dropped,
                    models=sorted({o["lib"].replace("LIB_", "") for o in placed}))
        (out / "meta" / f"{name}.json").write_text(json.dumps(meta))
        print(f"[render] {name}: {len(labels)} kutu, elenen {dropped}, sure(reset/sahne/etiket/render)={[round(b - a, 1) for a, b in zip(T, T[1:])]}, {cam_meta}", flush=True)


if __name__ == "__main__":
    main()
