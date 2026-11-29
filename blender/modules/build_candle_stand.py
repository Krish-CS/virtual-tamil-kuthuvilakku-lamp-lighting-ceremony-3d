"""
build_candle_stand.py
Blender 5.3 LTS script — Builds the ornate sacred South Indian temple brass candle stand
(Deepastambham / Vilakku Pedestal) with:
1. Multi-tiered carved lotus petal base (Padma Peetha: Upana, Jagati, Adho-Padma, Kumudam, Urdhva-Padma).
2. Ring-turned sculpted column with bulbous fluted moldings, lozenge nodes, and ornamental collars.
3. Flared petal-rimmed offering dish (Vilakku Thattu) with centered candle-holder ring.
4. Carved 3D lotus petals on base tiers and dish rim.
5. Lush spiral garland of saffron marigolds and white jasmine buds wound around the pillar.
6. Scattered fresh flower petals (rose and marigold) in the top dish and on the floor around the base.
7. Mirror-polished 24K temple brass (Metallic 0.98, Roughness 0.12, warm golden sheen).

Exports:
  - d:/VILAKU INAUGRAL ANIMATION/blender/modules/candle_stand_ornate.glb
  - d:/VILAKU INAUGRAL ANIMATION/public/models/candle_stand_ornate.glb
  - d:/VILAKU INAUGRAL ANIMATION/blender/renders/verify_candle_stand.png
"""

import os
import math
import random
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler

random.seed(108)

# Output paths
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
RENDER_DIR = os.path.normpath(os.path.join(MODULE_DIR, "..", "renders"))
PUBLIC_DIR = os.path.normpath(os.path.join(MODULE_DIR, "..", "..", "public", "models"))
os.makedirs(RENDER_DIR, exist_ok=True)
os.makedirs(PUBLIC_DIR, exist_ok=True)

OUT_GLB_MODULE = os.path.join(MODULE_DIR, "candle_stand_ornate.glb")
OUT_GLB_PUBLIC = os.path.join(PUBLIC_DIR, "candle_stand_ornate.glb")
OUT_VERIFY_PNG = os.path.join(RENDER_DIR, "verify_candle_stand.png")

# Reset Blender
bpy.ops.wm.read_factory_settings(use_empty=True)

# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------
def make_pbr_material(name, color, metallic=0.0, roughness=0.5, clearcoat=0.0, emissive=None, emissive_str=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = (*color, 1.0)
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
        if "Coat Weight" in bsdf.inputs:
            bsdf.inputs["Coat Weight"].default_value = clearcoat
            if "Coat Roughness" in bsdf.inputs:
                bsdf.inputs["Coat Roughness"].default_value = 0.08
        elif "Clearcoat" in bsdf.inputs:
            bsdf.inputs["Clearcoat"].default_value = clearcoat
            if "Clearcoat Roughness" in bsdf.inputs:
                bsdf.inputs["Clearcoat Roughness"].default_value = 0.08
        if emissive and emissive_str > 0:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = (*emissive, 1.0)
                bsdf.inputs["Emission Strength"].default_value = emissive_str
            elif "Emission" in bsdf.inputs:
                bsdf.inputs["Emission"].default_value = (*emissive, 1.0)
                bsdf.inputs["Emission Strength"].default_value = emissive_str
    return mat

mat_brass = make_pbr_material("Temple_Brass_24K", (0.98, 0.68, 0.14), metallic=0.98, roughness=0.12, clearcoat=0.6)
mat_marigold_orange = make_pbr_material("Flower_Marigold_Orange", (0.96, 0.38, 0.01), metallic=0.0, roughness=0.48, emissive=(0.85, 0.28, 0.01), emissive_str=0.04)
mat_marigold_gold = make_pbr_material("Flower_Marigold_Gold", (0.98, 0.62, 0.02), metallic=0.0, roughness=0.46, emissive=(0.90, 0.52, 0.02), emissive_str=0.04)
mat_jasmine_white = make_pbr_material("Flower_Jasmine_White", (0.98, 0.96, 0.90), metallic=0.0, roughness=0.38, emissive=(0.95, 0.92, 0.82), emissive_str=0.05)
mat_rose_crimson = make_pbr_material("Flower_Rose_Crimson", (0.72, 0.03, 0.10), metallic=0.0, roughness=0.45, emissive=(0.55, 0.02, 0.08), emissive_str=0.04)
mat_rose_ruby = make_pbr_material("Flower_Rose_Ruby", (0.50, 0.01, 0.06), metallic=0.0, roughness=0.50)

# ---------------------------------------------------------------------------
# 1. Stand Lathe Profile (Z-up in Blender)
# ---------------------------------------------------------------------------
profile_pts = [
    (0.000, 0.000),
    (0.165, 0.000), # Upana base plinth rim
    (0.165, 0.010),
    (0.156, 0.016),
    (0.150, 0.016),
    (0.150, 0.026), # Jagati step
    (0.142, 0.032),

    # Adho-Padma (Lower downward lotus tier)
    (0.138, 0.038),
    (0.128, 0.048),
    (0.114, 0.058),
    (0.098, 0.068),
    (0.088, 0.076), # Waist constriction (Kantham)

    # Kumudam waist bead
    (0.096, 0.083),
    (0.100, 0.090),
    (0.096, 0.097),
    (0.086, 0.104),

    # Urdhva-Padma (Upper upward lotus tier)
    (0.092, 0.112),
    (0.102, 0.122),
    (0.104, 0.130),
    (0.088, 0.140),
    (0.068, 0.148),
    (0.052, 0.154),

    # Pattika & Griva collars
    (0.048, 0.158),
    (0.054, 0.164),
    (0.054, 0.170),
    (0.042, 0.174),
    (0.046, 0.180),
    (0.034, 0.185),
    (0.030, 0.192),

    # Lower column shaft
    (0.029, 0.220),

    # Lower Kalasa / Kumbha bulbous pot molding
    (0.033, 0.228),
    (0.044, 0.242),
    (0.053, 0.258),
    (0.054, 0.270),
    (0.052, 0.274),
    (0.054, 0.278),
    (0.048, 0.292),
    (0.038, 0.306),
    (0.028, 0.318),

    # Intermediate collar ring
    (0.035, 0.324),
    (0.038, 0.330),
    (0.035, 0.336),
    (0.027, 0.342),

    # Central faceted lozenge node (Kumudam / Baluster)
    (0.032, 0.355),
    (0.044, 0.378),
    (0.056, 0.400),
    (0.058, 0.406), # Equatorial ridge
    (0.056, 0.412),
    (0.044, 0.434),
    (0.032, 0.457),
    (0.026, 0.470),

    # Intermediate collar
    (0.033, 0.476),
    (0.036, 0.482),
    (0.033, 0.488),
    (0.025, 0.494),

    # Upper fluted shaft with fillets
    (0.024, 0.540),
    (0.027, 0.545),
    (0.027, 0.550),
    (0.023, 0.555),
    (0.023, 0.585),
    (0.027, 0.590),
    (0.027, 0.595),
    (0.023, 0.600),

    # Pushpapotika Capital (lotus bracket flare)
    (0.026, 0.612),
    (0.036, 0.628),
    (0.048, 0.644),
    (0.056, 0.654),
    (0.048, 0.660),
    (0.054, 0.668),

    # Vilakku Thattu (Flared Petal Offering Dish)
    (0.068, 0.680),
    (0.092, 0.696),
    (0.118, 0.712),
    (0.134, 0.726),
    (0.136, 0.734), # Outer rim crest
    (0.130, 0.734),
    (0.122, 0.724), # Slope into dish
    (0.085, 0.718), # Dish bed floor
    (0.032, 0.718),

    # Center candle cup (Akal)
    (0.032, 0.722),
    (0.030, 0.724),
    (0.027, 0.742),
    (0.029, 0.746), # Cup rim
    (0.022, 0.746),
    (0.021, 0.720), # Inside cup floor
    (0.000, 0.720),
]

def build_lathe_bmesh(bm, profile, segments=48):
    num_pts = len(profile)
    ring_verts = []
    for s in range(segments):
        angle = (s / segments) * math.tau
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        col = []
        for r, z in profile:
            x = r * cos_a
            y = r * sin_a
            col.append(bm.verts.new((x, y, z)))
        ring_verts.append(col)

    for s in range(segments):
        s_next = (s + 1) % segments
        col0 = ring_verts[s]
        col1 = ring_verts[s_next]
        for p in range(num_pts - 1):
            v0 = col0[p]
            v1 = col1[p]
            v2 = col1[p + 1]
            v3 = col0[p + 1]
            if profile[p][0] == 0.0:
                bm.faces.new([v0, v1, v2])
            elif profile[p + 1][0] == 0.0:
                bm.faces.new([v0, v1, v3])
            else:
                bm.faces.new([v0, v1, v2, v3])

# Create combined brass stand mesh (Lathe + Carved Petals)
bm_stand = bmesh.new()
build_lathe_bmesh(bm_stand, profile_pts, segments=48)

# Helper to add a carved lotus petal directly into bmesh
def add_carved_petal_to_bmesh(bm, mat_xform, length=0.026, width=0.015, thickness=0.003, curl=0.004):
    hw = width * 0.5
    raw_verts = [
        Vector((0, 0, 0)),
        Vector((-hw, length * 0.45, thickness * 0.5)),
        Vector((hw, length * 0.45, thickness * 0.5)),
        Vector((0, length * 0.48, thickness * 1.2 + curl * 0.5)),
        Vector((0, length, curl)),
        Vector((0, length * 0.45, -thickness * 0.3)),
    ]
    bm_verts = [bm.verts.new(mat_xform @ v) for v in raw_verts]
    # Faces
    bm.faces.new([bm_verts[0], bm_verts[1], bm_verts[3]])
    bm.faces.new([bm_verts[0], bm_verts[3], bm_verts[2]])
    bm.faces.new([bm_verts[1], bm_verts[4], bm_verts[3]])
    bm.faces.new([bm_verts[3], bm_verts[4], bm_verts[2]])
    bm.faces.new([bm_verts[0], bm_verts[5], bm_verts[1]])
    bm.faces.new([bm_verts[0], bm_verts[2], bm_verts[5]])
    bm.faces.new([bm_verts[1], bm_verts[5], bm_verts[4]])
    bm.faces.new([bm_verts[2], bm_verts[4], bm_verts[5]])

# 1. Base Adho-Padma: 16 downward lotus petals
count_lower = 16
r_lower = 0.126
z_lower = 0.052
for i in range(count_lower):
    ang = (i / count_lower) * math.tau
    pos = Vector((math.cos(ang) * r_lower, math.sin(ang) * r_lower, z_lower))
    rot = Euler((math.radians(115), 0, ang - math.pi * 0.5), 'XYZ').to_matrix().to_4x4()
    mat_x = Matrix.Translation(pos) @ rot
    add_carved_petal_to_bmesh(bm_stand, mat_x, length=0.028, width=0.016, thickness=0.003, curl=-0.005)

# 2. Base Urdhva-Padma: 16 upward lotus petals
count_upper = 16
r_upper = 0.096
z_upper = 0.108
for i in range(count_upper):
    ang = (i / count_upper) * math.tau + (math.pi / count_upper)
    pos = Vector((math.cos(ang) * r_upper, math.sin(ang) * r_upper, z_upper))
    rot = Euler((math.radians(55), 0, ang - math.pi * 0.5), 'XYZ').to_matrix().to_4x4()
    mat_x = Matrix.Translation(pos) @ rot
    add_carved_petal_to_bmesh(bm_stand, mat_x, length=0.026, width=0.015, thickness=0.003, curl=0.006)

# 3. Vilakku Thattu Rim: 24 scalloped petal tips radiating around the dish
count_dish = 24
r_dish = 0.133
z_dish = 0.730
for i in range(count_dish):
    ang = (i / count_dish) * math.tau
    pos = Vector((math.cos(ang) * r_dish, math.sin(ang) * r_dish, z_dish))
    rot = Euler((math.radians(82), 0, ang - math.pi * 0.5), 'XYZ').to_matrix().to_4x4()
    mat_x = Matrix.Translation(pos) @ rot
    add_carved_petal_to_bmesh(bm_stand, mat_x, length=0.016, width=0.012, thickness=0.002, curl=0.003)

mesh_stand = bpy.data.meshes.new("CandleStand_Brass_Mesh")
bm_stand.to_mesh(mesh_stand)
bm_stand.free()
for p in mesh_stand.polygons:
    p.use_smooth = True

obj_stand = bpy.data.objects.new("CandleStand_Brass", mesh_stand)
obj_stand.data.materials.append(mat_brass)
bpy.context.collection.objects.link(obj_stand)

# ---------------------------------------------------------------------------
# 2. Lush Spiral Floral Garland around the Column
# ---------------------------------------------------------------------------
def get_column_radius(z):
    if z < 0.22:
        return 0.030
    elif z <= 0.31:
        t = (z - 0.22) / 0.09
        return 0.030 + math.sin(t * math.pi) * 0.024
    elif z <= 0.35:
        return 0.032
    elif z <= 0.46:
        t = (z - 0.35) / 0.11
        return 0.030 + math.sin(t * math.pi) * 0.027
    elif z <= 0.60:
        return 0.025
    else:
        t = (z - 0.60) / 0.07
        return 0.025 + t * 0.028

bm_garland = bmesh.new()
n_flowers = 96
z_start = 0.168
z_end = 0.655
total_turns = 3.25

# Pre-generate prototype blossom meshes
def add_blossom_to_bmesh(bm, mat_xform, is_marigold=True, radius=0.0135, mat_idx=0):
    if is_marigold:
        # 12-vertex ruffled pom-pom
        verts = []
        for p in range(12):
            p_ang = (p / 12) * math.tau
            pr = radius * (0.85 + 0.25 * math.sin(p * 3.5))
            pz = radius * 0.35 * math.cos(p * 2.5)
            verts.append(Vector((math.cos(p_ang) * pr, math.sin(p_ang) * pr, pz)))
        v_top = Vector((0, 0, radius * 0.65))
        v_bot = Vector((0, 0, -radius * 0.35))
        bm_verts = [bm.verts.new(mat_xform @ v) for v in verts]
        bm_top = bm.verts.new(mat_xform @ v_top)
        bm_bot = bm.verts.new(mat_xform @ v_bot)
        for p in range(12):
            p_next = (p + 1) % 12
            f1 = bm.faces.new([bm_top, bm_verts[p], bm_verts[p_next]])
            f1.material_index = mat_idx
            f2 = bm.faces.new([bm_verts[p_next], bm_verts[p], bm_bot])
            f2.material_index = mat_idx
    else:
        # Jasmine 3-bud starry cluster
        for k in range(3):
            k_ang = (k / 3) * math.tau
            bx = math.cos(k_ang) * (radius * 0.38)
            by = math.sin(k_ang) * (radius * 0.38)
            v_tip = Vector((bx + math.cos(k_ang) * radius * 0.3, by + math.sin(k_ang) * radius * 0.3, radius * 0.9))
            v_b0 = Vector((bx - radius * 0.22, by, 0))
            v_b1 = Vector((bx + radius * 0.22, by, 0))
            v_b2 = Vector((bx, by + radius * 0.22, 0))
            bt = bm.verts.new(mat_xform @ v_tip)
            b0 = bm.verts.new(mat_xform @ v_b0)
            b1 = bm.verts.new(mat_xform @ v_b1)
            b2 = bm.verts.new(mat_xform @ v_b2)
            f1 = bm.faces.new([bt, b0, b1])
            f2 = bm.faces.new([bt, b1, b2])
            f3 = bm.faces.new([bt, b2, b0])
            for f in (f1, f2, f3):
                f.material_index = mat_idx

for i in range(n_flowers):
    t = i / (n_flowers - 1)
    z = z_start + t * (z_end - z_start)
    theta = t * math.tau * total_turns + 0.38
    col_r = get_column_radius(z)
    flower_r = col_r + 0.0115
    fx = math.cos(theta) * flower_r
    fy = math.sin(theta) * flower_r

    pos = Vector((fx, fy, z))
    rot = Euler((
        math.radians(random.uniform(-15, 15)),
        math.radians(random.uniform(-15, 15)),
        theta + math.radians(random.uniform(-20, 20))
    ), 'XYZ').to_matrix().to_4x4()
    mat_x = Matrix.Translation(pos) @ rot

    pattern = (i // 2) % 2
    if pattern == 0:
        is_gold = (i % 4 == 0)
        mat_idx = 1 if is_gold else 0
        add_blossom_to_bmesh(bm_garland, mat_x, is_marigold=True, radius=0.0135, mat_idx=mat_idx)
    else:
        add_blossom_to_bmesh(bm_garland, mat_x, is_marigold=False, radius=0.010, mat_idx=2)

mesh_garland = bpy.data.meshes.new("CandleStand_Garland_Mesh")
bm_garland.to_mesh(mesh_garland)
bm_garland.free()
for p in mesh_garland.polygons:
    p.use_smooth = True

obj_garland = bpy.data.objects.new("CandleStand_Garland", mesh_garland)
obj_garland.data.materials.append(mat_marigold_orange)
obj_garland.data.materials.append(mat_marigold_gold)
obj_garland.data.materials.append(mat_jasmine_white)
bpy.context.collection.objects.link(obj_garland)

# ---------------------------------------------------------------------------
# 3. Scattered Fresh Flower Petals (Dish & Base)
# ---------------------------------------------------------------------------
def add_loose_petal_to_bmesh(bm, mat_xform, length=0.016, width=0.011, cup=0.003, mat_idx=0):
    raw_verts = [
        Vector((0, -length * 0.45, 0)),
        Vector((-width * 0.5, 0, cup * 0.7)),
        Vector((width * 0.5, 0, cup * 0.7)),
        Vector((0, length * 0.55, cup * 1.2)),
        Vector((0, 0, cup * 0.2)),
    ]
    bm_v = [bm.verts.new(mat_xform @ v) for v in raw_verts]
    f1 = bm.faces.new([bm_v[0], bm_v[1], bm_v[4]])
    f2 = bm.faces.new([bm_v[0], bm_v[4], bm_v[2]])
    f3 = bm.faces.new([bm_v[1], bm_v[3], bm_v[4]])
    f4 = bm.faces.new([bm_v[4], bm_v[3], bm_v[2]])
    for f in (f1, f2, f3, f4):
        f.material_index = mat_idx

# A. Dish Petals (48 petals inside Vilakku Thattu tray)
bm_dish = bmesh.new()
for i in range(48):
    ang = random.random() * math.tau
    rad = 0.038 + math.sqrt(random.random()) * 0.074
    px = math.cos(ang) * rad
    py = math.sin(ang) * rad
    pz = 0.720 + random.uniform(0.001, 0.005)

    pos = Vector((px, py, pz))
    rot = Euler((random.uniform(-0.25, 0.25), random.uniform(-0.25, 0.25), random.random() * math.tau), 'XYZ').to_matrix().to_4x4()
    mat_x = Matrix.Translation(pos) @ rot
    mat_idx = i % 4
    add_loose_petal_to_bmesh(bm_dish, mat_x, length=0.016, width=0.011, cup=0.003, mat_idx=mat_idx)

mesh_dish = bpy.data.meshes.new("CandleStand_DishPetals_Mesh")
bm_dish.to_mesh(mesh_dish)
bm_dish.free()
for p in mesh_dish.polygons:
    p.use_smooth = True

obj_dish = bpy.data.objects.new("CandleStand_DishPetals", mesh_dish)
obj_dish.data.materials.append(mat_rose_crimson)
obj_dish.data.materials.append(mat_rose_ruby)
obj_dish.data.materials.append(mat_marigold_orange)
obj_dish.data.materials.append(mat_marigold_gold)
bpy.context.collection.objects.link(obj_dish)

# B. Floor Petals (84 petals scattered on floor around Padma Peetha)
bm_floor = bmesh.new()
for i in range(84):
    ang = random.random() * math.tau
    rad = 0.168 + (random.random() ** 1.6) * 0.19
    px = math.cos(ang) * rad
    py = math.sin(ang) * rad
    pz = 0.002 + (i * 0.00008)

    pos = Vector((px, py, pz))
    rot = Euler((random.uniform(-0.15, 0.15), random.uniform(-0.15, 0.15), random.random() * math.tau), 'XYZ').to_matrix().to_4x4()
    mat_x = Matrix.Translation(pos) @ rot
    mat_idx = i % 4
    add_loose_petal_to_bmesh(bm_floor, mat_x, length=0.018, width=0.012, cup=0.003, mat_idx=mat_idx)

mesh_floor = bpy.data.meshes.new("CandleStand_FloorPetals_Mesh")
bm_floor.to_mesh(mesh_floor)
bm_floor.free()
for p in mesh_floor.polygons:
    p.use_smooth = True

obj_floor = bpy.data.objects.new("CandleStand_FloorPetals", mesh_floor)
obj_floor.data.materials.append(mat_rose_crimson)
obj_floor.data.materials.append(mat_rose_ruby)
obj_floor.data.materials.append(mat_marigold_orange)
obj_floor.data.materials.append(mat_marigold_gold)
bpy.context.collection.objects.link(obj_floor)

# ---------------------------------------------------------------------------
# 4. Export glTF / GLB Assets
# ---------------------------------------------------------------------------
bpy.ops.object.select_all(action='SELECT')
print(f"Exporting GLB to: {OUT_GLB_MODULE}")
bpy.ops.export_scene.gltf(
    filepath=OUT_GLB_MODULE,
    export_format='GLB',
    use_selection=True,
    export_apply=True,
    export_yup=True
)

import shutil
shutil.copy2(OUT_GLB_MODULE, OUT_GLB_PUBLIC)
print(f"Copied GLB to: {OUT_GLB_PUBLIC}")

# ---------------------------------------------------------------------------
# 5. Render High-Specular Studio Verification Screenshot
# ---------------------------------------------------------------------------
cam_data = bpy.data.cameras.new("VerifyCam")
cam_data.lens = 45
cam_obj = bpy.data.objects.new("VerifyCam", cam_data)
bpy.context.collection.objects.link(cam_obj)
cam_obj.location = (0.58, -0.95, 0.52)
direction = Vector((0, 0, 0.40)) - cam_obj.location
rot_quat = direction.to_track_quat('-Z', 'Y')
cam_obj.rotation_euler = rot_quat.to_euler()
bpy.context.scene.camera = cam_obj

# Studio Lights
light_key = bpy.data.lights.new("KeyLight", type='POINT')
light_key.energy = 55.0
light_key.color = (1.0, 0.94, 0.82)
obj_lk = bpy.data.objects.new("KeyLight", light_key)
obj_lk.location = (0.65, -0.75, 0.95)
bpy.context.collection.objects.link(obj_lk)

light_rim = bpy.data.lights.new("RimLight", type='POINT')
light_rim.energy = 75.0
light_rim.color = (1.0, 0.80, 0.45)
obj_lr = bpy.data.objects.new("RimLight", light_rim)
obj_lr.location = (-0.75, 0.55, 0.85)
bpy.context.collection.objects.link(obj_lr)

light_fill = bpy.data.lights.new("FillLight", type='POINT')
light_fill.energy = 25.0
light_fill.color = (0.92, 0.82, 0.72)
obj_lf = bpy.data.objects.new("FillLight", light_fill)
obj_lf.location = (-0.45, -0.85, 0.35)
bpy.context.collection.objects.link(obj_lf)

bpy.context.scene.render.engine = 'BLENDER_EEVEE_NEXT' if hasattr(bpy.types, 'RenderSettings') and 'BLENDER_EEVEE_NEXT' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE'
bpy.context.scene.render.resolution_x = 960
bpy.context.scene.render.resolution_y = 1280
bpy.context.scene.render.filepath = OUT_VERIFY_PNG

print(f"Rendering verification screenshot to {OUT_VERIFY_PNG}...")
bpy.ops.render.render(write_still=True)
print("Candle stand generation & verification complete!")
