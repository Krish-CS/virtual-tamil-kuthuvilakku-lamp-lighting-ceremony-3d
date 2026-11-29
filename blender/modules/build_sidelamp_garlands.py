"""
build_sidelamp_garlands.py
Blender 5.3 headless script — builds decorative flower garland rings
for the 4 side Deepastambham standing lamps and exports to sidelamp_garlands.glb.

Lamp world positions (Blender coords Z-up):
  FG Left:  (-1.76, -0.30, 0.65)   garland wraps waist
  FG Right: ( 1.76, -0.30, 0.65)
  BG Left:  (-1.28,  3.16, 1.21)   (sanctum landing lamps)
  BG Right: ( 1.28,  3.16, 1.21)

Each garland ring: thick torus of marigold + rose beads + 3-4 hanging tassels.
"""

import bpy
import math
import random

random.seed(42)

# ── Clear ──────────────────────────────────────────────────────────────────────
bpy.ops.wm.read_factory_settings(use_empty=True)

# ── Helpers ────────────────────────────────────────────────────────────────────

def make_mat(name, color, metallic=0.0, rough=0.5, emit=None, emit_strength=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = rough
    if emit and emit_strength > 0:
        bsdf.inputs["Emission Color"].default_value = (*emit, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    return mat

def add_mesh(geo_func, mat, name, loc=(0,0,0), rot=(0,0,0), scale=(1,1,1)):
    bpy.ops.mesh.primitive_ico_sphere_add(radius=1)  # placeholder, replaced below
    return None

def create_sphere(r, name, loc, mat, segs=8):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=segs, ring_count=6, location=loc)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name + "_mesh"
    obj.data.materials.append(mat)
    return obj

def create_cylinder(r, depth, name, loc, rot=(0,0,0), mat=None, segs=8):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=depth, segments=segs, location=loc, rotation=rot)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name + "_mesh"
    if mat:
        obj.data.materials.append(mat)
    return obj

def create_torus(maj_r, min_r, name, loc, rot=(0,0,0), mat=None, maj_seg=24, min_seg=8):
    bpy.ops.mesh.primitive_torus_add(
        major_radius=maj_r,
        minor_radius=min_r,
        major_segments=maj_seg,
        minor_segments=min_seg,
        location=loc,
        rotation=rot
    )
    obj = bpy.context.active_object
    obj.name = name
    obj.data.name = name + "_mesh"
    if mat:
        obj.data.materials.append(mat)
    return obj

# ── Materials ──────────────────────────────────────────────────────────────────
mat_marigold = make_mat("GarlandMarigold", (1.0, 0.62, 0.0), rough=0.55, emit=(1.0, 0.72, 0.1), emit_strength=0.08)
mat_rose = make_mat("GarlandRose", (0.80, 0.04, 0.12), rough=0.50, emit=(0.9, 0.05, 0.1), emit_strength=0.05)
mat_jasmine = make_mat("GarlandJasmine", (0.98, 0.95, 0.88), rough=0.52)
mat_leaf = make_mat("GarlandLeaf", (0.08, 0.38, 0.06), rough=0.72)
mat_gold = make_mat("SideLampGold", (0.86, 0.68, 0.14), metallic=0.92, rough=0.14, emit=(0.86, 0.60, 0.05), emit_strength=0.12)


def build_garland_ring(parent_name, cx, cy, cz, ring_r=0.14):
    """
    Build one complete decorative garland ring centered at (cx, cy, cz).
    - Ring of marigold + rose beads (alternating) on torus path
    - 3 hanging tassels of small flower blobs
    Returns a list of all created objects with names starting with parent_name.
    """
    objs = []
    n_beads = 24
    # Place bead spheres around the ring
    for i in range(n_beads):
        angle = (i / n_beads) * math.tau
        bx = cx + math.cos(angle) * ring_r
        by = cy + math.sin(angle) * ring_r
        bz = cz
        # Alternate marigold and rose
        mat = mat_marigold if i % 3 != 2 else mat_rose
        r_bead = 0.018 + random.uniform(-0.003, 0.003)
        name = f"{parent_name}_bead_{i:02d}"
        obj = create_sphere(r_bead, name, (bx, by, bz), mat, segs=6)
        objs.append(obj)

    # Jasmine accent dots between every 4 beads
    n_jasmine = 6
    for i in range(n_jasmine):
        angle = (i / n_jasmine) * math.tau + (0.5 / n_beads) * math.tau
        bx = cx + math.cos(angle) * ring_r
        by = cy + math.sin(angle) * ring_r
        bz = cz
        name = f"{parent_name}_jasmine_{i:02d}"
        obj = create_sphere(0.011, name, (bx, by, bz), mat_jasmine, segs=5)
        objs.append(obj)

    # Thin connecting vine torus (decorative ring base)
    vine_name = f"{parent_name}_vine"
    vine = create_torus(ring_r, 0.007, vine_name, (cx, cy, cz), rot=(0, 0, 0), mat=mat_leaf, maj_seg=28, min_seg=5)
    objs.append(vine)

    # 3 hanging tassels (front, front-left, front-right)
    tassel_angles = [math.pi * 1.5, math.pi * 1.1, math.pi * 1.9]
    for ti, ta in enumerate(tassel_angles):
        tx = cx + math.cos(ta) * ring_r
        ty = cy + math.sin(ta) * ring_r
        # Tassel stem
        stem = create_cylinder(0.005, 0.045, f"{parent_name}_tassel_stem_{ti}", (tx, ty, cz - 0.022), mat=mat_leaf)
        objs.append(stem)
        # Tassel tip flowers
        for fi in range(3):
            fz = cz - 0.04 - fi * 0.016
            fr = 0.013 - fi * 0.002
            mat_t = mat_marigold if fi == 0 else (mat_rose if fi == 1 else mat_jasmine)
            fname = f"{parent_name}_tassel_{ti}_flower_{fi}"
            fobj = create_sphere(fr, fname, (tx, ty, fz), mat_t, segs=5)
            objs.append(fobj)

    return objs


# ── Lamp positions (Blender world coords: X, Y, Z) ────────────────────────────
# In Blender: Y goes into the scene (depth), Z is up
# FG lamps at Blender Y=-0.30, BG lamps at Blender Y=3.16
# Garland wraps the lamp waist at Z=0.65 for FG, Z=1.21 for BG (baluster)

lamp_specs = [
    ("SideLamp_FG_Left_Garland",   -1.76, -0.30, 0.65),
    ("SideLamp_FG_Right_Garland",   1.76, -0.30, 0.65),
    ("SideLamp_BG_Left_Garland",   -1.28,  3.16, 1.21),
    ("SideLamp_BG_Right_Garland",   1.28,  3.16, 1.21),
]

all_objects = []
for lamp_name, lx, ly, lz in lamp_specs:
    ring_objs = build_garland_ring(lamp_name, cx=lx, cy=ly, cz=lz, ring_r=0.14)
    all_objects.extend(ring_objs)

# ── Join all objects by parent group ──────────────────────────────────────────
# Join each garland group into one mesh per lamp
for lamp_name, lx, ly, lz in lamp_specs:
    related = [o for o in bpy.data.objects if o.name.startswith(lamp_name)]
    if not related:
        continue
    bpy.ops.object.select_all(action='DESELECT')
    for o in related:
        o.select_set(True)
    bpy.context.view_layer.objects.active = related[0]
    bpy.ops.object.join()
    bpy.context.active_object.name = lamp_name


# ── Export ─────────────────────────────────────────────────────────────────────
out_path = r"d:\VILAKU INAUGRAL ANIMATION\blender\modules\sidelamp_garlands.glb"

bpy.ops.export_scene.gltf(
    filepath=out_path,
    export_format='GLB',
    export_image_format='AUTO',
    export_texcoords=True,
    export_normals=True,
    export_materials='EXPORT',
    export_colors=True,
    use_mesh_modifiers=True,
    export_apply=True,
)

import os
size = os.path.getsize(out_path)
print(f"EXPORT_OK sidelamp_garlands.glb  size={size} bytes ({size//1024} KB)")
