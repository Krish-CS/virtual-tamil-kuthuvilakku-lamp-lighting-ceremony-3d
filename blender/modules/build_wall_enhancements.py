"""
build_wall_enhancements.py
Blender 5.3 headless script — builds:
  1. TH_Wall_Flowers  : Dense realistic flower bands on inner temple walls
  2. TH_Golden_Vinayagar : Seated golden Ganesha on sanctum wall
  3. TH_Sanctum_DivineSunburst : Radiating sun-ray + lotus relief behind Vinayagar

Export: d:/VILAKU INAUGRAL ANIMATION/blender/modules/wall_enhancements.glb
"""

import bpy
import math
import random
import os

random.seed(1234)

# ── Reset scene ────────────────────────────────────────────────────────────────
bpy.ops.wm.read_factory_settings(use_empty=True)
for col in list(bpy.data.collections):
    bpy.data.collections.remove(col)


# ── Material helpers ───────────────────────────────────────────────────────────
def mat(name, color=(1,1,1), metal=0.0, rough=0.5, emit=None, emit_s=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Metallic"].default_value = metal
    bsdf.inputs["Roughness"].default_value = rough
    if emit and emit_s > 0:
        bsdf.inputs["Emission Color"].default_value = (*emit, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_s
    return m

# Materials
m_marigold = mat("WallMarigold",  (1.0,  0.60, 0.00), rough=0.52, emit=(1.0, 0.70, 0.1), emit_s=0.08)
m_rose     = mat("WallRose",      (0.80, 0.04, 0.12), rough=0.50, emit=(0.9, 0.05, 0.1), emit_s=0.06)
m_jasmine  = mat("WallJasmine",   (0.97, 0.94, 0.86), rough=0.55)
m_leaf     = mat("WallLeaf",      (0.06, 0.34, 0.05), rough=0.72)
m_gold     = mat("VinayagarGold", (0.83, 0.65, 0.12), metal=0.94, rough=0.12,
                 emit=(1.0, 0.59, 0.05), emit_s=0.38)
m_sunburst = mat("SunburstGold",  (1.0,  0.62, 0.18), metal=0.75, rough=0.22,
                 emit=(1.0, 0.61, 0.18), emit_s=0.72)
m_stone    = mat("StoneWall",     (0.44, 0.34, 0.26), metal=0.0,  rough=0.82)


# ── Utility: select & join group, rename ──────────────────────────────────────
def join_group(prefix, final_name):
    related = [o for o in bpy.data.objects if o.name.startswith(prefix)]
    if not related:
        return None
    bpy.ops.object.select_all(action='DESELECT')
    for o in related:
        o.select_set(True)
    bpy.context.view_layer.objects.active = related[0]
    bpy.ops.object.join()
    bpy.context.active_object.name = final_name
    return bpy.context.active_object


def add_sphere(r, loc, name, m, segs=8):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, segments=segs, ring_count=6, location=loc)
    o = bpy.context.active_object
    o.name = name; o.data.name = name+"_m"
    o.data.materials.append(m)
    return o

def add_cyl(r, h, loc, name, m, rot=(0,0,0), segs=8):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, segments=segs, location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name; o.data.name = name+"_m"
    o.data.materials.append(m)
    return o

def add_ico(r, loc, name, m, sub=2):
    bpy.ops.mesh.primitive_ico_sphere_add(radius=r, subdivisions=sub, location=loc)
    o = bpy.context.active_object
    o.name = name; o.data.name = name+"_m"
    o.data.materials.append(m)
    return o


# ═══════════════════════════════════════════════════════════════════════════════
# 1. TEMPLE WALL FLOWERS
#    Left wall X=-2.4, Right wall X=+2.4, depth Y=0 → -6
#    Two height bands: Z=0.9 and Z=1.8 (Blender Z-up)
# ═══════════════════════════════════════════════════════════════════════════════

def make_marigold(prefix, loc):
    """12 petals + stamen dome = simple marigold"""
    n = 12
    for i in range(n):
        angle = (i / n) * math.tau
        px = loc[0] + math.cos(angle) * 0.038
        py = loc[1] + math.sin(angle) * 0.038
        pz = loc[2]
        # Petal: squished sphere
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.022, segments=6, ring_count=4,
                                              location=(px, py, pz))
        o = bpy.context.active_object
        o.name = f"{prefix}_petal_{i}"
        o.scale = (1.0, 0.55, 0.42)
        o.data.materials.append(m_marigold)
    # Stamen dome
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.016, segments=6, ring_count=4, location=loc)
    o = bpy.context.active_object
    o.name = f"{prefix}_stamen"
    # stamen yellow
    ms = mat(f"{prefix}_stamen_m", (1.0, 0.92, 0.1), rough=0.6)
    o.data.materials.append(ms)


def make_rose(prefix, loc):
    """5-petal layered rosette"""
    layers = [(5, 0.028, 0.0, 0.80), (4, 0.020, 0.012, 0.65), (3, 0.013, 0.022, 0.45)]
    for li, (n, r, zoff, scale) in enumerate(layers):
        for i in range(n):
            angle = (i / n) * math.tau + li * 0.3
            px = loc[0] + math.cos(angle) * r
            py = loc[1] + math.sin(angle) * r
            pz = loc[2] + zoff
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.018 * scale, segments=5, ring_count=4,
                                                  location=(px, py, pz))
            o = bpy.context.active_object
            o.name = f"{prefix}_layer{li}_petal{i}"
            o.scale = (1.0, 0.7, 0.35)
            o.data.materials.append(m_rose)
    # rose center
    add_sphere(0.010, loc, f"{prefix}_center", m_rose, segs=5)


def make_jasmine(prefix, loc):
    """5 oval petals + tiny stamen"""
    for i in range(5):
        angle = (i / 5) * math.tau
        px = loc[0] + math.cos(angle) * 0.018
        py = loc[1] + math.sin(angle) * 0.018
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.013, segments=5, ring_count=4,
                                              location=(px, py, loc[2]))
        o = bpy.context.active_object
        o.name = f"{prefix}_p{i}"
        o.scale = (1.0, 0.65, 0.4)
        o.data.materials.append(m_jasmine)
    add_sphere(0.006, loc, f"{prefix}_stamen", m_jasmine, segs=4)


def make_leaf_spray(prefix, loc, axis='x'):
    """3 leaves fanning outward"""
    for i in range(3):
        angle = (i / 3) * math.pi - math.pi / 3
        if axis == 'x':
            lx = loc[0]; ly = loc[1] + math.sin(angle) * 0.045; lz = loc[2] + math.cos(angle) * 0.028
        else:
            lx = loc[0] + math.sin(angle) * 0.045; ly = loc[1]; lz = loc[2] + math.cos(angle) * 0.028
        add_cyl(0.007, 0.055, (lx, ly, lz), f"{prefix}_leaf_{i}", m_leaf,
                rot=(angle if axis == 'y' else 0, 0, angle if axis == 'x' else 0))


FLOWER_COUNTER = [0]

def scatter_wall_flowers(wall_x, axis):
    """
    Scatter marigold/rose/jasmine + leaf sprays in two bands along a side wall.
    wall_x: X coordinate of wall (±2.4)
    axis: 'x' (left/right walls run along Y)
    """
    band_z = [0.9, 1.8]
    y_positions = [y * -0.35 for y in range(18)]  # Y from 0 to -6m in steps

    for bz in band_z:
        for yi, wy in enumerate(y_positions):
            # Offset slightly inward from wall
            ox = wall_x + (-0.055 if wall_x < 0 else 0.055)
            loc = (ox, wy, bz)
            fc = FLOWER_COUNTER[0]
            fc_str = f"{fc:04d}"

            rnd = (fc + yi) % 5
            if rnd in (0, 1):
                make_marigold(f"WF_marigold_{fc_str}", loc)
            elif rnd in (2, 3):
                make_rose(f"WF_rose_{fc_str}", loc)
            else:
                make_jasmine(f"WF_jasmine_{fc_str}", loc)

            # Leaf spray every 3rd flower
            if fc % 3 == 0:
                make_leaf_spray(f"WF_leaf_{fc_str}", loc, axis=axis)

            FLOWER_COUNTER[0] += 1


# Left and right walls
scatter_wall_flowers(-2.4, 'x')
scatter_wall_flowers( 2.4, 'x')

# Join all wall flowers
join_group("WF_", "TH_Wall_Flowers")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. TH_SANCTUM_DIVINESUNBURST
#    24 radiating spike rays + 16-petal lotus ring on sanctum back wall
#    Located at (X=0, Y=5.4, Z=1.6) in Blender coords
# ═══════════════════════════════════════════════════════════════════════════════

sb_cx, sb_cy, sb_cz = 0.0, 5.4, 1.6

# 24 radiating flat rays
n_rays = 24
ray_len = 0.55
for ri in range(n_rays):
    angle = (ri / n_rays) * math.tau
    rx = sb_cx + math.cos(angle) * ray_len * 0.5
    rz = sb_cz + math.sin(angle) * ray_len * 0.5
    rlen = ray_len + random.uniform(-0.08, 0.08)
    bpy.ops.mesh.primitive_cylinder_add(
        radius=0.014 - ri % 2 * 0.004,
        depth=rlen,
        segments=5,
        location=(rx, sb_cy, rz),
        rotation=(0, math.atan2(math.cos(angle), math.sin(angle)) + math.pi / 2, 0)
    )
    o = bpy.context.active_object
    o.name = f"SB_ray_{ri:02d}"
    o.scale = (1.0, 1.0, 1.0)
    o.rotation_euler[1] = math.atan2(rz - sb_cz, rx - sb_cx) + math.pi / 2
    o.data.materials.append(m_sunburst)

# 16-petal lotus ring around sunburst
n_lotus = 16
lotus_r = 0.68
for li in range(n_lotus):
    angle = (li / n_lotus) * math.tau
    lx = sb_cx + math.cos(angle) * lotus_r
    lz = sb_cz + math.sin(angle) * lotus_r
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.065, segments=6, ring_count=5,
                                          location=(lx, sb_cy - 0.02, lz))
    o = bpy.context.active_object
    o.name = f"SB_lotus_{li:02d}"
    o.scale = (0.6, 0.35, 1.2)
    o.data.materials.append(m_sunburst)

# Central disk
add_cyl(0.14, 0.04, (sb_cx, sb_cy, sb_cz), "SB_center_disk", m_sunburst, segs=16)

join_group("SB_", "TH_Sanctum_DivineSunburst")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. TH_GOLDEN_VINAYAGAR
#    Seated Ganesha at (X=0, Y=5.38, Z=0.56) = sanctum mandala center
# ═══════════════════════════════════════════════════════════════════════════════

vc = (0.0, 5.38, 0.56)  # world center

def vp(x, y, z):
    return (vc[0]+x, vc[1]+y, vc[2]+z)

# -- Torso (round pot belly) --
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.165, segments=12, ring_count=10, location=vp(0, 0, 0.19))
torso = bpy.context.active_object
torso.name = "VN_torso"
torso.scale = (1.0, 0.82, 1.1)
torso.data.materials.append(m_gold)

# -- Belly ornament (navel disk) --
add_cyl(0.040, 0.012, vp(0, -0.145, 0.16), "VN_navel", m_gold, segs=12)

# -- Legs (folded, padmasana position) --
for side in (-1, 1):
    # Upper leg
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.075, segments=8, ring_count=6,
                                          location=vp(side * 0.11, -0.13, 0.04))
    o = bpy.context.active_object; o.name = f"VN_leg_upper_{side}"
    o.scale = (1.2, 0.80, 0.55); o.data.materials.append(m_gold)
    # Foot
    add_sphere(0.042, vp(side * 0.0, -0.14, 0.00), f"VN_foot_{side}", m_gold, segs=6)

# -- Neck --
add_cyl(0.055, 0.045, vp(0, -0.07, 0.345), "VN_neck", m_gold, segs=8)

# -- Elephant Head (large sphere) --
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.145, segments=12, ring_count=10,
                                      location=vp(0, -0.065, 0.49))
head = bpy.context.active_object; head.name = "VN_head"
head.scale = (1.1, 0.88, 1.05); head.data.materials.append(m_gold)

# -- Ears (large flat ellipsoids) --
for side in (-1, 1):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.12, segments=8, ring_count=6,
                                          location=vp(side * 0.19, -0.055, 0.49))
    ear = bpy.context.active_object; ear.name = f"VN_ear_{side}"
    ear.scale = (0.42, 0.28, 0.72); ear.data.materials.append(m_gold)

# -- Trunk (curling down-left) --
trunk_segs = 7
for ti in range(trunk_segs):
    t = ti / (trunk_segs - 1)
    # Trunk curves forward/down and to the left
    tx = -0.045 * t * t
    ty = -0.08 - 0.085 * t
    tz = 0.355 - 0.145 * t + 0.03 * math.sin(t * math.pi)
    r_trunk = 0.028 * (1 - t * 0.4)
    add_sphere(r_trunk, vp(tx, ty, tz), f"VN_trunk_{ti}", m_gold, segs=5)

# -- Eyes (small white spheres) --
for side in (-1, 1):
    add_sphere(0.016, vp(side * 0.055, -0.195, 0.52), f"VN_eye_{side}",
               mat(f"VN_eye_m_{side}", (1.0, 0.98, 0.95), rough=0.3), segs=4)

# -- 4 Arms --
arm_specs = [
    # (side, shoulder_x, shoulder_z, elbow_dx, elbow_dz, hand_dx, hand_dz, hold)
    (-1, -0.14, 0.33, -0.16, 0.08, -0.19, 0.18, "broken_tusk"),   # left-up: broken tusk
    ( 1,  0.14, 0.33,  0.16, 0.08,  0.20, 0.18, "lotus"),          # right-up: lotus
    (-1, -0.14, 0.26, -0.17,-0.06, -0.19,-0.08, "abhaya"),         # left-down: abhaya mudra
    ( 1,  0.14, 0.26,  0.17,-0.06,  0.20,-0.08, "modak"),          # right-down: modak
]
for ai, (side, sx, sz, ex, ez, hx, hz, hold) in enumerate(arm_specs):
    # Upper arm
    add_cyl(0.028, 0.095, vp(sx, -0.1, sz), f"VN_arm_upper_{ai}", m_gold,
            rot=(0, 0, math.atan2(ez - sz, ex - sx)), segs=6)
    # Forearm
    add_cyl(0.022, 0.085, vp((sx + hx) * 0.5, -0.11, (sz + hz) * 0.5), f"VN_arm_lower_{ai}", m_gold,
            rot=(0, 0, math.atan2(hz - ez, hx - ex)), segs=6)
    # Hand blob
    add_sphere(0.030, vp(hx, -0.12, hz), f"VN_hand_{ai}", m_gold, segs=5)

    # Held object
    hol_loc = vp(hx + side * 0.03, -0.13, hz + 0.03)
    if hold == "broken_tusk":
        add_cyl(0.010, 0.065, hol_loc, f"VN_hold_tusk_{ai}", m_gold, rot=(0.4, 0, 0), segs=5)
    elif hold == "modak":
        add_sphere(0.028, hol_loc, f"VN_hold_modak_{ai}", m_gold, segs=4)
    elif hold == "lotus":
        # Simple flower disc
        add_cyl(0.028, 0.012, hol_loc, f"VN_hold_lotus_{ai}",
                mat(f"VN_lotus_m", (0.98, 0.70, 0.75), rough=0.5), segs=10)

# -- Dhoti (waist cloth — wide flat cylinder) --
add_cyl(0.19, 0.06, vp(0, -0.11, 0.08), "VN_dhoti", m_gold, segs=16)

# -- Crown (Kiritamakuta) --
crown_z = [0.63, 0.67, 0.72, 0.78]
crown_r = [0.095, 0.075, 0.055, 0.038]
for ci, (cz, cr) in enumerate(zip(crown_z, crown_r)):
    add_cyl(cr, 0.025, vp(0, -0.065, cz), f"VN_crown_{ci}", m_gold, segs=12)
# Crown tip jewel
add_sphere(0.020, vp(0, -0.065, 0.80), "VN_crown_tip", m_gold, segs=5)

# -- Necklace: small bead torus --
bpy.ops.mesh.primitive_torus_add(major_radius=0.11, minor_radius=0.009,
                                   major_segments=20, minor_segments=5,
                                   location=vp(0, -0.11, 0.33), rotation=(math.pi/2, 0, 0))
neck_torus = bpy.context.active_object; neck_torus.name = "VN_necklace"
neck_torus.data.materials.append(m_gold)

# -- Join all Vinayagar parts --
join_group("VN_", "TH_Golden_Vinayagar")


# ═══════════════════════════════════════════════════════════════════════════════
# EXPORT
# ═══════════════════════════════════════════════════════════════════════════════
out_path = r"d:\VILAKU INAUGRAL ANIMATION\blender\modules\wall_enhancements.glb"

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

size = os.path.getsize(out_path)
print(f"EXPORT_OK wall_enhancements.glb  size={size} bytes ({size//1024} KB)")
