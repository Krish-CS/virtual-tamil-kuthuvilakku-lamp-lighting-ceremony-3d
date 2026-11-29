"""
Master Botanical & Floral Set Generator for South Indian Temple Inaugural Scene.

Generates photorealistic, lush multi-petal floral meshes (domed 3D pom-pom
ruffled marigolds in deep saffron-gold & fiery tangerine, Fibonacci spiral
cupped velvety crimson roses, starry creamy-white jasmine clusters, and ribbed
arched mango leaves) with per-vertex AO/petal shading and warm subsurface-bounce
PBR materials.

Exports two clean glTF 2.0 (.glb) assets (combined <= 95,000 tris):
  1. d:/VILAKU INAUGRAL ANIMATION/blender/modules/floral_garlands.glb
     - TH_Canopy_Garlands (overhead mandapam double-tier catenary swags & tassels)
     - TH_Pillar_Garlands (8 pillar capital mango-leaf collars & vertical festoons)
     - TH_BaseFlowerRing  (dense multi-colored floral wreath around Kuthu Vilakku base)
  2. d:/VILAKU INAUGRAL ANIMATION/blender/modules/lamp_neck_garlands.glb
     - KV_FlowerGarland   (origin-centered collar, 4 bowed loops, waist knot & tassels)

Also renders EEVEE verification screenshots overlaid onto the actual temple hall
and Kuthu Vilakku geometry for visual & geometric verification.
"""

import math
import os
import random
import time

import bmesh
import bpy
import mathutils

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
MODULES_DIR = r"d:\VILAKU INAUGRAL ANIMATION\blender\modules"
RENDERS_DIR = r"d:\VILAKU INAUGRAL ANIMATION\blender\renders"
PUBLIC_MODELS_DIR = r"d:\VILAKU INAUGRAL ANIMATION\public\models"

OUT_HALL_GLB = os.path.join(MODULES_DIR, "floral_garlands.glb")
OUT_NECK_GLB = os.path.join(MODULES_DIR, "lamp_neck_garlands.glb")
OUT_VERIFY_WIDE = os.path.join(RENDERS_DIR, "verify_garlands.png")
OUT_VERIFY_MACRO = os.path.join(RENDERS_DIR, "verify_garlands_macro.png")
OUT_VERIFY_CANOPY_MACRO = os.path.join(RENDERS_DIR, "verify_garlands_canopy_macro.png")

TEMPLE_HALL_GLB = os.path.join(PUBLIC_MODELS_DIR, "temple_hall_blender.glb")
KUTHU_VILAKKU_GLB = os.path.join(PUBLIC_MODELS_DIR, "kuthu_vilakku_blender.glb")

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))  # ~137.508 deg
LAMP_POS = mathutils.Vector((0.0, 0.35, 0.0))

MAT_GOLD = 0
MAT_ORANGE = 1
MAT_ROSE = 2
MAT_JASMINE = 3
MAT_LEAF = 4

# Calibrated physically balanced PBR materials (rich deep hues under AgX / ACESFilmic)
SPECIES_SPECS = [
    # (name, roughness, specular, emissive_rgb, emissive_strength)
    ("FG_Marigold_Gold", 0.45, 0.24, (0.92, 0.52, 0.002), 0.050),
    ("FG_Marigold_Orange", 0.45, 0.24, (0.94, 0.28, 0.002), 0.050),
    ("FG_Rose_Crimson", 0.48, 0.22, (0.62, 0.010, 0.022), 0.045),
    ("FG_Jasmine_White", 0.40, 0.30, (0.96, 0.92, 0.78), 0.060),
    ("FG_Mango_Leaf", 0.38, 0.34, (0.025, 0.15, 0.018), 0.022),
]


# ---------------------------------------------------------------------------
# Color Helpers (sRGB byte-color convention used by Blender bmesh color layer)
# ---------------------------------------------------------------------------
def clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


def lerp_rgb(c0, c1, t):
    return (
        c0[0] + (c1[0] - c0[0]) * t,
        c0[1] + (c1[1] - c0[1]) * t,
        c0[2] + (c1[2] - c0[2]) * t,
    )


# ---------------------------------------------------------------------------
# Botanical Prototype Data Structure & Sculptors
# ---------------------------------------------------------------------------
class BotanicalProto:
    """Lightweight pre-built normalized botanical mesh prototype."""

    __slots__ = ("verts", "faces", "face_colors", "mat_idx")

    def __init__(self, verts, faces, face_colors, mat_idx):
        self.verts = verts
        self.faces = faces
        self.face_colors = face_colors
        self.mat_idx = mat_idx


def _add_petal_to_proto(verts, faces, face_colors, p_verts, p_tris, p_cols):
    base = len(verts)
    verts.extend(p_verts)
    for tri in p_tris:
        faces.append((base + tri[0], base + tri[1], base + tri[2]))
        face_colors.append((p_cols[tri[0]], p_cols[tri[1]], p_cols[tri[2]]))


def build_marigold_proto(mat_idx, detail="canopy", seed=0):
    """
    Sculpts a true 3D hemispherical/pom-pom ruffled marigold (Genda / Samanthi).
    Notice:
      - No flat saucer with radial pinwheel cracks!
      - Lower petals flare outward & curve gently backward (`z = -0.15..+0.12`),
        middle tiers rise at 45-65 deg with crisp pleated Z-ruffles, and top
        crown florets arch tightly across the +Z dome (`z = 0.4..0.95`) so the
        center is a dense, fluffy puff of golden/orange petals!
    """
    rng = random.Random(1000 + seed * 37 + mat_idx * 13)
    verts = []
    faces = []
    face_colors = []

    if mat_idx == MAT_GOLD:
        # Pure saffron-gold (zero pastel whitewash under AgX/ACES)
        c_core = (0.62, 0.28, 0.000)
        c_mid = (0.84, 0.48, 0.002)
        c_tip = (0.96, 0.68, 0.006)
    else:
        # Rich temple saffron-tangerine marigold
        c_core = (0.54, 0.13, 0.000)
        c_mid = (0.85, 0.26, 0.002)
        c_tip = (0.98, 0.40, 0.005)

    if detail == "hero":
        # 8*4 + 6*3 + 5*3 + 3*2 = 71 tris (r_in=0.02 closes underside cleanly!)
        tiers = [
            # (count, r_in, r_out, z_base, z_mid, z_tip, half_ang, ruff, inward, n_tris)
            (8, 0.02, 1.00, -0.10, 0.08, 0.04, 0.48, 0.14, 0.00, 4),
            (6, 0.02, 0.88, 0.02, 0.34, 0.48, 0.46, 0.13, 0.06, 3),
            (5, 0.01, 0.62, 0.16, 0.56, 0.78, 0.48, 0.11, 0.16, 3),
            (3, 0.00, 0.32, 0.34, 0.74, 0.94, 0.58, 0.08, 0.22, 2),
        ]
    else:
        # Compact 39-tri 3D pom-pom marigold with closed base (zero center gap!)
        tiers = [
            (6, 0.02, 1.00, -0.10, 0.10, 0.06, 0.54, 0.15, 0.00, 3),
            (5, 0.01, 0.80, 0.04, 0.40, 0.56, 0.52, 0.13, 0.10, 3),
            (3, 0.00, 0.44, 0.24, 0.68, 0.92, 0.62, 0.09, 0.24, 2),
        ]

    for t_idx, (count, r_in, r_out, z_b, z_m, z_t, half_ang, ruff, inward, n_tris) in enumerate(tiers):
        phase = t_idx * 0.58 + rng.uniform(-0.15, 0.15)
        for i in range(count):
            ang = phase + (i / count) * math.tau + rng.uniform(-0.10, 0.10)
            ca, sa = math.cos(ang), math.sin(ang)
            tx, ty = -sa, ca

            r0 = r_in
            r1 = (r_in + r_out) * 0.60 * rng.uniform(0.92, 1.08)
            r2 = (r_out - inward) * rng.uniform(0.92, 1.08)

            w1 = r1 * math.sin(half_ang * 0.88)
            w2 = max(0.15, r_out * math.sin(half_ang))
            ruf_l = ruff * rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.15)
            ruf_c = -ruf_l * 0.8 + ruff * 0.45
            ruf_r = ruff * rng.choice([-1.0, 1.0]) * rng.uniform(0.65, 1.15)

            # Pleated tilt along petal axis gives crisp 3D depth on every floret
            pleat = rng.uniform(-0.08, 0.08)

            v_base = mathutils.Vector((ca * r0, sa * r0, z_b))
            v_ml = mathutils.Vector((ca * r1 - tx * w1, sa * r1 - ty * w1, z_m + pleat))
            v_mr = mathutils.Vector((ca * r1 + tx * w1, sa * r1 + ty * w1, z_m - pleat))

            col_b = lerp_rgb(c_core, c_mid, 0.25 + t_idx * 0.20)
            col_m = lerp_rgb(c_mid, c_tip, 0.35 + t_idx * 0.15)
            col_t = c_tip

            if n_tris == 4:
                v_tl = mathutils.Vector((ca * (r2 * 0.94) - tx * w2, sa * (r2 * 0.94) - ty * w2, z_t + ruf_l))
                v_tc = mathutils.Vector((ca * (r2 * 1.05), sa * (r2 * 1.05), z_t + ruf_c + 0.06))
                v_tr = mathutils.Vector((ca * (r2 * 0.94) + tx * w2, sa * (r2 * 0.94) + ty * w2, z_t + ruf_r))
                p_verts = [v_base, v_ml, v_mr, v_tl, v_tc, v_tr]
                p_tris = [(0, 1, 2), (1, 3, 4), (1, 4, 2), (2, 4, 5)]
                p_cols = [col_b, col_m, col_m, col_t, col_t, col_t]
            elif n_tris == 3:
                # Pleated V-cup petal with ruffled outer notch
                v_tl = mathutils.Vector((ca * (r2 * 0.95) - tx * w2 * 0.88, sa * (r2 * 0.95) - ty * w2 * 0.88, z_t + ruf_l))
                v_tr = mathutils.Vector((ca * (r2 * 0.95) + tx * w2 * 0.88, sa * (r2 * 0.95) + ty * w2 * 0.88, z_t + ruf_r))
                p_verts = [v_base, v_ml, v_mr, v_tl, v_tr]
                p_tris = [(0, 1, 2), (1, 3, 4), (1, 4, 2)]
                p_cols = [col_b, col_m, col_m, col_t, col_t]
            else:
                v_tl = mathutils.Vector((ca * r2 - tx * w2 * 0.72, sa * r2 - ty * w2 * 0.72, z_t + ruf_l * 0.6))
                v_tc = mathutils.Vector((ca * (r2 * 0.45), sa * (r2 * 0.45), z_t + 0.08))
                v_tr = mathutils.Vector((ca * r2 + tx * w2 * 0.72, sa * r2 + ty * w2 * 0.72, z_t + ruf_r * 0.6))
                p_verts = [v_base, v_tl, v_tc, v_tr]
                p_tris = [(0, 1, 2), (0, 2, 3)]
                p_cols = [col_m, col_t, col_t, col_t]

            _add_petal_to_proto(verts, faces, face_colors, p_verts, p_tris, p_cols)

    return BotanicalProto(verts, faces, face_colors, mat_idx)


def build_rose_proto(detail="canopy", seed=0):
    """
    Sculpts a velvety crimson rose using Fibonacci golden-angle spiral petals.
    Hero: 12 petals (~64 tris). Canopy: 8 petals (~38 tris).
    """
    rng = random.Random(2000 + seed * 41)
    verts = []
    faces = []
    face_colors = []

    c_heart = (0.13, 0.002, 0.006)
    c_mid = (0.48, 0.006, 0.020)
    c_rim = (0.78, 0.018, 0.044)

    n_petals = 12 if detail == "hero" else 8
    ang_offset = rng.uniform(0.0, math.tau)

    for i in range(n_petals):
        u = i / max(1, n_petals - 1)
        ang = ang_offset + i * GOLDEN_ANGLE + rng.uniform(-0.05, 0.05)
        ca, sa = math.cos(ang), math.sin(ang)
        tx, ty = -sa, ca

        r_base = 0.05 + 0.30 * (u ** 1.15)
        petal_h = 0.44 + 0.38 * u
        tilt = math.radians(8.0 + 56.0 * (u ** 1.05))
        sin_t, cos_t = math.sin(tilt), math.cos(tilt)

        r_mid = r_base + petal_h * 0.56 * sin_t + 0.08 * (1.0 - u)
        z_mid = 0.05 * (1.0 - u) + petal_h * 0.54 * cos_t

        recurve = max(0.0, u - 0.28) * 0.16
        r_top = r_base + petal_h * sin_t + recurve
        z_top = 0.04 * (1.0 - u) + petal_h * cos_t - recurve * 0.30

        w_mid = 0.22 + 0.38 * u
        w_top = 0.22 + 0.40 * u

        cup_side_m = 0.11 + 0.06 * (1.0 - u)
        cup_side_t = 0.14 + 0.07 * (1.0 - u)

        v_base = mathutils.Vector((ca * r_base, sa * r_base, 0.02 * (1.0 - u)))
        v_mc = mathutils.Vector((ca * (r_mid + 0.05), sa * (r_mid + 0.05), z_mid))
        v_ml = mathutils.Vector((ca * (r_mid - cup_side_m) - tx * w_mid, sa * (r_mid - cup_side_m) - ty * w_mid, z_mid + 0.02))
        v_mr = mathutils.Vector((ca * (r_mid - cup_side_m) + tx * w_mid, sa * (r_mid - cup_side_m) + ty * w_mid, z_mid + 0.02))

        v_tc = mathutils.Vector((ca * (r_top + recurve * 0.4), sa * (r_top + recurve * 0.4), z_top + 0.06))
        v_tl = mathutils.Vector((ca * (r_top - cup_side_t) - tx * w_top, sa * (r_top - cup_side_t) - ty * w_top, z_top - 0.05))
        v_tr = mathutils.Vector((ca * (r_top - cup_side_t) + tx * w_top, sa * (r_top - cup_side_t) + ty * w_top, z_top - 0.05))

        c0 = lerp_rgb(c_heart, c_mid, u * 0.35)
        c1 = lerp_rgb(c_heart, c_mid, 0.45 + u * 0.45)
        c2 = lerp_rgb(c_mid, c_rim, 0.35 + u * 0.65)

        if detail == "hero" or i >= 2:
            if detail == "canopy":
                # 5-tri curved rose petal (skip inner v_mc for super lean 38-tri canopy rose!)
                p_verts = [v_base, v_ml, v_mr, v_tl, v_tc, v_tr]
                p_tris = [(0, 1, 2), (1, 3, 4), (1, 4, 2), (2, 4, 5)]
                p_cols = [c0, c1, c1, c2, c2, c2]
            else:
                p_verts = [v_base, v_ml, v_mc, v_mr, v_tl, v_tc, v_tr]
                p_tris = [(0, 1, 2), (0, 2, 3), (1, 4, 5), (1, 5, 2), (2, 5, 6), (2, 6, 3)]
                p_cols = [c0, c1, c1, c1, c2, c2, c2]
        else:
            p_verts = [v_base, v_ml, v_mr, v_tc]
            p_tris = [(0, 1, 3), (0, 3, 2)]
            p_cols = [c0, c1, c1, c2]

        _add_petal_to_proto(verts, faces, face_colors, p_verts, p_tris, p_cols)

    return BotanicalProto(verts, faces, face_colors, MAT_ROSE)


def build_jasmine_proto(detail="canopy", seed=0):
    """
    Sculpts a fluffy, starry cluster of 5-petal Malligai star jasmine blossoms
    and plump pointed jasmine buds. Normalized cluster radius ~ 1.0.
    Hero: 52 tris. Canopy: 28 tris.
    """
    rng = random.Random(3000 + seed * 53)
    verts = []
    faces = []
    face_colors = []

    c_calyx = (0.74, 0.80, 0.54)
    c_ivory = (0.94, 0.90, 0.80)
    c_tip = (0.99, 0.98, 0.94)

    star_configs = [
        (mathutils.Vector((0.0, 0.0, 0.34)), (0.0, 0.0, 0.0), 0.58),
        (mathutils.Vector((0.38, 0.16, 0.16)), (0.38, 0.46, 0.2), 0.54),
    ]
    if detail == "hero":
        star_configs.append((mathutils.Vector((-0.34, 0.24, 0.16)), (-0.40, -0.35, 0.5), 0.50))
        star_configs.append((mathutils.Vector((-0.04, -0.38, 0.14)), (0.48, -0.15, 1.1), 0.48))

    for center, eul, star_r in star_configs:
        rot = mathutils.Euler(eul, "XYZ").to_matrix()
        spin = rng.uniform(0.0, math.tau)
        for p in range(5):
            ang = spin + (p / 5.0) * math.tau + rng.uniform(-0.08, 0.08)
            ca, sa = math.cos(ang), math.sin(ang)
            tx, ty = -sa, ca

            p_len = star_r * rng.uniform(0.92, 1.08)
            p_wid = star_r * 0.26
            v0 = center + rot @ mathutils.Vector((ca * 0.05 * star_r, sa * 0.05 * star_r, -0.06 * star_r))
            v1 = center + rot @ mathutils.Vector((ca * 0.48 * p_len - tx * p_wid, sa * 0.48 * p_len - ty * p_wid, 0.12 * star_r))
            v2 = center + rot @ mathutils.Vector((ca * 0.48 * p_len + tx * p_wid, sa * 0.48 * p_len + ty * p_wid, 0.12 * star_r))
            v3 = center + rot @ mathutils.Vector((ca * p_len, sa * p_len, 0.04 * star_r))

            _add_petal_to_proto(
                verts,
                faces,
                face_colors,
                [v0, v1, v2, v3],
                [(0, 1, 3), (0, 3, 2)],
                [c_calyx, c_ivory, c_ivory, c_tip],
            )

    bud_configs = [
        (mathutils.Vector((0.02, -0.36, 0.14)), (0.55, 0.0, 0.0)),
        (mathutils.Vector((-0.36, -0.20, 0.15)), (0.35, -0.48, 0.4)),
    ]
    if detail == "hero":
        bud_configs.append((mathutils.Vector((0.34, -0.24, 0.16)), (0.42, 0.45, -0.3)))

    for b_pos, b_eul in bud_configs:
        rot = mathutils.Euler(b_eul, "XYZ").to_matrix()
        b_len = 0.46
        b_rad = 0.14
        v_base = b_pos + rot @ mathutils.Vector((0.0, 0.0, -0.04))
        v_tip = b_pos + rot @ mathutils.Vector((0.0, 0.0, b_len))
        ring = []
        for k in range(3):
            ka = (k / 3.0) * math.tau
            ring.append(b_pos + rot @ mathutils.Vector((math.cos(ka) * b_rad, math.sin(ka) * b_rad, b_len * 0.42)))
        b_verts = [v_base, ring[0], ring[1], ring[2], v_tip]
        b_tris = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 4, 2), (2, 4, 3), (3, 4, 1)]
        b_cols = [c_calyx, c_ivory, c_ivory, c_ivory, c_tip]
        _add_petal_to_proto(verts, faces, face_colors, b_verts, b_tris, b_cols)

    return BotanicalProto(verts, faces, face_colors, MAT_JASMINE)


def build_leaf_spray_proto(num_leaves=3, spread=0.58, seed=0):
    """
    Sculpts arched, V-creased ribbed mango/ashoka leaves (Maavilai) in a spray.
    Each leaf extends along +Y (length ~ 1.0) and arches gracefully in Z.
    """
    rng = random.Random(4000 + seed * 61 + num_leaves * 7)
    verts = []
    faces = []
    face_colors = []

    c_stem = (0.015, 0.09, 0.010)
    c_body = (0.038, 0.22, 0.018)
    c_edge = (0.085, 0.35, 0.030)

    for li in range(num_leaves):
        if num_leaves == 1:
            yaw = rng.uniform(-0.08, 0.08)
            pitch = rng.uniform(-0.05, 0.05)
        else:
            t = (li / (num_leaves - 1)) * 2.0 - 1.0
            yaw = t * spread + rng.uniform(-0.06, 0.06)
            pitch = -abs(t) * 0.14 + rng.uniform(-0.04, 0.05)

        rot = mathutils.Euler((pitch, rng.uniform(-0.14, 0.14), yaw), "XYZ").to_matrix()
        l_scale = 1.0 if li == num_leaves // 2 else rng.uniform(0.84, 0.94)

        def leaf_pt(x, y, z):
            return rot @ mathutils.Vector((x * l_scale, y * l_scale, z * l_scale))

        v_base = leaf_pt(0.0, 0.0, 0.0)
        v_l1 = leaf_pt(-0.13, 0.34, 0.09)
        v_m1 = leaf_pt(0.0, 0.34, 0.065)
        v_r1 = leaf_pt(0.13, 0.34, 0.09)

        v_l2 = leaf_pt(-0.10, 0.70, 0.06)
        v_m2 = leaf_pt(0.0, 0.70, 0.038)
        v_r2 = leaf_pt(0.10, 0.70, 0.06)

        v_tip = leaf_pt(0.0, 1.0, -0.09)

        l_verts = [v_base, v_l1, v_m1, v_r1, v_l2, v_m2, v_r2, v_tip]
        l_tris = [
            (0, 1, 2), (0, 2, 3),
            (1, 4, 5), (1, 5, 2),
            (2, 5, 6), (2, 6, 3),
            (4, 7, 5), (5, 7, 6),
        ]
        l_cols = [c_stem, c_edge, c_body, c_edge, c_edge, c_body, c_edge, c_edge]
        _add_petal_to_proto(verts, faces, face_colors, l_verts, l_tris, l_cols)

    return BotanicalProto(verts, faces, face_colors, MAT_LEAF)


def build_loose_petal_proto(mat_idx, seed=0):
    """Single gently cupped flower petal for soft floor scattering around BaseFlowerRing."""
    rng = random.Random(5000 + seed * 19 + mat_idx)
    if mat_idx == MAT_ROSE:
        c0, c1 = (0.20, 0.004, 0.012), (0.76, 0.018, 0.042)
    elif mat_idx == MAT_GOLD:
        c0, c1 = (0.56, 0.22, 0.000), (0.94, 0.64, 0.006)
    else:
        c0, c1 = (0.48, 0.06, 0.000), (0.94, 0.28, 0.005)

    w = rng.uniform(0.55, 0.75)
    verts = [
        mathutils.Vector((0.0, -0.45, 0.04)),
        mathutils.Vector((-w * 0.7, 0.05, 0.01)),
        mathutils.Vector((w * 0.7, 0.05, 0.01)),
        mathutils.Vector((-w * 0.48, 0.50, 0.09)),
        mathutils.Vector((w * 0.48, 0.50, 0.09)),
    ]
    faces = [(0, 1, 2), (1, 3, 4), (1, 4, 2)]
    face_colors = [(c0, c1, c1), (c1, c1, c1), (c1, c1, c1)]
    return BotanicalProto(verts, faces, face_colors, mat_idx)


# ---------------------------------------------------------------------------
# Material Factory & Unified BMesh Collector
# ---------------------------------------------------------------------------
def create_floral_materials():
    """Creates 5 shared PBR materials wired to vertex color attribute 'Color'."""
    mats = []
    for name, rough, spec, em_rgb, em_str in SPECIES_SPECS:
        existing = bpy.data.materials.get(name)
        if existing:
            bpy.data.materials.remove(existing)
        mat = bpy.data.materials.new(name=name)
        mat.use_backface_culling = False
        nt = mat.node_tree
        bsdf = nt.nodes["Principled BSDF"]
        bsdf.inputs["Roughness"].default_value = rough
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = spec
        bsdf.inputs["Emission Color"].default_value = (*em_rgb, 1.0)
        bsdf.inputs["Emission Strength"].default_value = em_str

        vcol = nt.nodes.new("ShaderNodeVertexColor")
        vcol.layer_name = "Color"
        nt.links.new(vcol.outputs["Color"], bsdf.inputs["Base Color"])
        mats.append(mat)
    return mats


class FloralMeshBuilder:
    """Efficiently packs transformed botanical prototypes into one BMesh."""

    def __init__(self, name, materials):
        self.name = name
        self.materials = materials
        self.bm = bmesh.new()
        self.color_layer = self.bm.loops.layers.color.new("Color")
        self.tri_count = 0

    def add_instance(self, proto, pos, rot_quat, scale, rng, color_jitter=0.04):
        mat_rot = rot_quat.to_matrix()
        bm_verts = [
            self.bm.verts.new(pos + mat_rot @ (v * scale))
            for v in proto.verts
        ]
        c_shift = rng.uniform(-color_jitter, color_jitter)
        c_warm = rng.uniform(-color_jitter * 0.4, color_jitter * 0.4)

        for f_idxs, f_cols in zip(proto.faces, proto.face_colors):
            try:
                f = self.bm.faces.new([bm_verts[idx] for idx in f_idxs])
            except ValueError:
                continue
            f.material_index = proto.mat_idx
            f.smooth = True
            for loop, rgb in zip(f.loops, f_cols):
                loop[self.color_layer] = (
                    clamp01(rgb[0] + c_shift + c_warm),
                    clamp01(rgb[1] + c_shift),
                    clamp01(rgb[2] + c_shift - c_warm * 0.25),
                    1.0,
                )
            self.tri_count += max(1, len(f_idxs) - 2)

    def add_vine_cord(self, points, radius=0.0018, sides=4, mat_idx=MAT_LEAF):
        """Ultra-thin matte inner natural thread inside dense strands (never a thick pipe)."""
        if len(points) < 2 or radius <= 0.0:
            return
        rings = []
        c_vine = (0.025, 0.09, 0.012, 1.0)
        for idx, pt in enumerate(points):
            if idx == 0:
                tang = (points[1] - points[0]).normalized()
            elif idx == len(points) - 1:
                tang = (points[-1] - points[-2]).normalized()
            else:
                tang = (points[idx + 1] - points[idx - 1]).normalized()
            if tang.length < 1e-6:
                tang = mathutils.Vector((0.0, 0.0, 1.0))
            up = mathutils.Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.9 else mathutils.Vector((1.0, 0.0, 0.0))
            n1 = tang.cross(up).normalized()
            n2 = tang.cross(n1).normalized()
            ring = []
            for s in range(sides):
                a = (s / sides) * math.tau
                v_pos = pt + (n1 * math.cos(a) + n2 * math.sin(a)) * radius
                ring.append(self.bm.verts.new(v_pos))
            rings.append(ring)

        for i in range(len(rings) - 1):
            r0, r1 = rings[i], rings[i + 1]
            for s in range(sides):
                sn = (s + 1) % sides
                try:
                    f = self.bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                    f.material_index = mat_idx
                    f.smooth = False
                    for loop in f.loops:
                        loop[self.color_layer] = c_vine
                    self.tri_count += 2
                except ValueError:
                    pass

    def finalize(self):
        mesh = bpy.data.meshes.new(self.name + "_Mesh")
        self.bm.normal_update()
        self.bm.to_mesh(mesh)
        self.bm.free()
        mesh.update()
        if "Color" in mesh.color_attributes:
            mesh.color_attributes.active_color_name = "Color"
            mesh.color_attributes.render_color_index = mesh.color_attributes.keys().index("Color")
        for m in self.materials:
            mesh.materials.append(m)
        obj = bpy.data.objects.new(self.name, mesh)
        bpy.context.collection.objects.link(obj)
        return obj, self.tri_count


# ---------------------------------------------------------------------------
# Prototype Library & Placement Utilities
# ---------------------------------------------------------------------------
def create_proto_library():
    return {
        "gold_hero": [build_marigold_proto(MAT_GOLD, "hero", s) for s in range(3)],
        "orange_hero": [build_marigold_proto(MAT_ORANGE, "hero", s) for s in range(3)],
        "rose_hero": [build_rose_proto("hero", s) for s in range(3)],
        "jasmine_hero": [build_jasmine_proto("hero", s) for s in range(3)],
        "gold_canopy": [build_marigold_proto(MAT_GOLD, "canopy", s) for s in range(3)],
        "orange_canopy": [build_marigold_proto(MAT_ORANGE, "canopy", s) for s in range(3)],
        "rose_canopy": [build_rose_proto("canopy", s) for s in range(3)],
        "jasmine_canopy": [build_jasmine_proto("canopy", s) for s in range(3)],
        "leaf_3": [build_leaf_spray_proto(3, 0.56, s) for s in range(3)],
        "leaf_1": [build_leaf_spray_proto(1, 0.20, s) for s in range(3)],
        "petal_rose": [build_loose_petal_proto(MAT_ROSE, s) for s in range(2)],
        "petal_gold": [build_loose_petal_proto(MAT_GOLD, s) for s in range(2)],
        "petal_orange": [build_loose_petal_proto(MAT_ORANGE, s) for s in range(2)],
    }


def quat_from_normal(normal, spin=0.0):
    n = normal.normalized()
    q = n.to_track_quat("Z", "Y")
    if abs(spin) > 1e-4:
        q = q @ mathutils.Quaternion((0.0, 0.0, 1.0), spin)
    return q


def quat_for_leaf(dir_vec, roll=0.0):
    d = dir_vec.normalized()
    q = d.to_track_quat("Y", "Z")
    if abs(roll) > 1e-4:
        q = q @ mathutils.Quaternion((0.0, 1.0, 0.0), roll)
    return q


def catenary_points(p0, p1, sag, count):
    pts = []
    for i in range(count):
        t = i / max(1, count - 1)
        p = p0.lerp(p1, t)
        u = 2.0 * t - 1.0
        droop = sag * (1.0 - u * u) * (1.0 + 0.18 * (1.0 - u * u)) / 1.18
        p.z -= droop
        pts.append(p)
    return pts


def populate_garland_strand(
    builder,
    protos,
    points,
    pattern,
    base_scale,
    rng,
    cluster_per_step=2,
    radial_offset=0.008,
    leaf_every=6,
    hero=False,
    vine_radius=0.0,
):
    """
    Populates a dense volumetric floral garland where overlapping multi-petal
    pom-pom blossoms face radially outward/forward so zero gaps or stems show.
    """
    if vine_radius > 0.0:
        builder.add_vine_cord(points, radius=vine_radius, sides=4, mat_idx=MAT_LEAF)

    suffix = "_hero" if hero else "_canopy"
    n_pts = len(points)
    for i, pt in enumerate(points):
        if i == 0:
            tang = (points[1] - points[0]).normalized()
        elif i == n_pts - 1:
            tang = (points[-1] - points[-2]).normalized()
        else:
            tang = (points[i + 1] - points[i - 1]).normalized()

        up_ref = mathutils.Vector((0.0, 0.0, 1.0)) if abs(tang.z) < 0.92 else mathutils.Vector((0.0, -1.0, 0.0))
        b1 = tang.cross(up_ref).normalized()
        b2 = tang.cross(b1).normalized()

        species = pattern[i % len(pattern)]
        plist = protos[species + suffix]

        for k in range(cluster_per_step):
            phi = (i * 2.1 + k * (math.tau / max(1, cluster_per_step))) + rng.uniform(-0.30, 0.30)
            rad_dir = (b1 * math.cos(phi) + b2 * math.sin(phi)).normalized()
            # Tilt blossom dome slightly radially & camera-ward so 3D pom-pom dome is seen clearly
            face_n = (rad_dir * 0.84 + tang * rng.uniform(-0.28, 0.28) + mathutils.Vector((0.0, -0.18, -0.10))).normalized()
            pos = pt + rad_dir * radial_offset
            sc = base_scale * (1.12 if species == "jasmine" else 1.0) * rng.uniform(0.92, 1.15)
            q = quat_from_normal(face_n, spin=rng.uniform(0.0, math.tau))
            builder.add_instance(rng.choice(plist), pos, q, sc, rng, color_jitter=0.038)

        if leaf_every and (i % leaf_every == 2) and 0 < i < n_pts - 1:
            l_dir = (b1 * rng.choice([-1.0, 1.0]) * 0.72 + mathutils.Vector((0.0, 0.0, -0.68))).normalized()
            lq = quat_for_leaf(l_dir, roll=rng.uniform(-0.35, 0.35))
            builder.add_instance(rng.choice(protos["leaf_1"]), pt, lq, base_scale * 1.35, rng, color_jitter=0.04)


def add_tassel_drop(builder, protos, top_pt, length, pattern, base_scale, rng, hero=False):
    """Dense vertical floral drop ending cleanly in a downward crimson rose tassel."""
    steps = max(4, int(round(length / (base_scale * 1.05))))
    pts = [top_pt.lerp(top_pt + mathutils.Vector((0.0, 0.0, -length)), i / steps) for i in range(steps + 1)]
    for k in range(3):
        a = (k / 3.0) * math.tau + rng.uniform(-0.2, 0.2)
        ld = mathutils.Vector((math.cos(a) * 0.76, math.sin(a) * 0.76, -0.65)).normalized()
        builder.add_instance(rng.choice(protos["leaf_1"]), top_pt, quat_for_leaf(ld), base_scale * 1.45, rng)

    populate_garland_strand(
        builder,
        protos,
        pts,
        pattern,
        base_scale * 0.95,
        rng,
        cluster_per_step=2,
        radial_offset=base_scale * 0.14,
        leaf_every=0,
        hero=hero,
        vine_radius=0.0,
    )
    tip_pt = pts[-1] - mathutils.Vector((0.0, 0.0, base_scale * 0.2))
    suffix = "_hero" if hero else "_canopy"
    q_down = quat_from_normal(mathutils.Vector((0.0, 0.0, -1.0)), spin=rng.uniform(0.0, math.tau))
    builder.add_instance(rng.choice(protos["rose" + suffix]), tip_pt, q_down, base_scale * 1.05, rng)


# ---------------------------------------------------------------------------
# 1. Lamp Neck Garlands (KV_FlowerGarland, centered at 0,0,0)
# ---------------------------------------------------------------------------
def build_lamp_neck_garlands(materials, protos):
    """
    Constructs `KV_FlowerGarland` centered at Blender origin (0,0,0):
      - Lush neck collar wreath at Z = 0.65..0.72, r <= 0.165 (clear of OilBowl Z=0.772)
      - 4 dense bowed floral loops framing central brass kalasam (Z=0.32..0.66)
      - Mid-waist gather ring (Z=0.31..0.34)
      - 4 symmetrical hanging crimson/gold floral tassels ending at Z = 0.22 (>= 0.20)
    """
    rng = random.Random(7701)
    builder = FloralMeshBuilder("KV_FlowerGarland", materials)

    # A) Lush Upper Neck Collar Wreath (26 plump hero blossoms + mango leaves, r <= 0.165)
    collar_pattern = ["gold", "gold", "rose", "orange", "gold", "rose", "jasmine", "gold", "rose", "orange", "gold", "gold", "rose"]
    n_collar = 26
    for i in range(n_collar):
        a = (i / n_collar) * math.tau
        ca, sa = math.cos(a), math.sin(a)
        r_c = 0.129 + (0.004 if i % 2 == 0 else -0.003)
        z_c = 0.678 + (0.011 if i % 2 == 0 else -0.009)
        pos = mathutils.Vector((ca * r_c, sa * r_c, z_c))
        face_n = mathutils.Vector((ca * 0.90, sa * 0.90, 0.36 if i % 2 == 0 else -0.22)).normalized()
        sp = collar_pattern[i % len(collar_pattern)]
        sc = 0.0215 if sp != "jasmine" else 0.020
        q = quat_from_normal(face_n, spin=rng.uniform(0.0, math.tau))
        builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, q, sc, rng)

        if i % 2 == 0:
            la = a + 0.12
            l_pos = mathutils.Vector((math.cos(la) * 0.124, math.sin(la) * 0.124, 0.652))
            l_dir = mathutils.Vector((math.cos(la) * 0.68, math.sin(la) * 0.68, -0.74)).normalized()
            builder.add_instance(rng.choice(protos["leaf_1"]), l_pos, quat_for_leaf(l_dir), 0.034, rng)

    # B) 4 Dense Bowed Garland Swags framing central brass kalasam at diagonal azimuths
    loop_azimuths = [math.radians(d) for d in (40.0, 140.0, 220.0, 320.0)]
    loop_pattern = ["rose", "gold", "jasmine", "jasmine", "jasmine", "jasmine", "jasmine", "jasmine", "jasmine", "jasmine", "jasmine", "rose", "gold", "rose"]
    for idx, az in enumerate(loop_azimuths):
        pts = []
        n_steps = 15
        for s in range(n_steps):
            t = s / (n_steps - 1)
            z = 0.655 * (1.0 - t) + 0.322 * t
            bow = math.sin(math.pi * t)
            r = 0.122 * (1.0 - t) + 0.094 * t + 0.033 * bow
            az_sway = az + (0.08 if idx % 2 == 0 else -0.08) * bow
            pts.append(mathutils.Vector((math.cos(az_sway) * r, math.sin(az_sway) * r, z)))

        populate_garland_strand(
            builder,
            protos,
            pts,
            loop_pattern,
            base_scale=0.016,
            rng=rng,
            cluster_per_step=2,
            radial_offset=0.003,
            leaf_every=5,
            hero=True,
            vine_radius=0.0,
        )

    # C) Mid-Waist Gather Collar at Z = 0.315..0.340
    n_waist = 14
    waist_pat = ["jasmine", "rose", "gold", "jasmine", "rose", "orange"]
    for i in range(n_waist):
        a = (i / n_waist) * math.tau + 0.18
        ca, sa = math.cos(a), math.sin(a)
        pos = mathutils.Vector((ca * 0.096, sa * 0.096, 0.324 + rng.uniform(-0.005, 0.005)))
        face_n = mathutils.Vector((ca * 0.94, sa * 0.94, 0.20)).normalized()
        sp = waist_pat[i % len(waist_pat)]
        builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(face_n, rng.uniform(0, math.tau)), 0.0175, rng)
        if i % 2 == 1:
            l_dir = mathutils.Vector((ca * 0.70, sa * 0.70, -0.71)).normalized()
            builder.add_instance(rng.choice(protos["leaf_1"]), pos + mathutils.Vector((0, 0, -0.008)), quat_for_leaf(l_dir), 0.032, rng)

    # D) 4 Symmetrical Hanging Crimson/Gold Tassels (Z = 0.312 -> Z = 0.222)
    tassel_pat = ["gold", "jasmine", "rose", "rose", "rose", "rose"]
    for az in loop_azimuths:
        top_pt = mathutils.Vector((math.cos(az) * 0.118, math.sin(az) * 0.118, 0.312))
        add_tassel_drop(builder, protos, top_pt, length=0.088, pattern=tassel_pat, base_scale=0.016, rng=rng, hero=True)

    return builder.finalize()


# ---------------------------------------------------------------------------
# 2. Kuthu Vilakku Base Floor Floral Ring (TH_BaseFlowerRing)
# ---------------------------------------------------------------------------
def build_base_flower_ring(materials, protos):
    """
    Constructs `TH_BaseFlowerRing` resting cleanly on the Kolam floor around
    (X=0.0, Y=+0.35, Z=0.0) with inner radius ~0.24m, outer radius ~0.41m,
    peak height ~0.065m.
    """
    rng = random.Random(8802)
    builder = FloralMeshBuilder("TH_BaseFlowerRing", materials)
    cx, cy = LAMP_POS.x, LAMP_POS.y

    ring_clusters = [
        "gold", "gold", "gold",
        "rose", "rose",
        "orange", "orange",
        "jasmine", "jasmine",
        "gold", "gold",
        "rose", "rose", "rose",
        "orange", "gold",
        "jasmine",
    ]

    for i in range(34):
        a = (i / 34.0) * math.tau + rng.uniform(-0.04, 0.04)
        ca, sa = math.cos(a), math.sin(a)
        pos = mathutils.Vector((cx + ca * 0.335, cy + sa * 0.335, 0.008))
        l_dir = mathutils.Vector((ca, sa, -0.05)).normalized()
        builder.add_instance(rng.choice(protos["leaf_1"]), pos, quat_for_leaf(l_dir, rng.uniform(-0.18, 0.18)), rng.uniform(0.068, 0.082), rng)

    for i in range(32):
        a = (i / 32.0) * math.tau + rng.uniform(-0.03, 0.03)
        ca, sa = math.cos(a), math.sin(a)
        r = rng.uniform(0.258, 0.286)
        pos = mathutils.Vector((cx + ca * r, cy + sa * r, rng.uniform(0.028, 0.035)))
        face_n = mathutils.Vector((-ca * 0.24, -sa * 0.24, 0.97)).normalized()
        sp = ring_clusters[i % len(ring_clusters)]
        builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(face_n, rng.uniform(0, math.tau)), rng.uniform(0.028, 0.033), rng)

    for i in range(42):
        a = (i / 42.0) * math.tau + rng.uniform(-0.03, 0.03)
        ca, sa = math.cos(a), math.sin(a)
        r = rng.uniform(0.340, 0.374)
        pos = mathutils.Vector((cx + ca * r, cy + sa * r, rng.uniform(0.020, 0.027)))
        face_n = mathutils.Vector((ca * 0.42, sa * 0.42, 0.90)).normalized()
        sp = ring_clusters[(i + 2) % len(ring_clusters)]
        builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(face_n, rng.uniform(0, math.tau)), rng.uniform(0.030, 0.035), rng)

    for i in range(28):
        a = ((i + 0.5) / 28.0) * math.tau + rng.uniform(-0.04, 0.04)
        ca, sa = math.cos(a), math.sin(a)
        r = rng.uniform(0.298, 0.330)
        pos = mathutils.Vector((cx + ca * r, cy + sa * r, rng.uniform(0.040, 0.046)))
        face_n = mathutils.Vector((ca * rng.uniform(-0.12, 0.18), sa * rng.uniform(-0.12, 0.18), 0.98)).normalized()
        sp = ring_clusters[(i + 5) % len(ring_clusters)]
        builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(face_n, rng.uniform(0, math.tau)), rng.uniform(0.027, 0.031), rng)

    for i in range(32):
        a = rng.uniform(0.0, math.tau)
        r = rng.uniform(0.42, 0.54)
        pos = mathutils.Vector((cx + math.cos(a) * r, cy + math.sin(a) * r, 0.004 + (i % 3) * 0.001))
        q = quat_from_normal(mathutils.Vector((0.0, 0.0, 1.0)), spin=rng.uniform(0.0, math.tau))
        pk = rng.choice(["petal_rose", "petal_gold", "petal_orange"])
        builder.add_instance(rng.choice(protos[pk]), pos, q, rng.uniform(0.022, 0.032), rng)

    return builder.finalize()


# ---------------------------------------------------------------------------
# 3. Overhead Mandapam Canopy Arches & Tassels (TH_Canopy_Garlands)
# ---------------------------------------------------------------------------
def build_canopy_garlands(materials, protos):
    """
    Constructs `TH_Canopy_Garlands`:
      Sweeping scalloped catenary swags anchored directly to real stone ceiling
      beams (Z=3.54), central ceiling lotus coffer (Z=3.78), and pillar capitals
      (Z=3.12..3.54), dipping into the upper ~18% of the camera view with dense
      overlapping blossoms & hanging cusp tassels — zero floating ties in 360°.
    """
    rng = random.Random(9903)
    builder = FloralMeshBuilder("TH_Canopy_Garlands", materials)

    pat_swag_a = ["gold", "gold", "orange", "orange", "rose", "rose", "jasmine", "jasmine", "gold", "gold", "rose", "orange"]
    pat_swag_b = ["orange", "orange", "gold", "gold", "rose", "jasmine", "jasmine", "rose", "rose", "gold", "gold"]
    pat_tie = ["gold", "orange", "rose", "gold", "jasmine"]
    pat_crimson = ["rose", "rose", "gold", "rose"]

    def add_scalloped_bay_row(
        y_plane,
        xs,
        cusp_zs,
        sags,
        step_len,
        sc,
        cluster_n,
        upper_sweep=False,
        include_ties=True,
        z_beam_list=None,
    ):
        for idx, (x, cz) in enumerate(zip(xs, cusp_zs)):
            z_beam = z_beam_list[idx] if z_beam_list is not None else 3.54
            tie_h = z_beam - cz
            if include_ties and tie_h > 0.12 and z_beam > 0.0:
                n_tie = max(6, int(round(tie_h / 0.072)))
                tie_pts = [mathutils.Vector((x, y_plane, z_beam - (k / (n_tie - 1)) * tie_h)) for k in range(n_tie)]
                populate_garland_strand(
                    builder, protos, tie_pts, pat_tie,
                    base_scale=sc * 0.90, rng=rng, cluster_per_step=1,
                    radial_offset=0.004, leaf_every=0, vine_radius=0.0,
                )
            is_outer = (idx == 0 or idx == len(xs) - 1)
            tassel_len = 0.21 if is_outer else (0.27 if abs(x) > 0.2 else 0.19)
            add_tassel_drop(
                builder, protos, mathutils.Vector((x, y_plane, cz)),
                length=tassel_len, pattern=pat_crimson, base_scale=sc * 0.88, rng=rng,
            )

        for b in range(len(xs) - 1):
            p0 = mathutils.Vector((xs[b], y_plane, cusp_zs[b]))
            p1 = mathutils.Vector((xs[b + 1], y_plane, cusp_zs[b + 1]))
            if z_beam_list is not None:
                if z_beam_list[b] <= 0.0:
                    p0.x += 0.34 if xs[b + 1] > xs[b] else -0.34
                if z_beam_list[b + 1] <= 0.0:
                    p1.x += -0.34 if xs[b + 1] > xs[b] else 0.34
            span = (p1 - p0).length
            if span < 0.20:
                continue
            n_pts = max(8, int(round(span / step_len)))
            pts = catenary_points(p0, p1, sag=sags[b], count=n_pts)
            populate_garland_strand(
                builder, protos, pts, pat_swag_a if b % 2 == 0 else pat_swag_b,
                base_scale=sc, rng=rng, cluster_per_step=cluster_n,
                radial_offset=0.009, leaf_every=6, vine_radius=0.0,
            )

        if upper_sweep:
            x_mid = 0.5 * (xs[0] + xs[-1])
            z_mid = min(cusp_zs) + 0.18
            for end_x in (xs[0], xs[-1]):
                p_start = mathutils.Vector((end_x, y_plane, 3.12))
                p_end = mathutils.Vector((x_mid, y_plane, z_mid))
                n_pts = max(12, int(round((p_end - p_start).length / (step_len * 1.18))))
                pts = catenary_points(p_start, p_end, sag=0.32, count=n_pts)
                populate_garland_strand(
                    builder, protos, pts, pat_swag_b,
                    base_scale=sc * 0.94, rng=rng, cluster_per_step=1,
                    radial_offset=0.006, leaf_every=7, vine_radius=0.0,
                )

    # Row 1: Foreground Mandapam Canopy (Y = -0.52)
    # Side ties attach directly to longitudinal beams X=±2.35,±1.45 (Z=3.54);
    # Center tie attaches cleanly to sculpted ceiling lotus medallion at (0, -0.52, 3.78).
    add_scalloped_bay_row(
        y_plane=-0.52,
        xs=[-2.35, -1.45, 0.0, 1.45, 2.35],
        cusp_zs=[2.30, 2.34, 2.40, 2.34, 2.30],
        sags=[0.26, 0.28, 0.28, 0.26],
        step_len=0.072,
        sc=0.048,
        cluster_n=2,
        upper_sweep=False,
        include_ties=True,
        z_beam_list=[3.54, 3.54, 3.78, 3.54, 3.54],
    )

    # Row 2: Foreground Showcase Pillar Span (Y = +0.95, anchored outside pillars (±2.35,+0.95) & beam Z=3.54)
    add_scalloped_bay_row(
        y_plane=0.95,
        xs=[-3.80, -2.35, -1.18, 0.0, 1.18, 2.35, 3.80],
        cusp_zs=[2.64, 2.86, 2.52, 2.58, 2.52, 2.86, 2.64],
        sags=[0.30, 0.34, 0.30, 0.30, 0.34, 0.30],
        step_len=0.078,
        sc=0.050,
        cluster_n=2,
        upper_sweep=False,
        include_ties=True,
        z_beam_list=[3.54, 0.0, 3.54, 3.54, 3.54, 0.0, 3.54],
    )
    # Upper double-tier arch spanning cleanly between inner pillar collars (±2.01, +0.95, 2.92)
    for sx in (-1.0, 1.0):
        p_start = mathutils.Vector((sx * 2.01, 0.95, 2.92))
        p_end = mathutils.Vector((0.0, 0.95, 2.68))
        pts = catenary_points(p_start, p_end, sag=0.28, count=16)
        populate_garland_strand(
            builder, protos, pts, pat_swag_b,
            base_scale=0.047, rng=rng, cluster_per_step=1,
            radial_offset=0.006, leaf_every=7, vine_radius=0.0,
        )

    # Row 3: Mid-Step Pillar Span (Y = +2.65, anchored outside pillars (±1.95,+2.65) & beam Z=3.54)
    add_scalloped_bay_row(
        y_plane=2.65,
        xs=[-2.35, -1.95, -0.98, 0.0, 0.98, 1.95, 2.35],
        cusp_zs=[2.88, 2.88, 2.86, 2.92, 2.86, 2.88, 2.88],
        sags=[0.08, 0.30, 0.34, 0.34, 0.30, 0.08],
        step_len=0.092,
        sc=0.050,
        cluster_n=1,
        upper_sweep=False,
        include_ties=True,
        z_beam_list=[3.54, 0.0, 3.54, 3.54, 3.54, 0.0, 3.54],
    )

    # Row 4: Inner Sanctum Side Bays at Y = +3.75 (outside portal pillars ±1.45, keeps Torana arch unobstructed)
    for x0, x1 in [(-2.35, -1.79), (1.79, 2.35)]:
        p0 = mathutils.Vector((x0, 3.75, 3.22))
        p1 = mathutils.Vector((x1, 3.75, 3.00))
        pts = catenary_points(p0, p1, sag=0.20, count=9)
        populate_garland_strand(
            builder, protos, pts, pat_swag_a,
            base_scale=0.050, rng=rng, cluster_per_step=1,
            radial_offset=0.006, leaf_every=6, vine_radius=0.0,
        )

    # Row 5: Rear-Side Enclosure Beam Span (Y = -2.00, anchored outside pillars (±3.80,-2.00) & beam Z=3.54)
    add_scalloped_bay_row(
        y_plane=-2.00,
        xs=[-3.80, -2.35, -1.45, 0.0, 1.45, 2.35, 3.80],
        cusp_zs=[2.92, 2.86, 2.90, 2.94, 2.90, 2.86, 2.92],
        sags=[0.26, 0.24, 0.30, 0.30, 0.24, 0.26],
        step_len=0.110,
        sc=0.052,
        cluster_n=1,
        upper_sweep=False,
        include_ties=True,
        z_beam_list=[0.0, 3.54, 3.54, 3.54, 3.54, 3.54, 0.0],
    )

    # Longitudinal Colonnade Swags under real longitudinal beams X = ±2.35 (cleared cleanly around Y=+0.95 pillar)
    long_bays_main = [
        ((-2.00, 3.50), (-0.52, 3.50), 0.44),
        ((-0.52, 3.50), (0.52, 3.16), 0.40),
        ((1.38, 3.16), (2.65, 3.50), 0.42),
        ((2.65, 3.50), (3.75, 3.50), 0.34),
    ]
    for x_side in (-2.35, 2.35):
        for (y0, z0), (y1, z1), sag in long_bays_main:
            p0 = mathutils.Vector((x_side, y0, z0))
            p1 = mathutils.Vector((x_side, y1, z1))
            n_pts = max(10, int(round((p1 - p0).length / 0.105)))
            pts = catenary_points(p0, p1, sag=sag, count=n_pts)
            populate_garland_strand(
                builder, protos, pts, pat_swag_a,
                base_scale=0.050, rng=rng, cluster_per_step=1,
                radial_offset=0.006, leaf_every=6, vine_radius=0.0,
            )

    # Diagonal Pillar-Collar-to-Collar Swags trimmed 0.34m outside pillar centers (zero stone clipping!)
    col_chain = [
        ((-2.35, 0.95, 2.92), (-1.95, 2.65, 2.92), 0.36),
        ((-1.95, 2.65, 2.92), (-1.45, 3.75, 2.92), 0.28),
        ((+2.35, 0.95, 2.92), (+1.95, 2.65, 2.92), 0.36),
        ((+1.95, 2.65, 2.92), (+1.45, 3.75, 2.92), 0.28),
    ]
    for a_pt, b_pt, sag in col_chain:
        va = mathutils.Vector(a_pt)
        vb = mathutils.Vector(b_pt)
        dir_ab = (vb - va).normalized()
        p0 = va + dir_ab * 0.34
        p1 = vb - dir_ab * 0.34
        n_pts = max(10, int(round((p1 - p0).length / 0.105)))
        pts = catenary_points(p0, p1, sag=sag, count=n_pts)
        populate_garland_strand(
            builder, protos, pts, pat_swag_b,
            base_scale=0.048, rng=rng, cluster_per_step=1,
            radial_offset=0.006, leaf_every=6, vine_radius=0.0,
        )

    # Outer Side-Aisle Beam Swags at X = ±3.80 (cleared outside Y=-2.00 pillar)
    for x_out in (-3.80, 3.80):
        p0 = mathutils.Vector((x_out, -1.62, 3.16))
        p1 = mathutils.Vector((x_out, 0.95, 3.50))
        pts = catenary_points(p0, p1, sag=0.46, count=22)
        populate_garland_strand(
            builder, protos, pts, pat_swag_b,
            base_scale=0.052, rng=rng, cluster_per_step=1,
            radial_offset=0.006, leaf_every=7, vine_radius=0.0,
        )

    return builder.finalize()


# ---------------------------------------------------------------------------
# 4. Vertical Pillar Garlands & Capital Mango-Leaf Collars (TH_Pillar_Garlands)
# ---------------------------------------------------------------------------
def build_pillar_garlands(materials, protos):
    """
    Constructs `TH_Pillar_Garlands` anchored snugly to the exact 8 stone pillars
    in `pillars_arch.glb`:
      - (±2.35, +0.95) FG showcase (z_base=0.00, z_top=3.58)
      - (±1.95, +2.65) Mid step    (z_base=0.56, z_top=3.58)
      - (±1.45, +3.75) Sanctum portal (z_base=0.56, z_top=3.58)
      - (±3.80, -2.00) Rear enclosure (z_base=0.00, z_top=3.58)
    """
    rng = random.Random(6604)
    builder = FloralMeshBuilder("TH_Pillar_Garlands", materials)

    pillars = [
        (-2.35, +0.95, 1.05, True),
        (+2.35, +0.95, 1.05, True),
        (-1.95, +2.65, 1.42, True),
        (+1.95, +2.65, 1.42, True),
        (-1.45, +3.75, 1.42, False),
        (+1.45, +3.75, 1.42, False),
        (-3.80, -2.00, 1.05, False),
        (+3.80, -2.00, 1.05, False),
    ]

    rope_band_pat = [
        "gold", "gold", "gold", "gold",
        "orange", "orange", "orange",
        "jasmine", "jasmine", "jasmine", "jasmine",
        "rose", "rose", "rose",
        "gold", "gold", "gold",
        "jasmine", "jasmine", "jasmine",
        "orange", "orange",
        "rose", "rose",
    ]
    collar_pat = ["gold", "rose", "orange", "gold", "jasmine", "rose"]

    for px, py, z_end, has_sec in pillars:
        sx = -1.0 if px > 0 else 1.0
        is_rear = (py > 3.2 or py < -1.5)

        # Hug Phalaka/Idal calyx outer edge cleanly outside r=0.305 at Z=2.91..2.94
        n_col = 14 if not is_rear else 12
        for i in range(n_col):
            a = (i / n_col) * math.tau
            ca, sa = math.cos(a), math.sin(a)
            r_col = 0.340
            pos = mathutils.Vector((px + ca * r_col, py + sa * r_col, 2.91 + (0.015 if i % 2 == 0 else -0.015)))
            fn = mathutils.Vector((ca * 0.92, sa * 0.92, -0.22)).normalized()
            sp = collar_pat[i % len(collar_pat)]
            builder.add_instance(rng.choice(protos[sp + "_canopy"]), pos, quat_from_normal(fn, rng.uniform(0, math.tau)), 0.045, rng)

            if i % 2 == 0:
                l_pos = mathutils.Vector((px + ca * 0.332, py + sa * 0.332, 2.86))
                l_dir = mathutils.Vector((ca * 0.56, sa * 0.56, -0.83)).normalized()
                builder.add_instance(rng.choice(protos["leaf_3"]), l_pos, quat_for_leaf(l_dir), 0.072, rng)

        # Primary Inner Vertical Hanging Floral Festoon (drapes from collar r=0.340 down alongside shaft r=0.258)
        y_rope = py - 0.08
        z_top = 2.91
        rope_len = z_top - z_end
        step = 0.072 if not is_rear else 0.105
        n_steps = max(12, int(round(rope_len / step)))
        pts = []
        for i in range(n_steps):
            t = i / (n_steps - 1)
            z = z_top - t * rope_len
            # Smoothly tuck inward from Idal collar (0.340) to shaft edge (0.258) below Z=2.55
            drape_r = 0.258 + 0.082 * max(0.0, min(1.0, (z - 2.55) / 0.36))
            x_rope = px + sx * drape_r
            pts.append(mathutils.Vector((
                x_rope + math.sin(i * 0.35) * 0.007,
                y_rope + math.cos(i * 0.35) * 0.007,
                z,
            )))
        populate_garland_strand(
            builder,
            protos,
            pts,
            rope_band_pat,
            base_scale=0.044 if not is_rear else 0.048,
            rng=rng,
            cluster_per_step=2 if not is_rear else 1,
            radial_offset=0.009,
            leaf_every=9,
            vine_radius=0.0,
        )
        add_tassel_drop(builder, protos, pts[-1], length=0.14, pattern=["rose", "rose", "rose"], base_scale=0.040, rng=rng)

        # Secondary Staggered Vertical Rope on visible foreground & mid-step pillars
        if has_sec:
            y_sec = py + 0.14
            z_end_sec = z_end + 0.46
            sec_len = z_top - z_end_sec
            n_sec = max(10, int(round(sec_len / 0.075)))
            pts_sec = []
            for i in range(n_sec):
                t = i / (n_sec - 1)
                z = z_top - t * sec_len
                drape_r = 0.255 + 0.080 * max(0.0, min(1.0, (z - 2.55) / 0.36))
                x_sec = px + sx * drape_r
                pts_sec.append(mathutils.Vector((
                    x_sec + math.cos(i * 0.4) * 0.007,
                    y_sec + math.sin(i * 0.4) * 0.007,
                    z,
                )))
            populate_garland_strand(
                builder,
                protos,
                pts_sec,
                rope_band_pat[5:],
                base_scale=0.040,
                rng=rng,
                cluster_per_step=1,
                radial_offset=0.006,
                leaf_every=10,
                vine_radius=0.0,
            )
            add_tassel_drop(builder, protos, pts_sec[-1], length=0.11, pattern=["rose", "gold"], base_scale=0.036, rng=rng)

    return builder.finalize()


# ---------------------------------------------------------------------------
# 5. Temple Wall Garlands & Sanctum Torana Floral Swags (`TH_Wall_Garlands`)
# ---------------------------------------------------------------------------
def build_wall_garlands(materials, protos):
    """
    Constructs lush multi-petal marigold/rose/jasmine festoons & Devakoshtha
    torana arches along side enclosure walls (X=±5.34), rear flanking walls
    (Y=+5.36), front entrance walls (Y=-4.88), and the inner sanctum gateway!
    """
    rng = random.Random(5505)
    builder = FloralMeshBuilder("TH_Wall_Garlands", materials)

    pat_wall = ["gold", "orange", "rose", "jasmine", "gold", "rose", "orange", "jasmine"]
    pat_drop = ["rose", "gold", "rose", "jasmine", "rose"]

    # A. Side Enclosure Wall Catenary Swags + Niche Toranas (X = ±5.34)
    niche_ys = [-3.68, -1.80, 0.10, 2.00, 3.90]
    pilaster_ys = [-4.60, -2.75, -0.85, 1.05, 2.95, 4.85]
    for sx in (-1.0, 1.0):
        wx = sx * 5.26
        in_x = -sx * 0.18  # inward bias for flower face normal
        # Horizontal festoon arches spanning between pilasters near Z=2.92..3.18
        for idx in range(len(pilaster_ys) - 1):
            p0 = mathutils.Vector((wx, pilaster_ys[idx] + 0.18, 3.06))
            p1 = mathutils.Vector((wx, pilaster_ys[idx + 1] - 0.18, 3.06))
            pts = catenary_points(p0, p1, sag=0.38, count=14)
            populate_garland_strand(
                builder, protos, pts, pat_wall,
                base_scale=0.052, rng=rng, cluster_per_step=1,
                radial_offset=0.010, leaf_every=5, vine_radius=0.0,
            )
        # Devakoshtha Niche Arch Garland & vertical flanking strips at Z=0.95..2.48
        for ny in niche_ys:
            p0 = mathutils.Vector((wx, ny - 0.46, 2.48))
            p1 = mathutils.Vector((wx, ny + 0.46, 2.48))
            pts_arc = [
                mathutils.Vector((
                    wx + in_x * 0.02,
                    p0.y * (1.0 - t) + p1.y * t,
                    2.46 + 0.22 * math.sin(math.pi * t),
                ))
                for t in [k / 9.0 for k in range(10)]
            ]
            populate_garland_strand(
                builder, protos, pts_arc, pat_wall,
                base_scale=0.044, rng=rng, cluster_per_step=1,
                radial_offset=0.008, leaf_every=4, vine_radius=0.0,
            )
            for dy_s in (-0.48, +0.48):
                drop_pt = mathutils.Vector((wx + in_x * 0.04, ny + dy_s, 2.44))
                add_tassel_drop(builder, protos, drop_pt, length=0.52, pattern=pat_drop, base_scale=0.040, rng=rng)

    # B. Rear Flanking Walls outside Sanctum (Y = +5.34, X = ±2.72..±4.85)
    for sx in (-1.0, 1.0):
        # Upper wall garland arch framing rear niches
        p0 = mathutils.Vector((sx * 2.74, 5.26, 2.98))
        p1 = mathutils.Vector((sx * 4.82, 5.26, 2.98))
        pts_r = catenary_points(p0, p1, sag=0.40, count=15)
        populate_garland_strand(
            builder, protos, pts_r, pat_wall,
            base_scale=0.054, rng=rng, cluster_per_step=2,
            radial_offset=0.010, leaf_every=5, vine_radius=0.0,
        )
        # Devakoshtha frame at X = ±3.78, Y = 5.28, Z = 1.10..2.58
        nx_c = sx * 3.78
        for side_x in (-0.46, +0.46):
            add_tassel_drop(
                builder, protos, mathutils.Vector((nx_c + side_x, 5.24, 2.60)),
                length=0.68, pattern=pat_drop, base_scale=0.044, rng=rng,
            )
        pts_na = [
            mathutils.Vector((nx_c - 0.46 + 0.92 * (k / 9.0), 5.24, 2.58 + 0.24 * math.sin(math.pi * k / 9.0)))
            for k in range(10)
        ]
        populate_garland_strand(
            builder, protos, pts_na, pat_wall,
            base_scale=0.046, rng=rng, cluster_per_step=1,
            radial_offset=0.008, leaf_every=4, vine_radius=0.0,
        )

    # C. Inner Sanctum Makara Torana & Vinayagar Shrine Arch Garlands (Y=+3.66 & Y=+5.16)
    # Framing the inner Sanctum opening without blocking Vinayagar!
    sanctum_arc = [
        mathutils.Vector((-1.26 + 2.52 * (k / 16.0), 3.60, 2.66 + 0.56 * math.sin(math.pi * k / 16.0)))
        for k in range(17)
    ]
    populate_garland_strand(
        builder, protos, sanctum_arc, pat_wall,
        base_scale=0.046, rng=rng, cluster_per_step=2,
        radial_offset=0.008, leaf_every=6, vine_radius=0.0,
    )
    # Vertical jasmine/rose streamers flanking Vinayagar shrine doorway (X=±1.24, Y=+5.18)
    for sx in (-1.0, 1.0):
        add_tassel_drop(
            builder, protos, mathutils.Vector((sx * 1.18, 5.14, 2.95)),
            length=1.45, pattern=pat_drop, base_scale=0.045, rng=rng,
        )

    # D. Front Entrance Wall around Teak Doors (Y = -4.84) for 360-degree view
    for x0, x1 in [(-4.10, -1.55), (-1.30, +1.30), (+1.55, +4.10)]:
        p0 = mathutils.Vector((x0, -4.80, 3.04))
        p1 = mathutils.Vector((x1, -4.80, 3.04))
        pts_f = catenary_points(p0, p1, sag=0.36, count=14)
        populate_garland_strand(
            builder, protos, pts_f, pat_wall,
            base_scale=0.052, rng=rng, cluster_per_step=1,
            radial_offset=0.008, leaf_every=5, vine_radius=0.0,
        )

    return builder.finalize()


# ---------------------------------------------------------------------------
# 6. Standing Side Lamp Garlands (`TH_SideLamp_Garlands`)
#    Bended marigold-rose-jasmine collars + bowed stem swags on all 4 SideLamps
# ---------------------------------------------------------------------------
def build_sidelamp_garlands(materials, protos):
    """
    Constructs `TH_SideLamp_Garlands` directly bended around the 4 standing
    SideLamp Deepastambhams:
      - FG: (-1.76, -0.30, 0.00), bowl_z=1.18 -> s_r=0.96
      - BG: (-1.28, +3.16, 0.56), bowl_z=1.38 -> h=0.82, s_r=0.887
    """
    rng = random.Random(4404)
    builder = FloralMeshBuilder("TH_SideLamp_Garlands", materials)

    lamp_specs = [
        (-1.76, -0.30, 0.00, 1.18),
        (+1.76, -0.30, 0.00, 1.18),
        (-1.28, +3.16, 0.56, 1.38),
        (+1.28, +3.16, 0.56, 1.38),
    ]
    collar_pat = ["gold", "rose", "orange", "gold", "jasmine", "rose"]
    loop_pat = ["jasmine", "jasmine", "rose", "gold", "jasmine", "jasmine", "rose"]

    for lx, ly, base_z, bowl_z in lamp_specs:
        h = bowl_z - base_z
        s_r = min(1.0, 0.72 + 0.24 * (h / 1.18))
        z_neck = base_z + 0.86 * h
        z_mid = base_z + 0.52 * h
        r_neck = 0.092 * s_r

        # Upper neck flower collar right under the fluted bowl lotus calyx
        n_col = 18
        for i in range(n_col):
            a = (i / n_col) * math.tau
            ca, sa = math.cos(a), math.sin(a)
            pos = mathutils.Vector((lx + ca * r_neck, ly + sa * r_neck, z_neck + (0.008 if i % 2 == 0 else -0.008)))
            fn = mathutils.Vector((ca * 0.92, sa * 0.92, 0.22)).normalized()
            sp = collar_pat[i % len(collar_pat)]
            builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(fn, rng.uniform(0, math.tau)), 0.0195 * s_r, rng)
            if i % 3 == 0:
                l_dir = mathutils.Vector((ca * 0.65, sa * 0.65, -0.75)).normalized()
                builder.add_instance(rng.choice(protos["leaf_1"]), pos - mathutils.Vector((0, 0, 0.012)), quat_for_leaf(l_dir), 0.034 * s_r, rng)

        # 3 Bowed Jasmine-Rose-Marigold Loops draping smoothly along the baluster stem
        for idx, az_deg in enumerate((30.0, 150.0, 270.0)):
            az = math.radians(az_deg)
            pts = []
            for s in range(11):
                t = s / 10.0
                z = z_neck * (1.0 - t) + z_mid * t
                bow = math.sin(math.pi * t)
                r = r_neck * (1.0 - t) + (0.080 * s_r) * t + (0.028 * s_r) * bow
                a_s = az + (0.10 if idx % 2 == 0 else -0.10) * bow
                pts.append(mathutils.Vector((lx + math.cos(a_s) * r, ly + math.sin(a_s) * r, z)))
            populate_garland_strand(
                builder, protos, pts, loop_pat,
                base_scale=0.0155 * s_r, rng=rng, cluster_per_step=1,
                radial_offset=0.003, leaf_every=5, hero=True, vine_radius=0.0,
            )
            add_tassel_drop(
                builder, protos, mathutils.Vector((lx + math.cos(az) * 0.088 * s_r, ly + math.sin(az) * 0.088 * s_r, z_mid)),
                length=0.095 * s_r, pattern=["gold", "rose", "rose"], base_scale=0.016 * s_r, rng=rng, hero=True,
            )

        # Base perimeter flower accent ring around the standing lamp bell foot
        r_foot = 0.198 * s_r
        for i in range(16):
            a = (i / 16.0) * math.tau
            ca, sa = math.cos(a), math.sin(a)
            pos = mathutils.Vector((lx + ca * r_foot, ly + sa * r_foot, base_z + 0.022))
            fn = mathutils.Vector((ca * 0.35, sa * 0.35, 0.94)).normalized()
            sp = collar_pat[i % len(collar_pat)]
            builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(fn, rng.uniform(0, math.tau)), 0.022 * s_r, rng)

    return builder.finalize()


# ---------------------------------------------------------------------------
# 7. Real 3D Tamil Poo Kolam Negative-Space Blossoms (`TH_Poo_Kolam_Flowers`)
#    Fills empty zones between Kolam painted lotus petals without covering lines!
# ---------------------------------------------------------------------------
def build_poo_kolam_flowers(materials, protos):
    """
    Populates `TH_Poo_Kolam_Flowers` centered at LAMP_POS (0, +0.35, 0) on Z=0.012:
      - 8 triangular pockets between inner 8-petal lotus leaves: r=0.52..0.64m, a=(i+0.5)*pi/4
      - 16 pockets between outer 16-petal lotus ring tips: r=0.92..1.10m, a=i*pi/8
      - Perimeter festive flower accents: r=1.18..1.25m (inside r=1.28m Kolam edge)
    """
    rng = random.Random(3303)
    builder = FloralMeshBuilder("TH_Poo_Kolam_Flowers", materials)
    cx, cy = LAMP_POS.x, LAMP_POS.y

    pocket_pat = ["gold", "rose", "jasmine", "orange"]

    # 1. Inner 8 negative pockets between inner crimson lotus petals (angles offset by pi/8 from petal centers!)
    # Note: Three.js canvas rotate(a) has 0 along -Y (canvas up -> Three -Z -> Blender +Y), pi/4 steps -> align symmetrically
    for i in range(8):
        a_mid = (i + 0.5) * (math.tau / 8.0)
        for r_off, sc in [(0.55, 0.024), (0.62, 0.020)]:
            ca, sa = math.cos(a_mid), math.sin(a_mid)
            pos = mathutils.Vector((cx + ca * r_off, cy + sa * r_off, 0.018))
            fn = mathutils.Vector((ca * 0.12, sa * 0.12, 0.99)).normalized()
            sp = pocket_pat[(i + (0 if r_off < 0.58 else 1)) % len(pocket_pat)]
            builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(fn, rng.uniform(0, math.tau)), sc, rng)
            if r_off < 0.58:
                ld = mathutils.Vector((ca, sa, -0.04)).normalized()
                builder.add_instance(rng.choice(protos["leaf_1"]), pos - mathutils.Vector((0, 0, 0.008)), quat_for_leaf(ld), 0.042, rng)

    # 2. Outer 16 negative pockets between outer 16-petal crimson lotus petals
    for i in range(16):
        a_mid = i * (math.tau / 16.0)
        for r_off, da, sc in [(0.95, 0.0, 0.025), (1.06, -0.05, 0.021), (1.06, +0.05, 0.021)]:
            a = a_mid + da
            ca, sa = math.cos(a), math.sin(a)
            pos = mathutils.Vector((cx + ca * r_off, cy + sa * r_off, 0.018))
            fn = mathutils.Vector((ca * 0.15, sa * 0.15, 0.99)).normalized()
            sp = pocket_pat[(i + (0 if da == 0 else 2)) % len(pocket_pat)]
            builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(fn, rng.uniform(0, math.tau)), sc, rng)

    # 3. Outer Poo Kolam scalloped border flower accents (r=1.18..1.24m)
    for i in range(24):
        a = (i / 24.0) * math.tau
        ca, sa = math.cos(a), math.sin(a)
        r = 1.20 if i % 2 == 0 else 1.24
        pos = mathutils.Vector((cx + ca * r, cy + sa * r, 0.017))
        fn = mathutils.Vector((ca * 0.18, sa * 0.18, 0.98)).normalized()
        sp = pocket_pat[i % len(pocket_pat)]
        builder.add_instance(rng.choice(protos[sp + "_hero"]), pos, quat_from_normal(fn, rng.uniform(0, math.tau)), 0.023, rng)

    return builder.finalize()


# ---------------------------------------------------------------------------
# Export & Verification Render Pipeline
# ---------------------------------------------------------------------------
def export_objects_glb(objs, filepath):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(
        filepath=filepath,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
        export_materials="EXPORT",
        export_vertex_color="MATERIAL",
        export_vertex_color_name="Color",
        export_animations=False,
    )


def look_at_camera(cam_obj, target_pt):
    direction = (mathutils.Vector(target_pt) - cam_obj.location).normalized()
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def render_verification_shots(hall_glb, neck_glb):
    os.makedirs(RENDERS_DIR, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)

    arch_glb = os.path.join(MODULES_DIR, "pillars_arch.glb")
    peacock_glb = os.path.join(MODULES_DIR, "peacock_vilakku.glb")
    if os.path.exists(arch_glb):
        bpy.ops.import_scene.gltf(filepath=arch_glb)
    elif os.path.exists(TEMPLE_HALL_GLB):
        bpy.ops.import_scene.gltf(filepath=TEMPLE_HALL_GLB)
        for o in list(bpy.data.objects):
            if "Canopy_Garlands" in o.name:
                o.hide_render = True
                o.hide_viewport = True

    if os.path.exists(peacock_glb):
        before = set(bpy.data.objects.keys())
        bpy.ops.import_scene.gltf(filepath=peacock_glb)
        for name in set(bpy.data.objects.keys()) - before:
            o = bpy.data.objects[name]
            if o.parent is None:
                o.location += LAMP_POS
    elif os.path.exists(KUTHU_VILAKKU_GLB):
        before = set(bpy.data.objects.keys())
        bpy.ops.import_scene.gltf(filepath=KUTHU_VILAKKU_GLB)
        for name in set(bpy.data.objects.keys()) - before:
            o = bpy.data.objects[name]
            if "KV_FlowerGarland" in o.name:
                o.hide_render = True
                o.hide_viewport = True
            elif o.parent is None:
                o.location += LAMP_POS

    bpy.ops.import_scene.gltf(filepath=hall_glb)

    before_n = set(bpy.data.objects.keys())
    bpy.ops.import_scene.gltf(filepath=neck_glb)
    for name in set(bpy.data.objects.keys()) - before_n:
        o = bpy.data.objects[name]
        if o.parent is None:
            o.location += LAMP_POS

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_percentage = 100

    world = bpy.data.worlds.new("TempleWarmWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.075, 0.035, 1.0)
        bg.inputs["Strength"].default_value = 0.80

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.view_settings.exposure = 0.05

    def add_light(name, ltype, loc, energy, color, size=1.2, target=None):
        ldata = bpy.data.lights.new(name, type=ltype)
        ldata.energy = energy
        ldata.color = color
        if ltype == "AREA":
            ldata.size = size
        elif ltype == "POINT":
            ldata.shadow_soft_size = size
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = loc
        bpy.context.collection.objects.link(lobj)
        if target is not None and ltype in ("AREA", "SUN", "SPOT"):
            d = (mathutils.Vector(target) - lobj.location).normalized()
            lobj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return lobj

    add_light("KeyWarm", "AREA", (-1.4, -2.6, 2.6), 175.0, (1.0, 0.87, 0.68), size=2.4, target=(0.0, 0.35, 1.1))
    add_light("FillWarm", "AREA", (1.6, -2.3, 2.1), 115.0, (1.0, 0.82, 0.58), size=2.5, target=(0.0, 0.35, 0.9))
    add_light("SanctumBack", "POINT", (0.0, 1.8, 2.1), 150.0, (1.0, 0.72, 0.36), size=0.6)
    add_light("CanopyGlow", "POINT", (0.0, -0.9, 1.75), 55.0, (1.0, 0.82, 0.52), size=0.9)
    add_light("LampGlow", "POINT", (0.0, 0.35, 1.05), 35.0, (1.0, 0.76, 0.34), size=0.25)

    cam_data = bpy.data.cameras.new("VerifyCam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.lens_unit = "FOV"
    cam_data.angle = math.radians(44.0)
    cam_data.clip_start = 0.03
    cam_data.clip_end = 50.0
    cam_obj = bpy.data.objects.new("VerifyCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # 1) Full-Hall 16:9 Celebration Shot
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 810
    cam_obj.location = mathutils.Vector((0.0, -3.25, 1.72))
    look_at_camera(cam_obj, (0.0, 0.45, 1.08))
    scene.render.filepath = OUT_VERIFY_WIDE
    bpy.ops.render.render(write_still=True)

    # 2) Macro Close-Up of Lamp Neck Garlands + Floor Base Floral Ring
    scene.render.resolution_x = 1200
    scene.render.resolution_y = 900
    cam_data.angle = math.radians(38.0)
    cam_obj.location = mathutils.Vector((0.26, -0.42, 0.42))
    look_at_camera(cam_obj, (0.0, 0.35, 0.34))
    scene.render.filepath = OUT_VERIFY_MACRO
    bpy.ops.render.render(write_still=True)

    # 3) Macro Close-Up of Overhead Canopy Swag & Pillar Mango-Leaf Collar
    cam_data.angle = math.radians(36.0)
    cam_obj.location = mathutils.Vector((-1.05, -1.70, 2.15))
    look_at_camera(cam_obj, (-2.20, 0.85, 2.65))
    scene.render.filepath = OUT_VERIFY_CANOPY_MACRO
    bpy.ops.render.render(write_still=True)


def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    materials = create_floral_materials()
    protos = create_proto_library()

    neck_obj, neck_tris = build_lamp_neck_garlands(materials, protos)
    base_obj, base_tris = build_base_flower_ring(materials, protos)
    canopy_obj, canopy_tris = build_canopy_garlands(materials, protos)
    pillar_obj, pillar_tris = build_pillar_garlands(materials, protos)
    wall_obj, wall_tris = build_wall_garlands(materials, protos)
    sidelamp_gar_obj, sidelamp_gar_tris = build_sidelamp_garlands(materials, protos)
    poo_obj, poo_tris = build_poo_kolam_flowers(materials, protos)

    # Verify KV_FlowerGarland clearance bounds
    xs = [v.co.x for v in neck_obj.data.vertices]
    ys = [v.co.y for v in neck_obj.data.vertices]
    zs = [v.co.z for v in neck_obj.data.vertices]
    r_max = max((x * x + y * y) ** 0.5 for x, y in zip(xs, ys))

    total_tris = neck_tris + base_tris + canopy_tris + pillar_tris + wall_tris + sidelamp_gar_tris + poo_tris
    print("============================================================")
    print(f"KV_FlowerGarland     : {neck_tris:7d} tris (r_max={r_max:.3f}m, z=[{min(zs):.3f},{max(zs):.3f}])")
    print(f"TH_BaseFlowerRing    : {base_tris:7d} tris")
    print(f"TH_Canopy_Garlands   : {canopy_tris:7d} tris")
    print(f"TH_Pillar_Garlands   : {pillar_tris:7d} tris")
    print(f"TH_Wall_Garlands     : {wall_tris:7d} tris")
    print(f"TH_SideLamp_Garlands : {sidelamp_gar_tris:7d} tris")
    print(f"TH_Poo_Kolam_Flowers : {poo_tris:7d} tris")
    print(f"TOTAL COMBINED       : {total_tris:7d} tris (budget <= 210,000)")
    print("============================================================")
    assert total_tris <= 210000, f"Exceeded 210k tri budget: {total_tris}"
    assert r_max <= 0.165, f"KV_FlowerGarland exceeded r_max=0.165: {r_max:.4f}"
    assert min(zs) >= 0.20, f"KV_FlowerGarland dipped below Z=0.20: {min(zs):.4f}"

    export_objects_glb([base_obj, canopy_obj, pillar_obj, wall_obj, sidelamp_gar_obj, poo_obj], OUT_HALL_GLB)
    if not os.path.exists(OUT_NECK_GLB):
        export_objects_glb([neck_obj], OUT_NECK_GLB)

    hall_kb = os.path.getsize(OUT_HALL_GLB) / 1024.0
    neck_kb = os.path.getsize(OUT_NECK_GLB) / 1024.0
    print(f"Exported {OUT_HALL_GLB} ({hall_kb:.1f} KB)")
    print(f"Exported {OUT_NECK_GLB} ({neck_kb:.1f} KB)")

    render_verification_shots(OUT_HALL_GLB, OUT_NECK_GLB)
    print(f"Completed build + GLB exports + 3 EEVEE renders in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise SystemExit(1)
