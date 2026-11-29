"""
Build 4 Gleaming Hammered Brass Kalash Urns with Arching Tropical Foliage
and Multi-Petal Ceremonial Blossoms for the Kuthu Vilakku Inaugural Scene.

Outputs:
  - d:/VILAKU INAUGRAL ANIMATION/blender/modules/urns_plants.glb
  - d:/VILAKU INAUGRAL ANIMATION/blender/renders/verify_urns.png
  - d:/VILAKU INAUGRAL ANIMATION/blender/renders/verify_urns_wide.png

Blender 5.3 Z-up world coordinates:
  - 2 Large Foreground Showcase Urns: (-2.08, -0.58, 0.0) & (+2.08, -0.58, 0.0)
    Pot height ~0.40m, rim radius ~0.22m, foliage + blossoms up to Z ~0.96m, spread ~0.42m.
  - 2 Midground Urns flanking steps: (-1.48, +1.48, 0.0) & (+1.48, +1.48, 0.0)
    Scale 0.75x (~0.72m tall).
"""

import json
import math
import os
import random
import struct
import numpy as np
import bpy
import bmesh
from mathutils import Vector


ROOT_DIR = r"d:\VILAKU INAUGRAL ANIMATION"
GLB_OUT = os.path.join(ROOT_DIR, "blender", "modules", "urns_plants.glb")
RENDER_HERO_OUT = os.path.join(ROOT_DIR, "blender", "renders", "verify_urns.png")
RENDER_WIDE_OUT = os.path.join(ROOT_DIR, "blender", "renders", "verify_urns_wide.png")


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------------------------------------------------------------------------
# Procedural NumPy PBR Texture Generators (Packed into Blender Images)
# ---------------------------------------------------------------------------

def make_image(name, rgba_array, colorspace="sRGB"):
    """Create a packed Blender Image from a (H, W, 4) float32 array in [0, 1]."""
    h, w, _ = rgba_array.shape
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    clipped = np.clip(rgba_array, 0.0, 1.0).astype(np.float32)
    img.pixels.foreach_set(clipped.ravel())
    img.pack()
    return img


def height_to_normal(height, strength=2.2):
    """Compute tileable tangent-space normal map (H, W, 4) from 2D heightfield."""
    dx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    dy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    nx *= inv_len
    ny *= inv_len
    nz *= inv_len
    out = np.empty((height.shape[0], height.shape[1], 4), dtype=np.float32)
    out[..., 0] = nx * 0.5 + 0.5
    out[..., 1] = ny * 0.5 + 0.5
    out[..., 2] = nz * 0.5 + 0.5
    out[..., 3] = 1.0
    return out


def generate_brass_textures(size=512):
    """Generate hammered + lathe-turned 24k brass Albedo, ORM, and Normal maps."""
    rng = np.random.default_rng(101)
    y = np.linspace(0.0, 1.0, size, endpoint=False)[:, None]
    x = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]

    num_pts = 280
    pts_x = rng.random(num_pts)
    pts_y = rng.random(num_pts)
    min_d2 = np.full((size, size), 10.0, dtype=np.float32)
    for i in range(num_pts):
        dx = np.abs(x - pts_x[i])
        dx = np.minimum(dx, 1.0 - dx)
        dy = np.abs(y - pts_y[i])
        dy = np.minimum(dy, 1.0 - dy)
        d2 = dx * dx + dy * dy
        min_d2 = np.minimum(min_d2, d2)

    dimple_r = np.sqrt(min_d2)
    hammer = np.clip(dimple_r / 0.046, 0.0, 1.0)
    hammer_bump = (hammer ** 1.5) * 0.58

    lathe_wave = (
        0.5 * np.sin(2.0 * np.pi * y * 150.0 + 0.5 * np.sin(2.0 * np.pi * x * 3.0))
        + 0.3 * np.sin(2.0 * np.pi * y * 320.0)
        + 0.2 * np.sin(2.0 * np.pi * y * 68.0)
    )
    lathe_noise = rng.normal(0.0, 0.07, (size, 1)).astype(np.float32)
    lathe = 0.5 + 0.22 * lathe_wave + lathe_noise
    height = 0.65 * hammer_bump + 0.35 * lathe

    groove_band = (
        np.exp(-((y - 0.14) / 0.024) ** 2) * 0.48
        + np.exp(-((y - 0.57) / 0.015) ** 2) * 0.55
        + np.exp(-((y - 0.66) / 0.015) ** 2) * 0.55
        + np.exp(-((y - 0.75) / 0.015) ** 2) * 0.48
        + np.exp(-((y - 0.04) / 0.028) ** 2) * 0.38
    )
    patina = np.clip(groove_band + (1.0 - hammer) * 0.24, 0.0, 1.0)

    albedo = np.empty((size, size, 4), dtype=np.float32)
    albedo[..., 0] = 0.96 - 0.24 * patina + 0.03 * (lathe - 0.5)
    albedo[..., 1] = 0.75 - 0.30 * patina + 0.03 * (lathe - 0.5)
    albedo[..., 2] = 0.22 - 0.14 * patina + 0.02 * (lathe - 0.5)
    albedo[..., 3] = 1.0

    orm = np.empty((size, size, 4), dtype=np.float32)
    orm[..., 0] = np.clip(0.96 - 0.26 * patina, 0.55, 1.0)
    orm[..., 1] = np.clip(0.17 + 0.14 * patina + 0.04 * (1.0 - lathe), 0.15, 0.36)
    orm[..., 2] = np.clip(0.95 - 0.04 * patina, 0.88, 0.97)
    orm[..., 3] = 1.0

    normal = height_to_normal(height, strength=2.8)
    return (
        make_image("tex_brass_albedo", albedo, "sRGB"),
        make_image("tex_brass_orm", orm, "Non-Color"),
        make_image("tex_brass_normal", normal, "Non-Color"),
    )


def generate_leaf_textures(size=512):
    """
    Generate botanical tropical leaf textures (3 lush deep-to-emerald green shades).
    UV convention: U=0.5 is central midrib, V=0 is stem base, V=1 is leaf tip.
    """
    y = np.linspace(0.0, 1.0, size, endpoint=False)[:, None]
    x = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]

    u_dist = np.abs(x - 0.5) * 2.0

    midrib_width = 0.050 * (1.0 - 0.78 * y) + 0.008
    midrib_mask = np.exp(-(u_dist / midrib_width) ** 2.4)

    vein_coord = y - 0.22 * (u_dist ** 1.25)
    vein_freq = 16.0
    vein_phase = np.abs(np.sin(np.pi * vein_coord * vein_freq))
    vein_sharp = np.exp(-((1.0 - vein_phase) / 0.14) ** 2)
    vein_env = np.clip((u_dist - 0.03) / 0.12, 0.0, 1.0) * (1.0 - 0.35 * (u_dist ** 2))
    lat_veins = vein_sharp * vein_env

    intervein = 0.5 + 0.5 * np.cos(2.0 * np.pi * vein_coord * vein_freq)
    mottle = 0.04 * np.sin(2.0 * np.pi * x * 7.0 + 2.0 * np.pi * y * 5.0) + 0.03 * np.cos(2.0 * np.pi * x * 13.0 - y * 9.0)

    height = 0.45 * midrib_mask + 0.14 * lat_veins + 0.07 * intervein * vein_env
    normal = height_to_normal(height, strength=2.6)

    # Rich satin botanical cuticle roughness (0.44..0.60) so leaves keep rich green at grazing angles
    rough = np.empty((size, size, 4), dtype=np.float32)
    r_val = np.clip(0.50 + 0.08 * midrib_mask - 0.03 * intervein + 0.03 * u_dist, 0.44, 0.62)
    rough[..., 0] = r_val
    rough[..., 1] = r_val
    rough[..., 2] = r_val
    rough[..., 3] = 1.0

    def build_leaf_albedo(base_rgb, tip_rgb, midrib_rgb, vein_tint):
        alb = np.empty((size, size, 4), dtype=np.float32)
        t_tip = np.clip(0.15 + 0.72 * (y ** 0.85) + 0.14 * u_dist, 0.0, 1.0)
        for c in range(3):
            col = base_rgb[c] * (1.0 - t_tip) + tip_rgb[c] * t_tip
            col = col * (0.94 + 0.07 * (1.0 - intervein) + mottle * 0.75)
            # Subtle organic chlorophyll veins (soft 14% blend instead of artificial bright stripes)
            col = col * (1.0 - 0.14 * lat_veins) + vein_tint[c] * (0.14 * lat_veins)
            col = col * (1.0 - 0.55 * midrib_mask) + midrib_rgb[c] * (0.55 * midrib_mask)
            alb[..., c] = col
        alb[..., 3] = 1.0
        return alb

    alb_deep = build_leaf_albedo(
        base_rgb=(0.018, 0.105, 0.015),
        tip_rgb=(0.055, 0.225, 0.028),
        midrib_rgb=(0.115, 0.285, 0.045),
        vein_tint=(0.085, 0.255, 0.036),
    )
    alb_mid = build_leaf_albedo(
        base_rgb=(0.028, 0.145, 0.020),
        tip_rgb=(0.085, 0.300, 0.038),
        midrib_rgb=(0.155, 0.345, 0.055),
        vein_tint=(0.115, 0.320, 0.045),
    )
    alb_sun = build_leaf_albedo(
        base_rgb=(0.042, 0.185, 0.024),
        tip_rgb=(0.125, 0.375, 0.048),
        midrib_rgb=(0.205, 0.415, 0.072),
        vein_tint=(0.155, 0.385, 0.058),
    )

    return (
        make_image("tex_leaf_deep", alb_deep, "sRGB"),
        make_image("tex_leaf_mid", alb_mid, "sRGB"),
        make_image("tex_leaf_sun", alb_sun, "sRGB"),
        make_image("tex_leaf_rough", rough, "Non-Color"),
        make_image("tex_leaf_normal", normal, "Non-Color"),
    )


def generate_petal_textures(size=128):
    """Generate rich physically plausible jewel-toned petal maps (never blown-out pastel)."""
    y = np.linspace(0.0, 1.0, size, endpoint=False)[:, None]
    x = np.linspace(0.0, 1.0, size, endpoint=False)[None, :]

    u_center = np.abs(x - 0.5) * 2.0
    angle_fan = (x - 0.5) / (0.25 + 0.85 * y)
    striation = 0.5 + 0.5 * np.sin(2.0 * np.pi * angle_fan * 14.0)
    micro_velvet = 0.03 * np.sin(2.0 * np.pi * x * 19.0 + y * 9.0)
    normal = height_to_normal(0.18 * striation + 0.08 * y, strength=1.5)

    def make_petal_img(name, throat_rgb, mid_rgb, tip_rgb):
        alb = np.empty((size, size, 4), dtype=np.float32)
        w1 = np.clip(y * 1.9, 0.0, 1.0)
        w2 = np.clip((y - 0.45) / 0.55, 0.0, 1.0)
        for c in range(3):
            col = throat_rgb[c] * (1.0 - w1) + mid_rgb[c] * w1
            col = col * (1.0 - w2) + tip_rgb[c] * w2
            col = col * (0.90 + 0.12 * striation + 0.04 * u_center * y + micro_velvet)
            alb[..., c] = col
        alb[..., 3] = 1.0
        return make_image(name, alb, "sRGB")

    img_nrm = make_image("tex_petal_normal", normal, "Non-Color")
    imgs = {
        # Sunny luminous marigold yellow (R:G ~1.15 linear), fiery saffron orange, deep ruby & magenta
        "marigold_yellow":  make_petal_img("tex_petal_yellow",  (0.54, 0.28, 0.00), (0.94, 0.68, 0.00), (1.00, 0.84, 0.00)),
        "marigold_orange":  make_petal_img("tex_petal_orange",  (0.40, 0.06, 0.00), (0.86, 0.24, 0.00), (0.98, 0.42, 0.01)),
        "rose_crimson":     make_petal_img("tex_petal_crimson", (0.12, 0.00, 0.004), (0.50, 0.005, 0.015), (0.72, 0.018, 0.035)),
        "hibiscus_magenta": make_petal_img("tex_petal_magenta", (0.18, 0.003, 0.03), (0.62, 0.012, 0.12), (0.80, 0.035, 0.20)),
        "coral_flame":      make_petal_img("tex_petal_coral",   (0.28, 0.02, 0.004), (0.74, 0.09, 0.015), (0.90, 0.18, 0.035)),
        "jasmine_white":    make_petal_img("tex_petal_white",   (0.84, 0.68, 0.12), (0.92, 0.90, 0.82), (0.98, 0.97, 0.92)),
    }
    return imgs, img_nrm


# ---------------------------------------------------------------------------
# Material Creation Helpers (glTF 2.0 Clean Principled BSDF)
# ---------------------------------------------------------------------------

def create_materials():
    """Create all PBR materials with packed textures."""
    mats = {}

    # 1. Brass Material
    img_brass_alb, img_brass_orm, img_brass_nrm = generate_brass_textures(512)
    m_brass = bpy.data.materials.new("Mat_Kalash_Brass")
    m_brass.use_backface_culling = True
    nt = m_brass.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.image = img_brass_alb
    nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    tex_orm = nt.nodes.new("ShaderNodeTexImage")
    tex_orm.image = img_brass_orm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    tex_nrm = nt.nodes.new("ShaderNodeTexImage")
    tex_nrm.image = img_brass_nrm
    nrm_node = nt.nodes.new("ShaderNodeNormalMap")
    nrm_node.inputs["Strength"].default_value = 0.52
    nt.links.new(tex_nrm.outputs["Color"], nrm_node.inputs["Color"])
    nt.links.new(nrm_node.outputs["Normal"], bsdf.inputs["Normal"])
    mats["brass"] = m_brass

    # 2. Soil Material
    m_soil = bpy.data.materials.new("Mat_Pot_Soil")
    bsdf_s = m_soil.node_tree.nodes["Principled BSDF"]
    bsdf_s.inputs["Base Color"].default_value = (0.035, 0.020, 0.012, 1.0)
    bsdf_s.inputs["Roughness"].default_value = 0.94
    mats["soil"] = m_soil

    # 3. Tropical Leaf Materials (3 deep emerald greens, double-sided, low glare)
    img_ld, img_lm, img_ls, img_lr, img_ln = generate_leaf_textures(512)
    for key, img_a in [
        ("leaf_deep", img_ld),
        ("leaf_mid", img_lm),
        ("leaf_sun", img_ls),
    ]:
        ml = bpy.data.materials.new(f"Mat_{key}")
        ml.use_backface_culling = False
        nt = ml.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.52
        bsdf.inputs["Specular IOR Level"].default_value = 0.11
        bsdf.inputs["IOR"].default_value = 1.32
        bsdf.inputs["Coat Weight"].default_value = 0.0
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        ta = nt.nodes.new("ShaderNodeTexImage")
        ta.image = img_a
        ta.extension = "EXTEND"
        nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

        tr = nt.nodes.new("ShaderNodeTexImage")
        tr.image = img_lr
        tr.extension = "EXTEND"
        nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])

        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img_ln
        tn.extension = "EXTEND"
        nn = nt.nodes.new("ShaderNodeNormalMap")
        nn.inputs["Strength"].default_value = 0.65
        nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
        nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])
        mats[key] = ml

    # 4. Flower Petal Materials (Double-sided, velvety rich saturated petals)
    petal_imgs, img_pn = generate_petal_textures(128)
    for pkey, pimg in petal_imgs.items():
        mp = bpy.data.materials.new(f"Mat_Flower_{pkey}")
        mp.use_backface_culling = False
        nt = mp.node_tree
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.inputs["Roughness"].default_value = 0.56
        bsdf.inputs["Specular IOR Level"].default_value = 0.14
        bsdf.inputs["Sheen Weight"].default_value = 0.0
        nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

        ta = nt.nodes.new("ShaderNodeTexImage")
        ta.image = pimg
        ta.extension = "EXTEND"
        nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])
        # Gentle organic petal subsurface bounce glow so blossoms stay vibrant in dim corners
        bsdf.inputs["Emission Strength"].default_value = 0.045
        nt.links.new(ta.outputs["Color"], bsdf.inputs["Emission Color"])

        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img_pn
        tn.extension = "EXTEND"
        nn = nt.nodes.new("ShaderNodeNormalMap")
        nn.inputs["Strength"].default_value = 0.32
        nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
        nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])
        mats[pkey] = mp

    # 5. Pollen / Stamen Gold Center Material
    m_stamen = bpy.data.materials.new("Mat_Flower_Stamen")
    bsdf_st = m_stamen.node_tree.nodes["Principled BSDF"]
    bsdf_st.inputs["Base Color"].default_value = (0.78, 0.34, 0.01, 1.0)
    bsdf_st.inputs["Roughness"].default_value = 0.65
    mats["stamen"] = m_stamen

    return mats


# ---------------------------------------------------------------------------
# BMesh Geometry Builders (Brass Kalash Pot, Curved Leaves, Multi-Petal Blooms)
# ---------------------------------------------------------------------------

def add_brass_kalash_pot(bm, uv_layer, mat_brass_idx, mat_soil_idx):
    """
    Build a smooth 56-segment lathe-turned fluted & horizontally ribbed brass Kalash pot.
    Height: 0.40m (Z=0.0..0.40), rolled outer rim radius: 0.22m.
    """
    profile = [
        (0.088, 0.004, 0.0),
        (0.138, 0.000, 0.0),
        (0.150, 0.006, 0.0),
        (0.152, 0.015, 0.0),
        (0.140, 0.024, 0.0),
        (0.128, 0.030, 0.0),
        (0.135, 0.037, 0.0),
        (0.115, 0.045, 0.0),
        (0.098, 0.054, 0.0),
        (0.104, 0.060, 0.0),
        (0.122, 0.067, 0.0),
        (0.118, 0.074, 0.0),
        (0.106, 0.079, 0.0),
        (0.124, 0.095, 0.0012),
        (0.150, 0.122, 0.0022),
        (0.174, 0.152, 0.0024),
        (0.188, 0.182, 0.0020),
        (0.191, 0.208, 0.0012),
        (0.183, 0.226, 0.0004),
        (0.171, 0.233, 0.0),
        (0.185, 0.240, 0.0),
        (0.170, 0.247, 0.0),
        (0.163, 0.258, 0.0),
        (0.178, 0.266, 0.0),
        (0.163, 0.274, 0.0),
        (0.157, 0.288, 0.0),
        (0.171, 0.296, 0.0),
        (0.158, 0.304, 0.0),
        (0.164, 0.328, 0.0),
        (0.184, 0.354, 0.0),
        (0.208, 0.376, 0.0),
        (0.222, 0.388, 0.0),
        (0.220, 0.398, 0.0),
        (0.207, 0.402, 0.0),
        (0.194, 0.392, 0.0),
        (0.182, 0.365, 0.0),
        (0.174, 0.330, 0.0),
    ]

    n_rad = 56
    n_flutes = 14
    rings = []
    for r_base, z_val, f_amp in profile:
        ring = []
        for s in range(n_rad):
            ang = (2.0 * math.pi * s) / n_rad
            r = r_base + f_amp * math.cos(n_flutes * ang)
            v = bm.verts.new((r * math.cos(ang), r * math.sin(ang), z_val))
            ring.append(v)
        rings.append((ring, z_val))

    max_z = 0.402
    for i in range(len(rings) - 1):
        r0, z0 = rings[i]
        r1, z1 = rings[i + 1]
        v0_uv = min(max(z0 / max_z, 0.0), 1.0)
        v1_uv = min(max(z1 / max_z, 0.0), 1.0)
        for s in range(n_rad):
            sn = (s + 1) % n_rad
            u0 = s / n_rad
            u1 = (s + 1) / n_rad
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_brass_idx
            f.smooth = True
            for loop, uv in zip(f.loops, [(u0, v0_uv), (u1, v0_uv), (u1, v1_uv), (u0, v1_uv)]):
                loop[uv_layer].uv = uv

    bot_center = bm.verts.new((0.0, 0.0, 0.004))
    r_bot = rings[0][0]
    for s in range(n_rad):
        sn = (s + 1) % n_rad
        f = bm.faces.new((bot_center, r_bot[sn], r_bot[s]))
        f.material_index = mat_brass_idx
        f.smooth = True

    soil_center = bm.verts.new((0.0, 0.0, 0.356))
    soil_mid, soil_outer = [], []
    for s in range(24):
        ang = (2.0 * math.pi * s) / 24
        soil_mid.append(bm.verts.new((0.105 * math.cos(ang), 0.105 * math.sin(ang), 0.350)))
        soil_outer.append(bm.verts.new((0.178 * math.cos(ang), 0.178 * math.sin(ang), 0.332)))
    for s in range(24):
        sn = (s + 1) % 24
        f1 = bm.faces.new((soil_center, soil_mid[s], soil_mid[sn]))
        f1.material_index = mat_soil_idx
        f1.smooth = True
        f2 = bm.faces.new((soil_mid[s], soil_outer[s], soil_outer[sn], soil_mid[sn]))
        f2.material_index = mat_soil_idx
        f2.smooth = True


def compute_leaf_spine(base_pos, azimuth, elev_start, droop_total, length, t_steps):
    """Integrate smooth curved leaf spine points and tangents."""
    rad_dir = Vector((math.cos(azimuth), math.sin(azimuth), 0.0))
    up_dir = Vector((0.0, 0.0, 1.0))

    spine_pts = [Vector(base_pos)]
    spine_tangents = []
    cur_pos = Vector(base_pos)
    for idx in range(len(t_steps)):
        t = t_steps[idx]
        ang = elev_start - droop_total * (t ** 1.15)
        tangent = (rad_dir * math.cos(ang) + up_dir * math.sin(ang)).normalized()
        spine_tangents.append(tangent)
        if idx < len(t_steps) - 1:
            ds = length * (t_steps[idx + 1] - t)
            t_mid = 0.5 * (t + t_steps[idx + 1])
            ang_mid = elev_start - droop_total * (t_mid ** 1.15)
            dir_mid = (rad_dir * math.cos(ang_mid) + up_dir * math.sin(ang_mid)).normalized()
            cur_pos = cur_pos + dir_mid * ds
            spine_pts.append(cur_pos.copy())
    return spine_pts, spine_tangents


def add_curved_leaf(
    bm,
    uv_layer,
    mat_idx,
    base_pos,
    azimuth,
    elev_start,
    droop_total,
    length,
    max_width,
    roll_twist=0.0,
    wave_amp=0.003,
    wave_phase=0.0,
    placed_flowers=None,
):
    """
    Create a curved, V-midrib-folded, broad tropical leaf blade in BMesh.
    Deflects cleanly around placed_flowers so leaves cradle blossoms naturally.
    """
    t_steps = [0.0, 0.13, 0.28, 0.44, 0.61, 0.77, 0.90, 1.0]
    u_fracs = [-1.0, -0.5, 0.0, 0.5, 1.0]

    best_az = azimuth
    if placed_flowers:
        for delta in (0.0, 0.12, -0.12, 0.24, -0.24, 0.36, -0.36):
            cand_az = azimuth + delta
            cand_base = (
                math.hypot(base_pos[0], base_pos[1]) * math.cos(cand_az),
                math.hypot(base_pos[0], base_pos[1]) * math.sin(cand_az),
                base_pos[2],
            )
            pts, _ = compute_leaf_spine(cand_base, cand_az, elev_start, droop_total, length, t_steps)
            collision = False
            for p in pts[2:]:
                for fc, fr in placed_flowers:
                    if (p - fc).length < fr * 0.90:
                        collision = True
                        break
                if collision:
                    break
            if not collision:
                best_az = cand_az
                base_pos = cand_base
                break

    side_dir = Vector((-math.sin(best_az), math.cos(best_az), 0.0))
    spine_pts, spine_tangents = compute_leaf_spine(
        base_pos, best_az, elev_start, droop_total, length, t_steps
    )

    rows = []
    for idx, t in enumerate(t_steps[:-1]):
        p = spine_pts[idx]
        tang = spine_tangents[idx]
        blade_n = side_dir.cross(tang).normalized()
        roll = roll_twist * t
        loc_side = (side_dir * math.cos(roll) + blade_n * math.sin(roll)).normalized()
        loc_up = (blade_n * math.cos(roll) - side_dir * math.sin(roll)).normalized()

        # Broad lush tropical blade envelope
        w_half = 0.5 * max_width * (0.16 + 0.84 * (math.sin(math.pi * (t ** 0.64)) ** 0.58))
        row_verts = []
        for uf in u_fracs:
            abs_u = abs(uf)
            midrib_dip = -0.0045 * (1.0 - 0.55 * t) if abs_u < 0.1 else 0.0
            cup_lift = (0.0085 * abs_u - 0.0028 * (abs_u ** 2)) * (1.0 - 0.35 * t)
            edge_wave = wave_amp * math.sin(3.0 * math.pi * t + wave_phase + uf * 1.1) * abs_u
            offset = loc_side * (uf * w_half) + loc_up * (midrib_dip + cup_lift + edge_wave)
            row_verts.append(bm.verts.new(p + offset))
        rows.append((row_verts, t))

    tip_vert = bm.verts.new(spine_pts[-1])

    for r_i in range(len(rows) - 1):
        v_row0, t0 = rows[r_i]
        v_row1, t1 = rows[r_i + 1]
        for c_i in range(len(u_fracs) - 1):
            u0 = (u_fracs[c_i] + 1.0) * 0.5
            u1 = (u_fracs[c_i + 1] + 1.0) * 0.5
            f = bm.faces.new((v_row0[c_i], v_row0[c_i + 1], v_row1[c_i + 1], v_row1[c_i]))
            f.material_index = mat_idx
            f.smooth = True
            for loop, uv in zip(f.loops, [(u0, t0), (u1, t0), (u1, t1), (u0, t1)]):
                loop[uv_layer].uv = uv

    last_row, t_last = rows[-1]
    for c_i in range(len(u_fracs) - 1):
        u0 = (u_fracs[c_i] + 1.0) * 0.5
        u1 = (u_fracs[c_i + 1] + 1.0) * 0.5
        f = bm.faces.new((last_row[c_i], last_row[c_i + 1], tip_vert))
        f.material_index = mat_idx
        f.smooth = True
        for loop, uv in zip(f.loops, [(u0, t_last), (u1, t_last), (0.5, 1.0)]):
            loop[uv_layer].uv = uv


def make_flower_frame(axis_dir):
    tz = axis_dir.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(tz.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    tx = ref.cross(tz).normalized()
    ty = tz.cross(tx).normalized()
    return tx, ty, tz


def add_rounded_petal(
    bm,
    uv_layer,
    mat_idx,
    origin,
    p_out,
    p_side,
    p_up,
    length,
    width,
    tilt_rad,
    cup_depth,
    curl_tip=0.22,
    ruffle=0.0,
):
    """
    Botanical rounded/curved petal (8 tris per petal, smooth curved outer lobe).
    """
    dir_base = (p_out * math.cos(tilt_rad) + p_up * math.sin(tilt_rad)).normalized()
    nrm_base = (p_up * math.cos(tilt_rad) - p_out * math.sin(tilt_rad)).normalized()

    rows_uv = []
    r0_verts = [bm.verts.new(origin + p_side * (uf * 0.14 * width)) for uf in (-1.0, 0.0, 1.0)]
    rows_uv.append((r0_verts, [0.0, 0.0, 0.0]))

    r1_verts = []
    dir1 = (dir_base + nrm_base * 0.24).normalized()
    c1 = origin + dir1 * (0.54 * length)
    for uf in (-1.0, 0.0, 1.0):
        z_off = cup_depth * abs(uf) + ruffle * uf * 0.5
        pos = c1 + p_side * (uf * 0.52 * width) + nrm_base * z_off
        r1_verts.append(bm.verts.new(pos))
    rows_uv.append((r1_verts, [0.54, 0.58, 0.54]))

    r2_verts = []
    dir2 = (dir_base + nrm_base * (0.24 - curl_tip)).normalized()
    for uf, t_col, w_col in [(-1.0, 0.84, 0.36), (0.0, 1.00, 0.0), (1.0, 0.84, 0.36)]:
        c2 = origin + dir2 * (t_col * length)
        z_off = cup_depth * 0.55 * abs(uf) + ruffle * uf
        pos = c2 + p_side * (uf * w_col * width) + nrm_base * z_off
        r2_verts.append(bm.verts.new(pos))
    rows_uv.append((r2_verts, [0.84, 1.00, 0.84]))

    for r_i in range(len(rows_uv) - 1):
        row0, v_arr0 = rows_uv[r_i]
        row1, v_arr1 = rows_uv[r_i + 1]
        for c_i, (u0, u1) in enumerate([(0.0, 0.5), (0.5, 1.0)]):
            f = bm.faces.new((row0[c_i], row0[c_i + 1], row1[c_i + 1], row1[c_i]))
            f.material_index = mat_idx
            f.smooth = True
            uvs = [(u0, v_arr0[c_i]), (u1, v_arr0[c_i + 1]), (u1, v_arr1[c_i + 1]), (u0, v_arr1[c_i])]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv


def add_marigold_lobe(bm, uv_layer, mat_idx, origin, p_out, p_side, p_up, length, width, tilt_rad, curl_in):
    """
    Broad ruffled rounded marigold petal lobe (2 quads = 4 tris, NO sharp star point!).
    Arches upward/inward to form lush pom-pom marigold cushion spheres.
    """
    dir_base = (p_out * math.cos(tilt_rad) + p_up * math.sin(tilt_rad)).normalized()
    nrm_base = (p_up * math.cos(tilt_rad) - p_out * math.sin(tilt_rad)).normalized()

    v0 = bm.verts.new(origin - p_side * (0.16 * width))
    v1 = bm.verts.new(origin + p_side * (0.16 * width))

    dir_mid = (dir_base + nrm_base * (0.28 * curl_in)).normalized()
    cm = origin + dir_mid * (0.55 * length)
    v2 = bm.verts.new(cm - p_side * (0.48 * width) - nrm_base * (0.12 * width))
    v3 = bm.verts.new(cm + p_side * (0.48 * width) - nrm_base * (0.12 * width))

    dir_tip = (dir_base + nrm_base * (0.58 * curl_in)).normalized()
    ct = origin + dir_tip * length
    v4 = bm.verts.new(ct - p_side * (0.36 * width) - nrm_base * (0.08 * width))
    v5 = bm.verts.new(ct + p_side * (0.36 * width) - nrm_base * (0.08 * width))

    f1 = bm.faces.new((v0, v1, v3, v2))
    f1.material_index = mat_idx
    f1.smooth = True
    for loop, uv in zip(f1.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 0.55), (0.0, 0.55)]):
        loop[uv_layer].uv = uv

    f2 = bm.faces.new((v2, v3, v5, v4))
    f2.material_index = mat_idx
    f2.smooth = True
    for loop, uv in zip(f2.loops, [(0.0, 0.55), (1.0, 0.55), (1.0, 1.0), (0.0, 1.0)]):
        loop[uv_layer].uv = uv


def add_marigold_flower(bm, uv_layer, center, axis_dir, radius, mat_petal, mat_center, rng):
    """
    Fluffy rounded pom-pom Marigold/Chrysanthemum blossom (24 broad inward-curled petals, ~108 tris).
    Looks like a rich dense ruffled marigold cushion, NOT a spiky star!
    """
    tx, ty, tz = make_flower_frame(axis_dir)
    base_phase = rng.uniform(0.0, math.tau)

    # 4 dense overlapping tiers curling upward & inward into a plump golden cushion dome
    tiers = [
        # (count, tilt_rad, r_offset, z_offset, length, width, curl_in)
        (9, 0.28, 0.22 * radius, -0.02 * radius, 0.76 * radius, 0.60 * radius, 0.52),
        (7, 0.62, 0.14 * radius,  0.10 * radius, 0.64 * radius, 0.54 * radius, 0.62),
        (5, 0.96, 0.07 * radius,  0.22 * radius, 0.50 * radius, 0.46 * radius, 0.68),
        (4, 1.28, 0.015 * radius, 0.30 * radius, 0.36 * radius, 0.38 * radius, 0.72),
    ]
    for t_idx, (count, tilt, r_off, z_off, p_len, p_wid, curl) in enumerate(tiers):
        for i in range(count):
            ang = base_phase + t_idx * 0.45 + (math.tau * i) / count + rng.uniform(-0.12, 0.12)
            p_out = (tx * math.cos(ang) + ty * math.sin(ang)).normalized()
            p_side = (-tx * math.sin(ang) + ty * math.cos(ang)).normalized()
            orig = center + p_out * r_off + tz * z_off
            add_marigold_lobe(
                bm, uv_layer, mat_petal, orig, p_out, p_side, tz,
                length=p_len * rng.uniform(0.92, 1.08),
                width=p_wid * rng.uniform(0.92, 1.08),
                tilt_rad=tilt + rng.uniform(-0.08, 0.08),
                curl_in=curl,
            )

    add_center_bead(bm, center + tz * (0.34 * radius), tx, ty, tz, 0.14 * radius, mat_center)


def add_rose_hibiscus_flower(bm, uv_layer, center, axis_dir, radius, mat_petal, mat_center, is_hibiscus, rng):
    """Multi-whorl velvety crimson rose or vibrant hibiscus with rounded overlapping petals (~108 tris)."""
    tx, ty, tz = make_flower_frame(axis_dir)
    base_phase = rng.uniform(0.0, math.tau)

    for i in range(5):
        ang = base_phase + (math.tau * i) / 5.0 + rng.uniform(-0.08, 0.08)
        p_out = (tx * math.cos(ang) + ty * math.sin(ang)).normalized()
        p_side = (-tx * math.sin(ang) + ty * math.cos(ang)).normalized()
        p_up_rot = (tz + p_side * 0.14).normalized()
        orig = center + p_out * (0.10 * radius)
        add_rounded_petal(
            bm, uv_layer, mat_petal, orig, p_out, p_side, p_up_rot,
            length=0.96 * radius * rng.uniform(0.94, 1.06),
            width=0.94 * radius,
            tilt_rad=(0.24 if is_hibiscus else 0.42) + rng.uniform(-0.06, 0.06),
            cup_depth=0.16 * radius,
            curl_tip=0.28,
            ruffle=0.003 * (1 if i % 2 == 0 else -1),
        )

    for i in range(5):
        ang = base_phase + math.pi / 5.0 + (math.tau * i) / 5.0 + rng.uniform(-0.08, 0.08)
        p_out = (tx * math.cos(ang) + ty * math.sin(ang)).normalized()
        p_side = (-tx * math.sin(ang) + ty * math.cos(ang)).normalized()
        p_up_rot = (tz + p_side * 0.16).normalized()
        orig = center + p_out * (0.05 * radius) + tz * (0.08 * radius)
        add_rounded_petal(
            bm, uv_layer, mat_petal, orig, p_out, p_side, p_up_rot,
            length=0.68 * radius,
            width=0.72 * radius,
            tilt_rad=(0.52 if is_hibiscus else 0.88),
            cup_depth=0.14 * radius,
            curl_tip=0.20,
            ruffle=0.002,
        )

    if is_hibiscus:
        col_r = 0.060 * radius
        col_h = 0.50 * radius
        ring0, ring1 = [], []
        for k in range(5):
            a = (math.tau * k) / 5.0
            d = tx * math.cos(a) + ty * math.sin(a)
            ring0.append(bm.verts.new(center + d * col_r))
            ring1.append(bm.verts.new(center + tz * col_h + d * (col_r * 0.8)))
        tip = bm.verts.new(center + tz * (col_h + 0.10 * radius))
        for k in range(5):
            kn = (k + 1) % 5
            f = bm.faces.new((ring0[k], ring0[kn], ring1[kn], ring1[k]))
            f.material_index = mat_center
            f.smooth = True
            ft = bm.faces.new((ring1[k], ring1[kn], tip))
            ft.material_index = mat_center
            ft.smooth = True
    else:
        for i in range(3):
            ang = base_phase + 0.4 + (math.tau * i) / 3.0
            p_out = (tx * math.cos(ang) + ty * math.sin(ang)).normalized()
            p_side = (-tx * math.sin(ang) + ty * math.cos(ang)).normalized()
            p_up_rot = (tz + p_side * 0.22).normalized()
            orig = center + p_out * (0.02 * radius) + tz * (0.14 * radius)
            add_marigold_lobe(
                bm, uv_layer, mat_petal, orig, p_out, p_side, p_up_rot,
                length=0.42 * radius,
                width=0.46 * radius,
                tilt_rad=1.22,
                curl_in=0.65,
            )


def add_jasmine_flower(bm, uv_layer, center, axis_dir, radius, mat_petal, mat_center, rng):
    """Crisp 5-petal white jasmine/frangipani blossom (~32 tris)."""
    tx, ty, tz = make_flower_frame(axis_dir)
    base_phase = rng.uniform(0.0, math.tau)
    for i in range(5):
        ang = base_phase + (math.tau * i) / 5.0
        p_out = (tx * math.cos(ang) + ty * math.sin(ang)).normalized()
        p_side = (-tx * math.sin(ang) + ty * math.cos(ang)).normalized()
        orig = center + p_out * (0.06 * radius)
        add_marigold_lobe(
            bm, uv_layer, mat_petal, orig, p_out, p_side, tz,
            length=0.90 * radius,
            width=0.50 * radius,
            tilt_rad=0.22,
            curl_in=-0.15,
        )
    add_center_bead(bm, center + tz * (0.08 * radius), tx, ty, tz, 0.18 * radius, mat_center)


def add_center_bead(bm, center, tx, ty, tz, rad, mat_idx):
    top = bm.verts.new(center + tz * (rad * 0.8))
    bot = bm.verts.new(center - tz * (rad * 0.3))
    ring = []
    for k in range(6):
        a = (math.tau * k) / 6.0
        d = tx * math.cos(a) + ty * math.sin(a)
        ring.append(bm.verts.new(center + d * rad))
    for k in range(6):
        kn = (k + 1) % 6
        f1 = bm.faces.new((ring[k], ring[kn], top))
        f1.material_index = mat_idx
        f1.smooth = True
        f2 = bm.faces.new((ring[kn], ring[k], bot))
        f2.material_index = mat_idx
        f2.smooth = True


# ---------------------------------------------------------------------------
# Full Bouquet & Urn Assembly
# ---------------------------------------------------------------------------

def build_urn_mesh(name, seed, scale_factor, mats):
    """
    Create one complete Brass Kalash Urn + Overflowing Foliage + Multi-Petal Flowers
    as a single clean multi-material mesh object at origin (0,0,0) scaled by scale_factor.
    """
    rng = random.Random(seed)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    mat_order = [
        "brass", "soil",
        "leaf_deep", "leaf_mid", "leaf_sun",
        "marigold_yellow", "marigold_orange",
        "rose_crimson", "hibiscus_magenta", "coral_flame",
        "jasmine_white", "stamen",
    ]
    mat_idx = {k: i for i, k in enumerate(mat_order)}

    # 1. Lathe-turned Fluted & Ribbed Brass Kalash Pot
    add_brass_kalash_pot(bm, uv_layer, mat_idx["brass"], mat_idx["soil"])

    # 2. Place Rich Multi-Petal Ceremonial Blossoms FIRST (49 full blossoms!)
    placed_flowers = []

    def try_place_flower(kind, center, axis_dir, radius):
        for prev_c, prev_r in placed_flowers:
            if (center - prev_c).length < 0.76 * (radius + prev_r):
                return False
        placed_flowers.append((center, radius))
        if kind == "yellow_marigold":
            add_marigold_flower(bm, uv_layer, center, axis_dir, radius, mat_idx["marigold_yellow"], mat_idx["stamen"], rng)
        elif kind == "orange_marigold":
            add_marigold_flower(bm, uv_layer, center, axis_dir, radius, mat_idx["marigold_orange"], mat_idx["stamen"], rng)
        elif kind == "crimson_rose":
            add_rose_hibiscus_flower(bm, uv_layer, center, axis_dir, radius, mat_idx["rose_crimson"], mat_idx["stamen"], False, rng)
        elif kind == "magenta_hibiscus":
            add_rose_hibiscus_flower(bm, uv_layer, center, axis_dir, radius, mat_idx["hibiscus_magenta"], mat_idx["stamen"], True, rng)
        elif kind == "coral_rose":
            add_rose_hibiscus_flower(bm, uv_layer, center, axis_dir, radius, mat_idx["coral_flame"], mat_idx["stamen"], True, rng)
        elif kind == "white_jasmine":
            add_jasmine_flower(bm, uv_layer, center, axis_dir, radius, mat_idx["jasmine_white"], mat_idx["stamen"], rng)
        return True

    golden = math.pi * (3.0 - math.sqrt(5.0))

    # A. Lower Showpiece Tier (sunny golden marigolds, tangerine marigolds & crimson roses above leaf skirt)
    lower_palette = [
        "yellow_marigold", "crimson_rose", "orange_marigold", "yellow_marigold",
        "magenta_hibiscus", "coral_rose", "yellow_marigold", "orange_marigold",
        "crimson_rose", "yellow_marigold", "magenta_hibiscus", "orange_marigold",
        "crimson_rose", "yellow_marigold", "coral_rose",
    ]
    for i, ftype in enumerate(lower_palette):
        for attempt in range(16):
            az = i * golden * 2.1 + rng.uniform(-0.35, 0.35) + attempt * 0.40
            z = rng.uniform(0.43, 0.56)
            r = rng.uniform(0.20, 0.27)
            c = Vector((r * math.cos(az), r * math.sin(az), z))
            axis = Vector((math.cos(az), math.sin(az), rng.uniform(0.28, 0.58))).normalized()
            rad = rng.uniform(0.055, 0.065) if "marigold" in ftype else rng.uniform(0.050, 0.060)
            if try_place_flower(ftype, c, axis, rad):
                break

    # B. Mid-Body Rich Tapestry (dense clusters of crimson roses, magenta hibiscus, coral & marigolds)
    mid_palette = [
        "crimson_rose", "magenta_hibiscus", "orange_marigold", "coral_rose",
        "yellow_marigold", "crimson_rose", "magenta_hibiscus", "orange_marigold",
        "crimson_rose", "coral_rose", "yellow_marigold", "magenta_hibiscus",
        "crimson_rose", "orange_marigold", "coral_rose", "crimson_rose",
        "yellow_marigold", "magenta_hibiscus", "crimson_rose", "orange_marigold",
    ]
    for i, ftype in enumerate(mid_palette):
        for attempt in range(16):
            az = (i + 3) * golden * 1.7 + rng.uniform(-0.38, 0.38) + attempt * 0.36
            z = rng.uniform(0.56, 0.77)
            t_z = (z - 0.56) / 0.21
            r = rng.uniform(0.14, 0.23) * (1.0 - 0.34 * t_z) + 0.04
            c = Vector((r * math.cos(az), r * math.sin(az), z))
            axis = Vector((math.cos(az), math.sin(az), rng.uniform(0.42, 0.85))).normalized()
            rad = rng.uniform(0.050, 0.062)
            if try_place_flower(ftype, c, axis, rad):
                break

    # C. Upper Crown Blossoms (bright red, yellow & coral nestled high among arching crown leaves)
    crown_palette = [
        "crimson_rose", "yellow_marigold", "coral_rose",
        "magenta_hibiscus", "orange_marigold", "crimson_rose",
        "yellow_marigold", "crimson_rose",
    ]
    for i, ftype in enumerate(crown_palette):
        for attempt in range(16):
            az = (i + 1) * golden * 2.3 + rng.uniform(-0.35, 0.35) + attempt * 0.44
            z = rng.uniform(0.77, 0.91)
            r = rng.uniform(0.04, 0.13)
            c = Vector((r * math.cos(az), r * math.sin(az), z))
            axis = Vector((math.cos(az) * 0.75, math.sin(az) * 0.75, rng.uniform(0.75, 1.30))).normalized()
            rad = rng.uniform(0.042, 0.052)
            if try_place_flower(ftype, c, axis, rad):
                break

    # D. Crisp White Jasmine Accent Clusters (proud of foliage pockets so white pops clearly!)
    for i in range(14):
        for attempt in range(14):
            az = (i + 7) * golden * 1.9 + rng.uniform(-0.35, 0.35) + attempt * 0.34
            z = rng.uniform(0.46, 0.80)
            r_max = 0.265 * (1.0 - 0.50 * ((z - 0.43) / 0.46))
            r = rng.uniform(max(0.09, r_max * 0.78), max(0.13, r_max))
            c = Vector((r * math.cos(az), r * math.sin(az), z))
            axis = Vector((math.cos(az), math.sin(az), rng.uniform(0.32, 0.78))).normalized()
            if try_place_flower("white_jasmine", c, axis, rng.uniform(0.031, 0.039)):
                break

    # Soften leaf arching so crown forms a lush overlapping botanical dome (zero stiff upright spears!)
    # Tier A: Lower Cascading Skirt Leaves (hugging & draping gracefully down OVER the 0.22m brass rim!)
    n_skirt = 32
    for i in range(n_skirt):
        az = (math.tau * i) / n_skirt + rng.uniform(-0.06, 0.06)
        r_base = rng.uniform(0.11, 0.15)
        z_base = rng.uniform(0.35, 0.38)
        add_curved_leaf(
            bm, uv_layer,
            mat_idx=mat_idx[rng.choice(["leaf_deep", "leaf_mid", "leaf_mid"])],
            base_pos=(r_base * math.cos(az), r_base * math.sin(az), z_base),
            azimuth=az,
            elev_start=rng.uniform(0.72, 0.94),
            droop_total=rng.uniform(2.25, 2.60),
            length=rng.uniform(0.28, 0.35),
            max_width=rng.uniform(0.082, 0.106),
            roll_twist=rng.uniform(-0.22, 0.22),
            wave_amp=rng.uniform(0.003, 0.005),
            wave_phase=rng.uniform(0.0, math.tau),
            placed_flowers=placed_flowers,
        )

    # Tier B: Mid-Body Broad Arching Tropical Leaves (soft rounded teardrop canopy)
    n_mid = 34
    for i in range(n_mid):
        az = (math.tau * i) / n_mid + 0.14 + rng.uniform(-0.10, 0.10)
        r_base = rng.uniform(0.06, 0.12)
        z_base = rng.uniform(0.36, 0.42)
        add_curved_leaf(
            bm, uv_layer,
            mat_idx=mat_idx[rng.choice(["leaf_deep", "leaf_mid", "leaf_sun"])],
            base_pos=(r_base * math.cos(az), r_base * math.sin(az), z_base),
            azimuth=az,
            elev_start=rng.uniform(1.04, 1.24),
            droop_total=rng.uniform(1.60, 2.02),
            length=rng.uniform(0.30, 0.39),
            max_width=rng.uniform(0.082, 0.108),
            roll_twist=rng.uniform(-0.24, 0.24),
            wave_amp=rng.uniform(0.003, 0.005),
            wave_phase=rng.uniform(0.0, math.tau),
            placed_flowers=placed_flowers,
        )

    # Tier C: Upper Crown Softly Arching Botanical Plumes (gracefully curved dome, NO stiff straight spikes!)
    n_crown = 24
    for i in range(n_crown):
        az = (math.tau * i) / n_crown + 0.28 + rng.uniform(-0.13, 0.13)
        r_base = rng.uniform(0.02, 0.07)
        z_base = rng.uniform(0.38, 0.45)
        add_curved_leaf(
            bm, uv_layer,
            mat_idx=mat_idx[rng.choice(["leaf_deep", "leaf_mid", "leaf_sun"])],
            base_pos=(r_base * math.cos(az), r_base * math.sin(az), z_base),
            azimuth=az,
            elev_start=rng.uniform(1.16, 1.36),
            droop_total=rng.uniform(1.22, 1.65),
            length=rng.uniform(0.39, 0.48),
            max_width=rng.uniform(0.078, 0.102),
            roll_twist=rng.uniform(-0.22, 0.22),
            wave_amp=rng.uniform(0.003, 0.005),
            wave_phase=rng.uniform(0.0, math.tau),
            placed_flowers=placed_flowers,
        )

    # Tier D: Inner Collar & Filler Leaves (tucked snugly around rim interior so zero metal lip peeks through)
    n_inner = 16
    for i in range(n_inner):
        az = (math.tau * i) / n_inner + rng.uniform(-0.14, 0.14)
        r_base = rng.uniform(0.06, 0.11)
        z_base = rng.uniform(0.37, 0.43)
        add_curved_leaf(
            bm, uv_layer,
            mat_idx=mat_idx[rng.choice(["leaf_deep", "leaf_mid"])],
            base_pos=(r_base * math.cos(az), r_base * math.sin(az), z_base),
            azimuth=az,
            elev_start=rng.uniform(0.95, 1.24),
            droop_total=rng.uniform(1.15, 1.55),
            length=rng.uniform(0.18, 0.26),
            max_width=rng.uniform(0.064, 0.084),
            roll_twist=rng.uniform(-0.20, 0.20),
            wave_amp=0.003,
            wave_phase=rng.uniform(0.0, math.tau),
            placed_flowers=placed_flowers,
        )

    if abs(scale_factor - 1.0) > 1e-5:
        bmesh.ops.scale(bm, vec=(scale_factor, scale_factor, scale_factor), verts=bm.verts)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new(name + "_Mesh")
    bm.to_mesh(mesh)
    bm.free()

    for k in mat_order:
        mesh.materials.append(mats[k])

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


# ---------------------------------------------------------------------------
# Export GLB & Render Verification Views in Blender EEVEE
# ---------------------------------------------------------------------------

def verify_glb_contents(filepath):
    """Parse GLB binary header + JSON chunk to verify triangle budget, materials & packed images."""
    with open(filepath, "rb") as f:
        magic, version, length = struct.unpack("<III", f.read(12))
        chunk_len, chunk_type = struct.unpack("<II", f.read(8))
        gltf = json.loads(f.read(chunk_len).decode("utf-8"))

    total_tris = 0
    for m in gltf.get("meshes", []):
        for p in m.get("primitives", []):
            if "indices" in p:
                acc = gltf["accessors"][p["indices"]]
                total_tris += acc["count"] // 3
    double_sided_cnt = sum(1 for mat in gltf.get("materials", []) if mat.get("doubleSided", False))
    print(f"[GLB VERIFY] file={filepath} size={os.path.getsize(filepath)/1024:.1f}KB")
    print(f"[GLB VERIFY] nodes={len(gltf.get('nodes', []))} meshes={len(gltf.get('meshes', []))} tris={total_tris}")
    print(f"[GLB VERIFY] materials={len(gltf.get('materials', []))} doubleSided={double_sided_cnt} images={len(gltf.get('images', []))}")
    return total_tris


def setup_render_environment_and_cameras():
    """Set up balanced warm temple EEVEE lighting & dark granite floor matching TARGET_REFERENCE.jpg."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 48
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 900
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    world = bpy.data.worlds.new("TemplePreviewWorld")
    scene.world = world
    wnt = world.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    bg = wnt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.85

    tex_coord = wnt.nodes.new("ShaderNodeTexCoord")
    sep_xyz = wnt.nodes.new("ShaderNodeSeparateXYZ")
    wnt.links.new(tex_coord.outputs["Generated"], sep_xyz.inputs["Vector"])

    ramp = wnt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (0.06, 0.025, 0.008, 1.0)
    el_mid = ramp.color_ramp.elements.new(0.55)
    el_mid.color = (0.62, 0.34, 0.10, 1.0)
    ramp.color_ramp.elements[-1].position = 0.85
    ramp.color_ramp.elements[-1].color = (1.0, 0.72, 0.30, 1.0)
    wnt.links.new(sep_xyz.outputs["Z"], ramp.inputs["Fac"])
    wnt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    wnt.links.new(bg.outputs["Background"], wout.inputs["Surface"])

    bpy.ops.mesh.primitive_plane_add(size=14.0, location=(0.0, 0.5, 0.0))
    floor = bpy.context.active_object
    floor.name = "_PreviewFloor"
    m_fl = bpy.data.materials.new("_Mat_PreviewFloor")
    bsdf_f = m_fl.node_tree.nodes["Principled BSDF"]
    bsdf_f.inputs["Base Color"].default_value = (0.045, 0.024, 0.014, 1.0)
    bsdf_f.inputs["Roughness"].default_value = 0.16
    floor.data.materials.append(m_fl)

    def add_area_light(name, loc, target, energy, size, color):
        ldata = bpy.data.lights.new(name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = loc
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lobj

    add_area_light("_KeyLight", (-1.1, -2.5, 2.2), (-2.08, -0.58, 0.45), 78.0, 1.4, (1.0, 0.88, 0.68))
    add_area_light("_FillLight", (1.8, -2.6, 1.8), (0.0, 0.2, 0.45), 62.0, 2.4, (1.0, 0.90, 0.76))
    add_area_light("_RimGold", (-2.6, 1.2, 1.9), (-2.08, -0.58, 0.50), 95.0, 1.2, (1.0, 0.76, 0.36))
    add_area_light("_SpecCatch", (-2.0, -2.0, 0.9), (-2.08, -0.58, 0.22), 34.0, 0.7, (1.0, 0.84, 0.52))

    def make_cam(name, loc, target, lens):
        cdata = bpy.data.cameras.new(name)
        cdata.lens = lens
        cobj = bpy.data.objects.new(name, cdata)
        bpy.context.collection.objects.link(cobj)
        cobj.location = loc
        direction = Vector(target) - Vector(loc)
        cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return cobj

    cam_hero = make_cam("_HeroCam", (-1.02, -2.02, 0.68), (-2.08, -0.58, 0.46), 46.0)
    scene.camera = cam_hero
    scene.render.filepath = RENDER_HERO_OUT
    bpy.ops.render.render(write_still=True)

    cam_wide = make_cam("_WideCam", (0.0, -4.15, 1.38), (0.0, 0.35, 0.46), 24.0)
    scene.camera = cam_wide
    scene.render.filepath = RENDER_WIDE_OUT
    bpy.ops.render.render(write_still=True)


def main():
    os.makedirs(os.path.dirname(GLB_OUT), exist_ok=True)
    os.makedirs(os.path.dirname(RENDER_HERO_OUT), exist_ok=True)

    clear_scene()
    mats = create_materials()

    specs = [
        ("Urn_FG_Left",  (-2.08, -0.58, 0.0), -0.35, 1.00, 42),
        ("Urn_FG_Right", ( 2.08, -0.58, 0.0),  0.35, 1.00, 77),
        ("Urn_MG_Left",  (-1.48,  1.48, 0.0), -0.25, 0.75, 113),
        ("Urn_MG_Right", ( 1.48,  1.48, 0.0),  0.25, 0.75, 159),
    ]

    urn_objs = []
    total_mesh_tris = 0
    for name, loc, yaw, scl, seed in specs:
        obj = build_urn_mesh(name, seed, scl, mats)
        obj.location = loc
        obj.rotation_euler = (0.0, 0.0, yaw)
        urn_objs.append(obj)
        tris = sum(len(p.vertices) - 2 for p in obj.data.polygons)
        total_mesh_tris += tris
        zs = [v.co.z for v in obj.data.vertices]
        rs = [math.hypot(v.co.x, v.co.y) for v in obj.data.vertices]
        print(f"[URN] {name} @ {loc} scale={scl}: tris={tris}, Z=[{min(zs):.3f}, {max(zs):.3f}], maxR={max(rs):.3f}")

    print(f"[TOTAL TRIS] {total_mesh_tris} (budget <= 65000)")

    bpy.ops.object.select_all(action="DESELECT")
    for obj in urn_objs:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = urn_objs[0]

    bpy.ops.export_scene.gltf(
        filepath=GLB_OUT,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_animations=False,
        export_lights=False,
        export_cameras=False,
    )

    verify_glb_contents(GLB_OUT)
    setup_render_environment_and_cameras()


if __name__ == "__main__":
    main()
