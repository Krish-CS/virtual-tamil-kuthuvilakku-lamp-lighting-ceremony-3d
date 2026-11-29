"""
hero_vinayagar_sculpt.py — Master Deity Sculptor & Hindu Iconographer Module
Lord Vinayagar (Ganesha) in Blender 5.3 LTS matching REFERENCE/VINAYAGAR.png

Anatomical & Iconographical Architecture:
  1. Elephant Head & Cranium:
     - Rounded dual frontal domes (Kumbha) on the forehead with central sulcus
     - Anatomical orbital sockets with sculpted upper & lower eyelid folds,
       expressive almond-shaped dark eyes, wet cornea (IOR 1.376), and tear meniscus (IOR 1.333)
     - Alveolar tusk sockets with intact right tusk (Danta) & broken left tusk (Ekadanta)
       featuring realistic fractured crystalline ivory cross-section
     - Graceful leftward curving trunk (Idampuri) with concentric dermal rings,
       flared prehensile lotus-bell tip holding a golden-cream modak
     - Shurpaka fan elephant ears with undulating scalloped rims, pink/coral inner gradient,
       branching vascular veins, and hanging gold temple Jhumkas with ruby accents
  2. Classical 4 Hands (Chaturbhuja matching REFERENCE/VINAYAGAR.png):
     - Upper Right: Plump, soft fingers grasping the stem of a fresh blooming pink Lotus flower (Padma)
     - Upper Left: Plump, soft fingers grasping the golden Ankusha (ceremonial temple goad/axe)
     - Lower Right: Soft, fleshy Abhaya Mudra blessing hand with sacred red Lotus tilak in palm & red Alta on fingertips
     - Lower Left: Gracefully cupping an ornate 22K gold bowl overflowing with golden-cream steamed Modakams
  3. Crown & Adornments:
     - Royal gold Kireedam with ruby medallion, filigree tiers, and Stupi pinnacle
     - Semicircular glowing golden halo (Siraschakra / Prabhavali) with pierced sunburst rays
     - Sacred Thiruneeru (3 horizontal white Vibhuti stripes) & red Kumkum tilak with gold accents
     - 3-strand Poonool (Yajnopavita) draped diagonally from left shoulder across belly to right hip
     - Temple gold Kanthabharana choker, Maha Haram with ruby pendant, Vanki armlets, Kangan bangles,
       Udarabandha waist belt, and lush Pushpamala temple flower garland
  4. Asana & Pedestal:
     - Seated in regal Lalitasana with rotund Lambodara belly
     - Emerald-green silk Dhoti (Pattu Veshti) with rounded knees/thighs & woven 24K gold zari borders
     - Crimson silk Shawl (Angavastram) draped over shoulders
     - Grand carved double-lotus pedestal (Visvapadma) with Adhopadma & Urdhvapadma tiers
     - Offerings: fresh fruits, modaks, scattered rose/marigold petals, and glowing brass deepam lamp
  5. Rendering & Diagnostic Passes:
     - Clay sculpt diagnostic pass (diag_vinayagar_clay.png via view_layer.material_override)
     - Skin / Face close-up diagnostic pass (diag_vinayagar_skin.png)
     - Full-body pose diagnostic pass (diag_vinayagar_pose.png)
     - 4K Beauty portrait (beauty_vinayagar_4k.png at 2160x2880) matching REFERENCE/VINAYAGAR.png
     - Export to golden_vinayagar.glb & vinayagar_hero.blend
"""

import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# Paths
ROOT_DIR = r"d:\VILAKU INAUGRAL ANIMATION"
REF_DIR = os.path.join(ROOT_DIR, "REFERENCE")
REF_IMG_PATH = os.path.join(REF_DIR, "VINAYAGAR.png")
MODULES_DIR = os.path.join(ROOT_DIR, "blender", "modules")
RENDERS_DIR = os.path.join(ROOT_DIR, "blender", "hero_renders")
SCENES_DIR = os.path.join(ROOT_DIR, "blender", "hero_scenes")
OUT_BLEND = os.path.join(SCENES_DIR, "vinayagar_hero.blend")
OUT_GLB = os.path.join(MODULES_DIR, "golden_vinayagar.glb")

SANCTUM_POS = Vector((0.0, 5.08, 0.72))


# ===========================================================================
# 1. Color Utilities & Procedural Texture Generation
# ===========================================================================

def srgb_to_linear(arr):
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def srgb_tuple_to_linear(rgb):
    return tuple(
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in rgb
    )


def height_to_normal(height, strength=1.5):
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * (0.5 * strength)
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * (0.5 * strength)
    nx, ny, nz = -dx, -dy, np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    return np.clip(
        np.stack([nx * inv_len * 0.5 + 0.5, ny * inv_len * 0.5 + 0.5, nz * inv_len * 0.5 + 0.5], axis=-1),
        0.0, 1.0,
    ).astype(np.float32)


def pack_img(name, rgb_or_gray, colorspace="sRGB"):
    if rgb_or_gray.ndim == 2:
        h, w = rgb_or_gray.shape
        rgb = np.stack([rgb_or_gray, rgb_or_gray, rgb_or_gray], axis=-1)
    else:
        h, w, _ = rgb_or_gray.shape
        rgb = rgb_or_gray
    img = bpy.data.images.new(name, width=w, height=h, alpha=True)
    img.colorspace_settings.name = colorspace
    rgb_out = srgb_to_linear(rgb) if colorspace == "sRGB" else np.clip(rgb, 0.0, 1.0)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb_out
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def _dist_seg(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    denom = vx * vx + vy * vy + 1e-12
    t = np.clip((wx * vx + wy * vy) / denom, 0.0, 1.0)
    return np.sqrt((px - (ax + t * vx)) ** 2 + (py - (ay + t * vy)) ** 2)


def _blend_layer(canvas, mask, color):
    m = np.clip(mask, 0.0, 1.0)[..., None]
    col = np.array(color, dtype=np.float32)[None, None, :]
    return canvas * (1.0 - m) + col * m


# ===========================================================================
# 2. Master PBR Materials (Distinct & High Fidelity)
# ===========================================================================

def make_skin_material():
    """Warm rosy-peach SSS elephant skin with Thiruneeru, Kumkum tilak, trunk vine, and red alta."""
    sz = 2048
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz

    peach = np.array([0.965, 0.745, 0.640], dtype=np.float32)
    warm_rosy = np.array([0.925, 0.545, 0.445], dtype=np.float32)
    coral_blush = np.array([0.865, 0.385, 0.305], dtype=np.float32)
    deep_crimson = np.array([0.760, 0.040, 0.075], dtype=np.float32)
    sacred_gold = np.array([0.980, 0.780, 0.160], dtype=np.float32)
    pure_vibhuti = np.array([0.960, 0.965, 0.970], dtype=np.float32)
    eyelid_rim = np.array([0.380, 0.160, 0.120], dtype=np.float32)

    alb = np.broadcast_to(peach[None, None, :], (sz, sz, 3)).copy()
    rough = np.full((sz, sz), 0.42, dtype=np.float32)

    # 1. Face Atlas (U: 0.02..0.48, V: 0.52..0.98)
    u0 = 0.25
    for sx in (-1.0, 1.0):
        d_chk = np.sqrt(((u - (u0 + sx * 0.092)) / 0.065) ** 2 + ((v - 0.675) / 0.055) ** 2)
        alb = _blend_layer(alb, 0.70 * np.exp(-d_chk * d_chk * 1.8), warm_rosy)

        d_eye = np.sqrt(((u - (u0 + sx * 0.062)) / 0.022) ** 2 + ((v - 0.755) / 0.014) ** 2)
        alb = _blend_layer(alb, 0.25 * np.exp(-d_eye * d_eye * 3.5), warm_rosy)

        d_kumbha = np.sqrt(((u - (u0 + sx * 0.065)) / 0.052) ** 2 + ((v - 0.905) / 0.045) ** 2)
        alb = _blend_layer(alb, 0.45 * np.exp(-d_kumbha * d_kumbha * 2.0), peach * 1.08)

    # Sacred Thiruneeru (3 horizontal white Vibhuti stripes)
    for v_str in (0.832, 0.852, 0.872):
        in_band = (np.abs(u - u0) < 0.075) & (np.abs(v - v_str) < 0.0055)
        taper = np.clip(1.0 - (np.abs(u - u0) / 0.075) ** 4, 0.0, 1.0)
        edge = np.clip(1.0 - np.abs(v - v_str) / 0.0055, 0.0, 1.0)
        mask = np.where(in_band, taper * edge, 0.0)
        alb = _blend_layer(alb, 0.92 * mask, pure_vibhuti)
        rough = np.where(mask > 0.3, 0.75, rough)

    # Sacred Kumkum Tilak & Central Bindi
    d_tilak_flame = np.sqrt(((u - u0) / 0.009) ** 2 + ((v - 0.852) / 0.035) ** 2)
    flame_mask = np.clip(1.0 - d_tilak_flame, 0.0, 1.0)
    alb = _blend_layer(alb, flame_mask * 0.95, sacred_gold)
    d_inner_flame = np.sqrt(((u - u0) / 0.006) ** 2 + ((v - 0.852) / 0.028) ** 2)
    alb = _blend_layer(alb, np.clip(1.0 - d_inner_flame, 0.0, 1.0), deep_crimson)

    d_bindi_dot = np.sqrt(((u - u0) / 0.0055) ** 2 + ((v - 0.852) / 0.0055) ** 2)
    alb = _blend_layer(alb, np.clip(1.0 - (d_bindi_dot - 0.65) / 0.30, 0.0, 1.0), deep_crimson)

    # 2. Trunk Atlas
    in_trunk = (u >= 0.02) & (u <= 0.48) & (v >= 0.02) & (v <= 0.48)
    t_tr = np.clip((0.46 - v) / 0.42, 0.0, 1.0)
    side_tr = np.abs(u - 0.25) / 0.18
    trunk_rings = 0.5 + 0.5 * np.sin(t_tr * 28.0 * math.pi)
    trunk_coral = np.where(in_trunk, 0.26 * side_tr + 0.14 * trunk_rings * np.clip(side_tr + 0.2, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, trunk_coral, warm_rosy)

    tip_mask = np.where(in_trunk, np.clip((t_tr - 0.80) / 0.18, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, 0.85 * tip_mask, coral_blush)

    d_tr_vine = _dist_seg(u, v, 0.25, 0.06, 0.25, 0.44)
    vine_gold_mask = np.where(in_trunk, np.clip(1.0 - (d_tr_vine - 0.0022) / 0.0020, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, vine_gold_mask * 0.92, sacred_gold)
    vine_red_mask = np.where(in_trunk, np.clip(1.0 - (d_tr_vine - 0.0011) / 0.0012, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, vine_red_mask, deep_crimson)

    # 3. Ear Atlas
    in_ear = (u >= 0.52) & (u <= 0.98) & (v >= 0.52) & (v <= 0.98)
    er = np.sqrt(((u - 0.75) / 0.21) ** 2 + ((v - 0.75) / 0.21) ** 2)
    ear_ang = np.arctan2(v - 0.75, u - 0.75)
    ear_vascular = 0.5 + 0.5 * np.cos(ear_ang * 8.0)
    ear_pink_layer = np.where(in_ear, np.clip(1.12 - er * 0.92, 0.0, 1.0) * (0.80 + 0.22 * ear_vascular), 0.0)
    alb = _blend_layer(alb, ear_pink_layer * 0.88, coral_blush)

    # 4. Abhaya Mudra Palm Atlas
    in_palm = (u >= 0.54) & (u <= 0.76) & (v >= 0.24) & (v <= 0.46)
    d_palm = np.sqrt(((u - 0.65) / 0.082) ** 2 + ((v - 0.35) / 0.082) ** 2)
    alb = _blend_layer(alb, np.where(in_palm, 0.75 * np.exp(-d_palm * d_palm * 1.8), 0.0), warm_rosy)

    d_palm_padma = np.sqrt(((u - 0.65) / 0.016) ** 2 + ((v - 0.35) / 0.016) ** 2)
    alb = _blend_layer(alb, np.where(in_palm, np.clip(1.0 - (d_palm_padma - 0.60) / 0.30, 0.0, 1.0), 0.0), deep_crimson)
    for lp_k in range(8):
        la = (lp_k / 8.0) * math.tau
        pl_x = 0.65 + 0.024 * math.cos(la)
        pl_y = 0.35 + 0.024 * math.sin(la)
        d_pet = np.sqrt(((u - pl_x) / 0.007) ** 2 + ((v - pl_y) / 0.007) ** 2)
        alb = _blend_layer(alb, np.where(in_palm, np.clip(1.0 - d_pet, 0.0, 1.0), 0.0), deep_crimson)

    # 5. Red Alta on Fingertips & Toes
    in_alta = (u >= 0.88) & (u <= 0.98) & (v >= 0.04) & (v <= 0.12)
    alb = _blend_layer(alb, np.where(in_alta, 0.92, 0.0), deep_crimson)

    orm = np.ones((sz, sz, 3), dtype=np.float32)
    orm[:, :, 1] = rough
    orm[:, :, 2] = 0.0

    noise_field = np.sin(u * 180.0 * math.pi) * np.cos(v * 180.0 * math.pi) * 0.015
    h_map = np.where(in_trunk, trunk_rings * 0.08, 0.0) + noise_field
    nrm = height_to_normal(h_map, strength=1.2)

    img_alb = pack_img("Tex_Hero_Skin_Albedo", alb, "sRGB")
    img_orm = pack_img("Tex_Hero_Skin_ORM", orm, "Non-Color")
    img_nrm = pack_img("Tex_Hero_Skin_Normal", nrm, "Non-Color")

    mat = bpy.data.materials.new("Mat_Hero_Vinayagar_Skin")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = img_alb
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    to = nt.nodes.new("ShaderNodeTexImage")
    to.image = img_orm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(to.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])

    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img_nrm
    nn = nt.nodes.new("ShaderNodeNormalMap")
    nn.inputs["Strength"].default_value = 0.40
    nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
    nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.28
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.35, 0.20)
    if "Subsurface Scale" in bsdf.inputs:
        bsdf.inputs["Subsurface Scale"].default_value = 0.02
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.45

    return mat


def make_gold_material(name="Mat_Hero_Temple_Gold", emit_power=0.12, rough_base=0.18):
    """Gleaming 22K/24K Temple Gold with chiseled micro-texture."""
    sz = 1024
    rng = np.random.default_rng(707)
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32) / sz

    wave1 = np.sin((xx * 32.0 + yy * 16.0) * math.pi) * 0.04
    wave2 = np.cos((xx * 64.0 - yy * 32.0) * math.pi) * 0.02
    grain = rng.normal(0.0, 0.008, (sz, sz)).astype(np.float32)
    height = wave1 + wave2 + grain
    nrm = height_to_normal(height, strength=0.75)

    gold_base = np.array([1.00, 0.78, 0.22], dtype=np.float32)
    alb = gold_base[None, None, :] * (0.94 + 0.08 * (wave1 + wave2)[..., None])

    img_alb = pack_img(f"Tex_{name}_Albedo", alb, "sRGB")
    img_nrm = pack_img(f"Tex_{name}_Normal", nrm, "Non-Color")

    mat = bpy.data.materials.new(name)
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = img_alb
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img_nrm
    nn = nt.nodes.new("ShaderNodeNormalMap")
    nn.inputs["Strength"].default_value = 0.22
    nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
    nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Metallic"].default_value = 1.0
    bsdf.inputs["Roughness"].default_value = rough_base
    if emit_power > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*srgb_tuple_to_linear((0.98, 0.74, 0.20)), 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_power

    return mat


def make_emerald_dhoti_material():
    """Rich Emerald-Green Kanchipuram Silk with woven gold zari border."""
    sz = 1024
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz

    weave = 0.5 + 0.5 * np.sin(u * 160.0 * math.pi) * np.cos(v * 160.0 * math.pi)
    base_emerald = np.array([0.05, 0.38, 0.12], dtype=np.float32)
    alb = base_emerald[None, None, :] * (0.88 + 0.12 * weave[..., None])

    zari_gold = np.array([0.98, 0.80, 0.20], dtype=np.float32)
    dark_zari = np.array([0.58, 0.38, 0.08], dtype=np.float32)
    zari_mask = np.clip((v - 0.78) / 0.02, 0.0, 1.0)

    diamond = np.abs(np.sin(u * 32.0 * math.pi) * np.sin((v - 0.78) * 50.0 * math.pi))
    zari_col = dark_zari[None, None, :] + (zari_gold - dark_zari)[None, None, :] * (0.40 + 0.60 * diamond[..., None])
    alb = alb * (1.0 - zari_mask[..., None]) + zari_col * zari_mask[..., None]

    h_map = 0.03 * weave + 0.18 * zari_mask * diamond
    nrm = height_to_normal(h_map, strength=1.2)

    img_alb = pack_img("Tex_Hero_Emerald_Dhoti_Albedo", alb, "sRGB")
    img_nrm = pack_img("Tex_Hero_Emerald_Dhoti_Normal", nrm, "Non-Color")

    mat = bpy.data.materials.new("Mat_Hero_Emerald_Dhoti")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = img_alb
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img_nrm
    nn = nt.nodes.new("ShaderNodeNormalMap")
    nn.inputs["Strength"].default_value = 0.35
    nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
    nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = 0.30
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.88
    if "Sheen Tint" in bsdf.inputs:
        bsdf.inputs["Sheen Tint"].default_value = (*srgb_tuple_to_linear((0.48, 0.82, 0.20)), 1.0)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.45

    return mat


def make_crimson_shawl_material():
    """Deep Crimson-Red Silk Shawl (Angavastram) with woven gold zari border."""
    sz = 1024
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz

    weave = 0.5 + 0.5 * np.sin(u * 160.0 * math.pi) * np.cos(v * 160.0 * math.pi)
    base_crimson = np.array([0.55, 0.02, 0.05], dtype=np.float32)
    alb = base_crimson[None, None, :] * (0.88 + 0.12 * weave[..., None])

    zari_gold = np.array([0.98, 0.80, 0.20], dtype=np.float32)
    dark_zari = np.array([0.58, 0.38, 0.08], dtype=np.float32)
    zari_mask = np.clip((v - 0.80) / 0.02, 0.0, 1.0)

    diamond = np.abs(np.sin(u * 28.0 * math.pi) * np.sin((v - 0.80) * 45.0 * math.pi))
    zari_col = dark_zari[None, None, :] + (zari_gold - dark_zari)[None, None, :] * (0.40 + 0.60 * diamond[..., None])
    alb = alb * (1.0 - zari_mask[..., None]) + zari_col * zari_mask[..., None]

    h_map = 0.03 * weave + 0.16 * zari_mask * diamond
    nrm = height_to_normal(h_map, strength=1.1)

    img_alb = pack_img("Tex_Hero_Crimson_Shawl_Albedo", alb, "sRGB")
    img_nrm = pack_img("Tex_Hero_Crimson_Shawl_Normal", nrm, "Non-Color")

    mat = bpy.data.materials.new("Mat_Hero_Crimson_Shawl")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = img_alb
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img_nrm
    nn = nt.nodes.new("ShaderNodeNormalMap")
    nn.inputs["Strength"].default_value = 0.35
    nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
    nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])

    bsdf.inputs["Roughness"].default_value = 0.30
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.85
    if "Sheen Tint" in bsdf.inputs:
        bsdf.inputs["Sheen Tint"].default_value = (*srgb_tuple_to_linear((0.85, 0.08, 0.12)), 1.0)
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.45

    return mat


def make_modak_dough_material():
    """Golden-cream steamed rice flour Modakam dough with warm cardamom saffron undertones."""
    mat = bpy.data.materials.new("Mat_Hero_Modak_Dough")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.96, 0.86, 0.68)), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.45
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.35
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.8, 0.5)
    return mat


def make_pink_lotus_material():
    """Blooming fresh pink lotus flower (Padma) petals."""
    mat = bpy.data.materials.new("Mat_Hero_Lotus_Pink")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.96, 0.42, 0.58)), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.35
    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.40
    if "Subsurface Radius" in bsdf.inputs:
        bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.3, 0.5)
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.65
    return mat


def make_garland_materials():
    """Vibrant multi-color South Indian temple Pushpamala flower materials."""
    m_jas = bpy.data.materials.new("Mat_Hero_Garland_Jasmine")
    bsdf_j = m_jas.node_tree.nodes["Principled BSDF"]
    bsdf_j.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.98, 0.97, 0.92)), 1.0)
    bsdf_j.inputs["Roughness"].default_value = 0.45
    if "Subsurface Weight" in bsdf_j.inputs:
        bsdf_j.inputs["Subsurface Weight"].default_value = 0.32

    m_my = bpy.data.materials.new("Mat_Hero_Garland_MarigoldY")
    bsdf_y = m_my.node_tree.nodes["Principled BSDF"]
    bsdf_y.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.98, 0.72, 0.02)), 1.0)
    bsdf_y.inputs["Roughness"].default_value = 0.42

    m_mo = bpy.data.materials.new("Mat_Hero_Garland_MarigoldO")
    bsdf_o = m_mo.node_tree.nodes["Principled BSDF"]
    bsdf_o.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.96, 0.32, 0.01)), 1.0)
    bsdf_o.inputs["Roughness"].default_value = 0.42

    m_ros = bpy.data.materials.new("Mat_Hero_Garland_Rose")
    bsdf_r = m_ros.node_tree.nodes["Principled BSDF"]
    bsdf_r.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.68, 0.02, 0.06)), 1.0)
    bsdf_r.inputs["Roughness"].default_value = 0.38
    if "Subsurface Weight" in bsdf_r.inputs:
        bsdf_r.inputs["Subsurface Weight"].default_value = 0.25

    m_leaf = bpy.data.materials.new("Mat_Hero_Garland_Leaf")
    bsdf_l = m_leaf.node_tree.nodes["Principled BSDF"]
    bsdf_l.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.08, 0.42, 0.08)), 1.0)
    bsdf_l.inputs["Roughness"].default_value = 0.45

    return m_jas, m_my, m_mo, m_ros, m_leaf


def make_ruby_material():
    """Cabochon glowing pigeon-blood ruby for crown medallion, necklaces, and jewelry."""
    mat = bpy.data.materials.new("Mat_Hero_Ruby_Gem")
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.85, 0.02, 0.08)), 1.0)
    bsdf.inputs["Roughness"].default_value = 0.05
    if "Transmission Weight" in bsdf.inputs:
        bsdf.inputs["Transmission Weight"].default_value = 0.65
    bsdf.inputs["IOR"].default_value = 1.77
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.95
    bsdf.inputs["Emission Color"].default_value = (*srgb_tuple_to_linear((0.90, 0.03, 0.08)), 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.18
    return mat


def make_ivory_and_fracture_materials():
    """Translucent polished ivory for intact right tusk & crystalline fracture for Ekadanta."""
    m_ivory = bpy.data.materials.new("Mat_Hero_Ivory_Tusk")
    bsdf_iv = m_ivory.node_tree.nodes["Principled BSDF"]
    bsdf_iv.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.97, 0.94, 0.88)), 1.0)
    bsdf_iv.inputs["Roughness"].default_value = 0.18
    if "Subsurface Weight" in bsdf_iv.inputs:
        bsdf_iv.inputs["Subsurface Weight"].default_value = 0.22

    m_frac = bpy.data.materials.new("Mat_Hero_Ekadanta_Fracture")
    bsdf_fr = m_frac.node_tree.nodes["Principled BSDF"]
    bsdf_fr.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.92, 0.87, 0.79)), 1.0)
    bsdf_fr.inputs["Roughness"].default_value = 0.75
    if "Subsurface Weight" in bsdf_fr.inputs:
        bsdf_fr.inputs["Subsurface Weight"].default_value = 0.35

    return m_ivory, m_frac


def make_eye_materials():
    """Expressive eye shaders: Ivory Sclera, Dark-Brown Iris, Jet-Black Pupil, Catchlight, Lash, and WebGL-safe Cornea/Tear."""
    def _set_blend(mat):
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"

    m_sclera = bpy.data.materials.new("Mat_Hero_Eye_Sclera")
    bsdf_s = m_sclera.node_tree.nodes["Principled BSDF"]
    sclera_lin = (*srgb_tuple_to_linear((0.99, 0.96, 0.90)), 1.0)
    bsdf_s.inputs["Base Color"].default_value = sclera_lin
    bsdf_s.inputs["Roughness"].default_value = 0.22
    if "Subsurface Weight" in bsdf_s.inputs:
        bsdf_s.inputs["Subsurface Weight"].default_value = 0.10
    bsdf_s.inputs["Emission Color"].default_value = sclera_lin
    bsdf_s.inputs["Emission Strength"].default_value = 0.14

    m_iris = bpy.data.materials.new("Mat_Hero_Eye_Iris")
    bsdf_i = m_iris.node_tree.nodes["Principled BSDF"]
    bsdf_i.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.11, 0.038, 0.012)), 1.0)
    bsdf_i.inputs["Roughness"].default_value = 0.12
    if "Specular IOR Level" in bsdf_i.inputs:
        bsdf_i.inputs["Specular IOR Level"].default_value = 0.65

    m_pupil = bpy.data.materials.new("Mat_Hero_Eye_Pupil")
    bsdf_p = m_pupil.node_tree.nodes["Principled BSDF"]
    bsdf_p.inputs["Base Color"].default_value = (0.002, 0.002, 0.002, 1.0)
    bsdf_p.inputs["Roughness"].default_value = 0.03
    if "Specular IOR Level" in bsdf_p.inputs:
        bsdf_p.inputs["Specular IOR Level"].default_value = 0.85

    m_catchlight = bpy.data.materials.new("Mat_Hero_Eye_Catchlight")
    bsdf_cl = m_catchlight.node_tree.nodes["Principled BSDF"]
    bsdf_cl.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf_cl.inputs["Roughness"].default_value = 0.02
    bsdf_cl.inputs["Emission Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bsdf_cl.inputs["Emission Strength"].default_value = 2.0

    m_lash = bpy.data.materials.new("Mat_Hero_Eye_Lash")
    bsdf_l = m_lash.node_tree.nodes["Principled BSDF"]
    bsdf_l.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.03, 0.012, 0.008)), 1.0)
    bsdf_l.inputs["Roughness"].default_value = 0.35

    m_cornea = bpy.data.materials.new("Mat_Hero_Eye_Cornea")
    nt_c = m_cornea.node_tree
    nt_c.nodes.clear()
    out_c = nt_c.nodes.new("ShaderNodeOutputMaterial")
    bsdf_c = nt_c.nodes.new("ShaderNodeBsdfPrincipled")
    nt_c.links.new(bsdf_c.outputs["BSDF"], out_c.inputs["Surface"])
    bsdf_c.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf_c.inputs["Roughness"].default_value = 0.05
    bsdf_c.inputs["IOR"].default_value = 1.376
    bsdf_c.inputs["Alpha"].default_value = 0.06
    if "Transmission Weight" in bsdf_c.inputs:
        bsdf_c.inputs["Transmission Weight"].default_value = 0.0
    if "Specular IOR Level" in bsdf_c.inputs:
        bsdf_c.inputs["Specular IOR Level"].default_value = 0.50
    _set_blend(m_cornea)

    m_tear = bpy.data.materials.new("Mat_Hero_Eye_Tear")
    bsdf_t = m_tear.node_tree.nodes["Principled BSDF"]
    bsdf_t.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    bsdf_t.inputs["Roughness"].default_value = 0.03
    bsdf_t.inputs["IOR"].default_value = 1.333
    bsdf_t.inputs["Alpha"].default_value = 0.10
    if "Transmission Weight" in bsdf_t.inputs:
        bsdf_t.inputs["Transmission Weight"].default_value = 0.0
    _set_blend(m_tear)

    return m_sclera, m_iris, m_pupil, m_catchlight, m_lash, m_cornea, m_tear


# ===========================================================================
# 3. Geometric Modeling Utilities
# ===========================================================================

def ensure_uv(bm):
    return bm.loops.layers.uv.verify()


def add_smooth_ellipsoid(bm, uv_layer, center, radii, rot_euler=(0.0, 0.0, 0.0),
                         segs=16, rings=10, mat_idx=0, warp_fn=None, uv_box=None):
    prev = set(bm.faces)
    rx, ry, rz = radii
    rot = Matrix.Rotation(rot_euler[2], 4, "Z") @ Matrix.Rotation(rot_euler[1], 4, "Y") @ Matrix.Rotation(rot_euler[0], 4, "X")

    verts_rings = []
    v_bot = bm.verts.new(Vector(center) + (rot @ Vector((0.0, 0.0, -rz))))
    for r_i in range(1, rings):
        phi = -math.pi * 0.5 + math.pi * (r_i / rings)
        cp, sp = math.cos(phi), math.sin(phi)
        ring = []
        for s_i in range(segs):
            th = (s_i / segs) * math.tau
            lx, ly, lz = rx * cp * math.cos(th), ry * cp * math.sin(th), rz * sp
            if warp_fn:
                lx, ly, lz = warp_fn(lx, ly, lz, phi, th)
            ring.append(bm.verts.new(Vector(center) + (rot @ Vector((lx, ly, lz)))))
        verts_rings.append(ring)
    v_top = bm.verts.new(Vector(center) + (rot @ Vector((0.0, 0.0, +rz))))

    for s_i in range(segs):
        sn = (s_i + 1) % segs
        bm.faces.new((v_bot, verts_rings[0][sn], verts_rings[0][s_i])).material_index = mat_idx
        bm.faces.new((v_top, verts_rings[-1][s_i], verts_rings[-1][sn])).material_index = mat_idx
    for r_i in range(len(verts_rings) - 1):
        r0, r1 = verts_rings[r_i], verts_rings[r_i + 1]
        for s_i in range(segs):
            sn = (s_i + 1) % segs
            bm.faces.new((r0[s_i], r0[sn], r1[sn], r1[s_i])).material_index = mat_idx

    new_f = [f for f in bm.faces if f not in prev]
    bmesh.ops.recalc_face_normals(bm, faces=new_f)

    u_min, u_max, v_min, v_max = uv_box if uv_box else (0.0, 1.0, 0.0, 1.0)
    for f in new_f:
        f.smooth = True
        for lp in f.loops:
            p = lp.vert.co - Vector(center)
            u_t = (math.atan2(p.x, -p.y + 1e-6) / math.tau + 0.5) % 1.0
            v_t = max(0.0, min(1.0, (p.z + rz) / (2.0 * rz + 1e-6)))
            lp[uv_layer].uv = (u_min + u_t * (u_max - u_min), v_min + v_t * (v_max - v_min))

    return new_f


def add_curved_tube(bm, uv_layer, points_radii, segs=12, mat_idx=0,
                    cap_start=True, cap_end=True, profile_fn=None, uv_box=None):
    prev = set(bm.faces)
    n = len(points_radii)
    rings = []

    for i, (pt, rx, ry) in enumerate(points_radii):
        if i == 0:
            tang = (points_radii[1][0] - pt).normalized()
        elif i == n - 1:
            tang = (pt - points_radii[i - 1][0]).normalized()
        else:
            tang = (points_radii[i + 1][0] - points_radii[i - 1][0]).normalized()

        ref = Vector((0.0, -1.0, 0.0)) if abs(tang.y) < 0.90 else Vector((1.0, 0.0, 0.0))
        b2 = tang.cross(ref).normalized()
        b1 = b2.cross(tang).normalized()

        ring = []
        t_norm = i / max(1, n - 1)
        for s in range(segs):
            a = (s / segs) * math.tau
            r_scale = profile_fn(t_norm, a) if profile_fn else 1.0
            p = pt + b1 * (rx * r_scale * math.cos(a)) + b2 * (ry * r_scale * math.sin(a))
            ring.append(bm.verts.new(p))
        rings.append(ring)

    for i in range(n - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s])).material_index = mat_idx

    if cap_start:
        c0 = bm.verts.new(points_radii[0][0])
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((c0, rings[0][sn], rings[0][s])).material_index = mat_idx
    if cap_end:
        c1 = bm.verts.new(points_radii[-1][0])
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((c1, rings[-1][s], rings[-1][sn])).material_index = mat_idx

    new_f = [f for f in bm.faces if f not in prev]
    bmesh.ops.recalc_face_normals(bm, faces=new_f)

    u_min, u_max, v_min, v_max = uv_box if uv_box else (0.0, 1.0, 0.0, 1.0)
    for i, ring in enumerate(rings):
        t_v = i / max(1, n - 1)
        for s, vtx in enumerate(ring):
            t_u = s / segs
            for lp in vtx.link_loops:
                if lp.face in new_f:
                    lp.face.smooth = True
                    lp[uv_layer].uv = (u_min + t_u * (u_max - u_min), v_min + t_v * (v_max - v_min))

    return new_f


def add_lathe(bm, uv_layer, profile_rz, center=(0, 0, 0), segs=28, mat_idx=0,
              flute_fn=None, cap_top=True, cap_bottom=True):
    prev = set(bm.faces)
    cx, cy, cz = center
    rings = []

    for r_b, z_b in profile_rz:
        ring = []
        for s in range(segs):
            a = (s / segs) * math.tau
            r = max(0.001, r_b + (flute_fn(r_b, z_b, a) if flute_fn else 0.0))
            ring.append(bm.verts.new((cx + r * math.cos(a), cy + r * math.sin(a), cz + z_b)))
        rings.append(ring)

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((r0[s], r0[sn], r1[sn], r1[s])).material_index = mat_idx

    if cap_top:
        vc_top = bm.verts.new((cx, cy, cz + profile_rz[-1][1]))
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((vc_top, rings[-1][s], rings[-1][sn])).material_index = mat_idx

    if cap_bottom:
        vc_bot = bm.verts.new((cx, cy, cz + profile_rz[0][1]))
        for s in range(segs):
            sn = (s + 1) % segs
            bm.faces.new((vc_bot, rings[0][sn], rings[0][s])).material_index = mat_idx

    new_f = [f for f in bm.faces if f not in prev]
    bmesh.ops.recalc_face_normals(bm, faces=new_f)
    for f in new_f:
        f.smooth = True
        for lp in f.loops:
            p = lp.vert.co
            lp[uv_layer].uv = (0.5 + (p.x - cx) * 0.45, 0.5 + (p.y - cy) * 0.45)

    return new_f


def catmull_rom_chain(ctrl_pts, samples_per_seg=4):
    pts = [ctrl_pts[0]] + list(ctrl_pts) + [ctrl_pts[-1]]
    out = []
    for i in range(1, len(pts) - 2):
        p0, rx0, ry0 = pts[i - 1]
        p1, rx1, ry1 = pts[i]
        p2, rx2, ry2 = pts[i + 1]
        p3, rx3, ry3 = pts[i + 2]
        steps = samples_per_seg if i < len(pts) - 3 else samples_per_seg + 1
        for k in range(steps):
            t = k / samples_per_seg
            t2, t3 = t * t, t * t * t
            pos = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            rx = rx1 + (rx2 - rx1) * t
            ry = ry1 + (ry2 - ry1) * t
            out.append((pos, rx, ry))
    return out


# ===========================================================================
# 4. Master Multi-Object Builder
# ===========================================================================

def create_mesh_object(name, bm, materials):
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    if isinstance(materials, list):
        for m in materials:
            obj.data.materials.append(m)
    else:
        obj.data.materials.append(materials)
    bpy.context.collection.objects.link(obj)
    obj.location = SANCTUM_POS.copy()
    return obj


def build_head_and_body_object(m_skin, m_modak_dough):
    """Builds the main body: Head with Kumbha, Idampuri trunk with bell tip & modak, ears, torso, belly, bare foot, and 4 arms."""
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_SKIN = 0
    I_MODAK = 1

    # 1. Cranium & Kumbha domes
    head_c = Vector((0.0, -0.02, 1.015))
    rx_h, ry_h, rz_h = 0.162, 0.168, 0.168

    def kumbha_head_warp(x, y, z, phi, th):
        p = head_c + Vector((x, y, z))
        if p.y < -0.01 and p.z > 1.04:
            for sx in (-1.0, 1.0):
                d_k = ((abs(p.x) - 0.068) / 0.052) ** 2 + ((p.z - 1.125) / 0.045) ** 2
                if d_k < 2.5:
                    y -= 0.028 * math.exp(-d_k * 1.5)
                    z += 0.016 * math.exp(-d_k * 1.5)
            if abs(p.x) < 0.038 and p.z > 1.06:
                y += 0.014 * math.exp(-(p.x / 0.025) ** 2)

        if p.y < -0.10 and 0.98 <= p.z <= 1.07:
            for sx in (-1.0, 1.0):
                d_sock = ((p.x - sx * 0.072) / 0.048) ** 2 + ((p.z - 1.028) / 0.036) ** 2
                if d_sock < 1.8:
                    y += 0.028 * math.exp(-d_sock * 1.6)

        if p.y < -0.04 and 0.91 <= p.z <= 1.01:
            d_chk = ((abs(p.x) - 0.095) / 0.055) ** 2 + ((p.z - 0.96) / 0.045) ** 2
            if d_chk < 2.0:
                x += math.copysign(0.018, p.x) * math.exp(-d_chk * 1.6)
                y -= 0.016 * math.exp(-d_chk * 1.6)
        return x, y, z

    add_smooth_ellipsoid(
        bm, uv, tuple(head_c), (rx_h, ry_h, rz_h),
        segs=32, rings=22, mat_idx=I_SKIN, warp_fn=kumbha_head_warp,
        uv_box=(0.04, 0.46, 0.54, 0.96)
    )

    # 2. Idampuri Trunk with Lotus-Bell Tip (slender bridge between eyes)
    trunk_ctrl = [
        (Vector((0.000, -0.145, 1.058)), 0.034, 0.034),
        (Vector((0.002, -0.192, 1.005)), 0.044, 0.044),
        (Vector((0.008, -0.232, 0.945)), 0.048, 0.046),
        (Vector((0.022, -0.268, 0.885)), 0.044, 0.042),
        (Vector((0.050, -0.285, 0.825)), 0.038, 0.036),
        (Vector((0.098, -0.285, 0.772)), 0.034, 0.032),
        (Vector((0.150, -0.260, 0.755)), 0.029, 0.028),
        (Vector((0.178, -0.225, 0.792)), 0.026, 0.025),
        (Vector((0.172, -0.195, 0.835)), 0.025, 0.024),
    ]
    trunk_pts = catmull_rom_chain(trunk_ctrl, samples_per_seg=4)
    add_curved_tube(
        bm, uv, trunk_pts, segs=18, mat_idx=I_SKIN,
        profile_fn=lambda t, a: 1.0 + math.sin(t * 30.0 * math.pi) * 0.065,
        cap_start=False, cap_end=True, uv_box=(0.04, 0.46, 0.04, 0.46)
    )

    # Flared Bell Tip & Modak
    tip_pos = Vector((0.172, -0.195, 0.835))
    for k in range(6):
        a = (k / 6.0) * math.tau
        lip_p = tip_pos + Vector((0.018 * math.cos(a), -0.008, 0.018 * math.sin(a)))
        add_smooth_ellipsoid(bm, uv, tuple(lip_p), (0.008, 0.006, 0.008), segs=6, rings=4, mat_idx=I_SKIN)

    # Steamed Golden-Cream Modak in trunk tip
    modak_c = tip_pos + Vector((-0.010, -0.020, 0.008))
    add_smooth_ellipsoid(
        bm, uv, tuple(modak_c), (0.019, 0.019, 0.024),
        segs=10, rings=8, mat_idx=I_MODAK,
        warp_fn=lambda x, y, z, phi, th: (
            x * (1.0 - 0.45 * max(0.0, z / 0.024)),
            y * (1.0 - 0.45 * max(0.0, z / 0.024)),
            z
        )
    )

    # 3. Fan Ears
    for sx in (-1.0, 1.0):
        ear_c = Vector((sx * 0.142, 0.015, 1.015))
        n_z = 18
        n_ring = 14
        bm_rings = []
        for iz in range(n_z + 1):
            tz = iz / n_z
            phi = -math.pi * 0.5 + math.pi * tz
            cp = math.cos(phi)
            z_local = 0.175 * math.sin(phi)
            w_span = (0.185 + 0.042 * math.sin(phi + 0.35)) * cp
            ring = []
            for ir in range(n_ring):
                th = (ir / n_ring) * math.tau
                x_l = sx * w_span * math.cos(th)
                y_l = 0.018 * math.sin(th) + 0.018 * (1.0 - (math.cos(th)) ** 2) * cp
                y_l += 0.038 * max(0.0, (x_l * sx) / 0.19)
                p = ear_c + Vector((x_l, y_l, z_local))
                ring.append(bm.verts.new(p))
            bm_rings.append(ring)

        v_bot = bm.verts.new(ear_c + Vector((0.0, 0.012, -0.178)))
        v_top = bm.verts.new(ear_c + Vector((sx * 0.02, 0.015, 0.178)))
        for ir in range(n_ring):
            irn = (ir + 1) % n_ring
            bm.faces.new((v_bot, bm_rings[0][irn], bm_rings[0][ir])).material_index = I_SKIN
            bm.faces.new((v_top, bm_rings[-1][ir], bm_rings[-1][irn])).material_index = I_SKIN
        for iz in range(len(bm_rings) - 1):
            r0, r1 = bm_rings[iz], bm_rings[iz + 1]
            for ir in range(n_ring):
                irn = (ir + 1) % n_ring
                bm.faces.new((r0[ir], r0[irn], r1[irn], r1[ir])).material_index = I_SKIN

        for r_i, ring in enumerate(bm_rings):
            v_uv = 0.54 + 0.42 * (r_i / len(bm_rings))
            for s_i, vtx in enumerate(ring):
                u_uv = 0.54 + 0.42 * (s_i / len(ring))
                for lp in vtx.link_loops:
                    lp.face.smooth = True
                    lp[uv].uv = (u_uv, v_uv)

    # 4. Belly & Torso
    belly_c = Vector((0.0, -0.01, 0.58))

    def belly_warp(x, y, z, phi, th):
        if y < 0:
            y *= 1.18
        d_nav = math.sqrt((x / 0.024) ** 2 + ((z + 0.04) / 0.024) ** 2)
        if y < -0.12 and d_nav < 1.2:
            y += 0.015 * math.exp(-d_nav * d_nav * 2.2)
        return x, y, z

    add_smooth_ellipsoid(
        bm, uv, tuple(belly_c), (0.255, 0.215, 0.225),
        segs=24, rings=16, mat_idx=I_SKIN, warp_fn=belly_warp,
        uv_box=(0.78, 0.98, 0.12, 0.44)
    )

    chest_c = Vector((0.0, 0.00, 0.79))
    add_smooth_ellipsoid(
        bm, uv, tuple(chest_c), (0.235, 0.175, 0.135),
        segs=22, rings=12, mat_idx=I_SKIN, uv_box=(0.78, 0.98, 0.32, 0.46)
    )

    # 5. Bare Right Foot with red alta on toes
    foot_c = Vector((-0.078, -0.255, 0.178))
    add_smooth_ellipsoid(
        bm, uv, tuple(foot_c), (0.052, 0.072, 0.026),
        rot_euler=(0.08, 0.0, 0.16), segs=14, rings=8, mat_idx=I_SKIN,
        uv_box=(0.78, 0.98, 0.04, 0.18)
    )
    toe_specs = [
        (0.028, -0.072, 0.0135, 0.026),
        (0.010, -0.075, 0.0105, 0.023),
        (-0.008, -0.072, 0.0095, 0.021),
        (-0.024, -0.066, 0.0086, 0.019),
        (-0.038, -0.058, 0.0078, 0.016),
    ]
    rot_f = Matrix.Rotation(0.16, 4, "Z")
    for tx, ty, tr, tlen in toe_specs:
        t_base = foot_c + (rot_f @ Vector((tx, ty + tlen * 0.35, -0.005)))
        t_tip = foot_c + (rot_f @ Vector((tx, ty - tlen * 0.65, -0.008)))
        add_curved_tube(bm, uv, [(t_base, tr, tr * 0.92), (t_tip, tr * 0.82, tr * 0.72)], segs=8, mat_idx=I_SKIN)
        add_smooth_ellipsoid(bm, uv, tuple(t_tip + Vector((0.0, 0.003, tr * 0.58))), (tr * 0.70, tr * 0.85, tr * 0.32), segs=6, rings=4, mat_idx=I_SKIN, uv_box=(0.88, 0.98, 0.04, 0.12))

    # 6. Four Arms & Sculpted Fleshy Hands matching REFERENCE/VINAYAGAR.png:
    # A. Upper Right Arm holding LOTUS stem
    ur_pts = catmull_rom_chain([
        (Vector((-0.20, 0.01, 0.81)), 0.055, 0.052),
        (Vector((-0.34, -0.02, 0.72)), 0.048, 0.046),
        (Vector((-0.40, -0.05, 0.80)), 0.042, 0.042),
        (Vector((-0.43, -0.09, 0.90)), 0.036, 0.036),
    ], samples_per_seg=3)
    add_curved_tube(bm, uv, ur_pts, segs=12, mat_idx=I_SKIN, uv_box=(0.78, 0.98, 0.25, 0.45))

    palm_ur = Vector((-0.436, -0.105, 0.945))
    add_smooth_ellipsoid(bm, uv, tuple(palm_ur), (0.036, 0.018, 0.042), segs=12, rings=8, mat_idx=I_SKIN)
    # Plump curled fingers grasping lotus stem
    for fi in range(4):
        fz = palm_ur.z - 0.016 + fi * 0.011
        f_pts = [
            (palm_ur + Vector((-0.014, -0.008, fz - palm_ur.z)), 0.009, 0.0085),
            (palm_ur + Vector((-0.026, -0.022, fz - palm_ur.z)), 0.008, 0.0075),
            (palm_ur + Vector((-0.012, -0.032, fz - palm_ur.z)), 0.007, 0.0065),
        ]
        add_curved_tube(bm, uv, f_pts, segs=8, mat_idx=I_SKIN)
        # Red Alta on fingertip
        add_smooth_ellipsoid(bm, uv, tuple(f_pts[-1][0]), (0.006, 0.005, 0.006), segs=6, rings=4, mat_idx=I_SKIN, uv_box=(0.88, 0.98, 0.04, 0.12))

    # B. Upper Left Arm holding ANKUSHA
    ul_pts = catmull_rom_chain([
        (Vector((0.20, 0.01, 0.81)), 0.055, 0.052),
        (Vector((0.34, -0.02, 0.72)), 0.048, 0.046),
        (Vector((0.40, -0.05, 0.80)), 0.042, 0.042),
        (Vector((0.43, -0.09, 0.90)), 0.036, 0.036),
    ], samples_per_seg=3)
    add_curved_tube(bm, uv, ul_pts, segs=12, mat_idx=I_SKIN, uv_box=(0.78, 0.98, 0.25, 0.45))

    palm_ul = Vector((0.436, -0.105, 0.945))
    add_smooth_ellipsoid(bm, uv, tuple(palm_ul), (0.036, 0.018, 0.042), segs=12, rings=8, mat_idx=I_SKIN)
    for fi in range(4):
        fz = palm_ul.z - 0.016 + fi * 0.011
        f_pts = [
            (palm_ul + Vector((0.014, -0.008, fz - palm_ul.z)), 0.009, 0.0085),
            (palm_ul + Vector((0.026, -0.022, fz - palm_ul.z)), 0.008, 0.0075),
            (palm_ul + Vector((0.012, -0.032, fz - palm_ul.z)), 0.007, 0.0065),
        ]
        add_curved_tube(bm, uv, f_pts, segs=8, mat_idx=I_SKIN)
        add_smooth_ellipsoid(bm, uv, tuple(f_pts[-1][0]), (0.006, 0.005, 0.006), segs=6, rings=4, mat_idx=I_SKIN, uv_box=(0.88, 0.98, 0.04, 0.12))

    # C. Lower Right Arm in ABHAYA MUDRA
    lr_arm_pts = catmull_rom_chain([
        (Vector((-0.21, 0.00, 0.74)), 0.052, 0.050),
        (Vector((-0.30, -0.06, 0.59)), 0.045, 0.044),
        (Vector((-0.28, -0.14, 0.55)), 0.041, 0.041),
        (Vector((-0.25, -0.215, 0.62)), 0.036, 0.036),
    ], samples_per_seg=3)
    add_curved_tube(bm, uv, lr_arm_pts, segs=12, mat_idx=I_SKIN, uv_box=(0.78, 0.98, 0.15, 0.35))

    palm_abhaya = Vector((-0.250, -0.230, 0.695))
    # Fleshy palm pad
    add_smooth_ellipsoid(
        bm, uv, tuple(palm_abhaya), (0.044, 0.018, 0.048),
        segs=16, rings=10, mat_idx=I_SKIN,
        uv_box=(0.54, 0.76, 0.24, 0.46)  # Auspicious Palm Lotus UV!
    )
    # Plump, articulated, soft upright fingers with red Alta
    finger_xs = [-0.028, -0.010, 0.010, 0.028]
    finger_lens = [0.048, 0.056, 0.052, 0.042]
    for fx, flen in zip(finger_xs, finger_lens):
        k_base = palm_abhaya + Vector((fx, -0.002, 0.040))
        k_mid = k_base + Vector((0.0, -0.004, flen * 0.55))
        k_tip = k_base + Vector((0.0, -0.008, flen))
        add_curved_tube(
            bm, uv,
            [(k_base, 0.0095, 0.0088), (k_mid, 0.0085, 0.0078), (k_tip, 0.0065, 0.0058)],
            segs=10, mat_idx=I_SKIN
        )
        add_smooth_ellipsoid(bm, uv, tuple(k_tip + Vector((0.0, -0.002, 0.0))), (0.0065, 0.0045, 0.0075), segs=6, rings=4, mat_idx=I_SKIN, uv_box=(0.88, 0.98, 0.04, 0.12))

    th_base = palm_abhaya + Vector((-0.034, -0.004, 0.006))
    th_tip = th_base + Vector((-0.016, -0.008, 0.028))
    add_curved_tube(bm, uv, [(th_base, 0.010, 0.009), (th_tip, 0.007, 0.006)], segs=8, mat_idx=I_SKIN)
    add_smooth_ellipsoid(bm, uv, tuple(th_tip), (0.007, 0.005, 0.008), segs=6, rings=4, mat_idx=I_SKIN, uv_box=(0.88, 0.98, 0.04, 0.12))

    # D. Lower Left Arm Cupping the Modak Bowl
    ll_arm_pts = catmull_rom_chain([
        (Vector((0.21, 0.00, 0.74)), 0.052, 0.050),
        (Vector((0.31, -0.06, 0.58)), 0.045, 0.044),
        (Vector((0.32, -0.13, 0.51)), 0.041, 0.041),
        (Vector((0.31, -0.19, 0.525)), 0.036, 0.036),
    ], samples_per_seg=3)
    add_curved_tube(bm, uv, ll_arm_pts, segs=12, mat_idx=I_SKIN, uv_box=(0.78, 0.98, 0.15, 0.35))

    palm_bowl = Vector((0.320, -0.235, 0.538))
    add_smooth_ellipsoid(bm, uv, tuple(palm_bowl), (0.040, 0.048, 0.020), segs=14, rings=8, mat_idx=I_SKIN)
    for fi in range(4):
        fa = (fi / 4.0) * math.pi * 0.65 - 0.32
        fb_base = palm_bowl + Vector((0.038 * math.cos(fa), -0.036 * math.sin(fa), 0.006))
        fb_tip = fb_base + Vector((0.020 * math.cos(fa), -0.022 * math.sin(fa), 0.024))
        add_curved_tube(bm, uv, [(fb_base, 0.009, 0.009), (fb_tip, 0.007, 0.007)], segs=8, mat_idx=I_SKIN)
        add_smooth_ellipsoid(bm, uv, tuple(fb_tip), (0.007, 0.005, 0.007), segs=6, rings=4, mat_idx=I_SKIN, uv_box=(0.88, 0.98, 0.04, 0.12))

    return create_mesh_object("TH_Vinayagar_Head_Body", bm, [m_skin, m_modak_dough])


def build_eyes_object(m_sclera, m_iris, m_pupil, m_catchlight, m_lash, m_cornea, m_tear, m_skin):
    """Builds large, luminous almond eyes with ivory sclera, dark-brown iris, pupil/catchlight, arched eyelids, and transparent cornea."""
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_SCLERA, I_IRIS, I_PUPIL, I_CATCH, I_LASH, I_CORNEA, I_TEAR, I_SKIN = range(8)

    for sx in (-1.0, 1.0):
        eye_c = Vector((sx * 0.072, -0.172, 1.028))
        rot_z = sx * 0.16  # gentle outward rotation along face curvature so eyes look clearly forward
        eye_rot = Matrix.Rotation(rot_z, 4, "Z")

        def to_eye(lx, ly, lz):
            return eye_c + (eye_rot @ Vector((sx * lx, ly, lz)))

        # 1. Bright Warm-Ivory Sclera (Eyeball ~2.0x enlarged)
        add_smooth_ellipsoid(
            bm, uv, tuple(eye_c), (0.030, 0.022, 0.0195),
            rot_euler=(0.0, 0.0, rot_z),
            segs=20, rings=14, mat_idx=I_SCLERA, uv_box=(0.04, 0.12, 0.70, 0.78)
        )

        # 2. Large Rich Dark-Brown Iris (fills vertical aperture for serene compassionate gaze)
        add_smooth_ellipsoid(
            bm, uv, tuple(eye_c + (eye_rot @ Vector((0.0, -0.0152, 0.0012)))),
            (0.0172, 0.0082, 0.0168),
            rot_euler=(0.0, 0.0, rot_z),
            segs=20, rings=12, mat_idx=I_IRIS
        )

        # 3. Glossy Jet-Black Pupil
        add_smooth_ellipsoid(
            bm, uv, tuple(eye_c + (eye_rot @ Vector((0.0, -0.0206, 0.0012)))),
            (0.0086, 0.0036, 0.0086),
            rot_euler=(0.0, 0.0, rot_z),
            segs=16, rings=10, mat_idx=I_PUPIL
        )

        # 4. Crisp White Specular Catchlights (world-consistent upper-right key reflection + subtle lower glint)
        add_smooth_ellipsoid(
            bm, uv, tuple(eye_c + (eye_rot @ Vector((0.0046, -0.0226, 0.0056)))),
            (0.0024, 0.0016, 0.0024),
            rot_euler=(0.0, 0.0, rot_z),
            segs=10, rings=8, mat_idx=I_CATCH
        )
        add_smooth_ellipsoid(
            bm, uv, tuple(eye_c + (eye_rot @ Vector((-0.0044, -0.0222, -0.0036)))),
            (0.0011, 0.0010, 0.0011),
            rot_euler=(0.0, 0.0, rot_z),
            segs=8, rings=6, mat_idx=I_CATCH
        )

        # 5. Clean Dark Arched Upper Lashline (frames perimeter without covering sclera/iris)
        lash_top_ctrl = [
            (to_eye(-0.0305, -0.0040, -0.0020), 0.0016, 0.0016),
            (to_eye(-0.0180, -0.0155, 0.0110), 0.0028, 0.0023),
            (to_eye(0.0000, -0.0185, 0.0145), 0.0032, 0.0025),
            (to_eye(0.0180, -0.0160, 0.0105), 0.0028, 0.0023),
            (to_eye(0.0305, -0.0045, 0.0010), 0.0020, 0.0018),
            (to_eye(0.0360, -0.0020, 0.0038), 0.0010, 0.0010),
        ]
        add_curved_tube(
            bm, uv, catmull_rom_chain(lash_top_ctrl, samples_per_seg=3),
            segs=8, mat_idx=I_LASH, cap_start=True, cap_end=True
        )

        # 6. Clean Dark Lower Lash Rim (hugging lower sclera & iris bottom)
        lash_bot_ctrl = [
            (to_eye(-0.0300, -0.0045, -0.0025), 0.0012, 0.0012),
            (to_eye(-0.0160, -0.0155, -0.0120), 0.0016, 0.0014),
            (to_eye(0.0000, -0.0180, -0.0140), 0.0018, 0.0015),
            (to_eye(0.0160, -0.0158, -0.0115), 0.0016, 0.0014),
            (to_eye(0.0300, -0.0045, -0.0005), 0.0012, 0.0012),
        ]
        add_curved_tube(
            bm, uv, catmull_rom_chain(lash_bot_ctrl, samples_per_seg=3),
            segs=8, mat_idx=I_LASH, cap_start=True, cap_end=True
        )

        # 7. Sculpted Skin Eyelid Folds (positioned ABOVE & BELOW lashlines to frame, never block!)
        lid_top_ctrl = [
            (to_eye(-0.0315, -0.0035, 0.0010), 0.0024, 0.0022),
            (to_eye(-0.0180, -0.0140, 0.0148), 0.0036, 0.0030),
            (to_eye(0.0000, -0.0168, 0.0185), 0.0042, 0.0034),
            (to_eye(0.0180, -0.0142, 0.0142), 0.0036, 0.0030),
            (to_eye(0.0315, -0.0038, 0.0038), 0.0024, 0.0022),
        ]
        add_curved_tube(
            bm, uv, catmull_rom_chain(lid_top_ctrl, samples_per_seg=3),
            segs=8, mat_idx=I_SKIN, cap_start=True, cap_end=True
        )

        lid_bot_ctrl = [
            (to_eye(-0.0305, -0.0035, -0.0045), 0.0020, 0.0018),
            (to_eye(-0.0160, -0.0140, -0.0148), 0.0030, 0.0024),
            (to_eye(0.0000, -0.0165, -0.0172), 0.0034, 0.0026),
            (to_eye(0.0160, -0.0142, -0.0142), 0.0030, 0.0024),
            (to_eye(0.0305, -0.0035, -0.0025), 0.0020, 0.0018),
        ]
        add_curved_tube(
            bm, uv, catmull_rom_chain(lid_bot_ctrl, samples_per_seg=3),
            segs=8, mat_idx=I_SKIN, cap_start=True, cap_end=True
        )

        # 8. Graceful Arched Eyebrow sitting cleanly on the brow bone
        brow_ctrl = [
            (Vector((sx * 0.038, -0.174, 1.055)), 0.0022, 0.0018),
            (Vector((sx * 0.056, -0.172, 1.066)), 0.0030, 0.0022),
            (Vector((sx * 0.078, -0.165, 1.069)), 0.0026, 0.0020),
            (Vector((sx * 0.098, -0.153, 1.064)), 0.0018, 0.0015),
            (Vector((sx * 0.114, -0.141, 1.056)), 0.0009, 0.0009),
        ]
        add_curved_tube(
            bm, uv, catmull_rom_chain(brow_ctrl, samples_per_seg=3),
            segs=8, mat_idx=I_LASH, cap_start=True, cap_end=True
        )

        # 9. Subtle WebGL-safe Wet Cornea
        add_smooth_ellipsoid(
            bm, uv, tuple(eye_c + (eye_rot @ Vector((0.0, -0.0015, 0.0)))),
            (0.0305, 0.0232, 0.0200),
            rot_euler=(0.0, 0.0, rot_z),
            segs=20, rings=14, mat_idx=I_CORNEA
        )

        # 10. Tear Meniscus
        tear_ctrl = [
            (to_eye(-0.026, -0.0085, -0.0055), 0.0011, 0.0011),
            (to_eye(0.000, -0.0172, -0.0130), 0.0015, 0.0015),
            (to_eye(0.026, -0.0085, -0.0035), 0.0011, 0.0011),
        ]
        add_curved_tube(
            bm, uv, catmull_rom_chain(tear_ctrl, samples_per_seg=3),
            segs=6, mat_idx=I_TEAR, cap_start=True, cap_end=True
        )

    return create_mesh_object(
        "TH_Vinayagar_Eyes", bm,
        [m_sclera, m_iris, m_pupil, m_catchlight, m_lash, m_cornea, m_tear, m_skin]
    )


def build_tusks_object(m_ivory, m_fracture):
    """Builds intact right tusk (Danta) & broken left tusk (Ekadanta)."""
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_IVORY = 0
    I_FRAC = 1

    # Intact Right Tusk
    tusk_r_ctrl = [
        (Vector((-0.055, -0.180, 0.935)), 0.020, 0.020),
        (Vector((-0.070, -0.225, 0.905)), 0.018, 0.018),
        (Vector((-0.090, -0.268, 0.875)), 0.014, 0.014),
        (Vector((-0.108, -0.305, 0.850)), 0.009, 0.009),
        (Vector((-0.122, -0.332, 0.845)), 0.003, 0.003),
    ]
    tusk_r_pts = catmull_rom_chain(tusk_r_ctrl, samples_per_seg=4)
    add_curved_tube(bm, uv, tusk_r_pts, segs=14, mat_idx=I_IVORY, cap_start=True, cap_end=True)

    # Broken Left Tusk (Ekadanta)
    tusk_l_ctrl = [
        (Vector((0.055, -0.180, 0.935)), 0.020, 0.020),
        (Vector((0.068, -0.215, 0.912)), 0.019, 0.019),
        (Vector((0.080, -0.245, 0.892)), 0.018, 0.018),
    ]
    tusk_l_pts = catmull_rom_chain(tusk_l_ctrl, samples_per_seg=4)
    add_curved_tube(bm, uv, tusk_l_pts, segs=14, mat_idx=I_IVORY, cap_start=True, cap_end=False)

    fracture_c = Vector((0.080, -0.245, 0.892))
    norm_f = Vector((0.35, -0.85, -0.38)).normalized()
    t1 = Vector((0.0, 1.0, 0.0)).cross(norm_f).normalized()
    t2 = norm_f.cross(t1).normalized()

    rng = np.random.default_rng(108)
    n_pts = 12
    v_center = bm.verts.new(fracture_c + norm_f * 0.003)
    rim_verts = []
    for k in range(n_pts):
        ang = (k / n_pts) * math.tau
        j_r = 0.018 + rng.uniform(-0.003, 0.003)
        j_h = rng.uniform(-0.004, 0.006)
        p = fracture_c + t1 * (j_r * math.cos(ang)) + t2 * (j_r * math.sin(ang)) + norm_f * j_h
        rim_verts.append(bm.verts.new(p))

    for k in range(n_pts):
        kn = (k + 1) % n_pts
        f = bm.faces.new((v_center, rim_verts[k], rim_verts[kn]))
        f.material_index = I_FRAC
        f.smooth = False

    return create_mesh_object("TH_Vinayagar_Tusks", bm, [m_ivory, m_fracture])


def build_dhoti_object(m_dhoti):
    """Builds the Emerald Silk Dhoti (Pattu Veshti) with rounded natural knee/thigh forms & gold zari."""
    bm = bmesh.new()
    uv = ensure_uv(bm)

    # Hip base
    add_smooth_ellipsoid(bm, uv, (0.0, 0.02, 0.27), (0.32, 0.22, 0.14), segs=20, rings=10, mat_idx=0)

    # Rounded organic knees & thighs (NO flat boxy ends!)
    for sx in (-1.0, 1.0):
        # Continuous curved tube with tapered hemispherical end cap
        knee_pts = [
            (Vector((sx * 0.12, 0.02, 0.32)), 0.125, 0.115),
            (Vector((sx * 0.28, -0.07, 0.29)), 0.118, 0.108),
            (Vector((sx * 0.32, -0.18, 0.25)), 0.105, 0.095),
            (Vector((sx * 0.20, -0.23, 0.21)), 0.088, 0.076),
            (Vector((sx * 0.06, -0.22, 0.20)), 0.068, 0.058),
            (Vector((sx * 0.01, -0.21, 0.20)), 0.020, 0.020),  # Tapered rounded end
        ]
        add_curved_tube(
            bm, uv, knee_pts, segs=48, mat_idx=0,
            profile_fn=lambda t, a: 1.0 + 0.032 * math.sin(a * 6.0 + t * 3.0),
            cap_start=True, cap_end=True, uv_box=(0.0, 1.0, 0.20, 0.95)
        )
        # Rounded knee bulge caps
        knee_bulge_c = Vector((sx * 0.31, -0.17, 0.25))
        add_smooth_ellipsoid(bm, uv, tuple(knee_bulge_c), (0.110, 0.098, 0.095), segs=14, rings=8, mat_idx=0, uv_box=(0.0, 1.0, 0.25, 0.85))

    # Central fan pleat (Kozhuppu) cascading between the legs
    pleat_c = Vector((0.01, -0.210, 0.225))
    add_smooth_ellipsoid(
        bm, uv, tuple(pleat_c), (0.075, 0.042, 0.088),
        segs=14, rings=8, mat_idx=0,
        warp_fn=lambda x, y, z, phi, th: (x, y - 0.010 * abs(math.cos(x * 65.0)), z),
        uv_box=(0.0, 1.0, 0.75, 0.98)
    )

    return create_mesh_object("TH_Vinayagar_Dhoti", bm, m_dhoti)


def build_shawl_object(m_shawl):
    """Builds the Deep Crimson Red Silk Shawl (Angavastram) draped over shoulders."""
    bm = bmesh.new()
    uv = ensure_uv(bm)

    for sx in (-1.0, 1.0):
        shawl_pts = [
            (Vector((sx * 0.21, 0.03, 0.82)), 0.075, 0.042),
            (Vector((sx * 0.34, 0.01, 0.72)), 0.088, 0.045),
            (Vector((sx * 0.42, 0.04, 0.54)), 0.095, 0.048),
            (Vector((sx * 0.44, 0.08, 0.34)), 0.105, 0.052),
            (Vector((sx * 0.42, 0.10, 0.18)), 0.115, 0.055),
            (Vector((sx * 0.40, 0.10, 0.10)), 0.040, 0.030),  # Rounded end
        ]
        add_curved_tube(
            bm, uv, shawl_pts, segs=14, mat_idx=0,
            profile_fn=lambda t, a: 1.0 + 0.08 * math.sin(a * 6.0),
            cap_start=True, cap_end=True, uv_box=(0.0, 1.0, 0.10, 0.95)
        )

    return create_mesh_object("TH_Vinayagar_Shawl", bm, m_shawl)


def build_crown_and_halo_object(m_gold, m_ruby, m_halo):
    """Builds the royal 22K Gold Kireedam crown with ruby medallion & Siraschakra halo."""
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_GOLD, I_RUBY, I_HALO = 0, 1, 2

    # Kireedam Crown
    crown_prof = [
        (0.152, 1.135), (0.168, 1.165), (0.155, 1.205),
        (0.134, 1.235), (0.140, 1.258), (0.112, 1.295),
        (0.100, 1.325), (0.105, 1.348), (0.072, 1.385),
        (0.052, 1.415), (0.025, 1.445), (0.004, 1.478),
    ]
    add_lathe(
        bm, uv, crown_prof, center=(0.0, -0.02, 0.0), segs=96, mat_idx=I_GOLD,
        flute_fn=lambda r, z, a: 0.005 * math.cos(16.0 * a)
    )

    # Central Ruby Medallion
    add_smooth_ellipsoid(bm, uv, (0.0, -0.178, 1.185), (0.028, 0.014, 0.036), segs=10, rings=7, mat_idx=I_GOLD)
    add_smooth_ellipsoid(bm, uv, (0.0, -0.188, 1.185), (0.018, 0.011, 0.026), segs=10, rings=7, mat_idx=I_RUBY)

    # Siraschakra Radiant Halo
    halo_cz, halo_cy, halo_r = 1.19, 0.050, 0.235
    halo_arc = [
        (Vector((halo_r * math.cos(a), halo_cy, halo_cz + halo_r * math.sin(a))), 0.020, 0.014)
        for a in [math.pi * (-0.06 + 1.12 * (k / 24.0)) for k in range(25)]
    ]
    add_curved_tube(bm, uv, halo_arc, segs=8, mat_idx=I_HALO)
    for k in range(21):
        a = math.pi * (-0.04 + 1.08 * (k / 20.0))
        px, pz = (halo_r + 0.022) * math.cos(a), halo_cz + (halo_r + 0.022) * math.sin(a)
        add_smooth_ellipsoid(bm, uv, (px, halo_cy, pz), (0.017, 0.010, 0.024), rot_euler=(0.0, a - math.pi * 0.5, 0.0), segs=6, rings=5, mat_idx=I_GOLD)
        bx, bz = (halo_r + 0.044) * math.cos(a), halo_cz + (halo_r + 0.044) * math.sin(a)
        add_smooth_ellipsoid(bm, uv, (bx, halo_cy, bz), (0.008, 0.008, 0.008), segs=5, rings=4, mat_idx=I_GOLD)

    return create_mesh_object("TH_Vinayagar_Crown_Halo", bm, [m_gold, m_ruby, m_halo])


def build_jewelry_and_poonool_object(m_gold, m_ruby):
    """Builds Poonool sacred cord, temple gold necklaces, armlets, bangles, and waist belt."""
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_GOLD, I_RUBY = 0, 1

    # 1. Poonool (Yajnopavita)
    poonool_pts = catmull_rom_chain([
        (Vector((0.17, -0.02, 0.85)), 0.008, 0.006),
        (Vector((0.12, -0.10, 0.76)), 0.008, 0.006),
        (Vector((0.03, -0.16, 0.68)), 0.008, 0.006),
        (Vector((-0.08, -0.22, 0.58)), 0.008, 0.006),
        (Vector((-0.18, -0.18, 0.48)), 0.008, 0.006),
        (Vector((-0.23, -0.08, 0.39)), 0.008, 0.006),
    ], samples_per_seg=4)
    add_curved_tube(bm, uv, poonool_pts, segs=8, mat_idx=I_GOLD, cap_start=True, cap_end=True)

    # 2. Kanthabharana Choker
    choker_pts = [
        (Vector((0.145 * math.cos(a), -0.015 + 0.125 * math.sin(a), 0.885)), 0.012, 0.010)
        for a in [k / 16.0 * math.pi + math.pi for k in range(17)]
    ]
    add_curved_tube(bm, uv, choker_pts, segs=6, mat_idx=I_GOLD, cap_start=False, cap_end=False)

    # 3. Maha Haram Necklace with Large Ruby Pendant
    haram_pts = [
        (Vector((0.185 * math.cos(a), -0.035 + 0.175 * math.sin(a), 0.735 + 0.145 * abs(math.cos(a)))), 0.014, 0.011)
        for a in [k / 20.0 * math.pi + math.pi for k in range(21)]
    ]
    add_curved_tube(bm, uv, haram_pts, segs=7, mat_idx=I_GOLD, cap_start=False, cap_end=False)
    add_smooth_ellipsoid(bm, uv, (0.0, -0.218, 0.725), (0.030, 0.015, 0.038), segs=10, rings=7, mat_idx=I_GOLD)
    add_smooth_ellipsoid(bm, uv, (0.0, -0.228, 0.725), (0.018, 0.010, 0.026), segs=10, rings=7, mat_idx=I_RUBY)

    # 4. Udarabandha (Waist Belt)
    belt_pts = [
        (Vector((0.252 * math.cos(a), 0.224 * math.sin(a) - (0.024 if math.sin(a) < 0 else 0.0), 0.385)), 0.020, 0.024)
        for a in [k / 22.0 * math.tau for k in range(23)]
    ]
    add_curved_tube(bm, uv, belt_pts, segs=8, mat_idx=I_GOLD, cap_start=False, cap_end=False)
    add_smooth_ellipsoid(bm, uv, (0.0, -0.245, 0.385), (0.035, 0.015, 0.028), segs=10, rings=6, mat_idx=I_GOLD)
    add_smooth_ellipsoid(bm, uv, (0.0, -0.255, 0.385), (0.016, 0.009, 0.020), segs=8, rings=5, mat_idx=I_RUBY)

    # 5. Bangles on wrists
    wrist_bangle_locs = [
        (-0.43, -0.09, 0.885), (-0.43, -0.09, 0.905),
        (0.43, -0.09, 0.885), (0.43, -0.09, 0.905),
        (-0.25, -0.215, 0.615), (-0.25, -0.215, 0.635),
        (0.31, -0.19, 0.518), (0.31, -0.19, 0.536),
    ]
    for bx, by, bz in wrist_bangle_locs:
        add_smooth_ellipsoid(bm, uv, (bx, by, bz), (0.042, 0.042, 0.011), segs=10, rings=5, mat_idx=I_GOLD)

    # 6. Hanging Jhumka earrings from earlobes
    for sx in (-1.0, 1.0):
        ear_c = Vector((sx * 0.142, 0.015, 1.015))
        lobe_pos = ear_c + Vector((sx * 0.038, -0.015, -0.155))
        add_smooth_ellipsoid(bm, uv, tuple(lobe_pos), (0.015, 0.011, 0.015), segs=8, rings=5, mat_idx=I_GOLD)
        add_smooth_ellipsoid(bm, uv, tuple(lobe_pos + Vector((0.0, -0.007, 0.0))), (0.009, 0.005, 0.009), segs=8, rings=5, mat_idx=I_RUBY)

        jhumka_c = lobe_pos + Vector((0.0, -0.005, -0.038))
        add_lathe(
            bm, uv,
            [(0.007, 0.016), (0.019, 0.009), (0.025, 0.000), (0.023, -0.013), (0.004, -0.016)],
            center=tuple(jhumka_c), segs=16, mat_idx=I_GOLD
        )
        for pk in range(8):
            pa = (pk / 8.0) * math.tau
            pp = jhumka_c + Vector((0.023 * math.cos(pa), 0.023 * math.sin(pa), -0.019))
            add_smooth_ellipsoid(bm, uv, tuple(pp), (0.0045, 0.0045, 0.0045), segs=6, rings=4, mat_idx=I_GOLD)

    # 7. Golden Kolusu anklet on foot
    anklet_c = Vector((-0.084, -0.215, 0.215))
    for k in range(14):
        a = (k / 14.0) * math.tau
        ap = anklet_c + Vector((0.046 * math.cos(a), 0.044 * math.sin(a), -0.008 * math.sin(a)))
        add_smooth_ellipsoid(bm, uv, tuple(ap), (0.009, 0.009, 0.009), segs=6, rings=4, mat_idx=I_GOLD)

    return create_mesh_object("TH_Vinayagar_Jewelry", bm, [m_gold, m_ruby])


def build_garland_object(m_jas, m_my, m_mo, m_ros, m_leaf):
    """Builds the thick, multi-color South Indian Pushpamala garland."""
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_JAS, I_MY, I_MO, I_ROS, I_LEAF = range(5)

    n_g = 40
    for i in range(n_g + 1):
        t = i / n_g
        s = (t - 0.5) * 2.0
        gx = 0.175 * math.sin(s * math.pi * 0.55)
        gz = 0.265 + 0.605 * (s * s)
        gy = -0.265 + 0.110 * (s * s) + (0.12 if abs(s) > 0.88 else 0.0)
        pt = Vector((gx, gy, gz))

        abs_s = abs(s)
        if abs_s > 0.82:
            kind, m_id, sc = ("marigold", I_MY if i % 2 == 0 else I_MO, 1.15)
        elif abs_s > 0.58:
            kind, m_id, sc = ("jasmine", I_JAS, 1.28)
        elif abs_s > 0.45:
            kind, m_id, sc = ("rose", I_ROS, 1.18)
        elif abs_s > 0.27:
            kind, m_id, sc = ("marigold", I_MY if i % 3 != 0 else I_MO, 1.20)
        elif abs_s > 0.10:
            kind, m_id, sc = ("jasmine", I_JAS, 1.28)
        elif abs_s > 0.03:
            kind, m_id, sc = ("rose", I_ROS, 1.20)
        else:
            kind, m_id, sc = ("marigold", I_MY, 1.60)

        n_sub = 3 if kind == "jasmine" else 2
        for j in range(n_sub):
            ang_j = (j / n_sub) * math.tau + i * 0.75
            rad_off = 0.022 if kind == "jasmine" else 0.016
            off = Vector((math.cos(ang_j) * rad_off, -0.022 - 0.008 * math.sin(ang_j), math.sin(ang_j) * rad_off * 0.5))
            add_smooth_ellipsoid(bm, uv, tuple(pt + off), (0.018 * sc, 0.018 * sc, 0.016 * sc), segs=6, rings=4, mat_idx=m_id)

        if i % 3 == 0:
            side_out = 1.0 if s >= 0 else -1.0
            add_smooth_ellipsoid(bm, uv, tuple(pt + Vector((side_out * 0.034, -0.012, 0.0))), (0.024, 0.005, 0.038), segs=6, rings=4, mat_idx=I_LEAF)

    return create_mesh_object("TH_Vinayagar_Garland", bm, [m_jas, m_my, m_mo, m_ros, m_leaf])


def build_attributes_object(m_lotus, m_gold, m_ruby, m_modak_dough, m_leaf):
    """
    Builds the sacred hand-held attributes matching REFERENCE/VINAYAGAR.png:
      - Upper Right: Fresh blooming pink Lotus flower (Padma) on green stem
      - Upper Left: Ornate 22K Gold Ankusha (ceremonial goad/axe) with ruby medallion
      - Lower Left: 22K Gold Modaka Pathra bowl overflowing with steamed golden-cream Modakams
    """
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_LOTUS, I_GOLD, I_RUBY, I_MODAK, I_LEAF = range(5)

    # 1. Fresh Pink Lotus Flower (Padma) in Upper Right Hand
    palm_ur = Vector((-0.436, -0.105, 0.945))
    lotus_c = palm_ur + Vector((0.0, -0.02, 0.14))

    # Green Stem passing through hand grip
    stem_pts = [
        (palm_ur + Vector((0.0, 0.0, -0.12)), 0.0055, 0.0055),
        (palm_ur + Vector((0.0, -0.01, 0.00)), 0.0060, 0.0060),
        (lotus_c - Vector((0.0, 0.0, 0.02)), 0.0075, 0.0075),
    ]
    add_curved_tube(bm, uv, stem_pts, segs=8, mat_idx=I_LEAF)

    # Golden Receptacle
    add_smooth_ellipsoid(bm, uv, tuple(lotus_c - Vector((0.0, 0.0, 0.01))), (0.018, 0.018, 0.012), segs=8, rings=5, mat_idx=I_GOLD)

    # Multi-tier blooming pink petals
    tiers = [
        (8, 0.018, 0.048, 0.016, -0.75),
        (8, 0.014, 0.040, 0.014, -0.45),
        (6, 0.009, 0.030, 0.011, -0.20),
    ]
    for count, r_ring, p_len, p_wid, tilt in tiers:
        for k in range(count):
            a = (k / count) * math.tau
            dir_out = Vector((math.cos(a), math.sin(a), 0.0))
            p_pos = lotus_c + dir_out * (r_ring + p_len * 0.35 * abs(math.sin(tilt))) + Vector((0.0, 0.0, p_len * 0.45 * math.cos(tilt)))
            rot_pet = (tilt * math.sin(a), -tilt * math.cos(a), a)
            add_smooth_ellipsoid(bm, uv, tuple(p_pos), (p_wid, 0.004, p_len * 0.50), rot_euler=rot_pet, segs=6, rings=4, mat_idx=I_LOTUS)

    # 2. Golden Ankusha (Temple Goad/Axe) in Upper Left Hand
    palm_ul = Vector((0.436, -0.105, 0.945))
    ank_shaft = [
        (palm_ul + Vector((0.0, 0.0, -0.14)), 0.0065, 0.0065),
        (palm_ul + Vector((0.0, 0.0, -0.06)), 0.0080, 0.0080),
        (palm_ul + Vector((0.0, 0.0, +0.08)), 0.0090, 0.0090),
        (palm_ul + Vector((0.0, 0.0, +0.15)), 0.0140, 0.0140),
        (palm_ul + Vector((0.0, 0.0, +0.22)), 0.0030, 0.0030),  # Top spear point
    ]
    add_curved_tube(bm, uv, ank_shaft, segs=10, mat_idx=I_GOLD)
    hook_pts = [
        (palm_ul + Vector((0.0, 0.0, 0.15)), 0.010, 0.008),
        (palm_ul + Vector((0.035, -0.01, 0.14)), 0.008, 0.007),
        (palm_ul + Vector((0.055, -0.01, 0.10)), 0.006, 0.005),
        (palm_ul + Vector((0.048, -0.01, 0.06)), 0.002, 0.002),
    ]
    add_curved_tube(bm, uv, hook_pts, segs=8, mat_idx=I_GOLD)
    add_smooth_ellipsoid(bm, uv, tuple(palm_ul + Vector((0.0, -0.012, 0.15))), (0.012, 0.006, 0.014), segs=8, rings=5, mat_idx=I_RUBY)

    # 3. Golden Modak Bowl & Steamed Modakams in Lower Left Hand
    bowl_c = Vector((0.325, -0.245, 0.548))
    add_lathe(
        bm, uv,
        [(0.026, 0.000), (0.065, 0.022), (0.092, 0.052), (0.096, 0.062), (0.088, 0.062), (0.056, 0.028), (0.012, 0.018)],
        center=tuple(bowl_c), segs=22, mat_idx=I_GOLD,
        flute_fn=lambda r, z, a: 0.005 * math.cos(8.0 * a) if z > 0.03 else 0.0
    )

    # Heap of delicious steamed golden-cream Modakams
    modak_offsets = [
        (0.000,  0.000, 0.065), (-0.035, -0.024, 0.054), ( 0.035, -0.024, 0.054),
        (0.000, -0.042, 0.052), (-0.028,  0.024, 0.056), ( 0.028,  0.024, 0.056),
        (-0.018, -0.010, 0.082), ( 0.018, -0.010, 0.082), ( 0.000,  0.004, 0.104),
    ]
    for mx, my, mz in modak_offsets:
        add_smooth_ellipsoid(
            bm, uv, tuple(bowl_c + Vector((mx, my, mz))), (0.023, 0.023, 0.026),
            segs=8, rings=6, mat_idx=I_MODAK,
            warp_fn=lambda x, y, z, phi, th: (
                x * (1.0 - 0.40 * max(0.0, z / 0.026)),
                y * (1.0 - 0.40 * max(0.0, z / 0.026)),
                z
            )
        )

    return create_mesh_object("TH_Vinayagar_Attributes", bm, [m_lotus, m_gold, m_ruby, m_modak_dough, m_leaf])


def build_pedestal_and_offerings_object(m_gold, m_lotus, m_ruby):
    """Builds the grand carved Visvapadma double-lotus pedestal, fruit offerings & glowing deepam lamp."""
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_GOLD, I_LOTUS, I_RUBY = 0, 1, 2

    # 1. Stepped Plinth Base
    base_prof = [
        (0.52, 0.00), (0.54, 0.020), (0.50, 0.045), (0.47, 0.065), (0.49, 0.075),
    ]
    add_lathe(bm, uv, base_prof, center=(0, 0, 0), segs=36, mat_idx=I_GOLD)

    # 2. Lower Lotus Tier (Adhopadma - Downward Petals)
    for k in range(24):
        a = (k / 24.0) * math.tau
        px, py = 0.46 * math.cos(a), 0.46 * math.sin(a)
        add_smooth_ellipsoid(
            bm, uv, (px, py, 0.075), (0.035, 0.018, 0.042),
            rot_euler=(0.45 * math.sin(a), -0.45 * math.cos(a), a),
            segs=6, rings=4, mat_idx=I_GOLD
        )

    # 3. Upper Lotus Tier (Urdhvapadma - Upward Pink Lotus Petals)
    add_lathe(
        bm, uv,
        [(0.45, 0.08), (0.48, 0.115), (0.46, 0.145), (0.05, 0.150)],
        center=(0, 0, 0), segs=36, mat_idx=I_GOLD
    )
    for k in range(24):
        a = (k / 24.0) * math.tau + (math.pi / 24.0)
        px, py = 0.47 * math.cos(a), 0.47 * math.sin(a)
        add_smooth_ellipsoid(
            bm, uv, (px, py, 0.135), (0.038, 0.016, 0.046),
            rot_euler=(-0.40 * math.sin(a), 0.40 * math.cos(a), a),
            segs=7, rings=5, mat_idx=I_LOTUS
        )

    # 4. Scattered Rose & Marigold Petals
    rng = np.random.default_rng(333)
    for _ in range(45):
        r_scat = rng.uniform(0.32, 0.46)
        a_scat = rng.uniform(0.0, math.tau)
        scat_p = Vector((r_scat * math.cos(a_scat), r_scat * math.sin(a_scat), 0.155))
        mat_petal = I_LOTUS if rng.uniform() > 0.4 else I_GOLD
        add_smooth_ellipsoid(bm, uv, tuple(scat_p), (0.015, 0.012, 0.003), segs=5, rings=3, mat_idx=mat_petal)

    # 5. Brass Deepam Lamp & Flame
    lamp_c = Vector((0.38, -0.38, 0.155))
    lamp_prof = [
        (0.045, 0.000), (0.050, 0.010), (0.022, 0.025), (0.016, 0.065),
        (0.035, 0.085), (0.055, 0.105), (0.050, 0.105), (0.010, 0.075),
    ]
    add_lathe(bm, uv, lamp_prof, center=tuple(lamp_c), segs=16, mat_idx=I_GOLD)
    flame_c = lamp_c + Vector((0.0, 0.0, 0.118))
    add_smooth_ellipsoid(
        bm, uv, tuple(flame_c), (0.008, 0.008, 0.020),
        segs=8, rings=6, mat_idx=I_RUBY,
        warp_fn=lambda x, y, z, phi, th: (x * (1.0 - z / 0.020), y * (1.0 - z / 0.020), z)
    )

    # 6. Fruit Offerings Plate
    plate_c = Vector((-0.38, -0.36, 0.155))
    add_lathe(
        bm, uv,
        [(0.065, 0.000), (0.095, 0.012), (0.092, 0.018), (0.010, 0.005)],
        center=tuple(plate_c), segs=18, mat_idx=I_GOLD
    )
    for bi in range(3):
        ba = bi * 0.4 - 0.4
        b_pts = [
            (plate_c + Vector((0.04 * math.cos(ba), -0.02 + 0.04 * math.sin(ba), 0.018)), 0.012, 0.010),
            (plate_c + Vector((0.05 * math.cos(ba), 0.04 * math.sin(ba), 0.025)), 0.014, 0.011),
            (plate_c + Vector((0.04 * math.cos(ba), 0.02 + 0.04 * math.sin(ba), 0.020)), 0.010, 0.008),
        ]
        add_curved_tube(bm, uv, b_pts, segs=6, mat_idx=I_GOLD)

    return create_mesh_object("TH_Vinayagar_Pedestal_Offerings", bm, [m_gold, m_lotus, m_ruby])


# ===========================================================================
# 5. Master Assembly Function
# ===========================================================================

def build_hero_vinayagar():
    """Assembles all distinct components of Lord Vinayagar."""
    print("[HERO SCULPT] Initializing Lord Vinayagar Master Assembly...")

    # Build PBR materials
    m_skin = make_skin_material()
    m_gold = make_gold_material("Mat_Hero_Temple_Gold", emit_power=0.12, rough_base=0.18)
    m_halo = make_gold_material("Mat_Hero_Halo_Gold", emit_power=0.35, rough_base=0.22)
    m_dhoti = make_emerald_dhoti_material()
    m_shawl = make_crimson_shawl_material()
    m_modak = make_modak_dough_material()
    m_lotus = make_pink_lotus_material()
    m_ruby = make_ruby_material()
    m_ivory, m_frac = make_ivory_and_fracture_materials()
    m_sclera, m_iris, m_pupil, m_catchlight, m_lash, m_cornea, m_tear = make_eye_materials()
    m_jas, m_my, m_mo, m_ros, m_leaf = make_garland_materials()

    objects = []
    print("  -> 1. Building Head, Kumbha, Trunk & Body...")
    objects.append(build_head_and_body_object(m_skin, m_modak))

    print("  -> 2. Building Almond Eyes & Wet Corneas...")
    objects.append(build_eyes_object(m_sclera, m_iris, m_pupil, m_catchlight, m_lash, m_cornea, m_tear, m_skin))

    print("  -> 3. Building Intact Right Tusk & Fractured Left Tusk (Ekadanta)...")
    objects.append(build_tusks_object(m_ivory, m_frac))

    print("  -> 4. Building Emerald-Green Silk Dhoti (Rounded Folds)...")
    objects.append(build_dhoti_object(m_dhoti))

    print("  -> 5. Building Deep Crimson Silk Shawl...")
    objects.append(build_shawl_object(m_shawl))

    print("  -> 6. Building Royal 22K Gold Kireedam Crown & Radiant Halo...")
    objects.append(build_crown_and_halo_object(m_gold, m_ruby, m_halo))

    print("  -> 7. Building Temple Jewelry, Poonool Cord & Jhumkas...")
    objects.append(build_jewelry_and_poonool_object(m_gold, m_ruby))

    print("  -> 8. Building Multi-Color Pushpamala Flower Garland...")
    objects.append(build_garland_object(m_jas, m_my, m_mo, m_ros, m_leaf))

    print("  -> 9. Building Hand-Held Sacred Attributes (Pink Lotus, Ankusha, Modak Bowl)...")
    objects.append(build_attributes_object(m_lotus, m_gold, m_ruby, m_modak, m_leaf))

    print("  -> 10. Building Grand Visvapadma Double-Lotus Pedestal & Offerings...")
    objects.append(build_pedestal_and_offerings_object(m_gold, m_lotus, m_ruby))

    total_verts = sum(len(o.data.vertices) for o in objects)
    total_polys = sum(len(o.data.polygons) for o in objects)
    print(f"[HERO SCULPT] Complete! Total Objects: {len(objects)}, Vertices: {total_verts}, Polygons: {total_polys}")
    return objects


# ===========================================================================
# 6. Studio Lighting, Cameras & Diagnostic Render Passes
# ===========================================================================

def setup_studio_environment():
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.render.engine = "CYCLES"

    prefs = bpy.context.preferences.addons.get("cycles").preferences
    for ct in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = ct
            prefs.refresh_devices()
            gpu_devs = [d for d in prefs.devices if d.type == ct]
            if gpu_devs:
                for d in prefs.devices:
                    d.use = (d.type == ct)
                scene.cycles.device = "GPU"
                print(f"[CYCLES] GPU Acceleration Enabled ({ct}: {gpu_devs[0].name})")
                break
        except Exception:
            pass

    scene.cycles.samples = 64
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass

    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"

    world = bpy.data.worlds.new("World_Sanctum")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (0.04, 0.025, 0.015, 1.0)
    bg.inputs["Strength"].default_value = 0.65

    light_rig = [
        ("Key_Portrait_Light", (1.6, 2.6, 2.3), 450.0, 0.40, (1.0, 0.92, 0.82)),
        ("Fill_Soft_Light", (-1.8, 3.2, 1.9), 220.0, 0.65, (0.92, 0.94, 1.0)),
        ("Rim_Warm_Backlight", (0.0, 6.2, 2.6), 550.0, 0.35, (1.0, 0.78, 0.38)),
        ("Sanctum_Deepam_Warmth", (0.38, 4.70, 0.90), 95.0, 0.12, (1.0, 0.52, 0.12)),
    ]
    for lname, lpos, lpower, lradius, lcol in light_rig:
        l_data = bpy.data.lights.new(lname, type="POINT")
        l_data.energy = lpower
        l_data.shadow_soft_size = lradius
        l_data.color = lcol
        l_obj = bpy.data.objects.new(lname, l_data)
        l_obj.location = lpos
        bpy.context.collection.objects.link(l_obj)

    cam_body_d = bpy.data.cameras.new("Cam_Vinayagar_FullBody")
    cam_body_d.lens = 72.0
    cam_body = bpy.data.objects.new("Cam_Vinayagar_FullBody", cam_body_d)
    cam_body.location = (0.0, 1.40, 1.46)
    cam_body.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    bpy.context.collection.objects.link(cam_body)

    cam_face_d = bpy.data.cameras.new("Cam_Vinayagar_Face")
    cam_face_d.lens = 85.0
    cam_face = bpy.data.objects.new("Cam_Vinayagar_Face", cam_face_d)
    cam_face.location = (0.0, 3.35, 1.75)
    cam_face.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    bpy.context.collection.objects.link(cam_face)

    return cam_body, cam_face


def render_diagnostic_passes(objects, cam_body, cam_face):
    os.makedirs(RENDERS_DIR, exist_ok=True)
    scene = bpy.context.scene

    clay_mat = bpy.data.materials.new("Mat_Diagnostic_Clay")
    clay_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.75, 0.73, 0.70, 1.0)
    clay_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.55

    # 1. Clay Sculpt Diagnostic Pass
    print("\n[RENDER 1/4] Rendering diag_vinayagar_clay.png...")
    scene.view_layers[0].material_override = clay_mat
    scene.camera = cam_body
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1440
    scene.render.filepath = os.path.join(RENDERS_DIR, "diag_vinayagar_clay.png")
    bpy.ops.render.render(write_still=True)

    # REMOVE clay override completely!
    scene.view_layers[0].material_override = None

    # 2. Skin & Face Close-up Diagnostic Pass
    print("\n[RENDER 2/4] Rendering diag_vinayagar_skin.png...")
    scene.camera = cam_face
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1440
    scene.render.filepath = os.path.join(RENDERS_DIR, "diag_vinayagar_skin.png")
    bpy.ops.render.render(write_still=True)

    # 3. Full-Body Pose Diagnostic Pass
    print("\n[RENDER 3/4] Rendering diag_vinayagar_pose.png...")
    scene.camera = cam_body
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1440
    scene.render.filepath = os.path.join(RENDERS_DIR, "diag_vinayagar_pose.png")
    bpy.ops.render.render(write_still=True)

    # 4. Master 4K Beauty Render matching REFERENCE/VINAYAGAR.png
    print("\n[RENDER 4/4] Rendering beauty_vinayagar_4k.png (2160x2880)...")
    scene.camera = cam_body
    scene.render.resolution_x, scene.render.resolution_y = 2160, 2880
    scene.render.filepath = os.path.join(RENDERS_DIR, "beauty_vinayagar_4k.png")
    bpy.ops.render.render(write_still=True)

    verify_png = os.path.join(ROOT_DIR, "blender", "renders", "verify_vinayagar.png")
    os.makedirs(os.path.dirname(verify_png), exist_ok=True)
    scene.render.filepath = verify_png
    scene.render.resolution_x, scene.render.resolution_y = 1080, 1440
    bpy.ops.render.render(write_still=True)
    print(f"[RENDER COMPLETE] All diagnostic passes saved to {RENDERS_DIR}")


def export_assets(objects):
    os.makedirs(SCENES_DIR, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[EXPORT] Saved master scene to {OUT_BLEND}")

    try:
        bpy.ops.object.select_all(action="DESELECT")
        for o in objects:
            o.select_set(True)
        bpy.context.view_layer.objects.active = objects[0]
        bpy.ops.export_scene.gltf(
            filepath=OUT_GLB,
            use_selection=True,
            export_format="GLB",
            export_apply=True,
        )
        print(f"[EXPORT] Exported GLB to {OUT_GLB}")
    except Exception as e:
        print(f"[WARN] GLB export: {e}")


# ===========================================================================
# 7. Execution Entry Point
# ===========================================================================

def main():
    start_time = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    cam_body, cam_face = setup_studio_environment()
    objects = build_hero_vinayagar()
    render_diagnostic_passes(objects, cam_body, cam_face)
    export_assets(objects)

    elapsed = time.time() - start_time
    print(f"\n=======================================================")
    print(f"[SUCCESS] Hero Lord Vinayagar sculpt completed in {elapsed:.1f}s")
    print(f"=======================================================\n")


if __name__ == "__main__":
    main()
