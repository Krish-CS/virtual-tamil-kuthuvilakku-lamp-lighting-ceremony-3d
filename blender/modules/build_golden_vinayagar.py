"""
build_golden_vinayagar.py
Master Sculpted Photorealistic Painted Vinayagar (Lord Ganesha) & Sanctum Prabhavali
replicating REFERENCE/VINAYAGAR.png in Blender 5.3.

World placement (Blender Z-up):
  Seated atop the raised sanctum altar platform at X = 0.0, Y = 5.08, Z = 0.72..2.22m,
  facing -Y toward the ceremonial hall & Kuthu Vilakku lamp.

Outputs:
  - d:/VILAKU INAUGRAL ANIMATION/blender/modules/golden_vinayagar.glb
  - d:/VILAKU INAUGRAL ANIMATION/blender/renders/verify_vinayagar.png
"""

import math
import os
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT_DIR = r"d:\VILAKU INAUGRAL ANIMATION"
OUT_GLB = os.path.join(ROOT_DIR, "blender", "modules", "golden_vinayagar.glb")
OUT_PNG = os.path.join(ROOT_DIR, "blender", "renders", "verify_vinayagar.png")

SANCTUM_POS = Vector((0.0, 5.08, 0.72))


# ---------------------------------------------------------------------------
# Color Space & Packed Texture Helpers
# ---------------------------------------------------------------------------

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


def pack_img(name, rgb, colorspace="sRGB"):
    h, w, _ = rgb.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True)
    img.colorspace_settings.name = colorspace
    rgb_out = srgb_to_linear(rgb) if colorspace == "sRGB" else np.clip(rgb, 0.0, 1.0)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb_out
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def _new_mat_nodes(name):
    return bpy.data.materials.new(name)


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


# ---------------------------------------------------------------------------
# Procedural Packed PBR Materials
# ---------------------------------------------------------------------------

def make_skin_material():
    """1024x1024 UV-atlas painted pinkish-peach skin with Tilak, trunk ornament, ear coral & palm bindi."""
    sz = 1024
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz

    peach = np.array([0.935, 0.675, 0.555], dtype=np.float32)
    coral = np.array([0.845, 0.425, 0.335], dtype=np.float32)
    deep_coral = np.array([0.755, 0.305, 0.235], dtype=np.float32)
    orange_tilak = np.array([0.95, 0.34, 0.03], dtype=np.float32)
    crimson = np.array([0.74, 0.04, 0.08], dtype=np.float32)
    lid_tint = np.array([0.62, 0.30, 0.25], dtype=np.float32)

    alb = np.broadcast_to(peach[None, None, :], (sz, sz, 3)).copy()
    rough = np.full((sz, sz), 0.42, dtype=np.float32)

    # --- 1. Face Atlas (U: 0.02..0.48, V: 0.52..0.98) ---
    u0 = 0.25
    for sx in (-1.0, 1.0):
        d_cheek = np.sqrt(((u - (u0 + sx * 0.090)) / 0.062) ** 2 + ((v - 0.672) / 0.052) ** 2)
        alb = _blend_layer(alb, 0.64 * np.exp(-d_cheek * d_cheek * 1.5), coral)

        d_eye = np.sqrt(((u - (u0 + sx * 0.056)) / 0.036) ** 2 + ((v - 0.748) / 0.020) ** 2)
        alb = _blend_layer(alb, 0.50 * np.exp(-d_eye * d_eye * 2.2), lid_tint)

    # Forehead Tilak at z = 1.060 .. 1.124 -> v = 0.805 .. 0.876
    u_rel = (u - u0) / 0.027
    v_rel = (v - 0.844) / 0.032
    d_u = np.abs(v_rel - (u_rel * u_rel * 1.18 - 0.62))
    in_u_span = (np.abs(u_rel) < 1.05) & (v_rel < 0.88) & (v_rel > -0.78)
    w_u = 0.16 * (1.0 - 0.30 * np.abs(u_rel))
    tilak_u_mask = np.where(in_u_span, np.clip(1.0 - (d_u - w_u) / 0.08, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, tilak_u_mask, orange_tilak)

    d_flame = np.sqrt(((u - u0) / (0.0064 * np.clip(1.3 - (v - 0.832) * 18.0, 0.28, 1.1))) ** 2 + ((v - 0.850) / 0.024) ** 2)
    alb = _blend_layer(alb, np.clip(1.0 - (d_flame - 0.75) / 0.25, 0.0, 1.0), crimson)

    d_dot = np.sqrt(((u - u0) / 0.0048) ** 2 + ((v - 0.806) / 0.0054) ** 2)
    alb = _blend_layer(alb, np.clip(1.0 - (d_dot - 0.70) / 0.25, 0.0, 1.0), crimson)

    # Delicate start of trunk line on nasal bridge
    d_line_f = _dist_seg(u, v, u0, 0.700, u0, 0.786)
    alb = _blend_layer(alb, np.clip(1.0 - (d_line_f - 0.0009) / 0.0009, 0.0, 1.0), crimson)

    # --- 2. Trunk Atlas (U: 0.02..0.48, V: 0.02..0.48) ---
    in_trunk = (u >= 0.02) & (u <= 0.48) & (v >= 0.02) & (v <= 0.48)
    t_tr = np.clip((0.45 - v) / 0.40, 0.0, 1.0)
    side_tr = np.abs(u - 0.25) / 0.18

    crease = 0.5 + 0.5 * np.sin(t_tr * 26.0 * math.pi)
    trunk_coral = np.where(in_trunk, 0.22 * side_tr + 0.12 * crease * np.clip(side_tr + 0.15, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, trunk_coral, coral)

    tip_mask = np.where(in_trunk, np.clip((t_tr - 0.82) / 0.16, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, 0.74 * tip_mask, deep_coral)

    # Fine delicate crimson ornament line + tiny leaf ticks on upper half of trunk
    d_tr_line = _dist_seg(u, v, 0.25, 0.24, 0.25, 0.445)
    alb = _blend_layer(alb, np.where(in_trunk, np.clip(1.0 - (d_tr_line - 0.0008) / 0.0009, 0.0, 1.0), 0.0), crimson)
    for k in range(9):
        vt = 0.425 - k * 0.020
        for sx in (-1.0, 1.0):
            dtk = _dist_seg(u, v, 0.25, vt, 0.25 + sx * 0.009, vt + 0.005)
            alb = _blend_layer(alb, np.where(in_trunk, np.clip(1.0 - (dtk - 0.0006) / 0.0008, 0.0, 1.0), 0.0), crimson)

    # --- 3. Elephant Ear Atlas (U: 0.52..0.98, V: 0.52..0.98) ---
    in_ear = (u >= 0.52) & (u <= 0.98) & (v >= 0.52) & (v <= 0.98)
    er = np.sqrt(((u - 0.75) / 0.20) ** 2 + ((v - 0.75) / 0.20) ** 2)
    ear_ang = np.arctan2(v - 0.75, u - 0.75)
    vein = 0.5 + 0.5 * np.cos(ear_ang * 7.0)
    ear_pink = np.where(in_ear, np.clip(1.08 - er * 0.96, 0.0, 1.0) * (0.84 + 0.12 * vein), 0.0)
    alb = _blend_layer(alb, ear_pink, deep_coral)

    # --- 4. Abhaya Blessing Palm Sub-Region (U: 0.54..0.76, V: 0.24..0.46) ---
    in_palm = (u >= 0.54) & (u <= 0.76) & (v >= 0.24) & (v <= 0.46)
    d_palm = np.sqrt(((u - 0.65) / 0.080) ** 2 + ((v - 0.35) / 0.080) ** 2)
    alb = _blend_layer(alb, np.where(in_palm, 0.75 * np.exp(-d_palm * d_palm * 1.7), 0.0), coral)
    d_bindi = np.sqrt(((u - 0.65) / 0.011) ** 2 + ((v - 0.35) / 0.011) ** 2)
    alb = _blend_layer(alb, np.where(in_palm, np.clip(1.0 - (d_bindi - 0.65) / 0.25, 0.0, 1.0), 0.0), crimson)

    # --- 5. Body / Belly / Limbs / Foot Gradient Sub-Region (U: 0.78..0.98, V: 0.04..0.46) ---
    in_body = (u >= 0.78) & (u <= 0.98) & (v >= 0.04) & (v <= 0.46)
    vb = np.clip((v - 0.04) / 0.42, 0.0, 1.0)
    alb = _blend_layer(alb, np.where(in_body, 0.42 * (1.0 - vb), 0.0), coral)

    rough = np.where(in_ear, 0.44, rough)
    rough = np.where(in_palm, 0.38, rough)

    orm = np.ones((sz, sz, 3), dtype=np.float32)
    orm[:, :, 0] = 1.0
    orm[:, :, 1] = rough
    orm[:, :, 2] = 0.0

    img_alb = pack_img("Tex_Vinayagar_Skin_Albedo", alb, "sRGB")
    img_orm = pack_img("Tex_Vinayagar_Skin_ORM", orm, "Non-Color")

    mat = _new_mat_nodes("Mat_Vinayagar_Skin")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = img_alb
    ta.extension = "EXTEND"
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    to = nt.nodes.new("ShaderNodeTexImage")
    to.image = img_orm
    to.extension = "EXTEND"
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(to.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    if "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = 0.06
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.42
    bsdf.inputs["Emission Color"].default_value = (*srgb_tuple_to_linear((0.92, 0.58, 0.46)), 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.025
    return mat


def make_silk_material(name, base_col_srgb, sheen_col_srgb, is_dhoti=True):
    """512x512 Emerald-green or Crimson silk texture with woven 24k gold zari border along V > 0.82."""
    sz = 512
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz

    weave = 0.5 + 0.5 * np.sin(u * 140.0 * math.pi) * np.cos(v * 140.0 * math.pi)
    fold_sheen = 0.5 + 0.5 * np.sin(u * 16.0 * math.pi)
    c0 = np.array(base_col_srgb, dtype=np.float32)
    c1 = np.array(sheen_col_srgb, dtype=np.float32)
    alb = c0[None, None, :] * (0.85 + 0.15 * weave[..., None]) + (c1 - c0)[None, None, :] * (0.58 * fold_sheen[..., None])

    gold_zari = np.array([0.88, 0.64, 0.14], dtype=np.float32)
    dark_zari = np.array([0.52, 0.31, 0.05], dtype=np.float32)
    zari_mask = np.clip((v - 0.82) / 0.015, 0.0, 1.0)
    diamond = np.abs(np.sin(u * 28.0 * math.pi) * np.sin((v - 0.82) * 58.0 * math.pi))
    zari_col = dark_zari[None, None, :] + (gold_zari - dark_zari)[None, None, :] * (0.45 + 0.55 * diamond[..., None])
    alb = alb * (1.0 - zari_mask[..., None]) + zari_col * zari_mask[..., None]
    alb = _blend_layer(alb, np.exp(-((v - 0.79) / 0.005) ** 2), gold_zari)

    orm = np.ones((sz, sz, 3), dtype=np.float32)
    orm[:, :, 0] = 1.0
    orm[:, :, 1] = np.clip(0.35 - 0.12 * zari_mask - 0.06 * fold_sheen, 0.18, 0.42)
    orm[:, :, 2] = 0.65 * zari_mask

    h_map = 0.04 * weave + 0.18 * zari_mask * diamond
    nrm = height_to_normal(h_map, strength=1.2)

    tag = "Dhoti" if is_dhoti else "Shawl"
    img_alb = pack_img(f"Tex_Vinayagar_{tag}_Albedo", alb, "sRGB")
    img_orm = pack_img(f"Tex_Vinayagar_{tag}_ORM", orm, "Non-Color")
    img_nrm = pack_img(f"Tex_Vinayagar_{tag}_Normal", nrm, "Non-Color")

    mat = _new_mat_nodes(name)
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
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img_nrm
    nn = nt.nodes.new("ShaderNodeNormalMap")
    nn.inputs["Strength"].default_value = 0.45
    nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
    nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])

    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = 0.30
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25 if not is_dhoti else 0.42
    bsdf.inputs["Emission Color"].default_value = (*srgb_tuple_to_linear(base_col_srgb), 1.0)
    bsdf.inputs["Emission Strength"].default_value = 0.025
    return mat


def make_gold_materials():
    size = 512
    rng = np.random.default_rng(505)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size

    grain1 = np.sin(u * 26.0 * math.pi + np.cos(v * 18.0 * math.pi)) * 0.5
    grain2 = np.cos((u * 14.0 - v * 22.0) * math.pi * 2.0) * 0.5
    wave = 0.5 + 0.5 * np.sin((u * 8.0 + v * 5.0) * math.pi * 2.0)
    micro = rng.normal(0.0, 0.010, (size, size)).astype(np.float32)
    height = 0.07 * grain1 + 0.05 * grain2 + 0.12 * wave + micro

    albedo = np.empty((size, size, 3), dtype=np.float32)
    albedo[:, :, 0] = np.clip(0.94 + 0.05 * wave + micro * 0.2, 0.74, 1.0)
    albedo[:, :, 1] = np.clip(0.68 + 0.09 * wave + micro * 0.2, 0.50, 0.80)
    albedo[:, :, 2] = np.clip(0.14 + 0.04 * wave + micro * 0.12, 0.07, 0.22)

    orm = np.empty((size, size, 3), dtype=np.float32)
    orm[:, :, 0] = 0.96 - 0.08 * np.abs(grain1)
    orm[:, :, 1] = np.clip(0.18 + 0.07 * (1.0 - wave), 0.14, 0.28)
    orm[:, :, 2] = 0.91

    nrm = height_to_normal(height, strength=0.55)
    img_alb = pack_img("Tex_Vinayagar_Gold_Albedo", albedo, "sRGB")
    img_orm = pack_img("Tex_Vinayagar_Gold_ORM", orm, "Non-Color")
    img_nrm = pack_img("Tex_Vinayagar_Gold_Normal", nrm, "Non-Color")

    def build_gold(name, emit_rgb, emit_strength, rough_bias=0.0):
        mat = _new_mat_nodes(name)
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
        if rough_bias != 0.0:
            m = nt.nodes.new("ShaderNodeMath")
            m.operation = "ADD"
            m.inputs[1].default_value = rough_bias
            m.use_clamp = True
            nt.links.new(sep.outputs["Green"], m.inputs[0])
            nt.links.new(m.outputs["Value"], bsdf.inputs["Roughness"])
        else:
            nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img_nrm
        nn = nt.nodes.new("ShaderNodeNormalMap")
        nn.inputs["Strength"].default_value = 0.16
        nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
        nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])

        bsdf.inputs["Emission Color"].default_value = (*srgb_tuple_to_linear(emit_rgb), 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
        return mat

    m_gold = build_gold("Mat_Vinayagar_Gold", (0.96, 0.65, 0.14), 0.14)
    m_halo = build_gold("TH_Prabhavali_AuraGold", (0.98, 0.64, 0.12), 0.28, rough_bias=0.04)
    return m_gold, m_halo


def make_flat_mat(name, base_srgb, rough=0.38, metal=0.0, emit_srgb=None, emit_strength=0.0, coat=0.0):
    mat = _new_mat_nodes(name)
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*srgb_tuple_to_linear(base_srgb), 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if coat > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat
    if emit_srgb and emit_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*srgb_tuple_to_linear(emit_srgb), 1.0)
        bsdf.inputs["Emission Strength"].default_value = emit_strength
    return mat


def create_all_materials():
    m_gold, m_halo = make_gold_materials()
    return {
        "skin": make_skin_material(),
        "gold": m_gold,
        "halo": m_halo,
        "dhoti": make_silk_material("Mat_EmeraldDhoti", (0.08, 0.42, 0.10), (0.45, 0.76, 0.18), is_dhoti=True),
        "shawl": make_silk_material("Mat_CrimsonShawl", (0.50, 0.02, 0.045), (0.72, 0.06, 0.09), is_dhoti=False),
        "nail": make_flat_mat("Mat_NailRed", (0.72, 0.03, 0.07), rough=0.18, coat=0.65),
        "eye_dark": make_flat_mat("Mat_EyeDark", (0.035, 0.015, 0.01), rough=0.06, coat=0.85),
        "eye_white": make_flat_mat("Mat_EyeWhite", (0.96, 0.93, 0.89), rough=0.14),
        "hair": make_flat_mat("Mat_HairDark", (0.08, 0.045, 0.03), rough=0.52),
        "tusk": make_flat_mat("Mat_IvoryTusk", (0.96, 0.92, 0.84), rough=0.22, emit_srgb=(0.96, 0.92, 0.84), emit_strength=0.02),
        "ruby": make_flat_mat("Mat_RubyGem", (0.64, 0.015, 0.07), rough=0.08, metal=0.05, emit_srgb=(0.78, 0.02, 0.08), emit_strength=0.14, coat=0.90),
        "lotus": make_flat_mat("Mat_LotusPink", (0.90, 0.24, 0.42), rough=0.38, emit_srgb=(0.90, 0.24, 0.42), emit_strength=0.02),
        "modak": make_flat_mat("Mat_ModakGold", (0.95, 0.48, 0.02), rough=0.42, emit_srgb=(0.95, 0.48, 0.02), emit_strength=0.01),
        "jasmine": make_flat_mat("Mat_GarlandJasmine", (0.97, 0.95, 0.88), rough=0.46, emit_srgb=(0.97, 0.95, 0.88), emit_strength=0.02),
        "marigold_y": make_flat_mat("Mat_GarlandMarigoldY", (0.96, 0.48, 0.00), rough=0.44, emit_srgb=(0.96, 0.48, 0.00), emit_strength=0.01),
        "marigold_o": make_flat_mat("Mat_GarlandMarigoldO", (0.92, 0.18, 0.00), rough=0.45, emit_srgb=(0.92, 0.18, 0.00), emit_strength=0.01),
        "rose": make_flat_mat("Mat_GarlandRose", (0.58, 0.02, 0.06), rough=0.44, emit_srgb=(0.58, 0.02, 0.06), emit_strength=0.01),
        "leaf": make_flat_mat("Mat_GarlandLeaf", (0.07, 0.34, 0.06), rough=0.52),
    }


# ---------------------------------------------------------------------------
# BMesh Sculpture & Custom Atlas-UV Helpers
# ---------------------------------------------------------------------------

def ensure_uv(bm):
    return bm.loops.layers.uv.verify()


def set_body_skin_uv(faces, uv_layer, z_min=0.14, z_max=0.90):
    dz_span = max(0.01, z_max - z_min)
    for f in faces:
        f.smooth = True
        for lp in f.loops:
            p = lp.vert.co
            t = max(0.0, min(1.0, (p.z - z_min) / dz_span))
            u = 0.88 + 0.07 * math.sin(p.x * 5.0)
            v = 0.06 + 0.38 * t
            lp[uv_layer].uv = (u, v)


def set_face_skin_uv(faces, uv_layer):
    for f in faces:
        f.smooth = True
        for lp in f.loops:
            p = lp.vert.co
            if p.y > -0.02:
                lp[uv_layer].uv = (0.05, 0.56)
            else:
                u = max(0.04, min(0.46, 0.25 + p.x))
                v = max(0.54, min(0.96, 0.56 + ((p.z - 0.84) / 0.36) * 0.38))
                lp[uv_layer].uv = (u, v)


def set_generic_uv(faces, uv_layer, origin=(0, 0, 0), scale=2.0):
    ox, oy, oz = origin
    for f in faces:
        f.smooth = True
        for lp in f.loops:
            p = lp.vert.co
            dx, dy, dz = p.x - ox, p.y - oy, p.z - oz
            u = (0.5 + math.atan2(dx, -dy + 1e-5) / math.tau) % 1.0
            v = (dz * scale) % 0.78
            lp[uv_layer].uv = (u, v)


def add_ellipsoid(bm, uv_layer, center, radii, rot_euler=(0.0, 0.0, 0.0),
                  segs=14, rings=8, mat_idx=0, warp_fn=None, uv_fn=None):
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
    if uv_fn:
        uv_fn(new_f, uv_layer)
    else:
        set_generic_uv(new_f, uv_layer, center)
    return new_f


def add_tube_along_curve(bm, uv_layer, points_radii, segs=12, mat_idx=0,
                         cap_start=True, cap_end=True, profile_fn=None, uv_fn=None, ref_hint=None):
    prev = set(bm.faces)
    rings = []
    n = len(points_radii)
    for i, (pt, rx, ry) in enumerate(points_radii):
        if i == 0:
            tang = (points_radii[1][0] - pt).normalized()
        elif i == n - 1:
            tang = (pt - points_radii[i - 1][0]).normalized()
        else:
            tang = (points_radii[i + 1][0] - points_radii[i - 1][0]).normalized()

        if ref_hint is not None:
            ref = ref_hint
            if abs(tang.dot(ref)) > 0.92:
                ref = Vector((1.0, 0.0, 0.0))
        else:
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
    if uv_fn:
        uv_fn(new_f, uv_layer, rings)
    else:
        set_generic_uv(new_f, uv_layer, tuple(points_radii[0][0]))
    return new_f


def add_lathe_z(bm, uv_layer, profile_rz, center=(0, 0, 0), segs=24, mat_idx=0, flute_fn=None, cap_bottom=True):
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


def sample_catmull(ctrl_pts, samples_per_seg=4):
    """Smooth Catmull-Rom interpolation of (Vector pos, rx, ry) control points."""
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


# ---------------------------------------------------------------------------
# Anatomical Sub-Builders
# ---------------------------------------------------------------------------

def build_hand_with_fingers(bm, uv_layer, palm_center, palm_dir, palm_normal, side_sign,
                            finger_curls, thumb_curl, mat_skin, mat_nail,
                            scale=1.0, use_blessing_palm_uv=False, nail_on_front=False,
                            finger_spread=1.0):
    """Build a realistic sculpted hand with palm + 5 articulated fingers + 5 painted red nails."""
    fwd = palm_dir.normalized()
    nrm = palm_normal.normalized()
    lat = fwd.cross(nrm).normalized()

    rot_m = Matrix((lat, nrm, fwd)).transposed().to_4x4()
    palm_f = add_ellipsoid(
        bm, uv_layer, tuple(palm_center),
        (0.036 * scale, 0.015 * scale, 0.042 * scale),
        segs=12, rings=8, mat_idx=mat_skin,
    )
    for v in {vv for ff in palm_f for vv in ff.verts}:
        v.co = palm_center + (rot_m @ (v.co - palm_center))

    if use_blessing_palm_uv:
        for f in palm_f:
            f.smooth = True
            for lp in f.loops:
                rel = lp.vert.co - palm_center
                if rel.dot(nrm) > -0.002:
                    u_p = 0.65 + (rel.dot(lat) / (0.040 * scale)) * 0.08
                    v_p = 0.35 + (rel.dot(fwd) / (0.042 * scale)) * 0.08
                    lp[uv_layer].uv = (max(0.55, min(0.75, u_p)), max(0.25, min(0.45, v_p)))
                else:
                    lp[uv_layer].uv = (0.88, 0.28)
    else:
        set_body_skin_uv(palm_f, uv_layer, 0.45, 1.05)

    finger_specs = [
        (-0.025 * finger_spread, 0.044, 0.0082),
        (-0.008 * finger_spread, 0.050, 0.0084),
        ( 0.009 * finger_spread, 0.046, 0.0080),
        ( 0.025 * finger_spread, 0.037, 0.0072),
    ]
    for (x_off, f_len, f_rad), (c1, c2, splay) in zip(finger_specs, finger_curls):
        knuckle = palm_center + lat * (x_off * scale) + fwd * (0.034 * scale)
        d0 = (fwd + lat * splay + nrm * (c1 * 0.35)).normalized()
        p1 = knuckle + d0 * (f_len * 0.46 * scale)
        d1 = (d0 + nrm * c1).normalized()
        p2 = p1 + d1 * (f_len * 0.34 * scale)
        d2 = (d1 + nrm * c2).normalized()
        tip = p2 + d2 * (f_len * 0.24 * scale)

        f_faces = add_tube_along_curve(
            bm, uv_layer,
            [(knuckle, f_rad * scale, f_rad * scale),
             (p1, f_rad * 0.90 * scale, f_rad * 0.88 * scale),
             (p2, f_rad * 0.78 * scale, f_rad * 0.76 * scale),
             (tip, f_rad * 0.58 * scale, f_rad * 0.54 * scale)],
            segs=7, mat_idx=mat_skin,
        )
        set_body_skin_uv(f_faces, uv_layer, 0.45, 1.05)

        nail_dir = d2.cross(lat).normalized()
        if nail_on_front:
            nail_pos = tip - d2 * (f_rad * 0.28 * scale) + nrm * (f_rad * 0.48 * scale)
        else:
            nail_pos = tip - d2 * (f_rad * 0.35 * scale) - nail_dir * (f_rad * 0.48 * scale)
        add_ellipsoid(
            bm, uv_layer, tuple(nail_pos),
            (f_rad * 0.56 * scale, f_rad * 0.34 * scale, f_rad * 0.75 * scale),
            segs=6, rings=4, mat_idx=mat_nail,
        )

    th_base = palm_center - lat * (0.030 * scale) - fwd * (0.005 * scale) + nrm * (0.004 * scale)
    th_d0 = (fwd * 0.82 - lat * ((0.30 + thumb_curl[0])) + nrm * thumb_curl[1]).normalized()
    th_p1 = th_base + th_d0 * (0.023 * scale)
    th_d1 = (th_d0 + nrm * thumb_curl[2] + lat * 0.16).normalized()
    th_tip = th_p1 + th_d1 * (0.019 * scale)

    th_faces = add_tube_along_curve(
        bm, uv_layer,
        [(th_base, 0.0105 * scale, 0.010 * scale),
         (th_p1, 0.0085 * scale, 0.0082 * scale),
         (th_tip, 0.0064 * scale, 0.0062 * scale)],
        segs=7, mat_idx=mat_skin,
    )
    set_body_skin_uv(th_faces, uv_layer, 0.45, 1.05)

    th_nail_pos = th_tip - th_d1 * (0.002 * scale) + nrm * (0.0035 * scale)
    add_ellipsoid(
        bm, uv_layer, tuple(th_nail_pos),
        (0.0048 * scale, 0.0036 * scale, 0.0064 * scale),
        segs=5, rings=4, mat_idx=mat_nail,
    )


def build_blooming_lotus(bm, uv_layer, center, mat_lotus, mat_gold, mat_leaf):
    """Blooming upward-cupped multi-petal pink Padma lotus on a curved green stem."""
    cx, cy, cz = center
    add_tube_along_curve(bm, uv_layer, [
        (Vector((cx + 0.016, cy - 0.006, cz - 0.175)), 0.0055, 0.0055),
        (Vector((cx + 0.006, cy - 0.008, cz - 0.095)), 0.0064, 0.0064),
        (Vector((cx, cy, cz - 0.018)), 0.0080, 0.0080),
    ], segs=7, mat_idx=mat_leaf)

    add_ellipsoid(bm, uv_layer, (cx, cy, cz + 0.016), (0.016, 0.016, 0.013), segs=8, rings=5, mat_idx=mat_gold)

    tiers = [
        (8, 0.016, 0.054, 0.018, -0.82, 0.0),
        (8, 0.012, 0.046, 0.015, -0.52, math.pi / 8.0),
        (6, 0.008, 0.036, 0.012, -0.25, 0.18),
    ]
    for count, r_ring, p_len, p_wid, tilt_out, phase in tiers:
        for k in range(count):
            a = (k / count) * math.tau + phase
            dir_out = Vector((math.cos(a), math.sin(a), 0.0))
            p_pos = Vector((
                cx + dir_out.x * (r_ring + p_len * 0.36 * abs(math.sin(tilt_out))),
                cy + dir_out.y * (r_ring + p_len * 0.36 * abs(math.sin(tilt_out))),
                cz + p_len * 0.44 * math.cos(tilt_out),
            ))
            pet_axis = (dir_out * abs(math.sin(tilt_out)) + Vector((0, 0, math.cos(tilt_out)))).normalized()
            tang_a = Vector((-math.sin(a), math.cos(a), 0.0))
            in_nrm = tang_a.cross(pet_axis).normalized()
            rot_p = Matrix((tang_a, in_nrm, pet_axis)).transposed().to_4x4()

            pf = add_ellipsoid(bm, uv_layer, tuple(p_pos), (p_wid, 0.0045, p_len * 0.56), segs=6, rings=5, mat_idx=mat_lotus)
            for v in {vv for ff in pf for vv in ff.verts}:
                v.co = p_pos + (rot_p @ (v.co - p_pos))


def build_ankusha(bm, uv_layer, grip_center, mat_gold, mat_ruby):
    """Carved golden Ankusha (ornate flared temple goad/axe matching VINAYAGAR.png) held in hand."""
    g = Vector(grip_center)
    axis = Vector((0.32, -0.05, 0.94)).normalized()
    side = Vector((0.94, 0.0, -0.32)).normalized()
    fwd = side.cross(axis).normalized()

    # Handle shaft passing directly through curled hand grip
    add_tube_along_curve(bm, uv_layer, [
        (g - axis * 0.105, 0.006, 0.006),
        (g - axis * 0.085, 0.011, 0.011),
        (g + axis * 0.045, 0.0085, 0.0085),
        (g + axis * 0.068, 0.016, 0.016),
        (g + axis * 0.085, 0.010, 0.010),
    ], segs=10, mat_idx=mat_gold)

    # Ornate trapezoidal temple blade (wider flared top crest tapering down to collar)
    head_c = g + axis * 0.132
    rot_h = Matrix((side, fwd, axis)).transposed().to_4x4()
    hf = add_ellipsoid(
        bm, uv_layer, tuple(head_c), (0.048, 0.011, 0.054), segs=12, rings=8, mat_idx=mat_gold,
        warp_fn=lambda x, y, z, phi, th: (x * (0.95 + 0.35 * (z / 0.054)) * (1.0 - 0.15 * abs(z / 0.054)), y, z),
    )
    for v in {vv for ff in hf for vv in ff.verts}:
        v.co = head_c + (rot_h @ (v.co - head_c))

    # Top curved finial peak & side ornate scrolls
    add_ellipsoid(bm, uv_layer, tuple(head_c + axis * 0.056), (0.016, 0.010, 0.016), segs=8, rings=5, mat_idx=mat_gold)
    add_ellipsoid(bm, uv_layer, tuple(head_c + fwd * 0.010), (0.013, 0.006, 0.018), segs=8, rings=5, mat_idx=mat_ruby)
    # Curved goad hook arching cleanly left
    add_tube_along_curve(bm, uv_layer, [
        (head_c - side * 0.025 + axis * 0.020, 0.008, 0.008),
        (head_c - side * 0.050 + axis * 0.038, 0.007, 0.007),
        (head_c - side * 0.064 + axis * 0.010, 0.003, 0.003),
    ], segs=7, mat_idx=mat_gold)


def build_sculpted_ear(bm, uv_layer, sx):
    """Build a pinch-free, organic wide elephant ear (`Shurpaka`) lofted vertically with folded rim."""
    prev = set(bm.faces)
    c_ear = Vector((sx * 0.220, -0.006, 1.028))
    rings = []
    n_u = 16  # horizontal spans from inner root to outer wavy rim
    n_v = 14  # vertical slices from bottom lobe to top folded crest

    for iu in range(n_u):
        tu = iu / (n_u - 1)  # 0 = inner attachment inside head, 1 = outer ear rim
        ring = []
        for iv in range(n_v):
            ang = (iv / n_v) * math.tau
            # Organic elephant ear vertical contour: high flared upper wing, rounded outer edge, tapered bottom lobe
            z_base = 0.135 * math.sin(ang) + 0.025 * math.sin(ang - 0.5) * tu
            x_base = 0.035 + tu * (0.205 + 0.035 * math.cos(ang - 0.4))
            # Soft thickness tapering at rim with subtle rolled outer lip
            thick = 0.018 * math.sin(tu * math.pi * 0.88 + 0.2) + 0.006 * (1.0 - tu)
            # Front/back surface determined by sign around thickness or build double-sided closed lobe:
            # Better: loft closed cross-section at each radial slice? No! Closed tube rings from inner root to outer tip!
            ring.append((tu, ang, x_base, z_base, thick))
        rings.append(ring)

    # Actually, building a closed oval-profile loft along `tu` (from root tu=0 to tip tu=1)
    # puts the single pole at the outer rim tip OR inner root — ZERO pole in the center of the ear bowl!
    # Even cleaner: run `v` around the oval cross-section at each height slice `z` from bottom lobe to top crest!
    bm_rings = []
    n_z = 14
    n_ring = 18
    for iz in range(1, n_z):
        tz = iz / n_z  # 0 = bottom lobe, 1 = top crest
        phi = -math.pi * 0.5 + math.pi * tz
        cp = math.cos(phi)
        z_local = 0.138 * math.sin(phi)
        # Ear width varies with height (wider at upper middle, narrower at bottom lobe)
        w_half = (0.125 + 0.032 * math.sin(phi + 0.4)) * cp
        ring = []
        for ir in range(n_ring):
            th = (ir / n_ring) * math.tau
            x_l = sx * w_half * math.cos(th)
            # Gentle concave bowl on front (-Y) and rolled outer rim
            r_x = abs(math.cos(th))
            y_l = 0.020 * math.sin(th) + 0.014 * (1.0 - r_x * r_x) * cp
            # Slight backward sweep as ear flares outward
            y_l += 0.028 * max(0.0, x_l * sx / 0.14)
            p = c_ear + Vector((x_l, y_l, z_local))
            ring.append(bm.verts.new(p))
        bm_rings.append(ring)

    v_bot = bm.verts.new(c_ear + Vector((0.0, 0.012, -0.140)))
    v_top = bm.verts.new(c_ear + Vector((sx * 0.02, 0.015, 0.142)))
    for ir in range(n_ring):
        irn = (ir + 1) % n_ring
        bm.faces.new((v_bot, bm_rings[0][irn], bm_rings[0][ir])).material_index = 0
        bm.faces.new((v_top, bm_rings[-1][ir], bm_rings[-1][irn])).material_index = 0
    for iz in range(len(bm_rings) - 1):
        r0, r1 = bm_rings[iz], bm_rings[iz + 1]
        for ir in range(n_ring):
            irn = (ir + 1) % n_ring
            bm.faces.new((r0[ir], r0[irn], r1[irn], r1[ir])).material_index = 0

    new_f = [f for f in bm.faces if f not in prev]
    bmesh.ops.recalc_face_normals(bm, faces=new_f)
    for f in new_f:
        f.smooth = True
        for lp in f.loops:
            rel = lp.vert.co - c_ear
            if rel.y < 0.022:
                u_e = 0.75 + (rel.x * sx / 0.16) * 0.18
                v_e = 0.75 + (rel.z / 0.15) * 0.18
                lp[uv_layer].uv = (max(0.54, min(0.96, u_e)), max(0.54, min(0.96, v_e)))
            else:
                lp[uv_layer].uv = (0.94, 0.94)
    return new_f


def add_garland_blossom(bm, uv_layer, pos, normal_dir, kind, mat_idx, scale=1.0):
    p = Vector(pos)
    n = Vector(normal_dir).normalized()
    up = Vector((0, 0, 1)) if abs(n.z) < 0.90 else Vector((1, 0, 0))
    t1 = n.cross(up).normalized()
    t2 = n.cross(t1).normalized()

    if kind == "leaf":
        rot_m = Matrix((t1, n, t2)).transposed().to_4x4()
        lf = add_ellipsoid(bm, uv_layer, tuple(p), (0.022 * scale, 0.004 * scale, 0.036 * scale), segs=6, rings=4, mat_idx=mat_idx)
        for v in {vv for ff in lf for vv in ff.verts}:
            v.co = p + (rot_m @ (v.co - p))
        return

    if kind == "jasmine":
        for k in range(3):
            a = (k / 3.0) * math.tau + 0.5
            off = (t1 * math.cos(a) + t2 * math.sin(a)) * (0.015 * scale)
            add_ellipsoid(bm, uv_layer, tuple(p + off + n * (0.007 * scale)), (0.012 * scale, 0.012 * scale, 0.016 * scale), segs=5, rings=4, mat_idx=mat_idx)
        return

    n_petals = 6 if kind == "marigold" else 4
    r_outer = 0.023 * scale
    add_ellipsoid(bm, uv_layer, tuple(p + n * (0.008 * scale)), (0.017 * scale, 0.017 * scale, 0.015 * scale), segs=6, rings=4, mat_idx=mat_idx)
    for k in range(n_petals):
        a = (k / n_petals) * math.tau
        off = (t1 * math.cos(a) + t2 * math.sin(a)) * r_outer
        add_ellipsoid(bm, uv_layer, tuple(p + off + n * (0.004 * scale)), (0.013 * scale, 0.013 * scale, 0.011 * scale), segs=5, rings=3, mat_idx=mat_idx)


# ---------------------------------------------------------------------------
# Main Vinayagar Builder (`TH_Golden_Vinayagar`)
# ---------------------------------------------------------------------------

def build_golden_vinayagar(mats):
    bm = bmesh.new()
    uv = ensure_uv(bm)

    mat_order = [
        mats["skin"], mats["gold"], mats["dhoti"], mats["shawl"],
        mats["nail"], mats["eye_dark"], mats["eye_white"], mats["hair"],
        mats["tusk"], mats["ruby"], mats["lotus"], mats["modak"],
        mats["jasmine"], mats["marigold_y"], mats["marigold_o"], mats["rose"], mats["leaf"],
    ]
    I_SKIN, I_GOLD, I_DHOTI, I_SHAWL, I_NAIL, I_EYE_D, I_EYE_W, I_HAIR, I_TUSK, I_RUBY, I_LOTUS, I_MODAK, I_JASMINE, I_MAR_Y, I_MAR_O, I_ROSE, I_LEAF = range(17)

    # --- 1. Ornate Carved Golden Peetha Pedestal (Z = 0.00 .. 0.145) ---
    peetha_prof = [
        (0.46, 0.00), (0.48, 0.018), (0.45, 0.042), (0.40, 0.068),
        (0.42, 0.095), (0.45, 0.125), (0.42, 0.145), (0.04, 0.148),
    ]
    add_lathe_z(
        bm, uv, peetha_prof, center=(0, 0, 0), segs=32, mat_idx=I_GOLD,
        flute_fn=lambda r, z, a: 0.014 * abs(math.cos(10.0 * a)) if 0.03 <= z <= 0.125 else 0.0,
    )
    for k in range(24):
        a = (k / 24.0) * math.tau
        add_ellipsoid(bm, uv, (math.cos(a) * 0.445, math.sin(a) * 0.445, 0.128), (0.020, 0.016, 0.015), segs=6, rings=4, mat_idx=I_GOLD)

    # --- 2. Seated Cross-Legged Emerald-Green Silk Dhoti (Z = 0.145..0.42) ---
    hip_f = add_ellipsoid(bm, uv, (0.0, 0.02, 0.26), (0.31, 0.21, 0.12), segs=18, rings=9, mat_idx=I_DHOTI)
    for f in hip_f:
        for lp in f.loops:
            lp[uv].uv = (lp[uv].uv[0], 0.35)

    for sx in (-1.0, 1.0):
        knee_pts = [
            (Vector((sx * 0.12, 0.02, 0.31)), 0.115, 0.105),
            (Vector((sx * 0.27, -0.07, 0.28)), 0.110, 0.100),
            (Vector((sx * 0.30, -0.17, 0.24)), 0.098, 0.088),
            (Vector((sx * 0.16, -0.22, 0.20)), 0.082, 0.070),
            (Vector((sx * 0.04, -0.21, 0.19)), 0.064, 0.056),
        ]
        def dhoti_uv(faces, uv_l, rings):
            nr = len(rings)
            for r_i, ring in enumerate(rings):
                t = r_i / max(1, nr - 1)
                v_zari = 0.25 + 0.55 * t if t < 0.78 else 0.84 + 0.13 * ((t - 0.78) / 0.22)
                for s_i, vtx in enumerate(ring):
                    for lp in vtx.link_loops:
                        if lp.face in faces:
                            lp[uv_l].uv = (s_i / len(ring), v_zari)
            for f in faces:
                f.smooth = True
        add_tube_along_curve(
            bm, uv, knee_pts, segs=18, mat_idx=I_DHOTI,
            profile_fn=lambda t, ang: 1.0 + 0.065 * math.sin(ang * 9.0 + t * 5.0),
            uv_fn=dhoti_uv,
        )

    pleat_f = add_ellipsoid(bm, uv, (0.01, -0.195, 0.215), (0.062, 0.036, 0.078), segs=10, rings=7, mat_idx=I_DHOTI,
                            warp_fn=lambda x, y, z, phi, th: (x, y - 0.008 * abs(math.cos(x * 70.0)), z))
    for f in pleat_f:
        for lp in f.loops:
            p = lp.vert.co
            lp[uv].uv = (0.5 + p.x * 4.0, 0.88 if p.z < 0.18 else 0.42)

    # Gold zari ankle cuff framing the right shin above the anklet
    add_ellipsoid(bm, uv, (-0.082, -0.192, 0.228), (0.056, 0.052, 0.014), rot_euler=(0.15, 0.0, 0.16), segs=12, rings=5, mat_idx=I_GOLD)

    # --- 3. Bare Right Foot (`-X`) + 5 Toes + Red Nails + Gold Anklet ---
    foot_c = Vector((-0.076, -0.245, 0.172))
    foot_f = add_ellipsoid(
        bm, uv, tuple(foot_c), (0.050, 0.068, 0.025),
        rot_euler=(0.08, 0.0, 0.16), segs=12, rings=7, mat_idx=I_SKIN,
        warp_fn=lambda x, y, z, phi, th: (x * (1.10 if y < 0 else 0.85), y, max(-0.022, z)),
    )
    set_body_skin_uv(foot_f, uv, 0.14, 0.30)

    toe_specs = [
        (0.027, -0.068, 0.0132, 0.025),
        (0.009, -0.071, 0.0100, 0.022),
        (-0.007, -0.068, 0.0092, 0.020),
        (-0.023, -0.063, 0.0084, 0.018),
        (-0.037, -0.055, 0.0076, 0.015),
    ]
    rot_foot = Matrix.Rotation(0.16, 4, "Z")
    for tx, ty, tr, tlen in toe_specs:
        t_base = foot_c + (rot_foot @ Vector((tx, ty + tlen * 0.35, -0.005)))
        t_tip = foot_c + (rot_foot @ Vector((tx, ty - tlen * 0.65, -0.008)))
        tf = add_tube_along_curve(bm, uv, [(t_base, tr, tr * 0.90), (t_tip, tr * 0.84, tr * 0.74)], segs=7, mat_idx=I_SKIN)
        set_body_skin_uv(tf, uv, 0.14, 0.30)
        add_ellipsoid(bm, uv, tuple(t_tip + Vector((0.0, 0.003, tr * 0.60))), (tr * 0.68, tr * 0.80, tr * 0.30), segs=5, rings=4, mat_idx=I_NAIL)

    anklet_c = Vector((-0.082, -0.205, 0.208))
    for k in range(12):
        a = (k / 12.0) * math.tau
        ap = anklet_c + Vector((0.045 * math.cos(a), 0.043 * math.sin(a), -0.008 * math.sin(a)))
        add_ellipsoid(bm, uv, tuple(ap), (0.010, 0.010, 0.010), segs=5, rings=4, mat_idx=I_GOLD)

    # --- 4. Rotund Torso, Belly, Udarabandha & Ornate Hara Necklaces ---
    def belly_warp(x, y, z, phi, th):
        if y < 0:
            y *= 1.15
        d_nav = math.sqrt((x / 0.022) ** 2 + ((z + 0.04) / 0.022) ** 2)
        if y < -0.10 and d_nav < 1.2:
            y += 0.012 * math.exp(-d_nav * d_nav * 2.0)
        return x, y, z

    belly_f = add_ellipsoid(bm, uv, (0.0, 0.0, 0.56), (0.245, 0.205, 0.215), segs=22, rings=12, mat_idx=I_SKIN, warp_fn=belly_warp)
    set_body_skin_uv(belly_f, uv, 0.34, 0.80)

    chest_f = add_ellipsoid(bm, uv, (0.0, 0.01, 0.77), (0.225, 0.165, 0.125), segs=18, rings=9, mat_idx=I_SKIN)
    set_body_skin_uv(chest_f, uv, 0.64, 0.90)

    belt_pts = [
        (Vector((0.242 * math.cos(a), 0.218 * math.sin(a) - (0.022 if math.sin(a) < 0 else 0.0), 0.375)), 0.018, 0.022)
        for a in [k / 20.0 * math.tau for k in range(21)]
    ]
    add_tube_along_curve(bm, uv, belt_pts, segs=7, mat_idx=I_GOLD, cap_start=False, cap_end=False)
    add_ellipsoid(bm, uv, (0.0, -0.238, 0.375), (0.032, 0.014, 0.026), segs=8, rings=5, mat_idx=I_GOLD)
    add_ellipsoid(bm, uv, (0.0, -0.248, 0.375), (0.014, 0.008, 0.018), segs=7, rings=5, mat_idx=I_RUBY)

    # Two rich Hara temple necklaces sitting cleanly ABOVE chest & belly surface
    for r_scale, z_top, z_dip, thk, r_size, y_push in [
        (1.04, 0.845, 0.058, 0.015, 0.014, -0.028),
        (1.25, 0.805, 0.132, 0.014, 0.017, -0.036),
    ]:
        n_pts = []
        for k in range(19):
            a = -math.pi * 0.5 + (k / 18.0 - 0.5) * math.pi * 1.15
            rx, ry = 0.140 * r_scale, 0.155 * r_scale
            arc_c = math.cos((k / 18.0 - 0.5) * math.pi)
            z_cur = z_top - z_dip * arc_c
            y_cur = ry * math.sin(a) + y_push * arc_c
            n_pts.append((Vector((rx * math.cos(a), y_cur, z_cur)), thk, thk * 0.85))
        add_tube_along_curve(bm, uv, n_pts, segs=7, mat_idx=I_GOLD)
        for k in range(3, 16, 2):
            bp = n_pts[k][0] + Vector((0.0, -0.006, -0.013))
            add_ellipsoid(bm, uv, tuple(bp), (0.008, 0.007, 0.010), segs=5, rings=4, mat_idx=I_GOLD)
        p_pos = n_pts[len(n_pts) // 2][0] + Vector((0.0, -0.012, -0.018))
        add_ellipsoid(bm, uv, tuple(p_pos), (r_size * 1.4, 0.011, r_size * 1.7), segs=8, rings=5, mat_idx=I_GOLD)
        add_ellipsoid(bm, uv, tuple(p_pos + Vector((0.0, -0.009, 0.0))), (r_size * 0.85, 0.006, r_size * 1.1), segs=7, rings=5, mat_idx=I_RUBY)

    # --- 5. Crimson-Red Silk Shoulder Shawl (`Angavastram`) Draped Wide Behind Arms & Hips ---
    for sx in (-1.0, 1.0):
        shawl_pts = sample_catmull([
            (Vector((sx * 0.15, 0.09, 0.84)), 0.022, 0.090),
            (Vector((sx * 0.27, 0.06, 0.72)), 0.024, 0.112),
            (Vector((sx * 0.34, 0.03, 0.50)), 0.026, 0.128),
            (Vector((sx * 0.38, -0.01, 0.30)), 0.026, 0.140),
            (Vector((sx * 0.42, -0.05, 0.16)), 0.022, 0.152),
        ], samples_per_seg=3)
        def shawl_uv(faces, uv_l, rings):
            nr = len(rings)
            for r_i, ring in enumerate(rings):
                t = r_i / max(1, nr - 1)
                v_sh = 0.18 + 0.60 * t if t < 0.82 else 0.84 + 0.13 * ((t - 0.82) / 0.18)
                for s_i, vtx in enumerate(ring):
                    for lp in vtx.link_loops:
                        if lp.face in faces:
                            lp[uv_l].uv = (s_i / len(ring), v_sh)
            for f in faces:
                f.smooth = True
        add_tube_along_curve(
            bm, uv, shawl_pts, segs=12, mat_idx=I_SHAWL,
            profile_fn=lambda t, ang: 1.0 + 0.12 * math.sin(ang * 6.0),
            uv_fn=shawl_uv,
        )

    # --- 6. Elephant Head, Kumbha Brow, Almond Eyes, Pinch-Free Ears, Tusks & Trunk ---
    head_f = add_ellipsoid(
        bm, uv, (0.0, -0.02, 1.00), (0.155, 0.162, 0.162),
        segs=24, rings=14, mat_idx=I_SKIN,
        warp_fn=lambda x, y, z, phi, th: (x * (1.06 if (y < 0 and z < 0.0) else 1.0), y, z),
    )
    set_face_skin_uv(head_f, uv)

    for sx in (-1.0, 1.0):
        brow_f = add_ellipsoid(bm, uv, (sx * 0.056, -0.045, 1.112), (0.078, 0.096, 0.068), segs=10, rings=7, mat_idx=I_SKIN)
        set_face_skin_uv(brow_f, uv)

    # Gentle, expressive almond eyes + sweeping arched eyebrows
    for sx in (-1.0, 1.0):
        ex, ey, ez = sx * 0.057, -0.160, 1.016
        add_ellipsoid(bm, uv, (ex, ey, ez), (0.025, 0.011, 0.0095), rot_euler=(0.0, 0.0, -sx * 0.20), segs=10, rings=6, mat_idx=I_EYE_W)
        add_ellipsoid(bm, uv, (ex * 0.98, ey - 0.0055, ez), (0.0145, 0.0085, 0.0105), rot_euler=(0.0, 0.0, -sx * 0.18), segs=10, rings=6, mat_idx=I_EYE_D)
        add_ellipsoid(bm, uv, (ex - 0.004, ey - 0.012, ez + 0.003), (0.0028, 0.0018, 0.0028), segs=5, rings=4, mat_idx=I_EYE_W)
        # Upper & subtle lower lash line
        add_tube_along_curve(bm, uv, [
            (Vector((ex - sx * 0.027, ey + 0.003, ez - 0.001)), 0.0035, 0.0035),
            (Vector((ex, ey - 0.007, ez + 0.010)), 0.0042, 0.0034),
            (Vector((ex + sx * 0.028, ey + 0.005, ez + 0.003)), 0.0030, 0.0030),
        ], segs=6, mat_idx=I_EYE_D)
        # Bold graceful arched eyebrow
        add_tube_along_curve(bm, uv, sample_catmull([
            (Vector((sx * 0.026, -0.167, 1.044)), 0.0044, 0.0034),
            (Vector((sx * 0.062, -0.156, 1.059)), 0.0048, 0.0036),
            (Vector((sx * 0.104, -0.125, 1.038)), 0.0022, 0.0020),
        ], samples_per_seg=3), segs=6, mat_idx=I_EYE_D)

        for c_i in range(3):
            add_ellipsoid(bm, uv, (sx * (0.140 + c_i * 0.004), -0.052 + c_i * 0.018, 1.102 - c_i * 0.018),
                          (0.014, 0.016, 0.015), segs=6, rings=5, mat_idx=I_HAIR)

    # Pinch-free wide fan elephant ears
    for sx in (-1.0, 1.0):
        build_sculpted_ear(bm, uv, sx)

    # Short smooth pearly-white ivory tusks
    for sx in (-1.0, 1.0):
        add_tube_along_curve(bm, uv, [
            (Vector((sx * 0.060, -0.146, 0.945)), 0.018, 0.018),
            (Vector((sx * 0.076, -0.184, 0.916)), 0.013, 0.013),
            (Vector((sx * 0.083, -0.205, 0.905)), 0.005, 0.005),
        ], segs=9, mat_idx=I_TUSK)

    # Smooth S-curved rosy trunk seamlessly emerging from face bridge
    trunk_pts = sample_catmull([
        (Vector((0.000, -0.105, 1.005)), 0.062, 0.060),
        (Vector((0.000, -0.195, 0.935)), 0.048, 0.048),
        (Vector((0.006, -0.238, 0.855)), 0.039, 0.039),
        (Vector((0.034, -0.246, 0.798)), 0.033, 0.033),
        (Vector((0.086, -0.238, 0.778)), 0.027, 0.027),
        (Vector((0.128, -0.224, 0.798)), 0.021, 0.021),
        (Vector((0.132, -0.212, 0.834)), 0.016, 0.016),
    ], samples_per_seg=3)
    def trunk_uv(faces, uv_l, rings):
        nr = len(rings)
        for r_i, ring in enumerate(rings):
            t = r_i / max(1, nr - 1)
            v_tr = 0.45 - t * 0.40
            ns = len(ring)
            for s_i, vtx in enumerate(ring):
                ang = (s_i / ns) * math.tau
                if ang > math.pi:
                    ang -= math.tau
                u_tr = 0.25 + (ang / math.pi) * 0.18
                for lp in vtx.link_loops:
                    if lp.face in faces:
                        lp[uv_l].uv = (max(0.03, min(0.47, u_tr)), max(0.03, min(0.47, v_tr)))
        for f in faces:
            f.smooth = True

    add_tube_along_curve(
        bm, uv, trunk_pts, segs=18, mat_idx=I_SKIN,
        uv_fn=trunk_uv, ref_hint=Vector((0.0, -1.0, 0.0)),
    )

    # --- 7. Ornate 24k Gold Kiritamakuta Crown + Ruby + Semicircular Crown Halo ---
    crown_prof = [
        (0.146, 1.132), (0.162, 1.160), (0.148, 1.198),
        (0.128, 1.228), (0.134, 1.248), (0.106, 1.284),
        (0.094, 1.314), (0.100, 1.334), (0.068, 1.372),
        (0.048, 1.400), (0.022, 1.432), (0.003, 1.462),
    ]
    add_lathe_z(
        bm, uv, crown_prof, center=(0.0, -0.02, 0.0), segs=28, mat_idx=I_GOLD,
        flute_fn=lambda r, z, a: 0.008 * math.cos(16.0 * a),
    )

    for z_ring, r_ring in [(1.150, 0.159), (1.238, 0.131), (1.324, 0.097)]:
        ring_pts = [(Vector((r_ring * math.cos(k / 24.0 * math.tau), -0.02 + r_ring * math.sin(k / 24.0 * math.tau), z_ring)), 0.010, 0.009) for k in range(25)]
        add_tube_along_curve(bm, uv, ring_pts, segs=6, mat_idx=I_GOLD, cap_start=False, cap_end=False)

    # Carved lotus-petal crown filigree arches around lower tier
    for k in range(12):
        a = (k / 12.0) * math.tau
        px = 0.156 * math.cos(a)
        py = -0.02 + 0.156 * math.sin(a)
        add_ellipsoid(bm, uv, (px, py, 1.175), (0.016, 0.012, 0.022), rot_euler=(0.0, 0.0, a + math.pi * 0.5), segs=6, rings=4, mat_idx=I_GOLD)

    add_ellipsoid(bm, uv, (0.0, -0.172, 1.180), (0.026, 0.013, 0.034), segs=10, rings=7, mat_idx=I_GOLD)
    add_ellipsoid(bm, uv, (0.0, -0.181, 1.180), (0.017, 0.010, 0.025), segs=10, rings=7, mat_idx=I_RUBY)

    halo_cz, halo_cy, halo_r = 1.18, 0.045, 0.222
    halo_arc = [
        (Vector((halo_r * math.cos(a), halo_cy, halo_cz + halo_r * math.sin(a))), 0.018, 0.012)
        for a in [math.pi * (-0.06 + 1.12 * (k / 24.0)) for k in range(25)]
    ]
    add_tube_along_curve(bm, uv, halo_arc, segs=7, mat_idx=I_GOLD)
    for k in range(19):
        a = math.pi * (-0.03 + 1.06 * (k / 18.0))
        px, pz = (halo_r + 0.020) * math.cos(a), halo_cz + (halo_r + 0.020) * math.sin(a)
        add_ellipsoid(bm, uv, (px, halo_cy, pz), (0.016, 0.009, 0.022), rot_euler=(0.0, a - math.pi * 0.5, 0.0), segs=6, rings=5, mat_idx=I_GOLD)
        bx, bz = (halo_r + 0.040) * math.cos(a), halo_cz + (halo_r + 0.040) * math.sin(a)
        add_ellipsoid(bm, uv, (bx, halo_cy, bz), (0.007, 0.007, 0.007), segs=5, rings=4, mat_idx=I_GOLD)

    # --- 8. Four Smoothly Curved Sculpted Arms, Hands & Attributes ---
    # A. Viewer-Left Upper (`-X`): Smooth arm + armlet + bangles + lotus grip
    ul_arm = add_tube_along_curve(bm, uv, sample_catmull([
        (Vector((-0.19, 0.01, 0.79)), 0.054, 0.052),
        (Vector((-0.32, -0.02, 0.70)), 0.046, 0.046),
        (Vector((-0.38, -0.05, 0.77)), 0.041, 0.041),
        (Vector((-0.41, -0.09, 0.87)), 0.035, 0.035),
    ], samples_per_seg=3), segs=10, mat_idx=I_SKIN)
    set_body_skin_uv(ul_arm, uv, 0.60, 0.95)
    for bz in (0.858, 0.875):
        add_ellipsoid(bm, uv, (-0.41, -0.09, bz), (0.041, 0.041, 0.011), segs=10, rings=5, mat_idx=I_GOLD)

    build_hand_with_fingers(
        bm, uv,
        palm_center=Vector((-0.416, -0.104, 0.918)),
        palm_dir=Vector((0.06, -0.08, 1.0)),
        palm_normal=Vector((0.75, -0.65, 0.08)),
        side_sign=-1.0,
        finger_curls=[(-0.95, -1.15, -0.03), (-1.05, -1.25, 0.0), (-1.05, -1.25, 0.02), (-0.95, -1.15, 0.04)],
        thumb_curl=(-0.35, 0.65, 0.55),
        mat_skin=I_SKIN, mat_nail=I_NAIL, scale=1.0, nail_on_front=True,
    )
    build_blooming_lotus(bm, uv, (-0.412, -0.122, 1.040), I_LOTUS, I_GOLD, I_LEAF)

    # B. Viewer-Right Upper (`+X`): Smooth arm + bangles + Ankusha held directly in palm
    ur_arm = add_tube_along_curve(bm, uv, sample_catmull([
        (Vector((0.19, 0.01, 0.79)), 0.054, 0.052),
        (Vector((0.32, -0.02, 0.70)), 0.046, 0.046),
        (Vector((0.38, -0.05, 0.77)), 0.041, 0.041),
        (Vector((0.41, -0.09, 0.87)), 0.035, 0.035),
    ], samples_per_seg=3), segs=10, mat_idx=I_SKIN)
    set_body_skin_uv(ur_arm, uv, 0.60, 0.95)
    for bz in (0.858, 0.875):
        add_ellipsoid(bm, uv, (0.41, -0.09, bz), (0.041, 0.041, 0.011), segs=10, rings=5, mat_idx=I_GOLD)

    build_hand_with_fingers(
        bm, uv,
        palm_center=Vector((0.416, -0.104, 0.918)),
        palm_dir=Vector((-0.06, -0.08, 1.0)),
        palm_normal=Vector((-0.75, -0.65, 0.08)),
        side_sign=1.0,
        finger_curls=[(-0.95, -1.15, -0.03), (-1.05, -1.25, 0.0), (-1.05, -1.25, 0.02), (-0.95, -1.15, 0.04)],
        thumb_curl=(-0.35, 0.65, 0.55),
        mat_skin=I_SKIN, mat_nail=I_NAIL, scale=1.0, nail_on_front=True,
    )
    build_ankusha(bm, uv, (0.416, -0.118, 0.925), I_GOLD, I_RUBY)

    # C. Viewer-Left Lower (`-X`): Smooth arm + Open Blessing Palm (`Abhaya Mudra`)
    ll_arm = add_tube_along_curve(bm, uv, sample_catmull([
        (Vector((-0.20, 0.00, 0.72)), 0.050, 0.048),
        (Vector((-0.29, -0.05, 0.57)), 0.043, 0.042),
        (Vector((-0.27, -0.13, 0.53)), 0.039, 0.039),
        (Vector((-0.245, -0.205, 0.59)), 0.035, 0.035),
    ], samples_per_seg=3), segs=10, mat_idx=I_SKIN)
    set_body_skin_uv(ll_arm, uv, 0.48, 0.78)
    for bz in (0.585, 0.602):
        add_ellipsoid(bm, uv, (-0.245, -0.208, bz), (0.040, 0.040, 0.011), segs=10, rings=5, mat_idx=I_GOLD)

    build_hand_with_fingers(
        bm, uv,
        palm_center=Vector((-0.245, -0.220, 0.662)),
        palm_dir=Vector((0.0, 0.02, 1.0)),
        palm_normal=Vector((0.0, -1.0, 0.02)),
        side_sign=-1.0,
        finger_curls=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -0.01)],
        thumb_curl=(-0.05, 0.05, 0.05),
        mat_skin=I_SKIN, mat_nail=I_NAIL, scale=1.10, use_blessing_palm_uv=True, nail_on_front=True,
        finger_spread=0.88,
    )

    # D. Viewer-Right Lower (`+X`): Smooth arm + Bowl Heaped with Rich Golden Modaks
    lr_arm = add_tube_along_curve(bm, uv, sample_catmull([
        (Vector((0.20, 0.00, 0.72)), 0.050, 0.048),
        (Vector((0.30, -0.05, 0.56)), 0.043, 0.042),
        (Vector((0.31, -0.11, 0.49)), 0.039, 0.039),
        (Vector((0.30, -0.175, 0.505)), 0.035, 0.035),
    ], samples_per_seg=3), segs=10, mat_idx=I_SKIN)
    set_body_skin_uv(lr_arm, uv, 0.45, 0.78)
    for bz in (0.498, 0.514):
        add_ellipsoid(bm, uv, (0.30, -0.175, bz), (0.039, 0.039, 0.011), rot_euler=(0.35, 0.0, 0.0), segs=10, rings=5, mat_idx=I_GOLD)

    build_hand_with_fingers(
        bm, uv,
        palm_center=Vector((0.308, -0.215, 0.518)),
        palm_dir=Vector((0.02, -0.95, 0.30)),
        palm_normal=Vector((0.0, 0.28, 0.96)),
        side_sign=1.0,
        finger_curls=[(-0.55, -0.65, -0.04), (-0.58, -0.68, 0.0), (-0.58, -0.68, 0.03), (-0.55, -0.62, 0.06)],
        thumb_curl=(-0.25, 0.30, 0.25),
        mat_skin=I_SKIN, mat_nail=I_NAIL, scale=1.04, nail_on_front=True,
    )

    bowl_c = (0.312, -0.222, 0.528)
    add_lathe_z(bm, uv, [
        (0.022, 0.000), (0.058, 0.018), (0.084, 0.044), (0.088, 0.052),
        (0.082, 0.052), (0.052, 0.024), (0.010, 0.016),
    ], center=bowl_c, segs=18, mat_idx=I_GOLD)

    modak_offsets = [
        (0.000,  0.000, 0.055), (-0.032, -0.022, 0.046), ( 0.032, -0.022, 0.046),
        (0.000, -0.038, 0.044), (-0.026,  0.022, 0.048), ( 0.026,  0.022, 0.048),
        (-0.015, -0.008, 0.072), ( 0.016, -0.008, 0.072), ( 0.000,  0.002, 0.092),
    ]
    for mx, my, mz in modak_offsets:
        add_ellipsoid(
            bm, uv, (bowl_c[0] + mx, bowl_c[1] + my, bowl_c[2] + mz), (0.021, 0.021, 0.024),
            segs=8, rings=6, mat_idx=I_MODAK,
            warp_fn=lambda x, y, z, phi, th: (x * (1.0 - 0.35 * max(0.0, z / 0.024)), y * (1.0 - 0.35 * max(0.0, z / 0.024)), z),
        )

    # --- 9. Lush Thick Neck-to-Lap Flower Garland (`Mala`) ---
    n_g = 36
    for i in range(n_g + 1):
        t = i / n_g
        s = (t - 0.5) * 2.0
        gx = 0.168 * math.sin(s * math.pi * 0.55)
        gz = 0.255 + 0.595 * (s * s)
        gy = -0.255 + 0.105 * (s * s) + (0.12 if abs(s) > 0.88 else 0.0)
        pt = Vector((gx, gy, gz))

        abs_s = abs(s)
        if abs_s > 0.82:
            kind, m_id, sc = ("marigold", I_MAR_Y if i % 2 == 0 else I_MAR_O, 1.12)
        elif abs_s > 0.58:
            kind, m_id, sc = ("jasmine", I_JASMINE, 1.24)
        elif abs_s > 0.45:
            kind, m_id, sc = ("rose", I_ROSE, 1.15)
        elif abs_s > 0.27:
            kind, m_id, sc = ("marigold", I_MAR_Y if i % 3 != 0 else I_MAR_O, 1.18)
        elif abs_s > 0.10:
            kind, m_id, sc = ("jasmine", I_JASMINE, 1.24)
        elif abs_s > 0.03:
            kind, m_id, sc = ("rose", I_ROSE, 1.18)
        else:
            kind, m_id, sc = ("marigold", I_MAR_Y, 1.55)

        n_sub = 3 if kind == "jasmine" else 2
        for j in range(n_sub):
            ang_j = (j / n_sub) * math.tau + i * 0.7
            rad_off = 0.020 if kind == "jasmine" else 0.014
            off = Vector((math.cos(ang_j) * rad_off, -0.020 - 0.008 * math.sin(ang_j), math.sin(ang_j) * rad_off * 0.5))
            n_dir = Vector((0.35 * math.cos(ang_j), -1.0, 0.25 * math.sin(ang_j))).normalized()
            add_garland_blossom(bm, uv, pt + off, n_dir, kind, m_id, scale=sc)

        if i % 2 == 0:
            side_out = 1.0 if s >= 0 else -1.0
            leaf_n = Vector((side_out * 0.7, -0.7, 0.1)).normalized()
            add_garland_blossom(bm, uv, pt + Vector((side_out * 0.032, -0.01, 0.0)), leaf_n, "leaf", I_LEAF, scale=1.1)

    mesh = bpy.data.meshes.new("TH_Golden_Vinayagar")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("TH_Golden_Vinayagar", mesh)
    for m in mat_order:
        obj.data.materials.append(m)
    obj.location = SANCTUM_POS.copy()
    return obj


# ---------------------------------------------------------------------------
# Sanctum Prabhavali Aura Arch (`TH_Sanctum_Prabhavali`)
# ---------------------------------------------------------------------------

def build_prabhavali_halo(m_halo, m_gold):
    bm = bmesh.new()
    uv = ensure_uv(bm)

    for sx in (-1.0, 1.0):
        add_lathe_z(
            bm, uv,
            [(0.044, 0.0), (0.050, 0.05), (0.028, 0.12), (0.024, 0.86), (0.040, 0.91), (0.034, 0.95)],
            center=(sx * 0.76, 0.0, 0.0), segs=12, mat_idx=1,
        )

    arch_pts = []
    n_arc = 32
    z_spring = 0.90
    rx_arch, rz_arch = 0.76, 0.72
    for i in range(n_arc + 1):
        a = math.pi * (1.0 - i / n_arc)
        arch_pts.append((Vector((rx_arch * math.cos(a), 0.0, z_spring + rz_arch * math.sin(a))), 0.032, 0.022))
    add_tube_along_curve(bm, uv, arch_pts, segs=8, mat_idx=1)

    outer_pts = []
    for i in range(n_arc + 1):
        a = math.pi * (1.0 - i / n_arc)
        r_mod = 0.038 + 0.014 * abs(math.sin(a * 12.0))
        outer_pts.append((Vector(((rx_arch + r_mod) * math.cos(a), 0.0, z_spring + (rz_arch + r_mod) * math.sin(a))), 0.014, 0.010))
    add_tube_along_curve(bm, uv, outer_pts, segs=6, mat_idx=0)

    add_lathe_z(
        bm, uv,
        [(0.068, 1.60), (0.086, 1.65), (0.044, 1.71), (0.020, 1.76), (0.004, 1.80)],
        center=(0.0, 0.0, 0.0), segs=14, mat_idx=1,
    )

    mesh = bpy.data.meshes.new("TH_Sanctum_Prabhavali")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("TH_Sanctum_Prabhavali", mesh)
    obj.data.materials.append(m_halo)
    obj.data.materials.append(m_gold)
    obj.location = Vector((0.0, 5.28, 0.72))
    return obj


# ---------------------------------------------------------------------------
# Main Execution: Build, Export GLB, Render EEVEE Verification
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)

    mats = create_all_materials()
    vinayagar = build_golden_vinayagar(mats)
    prabhavali = build_prabhavali_halo(mats["halo"], mats["gold"])

    coll = bpy.data.collections.new("VinayagarSanctum")
    bpy.context.scene.collection.children.link(coll)
    coll.objects.link(vinayagar)
    coll.objects.link(prabhavali)

    total_tris = 0
    for o in (vinayagar, prabhavali):
        tris = sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)
        total_tris += tris
        print(f"  {o.name}: {tris} tris at {tuple(round(v, 3) for v in o.location)}")
    print(f"  TOTAL TRIS: {total_tris}")

    bpy.ops.object.select_all(action="DESELECT")
    vinayagar.select_set(True)
    prabhavali.select_set(True)
    bpy.context.view_layer.objects.active = vinayagar

    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_texcoords=True,
        export_normals=True,
        export_tangents=True,
        export_apply=True,
    )
    print(f"Exported {OUT_GLB} ({os.path.getsize(OUT_GLB)/1024:.1f} KB) in {time.time()-t0:.2f}s")

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items] else "BLENDER_EEVEE"
    scene.render.resolution_x = 960
    scene.render.resolution_y = 960
    scene.view_settings.view_transform = "AgX"

    world = bpy.data.worlds.new("VWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.06, 0.10, 0.03, 1.0)
        bg.inputs["Strength"].default_value = 0.55

    def add_light(name, ltype, loc, energy, color, target=None, size=1.4):
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        ld.color = color
        if ltype == "AREA":
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        bpy.context.collection.objects.link(lo)
        if target:
            lo.rotation_euler = (Vector(target) - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        return lo

    add_light("Key", "AREA", (-1.15, 3.0, 2.35), 135.0, (1.0, 0.92, 0.80), (0.0, 5.08, 1.48), size=1.6)
    add_light("Fill", "AREA", (1.25, 3.1, 1.80), 85.0, (1.0, 0.88, 0.74), (0.0, 5.08, 1.36), size=1.8)
    add_light("Rim", "AREA", (0.0, 6.2, 2.45), 115.0, (1.0, 0.78, 0.38), (0.0, 5.08, 1.55), size=1.4)

    cd = bpy.data.cameras.new("Cam")
    cd.lens_unit = "FOV"
    cd.angle = math.radians(38.0)
    co = bpy.data.objects.new("Cam", cd)
    co.location = Vector((0.0, 2.25, 1.58))
    co.rotation_euler = (Vector((0.0, 5.08, 1.54)) - co.location).normalized().to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(co)
    scene.camera = co

    os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
    scene.render.filepath = OUT_PNG
    bpy.ops.render.render(write_still=True)
    print(f"Saved verification render {OUT_PNG}")


if __name__ == "__main__":
    main()
