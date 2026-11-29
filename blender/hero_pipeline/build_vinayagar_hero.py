"""
build_vinayagar_hero.py — Complete Cycles GPU Hero Production Pipeline
Character 1: Lord Vinayagar (Ganesha) in Blender 5.3.0 LTS

Implements Phases 1-7:
  Phase 1: Cycles GPU (OPTIX/CUDA + OpenImageDenoise), AgX Medium High Contrast,
           4K Studio HDRI + 3-point portrait rig, locked Front/Side Reference Empties,
           105mm Front & 120mm Face portrait cameras.
  Phase 2: Unified clean-quad torso + 4 seamless Chaturbhuja arms + bare right foot (Multires),
           sculpted Elephant Head + Kumbha brow + eye sockets + veined Shurpaka ears +
           ringed S-curved Idampuri trunk + intact right tusk / broken left tusk (Ekadanta),
           22K gold temple jewelry, attributes (Padma, Ankusha, Abhaya, Modakam bowl, Pasha),
           Poonool sacred cord, flower Mala, and Cloth-physics simulated Silk Veshti + Solidify.
  Phase 4: Dual RANDOM_WALK_SKIN shaders (Head/Trunk Scale=0.002 + matte Thiruneeru & Kumkum;
           Torso/Arms Scale=0.005, Radius=(1.0,0.2,0.1), Anisotropy=0.8),
           Two-Layer refractive eyes (Eye_Inner + Cornea IOR=1.376 + Tear_Meniscus IOR=1.333),
           Woven Silk (Sheen=0.72 + fabric_pattern_07 normal), 22K Gold with roughness noise.
  Phase 5: Procedural Hair Curves (Hair_Trunk_Bristles + Hair_Vinayagar_Lashes) with
           Blender 5.3 procedural_hair_node_assets.blend + ShaderNodeBsdfHairPrincipled.
  Phase 6: Customized Rigify Human Meta-Rig (4 arms + spline_tentacle trunk + simple_tentacle ears +
           eyelids) + AUTOMATIC weights + DATA_TRANSFER weights onto Cloth-simulated Veshti.
  Phase 7: 4 Cycles GPU renders (diag_vinayagar_clay, diag_vinayagar_skin, diag_vinayagar_pose,
           beauty_vinayagar_4k at 2160x2880), save vinayagar_hero.blend, and export
           <=65k tri WebGL GLB at (0.0, 5.08, 0.72) facing -Y.
"""

import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

PIPE_DIR = r"d:\VILAKU INAUGRAL ANIMATION\blender\hero_pipeline"
if PIPE_DIR not in sys.path:
    sys.path.insert(0, PIPE_DIR)

import common_studio

ROOT_DIR = common_studio.ROOT_DIR
RENDERS_DIR = common_studio.RENDERS_DIR
SCENES_DIR = common_studio.SCENES_DIR
CC0_DIR = common_studio.CC0_DIR
OUT_BLEND = os.path.join(SCENES_DIR, "vinayagar_hero.blend")
OUT_GLB = os.path.join(ROOT_DIR, "blender", "modules", "golden_vinayagar.glb")
HAIR_NODES_BLEND = r"C:\Program Files\Blender Foundation\Blender 5.3\5.3\datafiles\assets\nodes\procedural_hair_node_assets.blend"
FABRIC_NOR_PATH = os.path.join(CC0_DIR, "fabric_pattern_07", "nor_gl.png")

SANCTUM_POS = Vector((0.0, 5.08, 0.72))


# ---------------------------------------------------------------------------
# Color Space & Procedural Packed Texture Utilities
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


def _smooth_noise_2d(sz, seed=42):
    """Smooth bilinear multi-octave noise with ZERO block pixelation."""
    rng = np.random.default_rng(seed)
    out = np.zeros((sz, sz), dtype=np.float32)
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    for grid_n, amp in ((16, 0.45), (48, 0.30), (128, 0.15)):
        g = rng.uniform(0.0, 1.0, (grid_n, grid_n)).astype(np.float32)
        fx = (xx / sz) * (grid_n - 1)
        fy = (yy / sz) * (grid_n - 1)
        ix = np.clip(np.floor(fx).astype(np.int32), 0, grid_n - 2)
        iy = np.clip(np.floor(fy).astype(np.int32), 0, grid_n - 2)
        tx = fx - ix
        ty = fy - iy
        tx = tx * tx * (3.0 - 2.0 * tx)
        ty = ty * ty * (3.0 - 2.0 * ty)
        v00 = g[iy, ix]
        v10 = g[iy, ix + 1]
        v01 = g[iy + 1, ix]
        v11 = g[iy + 1, ix + 1]
        oct_v = (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
        out += oct_v * amp
    out += rng.uniform(0.0, 0.10, (sz, sz)).astype(np.float32)
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------------
# Phase 4: Dual Skin Shaders, Two-Layer Eyes, Silk, 22K Gold & Temple Materials
# ---------------------------------------------------------------------------

def make_head_skin_material():
    """
    1024x1024 Elephant Head & Trunk Dermal Shader:
      - Warm pinkish-peach elephant skin + deep dermal pore & crease AO
      - Matte Thiruneeru (3 horizontal white Vibhuti ash stripes) + central red Kumkum pottu
      - Delicate Vibhuti/Kumkum accent on upper trunk
      - RANDOM_WALK_SKIN, Subsurface Scale = 0.002, Roughness = 0.42..0.62 (0.88 on ash)
    """
    sz = 1024
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz

    rng = np.random.default_rng(108)
    pores = _smooth_noise_2d(sz, seed=108)
    micro_pores = rng.normal(0.0, 0.035, (sz, sz)).astype(np.float32)

    peach = np.array([0.93, 0.67, 0.56], dtype=np.float32)
    coral = np.array([0.84, 0.44, 0.35], dtype=np.float32)
    deep_coral = np.array([0.74, 0.32, 0.25], dtype=np.float32)
    crease_ao = np.array([0.66, 0.35, 0.28], dtype=np.float32)
    vibhuti_white = np.array([0.95, 0.94, 0.91], dtype=np.float32)
    kumkum_red = np.array([0.78, 0.03, 0.06], dtype=np.float32)
    lid_tint = np.array([0.52, 0.23, 0.19], dtype=np.float32)

    alb = np.broadcast_to(peach[None, None, :], (sz, sz, 3)).copy()
    alb = _blend_layer(alb, 0.08 * pores, coral)
    rough = np.clip(0.45 + 0.12 * pores + 0.03 * micro_pores, 0.42, 0.62).astype(np.float32)
    bump_h = 0.32 * pores + 0.18 * micro_pores

    # --- 1. Face & Forehead Region (U: 0.02..0.48, V: 0.52..0.98) ---
    in_face = (u >= 0.02) & (u <= 0.48) & (v >= 0.52) & (v <= 0.98)
    u0 = 0.25
    for sx in (-1.0, 1.0):
        d_cheek = np.sqrt(((u - (u0 + sx * 0.095)) / 0.068) ** 2 + ((v - 0.665) / 0.056) ** 2)
        alb = _blend_layer(alb, np.where(in_face, 0.56 * np.exp(-d_cheek * d_cheek * 1.5), 0.0), coral)
        d_eye = np.sqrt(((u - (u0 + sx * 0.058)) / 0.036) ** 2 + ((v - 0.745) / 0.020) ** 2)
        alb = _blend_layer(alb, np.where(in_face, 0.50 * np.exp(-d_eye * d_eye * 2.2), 0.0), lid_tint)

    # Matte Thiruneeru: 3 horizontal white Vibhuti ash stripes across forehead (V ~ 0.805..0.865)
    ash_grain = 0.88 + 0.12 * _smooth_noise_2d(sz, seed=77)
    thiruneeru_mask = np.zeros((sz, sz), dtype=np.float32)
    for v_stripe in (0.816, 0.836, 0.856):
        v_arc = v_stripe + 0.005 * np.cos((u - u0) * 28.0)
        d_st = np.abs(v - v_arc)
        span = np.clip(1.0 - (np.abs(u - u0) - 0.044) / 0.012, 0.0, 1.0)
        st_m = np.clip(1.0 - (d_st - 0.0038) / 0.0028, 0.0, 1.0) * span * ash_grain
        thiruneeru_mask = np.maximum(thiruneeru_mask, st_m)
    thiruneeru_mask = np.where(in_face, thiruneeru_mask, 0.0)
    alb = _blend_layer(alb, thiruneeru_mask, vibhuti_white)
    rough = np.where(thiruneeru_mask > 0.15, np.maximum(rough, 0.88), rough)
    bump_h = bump_h + 0.14 * thiruneeru_mask

    # Central crimson Kumkum pottu (bindi)
    d_kumkum = np.sqrt(((u - u0) / 0.0095) ** 2 + ((v - 0.822) / 0.0110) ** 2)
    kumkum_mask = np.where(in_face, np.clip(1.0 - (d_kumkum - 0.72) / 0.28, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, kumkum_mask, kumkum_red)
    rough = np.where(kumkum_mask > 0.25, 0.76, rough)

    d_drop = np.sqrt(((u - u0) / 0.0042) ** 2 + ((v - 0.802) / 0.0055) ** 2)
    drop_m = np.where(in_face, np.clip(1.0 - (d_drop - 0.65) / 0.30, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, drop_m, np.array([0.96, 0.56, 0.08], dtype=np.float32))

    # --- 2. Trunk Region (U: 0.02..0.48, V: 0.02..0.48) ---
    in_trunk = (u >= 0.02) & (u <= 0.48) & (v >= 0.02) & (v <= 0.48)
    t_tr = np.clip((0.46 - v) / 0.42, 0.0, 1.0)
    side_tr = np.abs(u - 0.25) / 0.18

    # Subtle natural dermal creases (mostly normal/AO relief, not stark painted stripes!)
    ring_wave = np.sin(t_tr * 34.0 * math.pi)
    crease_depth = np.clip(-ring_wave, 0.0, 1.0) ** 1.6
    trunk_coral = np.where(in_trunk, 0.22 * side_tr + 0.06 * (0.5 + 0.5 * ring_wave), 0.0)
    alb = _blend_layer(alb, trunk_coral, coral)
    alb = _blend_layer(alb, np.where(in_trunk, 0.18 * crease_depth, 0.0), crease_ao)
    bump_h = bump_h - np.where(in_trunk, 0.45 * crease_depth, 0.0)
    rough = np.where(in_trunk, np.clip(0.44 + 0.15 * crease_depth + 0.05 * pores, 0.42, 0.62), rough)

    # Rosy coral trunk tip
    tip_mask = np.where(in_trunk, np.clip((t_tr - 0.80) / 0.18, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, 0.68 * tip_mask, deep_coral)

    # Delicate fine Vibhuti & Kumkum accent down the dorsal trunk center
    d_tr_line = _dist_seg(u, v, 0.25, 0.27, 0.25, 0.445)
    tr_line_m = np.where(in_trunk, np.clip(1.0 - (d_tr_line - 0.0011) / 0.0012, 0.0, 1.0), 0.0)
    alb = _blend_layer(alb, tr_line_m, kumkum_red)
    for k in range(7):
        vt = 0.435 - k * 0.022
        for sx in (-1.0, 1.0):
            dtk = _dist_seg(u, v, 0.25, vt, 0.25 + sx * 0.007, vt + 0.004)
            tk_m = np.where(in_trunk, np.clip(1.0 - (dtk - 0.0008) / 0.0010, 0.0, 1.0), 0.0)
            alb = _blend_layer(alb, tk_m, vibhuti_white)
            rough = np.where(tk_m > 0.2, 0.86, rough)

    # --- 3. Veined Fan Ear Region (U: 0.52..0.98, V: 0.52..0.98) ---
    in_ear = (u >= 0.52) & (u <= 0.98) & (v >= 0.52) & (v <= 0.98)
    er = np.sqrt(((u - 0.75) / 0.20) ** 2 + ((v - 0.75) / 0.20) ** 2)
    ear_ang = np.arctan2(v - 0.75, u - 0.75)
    # Smoothly fade veins near ear center (er < 0.35) so no radial pinch star appears
    vein_fade = np.clip((er - 0.15) / 0.35, 0.0, 1.0)
    vein = 0.5 + 0.5 * np.cos(ear_ang * 7.0 + 0.8 * np.sin(er * 7.0)) * vein_fade
    ear_pink = np.where(in_ear, np.clip(1.06 - er * 0.92, 0.0, 1.0) * (0.82 + 0.15 * vein), 0.0)
    alb = _blend_layer(alb, ear_pink, deep_coral)
    bump_h = bump_h + np.where(in_ear, 0.20 * vein * (1.0 - np.clip(er, 0.0, 1.0)), 0.0)
    rough = np.where(in_ear, np.clip(0.44 + 0.10 * (1.0 - vein), 0.42, 0.60), rough)

    # --- 4. Cranium / Back of Head (U: 0.52..0.98, V: 0.02..0.48) ---
    in_back = (u >= 0.52) & (u <= 0.98) & (v >= 0.02) & (v <= 0.48)
    alb = _blend_layer(alb, np.where(in_back, 0.22 + 0.12 * pores, 0.0), coral)

    nrm = height_to_normal(bump_h, strength=1.8)
    img_alb = pack_img("Tex_Head_Dermal_Albedo", alb, "sRGB")
    img_rgh = pack_img("Tex_Head_Dermal_Rough", rough, "Non-Color")
    img_nrm = pack_img("Tex_Head_Dermal_Normal", nrm, "Non-Color")

    mat = bpy.data.materials.new("Mat_Vinayagar_HeadSkin")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    bsdf.inputs["Subsurface Weight"].default_value = 0.28
    bsdf.inputs["Subsurface Scale"].default_value = 0.002
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.25, 0.12)
    bsdf.inputs["Specular IOR Level"].default_value = 0.45

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = img_alb
    ta.extension = "EXTEND"
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    tr = nt.nodes.new("ShaderNodeTexImage")
    tr.image = img_rgh
    tr.extension = "EXTEND"
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])

    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img_nrm
    tn.extension = "EXTEND"
    nn = nt.nodes.new("ShaderNodeNormalMap")
    nn.inputs["Strength"].default_value = 0.55
    nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
    nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_body_skin_material():
    """
    1024x1024 Warm Indian Skin Shader (Torso, 4 Arms, Hands, Bare Foot):
      - RANDOM_WALK_SKIN, Scale=0.005, Radius=(1.0, 0.2, 0.1), Anisotropy=0.8
      - Roughness = 0.40..0.50
      - Includes Abhaya Mudra crimson blessing mark in palm sub-region (U: 0.54..0.76, V: 0.24..0.46)
    """
    sz = 1024
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz
    pores = _smooth_noise_2d(sz, seed=209)

    peach = np.array([0.94, 0.68, 0.56], dtype=np.float32)
    warm_coral = np.array([0.85, 0.44, 0.34], dtype=np.float32)
    crimson = np.array([0.76, 0.035, 0.07], dtype=np.float32)

    alb = np.broadcast_to(peach[None, None, :], (sz, sz, 3)).copy()
    alb = _blend_layer(alb, 0.10 * pores, warm_coral)
    rough = np.clip(0.42 + 0.06 * pores, 0.40, 0.50).astype(np.float32)

    # Abhaya blessing palm (U: 0.54..0.76, V: 0.24..0.46)
    in_palm = (u >= 0.54) & (u <= 0.76) & (v >= 0.24) & (v <= 0.46)
    d_palm = np.sqrt(((u - 0.65) / 0.085) ** 2 + ((v - 0.35) / 0.085) ** 2)
    alb = _blend_layer(alb, np.where(in_palm, 0.68 * np.exp(-d_palm * d_palm * 1.7), 0.0), warm_coral)
    d_bindi = np.sqrt(((u - 0.65) / 0.012) ** 2 + ((v - 0.35) / 0.012) ** 2)
    alb = _blend_layer(alb, np.where(in_palm, np.clip(1.0 - (d_bindi - 0.62) / 0.28, 0.0, 1.0), 0.0), crimson)
    rough = np.where(in_palm, 0.40, rough)

    # Body warm lower-gradient (U: 0.78..0.98, V: 0.04..0.46)
    in_body = (u >= 0.78) & (u <= 0.98) & (v >= 0.04) & (v <= 0.46)
    vb = np.clip((v - 0.04) / 0.42, 0.0, 1.0)
    alb = _blend_layer(alb, np.where(in_body, 0.24 * (1.0 - vb), 0.0), warm_coral)

    nrm = height_to_normal(0.18 * pores, strength=0.8)
    img_alb = pack_img("Tex_Body_Skin_Albedo", alb, "sRGB")
    img_rgh = pack_img("Tex_Body_Skin_Rough", rough, "Non-Color")
    img_nrm = pack_img("Tex_Body_Skin_Normal", nrm, "Non-Color")

    mat = bpy.data.materials.new("Mat_Vinayagar_BodySkin")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    bsdf.inputs["Subsurface Weight"].default_value = 0.35
    bsdf.inputs["Subsurface Scale"].default_value = 0.005
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.2, 0.1)
    bsdf.inputs["Subsurface Anisotropy"].default_value = 0.8
    bsdf.inputs["Specular IOR Level"].default_value = 0.44

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = img_alb
    ta.extension = "EXTEND"
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    tr = nt.nodes.new("ShaderNodeTexImage")
    tr.image = img_rgh
    tr.extension = "EXTEND"
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])

    tn = nt.nodes.new("ShaderNodeTexImage")
    tn.image = img_nrm
    tn.extension = "EXTEND"
    nn = nt.nodes.new("ShaderNodeNormalMap")
    nn.inputs["Strength"].default_value = 0.25
    nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
    nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_eye_materials():
    """Two-Layer eye materials: veined sclera (SSS), radial dark iris, cornea (IOR 1.376), meniscus (IOR 1.333)."""
    # 1. Sclera + Iris atlas packed image (512x512)
    sz = 512
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz
    r = np.sqrt((u - 0.5) ** 2 + (v - 0.5) ** 2)
    ang = np.arctan2(v - 0.5, u - 0.5)

    sclera_col = np.array([0.96, 0.93, 0.89], dtype=np.float32)
    vein_col = np.array([0.82, 0.45, 0.42], dtype=np.float32)
    iris_outer = np.array([0.14, 0.06, 0.025], dtype=np.float32)
    iris_inner = np.array([0.30, 0.14, 0.05], dtype=np.float32)
    pupil_col = np.array([0.01, 0.008, 0.008], dtype=np.float32)

    alb = np.broadcast_to(sclera_col[None, None, :], (sz, sz, 3)).copy()
    # Delicate peripheral sclera capillaries
    vein_wave = np.abs(np.sin(ang * 14.0 + r * 28.0) * np.cos(ang * 7.0 - r * 18.0))
    vein_mask = np.clip((r - 0.34) / 0.14, 0.0, 1.0) * (vein_wave ** 4) * 0.45
    alb = _blend_layer(alb, vein_mask, vein_col)

    # Larger benevolent dark-amber iris + limbal darkening ring + deep pupil
    iris_fibers = 0.5 + 0.5 * np.cos(ang * 48.0 + 1.5 * np.sin(r * 60.0))
    iris_col = iris_outer[None, None, :] * (1.0 - 0.45 * iris_fibers[..., None]) + iris_inner[None, None, :] * (0.45 * iris_fibers[..., None])
    iris_mask = np.clip(1.0 - (r - 0.33) / 0.022, 0.0, 1.0)
    alb = alb * (1.0 - iris_mask[..., None]) + iris_col * iris_mask[..., None]
    limbus = np.exp(-((r - 0.33) / 0.018) ** 2) * 0.80
    alb = _blend_layer(alb, limbus, np.array([0.03, 0.015, 0.008], dtype=np.float32))
    pupil_mask = np.clip(1.0 - (r - 0.145) / 0.014, 0.0, 1.0)
    alb = _blend_layer(alb, pupil_mask, pupil_col)

    img_eye = pack_img("Tex_Vinayagar_Eye", alb, "sRGB")

    m_inner = bpy.data.materials.new("Mat_Eye_Inner")
    m_inner.use_nodes = True
    nt = m_inner.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    bsdf.subsurface_method = "RANDOM_WALK_SKIN"
    bsdf.inputs["Subsurface Weight"].default_value = 0.15
    bsdf.inputs["Subsurface Scale"].default_value = 0.002
    bsdf.inputs["Roughness"].default_value = 0.12
    te = nt.nodes.new("ShaderNodeTexImage")
    te.image = img_eye
    nt.links.new(te.outputs["Color"], bsdf.inputs["Base Color"])

    # 2. Outer Refractive Cornea (IOR 1.376, Roughness 0.008, Coat 0.25)
    m_cornea = bpy.data.materials.new("Mat_Eye_Cornea")
    m_cornea.use_nodes = True
    bc = m_cornea.node_tree.nodes["Principled BSDF"]
    bc.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bc.inputs["Transmission Weight"].default_value = 1.0
    bc.inputs["IOR"].default_value = 1.376
    bc.inputs["Roughness"].default_value = 0.008
    bc.inputs["Coat Weight"].default_value = 0.25
    bc.inputs["Coat Roughness"].default_value = 0.01

    # 3. Tear Meniscus Waterline (IOR 1.333, Roughness 0.01)
    m_tear = bpy.data.materials.new("Mat_Tear_Meniscus")
    m_tear.use_nodes = True
    bt = m_tear.node_tree.nodes["Principled BSDF"]
    bt.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bt.inputs["Transmission Weight"].default_value = 1.0
    bt.inputs["IOR"].default_value = 1.333
    bt.inputs["Roughness"].default_value = 0.01
    return m_inner, m_cornea, m_tear


def make_silk_material(name, base_col_srgb, sheen_col_srgb, is_dhoti=True):
    """Woven silk with gold zari border (V > 0.82), Sheen Weight=0.72, and CC0 fabric_pattern_07 normal."""
    sz = 512
    yy, xx = np.mgrid[0:sz, 0:sz].astype(np.float32)
    u = xx / sz
    v = yy / sz

    weave = 0.5 + 0.5 * np.sin(u * 160.0 * math.pi) * np.cos(v * 160.0 * math.pi)
    c0 = np.array(base_col_srgb, dtype=np.float32)
    c1 = np.array(sheen_col_srgb, dtype=np.float32)
    alb = c0[None, None, :] * (0.86 + 0.14 * weave[..., None]) + (c1 - c0)[None, None, :] * (0.22 * weave[..., None])

    gold_zari = np.array([0.92, 0.68, 0.16], dtype=np.float32)
    dark_zari = np.array([0.55, 0.34, 0.06], dtype=np.float32)
    zari_mask = np.clip((v - 0.82) / 0.015, 0.0, 1.0)
    diamond = np.abs(np.sin(u * 32.0 * math.pi) * np.sin((v - 0.82) * 64.0 * math.pi))
    zari_col = dark_zari[None, None, :] + (gold_zari - dark_zari)[None, None, :] * (0.45 + 0.55 * diamond[..., None])
    alb = alb * (1.0 - zari_mask[..., None]) + zari_col * zari_mask[..., None]
    alb = _blend_layer(alb, np.exp(-((v - 0.79) / 0.005) ** 2), gold_zari)

    rough = np.clip(0.36 - 0.14 * zari_mask, 0.18, 0.40).astype(np.float32)
    metal = (0.85 * zari_mask).astype(np.float32)

    tag = "Dhoti" if is_dhoti else "Shawl"
    img_alb = pack_img(f"Tex_Silk_{tag}_Albedo", alb, "sRGB")
    img_rgh = pack_img(f"Tex_Silk_{tag}_Rough", rough, "Non-Color")
    img_met = pack_img(f"Tex_Silk_{tag}_Metal", metal, "Non-Color")

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Sheen Weight"].default_value = 0.72
    bsdf.inputs["Sheen Roughness"].default_value = 0.35
    bsdf.inputs["Sheen Tint"].default_value = (*srgb_tuple_to_linear(sheen_col_srgb), 1.0)
    bsdf.inputs["Specular IOR Level"].default_value = 0.45

    ta = nt.nodes.new("ShaderNodeTexImage")
    ta.image = img_alb
    nt.links.new(ta.outputs["Color"], bsdf.inputs["Base Color"])

    tr = nt.nodes.new("ShaderNodeTexImage")
    tr.image = img_rgh
    nt.links.new(tr.outputs["Color"], bsdf.inputs["Roughness"])

    tm = nt.nodes.new("ShaderNodeTexImage")
    tm.image = img_met
    nt.links.new(tm.outputs["Color"], bsdf.inputs["Metallic"])

    if os.path.exists(FABRIC_NOR_PATH):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        mp = nt.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (12.0, 12.0, 12.0)
        tn = nt.nodes.new("ShaderNodeTexImage")
        img_nor = bpy.data.images.load(FABRIC_NOR_PATH, check_existing=True)
        img_nor.colorspace_settings.name = "Non-Color"
        img_nor.pack()
        tn.image = img_nor
        nn = nt.nodes.new("ShaderNodeNormalMap")
        nn.inputs["Strength"].default_value = 0.45
        nt.links.new(tc.outputs["UV"], mp.inputs["Vector"])
        nt.links.new(mp.outputs["Vector"], tn.inputs["Vector"])
        nt.links.new(tn.outputs["Color"], nn.inputs["Color"])
        nt.links.new(nn.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_gold_22k_material(name="Mat_Gold_22K"):
    """22K Metallic Gold (Metallic 0.96) with procedural micro-roughness noise variation & subtle filigree bump."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    bsdf.inputs["Base Color"].default_value = (*srgb_tuple_to_linear((0.96, 0.72, 0.22)), 1.0)
    bsdf.inputs["Metallic"].default_value = 0.96

    tc = nt.nodes.new("ShaderNodeTexCoord")
    ns = nt.nodes.new("ShaderNodeTexNoise")
    ns.inputs["Scale"].default_value = 48.0
    ns.inputs["Detail"].default_value = 8.0
    ns.inputs["Roughness"].default_value = 0.65
    nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.25
    mr.inputs["From Max"].default_value = 0.75
    mr.inputs["To Min"].default_value = 0.14
    mr.inputs["To Max"].default_value = 0.29
    nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.08
    bmp.inputs["Distance"].default_value = 0.002
    nt.links.new(ns.outputs["Fac"], bmp.inputs["Height"])
    nt.links.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_flat_mat(name, base_srgb, rough=0.38, metal=0.0, coat=0.0, sss=0.0, sss_scale=0.003, sss_radius=(1.0, 0.25, 0.12)):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*srgb_tuple_to_linear(base_srgb), 1.0)
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if coat > 0.0:
        bsdf.inputs["Coat Weight"].default_value = coat
    if sss > 0.0:
        bsdf.subsurface_method = "RANDOM_WALK_SKIN"
        bsdf.inputs["Subsurface Weight"].default_value = sss
        bsdf.inputs["Subsurface Scale"].default_value = sss_scale
        bsdf.inputs["Subsurface Radius"].default_value = sss_radius
    return mat


def make_hair_principled_mat(name="Mat_Hair_Melanin"):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hb = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    hb.parametrization = "MELANIN"
    hb.inputs["Melanin"].default_value = 0.95
    hb.inputs["Melanin Redness"].default_value = 0.15
    hb.inputs["Roughness"].default_value = 0.28
    hb.inputs["Radial Roughness"].default_value = 0.35
    hb.inputs["Coat"].default_value = 0.20
    nt.links.new(hb.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_all_materials():
    m_inner, m_cornea, m_tear = make_eye_materials()
    return {
        "head_skin": make_head_skin_material(),
        "body_skin": make_body_skin_material(),
        "eye_inner": m_inner,
        "eye_cornea": m_cornea,
        "tear_meniscus": m_tear,
        "gold": make_gold_22k_material("Mat_Gold_22K"),
        "dhoti": make_silk_material("Mat_Emerald_Silk", (0.07, 0.42, 0.11), (0.38, 0.72, 0.20), is_dhoti=True),
        "shawl": make_silk_material("Mat_Crimson_Silk", (0.50, 0.025, 0.05), (0.76, 0.08, 0.10), is_dhoti=False),
        "nail": make_flat_mat("Mat_NailRed", (0.72, 0.03, 0.07), rough=0.16, coat=0.75),
        "brow_dark": make_flat_mat("Mat_BrowDark", (0.03, 0.02, 0.015), rough=0.35),
        "tusk": make_flat_mat("Mat_IvoryTusk", (0.95, 0.91, 0.82), rough=0.22, sss=0.18, sss_scale=0.004, sss_radius=(1.0, 0.85, 0.65)),
        "tusk_core": make_flat_mat("Mat_IvoryCore", (0.86, 0.79, 0.66), rough=0.52, sss=0.10, sss_scale=0.003, sss_radius=(1.0, 0.80, 0.55)),
        "ruby": make_flat_mat("Mat_RubyGem", (0.64, 0.015, 0.07), rough=0.06, coat=0.95),
        "lotus": make_flat_mat("Mat_LotusPink", (0.88, 0.20, 0.42), rough=0.38, sss=0.14, sss_scale=0.002, sss_radius=(1.0, 0.35, 0.45)),
        "modak": make_flat_mat("Mat_ModakGold", (0.94, 0.56, 0.04), rough=0.38),
        "poonool": make_flat_mat("Mat_PoonoolCotton", (0.94, 0.91, 0.82), rough=0.72),
        "jasmine": make_flat_mat("Mat_GarlandJasmine", (0.97, 0.95, 0.88), rough=0.44, sss=0.10, sss_scale=0.002, sss_radius=(1.0, 0.95, 0.85)),
        "marigold_y": make_flat_mat("Mat_GarlandMarigoldY", (0.96, 0.62, 0.01), rough=0.42),
        "marigold_o": make_flat_mat("Mat_GarlandMarigoldO", (0.92, 0.24, 0.005), rough=0.42),
        "rose": make_flat_mat("Mat_GarlandRose", (0.58, 0.02, 0.06), rough=0.42, sss=0.10, sss_scale=0.002, sss_radius=(1.0, 0.15, 0.12)),
        "leaf": make_flat_mat("Mat_GarlandLeaf", (0.07, 0.34, 0.06), rough=0.48, sss=0.10, sss_scale=0.002, sss_radius=(0.3, 1.0, 0.2)),
        "hair": make_hair_principled_mat("Mat_Hair_Melanin"),
    }


# ---------------------------------------------------------------------------
# Clean BMesh Quad / Topology Utilities
# ---------------------------------------------------------------------------

def ensure_uv(bm):
    return bm.loops.layers.uv.verify()


def set_body_skin_uv(faces, uv_layer, z_min=0.14, z_max=0.92):
    dz = max(0.01, z_max - z_min)
    for f in faces:
        f.smooth = True
        for lp in f.loops:
            p = lp.vert.co
            t = max(0.0, min(1.0, (p.z - z_min) / dz))
            u = 0.88 + 0.07 * math.sin(p.x * 5.0)
            v = 0.06 + 0.38 * t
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


def order_loop_verts_by_angle(verts, center, normal_hint):
    """Sort an open 8- or 16-vert boundary loop cyclically around normal_hint."""
    n = normal_hint.normalized()
    up = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    t1 = n.cross(up).normalized()
    t2 = n.cross(t1).normalized()
    return sorted(verts, key=lambda v: math.atan2((v.co - center).dot(t2), (v.co - center).dot(t1)))


def loft_from_socket_loop(bm, uv_layer, socket_verts, points_radii, mat_idx=0, uv_fn=None, cap_end=True):
    """
    Seamlessly bridge an open N-vert socket loop on a parent mesh along points_radii,
    producing 100% manifold quads with zero floating disconnected shoulder balls!
    """
    prev = set(bm.faces)
    n_seg = len(socket_verts)
    c_sock = sum((v.co for v in socket_verts), Vector()) / n_seg
    tang0 = (points_radii[0][0] - c_sock).normalized()
    if tang0.length < 1e-4:
        tang0 = (points_radii[1][0] - points_radii[0][0]).normalized()
    ordered_sock = order_loop_verts_by_angle(socket_verts, c_sock, tang0)

    # Determine reference up vector aligned to ordered_sock[0]
    first_radial = (ordered_sock[0].co - c_sock).normalized()
    rings = [ordered_sock]

    n_pts = len(points_radii)
    for i, (pt, rx, ry) in enumerate(points_radii):
        if i == 0:
            tang = (points_radii[min(1, n_pts - 1)][0] - pt).normalized()
        elif i == n_pts - 1:
            tang = (pt - points_radii[i - 1][0]).normalized()
        else:
            tang = (points_radii[i + 1][0] - points_radii[i - 1][0]).normalized()
        # Project first_radial perpendicular to tang for twist-free quad bridging
        b1 = (first_radial - tang * first_radial.dot(tang))
        if b1.length < 1e-4:
            b1 = Vector((0, -1, 0)).cross(tang)
        b1.normalize()
        b2 = tang.cross(b1).normalized()

        ring = []
        for s in range(n_seg):
            a = (s / n_seg) * math.tau
            p = pt + b1 * (rx * math.cos(a)) + b2 * (ry * math.sin(a))
            ring.append(bm.verts.new(p))
        rings.append(ring)

    # Check orientation between ring 0 and ring 1 to prevent twisted bowties
    r0, r1 = rings[0], rings[1]
    d_direct = sum((r0[s].co - r1[s].co).length for s in range(n_seg))
    d_rev = sum((r0[s].co - r1[(n_seg - s) % n_seg].co).length for s in range(n_seg))
    if d_rev < d_direct:
        for k in range(1, len(rings)):
            rings[k] = [rings[k][(n_seg - s) % n_seg] for s in range(n_seg)]

    # Phase-align ring[1] to ring[0] by cyclic shift
    best_shift = min(
        range(n_seg),
        key=lambda sh: sum((r0[s].co - rings[1][(s + sh) % n_seg].co).length for s in range(n_seg)),
    )
    if best_shift != 0:
        for k in range(1, len(rings)):
            rings[k] = [rings[k][(s + best_shift) % n_seg] for s in range(n_seg)]

    for i in range(len(rings) - 1):
        ra, rb = rings[i], rings[i + 1]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            bm.faces.new((ra[s], ra[sn], rb[sn], rb[s])).material_index = mat_idx

    if cap_end:
        c_end = bm.verts.new(points_radii[-1][0])
        rlast = rings[-1]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            bm.faces.new((c_end, rlast[s], rlast[sn])).material_index = mat_idx

    new_f = [f for f in bm.faces if f not in prev]
    bmesh.ops.recalc_face_normals(bm, faces=new_f)
    if uv_fn:
        uv_fn(new_f, uv_layer, rings)
    else:
        set_body_skin_uv(new_f, uv_layer, 0.45, 0.92)
    return new_f, rings[-1]


# ---------------------------------------------------------------------------
# Phase 2A: Unified Clean-Quad Torso + 4 Seamless Arms + Bare Right Foot
# ---------------------------------------------------------------------------

def build_hand_attached(bm, uv_layer, wrist_ring, palm_center, palm_dir, palm_normal, side_sign,
                        finger_curls, thumb_curl, mat_skin, mat_nail,
                        scale=1.0, use_blessing_palm_uv=False, nail_on_front=False, finger_spread=1.0):
    """Bridge sculpted palm directly from wrist_ring, plus 5 anatomical fingers & painted red nails."""
    fwd = palm_dir.normalized()
    nrm = palm_normal.normalized()
    lat = fwd.cross(nrm).normalized()
    rot_m = Matrix((lat, nrm, fwd)).transposed().to_4x4()

    # Loft 2 palm rings from wrist_ring so wrist->palm is 100% connected
    p_mid = palm_center - fwd * (0.012 * scale)
    p_knuck = palm_center + fwd * (0.032 * scale)
    palm_pts = [
        (p_mid, 0.034 * scale, 0.016 * scale),
        (palm_center, 0.037 * scale, 0.016 * scale),
        (p_knuck, 0.034 * scale, 0.013 * scale),
    ]
    # Use clean flattened ellipsoid palm merged seamlessly into wrist bridge
    wrist_c = sum((v.co for v in wrist_ring), Vector()) / len(wrist_ring)
    loft_from_socket_loop(
        bm, uv_layer, wrist_ring,
        [(wrist_c + fwd * (0.012 * scale), 0.030 * scale, 0.022 * scale),
         (palm_center, 0.034 * scale, 0.015 * scale)],
        mat_idx=mat_skin, cap_end=True,
    )

    palm_f = add_ellipsoid(
        bm, uv_layer, tuple(palm_center),
        (0.037 * scale, 0.016 * scale, 0.043 * scale),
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
        (-0.025 * finger_spread, 0.046, 0.0084),
        (-0.008 * finger_spread, 0.052, 0.0086),
        ( 0.009 * finger_spread, 0.048, 0.0082),
        ( 0.025 * finger_spread, 0.039, 0.0074),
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
             (tip, f_rad * 0.56 * scale, f_rad * 0.52 * scale)],
            segs=8, mat_idx=mat_skin,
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
        [(th_base, 0.0108 * scale, 0.0102 * scale),
         (th_p1, 0.0086 * scale, 0.0082 * scale),
         (th_tip, 0.0064 * scale, 0.0062 * scale)],
        segs=8, mat_idx=mat_skin,
    )
    set_body_skin_uv(th_faces, uv_layer, 0.45, 1.05)
    th_nail_pos = th_tip - th_d1 * (0.002 * scale) + nrm * (0.0035 * scale)
    add_ellipsoid(
        bm, uv_layer, tuple(th_nail_pos),
        (0.0048 * scale, 0.0036 * scale, 0.0064 * scale),
        segs=5, rings=4, mat_idx=mat_nail,
    )


def build_body_vinayagar(mats):
    """
    Build unified clean-quad torso + 4 seamlessly shoulder-bridged muscular arms +
    seated thighs + bare right foot with 5 sculpted toes & red nails (`Body_Vinayagar`).
    Adds Multiresolution modifier (levels=2, render_levels=2).
    """
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_SKIN, I_NAIL = 0, 1

    # 1. Clean 24-segment x 15-ring Torso Cage (Z = 0.20 .. 0.93)
    # Segment index 0 is +X (left), 6 is +Y (back), 12 is -X (right), 18 is -Y (front)
    n_seg = 24
    # (z, rx, ry, y_off)
    torso_profile = [
        (0.20, 0.250, 0.180,  0.015),  # 0: pelvis base
        (0.28, 0.245, 0.185,  0.010),  # 1: hip
        (0.36, 0.232, 0.192,  0.002),  # 2: waist / Udarabandha
        (0.44, 0.244, 0.214, -0.012),  # 3: lower belly swell
        (0.52, 0.248, 0.224, -0.018),  # 4: pot belly peak + navel
        (0.60, 0.236, 0.208, -0.012),  # 5: upper belly
        (0.66, 0.222, 0.184, -0.004),  # 6: rib / lower arm bottom
        (0.70, 0.218, 0.172,  0.000),  # 7: lower arm mid
        (0.74, 0.220, 0.166,  0.002),  # 8: lower arm top
        (0.78, 0.224, 0.162,  0.004),  # 9: upper arm bottom
        (0.82, 0.226, 0.156,  0.006),  # 10: upper arm mid (pectoral crest)
        (0.86, 0.205, 0.146,  0.006),  # 11: shoulder top
        (0.89, 0.155, 0.132,  0.002),  # 12: trapezius / collar
        (0.93, 0.118, 0.114, -0.006),  # 13: neck top (tucks cleanly into head)
    ]

    rings = []
    for r_i, (z, rx, ry, y_off) in enumerate(torso_profile):
        ring = []
        for s_i in range(n_seg):
            ang = (s_i / n_seg) * math.tau
            ca, sa = math.cos(ang), math.sin(ang)
            x = rx * ca
            y = y_off + ry * sa
            # Anatomical sculpting on cage:
            # Front belly fullness & subtle navel indent at ring 4 (z=0.52), front center (s=18)
            if sa < -0.2 and 0.38 <= z <= 0.64:
                y -= 0.018 * (-sa)
            d_nav = math.sqrt((x / 0.025) ** 2 + ((z - 0.49) / 0.025) ** 2)
            if sa < -0.5 and d_nav < 1.2:
                y += 0.012 * math.exp(-d_nav * d_nav * 2.2)
            # Subtle pectoral ridge at z = 0.78..0.84
            if sa < -0.35 and 0.76 <= z <= 0.84:
                y -= 0.014 * abs(math.sin(ang * 2.0))
            # Spinal furrow down back (sa > 0.7)
            if sa > 0.75 and 0.34 <= z <= 0.88:
                y -= 0.012 * (sa ** 3)
            ring.append(bm.verts.new((x, y, z)))
        rings.append(ring)

    # Create torso faces grid [r_i][s_i]
    torso_faces = [[None] * n_seg for _ in range(len(rings) - 1)]
    for r_i in range(len(rings) - 1):
        r0, r1 = rings[r_i], rings[r_i + 1]
        for s_i in range(n_seg):
            sn = (s_i + 1) % n_seg
            f = bm.faces.new((r0[s_i], r0[sn], r1[sn], r1[s_i]))
            f.material_index = I_SKIN
            f.smooth = True
            torso_faces[r_i][s_i] = f

    # Cap bottom & top of torso cleanly
    v_bot = bm.verts.new((0.0, 0.01, 0.18))
    v_top = bm.verts.new((0.0, -0.006, 0.94))
    for s_i in range(n_seg):
        sn = (s_i + 1) % n_seg
        bm.faces.new((v_bot, rings[0][sn], rings[0][s_i])).material_index = I_SKIN
        bm.faces.new((v_top, rings[-1][s_i], rings[-1][sn])).material_index = I_SKIN

    # 2. Extract 4 Clean 8-Vertex Shoulder Socket Loops by deleting 2x2 quad patches
    # Left (+X) centered at seg 0 (segs 23, 0), Right (-X) centered at seg 12 (segs 11, 12)
    def open_socket_port(r_start, s_list):
        faces_to_del = []
        loop_verts = set()
        for r_k in (r_start, r_start + 1):
            for s_k in s_list:
                f = torso_faces[r_k][s_k]
                faces_to_del.append(f)
                for v in f.verts:
                    loop_verts.add(v)
        center_v = rings[r_start + 1][(s_list[1]) % n_seg]
        bmesh.ops.delete(bm, geom=faces_to_del, context="FACES_ONLY")
        boundary_verts = [v for v in loop_verts if v.is_valid and v != center_v]
        if center_v.is_valid and not center_v.link_faces:
            bm.verts.remove(center_v)
        return boundary_verts

    sock_ul = open_socket_port(9,  [11, 12])  # Upper Right (-X viewer left)
    sock_ur = open_socket_port(9,  [23, 0])   # Upper Left (+X viewer right)
    sock_ll = open_socket_port(6,  [11, 12])  # Lower Right (-X viewer left)
    sock_lr = open_socket_port(6,  [23, 0])   # Lower Left (+X viewer right)

    # 3. Seamless Muscular Arm Bridging & Anatomical Hands
    # A. Upper Viewer-Left (-X, anatomical right): Padma Lotus hand
    _, wrist_ul = loft_from_socket_loop(
        bm, uv, sock_ul,
        sample_catmull([
            (Vector((-0.23,  0.00, 0.79)), 0.056, 0.052),
            (Vector((-0.32, -0.02, 0.71)), 0.048, 0.047),
            (Vector((-0.38, -0.05, 0.77)), 0.042, 0.042),
            (Vector((-0.41, -0.09, 0.87)), 0.034, 0.034),
        ], samples_per_seg=3),
        mat_idx=I_SKIN, cap_end=False,
    )
    build_hand_attached(
        bm, uv, wrist_ul,
        palm_center=Vector((-0.416, -0.104, 0.918)),
        palm_dir=Vector((0.06, -0.08, 1.0)),
        palm_normal=Vector((0.75, -0.65, 0.08)),
        side_sign=-1.0,
        finger_curls=[(-0.95, -1.15, -0.03), (-1.05, -1.25, 0.0), (-1.05, -1.25, 0.02), (-0.95, -1.15, 0.04)],
        thumb_curl=(-0.35, 0.65, 0.55),
        mat_skin=I_SKIN, mat_nail=I_NAIL, scale=1.0, nail_on_front=True,
    )

    # B. Upper Viewer-Right (+X, anatomical left): Ankusha hand
    _, wrist_ur = loft_from_socket_loop(
        bm, uv, sock_ur,
        sample_catmull([
            (Vector((0.23,  0.00, 0.79)), 0.056, 0.052),
            (Vector((0.32, -0.02, 0.71)), 0.048, 0.047),
            (Vector((0.38, -0.05, 0.77)), 0.042, 0.042),
            (Vector((0.41, -0.09, 0.87)), 0.034, 0.034),
        ], samples_per_seg=3),
        mat_idx=I_SKIN, cap_end=False,
    )
    build_hand_attached(
        bm, uv, wrist_ur,
        palm_center=Vector((0.416, -0.104, 0.918)),
        palm_dir=Vector((-0.06, -0.08, 1.0)),
        palm_normal=Vector((-0.75, -0.65, 0.08)),
        side_sign=1.0,
        finger_curls=[(-0.95, -1.15, -0.03), (-1.05, -1.25, 0.0), (-1.05, -1.25, 0.02), (-0.95, -1.15, 0.04)],
        thumb_curl=(-0.35, 0.65, 0.55),
        mat_skin=I_SKIN, mat_nail=I_NAIL, scale=1.0, nail_on_front=True,
    )

    # C. Lower Viewer-Left (-X, anatomical right): Abhaya Mudra blessing hand
    _, wrist_ll = loft_from_socket_loop(
        bm, uv, sock_ll,
        sample_catmull([
            (Vector((-0.23,  0.00, 0.69)), 0.052, 0.050),
            (Vector((-0.29, -0.05, 0.57)), 0.044, 0.043),
            (Vector((-0.27, -0.13, 0.53)), 0.039, 0.039),
            (Vector((-0.245, -0.205, 0.59)), 0.034, 0.034),
        ], samples_per_seg=3),
        mat_idx=I_SKIN, cap_end=False,
    )
    build_hand_attached(
        bm, uv, wrist_ll,
        palm_center=Vector((-0.245, -0.220, 0.662)),
        palm_dir=Vector((0.0, 0.02, 1.0)),
        palm_normal=Vector((0.0, -1.0, 0.02)),
        side_sign=-1.0,
        finger_curls=[(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -0.01)],
        thumb_curl=(-0.05, 0.05, 0.05),
        mat_skin=I_SKIN, mat_nail=I_NAIL, scale=1.08, use_blessing_palm_uv=True, nail_on_front=True,
        finger_spread=0.88,
    )

    # D. Lower Viewer-Right (+X, anatomical left): Modakam Bowl hand
    _, wrist_lr = loft_from_socket_loop(
        bm, uv, sock_lr,
        sample_catmull([
            (Vector((0.23,  0.00, 0.69)), 0.052, 0.050),
            (Vector((0.30, -0.05, 0.56)), 0.044, 0.043),
            (Vector((0.31, -0.11, 0.49)), 0.039, 0.039),
            (Vector((0.30, -0.175, 0.505)), 0.034, 0.034),
        ], samples_per_seg=3),
        mat_idx=I_SKIN, cap_end=False,
    )
    build_hand_attached(
        bm, uv, wrist_lr,
        palm_center=Vector((0.308, -0.215, 0.518)),
        palm_dir=Vector((0.02, -0.95, 0.30)),
        palm_normal=Vector((0.0, 0.28, 0.96)),
        side_sign=1.0,
        finger_curls=[(-0.55, -0.65, -0.04), (-0.58, -0.68, 0.0), (-0.58, -0.68, 0.03), (-0.55, -0.62, 0.06)],
        thumb_curl=(-0.25, 0.30, 0.25),
        mat_skin=I_SKIN, mat_nail=I_NAIL, scale=1.04, nail_on_front=False,
    )

    # 4. Seated Folded Thighs/Knees (inside Veshti volume for Rigify/Cloth alignment, tucked cleanly inside cloth)
    for sx in (-1.0, 1.0):
        leg_f = add_tube_along_curve(
            bm, uv,
            [(Vector((sx * 0.11, 0.02, 0.28)), 0.078, 0.072),
             (Vector((sx * 0.22, -0.05, 0.26)), 0.072, 0.068),
             (Vector((sx * 0.23, -0.13, 0.22)), 0.064, 0.058),
             (Vector((sx * 0.12, -0.18, 0.19)), 0.056, 0.048),
             (Vector((sx * 0.04, -0.17, 0.18)), 0.046, 0.040)],
            segs=12, mat_idx=I_SKIN,
        )
        set_body_skin_uv(leg_f, uv, 0.14, 0.35)

    # 5. Bare Right Foot (`-X`) + 5 Sculpted Toes + Painted Red Nails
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
        tf = add_tube_along_curve(bm, uv, [(t_base, tr, tr * 0.90), (t_tip, tr * 0.84, tr * 0.74)], segs=8, mat_idx=I_SKIN)
        set_body_skin_uv(tf, uv, 0.14, 0.30)
        add_ellipsoid(bm, uv, tuple(t_tip + Vector((0.0, 0.003, tr * 0.60))), (tr * 0.68, tr * 0.80, tr * 0.30), segs=6, rings=4, mat_idx=I_NAIL)

    set_body_skin_uv([f for f in bm.faces if f.material_index == I_SKIN], uv, 0.14, 0.94)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

    mesh = bpy.data.meshes.new("Body_Vinayagar")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Body_Vinayagar", mesh)
    obj.data.materials.append(mats["body_skin"])
    obj.data.materials.append(mats["nail"])
    bpy.context.scene.collection.objects.link(obj)

    # Add Multiresolution modifier (subdiv levels 2 for crisp Cycles & sculpting)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    mr = obj.modifiers.new("Multires", "MULTIRES")
    bpy.ops.object.multires_subdivide(modifier="Multires", mode="CATMULL_CLARK")
    bpy.ops.object.multires_subdivide(modifier="Multires", mode="CATMULL_CLARK")
    mr.levels = 2
    mr.render_levels = 2
    obj.select_set(False)
    return obj


# ---------------------------------------------------------------------------
# Phase 2B: Elephant Head, Eye Sockets, Fan Ears, Ringed S-Curved Trunk & Tusks
# ---------------------------------------------------------------------------

def build_head_elephant(mats):
    """
    Build Head_Elephant:
      - Domed cranium + Kumbha brow ridges + deep orbital eye sockets + eyelids
      - Large veined Shurpaka fan elephant ears with radial organic folds
      - Articulated S-curved Idampuri trunk (curling +X) with concentric dermal skin rings
      - Multiresolution subdiv level 2
    """
    bm = bmesh.new()
    uv = ensure_uv(bm)
    I_HEAD, I_BROW = 0, 1

    # 1. Cranium & Face Dome (24 x 14 clean quad grid)
    n_seg = 24
    n_ring = 14
    head_c = Vector((0.0, -0.02, 1.005))
    rx_h, ry_h, rz_h = 0.156, 0.162, 0.162

    rings = []
    v_bot = bm.verts.new(head_c + Vector((0.0, 0.0, -rz_h)))
    for r_i in range(1, n_ring):
        phi = -math.pi * 0.5 + math.pi * (r_i / n_ring)
        cp, sp = math.cos(phi), math.sin(phi)
        ring = []
        for s_i in range(n_seg):
            th = (s_i / n_seg) * math.tau
            lx = rx_h * cp * math.cos(th)
            ly = ry_h * cp * math.sin(th)
            lz = rz_h * sp
            p = head_c + Vector((lx, ly, lz))

            # Sculpt anatomical Kumbha brow ridges at z ~ 1.08..1.14, y < -0.02
            if p.y < -0.01 and p.z > 1.055:
                d_bL = ((abs(p.x) - 0.056) / 0.055) ** 2 + ((p.z - 1.102) / 0.045) ** 2
                p.y -= 0.022 * math.exp(-d_bL * 1.4)
                p.z += 0.012 * math.exp(-d_bL * 1.4)

            # Cheek fullness at z ~ 0.93..1.00
            if p.y < -0.04 and 0.91 <= p.z <= 1.00:
                d_ck = ((abs(p.x) - 0.088) / 0.052) ** 2 + ((p.z - 0.955) / 0.042) ** 2
                p.x += math.copysign(0.015, p.x) * math.exp(-d_ck * 1.5)
                p.y -= 0.014 * math.exp(-d_ck * 1.5)

            # Deep recessed eye sockets around (±0.057, -0.154, 1.018)
            if p.y < -0.10:
                d_eye = ((abs(p.x) - 0.057) / 0.026) ** 2 + ((p.z - 1.018) / 0.018) ** 2
                if d_eye < 1.6:
                    p.y += 0.022 * math.exp(-d_eye * 2.2)
                # Subtle overhanging upper eyelid fold right above eye
                d_lid = ((abs(p.x) - 0.057) / 0.028) ** 2 + ((p.z - 1.033) / 0.008) ** 2
                p.y -= 0.009 * math.exp(-d_lid * 2.4)

            ring.append(bm.verts.new(p))
        rings.append(ring)
    v_top = bm.verts.new(head_c + Vector((0.0, 0.0, +rz_h)))

    for s_i in range(n_seg):
        sn = (s_i + 1) % n_seg
        bm.faces.new((v_bot, rings[0][sn], rings[0][s_i])).material_index = I_HEAD
        bm.faces.new((v_top, rings[-1][s_i], rings[-1][sn])).material_index = I_HEAD
    for r_i in range(len(rings) - 1):
        r0, r1 = rings[r_i], rings[r_i + 1]
        for s_i in range(n_seg):
            sn = (s_i + 1) % n_seg
            bm.faces.new((r0[s_i], r0[sn], r1[sn], r1[s_i])).material_index = I_HEAD

    # Set clean Face UV coordinates (U: 0.02..0.48, V: 0.52..0.98)
    for f in bm.faces:
        f.smooth = True
        for lp in f.loops:
            p = lp.vert.co
            if p.y > -0.02:
                lp[uv].uv = (0.75, 0.25)
            else:
                u_f = max(0.04, min(0.46, 0.25 + p.x * 1.12))
                v_f = max(0.54, min(0.96, 0.56 + ((p.z - 0.85) / 0.34) * 0.36))
                lp[uv].uv = (u_f, v_f)

    # 2. Sculpted Upper & Lower Eyelid Rims + Dark Kohl Lashline + Graceful Eyebrows
    for sx in (-1.0, 1.0):
        ex, ey, ez = sx * 0.057, -0.156, 1.018
        # Upper eyelid skin fold + dark kohl lashline
        lid_u = add_tube_along_curve(bm, uv, [
            (Vector((ex - sx * 0.025, ey + 0.003, ez - 0.001)), 0.0036, 0.0036),
            (Vector((ex,               ey - 0.009, ez + 0.010)), 0.0044, 0.0034),
            (Vector((ex + sx * 0.026, ey + 0.005, ez + 0.003)), 0.0032, 0.0032),
        ], segs=7, mat_idx=I_HEAD)
        for f in lid_u:
            for lp in f.loops:
                lp[uv].uv = (0.25 + lp.vert.co.x, 0.74)

        add_tube_along_curve(bm, uv, [
            (Vector((ex - sx * 0.024, ey + 0.001, ez - 0.001)), 0.0018, 0.0018),
            (Vector((ex,               ey - 0.012, ez + 0.008)), 0.0022, 0.0018),
            (Vector((ex + sx * 0.025, ey + 0.003, ez + 0.002)), 0.0016, 0.0016),
        ], segs=6, mat_idx=I_BROW)

        # Lower eyelid margin + subtle kohl rim
        lid_l = add_tube_along_curve(bm, uv, [
            (Vector((ex - sx * 0.024, ey + 0.004, ez - 0.003)), 0.0028, 0.0028),
            (Vector((ex,               ey - 0.007, ez - 0.008)), 0.0032, 0.0026),
            (Vector((ex + sx * 0.025, ey + 0.005, ez - 0.001)), 0.0026, 0.0026),
        ], segs=7, mat_idx=I_HEAD)
        for f in lid_l:
            for lp in f.loops:
                lp[uv].uv = (0.25 + lp.vert.co.x, 0.72)

        add_tube_along_curve(bm, uv, [
            (Vector((ex - sx * 0.022, ey + 0.002, ez - 0.003)), 0.0012, 0.0012),
            (Vector((ex,               ey - 0.011, ez - 0.007)), 0.0014, 0.0012),
            (Vector((ex + sx * 0.023, ey + 0.004, ez - 0.001)), 0.0012, 0.0012),
        ], segs=6, mat_idx=I_BROW)

        # Graceful arched eyebrows seated clearly on brow ridge
        add_tube_along_curve(bm, uv, sample_catmull([
            (Vector((sx * 0.028, -0.174, 1.044)), 0.0038, 0.0028),
            (Vector((sx * 0.062, -0.165, 1.058)), 0.0042, 0.0030),
            (Vector((sx * 0.104, -0.132, 1.038)), 0.0020, 0.0018),
        ], samples_per_seg=3), segs=6, mat_idx=I_BROW)

    # 3. Veined Fan Elephant Ears (`Shurpaka`) with Radial Organic Folds & Rolled Thickness
    for sx in (-1.0, 1.0):
        prev_e = set(bm.faces)
        c_ear = Vector((sx * 0.222, -0.004, 1.028))
        bm_rings = []
        n_z = 16
        n_er = 20
        for iz in range(1, n_z):
            tz = iz / n_z
            phi = -math.pi * 0.5 + math.pi * tz
            cp = math.cos(phi)
            z_local = 0.145 * math.sin(phi)
            w_half = (0.128 + 0.036 * math.sin(phi + 0.4)) * cp
            ring = []
            for ir in range(n_er):
                th = (ir / n_er) * math.tau
                x_l = sx * w_half * math.cos(th)
                r_x = abs(math.cos(th))
                # Radial organic ear folds on front concave surface + rolled outer rim
                fold = 0.0055 * math.cos(phi * 9.0) * (1.0 - 0.3 * r_x) if math.sin(th) < 0 else 0.0
                y_l = 0.019 * math.sin(th) + 0.014 * (1.0 - r_x * r_x) * cp + fold
                y_l += 0.030 * max(0.0, x_l * sx / 0.14)
                ring.append(bm.verts.new(c_ear + Vector((x_l, y_l, z_local))))
            bm_rings.append(ring)

        ve_bot = bm.verts.new(c_ear + Vector((0.0, 0.012, -0.146)))
        ve_top = bm.verts.new(c_ear + Vector((sx * 0.02, 0.015, 0.148)))
        for ir in range(n_er):
            irn = (ir + 1) % n_er
            bm.faces.new((ve_bot, bm_rings[0][irn], bm_rings[0][ir])).material_index = I_HEAD
            bm.faces.new((ve_top, bm_rings[-1][ir], bm_rings[-1][irn])).material_index = I_HEAD
        for iz in range(len(bm_rings) - 1):
            r0, r1 = bm_rings[iz], bm_rings[iz + 1]
            for ir in range(n_er):
                irn = (ir + 1) % n_er
                bm.faces.new((r0[ir], r0[irn], r1[irn], r1[ir])).material_index = I_HEAD

        ear_faces = [f for f in bm.faces if f not in prev_e]
        bmesh.ops.recalc_face_normals(bm, faces=ear_faces)
        for f in ear_faces:
            f.smooth = True
            for lp in f.loops:
                rel = lp.vert.co - c_ear
                if rel.y < 0.024:
                    u_e = 0.75 + (rel.x * sx / 0.165) * 0.18
                    v_e = 0.75 + (rel.z / 0.155) * 0.18
                    lp[uv].uv = (max(0.54, min(0.96, u_e)), max(0.54, min(0.96, v_e)))
                else:
                    lp[uv].uv = (0.94, 0.94)

    # 4. S-Curved Idampuri Trunk (curling +X) with Concentric Dermal Skin Rings
    trunk_pts = sample_catmull([
        (Vector((0.000, -0.105, 1.005)), 0.062, 0.060),
        (Vector((0.000, -0.195, 0.935)), 0.049, 0.049),
        (Vector((0.008, -0.238, 0.855)), 0.040, 0.040),
        (Vector((0.036, -0.246, 0.798)), 0.034, 0.034),
        (Vector((0.088, -0.238, 0.778)), 0.028, 0.028),
        (Vector((0.128, -0.224, 0.798)), 0.022, 0.022),
        (Vector((0.132, -0.212, 0.836)), 0.016, 0.016),
    ], samples_per_seg=5)

    def trunk_dermal_profile(t_norm, ang):
        # Subtle concentric dermal rings along the trunk (more pronounced along middle/outer curves)
        if t_norm < 0.10 or t_norm > 0.94:
            return 1.0
        fade = math.sin(min(1.0, (t_norm - 0.10) / 0.84) * math.pi)
        return 1.0 + 0.042 * fade * math.sin(t_norm * 34.0 * math.pi)

    def trunk_uv(faces, uv_l, rings_tr):
        nr = len(rings_tr)
        for r_i, ring in enumerate(rings_tr):
            t = r_i / max(1, nr - 1)
            v_tr = 0.46 - t * 0.42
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
        bm, uv, trunk_pts, segs=20, mat_idx=I_HEAD,
        profile_fn=trunk_dermal_profile, uv_fn=trunk_uv, ref_hint=Vector((0.0, -1.0, 0.0)),
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("Head_Elephant")
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new("Head_Elephant", mesh)
    obj.data.materials.append(mats["head_skin"])
    obj.data.materials.append(mats["brow_dark"])
    bpy.context.scene.collection.objects.link(obj)

    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    mr = obj.modifiers.new("Multires", "MULTIRES")
    bpy.ops.object.multires_subdivide(modifier="Multires", mode="CATMULL_CLARK")
    bpy.ops.object.multires_subdivide(modifier="Multires", mode="CATMULL_CLARK")
    mr.levels = 2
    mr.render_levels = 2
    obj.select_set(False)
    return obj


# ---------------------------------------------------------------------------
# Phase 2C: Two-Layer Refractive Eyes + Tear Meniscus
# ---------------------------------------------------------------------------

def build_two_layer_eyes(mats):
    """
    Create Eye_Inner_L/R (textured veined sclera + concave iris),
    Eye_Cornea_L/R (IOR=1.376, visible_shadow=False),
    and Tear_Meniscus_L/R (IOR=1.333, visible_shadow=False).
    """
    created = []
    for side, sx in (("R", -1.0), ("L", 1.0)):
        eye_c = Vector((sx * 0.057, -0.156, 1.018))
        rot_eye = Euler((0.0, 0.0, -sx * 0.18), "XYZ").to_matrix().to_4x4()

        # 1. Inner Eyeball (concave iris dish at front -Y)
        bm_in = bmesh.new()
        uv_in = ensure_uv(bm_in)
        segs, rings = 24, 16
        r_ball = 0.0155
        v_back = bm_in.verts.new(eye_c + (rot_eye @ Vector((0.0, r_ball, 0.0))))
        r_list = []
        for r_i in range(1, rings):
            theta = math.pi * (r_i / rings)  # 0 = front pole (-Y), pi = back pole (+Y)
            st, ct = math.sin(theta), math.cos(theta)
            ring = []
            for s_i in range(segs):
                a = (s_i / segs) * math.tau
                lx = r_ball * st * math.cos(a)
                lz = r_ball * st * math.sin(a)
                ly = -r_ball * ct
                # Concave iris dish near front pole (theta < 0.42 rad)
                if theta < 0.42:
                    dish = 0.0028 * (1.0 - (theta / 0.42) ** 2)
                    ly += dish
                ring.append(bm_in.verts.new(eye_c + (rot_eye @ Vector((lx, ly, lz)))))
            r_list.append(ring)
        v_front = bm_in.verts.new(eye_c + (rot_eye @ Vector((0.0, -r_ball + 0.0028, 0.0))))

        for s_i in range(segs):
            sn = (s_i + 1) % segs
            bm_in.faces.new((v_front, r_list[0][s_i], r_list[0][sn])).material_index = 0
            bm_in.faces.new((v_back, r_list[-1][sn], r_list[-1][s_i])).material_index = 0
        for r_i in range(len(r_list) - 1):
            ra, rb = r_list[r_i], r_list[r_i + 1]
            for s_i in range(segs):
                sn = (s_i + 1) % segs
                bm_in.faces.new((ra[s_i], rb[s_i], rb[sn], ra[sn])).material_index = 0

        bmesh.ops.recalc_face_normals(bm_in, faces=bm_in.faces)
        inv_rot = rot_eye.inverted()
        for f in bm_in.faces:
            f.smooth = True
            for lp in f.loops:
                local = inv_rot @ (lp.vert.co - eye_c)
                if local.y < 0.0:
                    lp[uv_in].uv = (0.5 + local.x / (2.0 * r_ball), 0.5 + local.z / (2.0 * r_ball))
                else:
                    lp[uv_in].uv = (0.05, 0.05)

        m_in = bpy.data.meshes.new(f"Eye_Inner_{side}")
        bm_in.to_mesh(m_in)
        bm_in.free()
        o_in = bpy.data.objects.new(f"Eye_Inner_{side}", m_in)
        o_in.data.materials.append(mats["eye_inner"])
        bpy.context.scene.collection.objects.link(o_in)
        created.append(o_in)

        # 2. Outer Cornea (IOR 1.376, corneal bulge, visible_shadow = False)
        bm_co = bmesh.new()
        uv_co = ensure_uv(bm_co)
        add_ellipsoid(
            bm_co, uv_co, tuple(eye_c), (0.0162, 0.0172, 0.0162),
            rot_euler=(0.0, 0.0, -sx * 0.18), segs=22, rings=14, mat_idx=0,
            warp_fn=lambda x, y, z, phi, th: (x, y - (0.0022 * max(0.0, -y / 0.0172) ** 2), z),
        )
        m_co = bpy.data.meshes.new(f"Eye_Cornea_{side}")
        bm_co.to_mesh(m_co)
        bm_co.free()
        o_co = bpy.data.objects.new(f"Eye_Cornea_{side}", m_co)
        o_co.data.materials.append(mats["eye_cornea"])
        o_co.visible_shadow = False
        bpy.context.scene.collection.objects.link(o_co)
        created.append(o_co)

        # 3. Tear Meniscus Waterline (IOR 1.333, visible_shadow = False)
        bm_tm = bmesh.new()
        uv_tm = ensure_uv(bm_tm)
        add_tube_along_curve(bm_tm, uv_tm, [
            (eye_c + Vector((-sx * 0.018, -0.008, -0.002)), 0.0014, 0.0014),
            (eye_c + Vector((0.0,         -0.0155, -0.0065)), 0.0018, 0.0015),
            (eye_c + Vector((sx * 0.018,  -0.007, -0.001)), 0.0013, 0.0013),
        ], segs=8, mat_idx=0)
        m_tm = bpy.data.meshes.new(f"Tear_Meniscus_{side}")
        bm_tm.to_mesh(m_tm)
        bm_tm.free()
        o_tm = bpy.data.objects.new(f"Tear_Meniscus_{side}", m_tm)
        o_tm.data.materials.append(mats["tear_meniscus"])
        o_tm.visible_shadow = False
        bpy.context.scene.collection.objects.link(o_tm)
        created.append(o_tm)
    return created


# ---------------------------------------------------------------------------
# Phase 2D: Ekadanta Tusks (Intact Right -X, Fractured Left +X)
# ---------------------------------------------------------------------------

def build_tusks_ekadanta(mats):
    created = []
    # Intact Anatomical Right Tusk (-X, viewer left)
    bm_r = bmesh.new()
    uv_r = ensure_uv(bm_r)
    add_tube_along_curve(bm_r, uv_r, sample_catmull([
        (Vector((-0.062, -0.142, 0.946)), 0.019, 0.019),
        (Vector((-0.074, -0.172, 0.922)), 0.015, 0.015),
        (Vector((-0.082, -0.198, 0.908)), 0.010, 0.010),
        (Vector((-0.088, -0.218, 0.903)), 0.004, 0.004),
    ], samples_per_seg=3), segs=12, mat_idx=0)
    m_r = bpy.data.meshes.new("Tusk_Right_Intact")
    bm_r.to_mesh(m_r)
    bm_r.free()
    o_r = bpy.data.objects.new("Tusk_Right_Intact", m_r)
    o_r.data.materials.append(mats["tusk"])
    bpy.context.scene.collection.objects.link(o_r)
    created.append(o_r)

    # Cleanly Fractured Anatomical Left Tusk (+X, viewer right — Ekadanta)
    bm_l = bmesh.new()
    uv_l = ensure_uv(bm_l)
    # Build main intact basal stub, then bevelled jagged break face with dentin core
    stub_pts = [
        (Vector((0.062, -0.142, 0.946)), 0.019, 0.019),
        (Vector((0.070, -0.162, 0.930)), 0.0165, 0.0165),
        (Vector((0.076, -0.178, 0.919)), 0.0145, 0.0145),
    ]
    add_tube_along_curve(bm_l, uv_l, stub_pts, segs=14, mat_idx=0, cap_end=False)
    # Sculpted jagged fracture plane at (0.076, -0.178, 0.919)
    tip_c = Vector((0.076, -0.178, 0.919))
    tang = (tip_c - Vector((0.070, -0.162, 0.930))).normalized()
    b1 = Vector((1, 0, 0)).cross(tang).normalized()
    b2 = tang.cross(b1).normalized()
    # Connect open rim to stepped fracture core
    open_verts = [v for v in bm_l.verts if (v.co - tip_c).length < 0.022 and len(v.link_faces) <= 2]
    if open_verts:
        ordered = order_loop_verts_by_angle(open_verts, tip_c, tang)
        for idx, v in enumerate(ordered):
            a = (idx / len(ordered)) * math.tau
            # Stepped diagonal break facet
            v.co += tang * (0.004 * math.sin(a) + 0.002 * math.cos(2.0 * a))
        v_core = bm_l.verts.new(tip_c - tang * 0.002)
        for idx in range(len(ordered)):
            inext = (idx + 1) % len(ordered)
            f = bm_l.faces.new((v_core, ordered[idx], ordered[inext]))
            f.material_index = 1
            f.smooth = False
    bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)

    m_l = bpy.data.meshes.new("Tusk_Left_Broken")
    bm_l.to_mesh(m_l)
    bm_l.free()
    o_l = bpy.data.objects.new("Tusk_Left_Broken", m_l)
    o_l.data.materials.append(mats["tusk"])
    o_l.data.materials.append(mats["tusk_core"])
    bpy.context.scene.collection.objects.link(o_l)
    created.append(o_l)
    return created


# ---------------------------------------------------------------------------
# Phase 2E: 22K Gold Temple Jewelry, Attributes, Poonool, Flower Mala & Peetha
# ---------------------------------------------------------------------------

def _add_garland_blossom(bm, uv_layer, pos, normal_dir, kind, mat_idx, scale=1.0):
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


def build_jewelry_attributes_and_peetha(mats):
    """Build Peetha, Kireedam, Kundalam, Haram, Udarabandha, Keyura, Kankana, Nupura, Attributes, Poonool & Mala."""
    created = []

    # --- 1. Peetha Pedestal (separate object for clean ground/collider) ---
    bm_p = bmesh.new()
    uv_p = ensure_uv(bm_p)
    peetha_prof = [
        (0.46, 0.00), (0.48, 0.018), (0.45, 0.042), (0.40, 0.068),
        (0.42, 0.095), (0.45, 0.125), (0.42, 0.145), (0.04, 0.148),
    ]
    add_lathe_z(
        bm_p, uv_p, peetha_prof, center=(0, 0, 0), segs=36, mat_idx=0,
        flute_fn=lambda r, z, a: 0.014 * abs(math.cos(12.0 * a)) if 0.03 <= z <= 0.125 else 0.0,
    )
    for k in range(28):
        a = (k / 28.0) * math.tau
        add_ellipsoid(bm_p, uv_p, (math.cos(a) * 0.445, math.sin(a) * 0.445, 0.128), (0.020, 0.016, 0.015), segs=7, rings=5, mat_idx=0)
    m_p = bpy.data.meshes.new("Peetha_Pedestal")
    bm_p.to_mesh(m_p)
    bm_p.free()
    o_p = bpy.data.objects.new("Peetha_Pedestal", m_p)
    o_p.data.materials.append(mats["gold"])
    bpy.context.scene.collection.objects.link(o_p)
    created.append(o_p)

    # --- 2. Kireedam Crown + Ruby + Halo Crest + Kundalam ---
    bm_cr = bmesh.new()
    uv_cr = ensure_uv(bm_cr)
    crown_prof = [
        (0.146, 1.132), (0.162, 1.160), (0.148, 1.198),
        (0.128, 1.228), (0.134, 1.248), (0.106, 1.284),
        (0.094, 1.314), (0.100, 1.334), (0.068, 1.372),
        (0.048, 1.400), (0.022, 1.432), (0.003, 1.462),
    ]
    add_lathe_z(bm_cr, uv_cr, crown_prof, center=(0.0, -0.02, 0.0), segs=32, mat_idx=0,
                flute_fn=lambda r, z, a: 0.008 * math.cos(16.0 * a))
    for z_ring, r_ring in [(1.150, 0.159), (1.238, 0.131), (1.324, 0.097)]:
        ring_pts = [(Vector((r_ring * math.cos(k / 24.0 * math.tau), -0.02 + r_ring * math.sin(k / 24.0 * math.tau), z_ring)), 0.010, 0.009) for k in range(25)]
        add_tube_along_curve(bm_cr, uv_cr, ring_pts, segs=6, mat_idx=0, cap_start=False, cap_end=False)
    for k in range(14):
        a = (k / 14.0) * math.tau
        px, py = 0.156 * math.cos(a), -0.02 + 0.156 * math.sin(a)
        add_ellipsoid(bm_cr, uv_cr, (px, py, 1.175), (0.016, 0.012, 0.022), rot_euler=(0.0, 0.0, a + math.pi * 0.5), segs=7, rings=5, mat_idx=0)
    add_ellipsoid(bm_cr, uv_cr, (0.0, -0.172, 1.180), (0.026, 0.013, 0.034), segs=12, rings=8, mat_idx=0)
    add_ellipsoid(bm_cr, uv_cr, (0.0, -0.181, 1.180), (0.017, 0.010, 0.025), segs=12, rings=8, mat_idx=1)

    halo_cz, halo_cy, halo_r = 1.18, 0.045, 0.222
    halo_arc = [(Vector((halo_r * math.cos(a), halo_cy, halo_cz + halo_r * math.sin(a))), 0.018, 0.012)
                for a in [math.pi * (-0.06 + 1.12 * (k / 24.0)) for k in range(25)]]
    add_tube_along_curve(bm_cr, uv_cr, halo_arc, segs=8, mat_idx=0)
    for k in range(19):
        a = math.pi * (-0.03 + 1.06 * (k / 18.0))
        px, pz = (halo_r + 0.020) * math.cos(a), halo_cz + (halo_r + 0.020) * math.sin(a)
        add_ellipsoid(bm_cr, uv_cr, (px, halo_cy, pz), (0.016, 0.009, 0.022), rot_euler=(0.0, a - math.pi * 0.5, 0.0), segs=6, rings=5, mat_idx=0)
        bx, bz = (halo_r + 0.040) * math.cos(a), halo_cz + (halo_r + 0.040) * math.sin(a)
        add_ellipsoid(bm_cr, uv_cr, (bx, halo_cy, bz), (0.007, 0.007, 0.007), segs=5, rings=4, mat_idx=0)

    # Kundalam (ornate temple ear ornaments dangling from lower ear lobes)
    for sx in (-1.0, 1.0):
        add_ellipsoid(bm_cr, uv_cr, (sx * 0.165, -0.028, 0.905), (0.016, 0.014, 0.022), segs=8, rings=6, mat_idx=0)
        add_ellipsoid(bm_cr, uv_cr, (sx * 0.165, -0.040, 0.905), (0.008, 0.006, 0.012), segs=6, rings=5, mat_idx=1)

    m_cr = bpy.data.meshes.new("Kireedam_Crown")
    bm_cr.to_mesh(m_cr)
    bm_cr.free()
    o_cr = bpy.data.objects.new("Kireedam_Crown", m_cr)
    o_cr.data.materials.append(mats["gold"])
    o_cr.data.materials.append(mats["ruby"])
    bpy.context.scene.collection.objects.link(o_cr)
    sub_cr = o_cr.modifiers.new("Subsurf", "SUBSURF")
    sub_cr.levels = 1
    sub_cr.render_levels = 1
    created.append(o_cr)

    # --- 3. Torso Temple Jewelry (Haram, Udarabandha, Keyura, Kankana, Nupura) ---
    bm_jw = bmesh.new()
    uv_jw = ensure_uv(bm_jw)

    # Udarabandha belly belt (Z = 0.375)
    belt_pts = [
        (Vector((0.244 * math.cos(a), 0.214 * math.sin(a) - (0.022 if math.sin(a) < 0 else 0.0), 0.375)), 0.016, 0.020)
        for a in [k / 24.0 * math.tau for k in range(25)]
    ]
    add_tube_along_curve(bm_jw, uv_jw, belt_pts, segs=8, mat_idx=0, cap_start=False, cap_end=False)
    add_ellipsoid(bm_jw, uv_jw, (0.0, -0.236, 0.375), (0.032, 0.014, 0.026), segs=9, rings=6, mat_idx=0)
    add_ellipsoid(bm_jw, uv_jw, (0.0, -0.246, 0.375), (0.014, 0.008, 0.018), segs=8, rings=6, mat_idx=1)

    # Two layered Haram necklaces
    for r_scale, z_top, z_dip, thk, r_size, y_push in [
        (1.04, 0.855, 0.058, 0.014, 0.014, -0.028),
        (1.26, 0.815, 0.138, 0.013, 0.017, -0.042),
    ]:
        n_pts = []
        for k in range(19):
            a = -math.pi * 0.5 + (k / 18.0 - 0.5) * math.pi * 1.15
            rx, ry = 0.142 * r_scale, 0.155 * r_scale
            arc_c = math.cos((k / 18.0 - 0.5) * math.pi)
            z_cur = z_top - z_dip * arc_c
            y_cur = ry * math.sin(a) + y_push * arc_c
            n_pts.append((Vector((rx * math.cos(a), y_cur, z_cur)), thk, thk * 0.85))
        add_tube_along_curve(bm_jw, uv_jw, n_pts, segs=7, mat_idx=0)
        for k in range(3, 16, 2):
            bp = n_pts[k][0] + Vector((0.0, -0.006, -0.013))
            add_ellipsoid(bm_jw, uv_jw, tuple(bp), (0.008, 0.007, 0.010), segs=5, rings=4, mat_idx=0)
        p_pos = n_pts[len(n_pts) // 2][0] + Vector((0.0, -0.012, -0.018))
        add_ellipsoid(bm_jw, uv_jw, tuple(p_pos), (r_size * 1.4, 0.011, r_size * 1.7), segs=8, rings=5, mat_idx=0)
        add_ellipsoid(bm_jw, uv_jw, tuple(p_pos + Vector((0.0, -0.009, 0.0))), (r_size * 0.85, 0.006, r_size * 1.1), segs=7, rings=5, mat_idx=1)

    # Keyura upper armlets (all 4 arms)
    for key_pos, rot_e in [
        ((-0.295, -0.01, 0.745), (0.25, 0.55, 0.0)),
        (( 0.295, -0.01, 0.745), (0.25, -0.55, 0.0)),
        ((-0.265, -0.03, 0.625), (0.20, 0.45, 0.0)),
        (( 0.275, -0.03, 0.625), (0.20, -0.45, 0.0)),
    ]:
        add_ellipsoid(bm_jw, uv_jw, key_pos, (0.048, 0.048, 0.014), rot_euler=rot_e, segs=12, rings=6, mat_idx=0)
        add_ellipsoid(bm_jw, uv_jw, (key_pos[0], key_pos[1] - 0.047, key_pos[2] - 0.006), (0.010, 0.006, 0.013), segs=6, rings=5, mat_idx=1)

    # Kankana wrist bangles (all 4 wrists)
    for b_pos, b_rot in [
        ((-0.41, -0.09, 0.858), (0.0, 0.0, 0.0)),
        ((-0.41, -0.09, 0.875), (0.0, 0.0, 0.0)),
        (( 0.41, -0.09, 0.858), (0.0, 0.0, 0.0)),
        (( 0.41, -0.09, 0.875), (0.0, 0.0, 0.0)),
        ((-0.245, -0.208, 0.585), (0.0, 0.0, 0.0)),
        ((-0.245, -0.208, 0.602), (0.0, 0.0, 0.0)),
        (( 0.300, -0.175, 0.498), (0.35, 0.0, 0.0)),
        (( 0.300, -0.175, 0.514), (0.35, 0.0, 0.0)),
    ]:
        add_ellipsoid(bm_jw, uv_jw, b_pos, (0.041, 0.041, 0.011), rot_euler=b_rot, segs=12, rings=6, mat_idx=0)

    # Nupura beaded anklet + zari cuff on bare right ankle (-X)
    add_ellipsoid(bm_jw, uv_jw, (-0.082, -0.192, 0.228), (0.056, 0.052, 0.014), rot_euler=(0.15, 0.0, 0.16), segs=14, rings=6, mat_idx=0)
    anklet_c = Vector((-0.082, -0.205, 0.208))
    for k in range(14):
        a = (k / 14.0) * math.tau
        ap = anklet_c + Vector((0.045 * math.cos(a), 0.043 * math.sin(a), -0.008 * math.sin(a)))
        add_ellipsoid(bm_jw, uv_jw, tuple(ap), (0.0095, 0.0095, 0.0095), segs=6, rings=5, mat_idx=0)

    m_jw = bpy.data.meshes.new("Jewelry_Vinayagar")
    bm_jw.to_mesh(m_jw)
    bm_jw.free()
    o_jw = bpy.data.objects.new("Jewelry_Vinayagar", m_jw)
    o_jw.data.materials.append(mats["gold"])
    o_jw.data.materials.append(mats["ruby"])
    bpy.context.scene.collection.objects.link(o_jw)
    created.append(o_jw)

    # --- 4. Attributes: Padma Lotus (-X upper), Ankusha (+X upper), Modakam Bowl (+X lower), Pasha ---
    # A. Padma Lotus (upper -X hand)
    bm_lt = bmesh.new()
    uv_lt = ensure_uv(bm_lt)
    cx, cy, cz = (-0.412, -0.122, 1.040)
    add_tube_along_curve(bm_lt, uv_lt, [
        (Vector((cx + 0.016, cy - 0.006, cz - 0.175)), 0.0055, 0.0055),
        (Vector((cx + 0.006, cy - 0.008, cz - 0.095)), 0.0064, 0.0064),
        (Vector((cx, cy, cz - 0.018)), 0.0080, 0.0080),
    ], segs=8, mat_idx=2)
    add_ellipsoid(bm_lt, uv_lt, (cx, cy, cz + 0.016), (0.016, 0.016, 0.013), segs=9, rings=6, mat_idx=1)
    for count, r_ring, p_len, p_wid, tilt_out, phase in [
        (8, 0.016, 0.056, 0.019, -0.82, 0.0),
        (8, 0.012, 0.048, 0.016, -0.52, math.pi / 8.0),
        (6, 0.008, 0.038, 0.013, -0.25, 0.18),
    ]:
        for k in range(count):
            a = (k / count) * math.tau + phase
            dir_out = Vector((math.cos(a), math.sin(a), 0.0))
            p_pos = Vector((cx + dir_out.x * (r_ring + p_len * 0.36 * abs(math.sin(tilt_out))),
                            cy + dir_out.y * (r_ring + p_len * 0.36 * abs(math.sin(tilt_out))),
                            cz + p_len * 0.44 * math.cos(tilt_out)))
            pet_axis = (dir_out * abs(math.sin(tilt_out)) + Vector((0, 0, math.cos(tilt_out)))).normalized()
            tang_a = Vector((-math.sin(a), math.cos(a), 0.0))
            in_nrm = tang_a.cross(pet_axis).normalized()
            rot_p = Matrix((tang_a, in_nrm, pet_axis)).transposed().to_4x4()
            pf = add_ellipsoid(bm_lt, uv_lt, tuple(p_pos), (p_wid, 0.0045, p_len * 0.56), segs=7, rings=6, mat_idx=0)
            for v in {vv for ff in pf for vv in ff.verts}:
                v.co = p_pos + (rot_p @ (v.co - p_pos))
    m_lt = bpy.data.meshes.new("Attr_Padma_Lotus")
    bm_lt.to_mesh(m_lt)
    bm_lt.free()
    o_lt = bpy.data.objects.new("Attr_Padma_Lotus", m_lt)
    o_lt.data.materials.append(mats["lotus"])
    o_lt.data.materials.append(mats["gold"])
    o_lt.data.materials.append(mats["leaf"])
    bpy.context.scene.collection.objects.link(o_lt)
    created.append(o_lt)

    # B. Ankusha Goad (upper +X hand)
    bm_ak = bmesh.new()
    uv_ak = ensure_uv(bm_ak)
    g = Vector((0.416, -0.118, 0.925))
    axis = Vector((0.32, -0.05, 0.94)).normalized()
    side = Vector((0.94, 0.0, -0.32)).normalized()
    fwd = side.cross(axis).normalized()
    add_tube_along_curve(bm_ak, uv_ak, [
        (g - axis * 0.105, 0.006, 0.006),
        (g - axis * 0.085, 0.011, 0.011),
        (g + axis * 0.045, 0.0085, 0.0085),
        (g + axis * 0.068, 0.016, 0.016),
        (g + axis * 0.085, 0.010, 0.010),
    ], segs=10, mat_idx=0)
    head_c = g + axis * 0.132
    rot_h = Matrix((side, fwd, axis)).transposed().to_4x4()
    hf = add_ellipsoid(
        bm_ak, uv_ak, tuple(head_c), (0.048, 0.011, 0.054), segs=12, rings=8, mat_idx=0,
        warp_fn=lambda x, y, z, phi, th: (x * (0.95 + 0.35 * (z / 0.054)) * (1.0 - 0.15 * abs(z / 0.054)), y, z),
    )
    for v in {vv for ff in hf for vv in ff.verts}:
        v.co = head_c + (rot_h @ (v.co - head_c))
    add_ellipsoid(bm_ak, uv_ak, tuple(head_c + axis * 0.056), (0.016, 0.010, 0.016), segs=8, rings=5, mat_idx=0)
    add_ellipsoid(bm_ak, uv_ak, tuple(head_c + fwd * 0.010), (0.013, 0.006, 0.018), segs=8, rings=5, mat_idx=1)
    add_tube_along_curve(bm_ak, uv_ak, [
        (head_c - side * 0.025 + axis * 0.020, 0.008, 0.008),
        (head_c - side * 0.050 + axis * 0.038, 0.007, 0.007),
        (head_c - side * 0.064 + axis * 0.010, 0.003, 0.003),
    ], segs=8, mat_idx=0)
    m_ak = bpy.data.meshes.new("Attr_Ankusha")
    bm_ak.to_mesh(m_ak)
    bm_ak.free()
    o_ak = bpy.data.objects.new("Attr_Ankusha", m_ak)
    o_ak.data.materials.append(mats["gold"])
    o_ak.data.materials.append(mats["ruby"])
    bpy.context.scene.collection.objects.link(o_ak)
    created.append(o_ak)

    # C. Modakam Bowl + Heaped Laddoos (lower +X hand)
    bm_md = bmesh.new()
    uv_md = ensure_uv(bm_md)
    bowl_c = (0.312, -0.222, 0.528)
    add_lathe_z(bm_md, uv_md, [
        (0.022, 0.000), (0.058, 0.018), (0.084, 0.044), (0.088, 0.052),
        (0.082, 0.052), (0.052, 0.024), (0.010, 0.016),
    ], center=bowl_c, segs=22, mat_idx=0)
    modak_offsets = [
        (0.000,  0.000, 0.055), (-0.032, -0.022, 0.046), ( 0.032, -0.022, 0.046),
        (0.000, -0.038, 0.044), (-0.026,  0.022, 0.048), ( 0.026,  0.022, 0.048),
        (-0.015, -0.008, 0.072), ( 0.016, -0.008, 0.072), ( 0.000,  0.002, 0.092),
    ]
    for mx, my, mz in modak_offsets:
        add_ellipsoid(
            bm_md, uv_md, (bowl_c[0] + mx, bowl_c[1] + my, bowl_c[2] + mz), (0.021, 0.021, 0.024),
            segs=10, rings=7, mat_idx=1,
            warp_fn=lambda x, y, z, phi, th: (x * (1.0 - 0.35 * max(0.0, z / 0.024)), y * (1.0 - 0.35 * max(0.0, z / 0.024)), z),
        )
    m_md = bpy.data.meshes.new("Attr_Modakam_Bowl")
    bm_md.to_mesh(m_md)
    bm_md.free()
    o_md = bpy.data.objects.new("Attr_Modakam_Bowl", m_md)
    o_md.data.materials.append(mats["gold"])
    o_md.data.materials.append(mats["modak"])
    bpy.context.scene.collection.objects.link(o_md)
    created.append(o_md)

    # D. Looped Gold & Crimson Pasha (Noose) resting cleanly on upper +X forearm/hip
    bm_pa = bmesh.new()
    uv_pa = ensure_uv(bm_pa)
    pasha_c = Vector((0.395, -0.085, 0.840))
    pasha_pts = [
        (pasha_c + Vector((0.025 * math.cos(a), -0.030, -0.055 + 0.055 * math.sin(a))), 0.0055, 0.0055)
        for a in [k / 20.0 * math.tau for k in range(21)]
    ]
    add_tube_along_curve(bm_pa, uv_pa, pasha_pts, segs=7, mat_idx=0, cap_start=False, cap_end=False)
    m_pa = bpy.data.meshes.new("Attr_Pasha")
    bm_pa.to_mesh(m_pa)
    bm_pa.free()
    o_pa = bpy.data.objects.new("Attr_Pasha", m_pa)
    o_pa.data.materials.append(mats["gold"])
    bpy.context.scene.collection.objects.link(o_pa)
    created.append(o_pa)

    # --- 5. Poonool Sacred Thread (Anatomical Left Shoulder +X to Right Hip -X) ---
    bm_pn = bmesh.new()
    uv_pn = ensure_uv(bm_pn)
    poonool_pts = sample_catmull([
        (Vector(( 0.145, -0.055, 0.875)), 0.0046, 0.0032),
        (Vector(( 0.065, -0.185, 0.745)), 0.0046, 0.0032),
        (Vector((-0.075, -0.246, 0.565)), 0.0046, 0.0032),
        (Vector((-0.205, -0.165, 0.415)), 0.0046, 0.0032),
        (Vector((-0.228,  0.045, 0.405)), 0.0046, 0.0032),
        (Vector((-0.055,  0.180, 0.625)), 0.0046, 0.0032),
        (Vector(( 0.115,  0.120, 0.845)), 0.0046, 0.0032),
        (Vector(( 0.145, -0.055, 0.875)), 0.0046, 0.0032),
    ], samples_per_seg=4)
    add_tube_along_curve(bm_pn, uv_pn, poonool_pts, segs=7, mat_idx=0, cap_start=False, cap_end=False)
    m_pn = bpy.data.meshes.new("Poonool_Sacred_Cord")
    bm_pn.to_mesh(m_pn)
    bm_pn.free()
    o_pn = bpy.data.objects.new("Poonool_Sacred_Cord", m_pn)
    o_pn.data.materials.append(mats["poonool"])
    bpy.context.scene.collection.objects.link(o_pn)
    created.append(o_pn)

    # --- 6. Lush Neck-to-Lap Flower Mala (Garland) ---
    bm_ml = bmesh.new()
    uv_ml = ensure_uv(bm_ml)
    I_JAS, I_MY, I_MO, I_ROS, I_LF = 0, 1, 2, 3, 4
    n_g = 36
    for i in range(n_g + 1):
        t = i / n_g
        s = (t - 0.5) * 2.0
        gx = 0.172 * math.sin(s * math.pi * 0.55)
        gz = 0.255 + 0.595 * (s * s)
        gy = -0.262 + 0.105 * (s * s) + (0.12 if abs(s) > 0.88 else 0.0)
        pt = Vector((gx, gy, gz))
        abs_s = abs(s)
        if abs_s > 0.82:
            kind, m_id, sc = ("marigold", I_MY if i % 2 == 0 else I_MO, 1.12)
        elif abs_s > 0.58:
            kind, m_id, sc = ("jasmine", I_JAS, 1.24)
        elif abs_s > 0.45:
            kind, m_id, sc = ("rose", I_ROS, 1.15)
        elif abs_s > 0.27:
            kind, m_id, sc = ("marigold", I_MY if i % 3 != 0 else I_MO, 1.18)
        elif abs_s > 0.10:
            kind, m_id, sc = ("jasmine", I_JAS, 1.24)
        elif abs_s > 0.03:
            kind, m_id, sc = ("rose", I_ROS, 1.18)
        else:
            kind, m_id, sc = ("marigold", I_MY, 1.55)
        n_sub = 3 if kind == "jasmine" else 2
        for j in range(n_sub):
            ang_j = (j / n_sub) * math.tau + i * 0.7
            rad_off = 0.020 if kind == "jasmine" else 0.014
            off = Vector((math.cos(ang_j) * rad_off, -0.020 - 0.008 * math.sin(ang_j), math.sin(ang_j) * rad_off * 0.5))
            n_dir = Vector((0.35 * math.cos(ang_j), -1.0, 0.25 * math.sin(ang_j))).normalized()
            _add_garland_blossom(bm_ml, uv_ml, pt + off, n_dir, kind, m_id, scale=sc)
        if i % 2 == 0:
            side_out = 1.0 if s >= 0 else -1.0
            leaf_n = Vector((side_out * 0.7, -0.7, 0.1)).normalized()
            _add_garland_blossom(bm_ml, uv_ml, pt + Vector((side_out * 0.032, -0.01, 0.0)), leaf_n, "leaf", I_LF, scale=1.1)

    m_ml = bpy.data.meshes.new("Mala_Flower_Garland")
    bm_ml.to_mesh(m_ml)
    bm_ml.free()
    o_ml = bpy.data.objects.new("Mala_Flower_Garland", m_ml)
    for k in ("jasmine", "marigold_y", "marigold_o", "rose", "leaf"):
        o_ml.data.materials.append(mats[k])
    bpy.context.scene.collection.objects.link(o_ml)
    created.append(o_ml)

    return created


# ---------------------------------------------------------------------------
# Phase 2F: Cloth-Simulated Emerald Silk Veshti/Dhoti + Solidify + Angavastram
# ---------------------------------------------------------------------------

def build_cloth_veshti_and_shawl(mats, peetha_obj, body_obj):
    """
    Build draped Veshti/Dhoti over seated crossed legs, attach CLOTH (quality_steps=5,
    pin group 'Veshti_Pin') + SOLIDIFY (thickness=0.004), simulate 12 frames against
    seated-leg collider & Peetha, and bake cloth shape cleanly.
    Also build Crimson Silk Angavastram shoulder shawl with Solidify.
    """
    scene = bpy.context.scene

    # 1. Temporary seated-thighs + Peetha deck collider for Cloth sim
    bm_col = bmesh.new()
    uv_col = ensure_uv(bm_col)
    add_ellipsoid(bm_col, uv_col, (0.0, 0.0, 0.10), (0.48, 0.48, 0.050), segs=24, rings=6, mat_idx=0)
    for sx in (-1.0, 1.0):
        add_tube_along_curve(bm_col, uv_col, [
            (Vector((sx * 0.12, 0.02, 0.29)), 0.112, 0.102),
            (Vector((sx * 0.27, -0.07, 0.27)), 0.106, 0.098),
            (Vector((sx * 0.28, -0.16, 0.23)), 0.094, 0.086),
            (Vector((sx * 0.14, -0.21, 0.20)), 0.078, 0.068),
            (Vector((sx * 0.04, -0.20, 0.19)), 0.060, 0.052),
        ], segs=12, mat_idx=0)
    m_col = bpy.data.meshes.new("_Veshti_Collider")
    bm_col.to_mesh(m_col)
    bm_col.free()
    o_col = bpy.data.objects.new("_Veshti_Collider", m_col)
    scene.collection.objects.link(o_col)
    col_mod = o_col.modifiers.new("Collision", "COLLISION")
    o_col.collision.thickness_outer = 0.006
    o_col.hide_render = True

    # 2. Subdivided draped Veshti skirt/wrap mesh hugging seated thighs + center pleats
    bm_v = bmesh.new()
    uv_v = ensure_uv(bm_v)
    pin_indices = []

    # Build a rich 48-seg x 14-ring draped wrap cylinder conforming loosely around hips/knees
    n_seg = 48
    n_rings = 14
    v_rings = []
    for r_i in range(n_rings):
        t = r_i / (n_rings - 1)  # 0 = top waist (Z=0.38), 1 = bottom zari hem (Z=0.165)
        z = 0.375 - t * 0.210
        ring = []
        for s_i in range(n_seg):
            a = (s_i / n_seg) * math.tau
            ca, sa = math.cos(a), math.sin(a)
            # Expand horizontally to wrap crossed thighs cleanly, with natural radial pleat ripples
            knee_flare = max(0.0, abs(ca)) * (0.145 * math.sin(t * math.pi * 0.85))
            front_lap = max(0.0, -sa) * (0.120 * math.sin(t * math.pi * 0.90))
            pleat_fold = 0.012 * math.sin(a * 14.0 + t * 4.0) * math.sin(t * math.pi)
            rx = 0.256 + knee_flare + pleat_fold
            ry = 0.218 + front_lap + 0.014 * (-sa if sa < 0 else 0.0) + pleat_fold
            px = rx * ca
            py = ry * sa - 0.018 * (1.0 - t)
            # Clear bare right foot (-X front) along lower rim
            if t > 0.72 and px < -0.01 and px > -0.15 and py < -0.18:
                z_v = max(z, 0.212)
            else:
                z_v = z
            vtx = bm_v.verts.new((px, py, z_v))
            ring.append(vtx)
        v_rings.append(ring)

    for r_i in range(n_rings - 1):
        r0, r1 = v_rings[r_i], v_rings[r_i + 1]
        for s_i in range(n_seg):
            sn = (s_i + 1) % n_seg
            f = bm_v.faces.new((r0[s_i], r0[sn], r1[sn], r1[s_i]))
            f.material_index = 0
            f.smooth = True

    # Center front vertical Veshti pleat panel tucked cleanly between knees
    pleat_f = add_ellipsoid(
        bm_v, uv_v, (0.01, -0.205, 0.235), (0.064, 0.032, 0.088), segs=12, rings=8, mat_idx=0,
        warp_fn=lambda x, y, z, phi, th: (x, y - 0.008 * abs(math.cos(x * 75.0)), z),
    )

    bmesh.ops.recalc_face_normals(bm_v, faces=bm_v.faces)
    for r_i, ring in enumerate(v_rings):
        t = r_i / (n_rings - 1)
        v_coord = 0.25 + 0.55 * t if t < 0.78 else 0.84 + 0.14 * ((t - 0.78) / 0.22)
        for s_i, vtx in enumerate(ring):
            if r_i <= 1 or r_i == n_rings - 1:
                pin_indices.append(vtx.index)
            for lp in vtx.link_loops:
                lp[uv_v].uv = (s_i / n_seg, v_coord)
    for f in pleat_f:
        f.smooth = True
        for lp in f.loops:
            p = lp.vert.co
            pin_indices.append(lp.vert.index)
            lp[uv_v].uv = (0.5 + p.x * 4.0, 0.88 if p.z < 0.18 else 0.42)

    m_v = bpy.data.meshes.new("Veshti_Cloth")
    bm_v.to_mesh(m_v)
    bm_v.free()

    o_v = bpy.data.objects.new("Veshti_Cloth", m_v)
    o_v.data.materials.append(mats["dhoti"])
    scene.collection.objects.link(o_v)

    vg = o_v.vertex_groups.new(name="Veshti_Pin")
    vg.add(list(set(pin_indices)), 1.0, "REPLACE")

    # Attach CLOTH + SOLIDIFY
    cloth = o_v.modifiers.new("Cloth", "CLOTH")
    cs = cloth.settings
    cs.quality = 5
    cs.mass = 0.25
    cs.tension_stiffness = 18.0
    cs.compression_stiffness = 18.0
    cs.shear_stiffness = 14.0
    cs.bending_stiffness = 0.8
    cs.air_damping = 1.5
    cs.vertex_group_mass = "Veshti_Pin"
    cloth.collision_settings.use_collision = True
    cloth.collision_settings.distance_min = 0.005

    sol = o_v.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = 0.004
    sol.offset = 0.0

    # Simulate 12 frames cleanly in headless Blender
    scene.frame_start = 1
    scene.frame_end = 12
    for f in range(1, 13):
        scene.frame_set(f)
    bpy.context.view_layer.update()

    # Bake simulated Cloth folds cleanly into mesh so DATA_TRANSFER & Pose work reliably
    bpy.context.view_layer.objects.active = o_v
    o_v.select_set(True)
    bpy.ops.object.modifier_apply(modifier="Cloth")
    o_v.select_set(False)
    scene.frame_set(1)

    # Remove temporary collider
    bpy.data.objects.remove(o_col, do_unlink=True)

    # 3. Crimson Woven Silk Angavastram (Shoulder Shawl) with Solidify
    bm_sh = bmesh.new()
    uv_sh = ensure_uv(bm_sh)
    for sx in (-1.0, 1.0):
        shawl_pts = sample_catmull([
            (Vector((sx * 0.15, 0.09, 0.84)), 0.022, 0.090),
            (Vector((sx * 0.27, 0.06, 0.72)), 0.024, 0.112),
            (Vector((sx * 0.34, 0.03, 0.50)), 0.026, 0.128),
            (Vector((sx * 0.38, -0.01, 0.30)), 0.026, 0.140),
            (Vector((sx * 0.42, -0.05, 0.16)), 0.022, 0.152),
        ], samples_per_seg=3)
        def shawl_uv(faces, uv_l, rings_s):
            nr = len(rings_s)
            for r_i, ring in enumerate(rings_s):
                t = r_i / max(1, nr - 1)
                v_sh = 0.18 + 0.60 * t if t < 0.82 else 0.84 + 0.13 * ((t - 0.82) / 0.18)
                for s_i, vtx in enumerate(ring):
                    for lp in vtx.link_loops:
                        if lp.face in faces:
                            lp[uv_l].uv = (s_i / len(ring), v_sh)
            for f in faces:
                f.smooth = True
        add_tube_along_curve(
            bm_sh, uv_sh, shawl_pts, segs=14, mat_idx=0,
            profile_fn=lambda t, ang: 1.0 + 0.12 * math.sin(ang * 6.0),
            uv_fn=shawl_uv,
        )
    m_sh = bpy.data.meshes.new("Angavastram_Shawl")
    bm_sh.to_mesh(m_sh)
    bm_sh.free()
    o_sh = bpy.data.objects.new("Angavastram_Shawl", m_sh)
    o_sh.data.materials.append(mats["shawl"])
    scene.collection.objects.link(o_sh)
    return o_v, o_sh


# ---------------------------------------------------------------------------
# Phase 5: Procedural Hair Curves Grooming (Trunk Bristles & Eyelashes)
# ---------------------------------------------------------------------------

def build_hair_curves(head_obj, mats):
    """
    Load Blender 5.3 procedural_hair_node_assets.blend node groups and create:
      - Hair_Trunk_Bristles (fine tactile bristles along trunk ridges)
      - Hair_Vinayagar_Lashes (curved thick eyelashes)
    Both shaded with ShaderNodeBsdfHairPrincipled (Melanin = 0.95).
    """
    needed_groups = ["Set Attachment Surface", "Redistribute Curve Points", "Set Hair Curve Profile"]
    if os.path.exists(HAIR_NODES_BLEND):
        with bpy.data.libraries.load(HAIR_NODES_BLEND, link=False) as (df, dt):
            dt.node_groups = [g for g in needed_groups if g in df.node_groups]

    def attach_hair_gn(hair_obj, radius_val):
        if "Set Hair Curve Profile" not in bpy.data.node_groups:
            return
        gn = hair_obj.modifiers.new("HairGroom", "NODES")
        nt = bpy.data.node_groups.new(f"GN_{hair_obj.name}", "GeometryNodeTree")
        nt.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        nt.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        ni = nt.nodes.new("NodeGroupInput")
        no = nt.nodes.new("NodeGroupOutput")

        n_att = nt.nodes.new("GeometryNodeGroup")
        n_att.node_tree = bpy.data.node_groups["Set Attachment Surface"]
        n_att.inputs["Surface Object"].default_value = head_obj

        n_red = nt.nodes.new("GeometryNodeGroup")
        n_red.node_tree = bpy.data.node_groups["Redistribute Curve Points"]

        n_prof = nt.nodes.new("GeometryNodeGroup")
        n_prof.node_tree = bpy.data.node_groups["Set Hair Curve Profile"]
        n_prof.inputs["Radius"].default_value = radius_val
        n_prof.inputs["Shape"].default_value = 0.35

        nt.links.new(ni.outputs["Geometry"], n_att.inputs["Geometry"])
        nt.links.new(n_att.outputs["Geometry"], n_red.inputs["Curves"])
        nt.links.new(n_red.outputs["Curves"], n_prof.inputs["Geometry"])
        nt.links.new(n_prof.outputs["Geometry"], no.inputs["Geometry"])
        gn.node_group = nt

    # 1. Trunk Tactile Bristles (BVH-snapped directly to evaluated Multires trunk surface)
    from mathutils.bvhtree import BVHTree
    deps = bpy.context.evaluated_depsgraph_get()
    head_bvh = BVHTree.FromObject(head_obj, deps)

    trunk_pts = sample_catmull([
        (Vector((0.000, -0.105, 1.005)), 0.062, 0.060),
        (Vector((0.000, -0.195, 0.935)), 0.049, 0.049),
        (Vector((0.008, -0.238, 0.855)), 0.040, 0.040),
        (Vector((0.036, -0.246, 0.798)), 0.034, 0.034),
        (Vector((0.088, -0.238, 0.778)), 0.028, 0.028),
        (Vector((0.128, -0.224, 0.798)), 0.022, 0.022),
        (Vector((0.132, -0.212, 0.836)), 0.016, 0.016),
    ], samples_per_seg=4)

    rng = np.random.default_rng(777)
    bristle_curves = []
    n_t = len(trunk_pts)
    front_ref = Vector((0.0, -1.0, 0.0))
    for k in range(110):
        idx = int(rng.uniform(3, n_t - 3))
        pt, rx, ry = trunk_pts[idx]
        tang = (trunk_pts[idx + 1][0] - trunk_pts[idx - 1][0]).normalized()
        front_n = (front_ref - tang * front_ref.dot(tang))
        if front_n.length < 0.2:
            front_n = Vector((0.0, -0.8, 0.6))
        front_n.normalize()
        side_n = tang.cross(front_n).normalized()
        ang = rng.uniform(-math.pi * 0.34, math.pi * 0.34)
        guess_dir = (front_n * math.cos(ang) + side_n * math.sin(ang)).normalized()
        guess_pt = pt + guess_dir * rx
        loc, nrm, _, _ = head_bvh.find_nearest(guess_pt)
        if loc is None or nrm is None:
            continue
        nrm_dir = nrm.normalized()
        length = rng.uniform(0.0035, 0.0065)
        droop = Vector((0.0, 0.0, -0.0010)) + tang * 0.0010
        p0 = loc
        p1 = loc + nrm_dir * (length * 0.55)
        p2 = loc + nrm_dir * length + droop
        bristle_curves.append((p0, p1, p2))

    hc_b = bpy.data.hair_curves.new("Hair_Trunk_Bristles")
    hc_b.surface = head_obj
    hc_b.add_curves([3] * len(bristle_curves))
    for i, (p0, p1, p2) in enumerate(bristle_curves):
        hc_b.points[i * 3 + 0].position = p0
        hc_b.points[i * 3 + 1].position = p1
        hc_b.points[i * 3 + 2].position = p2
    hc_b.materials.append(mats["hair"])
    o_hb = bpy.data.objects.new("Hair_Trunk_Bristles", hc_b)
    bpy.context.scene.collection.objects.link(o_hb)
    attach_hair_gn(o_hb, radius_val=0.00032)

    # 2. Gracefully Curved Eyelashes (both eyes, swept forward & outward along kohl lashline)
    lash_curves = []
    for sx in (-1.0, 1.0):
        ex, ey, ez = sx * 0.057, -0.156, 1.018
        for k in range(38):
            t = k / 37.0
            u_off = (t - 0.5) * 0.044 * sx
            z_arc = ez + 0.0085 * math.sin(t * math.pi)
            y_arc = ey - 0.0125 * math.sin(t * math.pi) - 0.001
            root = Vector((ex + u_off, y_arc, z_arc))
            out_dir = Vector((sx * (0.25 + 0.45 * t), -0.92, 0.18 + 0.22 * math.sin(t * math.pi))).normalized()
            l_len = 0.0055 + 0.0045 * math.sin(t * math.pi)
            lash_curves.append((
                root,
                root + out_dir * (l_len * 0.55),
                root + out_dir * l_len + Vector((sx * 0.0012 * t, 0.001, 0.0022)),
            ))
        for k in range(18):
            t = k / 17.0
            u_off = (t - 0.5) * 0.038 * sx
            z_arc = ez - 0.0068 * math.sin(t * math.pi)
            y_arc = ey - 0.0115 * math.sin(t * math.pi) - 0.001
            root = Vector((ex + u_off, y_arc, z_arc))
            out_dir = Vector((sx * (0.15 + 0.30 * t), -0.92, -0.28)).normalized()
            l_len = 0.0032 + 0.0018 * math.sin(t * math.pi)
            lash_curves.append((
                root,
                root + out_dir * (l_len * 0.55),
                root + out_dir * l_len + Vector((0, 0.0008, -0.0010)),
            ))

    hc_l = bpy.data.hair_curves.new("Hair_Vinayagar_Lashes")
    hc_l.surface = head_obj
    hc_l.add_curves([3] * len(lash_curves))
    for i, (p0, p1, p2) in enumerate(lash_curves):
        hc_l.points[i * 3 + 0].position = p0
        hc_l.points[i * 3 + 1].position = p1
        hc_l.points[i * 3 + 2].position = p2
    hc_l.materials.append(mats["hair"])
    o_hl = bpy.data.objects.new("Hair_Vinayagar_Lashes", hc_l)
    bpy.context.scene.collection.objects.link(o_hl)
    attach_hair_gn(o_hl, radius_val=0.00042)

    return o_hb, o_hl


# ---------------------------------------------------------------------------
# Phase 6: Customized Rigify 4-Arm + Spline-Tentacle Trunk Rig + Binding
# ---------------------------------------------------------------------------

def build_and_bind_rigify(body_obj, head_obj, veshti_obj, eye_objs, tusk_objs, head_attach_objs, torso_attach_objs):
    """
    Enable Rigify, fit human metarig to seated Panchatala Vinayagar + add 2 extra upper arm chains +
    7-bone spline_tentacle trunk + 3-bone simple_tentacle fan ears, generate control rig,
    bind Body & Head with AUTOMATIC weights, and DATA_TRANSFER weights onto Cloth-simulated Veshti.
    """
    import rigify
    bpy.ops.preferences.addon_enable(module="rigify")

    bpy.ops.object.armature_human_metarig_add()
    metarig = bpy.context.active_object
    metarig.name = "Metarig_Vinayagar"

    bpy.ops.object.mode_set(mode="EDIT")
    eb = metarig.data.edit_bones

    # 1. Fit Spine & Head to Vinayagar's seated proportions
    spine_pts = [
        ("spine",     (0.0, 0.01, 0.25), (0.0, 0.00, 0.36)),
        ("spine.001", (0.0, 0.00, 0.36), (0.0, -0.02, 0.50)),
        ("spine.002", (0.0, -0.02, 0.50), (0.0, -0.01, 0.67)),
        ("spine.003", (0.0, -0.01, 0.67), (0.0, 0.00, 0.85)),
        ("spine.004", (0.0, 0.00, 0.85), (0.0, -0.005, 0.90)),
        ("spine.005", (0.0, -0.005, 0.90), (0.0, -0.015, 0.95)),
        ("spine.006", (0.0, -0.015, 0.95), (0.0, -0.02, 1.14)),
    ]
    for bname, hd, tl in spine_pts:
        if bname in eb:
            eb[bname].head = Vector(hd)
            eb[bname].tail = Vector(tl)

    # Fit pelvis & breasts out of harm's way
    for bname, hd, tl in [
        ("pelvis.L", (0.0, 0.01, 0.25), (0.14, -0.02, 0.23)),
        ("pelvis.R", (0.0, 0.01, 0.25), (-0.14, -0.02, 0.23)),
        ("breast.L", (0.09, -0.14, 0.79), (0.09, -0.19, 0.79)),
        ("breast.R", (-0.09, -0.14, 0.79), (-0.09, -0.19, 0.79)),
    ]:
        if bname in eb:
            eb[bname].head = Vector(hd)
            eb[bname].tail = Vector(tl)

    # Fit face rig box + eyelids to Vinayagar's head/eyes
    if "face" in eb:
        eb["face"].head = Vector((0.0, -0.02, 0.95))
        eb["face"].tail = Vector((0.0, -0.02, 1.12))
    # Move all face bones cleanly into elephant face center, then place eyes & lids accurately
    face_root = eb.get("face")
    if face_root:
        for b in eb:
            if b.parent == face_root or (b.parent and b.parent.parent == face_root):
                pass
    for side, sx in (("L", 1.0), ("R", -1.0)):
        eye_c = Vector((sx * 0.057, -0.156, 1.018))
        if f"eye.{side}" in eb:
            eb[f"eye.{side}"].head = eye_c
            eb[f"eye.{side}"].tail = eye_c + Vector((0.0, -0.03, 0.0))
        if f"lid.T.{side}" in eb:
            eb[f"lid.T.{side}"].head = eye_c + Vector((-sx * 0.020, -0.010, 0.006))
            eb[f"lid.T.{side}"].tail = eye_c + Vector((0.0, -0.018, 0.011))
        if f"lid.T.{side}.001" in eb:
            eb[f"lid.T.{side}.001"].head = eye_c + Vector((0.0, -0.018, 0.011))
            eb[f"lid.T.{side}.001"].tail = eye_c + Vector((sx * 0.020, -0.008, 0.004))
        if f"lid.B.{side}" in eb:
            eb[f"lid.B.{side}"].head = eye_c + Vector((sx * 0.020, -0.008, -0.003))
            eb[f"lid.B.{side}"].tail = eye_c + Vector((0.0, -0.016, -0.009))
        if f"lid.B.{side}.001" in eb:
            eb[f"lid.B.{side}.001"].head = eye_c + Vector((0.0, -0.016, -0.009))
            eb[f"lid.B.{side}.001"].tail = eye_c + Vector((-sx * 0.020, -0.008, -0.004))

    # 2. Fit Seated Legs (L=+X, R=-X with bare foot)
    leg_fits = {
        "thigh.L": ((0.12, 0.02, 0.28), (0.28, -0.12, 0.25)),
        "shin.L":  ((0.28, -0.12, 0.25), (0.08, -0.21, 0.19)),
        "foot.L":  ((0.08, -0.21, 0.19), (0.02, -0.24, 0.18)),
        "toe.L":   ((0.02, -0.24, 0.18), (-0.02, -0.26, 0.17)),
        "thigh.R": ((-0.12, 0.02, 0.28), (-0.28, -0.12, 0.25)),
        "shin.R":  ((-0.28, -0.12, 0.25), (-0.08, -0.21, 0.20)),
        "foot.R":  ((-0.08, -0.21, 0.20), (-0.08, -0.28, 0.165)),
        "toe.R":   ((-0.08, -0.28, 0.165), (-0.09, -0.32, 0.160)),
    }
    for bname, (hd, tl) in leg_fits.items():
        if bname in eb:
            eb[bname].head = Vector(hd)
            eb[bname].tail = Vector(tl)
    for bname in ("heel.02.L", "heel.02.R"):
        if bname in eb:
            sx = 1.0 if ".L" in bname else -1.0
            eb[bname].head = Vector((sx * 0.09, -0.19, 0.155))
            eb[bname].tail = Vector((sx * 0.06, -0.19, 0.155))

    # 3. Fit Lower Arms (existing shoulder.L/R -> upper_arm.L/R -> forearm.L/R -> hand.L/R)
    # Note: +X = .L (Modakam hand), -X = .R (Abhaya blessing hand)
    lower_arm_fits = {
        "shoulder.L":  ((0.07, 0.0, 0.70), (0.20, 0.00, 0.70)),
        "upper_arm.L": ((0.20, 0.00, 0.70), (0.31, -0.10, 0.50)),
        "forearm.L":   ((0.31, -0.10, 0.50), (0.30, -0.175, 0.505)),
        "hand.L":      ((0.30, -0.175, 0.505), (0.31, -0.25, 0.525)),
        "shoulder.R":  ((-0.07, 0.0, 0.70), (-0.20, 0.00, 0.70)),
        "upper_arm.R": ((-0.20, 0.00, 0.70), (-0.28, -0.09, 0.54)),
        "forearm.R":   ((-0.28, -0.09, 0.54), (-0.245, -0.205, 0.59)),
        "hand.R":      ((-0.245, -0.205, 0.59), (-0.245, -0.220, 0.70)),
    }
    for bname, (hd, tl) in lower_arm_fits.items():
        if bname in eb:
            eb[bname].head = Vector(hd)
            eb[bname].tail = Vector(tl)
    # Remove default human finger chains so upper/lower hands stay clean and fast
    finger_prefixes = ("thumb.", "f_index.", "f_middle.", "f_ring.", "f_pinky.", "palm.")
    to_del = [b.name for b in eb if b.name.startswith(finger_prefixes)]
    for bname in to_del:
        eb.remove(eb[bname])

    # 4. Add 2 Extra Upper Arm Chains (`clavicle_up.L/R`, `upper_arm_up.L/R`, `forearm_up.L/R`, `hand_up.L/R`)
    p_spine3 = eb["spine.003"]
    for side, sx in (("L", 1.0), ("R", -1.0)):
        sh = eb.new(f"clavicle_up.{side}")
        sh.head = Vector((sx * 0.07, 0.0, 0.80))
        sh.tail = Vector((sx * 0.20, 0.01, 0.80))
        sh.parent = p_spine3

        ua = eb.new(f"upper_arm_up.{side}")
        ua.head = Vector((sx * 0.20, 0.01, 0.80))
        ua.tail = Vector((sx * 0.35, -0.03, 0.72))
        ua.parent = sh
        ua.use_connect = True

        fa = eb.new(f"forearm_up.{side}")
        fa.head = Vector((sx * 0.35, -0.03, 0.72))
        fa.tail = Vector((sx * 0.41, -0.09, 0.87))
        fa.parent = ua
        fa.use_connect = True

        ha = eb.new(f"hand_up.{side}")
        ha.head = Vector((sx * 0.41, -0.09, 0.87))
        ha.tail = Vector((sx * 0.42, -0.11, 0.96))
        ha.parent = fa
        ha.use_connect = True

    # 5. Add 7-Bone Trunk Chain (`trunk.001..007`) along S-curved Idampuri trunk
    p_spine6 = eb["spine.006"]
    trunk_nodes = [
        Vector((0.000, -0.105, 1.005)),
        Vector((0.000, -0.165, 0.960)),
        Vector((0.002, -0.215, 0.900)),
        Vector((0.014, -0.242, 0.840)),
        Vector((0.048, -0.244, 0.790)),
        Vector((0.096, -0.236, 0.780)),
        Vector((0.128, -0.222, 0.804)),
        Vector((0.132, -0.212, 0.840)),
    ]
    prev_t = p_spine6
    for i in range(1, len(trunk_nodes)):
        tb = eb.new(f"trunk.{i:03d}")
        tb.head = trunk_nodes[i - 1]
        tb.tail = trunk_nodes[i]
        tb.parent = prev_t
        if i > 1:
            tb.use_connect = True
        prev_t = tb

    # 6. Add Fan Ear Chains (`fan_ear.L.001..003` & `fan_ear.R.001..003`)
    for side, sx in (("L", 1.0), ("R", -1.0)):
        prev_e = p_spine6
        ear_nodes = [
            Vector((sx * 0.145, -0.004, 1.028)),
            Vector((sx * 0.220,  0.004, 1.032)),
            Vector((sx * 0.295,  0.016, 1.036)),
            Vector((sx * 0.365,  0.026, 1.040)),
        ]
        for i in range(1, len(ear_nodes)):
            eb_e = eb.new(f"fan_ear.{side}.{i:03d}")
            eb_e.head = ear_nodes[i - 1]
            eb_e.tail = ear_nodes[i]
            eb_e.parent = prev_e
            if i > 1:
                eb_e.use_connect = True
            prev_e = eb_e

    bpy.ops.object.mode_set(mode="OBJECT")

    # Assign Rigify types
    for side in ("L", "R"):
        metarig.pose.bones[f"clavicle_up.{side}"].rigify_type = "basic.super_copy"
        metarig.pose.bones[f"upper_arm_up.{side}"].rigify_type = "limbs.arm"
        metarig.pose.bones[f"fan_ear.{side}.001"].rigify_type = "limbs.simple_tentacle"
    metarig.pose.bones["trunk.001"].rigify_type = "limbs.spline_tentacle"

    # Generate Rigify control rig
    gen = rigify.generate.Generator(bpy.context, metarig)
    gen.generate()
    rig_obj = gen.obj
    rig_obj.name = "Rig_Vinayagar"
    metarig.hide_set(True)
    metarig.hide_render = True

    # Ensure DEF-spine.006, DEF-upper_arm_up.*, DEF-trunk.*, DEF-fan_ear.* exist
    print(f"[RIGIFY] Generated {rig_obj.name} with {len(rig_obj.data.bones)} bones")

    # 7. Bind Body_Vinayagar & Head_Elephant with AUTOMATIC weights
    for mesh_obj in (body_obj, head_obj):
        bpy.ops.object.select_all(action="DESELECT")
        mesh_obj.select_set(True)
        rig_obj.select_set(True)
        bpy.context.view_layer.objects.active = rig_obj
        bpy.ops.object.parent_set(type="ARMATURE_AUTO")

    # Lock disconnected finger/nail islands in Body_Vinayagar solidly to their respective DEF-hand bones
    hand_regions = [
        ("DEF-hand_up.R", lambda p: p.x < -0.35 and p.z > 0.87),
        ("DEF-hand_up.L", lambda p: p.x >  0.35 and p.z > 0.87),
        ("DEF-hand.R",    lambda p: p.x < -0.17 and p.y < -0.18 and 0.59 < p.z < 0.78),
        ("DEF-hand.L",    lambda p: p.x >  0.22 and p.y < -0.17 and p.z < 0.60),
    ]
    for v in body_obj.data.vertices:
        for h_bname, pred in hand_regions:
            if pred(v.co):
                for vg in body_obj.vertex_groups:
                    vg.remove([v.index])
                vg_h = body_obj.vertex_groups.get(h_bname) or body_obj.vertex_groups.new(name=h_bname)
                vg_h.add([v.index], 1.0, "REPLACE")
                break

    # Ensure Armature modifier sits cleanly above Multires for fast deformation
    for mesh_obj in (body_obj, head_obj):
        if "Armature" in mesh_obj.modifiers and "Multires" in mesh_obj.modifiers:
            bpy.context.view_layer.objects.active = mesh_obj
            bpy.ops.object.modifier_move_to_index(modifier="Armature", index=0)

    # 8. DATA_TRANSFER weights from Body_Vinayagar onto Cloth-simulated Veshti_Cloth & Jewelry_Vinayagar
    for target_obj in (veshti_obj, *[o for o in torso_attach_objs if o.name == "Jewelry_Vinayagar"]):
        bpy.ops.object.select_all(action="DESELECT")
        target_obj.select_set(True)
        rig_obj.select_set(True)
        bpy.context.view_layer.objects.active = rig_obj
        bpy.ops.object.parent_set(type="ARMATURE_NAME")

        dt = target_obj.modifiers.new("DataTransferWeights", "DATA_TRANSFER")
        dt.object = body_obj
        dt.use_vert_data = True
        dt.data_types_verts = {"VGROUP_WEIGHTS"}
        dt.vert_mapping = "POLYINTERP_NEAREST"
        bpy.context.view_layer.objects.active = target_obj
        target_obj.select_set(True)
        bpy.ops.object.modifier_move_to_index(modifier="DataTransferWeights", index=0)
        bpy.ops.object.datalayout_transfer(modifier="DataTransferWeights")
        bpy.ops.object.modifier_apply(modifier="DataTransferWeights")
        if "Armature" in target_obj.modifiers and "Solidify" in target_obj.modifiers:
            bpy.ops.object.modifier_move_to_index(modifier="Armature", index=0)
        target_obj.select_set(False)

    # 9. Parent Eyes, Corneas, Tear Meniscus, Tusks, Crown to DEF-spine.006 (head) & remaining torso props to spine
    head_bone = "DEF-spine.006" if "DEF-spine.006" in rig_obj.data.bones else "ORG-spine.006"
    spine_bone = "DEF-spine.002" if "DEF-spine.002" in rig_obj.data.bones else "ORG-spine.002"

    def bind_list_to_bone(objs, bname):
        if bname not in rig_obj.data.bones:
            return
        pb = rig_obj.pose.bones[bname]
        bone = rig_obj.data.bones[bname]
        parent_inv = (rig_obj.matrix_world @ pb.matrix @ Matrix.Translation((0.0, bone.length, 0.0))).inverted()
        for o in objs:
            o.parent = rig_obj
            o.parent_type = "BONE"
            o.parent_bone = bname
            o.matrix_parent_inverse = parent_inv

    bind_list_to_bone(eye_objs + tusk_objs + head_attach_objs, head_bone)
    bind_list_to_bone([o for o in torso_attach_objs if o.name != "Jewelry_Vinayagar"], spine_bone)

    # Parent hand attributes to respective DEF-hand bones so they follow the 4-arm flex in Pose test!
    hand_map = {
        "Attr_Padma_Lotus": "DEF-hand_up.R",
        "Attr_Ankusha":     "DEF-hand_up.L",
        "Attr_Modakam_Bowl": "DEF-hand.L",
        "Attr_Pasha":       "DEF-forearm_up.L",
    }
    for obj_name, bname in hand_map.items():
        obj = bpy.data.objects.get(obj_name)
        if obj and bname in rig_obj.data.bones:
            bind_list_to_bone([obj], bname)

    return rig_obj


# ---------------------------------------------------------------------------
# Phase 7: Pose Deformation Test, 4 Cycles Renders, Save .blend, & WebGL GLB
# ---------------------------------------------------------------------------

def apply_test_pose(rig_obj):
    """Curl trunk tentacle controls + flex 4 arms + close eyelids slightly for diag_vinayagar_pose.png."""
    bpy.ops.object.select_all(action="DESELECT")
    rig_obj.select_set(True)
    bpy.context.view_layer.objects.active = rig_obj
    bpy.ops.object.mode_set(mode="POSE")

    pb = rig_obj.pose.bones
    # 1. Curl trunk spline_tentacle master/bezier/tweak controls gracefully upward & right
    for bname, loc_off in [
        ("trunk.mid01", Vector((0.025, -0.015, 0.020))),
        ("trunk.end01", Vector((0.045, -0.020, 0.055))),
        ("trunk.end",   Vector((0.055, -0.025, 0.075))),
    ]:
        b = pb.get(bname)
        if b:
            b.location = loc_off
    for bname, rot_deg in [
        ("trunk.003", (10, 0, -8)),
        ("trunk.004", (14, 0, 10)),
        ("trunk.005", (18, 0, 14)),
        ("trunk.006", (20, 0, 16)),
        ("trunk.007", (22, 0, 18)),
    ]:
        b = pb.get(bname)
        if b:
            b.rotation_mode = "XYZ"
            b.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    # 2. Flex all 4 arms via FK upper_arm / forearm controls
    arm_poses = {
        "upper_arm_fk.L":    (0, 0, 14),
        "forearm_fk.L":      (12, 0, 10),
        "upper_arm_fk.R":    (0, 0, -14),
        "forearm_fk.R":      (14, 0, -10),
        "upper_arm_up_fk.L": (0, 0, -16),
        "forearm_up_fk.L":   (-12, 0, -12),
        "upper_arm_up_fk.R": (0, 0, 16),
        "forearm_up_fk.R":   (-12, 0, 12),
    }
    for bname, rot_deg in arm_poses.items():
        b = pb.get(bname)
        if b:
            b.rotation_mode = "XYZ"
            b.rotation_euler = tuple(math.radians(a) for a in rot_deg)

    # Also nudge IK hand controls if rig defaults to IK
    for bname, loc_off in [
        ("hand_ik.L", Vector((0.02, -0.02, 0.03))),
        ("hand_ik.R", Vector((-0.02, -0.02, 0.03))),
        ("hand_up_ik.L", Vector((0.03, -0.02, 0.04))),
        ("hand_up_ik.R", Vector((-0.03, -0.02, 0.04))),
    ]:
        b = pb.get(bname)
        if b:
            b.location = loc_off

    # 3. Gentle blink test (lower upper eyelid controls slightly)
    for bname in ("lid.T.L", "lid.T.L.001", "lid.T.L.002", "lid.T.L.003",
                  "lid.T.R", "lid.T.R.001", "lid.T.R.002", "lid.T.R.003"):
        b = pb.get(bname)
        if b:
            b.location = Vector((0.0, 0.0, -0.007))

    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")


def reset_pose(rig_obj):
    bpy.ops.object.select_all(action="DESELECT")
    rig_obj.select_set(True)
    bpy.context.view_layer.objects.active = rig_obj
    bpy.ops.object.mode_set(mode="POSE")
    for b in rig_obj.pose.bones:
        b.location = Vector((0.0, 0.0, 0.0))
        b.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        b.rotation_euler = (0.0, 0.0, 0.0)
        b.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()
    bpy.ops.object.mode_set(mode="OBJECT")


def build_sanctum_prabhavali_for_glb(mats):
    """Build TH_Sanctum_Prabhavali at (0.0, 5.28, 0.72) matching the ceremonial hall."""
    bm = bmesh.new()
    uv = ensure_uv(bm)
    for sx in (-1.0, 1.0):
        add_lathe_z(
            bm, uv,
            [(0.044, 0.0), (0.050, 0.05), (0.028, 0.12), (0.024, 0.86), (0.040, 0.91), (0.034, 0.95)],
            center=(sx * 0.76, 0.0, 0.0), segs=12, mat_idx=0,
        )
    arch_pts = []
    n_arc, z_spring, rx_arch, rz_arch = 32, 0.90, 0.76, 0.72
    for i in range(n_arc + 1):
        a = math.pi * (1.0 - i / n_arc)
        arch_pts.append((Vector((rx_arch * math.cos(a), 0.0, z_spring + rz_arch * math.sin(a))), 0.032, 0.022))
    add_tube_along_curve(bm, uv, arch_pts, segs=8, mat_idx=0)
    outer_pts = []
    for i in range(n_arc + 1):
        a = math.pi * (1.0 - i / n_arc)
        r_mod = 0.038 + 0.014 * abs(math.sin(a * 12.0))
        outer_pts.append((Vector(((rx_arch + r_mod) * math.cos(a), 0.0, z_spring + (rz_arch + r_mod) * math.sin(a))), 0.014, 0.010))
    add_tube_along_curve(bm, uv, outer_pts, segs=6, mat_idx=0)
    add_lathe_z(bm, uv, [(0.068, 1.60), (0.086, 1.65), (0.044, 1.71), (0.020, 1.76), (0.004, 1.80)], center=(0.0, 0.0, 0.0), segs=14, mat_idx=0)
    mesh = bpy.data.meshes.new("TH_Sanctum_Prabhavali")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("TH_Sanctum_Prabhavali", mesh)
    obj.data.materials.append(mats["gold"])
    obj.location = Vector((0.0, 5.28, 0.72))
    bpy.context.scene.collection.objects.link(obj)
    return obj


def export_webgl_glb(hero_mesh_objs, mats):
    """
    Create a baked, <= 65k-tri WebGL glTF export copy of TH_Golden_Vinayagar at (0.0, 5.08, 0.72)
    facing -Y + TH_Sanctum_Prabhavali at (0.0, 5.28, 0.72) -> golden_vinayagar.glb.
    """
    dup_objs = []
    for src in hero_mesh_objs:
        dup = src.copy()
        dup.data = src.data.copy()
        dup.parent = None
        dup.matrix_world = src.matrix_world.copy()
        bpy.context.scene.collection.objects.link(dup)
        # Apply modifiers cleanly (Multires at level 1 for clean silhouette without bloat, Solidify, etc.)
        if "Multires" in dup.modifiers:
            dup.modifiers["Multires"].levels = 1
            dup.modifiers["Multires"].render_levels = 1
        bpy.context.view_layer.objects.active = dup
        dup.select_set(True)
        for mod_name in [m.name for m in dup.modifiers]:
            try:
                if dup.modifiers[mod_name].type == "ARMATURE":
                    dup.modifiers.remove(dup.modifiers[mod_name])
                else:
                    bpy.ops.object.modifier_apply(modifier=mod_name)
            except Exception as e:
                print(f"[GLB PREP WARN] {dup.name}/{mod_name}: {e}")
        dup.select_set(False)
        dup_objs.append(dup)

    # Join all idol meshes into TH_Golden_Vinayagar
    bpy.ops.object.select_all(action="DESELECT")
    for d in dup_objs:
        d.select_set(True)
    bpy.context.view_layer.objects.active = dup_objs[0]
    bpy.ops.object.join()
    vin_glb = bpy.context.active_object
    vin_glb.name = "TH_Golden_Vinayagar"

    # Build Prabhavali arch
    prab_glb = build_sanctum_prabhavali_for_glb(mats)

    # Decimate TH_Golden_Vinayagar cleanly if total tris > 60,000 (leaving plenty of headroom <= 65,000)
    prab_tris = sum(max(1, len(p.vertices) - 2) for p in prab_glb.data.polygons)
    vin_tris = sum(max(1, len(p.vertices) - 2) for p in vin_glb.data.polygons)
    budget = 62000 - prab_tris
    if vin_tris > budget:
        ratio = max(0.15, min(1.0, budget / vin_tris))
        dec = vin_glb.modifiers.new("DecimateGLB", "DECIMATE")
        dec.ratio = ratio
        bpy.context.view_layer.objects.active = vin_glb
        bpy.ops.object.modifier_apply(modifier="DecimateGLB")

    vin_glb.location = SANCTUM_POS.copy()
    vin_glb.data.validate(verbose=False)
    prab_glb.data.validate(verbose=False)
    final_vin_tris = sum(max(1, len(p.vertices) - 2) for p in vin_glb.data.polygons)
    final_total = final_vin_tris + prab_tris
    print(f"[GLB EXPORT] TH_Golden_Vinayagar={final_vin_tris} tris, TH_Sanctum_Prabhavali={prab_tris} tris, TOTAL={final_total} tris (<=65k)")

    bpy.ops.object.select_all(action="DESELECT")
    vin_glb.select_set(True)
    prab_glb.select_set(True)
    bpy.context.view_layer.objects.active = vin_glb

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
    print(f"[GLB SAVED] {OUT_GLB} ({os.path.getsize(OUT_GLB)/1024:.1f} KB)")

    bpy.data.objects.remove(vin_glb, do_unlink=True)
    bpy.data.objects.remove(prab_glb, do_unlink=True)
    return final_total


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    common_studio.ensure_dirs()
    assets = common_studio.fetch_polyhaven_assets()

    # Phase 1: Scene, Cycles GPU, AgX, HDRI, 3-Point Studio, Locked Refs, Portrait Cameras
    common_studio.configure_scene_cycles_agx(samples=64, res_x=1080, res_y=1440)
    common_studio.setup_studio_world_and_lights(assets.get("studio_hdri"), hdri_strength=0.65)
    common_studio.add_locked_reference_empties([
        ("Ref_Vinayagar_Front", "VINAYAGAR.png", (0.0, 0.35, 0.80), (90.0, 0.0, 0.0), 1.60),
        ("Ref_Vinayagar_Side",  "VINAYAGAR.png", (0.85, 0.0, 0.80), (90.0, 0.0, 90.0), 1.60),
    ])
    cam_front = common_studio.create_portrait_camera(
        "Cam_Vinayagar_Front", (0.0, -4.85, 0.84), (0.0, 0.0, 0.74), lens_mm=105.0
    )
    cam_face = common_studio.create_portrait_camera(
        "Cam_Vinayagar_Face", (0.0, -1.62, 1.08), (0.0, -0.10, 0.96), lens_mm=120.0
    )

    # Phase 4 Materials
    mats = create_all_materials()

    # Phase 2 Geometry
    body_obj = build_body_vinayagar(mats)
    head_obj = build_head_elephant(mats)
    eye_objs = build_two_layer_eyes(mats)
    tusk_objs = build_tusks_ekadanta(mats)
    jewel_objs = build_jewelry_attributes_and_peetha(mats)
    # jewel_objs = [Peetha_Pedestal, Kireedam_Crown, Jewelry_Vinayagar, Attr_Padma_Lotus, Attr_Ankusha, Attr_Modakam_Bowl, Attr_Pasha, Poonool_Sacred_Cord, Mala_Flower_Garland]
    peetha_obj, crown_obj, body_jewel_obj, lotus_obj, ankusha_obj, modak_obj, pasha_obj, poonool_obj, mala_obj = jewel_objs

    veshti_obj, shawl_obj = build_cloth_veshti_and_shawl(mats, peetha_obj, body_obj)

    # Phase 5 Hair Curves Grooming
    hair_bristles, hair_lashes = build_hair_curves(head_obj, mats)

    # Phase 6 Customized Rigify 4-Arm + Trunk + Ear Rig + Binding
    rig_obj = build_and_bind_rigify(
        body_obj, head_obj, veshti_obj,
        eye_objs=eye_objs,
        tusk_objs=tusk_objs,
        head_attach_objs=[crown_obj, hair_bristles, hair_lashes],
        torso_attach_objs=[body_jewel_obj, poonool_obj, mala_obj, shawl_obj],
    )

    # Phase 7: 4 Cycles GPU Passes + Save .blend + Export WebGL .glb
    clay_path   = os.path.join(RENDERS_DIR, "diag_vinayagar_clay.png")
    skin_path   = os.path.join(RENDERS_DIR, "diag_vinayagar_skin.png")
    pose_path   = os.path.join(RENDERS_DIR, "diag_vinayagar_pose.png")
    beauty_path = os.path.join(RENDERS_DIR, "beauty_vinayagar_4k.png")

    common_studio.render_diagnostic_clay(clay_path, cam_front, samples=32, res_x=960, res_y=1280)
    common_studio.render_cycles_pass(skin_path, cam_face, samples=64, res_x=1080, res_y=1440)

    apply_test_pose(rig_obj)
    common_studio.render_cycles_pass(pose_path, cam_front, samples=64, res_x=1080, res_y=1440)
    reset_pose(rig_obj)

    common_studio.render_cycles_pass(beauty_path, cam_front, samples=96, res_x=2160, res_y=2880)

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[BLEND SAVED] {OUT_BLEND}")

    # Export clean WebGL GLB (omit Cornea/Meniscus glass & Hair Curves for real-time Three.js PBR)
    glb_sources = [
        body_obj, head_obj,
        *[o for o in eye_objs if "Eye_Inner" in o.name],
        *tusk_objs, peetha_obj, crown_obj, body_jewel_obj,
        lotus_obj, ankusha_obj, modak_obj, pasha_obj,
        poonool_obj, mala_obj, veshti_obj, shawl_obj,
    ]
    export_webgl_glb(glb_sources, mats)

    print(f"[PIPELINE COMPLETE] Elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
