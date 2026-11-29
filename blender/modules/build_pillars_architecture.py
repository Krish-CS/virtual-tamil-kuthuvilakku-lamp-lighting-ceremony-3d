"""
Master South Indian Dravidian Temple Mandapa Architecture Builder (Blender 5.3).

Generates:
  1. Packed 1024x1024 procedural PBR texture sets (Albedo, Normal, ORM, Emissive)
     in pure NumPy — zero flat checkerboards, zero unbaked procedural nodes.
  2. Enclosed 360-degree temple hall: polished honey-granite floor (Z = 0.0),
     grand 4-tier bullnose carved stone steps (strictly Y = +1.75..+3.35, Z = 0..0.56),
     crimson velvet carpet with metallic gold zari borders & brass stair rods
     (strictly Y >= +1.75, keeping central Kolam zone (0, +0.35, 0) r=1.45m open),
     360° articulated sandstone walls with pilasters, recessed Devakoshtha niches,
     front entrance portal, and coffered lotus beam ceiling (Z = 3.55..3.85).
  3. 8 sculpted Dravidian pillars in BMesh (stepped adhishthana plinths, recessed
     square panels with 3D 12-petal lotus medallions, beaded mala collars,
     16-flute shafts, scalloped lotus calyxes, and 4-way Pushpa Potika brackets).
  4. Deep multi-bay golden inner sanctum (Y = +3.75..+5.50) with carved golden
     Makara Torana archways, layered pleated plum-magenta & gold silk drapes,
     hanging brass temple bells/chains, wall sconces, and glowing embossed
     Garbhagriha golden mandala backdrop.
  5. Exports clean glTF 2.0 binary (`pillars_arch.glb`) and renders multi-angle
     EEVEE verification PNGs (`verify_pillars.png`, `verify_pillars_closeup.png`).
"""

import math
import os
import json
import struct
import time

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix


BASE_DIR = r"d:\VILAKU INAUGRAL ANIMATION\blender"
OUT_GLB = os.path.join(BASE_DIR, "modules", "pillars_arch.glb")
OUT_RENDER_MAIN = os.path.join(BASE_DIR, "renders", "verify_pillars.png")
OUT_RENDER_CLOSE = os.path.join(BASE_DIR, "renders", "verify_pillars_closeup.png")
OUT_RENDER_BACK = os.path.join(BASE_DIR, "renders", "verify_pillars_360.png")


# ==============================================================================
# 1. PURE NUMPY PROCEDURAL 1024x1024 SEAMLESS PBR TEXTURE ENGINE
# ==============================================================================

def srgb_to_linear(arr):
    """Convert sRGB [0,1] float array to Blender scene-linear RGB."""
    a = np.clip(arr, 0.0, 1.0)
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def hex_srgb(hex_str):
    """Parse #RRGGBB into (r, g, b) sRGB floats [0..1]."""
    h = hex_str.lstrip("#")
    return np.array([int(h[0:2], 16) / 255.0,
                     int(h[2:4], 16) / 255.0,
                     int(h[4:6], 16) / 255.0], dtype=np.float32)


def periodic_noise(size, grid_res, rng):
    """Vectorized seamless periodic bicubic-smooth value noise at `size x size`."""
    base = rng.random((grid_res, grid_res), dtype=np.float32)
    # Coordinate mapping in [0, grid_res)
    coords = np.linspace(0.0, grid_res, size, endpoint=False, dtype=np.float32)
    i0 = np.floor(coords).astype(np.int32) % grid_res
    i1 = (i0 + 1) % grid_res
    t = coords - np.floor(coords)
    # Quintic smoothstep for zero grid-axis artifacts
    u = t * t * t * (t * (t * 6.0 - 15.0) + 10.0)

    c00 = base[i0[:, None], i0[None, :]]
    c10 = base[i1[:, None], i0[None, :]]
    c01 = base[i0[:, None], i1[None, :]]
    c11 = base[i1[:, None], i1[None, :]]

    nx0 = c00 * (1.0 - u[:, None]) + c10 * u[:, None]
    nx1 = c01 * (1.0 - u[:, None]) + c11 * u[:, None]
    return nx0 * (1.0 - u[None, :]) + nx1 * u[None, :]


def fbm_periodic(size, octaves, seed):
    """Multi-octave seamless tileable FBM noise normalized to [0, 1]."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    amp = 1.0
    norm = 0.0
    for grid_res in octaves:
        acc += amp * periodic_noise(size, grid_res, rng)
        norm += amp
        amp *= 0.52
    acc /= max(norm, 1e-6)
    return np.clip(acc, 0.0, 1.0)


def height_to_normal(height, strength=3.0):
    """Convert seamless 2D heightmap [0,1] into tangent-space RGB normal [0,1]."""
    # Note: image row 0 in Blender is bottom (V=0), row H-1 is top (V=1).
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * (0.5 * strength)
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * (0.5 * strength)
    nx = -dx
    ny = -dy
    nz = np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgb = np.stack([
        nx * inv_len * 0.5 + 0.5,
        ny * inv_len * 0.5 + 0.5,
        nz * inv_len * 0.5 + 0.5,
    ], axis=-1)
    return np.clip(rgb, 0.0, 1.0).astype(np.float32)


def pack_rgba_image(name, rgb, colorspace="sRGB"):
    """Create packed Blender image from (H, W, 3) float32 array in [0, 1]."""
    h, w, _ = rgb.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True)
    img.colorspace_settings.name = colorspace
    if colorspace == "sRGB":
        rgb_lin = srgb_to_linear(rgb)
    else:
        rgb_lin = np.clip(rgb, 0.0, 1.0)
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = rgb_lin
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    return img


def make_orm_rgb(roughness, metallic, ao=None):
    """Pack AO (R), Roughness (G), Metallic (B) into glTF-compliant ORM image."""
    if ao is None:
        ao = np.ones_like(roughness, dtype=np.float32)
    return np.stack([
        np.clip(ao, 0.0, 1.0),
        np.clip(roughness, 0.04, 1.0),
        np.clip(metallic, 0.0, 1.0),
    ], axis=-1).astype(np.float32)


def build_sandstone_block_bundle(size=1024):
    """Ancient hand-chiseled uneven Dravidian temple granite/sandstone courses (no repetitive squares!)."""
    t0 = time.time()
    n_macro = fbm_periodic(size, [4, 8, 16, 32], seed=101)
    n_med = fbm_periodic(size, [12, 24, 48], seed=104)
    n_fine = fbm_periodic(size, [64, 128, 256], seed=102)
    n_strata = fbm_periodic(size, [3, 7, 15], seed=103)

    # Coordinate grid in [0, 1)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size

    # Irregular multi-course temple ashlar blocks with subtly organic hand-cut mortar seams (NOT strict squares!)
    rows = 5.0
    cols = 2.0
    # Slightly waver course lines vertically/horizontally for uneven hand-dressed masonry
    v_wobbled = v * rows + 0.045 * np.sin(u * math.pi * 6.0 + n_macro * 4.0)
    row_idx = np.floor(v_wobbled)
    row_offset = (np.sin(row_idx * 23.7) * 0.5 + 0.5) * 0.65
    u_stagger = (u * cols + row_offset) % cols
    v_frac = v_wobbled % 1.0
    u_frac = (u_stagger + 0.025 * np.sin(v * math.pi * 8.0 + n_med * 3.0)) % 1.0

    # Organic per-stone color/weathered tonal variation
    block_hash = np.sin(row_idx * 17.3 + np.floor(u_stagger) * 41.7) * 0.5 + 0.5
    block_var = (block_hash - 0.5) * 0.14

    # Chipped / rough stone mortar grooves
    dv = np.minimum(v_frac, 1.0 - v_frac)
    du = np.minimum(u_frac, 1.0 - u_frac)
    seam_rough = 0.008 * n_fine
    seam_v = np.clip((dv + seam_rough) / 0.036, 0.0, 1.0)
    seam_u = np.clip((du + seam_rough) / 0.020, 0.0, 1.0)
    block_profile = np.minimum(seam_v, seam_u)
    mortar_mask = 1.0 - block_profile

    # Subtle multi-directional fine granite grain & light stone tool marks (zero woody stripes)
    chisel_h = np.sin((u * 84.0 + v * 14.0 + n_fine * 2.2) * math.pi * 2.0) * 0.028
    chisel_d = np.cos((u * 52.0 - v * 38.0 + n_fine * 1.9) * math.pi * 2.0) * 0.024
    pitting = np.clip((0.36 - n_fine) * 2.4, 0.0, 1.0) * 0.22

    # Warm ancient temple sandstone & granite palette + subtle mossy-soot crevice patina
    c_light = hex_srgb("#deb06f")
    c_mid = hex_srgb("#a9753d")
    c_dark = hex_srgb("#684426")
    c_moss = hex_srgb("#4c3e26")

    strata_w = 0.5 + 0.5 * np.sin((v * 5.0 + n_strata * 1.2) * math.pi * 2.0)
    blend = np.clip(0.34 + 0.36 * n_macro + 0.12 * strata_w + 0.20 * n_fine + block_var + chisel_h - pitting * 0.6, 0.0, 1.0)

    albedo = np.where(
        blend[:, :, None] < 0.5,
        c_dark * (1.0 - blend[:, :, None] * 2.0) + c_mid * (blend[:, :, None] * 2.0),
        c_mid * (1.0 - (blend[:, :, None] - 0.5) * 2.0) + c_light * ((blend[:, :, None] - 0.5) * 2.0),
    )
    # Darken & add earthy mossy patina in carved crevices & mortar grooves
    crevice_stain = np.clip(mortar_mask * 0.65 + pitting * 0.45 + (1.0 - n_macro) * 0.18, 0.0, 0.78)
    albedo = albedo * (1.0 - 0.35 * crevice_stain[:, :, None]) + c_moss * (0.20 * crevice_stain[:, :, None])

    height = (
        0.52 * n_macro
        + 0.28 * n_med
        + 0.24 * n_fine
        + 0.14 * strata_w
        + chisel_h
        + chisel_d
        - 0.48 * mortar_mask
        - 0.32 * pitting
    )
    normal = height_to_normal(height, strength=6.8)

    roughness = np.clip(0.68 + 0.20 * (1.0 - n_macro) + 0.14 * mortar_mask + 0.10 * pitting - 0.06 * chisel_h, 0.54, 0.96)
    metallic = np.zeros_like(roughness)
    ao = np.clip(1.0 - 0.38 * mortar_mask - 0.22 * pitting - 0.10 * (1.0 - n_macro), 0.42, 1.0)

    print(f"  Generated Uneven Chiseled Sandstone_Block 1024x1024 in {time.time()-t0:.2f}s")
    return {
        "albedo": pack_rgba_image("Tex_Sandstone_Block_Albedo", albedo, "sRGB"),
        "normal": pack_rgba_image("Tex_Sandstone_Block_Normal", normal, "Non-Color"),
        "orm": pack_rgba_image("Tex_Sandstone_Block_ORM", make_orm_rgb(roughness, metallic, ao), "Non-Color"),
    }


def build_sandstone_carved_bundle(size=1024):
    """Hand-chiseled golden-warm carved sandstone for pillars, panels, capitals, and reliefs."""
    t0 = time.time()
    n_macro = fbm_periodic(size, [6, 12, 24, 48], seed=201)
    n_fine = fbm_periodic(size, [64, 128, 256], seed=202)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size

    # Subtle chisel-dressed horizontal micro-tooling + carved scroll bands
    chisel = np.sin((u * 48.0 + n_fine * 2.4) * math.pi * 2.0) * 0.04
    # Subtle ornamental carved frieze micro-relief bands (scalloped lotus & bead rows)
    band_v = (v * 4.0) % 1.0
    scallop = np.abs(np.sin(u * 16.0 * math.pi)) * np.exp(-((band_v - 0.12) / 0.055) ** 2)
    beads = np.maximum(0.0, np.cos(u * 32.0 * math.pi)) * np.exp(-((band_v - 0.88) / 0.035) ** 2)

    relief = 0.45 * scallop + 0.40 * beads
    c_hi = hex_srgb("#e6bc7c")
    c_mid = hex_srgb("#c49354")
    c_crevice = hex_srgb("#78502b")

    tone = np.clip(0.35 + 0.36 * n_macro + 0.18 * n_fine + 0.22 * relief + chisel, 0.0, 1.0)
    albedo = np.where(
        tone[:, :, None] < 0.5,
        c_crevice * (1.0 - tone[:, :, None] * 2.0) + c_mid * (tone[:, :, None] * 2.0),
        c_mid * (1.0 - (tone[:, :, None] - 0.5) * 2.0) + c_hi * ((tone[:, :, None] - 0.5) * 2.0),
    )

    height = 0.45 * n_macro + 0.25 * n_fine + 0.35 * relief + chisel
    normal = height_to_normal(height, strength=4.8)

    # Hand-rubbed highlights are slightly smoother (~0.52) while crevices stay matte (~0.78)
    roughness = np.clip(0.56 + 0.20 * (1.0 - n_macro) - 0.12 * relief, 0.44, 0.86)
    metallic = np.zeros_like(roughness)
    ao = np.clip(0.88 + 0.12 * relief - 0.12 * (1.0 - n_macro), 0.65, 1.0)

    print(f"  Generated Sandstone_Carved 1024x1024 in {time.time()-t0:.2f}s")
    return {
        "albedo": pack_rgba_image("Tex_Sandstone_Carved_Albedo", albedo, "sRGB"),
        "normal": pack_rgba_image("Tex_Sandstone_Carved_Normal", normal, "Non-Color"),
        "orm": pack_rgba_image("Tex_Sandstone_Carved_ORM", make_orm_rgb(roughness, metallic, ao), "Non-Color"),
    }


def build_polished_granite_bundle(size=1024):
    """Mirror-polished warm honey-amber granite floor slabs (Roughness 0.14..0.21)."""
    t0 = time.time()
    n_vein_warp = fbm_periodic(size, [4, 8, 16, 32], seed=301)
    n_mottle = fbm_periodic(size, [8, 16, 32, 64], seed=302)
    n_fleck = fbm_periodic(size, [96, 192, 256], seed=303)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size

    # Natural swirling amber-quartz veins
    vein_phase = (u * 2.0 + v * 1.0 + 1.65 * n_vein_warp) * math.pi * 2.0
    vein = np.exp(-((np.sin(vein_phase)) ** 2) * 14.0) * (0.4 + 0.6 * n_mottle)

    # Large 2x2 honed stone floor slabs per tile (~1.2m slabs, thin subtle bevel seam)
    su = (u * 2.0) % 1.0
    sv = (v * 2.0) % 1.0
    du = np.minimum(su, 1.0 - su)
    dv = np.minimum(sv, 1.0 - sv)
    joint_mask = 1.0 - np.clip(np.minimum(du, dv) / 0.008, 0.0, 1.0)
    slab_idx = np.floor(u * 2.0) * 7.1 + np.floor(v * 2.0) * 13.7
    slab_shift = (np.sin(slab_idx) * 0.5 + 0.5 - 0.5) * 0.045

    c_deep = hex_srgb("#5e3c23")
    c_warm = hex_srgb("#8c5e38")
    c_gold = hex_srgb("#bc8b57")

    t = np.clip(0.35 + 0.38 * n_mottle + 0.22 * n_fleck + slab_shift, 0.0, 1.0)
    albedo = c_deep * (1.0 - t[:, :, None]) + c_warm * t[:, :, None]
    albedo = albedo * (1.0 - 0.45 * vein[:, :, None]) + c_gold * (0.45 * vein[:, :, None])
    # Fine crystalline biotite mineral flecks
    dark_speck = (n_fleck < 0.30).astype(np.float32) * 0.18
    albedo *= (1.0 - dark_speck[:, :, None])
    albedo *= (1.0 - 0.30 * joint_mask[:, :, None])

    height = 0.08 * n_mottle + 0.03 * n_fleck - 0.45 * joint_mask
    normal = height_to_normal(height, strength=1.6)

    # Mirror-polished low roughness (0.14..0.21 on slab faces, slightly rougher in micro-seams)
    roughness = np.clip(0.145 + 0.065 * (1.0 - n_mottle) + 0.28 * joint_mask, 0.14, 0.52)
    metallic = np.full_like(roughness, 0.08) * (1.0 - joint_mask)

    print(f"  Generated Polished_Granite 1024x1024 in {time.time()-t0:.2f}s")
    return {
        "albedo": pack_rgba_image("Tex_Polished_Granite_Albedo", albedo, "sRGB"),
        "normal": pack_rgba_image("Tex_Polished_Granite_Normal", normal, "Non-Color"),
        "orm": pack_rgba_image("Tex_Polished_Granite_ORM", make_orm_rgb(roughness, metallic), "Non-Color"),
    }


def build_carpet_zari_bundle(size=1024):
    """Deep royal crimson velvet (#8a0d1c) with ornate metallic gold zari side borders."""
    t0 = time.time()
    n_velvet = fbm_periodic(size, [32, 64, 128, 256], seed=401)
    n_weave = fbm_periodic(size, [128, 256], seed=402)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size

    # Distance from nearest left/right border (U=0 or U=1)
    edge_dist = np.minimum(u, 1.0 - u)
    is_zari = (edge_dist < 0.075).astype(np.float32)
    # Fine woven piping line separating crimson velvet & gold zari
    piping = np.exp(-((edge_dist - 0.075) / 0.004) ** 2)

    # Traditional crisp Tamil zari double-band + fine woven gold filigree trim along V
    z_u = edge_dist / 0.075
    band_outer = ((edge_dist > 0.006) & (edge_dist < 0.020)).astype(np.float32)
    band_inner = ((edge_dist > 0.056) & (edge_dist < 0.068)).astype(np.float32)
    fine_filigree = (0.5 + 0.5 * np.sin(v * 110.0 * math.pi)) * ((edge_dist >= 0.024) & (edge_dist <= 0.052)).astype(np.float32)
    zari_relief = np.clip(np.maximum(np.maximum(band_outer, band_inner), fine_filigree * 0.75), 0.0, 1.0)

    # Subtle woven crimson floral damask inside the velvet center
    damask = (
        np.cos((u - 0.5) * 16.0 * math.pi) * np.cos(v * 24.0 * math.pi)
        + 0.5 * np.sin((u - 0.5) * 32.0 * math.pi) * np.sin(v * 48.0 * math.pi)
    )
    damask = np.clip(damask * 0.5 + 0.5, 0.0, 1.0)

    c_crimson = hex_srgb("#a80a1c")
    c_deep_crim = hex_srgb("#6b0510")
    c_zari_hi = hex_srgb("#f2c85c")
    c_zari_lo = hex_srgb("#a8741a")

    velvet_rgb = (
        c_deep_crim * (1.0 - (0.55 + 0.30 * n_velvet + 0.15 * damask)[:, :, None])
        + c_crimson * (0.55 + 0.30 * n_velvet + 0.15 * damask)[:, :, None]
    )
    zari_rgb = (
        c_zari_lo * (1.0 - (0.35 + 0.65 * zari_relief)[:, :, None])
        + c_zari_hi * (0.35 + 0.65 * zari_relief)[:, :, None]
    )

    albedo = velvet_rgb * (1.0 - is_zari[:, :, None]) + zari_rgb * is_zari[:, :, None]
    albedo = albedo * (1.0 - piping[:, :, None]) + c_zari_hi * piping[:, :, None]

    height = (0.18 * n_velvet + 0.08 * n_weave) * (1.0 - is_zari) + (0.45 * zari_relief + 0.15 * n_weave) * is_zari + 0.35 * piping
    normal = height_to_normal(height, strength=2.6)

    roughness = np.clip(0.88 - 0.08 * damask - 0.62 * is_zari - 0.12 * zari_relief * is_zari, 0.22, 0.92)
    metallic = np.clip(0.90 * np.maximum(is_zari, piping), 0.0, 0.92)

    print(f"  Generated Carpet_Zari 1024x1024 in {time.time()-t0:.2f}s")
    return {
        "albedo": pack_rgba_image("Tex_Carpet_Zari_Albedo", albedo, "sRGB"),
        "normal": pack_rgba_image("Tex_Carpet_Zari_Normal", normal, "Non-Color"),
        "orm": pack_rgba_image("Tex_Carpet_Zari_ORM", make_orm_rgb(roughness, metallic), "Non-Color"),
    }


def build_silk_drape_bundle(size=1024):
    """Rich plum-purple & royal magenta temple silk curtain with shimmering gold zari edge."""
    t0 = time.time()
    n_silk = fbm_periodic(size, [16, 48, 128], seed=501)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size

    # Fine vertical silk warp threads
    warp = 0.5 + 0.5 * np.sin(u * 180.0 * math.pi)
    # Inner edge & hem fine woven gold zari border (U < 0.065 or V < 0.045)
    zari_mask = np.clip(
        np.maximum((u < 0.065).astype(np.float32), (v < 0.045).astype(np.float32)),
        0.0, 1.0
    )
    zari_stripe = ((u < 0.015) | ((u > 0.045) & (u < 0.058))).astype(np.float32)
    zari_motif = np.clip(0.35 + 0.35 * (0.5 + 0.5 * np.sin(v * 140.0 * math.pi)) + 0.30 * zari_stripe, 0.0, 1.0)

    c_plum = hex_srgb("#68124d")
    c_magenta = hex_srgb("#b82c7d")
    c_gold = hex_srgb("#ecc050")
    c_gold_dk = hex_srgb("#9e6e18")

    silk_t = np.clip(0.38 + 0.42 * n_silk + 0.20 * warp, 0.0, 1.0)
    silk_rgb = c_plum * (1.0 - silk_t[:, :, None]) + c_magenta * silk_t[:, :, None]
    zari_rgb = c_gold_dk * (1.0 - zari_motif[:, :, None]) + c_gold * zari_motif[:, :, None]

    albedo = silk_rgb * (1.0 - zari_mask[:, :, None]) + zari_rgb * zari_mask[:, :, None]

    height = 0.12 * warp + 0.10 * n_silk + 0.35 * zari_motif * zari_mask
    normal = height_to_normal(height, strength=2.2)

    roughness = np.clip(0.48 + 0.14 * (1.0 - warp) - 0.20 * zari_mask, 0.24, 0.64)
    metallic = np.clip(0.02 + 0.85 * zari_mask, 0.0, 0.90)

    print(f"  Generated Silk_Drape 1024x1024 in {time.time()-t0:.2f}s")
    return {
        "albedo": pack_rgba_image("Tex_Silk_Drape_Albedo", albedo, "sRGB"),
        "normal": pack_rgba_image("Tex_Silk_Drape_Normal", normal, "Non-Color"),
        "orm": pack_rgba_image("Tex_Silk_Drape_ORM", make_orm_rgb(roughness, metallic), "Non-Color"),
    }


def build_sanctum_mandala_bundle(size=1024):
    """Glowing carved golden Garbhagriha mandala & concentric lotus shrine backdrop."""
    t0 = time.time()
    n_grain = fbm_periodic(size, [16, 48, 128], seed=601)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size
    du = u - 0.5
    dv = v - 0.5
    r = np.sqrt(du * du + dv * dv) * 2.0  # 0 at center, 1 at edge
    ang = np.arctan2(dv, du)

    # Delicate concentric engraved golden temple lotus rings + warm radial aura
    ring1 = np.exp(-((r - 0.18) / 0.018) ** 2)
    petals16 = np.maximum(0.0, np.cos(ang * 16.0)) * np.exp(-((r - 0.30) / 0.065) ** 2)
    ring2 = np.exp(-((r - 0.44) / 0.018) ** 2)
    petals24 = np.maximum(0.0, np.cos(ang * 24.0 + 0.13)) * np.exp(-((r - 0.58) / 0.075) ** 2)
    ring3 = np.exp(-((r - 0.72) / 0.020) ** 2)
    flame_aura = np.maximum(0.0, np.sin(ang * 32.0)) * np.exp(-((r - 0.84) / 0.055) ** 2)

    relief = np.clip(0.55 * ring1 + 0.65 * petals16 + 0.55 * ring2 + 0.65 * petals24 + 0.55 * ring3 + 0.45 * flame_aura, 0.0, 1.0)

    # Radiant warm antique-gold sanctum glow fading smoothly into rich bronze-gold
    core_glow = np.exp(-(r / 0.85) ** 2)
    c_core = hex_srgb("#ffd97d")
    c_gold = hex_srgb("#cf8922")
    c_amber = hex_srgb("#783e10")

    base_t = np.clip(0.22 + core_glow * 0.58 + relief * 0.22 + (n_grain - 0.5) * 0.06, 0.0, 1.0)
    albedo = np.where(
        base_t[:, :, None] < 0.5,
        c_amber * (1.0 - base_t[:, :, None] * 2.0) + c_gold * (base_t[:, :, None] * 2.0),
        c_gold * (1.0 - (base_t[:, :, None] - 0.5) * 2.0) + c_core * ((base_t[:, :, None] - 0.5) * 2.0),
    )

    # Warm golden emission (rich amber halo without blowing out to white)
    emissive_mask = np.clip(0.14 + core_glow * 0.55 + relief * 0.16, 0.0, 0.80)
    emissive = albedo * emissive_mask[:, :, None]

    height = 0.45 * relief + 0.10 * n_grain + 0.22 * core_glow
    normal = height_to_normal(height, strength=2.8)

    roughness = np.clip(0.36 - 0.08 * relief + 0.14 * (1.0 - core_glow), 0.22, 0.50)
    metallic = np.clip(0.68 + 0.16 * relief, 0.60, 0.88)

    print(f"  Generated Sanctum_Mandala 1024x1024 in {time.time()-t0:.2f}s")
    return {
        "albedo": pack_rgba_image("Tex_Sanctum_Mandala_Albedo", albedo, "sRGB"),
        "normal": pack_rgba_image("Tex_Sanctum_Mandala_Normal", normal, "Non-Color"),
        "orm": pack_rgba_image("Tex_Sanctum_Mandala_ORM", make_orm_rgb(roughness, metallic), "Non-Color"),
        "emissive": pack_rgba_image("Tex_Sanctum_Mandala_Emissive", emissive, "sRGB"),
    }


def build_polished_brass_bundle(size=512):
    """Burnished 24k temple brass for stair rods, hanging bells, chains, and sconces."""
    n_brush = fbm_periodic(size, [8, 32, 96], seed=701)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size
    streak = 0.5 + 0.5 * np.sin(v * 90.0 * math.pi + n_brush * 3.0)

    c_hi = hex_srgb("#f5cf68")
    c_lo = hex_srgb("#b88226")
    t = np.clip(0.45 + 0.35 * n_brush + 0.20 * streak, 0.0, 1.0)
    albedo = c_lo * (1.0 - t[:, :, None]) + c_hi * t[:, :, None]

    normal = height_to_normal(0.15 * streak + 0.10 * n_brush, strength=1.1)
    roughness = np.clip(0.18 + 0.09 * (1.0 - streak), 0.15, 0.30)
    metallic = np.full_like(roughness, 0.92)

    return {
        "albedo": pack_rgba_image("Tex_Polished_Brass_Albedo", albedo, "sRGB"),
        "normal": pack_rgba_image("Tex_Polished_Brass_Normal", normal, "Non-Color"),
        "orm": pack_rgba_image("Tex_Polished_Brass_ORM", make_orm_rgb(roughness, metallic), "Non-Color"),
    }


def build_dark_teak_bundle(size=512):
    """Rich aged warm mahogany-teak vertical timber planks for rear entrance doors."""
    n_grain = fbm_periodic(size, [8, 32, 96], seed=801)
    v, u = np.mgrid[0:size, 0:size].astype(np.float32) / size
    grain = 0.5 + 0.5 * np.sin((u * 38.0 + n_grain * 1.2) * math.pi * 2.0)
    pu = (u * 4.0) % 1.0
    plank_seam = 1.0 - np.clip(np.minimum(pu, 1.0 - pu) / 0.028, 0.0, 1.0)
    c_dk = hex_srgb("#66290e")
    c_lt = hex_srgb("#a8491e")
    t = np.clip(0.32 + 0.42 * grain + 0.26 * n_grain, 0.0, 1.0)
    albedo = (c_dk * (1.0 - t[:, :, None]) + c_lt * t[:, :, None]) * (1.0 - 0.55 * plank_seam[:, :, None])
    normal = height_to_normal(0.20 * grain + 0.12 * n_grain - 0.45 * plank_seam, strength=2.4)
    roughness = np.clip(0.62 + 0.16 * (1.0 - grain) + 0.15 * plank_seam, 0.54, 0.86)
    metallic = np.zeros_like(roughness)
    return {
        "albedo": pack_rgba_image("Tex_Dark_Teak_Albedo", albedo, "sRGB"),
        "normal": pack_rgba_image("Tex_Dark_Teak_Normal", normal, "Non-Color"),
        "orm": pack_rgba_image("Tex_Dark_Teak_ORM", make_orm_rgb(roughness, metallic), "Non-Color"),
    }


# ==============================================================================
# 2. BLENDER 5.3 GLTF-COMPLIANT PBR MATERIAL BUILDER
# ==============================================================================

def build_pbr_material(name, bundle, normal_strength=1.0, emissive_strength=0.0,
                       repeat=True, sheen_weight=0.0, coat_weight=0.0,
                       specular_ior_level=0.5, specular_tint=None,
                       color_tint=None):
    """Create Principled BSDF material wired purely via packed Image textures for glTF 2.0."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (500, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (180, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    ext_mode = "REPEAT" if repeat else "EXTEND"

    # Albedo
    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.location = (-360, 260)
    tex_alb.image = bundle["albedo"]
    tex_alb.extension = ext_mode
    if color_tint is not None:
        mix = nt.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0
        mix.inputs["B"].default_value = (*color_tint, 1.0)
        mix.location = (-80, 260)
        nt.links.new(tex_alb.outputs["Color"], mix.inputs["A"])
        nt.links.new(mix.outputs["Result"], bsdf.inputs["Base Color"])
    else:
        nt.links.new(tex_alb.outputs["Color"], bsdf.inputs["Base Color"])

    # ORM (G = Roughness, B = Metallic)
    tex_orm = nt.nodes.new("ShaderNodeTexImage")
    tex_orm.location = (-360, -20)
    tex_orm.image = bundle["orm"]
    tex_orm.extension = ext_mode
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (-100, -20)
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    # Normal Map
    tex_norm = nt.nodes.new("ShaderNodeTexImage")
    tex_norm.location = (-360, -280)
    tex_norm.image = bundle["normal"]
    tex_norm.extension = ext_mode
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (-80, -280)
    nmap.inputs["Strength"].default_value = normal_strength
    nt.links.new(tex_norm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    # Optional Emissive
    if "emissive" in bundle and emissive_strength > 0.0:
        tex_em = nt.nodes.new("ShaderNodeTexImage")
        tex_em.location = (-360, -520)
        tex_em.image = bundle["emissive"]
        tex_em.extension = "CLIP"
        nt.links.new(tex_em.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = emissive_strength

    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular_ior_level
    if specular_tint is not None and "Specular Tint" in bsdf.inputs:
        bsdf.inputs["Specular Tint"].default_value = (*specular_tint, 1.0)
    if sheen_weight > 0.0 and "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen_weight
        bsdf.inputs["Sheen Roughness"].default_value = 0.55
    if coat_weight > 0.0 and "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = coat_weight
        bsdf.inputs["Coat Roughness"].default_value = 0.12

    return mat


# ==============================================================================
# 3. BMESH GEOMETRY HELPERS
# ==============================================================================

def ensure_uv(bm):
    return bm.loops.layers.uv.get("UVMap") or bm.loops.layers.uv.new("UVMap")


def uv_box_project_faces(faces, uv_layer, scale=0.45):
    """Crisp world-space triplanar UV projection on specific BMesh faces."""
    for f in faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            p = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (p.x * scale, p.y * scale)
            elif ax >= ay:
                loop[uv_layer].uv = (p.y * scale, p.z * scale)
            else:
                loop[uv_layer].uv = (p.x * scale, p.z * scale)


def assign_mat_and_uv(faces, mat_idx, uv_layer, uv_scale=0.45, smooth=False):
    for f in faces:
        f.material_index = mat_idx
        f.smooth = smooth
    uv_box_project_faces(faces, uv_layer, scale=uv_scale)


def finalize_bm_to_mesh(bm, mesh_name):
    """Triangulate BMesh cleanly for glTF tangent calculation and convert to Blender Mesh."""
    bmesh.ops.triangulate(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(mesh_name)
    bm.to_mesh(mesh)
    bm.free()
    return mesh


def bm_add_box(bm, x0, x1, y0, y1, z0, z1, bevel=0.0, bevel_segs=1, mat_idx=0, uv_scale=0.45, smooth=False):
    """Add an axis-aligned box with optional edge bevels and triplanar UVs."""
    uv_layer = ensure_uv(bm)
    prev_faces = set(bm.faces)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    cz = 0.5 * (z0 + z1)
    sx = max(abs(x1 - x0), 1e-4)
    sy = max(abs(y1 - y0), 1e-4)
    sz = max(abs(z1 - z0), 1e-4)

    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    mat_t = Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0))
    bmesh.ops.transform(bm, matrix=mat_t, verts=verts)

    if bevel > 0.0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(
            bm,
            geom=edges,
            offset=min(bevel, sx * 0.35, sy * 0.35, sz * 0.35),
            segments=bevel_segs,
            affect="EDGES",
            clamp_overlap=True,
        )

    new_faces = [f for f in bm.faces if f not in prev_faces]
    assign_mat_and_uv(new_faces, mat_idx, uv_layer, uv_scale=uv_scale, smooth=smooth)
    return new_faces


def bm_add_lathe(bm, profile_rz, segments=16, center=(0.0, 0.0, 0.0),
                 mat_idx=0, uv_scale=0.55, smooth=True, cap_bottom=True, cap_top=True,
                 flute_count=0, flute_depth=0.0, radial_scale=None):
    """
    Build a revolved radial form from list of (radius, z) profile points.
    Supports concave fluted shafts when `flute_count > 0`.
    """
    uv_layer = ensure_uv(bm)
    prev_faces = set(bm.faces)
    cx, cy, cz = center

    n_seg = segments * 2 if flute_count > 0 else segments
    rings = []
    for r, z in profile_rz:
        ring = []
        for s in range(n_seg):
            ang = (s / n_seg) * math.pi * 2.0
            rr = r
            if flute_count > 0:
                # Alternating outer sharp arris and concave inner flute trough
                phase = (s % 2)
                if phase == 1:
                    rr = max(0.02, r - flute_depth)
            if radial_scale is not None:
                rr *= radial_scale(ang)
            v = bm.verts.new((cx + math.cos(ang) * rr, cy + math.sin(ang) * rr, cz + z))
            ring.append(v)
        rings.append(ring)

    # Connect rings
    for r_idx in range(len(rings) - 1):
        r0 = rings[r_idx]
        r1 = rings[r_idx + 1]
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
            f.material_index = mat_idx
            f.smooth = smooth

    if cap_bottom and len(rings[0]) >= 3:
        f = bm.faces.new(list(reversed(rings[0])))
        f.material_index = mat_idx
        f.smooth = False
    if cap_top and len(rings[-1]) >= 3:
        f = bm.faces.new(rings[-1])
        f.material_index = mat_idx
        f.smooth = False

    new_faces = [f for f in bm.faces if f not in prev_faces]
    # Cylindrical UVs along shaft + box UVs on caps
    for r_idx in range(len(rings) - 1):
        z0 = profile_rz[r_idx][1]
        z1 = profile_rz[r_idx + 1][1]
        for s in range(n_seg):
            u0 = s / n_seg
            u1 = (s + 1) / n_seg
            # Locate face between r0[s] and r1[s]
            v0, v1 = rings[r_idx][s], rings[r_idx][(s + 1) % n_seg]
            for f in v0.link_faces:
                if f in new_faces and v1 in f.verts and rings[r_idx + 1][s] in f.verts:
                    for loop in f.loops:
                        if loop.vert in (v0, rings[r_idx + 1][s]):
                            uu = u0
                        else:
                            uu = u1
                        vv = (loop.vert.co.z - cz) * uv_scale
                        loop[uv_layer].uv = (uu * 2.0, vv)
                    break
    return new_faces


def bm_add_sphere(bm, center, radius, segs=8, rings=6, scale=(1.0, 1.0, 1.0),
                  mat_idx=0, uv_scale=0.6, smooth=True):
    uv_layer = ensure_uv(bm)
    prev_faces = set(bm.faces)
    ret = bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius)
    verts = ret["verts"]
    mat = Matrix.Translation(center) @ Matrix.Diagonal((*scale, 1.0))
    bmesh.ops.transform(bm, matrix=mat, verts=verts)
    new_faces = [f for f in bm.faces if f not in prev_faces]
    assign_mat_and_uv(new_faces, mat_idx, uv_layer, uv_scale=uv_scale, smooth=smooth)
    return new_faces


def bm_add_transformed_box(bm, matrix, mat_idx=0, uv_scale=0.5, bevel=0.0, bevel_segs=1, smooth=False):
    uv_layer = ensure_uv(bm)
    prev_faces = set(bm.faces)
    ret = bmesh.ops.create_cube(bm, size=1.0)
    verts = ret["verts"]
    bmesh.ops.transform(bm, matrix=matrix, verts=verts)
    if bevel > 0.0:
        edges = list({e for v in verts for e in v.link_edges})
        bmesh.ops.bevel(bm, geom=edges, offset=bevel, segments=bevel_segs, affect="EDGES", clamp_overlap=True)
    new_faces = [f for f in bm.faces if f not in prev_faces]
    assign_mat_and_uv(new_faces, mat_idx, uv_layer, uv_scale=uv_scale, smooth=smooth)
    return new_faces


def bm_add_lotus_medallion(bm, center, normal_dir, radius, petals=10, depth=0.022,
                          mat_idx=0, uv_scale=1.2):
    """
    Sculpt a genuine 3D carved South Indian Padma Lotus Medallion protruding
    along `normal_dir` from a recessed relief panel:
      - Beveled circular outer frame bezel
      - `petals` sculpted 3D faceted diamond/teardrop petals
      - Domed central seed-pod boss
    """
    uv_layer = ensure_uv(bm)
    prev_faces = set(bm.faces)

    n = Vector(normal_dir).normalized()
    up_ref = Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0))
    t1 = up_ref.cross(n).normalized()
    t2 = n.cross(t1).normalized()
    c = Vector(center)

    # 1. Outer bezel torus ring (14 segments)
    ring_segs = max(12, petals)
    r_in = radius * 0.78
    r_out = radius * 0.98
    bezel_h = depth * 0.65

    ring_b_in, ring_t_in, ring_t_out, ring_b_out = [], [], [], []
    for i in range(ring_segs):
        a = (i / ring_segs) * math.pi * 2.0
        dir_r = t1 * math.cos(a) + t2 * math.sin(a)
        ring_b_in.append(bm.verts.new(c + dir_r * r_in))
        ring_t_in.append(bm.verts.new(c + dir_r * (r_in + (r_out - r_in) * 0.25) + n * bezel_h))
        ring_t_out.append(bm.verts.new(c + dir_r * (r_out - (r_out - r_in) * 0.25) + n * bezel_h))
        ring_b_out.append(bm.verts.new(c + dir_r * r_out))

    for i in range(ring_segs):
        j = (i + 1) % ring_segs
        bm.faces.new((ring_b_in[i], ring_t_in[i], ring_t_in[j], ring_b_in[j]))
        bm.faces.new((ring_t_in[i], ring_t_out[i], ring_t_out[j], ring_t_in[j]))
        bm.faces.new((ring_t_out[i], ring_b_out[i], ring_b_out[j], ring_t_out[j]))

    # 2. Sculpted 3D pointed lotus petals (faceted ridge along each petal spine)
    p_base_r = radius * 0.24
    p_mid_r = radius * 0.52
    p_tip_r = radius * 0.76
    half_ang = (math.pi / petals) * 0.78
    for i in range(petals):
        a = (i / petals) * math.pi * 2.0
        dir_c = t1 * math.cos(a) + t2 * math.sin(a)
        dir_l = t1 * math.cos(a - half_ang) + t2 * math.sin(a - half_ang)
        dir_r = t1 * math.cos(a + half_ang) + t2 * math.sin(a + half_ang)

        v_base = bm.verts.new(c + dir_c * p_base_r + n * (depth * 0.25))
        v_l = bm.verts.new(c + dir_l * p_mid_r + n * (depth * 0.15))
        v_r = bm.verts.new(c + dir_r * p_mid_r + n * (depth * 0.15))
        v_ridge = bm.verts.new(c + dir_c * (p_mid_r * 1.02) + n * depth)
        v_tip = bm.verts.new(c + dir_c * p_tip_r + n * (depth * 0.22))

        bm.faces.new((v_base, v_r, v_ridge))
        bm.faces.new((v_base, v_ridge, v_l))
        bm.faces.new((v_ridge, v_r, v_tip))
        bm.faces.new((v_ridge, v_tip, v_l))

    # 3. Domed central pistil boss
    boss_r = radius * 0.26
    boss_segs = 8
    boss_ring = []
    for i in range(boss_segs):
        a = (i / boss_segs) * math.pi * 2.0
        boss_ring.append(bm.verts.new(c + (t1 * math.cos(a) + t2 * math.sin(a)) * boss_r + n * (depth * 0.35)))
    v_apex = bm.verts.new(c + n * (depth * 1.28))
    for i in range(boss_segs):
        j = (i + 1) % boss_segs
        bm.faces.new((boss_ring[i], boss_ring[j], v_apex))

    new_faces = [f for f in bm.faces if f not in prev_faces]
    bmesh.ops.recalc_face_normals(bm, faces=new_faces)
    assign_mat_and_uv(new_faces, mat_idx, uv_layer, uv_scale=uv_scale, smooth=True)
    return new_faces


def bm_add_recessed_relief_panel(bm, center, face_normal, width, height, depth=0.024,
                                 frame_w=0.048, petals=8, mat_idx=0):
    """
    Build a projecting carved border frame + corner bosses + 3D lotus medallion
    directly onto a square pillar face (`+X, -X, +Y, or -Y`).
    """
    n = Vector(face_normal).normalized()
    up = Vector((0, 0, 1))
    tang = up.cross(n).normalized()
    c = Vector(center)

    hw = width * 0.5
    hh = height * 0.5
    def add_bar(tu, nu, zu, sw, sd, sh):
        pos = c + tang * tu + n * nu + up * zu
        rot = Matrix((
            (tang.x, n.x, up.x, 0),
            (tang.y, n.y, up.y, 0),
            (tang.z, n.z, up.z, 0),
            (0, 0, 0, 1),
        ))
        mat = Matrix.Translation(pos) @ rot @ Matrix.Diagonal((sw, sd, sh, 1.0))
        bm_add_transformed_box(bm, mat, mat_idx=mat_idx, uv_scale=0.55, bevel=0.0)

    # 4 raised border molding bars
    add_bar(-(hw - frame_w * 0.5), depth * 0.45, 0.0, frame_w, depth, height)
    add_bar(+(hw - frame_w * 0.5), depth * 0.45, 0.0, frame_w, depth, height)
    add_bar(0.0, depth * 0.45, +(hh - frame_w * 0.5), width - frame_w * 1.9, depth, frame_w)
    add_bar(0.0, depth * 0.45, -(hh - frame_w * 0.5), width - frame_w * 1.9, depth, frame_w)

    # 4 projecting corner lotus-bud bosses
    boss_offset_x = hw - frame_w * 0.55
    boss_offset_z = hh - frame_w * 0.55
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            bpos = c + tang * (sx * boss_offset_x) + up * (sz * boss_offset_z) + n * (depth * 0.85)
            bm_add_sphere(bm, bpos, radius=frame_w * 0.38, segs=6, rings=4,
                          mat_idx=mat_idx, uv_scale=0.8, smooth=True)

    # Central 3D sculpted lotus medallion
    med_r = min(width - frame_w * 2.4, height - frame_w * 2.4) * 0.48
    bm_add_lotus_medallion(bm, c + n * 0.002, n, radius=med_r, petals=petals,
                           depth=depth * 0.95, mat_idx=mat_idx)


# ==============================================================================
# 4. DRAVIDIAN MASTERPIECE PILLAR BUILDER
# ==============================================================================

def build_dravidian_pillar(bm, x, y, z_base, z_top, mat_carved=0, mat_stone=1,
                           has_step_pier=False, pier_z_floor=0.0):
    """
    Sculpts a 7-tier South Indian Dravidian carved sandstone column:
      1. Stepped Adhishthana base plinth + Kumuda torus + Kantha neck + Kapota shelf
      2. Lower Square Relief Block (4x recessed frames + 4x 3D 12-petal lotus medallions)
      3. Beaded Mala garland ring + 16-flute concave lower shaft
      4. Middle Square Relief Block (4x recessed frames + 4x 3D 12-petal lotus medallions)
      5. Upper Beaded Mala ring + 16-flute tapered upper shaft
      6. Kalasa / Kumbha cushion / 16-petal scalloped Idal calyx / Phalaka abacus
      7. 4-way overhanging Pushpa Potika S-curve corbel brackets with hanging lotus buds
    """
    # Optional solid foundation pier for pillars sitting on the steps (Mid Step Pillars)
    if has_step_pier and z_base > pier_z_floor:
        bm_add_box(bm, x - 0.36, x + 0.36, y - 0.36, y + 0.36, pier_z_floor, z_base - 0.05,
                   bevel=0.012, mat_idx=mat_stone, uv_scale=0.45)
        bm_add_box(bm, x - 0.39, x + 0.39, y - 0.39, y + 0.39, z_base - 0.06, z_base,
                   bevel=0.012, mat_idx=mat_carved, uv_scale=0.50)

    H = z_top - z_base
    # Keep plinth & capital monumental and un-squashed; distribute delta to the 2 fluted shafts
    h_base = 0.42
    h_sadhura1 = 0.58 if H >= 3.3 else 0.50
    h_sadhura2 = 0.50 if H >= 3.3 else 0.44
    h_capital = 1.00  # 0.56 (Kalasa..Phalaka) + 0.44 (Potika brackets)
    rem_shaft = max(0.32, H - (h_base + h_sadhura1 + h_sadhura2 + h_capital))
    h_shaft1 = rem_shaft * 0.46
    h_shaft2 = rem_shaft * 0.54

    z0 = z_base

    # --- TIER 1: Stepped Adhishthana Base Plinth ---
    bm_add_box(bm, x - 0.34, x + 0.34, y - 0.34, y + 0.34, z0, z0 + 0.085,
               bevel=0.012, mat_idx=mat_carved, uv_scale=0.52)
    bm_add_box(bm, x - 0.295, x + 0.295, y - 0.295, y + 0.295, z0 + 0.085, z0 + 0.165,
               bevel=0.010, mat_idx=mat_carved, uv_scale=0.52)

    # Rounded Kumuda torus molding (16-sided lathe profile)
    kumuda_prof = [
        (0.245, z0 + 0.165),
        (0.295, z0 + 0.190),
        (0.308, z0 + 0.215),
        (0.295, z0 + 0.240),
        (0.240, z0 + 0.265),
    ]
    bm_add_lathe(bm, kumuda_prof, segments=16, center=(x, y, 0.0), mat_idx=mat_carved, smooth=True)

    # Kantha recessed neck with 4 corner mini-piers
    bm_add_box(bm, x - 0.21, x + 0.21, y - 0.21, y + 0.21, z0 + 0.265, z0 + 0.345,
               bevel=0.006, mat_idx=mat_carved, uv_scale=0.55)
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            bm_add_box(bm, x + sx * 0.205 - 0.032, x + sx * 0.205 + 0.032,
                       y + sy * 0.205 - 0.032, y + sy * 0.205 + 0.032,
                       z0 + 0.265, z0 + 0.345, bevel=0.004, mat_idx=mat_carved)
    # Kapota shelf
    bm_add_box(bm, x - 0.268, x + 0.268, y - 0.268, y + 0.268, z0 + 0.345, z0 + h_base,
               bevel=0.014, mat_idx=mat_carved, uv_scale=0.55)

    # --- TIER 2: Lower Square Relief Block (Kizh-Sadhura) ---
    z_s1_0 = z0 + h_base
    z_s1_1 = z_s1_0 + h_sadhura1
    hw1 = 0.228
    bm_add_box(bm, x - hw1, x + hw1, y - hw1, y + hw1, z_s1_0, z_s1_1,
               bevel=0.012, mat_idx=mat_carved, uv_scale=0.55)
    z_s1_mid = 0.5 * (z_s1_0 + z_s1_1)
    for f_norm in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        f_c = (x + f_norm[0] * hw1, y + f_norm[1] * hw1, z_s1_mid)
        bm_add_recessed_relief_panel(bm, f_c, f_norm, width=0.36, height=h_sadhura1 - 0.09,
                                     depth=0.022, frame_w=0.042, petals=8, mat_idx=mat_carved)

    # --- TIER 3: Beaded Mala Collar + 16-Flute Concave Lower Shaft ---
    z_sh1_0 = z_s1_1
    z_sh1_1 = z_sh1_0 + h_shaft1
    bm_add_lathe(bm, [(0.23, z_sh1_0), (0.205, z_sh1_0 + 0.035), (0.188, z_sh1_0 + 0.055)],
                 segments=14, center=(x, y, 0.0), mat_idx=mat_carved, smooth=True)
    # 12 carved beads encircling lower collar
    for b in range(12):
        ang = (b / 12.0) * math.pi * 2.0
        bm_add_sphere(bm, (x + math.cos(ang) * 0.194, y + math.sin(ang) * 0.194, z_sh1_0 + 0.055),
                      radius=0.022, segs=6, rings=4, mat_idx=mat_carved, smooth=True)
    # Fluted lower shaft
    flute1_prof = [
        (0.186, z_sh1_0 + 0.070),
        (0.182, z_sh1_1 - 0.065),
    ]
    bm_add_lathe(bm, flute1_prof, segments=14, center=(x, y, 0.0), mat_idx=mat_carved,
                 smooth=False, flute_count=14, flute_depth=0.020)
    # Upper transition collar into middle block
    bm_add_lathe(bm, [(0.185, z_sh1_1 - 0.065), (0.212, z_sh1_1 - 0.025), (0.225, z_sh1_1)],
                 segments=14, center=(x, y, 0.0), mat_idx=mat_carved, smooth=True)

    # --- TIER 4: Middle Square Relief Block (Maha-Sadhura) ---
    z_s2_0 = z_sh1_1
    z_s2_1 = z_s2_0 + h_sadhura2
    hw2 = 0.212
    bm_add_box(bm, x - hw2, x + hw2, y - hw2, y + hw2, z_s2_0, z_s2_1,
               bevel=0.012, mat_idx=mat_carved, uv_scale=0.58)
    z_s2_mid = 0.5 * (z_s2_0 + z_s2_1)
    for f_norm in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)):
        f_c = (x + f_norm[0] * hw2, y + f_norm[1] * hw2, z_s2_mid)
        bm_add_recessed_relief_panel(bm, f_c, f_norm, width=0.33, height=h_sadhura2 - 0.08,
                                     depth=0.020, frame_w=0.038, petals=8, mat_idx=mat_carved)

    # --- TIER 5: Upper Beaded Mala Collar + Tapered 16-Flute Shaft ---
    z_sh2_0 = z_s2_1
    z_sh2_1 = z_sh2_0 + h_shaft2
    bm_add_lathe(bm, [(0.215, z_sh2_0), (0.190, z_sh2_0 + 0.035), (0.178, z_sh2_0 + 0.052)],
                 segments=14, center=(x, y, 0.0), mat_idx=mat_carved, smooth=True)
    for b in range(12):
        ang = (b / 12.0) * math.pi * 2.0
        bm_add_sphere(bm, (x + math.cos(ang) * 0.184, y + math.sin(ang) * 0.184, z_sh2_0 + 0.052),
                      radius=0.020, segs=6, rings=4, mat_idx=mat_carved, smooth=True)
    flute2_prof = [
        (0.178, z_sh2_0 + 0.065),
        (0.166, z_sh2_1 - 0.025),
    ]
    bm_add_lathe(bm, flute2_prof, segments=14, center=(x, y, 0.0), mat_idx=mat_carved,
                 smooth=False, flute_count=14, flute_depth=0.018)

    # --- TIER 6: Dravidian Capital Neck (Kalasa, Kumbha, Idal Lotus Calyx, Phalaka) ---
    zc = z_sh2_1 - 0.025
    # Kalasa & Tadi vase profile
    kalasa_prof = [
        (0.165, zc),
        (0.205, zc + 0.035),
        (0.220, zc + 0.070),
        (0.180, zc + 0.105),
        (0.155, zc + 0.135),
    ]
    bm_add_lathe(bm, kalasa_prof, segments=16, center=(x, y, 0.0), mat_idx=mat_carved, smooth=True)

    # Kumbha wide cushion torus
    kumbha_prof = [
        (0.160, zc + 0.135),
        (0.255, zc + 0.165),
        (0.278, zc + 0.205),
        (0.258, zc + 0.245),
        (0.185, zc + 0.270),
    ]
    bm_add_lathe(bm, kumbha_prof, segments=16, center=(x, y, 0.0), mat_idx=mat_carved, smooth=True)

    # Idal 14-Petal Scalloped Lotus Calyx flaring outward
    idal_prof = [
        (0.185, zc + 0.270),
        (0.245, zc + 0.315),
        (0.305, zc + 0.375),
        (0.295, zc + 0.415),
    ]
    bm_add_lathe(bm, idal_prof, segments=14, center=(x, y, 0.0), mat_idx=mat_carved,
                 smooth=True, flute_count=14, flute_depth=0.026)

    # Phalaka wide square abacus plate
    z_phal0 = zc + 0.415
    z_phal1 = z_phal0 + 0.135
    bm_add_box(bm, x - 0.305, x + 0.305, y - 0.305, y + 0.305, z_phal0, z_phal1,
               bevel=0.015, mat_idx=mat_carved, uv_scale=0.55)

    # --- TIER 7: 4-Way Overhanging Pushpa Potika Corbel Bracket Capital ---
    z_pot0 = z_phal1
    z_pot1 = z_top
    pot_h = max(0.30, z_pot1 - z_pot0)
    # Central bracket hub + beam bearing cap
    bm_add_box(bm, x - 0.20, x + 0.20, y - 0.20, y + 0.20, z_pot0, z_pot1,
               bevel=0.010, mat_idx=mat_carved, uv_scale=0.55)
    bm_add_box(bm, x - 0.24, x + 0.24, y - 0.24, y + 0.24, z_pot1 - 0.08, z_pot1,
               bevel=0.010, mat_idx=mat_carved, uv_scale=0.55)

    # 4 overhanging stepped S-curve corbel arms (+X, -X, +Y, -Y) with hanging lotus buds
    arm_w = 0.22
    arm_steps = [
        (0.18, 0.30, 0.22, 0.96),
        (0.28, 0.40, 0.40, 0.96),
        (0.38, 0.50, 0.58, 0.98),
        (0.47, 0.56, 0.72, 1.00),
    ]
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        for r0, r1, fz0, fz1 in arm_steps:
            za = z_pot0 + pot_h * fz0
            zb = z_pot0 + pot_h * fz1
            if dx != 0:
                x0 = x + min(dx * r0, dx * r1)
                x1 = x + max(dx * r0, dx * r1)
                bm_add_box(bm, x0, x1, y - arm_w * 0.5, y + arm_w * 0.5, za, zb,
                           bevel=0.009, mat_idx=mat_carved, uv_scale=0.60)
            else:
                y0 = y + min(dy * r0, dy * r1)
                y1 = y + max(dy * r0, dy * r1)
                bm_add_box(bm, x - arm_w * 0.5, x + arm_w * 0.5, y0, y1, za, zb,
                           bevel=0.009, mat_idx=mat_carved, uv_scale=0.60)

        # Hanging carved lotus-bud pendant (`pushpa-madalai`) under tip of bracket arm
        tip_x = x + dx * 0.50
        tip_y = y + dy * 0.50
        bud_z = z_pot0 + pot_h * 0.46
        bud_prof = [
            (0.010, bud_z - 0.085),
            (0.055, bud_z - 0.035),
            (0.068, bud_z + 0.015),
            (0.042, bud_z + 0.055),
            (0.062, bud_z + 0.085),
        ]
        bm_add_lathe(bm, bud_prof, segments=10, center=(tip_x, tip_y, 0.0),
                     mat_idx=mat_carved, smooth=True)


# ==============================================================================
# 5. FLOOR, GRAND 4-TIER STEPS, AND CRIMSON ZARI CARPET
# ==============================================================================

def build_floor_and_steps(mat_granite, mat_stone, mat_carved):
    bm_floor = bmesh.new()
    # Main polished granite floor slab: X=[-5.8, +5.8], Y=[-5.2, +5.8], top strictly Z = 0.0
    bm_add_box(bm_floor, -5.80, 5.80, -5.20, 5.80, -0.10, 0.0,
               bevel=0.0, mat_idx=0, uv_scale=0.42, smooth=False)
    mesh_f = finalize_bm_to_mesh(bm_floor, "TH_Polished_Floor")
    obj_f = bpy.data.objects.new("TH_Polished_Floor", mesh_f)
    obj_f.data.materials.append(mat_granite)

    # Grand 4-tier Carved Stone Steps strictly Y = +1.75..+3.35, Z = 0.0..0.56, X = [-4.4, +4.4]
    # + Rear landing Y = +2.95..+5.60 at Z = 0.56
    # + Side stone balustrade cheeks at X = ±4.4 & flanking podiums X = ±4.4..±5.5
    bm_s = bmesh.new()
    step_defs = [
        # (y_front, y_back, z_bot, z_top)
        (1.75, 2.20, 0.00, 0.14),
        (2.15, 2.60, 0.14, 0.28),
        (2.55, 3.00, 0.28, 0.42),
        (2.95, 5.60, 0.42, 0.56),  # 4th tread (to 3.35) continuing seamlessly as landing to Y=5.60
    ]
    for yf, yb, zb, zt in step_defs:
        # Step riser body (matte/carved stone)
        bm_add_box(bm_s, -4.40, 4.40, yf + 0.015, yb, max(0.0, zb - 0.04), zt - 0.022,
                   bevel=0.005, bevel_segs=1, mat_idx=0, uv_scale=0.45)
        # Carved projecting stone tread cap with rounded bullnose front edge at yf
        bm_add_box(bm_s, -4.42, 4.42, yf, yb, zt - 0.028, zt,
                   bevel=0.011, bevel_segs=2, mat_idx=1, uv_scale=0.45, smooth=True)

    # Carved Stepped Balustrade Cheek Walls flanking steps at X = ±4.45 + Side Wall Podiums
    for sx in (-1.0, 1.0):
        bx0 = min(sx * 4.38, sx * 4.66)
        bx1 = max(sx * 4.38, sx * 4.66)
        # Tiered cheek wall rising smoothly alongside the 4 steps
        bm_add_box(bm_s, bx0, bx1, 1.72, 2.25, 0.0, 0.28, bevel=0.014, mat_idx=1, uv_scale=0.5)
        bm_add_box(bm_s, bx0, bx1, 2.15, 2.65, 0.0, 0.44, bevel=0.014, mat_idx=1, uv_scale=0.5)
        bm_add_box(bm_s, bx0, bx1, 2.55, 3.05, 0.0, 0.62, bevel=0.014, mat_idx=1, uv_scale=0.5)
        bm_add_box(bm_s, bx0, bx1, 2.95, 5.60, 0.0, 0.70, bevel=0.014, mat_idx=1, uv_scale=0.5)
        # Sculpted stepped Dravidian Kalasha newel finial on front balustrade post
        bm_add_lathe(bm_s, [(0.11, 0.28), (0.125, 0.31), (0.085, 0.34), (0.10, 0.38), (0.04, 0.43), (0.01, 0.46)],
                     segments=12, center=(sx * 4.52, 1.88, 0.0), mat_idx=1, smooth=True)
        # Continuous rear side podium extending from balustrade to outer walls (X = ±4.55..±5.55)
        px0 = min(sx * 4.55, sx * 5.55)
        px1 = max(sx * 4.55, sx * 5.55)
        bm_add_box(bm_s, px0, px1, 1.75, 5.60, 0.0, 0.56, bevel=0.01, mat_idx=0, uv_scale=0.45)

    mesh_s = finalize_bm_to_mesh(bm_s, "TH_Grand_Steps")
    obj_s = bpy.data.objects.new("TH_Grand_Steps", mesh_s)
    obj_s.data.materials.append(mat_stone)
    obj_s.data.materials.append(mat_carved)
    return [obj_f, obj_s]


def build_crimson_carpet_and_rods(mat_carpet, mat_brass):
    """
    Velvet Crimson Carpet (#8a0d1c) with Metallic Gold Zari Borders:
    Strictly X = [-1.05, +1.05], Y = +1.752..+5.20 (ZERO protrusion < +1.75!).
    """
    bm_c = bmesh.new()
    uv_layer = ensure_uv(bm_c)

    # Profile points (Y, Z) along the steps and landing, strictly Y >= 1.752
    # Each step curves naturally over the bullnose nosing with slight plush thickness (+0.007m)
    prof_yz = [
        (1.754, 0.002),   # Base flush with floor right at step 1 riser (NO floor overlap!)
        (1.753, 0.122),
        (1.750, 0.140),   # Bullnose wrap curve
        (1.762, 0.147),
        (2.142, 0.147),   # Tread 1
        (2.148, 0.156),
        (2.148, 0.262),   # Riser 2
        (2.148, 0.280),
        (2.162, 0.287),
        (2.542, 0.287),   # Tread 2
        (2.548, 0.296),
        (2.548, 0.402),   # Riser 3
        (2.548, 0.420),
        (2.562, 0.427),
        (2.942, 0.427),   # Tread 3
        (2.948, 0.436),
        (2.948, 0.542),   # Riser 4
        (2.948, 0.560),
        (2.962, 0.567),
        (5.200, 0.567),   # Landing carpet running deep into inner sanctum
        (5.200, 0.560),   # Rear hem drop
    ]

    # Align X-columns right onto exact zari border edges (U=0.075 & U=0.925) for razor-sharp trim
    us_exact = [0.0, 0.075, 0.16, 0.33, 0.50, 0.67, 0.84, 0.925, 1.0]
    xs = [-1.05 + u * 2.10 for u in us_exact]
    nx = len(xs) - 1

    # Compute cumulative path length V along profile
    v_cum = [0.0]
    for i in range(1, len(prof_yz)):
        dy = prof_yz[i][0] - prof_yz[i - 1][0]
        dz = prof_yz[i][1] - prof_yz[i - 1][1]
        v_cum.append(v_cum[-1] + math.hypot(dy, dz))

    # Top surface rows
    rows_top = []
    for py, pz in prof_yz:
        row = [bm_c.verts.new((px, py, pz)) for px in xs]
        rows_top.append(row)

    for r in range(len(rows_top) - 1):
        v0 = v_cum[r] / 1.2
        v1 = v_cum[r + 1] / 1.2
        for c in range(nx):
            u0 = us_exact[c]
            u1 = us_exact[c + 1]
            f = bm_c.faces.new((rows_top[r][c], rows_top[r][c + 1], rows_top[r + 1][c + 1], rows_top[r + 1][c]))
            f.material_index = 0
            f.smooth = True
            for lp in f.loops:
                uu = u0 if lp.vert in (rows_top[r][c], rows_top[r + 1][c]) else u1
                vv = v0 if lp.vert in (rows_top[r][c], rows_top[r][c + 1]) else v1
                lp[uv_layer].uv = (uu, vv)

    mesh_c = finalize_bm_to_mesh(bm_c, "TH_Crimson_Carpet")
    obj_c = bpy.data.objects.new("TH_Crimson_Carpet", mesh_c)
    obj_c.data.materials.append(mat_carpet)

    # Gleaming Brass Stair Rods & Turned Finials at step creases (Y=1.762, 2.142, 2.542, 2.942)
    bm_r = bmesh.new()
    rod_coords = [
        (1.762, 0.012),
        (2.142, 0.153),
        (2.542, 0.293),
        (2.942, 0.433),
    ]
    for ry, rz in rod_coords:
        ret = bmesh.ops.create_cone(bm_r, cap_ends=True, cap_tris=False, segments=10,
                                    radius1=0.011, radius2=0.011, depth=2.15)
        rot = Matrix.Rotation(math.pi * 0.5, 4, "Y")
        bmesh.ops.transform(bm_r, matrix=Matrix.Translation((0.0, ry, rz)) @ rot, verts=ret["verts"])
        for sx in (-1.0, 1.0):
            bm_add_sphere(bm_r, (sx * 1.08, ry, rz), radius=0.019, segs=8, rings=5, mat_idx=0, smooth=True)

    uv_r = ensure_uv(bm_r)
    assign_mat_and_uv(bm_r.faces, 0, uv_r, uv_scale=1.0, smooth=True)
    mesh_r = finalize_bm_to_mesh(bm_r, "TH_Brass_Stair_Rods")
    obj_r = bpy.data.objects.new("TH_Brass_Stair_Rods", mesh_r)
    obj_r.data.materials.append(mat_brass)

    return [obj_c, obj_r]


# ==============================================================================
# 6. 360-DEGREE ENCLOSED WALLS, PILASTERS, NICHES & COFFERED CEILING
# ==============================================================================

def add_wall_pilaster(bm, x, y, nx, ny, z0, z1, mat_carved=1):
    """Add a sculpted structural temple pilaster projecting inward along (nx, ny)."""
    # Local coordinate basis: inward normal n=(nx, ny, 0), wall tangent t=(-ny, nx, 0)
    n = Vector((nx, ny, 0)).normalized()
    t = Vector((-ny, nx, 0)).normalized()
    up = Vector((0, 0, 1))
    rot = Matrix((
        (t.x, n.x, up.x, 0),
        (t.y, n.y, up.y, 0),
        (t.z, n.z, up.z, 0),
        (0, 0, 0, 1),
    ))

    def box_local(w, d, zb, zt, d_off=0.0):
        pos = Vector((x, y, 0.5 * (zb + zt))) + n * (d * 0.5 + d_off)
        mat = Matrix.Translation(pos) @ rot @ Matrix.Diagonal((w, d, zt - zb, 1.0))
        bm_add_transformed_box(bm, mat, mat_idx=mat_carved, uv_scale=0.52, bevel=0.008)

    # Stepped base
    box_local(0.42, 0.22, z0, z0 + 0.14)
    box_local(0.36, 0.19, z0 + 0.14, z0 + 0.34)
    # Main pilaster shaft with middle relief block
    mid_z = 0.5 * (z0 + 0.34 + z1 - 0.38)
    box_local(0.30, 0.15, z0 + 0.34, mid_z - 0.22)
    box_local(0.34, 0.18, mid_z - 0.22, mid_z + 0.22)
    box_local(0.28, 0.15, mid_z + 0.22, z1 - 0.38)
    # Molded capital + corbel bracket supporting ceiling beam
    box_local(0.38, 0.22, z1 - 0.38, z1 - 0.24)
    box_local(0.42, 0.32, z1 - 0.24, z1)


def add_devakoshtha_niche(bm, x, y, nx, ny, z_sill=0.78, width=0.92, height=1.58,
                          mat_carved=1, mat_stone=0, mat_brass=2, add_sconce=False):
    """Build a recessed carved temple wall niche (`Devakoshtha`) with pediment & lotus."""
    n = Vector((nx, ny, 0)).normalized()
    t = Vector((-ny, nx, 0)).normalized()
    up = Vector((0, 0, 1))
    rot = Matrix((
        (t.x, n.x, up.x, 0),
        (t.y, n.y, up.y, 0),
        (t.z, n.z, up.z, 0),
        (0, 0, 0, 1),
    ))

    def box_loc(tu, nu, zb, zt, sw, sd, m_idx=mat_carved):
        pos = Vector((x, y, 0.5 * (zb + zt))) + t * tu + n * nu
        mat = Matrix.Translation(pos) @ rot @ Matrix.Diagonal((sw, sd, zt - zb, 1.0))
        bm_add_transformed_box(bm, mat, mat_idx=m_idx, uv_scale=0.55, bevel=0.007)

    # Projecting sill, jamb colonnettes, overhanging stepped Kapota crown pediment
    box_loc(0.0, 0.06, z_sill - 0.08, z_sill, width + 0.26, 0.16)
    box_loc(-(width * 0.5 + 0.06), 0.04, z_sill, z_sill + height, 0.12, 0.12)
    box_loc(+(width * 0.5 + 0.06), 0.04, z_sill, z_sill + height, 0.12, 0.12)
    # Stepped Shala crown lintel
    box_loc(0.0, 0.08, z_sill + height, z_sill + height + 0.12, width + 0.32, 0.18)
    box_loc(0.0, 0.05, z_sill + height + 0.12, z_sill + height + 0.25, width * 0.72, 0.13)
    box_loc(0.0, 0.04, z_sill + height + 0.25, z_sill + height + 0.34, width * 0.38, 0.10)

    # 3D carved lotus medallion centered on the niche face
    med_c = Vector((x, y, z_sill + height * 0.52)) + n * 0.005
    bm_add_lotus_medallion(bm, med_c, n, radius=0.22, petals=12, depth=0.024, mat_idx=mat_carved)

    if add_sconce:
        # Carved stone bracket shelf + gleaming brass oil diya bowl inside niche
        box_loc(0.0, 0.11, z_sill + 0.02, z_sill + 0.09, 0.24, 0.22)
        sconce_pos = Vector((x, y, z_sill + 0.11)) + n * 0.15
        bm_add_lathe(bm, [(0.045, 0.0), (0.075, 0.03), (0.095, 0.055), (0.065, 0.055)],
                     segments=14, center=tuple(sconce_pos), mat_idx=mat_brass, smooth=True)


def build_360_walls_and_coffered_ceiling(mat_stone, mat_carved, mat_brass, mat_teak):
    bm = bmesh.new()
    # Indices: 0 = mat_stone, 1 = mat_carved, 2 = mat_brass, 3 = mat_teak

    # --- 1. Left & Right Side Walls (X = ±5.48, Y = -5.00..+5.60, Z = 0..3.85) ---
    for sx in (-1.0, 1.0):
        wx0 = min(sx * 5.45, sx * 5.75)
        wx1 = max(sx * 5.45, sx * 5.75)
        # Main masonry wall shell
        bm_add_box(bm, wx0, wx1, -5.05, 5.65, 0.0, 3.88, bevel=0.0, mat_idx=0, uv_scale=0.38)
        # Continuous carved dado base plinth + Kumuda stone torus molding (Z=0..0.64)
        dx0 = min(sx * 5.24, sx * 5.46)
        dx1 = max(sx * 5.24, sx * 5.46)
        bm_add_box(bm, dx0, dx1, -5.00, 5.60, 0.0, 0.54, bevel=0.014, mat_idx=1, uv_scale=0.45)
        mx0 = min(sx * 5.18, sx * 5.46)
        mx1 = max(sx * 5.18, sx * 5.46)
        bm_add_box(bm, mx0, mx1, -5.00, 5.60, 0.54, 0.68, bevel=0.022, mat_idx=1, uv_scale=0.52)
        # Mid-wall sculptural Kantha frieze belt with carved stone dentils/ashlar unevenness
        bx0 = min(sx * 5.34, sx * 5.46)
        bx1 = max(sx * 5.34, sx * 5.46)
        bm_add_box(bm, bx0, bx1, -5.00, 5.60, 2.52, 2.66, bevel=0.015, mat_idx=1, uv_scale=0.52)
        # Uneven hand-dressed relief stone slabs projecting irregularly across lower & upper wall bays
        wall_in_x = sx * 5.45
        for bi in range(18):
            by0 = -4.85 + bi * 0.58
            by1 = by0 + 0.54
            for zi, (bz0, bz1) in enumerate([(0.70, 1.12), (1.14, 1.62), (1.64, 2.15), (2.68, 3.24)]):
                # Skip interior opening directly in center of Devakoshtha niches
                cy_b = 0.5 * (by0 + by1)
                if any(abs(cy_b - ny) < 0.48 for ny in (-3.68, -1.80, 0.10, 2.00, 3.90)) and (0.85 <= bz0 <= 2.35):
                    continue
                jit = 0.008 + ((bi * 7 + zi * 13) % 5) * 0.0045
                rx0 = min(wall_in_x, wall_in_x - sx * jit)
                rx1 = max(wall_in_x, wall_in_x - sx * jit)
                bm_add_box(bm, rx0, rx1, by0, by1, bz0, bz1, bevel=0.009, mat_idx=0 if (bi + zi) % 3 else 1, uv_scale=0.46)
        # Upper Kapota cornice frieze (Z=3.26..3.56)
        cx0 = min(sx * 5.20, sx * 5.46)
        cx1 = max(sx * 5.20, sx * 5.46)
        bm_add_box(bm, cx0, cx1, -5.00, 5.60, 3.28, 3.55, bevel=0.018, mat_idx=1, uv_scale=0.45)

        nx = -sx  # inward normal
        wall_x = sx * 5.45
        pilaster_ys = [-4.60, -2.75, -0.85, +1.05, +2.95, +4.85]
        for py in pilaster_ys:
            add_wall_pilaster(bm, wall_x, py, nx, 0.0, 0.56, 3.55, mat_carved=1)

        # Recessed Devakoshtha niches between pilasters
        niche_ys = [-3.68, -1.80, +0.10, +2.00, +3.90]
        for idx, ny_pos in enumerate(niche_ys):
            add_devakoshtha_niche(
                bm, wall_x, ny_pos, nx, 0.0,
                z_sill=0.88, width=0.98, height=1.52,
                mat_carved=1, mat_stone=0, mat_brass=2,
                add_sconce=(idx in (2, 3, 4)),
            )

    # --- 2. Front Wall Behind Camera (Y = -5.00, X = -5.50..+5.50, Z = 0..3.85) ---
    # Ensures 360-degree orbit in Three.js shows a majestic temple entrance hall behind camera
    bm_add_box(bm, -5.55, 5.55, -5.25, -4.98, 0.0, 3.88, bevel=0.0, mat_idx=0, uv_scale=0.38)
    # Dado split around doorway X=[-1.25, +1.25] so temple double doors extend down to threshold sill!
    bm_add_box(bm, -5.45, -1.24, -4.99, -4.82, 0.0, 0.56, bevel=0.012, mat_idx=1, uv_scale=0.45)
    bm_add_box(bm, +1.24, +5.45, -4.99, -4.82, 0.0, 0.56, bevel=0.012, mat_idx=1, uv_scale=0.45)
    bm_add_box(bm, -5.45, 5.45, -4.99, -4.78, 3.28, 3.55, bevel=0.016, mat_idx=1, uv_scale=0.45)

    for px in (-4.10, -1.55, +1.55, +4.10):
        add_wall_pilaster(bm, px, -4.98, 0.0, 1.0, 0.56, 3.55, mat_carved=1)
    for nx_pos in (-2.82, +2.82):
        add_devakoshtha_niche(bm, nx_pos, -4.98, 0.0, 1.0, z_sill=0.88, width=0.96, height=1.52,
                              mat_carved=1, mat_stone=0, mat_brass=2, add_sconce=True)

    # Central Temple Entrance Double Door Portal at (0, -4.98) with threshold step sill
    bm_add_box(bm, -1.25, +1.25, -4.98, -4.70, 0.0, 0.06, bevel=0.010, mat_idx=1, uv_scale=0.5)
    bm_add_box(bm, -1.25, -0.96, -4.98, -4.76, 0.0, 2.88, bevel=0.014, mat_idx=1, uv_scale=0.5)
    bm_add_box(bm, +0.96, +1.25, -4.98, -4.76, 0.0, 2.88, bevel=0.014, mat_idx=1, uv_scale=0.5)
    bm_add_box(bm, -1.35, +1.35, -4.98, -4.72, 2.75, 3.16, bevel=0.016, mat_idx=1, uv_scale=0.5)
    # Recessed carved teak double doors + brass lotus studs
    bm_add_box(bm, -0.96, -0.015, -4.97, -4.87, 0.06, 2.76, bevel=0.008, mat_idx=3, uv_scale=0.65)
    bm_add_box(bm, +0.015, +0.96, -4.97, -4.87, 0.06, 2.76, bevel=0.008, mat_idx=3, uv_scale=0.65)
    # Central teak door trim stile & brass knockers/studs
    for dx in (-0.68, -0.28, 0.28, 0.68):
        for dz in (0.45, 1.02, 1.59, 2.16, 2.52):
            bm_add_sphere(bm, (dx, -4.85, dz), radius=0.036, segs=6, rings=4,
                          scale=(1.0, 0.55, 1.0), mat_idx=2, smooth=True)

    # --- 3. Rear Wall Flanking the Deep Inner Sanctum (Y = +5.55, X = -5.5..+5.5) ---
    # Flanking walls outside X = ±2.55 (center X = [-2.55, +2.55] opens into deep Garbhagriha)
    for sx in (-1.0, 1.0):
        x_in = sx * 2.55
        x_out = sx * 5.55
        x0, x1 = min(x_in, x_out), max(x_in, x_out)
        bm_add_box(bm, x0, x1, 5.45, 5.75, 0.50, 3.88, bevel=0.0, mat_idx=0, uv_scale=0.38)
        bm_add_box(bm, x0, x1, 5.26, 5.48, 0.50, 0.68, bevel=0.016, mat_idx=1, uv_scale=0.48)
        bm_add_box(bm, x0, x1, 5.34, 5.48, 2.52, 2.66, bevel=0.014, mat_idx=1, uv_scale=0.50)
        bm_add_box(bm, x0, x1, 5.24, 5.48, 3.28, 3.55, bevel=0.016, mat_idx=1, uv_scale=0.45)
        # Uneven hand-dressed carved stone masonry courses across rear flanking walls
        for bi in range(5):
            bx0 = min(sx * (2.65 + bi * 0.56), sx * (2.65 + bi * 0.56 + 0.52))
            bx1 = max(sx * (2.65 + bi * 0.56), sx * (2.65 + bi * 0.56 + 0.52))
            for zi, (bz0, bz1) in enumerate([(0.70, 1.15), (2.68, 3.24)]):
                jit = 0.010 + ((bi * 5 + zi * 11) % 4) * 0.005
                bm_add_box(bm, bx0, bx1, 5.45 - jit, 5.46, bz0, bz1, bevel=0.009,
                           mat_idx=0 if (bi + zi) % 2 else 1, uv_scale=0.46)
        add_wall_pilaster(bm, sx * 2.72, 5.45, 0.0, -1.0, 0.56, 3.55, mat_carved=1)
        add_wall_pilaster(bm, sx * 4.85, 5.45, 0.0, -1.0, 0.56, 3.55, mat_carved=1)
        add_devakoshtha_niche(bm, sx * 3.78, 5.45, 0.0, -1.0, z_sill=1.05, width=0.92, height=1.48,
                              mat_carved=1, mat_stone=0, mat_brass=2, add_sconce=True)

    # Rearmost sanctum enclosure wall behind golden mandala (Y = +5.50..+5.75)
    bm_add_box(bm, -2.65, 2.65, 5.50, 5.78, 0.50, 3.88, bevel=0.0, mat_idx=0, uv_scale=0.38)
    # Inner sanctum side alcove walls (X = ±2.55, Y = 3.75..5.55)
    for sx in (-1.0, 1.0):
        ax0, ax1 = min(sx * 2.52, sx * 2.76), max(sx * 2.52, sx * 2.76)
        bm_add_box(bm, ax0, ax1, 3.75, 5.55, 0.50, 3.85, bevel=0.01, mat_idx=0, uv_scale=0.40)
        add_wall_pilaster(bm, sx * 2.52, 4.65, -sx, 0.0, 0.56, 3.55, mat_carved=1)
        # Uneven stone frieze relief blocks flanking alcove pilaster
        for yi in range(3):
            y_b = 3.92 + yi * 0.54
            jit = 0.012 + (yi % 2) * 0.008
            rx0 = min(sx * 2.52, sx * (2.52 - jit))
            rx1 = max(sx * 2.52, sx * (2.52 - jit))
            bm_add_box(bm, rx0, rx1, y_b, y_b + 0.48, 2.62, 3.24, bevel=0.010, mat_idx=1, uv_scale=0.50)
        # Warm brass sconce inside sanctum side alcove
        add_devakoshtha_niche(bm, sx * 2.52, 4.18, -sx, 0.0, z_sill=1.10, width=0.62, height=1.15,
                              mat_carved=1, mat_stone=0, mat_brass=2, add_sconce=True)

    # --- 4. Coffered Stone Beam Ceiling (`Z = 3.55..3.88`) ---
    # Top ceiling roof slab closing 100% overhead
    bm_add_box(bm, -5.65, 5.65, -5.15, 5.75, 3.82, 3.98, bevel=0.0, mat_idx=0, uv_scale=0.38)

    # Longitudinal Y-beams aligned directly on pillar X axes
    beam_xs = [-3.80, -2.35, -1.45, +1.45, +2.35, +3.80]
    for bx in beam_xs:
        bm_add_box(bm, bx - 0.16, bx + 0.16, -5.02, 5.55, 3.54, 3.83,
                   bevel=0.015, mat_idx=1, uv_scale=0.48)

    # Transverse X-beams aligned directly on pillar Y axes
    beam_ys = [-3.80, -2.00, +0.95, +2.65, +3.75, +4.70]
    for by in beam_ys:
        bm_add_box(bm, -5.45, 5.45, by - 0.16, by + 0.16, 3.54, 3.83,
                   bevel=0.015, mat_idx=1, uv_scale=0.48)

    # Coffered stepped stone frames + sculpted ceiling lotus bosses inside central bays
    coffer_bays = [
        (0.0, -0.52, 2.50, 2.50),
        (0.0, +1.80, 2.50, 1.35),
        (-3.08, -0.52, 1.15, 2.50),
        (+3.08, -0.52, 1.15, 2.50),
        (0.0, -2.90, 2.50, 1.45),
        (0.0, +4.22, 2.50, 0.72),
    ]
    for cx, cy, cw, cd in coffer_bays:
        hw, hd = cw * 0.5, cd * 0.5
        # Inner coffer step molding
        bm_add_box(bm, cx - hw, cx + hw, cy - hd, cy - hd + 0.10, 3.71, 3.83, bevel=0.006, mat_idx=1)
        bm_add_box(bm, cx - hw, cx + hw, cy + hd - 0.10, cy + hd, 3.71, 3.83, bevel=0.006, mat_idx=1)
        bm_add_box(bm, cx - hw, cx - hw + 0.10, cy - hd, cy + hd, 3.71, 3.83, bevel=0.006, mat_idx=1)
        bm_add_box(bm, cx + hw - 0.10, cx + hw, cy - hd, cy + hd, 3.71, 3.83, bevel=0.006, mat_idx=1)
        # Sculpted ceiling lotus boss pointing downward (-Z)
        bm_add_lotus_medallion(bm, (cx, cy, 3.82), (0, 0, -1),
                               radius=min(0.42, cw * 0.25, cd * 0.30),
                               petals=10, depth=0.045, mat_idx=1)

    mesh = finalize_bm_to_mesh(bm, "TH_Temple_Enclosure")
    obj = bpy.data.objects.new("TH_Temple_Enclosure", mesh)
    obj.data.materials.append(mat_stone)
    obj.data.materials.append(mat_carved)
    obj.data.materials.append(mat_brass)
    obj.data.materials.append(mat_teak)
    return obj


# ==============================================================================
# 7. DEEP GOLDEN INNER SANCTUM, SILK DRAPES, TORANA ARCHES & HANGING BELLS
# ==============================================================================

def bm_add_cusped_torana_arch(bm, y_pos, half_span, z_spring, z_top, thickness=0.22,
                              cusps=7, mat_gold=0, add_crest=True):
    """Build an ornate multi-cusped South Indian Makara Torana archway + top crest."""
    uv_layer = ensure_uv(bm)
    prev_faces = set(bm.faces)

    steps = 34
    pts_in = []
    pts_out = []
    for i in range(steps + 1):
        t = i / steps
        ang = math.pi * (1.0 - t)  # pi (left) -> 0 (right)
        cusp_wave = abs(math.sin(t * cusps * math.pi)) * 0.065
        r_in_x = half_span * math.cos(ang)
        r_in_z = (z_top - z_spring - 0.22) * (math.sin(ang) ** 0.85) + cusp_wave
        pts_in.append((r_in_x, z_spring + r_in_z))

        r_out_x = (half_span + 0.16) * math.cos(ang)
        r_out_z = (z_top - z_spring) * (math.sin(ang) ** 0.72)
        pts_out.append((r_out_x, z_spring + max(r_out_z, r_in_z + 0.14)))

    y0 = y_pos - thickness * 0.5
    y1 = y_pos + thickness * 0.5

    front_in = [bm.verts.new((px, y0, pz)) for px, pz in pts_in]
    front_out = [bm.verts.new((px, y0, pz)) for px, pz in pts_out]
    back_in = [bm.verts.new((px, y1, pz)) for px, pz in pts_in]
    back_out = [bm.verts.new((px, y1, pz)) for px, pz in pts_out]

    for i in range(steps):
        bm.faces.new((front_in[i], front_in[i + 1], front_out[i + 1], front_out[i]))
        bm.faces.new((back_out[i], back_out[i + 1], back_in[i + 1], back_in[i]))
        bm.faces.new((back_in[i], back_in[i + 1], front_in[i + 1], front_in[i]))
        bm.faces.new((front_out[i], front_out[i + 1], back_out[i + 1], back_out[i]))

    new_faces = [f for f in bm.faces if f not in prev_faces]
    bmesh.ops.recalc_face_normals(bm, faces=new_faces)
    assign_mat_and_uv(new_faces, mat_gold, uv_layer, uv_scale=0.55, smooth=True)

    if add_crest:
        bm_add_lotus_medallion(bm, (0.0, y0 - 0.02, z_top - 0.14), (0, -1, 0),
                               radius=0.18, petals=12, depth=0.042, mat_idx=mat_gold)
        bm_add_lathe(bm, [(0.08, z_top - 0.02), (0.095, z_top + 0.02), (0.045, z_top + 0.07), (0.015, z_top + 0.11)],
                     segments=12, center=(0.0, y_pos, 0.0), mat_idx=mat_gold, smooth=True)


def bm_add_pleated_curtain(bm, x_outer, x_inner, y_base, z_bot, z_top,
                           z_tie=1.62, mat_drape=0, mat_gold=1):
    """
    Build a flowing pleated temple silk drape hanging from z_top down to z_bot,
    gently gathered outward near z_tie without floating straight cross-bars.
    """
    uv_layer = ensure_uv(bm)
    cols = 24
    rows = 14
    verts = []

    width = abs(x_inner - x_outer)
    sgn = 1.0 if x_inner > x_outer else -1.0  # +1 on left side (x_outer < x_inner), -1 on right

    for r in range(rows + 1):
        v = r / rows  # 0 at bottom, 1 at top
        z = z_bot + v * (z_top - z_bot)
        dist_tie = abs(z - z_tie) / 0.85
        gather = math.exp(-(dist_tie ** 2) * 1.4) * 0.30
        flare = math.exp(-((z - z_bot) / 0.35) ** 2) * 0.06
        row_v = []
        for c in range(cols + 1):
            u = c / cols  # 0 at inner glowing edge, 1 at outer wall edge!
            x_unpinched = x_inner - sgn * u * width
            x = x_unpinched - sgn * (1.0 - u) * (gather * width * 0.85 - flare * width)
            pleat_amp = (0.052 + 0.028 * (1.0 - v)) * (1.0 - 0.35 * gather)
            y = y_base + math.sin(u * 7.0 * math.pi) * pleat_amp
            row_v.append(bm.verts.new((x, y, z)))
        verts.append(row_v)

    for r in range(rows):
        v0 = r / rows
        v1 = (r + 1) / rows
        for c in range(cols):
            u0 = c / cols
            u1 = (c + 1) / cols
            if sgn > 0:
                f = bm.faces.new((verts[r][c], verts[r + 1][c], verts[r + 1][c + 1], verts[r][c + 1]))
            else:
                f = bm.faces.new((verts[r][c], verts[r][c + 1], verts[r + 1][c + 1], verts[r + 1][c]))
            f.material_index = mat_drape
            f.smooth = True
            for lp in f.loops:
                uu = u0 if lp.vert in (verts[r][c], verts[r + 1][c]) else u1
                vv = v0 if lp.vert in (verts[r][c], verts[r][c + 1]) else v1
                lp[uv_layer].uv = (uu, vv)

    # Compact gold braided sash clasp tucked closely around the gathered inner fold at z_tie
    tie_r_idx = min(rows, max(1, int(round(((z_tie - z_bot) / (z_top - z_bot)) * rows))))
    x_tie_in = verts[tie_r_idx][0].co.x
    bm_add_lathe(bm, [(0.085, z_tie - 0.03), (0.098, z_tie), (0.085, z_tie + 0.03)],
                 segments=10, center=(x_tie_in - sgn * 0.055, y_base, 0.0),
                 mat_idx=mat_gold, smooth=True)


def bm_add_hanging_brass_bell(bm, x, y, z_top, z_bell, scale=1.0, mat_brass=0):
    """Build a finely turned brass temple bell suspended on a linked brass chain."""
    # Chain from z_top down to z_bell
    bm_add_lathe(bm, [(0.007 * scale, z_bell + 0.14 * scale), (0.007 * scale, z_top)],
                 segments=8, center=(x, y, 0.0), mat_idx=mat_brass, smooth=True)
    # Chain rings every 0.15m
    z_cur = z_bell + 0.20 * scale
    while z_cur < z_top - 0.08:
        bm_add_sphere(bm, (x, y, z_cur), radius=0.015 * scale, segs=6, rings=4,
                      scale=(0.8, 0.8, 1.5), mat_idx=mat_brass, smooth=True)
        z_cur += 0.15

    # Turned bell dome profile (`Ghanta`)
    s = scale
    bell_prof = [
        (0.095 * s, z_bell),
        (0.088 * s, z_bell + 0.018 * s),
        (0.062 * s, z_bell + 0.055 * s),
        (0.056 * s, z_bell + 0.105 * s),
        (0.038 * s, z_bell + 0.135 * s),
        (0.018 * s, z_bell + 0.165 * s),
    ]
    bm_add_lathe(bm, bell_prof, segments=16, center=(x, y, 0.0), mat_idx=mat_brass, smooth=True)
    # Clapper sphere inside bell bottom
    bm_add_sphere(bm, (x, y, z_bell - 0.015 * s), radius=0.022 * s, segs=8, rings=6,
                  mat_idx=mat_brass, smooth=True)


def build_inner_sanctum(mat_carved, mat_brass, mat_drape, mat_mandala):
    objs = []

    # 1. Golden Makara Torana Archways + Inner Receding Golden Pilasters (Carved Stone + Brass)
    bm_arch = bmesh.new()
    # Front Sanctum Torana spanning between Inner Portal Pillars at Y=+3.75 (mat_carved=0, mat_brass=1)
    bm_add_cusped_torana_arch(bm_arch, y_pos=3.75, half_span=1.24, z_spring=2.62, z_top=3.48,
                              thickness=0.26, cusps=7, mat_gold=0, add_crest=True)
    # Second Inner Receding Golden Pilaster & Arch Frame at Y=+4.65 (no duplicate disk crest)
    for sx in (-1.0, 1.0):
        px = sx * 1.05
        bm_add_box(bm_arch, px - 0.18, px + 0.18, 4.50, 4.80, 0.56, 0.88, bevel=0.012, mat_idx=0)
        bm_add_box(bm_arch, px - 0.14, px + 0.14, 4.52, 4.78, 0.88, 2.85, bevel=0.010, mat_idx=0)
        bm_add_box(bm_arch, px - 0.20, px + 0.20, 4.48, 4.82, 2.85, 3.55, bevel=0.012, mat_idx=0)
    bm_add_cusped_torana_arch(bm_arch, y_pos=4.65, half_span=0.92, z_spring=2.36, z_top=3.16,
                              thickness=0.20, cusps=5, mat_gold=0, add_crest=False)

    # Stepped Carved Shrine Doorframe (Dwara) + inner Prabhavali shrine canopy at Y=+5.35
    bm_add_box(bm_arch, -1.52, -1.24, 5.28, 5.52, 0.56, 3.38, bevel=0.014, mat_idx=0)
    bm_add_box(bm_arch, +1.24, +1.52, 5.28, 5.52, 0.56, 3.38, bevel=0.014, mat_idx=0)
    bm_add_box(bm_arch, -1.62, +1.62, 5.24, 5.52, 3.20, 3.52, bevel=0.016, mat_idx=0)
    # Inner stepped gilded shrine Vimana canopy above mandala
    bm_add_box(bm_arch, -1.10, +1.10, 5.18, 5.44, 2.75, 2.92, bevel=0.012, mat_idx=0)
    bm_add_box(bm_arch, -0.78, +0.78, 5.20, 5.44, 2.92, 3.08, bevel=0.012, mat_idx=0)
    bm_add_box(bm_arch, -0.45, +0.45, 5.22, 5.44, 3.08, 3.20, bevel=0.010, mat_idx=0)
    # Central raised golden stepped altar threshold platform at Y=5.02..5.45
    bm_add_box(bm_arch, -1.30, +1.30, 5.02, 5.50, 0.56, 0.72, bevel=0.014, mat_idx=0)

    # Two slender Sanctum Standing Brass Lamps (Deepastambham) flanking the glowing shrine
    for sx in (-1.0, 1.0):
        lx, ly = sx * 0.72, 4.96
        lamp_prof = [
            (0.14, 0.72), (0.12, 0.76), (0.045, 0.82), (0.032, 1.15),
            (0.055, 1.24), (0.030, 1.32), (0.025, 1.56), (0.14, 1.62),
            (0.045, 1.66), (0.022, 1.74), (0.008, 1.80),
        ]
        bm_add_lathe(bm_arch, lamp_prof, segments=12, center=(lx, ly, 0.0), mat_idx=1, smooth=True)

    # Hanging Brass Temple Bells inside Sanctum Archways
    bell_specs = [
        (-0.88, 3.76, 3.32, 2.52, 0.92),
        (-0.46, 3.76, 3.42, 2.78, 0.82),
        (+0.46, 3.76, 3.42, 2.78, 0.82),
        (+0.88, 3.76, 3.32, 2.52, 0.92),
        (0.00, 4.35, 3.68, 2.58, 1.25),
        (-0.55, 4.65, 3.04, 2.38, 0.80),
        (+0.55, 4.65, 3.04, 2.38, 0.80),
    ]
    for bx, by, bzt, bzb, bsc in bell_specs:
        bm_add_hanging_brass_bell(bm_arch, bx, by, bzt, bzb, scale=bsc, mat_brass=1)

    mesh_arch = finalize_bm_to_mesh(bm_arch, "TH_Sanctum_Arch_And_Bells")
    obj_arch = bpy.data.objects.new("TH_Sanctum_Arch_And_Bells", mesh_arch)
    obj_arch.data.materials.append(mat_carved)
    obj_arch.data.materials.append(mat_brass)
    objs.append(obj_arch)

    # 2. Layered Flowing Plum-Magenta & Gold Silk Sanctuary Drapes (Y=+3.92 and Y=+4.50)
    bm_dr = bmesh.new()
    bm_add_pleated_curtain(bm_dr, x_outer=-2.50, x_inner=-0.96, y_base=3.92,
                           z_bot=0.57, z_top=3.48, z_tie=1.62, mat_drape=0, mat_gold=1)
    bm_add_pleated_curtain(bm_dr, x_outer=+2.50, x_inner=+0.96, y_base=3.92,
                           z_bot=0.57, z_top=3.48, z_tie=1.62, mat_drape=0, mat_gold=1)
    bm_add_pleated_curtain(bm_dr, x_outer=-2.35, x_inner=-0.76, y_base=4.50,
                           z_bot=0.57, z_top=3.44, z_tie=1.75, mat_drape=0, mat_gold=1)
    bm_add_pleated_curtain(bm_dr, x_outer=+2.35, x_inner=+0.76, y_base=4.50,
                           z_bot=0.57, z_top=3.44, z_tie=1.75, mat_drape=0, mat_gold=1)
    mesh_dr = finalize_bm_to_mesh(bm_dr, "TH_Sanctum_Silk_Drapes")
    obj_dr = bpy.data.objects.new("TH_Sanctum_Silk_Drapes", mesh_dr)
    obj_dr.data.materials.append(mat_drape)
    obj_dr.data.materials.append(mat_brass)
    objs.append(obj_dr)

    # 3. Embossed Glowing Golden Garbhagriha Mandala Backdrop at Y = +5.42
    bm_m = bmesh.new()
    uv_m = ensure_uv(bm_m)
    v0 = bm_m.verts.new((-1.32, 5.42, 0.68))
    v1 = bm_m.verts.new((+1.32, 5.42, 0.68))
    v2 = bm_m.verts.new((+1.32, 5.42, 3.24))
    v3 = bm_m.verts.new((-1.32, 5.42, 3.24))
    f_quad = bm_m.faces.new((v0, v1, v2, v3))
    f_quad.material_index = 0
    for lp, uv_val in zip(f_quad.loops, [(0, 0), (1, 0), (1, 1), (0, 1)]):
        lp[uv_m].uv = uv_val

    # Subtle antique-gold bas-relief Prabhavali lotus centered at (0, 5.40, 1.82)
    bm_add_lotus_medallion(bm_m, (0.0, 5.40, 1.82), (0, -1, 0),
                           radius=0.42, petals=12, depth=0.016, mat_idx=0, uv_scale=0.45)

    mesh_m = finalize_bm_to_mesh(bm_m, "TH_Sanctum_Golden_Mandala")
    obj_m = bpy.data.objects.new("TH_Sanctum_Golden_Mandala", mesh_m)
    obj_m.data.materials.append(mat_mandala)
    objs.append(obj_m)

    return objs


# ==============================================================================
# 8. SCENE BUILD, GLB EXPORT & EEVEE VERIFICATION RENDERS
# ==============================================================================

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def set_look_at(obj, target):
    direction = Vector(target) - obj.location
    rot_quat = direction.to_track_quat("-Z", "Y")
    obj.rotation_euler = rot_quat.to_euler()


def add_verification_lighting_and_cameras():
    """Temporary warm hall lighting & cameras solely for PNG verification (excluded from GLB)."""
    coll = bpy.data.collections.new("Verify_Studio")
    bpy.context.scene.collection.children.link(coll)

    # Warm temple world ambient
    world = bpy.data.worlds.new("TempleWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.08, 0.045, 0.025, 1.0)
        bg.inputs["Strength"].default_value = 0.7

    def add_point(name, loc, energy, color, radius=0.35):
        ld = bpy.data.lights.new(name, type="POINT")
        ld.energy = energy
        ld.color = color
        ld.shadow_soft_size = radius
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        coll.objects.link(lo)

    # Warm hall key, central lamp glow proxy, flanking pillar highlights & glowing sanctum core
    add_point("L_CentralLampGlow", (0.0, 0.35, 1.05), 185.0, (1.0, 0.72, 0.32), 0.16)
    add_point("L_FrontKeyLeft", (-1.55, -1.65, 2.65), 250.0, (1.0, 0.80, 0.48), 0.55)
    add_point("L_FrontKeyRight", (1.55, -1.65, 2.65), 220.0, (1.0, 0.78, 0.46), 0.55)
    add_point("L_SidePillarL", (-2.10, 0.45, 2.05), 140.0, (1.0, 0.76, 0.42), 0.45)
    add_point("L_SidePillarR", (2.10, 0.45, 2.05), 140.0, (1.0, 0.76, 0.42), 0.45)
    add_point("L_SanctumHeart", (0.0, 4.75, 1.85), 160.0, (1.0, 0.68, 0.24), 0.55)
    add_point("L_SanctumArch", (0.0, 3.60, 2.90), 175.0, (1.0, 0.75, 0.38), 0.50)
    add_point("L_Rear360Fill", (0.0, -3.20, 2.55), 210.0, (1.0, 0.78, 0.48), 0.60)

    # Cameras
    def add_cam(name, loc, target, lens=28.0):
        cd = bpy.data.cameras.new(name)
        cd.lens = lens
        cd.clip_start = 0.05
        cd.clip_end = 50.0
        co = bpy.data.objects.new(name, cd)
        co.location = loc
        set_look_at(co, target)
        coll.objects.link(co)
        return co

    cam_main = add_cam("Cam_Main", (0.0, -4.1, 1.52), (0.0, 0.45, 0.92), lens=26.0)
    cam_close = add_cam("Cam_Closeup", (-0.65, -0.95, 1.28), (-2.15, 1.15, 1.45), lens=32.0)
    cam_360 = add_cam("Cam_360Back", (0.35, 2.30, 1.65), (-0.4, -4.50, 1.45), lens=24.0)
    return cam_main, cam_close, cam_360


def render_verification_shots(cam_main, cam_close, cam_360):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 48
    if hasattr(scene.eevee, "use_raytracing"):
        scene.eevee.use_raytracing = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720

    os.makedirs(os.path.dirname(OUT_RENDER_MAIN), exist_ok=True)
    for cam, path in [
        (cam_main, OUT_RENDER_MAIN),
        (cam_close, OUT_RENDER_CLOSE),
        (cam_360, OUT_RENDER_BACK),
    ]:
        scene.camera = cam
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        print("Rendered verification shot:", path)


def build_scene_and_export():
    t_start = time.time()
    clear_scene()

    print("=== 1. Generating 1024x1024 PBR Texture Sets ===")
    tex_stone_blk = build_sandstone_block_bundle(1024)
    tex_stone_carved = build_sandstone_carved_bundle(1024)
    tex_granite = build_polished_granite_bundle(1024)
    tex_carpet = build_carpet_zari_bundle(1024)
    tex_drape = build_silk_drape_bundle(1024)
    tex_mandala = build_sanctum_mandala_bundle(1024)
    tex_brass = build_polished_brass_bundle(512)
    tex_teak = build_dark_teak_bundle(512)

    print("=== 2. Building glTF-Compliant Materials ===")
    mat_stone_blk = build_pbr_material("TH_Dravidian_Stone", tex_stone_blk, normal_strength=0.95,
                                       specular_ior_level=0.25)
    mat_stone_carved = build_pbr_material("TH_Dravidian_Carved", tex_stone_carved, normal_strength=1.15,
                                          specular_ior_level=0.30)
    mat_granite = build_pbr_material("TH_Polished_Granite", tex_granite, normal_strength=0.50,
                                     coat_weight=0.0, specular_ior_level=0.65)
    mat_carpet = build_pbr_material("TH_Velvet_Crimson_Carpet", tex_carpet, normal_strength=0.65,
                                    repeat=True, sheen_weight=0.0, specular_ior_level=0.04)
    mat_drape = build_pbr_material("TH_Sanctum_Silk_Drape", tex_drape, normal_strength=0.60,
                                   repeat=False, sheen_weight=0.0,
                                   specular_ior_level=0.18, specular_tint=(0.95, 0.32, 0.65))
    mat_mandala = build_pbr_material("TH_Sanctum_Golden_Mandala", tex_mandala, normal_strength=0.90,
                                     emissive_strength=0.72, repeat=False, specular_ior_level=0.30)
    mat_brass = build_pbr_material("TH_Polished_Brass", tex_brass, normal_strength=0.45)
    mat_teak = build_pbr_material("TH_Dark_Teak", tex_teak, normal_strength=0.75,
                                  specular_ior_level=0.12)

    arch_coll = bpy.data.collections.new("Temple_Architecture")
    bpy.context.scene.collection.children.link(arch_coll)

    print("=== 3. Building Floor, Steps & Carpet ===")
    objs = []
    objs.extend(build_floor_and_steps(mat_granite, mat_stone_blk, mat_stone_carved))
    objs.extend(build_crimson_carpet_and_rods(mat_carpet, mat_brass))

    print("=== 4. Building 8 Sculpted Dravidian Pillars ===")
    bm_pillars = bmesh.new()
    pillar_specs = [
        # (x, y, z_base, z_top, has_step_pier)
        (-2.35, +0.95, 0.00, 3.58, False),  # Foreground showcase L
        (+2.35, +0.95, 0.00, 3.58, False),  # Foreground showcase R
        (-1.95, +2.65, 0.56, 3.58, True),   # Mid step pillar L (on stone pier)
        (+1.95, +2.65, 0.56, 3.58, True),   # Mid step pillar R (on stone pier)
        (-1.45, +3.75, 0.56, 3.58, False),  # Inner sanctum portal L
        (+1.45, +3.75, 0.56, 3.58, False),  # Inner sanctum portal R
        (-3.80, -2.00, 0.00, 3.58, False),  # Rear-side enclosure L (for 360°)
        (+3.80, -2.00, 0.00, 3.58, False),  # Rear-side enclosure R (for 360°)
    ]
    for px, py, zb, zt, has_pier in pillar_specs:
        build_dravidian_pillar(bm_pillars, px, py, zb, zt,
                               mat_carved=0, mat_stone=1,
                               has_step_pier=has_pier, pier_z_floor=0.0)

    mesh_p = finalize_bm_to_mesh(bm_pillars, "TH_Carved_Pillars")
    obj_p = bpy.data.objects.new("TH_Carved_Pillars", mesh_p)
    obj_p.data.materials.append(mat_stone_carved)
    obj_p.data.materials.append(mat_stone_blk)
    objs.append(obj_p)

    print("=== 5. Building 360° Enclosure Walls & Coffered Ceiling ===")
    objs.append(build_360_walls_and_coffered_ceiling(mat_stone_blk, mat_stone_carved, mat_brass, mat_teak))

    print("=== 6. Building Deep Golden Inner Sanctum & Silk Drapes ===")
    objs.extend(build_inner_sanctum(mat_stone_carved, mat_brass, mat_drape, mat_mandala))

    total_tris = 0
    for o in objs:
        arch_coll.objects.link(o)
        tris = sum(max(0, len(poly.vertices) - 2) for poly in o.data.polygons)
        total_tris += tris
        print(f"  {o.name}: {tris} tris")
    print(f"=== TOTAL ARCHITECTURE TRIS: {total_tris} ===")

    # Select ONLY architectural objects and export clean .glb
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]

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
    glb_mb = os.path.getsize(OUT_GLB) / (1024 * 1024)
    print(f"Exported GLB: {OUT_GLB} ({glb_mb:.2f} MB)")

    # Quick GLB header sanity check
    with open(OUT_GLB, "rb") as f:
        hdr = f.read()
    jlen = struct.unpack("<I", hdr[12:16])[0]
    gjson = json.loads(hdr[20:20 + jlen])
    print("GLB Embedded Images:", len(gjson.get("images", [])),
          "Materials:", len(gjson.get("materials", [])),
          "Meshes:", len(gjson.get("meshes", [])))

    print("=== 7. Rendering Multi-Angle EEVEE Verification Shots ===")
    cam_main, cam_close, cam_360 = add_verification_lighting_and_cameras()
    render_verification_shots(cam_main, cam_close, cam_360)
    print(f"=== COMPLETE in {time.time() - t_start:.2f}s ===")


if __name__ == "__main__":
    build_scene_and_export()
