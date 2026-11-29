"""
Photorealistic South Indian Saree Host builder for Blender 5.3.

Builds `public/models/saree_host_blender.glb` on top of `public/models/avaturn.glb`'s
54-bone humanoid Armature and 73 facial ARKit/viseme shape keys, matching:
  - REFERENCE/FACE.png (face projection, warm wheatish skin, bindi, sindoor, jhumkas,
    double-strand gold necklace, center-parted sleek black hair, dual white jasmine garlands)
  - REFERENCE/HOST.png (plum-magenta Kanjeevaram silk saree & short-sleeve zari cuff blouse,
    embossed gold wrist bangles)
  - REFERENCE/POSITION.png (full-body Nivi drape with front waist pleats, diagonal left-shoulder
    pallu, wide copper-gold zari borders, scattered gold buttis, bare feet peeking at hem)

Usage:
  C:/Program Files/Blender Foundation/Blender 5.3/blender.exe --background --python build_saree_host.py
"""

import math
import os
import random
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler, Matrix
from mathutils.bvhtree import BVHTree

ROOT = r"d:\VILAKU INAUGRAL ANIMATION"
AVATURN_GLB = os.path.join(ROOT, "public", "models", "avaturn.glb")
FACE_REF = os.path.join(ROOT, "REFERENCE", "FACE.png")
OUT_GLB = os.path.join(ROOT, "public", "models", "saree_host_blender.glb")
VERIFY_PNG = os.path.join(ROOT, "blender", "renders", "verify_host.png")
VERIFY_CLOSEUP_TMP = os.path.join(ROOT, "blender", "renders", "_tmp_closeup.png")
VERIFY_FULL_TMP = os.path.join(ROOT, "blender", "renders", "_tmp_full.png")

# Target South Indian warm wheatish skin (sampled from FACE.png cheek median in sRGB)
TARGET_SKIN_SRGB = np.array([0.627, 0.424, 0.306], dtype=np.float32)

# Kanjeevaram palette
PLUM_SILK_SRGB = np.array([0.415, 0.022, 0.172], dtype=np.float32)   # #6a062c rich plum-magenta
PLUM_DARK_SRGB = np.array([0.285, 0.014, 0.115], dtype=np.float32)
ZARI_GOLD_SRGB = np.array([0.845, 0.608, 0.168], dtype=np.float32)   # #d89b2b antique copper-gold
ZARI_BRIGHT_SRGB = np.array([0.945, 0.745, 0.290], dtype=np.float32)
ZARI_COPPER_SRGB = np.array([0.680, 0.405, 0.110], dtype=np.float32)


def srgb_to_linear(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def ensure_dir(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def set_node_input(node, names, val):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = val
            return


def make_packed_image(name, rgba_float_srgb, colorspace="sRGB"):
    """Create and pack a Blender Image from a (H, W, 4) float32 array in [0, 1]."""
    h, w, _ = rgba_float_srgb.shape
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba_float_srgb, 0.0, 1.0).astype(np.float32).ravel())
    img.pack()
    return img


def assign_armature_and_weights(obj, arm_obj, weight_fn):
    """Attach Armature modifier and populate vertex group weights from weight_fn(v.co) -> dict."""
    obj.parent = arm_obj
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    vg_cache = {}
    for b in arm_obj.data.bones:
        vg_cache[b.name] = obj.vertex_groups.new(name=b.name)
    for v in obj.data.vertices:
        wdict = weight_fn(v.co)
        tot = sum(max(0.0, float(w)) for w in wdict.values())
        if tot <= 1e-6:
            continue
        for bname, w in wdict.items():
            if w > 1e-4 and bname in vg_cache:
                vg_cache[bname].add([v.index], float(w) / tot, "REPLACE")


def create_mesh_obj(name, bm, mat, arm_obj=None, weight_fn=None, smooth=True):
    """Finalize BMesh into an object, optionally UV/smooth/skin-weight it."""
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat is not None:
        mesh.materials.append(mat)
    if arm_obj is not None and weight_fn is not None:
        assign_armature_and_weights(obj, arm_obj, weight_fn)
    return obj


# ---------------------------------------------------------------------------
# 1. PHOTOREALISTIC FACE PROJECTION + SKIN TONE ALIGNMENT
# ---------------------------------------------------------------------------
def rasterize_head_uv_to_3d(head_obj, size=1024):
    """
    Rasterize Head_Mesh UV triangles into a (size, size, 3) array of 3D positions
    and a (size, size) boolean coverage mask, with 10px seam dilation.
    """
    me = head_obj.data
    uv_layer = me.uv_layers.active.data
    verts = np.array([v.co[:] for v in me.vertices], dtype=np.float32)

    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)

    for poly in me.polygons:
        loops = list(poly.loop_indices)
        tris = [(loops[0], loops[i], loops[i + 1]) for i in range(1, len(loops) - 1)]
        for l0, l1, l2 in tris:
            uv0 = np.array([uv_layer[l0].uv.x, uv_layer[l0].uv.y], dtype=np.float32) * (size - 1)
            uv1 = np.array([uv_layer[l1].uv.x, uv_layer[l1].uv.y], dtype=np.float32) * (size - 1)
            uv2 = np.array([uv_layer[l2].uv.x, uv_layer[l2].uv.y], dtype=np.float32) * (size - 1)

            p0 = verts[me.loops[l0].vertex_index]
            p1 = verts[me.loops[l1].vertex_index]
            p2 = verts[me.loops[l2].vertex_index]

            denom = (uv1[1] - uv2[1]) * (uv0[0] - uv2[0]) + (uv2[0] - uv1[0]) * (uv0[1] - uv2[1])
            if abs(denom) < 1e-6:
                continue

            x0 = max(0, int(math.floor(min(uv0[0], uv1[0], uv2[0]))))
            x1 = min(size - 1, int(math.ceil(max(uv0[0], uv1[0], uv2[0]))))
            y0 = max(0, int(math.floor(min(uv0[1], uv1[1], uv2[1]))))
            y1 = min(size - 1, int(math.ceil(max(uv0[1], uv1[1], uv2[1]))))
            if x1 < x0 or y1 < y0:
                continue

            gx, gy = np.meshgrid(np.arange(x0, x1 + 1, dtype=np.float32),
                                 np.arange(y0, y1 + 1, dtype=np.float32))
            w0 = ((uv1[1] - uv2[1]) * (gx - uv2[0]) + (uv2[0] - uv1[0]) * (gy - uv2[1])) / denom
            w1 = ((uv2[1] - uv0[1]) * (gx - uv2[0]) + (uv0[0] - uv2[0]) * (gy - uv2[1])) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not np.any(inside):
                continue

            sub_pos = (
                w0[inside][:, None] * p0[None, :] +
                w1[inside][:, None] * p1[None, :] +
                w2[inside][:, None] * p2[None, :]
            )
            sub_mask = mask[y0:y1 + 1, x0:x1 + 1]
            sub_p = pos_map[y0:y1 + 1, x0:x1 + 1]
            sub_p[inside] = sub_pos
            sub_mask[inside] = True

    # Dilate 3D positions outward by 10px for clean mipmap borders
    cur_mask = mask.copy()
    cur_pos = pos_map.copy()
    for _ in range(10):
        nxt_mask = cur_mask.copy()
        nxt_pos = cur_pos.copy()
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            shifted_m = np.roll(np.roll(cur_mask, dy, axis=0), dx, axis=1)
            shifted_p = np.roll(np.roll(cur_pos, dy, axis=0), dx, axis=1)
            fill = (~nxt_mask) & shifted_m
            nxt_pos[fill] = shifted_p[fill]
            nxt_mask[fill] = True
        cur_mask = nxt_mask
        cur_pos = nxt_pos
    return cur_pos, cur_mask


def sample_bilinear(img_arr, fx, fy):
    """Sample (H, W, C) image using normalized coords fx in [0,1], fy in [0,1] (bottom-up)."""
    h, w, _ = img_arr.shape
    px = np.clip(fx * (w - 1), 0.0, w - 1.001)
    py = np.clip(fy * (h - 1), 0.0, h - 1.001)
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    dx = (px - x0)[..., None]
    dy = (py - y0)[..., None]
    c00 = img_arr[y0, x0]
    c10 = img_arr[y0, x0 + 1]
    c01 = img_arr[y0 + 1, x0]
    c11 = img_arr[y0 + 1, x0 + 1]
    return (c00 * (1 - dx) * (1 - dy) +
            c10 * dx * (1 - dy) +
            c01 * (1 - dx) * dy +
            c11 * dx * dy)


def bake_face_and_skin_textures(head_obj, body_obj, eye_obj):
    """
    1) Color-match Image_11 (Head) & Image_1 (Body) to FACE.png's South Indian skin tone.
    2) Project REFERENCE/FACE.png landmarks directly onto Head_Mesh front face with smooth feathering.
    3) Bake sharp crimson bindi + kumkum sindoor + clean eyelid rim protection.
    4) Recolor Eye_Mesh iris (Image_4) to deep warm dark-brown (#2a1810).
    """
    print("[FaceBake] Loading FACE.png and calibrating skin tone...")
    fimg = bpy.data.images.load(FACE_REF)
    fw, fh = fimg.size
    fpx = np.array(fimg.pixels[:], dtype=np.float32).reshape(fh, fw, 4)

    # Original Head texture (Image_11) and Body texture (Image_1)
    im_head = bpy.data.images["Image_11"]
    hw, hh = im_head.size
    hpx = np.array(im_head.pixels[:], dtype=np.float32).reshape(hh, hw, 4)

    im_body = bpy.data.images["Image_1"]
    bw, bh = im_body.size
    bpx = np.array(im_body.pixels[:], dtype=np.float32).reshape(bh, bw, 4)

    # Compute exact color-shift multiplier from avaturn's cheek skin to FACE.png's cheek skin
    h_skin_mask = hpx[:, :, :3].mean(axis=2) > 0.25
    orig_skin_med = np.median(hpx[h_skin_mask][:, :3], axis=0)
    # Use cheek median from FACE.png (sample clean cheek patch)
    face_cheek = fpx[int(fh * 0.48):int(fh * 0.53), int(fw * 0.36):int(fw * 0.43), :3]
    target_cheek = np.median(face_cheek.reshape(-1, 3), axis=0)
    skin_scale = np.clip(target_cheek / (orig_skin_med + 1e-5), 0.55, 1.35)
    print(f"[FaceBake] Orig skin median={np.round(orig_skin_med,3)}, Target={np.round(target_cheek,3)}, Scale={np.round(skin_scale,3)}")

    # Apply smooth color match to base Head and Body textures
    base_head = hpx.copy()
    base_head[:, :, :3] = np.clip(base_head[:, :, :3] * skin_scale[None, None, :], 0.0, 1.0)
    # Slightly warm shadow areas for rich South Indian undertone
    base_head[:, :, 1] = np.clip(base_head[:, :, 1] * 0.985, 0.0, 1.0)
    base_head[:, :, 2] = np.clip(base_head[:, :, 2] * 0.96, 0.0, 1.0)

    new_body = bpx.copy()
    new_body[:, :, :3] = np.clip(new_body[:, :, :3] * skin_scale[None, None, :], 0.0, 1.0)
    new_body[:, :, 1] = np.clip(new_body[:, :, 1] * 0.985, 0.0, 1.0)
    new_body[:, :, 2] = np.clip(new_body[:, :, 2] * 0.96, 0.0, 1.0)
    im_body.pixels.foreach_set(new_body.ravel())
    im_body.pack()

    # Rasterize Head_Mesh UV -> 3D (x, y, z)
    pos3d, cov = rasterize_head_uv_to_3d(head_obj, size=hw)
    px_x = pos3d[:, :, 0]
    px_y = pos3d[:, :, 1]
    px_z = pos3d[:, :, 2]

    # Landmark alignment: Head_Mesh 3D <-> FACE.png normalized (fx, fy)
    # Head_Mesh: R_eye=(-0.0317, 1.7400), L_eye=(0.0332, 1.7394), mouth=(0.0007, 1.6768)
    # FACE.png:  R_eye=(0.4124, 0.6396), L_eye=(0.6161, 0.6396), mouth_seam=(0.5142, 0.4846),
    #            nose=(0.5142, 0.568), bindi=(0.5148, 0.6783), hairline=(0.5142, 0.742)
    mid_x_3d = 0.00075
    half_ipd_3d = 0.03245
    mid_fx = 0.51425
    half_ipd_fx = 0.10185

    # Horizontal mapping with slight cheek compression beyond eye outer corners so sides stay clean
    dx_3d = px_x - mid_x_3d
    # Keep inner face 1:1 with IPD, gently tuck outer jaw/cheekbone by ~4%
    outer_tuck = 1.0 - 0.04 * smoothstep(0.030, 0.072, np.abs(dx_3d))
    fx = mid_fx + (dx_3d / half_ipd_3d) * half_ipd_fx * outer_tuck

    # Piecewise vertical landmark mapping (3D Z -> FACE.png fy)
    z_knots = np.array([1.600, 1.628, 1.6768, 1.7098, 1.7397, 1.7670, 1.8000, 1.8350], dtype=np.float32)
    fy_knots = np.array([0.365, 0.405, 0.4846, 0.5660, 0.6396, 0.6783, 0.7380, 0.7900], dtype=np.float32)
    fy = np.interp(px_z, z_knots, fy_knots).astype(np.float32)

    proj_rgb = sample_bilinear(fpx[:, :, :3], fx, fy)

    # Smooth feather mask onto front face (y < 0.0, |x| < 0.068, z in [1.61, 1.81])
    # Tighten horizontal mask below cheek (z < 1.71) so dark hair shadows in FACE.png never touch jaw edges!
    jaw_tight = 1.0 - 0.25 * (1.0 - smoothstep(1.63, 1.72, px_z))
    m_y = 1.0 - smoothstep(-0.024, 0.004, px_y)
    m_x = 1.0 - smoothstep(0.050 * jaw_tight, 0.064 * jaw_tight, np.abs(dx_3d))
    m_z_bot = smoothstep(1.605, 1.630, px_z)
    m_z_top = 1.0 - smoothstep(1.796, 1.814, px_z)
    blend = cov.astype(np.float32) * m_y * m_x * m_z_bot * m_z_top

    # Eyelid-rim protection: prevent FACE.png iris/sclera pixels from touching 3D eyelid edge
    for ex, ez in [(-0.0317, 1.7398), (0.0332, 1.7394)]:
        er = np.sqrt(((px_x - ex) / 0.0135) ** 2 + ((px_z - ez) / 0.0052) ** 2)
        inner_eye = (1.0 - smoothstep(0.72, 1.12, er)) * (px_y < -0.02)
        kajal_tone = np.array([0.16, 0.09, 0.07], dtype=np.float32)
        proj_rgb = proj_rgb * (1.0 - 0.78 * inner_eye[..., None]) + kajal_tone[None, None, :] * (0.78 * inner_eye[..., None])

    # Composite projected FACE.png onto color-matched base_head
    out_rgb = base_head[:, :, :3] * (1.0 - blend[..., None]) + proj_rgb * blend[..., None]

    # Reinforce crisp circular crimson bindi between brows (x=0.0005, z=1.766, y<-0.04)
    bindi_d = np.sqrt((px_x - 0.0005) ** 2 + (px_z - 1.7665) ** 2)
    bindi_m = (1.0 - smoothstep(0.0017, 0.0025, bindi_d)) * (px_y < -0.04) * cov
    crimson_bindi = np.array([0.56, 0.035, 0.075], dtype=np.float32)
    out_rgb = out_rgb * (1.0 - bindi_m[..., None]) + crimson_bindi[None, None, :] * bindi_m[..., None]

    # Reinforce red kumkum sindoor smudge right at center hair parting (x=0.0, z=1.798..1.808)
    sin_d = np.sqrt(((px_x - 0.0003) / 0.0018) ** 2 + ((px_z - 1.8025) / 0.0045) ** 2)
    sin_m = (1.0 - smoothstep(0.45, 1.00, sin_d)) * (px_y < -0.025) * cov * 0.80
    kumkum_red = np.array([0.62, 0.040, 0.055], dtype=np.float32)
    out_rgb = out_rgb * (1.0 - sin_m[..., None]) + kumkum_red[None, None, :] * sin_m[..., None]

    out_rgba = base_head.copy()
    out_rgba[:, :, :3] = np.clip(out_rgb, 0.0, 1.0)
    im_head.pixels.foreach_set(out_rgba.ravel())
    im_head.pack()

    # Measure exact median sRGB color on Head_Mesh's front under-chin neck (z in [1.58, 1.63], |x|<0.03)
    neck_mask = cov & (px_z > 1.58) & (px_z < 1.63) & (np.abs(px_x) < 0.030) & (px_y < 0.010)
    if np.any(neck_mask):
        neck_srgb = np.clip(np.median(out_rgb[neck_mask], axis=0) * 1.03, 0.0, 1.0)
    else:
        neck_srgb = target_cheek
    print(f"[FaceBake] Measured front-neck sRGB={np.round(neck_srgb, 3)}")

    # Tune Head & Body material roughness/specular for warm natural skin
    for mat_name, rough in [("Head", 0.46), ("Body", 0.50)]:
        if mat_name in bpy.data.materials:
            mat = bpy.data.materials[mat_name]
            bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
            if bsdf:
                set_node_input(bsdf, ["Roughness"], rough)
                set_node_input(bsdf, ["Specular IOR Level", "Specular"], 0.34)
                set_node_input(bsdf, ["Sheen Weight", "Sheen"], 0.0)

    # Recolor Eye_Mesh iris (Image_4) to deep warm dark-brown (#2a1810)
    if "Image_4" in bpy.data.images:
        im_eye = bpy.data.images["Image_4"]
        ew, eh = im_eye.size
        epx = np.array(im_eye.pixels[:], dtype=np.float32).reshape(eh, ew, 4)
        ey_g, ex_g = np.mgrid[0:eh, 0:ew]
        dist_uv = np.sqrt(((ex_g / ew) - 0.5) ** 2 + ((ey_g / eh) - 0.5) ** 2)
        iris_m = (1.0 - smoothstep(0.14, 0.21, dist_uv)) * smoothstep(0.03, 0.065, dist_uv)
        dark_brown = np.array([0.155, 0.082, 0.048], dtype=np.float32)
        lum = epx[:, :, :3].mean(axis=2, keepdims=True)
        tinted_iris = dark_brown[None, None, :] * (0.55 + 0.85 * lum)
        epx[:, :, :3] = epx[:, :, :3] * (1.0 - 0.92 * iris_m[..., None]) + tinted_iris * (0.92 * iris_m[..., None])
        im_eye.pixels.foreach_set(np.clip(epx, 0.0, 1.0).ravel())
        im_eye.pack()

    bpy.data.images.remove(fimg)
    print("[FaceBake] Done! Face projection + skin tone + bindi/sindoor + dark brown iris baked.")
    return neck_srgb


# ---------------------------------------------------------------------------
# 2. PROCEDURAL KANJEEVARAM SILK & ZARI TEXTURES + MATERIALS
# ---------------------------------------------------------------------------
def build_kanjeevaram_materials(neck_srgb=None):
    """Generate packed 1024x1024 Kanjeevaram silk + gold zari textures & PBR materials."""
    W = H = 1024
    yy, xx = np.mgrid[0:H, 0:W]
    u = xx / float(W)
    v = yy / float(H)  # 0 at bottom border, 1 at top

    # --- Silk micro-weave & subtle tonal shimmer ---
    rng = np.random.default_rng(42)
    warp_noise = rng.normal(0.0, 0.018, size=(1, W)).astype(np.float32)
    weft_noise = rng.normal(0.0, 0.018, size=(H, 1)).astype(np.float32)
    silk_tex = 1.0 + warp_noise + weft_noise + 0.014 * np.sin(u * 2.0 * np.pi * 88) * np.sin(v * 2.0 * np.pi * 88)

    base_col = PLUM_SILK_SRGB[None, None, :] * silk_tex[..., None]
    rough = np.full((H, W), 0.48, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    height = 0.5 + 0.05 * (warp_noise + weft_noise)

    # --- Scattered tiny woven gold BUTTI motifs (v in [0.24, 0.88]) ---
    row_idx = np.floor(v * 15.0).astype(np.int32)
    bu = ((u * 15.0) + 0.5 * (row_idx % 2)) % 1.0
    bv = (v * 15.0) % 1.0
    du = np.abs(bu - 0.5)
    dv = np.abs(bv - 0.5)
    in_body = (v > 0.24) & (v < 0.88)
    diamond = (du + dv < 0.072) & in_body
    center_dot = (du * du + dv * dv < 0.0014) & in_body
    petals = ((np.abs(du - 0.038) + dv < 0.028) | (du + np.abs(dv - 0.038) < 0.028)) & in_body
    butti_mask = (diamond & (du + dv > 0.034)) | center_dot | petals
    butti_f = butti_mask.astype(np.float32)

    # --- Wide Antique Gold-Copper Zari Border (v in [0.0, 0.22]) + Slim Upper Pallu Border (v in [0.91, 1.0]) ---
    zari_m = np.zeros((H, W), dtype=np.float32)
    zari_col = np.broadcast_to(ZARI_GOLD_SRGB[None, None, :], (H, W, 3)).copy()

    zari_m[(v < 0.175)] = 0.94
    pin1 = (v >= 0.024) & (v < 0.032)
    pin2 = (v >= 0.038) & (v < 0.046)
    pin3 = (v >= 0.146) & (v < 0.154)
    zari_m[pin1 | pin2 | pin3] = 0.10

    brocade_zone = (v >= 0.050) & (v < 0.142)
    mu = (u * 32.0) % 1.0
    mv = (v - 0.050) / 0.092
    d_diag = np.abs(mu - 0.5) + np.abs((mv - 0.5) * 0.9)
    medallion = ((d_diag < 0.42) & (d_diag > 0.26)) | (d_diag < 0.12)
    zari_m[brocade_zone] = np.where(medallion[brocade_zone], 1.0, 0.58)
    zari_col[brocade_zone] = np.where(
        medallion[brocade_zone][..., None],
        ZARI_BRIGHT_SRGB[None, None, :],
        ZARI_COPPER_SRGB[None, None, :],
    )

    tri_u = np.abs(((u * 40.0) % 1.0) - 0.5) * 2.0
    tri_h = 0.175 + 0.045 * (1.0 - tri_u)
    temple = (v >= 0.175) & (v < tri_h)
    zari_m[temple] = 0.95
    zari_col[temple] = ZARI_GOLD_SRGB

    # Slim inner edge gold zari piping for pallu top edge (v in [0.915, 1.0])
    upper_z = v >= 0.915
    zari_m[upper_z] = 0.92
    zari_m[(v >= 0.935) & (v < 0.944)] = 0.12
    zari_col[upper_z] = ZARI_GOLD_SRGB

    zari_thread = 0.92 + 0.08 * np.sin(u * 2.0 * np.pi * 160) * np.cos(v * 2.0 * np.pi * 160)
    zari_col = np.clip(zari_col * zari_thread[..., None], 0.0, 1.0)

    total_zari = np.maximum(zari_m, butti_f * 0.95)
    saree_rgb = base_col * (1.0 - total_zari[..., None]) + zari_col * total_zari[..., None]
    rough = rough * (1.0 - total_zari) + 0.24 * total_zari
    metal = 0.78 * total_zari
    height = np.clip(height + 0.22 * total_zari, 0.0, 1.0)

    # Compute proper tangent-space RGB Normal map from height field!
    gx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    gy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    strength = 1.6
    nx = -gx * strength
    ny = -gy * strength
    nz = np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nmap = np.dstack([
        0.5 + 0.5 * (nx / nlen),
        0.5 + 0.5 * (ny / nlen),
        0.5 + 0.5 * (nz / nlen),
        np.ones((H, W), dtype=np.float32),
    ])

    rgba_saree = np.dstack([np.clip(saree_rgb, 0.0, 1.0), np.ones((H, W), dtype=np.float32)])
    rgba_orm = np.dstack([np.ones((H, W), dtype=np.float32), rough, metal, np.ones((H, W), dtype=np.float32)])

    img_col = make_packed_image("Tex_Kanjeevaram_Color", rgba_saree, "sRGB")
    img_orm = make_packed_image("Tex_Kanjeevaram_ORM", rgba_orm, "Non-Color")
    img_nrm = make_packed_image("Tex_Kanjeevaram_Normal", nmap, "Non-Color")

    mat_saree = bpy.data.materials.new("Mat_Kanjeevaram_Silk")
    mat_saree.use_nodes = True
    nt = mat_saree.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdf, ["Sheen Weight", "Sheen"], 0.0)
    set_node_input(bsdf, ["Specular IOR Level", "Specular"], 0.42)

    tcol = nt.nodes.new("ShaderNodeTexImage")
    tcol.image = img_col
    nt.links.new(tcol.outputs["Color"], bsdf.inputs["Base Color"])

    torm = nt.nodes.new("ShaderNodeTexImage")
    torm.image = img_orm
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(torm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    tnrm = nt.nodes.new("ShaderNodeTexImage")
    tnrm.image = img_nrm
    nm_node = nt.nodes.new("ShaderNodeNormalMap")
    nm_node.inputs["Strength"].default_value = 0.45
    nt.links.new(tnrm.outputs["Color"], nm_node.inputs["Color"])
    nt.links.new(nm_node.outputs["Normal"], bsdf.inputs["Normal"])

    # --- Blouse material (same silk + broader zari sleeve border at v < 0.34) ---
    zari_bl = np.zeros((H, W), dtype=np.float32)
    zari_bl_col = np.broadcast_to(ZARI_GOLD_SRGB[None, None, :], (H, W, 3)).copy()
    zari_bl[v < 0.32] = 0.94
    zari_bl[(v >= 0.03) & (v < 0.045)] = 0.12
    zari_bl[(v >= 0.27) & (v < 0.285)] = 0.12
    bzone = (v >= 0.06) & (v < 0.25)
    mu2 = (u * 28.0) % 1.0
    mv2 = (v - 0.06) / 0.19
    med2 = (np.abs(mu2 - 0.5) + np.abs(mv2 - 0.5) < 0.38) & (np.abs(mu2 - 0.5) + np.abs(mv2 - 0.5) > 0.18)
    zari_bl[bzone] = np.where(med2[bzone], 1.0, 0.58)
    zari_bl_col[bzone] = np.where(med2[bzone][..., None], ZARI_BRIGHT_SRGB[None, None, :], ZARI_COPPER_SRGB[None, None, :])
    tri_h2 = 0.32 + 0.045 * (1.0 - np.abs(((u * 36.0) % 1.0) - 0.5) * 2.0)
    zari_bl[(v >= 0.32) & (v < tri_h2)] = 0.92

    bl_rgb = base_col * (1.0 - zari_bl[..., None]) + zari_bl_col * zari_bl[..., None]
    bl_rgh = 0.48 * (1.0 - zari_bl) + 0.24 * zari_bl
    bl_mtl = 0.78 * zari_bl

    img_bl_col = make_packed_image("Tex_Blouse_Color", np.dstack([np.clip(bl_rgb, 0, 1), np.ones((H, W), np.float32)]), "sRGB")
    img_bl_orm = make_packed_image("Tex_Blouse_ORM", np.dstack([np.ones((H, W), np.float32), bl_rgh, bl_mtl, np.ones((H, W), np.float32)]), "Non-Color")

    mat_blouse = bpy.data.materials.new("Mat_Blouse_Silk")
    mat_blouse.use_nodes = True
    ntb = mat_blouse.node_tree
    bsdfb = next(n for n in ntb.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfb, ["Sheen Weight", "Sheen"], 0.0)
    set_node_input(bsdfb, ["Specular IOR Level", "Specular"], 0.42)
    tbc = ntb.nodes.new("ShaderNodeTexImage")
    tbc.image = img_bl_col
    ntb.links.new(tbc.outputs["Color"], bsdfb.inputs["Base Color"])
    tbo = ntb.nodes.new("ShaderNodeTexImage")
    tbo.image = img_bl_orm
    sepb = ntb.nodes.new("ShaderNodeSeparateColor")
    ntb.links.new(tbo.outputs["Color"], sepb.inputs["Color"])
    ntb.links.new(sepb.outputs["Green"], bsdfb.inputs["Roughness"])
    ntb.links.new(sepb.outputs["Blue"], bsdfb.inputs["Metallic"])

    # --- Host Skin material (for neck/collarbone/arms/feet matching Head_Mesh neck seamlessly) ---
    mat_skin = bpy.data.materials.new("Arm_Skin_Matched_Mat")
    mat_skin.use_nodes = True
    nts = mat_skin.node_tree
    bsdfs = next(n for n in nts.nodes if n.type == "BSDF_PRINCIPLED")
    skin_srgb = neck_srgb if neck_srgb is not None else TARGET_SKIN_SRGB
    lin_skin = srgb_to_linear(skin_srgb)
    set_node_input(bsdfs, ["Base Color"], (float(lin_skin[0]), float(lin_skin[1]), float(lin_skin[2]), 1.0))
    set_node_input(bsdfs, ["Roughness"], 0.48)
    set_node_input(bsdfs, ["Specular IOR Level", "Specular"], 0.34)
    set_node_input(bsdfs, ["Sheen Weight", "Sheen"], 0.0)

    # --- Sleek Jet-Black Hair material with ultra-fine silky directional strands ---
    h_tex_col = np.zeros((512, 512, 4), dtype=np.float32)
    hy, hx = np.mgrid[0:512, 0:512]
    strand_wave = 0.5 + 0.5 * np.sin(hx * (2.0 * np.pi * 240.0 / 512.0) + 1.5 * np.sin(hy * 0.08))
    h_tex_col[:, :, 0] = 0.014 + 0.008 * strand_wave
    h_tex_col[:, :, 1] = 0.010 + 0.007 * strand_wave
    h_tex_col[:, :, 2] = 0.009 + 0.006 * strand_wave
    h_tex_col[:, :, 3] = 1.0
    img_hair = make_packed_image("Tex_Hair_Strands", h_tex_col, "sRGB")

    # Normal map from ultra-fine longitudinal hair strands
    hgx = np.roll(strand_wave, -1, axis=1) - np.roll(strand_wave, 1, axis=1)
    hnx = -hgx * 0.55
    hny = np.zeros_like(hnx)
    hnz = np.ones_like(hnx)
    hlen = np.sqrt(hnx * hnx + hnz * hnz) + 1e-6
    h_nrm = np.dstack([0.5 + 0.5 * (hnx / hlen), 0.5 + 0.5 * hny, 0.5 + 0.5 * (hnz / hlen), np.ones_like(hnx)])
    img_hair_nrm = make_packed_image("Tex_Hair_Normal", h_nrm, "Non-Color")

    mat_hair = bpy.data.materials.new("Mat_Hair_JetBlack")
    mat_hair.use_nodes = True
    nth = mat_hair.node_tree
    bsdfh = next(n for n in nth.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfh, ["Roughness"], 0.42)
    set_node_input(bsdfh, ["Specular IOR Level", "Specular"], 0.28)
    set_node_input(bsdfh, ["Anisotropic"], 0.42)
    set_node_input(bsdfh, ["Sheen Weight", "Sheen"], 0.0)
    thc = nth.nodes.new("ShaderNodeTexImage")
    thc.image = img_hair
    nth.links.new(thc.outputs["Color"], bsdfh.inputs["Base Color"])
    thn = nth.nodes.new("ShaderNodeTexImage")
    thn.image = img_hair_nrm
    hnm = nth.nodes.new("ShaderNodeNormalMap")
    hnm.inputs["Strength"].default_value = 0.16
    nth.links.new(thn.outputs["Color"], hnm.inputs["Color"])
    nth.links.new(hnm.outputs["Normal"], bsdfh.inputs["Normal"])

    # --- Creamy-White Jasmine Petal & Subtle Olive Calyx materials ---
    mat_jas = bpy.data.materials.new("Mat_Jasmine_Petal")
    mat_jas.use_nodes = True
    bsdfj = next(n for n in mat_jas.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfj, ["Base Color"], (0.93, 0.89, 0.77, 1.0))
    set_node_input(bsdfj, ["Roughness"], 0.56)
    set_node_input(bsdfj, ["Specular IOR Level", "Specular"], 0.22)
    set_node_input(bsdfj, ["Sheen Weight", "Sheen"], 0.0)

    mat_calyx = bpy.data.materials.new("Mat_Jasmine_Calyx")
    mat_calyx.use_nodes = True
    bsdfc = next(n for n in mat_calyx.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfc, ["Base Color"], (0.08, 0.14, 0.04, 1.0))
    set_node_input(bsdfc, ["Roughness"], 0.65)
    set_node_input(bsdfc, ["Sheen Weight", "Sheen"], 0.0)

    # --- Ornate 24k Temple Gold material ---
    mat_gold = bpy.data.materials.new("Mat_Temple_Gold")
    mat_gold.use_nodes = True
    bsdfg = next(n for n in mat_gold.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfg, ["Base Color"], (0.86, 0.60, 0.16, 1.0))
    set_node_input(bsdfg, ["Metallic"], 0.94)
    set_node_input(bsdfg, ["Roughness"], 0.24)

    return {
        "saree": mat_saree,
        "blouse": mat_blouse,
        "skin": mat_skin,
        "hair": mat_hair,
        "jasmine": mat_jas,
        "calyx": mat_calyx,
        "gold": mat_gold,
    }


# ---------------------------------------------------------------------------
# 3. ANATOMICAL SKIN EXTENSIONS (NECK/CHEST, ARMS, FEET)
# ---------------------------------------------------------------------------
def build_loft_tube(bm, rings, closed_loop=True, cap_start=False, cap_end=False, uv_v_range=(0.0, 1.0)):
    """Loft a list of vertex coordinate rings [(x,y,z), ...] into BMesh faces with clean UVs."""
    uv_layer = bm.loops.layers.uv.verify()
    v_rings = []
    n_seg = len(rings[0])
    for ring in rings:
        v_rings.append([bm.verts.new(p) for p in ring])
    n_r = len(v_rings)
    for ri in range(n_r - 1):
        v0_val = uv_v_range[0] + (uv_v_range[1] - uv_v_range[0]) * (ri / max(1, n_r - 1))
        v1_val = uv_v_range[0] + (uv_v_range[1] - uv_v_range[0]) * ((ri + 1) / max(1, n_r - 1))
        cnt = n_seg if closed_loop else n_seg - 1
        for si in range(cnt):
            snext = (si + 1) % n_seg
            a = v_rings[ri][si]
            b = v_rings[ri][snext]
            c = v_rings[ri + 1][snext]
            d = v_rings[ri + 1][si]
            f = bm.faces.new((a, b, c, d))
            u0 = si / float(n_seg)
            u1 = (si + 1) / float(n_seg)
            f.loops[0][uv_layer].uv = (u0, v0_val)
            f.loops[1][uv_layer].uv = (u1, v0_val)
            f.loops[2][uv_layer].uv = (u1, v1_val)
            f.loops[3][uv_layer].uv = (u0, v1_val)
    if cap_start and len(v_rings[0]) >= 3:
        bm.faces.new(list(reversed(v_rings[0])))
    if cap_end and len(v_rings[-1]) >= 3:
        bm.faces.new(v_rings[-1])
    return v_rings


def build_skin_extensions(head_obj, body_obj, arm_obj, mats):
    """Build seamless anatomical neck/collarbone/upper chest, arms (meeting Body_Mesh wrists), and bare feet."""
    # Strip any stray chest vertices from Body_Mesh (keep only hands/wrists |x|>=0.22 and lower ankles z<=0.85)
    bm_body = bmesh.new()
    bm_body.from_mesh(body_obj.data)
    stray_body = [v for v in bm_body.verts if v.co.z > 1.40 and abs(v.co.x) < 0.22]
    if stray_body:
        bmesh.ops.delete(bm_body, geom=stray_body, context="VERTS")
        bm_body.to_mesh(body_obj.data)
        body_obj.data.update()
    bm_body.free()

    # A. Smooth continuous anatomical neck + collarbone + upper chest (Z = 1.345 .. 1.630 under chin!)
    # Tuck Head_Mesh neck below z=1.618 smoothly inward AND propagate delta to ALL 73 shape keys.
    if head_obj.data.shape_keys and head_obj.data.shape_keys.key_blocks:
        kblocks = head_obj.data.shape_keys.key_blocks
        for v_idx, v in enumerate(head_obj.data.vertices):
            if v.co.z < 1.588 or (v.co.z < 1.618 and v.co.y > -0.016):
                t_in = float(1.0 - smoothstep(1.570, 1.618, v.co.z))
                cx_n, cy_n = 0.0, 0.048
                shrink = 0.45 * (0.25 + 0.75 * t_in)
                dx = (v.co.x * (1.0 - shrink)) - v.co.x
                dy = (cy_n + (v.co.y - cy_n) * (1.0 - shrink)) - v.co.y
                v.co.x += dx
                v.co.y += dy
                for kb in kblocks:
                    kb.data[v_idx].co.x += dx
                    kb.data[v_idx].co.y += dy
        head_obj.data.update()

    bm = bmesh.new()
    n_seg = 40
    chest_levels = [
        # (z, cx, cy, rx, ry) -> smooth continuous collarbone-to-neck curve (no kinks!)
        (1.345, 0.0, 0.004, 0.135, 0.088),
        (1.400, 0.0, 0.007, 0.137, 0.082),
        (1.445, 0.0, 0.011, 0.132, 0.072),
        (1.475, 0.0, 0.014, 0.114, 0.062),
        (1.498, 0.0, 0.016, 0.088, 0.053),
        (1.518, 0.0, 0.017, 0.065, 0.047),
        (1.542, 0.0, 0.022, 0.052, 0.042),
        (1.572, 0.0, 0.031, 0.048, 0.040),
        (1.602, 0.0, 0.042, 0.045, 0.038),
        (1.628, 0.0, 0.048, 0.036, 0.032),
    ]
    rings = []
    for z, cx, cy, rx, ry in chest_levels:
        ring = []
        for i in range(n_seg):
            ang = 2.0 * math.pi * i / n_seg
            ring.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang), z))
        rings.append(ring)
    build_loft_tube(bm, rings, closed_loop=True)

    def w_chest(co):
        t_neck = float(smoothstep(1.515, 1.565, co.z))
        return {"Spine2": 1.0 - 0.18 * t_neck, "Neck": 0.18 * t_neck}

    skin_chest_obj = create_mesh_obj("Skin_NeckChest", bm, mats["skin"], arm_obj, w_chest)

    # B. Left & Right Arms (from |x|=0.24 inside sleeve out to |x|=0.674 meeting Body_Mesh wrist)
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_arm = bmesh.new()
        arm_levels = [
            # (|x|, cy, cz, ry, rz) -> matches Body_Mesh wrist at |x|=0.671 (y=0.049, z=1.536, ry=0.024, rz=0.018)
            (0.240, 0.050, 1.526, 0.045, 0.043),
            (0.300, 0.051, 1.528, 0.040, 0.038),
            (0.370, 0.052, 1.530, 0.036, 0.034),
            (0.447, 0.054, 1.531, 0.034, 0.031),  # Elbow (ForeArm bone head)
            (0.525, 0.052, 1.532, 0.033, 0.029),
            (0.600, 0.050, 1.534, 0.028, 0.023),
            (0.668, 0.049, 1.536, 0.024, 0.0182), # Meets Body_Mesh wrist ring cleanly!
            (0.676, 0.049, 1.536, 0.022, 0.0168), # Tucked 6mm inside wrist bangle
        ]
        rings = []
        for ax, cy, cz, ry, rz in arm_levels:
            ring = []
            for i in range(24):
                ang = 2.0 * math.pi * i / 24
                ring.append((sgn * ax, cy + ry * math.cos(ang), cz + rz * math.sin(ang)))
            rings.append(ring)
        build_loft_tube(bm_arm, rings, closed_loop=True)

        arm_b = f"{side}Arm"
        fore_b = f"{side}ForeArm"

        def w_arm(co, ab=arm_b, fb=fore_b):
            t_f = float(smoothstep(0.415, 0.478, abs(co.x)))
            return {ab: 1.0 - t_f, fb: t_f}

        create_mesh_obj(f"Skin_{side}Arm", bm_arm, mats["skin"], arm_obj, w_arm)

    # C. Bare South Indian Feet peeking subtly beneath saree hem (Z = 0.002 .. 0.11)
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_ft = bmesh.new()
        cx = sgn * 0.091
        # Cross sections along Y from heel (+0.045) to toes (-0.215)
        foot_slices = [
            # (y, z_bot, z_top, rx)
            (0.042, 0.015, 0.110, 0.028),
            (0.008, 0.004, 0.095, 0.033),
            (-0.045, 0.002, 0.068, 0.036),
            (-0.105, 0.002, 0.045, 0.039),
            (-0.158, 0.002, 0.032, 0.040),
            (-0.195, 0.003, 0.024, 0.035),
            (-0.215, 0.006, 0.016, 0.022),
        ]
        rings = []
        for fy, zb, zt, rx in foot_slices:
            cz = 0.5 * (zb + zt)
            rz = 0.5 * (zt - zb)
            ring = []
            for i in range(18):
                ang = 2.0 * math.pi * i / 18
                # Flatten sole on bottom half
                sz = math.sin(ang)
                if sz < 0:
                    sz = -((-sz) ** 0.55)
                ring.append((cx + rx * math.cos(ang), fy, cz + rz * sz))
            rings.append(ring)
        build_loft_tube(bm_ft, rings, closed_loop=True, cap_start=True, cap_end=True)

        foot_b = f"{side}Foot"
        toe_b = f"{side}ToeBase"

        def w_foot(co, fb=foot_b, tb=toe_b):
            t_toe = float(smoothstep(-0.09, -0.14, co.y))
            return {fb: 1.0 - t_toe, tb: t_toe}

        create_mesh_obj(f"Skin_{side}Foot", bm_ft, mats["skin"], arm_obj, w_foot)
    return skin_chest_obj


# ---------------------------------------------------------------------------
# 4. SLEEK MIDDLE-PARTED HAIR + DUAL CASCADING WHITE JASMINE GARLANDS
# ---------------------------------------------------------------------------
def build_hair_and_jasmine(head_obj, arm_obj, mats):
    """
    1) Sculpt sleek jet-black center-parted South Indian hair conformed over Head_Mesh skull,
       tucked cleanly behind both ears and cascading smoothly down the upper back.
    2) Sculpt TWO plush cascading white Mullaipoo jasmine flower garlands over both shoulders.
    """
    # Build BVHTree of Head_Mesh to hug skull tightly without poke-through
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(head_obj, depsgraph)

    # --- A. Sleek Center-Parted Hair Cap + Back Cascade ---
    bm_h = bmesh.new()
    uv_h = bm_h.loops.layers.uv.verify()

    n_u = 72
    n_v = 28

    verts_grid = []
    for iv in range(n_v):
        tv = iv / float(n_v - 1)
        row = []
        for iu in range(n_u):
            # s in [-1, +1]: 0 = back (+Y), -1 = front-right (-Y), +1 = front-left (-Y)
            s = (iu / float(n_u - 1)) * 2.0 - 1.0
            phi = s * math.pi

            if tv < 0.48:
                # Smooth scalp cap radiating from center parting spine down to arched hairline & behind ears
                t_cap = tv / 0.48
                # Natural arched South Indian hairline (high forehead at center x=0 -> curving over temples -> behind ears)
                # Map phi: 0 = back (+Y), ±pi/2 = sides (±X), ±pi = front (-Y)
                # Center-parting crown point: (0, 0.032, 1.852)
                # At t_cap = 1.0: front center reaches (0, -0.044, 1.805), temples reach (±0.068, -0.025, 1.775),
                # sides tuck behind ears at (±0.078, +0.042, 1.725), back at (0, +0.135, 1.705)
                ang = phi
                frontness = max(0.0, -math.cos(ang))  # 1 at front (-Y), 0 at sides/back
                lat = abs(math.sin(ang))              # 1 at sides (±X), 0 at front/back

                # Target hairline contour at t_cap=1.0
                edge_z = 1.705 + 0.099 * (frontness ** 1.15) + 0.032 * lat * (1.0 - frontness)
                edge_r_lat = 0.090 - 0.016 * frontness
                edge_x = math.sin(ang) * edge_r_lat
                # Tuck behind ears around sides (lat > 0.65 and frontness < 0.35)
                ear_tuck = math.exp(-((abs(ang) - 0.56 * math.pi) / 0.35) ** 2)
                edge_y = 0.035 + math.cos(ang) * (0.098 - 0.018 * frontness) + 0.038 * ear_tuck
                if frontness > 0.32:
                    # Graceful South Indian arch hairline: kisses top of sindoor (1.804) at x=0, sweeps down temples to 1.738
                    arch_z = 1.804 - 0.062 * min(1.15, (edge_x / 0.066) ** 2)
                    edge_z = arch_z
                    edge_y = max(edge_y, -0.048 + 0.018 * lat)

                # Interpolate from center parting spine (x=0, y=0.03+0.05*cos(ang), z=1.852) to edge
                spine_y = 0.030 + 0.045 * math.cos(ang) * (1.0 - 0.4 * frontness)
                spine_z = 1.852 - 0.025 * (frontness ** 2)
                pt = Vector((
                    edge_x * (t_cap ** 0.88),
                    spine_y + (edge_y - spine_y) * (t_cap ** 0.92),
                    spine_z + (edge_z - spine_z) * (t_cap ** 1.35),
                ))

                loc, norm, _, _ = bvh.find_nearest(pt)
                if loc is not None:
                    # Taper thickness cleanly down to 1.2mm at the hairline edge so it blends seamlessly!
                    edge_taper = 1.0 - 0.72 * smoothstep(0.80, 1.0, t_cap) * smoothstep(0.15, 0.85, frontness)
                    thick = (0.0045 + 0.0045 * math.sin(math.pi * t_cap)) * edge_taper
                    part_groove = math.exp(-((loc.x / 0.0042) ** 2)) * (1.0 - smoothstep(0.06, 0.11, loc.y))
                    thick -= 0.0032 * part_groove
                    thick += 0.0009 * math.sin(iu * 1.1) * t_cap
                    p_out = loc + norm * max(0.0010, thick)
                else:
                    p_out = pt
            else:
                # Sleek back hair tucked behind ears & cascading down upper back (Z = 1.72 -> 1.36)
                t_casc = (tv - 0.48) / 0.52
                back_ang = s * 0.54 * math.pi  # 0 = +Y center back, ±0.54pi = tucked behind ears!
                z_val = 1.725 - 0.365 * t_casc
                rx = 0.088 + 0.038 * smoothstep(0.25, 1.0, t_casc)
                cy = 0.044 + 0.025 * smoothstep(0.2, 0.9, t_casc)
                ry = 0.095 + 0.015 * math.sin(math.pi * t_casc)
                px = math.sin(back_ang) * rx
                py = cy + math.cos(back_ang) * ry
                if z_val > 1.63:
                    py = max(py, 0.048 + 0.02 * (1.0 - abs(s)))
                strand = 0.0018 * math.sin(iu * 1.2)
                p_out = Vector((px, py + strand, z_val))

            row.append(bm_h.verts.new(p_out))
        verts_grid.append(row)

    for iv in range(n_v - 1):
        for iu in range(n_u - 1):
            a = verts_grid[iv][iu]
            b = verts_grid[iv][iu + 1]
            c = verts_grid[iv + 1][iu + 1]
            d = verts_grid[iv + 1][iu]
            f = bm_h.faces.new((a, b, c, d))
            u0, u1 = iu / float(n_u - 1), (iu + 1) / float(n_u - 1)
            v0, v1 = iv / float(n_v - 1), (iv + 1) / float(n_v - 1)
            f.loops[0][uv_h].uv = (u0, v0)
            f.loops[1][uv_h].uv = (u1, v0)
            f.loops[2][uv_h].uv = (u1, v1)
            f.loops[3][uv_h].uv = (u0, v1)

    def w_hair(co):
        if co.z >= 1.66:
            return {"Head": 1.0}
        elif co.z >= 1.54:
            t = float(smoothstep(1.54, 1.66, co.z))
            return {"Head": t, "Neck": 1.0 - t}
        else:
            t = float(smoothstep(1.42, 1.54, co.z))
            return {"Neck": t, "Spine2": 1.0 - t}

    create_mesh_obj("Hair_SouthIndian", bm_h, mats["hair"], arm_obj, w_hair)

    # --- B. TWO Thick Cascading Creamy-White Jasmine Strands (Mullaipoo) ---
    rng = random.Random(108)
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_jas = bmesh.new()
        bm_cal = bmesh.new()

        # Positioned cleanly BEHIND the ears & Jhumkas at top (z=1.732, y=+0.068), draping forward onto front shoulders (y=-0.068)
        ctrl = [
            Vector((sgn * 0.086, 0.070, 1.734)),
            Vector((sgn * 0.098, 0.056, 1.678)),
            Vector((sgn * 0.108, 0.025, 1.615)),
            Vector((sgn * 0.116, -0.012, 1.550)),
            Vector((sgn * 0.120, -0.048, 1.490)),
            Vector((sgn * 0.114, -0.072, 1.438)),
        ]

        n_rings = 46
        pts = []
        for i in range(n_rings):
            t = i / float(n_rings - 1) * (len(ctrl) - 1)
            idx = min(len(ctrl) - 2, int(t))
            lt = t - idx
            p0 = ctrl[max(0, idx - 1)]
            p1 = ctrl[idx]
            p2 = ctrl[idx + 1]
            p3 = ctrl[min(len(ctrl) - 1, idx + 2)]
            t2 = lt * lt
            t3 = t2 * lt
            p = 0.5 * (
                (2.0 * p1) +
                (-p0 + p2) * lt +
                (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 +
                (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            pts.append(p)

        # Thin hidden internal floral thread (2.5mm radius so zero green tube shows!)
        stem_rings = []
        for i, p in enumerate(pts):
            tang = (pts[min(n_rings - 1, i + 1)] - pts[max(0, i - 1)]).normalized()
            n1 = tang.cross(Vector((0, -1, 0))).normalized()
            n2 = tang.cross(n1).normalized()
            r_stem = 0.0025
            stem_rings.append([p + n1 * (r_stem * math.cos(2 * math.pi * k / 6)) + n2 * (r_stem * math.sin(2 * math.pi * k / 6)) for k in range(6)])
        build_loft_tube(bm_cal, stem_rings, closed_loop=True, cap_start=True, cap_end=True)

        # Dense plush rounded tear-drop Mullaipoo jasmine buds packing every ring!
        for i, p in enumerate(pts):
            tf = i / float(n_rings - 1)
            tang = (pts[min(n_rings - 1, i + 1)] - pts[max(0, i - 1)]).normalized()
            n1 = tang.cross(Vector((0, -1, 0))).normalized()
            n2 = tang.cross(n1).normalized()

            plush = 0.72 + 0.36 * math.sin(math.pi * (0.12 + 0.78 * tf))
            n_buds = 7 if 0.08 < tf < 0.94 else 5
            phase = (i % 2) * (math.pi / n_buds) + (i * 0.35)

            for bi in range(n_buds):
                ang = phase + (2.0 * math.pi * bi / n_buds) + rng.uniform(-0.18, 0.18)
                radial = (n1 * math.cos(ang) + n2 * math.sin(ang)).normalized()
                bud_base = p + radial * (0.004 * plush)
                bud_dir = (radial * 0.82 + tang * 0.42 + Vector((0, -0.10, 0))).normalized()
                b_side1 = bud_dir.cross(tang if abs(bud_dir.dot(tang)) < 0.9 else Vector((1, 0, 0))).normalized()
                b_side2 = bud_dir.cross(b_side1).normalized()

                # Tiny subtle green calyx cup tucked deep at stem
                c_tip = bud_base + bud_dir * (0.0028 * plush)
                c_r = 0.0020 * plush
                c_v = [bm_cal.verts.new(bud_base + b_side1 * (c_r * math.cos(a)) + b_side2 * (c_r * math.sin(a)))
                       for a in (0.0, 2.094, 4.188)]
                cv_top = bm_cal.verts.new(c_tip)
                for k in range(3):
                    bm_cal.faces.new((c_v[k], c_v[(k + 1) % 3], cv_top))

                # Plump rounded 5-sided jasmine bud bulb (smooth soft rounded blossom, no sharp spikes!)
                bud_len = rng.uniform(0.013, 0.017) * plush
                bud_rad = rng.uniform(0.0062, 0.0078) * plush
                # Loft 3 rings: base -> plump belly -> soft rounded petal tip
                ring0 = [bm_jas.verts.new(c_tip + b_side1 * (bud_rad * 0.45 * math.cos(2 * math.pi * k / 5)) +
                                           b_side2 * (bud_rad * 0.45 * math.sin(2 * math.pi * k / 5))) for k in range(5)]
                ring1 = [bm_jas.verts.new(c_tip + bud_dir * (bud_len * 0.48) +
                                           b_side1 * (bud_rad * 1.00 * math.cos(2 * math.pi * k / 5)) +
                                           b_side2 * (bud_rad * 1.00 * math.sin(2 * math.pi * k / 5))) for k in range(5)]
                ring2 = [bm_jas.verts.new(c_tip + bud_dir * (bud_len * 0.86) +
                                           b_side1 * (bud_rad * 0.55 * math.cos(2 * math.pi * k / 5)) +
                                           b_side2 * (bud_rad * 0.55 * math.sin(2 * math.pi * k / 5))) for k in range(5)]
                v_tip = bm_jas.verts.new(c_tip + bud_dir * bud_len)
                for k in range(5):
                    kn = (k + 1) % 5
                    bm_jas.faces.new((ring0[k], ring0[kn], ring1[kn], ring1[k]))
                    bm_jas.faces.new((ring1[k], ring1[kn], ring2[kn], ring2[k]))
                    bm_jas.faces.new((ring2[k], ring2[kn], v_tip))

        def w_garland(co):
            if co.z >= 1.66:
                return {"Head": 1.0}
            elif co.z >= 1.56:
                t = float(smoothstep(1.56, 1.66, co.z))
                return {"Head": t, "Neck": 1.0 - t}
            else:
                t = float(smoothstep(1.46, 1.56, co.z))
                return {"Neck": t, "Spine2": 1.0 - t}

        create_mesh_obj(f"Jasmine_Garland_{side}", bm_jas, mats["jasmine"], arm_obj, w_garland)
        create_mesh_obj(f"Jasmine_Calyx_{side}", bm_cal, mats["calyx"], arm_obj, w_garland)


# ---------------------------------------------------------------------------
# 5. ORNATE TEMPLE JEWELRY (JHUMKAS, DOUBLE-STRAND HARA, WRIST KADAS)
# ---------------------------------------------------------------------------
def add_uv_sphere(bm, center, radius, segs=10, rings=8):
    mat = Matrix.Translation(center)
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius, matrix=mat)


def build_temple_jewelry(arm_obj, mats, skin_chest_obj=None):
    """Build gold Jhumka bell earrings, surface-snapped double-strand necklace, and embossed wrist bangles."""
    # --- A. Gold Jhumka Bell Earrings (at Left/Right earlobes: ±0.079, 0.0384, 1.680) ---
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_j = bmesh.new()
        ear = Vector((sgn * 0.0815, 0.0335, 1.680))

        # 1) Ornate teardrop/oval stud on earlobe
        add_uv_sphere(bm_j, ear + Vector((sgn * 0.002, -0.002, 0.004)), 0.0055, segs=12, rings=8)
        for k in range(8):
            a = 2.0 * math.pi * k / 8
            add_uv_sphere(bm_j, ear + Vector((sgn * 0.003, -0.002 + 0.0048 * math.cos(a), 0.004 + 0.0062 * math.sin(a))), 0.0017, 6, 5)

        # 2) Flared filigree bell dome (hanging below earlobe Z = 1.674 .. 1.654)
        bell_top = ear + Vector((sgn * 0.003, -0.002, -0.005))
        bell_profile = [
            (0.000, 0.0025),
            (-0.003, 0.0068),
            (-0.007, 0.0098),
            (-0.012, 0.0118),
            (-0.016, 0.0128),
            (-0.0175, 0.0114),
        ]
        rings = []
        for dz, r in bell_profile:
            rings.append([bell_top + Vector((r * math.cos(2 * math.pi * i / 18), r * math.sin(2 * math.pi * i / 18), dz))
                          for i in range(18)])
        build_loft_tube(bm_j, rings, closed_loop=True, cap_start=True, cap_end=True)

        # 3) Granulated gold bead rings & 12 dangling bottom drop pearls/beads
        for dz, r, nb in [(-0.007, 0.0102, 12), (-0.0155, 0.0130, 14)]:
            for k in range(nb):
                a = 2.0 * math.pi * k / nb
                add_uv_sphere(bm_j, bell_top + Vector((r * math.cos(a), r * math.sin(a), dz)), 0.0015, 6, 5)
        for k in range(12):
            a = 2.0 * math.pi * k / 12
            add_uv_sphere(bm_j, bell_top + Vector((0.0124 * math.cos(a), 0.0124 * math.sin(a), -0.0198)), 0.0017, 6, 5)

        create_mesh_obj(f"Jewelry_Jhumka_{side}", bm_j, mats["gold"], arm_obj, lambda co: {"Head": 1.0})

    # --- B. Double-Strand Gold Beaded Necklace (Hara) snapped cleanly onto chest surface ---
    chest_bvh = None
    if skin_chest_obj is not None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
        chest_bvh = BVHTree.FromObject(skin_chest_obj, depsgraph)

    bm_n = bmesh.new()
    for strand_idx, (dip_z, dip_y, n_beads, bead_r) in enumerate([
        (1.452, -0.096, 56, 0.0029),  # Inner shorter strand
        (1.422, -0.106, 66, 0.0031),  # Outer longer strand
    ]):
        for bi in range(n_beads):
            t = bi / float(n_beads - 1)
            s = t * 2.0 - 1.0
            ang = s * 0.68 * math.pi
            front_w = math.cos(0.5 * math.pi * s) ** 1.35
            x = 0.056 * math.sin(ang)
            y = 0.015 - (0.015 - dip_y) * front_w - 0.038 * (1.0 - abs(s))
            z = 1.515 - (1.515 - dip_z) * front_w
            pos = Vector((x, y, z))
            # Snap cleanly onto Skin_NeckChest (+4.0mm proud along outward normal)
            if chest_bvh is not None:
                loc, norm, _, _ = chest_bvh.find_nearest(pos)
                if loc is not None:
                    pos = loc + norm * 0.0040
            add_uv_sphere(bm_n, pos, bead_r, segs=8, rings=6)
            if bi % 3 == 1 and abs(s) < 0.65:
                add_uv_sphere(bm_n, pos + Vector((0, -0.0018, -0.0008)), bead_r * 0.66, segs=6, rings=5)

    for sgn in (-1.0, 1.0):
        s_clasp = 0.44
        front_w = math.cos(0.5 * math.pi * s_clasp) ** 1.35
        cx = sgn * 0.056 * math.sin(s_clasp * 0.68 * math.pi)
        cz = 1.515 - (1.515 - 1.428) * front_w
        cy = 0.015 - (0.015 - (-0.106)) * front_w - 0.038 * (1.0 - s_clasp)
        clasp_p = Vector((cx, cy, cz))
        if chest_bvh is not None:
            loc, norm, _, _ = chest_bvh.find_nearest(clasp_p)
            if loc is not None:
                clasp_p = loc + norm * 0.0042
        add_uv_sphere(bm_n, clasp_p, 0.0044, segs=10, rings=7)

    def w_neck(co):
        t = float(smoothstep(1.48, 1.54, co.z))
        return {"Spine2": 1.0 - 0.45 * t, "Neck": 0.45 * t}

    create_mesh_obj("Jewelry_DoubleNecklace", bm_n, mats["gold"], arm_obj, w_neck)

    # --- C. Embossed Gold Temple Wrist Bangles (Kada) on BOTH wrists ---
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_b = bmesh.new()
        cx = sgn * 0.678
        cy, cz = 0.049, 1.536
        ry, rz = 0.0255, 0.0205
        # Cuff band width 15mm along X
        bangle_profile = [
            (-0.0080, 0.96),
            (-0.0065, 1.06),
            (-0.0025, 1.12),
            (0.0000, 1.16),
            (0.0025, 1.12),
            (0.0065, 1.06),
            (0.0080, 0.96),
        ]
        rings = []
        for dx, sc in bangle_profile:
            rings.append([Vector((cx + dx, cy + ry * sc * math.cos(2 * math.pi * i / 28), cz + rz * sc * math.sin(2 * math.pi * i / 28)))
                          for i in range(28)])
        build_loft_tube(bm_b, rings, closed_loop=True, cap_start=False, cap_end=False)

        # Flanking rows of carved temple gold beads around wrist bangle
        for dx in (-0.0055, 0.0055):
            for i in range(24):
                a = 2.0 * math.pi * i / 24
                add_uv_sphere(bm_b, Vector((cx + dx, cy + ry * 1.13 * math.cos(a), cz + rz * 1.13 * math.sin(a))), 0.0019, 6, 5)
        for i in range(18):
            a = 2.0 * math.pi * i / 18
            add_uv_sphere(bm_b, Vector((cx, cy + ry * 1.19 * math.cos(a), cz + rz * 1.19 * math.sin(a))), 0.0022, 6, 5)

        fb = f"{side}ForeArm"
        create_mesh_obj(f"Jewelry_Bangle_{side}", bm_b, mats["gold"], arm_obj, lambda co, b=fb: {b: 1.0})


# ---------------------------------------------------------------------------
# 6. RICH PLUM-MAGENTA KANJEEVARAM SILK SAREE & SHORT-SLEEVE BLOUSE
# ---------------------------------------------------------------------------
def build_kanjeevaram_saree(arm_obj, mats):
    """
    Build:
      1) Short-sleeve fitted Kanjeevaram blouse with broad gold zari arm cuffs.
      2) Full-length draped Kanjeevaram saree skirt with wide gold zari bottom hem.
      3) 6 crisp front vertical waist pleats.
      4) Diagonal pleated chest & left-shoulder pallu drape with dual zari borders.
    """
    # --- A. Fitted Short-Sleeve Blouse (Torso + V-Neckline + Short Sleeves with Zari Cuffs) ---
    bm_bl = bmesh.new()
    uv_bl = bm_bl.loops.layers.uv.verify()
    # Torso tube from Z=1.21 (tucked inside saree waist) up to Z=1.535 (shoulders)
    torso_levels = [
        # (z, cy, rx, ry, bust_boost)
        (1.210, -0.008, 0.130, 0.104, 0.000),
        (1.260, -0.008, 0.133, 0.106, 0.008),
        (1.320, -0.010, 0.144, 0.114, 0.038),
        (1.370, -0.012, 0.152, 0.122, 0.056),  # Bust fullest level
        (1.425, 0.000, 0.158, 0.115, 0.032),
        (1.475, 0.018, 0.165, 0.098, 0.008),
        (1.525, 0.035, 0.162, 0.075, 0.000),
    ]
    n_seg = 40
    t_rings = []
    for z, cy, rx, ry, bust in torso_levels:
        ring = []
        for i in range(n_seg):
            ang = 2.0 * math.pi * i / n_seg  # 0 = +X, pi/2 = +Y (back), -pi/2 = -Y (front)
            x = rx * math.cos(ang)
            y = cy + ry * math.sin(ang)
            # Anatomical bust contour on front (-Y)
            if math.sin(ang) < 0:
                lobe = math.exp(-((abs(x) - 0.068) / 0.048) ** 2)
                y -= bust * (-math.sin(ang)) * (0.45 + 0.65 * lobe)
            # Scoop V/sweetheart front neckline: lower front edge smoothly down & forward over chest!
            z_eff = z
            if z > 1.41 and math.sin(ang) < -0.10:
                v_cut = math.exp(-((x / 0.078) ** 2)) * (-math.sin(ang))
                drop_t = smoothstep(1.41, 1.525, z)
                z_eff -= 0.125 * v_cut * drop_t
                # Keep V-neck contour cleanly in front of Skin_NeckChest (never dive inside chest!)
                y -= (0.006 + 0.048 * v_cut) * drop_t
            ring.append((x, y, z_eff))
        t_rings.append(ring)
    # Map torso UV V in [0.45, 0.88] so it stays pure plum-magenta silk (zari cuff is V < 0.36)
    build_loft_tube(bm_bl, t_rings, closed_loop=True, uv_v_range=(0.45, 0.88))

    # Short sleeves (Left & Right, |x| = 0.145 .. 0.305) with smooth rounded shoulder cap & broad gold zari cuff!
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        sleeve_levels = [
            # (|x|, cy, cz, ry, rz)
            (0.145, 0.044, 1.516, 0.056, 0.054),
            (0.185, 0.048, 1.525, 0.052, 0.050),
            (0.228, 0.050, 1.529, 0.049, 0.048),
            (0.268, 0.050, 1.530, 0.048, 0.047),
            (0.305, 0.050, 1.530, 0.047, 0.046),
        ]
        s_rings = []
        for ax, cy, cz, ry, rz in sleeve_levels:
            s_rings.append([(sgn * ax, cy + ry * math.cos(2 * math.pi * i / 28), cz + rz * math.sin(2 * math.pi * i / 28))
                            for i in range(28)])
        build_loft_tube(bm_bl, s_rings, closed_loop=True, uv_v_range=(0.82, 0.02))

    def w_blouse(co):
        if abs(co.x) > 0.155:
            side = "Left" if co.x > 0 else "Right"
            t_arm = float(smoothstep(0.155, 0.215, abs(co.x)))
            return {"Spine2": (1.0 - t_arm) * 0.45, f"{side}Shoulder": (1.0 - t_arm) * 0.55, f"{side}Arm": t_arm}
        if co.z >= 1.38:
            t_sp = float(smoothstep(1.38, 1.44, co.z))
            return {"Spine1": 1.0 - t_sp, "Spine2": t_sp}
        else:
            t_sp = float(smoothstep(1.22, 1.36, co.z))
            return {"Spine": 1.0 - t_sp, "Spine1": t_sp}

    create_mesh_obj("Blouse_Kanjeevaram", bm_bl, mats["blouse"], arm_obj, w_blouse)

    # --- B. Saree Skirt (Waist Z=1.22 -> Ankle Hem Z=0.032) with Wide Zari Hem ---
    bm_sk = bmesh.new()
    skirt_levels = [
        # (z, cy, rx, ry)
        (1.225, -0.008, 0.136, 0.108),  # Waist top
        (1.120, -0.008, 0.156, 0.120),
        (1.010, -0.002, 0.186, 0.136),  # Hips fullest
        (0.880, -0.005, 0.182, 0.132),
        (0.700, -0.012, 0.168, 0.122),  # Mid-thigh
        (0.500, -0.015, 0.160, 0.118),  # Knees
        (0.280, -0.018, 0.162, 0.122),  # Calves
        (0.120, -0.020, 0.168, 0.128),  # Zari border top
        (0.032, -0.022, 0.176, 0.134),  # Ankle hem
    ]
    sk_rings = []
    n_sk = 48
    for z, cy, rx, ry in skirt_levels:
        t_low = 1.0 - smoothstep(0.032, 1.10, z)
        ring = []
        for i in range(n_sk):
            ang = 2.0 * math.pi * i / n_sk
            # Gentle organic silk drape folds around lower skirt
            fold = 0.0045 * t_low * math.sin(ang * 9.0 + z * 2.2) + 0.003 * t_low * math.cos(ang * 5.0)
            x = (rx + fold) * math.cos(ang)
            y = cy + (ry + fold) * math.sin(ang)
            ring.append((x, y, z))
        sk_rings.append(ring)
    # UV V = 0.0 at bottom hem (Zari border in V=[0, 0.22]) up to 0.87 at waist (no waist gold band!)
    build_loft_tube(bm_sk, list(reversed(sk_rings)), closed_loop=True, uv_v_range=(0.0, 0.87))

    def w_skirt(co):
        # Smoothly split left/right leg influence below hips so walking stride deforms cleanly!
        side_lr = float(smoothstep(-0.085, 0.085, co.x))  # 0 = Right, 1 = Left
        if co.z >= 1.02:
            t_sp = float(smoothstep(1.02, 1.18, co.z))
            return {"Hips": 1.0 - t_sp, "Spine": t_sp}
        elif co.z >= 0.54:
            t_leg = float(smoothstep(0.98, 0.72, co.z))
            return {
                "Hips": 1.0 - t_leg,
                "LeftUpLeg": t_leg * side_lr,
                "RightUpLeg": t_leg * (1.0 - side_lr),
            }
        else:
            t_knee = float(smoothstep(0.56, 0.36, co.z))
            return {
                "LeftUpLeg": (1.0 - t_knee) * side_lr,
                "RightUpLeg": (1.0 - t_knee) * (1.0 - side_lr),
                "LeftLeg": t_knee * side_lr,
                "RightLeg": t_knee * (1.0 - side_lr),
            }

    create_mesh_obj("Saree_Skirt", bm_sk, mats["saree"], arm_obj, w_skirt)

    # --- C. Front Vertical Waist Pleats (Nivi pleats, Z=1.22 -> 0.036) ---
    bm_pl = bmesh.new()
    pl_levels = [
        (1.220, -0.118, 0.052),
        (1.020, -0.142, 0.068),
        (0.750, -0.138, 0.072),
        (0.450, -0.136, 0.075),
        (0.160, -0.145, 0.080),
        (0.036, -0.152, 0.084),
    ]
    n_fold_pts = 25  # 6 crisp accordion ridges
    pl_rings = []
    for z, fy, half_w in pl_levels:
        t_drop = 1.0 - smoothstep(0.036, 1.22, z)
        ring = []
        for fi in range(n_fold_pts):
            u_f = fi / float(n_fold_pts - 1)  # 0 .. 1
            x = -half_w + 2.0 * half_w * u_f
            # Accordion Z-pleat relief
            ridge = 0.0085 * (0.4 + 0.6 * t_drop) * math.sin(u_f * 6.0 * math.pi)
            # Curve slightly around front belly/skirt cylinder
            y = fy + 0.015 * ((x / half_w) ** 2) - abs(ridge)
            ring.append((x, y, z))
        pl_rings.append(ring)
    build_loft_tube(bm_pl, list(reversed(pl_rings)), closed_loop=False, uv_v_range=(0.0, 0.87))
    # Rescale FrontPleats UV U into [0.40, 0.60] so gold buttis match the exact scale of Saree_Skirt!
    uv_pl = bm_pl.loops.layers.uv.verify()
    for f in bm_pl.faces:
        for l in f.loops:
            l[uv_pl].uv.x = 0.40 + 0.20 * l[uv_pl].uv.x
    create_mesh_obj("Saree_FrontPleats", bm_pl, mats["saree"], arm_obj, w_skirt)

    # --- D. Diagonal Chest & Left-Shoulder Pallu Drape (HOST.png & POSITION.png) ---
    # Sweeps from right hip (x=-0.16, z=1.08) diagonally across torso/chest, over LEFT shoulder (x=+0.11, z=1.545),
    # and cascades down the left back (z=1.52 -> 0.68).
    bm_pal = bmesh.new()
    uv_pal = bm_pal.loops.layers.uv.verify()

    # Define 14 cross-sections along pallu path; each cross-section runs across width s in [0, 1]
    # where s=0 is the prominent OUTER/LOWER zari border edge and s=1 is the INNER/UPPER edge!
    # Wait: in our Kanjeevaram texture, the wide zari border is at V in [0.0, 0.22]!
    # So mapping cross-section width s -> UV V in [0.0, 0.85] puts the wide gleaming gold zari border
    # cleanly along the entire prominent diagonal lower edge across chest, over left shoulder, and down back!
    pallu_stations = [
        # (center_pt_on_edge_s0, center_pt_on_edge_s1)
        # 1. Tucked at right hip/waist
        (Vector((-0.145, -0.085, 1.045)), Vector((-0.155, -0.055, 1.220))),
        (Vector((-0.075, -0.132, 1.115)), Vector((-0.105, -0.110, 1.275))),
        (Vector((-0.005, -0.148, 1.190)), Vector((-0.050, -0.140, 1.330))),
        # 2. Diagonal across bust/chest (wide elegant drape covering left bust while keeping necklace clear!)
        (Vector((0.068, -0.155, 1.280)), Vector((-0.002, -0.152, 1.380))),
        (Vector((0.118, -0.146, 1.375)), Vector((0.038, -0.132, 1.452))),
        # 3. Sweeping up front of left shoulder
        (Vector((0.152, -0.090, 1.472)), Vector((0.072, -0.068, 1.515))),
        # 4. Cresting over LEFT shoulder top
        (Vector((0.154, 0.015, 1.545)), Vector((0.076, 0.025, 1.544))),
        # 5. Descending down upper left back
        (Vector((0.150, 0.098, 1.470)), Vector((0.068, 0.095, 1.475))),
        (Vector((0.142, 0.125, 1.350)), Vector((0.052, 0.120, 1.355))),
        (Vector((0.135, 0.132, 1.180)), Vector((0.035, 0.126, 1.185))),
        (Vector((0.128, 0.136, 0.980)), Vector((0.022, 0.130, 0.985))),
        (Vector((0.122, 0.140, 0.780)), Vector((0.012, 0.135, 0.785))),
    ]

    n_w = 20
    pal_grid = []
    for si, (p_outer, p_inner) in enumerate(pallu_stations):
        row = []
        for wi in range(n_w):
            sw = wi / float(n_w - 1)  # 0 = outer zari border edge, 1 = inner edge
            p = p_outer.lerp(p_inner, sw)
            # Push mid-band gently outward over bust/back curvature + 4 crisp diagonal pallu pleat folds
            mid_curve = math.sin(math.pi * sw)
            pleat = 0.0045 * math.sin(sw * 7.0 * math.pi)
            if p.y < 0.0:  # front chest/torso
                p.y -= 0.018 * mid_curve + abs(pleat)
                # Ensure zero clip into bust at Z~1.37
                if 1.29 < p.z < 1.44 and -0.04 < p.x < 0.12:
                    p.y = min(p.y, -0.168)
            else:  # back cascade
                p.y += 0.014 * mid_curve + abs(pleat)
            row.append(bm_pal.verts.new(p))
        pal_grid.append(row)

    for si in range(len(pallu_stations) - 1):
        u0 = si / float(len(pallu_stations) - 1) * 1.4
        u1 = (si + 1) / float(len(pallu_stations) - 1) * 1.4
        for wi in range(n_w - 1):
            a = pal_grid[si][wi]
            b = pal_grid[si + 1][wi]
            c = pal_grid[si + 1][wi + 1]
            d = pal_grid[si][wi + 1]
            f = bm_pal.faces.new((a, b, c, d))
            # V=0.0 at outer edge (wide gold zari border!) up to V=0.99 at inner edge (slim zari border!)
            v0 = 0.99 * (wi / float(n_w - 1))
            v1 = 0.99 * ((wi + 1) / float(n_w - 1))
            f.loops[0][uv_pal].uv = (u0, v0)
            f.loops[1][uv_pal].uv = (u1, v0)
            f.loops[2][uv_pal].uv = (u1, v1)
            f.loops[3][uv_pal].uv = (u0, v1)

    def w_pallu(co):
        if co.z >= 1.48 and co.x > 0.06:
            t_sh = float(smoothstep(1.48, 1.54, co.z)) * float(smoothstep(0.06, 0.12, co.x))
            return {"Spine2": 1.0 - 0.55 * t_sh, "LeftShoulder": 0.55 * t_sh}
        elif co.z >= 1.38:
            t_sp = float(smoothstep(1.38, 1.44, co.z))
            return {"Spine1": 1.0 - t_sp, "Spine2": t_sp}
        elif co.z >= 1.22:
            t_sp = float(smoothstep(1.22, 1.36, co.z))
            return {"Spine": 1.0 - t_sp, "Spine1": t_sp}
        elif co.z >= 1.02:
            t_sp = float(smoothstep(1.02, 1.18, co.z))
            return {"Hips": 1.0 - t_sp, "Spine": t_sp}
        else:
            # Lower back pallu tail follows Hips/Spine gently
            return {"Hips": 0.85, "Spine": 0.15}

    create_mesh_obj("Saree_Pallu", bm_pal, mats["saree"], arm_obj, w_pallu)


# ---------------------------------------------------------------------------
# 7. EXPORT & SIDE-BY-SIDE EEVEE VERIFICATION RENDER
# ---------------------------------------------------------------------------
def build_saree_host():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    print(f"[Build] Importing base rig from {AVATURN_GLB}")
    bpy.ops.import_scene.gltf(filepath=AVATURN_GLB)

    arm_obj = bpy.data.objects["Armature"]
    head_obj = bpy.data.objects["Head_Mesh"]
    body_obj = bpy.data.objects["Body_Mesh"]
    eye_obj = bpy.data.objects["Eye_Mesh"]

    # Remove unneeded avaturn meshes (Tongue_Mesh, avaturn_hair_*, avaturn_look_0, avaturn_shoes_0, Icosphere)
    remove_names = [
        o.name for o in bpy.data.objects
        if o.name in {"Tongue_Mesh", "Icosphere", "avaturn_look_0", "avaturn_shoes_0"}
        or o.name.startswith("avaturn_hair")
    ]
    for rn in remove_names:
        obj = bpy.data.objects.get(rn)
        if obj:
            bpy.data.objects.remove(obj, do_unlink=True)

    # Ensure clean scene objects & rest pose
    neck_srgb = bake_face_and_skin_textures(head_obj, body_obj, eye_obj)
    mats = build_kanjeevaram_materials(neck_srgb)
    skin_chest_obj = build_skin_extensions(head_obj, body_obj, arm_obj, mats)
    build_hair_and_jasmine(head_obj, arm_obj, mats)
    build_temple_jewelry(arm_obj, mats, skin_chest_obj)
    build_kanjeevaram_saree(arm_obj, mats)

    # Export clean T-pose GLB
    ensure_dir(OUT_GLB)
    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.data.objects:
        if o.type in {"ARMATURE", "MESH"}:
            o.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_skins=True,
        export_morph=True,
        export_morph_normal=True,
    )
    glb_mb = os.path.getsize(OUT_GLB) / (1024.0 * 1024.0)
    print(f"[Export] Saved {OUT_GLB} ({glb_mb:.2f} MB)")

    # Verify exported GLB in memory
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=OUT_GLB)
    v_arm = bpy.data.objects.get("Armature")
    v_head = bpy.data.objects.get("Head_Mesh")
    n_bones = len(v_arm.data.bones) if v_arm else 0
    n_keys = len(v_head.data.shape_keys.key_blocks) if (v_head and v_head.data.shape_keys) else 0
    has_tongue = any(o.name.startswith("Tongue_Mesh") for o in bpy.data.objects)
    print(f"[VerifyGLB] bones={n_bones}, Head_Mesh shape_keys={n_keys}, has_Tongue={has_tongue}")
    print(f"[VerifyGLB] meshes={[o.name for o in bpy.data.objects if o.type == 'MESH']}")

    # Render EEVEE inspection (close-up face portrait + full-body standing pose)
    render_verification_sheet()


def render_verification_sheet():
    """Pose the exported host into natural standing pose and render close-up + full-body EEVEE composite."""
    ensure_dir(VERIFY_PNG)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 32
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Base Contrast"

    # Hide glTF bone-shape Icosphere if present
    for o in bpy.data.objects:
        if o.name.startswith("Icosphere"):
            o.hide_render = True
            o.hide_viewport = True

    # Warm festive lighting matching HOST.png & clean studio fill
    world = bpy.data.worlds.new("VerifyWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.72, 0.68, 0.64, 1.0)
        bg.inputs["Strength"].default_value = 0.75

    def add_light(name, ltype, loc, rot_deg, energy, color=(1, 1, 1), size=1.5):
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        ld.color = color
        if hasattr(ld, "size"):
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        return lo

    add_light("KeyLight", "AREA", (0.85, -1.6, 2.2), (62, 0, 28), 68.0, (1.0, 0.94, 0.88), 1.5)
    add_light("FillLight", "AREA", (-1.1, -1.4, 1.7), (75, 0, -35), 34.0, (0.94, 0.96, 1.0), 1.8)
    add_light("RimLight", "AREA", (-0.4, 1.4, 2.1), (-60, 0, 165), 42.0, (1.0, 0.88, 0.68), 1.3)

    # Pose armature naturally (arms lowered gracefully around bone local X axis = world ±Y)
    arm = bpy.data.objects["Armature"]
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="POSE")
    pose_rots = {
        "LeftShoulder": (0.12, 0.0, 0.0),
        "LeftArm": (1.16, 0.05, 0.14),
        "LeftForeArm": (0.28, 0.0, -0.22),
        "RightShoulder": (0.12, 0.0, 0.0),
        "RightArm": (1.16, -0.05, 0.14),
        "RightForeArm": (0.28, 0.0, 0.22),
        "Head": (0.04, 0.0, 0.0),
    }
    for bname, (rx, ry, rz) in pose_rots.items():
        pb = arm.pose.bones.get(bname)
        if pb:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((rx, ry, rz), "XYZ")
    bpy.ops.object.mode_set(mode="OBJECT")

    # Mild warm smile on Head_Mesh for visual check
    head = bpy.data.objects["Head_Mesh"]
    if head.data.shape_keys:
        for kn, kv in [("mouthSmileLeft", 0.35), ("mouthSmileRight", 0.35), ("cheekSquintLeft", 0.18), ("cheekSquintRight", 0.18)]:
            kb = head.data.shape_keys.key_blocks.get(kn)
            if kb:
                kb.value = kv

    cam_d = bpy.data.cameras.new("VerifyCam")
    cam = bpy.data.objects.new("VerifyCam", cam_d)
    bpy.context.collection.objects.link(cam)
    scene.camera = cam

    scene.render.image_settings.file_format = "PNG"
    scene.render.resolution_x = 768
    scene.render.resolution_y = 1024

    # 1) Front Close-up Portrait (matching FACE.png framing down to necklace & pallu)
    cam_d.lens = 85.0
    cam.location = (0.0, -1.16, 1.642)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.render.filepath = VERIFY_CLOSEUP_TMP
    bpy.ops.render.render(write_still=True)

    # 2) Full-Body Standing Pose (matching POSITION.png framing with full feet visible)
    cam_d.lens = 50.0
    cam.location = (0.0, -3.10, 0.92)
    cam.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    scene.render.filepath = VERIFY_FULL_TMP
    bpy.ops.render.render(write_still=True)

    # Stitch side-by-side into verify_host.png (1536 x 1024)
    im1 = bpy.data.images.load(VERIFY_CLOSEUP_TMP)
    im2 = bpy.data.images.load(VERIFY_FULL_TMP)
    w1, h1 = im1.size
    p1 = np.array(im1.pixels[:], dtype=np.float32).reshape(h1, w1, 4)
    p2 = np.array(im2.pixels[:], dtype=np.float32).reshape(h1, w1, 4)
    comb = np.concatenate([p1, p2], axis=1)
    out_im = bpy.data.images.new("VerifyComposite", width=w1 * 2, height=h1, alpha=True)
    out_im.pixels.foreach_set(comb.ravel())
    out_im.filepath_raw = VERIFY_PNG
    out_im.file_format = "PNG"
    out_im.save()
    print(f"[Render] Saved side-by-side verification render to {VERIFY_PNG}")


if __name__ == "__main__":
    build_saree_host()
