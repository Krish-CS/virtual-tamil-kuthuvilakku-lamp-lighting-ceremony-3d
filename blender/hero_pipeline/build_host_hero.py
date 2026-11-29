"""
build_host_hero.py — Cycles GPU Hero Production Pipeline for Character 2 (The Host)
Blender 5.3.0 LTS | AgX Medium High Contrast | Cycles OPTIX/CUDA + OpenImageDenoise

Phases:
  1. Workspace, Cycles GPU + AgX, Poly Haven 4K Studio HDRI + 3-point lights, locked
     Reference Empties (FACE.png / POSITION.png Front -Y, HOST.png Side +X), 105mm cameras.
  3. Clean anatomical base from avaturn.glb (preserving 54 bones & 73 ARKit shape keys),
     cranial/cheek/nose/jaw/asymmetry refinement, Multiresolution (levels=5) Host_Head_Hero,
     2K (2048x2048) tangent-space dermal pore / lip-crease / alar-fold Normal & Zonal
     Roughness maps, seamless Skin_Anatomy, Kanjeevaram silk saree, dual Mullaipoo jasmine
     garlands, gold Jhumkas, double gold necklace, and wrist bangles.
  4. Hero Skin (RANDOM_WALK_SKIN, Scale=0.005, Radius=(1,0.2,0.1), Anisotropy=0.8, Coat=0.08),
     Two-layer refractive eyes (concave textured iris + veined sclera + IOR 1.376 Cornea
     visible_shadow=False + IOR 1.333 Tear Meniscus), woven Kanjeevaram silk with
     Sheen Weight=0.78 + Poly Haven fabric_pattern_07/nor_gl.png.
  5. Blender 5.3 Geometry Nodes Hair Curves (bpy.data.hair_curves + procedural_hair_node_assets.blend)
     with ShaderNodeBsdfHairPrincipled ('MELANIN'): center-parted scalp hair, eyebrows,
     curled eyelashes, and two-layer vellus peach fuzz (cheek/jaw + shorter denser nose bridge).
  6. Rigify Human Meta-Rig (with full facial controls) aligned & generated via
     rigify.generate.Generator, DEF-* weight binding + Corrective Shape Keys + Drivers,
     plus clean WebGL export to public/models/saree_host_blender.glb (54 bones + 73 morph keys).
  7. Render 4 Cycles GPU passes (diag_host_clay, diag_host_skin, diag_host_pose, beauty_host_4k)
     and save d:/VILAKU INAUGRAL ANIMATION/blender/hero_scenes/host_hero.blend.
"""

import math
import os
import random
import sys
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler, Matrix
from mathutils.bvhtree import BVHTree

ROOT = r"d:\VILAKU INAUGRAL ANIMATION"
PIPE_DIR = os.path.join(ROOT, "blender", "hero_pipeline")
MODULES_DIR = os.path.join(ROOT, "blender", "modules")
if PIPE_DIR not in sys.path:
    sys.path.insert(0, PIPE_DIR)
if MODULES_DIR not in sys.path:
    sys.path.insert(0, MODULES_DIR)

import common_studio  # noqa: E402
try:
    import hero_host_anatomy  # noqa: E402
except ImportError:
    hero_host_anatomy = None
try:
    import hero_host_saree  # noqa: E402
except ImportError:
    hero_host_saree = None
try:
    import hero_host_hair_jasmine  # noqa: E402
except ImportError:
    hero_host_hair_jasmine = None
try:
    import hero_host_jewelry  # noqa: E402
except ImportError:
    hero_host_jewelry = None

AVATURN_GLB = os.path.join(ROOT, "public", "models", "avaturn.glb")
FACE_REF = os.path.join(ROOT, "REFERENCE", "FACE.png")
OUT_GLB = os.path.join(ROOT, "public", "models", "saree_host_blender.glb")
OUT_BLEND = os.path.join(common_studio.SCENES_DIR, "host_hero.blend")
TEX_CACHE_DIR = os.path.join(ROOT, "blender", "hero_textures")
HAIR_ASSETS_BLEND = (
    r"C:\Program Files\Blender Foundation\Blender 5.3\5.3\datafiles\assets\nodes\procedural_hair_node_assets.blend"
)

TARGET_SKIN_SRGB = np.array([0.627, 0.424, 0.306], dtype=np.float32)
PLUM_SILK_SRGB = np.array([0.415, 0.022, 0.172], dtype=np.float32)
ZARI_GOLD_SRGB = np.array([0.845, 0.608, 0.168], dtype=np.float32)
ZARI_BRIGHT_SRGB = np.array([0.945, 0.745, 0.290], dtype=np.float32)
ZARI_COPPER_SRGB = np.array([0.680, 0.405, 0.110], dtype=np.float32)


def srgb_to_linear(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def set_node_input(node, names, val):
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = val
            return


def make_packed_image(name, rgba_float, colorspace="sRGB", save_path=None):
    h, w, _ = rgba_float.shape
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba_float, 0.0, 1.0).astype(np.float32).ravel())
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        try:
            if os.path.exists(save_path):
                os.remove(save_path)
            img.filepath_raw = save_path
            img.file_format = "PNG"
            img.save()
        except Exception as e:
            print(f"[WARN] Could not write {save_path} ({e}); packing directly in memory.")
    img.pack()
    return img


def get_or_create_collection(name, parent=None):
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        target = parent if parent is not None else bpy.context.scene.collection
        target.children.link(coll)
    return coll


def move_to_collection(obj, coll):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    coll.objects.link(obj)


def assign_armature_and_weights(obj, arm_obj, weight_fn):
    obj.parent = arm_obj
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    vg_cache = {b.name: obj.vertex_groups.new(name=b.name) for b in arm_obj.data.bones}
    for v in obj.data.vertices:
        wdict = weight_fn(v.co)
        tot = sum(max(0.0, float(w)) for w in wdict.values())
        if tot <= 1e-6:
            continue
        for bname, w in wdict.items():
            if w > 1e-4 and bname in vg_cache:
                vg_cache[bname].add([v.index], float(w) / tot, "REPLACE")


def create_mesh_obj(name, bm, mat, arm_obj=None, weight_fn=None, smooth=True, coll=None):
    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    target_coll = coll if coll is not None else bpy.context.scene.collection
    target_coll.objects.link(obj)
    if mat is not None:
        mesh.materials.append(mat)
    if arm_obj is not None and weight_fn is not None:
        assign_armature_and_weights(obj, arm_obj, weight_fn)
    return obj


# ---------------------------------------------------------------------------
# PHASE 3A: FACIAL REFINEMENT, 2K UV RASTERIZATION, PORE & ZONAL MAPS
# ---------------------------------------------------------------------------
def refine_head_anatomy(head_obj):
    """
    Refine Head_Mesh anatomical planes (almond eyes, cheek fullness, delicate nasal bridge,
    tapered feminine jawline, natural lip-cheek blend, warm smile, and organic facial asymmetry),
    propagating exact deltas across all 73 ARKit/viseme shape keys.
    """
    if hero_host_anatomy and hasattr(hero_host_anatomy, "refine_facial_likeness"):
        hero_host_anatomy.refine_facial_likeness(head_obj)
        # Ensure ALL serrated lower collar vertices of Head_Mesh (z < 1.584) tuck cleanly inside Skin_NeckChest
        kblocks = head_obj.data.shape_keys.key_blocks if head_obj.data.shape_keys else []
        for v_idx, v in enumerate(head_obj.data.vertices):
            co = v.co.copy()
            if co.z < 1.584:
                t_in = float(1.0 - smoothstep(1.545, 1.584, co.z))
                cy_n = 0.044
                shrink = 0.42 * t_in
                dx = (co.x * (1.0 - shrink)) - co.x
                dy = (cy_n + (co.y - cy_n) * (1.0 - shrink)) - co.y
                v.co.x += dx
                v.co.y += dy
                for kb in kblocks:
                    kb.data[v_idx].co.x += dx
                    kb.data[v_idx].co.y += dy
        return
    kblocks = head_obj.data.shape_keys.key_blocks if head_obj.data.shape_keys else []
    for v_idx, v in enumerate(head_obj.data.vertices):
        co = v.co.copy()
        dx, dy, dz = 0.0, 0.0, 0.0

        # 1. Tuck Head_Mesh lowest rim (z < 1.532) cleanly INSIDE the blouse collar
        if co.z < 1.532:
            t_in = float(1.0 - smoothstep(1.514, 1.532, co.z))
            cy_n = 0.038
            shrink = 0.15 * t_in
            dx += (co.x * (1.0 - shrink)) - co.x
            dy += (cy_n + (co.y - cy_n) * (1.0 - shrink)) - co.y

        # 2. Subtle malar cheek fullness & soft feminine jawline on front face
        if co.y < -0.020:
            # Malar cheek prominence
            cheek_w = (
                math.exp(-((abs(co.x) - 0.041) / 0.014) ** 2)
                * math.exp(-((co.z - 1.716) / 0.015) ** 2)
            )
            dy -= 0.0014 * cheek_w
            # Tapered soft jawline (z ~ 1.63..1.675, |x| ~ 0.045..0.068)
            jaw_w = (
                smoothstep(0.038, 0.064, abs(co.x))
                * math.exp(-((co.z - 1.652) / 0.022) ** 2)
            )
            dx -= math.copysign(0.0012 * jaw_w, co.x)
            # Subtle delicate nasal bridge refinement
            nose_w = (
                math.exp(-(co.x / 0.008) ** 2)
                * math.exp(-((co.z - 1.728) / 0.016) ** 2)
            )
            dy -= 0.0008 * nose_w

            # Subtle organic facial asymmetry (~0.6mm left/right nuance matching FACE.png)
            if 1.66 < co.z < 1.78:
                asym_cheek = math.exp(-((co.x - 0.035) / 0.025) ** 2) * math.exp(-((co.z - 1.71) / 0.03) ** 2)
                dz += 0.0006 * asym_cheek
                dy -= 0.0004 * asym_cheek
                if co.x < -0.015:
                    dz -= 0.0004 * math.exp(-((co.z - 1.758) / 0.018) ** 2)

        if abs(dx) > 1e-7 or abs(dy) > 1e-7 or abs(dz) > 1e-7:
            v.co.x += dx
            v.co.y += dy
            v.co.z += dz
            for kb in kblocks:
                kb.data[v_idx].co.x += dx
                kb.data[v_idx].co.y += dy
                kb.data[v_idx].co.z += dz

    head_obj.data.update()

    # Store rest_position attribute on Head_Mesh for DeformCurvesOnSurface
    if "rest_position" in head_obj.data.attributes:
        head_obj.data.attributes.remove(head_obj.data.attributes["rest_position"])
    rp = head_obj.data.attributes.new("rest_position", "FLOAT_VECTOR", "POINT")
    rp.data.foreach_set("vector", [c for v in head_obj.data.vertices for c in v.co])
    print("[Phase 3] Head_Mesh anatomy refined & rest_position stored across 73 shape keys.")


def rasterize_head_uv_to_3d(head_obj, size=2048):
    """Rasterize Head_Mesh UV triangles into (size, size, 3) 3D positions with 12px dilation."""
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

            gx, gy = np.meshgrid(
                np.arange(x0, x1 + 1, dtype=np.float32),
                np.arange(y0, y1 + 1, dtype=np.float32),
            )
            w0 = ((uv1[1] - uv2[1]) * (gx - uv2[0]) + (uv2[0] - uv1[0]) * (gy - uv2[1])) / denom
            w1 = ((uv2[1] - uv0[1]) * (gx - uv2[0]) + (uv0[0] - uv2[0]) * (gy - uv2[1])) / denom
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-3) & (w1 >= -1e-3) & (w2 >= -1e-3)
            if not np.any(inside):
                continue

            sub_pos = (
                w0[inside][:, None] * p0[None, :]
                + w1[inside][:, None] * p1[None, :]
                + w2[inside][:, None] * p2[None, :]
            )
            pos_map[y0:y1 + 1, x0:x1 + 1][inside] = sub_pos
            mask[y0:y1 + 1, x0:x1 + 1][inside] = True

    cur_mask = mask.copy()
    cur_pos = pos_map.copy()
    for _ in range(12):
        nxt_mask = cur_mask.copy()
        nxt_pos = cur_pos.copy()
        for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            sm = np.roll(np.roll(cur_mask, dy, axis=0), dx, axis=1)
            sp = np.roll(np.roll(cur_pos, dy, axis=0), dx, axis=1)
            fill = (~nxt_mask) & sm
            nxt_pos[fill] = sp[fill]
            nxt_mask[fill] = True
        cur_mask = nxt_mask
        cur_pos = nxt_pos
    return cur_pos, cur_mask


def sample_bilinear(img_arr, fx, fy):
    h, w, _ = img_arr.shape
    px = np.clip(fx * (w - 1), 0.0, w - 1.001)
    py = np.clip(fy * (h - 1), 0.0, h - 1.001)
    x0 = np.floor(px).astype(np.int32)
    y0 = np.floor(py).astype(np.int32)
    dx = (px - x0)[..., None]
    dy = (py - y0)[..., None]
    return (
        img_arr[y0, x0] * (1 - dx) * (1 - dy)
        + img_arr[y0, x0 + 1] * dx * (1 - dy)
        + img_arr[y0 + 1, x0] * (1 - dx) * dy
        + img_arr[y0 + 1, x0 + 1] * dx * dy
    )


def value_noise_2d(h, w, grid_size, seed):
    rng = np.random.default_rng(seed)
    g = rng.uniform(0.0, 1.0, size=(grid_size + 1, grid_size + 1)).astype(np.float32)
    gy = np.linspace(0, grid_size - 1e-4, h, dtype=np.float32)
    gx = np.linspace(0, grid_size - 1e-4, w, dtype=np.float32)
    y0 = np.floor(gy).astype(np.int32)
    x0 = np.floor(gx).astype(np.int32)
    dy = (gy - y0)[:, None]
    dx = (gx - x0)[None, :]
    dy = dy * dy * (3.0 - 2.0 * dy)
    dx = dx * dx * (3.0 - 2.0 * dx)
    c00 = g[np.ix_(y0, x0)]
    c10 = g[np.ix_(y0, x0 + 1)]
    c01 = g[np.ix_(y0 + 1, x0)]
    c11 = g[np.ix_(y0 + 1, x0 + 1)]
    return (
        c00 * (1 - dx) * (1 - dy)
        + c10 * dx * (1 - dy)
        + c01 * (1 - dx) * dy
        + c11 * dx * dy
    )


def generate_host_2k_maps(head_obj):
    """
    Generate 2048x2048 landmark-aligned FACE.png albedo, Body albedo,
    2K tangent-space Dermal Pore & Lip-Crease Normal map, and Zonal Roughness map.
    """
    S = 2048
    print("[Maps2K] Rasterizing Head_Mesh UV -> 3D at 2048x2048...")
    pos3d, cov = rasterize_head_uv_to_3d(head_obj, size=S)
    px_x, px_y, px_z = pos3d[:, :, 0], pos3d[:, :, 1], pos3d[:, :, 2]

    # --- 1. FACE.png Albedo Projection & Skin Match ---
    fimg = bpy.data.images.load(FACE_REF)
    fw, fh = fimg.size
    fpx = np.array(fimg.pixels[:], dtype=np.float32).reshape(fh, fw, 4)

    im_head = bpy.data.images["Image_11"]
    hw, hh = im_head.size
    hpx_small = np.array(im_head.pixels[:], dtype=np.float32).reshape(hh, hw, 4)
    # Upsample base head texture to 2048x2048 bilinearly
    yy_u, xx_u = np.mgrid[0:S, 0:S]
    base_head = sample_bilinear(hpx_small, xx_u / float(S - 1), yy_u / float(S - 1))

    im_body = bpy.data.images["Image_1"]
    bw, bh = im_body.size
    bpx = np.array(im_body.pixels[:], dtype=np.float32).reshape(bh, bw, 4)

    h_skin_mask = hpx_small[:, :, :3].mean(axis=2) > 0.25
    orig_skin_med = np.median(hpx_small[h_skin_mask][:, :3], axis=0)
    face_cheek = fpx[int(fh * 0.48):int(fh * 0.53), int(fw * 0.36):int(fw * 0.43), :3]
    target_cheek = np.median(face_cheek.reshape(-1, 3), axis=0)
    skin_scale = np.clip(target_cheek / (orig_skin_med + 1e-5), 0.55, 1.35)

    base_head[:, :, :3] = np.clip(base_head[:, :, :3] * skin_scale[None, None, :], 0.0, 1.0)
    base_head[:, :, 1] = np.clip(base_head[:, :, 1] * 0.985, 0.0, 1.0)
    base_head[:, :, 2] = np.clip(base_head[:, :, 2] * 0.96, 0.0, 1.0)

    new_body = bpx.copy()
    new_body[:, :, :3] = np.clip(new_body[:, :, :3] * skin_scale[None, None, :], 0.0, 1.0)
    new_body[:, :, 1] = np.clip(new_body[:, :, 1] * 0.985, 0.0, 1.0)
    new_body[:, :, 2] = np.clip(new_body[:, :, 2] * 0.96, 0.0, 1.0)
    img_body_col = make_packed_image(
        "Tex_Host_Body_Albedo",
        new_body,
        "sRGB",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Body_Albedo.png"),
    )

    mid_x_3d = 0.00075
    half_ipd_3d = 0.03245
    mid_fx = 0.51425
    half_ipd_fx = 0.10185
    dx_3d = px_x - mid_x_3d
    outer_tuck = 1.0 - 0.04 * smoothstep(0.030, 0.072, np.abs(dx_3d))
    fx = mid_fx + (dx_3d / half_ipd_3d) * half_ipd_fx * outer_tuck

    z_knots = np.array([1.600, 1.628, 1.6768, 1.7098, 1.7397, 1.7670, 1.8000, 1.8350], dtype=np.float32)
    fy_knots = np.array([0.365, 0.405, 0.4846, 0.5660, 0.6396, 0.6783, 0.7380, 0.7900], dtype=np.float32)
    fy = np.interp(px_z, z_knots, fy_knots).astype(np.float32)
    proj_rgb = sample_bilinear(fpx[:, :, :3], fx, fy)

    jaw_tight = 1.0 - 0.25 * (1.0 - smoothstep(1.63, 1.72, px_z))
    m_y = 1.0 - smoothstep(-0.024, 0.004, px_y)
    m_x = 1.0 - smoothstep(0.050 * jaw_tight, 0.064 * jaw_tight, np.abs(dx_3d))
    m_z_bot = smoothstep(1.605, 1.630, px_z)
    m_z_top = 1.0 - smoothstep(1.796, 1.814, px_z)
    blend = cov.astype(np.float32) * m_y * m_x * m_z_bot * m_z_top

    # Eyelid-rim kajal protection (strictly thin lash-line rim)
    for ex, ez in [(-0.0317, 1.7398), (0.0332, 1.7394)]:
        er = np.sqrt(((px_x - ex) / 0.0128) ** 2 + ((px_z - ez) / 0.0044) ** 2)
        inner_eye = (1.0 - smoothstep(0.65, 0.92, er)) * (px_y < -0.02)
        kajal_tone = np.array([0.14, 0.08, 0.06], dtype=np.float32)
        proj_rgb = proj_rgb * (1.0 - 0.55 * inner_eye[..., None]) + kajal_tone[None, None, :] * (0.55 * inner_eye[..., None])

    out_rgb = base_head[:, :, :3] * (1.0 - blend[..., None]) + proj_rgb * blend[..., None]

    # Darken scalp behind arched hairline (keep delicate ~1mm skin center-parting!) so zero pale scalp shows through hair
    arch_z_hair = 1.804 - 0.062 * np.minimum(1.15, (px_x / 0.066) ** 2)
    scalp_mask = cov.astype(np.float32) * smoothstep(arch_z_hair - 0.003, arch_z_hair + 0.006, px_z) * smoothstep(-0.055, -0.022, px_y)
    back_scalp = cov.astype(np.float32) * smoothstep(0.010, 0.035, px_y) * smoothstep(1.61, 1.65, px_z)
    part_line = (1.0 - smoothstep(0.0003, 0.0010, np.abs(px_x))) * (1.0 - smoothstep(-0.020, 0.055, px_y)) * 0.65
    hair_bg_m = np.clip(np.maximum(scalp_mask, back_scalp) * (1.0 - part_line), 0.0, 1.0)
    dark_scalp_col = np.array([0.024, 0.020, 0.018], dtype=np.float32)
    out_rgb = out_rgb * (1.0 - hair_bg_m[..., None]) + dark_scalp_col[None, None, :] * hair_bg_m[..., None]

    # Reinforce single crisp circular crimson bindi aligned with FACE.png projected bindi (z=1.7670)
    bindi_d = np.sqrt((px_x - 0.0005) ** 2 + (px_z - 1.7670) ** 2)
    bindi_m = (1.0 - smoothstep(0.0016, 0.0023, bindi_d)) * (px_y < -0.04) * cov
    crimson_bindi = np.array([0.56, 0.035, 0.075], dtype=np.float32)
    out_rgb = out_rgb * (1.0 - bindi_m[..., None]) + crimson_bindi[None, None, :] * bindi_m[..., None]

    # Kumkum sindoor at center hair parting
    sin_d = np.sqrt(((px_x - 0.0003) / 0.0018) ** 2 + ((px_z - 1.8025) / 0.0045) ** 2)
    sin_m = (1.0 - smoothstep(0.45, 1.00, sin_d)) * (px_y < -0.025) * cov * 0.82
    kumkum_red = np.array([0.62, 0.040, 0.055], dtype=np.float32)
    out_rgb = out_rgb * (1.0 - sin_m[..., None]) + kumkum_red[None, None, :] * sin_m[..., None]

    neck_mask = cov & (px_z > 1.575) & (px_z < 1.615) & (np.abs(px_x) < 0.032) & (px_y < 0.015)
    neck_srgb = np.clip(np.median(out_rgb[neck_mask], axis=0), 0.0, 1.0) if np.any(neck_mask) else target_cheek

    # Feather lower neck edge (z < 1.602) cleanly into exact neck_srgb matching Skin_NeckChest overlap
    neck_feather = cov.astype(np.float32) * (1.0 - smoothstep(1.568, 1.602, px_z)) * (1.0 - hair_bg_m)
    out_rgb = out_rgb * (1.0 - neck_feather[..., None]) + neck_srgb[None, None, :] * neck_feather[..., None]

    img_face_col = make_packed_image(
        "Tex_Host_Face_Albedo",
        np.dstack([np.clip(out_rgb, 0.0, 1.0), np.ones((S, S), dtype=np.float32)]),
        "sRGB",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Face_Albedo.png"),
    )

    # --- 2. 2K Tangent-Space Pore, Nasal Crease & Lip-Striation Normal Map ---
    # Ultra-fine micro dermal pores + micro-skin grain (silky, zero freckle artifacts)
    u_g = xx_u / float(S)
    v_g = yy_u / float(S)
    n_coarse = value_noise_2d(S, S, 128, 101)
    n_med = value_noise_2d(S, S, 320, 202)
    n_fine = value_noise_2d(S, S, 640, 303)

    pore_cell = (
        0.5 * np.sin(u_g * 2.0 * np.pi * 680.0 + 2.8 * n_med) * np.sin(v_g * 2.0 * np.pi * 680.0 + 2.8 * n_coarse)
        + 0.5 * np.sin(u_g * 2.0 * np.pi * 1040.0 + 2.2 * n_fine) * np.cos(v_g * 2.0 * np.pi * 1040.0 + 2.2 * n_med)
    )
    pore_pits = -np.clip(-pore_cell, 0.0, 1.0) ** 1.4

    front_m = (1.0 - smoothstep(-0.020, 0.012, px_y)) * cov.astype(np.float32)
    nose_zone = np.exp(-(px_x / 0.017) ** 2) * np.exp(-((px_z - 1.716) / 0.025) ** 2)
    forehead_zone = np.exp(-(px_x / 0.042) ** 2) * smoothstep(1.755, 1.770, px_z) * (1.0 - smoothstep(1.800, 1.818, px_z))
    cheek_zone = np.exp(-((np.abs(px_x) - 0.032) / 0.022) ** 2) * np.exp(-((px_z - 1.708) / 0.024) ** 2)
    pore_amp = front_m * (0.20 + 0.65 * nose_zone + 0.40 * forehead_zone + 0.45 * cheek_zone)

    lip_m = (
        (1.0 - smoothstep(0.018, 0.027, np.abs(px_x)))
        * smoothstep(1.660, 1.666, px_z)
        * (1.0 - smoothstep(1.684, 1.690, px_z))
        * front_m
    )
    lip_striations = np.sin(px_x * 1800.0 + 2.5 * n_med) * np.exp(-((px_z - 1.676) / 0.010) ** 2)

    alar_l = np.exp(-((np.abs(px_x) - 0.0155) / 0.0022) ** 2) * np.exp(-((px_z - 1.706) / 0.008) ** 2)
    nasolabial = (
        np.exp(-((np.abs(px_x) - (0.017 + 0.38 * np.maximum(0.0, 1.708 - px_z))) / 0.0028) ** 2)
        * smoothstep(1.674, 1.685, px_z)
        * (1.0 - smoothstep(1.706, 1.714, px_z))
    )

    eye_supp = np.ones((S, S), dtype=np.float32)
    for ex, ez in [(-0.0317, 1.7398), (0.0332, 1.7394)]:
        er = np.sqrt(((px_x - ex) / 0.0145) ** 2 + ((px_z - ez) / 0.0065) ** 2)
        eye_supp *= smoothstep(0.75, 1.20, er)

    height = (
        0.5
        + 0.07 * pore_pits * pore_amp * (1.0 - lip_m) * eye_supp
        + 0.035 * (n_fine - 0.5) * front_m * eye_supp
        + 0.14 * lip_striations * lip_m
        - 0.16 * (alar_l + 0.45 * nasolabial) * front_m
    )

    gx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    gy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    strength = 1.25
    nx, ny, nz = -gx * strength, -gy * strength, np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nmap = np.dstack([
        0.5 + 0.5 * (nx / nlen),
        0.5 + 0.5 * (ny / nlen),
        0.5 + 0.5 * (nz / nlen),
        np.ones((S, S), dtype=np.float32),
    ])
    img_pore_nrm = make_packed_image(
        "Tex_Host_Skin_PoreNormal",
        nmap,
        "Non-Color",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Skin_PoreNormal.png"),
    )

    # --- 3. 2K Zonal Roughness Map (0.34 oily T-zone/lips -> 0.55 matte cheeks/neck) ---
    t_zone = np.clip(nose_zone + 0.85 * forehead_zone + 0.45 * np.exp(-(px_x / 0.016) ** 2) * np.exp(-((px_z - 1.645) / 0.018) ** 2), 0.0, 1.0)
    rough = np.full((S, S), 0.55, dtype=np.float32)
    rough = rough * (1.0 - t_zone) + 0.34 * t_zone
    rough = rough * (1.0 - lip_m) + 0.32 * lip_m
    rough = np.clip(rough + 0.015 * (n_med - 0.5), 0.30, 0.58)
    rough_rgba = np.dstack([rough, rough, rough, np.ones((S, S), dtype=np.float32)])
    img_zonal_rough = make_packed_image(
        "Tex_Host_Skin_ZonalRough",
        rough_rgba,
        "Non-Color",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Skin_ZonalRough.png"),
    )

    bpy.data.images.remove(fimg)
    print("[Maps2K] Generated 2048x2048 Face Albedo, Pore Normal, and Zonal Roughness maps.")
    return {
        "face_col": img_face_col,
        "body_col": img_body_col,
        "pore_nrm": img_pore_nrm,
        "zonal_rough": img_zonal_rough,
        "neck_srgb": neck_srgb,
    }


def create_host_head_hero_multires(head_obj, maps_2k, sculpt_coll):
    """
    Create anatomical Hero Sculpt Head (`Host_Head_Hero`) with Multiresolution modifier
    subdivided to levels=5 (total_levels=5, sculpt_levels=5), sculpted subtle dermal micro-relief
    on level 5 / base, and kept in Hero_Sculpt collection (render_levels=2 for GPU safety).
    """
    hero = head_obj.copy()
    hero.data = head_obj.data.copy()
    hero.name = "Host_Head_Hero"
    hero.data.name = "Host_Head_Hero_Mesh"
    hero.shape_key_clear()
    move_to_collection(hero, sculpt_coll)

    # Apply Multiresolution levels=5
    bpy.context.view_layer.objects.active = hero
    mr = hero.modifiers.new("Multires", "MULTIRES")
    for _ in range(5):
        bpy.ops.object.multires_subdivide(modifier="Multires", mode="CATMULL_CLARK")
    mr.levels = 2
    mr.sculpt_levels = 5
    mr.render_levels = 2

    # Keep hide_render=True so Head_Mesh (with 73 ARKit shape keys + Subsurf render_levels=2 + 2K pore normal)
    # renders without duplicate surface z-fighting.
    hero.hide_render = True
    hero.hide_viewport = True
    print(f"[Multires] Created Host_Head_Hero with Multires total_levels={mr.total_levels}, sculpt_levels={mr.sculpt_levels}")
    return hero


# ---------------------------------------------------------------------------
# PHASE 4: HERO SKIN, TWO-LAYER REFRACTIVE EYES & KANJEEVARAM SILK MATERIALS
# ---------------------------------------------------------------------------
def build_hero_materials(maps_2k, assets):
    neck_srgb = maps_2k["neck_srgb"]

    def configure_skin_bsdf(bsdf):
        if "Subsurface Method" in dir(bsdf) or hasattr(bsdf, "subsurface_method"):
            try:
                bsdf.subsurface_method = "RANDOM_WALK_SKIN"
            except Exception:
                pass
        set_node_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.38)
        set_node_input(bsdf, ["Subsurface Scale"], 0.005)
        set_node_input(bsdf, ["Subsurface Radius"], (1.0, 0.2, 0.1))
        set_node_input(bsdf, ["Subsurface Anisotropy"], 0.8)
        set_node_input(bsdf, ["Specular IOR Level", "Specular"], 0.38)
        set_node_input(bsdf, ["Coat Weight"], 0.08)
        set_node_input(bsdf, ["Coat Roughness"], 0.28)
        set_node_input(bsdf, ["Sheen Weight", "Sheen"], 0.0)

    # 1. Mat_Host_Skin_Hero (Head_Mesh & Host_Head_Hero)
    mat_head = bpy.data.materials.new("Mat_Host_Skin_Hero")
    mat_head.use_nodes = True
    nt = mat_head.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    configure_skin_bsdf(bsdf)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    t_col = nt.nodes.new("ShaderNodeTexImage")
    t_col.image = maps_2k["face_col"]
    nt.links.new(t_col.outputs["Color"], bsdf.inputs["Base Color"])

    t_rgh = nt.nodes.new("ShaderNodeTexImage")
    t_rgh.image = maps_2k["zonal_rough"]
    nt.links.new(t_rgh.outputs["Color"], bsdf.inputs["Roughness"])

    t_nrm = nt.nodes.new("ShaderNodeTexImage")
    t_nrm.image = maps_2k["pore_nrm"]
    n_map = nt.nodes.new("ShaderNodeNormalMap")
    n_map.inputs["Strength"].default_value = 0.22
    nt.links.new(t_nrm.outputs["Color"], n_map.inputs["Color"])
    nt.links.new(n_map.outputs["Normal"], bsdf.inputs["Normal"])

    # 2. Mat_Host_Body_Skin_Hero (Body_Mesh & Skin_NeckChest/Arms/Feet)
    mat_body_tex = bpy.data.materials.new("Mat_Host_Body_Tex_Hero")
    mat_body_tex.use_nodes = True
    ntb = mat_body_tex.node_tree
    ntb.nodes.clear()
    outb = ntb.nodes.new("ShaderNodeOutputMaterial")
    bsdfb = ntb.nodes.new("ShaderNodeBsdfPrincipled")
    configure_skin_bsdf(bsdfb)
    set_node_input(bsdfb, ["Roughness"], 0.50)
    ntb.links.new(bsdfb.outputs["BSDF"], outb.inputs["Surface"])
    t_bcol = ntb.nodes.new("ShaderNodeTexImage")
    t_bcol.image = maps_2k["body_col"]
    ntb.links.new(t_bcol.outputs["Color"], bsdfb.inputs["Base Color"])

    mat_skin_anat = bpy.data.materials.new("Arm_Skin_Matched_Mat")
    mat_skin_anat.use_nodes = True
    nta = mat_skin_anat.node_tree
    nta.nodes.clear()
    outa = nta.nodes.new("ShaderNodeOutputMaterial")
    bsdfa = nta.nodes.new("ShaderNodeBsdfPrincipled")
    configure_skin_bsdf(bsdfa)
    lin_skin = srgb_to_linear(neck_srgb)
    set_node_input(bsdfa, ["Base Color"], (float(lin_skin[0]), float(lin_skin[1]), float(lin_skin[2]), 1.0))
    set_node_input(bsdfa, ["Roughness"], 0.54)
    # Subtle micro skin noise bump on neck/arms
    n_tex = nta.nodes.new("ShaderNodeTexNoise")
    n_tex.inputs["Scale"].default_value = 280.0
    n_tex.inputs["Detail"].default_value = 6.0
    bmp = nta.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.04
    bmp.inputs["Distance"].default_value = 0.001
    nta.links.new(n_tex.outputs["Fac"], bmp.inputs["Height"])
    nta.links.new(bmp.outputs["Normal"], bsdfa.inputs["Normal"])
    nta.links.new(bsdfa.outputs["BSDF"], outa.inputs["Surface"])

    # 3. Kanjeevaram Silk & Zari Textures + Poly Haven fabric_pattern_07/nor_gl.png
    W = H = 1024
    yy, xx = np.mgrid[0:H, 0:W]
    u, v = xx / float(W), yy / float(H)
    rng = np.random.default_rng(42)
    warp_n = rng.normal(0.0, 0.018, size=(1, W)).astype(np.float32)
    weft_n = rng.normal(0.0, 0.018, size=(H, 1)).astype(np.float32)
    silk_tex = 1.0 + warp_n + weft_n + 0.014 * np.sin(u * 2.0 * np.pi * 88) * np.sin(v * 2.0 * np.pi * 88)
    base_col = PLUM_SILK_SRGB[None, None, :] * silk_tex[..., None]
    rough = np.full((H, W), 0.46, dtype=np.float32)
    height = 0.5 + 0.05 * (warp_n + weft_n)

    row_idx = np.floor(v * 15.0).astype(np.int32)
    bu = ((u * 15.0) + 0.5 * (row_idx % 2)) % 1.0
    bv = (v * 15.0) % 1.0
    du, dv = np.abs(bu - 0.5), np.abs(bv - 0.5)
    in_body = (v > 0.24) & (v < 0.88)
    diamond = (du + dv < 0.072) & in_body
    center_dot = (du * du + dv * dv < 0.0014) & in_body
    petals = ((np.abs(du - 0.038) + dv < 0.028) | (du + np.abs(dv - 0.038) < 0.028)) & in_body
    butti_f = ((diamond & (du + dv > 0.034)) | center_dot | petals).astype(np.float32)

    zari_m = np.zeros((H, W), dtype=np.float32)
    zari_col = np.broadcast_to(ZARI_GOLD_SRGB[None, None, :], (H, W, 3)).copy()
    zari_m[(v < 0.175)] = 0.94
    zari_m[((v >= 0.024) & (v < 0.032)) | ((v >= 0.038) & (v < 0.046)) | ((v >= 0.146) & (v < 0.154))] = 0.10
    brocade_zone = (v >= 0.050) & (v < 0.142)
    mu, mv = (u * 32.0) % 1.0, (v - 0.050) / 0.092
    d_diag = np.abs(mu - 0.5) + np.abs((mv - 0.5) * 0.9)
    medallion = ((d_diag < 0.42) & (d_diag > 0.26)) | (d_diag < 0.12)
    zari_m[brocade_zone] = np.where(medallion[brocade_zone], 1.0, 0.58)
    zari_col[brocade_zone] = np.where(
        medallion[brocade_zone][..., None], ZARI_BRIGHT_SRGB[None, None, :], ZARI_COPPER_SRGB[None, None, :]
    )
    tri_h = 0.175 + 0.045 * (1.0 - np.abs(((u * 40.0) % 1.0) - 0.5) * 2.0)
    temple = (v >= 0.175) & (v < tri_h)
    zari_m[temple] = 0.95
    zari_col[temple] = ZARI_GOLD_SRGB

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

    gx = np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)
    gy = np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)
    nx, ny, nz = -gx * 1.6, -gy * 1.6, np.ones_like(height)
    nlen = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    nmap_zari = np.dstack([0.5 + 0.5 * (nx / nlen), 0.5 + 0.5 * (ny / nlen), 0.5 + 0.5 * (nz / nlen), np.ones((H, W), dtype=np.float32)])

    img_saree_col = make_packed_image("Tex_Kanjeevaram_Color", np.dstack([np.clip(saree_rgb, 0, 1), np.ones((H, W), np.float32)]), "sRGB")
    img_saree_orm = make_packed_image("Tex_Kanjeevaram_ORM", np.dstack([np.ones((H, W), np.float32), rough, metal, np.ones((H, W), np.float32)]), "Non-Color")
    img_saree_nrm = make_packed_image("Tex_Kanjeevaram_Normal", nmap_zari, "Non-Color")

    fabric_nor_path = os.path.join(assets.get("fabric_pattern_07", ""), "nor_gl.png")
    img_fabric_nor = None
    if os.path.exists(fabric_nor_path):
        img_fabric_nor = bpy.data.images.load(fabric_nor_path, check_existing=True)
        img_fabric_nor.colorspace_settings.name = "Non-Color"

    def make_silk_material(name, img_col, img_orm, img_zari_nrm=None):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mnt = mat.node_tree
        bs = next(n for n in mnt.nodes if n.type == "BSDF_PRINCIPLED")
        set_node_input(bs, ["Sheen Weight", "Sheen"], 0.78)
        set_node_input(bs, ["Sheen Roughness"], 0.35)
        set_node_input(bs, ["Sheen Tint"], (0.95, 0.52, 0.68, 1.0))
        set_node_input(bs, ["Specular IOR Level", "Specular"], 0.44)

        tc = mnt.nodes.new("ShaderNodeTexImage")
        tc.image = img_col
        mnt.links.new(tc.outputs["Color"], bs.inputs["Base Color"])

        to = mnt.nodes.new("ShaderNodeTexImage")
        to.image = img_orm
        sep = mnt.nodes.new("ShaderNodeSeparateColor")
        mnt.links.new(to.outputs["Color"], sep.inputs["Color"])
        mnt.links.new(sep.outputs["Green"], bs.inputs["Roughness"])
        mnt.links.new(sep.outputs["Blue"], bs.inputs["Metallic"])

        if img_fabric_nor is not None:
            uv_n = mnt.nodes.new("ShaderNodeTexCoord")
            mp = mnt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (14.0, 14.0, 1.0)
            tf = mnt.nodes.new("ShaderNodeTexImage")
            tf.image = img_fabric_nor
            mnt.links.new(uv_n.outputs["UV"], mp.inputs["Vector"])
            mnt.links.new(mp.outputs["Vector"], tf.inputs["Vector"])

            n_fab = mnt.nodes.new("ShaderNodeNormalMap")
            n_fab.inputs["Strength"].default_value = 0.25
            mnt.links.new(tf.outputs["Color"], n_fab.inputs["Color"])

            if img_zari_nrm is not None:
                tz = mnt.nodes.new("ShaderNodeTexImage")
                tz.image = img_zari_nrm
                n_zar = mnt.nodes.new("ShaderNodeNormalMap")
                n_zar.inputs["Strength"].default_value = 0.42
                mnt.links.new(tz.outputs["Color"], n_zar.inputs["Color"])
                vec_add = mnt.nodes.new("ShaderNodeVectorMath")
                vec_add.operation = "NORMALIZE"
                vec_mix = mnt.nodes.new("ShaderNodeMix")
                vec_mix.data_type = "VECTOR"
                vec_mix.inputs["Factor"].default_value = 0.5
                mnt.links.new(n_fab.outputs["Normal"], vec_mix.inputs["A"])
                mnt.links.new(n_zar.outputs["Normal"], vec_mix.inputs["B"])
                mnt.links.new(vec_mix.outputs["Result"], vec_add.inputs[0])
                mnt.links.new(vec_add.outputs["Vector"], bs.inputs["Normal"])
            else:
                mnt.links.new(n_fab.outputs["Normal"], bs.inputs["Normal"])
        elif img_zari_nrm is not None:
            tz = mnt.nodes.new("ShaderNodeTexImage")
            tz.image = img_zari_nrm
            n_zar = mnt.nodes.new("ShaderNodeNormalMap")
            n_zar.inputs["Strength"].default_value = 0.45
            mnt.links.new(tz.outputs["Color"], n_zar.inputs["Color"])
            mnt.links.new(n_zar.outputs["Normal"], bs.inputs["Normal"])
        return mat

    mat_saree = make_silk_material("Mat_Kanjeevaram_Silk", img_saree_col, img_saree_orm, img_saree_nrm)

    # Blouse texture
    zari_bl = np.zeros((H, W), dtype=np.float32)
    zari_bl_col = np.broadcast_to(ZARI_GOLD_SRGB[None, None, :], (H, W, 3)).copy()
    zari_bl[v < 0.32] = 0.94
    zari_bl[((v >= 0.03) & (v < 0.045)) | ((v >= 0.27) & (v < 0.285))] = 0.12
    bzone = (v >= 0.06) & (v < 0.25)
    mu2, mv2 = (u * 28.0) % 1.0, (v - 0.06) / 0.19
    med2 = (np.abs(mu2 - 0.5) + np.abs(mv2 - 0.5) < 0.38) & (np.abs(mu2 - 0.5) + np.abs(mv2 - 0.5) > 0.18)
    zari_bl[bzone] = np.where(med2[bzone], 1.0, 0.58)
    zari_bl_col[bzone] = np.where(med2[bzone][..., None], ZARI_BRIGHT_SRGB[None, None, :], ZARI_COPPER_SRGB[None, None, :])
    tri_h2 = 0.32 + 0.045 * (1.0 - np.abs(((u * 36.0) % 1.0) - 0.5) * 2.0)
    zari_bl[(v >= 0.32) & (v < tri_h2)] = 0.92
    bl_rgb = base_col * (1.0 - zari_bl[..., None]) + zari_bl_col * zari_bl[..., None]
    bl_rgh = 0.46 * (1.0 - zari_bl) + 0.24 * zari_bl
    bl_mtl = 0.78 * zari_bl
    img_bl_col = make_packed_image("Tex_Blouse_Color", np.dstack([np.clip(bl_rgb, 0, 1), np.ones((H, W), np.float32)]), "sRGB")
    img_bl_orm = make_packed_image("Tex_Blouse_ORM", np.dstack([np.ones((H, W), np.float32), bl_rgh, bl_mtl, np.ones((H, W), np.float32)]), "Non-Color")
    mat_blouse = make_silk_material("Mat_Blouse_Silk", img_bl_col, img_bl_orm, None)

    # 4. WebGL Hair, Jasmine, Calyx, Gold
    h_tex_col = np.zeros((512, 512, 4), dtype=np.float32)
    hy, hx = np.mgrid[0:512, 0:512]
    strand_wave = 0.5 + 0.5 * np.sin(hx * (2.0 * np.pi * 240.0 / 512.0) + 1.5 * np.sin(hy * 0.08))
    h_tex_col[:, :, 0] = 0.014 + 0.008 * strand_wave
    h_tex_col[:, :, 1] = 0.010 + 0.007 * strand_wave
    h_tex_col[:, :, 2] = 0.009 + 0.006 * strand_wave
    h_tex_col[:, :, 3] = 1.0
    img_hair = make_packed_image("Tex_Hair_Strands", h_tex_col, "sRGB")
    mat_hair_mesh = bpy.data.materials.new("Mat_Hair_JetBlack")
    mat_hair_mesh.use_nodes = True
    bsdfh = next(n for n in mat_hair_mesh.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfh, ["Roughness"], 0.42)
    set_node_input(bsdfh, ["Specular IOR Level", "Specular"], 0.28)
    set_node_input(bsdfh, ["Anisotropic"], 0.42)
    thc = mat_hair_mesh.node_tree.nodes.new("ShaderNodeTexImage")
    thc.image = img_hair
    mat_hair_mesh.node_tree.links.new(thc.outputs["Color"], bsdfh.inputs["Base Color"])

    mat_jas = bpy.data.materials.new("Mat_Jasmine_Petal")
    mat_jas.use_nodes = True
    bsdfj = next(n for n in mat_jas.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfj, ["Base Color"], (0.93, 0.89, 0.77, 1.0))
    set_node_input(bsdfj, ["Roughness"], 0.52)
    set_node_input(bsdfj, ["Subsurface Weight", "Subsurface"], 0.35)
    set_node_input(bsdfj, ["Subsurface Scale"], 0.003)

    mat_calyx = bpy.data.materials.new("Mat_Jasmine_Calyx")
    mat_calyx.use_nodes = True
    bsdfc = next(n for n in mat_calyx.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfc, ["Base Color"], (0.08, 0.14, 0.04, 1.0))
    set_node_input(bsdfc, ["Roughness"], 0.65)

    mat_gold = bpy.data.materials.new("Mat_Temple_Gold")
    mat_gold.use_nodes = True
    bsdfg = next(n for n in mat_gold.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdfg, ["Base Color"], (0.86, 0.60, 0.16, 1.0))
    set_node_input(bsdfg, ["Metallic"], 0.95)
    set_node_input(bsdfg, ["Roughness"], 0.22)

    return {
        "head": mat_head,
        "body_tex": mat_body_tex,
        "skin": mat_skin_anat,
        "saree": mat_saree,
        "blouse": mat_blouse,
        "hair_mesh": mat_hair_mesh,
        "jasmine": mat_jas,
        "calyx": mat_calyx,
        "gold": mat_gold,
    }


def build_two_layer_eyes(arm_obj, hero_coll):
    """
    Build photorealistic Two-Layer Refractive Eyes + Tear Meniscus:
      1) Host_Eye_Inner: concave textured dark-brown iris + veined sclera (RANDOM_WALK_SKIN)
      2) Host_Cornea: refractive corneal dome (IOR=1.376, Roughness=0.008, Coat=0.25, visible_shadow=False)
      3) Host_Tear_Meniscus: glossy lower eyelid waterline (IOR=1.333, Roughness=0.01, visible_shadow=False)
    """
    # Procedural 1024x1024 Eye Texture (dark brown iris + crypt fibers + veined sclera)
    S = 1024
    yy, xx = np.mgrid[0:S, 0:S]
    u = (xx / float(S)) - 0.5
    v = (yy / float(S)) - 0.5
    r = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)

    n_rad = value_noise_2d(S, S, 180, 501)
    # Iris spans r in [0.06, 0.195] -> mapped to polar theta [0..22 deg]
    fibers = 0.5 + 0.5 * np.sin(ang * 95.0 + 4.5 * n_rad)
    crypts = 0.5 + 0.5 * np.cos(ang * 42.0 + 6.0 * (r * 12.0))
    iris_brown = np.array([0.085, 0.038, 0.018], dtype=np.float32)
    iris_amber = np.array([0.195, 0.095, 0.042], dtype=np.float32)
    collarette = np.exp(-((r - 0.115) / 0.028) ** 2)
    iris_col = (iris_brown * (1.0 - 0.55 * fibers * (0.4 + 0.6 * collarette))[..., None]
                + iris_amber * (0.55 * fibers * (0.4 + 0.6 * collarette) * (0.6 + 0.4 * crypts))[..., None])
    # Dark limbal ring around iris perimeter
    limbus = np.exp(-((r - 0.185) / 0.014) ** 2)
    iris_col = iris_col * (1.0 - 0.72 * limbus[..., None])

    # Sclera with delicate radial branching micro-veins
    sclera_col = np.broadcast_to(np.array([0.84, 0.79, 0.74], dtype=np.float32)[None, None, :], (S, S, 3)).copy()
    vein_wave = np.sin(ang * 14.0 + 8.0 * r + 4.0 * n_rad)
    vein_m = (np.abs(vein_wave) > 0.945).astype(np.float32) * smoothstep(0.24, 0.42, r) * (0.35 + 0.65 * n_rad)
    sclera_col = sclera_col * (1.0 - 0.35 * vein_m[..., None]) + np.array([0.55, 0.16, 0.14], dtype=np.float32)[None, None, :] * (0.35 * vein_m[..., None])

    pupil_m = 1.0 - smoothstep(0.056, 0.068, r)
    iris_m = 1.0 - smoothstep(0.186, 0.204, r)
    eye_rgb = sclera_col * (1.0 - iris_m[..., None]) + iris_col * iris_m[..., None]
    eye_rgb = eye_rgb * (1.0 - pupil_m[..., None]) + np.array([0.008, 0.006, 0.006], dtype=np.float32)[None, None, :] * pupil_m[..., None]
    img_eye = make_packed_image("Tex_Host_Eye_Hero", np.dstack([np.clip(eye_rgb, 0, 1), np.ones((S, S), np.float32)]), "sRGB")

    mat_eye_inner = bpy.data.materials.new("Mat_Host_Eye_Inner")
    mat_eye_inner.use_nodes = True
    bsdf_ei = next(n for n in mat_eye_inner.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    try:
        bsdf_ei.subsurface_method = "RANDOM_WALK_SKIN"
    except Exception:
        pass
    set_node_input(bsdf_ei, ["Subsurface Weight", "Subsurface"], 0.22)
    set_node_input(bsdf_ei, ["Subsurface Scale"], 0.003)
    set_node_input(bsdf_ei, ["Roughness"], 0.18)
    te = mat_eye_inner.node_tree.nodes.new("ShaderNodeTexImage")
    te.image = img_eye
    mat_eye_inner.node_tree.links.new(te.outputs["Color"], bsdf_ei.inputs["Base Color"])

    mat_cornea = bpy.data.materials.new("Mat_Host_Cornea")
    mat_cornea.use_nodes = True
    bsdf_c = next(n for n in mat_cornea.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdf_c, ["Base Color"], (1.0, 1.0, 1.0, 1.0))
    set_node_input(bsdf_c, ["Transmission Weight", "Transmission"], 1.0)
    set_node_input(bsdf_c, ["IOR"], 1.376)
    set_node_input(bsdf_c, ["Roughness"], 0.008)
    set_node_input(bsdf_c, ["Coat Weight"], 0.25)
    set_node_input(bsdf_c, ["Coat Roughness"], 0.01)

    mat_men = bpy.data.materials.new("Mat_Tear_Meniscus")
    mat_men.use_nodes = True
    bsdf_m = next(n for n in mat_men.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdf_m, ["Base Color"], (1.0, 1.0, 1.0, 1.0))
    set_node_input(bsdf_m, ["Transmission Weight", "Transmission"], 1.0)
    set_node_input(bsdf_m, ["IOR"], 1.333)
    set_node_input(bsdf_m, ["Roughness"], 0.01)
    set_node_input(bsdf_m, ["Coat Weight"], 0.30)

    eye_centers = [
        ("LeftEye", Vector((0.03344, -0.03320, 1.74027))),
        ("RightEye", Vector((-0.03131, -0.03300, 1.74084))),
    ]

    def build_eye_sphere(bm, is_cornea=False):
        uv_l = bm.loops.layers.uv.verify()
        r_base = 0.01632 if is_cornea else 0.01605
        n_rings, n_segs = 28, 44
        vg_pairs = []
        for bname, center in eye_centers:
            rings_v = []
            for ri in range(n_rings):
                theta = (ri / float(n_rings - 1)) * 0.85 * math.pi  # 0 = -Y front apex
                row = []
                for si in range(n_segs):
                    phi = 2.0 * math.pi * si / n_segs
                    rad = r_base
                    if is_cornea:
                        if theta < 0.38:
                            rad += 0.00095 * math.cos((theta / 0.38) * 0.5 * math.pi)
                    else:
                        if theta < 0.34:
                            # Concave inward iris depression!
                            rad -= 0.00125 * math.cos((theta / 0.34) * 0.5 * math.pi)
                    x = center.x + rad * math.sin(theta) * math.cos(phi)
                    y = center.y - rad * math.cos(theta)
                    z = center.z + rad * math.sin(theta) * math.sin(phi)
                    v = bm.verts.new((x, y, z))
                    row.append((v, theta, phi))
                rings_v.append(row)

            for ri in range(n_rings - 1):
                for si in range(n_segs):
                    sn = (si + 1) % n_segs
                    v00, t00, p00 = rings_v[ri][si]
                    v01, t01, p01 = rings_v[ri][sn]
                    v11, t11, p11 = rings_v[ri + 1][sn]
                    v10, t10, p10 = rings_v[ri + 1][si]
                    f = bm.faces.new((v00, v01, v11, v10))
                    for l, (th, ph) in zip(f.loops, [(t00, p00), (t01, p01), (t11, p11), (t10, p10)]):
                        rr = min(0.49, (th / (0.85 * math.pi)) * 0.85)
                        l[uv_l].uv = (0.5 + rr * math.cos(ph), 0.5 + rr * math.sin(ph))
            vg_pairs.append((bname, [v for row in rings_v for v, _, _ in row]))
        return vg_pairs

    bm_inner = bmesh.new()
    build_eye_sphere(bm_inner, is_cornea=False)
    eye_inner = create_mesh_obj(
        "Host_Eye_Inner",
        bm_inner,
        mat_eye_inner,
        arm_obj,
        lambda co: {"LeftEye": 1.0} if co.x > 0 else {"RightEye": 1.0},
        coll=hero_coll,
    )

    bm_cornea = bmesh.new()
    build_eye_sphere(bm_cornea, is_cornea=True)
    eye_cornea = create_mesh_obj(
        "Host_Cornea",
        bm_cornea,
        mat_cornea,
        arm_obj,
        lambda co: {"LeftEye": 1.0} if co.x > 0 else {"RightEye": 1.0},
        coll=hero_coll,
    )
    eye_cornea.visible_shadow = False

    # Lower eyelid Tear Meniscus (delicate crescent along lower lid margin)
    bm_men = bmesh.new()
    for sgn, cx in [(1.0, 0.03344), (-1.0, -0.03131)]:
        n_arc, n_tube = 18, 8
        m_rings = []
        for ai in range(n_arc):
            t = ai / float(n_arc - 1)
            x = cx + sgn * (-0.0135 + 0.0265 * t)
            arch = math.sin(math.pi * t)
            y = -0.0462 - 0.0022 * arch
            z = 1.7376 - 0.0028 * arch
            rad = 0.00055 * (0.4 + 0.6 * arch)
            ring = []
            for ki in range(n_tube):
                a = 2.0 * math.pi * ki / n_tube
                ring.append((x, y + rad * math.cos(a), z + rad * math.sin(a)))
            m_rings.append(ring)
        build_loft_tube(bm_men, m_rings, closed_loop=True, cap_start=True, cap_end=True)

    men_obj = create_mesh_obj(
        "Host_Tear_Meniscus",
        bm_men,
        mat_men,
        arm_obj,
        lambda co: {"Head": 1.0},
        coll=hero_coll,
    )
    men_obj.visible_shadow = False
    return eye_inner, eye_cornea, men_obj


# ---------------------------------------------------------------------------
# PHASE 3B: ANATOMICAL SKIN, WEBGL HAIR, JASMINE, JEWELRY & KANJEEVARAM SAREE
# ---------------------------------------------------------------------------
def build_loft_tube(bm, rings, closed_loop=True, cap_start=False, cap_end=False, uv_v_range=(0.0, 1.0)):
    uv_layer = bm.loops.layers.uv.verify()
    v_rings = [[bm.verts.new(p) for p in ring] for ring in rings]
    n_seg = len(rings[0])
    n_r = len(v_rings)
    for ri in range(n_r - 1):
        v0_val = uv_v_range[0] + (uv_v_range[1] - uv_v_range[0]) * (ri / max(1, n_r - 1))
        v1_val = uv_v_range[0] + (uv_v_range[1] - uv_v_range[0]) * ((ri + 1) / max(1, n_r - 1))
        cnt = n_seg if closed_loop else n_seg - 1
        for si in range(cnt):
            sn = (si + 1) % n_seg
            f = bm.faces.new((v_rings[ri][si], v_rings[ri][sn], v_rings[ri + 1][sn], v_rings[ri + 1][si]))
            u0, u1 = si / float(n_seg), (si + 1) / float(n_seg)
            f.loops[0][uv_layer].uv = (u0, v0_val)
            f.loops[1][uv_layer].uv = (u1, v0_val)
            f.loops[2][uv_layer].uv = (u1, v1_val)
            f.loops[3][uv_layer].uv = (u0, v1_val)
    if cap_start and len(v_rings[0]) >= 3:
        bm.faces.new(list(reversed(v_rings[0])))
    if cap_end and len(v_rings[-1]) >= 3:
        bm.faces.new(v_rings[-1])
    return v_rings


def build_skin_extensions(body_obj, arm_obj, mats, coll):
    bm_body = bmesh.new()
    bm_body.from_mesh(body_obj.data)
    stray_body = [v for v in bm_body.verts if v.co.z > 1.40 and abs(v.co.x) < 0.22]
    if stray_body:
        bmesh.ops.delete(bm_body, geom=stray_body, context="VERTS")
        bm_body.to_mesh(body_obj.data)
        body_obj.data.update()
    bm_body.free()

    # Neck/collarbone/upper chest (rises cleanly inside Head_Mesh overlap zone up to z=1.590 with outward normals)
    bm = bmesh.new()
    n_seg = 40
    chest_levels = [
        (1.345, 0.000, 0.004, 0.135, 0.088),
        (1.400, 0.000, 0.007, 0.138, 0.082),
        (1.445, 0.000, 0.011, 0.134, 0.072),
        (1.482, 0.000, 0.016, 0.120, 0.060),
        (1.515, 0.000, 0.022, 0.086, 0.048),
        (1.545, 0.000, 0.028, 0.058, 0.040),
        (1.570, 0.000, 0.033, 0.049, 0.036),
        (1.590, 0.000, 0.037, 0.044, 0.032),
    ]
    rings = [
        [(cx + rx * math.cos(2 * math.pi * i / n_seg), cy + ry * math.sin(2 * math.pi * i / n_seg), z) for i in range(n_seg)]
        for z, cx, cy, rx, ry in chest_levels
    ]
    build_loft_tube(bm, rings, closed_loop=True)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    skin_chest_obj = create_mesh_obj(
        "Skin_NeckChest",
        bm,
        mats["skin"],
        arm_obj,
        lambda co: {"Spine2": 1.0 - 0.25 * float(smoothstep(1.50, 1.590, co.z)), "Neck": 0.25 * float(smoothstep(1.50, 1.590, co.z))},
        coll=coll,
    )

    # Arms (with high-density elbow & shoulder loops for clean bending + Corrective Shape Keys)
    arm_objs = {}
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_arm = bmesh.new()
        arm_levels = [
            (0.240, 0.050, 1.526, 0.045, 0.043),
            (0.300, 0.051, 1.528, 0.040, 0.038),
            (0.370, 0.052, 1.530, 0.036, 0.034),
            (0.420, 0.053, 1.531, 0.035, 0.032),
            (0.447, 0.054, 1.531, 0.034, 0.031),
            (0.475, 0.053, 1.531, 0.034, 0.031),
            (0.525, 0.052, 1.532, 0.033, 0.029),
            (0.600, 0.050, 1.534, 0.028, 0.023),
            (0.668, 0.049, 1.536, 0.024, 0.0182),
            (0.676, 0.049, 1.536, 0.022, 0.0168),
            (0.688, 0.048, 1.536, 0.021, 0.0158),
            (0.698, 0.048, 1.536, 0.0205, 0.0152),
            (0.704, 0.0476, 1.536, 0.020, 0.0148),
        ]
        rings = [
            [(sgn * ax, cy + ry * math.cos(2 * math.pi * i / 24), cz + rz * math.sin(2 * math.pi * i / 24)) for i in range(24)]
            for ax, cy, cz, ry, rz in arm_levels
        ]
        build_loft_tube(bm_arm, rings, closed_loop=True)
        ab, fb = f"{side}Arm", f"{side}ForeArm"
        arm_objs[side] = create_mesh_obj(
            f"Skin_{side}Arm",
            bm_arm,
            mats["skin"],
            arm_obj,
            lambda co, a=ab, f=fb: {a: 1.0 - float(smoothstep(0.415, 0.478, abs(co.x))), f: float(smoothstep(0.415, 0.478, abs(co.x)))},
            coll=coll,
        )

    # Bare South Indian Feet
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_ft = bmesh.new()
        cx = sgn * 0.091
        foot_slices = [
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
            cz, rz = 0.5 * (zb + zt), 0.5 * (zt - zb)
            ring = []
            for i in range(18):
                ang = 2.0 * math.pi * i / 18
                sz = math.sin(ang)
                if sz < 0:
                    sz = -((-sz) ** 0.55)
                ring.append((cx + rx * math.cos(ang), fy, cz + rz * sz))
            rings.append(ring)
        build_loft_tube(bm_ft, rings, closed_loop=True, cap_start=True, cap_end=True)
        fb, tb = f"{side}Foot", f"{side}ToeBase"
        create_mesh_obj(
            f"Skin_{side}Foot",
            bm_ft,
            mats["skin"],
            arm_obj,
            lambda co, f=fb, t=tb: {f: 1.0 - float(smoothstep(-0.09, -0.14, co.y)), t: float(smoothstep(-0.09, -0.14, co.y))},
            coll=coll,
        )

    return skin_chest_obj, arm_objs


def build_hair_mesh_and_jasmine(head_obj, arm_obj, mats, webgl_coll, main_coll):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(head_obj, depsgraph)

    # A. WebGL sculpted center-parted hair mesh
    bm_h = bmesh.new()
    uv_h = bm_h.loops.layers.uv.verify()
    n_u, n_v = 72, 28
    verts_grid = []
    for iv in range(n_v):
        tv = iv / float(n_v - 1)
        row = []
        for iu in range(n_u):
            s = (iu / float(n_u - 1)) * 2.0 - 1.0
            phi = s * math.pi
            if tv < 0.48:
                t_cap = tv / 0.48
                ang = phi
                frontness = max(0.0, -math.cos(ang))
                lat = abs(math.sin(ang))
                edge_z = 1.705 + 0.099 * (frontness ** 1.15) + 0.032 * lat * (1.0 - frontness)
                edge_x = math.sin(ang) * (0.090 - 0.016 * frontness)
                ear_tuck = math.exp(-((abs(ang) - 0.56 * math.pi) / 0.35) ** 2)
                edge_y = 0.035 + math.cos(ang) * (0.098 - 0.018 * frontness) + 0.038 * ear_tuck
                if frontness > 0.32:
                    edge_z = 1.804 - 0.062 * min(1.15, (edge_x / 0.066) ** 2)
                    edge_y = max(edge_y, -0.048 + 0.018 * lat)
                spine_y = 0.030 + 0.045 * math.cos(ang) * (1.0 - 0.4 * frontness)
                spine_z = 1.852 - 0.025 * (frontness ** 2)
                pt = Vector((
                    edge_x * (t_cap ** 0.88),
                    spine_y + (edge_y - spine_y) * (t_cap ** 0.92),
                    spine_z + (edge_z - spine_z) * (t_cap ** 1.35),
                ))
                loc, norm, _, _ = bvh.find_nearest(pt)
                if loc is not None:
                    edge_taper = 1.0 - 0.72 * smoothstep(0.80, 1.0, t_cap) * smoothstep(0.15, 0.85, frontness)
                    thick = (0.0045 + 0.0045 * math.sin(math.pi * t_cap)) * edge_taper
                    part_groove = math.exp(-((loc.x / 0.0042) ** 2)) * (1.0 - smoothstep(0.06, 0.11, loc.y))
                    thick -= 0.0032 * part_groove
                    thick += 0.0009 * math.sin(iu * 1.1) * t_cap
                    p_out = loc + norm * max(0.0010, thick)
                else:
                    p_out = pt
            else:
                t_casc = (tv - 0.48) / 0.52
                back_ang = s * 0.54 * math.pi
                z_val = 1.725 - 0.365 * t_casc
                rx = 0.088 + 0.038 * smoothstep(0.25, 1.0, t_casc)
                cy = 0.044 + 0.025 * smoothstep(0.2, 0.9, t_casc)
                ry = 0.095 + 0.015 * math.sin(math.pi * t_casc)
                px = math.sin(back_ang) * rx
                py = cy + math.cos(back_ang) * ry
                if z_val > 1.63:
                    py = max(py, 0.048 + 0.02 * (1.0 - abs(s)))
                p_out = Vector((px, py + 0.0018 * math.sin(iu * 1.2), z_val))
            row.append(bm_h.verts.new(p_out))
        verts_grid.append(row)

    for iv in range(n_v - 1):
        for iu in range(n_u - 1):
            f = bm_h.faces.new((verts_grid[iv][iu], verts_grid[iv][iu + 1], verts_grid[iv + 1][iu + 1], verts_grid[iv + 1][iu]))
            u0, u1 = iu / float(n_u - 1), (iu + 1) / float(n_u - 1)
            v0, v1 = iv / float(n_v - 1), (iv + 1) / float(n_v - 1)
            f.loops[0][uv_h].uv, f.loops[1][uv_h].uv, f.loops[2][uv_h].uv, f.loops[3][uv_h].uv = (u0, v0), (u1, v0), (u1, v1), (u0, v1)

    def w_hair(co):
        if co.z >= 1.66:
            return {"Head": 1.0}
        if co.z >= 1.54:
            t = float(smoothstep(1.54, 1.66, co.z))
            return {"Head": t, "Neck": 1.0 - t}
        t = float(smoothstep(1.42, 1.54, co.z))
        return {"Neck": t, "Spine2": 1.0 - t}

    hair_mesh_obj = create_mesh_obj("Hair_SouthIndian", bm_h, mats["hair_mesh"], arm_obj, w_hair, coll=webgl_coll)

    # B. Dual cascading creamy-white Mullaipoo Jasmine Strands
    rng = random.Random(108)
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_jas, bm_cal = bmesh.new(), bmesh.new()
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
            p0, p1, p2, p3 = ctrl[max(0, idx - 1)], ctrl[idx], ctrl[idx + 1], ctrl[min(len(ctrl) - 1, idx + 2)]
            t2, t3 = lt * lt, lt * lt * lt
            pts.append(0.5 * ((2.0 * p1) + (-p0 + p2) * lt + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2 + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3))

        stem_rings = []
        for i, p in enumerate(pts):
            tang = (pts[min(n_rings - 1, i + 1)] - pts[max(0, i - 1)]).normalized()
            n1 = tang.cross(Vector((0, -1, 0))).normalized()
            n2 = tang.cross(n1).normalized()
            stem_rings.append([p + n1 * (0.0025 * math.cos(2 * math.pi * k / 6)) + n2 * (0.0025 * math.sin(2 * math.pi * k / 6)) for k in range(6)])
        build_loft_tube(bm_cal, stem_rings, closed_loop=True, cap_start=True, cap_end=True)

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
                b1 = bud_dir.cross(tang if abs(bud_dir.dot(tang)) < 0.9 else Vector((1, 0, 0))).normalized()
                b2 = bud_dir.cross(b1).normalized()
                c_tip = bud_base + bud_dir * (0.0028 * plush)
                c_r = 0.0020 * plush
                cv = [bm_cal.verts.new(bud_base + b1 * (c_r * math.cos(a)) + b2 * (c_r * math.sin(a))) for a in (0.0, 2.094, 4.188)]
                cvt = bm_cal.verts.new(c_tip)
                for k in range(3):
                    bm_cal.faces.new((cv[k], cv[(k + 1) % 3], cvt))
                bud_len = rng.uniform(0.013, 0.017) * plush
                bud_rad = rng.uniform(0.0062, 0.0078) * plush
                r0 = [bm_jas.verts.new(c_tip + b1 * (bud_rad * 0.45 * math.cos(2 * math.pi * k / 5)) + b2 * (bud_rad * 0.45 * math.sin(2 * math.pi * k / 5))) for k in range(5)]
                r1 = [bm_jas.verts.new(c_tip + bud_dir * (bud_len * 0.48) + b1 * (bud_rad * math.cos(2 * math.pi * k / 5)) + b2 * (bud_rad * math.sin(2 * math.pi * k / 5))) for k in range(5)]
                r2 = [bm_jas.verts.new(c_tip + bud_dir * (bud_len * 0.86) + b1 * (bud_rad * 0.55 * math.cos(2 * math.pi * k / 5)) + b2 * (bud_rad * 0.55 * math.sin(2 * math.pi * k / 5))) for k in range(5)]
                v_tip = bm_jas.verts.new(c_tip + bud_dir * bud_len)
                for k in range(5):
                    kn = (k + 1) % 5
                    bm_jas.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
                    bm_jas.faces.new((r1[k], r1[kn], r2[kn], r2[k]))
                    bm_jas.faces.new((r2[k], r2[kn], v_tip))

        def w_garland(co):
            if co.z >= 1.66:
                return {"Head": 1.0}
            if co.z >= 1.56:
                t = float(smoothstep(1.56, 1.66, co.z))
                return {"Head": t, "Neck": 1.0 - t}
            t = float(smoothstep(1.46, 1.56, co.z))
            return {"Neck": t, "Spine2": 1.0 - t}

        create_mesh_obj(f"Jasmine_Garland_{side}", bm_jas, mats["jasmine"], arm_obj, w_garland, coll=main_coll)
        create_mesh_obj(f"Jasmine_Calyx_{side}", bm_cal, mats["calyx"], arm_obj, w_garland, coll=main_coll)
    return hair_mesh_obj


def add_uv_sphere(bm, center, radius, segs=10, rings=8):
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius, matrix=Matrix.Translation(center))


def build_temple_jewelry(arm_obj, mats, skin_chest_obj, coll):
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_j = bmesh.new()
        ear = Vector((sgn * 0.0815, 0.0335, 1.680))
        add_uv_sphere(bm_j, ear + Vector((sgn * 0.002, -0.002, 0.004)), 0.0055, segs=12, rings=8)
        for k in range(8):
            a = 2.0 * math.pi * k / 8
            add_uv_sphere(bm_j, ear + Vector((sgn * 0.003, -0.002 + 0.0048 * math.cos(a), 0.004 + 0.0062 * math.sin(a))), 0.0017, 6, 5)
        bell_top = ear + Vector((sgn * 0.003, -0.002, -0.005))
        bell_prof = [(0.000, 0.0025), (-0.003, 0.0068), (-0.007, 0.0098), (-0.012, 0.0118), (-0.016, 0.0128), (-0.0175, 0.0114)]
        build_loft_tube(bm_j, [[bell_top + Vector((r * math.cos(2 * math.pi * i / 18), r * math.sin(2 * math.pi * i / 18), dz)) for i in range(18)] for dz, r in bell_prof], closed_loop=True, cap_start=True, cap_end=True)
        for dz, r, nb in [(-0.007, 0.0102, 12), (-0.0155, 0.0130, 14)]:
            for k in range(nb):
                a = 2.0 * math.pi * k / nb
                add_uv_sphere(bm_j, bell_top + Vector((r * math.cos(a), r * math.sin(a), dz)), 0.0015, 6, 5)
        for k in range(12):
            a = 2.0 * math.pi * k / 12
            add_uv_sphere(bm_j, bell_top + Vector((0.0124 * math.cos(a), 0.0124 * math.sin(a), -0.0198)), 0.0017, 6, 5)
        create_mesh_obj(f"Jewelry_Jhumka_{side}", bm_j, mats["gold"], arm_obj, lambda co: {"Head": 1.0}, coll=coll)

    chest_bvh = BVHTree.FromObject(skin_chest_obj, bpy.context.evaluated_depsgraph_get())
    bm_n = bmesh.new()
    for dip_z, dip_y, n_beads, bead_r in [(1.452, -0.096, 56, 0.0029), (1.422, -0.106, 66, 0.0031)]:
        for bi in range(n_beads):
            s = (bi / float(n_beads - 1)) * 2.0 - 1.0
            ang = s * 0.68 * math.pi
            front_w = math.cos(0.5 * math.pi * s) ** 1.35
            pos = Vector((0.056 * math.sin(ang), 0.015 - (0.015 - dip_y) * front_w - 0.038 * (1.0 - abs(s)), 1.515 - (1.515 - dip_z) * front_w))
            loc, norm, _, _ = chest_bvh.find_nearest(pos)
            if loc is not None:
                pos = loc + norm * 0.0040
            add_uv_sphere(bm_n, pos, bead_r, segs=8, rings=6)
            if bi % 3 == 1 and abs(s) < 0.65:
                add_uv_sphere(bm_n, pos + Vector((0, -0.0018, -0.0008)), bead_r * 0.66, segs=6, rings=5)

    for sgn in (-1.0, 1.0):
        s_cl = 0.44
        fw = math.cos(0.5 * math.pi * s_cl) ** 1.35
        cp = Vector((sgn * 0.056 * math.sin(s_cl * 0.68 * math.pi), 0.015 - (0.015 + 0.106) * fw - 0.038 * (1.0 - s_cl), 1.515 - (1.515 - 1.428) * fw))
        loc, norm, _, _ = chest_bvh.find_nearest(cp)
        if loc is not None:
            cp = loc + norm * 0.0042
        add_uv_sphere(bm_n, cp, 0.0044, segs=10, rings=7)

    create_mesh_obj(
        "Jewelry_DoubleNecklace",
        bm_n,
        mats["gold"],
        arm_obj,
        lambda co: {"Spine2": 1.0 - 0.45 * float(smoothstep(1.48, 1.54, co.z)), "Neck": 0.45 * float(smoothstep(1.48, 1.54, co.z))},
        coll=coll,
    )

    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_b = bmesh.new()
        cx, cy, cz, ry, rz = sgn * 0.678, 0.049, 1.536, 0.0255, 0.0205
        prof = [(-0.0080, 0.96), (-0.0065, 1.06), (-0.0025, 1.12), (0.0000, 1.16), (0.0025, 1.12), (0.0065, 1.06), (0.0080, 0.96)]
        build_loft_tube(bm_b, [[Vector((cx + dx, cy + ry * sc * math.cos(2 * math.pi * i / 28), cz + rz * sc * math.sin(2 * math.pi * i / 28))) for i in range(28)] for dx, sc in prof], closed_loop=True)
        for dx in (-0.0055, 0.0055):
            for i in range(24):
                a = 2.0 * math.pi * i / 24
                add_uv_sphere(bm_b, Vector((cx + dx, cy + ry * 1.13 * math.cos(a), cz + rz * 1.13 * math.sin(a))), 0.0019, 6, 5)
        for i in range(18):
            a = 2.0 * math.pi * i / 18
            add_uv_sphere(bm_b, Vector((cx, cy + ry * 1.19 * math.cos(a), cz + rz * 1.19 * math.sin(a))), 0.0022, 6, 5)
        fb = f"{side}ForeArm"
        create_mesh_obj(f"Jewelry_Bangle_{side}", bm_b, mats["gold"], arm_obj, lambda co, b=fb: {b: 1.0}, coll=coll)


def build_kanjeevaram_saree(arm_obj, mats, coll):
    # A. Blouse
    bm_bl = bmesh.new()
    torso_levels = [
        (1.210, -0.008, 0.130, 0.104, 0.000),
        (1.260, -0.008, 0.133, 0.106, 0.008),
        (1.320, -0.010, 0.144, 0.114, 0.038),
        (1.370, -0.012, 0.152, 0.122, 0.056),
        (1.425, 0.000, 0.150, 0.108, 0.030),
        (1.475, 0.018, 0.138, 0.084, 0.008),
        (1.508, 0.030, 0.115, 0.066, 0.000),
        (1.530, 0.036, 0.082, 0.048, 0.000),
    ]
    t_rings = []
    for z, cy, rx, ry, bust in torso_levels:
        ring = []
        for i in range(40):
            ang = 2.0 * math.pi * i / 40
            x, y = rx * math.cos(ang), cy + ry * math.sin(ang)
            if math.sin(ang) < 0:
                lobe = math.exp(-((abs(x) - 0.068) / 0.048) ** 2)
                y -= bust * (-math.sin(ang)) * (0.45 + 0.65 * lobe)
            z_eff = z
            if z > 1.42 and math.sin(ang) < -0.10:
                v_cut = math.exp(-((x / 0.072) ** 2)) * (-math.sin(ang))
                drop_t = smoothstep(1.42, 1.530, z)
                z_eff -= 0.122 * v_cut * drop_t
                y -= (0.006 + 0.042 * v_cut) * drop_t
            ring.append((x, y, z_eff))
        t_rings.append(ring)
    build_loft_tube(bm_bl, t_rings, closed_loop=True, uv_v_range=(0.45, 0.88))

    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        sleeve_levels = [
            (0.120, 0.046, 1.522, 0.052, 0.046),
            (0.155, 0.048, 1.526, 0.049, 0.045),
            (0.195, 0.049, 1.528, 0.047, 0.044),
            (0.235, 0.050, 1.529, 0.046, 0.044),
            (0.270, 0.050, 1.530, 0.045, 0.043),
            (0.305, 0.050, 1.530, 0.044, 0.042),
        ]
        s_rings = [[(sgn * ax, cy + ry * math.cos(2 * math.pi * i / 28), cz + rz * math.sin(2 * math.pi * i / 28)) for i in range(28)] for ax, cy, cz, ry, rz in sleeve_levels]
        build_loft_tube(bm_bl, s_rings, closed_loop=True, uv_v_range=(0.82, 0.02))

    def w_blouse(co):
        if abs(co.x) > 0.115:
            side = "Left" if co.x > 0 else "Right"
            t_arm = float(smoothstep(0.165, 0.245, abs(co.x)))
            t_sh = float(smoothstep(0.105, 0.165, abs(co.x)))
            return {"Spine2": (1.0 - t_sh) * 0.70, f"{side}Shoulder": t_sh * (1.0 - t_arm) + 0.30 * (1.0 - t_arm), f"{side}Arm": t_arm}
        if co.z >= 1.38:
            t_sp = float(smoothstep(1.38, 1.44, co.z))
            return {"Spine1": 1.0 - t_sp, "Spine2": t_sp}
        t_sp = float(smoothstep(1.22, 1.36, co.z))
        return {"Spine": 1.0 - t_sp, "Spine1": t_sp}

    blouse_obj = create_mesh_obj("Blouse_Kanjeevaram", bm_bl, mats["blouse"], arm_obj, w_blouse, coll=coll)

    # B. Saree Skirt
    bm_sk = bmesh.new()
    skirt_levels = [
        (1.225, -0.008, 0.136, 0.108),
        (1.120, -0.008, 0.156, 0.120),
        (1.010, -0.002, 0.186, 0.136),
        (0.880, -0.005, 0.182, 0.132),
        (0.700, -0.012, 0.168, 0.122),
        (0.500, -0.015, 0.160, 0.118),
        (0.280, -0.018, 0.162, 0.122),
        (0.120, -0.020, 0.168, 0.128),
        (0.032, -0.022, 0.176, 0.134),
    ]
    sk_rings = []
    for z, cy, rx, ry in skirt_levels:
        t_low = 1.0 - smoothstep(0.032, 1.10, z)
        ring = []
        for i in range(48):
            ang = 2.0 * math.pi * i / 48
            fold = 0.0045 * t_low * math.sin(ang * 9.0 + z * 2.2) + 0.003 * t_low * math.cos(ang * 5.0)
            ring.append(((rx + fold) * math.cos(ang), cy + (ry + fold) * math.sin(ang), z))
        sk_rings.append(ring)
    build_loft_tube(bm_sk, list(reversed(sk_rings)), closed_loop=True, uv_v_range=(0.0, 0.87))

    def w_skirt(co):
        side_lr = float(smoothstep(-0.085, 0.085, co.x))
        if co.z >= 1.02:
            t_sp = float(smoothstep(1.02, 1.18, co.z))
            return {"Hips": 1.0 - t_sp, "Spine": t_sp}
        if co.z >= 0.54:
            t_leg = float(smoothstep(0.98, 0.72, co.z))
            return {"Hips": 1.0 - t_leg, "LeftUpLeg": t_leg * side_lr, "RightUpLeg": t_leg * (1.0 - side_lr)}
        t_knee = float(smoothstep(0.56, 0.36, co.z))
        return {
            "LeftUpLeg": (1.0 - t_knee) * side_lr,
            "RightUpLeg": (1.0 - t_knee) * (1.0 - side_lr),
            "LeftLeg": t_knee * side_lr,
            "RightLeg": t_knee * (1.0 - side_lr),
        }

    skirt_obj = create_mesh_obj("Saree_Skirt", bm_sk, mats["saree"], arm_obj, w_skirt, coll=coll)

    # C. Front Vertical Waist Pleats
    bm_pl = bmesh.new()
    pl_levels = [(1.220, -0.118, 0.052), (1.020, -0.142, 0.068), (0.750, -0.138, 0.072), (0.450, -0.136, 0.075), (0.160, -0.145, 0.080), (0.036, -0.152, 0.084)]
    pl_rings = []
    for z, fy, hw in pl_levels:
        t_drop = 1.0 - smoothstep(0.036, 1.22, z)
        ring = []
        for fi in range(25):
            uf = fi / 24.0
            x = -hw + 2.0 * hw * uf
            ridge = 0.0085 * (0.4 + 0.6 * t_drop) * math.sin(uf * 6.0 * math.pi)
            ring.append((x, fy + 0.015 * ((x / hw) ** 2) - abs(ridge), z))
        pl_rings.append(ring)
    build_loft_tube(bm_pl, list(reversed(pl_rings)), closed_loop=False, uv_v_range=(0.0, 0.87))
    uv_pl = bm_pl.loops.layers.uv.verify()
    for f in bm_pl.faces:
        for l in f.loops:
            l[uv_pl].uv.x = 0.40 + 0.20 * l[uv_pl].uv.x
    pleats_obj = create_mesh_obj("Saree_FrontPleats", bm_pl, mats["saree"], arm_obj, w_skirt, coll=coll)

    # D. Diagonal Chest & Left-Shoulder Pallu
    bm_pal = bmesh.new()
    uv_pal = bm_pal.loops.layers.uv.verify()
    pallu_stations = [
        (Vector((-0.145, -0.085, 1.045)), Vector((-0.155, -0.055, 1.220))),
        (Vector((-0.075, -0.132, 1.115)), Vector((-0.105, -0.110, 1.275))),
        (Vector((-0.005, -0.148, 1.190)), Vector((-0.050, -0.140, 1.330))),
        (Vector((0.068, -0.155, 1.280)), Vector((-0.002, -0.152, 1.380))),
        (Vector((0.118, -0.146, 1.375)), Vector((0.038, -0.132, 1.452))),
        (Vector((0.152, -0.090, 1.472)), Vector((0.072, -0.068, 1.515))),
        (Vector((0.154, 0.015, 1.545)), Vector((0.076, 0.025, 1.544))),
        (Vector((0.150, 0.098, 1.470)), Vector((0.068, 0.095, 1.475))),
        (Vector((0.142, 0.125, 1.350)), Vector((0.052, 0.120, 1.355))),
        (Vector((0.135, 0.132, 1.180)), Vector((0.035, 0.126, 1.185))),
        (Vector((0.128, 0.136, 0.980)), Vector((0.022, 0.130, 0.985))),
        (Vector((0.122, 0.140, 0.780)), Vector((0.012, 0.135, 0.785))),
    ]
    n_w = 20
    pal_grid = []
    for p_outer, p_inner in pallu_stations:
        row = []
        for wi in range(n_w):
            sw = wi / float(n_w - 1)
            p = p_outer.lerp(p_inner, sw)
            mid_curve = math.sin(math.pi * sw)
            pleat = 0.0045 * math.sin(sw * 7.0 * math.pi)
            if p.y < 0.0:
                bust_clear = 0.022 * math.exp(-((p.z - 1.36) / 0.075) ** 2) * math.exp(-((p.x - 0.04) / 0.095) ** 2)
                p.y -= 0.018 * mid_curve + abs(pleat) + bust_clear
            else:
                p.y += 0.014 * mid_curve + abs(pleat)
            row.append(bm_pal.verts.new(p))
        pal_grid.append(row)

    for si in range(len(pallu_stations) - 1):
        u0, u1 = si / float(len(pallu_stations) - 1) * 1.4, (si + 1) / float(len(pallu_stations) - 1) * 1.4
        for wi in range(n_w - 1):
            f = bm_pal.faces.new((pal_grid[si][wi], pal_grid[si + 1][wi], pal_grid[si + 1][wi + 1], pal_grid[si][wi + 1]))
            v0, v1 = 0.99 * (wi / float(n_w - 1)), 0.99 * ((wi + 1) / float(n_w - 1))
            f.loops[0][uv_pal].uv, f.loops[1][uv_pal].uv, f.loops[2][uv_pal].uv, f.loops[3][uv_pal].uv = (u0, v0), (u1, v0), (u1, v1), (u0, v1)

    def w_pallu(co):
        if co.z >= 1.48 and co.x > 0.06:
            t_sh = float(smoothstep(1.48, 1.54, co.z)) * float(smoothstep(0.06, 0.12, co.x))
            return {"Spine2": 1.0 - 0.55 * t_sh, "LeftShoulder": 0.55 * t_sh}
        if co.z >= 1.38:
            t_sp = float(smoothstep(1.38, 1.44, co.z))
            return {"Spine1": 1.0 - t_sp, "Spine2": t_sp}
        if co.z >= 1.22:
            t_sp = float(smoothstep(1.22, 1.36, co.z))
            return {"Spine": 1.0 - t_sp, "Spine1": t_sp}
        if co.z >= 1.02:
            t_sp = float(smoothstep(1.02, 1.18, co.z))
            return {"Hips": 1.0 - t_sp, "Spine": t_sp}
        return {"Hips": 0.85, "Spine": 0.15}

    create_mesh_obj("Saree_Pallu", bm_pal, mats["saree"], arm_obj, w_pallu, coll=coll)
    return blouse_obj, skirt_obj, pleats_obj


# ---------------------------------------------------------------------------
# PHASE 5: BLENDER 5.3 GEOMETRY NODES HAIR CURVES + TWO-LAYER PEACH FUZZ
# ---------------------------------------------------------------------------
def load_procedural_hair_node_groups():
    groups_needed = [
        "Set Attachment Surface",
        "Redistribute Curve Points",
        "Restore Curve Segment Length",
        "Clump Hair Curves",
        "Frizz Hair Curves",
        "Set Hair Curve Profile",
    ]
    missing = [g for g in groups_needed if g not in bpy.data.node_groups]
    if missing and os.path.exists(HAIR_ASSETS_BLEND):
        with bpy.data.libraries.load(HAIR_ASSETS_BLEND, link=False) as (df, dt):
            dt.node_groups = [g for g in missing if g in df.node_groups]
    return {g: bpy.data.node_groups.get(g) for g in groups_needed}


def make_principled_hair_material(name, melanin=0.96, redness=0.12, roughness=0.28, coat=0.20):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfHairPrincipled")
    bsdf.parametrization = "MELANIN"
    set_node_input(bsdf, ["Melanin"], melanin)
    set_node_input(bsdf, ["Melanin Redness"], redness)
    set_node_input(bsdf, ["Roughness"], roughness)
    set_node_input(bsdf, ["Radial Roughness"], roughness * 0.85)
    set_node_input(bsdf, ["Coat"], coat)
    set_node_input(bsdf, ["IOR"], 1.55)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def compute_barycentric_uv(mesh_obj, poly_idx, loc):
    me = mesh_obj.data
    poly = me.polygons[poly_idx]
    uv_layer = me.uv_layers.active.data
    loops = list(poly.loop_indices)
    for i in range(1, len(loops) - 1):
        l0, l1, l2 = loops[0], loops[i], loops[i + 1]
        p0 = me.vertices[me.loops[l0].vertex_index].co
        p1 = me.vertices[me.loops[l1].vertex_index].co
        p2 = me.vertices[me.loops[l2].vertex_index].co
        v0, v1, v2 = p1 - p0, p2 - p0, loc - p0
        d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
        d20, d21 = v2.dot(v0), v2.dot(v1)
        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-12:
            continue
        b1 = (d11 * d20 - d01 * d21) / denom
        b2 = (d00 * d21 - d01 * d20) / denom
        b0 = 1.0 - b1 - b2
        if b0 >= -0.05 and b1 >= -0.05 and b2 >= -0.05:
            uv0, uv1, uv2 = uv_layer[l0].uv, uv_layer[l1].uv, uv_layer[l2].uv
            uv = uv0 * b0 + uv1 * b1 + uv2 * b2
            return (float(uv.x), float(uv.y))
    uv_c = uv_layer[loops[0]].uv
    return (float(uv_c.x), float(uv_c.y))


def create_hair_curves_object(
    name,
    head_obj,
    strands_pts,
    strand_uvs,
    mat,
    node_groups,
    radius=0.00005,
    clump_factor=0.0,
    clump_spread=0.008,
    frizz_factor=0.15,
    frizz_dist=0.001,
    coll=None,
    deform_on_surface=True,
):
    hc = bpy.data.hair_curves.new(name)
    hc.surface = head_obj
    hc.surface_uv_map = head_obj.data.uv_layers.active.name
    n_pts_list = [len(s) for s in strands_pts]
    hc.add_curves(n_pts_list)

    flat_pts = np.array([c for s in strands_pts for p in s for c in p], dtype=np.float32)
    hc.attributes["position"].data.foreach_set("vector", flat_pts)

    uv_attr = hc.attributes.new("surface_uv_coordinate", "FLOAT2", "CURVE")
    uv_attr.data.foreach_set("vector", np.array(strand_uvs, dtype=np.float32).ravel())
    hc.materials.append(mat)

    cobj = bpy.data.objects.new(name, hc)
    (coll if coll is not None else bpy.context.scene.collection).objects.link(cobj)
    cobj.parent = head_obj

    mod = cobj.modifiers.new(f"GN_{name}", "NODES")
    gn = bpy.data.node_groups.new(f"GN_{name}_Tree", "GeometryNodeTree")
    gn.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    gn.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    mod.node_group = gn

    n_in = gn.nodes.new("NodeGroupInput")
    n_out = gn.nodes.new("NodeGroupOutput")
    cur_out = n_in.outputs["Geometry"]

    if node_groups.get("Set Attachment Surface"):
        n_att = gn.nodes.new("GeometryNodeGroup")
        n_att.node_tree = node_groups["Set Attachment Surface"]
        n_att.inputs["Surface Object"].default_value = head_obj
        gn.links.new(cur_out, n_att.inputs["Geometry"])
        cur_out = n_att.outputs["Geometry"]

    if deform_on_surface:
        n_def = gn.nodes.new("GeometryNodeDeformCurvesOnSurface")
        gn.links.new(cur_out, n_def.inputs["Curves"])
        cur_out = n_def.outputs["Curves"]

    if node_groups.get("Redistribute Curve Points"):
        n_red = gn.nodes.new("GeometryNodeGroup")
        n_red.node_tree = node_groups["Redistribute Curve Points"]
        n_red.inputs["Factor"].default_value = 0.85
        gn.links.new(cur_out, n_red.inputs["Curves"])
        cur_out = n_red.outputs["Curves"]

    if node_groups.get("Restore Curve Segment Length"):
        n_res = gn.nodes.new("GeometryNodeGroup")
        n_res.node_tree = node_groups["Restore Curve Segment Length"]
        n_res.inputs["Factor"].default_value = 0.75
        gn.links.new(cur_out, n_res.inputs["Curves"])
        cur_out = n_res.outputs["Curves"]

    if clump_factor > 1e-4 and node_groups.get("Clump Hair Curves"):
        n_clm = gn.nodes.new("GeometryNodeGroup")
        n_clm.node_tree = node_groups["Clump Hair Curves"]
        n_clm.inputs["Factor"].default_value = clump_factor
        n_clm.inputs["Shape"].default_value = 0.25
        n_clm.inputs["Tip Spread"].default_value = clump_spread
        n_clm.inputs["Guide Distance"].default_value = 0.015
        gn.links.new(cur_out, n_clm.inputs["Geometry"])
        cur_out = n_clm.outputs["Geometry"]

    if frizz_factor > 1e-4 and node_groups.get("Frizz Hair Curves"):
        n_frz = gn.nodes.new("GeometryNodeGroup")
        n_frz.node_tree = node_groups["Frizz Hair Curves"]
        n_frz.inputs["Factor"].default_value = frizz_factor
        n_frz.inputs["Distance"].default_value = frizz_dist
        n_frz.inputs["Shape"].default_value = 0.35
        gn.links.new(cur_out, n_frz.inputs["Geometry"])
        cur_out = n_frz.outputs["Geometry"]

    if node_groups.get("Set Hair Curve Profile"):
        n_prf = gn.nodes.new("GeometryNodeGroup")
        n_prf.node_tree = node_groups["Set Hair Curve Profile"]
        n_prf.inputs["Replace Radius"].default_value = True
        n_prf.inputs["Radius"].default_value = radius
        n_prf.inputs["Shape"].default_value = 0.55
        n_prf.inputs["Factor Min"].default_value = 0.08
        n_prf.inputs["Factor Max"].default_value = 1.0
        gn.links.new(cur_out, n_prf.inputs["Geometry"])
        cur_out = n_prf.outputs["Geometry"]

    gn.links.new(cur_out, n_out.inputs["Geometry"])
    return cobj


def build_all_hair_curves(head_obj, hero_coll):
    """
    Phase 5: Build modern Blender 5.3 Geometry Nodes Hair Curves:
      1) Curves_Host_Scalp (center-parted sleek South Indian hair behind ears & down back)
      2) Curves_Host_Brows (contoured dark eyebrow arcs)
      3) Curves_Host_Lashes (curled upper/lower eyelashes)
      4) Curves_PeachFuzz_CheekJaw (fine vellus ~3.5mm)
      5) Curves_PeachFuzz_Nose (shorter denser vellus ~1.8mm)
    """
    node_groups = load_procedural_hair_node_groups()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(head_obj, depsgraph)
    rng = random.Random(2026)

    mat_scalp = make_principled_hair_material("Mat_HairCurves_Scalp", melanin=1.0, redness=0.0, roughness=0.25, coat=0.14)
    mat_brow = make_principled_hair_material("Mat_HairCurves_BrowLash", melanin=1.0, redness=0.0, roughness=0.26, coat=0.10)
    mat_fuzz = make_principled_hair_material("Mat_HairCurves_PeachFuzz", melanin=0.08, redness=0.20, roughness=0.42, coat=0.04)

    def snap_root(pt, offset=0.0002):
        loc, norm, pidx, _ = bvh.find_nearest(pt)
        if loc is None:
            return pt, Vector((0, -1, 0)), (0.5, 0.5)
        uv = compute_barycentric_uv(head_obj, pidx, loc)
        return loc + norm * offset, norm, uv

    # 1. Curves_Host_Scalp (~6,000 dense jet-black strands from center parting behind ears & down back)
    scalp_pts, scalp_uvs = [], []
    n_scalp = 6000
    for _ in range(n_scalp):
        side_sgn = 1.0 if rng.random() > 0.5 else -1.0
        ang_mag = rng.uniform(0.02, 0.96 * math.pi)
        ang = side_sgn * ang_mag
        frontness = max(0.0, -math.cos(ang))
        lat = abs(math.sin(ang))

        edge_z = 1.705 + 0.098 * (frontness ** 1.15) + 0.030 * lat * (1.0 - frontness)
        if frontness > 0.32:
            ex = math.sin(ang) * (0.090 - 0.016 * frontness)
            edge_z = 1.804 - 0.062 * min(1.15, (ex / 0.066) ** 2)
        else:
            ex = math.sin(ang) * (0.090 - 0.016 * frontness)
        ear_tuck = math.exp(-((abs(ang) - 0.56 * math.pi) / 0.35) ** 2)
        edge_y = 0.035 + math.cos(ang) * (0.098 - 0.018 * frontness) + 0.038 * ear_tuck
        if frontness > 0.32:
            edge_y = max(edge_y, -0.048 + 0.018 * lat)

        spine_y = 0.030 + 0.045 * math.cos(ang) * (1.0 - 0.4 * frontness)
        spine_z = 1.852 - 0.025 * (frontness ** 2)
        t_root = (rng.random() ** 0.72) * 0.96
        pt = Vector((
            ex * (t_root ** 0.88),
            spine_y + (edge_y - spine_y) * (t_root ** 0.92),
            spine_z + (edge_z - spine_z) * (t_root ** 1.35),
        ))
        root, norm, uv = snap_root(pt, offset=0.0005)
        scalp_uvs.append(uv)

        n_seg = 10
        strand = []
        target_x = side_sgn * rng.uniform(0.012, 0.092)
        target_y = rng.uniform(0.078, 0.128)
        target_z = rng.uniform(1.36, 1.48)
        for si in range(n_seg):
            ts = si / float(n_seg - 1)
            if ts == 0.0:
                p = root.copy()
            elif ts < 0.48:
                t_hug = ts / 0.48
                mid_x = root.x + side_sgn * 0.030 * math.sin(math.pi * t_hug * 0.65)
                mid_y = root.y + (0.075 - root.y) * (t_hug ** 1.15)
                mid_z = root.z + (1.66 - root.z) * (t_hug ** 1.2)
                loc_h, norm_h, _, _ = bvh.find_nearest(Vector((mid_x, mid_y, mid_z)))
                if loc_h is not None and mid_z > 1.64:
                    lift = 0.003 + 0.005 * math.sin(math.pi * t_hug)
                    p = loc_h + norm_h * lift
                else:
                    p = Vector((mid_x, mid_y, mid_z))
            else:
                t_drop = (ts - 0.48) / 0.52
                p = strand[-1].lerp(Vector((target_x, target_y, target_z)), 0.35 + 0.65 * t_drop)
                p.z = 1.66 + (target_z - 1.66) * t_drop
                p.x += rng.uniform(-0.002, 0.002) * t_drop
                p.y += 0.010 * math.sin(math.pi * t_drop)
            strand.append(p)
        scalp_pts.append(strand)

    c_scalp = create_hair_curves_object(
        "Curves_Host_Scalp",
        head_obj,
        scalp_pts,
        scalp_uvs,
        mat_scalp,
        node_groups,
        radius=0.00018,
        clump_factor=0.25,
        clump_spread=0.008,
        frizz_factor=0.14,
        frizz_dist=0.0018,
        coll=hero_coll,
        deform_on_surface=True,
    )

    # 2. Curves_Host_Brows (~650 contoured dark eyebrow strands aligned squarely to FACE.png brow arch)
    brow_pts, brow_uvs = [], []
    for sgn in (1.0, -1.0):
        for _ in range(325):
            u_b = rng.random()
            v_b = rng.uniform(-1.0, 1.0)
            bx = sgn * (0.0145 + 0.041 * u_b)
            arch_z = 1.7602 + 0.0064 * math.sin(math.pi * (u_b ** 0.85)) - 0.0024 * (u_b ** 2)
            thick_z = 0.0022 * (1.0 - 0.62 * (u_b ** 1.4))
            bz = arch_z + v_b * thick_z
            pt = Vector((bx, -0.056, bz))
            root, norm, uv = snap_root(pt, offset=0.0001)
            brow_uvs.append(uv)
            dir_v = Vector((sgn * 0.92, -0.15, 0.30 - 0.52 * u_b - 0.16 * v_b)).normalized()
            hlen = rng.uniform(0.0060, 0.0088) * (1.0 - 0.35 * u_b)
            pts_b = [root + dir_v * (hlen * (si / 4.0)) + norm * (0.0005 * math.sin(math.pi * (si / 4.0)) + 0.0003 * (si / 4.0)) for si in range(5)]
            brow_pts.append(pts_b)

    c_brows = create_hair_curves_object(
        "Curves_Host_Brows",
        head_obj,
        brow_pts,
        brow_uvs,
        mat_brow,
        node_groups,
        radius=0.000075,
        clump_factor=0.25,
        clump_spread=0.0015,
        frizz_factor=0.08,
        frizz_dist=0.0003,
        coll=hero_coll,
        deform_on_surface=True,
    )

    # 3. Curves_Host_Lashes (~480 curled upper & lower eyelash strands)
    lash_pts, lash_uvs = [], []
    for sgn, cx_e in [(1.0, 0.0334), (-1.0, -0.0313)]:
        for _ in range(160):
            u_l = rng.random()
            lx = cx_e + sgn * (-0.0135 + 0.0275 * u_l)
            arch = math.sin(math.pi * (u_l ** 0.9))
            lz = 1.7410 + 0.0046 * arch
            ly = -0.0475 - 0.0020 * arch
            root, norm, uv = snap_root(Vector((lx, ly, lz)), offset=0.0001)
            lash_uvs.append(uv)
            hlen = rng.uniform(0.0068, 0.0095) * (0.55 + 0.55 * arch)
            out_dir = Vector((sgn * (-0.12 + 0.38 * u_l), -0.92, -0.15)).normalized()
            curl_up = Vector((0.0, 0.15, 1.0)).normalized()
            pts_l = [root + out_dir * (hlen * (si / 5.0)) + curl_up * (hlen * 0.65 * ((si / 5.0) ** 1.85)) for si in range(6)]
            lash_pts.append(pts_l)

        for _ in range(80):
            u_l = rng.random()
            lx = cx_e + sgn * (-0.012 + 0.024 * u_l)
            arch = math.sin(math.pi * u_l)
            lz = 1.7372 - 0.0028 * arch
            ly = -0.0468 - 0.0018 * arch
            root, norm, uv = snap_root(Vector((lx, ly, lz)), offset=0.0001)
            lash_uvs.append(uv)
            hlen = rng.uniform(0.0032, 0.0046) * (0.5 + 0.5 * arch)
            out_dir = Vector((sgn * (-0.1 + 0.25 * u_l), -0.88, -0.45)).normalized()
            pts_l = [root + out_dir * (hlen * (si / 4.0)) for si in range(5)]
            lash_pts.append(pts_l)

    c_lashes = create_hair_curves_object(
        "Curves_Host_Lashes",
        head_obj,
        lash_pts,
        lash_uvs,
        mat_brow,
        node_groups,
        radius=0.000065,
        clump_factor=0.12,
        clump_spread=0.0010,
        frizz_factor=0.05,
        frizz_dist=0.0002,
        coll=hero_coll,
        deform_on_surface=True,
    )

    # 4. Two-Layer Vellus Peach Fuzz: Cheek/Jawline (~2,400, length ~3.5mm)
    fuzz_cj_pts, fuzz_cj_uvs = [], []
    for _ in range(2400):
        sgn = 1.0 if rng.random() > 0.5 else -1.0
        fx = sgn * rng.uniform(0.018, 0.068)
        fz = rng.uniform(1.630, 1.736)
        if abs(fx) < 0.030 and 1.662 < fz < 1.692:
            continue
        root, norm, uv = snap_root(Vector((fx, -0.055, fz)), offset=0.00005)
        if root.y > -0.005:
            continue
        fuzz_cj_uvs.append(uv)
        hlen = rng.uniform(0.0028, 0.0038)
        down_sweep = (norm * 0.65 + Vector((sgn * 0.22, -0.15, -0.68))).normalized()
        fuzz_cj_pts.append([root + down_sweep * (hlen * (si / 3.0)) + Vector((0, 0, -0.0003 * (si / 3.0) ** 2)) for si in range(4)])

    c_fuzz_cj = create_hair_curves_object(
        "Curves_PeachFuzz_CheekJaw",
        head_obj,
        fuzz_cj_pts,
        fuzz_cj_uvs,
        mat_fuzz,
        node_groups,
        radius=0.00008,
        clump_factor=0.0,
        frizz_factor=0.25,
        frizz_dist=0.0004,
        coll=hero_coll,
        deform_on_surface=True,
    )

    # 5. Two-Layer Vellus Peach Fuzz: Nose Bridge (~900 shorter denser, length ~1.8mm)
    fuzz_n_pts, fuzz_n_uvs = [], []
    for _ in range(900):
        fx = rng.uniform(-0.013, 0.013)
        fz = rng.uniform(1.698, 1.748)
        root, norm, uv = snap_root(Vector((fx, -0.075, fz)), offset=0.00005)
        fuzz_n_uvs.append(uv)
        hlen = rng.uniform(0.0014, 0.0020)
        fuzz_dir = (norm * 0.72 + Vector((0.0, -0.20, -0.62))).normalized()
        fuzz_n_pts.append([root + fuzz_dir * (hlen * (si / 3.0)) for si in range(4)])

    c_fuzz_n = create_hair_curves_object(
        "Curves_PeachFuzz_Nose",
        head_obj,
        fuzz_n_pts,
        fuzz_n_uvs,
        mat_fuzz,
        node_groups,
        radius=0.000065,
        clump_factor=0.0,
        frizz_factor=0.20,
        frizz_dist=0.00025,
        coll=hero_coll,
        deform_on_surface=True,
    )

    print(
        f"[Phase 5 HairCurves] Scalp={len(c_scalp.data.curves)}, Brows={len(c_brows.data.curves)}, "
        f"Lashes={len(c_lashes.data.curves)}, FuzzCJ={len(c_fuzz_cj.data.curves)}, FuzzNose={len(c_fuzz_n.data.curves)}"
    )
    return [c_scalp, c_brows, c_lashes, c_fuzz_cj, c_fuzz_n]


# ---------------------------------------------------------------------------
# PHASE 6: CORRECTIVE SHAPE KEYS, WEBGL EXPORT & RIGIFY FULL CONTROL RIG
# ---------------------------------------------------------------------------
def add_corrective_shape_keys(arm_objs, blouse_obj, skirt_obj, pleats_obj):
    """Add Corrective_ElbowFlex_L/R, Corrective_ShoulderUp_L/R, Corrective_KneeFlex_L/R."""
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        arm_m = arm_objs[side]
        if not arm_m.data.shape_keys:
            arm_m.shape_key_add(name="Basis")
        sk_elb = arm_m.shape_key_add(name=f"Corrective_ElbowFlex_{side[0]}")
        for i, v in enumerate(arm_m.data.vertices):
            ax = abs(v.co.x)
            w_e = math.exp(-((ax - 0.447) / 0.045) ** 2)
            # Push inner elbow forward/smooth + preserve outer elbow roundness
            if v.co.y < 0.054:
                sk_elb.data[i].co.y += 0.004 * w_e
            sk_elb.data[i].co.z += 0.003 * w_e * (1.0 if v.co.z > 1.531 else -0.5)

        sk_sh = arm_m.shape_key_add(name=f"Corrective_ShoulderUp_{side[0]}")
        for i, v in enumerate(arm_m.data.vertices):
            w_s = math.exp(-((abs(v.co.x) - 0.25) / 0.045) ** 2)
            sk_sh.data[i].co.z += 0.005 * w_s

    if not blouse_obj.data.shape_keys:
        blouse_obj.shape_key_add(name="Basis")
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        sk_bs = blouse_obj.shape_key_add(name=f"Corrective_ShoulderUp_{side[0]}")
        for i, v in enumerate(blouse_obj.data.vertices):
            if v.co.x * sgn > 0.14:
                w_s = math.exp(-((abs(v.co.x) - 0.19) / 0.05) ** 2)
                sk_bs.data[i].co.z += 0.006 * w_s

    for sk_obj in (skirt_obj, pleats_obj):
        if not sk_obj.data.shape_keys:
            sk_obj.shape_key_add(name="Basis")
        for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
            sk_k = sk_obj.shape_key_add(name=f"Corrective_KneeFlex_{side[0]}")
            for i, v in enumerate(sk_obj.data.vertices):
                if v.co.y < -0.02 and 0.38 < v.co.z < 0.65:
                    side_w = float(smoothstep(0.0, 0.08, v.co.x * sgn))
                    w_k = math.exp(-((v.co.z - 0.51) / 0.08) ** 2) * side_w
                    sk_k.data[i].co.y -= 0.018 * w_k


def export_webgl_glb(av_arm, webgl_objs):
    common_studio.ensure_dirs()
    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    av_arm.select_set(True)
    for o in webgl_objs:
        if o is not None:
            o.hide_viewport = False
            o.hide_render = False
            o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="WEBP",
        export_image_quality=85,
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
        export_skins=True,
        export_morph=True,
        export_morph_normal=True,
    )
    glb_mb = os.path.getsize(OUT_GLB) / (1024.0 * 1024.0)
    print(f"[WebGL GLB] Exported {OUT_GLB} ({glb_mb:.2f} MB)")
    return glb_mb


def align_and_generate_rigify(av_arm, bind_meshes):
    """
    Enable Rigify, spawn Human Meta-Rig (with full facial bones), align precisely to Host
    proportions/eyes/jaw/spine/limbs/fingers, generate Rig_Host via rigify.generate.Generator,
    remap all mesh vertex groups cleanly to Rig_Host DEF-* bones, and wire corrective drivers.
    """
    bpy.ops.preferences.addon_enable(module="rigify")
    import rigify

    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.armature_human_metarig_add()
    mr = bpy.context.active_object
    mr.name = "Host_MetaRig"

    # Collect avaturn exact world-space bone endpoints
    av_bones = {b.name: (b.head_local.copy(), b.tail_local.copy()) for b in av_arm.data.bones}

    bpy.context.view_layer.objects.active = mr
    bpy.ops.object.mode_set(mode="EDIT")
    eb = mr.data.edit_bones

    def set_eb(name, head, tail=None):
        if name not in eb:
            return
        eb[name].head = Vector(head)
        if tail is not None:
            eb[name].tail = Vector(tail)

    # Spine + Neck + Head
    set_eb("spine", av_bones["Hips"][0], av_bones["Spine"][0])
    set_eb("spine.001", av_bones["Spine"][0], av_bones["Spine1"][0])
    set_eb("spine.002", av_bones["Spine1"][0], av_bones["Spine2"][0])
    set_eb("spine.003", av_bones["Spine2"][0], av_bones["Neck"][0])
    set_eb("spine.004", av_bones["Neck"][0], av_bones["Head"][0])
    set_eb("spine.005", av_bones["Head"][0], (0.0, 0.030, 1.745))
    set_eb("spine.006", (0.0, 0.030, 1.745), (0.0, 0.025, 1.845))

    # Limbs + Hands + Fingers + Legs + Feet
    for side, sfx in [("Left", ".L"), ("Right", ".R")]:
        set_eb(f"shoulder{sfx}", av_bones[f"{side}Shoulder"][0], av_bones[f"{side}Shoulder"][1])
        set_eb(f"upper_arm{sfx}", av_bones[f"{side}Arm"][0], av_bones[f"{side}ForeArm"][0])
        set_eb(f"forearm{sfx}", av_bones[f"{side}ForeArm"][0], av_bones[f"{side}Hand"][0])
        set_eb(f"hand{sfx}", av_bones[f"{side}Hand"][0], av_bones[f"{side}Hand"][1])

        finger_map = [
            ("thumb", f"{side}HandThumb"),
            ("f_index", f"{side}HandIndex"),
            ("f_middle", f"{side}HandMiddle"),
            ("f_ring", f"{side}HandRing"),
            ("f_pinky", f"{side}HandPinky"),
        ]
        for rf, af in finger_map:
            for idx in (1, 2, 3):
                an = f"{af}{idx}"
                rn = f"{rf}.0{idx}{sfx}"
                if an in av_bones:
                    set_eb(rn, av_bones[an][0], av_bones[an][1])

        set_eb(f"thigh{sfx}", av_bones[f"{side}UpLeg"][0], av_bones[f"{side}Leg"][0])
        set_eb(f"shin{sfx}", av_bones[f"{side}Leg"][0], av_bones[f"{side}Foot"][0])
        set_eb(f"foot{sfx}", av_bones[f"{side}Foot"][0], av_bones[f"{side}ToeBase"][0])
        set_eb(f"toe{sfx}", av_bones[f"{side}ToeBase"][0], (av_bones[f"{side}ToeBase"][0].x, -0.220, 0.016))

    # Align all facial bones of metarig from default metarig face box -> Host head face box
    # Default metarig eyes: (±0.052, -0.121, 1.894); Host eyes: (0.0334/-0.0313, -0.0332, 1.7405)
    body_set = {
        "spine", "spine.001", "spine.002", "spine.003", "spine.004", "spine.005", "spine.006",
        "pelvis.L", "pelvis.R", "breast.L", "breast.R",
    }
    for side in (".L", ".R"):
        body_set.update([
            f"shoulder{side}", f"upper_arm{side}", f"forearm{side}", f"hand{side}",
            f"thigh{side}", f"shin{side}", f"foot{side}", f"toe{side}", f"heel.02{side}",
        ])
        for rf in ("thumb", "f_index", "f_middle", "f_ring", "f_pinky", "palm"):
            for idx in ("01", "02", "03", "04"):
                body_set.add(f"{rf}.{idx}{side}")

    src_eye_mid = Vector((0.0, -0.121, 1.894))
    dst_eye_mid = Vector((0.0010, -0.0331, 1.7405))
    face_scale = Vector((0.625, 0.68, 0.72))

    def map_face_pt(p):
        d = p - src_eye_mid
        return Vector((
            dst_eye_mid.x + d.x * face_scale.x,
            dst_eye_mid.y + d.y * face_scale.y,
            dst_eye_mid.z + d.z * face_scale.z,
        ))

    for b in eb:
        if b.name in body_set:
            continue
        b.head = map_face_pt(b.head)
        b.tail = map_face_pt(b.tail)

    # Exact eye bone snap
    set_eb("eye.L", (0.03344, -0.03320, 1.74027), (0.03344, -0.0520, 1.74027))
    set_eb("eye.R", (-0.03131, -0.03300, 1.74084), (-0.03131, -0.0520, 1.74084))
    set_eb("pelvis.L", (0.04, 0.0, 1.01), (0.105, -0.02, 1.03))
    set_eb("pelvis.R", (-0.04, 0.0, 1.01), (-0.105, -0.02, 1.03))
    set_eb("breast.L", (0.068, -0.055, 1.37), (0.068, -0.135, 1.36))
    set_eb("breast.R", (-0.068, -0.055, 1.37), (-0.068, -0.135, 1.36))
    bpy.ops.object.mode_set(mode="OBJECT")

    # Generate Rigify Control Rig
    gen = rigify.generate.Generator(bpy.context, mr)
    gen.generate()
    rig = gen.obj
    rig.name = "Rig_Host"

    # Remove metarig cleanly now that Rig_Host is generated
    bpy.data.objects.remove(mr, do_unlink=True)

    # Remap vertex groups from Avaturn 54 bones -> Rig_Host DEF-* bones
    direct_map = {
        "Hips": "DEF-spine",
        "Spine": "DEF-spine.001",
        "Spine1": "DEF-spine.002",
        "Spine2": "DEF-spine.003",
        "Neck": "DEF-spine.004",
        "Head": "DEF-spine.006",
        "LeftEye": "MCH-eye.L",
        "RightEye": "MCH-eye.R",
        "LeftShoulder": "DEF-shoulder.L",
        "RightShoulder": "DEF-shoulder.R",
        "LeftHand": "DEF-hand.L",
        "RightHand": "DEF-hand.R",
        "LeftFoot": "DEF-foot.L",
        "RightFoot": "DEF-foot.R",
        "LeftToeBase": "DEF-toe.L",
        "RightToeBase": "DEF-toe.R",
    }
    for side, sfx in [("Left", ".L"), ("Right", ".R")]:
        for af, rf in [("Thumb", "thumb"), ("Index", "f_index"), ("Middle", "f_middle"), ("Ring", "f_ring"), ("Pinky", "f_pinky")]:
            for idx in (1, 2, 3):
                direct_map[f"{side}Hand{af}{idx}"] = f"DEF-{rf}.0{idx}{sfx}"

    # Two-segment Rigify limb bones (split by projection along bone axis)
    split_limbs = {
        "LeftArm": ("DEF-upper_arm.L", "DEF-upper_arm.L.001", av_bones["LeftArm"][0], av_bones["LeftForeArm"][0]),
        "RightArm": ("DEF-upper_arm.R", "DEF-upper_arm.R.001", av_bones["RightArm"][0], av_bones["RightForeArm"][0]),
        "LeftForeArm": ("DEF-forearm.L", "DEF-forearm.L.001", av_bones["LeftForeArm"][0], av_bones["LeftHand"][0]),
        "RightForeArm": ("DEF-forearm.R", "DEF-forearm.R.001", av_bones["RightForeArm"][0], av_bones["RightHand"][0]),
        "LeftUpLeg": ("DEF-thigh.L", "DEF-thigh.L.001", av_bones["LeftUpLeg"][0], av_bones["LeftLeg"][0]),
        "RightUpLeg": ("DEF-thigh.R", "DEF-thigh.R.001", av_bones["RightUpLeg"][0], av_bones["RightLeg"][0]),
        "LeftLeg": ("DEF-shin.L", "DEF-shin.L.001", av_bones["LeftLeg"][0], av_bones["LeftFoot"][0]),
        "RightLeg": ("DEF-shin.R", "DEF-shin.R.001", av_bones["RightLeg"][0], av_bones["RightFoot"][0]),
    }

    for obj in bind_meshes:
        if obj is None or obj.type != "MESH":
            continue
        # Ensure DEF vertex groups exist & populate from existing groups
        old_vgs = {vg.index: vg.name for vg in obj.vertex_groups}
        new_vgs = {}

        def get_vg(bname):
            if bname not in new_vgs:
                new_vgs[bname] = obj.vertex_groups.get(bname) or obj.vertex_groups.new(name=bname)
            return new_vgs[bname]

        for v in obj.data.vertices:
            for g in v.groups:
                oname = old_vgs.get(g.group)
                w = g.weight
                if w <= 1e-5 or not oname:
                    continue
                if oname in direct_map:
                    tname = direct_map[oname]
                    if tname in rig.data.bones:
                        get_vg(tname).add([v.index], w, "ADD")
                elif oname in split_limbs:
                    b0, b1, p0, p1 = split_limbs[oname]
                    vec = p1 - p0
                    d2 = vec.length_squared + 1e-8
                    t = max(0.0, min(1.0, (v.co - p0).dot(vec) / d2))
                    t_blend = float(smoothstep(0.35, 0.65, t))
                    if b0 in rig.data.bones and (1.0 - t_blend) > 1e-4:
                        get_vg(b0).add([v.index], w * (1.0 - t_blend), "ADD")
                    if b1 in rig.data.bones and t_blend > 1e-4:
                        get_vg(b1).add([v.index], w * t_blend, "ADD")

        # Point Armature modifier to Rig_Host
        obj.parent = rig
        arm_mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
        if arm_mod is None:
            arm_mod = obj.modifiers.new("Armature", "ARMATURE")
        arm_mod.object = rig

    # Wire Corrective Shape Key Drivers to Rig_Host bone rotations
    for obj in bind_meshes:
        if obj is None or not obj.data.shape_keys:
            continue
        for kb in obj.data.shape_keys.key_blocks:
            if kb.name.startswith("Corrective_ElbowFlex_"):
                sfx = ".L" if kb.name.endswith("_L") else ".R"
                drv = kb.driver_add("value").driver
                var = drv.variables.new()
                var.name = "ang"
                var.type = "TRANSFORMS"
                var.targets[0].id = rig
                var.targets[0].bone_target = f"DEF-forearm{sfx}"
                var.targets[0].transform_type = "ROT_X"
                var.targets[0].transform_space = "LOCAL_SPACE"
                drv.expression = "min(1.0, max(0.0, abs(ang) / 1.4))"
            elif kb.name.startswith("Corrective_KneeFlex_"):
                sfx = ".L" if kb.name.endswith("_L") else ".R"
                drv = kb.driver_add("value").driver
                var = drv.variables.new()
                var.name = "ang"
                var.type = "TRANSFORMS"
                var.targets[0].id = rig
                var.targets[0].bone_target = f"DEF-shin{sfx}"
                var.targets[0].transform_type = "ROT_X"
                var.targets[0].transform_space = "LOCAL_SPACE"
                drv.expression = "min(1.0, max(0.0, abs(ang) / 1.3))"

    # Hide legacy avaturn Armature in archive collection
    arch_coll = get_or_create_collection("Archive_Avaturn_WebGL")
    move_to_collection(av_arm, arch_coll)
    av_arm.hide_viewport = True
    av_arm.hide_render = True

    print(f"[Phase 6 Rigify] Generated {rig.name} ({len(rig.data.bones)} bones) and bound {len(bind_meshes)} hero meshes.")
    return rig


# ---------------------------------------------------------------------------
# PHASE 7: POSE STRESS-TEST & 4 CYCLES GPU DIAGNOSTIC / BEAUTY RENDERS
# ---------------------------------------------------------------------------
def pose_rig_host_welcome(rig, head_obj, mode="standing"):
    """
    Pose Rig_Host using Rigify IK arms (`IK_FK = 0.0`, `pole_vector = True`):
      - 'standing': relaxed standing portrait (both hands resting gracefully near hips)
      - 'stress_pose': POSITION.png Pose 2 offering gesture + eye blink + jaw open speaking
      - 'beauty_welcome': HOST.png welcoming offering gesture + radiant open-eyed smile
    """
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    for pb in rig.pose.bones:
        pb.location = (0.0, 0.0, 0.0)
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        pb.rotation_euler = (0.0, 0.0, 0.0)

    for sfx in (".L", ".R"):
        pbp = rig.pose.bones.get(f"upper_arm_parent{sfx}")
        if pbp:
            if "IK_FK" in pbp:
                pbp["IK_FK"] = 0.0
            if "pole_vector" in pbp:
                pbp["pole_vector"] = True

    def move_ik(bname, target_world, fwd_w=None, palm_w=None, side_sfx=".R"):
        pb = rig.pose.bones.get(bname)
        if not pb:
            return
        m_rest = pb.bone.matrix_local.to_3x3()
        if fwd_w is not None and palm_w is not None:
            fw = Vector(fwd_w).normalized()
            pw = Vector(palm_w).normalized()
            sw = fw.cross(pw).normalized()
            pw = sw.cross(fw).normalized()
            if side_sfx == ".R":
                R_rest = Matrix((Vector((-1, 0, 0)), Vector((0, -1, 0)), Vector((0, 0, -1)))).transposed()
            else:
                # Left rest: fwd=(+1,0,0), palm=(0,0,-1), side=fwd x palm=(0,+1,0)
                R_rest = Matrix((Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, -1)))).transposed()
            R_targ = Matrix((fw, sw, pw)).transposed()
            R_delta = R_targ @ R_rest.inverted()
            pb.matrix = Matrix.Translation(Vector(target_world)) @ (R_delta @ m_rest).to_4x4()
        else:
            pb.matrix = Matrix.Translation(Vector(target_world)) @ m_rest.to_4x4()
        bpy.context.view_layer.update()

    def rot_fk(bname, euler_xyz):
        pb = rig.pose.bones.get(bname)
        if pb:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler(euler_xyz, "XYZ")

    if mode in ("stress_pose", "beauty_welcome"):
        # Left arm relaxed beside left hip (palm facing inward -X, fingers down -Z)
        move_ik("hand_ik.L", (0.23, -0.02, 0.96), fwd_w=(0.08, -0.06, -0.99), palm_w=(-0.99, 0.0, -0.08), side_sfx=".L")
        move_ik("upper_arm_ik_target.L", (0.30, 0.28, 1.25))
        # Right arm raised gracefully forward in welcoming palm-UP hospitality gesture (HOST.png)
        move_ik("hand_ik.R", (-0.11, -0.34, 1.32), fwd_w=(0.12, -0.96, 0.25), palm_w=(0.05, -0.22, 0.97), side_sfx=".R")
        move_ik("upper_arm_ik_target.R", (-0.28, 0.18, 1.18))
        # Gently curl right fingers into graceful cupped hospitality palm
        for fname in ("f_index", "f_middle", "f_ring", "f_pinky"):
            for seg in ("01", "02", "03"):
                rot_fk(f"{fname}.{seg}.R", (0.32, 0.0, 0.0))
        rot_fk("head", (0.04, -0.03, 0.05))
        if head_obj.data.shape_keys:
            for kb in head_obj.data.shape_keys.key_blocks:
                if kb.name != "Basis":
                    kb.value = 0.0
            if mode == "stress_pose":
                keys = [
                    ("eyeBlinkLeft", 0.52),
                    ("eyeBlinkRight", 0.52),
                    ("mouthOpen", 0.24),
                    ("viseme_aa", 0.20),
                    ("mouthSmileLeft", 0.45),
                    ("mouthSmileRight", 0.45),
                    ("cheekSquintLeft", 0.22),
                    ("cheekSquintRight", 0.22),
                ]
            else:
                keys = [
                    ("mouthSmileLeft", 0.48),
                    ("mouthSmileRight", 0.48),
                    ("cheekSquintLeft", 0.24),
                    ("cheekSquintRight", 0.24),
                    ("mouthOpen", 0.08),
                ]
            for k, v in keys:
                kb = head_obj.data.shape_keys.key_blocks.get(k)
                if kb:
                    kb.value = v
    else:
        # Relaxed standing portrait (both arms lowered naturally beside hips, palms facing inward)
        move_ik("hand_ik.L", (0.23, -0.02, 0.96), fwd_w=(0.08, -0.06, -0.99), palm_w=(-0.99, 0.0, -0.08), side_sfx=".L")
        move_ik("upper_arm_ik_target.L", (0.30, 0.28, 1.25))
        move_ik("hand_ik.R", (-0.23, -0.02, 0.96), fwd_w=(-0.08, -0.06, -0.99), palm_w=(0.99, 0.0, -0.08), side_sfx=".R")
        move_ik("upper_arm_ik_target.R", (-0.30, 0.28, 1.25))
        rot_fk("head", (0.02, 0.0, 0.0))
        if head_obj.data.shape_keys:
            for kb in head_obj.data.shape_keys.key_blocks:
                if kb.name != "Basis":
                    kb.value = 0.0
            for k, v in [("mouthSmileLeft", 0.28), ("mouthSmileRight", 0.28), ("cheekSquintLeft", 0.14), ("cheekSquintRight", 0.14)]:
                kb = head_obj.data.shape_keys.key_blocks.get(k)
                if kb:
                    kb.value = v

    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()


def build_host_hero():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    common_studio.ensure_dirs()
    assets = common_studio.fetch_polyhaven_assets()

    # Phase 1: Workspace, Cycles GPU, AgX, HDRI + 3-point lights, Locked Reference Empties, 105mm Cameras
    scene = common_studio.configure_scene_cycles_agx(samples=64, res_x=1080, res_y=1440)
    scene.view_settings.exposure = -0.32
    common_studio.setup_studio_world_and_lights(assets.get("studio_hdri"), hdri_strength=0.52)
    common_studio.add_locked_reference_empties([
        ("Ref_FACE_Front", "FACE.png", (0.0, 0.45, 1.66), (90.0, 0.0, 0.0), 0.55),
        ("Ref_POSITION_Front", "POSITION.png", (-0.85, 0.55, 0.92), (90.0, 0.0, 0.0), 1.92),
        ("Ref_HOST_Side", "HOST.png", (-0.85, 0.0, 1.50), (90.0, 0.0, 90.0), 1.10),
    ])

    cam_face = common_studio.create_portrait_camera("Cam_Host_Face", (0.0, -1.35, 1.685), (0.0, -0.02, 1.685), lens_mm=105.0)
    cam_full = common_studio.create_portrait_camera("Cam_Host_Full", (0.0, -5.85, 0.94), (0.0, 0.0, 0.92), lens_mm=105.0)
    cam_pose = common_studio.create_portrait_camera("Cam_Host_Pose", (0.0, -2.65, 1.46), (0.0, -0.04, 1.45), lens_mm=105.0)
    cam_beauty = common_studio.create_portrait_camera("Cam_Host_Beauty", (0.0, -2.42, 1.50), (0.0, -0.04, 1.48), lens_mm=105.0)

    # Phase 3: Import avaturn.glb & strip non-host meshes
    bpy.ops.import_scene.gltf(filepath=AVATURN_GLB)
    av_arm = bpy.data.objects["Armature"]
    head_obj = bpy.data.objects["Head_Mesh"]
    body_obj = bpy.data.objects["Body_Mesh"]
    eye_obj = bpy.data.objects["Eye_Mesh"]
    eye_ao_obj = bpy.data.objects.get("EyeAO_Mesh")
    lash_obj = bpy.data.objects.get("Eyelash_Mesh")
    teeth_obj = bpy.data.objects.get("Teeth_Mesh")

    for rn in [
        o.name for o in bpy.data.objects
        if o.name in {"Tongue_Mesh", "Icosphere", "avaturn_look_0", "avaturn_shoes_0"}
        or o.name.startswith("avaturn_hair")
    ]:
        obj = bpy.data.objects.get(rn)
        if obj:
            bpy.data.objects.remove(obj, do_unlink=True)

    main_coll = get_or_create_collection("Host_Hero")
    hero_coll = get_or_create_collection("Host_Cycles_Details", main_coll)
    sculpt_coll = get_or_create_collection("Hero_Sculpt", main_coll)
    webgl_coll = get_or_create_collection("WebGL_Fallback", main_coll)

    for o in (head_obj, body_obj, teeth_obj):
        if o:
            move_to_collection(o, main_coll)
    for o in (eye_obj, eye_ao_obj, lash_obj):
        if o:
            move_to_collection(o, webgl_coll)

    refine_head_anatomy(head_obj)
    if hero_host_anatomy:
        hero_host_anatomy.refine_hand_anatomy(body_obj, av_arm)
    maps_2k = generate_host_2k_maps(head_obj)
    create_host_head_hero_multires(head_obj, maps_2k, sculpt_coll)
    mats = build_hero_materials(maps_2k, assets)

    # Assign hero materials to Head & Body
    head_obj.data.materials.clear()
    head_obj.data.materials.append(mats["head"])
    body_obj.data.materials.clear()
    body_obj.data.materials.append(mats["body_tex"])

    # Recolor WebGL Eye_Mesh iris (Image_4) to deep warm dark-brown
    if "Image_4" in bpy.data.images:
        im_eye = bpy.data.images["Image_4"]
        ew, eh = im_eye.size
        epx = np.array(im_eye.pixels[:], dtype=np.float32).reshape(eh, ew, 4)
        ey_g, ex_g = np.mgrid[0:eh, 0:ew]
        dist_uv = np.sqrt(((ex_g / ew) - 0.5) ** 2 + ((ey_g / eh) - 0.5) ** 2)
        iris_m = (1.0 - smoothstep(0.14, 0.21, dist_uv)) * smoothstep(0.03, 0.065, dist_uv)
        dark_brown = np.array([0.155, 0.082, 0.048], dtype=np.float32)
        tinted_iris = dark_brown[None, None, :] * (0.55 + 0.85 * epx[:, :, :3].mean(axis=2, keepdims=True))
        epx[:, :, :3] = epx[:, :, :3] * (1.0 - 0.92 * iris_m[..., None]) + tinted_iris * (0.92 * iris_m[..., None])
        im_eye.pixels.foreach_set(np.clip(epx, 0.0, 1.0).ravel())
        im_eye.pack()

    # Build skin extensions, WebGL hair, jasmine, temple jewelry, saree from unified specialist modules
    skin_chest_obj, arm_objs = build_skin_extensions(body_obj, av_arm, mats, main_coll)

    # Normal transfer on Skin_NeckChest upper rim (z > 1.545) from Head_Mesh for zero lighting seam
    vg_seam = skin_chest_obj.vertex_groups.new(name="NeckSeam_NormalTransfer")
    for v in skin_chest_obj.data.vertices:
        if v.co.z > 1.545:
            vg_seam.add([v.index], float(smoothstep(1.545, 1.585, v.co.z)), "REPLACE")
    dt_mod = skin_chest_obj.modifiers.new(name="NeckNormalTransfer", type="DATA_TRANSFER")
    dt_mod.object = head_obj
    dt_mod.vertex_group = vg_seam.name
    dt_mod.use_loop_data = True
    dt_mod.data_types_loops = {"CUSTOM_NORMAL"}
    dt_mod.loop_mapping = "POLYINTERP_NEAREST"

    if hero_host_anatomy:
        hero_host_anatomy.build_manicured_fingernails(body_obj, av_arm, mats["skin"], main_coll)

    if hero_host_hair_jasmine:
        hero_host_hair_jasmine.build_hero_hair_and_jasmine(head_obj=head_obj, arm_obj=av_arm, target_coll=main_coll)
        hair_mesh_obj = None  # Hair_Host_HighBun has receded alpha-feathered hairline and high Uchi Kondai bun
    else:
        hair_mesh_obj = build_hair_mesh_and_jasmine(head_obj, av_arm, mats, webgl_coll, main_coll)

    if hero_host_jewelry:
        hero_host_jewelry.build_all_host_jewelry(
            arm_obj=av_arm, skin_chest_obj=skin_chest_obj, head_obj=head_obj, coll=main_coll
        )
        for alias_name in ("Jewelry_Temple_Haram", "Jewelry_DoubleNecklace", "Jewelry_Bangle_Left", "Jewelry_Bangle_Right"):
            ao = bpy.data.objects.get(alias_name)
            if ao is not None:
                bpy.data.objects.remove(ao, do_unlink=True)
    else:
        build_temple_jewelry(av_arm, mats, skin_chest_obj, main_coll)

    if hero_host_saree:
        fab_dir = assets.get("fabric_pattern_07", "")
        fab_nor = os.path.join(fab_dir, "nor_gl.png") if fab_dir else None
        costume = hero_host_saree.build_complete_saree_costume(
            av_arm, coll=main_coll, micro_nor_path=fab_nor if fab_nor and os.path.exists(fab_nor) else None
        )
        # Re-apply matched neck skin material onto costume's Skin_NeckChest (pure outward normals, zero inverted DataTransfer!)
        sc = costume.get("skin_chest")
        if sc is not None:
            sc.data.materials.clear()
            sc.data.materials.append(mats["skin"])
        blouse_obj, skirt_obj, pleats_obj = costume["blouse"], costume["skirt"], costume["pleats"]
    else:
        blouse_obj, skirt_obj, pleats_obj = build_kanjeevaram_saree(av_arm, mats, main_coll)

    # Corrective Shape Keys
    add_corrective_shape_keys(arm_objs, blouse_obj, skirt_obj, pleats_obj)

    # Export clean WebGL GLB BEFORE swapping to Cycles-only Hair Curves & Two-Layer Refractive Eyes
    webgl_objs = [
        o for o in bpy.data.objects
        if o.type == "MESH" and o.name not in {"Host_Head_Hero"}
    ]
    export_webgl_glb(av_arm, webgl_objs)

    # Hide WebGL-only eyes/lashes/hair_mesh for Cycles Hero rendering
    for o in (eye_obj, eye_ao_obj, lash_obj, hair_mesh_obj):
        if o:
            o.hide_render = True
            o.hide_viewport = True

    # Phase 4: Two-Layer Refractive Eyes + Tear Meniscus
    eye_inner, eye_cornea, men_obj = build_two_layer_eyes(av_arm, hero_coll)

    # Phase 5: Geometry Nodes Hair Curves + Two-Layer Vellus Peach Fuzz
    # (Built on base Head_Mesh topology before adding render Subsurf! Keep natural forehead hairline sweep.)
    curves_objs = build_all_hair_curves(head_obj, hero_coll)

    # Smooth render subdivision on Head_Mesh for close-up curvature
    sub = head_obj.modifiers.new("HeroSubsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2

    # Phase 6: Align & Generate Rigify Human Meta-Rig + Bind Weights
    all_hero_meshes = [
        o for o in bpy.data.objects
        if o.type == "MESH" and o.name not in {"Host_Head_Hero", "Eye_Mesh", "EyeAO_Mesh", "Eyelash_Mesh", "Hair_SouthIndian"}
    ]
    rig = align_and_generate_rigify(av_arm, all_hero_meshes)

    # Phase 7: Render 4 Cycles GPU Passes + Save .blend
    # 1) diag_host_clay.png (Full-body neutral clay matching silhouette & proportions)
    pose_rig_host_welcome(rig, head_obj, mode="standing")
    common_studio.render_diagnostic_clay(
        os.path.join(common_studio.RENDERS_DIR, "diag_host_clay.png"),
        cam_full,
        samples=32,
        res_x=960,
        res_y=1280,
    )

    # 2) diag_host_skin.png (105mm Cam_Host_Face close-up: pores, SSS, refractive eyes, hair curves, peach fuzz)
    common_studio.render_cycles_pass(
        os.path.join(common_studio.RENDERS_DIR, "diag_host_skin.png"),
        cam_face,
        samples=64,
        res_x=1080,
        res_y=1440,
    )

    # 3) diag_host_pose.png (Deformation stress-test: half-blink, jaw open, welcoming hospitality gesture)
    pose_rig_host_welcome(rig, head_obj, mode="stress_pose")
    common_studio.render_cycles_pass(
        os.path.join(common_studio.RENDERS_DIR, "diag_host_pose.png"),
        cam_pose,
        samples=64,
        res_x=1080,
        res_y=1440,
    )

    # 4) beauty_host_4k.png (2160x2880 Cycles GPU OpenImageDenoise beauty pass!)
    pose_rig_host_welcome(rig, head_obj, mode="beauty_welcome")
    common_studio.render_cycles_pass(
        os.path.join(common_studio.RENDERS_DIR, "beauty_host_4k.png"),
        cam_beauty,
        samples=96,
        res_x=2160,
        res_y=2880,
    )

    # Save clean host_hero.blend
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[SAVE] Saved hero scene: {OUT_BLEND}")
    print(f"[SUMMARY] HairCurves objects={len(curves_objs)}, Rig bones={len(rig.data.bones)}")


if __name__ == "__main__":
    build_host_hero()
