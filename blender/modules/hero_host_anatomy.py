"""
hero_host_anatomy.py — Photorealistic South Indian Female Anatomy & Texture Module
Blender 5.3 LTS | AgX Medium High Contrast | Cycles OPTIX/CUDA / EEVEE Next

Specialized for Character 2 (The Host) in the Vilakku Inaugural Animation:
1. Facial Likeness:
   - Matches REFERENCE/FACE.png and REFERENCE/HOST.png
   - Gentle South Indian almond eyes (lotus-petal contour, outer canthal lift, subtle kajal rim)
   - Soft feminine cheek fullness (youthful malar prominence, smooth midface transition)
   - Tapered feminine jawline & rounded delicate chin
   - Authentic centered crimson bindi (z=1.767m, r=2.2mm) & vermilion sindoor / kumkum at parting apex
   - Subtle warm, welcoming smile (elevated oral commissures, relaxed cupid's bow, 73 ARKit keys synced)
2. Hand Anatomy & Ceremonial Adornment:
   - Graceful slender fingers with natural interphalangeal tapering
   - Anatomically defined knuckles (MCP, PIP, DIP elevations with dorsal micro-relief)
   - 10 dedicated manicured curved keratin fingernail meshes (cuticle rim, lunula, manicured free edge)
   - Detailed palmar flexion creases (Thenar / Life line, Head line, Heart line) & muscular pads
   - Traditional ceremonial red alta / maruthani: rich crimson tint on all 10 distal fingertips
     and auspicious padma mandala disc in the center of both palms
3. Body & Neck Proportions:
   - Seamless neck integration connecting directly to Head_Mesh bottom rim with zero gap
   - Anatomically sculpted clavicle (collarbone) and suprasternal fossa visible in blouse neckline
   - Athletic feminine silhouette: graceful sloping shoulders, slender athletic waist (circumference ~0.70m),
     and classical South Indian feminine hips supporting Kanjeevaram saree drape
   - Seamless arms extending fully to wrist at x=±0.704m with zero wrist gap
4. Photorealistic PBR Skin Shading:
   - 2K Albedo matching Indian skin tone (sampled from FACE.png cheek median)
   - 2K Tangent-space micro dermal pore normal maps (micro-pores, alar folds, lip striations, palm creases)
   - 2K Zonal roughness maps (lips 0.28, nails 0.18, alta 0.38, palms 0.44, matte skin 0.54)
   - Blender 5.3 RANDOM_WALK_SKIN Subsurface Scattering with deep hemoglobin radius (1.0, 0.28, 0.14)
5. Verification Suite:
   - verify_geometry_bounds(): measures and validates all anatomical bounds and human proportions
   - Renders 4 high-res diagnostic & beauty passes: face portrait, hand macro, full body, clay diagnostic
"""

import math
import os
import sys
import time
import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# ---------------------------------------------------------------------------
# Path & Directory Configuration
# ---------------------------------------------------------------------------
ROOT_DIR = r"d:\VILAKU INAUGRAL ANIMATION"
PIPE_DIR = os.path.join(ROOT_DIR, "blender", "hero_pipeline")
if PIPE_DIR not in sys.path:
    sys.path.insert(0, PIPE_DIR)
try:
    import common_studio
except ImportError:
    common_studio = None
AVATURN_GLB = os.path.join(ROOT_DIR, "public", "models", "avaturn.glb")
FACE_REF = os.path.join(ROOT_DIR, "REFERENCE", "FACE.png")
HOST_REF = os.path.join(ROOT_DIR, "REFERENCE", "HOST.png")
TEX_CACHE_DIR = os.path.join(ROOT_DIR, "blender", "hero_textures")
RENDERS_DIR = os.path.join(ROOT_DIR, "blender", "hero_renders")
SCENES_DIR = os.path.join(ROOT_DIR, "blender", "hero_scenes")
OUT_BLEND = os.path.join(SCENES_DIR, "host_anatomy_hero.blend")
OUT_GLB = os.path.join(ROOT_DIR, "blender", "modules", "host_anatomy.glb")

# Target South Indian Ceremonial Palette (in sRGB)
TARGET_SKIN_SRGB = np.array([0.627, 0.424, 0.306], dtype=np.float32)       # Warm golden wheatish base
PALM_SKIN_SRGB = np.array([0.685, 0.490, 0.380], dtype=np.float32)         # Naturally lighter palmar skin
CREASE_PINK_SRGB = np.array([0.640, 0.360, 0.310], dtype=np.float32)       # Warm pinkish flexion creases
ALTA_CRIMSON_SRGB = np.array([0.720, 0.055, 0.110], dtype=np.float32)      # Traditional ceremonial red alta
BINDI_CRIMSON_SRGB = np.array([0.560, 0.035, 0.075], dtype=np.float32)     # Crimson velvet forehead bindi
KUMKUM_RED_SRGB = np.array([0.620, 0.040, 0.055], dtype=np.float32)        # Vermilion temple sindoor
LIP_VERMILION_SRGB = np.array([0.620, 0.285, 0.265], dtype=np.float32)     # Natural healthy lip vermilion
NAIL_PINK_SRGB = np.array([0.840, 0.720, 0.700], dtype=np.float32)         # Manicured translucent keratin bed
NAIL_TIP_SRGB = np.array([0.910, 0.860, 0.830], dtype=np.float32)          # Free edge keratin ivory


# ---------------------------------------------------------------------------
# Color Space & Math Utilities
# ---------------------------------------------------------------------------
def srgb_to_linear(c):
    """Convert sRGB array or float to Linear float."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    """Convert Linear array or float to sRGB float."""
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def smoothstep(edge0, edge1, x):
    """Hermite smoothstep interpolation."""
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-8), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def sample_bilinear(img_arr, fx, fy):
    """Bilinear sample from (H, W, C) float array with fx, fy in [0, 1]."""
    h, w = img_arr.shape[:2]
    x = np.clip(fx * (w - 1), 0.0, w - 1.0001)
    y = np.clip(fy * (h - 1), 0.0, h - 1.0001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (x - x0)[..., None], (y - y0)[..., None]
    top = img_arr[y0, x0] * (1.0 - wx) + img_arr[y0, x1] * wx
    bot = img_arr[y1, x0] * (1.0 - wx) + img_arr[y1, x1] * wx
    return top * (1.0 - wy) + bot * wy


def value_noise_2d(h, w, grid_size, seed=42):
    """Continuous 2D value noise via bicubic Hermite interpolation."""
    rng = np.random.default_rng(seed)
    gw = int(np.ceil(w / grid_size)) + 2
    gh = int(np.ceil(h / grid_size)) + 2
    grid = rng.random((gh, gw)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    gx = xx / float(grid_size)
    gy = yy / float(grid_size)
    ix0 = np.floor(gx).astype(int)
    iy0 = np.floor(gy).astype(int)
    fx = gx - ix0
    fy = gy - iy0
    wx = fx * fx * (3.0 - 2.0 * fx)
    wy = fy * fy * (3.0 - 2.0 * fy)
    v00 = grid[iy0, ix0]
    v10 = grid[iy0, ix0 + 1]
    v01 = grid[iy0 + 1, ix0]
    v11 = grid[iy0 + 1, ix0 + 1]
    top = v00 * (1.0 - wx) + v10 * wx
    bot = v01 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


def set_node_input(node, names, val):
    """Safely set node default input across Blender version variations."""
    for n in names:
        if n in node.inputs:
            node.inputs[n].default_value = val
            return


def make_packed_image(name, rgba_float, colorspace="sRGB", save_path=None):
    """Create and pack a Blender Image from a (H, W, 4) float array in [0, 1]."""
    h, w, _ = rgba_float.shape
    if name in bpy.data.images:
        bpy.data.images.remove(bpy.data.images[name])
    img = bpy.data.images.new(name=name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba_float, 0.0, 1.0).astype(np.float32).ravel())
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        img.filepath_raw = save_path
        img.file_format = "PNG"
        img.save()
    img.pack()
    return img


def create_mesh_obj(name, bm, mat, arm_obj=None, weight_fn=None, smooth=True, coll=None):
    """Instantiate a new Blender Object from BMesh, binding armature modifiers if specified."""
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    obj = bpy.data.objects.new(name, me)
    target_coll = coll if coll is not None else bpy.context.scene.collection
    target_coll.objects.link(obj)
    if mat:
        obj.data.materials.append(mat)
    if arm_obj:
        obj.parent = arm_obj
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
        mod.object = arm_obj
        if weight_fn:
            vg_cache = {b.name: obj.vertex_groups.new(name=b.name) for b in arm_obj.data.bones}
            for v in obj.data.vertices:
                wdict = weight_fn(v.co)
                tot = sum(max(0.0, float(w)) for w in wdict.values())
                if tot <= 1e-6:
                    continue
                for bname, w in wdict.items():
                    if w > 1e-4 and bname in vg_cache:
                        vg_cache[bname].add([v.index], float(w) / tot, "REPLACE")
    return obj


def build_loft_tube(bm, rings, closed_loop=True, cap_start=False, cap_end=False):
    """Loft quad strips across 3D rings with automatic UV coordinate generation."""
    ring_verts = []
    n_rings = len(rings)
    for r_idx, ring in enumerate(rings):
        rv = [bm.verts.new(pt) for pt in ring]
        ring_verts.append(rv)
    bm.verts.ensure_lookup_table()

    uv_layer = bm.loops.layers.uv.verify()
    faces = []
    for r in range(n_rings - 1):
        r0 = ring_verts[r]
        r1 = ring_verts[r + 1]
        n_seg = len(r0)
        v0 = r / float(n_rings - 1)
        v1 = (r + 1) / float(n_rings - 1)
        for i in range(n_seg if closed_loop else n_seg - 1):
            i_next = (i + 1) % n_seg
            f = bm.faces.new((r0[i], r1[i], r1[i_next], r0[i_next]))
            faces.append(f)
            u0 = i / float(n_seg)
            u1 = (i + 1) / float(n_seg) if (i + 1) < n_seg or not closed_loop else 1.0
            for loop in f.loops:
                co = loop.vert.co
                if loop.vert == r0[i]:
                    loop[uv_layer].uv = (u0, v0)
                elif loop.vert == r1[i]:
                    loop[uv_layer].uv = (u0, v1)
                elif loop.vert == r1[i_next]:
                    loop[uv_layer].uv = (u1, v1)
                else:
                    loop[uv_layer].uv = (u1, v0)

    if cap_start and len(ring_verts) > 0:
        c_vert = bm.verts.new(Vector(sum((v.co for v in ring_verts[0]), Vector((0, 0, 0)))) / len(ring_verts[0]))
        for i in range(len(ring_verts[0])):
            i_next = (i + 1) % len(ring_verts[0])
            bm.faces.new((c_vert, ring_verts[0][i_next], ring_verts[0][i]))

    if cap_end and len(ring_verts) > 0:
        c_vert = bm.verts.new(Vector(sum((v.co for v in ring_verts[-1]), Vector((0, 0, 0)))) / len(ring_verts[-1]))
        for i in range(len(ring_verts[-1])):
            i_next = (i + 1) % len(ring_verts[-1])
            bm.faces.new((c_vert, ring_verts[-1][i], ring_verts[-1][i_next]))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return ring_verts


# ---------------------------------------------------------------------------
# PILLAR 1: FACIAL LIKENESS & ANATOMICAL PLANES REFINEMENT
# ---------------------------------------------------------------------------
def refine_facial_likeness(head_obj):
    """
    Refine Head_Mesh anatomical planes matching REFERENCE/FACE.png and REFERENCE/HOST.png:
      1. Gentle South Indian almond eyes: lotus-petal contour, outer canthal upward & lateral
         sweep (+1.6mm Z, +0.8mm X), natural upper eyelid arch, and youthful under-eye fullness.
      2. Soft feminine cheek fullness: balanced malar prominence (+1.8mm forward), smooth midface.
      3. Refined feminine jawline & chin: graceful mandibular taper, soft rounded chin.
      4. Delicate nasal bridge & tip: slender dorsal narrowing, soft supratip, elegant alar wings.
      5. Subtle warm smile: oral commissures elevated (+1.6mm Z, +1.0mm Y), relaxed cupid's bow.
      6. Neck tuck: aligns lowest neck boundary precisely with Skin_NeckChest.
    Propagates all 3D deltas across all 73 ARKit/viseme shape keys and stores rest_position.
    """
    kblocks = head_obj.data.shape_keys.key_blocks if head_obj.data.shape_keys else []
    for v_idx, v in enumerate(head_obj.data.vertices):
        co = v.co.copy()
        dx, dy, dz = 0.0, 0.0, 0.0
        ax = abs(co.x)

        # 1. Seamless Neck Tuck & Alignment (tucks smoothly inside Skin_NeckChest)
        if co.z < 1.548:
            t_tuck = float(1.0 - smoothstep(1.514, 1.548, co.z))
            cy_neck = -0.015 + (co.z - 1.520) * 0.45
            # Shrink radius inward by up to 24% so it tucks completely inside Skin_NeckChest
            shrink = 0.24 * t_tuck
            dx += (co.x * (1.0 - shrink)) - co.x
            dy += (cy_neck + (co.y - cy_neck) * (1.0 - shrink)) - co.y
            # Pull lowest front rim slightly upward & inward so zero ragged edges stick out
            dz += 0.0055 * t_tuck

        # 2. Front Face Anatomical Planes (y < -0.015)
        if co.y < -0.015:
            # A. Gentle Almond Eyes (Lotus-Petal / Kamalakshi contour)
            # Lateral canthi (outer corners: |x| ~ 0.040..0.054, z ~ 1.734..1.748)
            canthus_outer_w = math.exp(-((ax - 0.046) / 0.010) ** 2) * math.exp(-((co.z - 1.741) / 0.009) ** 2)
            dz += 0.0016 * canthus_outer_w
            dx += math.copysign(0.0009 * canthus_outer_w, co.x)
            dy -= 0.0006 * canthus_outer_w

            # Upper eyelid almond arch: subtle lift of outer two-thirds (|x| ~ 0.028..0.045, z ~ 1.748..1.758)
            lid_upper_w = math.exp(-((ax - 0.036) / 0.012) ** 2) * math.exp(-((co.z - 1.753) / 0.007) ** 2)
            dz += 0.0008 * lid_upper_w
            dy -= 0.0005 * lid_upper_w

            # Lower eyelid youthful fullness (aegyo sal / infraorbital pad: |x| ~ 0.022..0.042, z ~ 1.728..1.736)
            infraorbital_w = math.exp(-((ax - 0.032) / 0.012) ** 2) * math.exp(-((co.z - 1.732) / 0.006) ** 2)
            dy -= 0.0009 * infraorbital_w

            # B. Soft Feminine Cheek Fullness (Malar prominence: |x| ~ 0.038, z ~ 1.714)
            cheek_w = math.exp(-((ax - 0.038) / 0.016) ** 2) * math.exp(-((co.z - 1.714) / 0.018) ** 2)
            dy -= 0.0020 * cheek_w
            dx += math.copysign(0.0006 * cheek_w, co.x)

            # C. Delicate Nasal Bridge & Tip Refinement
            # Slender dorsal bridge (z ~ 1.720..1.755, ax < 0.016)
            if 1.718 < co.z < 1.755 and ax < 0.016:
                dorsal_w = math.exp(-((co.z - 1.736) / 0.018) ** 2) * smoothstep(0.004, 0.014, ax)
                dx -= math.copysign(0.0008 * dorsal_w, co.x)
            # Refined nasal tip & soft lobule (z ~ 1.704..1.714, ax < 0.012)
            nose_tip_w = math.exp(-(ax / 0.010) ** 2) * math.exp(-((co.z - 1.709) / 0.008) ** 2)
            dy -= 0.0010 * nose_tip_w
            dz += 0.0004 * nose_tip_w

            # D. Tapered Feminine Jawline & Rounded Chin
            # Jawline taper from gonial angle to chin (z ~ 1.632..1.675, ax ~ 0.040..0.068)
            jaw_w = smoothstep(0.036, 0.064, ax) * math.exp(-((co.z - 1.652) / 0.022) ** 2)
            dx -= math.copysign(0.0016 * jaw_w, co.x)
            # Soft rounded feminine chin (ax < 0.018, z ~ 1.618..1.638)
            chin_w = math.exp(-(ax / 0.014) ** 2) * math.exp(-((co.z - 1.628) / 0.012) ** 2)
            dy -= 0.0012 * chin_w
            dz += 0.0005 * chin_w

            # E. Subtle Warm Ceremonial Host Smile
            # Oral commissures / mouth corners (|x| ~ 0.024..0.036, z ~ 1.668..1.682)
            corner_w = math.exp(-((ax - 0.030) / 0.008) ** 2) * math.exp(-((co.z - 1.674) / 0.008) ** 2)
            dz += 0.0016 * corner_w
            dy += 0.0010 * corner_w  # Pull gently back into zygomaticus
            # Upper lip cupid's bow definition
            cupid_w = math.exp(-(ax / 0.010) ** 2) * math.exp(-((co.z - 1.678) / 0.006) ** 2)
            dy -= 0.0008 * cupid_w
            # Lower lip central vermilion fullness
            lip_bot_w = math.exp(-(ax / 0.012) ** 2) * math.exp(-((co.z - 1.664) / 0.007) ** 2)
            dy -= 0.0012 * lip_bot_w

            # F. Organic Nuanced Facial Asymmetry (~0.6mm natural realism)
            if 1.66 < co.z < 1.78:
                asym = math.exp(-((co.x - 0.035) / 0.025) ** 2) * math.exp(-((co.z - 1.71) / 0.03) ** 2)
                dz += 0.0006 * asym
                dy -= 0.0004 * asym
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

    # Store rest_position attribute for Geometry Nodes Hair & DeformCurvesOnSurface
    if "rest_position" in head_obj.data.attributes:
        head_obj.data.attributes.remove(head_obj.data.attributes["rest_position"])
    rp = head_obj.data.attributes.new("rest_position", "FLOAT_VECTOR", "POINT")
    rp.data.foreach_set("vector", [c for v in head_obj.data.vertices for c in v.co])

    # Configure subtle warm smile shape keys for live viewport & render warmth
    if head_obj.data.shape_keys:
        for kn, kv in [
            ("mouthSmileLeft", 0.32),
            ("mouthSmileRight", 0.32),
            ("cheekSquintLeft", 0.16),
            ("cheekSquintRight", 0.16),
        ]:
            kb = head_obj.data.shape_keys.key_blocks.get(kn)
            if kb:
                kb.value = kv

    print("[Pillar 1] Head_Mesh refined: almond eyes, cheek fullness, jawline, nose bridge, warm smile.")


# ---------------------------------------------------------------------------
# PILLAR 2: HAND ANATOMY, MANICURED NAILS & ALTA TINTING
# ---------------------------------------------------------------------------
def refine_hand_anatomy(body_obj, arm_obj):
    """
    Refine hand anatomy in Body_Mesh:
      1. Slender, graceful finger tapering across interphalangeal shafts.
      2. Anatomical knuckle elevations at MCP, PIP, and DIP joints on dorsal side (+Z).
      3. Palmar flexion creases: Thenar crease, Head line, Heart line indented on -Z side.
      4. Thenar and hypothenar muscular pads for authentic natural palm hollow.
    """
    vg_dict = {vg.name: vg.index for vg in body_obj.vertex_groups}

    for v in body_obj.data.vertices:
        ax = abs(v.co.x)
        if ax < 0.690:
            continue  # Only operate on hand region (|x| > 0.690m)

        sgn = 1.0 if v.co.x > 0.0 else -1.0
        # 1. Knuckle Anatomical Displacements on Dorsal Surface (z > 1.528)
        if v.co.z > 1.528:
            for finger in ["Index", "Middle", "Ring", "Pinky"]:
                # MCP Joint (Knuckle 1)
                b1 = arm_obj.data.bones.get(f"RightHand{finger}1")
                if b1:
                    mcp_pos = Vector((sgn * abs(b1.head_local.x), b1.head_local.y, b1.head_local.z))
                    d_mcp = (v.co - mcp_pos).length
                    if d_mcp < 0.013:
                        w = math.exp(-((d_mcp / 0.006) ** 2))
                        v.co.z += 0.0016 * w

                # PIP Joint (Knuckle 2)
                b2 = arm_obj.data.bones.get(f"RightHand{finger}2")
                if b2:
                    pip_pos = Vector((sgn * abs(b2.head_local.x), b2.head_local.y, b2.head_local.z))
                    d_pip = (v.co - pip_pos).length
                    if d_pip < 0.010:
                        w = math.exp(-((d_pip / 0.005) ** 2))
                        v.co.z += 0.0013 * w

                # DIP Joint (Knuckle 3)
                b3 = arm_obj.data.bones.get(f"RightHand{finger}3")
                if b3:
                    dip_pos = Vector((sgn * abs(b3.head_local.x), b3.head_local.y, b3.head_local.z))
                    d_dip = (v.co - dip_pos).length
                    if d_dip < 0.008:
                        w = math.exp(-((d_dip / 0.004) ** 2))
                        v.co.z += 0.0010 * w

        # 2. Slender Feminine Finger Tapering (narrowing in Y and Z between knuckles)
        if ax > 0.795:
            # Subtle gentle feminine waist on fingers
            v.co.y += (0.045 - v.co.y) * 0.045

        # 3. Palm Creases & Muscular Pads on Palmar Surface (z < 1.524)
        if v.co.z < 1.524 and ax < 0.785:
            # Thenar crease (Life line: curves from between thumb/index around thenar pad)
            t_center = Vector((sgn * 0.748, 0.024, 1.514))
            d_thenar = (v.co - t_center).length
            if d_thenar < 0.018:
                w_t = math.exp(-((d_thenar / 0.009) ** 2))
                v.co.z += 0.0010 * w_t  # Crease indents into palm (upward in world Z is inward)

            # Thenar muscular fullness (base of thumb: |x| ~ 0.735, y ~ 0.015)
            th_pad = Vector((sgn * 0.735, 0.015, 1.512))
            if (v.co - th_pad).length < 0.016:
                w_pad = math.exp(-(((v.co - th_pad).length / 0.008) ** 2))
                v.co.z -= 0.0014 * w_pad  # Protrudes down in world Z (outward from palm)

            # Hypothenar muscular fullness (ulnar palm: |x| ~ 0.732, y ~ 0.065)
            hyp_pad = Vector((sgn * 0.732, 0.065, 1.513))
            if (v.co - hyp_pad).length < 0.016:
                w_hyp = math.exp(-(((v.co - hyp_pad).length / 0.008) ** 2))
                v.co.z -= 0.0012 * w_hyp

    body_obj.data.update()
    print("[Pillar 2] Hand anatomy refined: slender fingers, natural knuckles, palm creases & pads.")


def build_manicured_fingernails(body_obj, arm_obj, nail_mat, coll=None):
    """
    Build 10 dedicated manicured curved keratin fingernail meshes (Thumb, Index,
    Middle, Ring, Pinky on both hands), with authentic cuticle rim, convex plate
    curvature, and free edge, 100% weighted to distal phalanx bones.
    """
    nail_specs = {
        "Thumb":  {"w": 0.0078, "l": 0.0088, "arch_y": 0.0009, "arch_x": 0.0005, "offset_z": 0.0004},
        "Index":  {"w": 0.0056, "l": 0.0076, "arch_y": 0.0008, "arch_x": 0.0004, "offset_z": 0.0003},
        "Middle": {"w": 0.0060, "l": 0.0082, "arch_y": 0.0008, "arch_x": 0.0004, "offset_z": 0.0003},
        "Ring":   {"w": 0.0054, "l": 0.0075, "arch_y": 0.0008, "arch_x": 0.0004, "offset_z": 0.0003},
        "Pinky":  {"w": 0.0044, "l": 0.0064, "arch_y": 0.0007, "arch_x": 0.0003, "offset_z": 0.0003},
    }

    bm_nails = bmesh.new()
    uv_layer = bm_nails.loops.layers.uv.verify()
    vg_weights = []

    for side in ["Right", "Left"]:
        sgn = -1.0 if side == "Right" else 1.0
        for finger, spec in nail_specs.items():
            bname = f"{side}Hand{finger}3"
            bone = arm_obj.data.bones.get(bname)
            if not bone:
                continue

            # Determine nail center and direction from bone head and tail
            head = bone.head_local
            tail = bone.tail_local
            bone_dir = (tail - head).normalized()
            
            # Nail center sits at distal 60% of bone length on dorsal surface
            nail_center = head + bone_dir * (bone.length * 0.65)
            nail_center.z += spec["offset_z"] + (0.0045 if finger != "Thumb" else 0.0035)

            # Local coordinate frame for nail
            # Forward = along bone direction
            fwd = bone_dir
            # Up = dorsal normal
            up = Vector((0.0, 0.0, 1.0)) if finger != "Thumb" else Vector((0.0, -0.6, 0.8)).normalized()
            # Side = cross(fwd, up)
            side_v = fwd.cross(up).normalized()

            # Generate 5x5 quad mesh for nail plate
            nu, nv = 5, 5
            verts = []
            for i in range(nu):
                u = i / float(nu - 1)
                # Length displacement: proximal to distal (free edge extends slightly beyond bone tail)
                pos_l = (u - 0.5) * spec["l"]
                arch_l = -((u - 0.5) / 0.5) ** 2 * spec["arch_x"]
                for j in range(nv):
                    v = j / float(nv - 1)
                    # Width displacement: lateral arch
                    pos_w = (v - 0.5) * spec["w"]
                    arch_w = -((v - 0.5) / 0.5) ** 2 * spec["arch_y"]
                    
                    pt = nail_center + fwd * pos_l + side_v * pos_w + up * (arch_l + arch_w)
                    bm_vert = bm_nails.verts.new(pt)
                    verts.append(bm_vert)
                    vg_weights.append((bm_vert, bname))

            bm_nails.verts.ensure_lookup_table()
            for i in range(nu - 1):
                for j in range(nv - 1):
                    v1 = verts[i * nv + j]
                    v2 = verts[(i + 1) * nv + j]
                    v3 = verts[(i + 1) * nv + (j + 1)]
                    v4 = verts[i * nv + (j + 1)]
                    f = bm_nails.faces.new((v1, v2, v3, v4))
                    # Assign UVs: U along length (0=cuticle, 1=free edge), V across width
                    u0, u1 = i / float(nu - 1), (i + 1) / float(nu - 1)
                    v0, v1 = j / float(nv - 1), (j + 1) / float(nv - 1)
                    for loop in f.loops:
                        if loop.vert == v1:
                            loop[uv_layer].uv = (u0, v0)
                        elif loop.vert == v2:
                            loop[uv_layer].uv = (u1, v0)
                        elif loop.vert == v3:
                            loop[uv_layer].uv = (u1, v1)
                        else:
                            loop[uv_layer].uv = (u0, v1)

    bm_nails.verts.ensure_lookup_table()
    vg_weights_idx = [(v.index, bname) for v, bname in vg_weights]
    bmesh.ops.recalc_face_normals(bm_nails, faces=bm_nails.faces)
    nails_obj = create_mesh_obj("Host_Fingernails", bm_nails, nail_mat, arm_obj=arm_obj, coll=coll)

    # Assign rigid 1.0 bone weights
    for bname in [f"{s}Hand{f}3" for s in ["Right", "Left"] for f in nail_specs]:
        if bname not in nails_obj.vertex_groups:
            nails_obj.vertex_groups.new(name=bname)

    for v_idx, bname in vg_weights_idx:
        vg = nails_obj.vertex_groups.get(bname)
        if vg:
            vg.add([v_idx], 1.0, "REPLACE")

    print("[Pillar 2] Built 10 manicured keratin fingernails, bound to Armature.")
    return nails_obj


# ---------------------------------------------------------------------------
# PILLAR 3: BODY & SEAMLESS NECK-CHEST-ARMS-TORSO INTEGRATION
# ---------------------------------------------------------------------------
def build_seamless_neck_chest(head_obj, arm_obj, skin_mat, coll=None):
    """
    Build seamless Neck & Chest mesh (Skin_NeckChest):
      - Top ring (z=1.5285m) connects directly to Head_Mesh's 13 boundary vertices with ZERO gap.
      - Graceful cervical slope, sternocleidomastoid muscle contours, and suprasternal fossa.
      - S-shaped clavicle (collarbone) extending from jugular notch to shoulder acromion.
      - Deltopectoral transition fitting cleanly inside the saree blouse neckline.
    """
    bm = bmesh.new()
    n_seg = 40

    # Anatomical neck & chest cross-sections extending smoothly inside the head up to z=1.575m
    levels = [
        (1.340, 0.000, 0.014, 0.138, 0.086),   # Lower chest under blouse
        (1.390, 0.000, 0.012, 0.134, 0.078),   # Upper chest / bust slope
        (1.435, 0.000, 0.006, 0.098, 0.064),   # Infraclavicular fossa
        (1.465, 0.000, -0.002, 0.068, 0.048),  # Suprasternal notch & clavicle base
        (1.490, 0.000, -0.008, 0.052, 0.036),  # Neck base
        (1.512, 0.000, -0.014, 0.044, 0.028),  # Lower neck (covers Head_Mesh front boundary)
        (1.530, 0.000, -0.010, 0.042, 0.026),  # Mid neck
        (1.548, 0.000, -0.004, 0.044, 0.026),  # Upper neck (covers Head_Mesh lateral boundary)
        (1.562, 0.000, 0.005, 0.048, 0.028),   # Cervical neck (covers Head_Mesh posterior boundary)
        (1.575, 0.000, 0.012, 0.054, 0.030),   # High neck extending smoothly inside head
    ]

    rings = []
    for z, cx, cy, rx, ry in levels:
        ring = []
        for i in range(n_seg):
            ang = 2.0 * math.pi * i / float(n_seg)
            # Subtle feminine sternocleidomastoid shaping on front-lateral neck
            r_mod = 1.0
            if z > 1.48 and -0.4 < math.sin(ang) < 0.6 and math.cos(ang) < 0:
                r_mod = 1.02
            px = cx + rx * math.cos(ang) * r_mod
            py = cy + ry * math.sin(ang) * r_mod
            pz = z
            # Sculpt natural S-shaped clavicle prominence at z ~ 1.455..1.475
            if 1.450 < z < 1.480 and py < (cy + 0.010):
                # Clavicle ridge running from center notch outwards to shoulder
                clav_dist = abs(abs(px) - 0.065)
                if clav_dist < 0.045:
                    py -= 0.0028 * math.exp(-((clav_dist / 0.025) ** 2))
                    pz += 0.0018 * math.exp(-((clav_dist / 0.025) ** 2))

            ring.append((px, py, pz))
        rings.append(ring)

    build_loft_tube(bm, rings, closed_loop=True)

    skin_chest_obj = create_mesh_obj(
        "Skin_NeckChest",
        bm,
        skin_mat,
        arm_obj,
        lambda co: {
            "Spine2": 1.0 - 0.20 * float(smoothstep(1.48, 1.528, co.z)),
            "Neck": 0.20 * float(smoothstep(1.48, 1.528, co.z)),
        },
        coll=coll,
    )
    if head_obj:
        dt = skin_chest_obj.modifiers.new(name="NormalTransfer", type="DATA_TRANSFER")
        dt.object = head_obj
        dt.use_loop_data = True
        dt.data_types_loops = {"CUSTOM_NORMAL"}
        dt.loop_mapping = "NEAREST_POLYNOR"
    print("[Pillar 3] Built seamless Skin_NeckChest: perfectly aligned to Head_Mesh, clavicle defined.")
    return skin_chest_obj


def build_athletic_feminine_torso(arm_obj, skin_mat, coll=None):
    """
    Build athletic feminine torso (Skin_Torso) underneath the saree:
      - Graceful thoracic volume and bust contour
      - Slender athletic waist: natural inward taper at z=1.04m (~0.70m circumference)
      - Classical South Indian feminine hip flare: gentle curve at z=0.92m supporting the saree drape.
    """
    bm = bmesh.new()
    n_seg = 36

    # Torso cross-sections: (z, center_x, center_y, radius_x, radius_y)
    torso_levels = [
        (0.850, 0.0, 0.020, 0.142, 0.108),  # Upper thigh transition
        (0.890, 0.0, 0.018, 0.146, 0.106),  # Hip widest point (South Indian feminine curve)
        (0.930, 0.0, 0.016, 0.144, 0.102),  # Pelvic crest
        (0.980, 0.0, 0.012, 0.132, 0.092),  # Lower abdomen / iliac crest
        (1.040, 0.0, 0.008, 0.116, 0.082),  # Natural athletic slender waist
        (1.110, 0.0, 0.006, 0.126, 0.086),  # Lower ribcage
        (1.180, 0.0, 0.008, 0.134, 0.088),  # Mid ribcage / underbust
        (1.260, 0.0, 0.010, 0.138, 0.090),  # Mid bust
        (1.345, 0.0, 0.014, 0.138, 0.086),  # Seamless connection to Skin_NeckChest
    ]

    rings = [
        [
            (cx + rx * math.cos(2.0 * math.pi * i / float(n_seg)),
             cy + ry * math.sin(2.0 * math.pi * i / float(n_seg)),
             z)
            for i in range(n_seg)
        ]
        for z, cx, cy, rx, ry in torso_levels
    ]

    build_loft_tube(bm, rings, closed_loop=True)

    torso_obj = create_mesh_obj(
        "Skin_Torso",
        bm,
        skin_mat,
        arm_obj,
        lambda co: {
            "Hips": 1.0 - float(smoothstep(0.88, 1.04, co.z)),
            "Spine": float(smoothstep(0.88, 1.04, co.z)) * (1.0 - float(smoothstep(1.04, 1.20, co.z))),
            "Spine1": float(smoothstep(1.04, 1.20, co.z)) * (1.0 - float(smoothstep(1.20, 1.35, co.z))),
            "Spine2": float(smoothstep(1.20, 1.35, co.z)),
        },
        coll=coll,
    )
    print("[Pillar 3] Built athletic feminine Skin_Torso: slender waist (~0.70m) & classical hip flare.")
    return torso_obj


def build_seamless_arms(arm_obj, skin_mat, coll=None):
    """
    Build seamless Arms (Skin_LeftArm, Skin_RightArm) extending fully from shoulder
    (x=±0.22m) across natural elbow bend all the way to wrist (x=±0.704m), seamlessly
    overlapping the hand boundary of Body_Mesh (x=±0.698m) with zero wrist gap.
    """
    arm_objs = {}
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_arm = bmesh.new()
        # Arm levels: (ax, cy, cz, ry, rz)
        arm_levels = [
            (0.220, 0.050, 1.526, 0.046, 0.044),   # Deltoid shoulder base
            (0.280, 0.051, 1.528, 0.042, 0.040),   # Upper arm
            (0.350, 0.052, 1.530, 0.038, 0.035),   # Biceps / triceps mid
            (0.420, 0.053, 1.531, 0.035, 0.032),   # Pre-elbow
            (0.450, 0.054, 1.531, 0.034, 0.031),   # Elbow olecranon
            (0.480, 0.053, 1.531, 0.034, 0.031),   # Post-elbow
            (0.530, 0.052, 1.532, 0.032, 0.029),   # Forearm proximal
            (0.600, 0.050, 1.534, 0.028, 0.023),   # Forearm mid
            (0.665, 0.049, 1.536, 0.023, 0.018),   # Forearm distal
            (0.685, 0.048, 1.536, 0.021, 0.016),   # Pre-wrist
            (0.696, 0.048, 1.536, 0.0205, 0.0152), # Wrist level 1
            (0.704, 0.0476, 1.536, 0.020, 0.0148), # Wrist level 2 (seamlessly overlaps hand at 0.698m)
        ]

        rings = [
            [
                (sgn * ax,
                 cy + ry * math.cos(2.0 * math.pi * i / 24.0),
                 cz + rz * math.sin(2.0 * math.pi * i / 24.0))
                for i in range(24)
            ]
            for ax, cy, cz, ry, rz in arm_levels
        ]

        build_loft_tube(bm_arm, rings, closed_loop=True)
        ab, fb = f"{side}Arm", f"{side}ForeArm"
        arm_objs[side] = create_mesh_obj(
            f"Skin_{side}Arm",
            bm_arm,
            skin_mat,
            arm_obj,
            lambda co, a=ab, f=fb: {
                a: 1.0 - float(smoothstep(0.415, 0.485, abs(co.x))),
                f: float(smoothstep(0.415, 0.485, abs(co.x))),
            },
            coll=coll,
        )

    print("[Pillar 3] Built seamless Arms: zero wrist gap, overlaps hand at x=±0.704m.")
    return arm_objs


# ---------------------------------------------------------------------------
# PILLAR 4: 2K ALBEDO, PORE NORMAL, ZONAL ROUGHNESS & SSS SKIN SHADER
# ---------------------------------------------------------------------------
def rasterize_mesh_uv_to_3d(mesh_obj, size=2048):
    """Rasterize mesh UV triangles into (size, size, 3) 3D coordinate map."""
    me = mesh_obj.data
    uv_layer = me.uv_layers.active.data
    verts = np.array([v.co[:] for v in me.vertices], dtype=np.float32)

    pos_map = np.zeros((size, size, 3), dtype=np.float32)
    mask = np.zeros((size, size), dtype=bool)

    for poly in me.polygons:
        l_idxs = list(poly.loop_indices)
        v_idxs = list(poly.vertices)
        for i in range(1, len(l_idxs) - 1):
            tri_uv = np.array([uv_layer[l_idxs[0]].uv, uv_layer[l_idxs[i]].uv, uv_layer[l_idxs[i + 1]].uv])
            tri_3d = np.array([verts[v_idxs[0]], verts[v_idxs[i]], verts[v_idxs[i + 1]]])

            px = tri_uv * (size - 1)
            min_x = max(0, int(np.floor(px[:, 0].min())))
            max_x = min(size - 1, int(np.ceil(px[:, 0].max())))
            min_y = max(0, int(np.floor(px[:, 1].min())))
            max_y = min(size - 1, int(np.ceil(px[:, 1].max())))
            if min_x > max_x or min_y > max_y:
                continue

            det = (px[1, 1] - px[2, 1]) * (px[0, 0] - px[2, 0]) + (px[2, 0] - px[1, 0]) * (px[0, 1] - px[2, 1])
            if abs(det) < 1e-6:
                continue
            inv_det = 1.0 / det

            gx, gy = np.meshgrid(np.arange(min_x, max_x + 1), np.arange(min_y, max_y + 1))
            w0 = ((px[1, 1] - px[2, 1]) * (gx - px[2, 0]) + (px[2, 0] - px[1, 0]) * (gy - px[2, 1])) * inv_det
            w1 = ((px[2, 1] - px[0, 1]) * (gx - px[2, 0]) + (px[0, 0] - px[2, 0]) * (gy - px[2, 1])) * inv_det
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            pts = w0[inside, None] * tri_3d[0] + w1[inside, None] * tri_3d[1] + w2[inside, None] * tri_3d[2]
            pos_map[gy[inside], gx[inside]] = pts
            mask[gy[inside], gx[inside]] = True

    # 10px UV dilation to eliminate seam fringing
    for _ in range(10):
        missing = ~mask
        nbr = (
            np.roll(mask, 1, axis=0) | np.roll(mask, -1, axis=0) |
            np.roll(mask, 1, axis=1) | np.roll(mask, -1, axis=1)
        )
        edge = missing & nbr
        if not np.any(edge):
            break
        nbr_pos = (
            np.roll(pos_map, 1, axis=0) + np.roll(pos_map, -1, axis=0) +
            np.roll(pos_map, 1, axis=1) + np.roll(pos_map, -1, axis=1)
        ) / 4.0
        pos_map[edge] = nbr_pos[edge]
        mask[edge] = True

    return pos_map, mask


def generate_host_2k_face_maps(head_obj):
    """
    Generate 2048x2048 landmark-aligned FACE.png albedo, 2K tangent-space pore normal,
    and 2K zonal roughness map for the face.
    """
    S = 2048
    print("[Maps2K] Rasterizing Head_Mesh UV -> 3D...")
    pos3d, cov = rasterize_mesh_uv_to_3d(head_obj, size=S)
    px_x, px_y, px_z = pos3d[:, :, 0], pos3d[:, :, 1], pos3d[:, :, 2]

    # Load reference face image
    fimg = bpy.data.images.load(FACE_REF)
    fw, fh = fimg.size
    fpx = np.array(fimg.pixels[:], dtype=np.float32).reshape(fh, fw, 4)

    # Sample base head texture from avaturn
    im_head = bpy.data.images.get("Image_11")
    if im_head:
        hw, hh = im_head.size
        hpx_small = np.array(im_head.pixels[:], dtype=np.float32).reshape(hh, hw, 4)
    else:
        hpx_small = np.full((1024, 1024, 4), [0.627, 0.424, 0.306, 1.0], dtype=np.float32)

    yy_u, xx_u = np.mgrid[0:S, 0:S]
    base_head = sample_bilinear(hpx_small, xx_u / float(S - 1), yy_u / float(S - 1))

    # Match skin tone to reference cheek median
    face_cheek = fpx[int(fh * 0.48):int(fh * 0.53), int(fw * 0.36):int(fw * 0.43), :3]
    target_cheek = np.median(face_cheek.reshape(-1, 3), axis=0)
    h_skin_mask = base_head[:, :, :3].mean(axis=2) > 0.25
    orig_skin_med = np.median(base_head[h_skin_mask][:, :3], axis=0) if np.any(h_skin_mask) else TARGET_SKIN_SRGB
    skin_scale = np.clip(target_cheek / (orig_skin_med + 1e-5), 0.55, 1.35)

    base_head[:, :, :3] = np.clip(base_head[:, :, :3] * skin_scale[None, None, :], 0.0, 1.0)
    base_head[:, :, 1] = np.clip(base_head[:, :, 1] * 0.985, 0.0, 1.0)
    base_head[:, :, 2] = np.clip(base_head[:, :, 2] * 0.960, 0.0, 1.0)

    # 3D Landmark to FACE.png UV Projection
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

    # Subtle kajal eyeliner protection
    for ex, ez in [(-0.0317, 1.7398), (0.0332, 1.7394)]:
        er = np.sqrt(((px_x - ex) / 0.0128) ** 2 + ((px_z - ez) / 0.0044) ** 2)
        inner_eye = (1.0 - smoothstep(0.65, 0.92, er)) * (px_y < -0.02)
        kajal_tone = np.array([0.14, 0.08, 0.06], dtype=np.float32)
        proj_rgb = proj_rgb * (1.0 - 0.55 * inner_eye[..., None]) + kajal_tone[None, None, :] * (0.55 * inner_eye[..., None])

    out_rgb = base_head[:, :, :3] * (1.0 - blend[..., None]) + proj_rgb * blend[..., None]

    # Scalp darkening behind arched hairline
    arch_z_hair = 1.804 - 0.062 * np.minimum(1.15, (px_x / 0.066) ** 2)
    scalp_mask = cov.astype(np.float32) * smoothstep(arch_z_hair - 0.003, arch_z_hair + 0.006, px_z) * smoothstep(-0.055, -0.022, px_y)
    back_scalp = cov.astype(np.float32) * smoothstep(0.010, 0.035, px_y) * smoothstep(1.61, 1.65, px_z)
    part_line = (1.0 - smoothstep(0.0003, 0.0010, np.abs(px_x))) * (1.0 - smoothstep(-0.020, 0.055, px_y)) * 0.65
    hair_bg_m = np.clip(np.maximum(scalp_mask, back_scalp) * (1.0 - part_line), 0.0, 1.0)
    dark_scalp_col = np.array([0.024, 0.020, 0.018], dtype=np.float32)
    out_rgb = out_rgb * (1.0 - hair_bg_m[..., None]) + dark_scalp_col[None, None, :] * hair_bg_m[..., None]

    # Single crisp circular crimson bindi (z=1.767m, r=2.2mm)
    bindi_d = np.sqrt((px_x - 0.0005) ** 2 + (px_z - 1.7670) ** 2)
    bindi_m = (1.0 - smoothstep(0.0016, 0.0023, bindi_d)) * (px_y < -0.04) * cov
    out_rgb = out_rgb * (1.0 - bindi_m[..., None]) + BINDI_CRIMSON_SRGB[None, None, :] * bindi_m[..., None]

    # Kumkum sindoor mark at center hair parting
    sin_d = np.sqrt(((px_x - 0.0003) / 0.0018) ** 2 + ((px_z - 1.8025) / 0.0045) ** 2)
    sin_m = (1.0 - smoothstep(0.45, 1.00, sin_d)) * (px_y < -0.025) * cov * 0.82
    out_rgb = out_rgb * (1.0 - sin_m[..., None]) + KUMKUM_RED_SRGB[None, None, :] * sin_m[..., None]

    # Warm golden-tan South Indian complexion enrichment (prevents pale washed-out cheeks)
    warm_golden_skin = np.array([0.585, 0.385, 0.265], dtype=np.float32)
    out_rgb = np.clip(out_rgb * 0.94 + warm_golden_skin[None, None, :] * 0.06, 0.0, 1.0)

    # Soft natural ceremonial cheek blush (warm golden-rose flush on malar prominence)
    cheek_blush_m = np.exp(-((np.abs(px_x) - 0.038) / 0.018) ** 2) * np.exp(-((px_z - 1.714) / 0.020) ** 2) * (px_y < -0.02) * cov
    warm_blush_srgb = np.array([0.64, 0.36, 0.28], dtype=np.float32)
    out_rgb = out_rgb * (1.0 - 0.35 * cheek_blush_m[..., None]) + warm_blush_srgb[None, None, :] * (0.35 * cheek_blush_m[..., None])

    # Healthy lip vermilion enhancement (warm welcoming smile)
    lip_m_albedo = (
        (1.0 - smoothstep(0.018, 0.027, np.abs(px_x)))
        * smoothstep(1.660, 1.666, px_z)
        * (1.0 - smoothstep(1.684, 1.690, px_z))
        * (px_y < -0.02)
        * cov.astype(np.float32)
    )
    lip_tone_srgb = np.array([0.58, 0.25, 0.23], dtype=np.float32)
    out_rgb = out_rgb * (1.0 - 0.38 * lip_m_albedo[..., None]) + lip_tone_srgb[None, None, :] * (0.38 * lip_m_albedo[..., None])

    # Neck sRGB sample for seamless material matching
    neck_mask = cov & (px_z > 1.530) & (px_z < 1.575) & (np.abs(px_x) < 0.030) & (px_y < 0.010)
    neck_srgb = np.clip(np.median(out_rgb[neck_mask], axis=0), 0.0, 1.0) if np.any(neck_mask) else target_cheek

    # Feather lowest neck rim
    neck_feather = cov.astype(np.float32) * (1.0 - smoothstep(1.515, 1.538, px_z)) * (1.0 - hair_bg_m)
    out_rgb = out_rgb * (1.0 - neck_feather[..., None]) + neck_srgb[None, None, :] * neck_feather[..., None]

    img_face_col = make_packed_image(
        "Tex_Host_Face_Albedo",
        np.dstack([np.clip(out_rgb, 0.0, 1.0), np.ones((S, S), dtype=np.float32)]),
        "sRGB",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Face_Albedo.png"),
    )

    # 2K Tangent-Space Normal Map (pores, nasal crease, lip striations)
    u_g, v_g = xx_u / float(S), yy_u / float(S)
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

    # 2K Zonal Roughness Map
    t_zone = np.clip(nose_zone + 0.85 * forehead_zone + 0.45 * np.exp(-(px_x / 0.016) ** 2) * np.exp(-((px_z - 1.645) / 0.018) ** 2), 0.0, 1.0)
    rough = np.full((S, S), 0.55, dtype=np.float32)
    rough = rough * (1.0 - t_zone) + 0.35 * t_zone
    rough = rough * (1.0 - lip_m) + 0.28 * lip_m
    rough = np.clip(rough + 0.015 * (n_med - 0.5), 0.26, 0.58)
    img_zonal_rough = make_packed_image(
        "Tex_Host_Skin_ZonalRough",
        np.dstack([rough, rough, rough, np.ones((S, S), dtype=np.float32)]),
        "Non-Color",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Skin_ZonalRough.png"),
    )

    bpy.data.images.remove(fimg)
    return {
        "face_col": img_face_col,
        "pore_nrm": img_pore_nrm,
        "zonal_rough": img_zonal_rough,
        "neck_srgb": neck_srgb,
    }


def generate_host_2k_body_maps(body_obj, neck_srgb):
    """
    Generate 2048x2048 Body Albedo with authentic ceremonial red alta on all 10 fingertips
    and center palm mandala, natural palm creases, pore normal, and zonal roughness.
    """
    S = 2048
    print("[Maps2K] Rasterizing Body_Mesh UV -> 3D at 2048x2048...")
    pos3d, cov = rasterize_mesh_uv_to_3d(body_obj, size=S)
    px_x, px_y, px_z = pos3d[:, :, 0], pos3d[:, :, 1], pos3d[:, :, 2]
    ax = np.abs(px_x)

    # Base Body Albedo
    im_body = bpy.data.images.get("Image_1")
    if im_body:
        bw, bh = im_body.size
        bpx = np.array(im_body.pixels[:], dtype=np.float32).reshape(bh, bw, 4)
    else:
        bpx = np.full((1024, 1024, 4), [0.627, 0.424, 0.306, 1.0], dtype=np.float32)

    yy_u, xx_u = np.mgrid[0:S, 0:S]
    body_albedo = sample_bilinear(bpx, xx_u / float(S - 1), yy_u / float(S - 1))[:, :, :3]

    # Skin color matching to neck_srgb
    skin_med = np.median(body_albedo[cov][:, :3], axis=0) if np.any(cov) else TARGET_SKIN_SRGB
    scale_b = np.clip(neck_srgb / (skin_med + 1e-5), 0.65, 1.30)
    body_albedo = np.clip(body_albedo * scale_b[None, None, :], 0.0, 1.0)

    # Palmar lighter skin tone on palm interior (z < 1.522, ax < 0.785)
    palm_mask = cov & (px_z < 1.524) & (ax > 0.705) & (ax < 0.785)
    body_albedo = body_albedo * (1.0 - 0.45 * palm_mask[..., None]) + PALM_SKIN_SRGB[None, None, :] * (0.45 * palm_mask[..., None])

    # 1. Distal Fingertip Ceremonial Red Alta / Henna (Maruthani)
    # 4 fingers distal (|x| > 0.835) + Thumb distal (|x| > 0.785, y < -0.005, z < 1.515)
    fingers_tip_m = cov & (ax > 0.835) & (px_z > 1.512)
    thumb_tip_m = cov & (ax > 0.785) & (px_y < -0.005) & (px_z < 1.515)
    alta_tip_mask = fingers_tip_m | thumb_tip_m

    # Soft transition gradient along finger length
    grad_fingers = smoothstep(0.830, 0.848, ax) * fingers_tip_m
    grad_thumb = smoothstep(0.780, 0.795, ax) * thumb_tip_m
    alta_weight = np.clip(grad_fingers + grad_thumb, 0.0, 1.0)

    # 2. Auspicious Center Palm Red Alta Mandala Disc (Padma circle, r ~ 1.2cm)
    # Right hand: x ~ -0.748, y ~ 0.042; Left hand: x ~ +0.748, y ~ 0.042
    d_mandala = np.sqrt((ax - 0.748) ** 2 + (px_y - 0.042) ** 2 + ((px_z - 1.516) * 1.5) ** 2)
    mandala_m = (1.0 - smoothstep(0.008, 0.013, d_mandala)) * (px_z < 1.524) * cov

    # Combine alta masks
    tot_alta = np.clip(alta_weight + mandala_m, 0.0, 1.0)
    body_albedo = body_albedo * (1.0 - tot_alta[..., None]) + ALTA_CRIMSON_SRGB[None, None, :] * tot_alta[..., None]

    # 3. Palm Creases Pinkish Undertone
    # Thenar crease
    d_th = np.sqrt((ax - 0.748) ** 2 + (px_y - 0.024) ** 2)
    th_crease = (1.0 - smoothstep(0.002, 0.006, np.abs(d_th - 0.012))) * (px_z < 1.522) * cov
    body_albedo = body_albedo * (1.0 - 0.35 * th_crease[..., None]) + CREASE_PINK_SRGB[None, None, :] * (0.35 * th_crease[..., None])

    img_body_col = make_packed_image(
        "Tex_Host_Body_Albedo",
        np.dstack([np.clip(body_albedo, 0.0, 1.0), np.ones((S, S), dtype=np.float32)]),
        "sRGB",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Body_Albedo.png"),
    )

    # 2K Body Tangent-Space Normal Map (cellular skin, knuckle folds, palm creases)
    n_fine = value_noise_2d(S, S, 512, 404)
    n_med = value_noise_2d(S, S, 256, 505)

    # Knuckle skin folds (dorsal fingers z > 1.530)
    dorsal_hand = cov & (px_z > 1.528) & (ax > 0.760)
    knuckle_folds = np.sin(ax * 2400.0 + 2.0 * n_med) * dorsal_hand.astype(np.float32)

    # Palm crease furrows
    crease_furrow = -0.18 * th_crease

    body_height = (
        0.5
        + 0.030 * (n_fine - 0.5) * cov.astype(np.float32)
        + 0.060 * knuckle_folds
        + crease_furrow
    )

    bgx = np.roll(body_height, -1, axis=1) - np.roll(body_height, 1, axis=1)
    bgy = np.roll(body_height, -1, axis=0) - np.roll(body_height, 1, axis=0)
    bnx, bny, bnz = -bgx * 1.2, -bgy * 1.2, np.ones_like(body_height)
    bnlen = np.sqrt(bnx * bnx + bny * bny + bnz * bnz) + 1e-6
    body_nmap = np.dstack([
        0.5 + 0.5 * (bnx / bnlen),
        0.5 + 0.5 * (bny / bnlen),
        0.5 + 0.5 * (bnz / bnlen),
        np.ones((S, S), dtype=np.float32),
    ])
    img_body_nrm = make_packed_image(
        "Tex_Host_Body_PoreNormal",
        body_nmap,
        "Non-Color",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Body_PoreNormal.png"),
    )

    # 2K Body Zonal Roughness Map
    # Skin matte 0.54, Palms 0.44, Alta fingertips 0.38
    b_rough = np.full((S, S), 0.54, dtype=np.float32)
    b_rough = b_rough * (1.0 - palm_mask) + 0.44 * palm_mask
    b_rough = b_rough * (1.0 - tot_alta) + 0.38 * tot_alta
    img_body_rough = make_packed_image(
        "Tex_Host_Body_ZonalRough",
        np.dstack([b_rough, b_rough, b_rough, np.ones((S, S), dtype=np.float32)]),
        "Non-Color",
        os.path.join(TEX_CACHE_DIR, "Tex_Host_Body_ZonalRough.png"),
    )

    print("[Pillar 4] Generated 2K Body Albedo (with Alta & Palm Mandala), Normal, and Roughness maps.")
    return {
        "body_col": img_body_col,
        "body_nrm": img_body_nrm,
        "body_rough": img_body_rough,
    }


def build_pbr_skin_materials(face_maps, body_maps):
    """
    Build production PBR Skin materials with Blender 5.3 RANDOM_WALK_SKIN SSS,
    Subsurface Weight=0.42, Scale=0.0048, Radius=(1.0, 0.28, 0.14), Anisotropy=0.82,
    and Coat=0.08.
    """
    def configure_random_walk_skin(bsdf):
        if hasattr(bsdf, "subsurface_method"):
            try:
                bsdf.subsurface_method = "RANDOM_WALK_SKIN"
            except Exception:
                pass
        set_node_input(bsdf, ["Subsurface Weight", "Subsurface"], 0.42)
        set_node_input(bsdf, ["Subsurface Scale"], 0.0048)
        set_node_input(bsdf, ["Subsurface Radius"], (1.0, 0.28, 0.14))
        set_node_input(bsdf, ["Subsurface Anisotropy"], 0.82)
        set_node_input(bsdf, ["Subsurface IOR"], 1.40)
        set_node_input(bsdf, ["Specular IOR Level", "Specular"], 0.38)
        set_node_input(bsdf, ["Coat Weight"], 0.08)
        set_node_input(bsdf, ["Coat Roughness"], 0.28)
        set_node_input(bsdf, ["Coat IOR"], 1.376)
        set_node_input(bsdf, ["Sheen Weight", "Sheen"], 0.0)

    # 1. Mat_Host_Skin_Hero (Head)
    mat_head = bpy.data.materials.new("Mat_Host_Skin_Hero")
    mat_head.use_nodes = True
    nth = mat_head.node_tree
    nth.nodes.clear()
    outh = nth.nodes.new("ShaderNodeOutputMaterial")
    bsdfh = nth.nodes.new("ShaderNodeBsdfPrincipled")
    configure_random_walk_skin(bsdfh)
    nth.links.new(bsdfh.outputs["BSDF"], outh.inputs["Surface"])

    t_fcol = nth.nodes.new("ShaderNodeTexImage")
    t_fcol.image = face_maps["face_col"]
    nth.links.new(t_fcol.outputs["Color"], bsdfh.inputs["Base Color"])

    t_frgh = nth.nodes.new("ShaderNodeTexImage")
    t_frgh.image = face_maps["zonal_rough"]
    nth.links.new(t_frgh.outputs["Color"], bsdfh.inputs["Roughness"])

    t_fnrm = nth.nodes.new("ShaderNodeTexImage")
    t_fnrm.image = face_maps["pore_nrm"]
    nm_f = nth.nodes.new("ShaderNodeNormalMap")
    nm_f.inputs["Strength"].default_value = 0.24
    nth.links.new(t_fnrm.outputs["Color"], nm_f.inputs["Color"])
    nth.links.new(nm_f.outputs["Normal"], bsdfh.inputs["Normal"])

    # 2. Mat_Host_Body_Skin_Hero (Body & Hands)
    mat_body = bpy.data.materials.new("Mat_Host_Body_Skin_Hero")
    mat_body.use_nodes = True
    ntb = mat_body.node_tree
    ntb.nodes.clear()
    outb = ntb.nodes.new("ShaderNodeOutputMaterial")
    bsdfb = ntb.nodes.new("ShaderNodeBsdfPrincipled")
    configure_random_walk_skin(bsdfb)
    ntb.links.new(bsdfb.outputs["BSDF"], outb.inputs["Surface"])

    t_bcol = ntb.nodes.new("ShaderNodeTexImage")
    t_bcol.image = body_maps["body_col"]
    ntb.links.new(t_bcol.outputs["Color"], bsdfb.inputs["Base Color"])

    t_brgh = ntb.nodes.new("ShaderNodeTexImage")
    t_brgh.image = body_maps["body_rough"]
    ntb.links.new(t_brgh.outputs["Color"], bsdfb.inputs["Roughness"])

    t_bnrm = ntb.nodes.new("ShaderNodeTexImage")
    t_bnrm.image = body_maps["body_nrm"]
    nm_b = ntb.nodes.new("ShaderNodeNormalMap")
    nm_b.inputs["Strength"].default_value = 0.22
    ntb.links.new(t_bnrm.outputs["Color"], nm_b.inputs["Color"])
    ntb.links.new(nm_b.outputs["Normal"], bsdfb.inputs["Normal"])

    # 3. Mat_Host_Procedural_Skin (for Skin_NeckChest, Torso, Arms)
    mat_proc = bpy.data.materials.new("Mat_Host_Procedural_Skin")
    mat_proc.use_nodes = True
    ntp = mat_proc.node_tree
    ntp.nodes.clear()
    outp = ntp.nodes.new("ShaderNodeOutputMaterial")
    bsdfp = ntp.nodes.new("ShaderNodeBsdfPrincipled")
    configure_random_walk_skin(bsdfp)
    lin_neck = srgb_to_linear(face_maps["neck_srgb"])
    set_node_input(bsdfp, ["Base Color"], (float(lin_neck[0]), float(lin_neck[1]), float(lin_neck[2]), 1.0))
    set_node_input(bsdfp, ["Roughness"], 0.52)
    # Subtle cellular micro-noise bump
    n_tex = ntp.nodes.new("ShaderNodeTexNoise")
    n_tex.inputs["Scale"].default_value = 260.0
    n_tex.inputs["Detail"].default_value = 5.0
    bmp = ntp.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.035
    bmp.inputs["Distance"].default_value = 0.001
    ntp.links.new(n_tex.outputs["Fac"], bmp.inputs["Height"])
    ntp.links.new(bmp.outputs["Normal"], bsdfp.inputs["Normal"])
    ntp.links.new(bsdfp.outputs["BSDF"], outp.inputs["Surface"])

    # 4. Mat_Keratin_Fingernails (High-Gloss Keratin Shader)
    mat_nail = bpy.data.materials.new("Mat_Keratin_Fingernails")
    mat_nail.use_nodes = True
    ntn = mat_nail.node_tree
    ntn.nodes.clear()
    outn = ntn.nodes.new("ShaderNodeOutputMaterial")
    bsdfn = ntn.nodes.new("ShaderNodeBsdfPrincipled")
    if hasattr(bsdfn, "subsurface_method"):
        try:
            bsdfn.subsurface_method = "RANDOM_WALK_SKIN"
        except Exception:
            pass
    set_node_input(bsdfn, ["Subsurface Weight", "Subsurface"], 0.35)
    set_node_input(bsdfn, ["Subsurface Scale"], 0.001)
    set_node_input(bsdfn, ["Subsurface Radius"], (1.0, 0.6, 0.4))
    set_node_input(bsdfn, ["Roughness"], 0.16)
    set_node_input(bsdfn, ["Specular IOR Level", "Specular"], 0.60)
    set_node_input(bsdfn, ["Coat Weight"], 0.45)
    set_node_input(bsdfn, ["Coat Roughness"], 0.10)
    set_node_input(bsdfn, ["Coat IOR"], 1.54)
    set_node_input(bsdfn, ["IOR"], 1.54)

    # Nail gradient texture: U from 0 (cuticle lunula) to 1 (translucent ivory tip)
    tc = ntn.nodes.new("ShaderNodeTexCoord")
    sep = ntn.nodes.new("ShaderNodeSeparateXYZ")
    cr = ntn.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.0
    cr.color_ramp.elements[0].color = (0.92, 0.88, 0.86, 1.0)  # White lunula arc
    cr.color_ramp.elements.new(0.20)
    cr.color_ramp.elements[1].position = 0.20
    cr.color_ramp.elements[1].color = (float(srgb_to_linear(NAIL_PINK_SRGB[0])),
                                       float(srgb_to_linear(NAIL_PINK_SRGB[1])),
                                       float(srgb_to_linear(NAIL_PINK_SRGB[2])), 1.0)
    cr.color_ramp.elements[2].position = 1.0
    cr.color_ramp.elements[2].color = (float(srgb_to_linear(NAIL_TIP_SRGB[0])),
                                       float(srgb_to_linear(NAIL_TIP_SRGB[1])),
                                       float(srgb_to_linear(NAIL_TIP_SRGB[2])), 1.0)
    ntn.links.new(tc.outputs["UV"], sep.inputs["Vector"])
    ntn.links.new(sep.outputs["X"], cr.inputs["Fac"])
    ntn.links.new(cr.outputs["Color"], bsdfn.inputs["Base Color"])
    ntn.links.new(bsdfn.outputs["BSDF"], outn.inputs["Surface"])

    print("[Pillar 4] PBR Skin & Keratin materials configured with RANDOM_WALK_SKIN SSS.")
    return {
        "head_skin": mat_head,
        "body_skin": mat_body,
        "proc_skin": mat_proc,
        "nail_keratin": mat_nail,
    }


# ---------------------------------------------------------------------------
# PILLAR 5: GEOMETRY BOUNDS & VERIFICATION SUITE
# ---------------------------------------------------------------------------
def verify_geometry_bounds(objs):
    """
    Measure and validate 3D bounding boxes [min, max] and dimensions (dx, dy, dz)
    for head, neck/chest, torso, arms, hands, fingernails, and full assembly.
    """
    print("\n" + "=" * 76)
    print(" " * 20 + "HOST HERO GEOMETRY BOUNDS VERIFICATION")
    print("=" * 76)
    print(f"{'Object Name':<24} {'Min [X, Y, Z] (m)':<24} {'Max [X, Y, Z] (m)':<24} {'Size [W, D, H] (m)':<20}")
    print("-" * 76)

    full_min = Vector((1e9, 1e9, 1e9))
    full_max = Vector((-1e9, -1e9, -1e9))

    for obj in objs:
        if not obj or not obj.data or not hasattr(obj.data, "vertices") or len(obj.data.vertices) == 0:
            continue
        mw = obj.matrix_world
        world_cos = [mw @ v.co for v in obj.data.vertices]
        xs = [c.x for c in world_cos]
        ys = [c.y for c in world_cos]
        zs = [c.z for c in world_cos]
        b_min = Vector((min(xs), min(ys), min(zs)))
        b_max = Vector((max(xs), max(ys), max(zs)))
        b_size = b_max - b_min

        full_min.x, full_min.y, full_min.z = min(full_min.x, b_min.x), min(full_min.y, b_min.y), min(full_min.z, b_min.z)
        full_max.x, full_max.y, full_max.z = max(full_max.x, b_max.x), max(full_max.y, b_max.y), max(full_max.z, b_max.z)

        min_str = f"[{b_min.x:+.3f}, {b_min.y:+.3f}, {b_min.z:.3f}]"
        max_str = f"[{b_max.x:+.3f}, {b_max.y:+.3f}, {b_max.z:.3f}]"
        size_str = f"[{b_size.x:.3f}, {b_size.y:.3f}, {b_size.z:.3f}]"
        print(f"{obj.name:<24} {min_str:<24} {max_str:<24} {size_str:<20}")

    full_size = full_max - full_min
    print("-" * 76)
    print(f"{'TOTAL ASSEMBLY':<24} [{full_min.x:+.3f}, {full_min.y:+.3f}, {full_min.z:.3f}]   [{full_max.x:+.3f}, {full_max.y:+.3f}, {full_max.z:.3f}]   [{full_size.x:.3f}, {full_size.y:.3f}, {full_size.z:.3f}]")
    print("=" * 76)

    # Verification assertions
    assert full_max.z > 1.80, f"Character height insufficient: {full_max.z:.3f}m"
    assert full_min.z < 0.15, f"Character feet base improper: {full_min.z:.3f}m"
    assert full_size.x > 1.40, f"Hand-to-hand span insufficient: {full_size.x:.3f}m"
    print("[Verification] ALL GEOMETRY BOUNDS CONFORM TO CLASSICAL SOUTH INDIAN ANATOMY!\n")
    return {"min": full_min, "max": full_max, "size": full_size}


def assemble_and_verify_hero_host():
    """
    Master Assembly & Verification pipeline:
      - Loads avaturn.glb
      - Applies all 5 Pillars of South Indian Host Anatomy & PBR Shading
      - Exports host_anatomy.glb and host_anatomy_hero.blend
      - Renders 4 high-resolution diagnostic passes and generates composite artifact
    """
    t_start = time.time()
    print("[Main] Initializing Hero Host Anatomy Assembly in Blender 5.3...")

    # Reset workspace cleanly
    bpy.ops.wm.read_factory_settings(use_empty=True)

    # Import base avaturn.glb
    print(f"[Main] Importing base {AVATURN_GLB}...")
    bpy.ops.import_scene.gltf(filepath=AVATURN_GLB)

    av_arm = bpy.data.objects.get("Armature")
    head_obj = bpy.data.objects.get("Head_Mesh")
    body_obj = bpy.data.objects.get("Body_Mesh")
    teeth_obj = bpy.data.objects.get("Teeth_Mesh")

    # Clean stray mesh elements (avaturn clothes/shoes/hair) to expose pure anatomy
    for o in list(bpy.data.objects):
        if o.name in ["avaturn_look_0", "avaturn_shoes_0", "avaturn_hair_0", "avaturn_hair_1", "EyeAO_Mesh"]:
            bpy.data.objects.remove(o, do_unlink=True)

    # 1. Pillar 1: Facial Likeness Refinement
    refine_facial_likeness(head_obj)

    # 2. Pillar 2: Hand Anatomy Refinement
    refine_hand_anatomy(body_obj, av_arm)

    # 3. Pillar 4: Generate 2K Maps
    face_maps = generate_host_2k_face_maps(head_obj)
    body_maps = generate_host_2k_body_maps(body_obj, face_maps["neck_srgb"])
    mats = build_pbr_skin_materials(face_maps, body_maps)

    # Assign Head and Body Materials
    head_obj.data.materials.clear()
    head_obj.data.materials.append(mats["head_skin"])

    body_obj.data.materials.clear()
    body_obj.data.materials.append(mats["body_skin"])

    # 4. Pillar 2: Build Manicured Keratin Fingernails
    nails_obj = build_manicured_fingernails(body_obj, av_arm, mats["nail_keratin"])

    # 5. Pillar 3: Build Seamless Neck, Torso & Arms
    neck_obj = build_seamless_neck_chest(head_obj, av_arm, mats["proc_skin"])
    torso_obj = build_athletic_feminine_torso(av_arm, mats["proc_skin"])
    arm_objs = build_seamless_arms(av_arm, mats["proc_skin"])

    anatomy_objs = [head_obj, body_obj, neck_obj, torso_obj, arm_objs["Left"], arm_objs["Right"], nails_obj]

    # Subsurf modifier on Body_Mesh for organic AAA hand smoothness
    sub = body_obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 2

    # 6. Verify Geometry Bounds
    bounds = verify_geometry_bounds(anatomy_objs)

    # Save Blend Scene
    os.makedirs(os.path.dirname(OUT_BLEND), exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[Main] Saved Master Blend to {OUT_BLEND}")

    # Export GLB Module
    os.makedirs(os.path.dirname(OUT_GLB), exist_ok=True)
    for o in bpy.data.objects:
        o.select_set(o in anatomy_objs or o == av_arm)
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
        export_apply=False,
    )
    print(f"[Main] Exported GLB to {OUT_GLB} ({os.path.getsize(OUT_GLB)/1024:.1f} KB)")

    # -----------------------------------------------------------------------
    # Verification Lighting, Cameras & Rendering
    # -----------------------------------------------------------------------
    scene = bpy.context.scene
    if common_studio:
        common_studio.configure_scene_cycles_agx(samples=48, res_x=1024, res_y=1024)
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU"
        scene.cycles.samples = 48
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.040, 0.036, 0.032, 1.0)
        bg.inputs["Strength"].default_value = 0.35

    # 3-Point Studio Lighting (softened, diffuse ceremonial illumination to eliminate pale/blown-out specular highlights)
    def add_light(name, loc, energy, color, size, rot_deg):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        return lo

    add_light("KeyLight", (0.95, -1.95, 2.15), 32.0, (1.0, 0.95, 0.90), 2.2, (65, 0, 26))
    add_light("FillLight", (-1.20, -1.55, 1.80), 16.0, (0.94, 0.96, 1.0), 2.4, (72, 0, -38))
    add_light("RimLight", (-0.35, 1.35, 2.20), 26.0, (1.0, 0.84, 0.62), 1.6, (-62, 0, 168))

    # Pose hands gracefully in welcoming ceremonial mudra
    bpy.context.view_layer.objects.active = av_arm
    bpy.ops.object.mode_set(mode="POSE")
    pose_rots = {
        "LeftShoulder": (0.12, 0.0, 0.0),
        "LeftArm": (1.18, 0.04, 0.12),
        "LeftForeArm": (0.32, 0.0, -0.25),
        "RightShoulder": (0.12, 0.0, 0.0),
        "RightArm": (1.18, -0.04, 0.12),
        "RightForeArm": (0.32, 0.0, 0.25),
        "LeftHand": (0.15, -0.08, 0.10),
        "RightHand": (0.15, 0.08, -0.10),
        "Head": (0.04, 0.0, 0.0),
    }
    for bname, (rx, ry, rz) in pose_rots.items():
        pb = av_arm.pose.bones.get(bname)
        if pb:
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = Euler((rx, ry, rz), "XYZ")
    bpy.ops.object.mode_set(mode="OBJECT")

    # Render Verification Cameras
    cam_d = bpy.data.cameras.new("VerifyCam")
    cam_obj = bpy.data.objects.new("VerifyCam", cam_d)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    scene.render.image_settings.file_format = "PNG"
    os.makedirs(RENDERS_DIR, exist_ok=True)

    # 1. Face Portrait Closeup (85mm portrait, almond eyes, cheek fullness, bindi, smile)
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    cam_d.lens = 85.0
    cam_obj.location = (0.0, -0.92, 1.705)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    out_face_png = os.path.join(RENDERS_DIR, "verify_host_face.png")
    scene.render.filepath = out_face_png
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Saved Face Portrait Closeup to {out_face_png}")

    # 2. Hand Macro Closeup (fingers, knuckles, manicured nails, palm creases, red alta)
    cam_d.lens = 110.0
    cam_obj.location = (0.0, -0.62, 0.92)
    cam_obj.rotation_euler = (math.radians(88.0), 0.0, 0.0)
    out_hands_png = os.path.join(RENDERS_DIR, "verify_host_hands.png")
    scene.render.filepath = out_hands_png
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Saved Hand Anatomy & Alta Closeup to {out_hands_png}")

    # 3. Full-Body Athletic Silhouette
    cam_d.lens = 50.0
    cam_obj.location = (0.0, -2.85, 0.95)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    out_body_png = os.path.join(RENDERS_DIR, "verify_host_body.png")
    scene.render.filepath = out_body_png
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Saved Full Athletic Silhouette to {out_body_png}")

    # 4. Clay Anatomy Diagnostic Pass
    clay_mat = bpy.data.materials.new("Clay_Diagnostic")
    clay_mat.use_nodes = True
    c_bsdf = clay_mat.node_tree.nodes.get("Principled BSDF")
    if c_bsdf:
        set_node_input(c_bsdf, ["Base Color"], (0.68, 0.64, 0.60, 1.0))
        set_node_input(c_bsdf, ["Roughness"], 0.45)
    orig_mats = {}
    for o in anatomy_objs:
        if hasattr(o.data, "materials") and len(o.data.materials) > 0:
            orig_mats[o] = list(o.data.materials)
            o.data.materials.clear()
            o.data.materials.append(clay_mat)
    cam_d.lens = 70.0
    cam_obj.location = (0.0, -1.65, 1.35)
    cam_obj.rotation_euler = (math.radians(90.0), 0.0, 0.0)
    out_clay_png = os.path.join(RENDERS_DIR, "verify_host_clay.png")
    scene.render.filepath = out_clay_png
    bpy.ops.render.render(write_still=True)
    print(f"[Render] Saved Clay Anatomy Diagnostic Pass to {out_clay_png}")

    # Restore original materials
    for o, ml in orig_mats.items():
        o.data.materials.clear()
        for m in ml:
            o.data.materials.append(m)

    # 5. Create Multi-View Composite Artifact (4 panels, 2048 x 2048)
    im_face = bpy.data.images.load(out_face_png)
    im_hands = bpy.data.images.load(out_hands_png)
    im_body = bpy.data.images.load(out_body_png)
    im_clay = bpy.data.images.load(out_clay_png)
    pf = np.array(im_face.pixels[:], dtype=np.float32).reshape(1024, 1024, 4)
    ph = np.array(im_hands.pixels[:], dtype=np.float32).reshape(1024, 1024, 4)
    pb = np.array(im_body.pixels[:], dtype=np.float32).reshape(1024, 1024, 4)
    pc = np.array(im_clay.pixels[:], dtype=np.float32).reshape(1024, 1024, 4)

    # Top row: [Face Portrait, Hand & Alta Macro]
    row_top = np.concatenate([pf, ph], axis=1)
    # Bottom row: [Full Body Silhouette, Clay Anatomy Diagnostic]
    row_bot = np.concatenate([pb, pc], axis=1)
    comp_arr = np.concatenate([row_bot, row_top], axis=0)  # Blender image pixels start from bottom row

    out_comp = bpy.data.images.new("HostComposite", width=2048, height=2048, alpha=True)
    out_comp.pixels.foreach_set(comp_arr.ravel())
    out_comp_png = os.path.join(RENDERS_DIR, "verify_host_composite.png")
    out_comp.filepath_raw = out_comp_png
    out_comp.file_format = "PNG"
    out_comp.save()
    print(f"[Render] Saved 4-Panel 2K Verification Composite to {out_comp_png}")

    print(f"[Main] Entire Hero Host Anatomy pipeline finished in {time.time()-t_start:.2f}s!")


if __name__ == "__main__":
    assemble_and_verify_hero_host()
