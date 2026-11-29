"""
hero_host_hair_jasmine.py
=========================
Photorealistic Full Center-Parted South Indian Hair (Thick Cranial Crown,
Swept Temple Waves, & Lush Cascading Back Hair) and Twin Cascading 3D
Malligai Poo (Jasminum sambac / Madurai Malli) Garlands for Saree Host.

Blender 5.3 LTS Asset Module.

Matches:
  - REFERENCE/FACE.png (generous center-parted jet-black hair framing forehead
    and temples, swept behind ears with thick back cascade, twin lush creamy-ivory
    Malligai Poo garlands emerging from behind the ears onto the shoulders).
  - REFERENCE/HOST.png (full lustrous center-parted hair with NO top wreath halo,
    opulent bridal jasmine garlands draping organically over the plum Kanjeevaram
    silk saree).

Specifications:
1. Full Voluminous Center-Parted Hair (Hair_Host_HighBun):
   - Envelops entire cranial crown (Z up to ~1.870) and temples (+1.6cm to +2.2cm
     side swell, |X| out to ~0.108-0.114) cleanly outside Head_Mesh.
   - Crisp center parting groove (Vagidu) with sculpted longitudinal strand flow,
     soft twisted temple waves tucked behind ears (leaving ears & gold Jhumkas
     clearly visible), and a thick cascading back hair mass (Y out to +0.18..0.20,
     draping down behind neck/upper back to Z ~ 1.38).
   - WebGL-safe Principled BSDF: jet-black (0.014, 0.010, 0.009), Roughness 0.36,
     Anisotropic 0.0 (zero KHR_materials_anisotropy NaNs), opaque blend mode.
   - Updates Curves_Host_Scalp strands to flow over the thick center-parted
     hair volume behind the ears and down the back cascade.
2. Photorealistic Malligai Poo (Jasminum sambac / Madurai Malli):
   - Plump, rounded, creamy-ivory jasmine buds (Mottu) and softly cupped blossoms
     with 6-pointed green star calyx at the base and connected vertex color gradient.
   - Twin Cascading Garlands: Lush, dense, shingled floral braids (~28mm dia)
     emerging organically from inside the thick hair behind both ears, hugging
     the neck/trapezius, and resting naturally on the blouse & saree pallu shoulders.
   - Ear Jasmine Clusters: Subtle tucked sprigs bridging the behind-ear hair
     into the top of each cascading garland.
3. Rigging & Integration:
   - All meshes rigged to Rig_Host (DEF-spine.006/.005/.004/.003) and Armature
     (Head/Neck/Spine2) deformation bones.

Usage:
  blender -b path/to/host_hero.blend -P blender/modules/hero_host_hair_jasmine.py
"""

import math
import os
import random
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler, Matrix, Quaternion
from mathutils.bvhtree import BVHTree

# ---------------------------------------------------------------------------
# PATH CONSTANTS
# ---------------------------------------------------------------------------
ROOT = r"d:\VILAKU INAUGRAL ANIMATION"
HERO_SCENES_DIR = os.path.join(ROOT, "blender", "hero_scenes")
HERO_RENDERS_DIR = os.path.join(ROOT, "blender", "hero_renders")
DEFAULT_BLEND = os.path.join(HERO_SCENES_DIR, "host_hero.blend")

# ---------------------------------------------------------------------------
# MATH HELPERS
# ---------------------------------------------------------------------------
def smoothstep(e0, e1, x):
    t = max(0.0, min(1.0, (x - e0) / (e1 - e0 + 1e-9)))
    return t * t * (3.0 - 2.0 * t)


def get_align_matrix(vec_from, vec_to):
    """Calculates 3x3 rotation matrix that rotates vec_from to vec_to."""
    v1 = vec_from.normalized()
    v2 = vec_to.normalized()
    dot = max(-1.0, min(1.0, v1.dot(v2)))
    if dot > 0.999999:
        return Matrix.Identity(3)
    if dot < -0.999999:
        ortho = Vector((1.0, 0.0, 0.0)) if abs(v1.x) < 0.8 else Vector((0.0, 1.0, 0.0))
        perp = v1.cross(ortho).normalized()
        return Matrix.Rotation(math.pi, 3, perp)
    axis = v1.cross(v2).normalized()
    angle = math.acos(dot)
    return Matrix.Rotation(angle, 3, axis)


def catmull_rom_spline(ctrl_pts, n_eval):
    """Evaluates a smooth Catmull-Rom spline through ctrl_pts."""
    n_ctrl = len(ctrl_pts)
    pts = []
    for i in range(n_eval):
        t = (i / float(n_eval - 1)) * (n_ctrl - 1)
        idx = min(n_ctrl - 2, int(t))
        lt = t - idx
        p0 = ctrl_pts[max(0, idx - 1)]
        p1 = ctrl_pts[idx]
        p2 = ctrl_pts[min(n_ctrl - 1, idx + 1)]
        p3 = ctrl_pts[min(n_ctrl - 1, idx + 2)]
        t2 = lt * lt
        t3 = t2 * lt
        pt = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * lt
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        pts.append(pt)
    return pts


# ---------------------------------------------------------------------------
# MATERIAL CREATION
# ---------------------------------------------------------------------------
def set_node_input(bsdf, names, val):
    for nm in names:
        if nm in bsdf.inputs:
            bsdf.inputs[nm].default_value = val
            return


def create_or_get_hair_jasmine_materials():
    """
    Creates physically accurate PBR materials for Hair, Jasmine Petals, Calyx,
    and Garland Thread. Hair avoids anisotropy (Anisotropic=0.0) for WebGL safety.
    """
    mats = {}

    # 1. Mat_Hair_HighBun (Deep natural jet-black, lustrous sheen, WebGL-safe isotropic)
    mat_hair = bpy.data.materials.get("Mat_Hair_HighBun")
    if mat_hair is None:
        mat_hair = bpy.data.materials.new("Mat_Hair_HighBun")
    mat_hair.use_nodes = True
    tree_h = mat_hair.node_tree
    bsdf_h = next(n for n in tree_h.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdf_h, ["Base Color"], (0.014, 0.010, 0.009, 1.0))  # Deep natural jet-black
    set_node_input(bsdf_h, ["Roughness"], 0.36)
    set_node_input(bsdf_h, ["Specular IOR Level", "Specular"], 0.14)  # Soft silk-velvet sheen, zero plastic glare
    set_node_input(bsdf_h, ["Anisotropic", "Anisotropic Roughness"], 0.0)
    set_node_input(bsdf_h, ["Anisotropic Rotation"], 0.0)
    set_node_input(bsdf_h, ["Coat Weight", "Coat"], 0.0)
    set_node_input(bsdf_h, ["Subsurface Weight", "Subsurface"], 0.0)
    set_node_input(bsdf_h, ["Alpha"], 1.0)

    # Remove legacy hairline alpha link so hair mesh is solid opaque with zero dither holes
    vcol_hair = tree_h.nodes.get("Hair_Vertex_Alpha")
    if vcol_hair is not None:
        for link in list(tree_h.links):
            if link.from_node == vcol_hair:
                tree_h.links.remove(link)
        tree_h.nodes.remove(vcol_hair)
    mat_hair.blend_method = 'OPAQUE'

    # Rebuild directional fine strand bump for silky combed hair fibers
    old_bump = tree_h.nodes.get("Hair_Strand_Bump")
    if old_bump is not None:
        tree_h.nodes.remove(old_bump)
    bump_node = tree_h.nodes.new("ShaderNodeBump")
    bump_node.name = "Hair_Strand_Bump"
    bump_node.inputs["Strength"].default_value = 0.45
    bump_node.inputs["Distance"].default_value = 0.0009

    noise_node = tree_h.nodes.get("Hair_Strand_Noise") or tree_h.nodes.new("ShaderNodeTexNoise")
    noise_node.name = "Hair_Strand_Noise"
    noise_node.inputs["Scale"].default_value = 320.0
    noise_node.inputs["Detail"].default_value = 10.0
    noise_node.inputs["Roughness"].default_value = 0.60

    tex_coord = tree_h.nodes.get("ShaderNodeTexCoord") or tree_h.nodes.new("ShaderNodeTexCoord")
    mapping = tree_h.nodes.get("Hair_Strand_Mapping") or tree_h.nodes.new("ShaderNodeMapping")
    mapping.name = "Hair_Strand_Mapping"
    mapping.inputs["Scale"].default_value = (1.5, 42.0, 1.5)

    tree_h.links.new(tex_coord.outputs["UV"], mapping.inputs["Vector"])
    tree_h.links.new(mapping.outputs["Vector"], noise_node.inputs["Vector"])
    tree_h.links.new(noise_node.outputs["Fac"], bump_node.inputs["Height"])
    tree_h.links.new(bump_node.outputs["Normal"], bsdf_h.inputs["Normal"])

    mats["hair"] = mat_hair

    # 2. Mat_Jasmine_Petal (Creamy-ivory Malligai Poo with vertex color gradient + soft SSS)
    mat_petal = bpy.data.materials.get("Mat_Jasmine_Petal")
    if mat_petal is None:
        mat_petal = bpy.data.materials.new("Mat_Jasmine_Petal")
    mat_petal.use_nodes = True
    tree_p = mat_petal.node_tree
    bsdf_p = next(n for n in tree_p.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdf_p, ["Roughness"], 0.45)
    set_node_input(bsdf_p, ["Subsurface Weight", "Subsurface"], 0.28)
    set_node_input(bsdf_p, ["Subsurface Scale"], 0.003)
    set_node_input(bsdf_p, ["Subsurface Radius"], (1.00, 0.86, 0.62))
    set_node_input(bsdf_p, ["Sheen Weight", "Sheen"], 0.25)
    set_node_input(bsdf_p, ["Sheen Tint"], (0.99, 0.96, 0.86, 1.0))
    set_node_input(bsdf_p, ["Specular IOR Level", "Specular"], 0.38)
    set_node_input(bsdf_p, ["Base Color"], (0.980, 0.962, 0.895, 1.0))

    vcol_node = tree_p.nodes.get("Jasmine_Vertex_Color")
    if vcol_node is None:
        vcol_node = tree_p.nodes.new("ShaderNodeVertexColor")
        vcol_node.name = "Jasmine_Vertex_Color"
    vcol_node.layer_name = "Col"
    tree_p.links.new(vcol_node.outputs["Color"], bsdf_p.inputs["Base Color"])

    mats["petal"] = mat_petal

    # 3. Mat_Jasmine_Calyx (Fresh botanical green, subtle SSS, 0.42 roughness)
    mat_calyx = bpy.data.materials.get("Mat_Jasmine_Calyx")
    if mat_calyx is None:
        mat_calyx = bpy.data.materials.new("Mat_Jasmine_Calyx")
    mat_calyx.use_nodes = True
    tree_c = mat_calyx.node_tree
    bsdf_c = next(n for n in tree_c.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdf_c, ["Base Color"], (0.13, 0.30, 0.07, 1.0))
    set_node_input(bsdf_c, ["Roughness"], 0.42)
    set_node_input(bsdf_c, ["Subsurface Weight", "Subsurface"], 0.20)
    set_node_input(bsdf_c, ["Subsurface Radius"], (0.30, 0.60, 0.10))
    set_node_input(bsdf_c, ["Subsurface Scale"], 0.002)
    set_node_input(bsdf_c, ["Specular IOR Level", "Specular"], 0.26)
    mats["calyx"] = mat_calyx

    # 4. Mat_Garland_Thread (Natural straw/banana fiber cord)
    mat_thread = bpy.data.materials.get("Mat_Garland_Thread")
    if mat_thread is None:
        mat_thread = bpy.data.materials.new("Mat_Garland_Thread")
    mat_thread.use_nodes = True
    tree_t = mat_thread.node_tree
    bsdf_t = next(n for n in tree_t.nodes if n.type == "BSDF_PRINCIPLED")
    set_node_input(bsdf_t, ["Base Color"], (0.78, 0.73, 0.56, 1.0))
    set_node_input(bsdf_t, ["Roughness"], 0.68)
    set_node_input(bsdf_t, ["Specular IOR Level", "Specular"], 0.18)
    mats["thread"] = mat_thread

    return mats


# ---------------------------------------------------------------------------
# PLUMP 3D JASMINE GEOMETRY GENERATORS (Jasminum sambac)
# ---------------------------------------------------------------------------
def add_plump_jasmine_bud(
    bm,
    pos,
    rot_matrix,
    scale=0.0135,
    seed=1,
    mat_petal_idx=0,
    mat_calyx_idx=1,
):
    """
    Generates a plump, rounded, creamy-ivory Jasminum sambac bud (Mottu):
      - Full ovoid teardrop profile with rounded belly and soft blunt dome tip
        (zero spiky needle points).
      - 6-pointed green star calyx clasping the base.
      - Warm butter-cream to creamy-ivory gradient matching REFERENCE/FACE.png.
    """
    col_layer = bm.loops.layers.color.get("Col") or bm.loops.layers.color.new("Col")

    c_calyx = (0.14, 0.32, 0.08, 1.0)
    c_throat = (0.955, 0.905, 0.745, 1.0)
    c_body = (0.985, 0.968, 0.905, 1.0)
    c_tip = (0.992, 0.985, 0.950, 1.0)

    def xform(v):
        return pos + rot_matrix @ (v * scale)

    n_radial = 8
    n_rings = 7

    profile = [
        (0.00, 0.14, 0.00),   # stem junction
        (0.14, 0.34, 0.06),   # calyx rim
        (0.32, 0.51, 0.16),   # lower plump belly
        (0.50, 0.54, 0.30),   # max belly (plump Madurai Malli dome)
        (0.68, 0.46, 0.46),   # upper shoulder
        (0.84, 0.30, 0.64),   # soft rounded dome
        (0.95, 0.12, 0.80),   # blunt rounded apex ring
    ]

    rings = []
    for z_f, r_f, tw in profile:
        ring = []
        for i in range(n_radial):
            ang = 2.0 * math.pi * i / float(n_radial) + tw
            lobe = 1.0 + 0.06 * math.sin(ang * 5.0)
            rx = r_f * math.cos(ang) * lobe
            ry = r_f * math.sin(ang) * lobe
            ring.append(bm.verts.new(xform(Vector((rx, ry, z_f)))))
        rings.append(ring)

    v_tip = bm.verts.new(xform(Vector((0.0, 0.0, 0.99))))

    for r in range(n_rings - 1):
        r0 = rings[r]
        r1 = rings[r + 1]
        for i in range(n_radial):
            i_next = (i + 1) % n_radial
            f = bm.faces.new((r0[i], r0[i_next], r1[i_next], r1[i]))
            f.material_index = mat_petal_idx
            frac = (r + 0.5) / float(n_rings)
            col = [c_throat[k] * (1.0 - frac) + c_body[k] * frac for k in range(4)]
            for loop in f.loops:
                loop[col_layer] = col

    for i in range(n_radial):
        i_next = (i + 1) % n_radial
        f = bm.faces.new((rings[-1][i], rings[-1][i_next], v_tip))
        f.material_index = mat_petal_idx
        for loop in f.loops:
            loop[col_layer] = c_tip

    # Star-shaped green calyx at the base
    n_sep = 6
    v_stem = bm.verts.new(xform(Vector((0.0, 0.0, -0.18))))
    r_cal_base = 0.18
    v_cal_ring = [
        bm.verts.new(xform(Vector((
            r_cal_base * math.cos(2 * math.pi * k / n_sep),
            r_cal_base * math.sin(2 * math.pi * k / n_sep),
            -0.02,
        ))))
        for k in range(n_sep)
    ]
    for k in range(n_sep):
        kn = (k + 1) % n_sep
        f = bm.faces.new((v_stem, v_cal_ring[k], v_cal_ring[kn]))
        f.material_index = mat_calyx_idx
        for loop in f.loops:
            loop[col_layer] = c_calyx

    for k in range(n_sep):
        ang_s = 2.0 * math.pi * k / float(n_sep) + 0.12
        ca, sa = math.cos(ang_s), math.sin(ang_s)
        v_sep = bm.verts.new(xform(Vector((ca * 0.38, sa * 0.38, 0.24))))
        kn = (k + 1) % n_sep
        f = bm.faces.new((v_cal_ring[k], v_cal_ring[kn], v_sep))
        f.material_index = mat_calyx_idx
        for loop in f.loops:
            loop[col_layer] = c_calyx


def add_cupped_jasmine_blossom(
    bm,
    pos,
    rot_matrix,
    scale=0.0140,
    n_petals=7,
    open_factor=0.80,
    seed=1,
    mat_petal_idx=0,
    mat_calyx_idx=1,
):
    """
    Generates an authentic 3D Jasminum sambac half-open cupped blossom:
      - 6-8 rounded spoon-shaped petals with soft concave cupping (no sharp spikes).
      - Cylindrical corolla tube at base and green star calyx.
      - Creamy-ivory to pale butter-cream color gradient.
    """
    rng = random.Random(seed)
    col_layer = bm.loops.layers.color.get("Col") or bm.loops.layers.color.new("Col")

    c_throat = (0.955, 0.900, 0.735, 1.0)
    c_mid = (0.985, 0.968, 0.905, 1.0)
    c_tip = (0.992, 0.985, 0.945, 1.0)
    c_green = (0.14, 0.32, 0.07, 1.0)

    def xform(v):
        return pos + rot_matrix @ (v * scale)

    # Corolla tube
    n_seg = 8
    r_tube = 0.14
    h_tube = 0.24
    v_base = [
        bm.verts.new(xform(Vector((r_tube * math.cos(2 * math.pi * i / n_seg), r_tube * math.sin(2 * math.pi * i / n_seg), 0.0))))
        for i in range(n_seg)
    ]
    v_top = [
        bm.verts.new(xform(Vector((r_tube * 1.18 * math.cos(2 * math.pi * i / n_seg), r_tube * 1.18 * math.sin(2 * math.pi * i / n_seg), h_tube))))
        for i in range(n_seg)
    ]
    for i in range(n_seg):
        i_next = (i + 1) % n_seg
        f = bm.faces.new((v_base[i], v_base[i_next], v_top[i_next], v_top[i]))
        f.material_index = mat_petal_idx
        for loop in f.loops:
            loop[col_layer] = c_throat

    # Softly cupped rounded petals
    for p in range(n_petals):
        phi = (2.0 * math.pi * p / n_petals) + rng.uniform(-0.05, 0.05)
        rot_z = Matrix.Rotation(phi, 3, 'Z')

        p_len = rng.uniform(0.72, 0.84)
        p_wid = rng.uniform(0.45, 0.52)
        tilt_deg = rng.uniform(40.0, 56.0) * open_factor + (1.0 - open_factor) * 24.0

        verts_p = []
        for row in range(4):
            t_row = row / 3.0
            z_prof = h_tube + p_len * math.sin(math.radians(90 - tilt_deg)) * t_row - 0.08 * (t_row ** 2)
            rad_prof = r_tube * 1.18 + p_len * math.cos(math.radians(90 - tilt_deg)) * t_row

            if row == 0:
                w_row = p_wid * 0.30
            elif row == 1:
                w_row = p_wid * 0.94
            elif row == 2:
                w_row = p_wid * 0.98
            else:
                w_row = p_wid * 0.28  # Rounded petal tip

            cup_depth = 0.065 * math.sin(math.pi * t_row)

            row_v = []
            for col in [-1.0, 0.0, 1.0]:
                lx = rad_prof
                ly = col * (w_row * 0.5)
                lz = z_prof + (abs(col) * cup_depth)
                v_local = rot_z @ Vector((lx, ly, lz))
                row_v.append(bm.verts.new(xform(v_local)))
            verts_p.append(row_v)

        for r in range(3):
            for c in range(2):
                f = bm.faces.new((verts_p[r][c], verts_p[r][c + 1], verts_p[r + 1][c + 1], verts_p[r + 1][c]))
                f.material_index = mat_petal_idx
                frac = (r + 0.5) / 3.0
                col_interp = [
                    c_throat[k] * (1.0 - frac) + (c_mid[k] if frac < 0.65 else c_tip[k]) * frac
                    for k in range(4)
                ]
                for loop in f.loops:
                    loop[col_layer] = col_interp

    # Calyx
    n_sepals = 6
    v_stem_base = bm.verts.new(xform(Vector((0.0, 0.0, -0.18))))
    v_calyx_ring = [
        bm.verts.new(xform(Vector((r_tube * 0.72 * math.cos(2 * math.pi * k / n_sepals), r_tube * 0.72 * math.sin(2 * math.pi * k / n_sepals), -0.02))))
        for k in range(n_sepals)
    ]
    for k in range(n_sepals):
        kn = (k + 1) % n_sepals
        f = bm.faces.new((v_stem_base, v_calyx_ring[k], v_calyx_ring[kn]))
        f.material_index = mat_calyx_idx
        for loop in f.loops:
            loop[col_layer] = c_green

    for k in range(n_sepals):
        ang_s = 2.0 * math.pi * k / n_sepals
        ca, sa = math.cos(ang_s), math.sin(ang_s)
        v_tip = bm.verts.new(xform(Vector((ca * 0.34, sa * 0.34, 0.08))))
        kn = (k + 1) % n_sepals
        f = bm.faces.new((v_calyx_ring[k], v_calyx_ring[kn], v_tip))
        f.material_index = mat_calyx_idx
        for loop in f.loops:
            loop[col_layer] = c_green


# ---------------------------------------------------------------------------
# VOLUMINOUS CENTER-PARTED HAIR (CROWN, TEMPLES & BACK CASCADE)
# ---------------------------------------------------------------------------
def build_voluminous_cranial_crown_and_temples(
    bm,
    bvh,
    mat_hair_idx=0,
):
    """
    Constructs a sleek, naturally contoured center-parted cranial hair shell
    matching REFERENCE/FACE.png & HOST.png:
      - Smooth, sleek taper onto the forehead and front parting (lift ~5-12mm,
        zero bulky mushroom rim or pinched notch over the brow).
      - Generous lateral temple & side swell (+15-22mm outward, |X| ~ 0.102-0.108)
        framing the face softly and sweeping cleanly behind the ears.
      - Rich occiput volume feeding seamlessly into the cascading back locks.
    """
    uv_layer = bm.loops.layers.uv.verify()
    n_u = 48  # Front hairline -> crown -> occiput -> nape
    n_v = 28  # Perimeter edge (tv=0) -> center parting spine (tv=1)

    spine_ctrl = [
        Vector((0.0, -0.048, 1.802)),   # Front center part tip (Vagidu)
        Vector((0.0, -0.015, 1.838)),   # Upper forehead
        Vector((0.0, 0.042, 1.852)),    # Crown apex
        Vector((0.0, 0.118, 1.815)),    # Upper occiput
        Vector((0.0, 0.142, 1.745)),    # Mid occiput
    ]
    spine_pts = catmull_rom_spline(spine_ctrl, n_u)

    for sgn in (1.0, -1.0):
        edge_ctrl = [
            Vector((0.0, -0.048, 1.802)),               # Front center part tip
            Vector((sgn * 0.035, -0.043, 1.795)),       # Forehead arch
            Vector((sgn * 0.064, -0.022, 1.767)),       # Upper temple corner
            Vector((sgn * 0.078, 0.008, 1.748)),        # Temple above ear front
            Vector((sgn * 0.084, 0.056, 1.734)),        # Sweeping behind upper ear
            Vector((sgn * 0.076, 0.078, 1.668)),        # Behind ear / upper neck
            Vector((0.0, 0.105, 1.615)),                # Nape centerline
        ]
        edge_pts = catmull_rom_spline(edge_ctrl, n_u)

        verts_grid = []
        for iu in range(n_u):
            tu = iu / float(n_u - 1)
            p_edge = edge_pts[iu]
            p_spine = spine_pts[iu]

            row = []
            for iv in range(n_v):
                tv = iv / float(n_v - 1)
                p_interp = p_edge.lerp(p_spine, tv ** 0.92)

                loc, norm, _, _ = bvh.find_nearest(p_interp)
                if loc is None:
                    row.append(bm.verts.new(p_interp))
                    continue

                # Smooth continuous oval dome over forehead -> crown -> occiput (zero brow shelf)
                front_sleek = smoothstep(0.0, 0.55, tu)
                edge_taper = smoothstep(0.0, 0.24, tv)
                rim_keep = smoothstep(0.58, 0.82, tu)
                taper = max(edge_taper, rim_keep * 0.80) * (0.20 + 0.80 * smoothstep(0.0, 0.18, tu))

                back_boost = smoothstep(0.45, 0.95, tu)
                temple_band = math.exp(-((tu - 0.56) / 0.20) ** 2) * math.sin(math.pi * min(1.0, tv * 1.05))
                base_loft = 0.0038 + 0.0085 * front_sleek + 0.0020 * temple_band + 0.0105 * back_boost
                thick = base_loft * taper

                # Very soft, natural center parting crease (Vagidu): ~0.5mm gentle dip, zero cleft
                if tv > 0.86:
                    part_env = smoothstep(0.86, 1.0, tv)
                    part_fade = 1.0 - 0.75 * smoothstep(0.15, 0.68, tu)
                    thick -= 0.0005 * part_fade * (1.0 - math.cos(math.pi * part_env)) * 0.5

                # Subtle integrated temple wave above ear
                swept_wave = (
                    0.0016
                    * math.exp(-((tu - 0.50) / 0.18) ** 2)
                    * math.exp(-((tv - 0.25) / 0.16) ** 2)
                )

                # Fine sculpted longitudinal hair strand ridges
                ridge_amp = 0.0007 * min(1.0, tv * 2.5) * (0.35 + 0.65 * front_sleek) * (1.0 - 0.7 * smoothstep(0.85, 1.0, tv))
                strand_ridge = ridge_amp * (
                    math.sin(tu * 56.0 + tv * 6.0)
                    + 0.45 * math.sin(tu * 112.0 - tv * 4.0)
                )

                # Sleek natural oval crown + soft side temple swell (+1.4 to +1.8cm in |X|)
                lat_swell = Vector((
                    sgn * (0.0082 * temple_band + 0.0025 * smoothstep(0.52, 0.88, tu) * (1.0 - 0.5 * tv)),
                    0.0015 * back_boost,
                    0.0015 * smoothstep(0.38, 0.78, tu) * smoothstep(0.35, 0.85, tv),
                ))

                p_out = loc + norm * max(0.0004, thick + swept_wave + strand_ridge) + lat_swell
                if tv > 0.995:
                    tiny_gap = 0.0012 * (1.0 - smoothstep(0.0, 0.05, tu))
                    p_out.x = sgn * max(tiny_gap, 0.0001)

                row.append(bm.verts.new(p_out))
            verts_grid.append(row)

        for iu in range(n_u - 1):
            for iv in range(n_v - 1):
                v0 = verts_grid[iu][iv]
                v1 = verts_grid[iu + 1][iv]
                v2 = verts_grid[iu + 1][iv + 1]
                v3 = verts_grid[iu][iv + 1]
                if sgn > 0:
                    f = bm.faces.new((v0, v1, v2, v3))
                else:
                    f = bm.faces.new((v0, v3, v2, v1))
                f.material_index = mat_hair_idx
                u0, u1 = iu / float(n_u - 1), (iu + 1) / float(n_u - 1)
                v_0, v_1 = iv / float(n_v - 1), (iv + 1) / float(n_v - 1)
                f.loops[0][uv_layer].uv = (u0, v_0)
                f.loops[1][uv_layer].uv = (u1, v_0)
                f.loops[2][uv_layer].uv = (u1, v_1)
                f.loops[3][uv_layer].uv = (u0, v_1)


def build_thick_back_cascade(bm, mat_hair_idx=0):
    """
    Constructs a sculpted, organically curved cascading back hair mass
    tucked softly behind the ears, neck, and shoulders (Z ~ 1.78 down to
    feathered wave-lock tips at Z ~ 1.40 - 1.47). Uses an almond-curved
    cross-section tapering inward around the upper back/trapezius with deep
    vertical wave-lock grooves (zero flat sideboards!).
    """
    uv_layer = bm.loops.layers.uv.verify()
    n_z = 30
    n_ring = 44

    z_levels = [1.780 - (1.780 - 1.405) * (iz / float(n_z - 1)) for iz in range(n_z)]

    rings = []
    for iz, z_base in enumerate(z_levels):
        tz = iz / float(n_z - 1)

        # Organically tapers inward behind the neck/trapezius & down the upper back (zero flat flaps!)
        if z_base > 1.66:
            t_top = smoothstep(1.78, 1.66, z_base)
            half_w = 0.072 + 0.006 * t_top
        elif z_base > 1.54:
            t_mid = smoothstep(1.66, 1.54, z_base)
            half_w = 0.078 - 0.012 * t_mid
        else:
            t_bot = smoothstep(1.54, 1.405, z_base)
            half_w = 0.066 - 0.016 * (t_bot ** 1.15)

        # Curves smoothly behind occiput -> nape -> upper back/blouse
        y_back_center = (
            0.162
            + 0.014 * math.exp(-((z_base - 1.69) / 0.08) ** 2)
            - 0.022 * smoothstep(1.72, 1.78, z_base)
            - 0.024 * smoothstep(1.62, 1.405, z_base)
        )

        if z_base > 1.66:
            y_front_center = 0.114
            y_front_side = 0.088
        elif z_base > 1.54:
            t_n = smoothstep(1.66, 1.54, z_base)
            y_front_center = 0.114 + 0.010 * t_n
            y_front_side = 0.088 + 0.018 * t_n
        else:
            t_b = smoothstep(1.54, 1.405, z_base)
            y_front_center = 0.126 + 0.008 * t_b
            y_front_side = 0.106 + 0.024 * t_b

        tip_taper = smoothstep(0.0, 0.16, tz) * (1.0 - 0.85 * smoothstep(0.76, 1.0, tz))

        ring = []
        for ir in range(n_ring):
            ang = 2.0 * math.pi * ir / float(n_ring)
            x_norm = -math.cos(ang)
            is_back = math.sin(ang) >= 0.0
            arc_depth = abs(math.sin(ang))

            # Slight organic lateral wave in lock silhouette
            x_lock_sway = 0.003 * math.sin(tz * 6.5 + x_norm * 3.0) * smoothstep(0.25, 0.90, tz)
            x = x_norm * half_w + x_lock_sway

            # Soft feathered multi-lock tips between Z=1.40..1.47
            z_wave = 0.0
            if tz > 0.55:
                lock_wave = (
                    0.024 * math.cos(x_norm * math.pi * 2.5)
                    + 0.010 * math.sin(x_norm * math.pi * 5.5)
                )
                z_wave = lock_wave * smoothstep(0.55, 1.0, tz)
            z = z_base + z_wave

            # Deep sculpted vertical wave-lock grooves across BOTH back & curved side wrap
            tress_wave = (
                0.0042 * math.sin(x_norm * 18.0 + tz * 6.0)
                + 0.0020 * math.cos(x_norm * 36.0 - tz * 4.0)
            ) * (0.40 + 0.60 * arc_depth)

            # Curved almond edge (pulls side rim softly backward behind neck/jasmine)
            y_side = y_front_side + 0.016 * (1.0 - smoothstep(1.68, 1.48, z_base)) + 0.012 * (x_norm ** 2)
            if is_back:
                y_raw = y_side + (y_back_center - y_side) * (arc_depth ** 0.60) + tress_wave
            else:
                pallu_clear = 0.016 * smoothstep(0.15, 0.85, x_norm) * smoothstep(1.54, 1.40, z_base)
                y_inner = y_side + (y_front_center - y_side) * (arc_depth ** 0.78) + pallu_clear
                y_raw = y_inner

            y_mid = 0.5 * (y_side + y_back_center)
            y = y_mid + (y_raw - y_mid) * (0.16 + 0.84 * tip_taper)

            ring.append(bm.verts.new(Vector((x, y, z))))
        rings.append(ring)

    for iz in range(n_z - 1):
        r0 = rings[iz]
        r1 = rings[iz + 1]
        for ir in range(n_ring):
            ir_n = (ir + 1) % n_ring
            f = bm.faces.new((r0[ir], r0[ir_n], r1[ir_n], r1[ir]))
            f.material_index = mat_hair_idx
            u0, u1 = ir / float(n_ring), (ir + 1) / float(n_ring)
            v0, v1 = iz / float(n_z - 1), (iz + 1) / float(n_z - 1)
            f.loops[0][uv_layer].uv = (u0, v0)
            f.loops[1][uv_layer].uv = (u1, v0)
            f.loops[2][uv_layer].uv = (u1, v1)
            f.loops[3][uv_layer].uv = (u0, v1)

    for end_ring, flip in ((rings[0], True), (rings[-1], False)):
        center = sum((v.co for v in end_ring), Vector()) / float(n_ring)
        vc = bm.verts.new(center)
        for ir in range(n_ring):
            ir_n = (ir + 1) % n_ring
            f = bm.faces.new((end_ring[ir_n], end_ring[ir], vc) if flip else (end_ring[ir], end_ring[ir_n], vc))
            f.material_index = mat_hair_idx


# ---------------------------------------------------------------------------
# TWIN CASCADING JASMINE GARLANDS (MALLIGAI POO STRANDS - MATCHING FACE.PNG & HOST.PNG)
# ---------------------------------------------------------------------------
def _sample_shoulder_surface_z(x, y, side_sign):
    """
    If Blouse_Kanjeevaram / Saree_Pallu / Skin_NeckChest exist in scene,
    queries their upper surface Z at (x, y) so the lower garland rests flush
    on top of the shoulder/pallu without floating or clipping.
    """
    candidates = ["Saree_Pallu", "Blouse_Kanjeevaram", "Skin_NeckChest"] if side_sign > 0 else ["Blouse_Kanjeevaram", "Skin_NeckChest"]
    best_z = None
    for oname in candidates:
        obj = bpy.data.objects.get(oname)
        if obj is None or obj.type != 'MESH':
            continue
        bvh_o = BVHTree.FromPolygons([v.co for v in obj.data.vertices], [p.vertices for p in obj.data.polygons])
        loc, _, _, _ = bvh_o.ray_cast(Vector((x, y, 1.70)), Vector((0.0, 0.0, -1.0)), 0.45)
        if loc is not None:
            if best_z is None or loc.z > best_z:
                best_z = loc.z
    return best_z


def build_cascading_jasmine_garland(
    bm,
    side_sign,
    mat_petal_idx=0,
    mat_calyx_idx=1,
    mat_thread_idx=2,
    seed=108,
):
    """
    Constructs a lush, thick, shingled South Indian cascading Malligai Poo
    garland (~28mm dia) tucking naturally out from the thick hair behind the ear,
    hugging behind the ear & Jhumka, curving over the trapezius, and resting
    organically on the shoulder/saree front matching REFERENCE/FACE.png & HOST.png.
    """
    rng = random.Random(seed + int(side_sign * 50))
    sgn = side_sign

    if sgn > 0:
        ctrl_pts = [
            Vector((sgn * 0.078, 0.072, 1.740)),   # Tucked inside thick hair behind upper ear
            Vector((sgn * 0.094, 0.056, 1.694)),   # Hugging behind ear helix
            Vector((sgn * 0.102, 0.034, 1.635)),   # Framing behind gold Jhumka
            Vector((sgn * 0.108, 0.004, 1.572)),   # Side of neck / trapezius
            Vector((sgn * 0.112, -0.028, 1.542)),  # Shoulder crest over pallu
            Vector((sgn * 0.109, -0.068, 1.518)),  # Front shoulder pallu drape
            Vector((sgn * 0.101, -0.102, 1.474)),  # Front chest over saree pallu
            Vector((sgn * 0.094, -0.124, 1.434)),  # Garland lower tip
        ]
    else:
        ctrl_pts = [
            Vector((sgn * 0.078, 0.072, 1.740)),   # Tucked inside thick hair behind upper ear
            Vector((sgn * 0.094, 0.056, 1.694)),   # Hugging behind ear helix
            Vector((sgn * 0.102, 0.034, 1.635)),   # Framing behind gold Jhumka
            Vector((sgn * 0.108, 0.004, 1.568)),   # Side of neck / trapezius
            Vector((sgn * 0.111, -0.026, 1.526)),  # Shoulder crest on blouse
            Vector((sgn * 0.108, -0.062, 1.488)),  # Front blouse shoulder
            Vector((sgn * 0.100, -0.090, 1.448)),  # Upper chest over blouse
            Vector((sgn * 0.092, -0.104, 1.422)),  # Garland lower tip
        ]

    for idx in range(4, len(ctrl_pts)):
        p = ctrl_pts[idx]
        surf_z = _sample_shoulder_surface_z(p.x, p.y, sgn)
        if surf_z is not None:
            ctrl_pts[idx] = Vector((p.x, p.y, max(p.z, surf_z + 0.013)))

    n_eval_rings = 54
    spline_pts = catmull_rom_spline(ctrl_pts, n_eval_rings)

    # Core fiber cord
    cord_rad = 0.0020
    cord_rings = []
    for i, p in enumerate(spline_pts):
        i_next = min(n_eval_rings - 1, i + 1)
        i_prev = max(0, i - 1)
        tang = (spline_pts[i_next] - spline_pts[i_prev]).normalized()
        n1 = tang.cross(Vector((0.0, -1.0, 0.0))).normalized()
        n2 = tang.cross(n1).normalized()

        ring = []
        for k in range(6):
            ka = 2.0 * math.pi * k / 6.0
            p_v = p + (n1 * math.cos(ka) + n2 * math.sin(ka)) * cord_rad
            ring.append(bm.verts.new(p_v))
        cord_rings.append(ring)

    for i in range(n_eval_rings - 1):
        r0 = cord_rings[i]
        r1 = cord_rings[i + 1]
        for k in range(6):
            kn = (k + 1) % 6
            f = bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
            f.material_index = mat_thread_idx

    # Populate with densely shingled plump buds & soft cupped blossoms
    for i, p in enumerate(spline_pts):
        tf = i / float(n_eval_rings - 1)
        i_next = min(n_eval_rings - 1, i + 1)
        i_prev = max(0, i - 1)
        tang = (spline_pts[i_next] - spline_pts[i_prev]).normalized()
        n1 = tang.cross(Vector((0.0, -1.0, 0.0))).normalized()
        n2 = tang.cross(n1).normalized()

        plush = 0.62 + 0.50 * math.sin(math.pi * (0.04 + 0.92 * tf))
        n_buds = 7 if 0.14 < tf < 0.84 else 5
        phase = (i % 2) * (math.pi / float(n_buds)) + (i * 0.42)

        for bi in range(n_buds):
            ang = phase + (2.0 * math.pi * bi / float(n_buds)) + rng.uniform(-0.10, 0.10)
            radial = (n1 * math.cos(ang) + n2 * math.sin(ang)).normalized()

            fl_base = p + radial * (0.0052 * plush)
            # Shingled predominantly along garland cascade for soft braided look
            fl_dir = (tang * 0.68 + radial * 0.36 + Vector((0.0, -0.05, 0.0))).normalized()

            rot_align = get_align_matrix(Vector((0.0, 0.0, 1.0)), fl_dir)
            roll = Matrix.Rotation(rng.uniform(0.0, 2.0 * math.pi), 3, fl_dir)
            rot_final = roll @ rot_align

            fl_scale = rng.uniform(0.0128, 0.0150) * plush

            is_blossom = (bi % 3 == 0 and 0.12 < tf < 0.88)
            if is_blossom:
                add_cupped_jasmine_blossom(
                    bm,
                    pos=fl_base,
                    rot_matrix=rot_final,
                    scale=fl_scale * 0.92,
                    n_petals=7,
                    open_factor=0.72,
                    seed=seed + i * 29 + bi * 7,
                    mat_petal_idx=mat_petal_idx,
                    mat_calyx_idx=mat_calyx_idx,
                )
            else:
                add_plump_jasmine_bud(
                    bm,
                    pos=fl_base,
                    rot_matrix=rot_final,
                    scale=fl_scale,
                    seed=seed + i * 19 + bi * 11,
                    mat_petal_idx=mat_petal_idx,
                    mat_calyx_idx=mat_calyx_idx,
                )


# ---------------------------------------------------------------------------
# EAR JASMINE CLUSTERS (BEHIND-EAR TUCK TRANSITION)
# ---------------------------------------------------------------------------
def build_ear_jasmine_clusters(
    bm,
    bvh,
    mat_petal_idx=0,
    mat_calyx_idx=1,
    seed=55,
):
    """
    Constructs subtle, tucked Malligai Poo sprigs nestled cleanly behind the
    upper ear helix (Y ~ +0.060..+0.074, Z ~ 1.720..1.742) so the cascading
    garlands emerge organically out of the thick hair without temple spikes.
    """
    rng = random.Random(seed)

    ear_centers = [
        ("Left", 1.0, Vector((0.084, 0.064, 1.732))),
        ("Right", -1.0, Vector((-0.084, 0.064, 1.732))),
    ]

    for _, sgn, base_pos in ear_centers:
        offsets = [
            (Vector((sgn * 0.002, -0.004, 0.006)), 7, True, 0.0130),
            (Vector((sgn * 0.005, 0.005, 0.008)), 7, False, 0.0132),
            (Vector((sgn * 0.004, 0.012, 0.002)), 6, True, 0.0128),
            (Vector((sgn * 0.007, 0.002, -0.005)), 0, True, 0.0124),
            (Vector((sgn * 0.006, 0.010, -0.008)), 0, True, 0.0120),
        ]

        for idx, (d_pos, n_petals, is_bud, fl_scale) in enumerate(offsets):
            pos_fl = base_pos + d_pos
            loc, norm, _, _ = bvh.find_nearest(pos_fl)
            if loc is not None and (pos_fl - loc).length < 0.005:
                pos_fl = loc + norm * 0.006

            # Angled smoothly downward & backward along garland flow (zero sideways temple poke)
            fan_dir = Vector((sgn * 0.42, 0.15, -0.88)).normalized()
            rot_align = get_align_matrix(Vector((0.0, 0.0, 1.0)), fan_dir)
            roll = Matrix.Rotation(rng.uniform(0.0, 2.0 * math.pi), 3, fan_dir)
            rot_final = roll @ rot_align

            if is_bud:
                add_plump_jasmine_bud(
                    bm,
                    pos=pos_fl,
                    rot_matrix=rot_final,
                    scale=fl_scale,
                    seed=seed + idx * 23 + (100 if sgn > 0 else 200),
                    mat_petal_idx=mat_petal_idx,
                    mat_calyx_idx=mat_calyx_idx,
                )
            else:
                add_cupped_jasmine_blossom(
                    bm,
                    pos=pos_fl,
                    rot_matrix=rot_final,
                    scale=fl_scale,
                    n_petals=n_petals,
                    open_factor=0.78,
                    seed=seed + idx * 41 + (100 if sgn > 0 else 200),
                    mat_petal_idx=mat_petal_idx,
                    mat_calyx_idx=mat_calyx_idx,
                )


# ---------------------------------------------------------------------------
# HAIR CURVES FLOW (BLENDER 5.3 HAIR CURVES OVER VOLUMINOUS HAIR MESH)
# ---------------------------------------------------------------------------
def sweep_hair_curves_into_voluminous_style(curves_obj, bvh_head, hair_obj):
    """
    Updates Curves_Host_Scalp strands so they follow the lush center-parted
    voluminous Hair_Host_HighBun mesh: sweeping cleanly from the center parting
    and forehead over the thick temple puffs, tucking behind the ears, and
    cascading down the back hair mass (Z ~ 1.38 - 1.46).
    """
    if curves_obj is None or curves_obj.type != 'CURVES' or hair_obj is None:
        return

    c_data = curves_obj.data
    n_points = len(c_data.points)
    n_curves = len(c_data.curves)
    if n_curves == 0 or n_points == 0:
        return

    bvh_hair = BVHTree.FromPolygons(
        [v.co for v in hair_obj.data.vertices],
        [p.vertices for p in hair_obj.data.polygons],
    )

    pts_per_curve = n_points // n_curves
    print(f"[HairJasmine] Updating {n_curves} Curves_Host_Scalp strands over voluminous hair mesh...")

    pos_array = np.empty(n_points * 3, dtype=np.float32)
    c_data.points.foreach_get("position", pos_array)
    pos_reshaped = pos_array.reshape(n_curves, pts_per_curve, 3)

    rng = random.Random(2026)
    new_pos = pos_reshaped.copy()

    for ci in range(n_curves):
        root_orig = Vector(pos_reshaped[ci, 0])
        sgn = 1.0 if root_orig.x >= 0.0 else -1.0

        # Snap root onto the new voluminous hair cap surface (keeping center part hairline)
        loc_r, norm_r, _, _ = bvh_hair.find_nearest(root_orig)
        if loc_r is not None:
            root = loc_r + norm_r * 0.0005
        else:
            root = root_orig
        new_pos[ci, 0] = (root.x, root.y, root.z)

        target_x = root.x * 0.72 + rng.uniform(-0.004, 0.004)
        target_y = rng.uniform(0.138, 0.168)
        target_z = rng.uniform(1.410, 1.485)

        for si in range(1, pts_per_curve):
            ts = si / float(pts_per_curve - 1)
            if ts < 0.45:
                th = ts / 0.45
                # Follow outer cranial dome smoothly on first segments so curves stay OUTSIDE mesh
                mid_x = root.x + (target_x - root.x) * (th ** 1.15) + sgn * 0.010 * math.sin(math.pi * th) * smoothstep(0.020, 0.065, abs(root.x))
                mid_y = root.y + (0.195 - root.y) * (th ** 1.05)
                mid_z = root.z + (1.68 - root.z) * (th ** 1.20)
                probe = Vector((mid_x, mid_y, mid_z))
            else:
                td = (ts - 0.45) / 0.55
                base_pt = Vector(new_pos[ci, max(0, si - 1)])
                probe = base_pt.lerp(Vector((target_x, target_y, target_z)), 0.35 + 0.65 * td)
                probe.z = 1.68 + (target_z - 1.68) * td

            loc_h, norm_h, _, _ = bvh_hair.find_nearest(probe)
            if loc_h is not None:
                p_out = loc_h + norm_h * (0.0020 + 0.0016 * math.sin(math.pi * ts))
            else:
                p_out = probe
            new_pos[ci, si] = (p_out.x, p_out.y, p_out.z)

    c_data.points.foreach_set("position", new_pos.ravel())
    print("[HairJasmine] Curves_Host_Scalp strands updated over voluminous hair silhouette!")


# ---------------------------------------------------------------------------
# MESH & OBJECT ASSEMBLY WITH RIGGING
# ---------------------------------------------------------------------------
def assign_head_weights_and_parent(obj, arm_obj, weight_fn=None):
    """Assigns weights to both Rig_Host (DEF-spine.*) and Armature (Head/Neck/Spine2) bones."""
    if arm_obj is None:
        return
    obj.parent = arm_obj
    mod = obj.modifiers.get("Armature")
    if mod is None:
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    if weight_fn is None:
        vg_names = ["Head", "head", "DEF-spine.006"]
        vgs = [obj.vertex_groups.get(nm) or obj.vertex_groups.new(name=nm) for nm in vg_names]
        all_indices = list(range(len(obj.data.vertices)))
        for vg in vgs:
            vg.add(all_indices, 1.0, "REPLACE")
    else:
        vg_cache = {}
        for v in obj.data.vertices:
            wdict = weight_fn(v.co)
            tot = sum(max(0.0, float(w)) for w in wdict.values())
            if tot <= 1e-6:
                continue
            for bname, w in wdict.items():
                if bname not in vg_cache:
                    vg_cache[bname] = obj.vertex_groups.get(bname) or obj.vertex_groups.new(name=bname)
                vg_cache[bname].add([v.index], float(w) / tot, "REPLACE")


def create_mesh_object(
    name,
    bm,
    materials,
    arm_obj=None,
    weight_fn=None,
    coll=None,
):
    """Finalizes bmesh into bpy.data.objects, assigns materials, smooths shading, and rigs."""
    old_obj = bpy.data.objects.get(name)
    if old_obj is not None:
        bpy.data.objects.remove(old_obj, do_unlink=True)
    old_mesh = bpy.data.meshes.get(name)
    if old_mesh is not None:
        bpy.data.meshes.remove(old_mesh, do_unlink=True)

    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    target_coll = coll if coll is not None else bpy.context.scene.collection
    target_coll.objects.link(obj)

    for mat in materials:
        if mat is not None:
            mesh.materials.append(mat)

    if arm_obj is not None:
        assign_head_weights_and_parent(obj, arm_obj, weight_fn=weight_fn)

    print(f"Created {name}: {len(mesh.vertices)} verts, {len(mesh.polygons)} polys.")
    return obj


# ---------------------------------------------------------------------------
# MASTER BUILD FUNCTION FOR HOST HERO
# ---------------------------------------------------------------------------
def build_hero_hair_and_jasmine(
    head_obj=None,
    arm_obj=None,
    target_coll=None,
):
    """
    Master pipeline entry point. Constructs:
      1. Hair_Host_HighBun: Thick, lustrous center-parted cranial crown, temple
         waves/twists tucked behind ears, and voluminous cascading back hair.
      2. Jasmine_CascadingGarland_Left & _Right: Twin lush creamy-ivory Malligai Poo
         garlands emerging from inside the behind-ear hair onto both shoulders.
      3. Jasmine_EarClusters: Subtle tucked sprigs bridging hair into garlands.
      4. Completely removes Jasmine_Gajra_Wreath (no round top wreath halo!).
      5. Updates Curves_Host_Scalp strands to flow over the voluminous hair mesh.
    """
    if head_obj is None:
        head_obj = bpy.data.objects.get("Host_Head_Hero") or bpy.data.objects.get("Head_Mesh")
    if head_obj is None:
        raise RuntimeError("No head object found in scene ('Host_Head_Hero' or 'Head_Mesh')")

    if arm_obj is None:
        arm_obj = bpy.data.objects.get("Rig_Host") or bpy.data.objects.get("Armature")

    bvh = BVHTree.FromPolygons(
        [v.co for v in head_obj.data.vertices],
        [p.vertices for p in head_obj.data.polygons],
    )

    mats = create_or_get_hair_jasmine_materials()

    # Smooth multi-bone weight function compatible with both Rig_Host & Armature
    def w_upper_cascade(co):
        if co.z >= 1.66:
            return {"Head": 1.0, "head": 1.0, "DEF-spine.006": 1.0}
        if co.z >= 1.54:
            t = float(smoothstep(1.54, 1.66, co.z))
            return {
                "Head": t, "head": t, "DEF-spine.006": t,
                "Neck": 1.0 - t, "neck": 1.0 - t, "DEF-spine.005": 1.0 - t,
            }
        t = float(smoothstep(1.42, 1.54, co.z))
        return {
            "Neck": t, "neck": t, "DEF-spine.005": t,
            "Spine2": 1.0 - t, "spine": 1.0 - t, "DEF-spine.003": 1.0 - t,
        }

    # 1. Build Full Voluminous Center-Parted Hair (Crown + Temples + Back Cascade)
    bm_hair = bmesh.new()
    build_voluminous_cranial_crown_and_temples(bm_hair, bvh, mat_hair_idx=0)
    build_thick_back_cascade(bm_hair, mat_hair_idx=0)
    hair_obj = create_mesh_object(
        "Hair_Host_HighBun",
        bm_hair,
        [mats["hair"]],
        arm_obj=arm_obj,
        weight_fn=w_upper_cascade,
        coll=target_coll,
    )

    # 2. Remove Jasmine_Gajra_Wreath completely (no round top wreath halo!)
    for wreath_name in ("Jasmine_Gajra_Wreath",):
        w_obj = bpy.data.objects.get(wreath_name)
        if w_obj is not None:
            bpy.data.objects.remove(w_obj, do_unlink=True)
            print(f"[HairJasmine] Removed top wreath halo: {wreath_name}")
        w_mesh = bpy.data.meshes.get(wreath_name)
        if w_mesh is not None and w_mesh.users == 0:
            bpy.data.meshes.remove(w_mesh, do_unlink=True)

    # 3. Build Twin Cascading Malligai Poo Garlands (matching FACE.png & HOST.png)
    cascading_objs = []
    for side_name, side_sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm_casc = bmesh.new()
        build_cascading_jasmine_garland(
            bm_casc,
            side_sign=side_sgn,
            mat_petal_idx=0,
            mat_calyx_idx=1,
            mat_thread_idx=2,
            seed=2026,
        )
        c_obj = create_mesh_object(
            f"Jasmine_CascadingGarland_{side_name}",
            bm_casc,
            [mats["petal"], mats["calyx"], mats["thread"]],
            arm_obj=arm_obj,
            weight_fn=w_upper_cascade,
            coll=target_coll,
        )
        cascading_objs.append(c_obj)

    # 4. Build Behind-Ear Jasmine Tuck Clusters
    bm_ears = bmesh.new()
    build_ear_jasmine_clusters(
        bm_ears,
        bvh,
        mat_petal_idx=0,
        mat_calyx_idx=1,
        seed=55,
    )
    ear_obj = create_mesh_object(
        "Jasmine_EarClusters",
        bm_ears,
        [mats["petal"], mats["calyx"]],
        arm_obj=arm_obj,
        coll=target_coll,
    )

    # 5. Update Curves_Host_Scalp strands to flow over the thick hair mesh
    curves_scalp = bpy.data.objects.get("Curves_Host_Scalp")
    if curves_scalp is not None:
        sweep_hair_curves_into_voluminous_style(curves_scalp, bvh, hair_obj)

    # 6. Remove legacy low-sagging objects
    for old_name in [
        "Hair_SouthIndian",
        "Hair_Host_Full",
        "Jasmine_Garland_Left",
        "Jasmine_Garland_Right",
        "Jasmine_Calyx_Left",
        "Jasmine_Calyx_Right",
    ]:
        o = bpy.data.objects.get(old_name)
        if o is not None:
            bpy.data.objects.remove(o, do_unlink=True)
            print(f"[HairJasmine] Removed legacy object: {old_name}")

    return {
        "hair_bun": hair_obj,
        "gajra": None,
        "cascading_garlands": cascading_objs,
        "ear_clusters": ear_obj,
        "materials": mats,
    }


# ---------------------------------------------------------------------------
# VERIFICATION RENDERING
# ---------------------------------------------------------------------------
def setup_verification_cameras_and_lights():
    """Sets up dedicated verification cameras and lighting to inspect hair & jasmine."""
    scene = bpy.context.scene

    lights = [
        ("Light_Bun_BackRim", "SPOT", Vector((0.0, 1.25, 2.15)), Vector((0.0, 0.12, 1.72)), 85.0, 0.55),
        ("Light_Bun_KeySide", "AREA", Vector((0.65, 0.65, 1.95)), Vector((0.0, 0.12, 1.72)), 65.0, 0.40),
        ("Light_Ear_Key", "AREA", Vector((0.75, -0.25, 1.75)), Vector((0.0, 0.0, 1.66)), 55.0, 0.35),
    ]
    for name, ltype, pos, target, energy, size in lights:
        l_obj = bpy.data.objects.get(name)
        if l_obj is None:
            light_data = bpy.data.lights.new(name=name, type=ltype)
            l_obj = bpy.data.objects.new(name=name, object_data=light_data)
            scene.collection.objects.link(l_obj)
        l_obj.location = pos
        l_obj.data.energy = energy
        if ltype == "AREA":
            l_obj.data.size = size
        elif ltype == "SPOT":
            l_obj.data.spot_size = math.radians(65)
        dir_t = (target - pos).normalized()
        l_obj.rotation_euler = dir_t.to_track_quat('-Z', 'Y').to_euler()

    cameras = [
        ("Cam_Verify_Bun_Rear", Vector((0.0, 0.88, 1.66)), Vector((0.0, 0.12, 1.62)), 75.0),
        ("Cam_Verify_Bun_ThreeQuarter", Vector((0.55, -0.82, 1.72)), Vector((0.0, 0.02, 1.62)), 75.0),
        ("Cam_Verify_Ear_Closeup", Vector((0.36, 0.02, 1.71)), Vector((0.088, 0.045, 1.69)), 95.0),
        ("Cam_Verify_Beauty_Portrait", Vector((0.0, -1.15, 1.66)), Vector((0.0, 0.0, 1.60)), 75.0),
    ]

    cam_objs = {}
    for cam_name, pos, target, flen in cameras:
        cam_obj = bpy.data.objects.get(cam_name)
        if cam_obj is None:
            cam_data = bpy.data.cameras.new(cam_name)
            cam_obj = bpy.data.objects.new(cam_name, cam_data)
            scene.collection.objects.link(cam_obj)
        cam_obj.location = pos
        cam_obj.data.lens = flen
        dir_t = (target - pos).normalized()
        cam_obj.rotation_euler = dir_t.to_track_quat('-Z', 'Y').to_euler()
        cam_objs[cam_name] = cam_obj

    return cam_objs


def render_verification_views(out_dir=HERO_RENDERS_DIR):
    """Renders verification images using Blender."""
    os.makedirs(out_dir, exist_ok=True)
    scene = bpy.context.scene
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 1280
    scene.render.resolution_percentage = 100

    if scene.render.engine not in ["CYCLES", "BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"]:
        scene.render.engine = "BLENDER_EEVEE_NEXT"

    cam_objs = setup_verification_cameras_and_lights()

    views = [
        ("Cam_Verify_Bun_Rear", os.path.join(out_dir, "verify_hair_bun_rear.png")),
        ("Cam_Verify_Bun_ThreeQuarter", os.path.join(out_dir, "verify_hair_bun_3quarter.png")),
        ("Cam_Verify_Ear_Closeup", os.path.join(out_dir, "verify_ear_jasmine.png")),
        ("Cam_Verify_Beauty_Portrait", os.path.join(out_dir, "verify_host_beauty.png")),
    ]

    rendered_paths = []
    for cam_name, out_path in views:
        cam = cam_objs[cam_name]
        scene.camera = cam
        scene.render.filepath = out_path
        print(f"[Render] Rendering {cam_name} -> {out_path} ...")
        bpy.ops.render.render(write_still=True)
        rendered_paths.append(out_path)
        print(f"[Render] Finished {out_path}")

    return rendered_paths


# ---------------------------------------------------------------------------
# MAIN SCRIPT EXECUTION
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("Executing hero_host_hair_jasmine.py in Blender 5.3")
    print("=" * 70)

    build_hero_hair_and_jasmine()
    print("[HairJasmine] Geometry & Materials built successfully!")

    cur_blend = bpy.data.filepath
    if cur_blend and os.path.exists(cur_blend):
        bpy.ops.wm.save_mainfile(filepath=cur_blend)
        print(f"[HairJasmine] Saved updated scene to: {cur_blend}")

    rendered = render_verification_views()
    print("[HairJasmine] Verification renders complete:")
    for p in rendered:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
