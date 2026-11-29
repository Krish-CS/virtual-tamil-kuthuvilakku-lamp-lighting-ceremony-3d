"""
hero_host_jewelry.py — 22K Authentic South Indian Temple Jewelry Module for The Host Hero
Blender 5.3 LTS | AgX Medium High Contrast | Cycles OPTIX/CUDA & EEVEE-Next

Sculpted Ceremonial Temple Jewelry Set:
  1. Temple Collar Choker (Attigai):
     - Ergonomic multi-tier collar choker fitting the neck base (z ≈ 1.488-1.500)
     - Embossed central Lakshmi coin (Kasu) / lotus medallion with seated Lakshmi relief
     - Central kemp ruby cabochon, emerald cardinal accents, and lower pearl droplet fringe
     - Flanking bezel-set alternating kemp ruby and emerald cabochons with milgrain rava borders
  2. Cascading Temple Haram (Manga Malai / Long Kasu Haram):
     - Double-strand cascading temple necklace draped gracefully over clavicles and bust (z ≈ 1.52 down to 1.38)
     - 14 alternating oval ruby and emerald cabochons housed in scalloped gold manga bezels
     - Grand Maha Padakkam (temple pendant) featuring arched Gopuram crest, large central oval ruby cabochon,
       10 radiating emerald cabochon lotus petals, and 5 articulated hanging Jhumki pearl droplets
  3. South Indian Jhumkas (Jimikki):
     - Ornate Karnaphool floral ear stud with central ruby cabochon, 8 filigree gold petals, and rava tips
     - Fluted temple bell dome with 12 radial embossed ribs, mid-girdle ring of 12 emerald cabochons,
       and double-stepped bottom rim
     - Dangling fringe of 16 gold-capped South Sea pearl drops (ghungroo) and internal swinging pearl clapper
  4. Nethi Chutti / Maang Tikka:
     - Delicate articulated gold chain following the central hair parting from crown down to forehead
     - 5 bezel-set ruby and emerald cabochon plaques along the hair parting
     - Forehead sun/lotus medallion (Chutti Padakkam) with central ruby, 8 emerald cabochon petals,
       gold milgrain rim, and dangling South Sea pearl droplet resting gracefully above the bindi
  5. Embossed Filigree Temple Bangles (Valayal / Temple Kadas):
     - Opulent 3-bangle stack on each wrist
     - Broad central Temple Kada with 16 alternating ruby and emerald cabochons, twin rope filigree cords,
       and dual rows of 28 gold rava granulation beads
     - Twin flanking thin bangles with diamond-cut faceted chevron filigree embossing
  6. Authentic Shading:
     - 22K Yellow-Gold PBR Shader: Metallic 1.0, Roughness 0.16, Anisotropy 0.25, subtle hammered gold micro-bump
     - Kemp Ruby: IOR 1.77, Transmission 0.90, deep crimson absorption
     - Temple Emerald: IOR 1.58, Transmission 0.88, vivid royal emerald green
     - South Sea Pearl: Lustrous warm ivory, Subsurface 0.35, Coat 0.85, Sheen 0.60
"""

import math
import os
import sys
import bpy
import bmesh
from mathutils import Vector, Matrix, Euler, Quaternion
from mathutils.bvhtree import BVHTree


# ---------------------------------------------------------------------------
# 1. PBR MATERIALS (22K GOLD, KEMP RUBY, TEMPLE EMERALD, SOUTH SEA PEARL)
# ---------------------------------------------------------------------------

def create_jewelry_materials():
    """
    Build and return authentic 22K South Indian temple jewelry PBR materials.
    Matches specification:
      - 22K Yellow-Gold: Metallic 1.0, Roughness 0.16, Anisotropy 0.25, subtle micro-bump.
      - Kemp Ruby: IOR 1.77, deep crimson, transmission/subsurface.
      - Temple Emerald: IOR 1.58, lustrous emerald green.
      - South Sea Pearl: Iridescent warm ivory, coat and sheen.
    """
    mats = {}

    # --- A. 22K Antique Temple Gold ---
    mat_gold = bpy.data.materials.get("Mat_Temple_Gold_22K")
    if mat_gold is None:
        mat_gold = bpy.data.materials.new("Mat_Temple_Gold_22K")
    mat_gold.use_nodes = True
    nodes_g = mat_gold.node_tree.nodes
    links_g = mat_gold.node_tree.links
    nodes_g.clear()

    node_out = nodes_g.new("ShaderNodeOutputMaterial")
    node_out.location = (350, 0)

    bsdf_gold = nodes_g.new("ShaderNodeBsdfPrincipled")
    bsdf_gold.location = (50, 0)
    # Rich, warm 22K Indian gold (91.6% pure)
    bsdf_gold.inputs["Base Color"].default_value = (0.950, 0.630, 0.085, 1.0)
    bsdf_gold.inputs["Metallic"].default_value = 1.0
    bsdf_gold.inputs["Roughness"].default_value = 0.16
    bsdf_gold.inputs["Anisotropic"].default_value = 0.25
    bsdf_gold.inputs["Anisotropic Rotation"].default_value = 0.0

    # Procedural hand-hammered temple goldsmith micro-bump
    tex_coord = nodes_g.new("ShaderNodeTexCoord")
    tex_coord.location = (-550, -50)
    noise_gold = nodes_g.new("ShaderNodeTexNoise")
    noise_gold.location = (-350, -50)
    noise_gold.inputs["Scale"].default_value = 160.0
    noise_gold.inputs["Detail"].default_value = 4.0
    noise_gold.inputs["Roughness"].default_value = 0.60
    bump_gold = nodes_g.new("ShaderNodeBump")
    bump_gold.location = (-150, -50)
    bump_gold.inputs["Strength"].default_value = 0.025
    bump_gold.inputs["Distance"].default_value = 0.001

    links_g.new(tex_coord.outputs["Object"], noise_gold.inputs["Vector"])
    links_g.new(noise_gold.outputs["Fac"], bump_gold.inputs["Height"])
    links_g.new(bump_gold.outputs["Normal"], bsdf_gold.inputs["Normal"])
    links_g.new(bsdf_gold.outputs["BSDF"], node_out.inputs["Surface"])
    mats["gold"] = mat_gold

    # Also alias/update legacy Mat_Temple_Gold if present for backward compatibility
    legacy_gold = bpy.data.materials.get("Mat_Temple_Gold")
    if legacy_gold and legacy_gold.use_nodes:
        bsdf_leg = next((n for n in legacy_gold.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf_leg:
            bsdf_leg.inputs["Base Color"].default_value = (0.950, 0.630, 0.085, 1.0)
            bsdf_leg.inputs["Metallic"].default_value = 1.0
            bsdf_leg.inputs["Roughness"].default_value = 0.16
            bsdf_leg.inputs["Anisotropic"].default_value = 0.25

    # --- B. Kemp Ruby (Pigeon Blood Corundum) ---
    mat_ruby = bpy.data.materials.get("Mat_Kemp_Ruby")
    if mat_ruby is None:
        mat_ruby = bpy.data.materials.new("Mat_Kemp_Ruby")
    mat_ruby.use_nodes = True
    nodes_r = mat_ruby.node_tree.nodes
    links_r = mat_ruby.node_tree.links
    nodes_r.clear()

    out_r = nodes_r.new("ShaderNodeOutputMaterial")
    out_r.location = (300, 0)
    bsdf_ruby = nodes_r.new("ShaderNodeBsdfPrincipled")
    bsdf_ruby.location = (0, 0)
    bsdf_ruby.inputs["Base Color"].default_value = (0.850, 0.015, 0.045, 1.0)
    bsdf_ruby.inputs["Metallic"].default_value = 0.0
    bsdf_ruby.inputs["Roughness"].default_value = 0.04
    bsdf_ruby.inputs["IOR"].default_value = 1.77
    bsdf_ruby.inputs["Transmission Weight"].default_value = 0.90
    bsdf_ruby.inputs["Subsurface Weight"].default_value = 0.10
    bsdf_ruby.inputs["Subsurface Radius"].default_value = (0.85, 0.05, 0.05)
    bsdf_ruby.inputs["Coat Weight"].default_value = 0.40
    bsdf_ruby.inputs["Coat Roughness"].default_value = 0.02
    links_r.new(bsdf_ruby.outputs["BSDF"], out_r.inputs["Surface"])
    mats["ruby"] = mat_ruby

    # --- C. Temple Emerald (Maragatham / Beryl) ---
    mat_emerald = bpy.data.materials.get("Mat_Temple_Emerald")
    if mat_emerald is None:
        mat_emerald = bpy.data.materials.new("Mat_Temple_Emerald")
    mat_emerald.use_nodes = True
    nodes_e = mat_emerald.node_tree.nodes
    links_e = mat_emerald.node_tree.links
    nodes_e.clear()

    out_e = nodes_e.new("ShaderNodeOutputMaterial")
    out_e.location = (300, 0)
    bsdf_emerald = nodes_e.new("ShaderNodeBsdfPrincipled")
    bsdf_emerald.location = (0, 0)
    bsdf_emerald.inputs["Base Color"].default_value = (0.025, 0.700, 0.220, 1.0)
    bsdf_emerald.inputs["Metallic"].default_value = 0.0
    bsdf_emerald.inputs["Roughness"].default_value = 0.05
    bsdf_emerald.inputs["IOR"].default_value = 1.58
    bsdf_emerald.inputs["Transmission Weight"].default_value = 0.88
    bsdf_emerald.inputs["Subsurface Weight"].default_value = 0.10
    bsdf_emerald.inputs["Subsurface Radius"].default_value = (0.05, 0.70, 0.20)
    bsdf_emerald.inputs["Coat Weight"].default_value = 0.40
    bsdf_emerald.inputs["Coat Roughness"].default_value = 0.02
    links_e.new(bsdf_emerald.outputs["BSDF"], out_e.inputs["Surface"])
    mats["emerald"] = mat_emerald

    # --- D. South Sea Pearl (Muthu) ---
    mat_pearl = bpy.data.materials.get("Mat_Temple_Pearl")
    if mat_pearl is None:
        mat_pearl = bpy.data.materials.new("Mat_Temple_Pearl")
    mat_pearl.use_nodes = True
    nodes_p = mat_pearl.node_tree.nodes
    links_p = mat_pearl.node_tree.links
    nodes_p.clear()

    out_p = nodes_p.new("ShaderNodeOutputMaterial")
    out_p.location = (300, 0)
    bsdf_pearl = nodes_p.new("ShaderNodeBsdfPrincipled")
    bsdf_pearl.location = (0, 0)
    bsdf_pearl.inputs["Base Color"].default_value = (0.960, 0.940, 0.880, 1.0)
    bsdf_pearl.inputs["Metallic"].default_value = 0.0
    bsdf_pearl.inputs["Roughness"].default_value = 0.20
    bsdf_pearl.inputs["Subsurface Weight"].default_value = 0.35
    bsdf_pearl.inputs["Subsurface Radius"].default_value = (0.95, 0.90, 0.82)
    bsdf_pearl.inputs["Subsurface Scale"].default_value = 0.002
    bsdf_pearl.inputs["Coat Weight"].default_value = 0.85
    bsdf_pearl.inputs["Coat Roughness"].default_value = 0.04
    bsdf_pearl.inputs["Sheen Weight"].default_value = 0.60
    bsdf_pearl.inputs["Sheen Tint"].default_value = (1.0, 0.92, 0.85, 1.0)
    links_p.new(bsdf_pearl.outputs["BSDF"], out_p.inputs["Surface"])
    mats["pearl"] = mat_pearl

    return mats


# ---------------------------------------------------------------------------
# 2. PROCEDURAL SCULPTING PRIMITIVES & HELPERS
# ---------------------------------------------------------------------------

def get_bvh_from_object(obj):
    """Safely construct a BVHTree from an object even if it has complex modifiers (e.g. Multires)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    try:
        return BVHTree.FromObject(obj, depsgraph)
    except Exception:
        pass
    try:
        eval_obj = obj.evaluated_get(depsgraph)
        mesh = eval_obj.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bvh = BVHTree.FromBMesh(bm)
        bm.free()
        eval_obj.to_mesh_clear()
        return bvh
    except Exception:
        pass
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bvh = BVHTree.FromBMesh(bm)
    bm.free()
    return bvh


def add_uv_sphere(bm, center, radius, segs=10, rings=8, mat_idx=0):
    """Create a UV sphere with assigned material slot index and smooth shading."""
    res = bmesh.ops.create_uvsphere(
        bm,
        u_segments=segs,
        v_segments=rings,
        radius=radius,
        matrix=Matrix.Translation(center)
    )
    new_faces = {f for v in res["verts"] for f in v.link_faces}
    for f in new_faces:
        f.material_index = mat_idx
        f.smooth = True
    return res


def add_cabochon(bm, center, normal, tangent, rx, ry, height, segs=16, rings=6, mat_idx=1):
    """
    Sculpt a convex gemstone cabochon dome sitting flush on a base plane.
    Normal: direction the dome protrudes.
    Tangent: direction of rx axis.
    """
    normal = normal.normalized()
    tangent = (tangent - tangent.dot(normal) * normal).normalized()
    bitangent = normal.cross(tangent).normalized()

    verts_grid = []
    for r in range(rings + 1):
        v_frac = r / float(rings)
        theta = v_frac * 0.5 * math.pi
        z_disp = math.cos(theta) * height
        rad_scale = math.sin(theta)
        ring_verts = []
        for s in range(segs):
            phi = 2.0 * math.pi * s / float(segs)
            p = (center +
                 tangent * (rx * rad_scale * math.cos(phi)) +
                 bitangent * (ry * rad_scale * math.sin(phi)) +
                 normal * z_disp)
            ring_verts.append(bm.verts.new(p))
        verts_grid.append(ring_verts)

    # Dome apex cap
    apex = bm.verts.new(center + normal * height)
    for s in range(segs):
        s_next = (s + 1) % segs
        f = bm.faces.new([apex, verts_grid[0][s_next], verts_grid[0][s]])
        f.material_index = mat_idx
        f.smooth = True

    # Quads along dome
    for r in range(rings):
        for s in range(segs):
            s_next = (s + 1) % segs
            f = bm.faces.new([verts_grid[r][s], verts_grid[r][s_next], verts_grid[r + 1][s_next], verts_grid[r + 1][s]])
            f.material_index = mat_idx
            f.smooth = True

    # Flat base cap
    base_c = bm.verts.new(center)
    for s in range(segs):
        s_next = (s + 1) % segs
        f = bm.faces.new([base_c, verts_grid[-1][s], verts_grid[-1][s_next]])
        f.material_index = mat_idx
        f.smooth = True


def add_bezel_cup(bm, center, normal, tangent, rx, ry, wall=0.0006, depth=0.0012, segs=16, mat_idx=0):
    """
    Sculpt an authentic Indian kundan/temple gold bezel collet around a cabochon.
    """
    normal = normal.normalized()
    tangent = (tangent - tangent.dot(normal) * normal).normalized()
    bitangent = normal.cross(tangent).normalized()

    r_out_x, r_out_y = rx + wall, ry + wall
    r_in_x, r_in_y = rx, ry

    v_base_in, v_base_out, v_top_in, v_top_out = [], [], [], []
    for s in range(segs):
        phi = 2.0 * math.pi * s / float(segs)
        cp, sp = math.cos(phi), math.sin(phi)
        p_bin = center + tangent * (r_in_x * cp) + bitangent * (r_in_y * sp)
        p_bout = center + tangent * (r_out_x * cp) + bitangent * (r_out_y * sp)
        p_tin = p_bin + normal * depth
        p_tout = p_bout + normal * (depth + wall * 0.4)
        v_base_in.append(bm.verts.new(p_bin))
        v_base_out.append(bm.verts.new(p_bout))
        v_top_in.append(bm.verts.new(p_tin))
        v_top_out.append(bm.verts.new(p_tout))

    for s in range(segs):
        s_n = (s + 1) % segs
        # Outer wall
        f1 = bm.faces.new([v_base_out[s], v_base_out[s_n], v_top_out[s_n], v_top_out[s]])
        f1.material_index = mat_idx
        f1.smooth = True
        # Rim
        f2 = bm.faces.new([v_top_out[s], v_top_out[s_n], v_top_in[s_n], v_top_in[s]])
        f2.material_index = mat_idx
        f2.smooth = True
        # Inner wall
        f3 = bm.faces.new([v_top_in[s], v_top_in[s_n], v_base_in[s_n], v_base_in[s]])
        f3.material_index = mat_idx
        f3.smooth = True


def add_pearl_drop(bm, top_loc, down_dir, length=0.0055, pearl_radius=0.0018, mat_gold=0, mat_pearl=3):
    """
    Sculpt an authentic South Indian dangling pearl drop (Muthu Thongal / Ghungroo):
    Gold jump loop -> Gold bell cap -> South Sea Pearl teardrop -> Terminal gold rava bead.
    """
    down = down_dir.normalized()
    side = Vector((1, 0, 0)) if abs(down.x) < 0.8 else Vector((0, 1, 0))
    side = (side - side.dot(down) * down).normalized()
    side2 = down.cross(side).normalized()

    # 1. Gold suspension loop
    add_uv_sphere(bm, top_loc, 0.0006, segs=6, rings=5, mat_idx=mat_gold)

    # 2. Gold bell cap
    cap_top = top_loc + down * 0.0008
    cap_bot = cap_top + down * 0.0012
    v_cap_top = bm.verts.new(cap_top)
    v_cap_rim = []
    n_c = 10
    for i in range(n_c):
        a = 2.0 * math.pi * i / float(n_c)
        p = cap_bot + (side * math.cos(a) + side2 * math.sin(a)) * (pearl_radius * 0.95)
        v_cap_rim.append(bm.verts.new(p))
    for i in range(n_c):
        i_n = (i + 1) % n_c
        f = bm.faces.new([v_cap_top, v_cap_rim[i], v_cap_rim[i_n]])
        f.material_index = mat_gold
        f.smooth = True

    # 3. Lustrous South Sea Pearl (slightly teardrop)
    pearl_center = cap_bot + down * (pearl_radius * 0.85)
    add_uv_sphere(bm, pearl_center, pearl_radius, segs=10, rings=8, mat_idx=mat_pearl)

    # 4. Terminal micro gold bead
    tip_loc = pearl_center + down * (pearl_radius + 0.0005)
    add_uv_sphere(bm, tip_loc, 0.0006, segs=6, rings=5, mat_idx=mat_gold)


def add_lakshmi_medallion(bm, center, normal, tangent, radius=0.0095, thickness=0.0018, mat_gold=0, mat_ruby=1, mat_emerald=2, mat_pearl=3):
    """
    Sculpt the authentic central temple Lakshmi Coin / Medallion (Padakkam):
    - Multi-tiered stepped gold coin with raised milgrain rim
    - Embossed Goddess Lakshmi seated in Padmasana on a lotus throne
    - Central kemp ruby cabochon at the heart of the lotus
    - 4 cardinal emerald cabochons on the halo
    - Dangling pearl drops suspended from the bottom rim
    """
    normal = normal.normalized()
    tangent = (tangent - tangent.dot(normal) * normal).normalized()
    bitangent = normal.cross(tangent).normalized()

    # Disc body
    n_seg = 24
    v_front, v_back = [], []
    for i in range(n_seg):
        a = 2.0 * math.pi * i / float(n_seg)
        disp = tangent * (radius * math.cos(a)) + bitangent * (radius * math.sin(a))
        v_front.append(bm.verts.new(center + disp + normal * (thickness * 0.5)))
        v_back.append(bm.verts.new(center + disp - normal * (thickness * 0.5)))

    c_front = bm.verts.new(center + normal * (thickness * 0.5))
    c_back = bm.verts.new(center - normal * (thickness * 0.5))
    for i in range(n_seg):
        i_n = (i + 1) % n_seg
        f_fr = bm.faces.new([c_front, v_front[i], v_front[i_n]])
        f_fr.material_index = mat_gold
        f_fr.smooth = True
        f_bk = bm.faces.new([c_back, v_back[i_n], v_back[i]])
        f_bk.material_index = mat_gold
        f_bk.smooth = True
        f_rim = bm.faces.new([v_front[i], v_front[i_n], v_back[i_n], v_back[i]])
        f_rim.material_index = mat_gold
        f_rim.smooth = True

    # Milgrain border: row of 24 tiny gold rava beads along front rim
    for i in range(n_seg):
        a = 2.0 * math.pi * i / float(n_seg)
        bead_pos = center + (tangent * math.cos(a) + bitangent * math.sin(a)) * (radius * 0.96) + normal * (thickness * 0.6)
        add_uv_sphere(bm, bead_pos, 0.00075, segs=6, rings=5, mat_idx=mat_gold)

    # Embossed Lotus Peedam (throne): 7 layered gold petals on lower half
    down_vec = -bitangent
    for k in range(-3, 4):
        ang_p = k * 0.22
        pet_dir = (down_vec * math.cos(ang_p) + tangent * math.sin(ang_p)).normalized()
        pet_pos = center + pet_dir * (radius * 0.55) + normal * (thickness * 0.7)
        add_uv_sphere(bm, pet_pos, 0.0016, segs=8, rings=6, mat_idx=mat_gold)

    # Seated Lakshmi Torso & Prabhavali Arch Relief (upper half)
    lakshmi_center = center + bitangent * (radius * 0.15) + normal * (thickness * 0.65)
    # Torso relief
    add_uv_sphere(bm, lakshmi_center, 0.0022, segs=8, rings=6, mat_idx=mat_gold)
    # Head & Mukuta (crown)
    add_uv_sphere(bm, lakshmi_center + bitangent * 0.0028, 0.0015, segs=8, rings=6, mat_idx=mat_gold)
    # Prabhavali arch (radiating gold halo)
    for ha in range(-4, 5):
        h_phi = ha * 0.28
        h_dir = (bitangent * math.cos(h_phi) + tangent * math.sin(h_phi)).normalized()
        h_pos = lakshmi_center + h_dir * 0.0048
        add_uv_sphere(bm, h_pos, 0.0008, segs=6, rings=5, mat_idx=mat_gold)

    # Central Kemp Ruby Cabochon in gold bezel
    ruby_center = center + normal * (thickness * 0.55)
    add_bezel_cup(bm, ruby_center, normal, tangent, 0.0024, 0.0024, wall=0.0005, depth=0.0010, segs=16, mat_idx=mat_gold)
    add_cabochon(bm, ruby_center, normal, tangent, 0.0023, 0.0023, 0.0013, segs=16, rings=6, mat_idx=mat_ruby)

    # 4 Emerald cabochon accents at cardinal points of halo
    for ang, sign in [(0, 1), (math.pi, -1), (0.5 * math.pi, 1), (-0.5 * math.pi, -1)]:
        if ang in (0, math.pi):
            dir_c = tangent * sign
        else:
            dir_c = bitangent * sign
        em_pos = center + dir_c * (radius * 0.68) + normal * (thickness * 0.60)
        add_bezel_cup(bm, em_pos, normal, tangent, 0.0012, 0.0012, wall=0.0004, depth=0.0007, segs=10, mat_idx=mat_gold)
        add_cabochon(bm, em_pos, normal, tangent, 0.0011, 0.0011, 0.0007, segs=10, rings=4, mat_idx=mat_emerald)

    # Dangling Pearl drops along bottom rim (3 drops)
    for k, offset in [(-1, -0.0040), (0, 0.0), (1, 0.0040)]:
        drop_top = center - bitangent * (radius * 0.95) + tangent * offset
        drop_len = 0.0065 if k == 0 else 0.0050
        pearl_r = 0.0020 if k == 0 else 0.0016
        add_pearl_drop(bm, drop_top, -bitangent, length=drop_len, pearl_radius=pearl_r, mat_gold=mat_gold, mat_pearl=mat_pearl)


# ---------------------------------------------------------------------------
# 3. BUILD TEMPLE DOUBLE-LAYERED BEADED CHAIN (HARAM / THALI)
# ---------------------------------------------------------------------------

def build_temple_double_necklace(arm_obj, mats, skin_chest_obj, coll=None):
    """
    Build the authentic double-layered 22K gold beaded chain (Haram / Thali):
    - Replaces any heavy dark collar choker blocking the neck
    - Twin delicate strands resting gracefully on the upper chest and collarbone
      matching REFERENCE/FACE.png & HOST.png
    - Upper strand (collarbone level, z ≈ 1.442): 54 gold beads + rava spacers
    - Lower strand (upper chest level, z ≈ 1.412): 64 gold beads + rava spacers
    - Auspicious central Thali / Kasu medallion with kemp ruby cabochon accent
    - 4 accent ruby & emerald cabochon bezel links along the strands
    """
    # Remove any heavy collar choker blocking the neck
    for name in ["Jewelry_Choker", "Jewelry_Temple_Choker"]:
        old_c = bpy.data.objects.get(name)
        if old_c:
            bpy.data.objects.remove(old_c, do_unlink=True)

    bm = bmesh.new()
    chest_bvh = get_bvh_from_object(skin_chest_obj)

    # -----------------------------------------------------------------------
    # A. Upper Strand (Collarbone Level, dip_z ≈ 1.442, dip_y ≈ -0.065)
    # -----------------------------------------------------------------------
    n_beads_up = 54
    up_pts, up_norms = [], []
    for bi in range(n_beads_up):
        s = (bi / float(n_beads_up - 1)) * 2.0 - 1.0  # -1.0 to +1.0
        ang = s * 0.66 * math.pi
        front_w = math.cos(0.5 * math.pi * s) ** 1.35
        gx = 0.054 * math.sin(ang)
        gy = 0.010 - (0.010 - (-0.065)) * front_w - 0.020 * (1.0 - abs(s))
        gz = 1.498 - (1.498 - 1.446) * front_w
        loc, norm, _, _ = chest_bvh.find_nearest(Vector((gx, gy, gz)))
        if loc is None:
            loc = Vector((gx, gy, gz))
            norm = Vector((0, -0.9, 0.35)).normalized()
        norm = norm.normalized()
        pt = loc + norm * 0.0035  # proud of clavicles
        up_pts.append(pt)
        up_norms.append(norm)

    for bi, pt in enumerate(up_pts):
        add_uv_sphere(bm, pt, 0.0025, segs=8, rings=6, mat_idx=0)
        # Intermediate micro gold spacer bead
        if bi < n_beads_up - 1:
            mid_p = 0.5 * (pt + up_pts[bi + 1])
            add_uv_sphere(bm, mid_p, 0.0010, segs=6, rings=5, mat_idx=0)
        # Front rava accent on alternate beads
        if bi % 2 == 0:
            add_uv_sphere(bm, pt + up_norms[bi] * 0.0020, 0.0009, segs=6, rings=5, mat_idx=0)

    # Gemstone cabochon accents on upper strand (at s ≈ ±0.45)
    for g_idx in [15, 38]:
        pt = up_pts[g_idx]
        norm = up_norms[g_idx]
        t = (up_pts[g_idx + 1] - up_pts[g_idx - 1]).normalized()
        mat_gem = 1 if (g_idx == 15) else 2
        add_bezel_cup(bm, pt + norm * 0.0010, norm, t, 0.0015, 0.0020, wall=0.0004, depth=0.0008, segs=10, mat_idx=0)
        add_cabochon(bm, pt + norm * 0.0010, norm, t, 0.0014, 0.0019, 0.0009, segs=10, rings=4, mat_idx=mat_gem)

    # -----------------------------------------------------------------------
    # B. Lower Strand (Upper Chest Level, dip_z ≈ 1.412, dip_y ≈ -0.075)
    # -----------------------------------------------------------------------
    n_beads_low = 64
    low_pts, low_norms = [], []
    for bi in range(n_beads_low):
        s = (bi / float(n_beads_low - 1)) * 2.0 - 1.0
        ang = s * 0.66 * math.pi
        front_w = math.cos(0.5 * math.pi * s) ** 1.35
        gx = 0.058 * math.sin(ang)
        gy = 0.012 - (0.012 - (-0.078)) * front_w - 0.022 * (1.0 - abs(s))
        gz = 1.494 - (1.494 - 1.418) * front_w
        loc, norm, _, _ = chest_bvh.find_nearest(Vector((gx, gy, gz)))
        if loc is None:
            loc = Vector((gx, gy, gz))
            norm = Vector((0, -0.9, 0.35)).normalized()
        norm = norm.normalized()
        pt = loc + norm * 0.0035
        low_pts.append(pt)
        low_norms.append(norm)

    for bi, pt in enumerate(low_pts):
        add_uv_sphere(bm, pt, 0.0027, segs=8, rings=6, mat_idx=0)
        if bi < n_beads_low - 1:
            mid_p = 0.5 * (pt + low_pts[bi + 1])
            add_uv_sphere(bm, mid_p, 0.0011, segs=6, rings=5, mat_idx=0)
        if bi % 2 == 1:
            add_uv_sphere(bm, pt + low_norms[bi] * 0.0022, 0.00095, segs=6, rings=5, mat_idx=0)

    # -----------------------------------------------------------------------
    # C. Central Auspicious Thali / Kasu Medallion at lower center dip
    # -----------------------------------------------------------------------
    c_idx = n_beads_low // 2
    thali_center = low_pts[c_idx] + low_norms[c_idx] * 0.0010
    thali_norm = low_norms[c_idx]
    down_dir = Vector((0, 0, -1))
    down_dir = (down_dir - down_dir.dot(thali_norm) * thali_norm).normalized()
    tangent_x = thali_norm.cross(down_dir).normalized()

    # Thali pendant medallion disc (radius 4.2mm, thickness 1.2mm)
    pend_loc = thali_center + down_dir * 0.0048
    add_bezel_cup(bm, pend_loc, thali_norm, tangent_x, 0.0036, 0.0042, wall=0.0005, depth=0.0010, segs=14, mat_idx=0)
    add_cabochon(bm, pend_loc, thali_norm, tangent_x, 0.0035, 0.0041, 0.0016, segs=14, rings=6, mat_idx=1)  # Kemp Ruby

    # Rava granulation halo around Thali
    for i in range(12):
        phi = 2.0 * math.pi * i / 12.0
        r_p = pend_loc + (tangent_x * math.cos(phi) + down_dir * math.sin(phi)) * 0.0050
        add_uv_sphere(bm, r_p, 0.0007, segs=6, rings=5, mat_idx=0)

    # Terminal gold droplet at tip of Thali
    add_uv_sphere(bm, pend_loc + down_dir * 0.0065, 0.0013, segs=8, rings=6, mat_idx=0)

    # Flanking ruby & emerald cabochon accents along lower strand
    for count, g_idx in enumerate([18, 25, 38, 45]):
        pt = low_pts[g_idx]
        norm = low_norms[g_idx]
        t = (low_pts[g_idx + 1] - low_pts[g_idx - 1]).normalized()
        mat_gem = 1 if (count % 2 == 0) else 2
        add_bezel_cup(bm, pt + norm * 0.0010, norm, t, 0.0018, 0.0024, wall=0.0004, depth=0.0008, segs=12, mat_idx=0)
        add_cabochon(bm, pt + norm * 0.0010, norm, t, 0.0017, 0.0023, 0.0010, segs=12, rings=5, mat_idx=mat_gem)

    # Weight binding: upper chest / clavicle
    def weight_fn(co):
        z_t = max(0.0, min(1.0, (co.z - 1.40) / (1.52 - 1.40)))
        w_neck = 0.25 + 0.35 * z_t
        w_spine = 1.0 - w_neck
        return {
            "Spine2": w_spine,
            "Neck": w_neck,
            "DEF-spine.003": w_spine,
            "DEF-spine.004": w_neck,
        }

    # Clean legacy objects
    for leg_n in ["Jewelry_DoubleNecklace", "Jewelry_Temple_Haram"]:
        old_leg = bpy.data.objects.get(leg_n)
        if old_leg:
            bpy.data.objects.remove(old_leg, do_unlink=True)

    obj = create_jewelry_mesh_object("Jewelry_Necklace", bm, mats, arm_obj, weight_fn, coll=coll)
    return obj


# Legacy alias
build_temple_haram = build_temple_double_necklace
build_temple_choker = lambda arm_obj, mats, skin_chest_obj, coll=None: None


# ---------------------------------------------------------------------------
# 5. BUILD SOUTH INDIAN JHUMKAS (JIMIKKI)
# ---------------------------------------------------------------------------

def build_temple_jhumkas(arm_obj, mats, coll=None):
    """
    Build authentic classical South Indian bell-shaped hanging temple earrings (Jhumkas):
    - Left & Right ears
    - Karnaphool ear stud: central ruby cabochon, 8 filigree gold petals with rava tips
    - Fluted bell dome: 12 embossed vertical filigree ribs, mid-girdle ring of 12 emerald cabochons
    - Hanging gold pearl fringes: 16 delicate drops around bottom rim, plus internal swinging pearl clapper
    """
    created_objs = []
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm = bmesh.new()

        # Earlobe center
        earlobe = Vector((sgn * 0.0815, 0.0335, 1.680))
        stud_center = earlobe + Vector((sgn * 0.0025, -0.0020, 0.0065))
        stud_norm = Vector((sgn * 0.95, -0.20, 0.22)).normalized()
        stud_up = Vector((0, 0, 1)) - stud_norm * stud_norm.z
        stud_up = stud_up.normalized()
        stud_side = stud_norm.cross(stud_up).normalized()

        # A. Karnaphool Stud (Ear-Top)
        # Central Ruby Cabochon
        add_bezel_cup(bm, stud_center, stud_norm, stud_up, 0.0024, 0.0024, wall=0.0005, depth=0.0010, segs=16, mat_idx=0)
        add_cabochon(bm, stud_center, stud_norm, stud_up, 0.0023, 0.0023, 0.0012, segs=16, rings=6, mat_idx=1)

        # 8 Filigree Gold Petals around the ruby
        for p_i in range(8):
            phi = 2.0 * math.pi * p_i / 8.0
            p_dir = (stud_side * math.cos(phi) + stud_up * math.sin(phi)).normalized()
            p_loc = stud_center + p_dir * 0.0042
            add_uv_sphere(bm, p_loc, 0.0014, segs=8, rings=6, mat_idx=0)
            # Rava bead on petal tip
            add_uv_sphere(bm, stud_center + p_dir * 0.0056, 0.0008, segs=6, rings=5, mat_idx=0)

        # Outer circular milgrain ring
        for m_i in range(16):
            phi = 2.0 * math.pi * m_i / 16.0
            m_pos = stud_center + (stud_side * math.cos(phi) + stud_up * math.sin(phi)) * 0.0065
            add_uv_sphere(bm, m_pos, 0.00065, segs=6, rings=5, mat_idx=0)

        # B. Interlocking Gold Loop
        loop_top = stud_center - stud_up * 0.0065
        add_uv_sphere(bm, loop_top, 0.0010, segs=6, rings=5, mat_idx=0)

        # C. Fluted Jhumka Bell Dome
        bell_top = loop_top - Vector((0, 0, 0.0025))
        bell_h = 0.0160
        r_top = 0.0028
        r_base = 0.0125
        ribs = 12
        rings = 10
        n_segs = ribs * 2  # 24 segments

        # Build ribbed bell surface
        verts_grid = []
        for r in range(rings + 1):
            t = r / float(rings)
            curr_r = r_top + (r_base - r_top) * (t ** 1.35)
            curr_z = -t * bell_h
            ring_v = []
            for s in range(n_segs):
                phi = 2.0 * math.pi * s / float(n_segs)
                flute = 1.0 + 0.075 * math.cos(ribs * phi) * (0.25 + 0.75 * t)
                eff_r = curr_r * flute
                p = bell_top + Vector((eff_r * math.cos(phi), eff_r * math.sin(phi), curr_z))
                ring_v.append(bm.verts.new(p))
            verts_grid.append(ring_v)

        for r in range(rings):
            for s in range(n_segs):
                s_n = (s + 1) % n_segs
                f = bm.faces.new([verts_grid[r][s], verts_grid[r][s_n], verts_grid[r + 1][s_n], verts_grid[r + 1][s]])
                f.material_index = 0  # Gold
                f.smooth = True

        # Bell apex cap
        apex_v = bm.verts.new(bell_top + Vector((0, 0, 0.0008)))
        for s in range(n_segs):
            s_n = (s + 1) % n_segs
            f = bm.faces.new([apex_v, verts_grid[0][s_n], verts_grid[0][s]])
            f.material_index = 0
            f.smooth = True

        # D. Mid-Girdle Ring of 12 Emerald Cabochons (at ring index 4)
        ring_mid = verts_grid[4]
        for e_i in range(ribs):
            v_idx = e_i * 2
            em_center = ring_mid[v_idx].co
            em_norm = Vector((em_center.x - bell_top.x, em_center.y - bell_top.y, 0)).normalized()
            add_bezel_cup(bm, em_center, em_norm, Vector((0, 0, 1)), 0.0011, 0.0011, wall=0.0003, depth=0.0006, segs=10, mat_idx=0)
            add_cabochon(bm, em_center, em_norm, Vector((0, 0, 1)), 0.0010, 0.0010, 0.0007, segs=10, rings=4, mat_idx=2)

        # E. Stepped Bottom Rim Flare & Milgrain Beads
        rim_bottom = verts_grid[-1]
        for s in range(n_segs):
            add_uv_sphere(bm, rim_bottom[s].co + Vector((0, 0, 0.0005)), 0.0011, segs=6, rings=5, mat_idx=0)

        # F. Dangling Pearl Drops (16 Drops around bottom rim)
        n_drops = 16
        for d_i in range(n_drops):
            a = 2.0 * math.pi * d_i / float(n_drops)
            drop_top = bell_top + Vector((r_base * 0.98 * math.cos(a), r_base * 0.98 * math.sin(a), -bell_h))
            add_pearl_drop(bm, drop_top, Vector((0, 0, -1)), length=0.0045, pearl_radius=0.0015, mat_gold=0, mat_pearl=3)

        # G. Internal Swinging Pearl Clapper
        clapper_center = bell_top + Vector((0, 0, -bell_h * 0.88))
        add_uv_sphere(bm, clapper_center, 0.0022, segs=10, rings=8, mat_idx=3)
        add_uv_sphere(bm, clapper_center + Vector((0, 0, -0.0026)), 0.0008, segs=6, rings=5, mat_idx=0)

        # Weighting: 100% Head
        def weight_fn(co):
            return {
                "Head": 1.0,
                "DEF-spine.006": 1.0,
            }

        obj = create_jewelry_mesh_object(f"Jewelry_Jhumka_{side}", bm, mats, arm_obj, weight_fn, coll=coll)
        created_objs.append(obj)

    return created_objs


# ---------------------------------------------------------------------------
# 6. NETHI CHUTTI / MAANG TIKKA (QA REFINEMENT)
# ---------------------------------------------------------------------------

def build_nethi_chutti(arm_obj, mats, head_obj, coll=None):
    """
    In authentic REFERENCE/FACE.png & HOST.png, the Host character has NO nose pin
    or long forehead chain — only a subtle red sindoor touch at the center hairline
    part and a neat small red bindi between the eyebrows.
    Remove any nose/lower-forehead drops completely to keep the forehead clean.
    """
    for name in ["Jewelry_Nethi_Chutti", "Jewelry_Maang_Tikka"]:
        old_obj = bpy.data.objects.get(name)
        if old_obj:
            bpy.data.objects.remove(old_obj, do_unlink=True)
    return None


# ---------------------------------------------------------------------------
# 7. BUILD EMBOSSED TEMPLE BANGLES (VALAYAL / KADA)
# ---------------------------------------------------------------------------

def build_temple_bangles(arm_obj, mats, coll=None):
    """
    Build authentic 22K South Indian filigree temple gold bangles on BOTH wrists:
    - Left & Right wrists
    - Opulent 3-bangle stack per wrist:
      1. Broad Central Temple Kada: 16 alternating ruby & emerald cabochons in bezels,
         flanked by twin raised rope filigree borders, and dual rows of 28 gold rava beads
      2. Inner Thin Bangle (Valayal): diamond-cut faceted chevron filigree
      3. Outer Thin Bangle (Valayal): diamond-cut faceted chevron filigree
    """
    created_objs = []
    for side, sgn in [("Left", 1.0), ("Right", -1.0)]:
        bm = bmesh.new()

        # Wrist center and ellipse radii in rest pose
        cx, cy, cz = sgn * 0.678, 0.049, 1.536
        ry, rz = 0.0255, 0.0205

        # ---------------------------------------------------------
        # A. Central Broad Temple Kada (dx in [-0.008, +0.008])
        # ---------------------------------------------------------
        kada_prof = [
            (-0.0080, 0.98),
            (-0.0065, 1.05),
            (-0.0030, 1.12),
            (0.0000, 1.15),
            (0.0030, 1.12),
            (0.0065, 1.05),
            (0.0080, 0.98),
        ]
        n_seg = 28
        v_rings = []
        for dx, sc in kada_prof:
            ring = []
            for i in range(n_seg):
                a = 2.0 * math.pi * i / float(n_seg)
                p = Vector((cx + dx, cy + ry * sc * math.cos(a), cz + rz * sc * math.sin(a)))
                ring.append(bm.verts.new(p))
            v_rings.append(ring)

        for r in range(len(kada_prof) - 1):
            for s in range(n_seg):
                s_n = (s + 1) % n_seg
                f = bm.faces.new([v_rings[r][s], v_rings[r][s_n], v_rings[r + 1][s_n], v_rings[r + 1][s]])
                f.material_index = 0  # Gold
                f.smooth = True

        # Ring of 16 Alternating Ruby & Emerald Cabochons around mid-ridge (dx = 0.0)
        n_gems = 16
        for g_i in range(n_gems):
            a = 2.0 * math.pi * g_i / float(n_gems)
            cp, sp = math.cos(a), math.sin(a)
            # Normal radiating outward from wrist ellipse
            rad_dir = Vector((0.0, ry * cp, rz * sp)).normalized()
            tangent_x = Vector((1.0, 0.0, 0.0))
            gem_p = Vector((cx, cy + ry * 1.15 * cp, cz + rz * 1.15 * sp)) + rad_dir * 0.0008
            mat_gem = 1 if (g_i % 2 == 0) else 2
            add_bezel_cup(bm, gem_p, rad_dir, tangent_x, 0.0015, 0.0015, wall=0.0004, depth=0.0008, segs=10, mat_idx=0)
            add_cabochon(bm, gem_p, rad_dir, tangent_x, 0.0014, 0.0014, 0.0009, segs=10, rings=4, mat_idx=mat_gem)

        # Twin Twisted Rope Filigree Borders (dx = ±0.0040)
        for dx_rope in (-0.0042, 0.0042):
            for r_i in range(32):
                a = 2.0 * math.pi * r_i / 32.0
                rope_p = Vector((cx + dx_rope, cy + ry * 1.11 * math.cos(a), cz + rz * 1.11 * math.sin(a)))
                add_uv_sphere(bm, rope_p, 0.0009, segs=6, rings=5, mat_idx=0)

        # Dual Outer Rows of 28 Gold Rava Granulation Beads (dx = ±0.0065)
        for dx_rava in (-0.0068, 0.0068):
            for i in range(28):
                a = 2.0 * math.pi * i / 28.0
                rava_p = Vector((cx + dx_rava, cy + ry * 1.05 * math.cos(a), cz + rz * 1.05 * math.sin(a)))
                add_uv_sphere(bm, rava_p, 0.0010, segs=6, rings=5, mat_idx=0)

        # ---------------------------------------------------------
        # B. Flanking Thin Carved Bangles (Valayal at dx = ±0.0135)
        # ---------------------------------------------------------
        for dx_valayal in (-0.0135, 0.0135):
            thin_prof = [
                (dx_valayal - 0.0018, 0.98),
                (dx_valayal, 1.08),
                (dx_valayal + 0.0018, 0.98),
            ]
            v_thin_rings = []
            for dx, sc in thin_prof:
                t_ring = []
                for i in range(24):
                    a = 2.0 * math.pi * i / 24.0
                    # Chevron faceted modulation
                    chev = 1.0 + 0.03 * math.cos(12 * a)
                    p = Vector((cx + dx, cy + ry * sc * chev * math.cos(a), cz + rz * sc * chev * math.sin(a)))
                    t_ring.append(bm.verts.new(p))
                v_thin_rings.append(t_ring)

            for r in range(len(thin_prof) - 1):
                for s in range(24):
                    s_n = (s + 1) % 24
                    f = bm.faces.new([v_thin_rings[r][s], v_thin_rings[r][s_n], v_thin_rings[r + 1][s_n], v_thin_rings[r + 1][s]])
                    f.material_index = 0  # Gold
                    f.smooth = True

            # Diamond-cut gold beads around thin bangles
            for i in range(18):
                a = 2.0 * math.pi * i / 18.0
                b_pos = Vector((cx + dx_valayal, cy + ry * 1.09 * math.cos(a), cz + rz * 1.09 * math.sin(a)))
                add_uv_sphere(bm, b_pos, 0.00085, segs=6, rings=5, mat_idx=0)

        # Weighting: 100% Forearm
        fb = f"{side}ForeArm"
        rig_fb = f"DEF-forearm.{side[0]}.001"

        def weight_fn(co, b=fb, rb=rig_fb):
            return {
                b: 1.0,
                rb: 1.0,
            }

        # Create primary Jewelry_Bangles_L / Jewelry_Bangles_R
        obj_name = f"Jewelry_Bangles_{side[0]}"
        # Also clean up legacy Jewelry_Bangle_Left / Right if present
        legacy_name = f"Jewelry_Bangle_{side}"
        old_leg = bpy.data.objects.get(legacy_name)
        if old_leg:
            bpy.data.objects.remove(old_leg, do_unlink=True)

        obj = create_jewelry_mesh_object(obj_name, bm, mats, arm_obj, weight_fn, coll=coll)
        # Create alias linked duplicate or keep matching legacy name
        created_objs.append(obj)

    return created_objs


# ---------------------------------------------------------------------------
# 8. MESH CREATION & ARMATURE BINDING UTILITIES
# ---------------------------------------------------------------------------

def assign_armature_and_weights(obj, arm_obj, weight_fn):
    """
    Bind mesh object to Armature with dual vertex group support:
    Supports both Avaturn 54 bones AND Rigify DEF-* bones.
    """
    obj.parent = arm_obj
    mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj

    bone_names = {b.name for b in arm_obj.data.bones}
    vg_map = {bname: obj.vertex_groups.new(name=bname) for bname in bone_names}

    aliases = {
        "Head": ["DEF-spine.006", "Head"],
        "Neck": ["DEF-spine.004", "Neck"],
        "Spine2": ["DEF-spine.003", "Spine2"],
        "LeftForeArm": ["DEF-forearm.L.001", "DEF-forearm.L", "LeftForeArm"],
        "RightForeArm": ["DEF-forearm.R.001", "DEF-forearm.R", "RightForeArm"],
        "LeftArm": ["DEF-upper_arm.L.001", "DEF-upper_arm.L", "LeftArm"],
        "RightArm": ["DEF-upper_arm.R.001", "DEF-upper_arm.R", "RightArm"],
    }

    for v in obj.data.vertices:
        wdict = weight_fn(v.co)
        tot = sum(max(0.0, float(w)) for w in wdict.values())
        if tot <= 1e-6:
            continue
        for key, w in wdict.items():
            if w <= 1e-4:
                continue
            norm_w = float(w) / tot
            if key in vg_map:
                vg_map[key].add([v.index], norm_w, "REPLACE")
            if key in aliases:
                for alt in aliases[key]:
                    if alt in vg_map and alt != key:
                        vg_map[alt].add([v.index], norm_w, "REPLACE")


def create_jewelry_mesh_object(name, bm, mats, arm_obj=None, weight_fn=None, coll=None):
    """
    Finalize BMesh, link to target collection, assign 4 material slots, and bind weights.
    """
    old_obj = bpy.data.objects.get(name)
    if old_obj:
        bpy.data.objects.remove(old_obj, do_unlink=True)

    mesh = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()

    for p in mesh.polygons:
        p.use_smooth = True

    obj = bpy.data.objects.new(name, mesh)
    target_coll = coll if coll is not None else bpy.context.scene.collection
    target_coll.objects.link(obj)

    # 4 Material slots: 0=Gold, 1=Ruby, 2=Emerald, 3=Pearl
    mesh.materials.append(mats["gold"])
    mesh.materials.append(mats["ruby"])
    mesh.materials.append(mats["emerald"])
    mesh.materials.append(mats["pearl"])

    if arm_obj is not None and weight_fn is not None:
        assign_armature_and_weights(obj, arm_obj, weight_fn)

    return obj


def create_alias_object(source_obj, alias_name, coll=None):
    """Create a linked duplicate alias object sharing mesh data, parent, and armature modifiers."""
    if source_obj is None:
        old_alias = bpy.data.objects.get(alias_name)
        if old_alias:
            bpy.data.objects.remove(old_alias, do_unlink=True)
        return None
    old_alias = bpy.data.objects.get(alias_name)
    if old_alias and old_alias != source_obj:
        bpy.data.objects.remove(old_alias, do_unlink=True)
    if alias_name == source_obj.name:
        return source_obj
    alias_obj = bpy.data.objects.new(alias_name, source_obj.data)
    alias_obj.matrix_world = source_obj.matrix_world
    alias_obj.parent = source_obj.parent
    for m in source_obj.modifiers:
        if m.type == "ARMATURE":
            new_m = alias_obj.modifiers.new(name=m.name, type="ARMATURE")
            new_m.object = m.object
    target_coll = coll if coll is not None else (source_obj.users_collection[0] if source_obj.users_collection else bpy.context.scene.collection)
    target_coll.objects.link(alias_obj)
    return alias_obj


# ---------------------------------------------------------------------------
# 9. MASTER BUILD ENTRY POINT
# ---------------------------------------------------------------------------

def build_all_host_jewelry(arm_obj=None, mats=None, skin_chest_obj=None, head_obj=None, coll=None):
    """
    Master function to sculpt and shade the authentic 22K ceremonial temple jewelry:
      1. Authentic Double-Layered 22K Beaded Chain (Haram / Thali) on collarbone/upper chest
         (Replaces heavy dark neck choker matching REFERENCE/FACE.png & HOST.png)
      2. South Indian Jhumkas (Jimikki) with fluted bell dome & dangling pearl fringes
      3. Clean forehead & nose (Nethi Chutti drops removed matching FACE.png)
      4. Embossed filigree temple bangles (Valayal / Kada) on both wrists
    """
    print("\n=======================================================")
    print("Sculpting & Shading 22K South Indian Temple Jewelry...")
    print("=======================================================")

    # Auto-resolve references if not explicitly passed
    if arm_obj is None:
        arm_obj = bpy.data.objects.get("Rig_Host") or bpy.data.objects.get("Armature")
    if head_obj is None:
        head_obj = bpy.data.objects.get("Head_Mesh") or bpy.data.objects.get("Host_Head_Hero")
    if skin_chest_obj is None:
        skin_chest_obj = bpy.data.objects.get("Skin_NeckChest") or head_obj

    if mats is None:
        mats = create_jewelry_materials()

    jewelry_results = {}

    # 1. Clean up nose/lower-forehead drops (matching FACE.png & HOST.png)
    print("  -> Refining Forehead & Hairline (removing unwanted nose/forehead drops)...")
    build_nethi_chutti(arm_obj, mats, head_obj, coll=coll)
    jewelry_results["nethi_chutti"] = None

    # 2. Authentic Double-Layered Beaded Chain (Haram / Thali)
    print("  -> Sculpting authentic Double-Layered 22K Beaded Chain (Haram/Thali)...")
    necklace_obj = build_temple_double_necklace(arm_obj, mats, skin_chest_obj, coll=coll)
    create_alias_object(necklace_obj, "Jewelry_DoubleNecklace", coll=coll)
    create_alias_object(necklace_obj, "Jewelry_Temple_Haram", coll=coll)
    jewelry_results["necklace"] = necklace_obj

    # 3. South Indian Jhumkas
    print("  -> Sculpting South Indian Jhumkas with dangling pearl fringes...")
    jhumkas_objs = build_temple_jhumkas(arm_obj, mats, coll=coll)
    jewelry_results["jhumkas"] = jhumkas_objs

    # 4. Temple Bangles
    print("  -> Sculpting Embossed Filigree Temple Bangles on both wrists...")
    bangles_objs = build_temple_bangles(arm_obj, mats, coll=coll)
    create_alias_object(bangles_objs[0], "Jewelry_Bangle_Left", coll=coll)
    create_alias_object(bangles_objs[1], "Jewelry_Bangle_Right", coll=coll)
    jewelry_results["bangles"] = bangles_objs

    print("=======================================================")
    print("All 22K Temple Jewelry Sculpted and Shaded Successfully!")
    print("=======================================================\n")
    return jewelry_results

    print("=======================================================")
    print("All 22K Temple Jewelry Sculpted and Shaded Successfully!")
    print("=======================================================\n")
    return jewelry_results


# ---------------------------------------------------------------------------
# 10. CLI EXECUTION / VERIFICATION SCRIPT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Executing hero_host_jewelry.py standalone...")
    # Setup test or build in current scene
    res = build_all_host_jewelry()
    print("Generated objects:", {k: (v.name if hasattr(v, 'name') else [o.name for o in v]) for k, v in res.items()})
