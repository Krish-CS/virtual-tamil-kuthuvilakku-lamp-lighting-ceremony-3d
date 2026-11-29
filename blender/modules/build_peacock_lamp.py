"""
Build sacred South Indian Brass Peacock Kuthu Vilakku (peacock_vilakku.glb)
and 4 standing side Deepastambham lamps (side_deepastambhams.glb) in Blender 5.3.

Outputs:
  - d:/VILAKU INAUGRAL ANIMATION/blender/modules/peacock_vilakku.glb
  - d:/VILAKU INAUGRAL ANIMATION/blender/modules/side_deepastambhams.glb
  - d:/VILAKU INAUGRAL ANIMATION/blender/renders/verify_vilakku*.png
"""

import math
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
RENDER_DIR = os.path.normpath(os.path.join(MODULE_DIR, "..", "renders"))
os.makedirs(RENDER_DIR, exist_ok=True)

PEACOCK_GLB = os.path.join(MODULE_DIR, "peacock_vilakku.glb")
SIDE_GLB = os.path.join(MODULE_DIR, "side_deepastambhams.glb")

# Exact spout / wick contract with src/scene/kuthuVilakku.js
SPOUT_COUNT = 5
WICK_RADIUS = 0.236
WICK_Z = 0.858


# ---------------------------------------------------------------------------
# 1. Procedural 1024x1024 Antique Burnished 24k Brass PBR Textures
# ---------------------------------------------------------------------------

def _tile_noise(shape, freq_x, freq_y, seed=0):
    """Smooth periodic 2D value noise tiled seamlessly in [0, 1]^2."""
    rng = np.random.default_rng(seed)
    grid = rng.random((freq_y, freq_x), dtype=np.float32)
    h, w = shape
    y = np.linspace(0, freq_y, h, endpoint=False, dtype=np.float32)
    x = np.linspace(0, freq_x, w, endpoint=False, dtype=np.float32)
    iy0 = np.floor(y).astype(np.int32) % freq_y
    ix0 = np.floor(x).astype(np.int32) % freq_x
    iy1 = (iy0 + 1) % freq_y
    ix1 = (ix0 + 1) % freq_x
    fy = y - np.floor(y)
    fx = x - np.floor(x)
    fy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
    fx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)

    c00 = grid[iy0[:, None], ix0[None, :]]
    c10 = grid[iy0[:, None], ix1[None, :]]
    c01 = grid[iy1[:, None], ix0[None, :]]
    c11 = grid[iy1[:, None], ix1[None, :]]
    top = c00 * (1.0 - fx[None, :]) + c10 * fx[None, :]
    bot = c01 * (1.0 - fx[None, :]) + c11 * fx[None, :]
    return top * (1.0 - fy[:, None]) + bot * fy[:, None]


def generate_brass_textures(size=1024):
    """Generate and pack 1024x1024 Diffuse, ORM (AO/Rough/Metal), and Normal maps."""
    shape = (size, size)

    n_coarse = _tile_noise(shape, 8, 8, seed=11)
    n_med = _tile_noise(shape, 24, 24, seed=23)
    n_hammer = _tile_noise(shape, 52, 52, seed=37)
    n_fine = _tile_noise(shape, 128, 128, seed=53)

    rng = np.random.default_rng(71)
    row_lines = rng.normal(0.0, 1.0, (size, 1)).astype(np.float32)
    row_lines = 0.5 * row_lines + 0.25 * np.roll(row_lines, 1, axis=0) + 0.25 * np.roll(row_lines, -1, axis=0)
    lathe_u = _tile_noise(shape, 4, 256, seed=89) * 0.6 + (row_lines * 0.18 + 0.5) * 0.4

    dimple = np.sin(n_hammer * math.pi) ** 2
    height = 0.34 * n_coarse + 0.26 * n_med + 0.22 * dimple + 0.10 * lathe_u + 0.08 * n_fine
    patina_mask = np.clip((0.46 - (0.55 * n_coarse + 0.45 * n_med)) * 3.4, 0.0, 1.0)

    gold_hi = np.array([0.98, 0.72, 0.16], dtype=np.float32)
    gold_mid = np.array([0.84, 0.54, 0.10], dtype=np.float32)
    umber_patina = np.array([0.28, 0.16, 0.03], dtype=np.float32)

    shine = np.clip((height - 0.34) * 1.65, 0.0, 1.0)[..., None]
    base_rgb = gold_mid[None, None, :] * (1.0 - shine) + gold_hi[None, None, :] * shine
    diff_rgb = base_rgb * (1.0 - 0.46 * patina_mask[..., None]) + umber_patina[None, None, :] * (0.46 * patina_mask[..., None])
    diff_rgb = np.clip(diff_rgb * (0.92 + 0.15 * lathe_u[..., None]), 0.0, 1.0)

    diff_rgba = np.ones((size, size, 4), dtype=np.float32)
    diff_rgba[..., :3] = diff_rgb

    ao = np.clip(0.84 + 0.16 * height - 0.16 * patina_mask, 0.62, 1.0)
    rough = np.clip(0.16 + 0.10 * (1.0 - shine[..., 0]) + 0.08 * patina_mask + 0.03 * (1.0 - lathe_u), 0.15, 0.33)
    metal = np.clip(0.94 - 0.08 * patina_mask, 0.85, 0.95)

    orm_rgba = np.ones((size, size, 4), dtype=np.float32)
    orm_rgba[..., 0] = ao
    orm_rgba[..., 1] = rough
    orm_rgba[..., 2] = metal

    strength = 1.65
    dx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    dy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx, ny, nz = -dx, -dy, np.ones_like(height)
    inv_len = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    norm_rgba = np.ones((size, size, 4), dtype=np.float32)
    norm_rgba[..., 0] = (nx * inv_len) * 0.5 + 0.5
    norm_rgba[..., 1] = (ny * inv_len) * 0.5 + 0.5
    norm_rgba[..., 2] = (nz * inv_len) * 0.5 + 0.5

    def _make_img(name, arr, colorspace):
        img = bpy.data.images.new(name, width=size, height=size, alpha=False)
        img.colorspace_settings.name = colorspace
        img.pixels.foreach_set(arr.ravel())
        img.pack()
        return img

    return {
        "diff": _make_img("KV_BrassPatina_Diff", diff_rgba, "sRGB"),
        "orm": _make_img("KV_BrassPatina_ORM", orm_rgba, "Non-Color"),
        "norm": _make_img("KV_BrassPatina_Norm", norm_rgba, "Non-Color"),
    }


def _ensure_node_tree(mat):
    if mat.node_tree is None:
        mat.use_nodes = True
    return mat.node_tree


def build_brass_material(name, images, base_tint=(1.0, 1.0, 1.0, 1.0), rough_bias=0.0, use_vertex_patina=True, normal_strength=0.45):
    """Create glTF-compliant PBR brass material with packed Diffuse, ORM, Normal & cavity Vertex Color."""
    mat = bpy.data.materials.new(name)
    nt = _ensure_node_tree(mat)
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["IOR"].default_value = 1.45

    uv = nt.nodes.new("ShaderNodeTexCoord")

    tex_diff = nt.nodes.new("ShaderNodeTexImage")
    tex_diff.image = images["diff"]
    nt.links.new(uv.outputs["UV"], tex_diff.inputs["Vector"])

    mix_tint = nt.nodes.new("ShaderNodeMix")
    mix_tint.data_type = "RGBA"
    mix_tint.blend_type = "MULTIPLY"
    mix_tint.inputs["Factor"].default_value = 1.0
    mix_tint.inputs[7].default_value = base_tint
    nt.links.new(tex_diff.outputs["Color"], mix_tint.inputs[6])

    if use_vertex_patina:
        vc = nt.nodes.new("ShaderNodeVertexColor")
        vc.layer_name = "Col"
        mix_vc = nt.nodes.new("ShaderNodeMix")
        mix_vc.data_type = "RGBA"
        mix_vc.blend_type = "MULTIPLY"
        mix_vc.inputs["Factor"].default_value = 1.0
        nt.links.new(mix_tint.outputs[2], mix_vc.inputs[6])
        nt.links.new(vc.outputs["Color"], mix_vc.inputs[7])
        nt.links.new(mix_vc.outputs[2], bsdf.inputs["Base Color"])
    else:
        nt.links.new(mix_tint.outputs[2], bsdf.inputs["Base Color"])

    tex_orm = nt.nodes.new("ShaderNodeTexImage")
    tex_orm.image = images["orm"]
    nt.links.new(uv.outputs["UV"], tex_orm.inputs["Vector"])

    sep = nt.nodes.new("ShaderNodeSeparateColor")
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])

    if abs(rough_bias) > 1e-4:
        r_add = nt.nodes.new("ShaderNodeMath")
        r_add.operation = "ADD"
        r_add.use_clamp = True
        r_add.inputs[1].default_value = rough_bias
        nt.links.new(sep.outputs["Green"], r_add.inputs[0])
        nt.links.new(r_add.outputs["Value"], bsdf.inputs["Roughness"])
    else:
        nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])

    nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    tex_norm = nt.nodes.new("ShaderNodeTexImage")
    tex_norm.image = images["norm"]
    nt.links.new(uv.outputs["UV"], tex_norm.inputs["Vector"])

    norm_map = nt.nodes.new("ShaderNodeNormalMap")
    norm_map.inputs["Strength"].default_value = normal_strength
    nt.links.new(tex_norm.outputs["Color"], norm_map.inputs["Color"])
    nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_all_materials(images):
    """Build all materials for the peacock lamp and side lamps."""
    mats = {}
    mats["brass_polished"] = build_brass_material(
        "KV_Polished_Brass",
        images,
        base_tint=(1.02, 0.99, 0.92, 1.0),
        rough_bias=-0.02,
        use_vertex_patina=True,
        normal_strength=0.35,
    )
    mats["brass_carved"] = build_brass_material(
        "KV_Carved_Gold",
        images,
        base_tint=(1.04, 0.99, 0.88, 1.0),
        rough_bias=0.01,
        use_vertex_patina=True,
        normal_strength=0.45,
    )

    # Rich lustrous golden-amber sesame lamp oil (liquid meniscus sheen & depth gradient)
    oil = bpy.data.materials.new("KV_Lamp_Oil")
    nt_o = _ensure_node_tree(oil)
    bsdf = nt_o.nodes.get("Principled BSDF")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.085
    bsdf.inputs["IOR"].default_value = 1.47
    bsdf.inputs["Specular IOR Level"].default_value = 0.42
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.30
        bsdf.inputs["Coat Roughness"].default_value = 0.05
    vc_o = nt_o.nodes.new("ShaderNodeVertexColor")
    vc_o.layer_name = "Col"
    nt_o.links.new(vc_o.outputs["Color"], bsdf.inputs["Base Color"])
    mats["oil"] = oil

    # Matte spun cotton thiri wick with fibrous texture bump
    wick = bpy.data.materials.new("KV_Cotton_Wick")
    nt_w = _ensure_node_tree(wick)
    bsdf = nt_w.nodes.get("Principled BSDF")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.88
    bsdf.inputs["Specular IOR Level"].default_value = 0.22
    vc = nt_w.nodes.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    nt_w.links.new(vc.outputs["Color"], bsdf.inputs["Base Color"])
    tc_w = nt_w.nodes.new("ShaderNodeTexCoord")
    ns_w = nt_w.nodes.new("ShaderNodeTexNoise")
    ns_w.inputs["Scale"].default_value = 260.0
    ns_w.inputs["Detail"].default_value = 8.0
    bmp_w = nt_w.nodes.new("ShaderNodeBump")
    bmp_w.inputs["Strength"].default_value = 0.16
    bmp_w.inputs["Distance"].default_value = 0.002
    nt_w.links.new(tc_w.outputs["Object"], ns_w.inputs["Vector"])
    nt_w.links.new(ns_w.outputs["Fac"], bmp_w.inputs["Height"])
    nt_w.links.new(bmp_w.outputs["Normal"], bsdf.inputs["Normal"])
    mats["wick"] = wick

    return mats


# ---------------------------------------------------------------------------
# 2. Geometry & BMesh-Layer Patina Helpers
# ---------------------------------------------------------------------------

def _patina_from_crevice(darkness):
    """Map crevice factor [0=bright 24k peak, 1=deep antique bronze-umber groove]."""
    t = max(0.0, min(1.0, darkness))
    r = 1.00 * (1.0 - t) + 0.19 * t
    g = 0.98 * (1.0 - t) + 0.11 * t
    b = 0.92 * (1.0 - t) + 0.03 * t
    return (r, g, b)


def finalize_bmesh(bm, name, mat, smooth=True, rgb_layers=None, include_col=True):
    """Convert bmesh into a clean Mesh Object with UVMap and optional Col vertex color."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.verts.ensure_lookup_table()

    pat_layer = bm.verts.layers.float.get("patina")
    if rgb_layers is not None:
        lr, lg, lb = rgb_layers
        vert_cols = [(v[lr], v[lg], v[lb]) for v in bm.verts]
    elif pat_layer is not None:
        vert_cols = [_patina_from_crevice(v[pat_layer]) for v in bm.verts]
    else:
        vert_cols = None

    for lay in list(bm.verts.layers.float):
        bm.verts.layers.float.remove(lay)

    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(mat)

    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True

    if not mesh.uv_layers:
        mesh.uv_layers.new(name="UVMap")

    if include_col and vert_cols is not None:
        ca = mesh.color_attributes.new("Col", "BYTE_COLOR", "CORNER")
        for poly in mesh.polygons:
            for li in poly.loop_indices:
                c = vert_cols[mesh.loops[li].vertex_index]
                ca.data[li].color = (c[0], c[1], c[2], 1.0)

    return obj


def add_lathe_rings(bm, pat_layer, profile_rz, n_seg=48, flute_fn=None, uv_scale_u=1.0, uv_scale_v=1.8, close_bottom=True, close_top=False):
    """Revolve (r, z) points around Z axis into bm, assigning UVs and patina float layer."""
    uv_layer = bm.loops.layers.uv.verify()

    arc_v = [0.0]
    for i in range(1, len(profile_rz)):
        dr = profile_rz[i][0] - profile_rz[i - 1][0]
        dz = profile_rz[i][1] - profile_rz[i - 1][1]
        arc_v.append(arc_v[-1] + math.hypot(dr, dz))

    ring_dark = []
    for i, (r, z) in enumerate(profile_rz):
        if i == 0 or i == len(profile_rz) - 1:
            ring_dark.append(0.18)
        else:
            r_prev, _ = profile_rz[i - 1]
            r_next, _ = profile_rz[i + 1]
            r_avg = 0.5 * (r_prev + r_next)
            valley = max(0.0, (r_avg - r) * 48.0)
            ring_dark.append(min(0.78, 0.06 + valley))

    rings = []
    for i, (r, z) in enumerate(profile_rz):
        if r <= 1e-5:
            vc = bm.verts.new((0.0, 0.0, z))
            vc[pat_layer] = ring_dark[i]
            rings.append([vc])
            continue
        ring = []
        for s in range(n_seg):
            theta = (s / n_seg) * math.pi * 2.0
            dr_flute, flute_dark = flute_fn(r, z, theta) if flute_fn is not None else (0.0, 0.0)
            rr = max(0.001, r + dr_flute)
            v = bm.verts.new((math.cos(theta) * rr, math.sin(theta) * rr, z))
            v[pat_layer] = min(0.88, ring_dark[i] + flute_dark)
            ring.append(v)
        rings.append(ring)

    def _set_uv(face, coords):
        for loop, uv in zip(face.loops, coords):
            loop[uv_layer].uv = uv

    for i in range(len(rings) - 1):
        r0, r1 = rings[i], rings[i + 1]
        v0, v1 = arc_v[i] * uv_scale_v, arc_v[i + 1] * uv_scale_v
        if len(r0) == 1 and len(r1) > 1:
            vc = r0[0]
            for s in range(n_seg):
                sn = (s + 1) % n_seg
                u0, u1 = (s / n_seg) * uv_scale_u, ((s + 1) / n_seg) * uv_scale_u
                f = bm.faces.new((vc, r1[sn], r1[s]))
                _set_uv(f, ((0.5 * (u0 + u1), v0), (u1, v1), (u0, v1)))
        elif len(r1) == 1 and len(r0) > 1:
            vc = r1[0]
            for s in range(n_seg):
                sn = (s + 1) % n_seg
                u0, u1 = (s / n_seg) * uv_scale_u, ((s + 1) / n_seg) * uv_scale_u
                f = bm.faces.new((r0[s], r0[sn], vc))
                _set_uv(f, ((u0, v0), (u1, v0), (0.5 * (u0 + u1), v1)))
        elif len(r0) > 1 and len(r1) > 1:
            for s in range(n_seg):
                sn = (s + 1) % n_seg
                u0, u1 = (s / n_seg) * uv_scale_u, ((s + 1) / n_seg) * uv_scale_u
                f = bm.faces.new((r0[s], r0[sn], r1[sn], r1[s]))
                _set_uv(f, ((u0, v0), (u1, v0), (u1, v1), (u0, v1)))

    if close_bottom and len(rings[0]) > 1:
        vc = bm.verts.new((0.0, 0.0, profile_rz[0][1]))
        vc[pat_layer] = 0.5
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            f = bm.faces.new((vc, rings[0][sn], rings[0][s]))
            _set_uv(f, ((0.5, 0.0), (1.0, 0.1), (0.0, 0.1)))

    if close_top and len(rings[-1]) > 1:
        vc = bm.verts.new((0.0, 0.0, profile_rz[-1][1]))
        vc[pat_layer] = 0.25
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            f = bm.faces.new((rings[-1][s], rings[-1][sn], vc))
            _set_uv(f, ((0.0, 0.9), (1.0, 0.9), (0.5, 1.0)))

    return rings


# ---------------------------------------------------------------------------
# 3. Centerpiece Pillar, Lotus Collar, Oil Bowl, Oil Pool, Wicks
# ---------------------------------------------------------------------------

def build_kv_pillar(mat):
    """Build ornate lathed KV_Pillar (Z=0..0.962) with kalasha gadroon flutes and compact lotus-bud perch."""
    bm = bmesh.new()
    pat_layer = bm.verts.layers.float.new("patina")

    profile = [
        (0.246, 0.000), (0.255, 0.004), (0.255, 0.014), (0.248, 0.022),
        (0.236, 0.026), (0.236, 0.031), (0.242, 0.036), (0.238, 0.045),
        (0.214, 0.054), (0.198, 0.058), (0.205, 0.067), (0.190, 0.077),
        (0.168, 0.090), (0.142, 0.110), (0.118, 0.132), (0.100, 0.155), (0.088, 0.172),
        (0.100, 0.179), (0.104, 0.184), (0.092, 0.190), (0.058, 0.198),
        (0.043, 0.214), (0.042, 0.228), (0.072, 0.237), (0.076, 0.242), (0.071, 0.247),
        (0.044, 0.256), (0.056, 0.276), (0.069, 0.295), (0.056, 0.314), (0.039, 0.330),
        (0.059, 0.343), (0.063, 0.349), (0.048, 0.357),
        (0.054, 0.366), (0.074, 0.388), (0.089, 0.414), (0.092, 0.434), (0.083, 0.454),
        (0.058, 0.468), (0.095, 0.476), (0.098, 0.482), (0.092, 0.488), (0.052, 0.496),
        (0.044, 0.514), (0.068, 0.528), (0.074, 0.534), (0.064, 0.541), (0.040, 0.550),
        (0.037, 0.570), (0.048, 0.592), (0.065, 0.614), (0.066, 0.628), (0.047, 0.648), (0.039, 0.666),
        (0.069, 0.679), (0.075, 0.687), (0.059, 0.696), (0.068, 0.708), (0.088, 0.722),
        (0.095, 0.736), (0.074, 0.750), (0.074, 0.810),
        # Central lotus finial pedestal rising out of bowl (Z = 0.810 .. 0.962)
        (0.082, 0.816), (0.078, 0.832), (0.064, 0.846), (0.048, 0.858), (0.058, 0.866),
        (0.042, 0.875), (0.025, 0.892), (0.022, 0.908), (0.038, 0.924), (0.042, 0.933), (0.028, 0.941),
        # Compact rounded lotus-dome perch mound (r=0.043 max so claws clasp tightly!)
        (0.041, 0.946), (0.043, 0.952), (0.034, 0.958), (0.016, 0.962), (0.000, 0.963),
    ]

    def pillar_flute(r, z, theta):
        if 0.372 <= z <= 0.462:
            env = math.sin(math.pi * (z - 0.372) / (0.462 - 0.372))
            rib = 0.5 + 0.5 * math.cos(16.0 * theta)
            return (rib - 0.5) * 0.0055 * env, (1.0 - rib) * 0.62 * env
        if 0.085 <= z <= 0.165:
            env = math.sin(math.pi * (z - 0.085) / (0.165 - 0.085))
            rib = 0.5 + 0.5 * math.cos(16.0 * theta)
            return (rib - 0.5) * 0.0038 * env, (1.0 - rib) * 0.45 * env
        if 0.825 <= z <= 0.860:
            env = math.sin(math.pi * (z - 0.825) / (0.860 - 0.825))
            rib = 0.5 + 0.5 * math.cos(12.0 * theta)
            return (rib - 0.5) * 0.0035 * env, (1.0 - rib) * 0.52 * env
        return 0.0, 0.0

    add_lathe_rings(bm, pat_layer, profile, n_seg=48, flute_fn=pillar_flute, uv_scale_u=2.0, uv_scale_v=2.2)
    return finalize_bmesh(bm, "KV_Pillar", mat, smooth=True)


def _add_lotus_petal_ring(bm, pat_layer, uv_layer, count, r_inner, r_outer, z_base, z_tip, petal_half_width, spine_lift=0.005, curl_down=0.010, angle_offset=0.0):
    """Append sculpted 3D broad rounded downward-draping lotus petals around Z axis."""
    u_steps, v_steps = 6, 4

    for k in range(count):
        ang = (k / count) * math.pi * 2.0 + angle_offset
        ca, sa = math.cos(ang), math.sin(ang)
        tx, ty = -sa, ca

        grid_top, grid_bot = [], []
        for ui in range(u_steps + 1):
            u = ui / u_steps
            width_env = 0.12 if ui == u_steps else (0.55 + 0.45 * math.sin(u * math.pi * 0.82)) * (1.0 - 0.35 * (u ** 3.0))
            r_mid = r_inner + (r_outer - r_inner) * math.sin(u * math.pi * 0.55)
            z_arch = z_base + (z_tip - z_base) * u - curl_down * (u ** 1.8)
            thickness = 0.0045 * (1.0 - 0.45 * u)

            row_t, row_b = [], []
            for vi in range(v_steps + 1):
                s = (vi / v_steps) * 2.0 - 1.0
                w = s * petal_half_width * width_env
                spine = spine_lift * (1.0 - abs(s)) * math.sin(u * math.pi)
                cup_in = 0.003 * (s * s) * math.sin(u * math.pi)
                rr = r_mid - 0.005 * (s * s) * width_env
                px, py = ca * rr + tx * w, sa * rr + ty * w

                vt = bm.verts.new((px, py, z_arch + spine + cup_in + thickness))
                vb = bm.verts.new((px, py, z_arch + cup_in - thickness * 0.45))
                dark = 0.60 * (1.0 - u) + 0.40 * (s * s) - 0.25 * (1.0 - abs(s)) * math.sin(u * math.pi)
                vt[pat_layer] = max(0.04, min(0.80, dark))
                vb[pat_layer] = max(0.30, min(0.84, dark + 0.25))
                row_t.append(vt)
                row_b.append(vb)
            grid_top.append(row_t)
            grid_bot.append(row_b)

        for ui in range(u_steps):
            for vi in range(v_steps):
                ft = bm.faces.new((grid_top[ui][vi], grid_top[ui + 1][vi], grid_top[ui + 1][vi + 1], grid_top[ui][vi + 1]))
                for loop, uv in zip(ft.loops, ((vi / v_steps, ui / u_steps), (vi / v_steps, (ui + 1) / u_steps), ((vi + 1) / v_steps, (ui + 1) / u_steps), ((vi + 1) / v_steps, ui / u_steps))):
                    loop[uv_layer].uv = uv
                fb = bm.faces.new((grid_bot[ui][vi + 1], grid_bot[ui + 1][vi + 1], grid_bot[ui + 1][vi], grid_bot[ui][vi]))
                for loop, uv in zip(fb.loops, (((vi + 1) / v_steps, ui / u_steps), ((vi + 1) / v_steps, (ui + 1) / u_steps), (vi / v_steps, (ui + 1) / u_steps), (vi / v_steps, ui / u_steps))):
                    loop[uv_layer].uv = uv

        for ui in range(u_steps):
            bm.faces.new((grid_bot[ui][0], grid_bot[ui + 1][0], grid_top[ui + 1][0], grid_top[ui][0]))
            bm.faces.new((grid_top[ui][v_steps], grid_top[ui + 1][v_steps], grid_bot[ui + 1][v_steps], grid_bot[ui][v_steps]))
        for vi in range(v_steps):
            bm.faces.new((grid_top[u_steps][vi], grid_bot[u_steps][vi], grid_bot[u_steps][vi + 1], grid_top[u_steps][vi + 1]))


def build_kv_lotus_collar(mat):
    """Build tightly cupped downward-draping lotus-petal collar ring KV_LotusCollar (Z=0.72..0.778)."""
    bm = bmesh.new()
    pat_layer = bm.verts.layers.float.new("patina")
    uv_layer = bm.loops.layers.uv.verify()

    _add_lotus_petal_ring(
        bm, pat_layer, uv_layer,
        count=16, r_inner=0.072, r_outer=0.136,
        z_base=0.766, z_tip=0.738, petal_half_width=0.029,
        spine_lift=0.0055, curl_down=0.022, angle_offset=0.0,
    )
    _add_lotus_petal_ring(
        bm, pat_layer, uv_layer,
        count=16, r_inner=0.076, r_outer=0.120,
        z_base=0.774, z_tip=0.758, petal_half_width=0.024,
        spine_lift=0.0042, curl_down=0.012, angle_offset=math.pi / 16.0,
    )

    n_beads = 36
    for i in range(n_beads):
        a = (i / n_beads) * math.pi * 2.0
        bx, by, bz = math.cos(a) * 0.098, math.sin(a) * 0.098, 0.773
        ret = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.0070, matrix=Matrix.Translation((bx, by, bz)))
        for v in ret["verts"]:
            v[pat_layer] = 0.06 if v.co.z >= bz else 0.55

    return finalize_bmesh(bm, "KV_LotusCollar", mat, smooth=True)


def _spout_factor(theta, spout_count=5):
    """Smooth 5-fold pointed spout lobe [0..1] peaking at theta = k * 2*pi/5."""
    sector = (math.pi * 2.0) / spout_count
    d = abs(((theta + sector * 0.5) % sector) - sector * 0.5)
    u = d / (sector * 0.5)
    w = min(1.0, u / 0.58)
    return (0.5 * (1.0 + math.cos(math.pi * w))) ** 1.55


def build_kv_oil_bowl(mat, bowl_z=0.850, bowl_scale=1.0, name="KV_OilBowl", spout_count=5, n_theta=120):
    """
    Build broad fluted multi-spout oil basin (top rim Z=0.850, 5 spout wick seats
    at exact r=0.236m, Z=0.858m for theta = i * 2*pi/5 when bowl_scale=1.0).
    """
    bm = bmesh.new()
    pat_layer = bm.verts.layers.float.new("patina")
    uv_layer = bm.loops.layers.uv.verify()

    ring_specs = [
        (0.072, 0.000, -0.036, 0.000, 0.65),
        (0.098, 0.002, -0.034, 0.000, 0.55),
        (0.132, 0.008, -0.026, 0.000, 0.36),
        (0.160, 0.036, -0.015, 0.000, 0.22),
        (0.170, 0.066, -0.006, 0.000, 0.16),
        (0.178, 0.058,  0.001, 0.000, 0.08),
        (0.186, 0.064,  0.004, 0.000, 0.03),
        (0.194, 0.062,  0.002, 0.000, 0.02),
        (0.197, 0.059, -0.003, 0.000, 0.06),
        (0.190, 0.050, -0.009, 0.001, 0.22),
        (0.178, 0.034, -0.015, 0.002, 0.55),
        (0.174, 0.020, -0.024, 0.0055, 0.18),
        (0.162, 0.010, -0.036, 0.0060, 0.20),
        (0.144, 0.004, -0.050, 0.0050, 0.28),
        (0.122, 0.001, -0.064, 0.0032, 0.44),
        (0.098, 0.000, -0.074, 0.0012, 0.60),
        (0.082, 0.000, -0.078, 0.0000, 0.70),
    ]

    rings = []
    for ri, (r0, rs, dz, f_amp, dark) in enumerate(ring_specs):
        ring = []
        for s in range(n_theta):
            theta = (s / n_theta) * math.pi * 2.0
            sp = _spout_factor(theta, spout_count)
            rib = 0.5 + 0.5 * math.cos(25.0 * theta)
            rr = (r0 + rs * sp) * bowl_scale + (rib - 0.5) * f_amp * bowl_scale
            spout_z_lift = 0.008 * sp if 4 <= ri <= 9 else 0.004 * sp
            zz = bowl_z + (dz + spout_z_lift) * bowl_scale
            if ri == 4:
                zz = bowl_z - 0.008 * bowl_scale
            elif ri == 5:
                zz = bowl_z + (0.002 + 0.006 * sp) * bowl_scale
            elif ri == 6:
                zz = bowl_z + (0.003 + 0.005 * sp) * bowl_scale

            v = bm.verts.new((math.cos(theta) * rr, math.sin(theta) * rr, zz))
            rib_dark = (1.0 - rib) * 0.48 if f_amp > 0.001 else 0.0
            v[pat_layer] = min(0.86, dark + rib_dark)
            ring.append(v)
        rings.append(ring)

    for ri in range(len(rings) - 1):
        v0, v1 = ri / (len(rings) - 1), (ri + 1) / (len(rings) - 1)
        for s in range(n_theta):
            sn = (s + 1) % n_theta
            u0, u1 = (s / n_theta) * 2.0, ((s + 1) / n_theta) * 2.0
            f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
            for loop, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                loop[uv_layer].uv = uv

    vc_in = bm.verts.new((0.0, 0.0, bowl_z - 0.036 * bowl_scale))
    vc_out = bm.verts.new((0.0, 0.0, bowl_z - 0.078 * bowl_scale))
    vc_in[pat_layer] = 0.65
    vc_out[pat_layer] = 0.75
    for s in range(n_theta):
        sn = (s + 1) % n_theta
        bm.faces.new((vc_in, rings[0][sn], rings[0][s]))
        bm.faces.new((rings[-1][s], rings[-1][sn], vc_out))

    return finalize_bmesh(bm, name, mat, smooth=True)


def build_kv_oil_pool(mat, pool_z=0.8425, bowl_scale=1.0, name="KV_OilPool", spout_count=5):
    """Build generously poured golden sesame oil filling smoothly into all 5 spout troughs with curved meniscus."""
    bm = bmesh.new()
    lr = bm.verts.layers.float.new("cr")
    lg = bm.verts.layers.float.new("cg")
    lb = bm.verts.layers.float.new("cb")
    uv_layer = bm.loops.layers.uv.verify()
    n_theta = 100
    r_inner = 0.073 * bowl_scale
    ring_profiles = [
        (0.00, +0.0014, (0.36, 0.14, 0.004)),  # Inner meniscus against central stem
        (0.06, +0.0002, (0.18, 0.055, 0.002)),
        (0.40,  0.0000, (0.14, 0.042, 0.001)), # Deep rich amber sesame oil basin
        (0.75,  0.0000, (0.20, 0.068, 0.002)),
        (0.91, +0.0003, (0.32, 0.125, 0.004)),
        (0.97, +0.0009, (0.44, 0.19, 0.006)),  # Shallow golden glow into spout troughs
        (1.00, +0.0014, (0.48, 0.22, 0.008)),  # Outer surface-tension meniscus lip tucked neatly below brass rim
    ]
    rings = []
    for rad_t, dz, base_col in ring_profiles:
        ring = []
        for s in range(n_theta):
            theta = (s / n_theta) * math.pi * 2.0
            sp = _spout_factor(theta, spout_count)
            r_max = (0.163 + 0.047 * (sp ** 1.35)) * bowl_scale
            rr = r_inner + (r_max - r_inner) * rad_t
            spout_flow_drop = -0.0014 * sp * max(0.0, rad_t - 0.60)
            v = bm.verts.new((math.cos(theta) * rr, math.sin(theta) * rr, pool_z + (dz + spout_flow_drop) * bowl_scale))
            spout_warm = sp * max(0.0, rad_t - 0.5)
            v[lr] = min(1.0, base_col[0] + 0.12 * spout_warm)
            v[lg] = min(1.0, base_col[1] + 0.08 * spout_warm)
            v[lb] = min(1.0, base_col[2] + 0.005 * spout_warm)
            ring.append(v)
        rings.append(ring)

    for ri in range(len(rings) - 1):
        for s in range(n_theta):
            sn = (s + 1) % n_theta
            f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
            for loop in f.loops:
                loop[uv_layer].uv = (loop.vert.co.x * 2.5 + 0.5, loop.vert.co.y * 2.5 + 0.5)

    return finalize_bmesh(bm, name, mat, smooth=True, rgb_layers=(lr, lg, lb))


def build_kv_wicks(mat, spout_radius=WICK_RADIUS, wick_z=WICK_Z, bowl_scale=1.0, name="KV_Wicks", spout_count=5):
    """Build 5 realistic 2-ply twisted cotton thiri wicks soaking inside the oil pool and lifting to charred spout tips."""
    bm = bmesh.new()
    lr = bm.verts.layers.float.new("cr")
    lg = bm.verts.layers.float.new("cg")
    lb = bm.verts.layers.float.new("cb")
    uv_layer = bm.loops.layers.uv.verify()

    # 8-point centerline curving from deep inside oil pool out along the fluted spout channel and up to flame seat
    ctrl = [
        (0.118 * bowl_scale, wick_z - 0.019 * bowl_scale, 0.0042 * bowl_scale, 0.44, 0.21, 0.03),
        (0.146 * bowl_scale, wick_z - 0.017 * bowl_scale, 0.0046 * bowl_scale, 0.62, 0.36, 0.08),
        (0.172 * bowl_scale, wick_z - 0.015 * bowl_scale, 0.0045 * bowl_scale, 0.84, 0.68, 0.38),
        (0.196 * bowl_scale, wick_z - 0.012 * bowl_scale, 0.0041 * bowl_scale, 0.94, 0.87, 0.68),
        (0.218 * bowl_scale, wick_z - 0.007 * bowl_scale, 0.0035 * bowl_scale, 0.97, 0.93, 0.82),
        (spout_radius - 0.005 * bowl_scale, wick_z - 0.002 * bowl_scale, 0.0028 * bowl_scale, 0.92, 0.86, 0.74),
        (spout_radius,       wick_z + 0.003 * bowl_scale, 0.0020 * bowl_scale, 0.58, 0.39, 0.24),
        (spout_radius + 0.002 * bowl_scale, wick_z + 0.007 * bowl_scale, 0.0010 * bowl_scale, 0.16, 0.09, 0.04),
    ]
    samples = _catmull_rom(ctrl, 28)

    n_seg = 8
    n_samples = len(samples)
    for k in range(spout_count):
        theta = (k / spout_count) * math.pi * 2.0
        ca, sa = math.cos(theta), math.sin(theta)
        tx, ty = -sa, ca

        # Build two intertwined helical cotton yarn plies + converge tightly at tip
        for ply_idx in (0, 1):
            rings = []
            for si, (pr, pz, rad, cr_c, cg_c, cb_c) in enumerate(samples):
                u = si / (n_samples - 1)
                if si < n_samples - 1:
                    dr, dz = samples[si + 1][0] - pr, samples[si + 1][1] - pz
                else:
                    dr, dz = pr - samples[si - 1][0], pz - samples[si - 1][1]
                ln = max(1e-5, math.hypot(dr, dz))
                nr, nz = -dz / ln, dr / ln

                # Tight 4.5-turn twist fading into a unified pointed cotton tip
                twist_ang = u * math.pi * 2.0 * 4.5 + ply_idx * math.pi + k * 0.7
                ply_sep = rad * 0.58 * (1.0 - max(0.0, (u - 0.68) / 0.32) ** 1.3)
                off_n = math.cos(twist_ang) * ply_sep
                off_b = math.sin(twist_ang) * ply_sep
                ply_rad = rad * (0.68 if u < 0.75 else 0.68 + 0.25 * ((u - 0.75) / 0.25))

                ring = []
                for s in range(n_seg):
                    a = (s / n_seg) * math.pi * 2.0
                    # Subtle spun cotton fiber ridge variation
                    rr = ply_rad * (1.0 + 0.08 * math.cos(3.0 * a + twist_ang))
                    r_pt = pr + nr * (off_n + math.cos(a) * rr)
                    z_pt = pz + nz * (off_n + math.cos(a) * rr)
                    t_pt = off_b + math.sin(a) * rr
                    v = bm.verts.new((ca * r_pt + tx * t_pt, sa * r_pt + ty * t_pt, z_pt))
                    # Subtle strand shadow in twist crease
                    ply_shade = 0.94 + 0.06 * math.sin(a + twist_ang)
                    v[lr], v[lg], v[lb] = cr_c * ply_shade, cg_c * ply_shade, cb_c * ply_shade
                    ring.append(v)
                rings.append(ring)

            for ri in range(len(rings) - 1):
                for s in range(n_seg):
                    sn = (s + 1) % n_seg
                    f = bm.faces.new((rings[ri][s], rings[ri][sn], rings[ri + 1][sn], rings[ri + 1][s]))
                    for loop in f.loops:
                        loop[uv_layer].uv = (s / n_seg, ri / max(1, len(rings) - 1))

            # Cap both ends smoothly
            p_start = samples[0]
            vc0 = bm.verts.new((ca * p_start[0], sa * p_start[0], p_start[1]))
            vc0[lr], vc0[lg], vc0[lb] = (p_start[3], p_start[4], p_start[5])
            p_end = samples[-1]
            vc1 = bm.verts.new((ca * (p_end[0] + 0.0012 * bowl_scale), sa * (p_end[0] + 0.0012 * bowl_scale), p_end[1] + 0.0015 * bowl_scale))
            vc1[lr], vc1[lg], vc1[lb] = (0.14, 0.07, 0.03)
            for s in range(n_seg):
                sn = (s + 1) % n_seg
                bm.faces.new((vc0, rings[0][sn], rings[0][s]))
                bm.faces.new((rings[-1][s], rings[-1][sn], vc1))

    return finalize_bmesh(bm, name, mat, smooth=True, rgb_layers=(lr, lg, lb))


# ---------------------------------------------------------------------------
# 4. Masterpiece Embossed Annam Peacock (KV_AnnamPeacock)
# ---------------------------------------------------------------------------

def _catmull_rom(pts, n_samples):
    """Smoothly interpolate 3D control tuples."""
    n = len(pts)
    ext = [pts[0]] + list(pts) + [pts[-1]]
    out = []
    for i in range(n_samples):
        u = (i / (n_samples - 1)) * (n - 1)
        seg = min(n - 2, int(u))
        t = u - seg
        p0, p1, p2, p3 = ext[seg], ext[seg + 1], ext[seg + 2], ext[seg + 3]
        t2, t3 = t * t, t * t * t
        row = []
        for k in range(len(p0)):
            val = 0.5 * (
                (2.0 * p1[k])
                + (-p0[k] + p2[k]) * t
                + (2.0 * p0[k] - 5.0 * p1[k] + 4.0 * p2[k] - p3[k]) * t2
                + (-p0[k] + 3.0 * p1[k] - 3.0 * p2[k] + p3[k]) * t3
            )
            row.append(val)
        out.append(tuple(row))
    return out


def _add_tube_spline(bm, pat_layer, uv_layer, pts_r_col, n_seg=10, cap_end=True, cap_start=False, closed=False):
    """Sweep a smooth tapered tube along list of (Vector pos, radius, dark_patina)."""
    rings = []
    m = len(pts_r_col)
    for i, (pos, rad, dark) in enumerate(pts_r_col):
        if closed:
            p_prev = pts_r_col[(i - 1) % m][0]
            p_next = pts_r_col[(i + 1) % m][0]
            tan = (p_next - p_prev).normalized()
        elif i == 0:
            tan = (pts_r_col[1][0] - pos).normalized()
        elif i == m - 1:
            tan = (pos - pts_r_col[i - 1][0]).normalized()
        else:
            tan = (pts_r_col[i + 1][0] - pts_r_col[i - 1][0]).normalized()

        ref = Vector((0.0, 1.0, 0.0)) if abs(tan.y) < 0.9 else Vector((1.0, 0.0, 0.0))
        binorm = tan.cross(ref).normalized()
        norm = binorm.cross(tan).normalized()

        ring = []
        for s in range(n_seg):
            a = (s / n_seg) * math.pi * 2.0
            p = pos + (norm * math.cos(a) + binorm * math.sin(a)) * rad
            v = bm.verts.new(p)
            v[pat_layer] = dark
            ring.append(v)
        rings.append(ring)

    n_links = m if closed else m - 1
    for i in range(n_links):
        inext = (i + 1) % m
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            f = bm.faces.new((rings[i][s], rings[i][sn], rings[inext][sn], rings[inext][s]))
            for loop in f.loops:
                loop[uv_layer].uv = (s / n_seg, i / max(1, n_links))

    if not closed:
        if cap_start:
            vc = bm.verts.new(pts_r_col[0][0])
            vc[pat_layer] = pts_r_col[0][2]
            for s in range(n_seg):
                sn = (s + 1) % n_seg
                bm.faces.new((vc, rings[0][sn], rings[0][s]))
        if cap_end:
            vc = bm.verts.new(pts_r_col[-1][0])
            vc[pat_layer] = pts_r_col[-1][2]
            for s in range(n_seg):
                sn = (s + 1) % n_seg
                bm.faces.new((rings[-1][s], rings[-1][sn], vc))
    return rings


def _add_wing_covert_plaque(bm, pat_layer, uv_layer, center, dir_down, dir_out, dir_side, width, length, lift=0.0022):
    """Build a smoothly tapered flush embossed feather scale deeply anchored into flank."""
    rows = []
    for ui, u in enumerate([0.0, 0.55, 1.0]):
        row = []
        w_env = math.sqrt(max(0.06, 1.0 - (u * 0.92) ** 2))
        arch = math.sin(u * math.pi)
        for vi, s in enumerate([-1.0, -0.5, 0.0, 0.5, 1.0]):
            rib = (1.0 - s * s) * arch
            offset_out = -0.0032 + (lift + 0.0032) * rib * (1.0 - 0.72 * (s * s))
            p = center + dir_down * (u * length) + dir_side * (s * width * w_env) + dir_out * offset_out
            v = bm.verts.new(p)
            v[pat_layer] = 0.72 if (ui == 2 or abs(s) > 0.8) else (0.48 if ui == 0 else 0.04)
            row.append(v)
        rows.append(row)

    for ui in range(2):
        for vi in range(4):
            f = bm.faces.new((rows[ui][vi], rows[ui][vi + 1], rows[ui + 1][vi + 1], rows[ui + 1][vi]))
            for loop in f.loops:
                loop[uv_layer].uv = (vi / 4.0, ui / 2.0)


def _add_tail_feather_vane(bm, pat_layer, uv_layer, root_pos, angle_deg, length, max_width, y_offset, yaw_deg, is_covert=False):
    """
    Build a thick double-sided sculpted brass peacock feather plume with:
      - Tapered spatulate vane & rounded scalloped tip
      - Raised central rachis shaft + carved barb ridges on both +Y and -Y sides
      - Crisp high-res embossed teardrop peacock-eye (ocellus) medallion near tip (both sides!)
    """
    ang = math.radians(angle_deg)
    yaw = math.radians(yaw_deg)
    dir_l = Vector((math.cos(ang), math.sin(yaw) * 0.20, math.sin(ang))).normalized()
    dir_w = Vector((-math.sin(ang), 0.0, math.cos(ang))).normalized()
    dir_t = dir_w.cross(dir_l).normalized()

    u_steps = 16 if not is_covert else 8
    v_steps = 10 if not is_covert else 6

    grid_p, grid_n = [], []
    for ui in range(u_steps + 1):
        u = ui / u_steps
        along = u * length
        arch_w = 0.007 * (u ** 1.8) * (-1.0 if angle_deg > 52 else 0.4)
        cup_y = y_offset + 0.005 * (u ** 1.6) * math.sin(yaw)

        if u < 0.70:
            w_env = 0.36 + 0.64 * math.sin((u / 0.70) * (math.pi * 0.5))
        else:
            t_tip = (u - 0.70) / 0.30
            w_env = math.sqrt(max(0.02, 1.0 - (t_tip * 0.96) ** 2))
        half_w = max_width * 0.5 * w_env
        half_t = (0.0038 * (1.0 - 0.45 * u)) if not is_covert else (0.0030 * (1.0 - 0.40 * u))

        row_p, row_n = [], []
        for vi in range(v_steps + 1):
            s = (vi / v_steps) * 2.0 - 1.0
            abs_s = abs(s)

            rachis = 0.0018 * max(0.0, 1.0 - abs_s * 3.6) * (1.0 - 0.62 * u)
            barb_phase = (u * 12.0 - abs_s * 3.0) * math.pi * 2.0
            barb = 0.0009 * math.sin(barb_phase) * (1.0 - abs_s * 0.55) * (0.3 + 0.7 * (1.0 - u))

            ocellus_relief, ocellus_dark = 0.0, 0.0
            if not is_covert:
                du = (u - 0.73) / 0.165
                ds = s / 0.64
                r_eye = math.hypot(du, ds * (1.0 + 0.24 * du))
                if r_eye < 1.15:
                    if r_eye > 0.74:
                        ocellus_relief = 0.0028 * math.sin(((r_eye - 0.74) / 0.41) * math.pi)
                        ocellus_dark = 0.02
                    elif r_eye > 0.38:
                        ocellus_relief = -0.0018
                        ocellus_dark = 0.90
                    else:
                        ocellus_relief = 0.0026 * (1.0 - (r_eye / 0.38) ** 2)
                        ocellus_dark = 0.0

            edge_bevel = 0.35 if abs_s > 0.95 or u > 0.97 else 1.0
            off_t = half_t * edge_bevel + rachis + barb + ocellus_relief

            base = root_pos + dir_l * along + dir_w * (s * half_w + arch_w) + dir_t * cup_y
            vp = bm.verts.new(base + dir_t * off_t)
            vn = bm.verts.new(base - dir_t * off_t)

            barb_dark = max(0.0, -math.sin(barb_phase)) * 0.35
            edge_dark = 0.55 if abs_s > 0.90 else 0.0
            root_dark = 0.55 * max(0.0, 1.0 - u * 4.5)
            dark = min(0.92, max(ocellus_dark, barb_dark + edge_dark + root_dark))
            vp[pat_layer] = dark
            vn[pat_layer] = dark
            row_p.append(vp)
            row_n.append(vn)
        grid_p.append(row_p)
        grid_n.append(row_n)

    for ui in range(u_steps):
        for vi in range(v_steps):
            fp = bm.faces.new((grid_p[ui][vi], grid_p[ui + 1][vi], grid_p[ui + 1][vi + 1], grid_p[ui][vi + 1]))
            for loop, uv in zip(fp.loops, ((vi / v_steps, ui / u_steps), (vi / v_steps, (ui + 1) / u_steps), ((vi + 1) / v_steps, (ui + 1) / u_steps), ((vi + 1) / v_steps, ui / u_steps))):
                loop[uv_layer].uv = uv
            fn = bm.faces.new((grid_n[ui][vi + 1], grid_n[ui + 1][vi + 1], grid_n[ui + 1][vi], grid_n[ui][vi]))
            for loop, uv in zip(fn.loops, (((vi + 1) / v_steps, ui / u_steps), ((vi + 1) / v_steps, (ui + 1) / u_steps), (vi / v_steps, (ui + 1) / u_steps), (vi / v_steps, ui / u_steps))):
                loop[uv_layer].uv = uv

    for ui in range(u_steps):
        bm.faces.new((grid_n[ui][0], grid_n[ui + 1][0], grid_p[ui + 1][0], grid_p[ui][0]))
        bm.faces.new((grid_p[ui][v_steps], grid_p[ui + 1][v_steps], grid_n[ui + 1][v_steps], grid_n[ui][v_steps]))
    for vi in range(v_steps):
        bm.faces.new((grid_p[u_steps][vi], grid_n[u_steps][vi], grid_n[u_steps][vi + 1], grid_p[u_steps][vi + 1]))
        bm.faces.new((grid_n[0][vi], grid_p[0][vi], grid_p[0][vi + 1], grid_n[0][vi + 1]))


def build_kv_annam_peacock(mat):
    """
    Build the centerpiece embossed Annam Peacock (KV_AnnamPeacock) mounted cleanly on
    the finial perch dome at Z=0.952..1.295, facing -X in crisp side profile matching CANDLE LITTING.png.
    """
    bm = bmesh.new()
    pat_layer = bm.verts.layers.float.new("patina")
    uv_layer = bm.loops.layers.uv.verify()

    # A. Liquid-Smooth Plump Body + Crisp Sculpted Chest Scale Rows + S-Neck + Head Loft
    ctrl = [
        ( 0.064, 1.046, 0.012, 0.014, 0.000, 0.000),
        ( 0.044, 1.040, 0.034, 0.033, 0.004, 0.003),
        ( 0.014, 1.038, 0.046, 0.044, 0.009, 0.004),
        (-0.020, 1.050, 0.048, 0.049, 0.013, 0.002),
        (-0.041, 1.084, 0.036, 0.037, 0.008, 0.000),
        (-0.042, 1.106, 0.027, 0.027, 0.004, 0.000),
        (-0.040, 1.128, 0.021, 0.021, 0.001, 0.000),
        (-0.029, 1.164, 0.017, 0.017, 0.000, 0.000),
        (-0.035, 1.198, 0.016, 0.016, 0.000, 0.001),
        (-0.050, 1.224, 0.021, 0.021, 0.002, 0.003),
        (-0.062, 1.220, 0.014, 0.013, 0.001, 0.001),
        (-0.074, 1.217, 0.004, 0.004, 0.000, 0.000),
    ]
    n_samples = 64
    n_rad = 48
    samples = _catmull_rom(ctrl, n_samples)
    body_rings = []

    for si, (cx, cz, ry, rz, b_push, k_lift) in enumerate(samples):
        if si == 0:
            tx, tz = samples[1][0] - cx, samples[1][1] - cz
        elif si == len(samples) - 1:
            tx, tz = cx - samples[si - 1][0], cz - samples[si - 1][1]
        else:
            tx, tz = samples[si + 1][0] - samples[si - 1][0], samples[si + 1][1] - samples[si - 1][1]
        ln = max(1e-5, math.hypot(tx, tz))
        tx, tz = tx / ln, tz / ln
        # Continuous +90 deg CCW normal in XZ: ca>0 always follows ventral/chest/chin without twisting
        nx, nz = -tz, tx

        v_norm = si / (n_samples - 1)
        ring = []
        for rj in range(n_rad):
            a = (rj / n_rad) * math.pi * 2.0
            ca, sa = math.cos(a), math.sin(a)
            r_inplane = rz * ca + (b_push * max(0.0, ca) ** 1.3) - (k_lift * max(0.0, -ca) ** 1.4)

            # Bold aliasing-free embossed U-scallop chest & flank feather scales (7 rows x 12 scales)
            scale_relief = 0.0
            scale_patina = 0.0
            if 0.12 <= v_norm <= 0.46 and ca > -0.55:
                env_v = math.sin(math.pi * (v_norm - 0.12) / (0.46 - 0.12))
                env_a = min(1.0, max(0.0, (ca + 0.55) / 0.55))
                env = env_v * env_a
                row_u = (v_norm - 0.12) / (0.46 - 0.12) * 7.0
                row_idx = math.floor(row_u)
                fu = row_u - row_idx
                ang_u = (a / (math.pi * 2.0)) * 12.0 + (0.5 if (row_idx % 2) else 0.0)
                fa = ang_u - math.floor(ang_u) - 0.5
                scallop = max(0.0, 1.0 - (fa * 2.0) ** 2) * math.sin(fu * math.pi * 0.90)
                scale_relief = 0.0036 * env * scallop
                groove = max(0.0, 1.0 - scallop * 1.65)
                scale_patina = 0.82 * env * groove

            px = cx + nx * (r_inplane + scale_relief * ca)
            pz = cz + nz * (r_inplane + scale_relief * ca)
            py = ry * sa + scale_relief * sa * 0.85
            v = bm.verts.new((px, py, pz))

            neck_groove = 0.55 * math.exp(-((cz - 1.124) / 0.005) ** 2)
            v[pat_layer] = min(0.90, 0.05 + 0.14 * max(0.0, -nz) + neck_groove + scale_patina)
            ring.append(v)
        body_rings.append(ring)

    for si in range(len(body_rings) - 1):
        v0, v1 = si / (len(body_rings) - 1), (si + 1) / (len(body_rings) - 1)
        for rj in range(n_rad):
            rn = (rj + 1) % n_rad
            u0, u1 = rj / n_rad, (rj + 1) / n_rad
            f = bm.faces.new((body_rings[si][rj], body_rings[si][rn], body_rings[si + 1][rn], body_rings[si + 1][rj]))
            for loop, uv in zip(f.loops, ((u0, v0), (u1, v0), (u1, v1), (u0, v1))):
                loop[uv_layer].uv = uv

    v_rear = bm.verts.new((0.068, 0.0, 1.047))
    v_front = bm.verts.new((-0.075, 0.0, 1.218))
    v_rear[pat_layer] = 0.45
    v_front[pat_layer] = 0.18
    for rj in range(n_rad):
        rn = (rj + 1) % n_rad
        bm.faces.new((v_rear, body_rings[0][rn], body_rings[0][rj]))
        bm.faces.new((body_rings[-1][rj], body_rings[-1][rn], v_front))

    # B. Sculpted Curved Hooked Peacock Beak (Seamlessly rooted inside snout, zero double-cap crease!)
    upper_beak = [
        (Vector((-0.063, 0.0, 1.220)), 0.0076, 0.16),
        (Vector((-0.073, 0.0, 1.219)), 0.0062, 0.10),
        (Vector((-0.085, 0.0, 1.217)), 0.0042, 0.04),
        (Vector((-0.096, 0.0, 1.212)), 0.0023, 0.02),
        (Vector((-0.103, 0.0, 1.205)), 0.0008, 0.06),
    ]
    _add_tube_spline(bm, pat_layer, uv_layer, upper_beak, n_seg=10, cap_end=True, cap_start=False)

    lower_beak = [
        (Vector((-0.063, 0.0, 1.215)), 0.0056, 0.50),
        (Vector((-0.073, 0.0, 1.214)), 0.0044, 0.32),
        (Vector((-0.084, 0.0, 1.211)), 0.0028, 0.22),
        (Vector((-0.093, 0.0, 1.208)), 0.0011, 0.16),
    ]
    _add_tube_spline(bm, pat_layer, uv_layer, lower_beak, n_seg=8, cap_end=True, cap_start=False)

    # C. Seamless Closed Beaded Brass Eye Rims & Domed Eyes (seated cleanly on skull cheek!)
    for side in (-1.0, 1.0):
        ex, ey, ez = -0.052, side * 0.0172, 1.226
        ret_eye = bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.0046, matrix=Matrix.Translation((ex, ey, ez)))
        for v in ret_eye["verts"]:
            v[pat_layer] = 0.0
        rim_pts = []
        n_rim = 16
        for i in range(n_rim):
            a = (i / n_rim) * math.pi * 2.0
            rim_pts.append((Vector((ex + math.cos(a) * 0.0058, ey + side * 0.0006, ez + math.sin(a) * 0.0050)), 0.0014, 0.55 if i % 2 == 0 else 0.10))
        _add_tube_spline(bm, pat_layer, uv_layer, rim_pts, n_seg=6, closed=True)

    # D. Royal Fanned Crown Crest ("Kalgi") - 7 Slender Tapered Plumes
    crest_count = 7
    for ci in range(crest_count):
        t = ci / (crest_count - 1)
        ang = math.radians(122.0 - t * 70.0)
        base_x = -0.052 + t * 0.016
        base_z = 1.241 - (t - 0.3) ** 2 * 0.006
        L = 0.034 + 0.012 * math.sin(t * math.pi)
        dx, dz = math.cos(ang), math.sin(ang)

        shaft = [
            (Vector((base_x, 0.0, base_z)), 0.0020, 0.30),
            (Vector((base_x + dx * L * 0.45, 0.0, base_z + dz * L * 0.45)), 0.0013, 0.12),
            (Vector((base_x + dx * L * 0.85, 0.0, base_z + dz * L * 0.85)), 0.0010, 0.05),
        ]
        _add_tube_spline(bm, pat_layer, uv_layer, shaft, n_seg=6, cap_end=False, cap_start=True)

        tip_c = Vector((base_x + dx * L * 0.96, 0.0, base_z + dz * L * 0.96))
        rot_m = Matrix.Rotation(ang - math.pi * 0.5, 4, "Y")
        scale_m = Matrix.Diagonal((0.0046, 0.0020, 0.0064, 1.0))
        ret_tip = bmesh.ops.create_icosphere(bm, subdivisions=1, radius=1.0, matrix=Matrix.Translation(tip_c) @ rot_m @ scale_m)
        for v in ret_tip["verts"]:
            v[pat_layer] = 0.04 if abs(v.co.y) > 0.0011 else 0.42

    # E. Sturdy Sculpted Thighs, Legs & Claws Clasping Compact Perch Dome (Z=0.952)
    for side in (-1.0, 1.0):
        ly = side * 0.015
        leg_pts = [
            (Vector((-0.005, ly * 1.25, 1.028)), 0.0215, 0.38),
            (Vector((-0.004, ly * 1.12, 1.004)), 0.0155, 0.26),
            (Vector((-0.003, ly,        0.982)), 0.0095, 0.20),
            (Vector((-0.003, ly,        0.963)), 0.0078, 0.42),
        ]
        _add_tube_spline(bm, pat_layer, uv_layer, leg_pts, n_seg=10, cap_end=True, cap_start=True)

        for toe_yaw in (-0.38, 0.0, 0.38):
            tx, ty = -math.cos(toe_yaw), math.sin(toe_yaw)
            claw = [
                (Vector((-0.003, ly, 0.963)), 0.0038, 0.42),
                (Vector((-0.003 + tx * 0.012, ly + ty * 0.012, 0.961)), 0.0030, 0.14),
                (Vector((-0.003 + tx * 0.022, ly + ty * 0.022, 0.955)), 0.0020, 0.22),
                (Vector((-0.003 + tx * 0.027, ly + ty * 0.027, 0.948)), 0.0009, 0.55),
            ]
            _add_tube_spline(bm, pat_layer, uv_layer, claw, n_seg=6, cap_end=True, cap_start=False)

        rear_claw = [
            (Vector((-0.003, ly, 0.963)), 0.0036, 0.42),
            (Vector((0.010, ly, 0.959)), 0.0024, 0.28),
            (Vector((0.019, ly, 0.952)), 0.0011, 0.50),
        ]
        _add_tube_spline(bm, pat_layer, uv_layer, rear_claw, n_seg=6, cap_end=True, cap_start=False)

    # F. Sculpted Folded Wing Shields on Both Flanks (Flush Coverts + 7 Carved Primary Feathers)
    for side in (-1.0, 1.0):
        for row_i, (wx0, wz0, cnt, sc_w, sc_l) in enumerate([
            (0.002, 1.070, 4, 0.0085, 0.015),
            (0.014, 1.062, 5, 0.0085, 0.017),
        ]):
            for wi in range(cnt):
                t = wi / max(1, cnt - 1)
                cx, cz = wx0 + t * 0.018, wz0 - t * 0.018
                cy = side * (0.041 - 0.008 * t - row_i * 0.0015)
                dir_out = Vector((0.0, side, 0.08)).normalized()
                dir_down = Vector((0.88, -side * 0.18, -0.32)).normalized()
                dir_side = dir_out.cross(dir_down).normalized()
                _add_wing_covert_plaque(bm, pat_layer, uv_layer, Vector((cx, cy, cz)), dir_down, dir_out, dir_side, sc_w, sc_l, lift=0.0022)

        for fi in range(7):
            t = fi / 6.0
            fx, fz = 0.014 + t * 0.018, 1.074 - t * 0.034
            fy = side * (0.040 - t * 0.011)
            fang = math.radians(-10.0 + (1.0 - t) * 26.0)
            flen = 0.056 + 0.016 * math.sin(t * math.pi)
            dir_l = Vector((math.cos(fang), -side * 0.18, math.sin(fang))).normalized()
            dir_out = Vector((0.0, side, 0.14)).normalized()
            dir_w = dir_out.cross(dir_l).normalized()

            n_u, n_v = 6, 4
            f_grid = []
            for ui in range(n_u + 1):
                u = ui / n_u
                w_env = math.sqrt(max(0.05, 1.0 - (u ** 2.2) * 0.90))
                row = []
                for vi in range(n_v + 1):
                    s = (vi / n_v) * 2.0 - 1.0
                    relief = 0.0034 * (1.0 - abs(s) * 0.72) * (1.0 - 0.45 * u) + 0.0015 * max(0.0, 1.0 - abs(s) * 2.8)
                    if ui == n_u or abs(s) > 0.95:
                        relief -= 0.0015
                    p = Vector((fx, fy, fz)) + dir_l * (u * flen) + dir_w * (s * 0.0085 * w_env) + dir_out * relief
                    v = bm.verts.new(p)
                    v[pat_layer] = 0.70 if (abs(s) > 0.85 or ui == 0 or ui == n_u) else 0.04
                    row.append(v)
                f_grid.append(row)
            for ui in range(n_u):
                for vi in range(n_v):
                    verts = (
                        (f_grid[ui][vi], f_grid[ui + 1][vi], f_grid[ui + 1][vi + 1], f_grid[ui][vi + 1])
                        if side > 0 else
                        (f_grid[ui][vi + 1], f_grid[ui + 1][vi + 1], f_grid[ui + 1][vi], f_grid[ui][vi])
                    )
                    f = bm.faces.new(verts)
                    for loop in f.loops:
                        loop[uv_layer].uv = (0.5, 0.5)

    # G. Regal Layered Curved Fan Tail (11 Carved Vanes w/ Crisp Ocellus Medallions + 7 Coverts)
    tail_pivot = Vector((0.048, 0.0, 1.044))
    n_plumes = 11
    for pi in range(n_plumes):
        t = pi / (n_plumes - 1)
        ang = 12.0 + t * 80.0
        length = 0.112 + 0.048 * math.sin(math.pow(t, 0.85) * math.pi * 0.88)
        width = 0.027 + 0.007 * math.sin(t * math.pi)
        y_off = 0.0018 if (pi % 2 == 0) else -0.0018
        yaw = (t - 0.5) * 14.0
        _add_tail_feather_vane(
            bm, pat_layer, uv_layer,
            tail_pivot, angle_deg=ang, length=length, max_width=width,
            y_offset=y_off, yaw_deg=yaw, is_covert=False
        )

    n_coverts = 7
    for ci in range(n_coverts):
        t = ci / (n_coverts - 1)
        ang = 15.0 + t * 72.0
        length = 0.062 + 0.018 * math.sin(t * math.pi)
        y_off = 0.0038 if (ci % 2 == 0) else -0.0038
        yaw = (t - 0.5) * 10.0
        _add_tail_feather_vane(
            bm, pat_layer, uv_layer,
            tail_pivot + Vector((-0.004, 0.0, 0.002)), angle_deg=ang, length=length, max_width=0.022,
            y_offset=y_off, yaw_deg=yaw, is_covert=True
        )

    return finalize_bmesh(bm, "KV_AnnamPeacock", mat, smooth=True)


# ---------------------------------------------------------------------------
# 5. Standing Side Brass Lamps (side_deepastambhams.glb)
# ---------------------------------------------------------------------------

def build_side_deepastambham(name, location, bowl_z, mats):
    """
    Build a tall slender sculpted South Indian standing brass lamp (Deepastambham)
    at exact world `location` with wide bell base, finely turned baluster rings,
    carved lotus collar, fluted 5-spout oil bowl at `bowl_z`, oil pool, wicks,
    and central lotus-kalasha finial bud.
    """
    base_z = location[2]
    h = bowl_z - base_z
    s_r = min(1.0, 0.72 + 0.24 * (h / 1.18))

    bm = bmesh.new()
    pat_layer = bm.verts.layers.float.new("patina")
    uv_layer = bm.loops.layers.uv.verify()

    bowl_seat_z = h - 0.068 * s_r
    norm_pts = [
        (0.168 * s_r, 0.000), (0.175 * s_r, 0.004), (0.174 * s_r, 0.014), (0.160 * s_r, 0.022),
        (0.164 * s_r, 0.029), (0.145 * s_r, 0.040), (0.112 * s_r, 0.062), (0.082 * s_r, 0.092), (0.064 * s_r, 0.122),
        (0.076 * s_r, 0.132), (0.078 * s_r, 0.138), (0.044 * s_r, 0.150), (0.032 * s_r, 0.185),
        (0.056 * s_r, 0.24 * h), (0.064 * s_r, 0.27 * h), (0.052 * s_r, 0.30 * h), (0.034 * s_r, 0.32 * h),
        (0.062 * s_r, 0.335 * h), (0.064 * s_r, 0.342 * h), (0.036 * s_r, 0.355 * h),
        (0.028 * s_r, 0.45 * h), (0.055 * s_r, 0.50 * h), (0.064 * s_r, 0.53 * h), (0.048 * s_r, 0.56 * h), (0.029 * s_r, 0.60 * h),
        (0.054 * s_r, 0.70 * h), (0.060 * s_r, 0.72 * h), (0.038 * s_r, 0.74 * h), (0.030 * s_r, 0.80 * h),
        (0.056 * s_r, 0.85 * h), (0.066 * s_r, 0.875 * h), (0.048 * s_r, 0.895 * h),
        (0.068 * s_r, bowl_seat_z - 0.02), (0.062 * s_r, bowl_seat_z),
    ]

    finial_pts = [
        (0.068 * s_r, h - 0.030 * s_r), (0.060 * s_r, h - 0.005 * s_r), (0.044 * s_r, h + 0.015 * s_r),
        (0.024 * s_r, h + 0.034 * s_r), (0.038 * s_r, h + 0.054 * s_r), (0.034 * s_r, h + 0.070 * s_r),
        (0.016 * s_r, h + 0.092 * s_r), (0.005 * s_r, h + 0.112 * s_r), (0.000, h + 0.118 * s_r),
    ]

    def side_flute(r, z, theta):
        if 0.49 * h <= z <= 0.56 * h:
            rib = 0.5 + 0.5 * math.cos(14.0 * theta)
            return (rib - 0.5) * 0.003 * s_r, (1.0 - rib) * 0.48
        return 0.0, 0.0

    add_lathe_rings(bm, pat_layer, norm_pts, n_seg=28, flute_fn=side_flute, uv_scale_u=1.5, uv_scale_v=2.0)
    add_lathe_rings(bm, pat_layer, finial_pts, n_seg=20, uv_scale_u=1.2, uv_scale_v=1.5, close_bottom=True, close_top=False)

    _add_lotus_petal_ring(
        bm, pat_layer, uv_layer,
        count=14, r_inner=0.058 * s_r, r_outer=0.106 * s_r,
        z_base=bowl_seat_z + 0.002, z_tip=bowl_seat_z - 0.012,
        petal_half_width=0.022 * s_r, spine_lift=0.004 * s_r, curl_down=0.015 * s_r,
    )

    stem_obj = finalize_bmesh(bm, f"{name}_Stem", mats["brass_polished"], smooth=True)

    bowl_scale = 0.82 * s_r
    bowl_obj = build_kv_oil_bowl(mats["brass_polished"], bowl_z=h, bowl_scale=bowl_scale, name=f"{name}_Bowl", spout_count=5, n_theta=50)
    pool_obj = build_kv_oil_pool(mats["oil"], pool_z=h - 0.0075 * bowl_scale, bowl_scale=bowl_scale, name=f"{name}_Oil", spout_count=5)
    wick_obj = build_kv_wicks(mats["wick"], spout_radius=WICK_RADIUS * bowl_scale, wick_z=h + 0.007 * bowl_scale, bowl_scale=bowl_scale, name=f"{name}_Wicks", spout_count=5)

    bpy.ops.object.select_all(action="DESELECT")
    for o in (stem_obj, bowl_obj, pool_obj, wick_obj):
        o.select_set(True)
    bpy.context.view_layer.objects.active = stem_obj
    bpy.ops.object.join()
    stem_obj.name = name
    stem_obj.location = Vector(location)
    return stem_obj


# ---------------------------------------------------------------------------
# 6. Export Helpers & EEVEE Verification Renderer
# ---------------------------------------------------------------------------

def count_tris(objs):
    """Return total triangle count across given mesh objects."""
    total = 0
    for o in objs:
        if o.type == "MESH":
            total += sum(max(1, len(p.vertices) - 2) for p in o.data.polygons)
    return total


def export_subset(objs, filepath):
    """Select exact objects and export packed binary glTF (.glb)."""
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.export_scene.gltf(
        filepath=filepath,
        export_format="GLB",
        use_selection=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_texcoords=True,
        export_normals=True,
        export_vertex_color="MATERIAL",
    )


def render_verification_views(peacock_objs, side_objs):
    """Render temple-lit EEVEE verification shots (full hero, macro peacock, opposite-side orbit)."""
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"

    world = bpy.data.worlds.new("VerifyWorld")
    scene.world = world
    wn = world.node_tree.nodes if world.node_tree else None
    if wn is None:
        world.use_nodes = True
        wn = world.node_tree.nodes
    wl = world.node_tree.links
    wn.clear()
    w_out = wn.new("ShaderNodeOutputWorld")
    w_bg = wn.new("ShaderNodeBackground")
    w_bg.inputs["Strength"].default_value = 1.40
    tc = wn.new("ShaderNodeTexCoord")
    sep = wn.new("ShaderNodeSeparateXYZ")
    ramp = wn.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.12
    ramp.color_ramp.elements[0].color = (0.045, 0.020, 0.012, 1.0)
    el_mid = ramp.color_ramp.elements.new(0.52)
    el_mid.color = (0.28, 0.14, 0.045, 1.0)
    ramp.color_ramp.elements[-1].position = 0.88
    ramp.color_ramp.elements[-1].color = (0.95, 0.72, 0.32, 1.0)
    map_rng = wn.new("ShaderNodeMapRange")
    map_rng.inputs["From Min"].default_value = -1.0
    map_rng.inputs["From Max"].default_value = 1.0
    wl.new(tc.outputs["Generated"], sep.inputs["Vector"])
    wl.new(sep.outputs["Z"], map_rng.inputs["Value"])
    wl.new(map_rng.outputs["Result"], ramp.inputs["Fac"])
    wl.new(ramp.outputs["Color"], w_bg.inputs["Color"])
    wl.new(w_bg.outputs["Background"], w_out.inputs["Surface"])

    bpy.ops.mesh.primitive_plane_add(size=12.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "_VerifyFloor"
    fmat = bpy.data.materials.new("_VerifyFloorMat")
    nt_f = _ensure_node_tree(fmat)
    fbsdf = nt_f.nodes.get("Principled BSDF")
    fbsdf.inputs["Base Color"].default_value = (0.06, 0.035, 0.022, 1.0)
    fbsdf.inputs["Roughness"].default_value = 0.22
    floor.data.materials.append(fmat)

    def _add_light(ltype, name, loc, energy, color, size=1.0, target=None):
        ld = bpy.data.lights.new(name, type=ltype)
        ld.energy = energy
        ld.color = color
        if hasattr(ld, "size"):
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        if target is not None:
            d = Vector(target) - Vector(loc)
            lo.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
        return lo

    _add_light("AREA", "_KeyLight", (-1.5, -2.2, 2.3), 240.0, (1.0, 0.90, 0.68), size=1.5, target=(0.0, 0.0, 0.85))
    _add_light("AREA", "_FillLight", (2.0, -1.8, 1.6), 110.0, (1.0, 0.82, 0.56), size=2.0, target=(0.0, 0.0, 0.85))
    _add_light("AREA", "_RimLight", (0.2, 2.2, 2.4), 220.0, (1.0, 0.72, 0.34), size=1.5, target=(0.0, 0.0, 0.95))
    _add_light("POINT", "_BowlGlow", (0.0, -0.22, 0.92), 22.0, (1.0, 0.62, 0.18), size=0.14)

    cam_data = bpy.data.cameras.new("_VerifyCam")
    cam = bpy.data.objects.new("_VerifyCam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def _shoot(cam_loc, target, out_path, lens=52.0, res=(1280, 900)):
        cam_data.lens = lens
        scene.render.resolution_x = res[0]
        scene.render.resolution_y = res[1]
        scene.render.resolution_percentage = 100
        cam.location = Vector(cam_loc)
        cam.rotation_euler = (Vector(target) - Vector(cam_loc)).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)

    _shoot((0.0, -4.55, 1.38), (0.0, 0.45, 0.76), os.path.join(RENDER_DIR, "verify_vilakku.png"), lens=34.0, res=(1400, 960))
    _shoot((-0.01, -1.28, 1.07), (0.01, 0.0, 0.99), os.path.join(RENDER_DIR, "verify_vilakku_macro.png"), lens=54.0, res=(1200, 1000))
    _shoot((0.74, 0.82, 1.24), (0.02, 0.0, 1.04), os.path.join(RENDER_DIR, "verify_vilakku_orbit.png"), lens=58.0, res=(1200, 960))


# ---------------------------------------------------------------------------
# 7. Main Build Pipeline
# ---------------------------------------------------------------------------

def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)

    images = generate_brass_textures(size=1024)
    mats = create_all_materials(images)

    kv_pillar = build_kv_pillar(mats["brass_polished"])
    kv_collar = build_kv_lotus_collar(mats["brass_carved"])
    kv_bowl = build_kv_oil_bowl(mats["brass_polished"], bowl_z=0.850, bowl_scale=1.0, name="KV_OilBowl", n_theta=120)
    kv_pool = build_kv_oil_pool(mats["oil"], pool_z=0.8425, bowl_scale=1.0, name="KV_OilPool")
    kv_wicks = build_kv_wicks(mats["wick"], spout_radius=WICK_RADIUS, wick_z=WICK_Z, bowl_scale=1.0, name="KV_Wicks")
    kv_peacock = build_kv_annam_peacock(mats["brass_carved"])

    peacock_objs = [kv_pillar, kv_collar, kv_bowl, kv_pool, kv_wicks, kv_peacock]

    side_specs = [
        ("SideLamp_FG_Left",  (-1.78, -0.35, 0.00), 1.18),
        ("SideLamp_FG_Right", ( 1.78, -0.35, 0.00), 1.18),
        ("SideLamp_BG_Left",  (-1.25,  2.35, 0.56), 1.38),
        ("SideLamp_BG_Right", ( 1.25,  2.35, 0.56), 1.38),
    ]
    side_objs = [build_side_deepastambham(n, loc, bz, mats) for n, loc, bz in side_specs]

    print("=== TRIANGLE BUDGET REPORT ===")
    for o in peacock_objs:
        print(f"  {o.name:20s}: {count_tris([o]):6d} tris")
    p_tris = count_tris(peacock_objs)
    s_tris = count_tris(side_objs)
    print(f"  Peacock GLB total   : {p_tris:6d} tris")
    print(f"  Side Lamps GLB total: {s_tris:6d} tris")
    print(f"  COMBINED TOTAL      : {p_tris + s_tris:6d} tris (budget <= 65000)")

    export_subset(peacock_objs, PEACOCK_GLB)
    export_subset(side_objs, SIDE_GLB)
    print(f"Exported: {PEACOCK_GLB} ({os.path.getsize(PEACOCK_GLB)} bytes)")
    print(f"Exported: {SIDE_GLB} ({os.path.getsize(SIDE_GLB)} bytes)")

    render_verification_views(peacock_objs, side_objs)
    print("Verification renders written to:", RENDER_DIR)


if __name__ == "__main__":
    main()
