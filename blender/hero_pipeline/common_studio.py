"""
common_studio.py — Shared Phase 1 Blender 5.3 LTS Hero Studio Utilities
Configures Metric units, Cycles GPU (OPTIX/CUDA RTX 2050 + OpenImageDenoise),
AgX Medium High Contrast color management, locked Reference Empties,
85mm-135mm portrait cameras, CC0 asset fetcher (Poly Haven + Human Base Meshes),
and diagnostic Clay / Skin / Deformation / 4K Beauty render helpers.
"""

import json
import math
import os
import urllib.request
import zipfile
import bpy
from mathutils import Vector

ROOT_DIR = r"d:\VILAKU INAUGRAL ANIMATION"
REF_DIR = os.path.join(ROOT_DIR, "REFERENCE")
CC0_DIR = os.path.join(ROOT_DIR, "blender", "assets_cc0")
SCENES_DIR = os.path.join(ROOT_DIR, "blender", "hero_scenes")
RENDERS_DIR = os.path.join(ROOT_DIR, "blender", "hero_renders")
PIPE_DIR = os.path.join(ROOT_DIR, "blender", "hero_pipeline")


def ensure_dirs():
    for d in (CC0_DIR, SCENES_DIR, RENDERS_DIR, PIPE_DIR):
        os.makedirs(d, exist_ok=True)


def fetch_url(url, out_path):
    if os.path.exists(out_path) and os.path.getsize(out_path) > 1024:
        return out_path
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "BlenderHeroPipeline/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        data = resp.read()
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"[CC0 FETCH] {os.path.basename(out_path)} ({len(data)/1024:.1f} KB)")
    return out_path


def fetch_polyhaven_assets():
    """Fetch 4K CC0 Studio HDRI + silk/metal texture sets from Poly Haven API."""
    ensure_dirs()
    out = {}

    # 1. 4K Studio HDRI (studio_small_09)
    hdr_path = os.path.join(CC0_DIR, "studio_small_09_4k.hdr")
    if not os.path.exists(hdr_path):
        try:
            req = urllib.request.Request(
                "https://api.polyhaven.com/files/studio_small_09",
                headers={"User-Agent": "BlenderHeroPipeline/1.0"},
            )
            d = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
            hdr_url = d["hdri"]["4k"]["hdr"]["url"]
            fetch_url(hdr_url, hdr_path)
        except Exception as e:
            print(f"[WARN] Studio HDRI fetch failed: {e}")
    out["studio_hdri"] = hdr_path if os.path.exists(hdr_path) else None

    # 2. Fetch a fine woven fabric texture set from Poly Haven (`cotton_jersey` or `fabric_pattern_07`)
    for tex_id in ("fabric_pattern_07", "denim_fabric_02"):
        tex_dir = os.path.join(CC0_DIR, tex_id)
        if not os.path.exists(os.path.join(tex_dir, "nor_gl.png")):
            try:
                req = urllib.request.Request(
                    f"https://api.polyhaven.com/files/{tex_id}",
                    headers={"User-Agent": "BlenderHeroPipeline/1.0"},
                )
                d = json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
                for k in ("Diffuse", "nor_gl", "roughness"):
                    if k in d and "2k" in d[k] and "png" in d[k]["2k"]:
                        fetch_url(d[k]["2k"]["png"]["url"], os.path.join(tex_dir, f"{k}.png"))
                    elif k in d and "1k" in d[k] and "jpg" in d[k]["1k"]:
                        fetch_url(d[k]["1k"]["jpg"]["url"], os.path.join(tex_dir, f"{k}.jpg"))
            except Exception as e:
                print(f"[WARN] PolyHaven tex {tex_id} fetch skipped: {e}")
        out[tex_id] = tex_dir
    return out


def configure_scene_cycles_agx(samples=64, res_x=1200, res_y=1600):
    """
    Phase 1 standard configuration:
      - Metric units (scale 1.0)
      - Cycles GPU compute (OPTIX -> CUDA -> CPU fallback) + OpenImageDenoise
      - Color Management = AgX, Look = AgX - Medium High Contrast
    """
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0

    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons.get("cycles").preferences
    selected_dev = "CPU"
    for ct in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = ct
            prefs.refresh_devices()
            gpu_devs = [d for d in prefs.devices if d.type == ct]
            if gpu_devs:
                for d in prefs.devices:
                    d.use = (d.type == ct)
                scene.cycles.device = "GPU"
                selected_dev = f"GPU ({ct}: {gpu_devs[0].name})"
                break
        except Exception:
            pass
    if selected_dev == "CPU":
        scene.cycles.device = "CPU"

    scene.cycles.samples = samples
    scene.cycles.use_auto_tile = False
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    print(f"[CYCLES SETUP] device={selected_dev}, samples={samples}, res={res_x}x{res_y}, view=AgX")
    return scene


def setup_studio_world_and_lights(hdri_path=None, hdri_strength=0.65):
    """Add 4K CC0 Studio HDRI + balanced warm key/cool-fill/rim 3-point lighting."""
    scene = bpy.context.scene
    world = bpy.data.worlds.new("HeroStudioWorld")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = hdri_strength
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    if hdri_path and os.path.exists(hdri_path):
        tex = nt.nodes.new("ShaderNodeTexEnvironment")
        tex.image = bpy.data.images.load(hdri_path, check_existing=True)
        nt.links.new(tex.outputs["Color"], bg.inputs["Color"])
    else:
        bg.inputs["Color"].default_value = (0.18, 0.14, 0.11, 1.0)

    light_coll = bpy.data.collections.get("Studio_Lights") or bpy.data.collections.new("Studio_Lights")
    if light_coll.name not in scene.collection.children:
        scene.collection.children.link(light_coll)

    def add_area(name, loc, target, energy, size, color):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(target) - lo.location).normalized().to_track_quat("-Z", "Y").to_euler()
        light_coll.objects.link(lo)
        return lo

    # Portrait 3-point lighting: Key warm, Soft fill slightly cooler, crisp Rim for peach fuzz & hair silhouette
    add_area("Key_Portrait", (-1.55, -2.25, 1.95), (0.0, 0.0, 1.15), 220.0, 1.4, (1.0, 0.93, 0.85))
    add_area("Fill_Soft",    ( 1.85, -2.10, 1.45), (0.0, 0.0, 1.05), 95.0,  2.2, (0.90, 0.94, 1.0))
    add_area("Rim_Back",     ( 0.55,  1.95, 2.25), (0.0, 0.0, 1.35), 260.0, 1.2, (1.0, 0.86, 0.65))
    add_area("Eye_Catch",    (-0.35, -1.65, 1.65), (0.0, 0.0, 1.55), 35.0,  0.35, (1.0, 0.98, 0.95))
    return light_coll


def add_locked_reference_empties(refs_spec, coll_name="References"):
    """
    Create locked Reference Image Empties aligned to Front (-Y) and Right (+X) orthographic views.
    refs_spec: list of (name, filename, location, rot_euler_deg, size)
    """
    coll = bpy.data.collections.get(coll_name) or bpy.data.collections.new(coll_name)
    if coll.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(coll)

    created = []
    for name, filename, loc, rot_deg, size in refs_spec:
        path = os.path.join(REF_DIR, filename)
        if not os.path.exists(path):
            print(f"[WARN] Missing ref image: {path}")
            continue
        empty = bpy.data.objects.new(name, None)
        empty.empty_display_type = "IMAGE"
        empty.empty_display_size = size
        empty.data = bpy.data.images.load(path, check_existing=True)
        empty.use_empty_image_alpha = True
        empty.color[3] = 0.55
        empty.location = Vector(loc)
        empty.rotation_euler = tuple(math.radians(a) for a in rot_deg)
        empty.hide_render = True
        empty.lock_location = (True, True, True)
        empty.lock_rotation = (True, True, True)
        empty.lock_scale = (True, True, True)
        coll.objects.link(empty)
        created.append(empty)
    return created


def create_portrait_camera(name, loc, target, lens_mm=105.0, sensor_width=36.0):
    """85mm-135mm portrait lens eliminates perspective distortion."""
    cd = bpy.data.cameras.new(name)
    cd.lens = lens_mm
    cd.sensor_width = sensor_width
    cd.clip_start = 0.02
    cd.clip_end = 100.0
    co = bpy.data.objects.new(name, cd)
    co.location = Vector(loc)
    co.rotation_euler = (Vector(target) - co.location).normalized().to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.collection.objects.link(co)
    return co


def render_diagnostic_clay(filepath, cam_obj, samples=32, res_x=960, res_y=1280):
    """Diagnostic Pass 1: Neutral gray clay material override to inspect silhouette & proportions."""
    scene = bpy.context.scene
    clay = bpy.data.materials.new("_Diag_Clay")
    clay.use_nodes = True
    bsdf = clay.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.45, 0.45, 0.46, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.52

    vl = bpy.context.view_layer
    prev_override = vl.material_override
    prev_samples = scene.cycles.samples
    prev_rx, prev_ry = scene.render.resolution_x, scene.render.resolution_y

    # Temporarily hide transparent outer corneas/meniscus so clay shows actual eyeball spheres
    hidden_glass = []
    for o in bpy.data.objects:
        if any(k in o.name.lower() for k in ("cornea", "meniscus")):
            if not o.hide_render:
                o.hide_render = True
                hidden_glass.append(o)

    vl.material_override = clay
    scene.camera = cam_obj
    scene.cycles.samples = samples
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)

    vl.material_override = prev_override
    scene.cycles.samples = prev_samples
    scene.render.resolution_x, scene.render.resolution_y = prev_rx, prev_ry
    for o in hidden_glass:
        o.hide_render = False
    bpy.data.materials.remove(clay)
    print(f"[DIAG CLAY] Saved {filepath}")


def render_cycles_pass(filepath, cam_obj, samples=64, res_x=1080, res_y=1440):
    scene = bpy.context.scene
    prev_s = scene.cycles.samples
    prev_rx, prev_ry = scene.render.resolution_x, scene.render.resolution_y
    scene.camera = cam_obj
    scene.cycles.samples = samples
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.filepath = filepath
    bpy.ops.render.render(write_still=True)
    scene.cycles.samples = prev_s
    scene.render.resolution_x, scene.render.resolution_y = prev_rx, prev_ry
    print(f"[CYCLES RENDER] Saved {filepath}")


if __name__ == "__main__":
    assets = fetch_polyhaven_assets()
    print("Phase 1 CC0 Assets Ready:", assets)
