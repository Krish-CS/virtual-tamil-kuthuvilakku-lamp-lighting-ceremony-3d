"""
build_master_scene.py — Master Production Scene Assembly & 4K Cycles Beauty Pass
Assembles:
  1. Dravidian Temple Mandapa (Polished Floor, Steps, Carved Pillars, Arch, Golden Doors, Floral Canopies, Urns)
  2. Authentic Poo Kolam floor mandala
  3. Peacock Kuthu Vilakku with lit wicks and fresh marigold garland collar
  4. Lord Vinayagar Hero in Sanctum (Agama Shastra authentic, 4 arms, attributes, Kireedam, glowing golden halo)
  5. The Host Hero in Ceremonial Welcome (Kanjeevaram saree, jewelry, cascading jasmine, welcoming mudra)
  6. 4K CC0 Studio HDRI + Warm Temple Diya Candlelight + Sanctum Divine Glow
  7. 4K Cinematic Beauty Render (AgX Medium High Contrast, GPU OptiX + OpenImageDenoise)
Saves:
  blender/hero_scenes/master_scene.blend
  blender/hero_renders/beauty_master_scene_4k.png
"""

import math
import os
import sys
import bpy
from mathutils import Matrix, Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import common_studio

ROOT_DIR = r"d:\VILAKU INAUGRAL ANIMATION"
SCENES_DIR = os.path.join(ROOT_DIR, "blender", "hero_scenes")
RENDERS_DIR = os.path.join(ROOT_DIR, "blender", "hero_renders")
OUT_BLEND = os.path.join(SCENES_DIR, "master_scene.blend")
OUT_4K_RENDER = os.path.join(RENDERS_DIR, "beauty_master_scene_4k.png")

VINAYAGAR_BLEND = os.path.join(SCENES_DIR, "vinayagar_hero.blend")
HOST_BLEND = os.path.join(SCENES_DIR, "host_hero.blend")
HALL_GLB = os.path.join(ROOT_DIR, "public", "models", "temple_hall_blender.glb")
KV_GLB = os.path.join(ROOT_DIR, "public", "models", "kuthu_vilakku_blender.glb")


def append_from_blend(blend_path, object_names, target_coll, rename_prefix=None):
    """Safely append objects from an existing .blend file into target_coll."""
    if not os.path.exists(blend_path):
        print(f"[ERROR] Blend file not found: {blend_path}")
        return []

    before = set(bpy.data.objects.keys())
    with bpy.data.libraries.load(blend_path, link=False) as (data_from, data_to):
        data_to.objects = [name for name in object_names if name in data_from.objects]

    new_objs = []
    for obj in data_to.objects:
        if obj is None:
            continue
        if obj.name not in before:
            # Unlink from other collections and link to target_coll
            for c in list(obj.users_collection):
                c.objects.unlink(obj)
            target_coll.objects.link(obj)
            if rename_prefix and not obj.name.startswith(rename_prefix):
                obj.name = f"{rename_prefix}_{obj.name}"
            new_objs.append(obj)
    print(f"[APPEND] Appended {len(new_objs)} objects from {os.path.basename(blend_path)}")
    return new_objs


def import_glb_to_coll(glb_path, target_coll):
    """Import a GLB file and organize all imported objects into target_coll."""
    if not os.path.exists(glb_path):
        print(f"[ERROR] GLB file not found: {glb_path}")
        return []

    before = set(bpy.data.objects.keys())
    bpy.ops.import_scene.gltf(filepath=glb_path)
    new_names = set(bpy.data.objects.keys()) - before

    imported = []
    for n in sorted(new_names):
        o = bpy.data.objects[n]
        for c in list(o.users_collection):
            c.objects.unlink(o)
        target_coll.objects.link(o)
        imported.append(o)
    print(f"[IMPORT GLB] Imported {len(imported)} objects from {os.path.basename(glb_path)}")
    return imported


def add_flame_point_light(name, pos, energy=35.0, radius=0.045, color=(1.0, 0.72, 0.35), coll=None):
    """Add a point light representing warm butter lamp flame emission."""
    ld = bpy.data.lights.new(name, type="POINT")
    ld.energy = energy
    ld.shadow_soft_size = radius
    ld.color = color
    lo = bpy.data.objects.new(name, ld)
    lo.location = Vector(pos)
    if coll:
        coll.objects.link(lo)
    else:
        bpy.context.scene.collection.objects.link(lo)
    return lo


def build_master_scene():
    print("\n=======================================================")
    print("MASTER PRODUCTION SCENE PIPELINE — BLENDER 5.3 LTS")
    print("=======================================================")

    # 1. Reset scene to empty factory state
    bpy.ops.wm.read_factory_settings(use_empty=True)
    common_studio.ensure_dirs()

    # 2. Configure Metric, Cycles GPU OptiX, AgX Medium High Contrast
    scene = common_studio.configure_scene_cycles_agx(samples=96, res_x=2880, res_y=2160)

    # 3. Poly Haven 4K Studio HDRI + Studio Lights
    poly_assets = common_studio.fetch_polyhaven_assets()
    hdri_path = poly_assets.get("studio_hdri")
    common_studio.setup_studio_world_and_lights(hdri_path=hdri_path, hdri_strength=0.55)

    # 4. Master Collections Organization
    coll_env = bpy.data.collections.new("01_Temple_Environment")
    coll_vilakku = bpy.data.collections.new("02_Kuthu_Vilakku")
    coll_vinayagar = bpy.data.collections.new("03_Lord_Vinayagar_Hero")
    coll_host = bpy.data.collections.new("04_The_Host_Hero")
    coll_lights = bpy.data.collections.new("05_Ceremonial_Lights")
    coll_cams = bpy.data.collections.new("06_Cameras")

    for c in (coll_env, coll_vilakku, coll_vinayagar, coll_host, coll_lights, coll_cams):
        scene.collection.children.link(c)

    # 5. Import Temple Mandapa Environment (Architecture, Steps, Pillars, Garlands, Urns, Side Lamps)
    print("\n--- 1. Importing Temple Environment ---")
    env_objs = import_glb_to_coll(HALL_GLB, coll_env)

    # 6. Import Peacock Kuthu Vilakku (Annam bird, oil bowl, wicks, flower collar)
    print("\n--- 2. Importing Peacock Kuthu Vilakku ---")
    kv_objs = import_glb_to_coll(KV_GLB, coll_vilakku)
    # Position Kuthu Vilakku at center stage (0, 0.35, 0)
    for o in kv_objs:
        if o.parent is None:
            o.location = Vector((0.0, 0.35, 0.0))

    # 7. Append Lord Vinayagar Hero from vinayagar_hero.blend
    print("\n--- 3. Appending Lord Vinayagar Hero ---")
    vin_names = [
        "Head_Elephant", "Body_Vinayagar", "Kireedam_Crown", "Poonool_Sacred_Cord",
        "Veshti_Cloth", "Angavastram_Shawl", "Peetha_Pedestal", "Mala_Flower_Garland",
        "Jewelry_Vinayagar", "Tusk_Right_Intact", "Tusk_Left_Broken",
        "Eye_Inner_L", "Eye_Inner_R", "Eye_Cornea_L", "Eye_Cornea_R",
        "Tear_Meniscus_L", "Tear_Meniscus_R",
        "Attr_Padma_Lotus", "Attr_Modakam_Bowl", "Attr_Ankusha", "Attr_Pasha",
        "Hair_Trunk_Bristles", "Hair_Vinayagar_Lashes",
        "Rig_Vinayagar"
    ]
    vin_objs = append_from_blend(VINAYAGAR_BLEND, vin_names, coll_vinayagar)

    # Elevate and place Lord Vinayagar inside the central sanctum atop the grand steps
    # Sanctum landing is at Y ~ 4.25, Z ~ 0.58
    vin_target_loc = Vector((0.0, 4.35, 0.58))
    for o in vin_objs:
        if o.parent is None:
            o.location += vin_target_loc

    # Add Sanctum Golden Aura Divine Halo & Radiance Light
    # Divine Golden Halo light behind Lord Vinayagar
    ld_halo = bpy.data.lights.new("Light_Sanctum_Halo", type="POINT")
    ld_halo.energy = 450.0
    ld_halo.shadow_soft_size = 0.65
    ld_halo.color = (1.0, 0.78, 0.32)
    lo_halo = bpy.data.objects.new("Light_Sanctum_Halo", ld_halo)
    lo_halo.location = Vector((0.0, 4.75, 1.95))
    coll_lights.objects.link(lo_halo)

    # Soft warm spotlight on Lord Vinayagar
    ld_vin_spot = bpy.data.lights.new("Light_Vinayagar_Spot", type="SPOT")
    ld_vin_spot.energy = 380.0
    ld_vin_spot.spot_size = math.radians(45.0)
    ld_vin_spot.spot_blend = 0.40
    ld_vin_spot.color = (1.0, 0.92, 0.82)
    lo_vin_spot = bpy.data.objects.new("Light_Vinayagar_Spot", ld_vin_spot)
    lo_vin_spot.location = Vector((0.0, 2.10, 2.65))
    lo_vin_spot.rotation_euler = (Vector((0.0, 4.35, 1.45)) - lo_vin_spot.location).normalized().to_track_quat("-Z", "Y").to_euler()
    coll_lights.objects.link(lo_vin_spot)

    # 8. Append The Host Hero from host_hero.blend
    print("\n--- 4. Appending The Host Hero ---")
    host_names = [
        "Head_Mesh", "Body_Mesh", "Eye_Mesh", "EyeAO_Mesh", "Eyelash_Mesh", "Teeth_Mesh",
        "Blouse_Kanjeevaram", "Saree_Skirt", "Saree_FrontPleats", "Saree_Pleats", "Saree_Pallu",
        "Skin_NeckChest", "Skin_LeftArm", "Skin_RightArm",
        "Skin_LeftFoot", "Skin_RightFoot", "Host_Fingernails",
        "Hair_Host_HighBun", "Hair_SouthIndian",
        "Jasmine_CascadingGarland_Left", "Jasmine_CascadingGarland_Right", "Jasmine_EarClusters",
        "Jasmine_Left", "Jasmine_Right",
        "Jewelry_Jhumka_Left", "Jewelry_Jhumka_Right", "Jewelry_Necklace",
        "Jewelry_Bangles_L", "Jewelry_Bangles_R",
        "Curves_Host_Scalp", "Curves_Host_Brows", "Curves_Host_Lashes",
        "Curves_PeachFuzz_CheekJaw", "Curves_PeachFuzz_Nose",
        "Rig_Host"
    ]
    host_objs = append_from_blend(HOST_BLEND, host_names, coll_host)

    # Position Host Hero at Stage Right in welcoming stance
    # Host stands at x = -0.96, y = 0.95, z = 0.0, turned slightly (18 deg) toward the lamp and camera
    host_target_loc = Vector((-0.96, 0.95, 0.0))
    host_rot_z = math.radians(16.0)
    for o in host_objs:
        if o.parent is None:
            o.location += host_target_loc
            o.rotation_euler.z += host_rot_z

    # Soft flattering key light for the Host
    ld_host_key = bpy.data.lights.new("Light_Host_Key", type="AREA")
    ld_host_key.energy = 160.0
    ld_host_key.size = 1.10
    ld_host_key.color = (1.0, 0.94, 0.88)
    lo_host_key = bpy.data.objects.new("Light_Host_Key", ld_host_key)
    lo_host_key.location = Vector((-1.85, -0.65, 1.85))
    lo_host_key.rotation_euler = (Vector((-0.96, 0.95, 1.45)) - lo_host_key.location).normalized().to_track_quat("-Z", "Y").to_euler()
    coll_lights.objects.link(lo_host_key)

    # Crisp rim light on Host's silk saree pallu and jasmine
    ld_host_rim = bpy.data.lights.new("Light_Host_Rim", type="AREA")
    ld_host_rim.energy = 140.0
    ld_host_rim.size = 0.80
    ld_host_rim.color = (1.0, 0.86, 0.68)
    lo_host_rim = bpy.data.objects.new("Light_Host_Rim", ld_host_rim)
    lo_host_rim.location = Vector((-0.55, 2.25, 2.05))
    lo_host_rim.rotation_euler = (Vector((-0.96, 0.95, 1.45)) - lo_host_rim.location).normalized().to_track_quat("-Z", "Y").to_euler()
    coll_lights.objects.link(lo_host_rim)

    # 9. Add Warm Diya Flame Lights for Kuthu Vilakku (5 cardinal wicks)
    print("\n--- 5. Adding Ceremonial Diya Lights ---")
    kv_flame_z = 0.875
    kv_r = 0.236
    kv_center = Vector((0.0, 0.35, 0.0))
    for i in range(5):
        ang = 2.0 * math.pi * i / 5.0 - math.pi / 2.0
        fx = kv_center.x + kv_r * math.cos(ang)
        fy = kv_center.y + kv_r * math.sin(ang)
        fz = kv_flame_z
        add_flame_point_light(f"Flame_KV_{i+1}", (fx, fy, fz), energy=28.0, radius=0.035, coll=coll_lights)

    # Add Diya Flame Lights for Side Lamps
    side_positions = [
        (-1.76, -0.30, 0.98),
        ( 1.76, -0.30, 0.98),
        (-1.28,  3.16, 1.42),
        ( 1.28,  3.16, 1.42),
    ]
    for idx, (sx, sy, sz) in enumerate(side_positions):
        add_flame_point_light(f"Flame_Side_{idx+1}", (sx, sy, sz), energy=35.0, radius=0.045, coll=coll_lights)

    # 10. Cameras Configuration
    print("\n--- 6. Setting Up Cinematic Cameras ---")
    # A. Cam_Master_Ceremony (50mm wide-medium full ceremonial view)
    cam_master_data = bpy.data.cameras.new("Cam_Master_Ceremony")
    cam_master_data.lens = 48.0
    cam_master_data.sensor_width = 36.0
    cam_master_obj = bpy.data.objects.new("Cam_Master_Ceremony", cam_master_data)
    cam_master_obj.location = Vector((0.0, -2.65, 1.42))
    target_ceremony = Vector((0.0, 1.25, 1.05))
    cam_master_obj.rotation_euler = (target_ceremony - cam_master_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    coll_cams.objects.link(cam_master_obj)

    # B. Cam_Vinayagar_Close (85mm portrait of Lord Vinayagar)
    cam_vin_data = bpy.data.cameras.new("Cam_Vinayagar_Close")
    cam_vin_data.lens = 85.0
    cam_vin_data.sensor_width = 36.0
    cam_vin_obj = bpy.data.objects.new("Cam_Vinayagar_Close", cam_vin_data)
    cam_vin_obj.location = Vector((0.0, 1.85, 1.95))
    target_vin = Vector((0.0, 4.35, 1.55))
    cam_vin_obj.rotation_euler = (target_vin - cam_vin_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    coll_cams.objects.link(cam_vin_obj)

    # C. Cam_Host_Close (85mm portrait of The Host)
    cam_host_data = bpy.data.cameras.new("Cam_Host_Close")
    cam_host_data.lens = 85.0
    cam_host_data.sensor_width = 36.0
    cam_host_obj = bpy.data.objects.new("Cam_Host_Close", cam_host_data)
    cam_host_obj.location = Vector((-0.88, -0.65, 1.62))
    target_host = Vector((-0.96, 0.95, 1.55))
    cam_host_obj.rotation_euler = (target_host - cam_host_obj.location).normalized().to_track_quat("-Z", "Y").to_euler()
    coll_cams.objects.link(cam_host_obj)

    # Set active camera
    scene.camera = cam_master_obj

    # 11. Save master_scene.blend
    print("\n--- 7. Saving master_scene.blend ---")
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"[SAVE] Master Scene saved successfully to: {OUT_BLEND}")

    # 12. Render Final 4K Cycles Beauty Showcase Pass
    print("\n--- 8. Rendering Final 4K Beauty Pass (beauty_master_scene_4k.png) ---")
    common_studio.render_cycles_pass(
        OUT_4K_RENDER,
        cam_master_obj,
        samples=96,
        res_x=2880,
        res_y=2160,
    )
    print(f"[RENDER COMPLETE] 4K Beauty Pass saved to: {OUT_4K_RENDER}")
    print("=======================================================\n")


if __name__ == "__main__":
    build_master_scene()
