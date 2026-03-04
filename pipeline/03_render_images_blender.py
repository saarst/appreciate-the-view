import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector


def load_allowed_models(models_list: Path):
    if not models_list.exists():
        raise FileNotFoundError(f"models list not found: {models_list}")
    with open(models_list, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def scene_meshes():
    for obj in bpy.context.scene.objects.values():
        if isinstance(obj.data, bpy.types.Mesh):
            yield obj


def scene_root_objects():
    for obj in bpy.context.scene.objects.values():
        if not obj.parent:
            yield obj


def scene_bbox(single_obj=None, ignore_matrix=False):
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False

    for obj in scene_meshes() if single_obj is None else [single_obj]:
        found = True
        for coord in obj.bound_box:
            coord_vec = Vector(coord)
            if not ignore_matrix:
                coord_vec = obj.matrix_world @ coord_vec
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord_vec))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord_vec))

    if not found:
        raise RuntimeError("no mesh objects in scene")

    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene(rotate_z_deg: float = 90.0):
    for obj in scene_root_objects():
        obj.rotation_euler = Euler((0, 0, math.radians(rotate_z_deg)), "XYZ")
    bpy.context.view_layer.update()

    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)

    for obj in scene_root_objects():
        obj.scale = obj.scale * scale
    bpy.context.view_layer.update()

    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    for obj in scene_root_objects():
        obj.matrix_world.translation += offset
    bpy.context.view_layer.update()


def reset_lighting(total_energy: float = 150.0):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()

    def create_area_light(name, location, energy, size=4.0):
        light_data = bpy.data.lights.new(name=name, type="AREA")
        light_data.energy = energy
        light_data.shape = "SQUARE"
        light_data.size = size
        light_obj = bpy.data.objects.new(name, light_data)
        bpy.context.collection.objects.link(light_obj)
        light_obj.location = location

    light_config = [
        ("TopLight", (0, 0, 2.0), 0.20),
        ("FrontLight", (0, -2, 0.5), 0.20),
        ("LeftLight", (-2, 0, 0.5), 0.20),
        ("RightLight", (2, 0, 0.5), 0.20),
        ("BackLight", (0, 2, 0.5), 0.20),
        ("BottomLight", (0, 0, -1.5), 0.05),
    ]

    for name, location, frac in light_config:
        create_area_light(name, location, frac * total_energy)


def setup_scene(resolution: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution

    world = bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    bg_node = world.node_tree.nodes.get("Background")
    if bg_node:
        bg_node.inputs[1].default_value = 0.0


def create_camera(lens: float, sensor_width: float):
    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.data.lens = lens
    cam.data.sensor_width = sensor_width
    return cam


def clear_scene_objects():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def main():
    parser = argparse.ArgumentParser(description="Render multi-view object images with Blender")
    parser.add_argument("--objects_dir", type=Path, default=Path("artifacts/objects"))
    parser.add_argument("--images_dir", type=Path, default=Path("artifacts/images"))
    parser.add_argument("--models_list", type=Path, default=Path("lists/models.txt"))
    parser.add_argument("--num_views", type=int, default=16)
    parser.add_argument("--elevation_deg", type=float, default=30.0)
    parser.add_argument("--distance", type=float, default=1.85)
    parser.add_argument("--lens", type=float, default=35.0)
    parser.add_argument("--sensor_width", type=float, default=32.0)
    parser.add_argument("--resolution", type=int, default=576)
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    args = parser.parse_args(argv)

    allowed_models = load_allowed_models(args.models_list)

    setup_scene(args.resolution)

    for obj_folder in sorted(args.objects_dir.iterdir()):
        if not obj_folder.is_dir() or obj_folder.name not in allowed_models:
            continue

        obj_file = obj_folder / "model.obj"
        if not obj_file.exists():
            print(f"skipping {obj_folder.name}: missing model.obj")
            continue

        output_path = args.images_dir / obj_folder.name
        output_path.mkdir(parents=True, exist_ok=True)

        clear_scene_objects()
        cam = create_camera(args.lens, args.sensor_width)

        bpy.ops.wm.obj_import(filepath=str(obj_file))
        imported_meshes = [obj for obj in bpy.context.selected_objects if obj.type == "MESH"]
        if not imported_meshes:
            print(f"skipping {obj_folder.name}: no mesh imported")
            continue

        normalize_scene()
        reset_lighting()

        for i in range(args.num_views):
            angle_deg = i * 360 / args.num_views
            angle_rad = math.radians(angle_deg)
            elev_rad = math.radians(args.elevation_deg)

            x = args.distance * math.cos(angle_rad) * math.cos(elev_rad)
            y = args.distance * math.sin(angle_rad) * math.cos(elev_rad)
            z = args.distance * math.sin(elev_rad)
            cam.location = (x, y, z)

            direction = -Vector((x, y, z)).normalized()
            cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

            bpy.context.scene.render.filepath = str(output_path / f"image_{i}.png")
            bpy.ops.render.render(write_still=True)

        print(f"rendered {obj_folder.name}")


if __name__ == "__main__":
    main()
