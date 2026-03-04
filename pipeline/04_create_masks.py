import argparse
import math
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
from pytorch3d.io import load_objs_as_meshes
from pytorch3d.renderer import (
    AmbientLights,
    MeshRasterizer,
    PerspectiveCameras,
    RasterizationSettings,
    SoftPhongShader,
    TexturesAtlas,
    look_at_view_transform,
)
from pytorch3d.structures import Meshes
from pytorch3d.transforms import RotateAxisAngle
from torchvision.transforms.functional import rgb_to_grayscale, to_pil_image


if torch.cuda.is_available():
    DEVICE = torch.device("cuda:0")
    torch.cuda.set_device(DEVICE)
else:
    DEVICE = torch.device("cpu")


def load_allowed_models(models_list: Path):
    if not models_list.exists():
        raise FileNotFoundError(f"models list not found: {models_list}")
    with open(models_list, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def get_ellipse(k: int):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1), (k, k))


def draw_lines_from_single_ref_pytorch(ref_point, start_points, resolution: int):
    mask = torch.zeros((resolution, resolution), device=DEVICE)
    ref_point = torch.as_tensor(ref_point, dtype=torch.float32, device=mask.device)
    start_points = torch.as_tensor(start_points, dtype=torch.float32, device=mask.device)

    max_length = math.ceil(max(mask.shape) * 2**0.5)
    directions = (start_points - ref_point)
    norms = directions.norm(dim=1, keepdim=True).clamp_min(1e-6)
    directions = directions / norms

    steps = torch.arange(0, max_length, dtype=torch.float32, device=mask.device).view(-1, 1)
    line_points = start_points[:, None, :] + steps * directions[:, None, :]
    line_points = torch.round(line_points).long().view(-1, 2)

    valid = (
        (line_points[:, 1] >= 0)
        & (line_points[:, 1] < mask.shape[0])
        & (line_points[:, 0] >= 0)
        & (line_points[:, 0] < mask.shape[1])
    )
    valid_points = line_points[valid]

    if valid_points.numel() > 0:
        mask[valid_points[:, 1], valid_points[:, 0]] = 255

    return mask


def save_boundary_image(mask, background_mask, save_path: Path):
    background_mask = background_mask.to(dtype=torch.uint8)
    boundary_mask = torch.where(background_mask > 0, mask, 0)

    boundary_np = boundary_mask.cpu().numpy().astype(np.uint8)
    boundary_opened = cv.morphologyEx(boundary_np, cv.MORPH_OPEN, get_ellipse(3))
    to_pil_image(torch.from_numpy(boundary_opened)).save(save_path)


def normalize_mesh_zero123_style(mesh: Meshes) -> Meshes:
    verts = mesh.verts_packed()
    rotate_x = RotateAxisAngle(angle=-90, axis="X", degrees=True, device=verts.device)
    verts_rot = rotate_x.transform_points(verts)

    bbox_min = verts_rot.min(dim=0).values
    bbox_max = verts_rot.max(dim=0).values
    bbox_center = (bbox_min + bbox_max) / 2
    scale = 1.0 / (bbox_max - bbox_min).max()

    verts_norm = (verts_rot - bbox_center) * scale
    return Meshes(verts=[verts_norm], faces=mesh.faces_list(), textures=mesh.textures)


def main():
    parser = argparse.ArgumentParser(description="Render masks and epipolar boundary masks with PyTorch3D")
    parser.add_argument("--objects_dir", type=Path, default=Path("artifacts/objects"))
    parser.add_argument("--masks_dir", type=Path, default=Path("artifacts/masks"))
    parser.add_argument("--boundary_masks_dir", type=Path, default=Path("artifacts/boundary_masks"))
    parser.add_argument("--models_list", type=Path, default=Path("lists/models.txt"))
    parser.add_argument("--num_views", type=int, default=16)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--distance", type=float, default=1.85)
    parser.add_argument("--elevation", type=float, default=30.0)
    parser.add_argument("--lens", type=float, default=35.0)
    parser.add_argument("--sensor_width", type=float, default=32.0)
    args = parser.parse_args()

    args.masks_dir.mkdir(parents=True, exist_ok=True)
    args.boundary_masks_dir.mkdir(parents=True, exist_ok=True)

    allowed_models = load_allowed_models(args.models_list)
    offsets = range(args.num_views)

    f_ndc = (args.lens / args.sensor_width) * 2

    for subfolder in sorted(args.objects_dir.iterdir()):
        if not subfolder.is_dir() or subfolder.name not in allowed_models:
            continue

        obj_filename = subfolder / "model.obj"
        if not obj_filename.exists():
            print(f"skipping {subfolder.name}: missing model.obj")
            continue

        object_masks_folder = args.masks_dir / subfolder.name
        object_masks_folder.mkdir(parents=True, exist_ok=True)

        object_boundary_folder = args.boundary_masks_dir / subfolder.name
        object_boundary_folder.mkdir(parents=True, exist_ok=True)

        mesh = load_objs_as_meshes([obj_filename], device=DEVICE, create_texture_atlas=True)
        mesh = normalize_mesh_zero123_style(mesh)

        raster_settings = RasterizationSettings(image_size=args.resolution, blur_radius=0.0, faces_per_pixel=1)

        meshes = mesh.extend(args.num_views)
        texture_atlas = meshes.textures.atlas_padded()
        _, num_faces, _, _, _ = texture_atlas.shape

        elev = torch.ones(args.num_views) * args.elevation
        azim = torch.arange(0, 360, step=(360 / args.num_views))

        rotation, translation = look_at_view_transform(dist=args.distance, elev=elev, azim=azim, device=DEVICE)
        focal_length = torch.tensor([[f_ndc, f_ndc]] * args.num_views, device=DEVICE)
        cameras = PerspectiveCameras(device=DEVICE, R=rotation, T=translation, focal_length=focal_length)

        ambient_lights = AmbientLights(device=DEVICE)
        rasterizer = MeshRasterizer(cameras=cameras, raster_settings=raster_settings)
        shader = SoftPhongShader(device=DEVICE, cameras=cameras, lights=ambient_lights)

        fragments = rasterizer(meshes)
        images = shader(fragments, meshes, lights=ambient_lights)
        bg_masks = torch.isclose(images[..., 3], torch.tensor(0.0, device=DEVICE)).float() * 255

        verts = mesh.verts_packed()
        faces = mesh.faces_packed()

        for j, image_tensor in enumerate(images):
            pil_image = to_pil_image(image_tensor[..., :3].cpu().permute(2, 0, 1))
            bg_mask = to_pil_image(bg_masks[j, ...].cpu().to(dtype=torch.uint8))
            bg_mask.save(object_masks_folder / f"image_{j}_bgMask.png")
            pil_image.save(object_masks_folder / f"image_{j}.png")

        for source_view in range(args.num_views):
            camera_center_src = cameras.get_camera_center()[source_view]

            visible_faces_source = fragments.pix_to_face[source_view, :, :, 0].unique()
            visible_faces = visible_faces_source[visible_faces_source >= 0]
            visible_faces = visible_faces - source_view * num_faces

            face_vertices = verts[faces[visible_faces]]

            invisible_face_mask = torch.ones(num_faces, device=DEVICE, dtype=torch.bool)
            invisible_face_mask[visible_faces] = False

            mask_texture = torch.ones_like(texture_atlas)
            mask_texture[:, invisible_face_mask, :, :, :] = 0
            meshes.textures = TexturesAtlas(atlas=mask_texture)

            views_list = [(source_view + offset) % args.num_views for offset in offsets]
            nvs_azim = torch.tensor(views_list) * (360 / args.num_views)
            nvs_rotation, nvs_translation = look_at_view_transform(
                dist=args.distance,
                elev=elev,
                azim=nvs_azim,
                device=DEVICE,
            )

            tmp_cameras = PerspectiveCameras(
                device=DEVICE,
                R=nvs_rotation,
                T=nvs_translation,
                focal_length=focal_length,
            )
            nvs_images = shader(rasterizer(meshes, cameras=tmp_cameras), meshes, cameras=tmp_cameras)

            for nvs_index, nvs_image in enumerate(nvs_images):
                target_view = views_list[nvs_index]

                if target_view != source_view:
                    camera_tgt = tmp_cameras[nvs_index]
                    camera_center_2d = camera_tgt.transform_points_screen(
                        camera_center_src[None], image_size=(args.resolution, args.resolution)
                    )
                    transformed_vertices = camera_tgt.transform_points_screen(
                        face_vertices.view(-1, 3), image_size=(args.resolution, args.resolution)
                    )
                    line_mask = draw_lines_from_single_ref_pytorch(
                        camera_center_2d[0, :2],
                        transformed_vertices[:, :2],
                        resolution=args.resolution,
                    )
                    line_mask_np = line_mask.cpu().numpy().astype(np.uint8)
                    line_mask_closed = torch.from_numpy(
                        cv.morphologyEx(line_mask_np, cv.MORPH_CLOSE, get_ellipse(3))
                    ).to(DEVICE)
                    save_boundary_image(
                        line_mask_closed,
                        bg_masks[target_view, ...],
                        object_boundary_folder / f"boundaryMask_{target_view}_from_{source_view}.png",
                    )

                grayscale_image = rgb_to_grayscale(nvs_image[..., :3].permute(2, 0, 1)).squeeze(0)
                grayscale_image = (grayscale_image * 255).clamp(0, 255).to(torch.uint8)
                bg_mask = bg_masks[target_view] > 0

                is_invisible = (~bg_mask) & (grayscale_image == 0)
                is_visible = (~bg_mask) & (grayscale_image != 0)

                to_pil_image(is_invisible.to(torch.uint8) * 255).save(
                    object_masks_folder / f"image_{target_view}_invisibleMask_from_{source_view}.png"
                )
                to_pil_image(is_visible.to(torch.uint8) * 255).save(
                    object_masks_folder / f"image_{target_view}_visibleMask_from_{source_view}.png"
                )

        print(f"finished object: {subfolder.name}")


if __name__ == "__main__":
    main()
