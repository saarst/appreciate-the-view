import argparse
from collections import defaultdict
from pathlib import Path

import cv2 as cv
import numpy as np


def load_allowed_models(models_list: Path):
    if not models_list.exists():
        raise FileNotFoundError(f"models list not found: {models_list}")
    with open(models_list, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def get_ellipse(k: int):
    return cv.getStructuringElement(cv.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1), (k, k))


def main():
    parser = argparse.ArgumentParser(description="Mix processed masks with epipolar boundary masks")
    parser.add_argument("--masks_processed_dir", type=Path, default=Path("artifacts/masks_processed"))
    parser.add_argument("--masks_dir", type=Path, default=Path("artifacts/masks"))
    parser.add_argument("--boundary_masks_dir", type=Path, default=Path("artifacts/boundary_masks"))
    parser.add_argument("--mixed_masks_dir", type=Path, default=Path("artifacts/mixed_masks"))
    parser.add_argument("--models_list", type=Path, default=Path("lists/models.txt"))
    parser.add_argument("--num_views", type=int, default=16)
    parser.add_argument("--dilation_kernel", type=int, default=20)
    args = parser.parse_args()

    args.mixed_masks_dir.mkdir(parents=True, exist_ok=True)
    allowed_models = load_allowed_models(args.models_list)

    visible_mask_areas = defaultdict(list)
    invisible_mask_areas = defaultdict(list)

    kernel = get_ellipse(args.dilation_kernel)

    for subfolder in sorted(args.masks_processed_dir.iterdir()):
        if not subfolder.is_dir() or subfolder.name not in allowed_models:
            continue

        object_processed_folder = args.masks_processed_dir / subfolder.name
        object_boundary_folder = args.boundary_masks_dir / subfolder.name
        object_masks_folder = args.masks_dir / subfolder.name

        object_mixed_folder = args.mixed_masks_dir / subfolder.name
        object_mixed_folder.mkdir(parents=True, exist_ok=True)

        for target_view in range(args.num_views):
            bg_mask_path = object_masks_folder / f"image_{target_view}_bgMask.png"
            bg_mask = cv.imread(str(bg_mask_path), cv.IMREAD_GRAYSCALE)
            if bg_mask is None:
                raise FileNotFoundError(f"mask file not found or unreadable: {bg_mask_path}")
            object_mask = cv.bitwise_not(bg_mask)
            dilated_object_mask = cv.dilate(object_mask, kernel)

            for source_view in range(args.num_views):
                if source_view == target_view:
                    continue

                offset = (target_view - source_view) % args.num_views

                processed_invisible_path = object_processed_folder / f"image_{target_view}_invisibleMask_from_{source_view}_p.png"
                processed_visible_path = object_processed_folder / f"image_{target_view}_visibleMask_from_{source_view}_p.png"
                boundary_path = object_boundary_folder / f"boundaryMask_{target_view}_from_{source_view}.png"

                processed_invisible = cv.imread(str(processed_invisible_path), cv.IMREAD_GRAYSCALE)
                if processed_invisible is None:
                    raise FileNotFoundError(f"mask file not found or unreadable: {processed_invisible_path}")
                processed_visible = cv.imread(str(processed_visible_path), cv.IMREAD_GRAYSCALE)
                if processed_visible is None:
                    raise FileNotFoundError(f"mask file not found or unreadable: {processed_visible_path}")
                boundary_mask = cv.imread(str(boundary_path), cv.IMREAD_GRAYSCALE)
                if boundary_mask is None:
                    raise FileNotFoundError(f"mask file not found or unreadable: {boundary_path}")

                invisible_area = float(np.mean(processed_invisible) / 255.0)
                visible_area = float(np.mean(processed_visible) / 255.0)
                invisible_mask_areas[offset].append(invisible_area)
                visible_mask_areas[offset].append(visible_area)

                restricted_dilated = cv.bitwise_and(dilated_object_mask, boundary_mask)
                final_invisible = cv.bitwise_or(processed_invisible, restricted_dilated)
                final_visible = cv.bitwise_or(processed_visible, restricted_dilated)

                cv.imwrite(
                    str(object_mixed_folder / f"mixedInvisibleMask_{target_view}_from_{source_view}.png"),
                    final_invisible,
                )
                cv.imwrite(
                    str(object_mixed_folder / f"mixedVisibleMask_{target_view}_from_{source_view}.png"),
                    final_visible,
                )

        print(f"finished mixing: {subfolder.name}")

    print("mean mask areas by azimuth")
    for azimuth in range(args.num_views):
        mean_invisible = np.mean(invisible_mask_areas[azimuth]) if invisible_mask_areas[azimuth] else 0
        mean_visible = np.mean(visible_mask_areas[azimuth]) if visible_mask_areas[azimuth] else 0
        print(f"azimuth {azimuth}: invisible={mean_invisible:.4f}, visible={mean_visible:.4f}")


if __name__ == "__main__":
    main()
