import argparse
import pickle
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


def process_mask(invisible_mask, visible_mask, bg_mask, close_kernel: int = 4, open_kernel: int = 10):
    if invisible_mask is None or visible_mask is None or bg_mask is None:
        raise FileNotFoundError("one or more mask files are missing")

    object_mask = cv.bitwise_not(bg_mask)
    orig_visible_mask = cv.bitwise_not(cv.bitwise_or(bg_mask, invisible_mask))

    object_mask_area = float(np.mean(object_mask / 255.0))
    if object_mask_area < 1e-8:
        return invisible_mask, visible_mask, 0.0, 0.0, 0.0, 0.0

    orig_invisible_percent = float(np.mean(invisible_mask / 255.0)) / object_mask_area
    orig_visible_percent = float(np.mean(orig_visible_mask / 255.0)) / object_mask_area

    visible_mask = cv.morphologyEx(visible_mask, cv.MORPH_CLOSE, get_ellipse(close_kernel))
    visible_mask = cv.bitwise_and(visible_mask, cv.bitwise_not(invisible_mask))
    visible_mask = cv.morphologyEx(visible_mask, cv.MORPH_OPEN, get_ellipse(open_kernel))

    invisible_mask = cv.morphologyEx(invisible_mask, cv.MORPH_CLOSE, get_ellipse(close_kernel))
    invisible_mask = cv.bitwise_and(invisible_mask, cv.bitwise_not(orig_visible_mask))
    invisible_mask = cv.morphologyEx(invisible_mask, cv.MORPH_OPEN, get_ellipse(open_kernel))

    intersection = cv.bitwise_and(invisible_mask, cv.bitwise_not(orig_visible_mask))
    if not np.array_equal(invisible_mask, intersection):
        raise RuntimeError("invalid processed mask overlap")

    invisible_percent = float(np.mean(invisible_mask / 255.0)) / object_mask_area
    visible_percent = float(np.mean(visible_mask / 255.0)) / object_mask_area

    return (
        invisible_mask,
        visible_mask,
        invisible_percent,
        visible_percent,
        orig_invisible_percent,
        orig_visible_percent,
    )


def main():
    parser = argparse.ArgumentParser(description="Process raw visible/invisible masks")
    parser.add_argument("--masks_dir", type=Path, default=Path("artifacts/masks"))
    parser.add_argument("--masks_processed_dir", type=Path, default=Path("artifacts/masks_processed"))
    parser.add_argument("--models_list", type=Path, default=Path("lists/models.txt"))
    parser.add_argument("--num_views", type=int, default=16)
    parser.add_argument("--stats_dir", type=Path, default=Path("artifacts/stats"))
    parser.add_argument("--close_kernel", type=int, default=4, help="Morphological close kernel radius")
    parser.add_argument("--open_kernel", type=int, default=10, help="Morphological open kernel radius")
    args = parser.parse_args()

    args.masks_processed_dir.mkdir(parents=True, exist_ok=True)
    args.stats_dir.mkdir(parents=True, exist_ok=True)

    allowed_models = load_allowed_models(args.models_list)
    offsets = list(range(args.num_views))

    invisible_areas_by_offset = {offset: [] for offset in offsets}
    visible_areas_by_offset = {offset: [] for offset in offsets}
    orig_invisible_areas_by_offset = {offset: [] for offset in offsets}
    orig_visible_areas_by_offset = {offset: [] for offset in offsets}

    for subfolder in sorted(args.masks_dir.iterdir()):
        if not subfolder.is_dir() or subfolder.name not in allowed_models:
            continue

        object_masks_folder = args.masks_dir / subfolder.name
        object_processed_folder = args.masks_processed_dir / subfolder.name
        object_processed_folder.mkdir(parents=True, exist_ok=True)

        for target_view in range(args.num_views):
            bg_mask_path = object_masks_folder / f"image_{target_view}_bgMask.png"
            bg_mask = cv.imread(str(bg_mask_path), cv.IMREAD_GRAYSCALE)
            if bg_mask is None:
                raise FileNotFoundError(f"mask file not found or unreadable: {bg_mask_path}")

            for offset in offsets:
                source_view = (target_view + offset) % args.num_views

                invisible_path = object_masks_folder / f"image_{target_view}_invisibleMask_from_{source_view}.png"
                visible_path = object_masks_folder / f"image_{target_view}_visibleMask_from_{source_view}.png"

                invisible_mask = cv.imread(str(invisible_path), cv.IMREAD_GRAYSCALE)
                if invisible_mask is None:
                    raise FileNotFoundError(f"mask file not found or unreadable: {invisible_path}")
                visible_mask = cv.imread(str(visible_path), cv.IMREAD_GRAYSCALE)
                if visible_mask is None:
                    raise FileNotFoundError(f"mask file not found or unreadable: {visible_path}")

                (
                    processed_invisible,
                    processed_visible,
                    invisible_area,
                    visible_area,
                    orig_invisible_area,
                    orig_visible_area,
                ) = process_mask(invisible_mask, visible_mask, bg_mask, args.close_kernel, args.open_kernel)

                invisible_areas_by_offset[offset].append(invisible_area)
                visible_areas_by_offset[offset].append(visible_area)
                orig_invisible_areas_by_offset[offset].append(orig_invisible_area)
                orig_visible_areas_by_offset[offset].append(orig_visible_area)

                cv.imwrite(
                    str(object_processed_folder / f"image_{target_view}_invisibleMask_from_{source_view}_p.png"),
                    processed_invisible,
                )
                cv.imwrite(
                    str(object_processed_folder / f"image_{target_view}_visibleMask_from_{source_view}_p.png"),
                    processed_visible,
                )

        print(f"finished processing: {subfolder.name}")

    stats = {
        "inv_dict.pkl": invisible_areas_by_offset,
        "v_dict.pkl": visible_areas_by_offset,
        "orig_inv_dict.pkl": orig_invisible_areas_by_offset,
        "orig_v_dict.pkl": orig_visible_areas_by_offset,
    }

    for filename, data in stats.items():
        with open(args.stats_dir / filename, "wb") as file:
            pickle.dump(data, file)

    print("saved mask stats")


if __name__ == "__main__":
    main()
