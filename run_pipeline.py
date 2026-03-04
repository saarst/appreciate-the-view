import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PIPELINE_DIR = ROOT / "pipeline"

STAGE_ORDER = [
    "download",
    "extract",
    "render",
    "create_masks",
    "process_masks",
    "mix_masks",
    "caption",
    "inpaint",
]


def load_dataset(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"dataset config not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_text_list(items: list, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(item + "\n")


def write_json(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_json(path: Path):
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def run_cmd(command):
    cmd_str = " ".join(str(part) for part in command)
    print(f"\n>>> {cmd_str}", flush=True)
    subprocess.run(command, check=True)


def selected_stages(value: str):
    if value == "all":
        return STAGE_ORDER
    selected = [s.strip() for s in value.split(",") if s.strip()]
    unknown = [s for s in selected if s not in STAGE_ORDER]
    if unknown:
        raise ValueError(f"unknown stages: {unknown}")
    return selected


def fmt_elapsed(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    return f"{seconds / 60:.1f}m"


def main():
    parser = argparse.ArgumentParser(description="Run triplet dataset pipeline from a dataset config")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to dataset config JSON")
    parser.add_argument("--stages", type=str, default="all", help="Comma-separated stages or 'all'")
    parser.add_argument("--blender", type=str, default="blender")
    parser.add_argument("--artifacts_dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    ds = load_dataset(args.dataset)
    dataset_name = ds.get("name", args.dataset.stem)
    objects = ds["objects"]

    render = ds.get("render", {})
    masks = ds.get("masks", {})
    inpaint = ds.get("inpaint", {})

    num_views = render.get("num_views", 16)

    # Auto-generate tasks from source_angles × angle_offsets × objects
    source_angles = inpaint.get("source_angles", [])
    angle_offsets = inpaint.get("angle_offsets", [])
    tasks = []
    for obj in objects:
        for src in source_angles:
            for off in angle_offsets:
                tasks.append({
                    "object": obj,
                    "source_angle": src,
                    "target_angle": (src + off) % num_views,
                })

    # Derived paths inside artifacts
    a = args.artifacts_dir
    models_list = a / ".models.txt"
    tasks_json = a / ".tasks.json"

    # Per-dataset output directory
    dataset_output = args.output_dir / dataset_name

    # Materialise temporary files from config
    write_text_list(objects, models_list)
    if tasks:
        write_json(tasks, tasks_json)
        print(f"generated {len(tasks)} tasks from {len(source_angles)} source angles × {len(angle_offsets)} offsets × {len(objects)} objects")

    # Copy dataset config to output for provenance
    dataset_output.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(args.dataset), str(dataset_output / "dataset.json"))

    # Checkpoint tracking
    checkpoint_path = dataset_output / ".checkpoint.json"
    checkpoint = load_json(checkpoint_path)
    completed_stages = set(checkpoint.get("completed_stages", []))

    stages = selected_stages(args.stages)
    pipeline_start = time.time()

    for stage in stages:
        if stage in completed_stages:
            print(f"\n[skip] {stage} (already completed)")
            continue

        stage_start = time.time()
        print(f"\n[stage] {stage} — starting", flush=True)

        if stage == "download":
            run_cmd([
                sys.executable,
                str(PIPELINE_DIR / "01_download_gso.py"),
                "--download_dir", str(a / "zips"),
                "--models_list", str(models_list),
            ])

        elif stage == "extract":
            run_cmd([
                sys.executable,
                str(PIPELINE_DIR / "02_extract_zips.py"),
                "--zips_dir", str(a / "zips"),
                "--objects_dir", str(a / "objects"),
            ])

        elif stage == "render":
            run_cmd([
                args.blender, "--background", "--python",
                str(PIPELINE_DIR / "03_render_images_blender.py"), "--",
                "--objects_dir", str(a / "objects"),
                "--images_dir", str(a / "images"),
                "--models_list", str(models_list),
                "--num_views", str(num_views),
                "--elevation_deg", str(render.get("elevation_deg", 30.0)),
                "--distance", str(render.get("distance", 1.85)),
                "--lens", str(render.get("lens", 35.0)),
                "--sensor_width", str(render.get("sensor_width", 32.0)),
                "--resolution", str(render.get("resolution", 576)),
            ])

        elif stage == "create_masks":
            run_cmd([
                sys.executable,
                str(PIPELINE_DIR / "04_create_masks.py"),
                "--objects_dir", str(a / "objects"),
                "--masks_dir", str(a / "masks"),
                "--boundary_masks_dir", str(a / "boundary_masks"),
                "--models_list", str(models_list),
                "--num_views", str(num_views),
                "--resolution", str(masks.get("resolution", 512)),
                "--distance", str(render.get("distance", 1.85)),
                "--elevation", str(render.get("elevation_deg", 30.0)),
                "--lens", str(render.get("lens", 35.0)),
                "--sensor_width", str(render.get("sensor_width", 32.0)),
            ])

        elif stage == "process_masks":
            run_cmd([
                sys.executable,
                str(PIPELINE_DIR / "05_process_masks.py"),
                "--masks_dir", str(a / "masks"),
                "--masks_processed_dir", str(a / "masks_processed"),
                "--models_list", str(models_list),
                "--num_views", str(num_views),
                "--stats_dir", str(a / "stats"),
                "--close_kernel", str(masks.get("close_kernel", 4)),
                "--open_kernel", str(masks.get("open_kernel", 10)),
            ])

        elif stage == "mix_masks":
            run_cmd([
                sys.executable,
                str(PIPELINE_DIR / "06_mix_masks.py"),
                "--masks_processed_dir", str(a / "masks_processed"),
                "--masks_dir", str(a / "masks"),
                "--boundary_masks_dir", str(a / "boundary_masks"),
                "--mixed_masks_dir", str(a / "mixed_masks"),
                "--models_list", str(models_list),
                "--num_views", str(num_views),
                "--dilation_kernel", str(masks.get("dilation_kernel", 20)),
            ])

        elif stage == "caption":
            run_cmd([
                sys.executable,
                str(PIPELINE_DIR / "07_caption.py"),
                "--images_dir", str(a / "images"),
                "--captions_json", str(a / "captions.json"),
                "--models_list", str(models_list),
            ])

        elif stage == "inpaint":
            if not tasks:
                print("warning: no tasks generated (check inpaint.source_angles / angle_offsets) — skipping inpaint")
                continue

            categories = inpaint.get("categories", ["negatives"])
            seeds = inpaint.get("seeds", [45])

            run_cmd([
                sys.executable,
                str(PIPELINE_DIR / "08_flux_inpaint.py"),
                "--tasks_json", str(tasks_json),
                "--images_dir", str(a / "images"),
                "--masks_dir", str(a / "masks"),
                "--mixed_masks_dir", str(a / "mixed_masks"),
                "--captions_json", str(a / "captions.json"),
                "--output_dir", str(dataset_output),
                "--seeds", ",".join(str(s) for s in seeds),
                "--categories", ",".join(categories),
                "--strength", str(inpaint.get("strength", 0.85)),
                "--num_inference_steps", str(inpaint.get("num_inference_steps", 8)),
                "--mask_percent_min", str(inpaint.get("mask_percent_min", 0.05)),
                "--guidance_scale", str(inpaint.get("guidance_scale", 3.5)),
                "--true_guidance_scale", str(inpaint.get("true_guidance_scale", 1.0)),
                "--negative_prompt", str(inpaint.get("negative_prompt", "")),
                "--size", str(inpaint.get("size", 768)),
            ])

        elapsed = time.time() - stage_start
        print(f"[done] {stage} ({fmt_elapsed(elapsed)})", flush=True)

        # Save checkpoint
        completed_stages.add(stage)
        write_json({"completed_stages": sorted(completed_stages)}, checkpoint_path)

    # Clean up temp files
    for tmp in [models_list, tasks_json]:
        if tmp.exists():
            tmp.unlink()

    total = time.time() - pipeline_start
    print(f"\ndone — dataset '{dataset_name}' pipeline finished ({fmt_elapsed(total)})")


if __name__ == "__main__":
    main()
