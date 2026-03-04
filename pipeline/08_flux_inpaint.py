import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from diffusers.utils import check_min_version, load_image
from PIL import Image
from tqdm import tqdm

from flux import FluxControlNetModel, FluxControlNetInpaintingPipeline, FluxTransformer2DModel


NEGATIVE_PROMPT_DEFAULT = (
    "Blurred details, low res, unrealistic textures, dark or cluttered backgrounds, "
    "dull colors, distorted shapes."
)


def _task_seed(base_seed: int, object_name: str, source_angle: int, target_angle: int) -> int:
    """Deterministic per-task seed so results don't depend on task ordering."""
    key = f"{base_seed}:{object_name}:{source_angle}:{target_angle}"
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def create_pipeline(dtype: torch.dtype):
    controlnet = FluxControlNetModel.from_pretrained(
        "alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Beta",
        torch_dtype=dtype,
    )
    transformer = FluxTransformer2DModel.from_pretrained(
        "black-forest-labs/FLUX.1-dev",
        subfolder="transformer",
        torch_dtype=dtype,
    )
    pipe = FluxControlNetInpaintingPipeline.from_pretrained(
        "black-forest-labs/FLUX.1-dev",
        controlnet=controlnet,
        transformer=transformer,
        torch_dtype=dtype,
    ).to("cuda")

    pipe.transformer.to(dtype)
    pipe.controlnet.to(dtype)
    pipe.load_lora_weights("alimama-creative/FLUX.1-Turbo-Alpha")
    pipe.fuse_lora()
    return pipe


def category_to_mask_token(category: str) -> str:
    if category == "positives":
        return "InvisibleMask"
    if category == "negatives":
        return "VisibleMask"
    raise ValueError(f"unsupported category: {category}")


def main():
    parser = argparse.ArgumentParser(description="Inpaint triplet tasks with FLUX ControlNet")
    parser.add_argument("--tasks_json", type=Path, required=True)
    parser.add_argument("--images_dir", type=Path, default=Path("artifacts/images"))
    parser.add_argument("--masks_dir", type=Path, default=Path("artifacts/masks"))
    parser.add_argument("--mixed_masks_dir", type=Path, default=Path("artifacts/mixed_masks"))
    parser.add_argument("--captions_json", type=Path, default=Path("artifacts/captions.json"))
    parser.add_argument("--output_dir", type=Path, default=Path("outputs"))
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--seeds", type=str, default="45", help="Comma-separated seeds")
    parser.add_argument("--categories", type=str, default="negatives", help="Comma-separated: positives,negatives")
    parser.add_argument("--strength", type=float, default=0.85)
    parser.add_argument("--negative_prompt", type=str, default=NEGATIVE_PROMPT_DEFAULT)
    parser.add_argument("--num_inference_steps", type=int, default=8)
    parser.add_argument("--guidance_scale", type=float, default=3.5)
    parser.add_argument("--true_guidance_scale", type=float, default=1.0)
    parser.add_argument("--mask_percent_min", type=float, default=0.05)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    check_min_version("0.30.2")

    # Use built-in default if empty string passed
    if not args.negative_prompt:
        args.negative_prompt = NEGATIVE_PROMPT_DEFAULT

    seeds = [int(s.strip()) for s in args.seeds.split(",")]
    categories = [c.strip() for c in args.categories.split(",")]

    size = (args.size, args.size)
    white_bg = Image.new("RGBA", size, (255, 255, 255, 255))

    captions = load_json(args.captions_json) if args.captions_json.exists() else {}
    tasks = load_json(args.tasks_json)

    dtype = torch.bfloat16
    pipeline = create_pipeline(dtype)

    for category in categories:
        for seed in seeds:
            cat_dir = args.output_dir / category
            log_path = cat_dir / "generation_log.json"
            category_mask_token = category_to_mask_token(category)

            log_data = {}
            if log_path.exists():
                log_data = load_json(log_path)

            cat_dir.mkdir(parents=True, exist_ok=True)

            for task in tqdm(tasks, desc=f"{category}/seed={seed}"):
                object_name = task["object"]
                source_angle = int(task["source_angle"])
                target_angle = int(task["target_angle"])

                target_path = args.images_dir / object_name / f"image_{target_angle}.png"
                mask_path = (
                    args.mixed_masks_dir
                    / object_name
                    / f"mixed{category_mask_token}_{target_angle}_from_{source_angle}.png"
                )
                bg_mask_path = args.masks_dir / object_name / f"image_{target_angle}_bgMask.png"

                if not target_path.exists() or not mask_path.exists() or not bg_mask_path.exists():
                    print(f"skipping task missing files: {object_name} {source_angle}->{target_angle}")
                    continue

                object_output_dir = cat_dir / object_name
                object_output_dir.mkdir(parents=True, exist_ok=True)

                generated_image_path = object_output_dir / f"image_{target_angle}_{category}_from_{source_angle}_seed_{seed}.png"
                if generated_image_path.exists() and not args.overwrite:
                    continue

                image = Image.open(str(target_path)).convert("RGBA").resize(size, Image.Resampling.LANCZOS)
                image = Image.alpha_composite(white_bg, image).convert("RGB")

                raw_mask_image = load_image(str(mask_path)).convert("L")
                bg_mask = np.array(load_image(str(bg_mask_path)).convert("L"))
                object_mask_area = float(np.mean(np.bitwise_not(bg_mask)) / 255.0)
                mask_area = float(np.mean(np.array(raw_mask_image)) / 255.0)
                mask_percent = mask_area / max(object_mask_area, 1e-6)

                if mask_percent < args.mask_percent_min:
                    print(f"skipping task due to small mask: {object_name} {source_angle}->{target_angle} ({mask_percent:.4f})")
                    continue

                mask_image = raw_mask_image.resize(size, Image.Resampling.NEAREST)

                prompt = captions.get(object_name, "")
                task_seed = _task_seed(seed, object_name, source_angle, target_angle)
                generator = torch.Generator("cuda").manual_seed(task_seed)
                with torch.no_grad():
                    result = pipeline(
                        prompt=prompt,
                        height=size[1],
                        width=size[0],
                        negative_prompt=args.negative_prompt,
                        control_image=image,
                        control_mask=mask_image,
                        num_inference_steps=args.num_inference_steps,
                        generator=generator,
                        controlnet_conditioning_scale=args.strength,
                        guidance_scale=args.guidance_scale,
                        true_guidance_scale=args.true_guidance_scale,
                        num_images_per_prompt=1,
                    ).images[0]

                result.save(generated_image_path)

                log_data.setdefault(object_name, {}).setdefault(category, {}).setdefault(str(target_angle), {})[str(source_angle)] = {
                    "output_image": str(generated_image_path),
                    "mask_percent": mask_percent,
                    "seed": seed,
                    "task_seed": task_seed,
                    "category": category,
                    "strength": args.strength,
                    "prompt": prompt,
                }

                save_json(log_path, log_data)


if __name__ == "__main__":
    main()
