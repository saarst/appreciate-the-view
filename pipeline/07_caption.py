import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor


class BLIPCaptioner:
    def __init__(self, model_name: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = BlipProcessor.from_pretrained(model_name)
        self.model = BlipForConditionalGeneration.from_pretrained(model_name, use_safetensors=True).to(self.device)

    def generate_caption(self, image_path: Path) -> str:
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(**inputs)
        return self.processor.batch_decode(output, skip_special_tokens=True)[0]


def load_allowed_models(models_list: Path | None):
    if models_list is None:
        return None
    if not models_list.exists():
        raise FileNotFoundError(f"models list not found: {models_list}")
    with open(models_list, "r", encoding="utf-8") as file:
        return {line.strip() for line in file if line.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate BLIP captions for rendered object views")
    parser.add_argument("--images_dir", type=Path, default=Path("artifacts/images"))
    parser.add_argument("--captions_json", type=Path, default=Path("artifacts/captions.json"))
    parser.add_argument("--models_list", type=Path, default=Path("lists/models.txt"))
    parser.add_argument("--model_name", type=str, default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    allowed_models = load_allowed_models(args.models_list)
    captions = {}
    if args.captions_json.exists() and not args.overwrite:
        with open(args.captions_json, "r", encoding="utf-8") as file:
            captions = json.load(file)

    # Check if all needed captions already exist
    subfolders = sorted([folder for folder in args.images_dir.iterdir() if folder.is_dir()])
    needed = [
        sf for sf in subfolders
        if (allowed_models is None or sf.name in allowed_models)
        and (sf.name not in captions or args.overwrite)
    ]
    if not needed:
        print(f"all captions already exist, skipping model load")
        return

    captioner = BLIPCaptioner(model_name=args.model_name)

    for subfolder in needed:

        image_path = subfolder / "image_0.png"
        if not image_path.exists():
            print(f"skipping {subfolder.name}: image_0.png not found")
            continue

        caption = captioner.generate_caption(image_path)
        captions[subfolder.name] = caption
        print(f"captioned {subfolder.name}: {caption}")

    args.captions_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.captions_json, "w", encoding="utf-8") as file:
        json.dump(captions, file, indent=4)

    print(f"captions saved: {args.captions_json}")


if __name__ == "__main__":
    main()
