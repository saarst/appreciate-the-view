import argparse
import json
from pathlib import Path
from typing import Optional, Set

import requests


BASE_URL = "https://fuel.ignitionrobotics.org"
DEFAULT_COLLECTION = "Google%20Scanned%20Objects"
DEFAULT_OWNER = "GoogleResearch"


def load_allowlist(models_list: Optional[Path]) -> Optional[Set[str]]:
    if models_list is None:
        return None
    if not models_list.exists():
        raise FileNotFoundError(f"models list not found: {models_list}")
    with open(models_list, "r", encoding="utf-8") as file:
        return {line.strip() for line in file if line.strip()}


def iter_collection_models(collection_name: str):
    next_url = f"/1.0/models?per_page=100&q=collections:{collection_name}"
    session = requests.Session()

    while next_url:
        response = session.get(BASE_URL + next_url, timeout=60)
        response.raise_for_status()
        models = json.loads(response.text)

        yield models

        next_url = ""
        link_header = response.headers.get("Link", "")
        if link_header:
            links = link_header.split(",")
            for link in links:
                parts = link.split(";")
                if len(parts) > 1 and "next" in parts[1]:
                    next_url = parts[0].replace("<", "").replace(">", "")
                    break


def download_model_zip(owner_name: str, model_name: str, output_path: Path) -> None:
    download_url = f"{BASE_URL}/1.0/{owner_name}/models/{model_name}.zip"
    with requests.get(download_url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(output_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download GSO model zips from Ignition Fuel")
    parser.add_argument("--download_dir", type=Path, default=Path("artifacts/zips"), help="Output directory for zip files")
    parser.add_argument("--models_list", type=Path, default=None, help="Optional newline-separated allowlist of model names")
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION, help="Collection query string")
    parser.add_argument("--owner", type=str, default=DEFAULT_OWNER, help="Owner name in Fuel API")
    parser.add_argument("--overwrite", action="store_true", help="Redownload files even if zip already exists")
    args = parser.parse_args()

    args.download_dir.mkdir(parents=True, exist_ok=True)
    allowlist = load_allowlist(args.models_list)
    if allowlist is not None and len(allowlist) == 0:
        print("warning: models list is empty — no models will be downloaded")
        return

    downloaded_count = 0
    skipped_count = 0

    # Fast path: download directly by name when allowlist is provided
    if allowlist is not None:
        for model_name in sorted(allowlist):
            zip_path = args.download_dir / f"{model_name}.zip"
            if zip_path.exists() and not args.overwrite:
                print(f"already exists, skipping: {zip_path.name}")
                continue
            print(f"downloading: {model_name}")
            download_model_zip(args.owner, model_name, zip_path)
            downloaded_count += 1
        print(f"done: downloaded={downloaded_count}/{len(allowlist)}")
        return

    # Slow path: paginate entire collection (no allowlist)
    for models_page in iter_collection_models(args.collection):
        for model in models_page:
            model_name = model["name"]

            zip_path = args.download_dir / f"{model_name}.zip"
            if zip_path.exists() and not args.overwrite:
                print(f"already exists, skipping: {zip_path.name}")
                continue

            print(f"downloading: {model_name}")
            download_model_zip(args.owner, model_name, zip_path)
            downloaded_count += 1

    print(f"done: downloaded={downloaded_count}")


if __name__ == "__main__":
    main()
