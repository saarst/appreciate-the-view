import argparse
import os
import zipfile
from pathlib import Path


DEFAULT_FILES = {
    "meshes/model.obj": "model.obj",
    "meshes/model.mtl": "model.mtl",
    "materials/textures/texture.png": "texture.png",
}


def cleanup_empty_dirs(root_dir: Path) -> None:
    for current_root, dirs, _ in os.walk(root_dir, topdown=False):
        for child in dirs:
            child_path = Path(current_root) / child
            if not any(child_path.iterdir()):
                child_path.rmdir()


def extract_single_zip(zip_path: Path, output_dir: Path, overwrite: bool) -> bool:
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            members = set(zip_ref.namelist())
            for source_name, target_name in DEFAULT_FILES.items():
                if source_name not in members:
                    continue
                target_path = output_dir / target_name
                if target_path.exists() and not overwrite:
                    continue
                extracted_path = Path(zip_ref.extract(source_name, output_dir))
                if target_path.exists() and overwrite:
                    target_path.unlink()
                os.replace(extracted_path, target_path)
    except Exception as exc:
        print(f"failed extracting {zip_path.name}: {exc}")
        return False

    cleanup_empty_dirs(output_dir)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract GSO zips into object folders")
    parser.add_argument("--zips_dir", type=Path, default=Path("artifacts/zips"), help="Directory containing .zip files")
    parser.add_argument("--objects_dir", type=Path, default=Path("artifacts/objects"), help="Output objects directory")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite already extracted files")
    args = parser.parse_args()

    if not args.zips_dir.exists():
        raise FileNotFoundError(f"zips directory not found: {args.zips_dir}")

    args.objects_dir.mkdir(parents=True, exist_ok=True)

    zip_files = sorted(args.zips_dir.glob("*.zip"))
    if not zip_files:
        print(f"no zip files found in {args.zips_dir}")
        return

    success = 0
    for zip_file in zip_files:
        output_dir = args.objects_dir / zip_file.stem
        ok = extract_single_zip(zip_file, output_dir, overwrite=args.overwrite)
        if ok:
            success += 1
            print(f"extracted: {zip_file.name}")

    print(f"done: extracted={success}/{len(zip_files)}")


if __name__ == "__main__":
    main()
