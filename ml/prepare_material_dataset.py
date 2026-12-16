
"""
LoomSight Lab — Material Dataset Preparation

Preserves the official Roboflow train/valid/test split.
Keeps the original seven fabric-category labels unchanged.
Checks image integrity and exact duplicate files across splits.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SOURCE_SPLITS = {
    "train": "train",
    "valid": "val",
    "test": "test_standard",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            image = image.convert("RGB")
            width, height = image.size

        if width < 32 or height < 32:
            raise ValueError(f"Image is too small: {width}x{height}")

        return width, height

    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unreadable image: {exc}") from exc


def prepare_material_dataset(
    dataset_root: Path,
    output_manifest: Path,
) -> dict:
    if not dataset_root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {dataset_root}"
        )

    class_sets = {}
    for source_split in SOURCE_SPLITS:
        split_dir = dataset_root / source_split

        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Required split folder is missing: {split_dir}"
            )

        class_sets[source_split] = {
            folder.name
            for folder in split_dir.iterdir()
            if folder.is_dir()
        }

    reference_classes = class_sets["train"]

    if len(reference_classes) < 2:
        raise ValueError(
            "At least two material-category folders are required."
        )

    for split_name, found_classes in class_sets.items():
        if found_classes != reference_classes:
            raise ValueError(
                f"Class-folder mismatch in '{split_name}'.\n"
                f"Expected: {sorted(reference_classes)}\n"
                f"Found: {sorted(found_classes)}"
            )

    classes = sorted(reference_classes, key=str.casefold)
    class_to_idx = {name: index for index, name in enumerate(classes)}

    splits = {
        "train": [],
        "val": [],
        "test_standard": [],
        "test_varying": [],
    }

    split_counts = {}
    corrupted = []
    duplicate_count = 0
    seen_hashes = {}

    for source_split, output_split in SOURCE_SPLITS.items():
        split_dir = dataset_root / source_split
        records = []

        for class_name in classes:
            class_dir = split_dir / class_name
            image_paths = sorted(
                path
                for path in class_dir.rglob("*")
                if path.is_file()
                and path.suffix.lower() in VALID_EXTENSIONS
            )

            for image_path in image_paths:
                try:
                    width, height = inspect_image(image_path)
                    digest = sha256_file(image_path)
                except (ValueError, OSError) as exc:
                    corrupted.append(str(image_path))
                    print(f"[SKIP] {image_path}: {exc}")
                    continue

                previous_split = seen_hashes.get(digest)

                if previous_split is not None:
                    if previous_split != output_split:
                        raise ValueError(
                            "Exact duplicate image found across official "
                            "dataset splits. Stop to prevent data leakage:\n"
                            f"Previously found in: {previous_split}\n"
                            f"Found again in: {output_split}\n"
                            f"Duplicate: {image_path}"
                        )

                    duplicate_count += 1
                    continue

                seen_hashes[digest] = output_split

                records.append({
                    "path": str(image_path.resolve()),
                    "class_name": class_name,
                    "label": class_to_idx[class_name],
                    "source_group": (
                        f"{source_split}::{class_name}::{image_path.stem}"
                    ),
                    "width": width,
                    "height": height,
                    "sha256": digest,
                })

        if not records:
            raise ValueError(
                f"No valid images found in the '{source_split}' split."
            )

        splits[output_split] = records
        split_counts[output_split] = dict(
            Counter(record["class_name"] for record in records)
        )

    manifest = {
        "dataset_name": "TextileClass-7 Fabric Classification",
        "dataset_path": str(dataset_root.resolve()),
        "source": (
            "https://universe.roboflow.com/"
            "fabric-classification-01qgr/fabric-classification-uimqb"
        ),
        "license": "CC BY 4.0",
        "classes": classes,
        "class_to_idx": class_to_idx,
        "split_policy": (
            "Preserved original Roboflow train/valid/test folders; "
            "no random re-splitting."
        ),
        "total_valid_images": sum(len(items) for items in splits.values()),
        "corrupted_removed": len(corrupted),
        "exact_duplicates_removed_within_split": duplicate_count,
        "cross_split_exact_duplicate_check_passed": True,
        "class_distribution": split_counts,
        "splits": splits,
    }

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    with output_manifest.open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)

    print("\n[MATERIAL DATASET AUDIT]")
    print(f"Classes ({len(classes)}): {classes}")
    print(f"Valid images: {manifest['total_valid_images']}")
    print(f"Corrupted images skipped: {len(corrupted)}")
    print(f"Within-split exact duplicates skipped: {duplicate_count}")
    print("Cross-split exact duplicate check: PASSED")

    for split_name, count in split_counts.items():
        total = sum(count.values())
        print(f"\n{split_name}: {total} images")
        for class_name, amount in count.items():
            print(f"  {class_name}: {amount}")

    print(f"\nManifest saved: {output_manifest}")
    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Prepare the official fabric material dataset splits."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("datasets/material_raw/extracted"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("datasets/material_manifest.json"),
    )
    args = parser.parse_args()

    prepare_material_dataset(args.dataset, args.output)


if __name__ == "__main__":
    main()
