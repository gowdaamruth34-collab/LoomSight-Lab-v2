import argparse
import hashlib
import json
import shutil
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SOURCE = Path(
    r"C:\Users\Admin\Downloads\BDFD9 An annotated image dataset of nine fabric de\BDFD9_v3"
)

DEST_ROOT = PROJECT_ROOT / "datasets" / "localization"

SPLITS = {
    "train": "train",
    "valid": "val",
    "test": "test",
}

OIL_CLASS_ID = 4
DEST_CLASS_ID = 2

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def find_yaml(source):
    candidates = list(source.rglob("data.yaml"))

    for candidate in candidates:
        try:
            data = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            names = data.get("names", {})

            if isinstance(names, list):
                oil_name = names[4] if len(names) > 4 else None
            else:
                oil_name = names.get(4, names.get("4"))

            if oil_name and str(oil_name).strip().lower() == "oil spot":
                return candidate, data

        except Exception:
            continue

    raise FileNotFoundError(
        "Could not find BDFD9 data.yaml containing class 4 = Oil Spot."
    )


def verify_destination():
    yaml_path = DEST_ROOT / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(
            f"LoomSight data.yaml not found: {yaml_path}"
        )

    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))

    names = data.get("names", [])

    if isinstance(names, dict):
        names = [
            names.get(i, names.get(str(i)))
            for i in range(3)
        ]

    expected = ["broken_end", "hole", "oil_spot"]

    if data.get("nc") != 3 or names != expected:
        raise ValueError(
            f"Unexpected LoomSight classes. Expected {expected}, "
            f"found nc={data.get('nc')}, names={names}"
        )


def parse_oil_labels(label_path):
    boxes = []

    if not label_path.exists():
        return boxes

    for line_number, line in enumerate(
        label_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        parts = line.strip().split()

        if not parts:
            continue

        if len(parts) != 5:
            raise ValueError(
                f"{label_path}, line {line_number}: "
                "Not a standard YOLO detection box. "
                "Only labels/ is supported; do not use labels_seg/."
            )

        try:
            class_id = int(parts[0])
            coords = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise ValueError(
                f"Invalid annotation in {label_path}, line {line_number}"
            ) from exc

        if class_id != OIL_CLASS_ID:
            continue

        x, y, width, height = coords

        if not all(0 <= value <= 1 for value in coords):
            raise ValueError(
                f"Oil Spot coordinates outside 0-1: {label_path}"
            )

        if width <= 0 or height <= 0:
            raise ValueError(
                f"Invalid Oil Spot box dimensions: {label_path}"
            )

        if x - width / 2 < -0.00001 or x + width / 2 > 1.00001:
            raise ValueError(f"Oil Spot box exceeds image width: {label_path}")

        if y - height / 2 < -0.00001 or y + height / 2 > 1.00001:
            raise ValueError(f"Oil Spot box exceeds image height: {label_path}")

        boxes.append(
            "2 " + " ".join(f"{value:.8f}" for value in coords)
        )

    return boxes


def find_label(image_path, images_dir, labels_dir):
    relative = image_path.relative_to(images_dir)
    exact = (labels_dir / relative).with_suffix(".txt")

    if exact.exists():
        return exact

    matches = list(labels_dir.rglob(image_path.stem + ".txt"))

    if len(matches) == 1:
        return matches[0]

    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous label match for image: {image_path}"
        )

    return exact


def collect_records(source):
    records = []
    report = {}

    for source_split, destination_split in SPLITS.items():
        split_root = source / source_split
        images_dir = split_root / "images"
        labels_dir = split_root / "labels"

        if not images_dir.is_dir() or not labels_dir.is_dir():
            raise FileNotFoundError(
                f"Missing images/ or labels/ in {split_root}"
            )

        images = sorted(
            path for path in images_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )

        split_records = []
        no_oil = 0
        box_count = 0

        for image_path in images:
            label_path = find_label(image_path, images_dir, labels_dir)
            boxes = parse_oil_labels(label_path)

            if not boxes:
                no_oil += 1
                continue

            split_records.append({
                "source_split": source_split,
                "destination_split": destination_split,
                "image": image_path,
                "label": label_path,
                "boxes": boxes,
                "hash": sha256(image_path),
            })

            box_count += len(boxes)

        records.extend(split_records)

        report[source_split] = {
            "images_with_oil": len(split_records),
            "oil_boxes": box_count,
            "images_without_oil": no_oil,
        }

    return records, report


def existing_hashes():
    hashes = set()

    for split in ("train", "val", "test"):
        image_dir = DEST_ROOT / "images" / split

        if not image_dir.exists():
            continue

        for path in image_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                hashes.add(sha256(path))

    return hashes


def unique_destination(image_path, split, used_names):
    base = f"bdfd9_oil_{split}_{image_path.stem}"
    extension = image_path.suffix.lower()

    candidate = base
    counter = 1

    while candidate.lower() in used_names:
        counter += 1
        candidate = f"{base}_{counter}"

    used_names.add(candidate.lower())

    return candidate + extension, candidate + ".txt"


def main():
    parser = argparse.ArgumentParser(
        description="Import BDFD9 Oil Spot detection boxes into LoomSight."
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="BDFD9_v3 source directory",
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Actually copy images and annotations. Default is dry-run.",
    )

    args = parser.parse_args()

    source = args.source.resolve()

    if not source.is_dir():
        raise FileNotFoundError(f"BDFD9 folder not found: {source}")

    verify_destination()

    yaml_path, source_yaml = find_yaml(source)

    print("\nBDFD9 source:", source)
    print("BDFD9 YAML:", yaml_path)
    print("Source class 4:", source_yaml["names"][4]
          if isinstance(source_yaml["names"], list)
          else source_yaml["names"].get(4, source_yaml["names"].get("4")))
    print("Reading annotations ONLY from labels/ (not labels_seg/).")

    records, report = collect_records(source)

    print("\n========== OIL SPOT IMPORT AUDIT ==========")

    total_images = 0
    total_boxes = 0

    for split, stats in report.items():
        print(f"\n{split}:")
        print("  Images with Oil Spot:", stats["images_with_oil"])
        print("  Oil Spot boxes:", stats["oil_boxes"])
        print("  Images without Oil Spot:", stats["images_without_oil"])

        total_images += stats["images_with_oil"]
        total_boxes += stats["oil_boxes"]

    print("\nTOTAL Oil Spot images:", total_images)
    print("TOTAL Oil Spot boxes:", total_boxes)

    train_count = report["train"]["images_with_oil"]
    val_count = report["valid"]["images_with_oil"]

    if train_count == 0 or val_count == 0:
        raise RuntimeError(
            "\nImport stopped: Oil Spot annotations must exist in "
            "both train and valid before training."
        )

    if not args.apply:
        print("\nDRY RUN ONLY. No files were copied or changed.")
        print("If these counts look correct, run:")
        print("python ml/import_bdfd9_oil.py --apply")
        return

    used_hashes = existing_hashes()
    used_names = set()
    imported = {
        "train": {"images": 0, "boxes": 0},
        "val": {"images": 0, "boxes": 0},
        "test": {"images": 0, "boxes": 0},
    }

    for record in records:
        split = record["destination_split"]

        if record["hash"] in used_hashes:
            print("Skipping duplicate image:", record["image"].name)
            continue

        image_dir = DEST_ROOT / "images" / split
        label_dir = DEST_ROOT / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        image_name, label_name = unique_destination(
            record["image"], split, used_names
        )

        destination_image = image_dir / image_name
        destination_label = label_dir / label_name

        shutil.copy2(record["image"], destination_image)

        destination_label.write_text(
            "\n".join(record["boxes"]) + "\n",
            encoding="utf-8",
        )

        used_hashes.add(record["hash"])

        imported[split]["images"] += 1
        imported[split]["boxes"] += len(record["boxes"])

    report_path = DEST_ROOT / "bdfd9_oil_import_report.json"

    report_data = {
        "source": str(source),
        "source_yaml": str(yaml_path),
        "source_annotation_folder": "labels",
        "source_oil_class_id": 4,
        "destination_oil_class_id": 2,
        "imported": imported,
        "source_audit": report,
    }

    report_path.write_text(
        json.dumps(report_data, indent=2),
        encoding="utf-8",
    )

    print("\n========== IMPORT COMPLETE ==========")

    for split, stats in imported.items():
        print(
            f"{split}: {stats['images']} images, "
            f"{stats['boxes']} Oil Spot boxes"
        )

    print("\nReport:", report_path)
    print("Original BDFD9 files were not modified.")
    print("Existing LoomSight files were not overwritten.")

    if imported["train"]["images"] == 0 or imported["val"]["images"] == 0:
        print("\nWARNING: Check class coverage before training.")


if __name__ == "__main__":
    main()