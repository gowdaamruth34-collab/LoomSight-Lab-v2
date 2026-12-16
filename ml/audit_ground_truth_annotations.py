"""Create a read-only visual audit of the LoomSight YOLO annotations."""

import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from PIL import Image, ImageDraw, ImageFont


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "datasets" / "localization"
SOURCE_GROUPS_PATH = PROJECT_ROOT / "datasets" / "source_groups.json"
BDFD9_REPORT_PATH = (
    PROJECT_ROOT / "datasets" / "localization" / "bdfd9_oil_import_report.json"
)
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "reports"
    / "annotation_audit"
    / "ground_truth_overlays"
)
SPLITS = ("train", "val", "test")
SAMPLES_PER_CLASS = 20
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BOX_COLORS = {
    0: "#00a8ff",
    1: "#ff3b30",
    2: "#31c46c",
}


def normalized_stem(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def safe_filename(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._")
    return value or "image"


def load_names(data_yaml: Path) -> Tuple[dict, List[str]]:
    config = yaml.safe_load(data_yaml.read_text(encoding="utf-8-sig")) or {}
    raw_names = config.get("names")

    if isinstance(raw_names, list):
        names = [str(name) for name in raw_names]
    elif isinstance(raw_names, dict):
        indexed_names = {}
        for key, value in raw_names.items():
            try:
                indexed_names[int(key)] = str(value)
            except (TypeError, ValueError):
                continue
        if not indexed_names or sorted(indexed_names) != list(range(len(indexed_names))):
            raise ValueError(f"Invalid class-name mapping in {data_yaml}")
        names = [indexed_names[index] for index in range(len(indexed_names))]
    else:
        raise ValueError(f"Missing class names in {data_yaml}")

    if config.get("nc") != len(names):
        raise ValueError(
            f"Dataset nc={config.get('nc')} does not match {len(names)} class names"
        )

    return config, names


def resolve_split_directory(config: dict, split: str) -> Path:
    dataset_root = Path(config.get("path", DATASET_ROOT))
    if not dataset_root.is_absolute():
        dataset_root = DATASET_ROOT / dataset_root

    split_value = config.get(split)
    if not split_value:
        raise ValueError(f"Dataset YAML has no '{split}' split")

    split_path = Path(split_value)
    if not split_path.is_absolute():
        split_path = dataset_root / split_path
    return split_path.resolve()


def read_label(label_path: Path, names: List[str]) -> Tuple[List[dict], Optional[str]]:
    if not label_path.is_file():
        return [], "missing_label"

    try:
        lines = label_path.read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeError) as error:
        return [], f"unreadable_label: {error}"

    boxes = []
    invalid_lines = []
    for line_number, line in enumerate(lines, start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            invalid_lines.append(line_number)
            continue

        try:
            class_value = float(parts[0])
            cx, cy, width, height = map(float, parts[1:])
        except ValueError:
            invalid_lines.append(line_number)
            continue

        if (
            not class_value.is_integer()
            or not 0 <= int(class_value) < len(names)
            or not all(0 <= value <= 1 for value in (cx, cy, width, height))
            or width <= 0
            or height <= 0
        ):
            invalid_lines.append(line_number)
            continue

        boxes.append(
            {
                "class_id": int(class_value),
                "class_name": names[int(class_value)],
                "cx": cx,
                "cy": cy,
                "width": width,
                "height": height,
                "line_number": line_number,
            }
        )

    if invalid_lines:
        return boxes, "invalid_lines:" + ",".join(map(str, invalid_lines))
    if not boxes:
        return [], "empty_label"
    return boxes, None


def load_source_maps() -> Tuple[dict, dict, Path]:
    source_groups = json.loads(SOURCE_GROUPS_PATH.read_text(encoding="utf-8"))
    bdfd_report = {}
    if BDFD9_REPORT_PATH.is_file():
        bdfd_report = json.loads(BDFD9_REPORT_PATH.read_text(encoding="utf-8"))

    source_index = defaultdict(list)
    for relative_key, group_id in source_groups.items():
        class_name, separator, generated_name = relative_key.partition("/")
        if not separator:
            continue
        source_index[(class_name, normalized_stem(Path(generated_name).stem))].append(
            group_id
        )

    raw_root = PROJECT_ROOT / "datasets" / "raw"
    return source_index, bdfd_report, raw_root


def resolve_fabric_source(
    image_path: Path,
    class_name: str,
    source_index: dict,
    raw_root: Path,
) -> Tuple[Optional[Path], str]:
    groups = source_index.get((class_name, normalized_stem(image_path.stem)), [])
    if len(groups) != 1:
        return None, "source_group_missing" if not groups else "source_group_ambiguous"

    parts = str(groups[0]).split("::", 2)
    if len(parts) != 3 or parts[0] != "fa":
        return None, "unsupported_source_group"

    source_path = raw_root / "fabric_anomaly" / Path(parts[2])
    if not source_path.is_file():
        return None, "source_image_missing"
    return source_path, "ok"


def resolve_bdfd_source(
    image_path: Path,
    split: str,
    bdfd_report: dict,
) -> Tuple[Optional[Path], str]:
    source_value = bdfd_report.get("source")
    if not source_value:
        return None, "bdfd9_source_not_recorded"

    source_root = Path(source_value)
    if not source_root.is_dir():
        return None, "bdfd9_source_root_missing"

    prefix = f"bdfd9_oil_{split}_"
    if not image_path.stem.lower().startswith(prefix):
        return None, "bdfd9_filename_unrecognized"

    original_stem = image_path.stem[len(prefix):]
    source_split = {"train": "train", "val": "valid", "test": "test"}[split]
    images_root = source_root / source_split / "images"
    if not images_root.is_dir():
        return None, "bdfd9_images_directory_missing"

    matches = [
        path
        for path in images_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
        and normalized_stem(path.stem) == normalized_stem(original_stem)
    ]
    if len(matches) != 1:
        return None, "bdfd9_source_missing" if not matches else "bdfd9_source_ambiguous"
    return matches[0], "ok"


def resolve_source_image(
    image_path: Path,
    split: str,
    class_names: List[str],
    source_index: dict,
    bdfd_report: dict,
    raw_root: Path,
) -> Tuple[Optional[Path], str]:
    for class_name in class_names:
        source_path, status = resolve_fabric_source(
            image_path, class_name, source_index, raw_root
        )
        if source_path is not None:
            return source_path, "ok"

    if image_path.stem.lower().startswith(f"bdfd9_oil_{split}_"):
        return resolve_bdfd_source(image_path, split, bdfd_report)
    return None, "source_mapping_missing"


def allocate_quota(total: int, capacities: Dict[str, int], ensure_each: bool) -> Dict[str, int]:
    quotas = {key: 0 for key in capacities}
    active = [key for key, capacity in capacities.items() if capacity > 0]
    if total <= 0 or not active:
        return quotas

    remaining = total
    if ensure_each and total >= len(active):
        for key in active:
            quotas[key] = 1
        remaining -= len(active)

    while remaining > 0:
        eligible = [
            key for key in active if quotas[key] < capacities[key]
        ]
        if not eligible:
            break
        weight_sum = sum(capacities[key] for key in eligible)
        exact = {
            key: remaining * capacities[key] / weight_sum
            for key in eligible
        }
        additions = {
            key: min(capacities[key] - quotas[key], int(exact[key]))
            for key in eligible
        }
        added = sum(additions.values())
        for key, amount in additions.items():
            quotas[key] += amount
        remaining -= added
        if remaining <= 0:
            break

        ranked = sorted(
            eligible,
            key=lambda key: (exact[key] - int(exact[key]), capacities[key], key),
            reverse=True,
        )
        progressed = False
        for key in ranked:
            if remaining == 0:
                break
            if quotas[key] < capacities[key]:
                quotas[key] += 1
                remaining -= 1
                progressed = True
        if not progressed:
            break
    return quotas


def deterministic_rng(seed: int, key: str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def select_representative_images(
    records: List[dict],
    class_names: List[str],
    seed: int,
) -> Tuple[List[dict], Dict[str, int]]:
    selected = []
    shortfalls = {}

    for class_id, class_name in enumerate(class_names):
        candidates_by_split = {
            split: [
                record
                for record in records
                if record["split"] == split
                and record["source_image"] is not None
                and any(box["class_id"] == class_id for box in record["boxes"])
            ]
            for split in SPLITS
        }
        total_candidates = sum(len(items) for items in candidates_by_split.values())
        target = min(SAMPLES_PER_CLASS, total_candidates)
        shortfalls[class_name] = SAMPLES_PER_CLASS - target
        split_quotas = allocate_quota(
            target,
            {split: len(items) for split, items in candidates_by_split.items()},
            ensure_each=True,
        )

        for split in SPLITS:
            candidates = candidates_by_split[split]
            quota = split_quotas[split]
            if quota <= 0:
                continue

            def size_measure(record: dict) -> float:
                areas = [
                    box["width"] * box["height"]
                    for box in record["boxes"]
                    if box["class_id"] == class_id
                ]
                return sorted(areas)[len(areas) // 2]

            candidates = sorted(
                candidates,
                key=lambda record: str(record["localization_image"]).lower(),
            )
            size_sorted = sorted(candidates, key=size_measure)
            bins = [
                size_sorted[
                    index * len(size_sorted) // 3:
                    (index + 1) * len(size_sorted) // 3
                ]
                for index in range(3)
            ]
            bins = [items for items in bins if items]
            bin_quotas = allocate_quota(
                quota,
                {str(index): len(items) for index, items in enumerate(bins)},
                ensure_each=False,
            )

            selected_for_split = []
            for index, items in enumerate(bins):
                count = bin_quotas[str(index)]
                rng = deterministic_rng(seed, f"{class_name}:{split}:size{index}")
                selected_for_split.extend(rng.sample(items, count))

            if len(selected_for_split) < quota:
                remaining_candidates = [
                    record
                    for record in candidates
                    if record not in selected_for_split
                ]
                rng = deterministic_rng(seed, f"{class_name}:{split}:fill")
                selected_for_split.extend(
                    rng.sample(remaining_candidates, quota - len(selected_for_split))
                )

            selected.extend(
                {
                    "record": record,
                    "selected_class_id": class_id,
                    "selected_class_name": class_name,
                }
                for record in selected_for_split
            )

    return selected, shortfalls


def draw_overlay(
    source_image: Path,
    boxes: List[dict],
    class_names: List[str],
    split: str,
    selected_class: str,
    output_path: Path,
) -> None:
    with Image.open(source_image) as opened:
        image = opened.convert("RGB")

    width, height = image.size
    header_height = 54
    canvas = Image.new("RGB", (width, height + header_height), "#111827")
    canvas.paste(image, (0, header_height))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text((8, 6), f"Selected class: {selected_class} | split: {split}", fill="white", font=font)
    draw.text((8, 28), f"Source: {source_image.name}", fill="white", font=font)

    for box in boxes:
        class_id = box["class_id"]
        color = BOX_COLORS.get(class_id, "#ffcc00")

        x1 = round((box["cx"] - box["width"] / 2) * width)
        y1 = round((box["cy"] - box["height"] / 2) * height)
        x2 = round((box["cx"] + box["width"] / 2) * width)
        y2 = round((box["cy"] + box["height"] / 2) * height)
        x1 = min(max(x1, 0), width - 1)
        x2 = min(max(x2, 0), width - 1)
        y1 = min(max(y1, 0), height - 1)
        y2 = min(max(y2, 0), height - 1)
        y1 += header_height
        y2 += header_height

        draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
        label = class_names[class_id]
        text_bounds = draw.textbbox((x1, y1), label, font=font)
        draw.rectangle(text_bounds, fill=color)
        draw.text((x1, y1), label, fill="black", font=font)

    canvas.save(output_path, format="JPEG", quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a non-destructive visual audit of localization labels."
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if OUTPUT_ROOT.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing audit results: {OUTPUT_ROOT}"
        )

    data_yaml = DATASET_ROOT / "data.yaml"
    config, class_names = load_names(data_yaml)
    source_index, bdfd_report, raw_root = load_source_maps()

    records = []
    issue_rows = []
    for split in SPLITS:
        image_dir = resolve_split_directory(config, split)
        label_dir = DATASET_ROOT / "labels" / split
        if not image_dir.is_dir():
            raise FileNotFoundError(f"Missing image directory: {image_dir}")

        images = sorted(
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for localization_image in images:
            label_path = (
                label_dir
                / localization_image.relative_to(image_dir).with_suffix(".txt")
            )
            boxes, label_issue = read_label(label_path, class_names)
            source_image, source_status = resolve_source_image(
                localization_image,
                split,
                class_names,
                source_index,
                bdfd_report,
                raw_root,
            )
            record = {
                "split": split,
                "localization_image": localization_image,
                "label_path": label_path,
                "boxes": boxes,
                "source_image": source_image,
                "source_status": source_status,
                "label_status": label_issue or "ok",
            }
            records.append(record)

            if label_issue or source_image is None:
                issue_rows.append(
                    {
                        "image_path": str(source_image) if source_image else "",
                        "localization_image_path": str(localization_image),
                        "label_path": str(label_path),
                        "source_image_path": str(source_image) if source_image else "",
                        "source_filename": source_image.name if source_image else "",
                        "class": "",
                        "box_width_percentage": "",
                        "box_height_percentage": "",
                        "split": split,
                        "label_status": record["label_status"],
                        "source_status": source_status,
                        "box_index": "",
                    }
                )

    selected, shortfalls = select_representative_images(
        records, class_names, args.seed
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    summary_path = OUTPUT_ROOT / "summary.csv"
    fieldnames = [
        "image_path",
        "label_path",
        "class",
        "box_width_percentage",
        "box_height_percentage",
        "split",
        "localization_image_path",
        "source_image_path",
        "source_filename",
        "label_status",
        "source_status",
        "box_index",
        "overlay_path",
    ]

    summary_rows = []
    for sample in selected:
        record = sample["record"]
        class_name = sample["selected_class_name"]
        source_image = record["source_image"]
        overlay_name = safe_filename(
            f"{record['split']}_{class_name}_{record['localization_image'].stem}.jpg"
        )
        overlay_path = OUTPUT_ROOT / overlay_name
        draw_overlay(
            source_image,
            record["boxes"],
            class_names,
            record["split"],
            class_name,
            overlay_path,
        )

        for box_index, box in enumerate(record["boxes"], start=1):
            summary_rows.append(
                {
                    "image_path": str(source_image),
                    "label_path": str(record["label_path"]),
                    "class": box["class_name"],
                    "box_width_percentage": round(box["width"] * 100, 4),
                    "box_height_percentage": round(box["height"] * 100, 4),
                    "split": record["split"],
                    "localization_image_path": str(record["localization_image"]),
                    "source_image_path": str(source_image),
                    "source_filename": source_image.name,
                    "label_status": record["label_status"],
                    "source_status": record["source_status"],
                    "box_index": box_index,
                    "overlay_path": str(overlay_path),
                }
            )

    summary_rows.extend(issue_rows)
    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    issues_path = OUTPUT_ROOT / "issues.csv"
    with issues_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(issue_rows)

    print(f"Output directory: {OUTPUT_ROOT}")
    print(f"Overlays created: {len(selected)}")
    print(f"Summary CSV: {summary_path}")
    print(f"Issue report: {issues_path}")
    for class_name in class_names:
        selected_count = sum(
            sample["selected_class_name"] == class_name for sample in selected
        )
        print(
            f"{class_name}: {selected_count}/{SAMPLES_PER_CLASS} "
            f"(shortfall: {shortfalls[class_name]})"
        )
    print(f"Missing/invalid labels and unresolved sources: {len(issue_rows)}")


if __name__ == "__main__":
    main()
