
"""
LoomSight Lab — Public Dataset Inspector & Converter

Supports:
    1. AITEX-style fabric datasets
    2. Fabric Anomaly folder datasets
    3. Standard YOLO detection datasets
    4. Nested YOLO labels/classes.txt
    5. Genuine mask-based localization

Outputs:
    datasets/defects/
    datasets/source_groups.json
    datasets/localization/

IMPORTANT:
    Original files inside datasets/raw/ are never modified.
"""

import argparse
import json
import re
import shutil
import random

from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from PIL import Image


# =============================================================
# CONFIGURATION
# =============================================================

VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}

DEFAULT_RAW_ROOT = Path("datasets/raw")
DEFAULT_OUTPUT_ROOT = Path("datasets")

NORMAL_NAMES = {
    "normal",
    "normalfabric",
    "nodefect",
    "nodefects",
    "good",
    "goodfabric",
    "ok",
    "background",
}

CLASS_ALIASES = {
    "hole": "hole",
    "holes": "hole",

    "brokenend": "broken_end",
    "brokenends": "broken_end",
    "broken_end": "broken_end",

    "oil": "oil_spot",
    "oilspot": "oil_spot",
    "oilspots": "oil_spot",
    "oil_spot": "oil_spot",

    "dropstitch": "drop_stitch",
    "drop_stitches": "drop_stitch",

    "yarn_dust": "yarn_dust",
    "yarndust": "yarn_dust",

    "knot": "knot",
    "slub": "slub",
    "setup": "setup",

    "horizontal_linemark": "horizontal_line_mark",
    "verticallinemark": "vertical_line_mark",

    "normal_fabric": "normal_fabric",
}


# =============================================================
# GENERAL HELPERS
# =============================================================

def sanitize_label(value: str) -> str:
    """Convert a label into a safe folder/class name."""

    value = str(value).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = value.strip("_")

    return value or "unknown_defect"


def normalized_stem(path: Path) -> str:
    """Normalize filenames for matching images and annotations."""

    return "".join(
        char.lower()
        for char in path.stem
        if char.isalnum()
    )


def map_folder_label(
    raw_label: str,
    keep_raw: bool = False,
) -> str:
    """Map source labels into consistent output class names."""

    cleaned = sanitize_label(raw_label)

    compact = re.sub(
        r"[^a-z0-9]",
        "",
        str(raw_label).lower(),
    )

    if compact in NORMAL_NAMES:
        return "normal_fabric"

    if compact in CLASS_ALIASES:
        return CLASS_ALIASES[compact]

    if keep_raw:
        return cleaned

    return cleaned


def is_valid_image(path: Path) -> bool:
    """Check whether a file is a readable image."""

    if not path.is_file():
        return False

    if path.suffix.lower() not in VALID_EXTENSIONS:
        return False

    try:
        with Image.open(path) as image:
            image.verify()

        return True

    except Exception:
        return False


def find_subpath(
    root: Path,
    names: List[str],
) -> Optional[Path]:
    """Find a directory whose name matches one of the given names."""

    wanted = {
        name.lower()
        for name in names
    }

    candidates = [
        root,
        *root.rglob("*"),
    ]

    for candidate in candidates:
        if (
            candidate.is_dir()
            and candidate.name.lower() in wanted
        ):
            return candidate

    return None


def extract_bboxes_from_mask(
    mask: np.ndarray,
    min_area: int = 16,
) -> List[Tuple[float, float, float, float]]:
    """
    Extract normalized YOLO bounding boxes from a genuine mask.

    Returns:
        [(cx, cy, width, height), ...]
    """

    if mask is None or mask.size == 0:
        return []

    if mask.ndim == 3:
        mask = cv2.cvtColor(
            mask,
            cv2.COLOR_BGR2GRAY,
        )

    height, width = mask.shape[:2]

    if height <= 0 or width <= 0:
        return []

    binary = np.where(
        mask > 0,
        255,
        0,
    ).astype(np.uint8)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    boxes = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < min_area:
            continue

        x, y, box_width, box_height = cv2.boundingRect(
            contour
        )

        if box_width <= 0 or box_height <= 0:
            continue

        cx = (x + box_width / 2) / width
        cy = (y + box_height / 2) / height

        bw = box_width / width
        bh = box_height / height

        boxes.append(
            (
                float(cx),
                float(cy),
                float(bw),
                float(bh),
            )
        )

    return boxes


def find_mvtec_mask(
    mask_root: Path,
    image_path: Path,
) -> Optional[Path]:
    """Find a mask corresponding to an image using its filename."""

    if not mask_root.exists():
        return None

    target_stem = normalized_stem(image_path)
    mask_suffix_stem = f"{target_stem}mask"
    fallback_match: Optional[Path] = None

    for candidate in sorted(mask_root.rglob("*")):
        if not candidate.is_file():
            continue

        if candidate.suffix.lower() not in VALID_EXTENSIONS:
            continue

        cand_stem = normalized_stem(candidate)
        if cand_stem == target_stem:
            return candidate
        if cand_stem == mask_suffix_stem and fallback_match is None:
            fallback_match = candidate

    return fallback_match



def parse_aitex_code(filename: str) -> Optional[str]:
    """
    Extract a possible numeric code from an AITEX filename.

    This function does not assign a defect class based only
    on a numeric code. A verified annotation or folder label
    is required for that.
    """

    stem = Path(filename).stem

    match = re.search(
        r"(\d+)",
        stem,
    )

    if match:
        return match.group(1)

    return None


# =============================================================
# YOLO LABEL READER
# =============================================================

def read_yolo_boxes(
    label_path: Path,
    id_to_name: Dict[int, str],
    keep_raw: bool = False,
) -> List[Tuple[str, float, float, float, float]]:
    """Read valid YOLO detection annotations."""

    parsed_boxes = []

    try:
        lines = label_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()

    except (OSError, UnicodeError):
        return parsed_boxes

    for line in lines:
        parts = line.strip().split()

        if len(parts) < 5:
            continue

        try:
            class_id = int(float(parts[0]))

            cx, cy, bw, bh = map(
                float,
                parts[1:5],
            )

        except (ValueError, OverflowError):
            continue

        if not np.isfinite(
            [cx, cy, bw, bh]
        ).all():
            continue

        if not (
            0 <= cx <= 1
            and 0 <= cy <= 1
            and 0 < bw <= 1
            and 0 < bh <= 1
        ):
            continue

        raw_name = id_to_name.get(class_id)

        if raw_name is None:
            continue

        canonical_name = map_folder_label(
            raw_name,
            keep_raw=keep_raw,
        )

        if canonical_name == "normal_fabric":
            continue

        parsed_boxes.append(
            (
                canonical_name,
                cx,
                cy,
                bw,
                bh,
            )
        )

    return parsed_boxes


# =============================================================
# AITEX DATASET PROCESSING
# =============================================================

def process_aitex(
    aitex_root: Path,
    out_defects: Path,
    source_groups: Dict[str, str],
    loc_records: List[Dict],
    keep_raw: bool,
) -> Dict:
    """
    Process an AITEX-style dataset.

    Expected possible directories:
        NODefect_images/
        Defect_images/
        Mask_images/

    Defect images without verified defect-type labels are
    assigned to aitex_defect rather than inventing a subtype.
    """

    summary = {
        "detected": False,
        "root": str(aitex_root),
        "imported_images": 0,
        "localization_images": 0,
        "raw_class_counts": {},
    }

    if not aitex_root.exists():
        return summary

    no_defect_dir = find_subpath(
        aitex_root,
        ["NODefect_images", "NoDefect_images"],
    )

    defect_dir = find_subpath(
        aitex_root,
        ["Defect_images"],
    )

    mask_dir = find_subpath(
        aitex_root,
        ["Mask_images", "Masks", "Mask"],
    )

    if not no_defect_dir and not defect_dir:
        return summary

    summary["detected"] = True

    counts: Counter = Counter()

    sources = []

    if no_defect_dir:
        sources.append(
            (no_defect_dir, "normal_fabric")
        )

    if defect_dir:
        sources.append(
            (defect_dir, "aitex_defect")
        )

    for image_root, raw_class in sources:
        for image_path in sorted(
            image_root.rglob("*")
        ):
            if not is_valid_image(image_path):
                continue

            canonical_class = map_folder_label(
                raw_class,
                keep_raw=keep_raw,
            )

            class_dir = out_defects / canonical_class

            class_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            relative_name = sanitize_label(
                image_path.stem
            )

            output_name = (
                f"aitex_{relative_name}"
                f"{image_path.suffix.lower()}"
            )

            destination = class_dir / output_name

            shutil.copy2(
                image_path,
                destination,
            )

            group_id = (
                f"aitex::{image_path.relative_to(aitex_root).as_posix()}"
            )

            source_groups[
                f"{canonical_class}/{output_name}"
            ] = group_id

            summary["imported_images"] += 1
            counts[canonical_class] += 1

            # Localization is generated only from a genuine mask.
            if (
                canonical_class != "normal_fabric"
                and mask_dir is not None
            ):
                mask_path = find_mvtec_mask(
                    mask_dir,
                    image_path,
                )

                if mask_path is not None:
                    mask = cv2.imread(
                        str(mask_path),
                        cv2.IMREAD_GRAYSCALE,
                    )

                    if mask is not None:
                        boxes = extract_bboxes_from_mask(
                            mask,
                            min_area=16,
                        )

                        if boxes:
                            labeled_boxes = [
                                (
                                    canonical_class,
                                    *box,
                                )
                                for box in boxes
                            ]

                            loc_records.append(
                                {
                                    "image_path": destination.resolve(),
                                    "group_id": group_id,
                                    "class_name": canonical_class,
                                    "boxes": labeled_boxes,
                                }
                            )

                            summary["localization_images"] += 1

    summary["raw_class_counts"] = dict(counts)

    return summary


# =============================================================
# FABRIC ANOMALY DATASET PROCESSING
# =============================================================

def process_fabric_anomaly(
    fa_root: Path,
    out_defects: Path,
    source_groups: Dict[str, str],
    loc_records: List[Dict],
    keep_raw: bool,
) -> Dict:

    summary = {
        "detected": False,
        "root": str(fa_root),
        "detected_format": None,
        "imported_images": 0,
        "localization_images": 0,
        "raw_class_counts": {},
    }

    if not fa_root.exists() or not fa_root.is_dir():
        return summary

    all_files = [
        path for path in fa_root.rglob("*")
        if path.is_file()
    ]

    if not all_files:
        return summary

    # ---------------------------------------------------------
    # 1. Standard YOLO dataset format: data.yaml + labels/
    # ---------------------------------------------------------

    yaml_candidates = sorted(
        fa_root.rglob("data.yaml")
    )

    if yaml_candidates:
        data_yaml_path = yaml_candidates[0]
        base_dir = data_yaml_path.parent

        try:
            meta = yaml.safe_load(
                data_yaml_path.read_text(
                    encoding="utf-8-sig"
                )
            ) or {}

        except (
            OSError,
            UnicodeError,
            yaml.YAMLError,
        ):
            meta = {}

        names_raw = meta.get("names", {})

        id_to_name: Dict[int, str] = {}

        if isinstance(names_raw, dict):
            for key, value in names_raw.items():
                try:
                    id_to_name[int(key)] = str(value)
                except (ValueError, TypeError):
                    continue

        elif isinstance(names_raw, list):
            id_to_name = {
                index: str(value)
                for index, value in enumerate(names_raw)
            }

        label_files = sorted(
            path
            for path in base_dir.rglob("*.txt")
            if path.name.lower() != "classes.txt"
            and any(
                part.lower() == "labels"
                for part in path.parts
            )
        )

        if label_files and id_to_name:
            summary["detected"] = True
            summary["detected_format"] = "yolo_detection"

            counts: Counter = Counter()

            for label_path in label_files:
                image_path = None

                relative_parts = list(
                    label_path.relative_to(base_dir).parts
                )

                label_indices = [
                    index
                    for index, part in enumerate(relative_parts)
                    if part.lower() == "labels"
                ]

                if label_indices:
                    index = label_indices[-1]

                    for ext in VALID_EXTENSIONS:
                        candidate = base_dir.joinpath(
                            *relative_parts[:index],
                            "images",
                            *relative_parts[index + 1:],
                        ).with_suffix(ext)

                        if candidate.exists():
                            image_path = candidate
                            break

                if image_path is None:
                    for ext in VALID_EXTENSIONS:
                        candidate = label_path.with_suffix(ext)

                        if candidate.exists():
                            image_path = candidate
                            break

                if (
                    image_path is None
                    or not is_valid_image(image_path)
                ):
                    continue

                boxes = read_yolo_boxes(
                    label_path,
                    id_to_name,
                    keep_raw,
                )

                primary_class = (
                    boxes[0][0]
                    if boxes
                    else "normal_fabric"
                )

                counts[primary_class] += 1

                class_dir = out_defects / primary_class

                class_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                output_name = (
                    f"fa_yolo_{image_path.stem}"
                    f"{image_path.suffix.lower()}"
                )

                destination = class_dir / output_name

                shutil.copy2(
                    image_path,
                    destination,
                )

                group_id = (
                    f"fa_yolo::{image_path.relative_to(base_dir).as_posix()}"
                )

                source_groups[
                    f"{primary_class}/{output_name}"
                ] = group_id

                summary["imported_images"] += 1

                if boxes:
                    loc_records.append(
                        {
                            "image_path": destination.resolve(),
                            "group_id": group_id,
                            "class_name": boxes[0][0],
                            "boxes": boxes,
                        }
                    )

                    summary["localization_images"] += 1

            summary["raw_class_counts"] = dict(counts)

            return summary

    # ---------------------------------------------------------
    # 2. Folder hierarchy + nested YOLO labels/classes.txt
    # ---------------------------------------------------------

    image_dirs: Dict[
        str,
        List[Tuple[Path, Optional[Path]]],
    ] = defaultdict(list)

    gt_root = find_subpath(
        fa_root,
        ["ground_truth", "masks", "mask"],
    )

    has_split_dirs = any(
        directory.name.lower()
        in {"train", "val", "valid", "test"}
        for directory in fa_root.rglob("*")
        if directory.is_dir()
    )

    # Collect primary images.
    for image_path in sorted(
        fa_root.rglob("*")
    ):
        if not image_path.is_file():
            continue

        if image_path.suffix.lower() not in VALID_EXTENSIONS:
            continue

        relative_parts = image_path.relative_to(
            fa_root
        ).parts

        lowered_parts = [
            part.lower()
            for part in relative_parts[:-1]
        ]

        if any(
            part in {
                "ground_truth",
                "masks",
                "mask",
                "labels",
            }
            for part in lowered_parts
        ):
            continue

        if not is_valid_image(image_path):
            continue

        raw_folder = image_path.parent.name

        if (
            raw_folder.lower()
            in {"images", "train", "val", "valid", "test"}
            and len(lowered_parts) >= 2
        ):
            raw_folder = image_path.parent.parent.name

        mask_match = None

        if gt_root:
            mask_subdir = gt_root / image_path.parent.name

            mask_match = find_mvtec_mask(
                mask_subdir
                if mask_subdir.exists()
                else gt_root,
                image_path,
            )

        image_dirs[raw_folder].append(
            (
                image_path,
                mask_match,
            )
        )

    # ---------------------------------------------------------
    # Read classes.txt.
    # ---------------------------------------------------------

    classes_files = sorted(
        fa_root.rglob("classes.txt")
    )

    id_to_name: Dict[int, str] = {}

    if classes_files:
        try:
            class_lines = [
                line.strip()
                for line in classes_files[0].read_text(
                    encoding="utf-8-sig"
                ).splitlines()
                if line.strip()
            ]

            id_to_name = {
                index: name
                for index, name in enumerate(class_lines)
            }

        except (OSError, UnicodeError):
            id_to_name = {}

    # ---------------------------------------------------------
    # Build unambiguous normalized label mapping.
    # ---------------------------------------------------------

    label_candidates: Dict[
        str,
        List[Path],
    ] = defaultdict(list)

    for label_path in sorted(
        fa_root.rglob("*.txt")
    ):
        if label_path.name.lower() == "classes.txt":
            continue

        if not any(
            part.lower() == "labels"
            for part in label_path.parts
        ):
            continue

        stem_key = normalized_stem(label_path)

        if stem_key:
            label_candidates[stem_key].append(
                label_path
            )

    # Do not use ambiguous duplicate label filenames.
    label_by_stem = {
        stem: paths[0]
        for stem, paths in label_candidates.items()
        if len(paths) == 1
    }

    # ---------------------------------------------------------
    # Process the folder dataset.
    # ---------------------------------------------------------

    if image_dirs:
        summary["detected"] = True

        if gt_root and label_by_stem:
            summary["detected_format"] = (
                "class_folders_with_masks_and_yolo_labels"
            )

        elif gt_root:
            summary["detected_format"] = (
                "mvtec_or_split_folders_with_masks"
            )

        elif label_by_stem:
            summary["detected_format"] = (
                "class_folders_with_yolo_labels"
            )

        elif has_split_dirs:
            summary["detected_format"] = (
                "split_class_folders"
            )

        else:
            summary["detected_format"] = "class_folders"

        raw_counts: Counter = Counter()

        for raw_class, entries in sorted(
            image_dirs.items()
        ):
            canonical_class = map_folder_label(
                raw_class,
                keep_raw=keep_raw,
            )

            class_dir = out_defects / canonical_class

            class_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            raw_counts[
                f"{raw_class} -> {canonical_class}"
            ] += len(entries)

            for index, (image_path, mask_path) in enumerate(
                entries
            ):
                group_id = (
                    f"fa::{raw_class}::"
                    f"{image_path.relative_to(fa_root).as_posix()}"
                )

                output_name = (
                    f"fa_{sanitize_label(raw_class)}_"
                    f"{index:05d}_{image_path.stem}"
                    f"{image_path.suffix.lower()}"
                )

                destination = class_dir / output_name

                shutil.copy2(
                    image_path,
                    destination,
                )

                source_groups[
                    f"{canonical_class}/{output_name}"
                ] = group_id

                summary["imported_images"] += 1

                localization_boxes = []

                # Genuine masks have priority.
                if (
                    mask_path is not None
                    and mask_path.exists()
                    and canonical_class != "normal_fabric"
                ):
                    mask_gray = cv2.imread(
                        str(mask_path),
                        cv2.IMREAD_GRAYSCALE,
                    )

                    if mask_gray is not None:
                        mask_boxes = extract_bboxes_from_mask(
                            mask_gray,
                            min_area=16,
                        )

                        if mask_boxes:
                            localization_boxes = [
                                (
                                    canonical_class,
                                    *box,
                                )
                                for box in mask_boxes
                            ]

                # If no usable mask exists, try genuine YOLO labels.
                if (
                    not localization_boxes
                    and id_to_name
                ):
                    label_path = label_by_stem.get(
                        normalized_stem(image_path)
                    )

                    if label_path is not None:
                        localization_boxes = read_yolo_boxes(
                            label_path,
                            id_to_name,
                            keep_raw,
                        )

                # Never create fake boxes for unlabelled images.
                if localization_boxes:
                    loc_records.append(
                        {
                            "image_path": destination.resolve(),
                            "group_id": group_id,
                            "class_name": localization_boxes[0][0],
                            "boxes": localization_boxes,
                        }
                    )

                    summary["localization_images"] += 1

        summary["raw_class_counts"] = dict(raw_counts)

    return summary


# =============================================================
# GROUP-SAFE LOCALIZATION DATASET GENERATION
# =============================================================

def build_yolo_localization_dataset(
    loc_records: List[Dict],
    output_root: Path,
    seed: int = 42,
) -> Dict:
    """
    Create a YOLO detection dataset.

    Splitting is performed by source group so related images
    cannot leak between train, validation and test.
    """

    summary = {
        "images": 0,
        "train": 0,
        "val": 0,
        "test": 0,
        "classes": [],
    }

    if not loc_records:
        return summary

    valid_records = []

    for record in loc_records:
        image_path = Path(
            record["image_path"]
        )

        if not is_valid_image(image_path):
            continue

        boxes = record.get("boxes", [])

        if not boxes:
            continue

        valid_records.append(record)

    if not valid_records:
        return summary

    class_names = sorted({
        box[0]
        for record in valid_records
        for box in record["boxes"]
    })

    if not class_names:
        return summary

    class_to_id = {
        name: index
        for index, name in enumerate(class_names)
    }

    # Group all records sharing the same source group.
    grouped_records: Dict[str, List[Dict]] = defaultdict(list)

    for index, record in enumerate(valid_records):
        group_id = record.get(
            "group_id",
            f"ungrouped::{index}",
        )

        grouped_records[group_id].append(record)

    group_ids = sorted(grouped_records.keys())

    rng = random.Random(seed)
    rng.shuffle(group_ids)

    total_groups = len(group_ids)

    if total_groups == 1:
        train_groups = group_ids
        val_groups = []
        test_groups = []

    elif total_groups == 2:
        train_groups = group_ids[:1]
        val_groups = []
        test_groups = group_ids[1:]

    else:
        train_count = max(
            1,
            int(total_groups * 0.8),
        )

        val_count = max(
            1,
            int(total_groups * 0.1),
        )

        if train_count + val_count >= total_groups:
            train_count = total_groups - 2
            val_count = 1

        train_groups = group_ids[:train_count]

        val_groups = group_ids[
            train_count:train_count + val_count
        ]

        test_groups = group_ids[
            train_count + val_count:
        ]

    splits = {
        "train": train_groups,
        "val": val_groups,
        "test": test_groups,
    }

    # Create YOLO directory structure.
    for split in splits:
        (
            output_root
            / "images"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

        (
            output_root
            / "labels"
            / split
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    used_names = set()

    for split, split_groups in splits.items():
        for group_id in split_groups:
            for record in grouped_records[group_id]:
                source_image = Path(
                    record["image_path"]
                )

                unique_base = sanitize_label(
                    source_image.stem
                )

                output_base = unique_base
                counter = 1

                while (
                    split,
                    output_base,
                ) in used_names:
                    output_base = (
                        f"{unique_base}_{counter}"
                    )

                    counter += 1

                used_names.add(
                    (
                        split,
                        output_base,
                    )
                )

                output_image = (
                    output_root
                    / "images"
                    / split
                    / f"{output_base}{source_image.suffix.lower()}"
                )

                output_label = (
                    output_root
                    / "labels"
                    / split
                    / f"{output_base}.txt"
                )

                shutil.copy2(
                    source_image,
                    output_image,
                )

                label_lines = []

                for box in record["boxes"]:
                    class_name, cx, cy, bw, bh = box

                    if class_name not in class_to_id:
                        continue

                    class_id = class_to_id[class_name]

                    label_lines.append(
                        f"{class_id} "
                        f"{cx:.8f} "
                        f"{cy:.8f} "
                        f"{bw:.8f} "
                        f"{bh:.8f}"
                    )

                if not label_lines:
                    output_image.unlink(
                        missing_ok=True
                    )

                    continue

                output_label.write_text(
                    "\n".join(label_lines) + "\n",
                    encoding="utf-8",
                )

                summary[split] += 1
                summary["images"] += 1

    # Create YOLO data.yaml.
    data_yaml = {
        "path": str(output_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(class_names),
        "names": class_names,
    }

    yaml_path = output_root / "data.yaml"

    yaml_path.write_text(
        yaml.safe_dump(
            data_yaml,
            sort_keys=False,
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    summary["classes"] = class_names

    return summary


# =============================================================
# MAIN
# =============================================================

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Prepare public fabric defect datasets "
            "for LoomSight Lab."
        )
    )

    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_RAW_ROOT,
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )

    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove generated outputs before preparation.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--keep-raw-labels",
        action="store_true",
        help="Keep original class names instead of canonical mapping.",
    )

    args = parser.parse_args()

    raw_root = args.raw_root
    output_root = args.output_root

    defects_root = output_root / "defects"
    localization_root = output_root / "localization"

    source_groups_path = (
        output_root / "source_groups.json"
    )

    # ---------------------------------------------------------
    # Validate raw directory.
    # ---------------------------------------------------------

    if not raw_root.exists():
        raise FileNotFoundError(
            f"Dataset raw directory does not exist: {raw_root}"
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------------------------------
    # Clean only generated outputs.
    # NEVER delete datasets/raw/.
    # ---------------------------------------------------------

    if args.clean:
        for path in [
            defects_root,
            localization_root,
        ]:
            if path.exists():
                shutil.rmtree(path)

        if source_groups_path.exists():
            source_groups_path.unlink()

    defects_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_groups: Dict[str, str] = {}

    loc_records: List[Dict] = []

    reports = {}

    # ---------------------------------------------------------
    # Discover datasets.
    # ---------------------------------------------------------

    aitex_root = find_subpath(
        raw_root,
        ["aitex"],
    )

    fabric_anomaly_root = find_subpath(
        raw_root,
        [
            "fabric_anomaly",
            "fabric anomaly",
        ],
    )

    # ---------------------------------------------------------
    # Process AITEX.
    # ---------------------------------------------------------

    if aitex_root is not None:
        print("\n[1/2] Processing AITEX dataset...")

        reports["aitex"] = process_aitex(
            aitex_root,
            defects_root,
            source_groups,
            loc_records,
            args.keep_raw_labels,
        )

        print(
            "AITEX:",
            json.dumps(
                reports["aitex"],
                indent=2,
            ),
        )

    else:
        print(
            "\n[1/2] AITEX dataset not found. Skipping."
        )

        reports["aitex"] = {
            "detected": False,
            "reason": "Dataset directory not found.",
        }

    # ---------------------------------------------------------
    # Process Fabric Anomaly.
    # ---------------------------------------------------------

    if fabric_anomaly_root is not None:
        print(
            "\n[2/2] Processing Fabric Anomaly dataset..."
        )

        reports["fabric_anomaly"] = process_fabric_anomaly(
            fabric_anomaly_root,
            defects_root,
            source_groups,
            loc_records,
            args.keep_raw_labels,
        )

        print(
            "Fabric Anomaly:",
            json.dumps(
                reports["fabric_anomaly"],
                indent=2,
            ),
        )

    else:
        print(
            "\n[2/2] Fabric Anomaly dataset not found. Skipping."
        )

        reports["fabric_anomaly"] = {
            "detected": False,
            "reason": "Dataset directory not found.",
        }

    # ---------------------------------------------------------
    # Save source group mapping.
    # ---------------------------------------------------------

    source_groups_path.write_text(
        json.dumps(
            source_groups,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        "\nSaved source groups:",
        source_groups_path,
    )

    # ---------------------------------------------------------
    # Build localization dataset.
    # ---------------------------------------------------------

    print(
        "\nBuilding group-safe localization dataset..."
    )

    localization_summary = build_yolo_localization_dataset(
        loc_records,
        localization_root,
        seed=args.seed,
    )

    print(
        "Localization:",
        json.dumps(
            localization_summary,
            indent=2,
        ),
    )

    # ---------------------------------------------------------
    # Save preparation report.
    # ---------------------------------------------------------

    report = {
        "raw_root": str(raw_root.resolve()),
        "output_root": str(output_root.resolve()),
        "seed": args.seed,
        "source_group_count": len(source_groups),
        "localization_record_count": len(loc_records),
        "datasets": reports,
        "localization": localization_summary,
    }

    report_path = (
        output_root / "public_dataset_report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # ---------------------------------------------------------
    # Final summary.
    # ---------------------------------------------------------

    print("\n" + "=" * 60)
    print("LOOMSIGHT LAB DATASET PREPARATION COMPLETE")
    print("=" * 60)

    print(
        "Imported classification images:",
        sum(
            dataset.get("imported_images", 0)
            for dataset in reports.values()
        ),
    )

    print(
        "Images with genuine localization annotations:",
        len(loc_records),
    )

    print(
        "Localization images exported:",
        localization_summary["images"],
    )

    print(
        "Defect classes:",
        sorted(
            path.name
            for path in defects_root.iterdir()
            if path.is_dir()
        ),
    )

    print(
        "Source groups:",
        source_groups_path,
    )

    print(
        "Localization YAML:",
        localization_root / "data.yaml",
    )

    print(
        "Report:",
        report_path,
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
