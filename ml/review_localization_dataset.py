"""Non-destructive, human-in-the-loop review of localization annotations."""

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from audit_ground_truth_annotations import (
    BDFD9_REPORT_PATH,
    DATASET_ROOT,
    IMAGE_EXTENSIONS,
    PROJECT_ROOT,
    SOURCE_GROUPS_PATH,
    SPLITS,
    load_names,
    load_source_maps,
    normalized_stem,
    read_label,
    resolve_source_image,
    resolve_split_directory,
)


REVIEW_ROOT = PROJECT_ROOT / "reports" / "annotation_review"
LEGACY_V001_CLASSES = ("broken_end", "hole")
TARGET_CLASSES = ("broken_end", "hole", "oil_spot")
SUPPORTED_REVIEW_SCOPES = (LEGACY_V001_CLASSES, TARGET_CLASSES)
DEFAULT_DHASH_THRESHOLD = 4
BOX_COLORS = {
    0: "#00a8ff",
    1: "#ff3b30",
    2: "#31c46c",
}
KNOWN_NEAR_DUPLICATE_PAIRS = (
    ("BrokenEnd (143).jpg", "BrokenEnd (134).jpg"),
    ("BrokenEnd (135).jpg", "BrokenEnd (154).jpg"),
    ("BrokenEnd (126).jpg", "BrokenEnd (244).jpg"),
)
NORMAL_DIRECTORY_NAMES = {
    "normal",
    "normalfabric",
    "nodefect",
    "nodefects",
    "nodefectimage",
    "nodefectimages",
    "good",
    "goodfabric",
    "background",
}
VERSION_PATTERN = re.compile(r"^v[0-9]{3,}$")
_DATASET_CONTENT_FINGERPRINT = None


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    resized = image.convert("L").resize(
        (hash_size + 1, hash_size), Image.Resampling.BILINEAR
    )
    pixels = list(resized.getdata())
    diff_bits = 0
    bit_idx = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            if pixels[row_start + col] > pixels[row_start + col + 1]:
                diff_bits |= 1 << bit_idx
            bit_idx += 1
    hex_digits = (hash_size * hash_size + 3) // 4
    return f"{diff_bits:0{hex_digits}x}"


def dhash_distance(left_hex: str, right_hex: str) -> int:
    return (int(left_hex, 16) ^ int(right_hex, 16)).bit_count()


def relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def coordinates(box: dict) -> dict:
    return {
        "cx": float(box["cx"]),
        "cy": float(box["cy"]),
        "width": float(box["width"]),
        "height": float(box["height"]),
    }


def annotation_id(image_id: str, box: dict) -> str:
    key = "|".join(
        (
            image_id,
            str(box["line_number"]),
            str(box["class_id"]),
            *(f"{value:.12g}" for value in (
                box["cx"], box["cy"], box["width"], box["height"]
            )),
        )
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _source_group_for_image(
    image_path: Path,
    class_names: List[str],
    source_index: dict,
    source_image: Path,
    bdfd_report: dict,
) -> Tuple[Optional[str], str]:
    matches = []
    image_stem = normalized_stem(image_path.stem)
    for class_name in class_names:
        groups = source_index.get((class_name, image_stem), [])
        for group in groups:
            parts = str(group).split("::", 2)
            if len(parts) == 3 and parts[0] == "fa":
                expected = (
                    PROJECT_ROOT / "datasets" / "raw" / "fabric_anomaly" / parts[2]
                ).resolve()
                if expected == source_image.resolve():
                    matches.append(str(group))

    unique_matches = sorted(set(matches))
    if len(unique_matches) == 1:
        return unique_matches[0], "ok"
    if len(unique_matches) > 1:
        return None, "source_group_ambiguous"

    source_value = bdfd_report.get("source")
    if source_value:
        source_root = Path(source_value)
        try:
            source_relative = source_image.resolve().relative_to(source_root.resolve())
            return f"bdfd9::{source_relative.as_posix()}", "ok"
        except ValueError:
            pass
    return None, "source_group_missing"


def discover_dataset(
    target_classes: Iterable[str] = TARGET_CLASSES,
) -> Tuple[dict, List[str], List[dict], List[dict], List[dict]]:
    global _DATASET_CONTENT_FINGERPRINT
    _DATASET_CONTENT_FINGERPRINT = None
    active_target_classes = tuple(target_classes)
    data_yaml = DATASET_ROOT / "data.yaml"
    config, class_names = load_names(data_yaml)
    if not SOURCE_GROUPS_PATH.is_file():
        raise FileNotFoundError(f"Missing source-group manifest: {SOURCE_GROUPS_PATH}")
    source_index, bdfd_report, _raw_root = load_source_maps()
    target_ids = {
        class_name: class_names.index(class_name)
        for class_name in active_target_classes
        if class_name in class_names
    }
    if set(target_ids) != set(active_target_classes):
        raise ValueError(
            f"Dataset is missing required review classes {active_target_classes}; "
            f"found {class_names}"
        )

    records = []
    issues = []
    for split in SPLITS:
        image_dir = resolve_split_directory(config, split)
        label_dir = DATASET_ROOT / "labels" / split
        if not image_dir.is_dir():
            issues.append({"split": split, "issue": f"missing_image_directory:{image_dir}"})
            continue

        images = sorted(
            path
            for path in image_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        for image_path in images:
            label_path = label_dir / image_path.relative_to(image_dir).with_suffix(".txt")
            boxes, label_issue = read_label(label_path, class_names)
            if label_issue and label_issue != "empty_label":
                issues.append(
                    {
                        "split": split,
                        "image": relative_path(image_path),
                        "label": relative_path(label_path),
                        "issue": label_issue,
                    }
                )
                continue
            if not boxes:
                issues.append(
                    {
                        "split": split,
                        "image": relative_path(image_path),
                        "label": relative_path(label_path),
                        "issue": "empty_label_not_verified_as_normal",
                    }
                )
                continue
            source_image, source_status = resolve_source_image(
                image_path,
                split,
                class_names,
                source_index,
                bdfd_report,
                PROJECT_ROOT / "datasets" / "raw",
            )
            if source_image is None:
                issues.append(
                    {
                        "split": split,
                        "image": relative_path(image_path),
                        "label": relative_path(label_path),
                        "issue": f"source_unresolved:{source_status}",
                    }
                )
                continue
            source_group, group_status = _source_group_for_image(
                image_path, class_names, source_index, source_image, bdfd_report
            )
            if source_group is None:
                issues.append(
                    {
                        "split": split,
                        "image": relative_path(image_path),
                        "label": relative_path(label_path),
                        "issue": f"source_group_unresolved:{group_status}",
                    }
                )
                continue

            try:
                with Image.open(image_path) as local_opened, Image.open(source_image) as source_opened:
                    local_size = local_opened.size
                    source_size = source_opened.size
                    image_dhash = compute_dhash(local_opened)
                    source_dhash = compute_dhash(source_opened)
            except OSError as error:
                issues.append(
                    {
                        "split": split,
                        "image": relative_path(image_path),
                        "label": relative_path(label_path),
                        "issue": f"unreadable_image:{error}",
                    }
                )
                continue
            if local_size != source_size:
                issues.append(
                    {
                        "split": split,
                        "image": relative_path(image_path),
                        "label": relative_path(label_path),
                        "issue": f"source_dimensions_differ:{local_size}!={source_size}",
                    }
                )
                continue

            image_id = f"{split}/{image_path.relative_to(image_dir).as_posix()}"
            record = {
                "split": split,
                "image_id": image_id,
                "image_path": image_path,
                "label_path": label_path,
                "source_image": source_image,
                "source_group": source_group,
                "source_filename": source_image.name,
                "width": local_size[0],
                "height": local_size[1],
                "boxes": boxes,
                "image_dhash": image_dhash,
                "source_dhash": source_dhash,
            }
            try:
                record["image_sha256"] = sha256_file(image_path)
                record["label_sha256"] = sha256_file(label_path)
                record["source_sha256"] = sha256_file(source_image)
            except OSError as error:
                issues.append(
                    {
                        "split": split,
                        "image": relative_path(image_path),
                        "label": relative_path(label_path),
                        "issue": f"checksum_failed:{error}",
                    }
                )
                continue
            records.append(record)

    content_digest = hashlib.sha256()
    for record in sorted(records, key=lambda item: item["image_id"]):
        for field in ("image_path", "label_path", "source_image"):
            path = record[field]
            digest_field = {
                "image_path": "image_sha256",
                "label_path": "label_sha256",
                "source_image": "source_sha256",
            }[field]
            content_digest.update(relative_path(path).encode("utf-8"))
            content_digest.update(record[digest_field].encode("ascii"))
    _DATASET_CONTENT_FINGERPRINT = content_digest.hexdigest()

    annotations = []
    for record in records:
        for box in record["boxes"]:
            if box["class_name"] not in active_target_classes:
                continue
            annotations.append(
                {
                    "annotation_id": annotation_id(record["image_id"], box),
                    "record": record,
                    "box": box,
                }
            )

    return config, class_names, records, annotations, issues


def normal_source_inventory() -> List[dict]:
    raw_root = PROJECT_ROOT / "datasets" / "raw"
    if not raw_root.is_dir():
        return [{
            "directory": relative_path(raw_root),
            "image_count": 0,
            "status": "raw_root_missing",
        }]

    rows = []
    for path in sorted(raw_root.rglob("*")):
        if not path.is_dir():
            continue
        normalized = "".join(character.lower() for character in path.name if character.isalnum())
        if normalized not in NORMAL_DIRECTORY_NAMES:
            continue
        count = sum(
            1
            for child in path.rglob("*")
            if child.is_file() and child.suffix.lower() in IMAGE_EXTENSIONS
        )
        rows.append({
            "directory": relative_path(path),
            "image_count": count,
            "status": "candidate_source_requires_human_confirmation",
        })

    if not rows:
        rows.append({
            "directory": relative_path(raw_root),
            "image_count": 0,
            "status": "no_obvious_normal_named_source_found; unlabelled_images_not_assumed_normal",
        })
    return rows


def build_duplicate_cases(
    records: List[dict],
    known_pairs: Iterable[Tuple[str, str]] = KNOWN_NEAR_DUPLICATE_PAIRS,
    dhash_threshold: int = DEFAULT_DHASH_THRESHOLD,
    include_hash_duplicates: bool = True,
) -> Tuple[List[dict], List[dict]]:
    unique_by_source_name = defaultdict(dict)
    for record in records:
        unique_by_source_name[record["source_filename"].casefold()][record["image_id"]] = record

    cases = []
    cases_by_unordered_key = {}
    issues = []

    def upsert_case(
        left: dict,
        right: dict,
        reason: str,
        *,
        same_source_group: Optional[str] = None,
        exact_sha256: bool = False,
        min_dhash_distance: Optional[int] = None,
    ) -> None:
        unordered_key = frozenset((left["image_id"], right["image_id"]))
        existing = cases_by_unordered_key.get(unordered_key)
        if existing is not None:
            reasons = set(existing.setdefault("match_reasons", []))
            reasons.add(reason)
            existing["match_reasons"] = sorted(reasons)
            if same_source_group and not existing.get("same_source_group"):
                existing["same_source_group"] = same_source_group
            if exact_sha256:
                existing["exact_sha256"] = True
            if min_dhash_distance is not None:
                prev = existing.get("dhash_distance")
                existing["dhash_distance"] = (
                    min_dhash_distance if prev is None else min(prev, min_dhash_distance)
                )
            return

        pair_id = hashlib.sha256(
            f"{left['image_id']}|{right['image_id']}".encode("utf-8")
        ).hexdigest()[:20]
        case = {
            "pair_id": pair_id,
            "left": left,
            "right": right,
            "match_reasons": [reason],
            "exact_sha256": exact_sha256,
            "dhash_distance": min_dhash_distance,
        }
        if same_source_group:
            case["same_source_group"] = same_source_group
        cases_by_unordered_key[unordered_key] = case
        cases.append(case)

    for left_name, right_name in known_pairs:
        left_records = list(unique_by_source_name.get(left_name.casefold(), {}).values())
        right_records = list(unique_by_source_name.get(right_name.casefold(), {}).values())
        if len(left_records) != 1 or len(right_records) != 1:
            issues.append({
                "issue": "known_duplicate_pair_not_resolved",
                "pair": f"{left_name} | {right_name}",
                "left_matches": len(left_records),
                "right_matches": len(right_records),
            })
            continue
        left = left_records[0]
        right = right_records[0]
        same_sha = (
            left.get("source_sha256") == right.get("source_sha256")
            or left.get("image_sha256") == right.get("image_sha256")
        )
        upsert_case(
            left,
            right,
            "known_near_duplicate",
            exact_sha256=same_sha,
        )

    by_group = defaultdict(list)
    for record in records:
        by_group[record["source_group"]].append(record)
    for group_id, grouped in by_group.items():
        unique = {item["image_id"]: item for item in grouped}
        split_names = {item["split"] for item in unique.values()}
        if len(unique) < 2 or len(split_names) < 2:
            continue
        ordered = sorted(unique.values(), key=lambda item: item["image_id"])
        for left_index, left in enumerate(ordered):
            for right in ordered[left_index + 1:]:
                if left["split"] == right["split"]:
                    continue
                same_sha = (
                    left.get("source_sha256") == right.get("source_sha256")
                    or left.get("image_sha256") == right.get("image_sha256")
                )
                upsert_case(
                    left,
                    right,
                    "same_source_group",
                    same_source_group=group_id,
                    exact_sha256=same_sha,
                )

    if include_hash_duplicates and len(records) >= 2:
        ordered_records = sorted(records, key=lambda item: item["image_id"])
        prepared = []
        for rec in ordered_records:
            src_hash_hex = rec.get("source_dhash")
            img_hash_hex = rec.get("image_dhash")
            prepared.append(
                (
                    rec,
                    int(src_hash_hex, 16) if isinstance(src_hash_hex, str) and src_hash_hex else None,
                    int(img_hash_hex, 16) if isinstance(img_hash_hex, str) and img_hash_hex else None,
                )
            )
        for left_idx, (left, left_src_dh, left_img_dh) in enumerate(prepared):
            left_split = left["split"]
            left_src_sha = left.get("source_sha256")
            left_img_sha = left.get("image_sha256")
            for right, right_src_dh, right_img_dh in prepared[left_idx + 1:]:
                if left_split == right["split"]:
                    continue
                same_src_sha = bool(left_src_sha and left_src_sha == right.get("source_sha256"))
                same_img_sha = bool(left_img_sha and left_img_sha == right.get("image_sha256"))
                exact_sha = same_src_sha or same_img_sha

                distances = []
                if left_src_dh is not None and right_src_dh is not None:
                    distances.append((left_src_dh ^ right_src_dh).bit_count())
                if left_img_dh is not None and right_img_dh is not None:
                    distances.append((left_img_dh ^ right_img_dh).bit_count())
                min_dist = min(distances) if distances else None

                if exact_sha:
                    upsert_case(
                        left,
                        right,
                        "sha256_exact",
                        exact_sha256=True,
                        min_dhash_distance=min_dist,
                    )
                elif min_dist is not None and min_dist <= dhash_threshold:
                    upsert_case(
                        left,
                        right,
                        "dhash_near_duplicate",
                        exact_sha256=False,
                        min_dhash_distance=min_dist,
                    )

    return cases, issues


def version_directory(version: str) -> Path:
    if not VERSION_PATTERN.fullmatch(version):
        raise ValueError("Version must look like v001.")
    return REVIEW_ROOT / version


def sidecar_paths(version: str) -> Tuple[Path, Path, Path]:
    directory = version_directory(version)
    return (
        directory,
        directory / "manifest.json",
        directory / "annotation_decisions.jsonl",
    )


def duplicate_sidecar_path(version: str) -> Path:
    return version_directory(version) / "duplicate_decisions.jsonl"


def added_sidecar_path(version: str) -> Path:
    return version_directory(version) / "added_annotations.jsonl"


def dataset_fingerprint() -> dict:
    global _DATASET_CONTENT_FINGERPRINT
    if _DATASET_CONTENT_FINGERPRINT is None:
        discover_dataset()
    return {
        "data_yaml_sha256": sha256_file(DATASET_ROOT / "data.yaml"),
        "source_groups_sha256": sha256_file(SOURCE_GROUPS_PATH),
        "bdfd9_report_sha256": (
            sha256_file(BDFD9_REPORT_PATH) if BDFD9_REPORT_PATH.is_file() else None
        ),
        "dataset_content_sha256": _DATASET_CONTENT_FINGERPRINT,
    }


def read_event_stream(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    events = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid event at {path}:{line_number}: {error}") from error
            if not isinstance(event, dict):
                raise ValueError(f"Invalid event at {path}:{line_number}: expected object")
            events.append(event)
    return events


def latest_events(path: Path, key_name: str) -> Dict[str, dict]:
    latest = {}
    for event in read_event_stream(path):
        key = event.get(key_name)
        if not isinstance(key, str) or not key:
            raise ValueError(f"Event in {path} is missing {key_name}.")
        latest[key] = event
    return latest


def prepare_review_workspace(
    version: str,
    target_classes: Iterable[str] = TARGET_CLASSES,
) -> Tuple[Path, dict]:
    directory, manifest_path, _annotation_path = sidecar_paths(version)
    active_scope = list(target_classes)
    expected = {
        "schema_version": 2 if tuple(active_scope) == TARGET_CLASSES else 1,
        "review_version": version,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_fingerprint": dataset_fingerprint(),
        "class_names": load_names(DATASET_ROOT / "data.yaml")[1],
        "review_scope": active_scope,
        "dhash_threshold": DEFAULT_DHASH_THRESHOLD,
        "normal_source_inventory": normal_source_inventory(),
    }
    if directory.exists():
        if not manifest_path.is_file():
            raise FileExistsError(
                f"Refusing to use existing unrecognized review directory: {directory}"
            )
        if not (directory / "source_inventory.csv").is_file():
            raise FileExistsError(
                f"Review workspace is incomplete; refusing to overwrite or repair it: {directory}"
            )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_scope = tuple(manifest.get("review_scope") or ())
        if (
            manifest.get("schema_version") not in (1, 2)
            or manifest.get("review_version") != version
            or manifest.get("dataset_fingerprint") != expected["dataset_fingerprint"]
            or manifest_scope not in SUPPORTED_REVIEW_SCOPES
        ):
            raise ValueError(
                "Review workspace does not match the current dataset or source manifests."
            )
        return directory, manifest

    directory.mkdir(parents=True, exist_ok=False)
    with manifest_path.open("x", encoding="utf-8") as file:
        json.dump(expected, file, indent=2)
        file.write("\n")
    inventory_path = directory / "source_inventory.csv"
    with inventory_path.open("x", newline="", encoding="utf-8-sig") as file:
        fieldnames = ["directory", "image_count", "status"]
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(expected["normal_source_inventory"])
    return directory, expected


def append_event(
    version: str,
    reviewer: str,
    event: dict,
    duplicate: bool = False,
    added: bool = False,
) -> dict:
    if duplicate and added:
        raise ValueError("Event cannot be both duplicate and added.")
    directory, _manifest = prepare_review_workspace(version)
    if duplicate:
        path = duplicate_sidecar_path(version)
        key_name = "pair_id"
    elif added:
        path = added_sidecar_path(version)
        key_name = "added_annotation_id"
    else:
        path = sidecar_paths(version)[2]
        key_name = "annotation_id"

    latest = latest_events(path, key_name)
    key = event[key_name]
    previous = latest.get(key)
    event["event_id"] = str(uuid.uuid4())
    event["revision"] = int(previous.get("revision", 0) + 1) if previous else 1
    event["previous_event_id"] = previous.get("event_id") if previous else None
    event["reviewer"] = reviewer
    event["reviewed_at"] = datetime.now(timezone.utc).isoformat()
    mode = "a" if path.exists() else "x"
    with path.open(mode, encoding="utf-8") as file:
        file.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
        file.flush()
        os.fsync(file.fileno())
    return event


def _effective_box_state(
    record: dict,
    box: dict,
    annotation_events: Optional[Dict[str, dict]],
    class_names: Optional[List[str]],
) -> Tuple[dict, str]:
    if not annotation_events:
        return box, f"{box['class_name']} [line {box['line_number']}]"
    aid = annotation_id(record["image_id"], box)
    event = annotation_events.get(aid)
    if not event:
        return box, f"{box['class_name']} [line {box['line_number']}]"

    decision = event.get("decision")
    resolution = event.get("resolution")
    if decision == "incorrect" and resolution == "remove":
        return {**box, "_removed": True}, f"REMOVED {box['class_name']} [line {box['line_number']}]"

    effective_class_id = box["class_id"]
    effective_class_name = box["class_name"]
    if isinstance(event.get("corrected_class_id"), int) and event.get("corrected_class_name"):
        effective_class_id = event["corrected_class_id"]
        effective_class_name = event["corrected_class_name"]
    elif class_names and isinstance(event.get("corrected_class_id"), int):
        cid = event["corrected_class_id"]
        if 0 <= cid < len(class_names):
            effective_class_id = cid
            effective_class_name = class_names[cid]

    if decision == "incorrect" and resolution == "replace" and isinstance(
        event.get("corrected_coordinates"), dict
    ):
        coords = event["corrected_coordinates"]
        tag = (
            f"{box['class_name']}->{effective_class_name}"
            if effective_class_name != box["class_name"]
            else effective_class_name
        )
        return (
            {
                **box,
                "class_id": effective_class_id,
                "class_name": effective_class_name,
                "cx": float(coords["cx"]),
                "cy": float(coords["cy"]),
                "width": float(coords["width"]),
                "height": float(coords["height"]),
            },
            f"{tag} [line {box['line_number']} edited]",
        )

    if decision == "incorrect" and resolution == "reassign":
        return (
            {
                **box,
                "class_id": effective_class_id,
                "class_name": effective_class_name,
            },
            f"{box['class_name']}->{effective_class_name} [line {box['line_number']}]",
        )

    suffix = " ok" if decision == "correct" else (" ?" if decision == "uncertain" else "")
    return box, f"{box['class_name']} [line {box['line_number']}{suffix}]"


def _draw_boxes(
    image: Image.Image,
    record: dict,
    selected_line: Optional[int] = None,
    annotation_events: Optional[Dict[str, dict]] = None,
    added_events: Optional[Dict[str, dict]] = None,
    class_names: Optional[List[str]] = None,
) -> Image.Image:
    image = image.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    width, height = image.size

    for box in record["boxes"]:
        effective_box, label = _effective_box_state(
            record, box, annotation_events, class_names
        )
        x1 = (effective_box["cx"] - effective_box["width"] / 2) * width
        y1 = (effective_box["cy"] - effective_box["height"] / 2) * height
        x2 = (effective_box["cx"] + effective_box["width"] / 2) * width
        y2 = (effective_box["cy"] + effective_box["height"] / 2) * height
        is_removed = bool(effective_box.get("_removed"))
        color = "#6b7280" if is_removed else BOX_COLORS.get(effective_box["class_id"], "#ffcc00")
        line_width = 4 if box["line_number"] == selected_line else 2
        draw.rectangle((x1, y1, x2, y2), outline=color, width=line_width)
        text_bounds = draw.textbbox((max(0, x1), max(0, y1)), label, font=font)
        draw.rectangle(text_bounds, fill=color)
        draw.text((max(0, x1), max(0, y1)), label, fill="black", font=font)

    if added_events:
        for added in added_events.values():
            if added.get("image_id") != record["image_id"]:
                continue
            if added.get("decision") == "remove":
                continue
            coords = added.get("coordinates") or {}
            if not all(k in coords for k in ("cx", "cy", "width", "height")):
                continue
            x1 = (float(coords["cx"]) - float(coords["width"]) / 2) * width
            y1 = (float(coords["cy"]) - float(coords["height"]) / 2) * height
            x2 = (float(coords["cx"]) + float(coords["width"]) / 2) * width
            y2 = (float(coords["cy"]) + float(coords["height"]) / 2) * height
            cid = int(added.get("class_id", 0))
            color = BOX_COLORS.get(cid, "#ffcc00")
            draw.rectangle((x1, y1, x2, y2), outline=color, width=3)
            suffix = "?" if added.get("decision") == "uncertain" else "+"
            label = f"ADDED{suffix} {added.get('class_name', cid)}"
            text_bounds = draw.textbbox((max(0, x1), max(0, y1)), label, font=font)
            draw.rectangle(text_bounds, fill=color)
            draw.text((max(0, x1), max(0, y1)), label, fill="black", font=font)

    return image


def fit_image(
    image: Image.Image,
    max_size: int | Tuple[int, int] = 520,
) -> Tuple[Image.Image, float]:
    max_width, max_height = (
        (max_size, max_size) if isinstance(max_size, int) else max_size
    )
    scale = min(max_width / image.width, max_height / image.height)
    dimensions = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(dimensions, Image.Resampling.LANCZOS), scale


def print_check(
    records: List[dict],
    annotations: List[dict],
    cases: List[dict],
    issues: List[dict],
    pair_issues: List[dict],
    target_classes: Iterable[str] = TARGET_CLASSES,
) -> bool:
    active_classes = tuple(target_classes)
    per_split_class = Counter(
        (item["record"]["split"], item["box"]["class_name"])
        for item in annotations
    )
    print(f"Source-mapped dataset images inspected: {len(records)}")
    print(f"Target annotation boxes: {len(annotations)}")
    for split in SPLITS:
        for class_name in active_classes:
            print(f"{split}/{class_name}: {per_split_class[(split, class_name)]}")
    print(f"Duplicate pairs resolved for human review: {len(cases)}")
    for case in cases:
        left, right = case["left"], case["right"]
        reasons = ",".join(case.get("match_reasons", [])) or "matched"
        dist_info = (
            f" dhash={case['dhash_distance']}"
            if case.get("dhash_distance") is not None
            else ""
        )
        print(
            f"  {left['source_filename']} [{left['split']}] <-> "
            f"{right['source_filename']} [{right['split']}] ({reasons}{dist_info})"
        )
    inventory = normal_source_inventory()
    print("Normal-source folder inventory:")
    for row in inventory:
        print(f"  {row['status']}: {row['directory']} ({row['image_count']} images)")
    for issue in issues + pair_issues:
        print("ISSUE:", json.dumps(issue, ensure_ascii=False))
    return not issues and not pair_issues


class ReviewApplication:
    def __init__(
        self,
        root,
        version: str,
        reviewer: str,
        records: List[dict],
        annotations: List[dict],
        cases: List[dict],
        target_classes: Iterable[str] = TARGET_CLASSES,
        class_names: Optional[List[str]] = None,
    ):
        import tkinter as tk
        from tkinter import ttk
        from PIL import ImageTk

        self.tk = tk
        self.ttk = ttk
        self.ImageTk = ImageTk
        self.root = root
        self.version = version
        self.reviewer = reviewer
        self.records = records
        self.annotations = annotations
        self.cases = cases
        self.target_classes = tuple(target_classes)
        self.class_names = list(class_names) if class_names else list(self.target_classes)
        self.annotation_events = latest_events(
            sidecar_paths(version)[2], "annotation_id"
        )
        self.added_events = latest_events(
            added_sidecar_path(version), "added_annotation_id"
        )
        self.duplicate_events = latest_events(
            duplicate_sidecar_path(version), "pair_id"
        )
        self.annotation_index = 0
        self.duplicate_index = 0
        self.pending_box = None
        self.pending_boxes = {}
        self.drag_origin = None
        self.drag_rectangle = None
        self.annotation_scale = 1.0
        self.overlay_size = (1, 1)
        self._annotation_resize_pending = False
        self._duplicate_resize_pending = False

        root.title(f"LoomSight annotation review — {version}")
        root.geometry("1150x720")
        root.minsize(850, 560)
        root.resizable(True, True)
        self.tabs = ttk.Notebook(root)
        self.annotation_tab = ttk.Frame(self.tabs, padding=8)
        self.duplicate_tab = ttk.Frame(self.tabs, padding=8)
        self.tabs.add(self.annotation_tab, text="Annotations")
        self.tabs.add(self.duplicate_tab, text="Duplicate Review")
        self.tabs.pack(fill="both", expand=True)
        self._build_annotation_tab()
        self._build_duplicate_tab()
        self.tabs.bind("<<NotebookTabChanged>>", self._on_tab_changed)
        root.bind("<Configure>", self._update_detail_wraplength)
        root.after_idle(self.render_annotation)
        root.after_idle(self.render_duplicate)

    def _build_annotation_tab(self):
        ttk = self.ttk
        frame = self.annotation_tab
        self.annotation_status = ttk.Label(frame, anchor="w")
        self.annotation_status.pack(side="top", fill="x")
        self.annotation_details = ttk.Label(
            frame, anchor="w", justify="left", wraplength=1050
        )
        self.annotation_details.pack(side="top", fill="x", pady=(4, 8))

        image_frame = ttk.Frame(frame)
        image_frame.pack(side="top", fill="both", expand=True)
        image_frame.bind("<Configure>", self._schedule_annotation_resize)
        clean_frame = ttk.LabelFrame(image_frame, text="Original source image")
        overlay_frame = ttk.LabelFrame(image_frame, text="Current annotations and review drawing")
        clean_frame.pack(side="left", fill="both", expand=True, padx=(0, 4))
        overlay_frame.pack(side="left", fill="both", expand=True, padx=(4, 0))
        self.clean_canvas = self.tk.Canvas(clean_frame, bg="#111827", highlightthickness=0)
        self.overlay_canvas = self.tk.Canvas(overlay_frame, bg="#111827", highlightthickness=0)
        self.clean_canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.overlay_canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.overlay_canvas.bind("<ButtonPress-1>", self._start_draw)
        self.overlay_canvas.bind("<B1-Motion>", self._move_draw)
        self.overlay_canvas.bind("<ButtonRelease-1>", self._finish_draw)

        controls = ttk.Frame(frame)
        controls.pack(side="bottom", fill="x", pady=(8, 0))
        navigation = ttk.Frame(controls)
        navigation.pack(fill="x")
        ttk.Button(
            navigation, text="Previous", command=lambda: self._move_annotation(-1)
        ).pack(side="left")
        ttk.Button(
            navigation, text="Next", command=lambda: self._move_annotation(1)
        ).pack(side="left", padx=(4, 0))
        ttk.Label(navigation, text="Target class:").pack(side="left", padx=(12, 4))
        self.target_class = self.tk.StringVar(value="")
        self.target_class_select = ttk.Combobox(
            navigation,
            textvariable=self.target_class,
            values=list(self.target_classes),
            state="readonly",
            width=14,
        )
        self.target_class_select.pack(side="left")
        self.annotation_feedback = ttk.Label(navigation, anchor="e")
        self.annotation_feedback.pack(side="right", fill="x", expand=True)

        decisions = ttk.Frame(controls)
        decisions.pack(fill="x", pady=(4, 0))
        ttk.Button(
            decisions, text="Correct", command=lambda: self._save_annotation("correct")
        ).pack(side="left", padx=(0, 4))
        ttk.Button(
            decisions,
            text="Incorrect: Use Replacement Box",
            command=lambda: self._save_annotation("replace"),
        ).pack(side="left", padx=4)
        ttk.Button(
            decisions,
            text="Reassign Class",
            command=lambda: self._save_annotation("reassign"),
        ).pack(side="left", padx=4)
        ttk.Button(
            decisions,
            text="Incorrect: Remove Annotation",
            command=lambda: self._save_annotation("remove"),
        ).pack(side="left", padx=4)
        ttk.Button(
            decisions,
            text="Uncertain",
            command=lambda: self._save_annotation("uncertain"),
        ).pack(side="left", padx=4)

        additions = ttk.Frame(controls)
        additions.pack(fill="x", pady=(4, 0))
        ttk.Button(
            additions,
            text="Add Missing Box",
            command=self._add_missing_box,
        ).pack(side="left", padx=(0, 4))
        ttk.Button(
            additions,
            text="Clear Draft",
            command=self._clear_draft,
        ).pack(side="left", padx=4)
        ttk.Label(additions, text="Added boxes on image:").pack(side="left", padx=(12, 4))
        self.selected_added_box = self.tk.StringVar(value="")
        self.added_box_select = ttk.Combobox(
            additions,
            textvariable=self.selected_added_box,
            values=[],
            state="readonly",
            width=28,
        )
        self.added_box_select.pack(side="left")
        ttk.Button(
            additions,
            text="Remove Added Box",
            command=self._remove_added_box,
        ).pack(side="left", padx=4)

    def _build_duplicate_tab(self):
        ttk = self.ttk
        frame = self.duplicate_tab
        self.duplicate_status = ttk.Label(frame, anchor="w")
        self.duplicate_status.pack(side="top", fill="x")
        self.duplicate_details = ttk.Label(
            frame, anchor="w", justify="left", wraplength=1050
        )
        self.duplicate_details.pack(side="top", fill="x", pady=(4, 8))
        image_frame = ttk.Frame(frame)
        image_frame.pack(side="top", fill="both", expand=True)
        image_frame.bind("<Configure>", self._schedule_duplicate_resize)
        left_frame = ttk.LabelFrame(image_frame, text="Left source")
        right_frame = ttk.LabelFrame(image_frame, text="Right source")
        left_frame.pack(side="left", fill="both", expand=True, padx=(0, 4))
        right_frame.pack(side="left", fill="both", expand=True, padx=(4, 0))
        self.left_canvas = self.tk.Canvas(left_frame, bg="#111827", highlightthickness=0)
        self.right_canvas = self.tk.Canvas(right_frame, bg="#111827", highlightthickness=0)
        self.left_canvas.pack(fill="both", expand=True, padx=4, pady=4)
        self.right_canvas.pack(fill="both", expand=True, padx=4, pady=4)

        controls = ttk.Frame(frame)
        controls.pack(side="bottom", fill="x", pady=(8, 0))
        navigation = ttk.Frame(controls)
        navigation.pack(fill="x")
        ttk.Button(
            navigation,
            text="Previous pair",
            command=lambda: self._move_duplicate(-1),
        ).pack(side="left")
        ttk.Button(
            navigation,
            text="Next pair",
            command=lambda: self._move_duplicate(1),
        ).pack(side="left", padx=(4, 0))
        self.duplicate_feedback = ttk.Label(navigation, anchor="e")
        self.duplicate_feedback.pack(side="right", fill="x", expand=True)

        decisions = ttk.Frame(controls)
        decisions.pack(fill="x", pady=(4, 0))
        ttk.Label(
            decisions, text="If same scene, assign both images to:"
        ).pack(side="left", padx=(0, 4))
        self.group_split = self.tk.StringVar(value="")
        self.group_split_select = ttk.Combobox(
            decisions,
            textvariable=self.group_split,
            values=list(SPLITS),
            state="readonly",
            width=8,
        )
        self.group_split_select.pack(side="left")
        ttk.Button(
            decisions,
            text="Same Scene",
            command=lambda: self._save_duplicate("same_scene"),
        ).pack(side="left", padx=(12, 4))
        ttk.Button(
            decisions,
            text="Different Scenes",
            command=lambda: self._save_duplicate("different_scenes"),
        ).pack(side="left", padx=4)
        ttk.Button(
            decisions,
            text="Uncertain",
            command=lambda: self._save_duplicate("uncertain"),
        ).pack(side="left", padx=4)

    def _photo(self, canvas, image: Image.Image):
        available_size = (
            max(1, canvas.winfo_width() - 8),
            max(1, canvas.winfo_height() - 8),
        )
        fitted, scale = fit_image(image, available_size)
        photo = self.ImageTk.PhotoImage(fitted)
        canvas.delete("all")
        canvas.create_image(0, 0, image=photo, anchor="nw")
        return photo, scale, fitted.size

    def _render_annotation_images(self):
        if not self.annotations:
            return
        item = self._current_annotation()
        record, box = item["record"], item["box"]
        with Image.open(record["source_image"]) as opened:
            clean = opened.convert("RGB")
        overlay = _draw_boxes(
            clean.copy(),
            record,
            box["line_number"],
            annotation_events=self.annotation_events,
            added_events=self.added_events,
            class_names=self.class_names,
        )
        self.clean_photo, _scale, _size = self._photo(self.clean_canvas, clean)
        self.overlay_photo, self.annotation_scale, self.overlay_size = self._photo(
            self.overlay_canvas, overlay
        )
        if self.pending_box:
            self._draw_pending_box()

    def _render_duplicate_images(self):
        if not self.cases:
            return
        case = self.cases[self.duplicate_index]
        with Image.open(case["left"]["source_image"]) as opened:
            left_image = opened.convert("RGB")
        with Image.open(case["right"]["source_image"]) as opened:
            right_image = opened.convert("RGB")
        self.left_photo, _left_scale, _left_size = self._photo(
            self.left_canvas, left_image
        )
        self.right_photo, _right_scale, _right_size = self._photo(
            self.right_canvas, right_image
        )

    def _schedule_annotation_resize(self, _event=None):
        if self._annotation_resize_pending:
            return
        self._annotation_resize_pending = True
        self.root.after_idle(self._finish_annotation_resize)

    def _finish_annotation_resize(self):
        self._annotation_resize_pending = False
        if self.clean_canvas.winfo_width() > 1 and self.clean_canvas.winfo_height() > 1:
            self._render_annotation_images()

    def _schedule_duplicate_resize(self, _event=None):
        if self._duplicate_resize_pending:
            return
        self._duplicate_resize_pending = True
        self.root.after_idle(self._finish_duplicate_resize)

    def _finish_duplicate_resize(self):
        self._duplicate_resize_pending = False
        if self.left_canvas.winfo_width() > 1 and self.left_canvas.winfo_height() > 1:
            self._render_duplicate_images()

    def _update_detail_wraplength(self, _event=None):
        wraplength = max(420, self.root.winfo_width() - 48)
        self.annotation_details.configure(wraplength=wraplength)
        self.duplicate_details.configure(wraplength=wraplength)

    def _on_tab_changed(self, _event=None):
        selected = self.tabs.select()
        if selected == str(self.annotation_tab):
            self._schedule_annotation_resize()
        elif selected == str(self.duplicate_tab):
            self._schedule_duplicate_resize()

    def _current_annotation(self):
        return self.annotations[self.annotation_index]

    def _added_boxes_for_image(self, image_id: str) -> List[dict]:
        return [
            event
            for event in self.added_events.values()
            if event.get("image_id") == image_id and event.get("decision") != "remove"
        ]

    def _refresh_added_box_selector(self, image_id: str):
        items = self._added_boxes_for_image(image_id)
        options = [
            f"{ev['added_annotation_id']} ({ev['class_name']})"
            for ev in items
        ]
        self.added_box_select.configure(values=options)
        if options:
            if self.selected_added_box.get() not in options:
                self.selected_added_box.set(options[0])
        else:
            self.selected_added_box.set("")

    def render_annotation(self):
        if not self.annotations:
            self.annotation_status.configure(text="No target annotations found.")
            return
        item = self._current_annotation()
        self.pending_box = self.pending_boxes.get(item["annotation_id"])
        record, box = item["record"], item["box"]
        self._render_annotation_images()

        latest = self.annotation_events.get(item["annotation_id"])
        active_class = (
            latest.get("corrected_class_name")
            if latest and latest.get("corrected_class_name")
            else box["class_name"]
        )
        if active_class in self.target_classes:
            self.target_class.set(active_class)
        else:
            self.target_class.set(self.target_classes[0])

        self._refresh_added_box_selector(record["image_id"])
        added_count = len(self._added_boxes_for_image(record["image_id"]))

        draft_status = (
            f" | Draft box cx={self.pending_box['cx']:.4f} cy={self.pending_box['cy']:.4f} "
            f"w={self.pending_box['width']:.4f} h={self.pending_box['height']:.4f}"
            if self.pending_box
            else ""
        )
        prior = (
            f"Latest decision: {latest['decision']}/{latest.get('resolution', '')}"
            + (
                f" -> {latest['corrected_class_name']}"
                if latest.get("corrected_class_name")
                else ""
            )
            + f" (revision {latest['revision']}, reviewer {latest['reviewer']})"
            if latest
            else "Not yet reviewed"
        )
        coords = coordinates(box)
        self.annotation_status.configure(
            text=(
                f"Annotation {self.annotation_index + 1}/{len(self.annotations)} | "
                f"{prior} | Added on image: {added_count}{draft_status}"
            )
        )
        self.annotation_details.configure(
            text=(
                f"Source: {record['source_filename']} | split: {record['split']} | "
                f"class: {box['class_name']} (ID {box['class_id']}) | "
                f"YOLO xywhn: {coords}\n"
                f"Source path: {relative_path(record['source_image'])}\n"
                f"Dataset image: {record['image_id']} | label: {relative_path(record['label_path'])}\n"
                "Drag on the overlay to draw a replacement or missing box; choose Target class to reassign or add."
            )
        )
        self.annotation_feedback.configure(text="")

    def _draw_pending_box(self):
        if not self.pending_box:
            return
        cx, cy, width, height = (
            self.pending_box["cx"],
            self.pending_box["cy"],
            self.pending_box["width"],
            self.pending_box["height"],
        )
        image_width, image_height = self.overlay_size
        x1 = (cx - width / 2) * image_width
        y1 = (cy - height / 2) * image_height
        x2 = (cx + width / 2) * image_width
        y2 = (cy + height / 2) * image_height
        self.overlay_canvas.create_rectangle(
            x1, y1, x2, y2, outline="#ffcc00", width=3, dash=(6, 3)
        )

    def _start_draw(self, event):
        self.drag_origin = (event.x, event.y)
        if self.drag_rectangle:
            self.overlay_canvas.delete(self.drag_rectangle)
        self.drag_rectangle = self.overlay_canvas.create_rectangle(
            event.x, event.y, event.x, event.y, outline="#ffcc00", width=3
        )

    def _move_draw(self, event):
        if self.drag_origin and self.drag_rectangle:
            self.overlay_canvas.coords(
                self.drag_rectangle,
                self.drag_origin[0],
                self.drag_origin[1],
                event.x,
                event.y,
            )

    def _finish_draw(self, event):
        if not self.drag_origin:
            return
        start_x, start_y = self.drag_origin
        self.drag_origin = None
        self.drag_rectangle = None
        image_width, image_height = (
            self._current_annotation()["record"]["width"],
            self._current_annotation()["record"]["height"],
        )
        scale = self.annotation_scale
        x1 = max(0.0, min(image_width, min(start_x, event.x) / scale))
        y1 = max(0.0, min(image_height, min(start_y, event.y) / scale))
        x2 = max(0.0, min(image_width, max(start_x, event.x) / scale))
        y2 = max(0.0, min(image_height, max(start_y, event.y) / scale))
        if x2 - x1 < 1 or y2 - y1 < 1:
            self.render_annotation()
            return
        self.pending_box = {
            "cx": ((x1 + x2) / 2) / image_width,
            "cy": ((y1 + y2) / 2) / image_height,
            "width": (x2 - x1) / image_width,
            "height": (y2 - y1) / image_height,
        }
        self.pending_boxes[self._current_annotation()["annotation_id"]] = self.pending_box
        self.render_annotation()

    def _clear_draft(self):
        if not self.annotations:
            return
        item = self._current_annotation()
        self.pending_boxes.pop(item["annotation_id"], None)
        self.pending_box = None
        self.render_annotation()
        self.annotation_feedback.configure(text="Draft box cleared.")

    def _resolve_selected_class(self, fallback_name: str) -> Tuple[int, str]:
        selected_name = self.target_class.get().strip() or fallback_name
        if selected_name not in self.class_names:
            raise ValueError(f"Unsupported class: {selected_name}")
        return self.class_names.index(selected_name), selected_name

    def _save_annotation(self, action: str):
        item = self._current_annotation()
        box = item["box"]
        try:
            selected_class_id, selected_class_name = self._resolve_selected_class(
                box["class_name"]
            )
        except ValueError as error:
            self.annotation_feedback.configure(text=str(error))
            return

        if action == "correct":
            if self.pending_box:
                self.annotation_feedback.configure(
                    text="Clear draft box or use Replace instead of Correct."
                )
                return
            if selected_class_name != box["class_name"]:
                self.annotation_feedback.configure(
                    text="Target class changed; click Reassign Class or Incorrect: Use Replacement Box."
                )
                return
        elif action == "replace" and not self.pending_box:
            self.annotation_feedback.configure(text="Draw a replacement box first.")
            return
        elif action == "reassign" and selected_class_name == box["class_name"]:
            self.annotation_feedback.configure(
                text="Choose a different Target class before clicking Reassign Class."
            )
            return

        decision = "uncertain" if action == "uncertain" else (
            "correct" if action == "correct" else "incorrect"
        )
        resolution = {
            "correct": "keep",
            "uncertain": "undecided",
            "replace": "replace",
            "reassign": "reassign",
            "remove": "remove",
        }[action]

        class_changed = (
            action in ("replace", "reassign")
            and selected_class_name != box["class_name"]
        )
        event = {
            "schema_version": 2 if (class_changed or action == "reassign") else 1,
            "annotation_id": item["annotation_id"],
            "image_id": item["record"]["image_id"],
            "label_path": relative_path(item["record"]["label_path"]),
            "source_path": relative_path(item["record"]["source_image"]),
            "source_filename": item["record"]["source_filename"],
            "source_group": item["record"]["source_group"],
            "image_sha256": item["record"]["image_sha256"],
            "label_sha256": item["record"]["label_sha256"],
            "source_sha256": item["record"]["source_sha256"],
            "split": item["record"]["split"],
            "class_id": box["class_id"],
            "class_name": box["class_name"],
            "line_number": box["line_number"],
            "original_coordinates": coordinates(box),
            "decision": decision,
            "resolution": resolution,
            "corrected_coordinates": self.pending_box if action == "replace" else None,
            "corrected_class_id": selected_class_id if class_changed else None,
            "corrected_class_name": selected_class_name if class_changed else None,
        }
        try:
            saved = append_event(self.version, self.reviewer, event)
        except (OSError, ValueError) as error:
            self.annotation_feedback.configure(text=f"Save failed: {error}")
            return
        self.annotation_events[item["annotation_id"]] = saved
        self.pending_boxes.pop(item["annotation_id"], None)
        self.pending_box = None
        if self.annotation_index + 1 < len(self.annotations):
            self.annotation_index += 1
        self.render_annotation()
        self.annotation_feedback.configure(text=f"Saved revision {saved['revision']}.")

    def _add_missing_box(self):
        if not self.annotations:
            return
        if not self.pending_box:
            self.annotation_feedback.configure(
                text="Draw the missing box on the overlay canvas first."
            )
            return
        item = self._current_annotation()
        record = item["record"]
        try:
            selected_class_id, selected_class_name = self._resolve_selected_class(
                item["box"]["class_name"]
            )
        except ValueError as error:
            self.annotation_feedback.configure(text=str(error))
            return
        if selected_class_name not in self.target_classes:
            self.annotation_feedback.configure(
                text=f"Class {selected_class_name} is not in review scope."
            )
            return

        added_id = f"add-{uuid.uuid4().hex[:16]}"
        event = {
            "schema_version": 2,
            "added_annotation_id": added_id,
            "image_id": record["image_id"],
            "label_path": relative_path(record["label_path"]),
            "source_path": relative_path(record["source_image"]),
            "source_filename": record["source_filename"],
            "source_group": record["source_group"],
            "image_sha256": record["image_sha256"],
            "label_sha256": record["label_sha256"],
            "source_sha256": record["source_sha256"],
            "split": record["split"],
            "class_id": selected_class_id,
            "class_name": selected_class_name,
            "coordinates": dict(self.pending_box),
            "decision": "add",
            "resolution": "add",
        }
        try:
            saved = append_event(self.version, self.reviewer, event, added=True)
        except (OSError, ValueError) as error:
            self.annotation_feedback.configure(text=f"Save failed: {error}")
            return
        self.added_events[added_id] = saved
        self.pending_boxes.pop(item["annotation_id"], None)
        self.pending_box = None
        self.render_annotation()
        self.annotation_feedback.configure(
            text=f"Added {selected_class_name} box ({added_id})."
        )

    def _remove_added_box(self):
        if not self.annotations:
            return
        selected = self.selected_added_box.get().strip()
        if not selected:
            self.annotation_feedback.configure(text="No added box selected to remove.")
            return
        added_id = selected.split(" ", 1)[0]
        existing = self.added_events.get(added_id)
        if not existing:
            self.annotation_feedback.configure(text=f"Added box not found: {added_id}")
            return
        removal_event = {
            "schema_version": 2,
            "added_annotation_id": added_id,
            "image_id": existing["image_id"],
            "label_path": existing["label_path"],
            "source_path": existing["source_path"],
            "source_filename": existing["source_filename"],
            "source_group": existing["source_group"],
            "image_sha256": existing["image_sha256"],
            "label_sha256": existing["label_sha256"],
            "source_sha256": existing["source_sha256"],
            "split": existing["split"],
            "class_id": existing["class_id"],
            "class_name": existing["class_name"],
            "coordinates": existing["coordinates"],
            "decision": "remove",
            "resolution": "remove",
        }
        try:
            saved = append_event(self.version, self.reviewer, removal_event, added=True)
        except (OSError, ValueError) as error:
            self.annotation_feedback.configure(text=f"Save failed: {error}")
            return
        self.added_events[added_id] = saved
        self.render_annotation()
        self.annotation_feedback.configure(
            text=f"Removed added box {added_id} (revision {saved['revision']})."
        )

    def _move_annotation(self, offset: int):
        if not self.annotations:
            return
        self.annotation_index = max(
            0, min(len(self.annotations) - 1, self.annotation_index + offset)
        )
        self.render_annotation()

    def render_duplicate(self):
        if not self.cases:
            self.duplicate_status.configure(text="No configured cross-split pairs resolved.")
            return
        case = self.cases[self.duplicate_index]
        left, right = case["left"], case["right"]
        self._render_duplicate_images()
        latest = self.duplicate_events.get(case["pair_id"])
        status = (
            f"Latest decision: {latest['decision']} "
            f"(revision {latest['revision']})"
            if latest else "Not reviewed"
        )
        reasons = ", ".join(case.get("match_reasons", [])) or "matched"
        dhash_dist = case.get("dhash_distance")
        dhash_text = f" | dHash distance: {dhash_dist}" if dhash_dist is not None else ""
        left_sha = left.get("source_sha256") or sha256_file(left["source_image"])
        right_sha = right.get("source_sha256") or sha256_file(right["source_image"])
        self.duplicate_status.configure(
            text=f"Pair {self.duplicate_index + 1}/{len(self.cases)} | {status} | {reasons}{dhash_text}"
        )
        self.duplicate_details.configure(
            text=(
                f"Left: {left['source_filename']} | {left['split']} | "
                f"{left['source_group']} | {left['image_id']}\n"
                f"Right: {right['source_filename']} | {right['split']} | "
                f"{right['source_group']} | {right['image_id']}\n"
                f"Source paths: {relative_path(left['source_image'])}  <->  "
                f"{relative_path(right['source_image'])}\n"
                f"SHA-256: {left_sha}  <->  {right_sha}\n"
                "Exact SHA-256 duplicates must share a split; perceptual matches require human confirmation."
            )
        )
        self.duplicate_feedback.configure(text="")
        self.group_split.set(latest.get("group_split", "") if latest else "")

    def _save_duplicate(self, decision: str):
        case = self.cases[self.duplicate_index]
        left, right = case["left"], case["right"]
        left_src_sha = left.get("source_sha256")
        right_src_sha = right.get("source_sha256")
        left_img_sha = left.get("image_sha256")
        right_img_sha = right.get("image_sha256")
        exact_sha = bool(
            case.get("exact_sha256")
            or (left_src_sha and left_src_sha == right_src_sha)
            or (left_img_sha and left_img_sha == right_img_sha)
        )
        if decision == "different_scenes" and exact_sha:
            self.duplicate_feedback.configure(
                text="Exact SHA-256 duplicates cannot be placed in different splits; choose Same Scene."
            )
            return
        group_split = self.group_split.get() if decision == "same_scene" else None
        if decision == "same_scene" and group_split not in SPLITS:
            self.duplicate_feedback.configure(
                text="Choose the destination split before confirming same scene."
            )
            return
        event = {
            "schema_version": 2 if case.get("match_reasons") else 1,
            "pair_id": case["pair_id"],
            "decision": decision,
            "group_split": group_split,
            "match_reasons": case.get("match_reasons", []),
            "dhash_distance": case.get("dhash_distance"),
            "exact_sha256": exact_sha,
            "left": {
                "image_id": left["image_id"],
                "source_filename": left["source_filename"],
                "source_path": relative_path(left["source_image"]),
                "source_group": left["source_group"],
                "split": left["split"],
                "sha256": left_src_sha,
                "image_sha256": left_img_sha,
                "dhash": left.get("source_dhash"),
            },
            "right": {
                "image_id": right["image_id"],
                "source_filename": right["source_filename"],
                "source_path": relative_path(right["source_image"]),
                "source_group": right["source_group"],
                "split": right["split"],
                "sha256": right_src_sha,
                "image_sha256": right_img_sha,
                "dhash": right.get("source_dhash"),
            },
        }
        try:
            saved = append_event(self.version, self.reviewer, event, duplicate=True)
        except (OSError, ValueError) as error:
            self.duplicate_feedback.configure(text=f"Save failed: {error}")
            return
        self.duplicate_events[case["pair_id"]] = saved
        if self.duplicate_index + 1 < len(self.cases):
            self.duplicate_index += 1
        self.render_duplicate()
        self.duplicate_feedback.configure(text=f"Saved revision {saved['revision']}.")

    def _move_duplicate(self, offset: int):
        if not self.cases:
            return
        self.duplicate_index = max(
            0, min(len(self.cases) - 1, self.duplicate_index + offset)
        )
        self.render_duplicate()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Review all Broken End, Hole, and Oil Spot boxes without changing source files."
    )
    parser.add_argument(
        "--version",
        default="v002",
        help="Versioned sidecar directory (default: v002; v001 preserves legacy 2-class scope).",
    )
    parser.add_argument("--reviewer", help="Reviewer name, required to open the GUI.")
    parser.add_argument("--check", action="store_true", help="Run read-only preflight and exit.")
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=DEFAULT_DHASH_THRESHOLD,
        help=f"Perceptual dHash Hamming distance threshold for cross-split duplicate detection (default: {DEFAULT_DHASH_THRESHOLD}).",
    )
    args = parser.parse_args()

    if not VERSION_PATTERN.fullmatch(args.version):
        parser.error("--version must look like v001 or v002.")
    if args.dhash_threshold < 0:
        parser.error("--dhash-threshold cannot be negative.")
    try:
        review_directory = version_directory(args.version)
        active_scope = TARGET_CLASSES
        if review_directory.exists():
            manifest_path = review_directory / "manifest.json"
            if not manifest_path.is_file():
                raise FileExistsError(
                    f"Refusing to use existing unrecognized review directory: {review_directory}"
                )
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_scope = tuple(existing_manifest.get("review_scope") or ())
            if existing_scope in SUPPORTED_REVIEW_SCOPES:
                active_scope = existing_scope

        _config, class_names, records, annotations, issues = discover_dataset(
            target_classes=active_scope
        )
        include_hash_dups = active_scope == TARGET_CLASSES
        cases, pair_issues = build_duplicate_cases(
            records,
            dhash_threshold=args.dhash_threshold,
            include_hash_duplicates=include_hash_dups,
        )
        if args.check:
            return 0 if print_check(
                records, annotations, cases, issues, pair_issues, target_classes=active_scope
            ) else 2
        if not args.reviewer or not args.reviewer.strip():
            parser.error("--reviewer is required unless --check is used.")
        if issues or pair_issues:
            print_check(
                records, annotations, cases, issues, pair_issues, target_classes=active_scope
            )
            print("Resolve preflight issues before opening the reviewer.", file=sys.stderr)
            return 2
        if review_directory.exists():
            prepare_review_workspace(args.version, target_classes=active_scope)

        import tkinter as tk

        root = tk.Tk()
        ReviewApplication(
            root,
            args.version,
            args.reviewer.strip(),
            records,
            annotations,
            cases,
            target_classes=active_scope,
            class_names=class_names,
        )
        root.mainloop()
        return 0
    except Exception as error:
        print(f"Review workflow error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
